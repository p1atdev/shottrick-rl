//! ONNX Runtime policy inference and numerically exact action-masked probability decoding.

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use shottrick_core::{Action, NUM_ACTIONS};
use shottrick_env::OBS_DIM;

/// Single ranked legal action emitted by [`OnnxPolicyEngine`] or [`PolicyRunner`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RankedAction {
    pub action_id: usize,
    pub label: String,
    pub prob: f32,
    pub logit: f32,
}

/// Complete policy evaluation output for one [`shottrick_env::PublicState`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyPrediction {
    pub value: f32,
    pub probs: Vec<f32>,
    pub top_actions: Vec<RankedAction>,
    pub backend_name: String,
}

/// Human-friendly label for a discrete PGST [`Action`] (glasses shown 1-indexed `G1..G3`).
pub fn format_action_label(action: Action) -> String {
    match action {
        Action::AcceptFemmeTrick => "Accept Femme Trick".to_string(),
        Action::ChangeFemmeTrick => "Reroll Femme Trick".to_string(),
        Action::AcceptBottles => "Accept Bottles".to_string(),
        Action::ChangeBottles => "Reroll Bottles".to_string(),
        Action::EndTrickPhase => "End Trick Phase".to_string(),
        Action::PlayCheck(g) => format!("Check G{}", g + 1),
        Action::PlayBlessing(g) => format!("Blessing G{}", g + 1),
        Action::PlayHeavenHellWater(g) => format!("H&H Water -> G{}", g + 1),
        Action::PlayHeavenHellSpirytus(g) => format!("H&H Spirytus -> G{}", g + 1),
        Action::PlayTwoHand => "Play Two-Hand".to_string(),
        Action::PlayCoolOff => "Play Cool Off".to_string(),
        Action::PlayBellOfConfusion => "Play Bell of Confusion".to_string(),
        Action::PlayBreakthrough => "Play Breakthrough".to_string(),
        Action::PlayDoping => "Play Doping".to_string(),
        Action::PlayPukeyKiss => "Play Pukey Kiss".to_string(),
        Action::PlayResettingShot => "Play Resetting Shot".to_string(),
        Action::PickGlass(g) => format!("Drink G{}", g + 1),
        Action::PickTwoGlasses(p) => {
            let (a, b, _) = Action::two_glass_pair(p);
            format!("Drink G{} + G{}", a + 1, b + 1)
        }
        Action::SmashGlass(g) => format!("Smash G{}", g + 1),
        Action::DiscardTrick(t) => format!("Discard {}", t.name()),
        Action::DiscardDevilLiver => "Discard Devil's Liver".to_string(),
        Action::DiscardBadBuzz => "Discard Bad Buzz".to_string(),
        Action::NextRound => "Next Round".to_string(),
        Action::Skip5Rounds => "Skip 5 Rounds".to_string(),
        Action::Skip10Rounds => "Skip 10 Rounds".to_string(),
    }
}

/// Return the glass indices (`0..3`) targeted by `action_id`, for HUD glass highlighting.
pub fn targeted_glasses(action_id: usize) -> Vec<usize> {
    match Action::from_id(action_id) {
        Some(
            Action::PlayCheck(g)
            | Action::PlayBlessing(g)
            | Action::PlayHeavenHellWater(g)
            | Action::PlayHeavenHellSpirytus(g)
            | Action::PickGlass(g)
            | Action::SmashGlass(g),
        ) => vec![g as usize],
        Some(Action::PickTwoGlasses(p)) => {
            let (a, b, _) = Action::two_glass_pair(p);
            vec![a, b]
        }
        _ => Vec::new(),
    }
}

/// Numerically exact masked softmax over legal actions using `f64` accumulation.
///
/// - Illegal actions always receive exact `0.0`.
/// - When no action is legal (e.g. `Terminal` phase), returns all `0.0` with no NaNs.
/// - If any legal logit is `+Inf` (and none is `NaN`), splits mass uniformly over `+Inf` legal actions.
/// - If any legal logit is `NaN` or no finite/`+Inf` legal logit exists, falls back uniformly over legal actions.
pub fn masked_softmax(
    logits: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
) -> [f32; NUM_ACTIONS] {
    let mut probs = [0.0f32; NUM_ACTIONS];
    let mut legal_count = 0usize;
    let mut pos_inf_count = 0usize;
    let mut any_nan = false;
    let mut max_logit = f64::NEG_INFINITY;

    for i in 0..NUM_ACTIONS {
        if mask[i] {
            legal_count += 1;
            let l = logits[i] as f64;
            if l.is_nan() {
                any_nan = true;
            } else if l == f64::INFINITY {
                pos_inf_count += 1;
            } else if l.is_finite() && l > max_logit {
                max_logit = l;
            }
        }
    }

    if legal_count == 0 {
        return probs;
    }

    if any_nan {
        let u = (1.0 / (legal_count as f64)) as f32;
        for i in 0..NUM_ACTIONS {
            if mask[i] {
                probs[i] = u;
            }
        }
        return probs;
    }

    if pos_inf_count > 0 {
        let u = (1.0 / (pos_inf_count as f64)) as f32;
        for i in 0..NUM_ACTIONS {
            if mask[i] && logits[i] == f32::INFINITY {
                probs[i] = u;
            }
        }
        return probs;
    }

    if !max_logit.is_finite() {
        let u = (1.0 / (legal_count as f64)) as f32;
        for i in 0..NUM_ACTIONS {
            if mask[i] {
                probs[i] = u;
            }
        }
        return probs;
    }

    let mut exps = [0.0f64; NUM_ACTIONS];
    let mut sum = 0.0f64;
    for i in 0..NUM_ACTIONS {
        if mask[i] {
            let l = logits[i] as f64;
            let e = if l.is_finite() {
                (l - max_logit).exp()
            } else {
                0.0
            };
            exps[i] = e;
            sum += e;
        }
    }

    if sum > 0.0 && sum.is_finite() {
        for i in 0..NUM_ACTIONS {
            if mask[i] {
                probs[i] = (exps[i] / sum) as f32;
            }
        }
    } else {
        let u = (1.0 / (legal_count as f64)) as f32;
        for i in 0..NUM_ACTIONS {
            if mask[i] {
                probs[i] = u;
            }
        }
    }

    probs
}

/// Build top-K [`RankedAction`]s from logits, legal mask, and masked probabilities.
pub fn rank_legal_actions(
    logits: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
    probs: &[f32; NUM_ACTIONS],
    top_k: usize,
) -> Vec<RankedAction> {
    let mut ranked: Vec<RankedAction> = (0..NUM_ACTIONS)
        .filter(|&id| mask[id])
        .filter_map(|id| {
            Action::from_id(id).map(|act| RankedAction {
                action_id: id,
                label: format_action_label(act),
                prob: probs[id],
                logit: logits[id],
            })
        })
        .collect();

    ranked.sort_by(|a, b| {
        let cmp_finite_desc = |x: f32, y: f32| match (x.is_nan(), y.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => y.total_cmp(&x),
        };
        cmp_finite_desc(a.prob, b.prob)
            .then_with(|| cmp_finite_desc(a.logit, b.logit))
            .then_with(|| a.action_id.cmp(&b.action_id))
    });
    ranked.truncate(top_k);
    ranked
}

fn shared_ort_env() -> Result<&'static Environment, String> {
    static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ORT_ENV
        .get_or_init(|| {
            ort::init()
                .with_name("shottrick-assist")
                .build()
                .map_err(|e| format!("failed to initialize ONNX Runtime environment: {e}"))
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// Native ONNX Runtime policy evaluator loaded from `training/export_onnx.py` output.
pub struct OnnxPolicyEngine {
    session: Session,
    backend_name: String,
    model_preset: Option<String>,
}

impl OnnxPolicyEngine {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let env = shared_ort_env()?;
        let mut session = Session::builder(env)
            .map_err(|e| format!("failed to create ONNX session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("failed to set ONNX optimization level: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| format!("failed to set ONNX intra threads: {e}"))?
            .commit_from_file(path_ref)
            .map_err(|e| format!("failed to load ONNX model '{}': {e}", path_ref.display()))?;

        // Validate exact input/output contract upfront.
        if session.inputs().len() != 1 || session.inputs()[0].name() != "obs" {
            return Err(format!(
                "ONNX model '{}' must expose exactly one input named 'obs'",
                path_ref.display()
            ));
        }
        let has_logits = session.outputs().iter().any(|o| o.name() == "logits");
        let has_value = session.outputs().iter().any(|o| o.name() == "value");
        if !has_logits || !has_value {
            return Err(format!(
                "ONNX model '{}' must expose outputs 'logits' and 'value'",
                path_ref.display()
            ));
        }

        // Verify embedded `shottrick.*` metadata when present.
        let mut model_preset: Option<String> = None;
        if let Ok(meta) = session.metadata() {
            if let Some(ver) = meta.custom("shottrick.format_version")
                && ver != "1"
            {
                return Err(format!(
                    "unsupported ONNX shottrick.format_version '{ver}' (expected '1')"
                ));
            }
            if let Some(dim) = meta.custom("shottrick.obs_dim")
                && dim != OBS_DIM.to_string()
            {
                return Err(format!(
                    "ONNX model shottrick.obs_dim mismatch: got '{dim}', expected '{OBS_DIM}'"
                ));
            }
            if let Some(acts) = meta.custom("shottrick.num_actions")
                && acts != NUM_ACTIONS.to_string()
            {
                return Err(format!(
                    "ONNX model shottrick.num_actions mismatch: got '{acts}', expected '{NUM_ACTIONS}'"
                ));
            }
            if let Some(p) = meta.custom("shottrick.preset")
                && !p.trim().is_empty()
            {
                model_preset = Some(p);
            }
        }

        // Run a dummy [1, OBS_DIM] warm-up inference to validate runtime tensor dtypes & shapes immediately.
        let warmup_in = Tensor::from_array(([1usize, OBS_DIM], vec![0.0f32; OBS_DIM]))
            .map_err(|e| format!("failed to construct ONNX warm-up tensor: {e}"))?;
        let warmup_out = session
            .run(ort::inputs!["obs" => warmup_in])
            .map_err(|e| format!("ONNX warm-up inference failed for '{}': {e}", path_ref.display()))?;
        let (l_shape, l_data) = warmup_out["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("ONNX warm-up 'logits' must be float32: {e}"))?;
        if l_data.len() != NUM_ACTIONS {
            return Err(format!(
                "ONNX 'logits' length mismatch on warm-up: got {} (shape {:?}), expected {NUM_ACTIONS}",
                l_data.len(),
                l_shape
            ));
        }
        let (v_shape, v_data) = warmup_out["value"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("ONNX warm-up 'value' must be float32: {e}"))?;
        if v_data.len() != 1 {
            return Err(format!(
                "ONNX 'value' length mismatch on warm-up: got {} (shape {:?}), expected 1",
                v_data.len(),
                v_shape
            ));
        }
        if !l_data.iter().all(|v| v.is_finite()) || !v_data[0].is_finite() {
            return Err(format!(
                "ONNX model '{}' produced non-finite output during warm-up",
                path_ref.display()
            ));
        }
        drop(warmup_out);

        let name = path_ref
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.onnx");

        Ok(Self {
            session,
            backend_name: format!("ONNX ({name})"),
            model_preset,
        })
    }

    pub fn model_preset(&self) -> Option<&str> {
        self.model_preset.as_deref()
    }

    pub fn evaluate(
        &mut self,
        obs: &[f32; OBS_DIM],
        mask: &[bool; NUM_ACTIONS],
        top_k: usize,
    ) -> Result<PolicyPrediction, String> {
        let input_tensor = Tensor::from_array(([1usize, OBS_DIM], obs.to_vec()))
            .map_err(|e| format!("failed to build ONNX input tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs!["obs" => input_tensor])
            .map_err(|e| format!("ONNX inference failed: {e}"))?;

        let (logits_shape, logits_data) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed to extract 'logits' tensor: {e}"))?;
        if logits_data.len() != NUM_ACTIONS {
            return Err(format!(
                "ONNX 'logits' length mismatch: got {} (shape {:?}), expected {NUM_ACTIONS}",
                logits_data.len(),
                logits_shape
            ));
        }

        let (val_shape, val_data) = outputs["value"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed to extract 'value' tensor: {e}"))?;
        if val_data.len() != 1 {
            return Err(format!(
                "ONNX 'value' length mismatch: got {} (shape {:?}), expected 1",
                val_data.len(),
                val_shape
            ));
        }

        if !logits_data.iter().all(|v| v.is_finite()) {
            return Err("ONNX model emitted non-finite logits".to_string());
        }
        let value = val_data[0];
        if !value.is_finite() {
            return Err(format!("ONNX model emitted non-finite value: {value}"));
        }

        let mut logits = [0.0f32; NUM_ACTIONS];
        logits.copy_from_slice(logits_data);

        let probs = masked_softmax(&logits, mask);
        let top_actions = rank_legal_actions(&logits, mask, &probs, top_k);

        Ok(PolicyPrediction {
            value,
            probs: probs.to_vec(),
            top_actions,
            backend_name: self.backend_name.clone(),
        })
    }
}

/// Policy backend supporting either a loaded ONNX model or a zero-dependency uniform preview fallback.
pub enum PolicyRunner {
    Onnx(OnnxPolicyEngine),
    UniformFallback,
}

impl PolicyRunner {
    pub fn backend_name(&self) -> &str {
        match self {
            Self::Onnx(engine) => &engine.backend_name,
            Self::UniformFallback => "No Model (Uniform Legal Preview)",
        }
    }

    pub fn model_preset(&self) -> Option<&str> {
        match self {
            Self::Onnx(engine) => engine.model_preset(),
            Self::UniformFallback => None,
        }
    }

    pub fn evaluate(
        &mut self,
        obs: &[f32; OBS_DIM],
        mask: &[bool; NUM_ACTIONS],
        top_k: usize,
    ) -> Result<PolicyPrediction, String> {
        match self {
            Self::Onnx(engine) => engine.evaluate(obs, mask, top_k),
            Self::UniformFallback => {
                let logits = [0.0f32; NUM_ACTIONS];
                let probs = masked_softmax(&logits, mask);
                let top_actions = rank_legal_actions(&logits, mask, &probs, top_k);
                Ok(PolicyPrediction {
                    value: 0.0,
                    probs: probs.to_vec(),
                    top_actions,
                    backend_name: self.backend_name().to_string(),
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_softmax_handles_extreme_inf_nan_and_empty_mask() {
        let mut logits = [1000.0f32; NUM_ACTIONS];
        let mut mask = [false; NUM_ACTIONS];
        mask[24] = true;
        mask[25] = true;
        logits[24] = -500.0;
        logits[25] = -500.0;

        let probs = masked_softmax(&logits, &mask);
        assert!((probs[24] - 0.5).abs() < 1e-6);
        assert!((probs[25] - 0.5).abs() < 1e-6);
        for (i, &p) in probs.iter().enumerate() {
            if i != 24 && i != 25 {
                assert_eq!(p, 0.0, "illegal action {i} leaked probability {p}");
            }
        }

        // +Inf legal logit takes full mass instead of 0.0.
        logits[24] = f32::INFINITY;
        logits[25] = 1.0;
        let probs_inf = masked_softmax(&logits, &mask);
        assert_eq!(probs_inf[24], 1.0);
        assert_eq!(probs_inf[25], 0.0);

        // NaN legal logit falls back uniformly without NaN output.
        logits[24] = f32::NAN;
        let probs_nan = masked_softmax(&logits, &mask);
        assert!((probs_nan[24] - 0.5).abs() < 1e-6);
        assert!((probs_nan[25] - 0.5).abs() < 1e-6);

        // All-false mask (Terminal) must return all 0.0 with no NaNs.
        let empty = masked_softmax(&logits, &[false; NUM_ACTIONS]);
        assert!(empty.iter().all(|&p| p == 0.0));
    }

    #[test]
    fn rank_legal_actions_orders_descending_and_sorts_nan_last() {
        let mut logits = [0.0f32; NUM_ACTIONS];
        let mut mask = [false; NUM_ACTIONS];
        mask[4] = true;
        mask[5] = true;
        mask[8] = true;
        logits[4] = f32::NAN;
        logits[5] = 2.0;
        logits[8] = 1.0;
        let mut probs = [0.0f32; NUM_ACTIONS];
        probs[4] = f32::NAN;
        probs[5] = 0.7;
        probs[8] = 0.3;
        let top2 = rank_legal_actions(&logits, &mask, &probs, 2);
        assert_eq!(top2.len(), 2);
        assert_eq!(top2[0].action_id, 5);
        assert_eq!(top2[1].action_id, 8);
    }
}
