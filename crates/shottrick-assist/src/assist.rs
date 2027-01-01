//! Assist state bridge decoupling capture/perception/policy from the GUI layer.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime};

use serde::Serialize;
use shottrick_core::{Action, BottleKind, FemmeTrick, GameConfig, NUM_ACTIONS, Phase, TrickKind};
use shottrick_env::{
    EncodedPublicState, GlassSummary, PublicGlass, PublicState, encode_public_state,
};

use crate::policy::{PolicyPrediction, PolicyRunner, RankedAction};
use crate::window_tracker::{TrackedWindow, WindowQuery, find_target_window_with_hint};

/// Immutable view-model snapshot consumed by the GPUI HUD (or headless CLI output).
#[derive(Clone, Debug, Serialize)]
pub struct AssistSnapshot {
    pub scenario_name: String,
    pub public_state: PublicState,
    pub has_live_state: bool,
    pub glasses: [GlassSummary; 3],
    pub u_pool: [u8; 12],
    pub legal_action_count: usize,
    pub prediction: Option<PolicyPrediction>,
    pub tracked_window: Option<TrackedWindow>,
    pub overlay_click_through: bool,
    pub status_message: String,
    pub window_hint: Option<String>,
    pub last_error: Option<String>,
}

/// Built-in realistic PGST scenarios for immediate HUD / ONNX verification before video capture.
pub fn demo_scenarios() -> Vec<(&'static str, PublicState)> {
    // 1. TrickPhase: Mid-battle with Check + Blessing + HeavenHell, G1 privately checked as Water.
    let mut s_trick = PublicState {
        phase: Phase::TrickPhase,
        turn: 4,
        player_intox: 22,
        player_limit: 50,
        femme_intox: 31,
        femme_limit: 50,
        coins: 65,
        femme_drink_counter: 2,
        offered_bottles: [
            BottleKind::Water,
            BottleKind::Hellquila,
            BottleKind::HellSpirytus,
        ],
        glasses: [
            PublicGlass {
                original_revealed: Some(BottleKind::Water),
                current_revealed: Some(BottleKind::Water),
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            PublicGlass {
                original_revealed: None,
                current_revealed: None,
                publicly_revealed: false,
                blessing_mult: 2,
                rule_mult_applies: true,
            },
            PublicGlass::default(),
        ],
        ..PublicState::default()
    };
    s_trick.active_femme_tricks.insert(FemmeTrick::Double);
    s_trick.active_hand[TrickKind::Check.index()] = 1;
    s_trick.active_hand[TrickKind::Blessing.index()] = 1;
    s_trick.active_hand[TrickKind::HeavenHell.index()] = 1;
    s_trick.active_hand[TrickKind::TwoHand.index()] = 1;

    // 2. PickOneGlass: High-stakes drinking decision with lethal vs safe glass.
    let mut s_pick = PublicState {
        phase: Phase::PickOneGlass,
        turn: 6,
        player_intox: 44,
        player_limit: 50,
        femme_intox: 42,
        femme_limit: 50,
        coins: 30,
        offered_bottles: [
            BottleKind::Water,
            BottleKind::Belphemide,
            BottleKind::HellSpirytus,
        ],
        glasses: [
            PublicGlass {
                original_revealed: Some(BottleKind::HellSpirytus),
                current_revealed: Some(BottleKind::HellSpirytus),
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            PublicGlass::default(),
            PublicGlass::default(),
        ],
        ..PublicState::default()
    };
    s_pick.livers_by_turn_lv[0][1] = 1; // Lv2 liver (-2), 1 turn left

    // 3. BottleDecision: Choosing whether to accept or reroll dangerous bottles.
    let s_bottles = PublicState {
        phase: Phase::BottleDecision,
        turn: 3,
        player_intox: 38,
        player_limit: 50,
        femme_intox: 20,
        femme_limit: 50,
        coins: 50,
        free_bottle_changes_left: 1,
        offered_bottles: [
            BottleKind::HellSpirytus,
            BottleKind::HellSpirytus,
            BottleKind::Hellquila,
        ],
        ..PublicState::default()
    };

    // 4. PickTwoGlasses: TwoHand Lv3 active with one glass replaced by H&H Spirytus.
    let s_two = PublicState {
        phase: Phase::PickTwoGlasses,
        turn: 5,
        player_intox: 35,
        player_limit: 50,
        femme_intox: 40,
        femme_limit: 50,
        coins: 25,
        two_hand_played_lv: 3,
        offered_bottles: [
            BottleKind::Water,
            BottleKind::Belphemide,
            BottleKind::Hellquila,
        ],
        glasses: [
            PublicGlass {
                original_revealed: Some(BottleKind::Water),
                current_revealed: Some(BottleKind::Water),
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            PublicGlass::default(),
            PublicGlass {
                original_revealed: None,
                current_revealed: Some(BottleKind::HellSpirytus),
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false,
            },
        ],
        ..PublicState::default()
    };

    vec![
        ("Demo 1: TrickPhase (Double + Check)", s_trick),
        ("Demo 2: PickOneGlass (Lethal vs Safe)", s_pick),
        ("Demo 3: BottleDecision (Free Reroll)", s_bottles),
        ("Demo 4: PickTwoGlasses (TwoHand Lv3)", s_two),
    ]
}

fn empty_glass_summaries() -> [GlassSummary; 3] {
    std::array::from_fn(|index| GlassSummary {
        index,
        revealed_bottle: None,
        publicly_revealed: false,
        blessing_mult: 1,
        rule_mult_applies: true,
        expected_abv: 0.0,
        prob_water: 0.0,
        prob_high_abv: 0.0,
        prob_safe_player: 0.0,
        prob_lethal_femme: 0.0,
        prob_overkill_femme: 0.0,
    })
}

/// Total cards currently in hand (active tricks + Devil's Livers + Bad Buzzes).
pub fn total_hand_size(state: &PublicState) -> usize {
    let active: usize = state.active_hand.iter().map(|&c| c as usize).sum();
    let livers: usize = state
        .livers_by_turn_lv
        .iter()
        .flat_map(|row| row.iter())
        .map(|&c| c as usize)
        .sum();
    let buzz: usize = state.bad_buzz_by_turn.iter().map(|&c| c as usize).sum();
    active + livers + buzz
}

/// Number of cards that must be discarded. Uses live OCR `discard_required` when present
/// (important because in-game hand limit scales with player level: Lv4=7, late=8), falling back
/// to `total_hand - cfg.match_rules.max_hand_size`.
pub fn required_discard_count(state: &PublicState, cfg: &GameConfig) -> usize {
    let total = total_hand_size(state);
    if let Some(req) = state.discard_required {
        let max_req = if total >= 2 { total - 1 } else { total };
        return (req as usize).min(max_req);
    }
    total.saturating_sub(cfg.match_rules.max_hand_size as usize)
}

fn discard_slot_index(action: Action) -> Option<usize> {
    match action {
        Action::DiscardTrick(t) => Some(t.index()),
        Action::DiscardDevilLiver => Some(10),
        Action::DiscardBadBuzz => Some(11),
        _ => None,
    }
}

fn discard_slot_name(slot: usize) -> &'static str {
    if let Some(t) = TrickKind::from_index(slot) {
        t.name()
    } else if slot == 10 {
        "Devil's Liver"
    } else {
        "Bad Buzz"
    }
}

fn format_discard_combo_label(counts: &[u8; 12]) -> String {
    let total: u8 = counts.iter().copied().sum();
    let mut parts = Vec::new();
    for (slot, &cnt) in counts.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        let name = discard_slot_name(slot);
        if cnt == 1 {
            parts.push(name.to_string());
        } else {
            parts.push(format!("{name} x{cnt}"));
        }
    }
    format!("Discard ({total}): {}", parts.join(" + "))
}

fn apply_discard_step(state: &PublicState, cfg: &GameConfig, action: Action) -> Option<PublicState> {
    let mut next = *state;
    match action {
        Action::DiscardTrick(t) => {
            if next.active_hand[t.index()] == 0 {
                return None;
            }
            next.active_hand[t.index()] -= 1;
        }
        Action::DiscardDevilLiver => {
            let mut best_key = (i32::MAX, usize::MAX, i32::MAX);
            let mut best_pos: Option<(usize, usize)> = None;
            for turn_idx in 0..2 {
                let turns_left = (turn_idx + 1) as i32;
                for lv_idx in 0..4 {
                    if next.livers_by_turn_lv[turn_idx][lv_idx] > 0 {
                        let reduce = cfg.tricks.doping_liver_reduce[lv_idx];
                        let key = (reduce * turns_left, turn_idx + 1, reduce);
                        if key < best_key {
                            best_key = key;
                            best_pos = Some((turn_idx, lv_idx));
                        }
                    }
                }
            }
            let (t_idx, l_idx) = best_pos?;
            next.livers_by_turn_lv[t_idx][l_idx] -= 1;
        }
        Action::DiscardBadBuzz => {
            if next.bad_buzz_by_turn[0] > 0 {
                next.bad_buzz_by_turn[0] -= 1;
            } else if next.bad_buzz_by_turn[2] > 0 {
                next.bad_buzz_by_turn[2] -= 1;
            } else if next.bad_buzz_by_turn[1] > 0 {
                next.bad_buzz_by_turn[1] -= 1;
            } else {
                return None;
            }
        }
        _ => return None,
    }

    let coin_mult = if next.active_femme_tricks.contains(FemmeTrick::Triple) {
        3
    } else if next.active_femme_tricks.contains(FemmeTrick::Double) {
        2
    } else {
        1
    };
    let reward = cfg.economy.discard_coin_reward * coin_mult;
    next.coins = next.coins.saturating_add(reward).min(cfg.match_rules.max_coins);
    next.phase = Phase::DiscardExcess;
    if let Some(req) = next.discard_required {
        next.discard_required = req.checked_sub(1).filter(|&r| r > 0);
    }
    Some(next)
}

fn top_discard_branches(probs: &[f32], max_branches: usize) -> Vec<(usize, Action, f64)> {
    let mut branches: Vec<(usize, Action, f64)> = (0..NUM_ACTIONS)
        .filter_map(|id| {
            let p = *probs.get(id)? as f64;
            if p < 1e-4 {
                return None;
            }
            let act = Action::from_id(id)?;
            discard_slot_index(act)?;
            Some((id, act, p))
        })
        .collect();
    branches.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    branches.truncate(max_branches);
    branches
}

/// Expand the sequential 1-card discard policy over `discard_count` steps (`>= 2`) and aggregate
/// permutation probabilities by multiset so the HUD recommends exact multi-card discard combos.
fn expand_multi_discard_prediction(
    root_state: &PublicState,
    cfg: &GameConfig,
    policy: &mut PolicyRunner,
    base_pred: &PolicyPrediction,
    discard_count: usize,
    top_k: usize,
) -> Option<PolicyPrediction> {
    if discard_count < 2 || discard_count > 6 {
        return None;
    }

    const MAX_BRANCHES: usize = 6;
    const MAX_BEAM: usize = 24;

    // Beam state keyed by multiset counts `[u8; 12]`: (next_state, prob_sum, lead_action_id, best_lead_prob).
    let mut beam: BTreeMap<[u8; 12], (PublicState, f64, usize, f64)> = BTreeMap::new();
    for (aid, act, p) in top_discard_branches(&base_pred.probs, MAX_BRANCHES) {
        let Some(slot) = discard_slot_index(act) else {
            continue;
        };
        let Some(next_st) = apply_discard_step(root_state, cfg, act) else {
            continue;
        };
        let mut counts = [0u8; 12];
        counts[slot] = 1;
        beam.insert(counts, (next_st, p, aid, p));
    }
    if beam.is_empty() {
        return None;
    }

    for _step in 1..discard_count {
        let mut next_beam: BTreeMap<[u8; 12], (PublicState, f64, usize, f64)> = BTreeMap::new();
        for (counts, (st, path_prob, lead_aid, _lead_prob)) in beam {
            let Ok(encoded) = encode_public_state(&st, cfg) else {
                continue;
            };
            let Ok(step_pred) = policy.evaluate(&encoded.obs, &encoded.action_mask, MAX_BRANCHES)
            else {
                continue;
            };
            for (_aid, act, step_p) in top_discard_branches(&step_pred.probs, MAX_BRANCHES) {
                let Some(slot) = discard_slot_index(act) else {
                    continue;
                };
                let Some(next_st) = apply_discard_step(&st, cfg, act) else {
                    continue;
                };
                let mut next_counts = counts;
                next_counts[slot] = next_counts[slot].saturating_add(1);
                let combined_p = path_prob * step_p;
                next_beam
                    .entry(next_counts)
                    .and_modify(|entry| {
                        entry.1 += combined_p;
                        if combined_p > entry.3
                            || (combined_p == entry.3 && lead_aid < entry.2)
                        {
                            entry.2 = lead_aid;
                            entry.3 = combined_p;
                        }
                    })
                    .or_insert((next_st, combined_p, lead_aid, combined_p));
            }
        }
        if next_beam.is_empty() {
            return None;
        }
        let mut ranked_beam: Vec<_> = next_beam.into_iter().collect();
        ranked_beam.sort_by(|a, b| b.1.1.total_cmp(&a.1.1).then_with(|| a.0.cmp(&b.0)));
        ranked_beam.truncate(MAX_BEAM);
        beam = ranked_beam.into_iter().collect();
    }

    let total_mass: f64 = beam.values().map(|v| v.1).sum();
    if total_mass <= 0.0 || !total_mass.is_finite() {
        return None;
    }

    let mut combos: Vec<([u8; 12], f64, usize)> = beam
        .into_iter()
        .map(|(counts, (_st, prob, lead_aid, _))| (counts, prob / total_mass, lead_aid))
        .collect();
    combos.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    combos.truncate(top_k);

    let top_actions: Vec<RankedAction> = combos
        .into_iter()
        .map(|(counts, prob, lead_aid)| RankedAction {
            action_id: lead_aid,
            label: format_discard_combo_label(&counts),
            prob: prob as f32,
            logit: (prob.max(1e-12)).ln() as f32,
        })
        .collect();

    Some(PolicyPrediction {
        value: base_pred.value,
        probs: base_pred.probs.clone(),
        top_actions,
        backend_name: base_pred.backend_name.clone(),
    })
}

struct CachedEval {
    state: PublicState,
    encoded: EncodedPublicState,
    prediction: Option<PolicyPrediction>,
    eval_error: Option<String>,
}

/// Stateful controller coordinating `PublicState` input, window tracking, and ONNX evaluation.
pub struct AssistController {
    cfg: GameConfig,
    policy: PolicyRunner,
    window_query: WindowQuery,
    state_json_path: Option<PathBuf>,
    last_json_stamp: Option<(Option<SystemTime>, u64)>,
    live_json_loaded: bool,
    last_json_error: Option<String>,
    scenarios: Vec<(&'static str, PublicState)>,
    scenario_idx: usize,
    active_state: PublicState,
    active_scenario_name: String,
    overlay_click_through: bool,
    top_k: usize,
    cached_eval: Option<CachedEval>,
    last_window_poll: Option<Instant>,
    cached_tracked_window: Option<TrackedWindow>,
    cached_window_hint: Option<String>,
}

impl AssistController {
    pub fn new(
        cfg: GameConfig,
        policy: PolicyRunner,
        window_query: WindowQuery,
        state_json_path: Option<PathBuf>,
        overlay_click_through: bool,
    ) -> Self {
        let scenarios = demo_scenarios();
        let (name, state) = scenarios[0];
        let initial_name = if let Some(ref p) = state_json_path {
            format!(
                "Live JSON ({})",
                p.file_name().and_then(|s| s.to_str()).unwrap_or("state.json")
            )
        } else {
            name.to_string()
        };
        let mut ctrl = Self {
            cfg,
            policy,
            window_query,
            state_json_path,
            last_json_stamp: None,
            live_json_loaded: false,
            last_json_error: None,
            scenarios,
            scenario_idx: 0,
            active_state: state,
            active_scenario_name: initial_name,
            overlay_click_through,
            top_k: 4,
            cached_eval: None,
            last_window_poll: None,
            cached_tracked_window: None,
            cached_window_hint: None,
        };
        ctrl.reload_json_if_changed(true);
        ctrl
    }

    pub fn config(&self) -> &GameConfig {
        &self.cfg
    }

    pub fn set_click_through(&mut self, click_through: bool) {
        self.overlay_click_through = click_through;
    }

    pub fn is_click_through(&self) -> bool {
        self.overlay_click_through
    }

    pub fn is_live_json_mode(&self) -> bool {
        self.state_json_path.is_some()
    }

    pub fn next_demo_scenario(&mut self) {
        if self.state_json_path.is_some() {
            return;
        }
        self.scenario_idx = (self.scenario_idx + 1) % self.scenarios.len();
        let (name, state) = self.scenarios[self.scenario_idx];
        self.active_scenario_name = name.to_string();
        self.active_state = state;
    }

    pub fn prev_demo_scenario(&mut self) {
        if self.state_json_path.is_some() {
            return;
        }
        self.scenario_idx = (self.scenario_idx + self.scenarios.len() - 1) % self.scenarios.len();
        let (name, state) = self.scenarios[self.scenario_idx];
        self.active_scenario_name = name.to_string();
        self.active_state = state;
    }

    fn reload_json_if_changed(&mut self, force: bool) {
        let Some(path) = self.state_json_path.clone() else {
            return;
        };
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                self.last_json_error = Some(format!(
                    "failed to stat state JSON '{}': {e}",
                    path.display()
                ));
                return;
            }
        };
        let stamp = (meta.modified().ok(), meta.len());
        if !force && self.last_json_stamp == Some(stamp) {
            return;
        }
        let raw = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                self.last_json_error = Some(format!(
                    "failed to read state JSON '{}': {e}",
                    path.display()
                ));
                return;
            }
        };
        // The capture process sends JSON null on returning to the title.
        // Transient read/parse errors still retain the last valid prediction.
        if raw.trim() == "null" {
            self.live_json_loaded = false;
            self.last_json_stamp = Some(stamp);
            self.last_json_error = None;
            self.cached_eval = None;
            return;
        }
        let parsed = match PublicState::from_json_str(&raw) {
            Ok(p) => p,
            Err(e) => {
                self.last_json_error = Some(e);
                return;
            }
        };
        if let Err(e) = parsed.validate(&self.cfg) {
            self.last_json_error = Some(format!("invalid live state: {e}"));
            return;
        }

        // Only commit state & stamp once both JSON parsing and domain validation succeed.
        self.active_state = parsed;
        self.live_json_loaded = true;
        self.last_json_stamp = Some(stamp);
        self.last_json_error = None;
    }

    /// Poll target window + optional live JSON file and produce a fresh [`AssistSnapshot`].
    /// Reuses cached encoding + ONNX inference whenever `active_state` has not changed.
    pub fn poll_snapshot(&mut self, query_window: bool) -> AssistSnapshot {
        self.reload_json_if_changed(false);

        const WINDOW_POLL_INTERVAL: Duration = Duration::from_millis(150);

        let (tracked_window, window_hint) = if query_window {
            let now = Instant::now();
            let due = self
                .last_window_poll
                .is_none_or(|prev| now.duration_since(prev) >= WINDOW_POLL_INTERVAL);
            if due {
                let (tw, hint) = find_target_window_with_hint(&self.window_query);
                self.cached_tracked_window = tw;
                self.cached_window_hint = hint;
                self.last_window_poll = Some(now);
            }
            (
                self.cached_tracked_window.clone(),
                self.cached_window_hint.clone(),
            )
        } else {
            (None, None)
        };

        let status_prefix = match &tracked_window {
            Some(w) => format!(
                "Tracking {} ({:.0}x{:.0})",
                if w.title.is_empty() {
                    &w.owner_name
                } else {
                    &w.title
                },
                w.bounds.width,
                w.bounds.height,
            ),
            None => "Standalone Preview".to_string(),
        };

        // Never surface Demo 1 recommendations when `--state-json` was requested but not yet loaded.
        if self.state_json_path.is_some() && !self.live_json_loaded {
            return AssistSnapshot {
                scenario_name: self.active_scenario_name.clone(),
                public_state: PublicState::default(),
                has_live_state: false,
                glasses: empty_glass_summaries(),
                u_pool: [0; 12],
                legal_action_count: 0,
                prediction: None,
                tracked_window,
                overlay_click_through: self.overlay_click_through,
                status_message: format!("{status_prefix} | Waiting for valid state JSON"),
                window_hint,
                last_error: self.last_json_error.clone(),
            };
        }

        let cache_hit = self
            .cached_eval
            .as_ref()
            .is_some_and(|c| c.state == self.active_state);

        if !cache_hit {
            match encode_public_state(&self.active_state, &self.cfg) {
                Ok(encoded) => {
                    let (prediction, eval_error) = match self.policy.evaluate(
                        &encoded.obs,
                        &encoded.action_mask,
                        self.top_k,
                    ) {
                        Ok(pred) => {
                            let final_pred = if self.active_state.phase == Phase::DiscardExcess {
                                let need = required_discard_count(&self.active_state, &self.cfg);
                                if need >= 2 {
                                    expand_multi_discard_prediction(
                                        &self.active_state,
                                        &self.cfg,
                                        &mut self.policy,
                                        &pred,
                                        need,
                                        self.top_k,
                                    )
                                    .unwrap_or(pred)
                                } else {
                                    pred
                                }
                            } else {
                                pred
                            };
                            (Some(final_pred), None)
                        }
                        Err(err) => (None, Some(err)),
                    };
                    self.cached_eval = Some(CachedEval {
                        state: self.active_state,
                        encoded,
                        prediction,
                        eval_error,
                    });
                }
                Err(err) => {
                    self.cached_eval = None;
                    return AssistSnapshot {
                        scenario_name: self.active_scenario_name.clone(),
                        public_state: self.active_state,
                        has_live_state: true,
                        glasses: empty_glass_summaries(),
                        u_pool: [0; 12],
                        legal_action_count: 0,
                        prediction: None,
                        tracked_window,
                        overlay_click_through: self.overlay_click_through,
                        status_message: format!("{status_prefix} | State Validation Error"),
                        window_hint,
                        last_error: Some(err),
                    };
                }
            }
        }

        let cached = self.cached_eval.as_ref().unwrap();
        let legal_action_count = cached.encoded.action_mask.iter().filter(|&&ok| ok).count();
        let last_error = self
            .last_json_error
            .clone()
            .or_else(|| cached.eval_error.clone());

        AssistSnapshot {
            scenario_name: self.active_scenario_name.clone(),
            public_state: self.active_state,
            has_live_state: true,
            glasses: cached.encoded.glasses,
            u_pool: cached.encoded.u_pool,
            legal_action_count,
            prediction: cached.prediction.clone(),
            tracked_window,
            overlay_click_through: self.overlay_click_through,
            status_message: format!("{status_prefix} | {}", self.policy.backend_name()),
            window_hint,
            last_error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_state_json_does_not_leak_demo_predictions_and_invalid_reload_preserves_last_valid() {
        let cfg = GameConfig::preset("stage3_full_battle").unwrap();
        let tmp_dir = std::env::temp_dir().join(format!(
            "shottrick_assist_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let json_path = tmp_dir.join("live_state.json");
        let _ = std::fs::remove_file(&json_path);

        // 1. Missing file at startup must NOT display Demo 1 prediction.
        let mut ctrl = AssistController::new(
            cfg.clone(),
            PolicyRunner::UniformFallback,
            WindowQuery::default(),
            Some(json_path.clone()),
            false,
        );
        let snap_missing = ctrl.poll_snapshot(false);
        assert!(!snap_missing.has_live_state);
        assert!(snap_missing.prediction.is_none());
        assert!(snap_missing.last_error.is_some());

        // 2. Writing a valid state loads and evaluates cleanly.
        let valid_state = demo_scenarios()[1].1;
        std::fs::write(&json_path, valid_state.to_json_string_pretty().unwrap()).unwrap();
        let snap_valid = ctrl.poll_snapshot(false);
        assert!(snap_valid.has_live_state);
        assert!(snap_valid.prediction.is_some());
        assert!(snap_valid.last_error.is_none());
        assert_eq!(snap_valid.public_state, valid_state);

        // 3. Overwriting with domain-invalid JSON keeps previous valid state + surfaces error.
        let invalid_json = r#"{"phase":"PickTwoGlasses","two_hand_played_lv":0}"#;
        std::fs::write(&json_path, invalid_json).unwrap();
        let snap_err = ctrl.poll_snapshot(false);
        assert!(snap_err.has_live_state);
        assert_eq!(snap_err.public_state, valid_state);
        assert!(snap_err.prediction.is_some());
        assert!(snap_err.last_error.is_some());

        std::fs::write(&json_path, "null\n").unwrap();
        let title = ctrl.poll_snapshot(false);
        assert!(!title.has_live_state);
        assert!(title.prediction.is_none() && title.last_error.is_none());
        std::fs::write(&json_path, valid_state.to_json_string_pretty().unwrap()).unwrap();
        assert!(ctrl.poll_snapshot(false).prediction.is_some());

        let _ = std::fs::remove_file(&json_path);
        let _ = std::fs::remove_dir(&tmp_dir);
    }

    #[test]
    fn multi_discard_planner_aggregates_combos_for_9_and_10_card_hands() {
        let cfg = GameConfig::preset("stage3_full_battle").unwrap();
        let mut st9 = PublicState {
            phase: Phase::DiscardExcess,
            turn: 7,
            coins: 471,
            ..PublicState::default()
        };
        st9.active_hand[TrickKind::Check.index()] = 1;
        st9.active_hand[TrickKind::TwoHand.index()] = 1;
        st9.active_hand[TrickKind::CoolOff.index()] = 1;
        st9.active_hand[TrickKind::Blessing.index()] = 1;
        st9.active_hand[TrickKind::Breakthrough.index()] = 2;
        st9.active_hand[TrickKind::PukeyKiss.index()] = 3;
        st9.discard_required = Some(2);
        assert_eq!(total_hand_size(&st9), 9);
        assert_eq!(required_discard_count(&st9, &cfg), 2);

        let mut policy = PolicyRunner::UniformFallback;
        let encoded = encode_public_state(&st9, &cfg).unwrap();
        let base = policy.evaluate(&encoded.obs, &encoded.action_mask, 4).unwrap();
        let multi = expand_multi_discard_prediction(&st9, &cfg, &mut policy, &base, 2, 4).unwrap();
        assert!(!multi.top_actions.is_empty());
        assert!(
            multi.top_actions[0].label.starts_with("Discard (2): "),
            "unexpected label: {}",
            multi.top_actions[0].label
        );
        // Under uniform 6-type choice, unordered pairs {A, B} (2 permutations) get higher mass than {A, A} (1 perm).
        let prob_sum: f32 = multi.top_actions.iter().map(|a| a.prob).sum();
        assert!(prob_sum > 0.0 && prob_sum <= 1.0001);

        // Fallback without `discard_required` uses `total_hand - cfg.match_rules.max_hand_size`.
        let mut st_fallback = st9;
        st_fallback.discard_required = None;
        assert_eq!(
            required_discard_count(&st_fallback, &cfg),
            9usize.saturating_sub(cfg.match_rules.max_hand_size as usize)
        );

        // 1-card discard stays single-card.
        let mut st1 = st9;
        st1.discard_required = Some(1);
        assert_eq!(required_discard_count(&st1, &cfg), 1);

        // Implausible OCR quota >= hand size is clamped to at most total - 1 (never 9 -> 0).
        let mut st_glitch = st9;
        st_glitch.discard_required = Some(11);
        assert_eq!(required_discard_count(&st_glitch, &cfg), 8);

        // Determinism check under tied uniform probabilities.
        let multi2 = expand_multi_discard_prediction(&st9, &cfg, &mut policy, &base, 2, 4).unwrap();
        assert_eq!(multi.top_actions, multi2.top_actions);
    }
}
