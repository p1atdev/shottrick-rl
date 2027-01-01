//! PyO3 + NumPy bindings for `shottrick-env` with GIL release, exact 2D shape checks, and zero-alloc `step_into`.

use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray1,
    PyReadwriteArray2,
};
use shottrick_core::{
    Action, BottleKind, FemmeTrick, GameConfig, NUM_ACTIONS, Outcome, PRESET_NAMES, TrickKind,
};
use shottrick_env::{
    OBS_DIM, PublicState, StepBatchOut, VecEnv, encode_public_state as encode_public_state_rs,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::ThreadPool;

type ResetOut<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<bool>>);
type ResetSlotOut<'py> = (Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<bool>>);
type PublicEncodeOut<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<bool>>,
    String,
);

fn resolve_game_config(
    preset: Option<&str>,
    config_path: Option<&str>,
    config_toml: Option<&str>,
) -> PyResult<GameConfig> {
    match (config_path, config_toml, preset) {
        (Some(_), Some(_), _) => Err(PyValueError::new_err(
            "specify at most one of config_path or config_toml",
        )),
        (Some(path), None, p) => GameConfig::from_file(path, p).map_err(PyValueError::new_err),
        (None, Some(toml_str), p) => {
            GameConfig::from_toml_str(toml_str, p).map_err(PyValueError::new_err)
        }
        (None, None, Some(p)) => GameConfig::preset(p).map_err(PyValueError::new_err),
        (None, None, None) => Ok(GameConfig::default()),
    }
}

/// High-throughput Rust vectorized environment for PUKEY GODDESS SHOT TRICK (PGST).
#[pyclass(module = "shottrick")]
pub struct ShotTrickVecEnv {
    inner: VecEnv,
    action_buf: Vec<usize>,
    pool: Option<ThreadPool>,
}

#[pymethods]
impl ShotTrickVecEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        seed = 42,
        preset = None,
        config_path = None,
        config_toml = None,
        auto_reset = true,
        num_threads = None,
        parallel_threshold = 64
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        seed: u64,
        preset: Option<&str>,
        config_path: Option<&str>,
        config_toml: Option<&str>,
        auto_reset: bool,
        num_threads: Option<usize>,
        parallel_threshold: usize,
    ) -> PyResult<Self> {
        let cfg = resolve_game_config(preset, config_path, config_toml)?;

        let mut inner =
            VecEnv::new(cfg, num_envs, seed, auto_reset).map_err(PyValueError::new_err)?;
        inner.set_parallel_threshold(parallel_threshold);

        let pool = match num_threads {
            Some(0) => {
                return Err(PyValueError::new_err("num_threads must be >= 1"));
            }
            Some(n) => {
                let tp = rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .map_err(|e| PyValueError::new_err(format!("failed to build thread pool: {e}")))?;
                Some(tp)
            }
            None => None,
        };

        Ok(Self {
            inner,
            action_buf: vec![0usize; num_envs],
            pool,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        OBS_DIM
    }

    #[getter]
    fn num_actions(&self) -> usize {
        NUM_ACTIONS
    }

    #[getter]
    fn auto_reset(&self) -> bool {
        self.inner.auto_reset()
    }

    /// Reset all environments and return fresh `(obs, action_masks)` NumPy arrays.
    /// When `seed=None`, advances each slot's episode counter to sample fresh episodes.
    #[pyo3(signature = (seed = None))]
    fn reset<'py>(&mut self, py: Python<'py>, seed: Option<u64>) -> PyResult<ResetOut<'py>> {
        let n = self.inner.num_envs();
        let mut obs = vec![0.0f32; n * OBS_DIM];
        let mut masks = vec![false; n * NUM_ACTIONS];

        let inner = &mut self.inner;
        let pool = &self.pool;
        let res = py.detach(|| match pool {
            Some(tp) => tp.install(|| inner.reset_all_into(seed, &mut obs, &mut masks)),
            None => inner.reset_all_into(seed, &mut obs, &mut masks),
        });
        res.map_err(PyValueError::new_err)?;

        let obs_arr = PyArray1::from_vec(py, obs)
            .reshape([n, OBS_DIM])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mask_arr = PyArray1::from_vec(py, masks)
            .reshape([n, NUM_ACTIONS])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((obs_arr, mask_arr))
    }

    /// Reset all environments directly into pre-allocated C-contiguous `(num_envs, OBS_DIM)` / `(num_envs, NUM_ACTIONS)` arrays.
    #[pyo3(signature = (obs, action_masks, seed = None))]
    fn reset_into(
        &mut self,
        py: Python<'_>,
        mut obs: PyReadwriteArray2<'_, f32>,
        mut action_masks: PyReadwriteArray2<'_, bool>,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        check_c_2d("obs", &obs, n, OBS_DIM)?;
        check_c_2d("action_masks", &action_masks, n, NUM_ACTIONS)?;

        let obs_slice = obs
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("obs must be C-contiguous float32"))?;
        let mask_slice = action_masks
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("action_masks must be C-contiguous bool"))?;

        let inner = &mut self.inner;
        let pool = &self.pool;
        let res = py.detach(|| match pool {
            Some(tp) => tp.install(|| inner.reset_all_into(seed, obs_slice, mask_slice)),
            None => inner.reset_all_into(seed, obs_slice, mask_slice),
        });
        res.map_err(PyValueError::new_err)
    }

    /// Encode current observations and action masks without stepping.
    fn observe_into(
        &self,
        py: Python<'_>,
        mut obs: PyReadwriteArray2<'_, f32>,
        mut action_masks: PyReadwriteArray2<'_, bool>,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        check_c_2d("obs", &obs, n, OBS_DIM)?;
        check_c_2d("action_masks", &action_masks, n, NUM_ACTIONS)?;

        let obs_slice = obs
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("obs must be C-contiguous float32"))?;
        let mask_slice = action_masks
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("action_masks must be C-contiguous bool"))?;

        let inner = &self.inner;
        let pool = &self.pool;
        let res = py.detach(|| match pool {
            Some(tp) => tp.install(|| inner.observe_all_into(obs_slice, mask_slice)),
            None => inner.observe_all_into(obs_slice, mask_slice),
        });
        res.map_err(PyValueError::new_err)
    }

    /// Reset a single environment slot `idx` (essential when `auto_reset=False` with `num_envs > 1`).
    #[pyo3(signature = (idx, seed = None))]
    fn reset_slot<'py>(
        &mut self,
        py: Python<'py>,
        idx: usize,
        seed: Option<u64>,
    ) -> PyResult<ResetSlotOut<'py>> {
        let mut obs = [0.0f32; OBS_DIM];
        let mut mask = [false; NUM_ACTIONS];
        self.inner
            .reset_slot_into(idx, seed, &mut obs, &mut mask)
            .map_err(PyValueError::new_err)?;
        Ok((
            PyArray1::from_slice(py, &obs),
            PyArray1::from_slice(py, &mask),
        ))
    }

    /// Reset a single environment slot `idx` directly into row `idx` of `obs` and `action_masks`.
    #[pyo3(signature = (idx, obs, action_masks, seed = None))]
    fn reset_slot_into(
        &mut self,
        idx: usize,
        mut obs: PyReadwriteArray2<'_, f32>,
        mut action_masks: PyReadwriteArray2<'_, bool>,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        if idx >= n {
            return Err(PyValueError::new_err(format!(
                "slot index {idx} out of bounds (num_envs={n})"
            )));
        }
        check_c_2d("obs", &obs, n, OBS_DIM)?;
        check_c_2d("action_masks", &action_masks, n, NUM_ACTIONS)?;

        let obs_slice = obs
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("obs must be C-contiguous float32"))?;
        let mask_slice = action_masks
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("action_masks must be C-contiguous bool"))?;

        let obs_row: &mut [f32; OBS_DIM] = (&mut obs_slice[idx * OBS_DIM..(idx + 1) * OBS_DIM])
            .try_into()
            .unwrap();
        let mask_row: &mut [bool; NUM_ACTIONS] =
            (&mut mask_slice[idx * NUM_ACTIONS..(idx + 1) * NUM_ACTIONS])
                .try_into()
                .unwrap();

        self.inner
            .reset_slot_into(idx, seed, obs_row, mask_row)
            .map_err(PyValueError::new_err)
    }

    /// Zero-allocation vectorized step writing directly into caller-provided C-contiguous NumPy arrays.
    /// Releases the Python GIL during Rust parallel execution. Atomic on error (no partial mutations).
    #[allow(clippy::too_many_arguments)]
    fn step_into(
        &mut self,
        py: Python<'_>,
        actions: PyReadonlyArray1<'_, i64>,
        mut obs: PyReadwriteArray2<'_, f32>,
        mut action_masks: PyReadwriteArray2<'_, bool>,
        mut rewards: PyReadwriteArray1<'_, f32>,
        mut terminated: PyReadwriteArray1<'_, bool>,
        mut truncated: PyReadwriteArray1<'_, bool>,
        mut final_obs: PyReadwriteArray2<'_, f32>,
        mut has_final_obs: PyReadwriteArray1<'_, bool>,
        mut ep_returns: PyReadwriteArray1<'_, f32>,
        mut ep_lengths: PyReadwriteArray1<'_, u32>,
        mut ep_outcomes: PyReadwriteArray1<'_, u8>,
        mut ep_overkills: PyReadwriteArray1<'_, bool>,
        mut ep_coins: PyReadwriteArray1<'_, i32>,
        mut ep_rounds: PyReadwriteArray1<'_, u16>,
    ) -> PyResult<()> {
        let n = self.inner.num_envs();
        let act_slice = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be C-contiguous int64"))?;
        if act_slice.len() != n {
            return Err(PyValueError::new_err(format!(
                "actions len mismatch: got {}, expected {n}",
                act_slice.len()
            )));
        }
        // H1: Validate exact 2D shapes before flattening to slices.
        check_c_2d("obs", &obs, n, OBS_DIM)?;
        check_c_2d("action_masks", &action_masks, n, NUM_ACTIONS)?;
        check_c_2d("final_obs", &final_obs, n, OBS_DIM)?;

        for (i, &a) in act_slice.iter().enumerate() {
            if a < 0 || (a as usize) >= NUM_ACTIONS {
                return Err(PyValueError::new_err(format!(
                    "action[{i}] = {a} out of range 0..{NUM_ACTIONS}"
                )));
            }
            self.action_buf[i] = a as usize;
        }

        let obs_s = obs
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("obs must be C-contiguous"))?;
        let mask_s = action_masks
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("action_masks must be C-contiguous"))?;
        let rew_s = rewards
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("rewards must be C-contiguous"))?;
        let term_s = terminated
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("terminated must be C-contiguous"))?;
        let trunc_s = truncated
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("truncated must be C-contiguous"))?;
        let fobs_s = final_obs
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("final_obs must be C-contiguous"))?;
        let hfobs_s = has_final_obs
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("has_final_obs must be C-contiguous"))?;
        let eret_s = ep_returns
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("ep_returns must be C-contiguous"))?;
        let elen_s = ep_lengths
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("ep_lengths must be C-contiguous"))?;
        let eout_s = ep_outcomes
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("ep_outcomes must be C-contiguous"))?;
        let eok_s = ep_overkills
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("ep_overkills must be C-contiguous"))?;
        let ecoin_s = ep_coins
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("ep_coins must be C-contiguous"))?;
        let eround_s = ep_rounds
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("ep_rounds must be C-contiguous"))?;

        let inner = &mut self.inner;
        let action_buf = &self.action_buf;
        let pool = &self.pool;

        let res = py.detach(|| {
            let mut out = StepBatchOut {
                obs: obs_s,
                action_masks: mask_s,
                rewards: rew_s,
                terminated: term_s,
                truncated: trunc_s,
                final_obs: fobs_s,
                has_final_obs: hfobs_s,
                ep_returns: eret_s,
                ep_lengths: elen_s,
                ep_outcomes: eout_s,
                ep_overkills: eok_s,
                ep_coins: ecoin_s,
                ep_rounds: eround_s,
            };
            match pool {
                Some(tp) => tp.install(|| inner.step_batch_into(action_buf, &mut out)),
                None => inner.step_batch_into(action_buf, &mut out),
            }
        });
        res.map_err(PyValueError::new_err)
    }

    /// Ergonomic step returning a dictionary of freshly allocated NumPy arrays.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n = self.inner.num_envs();
        let act_slice = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be C-contiguous int64"))?;
        if act_slice.len() != n {
            return Err(PyValueError::new_err(format!(
                "actions len mismatch: got {}, expected {n}",
                act_slice.len()
            )));
        }
        for (i, &a) in act_slice.iter().enumerate() {
            if a < 0 || (a as usize) >= NUM_ACTIONS {
                return Err(PyValueError::new_err(format!(
                    "action[{i}] = {a} out of range 0..{NUM_ACTIONS}"
                )));
            }
            self.action_buf[i] = a as usize;
        }

        let mut obs = vec![0.0f32; n * OBS_DIM];
        let mut masks = vec![false; n * NUM_ACTIONS];
        let mut rewards = vec![0.0f32; n];
        let mut terminated = vec![false; n];
        let mut truncated = vec![false; n];
        let mut final_obs = vec![0.0f32; n * OBS_DIM];
        let mut has_final_obs = vec![false; n];
        let mut ep_returns = vec![0.0f32; n];
        let mut ep_lengths = vec![0u32; n];
        let mut ep_outcomes = vec![0u8; n];
        let mut ep_overkills = vec![false; n];
        let mut ep_coins = vec![0i32; n];
        let mut ep_rounds = vec![0u16; n];

        let inner = &mut self.inner;
        let action_buf = &self.action_buf;
        let pool = &self.pool;

        let res = py.detach(|| {
            let mut out = StepBatchOut {
                obs: &mut obs,
                action_masks: &mut masks,
                rewards: &mut rewards,
                terminated: &mut terminated,
                truncated: &mut truncated,
                final_obs: &mut final_obs,
                has_final_obs: &mut has_final_obs,
                ep_returns: &mut ep_returns,
                ep_lengths: &mut ep_lengths,
                ep_outcomes: &mut ep_outcomes,
                ep_overkills: &mut ep_overkills,
                ep_coins: &mut ep_coins,
                ep_rounds: &mut ep_rounds,
            };
            match pool {
                Some(tp) => tp.install(|| inner.step_batch_into(action_buf, &mut out)),
                None => inner.step_batch_into(action_buf, &mut out),
            }
        });
        res.map_err(PyValueError::new_err)?;

        let dict = PyDict::new(py);
        dict.set_item(
            "obs",
            PyArray1::from_vec(py, obs)
                .reshape([n, OBS_DIM])
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "action_masks",
            PyArray1::from_vec(py, masks)
                .reshape([n, NUM_ACTIONS])
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        )?;
        dict.set_item("rewards", rewards.into_pyarray(py))?;
        dict.set_item("terminated", terminated.into_pyarray(py))?;
        dict.set_item("truncated", truncated.into_pyarray(py))?;
        dict.set_item(
            "final_obs",
            PyArray1::from_vec(py, final_obs)
                .reshape([n, OBS_DIM])
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        )?;
        dict.set_item("has_final_obs", has_final_obs.into_pyarray(py))?;
        dict.set_item("ep_returns", ep_returns.into_pyarray(py))?;
        dict.set_item("ep_lengths", ep_lengths.into_pyarray(py))?;
        dict.set_item("ep_outcomes", ep_outcomes.into_pyarray(py))?;
        dict.set_item("ep_overkills", ep_overkills.into_pyarray(py))?;
        dict.set_item("ep_coins", ep_coins.into_pyarray(py))?;
        dict.set_item("ep_rounds", ep_rounds.into_pyarray(py))?;
        Ok(dict)
    }

    /// Return a human-readable ANSI state snapshot of slot `idx` (for debugging & rendering).
    #[pyo3(signature = (idx = 0))]
    fn render_slot(&self, idx: usize) -> PyResult<String> {
        let Some(st) = self.inner.get_state(idx) else {
            return Err(PyValueError::new_err(format!(
                "slot index {idx} out of bounds (num_envs={})",
                self.inner.num_envs()
            )));
        };
        let cfg = self.inner.config();
        let obs_phase = st.observable_phase();
        let proposed_ft: Vec<&str> = FemmeTrick::ALL
            .iter()
            .filter(|&&ft| st.proposed_femme_tricks.contains(ft))
            .map(|ft| ft.name())
            .collect();
        let active_ft: Vec<&str> = FemmeTrick::ALL
            .iter()
            .filter(|&&ft| st.active_femme_tricks.contains(ft))
            .map(|ft| ft.name())
            .collect();
        let hand: Vec<String> = TrickKind::ALL
            .iter()
            .filter_map(|&t| {
                let c = st.active_hand[t.index()];
                if c > 0 {
                    Some(format!("{}x{c}", t.name()))
                } else {
                    None
                }
            })
            .collect();

        let mut extra = String::new();
        if !proposed_ft.is_empty() {
            extra.push_str(&format!(" | ProposedFT {proposed_ft:?}"));
        }
        if !active_ft.is_empty() {
            extra.push_str(&format!(" | ActiveFT {active_ft:?}"));
        }
        if matches!(
            obs_phase,
            shottrick_core::Phase::BottleDecision
                | shottrick_core::Phase::TrickPhase
                | shottrick_core::Phase::PickOneGlass
                | shottrick_core::Phase::PickTwoGlasses
                | shottrick_core::Phase::SmashGlass
        ) {
            let bottles = st.offered_bottles.map(|b| b.name());
            extra.push_str(&format!(" | Bottles {bottles:?}"));
        }
        if matches!(
            obs_phase,
            shottrick_core::Phase::TrickPhase
                | shottrick_core::Phase::PickOneGlass
                | shottrick_core::Phase::PickTwoGlasses
                | shottrick_core::Phase::SmashGlass
        ) {
            let glasses: Vec<String> = st
                .glasses
                .iter()
                .enumerate()
                .map(|(g, s)| {
                    if s.current_revealed {
                        let eff = shottrick_core::effective_abv_for_slot(
                            s.current_bottle,
                            s.blessing_mult,
                            s.rule_mult_applies,
                            st,
                            cfg,
                        );
                        format!("G{g}:{}x{}({eff:+})", s.current_bottle.name(), s.blessing_mult)
                    } else {
                        format!("G{g}:???x{}", s.blessing_mult)
                    }
                })
                .collect();
            extra.push_str(&format!(" | Glasses [{}]", glasses.join(", ")));
        }

        Ok(format!(
            "R{} (Lives {}) Turn {} | Phase {:?} | Outcome {:?} | Player {}/{} | Femme {}/{} | Coins {} | Hand {:?} | Livers {} | BadBuzz {}{}",
            st.round,
            st.lives,
            st.turn,
            obs_phase,
            st.outcome,
            st.player_intox,
            st.player_limit,
            st.femme_intox,
            st.femme_limit,
            st.coins,
            hand,
            st.total_livers(),
            st.total_bad_buzz(),
            extra,
        ))
    }

    /// Return a structured snapshot dictionary of slot `idx` for visual replay & debugging.
    /// Includes both public state and true hidden glass contents (for spectator god-view toggle).
    #[pyo3(signature = (idx = 0))]
    fn inspect_slot<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyDict>> {
        let Some(st) = self.inner.get_state(idx) else {
            return Err(PyValueError::new_err(format!(
                "slot index {idx} out of bounds (num_envs={})",
                self.inner.num_envs()
            )));
        };
        let cfg = self.inner.config();
        let obs_phase = st.observable_phase();

        let d = PyDict::new(py);
        d.set_item("round", st.round)?;
        d.set_item("lives", st.lives)?;
        d.set_item("turn", st.turn)?;
        d.set_item("steps", st.steps)?;
        d.set_item("phase", format!("{obs_phase:?}"))?;
        d.set_item("truncated", st.truncated_phase.is_some())?;
        d.set_item("outcome", format!("{:?}", st.outcome))?;
        d.set_item("overkill", st.overkill)?;
        d.set_item("player_intox", st.player_intox)?;
        d.set_item("player_limit", st.player_limit)?;
        d.set_item("femme_intox", st.femme_intox)?;
        d.set_item("femme_limit", st.femme_limit)?;
        d.set_item("overkill_margin", cfg.match_rules.overkill_margin)?;
        d.set_item("coins", st.coins)?;
        d.set_item("free_bottle_changes_left", st.free_bottle_changes_left)?;
        d.set_item("abv_mult", st.abv_mult())?;
        d.set_item("coin_mult", st.coin_mult())?;
        d.set_item("livers", st.total_livers())?;
        d.set_item("liver_reduce", st.liver_current_reduce(cfg))?;
        d.set_item("bad_buzz", st.total_bad_buzz())?;
        d.set_item("bad_buzz_add", st.bad_buzz_current_add(cfg))?;
        d.set_item("bell_played_lv", st.bell_played_lv)?;
        d.set_item("pukey_kiss_active_lv", st.pukey_kiss_active_lv)?;
        d.set_item("two_hand_played_lv", st.two_hand_played_lv)?;
        d.set_item("breakthrough_played_lv", st.breakthrough_played_lv)?;
        d.set_item("doping_pending_count", st.doping_pending_count())?;
        d.set_item("doping_pending_reduce", st.doping_pending_total_reduce(cfg))?;

        let proposed_ft: Vec<&str> = FemmeTrick::ALL
            .iter()
            .filter(|&&ft| st.proposed_femme_tricks.contains(ft))
            .map(|ft| ft.name())
            .collect();
        let active_ft: Vec<&str> = FemmeTrick::ALL
            .iter()
            .filter(|&&ft| st.active_femme_tricks.contains(ft))
            .map(|ft| ft.name())
            .collect();
        d.set_item("proposed_femme_tricks", proposed_ft)?;
        d.set_item("active_femme_tricks", active_ft)?;
        d.set_item("restricted_trick", st.restricted_trick.map(|t| t.name()))?;

        let hand_list = PyList::empty(py);
        for &t in &TrickKind::ALL {
            let cnt = st.active_hand[t.index()];
            if cnt > 0 {
                let item = PyDict::new(py);
                item.set_item("name", t.name())?;
                item.set_item("count", cnt)?;
                item.set_item("level", shottrick_core::effective_trick_level(st, cfg, t))?;
                hand_list.append(item)?;
            }
        }
        d.set_item("hand", hand_list)?;

        let has_bottles = matches!(
            obs_phase,
            shottrick_core::Phase::BottleDecision
                | shottrick_core::Phase::TrickPhase
                | shottrick_core::Phase::PickOneGlass
                | shottrick_core::Phase::PickTwoGlasses
                | shottrick_core::Phase::SmashGlass
        );
        let bottles_list = PyList::empty(py);
        if has_bottles {
            for &b in &st.offered_bottles {
                let item = PyDict::new(py);
                item.set_item("name", b.name())?;
                item.set_item("base_abv", shottrick_core::base_abv_for(b, st, cfg))?;
                bottles_list.append(item)?;
            }
        }
        d.set_item("offered_bottles", bottles_list)?;

        let has_glasses = matches!(
            obs_phase,
            shottrick_core::Phase::TrickPhase
                | shottrick_core::Phase::PickOneGlass
                | shottrick_core::Phase::PickTwoGlasses
                | shottrick_core::Phase::SmashGlass
        );
        let glasses_list = PyList::empty(py);
        if has_glasses {
            let pool = shottrick_core::unrevealed_pool(st);
            let pool_total: u32 = pool.iter().map(|&c| c as u32).sum();
            for (g, s) in st.glasses.iter().enumerate() {
                let true_eff = shottrick_core::effective_abv_for_slot(
                    s.current_bottle,
                    s.blessing_mult,
                    s.rule_mult_applies,
                    st,
                    cfg,
                );
                let expected_abv: f32 = if s.current_revealed || pool_total == 0 {
                    true_eff as f32
                } else {
                    let mut sum = 0.0f32;
                    for &b in &BottleKind::ALL {
                        let cnt = pool[b.index()];
                        if cnt > 0 {
                            let eff = shottrick_core::effective_abv_for_slot(
                                b,
                                s.blessing_mult,
                                s.rule_mult_applies,
                                st,
                                cfg,
                            );
                            sum += (cnt as f32) * (eff as f32);
                        }
                    }
                    sum / (pool_total as f32)
                };
                let item = PyDict::new(py);
                item.set_item("index", g)?;
                item.set_item("revealed", s.current_revealed)?;
                item.set_item("blessing_mult", s.blessing_mult)?;
                item.set_item("rule_mult_applies", s.rule_mult_applies)?;
                item.set_item("true_bottle", s.current_bottle.name())?;
                item.set_item("true_abv", true_eff)?;
                if s.current_revealed {
                    item.set_item("public_bottle", s.current_bottle.name())?;
                    item.set_item("public_abv", true_eff)?;
                } else {
                    item.set_item("public_bottle", py.None())?;
                    item.set_item("public_abv", py.None())?;
                }
                item.set_item("expected_abv", expected_abv)?;
                glasses_list.append(item)?;
            }
        }
        d.set_item("glasses", glasses_list)?;

        if st.last_turn_summary.valid {
            let ts = &st.last_turn_summary;
            let ltd = PyDict::new(py);
            ltd.set_item("turn", ts.turn)?;
            let p_cnt = (ts.player_glasses_count as usize).min(2);
            let f_cnt = (ts.femme_glasses_count as usize).min(2);
            ltd.set_item(
                "player_glasses",
                ts.player_glass_indices[..p_cnt]
                    .iter()
                    .map(|&x| x as usize)
                    .collect::<Vec<_>>(),
            )?;
            ltd.set_item(
                "player_bottles",
                ts.player_bottles[..p_cnt]
                    .iter()
                    .map(|b| b.name())
                    .collect::<Vec<_>>(),
            )?;
            ltd.set_item("player_delta", ts.player_delta)?;
            ltd.set_item(
                "femme_glasses",
                ts.femme_glass_indices[..f_cnt]
                    .iter()
                    .map(|&x| x as usize)
                    .collect::<Vec<_>>(),
            )?;
            ltd.set_item(
                "femme_bottles",
                ts.femme_bottles[..f_cnt]
                    .iter()
                    .map(|b| b.name())
                    .collect::<Vec<_>>(),
            )?;
            ltd.set_item("femme_delta", ts.femme_delta)?;
            ltd.set_item("kiss_transfer", ts.kiss_transfer)?;
            ltd.set_item("two_hand_halved", ts.two_hand_halved)?;
            ltd.set_item("smashed_glass", ts.smashed_glass)?;
            ltd.set_item("bell_succeeded", ts.bell_succeeded)?;
            ltd.set_item("last_call_saved_femme", ts.last_call_saved_femme)?;
            ltd.set_item("femme_blessing_penalized", ts.femme_blessing_penalized)?;
            d.set_item("last_turn", ltd)?;
        } else {
            d.set_item("last_turn", py.None())?;
        }

        Ok(d)
    }

    /// Export slot `idx`'s strictly public/player-observable state as JSON (`PublicState`).
    #[pyo3(signature = (idx = 0))]
    fn export_public_state_json(&self, idx: usize) -> PyResult<String> {
        let Some(st) = self.inner.get_state(idx) else {
            return Err(PyValueError::new_err(format!(
                "slot index {idx} out of bounds (num_envs={})",
                self.inner.num_envs()
            )));
        };
        PublicState::from_game_state(st)
            .to_json_string_pretty()
            .map_err(PyValueError::new_err)
    }
}

/// Encode a validated `PublicState` JSON payload into exact `(obs[135], action_mask[48], summary_json)`.
#[pyfunction]
#[pyo3(signature = (state_json, preset = None, config_path = None, config_toml = None))]
fn encode_public_state_json<'py>(
    py: Python<'py>,
    state_json: &str,
    preset: Option<&str>,
    config_path: Option<&str>,
    config_toml: Option<&str>,
) -> PyResult<PublicEncodeOut<'py>> {
    let cfg = resolve_game_config(preset, config_path, config_toml)?;
    let pub_state = PublicState::from_json_str(state_json).map_err(PyValueError::new_err)?;
    let encoded = encode_public_state_rs(&pub_state, &cfg).map_err(PyValueError::new_err)?;
    let summary_json = encoded
        .summary(pub_state.phase)
        .to_json_string()
        .map_err(PyValueError::new_err)?;
    Ok((
        PyArray1::from_slice(py, &encoded.obs),
        PyArray1::from_slice(py, &encoded.action_mask),
        summary_json,
    ))
}

#[inline]
fn check_c_2d<T: Element>(
    name: &str,
    arr: &PyReadwriteArray2<'_, T>,
    rows: usize,
    cols: usize,
) -> PyResult<()> {
    let view = arr.as_array();
    let shape = view.shape();
    if shape != [rows, cols] {
        return Err(PyValueError::new_err(format!(
            "{name} shape mismatch: got {shape:?}, expected [{rows}, {cols}]"
        )));
    }
    if !view.is_standard_layout() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    Ok(())
}

#[pymodule]
fn _shottrick_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ShotTrickVecEnv>()?;
    m.add_function(wrap_pyfunction!(encode_public_state_json, m)?)?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("OUTCOME_ONGOING", Outcome::Ongoing as u8)?;
    m.add("OUTCOME_WIN", Outcome::Win as u8)?;
    m.add("OUTCOME_LOSS", Outcome::Loss as u8)?;
    m.add("OUTCOME_DRAW", Outcome::Draw as u8)?;

    let action_names: Vec<String> = (0..NUM_ACTIONS)
        .map(|id| format!("{:?}", Action::from_id(id).unwrap()))
        .collect();
    m.add("ACTION_NAMES", action_names)?;

    let trick_names: Vec<&str> = TrickKind::ALL.iter().map(|t| t.name()).collect();
    m.add("TRICK_NAMES", trick_names)?;

    let ft_names: Vec<&str> = FemmeTrick::ALL.iter().map(|t| t.name()).collect();
    m.add("FEMME_TRICK_NAMES", ft_names)?;

    let bottle_names: Vec<&str> = BottleKind::ALL.iter().map(|b| b.name()).collect();
    m.add("BOTTLE_NAMES", bottle_names)?;

    m.add("PRESETS", PRESET_NAMES.to_vec())?;

    Ok(())
}
