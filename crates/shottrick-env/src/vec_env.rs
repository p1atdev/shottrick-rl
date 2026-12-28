//! High-throughput, truly zero-allocation parallel `VecEnv` with deterministic per-slot seeding,
//! atomic pre-validation on errors (H3), and exact truncation `final_obs` preservation for PPO GAE.

use std::sync::atomic::{AtomicUsize, Ordering};

use shottrick_core::{
    Action, GameConfig, GameState, NUM_ACTIONS, Outcome, Phase, StepError, action_mask, reset,
    step_id,
};
use rayon::prelude::*;

use crate::obs::{OBS_DIM, encode_observation};

/// SplitMix64 mixing function for deterministic, thread-order-independent per-slot episode seeding.
#[inline]
fn mix_seed(base_seed: u64, slot_idx: usize, ep_idx: u64) -> u64 {
    let mut z = base_seed
        ^ ((slot_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (ep_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Mutable flat output slices for zero-allocation `VecEnv::step_batch_into`.
pub struct StepBatchOut<'a> {
    pub obs: &'a mut [f32],            // len == num_envs * OBS_DIM
    pub action_masks: &'a mut [bool],  // len == num_envs * NUM_ACTIONS
    pub rewards: &'a mut [f32],        // len == num_envs
    pub terminated: &'a mut [bool],    // len == num_envs
    pub truncated: &'a mut [bool],     // len == num_envs
    pub final_obs: &'a mut [f32],      // len == num_envs * OBS_DIM
    pub has_final_obs: &'a mut [bool], // len == num_envs
    pub ep_returns: &'a mut [f32],     // len == num_envs
    pub ep_lengths: &'a mut [u32],     // len == num_envs
    pub ep_outcomes: &'a mut [u8],     // len == num_envs (Outcome as u8)
    pub ep_overkills: &'a mut [bool],  // len == num_envs
    pub ep_coins: &'a mut [i32],       // len == num_envs
    pub ep_rounds: &'a mut [u16],      // len == num_envs (final round reached; 1 in single-match)
}

#[derive(Copy, Clone, Debug)]
struct EnvSlot {
    state: GameState,
    ep_counter: u64,
    ep_return: f32,
    ep_length: u32,
}

/// Vectorized RL environment holding `num_envs` independent `GameState` slots in contiguous memory.
pub struct VecEnv {
    cfg: GameConfig,
    base_seed: u64,
    auto_reset: bool,
    parallel_threshold: usize,
    slots: Vec<EnvSlot>,
}

impl VecEnv {
    pub fn new(
        cfg: GameConfig,
        num_envs: usize,
        base_seed: u64,
        auto_reset: bool,
    ) -> Result<Self, String> {
        cfg.validate()?;
        if num_envs == 0 {
            return Err("num_envs must be >= 1".into());
        }
        let mut slots = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let s = mix_seed(base_seed, i, 0);
            slots.push(EnvSlot {
                state: reset(&cfg, s),
                ep_counter: 0,
                ep_return: 0.0,
                ep_length: 0,
            });
        }
        Ok(Self {
            cfg,
            base_seed,
            auto_reset,
            parallel_threshold: 64,
            slots,
        })
    }

    #[inline]
    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn config(&self) -> &GameConfig {
        &self.cfg
    }

    #[inline]
    pub fn auto_reset(&self) -> bool {
        self.auto_reset
    }

    pub fn set_parallel_threshold(&mut self, threshold: usize) {
        self.parallel_threshold = threshold;
    }

    /// Inspect raw `GameState` of slot `idx` (panics if out of bounds; see `get_state` for fallible lookup).
    #[inline]
    pub fn state(&self, idx: usize) -> &GameState {
        &self.slots[idx].state
    }

    /// Fallible lookup of raw `GameState` of slot `idx` (L2).
    #[inline]
    pub fn get_state(&self, idx: usize) -> Option<&GameState> {
        self.slots.get(idx).map(|s| &s.state)
    }

    /// Reset all environments and write initial `obs` & `action_masks`.
    /// - When `seed = Some(s)`: updates `base_seed = s` and resets `ep_counter = 0` (exact replay from episode 0).
    /// - When `seed = None`: increments each slot's `ep_counter` so subsequent resets advance to fresh episodes (C1).
    pub fn reset_all_into(
        &mut self,
        seed: Option<u64>,
        obs_out: &mut [f32],
        masks_out: &mut [bool],
    ) -> Result<(), String> {
        let n = self.slots.len();
        if obs_out.len() != n * OBS_DIM {
            return Err(format!(
                "obs_out len mismatch: got {}, expected {}",
                obs_out.len(),
                n * OBS_DIM
            ));
        }
        if masks_out.len() != n * NUM_ACTIONS {
            return Err(format!(
                "masks_out len mismatch: got {}, expected {}",
                masks_out.len(),
                n * NUM_ACTIONS
            ));
        }
        let reset_counter = seed.is_some();
        if let Some(s) = seed {
            self.base_seed = s;
        }
        let cfg = &self.cfg;
        let base_seed = self.base_seed;

        let (obs_chunks, _) = obs_out.as_chunks_mut::<OBS_DIM>();
        let (mask_chunks, _) = masks_out.as_chunks_mut::<NUM_ACTIONS>();

        let reset_slot = |i: usize,
                          slot: &mut EnvSlot,
                          obs_arr: &mut [f32; OBS_DIM],
                          mask_arr: &mut [bool; NUM_ACTIONS]| {
            if reset_counter {
                slot.ep_counter = 0;
            } else {
                slot.ep_counter = slot.ep_counter.wrapping_add(1);
            }
            slot.ep_return = 0.0;
            slot.ep_length = 0;
            let s = mix_seed(base_seed, i, slot.ep_counter);
            slot.state = reset(cfg, s);
            encode_observation(&slot.state, cfg, obs_arr);
            *mask_arr = action_mask(&slot.state, cfg);
        };

        if n >= self.parallel_threshold {
            self.slots
                .par_iter_mut()
                .zip(obs_chunks.par_iter_mut())
                .zip(mask_chunks.par_iter_mut())
                .enumerate()
                .for_each(|(i, ((slot, obs_arr), mask_arr))| {
                    reset_slot(i, slot, obs_arr, mask_arr);
                });
        } else {
            for (i, ((slot, obs_arr), mask_arr)) in self
                .slots
                .iter_mut()
                .zip(obs_chunks.iter_mut())
                .zip(mask_chunks.iter_mut())
                .enumerate()
            {
                reset_slot(i, slot, obs_arr, mask_arr);
            }
        }
        Ok(())
    }

    /// Encode current observations and action masks without stepping.
    pub fn observe_all_into(
        &self,
        obs_out: &mut [f32],
        masks_out: &mut [bool],
    ) -> Result<(), String> {
        let n = self.slots.len();
        if obs_out.len() != n * OBS_DIM {
            return Err(format!(
                "obs_out len mismatch: got {}, expected {}",
                obs_out.len(),
                n * OBS_DIM
            ));
        }
        if masks_out.len() != n * NUM_ACTIONS {
            return Err(format!(
                "masks_out len mismatch: got {}, expected {}",
                masks_out.len(),
                n * NUM_ACTIONS
            ));
        }
        let cfg = &self.cfg;
        let (obs_chunks, _) = obs_out.as_chunks_mut::<OBS_DIM>();
        let (mask_chunks, _) = masks_out.as_chunks_mut::<NUM_ACTIONS>();

        if n >= self.parallel_threshold {
            self.slots
                .par_iter()
                .zip(obs_chunks.par_iter_mut())
                .zip(mask_chunks.par_iter_mut())
                .for_each(|((slot, obs_arr), mask_arr)| {
                    encode_observation(&slot.state, cfg, obs_arr);
                    *mask_arr = action_mask(&slot.state, cfg);
                });
        } else {
            for ((slot, obs_arr), mask_arr) in self
                .slots
                .iter()
                .zip(obs_chunks.iter_mut())
                .zip(mask_chunks.iter_mut())
            {
                encode_observation(&slot.state, cfg, obs_arr);
                *mask_arr = action_mask(&slot.state, cfg);
            }
        }
        Ok(())
    }

    /// Step all environments with **zero heap allocation** and **atomic error validation** (H3).
    ///
    /// If any slot has an invalid/illegal action or is already terminal, returns `Err` **without
    /// mutating any slot state or output buffer** (reporting the deterministic lowest failing slot index).
    pub fn step_batch_into(
        &mut self,
        actions: &[usize],
        out: &mut StepBatchOut<'_>,
    ) -> Result<(), String> {
        let n = self.slots.len();
        if actions.len() != n {
            return Err(format!(
                "actions len mismatch: got {}, expected {n}",
                actions.len()
            ));
        }
        validate_out_buffers(n, out)?;

        let cfg = &self.cfg;

        // Pass 1 (H3): Zero-allocation atomic pre-validation so errors never leave partial mutations.
        if n >= self.parallel_threshold {
            let first_bad = AtomicUsize::new(usize::MAX);
            self.slots
                .par_iter()
                .zip(actions.par_iter())
                .enumerate()
                .for_each(|(i, (slot, &act))| {
                    if validate_slot_action(&slot.state, cfg, act).is_err() {
                        first_bad.fetch_min(i, Ordering::Relaxed);
                    }
                });
            let bad = first_bad.load(Ordering::Relaxed);
            if bad != usize::MAX {
                let err = validate_slot_action(&self.slots[bad].state, cfg, actions[bad])
                    .expect_err("flagged slot must fail validation");
                return Err(format!("env slot {bad} step error: {err}"));
            }
        } else {
            for (i, (slot, &act)) in self.slots.iter().zip(actions.iter()).enumerate() {
                if let Err(err) = validate_slot_action(&slot.state, cfg, act) {
                    return Err(format!("env slot {i} step error: {err}"));
                }
            }
        }

        // Pass 2 (H3): Infallible, zero-allocation mutation pass.
        let base_seed = self.base_seed;
        let auto_reset = self.auto_reset;

        let (obs_chunks, _) = out.obs.as_chunks_mut::<OBS_DIM>();
        let (mask_chunks, _) = out.action_masks.as_chunks_mut::<NUM_ACTIONS>();
        let (fobs_chunks, _) = out.final_obs.as_chunks_mut::<OBS_DIM>();

        if n >= self.parallel_threshold {
            let step_buffers = out
                .rewards
                .par_iter_mut()
                .zip(out.terminated.par_iter_mut())
                .zip(out.truncated.par_iter_mut())
                .zip(out.has_final_obs.par_iter_mut());
            let ep_buffers = out
                .ep_returns
                .par_iter_mut()
                .zip(out.ep_lengths.par_iter_mut())
                .zip(out.ep_outcomes.par_iter_mut())
                .zip(out.ep_overkills.par_iter_mut())
                .zip(out.ep_coins.par_iter_mut())
                .zip(out.ep_rounds.par_iter_mut());

            self.slots
                .par_iter_mut()
                .zip(actions.par_iter())
                .zip(obs_chunks.par_iter_mut())
                .zip(mask_chunks.par_iter_mut())
                .zip(fobs_chunks.par_iter_mut())
                .zip(step_buffers)
                .zip(ep_buffers)
                .enumerate()
                .for_each(
                    |(
                        i,
                        (
                            (
                                ((((slot, &act), obs_arr), mask_arr), fobs_arr),
                                (((rew, term), trunc), has_fobs),
                            ),
                            (((((ep_ret, ep_len), ep_out), ep_ok), ep_coin), ep_round),
                        ),
                    )| {
                        step_one_slot_infallible(
                            i,
                            slot,
                            act,
                            cfg,
                            base_seed,
                            auto_reset,
                            obs_arr,
                            mask_arr,
                            rew,
                            term,
                            trunc,
                            fobs_arr,
                            has_fobs,
                            ep_ret,
                            ep_len,
                            ep_out,
                            ep_ok,
                            ep_coin,
                            ep_round,
                        );
                    },
                );
        } else {
            for i in 0..n {
                step_one_slot_infallible(
                    i,
                    &mut self.slots[i],
                    actions[i],
                    cfg,
                    base_seed,
                    auto_reset,
                    &mut obs_chunks[i],
                    &mut mask_chunks[i],
                    &mut out.rewards[i],
                    &mut out.terminated[i],
                    &mut out.truncated[i],
                    &mut fobs_chunks[i],
                    &mut out.has_final_obs[i],
                    &mut out.ep_returns[i],
                    &mut out.ep_lengths[i],
                    &mut out.ep_outcomes[i],
                    &mut out.ep_overkills[i],
                    &mut out.ep_coins[i],
                    &mut out.ep_rounds[i],
                );
            }
        }
        Ok(())
    }

    /// Reset a single slot `idx` explicitly (useful when `auto_reset = false`).
    pub fn reset_slot_into(
        &mut self,
        idx: usize,
        seed: Option<u64>,
        obs_out: &mut [f32; OBS_DIM],
        mask_out: &mut [bool; NUM_ACTIONS],
    ) -> Result<(), String> {
        let slot = self
            .slots
            .get_mut(idx)
            .ok_or_else(|| format!("slot index {idx} out of bounds"))?;
        slot.ep_counter = slot.ep_counter.wrapping_add(1);
        slot.ep_return = 0.0;
        slot.ep_length = 0;
        let s = seed.unwrap_or_else(|| mix_seed(self.base_seed, idx, slot.ep_counter));
        slot.state = reset(&self.cfg, s);
        encode_observation(&slot.state, &self.cfg, obs_out);
        *mask_out = action_mask(&slot.state, &self.cfg);
        Ok(())
    }
}

fn validate_out_buffers(n: usize, out: &StepBatchOut<'_>) -> Result<(), String> {
    if out.obs.len() != n * OBS_DIM {
        return Err(format!(
            "obs len mismatch: got {}, expected {}",
            out.obs.len(),
            n * OBS_DIM
        ));
    }
    if out.action_masks.len() != n * NUM_ACTIONS {
        return Err(format!(
            "action_masks len mismatch: got {}, expected {}",
            out.action_masks.len(),
            n * NUM_ACTIONS
        ));
    }
    if out.final_obs.len() != n * OBS_DIM {
        return Err(format!(
            "final_obs len mismatch: got {}, expected {}",
            out.final_obs.len(),
            n * OBS_DIM
        ));
    }
    for (name, len) in [
        ("rewards", out.rewards.len()),
        ("terminated", out.terminated.len()),
        ("truncated", out.truncated.len()),
        ("has_final_obs", out.has_final_obs.len()),
        ("ep_returns", out.ep_returns.len()),
        ("ep_lengths", out.ep_lengths.len()),
        ("ep_outcomes", out.ep_outcomes.len()),
        ("ep_overkills", out.ep_overkills.len()),
        ("ep_coins", out.ep_coins.len()),
        ("ep_rounds", out.ep_rounds.len()),
    ] {
        if len != n {
            return Err(format!("{name} len mismatch: got {len}, expected {n}"));
        }
    }
    Ok(())
}

#[inline]
fn validate_slot_action(state: &GameState, cfg: &GameConfig, action_id: usize) -> Result<(), StepError> {
    if state.phase == Phase::Terminal {
        return Err(StepError::AlreadyTerminal);
    }
    let action = Action::from_id(action_id).ok_or(StepError::InvalidActionId(action_id))?;
    let mask = action_mask(state, cfg);
    if !mask[action_id] {
        return Err(StepError::IllegalAction {
            phase: state.phase,
            action,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn step_one_slot_infallible(
    slot_idx: usize,
    slot: &mut EnvSlot,
    action_id: usize,
    cfg: &GameConfig,
    base_seed: u64,
    auto_reset: bool,
    obs_arr: &mut [f32; OBS_DIM],
    mask_arr: &mut [bool; NUM_ACTIONS],
    rew_out: &mut f32,
    term_out: &mut bool,
    trunc_out: &mut bool,
    fobs_arr: &mut [f32; OBS_DIM],
    has_fobs_out: &mut bool,
    ep_ret_out: &mut f32,
    ep_len_out: &mut u32,
    ep_outcome_out: &mut u8,
    ep_overkill_out: &mut bool,
    ep_coins_out: &mut i32,
    ep_rounds_out: &mut u16,
) {
    let res = step_id(&mut slot.state, cfg, action_id).expect("pre-validated action must succeed");
    slot.ep_return += res.reward;
    slot.ep_length = slot.ep_length.saturating_add(1);

    *rew_out = res.reward;
    *term_out = res.terminated;
    *trunc_out = res.truncated;

    let done = res.terminated || res.truncated;
    if done {
        *ep_ret_out = slot.ep_return;
        *ep_len_out = slot.ep_length;
        *ep_outcome_out = res.outcome as u8;
        *ep_overkill_out = res.overkill;
        *ep_coins_out = slot.state.coins;
        *ep_rounds_out = slot.state.round;

        encode_observation(&slot.state, cfg, fobs_arr);
        *has_fobs_out = true;

        if auto_reset {
            slot.ep_counter = slot.ep_counter.wrapping_add(1);
            slot.ep_return = 0.0;
            slot.ep_length = 0;
            let s = mix_seed(base_seed, slot_idx, slot.ep_counter);
            slot.state = reset(cfg, s);
            encode_observation(&slot.state, cfg, obs_arr);
            *mask_arr = action_mask(&slot.state, cfg);
        } else {
            obs_arr.copy_from_slice(fobs_arr);
            debug_assert_eq!(slot.state.phase, Phase::Terminal);
            mask_arr.fill(false);
        }
    } else {
        *has_fobs_out = false;
        *ep_ret_out = 0.0;
        *ep_len_out = 0;
        *ep_outcome_out = Outcome::Ongoing as u8;
        *ep_overkill_out = false;
        *ep_coins_out = 0;
        *ep_rounds_out = 0;

        encode_observation(&slot.state, cfg, obs_arr);
        *mask_arr = action_mask(&slot.state, cfg);
    }
}
