//! Zero-allocation `Copy` game state representation using fixed-size count buckets.

use crate::config::GameConfig;
use crate::rng::RngState;
use crate::types::{
    BottleKind, FemmeTrick, FemmeTrickSet, GlassSlot, NUM_GLASSES, NUM_TRICKS, Outcome, Phase,
    TrickKind,
};

/// Lightweight summary of the most recently resolved turn's drinking phase (for CLI & replay logs).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TurnSummary {
    pub valid: bool,
    pub turn: u16,
    pub player_glasses_count: u8,
    pub player_glass_indices: [u8; 2],
    pub player_bottles: [BottleKind; 2],
    pub player_delta: i32,
    pub kiss_transfer: i32,
    pub two_hand_halved: bool,
    pub smashed_glass: Option<u8>,
    pub femme_glasses_count: u8,
    pub femme_glass_indices: [u8; 2],
    pub femme_bottles: [BottleKind; 2],
    pub femme_delta: i32,
    pub bell_succeeded: Option<bool>,
    pub last_call_saved_femme: bool,
    pub femme_blessing_penalized: bool,
}

/// Complete, self-contained, zero-allocation (`Copy`) state of a PGST match.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GameState {
    pub rng: RngState,
    pub phase: Phase,
    /// When an episode terminates via truncation (`max_turns` / `max_steps_per_episode`),
    /// preserves the live non-terminal `Phase` so `shottrick-env` can encode exact `final_obs`
    /// for PPO GAE value bootstrapping (C1).
    pub truncated_phase: Option<Phase>,
    pub outcome: Outcome,
    pub overkill: bool,

    pub turn: u16,
    pub steps: u16,
    /// Current round in 99 Showdowns (`1..=total_rounds`; always `1` in single-match mode).
    pub round: u16,
    /// Remaining candle lives in 99 Showdowns (`0` in single-match mode).
    pub lives: u8,

    pub player_intox: i32,
    pub player_limit: i32,
    /// Episode-start `player_limit` (preserving DR-sampled value for `reset_player_limit_each_round`).
    pub initial_player_limit: i32,
    /// Permanent `player_limit` restored across rounds (`0 <= player_limit <= permanent_player_limit <= initial_player_limit`).
    /// Note: kept out of the frozen 135-dim observation vector (`OBS_DIM = 135`) for checkpoint/ONNX compatibility.
    pub permanent_player_limit: i32,
    pub femme_intox: i32,
    pub femme_limit: i32,

    pub coins: i32,
    pub femme_drink_counter: u8,
    pub force_femme_trick: bool,

    pub proposed_femme_tricks: FemmeTrickSet,
    pub active_femme_tricks: FemmeTrickSet,
    pub restricted_trick: Option<TrickKind>,
    pub astaquila_abv: i32,

    pub offered_bottles: [BottleKind; NUM_GLASSES],
    pub glasses: [GlassSlot; NUM_GLASSES],

    /// Active trick cards in hand, indexed by `TrickKind::index()`.
    pub active_hand: [u8; NUM_TRICKS],
    /// Devil's Liver count buckets: `livers_by_turn_lv[turn_idx][lv_idx]`,
    /// where `turn_idx = 0` means 1 turn remaining, `turn_idx = 1` means 2 turns remaining,
    /// and `lv_idx ∈ 0..4` corresponds to Lv1..Lv4.
    pub livers_by_turn_lv: [[u8; 4]; 2],
    /// Bad Buzz count buckets: index 0 = permanent, index 1 = 1 turn left, index 2 = 2 turns left.
    pub bad_buzz_by_turn: [u8; 3],

    pub free_bottle_changes_left: u8,
    pub bottle_paid_changes_this_turn: u8,
    pub rerolls_this_phase: u8,
    pub tricks_used_this_turn: u8,

    /// Intra-turn pending effects (activation-time Lv stored for Markov completeness after CoolOff).
    pub two_hand_played_lv: u8,
    pub bell_played_lv: u8,
    pub bell_predetermined_success: Option<bool>,
    pub breakthrough_played_lv: u8,
    pub pukey_kiss_active_lv: u8,
    pub doping_pending_by_lv: [u8; 4],

    pub last_turn_summary: TurnSummary,
}

impl GameState {
    #[inline]
    pub fn total_active_hand(&self) -> u16 {
        self.active_hand.iter().map(|&c| c as u16).sum()
    }

    #[inline]
    pub fn total_livers(&self) -> u16 {
        self.livers_by_turn_lv
            .iter()
            .flat_map(|row| row.iter())
            .map(|&c| c as u16)
            .sum()
    }

    #[inline]
    pub fn total_bad_buzz(&self) -> u16 {
        self.bad_buzz_by_turn.iter().map(|&c| c as u16).sum()
    }

    #[inline]
    pub fn total_hand(&self) -> u16 {
        self.total_active_hand() + self.total_livers() + self.total_bad_buzz()
    }

    #[inline]
    pub fn liver_current_reduce(&self, cfg: &GameConfig) -> i32 {
        let mut total = 0i32;
        for row in &self.livers_by_turn_lv {
            for (lv_idx, &count) in row.iter().enumerate() {
                total += (count as i32) * cfg.tricks.doping_liver_reduce[lv_idx];
            }
        }
        total
    }

    /// Reduction that will still be active on the next turn (only `turns_left == 2` bucket).
    #[inline]
    pub fn liver_next_turn_reduce(&self, cfg: &GameConfig) -> i32 {
        let mut total = 0i32;
        for (lv_idx, &count) in self.livers_by_turn_lv[1].iter().enumerate() {
            total += (count as i32) * cfg.tricks.doping_liver_reduce[lv_idx];
        }
        total
    }

    #[inline]
    pub fn bad_buzz_current_add(&self, cfg: &GameConfig) -> i32 {
        (self.total_bad_buzz() as i32) * cfg.tricks.bad_buzz_delta
    }

    /// Bad Buzz addition that will still be active on the next turn (permanent + 2-turn buckets).
    #[inline]
    pub fn bad_buzz_next_turn_add(&self, cfg: &GameConfig) -> i32 {
        let persisting = (self.bad_buzz_by_turn[0] as i32) + (self.bad_buzz_by_turn[2] as i32);
        persisting * cfg.tricks.bad_buzz_delta
    }

    #[inline]
    pub fn coin_mult(&self) -> i32 {
        if self.active_femme_tricks.contains(FemmeTrick::Triple) {
            3
        } else if self.active_femme_tricks.contains(FemmeTrick::Double) {
            2
        } else {
            1
        }
    }

    #[inline]
    pub fn abv_mult(&self) -> i32 {
        self.coin_mult()
    }

    #[inline]
    pub fn brain_fog_offset(&self, cfg: &GameConfig) -> i32 {
        if self.active_femme_tricks.contains(FemmeTrick::BrainFog) {
            cfg.tricks.brain_fog_req_add
        } else {
            0
        }
    }

    #[inline]
    pub fn doping_pending_count(&self) -> u16 {
        self.doping_pending_by_lv.iter().map(|&c| c as u16).sum()
    }

    #[inline]
    pub fn doping_pending_total_reduce(&self, cfg: &GameConfig) -> i32 {
        let mut total = 0i32;
        for (lv_idx, &count) in self.doping_pending_by_lv.iter().enumerate() {
            total += (count as i32) * cfg.tricks.doping_liver_reduce[lv_idx];
        }
        total
    }

    #[inline]
    pub fn current_bottle_change_cost(&self, cfg: &GameConfig) -> i32 {
        if self.free_bottle_changes_left > 0 {
            0
        } else {
            let step_add = (self.bottle_paid_changes_this_turn as i32)
                .saturating_mul(cfg.economy.bottle_change_cost_step);
            cfg.economy
                .bottle_change_cost
                .saturating_add(step_add)
                .saturating_mul(self.coin_mult())
        }
    }

    /// Live phase to inspect for observations/queries (preserves pre-truncation phase on truncation).
    #[inline]
    pub fn observable_phase(&self) -> Phase {
        self.truncated_phase.unwrap_or(self.phase)
    }
}
