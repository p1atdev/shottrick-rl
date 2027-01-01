//! Public-information-only state representation for live play-assist & external perception pipelines.
//!
//! By construction, [`PublicState`] cannot store hidden unrevealed glass identities. Converting a
//! validated [`PublicState`] into the exact `OBS_DIM = 135` observation vector and `NUM_ACTIONS = 48`
//! action mask reuses the exact same `encode_observation` and `action_mask` functions as simulation,
//! guaranteeing bit-identical feature & mask parity between training and real-game inference.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use shottrick_core::{
    BottleKind, FemmeTrick, FemmeTrickSet, GameConfig, GameState, GlassSlot, NUM_ACTIONS,
    NUM_BOTTLES, NUM_GLASSES, NUM_TRICKS, Outcome, Phase, RngState, TrickKind, TurnSummary,
    action_mask, effective_abv_for_slot, unrevealed_pool,
};

use crate::obs::{OBS_DIM, encode_observation, evaluate_single_bottle_outcome};

mod femme_trick_set_serde {
    use super::*;

    pub fn serialize<S: Serializer>(set: &FemmeTrickSet, serializer: S) -> Result<S::Ok, S::Error> {
        let list: Vec<FemmeTrick> = FemmeTrick::ALL
            .iter()
            .copied()
            .filter(|&ft| set.contains(ft))
            .collect();
        list.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<FemmeTrickSet, D::Error> {
        let list = Vec::<FemmeTrick>::deserialize(deserializer)?;
        let mut set = FemmeTrickSet::EMPTY;
        for ft in list {
            set.insert(ft);
        }
        Ok(set)
    }
}

/// Publicly or player-observable state of a single glass slot (zero hidden information).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PublicGlass {
    /// Original pre-shuffle bottle if known to the player (via `Check` before/without overwrite).
    pub original_revealed: Option<BottleKind>,
    /// Current bottle in this glass if known to the player (via `Check` or `Heaven & Hell`).
    pub current_revealed: Option<BottleKind>,
    /// `true` if publicly revealed on the table (`Heaven & Hell`), `false` if private (`Check`) or hidden.
    pub publicly_revealed: bool,
    /// Blessing multiplier on this glass (`1..=max_glass_abv`).
    pub blessing_mult: u8,
    /// Whether turn-start rule multipliers (`Double`/`Triple`) apply to this glass.
    /// `true` for initially poured glasses; cleared after `Heaven & Hell` replacement.
    pub rule_mult_applies: bool,
}

impl Default for PublicGlass {
    fn default() -> Self {
        Self {
            original_revealed: None,
            current_revealed: None,
            publicly_revealed: false,
            blessing_mult: 1,
            rule_mult_applies: true,
        }
    }
}

/// Complete public/player-observable state of a live PGST match, suitable for reconstruction
/// from screen perception + state tracking without any access to hidden RNG or unrevealed bottles.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PublicState {
    pub phase: Phase,
    /// `true` when an episode ended via truncation while in `phase` (matches `GameState::truncated_phase.is_some()`).
    pub truncated: bool,
    pub round: u16,
    pub lives: u8,
    pub turn: u16,

    pub player_intox: i32,
    pub player_limit: i32,
    pub femme_intox: i32,
    pub femme_limit: i32,

    pub coins: i32,
    pub femme_drink_counter: u8,

    #[serde(with = "femme_trick_set_serde")]
    pub proposed_femme_tricks: FemmeTrickSet,
    #[serde(with = "femme_trick_set_serde")]
    pub active_femme_tricks: FemmeTrickSet,
    /// None until the allowed card is visible in the hand or its tooltip.
    pub restricted_trick: Option<TrickKind>,
    pub astaquila_abv: i32,

    /// The 3 bottles shown before shuffling (`B_init`).
    pub offered_bottles: [BottleKind; NUM_GLASSES],
    pub glasses: [PublicGlass; NUM_GLASSES],

    /// Active trick cards in hand, indexed by `TrickKind::index()`.
    pub active_hand: [u8; NUM_TRICKS],
    /// Devil's Liver buckets: `[turn_idx][lv_idx]` (`turn_idx = 0` => 1 turn left, `1` => 2 turns left).
    pub livers_by_turn_lv: [[u8; 4]; 2],
    /// Bad Buzz buckets: `[permanent, 1_turn_left, 2_turns_left]`.
    pub bad_buzz_by_turn: [u8; 3],

    pub free_bottle_changes_left: u8,
    pub bottle_paid_changes_this_turn: u8,
    /// Actual price on the live change button, including any game modifiers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub displayed_bottle_cost: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub displayed_femme_cost: Option<i32>,
    /// Live OCR has no confirmed price yet. Offline states use the configured economy.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub change_price_unknown: bool,
    /// Zero-based first pick during live Two-Hand selection.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_glass_pick: Option<usize>,
    /// Live OCR discard quota from the `捨てる (x/N)` button during `DiscardExcess`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub discard_required: Option<u8>,
    pub rerolls_this_phase: u8,
    pub tricks_used_this_turn: u8,

    /// Activation-time levels (`0..=4`) of intra-turn pending effects.
    pub two_hand_played_lv: u8,
    pub bell_played_lv: u8,
    pub pukey_kiss_active_lv: u8,
    pub doping_pending_by_lv: [u8; 4],
}

impl Default for PublicState {
    fn default() -> Self {
        Self {
            phase: Phase::BottleDecision,
            truncated: false,
            round: 1,
            lives: 0,
            turn: 1,
            player_intox: 0,
            player_limit: 50,
            femme_intox: 0,
            femme_limit: 50,
            coins: 0,
            femme_drink_counter: 0,
            proposed_femme_tricks: FemmeTrickSet::EMPTY,
            active_femme_tricks: FemmeTrickSet::EMPTY,
            restricted_trick: None,
            astaquila_abv: 0,
            offered_bottles: [BottleKind::Hellquila; NUM_GLASSES],
            glasses: [PublicGlass::default(); NUM_GLASSES],
            active_hand: [0; NUM_TRICKS],
            livers_by_turn_lv: [[0; 4]; 2],
            bad_buzz_by_turn: [0; 3],
            free_bottle_changes_left: 0,
            bottle_paid_changes_this_turn: 0,
            displayed_bottle_cost: None,
            displayed_femme_cost: None,
            change_price_unknown: false,
            first_glass_pick: None,
            discard_required: None,
            rerolls_this_phase: 0,
            tricks_used_this_turn: 0,
            two_hand_played_lv: 0,
            bell_played_lv: 0,
            pukey_kiss_active_lv: 0,
            doping_pending_by_lv: [0; 4],
        }
    }
}

/// Human-friendly Bayesian / deterministic glass metrics derived from [`PublicState`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlassSummary {
    pub index: usize,
    pub revealed_bottle: Option<BottleKind>,
    pub publicly_revealed: bool,
    pub blessing_mult: u8,
    pub rule_mult_applies: bool,
    pub expected_abv: f32,
    pub prob_water: f32,
    pub prob_high_abv: f32,
    pub prob_safe_player: f32,
    pub prob_lethal_femme: f32,
    pub prob_overkill_femme: f32,
}

/// Combined encoding output for live play-assist & external clients.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedPublicState {
    pub obs: [f32; OBS_DIM],
    pub action_mask: [bool; NUM_ACTIONS],
    pub u_pool: [u8; NUM_BOTTLES],
    pub glasses: [GlassSummary; NUM_GLASSES],
}

/// JSON-serializable summary payload (companion to `obs` and `action_mask`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PublicStateSummary {
    pub phase: Phase,
    pub u_pool: [u8; NUM_BOTTLES],
    pub glasses: [GlassSummary; NUM_GLASSES],
    pub legal_action_ids: Vec<usize>,
}

impl PublicState {
    /// Extract the strictly public/player-observable projection of a live simulation [`GameState`].
    /// All hidden RNG state and unrevealed glass bottles are erased by construction.
    pub fn from_game_state(state: &GameState) -> Self {
        let mut glasses = [PublicGlass::default(); NUM_GLASSES];
        for (dst, src) in glasses.iter_mut().zip(state.glasses.iter()) {
            *dst = PublicGlass {
                original_revealed: src.original_revealed.then_some(src.original_bottle),
                current_revealed: src.current_revealed.then_some(src.current_bottle),
                publicly_revealed: src.publicly_revealed,
                blessing_mult: src.blessing_mult,
                rule_mult_applies: src.rule_mult_applies,
            };
        }

        Self {
            phase: state.observable_phase(),
            truncated: state.truncated_phase.is_some(),
            round: state.round,
            lives: state.lives,
            turn: state.turn,
            player_intox: state.player_intox,
            player_limit: state.player_limit,
            femme_intox: state.femme_intox,
            femme_limit: state.femme_limit,
            coins: state.coins,
            femme_drink_counter: state.femme_drink_counter,
            proposed_femme_tricks: state.proposed_femme_tricks,
            active_femme_tricks: state.active_femme_tricks,
            restricted_trick: state.restricted_trick,
            astaquila_abv: state.astaquila_abv,
            offered_bottles: state.offered_bottles,
            glasses,
            active_hand: state.active_hand,
            livers_by_turn_lv: state.livers_by_turn_lv,
            bad_buzz_by_turn: state.bad_buzz_by_turn,
            free_bottle_changes_left: state.free_bottle_changes_left,
            bottle_paid_changes_this_turn: state.bottle_paid_changes_this_turn,
            displayed_bottle_cost: None,
            displayed_femme_cost: None,
            change_price_unknown: false,
            first_glass_pick: None,
            discard_required: None,
            rerolls_this_phase: state.rerolls_this_phase,
            tricks_used_this_turn: state.tricks_used_this_turn,
            two_hand_played_lv: state.two_hand_played_lv,
            bell_played_lv: state.bell_played_lv,
            pukey_kiss_active_lv: state.pukey_kiss_active_lv,
            doping_pending_by_lv: state.doping_pending_by_lv,
        }
    }

    /// Deserialize a [`PublicState`] from JSON.
    pub fn from_json_str(json: &str) -> Result<Self, String> {
        serde_json::from_str(json).map_err(|e| format!("invalid PublicState JSON: {e}"))
    }

    /// Serialize this [`PublicState`] to pretty JSON.
    #[allow(clippy::wrong_self_convention)]
    pub fn to_json_string_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("failed to serialize PublicState: {e}"))
    }

    /// Validate structural and domain invariants before observation encoding.
    pub fn validate(&self, cfg: &GameConfig) -> Result<(), String> {
        const MAX_LIMIT_OR_INTOX: i32 = 100_000;
        const MAX_COINS: i32 = 1_000_000;

        if self.displayed_bottle_cost.is_some_and(|v| !(0..=MAX_COINS).contains(&v)) {
            return Err("displayed_bottle_cost out of range".to_string());
        }
        if self.displayed_femme_cost.is_some_and(|v| !(0..=MAX_COINS).contains(&v)) {
            return Err("displayed_femme_cost out of range".to_string());
        }
        if self.first_glass_pick.is_some_and(|g| g >= NUM_GLASSES || self.phase != Phase::PickTwoGlasses) {
            return Err("first_glass_pick requires a valid Two-Hand slot".to_string());
        }
        if self
            .discard_required
            .is_some_and(|n| n == 0 || n > 12 || self.phase != Phase::DiscardExcess)
        {
            return Err(
                "discard_required requires count in 1..=12 during DiscardExcess".to_string(),
            );
        }

        if self.truncated && self.phase == Phase::Terminal {
            return Err("truncated cannot be true when phase is Terminal".to_string());
        }

        let is_terminal = self.phase == Phase::Terminal || self.truncated;
        let min_player_limit = if is_terminal { 0 } else { 1 };
        if self.player_limit < min_player_limit || self.player_limit > MAX_LIMIT_OR_INTOX {
            return Err(format!(
                "player_limit must be in {min_player_limit}..={MAX_LIMIT_OR_INTOX}, got {}",
                self.player_limit
            ));
        }
        if self.femme_limit < 1 || self.femme_limit > MAX_LIMIT_OR_INTOX {
            return Err(format!(
                "femme_limit must be in 1..={MAX_LIMIT_OR_INTOX}, got {}",
                self.femme_limit
            ));
        }
        let min_intox = if cfg.match_rules.clamp_intox_zero {
            0
        } else {
            -MAX_LIMIT_OR_INTOX
        };
        if self.player_intox < min_intox || self.player_intox > MAX_LIMIT_OR_INTOX {
            return Err(format!(
                "player_intox must be in {min_intox}..={MAX_LIMIT_OR_INTOX}, got {}",
                self.player_intox
            ));
        }
        if self.femme_intox < min_intox || self.femme_intox > MAX_LIMIT_OR_INTOX {
            return Err(format!(
                "femme_intox must be in {min_intox}..={MAX_LIMIT_OR_INTOX}, got {}",
                self.femme_intox
            ));
        }
        if self.coins < 0 || self.coins > MAX_COINS {
            return Err(format!("coins must be in 0..={MAX_COINS}, got {}", self.coins));
        }
        if self.astaquila_abv < 0 || self.astaquila_abv > MAX_LIMIT_OR_INTOX {
            return Err(format!(
                "astaquila_abv must be in 0..={MAX_LIMIT_OR_INTOX}, got {}",
                self.astaquila_abv
            ));
        }

        // FemmeTrick consistency invariants.
        if self.active_femme_tricks.contains(FemmeTrick::Double)
            && self.active_femme_tricks.contains(FemmeTrick::Triple)
        {
            return Err("active_femme_tricks cannot contain both Double and Triple".to_string());
        }
        if self.proposed_femme_tricks.contains(FemmeTrick::Double)
            && self.proposed_femme_tricks.contains(FemmeTrick::Triple)
        {
            return Err("proposed_femme_tricks cannot contain both Double and Triple".to_string());
        }
        if self.phase == Phase::FemmeTrickDecision {
            if self.proposed_femme_tricks.is_empty() {
                return Err(
                    "proposed_femme_tricks must be non-empty in FemmeTrickDecision".to_string(),
                );
            }
            if !self.active_femme_tricks.is_empty() {
                return Err(
                    "active_femme_tricks must be empty in FemmeTrickDecision".to_string(),
                );
            }
        } else if !self.proposed_femme_tricks.is_empty() {
            return Err(format!(
                "proposed_femme_tricks must be empty outside FemmeTrickDecision (phase={:?})",
                self.phase
            ));
        }
        if self.phase == Phase::RoundTransition && !self.active_femme_tricks.is_empty() {
            return Err("active_femme_tricks must be empty in RoundTransition".to_string());
        }
        let astaquila_active = self.active_femme_tricks.contains(FemmeTrick::Astaquila);
        if !astaquila_active && self.astaquila_abv > 0 {
            return Err("astaquila_abv must be 0 when FemmeTrick::Astaquila is not active".to_string());
        }

        // Intra-turn level bounds and phase coupling.
        if self.two_hand_played_lv > 4 {
            return Err(format!(
                "two_hand_played_lv must be in 0..=4, got {}",
                self.two_hand_played_lv
            ));
        }
        if self.bell_played_lv > 4 {
            return Err(format!(
                "bell_played_lv must be in 0..=4, got {}",
                self.bell_played_lv
            ));
        }
        if self.pukey_kiss_active_lv > 4 {
            return Err(format!(
                "pukey_kiss_active_lv must be in 0..=4, got {}",
                self.pukey_kiss_active_lv
            ));
        }
        if self.phase == Phase::PickTwoGlasses && self.two_hand_played_lv == 0 {
            return Err(
                "two_hand_played_lv must be in 1..=4 when phase is PickTwoGlasses".to_string(),
            );
        }
        if !matches!(
            self.phase,
            Phase::PickTwoGlasses | Phase::DiscardExcess | Phase::Terminal
        ) && self.two_hand_played_lv > 0
        {
            return Err(format!(
                "two_hand_played_lv must be 0 in phase {:?}",
                self.phase
            ));
        }
        if !matches!(
            self.phase,
            Phase::PickOneGlass | Phase::DiscardExcess | Phase::Terminal
        ) && self.bell_played_lv > 0
        {
            return Err(format!(
                "bell_played_lv must be 0 in phase {:?}",
                self.phase
            ));
        }

        // Phase-specific structural preconditions.
        // Note: in the live game, `max_hand_size` scales with player level (Lv1=3..4, Lv4=7, late=8),
        // so live `DiscardExcess` can legally occur with fewer cards than `cfg.match_rules.max_hand_size`;
        // requiring `total_hand >= 1` guarantees at least one legal discard action while supporting all levels.
        if self.phase == Phase::DiscardExcess {
            let total_hand: u16 = self.active_hand.iter().map(|&c| c as u16).sum::<u16>()
                + self
                    .livers_by_turn_lv
                    .iter()
                    .flat_map(|r| r.iter())
                    .map(|&c| c as u16)
                    .sum::<u16>()
                + self.bad_buzz_by_turn.iter().map(|&c| c as u16).sum::<u16>();
            if total_hand == 0 {
                return Err("DiscardExcess requires at least 1 card in hand".to_string());
            }
        }
        if self.phase == Phase::RoundTransition {
            if !cfg.showdown.enabled {
                return Err(
                    "RoundTransition phase is invalid when cfg.showdown.enabled is false"
                        .to_string(),
                );
            }
            if self.round == 0 || self.round >= cfg.showdown.total_rounds {
                return Err(format!(
                    "RoundTransition requires round in 1..{}, got {}",
                    cfg.showdown.total_rounds, self.round
                ));
            }
        }

        let max_abv = cfg.match_rules.max_glass_abv.clamp(1, u8::MAX as i32) as u8;
        for (idx, g) in self.glasses.iter().enumerate() {
            if g.blessing_mult == 0 || g.blessing_mult > max_abv {
                return Err(format!(
                    "glasses[{idx}].blessing_mult must be in 1..={max_abv}, got {}",
                    g.blessing_mult
                ));
            }
            if g.publicly_revealed {
                match g.current_revealed {
                    Some(BottleKind::Water | BottleKind::HellSpirytus) => {}
                    other => {
                        return Err(format!(
                            "glasses[{idx}].publicly_revealed requires current_revealed to be Water or HellSpirytus, got {other:?}"
                        ));
                    }
                }
                if cfg.match_rules.rule_mult_only_initial_glasses && g.rule_mult_applies {
                    return Err(format!(
                        "glasses[{idx}].rule_mult_applies must be false on publicly revealed Heaven & Hell replacement"
                    ));
                }
            } else {
                if g.original_revealed != g.current_revealed {
                    return Err(format!(
                        "glasses[{idx}] is not publicly_revealed so original_revealed ({:?}) must equal current_revealed ({:?})",
                        g.original_revealed, g.current_revealed
                    ));
                }
                if !g.rule_mult_applies {
                    return Err(format!(
                        "glasses[{idx}].rule_mult_applies must be true when not publicly_revealed"
                    ));
                }
            }
            if g.original_revealed.is_some() && g.current_revealed.is_none() {
                return Err(format!(
                    "glasses[{idx}].original_revealed is Some but current_revealed is None"
                ));
            }
        }

        // Verify Astaquila bottle presence & revealed original bottles vs offered_bottles (`B_init`).
        if matches!(
            self.phase,
            Phase::BottleDecision
                | Phase::TrickPhase
                | Phase::PickOneGlass
                | Phase::PickTwoGlasses
                | Phase::SmashGlass
                | Phase::DiscardExcess
        ) && !astaquila_active
            && self.offered_bottles.contains(&BottleKind::Astaquila)
        {
            return Err(
                "offered_bottles cannot contain Astaquila when FemmeTrick::Astaquila is not active"
                    .to_string(),
            );
        }
        if matches!(
            self.phase,
            Phase::TrickPhase
                | Phase::PickOneGlass
                | Phase::PickTwoGlasses
                | Phase::SmashGlass
                | Phase::DiscardExcess
        ) {
            let mut remaining = [0u8; NUM_BOTTLES];
            for &b in &self.offered_bottles {
                remaining[b.index()] += 1;
            }
            for (idx, g) in self.glasses.iter().enumerate() {
                if let Some(orig) = g.original_revealed {
                    if remaining[orig.index()] == 0 {
                        return Err(format!(
                            "glasses[{idx}].original_revealed ({orig}) exceeds offered_bottles multiset {:?}",
                            self.offered_bottles
                        ));
                    }
                    remaining[orig.index()] -= 1;
                }
            }
        }

        Ok(())
    }

    fn to_projection_game_state(self) -> GameState {
        let mut glasses = [GlassSlot::default(); NUM_GLASSES];
        for (dst, src) in glasses.iter_mut().zip(self.glasses.iter()) {
            *dst = GlassSlot {
                original_bottle: src.original_revealed.unwrap_or(BottleKind::Hellquila),
                original_revealed: src.original_revealed.is_some(),
                current_bottle: src.current_revealed.unwrap_or(BottleKind::Hellquila),
                current_revealed: src.current_revealed.is_some(),
                publicly_revealed: src.publicly_revealed,
                blessing_mult: src.blessing_mult,
                rule_mult_applies: src.rule_mult_applies,
            };
        }

        let (phase, truncated_phase) = if self.truncated {
            (Phase::Terminal, Some(self.phase))
        } else {
            (self.phase, None)
        };

        GameState {
            rng: RngState::seed_from_u64(0),
            phase,
            truncated_phase,
            outcome: Outcome::Ongoing,
            overkill: false,
            turn: self.turn,
            steps: 0,
            round: self.round,
            lives: self.lives,
            player_intox: self.player_intox,
            player_limit: self.player_limit,
            initial_player_limit: self.player_limit,
            permanent_player_limit: self.player_limit,
            femme_intox: self.femme_intox,
            femme_limit: self.femme_limit,
            coins: self.coins,
            femme_drink_counter: self.femme_drink_counter,
            force_femme_trick: false,
            proposed_femme_tricks: self.proposed_femme_tricks,
            active_femme_tricks: self.active_femme_tricks,
            restricted_trick: self.restricted_trick,
            astaquila_abv: self.astaquila_abv,
            offered_bottles: self.offered_bottles,
            glasses,
            active_hand: self.active_hand,
            livers_by_turn_lv: self.livers_by_turn_lv,
            bad_buzz_by_turn: self.bad_buzz_by_turn,
            free_bottle_changes_left: self.free_bottle_changes_left,
            bottle_paid_changes_this_turn: self.bottle_paid_changes_this_turn,
            rerolls_this_phase: self.rerolls_this_phase,
            tricks_used_this_turn: self.tricks_used_this_turn,
            two_hand_played_lv: self.two_hand_played_lv,
            bell_played_lv: self.bell_played_lv,
            bell_predetermined_success: None,
            breakthrough_played_lv: 0,
            pukey_kiss_active_lv: self.pukey_kiss_active_lv,
            doping_pending_by_lv: self.doping_pending_by_lv,
            last_turn_summary: TurnSummary::default(),
        }
    }
}

/// Validate `cfg` and `state`, then encode exact `(obs[135], action_mask[48], u_pool, glass_summaries)`.
pub fn encode_public_state(
    state: &PublicState,
    cfg: &GameConfig,
) -> Result<EncodedPublicState, String> {
    cfg.validate()?;
    state.validate(cfg)?;
    let proj = state.to_projection_game_state();

    let mut obs = [0.0f32; OBS_DIM];
    encode_observation(&proj, cfg, &mut obs);
    let mut mask = action_mask(&proj, cfg);
    // The proposal does not reveal the permitted type. While the hand is
    // obscured, don't recommend a card the player may be unable to use.
    if state.phase == Phase::TrickPhase
        && state.active_femme_tricks.contains(FemmeTrick::Restriction)
        && state.restricted_trick.is_none()
    {
        let end = shottrick_core::Action::EndTrickPhase.to_id();
        for (id, legal) in mask.iter_mut().enumerate() {
            *legal &= id == end;
        }
    }
    if let Some(first) = state.first_glass_pick {
        for pair in 0..3 {
            let (_, _, remaining) = shottrick_core::Action::two_glass_pair(pair);
            if remaining == first {
                mask[shottrick_core::Action::PickTwoGlasses(pair).to_id()] = false;
            }
        }
    }
    let change = match state.phase {
        Phase::FemmeTrickDecision => Some((shottrick_core::Action::ChangeFemmeTrick, state.displayed_femme_cost)),
        Phase::BottleDecision => Some((shottrick_core::Action::ChangeBottles, state.displayed_bottle_cost)),
        _ => None,
    };
    if let Some((action, cost)) = change {
        if state.change_price_unknown {
            mask[action.to_id()] = false;
        } else if let Some(cost) = cost {
            mask[action.to_id()] = !state.truncated && state.coins >= cost
                && state.rerolls_this_phase < cfg.economy.max_changes_per_phase;
        }
    }
    let u_pool = unrevealed_pool(&proj);
    let glasses = compute_glass_summaries(&proj, cfg, &u_pool);

    Ok(EncodedPublicState {
        obs,
        action_mask: mask,
        u_pool,
        glasses,
    })
}

impl EncodedPublicState {
    pub fn summary(&self, phase: Phase) -> PublicStateSummary {
        let legal_action_ids = self
            .action_mask
            .iter()
            .enumerate()
            .filter_map(|(id, &ok)| ok.then_some(id))
            .collect();
        PublicStateSummary {
            phase,
            u_pool: self.u_pool,
            glasses: self.glasses,
            legal_action_ids,
        }
    }
}

impl PublicStateSummary {
    pub fn to_json_string(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| format!("failed to serialize summary: {e}"))
    }
}

fn compute_glass_summaries(
    state: &GameState,
    cfg: &GameConfig,
    u_pool: &[u8; NUM_BOTTLES],
) -> [GlassSummary; NUM_GLASSES] {
    let mut out = [GlassSummary {
        index: 0,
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
    }; NUM_GLASSES];

    let active_glasses = matches!(
        state.observable_phase(),
        Phase::TrickPhase | Phase::PickOneGlass | Phase::PickTwoGlasses | Phase::SmashGlass
    );
    let liver_total = state.liver_current_reduce(cfg);
    let bad_buzz_total = state.bad_buzz_current_add(cfg);
    let decree = state.active_femme_tricks.contains(FemmeTrick::Decree);
    let last_call = state.active_femme_tricks.contains(FemmeTrick::LastCall);
    let overkill_thresh = state
        .femme_limit
        .saturating_add(cfg.match_rules.overkill_margin);
    let pool_total: u32 = u_pool.iter().map(|&c| c as u32).sum();

    for (g, summary) in out.iter_mut().enumerate() {
        let slot = state.glasses[g];
        summary.index = g;
        summary.revealed_bottle = slot.current_revealed.then_some(slot.current_bottle);
        summary.publicly_revealed = slot.publicly_revealed;
        summary.blessing_mult = slot.blessing_mult;
        summary.rule_mult_applies = slot.rule_mult_applies;

        if !active_glasses {
            continue;
        }

        if slot.current_revealed {
            let b = slot.current_bottle;
            let eff = effective_abv_for_slot(
                b,
                slot.blessing_mult,
                slot.rule_mult_applies,
                state,
                cfg,
            );
            let (w, hi, safe, leth, ok) = evaluate_single_bottle_outcome(
                b,
                eff,
                state,
                cfg,
                liver_total,
                bad_buzz_total,
                decree,
                last_call,
                overkill_thresh,
            );
            summary.expected_abv = eff as f32;
            summary.prob_water = w;
            summary.prob_high_abv = hi;
            summary.prob_safe_player = safe;
            summary.prob_lethal_femme = leth;
            summary.prob_overkill_femme = ok;
        } else if pool_total > 0 {
            let inv = 1.0 / (pool_total as f32);
            let mut exp_abv = 0.0f32;
            let mut p_water = 0.0f32;
            let mut p_high = 0.0f32;
            let mut p_safe = 0.0f32;
            let mut p_lethal = 0.0f32;
            let mut p_ok = 0.0f32;

            for (b_idx, &cnt) in u_pool.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                let prob = (cnt as f32) * inv;
                let b = BottleKind::ALL[b_idx];
                let eff = effective_abv_for_slot(
                    b,
                    slot.blessing_mult,
                    slot.rule_mult_applies,
                    state,
                    cfg,
                );
                let (w, hi, safe, leth, ok) = evaluate_single_bottle_outcome(
                    b,
                    eff,
                    state,
                    cfg,
                    liver_total,
                    bad_buzz_total,
                    decree,
                    last_call,
                    overkill_thresh,
                );
                exp_abv += prob * (eff as f32);
                p_water += prob * w;
                p_high += prob * hi;
                p_safe += prob * safe;
                p_lethal += prob * leth;
                p_ok += prob * ok;
            }
            summary.expected_abv = exp_abv;
            summary.prob_water = p_water;
            summary.prob_high_abv = p_high;
            summary.prob_safe_player = p_safe;
            summary.prob_lethal_femme = p_lethal;
            summary.prob_overkill_femme = p_ok;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use shottrick_core::{Action, PRESET_NAMES, RngState, reset, step_id};

    #[test]
    fn two_hand_only_offers_pairs_containing_the_first_pick() {
        let cfg = GameConfig::preset("stage3_full_battle").unwrap();
        let mut ps = PublicState {
            phase: Phase::PickTwoGlasses,
            two_hand_played_lv: 2,
            ..PublicState::default()
        };
        for first in 0..3 {
            ps.first_glass_pick = Some(first);
            let mask = encode_public_state(&ps, &cfg).unwrap().action_mask;
            assert_eq!(mask.iter().filter(|&&yes| yes).count(), 2);
            for pair in 0..3 {
                let (a, b, _) = Action::two_glass_pair(pair);
                assert_eq!(mask[Action::PickTwoGlasses(pair).to_id()], first == a || first == b);
            }
        }
        ps.first_glass_pick = Some(3);
        assert!(ps.validate(&cfg).is_err());
    }

    #[test]
    fn unread_live_prices_disable_only_changes() {
        let cfg = GameConfig::preset("stage3_full_battle").unwrap();
        let mut ps = PublicState {
            phase: Phase::BottleDecision,
            coins: 500,
            change_price_unknown: true,
            ..PublicState::default()
        };
        for (phase, change) in [
            (Phase::BottleDecision, Action::ChangeBottles),
            (Phase::FemmeTrickDecision, Action::ChangeFemmeTrick),
        ] {
            ps.phase = phase;
            if phase == Phase::FemmeTrickDecision {
                ps.proposed_femme_tricks.insert(FemmeTrick::TrickTax);
            }
            let mask = encode_public_state(&ps, &cfg).unwrap().action_mask;
            assert!(!mask[change.to_id()]);
            assert_eq!(mask.iter().filter(|&&legal| legal).count(), 1);
        }
    }

    #[test]
    fn live_price_controls_affordability_without_changing_simulated_prices() {
        let cfg = GameConfig::preset("stage3_full_battle").unwrap();
        let mut ps = PublicState {
            phase: Phase::BottleDecision,
            coins: 30,
            ..PublicState::default()
        };
        let can_change = |p: &PublicState| {
            encode_public_state(p, &cfg).unwrap().action_mask[Action::ChangeBottles.to_id()]
        };
        assert!(can_change(&ps));
        ps.displayed_bottle_cost = Some(40);
        assert!(!can_change(&ps));
        ps.coins = 40;
        assert!(can_change(&ps));
        ps.rerolls_this_phase = cfg.economy.max_changes_per_phase;
        assert!(!can_change(&ps));
    }

    #[test]
    fn public_state_projection_is_bit_identical_to_simulation_across_all_presets() {
        let mut rng = RngState::seed_from_u64(0xDEAD_BEEF);
        let mut checked_states = 0usize;

        for &preset in PRESET_NAMES {
            let mut cfg = GameConfig::preset(preset).unwrap();
            for auto_skip in [false, true] {
                cfg.match_rules.auto_skip_trivial_phases = auto_skip;
                for ep in 0..25u64 {
                    let mut st = reset(&cfg, ep * 31 + 7);
                    loop {
                        let pub_state = PublicState::from_game_state(&st);
                        let encoded = encode_public_state(&pub_state, &cfg).unwrap();

                        let mut sim_obs = [0.0f32; OBS_DIM];
                        encode_observation(&st, &cfg, &mut sim_obs);
                        let sim_mask = action_mask(&st, &cfg);

                        assert_eq!(
                            encoded.obs, sim_obs,
                            "obs mismatch on preset={preset} auto_skip={auto_skip} ep={ep} phase={:?}",
                            st.phase
                        );
                        assert_eq!(
                            encoded.action_mask, sim_mask,
                            "mask mismatch on preset={preset} auto_skip={auto_skip} ep={ep} phase={:?} truncated={:?}",
                            st.phase, st.truncated_phase
                        );
                        checked_states += 1;

                        if st.phase == Phase::Terminal {
                            break;
                        }
                        let mut legal = [0usize; NUM_ACTIONS];
                        let mut n = 0usize;
                        for (id, &ok) in sim_mask.iter().enumerate() {
                            if ok {
                                legal[n] = id;
                                n += 1;
                            }
                        }
                        let act = legal[rng.gen_range_usize(n)];
                        let res = step_id(&mut st, &cfg, act).unwrap();
                        if res.terminated || res.truncated {
                            // Verify terminal & truncated states match BOTH obs AND action_mask!
                            let end_pub = PublicState::from_game_state(&st);
                            let end_enc = encode_public_state(&end_pub, &cfg).unwrap();
                            let mut end_obs = [0.0f32; OBS_DIM];
                            encode_observation(&st, &cfg, &mut end_obs);
                            assert_eq!(end_enc.obs, end_obs);
                            assert_eq!(end_enc.action_mask, action_mask(&st, &cfg));
                            checked_states += 1;
                            break;
                        }
                    }
                }
            }
        }
        assert!(checked_states > 1000);
    }

    #[test]
    fn public_state_json_roundtrip_and_validation_guards() {
        let cfg = GameConfig::preset("stage3_full_battle").unwrap();
        let mut ps = PublicState {
            phase: Phase::TrickPhase,
            player_intox: 15,
            player_limit: 50,
            femme_intox: 35,
            femme_limit: 50,
            coins: 40,
            offered_bottles: [
                BottleKind::Water,
                BottleKind::Hellquila,
                BottleKind::HellSpirytus,
            ],
            ..PublicState::default()
        };
        ps.active_femme_tricks.insert(FemmeTrick::Double);
        ps.active_femme_tricks.insert(FemmeTrick::LastCall);
        ps.glasses[0] = PublicGlass {
            original_revealed: Some(BottleKind::Water),
            current_revealed: Some(BottleKind::Water),
            publicly_revealed: false,
            blessing_mult: 1,
            rule_mult_applies: true,
        };
        ps.glasses[1] = PublicGlass {
            original_revealed: None,
            current_revealed: Some(BottleKind::HellSpirytus),
            publicly_revealed: true,
            blessing_mult: 1,
            rule_mult_applies: false,
        };
        ps.active_hand[TrickKind::Check.index()] = 1;
        ps.active_hand[TrickKind::Blessing.index()] = 2;

        let json = ps.to_json_string_pretty().unwrap();
        assert!(json.contains("\"Double\""));
        assert!(json.contains("\"LastCall\""));
        let decoded = PublicState::from_json_str(&json).unwrap();
        assert_eq!(decoded, ps);

        let encoded = encode_public_state(&decoded, &cfg).unwrap();
        assert!(encoded.obs.iter().all(|v| v.is_finite()));
        assert!(encoded.action_mask[Action::PlayCheck(2).to_id()]);
        assert!(!encoded.action_mask[Action::PlayCheck(0).to_id()]);
        assert!(!encoded.action_mask[Action::PlayCheck(1).to_id()]);
        assert_eq!(encoded.glasses[0].revealed_bottle, Some(BottleKind::Water));
        assert_eq!(encoded.glasses[1].revealed_bottle, Some(BottleKind::HellSpirytus));
        assert_eq!(encoded.glasses[2].revealed_bottle, None);

        // Validation guards:
        let mut bad = ps;
        bad.two_hand_played_lv = 5;
        assert!(encode_public_state(&bad, &cfg).is_err());

        let mut bad2 = ps;
        bad2.glasses[2].publicly_revealed = true;
        assert!(encode_public_state(&bad2, &cfg).is_err());

        let mut bad3 = ps;
        bad3.glasses[2].original_revealed = Some(BottleKind::Belphemide);
        bad3.glasses[2].current_revealed = Some(BottleKind::Belphemide);
        assert!(encode_public_state(&bad3, &cfg).is_err());

        let mut bad4 = ps;
        bad4.glasses[0].blessing_mult = 0;
        assert!(encode_public_state(&bad4, &cfg).is_err());

        let mut bad5 = ps;
        bad5.phase = Phase::PickTwoGlasses;
        bad5.two_hand_played_lv = 0;
        assert!(encode_public_state(&bad5, &cfg).is_err());

        // Regression guards from Carbon review (#2, #3, #9):
        // Unbounded i32 / overflow guard
        let mut bad_lim = ps;
        bad_lim.player_limit = i32::MAX;
        bad_lim.active_femme_tricks.insert(FemmeTrick::BrainFog);
        assert!(encode_public_state(&bad_lim, &cfg).is_err());

        // Private check missing original_revealed
        let mut bad_priv = ps;
        bad_priv.glasses[0].original_revealed = None;
        assert!(encode_public_state(&bad_priv, &cfg).is_err());

        // Public H&H with rule_mult_applies = true or non-Water/HellSpirytus bottle
        let mut bad_hh = ps;
        bad_hh.glasses[1].rule_mult_applies = true;
        assert!(encode_public_state(&bad_hh, &cfg).is_err());

        let mut bad_hh2 = ps;
        bad_hh2.glasses[1].current_revealed = Some(BottleKind::Hellquila);
        assert!(encode_public_state(&bad_hh2, &cfg).is_err());

        let mut restricted = PublicState { phase: Phase::TrickPhase, ..PublicState::default() };
        restricted.active_femme_tricks.insert(FemmeTrick::Restriction);
        restricted.active_hand[TrickKind::Check.index()] = 3;
        restricted.active_hand[TrickKind::TwoHand.index()] = 1;
        restricted.player_intox = 15;
        let unknown = encode_public_state(&restricted, &cfg).unwrap();
        assert_eq!(unknown.summary(restricted.phase).legal_action_ids, vec![Action::EndTrickPhase.to_id()]);
        restricted.restricted_trick = Some(TrickKind::TwoHand);
        let known = encode_public_state(&restricted, &cfg).unwrap();
        assert!(!known.action_mask[Action::PlayCheck(0).to_id()]);
        assert!(known.action_mask[Action::PlayTwoHand.to_id()]);

        // DiscardExcess with empty hand
        let bad_disc = PublicState {
            phase: Phase::DiscardExcess,
            ..PublicState::default()
        };
        assert!(encode_public_state(&bad_disc, &cfg).is_err());

        // discard_required bounds & phase coupling
        let mut bad_disc_req = PublicState {
            phase: Phase::DiscardExcess,
            discard_required: Some(0),
            ..PublicState::default()
        };
        bad_disc_req.active_hand[TrickKind::Check.index()] = 2;
        assert!(encode_public_state(&bad_disc_req, &cfg).is_err());
        bad_disc_req.discard_required = Some(13);
        assert!(encode_public_state(&bad_disc_req, &cfg).is_err());
        bad_disc_req.discard_required = Some(2);
        assert!(encode_public_state(&bad_disc_req, &cfg).is_ok());

        let mut bad_disc_phase = ps;
        bad_disc_phase.discard_required = Some(1);
        assert!(encode_public_state(&bad_disc_phase, &cfg).is_err());

        // RoundTransition on non-showdown preset
        let bad_rt = PublicState {
            phase: Phase::RoundTransition,
            ..PublicState::default()
        };
        assert!(encode_public_state(&bad_rt, &cfg).is_err());

        // Stale two_hand_played_lv outside PickTwoGlasses
        let mut bad_th = ps;
        bad_th.two_hand_played_lv = 2;
        assert!(encode_public_state(&bad_th, &cfg).is_err());

        // Truncated state preserves live obs while masking all actions off
        let mut trunc_ps = ps;
        trunc_ps.truncated = true;
        let trunc_enc = encode_public_state(&trunc_ps, &cfg).unwrap();
        assert_eq!(trunc_enc.obs[Phase::TrickPhase.index()], 1.0);
        assert!(trunc_enc.action_mask.iter().all(|&ok| !ok));

        // Unvalidated GameConfig rejected
        let mut bad_cfg = cfg.clone();
        bad_cfg.tricks.heaven_hell_skill_prob[0] = f32::NAN;
        assert!(encode_public_state(&ps, &bad_cfg).is_err());

        // Unknown JSON field rejected
        assert!(PublicState::from_json_str(r#"{"unknown_field": 1}"#).is_err());
    }
}
