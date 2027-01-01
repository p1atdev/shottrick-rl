//! Core deterministic state machine, action masking, and exact Bayesian pool queries for PGST.

use crate::config::{FemmeAiMode, GameConfig};
use crate::rng::RngState;
use crate::state::{GameState, TurnSummary};
use crate::types::{
    Action, BottleKind, FemmeTrick, FemmeTrickSet, GlassSlot, NUM_ACTIONS, NUM_BASE_BOTTLES,
    NUM_BOTTLES, NUM_GLASSES, NUM_TRICKS, Outcome, Phase, StepError, StepResult, TrickKind,
};

/// Create a fresh `GameState` from `cfg` and deterministic `seed`.
pub fn reset(cfg: &GameConfig, seed: u64) -> GameState {
    let mut rng = RngState::seed_from_u64(seed);

    let mut active_hand = [0u8; NUM_TRICKS];
    let unlocked = unlocked_tricks(cfg);
    if !unlocked.is_empty() {
        for _ in 0..cfg.match_rules.initial_hand_size {
            let pick = unlocked[rng.gen_range_usize(unlocked.len())];
            active_hand[pick.index()] = active_hand[pick.index()].saturating_add(1);
        }
    }

    let player_limit = if cfg.match_rules.player_limit_min > 0 {
        rng.gen_range_i32_inclusive(
            cfg.match_rules.player_limit_min,
            cfg.match_rules.player_limit_max,
        )
    } else {
        cfg.match_rules.player_limit
    };
    let start_round = if cfg.showdown.enabled && cfg.showdown.start_round_min > 0 {
        rng.gen_range_i32_inclusive(
            cfg.showdown.start_round_min as i32,
            cfg.showdown.start_round_max as i32,
        ) as u16
    } else {
        1
    };
    let femme_limit = if cfg.showdown.enabled {
        cfg.showdown.femme_limit_for_round(start_round)
    } else if cfg.match_rules.femme_limit_min > 0 {
        if cfg.match_rules.femme_limit_log_uniform {
            rng.gen_log_uniform_i32_inclusive(
                cfg.match_rules.femme_limit_min,
                cfg.match_rules.femme_limit_max,
            )
        } else {
            rng.gen_range_i32_inclusive(
                cfg.match_rules.femme_limit_min,
                cfg.match_rules.femme_limit_max,
            )
        }
    } else {
        cfg.match_rules.femme_limit
    };
    let initial_lives = if cfg.showdown.enabled {
        cfg.showdown.initial_lives
    } else {
        0
    };

    let mut state = GameState {
        rng,
        phase: Phase::BottleDecision,
        truncated_phase: None,
        outcome: Outcome::Ongoing,
        overkill: false,
        turn: 1,
        steps: 0,
        round: start_round,
        lives: initial_lives,
        player_intox: 0,
        player_limit,
        initial_player_limit: player_limit,
        permanent_player_limit: player_limit,
        femme_intox: 0,
        femme_limit,
        coins: cfg.match_rules.initial_coins.clamp(0, cfg.match_rules.max_coins),
        femme_drink_counter: 0,
        force_femme_trick: false,
        proposed_femme_tricks: FemmeTrickSet::EMPTY,
        active_femme_tricks: FemmeTrickSet::EMPTY,
        restricted_trick: None,
        astaquila_abv: 0,
        offered_bottles: [BottleKind::Hellquila; NUM_GLASSES],
        glasses: [GlassSlot::default(); NUM_GLASSES],
        active_hand,
        livers_by_turn_lv: [[0; 4]; 2],
        bad_buzz_by_turn: [0; 3],
        free_bottle_changes_left: cfg.economy.free_bottle_changes_per_match,
        bottle_paid_changes_this_turn: 0,
        rerolls_this_phase: 0,
        tricks_used_this_turn: 0,
        two_hand_played_lv: 0,
        bell_played_lv: 0,
        bell_predetermined_success: None,
        breakthrough_played_lv: 0,
        pukey_kiss_active_lv: 0,
        doping_pending_by_lv: [0; 4],
        last_turn_summary: TurnSummary::default(),
    };

    begin_turn(&mut state, cfg);
    if cfg.match_rules.auto_skip_trivial_phases {
        let mut dummy_coins = 0;
        let mut dummy_rew = 0.0;
        auto_skip_trivial(&mut state, cfg, &mut dummy_coins, &mut dummy_rew);
    }
    state
}

/// Compute the effective trigger level (`0` = cannot trigger, `1..=4` = Lv1..Lv4) of `trick`.
#[inline]
pub fn effective_trick_level(state: &GameState, cfg: &GameConfig, trick: TrickKind) -> u8 {
    let max_lv = cfg.tricks.unlocked_max_levels[trick.index()].min(4);
    if max_lv == 0 {
        return 0;
    }
    let brain_fog = if trick == TrickKind::PukeyKiss && !cfg.match_rules.brain_fog_affects_pukey_kiss
    {
        0
    } else {
        state.brain_fog_offset(cfg)
    };
    let mut best = 0u8;
    for lv in 1..=max_lv {
        let req = cfg
            .tricks
            .req_for_level(trick, (lv - 1) as usize, state.player_limit)
            .saturating_add(brain_fog);
        if state.player_intox >= req {
            best = lv;
        }
    }
    best
}

/// Publicly observable legality check for playing a trick card (not including target/loop checks).
#[inline]
pub fn can_activate_trick(state: &GameState, cfg: &GameConfig, trick: TrickKind) -> bool {
    if state.active_hand[trick.index()] == 0 {
        return false;
    }
    if effective_trick_level(state, cfg, trick) == 0 {
        return false;
    }
    if state.active_femme_tricks.contains(FemmeTrick::Restriction)
        && let Some(allowed) = state.restricted_trick
        && allowed != trick
    {
        return false;
    }
    if state.active_femme_tricks.contains(FemmeTrick::TrickTax) {
        let tax = cfg.economy.trick_tax_cost * state.coin_mult();
        if state.coins < tax {
            return false;
        }
    }
    true
}

/// Compute the exact public-information-only legal action mask `[bool; NUM_ACTIONS]`.
pub fn action_mask(state: &GameState, cfg: &GameConfig) -> [bool; NUM_ACTIONS] {
    let mut mask = [false; NUM_ACTIONS];
    match state.phase {
        Phase::FemmeTrickDecision => {
            mask[Action::AcceptFemmeTrick.to_id()] = true;
            // H2: Proposed Double/Triple has not been accepted yet, so reroll uses base cost.
            if state.coins >= cfg.economy.femme_trick_change_cost
                && state.rerolls_this_phase < cfg.economy.max_changes_per_phase
            {
                mask[Action::ChangeFemmeTrick.to_id()] = true;
            }
        }
        Phase::BottleDecision => {
            mask[Action::AcceptBottles.to_id()] = true;
            let cost = state.current_bottle_change_cost(cfg);
            if state.coins >= cost && state.rerolls_this_phase < cfg.economy.max_changes_per_phase {
                mask[Action::ChangeBottles.to_id()] = true;
            }
        }
        Phase::TrickPhase => {
            mask[Action::EndTrickPhase.to_id()] = true;
            let under_cap = state.tricks_used_this_turn < cfg.match_rules.max_tricks_per_turn;

            if under_cap && can_activate_trick(state, cfg, TrickKind::Check) {
                for g in 0..NUM_GLASSES {
                    if !state.glasses[g].current_revealed {
                        mask[Action::PlayCheck(g as u8).to_id()] = true;
                    }
                }
            }
            if under_cap && can_activate_trick(state, cfg, TrickKind::Blessing) {
                let cap = cfg.match_rules.max_glass_abv as u8;
                for g in 0..NUM_GLASSES {
                    let slot = state.glasses[g];
                    // C1: Strictly public-state check only (zero hidden-glass leakage).
                    let publicly_blocked_water = slot.current_revealed
                        && !cfg.match_rules.water_blessable
                        && slot.current_bottle == BottleKind::Water;
                    if slot.blessing_mult < cap && !publicly_blocked_water {
                        mask[Action::PlayBlessing(g as u8).to_id()] = true;
                    }
                }
            }
            if under_cap && can_activate_trick(state, cfg, TrickKind::HeavenHell) {
                for g in 0..NUM_GLASSES {
                    mask[Action::PlayHeavenHellWater(g as u8).to_id()] = true;
                    mask[Action::PlayHeavenHellSpirytus(g as u8).to_id()] = true;
                }
            }
            // Phase-advancing tricks are always allowed even at max_tricks_per_turn (cannot loop).
            if can_activate_trick(state, cfg, TrickKind::TwoHand) {
                mask[Action::PlayTwoHand.to_id()] = true;
            }
            if under_cap && can_activate_trick(state, cfg, TrickKind::CoolOff) {
                mask[Action::PlayCoolOff.to_id()] = true;
            }
            if can_activate_trick(state, cfg, TrickKind::BellOfConfusion) {
                mask[Action::PlayBellOfConfusion.to_id()] = true;
            }
            if can_activate_trick(state, cfg, TrickKind::Breakthrough) {
                mask[Action::PlayBreakthrough.to_id()] = true;
            }
            if under_cap && can_activate_trick(state, cfg, TrickKind::Doping) {
                mask[Action::PlayDoping.to_id()] = true;
            }
            let kiss_allowed_cap = cfg.match_rules.pukey_kiss_ends_trick_phase || under_cap;
            if kiss_allowed_cap
                && state.pukey_kiss_active_lv == 0
                && can_activate_trick(state, cfg, TrickKind::PukeyKiss)
            {
                mask[Action::PlayPukeyKiss.to_id()] = true;
            }
            if under_cap && can_activate_trick(state, cfg, TrickKind::ResettingShot) {
                let enough_cards = !cfg.match_rules.resetting_shot_requires_other_card
                    || state.total_active_hand() >= 2;
                if enough_cards {
                    mask[Action::PlayResettingShot.to_id()] = true;
                }
            }
        }
        Phase::PickOneGlass => {
            for g in 0..NUM_GLASSES {
                mask[Action::PickGlass(g as u8).to_id()] = true;
            }
        }
        Phase::PickTwoGlasses => {
            for p in 0..NUM_GLASSES {
                mask[Action::PickTwoGlasses(p as u8).to_id()] = true;
            }
        }
        Phase::SmashGlass => {
            for g in 0..NUM_GLASSES {
                mask[Action::SmashGlass(g as u8).to_id()] = true;
            }
        }
        Phase::DiscardExcess => {
            for t in TrickKind::ALL {
                if state.active_hand[t.index()] > 0 {
                    mask[Action::DiscardTrick(t).to_id()] = true;
                }
            }
            if state.total_livers() > 0 {
                mask[Action::DiscardDevilLiver.to_id()] = true;
            }
            let total_bad = state.total_bad_buzz();
            if total_bad > 0
                && (cfg.match_rules.can_discard_bad_buzz
                    || (state.total_active_hand() == 0 && state.total_livers() == 0))
            {
                mask[Action::DiscardBadBuzz.to_id()] = true;
            }
        }
        Phase::RoundTransition => {
            mask[Action::NextRound.to_id()] = true;
            if state.coins >= cfg.showdown.skip_5_cost
                && state.round.saturating_add(1) < cfg.showdown.total_rounds
            {
                mask[Action::Skip5Rounds.to_id()] = true;
            }
            if state.coins >= cfg.showdown.skip_10_cost
                && state.round.saturating_add(5) < cfg.showdown.total_rounds
            {
                mask[Action::Skip10Rounds.to_id()] = true;
            }
        }
        Phase::Terminal => {}
    }
    mask
}

/// Compute exact remaining unrevealed original-bottle multiset `U_pool = B_init \ {original | original_revealed}` (C2).
#[inline]
pub fn unrevealed_pool(state: &GameState) -> [u8; NUM_BOTTLES] {
    let mut counts = [0u8; NUM_BOTTLES];
    match state.observable_phase() {
        Phase::FemmeTrickDecision | Phase::RoundTransition | Phase::Terminal => counts,
        Phase::BottleDecision => {
            for &b in &state.offered_bottles {
                counts[b.index()] += 1;
            }
            counts
        }
        Phase::TrickPhase
        | Phase::PickOneGlass
        | Phase::PickTwoGlasses
        | Phase::SmashGlass
        | Phase::DiscardExcess => {
            for &b in &state.offered_bottles {
                counts[b.index()] += 1;
            }
            for slot in &state.glasses {
                if slot.original_revealed {
                    let idx = slot.original_bottle.index();
                    debug_assert!(counts[idx] > 0);
                    counts[idx] = counts[idx].saturating_sub(1);
                }
            }
            counts
        }
    }
}

/// Public base ABV helper that resolves dynamic `BottleKind::Astaquila` from `state.astaquila_abv` (M1).
#[inline]
pub fn base_abv_for(bottle: BottleKind, state: &GameState, cfg: &GameConfig) -> i32 {
    match bottle {
        BottleKind::Astaquila => state.astaquila_abv.min(cfg.match_rules.max_glass_abv),
        _ => cfg.drinks.base_abv(bottle),
    }
}

/// Compute the effective ABV of a bottle given a glass blessing multiplier, whether turn-start
/// rule multipliers (Double / Triple) apply to this slot, and active rules.
#[inline]
pub fn effective_abv_for_slot(
    bottle: BottleKind,
    blessing_mult: u8,
    rule_mult_applies: bool,
    state: &GameState,
    cfg: &GameConfig,
) -> i32 {
    let base = base_abv_for(bottle, state, cfg);
    let mult = if bottle == BottleKind::Water && !cfg.match_rules.water_blessable {
        1
    } else {
        blessing_mult as i32
    };
    let max_abv = cfg.match_rules.max_glass_abv;
    let blessed = base.saturating_mul(mult).clamp(-max_abv, max_abv);
    let rule_mult = if rule_mult_applies {
        state.abv_mult()
    } else {
        1
    };
    if cfg.match_rules.cap_abv_after_rule_mult {
        blessed.saturating_mul(rule_mult).clamp(-max_abv, max_abv)
    } else {
        blessed.saturating_mul(rule_mult)
    }
}

/// Compute the effective ABV of an initially poured bottle (`rule_mult_applies = true`).
#[inline]
pub fn effective_abv_for(
    bottle: BottleKind,
    blessing_mult: u8,
    state: &GameState,
    cfg: &GameConfig,
) -> i32 {
    effective_abv_for_slot(bottle, blessing_mult, true, state, cfg)
}

/// Advance the game by a single action ID (`0..NUM_ACTIONS`).
pub fn step_id(
    state: &mut GameState,
    cfg: &GameConfig,
    action_id: usize,
) -> Result<StepResult, StepError> {
    let action = Action::from_id(action_id).ok_or(StepError::InvalidActionId(action_id))?;
    step(state, cfg, action)
}

/// Advance the game by one validated `Action`.
pub fn step(
    state: &mut GameState,
    cfg: &GameConfig,
    action: Action,
) -> Result<StepResult, StepError> {
    if state.phase == Phase::Terminal {
        return Err(StepError::AlreadyTerminal);
    }
    let mask = action_mask(state, cfg);
    if !mask[action.to_id()] {
        return Err(StepError::IllegalAction {
            phase: state.phase,
            action,
        });
    }

    let prev_turn = state.turn;
    let mut coin_delta = 0i32;
    let mut reward = 0.0f32;
    let is_optional = action.is_optional_non_advancing()
        && !(action == Action::PlayPukeyKiss && cfg.match_rules.pukey_kiss_ends_trick_phase);
    if is_optional {
        reward += cfg.rewards.optional_action_penalty;
    }

    state.steps = state.steps.saturating_add(1);
    apply_action_inner(state, cfg, action, &mut coin_delta, &mut reward);

    if cfg.match_rules.auto_skip_trivial_phases && state.phase != Phase::Terminal {
        auto_skip_trivial(state, cfg, &mut coin_delta, &mut reward);
    }

    if state.turn > prev_turn && state.phase != Phase::Terminal {
        reward += cfg.rewards.turn_penalty;
    }

    let mut terminated = state.phase == Phase::Terminal;
    let mut truncated = false;

    if !terminated
        && (state.turn > cfg.match_rules.max_turns
            || state.steps >= cfg.match_rules.max_steps_per_episode)
    {
        state.truncated_phase = Some(state.phase);
        state.phase = Phase::Terminal;
        truncated = true;
    }

    if terminated {
        reward += match state.outcome {
            Outcome::Win => {
                cfg.rewards.win
                    + if state.overkill {
                        cfg.rewards.overkill_bonus
                    } else {
                        0.0
                    }
            }
            Outcome::Loss => cfg.rewards.loss,
            Outcome::Draw => cfg.rewards.draw,
            Outcome::Ongoing => 0.0,
        };
    }

    if cfg.rewards.coin_delta_weight != 0.0 {
        reward += (coin_delta as f32) * cfg.rewards.coin_delta_weight;
    }

    // `terminated` stays false on truncation for proper PPO GAE bootstrapping.
    if truncated {
        terminated = false;
    }

    Ok(StepResult {
        reward,
        terminated,
        truncated,
        outcome: state.outcome,
        overkill: state.overkill,
        coin_delta,
    })
}

fn auto_skip_trivial(
    state: &mut GameState,
    cfg: &GameConfig,
    coin_delta: &mut i32,
    extra_reward: &mut f32,
) {
    loop {
        if matches!(
            state.phase,
            Phase::PickOneGlass | Phase::PickTwoGlasses | Phase::SmashGlass | Phase::Terminal
        ) {
            break;
        }
        let mask = action_mask(state, cfg);
        let mut count = 0usize;
        let mut only_id = 0usize;
        for (id, &legal) in mask.iter().enumerate() {
            if legal {
                count += 1;
                only_id = id;
                if count > 1 {
                    break;
                }
            }
        }
        if count == 1 {
            let act = Action::from_id(only_id).expect("legal action id must decode");
            apply_action_inner(state, cfg, act, coin_delta, extra_reward);
        } else {
            break;
        }
    }
}

fn apply_action_inner(
    state: &mut GameState,
    cfg: &GameConfig,
    action: Action,
    coin_delta: &mut i32,
    extra_reward: &mut f32,
) {
    match action {
        Action::AcceptFemmeTrick => {
            state.active_femme_tricks = state.proposed_femme_tricks;
            state.proposed_femme_tricks.clear();
            apply_femme_trick_on_accept(state, cfg);
            enter_bottle_decision(state, cfg);
        }
        Action::ChangeFemmeTrick => {
            let cost = cfg.economy.femme_trick_change_cost;
            spend_coins(state, cost, coin_delta);
            state.rerolls_this_phase = state.rerolls_this_phase.saturating_add(1);
            let prev = state.proposed_femme_tricks;
            sample_proposed_femme_tricks(state, cfg, Some(prev));
        }
        Action::AcceptBottles => {
            enter_trick_phase(state);
        }
        Action::ChangeBottles => {
            if state.free_bottle_changes_left > 0 {
                state.free_bottle_changes_left -= 1;
            } else {
                let cost = state.current_bottle_change_cost(cfg);
                spend_coins(state, cost, coin_delta);
                state.bottle_paid_changes_this_turn =
                    state.bottle_paid_changes_this_turn.saturating_add(1);
            }
            state.rerolls_this_phase = state.rerolls_this_phase.saturating_add(1);
            state.offered_bottles = sample_bottles(state, cfg);
        }
        Action::EndTrickPhase => {
            state.phase = Phase::PickOneGlass;
        }
        Action::PlayCheck(g) => {
            let lv = consume_trick(state, cfg, TrickKind::Check, coin_delta);
            let idx = g as usize;
            state.glasses[idx].original_revealed = true;
            state.glasses[idx].current_revealed = true;
            let extra_prob = cfg.tricks.check_extra_reveal_prob[(lv - 1) as usize];
            if state.rng.gen_bool(extra_prob) {
                let mut hidden = [0usize; NUM_GLASSES];
                let mut n = 0usize;
                for i in 0..NUM_GLASSES {
                    if !state.glasses[i].current_revealed {
                        hidden[n] = i;
                        n += 1;
                    }
                }
                if n > 0 {
                    let pick = hidden[state.rng.gen_range_usize(n)];
                    state.glasses[pick].original_revealed = true;
                    state.glasses[pick].current_revealed = true;
                }
            }
        }
        Action::PlayBlessing(g) => {
            let lv = consume_trick(state, cfg, TrickKind::Blessing, coin_delta);
            let mult = cfg.tricks.blessing_multiplier[(lv - 1) as usize] as u32;
            let idx = g as usize;
            let slot = &mut state.glasses[idx];
            // Unconditionally update `blessing_mult` so blessing an unrevealed Water
            // never leaks its identity through Block 9 observation (`effective_abv_for_slot`
            // ignores `blessing_mult` on Water when `!water_blessable`).
            let cap = cfg.match_rules.max_glass_abv as u32;
            slot.blessing_mult = ((slot.blessing_mult as u32) * mult).min(cap) as u8;
            if cfg.match_rules.blessing_reveals_glass {
                // Only mark `original_revealed` if the glass was still showing its original
                // unrevealed pour (do not retroactively leak a vanished Heaven & Hell original).
                // Keep `publicly_revealed` reserved for Heaven & Hell replacements (`rule_mult_applies = false`).
                if !slot.current_revealed {
                    slot.original_revealed = true;
                }
                slot.current_revealed = true;
            }
        }
        Action::PlayHeavenHellWater(g) => {
            let lv = consume_trick(state, cfg, TrickKind::HeavenHell, coin_delta);
            apply_heaven_hell(state, cfg, g as usize, lv, BottleKind::Water);
        }
        Action::PlayHeavenHellSpirytus(g) => {
            let lv = consume_trick(state, cfg, TrickKind::HeavenHell, coin_delta);
            apply_heaven_hell(state, cfg, g as usize, lv, BottleKind::HellSpirytus);
        }
        Action::PlayTwoHand => {
            let lv = consume_trick(state, cfg, TrickKind::TwoHand, coin_delta);
            state.two_hand_played_lv = lv;
            state.phase = Phase::PickTwoGlasses;
        }
        Action::PlayCoolOff => {
            let lv = consume_trick(state, cfg, TrickKind::CoolOff, coin_delta);
            let idx = (lv - 1) as usize;
            let reduce = cfg.tricks.cool_off_intox_reduce[idx];
            let limit_pen = cfg.tricks.cool_off_limit_reduce[idx];
            state.player_intox -= reduce;
            if cfg.match_rules.clamp_intox_zero && state.player_intox < 0 {
                state.player_intox = 0;
            }
            if !(cfg.showdown.enabled && cfg.showdown.reset_player_limit_each_round) {
                let prev_perm = state.permanent_player_limit;
                state.permanent_player_limit = (state.permanent_player_limit - limit_pen).max(0);
                let perm_lost = prev_perm.saturating_sub(state.permanent_player_limit);
                if cfg.rewards.permanent_limit_loss_penalty != 0.0 && perm_lost > 0 {
                    *extra_reward += (perm_lost as f32) * cfg.rewards.permanent_limit_loss_penalty;
                }
            }
            state.player_limit = (state.player_limit - limit_pen).max(0);
            let can_continue_limit = can_continue_showdown_limit(state, cfg);
            if state.player_limit <= 0 || state.player_intox >= state.player_limit {
                if cfg.showdown.enabled && state.lives > 0 && can_continue_limit {
                    state.lives -= 1;
                    *extra_reward += cfg.showdown.life_lost_penalty;
                    start_showdown_round(state, cfg, state.round);
                } else {
                    state.outcome = Outcome::Loss;
                    state.phase = Phase::Terminal;
                }
            }
        }
        Action::PlayBellOfConfusion => {
            let lv = consume_trick(state, cfg, TrickKind::BellOfConfusion, coin_delta);
            state.bell_played_lv = lv;
            if cfg.match_rules.bell_resolve_before_pick {
                let prob = cfg.tricks.bell_success_prob[(lv - 1) as usize];
                state.bell_predetermined_success = Some(state.rng.gen_bool(prob));
            }
            state.phase = Phase::PickOneGlass;
        }
        Action::PlayBreakthrough => {
            let lv = consume_trick(state, cfg, TrickKind::Breakthrough, coin_delta);
            state.breakthrough_played_lv = lv;
            state.phase = Phase::SmashGlass;
        }
        Action::PlayDoping => {
            let lv = consume_trick(state, cfg, TrickKind::Doping, coin_delta);
            let idx = (lv - 1) as usize;
            state.doping_pending_by_lv[idx] = state.doping_pending_by_lv[idx].saturating_add(1);
        }
        Action::PlayPukeyKiss => {
            let lv = consume_trick(state, cfg, TrickKind::PukeyKiss, coin_delta);
            state.pukey_kiss_active_lv = lv;
            if cfg.match_rules.pukey_kiss_ends_trick_phase {
                state.phase = Phase::PickOneGlass;
            }
        }
        Action::PlayResettingShot => {
            let lv = consume_trick(state, cfg, TrickKind::ResettingShot, coin_delta);
            let count = state.total_active_hand();
            state.active_hand = [0; NUM_TRICKS];
            let unlocked = unlocked_tricks(cfg);
            if !unlocked.is_empty() {
                for _ in 0..count {
                    let pick = unlocked[state.rng.gen_range_usize(unlocked.len())];
                    state.active_hand[pick.index()] =
                        state.active_hand[pick.index()].saturating_add(1);
                }
            }
            let bonus_prob = cfg.tricks.resetting_check_prob[(lv - 1) as usize];
            if cfg.tricks.unlocked_max_levels[TrickKind::Check.index()] > 0
                && state.rng.gen_bool(bonus_prob)
            {
                state.active_hand[TrickKind::Check.index()] =
                    state.active_hand[TrickKind::Check.index()].saturating_add(1);
            }
        }
        Action::PickGlass(g) => {
            let idx = g as usize;
            let rem = remaining_two(idx);
            resolve_drinking(state, cfg, &[idx], &rem, None, coin_delta, extra_reward);
        }
        Action::PickTwoGlasses(pair_idx) => {
            let (a, b, rem) = Action::two_glass_pair(pair_idx);
            resolve_drinking(state, cfg, &[a, b], &[rem], None, coin_delta, extra_reward);
        }
        Action::SmashGlass(g) => {
            let idx = g as usize;
            let rem = remaining_two(idx);
            resolve_drinking(state, cfg, &[], &rem, Some(g), coin_delta, extra_reward);
        }
        Action::DiscardTrick(t) => {
            debug_assert!(state.active_hand[t.index()] > 0);
            state.active_hand[t.index()] -= 1;
            add_coins(
                state,
                cfg.economy.discard_coin_reward * state.coin_mult(),
                cfg.match_rules.max_coins,
                coin_delta,
            );
            finish_discard_step(state, cfg);
        }
        Action::DiscardDevilLiver => {
            discard_weakest_liver(state, cfg);
            add_coins(
                state,
                cfg.economy.discard_coin_reward * state.coin_mult(),
                cfg.match_rules.max_coins,
                coin_delta,
            );
            finish_discard_step(state, cfg);
        }
        Action::DiscardBadBuzz => {
            // Prefer discarding longest-duration (most harmful) Bad Buzz: permanent -> 2 turns -> 1 turn.
            if state.bad_buzz_by_turn[0] > 0 {
                state.bad_buzz_by_turn[0] -= 1;
            } else if state.bad_buzz_by_turn[2] > 0 {
                state.bad_buzz_by_turn[2] -= 1;
            } else if state.bad_buzz_by_turn[1] > 0 {
                state.bad_buzz_by_turn[1] -= 1;
            }
            add_coins(
                state,
                cfg.economy.discard_coin_reward * state.coin_mult(),
                cfg.match_rules.max_coins,
                coin_delta,
            );
            finish_discard_step(state, cfg);
        }
        Action::NextRound => {
            let next_r = state.round.saturating_add(1).min(cfg.showdown.total_rounds);
            let advanced = next_r.saturating_sub(state.round);
            *extra_reward += (advanced as f32) * cfg.showdown.round_progress_reward;
            start_showdown_round(state, cfg, next_r);
        }
        Action::Skip5Rounds => {
            spend_coins(state, cfg.showdown.skip_5_cost, coin_delta);
            let next_r = state.round.saturating_add(5).min(cfg.showdown.total_rounds);
            let advanced = next_r.saturating_sub(state.round);
            *extra_reward += (advanced as f32) * cfg.showdown.round_progress_reward;
            start_showdown_round(state, cfg, next_r);
        }
        Action::Skip10Rounds => {
            spend_coins(state, cfg.showdown.skip_10_cost, coin_delta);
            let next_r = state.round.saturating_add(10).min(cfg.showdown.total_rounds);
            let advanced = next_r.saturating_sub(state.round);
            *extra_reward += (advanced as f32) * cfg.showdown.round_progress_reward;
            start_showdown_round(state, cfg, next_r);
        }
    }
}

fn consume_trick(
    state: &mut GameState,
    cfg: &GameConfig,
    trick: TrickKind,
    coin_delta: &mut i32,
) -> u8 {
    let lv = effective_trick_level(state, cfg, trick);
    debug_assert!(lv > 0);
    debug_assert!(state.active_hand[trick.index()] > 0);
    state.active_hand[trick.index()] -= 1;
    state.tricks_used_this_turn = state.tricks_used_this_turn.saturating_add(1);
    if state.active_femme_tricks.contains(FemmeTrick::TrickTax) {
        let tax = cfg.economy.trick_tax_cost * state.coin_mult();
        spend_coins(state, tax, coin_delta);
    }
    lv
}

fn apply_heaven_hell(
    state: &mut GameState,
    cfg: &GameConfig,
    glass_idx: usize,
    lv: u8,
    desired: BottleKind,
) {
    let skill = cfg.tricks.heaven_hell_skill_prob[(lv - 1) as usize];
    let result_bottle = if state.rng.gen_bool(skill) {
        desired
    } else if desired == BottleKind::Water {
        BottleKind::HellSpirytus
    } else {
        BottleKind::Water
    };
    let slot = &mut state.glasses[glass_idx];
    if cfg.match_rules.heaven_hell_reveals_original {
        slot.original_revealed = true;
    }
    if cfg.match_rules.heaven_hell_resets_blessing {
        slot.blessing_mult = 1;
    }
    if cfg.match_rules.rule_mult_only_initial_glasses {
        slot.rule_mult_applies = false;
    }
    slot.current_bottle = result_bottle;
    slot.current_revealed = true;
    slot.publicly_revealed = true;
}

fn resolve_drinking(
    state: &mut GameState,
    cfg: &GameConfig,
    player_picks: &[usize],
    femme_candidates: &[usize],
    smashed_glass: Option<u8>,
    coin_delta: &mut i32,
    extra_reward: &mut f32,
) {
    // 1. Player drinking calculation (H4 per-glass resolution)
    let two_hand_halved = if state.two_hand_played_lv > 0 {
        let prob = cfg.tricks.two_hand_halve_prob[(state.two_hand_played_lv - 1) as usize];
        state.rng.gen_bool(prob)
    } else {
        false
    };

    let liver_total = state.liver_current_reduce(cfg);
    let bad_buzz_total = state.bad_buzz_current_add(cfg);

    let mut player_delta = 0i32;
    let mut kiss_transfer = 0i32;
    let mut player_cmp_abv = 0i32;

    let mut player_glass_indices = [0u8; 2];
    let mut player_bottles = [BottleKind::Hellquila; 2];

    for (k, &g_idx) in player_picks.iter().enumerate() {
        let slot = state.glasses[g_idx];
        player_glass_indices[k] = g_idx as u8;
        player_bottles[k] = slot.current_bottle;

        let raw = effective_abv_for_slot(
            slot.current_bottle,
            slot.blessing_mult,
            slot.rule_mult_applies,
            state,
            cfg,
        );
        player_cmp_abv += raw;

        let mut d = if two_hand_halved && raw > 0 {
            if cfg.match_rules.two_hand_halve_round_up {
                (raw + 1) / 2
            } else {
                raw / 2
            }
        } else {
            raw
        };

        if d > 0 {
            d = if cfg.match_rules.clamp_liver_drink_zero {
                (d - liver_total).max(0)
            } else {
                d - liver_total
            };
        }
        if d >= 0 || cfg.match_rules.bad_buzz_affects_water {
            d += bad_buzz_total;
        }

        if state.pukey_kiss_active_lv > 0 && d > 0 {
            kiss_transfer += d;
        } else {
            player_delta += d;
        }
    }

    state.player_intox += player_delta;
    if cfg.match_rules.clamp_intox_zero && state.player_intox < 0 {
        state.player_intox = 0;
    }

    // 2. Femme glass selection & drinking
    let mut bell_succeeded = None;
    let mut femme_picks_buf = [0usize; 2];
    let femme_picks_len: usize = if state.bell_played_lv > 0 && femme_candidates.len() == 2 {
        let success = match state.bell_predetermined_success {
            Some(v) => v,
            None => {
                let prob = cfg.tricks.bell_success_prob[(state.bell_played_lv - 1) as usize];
                state.rng.gen_bool(prob)
            }
        };
        bell_succeeded = Some(success);
        if success {
            femme_picks_buf[0] = femme_candidates[0];
            femme_picks_buf[1] = femme_candidates[1];
            2
        } else {
            femme_picks_buf[0] = choose_femme_glass(state, cfg, femme_candidates);
            1
        }
    } else if femme_candidates.len() == 1 {
        femme_picks_buf[0] = femme_candidates[0];
        1
    } else {
        femme_picks_buf[0] = choose_femme_glass(state, cfg, femme_candidates);
        1
    };

    let decree = state.active_femme_tricks.contains(FemmeTrick::Decree);
    let mut femme_delta = 0i32;
    let mut femme_cmp_abv = 0i32;
    let mut femme_glass_indices = [0u8; 2];
    let mut femme_bottles = [BottleKind::Hellquila; 2];

    for k in 0..femme_picks_len {
        let g_idx = femme_picks_buf[k];
        let slot = state.glasses[g_idx];
        femme_glass_indices[k] = g_idx as u8;
        femme_bottles[k] = slot.current_bottle;

        let raw = effective_abv_for_slot(
            slot.current_bottle,
            slot.blessing_mult,
            slot.rule_mult_applies,
            state,
            cfg,
        );
        femme_cmp_abv += raw;
        femme_delta += if decree { -raw } else { raw };
    }

    if kiss_transfer > 0 {
        femme_delta += if decree && cfg.match_rules.decree_affects_pukey_kiss {
            -kiss_transfer
        } else {
            kiss_transfer
        };
    }

    state.femme_intox += femme_delta;
    if cfg.match_rules.clamp_intox_zero && state.femme_intox < 0 {
        state.femme_intox = 0;
    }

    let counter_step = if state.active_femme_tricks.contains(FemmeTrick::Double) {
        2u8
    } else {
        1u8
    };
    state.femme_drink_counter = state
        .femme_drink_counter
        .saturating_add((femme_picks_len as u8).saturating_mul(counter_step));

    // 3. Femme lethal / Last Call & Femme's Blessing ordering (H3)
    let mut last_call_saved_femme = false;
    let femme_overkill = state.femme_intox >= state.femme_limit + cfg.match_rules.overkill_margin;
    let femme_dead = if state.active_femme_tricks.contains(FemmeTrick::LastCall) {
        if femme_overkill {
            true
        } else {
            if state.femme_intox >= state.femme_limit {
                state.femme_intox = (state.femme_limit - cfg.match_rules.last_call_reset_margin).max(0);
                last_call_saved_femme = true;
            }
            false
        }
    } else {
        state.femme_intox >= state.femme_limit
    };

    let mut femme_blessing_penalized = false;
    if state.active_femme_tricks.contains(FemmeTrick::FemmeBlessing)
        && !(femme_dead && cfg.match_rules.femme_lethal_before_blessing_penalty)
    {
        let satisfied = if player_picks.is_empty() {
            cfg.match_rules.femme_blessing_breakthrough_exempt
        } else {
            player_cmp_abv > femme_cmp_abv
        };
        if !satisfied {
            let pen = cfg.match_rules.femme_blessing_limit_penalty;
            state.player_limit = (state.player_limit - pen).max(0);
            if !cfg.showdown.reset_femme_blessing_limit_each_round
                && !(cfg.showdown.enabled && cfg.showdown.reset_player_limit_each_round)
            {
                state.permanent_player_limit = (state.permanent_player_limit - pen).max(0);
            }
            femme_blessing_penalized = true;
        }
    }

    let player_dead = state.player_intox >= state.player_limit || state.player_limit <= 0;

    state.last_turn_summary = TurnSummary {
        valid: true,
        turn: state.turn,
        player_glasses_count: player_picks.len() as u8,
        player_glass_indices,
        player_bottles,
        player_delta,
        kiss_transfer,
        two_hand_halved,
        smashed_glass,
        femme_glasses_count: femme_picks_len as u8,
        femme_glass_indices,
        femme_bottles,
        femme_delta,
        bell_succeeded,
        last_call_saved_femme,
        femme_blessing_penalized,
    };

    // 4. Outcome check (handles both single-match and 99 Showdowns multi-round progression)
    let can_continue_limit = can_continue_showdown_limit(state, cfg);
    match (player_dead, femme_dead) {
        (true, true) => {
            add_coins(
                state,
                cfg.economy.draw_coin_reward * state.coin_mult(),
                cfg.match_rules.max_coins,
                coin_delta,
            );
            if cfg.showdown.enabled && can_continue_limit {
                // In 99 Showdowns, a draw retries the same round without losing a candle.
                *extra_reward += cfg.rewards.draw;
                start_showdown_round(state, cfg, state.round);
                return;
            }
            state.outcome = Outcome::Draw;
            state.overkill = false;
            state.phase = Phase::Terminal;
            return;
        }
        (false, true) => {
            let mut gain = cfg.economy.win_coin_reward;
            if femme_overkill {
                gain += cfg.economy.overkill_coin_reward;
            }
            add_coins(state, gain * state.coin_mult(), cfg.match_rules.max_coins, coin_delta);
            if cfg.showdown.enabled && state.round < cfg.showdown.total_rounds {
                if femme_overkill {
                    *extra_reward += cfg.rewards.overkill_bonus;
                }
                clear_round_transient_state(state, cfg);
                state.phase = Phase::RoundTransition;
                return;
            }
            state.outcome = Outcome::Win;
            state.overkill = femme_overkill;
            state.phase = Phase::Terminal;
            return;
        }
        (true, false) => {
            if cfg.showdown.enabled && state.lives > 0 && can_continue_limit {
                state.lives -= 1;
                *extra_reward += cfg.showdown.life_lost_penalty;
                start_showdown_round(state, cfg, state.round);
                return;
            }
            state.outcome = Outcome::Loss;
            state.overkill = false;
            state.phase = Phase::Terminal;
            return;
        }
        (false, false) => {}
    }

    // 5. End-of-turn passive decay, card draws, and Pukey Kiss wipe
    decay_passives(state);

    if state.pukey_kiss_active_lv > 0 && !cfg.match_rules.pukey_kiss_wipe_after_draw {
        apply_pukey_kiss_wipe(state, cfg);
    }

    // Draw trick cards for each glass drunk by the player
    for &g_idx in player_picks {
        let bottle = state.glasses[g_idx].current_bottle;
        if let Some(trick) = draw_trick_for_bottle(state, cfg, bottle) {
            state.active_hand[trick.index()] = state.active_hand[trick.index()].saturating_add(1);
        }
    }

    // Doping: draw Devil's Liver cards equal to player_picks.len() per Doping played
    if !player_picks.is_empty() {
        let turn_slot = (cfg.tricks.doping_liver_turns - 1) as usize;
        for lv_idx in 0..4 {
            let count = state.doping_pending_by_lv[lv_idx];
            if count > 0 {
                let add = count.saturating_mul(player_picks.len() as u8);
                state.livers_by_turn_lv[turn_slot][lv_idx] =
                    state.livers_by_turn_lv[turn_slot][lv_idx].saturating_add(add);
            }
        }
    }

    // Breakthrough Lv2+: bonus Check draw
    if state.breakthrough_played_lv > 0 && cfg.tricks.unlocked_max_levels[TrickKind::Check.index()] > 0
    {
        let idx = (state.breakthrough_played_lv - 1) as usize;
        let prob = cfg.tricks.breakthrough_check_prob[idx];
        let cnt = cfg.tricks.breakthrough_check_count[idx];
        if cnt > 0 && state.rng.gen_bool(prob) {
            state.active_hand[TrickKind::Check.index()] =
                state.active_hand[TrickKind::Check.index()].saturating_add(cnt);
        }
    }

    if state.pukey_kiss_active_lv > 0 && cfg.match_rules.pukey_kiss_wipe_after_draw {
        apply_pukey_kiss_wipe(state, cfg);
    }

    if state.total_hand() > cfg.match_rules.max_hand_size as u16 {
        state.phase = Phase::DiscardExcess;
    } else {
        advance_to_next_turn(state, cfg);
    }
}

fn finish_discard_step(state: &mut GameState, cfg: &GameConfig) {
    if state.total_hand() <= cfg.match_rules.max_hand_size as u16 {
        advance_to_next_turn(state, cfg);
    }
}

fn advance_to_next_turn(state: &mut GameState, cfg: &GameConfig) {
    if state.active_femme_tricks.contains(FemmeTrick::Triple) {
        state.force_femme_trick = true;
    }
    state.turn = state.turn.saturating_add(1);
    begin_turn(state, cfg);
}

#[inline]
fn can_continue_showdown_limit(state: &GameState, cfg: &GameConfig) -> bool {
    if cfg.showdown.reset_player_limit_each_round {
        true
    } else {
        state.permanent_player_limit > 0
    }
}

fn clear_round_transient_state(state: &mut GameState, cfg: &GameConfig) {
    state.player_intox = 0;
    if cfg.showdown.reset_player_limit_each_round {
        state.player_limit = state.initial_player_limit;
        state.permanent_player_limit = state.initial_player_limit;
    } else if cfg.showdown.reset_femme_blessing_limit_each_round {
        state.player_limit = state.permanent_player_limit;
    }
    state.femme_intox = 0;
    state.femme_drink_counter = 0;
    state.force_femme_trick = false;
    state.active_femme_tricks.clear();
    state.proposed_femme_tricks.clear();
    state.restricted_trick = None;
    state.astaquila_abv = 0;
    state.offered_bottles = [BottleKind::Hellquila; NUM_GLASSES];
    state.glasses = [GlassSlot::default(); NUM_GLASSES];
    state.active_hand = [0; NUM_TRICKS];
    state.livers_by_turn_lv = [[0; 4]; 2];
    state.bad_buzz_by_turn = [0; 3];
    state.two_hand_played_lv = 0;
    state.bell_played_lv = 0;
    state.bell_predetermined_success = None;
    state.breakthrough_played_lv = 0;
    state.pukey_kiss_active_lv = 0;
    state.doping_pending_by_lv = [0; 4];
    state.bottle_paid_changes_this_turn = 0;
    state.rerolls_this_phase = 0;
    state.tricks_used_this_turn = 0;
}

fn start_showdown_round(state: &mut GameState, cfg: &GameConfig, next_round: u16) {
    clear_round_transient_state(state, cfg);
    state.round = next_round;
    state.femme_limit = cfg.showdown.femme_limit_for_round(next_round);
    state.free_bottle_changes_left = cfg.economy.free_bottle_changes_per_match;
    let unlocked = unlocked_tricks(cfg);
    if !unlocked.is_empty() {
        for _ in 0..cfg.match_rules.initial_hand_size {
            let pick = unlocked[state.rng.gen_range_usize(unlocked.len())];
            state.active_hand[pick.index()] = state.active_hand[pick.index()].saturating_add(1);
        }
    }
    state.turn = state.turn.saturating_add(1);
    begin_turn(state, cfg);
}

fn begin_turn(state: &mut GameState, cfg: &GameConfig) {
    state.active_femme_tricks.clear();
    state.proposed_femme_tricks.clear();
    state.restricted_trick = None;
    state.astaquila_abv = 0;
    // C1: Clear previous turn's bottles & glasses so no stale `original_revealed` leaks across turns.
    state.offered_bottles = [BottleKind::Hellquila; NUM_GLASSES];
    state.glasses = [GlassSlot::default(); NUM_GLASSES];
    if cfg.economy.free_bottle_changes_reset_each_turn {
        state.free_bottle_changes_left = cfg.economy.free_bottle_changes_per_match;
    }
    state.bottle_paid_changes_this_turn = 0;
    state.rerolls_this_phase = 0;
    state.tricks_used_this_turn = 0;
    state.two_hand_played_lv = 0;
    state.bell_played_lv = 0;
    state.bell_predetermined_success = None;
    state.breakthrough_played_lv = 0;
    state.pukey_kiss_active_lv = 0;
    state.doping_pending_by_lv = [0; 4];

    let should_trigger_femme = cfg.femme.tricks_enabled
        && (state.force_femme_trick || state.femme_drink_counter >= cfg.femme.drinks_per_trick);

    if should_trigger_femme {
        if state.femme_drink_counter >= cfg.femme.drinks_per_trick {
            state.femme_drink_counter -= cfg.femme.drinks_per_trick;
        }
        state.force_femme_trick = false;
        sample_proposed_femme_tricks(state, cfg, None);
        state.phase = Phase::FemmeTrickDecision;
    } else {
        enter_bottle_decision(state, cfg);
    }
}

fn enter_bottle_decision(state: &mut GameState, cfg: &GameConfig) {
    state.rerolls_this_phase = 0;
    state.offered_bottles = sample_bottles(state, cfg);
    state.phase = Phase::BottleDecision;
}

fn enter_trick_phase(state: &mut GameState) {
    state.rerolls_this_phase = 0;
    let mut shuffled = state.offered_bottles;
    state.rng.shuffle(&mut shuffled);
    for (slot, &bottle) in state.glasses.iter_mut().zip(shuffled.iter()) {
        *slot = GlassSlot {
            original_bottle: bottle,
            original_revealed: false,
            current_bottle: bottle,
            current_revealed: false,
            publicly_revealed: false,
            blessing_mult: 1,
            rule_mult_applies: true,
        };
    }
    state.phase = Phase::TrickPhase;
}

fn sample_proposed_femme_tricks(
    state: &mut GameState,
    cfg: &GameConfig,
    exclude_set: Option<FemmeTrickSet>,
) {
    let target_k = cfg.femme.max_active_tricks as usize;
    let mut proposed = FemmeTrickSet::EMPTY;
    for _attempt in 0..32 {
        proposed.clear();
        let mut pool = FemmeTrick::ALL;
        // L2.3: Partial Fisher-Yates (1..2 swaps) + unbiased rejection of {Double, Triple}.
        for i in 0..target_k {
            let j = i + state.rng.gen_range_usize(pool.len() - i);
            pool.swap(i, j);
            proposed.insert(pool[i]);
        }
        if proposed.contains(FemmeTrick::Double) && proposed.contains(FemmeTrick::Triple) {
            continue;
        }
        if exclude_set != Some(proposed) {
            break;
        }
    }
    state.proposed_femme_tricks = proposed;

    // M2: Roll restricted trick at proposal time so Block 5 informs FemmeTrickDecision.
    if proposed.contains(FemmeTrick::Restriction) {
        let unlocked = unlocked_tricks(cfg);
        if !unlocked.is_empty() {
            state.restricted_trick = Some(unlocked[state.rng.gen_range_usize(unlocked.len())]);
        } else {
            state.restricted_trick = None;
        }
    } else {
        state.restricted_trick = None;
    }
}

fn apply_femme_trick_on_accept(state: &mut GameState, cfg: &GameConfig) {
    // 1. Astaquila: halve femme_intox & snapshot post-halving value (C5).
    if state.active_femme_tricks.contains(FemmeTrick::Astaquila) {
        state.femme_intox /= 2;
        state.astaquila_abv = state.femme_intox;
    }

    // 2. Hangover: replace 1 random active trick in hand with Bad Buzz (no-op if empty).
    if state.active_femme_tricks.contains(FemmeTrick::Hangover) {
        let total_active = state.total_active_hand() as usize;
        if total_active > 0 {
            let mut pick = state.rng.gen_range_usize(total_active);
            for t in 0..NUM_TRICKS {
                let c = state.active_hand[t] as usize;
                if pick < c {
                    state.active_hand[t] -= 1;
                    let slot = cfg.tricks.bad_buzz_turns as usize;
                    state.bad_buzz_by_turn[slot] = state.bad_buzz_by_turn[slot].saturating_add(1);
                    break;
                }
                pick -= c;
            }
        }
    }

    // 3. Chaos Trick: reroll all active tricks (passives preserved).
    if state.active_femme_tricks.contains(FemmeTrick::ChaosTrick) {
        let total_active = state.total_active_hand();
        let unlocked = unlocked_tricks(cfg);
        if total_active > 0 && !unlocked.is_empty() {
            state.active_hand = [0; NUM_TRICKS];
            for _ in 0..total_active {
                let pick = unlocked[state.rng.gen_range_usize(unlocked.len())];
                state.active_hand[pick.index()] = state.active_hand[pick.index()].saturating_add(1);
            }
        }
    }
}

fn sample_bottles(state: &mut GameState, cfg: &GameConfig) -> [BottleKind; NUM_GLASSES] {
    let ft = state.active_femme_tricks;
    let mut weights = [0.0f32; NUM_BOTTLES];
    weights[..NUM_BASE_BOTTLES].copy_from_slice(&cfg.drinks.drink_weights);

    let mut guaranteed = [BottleKind::Hellquila; NUM_GLASSES];
    let mut g_len = 0usize;

    // Composition order (H2): Armageddon > SuddenDeath > Chaser / Spirytus / Astaquila
    if ft.contains(FemmeTrick::Armageddon) {
        weights = [0.0; NUM_BOTTLES];
        weights[BottleKind::Water.index()] = 1.0;
        weights[BottleKind::HellSpirytus.index()] = 1.0;
    }

    if ft.contains(FemmeTrick::SuddenDeath) {
        for (idx, w) in weights.iter_mut().enumerate().take(NUM_BASE_BOTTLES) {
            let b = BottleKind::ALL[idx];
            if cfg.drinks.base_abv(b) < 5 {
                *w = 0.0;
            }
        }
        if !weights.iter().any(|&w| w > 0.0) {
            weights[BottleKind::Hellquila.index()] = 1.0;
        }
    }

    if ft.contains(FemmeTrick::WaterChaser)
        && !ft.contains(FemmeTrick::SuddenDeath)
        && !ft.contains(FemmeTrick::Armageddon)
    {
        if cfg.femme.chaser_guaranteed_one && g_len < NUM_GLASSES {
            guaranteed[g_len] = BottleKind::Water;
            g_len += 1;
        } else if weights[BottleKind::Water.index()] <= 0.0 {
            weights[BottleKind::Water.index()] = 1.0;
        }
    }

    if ft.contains(FemmeTrick::HellSpirytus) && !ft.contains(FemmeTrick::Armageddon) {
        if cfg.femme.spirytus_guaranteed_one && g_len < NUM_GLASSES {
            guaranteed[g_len] = BottleKind::HellSpirytus;
            g_len += 1;
        } else if weights[BottleKind::HellSpirytus.index()] <= 0.0 {
            weights[BottleKind::HellSpirytus.index()] = 1.0;
        }
    }

    if ft.contains(FemmeTrick::Astaquila) {
        if cfg.femme.astaquila_guaranteed_one && g_len < NUM_GLASSES {
            guaranteed[g_len] = BottleKind::Astaquila;
            g_len += 1;
        } else {
            weights[BottleKind::Astaquila.index()] = 1.0;
        }
    }

    let mut out = [BottleKind::Hellquila; NUM_GLASSES];
    out[..g_len].copy_from_slice(&guaranteed[..g_len]);

    let mut avail_weights = weights;
    // H2: Exclude already-guaranteed bottles from random draws when duplicates are disabled.
    if !cfg.drinks.allow_duplicate_bottles {
        for &b in &guaranteed[..g_len] {
            avail_weights[b.index()] = 0.0;
        }
    }

    for slot in &mut out[g_len..NUM_GLASSES] {
        let picked_idx = match state.rng.weighted_pick(&avail_weights) {
            Some(idx) => idx,
            None => {
                // Fallback if non-duplicate pool exhausted
                state
                    .rng
                    .weighted_pick(&weights)
                    .unwrap_or(BottleKind::Hellquila.index())
            }
        };
        *slot = BottleKind::ALL[picked_idx];
        if !cfg.drinks.allow_duplicate_bottles {
            avail_weights[picked_idx] = 0.0;
        }
    }

    // Sort offered bottles canonically by ID so pre-shuffle display leaks zero ordering info.
    out.sort_unstable_by_key(|b| b.index());
    out
}

fn choose_femme_glass(state: &mut GameState, cfg: &GameConfig, candidates: &[usize]) -> usize {
    debug_assert!(!candidates.is_empty());
    if candidates.len() == 1 {
        return candidates[0];
    }
    match cfg.femme.ai_mode {
        FemmeAiMode::UniformRandom => candidates[state.rng.gen_range_usize(candidates.len())],
        FemmeAiMode::PublicHeuristic => {
            // M3: Strictly uses table-public info only (`blessing_mult`, `publicly_revealed`,
            // and `offered_bottles` prior) — never peeks at player's private `Check`!
            let decree = state.active_femme_tricks.contains(FemmeTrick::Decree);
            let mut public_pool = [0u8; NUM_BOTTLES];
            let mut pool_n = 0i32;
            for &b in &state.offered_bottles {
                public_pool[b.index()] += 1;
                pool_n += 1;
            }
            if cfg.match_rules.heaven_hell_reveals_original {
                for slot in &state.glasses {
                    if slot.publicly_revealed && slot.original_revealed {
                        let idx = slot.original_bottle.index();
                        if public_pool[idx] > 0 {
                            public_pool[idx] -= 1;
                            pool_n -= 1;
                        }
                    }
                }
            }
            let scale = pool_n.max(1);
            let mut best_val = i32::MAX;
            let mut best_buf = [0usize; NUM_GLASSES];
            let mut best_n = 0usize;
            for &g in candidates {
                let slot = state.glasses[g];
                let expected_dmg_scaled = if slot.publicly_revealed {
                    let raw = effective_abv_for_slot(
                        slot.current_bottle,
                        slot.blessing_mult,
                        slot.rule_mult_applies,
                        state,
                        cfg,
                    );
                    (if decree { -raw } else { raw }).saturating_mul(scale)
                } else {
                    let mut sum = 0i32;
                    for (b_idx, &cnt) in public_pool.iter().enumerate() {
                        if cnt > 0 {
                            let raw = effective_abv_for_slot(
                                BottleKind::ALL[b_idx],
                                slot.blessing_mult,
                                slot.rule_mult_applies,
                                state,
                                cfg,
                            );
                            let dmg = if decree { -raw } else { raw };
                            sum = sum.saturating_add(dmg.saturating_mul(cnt as i32));
                        }
                    }
                    sum
                };
                if expected_dmg_scaled < best_val {
                    best_val = expected_dmg_scaled;
                    best_buf[0] = g;
                    best_n = 1;
                } else if expected_dmg_scaled == best_val {
                    best_buf[best_n] = g;
                    best_n += 1;
                }
            }
            best_buf[state.rng.gen_range_usize(best_n)]
        }
        FemmeAiMode::Omniscient => {
            // Omniscient oracle AI: knows hidden glass identities and minimizes damage to self.
            let decree = state.active_femme_tricks.contains(FemmeTrick::Decree);
            let mut best_val = i32::MAX;
            let mut best_buf = [0usize; NUM_GLASSES];
            let mut best_n = 0usize;
            for &g in candidates {
                let slot = state.glasses[g];
                let raw = effective_abv_for_slot(
                    slot.current_bottle,
                    slot.blessing_mult,
                    slot.rule_mult_applies,
                    state,
                    cfg,
                );
                let dmg = if decree { -raw } else { raw };
                if dmg < best_val {
                    best_val = dmg;
                    best_buf[0] = g;
                    best_n = 1;
                } else if dmg == best_val {
                    best_buf[best_n] = g;
                    best_n += 1;
                }
            }
            best_buf[state.rng.gen_range_usize(best_n)]
        }
    }
}

fn draw_basic_trick(state: &mut GameState, cfg: &GameConfig) -> Option<TrickKind> {
    let mut choices = [TrickKind::Check; 3];
    let mut n = 0usize;
    for t in [TrickKind::Check, TrickKind::TwoHand, TrickKind::CoolOff] {
        if cfg.tricks.unlocked_max_levels[t.index()] > 0 {
            choices[n] = t;
            n += 1;
        }
    }
    if n == 0 {
        None
    } else {
        Some(choices[state.rng.gen_range_usize(n)])
    }
}

fn draw_trick_for_bottle(
    state: &mut GameState,
    cfg: &GameConfig,
    bottle: BottleKind,
) -> Option<TrickKind> {
    let candidate = match bottle {
        BottleKind::Hellquila | BottleKind::Hellmoth => return draw_basic_trick(state, cfg),
        BottleKind::Belphemide => Some(TrickKind::BellOfConfusion),
        BottleKind::SataVodka => Some(TrickKind::Breakthrough),
        BottleKind::Mamontlow => Some(TrickKind::Blessing),
        BottleKind::Belzebabon => Some(TrickKind::Doping),
        BottleKind::Luciferbuxan => Some(TrickKind::HeavenHell),
        BottleKind::Leviavitt => Some(TrickKind::ResettingShot),
        BottleKind::Asmolet => Some(TrickKind::PukeyKiss),
        BottleKind::Water | BottleKind::Astaquila => None,
        BottleKind::HellSpirytus => {
            if cfg.drinks.hell_spirytus_draws_card {
                return draw_basic_trick(state, cfg);
            } else {
                None
            }
        }
    };
    candidate.filter(|&t| cfg.tricks.unlocked_max_levels[t.index()] > 0)
}

fn decay_passives(state: &mut GameState) {
    // Devil's Liver: 1-turn bucket expires, 2-turn bucket shifts to 1-turn.
    state.livers_by_turn_lv[0] = state.livers_by_turn_lv[1];
    state.livers_by_turn_lv[1] = [0; 4];

    // Bad Buzz: index 0 (permanent) stays; index 1 expires; index 2 shifts to index 1.
    state.bad_buzz_by_turn[1] = state.bad_buzz_by_turn[2];
    state.bad_buzz_by_turn[2] = 0;
}

fn apply_pukey_kiss_wipe(state: &mut GameState, cfg: &GameConfig) {
    let lv_idx = (state.pukey_kiss_active_lv - 1) as usize;
    state.active_hand = [0; NUM_TRICKS];
    if cfg.match_rules.pukey_kiss_clears_passives {
        state.livers_by_turn_lv = [[0; 4]; 2];
        state.bad_buzz_by_turn = [0; 3];
    }
    let kept = cfg.tricks.pukey_kiss_kept_checks[lv_idx];
    if kept > 0 && cfg.tricks.unlocked_max_levels[TrickKind::Check.index()] > 0 {
        state.active_hand[TrickKind::Check.index()] = kept;
    }
}

/// Canonical tie-break order (L3): `(reduce * turns_left, turns_left, reduce)` ascending.
fn discard_weakest_liver(state: &mut GameState, cfg: &GameConfig) {
    let mut best_key = (i32::MAX, usize::MAX, i32::MAX);
    let mut best_pos: Option<(usize, usize)> = None;
    for turn_idx in 0..2 {
        let turns_left = (turn_idx + 1) as i32;
        for lv_idx in 0..4 {
            if state.livers_by_turn_lv[turn_idx][lv_idx] > 0 {
                let reduce = cfg.tricks.doping_liver_reduce[lv_idx];
                let key = (reduce * turns_left, turn_idx + 1, reduce);
                if key < best_key {
                    best_key = key;
                    best_pos = Some((turn_idx, lv_idx));
                }
            }
        }
    }
    if let Some((t_idx, l_idx)) = best_pos {
        state.livers_by_turn_lv[t_idx][l_idx] -= 1;
    }
}

#[inline]
fn remaining_two(chosen: usize) -> [usize; 2] {
    match chosen {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    }
}

#[inline]
fn add_coins(state: &mut GameState, amount: i32, max_coins: i32, coin_delta: &mut i32) {
    let old = state.coins;
    state.coins = (state.coins + amount).clamp(0, max_coins);
    *coin_delta += state.coins - old;
}

#[inline]
fn spend_coins(state: &mut GameState, amount: i32, coin_delta: &mut i32) {
    let old = state.coins;
    state.coins = (state.coins - amount).max(0);
    *coin_delta += state.coins - old;
}

fn unlocked_tricks(cfg: &GameConfig) -> SmallTrickList {
    let mut list = SmallTrickList {
        items: [TrickKind::Check; NUM_TRICKS],
        len: 0,
    };
    for t in TrickKind::ALL {
        if cfg.tricks.unlocked_max_levels[t.index()] > 0 {
            list.items[list.len] = t;
            list.len += 1;
        }
    }
    list
}

/// Stack-allocated slice-like list of up to `NUM_TRICKS` tricks (zero heap allocation).
struct SmallTrickList {
    items: [TrickKind; NUM_TRICKS],
    len: usize,
}

impl SmallTrickList {
    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    fn len(&self) -> usize {
        self.len
    }
}

impl std::ops::Index<usize> for SmallTrickList {
    type Output = TrickKind;
    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.items[idx]
    }
}
