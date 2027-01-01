//! Fixed-size (`OBS_DIM = 135`) Markov observation encoder with exact Bayesian posteriors.

use shottrick_core::{
    BottleKind, FemmeTrick, GameConfig, GameState, NUM_BOTTLES, NUM_GLASSES, Phase, TrickKind,
    base_abv_for, effective_abv_for_slot, effective_trick_level, unrevealed_pool,
};

pub const OBS_DIM: usize = 135;

/// Encode `state` into a fixed-length `f32` vector of length `OBS_DIM` (`135`).
/// Guaranteed zero heap allocation and strictly finite (`!is_nan() && !is_infinite()`) outputs.
pub fn encode_observation(state: &GameState, cfg: &GameConfig, out: &mut [f32; OBS_DIM]) {
    out.fill(0.0);

    let obs_phase = state.observable_phase();

    // Block 1 (0..7): Core Battle Phase One-Hot (`RoundTransition` encoded in Block 10 slot 132; `Terminal` => all 0)
    if (obs_phase.index()) < 7 {
        out[obs_phase.index()] = 1.0;
    }

    // Block 2 (7..21): Player & Femme basic state (saturating arithmetic guards against huge custom configs)
    let p_lim_safe = state.player_limit.max(1) as f32;
    let f_lim_safe = state.femme_limit.max(1) as f32;
    out[7] = (state.player_intox as f32) / p_lim_safe;
    out[8] = (state.player_intox as f32) / 100.0;
    out[9] = (state.player_limit as f32) / 100.0;
    out[10] = (state.player_limit.saturating_sub(state.player_intox) as f32) / 50.0;
    out[11] = (state.femme_intox as f32) / f_lim_safe;
    out[12] = (state.femme_intox as f32) / 100.0;
    out[13] = (state.femme_limit as f32) / 100.0;
    out[14] = (state.femme_limit.saturating_sub(state.femme_intox) as f32) / 50.0;
    let overkill_thresh = state
        .femme_limit
        .saturating_add(cfg.match_rules.overkill_margin);
    out[15] = (overkill_thresh.saturating_sub(state.femme_intox) as f32) / 50.0;
    out[16] = (state.coins as f32) / (cfg.match_rules.max_coins.max(1) as f32);
    out[17] = (state.turn as f32) / (cfg.match_rules.max_turns.max(1) as f32);
    // H2: Emit 0.0 when Femme Tricks are disabled so dead counter does not drift unboundedly.
    out[18] = if cfg.femme.tricks_enabled {
        (state.femme_drink_counter as f32) / (cfg.femme.drinks_per_trick.max(1) as f32)
    } else {
        0.0
    };
    out[19] = if state.free_bottle_changes_left > 0 {
        1.0
    } else {
        0.0
    };
    let max_chg = cfg.economy.max_changes_per_phase;
    out[20] = if max_chg > 0 {
        (max_chg.saturating_sub(state.rerolls_this_phase) as f32) / (max_chg as f32)
    } else {
        0.0
    };

    // Block 3 (21..29): Intra-turn buffs & flags (preserves activation-time Lv after CoolOff)
    out[21] = (state.bell_played_lv as f32) / 4.0;
    out[22] = (state.pukey_kiss_active_lv as f32) / 4.0;
    out[23] = (state.doping_pending_count() as f32) / 3.0;
    out[24] = (state.doping_pending_total_reduce(cfg) as f32) / 12.0;
    out[25] = (state.coin_mult() as f32) / 3.0;
    out[26] = (state.abv_mult() as f32) / 3.0;
    out[27] = (state.brain_fog_offset(cfg) as f32) / 20.0;
    let max_tricks = cfg.match_rules.max_tricks_per_turn;
    out[28] = if max_tricks > 0 {
        (state.tricks_used_this_turn as f32) / (max_tricks as f32)
    } else {
        0.0
    };

    // Block 4 (29..44): Femme Tricks (0.0 = inactive, 0.5 = proposed, 1.0 = active)
    for ft in FemmeTrick::ALL {
        let val = if state.active_femme_tricks.contains(ft) {
            1.0
        } else if state.proposed_femme_tricks.contains(ft) {
            0.5
        } else {
            0.0
        };
        out[29 + ft.index()] = val;
    }

    // Block 5 (44..54): Restricted trick One-Hot
    if (state.active_femme_tricks.contains(FemmeTrick::Restriction)
        || state.proposed_femme_tricks.contains(FemmeTrick::Restriction))
        && let Some(t) = state.restricted_trick
    {
        out[44 + t.index()] = 1.0;
    }

    // Block 6 (54..84): Active hand (10 x 3)
    let max_h = cfg.match_rules.max_hand_size.max(1) as f32;
    for t in TrickKind::ALL {
        let base = 54 + t.index() * 3;
        out[base] = (state.active_hand[t.index()] as f32) / max_h;
        out[base + 1] = (effective_trick_level(state, cfg, t) as f32) / 4.0;
        out[base + 2] = (cfg.tricks.unlocked_max_levels[t.index()] as f32) / 4.0;
    }

    // Block 7 (84..91): Passive hand (Devil's Liver & Bad Buzz current + next-turn persistence)
    out[84] = (state.total_livers() as f32) / max_h;
    out[85] = (state.liver_current_reduce(cfg) as f32) / 20.0;
    out[86] = (state.liver_next_turn_reduce(cfg) as f32) / 20.0;
    out[87] = (state.total_bad_buzz() as f32) / max_h;
    out[88] = (state.bad_buzz_current_add(cfg) as f32) / 20.0;
    out[89] = (state.bad_buzz_next_turn_add(cfg) as f32) / 20.0;
    out[90] = ((cfg.match_rules.max_hand_size as f32) - (state.total_hand() as f32)) / max_h;

    let include_bayes = cfg.observation.include_bayesian_features;

    // Block 8 (91..106): Candidate bottle distribution (12 bottles + 3 ABV summary stats; zeroed in FemmeTrickDecision, DiscardExcess, RoundTransition, Terminal — M2)
    let pool = if include_bayes {
        unrevealed_pool(state)
    } else {
        // M3 ablation: raw pre-shuffle B_init counts instead of Bayesian posterior U_pool.
        let mut raw_counts = [0u8; NUM_BOTTLES];
        for &b in &state.offered_bottles {
            raw_counts[b.index()] += 1;
        }
        raw_counts
    };

    if !matches!(
        obs_phase,
        Phase::FemmeTrickDecision | Phase::DiscardExcess | Phase::RoundTransition | Phase::Terminal
    ) {
        let mut pool_n = 0u32;
        let mut sum_abv = 0i64;
        let mut min_abv = i32::MAX;
        let mut max_abv = i32::MIN;
        for (b_idx, &cnt) in pool.iter().enumerate() {
            out[91 + b_idx] = (cnt as f32) / 3.0;
            if cnt > 0 {
                let abv = base_abv_for(BottleKind::ALL[b_idx], state, cfg);
                pool_n += cnt as u32;
                sum_abv += (abv as i64) * (cnt as i64);
                min_abv = min_abv.min(abv);
                max_abv = max_abv.max(abv);
            }
        }
        if pool_n > 0 {
            out[103] = ((sum_abv as f32) / (pool_n as f32)) / 20.0;
            out[104] = (min_abv as f32) / 20.0;
            out[105] = (max_abv as f32) / 20.0;
        }
    }

    // Block 9 (106..130): Per-glass slot features (3 x 8)
    // Zeroed when no active glasses exist (FemmeTrickDecision, BottleDecision, DiscardExcess, Terminal — M2).
    if matches!(
        obs_phase,
        Phase::TrickPhase | Phase::PickOneGlass | Phase::PickTwoGlasses | Phase::SmashGlass
    ) {
        let ln_max_abv = (cfg.match_rules.max_glass_abv.max(2) as f32).ln();
        let liver_total = state.liver_current_reduce(cfg);
        let bad_buzz_total = state.bad_buzz_current_add(cfg);
        let decree = state.active_femme_tricks.contains(FemmeTrick::Decree);
        let last_call = state.active_femme_tricks.contains(FemmeTrick::LastCall);

        let pool_total: u32 = pool.iter().map(|&c| c as u32).sum();

        for g in 0..NUM_GLASSES {
            let slot = state.glasses[g];
            let base = 106 + g * 8;
            // M2: 0.0 = unrevealed, 0.5 = privately revealed via Check, 1.0 = publicly revealed via Heaven & Hell.
            out[base] = if slot.publicly_revealed {
                1.0
            } else if slot.current_revealed {
                0.5
            } else {
                0.0
            };
            out[base + 2] = ((slot.blessing_mult.max(1) as f32).ln()) / ln_max_abv;

            if slot.current_revealed {
                let b = slot.current_bottle;
                let eff = effective_abv_for_slot(
                    b,
                    slot.blessing_mult,
                    slot.rule_mult_applies,
                    state,
                    cfg,
                );
                out[base + 1] = (eff as f32) / 100.0;
                // Deterministic known facts for revealed glasses are always exact (M3).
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
                out[base + 3] = w;
                out[base + 4] = hi;
                out[base + 5] = safe;
                out[base + 6] = leth;
                out[base + 7] = ok;
            } else if include_bayes && pool_total > 0 {
                let inv = 1.0 / (pool_total as f32);
                let mut exp_eff_abv = 0.0f32;
                let mut p_water = 0.0f32;
                let mut p_high = 0.0f32;
                let mut p_safe_p = 0.0f32;
                let mut p_lethal_f = 0.0f32;
                let mut p_ok_f = 0.0f32;

                for (b_idx, &cnt) in pool.iter().enumerate() {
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
                    exp_eff_abv += prob * (eff as f32);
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
                    p_water += prob * w;
                    p_high += prob * hi;
                    p_safe_p += prob * safe;
                    p_lethal_f += prob * leth;
                    p_ok_f += prob * ok;
                }

                out[base + 1] = exp_eff_abv / 100.0;
                out[base + 3] = p_water;
                out[base + 4] = p_high;
                out[base + 5] = p_safe_p;
                out[base + 6] = p_lethal_f;
                out[base + 7] = p_ok_f;
            }
            // When `!slot.current_revealed && !include_bayes`, slots `+1` and `+3..=+7` stay `0.0` (clean ablation).
        }
    }

    // Block 10 (130..135): Config & 99 Showdowns progression summary
    let avg_skill = cfg.tricks.heaven_hell_skill_prob.iter().sum::<f32>() * 0.25;
    out[130] = avg_skill;
    out[132] = if obs_phase == Phase::RoundTransition {
        1.0
    } else {
        0.0
    };
    if cfg.showdown.enabled {
        out[131] = (state.round as f32) / (cfg.showdown.total_rounds.max(1) as f32);
        out[133] = (state.lives as f32) / (cfg.showdown.initial_lives.max(1) as f32);
        out[134] = 1.0;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn evaluate_single_bottle_outcome(
    b: BottleKind,
    eff: i32,
    state: &GameState,
    cfg: &GameConfig,
    liver_total: i32,
    bad_buzz_total: i32,
    decree: bool,
    last_call: bool,
    overkill_thresh: i32,
) -> (f32, f32, f32, f32, f32) {
    let is_water = if b == BottleKind::Water { 1.0 } else { 0.0 };
    let is_high = if base_abv_for(b, state, cfg) >= 5 {
        1.0
    } else {
        0.0
    };

    let player_survives_raw = |raw: i32| -> f32 {
        let mut d = raw;
        if d > 0 {
            d = if cfg.match_rules.clamp_liver_drink_zero {
                d.saturating_sub(liver_total).max(0)
            } else {
                d.saturating_sub(liver_total)
            };
        }
        if d >= 0 || cfg.match_rules.bad_buzz_affects_water {
            d = d.saturating_add(bad_buzz_total);
        }
        let player_delta = if state.pukey_kiss_active_lv > 0 && d > 0 {
            0
        } else {
            d
        };
        let mut new_p = state.player_intox.saturating_add(player_delta);
        if cfg.match_rules.clamp_intox_zero && new_p < 0 {
            new_p = 0;
        }
        if state.player_limit > 0 && new_p < state.player_limit {
            1.0
        } else {
            0.0
        }
    };

    // M1: Include Two-Hand probabilistic halving when in PickTwoGlasses (`two_hand_played_lv > 0`).
    let safe_for_player = if state.two_hand_played_lv > 0 && eff > 0 {
        let p_halve = cfg.tricks.two_hand_halve_prob[(state.two_hand_played_lv - 1) as usize];
        let halved = if cfg.match_rules.two_hand_halve_round_up {
            (eff + 1) / 2
        } else {
            eff / 2
        };
        (1.0 - p_halve) * player_survives_raw(eff) + p_halve * player_survives_raw(halved)
    } else {
        player_survives_raw(eff)
    };

    // Femme lethal & overkill check if Femme directly drinks this glass (excluding Pukey Kiss transfer).
    let femme_delta = if decree { eff.saturating_neg() } else { eff };
    let mut new_f = state.femme_intox.saturating_add(femme_delta);
    if cfg.match_rules.clamp_intox_zero && new_f < 0 {
        new_f = 0;
    }
    let ok_f = new_f >= overkill_thresh;
    let lethal_f = if last_call {
        ok_f
    } else {
        new_f >= state.femme_limit
    };

    (
        is_water,
        is_high,
        safe_for_player,
        if lethal_f { 1.0 } else { 0.0 },
        if ok_f { 1.0 } else { 0.0 },
    )
}
