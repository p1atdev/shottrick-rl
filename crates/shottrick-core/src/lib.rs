//! `shottrick-core`: Zero-allocation deterministic game engine for PUKEY GODDESS SHOT TRICK (PGST).

pub mod config;
pub mod engine;
pub mod rng;
pub mod state;
pub mod types;

pub use config::{DEFAULT_CONFIG_TOML, FemmeAiMode, GameConfig, PRESET_NAMES};
pub use engine::{
    action_mask, base_abv_for, can_activate_trick, effective_abv_for, effective_abv_for_slot,
    effective_trick_level, reset, step, step_id, unrevealed_pool,
};
pub use rng::RngState;
pub use state::{GameState, TurnSummary};
pub use types::{
    Action, BottleKind, FemmeTrick, FemmeTrickSet, GlassSlot, NUM_ACTIONS, NUM_BASE_BOTTLES,
    NUM_BOTTLES, NUM_FEMME_TRICKS, NUM_GLASSES, NUM_TRICKS, Outcome, Phase, StepError, StepResult,
    TrickKind,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn pick_random_legal(state: &GameState, cfg: &GameConfig, rng: &mut RngState) -> usize {
        let mask = action_mask(state, cfg);
        let mut legal = [0usize; NUM_ACTIONS];
        let mut n = 0usize;
        for (id, &ok) in mask.iter().enumerate() {
            if ok {
                legal[n] = id;
                n += 1;
            }
        }
        assert!(n > 0, "deadlock: zero legal actions in phase {:?}", state.phase);
        legal[rng.gen_range_usize(n)]
    }

    #[test]
    fn config_and_all_presets_load_and_validate() {
        let default_cfg = GameConfig::default();
        assert_eq!(default_cfg.match_rules.player_limit, 50);

        for &name in PRESET_NAMES {
            let cfg = GameConfig::preset(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            cfg.validate().unwrap();
        }

        // C4: Stage 1 must include Water so Check has information value.
        let s1 = GameConfig::preset("stage1_basic").unwrap();
        assert!(s1.drinks.drink_weights[BottleKind::Hellquila.index()] > 0.0);
        assert!(s1.drinks.drink_weights[BottleKind::Water.index()] > 0.0);
        assert!(!s1.femme.tricks_enabled);
    }

    #[test]
    fn state_is_copy_and_compact() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<GameState>();
        assert_copy::<RngState>();
        assert!(
            std::mem::size_of::<GameState>() <= 512,
            "GameState should remain compact for cache-friendly VecEnv, got {} bytes",
            std::mem::size_of::<GameState>()
        );
    }

    #[test]
    fn determinism_identical_seeds_produce_identical_trajectories() {
        let cfg = GameConfig::preset("stage3_full_battle").unwrap();
        let mut s1 = reset(&cfg, 123456);
        let mut s2 = reset(&cfg, 123456);
        assert_eq!(s1, s2);

        let mut a_rng1 = RngState::seed_from_u64(999);
        let mut a_rng2 = RngState::seed_from_u64(999);

        for _ in 0..200 {
            if s1.phase == Phase::Terminal {
                break;
            }
            let a1 = pick_random_legal(&s1, &cfg, &mut a_rng1);
            let a2 = pick_random_legal(&s2, &cfg, &mut a_rng2);
            assert_eq!(a1, a2);
            let r1 = step_id(&mut s1, &cfg, a1).unwrap();
            let r2 = step_id(&mut s2, &cfg, a2).unwrap();
            assert_eq!(r1, r2);
            assert_eq!(s1, s2);
        }
    }

    #[test]
    fn fuzz_all_presets_no_deadlocks_or_panics() {
        let mut actor_rng = RngState::seed_from_u64(0xCAFE_BABE);
        for preset in std::iter::once(None).chain(PRESET_NAMES.iter().copied().map(Some)) {
            let mut cfg = match preset {
                None => GameConfig::default(),
                Some(p) => GameConfig::preset(p).unwrap(),
            };
            // Test both auto_skip_trivial_phases = true and false
            for auto_skip in [true, false] {
                cfg.match_rules.auto_skip_trivial_phases = auto_skip;
                let mut total_steps = 0usize;
                for ep in 0..300u64 {
                    let mut st = reset(&cfg, ep * 17 + 1);
                    while st.phase != Phase::Terminal {
                        let act = pick_random_legal(&st, &cfg, &mut actor_rng);
                        let res = step_id(&mut st, &cfg, act).unwrap();
                        assert!(res.reward.is_finite());
                        assert!(st.coins >= 0 && st.coins <= cfg.match_rules.max_coins);
                        total_steps += 1;
                        if res.terminated || res.truncated {
                            assert_eq!(st.phase, Phase::Terminal);
                            break;
                        }
                    }
                }
                assert!(total_steps > 300);
            }
        }
    }

    #[test]
    fn c1_blessing_mask_does_not_leak_unrevealed_water() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.match_rules.water_blessable = false;

        let mut st = reset(&cfg, 7);
        st.phase = Phase::TrickPhase;
        st.player_intox = 15; // Triggers Blessing Lv1 (req 10)
        st.active_hand[TrickKind::Blessing.index()] = 2;
        st.glasses[0] = GlassSlot {
            original_bottle: BottleKind::Water,
            original_revealed: false,
            current_bottle: BottleKind::Water,
            current_revealed: false,
            publicly_revealed: false,
            blessing_mult: 1,
            rule_mult_applies: true,
        };
        st.glasses[1] = GlassSlot {
            original_bottle: BottleKind::Hellquila,
            original_revealed: false,
            current_bottle: BottleKind::Hellquila,
            current_revealed: false,
            publicly_revealed: false,
            blessing_mult: 1,
            rule_mult_applies: true,
        };
        st.glasses[2] = GlassSlot {
            original_bottle: BottleKind::Water,
            original_revealed: true,
            current_bottle: BottleKind::Water,
            current_revealed: true,
            publicly_revealed: false,
            blessing_mult: 1,
            rule_mult_applies: true,
        };

        let mask = action_mask(&st, &cfg);
        // Unrevealed Water (0) MUST remain legal to prevent leakage.
        assert!(mask[Action::PlayBlessing(0).to_id()]);
        assert!(mask[Action::PlayBlessing(1).to_id()]);
        // Publicly revealed Water (2) IS masked off when !water_blessable.
        assert!(!mask[Action::PlayBlessing(2).to_id()]);

        // Blessing unrevealed Water still increments `blessing_mult` publicly,
        // while `effective_abv_for` still returns -3.
        step(&mut st, &cfg, Action::PlayBlessing(0)).unwrap();
        assert_eq!(st.glasses[0].blessing_mult, 2);
        assert_eq!(
            effective_abv_for(BottleKind::Water, st.glasses[0].blessing_mult, &st, &cfg),
            -3
        );
    }

    #[test]
    fn c2_unrevealed_pool_remains_exact_after_heaven_hell() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.match_rules.heaven_hell_reveals_original = false;
        cfg.tricks.heaven_hell_skill_prob = [1.0, 1.0, 1.0, 1.0];

        let mut st = reset(&cfg, 42);
        st.phase = Phase::TrickPhase;
        st.player_intox = 20;
        st.active_hand[TrickKind::Check.index()] = 1;
        st.active_hand[TrickKind::HeavenHell.index()] = 2;
        st.offered_bottles = [
            BottleKind::Hellquila,
            BottleKind::Belphemide,
            BottleKind::Water,
        ];
        st.glasses = [
            GlassSlot {
                original_bottle: BottleKind::Hellquila,
                original_revealed: false,
                current_bottle: BottleKind::Hellquila,
                current_revealed: false,
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Belphemide,
                original_revealed: false,
                current_bottle: BottleKind::Belphemide,
                current_revealed: false,
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: false,
                current_bottle: BottleKind::Water,
                current_revealed: false,
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
        ];

        // 1. Mutate unrevealed glass 0 into Water: original was NOT revealed,
        //    so U_pool still has all 3 original bottles!
        step(&mut st, &cfg, Action::PlayHeavenHellWater(0)).unwrap();
        assert!(st.glasses[0].current_revealed);
        assert!(!st.glasses[0].original_revealed);
        assert_eq!(st.glasses[0].current_bottle, BottleKind::Water);
        let pool1 = unrevealed_pool(&st);
        assert_eq!(pool1[BottleKind::Hellquila.index()], 1);
        assert_eq!(pool1[BottleKind::Belphemide.index()], 1);
        assert_eq!(pool1[BottleKind::Water.index()], 1);

        // 2. Check glass 1 (Belphemide), then overwrite glass 1 with HellSpirytus:
        //    U_pool must remember Belphemide was consumed!
        cfg.tricks.check_extra_reveal_prob = [0.0; 4];
        step(&mut st, &cfg, Action::PlayCheck(1)).unwrap();
        step(&mut st, &cfg, Action::PlayHeavenHellSpirytus(1)).unwrap();
        assert_eq!(st.glasses[1].current_bottle, BottleKind::HellSpirytus);
        assert!(st.glasses[1].original_revealed);
        let pool2 = unrevealed_pool(&st);
        assert_eq!(pool2[BottleKind::Hellquila.index()], 1);
        assert_eq!(pool2[BottleKind::Belphemide.index()], 0);
        assert_eq!(pool2[BottleKind::Water.index()], 1);
    }

    #[test]
    fn c5_astaquila_halves_once_and_snapshots_abv() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        let mut st = reset(&cfg, 1);
        st.phase = Phase::FemmeTrickDecision;
        st.femme_intox = 31;
        st.proposed_femme_tricks = FemmeTrickSet::EMPTY;
        st.proposed_femme_tricks.insert(FemmeTrick::Astaquila);

        step(&mut st, &cfg, Action::AcceptFemmeTrick).unwrap();
        assert_eq!(st.femme_intox, 15);
        assert_eq!(st.astaquila_abv, 15);
        assert_eq!(
            effective_abv_for(BottleKind::Astaquila, 1, &st, &cfg),
            15
        );
    }

    #[test]
    fn c6_bad_buzz_discard_default_priority_and_legacy_fallback() {
        // Default: Bad Buzz & Devil's Liver can both be discarded freely during DiscardExcess
        // alongside active cards, awarding +20 coins and removing longest-duration Bad Buzz first.
        let mut cfg = GameConfig::default();
        assert!(cfg.match_rules.can_discard_bad_buzz);
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.match_rules.max_hand_size = 2;

        let mut st = reset(&cfg, 1);
        st.phase = Phase::DiscardExcess;
        st.coins = 100;
        st.active_hand = [0; NUM_TRICKS];
        st.active_hand[TrickKind::Check.index()] = 1;
        st.livers_by_turn_lv = [[0; 4]; 2];
        st.livers_by_turn_lv[0][0] = 1;
        st.bad_buzz_by_turn = [1, 1, 1]; // 1 permanent, 1 (1T), 1 (2T) => total hand = 5

        let mask = action_mask(&st, &cfg);
        assert!(mask[Action::DiscardTrick(TrickKind::Check).to_id()]);
        assert!(mask[Action::DiscardDevilLiver.to_id()]);
        assert!(mask[Action::DiscardBadBuzz.to_id()]);

        // 1st discard removes permanent ([0]) and grants +20 coins
        let r1 = step(&mut st, &cfg, Action::DiscardBadBuzz).unwrap();
        assert_eq!(st.bad_buzz_by_turn, [0, 1, 1]);
        assert_eq!(r1.coin_delta, cfg.economy.discard_coin_reward);
        assert_eq!(st.coins, 120);
        // 2nd discard removes 2-turn ([2]) and grants +20 coins
        let r2 = step(&mut st, &cfg, Action::DiscardBadBuzz).unwrap();
        assert_eq!(st.bad_buzz_by_turn, [0, 1, 0]);
        assert_eq!(r2.coin_delta, cfg.economy.discard_coin_reward);
        // 3rd discard removes 1-turn ([1]) -> hand size reaches 2 -> exits DiscardExcess
        let r3 = step(&mut st, &cfg, Action::DiscardBadBuzz).unwrap();
        assert_eq!(st.bad_buzz_by_turn, [0, 0, 0]);
        assert_eq!(r3.coin_delta, cfg.economy.discard_coin_reward);
        assert_ne!(st.phase, Phase::DiscardExcess);

        // Legacy toggle `can_discard_bad_buzz = false`: masked when active cards OR Devil's Liver exist,
        // but fallback still allows discarding when only Bad Buzz remains (prevents deadlock).
        cfg.match_rules.can_discard_bad_buzz = false;
        let mut st_leg = reset(&cfg, 2);
        st_leg.phase = Phase::DiscardExcess;
        st_leg.active_hand = [0; NUM_TRICKS];
        st_leg.active_hand[TrickKind::Check.index()] = 1;
        st_leg.livers_by_turn_lv = [[0; 4]; 2];
        st_leg.bad_buzz_by_turn = [2, 0, 0];
        assert!(!action_mask(&st_leg, &cfg)[Action::DiscardBadBuzz.to_id()]);

        st_leg.active_hand[TrickKind::Check.index()] = 0;
        st_leg.livers_by_turn_lv[0][0] = 1;
        assert!(!action_mask(&st_leg, &cfg)[Action::DiscardBadBuzz.to_id()]);

        st_leg.livers_by_turn_lv[0][0] = 0;
        st_leg.bad_buzz_by_turn = [3, 0, 0];
        assert!(action_mask(&st_leg, &cfg)[Action::DiscardBadBuzz.to_id()]);
        step(&mut st_leg, &cfg, Action::DiscardBadBuzz).unwrap();
        assert_eq!(st_leg.total_bad_buzz(), 2);

        // Double/Triple coin_mult (+40/+60) & max_coins clamp on DiscardBadBuzz
        let mut cfg_mult = GameConfig::default();
        cfg_mult.match_rules.auto_skip_trivial_phases = false;
        cfg_mult.match_rules.max_hand_size = 2;
        let mut st_m = reset(&cfg_mult, 3);
        st_m.phase = Phase::DiscardExcess;
        st_m.coins = cfg_mult.match_rules.max_coins - 50;
        st_m.active_femme_tricks.insert(FemmeTrick::Double); // 2 * 20 = +40
        st_m.active_hand = [0; NUM_TRICKS];
        st_m.active_hand[TrickKind::Check.index()] = 1;
        st_m.bad_buzz_by_turn = [2, 0, 1]; // total = 4
        let rm1 = step(&mut st_m, &cfg_mult, Action::DiscardBadBuzz).unwrap();
        assert_eq!(rm1.coin_delta, 40);
        assert_eq!(st_m.coins, cfg_mult.match_rules.max_coins - 10);
        let rm2 = step(&mut st_m, &cfg_mult, Action::DiscardBadBuzz).unwrap();
        assert_eq!(rm2.coin_delta, 10); // clamped at max_coins
        assert_eq!(st_m.coins, cfg_mult.match_rules.max_coins);

        // auto_skip_trivial_phases = true: pauses when both Check & BadBuzz are discardable,
        // then auto-skips the remaining single-choice Check discard (coin_delta == 40).
        let mut cfg_auto = GameConfig::default();
        cfg_auto.match_rules.auto_skip_trivial_phases = true;
        cfg_auto.match_rules.max_hand_size = 2;
        cfg_auto.femme.tricks_enabled = false;
        let mut st_a = reset(&cfg_auto, 4);
        st_a.phase = Phase::DiscardExcess;
        st_a.coins = 100;
        st_a.active_hand = [0; NUM_TRICKS];
        st_a.active_hand[TrickKind::Check.index()] = 3;
        st_a.livers_by_turn_lv = [[0; 4]; 2];
        st_a.bad_buzz_by_turn = [0, 0, 1]; // total = 4 -> need 2 discards
        let m_a = action_mask(&st_a, &cfg_auto);
        assert!(m_a[Action::DiscardTrick(TrickKind::Check).to_id()]);
        assert!(m_a[Action::DiscardBadBuzz.to_id()]);
        let ra = step(&mut st_a, &cfg_auto, Action::DiscardBadBuzz).unwrap();
        assert_eq!(st_a.total_bad_buzz(), 0);
        assert_eq!(st_a.active_hand[TrickKind::Check.index()], 2);
        assert_eq!(ra.coin_delta, 40);
        assert_ne!(st_a.phase, Phase::DiscardExcess);
    }

    #[test]
    fn h2_proposed_triple_does_not_multiply_femme_trick_reroll_cost() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.economy.femme_trick_change_cost = 30;

        let mut st = reset(&cfg, 1);
        st.phase = Phase::FemmeTrickDecision;
        st.coins = 30;
        st.proposed_femme_tricks = FemmeTrickSet::EMPTY;
        st.proposed_femme_tricks.insert(FemmeTrick::Triple);

        let mask = action_mask(&st, &cfg);
        assert!(mask[Action::ChangeFemmeTrick.to_id()]);
        let res = step(&mut st, &cfg, Action::ChangeFemmeTrick).unwrap();
        assert_eq!(st.coins, 0);
        assert_eq!(res.coin_delta, -30);
    }

    #[test]
    fn h4_liver_does_not_destroy_water_healing_and_doping_keeps_lv_after_cooloff() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.match_rules.clamp_liver_drink_zero = true;

        let mut st = reset(&cfg, 1);
        st.phase = Phase::TrickPhase;
        st.player_intox = 40; // Doping Lv4 (req 37) -> -4 liver
        st.player_limit = 60;
        st.active_hand[TrickKind::Doping.index()] = 1;
        st.active_hand[TrickKind::CoolOff.index()] = 1;
        st.livers_by_turn_lv[0][3] = 1; // Existing Lv4 liver (-4)
        st.glasses[0].current_bottle = BottleKind::Water; // -3
        st.glasses[1].current_bottle = BottleKind::Hellquila; // +5
        st.glasses[2].current_bottle = BottleKind::Hellquila; // +5

        // Play Doping at Lv4, then CoolOff (drops intox from 40 to 30, below Lv4 req 37).
        step(&mut st, &cfg, Action::PlayDoping).unwrap();
        assert_eq!(st.doping_pending_by_lv[3], 1);
        step(&mut st, &cfg, Action::PlayCoolOff).unwrap();
        assert_eq!(st.player_intox, 30);
        assert_eq!(st.player_limit, 59); // CoolOff Lv4: -10 intox, -1 limit

        // Pick Water (-3): Liver(-4) must NOT turn Water into 0; intox drops 30 -> 27.
        step(&mut st, &cfg, Action::EndTrickPhase).unwrap();
        step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st.player_intox, 27);
        // Existing 1-turn liver expired; new Lv4 liver (2 turns) was drawn from Doping!
        assert_eq!(st.livers_by_turn_lv[0][3], 0);
        assert_eq!(st.livers_by_turn_lv[1][3], 1);
    }

    #[test]
    fn last_call_saves_femme_on_non_overkill_and_kills_on_overkill() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.femme.tricks_enabled = false;

        let mut st = reset(&cfg, 1);
        st.phase = Phase::PickOneGlass;
        st.femme_limit = 50;
        st.femme_intox = 48;
        st.active_femme_tricks.insert(FemmeTrick::LastCall);
        st.glasses[0].current_bottle = BottleKind::Water;
        st.glasses[1].current_bottle = BottleKind::Hellquila; // +5 => 53 (< 60 overkill)
        st.glasses[2].current_bottle = BottleKind::Hellquila;

        step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st.outcome, Outcome::Ongoing);
        assert_eq!(st.femme_intox, 44); // 50 - 6
        assert!(st.last_turn_summary.last_call_saved_femme);

        // Now overkill (+15 -> 59 + 5 >= 60)
        st.phase = Phase::PickOneGlass;
        st.femme_intox = 55;
        st.active_femme_tricks.insert(FemmeTrick::LastCall);
        st.glasses[0].current_bottle = BottleKind::Water;
        st.glasses[1].current_bottle = BottleKind::Hellquila;
        st.glasses[2].current_bottle = BottleKind::Hellquila;
        let res = step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st.outcome, Outcome::Win);
        assert!(st.overkill);
        assert!(res.terminated);
    }

    #[test]
    fn h6_optional_action_penalty_does_not_charge_accept_or_end_trick() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.rewards.optional_action_penalty = -0.01;

        let mut st = reset(&cfg, 1);
        assert_eq!(st.phase, Phase::BottleDecision);
        let r_accept = step(&mut st, &cfg, Action::AcceptBottles).unwrap();
        assert_eq!(r_accept.reward, 0.0);

        let r_end = step(&mut st, &cfg, Action::EndTrickPhase).unwrap();
        assert_eq!(r_end.reward, 0.0);
    }

    #[test]
    fn c1_truncation_preserves_phase_and_unrevealed_pool_never_panics() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.match_rules.max_turns = 1;
        cfg.femme.tricks_enabled = false;

        let mut st = reset(&cfg, 11);
        st.player_intox = 10;
        st.active_hand[TrickKind::Check.index()] = 1;
        step(&mut st, &cfg, Action::AcceptBottles).unwrap();
        step(&mut st, &cfg, Action::PlayCheck(0)).unwrap();
        step(&mut st, &cfg, Action::EndTrickPhase).unwrap();
        // Turn 1 ends -> Turn 2 enters BottleDecision -> truncated because turn(2) > max_turns(1)
        let res = step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert!(res.truncated);
        assert!(!res.terminated);
        assert_eq!(st.phase, Phase::Terminal);
        assert_eq!(st.truncated_phase, Some(Phase::BottleDecision));
        let pool = unrevealed_pool(&st);
        let sum: u8 = pool.iter().sum();
        assert_eq!(sum, 3);

        // Also test max_steps_per_episode truncation during FemmeTrickDecision
        let mut cfg2 = GameConfig::default();
        cfg2.match_rules.auto_skip_trivial_phases = false;
        cfg2.femme.tricks_enabled = true;
        cfg2.match_rules.max_steps_per_episode = 1;
        let mut st2 = reset(&cfg2, 12);
        st2.phase = Phase::PickOneGlass;
        st2.femme_drink_counter = 2; // Femme's drink triggers FemmeTrickDecision next turn
        st2.glasses[0].original_revealed = true;
        st2.glasses[0].current_bottle = BottleKind::Water;
        st2.glasses[1].current_bottle = BottleKind::Water;
        st2.glasses[2].current_bottle = BottleKind::Water;
        let res2 = step(&mut st2, &cfg2, Action::PickGlass(0)).unwrap();
        assert!(res2.truncated);
        assert_eq!(st2.truncated_phase, Some(Phase::FemmeTrickDecision));
        assert_eq!(unrevealed_pool(&st2), [0u8; NUM_BOTTLES]);
    }

    #[test]
    fn simultaneous_draw_and_femme_blessing_ordering() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.match_rules.femme_lethal_before_blessing_penalty = false;

        let mut st = reset(&cfg, 3);
        st.phase = Phase::PickOneGlass;
        st.player_limit = 20;
        st.player_intox = 12; // 12 + 5 = 17, but FemmeBlessing -10 => limit 10 => dead!
        st.femme_limit = 20;
        st.femme_intox = 19; // +5 => 24 (dead), or +15 => 34 (overkill)
        st.active_femme_tricks.insert(FemmeTrick::FemmeBlessing);
        st.active_femme_tricks.insert(FemmeTrick::Double);
        st.glasses[0].current_bottle = BottleKind::Hellquila; // +10 (under Double)
        st.glasses[1].current_bottle = BottleKind::Hellquila; // +10
        st.glasses[2].current_bottle = BottleKind::Hellquila;
        let mut st_win_first = st;

        let res_draw = step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st.outcome, Outcome::Draw);
        assert!(!st.overkill);
        assert_eq!(res_draw.coin_delta, cfg.economy.draw_coin_reward * 2);

        // With femme_lethal_before_blessing_penalty = true, Femme dies first -> Win!
        cfg.match_rules.femme_lethal_before_blessing_penalty = true;
        st_win_first.player_intox = 5; // 5 + 10 = 15 < 20 (alive without -10 limit penalty)
        let res_win = step(&mut st_win_first, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st_win_first.outcome, Outcome::Win);
        assert!(res_win.terminated);
    }

    #[test]
    fn pukey_kiss_full_lifecycle_and_mixed_two_hand() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.tricks.two_hand_halve_prob = [0.0; 4];

        // Default: PukeyKiss immediately transitions to PickOneGlass (Gamerch wiki verified).
        let mut st = reset(&cfg, 5);
        st.phase = Phase::TrickPhase;
        st.player_limit = 4; // Test low limit floor: max(1, 4 - 4) = 1
        st.player_intox = 0;
        st.active_hand[TrickKind::PukeyKiss.index()] = 2;
        assert_eq!(effective_trick_level(&st, &cfg, TrickKind::PukeyKiss), 0);

        st.player_limit = 30;
        st.player_intox = 29; // Lv4 (limit - 1)
        st.femme_limit = 100;
        st.femme_intox = 10;
        st.active_hand[TrickKind::TwoHand.index()] = 1;
        st.active_hand[TrickKind::Blessing.index()] = 1;
        st.glasses[0].current_bottle = BottleKind::Water; // -3 (heals player)
        st.glasses[1].current_bottle = BottleKind::HellSpirytus; // +9 (transfers to Femme)
        st.glasses[2].current_bottle = BottleKind::Belphemide; // +1 (Femme drinks)

        let mut st_legacy = st;
        let pk_res = step(&mut st, &cfg, Action::PlayPukeyKiss).unwrap();
        assert_eq!(st.pukey_kiss_active_lv, 4);
        assert_eq!(st.phase, Phase::PickOneGlass);
        assert_eq!(pk_res.reward, 0.0); // phase-advancing, no optional penalty
        step(&mut st, &cfg, Action::PickGlass(1)).unwrap(); // player picks +9 -> transfers to Femme
        assert_eq!(st.player_intox, 29);
        assert_eq!(st.last_turn_summary.kiss_transfer, 9);
        assert_eq!(st.active_hand[TrickKind::Check.index()], 3);
        assert_eq!(st.total_active_hand(), 3);

        // Legacy mode (pukey_kiss_ends_trick_phase = false): allows combining with TwoHand.
        cfg.match_rules.pukey_kiss_ends_trick_phase = false;
        step(&mut st_legacy, &cfg, Action::PlayPukeyKiss).unwrap();
        assert_eq!(st_legacy.pukey_kiss_active_lv, 4);
        assert_eq!(st_legacy.phase, Phase::TrickPhase);
        assert!(!action_mask(&st_legacy, &cfg)[Action::PlayPukeyKiss.to_id()]);

        step(&mut st_legacy, &cfg, Action::PlayTwoHand).unwrap();
        step(&mut st_legacy, &cfg, Action::PickTwoGlasses(0)).unwrap(); // glasses 0 (-3) + 1 (+9)
        assert_eq!(st_legacy.player_intox, 26); // 29 - 3
        assert_eq!(st_legacy.femme_intox, 20); // 10 + 1 + 9 transferred
        // Wipe after draw leaves exactly Lv4 kept Checks (3)
        assert_eq!(st_legacy.active_hand[TrickKind::Check.index()], 3);
        assert_eq!(st_legacy.total_active_hand(), 3);
    }

    #[test]
    fn sample_bottles_composition_and_no_duplicates_with_guaranteed() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.drinks.allow_duplicate_bottles = false;
        cfg.drinks.drink_weights = [1.0; NUM_BASE_BOTTLES];

        // Armageddon + SuddenDeath => [HellSpirytus; 3]
        let mut st = reset(&cfg, 9);
        st.phase = Phase::FemmeTrickDecision;
        st.proposed_femme_tricks = FemmeTrickSet::EMPTY;
        st.proposed_femme_tricks.insert(FemmeTrick::Armageddon);
        st.proposed_femme_tricks.insert(FemmeTrick::SuddenDeath);
        step(&mut st, &cfg, Action::AcceptFemmeTrick).unwrap();
        assert_eq!(st.offered_bottles, [BottleKind::HellSpirytus; 3]);

        // H2: WaterChaser guaranteed Water + allow_duplicate_bottles = false => all 3 distinct
        for seed in 0..50u64 {
            let mut st2 = reset(&cfg, seed);
            st2.phase = Phase::FemmeTrickDecision;
            st2.proposed_femme_tricks = FemmeTrickSet::EMPTY;
            st2.proposed_femme_tricks.insert(FemmeTrick::WaterChaser);
            step(&mut st2, &cfg, Action::AcceptFemmeTrick).unwrap();
            assert!(st2.offered_bottles.contains(&BottleKind::Water));
            assert_ne!(st2.offered_bottles[0], st2.offered_bottles[1]);
            assert_ne!(st2.offered_bottles[1], st2.offered_bottles[2]);
            assert_ne!(st2.offered_bottles[0], st2.offered_bottles[2]);
        }

        // Verified: Astaquila is probabilistic by default (not guaranteed 1), so both 0 and >=1
        // appearances occur across rolls/rerolls while `astaquila_abv` remains snapshotted.
        let mut def_cfg = GameConfig::default();
        assert!(!def_cfg.femme.astaquila_guaranteed_one);
        def_cfg.match_rules.auto_skip_trivial_phases = false;
        let mut seen_zero_asta = false;
        let mut seen_some_asta = false;
        for seed in 0..120u64 {
            let mut st_a = reset(&def_cfg, seed);
            st_a.phase = Phase::FemmeTrickDecision;
            st_a.femme_intox = 42;
            st_a.proposed_femme_tricks = FemmeTrickSet::EMPTY;
            st_a.proposed_femme_tricks.insert(FemmeTrick::Astaquila);
            step(&mut st_a, &def_cfg, Action::AcceptFemmeTrick).unwrap();
            assert_eq!(st_a.astaquila_abv, 21);
            if st_a.offered_bottles.contains(&BottleKind::Astaquila) {
                seen_some_asta = true;
            } else {
                seen_zero_asta = true;
            }
        }
        assert!(seen_zero_asta && seen_some_asta);

        // Legacy toggle `astaquila_guaranteed_one = true` still guarantees at least 1 Astaquila.
        let mut guar_asta_cfg = def_cfg.clone();
        guar_asta_cfg.femme.astaquila_guaranteed_one = true;
        for seed in 0..30u64 {
            let mut st_ag = reset(&guar_asta_cfg, seed);
            st_ag.phase = Phase::FemmeTrickDecision;
            st_ag.femme_intox = 40;
            st_ag.proposed_femme_tricks = FemmeTrickSet::EMPTY;
            st_ag.proposed_femme_tricks.insert(FemmeTrick::Astaquila);
            step(&mut st_ag, &guar_asta_cfg, Action::AcceptFemmeTrick).unwrap();
            assert!(st_ag.offered_bottles.contains(&BottleKind::Astaquila));
        }

        // Verified: Armageddon (even combined with WaterChaser or HellSpirytus) samples Water &
        // HellSpirytus probabilistically with replacement, producing both [Water; 3] and [HellSpirytus; 3].
        for extra in [None, Some(FemmeTrick::WaterChaser), Some(FemmeTrick::HellSpirytus)] {
            let mut seen_all_water = false;
            let mut seen_all_spirytus = false;
            for seed in 0..200u64 {
                let mut st_arm = reset(&def_cfg, 1000 + seed);
                st_arm.phase = Phase::FemmeTrickDecision;
                st_arm.proposed_femme_tricks = FemmeTrickSet::EMPTY;
                st_arm.proposed_femme_tricks.insert(FemmeTrick::Armageddon);
                if let Some(ex) = extra {
                    st_arm.proposed_femme_tricks.insert(ex);
                }
                step(&mut st_arm, &def_cfg, Action::AcceptFemmeTrick).unwrap();
                for &b in &st_arm.offered_bottles {
                    assert!(b == BottleKind::Water || b == BottleKind::HellSpirytus);
                }
                if st_arm.offered_bottles == [BottleKind::Water; 3] {
                    seen_all_water = true;
                }
                if st_arm.offered_bottles == [BottleKind::HellSpirytus; 3] {
                    seen_all_spirytus = true;
                }
            }
            assert!(
                seen_all_water && seen_all_spirytus,
                "Armageddon (+ {extra:?}) must allow both 3x Water and 3x HellSpirytus"
            );
        }
    }

    #[test]
    fn cool_off_lethal_bell_double_counter_and_liver_discard_order() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;

        // CoolOff kills player when player_limit drops to 0
        let mut st = reset(&cfg, 1);
        st.phase = Phase::TrickPhase;
        st.player_limit = 3;
        st.player_intox = 2; // CoolOff Lv1: -8 intox, -3 limit => limit 0 => Loss
        st.active_hand[TrickKind::CoolOff.index()] = 1;
        let res = step(&mut st, &cfg, Action::PlayCoolOff).unwrap();
        assert!(res.terminated);
        assert_eq!(st.outcome, Outcome::Loss);

        // Bell of Confusion Lv4 (100%) + Double => Femme drinks 2 glasses => counter +4
        let mut st2 = reset(&cfg, 2);
        st2.phase = Phase::TrickPhase;
        st2.player_intox = 46; // Bell Lv4
        st2.player_limit = 100;
        st2.femme_limit = 100;
        st2.active_hand[TrickKind::BellOfConfusion.index()] = 1;
        st2.active_femme_tricks.insert(FemmeTrick::Double);
        st2.glasses[0].current_bottle = BottleKind::Water;
        st2.glasses[1].current_bottle = BottleKind::Belphemide;
        st2.glasses[2].current_bottle = BottleKind::Belphemide;
        step(&mut st2, &cfg, Action::PlayBellOfConfusion).unwrap();
        step(&mut st2, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st2.last_turn_summary.bell_succeeded, Some(true));
        assert_eq!(st2.last_turn_summary.femme_glasses_count, 2);
        // Femme drank 2 * Double(2) = 4, then begin_turn consumed 3 -> 1 remaining
        assert_eq!(st2.femme_drink_counter, 1);

        // Canonical liver discard order (L3): (-1, 2 turns => score 2) < (-4, 1 turn => score 4)
        let mut st3 = reset(&cfg, 3);
        st3.phase = Phase::DiscardExcess;
        st3.active_hand = [0; NUM_TRICKS];
        st3.livers_by_turn_lv = [[0; 4]; 2];
        st3.livers_by_turn_lv[0][3] = 1; // Lv4 (-4), 1 turn -> key (4, 1, 4)
        st3.livers_by_turn_lv[1][0] = 1; // Lv1 (-1), 2 turns -> key (2, 2, 1)
        cfg.match_rules.max_hand_size = 1;
        step(&mut st3, &cfg, Action::DiscardDevilLiver).unwrap();
        assert_eq!(st3.livers_by_turn_lv[1][0], 0); // Weakest score (2) discarded first
        assert_eq!(st3.livers_by_turn_lv[0][3], 1); // Stronger (-4, 1 turn) kept
    }

    #[test]
    fn errors_validation_and_public_heuristic_isolation() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.max_coins = -1;
        assert!(cfg.validate().is_err());

        let mut cfg_nan = GameConfig::default();
        cfg_nan.rewards.win = f32::NAN;
        assert!(cfg_nan.validate().is_err());

        let cfg_ok = GameConfig::default();
        let mut st = reset(&cfg_ok, 1);
        assert_eq!(
            step_id(&mut st, &cfg_ok, NUM_ACTIONS),
            Err(StepError::InvalidActionId(NUM_ACTIONS))
        );
        assert!(matches!(
            step(&mut st, &cfg_ok, Action::DiscardBadBuzz),
            Err(StepError::IllegalAction { .. })
        ));
        st.phase = Phase::Terminal;
        assert_eq!(
            step(&mut st, &cfg_ok, Action::EndTrickPhase),
            Err(StepError::AlreadyTerminal)
        );

        // M3: PublicHeuristic must choose identically regardless of private Check state
        let mut cfg_pub = GameConfig::default();
        cfg_pub.femme.ai_mode = FemmeAiMode::PublicHeuristic;
        cfg_pub.match_rules.auto_skip_trivial_phases = false;
        let mut a = reset(&cfg_pub, 77);
        a.phase = Phase::PickOneGlass;
        a.offered_bottles = [
            BottleKind::Water,
            BottleKind::Hellquila,
            BottleKind::HellSpirytus,
        ];
        a.glasses[0].current_bottle = BottleKind::Water;
        a.glasses[1].current_bottle = BottleKind::Hellquila;
        a.glasses[2].current_bottle = BottleKind::HellSpirytus;
        let mut b = a;
        // Reveal glass 2 privately to player only (current_revealed = true, publicly_revealed = false)
        b.glasses[2].current_revealed = true;
        b.glasses[2].original_revealed = true;
        step(&mut a, &cfg_pub, Action::PickGlass(0)).unwrap();
        step(&mut b, &cfg_pub, Action::PickGlass(0)).unwrap();
        assert_eq!(
            a.last_turn_summary.femme_glass_indices,
            b.last_turn_summary.femme_glass_indices
        );
    }

    #[test]
    fn rng_known_answer_vector() {
        // Verify bit-exact SplitMix64 + Xoshiro256++ determinism across platforms.
        let mut rng = RngState::seed_from_u64(0);
        let v1 = rng.next_u64();
        let v2 = rng.next_u64();
        assert_eq!(v1, 0x5317_5d61_490b_23df);
        assert_eq!(v2, 0x61da_6f3d_c380_d507);
    }

    #[test]
    fn showdown_99_progression_candles_and_skip_mechanics() {
        let mut cfg = GameConfig::preset("stage4_99_showdowns").unwrap();
        cfg.match_rules.auto_skip_trivial_phases = false;
        assert!(cfg.showdown.enabled);
        assert_eq!(cfg.showdown.femme_limit_for_round(1), 30);
        assert_eq!(cfg.showdown.femme_limit_for_round(99), 387);

        let mut st = reset(&cfg, 10);
        assert_eq!(st.round, 1);
        assert_eq!(st.lives, 3);
        assert_eq!(st.femme_limit, 30);

        // 1. Losing Round 1 consumes 1 candle and retries Round 1 without terminating.
        st.phase = Phase::PickOneGlass;
        st.player_intox = 49;
        st.glasses[0].current_bottle = BottleKind::Hellquila; // +5 -> lethal
        st.glasses[1].current_bottle = BottleKind::Water;
        st.glasses[2].current_bottle = BottleKind::Water;
        let res_loss = step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert!(!res_loss.terminated);
        assert_eq!(st.lives, 2);
        assert_eq!(st.round, 1);
        assert_eq!(st.player_intox, 0);

        // 2. Winning Round 1 with 900 coins enters RoundTransition allowing NextRound / Skip5 / Skip10.
        st.phase = Phase::PickOneGlass;
        st.coins = 900;
        st.femme_intox = 29;
        st.glasses[0].current_bottle = BottleKind::Water;
        st.glasses[1].current_bottle = BottleKind::Hellquila;
        st.glasses[2].current_bottle = BottleKind::Hellquila;
        let res_win = step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert!(!res_win.terminated);
        assert_eq!(st.phase, Phase::RoundTransition);
        let m = action_mask(&st, &cfg);
        assert!(m[Action::NextRound.to_id()]);
        assert!(m[Action::Skip5Rounds.to_id()]);
        assert!(m[Action::Skip10Rounds.to_id()]);

        // Skip 10 rounds -> Round 11, pays 800 coins, earns 10 * round_progress_reward!
        let res_skip = step(&mut st, &cfg, Action::Skip10Rounds).unwrap();
        assert_eq!(st.round, 11);
        assert_eq!(res_skip.coin_delta, -800);
        assert_eq!(st.femme_limit, cfg.showdown.femme_limit_for_round(11));

        // 3. Winning Round 99 terminates the run with Outcome::Win!
        st.round = 99;
        st.femme_limit = 387;
        st.femme_intox = 385;
        st.phase = Phase::PickOneGlass;
        st.glasses[0].current_bottle = BottleKind::Water;
        st.glasses[1].current_bottle = BottleKind::Hellquila;
        st.glasses[2].current_bottle = BottleKind::Hellquila;
        let res_clear = step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert!(res_clear.terminated);
        assert_eq!(st.outcome, Outcome::Win);

        // 4. Draw in 99 Showdowns retries same round without losing candles;
        //    Skip10 masked off at Round 94 (`94 + 5 >= 99`) while Skip5 stays legal;
        //    RoundTransition clears transient intox & active_femme_tricks.
        let mut st2 = reset(&cfg, 20);
        st2.phase = Phase::PickOneGlass;
        st2.lives = 2;
        st2.round = 94;
        st2.coins = 900;
        st2.player_intox = 49;
        st2.femme_limit = 380;
        st2.femme_intox = 379;
        st2.active_femme_tricks.insert(FemmeTrick::Double);
        st2.glasses[0].current_bottle = BottleKind::Hellquila;
        st2.glasses[1].current_bottle = BottleKind::Hellquila;
        st2.glasses[2].current_bottle = BottleKind::Hellquila;
        step(&mut st2, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st2.lives, 2);
        assert_eq!(st2.round, 94);
        assert_eq!(st2.player_intox, 0);

        // Win Round 94 -> RoundTransition clears active_femme_tricks & masks Skip10 (94+5>=99)
        st2.phase = Phase::PickOneGlass;
        st2.femme_intox = 379;
        st2.active_femme_tricks.insert(FemmeTrick::Triple);
        st2.glasses[0].current_bottle = BottleKind::Water;
        st2.glasses[1].current_bottle = BottleKind::Hellquila;
        st2.glasses[2].current_bottle = BottleKind::Hellquila;
        step(&mut st2, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st2.phase, Phase::RoundTransition);
        assert!(st2.active_femme_tricks.is_empty());
        assert_eq!(st2.femme_intox, 0);
        let m94 = action_mask(&st2, &cfg);
        assert!(m94[Action::NextRound.to_id()]);
        assert!(m94[Action::Skip5Rounds.to_id()]);
        assert!(!m94[Action::Skip10Rounds.to_id()]);

        // 5. PlayCoolOff lethal with player_limit > 0 under custom config consumes a candle.
        let mut cfg_cool = cfg.clone();
        cfg_cool.tricks.cool_off_intox_reduce = [0, 0, 0, 0];
        cfg_cool.tricks.cool_off_limit_reduce = [10, 10, 10, 10];
        let mut st3 = reset(&cfg_cool, 30);
        st3.phase = Phase::TrickPhase;
        st3.lives = 2;
        st3.player_limit = 30;
        st3.player_intox = 25; // Limit drops 30 -> 20 <= 25 (lethal, limit > 0) -> consumes candle!
        st3.active_hand[TrickKind::CoolOff.index()] = 1;
        let res_cool = step(&mut st3, &cfg_cool, Action::PlayCoolOff).unwrap();
        assert!(!res_cool.terminated);
        assert_eq!(st3.lives, 1);
        assert_eq!(st3.player_intox, 0);
    }

    #[test]
    fn asymmetric_domain_randomization_ranges_distribution_and_validation() {
        let cfg = GameConfig::preset("asymmetric_dr").unwrap();
        assert_eq!(cfg.match_rules.player_limit_min, 15);
        assert_eq!(cfg.match_rules.player_limit_max, 50);
        assert_eq!(cfg.match_rules.femme_limit_min, 15);
        assert_eq!(cfg.match_rules.femme_limit_max, 387);
        assert!(cfg.match_rules.femme_limit_log_uniform);

        let mut p_min = i32::MAX;
        let mut p_max = i32::MIN;
        let mut f_min = i32::MAX;
        let mut f_max = i32::MIN;
        let mut low_band = 0usize; // 15..=60
        let mut mid_band = 0usize; // 61..=180
        let mut high_band = 0usize; // 181..=387

        for ep in 0..2000u64 {
            let st = reset(&cfg, ep + 1);
            assert!((15..=50).contains(&st.player_limit));
            assert!((15..=387).contains(&st.femme_limit));
            p_min = p_min.min(st.player_limit);
            p_max = p_max.max(st.player_limit);
            f_min = f_min.min(st.femme_limit);
            f_max = f_max.max(st.femme_limit);
            if st.femme_limit <= 60 {
                low_band += 1;
            } else if st.femme_limit <= 180 {
                mid_band += 1;
            } else {
                high_band += 1;
            }
        }
        assert_eq!(p_min, 15);
        assert_eq!(p_max, 50);
        assert!(f_min <= 16, "expected lower tail near 15, got {f_min}");
        assert!(f_max >= 370, "expected upper tail near 387, got {f_max}");
        // Verify log-uniform can hit exact inclusive endpoints on a tight range
        let mut rng_ep = RngState::seed_from_u64(42);
        let mut hit_lo = false;
        let mut hit_hi = false;
        for _ in 0..500 {
            let v = rng_ep.gen_log_uniform_i32_inclusive(15, 20);
            assert!((15..=20).contains(&v));
            hit_lo |= v == 15;
            hit_hi |= v == 20;
        }
        assert!(hit_lo && hit_hi);
        // Log-uniform over [15, 387]: ~43% low (15..=60), ~34% mid (61..=180), ~23% high (181..=387)
        assert!(low_band > 650, "expected balanced low band, got {low_band}");
        assert!(mid_band > 500, "expected balanced mid band, got {mid_band}");
        assert!(high_band > 300, "expected balanced high band, got {high_band}");

        // Determinism check for DR reset
        assert_eq!(reset(&cfg, 9999), reset(&cfg, 9999));

        // Validation rejects mismatched or inverted min/max
        let mut bad = cfg.clone();
        bad.match_rules.player_limit_min = 0;
        assert!(bad.validate().is_err());

        let mut bad2 = cfg.clone();
        bad2.match_rules.femme_limit_min = 200;
        bad2.match_rules.femme_limit_max = 100;
        assert!(bad2.validate().is_err());

        let mut bad3 = cfg.clone();
        bad3.match_rules.player_limit_min = -5;
        assert!(bad3.validate().is_err());

        // Real-game fixed asymmetric presets check
        let early = GameConfig::preset("early_battle").unwrap();
        assert_eq!((early.match_rules.player_limit, early.match_rules.femme_limit), (15, 15));
        let s_fin = GameConfig::preset("straight_final").unwrap();
        assert_eq!((s_fin.match_rules.player_limit, s_fin.match_rules.femme_limit), (34, 168));
        let h_fin = GameConfig::preset("strong_final").unwrap();
        assert_eq!((h_fin.match_rules.player_limit, h_fin.match_rules.femme_limit), (34, 252));
        let r99 = GameConfig::preset("showdown_r99").unwrap();
        assert_eq!((r99.match_rules.player_limit, r99.match_rules.femme_limit), (34, 387));

        // Showdown + reset_player_limit_each_round preserves episode's DR-sampled initial_player_limit
        let mut sd_dr = GameConfig::preset("stage4_99_showdowns").unwrap();
        sd_dr.match_rules.auto_skip_trivial_phases = false;
        sd_dr.match_rules.player_limit = 50;
        sd_dr.match_rules.player_limit_min = 20;
        sd_dr.match_rules.player_limit_max = 30;
        sd_dr.showdown.reset_player_limit_each_round = true;
        let mut st_sd = reset(&sd_dr, 77);
        let sampled = st_sd.initial_player_limit;
        assert!((20..=30).contains(&sampled));
        assert_eq!(st_sd.player_limit, sampled);
        // Simulate CoolOff reduction then winning Round 1 -> Round 2 restores `sampled`, not fixed 50
        st_sd.player_limit = sampled - 5;
        st_sd.phase = Phase::PickOneGlass;
        st_sd.femme_intox = st_sd.femme_limit - 1;
        st_sd.glasses[0].current_bottle = BottleKind::Water;
        st_sd.glasses[1].current_bottle = BottleKind::Hellquila;
        st_sd.glasses[2].current_bottle = BottleKind::Hellquila;
        step(&mut st_sd, &sd_dr, Action::PickGlass(0)).unwrap();
        assert_eq!(st_sd.phase, Phase::RoundTransition);
        assert_eq!(st_sd.player_limit, sampled);
        step(&mut st_sd, &sd_dr, Action::NextRound).unwrap();
        assert_eq!(st_sd.round, 2);
        assert_eq!(st_sd.player_limit, sampled);
    }

    #[test]
    fn verified_glass_cap_99_and_heaven_hell_replacement_rules() {
        let mut cfg = GameConfig::default();
        assert!(cfg.match_rules.cap_abv_after_rule_mult);
        assert!(cfg.match_rules.rule_mult_only_initial_glasses);
        assert!(cfg.match_rules.heaven_hell_resets_blessing);

        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.tricks.heaven_hell_skill_prob = [1.0, 1.0, 1.0, 1.0];

        let mut st = reset(&cfg, 123);
        st.phase = Phase::TrickPhase;
        st.player_intox = 47;
        st.player_limit = 50;
        st.femme_intox = 0;
        st.femme_limit = 387;
        st.active_femme_tricks = FemmeTrickSet::EMPTY;
        st.active_femme_tricks.insert(FemmeTrick::Triple);
        st.active_hand[TrickKind::Blessing.index()] = 3;
        st.active_hand[TrickKind::HeavenHell.index()] = 2;
        st.active_hand[TrickKind::PukeyKiss.index()] = 1;
        st.glasses = [
            GlassSlot {
                original_bottle: BottleKind::SataVodka,
                original_revealed: true,
                current_bottle: BottleKind::SataVodka,
                current_revealed: true,
                publicly_revealed: false,
                blessing_mult: 27,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Hellquila,
                original_revealed: false,
                current_bottle: BottleKind::Hellquila,
                current_revealed: false,
                publicly_revealed: false,
                blessing_mult: 12,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: true,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
        ];

        // 1. Initial glass under Triple (x3) + Blessing (x27) hard-caps at +99 (not 297).
        assert_eq!(
            effective_abv_for_slot(
                st.glasses[0].current_bottle,
                st.glasses[0].blessing_mult,
                st.glasses[0].rule_mult_applies,
                &st,
                &cfg,
            ),
            99
        );
        // Initial Water (-3) under Triple (x3) -> -9.
        assert_eq!(
            effective_abv_for_slot(
                st.glasses[2].current_bottle,
                st.glasses[2].blessing_mult,
                st.glasses[2].rule_mult_applies,
                &st,
                &cfg,
            ),
            -9
        );

        // 2. Heaven & Hell (HellSpirytus) on blessed glass 1 replaces the whole glass:
        //    resets blessing_mult to 1 and disables Triple -> +9 (not +27 or +99).
        step(&mut st, &cfg, Action::PlayHeavenHellSpirytus(1)).unwrap();
        assert_eq!(st.glasses[1].current_bottle, BottleKind::HellSpirytus);
        assert_eq!(st.glasses[1].blessing_mult, 1);
        assert!(!st.glasses[1].rule_mult_applies);
        assert_eq!(
            effective_abv_for_slot(
                st.glasses[1].current_bottle,
                st.glasses[1].blessing_mult,
                st.glasses[1].rule_mult_applies,
                &st,
                &cfg,
            ),
            9
        );
        // Casting Blessing Lv4 (x5) on replaced HellSpirytus -> 9 * 5 = +45 (Triple still excluded).
        step(&mut st, &cfg, Action::PlayBlessing(1)).unwrap();
        assert_eq!(st.glasses[1].blessing_mult, 5);
        assert_eq!(
            effective_abv_for_slot(
                st.glasses[1].current_bottle,
                st.glasses[1].blessing_mult,
                st.glasses[1].rule_mult_applies,
                &st,
                &cfg,
            ),
            45
        );
        // Casting Blessing Lv4 (x5) again -> 9 * 25 = 225 -> clamped to +99.
        step(&mut st, &cfg, Action::PlayBlessing(1)).unwrap();
        assert_eq!(
            effective_abv_for_slot(
                st.glasses[1].current_bottle,
                st.glasses[1].blessing_mult,
                st.glasses[1].rule_mult_applies,
                &st,
                &cfg,
            ),
            99
        );

        // 3. Heaven & Hell (Water) on glass 2 disables Triple -> -3 (not -9).
        step(&mut st, &cfg, Action::PlayHeavenHellWater(2)).unwrap();
        assert_eq!(st.glasses[2].current_bottle, BottleKind::Water);
        assert_eq!(st.glasses[2].blessing_mult, 1);
        assert!(!st.glasses[2].rule_mult_applies);
        assert_eq!(
            effective_abv_for_slot(
                st.glasses[2].current_bottle,
                st.glasses[2].blessing_mult,
                st.glasses[2].rule_mult_applies,
                &st,
                &cfg,
            ),
            -3
        );

        // 4. PukeyKiss (immediately transitions to PickOneGlass) + PickGlass(0) transfers +99.
        step(&mut st, &cfg, Action::PlayPukeyKiss).unwrap();
        assert_eq!(st.phase, Phase::PickOneGlass);
        step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st.last_turn_summary.kiss_transfer, 99);

        // 5. Legacy config toggles & preset override still work, and TOML without
        //    `rule_mult_only_initial_glasses` parses cleanly with default `true`.
        let mut legacy_cfg = cfg.clone();
        legacy_cfg.match_rules.cap_abv_after_rule_mult = false;
        legacy_cfg.match_rules.rule_mult_only_initial_glasses = false;
        legacy_cfg.match_rules.heaven_hell_resets_blessing = false;
        let mut st_leg = reset(&legacy_cfg, 124);
        st_leg.phase = Phase::TrickPhase;
        st_leg.player_intox = 47;
        st_leg.player_limit = 50;
        st_leg.active_femme_tricks = FemmeTrickSet::EMPTY;
        st_leg.active_femme_tricks.insert(FemmeTrick::Triple);
        st_leg.active_hand[TrickKind::HeavenHell.index()] = 1;
        st_leg.glasses[0] = GlassSlot {
            original_bottle: BottleKind::SataVodka,
            original_revealed: true,
            current_bottle: BottleKind::SataVodka,
            current_revealed: true,
            publicly_revealed: false,
            blessing_mult: 27,
            rule_mult_applies: true,
        };
        st_leg.glasses[1] = GlassSlot {
            original_bottle: BottleKind::Hellquila,
            original_revealed: false,
            current_bottle: BottleKind::Hellquila,
            current_revealed: false,
            publicly_revealed: false,
            blessing_mult: 3,
            rule_mult_applies: true,
        };
        assert_eq!(
            effective_abv_for_slot(
                st_leg.glasses[0].current_bottle,
                st_leg.glasses[0].blessing_mult,
                st_leg.glasses[0].rule_mult_applies,
                &st_leg,
                &legacy_cfg,
            ),
            297
        );
        step(&mut st_leg, &legacy_cfg, Action::PlayHeavenHellSpirytus(1)).unwrap();
        assert_eq!(st_leg.glasses[1].blessing_mult, 3);
        assert!(st_leg.glasses[1].rule_mult_applies);
        assert_eq!(
            effective_abv_for_slot(
                st_leg.glasses[1].current_bottle,
                st_leg.glasses[1].blessing_mult,
                st_leg.glasses[1].rule_mult_applies,
                &st_leg,
                &legacy_cfg,
            ),
            81 // 9 * 3 (blessing) * 3 (Triple)
        );

        let legacy_toml: String = DEFAULT_CONFIG_TOML
            .lines()
            .filter(|line| !line.trim_start().starts_with("rule_mult_only_initial_glasses"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n[presets.legacy_override.match_rules]\nrule_mult_only_initial_glasses = false\n";
        let parsed_default = GameConfig::from_toml_str(&legacy_toml, None).unwrap();
        assert!(parsed_default.match_rules.rule_mult_only_initial_glasses);
        let parsed_ov = GameConfig::from_toml_str(&legacy_toml, Some("legacy_override")).unwrap();
        assert!(!parsed_ov.match_rules.rule_mult_only_initial_glasses);

        // 6. Failed Heaven & Hell timing roll still replaces the glass (resets blessing & clears Triple).
        let mut fail_cfg = cfg.clone();
        fail_cfg.tricks.heaven_hell_skill_prob = [0.0; 4];
        let mut st_fail = reset(&fail_cfg, 125);
        st_fail.phase = Phase::TrickPhase;
        st_fail.player_intox = 20;
        st_fail.active_femme_tricks = FemmeTrickSet::EMPTY;
        st_fail.active_femme_tricks.insert(FemmeTrick::Triple);
        st_fail.active_hand[TrickKind::HeavenHell.index()] = 1;
        st_fail.glasses[0] = GlassSlot {
            original_bottle: BottleKind::Hellquila,
            original_revealed: false,
            current_bottle: BottleKind::Hellquila,
            current_revealed: false,
            publicly_revealed: false,
            blessing_mult: 9,
            rule_mult_applies: true,
        };
        step(&mut st_fail, &fail_cfg, Action::PlayHeavenHellSpirytus(0)).unwrap();
        assert_eq!(st_fail.glasses[0].current_bottle, BottleKind::Water);
        assert_eq!(st_fail.glasses[0].blessing_mult, 1);
        assert!(!st_fail.glasses[0].rule_mult_applies);
        assert_eq!(
            effective_abv_for_slot(
                st_fail.glasses[0].current_bottle,
                st_fail.glasses[0].blessing_mult,
                st_fail.glasses[0].rule_mult_applies,
                &st_fail,
                &fail_cfg,
            ),
            -3
        );

        // 7. Negative -99 clamping (water_blessable = true) and Astaquila > 99 clamping.
        let mut neg_cfg = cfg.clone();
        neg_cfg.match_rules.water_blessable = true;
        let mut st_neg = reset(&neg_cfg, 126);
        st_neg.active_femme_tricks = FemmeTrickSet::EMPTY;
        st_neg.active_femme_tricks.insert(FemmeTrick::Triple);
        st_neg.astaquila_abv = 150;
        assert_eq!(base_abv_for(BottleKind::Astaquila, &st_neg, &neg_cfg), 99);
        assert_eq!(
            effective_abv_for_slot(BottleKind::Astaquila, 3, true, &st_neg, &neg_cfg),
            99
        );
        assert_eq!(
            effective_abv_for_slot(BottleKind::Water, 20, true, &st_neg, &neg_cfg),
            -99
        );

        // 8. PublicHeuristic & Omniscient Femme AI prefer replaced HellSpirytus (+9)
        //    over initial Triple Hellquila (+15); Decree flips Water to +3 vs +9;
        //    FemmeBlessing compares player (+15) > femme (+9) cleanly.
        for mode in [FemmeAiMode::PublicHeuristic, FemmeAiMode::Omniscient] {
            let mut ai_cfg = cfg.clone();
            ai_cfg.femme.ai_mode = mode;
            ai_cfg.match_rules.auto_skip_trivial_phases = false;
            let mut st_ai = reset(&ai_cfg, 127);
            st_ai.phase = Phase::PickOneGlass;
            st_ai.player_limit = 50;
            st_ai.femme_limit = 100;
            st_ai.active_femme_tricks = FemmeTrickSet::EMPTY;
            st_ai.active_femme_tricks.insert(FemmeTrick::Triple);
            st_ai.active_femme_tricks.insert(FemmeTrick::FemmeBlessing);
            st_ai.offered_bottles = [BottleKind::Hellquila; 3];
            st_ai.glasses = [
                GlassSlot {
                    original_bottle: BottleKind::Hellquila,
                    original_revealed: true,
                    current_bottle: BottleKind::Hellquila,
                    current_revealed: true,
                    publicly_revealed: true,
                    blessing_mult: 1,
                    rule_mult_applies: true, // +15
                },
                GlassSlot {
                    original_bottle: BottleKind::Hellquila,
                    original_revealed: false,
                    current_bottle: BottleKind::HellSpirytus,
                    current_revealed: true,
                    publicly_revealed: true,
                    blessing_mult: 1,
                    rule_mult_applies: false, // +9
                },
                GlassSlot {
                    original_bottle: BottleKind::Hellquila,
                    original_revealed: true,
                    current_bottle: BottleKind::Hellquila,
                    current_revealed: true,
                    publicly_revealed: true,
                    blessing_mult: 1,
                    rule_mult_applies: true, // +15
                },
            ];
            step(&mut st_ai, &ai_cfg, Action::PickGlass(0)).unwrap();
            assert_eq!(st_ai.last_turn_summary.femme_glass_indices[0], 1);
            assert_eq!(st_ai.last_turn_summary.femme_delta, 9);
            assert_eq!(st_ai.last_turn_summary.player_delta, 15);
            // Player drank +15 > Femme +9 -> satisfies FemmeBlessing ("drink stronger than Femme"),
            // so NO -10 penalty!
            assert_eq!(st_ai.player_limit, 50);
            assert!(!st_ai.last_turn_summary.femme_blessing_penalized);

            // Conversely, if player drinks replaced HellSpirytus (+9) while Femme drinks initial
            // Triple Hellquila (+15), player (+9) < Femme (+15) -> triggers -10 penalty (50 -> 40)!
            let mut st_pen = reset(&ai_cfg, 129);
            st_pen.phase = Phase::PickOneGlass;
            st_pen.player_limit = 50;
            st_pen.femme_limit = 100;
            st_pen.active_femme_tricks = FemmeTrickSet::EMPTY;
            st_pen.active_femme_tricks.insert(FemmeTrick::Triple);
            st_pen.active_femme_tricks.insert(FemmeTrick::FemmeBlessing);
            st_pen.offered_bottles = [BottleKind::Hellquila; 3];
            st_pen.glasses = [
                GlassSlot {
                    original_bottle: BottleKind::Hellquila,
                    original_revealed: true,
                    current_bottle: BottleKind::HellSpirytus,
                    current_revealed: true,
                    publicly_revealed: true,
                    blessing_mult: 1,
                    rule_mult_applies: false, // +9
                },
                GlassSlot {
                    original_bottle: BottleKind::Hellquila,
                    original_revealed: true,
                    current_bottle: BottleKind::Hellquila,
                    current_revealed: true,
                    publicly_revealed: true,
                    blessing_mult: 1,
                    rule_mult_applies: true, // +15
                },
                GlassSlot {
                    original_bottle: BottleKind::Hellquila,
                    original_revealed: true,
                    current_bottle: BottleKind::Hellquila,
                    current_revealed: true,
                    publicly_revealed: true,
                    blessing_mult: 1,
                    rule_mult_applies: true, // +15
                },
            ];
            step(&mut st_pen, &ai_cfg, Action::PickGlass(0)).unwrap();
            assert_eq!(st_pen.last_turn_summary.player_delta, 9);
            assert_eq!(st_pen.last_turn_summary.femme_delta, 15);
            assert_eq!(st_pen.player_limit, 40);
            assert!(st_pen.last_turn_summary.femme_blessing_penalized);
        }

        // Decree + Triple + Heaven & Hell Water: Femme takes +3 (not +9).
        let mut dec_cfg = cfg.clone();
        dec_cfg.match_rules.auto_skip_trivial_phases = false;
        let mut st_dec = reset(&dec_cfg, 128);
        st_dec.phase = Phase::PickOneGlass;
        st_dec.femme_intox = 10;
        st_dec.femme_limit = 100;
        st_dec.active_femme_tricks = FemmeTrickSet::EMPTY;
        st_dec.active_femme_tricks.insert(FemmeTrick::Triple);
        st_dec.active_femme_tricks.insert(FemmeTrick::Decree);
        st_dec.glasses = [
            GlassSlot {
                original_bottle: BottleKind::Belphemide,
                original_revealed: true,
                current_bottle: BottleKind::Belphemide,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Hellquila,
                original_revealed: false,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false, // -3, under Decree -> +3 to Femme
            },
            GlassSlot {
                original_bottle: BottleKind::Hellquila,
                original_revealed: false,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false,
            },
        ];
        step(&mut st_dec, &dec_cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st_dec.last_turn_summary.femme_delta, 3);
    }

    #[test]
    fn verified_water_blessing_pukey_kiss_decree_and_economy_rules() {
        let mut cfg = GameConfig::default();
        assert!(cfg.match_rules.water_blessable);
        assert!(cfg.match_rules.decree_affects_pukey_kiss);
        assert!(cfg.match_rules.pukey_kiss_ends_trick_phase);
        assert!(!cfg.match_rules.resetting_shot_requires_other_card);
        assert!(cfg.economy.free_bottle_changes_reset_each_turn);
        assert_eq!(cfg.economy.bottle_change_cost, 20);
        assert_eq!(cfg.economy.bottle_change_cost_step, 20);
        assert_eq!(cfg.economy.femme_trick_change_cost, 200);
        assert_eq!(cfg.economy.trick_tax_cost, 100);
        assert_eq!(cfg.economy.discard_coin_reward, 20);
        assert!(cfg.drinks.hell_spirytus_draws_card);
        assert_eq!(cfg.tricks.bell_success_prob, [0.50, 0.70, 0.90, 1.0]);
        assert_eq!(cfg.tricks.resetting_check_prob, [0.0, 0.25, 0.50, 1.0]);
        assert_eq!(cfg.tricks.bad_buzz_delta, 1);

        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.femme.tricks_enabled = false;

        // 1. Water (-3) x Blessing Lv3 (x4) = -12 player heal, and under Decree +12 Femme damage.
        let mut st = reset(&cfg, 301);
        st.phase = Phase::TrickPhase;
        st.player_intox = 35; // Blessing Lv3 (req 34 -> x4)
        st.player_limit = 50;
        st.femme_intox = 10;
        st.femme_limit = 100;
        st.active_femme_tricks = FemmeTrickSet::EMPTY;
        st.active_femme_tricks.insert(FemmeTrick::Decree);
        st.active_hand[TrickKind::Blessing.index()] = 2;
        st.glasses = [
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: true,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false,
            },
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: true,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false,
            },
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: true,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false,
            },
        ];
        // Water is blessable even when revealed!
        assert!(action_mask(&st, &cfg)[Action::PlayBlessing(0).to_id()]);
        step(&mut st, &cfg, Action::PlayBlessing(0)).unwrap();
        step(&mut st, &cfg, Action::PlayBlessing(1)).unwrap();
        st.glasses[2].blessing_mult = 4;
        assert_eq!(
            effective_abv_for_slot(BottleKind::Water, 4, false, &st, &cfg),
            -12
        );
        step(&mut st, &cfg, Action::EndTrickPhase).unwrap();
        step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st.last_turn_summary.player_delta, -12);
        assert_eq!(st.player_intox, 23);
        // Under Decree, Femme drinking -12 Water takes +12 damage (10 -> 22)!
        assert_eq!(st.last_turn_summary.femme_delta, 12);
        assert_eq!(st.femme_intox, 22);

        // 2. Pukey Kiss under Decree counts as Femme drinking and reduces Femme's intox!
        let mut st_pk = reset(&cfg, 302);
        st_pk.phase = Phase::TrickPhase;
        st_pk.player_intox = 48;
        st_pk.player_limit = 50;
        st_pk.femme_intox = 30;
        st_pk.femme_limit = 100;
        st_pk.active_femme_tricks = FemmeTrickSet::EMPTY;
        st_pk.active_femme_tricks.insert(FemmeTrick::Decree);
        st_pk.active_hand[TrickKind::PukeyKiss.index()] = 1;
        st_pk.glasses = [
            GlassSlot {
                original_bottle: BottleKind::HellSpirytus,
                original_revealed: true,
                current_bottle: BottleKind::HellSpirytus,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 2, // +18
                rule_mult_applies: false,
            },
            GlassSlot {
                original_bottle: BottleKind::Belphemide,
                original_revealed: true,
                current_bottle: BottleKind::Belphemide,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1, // +1, under Decree -> -1 to Femme
                rule_mult_applies: false,
            },
            GlassSlot {
                original_bottle: BottleKind::Belphemide,
                original_revealed: true,
                current_bottle: BottleKind::Belphemide,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false,
            },
        ];
        let mut st_pk_clamp = st_pk;
        st_pk_clamp.femme_intox = 10;
        let mut st_pk_legacy = st_pk;
        st_pk_legacy.femme_intox = 10;

        step(&mut st_pk, &cfg, Action::PlayPukeyKiss).unwrap();
        assert_eq!(st_pk.phase, Phase::PickOneGlass);
        step(&mut st_pk, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st_pk.last_turn_summary.kiss_transfer, 18);
        // Femme took -1 (Belphemide under Decree) - 18 (Pukey Kiss inverted by Decree) = -19!
        assert_eq!(st_pk.last_turn_summary.femme_delta, -19);
        assert_eq!(st_pk.femme_intox, 11); // 30 - 19

        // Clamping to 0 when Decree + Pukey Kiss drops femme_intox below 0:
        step(&mut st_pk_clamp, &cfg, Action::PlayPukeyKiss).unwrap();
        step(&mut st_pk_clamp, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st_pk_clamp.last_turn_summary.femme_delta, -19);
        assert_eq!(st_pk_clamp.femme_intox, 0);

        // Legacy toggle `decree_affects_pukey_kiss = false` still adds +18 under Decree:
        let mut legacy_pk_cfg = cfg.clone();
        legacy_pk_cfg.match_rules.decree_affects_pukey_kiss = false;
        step(&mut st_pk_legacy, &legacy_pk_cfg, Action::PlayPukeyKiss).unwrap();
        step(&mut st_pk_legacy, &legacy_pk_cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st_pk_legacy.last_turn_summary.kiss_transfer, 18);
        assert_eq!(st_pk_legacy.last_turn_summary.femme_delta, 17);
        assert_eq!(st_pk_legacy.femme_intox, 27);

        // 2b. HellSpirytus draws from {Check, TwoHand, CoolOff} (same pool as Hellquila).
        let mut st_hs = reset(&cfg, 305);
        st_hs.phase = Phase::PickOneGlass;
        st_hs.player_limit = 50;
        st_hs.femme_limit = 100;
        st_hs.active_hand = [0; NUM_TRICKS];
        st_hs.glasses = [
            GlassSlot {
                original_bottle: BottleKind::HellSpirytus,
                original_revealed: true,
                current_bottle: BottleKind::HellSpirytus,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false,
            },
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: true,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false,
            },
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: true,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: false,
            },
        ];
        step(&mut st_hs, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st_hs.total_active_hand(), 1);
        let basic_draws = st_hs.active_hand[TrickKind::Check.index()]
            + st_hs.active_hand[TrickKind::TwoHand.index()]
            + st_hs.active_hand[TrickKind::CoolOff.index()];
        assert_eq!(basic_draws, 1);

        // 2c. Hellmoth (+1) is in default pool, draws from {Check, TwoHand, CoolOff}, and is excluded by SuddenDeath.
        assert_eq!(cfg.drinks.hellmoth, 1);
        assert!(cfg.drinks.drink_weights[BottleKind::Hellmoth.index()] > 0.0);
        let mut st_hm = reset(&cfg, 306);
        st_hm.phase = Phase::PickOneGlass;
        st_hm.player_limit = 50;
        st_hm.femme_limit = 100;
        st_hm.active_hand = [0; NUM_TRICKS];
        st_hm.glasses = [
            GlassSlot {
                original_bottle: BottleKind::Hellmoth,
                original_revealed: true,
                current_bottle: BottleKind::Hellmoth,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: true,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: true,
                current_bottle: BottleKind::Water,
                current_revealed: true,
                publicly_revealed: true,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
        ];
        step(&mut st_hm, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st_hm.last_turn_summary.player_delta, 1);
        assert_eq!(st_hm.total_active_hand(), 1);
        let hm_basic = st_hm.active_hand[TrickKind::Check.index()]
            + st_hm.active_hand[TrickKind::TwoHand.index()]
            + st_hm.active_hand[TrickKind::CoolOff.index()];
        assert_eq!(hm_basic, 1);

        // SuddenDeath excludes Hellmoth (+1 < 5).
        for seed in 0..30u64 {
            let mut st_sd = reset(&cfg, 400 + seed);
            st_sd.phase = Phase::FemmeTrickDecision;
            st_sd.proposed_femme_tricks = FemmeTrickSet::EMPTY;
            st_sd.proposed_femme_tricks.insert(FemmeTrick::SuddenDeath);
            step(&mut st_sd, &cfg, Action::AcceptFemmeTrick).unwrap();
            assert!(!st_sd.offered_bottles.contains(&BottleKind::Hellmoth));
        }

        // 3. Resetting Shot is legal solo and consumes itself cleanly.
        let mut st_rs = reset(&cfg, 303);
        st_rs.phase = Phase::TrickPhase;
        st_rs.player_intox = 5; // Resetting Lv1 (req 2, 0% check bonus)
        st_rs.active_hand = [0; NUM_TRICKS];
        st_rs.active_hand[TrickKind::ResettingShot.index()] = 1;
        assert!(action_mask(&st_rs, &cfg)[Action::PlayResettingShot.to_id()]);
        step(&mut st_rs, &cfg, Action::PlayResettingShot).unwrap();
        assert_eq!(st_rs.total_active_hand(), 0);

        // 4. Per-turn free bottle reroll reset & escalating paid cost (0 -> 20 -> 40, next turn -> 0).
        let mut st_ec = reset(&cfg, 304);
        st_ec.coins = 100;
        assert_eq!(st_ec.phase, Phase::BottleDecision);
        assert_eq!(st_ec.current_bottle_change_cost(&cfg), 0);
        step(&mut st_ec, &cfg, Action::ChangeBottles).unwrap(); // free
        assert_eq!(st_ec.coins, 100);
        assert_eq!(st_ec.current_bottle_change_cost(&cfg), 20);
        step(&mut st_ec, &cfg, Action::ChangeBottles).unwrap(); // -20
        assert_eq!(st_ec.coins, 80);
        assert_eq!(st_ec.current_bottle_change_cost(&cfg), 40);
        step(&mut st_ec, &cfg, Action::ChangeBottles).unwrap(); // -40
        assert_eq!(st_ec.coins, 40);
        assert_eq!(st_ec.current_bottle_change_cost(&cfg), 60);
        // Complete turn -> next turn resets free bottle change & paid escalation!
        step(&mut st_ec, &cfg, Action::AcceptBottles).unwrap();
        step(&mut st_ec, &cfg, Action::EndTrickPhase).unwrap();
        step(&mut st_ec, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st_ec.phase, Phase::BottleDecision);
        assert_eq!(st_ec.free_bottle_changes_left, 1);
        assert_eq!(st_ec.current_bottle_change_cost(&cfg), 0);

        // 5. Legacy TOML without newly added optional fields parses cleanly with verified defaults.
        let legacy_toml: String = DEFAULT_CONFIG_TOML
            .lines()
            .filter(|line| {
                let t = line.trim_start();
                !t.starts_with("free_bottle_changes_reset_each_turn")
                    && !t.starts_with("blessing_reveals_glass")
                    && !t.starts_with("permanent_limit_loss_penalty")
                    && !t.starts_with("reset_femme_blessing_limit_each_round")
                    && !t.starts_with("start_round_min")
                    && !t.starts_with("start_round_max")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let parsed = GameConfig::from_toml_str(&legacy_toml, None).unwrap();
        assert!(parsed.economy.free_bottle_changes_reset_each_turn);
        assert!(parsed.match_rules.blessing_reveals_glass);
        assert_eq!(parsed.rewards.permanent_limit_loss_penalty, 0.0);
        assert!(parsed.showdown.reset_femme_blessing_limit_each_round);
        assert_eq!((parsed.showdown.start_round_min, parsed.showdown.start_round_max), (0, 0));

        // Preset override coverage for newly added fields
        let custom_toml = format!(
            "{DEFAULT_CONFIG_TOML}\n\
             [presets.test_new_overrides.match_rules]\n\
             blessing_reveals_glass = false\n\
             [presets.test_new_overrides.rewards]\n\
             permanent_limit_loss_penalty = -0.05\n\
             [presets.test_new_overrides.showdown]\n\
             enabled = true\n\
             reset_femme_blessing_limit_each_round = false\n\
             start_round_min = 40\n\
             start_round_max = 60\n"
        );
        let ov = GameConfig::from_toml_str(&custom_toml, Some("test_new_overrides")).unwrap();
        assert!(!ov.match_rules.blessing_reveals_glass);
        assert!((ov.rewards.permanent_limit_loss_penalty - (-0.05)).abs() < 1e-6);
        assert!(!ov.showdown.reset_femme_blessing_limit_each_round);
        assert_eq!((ov.showdown.start_round_min, ov.showdown.start_round_max), (40, 60));

        // 6. Demon's Blessing on an unrevealed glass reveals its bottle & multiplied ABV,
        //    updating `unrevealed_pool`, without retroactively revealing a Heaven & Hell original.
        assert!(cfg.match_rules.blessing_reveals_glass);
        let mut st_br = reset(&cfg, 307);
        st_br.phase = Phase::TrickPhase;
        st_br.player_intox = 25; // Blessing Lv2 (x3)
        st_br.player_limit = 50;
        st_br.active_hand[TrickKind::Blessing.index()] = 2;
        st_br.active_hand[TrickKind::HeavenHell.index()] = 1;
        st_br.offered_bottles = [
            BottleKind::Hellquila,
            BottleKind::Hellmoth,
            BottleKind::Asmolet,
        ];
        st_br.glasses = [
            GlassSlot {
                original_bottle: BottleKind::Hellquila,
                original_revealed: false,
                current_bottle: BottleKind::Hellquila,
                current_revealed: false,
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Hellmoth,
                original_revealed: false,
                current_bottle: BottleKind::Hellmoth,
                current_revealed: false,
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Asmolet,
                original_revealed: false,
                current_bottle: BottleKind::Asmolet,
                current_revealed: false,
                publicly_revealed: false,
                blessing_mult: 1,
                rule_mult_applies: true,
            },
        ];
        // Bless unrevealed G0 -> reveals both current & original, removes Hellquila from unrevealed_pool,
        // masks off PlayCheck(0), while keeping `publicly_revealed = false`.
        st_br.active_hand[TrickKind::Check.index()] = 1;
        step(&mut st_br, &cfg, Action::PlayBlessing(0)).unwrap();
        assert!(st_br.glasses[0].current_revealed);
        assert!(st_br.glasses[0].original_revealed);
        assert!(!st_br.glasses[0].publicly_revealed);
        assert_eq!(st_br.glasses[0].blessing_mult, 3);
        let mask_after_bless = action_mask(&st_br, &cfg);
        assert!(!mask_after_bless[Action::PlayCheck(0).to_id()]);
        assert!(mask_after_bless[Action::PlayCheck(1).to_id()]);
        let pool_after = unrevealed_pool(&st_br);
        assert_eq!(pool_after[BottleKind::Hellquila.index()], 0);
        assert_eq!(pool_after[BottleKind::Hellmoth.index()], 1);
        assert_eq!(pool_after[BottleKind::Asmolet.index()], 1);

        // Reverse order: Heaven & Hell overwriting already-blessed G0 preserves `original_revealed = true`
        // in `unrevealed_pool` while flipping `publicly_revealed = true` and `rule_mult_applies = false`.
        st_br.active_hand[TrickKind::HeavenHell.index()] = 2;
        step(&mut st_br, &cfg, Action::PlayHeavenHellWater(0)).unwrap();
        assert!(st_br.glasses[0].original_revealed);
        assert!(st_br.glasses[0].current_revealed);
        assert!(st_br.glasses[0].publicly_revealed);
        assert!(!st_br.glasses[0].rule_mult_applies);
        assert_eq!(st_br.glasses[0].blessing_mult, 1);
        assert_eq!(unrevealed_pool(&st_br)[BottleKind::Hellquila.index()], 0);

        // Replace unrevealed G1 via Heaven & Hell, then Bless G1 -> must NOT reveal vanished original_bottle!
        step(&mut st_br, &cfg, Action::PlayHeavenHellSpirytus(1)).unwrap();
        assert!(st_br.glasses[1].current_revealed);
        assert!(!st_br.glasses[1].original_revealed);
        step(&mut st_br, &cfg, Action::PlayBlessing(1)).unwrap();
        assert!(!st_br.glasses[1].original_revealed);
        assert_eq!(st_br.glasses[1].blessing_mult, 3);

        // Legacy toggle `blessing_reveals_glass = false` keeps unrevealed glass hidden.
        let mut no_rev_cfg = cfg.clone();
        no_rev_cfg.match_rules.blessing_reveals_glass = false;
        st_br.active_hand[TrickKind::Blessing.index()] = 1;
        step(&mut st_br, &no_rev_cfg, Action::PlayBlessing(2)).unwrap();
        assert!(!st_br.glasses[2].current_revealed);
        assert!(!st_br.glasses[2].original_revealed);
    }

    #[test]
    fn showdown_femme_blessing_resets_each_round_while_cooloff_persists() {
        let mut cfg = GameConfig::preset("stage4_99_showdowns").unwrap();
        cfg.match_rules.auto_skip_trivial_phases = false;
        assert!(!cfg.showdown.reset_player_limit_each_round);
        assert!(cfg.showdown.reset_femme_blessing_limit_each_round);

        let mut st = reset(&cfg, 999);
        assert_eq!(st.player_limit, 50);
        assert_eq!(st.permanent_player_limit, 50);

        // 1) Play CoolOff at Lv2 (intox=15 -> req=13 -> limit_pen=2): both limits drop 50 -> 48
        st.phase = Phase::TrickPhase;
        st.player_intox = 15;
        st.active_hand[TrickKind::CoolOff.index()] = 1;
        step(&mut st, &cfg, Action::PlayCoolOff).unwrap();
        assert_eq!(st.player_limit, 48);
        assert_eq!(st.permanent_player_limit, 48);

        // 2) Trigger FemmeBlessing failure (-10): player_limit drops 48 -> 38, permanent stays 48
        st.phase = Phase::PickOneGlass;
        st.active_femme_tricks.insert(FemmeTrick::FemmeBlessing);
        st.player_intox = 0;
        st.femme_intox = 0;
        st.glasses[0].current_bottle = BottleKind::Water; // -3
        st.glasses[1].current_bottle = BottleKind::Hellquila; // +5
        st.glasses[2].current_bottle = BottleKind::Hellquila; // +5
        step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st.player_limit, 38);
        assert_eq!(st.permanent_player_limit, 48);

        // 3) Win Round 1 -> RoundTransition restores player_limit to permanent (48), NOT 50 or 38!
        st.phase = Phase::PickOneGlass;
        st.active_femme_tricks.clear();
        st.femme_intox = st.femme_limit - 1;
        st.glasses[0].current_bottle = BottleKind::Water;
        st.glasses[1].current_bottle = BottleKind::Hellquila;
        st.glasses[2].current_bottle = BottleKind::Hellquila;
        step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert_eq!(st.phase, Phase::RoundTransition);
        assert_eq!(st.player_limit, 48);
        assert_eq!(st.permanent_player_limit, 48);
        step(&mut st, &cfg, Action::NextRound).unwrap();
        assert_eq!(st.round, 2);
        assert_eq!(st.player_limit, 48);
        assert_eq!(st.permanent_player_limit, 48);

        // 4) If FemmeBlessing drops round player_limit to 0 while permanent > 0 & lives > 0,
        //    player consumes a candle and retries the round with player_limit restored to permanent!
        let lives_before = st.lives;
        st.player_limit = 8; // e.g., after prior FemmeBlessing stacks within the round
        st.permanent_player_limit = 48;
        st.player_intox = 0;
        st.femme_intox = 0;
        st.phase = Phase::PickOneGlass;
        st.active_femme_tricks.insert(FemmeTrick::FemmeBlessing);
        st.glasses[0].current_bottle = BottleKind::Water;
        st.glasses[1].current_bottle = BottleKind::Hellquila;
        st.glasses[2].current_bottle = BottleKind::Hellquila;
        step(&mut st, &cfg, Action::PickGlass(0)).unwrap();
        assert_ne!(st.phase, Phase::Terminal);
        assert_eq!(st.lives, lives_before - 1);
        assert_eq!(st.round, 2);
        assert_eq!(st.player_limit, 48);
        assert_eq!(st.permanent_player_limit, 48);

        // 5) Optional permanent_limit_loss_penalty & start_round_min/max curriculum knobs
        let mut shaped = GameConfig::preset("stage4_99_showdowns").unwrap();
        shaped.match_rules.auto_skip_trivial_phases = false;
        shaped.rewards.permanent_limit_loss_penalty = -0.08;
        shaped.showdown.start_round_min = 50;
        shaped.showdown.start_round_max = 75;
        shaped.validate().unwrap();
        let mut st_s = reset(&shaped, 123);
        assert!((50..=75).contains(&st_s.round));
        assert_eq!(st_s.femme_limit, shaped.showdown.femme_limit_for_round(st_s.round));
        st_s.phase = Phase::TrickPhase;
        st_s.player_intox = 15; // CoolOff Lv2 -> -2 perm limit
        st_s.active_hand[TrickKind::CoolOff.index()] = 1;
        let res = step(&mut st_s, &shaped, Action::PlayCoolOff).unwrap();
        let expected_rew = shaped.rewards.optional_action_penalty + 2.0 * (-0.08);
        assert!((res.reward - expected_rew).abs() < 1e-6);

        // 6) Simultaneous Draw (true, true) + FemmeBlessing collapse in 99 Showdowns:
        //    retries same round WITHOUT losing a candle and restores permanent_player_limit!
        let mut st_draw = reset(&cfg, 1001);
        st_draw.lives = 2;
        st_draw.round = 3;
        st_draw.player_limit = 8;
        st_draw.permanent_player_limit = 48;
        st_draw.player_intox = 0;
        st_draw.femme_intox = st_draw.femme_limit - 1;
        st_draw.phase = Phase::PickOneGlass;
        st_draw.active_femme_tricks.insert(FemmeTrick::FemmeBlessing);
        st_draw.glasses[0].current_bottle = BottleKind::Water; // -3
        st_draw.glasses[1].current_bottle = BottleKind::Hellquila; // +5 -> kills Femme
        st_draw.glasses[2].current_bottle = BottleKind::Hellquila; // +5
        step(&mut st_draw, &cfg, Action::PickGlass(0)).unwrap();
        assert_ne!(st_draw.phase, Phase::Terminal);
        assert_eq!(st_draw.lives, 2); // candle preserved on draw
        assert_eq!(st_draw.round, 3);
        assert_eq!(st_draw.player_limit, 48);
        assert_eq!(st_draw.permanent_player_limit, 48);

        // 7) PlayCoolOff at player_limit <= limit_pen in 99 Showdowns (lives > 0):
        //    (a) transient collapse (player_limit=3, permanent=43) -> spends 1 candle, restores 40
        let mut st_co_tr = reset(&shaped, 1002);
        st_co_tr.lives = 2;
        st_co_tr.round = 5;
        st_co_tr.player_limit = 3;
        st_co_tr.permanent_player_limit = 43;
        st_co_tr.player_intox = 2; // CoolOff Lv1 -> -3
        st_co_tr.phase = Phase::TrickPhase;
        st_co_tr.active_hand[TrickKind::CoolOff.index()] = 1;
        step(&mut st_co_tr, &shaped, Action::PlayCoolOff).unwrap();
        assert_ne!(st_co_tr.phase, Phase::Terminal);
        assert_eq!(st_co_tr.lives, 1);
        assert_eq!(st_co_tr.round, 5);
        assert_eq!(st_co_tr.player_limit, 40);
        assert_eq!(st_co_tr.permanent_player_limit, 40);

        //    (b) permanent collapse (player_limit=2, permanent=2) -> instant Outcome::Loss despite lives=2,
        //        and permanent_limit_loss_penalty charges only clamped perm_lost = 2 (not 3)!
        let mut st_co_perm = reset(&shaped, 1003);
        st_co_perm.lives = 2;
        st_co_perm.player_limit = 2;
        st_co_perm.permanent_player_limit = 2;
        st_co_perm.player_intox = 2; // CoolOff Lv1 -> -3 clamped to -2
        st_co_perm.phase = Phase::TrickPhase;
        st_co_perm.active_hand[TrickKind::CoolOff.index()] = 1;
        let res_perm = step(&mut st_co_perm, &shaped, Action::PlayCoolOff).unwrap();
        assert_eq!(st_co_perm.phase, Phase::Terminal);
        assert_eq!(st_co_perm.outcome, Outcome::Loss);
        assert_eq!(st_co_perm.permanent_player_limit, 0);
        let expected_loss_rew =
            shaped.rewards.optional_action_penalty + 2.0 * (-0.08) + shaped.rewards.loss;
        assert!((res_perm.reward - expected_loss_rew).abs() < 1e-6);

        //    (c) reset_player_limit_each_round = true: CoolOff does not reduce permanent_player_limit or charge penalty
        let mut cfg_reset_all = shaped.clone();
        cfg_reset_all.showdown.reset_player_limit_each_round = true;
        let mut st_ra = reset(&cfg_reset_all, 1004);
        st_ra.phase = Phase::TrickPhase;
        st_ra.player_intox = 15;
        st_ra.active_hand[TrickKind::CoolOff.index()] = 1;
        let res_ra = step(&mut st_ra, &cfg_reset_all, Action::PlayCoolOff).unwrap();
        assert_eq!(st_ra.player_limit, 48);
        assert_eq!(st_ra.permanent_player_limit, 50);
        assert!((res_ra.reward - cfg_reset_all.rewards.optional_action_penalty).abs() < 1e-6);

        //    (d) reset_femme_blessing_limit_each_round = false: FemmeBlessing also reduces permanent_player_limit
        let mut cfg_persist_fb = cfg.clone();
        cfg_persist_fb.showdown.reset_femme_blessing_limit_each_round = false;
        let mut st_pfb = reset(&cfg_persist_fb, 1005);
        st_pfb.phase = Phase::PickOneGlass;
        st_pfb.active_femme_tricks.insert(FemmeTrick::FemmeBlessing);
        st_pfb.glasses[0].current_bottle = BottleKind::Water;
        st_pfb.glasses[1].current_bottle = BottleKind::Hellquila;
        st_pfb.glasses[2].current_bottle = BottleKind::Hellquila;
        step(&mut st_pfb, &cfg_persist_fb, Action::PickGlass(0)).unwrap();
        assert_eq!(st_pfb.player_limit, 40);
        assert_eq!(st_pfb.permanent_player_limit, 40);

        // 8) Validation guards & start_round edge cases (99..=99 direct win, non-showdown zero RNG drift)
        for (lo, hi) in [(0, 10), (10, 0), (80, 50), (1, 100)] {
            let mut bad = cfg.clone();
            bad.showdown.start_round_min = lo;
            bad.showdown.start_round_max = hi;
            assert!(bad.validate().is_err(), "expected validation error for ({lo}, {hi})");
        }
        let mut bad_pen = cfg.clone();
        bad_pen.rewards.permanent_limit_loss_penalty = 0.05;
        assert!(bad_pen.validate().is_err());

        // Boundary 99..=99 terminates directly with Outcome::Win without RoundTransition
        let mut cfg_r99 = cfg.clone();
        cfg_r99.showdown.start_round_min = 99;
        cfg_r99.showdown.start_round_max = 99;
        cfg_r99.validate().unwrap();
        let mut st_r99 = reset(&cfg_r99, 1006);
        assert_eq!(st_r99.round, 99);
        assert_eq!(st_r99.femme_limit, cfg_r99.showdown.femme_limit_end);
        st_r99.phase = Phase::PickOneGlass;
        st_r99.femme_intox = st_r99.femme_limit - 1;
        st_r99.glasses[0].current_bottle = BottleKind::Water;
        st_r99.glasses[1].current_bottle = BottleKind::Hellquila;
        st_r99.glasses[2].current_bottle = BottleKind::Hellquila;
        step(&mut st_r99, &cfg_r99, Action::PickGlass(0)).unwrap();
        assert_eq!(st_r99.phase, Phase::Terminal);
        assert_eq!(st_r99.outcome, Outcome::Win);

        // Non-showdown preset ignores start_round range with zero RNG drift
        let cfg_1v1_a = GameConfig::preset("stage3_full_battle").unwrap();
        let mut cfg_1v1_b = cfg_1v1_a.clone();
        cfg_1v1_b.showdown.start_round_min = 50;
        cfg_1v1_b.showdown.start_round_max = 75;
        cfg_1v1_b.validate().unwrap();
        assert_eq!(reset(&cfg_1v1_a, 777), reset(&cfg_1v1_b, 777));
    }
}
