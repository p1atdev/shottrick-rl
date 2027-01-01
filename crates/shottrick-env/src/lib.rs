//! `shottrick-env`: RL observation encoder and parallel zero-allocation `VecEnv` for PGST.

pub mod obs;
pub mod public_state;
pub mod vec_env;

pub use obs::{OBS_DIM, encode_observation};
pub use public_state::{
    EncodedPublicState, GlassSummary, PublicGlass, PublicState, PublicStateSummary,
    encode_public_state,
};
pub use shottrick_core;
pub use vec_env::{StepBatchOut, VecEnv};

#[cfg(test)]
mod tests {
    use super::*;
    use shottrick_core::{
        Action, BottleKind, FemmeTrick, GameConfig, NUM_ACTIONS, Outcome, PRESET_NAMES, Phase,
        RngState, TrickKind, action_mask, reset, step,
    };

    fn pick_legal(mask: &[bool], rng: &mut RngState) -> usize {
        let mut buf = [0usize; NUM_ACTIONS];
        let mut n = 0usize;
        for (id, &ok) in mask.iter().enumerate() {
            if ok {
                buf[n] = id;
                n += 1;
            }
        }
        assert!(n > 0, "mask must have at least one legal action");
        buf[rng.gen_range_usize(n)]
    }

    #[test]
    fn observations_are_always_finite_across_all_presets() {
        let mut actor_rng = RngState::seed_from_u64(0x1234_5678);
        for &preset in PRESET_NAMES {
            let cfg = GameConfig::preset(preset).unwrap();
            let num_envs = 16;
            let mut env = VecEnv::new(cfg, num_envs, 42, true).unwrap();
            let mut obs = vec![0.0f32; num_envs * OBS_DIM];
            let mut masks = vec![false; num_envs * NUM_ACTIONS];
            let mut rewards = vec![0.0f32; num_envs];
            let mut terminated = vec![false; num_envs];
            let mut truncated = vec![false; num_envs];
            let mut final_obs = vec![0.0f32; num_envs * OBS_DIM];
            let mut has_final_obs = vec![false; num_envs];
            let mut ep_returns = vec![0.0f32; num_envs];
            let mut ep_lengths = vec![0u32; num_envs];
            let mut ep_outcomes = vec![0u8; num_envs];
            let mut ep_overkills = vec![false; num_envs];
            let mut ep_coins = vec![0i32; num_envs];
            let mut ep_rounds = vec![0u16; num_envs];

            env.reset_all_into(Some(42), &mut obs, &mut masks).unwrap();
            assert!(obs.iter().all(|v| v.is_finite()));

            let mut actions = vec![0usize; num_envs];
            for _ in 0..300 {
                for i in 0..num_envs {
                    actions[i] = pick_legal(
                        &masks[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                        &mut actor_rng,
                    );
                }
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
                env.step_batch_into(&actions, &mut out).unwrap();
                assert!(obs.iter().all(|v| v.is_finite()));
                assert!(rewards.iter().all(|v| v.is_finite()));
                for i in 0..num_envs {
                    if has_final_obs[i] {
                        assert!(final_obs[i * OBS_DIM..(i + 1) * OBS_DIM]
                            .iter()
                            .all(|v| v.is_finite()));
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_and_single_thread_vec_env_are_bit_identical() {
        let cfg = GameConfig::preset("stage3_full_battle").unwrap();
        let num_envs = 128;

        let mut env_par = VecEnv::new(cfg.clone(), num_envs, 999, true).unwrap();
        env_par.set_parallel_threshold(1); // Force Rayon parallel

        let mut env_seq = VecEnv::new(cfg, num_envs, 999, true).unwrap();
        env_seq.set_parallel_threshold(usize::MAX); // Force sequential

        let mut obs_p = vec![0.0f32; num_envs * OBS_DIM];
        let mut mask_p = vec![false; num_envs * NUM_ACTIONS];
        let mut obs_s = vec![0.0f32; num_envs * OBS_DIM];
        let mut mask_s = vec![false; num_envs * NUM_ACTIONS];

        env_par
            .reset_all_into(Some(999), &mut obs_p, &mut mask_p)
            .unwrap();
        env_seq
            .reset_all_into(Some(999), &mut obs_s, &mut mask_s)
            .unwrap();
        assert_eq!(obs_p, obs_s);
        assert_eq!(mask_p, mask_s);

        let mut rew_p = vec![0.0f32; num_envs];
        let mut term_p = vec![false; num_envs];
        let mut trunc_p = vec![false; num_envs];
        let mut fobs_p = vec![0.0f32; num_envs * OBS_DIM];
        let mut hfobs_p = vec![false; num_envs];
        let mut eret_p = vec![0.0f32; num_envs];
        let mut elen_p = vec![0u32; num_envs];
        let mut eout_p = vec![0u8; num_envs];
        let mut eok_p = vec![false; num_envs];
        let mut ecoin_p = vec![0i32; num_envs];
        let mut eround_p = vec![0u16; num_envs];

        let mut rew_s = vec![0.0f32; num_envs];
        let mut term_s = vec![false; num_envs];
        let mut trunc_s = vec![false; num_envs];
        let mut fobs_s = vec![0.0f32; num_envs * OBS_DIM];
        let mut hfobs_s = vec![false; num_envs];
        let mut eret_s = vec![0.0f32; num_envs];
        let mut elen_s = vec![0u32; num_envs];
        let mut eout_s = vec![0u8; num_envs];
        let mut eok_s = vec![false; num_envs];
        let mut ecoin_s = vec![0i32; num_envs];
        let mut eround_s = vec![0u16; num_envs];

        let mut rng = RngState::seed_from_u64(7777);
        let mut actions = vec![0usize; num_envs];

        for _ in 0..100 {
            for i in 0..num_envs {
                actions[i] =
                    pick_legal(&mask_s[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS], &mut rng);
            }
            env_par
                .step_batch_into(
                    &actions,
                    &mut StepBatchOut {
                        obs: &mut obs_p,
                        action_masks: &mut mask_p,
                        rewards: &mut rew_p,
                        terminated: &mut term_p,
                        truncated: &mut trunc_p,
                        final_obs: &mut fobs_p,
                        has_final_obs: &mut hfobs_p,
                        ep_returns: &mut eret_p,
                        ep_lengths: &mut elen_p,
                        ep_outcomes: &mut eout_p,
                        ep_overkills: &mut eok_p,
                        ep_coins: &mut ecoin_p,
                        ep_rounds: &mut eround_p,
                    },
                )
                .unwrap();
            env_seq
                .step_batch_into(
                    &actions,
                    &mut StepBatchOut {
                        obs: &mut obs_s,
                        action_masks: &mut mask_s,
                        rewards: &mut rew_s,
                        terminated: &mut term_s,
                        truncated: &mut trunc_s,
                        final_obs: &mut fobs_s,
                        has_final_obs: &mut hfobs_s,
                        ep_returns: &mut eret_s,
                        ep_lengths: &mut elen_s,
                        ep_outcomes: &mut eout_s,
                        ep_overkills: &mut eok_s,
                        ep_coins: &mut ecoin_s,
                        ep_rounds: &mut eround_s,
                    },
                )
                .unwrap();

            assert_eq!(obs_p, obs_s);
            assert_eq!(mask_p, mask_s);
            assert_eq!(rew_p, rew_s);
            assert_eq!(term_p, term_s);
            assert_eq!(trunc_p, trunc_s);
            assert_eq!(hfobs_p, hfobs_s);
            assert_eq!(eret_p, eret_s);
            assert_eq!(elen_p, elen_s);
            assert_eq!(eout_p, eout_s);
            assert_eq!(eok_p, eok_s);
            assert_eq!(ecoin_p, ecoin_s);
            assert_eq!(eround_p, eround_s);
        }
    }

    #[test]
    fn observation_hides_unrevealed_glasses_and_preserves_truncated_final_obs() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.match_rules.max_steps_per_episode = 1;
        cfg.femme.tricks_enabled = false;

        // 1. Two states with identical public state but swapped hidden glasses must produce
        //    BIT-IDENTICAL observations (zero POMDP leakage).
        let mut s1 = reset(&cfg, 1);
        s1.phase = Phase::TrickPhase;
        s1.offered_bottles = [BottleKind::Water, BottleKind::Hellquila, BottleKind::HellSpirytus];
        s1.glasses[0].original_bottle = BottleKind::Water;
        s1.glasses[0].current_bottle = BottleKind::Water;
        s1.glasses[1].original_bottle = BottleKind::Hellquila;
        s1.glasses[1].current_bottle = BottleKind::Hellquila;
        s1.glasses[2].original_bottle = BottleKind::HellSpirytus;
        s1.glasses[2].current_bottle = BottleKind::HellSpirytus;

        let mut s2 = s1;
        s2.glasses.swap(0, 2);

        let mut o1 = [0.0f32; OBS_DIM];
        let mut o2 = [0.0f32; OBS_DIM];
        encode_observation(&s1, &cfg, &mut o1);
        encode_observation(&s2, &cfg, &mut o2);
        assert_eq!(o1, o2, "unrevealed glass permutation must not leak into observation");

        // 2. Truncation in VecEnv preserves live pre-truncation Phase One-Hot in final_obs
        let mut env = VecEnv::new(cfg, 1, 7, true).unwrap();
        let mut obs = vec![0.0f32; OBS_DIM];
        let mut masks = vec![false; NUM_ACTIONS];
        let mut rew = vec![0.0f32; 1];
        let mut term = vec![false; 1];
        let mut trunc = vec![false; 1];
        let mut fobs = vec![0.0f32; OBS_DIM];
        let mut hfobs = vec![false; 1];
        let mut eret = vec![0.0f32; 1];
        let mut elen = vec![0u32; 1];
        let mut eout = vec![0u8; 1];
        let mut eok = vec![false; 1];
        let mut ecoin = vec![0i32; 1];
        let mut eround = vec![0u16; 1];

        env.reset_all_into(Some(7), &mut obs, &mut masks).unwrap();
        // Step 1: AcceptBottles -> enters TrickPhase -> truncated because max_steps_per_episode == 1
        env.step_batch_into(
            &[Action::AcceptBottles.to_id()],
            &mut StepBatchOut {
                obs: &mut obs,
                action_masks: &mut masks,
                rewards: &mut rew,
                terminated: &mut term,
                truncated: &mut trunc,
                final_obs: &mut fobs,
                has_final_obs: &mut hfobs,
                ep_returns: &mut eret,
                ep_lengths: &mut elen,
                ep_outcomes: &mut eout,
                ep_overkills: &mut eok,
                ep_coins: &mut ecoin,
                ep_rounds: &mut eround,
            },
        )
        .unwrap();
        assert!(!term[0]);
        assert!(trunc[0]);
        assert!(hfobs[0]);
        assert_eq!(eout[0], Outcome::Ongoing as u8);
        // final_obs must have TrickPhase One-Hot = 1.0 (NOT all-zero Terminal!)
        assert_eq!(fobs[Phase::TrickPhase.index()], 1.0);
        // And obs was auto-reset to fresh episode's BottleDecision!
        assert_eq!(obs[Phase::BottleDecision.index()], 1.0);
    }

    #[test]
    fn zero_limit_terminal_observation_has_no_nan() {
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        let mut st = reset(&cfg, 1);
        st.phase = Phase::TrickPhase;
        st.player_limit = 3;
        st.player_intox = 2;
        st.active_hand[TrickKind::CoolOff.index()] = 1;
        step(&mut st, &cfg, Action::PlayCoolOff).unwrap();
        assert_eq!(st.player_limit, 0);
        assert_eq!(st.phase, Phase::Terminal);

        let mut o = [0.0f32; OBS_DIM];
        encode_observation(&st, &cfg, &mut o);
        assert!(o.iter().all(|v| v.is_finite()));
        let _ = action_mask(&st, &cfg);
        let _ = FemmeTrick::Double;
    }

    #[test]
    fn exact_observation_features_and_ablation_and_atomic_errors() {
        // 1. Exact feature checks: Astaquila, Decree + LastCall, TwoHand halving, DiscardExcess zeroing,
        //    private vs public reveal encoding (0.5 vs 1.0), and !tricks_enabled zero counter (H2/M1/M2/M3).
        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.femme.tricks_enabled = false;
        let mut st = reset(&cfg, 1);
        st.femme_drink_counter = 99;
        let mut o = [0.0f32; OBS_DIM];
        encode_observation(&st, &cfg, &mut o);
        assert_eq!(o[18], 0.0, "dead femme_drink_counter must be 0.0 when !tricks_enabled");

        // Enable tricks + test Astaquila + Decree + LastCall + TwoHand halving + reveal distinction
        cfg.femme.tricks_enabled = true;
        st.phase = Phase::PickTwoGlasses;
        st.two_hand_played_lv = 4; // 50% halve prob
        st.player_limit = 20;
        st.player_intox = 14; // +8 lethal unhalved (22>=20), +4 safe halved (18<20) -> prob_safe == 0.5
        st.femme_limit = 20;
        st.femme_intox = 18;
        st.astaquila_abv = 8;
        st.active_femme_tricks.insert(FemmeTrick::LastCall);
        st.active_femme_tricks.insert(FemmeTrick::Decree);
        st.offered_bottles = [BottleKind::Astaquila, BottleKind::Water, BottleKind::Water];
        st.glasses[0].original_bottle = BottleKind::Astaquila;
        st.glasses[0].current_bottle = BottleKind::Astaquila;
        st.glasses[0].current_revealed = true;
        st.glasses[0].publicly_revealed = false; // Privately checked => 0.5
        st.glasses[1].original_bottle = BottleKind::Water;
        st.glasses[1].current_bottle = BottleKind::Water;
        st.glasses[1].current_revealed = true;
        st.glasses[1].publicly_revealed = true; // Publicly revealed => 1.0

        encode_observation(&st, &cfg, &mut o);
        assert_eq!(o[91 + BottleKind::Astaquila.index()], 1.0 / 3.0);
        assert_eq!(o[106], 0.5); // G0 privately revealed
        assert_eq!(o[106 + 1], 0.08); // Astaquila effective ABV = 8 / 100
        assert!((o[106 + 5] - 0.5).abs() < 1e-6); // TwoHand Lv4 50% halving survival
        assert_eq!(o[106 + 8], 1.0); // G1 publicly revealed
        assert_eq!(o[106 + 8 + 1], -0.03); // Water
        // Under Decree, Water(-3) deals +3 to Femme => 18+3=21, but LastCall requires >=30 => not lethal!
        assert_eq!(o[106 + 8 + 6], 0.0);

        // M2: DiscardExcess zeroes Block 8 & Block 9
        st.phase = Phase::DiscardExcess;
        encode_observation(&st, &cfg, &mut o);
        assert!(o[91..130].iter().all(|&v| v == 0.0));

        // M3: include_bayesian_features = false zeroes unrevealed glass features, keeps revealed
        cfg.observation.include_bayesian_features = false;
        st.phase = Phase::TrickPhase;
        st.glasses[2].current_revealed = false;
        encode_observation(&st, &cfg, &mut o);
        assert_eq!(o[106 + 1], 0.08); // G0 revealed still exact
        assert!(o[106 + 16 + 3..106 + 16 + 8].iter().all(|&v| v == 0.0)); // G2 unrevealed zeroed
        assert_eq!(o[106 + 16 + 1], 0.0); // G2 unrevealed exp_abv zeroed

        // 2. H3 Atomic error validation: illegal action in slot 3 must leave ALL slots & buffers untouched
        for threshold in [1usize, usize::MAX] {
            let mut env = VecEnv::new(GameConfig::default(), 8, 5, true).unwrap();
            env.set_parallel_threshold(threshold);
            let mut obs = vec![0.0f32; 8 * OBS_DIM];
            let mut masks = vec![false; 8 * NUM_ACTIONS];
            env.reset_all_into(Some(5), &mut obs, &mut masks).unwrap();
            let before_states: Vec<_> = (0..8).map(|i| *env.state(i)).collect();
            let before_obs = obs.clone();
            let mut actions = vec![0usize; 8];
            for i in 0..8 {
                let m = &masks[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
                actions[i] = m.iter().position(|&ok| ok).unwrap();
            }
            // Corrupt slot 3 with an illegal action
            let m3 = &masks[3 * NUM_ACTIONS..4 * NUM_ACTIONS];
            actions[3] = m3.iter().position(|&ok| !ok).unwrap();

            let mut rew = vec![0.0f32; 8];
            let mut term = vec![false; 8];
            let mut trunc = vec![false; 8];
            let mut fobs = vec![0.0f32; 8 * OBS_DIM];
            let mut hfobs = vec![false; 8];
            let mut eret = vec![0.0f32; 8];
            let mut elen = vec![0u32; 8];
            let mut eout = vec![0u8; 8];
            let mut eok = vec![false; 8];
            let mut ecoin = vec![0i32; 8];
            let mut eround = vec![0u16; 8];
            let err = env
                .step_batch_into(
                    &actions,
                    &mut StepBatchOut {
                        obs: &mut obs,
                        action_masks: &mut masks,
                        rewards: &mut rew,
                        terminated: &mut term,
                        truncated: &mut trunc,
                        final_obs: &mut fobs,
                        has_final_obs: &mut hfobs,
                        ep_returns: &mut eret,
                        ep_lengths: &mut elen,
                        ep_outcomes: &mut eout,
                        ep_overkills: &mut eok,
                        ep_coins: &mut ecoin,
                        ep_rounds: &mut eround,
                    },
                )
                .unwrap_err();
            assert!(err.contains("env slot 3"));
            let after_states: Vec<_> = (0..8).map(|i| *env.state(i)).collect();
            assert_eq!(before_states, after_states, "failed batch must not mutate any slot");
            assert_eq!(before_obs, obs, "failed batch must not mutate obs buffer");
        }
    }

    #[test]
    fn reset_none_advances_episodes_and_auto_reset_false_works() {
        let mut env = VecEnv::new(GameConfig::preset("stage3_full_battle").unwrap(), 4, 42, false)
            .unwrap();
        let mut obs1 = vec![0.0f32; 4 * OBS_DIM];
        let mut mask1 = vec![false; 4 * NUM_ACTIONS];
        let mut obs2 = vec![0.0f32; 4 * OBS_DIM];
        let mut mask2 = vec![false; 4 * NUM_ACTIONS];

        env.reset_all_into(Some(42), &mut obs1, &mut mask1).unwrap();
        env.reset_all_into(None, &mut obs2, &mut mask2).unwrap();
        assert_ne!(obs1, obs2, "reset(None) must advance to fresh episodes");

        // Re-seeding Some(42) must reproduce obs1 bit-for-bit
        let mut obs3 = vec![0.0f32; 4 * OBS_DIM];
        let mut mask3 = vec![false; 4 * NUM_ACTIONS];
        env.reset_all_into(Some(42), &mut obs3, &mut mask3).unwrap();
        assert_eq!(obs1, obs3);
    }

    #[test]
    fn block9_respects_99_cap_initial_only_rule_mult_and_zero_leakage() {
        use shottrick_core::{
            Action, BottleKind, FemmeTrick, FemmeTrickSet, GlassSlot, Phase, TrickKind, reset, step,
        };

        let mut cfg = GameConfig::default();
        cfg.match_rules.auto_skip_trivial_phases = false;
        cfg.tricks.heaven_hell_skill_prob = [1.0; 4];

        let mut st = reset(&cfg, 99);
        st.phase = Phase::TrickPhase;
        st.player_intox = 47;
        st.player_limit = 50;
        st.femme_intox = 80;
        st.femme_limit = 100; // lethal >= 20, overkill >= 30
        st.active_femme_tricks = FemmeTrickSet::EMPTY;
        st.active_femme_tricks.insert(FemmeTrick::Triple);
        st.offered_bottles = [
            BottleKind::SataVodka,
            BottleKind::Hellquila,
            BottleKind::Water,
        ];
        st.active_hand[TrickKind::HeavenHell.index()] = 1;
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
                blessing_mult: 15,
                rule_mult_applies: true,
            },
            GlassSlot {
                original_bottle: BottleKind::Water,
                original_revealed: false,
                current_bottle: BottleKind::Water,
                current_revealed: false,
                publicly_revealed: false,
                blessing_mult: 15,
                rule_mult_applies: true,
            },
        ];

        // Replace G1 with HellSpirytus -> +9 (not +27), so NOT lethal (9 < 20).
        step(&mut st, &cfg, Action::PlayHeavenHellSpirytus(1)).unwrap();
        let mut o1 = [0.0f32; OBS_DIM];
        encode_observation(&st, &cfg, &mut o1);

        // G0: revealed SataVodka x27 under Triple hard-caps at +0.99 (not +2.97).
        assert!((o1[106 + 1] - 0.99).abs() < 1e-6);
        assert_eq!(o1[106 + 6], 1.0); // lethal
        assert_eq!(o1[106 + 7], 1.0); // overkill

        // G1: publicly replaced HellSpirytus (+9, rule_mult_applies=false, blessing=1)
        assert_eq!(o1[106 + 8], 1.0);
        assert!((o1[106 + 8 + 1] - 0.09).abs() < 1e-6);
        assert_eq!(o1[106 + 8 + 2], 0.0); // blessing reset to 1
        assert_eq!(o1[106 + 8 + 6], 0.0); // +9 < 20 (not lethal!)
        assert_eq!(o1[106 + 8 + 7], 0.0);

        // G2: unrevealed heavily-blessed (x15) under Triple.
        // With `water_blessable = true`:
        // U_pool = {Hellquila (+5*15*3 -> +99), Water (-3*15*3 -> -99)} -> E[ABV] = (99 - 99)/2 = 0.0.
        assert!((o1[106 + 16 + 1] - 0.0).abs() < 1e-5);

        // Also check Water(-3) x Blessing(4) = -12 (-0.12) and under Decree +12 to Femme.
        let mut st_w = st;
        st_w.active_femme_tricks = FemmeTrickSet::EMPTY;
        st_w.active_femme_tricks.insert(FemmeTrick::Decree);
        st_w.femme_intox = 90;
        st_w.femme_limit = 100;
        st_w.glasses[0] = GlassSlot {
            original_bottle: BottleKind::Water,
            original_revealed: true,
            current_bottle: BottleKind::Water,
            current_revealed: true,
            publicly_revealed: true,
            blessing_mult: 4,
            rule_mult_applies: false,
        };
        let mut ow = [0.0f32; OBS_DIM];
        encode_observation(&st_w, &cfg, &mut ow);
        assert!((ow[106 + 1] - (-0.12)).abs() < 1e-6);
        assert_eq!(ow[106 + 6], 1.0); // 90 + 12 = 102 >= 100 (lethal under Decree!)

        // Hellmoth (+1) pool slot encoding check (slot 91 + 10 = 101).
        let mut st_hm = st;
        st_hm.offered_bottles = [BottleKind::Hellmoth, BottleKind::Hellquila, BottleKind::Water];
        st_hm.glasses[0].original_revealed = false;
        st_hm.glasses[1].original_revealed = false;
        st_hm.glasses[2].original_revealed = false;
        let mut ohm = [0.0f32; OBS_DIM];
        encode_observation(&st_hm, &cfg, &mut ohm);
        assert!((ohm[101] - 1.0 / 3.0).abs() < 1e-6);

        // Zero-leakage check: swapping hidden identity of G2 between Water and Hellquila
        // while keeping U_pool and public state identical must produce bit-identical obs!
        let mut st_swap = st;
        st_swap.glasses[1].original_bottle = BottleKind::Water;
        st_swap.glasses[2].original_bottle = BottleKind::Hellquila;
        st_swap.glasses[2].current_bottle = BottleKind::Hellquila;
        let mut o2 = [0.0f32; OBS_DIM];
        encode_observation(&st_swap, &cfg, &mut o2);
        assert_eq!(o1, o2, "unrevealed heavily-blessed glass must leak zero hidden identity");
    }
}
