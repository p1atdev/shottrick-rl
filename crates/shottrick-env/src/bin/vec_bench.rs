//! Multi-threaded `VecEnv` throughput benchmark (includes full observation encoding + action masking).

use std::time::Instant;

use shottrick_core::{GameConfig, NUM_ACTIONS, RngState};
use shottrick_env::{OBS_DIM, StepBatchOut, VecEnv};

fn main() {
    let num_envs: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let num_iters: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(5_000);
    let preset = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "stage3_full_battle".to_string());

    let cfg = GameConfig::preset(&preset).expect("valid preset");
    let mut env = VecEnv::new(cfg, num_envs, 42, true).expect("vec env");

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

    let mut actor_rng = RngState::seed_from_u64(1337);
    let mut actions = vec![0usize; num_envs];
    let mut legal_buf = [0usize; NUM_ACTIONS];

    let start = Instant::now();
    let mut episodes = 0usize;
    for _ in 0..num_iters {
        for (i, act_slot) in actions.iter_mut().enumerate() {
            let m = &masks[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let mut n = 0usize;
            for (id, &ok) in m.iter().enumerate() {
                if ok {
                    legal_buf[n] = id;
                    n += 1;
                }
            }
            *act_slot = legal_buf[actor_rng.gen_range_usize(n)];
        }
        env.step_batch_into(
            &actions,
            &mut StepBatchOut {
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
            },
        )
        .unwrap();
        for &done in &has_final_obs {
            if done {
                episodes += 1;
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let total_steps = num_envs * num_iters;
    println!(
        "VecEnv ({preset}, num_envs={num_envs}): {total_steps} steps in {elapsed:.3}s => {:.0} steps/sec ({episodes} episodes)",
        (total_steps as f64) / elapsed
    );
}
