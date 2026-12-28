"""3-Stage Curriculum Maskable PPO trainer (Stage 1 -> Stage 2 -> Stage 3) with held-out benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from training.baselines import ComboHeuristicPolicy, RandomPolicy, SafeGreedyPolicy
from training.eval_harness import EvalMetrics, evaluate_policy, format_metrics_table
from training.ppo import PPOConfig, train_ppo


def run_curriculum(
    *,
    save_root: str | Path = "runs/curriculum",
    stage_steps: tuple[int, int, int] = (500_000, 1_500_000, 4_000_000),
    num_envs: int = 256,
    num_steps: int = 64,
    hidden_dim: int = 256,
    num_blocks: int = 2,
    device: str = "auto",
    num_threads: int | None = None,
    seed: int = 42,
    val_episodes: int = 500,
    final_eval_episodes: int = 1000,
    val_seed: int = 100_000,
    test_seed: int = 200_000,
) -> list[EvalMetrics]:
    """Run Stage 1 -> Stage 2 -> Stage 3 curriculum PPO and return held-out comparison metrics."""
    if any(s < 0 for s in stage_steps):
        raise ValueError(f"stage_steps must be >= 0, got {stage_steps}")

    root = Path(save_root)
    stages = [
        ("stage1_basic", stage_steps[0], 3e-4, 1e-4, 0.02, 0.005),
        ("stage2_full_tricks", stage_steps[1], 3e-4, 5e-5, 0.025, 0.003),
        ("stage3_full_battle", stage_steps[2], 2.5e-4, 2e-5, 0.025, 0.002),
    ]

    prev_ckpt: str | None = None
    summary_rows: list[EvalMetrics] = []
    batch_size = num_envs * num_steps

    for idx, (preset, steps, lr, lr_end, ent_start, ent_end) in enumerate(stages, start=1):
        if steps == 0:
            print(f"\n[Curriculum] Skipping Stage {idx} ({preset}) because steps == 0")
            continue

        stage_dir = root / preset
        print(f"\n================ Curriculum Stage {idx}: {preset} ================")
        est_updates = max(1, steps // batch_size)
        cfg = PPOConfig(
            preset=preset,
            total_timesteps=steps,
            num_envs=num_envs,
            num_steps=num_steps,
            learning_rate=lr,
            lr_end=lr_end,
            ent_coef_start=ent_start,
            ent_coef_end=ent_end,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            seed=seed + idx * 1000,
            eval_interval_updates=max(1, est_updates // 8),
            eval_episodes=val_episodes,
            final_eval_episodes=final_eval_episodes,
            eval_seed=val_seed,
            final_eval_seed=test_seed,
            device=device,
            num_threads=num_threads,
            load_checkpoint=prev_ckpt,
            save_dir=str(stage_dir),
        )
        _, ppo_heldout = train_ppo(cfg)
        ppo_heldout.policy_name = f"ppo_s{idx}_det"
        prev_ckpt = str(stage_dir / "best.pt")

        # Evaluate baselines on the exact same held-out test_seed (no val/test overlap!)
        for pol in (RandomPolicy(), SafeGreedyPolicy(), ComboHeuristicPolicy()):
            summary_rows.append(
                evaluate_policy(
                    pol,
                    preset=preset,
                    num_episodes=final_eval_episodes,
                    num_envs=128,
                    seed=test_seed,
                    num_threads=num_threads,
                )
            )
        summary_rows.append(ppo_heldout)

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-stage curriculum PPO training on PGST")
    parser.add_argument("--save-root", type=str, default="runs/curriculum")
    parser.add_argument("--stage1-steps", type=int, default=500_000)
    parser.add_argument("--stage2-steps", type=int, default=1_500_000)
    parser.add_argument("--stage3-steps", type=int, default=4_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-episodes", type=int, default=1000)
    args = parser.parse_args()

    rows = run_curriculum(
        save_root=args.save_root,
        stage_steps=(args.stage1_steps, args.stage2_steps, args.stage3_steps),
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        device=args.device,
        num_threads=args.num_threads,
        seed=args.seed,
        val_episodes=min(args.eval_episodes, 500),
        final_eval_episodes=args.eval_episodes,
    )
    print("\n================ Curriculum Held-Out Test Comparison ================")
    print(format_metrics_table(rows))


if __name__ == "__main__":
    main()
