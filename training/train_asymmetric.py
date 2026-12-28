"""Train a generalist Action-Masked PPO agent via limit Domain Randomization (`asymmetric_dr`)
and benchmark it across early, standard, Straight/Strong final, and Round-99 battles."""

from __future__ import annotations

import argparse
from pathlib import Path

from training.baselines import ComboHeuristicPolicy, RandomPolicy, SafeGreedyPolicy
from training.eval_harness import EvalMetrics, evaluate_policy, format_metrics_table
from training.ppo import PPOConfig, PPOPolicy, train_ppo

BENCHMARK_PRESETS: tuple[str, ...] = (
    "early_battle",
    "stage3_full_battle",
    "straight_final",
    "strong_final",
    "showdown_r99",
    "asymmetric_dr",
)


def run_asymmetric_training(
    *,
    save_dir: str | Path = "runs/asymmetric_dr_v1",
    load_checkpoint: str | None = None,
    compare_checkpoint: str | None = None,
    compare_name: str | None = None,
    total_timesteps: int = 6_000_000,
    num_envs: int = 256,
    num_steps: int = 128,
    gamma: float = 0.995,
    learning_rate: float = 2.0e-4,
    lr_end: float = 1.5e-5,
    ent_coef_start: float = 0.025,
    ent_coef_end: float = 0.002,
    arch_type: str = "mlp",
    hidden_dim: int = 256,
    num_blocks: int = 2,
    num_heads: int = 4,
    glass_dim: int = 64,
    policy_name: str = "ppo_dr_det",
    device: str = "auto",
    amp_dtype: str = "none",
    compile_model: bool = False,
    compile_mode: str = "default",
    num_threads: int | None = None,
    seed: int = 42,
    val_episodes: int = 500,
    final_eval_episodes: int = 1000,
    val_seed: int = 100_000,
    test_seed: int = 200_000,
) -> list[EvalMetrics]:
    """Train PPO on `asymmetric_dr` and evaluate across all real-game difficulty presets."""
    # Validate and load optional comparison checkpoint BEFORE spending minutes training.
    compare_policy: PPOPolicy | None = None
    if compare_checkpoint is not None:
        cmp_path = Path(compare_checkpoint)
        if not cmp_path.exists():
            raise FileNotFoundError(f"compare_checkpoint not found: {cmp_path}")
        label = compare_name or (cmp_path.parent.name if cmp_path.parent.name else cmp_path.stem)
        compare_policy = PPOPolicy.from_checkpoint(
            cmp_path,
            device=device,
            deterministic=True,
            name=label,
        )

    out_dir = Path(save_dir)
    batch_size = num_envs * num_steps
    est_updates = max(1, total_timesteps // batch_size)

    cfg = PPOConfig(
        preset="asymmetric_dr",
        total_timesteps=total_timesteps,
        num_envs=num_envs,
        num_steps=num_steps,
        gamma=gamma,
        learning_rate=learning_rate,
        lr_end=lr_end,
        ent_coef_start=ent_coef_start,
        ent_coef_end=ent_coef_end,
        arch_type=arch_type,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        glass_dim=glass_dim,
        seed=seed,
        eval_interval_updates=max(1, est_updates // 8),
        eval_episodes=val_episodes,
        final_eval_episodes=final_eval_episodes,
        eval_seed=val_seed,
        final_eval_seed=test_seed,
        device=device,
        amp_dtype=amp_dtype,
        compile_model=compile_model,
        compile_mode=compile_mode,
        num_threads=num_threads,
        load_checkpoint=load_checkpoint,
        save_dir=str(out_dir),
    )

    print("================ Training Generalist Asymmetric DR PPO ================")
    train_ppo(cfg)

    best_pol = PPOPolicy.from_checkpoint(
        out_dir / "best.pt",
        device=device,
        deterministic=True,
        name=policy_name,
    )

    policies = [
        RandomPolicy(),
        SafeGreedyPolicy(),
        ComboHeuristicPolicy(),
    ]
    if compare_policy is not None:
        policies.append(compare_policy)
    policies.append(best_pol)

    rows: list[EvalMetrics] = []
    for preset in BENCHMARK_PRESETS:
        for pol in policies:
            rows.append(
                evaluate_policy(
                    pol,
                    preset=preset,
                    num_episodes=final_eval_episodes,
                    num_envs=128,
                    seed=test_seed,
                    num_threads=num_threads,
                )
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train & benchmark generalist Asymmetric DR PPO across PGST difficulty tiers"
    )
    parser.add_argument("--save-dir", type=str, default="runs/asymmetric_dr_v1")
    parser.add_argument(
        "--load-checkpoint",
        type=str,
        default=None,
        help="Optional warm-start checkpoint (e.g. runs/curriculum_v1/stage3_full_battle/best.pt)",
    )
    parser.add_argument(
        "--compare-checkpoint",
        type=str,
        default=None,
        help="Optional baseline PPO checkpoint to benchmark side-by-side",
    )
    parser.add_argument(
        "--compare-name",
        type=str,
        default=None,
        help="Display name for --compare-checkpoint in benchmark tables",
    )
    parser.add_argument("--total-timesteps", type=int, default=6_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument(
        "--arch-type",
        type=str,
        default="mlp",
        choices=("mlp", "entity_transformer", "deepsets"),
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--glass-dim", type=int, default=64)
    parser.add_argument("--policy-name", type=str, default="ppo_dr_det")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="none",
        choices=("none", "auto", "fp16", "bf16"),
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile()")
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
    )
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-episodes", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=1000)
    args = parser.parse_args()

    rows = run_asymmetric_training(
        save_dir=args.save_dir,
        load_checkpoint=args.load_checkpoint,
        compare_checkpoint=args.compare_checkpoint,
        compare_name=args.compare_name,
        total_timesteps=args.total_timesteps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        gamma=args.gamma,
        arch_type=args.arch_type,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads,
        glass_dim=args.glass_dim,
        policy_name=args.policy_name,
        device=args.device,
        amp_dtype=args.amp_dtype,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        num_threads=args.num_threads,
        seed=args.seed,
        val_episodes=args.val_episodes,
        final_eval_episodes=args.eval_episodes,
    )
    print("\n================ Asymmetric Generalization Benchmark ================")
    print(format_metrics_table(rows))


if __name__ == "__main__":
    main()
