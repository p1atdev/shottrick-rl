"""Unbiased, quota-balanced vectorized evaluation harness for PGST policies."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import numpy as np

from shottrick import (
    OUTCOME_DRAW,
    OUTCOME_LOSS,
    OUTCOME_WIN,
    PRESETS,
    ShotTrickVecEnv,
    StepBuffers,
)
from training.baselines import BASELINE_POLICIES, BatchPolicy

# Domain-separation salt so passing the same `--seed` to training and eval never overlaps episodes.
EVAL_SEED_SALT = 0x5047_5354_4556_414C
_Z95 = 1.959963984540054


def wilson_ci95(successes: int, total: int) -> tuple[float, float, float]:
    """Wilson score 95% CI `(low, high, half_width)` — calibrated even at 0% / 100% win rates."""
    n = float(total)
    p = successes / n
    z2 = _Z95 * _Z95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (_Z95 / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half), half


@dataclass(slots=True)
class EvalMetrics:
    policy_name: str
    preset: str
    num_episodes: int
    win_rate: float
    win_rate_ci95: float
    win_rate_ci95_low: float
    win_rate_ci95_high: float
    loss_rate: float
    draw_rate: float
    trunc_rate: float
    overkill_rate: float
    overkill_among_wins: float
    mean_return: float
    mean_ep_len: float
    mean_final_coins: float
    mean_round_reached: float
    eval_sps: float
    effective_sps: float


def evaluate_policy(
    policy: BatchPolicy,
    preset: str | None = "stage3_full_battle",
    *,
    num_episodes: int = 2000,
    num_envs: int = 128,
    seed: int = 100_000,
    config_path: str | None = None,
    config_toml: str | None = None,
    num_threads: int | None = None,
) -> EvalMetrics:
    """Evaluate `policy` over `num_episodes` episodes with **zero episode-length bias**.

    Each parallel slot `i` is assigned an exact quota `quota[i]` (`sum(quota) == num_episodes`).
    Only the first `quota[i]` episodes completed by slot `i` are recorded, eliminating the
    classic VecEnv bias toward shorter episodes.

    Note: Changing `num_envs` (when `num_envs < num_episodes`) changes the evaluated `(slot, ep)`
    seed grid; keep `num_envs` fixed across checkpoints for apples-to-apples comparisons.
    """
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    if not (0 <= seed < (1 << 64)):
        raise ValueError(f"seed must be in [0, 2^64), got {seed}")

    actual_envs = min(num_envs, num_episodes)
    env_seed = (seed ^ EVAL_SEED_SALT) & ((1 << 64) - 1)

    env = ShotTrickVecEnv(
        num_envs=actual_envs,
        seed=env_seed,
        preset=preset,
        config_path=config_path,
        config_toml=config_toml,
        auto_reset=True,
        num_threads=num_threads,
    )
    buf = StepBuffers.allocate(actual_envs)
    # `ShotTrickVecEnv.__init__` already initialized all slots at ep_counter = 0.
    buf.observe(env)

    # Optional lifecycle hooks for stateful / recurrent Phase 4 policies (Finding #5).
    reset_hook = getattr(policy, "reset", None)
    if callable(reset_hook):
        reset_hook(actual_envs, seed=seed)
    done_hook = getattr(policy, "on_episode_done", None)
    has_done_hook = callable(done_hook)

    base_q, rem_q = divmod(num_episodes, actual_envs)
    quotas = np.full(actual_envs, base_q, dtype=np.int64)
    quotas[:rem_q] += 1
    completed = np.zeros(actual_envs, dtype=np.int64)

    wins = 0
    losses = 0
    draws = 0
    truncs = 0
    overkills = 0
    total_return = 0.0
    total_len = 0
    total_coins = 0
    total_rounds = 0
    total_steps = 0

    rng = np.random.default_rng((env_seed ^ 0xA5A5_5A5A) & ((1 << 64) - 1))
    t0 = time.perf_counter()

    while np.any(completed < quotas):
        raw_actions = policy.act(buf.obs, buf.action_masks, rng)
        actions = np.ascontiguousarray(raw_actions, dtype=np.int64)
        buf.step(env, actions)
        total_steps += actual_envs

        episode_ended = buf.terminated | buf.truncated
        if has_done_hook and np.any(episode_ended):
            done_hook(episode_ended)

        done_mask = episode_ended & (completed < quotas)
        if np.any(done_mask):
            idxs = np.flatnonzero(done_mask)
            for idx in idxs:
                completed[idx] += 1
                total_return += float(buf.ep_returns[idx])
                total_len += int(buf.ep_lengths[idx])
                total_coins += int(buf.ep_coins[idx])
                total_rounds += int(buf.ep_rounds[idx])
                if bool(buf.truncated[idx]):
                    truncs += 1
                else:
                    outcome = int(buf.ep_outcomes[idx])
                    if outcome == OUTCOME_WIN:
                        wins += 1
                        if bool(buf.ep_overkills[idx]):
                            overkills += 1
                    elif outcome == OUTCOME_LOSS:
                        losses += 1
                    elif outcome == OUTCOME_DRAW:
                        draws += 1
                    else:
                        raise RuntimeError(
                            f"unexpected non-truncated terminal outcome {outcome} in slot {idx}"
                        )

    elapsed = max(time.perf_counter() - t0, 1e-9)
    n = float(num_episodes)
    ci_low, ci_high, ci_half = wilson_ci95(wins, num_episodes)

    return EvalMetrics(
        policy_name=getattr(policy, "name", policy.__class__.__name__),
        preset=preset or "default",
        num_episodes=num_episodes,
        win_rate=wins / n,
        win_rate_ci95=ci_half,
        win_rate_ci95_low=ci_low,
        win_rate_ci95_high=ci_high,
        loss_rate=losses / n,
        draw_rate=draws / n,
        trunc_rate=truncs / n,
        overkill_rate=overkills / n,
        overkill_among_wins=(overkills / wins) if wins > 0 else 0.0,
        mean_return=total_return / n,
        mean_ep_len=total_len / n,
        mean_final_coins=total_coins / n,
        mean_round_reached=total_rounds / n,
        eval_sps=total_steps / elapsed,
        effective_sps=total_len / elapsed,
    )


def format_metrics_table(results: list[EvalMetrics]) -> str:
    show_round = any(m.mean_round_reached > 1.0 or "showdown" in m.preset for m in results)
    round_hdr = f" {'Rnd':>5}" if show_round else ""
    header = (
        f"{'Preset':<20} {'Policy':<16} {'Win% [95% Wilson]':>19} {'Loss%':>7} {'Draw%':>7} "
        f"{'Trunc%':>7} {'OK%':>6} {'Ret':>7} {'Len':>6} {'Coins':>7}{round_hdr} {'EffSPS':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for m in results:
        win_str = f"{m.win_rate * 100:5.1f}% [{m.win_rate_ci95_low * 100:4.1f},{m.win_rate_ci95_high * 100:4.1f}]"
        round_col = f" {m.mean_round_reached:5.1f}" if show_round else ""
        lines.append(
            f"{m.preset:<20} {m.policy_name:<16} {win_str:>19} "
            f"{m.loss_rate * 100:6.1f}% {m.draw_rate * 100:6.1f}% "
            f"{m.trunc_rate * 100:6.1f}% {m.overkill_rate * 100:5.1f}% "
            f"{m.mean_return:+7.3f} {m.mean_ep_len:6.1f} {m.mean_final_coins:7.1f}"
            f"{round_col} {m.effective_sps:10,.0f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PGST baseline policies")
    parser.add_argument(
        "--presets",
        nargs="+",
        default=list(PRESETS),
        choices=list(PRESETS),
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["random", "safe_greedy", "combo_heuristic"],
        choices=tuple(BASELINE_POLICIES.keys()),
    )
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--config-path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=100_000)
    args = parser.parse_args()

    results: list[EvalMetrics] = []
    for preset in args.presets:
        for pname in args.policies:
            policy = BASELINE_POLICIES[pname]()
            res = evaluate_policy(
                policy,
                preset=preset,
                num_episodes=args.episodes,
                num_envs=args.num_envs,
                seed=args.seed,
                config_path=args.config_path,
                num_threads=args.num_threads,
            )
            results.append(res)
    print(format_metrics_table(results))


if __name__ == "__main__":
    main()
