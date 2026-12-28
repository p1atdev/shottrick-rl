"""Human-readable battle replay viewer & policy strategy analyzer for PGST."""

from __future__ import annotations

import argparse
import re
from collections import Counter

import numpy as np

from shottrick import (
    ACTION_NAMES,
    NUM_ACTIONS,
    OUTCOME_DRAW,
    OUTCOME_LOSS,
    OUTCOME_ONGOING,
    OUTCOME_WIN,
    ShotTrickVecEnv,
    StepBuffers,
)
from training.baselines import BASELINE_POLICIES, BatchPolicy
from training.ppo import PPOPolicy

_OUTCOME_LABELS = {
    OUTCOME_ONGOING: "Ongoing",
    OUTCOME_WIN: "Win",
    OUTCOME_LOSS: "Loss",
    OUTCOME_DRAW: "Draw",
}
_NUMERIC_SUFFIX_RE = re.compile(r"\(\d+\)$")


def load_policy(spec: str, device: str = "auto", deterministic: bool = True) -> BatchPolicy:
    if spec in BASELINE_POLICIES:
        return BASELINE_POLICIES[spec]()
    return PPOPolicy.from_checkpoint(spec, device=device, deterministic=deterministic)


def replay_episode(
    policy: BatchPolicy,
    preset: str = "stage3_full_battle",
    seed: int = 200_000,
    max_print_steps: int = 200,
) -> list[str]:
    """Play a single episode and return formatted step-by-step replay lines."""
    if not (0 <= seed < (1 << 64)):
        raise ValueError(f"seed must be in [0, 2^64), got {seed}")
    if max_print_steps < 0:
        raise ValueError(f"max_print_steps must be >= 0, got {max_print_steps}")

    env = ShotTrickVecEnv(num_envs=1, seed=seed, preset=preset, auto_reset=False)
    buf = StepBuffers.allocate(1)
    buf.observe(env)

    reset_hook = getattr(policy, "reset", None)
    if callable(reset_hook):
        reset_hook(1, seed=seed)
    done_hook = getattr(policy, "on_episode_done", None)

    rng = np.random.default_rng((seed ^ 0xBEEF) & ((1 << 64) - 1))
    lines = [
        f"=== Replay | Policy: {getattr(policy, 'name', policy.__class__.__name__)} | Preset: {preset} | Seed: {seed} ==="
    ]
    step = 0
    while True:
        state_str = env.render_slot(0)
        act = int(np.ascontiguousarray(policy.act(buf.obs, buf.action_masks, rng), dtype=np.int64)[0])
        act_name = ACTION_NAMES[act]
        buf.step(env, np.array([act], dtype=np.int64))
        step += 1
        if step <= max_print_steps:
            lines.append(
                f"Step {step:3d} | {state_str}\n"
                f"         -> Action: {act_name} (rew={float(buf.rewards[0]):+.3f})"
            )
        if bool(buf.terminated[0] or buf.truncated[0]):
            if callable(done_hook):
                done_hook(np.array([True], dtype=np.bool_))
            if step > max_print_steps:
                lines.append(f"... ({step - max_print_steps} steps omitted) ...")
            out_label = _OUTCOME_LABELS.get(int(buf.ep_outcomes[0]), str(int(buf.ep_outcomes[0])))
            lines.append(
                f"=== END | Outcome={out_label} Truncated={bool(buf.truncated[0])} "
                f"Overkill={bool(buf.ep_overkills[0])} Round={int(buf.ep_rounds[0])} "
                f"Return={float(buf.ep_returns[0]):+.3f} Len={int(buf.ep_lengths[0])} "
                f"Coins={int(buf.ep_coins[0])} ==="
            )
            break
    return lines


def analyze_strategy(
    policy: BatchPolicy,
    preset: str = "stage3_full_battle",
    num_episodes: int = 500,
    num_envs: int = 128,
    seed: int = 200_000,
) -> dict[str, float]:
    """Measure action usage frequencies (normalized per episode) across `num_episodes`."""
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    if not (0 <= seed < (1 << 64)):
        raise ValueError(f"seed must be in [0, 2^64), got {seed}")

    actual_envs = min(num_envs, num_episodes)
    env = ShotTrickVecEnv(num_envs=actual_envs, seed=seed, preset=preset, auto_reset=True)
    buf = StepBuffers.allocate(actual_envs)
    buf.observe(env)

    reset_hook = getattr(policy, "reset", None)
    if callable(reset_hook):
        reset_hook(actual_envs, seed=seed)
    done_hook = getattr(policy, "on_episode_done", None)
    has_done_hook = callable(done_hook)

    base_q, rem_q = divmod(num_episodes, actual_envs)
    quotas = np.full(actual_envs, base_q, dtype=np.int64)
    quotas[:rem_q] += 1
    completed = np.zeros(actual_envs, dtype=np.int64)

    counts = np.zeros(NUM_ACTIONS, dtype=np.int64)
    rng = np.random.default_rng((seed ^ 0xCAFE) & ((1 << 64) - 1))

    while np.any(completed < quotas):
        active = completed < quotas
        acts = np.ascontiguousarray(policy.act(buf.obs, buf.action_masks, rng), dtype=np.int64)
        for a in acts[active]:
            counts[int(a)] += 1
        buf.step(env, acts)

        episode_ended = buf.terminated | buf.truncated
        if has_done_hook and np.any(episode_ended):
            done_hook(episode_ended)
        done_active = episode_ended & active
        if np.any(done_active):
            completed[done_active] += 1

    grouped: Counter[str] = Counter()
    for aid, cnt in enumerate(counts):
        if cnt == 0:
            continue
        name = ACTION_NAMES[aid]
        # Collapse numeric glass/pair suffixes (PlayCheck(0..2) -> PlayCheck)
        # while keeping distinct DiscardTrick(<Trick>) categories intact!
        group = _NUMERIC_SUFFIX_RE.sub("", name)
        grouped[group] += int(cnt)

    return {k: v / float(num_episodes) for k, v in grouped.most_common()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay PGST matches and analyze AI strategy")
    parser.add_argument("--policy", type=str, required=True, help="Baseline name or .pt checkpoint")
    parser.add_argument("--preset", type=str, default="stage3_full_battle")
    parser.add_argument("--seed", type=int, default=200_000)
    parser.add_argument("--analyze-episodes", type=int, default=500)
    parser.add_argument("--max-print-steps", type=int, default=200)
    parser.add_argument("--no-replay", action="store_true")
    args = parser.parse_args()

    pol = load_policy(args.policy)
    if not args.no_replay:
        for line in replay_episode(
            pol, preset=args.preset, seed=args.seed, max_print_steps=args.max_print_steps
        ):
            print(line)

    if args.analyze_episodes > 0:
        stats = analyze_strategy(
            pol, preset=args.preset, num_episodes=args.analyze_episodes, seed=args.seed
        )
        print(f"\n=== Action Usage per Episode ({args.analyze_episodes} eps on {args.preset}) ===")
        for name, avg in stats.items():
            print(f"  {name:<26}: {avg:6.2f} / ep")


if __name__ == "__main__":
    main()
