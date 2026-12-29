"""Phase 5 tests: 99 Showdowns progression, checkpoint compatibility, replay, and strategy analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from shottrick import NUM_ACTIONS, OBS_DIM, ShotTrickEnv, ShotTrickVecEnv, StepBuffers
from training import (
    ComboHeuristicPolicy,
    PPOConfig,
    PPOPolicy,
    RandomPolicy,
    evaluate_policy,
    format_metrics_table,
    train_ppo,
)
from training.html_replay import export_html_replay, record_episode, render_replay_html
from training.replay import analyze_strategy, load_policy, replay_episode


def test_99_showdowns_evaluation_and_gym_round_tracking():
    m_rand = evaluate_policy(
        RandomPolicy(), preset="stage4_99_showdowns", num_episodes=40, num_envs=16, seed=123
    )
    m_combo = evaluate_policy(
        ComboHeuristicPolicy(), preset="stage4_99_showdowns", num_episodes=40, num_envs=16, seed=123
    )
    assert m_combo.mean_round_reached > m_rand.mean_round_reached + 1.0
    table = format_metrics_table([m_rand, m_combo])
    assert "Rnd" in table

    # Single-env Gymnasium wrapper reports `round` in terminal info["episode"]
    env = ShotTrickEnv(preset="stage4_99_showdowns", seed=7)
    env.reset(seed=7)
    pol = ComboHeuristicPolicy()
    rng = np.random.default_rng(7)
    done = False
    info = {}
    while not done:
        mask = env.action_masks()
        obs_1 = env._buf.obs
        act = int(pol.act(obs_1, mask[None, :], rng)[0])
        _, _, term, trunc, info = env.step(act)
        done = term or trunc
    assert "episode" in info
    assert info["episode"]["round"] >= 1


def test_replay_and_strategy_analyzer_including_ppo_and_stateful_hooks(tmp_path: Path):
    pol = ComboHeuristicPolicy()
    lines = replay_episode(pol, preset="stage3_full_battle", seed=42, max_print_steps=5)
    assert len(lines) >= 3
    assert "Outcome=" in lines[-1] and "Truncated=" in lines[-1]
    assert "Bottles" in lines[1] or "ProposedFT" in lines[1] or "Glasses" in lines[1]

    stats = analyze_strategy(pol, preset="stage3_full_battle", num_episodes=40, num_envs=16, seed=42)
    assert "PickGlass" in stats
    assert all(v > 0.0 for v in stats.values())
    # Distinct DiscardTrick(<Trick>) keys must NOT collapse into bare "DiscardTrick"
    assert "DiscardTrick" not in stats

    # Parameter validation
    with pytest.raises(ValueError):
        analyze_strategy(pol, num_episodes=0)
    with pytest.raises(ValueError):
        analyze_strategy(pol, num_envs=0)
    with pytest.raises(ValueError):
        replay_episode(pol, seed=-1)

    # Stateful policy lifecycle hooks must be invoked in both replay_episode and analyze_strategy
    class StatefulTracker:
        name = "stateful_tracker"

        def __init__(self) -> None:
            self.resets: list[int] = []
            self.dones = 0

        def reset(self, num_envs: int, seed: int = 0) -> None:
            self.resets.append(num_envs)

        def on_episode_done(self, done_mask: np.ndarray) -> None:
            self.dones += int(done_mask.sum())

        def act(self, obs: np.ndarray, action_masks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
            return action_masks.argmax(axis=1).astype(np.int64)

    tracker = StatefulTracker()
    replay_episode(tracker, preset="stage1_basic", seed=5)
    assert tracker.resets == [1]
    assert tracker.dones == 1
    analyze_strategy(tracker, preset="stage1_basic", num_episodes=20, num_envs=8, seed=5)
    assert tracker.resets == [1, 8]
    assert tracker.dones >= 21

    # Fresh PPO checkpoint round-trip through load_policy / replay_episode / analyze_strategy
    cfg = PPOConfig(
        preset="stage1_basic",
        total_timesteps=2048,
        num_envs=32,
        num_steps=32,
        num_minibatches=4,
        update_epochs=1,
        hidden_dim=32,
        num_blocks=1,
        eval_interval_updates=1,
        eval_episodes=16,
        final_eval_episodes=16,
        eval_num_envs=16,
        device="cpu",
        save_dir=str(tmp_path / "ppo_p5"),
    )
    train_ppo(cfg)
    ckpt = tmp_path / "ppo_p5" / "best.pt"
    loaded = load_policy(str(ckpt), device="cpu")
    assert isinstance(loaded, PPOPolicy)
    rep = replay_episode(loaded, preset="stage1_basic", seed=11)
    assert rep[-1].startswith("=== END |")
    st = analyze_strategy(loaded, preset="stage1_basic", num_episodes=16, num_envs=8, seed=11)
    assert sum(st.values()) > 0.0

    # Verify seamless zero-padded upgrade from legacy Phase 4 (131, 45) MLP & (134, 48) MLP/DeepSets
    import torch
    from training import MaskedActorCritic

    leg_model = MaskedActorCritic(obs_dim=131, num_actions=45, hidden_dim=32, num_blocks=1)
    legacy_path = tmp_path / "legacy_131_45.pt"
    torch.save(
        {
            "arch": {"obs_dim": 131, "num_actions": 45, "hidden_dim": 32, "num_blocks": 1},
            "model_state_dict": leg_model.state_dict(),
        },
        legacy_path,
    )
    leg_pol = load_policy(str(legacy_path), device="cpu")
    assert leg_pol.model.obs_dim == OBS_DIM and leg_pol.model.num_actions == NUM_ACTIONS
    leg_rep = replay_episode(leg_pol, preset="stage3_full_battle", seed=200_000)
    assert leg_rep[-1].startswith("=== END |")

    leg134_model = MaskedActorCritic(obs_dim=134, num_actions=48, hidden_dim=32, num_blocks=1)
    legacy134_path = tmp_path / "legacy_134_48.pt"
    torch.save(
        {
            "arch": {
                "arch_type": "mlp",
                "obs_dim": 134,
                "num_actions": 48,
                "hidden_dim": 32,
                "num_blocks": 1,
            },
            "model_state_dict": leg134_model.state_dict(),
        },
        legacy134_path,
    )
    leg134_pol = load_policy(str(legacy134_path), device="cpu")
    assert leg134_pol.model.obs_dim == OBS_DIM and leg134_pol.model.num_actions == NUM_ACTIONS

    # Verify RoundTransition observation invariants (obs[0:7]==0, obs[91:130]==0, obs[132]==1)
    base_toml = Path("specs/default_config.toml").read_text(encoding="utf-8")
    rt_toml = base_toml.replace("auto_skip_trivial_phases = true", "auto_skip_trivial_phases = false")
    env_rt = ShotTrickVecEnv(num_envs=1, seed=1, preset="stage4_99_showdowns", config_toml=rt_toml)
    buf = StepBuffers.allocate(1)
    buf.observe(env_rt)
    assert buf.obs.shape == (1, OBS_DIM)
    assert buf.action_masks.shape == (1, NUM_ACTIONS)
    assert buf.obs[0, 134] == 1.0  # showdown_enabled
    assert buf.obs[0, 133] == 1.0  # initial_lives full

    # Structured inspect_slot + HTML replay exporter round-trip (baseline & PPO)
    snap = env_rt.inspect_slot(0)
    assert snap["round"] == 1
    assert snap["lives"] == 3
    assert snap["truncated"] is False
    assert snap["doping_pending_count"] == 0
    assert isinstance(snap["hand"], list)
    with pytest.raises(ValueError):
        env_rt.inspect_slot(1)

    rec_base = record_episode(pol, preset="stage1_basic", seed=11, initial_step=1)
    assert rec_base["meta"]["initial_index"] == 0
    assert rec_base["frames"][0]["value"] is None
    assert rec_base["frames"][-1].get("is_terminal") is True

    rec = record_episode(loaded, preset="stage1_basic", seed=11)
    assert rec["frames"][-1].get("is_terminal") is True
    assert isinstance(rec["frames"][0]["value"], float)
    assert len(rec["frames"][0]["top_actions"]) >= 1
    glass_frames = [f for f in rec["frames"] if f["state"].get("glasses")]
    assert glass_frames, "expected at least one frame with poured glasses"
    for g in glass_frames[0]["state"]["glasses"]:
        assert isinstance(g["rule_mult_applies"], bool)
        assert -99 <= g["true_abv"] <= 99
    html_out, _ = export_html_replay(
        loaded, tmp_path / "replay_test.html", preset="stage1_basic", seed=11
    )
    html_text = html_out.read_text(encoding="utf-8")
    assert "shottrick-rl Replay Viewer" in html_text
    assert render_replay_html(rec) == html_text

    # Script-tag & HTML comment injection safety in embedded JSON
    evil_rec = dict(rec)
    evil_rec["meta"] = {**rec["meta"], "policy_name": "<!--<script></script>"}
    evil_html = render_replay_html(evil_rec)
    assert "<!--<script></script>" not in evil_html
    assert "\\u003c!--\\u003cscript\\u003e\\u003c/script\\u003e" in evil_html
