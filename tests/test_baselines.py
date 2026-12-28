"""Tests for Phase 3 baseline policies and unbiased evaluation harness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import shottrick
from training import (
    ComboHeuristicPolicy,
    RandomPolicy,
    SafeGreedyPolicy,
    evaluate_policy,
    format_metrics_table,
)
from training.baselines import (
    ACT_ACCEPT_BOTTLES,
    ACT_ACCEPT_FT,
    ACT_BELL,
    ACT_BLESSING_BASE,
    ACT_BREAKTHROUGH,
    ACT_CHANGE_BOTTLES,
    ACT_CHANGE_FT,
    ACT_CHECK_BASE,
    ACT_COOL_OFF,
    ACT_DISCARD_BASE,
    ACT_DOPING,
    ACT_END_TRICK,
    ACT_HH_SPIR_BASE,
    ACT_HH_WATER_BASE,
    ACT_NEXT_ROUND,
    ACT_PICK_BASE,
    ACT_PICK_TWO_BASE,
    ACT_PUKEY_KISS,
    ACT_RESETTING,
    ACT_SKIP_5,
    ACT_SKIP_10,
    ACT_SMASH_BASE,
    ACT_TWO_HAND,
    FT_BRAIN_FOG,
    FT_DECREE,
    FT_DOUBLE,
    FT_FEMME_BLESSING,
    FT_HANGOVER,
    FT_LAST_CALL,
    FT_RESTRICTION,
    FT_TRICK_TAX,
    FT_TRIPLE,
    BatchPolicy,
)


def test_rust_python_constant_parity():
    names = shottrick.ACTION_NAMES
    assert names[ACT_ACCEPT_FT] == "AcceptFemmeTrick"
    assert names[ACT_CHANGE_FT] == "ChangeFemmeTrick"
    assert names[ACT_ACCEPT_BOTTLES] == "AcceptBottles"
    assert names[ACT_CHANGE_BOTTLES] == "ChangeBottles"
    assert names[ACT_END_TRICK] == "EndTrickPhase"
    assert names[ACT_CHECK_BASE] == "PlayCheck(0)"
    assert names[ACT_BLESSING_BASE] == "PlayBlessing(0)"
    assert names[ACT_HH_WATER_BASE] == "PlayHeavenHellWater(0)"
    assert names[ACT_HH_SPIR_BASE] == "PlayHeavenHellSpirytus(0)"
    assert names[ACT_TWO_HAND] == "PlayTwoHand"
    assert names[ACT_COOL_OFF] == "PlayCoolOff"
    assert names[ACT_BELL] == "PlayBellOfConfusion"
    assert names[ACT_BREAKTHROUGH] == "PlayBreakthrough"
    assert names[ACT_DOPING] == "PlayDoping"
    assert names[ACT_PUKEY_KISS] == "PlayPukeyKiss"
    assert names[ACT_RESETTING] == "PlayResettingShot"
    assert names[ACT_PICK_BASE] == "PickGlass(0)"
    assert names[ACT_PICK_TWO_BASE] == "PickTwoGlasses(0)"
    assert names[ACT_SMASH_BASE] == "SmashGlass(0)"
    assert names[ACT_DISCARD_BASE + 10] == "DiscardDevilLiver"
    assert names[ACT_DISCARD_BASE + 11] == "DiscardBadBuzz"
    assert names[ACT_NEXT_ROUND] == "NextRound"
    assert names[ACT_SKIP_5] == "Skip5Rounds"
    assert names[ACT_SKIP_10] == "Skip10Rounds"

    ft = shottrick.FEMME_TRICK_NAMES
    assert ft[FT_DOUBLE] == "Double"
    assert ft[FT_TRIPLE] == "Triple"
    assert ft[FT_BRAIN_FOG] == "BrainFog"
    assert ft[FT_LAST_CALL] == "LastCall"
    assert ft[FT_DECREE] == "Decree"
    assert ft[FT_TRICK_TAX] == "TrickTax"
    assert ft[FT_FEMME_BLESSING] == "FemmeBlessing"
    assert ft[FT_HANGOVER] == "Hangover"
    assert ft[FT_RESTRICTION] == "Restriction"


def test_eval_harness_determinism_and_baseline_strength():
    m1 = evaluate_policy(
        ComboHeuristicPolicy(), preset="stage2_full_tricks", num_episodes=200, num_envs=32, seed=555
    )
    m2 = evaluate_policy(
        ComboHeuristicPolicy(), preset="stage2_full_tricks", num_episodes=200, num_envs=32, seed=555
    )
    assert m1.win_rate == m2.win_rate
    assert m1.mean_return == m2.mean_return
    assert m1.mean_ep_len == m2.mean_ep_len
    assert 0.0 <= m1.win_rate_ci95_low <= m1.win_rate <= m1.win_rate_ci95_high <= 1.0

    results = []
    for preset in ("stage1_basic", "stage2_full_tricks", "stage3_full_battle"):
        r_rand = evaluate_policy(
            RandomPolicy(), preset=preset, num_episodes=400, num_envs=64, seed=777
        )
        r_safe = evaluate_policy(
            SafeGreedyPolicy(), preset=preset, num_episodes=400, num_envs=64, seed=777
        )
        r_combo = evaluate_policy(
            ComboHeuristicPolicy(), preset=preset, num_episodes=400, num_envs=64, seed=777
        )
        results.extend([r_rand, r_safe, r_combo])

        assert r_combo.win_rate > r_rand.win_rate + 0.12, f"{preset}: combo <= random"
        if preset == "stage1_basic":
            assert r_safe.win_rate > r_rand.win_rate + 0.25
            assert r_combo.win_rate >= r_safe.win_rate - 0.03
        else:
            assert r_combo.win_rate > r_safe.win_rate + 0.05, f"{preset}: combo <= safe"
        for m in (r_rand, r_safe, r_combo):
            total_p = m.win_rate + m.loss_rate + m.draw_rate + m.trunc_rate
            assert abs(total_p - 1.0) < 1e-6

    table = format_metrics_table(results)
    assert "stage3_full_battle" in table
    assert "Trunc%" in table


def test_eval_harness_edge_cases_and_custom_configs():
    # num_envs > num_episodes
    m_small = evaluate_policy(
        ComboHeuristicPolicy(), preset="stage4_99_showdowns", num_episodes=5, num_envs=32, seed=1
    )
    assert m_small.num_episodes == 5

    # Validation errors
    with pytest.raises(ValueError):
        evaluate_policy(RandomPolicy(), num_episodes=0)
    with pytest.raises(ValueError):
        evaluate_policy(RandomPolicy(), num_episodes=10, num_envs=0)
    with pytest.raises(ValueError):
        evaluate_policy(RandomPolicy(), num_episodes=10, seed=-1)

    # Truncation accounting + include_bayesian_features=false + max_coins!=999 + public_heuristic AI
    base_toml = Path("specs/default_config.toml").read_text(encoding="utf-8")
    trunc_toml = base_toml.replace("max_turns = 100", "max_turns = 1")
    m_trunc = evaluate_policy(
        SafeGreedyPolicy(), preset=None, config_toml=trunc_toml, num_episodes=20, num_envs=8, seed=3
    )
    assert m_trunc.trunc_rate > 0.5

    no_bayes_toml = (
        base_toml.replace("include_bayesian_features = true", "include_bayesian_features = false")
        .replace("max_coins = 999", "max_coins = 5000")
        .replace('ai_mode = "uniform_random"', 'ai_mode = "public_heuristic"')
    )
    m_nb = evaluate_policy(
        ComboHeuristicPolicy(),
        preset="stage1_basic",
        config_toml=no_bayes_toml,
        num_episodes=100,
        num_envs=16,
        seed=9,
    )
    assert m_nb.win_rate > 0.85

    # Stateful policy lifecycle hooks + terminal all-False mask safety
    class StatefulDummyPolicy:
        name = "stateful_dummy"

        def __init__(self) -> None:
            self.reset_calls = 0
            self.done_events = 0

        def reset(self, num_envs: int, seed: int = 0) -> None:
            self.reset_calls += 1
            self.num_envs = num_envs

        def on_episode_done(self, done_mask: np.ndarray) -> None:
            self.done_events += int(done_mask.sum())

        def act(self, obs: np.ndarray, action_masks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
            return action_masks.argmax(axis=1).astype(np.int32)  # Intentionally int32 to test coercion

    sp = StatefulDummyPolicy()
    assert isinstance(sp, BatchPolicy)
    evaluate_policy(sp, preset="stage1_basic", num_episodes=20, num_envs=8, seed=11)
    assert sp.reset_calls == 1
    assert sp.done_events >= 20

    # All-False terminal mask safety for both deterministic heuristics
    obs_zero = np.zeros((2, shottrick.OBS_DIM), dtype=np.float32)
    mask_zero = np.zeros((2, shottrick.NUM_ACTIONS), dtype=np.bool_)
    rng = np.random.default_rng(0)
    for pol in (SafeGreedyPolicy(), ComboHeuristicPolicy()):
        acts = pol.act(obs_zero, mask_zero, rng)
        assert acts.shape == (2,)
        assert acts.dtype == np.int64
