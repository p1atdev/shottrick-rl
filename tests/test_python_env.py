"""Python integration tests & SPS benchmark for `shottrick` (PyO3 + Gymnasium)."""

from __future__ import annotations

import time

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import shottrick
from shottrick import (
    NUM_ACTIONS,
    OBS_DIM,
    OUTCOME_ONGOING,
    PRESETS,
    ShotTrickEnv,
    ShotTrickVecEnv,
    StepBuffers,
)


def _sample_legal_actions(masks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(masks.shape, dtype=np.float32)
    u = np.where(masks, u + 1.0, -1.0)
    return u.argmax(axis=1).astype(np.int64)


def test_constants_and_presets():
    assert OBS_DIM == 135
    assert NUM_ACTIONS == 48
    assert len(shottrick.ACTION_NAMES) == NUM_ACTIONS
    assert len(shottrick.TRICK_NAMES) == 10
    assert len(shottrick.FEMME_TRICK_NAMES) == 15
    assert len(shottrick.BOTTLE_NAMES) == 12
    assert "Hellmoth" in shottrick.BOTTLE_NAMES
    for expected in (
        "stage1_basic",
        "stage2_full_tricks",
        "stage3_full_battle",
        "stage4_99_showdowns",
        "early_battle",
        "straight_final",
        "strong_final",
        "showdown_r99",
        "asymmetric_dr",
    ):
        assert expected in PRESETS
    for p in PRESETS:
        env = ShotTrickVecEnv(num_envs=4, seed=1, preset=p)
        obs, masks = env.reset(seed=1)
        assert obs.shape == (4, OBS_DIM)
        assert masks.shape == (4, NUM_ACTIONS)
        assert np.all(np.isfinite(obs))
        assert np.all(masks.any(axis=1))

    # Verify asymmetric_dr actually randomizes player_limit (obs[9]*100) and femme_limit (obs[13]*100)
    dr_env = ShotTrickVecEnv(num_envs=128, seed=7, preset="asymmetric_dr")
    dr_obs, _ = dr_env.reset(seed=7)
    p_lims = np.rint(dr_obs[:, 9] * 100.0).astype(np.int64)
    f_lims = np.rint(dr_obs[:, 13] * 100.0).astype(np.int64)
    assert int(p_lims.min()) >= 15 and int(p_lims.max()) <= 50
    assert int(f_lims.min()) >= 15 and int(f_lims.max()) <= 387
    assert len(np.unique(p_lims)) >= 10
    assert len(np.unique(f_lims)) >= 25
    assert np.any(f_lims <= 40) and np.any(f_lims >= 250)


def test_vec_env_step_and_step_into_exact_equivalence_and_threads():
    n = 96
    env_a = ShotTrickVecEnv(num_envs=n, seed=123, preset="stage3_full_battle", num_threads=1)
    env_b = ShotTrickVecEnv(num_envs=n, seed=123, preset="stage3_full_battle", num_threads=4)

    obs_a, mask_a = env_a.reset(seed=123)
    buf = StepBuffers.allocate(n)
    buf.reset(env_b, seed=123)

    np.testing.assert_array_equal(obs_a, buf.obs)
    np.testing.assert_array_equal(mask_a, buf.action_masks)

    rng = np.random.default_rng(999)
    saw_final_obs = False
    for _ in range(120):
        acts = _sample_legal_actions(mask_a, rng)
        out_a = env_a.step(acts)
        buf.step(env_b, acts)

        obs_a = out_a["obs"]
        mask_a = out_a["action_masks"]

        np.testing.assert_array_equal(obs_a, buf.obs)
        np.testing.assert_array_equal(mask_a, buf.action_masks)
        np.testing.assert_array_equal(out_a["rewards"], buf.rewards)
        np.testing.assert_array_equal(out_a["terminated"], buf.terminated)
        np.testing.assert_array_equal(out_a["truncated"], buf.truncated)
        np.testing.assert_array_equal(out_a["has_final_obs"], buf.has_final_obs)
        if np.any(buf.has_final_obs):
            saw_final_obs = True
            done_idx = buf.has_final_obs
            np.testing.assert_array_equal(out_a["final_obs"][done_idx], buf.final_obs[done_idx])
        np.testing.assert_array_equal(out_a["ep_returns"], buf.ep_returns)
        np.testing.assert_array_equal(out_a["ep_lengths"], buf.ep_lengths)
        np.testing.assert_array_equal(out_a["ep_outcomes"], buf.ep_outcomes)
        np.testing.assert_array_equal(out_a["ep_overkills"], buf.ep_overkills)
        np.testing.assert_array_equal(out_a["ep_coins"], buf.ep_coins)
        np.testing.assert_array_equal(out_a["ep_rounds"], buf.ep_rounds)
    assert saw_final_obs


def test_vec_env_shape_contiguity_and_error_checks():
    env = ShotTrickVecEnv(num_envs=1, seed=1)
    env.reset(seed=1)

    # H1: Transposed 2D shapes with matching flat length MUST be rejected!
    bad_obs = np.zeros((OBS_DIM, 1), dtype=np.float32)
    bad_mask = np.zeros((NUM_ACTIONS, 1), dtype=np.bool_)
    with pytest.raises(ValueError, match="shape mismatch"):
        env.reset_into(bad_obs, np.zeros((1, NUM_ACTIONS), dtype=np.bool_))
    with pytest.raises(ValueError, match="shape mismatch"):
        env.reset_into(np.zeros((1, OBS_DIM), dtype=np.float32), bad_mask)

    # Fortran-contiguous and strided non-contiguous buffers must be rejected
    env2 = ShotTrickVecEnv(num_envs=2, seed=1)
    f_obs = np.asfortranarray(np.zeros((2, OBS_DIM), dtype=np.float32))
    with pytest.raises(ValueError, match="C-contiguous"):
        env2.reset_into(f_obs, np.zeros((2, NUM_ACTIONS), dtype=np.bool_))
    strided = np.zeros((4, OBS_DIM), dtype=np.float32)[::2]
    with pytest.raises(ValueError, match="C-contiguous"):
        env2.reset_into(strided, np.zeros((2, NUM_ACTIONS), dtype=np.bool_))

    with pytest.raises(ValueError):
        env2.step(np.array([-1, 0], dtype=np.int64))
    with pytest.raises(ValueError):
        env2.step(np.array([0, NUM_ACTIONS], dtype=np.int64))
    with pytest.raises(ValueError):
        env2.step(np.array([0], dtype=np.int64))
    with pytest.raises(ValueError):
        ShotTrickVecEnv(num_envs=0)
    with pytest.raises(ValueError):
        ShotTrickVecEnv(num_envs=2, num_threads=0)
    with pytest.raises(ValueError):
        ShotTrickVecEnv(num_envs=2, preset="does_not_exist")
    with pytest.raises(ValueError):
        StepBuffers.allocate(0)


def test_auto_reset_false_and_reset_slot():
    n = 4
    env = ShotTrickVecEnv(num_envs=n, seed=7, preset="stage1_basic", auto_reset=False)
    buf = StepBuffers.allocate(n)
    buf.reset(env, seed=7)
    rng = np.random.default_rng(7)

    # Step until at least one slot terminates
    finished_slots: set[int] = set()
    for _ in range(300):
        # Reset any finished slot before stepping again
        for idx in list(finished_slots):
            buf.reset_slot(env, idx)
            finished_slots.remove(idx)
            assert buf.action_masks[idx].any()

        acts = _sample_legal_actions(buf.action_masks, rng)
        buf.step(env, acts)
        done = np.flatnonzero(buf.terminated | buf.truncated)
        if len(done) > 0:
            idx = int(done[0])
            # Terminal slot has all-False mask and stepping it again fails atomically
            assert not buf.action_masks[idx].any()
            bad_acts = np.array(
                [
                    int(np.flatnonzero(buf.action_masks[i])[0])
                    if buf.action_masks[i].any()
                    else int(acts[i])
                    for i in range(n)
                ],
                dtype=np.int64,
            )
            with pytest.raises(ValueError, match="already terminal|terminal"):
                buf.step(env, bad_acts)
            for d in done:
                finished_slots.add(int(d))
            break
    assert len(finished_slots) > 0


def test_gym_env_multi_episode_seeding_and_check_env():
    env = ShotTrickEnv(preset="stage3_full_battle", seed=7, render_mode="ansi")
    with pytest.raises(RuntimeError):
        env.action_masks()

    # C1: Reset with seed=7 -> Ep A, then reset(seed=None) -> distinct Ep B,
    # and re-seeding seed=7 reproduces exact (Ep A, Ep B) sequence.
    obs_a1, info_a1 = env.reset(seed=7)
    obs_b1, _ = env.reset()
    obs_c1, _ = env.reset()
    assert not (np.array_equal(obs_a1, obs_b1) and np.array_equal(obs_b1, obs_c1))

    obs_a2, _ = env.reset(seed=7)
    obs_b2, _ = env.reset()
    np.testing.assert_array_equal(obs_a1, obs_a2)
    np.testing.assert_array_equal(obs_b1, obs_b2)
    assert isinstance(env.render(), str)

    # Play full episode accepting numpy 1-element action arrays too (L1)
    rng = np.random.default_rng(7)
    done = False
    steps = 0
    while not done:
        mask = env.action_masks()
        legal = np.flatnonzero(mask)
        act = np.array([legal[int(rng.integers(len(legal)))]], dtype=np.int64)
        obs, reward, terminated, truncated, info = env.step(act)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        done = terminated or truncated
        steps += 1
        assert steps < 2000

    assert "episode" in info
    assert info["episode"]["l"] == steps
    assert info["episode"]["outcome"] != OUTCOME_ONGOING or truncated
    with pytest.raises(RuntimeError):
        env.action_masks()
    with pytest.raises(RuntimeError):
        env.step(0)

    # Gymnasium official check_env passes cleanly with fallback_first_legal mode
    env_chk = ShotTrickEnv(preset="stage3_full_battle", illegal_action_mode="fallback_first_legal")
    check_env(env_chk, skip_render_check=True)


def test_python_vec_env_throughput():
    num_envs = 512
    iters = 500
    env = ShotTrickVecEnv(num_envs=num_envs, seed=42, preset="stage3_full_battle")
    buf = StepBuffers.allocate(num_envs)
    buf.reset(env, seed=42)
    rng = np.random.default_rng(42)

    t0 = time.perf_counter()
    episodes = 0
    for _ in range(iters):
        acts = _sample_legal_actions(buf.action_masks, rng)
        buf.step(env, acts)
        episodes += int(buf.has_final_obs.sum())
    elapsed = time.perf_counter() - t0
    sps = (num_envs * iters) / elapsed
    print(f"\nPython VecEnv.step_into ({num_envs} envs): {sps:,.0f} steps/sec ({episodes} episodes)")
    assert sps > 50_000
