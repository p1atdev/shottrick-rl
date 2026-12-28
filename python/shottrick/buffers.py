"""Pre-allocated C-contiguous NumPy buffers for zero-allocation `ShotTrickVecEnv.step_into`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shottrick._shottrick_py import NUM_ACTIONS, OBS_DIM, ShotTrickVecEnv


@dataclass(slots=True)
class StepBuffers:
    """Reusable C-contiguous NumPy buffers for zero-allocation vectorized stepping.

    Note: `final_obs[i]` is only written on steps where `has_final_obs[i]` is `True`
    (to avoid unnecessary memory copies on active steps). Ignore `final_obs[i]` whenever
    `has_final_obs[i]` is `False`.
    """

    obs: np.ndarray
    action_masks: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    final_obs: np.ndarray
    has_final_obs: np.ndarray
    ep_returns: np.ndarray
    ep_lengths: np.ndarray
    ep_outcomes: np.ndarray
    ep_overkills: np.ndarray
    ep_coins: np.ndarray
    ep_rounds: np.ndarray

    @classmethod
    def allocate(cls, num_envs: int) -> StepBuffers:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        return cls(
            obs=np.zeros((num_envs, OBS_DIM), dtype=np.float32),
            action_masks=np.zeros((num_envs, NUM_ACTIONS), dtype=np.bool_),
            rewards=np.zeros((num_envs,), dtype=np.float32),
            terminated=np.zeros((num_envs,), dtype=np.bool_),
            truncated=np.zeros((num_envs,), dtype=np.bool_),
            final_obs=np.zeros((num_envs, OBS_DIM), dtype=np.float32),
            has_final_obs=np.zeros((num_envs,), dtype=np.bool_),
            ep_returns=np.zeros((num_envs,), dtype=np.float32),
            ep_lengths=np.zeros((num_envs,), dtype=np.uint32),
            ep_outcomes=np.zeros((num_envs,), dtype=np.uint8),
            ep_overkills=np.zeros((num_envs,), dtype=np.bool_),
            ep_coins=np.zeros((num_envs,), dtype=np.int32),
            ep_rounds=np.zeros((num_envs,), dtype=np.uint16),
        )

    def reset(self, env: ShotTrickVecEnv, seed: int | None = None) -> None:
        env.reset_into(self.obs, self.action_masks, seed=seed)

    def observe(self, env: ShotTrickVecEnv) -> None:
        env.observe_into(self.obs, self.action_masks)

    def reset_slot(self, env: ShotTrickVecEnv, idx: int, seed: int | None = None) -> None:
        env.reset_slot_into(idx, self.obs, self.action_masks, seed=seed)

    def step(self, env: ShotTrickVecEnv, actions: np.ndarray) -> None:
        env.step_into(
            actions,
            self.obs,
            self.action_masks,
            self.rewards,
            self.terminated,
            self.truncated,
            self.final_obs,
            self.has_final_obs,
            self.ep_returns,
            self.ep_lengths,
            self.ep_outcomes,
            self.ep_overkills,
            self.ep_coins,
            self.ep_rounds,
        )
