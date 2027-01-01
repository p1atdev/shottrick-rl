from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

OBS_DIM: int
NUM_ACTIONS: int
OUTCOME_ONGOING: int
OUTCOME_WIN: int
OUTCOME_LOSS: int
OUTCOME_DRAW: int
ACTION_NAMES: list[str]
TRICK_NAMES: list[str]
FEMME_TRICK_NAMES: list[str]
BOTTLE_NAMES: list[str]
PRESETS: list[str]

class StepBatchDict(TypedDict):
    obs: NDArray[np.float32]
    action_masks: NDArray[np.bool_]
    rewards: NDArray[np.float32]
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]
    final_obs: NDArray[np.float32]
    has_final_obs: NDArray[np.bool_]
    ep_returns: NDArray[np.float32]
    ep_lengths: NDArray[np.uint32]
    ep_outcomes: NDArray[np.uint8]
    ep_overkills: NDArray[np.bool_]
    ep_coins: NDArray[np.int32]
    ep_rounds: NDArray[np.uint16]

class ShotTrickVecEnv:
    def __init__(
        self,
        num_envs: int,
        seed: int = 42,
        preset: str | None = None,
        config_path: str | None = None,
        config_toml: str | None = None,
        auto_reset: bool = True,
        num_threads: int | None = None,
        parallel_threshold: int = 64,
    ) -> None: ...
    @property
    def num_envs(self) -> int: ...
    @property
    def obs_dim(self) -> int: ...
    @property
    def num_actions(self) -> int: ...
    @property
    def auto_reset(self) -> bool: ...
    def reset(
        self, seed: int | None = None
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]: ...
    def reset_into(
        self,
        obs: NDArray[np.float32],
        action_masks: NDArray[np.bool_],
        seed: int | None = None,
    ) -> None: ...
    def observe_into(
        self,
        obs: NDArray[np.float32],
        action_masks: NDArray[np.bool_],
    ) -> None: ...
    def reset_slot(
        self, idx: int, seed: int | None = None
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]: ...
    def reset_slot_into(
        self,
        idx: int,
        obs: NDArray[np.float32],
        action_masks: NDArray[np.bool_],
        seed: int | None = None,
    ) -> None: ...
    def step_into(
        self,
        actions: NDArray[np.int64],
        obs: NDArray[np.float32],
        action_masks: NDArray[np.bool_],
        rewards: NDArray[np.float32],
        terminated: NDArray[np.bool_],
        truncated: NDArray[np.bool_],
        final_obs: NDArray[np.float32],
        has_final_obs: NDArray[np.bool_],
        ep_returns: NDArray[np.float32],
        ep_lengths: NDArray[np.uint32],
        ep_outcomes: NDArray[np.uint8],
        ep_overkills: NDArray[np.bool_],
        ep_coins: NDArray[np.int32],
        ep_rounds: NDArray[np.uint16],
    ) -> None: ...
    def step(self, actions: NDArray[np.int64]) -> StepBatchDict: ...
    def render_slot(self, idx: int = 0) -> str: ...
    def inspect_slot(self, idx: int = 0) -> dict[str, Any]: ...
    def export_public_state_json(self, idx: int = 0) -> str: ...

def encode_public_state_json(
    state_json: str,
    preset: str | None = None,
    config_path: str | None = None,
    config_toml: str | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], str]: ...
