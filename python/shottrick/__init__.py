"""shottrick — High-performance Rust RL environment for PUKEY GODDESS SHOT TRICK (PGST)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from shottrick._shottrick_py import (
    ACTION_NAMES,
    BOTTLE_NAMES,
    FEMME_TRICK_NAMES,
    NUM_ACTIONS,
    OBS_DIM,
    OUTCOME_DRAW,
    OUTCOME_LOSS,
    OUTCOME_ONGOING,
    OUTCOME_WIN,
    PRESETS,
    TRICK_NAMES,
    ShotTrickVecEnv,
    encode_public_state_json,
)
from shottrick.buffers import StepBuffers

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from shottrick.gym_env import ShotTrickEnv as ShotTrickEnv


def encode_public_state(
    state: dict[str, Any] | str,
    *,
    preset: str | None = None,
    config_path: str | None = None,
    config_toml: str | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], dict[str, Any]]:
    """Encode a `PublicState` dict or JSON string into exact `(obs[135], action_mask[48], summary)`."""
    payload = state if isinstance(state, str) else json.dumps(state)
    obs, mask, summary_json = encode_public_state_json(
        payload,
        preset=preset,
        config_path=config_path,
        config_toml=config_toml,
    )
    return obs, mask, json.loads(summary_json)


__all__ = [
    "ACTION_NAMES",
    "BOTTLE_NAMES",
    "FEMME_TRICK_NAMES",
    "NUM_ACTIONS",
    "OBS_DIM",
    "OUTCOME_DRAW",
    "OUTCOME_LOSS",
    "OUTCOME_ONGOING",
    "OUTCOME_WIN",
    "PRESETS",
    "TRICK_NAMES",
    "ShotTrickVecEnv",
    "StepBuffers",
    "ShotTrickEnv",
    "encode_public_state",
    "encode_public_state_json",
]


def __getattr__(name: str):
    if name == "ShotTrickEnv":
        from shottrick.gym_env import ShotTrickEnv

        return ShotTrickEnv
    raise AttributeError(f"module 'shottrick' has no attribute {name!r}")
