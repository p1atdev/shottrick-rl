"""shottrick — High-performance Rust RL environment for PUKEY GODDESS SHOT TRICK (PGST)."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
)
from shottrick.buffers import StepBuffers

if TYPE_CHECKING:
    from shottrick.gym_env import ShotTrickEnv as ShotTrickEnv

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
]


def __getattr__(name: str):
    if name == "ShotTrickEnv":
        from shottrick.gym_env import ShotTrickEnv

        return ShotTrickEnv
    raise AttributeError(f"module 'shottrick' has no attribute {name!r}")
