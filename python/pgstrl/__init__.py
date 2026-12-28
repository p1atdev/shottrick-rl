"""pgstrl — High-performance Rust RL environment for PUKEY GODDESS SHOT TRICK (PGST)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pgstrl._pgst_py import (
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
    PgstVecEnv,
)
from pgstrl.buffers import StepBuffers

if TYPE_CHECKING:
    from pgstrl.gym_env import PgstEnv as PgstEnv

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
    "PgstVecEnv",
    "StepBuffers",
    "PgstEnv",
]


def __getattr__(name: str):
    if name == "PgstEnv":
        from pgstrl.gym_env import PgstEnv

        return PgstEnv
    raise AttributeError(f"module 'pgstrl' has no attribute {name!r}")
