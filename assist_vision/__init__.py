"""Real-game screen perception and stateful PublicState tracking for PGST play-assist."""

from __future__ import annotations

from typing import Any

__all__ = [
    "FramePerception",
    "FrameReading",
    "GameStateTracker",
    "TrackerOutput",
    "normalize_frame_to_1080p",
]


def __getattr__(name: str) -> Any:
    if name in ("FramePerception", "FrameReading"):
        from assist_vision import perception

        return getattr(perception, name)
    if name in ("GameStateTracker", "TrackerOutput"):
        from assist_vision import tracker

        return getattr(tracker, name)
    if name == "normalize_frame_to_1080p":
        from assist_vision.rois import normalize_frame_to_1080p

        return normalize_frame_to_1080p
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
