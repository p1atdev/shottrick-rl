"""Standard Gymnasium single-environment wrapper around `ShotTrickVecEnv(num_envs=1)`."""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from shottrick._shottrick_py import NUM_ACTIONS, OBS_DIM, ShotTrickVecEnv
from shottrick.buffers import StepBuffers


class ShotTrickEnv(gym.Env[np.ndarray, int | np.integer]):
    """Single-instance Gymnasium environment for PUKEY GODDESS SHOT TRICK (PGST)."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        preset: str | None = None,
        config_path: str | None = None,
        config_toml: str | None = None,
        seed: int = 42,
        render_mode: str | None = None,
        illegal_action_mode: Literal["raise", "fallback_first_legal"] = "raise",
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode: {render_mode!r}")
        if illegal_action_mode not in ("raise", "fallback_first_legal"):
            raise ValueError(f"unsupported illegal_action_mode: {illegal_action_mode!r}")

        self.render_mode = render_mode
        self._default_seed = seed
        self._illegal_action_mode = illegal_action_mode
        self._vec = ShotTrickVecEnv(
            num_envs=1,
            seed=seed,
            preset=preset,
            config_path=config_path,
            config_toml=config_toml,
            auto_reset=False,
        )
        self._buf = StepBuffers.allocate(1)
        self._act = np.zeros((1,), dtype=np.int64)
        self._needs_reset = True

        # Finite wide bounds cover extreme blessed/Triple/low-limit ratios cleanly (H2).
        self.observation_space = spaces.Box(
            low=-1e4,
            high=1e4,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

    def action_masks(self) -> np.ndarray:
        """Return boolean action mask of shape `(NUM_ACTIONS,)` (SB3 MaskablePPO compatible)."""
        if self._needs_reset:
            raise RuntimeError("ShotTrickEnv.action_masks() called before reset() or after episode ended")
        return self._buf.action_masks[0].copy()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        # C1: Seed `self.np_random` once from `_default_seed` if unseeded, and draw a fresh
        # episode seed per `reset()` so `reset(seed=None)` never replays episode 0 forever.
        if seed is None and self._np_random is None:
            seed = self._default_seed
        super().reset(seed=seed)
        ep_seed = int.from_bytes(self.np_random.bytes(8), "little")
        self._buf.reset(self._vec, seed=ep_seed)
        self._needs_reset = False
        return self._buf.obs[0].copy(), {
            "action_mask": self._buf.action_masks[0].copy(),
        }

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._needs_reset:
            raise RuntimeError("ShotTrickEnv.step() called before reset() or after episode ended")
        act_id = int(np.asarray(action).item())
        if (
            self._illegal_action_mode == "fallback_first_legal"
            and (act_id < 0 or act_id >= NUM_ACTIONS or not self._buf.action_masks[0, act_id])
        ):
            legal = np.flatnonzero(self._buf.action_masks[0])
            act_id = int(legal[0])
        self._act[0] = act_id
        self._buf.step(self._vec, self._act)
        terminated = bool(self._buf.terminated[0])
        truncated = bool(self._buf.truncated[0])
        if terminated or truncated:
            self._needs_reset = True
        info: dict[str, Any] = {
            "action_mask": self._buf.action_masks[0].copy(),
        }
        if terminated or truncated:
            info["episode"] = {
                "r": float(self._buf.ep_returns[0]),
                "l": int(self._buf.ep_lengths[0]),
                "outcome": int(self._buf.ep_outcomes[0]),
                "overkill": bool(self._buf.ep_overkills[0]),
                "coins": int(self._buf.ep_coins[0]),
                "round": int(self._buf.ep_rounds[0]),
            }
        return (
            self._buf.obs[0].copy(),
            float(self._buf.rewards[0]),
            terminated,
            truncated,
            info,
        )

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            return self._vec.render_slot(0)
        return None
