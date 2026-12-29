"""Standalone interactive HTML replay viewer generator for `shottrick-rl`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from shottrick import ACTION_NAMES, ShotTrickVecEnv, StepBuffers
from training.baselines import BatchPolicy
from training.ppo import MaskedActorCritic, PPOPolicy
from training.replay import load_policy


def _policy_decision_details(
    policy: BatchPolicy,
    obs: np.ndarray,
    action_masks: np.ndarray,
    rng: np.random.Generator,
    top_k: int = 5,
) -> tuple[int, float | None, list[dict[str, Any]]]:
    """Return `(chosen_action_id, critic_value_or_none, top_k_action_probs)`."""
    if isinstance(policy, PPOPolicy):
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=policy.device)
            mask_t = torch.as_tensor(action_masks, dtype=torch.bool, device=policy.device)
            logits, value_t = policy.model.forward(obs_t)
            probs_t, _, _, masked_logits = MaskedActorCritic._masked_dist_tensors(logits, mask_t)
            probs = probs_t[0].cpu().numpy()
            val = float(value_t[0].item())
            if policy.deterministic:
                act = int(masked_logits[0].argmax().item())
            else:
                p = probs / max(float(probs.sum()), 1e-12)
                act = int(rng.choice(len(p), p=p))

        legal_ids = np.flatnonzero(action_masks[0])
        order = legal_ids[np.argsort(-probs[legal_ids])][:top_k]
        top_actions = [
            {
                "id": int(aid),
                "name": ACTION_NAMES[int(aid)],
                "prob": round(float(probs[int(aid)]), 4),
                "chosen": int(aid) == act,
            }
            for aid in order
        ]
        if not any(item["chosen"] for item in top_actions):
            top_actions.append(
                {
                    "id": act,
                    "name": ACTION_NAMES[act],
                    "prob": round(float(probs[act]), 4),
                    "chosen": True,
                }
            )
        return act, round(val, 4), top_actions

    act = int(np.ascontiguousarray(policy.act(obs, action_masks, rng), dtype=np.int64)[0])
    return act, None, [{"id": act, "name": ACTION_NAMES[act], "prob": 1.0, "chosen": True}]


def record_episode(
    policy: BatchPolicy,
    *,
    preset: str = "stage3_full_battle",
    seed: int = 200_000,
    config_path: str | None = None,
    config_toml: str | None = None,
    initial_step: int | None = None,
) -> dict[str, Any]:
    """Play a single match and record every step's full board state & AI probabilities.

    `initial_step` is 1-based (matching displayed Step numbers); omit to open on the climax step.
    """
    if not (0 <= seed < (1 << 64)):
        raise ValueError(f"seed must be in [0, 2^64), got {seed}")
    if initial_step is not None and initial_step < 1:
        raise ValueError(f"initial_step must be >= 1, got {initial_step}")

    env = ShotTrickVecEnv(
        num_envs=1,
        seed=seed,
        preset=preset,
        config_path=config_path,
        config_toml=config_toml,
        auto_reset=False,
    )
    buf = StepBuffers.allocate(1)
    buf.observe(env)

    reset_hook = getattr(policy, "reset", None)
    if callable(reset_hook):
        reset_hook(1, seed=seed)
    done_hook = getattr(policy, "on_episode_done", None)

    rng = np.random.default_rng((seed ^ 0xBEEF) & ((1 << 64) - 1))
    frames: list[dict[str, Any]] = []
    prev_summary_turn = 0
    best_climax_idx = 0
    best_climax_score = -1

    while True:
        state_before = env.inspect_slot(0)
        act, value, top_actions = _policy_decision_details(policy, buf.obs, buf.action_masks, rng)
        act_name = ACTION_NAMES[act]
        buf.step(env, np.array([act], dtype=np.int64))
        reward = round(float(buf.rewards[0]), 4)
        state_after = env.inspect_slot(0)

        turn_resolved = None
        lt = state_after.get("last_turn")
        if isinstance(lt, dict) and lt["turn"] != prev_summary_turn:
            prev_summary_turn = int(lt["turn"])
            turn_resolved = lt
            score = int(lt.get("femme_delta", 0)) * 2 + int(lt.get("kiss_transfer", 0))
            if score >= best_climax_score:
                best_climax_score = score
                best_climax_idx = len(frames)

        frames.append(
            {
                "step": len(frames) + 1,
                "state": state_before,
                "action_id": act,
                "action_name": act_name,
                "reward": reward,
                "value": value,
                "top_actions": top_actions,
                "turn_resolved": turn_resolved,
            }
        )

        if bool(buf.terminated[0] or buf.truncated[0]):
            if callable(done_hook):
                done_hook(np.array([True], dtype=np.bool_))
            frames.append(
                {
                    "step": len(frames) + 1,
                    "state": state_after,
                    "action_id": None,
                    "action_name": "MATCH END",
                    "reward": 0.0,
                    "value": None,
                    "top_actions": [],
                    "turn_resolved": turn_resolved,
                    "is_terminal": True,
                }
            )
            outcome = state_after["outcome"]
            overkill = bool(buf.ep_overkills[0])
            ep_return = round(float(buf.ep_returns[0]), 4)
            ep_len = int(buf.ep_lengths[0])
            ep_coins = int(buf.ep_coins[0])
            ep_round = int(buf.ep_rounds[0])
            truncated = bool(buf.truncated[0])
            break

    default_idx = (
        best_climax_idx
        if initial_step is None
        else max(0, min(initial_step - 1, len(frames) - 1))
    )
    return {
        "meta": {
            "policy_name": getattr(policy, "name", policy.__class__.__name__),
            "preset": preset,
            "seed": seed,
            "outcome": outcome,
            "overkill": overkill,
            "truncated": truncated,
            "ep_return": ep_return,
            "ep_length": ep_len,
            "final_coins": ep_coins,
            "final_round": ep_round,
            "initial_player_limit": frames[0]["state"]["player_limit"],
            "initial_femme_limit": frames[0]["state"]["femme_limit"],
            "climax_index": best_climax_idx,
            "initial_index": default_idx,
        },
        "frames": frames,
    }


def find_interesting_seed(
    policy: BatchPolicy,
    *,
    preset: str = "strong_final",
    start_seed: int = 200_000,
    max_search: int = 300,
    prefer_overkill: bool = True,
) -> int:
    """Search deterministically from `start_seed` for a winning (ideally overkill) seed."""
    if max_search < 1:
        raise ValueError(f"max_search must be >= 1, got {max_search}")
    if not (0 <= start_seed < (1 << 64)):
        raise ValueError(f"start_seed must be in [0, 2^64), got {start_seed}")

    best_win_seed: int | None = None
    best_win_score = -1
    for offset in range(max_search):
        seed = start_seed + offset
        if seed >= (1 << 64):
            break
        rec = record_episode(policy, preset=preset, seed=seed)
        meta = rec["meta"]
        if meta["outcome"] == "Win":
            max_dmg = max(
                (int(f["turn_resolved"]["femme_delta"]) for f in rec["frames"] if f.get("turn_resolved")),
                default=0,
            )
            score = (1000 if (prefer_overkill and meta["overkill"]) else 0) + max_dmg
            if score > best_win_score:
                best_win_score = score
                best_win_seed = seed
            if (not prefer_overkill or meta["overkill"]) and max_dmg >= 40:
                return seed
    if best_win_seed is not None:
        return best_win_seed
    return start_seed


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>shottrick-rl Replay Viewer</title>
<style>
:root {
  color-scheme: light dark;
  --st-fg-light: #18181b;
  --st-fg-dark: #f4f4f5;
  --st-muted-light: #52525b;
  --st-muted-dark: #a1a1aa;
  --st-card-light: #ffffff;
  --st-card-dark: #18181f;
  --st-sub-light: #f4f4f6;
  --st-sub-dark: #22222c;
  --st-border-light: #e4e4e7;
  --st-border-dark: #2e2e3a;
  --st-accent-light: #b91c1c;
  --st-accent-dark: #e11d48;
  --st-gold-light: #b45309;
  --st-gold-dark: #f59e0b;
  --st-ok-light: #15803d;
  --st-ok-dark: #34d399;
  --st-info-light: #0369a1;
  --st-info-dark: #38bdf8;

  --st-fg: var(--foreground, var(--st-fg-light));
  --st-muted: var(--muted-foreground, var(--st-muted-light));
  --st-card: var(--card, var(--st-card-light));
  --st-sub: var(--secondary, var(--st-sub-light));
  --st-border: var(--border, var(--st-border-light));
  --st-accent: var(--destructive, var(--st-accent-light));
  --st-primary: var(--primary, var(--st-accent-light));
  --st-gold: var(--warning, var(--st-gold-light));
  --st-ok: var(--success, var(--st-ok-light));
  --st-info: var(--info, var(--st-info-light));
  --st-chart: var(--chart-1, var(--st-info-light));
  --st-radius: var(--radius, 10px);
  --st-sans: var(--font-sans, system-ui, -apple-system, "Segoe UI", sans-serif);
  --st-mono: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);
}
@media (prefers-color-scheme: dark) {
  :root {
    --st-fg: var(--foreground, var(--st-fg-dark));
    --st-muted: var(--muted-foreground, var(--st-muted-dark));
    --st-card: var(--card, var(--st-card-dark));
    --st-sub: var(--secondary, var(--st-sub-dark));
    --st-border: var(--border, var(--st-border-dark));
    --st-accent: var(--destructive, var(--st-accent-dark));
    --st-primary: var(--primary, var(--st-accent-dark));
    --st-gold: var(--warning, var(--st-gold-dark));
    --st-ok: var(--success, var(--st-ok-dark));
    --st-info: var(--info, var(--st-info-dark));
    --st-chart: var(--chart-1, var(--st-info-dark));
  }
}
@supports (color: light-dark(white, black)) {
  :root {
    --st-fg: var(--foreground, light-dark(var(--st-fg-light), var(--st-fg-dark)));
    --st-muted: var(--muted-foreground, light-dark(var(--st-muted-light), var(--st-muted-dark)));
    --st-card: var(--card, light-dark(var(--st-card-light), var(--st-card-dark)));
    --st-sub: var(--secondary, light-dark(var(--st-sub-light), var(--st-sub-dark)));
    --st-border: var(--border, light-dark(var(--st-border-light), var(--st-border-dark)));
    --st-accent: var(--destructive, light-dark(var(--st-accent-light), var(--st-accent-dark)));
    --st-primary: var(--primary, light-dark(var(--st-accent-light), var(--st-accent-dark)));
    --st-gold: var(--warning, light-dark(var(--st-gold-light), var(--st-gold-dark)));
    --st-ok: var(--success, light-dark(var(--st-ok-light), var(--st-ok-dark)));
    --st-info: var(--info, light-dark(var(--st-info-light), var(--st-info-dark)));
    --st-chart: var(--chart-1, light-dark(var(--st-info-light), var(--st-info-dark)));
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  color: var(--st-fg);
  font-family: var(--st-sans);
  font-size: 13px;
  line-height: 1.45;
  accent-color: var(--st-primary);
}
.app {
  display: flex;
  flex-direction: column;
  gap: 10px;
  width: 100%;
  max-width: 728px;
  margin: 0 auto;
}
.panel {
  background: var(--st-card);
  border: 1px solid var(--st-border);
  border-radius: var(--st-radius);
  padding: 12px 14px;
}
.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.meta-left {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  background: var(--st-sub);
  border: 1px solid var(--st-border);
  font-family: var(--st-mono);
}
.pill.win { color: var(--st-ok); border-color: var(--st-ok); }
.pill.loss { color: var(--st-accent); border-color: var(--st-accent); }
.pill.ok { color: var(--st-gold); border-color: var(--st-gold); }
.pill.phase { color: var(--st-info); border-color: var(--st-info); }
.controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.btn {
  appearance: none;
  border: 1px solid var(--st-border);
  background: var(--st-sub);
  color: var(--st-fg);
  border-radius: 6px;
  padding: 4px 9px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  font-family: var(--st-sans);
}
.btn:hover { border-color: var(--st-primary); }
.btn:focus-visible { outline: 2px solid var(--ring, var(--st-primary)); outline-offset: 2px; }
.btn.primary {
  background: var(--st-primary);
  color: var(--primary-foreground, #ffffff);
  border-color: var(--st-primary);
}
.scrubber {
  flex: 1 1 160px;
  min-width: 120px;
  cursor: pointer;
}
.toggle-label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  user-select: none;
}
.grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}
@media (max-width: 560px) {
  .grid-2 { grid-template-columns: 1fr; }
}
.fighter-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 6px;
}
.fighter-name {
  font-weight: 700;
  font-size: 12px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.fighter-num {
  font-family: var(--st-mono);
  font-weight: 700;
  font-size: 15px;
}
.bar-track {
  position: relative;
  height: 10px;
  background: var(--st-sub);
  border-radius: 999px;
  overflow: hidden;
  border: 1px solid var(--st-border);
}
.bar-fill {
  height: 100%;
  border-radius: 999px;
  width: 0%;
}
@media (prefers-reduced-motion: no-preference) {
  .bar-fill { transition: width 0.18s ease-out; }
}
.bar-fill.player { background: var(--st-info); }
.bar-fill.player.warn { background: var(--st-gold); }
.bar-fill.player.danger { background: var(--st-accent); }
.bar-fill.femme { background: var(--st-accent); }
.bar-fill.femme.overkill { background: var(--st-gold); }
.tags {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 7px;
  min-height: 22px;
}
.tag {
  font-size: 11px;
  padding: 2px 7px;
  border-radius: 5px;
  background: var(--st-sub);
  border: 1px solid var(--st-border);
  font-family: var(--st-mono);
}
.tag.active-ft {
  border-color: var(--st-accent);
  background: var(--destructive-surface, color-mix(in srgb, var(--st-accent) 12%, transparent));
  color: var(--st-fg);
  font-weight: 600;
}
.tag.prop-ft {
  border-style: dashed;
  border-color: var(--st-gold);
  background: var(--warning-surface, color-mix(in srgb, var(--st-gold) 12%, transparent));
  color: var(--st-fg);
}
.tag.buff { border-color: var(--st-ok); color: var(--st-ok); font-weight: 600; }
.tag.debuff { border-color: var(--st-accent); color: var(--st-accent); }
.section-title {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--st-muted);
  margin: 0 0 8px 0;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.glasses-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}
@media (max-width: 480px) {
  .glasses-grid { grid-template-columns: 1fr; }
}
.glass-card {
  position: relative;
  border: 1px solid var(--st-border);
  border-radius: 8px;
  background: var(--st-sub);
  padding: 8px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
  text-align: center;
}
.glass-card.targeted {
  border-color: var(--st-gold);
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--st-gold) 35%, transparent);
}
.glass-idx {
  position: absolute;
  top: 5px;
  left: 7px;
  font-size: 10px;
  font-weight: 700;
  font-family: var(--st-mono);
  color: var(--st-muted);
}
.bless-badge {
  position: absolute;
  top: 5px;
  right: 7px;
  font-size: 10px;
  font-weight: 800;
  font-family: var(--st-mono);
  padding: 1px 5px;
  border-radius: 4px;
  background: #fbbf24;
  color: #18181b;
}
.glass-name {
  font-size: 12px;
  font-weight: 700;
}
.glass-abv {
  font-family: var(--st-mono);
  font-size: 12px;
  font-weight: 700;
}
.glass-god {
  font-family: var(--st-mono);
  font-size: 10px;
  color: var(--st-gold);
  border: 1px dashed var(--st-gold);
  border-radius: 4px;
  padding: 1px 5px;
}
.bottles-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
  align-items: center;
}
.hand-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.card-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border-radius: 6px;
  border: 1px solid var(--st-border);
  background: var(--st-sub);
  font-size: 11px;
  font-weight: 600;
}
.card-chip.ready { border-color: var(--st-info); }
.card-chip.locked { opacity: 0.55; }
.lv-badge {
  font-family: var(--st-mono);
  font-size: 10px;
  padding: 0 4px;
  border-radius: 4px;
  background: var(--st-card);
  border: 1px solid var(--st-border);
}
.action-banner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 10px;
  border-radius: 8px;
  background: var(--st-sub);
  border-left: 3px solid var(--st-primary);
}
.action-main {
  font-family: var(--st-mono);
  font-weight: 700;
  font-size: 13px;
}
.turn-log {
  margin-top: 8px;
  padding: 7px 10px;
  border-radius: 6px;
  background: var(--st-sub);
  border: 1px solid var(--st-border);
  font-size: 12px;
}
.prob-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.prob-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 74px 44px;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  font-family: var(--st-mono);
}
.prob-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.prob-name.chosen { font-weight: 700; color: var(--st-primary); }
.prob-track {
  height: 7px;
  border-radius: 999px;
  background: var(--st-sub);
  overflow: hidden;
}
.prob-fill {
  height: 100%;
  background: var(--st-muted);
  border-radius: 999px;
}
.prob-fill.chosen { background: var(--st-primary); }
.chart-wrap {
  width: 100%;
  height: 122px;
  cursor: pointer;
}
.chart-wrap svg {
  width: 100%;
  height: 122px;
  display: block;
}
.muted { color: var(--st-muted); font-size: 11px; }
@supports not (accent-color: red) {
  input[type="range"] {
    -webkit-appearance: none;
    appearance: none;
    background: transparent;
  }
  input[type="range"]::-webkit-slider-runnable-track {
    height: 6px;
    border-radius: 999px;
    background: linear-gradient(to right, var(--st-primary) var(--progress, 0%), var(--st-border) var(--progress, 0%));
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: var(--st-primary);
    margin-top: -4px;
  }
}
</style>
</head>
<body>
<div class="app">
  <div class="panel">
    <div class="topbar">
      <div class="meta-left" id="meta-pills"></div>
      <div class="meta-left" id="state-pills"></div>
    </div>
    <div class="controls" style="margin-top: 8px;">
      <button type="button" class="btn" id="btn-first" title="最初へ" aria-label="最初へ">⏮</button>
      <button type="button" class="btn" id="btn-prev" title="1ステップ前 (←)" aria-label="1ステップ前">◀</button>
      <button type="button" class="btn primary" id="btn-play">▶ Play</button>
      <button type="button" class="btn" id="btn-next" title="1ステップ次 (→)" aria-label="1ステップ次">▶</button>
      <button type="button" class="btn" id="btn-climax" title="クライマックスへ">🔥 見せ場</button>
      <button type="button" class="btn" id="btn-last" title="終局へ" aria-label="終局へ">⏭</button>
      <input type="range" id="scrubber" class="scrubber" min="0" max="0" value="0" aria-label="Replay step">
      <span class="pill" id="step-counter">1 / 1</span>
      <label class="toggle-label" for="god-view">
        <input type="checkbox" id="god-view" checked>
        <span>神視点</span>
      </label>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="fighter-head">
        <span class="fighter-name">Player</span>
        <span class="fighter-num" id="player-num">0 / 34</span>
      </div>
      <div class="bar-track"><div class="bar-fill player" id="player-bar"></div></div>
      <div class="tags" id="player-tags"></div>
    </div>
    <div class="panel">
      <div class="fighter-head">
        <span class="fighter-name">Femme Soule</span>
        <span class="fighter-num" id="femme-num">0 / 252</span>
      </div>
      <div class="bar-track"><div class="bar-fill femme" id="femme-bar"></div></div>
      <div class="tags" id="femme-tags"></div>
    </div>
  </div>

  <div class="panel">
    <div class="section-title">
      <span>Pandemonium Bar Table</span>
      <span id="table-hint" class="muted"></span>
    </div>
    <div class="glasses-grid" id="glasses-grid"></div>
    <div class="bottles-row" id="bottles-row"></div>
    <div style="margin-top: 10px;">
      <div class="section-title"><span>Hand (Intoxication Tricks)</span><span id="coins-text" class="muted"></span></div>
      <div class="hand-grid" id="hand-grid"></div>
    </div>
  </div>

  <div class="panel">
    <div class="action-banner">
      <div>
        <span class="muted">CHOSEN ACTION</span>
        <div class="action-main" id="chosen-action">-</div>
      </div>
      <div class="meta-left" id="step-metrics"></div>
    </div>
    <div class="turn-log" id="turn-log" style="display: none;"></div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <div class="section-title"><span>AI Policy Top-5</span><span class="muted">Masked Softmax</span></div>
      <div class="prob-list" id="prob-list"></div>
    </div>
    <div class="panel">
      <div class="section-title">
        <span>Critic Value V(s)</span>
        <span class="muted" id="val-readout">-</span>
      </div>
      <div class="chart-wrap" id="value-chart" title="クリックで該当ステップへ移動"></div>
    </div>
  </div>
</div>

<script id="replay-data" type="application/json">__REPLAY_JSON__</script>
<script>
(() => {
  const data = JSON.parse(document.getElementById("replay-data").textContent);
  const frames = data.frames;
  const meta = data.meta;

  let idx = Math.max(0, Math.min(meta.initial_index ?? 0, frames.length - 1));
  let timer = null;

  const scrubber = document.getElementById("scrubber");
  const godView = document.getElementById("god-view");
  const btnPlay = document.getElementById("btn-play");

  scrubber.max = String(Math.max(0, frames.length - 1));

  const BOTTLE_COLORS = {
    Water: "#38bdf8",
    HellSpirytus: "#ef4444",
    Hellmoth: "#2dd4bf",
    Astaquila: "#f59e0b",
    Hellquila: "#f97316",
    Belphemide: "#a855f7",
    SataVodka: "#e11d48",
    Mamontlow: "#d97706",
    Belzebabon: "#84cc16",
    Luciferbuxan: "#10b981",
    Leviavitt: "#6366f1",
    Asmolet: "#ec4899"
  };

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function targetedGlasses(actionName) {
    const m = actionName && actionName.match(/\((\d+)\)$/);
    if (!m) return new Set();
    const n = Number(m[1]);
    if (actionName.startsWith("PickTwoGlasses")) {
      const pairs = [[0, 1], [0, 2], [1, 2]];
      return new Set(pairs[n] || []);
    }
    if (
      actionName.startsWith("PickGlass") ||
      actionName.startsWith("PlayCheck") ||
      actionName.startsWith("PlayBlessing") ||
      actionName.startsWith("PlayHeavenHell") ||
      actionName.startsWith("SmashGlass")
    ) {
      return new Set([n]);
    }
    return new Set();
  }

  function makeGlassSvg(liquidColor, hidden, blessed) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 64 56");
    svg.setAttribute("width", "54");
    svg.setAttribute("height", "48");
    svg.setAttribute("aria-hidden", "true");

    const liquid = document.createElementNS(ns, "polygon");
    liquid.setAttribute("points", "17,22 47,22 43,48 21,48");
    liquid.setAttribute("fill", hidden ? "#64748b" : (liquidColor || "#f97316"));
    liquid.setAttribute("fill-opacity", hidden ? "0.35" : "0.78");
    svg.appendChild(liquid);

    const glass = document.createElementNS(ns, "polygon");
    glass.setAttribute("points", "13,8 51,8 45,51 19,51");
    glass.setAttribute("fill", "none");
    glass.setAttribute("stroke", blessed ? "#f59e0b" : "currentColor");
    glass.setAttribute("stroke-width", blessed ? "2.6" : "2");
    glass.setAttribute("stroke-linejoin", "round");
    svg.appendChild(glass);

    if (hidden) {
      const q = document.createElementNS(ns, "text");
      q.setAttribute("x", "32");
      q.setAttribute("y", "39");
      q.setAttribute("text-anchor", "middle");
      q.setAttribute("font-size", "16");
      q.setAttribute("font-weight", "800");
      q.setAttribute("fill", "currentColor");
      q.textContent = "?";
      svg.appendChild(q);
    }
    return svg;
  }

  function renderMetaPills() {
    const box = document.getElementById("meta-pills");
    box.replaceChildren();
    box.appendChild(el("span", "pill", `${meta.preset}`));
    box.appendChild(el("span", "pill", `${meta.policy_name}`));
    box.appendChild(el("span", "pill", `seed=${meta.seed}`));
    const outcomeText = meta.truncated ? "TRUNCATED" : String(meta.outcome || "UNKNOWN").toUpperCase();
    const oc = meta.truncated ? "ok" : (meta.outcome === "Win" ? "win" : (meta.outcome === "Loss" ? "loss" : ""));
    box.appendChild(el("span", `pill ${oc}`, outcomeText));
    if (meta.overkill) box.appendChild(el("span", "pill ok", "OVERKILL"));
  }

  function renderValueChart() {
    const wrap = document.getElementById("value-chart");
    wrap.replaceChildren();
    const pts = frames
      .map((f, i) => ({ i, v: f.value }))
      .filter((p) => typeof p.v === "number");
    if (pts.length === 0) {
      wrap.appendChild(el("div", "muted", "No critic values for this policy."));
      return;
    }

    const W = 320, H = 122, padL = 28, padR = 8, padT = 10, padB = 18;
    const minV = Math.min(-1.0, ...pts.map((p) => p.v));
    const maxV = Math.max(1.2, ...pts.map((p) => p.v));
    const maxI = Math.max(1, frames.length - 1);
    const sx = (i) => padL + (i / maxI) * (W - padL - padR);
    const sy = (v) => padT + ((maxV - v) / (maxV - minV || 1)) * (H - padT - padB);

    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    // Zero baseline
    const y0 = sy(0);
    const zeroLine = document.createElementNS(ns, "line");
    zeroLine.setAttribute("x1", String(padL));
    zeroLine.setAttribute("x2", String(W - padR));
    zeroLine.setAttribute("y1", y0.toFixed(1));
    zeroLine.setAttribute("y2", y0.toFixed(1));
    zeroLine.setAttribute("stroke", "currentColor");
    zeroLine.setAttribute("stroke-opacity", "0.22");
    zeroLine.setAttribute("stroke-dasharray", "3 3");
    svg.appendChild(zeroLine);

    for (const [label, val] of [["+1", 1.0], ["0", 0.0], ["-1", -1.0]]) {
      const t = document.createElementNS(ns, "text");
      t.setAttribute("x", "2");
      t.setAttribute("y", (sy(val) + 3).toFixed(1));
      t.setAttribute("font-size", "9");
      t.setAttribute("fill", "currentColor");
      t.setAttribute("opacity", "0.55");
      t.textContent = label;
      svg.appendChild(t);
    }

    const poly = document.createElementNS(ns, "polyline");
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", "var(--st-chart)");
    poly.setAttribute("stroke-width", "2");
    poly.setAttribute("points", pts.map((p) => `${sx(p.i).toFixed(1)},${sy(p.v).toFixed(1)}`).join(" "));
    svg.appendChild(poly);

    const cx = sx(idx);
    const curLine = document.createElementNS(ns, "line");
    curLine.setAttribute("x1", cx.toFixed(1));
    curLine.setAttribute("x2", cx.toFixed(1));
    curLine.setAttribute("y1", String(padT));
    curLine.setAttribute("y2", String(H - padB));
    curLine.setAttribute("stroke", "var(--st-gold)");
    curLine.setAttribute("stroke-width", "1.5");
    svg.appendChild(curLine);

    const curVal = frames[idx].value;
    if (typeof curVal === "number") {
      const dot = document.createElementNS(ns, "circle");
      dot.setAttribute("cx", cx.toFixed(1));
      dot.setAttribute("cy", sy(curVal).toFixed(1));
      dot.setAttribute("r", "4");
      dot.setAttribute("fill", "var(--st-gold)");
      svg.appendChild(dot);
    }

    svg.addEventListener("click", (ev) => {
      stopPlay();
      const ctm = svg.getScreenCTM();
      let svgX;
      if (ctm) {
        const pt = svg.createSVGPoint();
        pt.x = ev.clientX;
        pt.y = ev.clientY;
        svgX = pt.matrixTransform(ctm.inverse()).x;
      } else {
        const rect = svg.getBoundingClientRect();
        svgX = ((ev.clientX - rect.left) / (rect.width || 1)) * W;
      }
      const t = Math.max(0, Math.min(1, (svgX - padL) / (W - padL - padR)));
      idx = Math.round(t * maxI);
      render();
    });
    wrap.appendChild(svg);
  }

  function render() {
    if (!frames || frames.length === 0) {
      document.getElementById("step-counter").textContent = "0 / 0";
      document.getElementById("chosen-action").textContent = "No frames recorded";
      return;
    }
    idx = Math.max(0, Math.min(idx, frames.length - 1));
    const f = frames[idx];
    const st = f.state;

    scrubber.value = String(idx);
    if (!CSS.supports("accent-color", "auto")) {
      const pct = frames.length > 1 ? (idx / (frames.length - 1)) * 100 : 0;
      scrubber.style.setProperty("--progress", `${pct}%`);
    }
    document.getElementById("step-counter").textContent = `${idx + 1} / ${frames.length}`;

    const sp = document.getElementById("state-pills");
    sp.replaceChildren();
    if (st.round > 1 || st.lives > 0) sp.appendChild(el("span", "pill", `R${st.round}`));
    sp.appendChild(el("span", "pill", `Turn ${st.turn}`));
    sp.appendChild(el("span", "pill phase", st.phase));
    if (st.abv_mult > 1) sp.appendChild(el("span", "pill loss", `ABV ×${st.abv_mult}`));
    if (st.lives > 0) sp.appendChild(el("span", "pill", `🕯 ${st.lives}`));

    // Player & Femme gauges
    document.getElementById("player-num").textContent = `${st.player_intox} / ${st.player_limit}`;
    const pRatio = st.player_limit > 0 ? Math.min(100, (st.player_intox / st.player_limit) * 100) : 100;
    const pBar = document.getElementById("player-bar");
    pBar.style.width = `${pRatio.toFixed(1)}%`;
    pBar.className = "bar-fill player" + (pRatio >= 80 ? " danger" : (pRatio >= 55 ? " warn" : ""));

    const pTags = document.getElementById("player-tags");
    pTags.replaceChildren();
    if (st.livers > 0) pTags.appendChild(el("span", "tag buff", `Liver×${st.livers} (-${st.liver_reduce})`));
    if (st.doping_pending_count > 0) {
      pTags.appendChild(el("span", "tag buff", `Doping×${st.doping_pending_count} (-${st.doping_pending_reduce} next)`));
    }
    if (st.bad_buzz > 0) pTags.appendChild(el("span", "tag debuff", `BadBuzz×${st.bad_buzz} (+${st.bad_buzz_add})`));
    if (st.bell_played_lv > 0) pTags.appendChild(el("span", "tag buff", `Bell Lv${st.bell_played_lv}`));
    if (st.pukey_kiss_active_lv > 0) pTags.appendChild(el("span", "tag buff", `Kiss Lv${st.pukey_kiss_active_lv}`));
    if (st.two_hand_played_lv > 0) pTags.appendChild(el("span", "tag buff", `TwoHand Lv${st.two_hand_played_lv}`));
    if (st.breakthrough_played_lv > 0) pTags.appendChild(el("span", "tag buff", `Breakthrough Lv${st.breakthrough_played_lv}`));
    if (pTags.childElementCount === 0) pTags.appendChild(el("span", "muted", "No active buffs"));

    const okThresh = st.femme_limit + st.overkill_margin;
    document.getElementById("femme-num").textContent = `${st.femme_intox} / ${st.femme_limit}`;
    const fRatio = st.femme_limit > 0 ? Math.min(100, (st.femme_intox / st.femme_limit) * 100) : 100;
    const fBar = document.getElementById("femme-bar");
    fBar.style.width = `${fRatio.toFixed(1)}%`;
    fBar.className = "bar-fill femme" + (st.femme_intox >= okThresh ? " overkill" : "");

    const fTags = document.getElementById("femme-tags");
    fTags.replaceChildren();
    for (const ft of st.active_femme_tricks || []) {
      const txt = ft === "Restriction" && st.restricted_trick ? `Restriction(${st.restricted_trick})` : ft;
      fTags.appendChild(el("span", "tag active-ft", `Active: ${txt}`));
    }
    for (const ft of st.proposed_femme_tricks || []) {
      fTags.appendChild(el("span", "tag prop-ft", `Proposed: ${ft}`));
    }
    if (fTags.childElementCount === 0) fTags.appendChild(el("span", "muted", "No Femme Trick active"));

    // Glasses & offered bottles
    const gGrid = document.getElementById("glasses-grid");
    gGrid.replaceChildren();
    const targetSet = targetedGlasses(f.action_name);
    const glasses = st.glasses || [];
    const showGod = godView.checked;
    document.getElementById("table-hint").textContent =
      glasses.length > 0
        ? (showGod ? "神視点ON: 未公開グラスの中身も透視中" : "プレイヤー視点: 未公開はベイズ期待値表示")
        : `Phase: ${st.phase}`;

    if (glasses.length > 0) {
      for (const g of glasses) {
        const card = el("div", "glass-card" + (targetSet.has(g.index) ? " targeted" : ""));
        card.appendChild(el("span", "glass-idx", `G${g.index}`));
        if (g.blessing_mult > 1) {
          card.appendChild(el("span", "bless-badge", `×${g.blessing_mult}`));
        } else if (st.abv_mult > 1 && g.rule_mult_applies === false) {
          card.appendChild(el("span", "bless-badge", "入替 ×1"));
        }
        const revealLiquid = g.revealed || showGod;
        card.appendChild(makeGlassSvg(BOTTLE_COLORS[g.true_bottle], !revealLiquid, g.blessing_mult > 1));
        card.appendChild(el("div", "glass-name", g.revealed ? g.public_bottle : "Unrevealed (???)"));
        const abvTxt = g.revealed
          ? `${g.public_abv >= 0 ? "+" : ""}${g.public_abv} ABV`
          : `E[ABV] ${g.expected_abv >= 0 ? "+" : ""}${g.expected_abv.toFixed(1)}`;
        card.appendChild(el("div", "glass-abv", abvTxt));
        if (!g.revealed && showGod) {
          card.appendChild(
            el("div", "glass-god", `真: ${g.true_bottle} (${g.true_abv >= 0 ? "+" : ""}${g.true_abv})`)
          );
        }
        gGrid.appendChild(card);
      }
    } else {
      const empty = el("div", "muted", st.phase === "Terminal" ? `試合終了 (${st.outcome})` : "グラス配膳前フェーズ");
      empty.style.gridColumn = "1 / -1";
      gGrid.appendChild(empty);
    }

    const bRow = document.getElementById("bottles-row");
    bRow.replaceChildren();
    if ((st.offered_bottles || []).length > 0) {
      bRow.appendChild(el("span", "muted", "Offered Bottles:"));
      for (const b of st.offered_bottles) {
        bRow.appendChild(el("span", "tag", `${b.name} (${b.base_abv >= 0 ? "+" : ""}${b.base_abv})`));
      }
    }

    // Hand & coins
    document.getElementById("coins-text").textContent =
      `Coins: ${st.coins} | Free Bottle Reroll: ${st.free_bottle_changes_left}`;
    const hGrid = document.getElementById("hand-grid");
    hGrid.replaceChildren();
    if ((st.hand || []).length > 0) {
      for (const h of st.hand) {
        const chip = el("span", "card-chip " + (h.level > 0 ? "ready" : "locked"));
        chip.appendChild(document.createTextNode(`${h.name} ×${h.count} `));
        chip.appendChild(el("span", "lv-badge", h.level > 0 ? `Lv${h.level}` : "Locked"));
        hGrid.appendChild(chip);
      }
    } else {
      hGrid.appendChild(el("span", "muted", "Hand empty"));
    }

    // Chosen action & turn resolution log
    document.getElementById("chosen-action").textContent = f.action_name;
    const sm = document.getElementById("step-metrics");
    sm.replaceChildren();
    if (!f.is_terminal) {
      sm.appendChild(el("span", "pill", `rew ${f.reward >= 0 ? "+" : ""}${f.reward.toFixed(3)}`));
    }
    if (typeof f.value === "number") {
      sm.appendChild(el("span", "pill phase", `V=${f.value >= 0 ? "+" : ""}${f.value.toFixed(3)}`));
      document.getElementById("val-readout").textContent = `V = ${f.value >= 0 ? "+" : ""}${f.value.toFixed(3)}`;
    } else {
      document.getElementById("val-readout").textContent = "-";
    }

    const tLog = document.getElementById("turn-log");
    if (f.turn_resolved) {
      const tr = f.turn_resolved;
      const details = [
        `Player [${tr.player_bottles.join(", ") || "Skip"}] (${tr.player_delta >= 0 ? "+" : ""}${tr.player_delta})`,
        `Femme [${tr.femme_bottles.join(", ") || "None"}] (${tr.femme_delta >= 0 ? "+" : ""}${tr.femme_delta})`
      ];
      if (tr.kiss_transfer > 0) details.push(`PukeyKiss転嫁 +${tr.kiss_transfer}`);
      if (tr.bell_succeeded !== null) details.push(`錯乱の鐘 ${tr.bell_succeeded ? "成功" : "失敗"}`);
      if (tr.two_hand_halved) details.push("両手半減発動");
      if (tr.smashed_glass !== null) details.push(`破壊 G${tr.smashed_glass}`);
      if (tr.last_call_saved_femme) details.push("LastCall発動(ファム耐え)");
      if (tr.femme_blessing_penalized) details.push("FemmeBlessing上限-10");
      tLog.textContent = `Turn ${tr.turn} 飲み合い結果: ${details.join("  |  ")}`;
      tLog.style.display = "block";
    } else {
      tLog.style.display = "none";
    }

    // Policy Top-5
    const pList = document.getElementById("prob-list");
    pList.replaceChildren();
    if ((f.top_actions || []).length > 0) {
      for (const a of f.top_actions) {
        const row = el("div", "prob-row");
        row.appendChild(el("span", "prob-name" + (a.chosen ? " chosen" : ""), a.name));
        const trk = el("div", "prob-track");
        const fill = el("div", "prob-fill" + (a.chosen ? " chosen" : ""));
        fill.style.width = `${Math.max(1, a.prob * 100).toFixed(1)}%`;
        trk.appendChild(fill);
        row.appendChild(trk);
        row.appendChild(el("span", "", `${(a.prob * 100).toFixed(1)}%`));
        pList.appendChild(row);
      }
    } else {
      pList.appendChild(el("span", "muted", "Terminal frame"));
    }

    renderValueChart();
  }

  function stopPlay() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
      btnPlay.textContent = "▶ Play";
    }
  }

  function togglePlay() {
    if (timer !== null) {
      stopPlay();
      return;
    }
    if (frames.length <= 1) return;
    if (idx >= frames.length - 1) {
      idx = 0;
      render();
    }
    btnPlay.textContent = "⏸ Pause";
    timer = setInterval(() => {
      if (idx >= frames.length - 1) {
        stopPlay();
        return;
      }
      idx += 1;
      render();
    }, 650);
  }

  document.getElementById("btn-first").addEventListener("click", () => { stopPlay(); idx = 0; render(); });
  document.getElementById("btn-prev").addEventListener("click", () => { stopPlay(); idx = Math.max(0, idx - 1); render(); });
  document.getElementById("btn-next").addEventListener("click", () => { stopPlay(); idx = Math.min(frames.length - 1, idx + 1); render(); });
  document.getElementById("btn-climax").addEventListener("click", () => {
    stopPlay();
    idx = Math.max(0, Math.min(meta.climax_index ?? 0, Math.max(0, frames.length - 1)));
    render();
  });
  document.getElementById("btn-last").addEventListener("click", () => { stopPlay(); idx = Math.max(0, frames.length - 1); render(); });
  btnPlay.addEventListener("click", togglePlay);
  scrubber.addEventListener("input", () => { stopPlay(); idx = Number(scrubber.value); render(); });
  godView.addEventListener("change", render);

  document.addEventListener("keydown", (ev) => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (
      ev.target &&
      (["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(ev.target.tagName) || ev.target.isContentEditable)
    ) {
      return;
    }
    if (ev.key === "ArrowLeft") { stopPlay(); idx = Math.max(0, idx - 1); render(); }
    else if (ev.key === "ArrowRight") { stopPlay(); idx = Math.min(frames.length - 1, idx + 1); render(); }
    else if (ev.key === " ") { ev.preventDefault(); togglePlay(); }
  });

  renderMetaPills();
  render();
})();
</script>
</body>
</html>
"""


def render_replay_html(recording: dict[str, Any]) -> str:
    """Serialize a `record_episode` dictionary into a self-contained HTML replay viewer."""
    safe_json = (
        json.dumps(recording, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return _HTML_TEMPLATE.replace("__REPLAY_JSON__", safe_json)


def export_html_replay(
    policy: BatchPolicy,
    output_path: str | Path,
    *,
    preset: str = "stage3_full_battle",
    seed: int = 200_000,
    find_win: bool = False,
    max_search: int = 300,
    initial_step: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    chosen_seed = (
        find_interesting_seed(policy, preset=preset, start_seed=seed, max_search=max_search)
        if find_win
        else seed
    )
    recording = record_episode(policy, preset=preset, seed=chosen_seed, initial_step=initial_step)
    html = render_replay_html(recording)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out, recording


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an interactive HTML replay viewer for PGST")
    parser.add_argument("--policy", type=str, required=True, help="Baseline name or .pt checkpoint")
    parser.add_argument("--policy-name", type=str, default=None, help="Override display name in header")
    parser.add_argument("--preset", type=str, default="strong_final")
    parser.add_argument("--seed", type=int, default=200_000)
    parser.add_argument("--find-win", action="store_true", help="Search from --seed for a winning match")
    parser.add_argument("--max-search", type=int, default=300)
    parser.add_argument("--out", type=str, default="runs/replay.html")
    args = parser.parse_args()

    pol = load_policy(args.policy)
    if args.policy_name:
        pol.name = args.policy_name
    elif isinstance(pol, PPOPolicy) and pol.name in ("best", "latest"):
        parent = Path(args.policy).parent.name
        if parent:
            pol.name = parent
    out_path, rec = export_html_replay(
        pol,
        args.out,
        preset=args.preset,
        seed=args.seed,
        find_win=args.find_win,
        max_search=args.max_search,
    )
    m = rec["meta"]
    print(
        f"Exported {out_path} | preset={m['preset']} seed={m['seed']} "
        f"outcome={m['outcome']} overkill={m['overkill']} steps={m['ep_length']} "
        f"return={m['ep_return']:+.3f} climax_step={m['climax_index'] + 1}"
    )


if __name__ == "__main__":
    main()
