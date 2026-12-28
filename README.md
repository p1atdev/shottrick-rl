# shottrick-rl

**`shottrick-rl`** provides **`shottrick`** — a standalone, zero-allocation Rust game engine + PyO3/NumPy vectorized RL environment — together with a shared Action-Masked PPO training & evaluation suite for **PUKEY GODDESS SHOT TRICK (PGST)**.

## Overview
- **Rust Core Engine (`crates/shottrick-core`)**:
  - Zero-allocation `Copy` game state with inline deterministic `Xoshiro256++` PRNG.
  - Full core battle rules: all 11 drinks (including dynamic `Astaquila`), all 10 Intoxication Tricks (`Lv1–Lv4` dynamic threshold scaling), `Devil's Liver` & `Bad Buzz` passives, all 15 Femme Tricks (up to 2 simultaneous), coin economy & rerolls, per-episode limit domain randomization, and **99 Showdowns** multi-round mode.
- **RL Environment (`crates/shottrick-env`, `crates/shottrick-py`, `python/shottrick`)**:
  - `OBS_DIM = 134` Markov observation vector with exact Bayesian posterior `U_pool` tracking and zero hidden-information leakage.
  - `NUM_ACTIONS = 48` phase-decomposed discrete action space with strict public-state Action Masking.
  - GIL-released Rayon parallel `ShotTrickVecEnv.step_into` with exact truncation `final_obs` preservation for PPO GAE, plus Gymnasium single-env wrapper (`ShotTrickEnv`) and structured `inspect_slot` viewer API.
- **Shared Training & Analysis Suite (`training/`)**:
  - Baseline policies (`baselines.py`), length-unbiased quota-balanced evaluator (`eval_harness.py`), Action-Masked PPO (`ppo.py` with `mlp` / `deepsets` models, custom `register_model` hook, CUDA AMP + `torch.compile`), 3-stage curriculum (`train_curriculum.py`), CLI replay (`replay.py`), and interactive HTML replay viewer (`html_replay.py`).

## Repository Layout
```text
shottrick-rl/
├── crates/
│   ├── shottrick-core/    # Deterministic Rust game engine & interactive CLI
│   ├── shottrick-env/     # Bayesian obs encoder, action mask, parallel VecEnv
│   └── shottrick-py/      # PyO3 + NumPy Python bindings
├── python/shottrick/      # Distributable Python package (`ShotTrickVecEnv`, `ShotTrickEnv`)
├── specs/                 # Rules spec, RL MDP spec, externalized `default_config.toml`
├── training/              # Shared baselines, eval harness, Maskable PPO, replay viewers
├── tests/                 # Python integration, baseline, PPO, and replay tests
└── exp/                   # Local untracked experiments (`exp/{0000}_{name}/`, gitignored)
```

## Quick Start

### 1. Build & Install `shottrick`
Requires Rust (`cargo`) and Python `>=3.10,<3.14` (recommended: `uv`).

```bash
uv venv --python 3.12
uv pip install maturin numpy gymnasium pytest torch
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release
```

Build standalone distributable wheel & sdist:
```bash
.venv/bin/maturin build -i .venv/bin/python --release --out dist
.venv/bin/maturin sdist --out dist
```

### 2. Python API
```python
import numpy as np
from shottrick import ShotTrickVecEnv, StepBuffers

env = ShotTrickVecEnv(num_envs=256, seed=42, preset="stage3_full_battle")
buf = StepBuffers.allocate(256)
buf.observe(env)

rng = np.random.default_rng(42)
for _ in range(1000):
    u = np.where(buf.action_masks, rng.random(buf.action_masks.shape) + 1.0, -1.0)
    buf.step(env, u.argmax(axis=1).astype(np.int64))
```

Single-environment Gymnasium usage:
```python
from shottrick import ShotTrickEnv

env = ShotTrickEnv(preset="stage3_full_battle", render_mode="ansi")
obs, info = env.reset(seed=42)
mask = env.action_masks()
```

### 3. Rust CLI & Benchmarks
```bash
# Interactive terminal play
cargo run --release --bin shottrick-cli -- --preset stage3_full_battle --seed 42

# Single-thread core engine benchmark
cargo run --release --bin shottrick-cli -- --bench 2000000 --preset stage3_full_battle

# Multi-thread Rust VecEnv benchmark
cargo run --release --bin shottrick-vec-bench -- 512 10000 stage3_full_battle
```

### 4. Training, Evaluation & Replays
*(Run from the repository root; `training/` is excluded from the standalone `shottrick` wheel.)*
```bash
# Evaluate baselines across presets
.venv/bin/python -m training.eval_harness --episodes 1000

# Train Action-Masked PPO (`--arch-type mlp|deepsets`, optional `--amp-dtype auto --compile`)
.venv/bin/python -m training.ppo --preset stage3_full_battle --arch-type deepsets --save-dir exp/0000_demo

# Run 3-stage curriculum training
.venv/bin/python -m training.train_curriculum --save-root exp/0000_curriculum

# Terminal replay / strategy analysis & interactive HTML replay export
.venv/bin/python -m training.replay --policy <checkpoint.pt> --preset stage3_full_battle
.venv/bin/python -m training.html_replay --policy <checkpoint.pt> --preset stage3_full_battle --find-win --out exp/0000_demo/replay.html
```

## Experiments & Configuration
- **Experiments (`exp/`)**: Place experiment-specific scripts, custom model prototypes (plugging in via `training.ppo.register_model`), artifacts, and result reports (`README.md`) under `exp/{0000}_{name}/`. The `exp/` directory is gitignored.
- **Rules Configuration**: All rule constants and curriculum/difficulty presets live in [specs/default_config.toml](specs/default_config.toml) and are documented in [specs/rules.md](specs/rules.md) and [specs/rl_interface.md](specs/rl_interface.md).
