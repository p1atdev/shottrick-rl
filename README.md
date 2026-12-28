# shottrick-rl — Ultra-Fast Rust RL Environment & Maskable PPO for PUKEY GODDESS SHOT TRICK (PGST)

`shottrick-rl` provides **`shottrick`** — a standalone, zero-allocation Rust game engine + PyO3/NumPy vectorized RL environment — together with an Action-Masked PPO training suite for **PUKEY GODDESS SHOT TRICK (PGST)**.

## Highlights
- **Zero-Allocation Deterministic Rust Core (`shottrick-core`)**:
  - Inline `Copy` `Xoshiro256++` PRNG (`GameState` < 256 bytes, bit-identical across threads & platforms).
  - Full core battle rules: all 11 drinks (including dynamic `Astaquila`), all 10 Intoxication Tricks (`Lv1–Lv4` dynamic threshold scaling), `Devil's Liver` & `Bad Buzz` passives, all 15 Femme Tricks (up to 2 simultaneous), coin economy & rerolls, and **99 Showdowns** multi-round mode (candles, HP scaling `30 → 387`, 5/10-round coin skips).
  - Single-thread throughput: **~5.7M steps/sec**.
- **Parallel Vectorized RL Environment (`shottrick-env` + `shottrick-py`)**:
  - `OBS_DIM = 134` Markov observation vector with exact Bayesian posterior `U_pool` tracking (`Check` + `Heaven & Hell` safe) and zero hidden-information leakage.
  - `NUM_ACTIONS = 48` phase-decomposed discrete action space with strict public-state Action Masking.
  - GIL-released Rayon parallel `ShotTrickVecEnv.step_into` with exact truncation `final_obs` preservation for PPO GAE: **~3.35M steps/sec (Rust)** / **~2.0M+ steps/sec (Python)**.
  - Standard Gymnasium single-env wrapper (`ShotTrickEnv`) passing `gymnasium.utils.env_checker.check_env`.
- **Action-Masked PPO + 3-Stage Curriculum (`training/`)**:
  - On `stage3_full_battle` (2 simultaneous Femme Tricks, Femme Limit 60 vs Player 50), a 4-minute CPU curriculum run achieves **94.4% win rate / 60.4% overkill rate** vs **59.4% win / 16.9% overkill** for our hand-engineered combo heuristic (`+35.0%` win rate).

---

## Quick Start

### 1. Build & Install the Python Package (`shottrick`)
Requires Rust (`cargo`) and Python `>=3.10,<3.14` (recommended: `uv`).

```bash
uv venv --python 3.12
uv pip install maturin numpy gymnasium pytest torch
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release
```

Build standalone distributable artifacts (wheel + sdist):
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
    # Pick random legal action per env
    u = np.where(buf.action_masks, rng.random(buf.action_masks.shape) + 1.0, -1.0)
    actions = u.argmax(axis=1).astype(np.int64)
    buf.step(env, actions)
```

Single-environment Gymnasium usage:
```python
from shottrick import ShotTrickEnv

env = ShotTrickEnv(preset="stage3_full_battle", render_mode="ansi")
obs, info = env.reset(seed=42)
mask = env.action_masks()
```

### 3. Interactive Rust CLI & Benchmarks
```bash
# Play manually in your terminal
cargo run --release --bin shottrick-cli -- --preset stage3_full_battle --seed 42

# Single-thread core engine benchmark
cargo run --release --bin shottrick-cli -- --bench 2000000 --preset stage3_full_battle

# Multi-thread Rust VecEnv benchmark (512 envs)
cargo run --release --bin shottrick-vec-bench -- 512 10000 stage3_full_battle
```

### 4. Baseline Evaluation, Curriculum PPO Training, and Replays
*(Run from the repository checkout root; `training/` scripts are excluded from the standalone `shottrick` wheel.)*
```bash
# Evaluate baselines across all presets
.venv/bin/python -m training.eval_harness --episodes 2000

# Train 3-stage curriculum Maskable PPO (Stage 1 -> Stage 2 -> Stage 3)
.venv/bin/python -m training.train_curriculum --save-root runs/curriculum_v1

# Train generalist asymmetric-limit DR PPO (`player_limit` 15..50 x `femme_limit` 15..387 log-uniform)
.venv/bin/python -m training.train_asymmetric \
  --save-dir runs/asymmetric_dr_v1 \
  --load-checkpoint runs/curriculum_v1/stage3_full_battle/best.pt \
  --compare-checkpoint runs/curriculum_v1/stage3_full_battle/best.pt \
  --total-timesteps 6000000

# Fine-tune on 99 Showdowns from a Stage 3 checkpoint
.venv/bin/python -m training.ppo --preset stage4_99_showdowns --load-checkpoint runs/curriculum_v1/stage3_full_battle/best.pt --total-timesteps 4000000

# Watch a human-readable match replay & inspect action frequencies
.venv/bin/python -m training.replay --policy runs/curriculum_v1/stage3_full_battle/best.pt --preset stage3_full_battle

# Export a standalone interactive HTML replay viewer (with AI Top-5 probs, Critic Value curve, and God-View toggle)
.venv/bin/python -m training.html_replay --policy runs/asymmetric_dr_v1/best.pt --preset strong_final --find-win --out runs/replay_strong_final.html
```

---

## Benchmarks (Held-Out Test Seed `200000`, 1,000 Episodes; 99 Showdowns: 200 Episodes)

| Preset | Policy | Win% | Loss% | Draw% | Overkill% | Mean Return | Mean Rnd |
|---|---|---:|---:|---:|---:|---:|---:|
| `stage1_basic` | `random` | 57.5% | 37.8% | 4.7% | 0.0% | +0.199 | 1.0 |
| `stage1_basic` | `combo_heuristic` | 97.3% | 2.5% | 0.2% | 0.0% | +0.944 | 1.0 |
| `stage1_basic` | **`ppo_s1_det`** | **98.0%** | **0.9%** | 1.1% | 0.0% | **+0.963** | 1.0 |
| `stage2_full_tricks` | `random` | 81.4% | 12.8% | 5.8% | 5.6% | +0.669 | 1.0 |
| `stage2_full_tricks` | `combo_heuristic` | 99.4% | 0.5% | 0.1% | 6.9% | +0.998 | 1.0 |
| `stage2_full_tricks` | **`ppo_s2_det`** | **99.7%** | **0.1%** | 0.2% | **72.5%** | **+1.130** | 1.0 |
| `stage3_full_battle` | `random` | 20.1% | 72.7% | 7.2% | 3.7% | -0.548 | 1.0 |
| `stage3_full_battle` | `combo_heuristic` | 59.4% | 35.8% | 4.8% | 16.9% | +0.261 | 1.0 |
| `stage3_full_battle` | **`ppo_s3_det`** | **94.4%** | **3.5%** | 2.1% | **60.4%** | **+1.021** | 1.0 |
| `stage4_99_showdowns` | `random` | 0.0% | 100.0% | 0.0% | 0.0% | -1.582 | 4.1 |
| `stage4_99_showdowns` | `safe_greedy` | 0.0% | 100.0% | 0.0% | 0.0% | -1.489 | 5.9 |
| `stage4_99_showdowns` | `combo_heuristic` | 0.0% | 100.0% | 0.0% | 0.0% | -1.240 | 7.3 |

### Asymmetric Limit Domain-Randomization Benchmark (Held-Out Test Seed `200000`, 1,000 Episodes)
`asymmetric_dr` randomizes `player_limit ∈ [15, 50]` and `femme_limit ∈ [15, 387]` (log-uniform) per episode so a single generalist PPO policy adapts across early-game, Straight/Strong final battles, and Round 99:

| Preset (Player vs Femme Limit) | `combo_heuristic` | `ppo_s3_det` (50 vs 60) | `ppo_dr` (6M) | **`ppo_dr` (26M)** |
|---|---:|---:|---:|---:|
| `early_battle` (15 vs 15) | 77.0% | 72.4% | 81.9% | **85.1%** |
| `stage3_full_battle` (50 vs 60) | 59.4% | 94.4% | 96.0% | **97.7%** (OK 66.6%) |
| `straight_final` (34 vs 168) | 0.2% | 1.4% | 13.3% | **17.8%** |
| `strong_final` (34 vs 252) | 0.1% | 0.0% | 4.5% | **8.5%** |
| `showdown_r99` (34 vs 387) | 0.0% | 0.0% | 0.3% | **0.6%** |
| `asymmetric_dr` (15..50 vs 15..387) | 30.5% | 39.3% | 48.7% | **51.8%** |

### Architecture A/B: Residual MLP vs DeepSets MLP vs Entity Transformer (Scratch 2M Steps, `seed=42`, CPU)
| Architecture | Params | CPU SPS | Colab T4 (AMP+compile) | `early_battle` | `stage3_full_battle` | `straight_final` | `strong_final` | `asymmetric_dr` (OK%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Residual MLP (`hidden=256, blocks=2`) | 445k | **37,200** | **169,800** (4.6x) | **78.1%** | **87.4%** | 2.6% | 0.2% | 37.0% (5.6%) |
| DeepSets MLP (`hidden=224, blocks=2, glass=64`) | 443k | 20,300 | 125,000 (6.2x) | 74.4% | 86.9% | 3.4% | 0.5% | 38.4% (**7.9%**) |
| Entity Transformer (`d=128, blocks=2, heads=4`) | 497k | 2,272 | 30,150 (**13.3x**) | 76.3% | 85.3% | **4.0%** | **0.9%** | **39.7%** (7.5%) |

### Colab Tesla T4 Accelerated 50M-Step Run (`DeepSets`, `envs=1024`, `AMP fp16` + `torch.compile`, 9m08s, ~100k SPS)
- `early_battle` (15 vs 15): **84.2%** (OK 9.3%)
- `stage3_full_battle` (50 vs 60): **97.4%** (OK 64.5%)
- `straight_final` (34 vs 168): **20.7%** (OK 12.6%)
- `strong_final` (34 vs 252): **8.4%** (OK 5.8%)
- `showdown_r99` (34 vs 387): **0.6%**
- `asymmetric_dr` (15..50 vs 15..387): **53.0%** (OK 24.9%, Ret `+0.132`)

## Tuning Rules Against Steam Ver 1.0.2
All rule constants (card probabilities, coin costs, drink weights, 99 Showdowns curve, edge-case flags) are externalized in [specs/default_config.toml](specs/default_config.toml) and documented in [specs/rules.md](specs/rules.md).
