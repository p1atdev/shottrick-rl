# PGST RL Environment Interface & Architecture Specification (Phase 0, Rev 2)

Carbon レビュー指摘（C1–C6, H1–H7, M1–M3, L1–L3）を全面反映した RL MDP・観測・行動・高性能実装仕様です。

---

## 1. 全体アーキテクチャとパフォーマンス設計

```text
shottrick-rl/
├── Cargo.toml                 # Rust workspace (shottrick-core, shottrick-env, shottrick-py)
├── pyproject.toml             # maturin + uv Python package manifest (`shottrick`)
├── specs/
│   ├── rules.md               # ゲームルール厳密仕様書
│   ├── rl_interface.md        # RL MDP・観測/行動空間・アーキテクチャ仕様
│   └── default_config.toml    # パラメータ設定 & カリキュラムプリセット
├── crates/
│   ├── shottrick-core/        # 純粋Rustゲームエンジン (Copy state, inline Xoshiro256++, 0 alloc/step)
│   ├── shottrick-env/         # RL観測エンコーダ・厳密Action Mask・並列VecEnv
│   └── shottrick-py/          # PyO3 + numpy Pythonバインディング (GIL解放, final_obs対応)
├── python/
│   └── shottrick/             # Gymnasium / PufferLib互換ラッパー, .pyi型スタブ, リプレイ可視化
├── training/                  # Action-Masked PPO / Recurrent PPO / 評価ハーネス (PyTorch)
└── tests/                     # ルール網羅テスト・不変条件ファズテスト・SPSベンチマーク
```

### ゼロアロケーション & クロスプラットフォーム決定論性
- **`Copy` なゲーム状態 (`GameState: Copy + Clone`)**:
  - 乱数生成器は `SmallRng` ではなく、**32バイトのインライン `Xoshiro256++` (`#[derive(Copy, Clone)] pub struct RngState([u64; 4])`, SplitMix64 でシード初期化)** を採用（L1対策：全プラットフォーム・全Rustバージョンでビット完全一致、かつ `GameState` が `Copy` 可能）。
  - 手札・パッシブは固定長カウントバケット（`active_hand: [u8; 10]`, `livers_by_turn_lv: [[u8; 4]; 2]`, `bad_buzz_by_turn: [u8; 3]`）で表現（C6対策：最大枚数超過による配列パニックを原理的に排除、ターン終了更新も O(1)）。
  - グラスは `[GlassSlot; 3]` 固定配列で、`original_bottle`, `original_revealed`, `current_bottle`, `current_revealed`, `publicly_revealed`, `blessing_mult: u8`（上限99クランプ）, `rule_mult_applies: bool`（登場時グラスのみ `true`、天国地獄入替時は `false`）を保持（C2, L2対策）。
- **PyO3 `VecEnv` 設計（H7対策）**:
  - `step_batch` は Python から C-contiguous な事前確保バッファを受け取るか、Rust 側バッファを一括返却し、計算中は `py.detach(|| ...)` で GIL を完全解放して Rayon 並列処理（`num_envs` が小さい時はスレッド起動オーバーヘッドを避けシングルスレッド実行、閾値設定可能）。
  - **Truncation ブートストラップ正確性**: `auto_reset = true` 時に `terminated || truncated` となったスロット `i` については、リセット前の最終観測を事前確保された `(num_envs, OBS_DIM)` の `final_obs` バッファへ書き込み、`has_final_obs[i] = true` を立ててから新エピソードへリセットする（または Gymnasium `NEXT_STEP` モードも選択可）。
  - エピソード統計（`ep_return`, `ep_length`, `ep_outcome`, `ep_overkill`, `ep_coins`）は Python `dict` を毎ステップ生成せず、固定長 NumPy 配列として返却する。

---

## 2. MDP 定式化（フェーズ分解型・厳密 Action Masking）

### 2.1 Decision Phases
```rust
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Phase {
    FemmeTrickDecision = 0, // ファムトリックを受諾するかチェンジするか
    BottleDecision     = 1, // 提示された3本を受諾するかチェンジするか
    TrickPhase         = 2, // 酩酊トリックを使用するか飲酒フェーズへ進むか
    PickOneGlass       = 3, // グラスを1つ選んで飲む
    PickTwoGlasses     = 4, // グラスを2つ選んで飲む（トゥーハンド）
    SmashGlass         = 5, // グラスを1つ叩き割る（ブレイクスルー）
    DiscardExcess      = 6, // 手札上限超過時に1枚選んで破棄する
    RoundTransition    = 7, // 99番勝負ラウンド勝利後の進行/スキップ選択
    Terminal           = 8, // 勝敗確定
}
```
- `auto_skip_trivial_phases = true` 時、合法手がちょうど1つしかない決定フェーズ（例: コイン不足で `AcceptFemmeTrick` のみ合法、または使用可能トリック0枚で `EndTrickPhase` のみ合法）は自動でその唯一の合法手を適用し、次の非自明な意思決定フェーズまで進める。

### 2.2 離散アクション空間 (`NUM_ACTIONS = 48`)

| Action ID | 名前 | 有効フェーズ | 厳密マスク条件（公開情報のみ依存） |
|---:|---|---|---|
| `0` | `AcceptFemmeTrick` | `FemmeTrickDecision` | 常時合法 |
| `1` | `ChangeFemmeTrick` | `FemmeTrickDecision` | `coins >= femme_trick_change_cost`（未受諾のため倍率1）かつ `rerolls_this_phase < max_changes_per_phase` |
| `2` | `AcceptBottles` | `BottleDecision` | 常時合法 |
| `3` | `ChangeBottles` | `BottleDecision` | (`free_bottle_changes_left > 0` または `coins >= current_bottle_change_cost * coin_mult`) かつ `rerolls_this_phase < max_changes_per_phase` |
| `4` | `EndTrickPhase` | `TrickPhase` | 常時合法 |
| `5..=7` | `PlayCheck(0..2)` | `TrickPhase` | `can_play(Check)` かつ `tricks_used_this_turn < max_tricks_per_turn` かつ `!glass[g].current_revealed` |
| `8..=10` | `PlayBlessing(0..2)` | `TrickPhase` | `can_play(Blessing)` かつ `tricks_used_this_turn < max_tricks_per_turn` かつ `glass[g].blessing_mult < max_glass_abv` かつ `!(glass[g].current_revealed && !water_blessable && glass[g].current_bottle == Water)` **(C1対策: 隠れ情報一切非参照)** |
| `11..=13` | `PlayHeavenHellWater(0..2)` | `TrickPhase` | `can_play(HeavenHell)` かつ `tricks_used_this_turn < max_tricks_per_turn` |
| `14..=16` | `PlayHeavenHellSpirytus(0..2)` | `TrickPhase` | `can_play(HeavenHell)` かつ `tricks_used_this_turn < max_tricks_per_turn` |
| `17` | `PlayTwoHand` | `TrickPhase` | `can_play(TwoHand)` |
| `18` | `PlayCoolOff` | `TrickPhase` | `can_play(CoolOff)` かつ `tricks_used_this_turn < max_tricks_per_turn` |
| `19` | `PlayBellOfConfusion` | `TrickPhase` | `can_play(BellOfConfusion)` |
| `20` | `PlayBreakthrough` | `TrickPhase` | `can_play(Breakthrough)` |
| `21` | `PlayDoping` | `TrickPhase` | `can_play(Doping)` かつ `tricks_used_this_turn < max_tricks_per_turn` |
| `22` | `PlayPukeyKiss` | `TrickPhase` | `can_play(PukeyKiss)` かつ `pukey_kiss_active_lv == 0` かつ `tricks_used_this_turn < max_tricks_per_turn` |
| `23` | `PlayResettingShot` | `TrickPhase` | `can_play(ResettingShot)` かつ `tricks_used_this_turn < max_tricks_per_turn` かつ (`!resetting_shot_requires_other_card || total_active_hand >= 2`) |
| `24..=26` | `PickGlass(0..2)` | `PickOneGlass` | 常時合法 |
| `27..=29` | `PickTwoGlasses(0&1, 0&2, 1&2)` | `PickTwoGlasses` | 常時合法 |
| `30..=32` | `SmashGlass(0..2)` | `SmashGlass` | 常時合法 |
| `33..=42` | `DiscardTrick(0..9)` | `DiscardExcess` | `active_hand[t] > 0` |
| `43` | `DiscardDevilLiver` | `DiscardExcess` | `total_livers > 0`（破棄順は `(reduce * turns_left, turns_left, reduce)` 昇順で一意に決定 — L3対策） |
| `44` | `DiscardBadBuzz` | `DiscardExcess` | `total_bad_buzz > 0` かつ (`can_discard_bad_buzz || (total_active_hand == 0 && total_livers == 0)`)（既定 `can_discard_bad_buzz = true`、破棄順は永続 `[0]` → 残2T `[2]` → 残1T `[1]`、`+20 × coin_mult` コイン、false 時も C6 デッドロック防止フォールバック維持） |
| `45` | `NextRound` | `RoundTransition` | 常時合法（次ラウンドへ進む） |
| `46` | `Skip5Rounds` | `RoundTransition` | `coins >= skip_5_cost` かつ `round + 1 < total_rounds` |
| `47` | `Skip10Rounds` | `RoundTransition` | `coins >= skip_10_cost` かつ `round + 5 < total_rounds` |

> ここで `can_play(t)` は：`active_hand[t] > 0` かつ `effective_trick_level(t) > 0` かつ `(!active(Restriction) || restricted_trick == t)` かつ `(!active(TrickTax) || coins >= trick_tax_cost * coin_mult)`。

---

## 3. 観測空間設計（`OBS_DIM = 134`, すべて有限値保証・NaN禁止）

### ベイズ事後分布 `U_pool` の厳密定義（C2対策）
- シャッフル前の3本の初期マルチセットを `B_init` とする。
- 各グラス `g ∈ 0..3` は `(original_bottle, original_revealed, current_bottle, current_revealed, publicly_revealed, blessing_mult, rule_mult_applies)` を持つ。
- 未確認オリジナル候補集合を `U_pool = B_init \ { original_bottle[g] | original_revealed[g] }` と定義する。
- `!current_revealed[g]` である任意のグラス `g` の中身の正確な周辺分布は **`U_pool` 上の一様分布** である（`Heaven & Hell` が未確認グラスを上書きしても、確認済みグラスを上書きしても常に100%正確）。

### 観測特徴量レイアウト（全 `131` 次元）

| ブロック | 次元 | インデックス | 内容（すべて `NaN/Inf` 禁止、`denom = max(1, limit)` ガード — H5対策） |
|---|---:|---|---|
| 1. フェーズ One-Hot | `7` | `0..7` | `Phase` (0..6) の One-Hot（Terminal時は全0） |
| 2. 基本状態 | `14` | `7..21` | `p_intox / max(1, p_limit)`, `p_intox / 100`, `p_limit / 100`, `(p_limit - p_intox) / 50`, `f_intox / max(1, f_limit)`, `f_intox / 100`, `f_limit / 100`, `(f_limit - f_intox) / 50`, `(f_limit + 10 - f_intox) / 50`, `coins / 999`, `turn / max_turns`, `femme_drink_counter / 3`, `free_bottle_changes_left > 0`, `rerolls_remaining / max_changes` |
| 3. ターン内バフ・フラグ | `8` | `21..29` | `bell_played_lv / 4.0`, `pukey_kiss_active_lv / 4.0`, `doping_pending_count / 3.0`, `doping_pending_total_reduce / 12.0`, `coin_mult / 3.0`, `abv_mult / 3.0`, `brain_fog_offset / 20.0`, `tricks_used_this_turn / max_tricks_per_turn` **(H5対策: CoolOff後もLv保持)** |
| 4. ファムトリック状態 | `15` | `29..44` | 全15種の状態：`0.0`=無効, `0.5`=提案中(`FemmeTrickDecision`), `1.0`=確定有効 **(H2対策)** |
| 5. 制限トリック指定 | `10` | `44..54` | `制限` が提案中または有効なときの許可トリック One-Hot |
| 6. アクティブ手札 | `30` | `54..84` | 各 `t ∈ 0..9` について `[count / max_hand, current_effective_lv / 4.0, unlocked_max_lv / 4.0]` |
| 7. パッシブ手札 | `7` | `84..91` | `liver_count / max_hand`, `liver_cur_reduce / 20`, `liver_next_turn_reduce / 20`, `bad_buzz_count / max_hand`, `bad_buzz_cur_add / 20`, `bad_buzz_next_turn_add / 20`, `(max_hand - total_hand) / max_hand` **(H5対策: 悪酔い次ターン持続追加)** |
| 8. 候補ボトル分布 `U_pool` | `14` | `91..105` | `FemmeTrickDecision` 時は全0（ステイル防止）。`BottleDecision` 時は `B_init`、シャッフル後は `U_pool` の11酒種カウント (`/ 3.0`) + 未確認残余の `[avg_base_abv / 20, min_base_abv / 20, max_base_abv / 20]` |
| 9. グラス3スロット (`3 × 8`) | `24` | `105..129` | `FemmeTrickDecision`・`BottleDecision` 時は全0。各 `g ∈ 0..2`: `current_revealed`, `expected_effective_abv / 100` (`b ∈ U_pool` で非線形クランプ込み厳密期待値), `ln(blessing_mult) / ln(99.0)` **(L2対策)**, `prob_is_water`, `prob_is_high_abv (>=5)`, `prob_safe_for_player`（肝臓・悪酔い・ピューキーキス考慮）, `prob_lethal_for_femme`（お触れ・終杯宣告考慮）, `prob_overkill_for_femme`（お触れ考慮）。`include_bayesian_features = false` 時は後半5項目を `0.0` にマスク |
| 10. 環境設定 & 99番勝負サマリ | `5` | `129..134` | `avg_heaven_hell_skill`, `round_progress` (`round / total_rounds`), `is_round_transition (0/1)`, `lives / initial_lives`, `showdown_enabled (0/1)` |

**合計 = `7 + 14 + 8 + 15 + 10 + 30 + 7 + 14 + 24 + 5 = 134` 次元**。エピソード統計配列には `ep_rounds: u16` も含みます。

---

## 4. 報酬設計（H6 報酬ハッキング対策済み）

- 勝利: `+1.0`（オーバーキル達成時 `+overkill_bonus`）
- 敗北: `-1.0`
- 引き分け: `draw_reward` (`0.0`)
- **非進行オプション行動ペナルティ (`optional_action_penalty = -0.001`)**:
  - `ChangeFemmeTrick`, `ChangeBottles`, およびフェーズを進めない `TrickPhase` カード使用（`Check`, `Blessing`, `HeavenHell`, `CoolOff`, `Doping`, `PukeyKiss`, `ResettingShot`）にのみ適用。
  - `AcceptFemmeTrick`, `AcceptBottles`, `EndTrickPhase`, `Pick*`, `Smash*`, `Discard*` には課さないことで、**`auto_skip_trivial_phases` との相互作用による「コインや手札を意図的に浪費してステップ罰を回避する報酬ハッキング」を完全に防止**（H6対策）。
- 1ターン進行ペナルティ `turn_penalty = 0.0`（必要に応じ設定可能）。
