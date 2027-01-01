# PUKEY GODDESS SHOT TRICK (PGST) — Core Battle Rules Specification (Phase 0, Rev 2)

本ドキュメントは、強化学習環境 `shottrick-core` の厳密な仕様書です（Carbon による Phase 0 レビュー指摘 C1–C6, H1–H7, M1–M3, L1–L3 を全反映済み）。  
各数値・仕様には検証ステータスを明記しています：
- **[Verified]**: 公式情報・攻略Wiki等から確定した仕様
- **[Configurable / Verify]**: Steam Ver 1.0.2 実機での照合対象。エンジン内ではハードコードせず `default_config.toml` で外部設定化する項目

---

## 1. 勝敗条件と基本パラメータ

| 項目 | 仕様 | ステータス |
|---|---|---|
| 勝利条件 | ファム・スールの酔い度が `femme_intox >= femme_limit` に到達（ぴったり到達もアウト） | [Verified] |
| 敗北条件 | プレイヤーの酔い度が `player_intox >= player_limit` に到達、または `player_limit <= 0` | [Verified] |
| 引き分け | 同一ターン内で両者が同時に致死条件を満たす → 単発戦では `Draw` | [Verified] |
| オーバーキル | ファムを `femme_intox >= femme_limit + overkill_margin` (`+10`) で撃破すると追加コイン報酬 | [Verified] |
| 酔い度の下限 | `clamp_intox_zero = true` 時、飲酒やクールダウンで `0` 未満にならない（`max(0, intox)`） | [Verified] |
| グラス度数の上限 | 1杯あたりの度数絶対値上限は `max_glass_abv = 99`（悪魔の祝福倍率 `blessing_mult` も `u8` で `99` 上限クランプ） | [Verified] |
| コイン所持上限 | `max_coins = 999` 枚 | [Verified] |
| クールダウン死 | クールダウンにより `player_limit <= 0` になった場合は即敗北（実機ではバッドエンド） | [Verified] |
| ループ/打ち切り防止 | 1ターン内トリック使用上限 `max_tricks_per_turn = 20`、1エピソード上限 `max_turns = 100` / `max_steps_per_episode = 1000` | [Engine Invariant] |

---

## 2. お酒（ボトル）一覧と度数

| ID | 名称 (JP / EN) | 基本度数 | 獲得できる酩酊トリック（解放済みのみ） | 出現枠 | ステータス |
|---|---|---:|---|---|---|
| 0 | ヘルテキーラ / Hellquila | `+5` | チェック / トゥーハンド / クールダウン（解放済みのものから一様ランダム1種） | 初期プール | [Verified] |
| 1 | ベルフェミード / Belphemide | `+1` | 錯乱の鐘 (Bell of Confusion) | 解放(怠惰) | [Verified] |
| 2 | サタウォッカ / Sata Vodka | `+5` | ブレイクスルー (Breakthrough) | 解放(憤怒) | [Verified] |
| 3 | マモントロー / Mamontlow | `+5` | 悪魔の祝福 (Demon's Blessing) | 解放(強欲) | [Verified] |
| 4 | ベルゼバボン / Belzebabon | `+5` | ドーピング (Doping) | 解放(暴食) | [Verified] |
| 5 | ルシファブサン / Luciferbuxan | `+1` | 天国地獄 (Heaven & Hell) | 解放(傲慢) | [Verified] |
| 6 | レヴィアヴィット / Leviavitt | `+5` | リセットショット (Resetting Shot) | 解放(嫉妬) | [Verified] |
| 7 | アスモレット / Asmolet | `+1` | ピューキーキス (Pukey Kiss) | 解放(色欲) | [Verified] |
| 8 | お水 / Water | `-3` | なし | 設定 / チェイサー / ハルマゲドン / 天国地獄 | [Verified] |
| 9 | ヘルスピリタス / Hell Spirytus | `+9` | チェック / トゥーハンド / クールダウン（`hell_spirytus_draws_card = true`） | 設定 / ヘルスピリタス / ハルマゲドン / 天国地獄 | [Verified] |
| 10 | ヘルモット / Hellmoth | `+1` | チェック / トゥーハンド / クールダウン（解放済みのものから一様ランダム1種） | 初期プール | [Verified] |
| 11 | アスタキーラ / Astaquila | ターン開始時スナップショット値 `astaquila_abv` | なし | ファムトリック「アスタキーラ」限定 | [Verified] |

### 初期手札 & ロック済みトリック保護
- **初期手札**: 試合開始時に `{t ∈ 0..=9 | unlocked_max_levels[t] > 0}` から復元抽出（一様ランダム）で `initial_hand_size` 枚を配布。
- **ロック保護**: ある酒を飲んだ際に対応するトリックの `unlocked_max_levels[t] == 0` の場合、そのトリックはドローしない（ヘルテキーラは `{Check, TwoHand, CoolOff}` のうち `unlocked_max_levels > 0` のみから抽選）。

### ボトル生成ルール（毎ターン3本）と複数ファムトリック合成順序
1. **基本候補プール `P`**: `drink_weights[0..11]` のうち `> 0.0` な酒種（ID `0..=10`、ヘルモット・お水・ヘルスピリタスも含む）。
2. **確定枠 `G`（最大3本）とプール修正の合成順序**（優先度順）:
   - **`ハルマゲドン` 有効時**: `P` を `{Water(8), HellSpirytus(9)}`（等重み・復元抽出）へ上書きし、`チェイサー`/`ヘルスピリタス` と同時発動しても確定枠を強制しない（3本ともお水・3本ともヘルスピリタスのどちらも出現し得る [Verified]）。
   - **`サドンデス` 有効時（ハルマゲドンと非競合 or 適用後）**: `ハルマゲドン` と同時発動した場合は `P` を `{HellSpirytus(9)}` のみに絞り込む。単独時は `P` から基本度数 `< 5` の酒を除外（空になる場合は `{Hellquila(0)}` にフォールバック）。
   - **`チェイサー` 有効時（ハルマゲドン・サドンデス非同時時）**: `chaser_guaranteed_one == true` なら `G` に `Water(8)` を1本追加、`false` なら `P` に `Water(8)` を追加。
   - **`ヘルスピリタス` 有効時（ハルマゲドン非同時時）**: `spirytus_guaranteed_one == true` なら `G` に `HellSpirytus(9)` を1本追加、`false` なら `P` に追加。
   - **`アスタキーラ` 有効時**: 既定 `astaquila_guaranteed_one == false` [Verified] のため、確定枠には入れず `P` に `Astaquila(11)`（重み `1.0`）を追加して不確定抽選する（`true` 指定時は `G` に1本追加）。
3. 残り `3 - G.len()` 本を `P` から重み付き抽選する（`allow_duplicate_bottles = true` なら復元抽出、`false` なら可能な限り非復元抽出）。

---

## 3. 酩酊トリック（全10種 + パッシブ2種）

### レベル自動決定ルール [Verified]
- 酩酊トリックは個体レベルを持たず、**使用時点の `player_intox`** に応じて発動レベル `Lv1..Lv4` が自動決定される（上限は `unlocked_max_levels[t]`）。
- `ブレインフォグ` 発動中は、すべての必要酔い度に `+brain_fog_req_add` (`+20`) を加算（`ピューキーキス` にも適用、`brain_fog_affects_pukey_kiss = true` [Verified]）。
- `ピューキーキス` の必要酔い度は `max(1, player_limit - offset[lv]) + (brain_fog ? 20 : 0)` とする（`player_limit <= 4` でも `intox == 0` での暴発を防止）。
- `トリック税` 発動中は、1枚使用ごとに `trick_tax_cost * coin_mult` コインを消費（不足時は使用不可）。
- `制限` 発動中は、そのターンに選出された1種類のトリックのみ使用可能。

### アクティブ・トリック仕様一覧

| ID | トリック名 | Lv1 / Lv2 / Lv3 / Lv4 必要酔い度 | 対象 | フェーズ即移行 | Lv別効果 | ステータス |
|---|---|---|---|---|---|---|
| 0 | **チェック** | `1 / 13 / 25 / 37` | グラス1つ | いいえ | 指定グラス `g` の `original_revealed = true, current_revealed = true` に設定。Lv2/3/4で `30% / 60% / 90%` の確率で他に未確認 (`!current_revealed`) なグラスがあればランダムに1つ追加確認。 | [Verified] |
| 1 | **トゥーハンド** | `2 / 14 / 26 / 38` | なし | **はい** | `PickTwoGlasses` へ移行し2杯選んで飲む。Lv2/3/4で `10% / 25% / 50%` の確率で今回飲む正の酔い度上昇を半減（`two_hand_halve_round_up` で切捨て/切上げ設定化）。 | [Verified] |
| 2 | **クールダウン** | `2 / 14 / 26 / 38` | なし | いいえ | 酔い度減少 / 上限恒常減少：`Lv1: -8/-3`, `Lv2: -8/-2`, `Lv3: -8/-1`, `Lv4: -10/-1`。上限 `<= 0` なら敗北（99 番勝負では恒常上限 `permanent_player_limit <= 0` ならロウソク残数に関わらず即敗北、ラウンド限定のファムの祝福による一時的な `player_limit <= 0` は `permanent_player_limit > 0` かつロウソク残数ありならロウソク消費で再戦）。 | [Verified] |
| 3 | **悪魔の祝福** | `10 / 22 / 34 / 46` | グラス1つ | いいえ | 指定グラスの `blessing_mult = min(max_glass_abv, blessing_mult * mult[lv])`（`mult = [2, 3, 4, 5]`）。未確認グラスに使うとそのグラスの度数・酒種も判明する（`blessing_reveals_glass = true`、`current_revealed = true`、未入替なら `original_revealed = true`）。お水(`-3`)にも適用され（`water_blessable = true`、例: `-3 × 4 = -12`）、悪魔のお触れ時はファムの酔い度を増加させる。公開情報ベースでマスク（C1対策）。 | [Verified] |
| 4 | **錯乱の鐘** | `10 / 22 / 34 / 46` | なし | **はい** | `bell_played_lv = lv` を記録して `PickOneGlass` へ移行。グラス選択後（`bell_resolve_before_pick = false` デフォルト：RNGリーク防止）に成功率 `[0.50, 0.70, 0.90, 1.00]`（失敗率 50%/30%/10%/0%）で判定し、成功ならファムが残り2杯すべてを飲む。 | [Verified] |
| 5 | **ブレイクスルー** | `2 / 14 / 26 / 38` | なし | **はい** | `breakthrough_played_lv = lv` を記録して `SmashGlass` へ移行。1杯割って自分は飲まない（ファムは残り2杯から1杯飲む）。Lv2: 50%で+1、Lv3: 確定+1、Lv4: 確定+2 枚の `チェック` をターン終了時にドロー。 | [Verified] |
| 6 | **ドーピング** | `1 / 13 / 25 / 37` | なし | いいえ | 使用時の発動 `lv` を `doping_pending_by_lv[lv - 1] += 1` として記録（同ターンにクールダウンしても使用時Lvを保持）。ターン終了時、各 `lv` について `player_drinks_this_turn * doping_pending_by_lv[lv - 1]` 枚の `悪魔の肝臓(lv)` を獲得。 | [Verified] |
| 7 | **天国地獄** | `2 / 14 / 26 / 38` | グラス1つ (+目標) | いいえ | 指定グラス `g` を、指定側（お水 `-3` or ヘルスピリタス `+9`）へ確率 `heaven_hell_skill_prob[lv]` でグラスごと入れ替え（失敗時は逆側へ変化）。`current_bottle` を更新し `current_revealed = true`。元の祝福倍率をリセット（`heaven_hell_resets_blessing = true`）し、登場時グラス限定のダブル／トリプル対象から外れる（`rule_mult_only_initial_glasses = true`）。`heaven_hell_reveals_original` (`false` デフォルト) は設定化。 | 効果・リセット・非適用 [Verified] / 初期公開 [Configurable] |
| 8 | **ピューキーキス** | `max(1, limit - [4,3,2,1])` | なし | **はい** | `pukey_kiss_active_lv = lv` を記録し、即座に `PickOneGlass` へ移行（`pukey_kiss_ends_trick_phase = true`、他のトリックとは事前に組み合わせ、トゥーハンド／錯乱の鐘／ブレイクスルーとは併用不可）。このターン自分が受ける正の酔い度上昇をすべてファムへ転嫁（ファムが飲んだ扱いになるため、悪魔のお触れ発動中は反転してファムの酔い度を減少させる、`decree_affects_pukey_kiss = true`）。ターン終了時にアクティブ手札を消去（通常ドローは残らない、`pukey_kiss_wipe_after_draw = true`）し、`pukey_kiss_kept_checks[lv]` (`[0, 1, 2, 3]`) 枚の `チェック` を残す（パッシブ消去は `pukey_kiss_clears_passives` で設定化）。 | 基本効果・即移行・枚数・お触れ・ブレインフォグ [Verified] / パッシブ消去 [Verify] |
| 9 | **リセットショット** | `2 / 14 / 26 / 38` | なし | いいえ | 自身を消費し、手札の他のアクティブ・トリックをすべて解放済みプールからランダム再抽選（単独発動可、`resetting_shot_requires_other_card = false`）。Lv2/3/4で確率 `[0.0, 0.25, 0.50, 1.00]` で `チェック` を1枚追加。 | [Verified] |

### パッシブカード（カウントバケット表現でゼロオーバーフロー保証）

| ID | 名称 | 内部表現 | 効果 | 持続 | ステータス |
|---|---|---|---|---|---|
| 10 | **悪魔の肝臓** | `livers_by_turn_lv: [[u8; 4]; 2]` (`turns_left ∈ {1, 2}`, `lv ∈ 1..=4`) | 正の度数の酒を飲む際、1杯ごとに合計軽減値（`-1/-2/-3/-4` の総和）を差し引く。お水(`-3`)等の負度数には適用しない。 | 獲得ターン含め2ターン | [Verified] |
| 11 | **悪酔い** | `bad_buzz_by_turn: [u8; 3]` (`0`=永続, `1..=2`=残ターン) | 自分が酒を飲む際、1杯ごとに合計増加値（`+1` / 枚）を加算（お水にも加算、`bad_buzz_affects_water = true`、手札超過時に選んで破棄可能で `+20 × coin_mult` コイン、`can_discard_bad_buzz = true`、複数所持時は永続 `[0]` → 残2T `[2]` → 残1T `[1]` の順に破棄）。 | 2ターン（設定で永続可） | [Verified] |

---

## 4. ファムトリック（全15種）と複数発動仕様

### 発動とリロール（チェンジ）仕様
- ターン開始時、`force_femme_trick == true` または `femme_drink_counter >= drinks_per_trick` (`3`) の場合に発動（`femme_drink_counter >= 3` の場合は `femme_drink_counter -= 3`）。
- `k = max_active_tricks` (`1` または `2`) 個のファムトリックを非復元抽出で同時提示する。
  - **排他制約**: `ダブル` と `トリプル` は同時に選出されない（倍率暴走防止・実機整合）。
  - `制限` が選出された場合、提示時点で対象トリックを解放済みアクティブ・トリック集合（`unlocked_max_levels[t] > 0`）から決定し、観測 Block 5 に反映する（プレイヤーが `ChangeFemmeTrick` を判断できるようにするため）。
- `FemmeTrickDecision` フェーズでの `ChangeFemmeTrick`:
  - **コスト計算**: まだ受諾前のため、この時点では提案中トリックの `ダブル`/`トリプル` による `coin_mult` は適用せず、**基本コスト `femme_trick_change_cost`** を消費する（H2対策）。
  - リロール時は現在の提案セットと完全一致しない新しいセットを再抽選する。
- `AcceptFemmeTrick` 確定時に即時効果を適用する順序：
  1. `アスタキーラ`: `femme_intox = femme_intox / 2`（整数切捨て）、`astaquila_abv = femme_intox` をスナップショット（C5対策）。
  2. `ハングオーバー`: 手札にアクティブ・トリックが1枚以上あれば、所持枚数に比例した確率でランダムに1枚を選び消費し、`悪酔い` を1枚追加（アクティブ0枚ならノーオペレーション）。
  3. `カオストリック`: 手札のアクティブ・トリック全枚数を解放済みプールからランダム再抽選（`悪魔の肝臓`・`悪酔い` は維持）。

### ファムトリック全15種（ID `0..=14`）
`0: ダブル`, `1: トリプル`, `2: ブレインフォグ`, `3: 終杯宣告`, `4: 悪魔のお触れ`, `5: トリック税`, `6: ファムの祝福`, `7: ハングオーバー`, `8: ヘルスピリタス`, `9: チェイサー`, `10: ハルマゲドン`, `11: サドンデス`, `12: 制限`, `13: カオストリック`, `14: アスタキーラ`（各効果は Rev 1 と同一）。

---

## 5. 飲酒解決の厳密数式（Step 5〜7）

### グラス単体の有効度数 `effective_abv(g)`
```text
base = if g.current_bottle == Astaquila { state.astaquila_abv } else { base_abv(g.current_bottle) }
blessed = clamp(base * (g.blessing_mult as i32), -max_glass_abv, max_glass_abv)
rule_mult = if g.rule_mult_applies {
    if active(Triple) { 3 } else if active(Double) { 2 } else { 1 }
} else { 1 }
drink_abv = if cap_abv_after_rule_mult {
    clamp(blessed * rule_mult, -max_glass_abv, max_glass_abv)
} else {
    blessed * rule_mult
}
```
> **[Verified]**: デフォルト設定では `cap_abv_after_rule_mult = true`, `rule_mult_only_initial_glasses = true`, `heaven_hell_resets_blessing = true`。ダブル／トリプルは登場時のグラスのみに適用され、天国地獄で上書きしたグラスはグラスごと入れ替わって祝福倍率リセット＋ダブル／トリプル非適用となり、いずれの場合も 1 杯の度数は必ず `±99` で上限キャップされる。

### プレイヤーの飲酒解決（杯ごと計算 vs 合計計算の明確化）
選択したグラス集合 `S_p`（通常1杯、トゥーハンド2杯、ブレイクスルー0杯）について：
1. 各グラス `g ∈ S_p` の基礎値 `raw_g = effective_abv(g)` を算出。
2. `トゥーハンド` 半減判定（Lvに応じた確率 `two_hand_halve_prob[lv]`）が成功した場合、各 `raw_g > 0`（または合計正値）を半減：`raw_g = halve(raw_g, two_hand_halve_round_up)`。
3. 各グラス `g ∈ S_p` に対しパッシブ適用（杯ごと解決）：
   - `liver_total = sum(reduce * count)`、`bad_buzz_total = bad_buzz_delta * bad_buzz_count`
   - `d_g = raw_g`
   - If `d_g > 0`: `d_g = if clamp_liver_drink_zero { max(0, d_g - liver_total) } else { d_g - liver_total }`（お水 `-3` 等の負値には肝臓を適用しない — H4対策）
   - If `d_g >= 0 || bad_buzz_affects_water`: `d_g += bad_buzz_total`
4. `ピューキーキス` 分離：
   - If `pukey_kiss_active_lv > 0 && d_g > 0`: `kiss_transfer += d_g`（プレイヤーへの加算は `0`）
   - Else: `player_delta += d_g`
5. `player_intox = if clamp_intox_zero { max(0, player_intox + player_delta) } else { player_intox + player_delta }`

### ファムの飲酒解決
1. `錯乱の鐘` 判定：`bell_played_lv > 0` かつ確率 `bell_success_prob[lv]` 成功なら、残り2杯すべてを `S_f` とする。それ以外は残りグラスから `femme_ai_mode`（デフォルト一様ランダム）で1杯を `S_f` とする。
2. 各グラス `g ∈ S_f` について `f_g = effective_abv(g)` とし、`悪魔のお触れ` 有効時は `f_g = -f_g`。
3. 合計 `femme_delta = sum(f_g) + if decree_affects_pukey_kiss && active(Decree) { -kiss_transfer } else { kiss_transfer }`（デフォルト `decree_affects_pukey_kiss = true` [Verified]）。
4. `femme_intox = if clamp_intox_zero { max(0, femme_intox + femme_delta) } else { femme_intox + femme_delta }`（複数杯 + ピューキーキスを一括合算した上でクランプ・終杯宣告判定を実施 [Verify]）。
5. `femme_drink_counter += S_f.len() * (if active(Double) { 2 } else { 1 })`。

### ファムの祝福（`Femme's Blessing`）判定（H3 統一仕様）
- 比較値: `player_cmp = sum(effective_abv(g) for g in S_p)`、`femme_cmp = sum(effective_abv(g) for g in S_f)`。
- 判定条件:
  - `S_p` が空（`ブレイクスルー` 使用時）は、`femme_blessing_breakthrough_exempt`（デフォルト `false` = 「ファムより強い酒を飲めていない」ため `-10` 適用 [Verified]）に従う。
  - 通常・トゥーハンド時は **`player_cmp > femme_cmp`**（「ファムより強いお酒を飲む」）を満たさない場合に `player_limit = max(0, player_limit - femme_blessing_limit_penalty)`（同度数でも `-10` 適用 [Verified]）。
- 適用順序: ファムの致死判定と **同時**（ファムが致死かつプレイヤーも `-10` で致死なら `Draw`；設定 `femme_lethal_before_blessing_penalty = false` [Verified]）。
- 連戦（99 番勝負）での持ち越し: ファムの祝福による `-10` 上限低下は **そのラウンド限定** であり、次ラウンド開始時（およびロウソク消費リトライ時）に元へ戻る（`reset_femme_blessing_limit_each_round = true` [Verified]）。次ラウンド以降へ恒久的に引き継がれるのは `クールダウン` による上限低下のみ。

### 勝敗 & 終杯宣告
- `femme_overkill = femme_intox >= femme_limit + overkill_margin`
- `femme_dead`:
  - `終杯宣告` 有効時：`femme_overkill` のみ致死。もし `femme_intox >= femme_limit && !femme_overkill` なら `femme_intox = max(0, femme_limit - last_call_reset_margin)` に巻き戻って生存。
  - 通常時：`femme_intox >= femme_limit`。
- `player_dead = player_intox >= player_limit || player_limit <= 0`。
- 結果：`Both -> Draw`, `Femme only -> Win`, `Player only -> Loss`, `Neither -> Continue`。

### ターン終了処理（継続時）
1. パッシブカードの経過ターン減少（残ターン `1` → 消滅、`2` → `1`；永続 `0` は維持）。
2. 新規ドローの生成：
   - プレイヤーが飲んだ各グラス `g ∈ S_p` の `current_bottle` に対応する解放済みトリックを1枚ずつ手札へ追加。
   - `ドーピング` で予約された `悪魔の肝臓(lv)`（残ターン `doping_liver_turns = 2`）を `S_p.len() * count` 枚追加。
   - `ブレイクスルー` Lv2+ のボーナス `チェック` を追加。
3. `ピューキーキス` 手札消去（`pukey_kiss_wipe_after_draw = true` デフォルト時）：
   - アクティブ手札を全消去（`pukey_kiss_clears_passives = true` ならパッシブも消去）し、`pukey_kiss_kept_checks[lv]` 枚の `チェック` を手札に設定。
4. 手札上限チェック：`total_hand > max_hand_size` なら `DiscardExcess` フェーズへ移行。
5. ターン内一時状態リセット（`トリプル` 有効時は `force_femme_trick = true`、`turn += 1`）し次ターンへ。
