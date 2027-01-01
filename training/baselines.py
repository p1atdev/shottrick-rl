"""Baseline policies for PGST (strictly public 135-dim observation & 48-dim action mask)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

# Action ID constants matching `shottrick_core::Action::to_id`
ACT_ACCEPT_FT = 0
ACT_CHANGE_FT = 1
ACT_ACCEPT_BOTTLES = 2
ACT_CHANGE_BOTTLES = 3
ACT_END_TRICK = 4
ACT_CHECK_BASE = 5       # 5..7
ACT_BLESSING_BASE = 8    # 8..10
ACT_HH_WATER_BASE = 11   # 11..13
ACT_HH_SPIR_BASE = 14    # 14..16
ACT_TWO_HAND = 17
ACT_COOL_OFF = 18
ACT_BELL = 19
ACT_BREAKTHROUGH = 20
ACT_DOPING = 21
ACT_PUKEY_KISS = 22
ACT_RESETTING = 23
ACT_PICK_BASE = 24       # 24..26
ACT_PICK_TWO_BASE = 27   # 27..29 -> (0,1), (0,2), (1,2)
ACT_SMASH_BASE = 30      # 30..32
ACT_DISCARD_BASE = 33    # 33..44
ACT_NEXT_ROUND = 45
ACT_SKIP_5 = 46
ACT_SKIP_10 = 47

TWO_GLASS_PAIRS = ((0, 1, 2), (0, 2, 1), (1, 2, 0))

# Observation slice indices matching `shottrick_env::obs`
OBS_PHASE = slice(0, 7)
OBS_P_LIMIT = 9          # player_limit / 100
OBS_P_MARGIN = 10        # (player_limit - player_intox) / 50
OBS_F_MARGIN = 14        # (femme_limit - femme_intox) / 50
OBS_COINS = 16           # coins / max_coins
OBS_FREE_CHANGE = 19
OBS_BELL_LV = 21
OBS_KISS_LV = 22
OBS_ABV_MULT = 26        # abv_mult / 3
OBS_FEMME_TRICKS = slice(29, 44)
OBS_HAND_BASE = 54       # 10 tricks * 3
OBS_LIVER_CUR = 85       # liver_current_reduce / 20
OBS_BAD_BUZZ_CUR = 88    # bad_buzz_current_add / 20
OBS_POOL_COUNTS = slice(91, 103)
OBS_POOL_AVG = 103       # avg_base_abv / 20
OBS_POOL_MIN = 104       # min_base_abv / 20
OBS_POOL_MAX = 105       # max_base_abv / 20
OBS_GLASS_BASE = 106     # 3 glasses * 8
OBS_ROUND_PROGRESS = 131 # round / total_rounds
OBS_ROUND_TRANSITION = 132
OBS_LIVES_NORM = 133
OBS_SHOWDOWN_ENABLED = 134

# Femme trick indices matching `shottrick_core::FemmeTrick`
FT_DOUBLE = 0
FT_TRIPLE = 1
FT_BRAIN_FOG = 2
FT_LAST_CALL = 3
FT_DECREE = 4
FT_TRICK_TAX = 5
FT_FEMME_BLESSING = 6
FT_HANGOVER = 7
FT_RESTRICTION = 12


@runtime_checkable
class BatchPolicy(Protocol):
    """Protocol for vectorized PGST policies (supports optional stateful/recurrent hooks)."""

    name: str

    def act(
        self,
        obs: np.ndarray,
        action_masks: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray: ...


def _effective_player_bottle_dmg(
    base_abv: float,
    abv_mult: int,
    liver_cur: int,
    bad_buzz_cur: int,
) -> float:
    eff = max(-99.0, min(99.0, max(-99.0, min(99.0, base_abv)) * abv_mult))
    if eff > 0.0:
        eff = max(0.0, eff - liver_cur)
    return eff + bad_buzz_cur


def _extract_glass_estimates(
    o: np.ndarray,
    p_margin: int,
    f_margin: int,
) -> tuple[list[float], list[float], list[float], list[float], list[float], bool]:
    """Extract per-glass `(rev, abv, safe, f_leth, f_ok, has_bayesian)` with clean ablation fallback."""
    rev = [float(o[OBS_GLASS_BASE + g * 8 + 0]) for g in range(3)]
    abv = [float(o[OBS_GLASS_BASE + g * 8 + 1]) * 100.0 for g in range(3)]
    safe = [float(o[OBS_GLASS_BASE + g * 8 + 5]) for g in range(3)]
    f_leth = [float(o[OBS_GLASS_BASE + g * 8 + 6]) for g in range(3)]
    f_ok = [float(o[OBS_GLASS_BASE + g * 8 + 7]) for g in range(3)]

    # Detect `include_bayesian_features = false` ablation on unrevealed glasses:
    # all unrevealed slots have abv==0, safe==0, f_leth==0 while Block 8 pool is populated.
    pool_size = round(float(o[OBS_POOL_COUNTS].sum()) * 3.0)
    has_bayesian = True
    if pool_size > 0:
        unrev_all_zero = any(
            rev[g] == 0.0
            and abv[g] == 0.0
            and safe[g] == 0.0
            and f_leth[g] == 0.0
            and float(o[OBS_GLASS_BASE + g * 8 + 3]) == 0.0
            and float(o[OBS_GLASS_BASE + g * 8 + 4]) == 0.0
            for g in range(3)
        )
        if unrev_all_zero:
            has_bayesian = False
            abv_mult = max(1, round(float(o[OBS_ABV_MULT]) * 3.0))
            liver_cur = round(float(o[OBS_LIVER_CUR]) * 20.0)
            bad_buzz_cur = round(float(o[OBS_BAD_BUZZ_CUR]) * 20.0)
            avg_base = float(o[OBS_POOL_AVG]) * 20.0
            min_base = float(o[OBS_POOL_MIN]) * 20.0
            max_base = float(o[OBS_POOL_MAX]) * 20.0
            decree = o[OBS_FEMME_TRICKS][FT_DECREE] > 0.75
            kiss_active = o[OBS_KISS_LV] > 0.0

            for g in range(3):
                if rev[g] > 0.0:
                    continue
                b_mult = max(1.0, float(np.exp(float(o[OBS_GLASS_BASE + g * 8 + 2]) * np.log(99.0))))
                est_abv = max(-99.0, min(99.0, max(-99.0, min(99.0, avg_base * b_mult)) * abv_mult))
                abv[g] = est_abv
                min_dmg = _effective_player_bottle_dmg(
                    max(-99.0, min(99.0, min_base * b_mult)), abv_mult, liver_cur, bad_buzz_cur
                )
                max_dmg = _effective_player_bottle_dmg(
                    max(-99.0, min(99.0, max_base * b_mult)), abv_mult, liver_cur, bad_buzz_cur
                )
                if kiss_active:
                    safe[g] = 1.0
                elif max_dmg < p_margin - 1e-4:
                    safe[g] = 1.0
                elif min_dmg >= p_margin - 1e-4:
                    safe[g] = 0.0
                else:
                    safe[g] = 0.5
                f_dmg = -est_abv if decree else est_abv
                f_leth[g] = 1.0 if f_dmg >= f_margin - 1e-4 else 0.0
                f_ok[g] = 1.0 if f_dmg >= f_margin + 10.0 - 1e-4 else 0.0

    return rev, abv, safe, f_leth, f_ok, has_bayesian


class RandomPolicy:
    """Uniform random selection among legal actions."""

    name = "random"

    def act(
        self,
        obs: np.ndarray,
        action_masks: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        u = rng.random(action_masks.shape, dtype=np.float32)
        u = np.where(action_masks, u + 1.0, -1.0)
        return u.argmax(axis=1).astype(np.int64)


class SafeGreedyPolicy:
    """Defensive baseline: checks glasses, cools off in danger, picks safest glass, keeps defensive hand."""

    name = "safe_greedy"

    def act(
        self,
        obs: np.ndarray,
        action_masks: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n = obs.shape[0]
        actions = np.empty((n,), dtype=np.int64)
        for i in range(n):
            actions[i] = self._act_one(obs[i], action_masks[i])
        return actions

    def _act_one(self, o: np.ndarray, m: np.ndarray) -> int:
        legal = np.flatnonzero(m)
        if legal.size == 0:
            return 0  # Safe no-op placeholder for already-terminal slots
        if o[OBS_ROUND_TRANSITION] > 0.5:
            if m[ACT_SKIP_10]:
                return ACT_SKIP_10
            if m[ACT_SKIP_5]:
                return ACT_SKIP_5
            return ACT_NEXT_ROUND if m[ACT_NEXT_ROUND] else int(legal[0])
        if float(o[OBS_PHASE].max()) <= 0.0:
            return int(legal[0])

        phase = int(np.argmax(o[OBS_PHASE]))
        p_margin = round(float(o[OBS_P_MARGIN]) * 50.0)
        p_limit = round(float(o[OBS_P_LIMIT]) * 100.0)
        f_margin = round(float(o[OBS_F_MARGIN]) * 50.0)
        abv_mult = max(1, round(float(o[OBS_ABV_MULT]) * 3.0))
        liver_cur = round(float(o[OBS_LIVER_CUR]) * 20.0)
        bad_buzz_cur = round(float(o[OBS_BAD_BUZZ_CUR]) * 20.0)
        decree = o[OBS_FEMME_TRICKS][FT_DECREE] > 0.75

        candidate = int(legal[0])

        if phase == 0:  # FemmeTrickDecision
            candidate = ACT_ACCEPT_FT
        elif phase == 1:  # BottleDecision
            min_base = round(float(o[OBS_POOL_MIN]) * 20.0)
            eff_min = _effective_player_bottle_dmg(min_base, abv_mult, liver_cur, bad_buzz_cur)
            if m[ACT_CHANGE_BOTTLES] and eff_min >= p_margin - 1e-4:
                candidate = ACT_CHANGE_BOTTLES
            else:
                candidate = ACT_ACCEPT_BOTTLES
        elif phase == 2:  # TrickPhase
            _, _, safe, _, _, _ = _extract_glass_estimates(o, p_margin, f_margin)
            checked = None
            for g in range(3):
                if m[ACT_CHECK_BASE + g]:
                    checked = ACT_CHECK_BASE + g
                    break
            if checked is not None:
                candidate = checked
            elif m[ACT_COOL_OFF] and (
                (max(safe) < 0.5 and p_limit > 3)
                or (p_margin <= 6 and p_limit >= 12)
            ):
                candidate = ACT_COOL_OFF
            elif m[ACT_BREAKTHROUGH] and max(safe) < 0.5:
                candidate = ACT_BREAKTHROUGH
            else:
                candidate = ACT_END_TRICK
        elif phase == 3:  # PickOneGlass
            _, abv, safe, _, _, _ = _extract_glass_estimates(o, p_margin, f_margin)
            best_g = None
            best_score = -1e18
            for g in range(3):
                if not m[ACT_PICK_BASE + g]:
                    continue
                score = safe[g] * 100.0 - abv[g]
                if score > best_score:
                    best_score = score
                    best_g = g
            if best_g is not None:
                candidate = ACT_PICK_BASE + best_g
        elif phase == 4:  # PickTwoGlasses
            _, abv, _, _, _, _ = _extract_glass_estimates(o, p_margin, f_margin)
            best_p = None
            best_score = -1e18
            for p_idx, (a, b, rem) in enumerate(TWO_GLASS_PAIRS):
                if not m[ACT_PICK_TWO_BASE + p_idx]:
                    continue
                femme_dmg = -abv[rem] if decree else abv[rem]
                score = femme_dmg - (abv[a] + abv[b])
                if score > best_score:
                    best_score = score
                    best_p = p_idx
            if best_p is not None:
                candidate = ACT_PICK_TWO_BASE + best_p
        elif phase == 5:  # SmashGlass
            _, abv, _, _, _, _ = _extract_glass_estimates(o, p_margin, f_margin)
            # Smash the glass that leaves the highest damage to Femme on the remaining 2 glasses
            best_g = None
            best_score = -1e18
            for g in range(3):
                if not m[ACT_SMASH_BASE + g]:
                    continue
                rem_dmg = sum((-abv[j] if decree else abv[j]) for j in range(3) if j != g)
                if rem_dmg > best_score:
                    best_score = rem_dmg
                    best_g = g
            if best_g is not None:
                candidate = ACT_SMASH_BASE + best_g
        elif phase == 6:  # DiscardExcess
            # Discard Bad Buzz first, then cards SafeGreedy never plays so its hand never clogs!
            discard_order = (
                ACT_DISCARD_BASE + 11, # BadBuzz
                ACT_DISCARD_BASE + 9,  # ResettingShot
                ACT_DISCARD_BASE + 1,  # TwoHand
                ACT_DISCARD_BASE + 6,  # Doping
                ACT_DISCARD_BASE + 7,  # HeavenHell
                ACT_DISCARD_BASE + 4,  # Bell
                ACT_DISCARD_BASE + 3,  # Blessing
                ACT_DISCARD_BASE + 8,  # PukeyKiss
                ACT_DISCARD_BASE + 5,  # Breakthrough
                ACT_DISCARD_BASE + 2,  # CoolOff
                ACT_DISCARD_BASE + 0,  # Check
                ACT_DISCARD_BASE + 10, # DevilLiver
            )
            for aid in discard_order:
                if m[aid]:
                    candidate = aid
                    break

        return candidate if m[candidate] else int(legal[0])


class ComboHeuristicPolicy:
    """Domain-engineered PGST player: Check -> Blessing/HeavenHell -> Bell/PukeyKiss/TwoHand."""

    name = "combo_heuristic"

    def act(
        self,
        obs: np.ndarray,
        action_masks: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n = obs.shape[0]
        actions = np.empty((n,), dtype=np.int64)
        for i in range(n):
            actions[i] = self._act_one(obs[i], action_masks[i])
        return actions

    def _act_one(self, o: np.ndarray, m: np.ndarray) -> int:
        legal = np.flatnonzero(m)
        if legal.size == 0:
            return 0  # Safe no-op placeholder for already-terminal slots
        if o[OBS_ROUND_TRANSITION] > 0.5:
            # Skip tough mid/late rounds while keeping a coin buffer for rerolls
            if m[ACT_SKIP_10] and o[OBS_ROUND_PROGRESS] >= 0.25 and o[OBS_COINS] >= 0.90:
                return ACT_SKIP_10
            if m[ACT_SKIP_5] and o[OBS_ROUND_PROGRESS] >= 0.20 and o[OBS_COINS] >= 0.55:
                return ACT_SKIP_5
            return ACT_NEXT_ROUND if m[ACT_NEXT_ROUND] else int(legal[0])
        if float(o[OBS_PHASE].max()) <= 0.0:
            return int(legal[0])

        phase = int(np.argmax(o[OBS_PHASE]))
        p_margin = round(float(o[OBS_P_MARGIN]) * 50.0)
        p_limit = round(float(o[OBS_P_LIMIT]) * 100.0)
        f_margin = round(float(o[OBS_F_MARGIN]) * 50.0)
        abv_mult = max(1, round(float(o[OBS_ABV_MULT]) * 3.0))
        liver_cur = round(float(o[OBS_LIVER_CUR]) * 20.0)
        bad_buzz_cur = round(float(o[OBS_BAD_BUZZ_CUR]) * 20.0)

        candidate = int(legal[0])

        if phase == 0:  # FemmeTrickDecision
            if m[ACT_CHANGE_FT]:
                ft = o[OBS_FEMME_TRICKS]
                bad = (
                    ft[FT_DECREE] > 0.25
                    or ft[FT_BRAIN_FOG] > 0.25
                    or ft[FT_RESTRICTION] > 0.25
                    or (ft[FT_LAST_CALL] > 0.25 and f_margin <= 15)
                    or (ft[FT_FEMME_BLESSING] > 0.25 and p_margin <= 12)
                )
                if bad:
                    candidate = ACT_CHANGE_FT
                else:
                    candidate = ACT_ACCEPT_FT
            else:
                candidate = ACT_ACCEPT_FT

        elif phase == 1:  # BottleDecision
            if m[ACT_CHANGE_BOTTLES]:
                min_base = round(float(o[OBS_POOL_MIN]) * 20.0)
                eff_min = _effective_player_bottle_dmg(min_base, abv_mult, liver_cur, bad_buzz_cur)
                # Reroll unconditionally whenever all 3 bottles are lethal to player (respecting abv_mult/passives)
                if eff_min >= p_margin - 1e-4:
                    candidate = ACT_CHANGE_BOTTLES
                else:
                    candidate = ACT_ACCEPT_BOTTLES
            else:
                candidate = ACT_ACCEPT_BOTTLES

        elif phase == 2:  # TrickPhase
            rev, abv, safe, f_leth, _, has_bayes = _extract_glass_estimates(o, p_margin, f_margin)
            decree = o[OBS_FEMME_TRICKS][FT_DECREE] > 0.75
            trick_tax = o[OBS_FEMME_TRICKS][FT_TRICK_TAX] > 0.75
            kiss_active = o[OBS_KISS_LV] > 0.0
            pool_rem = round(float(o[OBS_POOL_COUNTS].sum()) * 3.0)

            # 1. Check an unchecked glass whenever Bayesian pool still has > 1 unrevealed candidate
            #    (or any glass is unrevealed under non-Bayesian ablation).
            want_check = (not has_bayes) or (pool_rem > 1)
            check_act = None
            if want_check:
                for g in range(3):
                    if m[ACT_CHECK_BASE + g]:
                        check_act = ACT_CHECK_BASE + g
                        break

            # Break-glass emergency under TrickTax: don't burn last coins on non-saving tricks if Breakthrough saves us
            # Note: Under Decree, PukeyKiss transfer reduces Femme's intox, so only treat it as an offensive combo when !decree.
            can_kiss_combo = (not decree) and (kiss_active or (m[ACT_PUKEY_KISS] and max(abv) >= 5.0 - 1e-4))
            need_breakthrough = (not can_kiss_combo) and (max(safe) < 0.6)
            if check_act is not None and not (trick_tax and need_breakthrough and m[ACT_BREAKTHROUGH]):
                candidate = check_act

            # 2. CoolOff if player is in lethal danger and cannot PukeyKiss
            elif m[ACT_COOL_OFF] and not can_kiss_combo and (
                (max(safe) < 0.5 and p_limit > 3)
                or (max(safe) < 0.75 and p_limit >= 12)
            ):
                candidate = ACT_COOL_OFF

            # 3. Breakthrough immediately if TrickTax might starve us or no safe glass exists and we won't combo
            elif need_breakthrough and m[ACT_BREAKTHROUGH] and trick_tax:
                candidate = ACT_BREAKTHROUGH

            else:
                safe_g = max(range(3), key=lambda g: (safe[g], -abv[g]))
                others = [g for g in range(3) if g != safe_g]

                # 4. Doping before drinking (only when NOT about to Breakthrough -> 0 drinks!)
                if m[ACT_DOPING] and not can_kiss_combo and (max(safe) >= 0.6 or not m[ACT_BREAKTHROUGH]):
                    candidate = ACT_DOPING

                # 5. Heaven & Hell
                elif max(safe) < 0.75 and not can_kiss_combo and m[ACT_HH_WATER_BASE + max(range(3), key=lambda g: abv[g])]:
                    target = max(range(3), key=lambda g: abv[g])
                    candidate = ACT_HH_WATER_BASE + target
                elif not decree and (
                    (weak_other := min(others, key=lambda g: abv[g])) is not None
                    and abv[weak_other] < 5.0 - 1e-4
                    and m[ACT_HH_SPIR_BASE + weak_other]
                ):
                    candidate = ACT_HH_SPIR_BASE + weak_other
                elif decree and (
                    (strong_other := max(others, key=lambda g: abv[g])) is not None
                    and abv[strong_other] > 0.0
                    and m[ACT_HH_WATER_BASE + strong_other]
                ):
                    # Under Decree, Water(-3) deals +3 damage to Femme!
                    candidate = ACT_HH_WATER_BASE + strong_other

                # 6. Demon's Blessing: buff highest-ABV glass for Femme (or BEFORE PukeyKiss transfer,
                #    since PukeyKiss immediately transitions to PickOneGlass), or bless Water(-3) under Decree.
                elif can_kiss_combo and not trick_tax and (
                    kiss_cands := [
                        g
                        for g in range(3)
                        if abv[g] > 0.0
                        and not (rev[g] > 0.0 and abv[g] >= 99.0 - 1e-4)
                        and m[ACT_BLESSING_BASE + g]
                    ]
                ):
                    target = max(kiss_cands, key=lambda g: abv[g])
                    candidate = ACT_BLESSING_BASE + target
                elif (
                    not decree
                    and (safe[safe_g] >= 0.75 or (need_breakthrough and m[ACT_BREAKTHROUGH]))
                    and (
                        bomb_cands := [
                            g
                            for g in others
                            if abv[g] > 0.0
                            and not (rev[g] > 0.0 and abv[g] >= 99.0 - 1e-4)
                            and m[ACT_BLESSING_BASE + g]
                        ]
                    )
                ):
                    bomb = max(bomb_cands, key=lambda g: abv[g])
                    candidate = ACT_BLESSING_BASE + bomb
                elif decree and (
                    water_cands := [
                        g
                        for g in others
                        if rev[g] > 0.0
                        and abv[g] < 0.0
                        and abv[g] > -99.0 + 1e-4
                        and m[ACT_BLESSING_BASE + g]
                    ]
                ):
                    # Under Decree, blessed Water deals large positive damage to Femme!
                    w_target = min(water_cands, key=lambda g: abv[g])
                    candidate = ACT_BLESSING_BASE + w_target

                # 7. PukeyKiss (phase-advancing: transitions immediately to PickOneGlass after buffs!)
                # Under Decree, PukeyKiss heals Femme, so only use it offensively when !decree
                # (or as a last-resort life-saver when Breakthrough is unavailable).
                elif m[ACT_PUKEY_KISS] and (
                    (not decree and max(abv) >= 5.0 - 1e-4)
                    or (decree and max(safe) < 0.5 and not m[ACT_BREAKTHROUGH])
                ):
                    candidate = ACT_PUKEY_KISS

                # 8. Bell of Confusion
                elif m[ACT_BELL] and (safe[safe_g] >= 0.75 or kiss_active) and (
                    sum((-abv[g] if decree else abv[g]) for g in others) >= 6.0 - 1e-4
                    or any(f_leth[g] >= 0.5 for g in others)
                ):
                    candidate = ACT_BELL

                # 9. TwoHand
                elif m[ACT_TWO_HAND] and (
                    kiss_active
                    or any(
                        (not has_bayes or pool_rem <= 1 or (rev[a] > 0.0 and rev[b] > 0.0))
                        and abv[a] + abv[b] < p_margin - 1.0 - 1e-4
                        and ((-abv[rem] if decree else abv[rem]) >= min(f_margin, 15) - 1e-4)
                        for a, b, rem in TWO_GLASS_PAIRS
                    )
                ):
                    candidate = ACT_TWO_HAND

                # 10. Breakthrough if unsafe and no PukeyKiss
                elif need_breakthrough and m[ACT_BREAKTHROUGH]:
                    candidate = ACT_BREAKTHROUGH

                # 11. ResettingShot if stuck in danger
                elif m[ACT_RESETTING] and max(safe) < 0.75 and not kiss_active:
                    candidate = ACT_RESETTING

                else:
                    candidate = ACT_END_TRICK

        elif phase == 3:  # PickOneGlass
            _, abv, safe, f_leth, f_ok, _ = _extract_glass_estimates(o, p_margin, f_margin)
            decree = o[OBS_FEMME_TRICKS][FT_DECREE] > 0.75
            kiss_active = o[OBS_KISS_LV] > 0.0

            best_g = None
            best_score = -1e18
            for g in range(3):
                if not m[ACT_PICK_BASE + g]:
                    continue
                others = [j for j in range(3) if j != g]
                femme_avg_dmg = 0.5 * sum((-abv[j] if decree else abv[j]) for j in others)
                femme_leth_avg = 0.5 * sum(f_leth[j] for j in others)
                femme_ok_avg = 0.5 * sum(f_ok[j] for j in others)

                if kiss_active:
                    kiss_raw = max(0.0, abv[g])
                    kiss_dmg = -kiss_raw if decree else kiss_raw
                    score = kiss_dmg * 3.0 + femme_avg_dmg + femme_leth_avg * 30.0
                else:
                    score = (
                        safe[g] * 120.0
                        - abv[g] * 1.2
                        + femme_avg_dmg * 1.0
                        + femme_leth_avg * 45.0
                        + femme_ok_avg * 10.0
                    )
                if score > best_score:
                    best_score = score
                    best_g = g
            if best_g is not None:
                candidate = ACT_PICK_BASE + best_g

        elif phase == 4:  # PickTwoGlasses
            _, abv, _, f_leth, _, _ = _extract_glass_estimates(o, p_margin, f_margin)
            decree = o[OBS_FEMME_TRICKS][FT_DECREE] > 0.75
            kiss_active = o[OBS_KISS_LV] > 0.0

            best_p = None
            best_score = -1e18
            for p_idx, (a, b, rem) in enumerate(TWO_GLASS_PAIRS):
                if not m[ACT_PICK_TWO_BASE + p_idx]:
                    continue
                femme_dmg = -abv[rem] if decree else abv[rem]
                if kiss_active:
                    kiss_raw = max(0.0, abv[a]) + max(0.0, abv[b])
                    kiss_dmg = -kiss_raw if decree else kiss_raw
                    score = kiss_dmg * 2.0 + femme_dmg + f_leth[rem] * 40.0
                else:
                    pair_sum = abv[a] + abv[b]
                    survives = 1.0 if pair_sum < p_margin - 1e-4 else 0.0
                    score = (
                        survives * 120.0
                        - pair_sum * 1.5
                        + femme_dmg * 1.5
                        + f_leth[rem] * 50.0
                    )
                if score > best_score:
                    best_score = score
                    best_p = p_idx
            if best_p is not None:
                candidate = ACT_PICK_TWO_BASE + best_p

        elif phase == 5:  # SmashGlass
            _, abv, _, f_leth, _, _ = _extract_glass_estimates(o, p_margin, f_margin)
            decree = o[OBS_FEMME_TRICKS][FT_DECREE] > 0.75
            best_g = None
            best_score = -1e18
            for g in range(3):
                if not m[ACT_SMASH_BASE + g]:
                    continue
                others = [j for j in range(3) if j != g]
                rem_dmg = 0.5 * sum((-abv[j] if decree else abv[j]) for j in others)
                rem_leth = 0.5 * sum(f_leth[j] for j in others)
                score = rem_dmg + rem_leth * 40.0
                if score > best_score:
                    best_score = score
                    best_g = g
            if best_g is not None:
                candidate = ACT_SMASH_BASE + best_g

        elif phase == 6:  # DiscardExcess
            discard_order = (
                ACT_DISCARD_BASE + 11, # BadBuzz
                ACT_DISCARD_BASE + 9,  # ResettingShot
                ACT_DISCARD_BASE + 1,  # TwoHand
                ACT_DISCARD_BASE + 6,  # Doping
                ACT_DISCARD_BASE + 2,  # CoolOff
                ACT_DISCARD_BASE + 7,  # HeavenHell
                ACT_DISCARD_BASE + 5,  # Breakthrough
                ACT_DISCARD_BASE + 8,  # PukeyKiss
                ACT_DISCARD_BASE + 4,  # Bell
                ACT_DISCARD_BASE + 3,  # Blessing
                ACT_DISCARD_BASE + 0,  # Check
                ACT_DISCARD_BASE + 10, # DevilLiver
            )
            for aid in discard_order:
                if m[aid]:
                    candidate = aid
                    break

        return candidate if m[candidate] else int(legal[0])


BASELINE_POLICIES: dict[str, type[BatchPolicy]] = {
    "random": RandomPolicy,
    "safe_greedy": SafeGreedyPolicy,
    "combo_heuristic": ComboHeuristicPolicy,
}
