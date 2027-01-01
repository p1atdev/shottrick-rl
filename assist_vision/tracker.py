"""Stateful PGST GameStateTracker converting `FrameReading` streams into validated `PublicState`."""

from __future__ import annotations

import copy
import json
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assist_vision.cards import ACTIVE_TRICK_NAMES
from assist_vision.perception import FrameReading, ScoreboardReading
from shottrick import encode_public_state

TRICK_INDEX: dict[str, int] = {name: i for i, name in enumerate(ACTIVE_TRICK_NAMES)}

BASE_BOTTLE_ABV: dict[str, int] = {
    "Hellquila": 5,
    "Belphemide": 1,
    "SataVodka": 5,
    "Mamontlow": 5,
    "Belzebabon": 5,
    "Luciferbuxan": 1,
    "Leviavitt": 5,
    "Asmolet": 1,
    "Water": -3,
    "HellSpirytus": 9,
    "Hellmoth": 1,
}


def abv_to_bottle_kind(abv: int, *, astaquila_active: bool = False, astaquila_abv: int = 0) -> str:
    """Map an observed integer ABV to its canonical Rust `BottleKind` name."""
    if abv == -3:
        return "Water"
    if abv == 1:
        return "Belphemide"
    if abv == 5:
        return "Hellquila"
    if abv == 9:
        return "HellSpirytus"
    if astaquila_active and abv == astaquila_abv:
        return "Astaquila"
    # Fallback by closest standard magnitude
    if abv < 0:
        return "Water"
    if abv <= 2:
        return "Belphemide"
    if abv <= 7:
        return "Hellquila"
    return "HellSpirytus"


def _default_glass() -> dict[str, Any]:
    return {
        "original_revealed": None,
        "current_revealed": None,
        "publicly_revealed": False,
        "blessing_mult": 1,
        "rule_mult_applies": True,
    }


def _default_public_state() -> dict[str, Any]:
    return {
        "phase": "BottleDecision",
        "truncated": False,
        "round": 1,
        "lives": 0,
        "turn": 1,
        "player_intox": 0,
        "player_limit": 50,
        "femme_intox": 0,
        "femme_limit": 50,
        "coins": 0,
        "femme_drink_counter": 0,
        "proposed_femme_tricks": [],
        "active_femme_tricks": [],
        "restricted_trick": None,
        "astaquila_abv": 0,
        "offered_bottles": ["Hellquila", "Hellquila", "Hellquila"],
        "glasses": [_default_glass(), _default_glass(), _default_glass()],
        "active_hand": [0] * 10,
        "livers_by_turn_lv": [[0, 0, 0, 0], [0, 0, 0, 0]],
        "bad_buzz_by_turn": [0, 0, 0],
        "free_bottle_changes_left": 0,
        "bottle_paid_changes_this_turn": 0,
        "rerolls_this_phase": 0,
        "tricks_used_this_turn": 0,
        "two_hand_played_lv": 0,
        "bell_played_lv": 0,
        "pukey_kiss_active_lv": 0,
        "doping_pending_by_lv": [0, 0, 0, 0],
    }


def write_atomic_json(path: str | Path, payload: dict[str, Any] | None) -> None:
    """Atomically write JSON via unique sibling temp file + `os.replace` with cleanup on failure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(json.dumps(payload, indent=2) + "\n")
            fh.flush()
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@dataclass
class TrackerOutput:
    state: dict[str, Any]
    valid: bool
    validation_error: str | None
    phase_changed: bool
    state_changed: bool
    event_note: str = ""
    # Skipped frames can carry a valid previous state, including startup defaults.
    ready_to_publish: bool = False
    withdraw: bool = False


class GameStateTracker:
    """Temporal state machine reconciling noisy `FrameReading`s into valid `PublicState` dicts."""

    def __init__(
        self,
        *,
        preset: str = "stage3_full_battle",
        debounce_frames: int = 1,
    ) -> None:
        self.preset = preset
        self.debounce_frames = max(1, debounce_frames)
        self._state: dict[str, Any] = _default_public_state()
        self._last_valid_state: dict[str, Any] = copy.deepcopy(self._state)

        self._candidate_screen: str | None = None
        self._result_candidate: tuple[ScoreboardReading, float] | None = None
        self._last_result_sb: ScoreboardReading | None = None
        self._result_seen = False
        self._awaiting_scores = False
        self._discard_streak: int = 0
        self._ft_streak: int = 0
        self._shrink_hand_streak: int = 0
        self._round_known = False
        self._pending_rack: FrameReading | None = None
        self._proposal_pending = False
        self._kiss_candidate: int | None = None
        self.hand_limit: int | None = None
        self._inferred_hand_limit = 0
        self._candidate_streak: int = 0
        self._last_screen: str | None = None
        self._seen_turn_glasses_phase: bool = False
        self._pending_heaven_hell_anim: bool = False
        self._last_hovered_trick: tuple[str, int] | None = None
        self._pending_breakthrough: bool = False
        self._smash_cancel_snap: dict[str, Any] | None = None
        self._trick_animation = False
        self._animation_focus: tuple[str, int] | None = None
        self._last_offered_bottles: tuple[str, str, str] | None = None
        self._last_offered_abvs: tuple[int, int, int] | None = None
        self._last_bottle_reroll_cost: int | None = None
        self._last_bottle_coins: int | None = None
        self._challenge_bonus: int | None = None
        self._rack_was_hidden = False
        self._last_proposed_ft: tuple[str, ...] | None = None
        self._last_ft_coins: int | None = None
        self._last_discard_coins: int | None = None
        self._last_discard_required: int | None = None
        self._discard_selection: list[tuple[str, int | None]] = []
        self._discard_fan: list[tuple[int, str]] = []
        self._discard_marks: tuple[int, ...] = ()
        self._limits_initialized: bool = False
        self._empty_hand_streak: int = 0
        self._bottle_vote_key: tuple[int, int, tuple[int, int, int]] | None = None
        self._bottle_slot_votes: list[dict[str, float]] = [{}, {}, {}]

    def _snapshot_internal(self) -> dict[str, Any]:
        # Only small readings and state dictionaries live here, never images.
        # Roll back turn evidence, votes and pending selections together.
        return copy.deepcopy(vars(self))

    def _restore_internal(self, snap: dict[str, Any]) -> None:
        vars(self).update(snap)

    def _reset_match_state(self) -> None:
        """Reset all match-scoped fields when starting a brand-new match or lower round."""
        lives, coins = self._state["lives"], self._state["coins"]
        self._state = _default_public_state()
        self._state["lives"] = lives
        self._state["coins"] = coins
        self._awaiting_scores = False
        self._last_result_sb = None
        self._reset_turn_local_state(advance_passives=False)
        self._limits_initialized = False
        self._round_known = False
        self._inferred_hand_limit = 0

    @property
    def has_pending_result(self) -> bool:
        return self._result_candidate is not None

    @property
    def rack_hint(self) -> tuple[int, tuple[str, ...]] | None:
        if (self._proposal_pending or self._result_seen or self._state["phase"] == "DiscardExcess"
                or (self._pending_rack is not None and self._seen_turn_glasses_phase)):
            return None
        st = self._last_valid_state
        tricks = st["proposed_femme_tricks"] or st["active_femme_tricks"]
        return (st["turn"], tuple(tricks)) if tricks else None

    @property
    def last_valid_state(self) -> dict[str, Any]:
        return copy.deepcopy(self._last_valid_state)

    def _rule_mult(self) -> int:
        fts = self._state["active_femme_tricks"]
        if "Triple" in fts:
            return 3
        if "Double" in fts:
            return 2
        return 1

    def _advance_drink_counter(self) -> None:
        # A successful bell changes the score but did not move the next
        # regular proposal (turns 16, 19, 22 after a bell on turn 15).
        step = 2 if "Double" in self._state["active_femme_tricks"] else 1
        self._state["femme_drink_counter"] = (self._state["femme_drink_counter"] + step) % 3

    def _finish_drinks(self) -> None:
        if self._pending_breakthrough and self._state["phase"] == "TrickPhase":
            # The hammer goes directly from target selection to resolution.
            self._consume_one("Breakthrough")
        drinks = {"SmashGlass": 0, "PickTwoGlasses": 2}.get(self._state["phase"], 1)
        if self._pending_breakthrough:
            drinks = 0
        pending = self._state["doping_pending_by_lv"]
        self._state["livers_by_turn_lv"] = [self._state["livers_by_turn_lv"][1], [min(8, drinks * c) for c in pending]]
        self._state["bad_buzz_by_turn"][1:] = [self._state["bad_buzz_by_turn"][2], 0]
        self._state["doping_pending_by_lv"] = [0] * 4
        kiss_lv = self._state["pukey_kiss_active_lv"]
        if kiss_lv:
            # The wipe occurs after the draw. Only level-granted Checks
            # remain in the active hand, regardless of the previous fan.
            self._state["active_hand"] = [0] * len(TRICK_INDEX)
            self._state["active_hand"][TRICK_INDEX["Check"]] = kiss_lv - 1

    def _reset_turn_local_state(self, *, advance_passives: bool) -> None:
        self._trick_animation = False
        self._animation_focus = None
        if self._state["phase"] == "DiscardExcess":
            for name, level in self._discard_selection:
                if name == "BadBuzz":
                    buzz = self._state["bad_buzz_by_turn"]
                    for idx in (0, 2, 1):
                        if buzz[idx]:
                            buzz[idx] -= 1
                            break
                    continue
                if name == "DevilLiver":
                    rows = self._state["livers_by_turn_lv"]
                    levels = (level - 1,) if level else range(4)
                    slot = next(((row, lv) for lv in levels for row in rows if row[lv]), None)
                    if slot:
                        row, lv = slot
                        row[lv] -= 1
                    continue
                idx = TRICK_INDEX[name]
                self._state["active_hand"][idx] = max(0, self._state["active_hand"][idx] - 1)
        elif advance_passives:
            self._finish_drinks()
        self._discard_selection = []
        self._discard_fan = []
        self._discard_marks = ()
        self._pending_rack = None
        self._result_seen = False
        self._result_candidate = None
        self._kiss_candidate = None
        self._proposal_pending = False
        self._last_proposed_ft = None
        self._last_ft_coins = None
        self._state["active_femme_tricks"] = []
        self._state["proposed_femme_tricks"] = []
        self._state["astaquila_abv"] = 0
        self._state["offered_bottles"] = ["Hellquila"] * 3
        self._state["glasses"] = [_default_glass(), _default_glass(), _default_glass()]
        self._state["rerolls_this_phase"] = 0
        self._state["bottle_paid_changes_this_turn"] = 0
        self._state.pop("displayed_bottle_cost", None)
        self._state.pop("displayed_femme_cost", None)
        self._state.pop("first_glass_pick", None)
        self._state.pop("discard_required", None)
        self._state.pop("change_price_unknown", None)
        self._state["free_bottle_changes_left"] = 0
        self._state["tricks_used_this_turn"] = 0
        self._state["restricted_trick"] = None
        self._state["two_hand_played_lv"] = 0
        self._state["bell_played_lv"] = 0
        self._state["pukey_kiss_active_lv"] = 0
        self._state["doping_pending_by_lv"] = [0, 0, 0, 0]
        self._seen_turn_glasses_phase = False
        self._pending_heaven_hell_anim = False
        self._pending_breakthrough = False
        self._smash_cancel_snap = None
        if not self._awaiting_scores:
            self._last_result_sb = None
        self._discard_streak = 0
        self._ft_streak = 0
        self._shrink_hand_streak = 0
        self._last_offered_bottles = None
        self._last_offered_abvs = None
        self._last_bottle_reroll_cost = None
        self._last_bottle_coins = None
        self._challenge_bonus = None
        self._rack_was_hidden = False
        self._last_hovered_trick = None
        self._last_discard_coins = None
        self._last_discard_required = None
        self._empty_hand_streak = 0
        self._bottle_vote_key = None
        self._bottle_slot_votes = [{}, {}, {}]

    def _update_scoreboard(self, reading: FrameReading) -> None:
        if reading.screen_type == "PickGlass":
            # The angled zoom regularly loses leading digits on both sides.
            # Neither score changes here; wait for a normal board on attach.
            return
        sb = reading.scoreboard
        # Reject implausible single-frame OCR limit spikes (e.g. 252 -> 2521) once initialized.
        if sb.femme_limit is not None and 1 <= sb.femme_limit <= 999:
            cur_fl = int(self._state["femme_limit"])
            if (not self._limits_initialized) or abs(sb.femme_limit - cur_fl) <= 200:
                self._state["femme_limit"] = sb.femme_limit
        if sb.player_limit is not None and 1 <= sb.player_limit <= 500:
            cur_pl = int(self._state["player_limit"])
            if (not self._limits_initialized) or abs(sb.player_limit - cur_pl) <= 100:
                self._state["player_limit"] = sb.player_limit
        if sb.femme_limit is not None and sb.player_limit is not None:
            self._limits_initialized = True

        fl = int(self._state["femme_limit"])
        pl = int(self._state["player_limit"])
        if sb.femme_intox is not None and 0 <= sb.femme_intox <= fl + 120:
            self._state["femme_intox"] = sb.femme_intox
        if sb.player_intox is not None and 0 <= sb.player_intox <= pl + 120:
            self._state["player_intox"] = sb.player_intox
        # The cyan bar keeps growing across successive Femme Tricks. Use
        # it only on initial attachment, before a turn boundary was observed.
        if self._last_offered_bottles is None and reading.screen_type == "BottleDecision" and self._last_valid_state["phase"] == "BottleDecision":
            if reading.turn and reading.turn > 3:
                self._state["femme_drink_counter"] = (reading.turn - 1) % 3
            elif sb.femme_drink_counter_est is not None:
                self._state["femme_drink_counter"] = sb.femme_drink_counter_est

    def _remaining_u_pool_bottles(self) -> list[str]:
        """Compute remaining unrevealed original-bottle species from `offered_bottles` minus checked originals."""
        pool = list(self._state["offered_bottles"])
        for g in self._state["glasses"]:
            orig = g["original_revealed"]
            if orig is not None and orig in pool:
                pool.remove(orig)
        return pool

    def _bottle_base_abv(self, name: str) -> int:
        if name == "Astaquila" and "Astaquila" in self._state["active_femme_tricks"]:
            return int(self._state["astaquila_abv"])
        return BASE_BOTTLE_ABV.get(name, 5)

    def _reconcile_glasses(self, reading: FrameReading, *, blessing_used: bool = False) -> str:
        notes: list[str] = []
        if len(reading.glass_slots) != 3 or self._last_offered_bottles is None:
            return ""

        rmult = self._rule_mult()
        saw_concrete_abv = False

        for idx, (raw, abv) in enumerate(reading.glass_slots):
            slot = self._state["glasses"][idx]
            if raw == "?" or abv is None:
                continue
            saw_concrete_abv = True

            # Case A: Glass was previously unrevealed and now shows a concrete ABV.
            if slot["current_revealed"] is None:
                u_pool_bottles = self._remaining_u_pool_bottles()
                base_mult = rmult * int(slot["blessing_mult"])
                matched_bottle: str | None = None
                matched_bless_mult: int = int(slot["blessing_mult"])

                if not self._pending_heaven_hell_anim:
                    # 1. Exact check reveal (blessing_mult unchanged).
                    # A Lv.MAX blessing on a 1-degree bottle also reads 5.
                    for candidate_name in ([] if blessing_used else u_pool_bottles):
                        base_v = self._bottle_base_abv(candidate_name)
                        eff = max(-99, min(99, base_v * base_mult))
                        if eff == abv:
                            matched_bottle = candidate_name
                            break

                    # 2. Blessing cast directly on an unrevealed glass (`blessing_reveals_glass = true`).
                    if matched_bottle is None and int(slot["blessing_mult"]) == 1:
                        for b_mult in (2, 3, 4, 5):
                            for candidate_name in u_pool_bottles:
                                base_v = self._bottle_base_abv(candidate_name)
                                eff = max(-99, min(99, base_v * rmult * b_mult))
                                if eff == abv:
                                    matched_bottle = candidate_name
                                    matched_bless_mult = b_mult
                                    break
                            if matched_bottle is not None:
                                break

                if matched_bottle is not None:
                    slot["original_revealed"] = matched_bottle
                    slot["current_revealed"] = matched_bottle
                    slot["publicly_revealed"] = False
                    slot["rule_mult_applies"] = True
                    slot["blessing_mult"] = matched_bless_mult
                    if matched_bless_mult > 1:
                        notes.append(f"G{idx+1} blessed={matched_bottle}x{matched_bless_mult}({abv:+d})")
                    else:
                        notes.append(f"G{idx+1} checked={matched_bottle}({abv:+d})")
                elif abv in (-3, 9):
                    # Heaven & Hell replacement (Water -3 or HellSpirytus +9): publicly revealed, no rule mult, blessing reset.
                    bname = "Water" if abv == -3 else "HellSpirytus"
                    slot["current_revealed"] = bname
                    slot["publicly_revealed"] = True
                    slot["rule_mult_applies"] = False
                    slot["blessing_mult"] = 1
                    notes.append(f"G{idx+1} H&H={bname}({abv:+d})")
            else:
                # Case B: Glass was ALREADY revealed — check if H&H replaced it or Blessing multiplied it!
                cur_b = slot["current_revealed"]
                cur_base = self._bottle_base_abv(cur_b)
                cur_rmult = rmult if slot["rule_mult_applies"] else 1
                expected_now = max(-99, min(99, cur_base * int(slot["blessing_mult"]) * cur_rmult))
                if abv != expected_now:
                    can_bless = any(expected_now * m == abv for m in (2, 3, 4, 5))
                    if abv in (-3, 9) and (self._pending_heaven_hell_anim or not can_bless):
                        bname = "Water" if abv == -3 else "HellSpirytus"
                        slot["current_revealed"] = bname
                        slot["publicly_revealed"] = True
                        slot["rule_mult_applies"] = False
                        slot["blessing_mult"] = 1
                        notes.append(f"G{idx+1} overwritten H&H={bname}({abv:+d})")
                    elif cur_base != 0:
                        denom = cur_base * cur_rmult
                        if abv % denom == 0:
                            new_mult = abv // denom
                            if 1 <= new_mult <= 99:
                                slot["blessing_mult"] = int(new_mult)
                                notes.append(f"G{idx+1} blessed x{new_mult}")
                        elif abs(abv) == 99 and ((abv > 0) == (denom > 0)):
                            # Clamped ±99 blessing (e.g. +9 * 3 * 4 = 108 -> +99).
                            cur_m = int(slot["blessing_mult"])
                            for step in (2, 3, 4, 5):
                                cand_m = min(99, cur_m * step)
                                if max(-99, min(99, denom * cand_m)) == abv:
                                    slot["blessing_mult"] = cand_m
                                    notes.append(f"G{idx+1} blessed(clamped) x{cand_m}")
                                    break

        # Clear pending Heaven & Hell flag once glasses are re-observed so a same-ABV overwrite
        # (e.g. Water -> Water) cannot keep blocking subsequent Check reveals for the rest of the turn.
        if saw_concrete_abv and self._pending_heaven_hell_anim:
            self._pending_heaven_hell_anim = False

        return "; ".join(notes)

    def _vote_bottle_rack(
        self,
        abvs: list[int | None],
        raw_kinds: list[str],
        scores: list[float],
        margins: list[float],
    ) -> list[str]:
        """Confidence-weighted EMA temporal voting per bottle slot to suppress single-frame sway noise."""
        abv_tuple = (
            int(abvs[0]) if abvs[0] is not None else 0,
            int(abvs[1]) if abvs[1] is not None else 0,
            int(abvs[2]) if abvs[2] is not None else 0,
        )
        vote_key = (int(self._state["turn"]), int(self._state["coins"]), abv_tuple)
        if vote_key != self._bottle_vote_key:
            self._bottle_vote_key = vote_key
            self._bottle_slot_votes = [{}, {}, {}]

        smoothed: list[str] = []
        for idx in range(3):
            kind = raw_kinds[idx]
            score = scores[idx] if idx < len(scores) else 0.8
            margin = margins[idx] if idx < len(margins) else 0.3
            slot_votes = self._bottle_slot_votes[idx]
            # Exponential decay ensures a real free reroll with identical (turn, coins, abvs)
            # overtakes old votes within 2 clean frames, while a single noisy frame is outvoted.
            for k in list(slot_votes.keys()):
                slot_votes[k] *= 0.55
            weight = max(0.05, float(score) * (0.25 + max(0.0, float(margin))))
            slot_votes[kind] = slot_votes.get(kind, 0.0) + weight
            best_kind = max(slot_votes.items(), key=lambda kv: kv[1])[0]
            smoothed.append(best_kind)
        return smoothed

    def _consume_one(self, name: str) -> None:
        hand = self._state["active_hand"]
        idx = TRICK_INDEX[name]
        if hand[idx]:
            old = hand.copy()
            hand[idx] -= 1
            self._apply_consumed_trick_effects(old, hand)

    def _apply_consumed_trick_effects(self, prev_hand: list[int], new_hand: list[int]) -> None:
        """Apply deterministic in-TrickPhase deltas when unobstructed hand counts drop."""
        consumed_total = 0
        for i in range(10):
            if prev_hand[i] > new_hand[i]:
                consumed_total += prev_hand[i] - new_hand[i]
        if consumed_total <= 0:
            return

        self._state["tricks_used_this_turn"] = min(
            20, int(self._state["tricks_used_this_turn"]) + consumed_total
        )
        if "TrickTax" in self._state["active_femme_tricks"]:
            tax = 100 * self._rule_mult() * consumed_total
            self._state["coins"] = max(0, int(self._state["coins"]) - tax)

        def level_index(name: str) -> int:
            if self._animation_focus and self._animation_focus[0] == name:
                return max(0, min(3, self._animation_focus[1] - 1))
            return 0

        cool_off_used = max(0, prev_hand[TRICK_INDEX["CoolOff"]] - new_hand[TRICK_INDEX["CoolOff"]])
        if cool_off_used > 0:
            idx = level_index("CoolOff")
            self._state["player_intox"] = max(0, self._state["player_intox"] - (8, 8, 8, 10)[idx] * cool_off_used)
            self._state["player_limit"] = max(1, self._state["player_limit"] - (3, 2, 1, 1)[idx] * cool_off_used)

        doping_used = max(0, prev_hand[TRICK_INDEX["Doping"]] - new_hand[TRICK_INDEX["Doping"]])
        if doping_used > 0:
            idx = level_index("Doping")
            self._state["doping_pending_by_lv"][idx] = min(
                8, int(self._state["doping_pending_by_lv"][idx]) + doping_used
            )

    def _update_hand_from_detections(self, reading: FrameReading, *, track_consumption: bool = False) -> None:
        if reading.hovered_card is not None:
            lv = reading.hovered_card_lv or 1
            if reading.hovered_card in TRICK_INDEX:
                self._last_hovered_trick = (reading.hovered_card, lv)
            else:
                self._last_hovered_trick = None
                if reading.hovered_card == "BadBuzz":
                    if sum(self._state["bad_buzz_by_turn"]) == 0:
                        self._state["bad_buzz_by_turn"][2] = 1
                elif reading.hovered_card == "DevilLiver":
                    total_livers = sum(sum(r) for r in self._state["livers_by_turn_lv"])
                    if total_livers == 0:
                        lv_idx = max(0, min(3, lv - 1))
                        self._state["livers_by_turn_lv"][1][lv_idx] = 1
        else:
            # Clear hovered trick whenever cursor moves away so stale hovers cannot hijack later phases.
            self._last_hovered_trick = None

        counts = [0] * 10
        bright_tricks: list[str] = []
        det_bad_buzz = 0
        det_devil_liver = 0
        for card in reading.detected_cards:
            idx = TRICK_INDEX.get(card.name)
            if idx is not None:
                counts[idx] += 1
                if card.bright and card.name not in bright_tricks:
                    bright_tricks.append(card.name)
            elif card.name == "BadBuzz":
                det_bad_buzz += 1
            elif card.name == "DevilLiver":
                det_devil_liver += 1

        if det_bad_buzz > sum(self._state["bad_buzz_by_turn"]):
            missing_bb = det_bad_buzz - sum(self._state["bad_buzz_by_turn"])
            self._state["bad_buzz_by_turn"][2] = min(8, self._state["bad_buzz_by_turn"][2] + missing_bb)
        total_livers = sum(sum(r) for r in self._state["livers_by_turn_lv"])
        if det_devil_liver > total_livers:
            missing_dl = det_devil_liver - total_livers
            lv_idx = max(0, min(3, (reading.hovered_card_lv or 1) - 1)) if reading.hovered_card == "DevilLiver" else 0
            self._state["livers_by_turn_lv"][1][lv_idx] = min(8, self._state["livers_by_turn_lv"][1][lv_idx] + missing_dl)

        # Ensure hovered active card is also represented in detected counts.
        if reading.hovered_card in TRICK_INDEX:
            h_idx = TRICK_INDEX[reading.hovered_card]
            if counts[h_idx] == 0:
                counts[h_idx] = 1

        prev_hand = list(self._state["active_hand"])
        passives = sum(self._state["bad_buzz_by_turn"]) + sum(map(sum, self._state["livers_by_turn_lv"]))
        limit = self.hand_limit or self._inferred_hand_limit or 8
        hard_limit = self.hand_limit or 8
        if passives and sum(counts) + passives > limit and reading.screen_type != "DiscardExcess":
            # A dim passive can correlate with a weak edge template.
            for card in sorted(reading.detected_cards, key=lambda c: c.score):
                if sum(counts) + passives <= limit or card.score >= 0.8:
                    break
                if card.name in TRICK_INDEX and card.name != reading.hovered_card:
                    counts[TRICK_INDEX[card.name]] -= 1
        # A controller focus tooltip can remain open for the entire turn.
        # After a card animation, reconcile a single missing card even then.
        if (track_consumption and self._trick_animation and self._animation_focus
                and self._animation_focus[0] in ("CoolOff", "Doping") and reading.hovered_card
                and sum(counts) == sum(prev_hand) - 1):
            # A partly covered edge card can switch identities when the fan
            # closes. Only the focused card can disappear in these animations.
            used = TRICK_INDEX[self._animation_focus[0]]
            if prev_hand[used] == counts[used] + 1:
                counts = prev_hand.copy()
                counts[used] -= 1
        if (track_consumption and self._trick_animation and self._animation_focus
                and self._animation_focus[0] == "ResettingShot" and prev_hand[TRICK_INDEX["ResettingShot"]]):
            # The other cards are replaced, not played. A bonus Check can
            # bring the new hand back to its original size.
            self._consume_one("ResettingShot")
            self._state["active_hand"] = counts
            self._empty_hand_streak = 0
        elif ("Hangover" in self._state["active_femme_tricks"] and not track_consumption
                and sum(counts) + passives == limit):
            # Hangover replaces a card, even when the passive tooltip is open.
            self._state["active_hand"] = counts
            self._empty_hand_streak = 0
        elif (track_consumption and self._trick_animation and sum(prev_hand) == sum(counts) + 1
                and all(a >= b for a, b in zip(prev_hand, counts))):
            self._state["active_hand"] = counts
            self._apply_consumed_trick_effects(prev_hand, counts)
            self._empty_hand_streak = 0
        elif reading.hovered_card is not None:
            # Tooltip covers lower/middle cards while hovering: normally never shrink hand counts
            # during hover. Only replace on hover when merging exceeds `hard_limit` AND it is clearly
            # a multi-card ResettingShot hand swap; ignore transient 1-card misclassifications.
            self._empty_hand_streak = 0
            merged = [max(prev_hand[i], counts[i]) for i in range(10)]
            if sum(merged) + passives > hard_limit:
                if (
                    track_consumption
                    and sum(counts) + passives <= hard_limit
                    and prev_hand[TRICK_INDEX["ResettingShot"]] > 0
                    and sum(max(0, b - a) for a, b in zip(prev_hand, counts)) >= 2
                ):
                    self._consume_one("ResettingShot")
                    self._state["active_hand"] = counts
            else:
                self._state["active_hand"] = merged
        elif reading.detected_cards:
            # Unobstructed hand fan: synchronize exact detected card counts.
            self._empty_hand_streak = 0
            self._state["active_hand"] = counts
            if track_consumption:
                self._apply_consumed_trick_effects(prev_hand, counts)
        else:
            # Unobstructed empty hand: clear after 2 consecutive frames to avoid single-frame drops.
            self._empty_hand_streak += 1
            if self._empty_hand_streak >= 2:
                self._state["active_hand"] = [0] * 10
                if track_consumption:
                    self._apply_consumed_trick_effects(prev_hand, [0] * 10)

        # Focus is allowed even on disabled cards. A tooltip also obscures
        # the fan, so only use artwork brightness on an unobstructed hand.
        if "Restriction" in self._state["active_femme_tricks"]:
            if reading.hovered_card is None and len(bright_tricks) == 1:
                self._state["restricted_trick"] = bright_tricks[0]
            elif reading.hovered_card in TRICK_INDEX:
                if reading.hovered_card_enabled:
                    self._state["restricted_trick"] = reading.hovered_card
        if reading.hovered_card_enabled is False or reading.screen_type == "HandView":
            self._last_hovered_trick = None

    def _can_kiss(self, lv: int) -> bool:
        st = self._state
        active = st["active_femme_tricks"]
        threshold = max(1, st["player_limit"] - (5 - lv)) + (20 if "BrainFog" in active else 0)
        return (1 <= lv <= 4 and st["active_hand"][TRICK_INDEX["PukeyKiss"]] > 0
                and st["player_intox"] >= threshold and not st["bell_played_lv"]
                and ("TrickTax" not in active or st["coins"] >= 100 * self._rule_mult())
                and ("Restriction" not in active or st["restricted_trick"] == "PukeyKiss"))

    def _set_price(self, kind: str, price: int | None) -> None:
        key = f"displayed_{kind}_cost"
        if price is None:
            self._state.pop(key, None)
            self._state["change_price_unknown"] = True
        else:
            self._state[key] = price
            self._state.pop("change_price_unknown", None)
        if kind == "bottle":
            self._state["free_bottle_changes_left"] = int(price == 0)

    def _track_discards(self, reading: FrameReading, counts: list[int]) -> None:
        n = reading.discard_selected
        if n is None or not 0 <= n <= (reading.discard_required or 1):
            return
        if n == 0:
            self._discard_selection.clear()
            self._discard_marks = ()
            if len(reading.detected_cards) >= len(self._discard_fan):
                self._discard_fan = [(c.cx, c.name) for c in reading.detected_cards]
            return
        chosen = self._discard_selection
        if n == len(chosen):
            return  # Focus can move independently of the selected cards.
        hand = self._state["active_hand"]
        inventory = Counter({name: hand[i] for name, i in TRICK_INDEX.items()})
        inventory["BadBuzz"] = sum(self._state["bad_buzz_by_turn"])
        livers = Counter({i + 1: sum(row[i] for row in self._state["livers_by_turn_lv"]) for i in range(4)})
        inventory["DevilLiver"] = sum(livers.values())
        remaining = inventory.copy()
        for name, lv in chosen:
            remaining[name] -= 1
            if name == "DevilLiver" and lv:
                livers[lv] -= 1
        missing = [name for name, i in TRICK_INDEX.items() for _ in range(remaining[name] - counts[i])]
        marks = tuple(reading.discard_marks)
        new_marks = [x for x in marks if all(abs(x - old) > 35 for old in self._discard_marks)]
        self._discard_marks = marks
        hover = reading.hovered_card
        level = reading.hovered_card_lv if hover == "DevilLiver" else None
        if n < len(chosen):
            if n == len(chosen) - 1:
                if (hover, level) in chosen:
                    chosen.remove((hover, level))
                elif hover == "DevilLiver":
                    fallback = next((item for item in reversed(chosen) if item[0] == "DevilLiver"), None)
                    if fallback is not None:
                        chosen.remove(fallback)
                    else:
                        chosen.clear()
                else:
                    chosen.clear()
            else:
                chosen.clear()
            return

        # Compare marks with the original fan: selected artwork can vanish.
        # Outer-left cards tilt CCW so their upper-right check mark sits closer to cx (~25..60px),
        # while center/right cards sit ~75..145px to the right of cx.
        marked = []
        for x in new_marks:
            hits = []
            for cx, name in self._discard_fan:
                dx = x - cx
                if 15 <= dx <= 165:
                    exp_dx = 25.0 + 100.0 * min(1.0, max(0.0, (cx - 250.0) / 1050.0))
                    hits.append((abs(dx - exp_dx), name))
            if hits:
                marked.append(min(hits)[1])
        needed = n - len(chosen)
        if needed == 1 and hover in ("DevilLiver", "BadBuzz") and remaining[hover] > 0:
            additions = [hover]
        elif len(marked) == needed and not (Counter(marked) - remaining):
            additions = marked
        elif len(missing) == needed and hover not in ("BadBuzz", "DevilLiver"):
            additions = missing
        elif needed == 1 and hover and remaining[hover] > 0:
            additions = [hover]
        else:
            return
        for name in additions:
            if name == "DevilLiver":
                lv_pick = level if (level is not None and livers[level] > 0) else next(
                    (lv for lv in reversed(livers) if livers[lv]), None
                )
                if lv_pick is None or livers[lv_pick] <= 0:
                    continue
                livers[lv_pick] -= 1
                chosen.append((name, lv_pick))
            else:
                chosen.append((name, None))

    def _activate_rules(self, observed: list[str], post_halving: int | None) -> None:
        st = self._state
        prior = st["active_femme_tricks"]
        known = st["proposed_femme_tricks"] or prior
        rules = known if set(observed) < set(known) else observed
        rules = [ft for ft in rules if not (ft == "Triple" and "Double" in rules)]
        if "Hangover" in rules and "Hangover" not in prior:
            st["bad_buzz_by_turn"][2] = min(8, st["bad_buzz_by_turn"][2] + 1)
        if "Astaquila" in rules and "Astaquila" not in prior:
            st["astaquila_abv"] = post_halving if post_halving is not None else st["femme_intox"] // 2
            st["femme_intox"] = st["astaquila_abv"]
        st["active_femme_tricks"] = rules
        st["proposed_femme_tricks"] = []
        st.pop("displayed_femme_cost", None)
        self._last_proposed_ft = self._last_ft_coins = None
        self._apply_femme_trick_invariants()

    def _new_match(self, reading: FrameReading) -> bool:
        started = self._seen_turn_glasses_phase or self._last_offered_bottles is not None
        return ((reading.turn == 1 and (self._seen_turn_glasses_phase or self._state["turn"] > 1))
                or (started and self._round_known and reading.round_num is not None
                    and reading.round_num != self._state["round"]))

    def _enter_play(self, reading: FrameReading) -> bool:
        """Recover a missed rack and report whether this starts another turn."""
        st = self._state
        pending = self._pending_rack
        after_pick = st["phase"] in ("PickOneGlass", "PickTwoGlasses") or (
            st["phase"] == "SmashGlass" and self._smash_cancel_snap is None
        )
        boundary = (self._result_seen or st["phase"] == "DiscardExcess"
                    or (after_pick and reading.screen_type in ("TrickPhase", "TrickTarget"))
                    or ((pending is not None or self._proposal_pending) and self._seen_turn_glasses_phase))
        if boundary:
            if pending and self._new_match(pending):
                self._reset_match_state()
                st = self._state
            else:
                self._advance_drink_counter()
                self._reset_turn_local_state(advance_passives=True)
                st["turn"] += 1
            st["phase"] = "BottleDecision"
        if pending:
            if pending.turn:
                st["turn"] = pending.turn
            if pending.round_num:
                st["round"] = pending.round_num
                self._round_known = True
            self._update_scoreboard(pending)
            # A slide followed by immediate acceptance may have replaced a
            # previously confirmed rack. Never reuse that rack or its bonus.
            visible = pending.raw_bottle_abvs or pending.bottle_abvs
            changed = (self._last_offered_abvs is not None and any(
                v is not None and v != old for v, old in zip(visible, self._last_offered_abvs)
            ))
            paid = (pending.coins is not None and self._last_bottle_coins is not None
                    and pending.coins < self._last_bottle_coins)
            price_rose = (pending.reroll_cost is not None and self._last_bottle_reroll_cost is not None
                          and pending.reroll_cost > self._last_bottle_reroll_cost)
            if self._rack_was_hidden or changed or paid or price_rose or self._last_offered_bottles is None:
                self._last_offered_bottles = None
                self._bottle_vote_key = None
                self._challenge_bonus = None
            self._pending_rack = None
        if st["phase"] in ("BottleDecision", "FemmeTrickDecision"):
            if self._proposal_pending:
                st["proposed_femme_tricks"] = []
                self._proposal_pending = False
            if self._challenge_bonus is not None and self._last_bottle_coins is not None:
                st["coins"] = min(9999, self._last_bottle_coins + self._challenge_bonus)
            rules = reading.active_femme_tricks
            if pending and set(rules) < set(pending.active_femme_tricks):
                rules = pending.active_femme_tricks
            score = pending.scoreboard.femme_intox if pending else None
            if reading.screen_type in ("TableView", "TrickTarget") and reading.scoreboard.femme_intox is not None:
                score = reading.scoreboard.femme_intox
            self._activate_rules(rules, score)
            st["phase"] = "TrickPhase"
            st["rerolls_this_phase"] = 0
            st.pop("displayed_bottle_cost", None)
            st.pop("change_price_unknown", None)
            self._seen_turn_glasses_phase = True
            # The next discard/proposal can hide the scoreboard completely.
            # Only a stable result or a readable new board makes it current.
            self._awaiting_scores = True
            self._last_result_sb = None
        return boundary

    def _apply_femme_trick_invariants(self) -> None:
        """Ensure FemmeTrick-coupled fields (`restricted_trick`, `astaquila_abv`) stay valid."""
        active = self._state["active_femme_tricks"]
        if "Restriction" not in active:
            self._state["restricted_trick"] = None

        if "Astaquila" not in active:
            self._state["astaquila_abv"] = 0

    def _read_offered_bottles(self, reading: FrameReading) -> list[str]:
        """Resolve a complete rack by species, falling back to its visible ABVs."""
        asta = "Astaquila" in self._state["active_femme_tricks"]
        raw = []
        for i, abv in enumerate(reading.bottle_abvs):
            assert abv is not None
            kind = reading.bottle_kinds[i] if len(reading.bottle_kinds) == 3 else None
            if kind is None or (kind == "Astaquila" and not asta):
                abv = self._state["astaquila_abv"] if asta and abv == 99 else abv // self._rule_mult()
                kind = abv_to_bottle_kind(
                    abv, astaquila_active=asta, astaquila_abv=self._state["astaquila_abv"]
                )
            raw.append(kind)
        return self._vote_bottle_rack(reading.bottle_abvs, raw, reading.bottle_scores, reading.bottle_margins)

    def update(self, reading: FrameReading) -> TrackerOutput:
        """Process one `FrameReading` and return the validated `TrackerOutput`."""
        prev_state = copy.deepcopy(self._last_valid_state)
        prev_phase = prev_state["phase"]
        note = ""

        if reading.screen_type != "DrinkResult":
            self._result_candidate = None
        if reading.screen_type != "DiscardExcess":
            self._discard_streak = 0
        if reading.screen_type != "FemmeTrickDecision":
            self._ft_streak = 0
        if reading.screen_type == "Title" or (reading.screen_type == "Menu" and reading.nonbattle_menu):
            # Continue starts a new battle even when leaving on turn one.
            # Never publish the default rack while walking back to the bar.
            self._reset_match_state()
            if reading.hand_limit is not None and 3 <= reading.hand_limit <= 8:
                self.hand_limit = reading.hand_limit
            if reading.lives is not None and 0 <= reading.lives <= 9:
                self._state["lives"] = reading.lives
            if reading.coins is not None and 0 <= reading.coins <= 9999:
                self._state["coins"] = reading.coins
            self._last_valid_state = copy.deepcopy(self._state)
            self._last_screen = self._candidate_screen = None
            self._candidate_streak = 0
            return TrackerOutput(self.last_valid_state, True, None, prev_phase != self._state["phase"],
                                 self._state != prev_state, "Outside battle", withdraw=True)
        if reading.screen_type == "DrinkResult":
            # The digits roll independently. A single capture can show e.g.
            # 39 while YOU is still counting up to 41. Require a stable pair.
            sb = reading.scoreboard
            self._result_seen = self._seen_turn_glasses_phase
            limits = {prev_state["player_limit"]}
            if "FemmeBlessing" in prev_state["active_femme_tricks"]:
                limits.add(prev_state["player_limit"] - 10)
            if (not self._result_seen or sb.player_limit not in limits or not sb.player_limit or sb.player_limit < 1
                    or sb.femme_limit != prev_state["femme_limit"] or sb.player_intox is None
                    or sb.femme_intox is None):
                self._result_candidate = None
                return TrackerOutput(prev_state, True, None, False, False, withdraw=True)
            if not self._awaiting_scores and (sb.player_intox, sb.femme_intox, sb.player_limit) == (
                    prev_state["player_intox"], prev_state["femme_intox"], prev_state["player_limit"]):
                self._result_candidate = None
                return TrackerOutput(prev_state, True, None, False, False, withdraw=True)
            if self._result_candidate is None or self._result_candidate[0] != sb:
                self._awaiting_scores = True
                self._result_candidate = (sb, reading.ts_sec)
                self._last_result_sb = sb
            if reading.ts_sec - self._result_candidate[1] < 0.3:
                return TrackerOutput(prev_state, True, None, False, False, "Waiting for final scores", withdraw=True)

        # Track Heaven & Hell coin-flip animation even before phase debouncing.
        if reading.screen_type == "HeavenHellAnim":
            self._pending_heaven_hell_anim = True
            self._trick_animation = True
            return TrackerOutput(
                state=prev_state,
                valid=True,
                validation_error=None,
                phase_changed=False,
                state_changed=False,
                event_note="Heaven&Hell coin-flip detected",
            )

        if reading.screen_type == "Animation":
            if self._state["phase"] == "SmashGlass":
                # Hammer swing confirms the glass smash; target selection can no longer be cancelled.
                self._smash_cancel_snap = None
                self._pending_breakthrough = True
            if (prev_phase == "PickOneGlass" and reading.animation_card == "PukeyKiss"
                    and not self._state["pukey_kiss_active_lv"] and self._state["active_hand"][TRICK_INDEX["PukeyKiss"]]):
                # The close-up only appears after the drink, sometimes
                # without a captured tooltip. Recover the level from YOU.
                gap = self._state["player_limit"] - self._state["player_intox"]
                level = self._kiss_candidate or max(1, min(4, 5 - gap))
                if self._can_kiss(level):
                    self._state["pukey_kiss_active_lv"] = level
                    self._consume_one("PukeyKiss")
                    self._kiss_candidate = None
            if not self._trick_animation and prev_phase == "TrickPhase":
                self._animation_focus = self._last_hovered_trick
            self._trick_animation = prev_phase == "TrickPhase"
            # If user just clicked a phase-advancing trick from hover, note pending transition.
            if self._trick_animation and (reading.animation_card or self._last_hovered_trick):
                tname, tlv = self._animation_focus or (None, 1)
                if reading.animation_card and self._state["active_hand"][TRICK_INDEX[reading.animation_card]]:
                    if tname != reading.animation_card:
                        tlv = 1
                    tname = reading.animation_card
                    self._animation_focus = (tname, tlv)
                    self._state["two_hand_played_lv"] = 0
                    self._state["bell_played_lv"] = self._state["pukey_kiss_active_lv"] = 0
                if tname == "TwoHand":
                    self._state["two_hand_played_lv"] = max(self._state["two_hand_played_lv"], 1, min(4, tlv))
                elif tname == "BellOfConfusion":
                    self._state["bell_played_lv"] = max(1, min(4, tlv))
                elif tname == "Breakthrough" and reading.animation_card == tname:
                    self._pending_breakthrough = True
                elif tname == "PukeyKiss" and self._can_kiss(tlv):
                    self._kiss_candidate = tlv
                    if reading.animation_card == tname:
                        self._state["pukey_kiss_active_lv"] = tlv
                elif tname == "HeavenHell":
                    self._pending_heaven_hell_anim = True
                self._last_hovered_trick = None
            return TrackerOutput(
                state=prev_state,
                valid=True,
                validation_error=None,
                phase_changed=False,
                state_changed=False,
                event_note="Animation frame skipped",
            )

        if reading.screen_type in ("Transition", "Other"):
            # A short animation may fall entirely between two captures (or show as an unbadged
            # `Other` frame without full black fade). Keep the focus; consumption still requires
            # a matching hand delta.
            if (prev_phase == "TrickPhase"
                    and self._last_hovered_trick and self._last_hovered_trick[0] in ("Doping", "CoolOff", "ResettingShot")):
                self._animation_focus = self._last_hovered_trick
                self._trick_animation = True
            return TrackerOutput(
                state=prev_state,
                valid=True,
                validation_error=None,
                phase_changed=False,
                state_changed=False,
            )

        if reading.screen_type == "FemmeTrickDecision" and not reading.proposed_femme_tricks:
            self._proposal_pending = True
            return TrackerOutput(prev_state, True, None, False, False, "Waiting for full proposal", withdraw=True)
        if reading.screen_type == "BottleDecision" and (
            not reading.bottles_checksum_ok or len(reading.bottle_abvs) != 3 or None in reading.bottle_abvs
            or (self._seen_turn_glasses_phase and not reading.turn)
        ):
            # While the rack slides out, the button already shows the NEXT
            # price and coins count down. Commit these together with the rack.
            if (reading.rack_hidden is True or (reading.rack_hidden is None and not reading.raw_bottle_abvs
                                                and reading.bottle_abvs == [None, None, None])):
                self._rack_was_hidden = True
            self._pending_rack = copy.deepcopy(reading)
            return TrackerOutput(prev_state, True, None, False, False, "Waiting for bottle rack", withdraw=True)

        # Temporal debounce on screen transitions.
        if reading.screen_type == self._candidate_screen:
            self._candidate_streak += 1
        else:
            self._candidate_screen = reading.screen_type
            self._candidate_streak = 1

        if self._candidate_streak < self.debounce_frames and reading.screen_type != self._last_screen:
            return TrackerOutput(
                state=prev_state,
                valid=True,
                validation_error=None,
                phase_changed=False,
                state_changed=False,
            )

        self._last_screen = reading.screen_type
        rollback_snap = self._snapshot_internal()

        if reading.hand_limit is not None and 3 <= reading.hand_limit <= 8:
            self.hand_limit = reading.hand_limit
        continuing_trick = prev_phase == "TrickPhase"
        if reading.screen_type in ("TrickPhase", "TableView", "TrickTarget", "PickGlass"):
            if self._enter_play(reading):
                # The last visible fan may be from a different turn, even
                # when both committed frames say TrickPhase.
                continuing_trick = False

        if reading.screen_type == "Menu":
            if reading.lives is not None and 0 <= reading.lives <= 9:
                self._state["lives"] = reading.lives
            if reading.coins is not None and 0 <= reading.coins <= 9999:
                self._state["coins"] = reading.coins
            note = "Menu synced"
        elif reading.screen_type == "DrinkResult":
            self._update_scoreboard(reading)
            self._result_candidate = None
            self._last_result_sb = None
            self._awaiting_scores = False
            note = "Drink scores synced"
        elif reading.screen_type == "FemmeTrickDecision":
            self._proposal_pending = False
            if prev_phase == "SmashGlass" or self._pending_breakthrough:
                # Breakthrough skips the player's drink, so DrinkResult has no player bottle to confirm.
                self._awaiting_scores = False
                self._last_result_sb = None
                self._smash_cancel_snap = None
            if self._seen_turn_glasses_phase:
                self._advance_drink_counter()
                if not {"Triple", "Double"}.intersection(self._state["active_femme_tricks"]):
                    self._state["femme_drink_counter"] = 0
            if self._seen_turn_glasses_phase and reading.turn is None:
                self._state["turn"] += 1
            if self._seen_turn_glasses_phase or prev_phase != "FemmeTrickDecision":
                self._reset_turn_local_state(advance_passives=self._seen_turn_glasses_phase)
                self._last_proposed_ft = None
                self._last_ft_coins = None
            self._ft_streak += 1
            if self._awaiting_scores and self._ft_streak >= 4:
                # If the user skipped DrinkResult quickly, never stay stuck forever on a 2-trick proposal.
                if self._last_result_sb is not None:
                    self._update_scoreboard(FrameReading("DrinkResult", scoreboard=self._last_result_sb))
                    self._last_result_sb = None
                self._awaiting_scores = False
            self._state["phase"] = "FemmeTrickDecision"
            self._set_price("femme", reading.reroll_cost)
            if reading.turn is not None and reading.turn >= 1:
                self._state["turn"] = reading.turn
            if reading.round_num is not None and reading.round_num >= 1:
                self._state["round"] = reading.round_num
                self._round_known = True
            self._state["active_femme_tricks"] = []
            self._update_scoreboard(reading)
            sb = reading.scoreboard
            if None not in (sb.player_intox, sb.femme_intox, sb.player_limit, sb.femme_limit):
                self._awaiting_scores = False
                self._last_result_sb = None
            prev_ft_coins = self._last_ft_coins
            if reading.coins is not None and 0 <= reading.coins <= 9999:
                self._state["coins"] = reading.coins
                self._last_ft_coins = reading.coins
            if reading.proposed_femme_tricks:
                prop_tuple = tuple(reading.proposed_femme_tricks)
                if self._last_proposed_ft is not None:
                    coins_dropped = (
                        prev_ft_coins is not None
                        and reading.coins is not None
                        and reading.coins < prev_ft_coins
                    )
                    # Avoid false reroll increments when 2-trick OCR reads 1 trick then 2 tricks.
                    is_superset_refinement = set(self._last_proposed_ft).issubset(set(prop_tuple))
                    paid_same = (coins_dropped and prev_state.get("displayed_femme_cost") is not None
                                 and prev_ft_coins - reading.coins == prev_state["displayed_femme_cost"])
                    if paid_same or (prop_tuple != self._last_proposed_ft and (coins_dropped or not is_superset_refinement)):
                        self._state["rerolls_this_phase"] = min(
                            5, int(self._state["rerolls_this_phase"]) + 1
                        )
                self._last_proposed_ft = prop_tuple
                self._state["proposed_femme_tricks"] = list(reading.proposed_femme_tricks)
            self._apply_femme_trick_invariants()

        elif reading.screen_type == "BottleDecision":
            new_match = self._new_match(reading)
            self._pending_rack = None
            if new_match:
                self._reset_match_state()

            entering_new_turn = new_match or self._seen_turn_glasses_phase or (
                reading.turn is not None and reading.turn > int(self._state["turn"])
            )
            if entering_new_turn and not new_match and prev_phase != "FemmeTrickDecision":
                if self._seen_turn_glasses_phase:
                    self._advance_drink_counter()
                self._reset_turn_local_state(advance_passives=self._seen_turn_glasses_phase)
            self._last_result_sb = None

            if prev_phase == "FemmeTrickDecision":
                self._state["rerolls_this_phase"] = 0

            self._state["phase"] = "BottleDecision"
            if self._proposal_pending:
                self._state["proposed_femme_tricks"] = []
                self._proposal_pending = False
            self._activate_rules(reading.active_femme_tricks, reading.scoreboard.femme_intox)
            self._update_scoreboard(reading)

            if reading.turn is not None and reading.turn >= 1:
                self._state["turn"] = reading.turn
            if reading.round_num is not None and reading.round_num >= 1:
                self._state["round"] = reading.round_num
                self._round_known = True

            prev_coins = self._last_bottle_coins
            if reading.coins is not None and 0 <= reading.coins <= 9999:
                self._state["coins"] = reading.coins

            prev_rc = self._last_bottle_reroll_cost
            self._set_price("bottle", reading.reroll_cost)

            coins_dropped = prev_coins is not None and self._state["coins"] < prev_coins
            cost_rose = prev_rc is not None and reading.reroll_cost is not None and reading.reroll_cost > prev_rc
            if self._rack_was_hidden or cost_rose:
                self._bottle_vote_key = None

            offered = self._read_offered_bottles(reading)
            offered_tuple = (offered[0], offered[1], offered[2])
            abv_tuple = tuple(v for v in reading.bottle_abvs if v is not None)
            # Ignore isolated coin ticks and species vote corrections. A free
            # change can retain the same ABVs and price after the rack slides out.
            changed_rack = offered_tuple != self._last_offered_bottles and (
                self._rack_was_hidden or abv_tuple != self._last_offered_abvs or coins_dropped
            )
            if changed_rack or cost_rose or self._rack_was_hidden:
                self._challenge_bonus = None
            if reading.challenge_bonus is not None and 0 <= reading.challenge_bonus <= 9999:
                self._challenge_bonus = reading.challenge_bonus
            same_free_roll = self._rack_was_hidden and prev_rc == 0 and reading.reroll_cost in (0, None)
            if self._last_offered_bottles is not None and (cost_rose or changed_rack or same_free_roll):
                self._state["rerolls_this_phase"] = min(5, self._state["rerolls_this_phase"] + 1)
                if prev_rc or (prev_rc is None and coins_dropped):
                    self._state["bottle_paid_changes_this_turn"] += 1
                if reading.reroll_cost is None:
                    # A late price read belongs to this change, not a new one.
                    self._last_bottle_reroll_cost = None
            self._rack_was_hidden = False
            self._last_offered_bottles = offered_tuple
            self._last_offered_abvs = abv_tuple
            self._state["offered_bottles"] = offered
            note = f"Bottles={offered}"

            if reading.coins is not None and 0 <= reading.coins <= 9999:
                self._last_bottle_coins = reading.coins
            if reading.reroll_cost is not None:
                self._last_bottle_reroll_cost = reading.reroll_cost
            self._apply_femme_trick_invariants()

        elif reading.screen_type == "TrickPhase":
            trick_prev_state = prev_state
            if prev_phase == "SmashGlass" and self._smash_cancel_snap is not None:
                # User pressed Back from Breakthrough target selection (or clicked another target trick
                # like Check/Blessing while focus sat on Breakthrough); restore pre-activation state and
                # let normal TrickPhase reconciliation handle 0-card cancel vs 1-card consumption.
                self._state = copy.deepcopy(self._smash_cancel_snap)
                trick_prev_state = copy.deepcopy(self._state)
                self._smash_cancel_snap = None
                self._pending_breakthrough = False
                continuing_trick = True
            limit_hand = self.hand_limit or 8
            active_det_count = sum(1 for c in reading.detected_cards if c.name in TRICK_INDEX)
            if (continuing_trick and not self._trick_animation and reading.detected_cards
                    and active_det_count + 1 < sum(trick_prev_state["active_hand"])
                    and sum(trick_prev_state["active_hand"]) <= limit_hand
                    and reading.hovered_card is None):
                # The action button can stay readable while the fan fades out for 1 frame.
                # Accept after 2 consecutive frames so a real hand shrink never locks forever.
                self._shrink_hand_streak += 1
                if self._shrink_hand_streak < 2:
                    return TrackerOutput(prev_state, True, None, False, False, "Waiting for stable hand")
            self._shrink_hand_streak = 0
            self._seen_turn_glasses_phase = True
            self._state["rerolls_this_phase"] = 0
            self._state.pop("displayed_bottle_cost", None)
            self._state["phase"] = "TrickPhase"
            self._state.pop("first_glass_pick", None)
            self._state.pop("discard_required", None)
            self._state["proposed_femme_tricks"] = []
            # TrickPhase cannot have phase-advancing tricks active yet.
            self._state["two_hand_played_lv"] = 0
            self._state["bell_played_lv"] = 0
            self._state["pukey_kiss_active_lv"] = 0
            self._kiss_candidate = None
            self._pending_breakthrough = False
            if reading.active_femme_tricks:
                # Never shrink a confirmed 2-trick active set from BottleDecision on a partial TrickPhase read.
                if len(reading.active_femme_tricks) >= len(self._state["active_femme_tricks"]):
                    self._activate_rules(reading.active_femme_tricks, None)
            if (continuing_trick and reading.glass_slots and any(
                abv is not None and trick_prev_state["glasses"][i]["current_revealed"] is None
                for i, (_, abv) in enumerate(reading.glass_slots[:3])
            )):
                self._trick_animation = True
            self._update_hand_from_detections(reading, track_consumption=continuing_trick)
            # Trick Tax shows the balance after payment. It supersedes the
            # inferred deduction above, including on repeated frames.
            if reading.coins is not None and 0 <= reading.coins <= 9999:
                self._state["coins"] = reading.coins
            self._trick_animation = False
            self._animation_focus = None
            blessing = TRICK_INDEX["Blessing"]
            note = self._reconcile_glasses(reading, blessing_used=(
                continuing_trick and trick_prev_state["active_hand"][blessing] > self._state["active_hand"][blessing]
            ))
            self._apply_femme_trick_invariants()

        elif reading.screen_type in ("TableView", "TrickTarget"):
            # Inspection is a modal over either the trick or the pick screen.
            # Breakthrough also uses the TrickTarget screen to pick which glass to smash.
            if (reading.screen_type == "TableView" and self._last_offered_bottles is None
                    and reading.active_femme_tricks):
                self._activate_rules(reading.active_femme_tricks, reading.scoreboard.femme_intox)
            self._update_scoreboard(reading)
            if reading.screen_type == "TrickTarget":
                focus = self._last_hovered_trick or self._animation_focus
                if (
                    prev_phase == "TrickPhase"
                    and focus is not None
                    and focus[0] == "Breakthrough"
                    and self._state["active_hand"][TRICK_INDEX["Breakthrough"]] > 0
                ):
                    self._smash_cancel_snap = copy.deepcopy(self._state)
                    self._state["phase"] = "SmashGlass"
                    self._state["two_hand_played_lv"] = 0
                    self._state["bell_played_lv"] = 0
                    self._pending_breakthrough = True
                    self._consume_one("Breakthrough")
                # Initial controller focus can stay on a different card from
                # the one clicked. Target selection excludes Two-Hand etc.
                self._last_hovered_trick = None
                self._animation_focus = None
            if (self._last_offered_bottles is None and reading.bottles_checksum_ok
                    and len(reading.bottle_abvs) == 3 and None not in reading.bottle_abvs):
                offered = self._read_offered_bottles(reading)
                self._state["offered_bottles"] = offered
                self._last_offered_bottles = (offered[0], offered[1], offered[2])
            note = self._reconcile_glasses(reading)

        elif reading.screen_type == "PickGlass":
            self._seen_turn_glasses_phase = True
            self._state["rerolls_this_phase"] = 0
            self._state.pop("displayed_bottle_cost", None)
            self._state["proposed_femme_tricks"] = []
            pick_txt = reading.pick_btn_text or ""
            is_smash_btn = any(tok in pick_txt for tok in ("割", "壊", "砕"))
            is_two_btn = any(tok in pick_txt for tok in ("2", "２", "二"))

            if is_smash_btn or self._pending_breakthrough:
                self._state["phase"] = "SmashGlass"
                self._state["two_hand_played_lv"] = 0
                self._state["bell_played_lv"] = 0
            elif is_two_btn or reading.first_glass_pick is not None or int(self._state["two_hand_played_lv"]) > 0:
                self._state["phase"] = "PickTwoGlasses"
                if reading.first_glass_pick is not None:
                    self._state["first_glass_pick"] = reading.first_glass_pick
                elif len(reading.glass_slots) == 3 and all(raw for raw, _ in reading.glass_slots):
                    self._state.pop("first_glass_pick", None)
                if int(self._state["two_hand_played_lv"]) == 0:
                    self._state["two_hand_played_lv"] = 1
                self._state["bell_played_lv"] = 0
            else:
                self._state["phase"] = "PickOneGlass"
                self._state["two_hand_played_lv"] = 0
                # End and Kiss produce indistinguishable pick screens. Even
                # a playable hover can be cancelled between two captures.
                if (continuing_trick and self._last_hovered_trick
                        and self._last_hovered_trick[0] == "PukeyKiss"
                        and self._can_kiss(self._last_hovered_trick[1])):
                    self._kiss_candidate = self._last_hovered_trick[1]
            if self._state["phase"] != "PickOneGlass" or self._state["bell_played_lv"]:
                self._kiss_candidate = None
            if self._state["phase"] == "PickTwoGlasses" and (continuing_trick or prev_phase == "PickOneGlass"):
                self._consume_one("TwoHand")
            elif self._trick_animation and continuing_trick:
                used = ("TwoHand" if self._state["two_hand_played_lv"] else
                        "Breakthrough" if self._pending_breakthrough else
                        "BellOfConfusion" if self._state["bell_played_lv"] else
                        "PukeyKiss" if self._state["pukey_kiss_active_lv"] else None)
                if used:
                    self._consume_one(used)
            self._trick_animation = False
            self._update_scoreboard(reading)
            note = self._reconcile_glasses(reading)
            self._apply_femme_trick_invariants()

        elif reading.screen_type == "DiscardExcess":
            self._result_seen = False
            self._kiss_candidate = None
            self._discard_streak += 1
            if prev_phase == "SmashGlass" or self._pending_breakthrough:
                # Breakthrough skips the player's drink, so DrinkResult has no player bottle to confirm.
                self._awaiting_scores = False
                self._smash_cancel_snap = None
            elif self._awaiting_scores and self._discard_streak >= 3:
                # DiscardExcess hides the upper scoreboard; once solidly on this screen, adopt any
                # captured DrinkResult candidate and publish instead of stalling forever on Waiting.
                if self._last_result_sb is not None:
                    self._update_scoreboard(FrameReading("DrinkResult", scoreboard=self._last_result_sb))
                    self._last_result_sb = None
                self._awaiting_scores = False
            self._state.pop("first_glass_pick", None)
            self._state.pop("discard_required", None)
            if prev_phase != "DiscardExcess" and self._seen_turn_glasses_phase:
                self._finish_drinks()
            self._seen_turn_glasses_phase = True
            self._state.pop("displayed_bottle_cost", None)
            self._state["rerolls_this_phase"] = 0
            self._state["phase"] = "DiscardExcess"
            self._state["proposed_femme_tricks"] = []
            self._state["two_hand_played_lv"] = 0
            discard_progressed = (
                (
                    self._last_discard_coins is not None
                    and reading.coins is not None
                    and reading.coins != self._last_discard_coins
                )
                or (
                    self._last_discard_required is not None
                    and reading.discard_required is not None
                    and reading.discard_required != self._last_discard_required
                )
            )
            if reading.coins is not None and 0 <= reading.coins <= 9999:
                self._state["coins"] = reading.coins

            # A selected card goes dark. Keep the full hand for the model
            # until the discard is confirmed by a transition to the next turn.
            counts = [0] * 10
            det_bad_buzz = 0
            det_devil_liver = 0
            for card in reading.detected_cards:
                idx = TRICK_INDEX.get(card.name)
                if idx is not None:
                    counts[idx] += 1
                elif card.name == "BadBuzz":
                    det_bad_buzz += 1
                elif card.name == "DevilLiver":
                    det_devil_liver += 1
            if reading.hovered_card in TRICK_INDEX:
                h_idx = TRICK_INDEX[reading.hovered_card]
                if counts[h_idx] == 0:
                    counts[h_idx] = 1
            elif reading.hovered_card == "BadBuzz" and sum(self._state["bad_buzz_by_turn"]) == 0:
                self._state["bad_buzz_by_turn"][2] = 1
            elif reading.hovered_card == "DevilLiver":
                total_livers = sum(sum(r) for r in self._state["livers_by_turn_lv"])
                if total_livers == 0:
                    lv_idx = max(0, min(3, (reading.hovered_card_lv or 1) - 1))
                    self._state["livers_by_turn_lv"][1][lv_idx] = 1
            if det_bad_buzz > sum(self._state["bad_buzz_by_turn"]):
                missing_bb = det_bad_buzz - sum(self._state["bad_buzz_by_turn"])
                self._state["bad_buzz_by_turn"][2] = min(8, self._state["bad_buzz_by_turn"][2] + missing_bb)
            total_livers = sum(sum(r) for r in self._state["livers_by_turn_lv"])
            if det_devil_liver > total_livers:
                missing_dl = det_devil_liver - total_livers
                lv_idx = max(0, min(3, (reading.hovered_card_lv or 1) - 1)) if reading.hovered_card == "DevilLiver" else 0
                self._state["livers_by_turn_lv"][1][lv_idx] = min(8, self._state["livers_by_turn_lv"][1][lv_idx] + missing_dl)

            passives_total = sum(sum(r) for r in self._state["livers_by_turn_lv"]) + sum(
                self._state["bad_buzz_by_turn"]
            )
            quota = reading.discard_required
            if discard_progressed:
                self._discard_fan = []
                self._discard_selection = []
                self._discard_marks = ()
            # Only infer `_inferred_hand_limit` from unobstructed DiscardExcess fans (no tooltip);
            # never use `_inferred_hand_limit` as an upper bound for discarding or hover merges.
            if not self.hand_limit and quota and reading.discard_selected == 0 and reading.hovered_card is None:
                observed = sum(counts) + passives_total - quota
                if 3 <= observed <= 8:
                    self._inferred_hand_limit = max(self._inferred_hand_limit, observed)
            # Only enforce upper-bound caps when menu-confirmed `hand_limit` is known.
            max_active = (self.hand_limit + quota - passives_total) if (self.hand_limit and quota) else None
            if not reading.discard_selected and max_active is not None and sum(counts) > max_active:
                self._restore_internal(rollback_snap)
                return TrackerOutput(prev_state, True, None, False, False, "Waiting for discard fan", withdraw=True)
            # The fan shifts and dims when moving to the confirm button.
            # Keep the complete pre-selection hand even if a false match
            # happens to fill the missing slot.
            locked = (reading.discard_selected and not discard_progressed and prev_phase == "DiscardExcess"
                      and sum(self._state["active_hand"]) > 0)
            if reading.detected_cards and not locked:
                self._empty_hand_streak = 0
                # Replace cleanly on phase entry, unobstructed view, or after an actual discard;
                # keep hover-monotonic max while staying inside DiscardExcess with tooltip up.
                if (
                    prev_phase != "DiscardExcess"
                    or sum(counts) == max_active
                    or (reading.hovered_card is None and not reading.discard_selected)
                    or discard_progressed
                ):
                    self._state["active_hand"] = counts
                else:
                    existing = list(self._state["active_hand"])
                    merged = [max(existing[i], counts[i]) for i in range(10)]
                    if max_active is None or sum(merged) <= max_active:
                        self._state["active_hand"] = merged

            self._track_discards(reading, counts)

            total_hand = sum(self._state["active_hand"]) + passives_total
            if total_hand == 0:
                # Restore full snapshot (including _seen_turn_glasses_phase!) until >= 1 card is seen.
                self._restore_internal(rollback_snap)
                return TrackerOutput(
                    state=prev_state,
                    valid=True,
                    validation_error=None,
                    phase_changed=False,
                    state_changed=False,
                    event_note="DiscardExcess waiting for hand cards",
                    withdraw=True,
                )

            if reading.coins is not None and 0 <= reading.coins <= 9999:
                self._last_discard_coins = reading.coins
            if reading.discard_required is not None:
                self._last_discard_required = reading.discard_required
            req = reading.discard_required or self._last_discard_required or 1
            self._state["discard_required"] = req
            note = f"DiscardExcess ({total_hand} cards, discard {req})"
            self._apply_femme_trick_invariants()

        elif reading.screen_type == "HandView":
            if prev_phase != "BottleDecision" and not reading.detected_cards and reading.hovered_card is None:
                return TrackerOutput(prev_state, True, None, False, False, "Waiting for card target")
            self._update_scoreboard(reading)
            self._update_hand_from_detections(reading, track_consumption=False)
            note = "HandView synced"

        # Validate candidate state through Rust `shottrick.encode_public_state` before committing!
        try:
            encode_public_state(self._state, preset=self.preset)
            self._last_valid_state = copy.deepcopy(self._state)
            ready = (reading.screen_type not in ("DrinkResult", "Menu") and not self._result_seen
                     and not (self._awaiting_scores and self._state["phase"] in ("FemmeTrickDecision", "DiscardExcess"))
                     and self._pending_rack is None and not self._proposal_pending
                     and not (self._kiss_candidate and self._state["phase"] == "PickOneGlass")
                     and (self._last_offered_bottles is not None
                          or self._state["phase"] in ("FemmeTrickDecision", "DiscardExcess")))
            return TrackerOutput(
                state=self.last_valid_state,
                valid=True,
                validation_error=None,
                phase_changed=self._last_valid_state["phase"] != prev_phase,
                state_changed=self._last_valid_state != prev_state,
                event_note=note,
                ready_to_publish=ready,
                withdraw=not ready,
            )
        except ValueError as exc:
            # Keep last valid state AND internal side-flags intact on invalid tentative mutation.
            self._restore_internal(rollback_snap)
            return TrackerOutput(
                state=self.last_valid_state,
                valid=False,
                validation_error=str(exc),
                phase_changed=False,
                state_changed=False,
                event_note=f"Validation rejected: {exc}",
            )
