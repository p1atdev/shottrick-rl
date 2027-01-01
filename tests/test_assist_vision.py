"""Unit & state-machine tests for `assist_vision` perception helpers and `GameStateTracker`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from assist_vision.cards import (  # noqa: E402
    DetectedCard,
    parse_femme_trick_name,
    parse_trick_tooltip,
)
from assist_vision.ocr import HybridOcr, _load_digit_templates, read_abv_slots  # noqa: E402
from assist_vision.perception import FrameReading, ScoreboardReading  # noqa: E402
from assist_vision.rois import detect_canvas_crop, normalize_frame_to_1080p  # noqa: E402
from assist_vision.tracker import (  # noqa: E402
    GameStateTracker,
    TRICK_INDEX,
    abv_to_bottle_kind,
    write_atomic_json,
)
from shottrick import encode_public_state  # noqa: E402


def test_detect_canvas_crop_handles_16_9_titlebar_and_letterboxed_recording() -> None:
    # 1. Exact 16:9 canvas -> no crop
    img_16_9 = np.full((720, 1280, 3), 80, dtype=np.uint8)
    assert detect_canvas_crop(img_16_9) == (0, 0, 1280, 720)

    # 2. Direct Wine window capture with 64px macOS titlebar (1920x1144) -> strips top 64px
    img_win = np.full((1144, 1920, 3), 80, dtype=np.uint8)
    assert detect_canvas_crop(img_win) == (0, 64, 1920, 1080)

    # 3. Screen recording (2144x1368) with black margins around 1920x1144 Wine window at (112, 76)
    rec = np.zeros((1368, 2144, 3), dtype=np.uint8)
    rec[76:1220, 112:2032] = 90
    assert detect_canvas_crop(rec) == (112, 140, 1920, 1080)
    norm = normalize_frame_to_1080p(rec)
    assert norm.shape == (1080, 1920, 3)


def test_japanese_name_parsers_cover_all_tricks_and_femme_tricks() -> None:
    assert parse_trick_tooltip("チェック Lv.1") == ("Check", 1)
    assert parse_trick_tooltip("トゥーハンド Lv.2") == ("TwoHand", 2)
    assert parse_trick_tooltip("錯乱の鐘 Lv.MAX") == ("BellOfConfusion", 4)
    assert parse_trick_tooltip("リセットショット Lv.3") == ("ResettingShot", 3)
    assert parse_trick_tooltip("悪酔い Lv.1") == ("BadBuzz", 1)
    assert parse_trick_tooltip("悪魔の肝臓 Lv.4") == ("DevilLiver", 4)

    assert parse_femme_trick_name("悪魔のお触れ") == "Decree"
    assert parse_femme_trick_name("ハングオーバー") == "Hangover"
    assert parse_femme_trick_name("制限") == "Restriction"
    assert parse_femme_trick_name("アスタキーラ") == "Astaquila"
    assert parse_femme_trick_name("終杯宣告") == "LastCall"
    assert parse_femme_trick_name("終杯宜告") == "LastCall"
    assert parse_femme_trick_name("トリブル") == "Triple"


@pytest.mark.parametrize("number", [9, 11, 15, 18, 99])
def test_glowing_glass_digits(number: int) -> None:
    image = np.zeros((180, 190, 3), dtype=np.uint8)
    red = (20, 20, 230)
    if number >= 10:
        # A wide halo and a grey edge leave only the leading 1 in strict mode.
        cv2.rectangle(image, (12, 20), (178, 152), red, 3)
        image[30:130, 97:161] = 92
    for i, digit in enumerate(str(number)):
        x = 34 + 68 * i
        glyph = image[36:124, x:x+54]
        if digit in "89":
            glyph[:] = red
            for y in ([20, 65] if digit == "8" else [20]):
                cv2.circle(glyph, (27, y), 13, (0, 0, 0), -1)
                cv2.circle(glyph, (27, y), 4, red, -1)
        else:
            glyph[cv2.resize(_load_digit_templates()[digit], (54, 88)) > 127] = red
    assert read_abv_slots(HybridOcr(), image, ((0, 190),)) == [(str(number), number)]


def _fan(*names: str) -> list[DetectedCard]:
    return [DetectedCard(name, 0.95, 270 + i * 150, 780, True) for i, name in enumerate(names)]


def _live_rack(turn: int, **kw) -> FrameReading:
    return FrameReading("BottleDecision", turn=turn, round_num=3, bottle_abvs=[5, 5, 1],
                        bottles_checksum_ok=True, **kw)


@pytest.mark.parametrize("inspect_hand", [False, True])
def test_restriction_only_uses_confirmed_playable_cards(inspect_hand: bool) -> None:
    t = GameStateTracker()
    proposal = t.update(FrameReading("FemmeTrickDecision", proposed_femme_tricks=["Restriction"], turn=4))
    assert proposal.valid and proposal.state["restricted_trick"] is None
    rack = t.update(_live_rack(4, active_femme_tricks=["Restriction"], scoreboard=ScoreboardReading(3, 252, 15, 55)))
    assert rack.valid and rack.state["restricted_trick"] is None
    dim = DetectedCard("Check", 0.91, 650, 770, False)
    if inspect_hand:
        hand = t.update(FrameReading("HandView", detected_cards=[*_fan("TwoHand"), dim]))
        assert hand.state["restricted_trick"] == "TwoHand"
    disabled = FrameReading("TrickPhase", hovered_card="Check", hovered_card_enabled=False, detected_cards=[dim])
    s = t.update(disabled).state
    assert s["restricted_trick"] == ("TwoHand" if inspect_hand else None)
    _, mask, _ = encode_public_state(s, preset="stage3_full_battle")
    assert mask.sum() == (2 if inspect_hand else 1)
    focused = t.update(FrameReading("TrickPhase", hovered_card="TwoHand", hovered_card_enabled=True, detected_cards=[dim]))
    assert focused.state["restricted_trick"] == "TwoHand"
    assert t.update(disabled).state["restricted_trick"] == "TwoHand"
    t.update(FrameReading("PickGlass"))
    assert t.update(_live_rack(5)).state["restricted_trick"] is None


def test_drink_result_waits_for_player_bottle(monkeypatch) -> None:
    from assist_vision.ocr import OcrLine
    from assist_vision.perception import FramePerception

    p = FramePerception(use_apple_vision=False, enable_card_matcher=False, enable_bottle_classifier=False)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[380:400, 935:1190] = 255
    lines = [OcrLine(text, 1, x - 20, y - 10, x + 20, y + 10)
             for x, col in [(140, ["FEMME", "2", "252"]), (360, ["YOU", "10", "55"])]
             for y, text in zip([60, 170, 325], col)]
    monkeypatch.setattr(p.ocr, "read_digits", lambda board: lines)
    assert p._read_result(frame) is None
    frame[600:650, 1690:1710] = 255
    assert p._read_result(frame) == ScoreboardReading(2, 252, 10, 55)


def test_hover_cancel_and_two_hand_second_pick_mask() -> None:
    tracker = GameStateTracker()
    tracker.update(_live_rack(7))
    cards = _fan("TwoHand", "Check")
    focus = FrameReading("TrickPhase", detected_cards=cards, hovered_card="TwoHand", hovered_card_lv=2)
    initial = tracker.update(focus).state
    assert tracker.update(FrameReading("TrickTarget")).state == initial
    assert tracker.update(focus).state == initial
    tracker.update(FrameReading("Animation", animation_card="TwoHand"))
    picked = tracker.update(FrameReading("PickGlass", first_glass_pick=1)).state
    assert picked["two_hand_played_lv"] == 2 and picked["first_glass_pick"] == 1
    assert picked["tricks_used_this_turn"] == 1 and sum(picked["active_hand"]) == 1
    _, mask, _ = encode_public_state(picked, preset="stage3_full_battle")
    assert mask.sum() == 2
    assert tracker.update(FrameReading("PickGlass", first_glass_pick=1)).state == picked
    assert "first_glass_pick" not in tracker.update(_live_rack(8)).state


def test_live_bonus_tax_and_cool_off_after_focus_moves() -> None:
    tracker = GameStateTracker()
    tracker.update(_live_rack(10, coins=922, challenge_bonus=31, active_femme_tricks=["TrickTax"],
                              scoreboard=ScoreboardReading(player_intox=20, player_limit=57)))
    focus = FrameReading("TrickPhase", detected_cards=_fan("CoolOff", "Check"),
                         hovered_card="CoolOff", hovered_card_lv=2)
    for _ in range(2):
        assert tracker.update(focus).state["coins"] == 953
    tracker.update(FrameReading("Animation"))
    after = FrameReading("TrickPhase", detected_cards=_fan("Check"), hovered_card="Check", hovered_card_lv=1, coins=853)
    for _ in range(2):
        s = tracker.update(after).state
        assert (s["coins"], s["player_intox"], s["player_limit"], s["tricks_used_this_turn"]) == (853, 12, 55, 1)


@pytest.mark.parametrize("drinks", [0, 1, 2])
def test_live_doping_and_hammer_or_two_hand(drinks: int) -> None:
    tracker = GameStateTracker()
    tracker.update(_live_rack(1))
    other = ("Breakthrough", "Check", "TwoHand")[drinks]
    tracker.update(FrameReading("TrickPhase", detected_cards=_fan("Doping", other),
                                hovered_card="Doping", hovered_card_lv=3))
    tracker.update(FrameReading("Transition"))
    s = tracker.update(FrameReading("TrickPhase", detected_cards=_fan(other), hovered_card=other)).state
    assert s["doping_pending_by_lv"] == [0, 0, 1, 0]
    if drinks == 0:
        tracker.update(FrameReading("TrickTarget"))
        tracker.update(FrameReading("Animation", animation_card="Breakthrough"))
    else:
        if drinks == 2:
            tracker.update(FrameReading("Animation", animation_card="TwoHand"))
        tracker.update(FrameReading("PickGlass"))
    s = tracker.update(_live_rack(2)).state
    assert s["livers_by_turn_lv"] == [[0] * 4, [0, 0, drinks, 0]]
    assert s["doping_pending_by_lv"] == [0] * 4
    assert sum(s["active_hand"]) == int(drinks == 1)


def test_ft_price_repeat_roll_triple_and_forced_next_turn() -> None:
    tracker = GameStateTracker()
    assert ScoreboardReading(cyan_gauge_rows=53).femme_drink_counter_est == 2
    for coins, count in [(977, 0), (627, 1), (627, 1), (277, 2)]:
        out = tracker.update(FrameReading("FemmeTrickDecision", turn=13, coins=coins, reroll_cost=350,
                                          proposed_femme_tricks=["FemmeBlessing", "Astaquila"]))
        assert out.valid and out.state["rerolls_this_phase"] == count
        assert out.state["displayed_femme_cost"] == 350
        _, mask, _ = encode_public_state(out.state, preset="stage3_full_battle")
        assert mask.sum() == (2 if coins >= 350 else 1)
    triple = ["Hangover", "Triple"]
    tracker.update(FrameReading("FemmeTrickDecision", proposed_femme_tricks=triple, reroll_cost=210))
    s = tracker.update(FrameReading("BottleDecision", turn=13, bottle_abvs=[15, 3, 3],
                                    active_femme_tricks=triple, bottles_checksum_ok=True)).state
    assert s["offered_bottles"] == ["Hellquila", "Belphemide", "Belphemide"]
    assert "displayed_femme_cost" not in s
    reveal = FrameReading("TrickPhase", glass_slots=[("?", None), ("15", 15), ("?", None)])
    assert tracker.update(reveal).state["glasses"][1]["current_revealed"] == "Hellquila"
    tracker.update(FrameReading("PickGlass"))
    proposed = FrameReading("FemmeTrickDecision", proposed_femme_tricks=["TrickTax"], reroll_cost=200)
    for _ in range(2):
        s = tracker.update(proposed).state
        assert s["turn"] == 14 and s["femme_drink_counter"] == 1
        assert s["bad_buzz_by_turn"] == [0, 1, 0]


@pytest.mark.parametrize("passive", [False, True])
def test_discard_confirmation_keeps_fan_and_expires_passive_once(passive: bool) -> None:
    tracker = GameStateTracker()
    tracker.update(_live_rack(3))
    tracker.update(FrameReading("PickGlass"))
    names = ["Check"] * (3 if passive else 4) + ["Blessing", "HeavenHell", "TwoHand", "Breakthrough"]
    fan = FrameReading("DiscardExcess", detected_cards=_fan(*names), discard_required=1, discard_selected=0,
                       hovered_card="DevilLiver" if passive else "Check", hovered_card_lv=3)
    full = tracker.update(fan).state
    fan.discard_selected = 1
    fan.discard_marks = [1298 if passive else 333]
    if not passive:
        fan.detected_cards = _fan(*names[1:])
    assert tracker.update(fan).state == full
    fan.hovered_card = None
    assert tracker.update(fan).state == full
    s = tracker.update(_live_rack(4)).state
    assert sum(s["active_hand"]) == 7 and s["active_hand"][TRICK_INDEX["Check"]] == 3
    assert s["livers_by_turn_lv"] == [[0] * 4, [0] * 4]


def test_hell_spirytus_then_blessing_does_not_reveal_original() -> None:
    tracker = GameStateTracker()
    tracker.update(_live_rack(9))
    tracker.update(FrameReading("TrickPhase", detected_cards=_fan("HeavenHell", "Blessing", "Check")))
    for used, (anim, abv, hand) in enumerate([("HeavenHellAnim", 9, _fan("Blessing", "Check")),
                                             ("Animation", 18, _fan("Check"))], 1):
        tracker.update(FrameReading(anim))
        s = tracker.update(FrameReading("TrickPhase", detected_cards=hand, hovered_card="Check",
                                        glass_slots=[("?", None), (str(abv), abv), ("?", None)])).state
        g = s["glasses"][1]
        assert g["current_revealed"] == "HellSpirytus" and g["original_revealed"] is None
        assert g["publicly_revealed"] and not g["rule_mult_applies"]
        assert g["blessing_mult"] == used == s["tricks_used_this_turn"]


def test_bell_animation_and_repeated_free_rack() -> None:
    t = GameStateTracker()
    t.update(_live_rack(15))
    t.update(FrameReading("TrickPhase", detected_cards=_fan("BellOfConfusion", "TwoHand"),
                          hovered_card="BellOfConfusion", hovered_card_lv=3))
    for _ in range(2):
        t.update(FrameReading("Animation", animation_card="BellOfConfusion"))
    s = t.update(FrameReading("PickGlass")).state
    assert (s["phase"], s["bell_played_lv"], s["tricks_used_this_turn"]) == ("PickOneGlass", 3, 1)
    assert s["active_hand"][TRICK_INDEX["TwoHand"]] == sum(s["active_hand"]) == 1
    s = t.update(FrameReading("FemmeTrickDecision", proposed_femme_tricks=["TrickTax", "Armageddon"])).state
    assert s["turn"] == 16 and s["femme_drink_counter"] == 0
    rack = FrameReading("BottleDecision", turn=16, bottle_abvs=[9, 9, -3], bottles_checksum_ok=True,
                        coins=541, reroll_cost=0)
    assert t.update(rack).state["rerolls_this_phase"] == 0
    for _ in range(2):
        assert not t.update(FrameReading("BottleDecision", bottle_abvs=[None] * 3)).ready_to_publish
    for _ in range(2):
        s = t.update(rack).state
        assert s["rerolls_this_phase"] == 1 and s["bottle_paid_changes_this_turn"] == 0
    t.update(FrameReading("TrickPhase", detected_cards=_fan("Check", "TwoHand")))
    s = t.update(FrameReading("TrickPhase", detected_cards=_fan("TwoHand"), hovered_card="TwoHand",
                              glass_slots=[("9", 9), ("-3", -3), ("?", None)])).state
    assert s["tricks_used_this_turn"] == 1 and s["active_hand"][TRICK_INDEX["Check"]] == 0
    assert [g["current_revealed"] for g in s["glasses"]] == ["HellSpirytus", "Water", None]


def test_resetting_shot_replaces_hand_without_playing_other_cards() -> None:
    t = GameStateTracker()
    t.update(_live_rack(18, scoreboard=ScoreboardReading(player_intox=41, player_limit=55)))
    before = t.update(FrameReading("TrickPhase", detected_cards=_fan("ResettingShot", "Doping", "CoolOff"),
                                   hovered_card="ResettingShot", hovered_card_lv=4)).state
    assert t.update(FrameReading("TrickPhase", detected_cards=_fan("Doping"))).state == before
    for used in (1, 2):
        t.update(FrameReading("Animation", animation_card="ResettingShot"))
        new = FrameReading("TrickPhase", detected_cards=_fan("ResettingShot", "Check", "Check"),
                           hovered_card="Check")
        for _ in range(2):
            s = t.update(new).state
            assert (s["tricks_used_this_turn"], s["player_intox"], s["player_limit"]) == (used, 41, 55)
            assert sum(s["doping_pending_by_lv"]) == 0 and s["active_hand"][TRICK_INDEX["Check"]] == 2


def test_multiple_discards_and_cancel_preserve_hand_until_confirmation() -> None:
    t = GameStateTracker()
    t.update(_live_rack(18))
    t.update(FrameReading("TrickPhase", detected_cards=_fan("Doping", "TwoHand"), hovered_card="Doping", hovered_card_lv=4))
    t.update(FrameReading("Animation"))
    t.update(FrameReading("TrickPhase", detected_cards=_fan("TwoHand")))
    t.update(FrameReading("Animation", animation_card="TwoHand"))
    t.update(FrameReading("PickGlass"))
    fan = FrameReading("DiscardExcess", discard_required=3, discard_selected=0, coins=520,
                       detected_cards=_fan(*(["Check"] * 3 + ["Blessing"] * 2 + ["ResettingShot"] * 2 + ["PukeyKiss"])))
    full = t.update(fan).state
    assert full["livers_by_turn_lv"][1] == [0, 0, 0, 2]
    for n, card in [(1, "DevilLiver"), (2, "Check"), (1, "Check"), (2, "DevilLiver"), (3, "Check"), (3, None)]:
        fan.discard_selected, fan.hovered_card = n, card
        assert t.update(fan).state == full
    s = t.update(FrameReading("FemmeTrickDecision", coins=580, proposed_femme_tricks=["Armageddon", "TrickTax"])).state
    assert s["coins"] == 580 and s["livers_by_turn_lv"] == [[0] * 4, [0] * 4]
    assert sum(s["active_hand"]) == 7 and s["active_hand"][TRICK_INDEX["Check"]] == 2


def test_two_identical_discards_ignore_false_card_on_confirm() -> None:
    t = GameStateTracker()
    t.update(_live_rack(4, coins=160, active_femme_tricks=["Restriction"]))
    t.update(FrameReading("PickGlass"))
    cards = _fan("TwoHand", "Breakthrough", "Check", "ResettingShot", "Check",
                 "ResettingShot", "Check", "BellOfConfusion", "TwoHand")
    fan = FrameReading("DiscardExcess", discard_required=2, discard_selected=0, detected_cards=cards)
    full = t.update(fan).state
    assert full["coins"] == 160 and sum(full["active_hand"]) == 9
    fan.coins = 160
    fan.hovered_card = "Check"
    for n in (1, 2):
        fan.discard_selected = n
        assert t.update(fan).state == full
    fan.hovered_card = None
    fan.detected_cards = cards[:4] + _fan("CoolOff") + cards[5:]
    assert t.update(fan).state == full
    s = t.update(_live_rack(5, coins=200)).state
    assert s["active_hand"] == [1, 2, 0, 0, 1, 1, 0, 0, 0, 2]
    assert s["coins"] == 200 and not s["active_femme_tricks"]


def test_kiss_after_stacked_blessings_and_continue() -> None:
    t = GameStateTracker()
    t.update(_live_rack(22, coins=66, scoreboard=ScoreboardReading(39, 252, 54, 55)))
    for i, abv in enumerate([None, 5, 25, 99]):
        if i:
            t.update(FrameReading("Animation"))
        s = t.update(FrameReading("TrickPhase", hovered_card="PukeyKiss", hovered_card_lv=4,
                                  detected_cards=_fan("PukeyKiss", "TwoHand", *(["Blessing"] * (3 - i))),
                                  glass_slots=[("?", None), (str(abv), abv), ("?", None)])).state
        assert s["glasses"][1]["blessing_mult"] == (abv or 1)
        assert s["tricks_used_this_turn"] == i
    pick = t.update(FrameReading("PickGlass"))
    assert not pick.ready_to_publish and pick.withdraw
    assert pick.state["pukey_kiss_active_lv"] == 0 and pick.state["tricks_used_this_turn"] == 3
    t.update(FrameReading("Animation", animation_card="PukeyKiss"))
    s = t.update(_live_rack(23, scoreboard=ScoreboardReading(0, 252, 54, 55))).state
    assert sum(s["active_hand"]) == s["active_hand"][TRICK_INDEX["Check"]] == 3
    assert s["player_intox"] == 54 and s["femme_intox"] == 0
    assert t.update(FrameReading("Menu", lives=3, coins=66)).state["lives"] == 3
    for screen in ("Title", "Other", "Menu"):
        assert not t.update(FrameReading(screen)).ready_to_publish
    s = t.update(_live_rack(1, coins=66, scoreboard=ScoreboardReading(0, 252, 0, 55))).state
    assert (s["lives"], s["round"], s["turn"], s["coins"]) == (3, 3, 1, 66)
    assert not any(s["active_hand"]) and s["femme_drink_counter"] == s["player_intox"] == 0
    assert not s["active_femme_tricks"] and not s["pukey_kiss_active_lv"]


def test_drink_result_waits_for_stable_pair_and_survives_obscured_proposal() -> None:
    t = GameStateTracker()
    t.update(_live_rack(18, scoreboard=ScoreboardReading(71, 252, 41, 55)))
    t.update(FrameReading("PickGlass"))
    for ts, value, expected in [(1.0, 42, 41), (1.2, 47, 41), (1.4, 47, 41), (1.6, 47, 47)]:
        s = t.update(FrameReading("DrinkResult", ts_sec=ts, scoreboard=ScoreboardReading(76, 252, value, 55))).state
        assert s["player_intox"] == expected and s["turn"] == 18
    out = t.update(FrameReading("FemmeTrickDecision", proposed_femme_tricks=["Armageddon", "TrickTax"]))
    assert out.ready_to_publish
    s = out.state
    assert (s["turn"], s["player_intox"], s["femme_intox"]) == (19, 47, 76)


@pytest.mark.parametrize("samples", [0, 1, 2])
def test_obscured_discard_and_proposal_wait_for_drink_scores(samples):
    t = GameStateTracker()
    t.update(_live_rack(18, scoreboard=ScoreboardReading(71, 252, 41, 55)))
    t.update(FrameReading("PickGlass"))
    result = ScoreboardReading(76, 252, 47, 55)
    for i in range(samples):
        out = t.update(FrameReading("DrinkResult", ts_sec=1 + i * 0.375, scoreboard=result))
        assert out.withdraw and not out.ready_to_publish
    t.update(FrameReading("Other"))
    discard = t.update(FrameReading("DiscardExcess", discard_selected=0, discard_required=1,
                                    detected_cards=_fan("TwoHand", "Doping", "Check", "Check")))
    ft = FrameReading("FemmeTrickDecision", proposed_femme_tricks=["Armageddon", "TrickTax"])
    for out in (discard, t.update(ft), t.update(ft)):
        assert out.ready_to_publish == (samples == 2)
        assert out.withdraw == (samples < 2)
        if out.ready_to_publish:
            assert (out.state["player_intox"], out.state["femme_intox"]) == (47, 76)
    rack = t.update(_live_rack(19, scoreboard=result))
    assert rack.ready_to_publish and (rack.state["player_intox"], rack.state["femme_intox"]) == (47, 76)


def test_two_proposed_femme_tricks_encoded_cleanly() -> None:
    tracker = GameStateTracker(preset="stage3_full_battle", debounce_frames=1)
    out = tracker.update(
        FrameReading(
            screen_type="FemmeTrickDecision",
            coins=649,
            reroll_cost=350,
            scoreboard=ScoreboardReading(femme_intox=150, femme_limit=252, player_intox=8, player_limit=57),
            proposed_femme_tricks=["LastCall", "TrickTax"],
        )
    )
    assert out.valid
    assert out.state["phase"] == "FemmeTrickDecision"
    assert out.state["proposed_femme_tricks"] == ["LastCall", "TrickTax"]
    obs, mask, _ = encode_public_state(out.state, preset="stage3_full_battle")
    assert obs.shape == (135,)
    assert mask.any()


def test_abv_to_bottle_kind_mapping() -> None:
    assert abv_to_bottle_kind(-3) == "Water"
    assert abv_to_bottle_kind(1) == "Belphemide"
    assert abv_to_bottle_kind(5) == "Hellquila"
    assert abv_to_bottle_kind(9) == "HellSpirytus"
    assert abv_to_bottle_kind(17, astaquila_active=True, astaquila_abv=17) == "Astaquila"


def test_game_state_tracker_full_turn_lifecycle_and_validation(tmp_path: Path) -> None:
    tracker = GameStateTracker(preset="stage3_full_battle", debounce_frames=1)

    # 1. FemmeTrickDecision: Decree proposed, then rerolled to Hangover
    out1 = tracker.update(
        FrameReading(
            screen_type="FemmeTrickDecision",
            coins=685,
            scoreboard=ScoreboardReading(femme_intox=10, femme_limit=252, player_intox=17, player_limit=57),
            proposed_femme_tricks=["Decree"],
        )
    )
    assert out1.valid
    assert out1.state["phase"] == "FemmeTrickDecision"
    assert out1.state["proposed_femme_tricks"] == ["Decree"]
    assert out1.state["active_femme_tricks"] == []

    out2 = tracker.update(
        FrameReading(
            screen_type="FemmeTrickDecision",
            coins=485,
            scoreboard=ScoreboardReading(femme_intox=10, femme_limit=252, player_intox=17, player_limit=57),
            proposed_femme_tricks=["Hangover"],
        )
    )
    assert out2.valid
    assert out2.state["rerolls_this_phase"] == 1
    assert out2.state["proposed_femme_tricks"] == ["Hangover"]

    # 2. Accept Hangover -> BottleDecision (5, 5, 1) with free reroll
    out3 = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=6,
            round_num=3,
            coins=485,
            reroll_cost=0,
            scoreboard=ScoreboardReading(
                femme_intox=10, femme_limit=252, player_intox=17, player_limit=57, cyan_gauge_rows=0
            ),
            active_femme_tricks=["Hangover"],
            bottle_abvs=[5, 5, 1],
            challenge_base_pts=11,
            bottles_checksum_ok=True,
        )
    )
    assert out3.valid
    assert out3.state["phase"] == "BottleDecision"
    assert out3.state["active_femme_tricks"] == ["Hangover"]
    assert out3.state["free_bottle_changes_left"] == 1
    assert out3.state["bad_buzz_by_turn"][2] == 1
    assert out3.state["offered_bottles"] == ["Hellquila", "Hellquila", "Belphemide"]

    # 3. TrickPhase: G1 privately checked as Belphemide (+1), then Heaven&Hell turns G2 into Water (-3)
    out4 = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            active_femme_tricks=["Hangover"],
            glass_slots=[("1", 1), ("?", None), ("?", None)],
            detected_cards=[
                DetectedCard(name="BellOfConfusion", score=0.85, cx=600, cy=700, bright=True),
                DetectedCard(name="HeavenHell", score=0.80, cx=800, cy=700, bright=True),
            ],
        )
    )
    assert out4.valid
    assert out4.state["glasses"][0]["original_revealed"] == "Belphemide"
    assert out4.state["glasses"][0]["current_revealed"] == "Belphemide"
    assert out4.state["glasses"][0]["publicly_revealed"] is False

    # Heaven & Hell coin-flip animation then Water (-3) appears on G2
    tracker.update(FrameReading(screen_type="HeavenHellAnim"))
    out5 = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            active_femme_tricks=["Hangover"],
            glass_slots=[("1", 1), ("-3", -3), ("?", None)],
        )
    )
    assert out5.valid
    assert out5.state["glasses"][1]["original_revealed"] is None
    assert out5.state["glasses"][1]["current_revealed"] == "Water"
    assert out5.state["glasses"][1]["publicly_revealed"] is True
    assert out5.state["glasses"][1]["rule_mult_applies"] is False

    # Verify Rust encoder accepts the state and computes exact U_pool = {Hellquila x2}
    obs, mask, summary = encode_public_state(out5.state, preset="stage3_full_battle")
    assert obs.shape == (135,)
    assert mask.shape == (48,)
    assert summary["u_pool"][0] == 2  # Two Hellquilas left in U_pool!
    assert summary["u_pool"][1] == 0  # Belphemide already consumed by G1 check!

    # 4. PickGlass -> PickOneGlass
    out6 = tracker.update(
        FrameReading(
            screen_type="PickGlass",
            scoreboard=ScoreboardReading(femme_intox=10, femme_limit=252, player_intox=17, player_limit=57),
            glass_slots=[("1", 1), ("-3", -3), ("?", None)],
        )
    )
    assert out6.valid
    assert out6.state["phase"] == "PickOneGlass"

    # 5. Next turn BottleDecision -> passives shift (BadBuzz 2 turns -> 1 turn), glasses reset
    out7 = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=7,
            coins=520,
            reroll_cost=0,
            scoreboard=ScoreboardReading(femme_intox=15, femme_limit=252, player_intox=14, player_limit=57),
            bottle_abvs=[5, 5, 5],
            challenge_base_pts=15,
            bottles_checksum_ok=True,
        )
    )
    assert out7.valid
    assert out7.state["turn"] == 7
    assert out7.state["bad_buzz_by_turn"] == [0, 1, 0]
    assert all(g["current_revealed"] is None for g in out7.state["glasses"])

    # 6. Atomic JSON writer roundtrip
    json_path = tmp_path / "live_state.json"
    write_atomic_json(json_path, out7.state)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded == out7.state


def test_bottle_species_preserved_through_check_and_u_pool() -> None:
    from assist_vision.bottles import BottleClassifier

    clf = BottleClassifier()
    dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert clf.classify_slot(dummy, 0, -3).kind == "Water"
    assert clf.classify_slot(dummy, 0, 9).kind == "HellSpirytus"
    assert clf.classify_slot(dummy, 0, 17, astaquila_active=True, astaquila_abv=17).kind == "Astaquila"

    tracker = GameStateTracker(preset="stage3_full_battle", debounce_frames=1)
    out_b = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=1,
            coins=334,
            reroll_cost=120,
            scoreboard=ScoreboardReading(femme_intox=0, femme_limit=252, player_intox=0, player_limit=57),
            bottle_abvs=[5, 5, 1],
            bottle_kinds=["Mamontlow", "Mamontlow", "Asmolet"],
            challenge_base_pts=11,
            bottles_checksum_ok=True,
        )
    )
    assert out_b.valid
    assert out_b.state["offered_bottles"] == ["Mamontlow", "Mamontlow", "Asmolet"]

    # Checking G1 reveals ABV +5 -> must consume Mamontlow (not Hellquila) to match U_pool!
    out_t = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            glass_slots=[("5", 5), ("?", None), ("?", None)],
        )
    )
    assert out_t.valid
    assert out_t.state["glasses"][0]["original_revealed"] == "Mamontlow"
    assert out_t.state["glasses"][0]["current_revealed"] == "Mamontlow"
    _, _, summary = encode_public_state(out_t.state, preset="stage3_full_battle")
    assert summary["u_pool"][3] == 1  # 1 Mamontlow remaining
    assert summary["u_pool"][7] == 1  # 1 Asmolet remaining
    assert summary["u_pool"][0] == 0  # 0 Hellquila


def test_hand_sync_preserves_cards_during_hover_and_clears_when_empty() -> None:
    tracker = GameStateTracker(preset="stage3_full_battle", debounce_frames=1)

    # 1. Unobstructed TrickPhase with Check x3
    out1 = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            glass_slots=[("?", None), ("?", None), ("?", None)],
            detected_cards=[
                DetectedCard(name="Check", score=0.72, cx=588, cy=822, bright=True),
                DetectedCard(name="Check", score=0.92, cx=820, cy=768, bright=True),
                DetectedCard(name="Check", score=0.77, cx=1027, cy=801, bright=True),
            ],
        )
    )
    assert out1.valid
    assert out1.state["active_hand"][0] == 3

    # 2. Hovering a card pops up tooltip, occluding 2 of the 3 Check cards -> must NOT shrink!
    out2 = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            glass_slots=[("?", None), ("?", None), ("?", None)],
            hovered_card="Check",
            hovered_card_lv=1,
            detected_cards=[
                DetectedCard(name="Check", score=0.91, cx=820, cy=768, bright=True),
            ],
        )
    )
    assert out2.valid
    assert out2.state["active_hand"][0] == 3

    # 3. Player uses 1 Check and returns unobstructed with Check x2 -> shrinks accurately to 2
    out3 = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            glass_slots=[("5", 5), ("?", None), ("?", None)],
            detected_cards=[
                DetectedCard(name="Check", score=0.75, cx=680, cy=800, bright=True),
                DetectedCard(name="Check", score=0.88, cx=940, cy=790, bright=True),
            ],
        )
    )
    assert out3.valid
    assert out3.state["active_hand"][0] == 2

    # 4. Empty unobstructed hand clears after 2 consecutive frames
    out4 = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            glass_slots=[("5", 5), ("?", None), ("?", None)],
            detected_cards=[],
        )
    )
    assert out4.state["active_hand"][0] == 2  # single empty frame does not clear
    out5 = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            glass_slots=[("5", 5), ("?", None), ("?", None)],
            detected_cards=[],
        )
    )
    assert out5.state["active_hand"][0] == 0  # cleared on 2nd consecutive empty frame


def test_bottle_temporal_voting_rejects_single_noisy_frame_and_tracks_reroll() -> None:
    tracker = GameStateTracker(preset="stage3_full_battle", debounce_frames=1)
    sb = ScoreboardReading(femme_intox=0, femme_limit=252, player_intox=0, player_limit=57)

    # Clean confident detection: Mamontlow, Mamontlow, Asmolet
    for _ in range(2):
        out = tracker.update(
            FrameReading(
                screen_type="BottleDecision",
                turn=1,
                coins=334,
                reroll_cost=120,
                scoreboard=sb,
                bottle_abvs=[5, 5, 1],
                bottle_kinds=["Mamontlow", "Mamontlow", "Asmolet"],
                bottle_scores=[0.85, 0.84, 0.88],
                bottle_margins=[0.48, 0.45, 0.30],
                challenge_base_pts=11,
                bottles_checksum_ok=True,
            )
        )
        assert out.valid
        assert out.state["offered_bottles"] == ["Mamontlow", "Mamontlow", "Asmolet"]

    # Single noisy sway frame with low score & tiny margin -> outvoted!
    out_noisy = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=1,
            coins=334,
            reroll_cost=120,
            scoreboard=sb,
            bottle_abvs=[5, 5, 1],
            bottle_kinds=["Belzebabon", "Mamontlow", "Hellmoth"],
            bottle_scores=[0.50, 0.80, 0.51],
            bottle_margins=[0.03, 0.40, 0.04],
            challenge_base_pts=11,
            bottles_checksum_ok=True,
        )
    )
    assert out_noisy.valid
    assert out_noisy.state["offered_bottles"] == ["Mamontlow", "Mamontlow", "Asmolet"]

    # Paid reroll (coins dropped 334 -> 214) with same ABVs [5, 5, 1] -> resets votes immediately!
    out_reroll = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=1,
            coins=214,
            reroll_cost=160,
            scoreboard=sb,
            bottle_abvs=[5, 5, 1],
            bottle_kinds=["Hellquila", "Leviavitt", "Belphemide"],
            bottle_scores=[0.88, 0.86, 0.90],
            bottle_margins=[0.50, 0.42, 0.38],
            challenge_base_pts=11,
            bottles_checksum_ok=True,
        )
    )
    assert out_reroll.valid
    assert out_reroll.state["offered_bottles"] == ["Hellquila", "Leviavitt", "Belphemide"]
    assert out_reroll.state["rerolls_this_phase"] == 1


def test_is_zero_scoreboard_glyph_detects_isolated_zero_only() -> None:
    from assist_vision.ocr import is_zero_scoreboard_glyph

    # Draw a clean white oval '0' on dark background
    img_zero = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.ellipse(img_zero, (50, 40), (16, 26), 0, 0, 360, (240, 240, 240), 5)
    assert is_zero_scoreboard_glyph(img_zero) is True

    # Draw a solid bar '1' (no interior hole) -> False
    img_one = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.rectangle(img_one, (44, 14), (56, 66), (240, 240, 240), -1)
    assert is_zero_scoreboard_glyph(img_one) is False

    # Empty cell -> False
    assert is_zero_scoreboard_glyph(np.zeros((80, 100, 3), dtype=np.uint8)) is False


def test_discard_excess_quota_parsing_and_tracker_lifecycle() -> None:
    from assist_vision.cards import parse_discard_quota

    assert parse_discard_quota("捨てる（0/1）") == (0, 1)
    assert parse_discard_quota("捨てる (1/2)") == (1, 2)
    assert parse_discard_quota("捨てる (2/6)") == (2, 6)
    assert parse_discard_quota("捨てる") is None
    assert parse_discard_quota("捨てる (0/1l") is None
    assert parse_discard_quota("捨てる (0/0)") is None
    assert parse_discard_quota("捨てる (3/2)") is None
    assert parse_discard_quota("捨てる (1/7)") is None

    tracker = GameStateTracker(preset="stage3_full_battle", debounce_frames=1)
    # Enter DiscardExcess with 8 cards: CoolOff x1, Doping x2, Check x4, Blessing x1
    cards_8 = [
        DetectedCard(name="CoolOff", score=0.81, cx=287, cy=861, bright=True),
        DetectedCard(name="Doping", score=0.84, cx=439, cy=838, bright=True),
        DetectedCard(name="Check", score=0.82, cx=578, cy=805, bright=True),
        DetectedCard(name="Check", score=0.83, cx=731, cy=794, bright=True),
        DetectedCard(name="Doping", score=0.81, cx=876, cy=783, bright=True),
        DetectedCard(name="Check", score=0.76, cx=1017, cy=799, bright=True),
        DetectedCard(name="Blessing", score=0.63, cx=1156, cy=827, bright=True),
        DetectedCard(name="Check", score=0.83, cx=1317, cy=799, bright=True),
    ]
    out = tracker.update(
        FrameReading(
            screen_type="DiscardExcess",
            coins=646,
            discard_selected=0,
            discard_required=1,
            hovered_card="Check",
            hovered_card_lv=2,
            detected_cards=cards_8,
        )
    )
    assert out.valid
    assert out.state["phase"] == "DiscardExcess"
    assert out.state["coins"] == 646
    assert sum(out.state["active_hand"]) == 8
    assert out.state["active_hand"][0] == 4  # Check x4
    assert out.state["active_hand"][2] == 1  # CoolOff x1
    assert out.state["active_hand"][3] == 1  # Blessing x1
    assert out.state["active_hand"][6] == 2  # Doping x2

    obs, mask, _ = encode_public_state(out.state, preset="stage3_full_battle")
    assert obs.shape == (135,)
    assert mask.any()

    # Transition to next turn BottleDecision resets turn-local state cleanly.
    out_next = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=2,
            coins=646,
            reroll_cost=80,
            scoreboard=ScoreboardReading(femme_intox=5, femme_limit=252, player_intox=5, player_limit=57),
            bottle_abvs=[5, 5, 1],
            bottle_kinds=["Hellquila", "Mamontlow", "Asmolet"],
            challenge_base_pts=11,
            bottles_checksum_ok=True,
        )
    )
    assert out_next.valid
    assert out_next.state["phase"] == "BottleDecision"
    assert out_next.state["turn"] == 2


def test_hover_then_end_trick_phase_does_not_hijack_pick_one_glass() -> None:
    """Regression [C2]: sweeping over Breakthrough/PukeyKiss then leaving cursor must not corrupt PickOneGlass."""
    tracker = GameStateTracker(preset="stage3_full_battle", debounce_frames=1)
    # Hover Breakthrough, then move mouse away before clicking EndTrickPhase -> Animation -> PickGlass
    tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            hovered_card="Breakthrough",
            hovered_card_lv=1,
            glass_slots=[("?", None), ("?", None), ("?", None)],
            detected_cards=[DetectedCard(name="Breakthrough", score=0.85, cx=700, cy=800, bright=True)],
        )
    )
    tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            hovered_card=None,
            glass_slots=[("?", None), ("?", None), ("?", None)],
            detected_cards=[DetectedCard(name="Breakthrough", score=0.85, cx=700, cy=800, bright=True)],
        )
    )
    tracker.update(FrameReading(screen_type="Animation"))
    out_pick = tracker.update(
        FrameReading(
            screen_type="PickGlass",
            pick_btn_text="選べ",
            glass_slots=[("?", None), ("?", None), ("?", None)],
        )
    )
    assert out_pick.valid
    assert out_pick.state["phase"] == "PickOneGlass"
    assert out_pick.state["pukey_kiss_active_lv"] == 0

    # Direct pick_btn_text detection works even when Animation frame was skipped.
    out_two = tracker.update(
        FrameReading(
            screen_type="PickGlass",
            pick_btn_text="2つ選べ",
            glass_slots=[("?", None), ("?", None), ("?", None)],
        )
    )
    assert out_two.valid
    assert out_two.state["phase"] == "PickTwoGlasses"
    assert out_two.state["two_hand_played_lv"] >= 1


def test_bottle_free_reroll_cost_and_ema_oscillation_do_not_inflate_counters() -> None:
    """Regression [H3]: free reroll -> cost 20 sets paid=0; EMA self-correction does not increment rerolls."""
    tracker = GameStateTracker(preset="stage3_full_battle", debounce_frames=1)
    sb = ScoreboardReading(femme_intox=0, femme_limit=252, player_intox=0, player_limit=57)

    # Frame 1: free reroll available (cost=0)
    out1 = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=1,
            coins=200,
            reroll_cost=0,
            scoreboard=sb,
            bottle_abvs=[5, 5, 1],
            bottle_kinds=["Hellquila", "Mamontlow", "Asmolet"],
            bottle_scores=[0.60, 0.85, 0.85],
            bottle_margins=[0.05, 0.40, 0.35],
            challenge_base_pts=11,
            bottles_checksum_ok=True,
        )
    )
    assert out1.valid
    assert out1.state["free_bottle_changes_left"] == 1
    assert out1.state["bottle_paid_changes_this_turn"] == 0
    assert out1.state["rerolls_this_phase"] == 0

    # Frame 2: static rack EMA self-correction (same coins=200, cost=0, abvs=[5,5,1]) -> rerolls stays 0!
    out2 = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=1,
            coins=200,
            reroll_cost=0,
            scoreboard=sb,
            bottle_abvs=[5, 5, 1],
            bottle_kinds=["SataVodka", "Mamontlow", "Asmolet"],
            bottle_scores=[0.92, 0.85, 0.85],
            bottle_margins=[0.55, 0.40, 0.35],
            challenge_base_pts=11,
            bottles_checksum_ok=True,
        )
    )
    assert out2.valid
    assert out2.state["offered_bottles"][0] == "SataVodka"
    assert out2.state["rerolls_this_phase"] == 0

    # Frame 3: player uses the FREE reroll -> coins still 200, next cost is 20 -> paid_changes MUST be 0!
    out3 = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=1,
            coins=200,
            reroll_cost=20,
            scoreboard=sb,
            bottle_abvs=[5, 1, 1],
            bottle_kinds=["Belzebabon", "Belphemide", "Hellmoth"],
            bottle_scores=[0.88, 0.88, 0.85],
            bottle_margins=[0.40, 0.40, 0.30],
            challenge_base_pts=7,
            bottles_checksum_ok=True,
        )
    )
    assert out3.valid
    assert out3.state["free_bottle_changes_left"] == 0
    assert out3.state["bottle_paid_changes_this_turn"] == 0
    assert out3.state["rerolls_this_phase"] == 1


def test_blessing_on_unrevealed_glass_and_hh_flag_cleanup_and_match_reset() -> None:
    """Regression [H4] & [M1]: unrevealed Blessing x2, same-ABV H&H cleanup, TrickTax/CoolOff, and new match reset."""
    tracker = GameStateTracker(preset="stage3_full_battle", debounce_frames=1)
    sb = ScoreboardReading(femme_intox=0, femme_limit=252, player_intox=20, player_limit=57)

    tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=3,
            coins=300,
            reroll_cost=0,
            scoreboard=sb,
            active_femme_tricks=["TrickTax"],
            bottle_abvs=[5, 5, 1],
            bottle_kinds=["Hellquila", "Mamontlow", "Asmolet"],
            challenge_base_pts=11,
            bottles_checksum_ok=True,
        )
    )

    # Enter TrickPhase with CoolOff + Blessing; cast Blessing x2 on unrevealed G1 (+5 * 2 = +10)
    tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            active_femme_tricks=["TrickTax"],
            glass_slots=[("?", None), ("?", None), ("?", None)],
            detected_cards=[
                DetectedCard(name="CoolOff", score=0.85, cx=500, cy=800, bright=True),
                DetectedCard(name="Blessing", score=0.85, cx=700, cy=800, bright=True),
            ],
        )
    )
    out_bless = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            active_femme_tricks=["TrickTax"],
            glass_slots=[("10", 10), ("?", None), ("?", None)],
            detected_cards=[
                DetectedCard(name="CoolOff", score=0.85, cx=500, cy=800, bright=True),
            ],
        )
    )
    assert out_bless.valid
    assert out_bless.state["glasses"][0]["current_revealed"] == "Hellquila"
    assert out_bless.state["glasses"][0]["blessing_mult"] == 2
    assert out_bless.state["glasses"][0]["publicly_revealed"] is False
    assert out_bless.state["coins"] == 200  # 100 TrickTax deducted

    # Same-ABV H&H overwrite clears _pending_heaven_hell_anim so subsequent Check still works.
    tracker.update(FrameReading(screen_type="HeavenHellAnim"))
    tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            active_femme_tricks=["TrickTax"],
            glass_slots=[("10", 10), ("?", None), ("?", None)],
            detected_cards=[],
        )
    )
    out_chk = tracker.update(
        FrameReading(
            screen_type="TrickPhase",
            active_femme_tricks=["TrickTax"],
            glass_slots=[("10", 10), ("1", 1), ("?", None)],
            detected_cards=[],
        )
    )
    assert out_chk.valid
    assert out_chk.state["glasses"][1]["current_revealed"] == "Asmolet"
    assert out_chk.state["player_intox"] == 12  # CoolOff reduced 20 -> 12

    # Starting a brand-new match (turn resets 3 -> 1, femme_limit 252 -> 15) must reset limits!
    out_new = tracker.update(
        FrameReading(
            screen_type="BottleDecision",
            turn=1,
            round_num=1,
            coins=100,
            reroll_cost=0,
            scoreboard=ScoreboardReading(femme_intox=0, femme_limit=15, player_intox=0, player_limit=50),
            bottle_abvs=[5, 1, 1],
            bottle_kinds=["Hellquila", "Asmolet", "Belphemide"],
            challenge_base_pts=7,
            bottles_checksum_ok=True,
        )
    )
    assert out_new.valid
    assert out_new.state["turn"] == 1
    assert out_new.state["femme_limit"] == 15
    assert out_new.state["player_limit"] == 50


def test_detect_canvas_crop_handles_16_10_symmetric_letterboxing() -> None:
    """Regression [M5]: 16:10 fullscreen (2560x1600) with symmetric top/bottom black bars centers 16:9 crop."""
    img = np.full((1600, 2560, 3), 80, dtype=np.uint8)
    img[:80, :] = 0
    img[-80:, :] = 0
    assert detect_canvas_crop(img) == (0, 80, 2560, 1440)


def test_frame_perception_per_crop_cache_and_isolated_zero_fallback() -> None:
    """Regression [H2] & [H5]: localized coin change invalidates HUD cache; isolated zero returns 0."""
    from assist_vision.ocr import OcrLine
    from assist_vision.perception import FramePerception

    class _StubOcr:
        use_apple_vision = False

        def __init__(self) -> None:
            self.batch_calls = 0

        def read_english_batch(self, named_crops):
            self.batch_calls += 1
            return {
                "FA": ["0"],
                "PA": ["0"],
                "FB": ["252"],
                "PB": ["57"],
                "CN": [],  # Simulate Vision dropping isolated '0'
                "RC": [],  # Simulate Vision dropping isolated '0'
                "TR": ["Level 4 Round 3", "TURN 1"],
                "BP": [": -5"],  # Signed negative base_pts
            }

        def read_japanese(self, bgr, accurate=True):
            return [OcrLine(text="これで勝負", score=1.0, x1=0, y1=0, x2=10, y2=10)]

    p = FramePerception(use_apple_vision=False, enable_card_matcher=False, enable_bottle_classifier=False)
    stub = _StubOcr()
    p.ocr = stub  # type: ignore[assignment]

    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    # Draw clean isolated white serif '0' inside ROI_COINS (90..315, 405..495) and ROI_BTN_LEFT_COST (185..325, 815..950)
    cv2.ellipse(frame, (200, 450), (14, 24), 0, 0, 360, (240, 240, 240), 5)
    cv2.ellipse(frame, (255, 882), (14, 24), 0, 0, 360, (240, 240, 240), 5)

    sb, coins, rc, turn, rnum, bp = p._read_hud_batch(
        frame, zoomed=False, include_coins=True, include_reroll=True, include_turn=True, include_base_pts=True
    )
    assert coins == 0
    assert rc == 0
    assert bp == -5
    assert stub.batch_calls == 1

    # Identical frame hits cache
    p._read_hud_batch(
        frame, zoomed=False, include_coins=True, include_reroll=True, include_turn=True, include_base_pts=True
    )
    assert stub.batch_calls == 1

    # Small localized edit inside ROI_COINS only -> MUST invalidate per-crop cache!
    frame2 = frame.copy()
    cv2.rectangle(frame2, (160, 425), (240, 475), (255, 255, 255), -1)
    p._read_hud_batch(
        frame2, zoomed=False, include_coins=True, include_reroll=True, include_turn=True, include_base_pts=True
    )
    assert stub.batch_calls == 2


def test_half_resolution_swaying_digits() -> None:
    from assist_vision.ocr import HybridOcr, _load_digit_templates, read_abv_slots

    slots = []
    for digit, angle in zip("515", (-12, 12, 8)):
        img = np.zeros((60, 60), np.uint8)
        img[12:48, 18:42] = cv2.resize(_load_digit_templates()[digit], (24, 36))
        slots.append(cv2.warpAffine(img, cv2.getRotationMatrix2D((30, 30), angle, 1), (60, 60)))
    band = cv2.cvtColor(cv2.resize(np.hstack(slots), (360, 120)), cv2.COLOR_GRAY2BGR)
    results = read_abv_slots(
        HybridOcr(False), band, ((0, 120), (120, 240), (240, 360)), y_min=10, allow_question_mark=False
    )
    assert [v for _, v in results] == [5, 1, 5]


@pytest.mark.parametrize("hover", [False, True])
def test_change_button_zero_and_obscured_gauge(monkeypatch, hover: bool) -> None:
    from assist_vision.perception import FramePerception
    from assist_vision.rois import ROI_BTN_LEFT_COST

    p = FramePerception(use_apple_vision=False, enable_card_matcher=False, enable_bottle_classifier=False)
    monkeypatch.setattr(p.ocr, "read_english_batch", lambda crops: {"RC": ["9"]})
    frame = np.zeros((1080, 1920, 3), np.uint8)
    cost = ROI_BTN_LEFT_COST.crop(frame)
    pink, black = (80, 0, 255), (15, 15, 15)
    cost[:] = pink if hover else black
    if hover:
        cost[80:] = black
    cv2.ellipse(cost, (65, 55 if hover else 95), (9, 16), 0, 0, 360, black if hover else pink, 4)
    frame[650:675, 1554:1564] = (222, 210, 160)
    sb, _, price, *_ = p._read_hud_batch(frame, include_reroll=True)
    assert price == 0
    assert sb.femme_drink_counter_est == 1
    frame[650:675, 1554:1564] = (151, 136, 154)
    assert p._read_scoreboard(frame).femme_drink_counter_est is None
    frame[650:675, 1554:1564] = (35, 10, 41)
    assert p._read_scoreboard(frame).femme_drink_counter_est == 0


def test_live_changes_table_and_next_turn() -> None:
    tracker = GameStateTracker()

    def rack(names, price, coins=541, turn=1):
        abvs = [5, 1, 1] if names[1] in ("Hellmoth", "Luciferbuxan") else [5, 5, 1]
        return tracker.update(FrameReading(
            "BottleDecision", round_num=3, turn=turn, coins=coins, reroll_cost=price,
            bottle_abvs=abvs, bottle_kinds=names, bottles_checksum_ok=True,
        ))

    def slide(price, coins):
        return tracker.update(FrameReading(
            "BottleDecision", bottle_abvs=[None] * 3, coins=coins, reroll_cost=price,
        ))

    assert not slide(0, 541).ready_to_publish
    assert rack(["Mamontlow", "Belzebabon", "Asmolet"], 0).ready_to_publish
    slide(0, 541)
    second = ["SataVodka", "SataVodka", "Asmolet"]
    assert rack(second, None).state["rerolls_this_phase"] == 1
    assert rack(second, 0).state["rerolls_this_phase"] == 1
    slide(40, 541)
    third = ["Hellquila", "SataVodka", "Hellmoth"]
    assert rack(third, None).state["rerolls_this_phase"] == 2
    free = rack(third, 40).state
    assert (free["rerolls_this_phase"], free["bottle_paid_changes_this_turn"]) == (2, 0)
    assert slide(80, 527).state == free
    assert not slide(80, 501).ready_to_publish
    fourth = ["Belzebabon", "Hellmoth", "Belphemide"]
    paid = rack(fourth, 80, 501).state
    assert paid["coins"] == 501 and paid["displayed_bottle_cost"] == 80
    assert (paid["rerolls_this_phase"], paid["bottle_paid_changes_this_turn"]) == (3, 1)
    assert rack(fourth, 80, 500).state["rerolls_this_phase"] == 3
    assert rack(fourth, 80, 501).state == paid

    trick = tracker.update(FrameReading("TrickPhase", hovered_card="Check"))
    assert "displayed_bottle_cost" not in trick.state
    table = FrameReading("TableView", glass_slots=[("5", 5), ("?", None), ("?", None)])
    inspected = tracker.update(table).state
    assert inspected["phase"] == "TrickPhase" and inspected["active_hand"][0] == 1
    assert inspected["glasses"][0]["original_revealed"] == "Belzebabon"
    tracker.update(FrameReading("PickGlass"))
    assert tracker.update(table).state["phase"] == "PickOneGlass"
    next_turn = rack(["Belzebabon", "Luciferbuxan", "Belphemide"], 0, 526, turn=2).state
    assert (next_turn["round"], next_turn["turn"], next_turn["coins"]) == (3, 2, 526)
    assert next_turn["rerolls_this_phase"] == next_turn["bottle_paid_changes_this_turn"] == 0
    assert all(g["current_revealed"] is None for g in next_turn["glasses"])


def test_live_startup_waits_for_rack_and_replaces_stale_file(monkeypatch, tmp_path) -> None:
    import assist_vision.live_mac as live

    path = tmp_path / "state.json"
    frame = np.full((572, 960, 3), 35, np.uint8)
    monkeypatch.setattr(live, "find_macos_window_id", lambda **kw: (123, "wine", "PUKEY"))
    monkeypatch.setattr(live._WindowCapture, "grab", lambda self, wid: frame)
    monkeypatch.setattr(live.time, "sleep", lambda duration: None)

    def readings():
        yield FrameReading("Transition")
        assert not path.exists()
        path.write_text("stale")
        yield FrameReading("Title")
        assert json.loads(path.read_text()) is None
        path.unlink()
        yield FrameReading("HandView", hovered_card="Check")
        assert not path.exists()
        path.write_text("stale")
        yield FrameReading("BottleDecision", bottle_abvs=[5, 5, 5], bottles_checksum_ok=True)
        assert json.loads(path.read_text())["active_hand"][0] == 1
        yield FrameReading("Title")
        assert json.loads(path.read_text()) is None
        yield FrameReading("Menu", lives=3, coins=66)
        assert json.loads(path.read_text()) is None
        yield _live_rack(1, coins=66)
        raise KeyboardInterrupt

    stream = readings()
    monkeypatch.setattr(live.FramePerception, "analyze", lambda *a, **kw: next(stream))
    live.run_live_loop(path)
    state = json.loads(path.read_text())
    assert state["lives"] == 3 and not any(state["active_hand"])


def test_local_digit_motion_and_stalled_capture(monkeypatch) -> None:
    from concurrent.futures import Future

    import assist_vision.live_mac as live

    image = np.zeros((540, 960, 3), np.uint8)
    prev, *_ = live._compute_frame_motion(image, None)
    image[226:236, 98:102] = 255
    _, global_mad, tile_mad = live._compute_frame_motion(image, prev)
    assert global_mad < 0.45 and tile_mad >= 1.2
    capture = live._WindowCapture()
    capture.pending = Future()
    monkeypatch.setattr(live, "_capture_with_screencapture", lambda wid: image)
    assert capture.grab(123) is image
    capture.pending.set_result(prev)
    monkeypatch.setattr(live, "capture_window_bgr", lambda wid: image)
    assert capture.grab(123) is image


@pytest.mark.parametrize("pick", ["選べ", "2つ選べ", "割れ", "discard"])
@pytest.mark.parametrize("missed", [True, False])
def test_turn_boundary_without_confirmed_rack(pick, missed):
    t = GameStateTracker()
    t.update(_live_rack(4, active_femme_tricks=["Restriction", "Hangover"]))
    t.update(FrameReading("TrickPhase", glass_slots=[("1", 1), ("?", None), ("?", None)]))
    t.update(FrameReading("PickGlass", pick_btn_text=pick))
    if pick == "discard":
        fan = FrameReading("DiscardExcess", discard_required=1, discard_selected=0,
                           detected_cards=_fan("Check", "Check", "Check", "CoolOff"))
        t.update(fan)
        fan.discard_selected, fan.hovered_card = 1, "CoolOff"
        t.update(fan)
    if not missed:
        assert t.update(FrameReading("BottleDecision", turn=5, bottle_abvs=[None] * 3)).withdraw
    out = t.update(FrameReading("TrickPhase"))
    assert out.valid and out.withdraw and not out.ready_to_publish
    s = out.state
    assert (s["turn"], s["femme_drink_counter"], s["bad_buzz_by_turn"]) == (5, 1, [0, 1, 0])
    assert not s["active_femme_tricks"] and all(g["current_revealed"] is None for g in s["glasses"])
    if pick == "discard":
        assert sum(s["active_hand"]) == 3 and not s["active_hand"][TRICK_INDEX["CoolOff"]]
    recovered = t.update(FrameReading("TableView", bottles_checksum_ok=True, bottle_abvs=[1, 5, 1]))
    assert recovered.ready_to_publish and recovered.state["turn"] == 5
    assert recovered.state["offered_bottles"] == ["Belphemide", "Hellquila", "Belphemide"]


@pytest.mark.parametrize("abvs,coins,price,changed", [
    ([5, None, 1], 100, 40, False), ([1, None, 1], 100, 40, True),
    ([5, None, 1], 60, 40, True), ([5, None, 1], 100, 80, True),
])
def test_partial_rack_accepted_without_slide(abvs, coins, price, changed):
    t = GameStateTracker()
    t.update(_live_rack(4, coins=100, reroll_cost=40, challenge_bonus=17))
    t.update(FrameReading("BottleDecision", turn=4, bottle_abvs=abvs, coins=coins, reroll_cost=price))
    out = t.update(FrameReading("TrickPhase"))
    assert out.withdraw == changed and out.ready_to_publish != changed
    assert out.state["coins"] == (100 if changed else 117)
    assert out.state["turn"] == 4
    if changed:
        table = t.update(FrameReading("TableView", bottles_checksum_ok=True, bottle_abvs=[1, 5, 1]))
        assert table.ready_to_publish and table.state["offered_bottles"][0] == "Belphemide"


@pytest.mark.parametrize("obscured", ["BottleDecision", "FemmeTrickDecision"])
@pytest.mark.parametrize("extra", [[], ["Blessing", "Check"]])
def test_two_trick_phases_across_missed_turn_do_not_consume_previous_hand(obscured, extra):
    t = GameStateTracker()
    t.update(_live_rack(6, active_femme_tricks=["Hangover"]))
    t.update(FrameReading("TrickPhase", detected_cards=_fan("Doping", "CoolOff", *extra)))
    assert t.update(FrameReading(obscured, turn=7, bottle_abvs=[None] * 3)).withdraw
    assert t.rack_hint is None
    out = t.update(FrameReading("TrickPhase", detected_cards=_fan("CoolOff")))
    assert out.withdraw and out.state["turn"] == 7 and not out.state["active_femme_tricks"]
    assert not out.state["tricks_used_this_turn"] and not any(out.state["doping_pending_by_lv"])
    assert sum(out.state["active_hand"]) == 1
    table = t.update(FrameReading("TableView", active_femme_tricks=["Triple"],
                                  bottles_checksum_ok=True, bottle_abvs=[3, 15, 3]))
    assert table.ready_to_publish and table.state["active_femme_tricks"] == ["Triple"]
    assert table.state["offered_bottles"] == ["Belphemide", "Hellquila", "Belphemide"]


@pytest.mark.parametrize("screen", ["TrickPhase", "TrickTarget", "TableView", "PickGlass"])
def test_accept_proposal_with_missing_rack(screen):
    t = GameStateTracker()
    t.update(FrameReading("FemmeTrickDecision", turn=7, proposed_femme_tricks=["Hangover", "Astaquila"],
                          reroll_cost=210, scoreboard=ScoreboardReading(15, 252, 14, 55)))
    t.update(FrameReading("BottleDecision", turn=7, bottle_abvs=[None] * 3))
    for _ in range(2):
        o = t.update(FrameReading(screen, active_femme_tricks=["Hangover"]))
        assert o.valid and not o.ready_to_publish
        assert o.state["turn"] == 7 and o.state["bad_buzz_by_turn"] == [0, 0, 1]
        assert o.state["active_femme_tricks"] == ["Hangover", "Astaquila"]
        assert o.state["astaquila_abv"] == o.state["femme_intox"] == 7
        assert not o.state["proposed_femme_tricks"] and "displayed_femme_cost" not in o.state


def test_zoom_does_not_overwrite_scores_or_limits():
    t = GameStateTracker()
    sb = ScoreboardReading(39, 252, 54, 55)
    t.update(_live_rack(22, scoreboard=sb))
    t.update(FrameReading("TrickPhase"))
    for observed in [ScoreboardReading(1, 222, 5, 51), sb]:
        o = t.update(FrameReading("PickGlass", scoreboard=observed))
        assert o.ready_to_publish
        assert [o.state[k] for k in ("femme_intox", "femme_limit", "player_intox", "player_limit")] == [39, 252, 54, 55]


def test_static_result_at_eight_hz_with_limit_penalty(monkeypatch, tmp_path):
    import assist_vision.live_mac as live

    path = tmp_path / "out.json"
    frames = [_live_rack(6, active_femme_tricks=["FemmeBlessing"], scoreboard=ScoreboardReading(30, 252, 20, 55)),
              FrameReading("PickGlass"), *[FrameReading("DrinkResult", scoreboard=ScoreboardReading(35, 252, 21, 45))
                                          for _ in range(4)],
              FrameReading("FemmeTrickDecision", proposed_femme_tricks=["Hangover", "Triple"], turn=7)]
    idx = -1

    def grab(self, wid):
        nonlocal idx
        idx += 1
        if idx == len(frames):
            raise KeyboardInterrupt
        if 3 <= idx <= 6:
            assert json.loads(path.read_text()) is None
        return np.full((540, 960, 3), 30 + 10 * (idx if idx < 2 or idx == 6 else 2), np.uint8)

    def analyze(self, image, *, ts_sec, **kw):
        frames[idx].ts_sec = ts_sec
        return frames[idx]

    monkeypatch.setattr(live, "find_macos_window_id", lambda **kw: (1, "wine", "PUKEY"))
    monkeypatch.setattr(live._WindowCapture, "grab", grab)
    monkeypatch.setattr(live.FramePerception, "analyze", analyze)
    monkeypatch.setattr(live.time, "perf_counter", lambda: 10 + idx / 8)
    monkeypatch.setattr(live.time, "sleep", lambda duration: None)
    live.run_live_loop(path)
    state = json.loads(path.read_text())
    assert state["phase"] == "FemmeTrickDecision"
    assert (state["player_intox"], state["player_limit"], state["femme_intox"]) == (21, 45, 35)


@pytest.mark.parametrize("rule,coins,enabled,score", [
    ("BrainFog", 500, True, 54), ("TrickTax", 99, True, 54), ("TrickTax", 500, False, 54),
    ("Restriction", 500, False, 54), ("Double", 500, True, 53), ("Double", 500, True, 54),
])
def test_kiss_hover_cannot_guarantee_safe_glasses(rule, coins, enabled, score):
    t = GameStateTracker()
    t.update(_live_rack(22, active_femme_tricks=[rule], coins=coins, scoreboard=ScoreboardReading(39, 252, score, 55)))
    t.update(FrameReading("TrickPhase", hovered_card="PukeyKiss", hovered_card_enabled=enabled, hovered_card_lv=4,
                          detected_cards=_fan("PukeyKiss", "TwoHand")))
    pick = t.update(FrameReading("PickGlass"))
    assert pick.state["pukey_kiss_active_lv"] == pick.state["tricks_used_this_turn"] == 0
    assert pick.withdraw == (rule == "Double" and score == 54)
    s = t.update(_live_rack(23)).state
    assert s["active_hand"][TRICK_INDEX["TwoHand"]] == 1 and not s["active_hand"][0]


def test_missing_change_prices_mask_both_actions_then_recover():
    t = GameStateTracker()
    t.update(_live_rack(1, coins=30, reroll_cost=0))
    t.update(FrameReading("BottleDecision", bottle_abvs=[None] * 3))
    state = t.update(_live_rack(1, coins=30)).state
    assert not state["free_bottle_changes_left"] and "displayed_bottle_cost" not in state
    assert state["change_price_unknown"] and encode_public_state(state, preset="stage3_full_battle")[1].sum() == 1
    state = t.update(_live_rack(1, coins=30, reroll_cost=0)).state
    assert state["rerolls_this_phase"] == 1 and encode_public_state(state, preset="stage3_full_battle")[1].sum() == 2
    t.update(FrameReading("FemmeTrickDecision", proposed_femme_tricks=["Double"], coins=500, reroll_cost=210))
    ft = FrameReading("FemmeTrickDecision", proposed_femme_tricks=["Restriction"], coins=290)
    state = t.update(ft).state
    assert "displayed_femme_cost" not in state and state["change_price_unknown"]
    assert encode_public_state(state, preset="stage3_full_battle")[1].sum() == 1
    ft.reroll_cost = 200
    assert encode_public_state(t.update(ft).state, preset="stage3_full_battle")[1].sum() == 2


@pytest.mark.parametrize("next_round", [3, 4])
def test_turn_one_restart_and_rest_menu(next_round):
    t = GameStateTracker()
    t.update(_live_rack(1, active_femme_tricks=["Hangover"]))
    t.update(FrameReading("TrickPhase", detected_cards=_fan("TwoHand")))
    pause = t.update(FrameReading("Menu", coins=66, lives=3, hand_limit=7))
    assert pause.withdraw and not pause.ready_to_publish and sum(pause.state["active_hand"]) == 1
    t.update(FrameReading("PickGlass"))
    rack = _live_rack(1)
    rack.round_num = next_round
    rack.turn = None
    assert t.update(rack).withdraw
    rack.turn = 1
    o = t.update(rack)
    assert o.ready_to_publish and o.state["round"] == next_round and o.state["turn"] == 1
    assert not any(o.state["active_hand"]) and not any(o.state["bad_buzz_by_turn"]) and not o.state["femme_drink_counter"]
    t.update(FrameReading("TrickPhase", detected_cards=_fan("TwoHand")))
    rest = t.update(FrameReading("Menu", nonbattle_menu=True))
    assert rest.withdraw and not any(rest.state["active_hand"]) and rest.state["lives"] == 3 and rest.state["coins"] == 66


def test_partial_rule_does_not_fake_rack_change(monkeypatch):
    from assist_vision import perception as p
    from assist_vision.ocr import OcrLine

    t = GameStateTracker()
    rules = ["Hangover", "Triple"]
    t.update(FrameReading("FemmeTrickDecision", turn=13, proposed_femme_tricks=rules))
    vision = p.FramePerception(use_apple_vision=False, enable_card_matcher=False, enable_bottle_classifier=False)
    frame = np.full((1080, 1920, 3), 30, np.uint8)
    monkeypatch.setattr(vision, "_classify_phase", lambda f: ("BottleDecision", "", ""))
    monkeypatch.setattr(vision, "_read_hud_batch", lambda *a, **k: (ScoreboardReading(), 100, 0, 13, 3, 33))
    monkeypatch.setattr(vision, "_read_coin_cell", lambda *a: None)
    monkeypatch.setattr(vision, "_read_active_femme_tricks", lambda *a, **k: ["Hangover"])
    monkeypatch.setattr(p, "read_abv_slots", lambda *a, **k: [(str(v), v) for v in (15, 15, 3)])
    reading = vision.analyze(frame, rack_hint=t.rack_hint)
    assert reading.bottles_checksum_ok and not reading.rack_hidden
    assert t.update(reading).state["active_femme_tricks"] == rules
    partial = vision.analyze(frame)
    assert not partial.bottles_checksum_ok and not partial.rack_hidden
    t.update(partial)
    assert t.update(reading).state["rerolls_this_phase"] == 0
    monkeypatch.setattr(p, "_has_neon_ribbon", lambda crop: True)
    monkeypatch.setattr(vision.ocr, "read_japanese", lambda *a, **k: [OcrLine("トリプル", 1, 0, 0, 5, 5)])
    assert not vision._read_proposed_femme_tricks(frame)


@pytest.mark.parametrize("abv", [1, 5, 9])
def test_astaquila_same_abv_template(abv):
    from assist_vision.bottles import BottleClassifier
    from assist_vision.rois import BOTTLE_BODY_ROIS

    classifier = BottleClassifier()
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for name in ("Astaquila", {1: "Hellmoth", 5: "Hellquila", 9: "HellSpirytus"}[abv]):
        BOTTLE_BODY_ROIS[0].crop(frame)[18:-18, 10:-10] = cv2.resize(classifier._templates[name], (102, 228))
        assert classifier.classify_slot(frame, 0, abv, astaquila_active=True, astaquila_abv=abv).kind == name


@pytest.mark.parametrize("limit", range(3, 9))
def test_hand_limit_and_hidden_discard_mark(limit):
    t = GameStateTracker()
    t.update(FrameReading("Menu", hand_limit=limit))
    cards = _fan(*(["Check"] * limit + ["TwoHand"]))
    fan = FrameReading("DiscardExcess", discard_selected=0, discard_required=1, detected_cards=cards)
    o = t.update(fan)
    assert o.ready_to_publish and sum(o.state["active_hand"]) == limit + 1
    fan.discard_selected = 1
    fan.hovered_card = "Check"  # focus already moved
    fan.detected_cards = cards[:-1]
    t.update(fan)
    s = t.update(_live_rack(2)).state
    assert sum(s["active_hand"]) == s["active_hand"][0] == limit


def test_discard_cap_estimate_can_grow_until_menu_confirms_it():
    t = GameStateTracker()
    fan = FrameReading("DiscardExcess", discard_selected=0, discard_required=1,
                       detected_cards=_fan(*(["Check"] * 5)))
    for n in (5, 8, 9):
        fan.detected_cards = _fan(*(["Check"] * n))
        out = t.update(fan)
        assert out.ready_to_publish and sum(out.state["active_hand"]) == n
        assert t.hand_limit is None  # No hard cap on the next recognition pass.
    t.update(FrameReading("Menu", hand_limit=7))
    assert t.hand_limit == 7 and t.update(fan).withdraw
    fan.detected_cards.pop()
    assert t.update(fan).ready_to_publish


def test_hangover_after_discard_does_not_hide_doping_consumption():
    t = GameStateTracker()
    names = ["Breakthrough", "Blessing", "Check", "HeavenHell", "TwoHand", "Doping"]
    t.update(FrameReading("DiscardExcess", discard_selected=0, discard_required=1,
                          detected_cards=_fan(*names, "TwoHand", "PukeyKiss")))
    t.update(_live_rack(13, active_femme_tricks=["Hangover", "Triple"]))
    weak = DetectedCard("BellOfConfusion", 0.76, 1274, 820, False)
    s = t.update(FrameReading("HandView", detected_cards=[*_fan(*names), weak])).state
    assert sum(s["active_hand"]) == 6 and not s["active_hand"][TRICK_INDEX["BellOfConfusion"]]
    t.update(FrameReading("TrickPhase", detected_cards=_fan(*names), hovered_card="Doping", hovered_card_lv=3))
    t.update(FrameReading("Transition"))
    s = t.update(FrameReading("TrickPhase", detected_cards=_fan(*names[:-1]), hovered_card="Breakthrough")).state
    assert s["tricks_used_this_turn"] == 1 and s["doping_pending_by_lv"] == [0, 0, 1, 0]
    names.remove("Check")
    s = t.update(FrameReading("TrickPhase", detected_cards=_fan(*names[:-1]), hovered_card="Breakthrough",
                              glass_slots=[("?", None), ("15", 15), ("?", None)])).state
    assert s["tricks_used_this_turn"] == 2
    t.update(FrameReading("PickGlass"))
    fan = FrameReading("DiscardExcess", discard_selected=0, discard_required=1,
                       detected_cards=_fan(*names[:-1], "HeavenHell", "Check"))
    assert t.update(fan).state["livers_by_turn_lv"][1] == [0, 0, 1, 0]
    assert t.rack_hint is None
    fan.discard_selected, fan.hovered_card, fan.hovered_card_lv = 1, "DevilLiver", 3
    t.update(fan)
    assert not any(t.update(_live_rack(14)).state["livers_by_turn_lv"][1])


def test_discard_exact_liver_level_and_check_inventory():
    t = GameStateTracker()
    t.update(_live_rack(1))
    for lv in (1, 4):
        t.update(FrameReading("TrickPhase", detected_cards=_fan("Doping", "Check"), hovered_card="Doping", hovered_card_lv=lv))
        t.update(FrameReading("Animation"))
        t.update(FrameReading("TrickPhase", detected_cards=_fan("Check")))
    t.update(FrameReading("PickGlass"))
    fan = FrameReading("DiscardExcess", discard_required=1, discard_selected=0, detected_cards=_fan("Check", "TwoHand"))
    assert t.update(fan).state["livers_by_turn_lv"][1] == [1, 0, 0, 1]
    fan.discard_selected, fan.hovered_card, fan.hovered_card_lv = 1, "DevilLiver", 4
    t.update(fan)
    assert t.update(_live_rack(2)).state["livers_by_turn_lv"][1] == [1, 0, 0, 0]
    fan = FrameReading("DiscardExcess", discard_required=2, discard_selected=0,
                       detected_cards=_fan("Check", "TwoHand", "CoolOff", "Doping", "Doping"))
    t.update(fan)
    fan.hovered_card = "TwoHand"
    for i in [1, 2]:
        fan.discard_selected = i
        t.update(fan)
    assert len(t._discard_selection) == 1
    fan.discard_marks = [370]
    t.update(fan)
    s = t.update(_live_rack(3)).state
    assert not s["active_hand"][0] and not s["active_hand"][1]


def test_local_digit_changes_invalidate_all_numeric_caches(monkeypatch):
    from assist_vision import rois
    from assist_vision.perception import FramePerception

    p = FramePerception(use_apple_vision=False, enable_card_matcher=False, enable_bottle_classifier=False)
    values = dict(FA=["3"], PA=["4"], FB=["252"], PB=["55"], CN=["853"], RC=["40"], TR=["Round 3 TURN 5"], BP=["16"])
    monkeypatch.setattr(p.ocr, "read_english_batch", lambda crops: values)
    frame = np.full((1080, 1920, 3), 40, np.uint8)
    def batch():
        return p._read_hud_batch(frame, include_reroll=True, include_coins=True, include_turn=True, include_base_pts=True)
    assert batch()[1:] == (853, 40, 5, 3, 16)
    for roi, key, new, idx in [(rois.ROI_COINS, "CN", "653", 1), (rois.ROI_BTN_LEFT_COST, "RC", "80", 2),
                               (rois.ROI_TURN_ROUND, "TR", "Round 3 TURN 6", 3), (rois.ROI_CHALLENGE_BASE_PTS, "BP", "18", 5)]:
        roi.crop(frame)[20:26, -30:-26] = 250
        values[key] = [new]
        assert batch()[idx] == int(new.split()[-1])
    for key, before, after in [("discard", 160, 180), ("tax", 853, 653), ("bonus", 16, 18)]:
        crop = np.zeros((100, 260, 3), np.uint8)
        values["CN"] = [str(before)]
        assert p._read_coin_cell(key, crop) == before
        crop[40:46, 110:114] = 255
        values["CN"] = [str(after)]
        assert p._read_coin_cell(key, crop) == after


@pytest.mark.parametrize("coin_flip", [False, True])
def test_triple_blessing_on_checked_glass(coin_flip):
    t = GameStateTracker()
    t.update(FrameReading("BottleDecision", turn=13, active_femme_tricks=["Triple"],
                          bottle_abvs=[3, 15, 15], bottles_checksum_ok=True))
    def reveal(v):
        return t.update(FrameReading("TrickPhase", glass_slots=[(str(v), v), ("?", None), ("?", None)])).state["glasses"][0]
    assert reveal(3)["current_revealed"] == "Belphemide"
    if coin_flip:
        t.update(FrameReading("HeavenHellAnim"))
    g = reveal(9)
    assert g["current_revealed"] == ("HellSpirytus" if coin_flip else "Belphemide")
    assert g["blessing_mult"] == (1 if coin_flip else 3) and g["publicly_revealed"] == coin_flip


def test_onnx_card_detector_matches_synthetic_hands_and_brightness() -> None:
    from collections import Counter

    from assist_vision.cards import (
        CARD_DETECTOR_NAMES,
        OnnxCardDetector,
        create_card_detector,
        default_card_detector_onnx_path,
    )
    from assist_vision.perception import FramePerception
    from training.vision import CARD_CLASS_NAMES
    from training.vision.synth import (
        SynthAssets,
        _build_card_sprite,
        _load_templates,
        generate_synthetic_sample,
    )

    assert CARD_CLASS_NAMES == CARD_DETECTOR_NAMES
    onnx_path = default_card_detector_onnx_path()
    if not onnx_path.is_file():
        pytest.skip("card_detector.onnx not built yet")

    det = create_card_detector("onnx", model_path=onnx_path)
    assert isinstance(det, OnnxCardDetector)

    tpls = _load_templates(Path("assist_vision/data/card_templates.npz"))
    rng = np.random.default_rng(2027)
    exact = 0
    total = 20
    for _ in range(total):
        img, labels, _ = generate_synthetic_sample(tpls, rng, [])
        preds = det.detect_cards(img, roi_origin=(0, 580))
        assert [c.cx for c in preds] == sorted(c.cx for c in preds)
        gt_counts = Counter(CARD_DETECTOR_NAMES[cid] for cid, *_ in labels)
        pred_counts = Counter(c.name for c in preds)
        if gt_counts == pred_counts:
            exact += 1
    assert exact >= int(total * 0.90), f"expected >=90% exact hand match, got {exact}/{total}"

    # Verify per-class brightness thresholds distinguish enabled dark cards (Check/Doping)
    # from dimmed bright cards (HeavenHell/ResettingShot) and passive cards (DevilLiver/BadBuzz).
    canvas = np.full((500, 1920, 3), 20, dtype=np.uint8)
    empty_assets = SynthAssets([], [], None, None, [])
    for idx, (cname, scale) in enumerate([
        ("Check", 1.0),
        ("Doping", 1.0),
        ("HeavenHell", 0.45),
        ("ResettingShot", 0.45),
        ("DevilLiver", 1.0),
        ("BadBuzz", 0.45),
    ]):
        sprite, _, _ = _build_card_sprite(tpls[cname], 1.0, rng, empty_assets, dim_factor=scale)
        sh, sw = sprite.shape[:2]
        x0 = 120 + idx * 280
        y0 = 80
        canvas[y0:y0 + sh, x0:x0 + sw] = sprite
    bright_preds = {c.name: c.bright for c in det.detect_cards(canvas, roi_origin=(0, 580))}
    assert bright_preds.get("Check") is True
    assert bright_preds.get("Doping") is True
    assert bright_preds.get("HeavenHell") is False
    assert bright_preds.get("ResettingShot") is False
    assert bright_preds.get("DevilLiver") is True
    assert bright_preds.get("BadBuzz") is False

    # Verify FramePerception can instantiate and run OnnxCardDetector cleanly
    fp = FramePerception(use_apple_vision=False, enable_bottle_classifier=False, card_detector="onnx")
    assert isinstance(fp.cards, OnnxCardDetector)
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert fp._detect_hand_cards_cached(blank) == []


def test_breakthrough_trick_target_enters_smash_glass_and_supports_back_cancel() -> None:
    t = GameStateTracker()
    t.update(_live_rack(4, coins=844, active_femme_tricks=["TrickTax"],
                        scoreboard=ScoreboardReading(35, 252, 38, 57)))
    cards = _fan("Breakthrough", "HeavenHell", "ResettingShot", "Check")
    trick = FrameReading(
        "TrickPhase",
        detected_cards=cards,
        hovered_card="Breakthrough",
        hovered_card_lv=4,
        glass_slots=[("?", None), ("?", None), ("?", None)],
    )
    before = t.update(trick).state
    assert before["phase"] == "TrickPhase"
    assert before["active_hand"][TRICK_INDEX["Breakthrough"]] == 1

    # Camera zoom transition frame between click and TrickTarget must preserve hover intent.
    t.update(FrameReading("Transition"))
    smash1 = t.update(FrameReading("TrickTarget", glass_slots=[("?", None), ("?", None), ("?", None)])).state
    assert smash1["phase"] == "SmashGlass"
    assert smash1["active_hand"][TRICK_INDEX["Breakthrough"]] == 0
    assert smash1["tricks_used_this_turn"] == 1
    assert smash1["coins"] == 744
    _, mask, _ = encode_public_state(smash1, preset="stage3_full_battle")
    assert mask.sum() == 3  # Smash G1 / G2 / G3

    # Staying on TrickTarget for multiple frames stays in SmashGlass (no false turn advance!).
    smash2 = t.update(FrameReading("TrickTarget", glass_slots=[("?", None), ("?", None), ("?", None)])).state
    assert smash2["phase"] == "SmashGlass" and smash2["turn"] == 4

    # Pressing Back returns to TrickPhase and restores Breakthrough + coins + tricks_used_this_turn.
    cancelled = t.update(trick).state
    assert cancelled["phase"] == "TrickPhase" and cancelled["turn"] == 4
    assert cancelled["active_hand"][TRICK_INDEX["Breakthrough"]] == 1
    assert cancelled["tricks_used_this_turn"] == 0
    assert cancelled["coins"] == 844

    # Re-selecting Breakthrough -> TrickTarget -> hammer Animation -> DiscardExcess publishes immediately
    # even without DrinkResult (Breakthrough skips the player's drink so no player bottle appears).
    smash3 = t.update(FrameReading("TrickTarget", glass_slots=[("?", None), ("?", None), ("?", None)])).state
    assert smash3["phase"] == "SmashGlass"
    t.update(FrameReading("Animation", animation_card="Breakthrough"))
    discard = t.update(
        FrameReading(
            "DiscardExcess",
            discard_selected=0,
            discard_required=1,
            coins=744,
            detected_cards=_fan("HeavenHell", "ResettingShot", "HeavenHell", "HeavenHell", "Check", "Check", "Check", "Check"),
        )
    )
    assert discard.valid and discard.ready_to_publish and not discard.withdraw
    assert discard.state["phase"] == "DiscardExcess" and discard.state["discard_required"] == 1
    next_turn = t.update(_live_rack(5, coins=744)).state
    assert next_turn["turn"] == 5 and next_turn["phase"] == "BottleDecision"
    assert next_turn["active_hand"][TRICK_INDEX["Breakthrough"]] == 0


def test_discard_excess_recovers_after_skipped_drink_result_and_adopts_candidate_scores() -> None:
    t = GameStateTracker()
    t.update(_live_rack(8, scoreboard=ScoreboardReading(35, 252, 38, 57)))
    t.update(FrameReading("PickGlass"))
    # User clicks past DrinkResult after only 1 sample (< 0.3s) and lands on DiscardExcess.
    cand = ScoreboardReading(40, 252, 41, 57)
    assert t.update(FrameReading("DrinkResult", ts_sec=1.0, scoreboard=cand)).withdraw
    fan = FrameReading(
        "DiscardExcess",
        discard_selected=0,
        discard_required=2,
        coins=889,
        detected_cards=_fan("HeavenHell", "ResettingShot", "HeavenHell", "HeavenHell", "Check", "Check", "BellOfConfusion"),
    )
    # First two frames still respect the brief wait; by the 3rd steady frame it adopts `cand` and publishes.
    assert t.update(fan).withdraw
    assert t.update(fan).withdraw
    out = t.update(fan)
    assert out.valid and out.ready_to_publish and not out.withdraw
    assert out.state["phase"] == "DiscardExcess"
    assert out.state["discard_required"] == 2
    assert (out.state["player_intox"], out.state["femme_intox"]) == (41, 40)


def test_resetting_shot_without_animation_frame_replaces_hand_even_with_tooltip() -> None:
    t = GameStateTracker()
    t.update(_live_rack(19, coins=1024, scoreboard=ScoreboardReading(62, 252, 16, 57)))
    old_cards = _fan("Check", "TwoHand", "TwoHand", "Blessing", "Blessing", "HeavenHell", "ResettingShot")
    t.update(FrameReading("TrickPhase", detected_cards=old_cards, hovered_card="ResettingShot", hovered_card_lv=4))

    # Even if animation is missed (only an Other frame or direct hover on new hand),
    # merging old + new would exceed hand limit, so tracker must replace instead of bloating to 13 cards.
    new_cards = _fan("Doping", "PukeyKiss", "PukeyKiss", "CoolOff", "BellOfConfusion", "Doping", "Breakthrough")
    t.update(FrameReading("Other"))
    after = t.update(FrameReading("TrickPhase", detected_cards=new_cards, hovered_card="Doping", hovered_card_lv=1)).state
    assert sum(after["active_hand"]) == 7
    assert after["active_hand"][TRICK_INDEX["Check"]] == 0
    assert after["active_hand"][TRICK_INDEX["Doping"]] == 2
    assert after["active_hand"][TRICK_INDEX["PukeyKiss"]] == 2
    assert after["tricks_used_this_turn"] == 1

    # Also verify no permanent merge even when Other is skipped completely (direct hovered new hand).
    t2 = GameStateTracker()
    t2.update(_live_rack(19, coins=1024, scoreboard=ScoreboardReading(62, 252, 16, 57)))
    t2.update(FrameReading("TrickPhase", detected_cards=old_cards, hovered_card="Check", hovered_card_lv=1))
    after2 = t2.update(FrameReading("TrickPhase", detected_cards=new_cards, hovered_card="Doping", hovered_card_lv=1)).state
    assert sum(after2["active_hand"]) == 7
    assert after2["active_hand"][TRICK_INDEX["Check"]] == 0


def test_discard_liver_and_doping_applies_even_with_liver_level_mismatch_and_neighbor_mark() -> None:
    t = GameStateTracker()
    t.update(_live_rack(19))
    # Doping Lv.2 recorded in tracker (e.g. from prior turn), resulting in 1 Lv.2 DevilLiver.
    t.update(FrameReading("TrickPhase", detected_cards=_fan("Doping", "CoolOff"), hovered_card="Doping", hovered_card_lv=2))
    t.update(FrameReading("Animation"))
    t.update(FrameReading("TrickPhase", detected_cards=_fan("CoolOff")))
    t.update(FrameReading("PickGlass"))

    cards = _fan("CoolOff", "BellOfConfusion", "BellOfConfusion", "Breakthrough", "Doping", "Doping", "PukeyKiss", "PukeyKiss")
    fan = FrameReading("DiscardExcess", discard_required=2, discard_selected=0, coins=959, detected_cards=cards)
    t.update(fan)
    assert t.last_valid_state["livers_by_turn_lv"][1] == [0, 1, 0, 0]

    # 1. Select DevilLiver while tooltip OCR reports mismatched Lv.4 and a check mark falls near neighbor.
    fan.discard_selected = 1
    fan.hovered_card = "DevilLiver"
    fan.hovered_card_lv = 4
    fan.discard_marks = [cards[-1].cx + 100]
    t.update(fan)

    # 2. Select Doping next (ONNX keeps detecting the dimmed Doping so `missing` is empty).
    fan.discard_selected = 2
    fan.hovered_card = "Doping"
    fan.hovered_card_lv = 1
    fan.discard_marks = [cards[-1].cx + 100, cards[4].cx + 85]
    t.update(fan)

    # Transition to Turn 20 BottleDecision must deduct BOTH DevilLiver and 1 Doping!
    after = t.update(_live_rack(20, coins=999)).state
    assert after["livers_by_turn_lv"] == [[0, 0, 0, 0], [0, 0, 0, 0]]
    assert after["active_hand"][TRICK_INDEX["Doping"]] == 1
    assert sum(after["active_hand"]) == 7


def test_femme_trick_proposal_recovers_skipped_drink_result_scores() -> None:
    t = GameStateTracker()
    t.update(_live_rack(6, scoreboard=ScoreboardReading(35, 252, 38, 57)))
    t.update(FrameReading("PickGlass"))
    cand = ScoreboardReading(40, 252, 43, 57)
    assert t.update(FrameReading("DrinkResult", ts_sec=1.0, scoreboard=cand)).withdraw
    # 2-trick FemmeTrickDecision hides the scoreboard completely.
    ft = FrameReading("FemmeTrickDecision", proposed_femme_tricks=["Double", "TrickTax"], coins=500)
    assert t.update(ft).withdraw
    assert t.update(ft).withdraw
    assert t.update(ft).withdraw
    out = t.update(ft)
    assert out.valid and out.ready_to_publish and not out.withdraw
    assert out.state["phase"] == "FemmeTrickDecision"
    assert (out.state["player_intox"], out.state["femme_intox"]) == (43, 40)


def test_partial_discard_fan_and_hover_misclassification_do_not_wipe_hand() -> None:
    t = GameStateTracker()
    t.update(_live_rack(3))
    t.update(FrameReading("PickGlass"))
    # Partial hovered DiscardExcess fan (5 visible cards with tooltip) must not poison `_inferred_hand_limit`.
    t.update(
        FrameReading(
            "DiscardExcess",
            discard_selected=0,
            discard_required=1,
            hovered_card="Check",
            detected_cards=_fan("Check", "TwoHand", "CoolOff", "Blessing", "Doping"),
        )
    )
    assert t._inferred_hand_limit == 0
    # Unobstructed fan on next frame expands freely to 8 cards.
    full8 = _fan("Check", "TwoHand", "CoolOff", "Blessing", "Doping", "Breakthrough", "HeavenHell", "PukeyKiss")
    s_disc = t.update(
        FrameReading("DiscardExcess", discard_selected=0, discard_required=1, detected_cards=full8)
    ).state
    assert sum(s_disc["active_hand"]) == 8

    # In TrickPhase with a full 8-card hand (no ResettingShot), hovering with a 1-card misclassification
    # must NOT wipe tooltip-hidden cards or bloat hand above 8.
    t.update(_live_rack(4))
    s_before = t.update(FrameReading("TrickPhase", detected_cards=full8)).state
    assert sum(s_before["active_hand"]) == 8
    partial_misread = _fan("Check", "TwoHand", "CoolOff", "BellOfConfusion")
    s_hover = t.update(
        FrameReading("TrickPhase", detected_cards=partial_misread, hovered_card="Check")
    ).state
    assert s_hover["active_hand"] == s_before["active_hand"]


def test_deselect_mismatched_devil_liver_keeps_other_discard_selections() -> None:
    t = GameStateTracker()
    t.update(_live_rack(10))
    t.update(FrameReading("TrickPhase", detected_cards=_fan("Doping", "CoolOff"), hovered_card="Doping", hovered_card_lv=2))
    t.update(FrameReading("Animation"))
    t.update(FrameReading("TrickPhase", detected_cards=_fan("CoolOff")))
    t.update(FrameReading("PickGlass"))
    cards = _fan("CoolOff", "Check", "Blessing", "Breakthrough", "Doping", "Doping", "PukeyKiss", "TwoHand")
    fan = FrameReading("DiscardExcess", discard_required=2, discard_selected=0, coins=500, detected_cards=cards)
    t.update(fan)

    # Select Doping, then DevilLiver (OCR says Lv.4 while inventory holds Lv.2 -> fallback).
    fan.discard_selected, fan.hovered_card, fan.hovered_card_lv = 1, "Doping", 1
    t.update(fan)
    fan.discard_selected, fan.hovered_card, fan.hovered_card_lv = 2, "DevilLiver", 4
    t.update(fan)
    assert len(t._discard_selection) == 2

    # Deselect DevilLiver (still Lv.4 OCR): only DevilLiver is removed; Doping stays selected!
    fan.discard_selected, fan.hovered_card, fan.hovered_card_lv = 1, "DevilLiver", 4
    t.update(fan)
    assert t._discard_selection == [("Doping", None)]

    # Select Check as 2nd discard and confirm transition -> DevilLiver remains, Doping & Check deducted.
    fan.discard_selected, fan.hovered_card, fan.hovered_card_lv = 2, "Check", 1
    t.update(fan)
    after = t.update(_live_rack(11, coins=540)).state
    assert after["livers_by_turn_lv"][1] == [0, 1, 0, 0]
    assert after["active_hand"][TRICK_INDEX["Doping"]] == 1
    assert after["active_hand"][TRICK_INDEX["Check"]] == 0


def test_smash_glass_unbadged_animation_and_accidental_blessing_click() -> None:
    t = GameStateTracker()
    t.update(_live_rack(4, coins=800, bottle_kinds=["Hellquila", "Hellquila", "Belphemide"]))
    cards = _fan("Breakthrough", "Blessing", "Check", "CoolOff")
    t.update(FrameReading("TrickPhase", detected_cards=cards, hovered_card="Breakthrough", hovered_card_lv=4))

    # 1. Unbadged Animation between TrickPhase and TrickTarget still enters SmashGlass via _animation_focus.
    t.update(FrameReading("Animation"))
    smash = t.update(FrameReading("TrickTarget", glass_slots=[("?", None), ("?", None), ("?", None)])).state
    assert smash["phase"] == "SmashGlass"

    # 2. If user actually clicked Blessing with mouse while focus sat on Breakthrough,
    # returning to TrickPhase with Blessing consumed and G1 showing +10 reconciles Blessing cleanly.
    after_bless = t.update(
        FrameReading(
            "TrickPhase",
            detected_cards=_fan("Breakthrough", "Check", "CoolOff"),
            glass_slots=[("10", 10), ("?", None), ("?", None)],
        )
    ).state
    assert after_bless["phase"] == "TrickPhase" and after_bless["turn"] == 4
    assert after_bless["active_hand"][TRICK_INDEX["Breakthrough"]] == 1
    assert after_bless["active_hand"][TRICK_INDEX["Blessing"]] == 0
    assert after_bless["tricks_used_this_turn"] == 1
    assert after_bless["glasses"][0]["blessing_mult"] == 2

    # 3. Re-enter SmashGlass and confirm via unbadged Animation -> next TrickPhase advances turn.
    t.update(FrameReading("TrickPhase", detected_cards=_fan("Breakthrough", "Check", "CoolOff"),
                          hovered_card="Breakthrough", hovered_card_lv=4))
    assert t.update(FrameReading("TrickTarget")).state["phase"] == "SmashGlass"
    t.update(FrameReading("Animation"))
    next_turn = t.update(FrameReading("TrickPhase", detected_cards=_fan("Check", "CoolOff"))).state
    assert next_turn["turn"] == 5 and next_turn["phase"] == "TrickPhase"
    assert next_turn["active_hand"][TRICK_INDEX["Breakthrough"]] == 0


def test_hf_card_detector_resolution_order_and_download_fallback(monkeypatch, tmp_path: Path) -> None:
    from assist_vision import hub

    # 1. Explicit model_path wins without touching local data or HF.
    explicit = tmp_path / "custom.onnx"
    assert hub.resolve_card_detector_onnx_path(explicit) == explicit

    # 2. Env var SHOTTRICK_CARD_DETECTOR_PATH overrides local & HF.
    env_model = tmp_path / "env.onnx"
    monkeypatch.setenv("SHOTTRICK_CARD_DETECTOR_PATH", str(env_model))
    assert hub.resolve_card_detector_onnx_path() == env_model
    monkeypatch.delenv("SHOTTRICK_CARD_DETECTOR_PATH")

    # 3. Existing local assist_vision/data/card_detector.onnx is preferred without HF calls.
    local_fake = tmp_path / "local_card_detector.onnx"
    local_fake.write_bytes(b"onnx")
    monkeypatch.setattr(hub, "_local_card_detector_path", lambda: local_fake)
    called: list[str] = []
    monkeypatch.setattr(hub, "download_hf_file", lambda fn, **kw: called.append(fn) or (tmp_path / fn))
    assert hub.resolve_card_detector_onnx_path() == local_fake
    assert called == []

    # 4. When local file is absent and download=True, fetches ONNX + sibling meta.json from HF.
    missing = tmp_path / "missing.onnx"
    monkeypatch.setattr(hub, "_local_card_detector_path", lambda: missing)
    assert hub.resolve_card_detector_onnx_path(download=False) == missing
    fetched = hub.resolve_card_detector_onnx_path(download=True, repo_id="shottrick/card-detector")
    assert fetched == tmp_path / hub.CARD_DETECTOR_HF_FILENAME
    assert called == [hub.CARD_DETECTOR_HF_FILENAME, hub.CARD_DETECTOR_META_HF_FILENAME]


def test_tracker_syncs_detected_passive_cards_without_hover() -> None:
    t = GameStateTracker()
    t.update(_live_rack(5))
    # Mid-battle attach where BadBuzz and DevilLiver are detected directly by 12-class YOLO without hovering.
    fan = _fan("Check", "TwoHand", "BadBuzz", "DevilLiver")
    s = t.update(FrameReading("TrickPhase", detected_cards=fan)).state
    assert sum(s["active_hand"]) == 2
    assert sum(s["bad_buzz_by_turn"]) == 1
    assert sum(sum(r) for r in s["livers_by_turn_lv"]) == 1

    # In DiscardExcess, red check mark directly above DevilLiver matches DevilLiver even without hover!
    t.update(FrameReading("PickGlass"))
    disc_cards = _fan("Check", "TwoHand", "CoolOff", "Blessing", "BadBuzz", "DevilLiver", "Doping", "Breakthrough")
    disc = FrameReading("DiscardExcess", discard_required=1, discard_selected=0, coins=415, detected_cards=disc_cards)
    t.update(disc)
    liver_cx = next(c.cx for c in disc_cards if c.name == "DevilLiver")
    disc.discard_selected = 1
    disc.discard_marks = [liver_cx + 95]
    t.update(disc)
    assert t._discard_selection == [("DevilLiver", 1)]
    after = t.update(_live_rack(6, coins=435)).state
    assert sum(sum(r) for r in after["livers_by_turn_lv"]) == 0
    assert sum(after["bad_buzz_by_turn"]) == 1



