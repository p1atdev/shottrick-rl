"""Single-frame screen perception for PGST (`1920x1080` normalized BGR -> `FrameReading`)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from assist_vision.bottles import BottleClassifier
from assist_vision.cards import (
    ACTIVE_TRICK_NAMES,
    CardMatcher,
    DetectedCard,
    OnnxCardDetector,
    create_card_detector,
    parse_discard_quota,
    parse_femme_trick_name,
    parse_trick_tooltip,
)
from assist_vision.ocr import HybridOcr, is_zero_scoreboard_glyph, read_abv_slots
from assist_vision.rois import (
    BOTTLE_SLOT_XRANGES,
    PICK_GLASS_XRANGES,
    ROI_ACTIVE_FT_NORMAL,
    ROI_ACTIVE_FT_TRICK,
    ROI_BOTTLE_RACK_ABV,
    ROI_BTN_BOTTOM_PICK,
    ROI_BTN_LEFT_COST,
    ROI_BTN_RIGHT_HAND,
    ROI_BTN_SKIP_BACK,
    ROI_CENTER_FT_TITLE,
    ROI_CENTER_FT_TITLE_UPPER,
    ROI_CENTER_HEADER,
    ROI_CHALLENGE_BASE_PTS,
    ROI_CHALLENGE_BONUS,
    ROI_COIN_FLIP_CENTER,
    ROI_COINS,
    ROI_COINS_DISCARD,
    ROI_COINS_TRICK,
    ROI_DISCARD_BANNER,
    ROI_DISCARD_HAND_CARDS,
    ROI_HAND_CARDS,
    ROI_PICK_GLASS_ABV,
    ROI_SCOREBOARD_CYAN_GAUGE,
    ROI_SCOREBOARD_NORMAL,
    ROI_SCOREBOARD_ZOOM,
    ROI_TABLE_BACK,
    ROI_TABLE_GLASS_ABV,
    ROI_TOOLTIP_TITLE,
    ROI_TOP_MENU_TITLE,
    ROI_TRICK_GLASS_ABV,
    ROI_TURN_ROUND,
    ROI_WIDE_HAND_CARDS,
    TABLE_GLASS_XRANGES,
    TABLE_RACK_OFFSET,
    TRICK_GLASS_XRANGES,
    normalize_frame_to_1080p,
)


@dataclass
class ScoreboardReading:
    femme_intox: int | None = None
    femme_limit: int | None = None
    player_intox: int | None = None
    player_limit: int | None = None
    cyan_gauge_rows: int | None = None

    @property
    def femme_drink_counter_est(self) -> int | None:
        if self.cyan_gauge_rows is None:
            return None
        if self.cyan_gauge_rows <= 10:
            return 0
        if self.cyan_gauge_rows <= 39:  # ~25 rows after one drink, ~53 after two
            return 1
        return 2


@dataclass
class FrameReading:
    """Structured perception output for one normalized `1920x1080` frame."""

    screen_type: str
    ts_sec: float = 0.0
    right_btn_text: str = ""
    pick_btn_text: str = ""

    turn: int | None = None
    round_num: int | None = None
    coins: int | None = None
    reroll_cost: int | None = None
    scoreboard: ScoreboardReading = field(default_factory=ScoreboardReading)

    proposed_femme_tricks: list[str] = field(default_factory=list)
    active_femme_tricks: list[str] = field(default_factory=list)

    bottle_abvs: list[int | None] = field(default_factory=list)
    bottle_kinds: list[str] = field(default_factory=list)
    bottle_scores: list[float] = field(default_factory=list)
    bottle_margins: list[float] = field(default_factory=list)
    challenge_base_pts: int | None = None
    challenge_bonus: int | None = None
    bottles_checksum_ok: bool = False

    glass_slots: list[tuple[str, int | None]] = field(default_factory=list)
    first_glass_pick: int | None = None

    detected_cards: list[DetectedCard] = field(default_factory=list)
    hovered_card: str | None = None
    hovered_card_lv: int | None = None
    discard_selected: int | None = None
    discard_required: int | None = None
    animation_card: str | None = None
    discard_marks: list[int] = field(default_factory=list)
    lives: int | None = None
    hovered_card_enabled: bool | None = None
    hand_limit: int | None = None
    nonbattle_menu: bool = False
    raw_bottle_abvs: tuple[int | None, ...] = ()
    rack_hidden: bool | None = None


def _animation_card(frame: np.ndarray) -> str | None:
    """Identify characteristic artwork while Skip is visible."""
    # The Kiss cut-in comes after choosing a glass. Its close-up has a
    # large patch of pink hair above the dark shirt and tie.
    if (cv2.countNonZero(cv2.inRange(frame[230:650, 520:1400], (100, 88, 161), (106, 95, 168))) > 18000
            and cv2.countNonZero(cv2.inRange(frame[600:890, 620:1300], (21, 19, 22), (25, 24, 27))) > 18000):
        return "PukeyKiss"
    # The bell also raises a white glove on the right. Its blue-grey metal
    # stays visible as it swings, even when the glove covers the entire palm ROI.
    b, g, r = cv2.split(frame[300:930, 600:1400].astype(np.int16))
    metal = (b-r >= 10) & (b-r < 40) & (g-r >= 5) & (g-r < 30) & (b > g) & (r > 53)
    if np.count_nonzero(metal) > 9000:
        return "BellOfConfusion"
    # Resetting Shot's barrel and dark wooden grip move together across
    # the centre. Check both before interpreting its glove as Two-Hand.
    centre = frame[190:650, 680:1310]
    if (cv2.countNonZero(cv2.inRange(centre, (40, 34, 36), (50, 44, 46))) > 6000
            and cv2.countNonZero(cv2.inRange(centre, (33, 32, 44), (37, 36, 49))) > 3000):
        return "ResettingShot"
    # The white glove holding the hammer crosses the lower centre. Two-Hand
    # instead raises an open palm on the far right, above the Back button.
    if (frame[650:890, 970:1260].min(axis=2) > 215).mean() > 0.3:
        return "Breakthrough"
    if (frame[710:860, 1420:1700].min(axis=2) > 215).mean() > 0.32:
        return "TwoHand"
    return None


def _discard_marks(frame: np.ndarray) -> list[int]:
    """Return x centres of the pink check marks above selected cards."""
    b, g, r = cv2.split(frame[535:835, 120:1480])
    pink = ((r > 190) & (g < 85) & (b < 135)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(pink)
    return sorted(120 + int(x + w // 2) for x, _, w, h, area in stats[1:]
                  if 38 <= w <= 115 and 30 <= h <= 90 and area >= 650)


def _has_pink_ribbon(bgr: np.ndarray, *, min_ratio: float = 0.025) -> bool:
    """Detect PGST's bright magenta/pink Femme Trick banner before paying for Japanese OCR."""
    if bgr.size == 0:
        return False
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    pink = (
        ((hsv[:, :, 0] >= 150) | (hsv[:, :, 0] <= 5))
        & (hsv[:, :, 1] >= 130)
        & (hsv[:, :, 2] >= 165)
    )
    return float(pink.mean()) >= min_ratio


def _has_neon_ribbon(bgr: np.ndarray, *, min_ratio: float = 0.25) -> bool:
    """Strict bright neon-magenta ribbon detector that ignores Femme's desaturated pink hair."""
    if bgr.size == 0:
        return False
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    neon = (
        ((hsv[:, :, 0] >= 158) | (hsv[:, :, 0] <= 3))
        & (hsv[:, :, 1] >= 155)
        & (hsv[:, :, 2] >= 175)
    )
    return float(neon.mean()) >= min_ratio


def _looks_like_heaven_hell_coin(frame: np.ndarray) -> bool:
    """Detect the big white-bordered circular skull/devil coin-flip overlay in center screen."""
    if frame[::8, ::8].mean() >= 33:
        return False  # Both faces dim the table; the drinking camera does not.
    crop = ROI_COIN_FLIP_CENTER.crop(frame)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # The devil face is almost entirely red against a dimmed scene. Even
    # edge-on, the coin spans most of the central horizontal strip.
    red = ((hsv[:, :, 0] < 10) | (hsv[:, :, 0] > 172)) & (hsv[:, :, 1] > 145) & (hsv[:, :, 2] > 125)
    if red.mean() > 0.04 and red[110:150].mean() > 0.15:
        return True
    bright_white = (hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 220)
    ratio = float(bright_white.mean())
    if not (0.14 <= ratio <= 0.55):
        return False
    # Check circular white rim near mid-radius vs corners being darker.
    corners = np.concatenate(
        [
            bright_white[:30, :30].ravel(),
            bright_white[:30, -30:].ravel(),
            bright_white[-30:, :30].ravel(),
            bright_white[-30:, -30:].ravel(),
        ]
    )
    return float(corners.mean()) < 0.05


def _parse_int_from_text(text: str, *, signed: bool = False) -> int | None:
    cleaned = (
        text.replace("O", "0")
        .replace("o", "0")
        .replace("I", "1")
        .replace("l", "1")
        .replace("|", "1")
        .replace("−", "-")
        .replace("ー", "-")
    )
    pattern = r"-?\d+" if signed else r"\d+"
    m = re.search(pattern, cleaned)
    return int(m.group(0)) if m else None


def _thumb_gray(bgr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _mad_u8(a: np.ndarray | None, b: np.ndarray) -> float:
    if a is None or a.shape != b.shape:
        return 255.0
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def _max_thumb_mad(
    prev: list[np.ndarray] | None,
    cur: list[np.ndarray],
) -> float:
    """Return worst-case (max) per-crop/per-tile MAD so localized digit/icon edits are never diluted."""
    if prev is None or len(prev) != len(cur):
        return 255.0
    worst = 0.0
    for a, b in zip(prev, cur):
        d = _mad_u8(a, b)
        if d > worst:
            worst = d
    return worst


def _split_tiles(gray: np.ndarray, rows: int, cols: int) -> list[np.ndarray]:
    h, w = gray.shape[:2]
    tiles: list[np.ndarray] = []
    for r in range(rows):
        y1 = (r * h) // rows
        y2 = ((r + 1) * h) // rows
        for c in range(cols):
            x1 = (c * w) // cols
            x2 = ((c + 1) * w) // cols
            tiles.append(gray[y1:y2, x1:x2])
    return tiles


class FramePerception:
    """Extracts structured `FrameReading`s from raw or normalized PGST frames."""

    def __init__(
        self,
        *,
        use_apple_vision: bool = True,
        enable_card_matcher: bool = True,
        enable_bottle_classifier: bool = True,
        explicit_crop: tuple[int, int, int, int] | None = None,
        card_detector: str = "auto",
        card_model_path: str | None = None,
    ) -> None:
        self.ocr = HybridOcr(use_apple_vision=use_apple_vision)
        self.cards: CardMatcher | OnnxCardDetector | None = (
            create_card_detector(card_detector, model_path=card_model_path)
            if enable_card_matcher
            else None
        )
        self.bottles = BottleClassifier() if enable_bottle_classifier else None
        self.explicit_crop = explicit_crop

        # Lightweight per-crop/per-tile ROI-diff caches so steady-state frames skip redundant work
        # without diluting localized digit/card/menu transitions.
        self._prev_btn_thumbs: list[np.ndarray] | None = None
        self._prev_phase_result: tuple[str, str, str] | None = None
        self._prev_hand_key: tuple[bool, bool, bool, int | None] | None = None
        self._prev_hand_thumbs: list[np.ndarray] | None = None
        self._prev_detected_cards: list[DetectedCard] = []
        self._prev_hud_key: tuple[bool, bool, bool, bool, bool] | None = None
        self._prev_hud_thumbs: list[np.ndarray] | None = None
        self._prev_hud_result: tuple[
            ScoreboardReading, int | None, int | None, int | None, int | None, int | None
        ] | None = None
        self._coin_cache: dict[str, tuple[list[np.ndarray], int]] = {}
        self._discard_btn_widened: bool = False

    def reset_cache(self) -> None:
        """Clear inter-frame ROI caches (e.g. when re-attaching a window)."""
        self._prev_btn_thumbs = None
        self._prev_phase_result = None
        self._prev_hand_key = None
        self._prev_hand_thumbs = None
        self._prev_detected_cards = []
        self._prev_hud_key = None
        self._prev_hud_thumbs = None
        self._prev_hud_result = None
        self._coin_cache.clear()

    def _read_coin_cell(self, key: str, crop: np.ndarray) -> int | None:
        thumb = _split_tiles(_thumb_gray(crop, (48, 20)), 4, 8)
        cached = self._coin_cache.get(key)
        if cached is not None and _max_thumb_mad(cached[0], thumb) < 1.2:
            return cached[1]
        self._coin_cache.pop(key, None)
        batch = self.ocr.read_english_batch([("CN", crop)])
        for text in batch.get("CN", ()):
            value = _parse_int_from_text(text)
            if value is not None:
                self._coin_cache[key] = (thumb, value)
                return value
        return 0 if is_zero_scoreboard_glyph(crop) else None

    def _read_cell_int(self, cell_bgr: np.ndarray) -> int | None:
        lines = self.ocr.read_digits(cell_bgr, pad=14)
        for ln in lines:
            v = _parse_int_from_text(ln.text)
            if v is not None:
                return v
        if is_zero_scoreboard_glyph(cell_bgr):
            return 0
        return None

    def _read_cyan_gauge(self, frame: np.ndarray) -> int | None:
        gauge = ROI_SCOREBOARD_CYAN_GAUGE.crop(frame)
        hsv = cv2.cvtColor(gauge, cv2.COLOR_BGR2HSV)
        cyan = (
            (hsv[:, :, 0] >= 75)
            & (hsv[:, :, 0] <= 120)
            & (hsv[:, :, 1] >= 40)
            & (hsv[:, :, 2] >= 130)
        )
        # The raised hand on the confirm button covers the bottom of the
        # gauge. Its pale grey fingers are neither empty track nor cyan fill.
        foot = gauge[-35:-10, -11:-1]
        if ((np.ptp(foot, axis=2) < 32) & (foot.min(axis=2) > 80)).mean() > 0.3:
            return None
        return int((cyan.sum(axis=1) >= 4).sum())

    def _read_hud_batch(
        self,
        frame: np.ndarray,
        *,
        zoomed: bool = False,
        include_coins: bool = False,
        include_reroll: bool = False,
        include_turn: bool = False,
        include_base_pts: bool = False,
    ) -> tuple[ScoreboardReading, int | None, int | None, int | None, int | None, int | None]:
        """Read scoreboard + requested numeric HUD cells in ONE batched OCR call (with ROI caching)."""
        sb_crop = (ROI_SCOREBOARD_ZOOM if zoomed else ROI_SCOREBOARD_NORMAL).crop(frame)
        h, w = sb_crop.shape[:2]
        y_hdr = int(h * 0.19)
        y_mid = int(h * 0.62)
        if zoomed:
            x_mid = int(w * 0.50)
            gutter = max(4, int(w * 0.04))
            fi_x2 = fl_x2 = max(1, x_mid - gutter)
            p_x1 = min(w - 1, x_mid + gutter)
        else:
            # On the unzoomed board (x=1300..1525), large 3-digit FEMME intox (e.g. 240) spans
            # x~1313..1422 while YOU starts at x~1440. Keep generous margins on both halves
            # without clipping the 3rd FEMME digit or starving YOU's left padding.
            fi_x2 = int(w * 0.565)
            fl_x2 = int(w * 0.55)
            p_x1 = int(w * 0.54)

        fi_crop = sb_crop[y_hdr:y_mid, 0:fi_x2]
        pi_crop = sb_crop[y_hdr:y_mid, p_x1:w]
        fl_crop = sb_crop[y_mid:h, 0:fl_x2]
        pl_crop = sb_crop[y_mid:h, p_x1:w]

        # Use safe tags containing none of {I, L, O} so unstripped tags cannot collide with digit parsing.
        named_crops: list[tuple[str, np.ndarray]] = [
            ("FA", fi_crop),
            ("PA", pi_crop),
            ("FB", fl_crop),
            ("PB", pl_crop),
        ]
        thumbs: list[np.ndarray] = [
            _thumb_gray(fi_crop, (24, 20)),
            _thumb_gray(pi_crop, (24, 20)),
            _thumb_gray(fl_crop, (24, 20)),
            _thumb_gray(pl_crop, (24, 20)),
        ]

        c_crop: np.ndarray | None = None
        rc_crop: np.ndarray | None = None
        if include_coins:
            c_crop = ROI_COINS.crop(frame)
            named_crops.append(("CN", c_crop))
            thumbs.extend(_split_tiles(_thumb_gray(c_crop, (48, 20)), 4, 8))
        if include_reroll:
            rc_crop = ROI_BTN_LEFT_COST.crop(frame)
            # The button moves down and switches from black-on-pink to
            # pink-on-black under the cursor. Normalize both to white ink.
            b, g, r = cv2.split(rc_crop)
            pink = (r > 150) & (g < 110) & (b < 160)
            pink_fraction = pink.mean()
            if pink_fraction > 0.25:
                ink = rc_crop.max(axis=2) < 120
                # The raised button ends above the bottom of the ROI. Its
                # animated backdrop can otherwise look like a second glyph.
                ink[pink.mean(axis=1) < 0.15] = False
            elif pink_fraction > 0.005:
                ink = pink
            else:
                ink = None
            if ink is not None:
                rc_crop = cv2.cvtColor(ink.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
            named_crops.append(("RC", rc_crop))
            thumbs.extend(_split_tiles(_thumb_gray(rc_crop, (36, 30)), 5, 6))
        if include_turn:
            tr_crop = ROI_TURN_ROUND.crop(frame)
            named_crops.append(("TR", tr_crop))
            thumbs.extend(_split_tiles(_thumb_gray(tr_crop, (48, 24)), 4, 8))
        if include_base_pts:
            bp_full = ROI_CHALLENGE_BASE_PTS.crop(frame)
            # Strip left kanji label (`基準点：`) so en-US OCR only sees the numeric score on the right.
            bp_crop = bp_full[:, int(bp_full.shape[1] * 0.54) :]
            named_crops.append(("BP", bp_crop))
            thumbs.extend(_split_tiles(_thumb_gray(bp_crop, (36, 16)), 4, 6))

        hud_key = (zoomed, include_coins, include_reroll, include_turn, include_base_pts)
        if (
            self._prev_hud_key == hud_key
            and self._prev_hud_result is not None
            and _max_thumb_mad(self._prev_hud_thumbs, thumbs) < 1.2
        ):
            sb_cached, coins_c, rc_c, turn_c, round_c, bp_c = self._prev_hud_result
            sb_copy = ScoreboardReading(
                femme_intox=sb_cached.femme_intox,
                femme_limit=sb_cached.femme_limit,
                player_intox=sb_cached.player_intox,
                player_limit=sb_cached.player_limit,
                cyan_gauge_rows=None if zoomed else self._read_cyan_gauge(frame),
            )
            return sb_copy, coins_c, rc_c, turn_c, round_c, bp_c

        batch = self.ocr.read_english_batch(named_crops)

        def _first_int(tag: str, fallback_zero_cell: np.ndarray | None = None) -> int | None:
            for txt in batch.get(tag, ()):
                v = _parse_int_from_text(txt)
                if v is not None:
                    return v
            if fallback_zero_cell is not None and is_zero_scoreboard_glyph(fallback_zero_cell):
                return 0
            return None

        sb = ScoreboardReading(
            femme_intox=_first_int("FA", fi_crop),
            player_intox=_first_int("PA", pi_crop),
            femme_limit=_first_int("FB", fl_crop),
            player_limit=_first_int("PB", pl_crop),
            cyan_gauge_rows=None if zoomed else self._read_cyan_gauge(frame),
        )
        # With two zeroes at match start Vision can omit the entire limit
        # row from the composite even though both individual cells are clear.
        if not zoomed and sb.femme_intox is not None and sb.player_intox is not None:
            if sb.femme_limit is None:
                sb.femme_limit = self._read_cell_int(fl_crop)
            if sb.player_limit is None:
                sb.player_limit = self._read_cell_int(pl_crop)
        # Vision sometimes drops repeated digits (notably YOU 11) in the
        # composite image, even when the individual cell is legible.
        if not zoomed and sb.player_limit is not None and sb.femme_limit is not None:
            if sb.player_intox is None:
                sb.player_intox = self._read_cell_int(pi_crop)
            if sb.femme_intox is None:
                sb.femme_intox = self._read_cell_int(fi_crop)
        coins = _first_int("CN", c_crop) if include_coins else None
        reroll_cost = _first_int("RC", rc_crop) if include_reroll else None
        if include_reroll and is_zero_scoreboard_glyph(rc_crop):
            reroll_cost = 0
        base_pts: int | None = None
        if include_base_pts:
            bp_joined = " ".join(batch.get("BP", ())).replace("−", "-").replace("ー", "-")
            # Prefer signed digits after ':'/'：' or the last integer token (never kanji noise).
            m_bp = re.search(r"[:：]\s*(-?\d+)", bp_joined)
            if m_bp:
                base_pts = int(m_bp.group(1))
            else:
                nums = re.findall(r"-?\d+", bp_joined)
                if nums:
                    base_pts = int(nums[-1])

        turn: int | None = None
        round_num: int | None = None
        if include_turn:
            joined = " ".join(batch.get("TR", ()))
            m_turn = re.search(r"TURN\s*(\d+)", joined, flags=re.IGNORECASE)
            if m_turn:
                turn = int(m_turn.group(1))
            m_round = re.search(r"Round\s*(\d+)", joined, flags=re.IGNORECASE)
            if m_round:
                round_num = int(m_round.group(1))

        res = (sb, coins, reroll_cost, turn, round_num, base_pts)
        # Do not cache incomplete/transient-None HUD parses so subsequent frames can recover.
        cacheable = (
            sb.femme_limit is not None
            and sb.player_limit is not None
            and sb.femme_intox is not None
            and sb.player_intox is not None
            and (not include_coins or coins is not None)
            and (not include_turn or turn is not None and round_num is not None)
            and (not include_reroll or reroll_cost is not None)
            and (not include_base_pts or base_pts is not None)
        )
        if cacheable:
            self._prev_hud_key = hud_key
            self._prev_hud_thumbs = thumbs
            self._prev_hud_result = res
        else:
            self._prev_hud_thumbs = None
            self._prev_hud_result = None
        return res

    def _read_scoreboard(self, frame: np.ndarray, zoomed: bool = False) -> ScoreboardReading:
        sb, *_ = self._read_hud_batch(frame, zoomed=zoomed)
        return sb

    def _read_turn_and_round(self, frame: np.ndarray) -> tuple[int | None, int | None]:
        crop = ROI_TURN_ROUND.crop(frame)
        lines = self.ocr.read_digits(crop, pad=10)
        joined = " ".join(ln.text for ln in lines)
        turn = None
        round_num = None
        m_turn = re.search(r"TURN\s*(\d+)", joined, flags=re.IGNORECASE)
        if m_turn:
            turn = int(m_turn.group(1))
        m_round = re.search(r"Round\s*(\d+)", joined, flags=re.IGNORECASE)
        if m_round:
            round_num = int(m_round.group(1))
        return turn, round_num

    def _read_proposed_femme_tricks(self, frame: np.ndarray) -> list[str]:
        """Read 1 or 2 stacked proposed Femme Trick ribbons in a single Vision ja-JP call."""
        lower = ROI_CENTER_FT_TITLE.crop(frame)
        upper = ROI_CENTER_FT_TITLE_UPPER.crop(frame)
        stacked = _has_neon_ribbon(upper)
        if stacked:
            pad = 24
            h_u, w_u = upper.shape[:2]
            h_l, w_l = lower.shape[:2]
            canvas = np.zeros((h_u + h_l + 3 * pad, max(w_u, w_l), 3), dtype=np.uint8)
            canvas[pad : pad + h_u, :w_u] = upper
            canvas[2 * pad + h_u : 2 * pad + h_u + h_l, :w_l] = lower
            lines = self.ocr.read_japanese(canvas, accurate=True)
        else:
            lines = self.ocr.read_japanese(lower, accurate=True)

        found: list[str] = []
        for ln in lines:
            ft = parse_femme_trick_name(ln.text)
            if ft and ft not in found:
                found.append(ft)
        if len(found) < (2 if stacked else 1):
            # Black lettering on the pink ribbon has much better contrast
            # in the red channel, particularly for ファムの祝福 at 540p.
            for ribbon in ([upper, lower] if stacked else [lower]):
                mono = cv2.cvtColor(ribbon[:, :, 2], cv2.COLOR_GRAY2BGR)
                for line in self.ocr.read_japanese(mono, accurate=True):
                    ft = parse_femme_trick_name(line.text)
                    if ft and ft not in found:
                        found.append(ft)
        return found if len(found) == (2 if stacked else 1) else []

    def _read_active_femme_tricks(self, frame: np.ndarray, in_trick_phase: bool) -> list[str]:
        roi = ROI_ACTIVE_FT_TRICK if in_trick_phase else ROI_ACTIVE_FT_NORMAL
        crop = roi.crop(frame)
        if not _has_pink_ribbon(crop, min_ratio=0.025):
            return []
        lines = self.ocr.read_japanese(crop, accurate=True)
        found: list[str] = []
        for ln in lines:
            ft = parse_femme_trick_name(ln.text)
            if ft and ft not in found:
                found.append(ft)
        return found

    def _read_bottle_abvs(
        self,
        frame: np.ndarray,
        reading: FrameReading,
        base_pts_hint: int | None = None,
        *,
        table: bool = False,
        asta_abv: int | None = None,
        multiplier: int = 1,
    ) -> tuple[list[int | None], int | None, bool]:
        slots = read_abv_slots(
            self.ocr,
            ROI_BOTTLE_RACK_ABV.crop(frame),
            BOTTLE_SLOT_XRANGES,
            y_min=10,
            allow_question_mark=False,
        )
        reading.raw_bottle_abvs = tuple(v for _, v in slots)
        reading.rack_hidden = not any(raw or v is not None for raw, v in slots)
        allowed = {-3 * multiplier, multiplier, 5 * multiplier, 9 * multiplier}
        if asta_abv is not None:
            allowed.add(min(99, asta_abv * multiplier))
        abvs = [v if v in allowed else None for _, v in slots]

        # Reuse batched `base_pts` if available; only pay for Japanese OCR if missing and needed.
        base_pts = base_pts_hint
        if not table and base_pts is None and abvs.count(None) == 1:
            pts_lines = self.ocr.read_japanese(ROI_CHALLENGE_BASE_PTS.crop(frame), accurate=True)
            for ln in pts_lines:
                if "基" in ln.text or "点" in ln.text:
                    base_pts = _parse_int_from_text(ln.text, signed=True)
                    if base_pts is not None:
                        break

        # If exactly 1 bottle slot failed OCR but base_pts checksum is valid, infer the missing ABV.
        if base_pts is not None and abvs.count(None) == 1:
            known_sum = sum(v for v in abvs if v is not None)
            inferred = base_pts - known_sum
            if inferred in allowed:
                abvs = [inferred if v is None else v for v in abvs]

        checksum_ok = (
            len(abvs) == 3
            and all(v is not None for v in abvs)
            and (base_pts is None or sum(v for v in abvs if v is not None) == base_pts)
        )
        return abvs, base_pts, checksum_ok

    def _read_rack(self, frame: np.ndarray, reading: FrameReading, base_pts: int | None = None) -> None:
        table = reading.screen_type == "TableView"
        if table:
            frame = np.roll(frame, TABLE_RACK_OFFSET, axis=1)
        asta_active = "Astaquila" in reading.active_femme_tricks
        asta_abv = reading.scoreboard.femme_intox if asta_active else None
        mult = 3 if "Triple" in reading.active_femme_tricks else 2 if "Double" in reading.active_femme_tricks else 1
        abvs, base_pts, ok = self._read_bottle_abvs(frame, reading, base_pts, table=table, asta_abv=asta_abv, multiplier=mult)
        # The rack and challenge points show effective strength. Classification
        # and the policy use the underlying bottle before the rule multiplier.
        reading.bottle_abvs = abvs
        base_abvs = [asta_abv if a == 99 and asta_active else a // mult if a is not None else None for a in abvs]
        reading.challenge_base_pts = base_pts
        reading.bottles_checksum_ok = ok
        if self.bottles is not None and ok:
            preds = self.bottles.classify_rack(
                frame, base_abvs, astaquila_active=asta_active, astaquila_abv=asta_abv or 0
            )
            reading.bottle_kinds = [p.kind for p in preds]
            reading.bottle_scores = [round(p.score, 3) for p in preds]
            reading.bottle_margins = [round(p.margin, 3) for p in preds]

    def _read_tooltip(self, frame: np.ndarray) -> tuple[str | None, int | None]:
        crop = ROI_TOOLTIP_TITLE.crop(frame)
        # Tooltip header has bright green/purple horizontal ribbon; skip OCR if dark/absent.
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # The passive Bad Buzz ribbon is dimmed even when selected.
        green_or_bright = ((hsv[:, :, 0] >= 55) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 60))
        if float(green_or_bright.mean()) < 0.03:
            return None, None
        lines = self.ocr.read_japanese(crop, accurate=True)
        for ln in lines:
            name, lv = parse_trick_tooltip(ln.text)
            if name is not None:
                return name, lv
        return None, None

    def _detect_hand_cards_cached(
        self,
        frame: np.ndarray,
        *,
        occluded: bool = False,
        tooltip: bool = False,
        restricted: bool = False,
        max_cards: int | None = None,
    ) -> list[DetectedCard]:
        if self.cards is None:
            return []
        if isinstance(self.cards, OnnxCardDetector):
            roi = ROI_WIDE_HAND_CARDS
            hand_crop = roi.crop(frame)
            thumbs = _split_tiles(_thumb_gray(hand_crop, (96, 32)), 1, 8)
            cache_key = (occluded, tooltip, restricted, max_cards)
            if (
                self._prev_hand_key == cache_key
                and _max_thumb_mad(self._prev_hand_thumbs, thumbs) < 1.8
            ):
                return list(self._prev_detected_cards)
            detected = self.cards.detect_cards(
                hand_crop,
                roi_origin=(roi.x1, roi.y1),
                occluded=occluded,
                tooltip=tooltip,
                restricted=restricted,
                max_cards=max_cards,
            )
            self._prev_hand_key = cache_key
            self._prev_hand_thumbs = thumbs
            self._prev_detected_cards = list(detected)
            return detected
        roi = ROI_DISCARD_HAND_CARDS if occluded else ROI_HAND_CARDS
        if max_cards and max_cards >= 9:
            roi = ROI_WIDE_HAND_CARDS
        hand_crop = roi.crop(frame)
        # Split into 8 vertical card slices so swapping 1 card in place always invalidates cache.
        thumbs = _split_tiles(_thumb_gray(hand_crop, (96, 32)), 1, 8)
        cache_key = (occluded, tooltip, restricted, max_cards)
        if (
            self._prev_hand_key == cache_key
            and _max_thumb_mad(self._prev_hand_thumbs, thumbs) < 1.8
        ):
            return list(self._prev_detected_cards)
        detected = self.cards.detect_cards(
            hand_crop,
            roi_origin=(roi.x1, roi.y1),
            occluded=occluded,
            tooltip=tooltip,
            restricted=restricted,
            max_cards=max_cards,
        )
        if not tooltip and not occluded and len(detected) >= 5:
            dense = self.cards.detect_cards(hand_crop, roi_origin=(roi.x1, roi.y1), tooltip=True)
            if len(dense) > len(detected):
                detected = dense
        if (restricted and tooltip and len(detected) == 6 and detected[-1].cx < 1150
                and sum(c.name == "Check" for c in detected) >= 2):
            # A dim duplicate Check can be nearly hidden by the tooltip.
            # Require a regular seven-card fan and the blue flame at its edge.
            spacing = np.diff([c.cx for c in detected])
            b, g, r = cv2.split(frame[800:837, 1250:1320])
            flame = (b > 35) & (b > 1.3 * r) & (b > 1.2 * g)
            if np.all((spacing > 145) & (spacing < 185)) and np.count_nonzero(flame) > 100:
                edge = self.cards.detect_cards(hand_crop[:, 1000:], roi_origin=(roi.x1 + 1000, roi.y1),
                                              tooltip=True, restricted=True, threshold=0.62)
                for card in edge:
                    if card.name == "Check" and 145 < card.cx - detected[-1].cx < 185 and card.cy >= 810:
                        detected.append(card)
                        break
        if (tooltip and max_cards and max_cards >= 9
                and (max_cards == 9 or (detected and 285 <= detected[0].cx <= 325))):
            # The discard tooltip hides almost the entire rightmost card.
            # The left edge is unobstructed and admits a larger template.
            if not detected or detected[0].cx > 240:
                left = self.cards.detect_cards(hand_crop[:, :285], roi_origin=(roi.x1, roi.y1),
                                              occluded=True, threshold=0.80, max_cards=1)
                if left and 110 <= left[0].cx <= 205:
                    detected.insert(0, left[0])
            if not detected or detected[-1].cx < 1250:
                # Two-Hand's narrow pink pouring stream crosses the gap
                # between the roses and the top of the tooltip.
                b, g, r = cv2.split(frame[805:840, 1318:1342])
                pink = (b > 75) & (r > 110) & (g < 80)
                if np.count_nonzero(pink.sum(axis=0) >= 15) >= 3:
                    detected.append(DetectedCard("TwoHand", 0.85, 1331, 830, True))
        self._prev_hand_key = cache_key
        self._prev_hand_thumbs = thumbs
        self._prev_detected_cards = list(detected)
        return detected

    def _classify_phase(self, frame: np.ndarray) -> tuple[str, str, str]:
        """Classify PGST screen phase from button anchors, reusing cached phase when anchors are static."""
        btn_thumbs = [
            *_split_tiles(_thumb_gray(ROI_BTN_RIGHT_HAND.crop(frame), (48, 28)), 2, 2),
            _thumb_gray(ROI_BTN_BOTTOM_PICK.crop(frame), (64, 16)),
            _thumb_gray(ROI_BTN_SKIP_BACK.crop(frame), (48, 20)),
            _thumb_gray(ROI_TABLE_BACK.crop(frame), (48, 16)),
            _thumb_gray(ROI_TABLE_GLASS_ABV.crop(frame), (40, 16)),
            _thumb_gray(ROI_TOP_MENU_TITLE.crop(frame), (48, 16)),
            _thumb_gray(ROI_CENTER_HEADER.crop(frame), (48, 16)),
        ]
        if (
            self._prev_phase_result is not None
            and self._prev_phase_result[0]
            in (
                "BottleDecision",
                "FemmeTrickDecision",
                "TrickPhase",
                "PickGlass",
                "HandView",
                "TableView",
                "TrickTarget",
            )
            and _max_thumb_mad(self._prev_btn_thumbs, btn_thumbs) < 1.6
        ):
            return self._prev_phase_result

        right_lines = self.ocr.read_japanese(ROI_BTN_RIGHT_HAND.crop(frame), accurate=True)
        right_text = "".join(ln.text for ln in right_lines)
        self._discard_btn_widened = False

        screen_type = "Other"
        pick_text = ""

        if "捨てる" in right_text or "捨て" in right_text:
            screen_type = "DiscardExcess"
        elif ((quota := parse_discard_quota(right_text)) and 0 <= quota[0] <= quota[1] <= 6 and quota[1] > 0
              and any("手札上限" in ln.text for ln in self.ocr.read_japanese(ROI_DISCARD_BANNER.crop(frame)))):
            # A dim confirm button can leave only the quota legible.
            screen_type = "DiscardExcess"
        elif "受け入" in right_text:
            screen_type = "FemmeTrickDecision"
        elif "これで" in right_text:
            screen_type = "BottleDecision"
        elif "勝負を" in right_text or "勝負す" in right_text:
            screen_type = "TrickPhase"
        elif "勝負" in right_text:
            hdr = "".join(
                ln.text
                for ln in self.ocr.read_japanese(ROI_CENTER_HEADER.crop(frame), accurate=True)
            )
            screen_type = "BottleDecision" if "チャレンジ" in hdr else "TrickPhase"
        elif "戻る" in right_text:
            skip_text = "".join(
                ln.text
                for ln in self.ocr.read_japanese(ROI_BTN_SKIP_BACK.crop(frame), accurate=True)
            )
            if "スキップ" in skip_text:
                screen_type = "Animation"
            else:
                menu_hdr = "".join(
                    ln.text
                    for ln in self.ocr.read_japanese(ROI_TOP_MENU_TITLE.crop(frame), accurate=True)
                )
                if "MENU" in menu_hdr.upper():
                    screen_type = "Menu"
                elif "酩酊トリック" in menu_hdr:
                    screen_type = "Other"
                else:
                    # Both overlays say 戻る. Only targeted cards show the
                    # three glasses at table height in place of the fan.
                    slots = read_abv_slots(self.ocr, ROI_TABLE_GLASS_ABV.crop(frame), TABLE_GLASS_XRANGES)
                    visible = sum(raw == "?" or v is not None for raw, v in slots)
                    screen_type = "TrickTarget" if visible >= 2 else "HandView"
        else:
            pick_lines = self.ocr.read_japanese(ROI_BTN_BOTTOM_PICK.crop(frame), accurate=True)
            pick_text = "".join(ln.text for ln in pick_lines)
            if "選べ" in pick_text:
                screen_type = "PickGlass"
            elif _looks_like_heaven_hell_coin(frame):
                screen_type = "HeavenHellAnim"
            else:
                skip_text = "".join(
                    ln.text
                    for ln in self.ocr.read_japanese(ROI_BTN_SKIP_BACK.crop(frame), accurate=True)
                )
                if "スキップ" in skip_text:
                    screen_type = "Animation"
                elif any("戻る" in ln.text for ln in self.ocr.read_japanese(ROI_TABLE_BACK.crop(frame))):
                    screen_type = "TableView"
                else:
                    # A dimmed unselected Discard button (0/N) can sit slightly lower and fail
                    # OCR inside ROI_BTN_RIGHT_HAND; fall back to the central Hand Limit banner.
                    banner = ROI_DISCARD_BANNER.crop(frame)
                    if np.count_nonzero(banner.min(axis=2) > 165) >= 120:
                        if any("手札上限" in ln.text for ln in self.ocr.read_japanese(banner, accurate=True)):
                            screen_type = "DiscardExcess"
                            wider = self.ocr.read_japanese(frame[740:980, 1540:1910], accurate=True)
                            right_text = "".join(ln.text for ln in wider) or right_text
                            self._discard_btn_widened = True

        result = (screen_type, right_text, pick_text)
        self._prev_btn_thumbs = btn_thumbs
        self._prev_phase_result = result
        return result

    def _read_result(self, frame: np.ndarray) -> ScoreboardReading | None:
        """Read the enlarged scoreboard during the post-drink count-up."""
        board = frame[345:730, 860:1340]
        if (board[20:369:4, 37:450:4].max(axis=2) < 30).mean() < 0.60:
            return None
        if (board[25:85, 38:450].min(axis=2) > 190).mean() < 0.06:
            return None
        # FEMME finishes first. Her total can hold steady with the old YOU
        # score until the player's bottle and degree appear on the right.
        if np.count_nonzero(frame[555:725, 1600:1830].min(axis=2) > 170) < 500:
            return None
        lines = self.ocr.read_digits(board)
        if not {"FEMME", "YOU"}.issubset({ln.text.upper() for ln in lines if ln.cy < 110}):
            return None
        values = []
        for x, y in ((140, 170), (140, 325), (360, 170), (360, 325)):
            cell = [ln.text for ln in lines if abs(ln.cx - x) < 70 and abs(ln.cy - y) < 55]
            if len(cell) != 1 or not re.fullmatch(r"\d{1,3}", cell[0]):
                return None
            values.append(int(cell[0]))
        return ScoreboardReading(*values)

    def analyze(self, raw_frame_bgr: np.ndarray, ts_sec: float = 0.0, *,
                rack_hint: tuple[int, tuple[str, ...]] | None = None, hand_limit: int | None = None) -> FrameReading:
        """Normalize a raw frame to `1920x1080` and extract all phase-relevant game state fields."""
        frame = normalize_frame_to_1080p(raw_frame_bgr, explicit_crop=self.explicit_crop)

        # 1. Fast fade/transition rejection.
        if float(frame.mean()) < 16.0:
            self._prev_phase_result = None
            return FrameReading(screen_type="Transition", ts_sec=ts_sec)

        # 2. Classify phase from fixed decision-button anchors (cached when buttons are static).
        screen_type, right_text, pick_text = self._classify_phase(frame)

        reading = FrameReading(
            screen_type=screen_type,
            ts_sec=ts_sec,
            right_btn_text=right_text,
            pick_btn_text=pick_text,
        )

        # 3. Extract phase-specific fields.
        if screen_type in ("BottleDecision", "FemmeTrickDecision") and (
            frame[360:420, 790:1120].min(axis=2) > 200
        ).mean() > 0.45:
            # Both help dialogs leave the accept button visible underneath.
            return FrameReading("Other", ts_sec=ts_sec)
        if screen_type == "Menu":
            reading.nonbattle_menu = any("小休憩" in line.text for line in self.ocr.read_japanese(frame[160:235, 800:1110]))
            limit = self._read_cell_int(frame[600:667, 713:790])
            if limit is not None and 3 <= limit <= 8:
                reading.hand_limit = limit
            cells = self.ocr.read_english_batch([("LV", frame[500:560, 710:800]), ("CN", frame[165:255, 135:340])])
            for text in cells.get("LV", ()):
                if re.fullmatch(r"\d", text.strip()):
                    reading.lives = int(text)
                    break
            for text in cells.get("CN", ()):
                if re.fullmatch(r"\d{1,4}", text.strip()):
                    reading.coins = int(text)
                    break
        elif screen_type == "Animation":
            reading.animation_card = _animation_card(frame)
        elif screen_type == "Other":
            if "Alliance Arts" in right_text:
                return FrameReading("Title", ts_sec=ts_sec)
            result = self._read_result(frame)
            if result is not None:
                return FrameReading("DrinkResult", ts_sec=ts_sec, scoreboard=result)
            # A short camera cut can hide the hand animation. The subsequent
            # subtitle persists over the table until the pick screen opens.
            caption = frame[45:120, 520:1400]
            if np.count_nonzero(caption.min(axis=2) > 190) > 100:
                text = "".join(line.text for line in self.ocr.read_japanese(caption, accurate=True))
                if "両手で愛" in text or "いっぱい求めて" in text:
                    reading.screen_type = "Animation"
                    reading.animation_card = "TwoHand"
        elif screen_type == "BottleDecision":
            sb, coins, reroll_cost, turn, round_num, base_pts_hint = self._read_hud_batch(
                frame,
                zoomed=False,
                include_coins=True,
                include_reroll=True,
                include_turn=True,
                include_base_pts=True,
            )
            reading.scoreboard = sb
            reading.turn = turn
            reading.round_num = round_num
            reading.coins = coins
            reading.reroll_cost = reroll_cost
            reading.active_femme_tricks = self._read_active_femme_tricks(frame, in_trick_phase=False)
            if (rack_hint and turn == rack_hint[0]
                    and set(reading.active_femme_tricks) < set(rack_hint[1])):
                reading.active_femme_tricks = list(rack_hint[1])
            self._read_rack(frame, reading, base_pts_hint)
            if reading.bottles_checksum_ok:
                reading.challenge_bonus = self._read_coin_cell("bonus", ROI_CHALLENGE_BONUS.crop(frame))

        elif screen_type in ("TableView", "TrickTarget"):
            reading.scoreboard = self._read_scoreboard(frame)
            if screen_type == "TableView":
                reading.active_femme_tricks = self._read_active_femme_tricks(frame, in_trick_phase=False)
                framed = self._read_active_femme_tricks(frame, in_trick_phase=True)
                if len(framed) > len(reading.active_femme_tricks):
                    reading.active_femme_tricks = framed
                if rack_hint and set(reading.active_femme_tricks) < set(rack_hint[1]):
                    reading.active_femme_tricks = list(rack_hint[1])
                self._read_rack(frame, reading)
            reading.glass_slots = read_abv_slots(
                self.ocr, ROI_TABLE_GLASS_ABV.crop(frame), TABLE_GLASS_XRANGES
            )

        elif screen_type == "FemmeTrickDecision":
            sb, coins, reroll_cost, reading.turn, reading.round_num, _ = self._read_hud_batch(
                frame,
                zoomed=False,
                include_coins=True,
                include_reroll=True,
                include_turn=True,
            )
            reading.scoreboard = sb
            reading.coins = coins
            reading.reroll_cost = reroll_cost
            reading.proposed_femme_tricks = self._read_proposed_femme_tricks(frame)
            if _has_neon_ribbon(ROI_CENTER_FT_TITLE_UPPER.crop(frame)):
                # The upper panel hides FEMME and clips YOU's tens digit.
                reading.scoreboard = ScoreboardReading(cyan_gauge_rows=sb.cyan_gauge_rows)

        elif screen_type == "TrickPhase":
            reading.active_femme_tricks = self._read_active_femme_tricks(frame, in_trick_phase=True)
            if "TrickTax" in reading.active_femme_tricks:
                reading.coins = self._read_coin_cell("tax", ROI_COINS_TRICK.crop(frame))
                if reading.coins is None:
                    reading.coins = self._read_coin_cell("tax_moving", ROI_COINS.crop(frame))
            g_slots = read_abv_slots(
                self.ocr,
                ROI_TRICK_GLASS_ABV.crop(frame),
                TRICK_GLASS_XRANGES,
                y_min=20,
                allow_question_mark=True,
            )
            if sum(1 for raw, v in g_slots if v is not None or raw == "?") < 2:
                # Fallback to lower glass band when TrickPhase camera is unframed/lowered.
                g_slots = read_abv_slots(
                    self.ocr,
                    ROI_PICK_GLASS_ABV.crop(frame),
                    PICK_GLASS_XRANGES,
                    y_min=20,
                    allow_question_mark=True,
                )
            reading.glass_slots = g_slots
            if sum(raw == "?" or v is not None for raw, v in g_slots) < 2 and self._read_cyan_gauge(frame):
                return FrameReading("Transition", ts_sec=ts_sec)
            reading.hovered_card, reading.hovered_card_lv = self._read_tooltip(frame)
            reading.detected_cards = self._detect_hand_cards_cached(
                frame, tooltip=reading.hovered_card is not None, restricted="Restriction" in reading.active_femme_tricks
            )
            if reading.hovered_card and not reading.detected_cards and not any(raw for raw, _ in g_slots):
                return FrameReading("Transition", ts_sec=ts_sec)

        elif screen_type == "PickGlass":
            sb_zoom = self._read_scoreboard(frame, zoomed=True)
            if sb_zoom.femme_limit is None or sb_zoom.player_limit is None:
                sb_norm = self._read_scoreboard(frame, zoomed=False)
                if sb_norm.femme_limit is not None and sb_norm.player_limit is not None:
                    sb_zoom = sb_norm
            reading.scoreboard = sb_zoom
            g_slots = read_abv_slots(
                self.ocr,
                ROI_PICK_GLASS_ABV.crop(frame),
                PICK_GLASS_XRANGES,
                y_min=20,
                allow_question_mark=True,
            )
            if sum(1 for raw, v in g_slots if v is not None or raw == "?") < 2:
                g_slots = read_abv_slots(
                    self.ocr,
                    ROI_TRICK_GLASS_ABV.crop(frame),
                    TRICK_GLASS_XRANGES,
                    y_min=20,
                    allow_question_mark=True,
                )
            reading.glass_slots = g_slots

            # A failed digit read alone is not a pick. Verify that exactly
            # one physical glass has left the table and is now in the hand.
            bright = frame[668:810].min(axis=2) > 180
            if bright[:, -300:].mean() > 0.1 or not any(raw for raw, _ in g_slots):
                return FrameReading("Transition", ts_sec=ts_sec)
            present = [bright[:, x-48:x+48].mean() > 0.2 for x in (666, 960, 1252)]
            if sum(present) == 2 and bright[:, :300].mean() > 0.1:
                reading.first_glass_pick = present.index(False)

        elif screen_type == "DiscardExcess":
            quota = parse_discard_quota(right_text)
            if quota is None and not self._discard_btn_widened:
                wider = self.ocr.read_japanese(frame[740:980, 1540:1910], accurate=True)
                wider_text = "".join(ln.text for ln in wider)
                quota = parse_discard_quota(wider_text)
                if wider_text:
                    reading.right_btn_text = wider_text
            if quota is not None:
                reading.discard_selected, reading.discard_required = quota
                if reading.discard_selected:
                    reading.discard_marks = _discard_marks(frame)
            # The balance slides in from behind the left frame, briefly
            # exposing just the trailing digits (e.g. 60 instead of 160).
            icon = cv2.inRange(frame[250:355, 392:485], (0, 0, 108), (70, 70, 255))
            if cv2.countNonZero(icon) > 1800:
                reading.coins = self._read_coin_cell("discard", ROI_COINS_DISCARD.crop(frame))

            reading.hovered_card, reading.hovered_card_lv = self._read_tooltip(frame)
            tooltip = reading.hovered_card is not None
            reading.detected_cards = self._detect_hand_cards_cached(
                frame, occluded=not tooltip, tooltip=tooltip,
                max_cards=(hand_limit or 8) + reading.discard_required if reading.discard_required else None,
            )
            if (reading.discard_required and (hand_limit or 8) + reading.discard_required >= 10
                    and reading.hovered_card in ACTIVE_TRICK_NAMES
                    and reading.detected_cards and reading.detected_cards[-1].cx < 1100):
                # On a ten-card fan the raised rightmost card is behind the
                # discard button. Its tooltip may name a duplicate of a visible card.
                edge = frame[695:780, 1340:1480]
                red = (edge[:, :, 2] > 70) & (edge[:, :, 1] < 60) & (edge[:, :, 0] < 65)
                if red.mean() > 0.09:
                    reading.detected_cards.append(DetectedCard(reading.hovered_card, 1.0, 1440, 810, True))

        elif screen_type == "HandView":
            reading.scoreboard = self._read_scoreboard(frame, zoomed=False)
            reading.hovered_card, reading.hovered_card_lv = self._read_tooltip(frame)
            reading.detected_cards = self._detect_hand_cards_cached(frame, tooltip=reading.hovered_card is not None)

        if screen_type in ("TrickPhase", "HandView") and reading.hovered_card in ACTIVE_TRICK_NAMES:
            # Disabled cards can still be focused. Their ribbon is dim even
            # when the active rule banner is obscured or absent.
            title = ROI_TOOLTIP_TITLE.crop(frame)
            reading.hovered_card_enabled = bool(((title[:, :, 1] > 190) & (title[:, :, 2] < 140)).mean() > 0.20)
        return reading
