"""Canonical 1920x1080 ROI definitions and viewport normalization for PGST."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CANONICAL_W: int = 1920
CANONICAL_H: int = 1080


@dataclass(frozen=True)
class Rect:
    x1: int
    y1: int
    x2: int
    y2: int

    def crop(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        x1 = max(0, min(w, self.x1))
        x2 = max(x1, min(w, self.x2))
        y1 = max(0, min(h, self.y1))
        y2 = max(y1, min(h, self.y2))
        return img[y1:y2, x1:x2]


# --- Phase & button anchors (1920x1080 canonical coordinates) ---
ROI_BTN_RIGHT_HAND = Rect(1560, 740, 1890, 920)
ROI_BTN_LEFT_HAND = Rect(70, 735, 385, 955)
ROI_BTN_LEFT_COST = Rect(185, 815, 325, 950)
ROI_BTN_BOTTOM_PICK = Rect(640, 895, 1280, 1020)
ROI_BTN_MID_RIGHT = Rect(1480, 480, 1865, 650)  # 手札確認 / テーブル確認
ROI_BTN_SKIP_BACK = Rect(1150, 745, 1790, 920)  # スキップ / 戻る
ROI_TABLE_BACK = Rect(1400, 935, 1820, 1040)
ROI_TOP_MENU_TITLE = Rect(680, 45, 1240, 185)  # MENU / 酩酊トリック gallery header

# --- Banners & rules ---
ROI_CENTER_HEADER = Rect(760, 680, 1160, 758)  # ルール変更 / チャレンジボーナス
ROI_CENTER_FT_TITLE_UPPER = Rect(680, 488, 1245, 560)  # Upper Proposed Femme Trick ribbon (when 2 proposed)
ROI_CENTER_FT_TITLE = Rect(680, 732, 1245, 804)  # Primary/Lower Proposed Femme Trick ribbon
ROI_CHALLENGE_BASE_PTS = Rect(535, 785, 770, 850)  # 基準点：11
ROI_ACTIVE_FT_NORMAL = Rect(120, 210, 515, 355)  # BottleDecision top-left pink ribbon(s) (1-2 stacked)
ROI_ACTIVE_FT_TRICK = Rect(210, 235, 625, 390)  # TrickPhase top-left pink ribbon(s) inside frame (1-2 stacked)

# --- Numeric HUD ---
ROI_TURN_ROUND = Rect(1480, 200, 1760, 315)  # Level 4 Round 3 / TURN N
ROI_COINS = Rect(90, 405, 315, 495)
ROI_CHALLENGE_BONUS = Rect(1250, 790, 1398, 888)
ROI_COINS_TRICK = Rect(245, 380, 430, 460)
ROI_COINS_DISCARD = Rect(120, 260, 380, 360)  # Zoomed DiscardExcess coin readout
ROI_SCOREBOARD_NORMAL = Rect(1300, 415, 1525, 605)  # BottleDecision / FemmeTrickDecision / HandView
ROI_SCOREBOARD_ZOOM = Rect(1430, 125, 1740, 400)  # PickOneGlass (zoomed-in camera)
ROI_SCOREBOARD_CYAN_GAUGE = Rect(1515, 530, 1565, 685)  # Right-edge cyan vertical bar

# --- Bottles & Glasses ABV bands ---
ROI_BOTTLE_RACK_ABV = Rect(760, 250, 1170, 380)
BOTTLE_SLOT_XRANGES: tuple[tuple[int, int], ...] = ((30, 155), (145, 265), (255, 375))
BOTTLE_BODY_ROIS: tuple[Rect, ...] = (
    Rect(790, 362, 912, 626),
    Rect(900, 362, 1022, 626),
    Rect(1010, 362, 1132, 626),
)

ROI_TRICK_GLASS_ABV = Rect(620, 220, 1300, 440)
TRICK_GLASS_XRANGES: tuple[tuple[int, int], ...] = ((20, 225), (245, 445), (465, 665))

ROI_PICK_GLASS_ABV = Rect(580, 400, 1340, 710)
PICK_GLASS_XRANGES: tuple[tuple[int, int], ...] = ((10, 235), (255, 495), (530, 755))
ROI_TABLE_GLASS_ABV = Rect(640, 620, 1280, 810)
TABLE_GLASS_XRANGES = ((0, 220), (220, 420), (420, 640))
TABLE_RACK_OFFSET = 496  # Leftward shift from the centered decision rack.

# --- Hand cards & hovered tooltip ---
# Expanded bottom to y=960 so fanned side cards (cy~800-840) are never clipped,
# and trimmed top to y=580 to exclude table-level false positives.
ROI_HAND_CARDS = Rect(180, 580, 1480, 960)
ROI_DISCARD_HAND_CARDS = Rect(120, 680, 1410, 960)  # Tightly-fanned 8+ card hand on DiscardExcess
ROI_WIDE_HAND_CARDS = Rect(0, 580, 1480, 960)  # 9+ cards extend past the left border
ROI_DISCARD_BANNER = Rect(600, 480, 1320, 620)  # 手札上限を超えた
ROI_TOOLTIP_TITLE = Rect(700, 865, 1220, 930)

# --- Heaven & Hell coin-flip detector (center circular overlay) ---
ROI_COIN_FLIP_CENTER = Rect(820, 360, 1100, 640)


def detect_canvas_crop(frame_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """Infer the `(x, y, w, h)` 16:9 game canvas inside a Wine window or screen recording."""
    h, w = frame_bgr.shape[:2]
    target_ar = 16.0 / 9.0

    # Case 1: Already a 16:9 canvas.
    if abs((w / max(1, h)) - target_ar) < 0.025:
        return (0, 0, w, h)

    # Case 2: Direct window capture (top macOS title bar OR symmetric 16:10 letterboxing).
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    top_dark = gray[:8, :].mean() < 10.0
    bottom_dark = gray[-8:, :].mean() < 10.0
    left_dark = gray[:, :8].mean() < 10.0
    right_dark = gray[:, -8:].mean() < 10.0
    border_dark = top_dark and bottom_dark and left_dark and right_dark

    if not border_dark:
        canvas_h = int(round(w / target_ar))
        if 0 < canvas_h <= h and (h - canvas_h) <= int(h * 0.16):
            # Symmetric top+bottom letterboxing (e.g. 16:10 MacBook fullscreen 2560x1600 -> centered 16:9).
            if top_dark and bottom_dark and not left_dark and not right_dark:
                return (0, (h - canvas_h) // 2, w, canvas_h)
            # Top-only macOS window title bar -> 16:9 canvas sits at bottom of window.
            return (0, h - canvas_h, w, canvas_h)
        return (0, 0, w, h)

    # Case 3: Screen recording with black margins around the macOS Wine window.
    non_black = gray > 14
    row_mask = non_black.mean(axis=1) > 0.15
    col_mask = non_black.mean(axis=0) > 0.15
    ys = np.where(row_mask)[0]
    xs = np.where(col_mask)[0]
    if len(xs) == 0 or len(ys) == 0:
        return (0, 0, w, h)

    wx1, wx2 = int(xs[0]), int(xs[-1]) + 1
    wy1, wy2 = int(ys[0]), int(ys[-1]) + 1
    ww = wx2 - wx1
    wh = wy2 - wy1
    canvas_h = int(round(ww / target_ar))
    if 0 < canvas_h <= wh and (wh - canvas_h) <= int(wh * 0.14):
        # Strip macOS window title bar from top, keeping exact 16:9 canvas at bottom of window.
        return (wx1, wy2 - canvas_h, ww, canvas_h)
    return (wx1, wy1, ww, wh)


def normalize_frame_to_1080p(
    frame_bgr: np.ndarray,
    explicit_crop: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Crop to the 16:9 game viewport and resize to canonical `1920x1080` BGR."""
    x, y, w, h = explicit_crop if explicit_crop is not None else detect_canvas_crop(frame_bgr)
    cropped = frame_bgr[y : y + h, x : x + w]
    if cropped.shape[1] == CANONICAL_W and cropped.shape[0] == CANONICAL_H:
        return cropped
    interp = cv2.INTER_AREA if cropped.shape[1] > CANONICAL_W else cv2.INTER_LINEAR
    return cv2.resize(cropped, (CANONICAL_W, CANONICAL_H), interpolation=interp)
