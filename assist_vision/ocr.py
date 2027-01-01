"""Hybrid OCR (RapidOCR digits + macOS Apple Vision Japanese) and dark-outline glyph reader."""

from __future__ import annotations

import re
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    if sys.platform == "darwin":
        import objc
        import Quartz
        import Vision

        _HAS_APPLE_VISION = True
    else:
        _HAS_APPLE_VISION = False
except Exception:
    _HAS_APPLE_VISION = False


def macos_autorelease_pool():
    """Return an Objective-C autorelease pool context manager on macOS (no-op elsewhere)."""
    if _HAS_APPLE_VISION:
        return objc.autorelease_pool()
    return nullcontext()


@dataclass(frozen=True)
class OcrLine:
    text: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


class HybridOcr:
    """Fast local OCR using macOS Apple Vision (en-US & ja-JP) with lazy RapidOCR fallback."""

    def __init__(self, use_apple_vision: bool = True) -> None:
        self._rapid: Any | None = None
        self.use_apple_vision = bool(use_apple_vision and _HAS_APPLE_VISION)

    def _get_rapid(self) -> Any:
        if self._rapid is None:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid = RapidOCR()
        return self._rapid

    def _run_apple_vision_inner(
        self,
        bgr: np.ndarray,
        languages: list[str],
        *,
        accurate: bool,
    ) -> list[OcrLine]:
        """Inner helper executed inside an `objc.autorelease_pool()` so all ObjC locals drop before drain."""
        ok, buf = cv2.imencode(".bmp", bgr)
        if not ok:
            return []
        h, w = bgr.shape[:2]
        raw = np.ascontiguousarray(buf)
        cf_data = Quartz.CFDataCreate(None, raw, raw.nbytes)
        if cf_data is None:
            return []

        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLanguages_(languages)
        req.setRecognitionLevel_(
            Vision.VNRequestTextRecognitionLevelAccurate
            if accurate
            else Vision.VNRequestTextRecognitionLevelFast
        )
        req.setUsesLanguageCorrection_(False)
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(cf_data, None)
        success, _err = handler.performRequests_error_([req], None)
        if not success or req.results() is None:
            return []

        out: list[OcrLine] = []
        for obs in req.results():
            cands = obs.topCandidates_(1)
            if not cands:
                continue
            cand = cands[0]
            bb = obs.boundingBox()
            x1 = float(bb.origin.x) * w
            x2 = float(bb.origin.x + bb.size.width) * w
            y1 = (1.0 - float(bb.origin.y + bb.size.height)) * h
            y2 = (1.0 - float(bb.origin.y)) * h
            out.append(
                OcrLine(
                    text=str(cand.string()).strip(),
                    score=float(cand.confidence()),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        out.sort(key=lambda ln: (ln.y1, ln.x1))
        return out

    def _run_apple_vision(
        self,
        bgr: np.ndarray,
        languages: list[str],
        *,
        accurate: bool = True,
    ) -> list[OcrLine]:
        """Run macOS Apple Vision on an uncompressed BMP buffer inside a tight autorelease pool."""
        if bgr.size == 0 or not self.use_apple_vision:
            return []
        with macos_autorelease_pool():
            return self._run_apple_vision_inner(bgr, languages, accurate=accurate)

    def read_digits(self, bgr: np.ndarray, pad: int = 12) -> list[OcrLine]:
        """Read numeric/ASCII text from a tight crop (~20-40ms on macOS Vision; RapidOCR off-macOS)."""
        if bgr.size == 0:
            return []
        if self.use_apple_vision:
            img = (
                cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
                if pad > 0
                else bgr
            )
            return self._run_apple_vision(img, ["en-US"], accurate=True)

        img = (
            cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            if pad > 0
            else bgr
        )
        res, _ = self._get_rapid()(img)
        if not res:
            return []
        out: list[OcrLine] = []
        for box, text, score in res:
            xs = [float(p[0]) - pad for p in box]
            ys = [float(p[1]) - pad for p in box]
            out.append(
                OcrLine(
                    text=str(text).strip(),
                    score=float(score),
                    x1=min(xs),
                    y1=min(ys),
                    x2=max(xs),
                    y2=max(ys),
                )
            )
        return out

    def read_english_batch(
        self,
        named_crops: list[tuple[str, np.ndarray]],
        *,
        pad_y: int = 20,
        pad_x: int = 20,
    ) -> dict[str, list[str]]:
        """Read multiple small numeric/ASCII HUD crops in a single batched Vision call (~30-60ms)."""
        result: dict[str, list[str]] = {tag: [] for tag, _ in named_crops}
        valid = [(tag, c) for tag, c in named_crops if c.size > 0]
        if not valid:
            return result

        if not self.use_apple_vision:
            for tag, c in valid:
                result[tag] = [ln.text for ln in self.read_digits(c, pad=10)]
            return result

        # Pack vertically with a synthetic ASCII tag prefix so Vision anchors every row reliably.
        rows: list[tuple[str, np.ndarray]] = []
        prefix_w = 88
        for tag, c in valid:
            ch, cw = c.shape[:2]
            row = np.zeros((ch, prefix_w + cw, 3), dtype=np.uint8)
            cv2.putText(
                row,
                f"{tag}:",
                (6, max(22, int(ch * 0.66))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
            )
            row[:, prefix_w:] = c
            rows.append((tag, row))

        max_w = max(r.shape[1] for _, r in rows) + 2 * pad_x
        total_h = pad_y + sum(r.shape[0] + pad_y for _, r in rows)
        canvas = np.zeros((total_h, max_w, 3), dtype=np.uint8)
        slots: list[tuple[str, int, int]] = []
        y = pad_y
        for tag, r in rows:
            rh, rw = r.shape[:2]
            canvas[y : y + rh, pad_x : pad_x + rw] = r
            slots.append((tag, y, y + rh))
            y += rh + pad_y

        lines = self._run_apple_vision(canvas, ["en-US"], accurate=True)
        for ln in lines:
            # Skip detections lying purely inside the synthetic tag prefix column.
            if ln.x2 <= pad_x + prefix_w - 6:
                continue
            for tag, y1, y2 in slots:
                if (y1 - 10) <= ln.cy <= (y2 + 10):
                    # Strip leading synthetic prefix even if Vision dropped ':' or substituted a char.
                    txt = re.sub(
                        rf"^(?:{re.escape(tag)}|[A-Z0-9]{{2}})\s*[:=.;]?\s+",
                        "",
                        ln.text,
                        flags=re.IGNORECASE,
                    )
                    txt = re.sub(
                        rf"^{re.escape(tag)}\s*[:=.;]\s*",
                        "",
                        txt,
                        flags=re.IGNORECASE,
                    )
                    if txt:
                        result[tag].append(txt)
                    break
        return result

    def read_japanese(self, bgr: np.ndarray, accurate: bool = True) -> list[OcrLine]:
        """Run macOS Apple Vision (`ja-JP`, `en-US`) on a crop; falls back to RapidOCR off-macOS."""
        if bgr.size == 0:
            return []
        if not self.use_apple_vision:
            return self.read_digits(bgr, pad=8)
        return self._run_apple_vision(bgr, ["ja-JP", "en-US"], accurate=accurate)

    def read_first_int(self, bgr: np.ndarray) -> int | None:
        lines = self.read_digits(bgr)
        for ln in lines:
            m = re.search(r"-?\d+", ln.text)
            if m:
                return int(m.group(0))
        return None


def is_zero_scoreboard_glyph(
    cell_bgr: np.ndarray,
    *,
    min_h: int = 24,
    min_w: int = 13,
    min_area: int = 140,
) -> bool:
    """Fast (~0.05ms) topological check for PGST's isolated white serif `'0'` (scoreboard, coins, cost)."""
    if cell_bgr.size == 0:
        return False
    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)
    mask = (gray > 145).astype(np.uint8)
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    big: list[tuple[int, int, int, int, int]] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area >= min_area and h >= min_h and w >= min_w:
            big.append(
                (
                    int(stats[i, cv2.CC_STAT_LEFT]),
                    int(stats[i, cv2.CC_STAT_TOP]),
                    w,
                    h,
                    area,
                )
            )
    # Must be a single tall oval glyph (rules out multi-digit numbers or blank cells).
    if len(big) != 1:
        return False
    bx, by, bw, bh, _area = big[0]
    if not (0.38 <= (bw / max(1, bh)) <= 0.95):
        return False

    sub = mask[by : by + bh, bx : bx + bw]
    cnts, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or len(cnts) < 2:
        return False

    # Count significant interior holes (children of outer contour): '0' has exactly 1 centered hole.
    holes: list[tuple[float, float, float]] = []
    for idx, hinfo in enumerate(hier[0]):
        parent = int(hinfo[3])
        if parent >= 0:
            ha = float(cv2.contourArea(cnts[idx]))
            if ha >= 0.08 * (bw * bh):
                m = cv2.moments(cnts[idx])
                if m["m00"] > 0:
                    holes.append((m["m10"] / m["m00"], m["m01"] / m["m00"], ha))
    if len(holes) != 1:
        return False
    hx, hy, _ha = holes[0]
    return abs(hx - 0.5 * bw) <= 0.18 * bw and abs(hy - 0.5 * bh) <= 0.18 * bh


def isolate_black_outlined_glyphs(
    bgr: np.ndarray,
    *,
    relaxed: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Isolate PGST's white-with-black-outline (or red-hovered) bottle/glass ABV glyphs.

    Uses strict thresholds by default (optimal on crisp 1080p/Retina frames) and supports
    a `relaxed=True` fallback for 1x->2x upscaled windows (e.g. 960x540).
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_max = 85 if relaxed else 75
    v_min = 170 if relaxed else 175
    # A 540p Wine capture has a ~1px outline. After bilinear upscaling its
    # edges are grey; a wide ring mostly samples the moving background.
    dark_max = 112 if relaxed else 58
    k_size = 5 if relaxed else 7
    min_ratio = 0.52 if relaxed else 0.45

    white = ((hsv[:, :, 1] < s_max) & (hsv[:, :, 2] > v_min)).astype(np.uint8)
    red = (
        ((hsv[:, :, 0] < 14) | (hsv[:, :, 0] > 166))
        & (hsv[:, :, 1] > 130)
        & (hsv[:, :, 2] > 140)
    ).astype(np.uint8)
    # At 540p a glowing 9 can join its halo or the white window behind
    # it. Keep the saturated core separate on the second pass.
    if relaxed:
        red &= hsv[:, :, 2] > 185
    bright = white | red
    dark = (hsv[:, :, 2] < dark_max).astype(np.uint8)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    k = np.ones((k_size, k_size), np.uint8)
    clean = np.zeros_like(bright)
    boxes: list[tuple[int, int, int, int]] = []

    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 50 or h < 10 or w > 180 or h > 160:
            continue
        comp = (labels == i).astype(np.uint8)
        ring = cv2.dilate(comp, k) - comp
        ring_px = int(ring.sum())
        if ring_px == 0:
            continue
        dark_ratio = float((ring & dark).sum()) / ring_px
        if dark_ratio >= min_ratio:
            clean[comp > 0] = 255
            boxes.append((x, y, w, h))

    return clean, boxes


def _is_question_mark_slot(slot_boxes: list[tuple[int, int, int, int]]) -> bool:
    """Detect `?` geometrically: a tall upper hook (`h >= 45`) with a small round dot directly below."""
    for dx, dy, dw, dh in slot_boxes:
        if 10 <= dw <= 36 and 10 <= dh <= 32 and 0.55 <= (dw / max(1, dh)) <= 1.9:
            dot_cx = dx + 0.5 * dw
            for hx, hy, hw, hh in slot_boxes:
                if hh >= 42 and hw >= 35 and (hy + hh) <= dy + 12 and (dy - (hy + hh)) <= 35:
                    hook_cx = hx + 0.5 * hw
                    if abs(dot_cx - hook_cx) <= 45:
                        return True
    return False


def _has_leading_minus_bar(slot_boxes: list[tuple[int, int, int, int]]) -> bool:
    """Detect a leading `-` bar: wide horizontal component to the left of a tall digit."""
    tall_digits = [b for b in slot_boxes if b[3] >= 40 and b[2] >= 18]
    if not tall_digits:
        return False
    first_digit = min(tall_digits, key=lambda b: b[0])
    dx, dy, dw, dh = first_digit
    for mx, my, mw, mh in slot_boxes:
        if (mx, my, mw, mh) == first_digit:
            continue
        if mw >= 26 and mh <= 32 and (mw / max(1, mh)) >= 1.9:
            # Must sit to the left of the digit and overlap its vertical band.
            if (mx + mw) <= dx + 18 and (dy - 10) <= my <= (dy + dh):
                return True
    return False


@lru_cache(maxsize=1)
def _load_digit_templates() -> dict[str, np.ndarray]:
    path = Path(__file__).resolve().parent / "data" / "digit_templates.npz"
    if not path.is_file():
        return {}
    data = np.load(path)
    return {k: data[k].astype(np.float32) for k in data.files}


@lru_cache(maxsize=1)
def _digit_variants() -> list[tuple[str, np.ndarray]]:
    """The numbers sway with the rack. Re-crop after rotation, as for a live component."""
    variants = []
    for digit, tpl in _load_digit_templates().items():
        padded = np.pad(tpl, 12)
        for angle in range(-16, 17, 4):
            matrix = cv2.getRotationMatrix2D((28, 36), angle, 1.0)
            rotated = cv2.warpAffine(padded, matrix, (56, 72))
            x, y, w, h = cv2.boundingRect((rotated > 127).astype(np.uint8))
            variants.append((digit, cv2.resize(rotated[y:y+h, x:x+w], (32, 48))))
    return variants


def _match_single_digit_template(tight_fg_255: np.ndarray, threshold: float = 0.76) -> str | None:
    """Fast normalized cross-correlation against PGST's exact stylized ABV digit font."""
    templates = _load_digit_templates()
    if not templates or tight_fg_255.size == 0:
        return None
    h, w = tight_fg_255.shape[:2]
    # Reject wide multi-digit blobs (e.g. '10', '15', '25').
    if w / max(1, h) > 1.05:
        return None
    # The glowing red fill also shows through the counters of 8 and 9.
    # Count holes of the outer stroke only, ignoring the islands inside.
    if 0.46 <= w / h <= 0.85:
        contours, tree = cv2.findContours(tight_fg_255.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            outer = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
            holes = []
            for i, contour in enumerate(contours):
                if tree[0, i, 3] == outer and cv2.contourArea(contour) > 0.04 * w * h:
                    _, y, _, dh = cv2.boundingRect(contour)
                    holes.append((y + dh / 2) / h)
            holes.sort()
            if len(holes) == 1 and 0.12 < holes[0] < 0.34:
                return "9"
            if len(holes) == 2 and holes[0] < 0.4 and holes[1] > 0.55:
                return "8"
    probe = cv2.resize(tight_fg_255, (32, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    best_digit: str | None = None
    best_score = -1.0
    for digit, tpl in _digit_variants():
        score = float(cv2.matchTemplate(probe, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
        if score > best_score:
            best_score = score
            best_digit = digit
    return best_digit if best_score >= threshold else None


def _read_single_abv_slot(
    ocr: HybridOcr,
    fg: np.ndarray,
    all_boxes: list[tuple[int, int, int, int]],
    sx1: int,
    sx2: int,
    *,
    y_min: int,
    allow_question_mark: bool,
) -> tuple[str, int | None]:
    slot_boxes = [
        b for b in all_boxes if b[1] >= y_min and sx1 <= (b[0] + 0.5 * b[2]) <= sx2
    ]
    if not allow_question_mark:
        # Rack digits are ~70px high. Exclude the tall window panes behind
        # the left slot, but keep the separate short minus of a water bottle.
        slot_boxes = [b for b in slot_boxes if b[3] <= 32 or 48 <= b[3] <= 94]
    if not slot_boxes:
        return ("", None)

    if allow_question_mark and _is_question_mark_slot(slot_boxes):
        return ("?", None)

    # Dark outlines can isolate a smaller red component inside an 8.
    # Keep only the outer digit boxes, then match side-by-side digits.
    if allow_question_mark:
        mid = (sx1 + sx2) / 2
        digits = sorted(b for b in slot_boxes if b[3] >= 50 and 16 <= b[2] <= b[3]
                        and b[1] + b[3] < fg.shape[0] and abs(b[0] + b[2]/2 - mid) < 0.4 * (sx2 - sx1))
        if len(digits) == 1:
            # Ignore short window panes and wide hair highlights near a glass.
            x, y, w, h = digits[0]
            if abs(x + w / 2 - (sx1 + sx2) / 2) < (sx2 - sx1) * 0.22:
                digit = _match_single_digit_template(fg[y:y+h, x:x+w], threshold=0.68)
                if digit is not None:
                    negative = _has_leading_minus_bar([b for b in slot_boxes if b[3] <= 32] + digits)
                    val = -int(digit) if negative else int(digit)
                    return str(val), val
        if len(digits) == 2:
            (x, y, w, h), (x2, y2, _, h2) = digits
            if x + w <= x2 + 4 and abs(y - y2) <= 0.25 * h and abs(h - h2) <= 0.2 * h:
                parts = []
                for x, y, w, h in digits:
                    # Drop any surrounding red halo leaking into the corners.
                    patch = fg[y:y+h, x:x+w]
                    _, labels, stats, _ = cv2.connectedComponentsWithStats(patch)
                    if len(stats) < 2:
                        break
                    main = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                    glyph = (labels == main).astype(np.uint8) * 255
                    parts.append(_match_single_digit_template(glyph, threshold=0.68))
                if len(parts) == 2 and all(parts):
                    val = int(f"{parts[0]}{parts[1]}")
                    if _has_leading_minus_bar(slot_boxes):
                        val = -val
                    return str(val), val

    is_negative = _has_leading_minus_bar(slot_boxes)

    # Build a clean black-on-white image containing only valid digit components in this slot.
    slot_fg = np.zeros_like(fg[:, sx1:sx2])
    digit_comp_count = 0
    for bx, by, bw, bh in slot_boxes:
        if bh < 35 or bw < 16:
            continue
        gx1 = max(sx1, bx)
        gx2 = min(sx2, bx + bw)
        if gx2 <= gx1:
            continue
        digit_comp_count += 1
        slot_fg[by : by + bh, gx1 - sx1 : gx2 - sx1] = np.maximum(
            slot_fg[by : by + bh, gx1 - sx1 : gx2 - sx1],
            fg[by : by + bh, gx1:gx2],
        )

    if slot_fg.max() == 0:
        return ("", None)

    ys, xs = np.where(slot_fg > 0)
    tight_fg = slot_fg[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]

    # 1. Fast exact template match for single-digit PGST ABV glyphs ('1', '3', '5').
    if digit_comp_count == 1:
        matched_d = _match_single_digit_template(tight_fg, threshold=0.68)
        if matched_d is not None:
            val = -int(matched_d) if is_negative else int(matched_d)
            return (str(val), val)

    # 2. General fallback for multi-digit ABVs (e.g. '10', '15', '99') or other digits ('9', '2', ...).
    scale = 48.0 / max(1, tight_fg.shape[0])
    norm_w = max(8, int(round(tight_fg.shape[1] * scale)))
    tight_bw = 255 - cv2.resize(tight_fg, (norm_w, 48), interpolation=cv2.INTER_AREA)
    padded = cv2.copyMakeBorder(tight_bw, 40, 40, 48, 48, cv2.BORDER_CONSTANT, value=255)
    padded_bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
    lines = ocr.read_digits(padded_bgr, pad=0)
    raw = "".join(ln.text for ln in lines).strip()
    if not raw and ocr.use_apple_vision:
        vlines = ocr.read_japanese(padded_bgr, accurate=True)
        raw = "".join(ln.text for ln in vlines).strip()

    if allow_question_mark and "?" in raw:
        return ("?", None)

    cleaned = (
        raw.replace("I", "1")
        .replace("l", "1")
        .replace("|", "1")
        .replace("!", "1")
        .replace("O", "0")
        .replace("S", "5")
    )
    m = re.search(r"\d+", cleaned)
    if m:
        val = int(m.group(0))
        if is_negative:
            val = -val
        return (str(val), val)
    return (raw, None)


def read_abv_slots(
    ocr: HybridOcr,
    band_bgr: np.ndarray,
    slot_xranges: tuple[tuple[int, int], ...],
    *,
    y_min: int = 15,
    allow_question_mark: bool = True,
) -> list[tuple[str, int | None]]:
    """Read 3 black-outlined ABV slots (`?` or signed integer) with crisp->relaxed fallback."""
    fg_strict, boxes_strict = isolate_black_outlined_glyphs(band_bgr, relaxed=False)
    results = [
        _read_single_abv_slot(
            ocr,
            fg_strict,
            boxes_strict,
            sx1,
            sx2,
            y_min=y_min,
            allow_question_mark=allow_question_mark,
        )
        for sx1, sx2 in slot_xranges
    ]

    # Only run relaxed isolation for slots that returned empty/unparsed (e.g. 1x->2x upscaled windows).
    needs_retry = [
        i for i, (raw, val) in enumerate(results) if raw == "" or (val is None and raw != "?")
        or (allow_question_mark and val is not None and abs(val) < 10)
    ]
    if needs_retry:
        fg_rel, boxes_rel = isolate_black_outlined_glyphs(band_bgr, relaxed=True)
        for i in needs_retry:
            sx1, sx2 = slot_xranges[i]
            retry = _read_single_abv_slot(
                ocr,
                fg_rel,
                boxes_rel,
                sx1,
                sx2,
                y_min=y_min,
                allow_question_mark=allow_question_mark,
            )
            # A single strict glyph may only be the leading 1 of a glowing 18.
            if results[i][1] is not None:
                if retry[1] is not None and 10 <= abs(retry[1]) <= 99 and sum(
                    h >= 50 and 16 <= w <= h and y >= y_min and sx1 <= x + w / 2 <= sx2
                    for x, y, w, h in boxes_rel
                ) == 2:
                    results[i] = retry
            elif retry[1] is not None or retry[0] == "?":
                results[i] = retry

    return results
