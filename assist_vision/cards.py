"""Trick card artwork matcher and Japanese name lookup tables for PGST."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Canonical Japanese -> Rust `TrickKind` / passive card names
TRICK_JP_MAP: tuple[tuple[str, str], ...] = (
    ("チェック", "Check"),
    ("トゥーハンド", "TwoHand"),
    ("クールダウン", "CoolOff"),
    ("悪魔の祝福", "Blessing"),
    ("ブレッシング", "Blessing"),
    ("錯乱の鐘", "BellOfConfusion"),
    ("ブレイクスルー", "Breakthrough"),
    ("ドーピング", "Doping"),
    ("天国地獄", "HeavenHell"),
    ("天国と地獄", "HeavenHell"),
    ("ピューキーキス", "PukeyKiss"),
    ("リセットショット", "ResettingShot"),
    ("リセッティングショット", "ResettingShot"),
    ("悪魔の肝臓", "DevilLiver"),
    ("悪酔い", "BadBuzz"),
)

# Canonical Japanese -> Rust `FemmeTrick` enum names (all 15)
FEMME_TRICK_JP_MAP: tuple[tuple[str, str], ...] = (
    ("ダブル", "Double"),
    ("トリプル", "Triple"),
    ("トリブル", "Triple"),  # Small second ribbon: Vision confuses プ and ブ.
    ("ブレインフォグ", "BrainFog"),
    ("終杯宣告", "LastCall"),
    ("終杯", "LastCall"),
    ("悪魔のお触れ", "Decree"),
    ("お触れ", "Decree"),
    ("トリック税", "TrickTax"),
    ("ファムの祝福", "FemmeBlessing"),
    ("ハングオーバー", "Hangover"),
    ("ヘルスピリタス", "HellSpirytus"),
    ("チェイサー", "WaterChaser"),
    ("ハルマゲドン", "Armageddon"),
    ("サドンデス", "SuddenDeath"),
    ("制限", "Restriction"),
    ("カオストリック", "ChaosTrick"),
    ("アスタキーラ", "Astaquila"),
)

ACTIVE_TRICK_NAMES: tuple[str, ...] = (
    "Check",
    "TwoHand",
    "CoolOff",
    "Blessing",
    "BellOfConfusion",
    "Breakthrough",
    "Doping",
    "HeavenHell",
    "PukeyKiss",
    "ResettingShot",
)

PASSIVE_CARD_NAMES: tuple[str, ...] = (
    "DevilLiver",
    "BadBuzz",
)

CARD_DETECTOR_NAMES: tuple[str, ...] = ACTIVE_TRICK_NAMES + PASSIVE_CARD_NAMES


def parse_trick_tooltip(text: str) -> tuple[str | None, int | None]:
    """Parse a Japanese trick tooltip banner (e.g. `'錯乱の鐘 Lv.1'`) -> `(trick_name, lv)`."""
    compact = re.sub(r"\s+", "", text)
    matched: str | None = None
    for jp, en in TRICK_JP_MAP:
        if jp in compact:
            matched = en
            break
    if matched is None:
        return None, None
    lv: int | None = None
    if "MAX" in compact.upper():
        lv = 4
    else:
        m = re.search(r"Lv\.?(\d)", compact, flags=re.IGNORECASE)
        if m:
            lv = int(m.group(1))
    return matched, lv


def parse_femme_trick_name(text: str) -> str | None:
    """Map Japanese Femme Trick banner text to its canonical Rust `FemmeTrick` enum name."""
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return None
    for jp, en in FEMME_TRICK_JP_MAP:
        if jp in compact:
            return en
    return None


def parse_discard_quota(text: str) -> tuple[int, int] | None:
    """Parse `(selected/required)` from the `捨てる (0/1)` button text -> `(0, 1)`.

    Enforces `1 <= required <= 6` and `0 <= selected <= required` so OCR misreads of
    the closing `)` as `l`/`I`/`1` (e.g. `(0/1l` -> `(0/11`) or `(0/0)` are rejected.
    """
    compact = (
        re.sub(r"\s+", "", text)
        .replace("（", "(")
        .replace("）", ")")
        .replace("／", "/")
        .replace("O", "0")
        .replace("o", "0")
        .replace("I", "1")
        .replace("l", "1")
    )
    m = re.search(r"\(?(\d+)/(\d+)\)?", compact)
    if not m:
        return None
    selected, required = int(m.group(1)), int(m.group(2))
    if not (1 <= required <= 6 and 0 <= selected <= required):
        return None
    return selected, required


@dataclass(frozen=True)
class DetectedCard:
    name: str
    score: float
    cx: int
    cy: int
    bright: bool


def _rotate_patch(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


class CardMatcher:
    """Fast multi-scale rotated 3-channel NCC matcher for fanned hand cards."""

    _SCALE_FACTOR: float = 0.18
    _BASE_TEMPLATE_SCALE: float = 0.5  # card_templates.npz was extracted at 0.5x canonical 1080p

    def __init__(self, template_path: str | Path | None = None) -> None:
        if template_path is None:
            template_path = Path(__file__).resolve().parent / "data" / "card_templates.npz"
        path = Path(template_path)
        if not path.is_file():
            raise FileNotFoundError(f"card template archive not found: {path}")

        data = np.load(path)
        scale_ratio = self._SCALE_FACTOR / self._BASE_TEMPLATE_SCALE
        self._variants: list[tuple[str, list[np.ndarray]]] = []
        self._occluded_variants: list[tuple[str, list[np.ndarray]]] = []
        self._tooltip_variants: list[tuple[str, list[np.ndarray]]] = []
        for name in data.files:
            base = data[name].astype(np.uint8)
            rotated_scaled: list[np.ndarray] = []
            for scale in (1.16, 1.38):
                k = scale * scale_ratio
                tw = max(8, int(round(base.shape[1] * k)))
                th = max(8, int(round(base.shape[0] * k)))
                resized = cv2.resize(base, (tw, th), interpolation=cv2.INTER_AREA)
                for ang in (-12.0, 0.0, 12.0):
                    rotated_scaled.append(
                        _rotate_patch(resized, ang) if ang != 0.0 else resized
                    )
            self._variants.append((name, rotated_scaled))

            # Upper-left 68% x 78% sub-template stays unobstructed on tightly-fanned 8+ card hands
            # (cards overlap left-to-right and tooltips cover the bottom half).
            sub = base[: int(round(base.shape[0] * 0.68)), : int(round(base.shape[1] * 0.78))]
            occ_scaled: list[np.ndarray] = []
            for scale in (1.20, 1.38):
                k = scale * scale_ratio
                tw = max(7, int(round(sub.shape[1] * k)))
                th = max(7, int(round(sub.shape[0] * k)))
                resized = cv2.resize(sub, (tw, th), interpolation=cv2.INTER_AREA)
                for ang in (-18.0, -9.0, 0.0, 9.0, 18.0):
                    occ_scaled.append(
                        _rotate_patch(resized, ang) if ang != 0.0 else resized
                    )
            self._occluded_variants.append((name, occ_scaled))
            # On the outside edge of a dense fan only the upper left of
            # the artwork is visible above the tooltip and adjacent card.
            top = base[:16, :36]
            self._tooltip_variants.append((name, [
                _rotate_patch(cv2.resize(top, (0, 0), fx=k, fy=k, interpolation=cv2.INTER_AREA), angle)
                for k in (1.16 * scale_ratio, 1.26 * scale_ratio, 1.38 * scale_ratio)
                for angle in (-18, -12, -6, 0, 6, 12, 18)
            ]))

        k_nms = max(3, int(round(40 * self._SCALE_FACTOR)) | 1)
        self._nms_kernel = np.ones((k_nms, k_nms), np.uint8)

    def detect_cards(
        self,
        hand_roi_bgr: np.ndarray,
        roi_origin: tuple[int, int] = (180, 580),
        threshold: float | None = None,
        nms_dx: int | None = None,
        *,
        occluded: bool = False,
        tooltip: bool = False,
        restricted: bool = False,
        max_cards: int | None = None,
    ) -> list[DetectedCard]:
        """Detect visible active trick cards in the fanned hand band."""
        if hand_roi_bgr.size == 0:
            return []

        thr = (0.62 if occluded else 0.70) if threshold is None else threshold
        dx_min = (82 if occluded else 115) if nms_dx is None else nms_dx
        variant_bank = self._occluded_variants if occluded else self._tooltip_variants if tooltip else self._variants

        sf = self._SCALE_FACTOR
        inv_sf = 1.0 / sf
        roi_s = cv2.resize(hand_roi_bgr, (0, 0), fx=sf, fy=sf, interpolation=cv2.INTER_AREA)
        rh, rw = roi_s.shape[:2]
        # Exact HSV Value channel is max(B, G, R); integral image gives O(1) patch mean_v.
        v_integral = cv2.integral(roi_s.max(axis=2))
        ox, oy = roi_origin

        hits: list[tuple[float, str, int, int, bool]] = []
        for name, variants in variant_bank:
            for tpl in variants:
                th, tw = tpl.shape[:2]
                if th >= rh or tw >= rw:
                    continue
                res = cv2.matchTemplate(roi_s, tpl, cv2.TM_CCOEFF_NORMED)
                if float(res.max()) < thr:
                    continue
                dil = cv2.dilate(res, self._nms_kernel)
                ys, xs = np.where((res >= thr) & (res == dil))
                area = float(th * tw)
                for y, x in zip(ys, xs):
                    score = float(res[y, x])
                    v_sum = float(
                        v_integral[y + th, x + tw]
                        - v_integral[y, x + tw]
                        - v_integral[y + th, x]
                        + v_integral[y, x]
                    )
                    mean_v = v_sum / area
                    # Normalized correlation can match even on nearly black
                    # table grain, especially the dark TwoHand template.
                    # Restriction dims otherwise legible artwork below the
                    # normal brightness floor. Keep the NCC checks below.
                    if mean_v < (10 if restricted and tooltip else 24):
                        continue
                    cx = int(round((x + 0.5 * tw) * inv_sf)) + ox
                    cy = int(round((y + 0.5 * th) * inv_sf)) + oy
                    if tooltip:
                        if not 680 <= cy <= 855 or cx > 1340:
                            continue  # Scoreboard icons and tooltip text.
                        # The moving table and glasses correlate with the
                        # blue CoolOff fragment. Accept weaker matches only
                        # where the last card runs behind the tooltip.
                        edge_cool_off = name == "CoolOff" and 1260 <= cx <= 1320 and cy >= 810 and score >= 0.74
                        if threshold is None and name == "CoolOff" and score < 0.90 and not edge_cool_off:
                            continue
                        min_score = 0.82 if name == "TwoHand" else 0.84
                        if restricted and name == "TwoHand" and cx < 320:
                            min_score = 0.78
                        if threshold is None and score < min_score:
                            # Weak fragments are useful only at the outer edge
                            # of a dense fan. The tooltip itself can match Check.
                            if cx < 1240 or cy < 760:
                                continue
                            if score < 0.76 and not (edge_cool_off or name == "HeavenHell" and cy >= 810
                                                     or name in ("Check", "Blessing") and cy >= 810 and score >= 0.73):
                                continue
                    hits.append((score, name, cx, cy, mean_v >= 68.0))

        hits.sort(key=lambda t: t[0], reverse=True)
        kept: list[DetectedCard] = []
        for score, name, cx, cy, bright in hits:
            if all(abs(cx - k.cx) >= dx_min for k in kept):
                kept.append(DetectedCard(name=name, score=score, cx=cx, cy=cy, bright=bright))
                if max_cards is not None and len(kept) >= max_cards:
                    break

        kept.sort(key=lambda c: c.cx)
        if tooltip and threshold is None and kept and kept[-1].score < 0.84:
            # A passive (e.g. Devil Liver) leaves a one-card gap before
            # the outer Check on the eight-card discard fan.
            edge_check = (max_cards and max_cards >= 8 and len(kept) >= 5 and kept[-1].name == "Check"
                          and kept[-1].score >= 0.80 and kept[-1].cy >= 810
                          and 275 <= kept[-1].cx - kept[-2].cx <= 325)
            if len(kept) == 1 or (kept[-1].cx - kept[-2].cx > 260 and not edge_check):
                kept.pop()
        return kept


def _letterbox_rgb(
    img_rgb: np.ndarray,
    input_h: int,
    input_w: int,
    fill: int = 114,
) -> tuple[np.ndarray, float, int, int]:
    """Centered letterbox matching `libreyolo.preprocess.libreyolo26.letterbox`."""
    h, w = img_rgb.shape[:2]
    ratio = min(input_h / max(1, h), input_w / max(1, w))
    new_h = max(1, round(h * ratio))
    new_w = max(1, round(w * ratio))
    left = (input_w - new_w) // 2
    top = (input_h - new_h) // 2
    resized = (
        cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_h, new_w) != (h, w)
        else img_rgb
    )
    canvas = np.full((input_h, input_w, 3), fill, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, ratio, left, top


def _box_iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
    area_b = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return inter / np.maximum(1e-6, area_a + area_b - inter)


def _nms_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    iou_thres: float,
    *,
    class_agnostic: bool = False,
) -> list[int]:
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _box_iou_xyxy(boxes[i], boxes[rest])
        if class_agnostic:
            mask = ious <= iou_thres
        else:
            mask = (classes[rest] != classes[i]) | (ious <= iou_thres)
        order = rest[mask]
    return keep


class OnnxCardDetector:
    """Fast ONNX Runtime detector for fanned PGST hand cards trained with LibreYOLO."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        providers: list[str] | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> None:
        import onnxruntime as ort

        if model_path is None:
            from assist_vision.hub import resolve_card_detector_onnx_path

            model_path = resolve_card_detector_onnx_path()
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX card detector not found: {path}")

        meta_path = path.with_suffix(".meta.json")
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        if providers is None:
            providers = ["CPUExecutionProvider"]
        self._sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        inp = self._sess.get_inputs()[0]
        self._input_name: str = inp.name

        model_meta = self._sess.get_modelmeta().custom_metadata_map
        if "input_hw" in meta:
            self._input_h, self._input_w = int(meta["input_hw"][0]), int(meta["input_hw"][1])
        else:
            self._input_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 192
            self._input_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 640

        self._fill: int = int(meta.get("letterbox_fill", 114))
        self._conf: float = float(meta.get("default_conf", 0.40) if conf_threshold is None else conf_threshold)
        self._iou: float = float(meta.get("default_iou", 0.50) if iou_threshold is None else iou_threshold)

        if "names" in meta:
            self._names: tuple[str, ...] = tuple(str(x) for x in meta["names"])
        elif "names" in model_meta:
            raw_names = json.loads(model_meta["names"])
            if isinstance(raw_names, dict):
                self._names = tuple(raw_names[str(i)] for i in range(len(raw_names)))
            else:
                self._names = tuple(str(x) for x in raw_names)
        else:
            self._names = CARD_DETECTOR_NAMES

        # Per-class brightness thresholds on the upper-left 65%x65% artwork patch so dark
        # cards (Check, Doping) still classify bright=True when enabled and bright cards
        # (HeavenHell, ResettingShot) classify bright=False when dimmed under Restriction.
        tpl_path = path.parent / "card_templates.npz"
        if not tpl_path.is_file():
            tpl_path = Path(__file__).resolve().parent / "data" / "card_templates.npz"
        self._bright_thresholds: dict[str, float] = _load_class_bright_thresholds(tpl_path)

    def _decode_outputs(
        self,
        outputs: list[np.ndarray],
        conf_thres: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode LibreYOLO26 (`boxes`, `scores`) or single-tensor YOLO (`[1, 4+C, N]`) outputs."""
        if len(outputs) >= 2 and outputs[0].ndim == 3 and outputs[0].shape[-1] == 4:
            boxes = outputs[0][0].astype(np.float32)  # [N, 4] xyxy in input_hw space
            scores_mat = outputs[1][0].astype(np.float32)  # [N, C]
            classes = np.argmax(scores_mat, axis=1)
            scores = scores_mat[np.arange(scores_mat.shape[0]), classes]
            keep = scores >= conf_thres
            return boxes[keep], scores[keep], classes[keep]

        # Standard single-tensor [1, 4+C, N] (cx, cy, w, h, cls...)
        raw = outputs[0][0].astype(np.float32)
        if raw.shape[0] < raw.shape[1]:
            raw = raw.T  # -> [N, 4+C]
        xywh = raw[:, :4]
        scores_mat = raw[:, 4:]
        classes = np.argmax(scores_mat, axis=1)
        scores = scores_mat[np.arange(scores_mat.shape[0]), classes]
        keep = scores >= conf_thres
        if not np.any(keep):
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
        xywh = xywh[keep]
        x1 = xywh[:, 0] - 0.5 * xywh[:, 2]
        y1 = xywh[:, 1] - 0.5 * xywh[:, 3]
        x2 = xywh[:, 0] + 0.5 * xywh[:, 2]
        y2 = xywh[:, 1] + 0.5 * xywh[:, 3]
        return np.stack([x1, y1, x2, y2], axis=1), scores[keep], classes[keep]

    def detect_cards(
        self,
        hand_roi_bgr: np.ndarray,
        roi_origin: tuple[int, int] = (0, 580),
        threshold: float | None = None,
        nms_dx: int | None = None,
        *,
        occluded: bool = False,
        tooltip: bool = False,
        restricted: bool = False,
        max_cards: int | None = None,
    ) -> list[DetectedCard]:
        """Detect visible active trick cards in a hand-band BGR crop."""
        if hand_roi_bgr.size == 0:
            return []

        conf_thres = self._conf if threshold is None else float(threshold)
        if restricted and threshold is None:
            conf_thres = min(conf_thres, 0.30)
        dx_min = (60 if (occluded or (max_cards and max_cards >= 8)) else 72) if nms_dx is None else nms_dx

        h, w = hand_roi_bgr.shape[:2]
        rgb = cv2.cvtColor(hand_roi_bgr, cv2.COLOR_BGR2RGB)
        canvas, ratio, left, top = _letterbox_rgb(rgb, self._input_h, self._input_w, fill=self._fill)
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        outputs = self._sess.run(None, {self._input_name: blob[None, ...]})

        boxes, scores, classes = self._decode_outputs(outputs, conf_thres)
        if boxes.shape[0] == 0:
            return []

        # Map input_hw coordinates back to hand_roi_bgr pixel coordinates
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / ratio, 0.0, float(w))
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / ratio, 0.0, float(h))
        valid = (boxes[:, 2] - boxes[:, 0] >= 16.0) & (boxes[:, 3] - boxes[:, 1] >= 16.0)
        boxes, scores, classes = boxes[valid], scores[valid], classes[valid]
        if boxes.shape[0] == 0:
            return []

        # Class-aware IoU NMS first, then class-agnostic high-overlap suppression for duplicate boxes on same card
        keep = _nms_xyxy(boxes, scores, classes, self._iou, class_agnostic=False)
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        keep2 = _nms_xyxy(boxes, scores, classes, 0.62, class_agnostic=True)
        boxes, scores, classes = boxes[keep2], scores[keep2], classes[keep2]

        ox, oy = roi_origin
        v_channel = hand_roi_bgr.max(axis=2)
        order = np.argsort(scores)[::-1]
        kept: list[DetectedCard] = []
        for idx in order:
            cid = int(classes[idx])
            if not (0 <= cid < len(self._names)):
                continue
            x1, y1, x2, y2 = boxes[idx]
            cx = int(round(0.5 * (x1 + x2))) + ox
            cy = int(round(0.5 * (y1 + y2))) + oy
            if any(abs(cx - k.cx) < dx_min for k in kept):
                continue

            # Measure brightness on the upper-left 65%x65% of the detected artwork
            # (unobstructed by both right-hand fan overlap and lower tooltips).
            ix1 = max(0, int(x1))
            ix2 = min(w, max(ix1 + 1, int(np.ceil(x1 + 0.65 * (x2 - x1)))))
            iy1 = max(0, int(y1))
            iy2 = min(h, max(iy1 + 1, int(np.ceil(y1 + 0.65 * (y2 - y1)))))
            patch_v = v_channel[iy1:iy2, ix1:ix2]
            mean_v = float(patch_v.mean()) if patch_v.size > 0 else 0.0
            card_name = self._names[cid]
            bright_thr = self._bright_thresholds.get(card_name, 68.0)

            kept.append(
                DetectedCard(
                    name=card_name,
                    score=float(scores[idx]),
                    cx=cx,
                    cy=cy,
                    bright=mean_v >= bright_thr,
                )
            )
            if max_cards is not None and len(kept) >= max_cards:
                break

        kept.sort(key=lambda c: c.cx)
        return kept


_DEFAULT_CLASS_BRIGHT_THRESHOLDS: dict[str, float] = {
    "Check": 28.5,
    "TwoHand": 75.0,
    "CoolOff": 83.0,
    "Blessing": 80.5,
    "BellOfConfusion": 91.5,
    "Breakthrough": 79.0,
    "Doping": 34.0,
    "HeavenHell": 107.0,
    "PukeyKiss": 46.5,
    "ResettingShot": 98.0,
    "DevilLiver": 62.5,
    "BadBuzz": 45.0,
}


def _load_class_bright_thresholds(template_path: Path) -> dict[str, float]:
    out = dict(_DEFAULT_CLASS_BRIGHT_THRESHOLDS)
    for archive_path in (template_path, template_path.parent / "passive_templates.npz"):
        if not archive_path.is_file():
            continue
        try:
            data = np.load(archive_path)
            for name in data.files:
                im = data[name]
                h, w = im.shape[:2]
                ul = im[: max(1, int(round(h * 0.65))), : max(1, int(round(w * 0.65)))]
                out[name] = float(ul.max(axis=2).mean()) * 0.69
        except Exception:
            pass
    return out


def default_card_detector_onnx_path(*, download: bool = False) -> Path:
    from assist_vision.hub import resolve_card_detector_onnx_path

    return resolve_card_detector_onnx_path(download=download)


def create_card_detector(
    mode: str = "auto",
    *,
    model_path: str | Path | None = None,
) -> CardMatcher | OnnxCardDetector:
    """Create either `OnnxCardDetector` or legacy `CardMatcher`.

    When `model_path` is omitted and no local `assist_vision/data/card_detector.onnx` exists,
    automatically fetches the model from Hugging Face (`shottrick/card-detector`).
    """
    if mode == "template":
        return CardMatcher()
    from assist_vision.hub import resolve_card_detector_onnx_path

    if mode == "onnx":
        onnx_path = resolve_card_detector_onnx_path(model_path, download=True)
        return OnnxCardDetector(onnx_path)
    if mode == "auto":
        try:
            onnx_path = resolve_card_detector_onnx_path(model_path, download=True)
            if onnx_path.is_file():
                return OnnxCardDetector(onnx_path)
        except Exception as exc:
            warnings.warn(
                f"Failed to load/fetch ONNX card detector ({model_path or 'default'}); falling back to CardMatcher: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return CardMatcher()
        return CardMatcher()
    raise ValueError(f"unknown card detector mode: {mode!r} (expected 'auto', 'onnx', or 'template')")
