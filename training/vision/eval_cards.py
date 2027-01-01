"""Evaluate and benchmark OnnxCardDetector vs template CardMatcher on synthetic or real datasets."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from assist_vision.cards import CARD_DETECTOR_NAMES, CardMatcher, DetectedCard, OnnxCardDetector


def _load_yolo_labels(label_path: Path, img_w: int, img_h: int) -> list[tuple[str, float, float]]:
    """Load `(name, cx, cy)` ground truth centers from a YOLO `.txt` label file."""
    if not label_path.is_file():
        return []
    out: list[tuple[str, float, float]] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        if 0 <= cid < len(CARD_DETECTOR_NAMES):
            cx = float(parts[1]) * img_w
            cy = float(parts[2]) * img_h
            out.append((CARD_DETECTOR_NAMES[cid], cx, cy))
    return out


def _match_predictions(
    gt: list[tuple[str, float, float]],
    preds: list[DetectedCard],
    *,
    max_dist_px: float = 75.0,
) -> tuple[int, int, int, Counter[str], Counter[str], Counter[str]]:
    """Greedy nearest-center matching between GT cards and predicted cards."""
    used_gt: set[int] = set()
    tp = 0
    fp = 0
    tp_cls: Counter[str] = Counter()
    fp_cls: Counter[str] = Counter()
    fn_cls: Counter[str] = Counter()

    for pred in sorted(preds, key=lambda c: c.score, reverse=True):
        best_idx = -1
        best_d = max_dist_px
        for idx, (gname, gcx, gcy) in enumerate(gt):
            if idx in used_gt or gname != pred.name:
                continue
            d = float(np.hypot(pred.cx - gcx, pred.cy - gcy))
            if d <= best_d:
                best_d = d
                best_idx = idx
        if best_idx >= 0:
            used_gt.add(best_idx)
            tp += 1
            tp_cls[pred.name] += 1
        else:
            fp += 1
            fp_cls[pred.name] += 1

    fn = 0
    for idx, (gname, _, _) in enumerate(gt):
        if idx not in used_gt:
            fn += 1
            fn_cls[gname] += 1

    return tp, fp, fn, tp_cls, fp_cls, fn_cls


def evaluate_detector(
    detector,
    images_dir: Path,
    labels_dir: Path,
    *,
    limit: int | None = None,
    conf: float | None = None,
    vis_dir: Path | None = None,
    max_vis: int = 16,
) -> dict:
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    if limit is not None:
        image_paths = image_paths[:limit]

    total_tp = total_fp = total_fn = 0
    exact_hand_matches = 0
    tp_cls: Counter[str] = Counter()
    fp_cls: Counter[str] = Counter()
    fn_cls: Counter[str] = Counter()
    latencies_ms: list[float] = []
    vis_saved = 0

    if vis_dir is not None:
        vis_dir.mkdir(parents=True, exist_ok=True)

    for img_path in image_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = _load_yolo_labels(labels_dir / f"{img_path.stem}.txt", w, h)

        t0 = time.perf_counter()
        preds = detector.detect_cards(img, roi_origin=(0, 0), threshold=conf)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        tp, fp, fn, c_tp, c_fp, c_fn = _match_predictions(gt, preds)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        tp_cls += c_tp
        fp_cls += c_fp
        fn_cls += c_fn

        gt_counts = Counter(name for name, _, _ in gt)
        pred_counts = Counter(c.name for c in preds)
        exact = gt_counts == pred_counts
        if exact:
            exact_hand_matches += 1
        elif vis_dir is not None and vis_saved < max_vis:
            vis = img.copy()
            for gname, gcx, gcy in gt:
                cv2.circle(vis, (int(gcx), int(gcy)), 8, (0, 255, 0), 2)
                cv2.putText(vis, f"GT:{gname[:6]}", (int(gcx) - 35, max(16, int(gcy) - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            for p in preds:
                cv2.circle(vis, (p.cx, p.cy), 5, (0, 80, 255), -1)
                cv2.putText(vis, f"P:{p.name[:6]} {p.score:.2f}", (p.cx - 35, min(h - 6, p.cy + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(vis_dir / f"err_{vis_saved:02d}_{img_path.stem}.png"), vis)
            vis_saved += 1

    n = max(1, len(latencies_ms))
    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    per_class = {}
    for name in CARD_DETECTOR_NAMES:
        c_tp = tp_cls[name]
        c_fp = fp_cls[name]
        c_fn = fn_cls[name]
        p = c_tp / max(1, c_tp + c_fp)
        r = c_tp / max(1, c_tp + c_fn)
        per_class[name] = {
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
        }

    return {
        "images": len(latencies_ms),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_hand_acc": round(exact_hand_matches / n, 4),
        "mean_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 2),
        "per_class": per_class,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate OnnxCardDetector vs template CardMatcher.")
    parser.add_argument("--images", type=Path, required=True, help="Validation images directory.")
    parser.add_argument("--labels", type=Path, required=True, help="Validation YOLO labels directory.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to card_detector.onnx.")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max images to evaluate.")
    parser.add_argument("--compare-template", action="store_true", help="Also benchmark legacy CardMatcher.")
    parser.add_argument("--vis-dir", type=Path, default=None, help="Save mispredicted examples here.")
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON report here.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    onnx_det = OnnxCardDetector(args.onnx)
    report: dict = {
        "onnx": evaluate_detector(
            onnx_det,
            args.images,
            args.labels,
            limit=args.limit,
            conf=args.conf,
            vis_dir=args.vis_dir,
        )
    }
    if args.compare_template:
        tpl_det = CardMatcher()
        report["template"] = evaluate_detector(
            tpl_det,
            args.images,
            args.labels,
            limit=args.limit,
        )
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    print(txt)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
