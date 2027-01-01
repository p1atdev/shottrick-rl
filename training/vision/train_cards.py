"""End-to-end LibreYOLO training driver for PGST trick card detection."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from training.vision import DEFAULT_INPUT_HW
from training.vision.export_cards_onnx import export_card_detector_onnx
from training.vision.synth import generate_dataset


def _find_best_checkpoint(run_dir: Path) -> Path:
    for candidate in (
        run_dir / "weights" / "best.pt",
        run_dir / "best.pt",
        run_dir / "weights" / "last.pt",
        run_dir / "last.pt",
    ):
        if candidate.is_file():
            return candidate
    pts = sorted(run_dir.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pts:
        raise FileNotFoundError(f"no .pt checkpoint found under {run_dir}")
    return pts[0]


def train_cards(
    exp_dir: Path,
    *,
    base_model: str = "LibreYOLO26n.pt",
    dataset_yaml: Path | None = None,
    num_train: int = 10000,
    num_val: int = 1000,
    assets_dir: Path | None = None,
    bg_dir: Path | None = None,
    epochs: int = 40,
    batch: int = 64,
    imgsz: tuple[int, int] = DEFAULT_INPUT_HW,
    lr0: float = 0.0008,
    device: str = "0",
    workers: int = 8,
    seed: int = 42,
    out_onnx: Path | None = None,
) -> dict:
    from libreyolo import LibreYOLO

    exp_dir = exp_dir.resolve()
    exp_dir.mkdir(parents=True, exist_ok=True)

    if dataset_yaml is None:
        dataset_dir = exp_dir / "dataset"
        t0 = time.perf_counter()
        dataset_yaml = generate_dataset(
            dataset_dir,
            assets_dir=assets_dir,
            bg_dir=bg_dir,
            num_train=num_train,
            num_val=num_val,
            seed=seed,
            workers=workers,
        )
        print(f"[train_cards] generated synthetic dataset in {time.perf_counter() - t0:.1f}s -> {dataset_yaml}")

    model = LibreYOLO(base_model)
    project_dir = exp_dir / "checkpoints"
    run_name = "libreyolo26n_cards"

    t_train = time.perf_counter()
    train_kwargs = dict(
        data=str(dataset_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        lr0=lr0,
        device=device,
        workers=workers,
        seed=seed,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        # Card artwork is asymmetric — never horizontally flip!
        flip_prob=0.0,
        flipud=0.0,
        # Synthetic data already models realistic fans/occlusions; keep mosaic light.
        mosaic_prob=0.15,
        hsv_prob=0.6,
        translate=0.08,
        no_aug_epochs=min(10, max(3, epochs // 4)),
        eval_interval=2,
        amp=True,
    )
    print(f"[train_cards] launching LibreYOLO.train({base_model}) imgsz={imgsz} epochs={epochs} batch={batch}")
    metrics = model.train(**train_kwargs)
    train_sec = time.perf_counter() - t_train
    print(f"[train_cards] training finished in {train_sec:.1f}s")

    run_dir = project_dir / run_name
    best_pt = _find_best_checkpoint(run_dir)
    print(f"[train_cards] best checkpoint: {best_pt}")

    val_model = LibreYOLO(str(best_pt))
    val_metrics = val_model.val(data=str(dataset_yaml), imgsz=imgsz, batch=batch, device=device, workers=workers)

    export_target = out_onnx if out_onnx is not None else (exp_dir / "artifacts" / "card_detector.onnx")
    onnx_path, meta_path = export_card_detector_onnx(best_pt, export_target, input_hw=imgsz)

    summary = {
        "base_model": base_model,
        "imgsz": list(imgsz),
        "epochs": epochs,
        "batch": batch,
        "train_sec": round(train_sec, 2),
        "best_pt": str(best_pt),
        "onnx_path": str(onnx_path),
        "meta_path": str(meta_path),
        "train_metrics": _json_safe(metrics),
        "val_metrics": _json_safe(val_metrics),
    }
    summary_path = exp_dir / "artifacts" / "train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[train_cards] summary saved -> {summary_path}")
    return summary


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a LibreYOLO card detector on synthetic PGST hands.")
    parser.add_argument("--exp-dir", type=Path, required=True, help="Experiment directory (e.g. exp/0013_card_detector).")
    parser.add_argument("--base-model", type=str, default="LibreYOLO26n.pt", help="Base LibreYOLO checkpoint.")
    parser.add_argument("--data", type=Path, default=None, help="Existing dataset.yaml (skips generation if set).")
    parser.add_argument("--assets-dir", type=Path, default=None, help="Extracted real PGST raw_assets directory.")
    parser.add_argument("--bg-dir", type=Path, default=None, help="Optional real background images directory.")
    parser.add_argument("--train", type=int, default=10000, help="Number of synthetic train images.")
    parser.add_argument("--val", type=int, default=1000, help="Number of synthetic val images.")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs.")
    parser.add_argument("--batch", type=int, default=64, help="Batch size.")
    parser.add_argument("--imgsz-h", type=int, default=DEFAULT_INPUT_HW[0], help="Input height.")
    parser.add_argument("--imgsz-w", type=int, default=DEFAULT_INPUT_HW[1], help="Input width.")
    parser.add_argument("--lr0", type=float, default=0.0008, help="Initial learning rate.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device or cpu.")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader/synth workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out-onnx", type=Path, default=None, help="Optional explicit output .onnx path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train_cards(
        args.exp_dir,
        base_model=args.base_model,
        dataset_yaml=args.data,
        num_train=args.train,
        num_val=args.val,
        assets_dir=args.assets_dir,
        bg_dir=args.bg_dir,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=(args.imgsz_h, args.imgsz_w),
        lr0=args.lr0,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        out_onnx=args.out_onnx,
    )


if __name__ == "__main__":
    main()
