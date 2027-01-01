"""Export a trained LibreYOLO card detector checkpoint to ONNX + metadata JSON and verify parity."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort

from training.vision import CARD_CLASS_NAMES as ACTIVE_TRICK_NAMES, DEFAULT_INPUT_HW


def export_card_detector_onnx(
    weights_path: Path,
    out_onnx: Path,
    *,
    input_hw: tuple[int, int] = DEFAULT_INPUT_HW,
    conf_threshold: float = 0.40,
    iou_threshold: float = 0.45,
    opset: int = 17,
    simplify: bool = False,
    verify: bool = True,
) -> tuple[Path, Path]:
    """Export a LibreYOLO `.pt` checkpoint to static ONNX and write sibling `.meta.json`."""
    from libreyolo import LibreYOLO

    out_onnx = out_onnx.resolve()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_onnx.with_suffix(".meta.json")

    model = LibreYOLO(str(weights_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=input_hw,
            output_path=str(out_onnx),
            opset=opset,
            dynamic=False,
            simplify=simplify,
            half=False,
        )
    )
    if exported.resolve() != out_onnx:
        shutil.move(str(exported), str(out_onnx))

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    outs = sess.get_outputs()
    model_meta = sess.get_modelmeta().custom_metadata_map

    in_h, in_w = int(inp.shape[2]), int(inp.shape[3])
    names = list(ACTIVE_TRICK_NAMES)
    if "names" in model_meta:
        raw_names = json.loads(model_meta["names"])
        if isinstance(raw_names, dict):
            names = [raw_names[str(i)] for i in range(len(raw_names))]
        elif isinstance(raw_names, list):
            names = [str(x) for x in raw_names]

    max_diff: float | None = None
    if verify:
        import torch

        rng = np.random.default_rng(0)
        dummy_np = rng.random((1, 3, in_h, in_w), dtype=np.float32)
        ort_out = sess.run(None, {inp.name: dummy_np})
        model.model.eval().cpu()
        with torch.no_grad():
            pt_raw = model.model(torch.from_numpy(dummy_np))
        if isinstance(pt_raw, (tuple, list)):
            pt_list = [t.detach().cpu().numpy() for t in pt_raw[: len(ort_out)]]
        elif isinstance(pt_raw, dict):
            pt_list = [pt_raw[o.name].detach().cpu().numpy() for o in outs if o.name in pt_raw]
        else:
            pt_list = [pt_raw.detach().cpu().numpy()]
        if len(pt_list) == len(ort_out):
            max_diff = max(
                float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))
                for a, b in zip(pt_list, ort_out)
            )

    meta = {
        "schema_version": 1,
        "model_family": model_meta.get("model_family", "libreyolo26"),
        "model_size": model_meta.get("model_size", "n"),
        "libreyolo_version": model_meta.get("libreyolo_version", ""),
        "input_name": inp.name,
        "input_hw": [in_h, in_w],
        "output_names": [o.name for o in outs],
        "output_shapes": [list(o.shape) for o in outs],
        "letterbox_fill": 114,
        "color_space": "RGB",
        "scale_01": True,
        "names": names,
        "default_conf": conf_threshold,
        "default_iou": iou_threshold,
        "verify_max_abs_diff": max_diff,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_onnx, meta_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a LibreYOLO card detector checkpoint to ONNX.")
    parser.add_argument("--weights", type=Path, required=True, help="Trained LibreYOLO .pt checkpoint.")
    parser.add_argument("--out", type=Path, required=True, help="Output .onnx path.")
    parser.add_argument("--imgsz-h", type=int, default=DEFAULT_INPUT_HW[0], help="Input height (multiple of 32).")
    parser.add_argument("--imgsz-w", type=int, default=DEFAULT_INPUT_HW[1], help="Input width (multiple of 32).")
    parser.add_argument("--conf", type=float, default=0.40, help="Default confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="Default NMS IoU threshold.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset.")
    parser.add_argument("--simplify", action="store_true", help="Run onnxsim simplification.")
    parser.add_argument("--no-verify", action="store_true", help="Skip PyTorch vs ORT parity check.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    onnx_path, meta_path = export_card_detector_onnx(
        args.weights,
        args.out,
        input_hw=(args.imgsz_h, args.imgsz_w),
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        opset=args.opset,
        simplify=args.simplify,
        verify=not args.no_verify,
    )
    print(f"[export] ONNX: {onnx_path}")
    print(f"[export] Meta: {meta_path}")
    print(meta_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
