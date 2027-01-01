"""Export trained PGST Action-Masked PPO checkpoints (`.pt`) to self-contained ONNX models.

The exported ONNX graph takes a single float32 input:
    - `obs`: shape `[batch, 135]` (`OBS_DIM`)
and produces two float32 outputs:
    - `logits`: raw actor logits, shape `[batch, 48]` (`NUM_ACTIONS`)
    - `value`: critic state value `V(s)`, shape `[batch]`

Action masking is deliberately performed outside the ONNX graph (in Rust `shottrick-assist` or
Python) using exact `-inf` masking over `action_mask[48]` so that masked probabilities remain
bit-clean across all ONNX Runtime versions and execution providers.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from shottrick import NUM_ACTIONS, OBS_DIM, PRESETS, ShotTrickVecEnv
from training.ppo import (
    _CORE_ARCH_KEYS,
    MaskedActorCritic,
    PPOPolicy,
    _arch_metadata,
    _load_compatible_state_dict,
    build_model,
)


class _OnnxExportWrapper(nn.Module):
    """Thin wrapper guaranteeing clean `(logits, value)` tuple outputs for ONNX export."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value = self.model(obs)
        return logits, value


@dataclass
class ExportReport:
    checkpoint: str
    onnx_path: str
    opset: int
    arch: dict[str, Any]
    file_size_bytes: int
    verified: bool
    max_logits_abs_diff: float | None = None
    max_value_abs_diff: float | None = None
    greedy_action_match_rate: float | None = None
    num_verify_samples: int = 0


def load_custom_model_registrations(
    register_modules: list[str] | tuple[str, ...] = (),
    register_files: list[str | Path] | tuple[str | Path, ...] = (),
) -> None:
    """Import custom model modules/files so their `register_model(...)` hooks execute."""
    for mod_name in register_modules:
        importlib.import_module(mod_name)

    for idx, file_path in enumerate(register_files):
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"register-file not found: {path}")
        mod_name = f"_shottrick_export_custom_{idx}_{path.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"failed to create module spec for {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)


def _embed_metadata_and_inline_weights(
    onnx_path: Path,
    metadata: dict[str, str],
) -> None:
    """Inline any external tensor data and attach `shottrick.*` metadata props into one `.onnx` file."""
    import onnx

    proto = onnx.load(str(onnx_path), load_external_data=True)
    existing = {p.key: p for p in proto.metadata_props}
    for k, v in metadata.items():
        if k in existing:
            existing[k].value = v
        else:
            prop = proto.metadata_props.add()
            prop.key = k
            prop.value = v

    tmp_path = onnx_path.with_suffix(onnx_path.suffix + ".tmp")
    onnx.save_model(proto, str(tmp_path), save_as_external_data=False)
    tmp_path.replace(onnx_path)

    # Clean up any external data sidecar created during initial export.
    sidecar = Path(f"{onnx_path}.data")
    if sidecar.exists():
        sidecar.unlink()

    onnx.checker.check_model(str(onnx_path))


def verify_onnx_parity(
    policy: PPOPolicy,
    onnx_path: str | Path,
    *,
    preset: str = "stage3_full_battle",
    num_env_samples: int = 64,
    num_random_samples: int = 16,
    atol: float = 1e-4,
    seed: int = 12345,
) -> tuple[float, float, float, int]:
    """Verify numerical & greedy-action parity between PyTorch `policy` and exported ONNX model."""
    import onnxruntime as ort

    rng = np.random.default_rng(seed)
    resolved_preset = preset if preset in PRESETS else "stage3_full_battle"

    # Collect real environment observations & legal action masks.
    env = ShotTrickVecEnv(num_envs=num_env_samples, seed=seed, preset=resolved_preset)
    obs_env, masks_env = env.reset(seed=seed)
    # Step a few times so we cover BottleDecision, TrickPhase, PickOneGlass, etc.
    for _ in range(3):
        u = np.where(masks_env, rng.random(masks_env.shape) + 1.0, -1.0)
        acts = u.argmax(axis=1).astype(np.int64)
        step_out = env.step(acts)
        obs_env = step_out["obs"]
        masks_env = step_out["action_masks"]

    obs_rand = rng.normal(0.0, 0.5, size=(num_random_samples, OBS_DIM)).astype(np.float32)
    masks_rand = np.ones((num_random_samples, NUM_ACTIONS), dtype=np.bool_)

    obs_all = np.ascontiguousarray(np.concatenate([obs_env, obs_rand], axis=0), dtype=np.float32)
    masks_all = np.ascontiguousarray(np.concatenate([masks_env, masks_rand], axis=0), dtype=np.bool_)

    with torch.no_grad():
        obs_t = torch.from_numpy(obs_all)
        pt_logits_t, pt_value_t = policy.model(obs_t)
        pt_logits = pt_logits_t.cpu().numpy()
        pt_value = pt_value_t.cpu().numpy()
        _, _, _, pt_masked = MaskedActorCritic._masked_dist_tensors(
            pt_logits_t, torch.from_numpy(masks_all)
        )
        pt_greedy = pt_masked.argmax(dim=-1).cpu().numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits, ort_value = sess.run(["logits", "value"], {"obs": obs_all})

    if ort_logits.shape != pt_logits.shape:
        raise AssertionError(
            f"ONNX logits shape mismatch: got {ort_logits.shape}, expected {pt_logits.shape}"
        )
    if ort_value.shape != pt_value.shape:
        raise AssertionError(
            f"ONNX value shape mismatch: got {ort_value.shape}, expected {pt_value.shape}"
        )

    max_logits_diff = float(np.max(np.abs(ort_logits - pt_logits)))
    max_value_diff = float(np.max(np.abs(ort_value - pt_value)))

    masked_ort = np.where(masks_all, ort_logits, -np.inf)
    ort_greedy = masked_ort.argmax(axis=-1)
    greedy_match = float(np.mean(ort_greedy == pt_greedy))

    if not np.isfinite(max_logits_diff) or max_logits_diff > atol:
        raise AssertionError(
            f"ONNX logits parity check failed: max_abs_diff={max_logits_diff:.6e} > atol={atol}"
        )
    if not np.isfinite(max_value_diff) or max_value_diff > atol:
        raise AssertionError(
            f"ONNX value parity check failed: max_abs_diff={max_value_diff:.6e} > atol={atol}"
        )

    # Also verify single-sample (batch=1) dynamic axis execution.
    ort_l1, ort_v1 = sess.run(["logits", "value"], {"obs": obs_all[:1]})
    if ort_l1.shape != (1, NUM_ACTIONS) or ort_v1.shape != (1,):
        raise AssertionError(
            f"ONNX batch=1 output shapes unexpected: logits={ort_l1.shape}, value={ort_v1.shape}"
        )

    return max_logits_diff, max_value_diff, greedy_match, int(obs_all.shape[0])


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    out_path: str | Path,
    *,
    opset: int = 18,
    verify: bool = True,
    atol: float = 1e-4,
    write_meta_json: bool = False,
    register_modules: list[str] | tuple[str, ...] = (),
    register_files: list[str | Path] | tuple[str | Path, ...] = (),
) -> ExportReport:
    """Load a PGST PPO `.pt` checkpoint and export a self-contained ONNX inference graph."""
    load_custom_model_registrations(register_modules, register_files)

    ckpt_path = Path(checkpoint_path).resolve()
    onnx_path = Path(out_path).resolve()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ckpt_arch = raw_ckpt.get("arch")
    if not isinstance(ckpt_arch, dict):
        raise ValueError(f"invalid checkpoint: missing arch metadata in {ckpt_path}")
    arch_type = ckpt_arch.get("arch_type", "mlp")
    extra_keys = {k: v for k, v in ckpt_arch.items() if k not in _CORE_ARCH_KEYS}
    model = build_model(
        arch_type,
        obs_dim=OBS_DIM,
        num_actions=NUM_ACTIONS,
        hidden_dim=ckpt_arch["hidden_dim"],
        num_blocks=ckpt_arch["num_blocks"],
        **extra_keys,
    )
    _load_compatible_state_dict(model, raw_ckpt)
    model.eval()
    policy = PPOPolicy(model, device="cpu", deterministic=True, name=ckpt_path.stem)
    arch = _arch_metadata(policy.model)

    wrapper = _OnnxExportWrapper(policy.model).eval()
    dummy_obs = torch.zeros((2, OBS_DIM), dtype=torch.float32)

    # Validate output shapes & dtypes upfront (even when --no-verify is passed).
    with torch.no_grad():
        check_logits, check_value = wrapper(dummy_obs)
    if check_logits.shape != (2, NUM_ACTIONS) or check_logits.dtype != torch.float32:
        raise ValueError(
            f"model logits must be float32[B, {NUM_ACTIONS}], got {check_logits.dtype}{tuple(check_logits.shape)}"
        )
    if check_value.shape != (2,) or check_value.dtype != torch.float32:
        raise ValueError(
            f"model value must be float32[B], got {check_value.dtype}{tuple(check_value.shape)}"
        )

    batch_dim = torch.export.Dim("batch", min=1, max=4096)
    torch.onnx.export(
        wrapper,
        (dummy_obs,),
        str(onnx_path),
        input_names=["obs"],
        output_names=["logits", "value"],
        dynamic_shapes={"obs": {0: batch_dim}},
        opset_version=opset,
        dynamo=True,
        external_data=False,
    )

    preset_name = ""
    cfg_meta = raw_ckpt.get("config")
    if isinstance(cfg_meta, dict) and isinstance(cfg_meta.get("preset"), str):
        preset_name = cfg_meta["preset"]

    metadata = {
        "shottrick.format_version": "1",
        "shottrick.arch_type": str(arch.get("arch_type", "unknown")),
        "shottrick.obs_dim": str(OBS_DIM),
        "shottrick.num_actions": str(NUM_ACTIONS),
        "shottrick.checkpoint": ckpt_path.name,
        "shottrick.preset": preset_name,
        "shottrick.arch_json": json.dumps(arch, sort_keys=True),
    }
    _embed_metadata_and_inline_weights(onnx_path, metadata)

    max_l: float | None = None
    max_v: float | None = None
    match_rate: float | None = None
    n_samples = 0
    if verify:
        max_l, max_v, match_rate, n_samples = verify_onnx_parity(
            policy,
            onnx_path,
            preset=preset_name or "stage3_full_battle",
            atol=atol,
        )

    report = ExportReport(
        checkpoint=str(ckpt_path),
        onnx_path=str(onnx_path),
        opset=opset,
        arch=arch,
        file_size_bytes=onnx_path.stat().st_size,
        verified=verify,
        max_logits_abs_diff=max_l,
        max_value_abs_diff=max_v,
        greedy_action_match_rate=match_rate,
        num_verify_samples=n_samples,
    )

    if write_meta_json:
        meta_path = onnx_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a trained PGST PPO checkpoint (.pt) to a self-contained ONNX model."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to PPO .pt checkpoint.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .onnx path (defaults to <checkpoint_stem>.onnx beside checkpoint).",
    )
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version (default: 18).")
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Max absolute tolerance for PyTorch vs ONNX Runtime verification.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip ONNX Runtime numerical parity verification.",
    )
    parser.add_argument(
        "--write-meta-json",
        action="store_true",
        help="Also write a <out>.meta.json sidecar report.",
    )
    parser.add_argument(
        "--register-module",
        action="append",
        default=[],
        help="Importable Python module registering custom model architectures (repeatable).",
    )
    parser.add_argument(
        "--register-file",
        action="append",
        default=[],
        help="Path to a Python file registering custom model architectures (repeatable).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_path = args.out or args.checkpoint.with_suffix(".onnx")
    report = export_checkpoint_to_onnx(
        args.checkpoint,
        out_path,
        opset=args.opset,
        verify=not args.no_verify,
        atol=args.atol,
        write_meta_json=args.write_meta_json,
        register_modules=args.register_module,
        register_files=args.register_file,
    )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
