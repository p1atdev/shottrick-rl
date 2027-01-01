"""Tests for PublicState PyO3 encoding parity and PPO ONNX export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from shottrick import (
    NUM_ACTIONS,
    OBS_DIM,
    ShotTrickVecEnv,
    encode_public_state,
)
from training.export_onnx import export_checkpoint_to_onnx
from training.ppo import DeepSetsActorCritic, MaskedActorCritic, _arch_metadata


def test_public_state_py_encoding_matches_vec_env_bit_for_bit() -> None:
    env = ShotTrickVecEnv(num_envs=4, seed=101, preset="stage3_full_battle", auto_reset=False)
    obs, masks = env.reset(seed=101)
    rng = np.random.default_rng(7)

    for _ in range(15):
        for i in range(4):
            ps_json = env.export_public_state_json(i)
            ps_dict = json.loads(ps_json)

            obs_from_str, mask_from_str, summary_str = encode_public_state(
                ps_json, preset="stage3_full_battle"
            )
            obs_from_dict, mask_from_dict, summary_dict = encode_public_state(
                ps_dict, preset="stage3_full_battle"
            )

            np.testing.assert_array_equal(obs_from_str, obs[i])
            np.testing.assert_array_equal(obs_from_dict, obs[i])
            np.testing.assert_array_equal(mask_from_str, masks[i])
            np.testing.assert_array_equal(mask_from_dict, masks[i])
            assert summary_str == summary_dict
            assert len(summary_dict["glasses"]) == 3
            assert len(summary_dict["u_pool"]) == 12

        # Step non-terminal slots; reset any finished slots.
        acts = np.zeros(4, dtype=np.int64)
        for i in range(4):
            if not masks[i].any():
                obs_i, mask_i = env.reset_slot(i)
                obs[i] = obs_i
                masks[i] = mask_i
            legal = np.flatnonzero(masks[i])
            acts[i] = int(rng.choice(legal))
        step_out = env.step(acts)
        obs = step_out["obs"]
        masks = step_out["action_masks"]


def test_public_state_py_validation_errors() -> None:
    with pytest.raises(ValueError):
        encode_public_state({"unknown_field": 123})

    with pytest.raises(ValueError):
        encode_public_state({"phase": "PickTwoGlasses", "two_hand_played_lv": 0})

    with pytest.raises(ValueError):
        encode_public_state(
            {
                "phase": "TrickPhase",
                "offered_bottles": ["Water", "Water", "Water"],
                "glasses": [
                    {
                        "original_revealed": "HellSpirytus",
                        "current_revealed": "HellSpirytus",
                        "publicly_revealed": False,
                        "blessing_mult": 1,
                        "rule_mult_applies": True,
                    },
                    {},
                    {},
                ],
            }
        )


@pytest.mark.parametrize("arch_type", ["mlp", "deepsets"])
def test_export_onnx_roundtrip_and_parity(tmp_path: Path, arch_type: str) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    torch.manual_seed(42)
    if arch_type == "mlp":
        model = MaskedActorCritic(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dim=64, num_blocks=1)
    else:
        model = DeepSetsActorCritic(
            obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dim=64, num_blocks=1, glass_dim=32
        )
    ckpt_path = tmp_path / f"{arch_type}.pt"
    onnx_path = tmp_path / f"{arch_type}.onnx"
    torch.save(
        {
            "arch": _arch_metadata(model),
            "model_state_dict": model.state_dict(),
            "config": {"preset": "stage3_full_battle"},
        },
        ckpt_path,
    )

    report = export_checkpoint_to_onnx(
        ckpt_path,
        onnx_path,
        verify=True,
        write_meta_json=True,
    )
    assert onnx_path.is_file()
    assert not Path(f"{onnx_path}.data").exists(), "exported ONNX must be self-contained"
    assert onnx_path.with_suffix(".meta.json").is_file()
    assert report.verified
    assert report.max_logits_abs_diff is not None and report.max_logits_abs_diff < 1e-4
    assert report.max_value_abs_diff is not None and report.max_value_abs_diff < 1e-4
    assert report.greedy_action_match_rate == 1.0
