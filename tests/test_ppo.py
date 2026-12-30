"""Unit and integration tests for Phase 4 Action-Masked PPO."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from shottrick import NUM_ACTIONS, OBS_DIM
from training import (
    DeepSetsActorCritic,
    MaskedActorCritic,
    ModernEntityTransformerActorCritic,
    ModernEntityTransformerBlock,
    PPOConfig,
    PPOPolicy,
    build_model,
    compute_gae,
    evaluate_policy,
    register_model,
    registered_model_types,
    train_ppo,
    unregister_model,
)
from training.train_curriculum import run_curriculum


def test_masked_actor_critic_extreme_logits_fp16_and_autograd():
    # Verify extreme -2e9 logits, fp16/bf16, single legal action, all-False mask, and zero illegal grad.
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        logits = torch.zeros(4, NUM_ACTIONS, dtype=dtype, requires_grad=True)
        with torch.no_grad():
            # Row 0: single legal action with extreme negative logit (-2e9 in fp32 / -60000 in fp16)
            extreme = -60000.0 if dtype == torch.float16 else -2e9
            logits[0, 7] = extreme
            # Row 1: two legal actions
            logits[1, 3] = 1.0
            logits[1, 12] = -1.0
        masks = torch.zeros(4, NUM_ACTIONS, dtype=torch.bool)
        masks[0, 7] = True
        masks[1, [3, 12]] = True
        masks[2, 0] = True
        # Row 3: all-False defensive placeholder

        with torch.autograd.set_detect_anomaly(True):
            probs, log_probs, entropy = MaskedActorCritic.masked_log_probs_and_entropy(logits, masks)
            assert torch.all(torch.isfinite(probs))
            assert torch.all(torch.isfinite(entropy))
            assert abs(entropy[0].item()) < 1e-4
            # Deterministic selection on Row 0 MUST select action 7 even when logit is -2e9!
            _, _, _, masked_logits = MaskedActorCritic._masked_dist_tensors(logits, masks)
            assert masked_logits[0].argmax().item() == 7

            # Backward pass: illegal action logits must receive strictly zero gradient
            loss = (log_probs[1, 3] + entropy[1]).float()
            loss.backward()
            assert logits.grad is not None
            assert torch.all(torch.isfinite(logits.grad))
            illegal_grads = logits.grad[1, ~masks[1]]
            assert torch.all(illegal_grads == 0.0)


def test_truncation_gae_exact_formula_and_max_turns_1_run(tmp_path: Path):
    # Closed-form GAE check: t=0 normal, t=1 truncated with V(final_obs)=0.8 folded into r_1, t=2 new ep
    gamma = 0.99
    lam = 0.95
    v_final = 0.8
    rewards = torch.tensor([[0.0], [0.2 + gamma * v_final], [1.0]], dtype=torch.float32)
    values = torch.tensor([[0.5], [0.6], [0.3]], dtype=torch.float32)
    dones = torch.tensor([[0.0], [1.0], [1.0]], dtype=torch.float32)
    next_val = torch.tensor([0.9], dtype=torch.float32)

    adv, ret = compute_gae(rewards, values, dones, next_val, gamma, lam)
    expected_delta1 = (0.2 + gamma * v_final) - 0.6
    expected_delta0 = (0.0 + gamma * 0.6) - 0.5
    expected_adv0 = expected_delta0 + gamma * lam * expected_delta1
    expected_adv2 = 1.0 - 0.3

    assert abs(adv[1, 0].item() - expected_delta1) < 1e-6
    assert abs(adv[0, 0].item() - expected_adv0) < 1e-6
    assert abs(adv[2, 0].item() - expected_adv2) < 1e-6
    assert abs(ret[0, 0].item() - (expected_adv0 + 0.5)) < 1e-6

    # Integration check: max_turns = 1 exercises batched final_obs truncation path in train_ppo
    base_toml = Path("specs/default_config.toml").read_text(encoding="utf-8")
    trunc_toml = base_toml.replace("max_turns = 100", "max_turns = 1")
    cfg = PPOConfig(
        preset="stage1_basic",
        config_toml=trunc_toml,
        total_timesteps=2048,
        num_envs=32,
        num_steps=32,
        num_minibatches=4,
        update_epochs=2,
        hidden_dim=32,
        num_blocks=1,
        eval_interval_updates=1,
        eval_episodes=32,
        eval_num_envs=16,
        device="cpu",
        save_dir=str(tmp_path / "ppo_trunc"),
    )
    _, metrics = train_ppo(cfg)
    assert metrics.trunc_rate > 0.5


def test_ppo_smoke_training_exact_checkpoint_roundtrip_and_curriculum_handoff(tmp_path: Path):
    cfg = PPOConfig(
        preset="stage1_basic",
        total_timesteps=32_768,
        num_envs=64,
        num_steps=32,
        num_minibatches=4,
        update_epochs=2,
        hidden_dim=64,
        num_blocks=1,
        eval_interval_updates=8,
        eval_episodes=100,
        final_eval_episodes=100,
        eval_num_envs=32,
        eval_seed=100_000,
        final_eval_seed=200_000,
        device="auto",
        save_dir=str(tmp_path / "ppo_smoke"),
    )
    _, metrics = train_ppo(cfg)
    assert metrics.win_rate > 0.65, f"PPO failed to learn stage1_basic: {metrics.win_rate}"
    best_ckpt = tmp_path / "ppo_smoke" / "best.pt"
    assert best_ckpt.exists()

    # Exact bit-identical round-trip with device="auto" on same held-out seed!
    loaded = PPOPolicy.from_checkpoint(best_ckpt, device="auto", deterministic=True)
    re_eval = evaluate_policy(
        loaded, preset="stage1_basic", num_episodes=100, num_envs=32, seed=cfg.final_eval_seed
    )
    assert re_eval.win_rate == metrics.win_rate
    assert re_eval.mean_return == metrics.mean_return

    # Stochastic PPOPolicy must be 100% reproducible given identical eval seed (uses rng)
    stoch = PPOPolicy.from_checkpoint(best_ckpt, device="cpu", deterministic=False)
    s1 = evaluate_policy(stoch, preset="stage1_basic", num_episodes=64, num_envs=16, seed=99)
    s2 = evaluate_policy(stoch, preset="stage1_basic", num_episodes=64, num_envs=16, seed=99)
    assert s1.win_rate == s2.win_rate
    assert s1.mean_return == s2.mean_return

    # Mismatched arch checkpoint load must raise clear ValueError
    bad_cfg = PPOConfig(
        preset="stage2_full_tricks",
        total_timesteps=2048,
        num_envs=32,
        num_steps=32,
        hidden_dim=128,  # Mismatch vs 64
        num_blocks=1,
        load_checkpoint=str(best_ckpt),
        save_dir=str(tmp_path / "bad_arch"),
    )
    with pytest.raises(ValueError, match="arch mismatch"):
        train_ppo(bad_cfg)

    # Curriculum runner smoke test (skip stage 3 via 0 steps)
    rows = run_curriculum(
        save_root=tmp_path / "curr",
        stage_steps=(2048, 2048, 0),
        num_envs=32,
        num_steps=32,
        hidden_dim=32,
        num_blocks=1,
        device="cpu",
        val_episodes=32,
        final_eval_episodes=32,
    )
    # 2 active stages * (3 baselines + 1 PPO) = 8 rows
    assert len(rows) == 8

    # MPS parity check if available
    if torch.backends.mps.is_available():
        loaded_mps = PPOPolicy.from_checkpoint(best_ckpt, device="mps", deterministic=True)
        obs = np.zeros((4, OBS_DIM), dtype=np.float32)
        mask = np.zeros((4, NUM_ACTIONS), dtype=np.bool_)
        mask[:, [0, 2, 4]] = True
        a_cpu = loaded.act(obs, mask, np.random.default_rng(0))
        a_mps = loaded_mps.act(obs, mask, np.random.default_rng(0))
        np.testing.assert_array_equal(a_cpu, a_mps)


def test_custom_model_registry_roundtrip(tmp_path: Path):
    class CustomTestModel(MaskedActorCritic):
        arch_type: str = "custom_test_mlp"

        def __init__(self, *, obs_dim: int, num_actions: int, hidden_dim: int, num_blocks: int, tag: str = "v1") -> None:
            super().__init__(obs_dim=obs_dim, num_actions=num_actions, hidden_dim=hidden_dim, num_blocks=num_blocks)
            self.tag = tag

        def arch_extra_metadata(self) -> dict[str, str]:
            return {"tag": self.tag}

    with pytest.raises(ValueError):
        register_model("mlp", lambda **kw: MaskedActorCritic(**kw))

    register_model(
        "custom_test_mlp",
        lambda *, obs_dim, num_actions, hidden_dim, num_blocks, **kw: CustomTestModel(
            obs_dim=obs_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            tag=str(kw.get("tag", "v1")),
        ),
    )
    try:
        assert "custom_test_mlp" in registered_model_types()
        cfg = PPOConfig(
            preset="stage1_basic",
            arch_type="custom_test_mlp",
            arch_kwargs={"tag": "exp99"},
            total_timesteps=1024,
            num_envs=16,
            num_steps=32,
            num_minibatches=4,
            update_epochs=1,
            hidden_dim=32,
            num_blocks=1,
            eval_interval_updates=1,
            eval_episodes=8,
            final_eval_episodes=8,
            eval_num_envs=8,
            device="cpu",
            save_dir=str(tmp_path / "custom_reg"),
        )
        _, metrics = train_ppo(cfg)
        ckpt = tmp_path / "custom_reg" / "best.pt"
        reloaded = PPOPolicy.from_checkpoint(ckpt, device="cpu", deterministic=True)
        assert isinstance(reloaded.model, CustomTestModel)
        assert reloaded.model.tag == "exp99"
        re_eval = evaluate_policy(
            reloaded, preset="stage1_basic", num_episodes=8, num_envs=8, seed=cfg.final_eval_seed
        )
        assert re_eval.win_rate == metrics.win_rate

        # Mismatched custom extra metadata must be rejected
        with pytest.raises(ValueError, match="arch mismatch"):
            train_ppo(
                PPOConfig(
                    preset="stage1_basic",
                    arch_type="custom_test_mlp",
                    arch_kwargs={"tag": "exp100"},
                    total_timesteps=1024,
                    num_envs=16,
                    num_steps=32,
                    hidden_dim=32,
                    num_blocks=1,
                    load_checkpoint=str(ckpt),
                    save_dir=str(tmp_path / "custom_mismatch"),
                )
            )
    finally:
        unregister_model("custom_test_mlp")

    # Custom DeepSets subclass with non-default glass_dim round-trips cleanly via from_checkpoint
    class CustomDeepSets(DeepSetsActorCritic):
        arch_type: str = "custom_ds"

        def arch_extra_metadata(self) -> dict[str, int]:
            return {"glass_dim": self.glass_dim}

    register_model(
        "custom_ds",
        lambda *, obs_dim, num_actions, hidden_dim, num_blocks, **kw: CustomDeepSets(
            obs_dim=obs_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            glass_dim=int(kw.get("glass_dim", 32)),
        ),
    )
    try:
        ds_cfg = PPOConfig(
            preset="stage1_basic",
            arch_type="custom_ds",
            arch_kwargs={"glass_dim": 48},
            total_timesteps=1024,
            num_envs=16,
            num_steps=32,
            num_minibatches=4,
            update_epochs=1,
            hidden_dim=32,
            num_blocks=1,
            eval_interval_updates=1,
            eval_episodes=8,
            final_eval_episodes=8,
            eval_num_envs=8,
            device="cpu",
            save_dir=str(tmp_path / "custom_ds"),
        )
        train_ppo(ds_cfg)
        reloaded_ds = PPOPolicy.from_checkpoint(tmp_path / "custom_ds" / "best.pt", device="cpu")
        assert isinstance(reloaded_ds.model, CustomDeepSets)
        assert reloaded_ds.model.glass_dim == 48
    finally:
        unregister_model("custom_ds")

    with pytest.raises(ValueError, match="unsupported arch_type"):
        build_model("custom_test_mlp")


def test_deepsets_permutation_equivariance_and_training(tmp_path: Path):
    torch.manual_seed(0)
    model = DeepSetsActorCritic(hidden_dim=64, num_blocks=2, glass_dim=32)
    model.eval()

    obs = torch.randn(4, OBS_DIM)
    with torch.no_grad():
        base_logits, base_val = model(obs)

    pair_to_idx = {(0, 1): 0, (0, 2): 1, (1, 2): 2}
    single_glass_bases = (5, 8, 11, 14, 24, 30)
    for perm in (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    ):
        obs_p = obs.clone()
        for new_g, old_g in enumerate(perm):
            obs_p[:, 106 + new_g * 8 : 106 + (new_g + 1) * 8] = obs[
                :, 106 + old_g * 8 : 106 + (old_g + 1) * 8
            ]
        with torch.no_grad():
            p_logits, p_val = model(obs_p)

        torch.testing.assert_close(p_val, base_val, atol=1e-5, rtol=1e-5)

        expected = base_logits.clone()
        for base in single_glass_bases:
            for new_g, old_g in enumerate(perm):
                expected[:, base + new_g] = base_logits[:, base + old_g]
        for new_pair_idx, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            oa, ob = perm[a], perm[b]
            old_pair_idx = pair_to_idx[(min(oa, ob), max(oa, ob))]
            expected[:, 27 + new_pair_idx] = base_logits[:, 27 + old_pair_idx]
        torch.testing.assert_close(p_logits, expected, atol=1e-5, rtol=1e-5)

    cfg = PPOConfig(
        preset="stage1_basic",
        arch_type="deepsets",
        total_timesteps=2048,
        num_envs=32,
        num_steps=32,
        num_minibatches=4,
        update_epochs=1,
        hidden_dim=64,
        num_blocks=2,
        glass_dim=32,
        eval_interval_updates=1,
        eval_episodes=16,
        final_eval_episodes=16,
        eval_num_envs=16,
        device="cpu",
        save_dir=str(tmp_path / "ds_smoke"),
    )
    _, metrics = train_ppo(cfg)
    ckpt = tmp_path / "ds_smoke" / "best.pt"
    reloaded = PPOPolicy.from_checkpoint(ckpt, device="cpu", deterministic=True)
    assert isinstance(reloaded.model, DeepSetsActorCritic)
    re_eval = evaluate_policy(
        reloaded, preset="stage1_basic", num_episodes=16, num_envs=16, seed=cfg.final_eval_seed
    )
    assert re_eval.win_rate == metrics.win_rate

    # Mismatched glass_dim & cross-arch checkpoint loads must raise ValueError
    with pytest.raises(ValueError, match="arch mismatch"):
        train_ppo(
            PPOConfig(
                preset="stage1_basic",
                arch_type="deepsets",
                total_timesteps=1024,
                num_envs=16,
                num_steps=32,
                hidden_dim=64,
                num_blocks=2,
                glass_dim=64,
                load_checkpoint=str(ckpt),
                save_dir=str(tmp_path / "ds_bad_gdim"),
            )
        )
    with pytest.raises(ValueError, match="arch mismatch"):
        train_ppo(
            PPOConfig(
                preset="stage1_basic",
                arch_type="mlp",
                total_timesteps=1024,
                num_envs=16,
                num_steps=32,
                hidden_dim=64,
                num_blocks=2,
                load_checkpoint=str(ckpt),
                save_dir=str(tmp_path / "ds_cross_arch"),
            )
        )

    # resume=True restores optimizer_state_dict and advances global_step
    train_ppo(
        PPOConfig(
            preset="stage1_basic",
            arch_type="deepsets",
            total_timesteps=1024,
            num_envs=32,
            num_steps=32,
            num_minibatches=4,
            update_epochs=1,
            hidden_dim=64,
            num_blocks=2,
            glass_dim=32,
            eval_interval_updates=1,
            eval_episodes=8,
            final_eval_episodes=8,
            eval_num_envs=8,
            device="cpu",
            load_checkpoint=str(ckpt),
            resume=True,
            save_dir=str(tmp_path / "ds_resume"),
        )
    )

    with pytest.raises(ValueError):
        DeepSetsActorCritic(hidden_dim=64, num_blocks=2, glass_dim=0)
    with pytest.raises(ValueError):
        DeepSetsActorCritic(hidden_dim=0, num_blocks=2, glass_dim=32)
    with pytest.raises(ValueError):
        DeepSetsActorCritic(hidden_dim=64, num_blocks=-1, glass_dim=32)

    # AMP resolver, compile_mode validation, CPU bf16 autocast smoke, and cross-device fused resume
    from training.ppo import resolve_amp_dtype

    assert resolve_amp_dtype("none", torch.device("cpu")) is None
    assert resolve_amp_dtype("auto", torch.device("cpu")) is None
    assert resolve_amp_dtype("bf16", torch.device("cpu")) is torch.bfloat16
    with pytest.raises(ValueError):
        resolve_amp_dtype("fp16", torch.device("cpu"))
    with pytest.raises(ValueError):
        resolve_amp_dtype("bf16", torch.device("mps"))
    with pytest.raises(ValueError):
        resolve_amp_dtype("fp8", torch.device("cpu"))
    with pytest.raises(ValueError, match="compile_mode"):
        train_ppo(
            PPOConfig(
                preset="stage1_basic",
                total_timesteps=1024,
                num_envs=16,
                num_steps=32,
                compile_mode="invalid_mode",
                save_dir=str(tmp_path / "bad_compile_mode"),
            )
        )

    # Simulate resuming a CUDA-saved (`fused=True`) checkpoint on CPU with bf16 autocast
    fused_ckpt_path = tmp_path / "ds_fused_sim.pt"
    raw_ckpt = torch.load(ckpt, map_location="cpu", weights_only=True)
    for pg in raw_ckpt["optimizer_state_dict"]["param_groups"]:
        pg["fused"] = True
    torch.save(raw_ckpt, fused_ckpt_path)

    train_ppo(
        PPOConfig(
            preset="stage1_basic",
            arch_type="deepsets",
            total_timesteps=1024,
            num_envs=32,
            num_steps=32,
            num_minibatches=4,
            update_epochs=1,
            hidden_dim=64,
            num_blocks=2,
            glass_dim=32,
            eval_interval_updates=1,
            eval_episodes=8,
            final_eval_episodes=8,
            eval_num_envs=8,
            device="cpu",
            amp_dtype="bf16",
            load_checkpoint=str(fused_ckpt_path),
            resume=True,
            save_dir=str(tmp_path / "ds_bf16_resume"),
        )
    )


def test_modern_entity_transformer_equivariance_and_training(tmp_path: Path):
    import warnings

    assert "modern_entity_transformer" in registered_model_types()
    with pytest.raises(ValueError):
        register_model("modern_entity_transformer", lambda **kw: ModernEntityTransformerActorCritic(**kw))

    # Default build_model (hidden_dim=256) and v2-M (hidden_dim=192) must work out-of-the-box
    default_m = build_model("modern_entity_transformer")
    assert isinstance(default_m, ModernEntityTransformerActorCritic)
    assert (default_m.hidden_dim, default_m.num_heads, default_m.ffn_dim) == (256, 8, 320)
    m_192 = build_model("modern_entity_transformer", hidden_dim=192, num_blocks=3)
    assert isinstance(m_192, ModernEntityTransformerActorCritic)
    assert (m_192.num_heads, m_192.ffn_dim) == (6, 256)
    assert isinstance(m_192.blocks[0], ModernEntityTransformerBlock)

    torch.manual_seed(0)
    model = build_model(
        "modern_entity_transformer",
        hidden_dim=64,
        num_blocks=2,
    )
    assert isinstance(model, ModernEntityTransformerActorCritic)
    assert (model.num_heads, model.ffn_dim) == (2, 64)
    model.eval()

    obs = torch.randn(4, OBS_DIM)
    with torch.no_grad():
        base_logits, base_val = model(obs)

    pair_to_idx = {(0, 1): 0, (0, 2): 1, (1, 2): 2}
    single_glass_bases = (5, 8, 11, 14, 24, 30)
    for perm in (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    ):
        obs_p = obs.clone()
        for new_g, old_g in enumerate(perm):
            obs_p[:, 106 + new_g * 8 : 106 + (new_g + 1) * 8] = obs[
                :, 106 + old_g * 8 : 106 + (old_g + 1) * 8
            ]
        with torch.no_grad():
            p_logits, p_val = model(obs_p)

        torch.testing.assert_close(p_val, base_val, atol=1e-5, rtol=1e-5)

        expected = base_logits.clone()
        for base in single_glass_bases:
            for new_g, old_g in enumerate(perm):
                expected[:, base + new_g] = base_logits[:, base + old_g]
        for new_pair_idx, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            oa, ob = perm[a], perm[b]
            old_pair_idx = pair_to_idx[(min(oa, ob), max(oa, ob))]
            expected[:, 27 + new_pair_idx] = base_logits[:, 27 + old_pair_idx]
        torch.testing.assert_close(p_logits, expected, atol=1e-5, rtol=1e-5)

    # Built-in smoke train_ppo (default num_heads & ffn_dim, bf16 AMP with zero RMSNorm warnings) + roundtrip
    cfg = PPOConfig(
        preset="stage1_basic",
        arch_type="modern_entity_transformer",
        total_timesteps=2048,
        num_envs=32,
        num_steps=32,
        num_minibatches=4,
        update_epochs=1,
        hidden_dim=64,
        num_blocks=2,
        eval_interval_updates=1,
        eval_episodes=16,
        final_eval_episodes=16,
        eval_num_envs=16,
        device="cpu",
        amp_dtype="bf16",
        save_dir=str(tmp_path / "mtf_smoke"),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, metrics = train_ppo(cfg)
    rms_warns = [w for w in caught if "Mismatch dtype" in str(w.message)]
    assert not rms_warns, f"Unexpected AMP RMSNorm dtype mismatch warnings: {rms_warns}"

    ckpt = tmp_path / "mtf_smoke" / "best.pt"
    reloaded = PPOPolicy.from_checkpoint(ckpt, device="cpu", deterministic=True)
    assert isinstance(reloaded.model, ModernEntityTransformerActorCritic)
    assert (reloaded.model.num_heads, reloaded.model.ffn_dim) == (2, 64)
    re_eval = evaluate_policy(
        reloaded, preset="stage1_basic", num_episodes=16, num_envs=16, seed=cfg.final_eval_seed
    )
    assert re_eval.win_rate == metrics.win_rate
    assert re_eval.mean_return == metrics.mean_return

    # resume=True restores optimizer_state_dict cleanly
    train_ppo(
        PPOConfig(
            preset="stage1_basic",
            arch_type="modern_entity_transformer",
            total_timesteps=1024,
            num_envs=32,
            num_steps=32,
            num_minibatches=4,
            update_epochs=1,
            hidden_dim=64,
            num_blocks=2,
            eval_interval_updates=1,
            eval_episodes=8,
            final_eval_episodes=8,
            eval_num_envs=8,
            device="cpu",
            load_checkpoint=str(ckpt),
            resume=True,
            save_dir=str(tmp_path / "mtf_resume"),
        )
    )

    # Mismatched num_heads or obs_dim or malformed checkpoints must raise ValueError (never KeyError/TypeError)
    with pytest.raises(ValueError, match="arch mismatch"):
        train_ppo(
            PPOConfig(
                preset="stage1_basic",
                arch_type="modern_entity_transformer",
                arch_kwargs={"num_heads": 4, "ffn_dim": 64},
                total_timesteps=1024,
                num_envs=16,
                num_steps=32,
                hidden_dim=64,
                num_blocks=2,
                load_checkpoint=str(ckpt),
                save_dir=str(tmp_path / "mtf_bad_heads"),
            )
        )

    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    for bad_name, bad_payload in (
        ("bad_dim.pt", {"arch": {**raw["arch"], "obs_dim": 134}, "model_state_dict": raw["model_state_dict"]}),
        ("missing_core.pt", {"arch": {"arch_type": "modern_entity_transformer"}, "model_state_dict": raw["model_state_dict"]}),
        ("missing_sd.pt", {"arch": raw["arch"]}),
        ("not_a_dict.pt", [1, 2, 3]),
    ):
        bad_p = tmp_path / bad_name
        torch.save(bad_payload, bad_p)
        with pytest.raises(ValueError):
            PPOPolicy.from_checkpoint(bad_p, device="cpu", deterministic=True)

    # Validation guards
    with pytest.raises(ValueError):
        ModernEntityTransformerActorCritic(hidden_dim=1, num_blocks=1, num_heads=1)
    with pytest.raises(ValueError):
        ModernEntityTransformerActorCritic(hidden_dim=48, num_blocks=1, num_heads=5)
    with pytest.raises(ValueError):
        build_model("modern_entity_transformer", hidden_dim=48, num_blocks=1, unknown_arg=1)
    with pytest.raises(ValueError):
        build_model("modern_entity_transformer", hidden_dim=48, num_blocks=1, num_heads=True)
