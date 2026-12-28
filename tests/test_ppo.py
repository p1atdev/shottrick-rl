"""Unit and integration tests for Phase 4 Action-Masked PPO."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from shottrick import NUM_ACTIONS, OBS_DIM
from training import (
    DeepSetsActorCritic,
    EntityTransformerActorCritic,
    MaskedActorCritic,
    PPOConfig,
    PPOPolicy,
    build_model,
    compute_gae,
    evaluate_policy,
    train_ppo,
)
from training.train_asymmetric import BENCHMARK_PRESETS, run_asymmetric_training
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

    # Asymmetric DR runner smoke test + missing compare_checkpoint error check
    with pytest.raises(FileNotFoundError):
        run_asymmetric_training(
            save_dir=tmp_path / "asym_missing",
            compare_checkpoint=str(tmp_path / "does_not_exist.pt"),
            total_timesteps=1024,
            num_envs=16,
            num_steps=32,
            hidden_dim=32,
            num_blocks=1,
            device="cpu",
            val_episodes=8,
            final_eval_episodes=8,
        )

    asym_rows = run_asymmetric_training(
        save_dir=tmp_path / "asym_ok",
        total_timesteps=1024,
        num_envs=16,
        num_steps=32,
        hidden_dim=32,
        num_blocks=1,
        device="cpu",
        val_episodes=8,
        final_eval_episodes=8,
    )
    # 6 benchmark presets * (3 baselines + 1 PPO) = 24 rows
    assert len(asym_rows) == len(BENCHMARK_PRESETS) * 4

    # MPS parity check if available
    if torch.backends.mps.is_available():
        loaded_mps = PPOPolicy.from_checkpoint(best_ckpt, device="mps", deterministic=True)
        obs = np.zeros((4, OBS_DIM), dtype=np.float32)
        mask = np.zeros((4, NUM_ACTIONS), dtype=np.bool_)
        mask[:, [0, 2, 4]] = True
        a_cpu = loaded.act(obs, mask, np.random.default_rng(0))
        a_mps = loaded_mps.act(obs, mask, np.random.default_rng(0))
        np.testing.assert_array_equal(a_cpu, a_mps)


def test_entity_transformer_permutation_equivariance_and_training(tmp_path: Path):
    torch.manual_seed(0)
    model = EntityTransformerActorCritic(hidden_dim=64, num_blocks=2, num_heads=4)
    model.eval()

    obs = torch.randn(4, OBS_DIM)
    with torch.no_grad():
        base_logits, base_val = model(obs)

    # Check all 6 glass permutations pi in S_3:
    # perm[new_g] = old_g means glass slot `new_g` receives old glass `old_g`.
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
            obs_p[:, 105 + new_g * 8 : 105 + (new_g + 1) * 8] = obs[
                :, 105 + old_g * 8 : 105 + (old_g + 1) * 8
            ]
        with torch.no_grad():
            p_logits, p_val = model(obs_p)

        # Value must be strictly permutation-invariant
        torch.testing.assert_close(p_val, base_val, atol=1e-5, rtol=1e-5)

        # Build expected permuted action logits
        expected = base_logits.clone()
        for base in single_glass_bases:
            for new_g, old_g in enumerate(perm):
                expected[:, base + new_g] = base_logits[:, base + old_g]
        for new_pair_idx, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            oa, ob = perm[a], perm[b]
            old_pair_idx = pair_to_idx[(min(oa, ob), max(oa, ob))]
            expected[:, 27 + new_pair_idx] = base_logits[:, 27 + old_pair_idx]
        torch.testing.assert_close(p_logits, expected, atol=1e-5, rtol=1e-5)

    # Smoke train + checkpoint save/reload via PPOPolicy.from_checkpoint
    cfg = PPOConfig(
        preset="stage1_basic",
        arch_type="entity_transformer",
        total_timesteps=2048,
        num_envs=32,
        num_steps=32,
        num_minibatches=4,
        update_epochs=1,
        hidden_dim=64,
        num_blocks=2,
        num_heads=4,
        eval_interval_updates=1,
        eval_episodes=16,
        final_eval_episodes=16,
        eval_num_envs=16,
        device="cpu",
        save_dir=str(tmp_path / "et_smoke"),
    )
    _, metrics = train_ppo(cfg)
    ckpt = tmp_path / "et_smoke" / "best.pt"
    reloaded = PPOPolicy.from_checkpoint(ckpt, device="cpu", deterministic=True)
    assert isinstance(reloaded.model, EntityTransformerActorCritic)
    re_eval = evaluate_policy(
        reloaded, preset="stage1_basic", num_episodes=16, num_envs=16, seed=cfg.final_eval_seed
    )
    assert re_eval.win_rate == metrics.win_rate

    # Cross-architecture checkpoint load must fail clearly
    mlp_cfg = PPOConfig(
        preset="stage1_basic",
        arch_type="mlp",
        total_timesteps=1024,
        num_envs=16,
        num_steps=32,
        hidden_dim=64,
        num_blocks=2,
        load_checkpoint=str(ckpt),
        save_dir=str(tmp_path / "cross_arch"),
    )
    with pytest.raises(ValueError, match="arch mismatch"):
        train_ppo(mlp_cfg)

    # Same arch_type & hidden_dim but mismatched num_heads must also fail clearly
    bad_heads_cfg = PPOConfig(
        preset="stage1_basic",
        arch_type="entity_transformer",
        total_timesteps=1024,
        num_envs=16,
        num_steps=32,
        hidden_dim=64,
        num_blocks=2,
        num_heads=8,
        load_checkpoint=str(ckpt),
        save_dir=str(tmp_path / "bad_heads"),
    )
    with pytest.raises(ValueError, match="arch mismatch"):
        train_ppo(bad_heads_cfg)

    # resume=True on matching EntityTransformer checkpoint restores optimizer & global_step
    resume_cfg = PPOConfig(
        preset="stage1_basic",
        arch_type="entity_transformer",
        total_timesteps=1024,
        num_envs=32,
        num_steps=32,
        num_minibatches=4,
        update_epochs=1,
        hidden_dim=64,
        num_blocks=2,
        num_heads=4,
        eval_interval_updates=1,
        eval_episodes=8,
        final_eval_episodes=8,
        eval_num_envs=8,
        device="cpu",
        load_checkpoint=str(ckpt),
        resume=True,
        save_dir=str(tmp_path / "et_resume"),
    )
    train_ppo(resume_cfg)

    # Invalid constructor bounds & unsupported arch_type
    with pytest.raises(ValueError):
        EntityTransformerActorCritic(hidden_dim=64, num_blocks=2, num_heads=0)
    with pytest.raises(ValueError):
        EntityTransformerActorCritic(hidden_dim=64, num_blocks=2, num_heads=-4)
    with pytest.raises(ValueError):
        EntityTransformerActorCritic(hidden_dim=0, num_blocks=2, num_heads=4)
    with pytest.raises(ValueError):
        EntityTransformerActorCritic(hidden_dim=64, num_blocks=-1, num_heads=4)
    with pytest.raises(ValueError, match="unsupported arch_type"):
        build_model("unknown_arch")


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
            obs_p[:, 105 + new_g * 8 : 105 + (new_g + 1) * 8] = obs[
                :, 105 + old_g * 8 : 105 + (old_g + 1) * 8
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
