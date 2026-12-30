"""Training, baseline policies, evaluation harness, and Maskable PPO for shottrick-rl."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from training.baselines import (
        BASELINE_POLICIES as BASELINE_POLICIES,
        BatchPolicy as BatchPolicy,
        ComboHeuristicPolicy as ComboHeuristicPolicy,
        RandomPolicy as RandomPolicy,
        SafeGreedyPolicy as SafeGreedyPolicy,
    )
    from training.eval_harness import (
        EvalMetrics as EvalMetrics,
        evaluate_policy as evaluate_policy,
        format_metrics_table as format_metrics_table,
    )
    from training.ppo import (
        DeepSetsActorCritic as DeepSetsActorCritic,
        MaskedActorCritic as MaskedActorCritic,
        ModernEntityTransformerActorCritic as ModernEntityTransformerActorCritic,
        ModernEntityTransformerBlock as ModernEntityTransformerBlock,
        PPOConfig as PPOConfig,
        PPOPolicy as PPOPolicy,
        build_model as build_model,
        compute_gae as compute_gae,
        register_model as register_model,
        registered_model_types as registered_model_types,
        resolve_device as resolve_device,
        save_checkpoint as save_checkpoint,
        train_ppo as train_ppo,
        unregister_model as unregister_model,
    )

__all__ = [
    "BASELINE_POLICIES",
    "BatchPolicy",
    "ComboHeuristicPolicy",
    "DeepSetsActorCritic",
    "EvalMetrics",
    "MaskedActorCritic",
    "ModernEntityTransformerActorCritic",
    "ModernEntityTransformerBlock",
    "PPOConfig",
    "PPOPolicy",
    "RandomPolicy",
    "SafeGreedyPolicy",
    "build_model",
    "compute_gae",
    "evaluate_policy",
    "format_metrics_table",
    "register_model",
    "registered_model_types",
    "resolve_device",
    "save_checkpoint",
    "train_ppo",
    "unregister_model",
]


def __getattr__(name: str):
    if name in (
        "BASELINE_POLICIES",
        "BatchPolicy",
        "ComboHeuristicPolicy",
        "RandomPolicy",
        "SafeGreedyPolicy",
    ):
        from training import baselines

        return getattr(baselines, name)
    if name in ("EvalMetrics", "evaluate_policy", "format_metrics_table"):
        from training import eval_harness

        return getattr(eval_harness, name)
    if name in (
        "DeepSetsActorCritic",
        "MaskedActorCritic",
        "ModernEntityTransformerActorCritic",
        "ModernEntityTransformerBlock",
        "PPOConfig",
        "PPOPolicy",
        "build_model",
        "compute_gae",
        "register_model",
        "registered_model_types",
        "resolve_device",
        "save_checkpoint",
        "train_ppo",
        "unregister_model",
    ):
        from training import ppo

        return getattr(ppo, name)
    raise AttributeError(f"module 'training' has no attribute {name!r}")
