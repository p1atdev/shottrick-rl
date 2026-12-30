"""Action-Masked PPO trainer and inference policy for PUKEY GODDESS SHOT TRICK (PGST)."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from shottrick import NUM_ACTIONS, OBS_DIM, OUTCOME_WIN, ShotTrickVecEnv, StepBuffers
from training.eval_harness import EvalMetrics, evaluate_policy, format_metrics_table


def _orthogonal_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)
    return layer


def resolve_device(requested: str | torch.device) -> torch.device:
    if isinstance(requested, torch.device):
        return requested
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        # For compact MLPs (hidden=256) with Rust VecEnv, Apple Silicon CPU Accelerate
        # avoids per-step CPU<->MPS synchronization overhead and runs fastest end-to-end.
        return torch.device("cpu")
    return torch.device(requested)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact GAE advantages & returns `(advantages, returns)` for `(T, N)` rollouts."""
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_value)
    for t in reversed(range(num_steps)):
        next_nonterminal = 1.0 - dones[t]
        next_val = next_value if t == num_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = _orthogonal_init(nn.Linear(hidden_dim, hidden_dim))
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = _orthogonal_init(nn.Linear(hidden_dim, hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm1(x)))
        h = self.fc2(self.norm2(h))
        return x + F.silu(h)


class MaskedActorCritic(nn.Module):
    """Residual LayerNorm MLP Actor-Critic with numerically exact `-inf` action masking."""

    arch_type: str = "mlp"

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 256,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks

        self.in_proj = _orthogonal_init(nn.Linear(obs_dim, hidden_dim))
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_blocks)])

        self.actor_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, num_actions), gain=0.01),
        )
        self.critic_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_norm(self.in_proj(obs)))
        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._features(obs)
        logits = self.actor_head(h)
        value = self.critic_head(h).squeeze(-1)
        return logits, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self._features(obs)).squeeze(-1)

    @staticmethod
    def _masked_dist_tensors(
        logits: torch.Tensor,
        action_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `-inf` masked distribution safe for arbitrary logit scales, fp16/bf16, and autograd."""
        has_legal = action_masks.any(dim=-1, keepdim=True)
        safe_mask = torch.where(has_legal, action_masks, torch.ones_like(action_masks))

        # Using -inf lets F.log_softmax subtract the exact max over LEGAL logits only,
        # never leaking illegal actions even if legal logits are -2e9 or fp16.
        masked_logits = logits.masked_fill(~safe_mask, float("-inf"))
        log_probs = F.log_softmax(masked_logits, dim=-1)
        safe_log_probs = log_probs.masked_fill(~safe_mask, 0.0)
        probs = torch.where(safe_mask, safe_log_probs.exp(), torch.zeros_like(safe_log_probs))
        # Zero illegal log_probs BEFORE multiplying so 0 * (-inf) = NaN never occurs in fwd or bwd!
        entropy = -(probs * safe_log_probs).sum(dim=-1)
        return probs, log_probs, entropy, masked_logits

    @staticmethod
    def masked_log_probs_and_entropy(
        logits: torch.Tensor,
        action_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs, log_probs, entropy, _ = MaskedActorCritic._masked_dist_tensors(logits, action_masks)
        return probs, log_probs, entropy

    def act_and_value(
        self,
        obs: torch.Tensor,
        action_masks: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        probs, log_probs, entropy, masked_logits = self._masked_dist_tensors(logits, action_masks)

        if action is None:
            if deterministic:
                action = masked_logits.argmax(dim=-1)
            else:
                probs_norm = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                action = torch.multinomial(probs_norm, num_samples=1).squeeze(-1)

        chosen_logprob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, chosen_logprob, entropy, value


class DeepSetsActorCritic(nn.Module):
    """High-throughput Residual MLP with exact S_3 glass permutation-equivariant DeepSets encoder/heads.

    Avoids O(N^2) token attention while preserving full glass permutation equivariance and critic
    invariance via shared per-glass encoding, symmetric mean+max pooling, and shared per-glass/pair heads.
    """

    arch_type: str = "deepsets"

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 224,
        num_blocks: int = 2,
        glass_dim: int = 64,
    ) -> None:
        super().__init__()
        if obs_dim != 135 or num_actions != 48:
            raise ValueError(
                f"DeepSetsActorCritic requires obs_dim=135 and num_actions=48, "
                f"got ({obs_dim}, {num_actions})"
            )
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if num_blocks < 0:
            raise ValueError(f"num_blocks must be >= 0, got {num_blocks}")
        if glass_dim < 1:
            raise ValueError(f"glass_dim must be >= 1, got {glass_dim}")

        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.glass_dim = glass_dim

        # Shared per-glass encoder (8 features -> glass_dim, no glass position ID)
        self.glass_enc = nn.Sequential(
            _orthogonal_init(nn.Linear(8, glass_dim)),
            nn.LayerNorm(glass_dim),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(glass_dim, glass_dim)),
            nn.LayerNorm(glass_dim),
            nn.SiLU(),
        )

        # Global Residual MLP over 111 non-glass features + symmetric (mean, max) pooled glasses
        self.in_proj = _orthogonal_init(nn.Linear(111 + 2 * glass_dim, hidden_dim))
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_blocks)])
        self.ctx_norm = nn.LayerNorm(hidden_dim)

        # Equivariant glass refinement conditioned on global context & sibling pool (mean, max)
        self.glass_refine = nn.Sequential(
            _orthogonal_init(nn.Linear(glass_dim * 3 + hidden_dim, glass_dim)),
            nn.LayerNorm(glass_dim),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(glass_dim, glass_dim)),
        )
        self.glass_refine_norm = nn.LayerNorm(glass_dim)

        # 27 non-glass actions: [0..5, 17..24, 33..48]
        self.non_glass_head = nn.Sequential(
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, 27), gain=0.01),
        )
        # 6 per-glass actions (Check, Blessing, HHWater, HHSpirytus, PickGlass, SmashGlass)
        self.glass_action_head = nn.Sequential(
            _orthogonal_init(nn.Linear(glass_dim + hidden_dim, glass_dim)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(glass_dim, 6), gain=0.01),
        )
        # 3 pair-glass actions PickTwoGlasses: (0,1)|2, (0,2)|1, (1,2)|0
        self.pair_action_head = nn.Sequential(
            _orthogonal_init(nn.Linear(glass_dim * 2 + hidden_dim, glass_dim)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(glass_dim, 1), gain=0.01),
        )
        self.critic_head = nn.Sequential(
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def _encode(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(
                f"expected 2D obs of shape (B, {self.obs_dim}), got {tuple(obs.shape)}"
            )
        b = obs.shape[0]
        non_glass = torch.cat((obs[:, 0:106], obs[:, 130:135]), dim=-1)  # [B, 111]
        glass_in = obs[:, 106:130].reshape(b, 3, 8)

        g_h = self.glass_enc(glass_in)  # [B, 3, glass_dim]
        g_mean = g_h.mean(dim=1)
        g_max = g_h.amax(dim=1)

        h = F.silu(self.in_norm(self.in_proj(torch.cat((non_glass, g_mean, g_max), dim=-1))))
        for blk in self.blocks:
            h = blk(h)
        h_ctx = self.ctx_norm(h)
        return h_ctx, g_h, g_mean, g_max

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_ctx, g_h, g_mean, g_max = self._encode(obs)

        g_mean_3 = g_mean.unsqueeze(1).expand(-1, 3, -1)
        g_max_3 = g_max.unsqueeze(1).expand(-1, 3, -1)
        ctx_3 = h_ctx.unsqueeze(1).expand(-1, 3, -1)

        g_ref = self.glass_refine_norm(
            g_h + self.glass_refine(torch.cat((g_h, g_mean_3, g_max_3, ctx_3), dim=-1))
        )

        ng = self.non_glass_head(h_ctx)  # [B, 27]
        gl = self.glass_action_head(torch.cat((g_ref, ctx_3), dim=-1))  # [B, 3, 6]

        g0, g1, g2 = g_ref[:, 0], g_ref[:, 1], g_ref[:, 2]
        pair_sum = torch.stack((g0 + g1, g0 + g2, g1 + g2), dim=1)
        pair_rem = torch.stack((g2, g1, g0), dim=1)
        pair_act = self.pair_action_head(
            torch.cat((pair_sum, pair_rem, ctx_3), dim=-1)
        ).squeeze(-1)  # [B, 3]

        logits = torch.cat(
            (
                ng[:, 0:5],         # 0..5: Accept/Change FT, Accept/Change Bottles, EndTrick
                gl[:, :, 0],        # 5..8: PlayCheck(0..2)
                gl[:, :, 1],        # 8..11: PlayBlessing(0..2)
                gl[:, :, 2],        # 11..14: PlayHeavenHellWater(0..2)
                gl[:, :, 3],        # 14..17: PlayHeavenHellSpirytus(0..2)
                ng[:, 5:12],        # 17..24: TwoHand..ResettingShot
                gl[:, :, 4],        # 24..27: PickGlass(0..2)
                pair_act,           # 27..30: PickTwoGlasses(0..2)
                gl[:, :, 5],        # 30..33: SmashGlass(0..2)
                ng[:, 12:27],       # 33..48: DiscardTrick(0..9), Liver, BadBuzz, Next/Skip5/Skip10
            ),
            dim=-1,
        )
        value = self.critic_head(h_ctx).squeeze(-1)
        return logits, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        h_ctx, _, _, _ = self._encode(obs)
        return self.critic_head(h_ctx).squeeze(-1)

    def act_and_value(
        self,
        obs: torch.Tensor,
        action_masks: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        probs, log_probs, entropy, masked_logits = MaskedActorCritic._masked_dist_tensors(
            logits, action_masks
        )
        if action is None:
            if deterministic:
                action = masked_logits.argmax(dim=-1)
            else:
                probs_norm = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                action = torch.multinomial(probs_norm, num_samples=1).squeeze(-1)
        chosen_logprob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, chosen_logprob, entropy, value


def _default_swiglu_dim(hidden_dim: int) -> int:
    """Parameter-matched SwiGLU dim (~(4/3)*d, matching a 2*d standard FFN), rounded to 64."""
    raw = max(64, (hidden_dim * 4) // 3)
    return ((raw + 31) // 64) * 64


def _default_num_heads(hidden_dim: int) -> int:
    """Default head count keeping `head_dim = 32` for multiples of 32 (128->4, 192->6, 256->8)."""
    if hidden_dim >= 32 and hidden_dim % 32 == 0:
        return hidden_dim // 32
    return 6


class _AMPFusedRMSNorm(nn.RMSNorm):
    """`nn.RMSNorm` wrapper that casts AMP inputs (`bf16`/`fp16`) to `weight.dtype` for fused dispatch."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is not None and x.dtype != self.weight.dtype:
            return super().forward(x.to(self.weight.dtype)).to(x.dtype)
        return super().forward(x)


class ModernEntityTransformerBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm SDPA + fused SwiGLU FFN + LayerScale block."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int | None = None,
        ffn_dim: int | None = None,
        layerscale_init: float = 0.2,
    ) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        resolved_heads = _default_num_heads(hidden_dim) if num_heads is None else int(num_heads)
        if resolved_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {resolved_heads}")
        if hidden_dim % resolved_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({resolved_heads})"
            )
        self.hidden_dim = hidden_dim
        self.num_heads = resolved_heads
        self.head_dim = hidden_dim // resolved_heads
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else _default_swiglu_dim(hidden_dim)
        if self.ffn_dim < 1:
            raise ValueError(f"ffn_dim must be >= 1, got {self.ffn_dim}")

        self.norm1 = _AMPFusedRMSNorm(hidden_dim, eps=1e-6)
        self.qkv = _orthogonal_init(nn.Linear(hidden_dim, 3 * hidden_dim, bias=False))
        self.q_norm = _AMPFusedRMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = _AMPFusedRMSNorm(self.head_dim, eps=1e-6)
        self.proj = _orthogonal_init(nn.Linear(hidden_dim, hidden_dim, bias=False))
        self.gamma1 = nn.Parameter(torch.full((hidden_dim,), float(layerscale_init)))

        self.norm2 = _AMPFusedRMSNorm(hidden_dim, eps=1e-6)
        self.w13 = _orthogonal_init(nn.Linear(hidden_dim, 2 * self.ffn_dim, bias=False))
        self.w2 = _orthogonal_init(nn.Linear(self.ffn_dim, hidden_dim, bias=False))
        self.gamma2 = nn.Parameter(torch.full((hidden_dim,), float(layerscale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.gamma1 * self.proj(attn)

        h2 = self.norm2(x)
        gate, val = self.w13(h2).chunk(2, dim=-1)
        x = x + self.gamma2 * self.w2(F.silu(gate) * val)
        return x


class ModernEntityTransformerActorCritic(nn.Module):
    """15-token Modern Entity Transformer (Pre-RMSNorm + QK-Norm + SwiGLU + LayerScale).

    Preserves exact 135-dim observation slicing, 48-action ordering, and S_3 glass
    permutation equivariance (policy logits) & invariance (critic value).
    """

    arch_type: str = "modern_entity_transformer"

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 192,
        num_blocks: int = 3,
        num_heads: int | None = None,
        ffn_dim: int | None = None,
    ) -> None:
        super().__init__()
        if obs_dim != 135 or num_actions != 48:
            raise ValueError(
                f"ModernEntityTransformerActorCritic requires obs_dim=135 and num_actions=48, "
                f"got ({obs_dim}, {num_actions})"
            )
        if hidden_dim < 2:
            raise ValueError(f"hidden_dim must be >= 2, got {hidden_dim}")
        if num_blocks < 0:
            raise ValueError(f"num_blocks must be >= 0, got {num_blocks}")
        resolved_heads = _default_num_heads(hidden_dim) if num_heads is None else int(num_heads)
        if resolved_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {resolved_heads}")
        if hidden_dim % resolved_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({resolved_heads})"
            )
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.num_heads = resolved_heads
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else _default_swiglu_dim(hidden_dim)
        if self.ffn_dim < 1:
            raise ValueError(f"ffn_dim must be >= 1, got {self.ffn_dim}")

        self.global_proj = _orthogonal_init(nn.Linear(56, hidden_dim))
        self.femme_proj = _orthogonal_init(nn.Linear(25, hidden_dim))
        self.glass_proj = _orthogonal_init(nn.Linear(8, hidden_dim))
        self.hand_proj = _orthogonal_init(nn.Linear(4, hidden_dim))

        self.type_emb = nn.Parameter(torch.zeros(4, hidden_dim))
        self.trick_emb = nn.Parameter(torch.zeros(10, hidden_dim))
        nn.init.normal_(self.type_emb, std=0.02)
        nn.init.normal_(self.trick_emb, std=0.02)

        self.blocks = nn.ModuleList(
            [
                ModernEntityTransformerBlock(
                    hidden_dim,
                    num_heads=resolved_heads,
                    ffn_dim=self.ffn_dim,
                )
                for _ in range(num_blocks)
            ]
        )
        self.final_norm = _AMPFusedRMSNorm(hidden_dim, eps=1e-6)

        self.ctx_proj = nn.Sequential(
            _orthogonal_init(nn.Linear(hidden_dim * 4, hidden_dim)),
            _AMPFusedRMSNorm(hidden_dim, eps=1e-6),
            nn.SiLU(),
        )

        self.global_action_head = nn.Sequential(
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, 17), gain=0.01),
        )
        self.glass_action_head = nn.Sequential(
            _orthogonal_init(nn.Linear(hidden_dim * 2, hidden_dim)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, 6), gain=0.01),
        )
        self.pair_action_head = nn.Sequential(
            _orthogonal_init(nn.Linear(hidden_dim * 3, hidden_dim)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, 1), gain=0.01),
        )
        self.discard_action_head = nn.Sequential(
            _orthogonal_init(nn.Linear(hidden_dim * 2, hidden_dim // 2)),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim // 2, 1), gain=0.01),
        )
        self.critic_head = nn.Sequential(
            _orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            _AMPFusedRMSNorm(hidden_dim, eps=1e-6),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def arch_extra_metadata(self) -> dict[str, Any]:
        return {"num_heads": self.num_heads, "ffn_dim": self.ffn_dim}

    def _encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(
                f"ModernEntityTransformerActorCritic expects 2D obs of shape (B, {self.obs_dim}), "
                f"got {tuple(obs.shape)}"
            )
        b = obs.shape[0]
        global_in = torch.cat([obs[:, 0:29], obs[:, 84:106], obs[:, 130:135]], dim=-1)
        femme_in = obs[:, 29:54]
        glass_in = obs[:, 106:130].reshape(b, 3, 8)
        hand_base = obs[:, 54:84].reshape(b, 10, 3)
        restricted = obs[:, 44:54].unsqueeze(-1)
        hand_in = torch.cat([hand_base, restricted], dim=-1)

        t_global = self.global_proj(global_in).unsqueeze(1) + self.type_emb[0]
        t_femme = self.femme_proj(femme_in).unsqueeze(1) + self.type_emb[1]
        t_glass = self.glass_proj(glass_in) + self.type_emb[2]
        t_hand = self.hand_proj(hand_in) + self.type_emb[3] + self.trick_emb.unsqueeze(0)

        tokens = torch.cat([t_global, t_femme, t_glass, t_hand], dim=1)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.final_norm(tokens)

        h_global = tokens[:, 0]
        h_femme = tokens[:, 1]
        h_glasses = tokens[:, 2:5]
        h_hand = tokens[:, 5:15]

        h_ctx = self.ctx_proj(
            torch.cat(
                [h_global, h_femme, h_glasses.mean(dim=1), h_hand.mean(dim=1)],
                dim=-1,
            )
        )
        return h_ctx, h_glasses, h_hand

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_ctx, h_glasses, h_hand = self._encode(obs)

        g_act = self.global_action_head(h_ctx)

        ctx_g = h_ctx.unsqueeze(1).expand(-1, 3, -1)
        gl = self.glass_action_head(torch.cat([h_glasses, ctx_g], dim=-1))

        g0, g1, g2 = h_glasses[:, 0], h_glasses[:, 1], h_glasses[:, 2]
        pair_in = torch.stack(
            [
                torch.cat([g0 + g1, g2, h_ctx], dim=-1),
                torch.cat([g0 + g2, g1, h_ctx], dim=-1),
                torch.cat([g1 + g2, g0, h_ctx], dim=-1),
            ],
            dim=1,
        )
        pair_act = self.pair_action_head(pair_in).squeeze(-1)

        ctx_h = h_ctx.unsqueeze(1).expand(-1, 10, -1)
        discard_act = self.discard_action_head(torch.cat([h_hand, ctx_h], dim=-1)).squeeze(-1)

        logits = torch.cat(
            [
                g_act[:, 0:5],
                gl[:, :, 0],
                gl[:, :, 1],
                gl[:, :, 2],
                gl[:, :, 3],
                g_act[:, 5:12],
                gl[:, :, 4],
                pair_act,
                gl[:, :, 5],
                discard_act,
                g_act[:, 12:17],
            ],
            dim=-1,
        )
        value = self.critic_head(h_ctx).squeeze(-1)
        return logits, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        h_ctx, _, _ = self._encode(obs)
        return self.critic_head(h_ctx).squeeze(-1)

    def act_and_value(
        self,
        obs: torch.Tensor,
        action_masks: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        probs, log_probs, entropy, masked_logits = MaskedActorCritic._masked_dist_tensors(
            logits, action_masks
        )
        if action is None:
            if deterministic:
                action = masked_logits.argmax(dim=-1)
            else:
                probs_norm = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                action = torch.multinomial(probs_norm, num_samples=1).squeeze(-1)
        chosen_logprob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, chosen_logprob, entropy, value


_BUILTIN_ARCH_TYPES: tuple[str, ...] = ("mlp", "deepsets", "modern_entity_transformer")
_CORE_ARCH_KEYS: frozenset[str] = frozenset(
    {"arch_type", "obs_dim", "num_actions", "hidden_dim", "num_blocks"}
)
ActorCriticModel = nn.Module
ModelBuilder = Callable[..., ActorCriticModel]
_CUSTOM_MODEL_BUILDERS: dict[str, ModelBuilder] = {}


def register_model(arch_type: str, builder: ModelBuilder) -> None:
    """Register an experimental model builder so `exp/` scripts can plug into `train_ppo` cleanly."""
    if not isinstance(arch_type, str) or not arch_type.strip() or arch_type in _BUILTIN_ARCH_TYPES:
        raise ValueError(f"cannot register reserved or empty arch_type: {arch_type!r}")
    if not callable(builder):
        raise ValueError(f"model builder for {arch_type!r} must be callable")
    _CUSTOM_MODEL_BUILDERS[arch_type] = builder


def unregister_model(arch_type: str) -> None:
    """Remove a previously registered custom model builder (if present)."""
    _CUSTOM_MODEL_BUILDERS.pop(arch_type, None)


def registered_model_types() -> tuple[str, ...]:
    """Return all built-in and currently registered `arch_type` names."""
    return (*_BUILTIN_ARCH_TYPES, *sorted(_CUSTOM_MODEL_BUILDERS.keys()))


def build_model(
    arch_type: str = "mlp",
    *,
    obs_dim: int = OBS_DIM,
    num_actions: int = NUM_ACTIONS,
    hidden_dim: int = 256,
    num_blocks: int = 2,
    **extra_kwargs: Any,
) -> ActorCriticModel:
    bad_keys = _CORE_ARCH_KEYS.intersection(extra_kwargs)
    if bad_keys:
        raise ValueError(f"extra_kwargs must not override core arch keys: {sorted(bad_keys)}")
    if arch_type == "mlp":
        if extra_kwargs:
            raise ValueError(f"unexpected extra_kwargs for 'mlp': {sorted(extra_kwargs)}")
        return MaskedActorCritic(
            obs_dim=obs_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
        )
    if arch_type == "deepsets":
        extra = dict(extra_kwargs)
        raw_glass = extra.pop("glass_dim", 64)
        if isinstance(raw_glass, bool) or not isinstance(raw_glass, int):
            raise ValueError(f"glass_dim must be an int, got {raw_glass!r}")
        if extra:
            raise ValueError(f"unexpected extra_kwargs for 'deepsets': {sorted(extra)}")
        return DeepSetsActorCritic(
            obs_dim=obs_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            glass_dim=raw_glass,
        )
    if arch_type == "modern_entity_transformer":
        extra = dict(extra_kwargs)
        raw_heads = extra.pop("num_heads", None)
        if raw_heads is not None and (isinstance(raw_heads, bool) or not isinstance(raw_heads, int)):
            raise ValueError(f"num_heads must be an int or None, got {raw_heads!r}")
        raw_ffn = extra.pop("ffn_dim", None)
        if raw_ffn is not None and (isinstance(raw_ffn, bool) or not isinstance(raw_ffn, int)):
            raise ValueError(f"ffn_dim must be an int or None, got {raw_ffn!r}")
        if extra:
            raise ValueError(
                f"unexpected extra_kwargs for 'modern_entity_transformer': {sorted(extra)}"
            )
        return ModernEntityTransformerActorCritic(
            obs_dim=obs_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            num_heads=raw_heads,
            ffn_dim=raw_ffn,
        )
    builder = _CUSTOM_MODEL_BUILDERS.get(arch_type)
    if builder is not None:
        model = builder(
            obs_dim=obs_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            **extra_kwargs,
        )
        actual_type = getattr(model, "arch_type", None)
        if actual_type != arch_type:
            raise ValueError(
                f"custom builder for {arch_type!r} returned model with arch_type={actual_type!r}"
            )
        return model
    raise ValueError(
        f"unsupported arch_type: {arch_type!r} (available: {registered_model_types()})"
    )


def _arch_metadata(model: ActorCriticModel) -> dict[str, Any]:
    arch_type = getattr(model, "arch_type", "mlp")
    meta: dict[str, Any] = {
        "arch_type": arch_type,
        "obs_dim": model.obs_dim,
        "num_actions": model.num_actions,
        "hidden_dim": model.hidden_dim,
        "num_blocks": model.num_blocks,
    }
    if type(model) is DeepSetsActorCritic:
        meta["glass_dim"] = model.glass_dim
    extra_fn = getattr(model, "arch_extra_metadata", None)
    if callable(extra_fn):
        extra = extra_fn()
        if not isinstance(extra, dict):
            raise ValueError(f"arch_extra_metadata() must return a dict, got {type(extra).__name__}")
        collisions = _CORE_ARCH_KEYS.intersection(extra)
        if collisions:
            raise ValueError(
                f"arch_extra_metadata() must not override core arch keys: {sorted(collisions)}"
            )
        meta.update(extra)
    return meta


def _load_compatible_state_dict(
    model: ActorCriticModel,
    ckpt: dict,
) -> None:
    """Load checkpoint weights into `model`, requiring an exact architecture metadata match.

    Raises `ValueError` on any missing or incompatible architecture metadata.
    """
    if not isinstance(ckpt, dict):
        raise ValueError(f"invalid checkpoint: expected dict, got {type(ckpt).__name__}")
    ckpt_arch = ckpt.get("arch")
    if not isinstance(ckpt_arch, dict):
        raise ValueError(f"checkpoint arch mismatch: invalid arch metadata {ckpt_arch!r}")
    state_dict = ckpt.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("invalid checkpoint: missing or malformed 'model_state_dict'")

    expected_arch = _arch_metadata(model)
    if ckpt_arch != expected_arch:
        raise ValueError(
            f"checkpoint arch mismatch: checkpoint has {ckpt_arch}, expected {expected_arch}"
        )
    model.load_state_dict(state_dict)


class PPOPolicy:
    """`BatchPolicy` wrapper around `ActorCriticModel` (`mlp`, `deepsets`, `modern_entity_transformer`, or custom)."""

    def __init__(
        self,
        model: ActorCriticModel,
        *,
        device: str | torch.device = "cpu",
        deterministic: bool = True,
        name: str = "ppo",
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.deterministic = deterministic
        self.name = name

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
        deterministic: bool = True,
        name: str | None = None,
    ) -> PPOPolicy:
        resolved = resolve_device(device)
        ckpt = torch.load(path, map_location=resolved, weights_only=True)
        if not isinstance(ckpt, dict):
            raise ValueError(f"invalid checkpoint in {path}: expected dict, got {type(ckpt).__name__}")
        arch = ckpt.get("arch")
        if not isinstance(arch, dict):
            raise ValueError(f"invalid checkpoint: missing arch metadata in {path}")
        missing = sorted(_CORE_ARCH_KEYS - arch.keys())
        if missing:
            raise ValueError(f"checkpoint arch mismatch: missing core keys {missing} in {path}")
        if arch["obs_dim"] != OBS_DIM or arch["num_actions"] != NUM_ACTIONS:
            raise ValueError(
                f"checkpoint arch mismatch: checkpoint has (obs_dim={arch['obs_dim']}, "
                f"num_actions={arch['num_actions']}), expected ({OBS_DIM}, {NUM_ACTIONS})"
            )
        arch_type = arch["arch_type"]
        extra_keys = {k: v for k, v in arch.items() if k not in _CORE_ARCH_KEYS}
        model = build_model(
            arch_type,
            obs_dim=OBS_DIM,
            num_actions=NUM_ACTIONS,
            hidden_dim=arch["hidden_dim"],
            num_blocks=arch["num_blocks"],
            **extra_keys,
        ).to(resolved)
        _load_compatible_state_dict(model, ckpt)
        model.eval()
        return cls(
            model,
            device=resolved,
            deterministic=deterministic,
            name=name or Path(path).stem,
        )

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        action_masks: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        obs_t = torch.as_tensor(np.ascontiguousarray(obs), dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(
            np.ascontiguousarray(action_masks), dtype=torch.bool, device=self.device
        )
        logits, _ = self.model.forward(obs_t)
        probs, _, _, masked_logits = MaskedActorCritic._masked_dist_tensors(logits, mask_t)
        if self.deterministic:
            return masked_logits.argmax(dim=-1).cpu().numpy().astype(np.int64)

        # Deterministic rng-driven inverse-CDF sampling so stochastic evals are 100% reproducible.
        p_np = probs.cpu().numpy().astype(np.float64)
        p_sum = np.maximum(p_np.sum(axis=-1, keepdims=True), 1e-12)
        cdf = np.cumsum(p_np / p_sum, axis=-1)
        cdf[:, -1] = 1.0
        u = rng.random((obs.shape[0], 1), dtype=np.float64)
        return (u < cdf).argmax(axis=-1).astype(np.int64)


VALID_COMPILE_MODES: tuple[str, ...] = (
    "default",
    "reduce-overhead",
    "max-autotune-no-cudagraphs",
)


def resolve_amp_dtype(requested: str, device: torch.device) -> torch.dtype | None:
    """Resolve AMP autocast dtype (`none` / `auto` / `fp16` / `bf16`) for `device`."""
    if requested == "none":
        return None
    if requested == "auto":
        if device.type != "cuda":
            return None
        major, _ = torch.cuda.get_device_capability(device)
        # Turing (T4, sm_75) gets native TensorCore speedup on fp16; Ampere+ (L4/A100/H100) uses bf16.
        return torch.bfloat16 if major >= 8 else torch.float16
    if requested == "fp16":
        if device.type != "cuda":
            raise ValueError(f"amp_dtype='fp16' requires CUDA device, got {device}")
        return torch.float16
    if requested == "bf16":
        if device.type == "mps":
            raise ValueError(f"amp_dtype='bf16' is not supported on {device}")
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            if major < 8:
                raise ValueError(
                    f"amp_dtype='bf16' requires CUDA compute capability >= 8.0, got sm_{major}x "
                    "(use 'auto' or 'fp16')"
                )
        return torch.bfloat16
    raise ValueError(f"unsupported amp_dtype: {requested!r} (expected 'none', 'auto', 'fp16', or 'bf16')")


def _load_optimizer_state_for_device(
    optimizer: torch.optim.Optimizer,
    opt_sd: dict[str, Any],
    device: torch.device,
) -> None:
    """Load Adam state_dict safely across CPU/MPS/CUDA and fused/unfused transitions."""
    use_fused = device.type == "cuda"
    patched_groups = []
    for pg in opt_sd.get("param_groups", []):
        pg_copy = dict(pg)
        pg_copy["fused"] = use_fused
        patched_groups.append(pg_copy)

    patched_state: dict[Any, Any] = {}
    for k, st in opt_sd.get("state", {}).items():
        if isinstance(st, dict):
            st_copy = dict(st)
            step = st_copy.get("step")
            if isinstance(step, torch.Tensor):
                st_copy["step"] = (
                    step.to(device=device, dtype=torch.float32) if use_fused else step.cpu()
                )
            patched_state[k] = st_copy
        else:
            patched_state[k] = st

    optimizer.load_state_dict({"state": patched_state, "param_groups": patched_groups})


def _act_and_value_from_logits(
    logits: torch.Tensor,
    value: torch.Tensor,
    action_masks: torch.Tensor,
    action: torch.Tensor | None = None,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact fp32 masked distribution & log-prob from model `(logits, value)`."""
    logits_f = logits.float()
    value_f = value.float()
    probs, log_probs, entropy, masked_logits = MaskedActorCritic._masked_dist_tensors(
        logits_f, action_masks
    )
    if action is None:
        if deterministic:
            action = masked_logits.argmax(dim=-1)
        else:
            probs_norm = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            action = torch.multinomial(probs_norm, num_samples=1).squeeze(-1)
    chosen_logprob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    return action, chosen_logprob, entropy, value_f


@dataclass
class PPOConfig:
    preset: str = "stage3_full_battle"
    config_path: str | None = None
    config_toml: str | None = None
    total_timesteps: int = 2_000_000
    num_envs: int = 256
    num_steps: int = 64
    num_minibatches: int = 8
    update_epochs: int = 4
    learning_rate: float = 3e-4
    lr_end: float = 3e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef_start: float = 0.02
    ent_coef_end: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    arch_type: str = "mlp"
    hidden_dim: int = 256
    num_blocks: int = 2
    glass_dim: int = 64
    arch_kwargs: dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    eval_interval_updates: int = 20
    eval_episodes: int = 500
    final_eval_episodes: int | None = None
    eval_num_envs: int = 128
    eval_seed: int = 100_000
    final_eval_seed: int = 200_000
    device: str = "auto"
    amp_dtype: str = "none"
    compile_model: bool = False
    compile_mode: str = "default"
    num_threads: int | None = None
    load_checkpoint: str | None = None
    resume: bool = False
    save_dir: str = "runs/ppo"


def save_checkpoint(
    path: Path,
    model: ActorCriticModel,
    optimizer: torch.optim.Optimizer,
    cfg: PPOConfig,
    global_step: int,
    eval_metrics: EvalMetrics | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": _arch_metadata(model),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "ppo_config": asdict(cfg),
        "global_step": global_step,
        "eval_win_rate": eval_metrics.win_rate if eval_metrics is not None else None,
        "eval_mean_return": eval_metrics.mean_return if eval_metrics is not None else None,
        "eval_mean_round_reached": (
            eval_metrics.mean_round_reached if eval_metrics is not None else None
        ),
    }
    if scaler is not None and scaler.is_enabled():
        payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(payload, path)


def train_ppo(cfg: PPOConfig) -> tuple[ActorCriticModel, EvalMetrics]:
    """Run Action-Masked PPO training and return `(best_model, held_out_final_eval_metrics)`."""
    if cfg.num_envs < 1 or cfg.num_steps < 1 or cfg.num_minibatches < 1:
        raise ValueError("num_envs, num_steps, and num_minibatches must all be >= 1")
    if cfg.total_timesteps < 1:
        raise ValueError(f"total_timesteps must be >= 1, got {cfg.total_timesteps}")

    batch_size = cfg.num_envs * cfg.num_steps
    if batch_size % cfg.num_minibatches != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by num_minibatches ({cfg.num_minibatches})"
        )
    minibatch_size = batch_size // cfg.num_minibatches
    if minibatch_size < 2:
        raise ValueError(f"minibatch_size must be >= 2, got {minibatch_size}")

    if cfg.compile_mode not in VALID_COMPILE_MODES:
        raise ValueError(
            f"unsupported compile_mode: {cfg.compile_mode!r} (expected one of {VALID_COMPILE_MODES})"
        )

    device = resolve_device(cfg.device)
    amp_dt = resolve_amp_dtype(cfg.amp_dtype, device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    num_updates = max(1, cfg.total_timesteps // batch_size)

    env = ShotTrickVecEnv(
        num_envs=cfg.num_envs,
        seed=cfg.seed,
        preset=cfg.preset,
        config_path=cfg.config_path,
        config_toml=cfg.config_toml,
        auto_reset=True,
        num_threads=cfg.num_threads,
    )
    buf = StepBuffers.allocate(cfg.num_envs)
    buf.observe(env)

    model_extra = dict(cfg.arch_kwargs)
    if cfg.arch_type == "deepsets":
        model_extra.setdefault("glass_dim", cfg.glass_dim)
    model = build_model(
        cfg.arch_type,
        obs_dim=OBS_DIM,
        num_actions=NUM_ACTIONS,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        **model_extra,
    ).to(device)
    adam_kwargs: dict[str, Any] = {"lr": cfg.learning_rate, "eps": 1e-5}
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    optimizer = torch.optim.Adam(model.parameters(), **adam_kwargs)
    use_scaler = device.type == "cuda" and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    global_step = 0
    if cfg.load_checkpoint is not None:
        ckpt = torch.load(cfg.load_checkpoint, map_location=device, weights_only=True)
        _load_compatible_state_dict(model, ckpt)
        if cfg.resume and "optimizer_state_dict" in ckpt:
            _load_optimizer_state_for_device(optimizer, ckpt["optimizer_state_dict"], device)
            global_step = int(ckpt.get("global_step", 0))
            if use_scaler and "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
        print(f"[PPO] Loaded weights from {cfg.load_checkpoint} (resume={cfg.resume})")

    # Keep `model` unwrapped for clean checkpointing & evaluation; compile execution wrappers separately.
    train_fn = (
        torch.compile(model, mode=cfg.compile_mode) if cfg.compile_model else model
    )
    rollout_fn = (
        torch.compile(model, mode="default") if cfg.compile_model else model
    )
    mark_cudagraph_step = (
        cfg.compile_model
        and cfg.compile_mode == "reduce-overhead"
        and hasattr(torch, "compiler")
        and hasattr(torch.compiler, "cudagraph_mark_step_begin")
    )

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = save_dir / "metrics.jsonl"
    if not cfg.resume and metrics_file.exists():
        metrics_file.unlink()

    # Pre-allocated rollout storage
    obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs, OBS_DIM), dtype=torch.float32, device=device)
    mask_buf = torch.zeros((cfg.num_steps, cfg.num_envs, NUM_ACTIONS), dtype=torch.bool, device=device)
    act_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.long, device=device)
    logp_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)

    use_pinned = device.type == "cuda"
    obs_stage = torch.empty((cfg.num_envs, OBS_DIM), dtype=torch.float32, pin_memory=use_pinned)
    mask_stage = torch.empty((cfg.num_envs, NUM_ACTIONS), dtype=torch.bool, pin_memory=use_pinned)

    # Host-side pre-allocated reward/done buffers for single batched H2D transfer (Finding #8)
    rew_cpu = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
    done_cpu = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)

    best_score = -math.inf
    best_state_dict: dict[str, torch.Tensor] | None = None
    last_eval: EvalMetrics | None = None

    start_step = global_step
    start_time = time.perf_counter()

    amp_label = str(amp_dt).replace("torch.", "") if amp_dt is not None else "fp32"
    print(
        f"[PPO] preset={cfg.preset} arch={cfg.arch_type} device={device} amp={amp_label} "
        f"compile={cfg.compile_model}({cfg.compile_mode}) envs={cfg.num_envs} "
        f"steps={cfg.num_steps} updates={num_updates} total_steps={num_updates * batch_size:,}"
    )

    for update in range(1, num_updates + 1):
        frac = (update - 1) / max(1, num_updates - 1)
        lr_now = cfg.learning_rate + frac * (cfg.lr_end - cfg.learning_rate)
        ent_coef = cfg.ent_coef_start + frac * (cfg.ent_coef_end - cfg.ent_coef_start)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # 1. Collect rollout (batched truncation bootstrapping at rollout end)
        model.eval()
        ep_wins = 0
        ep_total = 0
        ep_ret_sum = 0.0
        trunc_records: list[tuple[int, np.ndarray, np.ndarray]] = []

        with torch.no_grad():
            for t in range(cfg.num_steps):
                if use_pinned:
                    obs_stage.copy_(torch.from_numpy(buf.obs))
                    mask_stage.copy_(torch.from_numpy(buf.action_masks))
                    obs_t = obs_stage.to(device, non_blocking=True)
                    mask_t = mask_stage.to(device, non_blocking=True)
                else:
                    obs_t = torch.from_numpy(buf.obs).to(device)
                    mask_t = torch.from_numpy(buf.action_masks).to(device)
                obs_buf[t] = obs_t
                mask_buf[t] = mask_t

                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dt, enabled=(amp_dt is not None)
                ):
                    logits_t, raw_val_t = rollout_fn(obs_t)
                action_t, logp_t, _, val_t = _act_and_value_from_logits(
                    logits_t, raw_val_t, mask_t
                )
                act_buf[t] = action_t
                logp_buf[t] = logp_t
                val_buf[t] = val_t

                actions_np = np.ascontiguousarray(action_t.cpu().numpy(), dtype=np.int64)
                buf.step(env, actions_np)
                global_step += cfg.num_envs

                rew_cpu[t] = buf.rewards
                done_np = buf.terminated | buf.truncated
                done_cpu[t] = done_np

                trunc_only = buf.truncated & (~buf.terminated)
                if np.any(trunc_only):
                    trunc_idx = np.flatnonzero(trunc_only)
                    trunc_records.append((t, trunc_idx, buf.final_obs[trunc_idx].copy()))

                if np.any(done_np):
                    done_idx = np.flatnonzero(done_np)
                    ep_total += int(done_idx.size)
                    non_trunc_wins = (~buf.truncated[done_idx]) & (
                        buf.ep_outcomes[done_idx] == OUTCOME_WIN
                    )
                    ep_wins += int(non_trunc_wins.sum())
                    ep_ret_sum += float(buf.ep_returns[done_idx].sum())

            # Single batched critic call for `next_obs` + all truncated `final_obs`!
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dt, enabled=(amp_dt is not None)
            ):
                if trunc_records:
                    fobs_list = [rec[2] for rec in trunc_records]
                    all_v_obs = np.concatenate([buf.obs, *fobs_list], axis=0)
                    all_vals = model.get_value(torch.from_numpy(all_v_obs).to(device)).float()
                    next_value = all_vals[: cfg.num_envs]
                    fvals_np = all_vals[cfg.num_envs :].cpu().numpy()
                    cursor = 0
                    for t_idx, env_idxs, _ in trunc_records:
                        k = env_idxs.size
                        rew_cpu[t_idx, env_idxs] += cfg.gamma * fvals_np[cursor : cursor + k]
                        cursor += k
                else:
                    next_value = model.get_value(torch.from_numpy(buf.obs).to(device)).float()

            rew_buf = torch.from_numpy(rew_cpu).to(device)
            done_buf = torch.from_numpy(done_cpu).to(device)

            # 2. Compute exact GAE advantages & returns
            advantages, returns = compute_gae(
                rew_buf, val_buf, done_buf, next_value, cfg.gamma, cfg.gae_lambda
            )

        # 3. PPO optimization epochs with per-epoch KL early stopping (Finding #2)
        model.train()
        b_obs = obs_buf.reshape(-1, OBS_DIM)
        b_masks = mask_buf.reshape(-1, NUM_ACTIONS)
        b_actions = act_buf.reshape(-1)
        b_logprobs = logp_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = val_buf.reshape(-1)

        pg_loss_acc = 0.0
        v_loss_acc = 0.0
        ent_acc = 0.0
        total_mb = 0
        last_epoch_kl = 0.0
        early_stop = False

        for _epoch in range(cfg.update_epochs):
            perm = torch.randperm(batch_size, device=device)
            epoch_kl_acc = 0.0
            epoch_mb = 0
            for start in range(0, batch_size, minibatch_size):
                mb_idx = perm[start : start + minibatch_size]
                if mark_cudagraph_step:
                    torch.compiler.cudagraph_mark_step_begin()
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dt, enabled=(amp_dt is not None)
                ):
                    mb_logits, mb_raw_val = train_fn(b_obs[mb_idx])
                _, new_logprob, entropy, new_value = _act_and_value_from_logits(
                    mb_logits, mb_raw_val, b_masks[mb_idx], action=b_actions[mb_idx]
                )
                log_ratio = new_logprob - b_logprobs[mb_idx]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()

                mb_adv = b_advantages[mb_idx]
                adv_std = mb_adv.std(unbiased=False)
                mb_adv = torch.where(
                    adv_std > 1e-6,
                    (mb_adv - mb_adv.mean()) / (adv_std + 1e-8),
                    torch.zeros_like(mb_adv),
                )

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_clipped = b_values[mb_idx] + torch.clamp(
                    new_value - b_values[mb_idx], -cfg.clip_coef, cfg.clip_coef
                )
                v_loss_unclipped = (new_value - b_returns[mb_idx]).pow(2)
                v_loss_clipped = (v_clipped - b_returns[mb_idx]).pow(2)
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                ent_loss = entropy.mean()
                loss = pg_loss - ent_coef * ent_loss + cfg.vf_coef * v_loss

                optimizer.zero_grad(set_to_none=True)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                pg_loss_acc += pg_loss.item()
                v_loss_acc += v_loss.item()
                ent_acc += ent_loss.item()
                total_mb += 1
                epoch_kl_acc += approx_kl
                epoch_mb += 1

            last_epoch_kl = epoch_kl_acc / max(1, epoch_mb)
            if cfg.target_kl is not None and last_epoch_kl > cfg.target_kl:
                early_stop = True
                break

        # 4. Periodic deterministic validation & checkpointing
        should_eval = (
            update == 1
            or update == num_updates
            or (cfg.eval_interval_updates > 0 and update % cfg.eval_interval_updates == 0)
        )
        if should_eval:
            model.eval()
            eval_policy = PPOPolicy(model, device=device, deterministic=True, name="ppo_det")
            em = evaluate_policy(
                eval_policy,
                preset=cfg.preset,
                config_path=cfg.config_path,
                config_toml=cfg.config_toml,
                num_episodes=cfg.eval_episodes,
                num_envs=cfg.eval_num_envs,
                seed=cfg.eval_seed,
                num_threads=cfg.num_threads,
            )
            last_eval = em
            elapsed = max(time.perf_counter() - start_time, 1e-9)
            sps = (global_step - start_step) / elapsed
            train_wr = (ep_wins / ep_total) if ep_total > 0 else 0.0
            train_ret = (ep_ret_sum / ep_total) if ep_total > 0 else 0.0
            inv_mb = 1.0 / max(1, total_mb)

            rnd_str = (
                f" rnd={em.mean_round_reached:4.1f}"
                if (em.mean_round_reached > 1.0 or "showdown" in cfg.preset)
                else ""
            )
            print(
                f"upd={update:4d}/{num_updates} step={global_step:9,d} sps={sps:8,.0f} | "
                f"val_win={em.win_rate*100:5.1f}% ok={em.overkill_rate*100:4.1f}% "
                f"ret={em.mean_return:+.3f} len={em.mean_ep_len:4.1f}{rnd_str} | "
                f"tr_win={train_wr*100:5.1f}% ent={ent_acc*inv_mb:.3f} kl={last_epoch_kl:.4f}"
                f"{' [KL-stop]' if early_stop else ''}"
            )

            rec = {
                "update": update,
                "global_step": global_step,
                "sps": sps,
                "val_win_rate": em.win_rate,
                "val_overkill_rate": em.overkill_rate,
                "val_mean_return": em.mean_return,
                "val_mean_ep_len": em.mean_ep_len,
                "val_mean_round_reached": em.mean_round_reached,
                "train_win_rate": train_wr,
                "train_mean_return": train_ret,
                "pg_loss": pg_loss_acc * inv_mb,
                "v_loss": v_loss_acc * inv_mb,
                "entropy": ent_acc * inv_mb,
                "approx_kl": last_epoch_kl,
            }
            with metrics_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            save_checkpoint(save_dir / "latest.pt", model, optimizer, cfg, global_step, em, scaler)
            score = em.mean_return
            if best_state_dict is None or score > best_score:
                best_score = score
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                save_checkpoint(save_dir / "best.pt", model, optimizer, cfg, global_step, em, scaler)

    # Restore best checkpoint and evaluate once on held-out `final_eval_seed` (Finding #4)
    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    model.eval()
    final_eps = cfg.final_eval_episodes if cfg.final_eval_episodes is not None else cfg.eval_episodes
    best_pol = PPOPolicy(model, device=device, deterministic=True, name="ppo_best")
    final_eval = evaluate_policy(
        best_pol,
        preset=cfg.preset,
        config_path=cfg.config_path,
        config_toml=cfg.config_toml,
        num_episodes=final_eps,
        num_envs=cfg.eval_num_envs,
        seed=cfg.final_eval_seed,
        num_threads=cfg.num_threads,
    )
    return model, final_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Action-Masked PPO on PGST")
    parser.add_argument("--preset", type=str, default="stage3_full_battle")
    parser.add_argument("--config-path", type=str, default=None)
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=64)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--ent-start", type=float, default=0.02)
    parser.add_argument("--ent-end", type=float, default=0.002)
    parser.add_argument(
        "--arch-type",
        type=str,
        default="mlp",
        help="Built-in ('mlp', 'deepsets', 'modern_entity_transformer') or registered custom model type",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help="Hidden width (default: 192 for modern_entity_transformer, 256 otherwise)",
    )
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=None,
        help="Residual/Transformer blocks (default: 3 for modern_entity_transformer, 2 otherwise)",
    )
    parser.add_argument("--glass-dim", type=int, default=64)
    parser.add_argument(
        "--num-heads",
        type=int,
        default=None,
        help="Attention heads for modern_entity_transformer (default: hidden_dim // 32)",
    )
    parser.add_argument("--ffn-dim", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--final-eval-episodes", type=int, default=1000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="none",
        choices=("none", "auto", "fp16", "bf16"),
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile()")
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
    )
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--load-checkpoint", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=str, default="runs/ppo")
    args = parser.parse_args()

    is_mtf = args.arch_type == "modern_entity_transformer"
    hidden_dim = args.hidden_dim if args.hidden_dim is not None else (192 if is_mtf else 256)
    num_blocks = args.num_blocks if args.num_blocks is not None else (3 if is_mtf else 2)
    arch_kwargs: dict[str, Any] = {}
    if is_mtf:
        if args.num_heads is not None:
            arch_kwargs["num_heads"] = args.num_heads
        if args.ffn_dim is not None:
            arch_kwargs["ffn_dim"] = args.ffn_dim

    cfg = PPOConfig(
        preset=args.preset,
        config_path=args.config_path,
        total_timesteps=args.total_timesteps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        num_minibatches=args.num_minibatches,
        update_epochs=args.update_epochs,
        learning_rate=args.lr,
        lr_end=args.lr_end,
        gamma=args.gamma,
        ent_coef_start=args.ent_start,
        ent_coef_end=args.ent_end,
        arch_type=args.arch_type,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        glass_dim=args.glass_dim,
        arch_kwargs=arch_kwargs,
        seed=args.seed,
        eval_interval_updates=args.eval_interval,
        eval_episodes=args.eval_episodes,
        final_eval_episodes=args.final_eval_episodes,
        device=args.device,
        amp_dtype=args.amp_dtype,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        num_threads=args.num_threads,
        load_checkpoint=args.load_checkpoint,
        resume=args.resume,
        save_dir=args.save_dir,
    )
    _, best_eval = train_ppo(cfg)
    print("\n=== Final Best Checkpoint Evaluation (Held-Out Seed) ===")
    print(format_metrics_table([best_eval]))


if __name__ == "__main__":
    main()
