#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""2x DGX Spark (TP=2) DFly2.1 Sidecar Continual Pre-Training / Fine-Tuning Pipeline.

Implements the validated Tencent AngelSpec (`arXiv:2607.25852v1`), DFly2 (`arXiv:2611.34776v1`),
and `pierrelouisdelx/deepseek-v4.1-flash-angelspec-drafter` acceptance-aligned recipe for
`Hy4.1-flash`'s built-in 5-layer `DFly2.1` drafter (`0.85B`, 91 BF16 tensors under
`model.dfly_layers.*`), while keeping the `153.64 GiB` `Xylolabs-Hy4.1-flash-NVFP4` target
checkpoint untouched on disk (`KL = 0` target distribution):

  1. `HeadwiseMuonAdamW` Optimizer:
       - FP32 master weights over BF16 parameters, global grad clip (`0.5`), cosine warmup/decay.
       - 5-step quintic Newton-Schulz `(3.4445, -4.7750, 2.0315)` with Moonshot RMS-matched LR
         scaling (`lr * sqrt(max(A, B)) * 0.2`).
       - Head-wise Newton-Schulz on `self_attn.q_b_proj` (`[H_loc, 256, 1024]`),
         `self_attn.linear_gate` (`[H_loc, 256, 3072]`), and `self_attn.kv_b_proj` (split
         per-head into `W_UK` `[H_loc, 192, 512]` and `W_UV` `[H_loc, 256, 512]`), preventing
         attention-head and K/V subspace mixing (`0` TP communication on head-sharded matrices;
         exact TP AllGather on `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
       - Routes 1-D norms, `learnable_sink_param`, `mtp_fusion.{gate,gate1,gate2}`,
         `logit_correction.slot_scale`, `logit_correction.out_proj`, and `confidence_head`
         to FP32-master `AdamW`.

  2. Temperature-Scaled (`T = 0.9`) Acceptance-Aligned Composite Objective (`DFly21AcceptanceLoss`):
       - Zero-Full-Vocab-AllGather TP=2 Sharded Loss (`< 64 KB` RoCE wire per chunk, mathematically
         identical to single-GPU `V = 120,832` forward & backward gradients).
       - Top-K (`K = 10,000`) `lk_hybrid` (`eta = 3.0`) with `(K + 1)`-th residual tail-mass
         conservation (`sum(p) == sum(q) == 1` across all 120,832 tokens):
             alpha_k  = 1 - TV(p_k, q_k) = sum_c min(p_{k,c}, q_{k,c})
             lambda_k = exp(-eta * sg[alpha_k])
             ell_k    = lambda_k * KL(p_k || q_k) + (1 - lambda_k) * TV(p_k, q_k)
       - `reach_worth` (`D-PACE`, Eq. 16-18):
             s_tilde_{i,k} = (1 - rho) * sg[alpha_{i,k}] + rho     (rho = 0.5)
             w_bar_{i,k}   = sum_{m=k}^{D-1} prod_{r=0}^m s_tilde_{i,r}
       - `e2e_tv = 0.5` (AngelSpec Eq. 9-10, vocab-chunked exact full-vocab streaming overlap):
             L_e2e  = 1 - (1 / (|I| * D)) * sum_i sum_{m=0}^{D-1} prod_{r=0}^m alpha^full_{i,r}
             L_dist = (1 - beta_e2e) * L_LK_DPACE + beta_e2e * L_e2e
       - `L_conf` (`T = 0.9` `confidence_head` BCE calibration):
             Trains `confidence_head([norm_hidden.detach() ; lc_low.detach()])` (`3200 -> 1`)
             against `sg[alpha^full_{i,k}]` so `AdaptiveVerification` & `dfly_conf_survival_gate`
             accurately prune doomed prose slots at `T = 0.9`.

  3. Consolidated BF16 Sidecar Export (`dfly21_override.safetensors`):
       - Gathers TP=2 shards to Rank 0 and writes all 91 canonical `model.dfly_layers.*` BF16
         tensors, hot-loaded in `scripts/tp2.sh` via `DFLY_OVERRIDE_PATH=...` BEFORE
         `SPARK_HY41_DFLY_ONLOAD_FP8=1` quantizes DFly linears to PTPC FP8.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# -----------------------------------------------------------------------------
# 1. Exact Hy4.1-flash DFly2.1 Configuration & 91-Key Canonical Schema
# -----------------------------------------------------------------------------


@dataclass
class DFly21Config:
    vocab_size: int = 120832
    hidden_size: int = 3072
    intermediate_size: int = 9216
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    rms_norm_eps: float = 1e-5
    block_size: int = 8  # anchor + 7 mask slots
    logit_correction_num_slots: int = 7
    logit_correction_rank: int = 128
    logit_correction_intermediate_size: int = 3072
    mask_token_id: int = 120009
    sample_from_anchor: bool = True
    confidence_head_with_lc: bool = True
    attn_post_proj_norm: bool = True
    learnable_sink: bool = True
    gated_mla: bool = True
    target_index_topk: int = 2048
    target_kv_layers: tuple[int, ...] = (25, 29, 33, 37, 41)
    rope_theta: float = 10_000_000.0
    mrope_section: tuple[int, int, int] = (12, 10, 10)
    mrope_interleaved: bool = True

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def confidence_input_dim(self) -> int:
        return self.hidden_size + (
            self.logit_correction_rank if self.confidence_head_with_lc else 0
        )

    def expected_serving_shapes(self) -> dict[str, tuple[int, ...]]:
        """Exact 91 `model.dfly_layers.*` tensor shapes matching `tencent/Hy4.1-flash`."""
        H = self.hidden_size
        I = self.intermediate_size
        nh = self.num_attention_heads
        q_r = self.q_lora_rank
        kv_r = self.kv_lora_rank
        qk_d = self.qk_head_dim
        nope_d = self.qk_nope_head_dim
        rope_d = self.qk_rope_head_dim
        v_d = self.v_head_dim

        shapes: dict[str, tuple[int, ...]] = {}
        for l_idx in range(self.num_hidden_layers):
            pfx = f"model.dfly_layers.{l_idx}."
            shapes[pfx + "input_layernorm.weight"] = (H,)
            shapes[pfx + "post_attention_layernorm.weight"] = (H,)
            shapes[pfx + "self_attn.q_a_proj.weight"] = (q_r, H)
            shapes[pfx + "self_attn.q_a_layernorm.weight"] = (q_r,)
            shapes[pfx + "self_attn.q_b_proj.weight"] = (nh * qk_d, q_r)
            shapes[pfx + "self_attn.kv_a_proj_with_mqa.weight"] = (kv_r + rope_d, H)
            shapes[pfx + "self_attn.kv_a_layernorm.weight"] = (kv_r,)
            shapes[pfx + "self_attn.kv_b_proj.weight"] = (nh * (nope_d + v_d), kv_r)
            shapes[pfx + "self_attn.linear_gate.weight"] = (nh * v_d, H)
            shapes[pfx + "self_attn.o_proj.weight"] = (H, nh * v_d)
            shapes[pfx + "self_attn.post_proj_norm.weight"] = (H,)
            shapes[pfx + "self_attn.learnable_sink_param"] = (nh,)
            shapes[pfx + "mlp.gate_proj.weight"] = (I, H)
            shapes[pfx + "mlp.up_proj.weight"] = (I, H)
            shapes[pfx + "mlp.down_proj.weight"] = (H, I)

        p = "model.dfly_layers."
        shapes[p + "mtp_fusion.enorm.weight"] = (H,)
        shapes[p + "mtp_fusion.hnorm.weight"] = (H,)
        shapes[p + "mtp_fusion.eh_proj.weight"] = (H, 2 * H)
        shapes[p + "mtp_fusion.gate"] = (H,)
        shapes[p + "mtp_fusion.gate1"] = (H,)
        shapes[p + "mtp_fusion.gate2"] = (H,)
        shapes[p + "final_norm.weight"] = (H,)

        lc_i = self.logit_correction_intermediate_size
        lc_r = self.logit_correction_rank
        shapes[p + "logit_correction.hidden_norm.weight"] = (H,)
        shapes[p + "logit_correction.embed_norm.weight"] = (H,)
        shapes[p + "logit_correction.gate_proj.weight"] = (lc_i, 2 * H)
        shapes[p + "logit_correction.up_proj.weight"] = (lc_i, 2 * H)
        shapes[p + "logit_correction.down_proj.weight"] = (lc_r, lc_i)
        shapes[p + "logit_correction.out_proj.weight"] = (self.vocab_size, lc_r)
        shapes[p + "logit_correction.slot_scale"] = (self.logit_correction_num_slots,)
        shapes[p + "confidence_head.proj.weight"] = (1, self.confidence_input_dim)
        shapes[p + "confidence_head.proj.bias"] = (1,)
        return shapes

    def expected_aci_serving_shapes(
        self, aci_r: int = 512, aci_a: int = 256
    ) -> dict[str, tuple[int, ...]]:
        """Canonical 12-tensor Wave 20 DFly2.1-ACI inference sidecar schema (`layers.4.R_proj` stripped)."""
        num_active = max(1, self.num_hidden_layers - 1)
        H = self.hidden_size
        r_dim = int(aci_r)
        a_dim = int(aci_a)
        p = "model.dfly_layers."
        shapes: dict[str, tuple[int, ...]] = {
            p + "aci_shared.G_q.weight": (a_dim, r_dim),
            p + "aci_shared.G_p.weight": (a_dim, r_dim),
            p + "aci_shared.G_bias": (a_dim,),
            p + "aci_shared.A.weight": (a_dim, r_dim),
        }
        for l_idx in range(num_active):
            lp = f"{p}layers.{l_idx}.adj_inject."
            shapes[lp + "R_proj.weight"] = (r_dim, H)
            shapes[lp + "W_write.weight"] = (H, a_dim)
        return shapes

    @classmethod
    def from_hf_config(cls, raw_cfg: dict[str, Any]) -> "DFly21Config":
        tc = raw_cfg.get("text_config") or raw_cfg
        rope = tc.get("rope_parameters") or {}
        if "deepseek_sparse_attention" in rope and isinstance(rope["deepseek_sparse_attention"], dict):
            rope = rope["deepseek_sparse_attention"]
        sec = rope.get("mrope_section") or (12, 10, 10)
        return cls(
            vocab_size=int(tc.get("vocab_size", 120832)),
            hidden_size=int(tc.get("hidden_size", 3072)),
            intermediate_size=int(raw_cfg.get("dfly_intermediate_size", tc.get("dfly_intermediate_size", 9216))),
            num_hidden_layers=int(raw_cfg.get("dfly_num_hidden_layers", tc.get("dfly_num_hidden_layers", 5))),
            num_attention_heads=int(tc.get("num_attention_heads", 32)),
            q_lora_rank=int(tc.get("q_lora_rank", 1024)),
            kv_lora_rank=int(tc.get("kv_lora_rank", 512)),
            qk_nope_head_dim=int(tc.get("qk_nope_head_dim", 192)),
            qk_rope_head_dim=int(tc.get("qk_rope_head_dim", 64)),
            v_head_dim=int(tc.get("v_head_dim", 256)),
            rms_norm_eps=float(raw_cfg.get("dfly_rms_norm_eps", tc.get("rms_norm_eps", 1e-5))),
            block_size=int(raw_cfg.get("dfly_block_size", 8)),
            logit_correction_num_slots=int(raw_cfg.get("dfly_logit_correction_num_slots", 7)),
            logit_correction_rank=int(raw_cfg.get("dfly_logit_correction_rank", 128)),
            logit_correction_intermediate_size=int(
                raw_cfg.get("dfly_logit_correction_intermediate_size", 3072)
            ),
            mask_token_id=int(raw_cfg.get("dfly_mask_token_id", 120009)),
            sample_from_anchor=bool(raw_cfg.get("dfly_sample_from_anchor", True)),
            confidence_head_with_lc=bool(raw_cfg.get("dfly_confidence_head_with_lc", True)),
            attn_post_proj_norm=bool(raw_cfg.get("dfly_attn_post_proj_norm", True)),
            target_index_topk=int(raw_cfg.get("dfly_target_index_topk", tc.get("index_topk", 2048))),
            target_kv_layers=tuple(int(x) for x in raw_cfg.get("dfly_target_kv_layers", (25, 29, 33, 37, 41))),
            rope_theta=float(rope.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            mrope_section=(int(sec[0]), int(sec[1]), int(sec[2])),
            mrope_interleaved=bool(rope.get("mrope_interleaved", True)),
        )


CANONICAL_DFLY21_SHAPES: dict[str, tuple[int, ...]] = DFly21Config().expected_serving_shapes()


# -----------------------------------------------------------------------------
# 2. Exact Megatron-Style TP Autograd Primitives (`g_TP`, `f_TP`, `TPLogSumExp`)
# -----------------------------------------------------------------------------


class _TPCopyToParallelRegion(torch.autograd.Function):
    """Megatron `g_TP`: identity in forward, AllReduce(SUM) across TP ranks in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_group: Any, tp_size: int) -> torch.Tensor:
        ctx.tp_group = tp_group
        ctx.tp_size = tp_size
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        if ctx.tp_size <= 1:
            return grad_output, None, None
        g = grad_output.contiguous().clone()
        dist.all_reduce(g, op=dist.ReduceOp.SUM, group=ctx.tp_group)
        return g, None, None


class _TPReduceFromParallelRegion(torch.autograd.Function):
    """Megatron `f_TP`: AllReduce(SUM) across TP ranks in forward, identity in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp_group: Any, tp_size: int) -> torch.Tensor:
        if tp_size <= 1:
            return x
        out = x.contiguous().clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tp_group)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        return grad_output, None, None


class _TPLogSumExp(torch.autograd.Function):
    """Exact global `logsumexp` over vocab-sharded `[..., V_local]` FP32 logits without full gather."""

    @staticmethod
    def forward(
        ctx,
        logits_local_f32: torch.Tensor,
        tp_group: Any,
        tp_size: int,
    ) -> torch.Tensor:
        local_lse = torch.logsumexp(logits_local_f32, dim=-1, keepdim=True)
        if tp_size <= 1:
            global_lse = local_lse
        else:
            parts = [torch.empty_like(local_lse) for _ in range(tp_size)]
            dist.all_gather(parts, local_lse.contiguous(), group=tp_group)
            global_lse = torch.logsumexp(torch.cat(parts, dim=-1), dim=-1, keepdim=True)
        ctx.save_for_backward(logits_local_f32, global_lse)
        return global_lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        logits_local_f32, global_lse = ctx.saved_tensors
        # Replicated scalar loss -> every rank already holds exact dL / d(global_lse).
        grad_logits = grad_out * torch.exp(logits_local_f32 - global_lse)
        return grad_logits, None, None


def tp_copy_to_parallel(x: torch.Tensor, tp_group: Any, tp_size: int) -> torch.Tensor:
    return _TPCopyToParallelRegion.apply(x, tp_group, tp_size) if tp_size > 1 else x


def tp_reduce_from_parallel(x: torch.Tensor, tp_group: Any, tp_size: int) -> torch.Tensor:
    return _TPReduceFromParallelRegion.apply(x, tp_group, tp_size) if tp_size > 1 else x


def tp_vocab_logsumexp(logits_local_f32: torch.Tensor, tp_group: Any, tp_size: int) -> torch.Tensor:
    if tp_size <= 1:
        return torch.logsumexp(logits_local_f32, dim=-1, keepdim=True)
    # `global_lse` is replicated and enters sharded vocab sums closed by `tp_reduce_from_parallel`,
    # so bracket with `tp_copy_to_parallel` (`g_TP`) to AllReduce shard partial derivatives in backward.
    global_lse = _TPLogSumExp.apply(logits_local_f32, tp_group, tp_size)
    return tp_copy_to_parallel(global_lse, tp_group, tp_size)


# -----------------------------------------------------------------------------
# 3. Differentiable DFly2.1 Modules (Exact Match to `tencent/Hy4.1-flash`)
# -----------------------------------------------------------------------------


class DFlyRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rstd).to(self.weight.dtype) * self.weight


class Hy41MRotaryEmbedding(nn.Module):
    """Interleaved M-RoPE matching `angelspec.models.ops.mrope.MRotaryEmbedding` & HYV4 MLA."""

    def __init__(
        self,
        dim: int,
        rope_theta: float = 10_000_000.0,
        mrope_section: tuple[int, int, int] = (12, 10, 10),
        interleaved: bool = True,
    ) -> None:
        super().__init__()
        if sum(mrope_section) * 2 != dim:
            # Fallback proportionally for non-64 miniature unit-test configs
            half = dim // 2
            s0 = half - 2 * (half // 3)
            s1 = half // 3
            s2 = half // 3
            mrope_section = (s0, s1, s2)
        self.dim = int(dim)
        self.base = float(rope_theta)
        self.section = mrope_section
        self.interleaved = bool(interleaved)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, S] or [B, 3, S] -> returns cos, sin of shape [B, S, dim]
        if position_ids.ndim == 2:
            pos3 = position_ids[:, None, :].expand(-1, 3, -1)
        else:
            pos3 = position_ids
        inv = self.inv_freq.to(device=device, dtype=torch.float32)
        freqs = pos3.to(device=device, dtype=torch.float32).unsqueeze(-1) * inv.view(1, 1, 1, -1)
        if self.interleaved:
            idx = torch.arange(self.dim // 2, device=device)
            h_mask = (idx % 3 == 1) & (idx < 3 * self.section[1])
            w_mask = (idx % 3 == 2) & (idx < 3 * self.section[2])
            freqs_2d = torch.where(w_mask, freqs[:, 2], torch.where(h_mask, freqs[:, 1], freqs[:, 0]))
        else:
            freqs_2d = torch.cat(
                [part[:, axis] for axis, part in enumerate(freqs.split(self.section, dim=-1))],
                dim=-1,
            )
        emb = torch.cat((freqs_2d, freqs_2d), dim=-1)
        return emb.cos(), emb.sin()


def apply_hy41_interleaved_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply HYV4 interleaved RoPE to `x` of shape `[B, S, H, D]` or `[B, S, D]`.

    Matches `angelspec.models.draft.mtp._interleaved_to_split_rope` + `_apply_rope_split`
    and maps back to interleaved layout so dot products match both AngelSpec split latents
    and vLLM in-place interleaved MLA KV latents identically.
    """
    orig_dtype = x.dtype
    has_head = x.ndim == 4
    if not has_head:
        x = x.unsqueeze(2)  # [B, S, 1, D]
    # Permute [re0, im0, re1, im1, ...] -> [re0, re1, ..., im0, im1, ...]
    d = x.shape[-1]
    x_split = x.reshape(*x.shape[:-1], d // 2, 2).transpose(-2, -1).reshape(x.shape).float()
    c = cos.float().unsqueeze(2)  # [B, S, 1, D]
    s = sin.float().unsqueeze(2)
    x1, x2 = x_split[..., : d // 2], x_split[..., d // 2 :]
    rot_split = x_split * c + torch.cat((-x2, x1), dim=-1) * s
    # Inverse permute [re_all, im_all] -> [re0, im0, re1, im1, ...]
    rot_interleaved = (
        rot_split.reshape(*x.shape[:-1], 2, d // 2).transpose(-2, -1).reshape(x.shape).to(orig_dtype)
    )
    return rot_interleaved if has_head else rot_interleaved.squeeze(2)


class DFly21MTPFusion(nn.Module):
    """`fuse012` MTP fusion: gates `[enorm(anchor_embed); hnorm(prev_target_hidden)]` into slots 0, 1, 2."""

    def __init__(self, config: DFly21Config, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        H = config.hidden_size
        self.enorm = DFlyRMSNorm(H, eps=config.rms_norm_eps, dtype=dtype)
        self.hnorm = DFlyRMSNorm(H, eps=config.rms_norm_eps, dtype=dtype)
        self.eh_proj = nn.Linear(2 * H, H, bias=False, dtype=dtype)
        self.gate = nn.Parameter(torch.zeros(H, dtype=dtype))
        self.gate1 = nn.Parameter(torch.zeros(H, dtype=dtype))
        self.gate2 = nn.Parameter(torch.zeros(H, dtype=dtype))

    def forward(self, blocks: torch.Tensor, prev_target_hidden: torch.Tensor) -> torch.Tensor:
        # blocks: [B, block_size, H], prev_target_hidden: [B, H] (target prenorm hidden at anchor - 1)
        anchor_emb = blocks[:, 0, :]
        cat_in = torch.cat(
            (self.enorm(anchor_emb), self.hnorm(prev_target_hidden.to(anchor_emb.dtype))),
            dim=-1,
        )
        fused = self.eh_proj(cat_in)  # [B, H]
        slot_gates = [torch.zeros_like(self.gate) for _ in range(blocks.shape[1])]
        slot_gates[0] = self.gate
        if blocks.shape[1] > 1:
            slot_gates[1] = self.gate1
        if blocks.shape[1] > 2:
            slot_gates[2] = self.gate2
        gate_stack = torch.stack(slot_gates, dim=0).to(fused.dtype)  # [block_size, H]
        return blocks + fused.unsqueeze(1) * gate_stack.unsqueeze(0)


class DFly21GatedMLAAttention(nn.Module):
    """Matrix-absorbed Gated-MLA over shared target `top-2048` KV latents + causal block latents."""

    def __init__(
        self,
        config: DFly21Config,
        *,
        tp_size: int = 1,
        tp_group: Any = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if config.num_attention_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads={config.num_attention_heads} not divisible by tp_size={tp_size}"
            )
        self.config = config
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.num_heads_total = int(config.num_attention_heads)
        self.num_heads_local = self.num_attention_heads_local = self.num_heads_total // self.tp_size
        self.q_lora_rank = int(config.q_lora_rank)
        self.kv_lora_rank = int(config.kv_lora_rank)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = int(config.v_head_dim)
        self.scaling = float(self.qk_head_dim ** -0.5)

        H = config.hidden_size
        H_loc = self.num_heads_local
        # Replicated low-rank input projections
        self.q_a_proj = nn.Linear(H, self.q_lora_rank, bias=False, dtype=dtype)
        self.q_a_layernorm = DFlyRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps, dtype=dtype)
        self.kv_a_proj_with_mqa = nn.Linear(
            H, self.kv_lora_rank + self.qk_rope_head_dim, bias=False, dtype=dtype
        )
        self.kv_a_layernorm = DFlyRMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps, dtype=dtype)

        # Head-sharded TP projections
        self.q_b_proj = nn.Linear(self.q_lora_rank, H_loc * self.qk_head_dim, bias=False, dtype=dtype)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            H_loc * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            dtype=dtype,
        )
        self.linear_gate = nn.Linear(H, H_loc * self.v_head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(H_loc * self.v_head_dim, H, bias=False, dtype=dtype)
        self.learnable_sink_param = nn.Parameter(torch.zeros(H_loc, dtype=dtype))
        self.post_proj_norm = (
            DFlyRMSNorm(H, eps=config.rms_norm_eps, dtype=dtype)
            if config.attn_post_proj_norm
            else None
        )

    def muon_head_specs(self) -> dict[str, tuple[int, tuple[int, ...]]]:
        """Declare per-head row splits so `HeadwiseMuonAdamW` never mixes attention heads or K/V."""
        return {
            "q_b_proj.weight": (self.qk_head_dim, (self.qk_head_dim,)),
            "linear_gate.weight": (self.v_head_dim, (self.v_head_dim,)),
            "kv_b_proj.weight": (
                self.qk_nope_head_dim + self.v_head_dim,
                (self.qk_nope_head_dim, self.v_head_dim),
            ),
        }

    def forward(
        self,
        h_norm: torch.Tensor,  # [B, S, H]
        cos_block: torch.Tensor,  # [B, S, rope_d]
        sin_block: torch.Tensor,  # [B, S, rope_d]
        ctx_ckv_kpe: torch.Tensor,  # [B, K_ctx, kv_r + rope_d]
        ctx_valid_mask: torch.Tensor,  # [B, K_ctx] bool
    ) -> torch.Tensor:
        bsz, q_len, _ = h_norm.shape
        H_loc = self.num_heads_local

        # 1. Query LoRA projection + interleaved M-RoPE
        q_a = self.q_a_layernorm(self.q_a_proj(h_norm))
        q_a_par = tp_copy_to_parallel(q_a, self.tp_group, self.tp_size)
        q = self.q_b_proj(q_a_par).view(bsz, q_len, H_loc, self.qk_head_dim)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_pe = apply_hy41_interleaved_rope(q_pe, cos_block, sin_block)

        # 2. Draft block's own KV latent + interleaved M-RoPE
        kv_raw = self.kv_a_proj_with_mqa(h_norm)
        blk_ckv_raw, blk_kpe_raw = torch.split(
            kv_raw, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        blk_ckv = tp_copy_to_parallel(
            self.kv_a_layernorm(blk_ckv_raw), self.tp_group, self.tp_size
        )
        blk_kpe = tp_copy_to_parallel(
            apply_hy41_interleaved_rope(blk_kpe_raw, cos_block, sin_block),
            self.tp_group,
            self.tp_size,
        )

        # 3. Concatenate frozen target context latents [B, K_ctx, 576] + draft block latents [B, S, 576]
        ctx_cast = (
            ctx_ckv_kpe
            if ctx_ckv_kpe.dtype == blk_ckv.dtype
            else ctx_ckv_kpe.to(blk_ckv.dtype)
        )
        ctx_ckv, ctx_kpe = torch.split(
            ctx_cast, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        all_ckv = torch.cat((ctx_ckv, blk_ckv), dim=1)  # [B, K_ctx + S, 512]
        all_kpe = torch.cat((ctx_kpe, blk_kpe), dim=1)  # [B, K_ctx + S, 64]

        # 4. Matrix-absorbed MLA attention (never decompresses [B, K_ctx + S, H_loc, 448]!)
        kv_b_w = self.kv_b_proj.weight.view(
            H_loc, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        w_uk, w_uv = torch.split(kv_b_w, [self.qk_nope_head_dim, self.v_head_dim], dim=1)
        q_absorbed = torch.einsum("bshd,hdk->bshk", q_nope, w_uk)  # [B, S, H_loc, 512]

        scores_f32 = (
            torch.einsum("bshk,btk->bhst", q_absorbed.float(), all_ckv.float())
            + torch.einsum("bshr,btr->bhst", q_pe.float(), all_kpe.float())
        ) * self.scaling

        # Build [B, 1, S, K_ctx + S] keep mask: valid target top-2048 keys + intra-block causal triangle
        k_ctx = ctx_valid_mask.shape[1]
        ctx_keep = ctx_valid_mask[:, None, None, :].expand(bsz, 1, q_len, k_ctx)
        blk_keep = torch.tril(
            torch.ones((q_len, q_len), dtype=torch.bool, device=h_norm.device)
        ).view(1, 1, q_len, q_len).expand(bsz, 1, q_len, q_len)
        keep_mask = torch.cat((ctx_keep, blk_keep), dim=-1)
        neg_inf = -1.0e30
        scores_f32 = scores_f32.masked_fill(~keep_mask, neg_inf)

        # Learnable per-head sink in denominator: total = logaddexp(lse, sink)
        lse = torch.logsumexp(scores_f32, dim=-1, keepdim=True)
        sink = self.learnable_sink_param.float().view(1, H_loc, 1, 1)
        denom = torch.logaddexp(lse, sink)
        probs = torch.exp(scores_f32 - denom).to(all_ckv.dtype)

        attn_latent = torch.einsum("bhst,btk->bshk", probs, all_ckv)  # [B, S, H_loc, 512]
        attn_out = torch.einsum("bshk,hvk->bshv", attn_latent, w_uv)  # [B, S, H_loc, 256]

        # 5. Elementwise sigmoid output gate + RowParallel o_proj + Sandwich post_proj_norm
        h_gate_in = tp_copy_to_parallel(h_norm, self.tp_group, self.tp_size)
        gate = torch.sigmoid(self.linear_gate(h_gate_in)).view(bsz, q_len, H_loc, self.v_head_dim)
        gated = (attn_out * gate).reshape(bsz, q_len, H_loc * self.v_head_dim)
        o_partial = self.o_proj(gated)
        o_out = tp_reduce_from_parallel(o_partial, self.tp_group, self.tp_size)
        if self.post_proj_norm is not None:
            o_out = self.post_proj_norm(o_out)
        return o_out


class DFly21DenseMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        tp_size: int = 1,
        tp_group: Any = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if intermediate_size % tp_size != 0:
            raise ValueError(
                f"intermediate_size={intermediate_size} not divisible by tp_size={tp_size}"
            )
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        i_loc = intermediate_size // self.tp_size
        self.gate_proj = nn.Linear(hidden_size, i_loc, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, i_loc, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(i_loc, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_par = tp_copy_to_parallel(x, self.tp_group, self.tp_size)
        act = F.silu(self.gate_proj(x_par)) * self.up_proj(x_par)
        out_partial = self.down_proj(act)
        return tp_reduce_from_parallel(out_partial, self.tp_group, self.tp_size)


class DFly21DecoderLayer(nn.Module):
    def __init__(
        self,
        config: DFly21Config,
        *,
        tp_size: int = 1,
        tp_group: Any = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.input_layernorm = DFlyRMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=dtype)
        self.self_attn = DFly21GatedMLAAttention(
            config, tp_size=tp_size, tp_group=tp_group, dtype=dtype
        )
        self.post_attention_layernorm = DFlyRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        self.mlp = DFly21DenseMLP(
            config.hidden_size,
            config.intermediate_size,
            tp_size=tp_size,
            tp_group=tp_group,
            dtype=dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos_block: torch.Tensor,
        sin_block: torch.Tensor,
        ctx_ckv_kpe: torch.Tensor,
        ctx_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        h_attn = self.self_attn(
            self.input_layernorm(hidden_states),
            cos_block,
            sin_block,
            ctx_ckv_kpe,
            ctx_valid_mask,
        )
        hidden_states = hidden_states + h_attn
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class DFly21LogitCorrection(nn.Module):
    """Low-rank (`rank=128`) predecessor-token-conditioned logit residual with 7-slot scale."""

    def __init__(
        self,
        config: DFly21Config,
        *,
        tp_size: int = 1,
        tp_group: Any = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        H = config.hidden_size
        lc_i = config.logit_correction_intermediate_size
        lc_r = config.logit_correction_rank
        if lc_i % tp_size != 0 or config.vocab_size % tp_size != 0:
            raise ValueError(
                f"lc_intermediate={lc_i} and vocab_size={config.vocab_size} must divide tp_size={tp_size}"
            )
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.rank = lc_r
        self.num_slots = int(config.logit_correction_num_slots)
        i_loc = lc_i // self.tp_size
        v_loc = config.vocab_size // self.tp_size

        self.hidden_norm = DFlyRMSNorm(H, eps=config.rms_norm_eps, dtype=dtype)
        self.embed_norm = DFlyRMSNorm(H, eps=config.rms_norm_eps, dtype=dtype)
        self.gate_proj = nn.Linear(2 * H, i_loc, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(2 * H, i_loc, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(i_loc, lc_r, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(lc_r, v_loc, bias=False, dtype=dtype)
        self.slot_scale = nn.Parameter(torch.ones(self.num_slots, dtype=dtype))

    def forward_low(self, step_hidden: torch.Tensor, prev_embed: torch.Tensor) -> torch.Tensor:
        # step_hidden, prev_embed: [B, D_slots, H] -> returns scaled lc_low [B, D_slots, rank]
        comb = torch.cat(
            (self.hidden_norm(step_hidden), self.embed_norm(prev_embed.to(step_hidden.dtype))),
            dim=-1,
        )
        comb_par = tp_copy_to_parallel(comb, self.tp_group, self.tp_size)
        mid = F.silu(self.gate_proj(comb_par)) * self.up_proj(comb_par)
        low = tp_reduce_from_parallel(self.down_proj(mid), self.tp_group, self.tp_size)
        slots = step_hidden.shape[1]
        scale = self.slot_scale[:slots].to(low.dtype).view(1, slots, 1)
        return low * scale

    def project_vocab_local(self, lc_low: torch.Tensor) -> torch.Tensor:
        low_par = tp_copy_to_parallel(lc_low, self.tp_group, self.tp_size)
        return self.out_proj(low_par)


class DFly21ConfidenceHead(nn.Module):
    def __init__(self, input_dim: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, 1, bias=True, dtype=dtype)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features).squeeze(-1)



class _ZeroPreservingResidualAdd(torch.autograd.Function):
    """Bit-exact Step-0 identity (preserving IEEE-754 `-0.0` `0x8000`) with unobstructed autograd."""

    @staticmethod
    def forward(
        ctx,
        u_bt: torch.Tensor,
        scaled_delta_f32: torch.Tensor,
        slot_mask_f32: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(slot_mask_f32)
        ctx.u_dtype = u_bt.dtype
        updated = (u_bt.float() + scaled_delta_f32).to(u_bt.dtype)
        nonzero = (scaled_delta_f32 != 0.0) & (slot_mask_f32 > 0.5)
        if u_bt.dtype == torch.bfloat16:
            out_bits = torch.where(
                nonzero, updated.view(torch.int16), u_bt.view(torch.int16)
            )
            return out_bits.view(torch.bfloat16)
        return torch.where(nonzero, updated, u_bt)

    @staticmethod
    def backward(
        ctx, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        (slot_mask_f32,) = ctx.saved_tensors
        return grad_out.to(ctx.u_dtype), grad_out.float() * slot_mask_f32, None


def _init_orthogonal_fp32_cast(weight: torch.Tensor, seed: int) -> None:
    """Deterministic FP32 QR orthogonal init (safe for BF16 & bitwise identical across TP ranks)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    tmp = torch.empty(tuple(weight.shape), dtype=torch.float32, device="cpu")
    nn.init.orthogonal_(tmp, generator=gen)
    with torch.no_grad():
        weight.copy_(tmp.to(device=weight.device, dtype=weight.dtype))


def build_aci_whitened_pca_transfer_space(
    lm_head_weight: torch.Tensor,
    r: int = 512,
) -> dict[str, torch.Tensor]:
    """Compute whitened token direction table `C_table [V, r]` and projection `P_r [H, r]` in FP64."""
    if lm_head_weight.ndim != 2:
        raise ValueError(
            f"Expected 2-D lm_head.weight [V, H], got shape={tuple(lm_head_weight.shape)}"
        )
    vocab_size, hidden_size = int(lm_head_weight.shape[0]), int(lm_head_weight.shape[1])
    if r <= 0 or r > hidden_size:
        raise ValueError(f"r must be in [1, {hidden_size}], got r={r}")

    w64 = lm_head_weight.detach().to(device="cpu", dtype=torch.float64)
    mu = w64.mean(dim=0, keepdim=True)
    wc = w64 - mu

    cov = (wc.T @ wc) / float(max(vocab_size - 1, 1))
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = torch.linalg.eigh(cov)

    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(1e-12)
    top_vals = eigvals_desc[:r]
    top_vecs = eigvecs[:, order[:r]]

    # Deterministic sign canonicalization so eigenvectors match across platforms
    max_abs_idx = top_vecs.abs().argmax(dim=0, keepdim=True)
    signs = torch.sign(torch.gather(top_vecs, 0, max_abs_idx))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    top_vecs = top_vecs * signs

    inv_rel_std = (top_vals / top_vals.mean()).rsqrt()
    p_r_f64 = top_vecs * inv_rel_std.unsqueeze(0)

    proj_vocab = wc @ p_r_f64
    c_table = (
        F.normalize(proj_vocab, p=2, dim=-1, eps=1e-12)
        .to(torch.bfloat16)
        .contiguous()
    )
    p_r = p_r_f64.to(torch.bfloat16).contiguous()

    total_var = eigvals.clamp_min(0.0).sum().clamp_min(1e-12)
    evr = (top_vals / total_var).to(torch.float32).contiguous()
    return {
        "C_table": c_table,
        "P_r": p_r,
        "lm_head_mean": mu.squeeze(0).to(torch.float32).contiguous(),
        "explained_variance_ratio": evr,
    }


def load_target_lm_head_from_checkpoint(checkpoint_path: Path) -> torch.Tensor:
    """Load full target `lm_head.weight [V, H]` on CPU without loading the full target model."""
    from safetensors import safe_open

    if checkpoint_path.is_file():
        if checkpoint_path.suffix in (".pt", ".pth", ".bin"):
            blob = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
            for k in (
                "lm_head.weight",
                "language_model.lm_head.weight",
                "model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
            ):
                if k in blob:
                    return blob[k]
            if len(blob) == 1:
                only_v = next(iter(blob.values()))
                if isinstance(only_v, torch.Tensor) and only_v.ndim == 2:
                    return only_v
            raise KeyError(f"Could not locate lm_head.weight in {checkpoint_path}")
        with safe_open(str(checkpoint_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for k in (
                "lm_head.weight",
                "language_model.lm_head.weight",
                "model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
            ):
                if k in keys:
                    return f.get_tensor(k)
            if len(keys) == 1:
                t = f.get_tensor(next(iter(keys)))
                if t.ndim == 2:
                    return t
        raise KeyError(f"Could not locate lm_head.weight in {checkpoint_path}")

    index_path = checkpoint_path / "model.safetensors.index.json"
    single_file = checkpoint_path / "model.safetensors"
    cands = (
        "lm_head.weight",
        "language_model.lm_head.weight",
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
    )
    if index_path.is_file():
        wm: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        for ck in cands:
            if ck in wm:
                sh_file = checkpoint_path / wm[ck]
                with safe_open(str(sh_file), framework="pt", device="cpu") as f:
                    return f.get_tensor(ck)
    if single_file.is_file():
        with safe_open(str(single_file), framework="pt", device="cpu") as f:
            present = set(f.keys())
            for ck in cands:
                if ck in present:
                    return f.get_tensor(ck)
    raise FileNotFoundError(
        f"Could not locate target lm_head.weight in {checkpoint_path}"
    )


class DFly21ACIShared(nn.Module):
    """Shared cross-boundary gating & message projections (`Single-Factor Zero-Init`: only `G_p=0, G_bias=0`)."""

    def __init__(
        self,
        r: int = 512,
        a: int = 256,
        *,
        dtype: torch.dtype = torch.bfloat16,
        init_seed: int = 202620,
    ) -> None:
        super().__init__()
        self.r = int(r)
        self.a = int(a)
        self.G_q = nn.Linear(self.r, self.a, bias=False, dtype=dtype)
        self.G_p = nn.Linear(self.r, self.a, bias=False, dtype=dtype)
        self.G_bias = nn.Parameter(torch.zeros(self.a, dtype=dtype))
        self.A = nn.Linear(self.r, self.a, bias=False, dtype=dtype)

        _init_orthogonal_fp32_cast(self.G_q.weight, init_seed + 11)
        nn.init.zeros_(self.G_p.weight)
        _init_orthogonal_fp32_cast(self.A.weight, init_seed + 29)


class DFly21LayerAdjInject(nn.Module):
    """Per-layer whitened readout `R_proj = P_r^T` and zero-init residual writer `W_write = 0`."""

    def __init__(
        self,
        hidden_size: int,
        r: int = 512,
        a: int = 256,
        *,
        has_write: bool = True,
        p_r_init: torch.Tensor | None = None,
        dtype: torch.dtype = torch.bfloat16,
        init_seed: int = 202620,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.r = int(r)
        self.a = int(a)
        self.has_write = bool(has_write)
        self.R_proj = nn.Linear(self.hidden_size, self.r, bias=False, dtype=dtype)
        if p_r_init is not None:
            if tuple(p_r_init.shape) != (self.hidden_size, self.r):
                raise ValueError(
                    f"Expected P_r shape ({self.hidden_size}, {self.r}), got {tuple(p_r_init.shape)}"
                )
            with torch.no_grad():
                self.R_proj.weight.copy_(
                    p_r_init.T.contiguous().to(
                        device=self.R_proj.weight.device, dtype=dtype
                    )
                )
        else:
            _init_orthogonal_fp32_cast(self.R_proj.weight, init_seed + 53)

        if self.has_write:
            self.W_write: nn.Linear | None = nn.Linear(
                self.a, self.hidden_size, bias=False, dtype=dtype
            )
            nn.init.zeros_(self.W_write.weight)
        else:
            self.W_write = None


def compute_aci_cosine_emb_loss(
    aci_unit_dirs: list[torch.Tensor],
    target_token_ids: torch.Tensor,
    c_table: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shallow-to-deep cosine alignment `L_emb = mean_{l, s} (1 - cos(e_{l, s}, C_{y_s}))` (no 120,832 CE)."""
    if not aci_unit_dirs:
        return torch.zeros((), dtype=torch.float32, device=target_token_ids.device)
    target_c = F.embedding(target_token_ids, c_table).float()
    target_c = F.normalize(target_c, p=2, dim=-1, eps=1e-12)
    mask = (
        torch.ones_like(target_token_ids, dtype=torch.float32)
        if valid_mask is None
        else valid_mask.float()
    )
    denom = mask.sum().clamp_min(1.0)
    acc = torch.zeros((), dtype=torch.float32, device=target_token_ids.device)
    for e_l in aci_unit_dirs:
        cos_sim = (e_l.float() * target_c).sum(dim=-1)
        acc = acc + ((1.0 - cos_sim) * mask).sum() / denom
    return acc / float(len(aci_unit_dirs))


class TrainableDFly21Model(nn.Module):
    """Complete 91-parameter differentiable `DFly2.1` drafter with frozen target embed & LM head."""

    def __init__(
        self,
        config: DFly21Config,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group: Any = None,
        dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = True,
        own_frozen_embeddings: bool = True,
    ) -> None:
        super().__init__()
        if config.vocab_size % tp_size != 0:
            raise ValueError(f"vocab_size={config.vocab_size} must divide tp_size={tp_size}")
        self.config = config
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.vocab_per_rank = config.vocab_size // self.tp_size
        self.vocab_start = self.tp_rank * self.vocab_per_rank
        self.vocab_end = self.vocab_start + self.vocab_per_rank
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.rotary_emb = Hy41MRotaryEmbedding(
            config.qk_rope_head_dim,
            rope_theta=config.rope_theta,
            mrope_section=config.mrope_section,
            interleaved=config.mrope_interleaved,
        )
        self.mtp_fusion = DFly21MTPFusion(config, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                DFly21DecoderLayer(config, tp_size=tp_size, tp_group=tp_group, dtype=dtype)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = DFlyRMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=dtype)
        self.logit_correction = DFly21LogitCorrection(
            config, tp_size=tp_size, tp_group=tp_group, dtype=dtype
        )
        self.confidence_head = DFly21ConfidenceHead(config.confidence_input_dim, dtype=dtype)
        self.aci_enabled: bool = False
        self.aci_r: int = 0
        self.aci_a: int = 0
        self.aci_shared: DFly21ACIShared | None = None
        self.register_buffer("aci_c_table", None, persistent=False)
        self._last_aci_unit_dirs: list[torch.Tensor] = []

        # Frozen target embed_tokens (full [V, H] or externally bound callback) & local lm_head shard [V_loc, H].
        # Store external embed callback inside a plain tuple via object.__setattr__ so nn.Module never
        # registers target VocabParallelEmbedding as a child submodule in state_dict / named_parameters.
        object.__setattr__(self, "_external_embed_box", ())
        if own_frozen_embeddings:
            self.register_buffer(
                "frozen_embed_weight",
                torch.zeros((config.vocab_size, config.hidden_size), dtype=dtype),
                persistent=False,
            )
            self.register_buffer(
                "frozen_lm_head_local",
                torch.zeros((self.vocab_per_rank, config.hidden_size), dtype=dtype),
                persistent=False,
            )
        else:
            self.register_buffer("frozen_embed_weight", None, persistent=False)
            self.register_buffer("frozen_lm_head_local", None, persistent=False)

    def bind_frozen_target_heads(
        self,
        *,
        embed_fn: Any = None,
        embed_weight: torch.Tensor | None = None,
        lm_head_local_weight: torch.Tensor,
    ) -> None:
        object.__setattr__(self, "_external_embed_box", (embed_fn,) if embed_fn is not None else ())
        if embed_weight is not None:
            self.register_buffer("frozen_embed_weight", embed_weight.detach(), persistent=False)
        self.register_buffer("frozen_lm_head_local", lm_head_local_weight.detach(), persistent=False)

    @torch.no_grad()
    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self._external_embed_box:
            return self._external_embed_box[0](token_ids)
        assert self.frozen_embed_weight is not None
        return F.embedding(token_ids, self.frozen_embed_weight)

    def configure_stage(
        self, stage: int, *, freeze_confidence_head: bool = False
    ) -> tuple[int, int]:
        """Stage 1 = heads/fusion only (~65M); Stage 2 = full 5L + heads (~0.85B).

        When `freeze_confidence_head=True`, `confidence_head.proj.{weight,bias}` stay frozen at
        Stock `T=0` calibration so live `PROFILE=fast` `AdaptiveVerification` (`VERIFY_COST_SCALE=2.6`)
        and `dfly_conf_survival_gate` retain their exact Stock draft-depth distribution, while
        `export_dfly21_sidecar_safetensors(..., only_trainable=False)` still exports all 91 keys.
        """
        if stage not in (1, 2):
            raise ValueError(f"stage must be 1 or 2, got {stage}")
        train_trunk = stage == 2
        for p in self.layers.parameters():
            p.requires_grad = train_trunk
        for mod in (self.mtp_fusion, self.final_norm, self.logit_correction):
            for p in mod.parameters():
                p.requires_grad = True
        for p in self.confidence_head.parameters():
            p.requires_grad = not bool(freeze_confidence_head)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total


    def enable_aci(
        self,
        *,
        r: int = 512,
        a: int = 256,
        p_r: torch.Tensor | None = None,
        c_table: torch.Tensor | None = None,
        init_seed: int = 202620,
    ) -> None:
        """Attach Wave 20 DFly2.1-ACI v2 (`l = 0..L-2` active writers + `l = L-1` readout supervision)."""
        dev = next(self.parameters()).device
        dt = self.final_norm.weight.dtype
        self.aci_enabled = True
        self.aci_r = int(r)
        self.aci_a = int(a)
        self.aci_shared = DFly21ACIShared(
            r=self.aci_r, a=self.aci_a, dtype=dt, init_seed=init_seed
        ).to(dev)
        num_layers = len(self.layers)
        for l_idx, layer in enumerate(self.layers):
            layer.adj_inject = DFly21LayerAdjInject(
                self.config.hidden_size,
                r=self.aci_r,
                a=self.aci_a,
                has_write=(l_idx < num_layers - 1),
                p_r_init=p_r,
                dtype=dt,
                init_seed=init_seed + l_idx * 97,
            ).to(dev)
        if c_table is not None:
            if tuple(c_table.shape) != (self.config.vocab_size, self.aci_r):
                raise ValueError(
                    f"Expected C_table shape ({self.config.vocab_size}, {self.aci_r}), got {tuple(c_table.shape)}"
                )
            self.register_buffer(
                "aci_c_table",
                c_table.detach().to(device=dev, dtype=dt).contiguous(),
                persistent=False,
            )

    def aci_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        if not self.aci_enabled:
            return []
        out: list[tuple[str, nn.Parameter]] = []
        for n, p in self.named_parameters():
            if n.startswith("aci_shared.") or ".adj_inject." in n:
                out.append((n, p))
        return out

    def configure_aci_stage(self, aci_stage: int) -> tuple[int, int]:
        """Configure 3-stage Wave 20 CPT parameter trainability (`1`: ACI only, `2`: DFly+LC+ACI, `3`: conf BCE)."""
        if not self.aci_enabled:
            raise RuntimeError("Call model.enable_aci(...) before configure_aci_stage(...)")
        if aci_stage not in (1, 2, 3):
            raise ValueError(f"aci_stage must be 1, 2, or 3, got {aci_stage}")

        if aci_stage == 1:
            for p in self.parameters():
                p.requires_grad = False
            for _, p in self.aci_named_parameters():
                p.requires_grad = True
        elif aci_stage == 2:
            for p in self.parameters():
                p.requires_grad = True
            for p in self.confidence_head.parameters():
                p.requires_grad = False
        else:
            for p in self.parameters():
                p.requires_grad = False
            for p in self.confidence_head.parameters():
                p.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total

    def _trunk_or_aci_requires_grad(self) -> bool:
        for n, p in self.named_parameters():
            if not n.startswith("confidence_head.") and p.requires_grad:
                return True
        return False

    def _apply_aci_boundary(
        self,
        l_idx: int,
        hidden: torch.Tensor,
        *,
        slot_offset: int,
        num_slots: int,
        target_token_ids: torch.Tensor | None = None,
        p_sub: float = 0.0,
        step_seed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply ACI v2 readout & adjacent causal injection at layer `l_idx` on `[B, block_size, H]`."""
        assert self.aci_shared is not None
        adj: DFly21LayerAdjInject = getattr(self.layers[l_idx], "adj_inject")
        bsz, bw, _ = hidden.shape
        raw_z = adj.R_proj(hidden)
        inv_norm = torch.rsqrt(raw_z.float().pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        e_full = raw_z.float() * inv_norm
        e_pred = e_full[:, slot_offset : slot_offset + num_slots, :]

        if not adj.has_write or adj.W_write is None:
            return hidden, e_pred

        sqrt_r = math.sqrt(self.aci_r)
        z_curr = (e_full * sqrt_r).to(hidden.dtype)

        # Active receiver slots under sample_from_anchor=True (slot 0 sender, slots 1..num_slots-1 receivers, slot >=num_slots inactive)
        recv_start = slot_offset + 1
        recv_end = min(bw, slot_offset + num_slots)
        n_recv = max(0, recv_end - recv_start)
        if n_recv == 0:
            return hidden, e_pred

        z_prev_full = torch.zeros_like(z_curr)
        z_model_prev = z_curr[:, recv_start - 1 : recv_end - 1, :]
        if (
            p_sub > 0.0
            and self.training
            and target_token_ids is not None
            and self.aci_c_table is not None
        ):
            y_prev = target_token_ids[:, :n_recv]
            z_teacher_prev = (
                F.normalize(F.embedding(y_prev, self.aci_c_table).float(), p=2, dim=-1, eps=1e-12)
                * sqrt_r
            ).to(hidden.dtype)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(step_seed) * 1009 + l_idx * 131 + 17)
            sub_mask = (
                torch.rand((bsz, n_recv, 1), generator=gen, dtype=torch.float32) < float(p_sub)
            ).to(device=hidden.device)
            z_prev_recv = torch.where(sub_mask, z_teacher_prev, z_model_prev)
        else:
            z_prev_recv = z_model_prev
        z_prev_full[:, recv_start:recv_end, :] = z_prev_recv

        slot_mask = hidden.new_zeros((1, bw, 1), dtype=torch.float32)
        slot_mask[:, recv_start:recv_end, :] = 1.0

        gq = self.aci_shared.G_q(z_curr).float()
        gp = self.aci_shared.G_p(z_prev_full).float()
        a_msg = self.aci_shared.A(z_prev_full).float()
        gate = torch.sigmoid(gq + gp + self.aci_shared.G_bias.float().view(1, 1, -1))
        gated_msg = (gate * a_msg * slot_mask).to(hidden.dtype)

        raw_delta = adj.W_write(gated_msg).float()
        rms_u = torch.sqrt(hidden.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        hidden_out = _ZeroPreservingResidualAdd.apply(
            hidden, rms_u * raw_delta, slot_mask
        )
        return hidden_out, e_pred

    def tp_shard_axis_map(self) -> dict[str, int]:
        """Map trainable parameter names to their global TP concat dim (0 or 1) if sharded."""
        if self.tp_size <= 1:
            return {}
        axes: dict[str, int] = {}
        for l_idx in range(self.config.num_hidden_layers):
            p = f"layers.{l_idx}."
            axes[p + "self_attn.q_b_proj.weight"] = 0
            axes[p + "self_attn.kv_b_proj.weight"] = 0
            axes[p + "self_attn.linear_gate.weight"] = 0
            axes[p + "self_attn.learnable_sink_param"] = 0
            axes[p + "self_attn.o_proj.weight"] = 1
            axes[p + "mlp.gate_proj.weight"] = 0
            axes[p + "mlp.up_proj.weight"] = 0
            axes[p + "mlp.down_proj.weight"] = 1
        axes["logit_correction.gate_proj.weight"] = 0
        axes["logit_correction.up_proj.weight"] = 0
        axes["logit_correction.down_proj.weight"] = 1
        axes["logit_correction.out_proj.weight"] = 0
        return axes

    def forward_blocks(
        self,
        anchor_tokens: torch.Tensor,  # [B] int64 (x_{a_i})
        anchor_positions: torch.Tensor,  # [B] int64 (a_i)
        prev_target_hidden: torch.Tensor,  # [B, H] target prenorm hidden at a_i - 1
        teacher_previous_ids: torch.Tensor,  # [B, 7] int64 ([x_{a_i}, ..., x_{a_i + 6}])
        layer_ctx_ckv_kpe: list[torch.Tensor],  # 5 x [B, K_ctx, 576]
        layer_ctx_valid: list[torch.Tensor],  # 5 x [B, K_ctx] bool
        *,
        target_token_ids: torch.Tensor | None = None,
        aci_p_sub: float = 0.0,
        aci_step_seed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(student_logits_local [B, 7, V_loc], conf_logits [B, 7], step_hidden [B, 7, H])`."""
        assert self.frozen_lm_head_local is not None, "Call bind_frozen_target_heads first"
        bsz = int(anchor_tokens.shape[0])
        bw = self.config.block_size
        num_slots = self.config.logit_correction_num_slots
        slot_offset = 0 if self.config.sample_from_anchor else 1
        dev = anchor_tokens.device

        # Construct block input tokens: [x_{a_i}, mask, mask, ..., mask] of width 8
        mask_cols = torch.full(
            (bsz, bw - 1), self.config.mask_token_id, dtype=anchor_tokens.dtype, device=dev
        )
        block_ids = torch.cat((anchor_tokens.unsqueeze(1), mask_cols), dim=1)  # [B, 8]
        offsets = torch.arange(bw, device=dev, dtype=anchor_positions.dtype).unsqueeze(0)
        block_pos = anchor_positions.unsqueeze(1) + offsets  # [B, 8]

        with torch.no_grad():
            raw_embeds = self.embed_tokens(block_ids)  # [B, 8, H]
            prev_embeds = self.embed_tokens(teacher_previous_ids)  # [B, 7, H]

        need_trunk_grad = torch.is_grad_enabled() and self._trunk_or_aci_requires_grad()
        aci_dirs: list[torch.Tensor] = []
        with torch.set_grad_enabled(need_trunk_grad):
            cos_blk, sin_blk = self.rotary_emb(block_pos, dev)
            hidden = self.mtp_fusion(raw_embeds, prev_target_hidden)

            for l_idx, layer in enumerate(self.layers):
                ctx_kv = layer_ctx_ckv_kpe[l_idx]
                ctx_m = layer_ctx_valid[l_idx]
                if self.gradient_checkpointing and torch.is_grad_enabled() and hidden.requires_grad:
                    hidden = checkpoint(
                        layer,
                        hidden,
                        cos_blk,
                        sin_blk,
                        ctx_kv,
                        ctx_m,
                        use_reentrant=False,
                    )
                else:
                    hidden = layer(hidden, cos_blk, sin_blk, ctx_kv, ctx_m)
                if self.aci_enabled:
                    hidden, e_pred = self._apply_aci_boundary(
                        l_idx,
                        hidden,
                        slot_offset=slot_offset,
                        num_slots=num_slots,
                        target_token_ids=target_token_ids,
                        p_sub=aci_p_sub,
                        step_seed=aci_step_seed,
                    )
                    aci_dirs.append(e_pred)

            step_hidden = self.final_norm(hidden[:, slot_offset : slot_offset + num_slots, :])  # [B, 7, H]

            # Base shared-head local logits + predecessor-conditioned LogitCorrection local delta
            step_h_par = tp_copy_to_parallel(step_hidden, self.tp_group, self.tp_size)
            base_logits_local = F.linear(step_h_par, self.frozen_lm_head_local)
            lc_low = self.logit_correction.forward_low(step_hidden, prev_embeds)  # [B, 7, 128]
            lc_delta_local = self.logit_correction.project_vocab_local(lc_low)
            student_logits_local = base_logits_local + lc_delta_local
        self._last_aci_unit_dirs = aci_dirs

        # Detached features into confidence_head so BCE calibrates acceptance without perturbing trunk
        if self.config.confidence_head_with_lc:
            conf_in = torch.cat((step_hidden.detach(), lc_low.detach()), dim=-1)
        else:
            conf_in = step_hidden.detach()
        conf_logits = self.confidence_head(conf_in)  # [B, 7]
        return student_logits_local, conf_logits, step_hidden


# -----------------------------------------------------------------------------
# 4. Head-Wise `MuonAdamW` Optimizer (`AngelSpec` + `pierrelouisdelx` Recipe)
# -----------------------------------------------------------------------------


def adjust_lr_for_muon(lr: float, matrix_shape: tuple[int, int], matched_adamw_rms: float = 0.2) -> float:
    a_dim, b_dim = int(matrix_shape[0]), int(matrix_shape[1])
    return float(lr) * math.sqrt(max(a_dim, b_dim)) * float(matched_adamw_rms)


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
    work_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization over leading batch dims `[..., M, N]`."""
    if grad.ndim < 2:
        raise ValueError(f"Newton-Schulz requires >=2-D tensor, got {tuple(grad.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.to(work_dtype)
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    denom = x.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7).to(work_dtype)
    x = x / denom
    for _ in range(steps):
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transpose:
        x = x.mT
    return x


def is_dfly21_muon_param(name: str, param: torch.Tensor) -> bool:
    """Exclude 1-D norms/gates/scales, vocab readouts (`out_proj`), and `confidence_head`."""
    if param.ndim != 2:
        return False
    low = name.lower()
    for excluded in (
        "embed_tokens",
        "lm_head",
        "logit_correction.out_proj",
        "confidence_head",
        "aci_shared",
        ".adj_inject.",
    ):
        if excluded in low:
            return False
    return True


class HeadwiseMuonAdamW:
    """FP32-master hybrid optimizer combining Head-Wise Newton-Schulz Muon and AdamW."""

    def __init__(
        self,
        model: TrainableDFly21Model,
        *,
        lr: float = 1.0e-5,
        min_lr: float = 1.0e-6,
        total_steps: int = 1000,
        warmup_ratio: float = 0.03,
        optimizer_type: str = "muon",
        adamw_weight_decay: float = 0.0,
        muon_weight_decay: float = 0.01,
        max_grad_norm: float = 0.5,
        betas: tuple[float, float] = (0.9, 0.999),
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        muon_matched_adamw_rms: float = 0.2,
        gate12_lr_mult: float = 1.0,
        norm_1d_lr_mult: float = 1.0,
        head_lr_mult: float = 1.0,
        conf_lr_mult: float = 1.0,
        aci_lr_mult: float = 1.0,
    ) -> None:
        self.model = model
        self.optimizer_type = optimizer_type.lower()
        if self.optimizer_type not in ("muon", "adamw"):
            raise ValueError(f"Unsupported optimizer_type={optimizer_type!r}")
        self.base_lr = float(lr)
        self.min_lr = float(min_lr)
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, int(round(warmup_ratio * self.total_steps)))
        self.max_grad_norm = float(max_grad_norm)
        self.muon_weight_decay = float(muon_weight_decay)
        self.muon_momentum = float(muon_momentum)
        self.muon_nesterov = bool(muon_nesterov)
        self.muon_ns_steps = int(muon_ns_steps)
        self.muon_matched_adamw_rms = float(muon_matched_adamw_rms)
        self.gate12_lr_mult = float(gate12_lr_mult)
        self.norm_1d_lr_mult = float(norm_1d_lr_mult)
        self.head_lr_mult = float(head_lr_mult)
        self.conf_lr_mult = float(conf_lr_mult)
        self.aci_lr_mult = float(aci_lr_mult)
        self.step_count = 0

        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not named:
            raise ValueError("Model has 0 trainable parameters")
        self.param_names = [n for n, _ in named]
        self.model_params = [p for _, p in named]
        self.fp32_params = [p.detach().clone().to(torch.float32) for p in self.model_params]
        for mp in self.fp32_params:
            mp.requires_grad = True

        self.tp_shard_axes = model.tp_shard_axis_map()
        self.head_specs: dict[str, tuple[int, tuple[int, ...]]] = {}
        for prefix, mod in model.named_modules():
            fn = getattr(mod, "muon_head_specs", None)
            if callable(fn):
                for rel_name, spec in fn().items():
                    full_name = f"{prefix}.{rel_name}" if prefix else rel_name
                    if full_name in self.param_names:
                        self.head_specs[full_name] = spec

        if self.optimizer_type == "muon":
            self.muon_indices = [
                i
                for i, (n, mp) in enumerate(zip(self.param_names, self.fp32_params))
                if is_dfly21_muon_param(n, mp)
            ]
        else:
            self.muon_indices = []
        muon_set = set(self.muon_indices)
        self.adamw_indices = [i for i in range(len(self.fp32_params)) if i not in muon_set]
        self.muon_bufs = {i: torch.zeros_like(self.fp32_params[i]) for i in self.muon_indices}

        # Group AdamW parameters by scale-aware LR multiplier & weight decay (no WD on 1-D or conf head)
        grouped_adamw: dict[tuple[float, float], list[torch.Tensor]] = defaultdict(list)
        for i in self.adamw_indices:
            pname = self.param_names[i]
            mp = self.fp32_params[i]
            if pname.startswith("confidence_head."):
                lr_m = self.conf_lr_mult
                wd = 0.0
            elif pname.startswith("aci_shared.") or ".adj_inject." in pname:
                lr_m = self.aci_lr_mult
                wd = 0.0
            elif pname in ("mtp_fusion.gate1", "mtp_fusion.gate2"):
                lr_m = self.gate12_lr_mult
                wd = 0.0
            elif mp.ndim <= 1:
                lr_m = self.norm_1d_lr_mult
                wd = 0.0
            elif pname.startswith("logit_correction.") or pname.startswith("mtp_fusion.eh_proj"):
                lr_m = self.head_lr_mult
                wd = float(adamw_weight_decay)
            else:
                lr_m = 1.0
                wd = float(adamw_weight_decay)
            grouped_adamw[(lr_m, wd)].append(mp)

        param_groups = [
            {"params": plist, "lr": self.base_lr * lr_m, "weight_decay": wd, "lr_mult": lr_m}
            for (lr_m, wd), plist in sorted(grouped_adamw.items(), key=lambda kv: kv[0])
        ]
        self.adamw = (
            torch.optim.AdamW(
                param_groups,
                lr=self.base_lr,
                betas=betas,
            )
            if param_groups
            else None
        )
        self._apply_scheduled_lr()

    def current_lr(self) -> float:
        s = self.step_count
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return self.base_lr * float(s + 1) / float(self.warmup_steps)
        denom = max(1, self.total_steps - self.warmup_steps)
        prog = min(1.0, max(0.0, float(s - self.warmup_steps) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def _apply_scheduled_lr(self) -> float:
        lr = self.current_lr()
        if self.adamw is not None:
            for g in self.adamw.param_groups:
                g["lr"] = lr * float(g.get("lr_mult", 1.0))
        return lr

    def zero_grad(self) -> None:
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=True)
        for p in self.model_params:
            p.grad = None
        for mp in self.fp32_params:
            mp.grad = None

    def _compute_global_grad_norm(self) -> float:
        tp_size = self.model.tp_size
        tp_group = self.model.tp_group
        if tp_size > 1:
            # Keep replicated parameters bitwise-synchronized across TP ranks over hundreds of steps.
            for name, mp in zip(self.param_names, self.fp32_params):
                if mp.grad is not None and name not in self.tp_shard_axes:
                    dist.all_reduce(mp.grad, op=dist.ReduceOp.AVG, group=tp_group)
        rep_sq = torch.zeros((), dtype=torch.float64, device=self.fp32_params[0].device)
        sh_sq = torch.zeros((), dtype=torch.float64, device=self.fp32_params[0].device)
        for name, mp in zip(self.param_names, self.fp32_params):
            if mp.grad is None:
                continue
            sq = mp.grad.double().pow(2).sum()
            if name in self.tp_shard_axes:
                sh_sq = sh_sq + sq
            else:
                rep_sq = rep_sq + sq
        if tp_size > 1:
            dist.all_reduce(sh_sq, op=dist.ReduceOp.SUM, group=tp_group)
        total_norm = torch.sqrt(rep_sq + sh_sq).item()
        if self.max_grad_norm > 0.0 and total_norm > self.max_grad_norm:
            clip_coef = self.max_grad_norm / (total_norm + 1e-12)
            for mp in self.fp32_params:
                if mp.grad is not None:
                    mp.grad.mul_(clip_coef)
        return float(total_norm)

    @torch.no_grad()
    def _orthogonalize_matrix(self, name: str, update: torch.Tensor, lr: float) -> None:
        """Apply head-wise or TP-gathered 2-D Newton-Schulz update in-place onto `mp`."""
        idx = self.param_names.index(name)
        mp = self.fp32_params[idx]
        tp_size = self.model.tp_size
        tp_rank = self.model.tp_rank
        tp_group = self.model.tp_group

        if name in self.head_specs:
            # Head-sharded along dim 0: every rank owns whole attention heads -> 0 TP comm!
            head_rows, sub_splits = self.head_specs[name]
            n_heads_loc = update.shape[0] // head_rows
            by_head = update.view(n_heads_loc, head_rows, update.shape[1])
            mp_head = mp.data.view(n_heads_loc, head_rows, mp.shape[1])
            mp.data.mul_(1.0 - lr * self.muon_weight_decay)
            col_off = 0
            for sub_r in sub_splits:
                sub_upd = by_head[:, col_off : col_off + sub_r, :]  # [H_loc, sub_r, in_dim]
                ortho = zeropower_via_newtonschulz5(sub_upd, steps=self.muon_ns_steps)
                adj_lr = adjust_lr_for_muon(
                    lr, (sub_r, update.shape[1]), self.muon_matched_adamw_rms
                )
                mp_head[:, col_off : col_off + sub_r, :].add_(
                    ortho.to(mp.dtype), alpha=-adj_lr
                )
                col_off += sub_r
            return

        # Standard 2-D linear projection: AllGather full matrix if TP-sharded so NS is exact
        shard_axis = self.tp_shard_axes.get(name)
        if tp_size > 1 and shard_axis is not None:
            parts = [torch.empty_like(update) for _ in range(tp_size)]
            dist.all_gather(parts, update.contiguous(), group=tp_group)
            full_upd = torch.cat(parts, dim=shard_axis)
            full_ortho = zeropower_via_newtonschulz5(full_upd, steps=self.muon_ns_steps)
            full_shape = (int(full_upd.shape[0]), int(full_upd.shape[1]))
            local_ortho = full_ortho.chunk(tp_size, dim=shard_axis)[tp_rank]
        else:
            local_ortho = zeropower_via_newtonschulz5(update, steps=self.muon_ns_steps)
            full_shape = (int(update.shape[0]), int(update.shape[1]))

        adj_lr = adjust_lr_for_muon(lr, full_shape, self.muon_matched_adamw_rms)
        mp.data.mul_(1.0 - lr * self.muon_weight_decay)
        mp.data.add_(local_ortho.to(mp.dtype), alpha=-adj_lr)

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        lr = self._apply_scheduled_lr()
        for p, mp in zip(self.model_params, self.fp32_params):
            mp.grad = p.grad.detach().to(torch.float32) if p.grad is not None else None

        grad_norm = self._compute_global_grad_norm()
        if math.isfinite(grad_norm) and grad_norm > 0.0:
            for i in self.muon_indices:
                mp = self.fp32_params[i]
                g = mp.grad
                if g is None:
                    continue
                buf = self.muon_bufs[i]
                buf.mul_(self.muon_momentum).add_(g)
                upd = g.add(buf, alpha=self.muon_momentum) if self.muon_nesterov else buf
                self._orthogonalize_matrix(self.param_names[i], upd, lr)
            if self.adamw is not None:
                self.adamw.step()

        for p, mp in zip(self.model_params, self.fp32_params):
            p.data.copy_(mp.data.to(p.dtype))
            p.grad = None
            mp.grad = None

        self.step_count += 1
        return {"grad_norm": grad_norm, "lr": lr}


# -----------------------------------------------------------------------------
# 5. Exact `AngelSpec` + `pierrelouisdelx` Composite Loss (`T = 0.9` Calibrated)
# -----------------------------------------------------------------------------


def compute_dpace_reach_worth_weights(
    slot_survival: torch.Tensor,  # [..., D] detached survival in [0, 1]
    dpace_alpha: float = 0.5,
) -> torch.Tensor:
    """AngelSpec Eq. 16-18 (`_dpace_position_weights`): `w_{i,k} = sum_{m=k}^{D-1} prod_{r=0}^m s_tilde_{i,r}`."""
    if not 0.0 <= dpace_alpha <= 1.0:
        raise ValueError(f"dpace_alpha must be in [0, 1], got {dpace_alpha}")
    with torch.no_grad():
        smoothed = (1.0 - dpace_alpha) * slot_survival.float().clamp(0.0, 1.0) + dpace_alpha
        prefix_prod = torch.cumprod(smoothed, dim=-1)
        weights = torch.flip(
            torch.cumsum(torch.flip(prefix_prod, dims=[-1]), dim=-1),
            dims=[-1],
        )
        return weights


class DFly21AcceptanceLoss(nn.Module):
    """Serving-aligned DFly2.1 CPT objective (`serving-greedy` Jeffreys Top-K KL + `lk-tv` fallback)."""

    def __init__(
        self,
        *,
        objective: str = "lk-tv",
        temperature: float = 0.9,
        kl_temperature: float = 0.7,
        reverse_kl_weight: float = 0.35,
        topk: int = 10000,
        topk_tail_bucket: bool = True,
        lk_eta: float = 3.0,
        dpace_alpha: float = 0.5,
        e2e_tv_weight: float = 0.5,
        loss_blend: str = "convex",
        e2e_warmup_steps: int = 0,
        conf_loss_weight: float = 0.1,
        vocab_chunk: int = 8192,
        tp_size: int = 1,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        if objective not in ("lk-tv", "serving-greedy"):
            raise ValueError(f"objective must be 'serving-greedy' or 'lk-tv', got {objective!r}")
        if temperature <= 0.0 or kl_temperature <= 0.0:
            raise ValueError(f"temperatures must be > 0, got T={temperature}, T_kl={kl_temperature}")
        if not 0.0 <= reverse_kl_weight <= 1.0:
            raise ValueError(f"reverse_kl_weight must be in [0, 1], got {reverse_kl_weight}")
        if loss_blend not in ("convex", "additive"):
            raise ValueError(f"loss_blend must be 'convex' or 'additive', got {loss_blend!r}")
        self.objective = objective
        self.temperature = float(temperature)
        self.kl_temperature = float(kl_temperature)
        self.reverse_kl_weight = float(reverse_kl_weight)
        self.topk = int(topk)
        self.topk_tail_bucket = bool(topk_tail_bucket)
        self.lk_eta = float(lk_eta)
        self.dpace_alpha = float(dpace_alpha)
        self.e2e_tv_weight = float(e2e_tv_weight)
        self.loss_blend = loss_blend
        self.e2e_warmup_steps = int(e2e_warmup_steps)
        self.conf_loss_weight = float(conf_loss_weight)
        self.vocab_chunk = int(vocab_chunk)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group

    @torch.no_grad()
    def _compute_exact_serving_metrics(
        self,
        student_logits_local: torch.Tensor,  # [B, D, V_loc]
        teacher_logits_local: torch.Tensor,  # [B, D, V_loc]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact live-serving `P_T(argmax z_S)`, Y-Tree `P_T(d1)+P_T(d2)`, `max_v P_T(v)`, and Top-1 match."""
        v_loc = int(student_logits_local.shape[-1])
        inv_t = 1.0 / self.temperature
        t_serve = teacher_logits_local.detach().float() * inv_t
        s_raw = student_logits_local.detach().float()

        if self.tp_size <= 1:
            t_lse = torch.logsumexp(t_serve, dim=-1, keepdim=True)
            k2 = min(2, v_loc)
            s_top = s_raw.topk(k2, dim=-1).indices
            d1 = s_top[..., 0]
            d2 = s_top[..., 1] if k2 > 1 else d1
            t_max = t_serve.max(dim=-1)
            t_d1 = t_max.indices
            oracle_p1 = torch.exp(t_max.values - t_lse.squeeze(-1))
            serve_p1 = torch.exp(t_serve.gather(-1, d1.unsqueeze(-1)).squeeze(-1) - t_lse.squeeze(-1))
            serve_p2 = (
                torch.exp(t_serve.gather(-1, d2.unsqueeze(-1)).squeeze(-1) - t_lse.squeeze(-1))
                if k2 > 1
                else torch.zeros_like(serve_p1)
            )
            return (
                serve_p1.clamp(0.0, 1.0),
                (serve_p1 + serve_p2).clamp(0.0, 1.0),
                oracle_p1.clamp(0.0, 1.0),
                (d1 == t_d1).float(),
            )

        rank = dist.get_rank(self.tp_group)
        v_lo = rank * v_loc
        v_hi = v_lo + v_loc

        loc_lse = torch.logsumexp(t_serve, dim=-1, keepdim=True)
        lse_parts = [torch.empty_like(loc_lse) for _ in range(self.tp_size)]
        dist.all_gather(lse_parts, loc_lse.contiguous(), group=self.tp_group)
        t_lse = torch.logsumexp(torch.cat(lse_parts, dim=-1), dim=-1, keepdim=True)

        k2 = min(2, v_loc)
        s_loc_v, s_loc_i = s_raw.topk(k2, dim=-1)
        s_loc_g = s_loc_i + v_lo
        sv_parts = [torch.empty_like(s_loc_v) for _ in range(self.tp_size)]
        sg_parts = [torch.empty_like(s_loc_g) for _ in range(self.tp_size)]
        dist.all_gather(sv_parts, s_loc_v.contiguous(), group=self.tp_group)
        dist.all_gather(sg_parts, s_loc_g.contiguous(), group=self.tp_group)
        s_all_v = torch.cat(sv_parts, dim=-1)
        s_all_g = torch.cat(sg_parts, dim=-1)
        # Sort descending by value, breaking exact ties by smallest global token ID (matches _pair_row_first_argmax)
        s_order = torch.argsort(s_all_g, dim=-1)
        s_sorted_g = s_all_g.gather(-1, s_order)
        s_sorted_v = s_all_v.gather(-1, s_order)
        s_win_pos = s_sorted_v.topk(2, dim=-1, largest=True, sorted=True).indices
        s_win_g = s_sorted_g.gather(-1, s_win_pos)
        d1 = s_win_g[..., 0]
        d2 = s_win_g[..., 1]

        t_loc_v, t_loc_i = t_serve.max(dim=-1, keepdim=True)
        t_loc_g = t_loc_i + v_lo
        tv_parts = [torch.empty_like(t_loc_v) for _ in range(self.tp_size)]
        tg_parts = [torch.empty_like(t_loc_g) for _ in range(self.tp_size)]
        dist.all_gather(tv_parts, t_loc_v.contiguous(), group=self.tp_group)
        dist.all_gather(tg_parts, t_loc_g.contiguous(), group=self.tp_group)
        t_all_v = torch.cat(tv_parts, dim=-1)
        t_all_g = torch.cat(tg_parts, dim=-1)
        t_best_v, t_best_pos = t_all_v.max(dim=-1, keepdim=True)
        t_d1 = t_all_g.gather(-1, t_best_pos).squeeze(-1)
        oracle_p1 = torch.exp(t_best_v.squeeze(-1) - t_lse.squeeze(-1))

        probs_out: list[torch.Tensor] = []
        for d_tok in (d1, d2):
            in_sh = (d_tok >= v_lo) & (d_tok < v_hi)
            safe_idx = (d_tok - v_lo).clamp(0, v_loc - 1).unsqueeze(-1)
            p_loc = (
                torch.exp(t_serve.gather(-1, safe_idx).squeeze(-1) - t_lse.squeeze(-1))
                * in_sh.float()
            )
            dist.all_reduce(p_loc, op=dist.ReduceOp.SUM, group=self.tp_group)
            probs_out.append(p_loc)

        serve_p1, serve_p2 = probs_out[0], probs_out[1]
        return (
            serve_p1.clamp(0.0, 1.0),
            (serve_p1 + serve_p2).clamp(0.0, 1.0),
            oracle_p1.clamp(0.0, 1.0),
            (d1 == t_d1).float(),
        )

    def _topk_jeffreys_kl_per_slot(
        self,
        s_kl: torch.Tensor,  # [B, D, V_loc] fp32 (grad)
        t_kl: torch.Tensor,  # [B, D, V_loc] fp32 (no grad)
        s_lse: torch.Tensor,  # [B, D, 1] fp32 (grad)
        t_lse: torch.Tensor,  # [B, D, 1] fp32 (no grad)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scale-preserving Top-K + residual-tail Jeffreys KL `(1 - gamma)*KL(p||q) + gamma*KL(q||p)`."""
        v_loc = int(s_kl.shape[-1])
        total_v = v_loc * self.tp_size
        k_eff = min(max(2, self.topk), max(2, total_v - 1)) if self.topk > 0 else max(2, total_v - 1)
        eps = 1e-12
        rev_floor = 1e-6

        if self.tp_size <= 1:
            topk_idx = t_kl.topk(k_eff, dim=-1).indices
            t_sub = t_kl.gather(-1, topk_idx)
            s_sub = s_kl.gather(-1, topk_idx)
            t_logp_k = t_sub - t_lse
            s_logp_k = s_sub - s_lse
            p_k = torch.exp(t_logp_k)
            q_k = torch.exp(s_logp_k)

            p_tail = (1.0 - p_k.sum(dim=-1)).clamp_min(0.0)
            q_tail = (1.0 - q_k.sum(dim=-1)).clamp_min(eps)

            fwd_k = (p_k * (t_logp_k - s_logp_k)).sum(dim=-1)
            fwd_tail = torch.where(
                p_tail > eps,
                p_tail * (p_tail.clamp_min(eps).log() - q_tail.log()),
                torch.zeros_like(fwd_k),
            )
            fwd_kl = fwd_k + fwd_tail

            t_logp_safe = t_logp_k.clamp_min(math.log(rev_floor))
            rev_k = (q_k * (s_logp_k - t_logp_safe)).sum(dim=-1)
            rev_tail = q_tail * (q_tail.log() - p_tail.clamp_min(rev_floor).log())
            rev_kl = rev_k + rev_tail
        else:
            k_loc = min(k_eff, v_loc)
            loc_vals, loc_idx = t_kl.topk(k_loc, dim=-1)
            rank = dist.get_rank(self.tp_group)
            v_lo = rank * v_loc
            v_hi = v_lo + v_loc
            loc_gids = loc_idx + v_lo

            vals_parts = [torch.empty_like(loc_vals) for _ in range(self.tp_size)]
            gids_parts = [torch.empty_like(loc_gids) for _ in range(self.tp_size)]
            dist.all_gather(vals_parts, loc_vals.contiguous(), group=self.tp_group)
            dist.all_gather(gids_parts, loc_gids.contiguous(), group=self.tp_group)
            all_vals = torch.cat(vals_parts, dim=-1)
            all_gids = torch.cat(gids_parts, dim=-1)
            # Sort by global ID first so ties break deterministically identically to TP=1
            order = torch.argsort(all_gids, dim=-1)
            sorted_gids = all_gids.gather(-1, order)
            sorted_vals = all_vals.gather(-1, order)
            win_pos = sorted_vals.topk(k_eff, dim=-1, largest=True, sorted=True).indices
            win_gids = sorted_gids.gather(-1, win_pos)

            in_shard = (win_gids >= v_lo) & (win_gids < v_hi)
            safe_local_idx = (win_gids - v_lo).clamp(0, v_loc - 1)
            m_f = in_shard.float()

            t_sel = t_kl.gather(-1, safe_local_idx)
            s_sel = s_kl.gather(-1, safe_local_idx)

            t_logp_k = (t_sel - t_lse) * m_f
            s_logp_k = (s_sel - s_lse) * m_f
            p_k = torch.exp(t_sel - t_lse) * m_f
            q_k = torch.exp(s_sel - s_lse) * m_f

            p_sum = tp_reduce_from_parallel(p_k.sum(dim=-1), self.tp_group, self.tp_size)
            q_sum = tp_reduce_from_parallel(q_k.sum(dim=-1), self.tp_group, self.tp_size)
            p_tail = (1.0 - p_sum).clamp_min(0.0)
            q_tail = (1.0 - q_sum).clamp_min(eps)

            fwd_k = tp_reduce_from_parallel(
                (p_k * (t_logp_k - s_logp_k)).sum(dim=-1), self.tp_group, self.tp_size
            )
            fwd_tail = torch.where(
                p_tail > eps,
                p_tail * (p_tail.clamp_min(eps).log() - q_tail.log()),
                torch.zeros_like(fwd_k),
            )
            fwd_kl = fwd_k + fwd_tail

            t_logp_safe = (t_sel - t_lse).clamp_min(math.log(rev_floor)) * m_f
            rev_k = tp_reduce_from_parallel(
                (q_k * (s_logp_k - t_logp_safe)).sum(dim=-1), self.tp_group, self.tp_size
            )
            rev_tail = q_tail * (q_tail.log() - p_tail.clamp_min(rev_floor).log())
            rev_kl = rev_k + rev_tail

        gamma = self.reverse_kl_weight
        scale = self.kl_temperature * self.kl_temperature
        blended = scale * ((1.0 - gamma) * fwd_kl + gamma * rev_kl)
        return blended, fwd_kl, rev_kl

    def _effective_e2e_weight(self, step: int) -> float:
        if self.e2e_tv_weight <= 0.0:
            return 0.0
        if self.e2e_warmup_steps <= 0 or step >= self.e2e_warmup_steps:
            return self.e2e_tv_weight
        return self.e2e_tv_weight * (float(step) / float(self.e2e_warmup_steps))

    def _streaming_full_vocab_alpha(
        self,
        s_scaled: torch.Tensor,  # [B, D, V_loc] fp32 (grad)
        t_scaled: torch.Tensor,  # [B, D, V_loc] fp32 (no grad)
        s_lse: torch.Tensor,  # [B, D, 1] fp32 (grad)
        t_lse: torch.Tensor,  # [B, D, 1] fp32 (no grad)
    ) -> torch.Tensor:
        """Exact `alpha_full = sum_{v=1}^V min(P_T(v), Q_T(v))` streamed in chunks & TP-reduced."""
        v_loc = int(s_scaled.shape[-1])
        step = self.vocab_chunk if self.vocab_chunk > 0 else v_loc
        alpha_loc = torch.zeros(s_scaled.shape[:-1], dtype=torch.float32, device=s_scaled.device)
        for start in range(0, v_loc, step):
            end = min(start + step, v_loc)
            p_chunk = torch.exp(t_scaled[..., start:end] - t_lse)
            q_chunk = torch.exp(s_scaled[..., start:end] - s_lse)
            alpha_loc = alpha_loc + torch.minimum(p_chunk, q_chunk).sum(dim=-1)
        return tp_reduce_from_parallel(alpha_loc, self.tp_group, self.tp_size)

    def _topk_lk_hybrid_per_slot(
        self,
        s_scaled: torch.Tensor,  # [B, D, V_loc] fp32 (grad)
        t_scaled: torch.Tensor,  # [B, D, V_loc] fp32 (no grad)
        s_lse: torch.Tensor,  # [B, D, 1] fp32 (grad)
        t_lse: torch.Tensor,  # [B, D, 1] fp32 (no grad)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-slot `lk_hybrid(eta)` + Top-K TV distance with exact tail-mass bucket across TP."""
        bsz, d_slots, v_loc = s_scaled.shape
        total_v = v_loc * self.tp_size
        use_topk = 0 < self.topk < total_v
        eps = 1e-12

        if not use_topk or not self.topk_tail_bucket and self.tp_size > 1 and not use_topk:
            # Exact full-vocab streaming KL + TV across TP shards
            step = self.vocab_chunk if self.vocab_chunk > 0 else v_loc
            kl_loc = torch.zeros((bsz, d_slots), dtype=torch.float32, device=s_scaled.device)
            tv_loc = torch.zeros((bsz, d_slots), dtype=torch.float32, device=s_scaled.device)
            for start in range(0, v_loc, step):
                end = min(start + step, v_loc)
                t_logp = t_scaled[..., start:end] - t_lse
                s_logp = s_scaled[..., start:end] - s_lse
                p = torch.exp(t_logp)
                q = torch.exp(s_logp)
                kl_loc = kl_loc + (p * (t_logp - s_logp)).sum(dim=-1)
                tv_loc = tv_loc + 0.5 * (p - q).abs().sum(dim=-1)
            kl = tp_reduce_from_parallel(kl_loc, self.tp_group, self.tp_size)
            tv = tp_reduce_from_parallel(tv_loc, self.tp_group, self.tp_size)
            alpha = (1.0 - tv).detach().clamp(0.0, 1.0)
            lam = torch.exp(-self.lk_eta * alpha)
            return lam * kl + (1.0 - lam) * tv, tv

        if self.tp_size == 1:
            topk_idx = t_scaled.topk(self.topk, dim=-1).indices  # [B, D, K]
            t_sub = t_scaled.gather(-1, topk_idx)
            s_sub = s_scaled.gather(-1, topk_idx)
            if not self.topk_tail_bucket:
                # AngelSpec Variant-A subspace renormalization
                t_logp = F.log_softmax(t_sub, dim=-1)
                s_logp = F.log_softmax(s_sub, dim=-1)
                p = t_logp.exp()
                q = s_logp.exp()
                tv = 0.5 * (p - q).abs().sum(dim=-1)
                kl = (p * (t_logp - s_logp)).sum(dim=-1)
            else:
                # Exact full-vocab probability on Top-K + (K+1)-th residual tail-mass bucket
                t_logp_k = t_sub - t_lse
                s_logp_k = s_sub - s_lse
                p_k = torch.exp(t_logp_k)
                q_k = torch.exp(s_logp_k)
                p_tail = (1.0 - p_k.sum(dim=-1, keepdim=True)).clamp_min(0.0)
                q_tail = (1.0 - q_k.sum(dim=-1, keepdim=True)).clamp_min(eps)
                tv = 0.5 * ((p_k - q_k).abs().sum(dim=-1) + (p_tail - q_tail).abs().squeeze(-1))
                kl_k = (p_k * (t_logp_k - s_logp_k)).sum(dim=-1)
                kl_tail = torch.where(
                    p_tail.squeeze(-1) > eps,
                    p_tail.squeeze(-1) * (p_tail.clamp_min(eps).log().squeeze(-1) - q_tail.log().squeeze(-1)),
                    torch.zeros_like(kl_k),
                )
                kl = kl_k + kl_tail
            alpha = (1.0 - tv).detach().clamp(0.0, 1.0)
            lam = torch.exp(-self.lk_eta * alpha)
            return lam * kl + (1.0 - lam) * tv, tv

        # TP >= 2 exact global Top-K mask without AllGathering [B, D, V]:
        # Exchange only local Top-min(K, V_loc) teacher values + global IDs to determine exact K winners.
        k_loc = min(self.topk, v_loc)
        loc_vals, loc_idx = t_scaled.topk(k_loc, dim=-1)  # [B, D, k_loc]
        rank = dist.get_rank(self.tp_group)
        loc_gids = loc_idx + rank * v_loc
        vals_parts = [torch.empty_like(loc_vals) for _ in range(self.tp_size)]
        gids_parts = [torch.empty_like(loc_gids) for _ in range(self.tp_size)]
        dist.all_gather(vals_parts, loc_vals.contiguous(), group=self.tp_group)
        dist.all_gather(gids_parts, loc_gids.contiguous(), group=self.tp_group)
        all_vals = torch.cat(vals_parts, dim=-1)
        all_gids = torch.cat(gids_parts, dim=-1)
        win_pos = all_vals.topk(self.topk, dim=-1).indices
        win_gids = all_gids.gather(-1, win_pos)  # [B, D, K] exact global winner token IDs

        v_lo = rank * v_loc
        v_hi = v_lo + v_loc
        in_shard = (win_gids >= v_lo) & (win_gids < v_hi)  # [B, D, K] bool
        safe_local_idx = (win_gids - v_lo).clamp(0, v_loc - 1)
        m_f = in_shard.float()

        t_sel = t_scaled.gather(-1, safe_local_idx)
        s_sel = s_scaled.gather(-1, safe_local_idx)

        if not self.topk_tail_bucket:
            # Subspace renorm across the exact global K winners
            neg = -1.0e30
            lse_t_sub_loc = torch.logsumexp(t_sel.masked_fill(~in_shard, neg), dim=-1, keepdim=True)
            parts_t = [torch.empty_like(lse_t_sub_loc) for _ in range(self.tp_size)]
            dist.all_gather(parts_t, lse_t_sub_loc.contiguous(), group=self.tp_group)
            lse_t_sub = torch.logsumexp(torch.cat(parts_t, dim=-1), dim=-1, keepdim=True)

            # Differentiable subspace logsumexp over the K winners
            s_exp_sum = tp_reduce_from_parallel(
                (torch.exp(s_sel - s_lse) * m_f).sum(dim=-1, keepdim=True),
                self.tp_group,
                self.tp_size,
            ).clamp_min(eps)
            lse_s_sub = tp_copy_to_parallel(
                s_lse + torch.log(s_exp_sum), self.tp_group, self.tp_size
            )

            t_logp_k = (t_sel - lse_t_sub) * m_f
            s_logp_k = (s_sel - lse_s_sub) * m_f
            p_k = torch.exp(t_sel - lse_t_sub) * m_f
            q_k = torch.exp(s_sel - lse_s_sub) * m_f
            tv = tp_reduce_from_parallel(0.5 * (p_k - q_k).abs().sum(dim=-1), self.tp_group, self.tp_size)
            kl = tp_reduce_from_parallel((p_k * (t_logp_k - s_logp_k)).sum(dim=-1), self.tp_group, self.tp_size)
        else:
            t_logp_k = (t_sel - t_lse) * m_f
            s_logp_k = (s_sel - s_lse) * m_f
            p_k = torch.exp(t_sel - t_lse) * m_f
            q_k = torch.exp(s_sel - s_lse) * m_f

            p_sum = tp_reduce_from_parallel(p_k.sum(dim=-1), self.tp_group, self.tp_size)
            q_sum = tp_reduce_from_parallel(q_k.sum(dim=-1), self.tp_group, self.tp_size)
            p_tail = (1.0 - p_sum).clamp_min(0.0)
            q_tail = (1.0 - q_sum).clamp_min(eps)

            tv_k = tp_reduce_from_parallel(0.5 * (p_k - q_k).abs().sum(dim=-1), self.tp_group, self.tp_size)
            tv = tv_k + 0.5 * (p_tail - q_tail).abs()

            kl_k = tp_reduce_from_parallel((p_k * (t_logp_k - s_logp_k)).sum(dim=-1), self.tp_group, self.tp_size)
            kl_tail = torch.where(
                p_tail > eps,
                p_tail * (p_tail.clamp_min(eps).log() - q_tail.log()),
                torch.zeros_like(kl_k),
            )
            kl = kl_k + kl_tail

        alpha = (1.0 - tv).detach().clamp(0.0, 1.0)
        lam = torch.exp(-self.lk_eta * alpha)
        return lam * kl + (1.0 - lam) * tv, tv

    def forward(
        self,
        student_logits_local: torch.Tensor,  # [B, D, V_loc]
        teacher_logits_local: torch.Tensor,  # [B, D, V_loc] (detached)
        conf_logits: torch.Tensor | None = None,  # [B, D]
        valid_mask: torch.Tensor | None = None,  # [B, D] bool/float
        step: int = 0,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        bsz, d_slots, _ = student_logits_local.shape
        if valid_mask is None:
            mask = torch.ones((bsz, d_slots), dtype=torch.float32, device=student_logits_local.device)
        else:
            mask = valid_mask.float()

        serve_p1, serve_p12, oracle_p1, top1_agree = self._compute_exact_serving_metrics(
            student_logits_local, teacher_logits_local
        )

        if self.objective == "serving-greedy":
            inv_tkl = 1.0 / self.kl_temperature
            s_kl = student_logits_local.float() * inv_tkl
            with torch.no_grad():
                t_kl = teacher_logits_local.detach().float() * inv_tkl
                t_kl_lse = tp_vocab_logsumexp(t_kl, self.tp_group, self.tp_size)
            s_kl_lse = tp_vocab_logsumexp(s_kl, self.tp_group, self.tp_size)

            ell_kl, fwd_kl, rev_kl = self._topk_jeffreys_kl_per_slot(
                s_kl, t_kl, s_kl_lse, t_kl_lse
            )
            reach_w = compute_dpace_reach_worth_weights(serve_p1.detach(), self.dpace_alpha) * mask
            distill_loss = (ell_kl * reach_w).sum() / reach_w.sum().clamp_min(1e-6)

            conf_bce = student_logits_local.new_zeros((), dtype=torch.float32)
            conf_mae = 0.0
            if conf_logits is not None and self.conf_loss_weight > 0.0:
                raw_bce = F.binary_cross_entropy_with_logits(
                    conf_logits.float(),
                    serve_p1.detach().clamp(0.0, 1.0),
                    reduction="none",
                )
                conf_bce = (raw_bce * mask).sum() / mask.sum().clamp_min(1.0)
                with torch.no_grad():
                    conf_probs = torch.sigmoid(conf_logits.detach().float())
                    conf_mae = float(
                        ((conf_probs - serve_p1).abs() * mask).sum().div(mask.sum().clamp_min(1.0)).item()
                    )

            total_loss = distill_loss + self.conf_loss_weight * conf_bce

            with torch.no_grad():
                slot_cnt = mask.sum(dim=0).clamp_min(1.0)
                slot_p1 = ((serve_p1 * mask).sum(dim=0) / slot_cnt).tolist()
                slot_p12 = ((serve_p12 * mask).sum(dim=0) / slot_cnt).tolist()
                slot_oracle = ((oracle_p1 * mask).sum(dim=0) / slot_cnt).tolist()
                slot_agree = ((top1_agree * mask).sum(dim=0) / slot_cnt).tolist()

                p1_eff = serve_p1 * mask + (1.0 - mask)
                surv = torch.cumprod(p1_eff, dim=-1)
                blk_valid = (mask.sum(dim=-1) > 0).float()
                draft_acc = (
                    ((surv * mask).sum(dim=-1) * blk_valid).sum() / blk_valid.sum().clamp_min(1.0)
                ).item()
                denom_m = mask.sum().clamp_min(1.0)
                metrics: dict[str, Any] = {
                    "loss": float(total_loss.detach().item()),
                    "distill_loss": float(distill_loss.detach().item()),
                    "lk_dpace_loss": float(distill_loss.detach().item()),
                    "e2e_tv_loss": 0.0,
                    "fwd_kl": float((fwd_kl.detach() * mask).sum().div(denom_m).item()),
                    "rev_kl": float((rev_kl.detach() * mask).sum().div(denom_m).item()),
                    "conf_bce": float(conf_bce.detach().item()),
                    "conf_mae": conf_mae,
                    "expected_draft_accept": float(draft_acc),
                    "expected_tok_per_step": float(1.0 + draft_acc),
                    "serve_tok_per_step": float(1.0 + draft_acc),
                    "slot0_alpha": float(slot_p1[0]) if slot_p1 else 0.0,
                    "serve_slot0_p1": float(slot_p1[0]) if slot_p1 else 0.0,
                    "serve_slot0_ytree": float(slot_p12[0]) if slot_p12 else 0.0,
                    "oracle_slot0_p1": float(slot_oracle[0]) if slot_oracle else 0.0,
                    "slot0_top1_agree": float(slot_agree[0]) if slot_agree else 0.0,
                    "slot_alphas": [round(float(x), 4) for x in slot_p1],
                    "serve_slot_p1s": [round(float(x), 4) for x in slot_p1],
                }
            return total_loss, metrics

        inv_t = 1.0 / self.temperature
        s_scaled = student_logits_local.float() * inv_t
        with torch.no_grad():
            t_scaled = teacher_logits_local.detach().float() * inv_t
            t_lse = tp_vocab_logsumexp(t_scaled, self.tp_group, self.tp_size)

        s_lse = tp_vocab_logsumexp(s_scaled, self.tp_group, self.tp_size)

        # 1. Exact full-vocab overlap alpha_full = sum_v min(P_T(v), Q_T(v)) for e2e_tv & L_conf
        alpha_full = self._streaming_full_vocab_alpha(s_scaled, t_scaled, s_lse, t_lse)  # [B, D]

        # 2. Top-K lk_hybrid(eta=3.0) + D-PACE reach_worth weighting
        ell_lk, tv_topk = self._topk_lk_hybrid_per_slot(s_scaled, t_scaled, s_lse, t_lse)
        reach_w = compute_dpace_reach_worth_weights(alpha_full.detach(), self.dpace_alpha) * mask
        lk_dpace_loss = (ell_lk * reach_w).sum() / reach_w.sum().clamp_min(1e-6)

        # 3. End-to-end multi-step TV acceptance-length loss (AngelSpec Eq. 9)
        alpha_eff = alpha_full * mask + (1.0 - mask)
        prefix_surv = torch.cumprod(alpha_eff, dim=-1)  # [B, D]
        valid_per_blk = mask.sum(dim=-1).clamp_min(1.0)
        accept_len_per_blk = (prefix_surv * mask).sum(dim=-1)  # expected draft accepted tokens in [0, D]
        e2e_per_blk = 1.0 - accept_len_per_blk / valid_per_blk
        blk_valid = (mask.sum(dim=-1) > 0).float()
        e2e_tv_loss = (e2e_per_blk * blk_valid).sum() / blk_valid.sum().clamp_min(1.0)

        beta_e2e = self._effective_e2e_weight(step)
        if self.loss_blend == "convex":
            distill_loss = (1.0 - beta_e2e) * lk_dpace_loss + beta_e2e * e2e_tv_loss
        else:
            distill_loss = lk_dpace_loss + beta_e2e * e2e_tv_loss

        # 4. Confidence head BCE calibration against detached true T=0.9 overlap acceptance alpha_full
        conf_bce = student_logits_local.new_zeros((), dtype=torch.float32)
        if conf_logits is not None and self.conf_loss_weight > 0.0:
            raw_bce = F.binary_cross_entropy_with_logits(
                conf_logits.float(),
                alpha_full.detach().clamp(0.0, 1.0),
                reduction="none",
            )
            conf_bce = (raw_bce * mask).sum() / mask.sum().clamp_min(1.0)

        total_loss = distill_loss + self.conf_loss_weight * conf_bce

        with torch.no_grad():
            slot_cnt = mask.sum(dim=0).clamp_min(1.0)
            slot_alpha = ((alpha_full.detach() * mask).sum(dim=0) / slot_cnt).tolist()
            slot_p1 = ((serve_p1 * mask).sum(dim=0) / slot_cnt).tolist()
            p1_eff = serve_p1 * mask + (1.0 - mask)
            blk_valid_s = (mask.sum(dim=-1) > 0).float()
            serve_draft_acc = (
                ((torch.cumprod(p1_eff, dim=-1) * mask).sum(dim=-1) * blk_valid_s).sum()
                / blk_valid_s.sum().clamp_min(1.0)
            ).item()
            expected_draft_accept = (
                (accept_len_per_blk.detach() * blk_valid).sum() / blk_valid.sum().clamp_min(1.0)
            ).item()
            metrics = {
                "loss": float(total_loss.detach().item()),
                "distill_loss": float(distill_loss.detach().item()),
                "lk_dpace_loss": float(lk_dpace_loss.detach().item()),
                "e2e_tv_loss": float(e2e_tv_loss.detach().item()),
                "conf_bce": float(conf_bce.detach().item()),
                "mean_tv_full": float((1.0 - alpha_full.detach()).mul(mask).sum().div(mask.sum().clamp_min(1.0)).item()),
                "mean_tv_topk": float((tv_topk.detach() * mask).sum().div(mask.sum().clamp_min(1.0)).item()),
                "expected_draft_accept": float(expected_draft_accept),
                "expected_tok_per_step": float(1.0 + expected_draft_accept),
                "serve_tok_per_step": float(1.0 + serve_draft_acc),
                "serve_slot0_p1": float(slot_p1[0]) if slot_p1 else 0.0,
                "slot0_alpha": float(slot_alpha[0]) if slot_alpha else 0.0,
                "slot_alphas": [round(float(x), 4) for x in slot_alpha],
                "serve_slot_p1s": [round(float(x), 4) for x in slot_p1],
            }
        return total_loss, metrics


# -----------------------------------------------------------------------------
# 6. Selective Checkpoint Loader & Consolidated `dfly21_override.safetensors` Exporter
# -----------------------------------------------------------------------------


def _internal_to_serving_key(internal_name: str) -> str:
    if internal_name.startswith("layers.") and ".adj_inject." in internal_name:
        return "model.dfly_layers." + internal_name
    if internal_name.startswith("layers."):
        return "model.dfly_layers." + internal_name[len("layers.") :]
    return "model.dfly_layers." + internal_name


def load_dfly21_from_checkpoint(
    model: TrainableDFly21Model,
    checkpoint_dir: Path,
    *,
    load_frozen_heads: bool = True,
    resume_override: Path | None = None,
) -> int:
    """Load ONLY the 91 `model.dfly_layers.*` tensors (+ optional embed/lm_head) from a checkpoint."""
    from safetensors import safe_open

    index_path = checkpoint_dir / "model.safetensors.index.json"
    single_file = checkpoint_dir / "model.safetensors"
    shard_to_keys: dict[Path, list[tuple[str, str]]] = defaultdict(list)

    expected = model.config.expected_serving_shapes()
    if index_path.is_file():
        wm: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        for skey in expected:
            for candidate in (skey, "language_model." + skey):
                if candidate in wm:
                    shard_to_keys[checkpoint_dir / wm[candidate]].append((skey, candidate))
                    break
        if load_frozen_heads:
            for logical, cands in (
                ("__embed__", ("model.embed_tokens.weight", "language_model.model.embed_tokens.weight")),
                ("__lm_head__", ("lm_head.weight", "language_model.lm_head.weight", "model.embed_tokens.weight")),
            ):
                for c in cands:
                    if c in wm:
                        shard_to_keys[checkpoint_dir / wm[c]].append((logical, c))
                        break
    elif single_file.is_file():
        with safe_open(str(single_file), framework="pt", device="cpu") as f:
            present = set(f.keys())
        for skey in expected:
            for candidate in (skey, "language_model." + skey):
                if candidate in present:
                    shard_to_keys[single_file].append((skey, candidate))
                    break
        if load_frozen_heads:
            for logical, cands in (
                ("__embed__", ("model.embed_tokens.weight", "language_model.model.embed_tokens.weight")),
                ("__lm_head__", ("lm_head.weight", "language_model.lm_head.weight", "model.embed_tokens.weight")),
            ):
                for c in cands:
                    if c in present:
                        shard_to_keys[single_file].append((logical, c))
                        break
    else:
        raise FileNotFoundError(f"No safetensors index or model.safetensors in {checkpoint_dir}")

    raw_tensors: dict[str, torch.Tensor] = {}
    for sh_path, pairs in sorted(shard_to_keys.items()):
        with safe_open(str(sh_path), framework="pt", device="cpu") as f:
            for logical_key, file_key in pairs:
                raw_tensors[logical_key] = f.get_tensor(file_key)

    if resume_override is not None and resume_override.is_file():
        with safe_open(str(resume_override), framework="pt", device="cpu") as f:
            for rk in f.keys():
                norm_k = rk
                if norm_k.startswith("language_model."):
                    norm_k = norm_k[len("language_model.") :]
                if not norm_k.startswith("model.dfly_layers."):
                    if norm_k.startswith("dfly_layers."):
                        norm_k = "model." + norm_k
                    elif norm_k.startswith("layers."):
                        norm_k = "model.dfly_layers." + norm_k[len("layers.") :]
                    else:
                        norm_k = "model.dfly_layers." + norm_k
                raw_tensors[norm_k] = f.get_tensor(rk)

    loaded_cnt = apply_consolidated_dict_to_trainable_dfly(model, raw_tensors)

    if load_frozen_heads and "__embed__" in raw_tensors and "__lm_head__" in raw_tensors:
        emb = raw_tensors["__embed__"].to(dtype=torch.bfloat16)
        lm_full = raw_tensors["__lm_head__"].to(dtype=torch.bfloat16)
        lm_loc = lm_full[model.vocab_start : model.vocab_end].contiguous()
        dev = next(model.parameters()).device
        model.bind_frozen_target_heads(
            embed_weight=emb.to(dev),
            lm_head_local_weight=lm_loc.to(dev),
        )
    return loaded_cnt


@torch.no_grad()
def apply_consolidated_dict_to_trainable_dfly(
    model: TrainableDFly21Model,
    consolidated: dict[str, torch.Tensor],
) -> int:
    """Shard and copy consolidated `model.dfly_layers.*` tensors into `TrainableDFly21Model`."""
    axes = model.tp_shard_axis_map()
    tp_size = model.tp_size
    tp_rank = model.tp_rank
    cnt = 0
    for iname, param in model.named_parameters():
        skey = _internal_to_serving_key(iname)
        if skey not in consolidated:
            continue
        full_t = consolidated[skey]
        if iname in axes and tp_size > 1:
            ax = axes[iname]
            shard_t = full_t.chunk(tp_size, dim=ax)[tp_rank].contiguous()
        else:
            shard_t = full_t
        if tuple(shard_t.shape) != tuple(param.shape):
            raise ValueError(
                f"Shape mismatch for {skey} ({iname}): checkpoint shard {tuple(shard_t.shape)} vs model {tuple(param.shape)}"
            )
        param.data.copy_(shard_t.to(device=param.device, dtype=param.dtype))
        cnt += 1
    return cnt


@torch.no_grad()
def gather_consolidated_dfly21_state_dict(
    model: TrainableDFly21Model,
    *,
    only_trainable: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Gather TP-sharded parameters across `tp_group` into canonical `model.dfly_layers.*` BF16 tensors."""
    axes = model.tp_shard_axis_map()
    expected = model.config.expected_serving_shapes()
    tp_size = model.tp_size
    tp_group = model.tp_group
    consolidated: dict[str, torch.Tensor] = {}

    for iname, param in model.named_parameters():
        if only_trainable and not param.requires_grad:
            continue
        skey = _internal_to_serving_key(iname)
        if skey not in expected:
            continue
        local_t = param.detach().to(dtype=out_dtype).contiguous()
        if tp_size > 1 and iname in axes:
            ax = axes[iname]
            parts = [torch.empty_like(local_t) for _ in range(tp_size)]
            dist.all_gather(parts, local_t, group=tp_group)
            full_t = torch.cat(parts, dim=ax).cpu().contiguous()
        else:
            full_t = local_t.cpu().clone().contiguous()
        if tuple(full_t.shape) != expected[skey]:
            raise ValueError(
                f"Export shape mismatch for {skey}: got {tuple(full_t.shape)}, expected {expected[skey]}"
            )
        consolidated[skey] = full_t
    if not only_trainable and len(consolidated) != len(expected):
        missing = sorted(set(expected) - set(consolidated))
        raise RuntimeError(f"Sidecar export missing {len(missing)} canonical DFly2.1 tensors: {missing[:8]}")
    return consolidated


@torch.no_grad()
def gather_consolidated_aci_state_dict(
    model: TrainableDFly21Model,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Gather inference-only Wave 20 ACI tensors (`12` keys for 5L DFly2.1; strips `layers.{L-1}.R_proj`)."""
    if not model.aci_enabled:
        return {}
    expected_aci = model.config.expected_aci_serving_shapes(model.aci_r, model.aci_a)
    aci_state: dict[str, torch.Tensor] = {}
    for iname, param in model.named_parameters():
        skey = _internal_to_serving_key(iname)
        if skey not in expected_aci:
            continue
        full_t = param.detach().to(dtype=out_dtype).cpu().clone().contiguous()
        if tuple(full_t.shape) != expected_aci[skey]:
            raise ValueError(
                f"ACI export shape mismatch for {skey}: got {tuple(full_t.shape)}, expected {expected_aci[skey]}"
            )
        aci_state[skey] = full_t
    if len(aci_state) != len(expected_aci):
        missing = sorted(set(expected_aci) - set(aci_state))
        raise RuntimeError(f"ACI sidecar export missing {len(missing)} keys: {missing}")
    return aci_state


def export_dfly21_sidecar_safetensors(
    model: TrainableDFly21Model,
    output_path: Path,
    *,
    only_trainable: bool = False,
    include_aci: bool = True,
    aci_sidecar_out: Path | None = None,
    metadata: dict[str, str] | None = None,
) -> dict[str, torch.Tensor]:
    """All ranks participate in TP gather; Rank 0 writes atomic `dfly21_override.safetensors` (+ optional ACI sidecar)."""
    from safetensors.torch import save_file

    state = gather_consolidated_dfly21_state_dict(model, only_trainable=only_trainable)
    aci_state = gather_consolidated_aci_state_dict(model) if model.aci_enabled else {}
    if aci_state and include_aci:
        state.update(aci_state)
    is_rank0 = (not dist.is_initialized()) or dist.get_rank() == 0
    if is_rank0:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        schema_name = (
            "hy41_dfly21_aci_unified_v2" if (aci_state and include_aci) else "hy41_dfly21_sidecar_v1"
        )
        meta = {"format": "pt", "schema": schema_name}
        if metadata:
            meta.update({str(k): str(v) for k, v in metadata.items()})
        save_file(state, str(tmp_path), metadata=meta)
        tmp_path.replace(output_path)
        if aci_sidecar_out is not None and aci_state:
            aci_sidecar_out.parent.mkdir(parents=True, exist_ok=True)
            aci_tmp = aci_sidecar_out.with_suffix(aci_sidecar_out.suffix + ".tmp")
            aci_meta = {"format": "pt", "schema": "hy41_dfly21_aci_sidecar_v2"}
            if metadata:
                aci_meta.update({str(k): str(v) for k, v in metadata.items()})
            save_file(aci_state, str(aci_tmp), metadata=aci_meta)
            aci_tmp.replace(aci_sidecar_out)
    if dist.is_initialized():
        dist.barrier()
    return state


# -----------------------------------------------------------------------------
# 7. Anchor Sampling & Online `TP=2` vLLM / Offline-Cache Training Loops
# -----------------------------------------------------------------------------


HY41_THINK_END_TOKEN_ID = 120030


def compute_effective_num_anchors(
    prompt_len: int,
    total_len: int,
    block_size: int,
    max_anchors: int,
    *,
    scale_by_len: bool = True,
    min_anchors: int = 16,
    ref_response_tokens: int = 3584,
) -> int:
    """Scale anchor count proportionally to response length so long CoT trajectories
    receive full `max_anchors` (`64`) while short `no_think` responses avoid oversampling."""
    lo = max(1, int(prompt_len) - 1)
    hi = int(total_len) - int(block_size)
    avail = max(0, hi - lo + 1)
    if avail <= 0 or max_anchors <= 0:
        return 0
    if not scale_by_len:
        return min(avail, int(max_anchors))
    resp_span = max(1, int(total_len) - int(prompt_len))
    scaled = int(
        round(float(max_anchors) * min(1.0, float(resp_span) / float(max(1, ref_response_tokens))))
    )
    floor_a = min(int(max_anchors), max(1, int(min_anchors)))
    target_a = max(floor_a, min(int(max_anchors), scaled))
    return min(avail, target_a)


def sample_response_anchors(
    prompt_len: int,
    total_len: int,
    block_size: int,
    num_anchors: int,
    rng: random.Random,
    *,
    think_end_pos: int = -1,
    stratify_think_answer: bool = False,
) -> list[int]:
    """Sample valid response anchor positions `a in [max(1, prompt_len - 1), total_len - block_size]`."""
    lo = max(1, int(prompt_len) - 1)
    hi = int(total_len) - int(block_size)
    if hi < lo:
        return []
    candidates = list(range(lo, hi + 1))
    if len(candidates) <= num_anchors:
        return candidates
    if stratify_think_answer and lo < think_end_pos < hi:
        think_cands = [a for a in candidates if a <= think_end_pos]
        ans_cands = [a for a in candidates if a > think_end_pos]
        if think_cands and ans_cands:
            n_ans = min(len(ans_cands), num_anchors // 2)
            n_thk = min(len(think_cands), num_anchors - n_ans)
            rem = num_anchors - (n_ans + n_thk)
            if rem > 0 and len(ans_cands) > n_ans:
                n_ans = min(len(ans_cands), n_ans + rem)
                rem = num_anchors - (n_ans + n_thk)
            if rem > 0 and len(think_cands) > n_thk:
                n_thk = min(len(think_cands), n_thk + rem)
            chosen = rng.sample(think_cands, n_thk) + rng.sample(ans_cands, n_ans)
            return sorted(chosen)
    chosen = sorted(rng.sample(candidates, num_anchors))
    return chosen


def build_anchor_batch_tensors(
    *,
    token_ids: torch.Tensor,  # [L] int64 on device
    anchors: list[int],
    target_prenorm: torch.Tensor,  # [L, H] bf16
    target_postnorm: torch.Tensor,  # [L, H] bf16
    paired_ckv_kpe: list[torch.Tensor],  # 5 x [L, 576] bf16
    paired_topk_idx: list[torch.Tensor],  # 5 x [L, K_ctx] int32 (-1 padded)
    num_slots: int,
) -> dict[str, Any]:
    dev = token_ids.device
    a_t = torch.tensor(anchors, dtype=torch.long, device=dev)  # [Nb]
    nb = int(a_t.numel())
    slot_offs = torch.arange(num_slots, dtype=torch.long, device=dev).unsqueeze(0)  # [1, 7]
    pos_grid = a_t.unsqueeze(1) + slot_offs  # [Nb, 7]

    anchor_tokens = token_ids[a_t]  # [Nb]
    # Live Hy4.1-flash serving (`HYV4FlashModel.forward` -> `get_drafter_hidden_states`) feeds
    # post-`self.norm` hidden states into `mtp_fusion`, NOT pre-norm.
    prev_target_hidden = target_postnorm[a_t - 1]  # [Nb, H]
    teacher_prev_ids = token_ids[pos_grid]  # [Nb, 7] ([x_a, ..., x_{a+6}])
    target_token_ids = token_ids[pos_grid + 1]  # [Nb, 7] ([x_{a+1}, ..., x_{a+7}])
    teacher_post_h = target_postnorm[pos_grid]  # [Nb, 7, H]

    layer_ctx_kv: list[torch.Tensor] = []
    layer_ctx_valid: list[torch.Tensor] = []
    max_pos = (a_t - 1).unsqueeze(1)  # [Nb, 1]
    for l_kv, l_idx in zip(paired_ckv_kpe, paired_topk_idx):
        raw_idx = l_idx[a_t - 1]  # [Nb, K_ctx]
        valid = (raw_idx >= 0) & (raw_idx <= max_pos) & (raw_idx < l_kv.shape[0])
        safe_idx = raw_idx.clamp(0, max(0, l_kv.shape[0] - 1)).long()
        gathered_kv = l_kv[safe_idx]  # [Nb, K_ctx, 576]
        layer_ctx_kv.append(gathered_kv)
        layer_ctx_valid.append(valid)

    return {
        "num_blocks": nb,
        "anchor_tokens": anchor_tokens,
        "anchor_positions": a_t,
        "prev_target_hidden": prev_target_hidden,
        "teacher_prev_ids": teacher_prev_ids,
        "target_token_ids": target_token_ids,
        "teacher_post_h": teacher_post_h,
        "layer_ctx_kv": layer_ctx_kv,
        "layer_ctx_valid": layer_ctx_valid,
    }


class VllmTP2TargetFeatureExtractor:
    """In-memory frozen `Hy4.1-flash-NVFP4` TP=2 target feature extractor on 2x DGX Spark."""

    def __init__(
        self,
        model_path: str,
        dfly_cfg: DFly21Config,
        *,
        max_seq_len: int = 4096,
        kv_cache_memory_bytes: int = 4 * (1024 ** 3),
        device: torch.device,
    ) -> None:
        from vllm.engine.arg_utils import EngineArgs
        from vllm.v1.worker.gpu_worker import Worker

        self.dfly_cfg = dfly_cfg
        self.device = device
        self.rotary = Hy41MRotaryEmbedding(
            dfly_cfg.qk_rope_head_dim,
            rope_theta=dfly_cfg.rope_theta,
            mrope_section=dfly_cfg.mrope_section,
            interleaved=dfly_cfg.mrope_interleaved,
        )

        tp_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

        extra_engine_kwargs: dict[str, Any] = {}
        if os.environ.get("SPARK_HY41_CPT_TARGET_FP8", "1").strip() not in ("0", "false", "False"):
            import inspect

            sig_params = inspect.signature(EngineArgs).parameters
            has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            )
            if (
                has_varkw
                or "quantization_config" in sig_params
                or hasattr(EngineArgs, "quantization_config")
            ):
                extra_engine_kwargs["quantization_config"] = {
                    "targets": {
                        "language_model.model.layers.*.self_attn.fused_qkv_a_proj": "fp8_per_channel",
                        "language_model.model.layers.*.self_attn.q_b_proj": "fp8_per_channel",
                        "language_model.model.layers.*.self_attn.linear_gate": "fp8_per_channel",
                        "language_model.model.layers.*.self_attn.o_proj": "fp8_per_channel",
                        "language_model.model.layers.0.mlp.gate_up_proj": "fp8_per_channel",
                        "language_model.model.layers.0.mlp.down_proj": "fp8_per_channel",
                        "language_model.model.layers.*.mlp.routed_expert_down_proj": "fp8_per_channel",
                        "language_model.model.layers.*.mlp.routed_expert_up_proj": "fp8_per_channel",
                        "language_model.model.layers.*.mlp.shared_experts.gate_up_proj": "fp8_per_channel",
                        "language_model.model.layers.*.mlp.shared_experts.down_proj": "fp8_per_channel",
                    }
                }
            elif rank == 0:
                print(
                    "[WARN] SPARK_HY41_CPT_TARGET_FP8=1 requested, but EngineArgs does not "
                    "accept quantization_config; falling back to checkpoint default dtype.",
                    flush=True,
                )
            if (
                has_varkw
                or "kernel_config" in sig_params
                or hasattr(EngineArgs, "kernel_config")
            ):
                extra_engine_kwargs["kernel_config"] = {
                    "linear_backend_per_quant": {"fp8_w8a8": "humming"}
                }

        engine_args = EngineArgs(
            model=model_path,
            tensor_parallel_size=tp_size,
            nnodes=tp_size,
            distributed_executor_backend="external_launcher",
            gpu_memory_utilization=0.75,
            kv_cache_dtype="fp8_ds_mla",
            max_model_len=max_seq_len + 128,
            max_num_seqs=1,
            max_num_batched_tokens=max_seq_len + 128,
            enforce_eager=True,
            trust_remote_code=True,
            kv_cache_memory_bytes=kv_cache_memory_bytes,
            **extra_engine_kwargs,
        )
        from vllm.config import set_current_vllm_config

        vllm_config = engine_args.create_engine_config()
        self._vllm_config = vllm_config
        self.worker = Worker(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method="env://",
            is_driver_worker=(rank == 0),
        )
        with set_current_vllm_config(vllm_config):
            # Work around vLLM parallel_state.py:2119 UnboundLocalError (`parallel_config`) when
            # torch.distributed is already initialized by torchrun and nnodes_within_dp > 1.
            _saved_nnodes = vllm_config.parallel_config.nnodes
            vllm_config.parallel_config.nnodes = 1
            self.worker.init_device()
            vllm_config.parallel_config.nnodes = _saved_nnodes
            self.worker.load_model()
            from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
            from vllm.v1.core.kv_cache_planning import (
                get_global_kv_cache_groups,
                plan_kv_cache,
            )

            kv_cache_spec = self.worker.get_kv_cache_layer_configs()
            layout = resolve_kv_cache_layout(
                vllm_config,
                [self.worker.get_supported_kv_cache_layouts()],
                list(kv_cache_spec.values()),
            )
            global_groups = get_global_kv_cache_groups(vllm_config, [kv_cache_spec])
            vllm_config.adjust_dcp_kv_cache_interleave_size(global_groups)
            self.worker.set_kv_cache_layout(
                layout.name, vllm_config.parallel_config.cp_kv_cache_interleave_size
            )
            avail_mem = self.worker.determine_available_memory()
            _, worker_configs = plan_kv_cache(
                vllm_config, [kv_cache_spec], [avail_mem], global_groups
            )
            self.worker.initialize_from_config(worker_configs[0])

        runner = self.worker.model_runner
        root_model = runner.model
        self.lang_model = getattr(root_model, "language_model", root_model)
        self.inner_model = getattr(self.lang_model, "model", self.lang_model)

        self._captured_prenorm: torch.Tensor | None = None
        self._captured_postnorm: torch.Tensor | None = None
        self._captured_attn_in: dict[int, torch.Tensor] = {}
        self._captured_phys_topk: dict[int, torch.Tensor] = {}
        self._hooks: list[Any] = []
        self._step_counter: int = 0
        self._install_hooks()

    def _install_hooks(self) -> None:
        norm_mod = self.inner_model.norm

        def _norm_hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> None:
            x0 = inputs[0]
            if len(inputs) > 1 and isinstance(inputs[1], torch.Tensor):
                self._captured_prenorm = (x0 + inputs[1]).detach()
            else:
                self._captured_prenorm = x0.detach()
            post = output[0] if isinstance(output, tuple) else output
            self._captured_postnorm = post.detach()

        self._hooks.append(norm_mod.register_forward_hook(_norm_hook))

        # On NVIDIA SM121, `HYV4FlashModel.forward` calls `self.hc_head.fused_post(*carry, self.norm)`
        # which bypasses `self.norm.__call__`. Wrap `fused_post` to capture exact pre-norm & post-norm.
        hc_head = getattr(self.inner_model, "hc_head", None)
        if hc_head is not None and hasattr(hc_head, "fused_post"):
            last_mlp_hc = self.inner_model.layers[-1].hc_mlp_layer

            def _wrapped_fused_post(*fp_args: Any) -> Any:
                carry_args, norm_m = fp_args[:-1], fp_args[-1]
                h_post = last_mlp_hc.post(*carry_args)
                prenorm = hc_head(h_post)
                self._captured_prenorm = prenorm.detach()
                postnorm = norm_m(prenorm)
                post_t = postnorm[0] if isinstance(postnorm, tuple) else postnorm
                self._captured_postnorm = post_t.detach()
                return postnorm

            hc_head.fused_post = _wrapped_fused_post

        for t_layer_id in self.dfly_cfg.target_kv_layers:
            attn_mod = self.inner_model.layers[t_layer_id].self_attn

            def _make_pre(lid: int):
                def _pre(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    hs = kwargs.get("hidden_states")
                    if hs is None and len(args) >= 2:
                        hs = args[1]
                    elif hs is None and len(args) == 1:
                        hs = args[0]
                    if isinstance(hs, torch.Tensor):
                        self._captured_attn_in[lid] = hs.detach().clone()

                return _pre

            def _make_post(lid: int):
                def _post(m: Any, _args: tuple[Any, ...], _out: Any) -> None:
                    buf = getattr(m, "topk_indices_buffer", None)
                    if isinstance(buf, torch.Tensor):
                        # Clone immediately: all 42 layers share one `topk_indices_buffer`.
                        self._captured_phys_topk[lid] = buf.detach().clone()

                return _post

            self._hooks.append(attn_mod.register_forward_pre_hook(_make_pre(t_layer_id), with_kwargs=True))
            self._hooks.append(attn_mod.register_forward_hook(_make_post(t_layer_id)))

    def get_frozen_target_heads(self) -> tuple[Any, torch.Tensor]:
        emb_mod = self.inner_model.embed_tokens
        lm_head = self.lang_model.lm_head
        lm_w = lm_head.weight.detach()
        return emb_mod, lm_w

    @torch.no_grad()
    def extract_sequence_features(self, token_ids_1d: torch.Tensor) -> dict[str, Any]:
        """Run one frozen target prefill and return BF16 paired KV latents + top-2048 indices."""
        seq_len = int(token_ids_1d.numel())
        positions = torch.arange(seq_len, dtype=torch.long, device=self.device)
        self._captured_prenorm = None
        self._captured_postnorm = None
        self._captured_attn_in.clear()
        self._captured_phys_topk.clear()

        # Run a REAL single-request prefill via vLLM V1 `worker.execute_model` so all 42 layers
        # build real attention metadata (SWA + Sparse MLA + Indexer) instead of dummy profile mode.
        from vllm.config import set_current_vllm_config
        from vllm.sampling_params import SamplingParams
        from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
        from vllm.v1.worker.gpu.warmup import (
            _WarmupBlockIds,
            _run_step,
            _warmup_block_counter,
        )

        runner = self.worker.model_runner
        kv_groups = runner.kv_cache_config.kv_cache_groups
        block_counter = _warmup_block_counter(runner)
        block_counts = [block_counter(seq_len, g) for g in kv_groups]
        blocks = _WarmupBlockIds(runner)
        blocks.ensure(1, block_counts)
        tok_list = [int(x) for x in token_ids_1d.tolist()]
        req_id = f"cpt_{self._step_counter}"
        self._step_counter += 1
        packed_blocks = blocks.alloc(block_counts)
        sp = SamplingParams(max_tokens=1, temperature=0.0)
        sched_out = SchedulerOutput.make_empty()
        sched_out.scheduled_new_reqs = [
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=tok_list,
                mm_features=[],
                sampling_params=sp,
                pooling_params=None,
                packed_block_ids=packed_blocks,
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=tok_list,
            )
        ]
        sched_out.num_scheduled_tokens = {req_id: seq_len}
        sched_out.total_num_scheduled_tokens = seq_len

        cleanup_out = SchedulerOutput.make_empty()
        cleanup_out.finished_req_ids = {req_id}

        with set_current_vllm_config(self._vllm_config):
            _run_step(self.worker.execute_model, self.worker.sample_tokens, sched_out)

        cap_prenorm = self._captured_prenorm
        cap_postnorm = self._captured_postnorm
        cap_attn_in = dict(self._captured_attn_in)
        cap_phys_topk = dict(self._captured_phys_topk)

        with set_current_vllm_config(self._vllm_config):
            _run_step(self.worker.execute_model, None, cleanup_out)

        assert cap_prenorm is not None and cap_postnorm is not None
        self._captured_prenorm = cap_prenorm
        self._captured_postnorm = cap_postnorm
        self._captured_attn_in = cap_attn_in
        self._captured_phys_topk = cap_phys_topk
        cos_seq, sin_seq = self.rotary(positions.unsqueeze(0), self.device)  # [1, L, 64]

        paired_ckv_kpe: list[torch.Tensor] = []
        paired_topk_idx: list[torch.Tensor] = []
        k_top = self.dfly_cfg.target_index_topk
        kv_r = self.dfly_cfg.kv_lora_rank
        rope_d = self.dfly_cfg.qk_rope_head_dim

        # Precompute dense causal fallback for positions < k_top
        dense_idx = torch.full((seq_len, k_top), -1, dtype=torch.int32, device=self.device)
        for pos_i in range(seq_len):
            cnt = min(pos_i + 1, k_top)
            start_p = pos_i + 1 - cnt
            dense_idx[pos_i, :cnt] = torch.arange(start_p, pos_i + 1, dtype=torch.int32, device=self.device)

        # Map physical KV slot -> logical token position for contiguous blocks [b0, b0+1, ...]
        sparse_slot_base = 0
        for g_idx, grp in enumerate(kv_groups):
            if g_idx < len(packed_blocks) and len(packed_blocks[g_idx]) > 0:
                specs = getattr(grp, "kv_cache_specs", None)
                first_spec = (
                    next(iter(specs.values()), None)
                    if isinstance(specs, dict)
                    else (specs[0] if specs else None)
                )
                if grp.block_size >= 64 and getattr(first_spec, "sliding_window", None) is None:
                    sparse_slot_base = int(packed_blocks[g_idx][0]) * int(grp.block_size)
                    break

        for lid in self.dfly_cfg.target_kv_layers:
            attn_mod = self.inner_model.layers[lid].self_attn
            x_in = self._captured_attn_in[lid][:seq_len]
            if hasattr(attn_mod, "fused_qkv_a_proj"):
                qkv_out, _ = attn_mod.fused_qkv_a_proj(x_in)
                kv_raw = qkv_out[:, -kv_r - rope_d :]
            else:
                kv_raw, _ = attn_mod.kv_a_proj_with_mqa(x_in)
            ckv = attn_mod.kv_a_layernorm(kv_raw[:, :kv_r].contiguous())
            kpe = apply_hy41_interleaved_rope(
                kv_raw[:, kv_r:].unsqueeze(0), cos_seq, sin_seq
            ).squeeze(0)
            paired_ckv_kpe.append(torch.cat((ckv, kpe), dim=-1).to(torch.bfloat16).detach())

            # Use indexer scores if available when seq_len > k_top, else exact causal dense_idx
            idx_buf = self._captured_phys_topk.get(lid)
            used_indexer = False
            if (
                seq_len > k_top
                and isinstance(idx_buf, torch.Tensor)
                and idx_buf.shape[0] >= seq_len
            ):
                raw_idx = idx_buf[:seq_len, :k_top].to(torch.int32)
                valid = raw_idx >= 0
                if bool(valid.any().item()):
                    max_v = int(raw_idx[valid].max().item())
                    if max_v < seq_len:
                        paired_topk_idx.append(raw_idx.clone())
                        used_indexer = True
                    elif sparse_slot_base > 0 and max_v < sparse_slot_base + seq_len:
                        logical_idx = torch.where(
                            valid, raw_idx - sparse_slot_base, torch.full_like(raw_idx, -1)
                        )
                        if int(logical_idx[valid].min().item()) >= 0:
                            paired_topk_idx.append(logical_idx)
                            used_indexer = True
            if not used_indexer:
                paired_topk_idx.append(dense_idx.clone())

        return {
            "target_prenorm": self._captured_prenorm[:seq_len].to(torch.bfloat16).clone(),
            "target_postnorm": self._captured_postnorm[:seq_len].to(torch.bfloat16).clone(),
            "paired_ckv_kpe": paired_ckv_kpe,
            "paired_topk_idx": paired_topk_idx,
        }


def load_rollouts_jsonl(
    path: Path,
    max_seq_len: int,
    tokenizer_dir: Path | None = None,
    tokenizer_obj: Any = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    hf_tok = tokenizer_obj
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids = obj.get("token_ids")
            p_len_raw = obj.get("prompt_len", 1)
            if (not isinstance(ids, list) or not ids) and isinstance(obj.get("prompt_text"), str) and isinstance(obj.get("assistant_suffix"), str):
                if hf_tok is None:
                    if tokenizer_dir is None:
                        raise RuntimeError(
                            f"Rollout {obj.get('prompt_id')} has deferred_tokenize=True; pass tokenizer_dir (--model)"
                        )
                    from transformers import AutoTokenizer

                    hf_tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
                p_ids = [int(x) for x in hf_tok.encode(obj["prompt_text"], add_special_tokens=False)]
                r_ids = [int(x) for x in hf_tok.encode(obj["assistant_suffix"], add_special_tokens=False)]
                ids = p_ids + r_ids
                p_len_raw = len(p_ids)
            if not isinstance(ids, list) or len(ids) < 16:
                continue
            clipped = [int(x) for x in ids[:max_seq_len]]
            p_len = int(p_len_raw)
            if p_len < 1 or len(clipped) - p_len < 12:
                continue
            think_end_pos = -1
            for idx_tok in range(p_len, len(clipped)):
                if clipped[idx_tok] == HY41_THINK_END_TOKEN_ID:
                    think_end_pos = idx_tok
                    break
            records.append(
                {
                    "prompt_id": str(obj.get("prompt_id", f"row_{len(records)}")),
                    "domain": str(obj.get("domain", "general")),
                    "thinking_mode": str(obj.get("thinking_mode", "high")),
                    "prompt_len": p_len,
                    "think_end_pos": think_end_pos,
                    "token_ids": clipped,
                }
            )
    return records


@torch.no_grad()
def build_compact_holdout_entry(
    *,
    rec: dict[str, Any],
    anchors: list[int],
    feats: dict[str, Any],
    num_slots: int,
    device: torch.device,
) -> dict[str, Any]:
    """Compact CPU representation (~28 MB/seq instead of ~280 MB/seq) for fast repeated holdout eval."""
    toks = torch.tensor(rec["token_ids"], dtype=torch.long, device=device)
    a_t = torch.tensor(anchors, dtype=torch.long, device=device)
    slot_offs = torch.arange(num_slots, dtype=torch.long, device=device).unsqueeze(0)
    pos_grid = a_t.unsqueeze(1) + slot_offs
    t_post = feats["target_postnorm"]
    return {
        "domain": rec["domain"],
        "thinking_mode": rec["thinking_mode"],
        "think_end_pos": int(rec.get("think_end_pos", -1)),
        "num_blocks": int(a_t.numel()),
        "anchor_tokens": toks[a_t].cpu(),
        "anchor_positions": a_t.cpu(),
        "prev_target_hidden": t_post[a_t - 1].cpu(),
        "teacher_prev_ids": toks[pos_grid].cpu(),
        "target_token_ids": toks[pos_grid + 1].cpu(),
        "teacher_post_h": t_post[pos_grid].cpu(),
        "paired_ckv_kpe": [x.cpu() for x in feats["paired_ckv_kpe"]],
        "anchor_topk_idx": [idx_t[a_t - 1].cpu() for idx_t in feats["paired_topk_idx"]],
    }


@torch.no_grad()
def materialize_holdout_entry_on_device(
    entry: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    a_t = entry["anchor_positions"].to(device)
    max_pos = (a_t - 1).unsqueeze(1)
    layer_ctx_kv: list[torch.Tensor] = []
    layer_ctx_valid: list[torch.Tensor] = []
    for l_kv_cpu, raw_idx_cpu in zip(entry["paired_ckv_kpe"], entry["anchor_topk_idx"]):
        l_kv = l_kv_cpu.to(device, non_blocking=True)
        raw_idx = raw_idx_cpu.to(device, non_blocking=True)
        valid = (raw_idx >= 0) & (raw_idx <= max_pos) & (raw_idx < l_kv.shape[0])
        safe_idx = raw_idx.clamp(0, max(0, l_kv.shape[0] - 1)).long()
        layer_ctx_kv.append(l_kv[safe_idx])
        layer_ctx_valid.append(valid)
    return {
        "num_blocks": int(entry["num_blocks"]),
        "anchor_tokens": entry["anchor_tokens"].to(device, non_blocking=True),
        "anchor_positions": a_t,
        "prev_target_hidden": entry["prev_target_hidden"].to(device, non_blocking=True),
        "teacher_prev_ids": entry["teacher_prev_ids"].to(device, non_blocking=True),
        "target_token_ids": (
            entry["target_token_ids"].to(device, non_blocking=True)
            if "target_token_ids" in entry
            else None
        ),
        "teacher_post_h": entry["teacher_post_h"].to(device, non_blocking=True),
        "layer_ctx_kv": layer_ctx_kv,
        "layer_ctx_valid": layer_ctx_valid,
    }


@torch.no_grad()
def evaluate_holdout_set(
    model: TrainableDFly21Model,
    loss_fn: DFly21AcceptanceLoss,
    holdout_entries: list[dict[str, Any]],
    *,
    anchor_chunk: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run exact zero-target-forward evaluation on unseen holdout sequences (~2.5s for 80 seqs)."""
    assert model.frozen_lm_head_local is not None
    was_training = model.training
    model.eval()
    try:
        tot_blocks = 0.0
        sum_loss = 0.0
        sum_tok_per_step = 0.0
        sum_p0 = 0.0
        sum_ytree_p0 = 0.0
        sum_oracle_p0 = 0.0
        sum_agree_p0 = 0.0
        sum_conf_mae = 0.0
        slot_p1_sums: list[float] | None = None

        dom_blocks: dict[str, float] = defaultdict(float)
        dom_tok_step: dict[str, float] = defaultdict(float)
        dom_p0: dict[str, float] = defaultdict(float)
        phase_blocks: dict[str, float] = defaultdict(float)
        phase_p0: dict[str, float] = defaultdict(float)
        phase_tok_step: dict[str, float] = defaultdict(float)

        for entry in holdout_entries:
            pack = materialize_holdout_entry_on_device(entry, device)
            nb = int(pack["num_blocks"])
            chunk = max(1, min(int(anchor_chunk), nb))
            think_end = int(entry.get("think_end_pos", -1))
            dom = str(entry.get("domain", "general"))

            for start in range(0, nb, chunk):
                end = min(start + chunk, nb)
                cnt = float(end - start)
                sl = slice(start, end)
                teacher_logits_local = F.linear(
                    pack["teacher_post_h"][sl], model.frozen_lm_head_local
                )
                student_logits_local, conf_logits, _ = model.forward_blocks(
                    anchor_tokens=pack["anchor_tokens"][sl],
                    anchor_positions=pack["anchor_positions"][sl],
                    prev_target_hidden=pack["prev_target_hidden"][sl],
                    teacher_previous_ids=pack["teacher_prev_ids"][sl],
                    layer_ctx_ckv_kpe=[x[sl] for x in pack["layer_ctx_kv"]],
                    layer_ctx_valid=[x[sl] for x in pack["layer_ctx_valid"]],
                )
                serve_p1, serve_p12, oracle_p1, top1_agree = loss_fn._compute_exact_serving_metrics(
                    student_logits_local, teacher_logits_local
                )
                loss, m = loss_fn(
                    student_logits_local,
                    teacher_logits_local,
                    conf_logits=conf_logits,
                    step=0,
                )
                surv = torch.cumprod(serve_p1, dim=-1)
                tok_step_vec = 1.0 + surv.sum(dim=-1)  # [chunk]
                conf_mae_val = float(
                    (torch.sigmoid(conf_logits.float()) - serve_p1).abs().mean().item()
                )

                tot_blocks += cnt
                sum_loss += float(loss.item()) * cnt
                sum_tok_per_step += float(tok_step_vec.sum().item())
                sum_p0 += float(serve_p1[:, 0].sum().item())
                sum_ytree_p0 += float(serve_p12[:, 0].sum().item())
                sum_oracle_p0 += float(oracle_p1[:, 0].sum().item())
                sum_agree_p0 += float(top1_agree[:, 0].sum().item())
                sum_conf_mae += conf_mae_val * cnt

                s_sums = serve_p1.sum(dim=0).tolist()
                if slot_p1_sums is None:
                    slot_p1_sums = [float(x) for x in s_sums]
                else:
                    for si, sv in enumerate(s_sums):
                        slot_p1_sums[si] += float(sv)

                dom_blocks[dom] += cnt
                dom_tok_step[dom] += float(tok_step_vec.sum().item())
                dom_p0[dom] += float(serve_p1[:, 0].sum().item())

                apos_chunk = pack["anchor_positions"][sl]
                if think_end > 0:
                    in_thk = apos_chunk <= think_end
                    n_thk = float(in_thk.sum().item())
                    n_ans = cnt - n_thk
                    if n_thk > 0:
                        phase_blocks["think"] += n_thk
                        phase_p0["think"] += float(serve_p1[in_thk, 0].sum().item())
                        phase_tok_step["think"] += float(tok_step_vec[in_thk].sum().item())
                    if n_ans > 0:
                        phase_blocks["answer"] += n_ans
                        phase_p0["answer"] += float(serve_p1[~in_thk, 0].sum().item())
                        phase_tok_step["answer"] += float(tok_step_vec[~in_thk].sum().item())
                else:
                    phase_key = "think" if entry.get("thinking_mode") == "high" else "answer"
                    phase_blocks[phase_key] += cnt
                    phase_p0[phase_key] += float(serve_p1[:, 0].sum().item())
                    phase_tok_step[phase_key] += float(tok_step_vec.sum().item())

        denom = max(1.0, tot_blocks)
        by_domain = {
            d: {
                "blocks": int(dom_blocks[d]),
                "serve_tok_per_step": round(dom_tok_step[d] / max(1.0, dom_blocks[d]), 4),
                "slot0_p1": round(dom_p0[d] / max(1.0, dom_blocks[d]), 4),
            }
            for d in sorted(dom_blocks)
        }
        by_phase = {
            ph: round(phase_p0[ph] / max(1.0, phase_blocks[ph]), 4)
            for ph in sorted(phase_blocks)
        }
        by_phase_tok = {
            ph: round(phase_tok_step[ph] / max(1.0, phase_blocks[ph]), 4)
            for ph in sorted(phase_blocks)
        }
        return {
            "num_sequences": len(holdout_entries),
            "num_blocks": int(tot_blocks),
            "loss": sum_loss / denom,
            "serve_tok_per_step": sum_tok_per_step / denom,
            "serve_slot0_p1": sum_p0 / denom,
            "serve_slot0_ytree": sum_ytree_p0 / denom,
            "oracle_slot0_p1": sum_oracle_p0 / denom,
            "slot0_top1_agree": sum_agree_p0 / denom,
            "conf_mae": sum_conf_mae / denom,
            "serve_slot_p1s": [round(x / denom, 4) for x in (slot_p1_sums or [])],
            "by_domain": by_domain,
            "by_phase_p0": by_phase,
            "by_phase_tok_per_step": by_phase_tok,
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def _teacher_global_argmax_ids(
    teacher_logits_local: torch.Tensor,
    tp_group: Any,
    tp_size: int,
) -> torch.Tensor:
    if tp_size <= 1:
        return teacher_logits_local.argmax(dim=-1)
    v_loc = int(teacher_logits_local.shape[-1])
    rank = dist.get_rank(tp_group)
    loc_v, loc_i = teacher_logits_local.float().max(dim=-1, keepdim=True)
    loc_g = loc_i + rank * v_loc
    v_parts = [torch.empty_like(loc_v) for _ in range(tp_size)]
    g_parts = [torch.empty_like(loc_g) for _ in range(tp_size)]
    dist.all_gather(v_parts, loc_v.contiguous(), group=tp_group)
    dist.all_gather(g_parts, loc_g.contiguous(), group=tp_group)
    all_v = torch.cat(v_parts, dim=-1)
    all_g = torch.cat(g_parts, dim=-1)
    order = torch.argsort(all_g, dim=-1)
    s_g = all_g.gather(-1, order)
    s_v = all_v.gather(-1, order)
    best_pos = s_v.argmax(dim=-1, keepdim=True)
    return s_g.gather(-1, best_pos).squeeze(-1)


def train_step_on_sequence_features(
    model: TrainableDFly21Model,
    loss_fn: DFly21AcceptanceLoss,
    batch_pack: dict[str, Any],
    *,
    anchor_chunk: int,
    grad_accum_scale: float,
    global_step: int,
    aci_p_sub: float = 0.0,
    aci_emb_loss_weight: float = 0.0,
) -> dict[str, float]:
    """Chunked forward+backward across `Nb` anchor blocks to bound peak activation memory."""
    assert model.frozen_lm_head_local is not None
    nb = int(batch_pack["num_blocks"])
    chunk = max(1, min(int(anchor_chunk), nb))

    weighted_metrics: dict[str, float] = defaultdict(float)
    total_w = 0.0
    last_slot_alphas: list[float] = []
    raw_target_ids = batch_pack.get("target_token_ids")

    for start in range(0, nb, chunk):
        end = min(start + chunk, nb)
        w = float(end - start) / float(nb)
        sl = slice(start, end)
        with torch.no_grad():
            teacher_logits_local = F.linear(
                batch_pack["teacher_post_h"][sl], model.frozen_lm_head_local
            )
            chunk_target_ids: torch.Tensor | None = None
            if model.aci_enabled:
                if isinstance(raw_target_ids, torch.Tensor):
                    chunk_target_ids = raw_target_ids[sl]
                else:
                    chunk_target_ids = _teacher_global_argmax_ids(
                        teacher_logits_local, model.tp_group, model.tp_size
                    )
        student_logits_local, conf_logits, _ = model.forward_blocks(
            anchor_tokens=batch_pack["anchor_tokens"][sl],
            anchor_positions=batch_pack["anchor_positions"][sl],
            prev_target_hidden=batch_pack["prev_target_hidden"][sl],
            teacher_previous_ids=batch_pack["teacher_prev_ids"][sl],
            layer_ctx_ckv_kpe=[x[sl] for x in batch_pack["layer_ctx_kv"]],
            layer_ctx_valid=[x[sl] for x in batch_pack["layer_ctx_valid"]],
            target_token_ids=chunk_target_ids,
            aci_p_sub=aci_p_sub,
            aci_step_seed=global_step * 97 + start,
        )
        loss, m = loss_fn(
            student_logits_local,
            teacher_logits_local,
            conf_logits=conf_logits,
            step=global_step,
        )
        if (
            model.aci_enabled
            and aci_emb_loss_weight > 0.0
            and model.aci_c_table is not None
            and chunk_target_ids is not None
            and model._trunk_or_aci_requires_grad()
        ):
            emb_loss = compute_aci_cosine_emb_loss(
                model._last_aci_unit_dirs, chunk_target_ids, model.aci_c_table
            )
            loss = loss + float(aci_emb_loss_weight) * emb_loss
            m["aci_emb_loss"] = float(emb_loss.detach().item())
            m["loss"] = float(loss.detach().item())
        else:
            m["aci_emb_loss"] = 0.0
        m["aci_p_sub"] = float(aci_p_sub)
        (loss * (w * grad_accum_scale)).backward()
        for k, v in m.items():
            if isinstance(v, (int, float)):
                weighted_metrics[k] += float(v) * float(end - start)
        last_slot_alphas = m["slot_alphas"]
        total_w += float(end - start)

    out = {k: v / max(1.0, total_w) for k, v in weighted_metrics.items()}
    out["num_blocks"] = float(nb)
    if last_slot_alphas:
        out["slot0_alpha"] = float(last_slot_alphas[0])
    return out



def compute_aci_stage1_p_sub(
    step_in_stage1: int,
    total_stage1_steps: int,
    p_sub_init: float = 0.5,
) -> float:
    """Linearly anneal teacher predecessor substitution `p_sub` from `p_sub_init` to `0.0` over Stage 1."""
    if p_sub_init <= 0.0 or total_stage1_steps <= 1:
        return 0.0
    decay_horizon = max(1, (total_stage1_steps + 1) // 2)
    if step_in_stage1 >= decay_horizon:
        return 0.0
    return float(p_sub_init) * (1.0 - float(step_in_stage1) / float(decay_horizon))


def subsample_rollouts_by_token_budget(
    records: list[dict[str, Any]],
    max_train_tokens: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stratified round-robin subsample across domains capped at `max_train_tokens` response tokens."""
    if max_train_tokens <= 0 or not records:
        return records
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_dom[str(rec.get("domain", "general"))].append(rec)
    rng = random.Random(seed)
    for dom in sorted(by_dom):
        rng.shuffle(by_dom[dom])
    dom_keys = sorted(by_dom)
    cursors = {d: 0 for d in dom_keys}
    selected: list[dict[str, Any]] = []
    acc_tokens = 0
    while acc_tokens < max_train_tokens:
        progressed = False
        for d in dom_keys:
            c = cursors[d]
            bucket = by_dom[d]
            if c >= len(bucket):
                continue
            rec = bucket[c]
            cursors[d] = c + 1
            progressed = True
            resp_toks = max(1, len(rec["token_ids"]) - int(rec["prompt_len"]))
            selected.append(rec)
            acc_tokens += resp_toks
            if acc_tokens >= max_train_tokens:
                break
        if not progressed:
            break
    return selected


def build_and_save_aci_pca_safetensors(
    lm_head_weight: torch.Tensor,
    output_path: Path,
    *,
    r: int = 512,
) -> dict[str, torch.Tensor]:
    """Run FP64 centered Gram PCA whitening on `lm_head_weight` and atomically write `.safetensors`."""
    from safetensors.torch import save_file

    pca = build_aci_whitened_pca_transfer_space(lm_head_weight, r=r)
    is_rank0 = (not dist.is_initialized()) or dist.get_rank() == 0
    if is_rank0:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        save_file(
            pca,
            str(tmp),
            metadata={
                "format": "pt",
                "schema": "hy41_dfly21_aci_pca_v2",
                "r": str(r),
            },
        )
        tmp.replace(output_path)
    if dist.is_initialized():
        dist.barrier()
    return pca


@torch.no_grad()
def _gather_full_lm_head_across_tp(
    local_lm_head: torch.Tensor,
    tp_group: Any,
    tp_size: int,
) -> torch.Tensor:
    if tp_size <= 1:
        return local_lm_head.detach().cpu()
    parts = [torch.empty_like(local_lm_head) for _ in range(tp_size)]
    dist.all_gather(parts, local_lm_head.contiguous(), group=tp_group)
    return torch.cat(parts, dim=0).cpu()


def run_aci_three_stage_training(
    *,
    model: TrainableDFly21Model,
    base_loss_kwargs: dict[str, Any],
    pack_supplier: Any,
    num_items: int,
    grad_accum: int,
    anchor_chunk: int,
    mean_anchor_norm: float,
    scale_anchors_by_len: bool,
    stage1_epochs: int,
    stage2_epochs: int,
    stage3_epochs: int,
    stage1_lr: float,
    stage2_backbone_lr: float,
    stage2_min_lr: float,
    stage2_aci_lr: float,
    stage2_optimizer: str,
    stage3_lr: float,
    warmup_ratio: float,
    max_grad_norm: float,
    muon_weight_decay: float,
    adamw_weight_decay: float,
    gate12_lr_mult: float,
    norm_1d_lr_mult: float,
    head_lr_mult: float,
    aci_emb_loss_weight: float,
    aci_p_sub_init: float,
    conf_stage3_loss_weight: float = 1.0,
    max_steps_per_stage: int = 0,
    seed: int = 42,
    rank: int = 0,
    holdout_entries: list[dict[str, Any]] | None = None,
    eval_every: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute Wave 20 DFly2.1-ACI 3-Stage CPT:
      - Stage 1: ACI warmup (`p_sub` teacher->student annealing + `L_emb` + `DFly21AcceptanceLoss`).
      - Stage 2: Joint ACI + DFly2.1 5L trunk + `logit_correction` (`HeadwiseMuonAdamW` + `L_emb`).
      - Stage 3: Mandatory `DFly21ConfidenceHead` BCE recalibration on frozen post-Stage-2 model.
    """
    if stage3_epochs <= 0:
        raise ValueError(
            "Wave 20 guardrail violation: Stage 3 confidence_head BCE recalibration is mandatory (--aci-stage3-epochs >= 1)."
        )
    dev = device if device is not None else next(model.parameters()).device
    stage_summaries: dict[str, Any] = {}
    global_step = 0

    best_trunk_state: dict[str, torch.Tensor] | None = None
    best_val_tok_step = -1.0
    eval_loss_fn = DFly21AcceptanceLoss(
        **{**base_loss_kwargs, "conf_loss_weight": float(conf_stage3_loss_weight)}
    )
    if holdout_entries:
        val_init = evaluate_holdout_set(
            model, eval_loss_fn, holdout_entries, anchor_chunk=anchor_chunk, device=dev
        )
        best_val_tok_step = float(val_init["serve_tok_per_step"])
        best_trunk_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        stage_summaries["val_step0"] = val_init

    stage_specs = [
        (1, int(stage1_epochs)),
        (2, int(stage2_epochs)),
        (3, int(stage3_epochs)),
    ]

    for aci_stage, n_epochs in stage_specs:
        if n_epochs <= 0:
            continue
        if aci_stage == 3 and best_trunk_state is not None:
            model.load_state_dict(
                {k: v.to(dev) for k, v in best_trunk_state.items()}, strict=True
            )

        trainable_n, total_n = model.configure_aci_stage(aci_stage)
        micro_total = max(1, n_epochs * max(1, num_items))
        est_steps = max(1, (micro_total + grad_accum - 1) // grad_accum)
        if max_steps_per_stage > 0:
            est_steps = min(est_steps, int(max_steps_per_stage))

        if aci_stage == 1:
            opt = HeadwiseMuonAdamW(
                model,
                lr=stage1_lr,
                min_lr=stage1_lr * 0.1,
                total_steps=est_steps,
                warmup_ratio=warmup_ratio,
                optimizer_type="adamw",
                adamw_weight_decay=0.0,
                max_grad_norm=max_grad_norm,
                aci_lr_mult=1.0,
            )
            stage_loss_fn = DFly21AcceptanceLoss(
                **{**base_loss_kwargs, "conf_loss_weight": 0.0}
            )
            emb_w = float(aci_emb_loss_weight)
        elif aci_stage == 2:
            aci_mult = float(stage2_aci_lr) / max(1e-12, float(stage2_backbone_lr))
            opt = HeadwiseMuonAdamW(
                model,
                lr=stage2_backbone_lr,
                min_lr=stage2_min_lr,
                total_steps=est_steps,
                warmup_ratio=warmup_ratio,
                optimizer_type=stage2_optimizer,
                adamw_weight_decay=adamw_weight_decay,
                muon_weight_decay=muon_weight_decay,
                max_grad_norm=max_grad_norm,
                gate12_lr_mult=gate12_lr_mult,
                norm_1d_lr_mult=norm_1d_lr_mult,
                head_lr_mult=head_lr_mult,
                aci_lr_mult=aci_mult,
            )
            stage_loss_fn = DFly21AcceptanceLoss(
                **{**base_loss_kwargs, "conf_loss_weight": 0.0}
            )
            emb_w = float(aci_emb_loss_weight)
        else:
            opt = HeadwiseMuonAdamW(
                model,
                lr=stage3_lr,
                min_lr=stage3_lr * 0.1,
                total_steps=est_steps,
                warmup_ratio=0.0,
                optimizer_type="adamw",
                adamw_weight_decay=0.0,
                max_grad_norm=max_grad_norm,
                conf_lr_mult=1.0,
            )
            stage_loss_fn = DFly21AcceptanceLoss(
                **{**base_loss_kwargs, "conf_loss_weight": float(conf_stage3_loss_weight)}
            )
            emb_w = 0.0

        if rank == 0:
            print(
                f"[ACI Stage {aci_stage}/3] epochs={n_epochs} steps={est_steps} "
                f"trainable={trainable_n:,}/{total_n:,} opt={opt.optimizer_type} lr={opt.base_lr:g}",
                flush=True,
            )

        opt.zero_grad()
        stage_step = 0
        micro_in_accum = 0
        accum_w_sum = 0.0
        accum_log: dict[str, float] = defaultdict(float)
        first_metric: dict[str, float] | None = None
        last_metric: dict[str, float] = {}
        t_st = time.monotonic()

        for ep in range(n_epochs):
            rng = random.Random(seed + aci_stage * 10007 + ep * 1009)
            order = list(range(num_items))
            rng.shuffle(order)
            for item_idx in order:
                pack = pack_supplier(item_idx, rng)
                if pack is None or int(pack["num_blocks"]) <= 0:
                    continue
                seq_rel_w = (
                    (float(pack["num_blocks"]) / max(1.0, mean_anchor_norm))
                    if scale_anchors_by_len
                    else 1.0
                )
                cur_p_sub = (
                    compute_aci_stage1_p_sub(stage_step, est_steps, aci_p_sub_init)
                    if aci_stage == 1
                    else 0.0
                )
                m = train_step_on_sequence_features(
                    model,
                    stage_loss_fn,
                    pack,
                    anchor_chunk=anchor_chunk,
                    grad_accum_scale=seq_rel_w / float(grad_accum),
                    global_step=global_step,
                    aci_p_sub=cur_p_sub,
                    aci_emb_loss_weight=emb_w,
                )
                for k, v in m.items():
                    accum_log[k] += v * seq_rel_w
                accum_w_sum += seq_rel_w
                micro_in_accum += 1

                if micro_in_accum >= grad_accum:
                    ost = opt.step()
                    opt.zero_grad()
                    stage_step += 1
                    global_step += 1
                    denom = max(1e-6, accum_w_sum)
                    step_rec = {k: v / denom for k, v in accum_log.items()}
                    step_rec["grad_norm"] = float(ost["grad_norm"])
                    step_rec["lr"] = float(ost["lr"])
                    if first_metric is None:
                        first_metric = dict(step_rec)
                    last_metric = dict(step_rec)
                    micro_in_accum = 0
                    accum_w_sum = 0.0
                    accum_log.clear()

                    if rank == 0:
                        print(
                            f"[ACI S{aci_stage} step {stage_step:04d}/{est_steps:04d}] "
                            f"loss={step_rec['loss']:.4f} dist={step_rec['distill_loss']:.4f} "
                            f"emb={step_rec.get('aci_emb_loss', 0.0):.4f} conf={step_rec['conf_bce']:.4f} "
                            f"psub={step_rec.get('aci_p_sub', 0.0):.2f} "
                            f"serve_E[tok/step]={step_rec['serve_tok_per_step']:.3f} "
                            f"gnorm={step_rec['grad_norm']:.3f} ({time.monotonic() - t_st:.1f}s)",
                            flush=True,
                        )

                    if (
                        holdout_entries
                        and aci_stage in (1, 2)
                        and eval_every > 0
                        and stage_step % eval_every == 0
                    ):
                        val_m = evaluate_holdout_set(
                            model,
                            eval_loss_fn,
                            holdout_entries,
                            anchor_chunk=anchor_chunk,
                            device=dev,
                        )
                        if float(val_m["serve_tok_per_step"]) > best_val_tok_step + 1e-6:
                            best_val_tok_step = float(val_m["serve_tok_per_step"])
                            best_trunk_state = {
                                k: v.detach().cpu().clone()
                                for k, v in model.state_dict().items()
                            }

                    if 0 < max_steps_per_stage <= stage_step:
                        break
            if 0 < max_steps_per_stage <= stage_step:
                break

        if micro_in_accum > 0 and (max_steps_per_stage <= 0 or stage_step < max_steps_per_stage):
            ost = opt.step()
            opt.zero_grad()
            stage_step += 1
            global_step += 1
            denom = max(1e-6, accum_w_sum)
            step_rec = {k: v / denom for k, v in accum_log.items()}
            step_rec["grad_norm"] = float(ost["grad_norm"])
            step_rec["lr"] = float(ost["lr"])
            if first_metric is None:
                first_metric = dict(step_rec)
            last_metric = dict(step_rec)

        if holdout_entries:
            val_end = evaluate_holdout_set(
                model, eval_loss_fn, holdout_entries, anchor_chunk=anchor_chunk, device=dev
            )
            stage_summaries[f"stage{aci_stage}_val"] = val_end
            if aci_stage in (1, 2) and float(val_end["serve_tok_per_step"]) > best_val_tok_step + 1e-6:
                best_val_tok_step = float(val_end["serve_tok_per_step"])
                best_trunk_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

        stage_summaries[f"stage{aci_stage}"] = {
            "steps": stage_step,
            "trainable_params": trainable_n,
            "first": first_metric or {},
            "last": last_metric,
        }

    stage_summaries["total_steps"] = global_step
    stage_summaries["best_val_tok_per_step"] = best_val_tok_step
    return stage_summaries


def run_training_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--mode",
        choices=("online-vllm", "extract-cache", "train-cache", "synthetic-smoke", "build-aci-pca"),
        default="online-vllm",
    )
    ap.add_argument(
        "--build-aci-pca",
        action="store_true",
        help="Build FP64 whitened transfer space (dfly21_transfer_space_r512.safetensors) from target lm_head.weight and exit",
    )
    ap.add_argument("--model", type=Path, default=Path("/models/hy41"))
    ap.add_argument("--rollouts", type=Path, default=None, help="Rollouts JSONL from tools/rollout_dfly21_corpus.py")
    ap.add_argument("--val-rollouts", type=Path, default=None, help="Disjoint holdout validation rollouts JSONL")
    ap.add_argument("--val-anchors", type=int, default=24, help="Fixed anchors per holdout validation trajectory")
    ap.add_argument("--eval-every", type=int, default=50, help="Run holdout validation every N optimizer steps")
    ap.add_argument("--no-save-best-only", action="store_true", help="Save periodic/final checkpoints even if below holdout best")
    strat_grp = ap.add_mutually_exclusive_group()
    strat_grp.add_argument(
        "--no-stratify-think-answer",
        dest="no_stratify_think_answer",
        action="store_true",
        default=True,
        help="Sample training anchors by natural token proportion instead of forced 50/50 think/answer (default)",
    )
    strat_grp.add_argument(
        "--stratify-think-answer",
        dest="no_stratify_think_answer",
        action="store_false",
        help="Force 50/50 think-vs-answer training anchor split on closed </think> trajectories",
    )
    ap.add_argument(
        "--val-no-stratify-think-answer",
        action="store_true",
        help="Disable 50/50 stratification on holdout validation anchors (kept fixed False by default to preserve holdout ruler)",
    )
    ap.add_argument("--cache-dir", type=Path, default=None, help="Feature cache directory for extract-cache / train-cache")
    ap.add_argument("--resume-override", type=Path, default=None, help="Optional existing dfly21_override.safetensors to resume from")
    ap.add_argument("--output", type=Path, default=None, help="Output consolidated BF16 sidecar (.safetensors)")
    ap.add_argument("--enable-aci", action="store_true", help="Enable Wave 20 DFly2.1-ACI v2 3-stage CPT")
    ap.add_argument("--aci-r", type=int, default=512, help="Whitened transfer subspace rank r (default: 512)")
    ap.add_argument("--aci-a", type=int, default=256, help="Gated causal message bottleneck rank a (default: 256)")
    ap.add_argument("--aci-pca-path", type=Path, default=None, help="Path to dfly21_transfer_space_r512.safetensors")
    ap.add_argument("--aci-sidecar-out", type=Path, default=None, help="Optional standalone 12-key ACI sidecar output (.safetensors)")
    ap.add_argument("--no-embed-aci-in-override", action="store_true", help="Keep --output strictly 91 keys when --aci-sidecar-out is set")
    ap.add_argument("--aci-stage1-epochs", type=int, default=2, help="Stage 1 ACI-only warmup epochs (default: 2)")
    ap.add_argument("--aci-stage2-epochs", type=int, default=1, help="Stage 2 joint DFly+LC+ACI fine-tuning epochs (default: 1)")
    ap.add_argument("--aci-stage3-epochs", type=int, default=1, help="Stage 3 mandatory confidence_head BCE recalibration epochs (default: 1)")
    ap.add_argument("--aci-stage1-lr", type=float, default=6.0e-4, help="Stage 1 ACI warmup learning rate")
    ap.add_argument("--aci-stage2-aci-lr", type=float, default=1.0e-4, help="Stage 2 ACI parameter learning rate")
    ap.add_argument("--aci-stage3-lr", type=float, default=3.0e-4, help="Stage 3 confidence_head BCE recalibration learning rate")
    ap.add_argument("--aci-emb-loss-weight", type=float, default=0.25, help="Cosine alignment L_emb weight across l=0..4")
    ap.add_argument("--aci-p-sub-init", type=float, default=0.50, help="Initial teacher substitution probability p_sub in Stage 1")
    ap.add_argument("--max-train-tokens", type=int, default=0, help="Optional response token cap for fast-track CPT (e.g. 2000000)")
    ap.add_argument("--stage", type=int, choices=(1, 2), default=2, help="1=heads only (~65M), 2=full 5L+heads (~0.85B)")
    ap.add_argument("--objective", choices=("serving-greedy", "lk-tv"), default="serving-greedy")
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="adamw")
    ap.add_argument("--lr", type=float, default=3.0e-6)
    ap.add_argument("--min-lr", type=float, default=5.0e-7)
    ap.add_argument("--warmup-ratio", type=float, default=0.08)
    ap.add_argument("--gate12-lr-mult", type=float, default=0.05, help="LR multiplier on tiny mtp_fusion.gate1/gate2 (~3e-4 std)")
    ap.add_argument("--norm-1d-lr-mult", type=float, default=0.25, help="LR multiplier on 1-D RMSNorm/gate/slot_scale/sink params")
    ap.add_argument("--head-lr-mult", type=float, default=2.5, help="LR multiplier on logit_correction & mtp_fusion.eh_proj heads")
    ap.add_argument("--conf-lr-mult", type=float, default=10.0, help="LR multiplier on detached confidence_head calibration layer")
    ap.add_argument("--muon-weight-decay", type=float, default=0.01)
    ap.add_argument("--adamw-weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=4608)
    ap.add_argument("--num-anchors", type=int, default=64, help="Max anchors per trajectory (64 for long CoT)")
    ap.add_argument("--min-anchors", type=int, default=16, help="Floor anchors for short trajectories when length scaling is on")
    ap.add_argument("--anchor-ref-tokens", type=int, default=3584, help="Response token length reaching full --num-anchors")
    len_grp = ap.add_mutually_exclusive_group()
    len_grp.add_argument(
        "--scale-anchors-by-len",
        dest="scale_anchors_by_len",
        action="store_true",
        default=True,
        help="Scale training anchors and micro-step gradient weight proportionally to response length (default)",
    )
    len_grp.add_argument(
        "--no-scale-anchors-by-len",
        dest="scale_anchors_by_len",
        action="store_false",
        help="Use flat --num-anchors per trajectory regardless of response length",
    )
    ap.add_argument("--anchor-chunk", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--kl-temperature", type=float, default=1.0)
    ap.add_argument("--reverse-kl-weight", type=float, default=0.0)
    ap.add_argument("--topk", type=int, default=1024)
    ap.add_argument("--no-topk-tail-bucket", action="store_true")
    ap.add_argument("--lk-eta", type=float, default=3.0)
    ap.add_argument("--dpace-alpha", type=float, default=0.80, help="D-PACE survival decay concentrating gradient on CoT Slots 0..2")
    ap.add_argument("--e2e-tv-weight", type=float, default=0.5)
    ap.add_argument("--loss-blend", choices=("convex", "additive"), default="convex")
    ap.add_argument("--e2e-warmup-steps", type=int, default=0)
    ap.add_argument("--conf-loss-weight", type=float, default=0.15)
    conf_grp = ap.add_mutually_exclusive_group()
    conf_grp.add_argument(
        "--freeze-confidence-head",
        dest="freeze_confidence_head",
        action="store_true",
        default=True,
        help="Keep confidence_head frozen at Stock T=0 calibration for PROFILE=fast AdaptiveVerification (default)",
    )
    conf_grp.add_argument(
        "--train-confidence-head",
        dest="freeze_confidence_head",
        action="store_false",
        help="Recalibrate confidence_head to T=0.9 serve_p1 (requires re-tuning VERIFY_COST_SCALE in tp2.sh)",
    )
    ap.add_argument("--vocab-chunk", type=int, default=8192)
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=4 * (1024 ** 3))
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--export-only-trainable", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    tp_group = dist.group.WORLD if dist.is_initialized() else None
    torch.manual_seed(args.seed)

    if args.build_aci_pca or args.mode == "build-aci-pca":
        pca_dst = args.aci_pca_path or args.output
        if pca_dst is None:
            raise ValueError("Pass --aci-pca-path or --output when running --build-aci-pca")
        lm_w_cpu = load_target_lm_head_from_checkpoint(args.model)
        pca_res = build_and_save_aci_pca_safetensors(lm_w_cpu, pca_dst, r=args.aci_r)
        if rank == 0:
            evr_sum = float(pca_res["explained_variance_ratio"].sum().item())
            print(f"[aci-pca ok] Saved C_table={tuple(pca_res['C_table'].shape)} P_r={tuple(pca_res['P_r'].shape)} EVR={evr_sum:.4f} -> {pca_dst}")
        return 0

    if args.output is None:
        raise ValueError("--output is required for training / extract-cache / synthetic-smoke")

    if args.mode == "synthetic-smoke":
        cfg = DFly21Config(
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_nope_head_dim=32,
            qk_rope_head_dim=16,
            v_head_dim=32,
            logit_correction_intermediate_size=128,
            logit_correction_rank=32,
            target_index_topk=32,
            target_kv_layers=(0, 1),
            mask_token_id=7,
        )
        model = TrainableDFly21Model(
            cfg, tp_rank=rank, tp_size=world_size, tp_group=tp_group, dtype=torch.bfloat16
        ).to(device)
        emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device) * 0.02
        lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device) * 0.02
        model.bind_frozen_target_heads(
            embed_weight=emb_w,
            lm_head_local_weight=lm_w[model.vocab_start : model.vocab_end].contiguous(),
        )
        if args.enable_aci:
            eff_r = min(args.aci_r, cfg.hidden_size)
            eff_a = min(args.aci_a, eff_r)
            pca_smoke = build_aci_whitened_pca_transfer_space(lm_w, r=eff_r)
            model.enable_aci(r=eff_r, a=eff_a, p_r=pca_smoke["P_r"], c_table=pca_smoke["C_table"], init_seed=args.seed)
        trainable_n, total_n = model.configure_stage(
            args.stage, freeze_confidence_head=args.freeze_confidence_head
        )
        eff_conf_w = 0.0 if args.freeze_confidence_head else args.conf_loss_weight
        steps = args.max_steps or 10
        opt = HeadwiseMuonAdamW(
            model,
            lr=1e-3,
            min_lr=1e-4,
            total_steps=steps,
            optimizer_type=args.optimizer,
        )
        loss_fn = DFly21AcceptanceLoss(
            objective=args.objective,
            temperature=args.temperature,
            kl_temperature=args.kl_temperature,
            reverse_kl_weight=args.reverse_kl_weight,
            topk=min(args.topk, 256),
            topk_tail_bucket=not args.no_topk_tail_bucket,
            lk_eta=args.lk_eta,
            dpace_alpha=args.dpace_alpha,
            e2e_tv_weight=args.e2e_tv_weight,
            loss_blend=args.loss_blend,
            conf_loss_weight=eff_conf_w,
            tp_size=world_size,
            tp_group=tp_group,
        )
        seq_len = 96
        toks = torch.randint(10, cfg.vocab_size, (seq_len,), device=device)
        t_pre = torch.randn((seq_len, cfg.hidden_size), dtype=torch.bfloat16, device=device) * 0.1
        t_post = F.normalize(t_pre.float(), dim=-1).to(torch.bfloat16)
        p_kv = [
            torch.randn((seq_len, cfg.kv_lora_rank + cfg.qk_rope_head_dim), dtype=torch.bfloat16, device=device) * 0.1
            for _ in range(cfg.num_hidden_layers)
        ]
        p_idx = [
            torch.arange(cfg.target_index_topk, dtype=torch.int32, device=device).unsqueeze(0).expand(seq_len, -1)
            for _ in range(cfg.num_hidden_layers)
        ]
        pack = build_anchor_batch_tensors(
            token_ids=toks,
            anchors=[40, 48, 56, 64],
            target_prenorm=t_pre,
            target_postnorm=t_post,
            paired_ckv_kpe=p_kv,
            paired_topk_idx=p_idx,
            num_slots=cfg.logit_correction_num_slots,
        )
        if args.enable_aci:
            base_lkw = {
                "objective": args.objective,
                "temperature": args.temperature,
                "kl_temperature": args.kl_temperature,
                "reverse_kl_weight": args.reverse_kl_weight,
                "topk": min(args.topk, 256),
                "topk_tail_bucket": not args.no_topk_tail_bucket,
                "lk_eta": args.lk_eta,
                "dpace_alpha": args.dpace_alpha,
                "e2e_tv_weight": args.e2e_tv_weight,
                "loss_blend": args.loss_blend,
                "tp_size": world_size,
                "tp_group": tp_group,
            }
            run_aci_three_stage_training(
                model=model,
                base_loss_kwargs=base_lkw,
                pack_supplier=lambda _idx, _rng: pack,
                num_items=max(2, steps),
                grad_accum=1,
                anchor_chunk=4,
                mean_anchor_norm=4.0,
                scale_anchors_by_len=False,
                stage1_epochs=args.aci_stage1_epochs,
                stage2_epochs=args.aci_stage2_epochs,
                stage3_epochs=args.aci_stage3_epochs,
                stage1_lr=args.aci_stage1_lr,
                stage2_backbone_lr=1e-3,
                stage2_min_lr=1e-4,
                stage2_aci_lr=args.aci_stage2_aci_lr,
                stage2_optimizer=args.optimizer,
                stage3_lr=args.aci_stage3_lr,
                warmup_ratio=0.0,
                max_grad_norm=args.max_grad_norm,
                muon_weight_decay=args.muon_weight_decay,
                adamw_weight_decay=args.adamw_weight_decay,
                gate12_lr_mult=args.gate12_lr_mult,
                norm_1d_lr_mult=args.norm_1d_lr_mult,
                head_lr_mult=args.head_lr_mult,
                aci_emb_loss_weight=args.aci_emb_loss_weight,
                aci_p_sub_init=args.aci_p_sub_init,
                max_steps_per_stage=args.max_steps,
                seed=args.seed,
                rank=rank,
                device=device,
            )
        else:
            for st in range(steps):
                opt.zero_grad()
                m = train_step_on_sequence_features(
                    model, loss_fn, pack, anchor_chunk=4, grad_accum_scale=1.0, global_step=st
                )
                ost = opt.step()
                if rank == 0:
                    print(
                        f"[smoke step {st+1}/{steps}] loss={m['loss']:.4f} "
                        f"E[tok/step]={m['expected_tok_per_step']:.3f} slot0_a={m['slot0_alpha']:.3f} "
                        f"gnorm={ost['grad_norm']:.3f}"
                    )
        export_dfly21_sidecar_safetensors(
            model,
            args.output,
            only_trainable=args.export_only_trainable,
            include_aci=not (args.no_embed_aci_in_override and args.aci_sidecar_out is not None),
            aci_sidecar_out=args.aci_sidecar_out,
            metadata={"stage": str(args.stage), "trainable_params": str(trainable_n), "total_params": str(total_n), "aci_enabled": str(args.enable_aci)},
        )
        if rank == 0:
            print(f"[smoke ok] Exported sidecar -> {args.output}")
        return 0

    # Real checkpoint configuration
    cfg_path = args.model / "config.json"
    dfly_cfg = (
        DFly21Config.from_hf_config(json.loads(cfg_path.read_text(encoding="utf-8")))
        if cfg_path.is_file()
        else DFly21Config()
    )

    if args.rollouts is None and args.mode in ("online-vllm", "extract-cache"):
        raise ValueError("--rollouts is required for online-vllm and extract-cache modes")

    extractor: VllmTP2TargetFeatureExtractor | None = None
    if args.mode in ("online-vllm", "extract-cache"):
        extractor = VllmTP2TargetFeatureExtractor(
            str(args.model),
            dfly_cfg,
            max_seq_len=args.max_seq_len,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            device=device,
        )

    if args.mode == "extract-cache":
        assert extractor is not None and args.rollouts is not None and args.cache_dir is not None
        rollouts = load_rollouts_jsonl(args.rollouts, args.max_seq_len, tokenizer_dir=args.model)
        if rank == 0:
            args.cache_dir.mkdir(parents=True, exist_ok=True)
        rng = random.Random(args.seed)
        saved = 0
        for idx, rec in enumerate(rollouts):
            eff_na = compute_effective_num_anchors(
                rec["prompt_len"],
                len(rec["token_ids"]),
                dfly_cfg.block_size,
                args.num_anchors,
                scale_by_len=args.scale_anchors_by_len,
                min_anchors=args.min_anchors,
                ref_response_tokens=args.anchor_ref_tokens,
            )
            anchors = sample_response_anchors(
                rec["prompt_len"],
                len(rec["token_ids"]),
                dfly_cfg.block_size,
                eff_na,
                rng,
                think_end_pos=int(rec.get("think_end_pos", -1)),
                stratify_think_answer=not args.no_stratify_think_answer,
            )
            if not anchors:
                continue
            toks = torch.tensor(rec["token_ids"], dtype=torch.long, device=device)
            feats = extractor.extract_sequence_features(toks)
            pack = build_anchor_batch_tensors(
                token_ids=toks,
                anchors=anchors,
                target_prenorm=feats["target_prenorm"],
                target_postnorm=feats["target_postnorm"],
                paired_ckv_kpe=feats["paired_ckv_kpe"],
                paired_topk_idx=feats["paired_topk_idx"],
                num_slots=dfly_cfg.logit_correction_num_slots,
            )
            if rank == 0:
                cpu_pack = {
                    k: ([t.cpu() for t in v] if isinstance(v, list) else (v.cpu() if isinstance(v, torch.Tensor) else v))
                    for k, v in pack.items()
                }
                torch.save(cpu_pack, args.cache_dir / f"sample_{idx:06d}.pt")
                saved += 1
        if dist.is_initialized():
            dist.barrier()
        if rank == 0:
            print(f"[extract-cache] Saved {saved} compact anchor packs -> {args.cache_dir}")
        return 0

    # Initialize TrainableDFly21Model in BF16
    model = TrainableDFly21Model(
        dfly_cfg,
        tp_rank=rank,
        tp_size=world_size,
        tp_group=tp_group,
        dtype=torch.bfloat16,
        gradient_checkpointing=True,
        own_frozen_embeddings=(extractor is None),
    ).to(device)

    if extractor is not None:
        emb_mod, lm_w_local = extractor.get_frozen_target_heads()
        model.bind_frozen_target_heads(embed_fn=emb_mod, lm_head_local_weight=lm_w_local)
        load_dfly21_from_checkpoint(
            model, args.model, load_frozen_heads=False, resume_override=args.resume_override
        )
    else:
        load_dfly21_from_checkpoint(
            model, args.model, load_frozen_heads=True, resume_override=args.resume_override
        )

    if args.enable_aci:
        from safetensors.torch import load_file as _st_load_file

        if args.aci_pca_path is not None and args.aci_pca_path.is_file():
            pca_dict = _st_load_file(str(args.aci_pca_path))
        else:
            assert model.frozen_lm_head_local is not None
            full_lm_w = _gather_full_lm_head_across_tp(
                model.frozen_lm_head_local, tp_group, world_size
            )
            if args.aci_pca_path is not None:
                pca_dict = build_and_save_aci_pca_safetensors(
                    full_lm_w, args.aci_pca_path, r=args.aci_r
                )
            else:
                pca_dict = build_aci_whitened_pca_transfer_space(full_lm_w, r=args.aci_r)
        model.enable_aci(
            r=args.aci_r,
            a=args.aci_a,
            p_r=pca_dict["P_r"],
            c_table=pca_dict["C_table"],
            init_seed=args.seed,
        )
        if args.resume_override is not None and args.resume_override.is_file():
            apply_consolidated_dict_to_trainable_dfly(model, _st_load_file(str(args.resume_override)))

    trainable_n, total_n = model.configure_stage(
        args.stage, freeze_confidence_head=args.freeze_confidence_head
    )
    eff_conf_w = 0.0 if args.freeze_confidence_head else args.conf_loss_weight

    if args.mode == "train-cache":
        if args.cache_dir is None:
            raise ValueError("--cache-dir is required for --mode train-cache")
        dataset_items: list[Any] = sorted(args.cache_dir.glob("sample_*.pt"))
    else:
        assert args.rollouts is not None
        dataset_items = load_rollouts_jsonl(args.rollouts, args.max_seq_len, tokenizer_dir=args.model)
        if args.max_train_tokens > 0:
            dataset_items = subsample_rollouts_by_token_budget(
                dataset_items, args.max_train_tokens, seed=args.seed
            )

    if not dataset_items:
        raise RuntimeError("0 valid training trajectories found")

    if args.mode != "train-cache" and args.scale_anchors_by_len:
        _eff_list = [
            compute_effective_num_anchors(
                it["prompt_len"],
                len(it["token_ids"]),
                dfly_cfg.block_size,
                args.num_anchors,
                scale_by_len=True,
                min_anchors=args.min_anchors,
                ref_response_tokens=args.anchor_ref_tokens,
            )
            for it in dataset_items
        ]
        _valid_eff = [c for c in _eff_list if c > 0]
        mean_anchor_norm = (sum(_valid_eff) / float(len(_valid_eff))) if _valid_eff else float(args.num_anchors)
    else:
        mean_anchor_norm = float(args.num_anchors)

    micro_total = args.epochs * len(dataset_items)
    est_opt_steps = max(1, (micro_total + args.grad_accum - 1) // args.grad_accum)
    if args.max_steps > 0:
        est_opt_steps = min(est_opt_steps, args.max_steps)

    optimizer = HeadwiseMuonAdamW(
        model,
        lr=args.lr,
        min_lr=args.min_lr,
        total_steps=est_opt_steps,
        warmup_ratio=args.warmup_ratio,
        optimizer_type=args.optimizer,
        adamw_weight_decay=args.adamw_weight_decay,
        muon_weight_decay=args.muon_weight_decay,
        max_grad_norm=args.max_grad_norm,
        gate12_lr_mult=args.gate12_lr_mult,
        norm_1d_lr_mult=args.norm_1d_lr_mult,
        head_lr_mult=args.head_lr_mult,
        conf_lr_mult=args.conf_lr_mult,
    )
    loss_fn = DFly21AcceptanceLoss(
        objective=args.objective,
        temperature=args.temperature,
        kl_temperature=args.kl_temperature,
        reverse_kl_weight=args.reverse_kl_weight,
        topk=args.topk,
        topk_tail_bucket=not args.no_topk_tail_bucket,
        lk_eta=args.lk_eta,
        dpace_alpha=args.dpace_alpha,
        e2e_tv_weight=args.e2e_tv_weight,
        loss_blend=args.loss_blend,
        e2e_warmup_steps=args.e2e_warmup_steps,
        conf_loss_weight=eff_conf_w,
        vocab_chunk=args.vocab_chunk,
        tp_size=world_size,
        tp_group=tp_group,
    )

    if rank == 0:
        print(
            f"[DFly2.1 CPT] mode={args.mode} obj={args.objective} stage={args.stage} tp={world_size} "
            f"trainable={trainable_n:,}/{total_n:,} opt={args.optimizer} lr={args.lr:g}->{args.min_lr:g} "
            f"T={args.temperature} T_kl={args.kl_temperature} rev_kl={args.reverse_kl_weight} "
            f"topk={args.topk} dpace={args.dpace_alpha} conf_w={eff_conf_w} "
            f"freeze_conf={args.freeze_confidence_head} "
            f"anchors={args.num_anchors}(scale_len={args.scale_anchors_by_len},mean={mean_anchor_norm:.1f},no_strat={args.no_stratify_think_answer}) "
            f"samples={len(dataset_items)} opt_steps={est_opt_steps}",
            flush=True,
        )

    # Extract & cache unseen holdout validation set (if provided) and measure Step-0 Stock baseline!
    holdout_entries: list[dict[str, Any]] = []
    stock_val_tok_step = 0.0
    best_val_tok_step = -1.0
    best_val_step = 0
    save_best_only = bool(args.val_rollouts is not None and not args.no_save_best_only)

    if args.val_rollouts is not None and args.val_rollouts.is_file():
        if extractor is None:
            raise ValueError("--val-rollouts requires online-vllm target extractor")
        val_records = load_rollouts_jsonl(args.val_rollouts, args.max_seq_len, tokenizer_dir=args.model)
        val_rng = random.Random(args.seed + 77777)
        t_val0 = time.monotonic()
        if rank == 0:
            print(
                f"[holdout] Pre-extracting {len(val_records)} unseen validation trajectories "
                f"(val_anchors={args.val_anchors})...",
                flush=True,
            )
        for v_rec in val_records:
            v_anchors = sample_response_anchors(
                v_rec["prompt_len"],
                len(v_rec["token_ids"]),
                dfly_cfg.block_size,
                args.val_anchors,
                val_rng,
                think_end_pos=int(v_rec.get("think_end_pos", -1)),
                stratify_think_answer=not args.val_no_stratify_think_answer,
            )
            if not v_anchors:
                continue
            v_toks = torch.tensor(v_rec["token_ids"], dtype=torch.long, device=device)
            v_feats = extractor.extract_sequence_features(v_toks)
            holdout_entries.append(
                build_compact_holdout_entry(
                    rec=v_rec,
                    anchors=v_anchors,
                    feats=v_feats,
                    num_slots=dfly_cfg.logit_correction_num_slots,
                    device=device,
                )
            )
        torch.cuda.empty_cache()
        val0 = evaluate_holdout_set(
            model,
            loss_fn,
            holdout_entries,
            anchor_chunk=args.anchor_chunk,
            device=device,
        )
        stock_val_tok_step = float(val0["serve_tok_per_step"])
        best_val_tok_step = stock_val_tok_step
        if rank == 0:
            dt_v = time.monotonic() - t_val0
            dom_summary = " ".join(
                f"{d}:{info['slot0_p1']:.3f}/{info['serve_tok_per_step']:.3f}"
                for d, info in val0["by_domain"].items()
            )
            print(
                f"[val step 0000 (STOCK)] serve_E[tok/step]={val0['serve_tok_per_step']:.4f} "
                f"p0={val0['serve_slot0_p1']:.4f} ytree_p0={val0['serve_slot0_ytree']:.4f} "
                f"oracle_p0={val0['oracle_slot0_p1']:.4f} agree0={val0['slot0_top1_agree']:.4f} "
                f"conf_mae={val0['conf_mae']:.4f} slots={val0['serve_slot_p1s']} "
                f"phase_p0={val0['by_phase_p0']} phase_tok={val0['by_phase_tok_per_step']} ({dt_v:.1f}s)\n"
                f"     domains (p0/tok_step): {dom_summary}",
                flush=True,
            )

    def _build_meta(step_num: int, val_res: dict[str, Any] | None = None) -> dict[str, str]:
        md = {
            "step": str(step_num),
            "stage": str(args.stage),
            "objective": args.objective,
            "optimizer": args.optimizer,
            "lr": str(args.lr),
            "temperature": str(args.temperature),
            "kl_temperature": str(args.kl_temperature),
            "reverse_kl_weight": str(args.reverse_kl_weight),
            "topk": str(args.topk),
            "dpace_alpha": str(args.dpace_alpha),
            "freeze_confidence_head": str(args.freeze_confidence_head),
        }
        if val_res is not None:
            md["val_serve_tok_per_step"] = f"{val_res['serve_tok_per_step']:.5f}"
            md["val_serve_slot0_p1"] = f"{val_res['serve_slot0_p1']:.5f}"
            md["stock_serve_tok_per_step"] = f"{stock_val_tok_step:.5f}"
            ph_tok = val_res.get("by_phase_tok_per_step", {})
            if "think" in ph_tok:
                md["val_think_tok_per_step"] = f"{ph_tok['think']:.5f}"
        return md

    def _maybe_eval_and_checkpoint(step_num: int, is_final: bool = False) -> None:
        nonlocal best_val_tok_step, best_val_step
        if not holdout_entries:
            if is_final or (args.save_every > 0 and step_num % args.save_every == 0):
                export_dfly21_sidecar_safetensors(
                    model,
                    args.output,
                    only_trainable=args.export_only_trainable,
                    metadata=_build_meta(step_num),
                )
            return

        t_ev = time.monotonic()
        val_m = evaluate_holdout_set(
            model,
            loss_fn,
            holdout_entries,
            anchor_chunk=args.anchor_chunk,
            device=device,
        )
        cur_score = float(val_m["serve_tok_per_step"])
        delta_stock = cur_score - stock_val_tok_step
        is_new_best = cur_score > best_val_tok_step + 1e-6
        tag = " [NEW BEST -> SAVED]" if is_new_best else ""
        if rank == 0:
            dom_summary = " ".join(
                f"{d}:{info['slot0_p1']:.3f}/{info['serve_tok_per_step']:.3f}"
                for d, info in val_m["by_domain"].items()
            )
            print(
                f"[val step {step_num:04d}] serve_E[tok/step]={cur_score:.4f} ({delta_stock:+.4f} vs stock) "
                f"p0={val_m['serve_slot0_p1']:.4f} ytree_p0={val_m['serve_slot0_ytree']:.4f} "
                f"agree0={val_m['slot0_top1_agree']:.4f} conf_mae={val_m['conf_mae']:.4f} "
                f"slots={val_m['serve_slot_p1s']} phase_p0={val_m['by_phase_p0']} "
                f"phase_tok={val_m['by_phase_tok_per_step']} "
                f"({time.monotonic() - t_ev:.1f}s){tag}\n"
                f"     domains (p0/tok_step): {dom_summary}",
                flush=True,
            )
        if is_new_best:
            best_val_tok_step = cur_score
            best_val_step = step_num
            export_dfly21_sidecar_safetensors(
                model,
                args.output,
                only_trainable=args.export_only_trainable,
                metadata=_build_meta(step_num, val_m),
            )
        elif not save_best_only and (is_final or (args.save_every > 0 and step_num % args.save_every == 0)):
            export_dfly21_sidecar_safetensors(
                model,
                args.output,
                only_trainable=args.export_only_trainable,
                metadata=_build_meta(step_num, val_m),
            )

    if args.enable_aci:
        def _real_pack_supplier(idx_item: int, rng_ep: random.Random) -> dict[str, Any] | None:
            item_cur = dataset_items[idx_item]
            if args.mode == "train-cache":
                raw_p = torch.load(item_cur, map_location=device, weights_only=True)
                return {
                    k: ([t.to(device) for t in v] if isinstance(v, list) else (v.to(device) if isinstance(v, torch.Tensor) else v))
                    for k, v in raw_p.items()
                }
            assert extractor is not None
            eff_na_cur = compute_effective_num_anchors(
                item_cur["prompt_len"],
                len(item_cur["token_ids"]),
                dfly_cfg.block_size,
                args.num_anchors,
                scale_by_len=args.scale_anchors_by_len,
                min_anchors=args.min_anchors,
                ref_response_tokens=args.anchor_ref_tokens,
            )
            anchors_cur = sample_response_anchors(
                item_cur["prompt_len"],
                len(item_cur["token_ids"]),
                dfly_cfg.block_size,
                eff_na_cur,
                rng_ep,
                think_end_pos=int(item_cur.get("think_end_pos", -1)),
                stratify_think_answer=not args.no_stratify_think_answer,
            )
            if not anchors_cur:
                return None
            toks_cur = torch.tensor(item_cur["token_ids"], dtype=torch.long, device=device)
            feats_cur = extractor.extract_sequence_features(toks_cur)
            return build_anchor_batch_tensors(
                token_ids=toks_cur,
                anchors=anchors_cur,
                target_prenorm=feats_cur["target_prenorm"],
                target_postnorm=feats_cur["target_postnorm"],
                paired_ckv_kpe=feats_cur["paired_ckv_kpe"],
                paired_topk_idx=feats_cur["paired_topk_idx"],
                num_slots=dfly_cfg.logit_correction_num_slots,
            )

        base_loss_kw = {
            "objective": args.objective,
            "temperature": args.temperature,
            "kl_temperature": args.kl_temperature,
            "reverse_kl_weight": args.reverse_kl_weight,
            "topk": args.topk,
            "topk_tail_bucket": not args.no_topk_tail_bucket,
            "lk_eta": args.lk_eta,
            "dpace_alpha": args.dpace_alpha,
            "e2e_tv_weight": args.e2e_tv_weight,
            "loss_blend": args.loss_blend,
            "e2e_warmup_steps": args.e2e_warmup_steps,
            "vocab_chunk": args.vocab_chunk,
            "tp_size": world_size,
            "tp_group": tp_group,
        }
        aci_sum = run_aci_three_stage_training(
            model=model,
            base_loss_kwargs=base_loss_kw,
            pack_supplier=_real_pack_supplier,
            num_items=len(dataset_items),
            grad_accum=args.grad_accum,
            anchor_chunk=args.anchor_chunk,
            mean_anchor_norm=mean_anchor_norm,
            scale_anchors_by_len=args.scale_anchors_by_len,
            stage1_epochs=args.aci_stage1_epochs,
            stage2_epochs=args.aci_stage2_epochs,
            stage3_epochs=args.aci_stage3_epochs,
            stage1_lr=args.aci_stage1_lr,
            stage2_backbone_lr=args.lr,
            stage2_min_lr=args.min_lr,
            stage2_aci_lr=args.aci_stage2_aci_lr,
            stage2_optimizer=args.optimizer,
            stage3_lr=args.aci_stage3_lr,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            muon_weight_decay=args.muon_weight_decay,
            adamw_weight_decay=args.adamw_weight_decay,
            gate12_lr_mult=args.gate12_lr_mult,
            norm_1d_lr_mult=args.norm_1d_lr_mult,
            head_lr_mult=args.head_lr_mult,
            aci_emb_loss_weight=args.aci_emb_loss_weight,
            aci_p_sub_init=args.aci_p_sub_init,
            conf_stage3_loss_weight=max(0.15, args.conf_loss_weight),
            max_steps_per_stage=args.max_steps,
            seed=args.seed,
            rank=rank,
            holdout_entries=holdout_entries,
            eval_every=args.eval_every,
            device=device,
        )
        final_val = aci_sum.get("stage3_val") or aci_sum.get("stage2_val")
        aci_meta = _build_meta(int(aci_sum["total_steps"]), final_val)
        aci_meta["aci_enabled"] = "True"
        aci_meta["aci_r"] = str(args.aci_r)
        aci_meta["aci_a"] = str(args.aci_a)
        export_dfly21_sidecar_safetensors(
            model,
            args.output,
            only_trainable=False,
            include_aci=not (args.no_embed_aci_in_override and args.aci_sidecar_out is not None),
            aci_sidecar_out=args.aci_sidecar_out,
            metadata=aci_meta,
        )
        if rank == 0:
            print(f"[done] Wave 20 DFly2.1-ACI 3-stage CPT complete ({aci_sum['total_steps']} steps) -> {args.output}", flush=True)
        return 0

    optimizer.zero_grad()
    micro_in_accum = 0
    accum_weight_sum = 0.0
    opt_step = 0
    last_eval_step = 0
    accum_log: dict[str, float] = defaultdict(float)
    t0 = time.monotonic()

    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch * 1009)
        order = list(range(len(dataset_items)))
        rng.shuffle(order)

        for idx in order:
            item = dataset_items[idx]
            if args.mode == "train-cache":
                raw_pack = torch.load(item, map_location=device, weights_only=True)
                pack = {
                    k: ([t.to(device) for t in v] if isinstance(v, list) else (v.to(device) if isinstance(v, torch.Tensor) else v))
                    for k, v in raw_pack.items()
                }
            else:
                assert extractor is not None
                eff_na = compute_effective_num_anchors(
                    item["prompt_len"],
                    len(item["token_ids"]),
                    dfly_cfg.block_size,
                    args.num_anchors,
                    scale_by_len=args.scale_anchors_by_len,
                    min_anchors=args.min_anchors,
                    ref_response_tokens=args.anchor_ref_tokens,
                )
                anchors = sample_response_anchors(
                    item["prompt_len"],
                    len(item["token_ids"]),
                    dfly_cfg.block_size,
                    eff_na,
                    rng,
                    think_end_pos=int(item.get("think_end_pos", -1)),
                    stratify_think_answer=not args.no_stratify_think_answer,
                )
                if not anchors:
                    continue
                toks = torch.tensor(item["token_ids"], dtype=torch.long, device=device)
                feats = extractor.extract_sequence_features(toks)
                pack = build_anchor_batch_tensors(
                    token_ids=toks,
                    anchors=anchors,
                    target_prenorm=feats["target_prenorm"],
                    target_postnorm=feats["target_postnorm"],
                    paired_ckv_kpe=feats["paired_ckv_kpe"],
                    paired_topk_idx=feats["paired_topk_idx"],
                    num_slots=dfly_cfg.logit_correction_num_slots,
                )

            seq_rel_w = (
                (float(pack["num_blocks"]) / max(1.0, mean_anchor_norm))
                if args.scale_anchors_by_len
                else 1.0
            )
            m = train_step_on_sequence_features(
                model,
                loss_fn,
                pack,
                anchor_chunk=args.anchor_chunk,
                grad_accum_scale=seq_rel_w / float(args.grad_accum),
                global_step=opt_step,
            )
            for k, v in m.items():
                accum_log[k] += v * seq_rel_w
            accum_weight_sum += seq_rel_w
            micro_in_accum += 1

            if micro_in_accum >= args.grad_accum:
                ost = optimizer.step()
                optimizer.zero_grad()
                opt_step += 1
                w_denom = max(1e-6, accum_weight_sum)
                micro_in_accum = 0
                accum_weight_sum = 0.0

                if rank == 0:
                    dt = time.monotonic() - t0
                    print(
                        f"[step {opt_step:04d}/{est_opt_steps:04d} ep={epoch+1}] "
                        f"loss={accum_log['loss'] / w_denom:.4f} dist={accum_log['distill_loss'] / w_denom:.4f} "
                        f"conf={accum_log['conf_bce'] / w_denom:.4f} "
                        f"serve_E[tok/step]={accum_log['serve_tok_per_step'] / w_denom:.3f} "
                        f"p0={accum_log['serve_slot0_p1'] / w_denom:.3f} "
                        f"lr={ost['lr']:.2e} gnorm={ost['grad_norm']:.3f} ({dt:.1f}s)",
                        flush=True,
                    )
                accum_log.clear()

                if holdout_entries:
                    if args.eval_every > 0 and opt_step % args.eval_every == 0:
                        _maybe_eval_and_checkpoint(opt_step, is_final=False)
                        last_eval_step = opt_step
                elif args.save_every > 0 and opt_step % args.save_every == 0:
                    _maybe_eval_and_checkpoint(opt_step, is_final=False)

                if 0 < args.max_steps <= opt_step:
                    break
        if 0 < args.max_steps <= opt_step:
            break

    if micro_in_accum > 0 and (args.max_steps <= 0 or opt_step < args.max_steps):
        optimizer.step()
        optimizer.zero_grad()
        opt_step += 1

    if opt_step != last_eval_step or not holdout_entries:
        _maybe_eval_and_checkpoint(opt_step, is_final=True)

    if rank == 0:
        if holdout_entries:
            print(
                f"[done] Best holdout step={best_val_step}/{opt_step} "
                f"serve_E[tok/step]={best_val_tok_step:.4f} (stock={stock_val_tok_step:.4f}, "
                f"delta={best_val_tok_step - stock_val_tok_step:+.4f}) -> {args.output}",
                flush=True,
            )
        else:
            print(f"[done] Exported consolidated BF16 DFly2.1 sidecar ({opt_step} steps) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_training_cli())
