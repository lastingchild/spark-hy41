# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 17 SparkSpec Phase 1: Zero-CPU-sync Multi-Topology Dynamic Bush/Star Tree
(`YTREE_STEP_STATE` `int32[64, 8]`, `1 <= C <= 4`, `2x2` Conditioned Bush, `3-Way`
Root Star, `1-Split` Root/Deep Y-Tree, `AV_MIN_DRAFTS=0` deferred packing) &
`32 B/row` TP-Local Multi-Sibling (`W <= 4`) Lossless (`KL = 0.000000`)
Verification for Tencent Hy4.1-flash (`DFly2.1` + `FlashWindowIndexer` +
`FlashCompressedIndexer` + `FlashEngram` + `AdaptiveVerification`).

Key architectural invariants:
  1. `req_states.draft_tokens[slot, 0..6]` always retains the unmodified 7-token
     linear DFly2.1 trunk; branch candidates `(a0, a1_cond, b0, deep_tok)` live
     in side GPU buffers and are packed into `input_ids[q_start + trunk_len : q_end]`
     inside `prepare_batch` AFTER `AdaptiveVerification` finalizes `q_len` (`1..8`)
     and `runner.prepare_attn` allocates distinct physical KV slots.
  2. IndexPool (`ratio = 4`) Zero-Repooling Guard: every off-trunk node `u >= trunk_len`
     at `pos_u = prefix_len + d_u` satisfies `((pos_u & 3) != 3)` (and for depth-2
     bush child `a1`, `((pos_d2 >> 2) == (pos_d1 >> 2))`), guaranteeing `0`
     off-trunk 4-token group completions, `0` stale `k_cache`, and `0` post-verify
     re-pooling across all 4 `prefix_len % 4` phases.
  3. Persistent device buffer `YTREE_STEP_STATE` (`int32[64, 8]`, `2,048 B`) is
     captured by fixed pointer inside `num_tokens <= 32` FULL decode CUDA graphs
     (`swa.py`, `indexpool_prepare.py`, `indexpool_ops.py`, `engram_ops.py`) and
     updated in-place before replay (`0` extra graph captures, `0` host syncs):
       `[req, 0]` = `ydrop` (`0` = linear, `1` = 1 off-trunk node, `2` = 2 off-trunk nodes)
       `[req, 1]` = `q_start`
       `[req, 2]` = `q_len`
       `[req, 3]` = `prefix_len`
       `[req, 4]` = `depth_pack` (`uint32`: nibble `u` = `d_u` for `u = 0..7`)
       `[req, 5]` = `parent_pack` (`uint32`: nibble `u` = `parent(u)`, `0xF` at root `0`)
       `[req, 6]` = `anc_u1` (`uint32`: nibble `k` = ancestor slot at depth `k` for `u1 = q_len - ydrop`)
       `[req, 7]` = `anc_u2` (`uint32`: nibble `k` = ancestor slot at depth `k` for `u2 = q_len - ydrop + 1`)
  4. Unified `32 B/row` (`float32[8]`) TP-local multi-sibling (`W <= 4`) packet
     exploits leaf/internal duality (masked Gumbel-Max over `V \\ {c0..c3}` equals
     unmasked bonus Gumbel-Max at leaves where `c_b = -1`) to verify up to 4
     siblings + mixed `T = 0` / `T > 0` batches with `0` full-vocab `120,832`
     RoCE AllGathers and exact `KL = 0.000000`.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    gumbel_noised_argmax,
    spec_step_seed,
    tl_rand32,
)
from vllm.models.hy_v4_flash.nvidia.sparkspec_core import (
    BlockPooledIndexAdapter,
    SparkSpecAttentionAdapter,
    SparkSpecConfig,
    SparkSpecDCSController,
    SparkSpecDCSModulation,
    SparkSpecStepStateSchema,
    UnconstrainedStandardKVAdapter,
    spark_hy41_sparkspec_dcs_decay,
    spark_hy41_sparkspec_dcs_enabled,
    spark_hy41_sparkspec_phase_gate_enabled,
    spark_hy41_sparkspec_prob_tree_enabled,
    spark_hy41_sparkspec_t5_enabled,
    spark_hy41_sparkspec_t5_max_alpha,
    spark_hy41_sparkspec_t5_max_reqs,
)

YTREE_MAX_Q: int = 8
YTREE_MAX_REQS: int = 4
YTREE_MAX_TOKENS: int = YTREE_MAX_REQS * YTREE_MAX_Q  # 32
YTREE_STATE_SLOTS: int = 64  # rows 0..3 active Y-Tree reqs; rows 4..63 zeroed sink

SPARKSPEC_MAX_REQS: int = YTREE_MAX_REQS
SPARKSPEC_MAX_TOKENS: int = YTREE_MAX_TOKENS
SPARKSPEC_MAX_SIBLINGS: int = 4
SPARKSPEC_MAX_MOVES: int = 3

TOPO_LINEAR: int = 0
TOPO_ROOT_Y: int = 1
TOPO_ROOT_STAR3: int = 2
TOPO_BUSH_2X2: int = 3
TOPO_DEEP_Y: int = 4
TOPO_BUSH_BIN2_FULL: int = 5
TOPO_BUSH_ASYM_D2: int = 6
TOPO_FORK_D0_D1: int = 7
SPARKSPEC_CAND_COLS: int = 6

_YTREE_STATE_BY_DEV: dict[int, torch.Tensor] = {}


def get_ytree_step_state(
    device: torch.device | int | str | None = None,
) -> torch.Tensor:
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    elif isinstance(device, str):
        dev = torch.device(device)
    else:
        dev = device
    if dev.type != "cuda":
        buf = _YTREE_STATE_BY_DEV.get(-1)
        if buf is None:
            buf = torch.zeros((YTREE_STATE_SLOTS, 8), dtype=torch.int32, device=dev)
            _YTREE_STATE_BY_DEV[-1] = buf
        return buf
    idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    buf = _YTREE_STATE_BY_DEV.get(idx)
    if buf is None:
        buf = torch.zeros(
            (YTREE_STATE_SLOTS, 8),
            dtype=torch.int32,
            device=torch.device("cuda", idx),
        )
        _YTREE_STATE_BY_DEV[idx] = buf
    return buf


get_sparkspec_tree_state = get_ytree_step_state


def reset_ytree_step_state(
    device: torch.device | int | str | None = None,
) -> None:
    st = get_ytree_step_state(device)
    st.zero_()


def spark_hy41_ytree_enabled() -> bool:
    return os.environ.get("SPARK_HY41_YTREE", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def spark_hy41_sparkspec_bush_enabled() -> bool:
    return os.environ.get("SPARK_HY41_SPARKSPEC_BUSH", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def spark_hy41_ytree_max_reqs() -> int:
    raw = os.environ.get(
        "SPARK_HY41_YTREE_MAX_REQS",
        os.environ.get("SPARK_HY41_SPARKSPEC_MAX_REQS", str(YTREE_MAX_REQS)),
    ).strip()
    try:
        val = int(raw)
    except ValueError:
        val = YTREE_MAX_REQS
    return max(1, min(YTREE_MAX_REQS, val))


spark_hy41_sparkspec_max_reqs = spark_hy41_ytree_max_reqs


def spark_hy41_target_local_greedy_enabled() -> bool:
    return os.environ.get("SPARK_HY41_TARGET_LOCAL_GREEDY", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def spark_hy41_target_local_stochastic_enabled() -> bool:
    return os.environ.get("SPARK_HY41_TARGET_LOCAL_STOCHASTIC", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def spark_hy41_ytree_tau_split() -> float:
    return float(os.environ.get("SPARK_HY41_YTREE_TAU_SPLIT", "0.80"))


def spark_hy41_ytree_min_alt_utility_t0() -> float:
    return float(os.environ.get("SPARK_HY41_YTREE_MIN_ALT_UTILITY_T0", "0.09"))


def spark_hy41_ytree_min_alt_utility_t1() -> float:
    return float(os.environ.get("SPARK_HY41_YTREE_MIN_ALT_UTILITY_T1", "0.105"))


def spark_hy41_ytree_temp_calib_beta() -> float:
    return float(os.environ.get("SPARK_HY41_YTREE_TEMP_BETA", "0.0"))


def spark_hy41_ytree_av_boost_scale() -> float:
    return max(0.0, float(os.environ.get("SPARK_HY41_YTREE_AV_BOOST_SCALE", "0.35")))


def sampling_params_disallow_ytree(sampling_params: Any) -> bool:
    if sampling_params is None:
        return False
    so = getattr(sampling_params, "structured_outputs", None)
    if so is not None and not so.all_constraints_none():
        return True
    if (
        getattr(sampling_params, "presence_penalty", 0.0) != 0.0
        or getattr(sampling_params, "frequency_penalty", 0.0) != 0.0
        or getattr(sampling_params, "repetition_penalty", 1.0) != 1.0
    ):
        return True
    if getattr(sampling_params, "bad_words_token_ids", None):
        return True
    if getattr(sampling_params, "thinking_token_budget", None) is not None:
        return True
    if getattr(sampling_params, "min_tokens", 0) > 0:
        return True
    if getattr(sampling_params, "logprobs", None) is not None:
        return True
    if getattr(sampling_params, "logprob_token_ids", None):
        return True
    if getattr(sampling_params, "logits_processors", None):
        return True
    return False


def sampling_params_allow_tp_local_greedy(sampling_params: Any) -> bool:
    if sampling_params is None:
        return False
    if getattr(sampling_params, "temperature", 1.0) != 0.0:
        return False
    if sampling_params_disallow_ytree(sampling_params):
        return False
    if getattr(sampling_params, "logprobs", None) is not None:
        return False
    if getattr(sampling_params, "logit_bias", None):
        return False
    if getattr(sampling_params, "allowed_token_ids", None) is not None:
        return False
    if getattr(sampling_params, "logits_processors", None):
        return False
    return True


def sampling_params_allow_tp_local_stochastic(sampling_params: Any) -> bool:
    """Return True when exact KL=0 32 B/row TP-local sharded LSE + Philox Gumbel-Max
    multi-sibling verification applies (`temperature >= 0`, `top_p == 1.0`,
    no top_k/min_p/penalties/logprobs)."""
    if sampling_params is None:
        return False
    if getattr(sampling_params, "temperature", 1.0) < 0.0:
        return False
    if getattr(sampling_params, "top_p", 1.0) < 1.0:
        return False
    if getattr(sampling_params, "top_k", -1) not in (-1, 0, None):
        return False
    if getattr(sampling_params, "min_p", 0.0) not in (0.0, None):
        return False
    if sampling_params_disallow_ytree(sampling_params):
        return False
    if getattr(sampling_params, "logprobs", None) is not None:
        return False
    if getattr(sampling_params, "logit_bias", None):
        return False
    if getattr(sampling_params, "allowed_token_ids", None) is not None:
        return False
    if getattr(sampling_params, "logits_processors", None):
        return False
    return True


def check_indexpool_zero_repool_safe(
    prefix_len: int,
    d_split: int,
    d_node: int,
    ratio: int = 4,
) -> bool:
    """Host reference of the 2-line IndexPool (ratio=4) Zero-Repooling invariant."""
    if ratio != 4:
        pos_u = prefix_len + d_node
        pos_s = prefix_len + d_split + 1
        return (pos_u % ratio) != (ratio - 1) and (pos_u // ratio) == (pos_s // ratio)
    pos_u = int(prefix_len) + int(d_node)
    pos_s = int(prefix_len) + int(d_split) + 1
    return ((pos_u & 3) != 3) and ((pos_u >> 2) == (pos_s >> 2))


@dataclass
class Hy41YTreeVerdict:
    accepted_nodes: torch.Tensor   # int32 [num_reqs, YTREE_MAX_Q]
    alt_branch_won: torch.Tensor   # int32 [num_reqs] (number of off-trunk moves 0..3)
    move_src_rel: torch.Tensor     # int32 [num_reqs, SPARKSPEC_MAX_MOVES]
    move_dst_rel: torch.Tensor     # int32 [num_reqs, SPARKSPEC_MAX_MOVES]
    prefix_lens: torch.Tensor      # int32 [num_reqs]
    is_ytree_step: bool


# =============================================================================
# 1. Multi-Topology Tree Proposal & AV Survival Calibration (`1 <= C <= 4`)
# =============================================================================


@triton.jit
def _propose_sparkspec_tree_kernel(
    draft_tokens_ptr,       # int64 [batch, draft_stride] (read-only!)
    draft_stride,
    runner_up_ptr,          # int64 [batch, ru_stride] (Top-2 id per slot 0..6)
    ru_stride,
    margins_ptr,            # float32 [batch, margin_stride] (z0 - z1 per slot 0..6)
    margin_stride,
    top3_id_ptr,            # int64 [batch] (Slot-0 3rd candidate b0, or dummy)
    top3_margin_ptr,        # float32 [batch] (Slot-0 z0 - z2, or dummy)
    alt1_id_ptr,            # int64 [batch] (a0-conditioned Slot-1 child a1, or dummy)
    alt1_margin_ptr,        # float32 [batch] (Slot-1 alt z0 - z1, or dummy)
    conf_in_ptr,            # float32 [batch, conf_in_stride] (read-only DFly conf_head)
    conf_in_stride,
    av_conf_out_ptr,        # float32 [batch, av_conf_stride] (scratch copy for AV)
    av_conf_stride,
    has_conf_head,          # int32
    idx_mapping_ptr,        # int64/int32 [num_reqs]
    next_prefix_len_ptr,    # int32 [max_reqs]
    temperature_ptr,        # float32 [max_reqs]
    req_disallow_tree_ptr,  # int32 [max_reqs]
    copy_int_state_ptr,     # int32 [max_reqs, 2] or dummy
    req_has_tree_ptr,       # int32 [max_reqs] (out)
    req_cand_tok_ptr,       # int64 [max_reqs, 4] (out: [a0, a1, b0, deep_tok])
    req_cand_util_ptr,      # float32 [max_reqs, 4] (out: [u_a0, u_a1, u_b0, u_deep])
    req_deep_split_ptr,     # int32 [max_reqs] (out: deep_d in 1..5 or -1)
    req_trunk_surv_ptr,     # float32 [max_reqs, 7] (out: S_0 .. S_6)
    logit_tau_split,        # float32
    tau_split,              # float32
    tau_util_t0,            # float32
    tau_util_t1,            # float32
    temp_beta,              # float32
    av_boost_scale,         # float32 (c0-calibrated AV survival boost scale; 0 disables)
    HAS_COPY_STATE: tl.constexpr,
    HAS_BUSH_CANDS: tl.constexpr,
    HAS_AV_OUT: tl.constexpr,
    PROB_DRAFT_ACTIVE: tl.constexpr = False,
    dcs_ema_ptr=None,
    ALLOW_PROB_TREE: tl.constexpr = False,
    ENABLE_DCS: tl.constexpr = False,
    alt1_top2_id_ptr=None,
    t5_max_alpha=0.55,
    HAS_T5_CANDS: tl.constexpr = False,
    CAND_STRIDE: tl.constexpr = 6,
):
    req = tl.program_id(0)
    state = tl.load(idx_mapping_ptr + req)

    if HAS_AV_OUT:
        t0_init = tl.load(draft_tokens_ptr + req * draft_stride + 0)
        for k in tl.static_range(0, 7):
            c_raw = tl.where(
                t0_init < 0,
                1.0,
                tl.where(
                    has_conf_head != 0,
                    tl.load(conf_in_ptr + req * conf_in_stride + k),
                    0.0,
                ),
            )
            tl.store(av_conf_out_ptr + req * av_conf_stride + k, c_raw)

    if state < 0:
        return
    if tl.load(req_disallow_tree_ptr + state) != 0:
        tl.store(req_has_tree_ptr + state, 0)
        return
    if HAS_COPY_STATE:
        if tl.load(copy_int_state_ptr + state * 2 + 1) > 0:
            tl.store(req_has_tree_ptr + state, 0)
            return

    next_prefix_len = tl.load(next_prefix_len_ptr + state)
    temp = tl.load(temperature_ptr + state).to(tl.float32)
    if PROB_DRAFT_ACTIVE and (not ALLOW_PROB_TREE):
        if temp > 0.0:
            tl.store(req_has_tree_ptr + state, 0)
            return

    if PROB_DRAFT_ACTIVE and ALLOW_PROB_TREE:
        is_prob_tree = temp > 0.0
    else:
        is_prob_tree = tl.zeros((), dtype=tl.int1)

    use_temp_cal = (temp > 0.0) & (temp_beta > 0.0)
    inv_t = tl.where(use_temp_cal, 1.0 / tl.maximum(temp, 1e-4), 1.0)
    step_mass = tl.where(use_temp_cal, 1.0 / (1.0 + temp_beta * temp), 1.0)
    tau_util = tl.where(temp <= 0.0, tau_util_t0, tau_util_t1)

    if ENABLE_DCS:
        alpha_ema = tl.clamp(tl.load(dcs_ema_ptr + state * 2 + 0), 0.0, 1.0)
        rescue_ema = tl.clamp(tl.load(dcs_ema_ptr + state * 2 + 1), 0.0, 1.0)
        dcs_high = tl.clamp((alpha_ema - 0.72) / 0.28, 0.0, 1.0)
        dcs_low = tl.clamp((0.55 - alpha_ema) / 0.35, 0.0, 1.0)
        logit_tau_split = logit_tau_split - 1.10 * dcs_high + 0.55 * dcs_low
        tau_split = 1.0 / (1.0 + tl.math.exp(-tl.clamp(logit_tau_split, -10.0, 10.0)))
        util_scale = (1.0 + 0.55 * dcs_high) * tl.maximum(
            0.65, 1.0 - 0.28 * dcs_low - 0.10 * rescue_ema
        )
        tau_util = tau_util * util_scale
        tail_scale = 1.0 - 0.18 * dcs_low
        av_boost_eff = av_boost_scale * tl.clamp(
            1.0 + 1.50 * rescue_ema - 0.65 * dcs_high - 0.45 * dcs_low,
            0.0,
            1.30,
        )
        t5_dcs_ok = alpha_ema < t5_max_alpha
    else:
        tail_scale = 1.0
        av_boost_eff = av_boost_scale
        t5_dcs_ok = tl.full((), True, dtype=tl.int1)

    m0_raw = tl.load(margins_ptr + req * margin_stride + 0)
    m1_raw = tl.load(margins_ptr + req * margin_stride + 1)
    m2_raw = tl.load(margins_ptr + req * margin_stride + 2)
    m3_raw = tl.load(margins_ptr + req * margin_stride + 3)
    m4_raw = tl.load(margins_ptr + req * margin_stride + 4)
    m5_raw = tl.load(margins_ptr + req * margin_stride + 5)
    m6_raw = tl.load(margins_ptr + req * margin_stride + 6)

    t0 = tl.load(draft_tokens_ptr + req * draft_stride + 0)
    t1 = tl.load(draft_tokens_ptr + req * draft_stride + 1)
    t2 = tl.load(draft_tokens_ptr + req * draft_stride + 2)
    t3 = tl.load(draft_tokens_ptr + req * draft_stride + 3)
    t4 = tl.load(draft_tokens_ptr + req * draft_stride + 4)
    t5 = tl.load(draft_tokens_ptr + req * draft_stride + 5)
    t6 = tl.load(draft_tokens_ptr + req * draft_stride + 6)

    e_neg_m01 = tl.math.exp(-tl.clamp(m0_raw * inv_t, -20.0, 20.0))
    a0 = tl.load(runner_up_ptr + req * ru_stride + 0)

    if HAS_BUSH_CANDS:
        b0 = tl.load(top3_id_ptr + req)
        m02_raw = tl.load(top3_margin_ptr + req)
        has_b0 = (b0 >= 0) & (b0 != t0) & (b0 != a0) & (m02_raw < 1.0e8)
        e_neg_m02 = tl.where(
            has_b0, tl.math.exp(-tl.clamp(m02_raw * inv_t, -20.0, 20.0)), 0.0
        )
        a1 = tl.load(alt1_id_ptr + req)
        m1_alt_raw = tl.load(alt1_margin_ptr + req)
        e_neg_m1_alt = tl.math.exp(-tl.clamp(m1_alt_raw * inv_t, -20.0, 20.0))
        sig_1_alt = 1.0 / (1.0 + e_neg_m1_alt)
        q1_alt = tl.where(
            a1 >= 0,
            step_mass * sig_1_alt,
            0.0,
        )
    else:
        b0 = tl.zeros((), dtype=tl.int64) - 1
        has_b0 = False
        e_neg_m02 = 0.0
        a1 = tl.zeros((), dtype=tl.int64) - 1
        m1_alt_raw = tl.full((), 1.0e9, dtype=tl.float32)
        e_neg_m1_alt = tl.zeros((), dtype=tl.float32)
        sig_1_alt = tl.full((), 1.0, dtype=tl.float32)
        q1_alt = 0.0

    denom0 = 1.0 + e_neg_m01 + e_neg_m02
    q0 = tl.where(t0 >= 0, step_mass / denom0, 0.0)
    p0_a0 = tl.where((t0 >= 0) & (a0 >= 0) & (a0 != t0), step_mass * e_neg_m01 / denom0, 0.0)
    p0_b0 = tl.where((t0 >= 0) & has_b0, step_mass * e_neg_m02 / denom0, 0.0)

    q1_lin = tl.where(t1 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m1_raw * inv_t, -20.0, 20.0))), 0.0)
    q2_lin = tl.where(t2 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m2_raw * inv_t, -20.0, 20.0))), 0.0)
    q3_lin = tl.where(t3 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m3_raw * inv_t, -20.0, 20.0))), 0.0)
    q4_lin = tl.where(t4 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m4_raw * inv_t, -20.0, 20.0))), 0.0)
    q5_lin = tl.where(t5 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m5_raw * inv_t, -20.0, 20.0))), 0.0)
    q6_lin = tl.where(t6 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m6_raw * inv_t, -20.0, 20.0))), 0.0)

    # For probabilistic Plackett-Luce trees, keep s0..s6 strictly H_{-1}-measurable
    # (independent of step-0..5 random draws C_{k,0}) so root topology selection preserves KL=0.
    q1 = tl.where(is_prob_tree, q0, q1_lin)
    q2 = tl.where(is_prob_tree, q0, q2_lin)
    q3 = tl.where(is_prob_tree, q0, q3_lin)
    q4 = tl.where(is_prob_tree, q0, q4_lin)
    q5 = tl.where(is_prob_tree, q0, q5_lin)
    q6 = tl.where(is_prob_tree, q0, q6_lin)

    s0 = q0
    s1 = s0 * q1
    s2 = s1 * q2
    s3 = s2 * q3
    s4 = s3 * (q4 * tail_scale)
    s5 = s4 * (q5 * tail_scale)
    s6 = s5 * (q6 * tail_scale)

    ts_base = req_trunk_surv_ptr + state * 7
    tl.store(ts_base + 0, s0)
    tl.store(ts_base + 1, s1)
    tl.store(ts_base + 2, s2)
    tl.store(ts_base + 3, s3)
    tl.store(ts_base + 4, s4)
    tl.store(ts_base + 5, s5)
    tl.store(ts_base + 6, s6)

    pos_d1 = next_prefix_len + 1
    pos_d2 = next_prefix_len + 2
    root_split_gate = tl.where(use_temp_cal, q0 < tau_split, m0_raw < logit_tau_split)
    root_pool_d1_ok = (pos_d1 & 3) != 3
    root_pool_d2_ok = root_pool_d1_ok & ((pos_d2 & 3) != 3) & ((pos_d2 >> 2) == (pos_d1 >> 2))

    u_a0 = tl.where(
        root_pool_d1_ok & root_split_gate & (p0_a0 >= tau_util),
        p0_a0,
        0.0,
    )
    u_a1 = tl.where(
        HAS_BUSH_CANDS & root_pool_d2_ok & (u_a0 > 0.0) & (a1 >= 0) & ((u_a0 * q1_alt) >= 0.75 * tau_util),
        u_a0 * q1_alt,
        0.0,
    )
    u_b0 = tl.where(
        HAS_BUSH_CANDS & root_pool_d1_ok & (u_a0 > 0.0) & has_b0 & (p0_b0 >= tau_util),
        p0_b0,
        0.0,
    )

    e_neg_m11 = tl.math.exp(-tl.clamp(m1_raw * inv_t, -20.0, 20.0))
    if HAS_T5_CANDS:
        zero_t5 = tl.zeros((), dtype=tl.float32)
        d1_alt = tl.load(runner_up_ptr + req * ru_stride + 1)
        sig_1 = (1.0 / (1.0 + e_neg_m11)).to(tl.float32)
        has_d1_alt = (t1 >= 0) & (d1_alt >= 0) & (d1_alt != t1) & (m1_raw < 1.0e8)
        p2_d1 = tl.where(has_d1_alt, (step_mass * (1.0 - sig_1)).to(tl.float32), zero_t5).to(tl.float32)
        d1_split_gate = tl.where(use_temp_cal, (step_mass * sig_1) < tau_split, m1_raw < logit_tau_split)
        u_d1_alt = tl.where(
            t5_dcs_ok
            & root_pool_d2_ok
            & (u_a0 > 0.0)
            & d1_split_gate
            & has_d1_alt
            & ((s0 * p2_d1) >= 0.75 * tau_util),
            (s0 * p2_d1).to(tl.float32),
            zero_t5,
        ).to(tl.float32)
        a1_alt = tl.load(alt1_top2_id_ptr + req)
        has_a1_alt = (a1 >= 0) & (a1_alt >= 0) & (a1_alt != a1) & (m1_alt_raw < 1.0e8)
        p2_a1 = tl.where(has_a1_alt, (step_mass * (1.0 - sig_1_alt)).to(tl.float32), zero_t5).to(tl.float32)
        a1_split_gate = tl.where(use_temp_cal, q1_alt < tau_split, m1_alt_raw < logit_tau_split)
        u_a1_alt = tl.where(
            t5_dcs_ok
            & root_pool_d2_ok
            & (u_a1 > 0.0)
            & a1_split_gate
            & has_a1_alt
            & ((u_a0 * p2_a1) >= 0.65 * tau_util),
            (u_a0 * p2_a1).to(tl.float32),
            zero_t5,
        ).to(tl.float32)
    else:
        d1_alt = tl.zeros((), dtype=tl.int64) - 1
        u_d1_alt = tl.zeros((), dtype=tl.float32)
        a1_alt = tl.zeros((), dtype=tl.int64) - 1
        u_a1_alt = tl.zeros((), dtype=tl.float32)

    deep_d = -1
    u_deep = 0.0
    deep_tok = tl.zeros((), dtype=tl.int64) - 1
    for d in tl.static_range(1, 6):
        tok_d = tl.load(draft_tokens_ptr + req * draft_stride + d)
        ru_d = tl.load(runner_up_ptr + req * ru_stride + d)
        md_raw = tl.load(margins_ptr + req * margin_stride + d)
        sig_d = 1.0 / (1.0 + tl.math.exp(-tl.clamp(md_raw * inv_t, -20.0, 20.0)))
        p1_d = step_mass * sig_d
        p2_d = step_mass * (1.0 - sig_d)
        s_prev = tl.where(
            d == 1, s0, tl.where(d == 2, s1, tl.where(d == 3, s2, tl.where(d == 4, s3, s4)))
        )
        ud = s_prev * p2_d
        pool_ok = ((next_prefix_len + d + 1) & 3) != 3
        split_ok = tl.where(use_temp_cal, p1_d < tau_split, md_raw < logit_tau_split)
        deep_floor = tl.where(
            HAS_T5_CANDS & t5_dcs_ok & (d == 1) & (~root_pool_d1_ok),
            0.75 * tau_util,
            tau_util,
        )
        cand_ok = (
            (~is_prob_tree)
            & pool_ok
            & split_ok
            & (tok_d >= 0)
            & (ru_d >= 0)
            & (ru_d != tok_d)
            & (ud >= deep_floor)
            & (ud > u_deep)
        )
        deep_d = tl.where(cand_ok, d, deep_d)
        u_deep = tl.where(cand_ok, ud, u_deep)
        deep_tok = tl.where(cand_ok, ru_d, deep_tok)

    any_cand = (u_a0 > s6) | (u_deep > s6)
    if not any_cand:
        tl.store(req_has_tree_ptr + state, 0)
        return

    c_base = req_cand_tok_ptr + state * CAND_STRIDE
    u_base = req_cand_util_ptr + state * CAND_STRIDE
    tl.store(c_base + 0, tl.where(u_a0 > 0.0, a0, -1))
    tl.store(c_base + 1, tl.where(u_a1 > 0.0, a1, -1))
    tl.store(c_base + 2, tl.where(u_b0 > 0.0, b0, -1))
    tl.store(c_base + 3, tl.where(u_deep > 0.0, deep_tok, -1))
    if CAND_STRIDE >= 6:
        tl.store(c_base + 4, tl.where(u_d1_alt > 0.0, d1_alt, -1))
        tl.store(c_base + 5, tl.where(u_a1_alt > 0.0, a1_alt, -1))

    tl.store(u_base + 0, u_a0)
    tl.store(u_base + 1, u_a1)
    tl.store(u_base + 2, u_b0)
    tl.store(u_base + 3, u_deep)
    if CAND_STRIDE >= 6:
        tl.store(u_base + 4, u_d1_alt)
        tl.store(u_base + 5, u_a1_alt)
    tl.store(req_deep_split_ptr + state, deep_d)
    tl.store(req_has_tree_ptr + state, tl.where(is_prob_tree, 2, 1))

    if HAS_AV_OUT and ((has_conf_head != 0) & (av_boost_eff > 0.0)):
        c0 = tl.load(conf_in_ptr + req * conf_in_stride + 0)
        c1 = tl.load(conf_in_ptr + req * conf_in_stride + 1)
        c2 = tl.load(conf_in_ptr + req * conf_in_stride + 2)
        c3 = tl.load(conf_in_ptr + req * conf_in_stride + 3)
        c4 = tl.load(conf_in_ptr + req * conf_in_stride + 4)
        c5 = tl.load(conf_in_ptr + req * conf_in_stride + 5)
        c6 = tl.load(conf_in_ptr + req * conf_in_stride + 6)
        g0 = tl.minimum(tl.maximum(c0, 0.0), 1.0)
        c1_c = tl.minimum(tl.maximum(c1, 0.0), 1.0)
        g1 = g0 * c1_c
        g2 = g1 * tl.minimum(tl.maximum(c2, 0.0), 1.0)
        g3 = g2 * tl.minimum(tl.maximum(c3, 0.0), 1.0)
        g4 = g3 * tl.minimum(tl.maximum(c4, 0.0), 1.0)
        g5 = g4 * tl.minimum(tl.maximum(c5, 0.0), 1.0)
        g6 = g5 * tl.minimum(tl.maximum(c6, 0.0), 1.0)

        # Anchor alt-branch marginal gain to calibrated confidence_head g0 = P(target accepts d0)
        # and conserve total mass <= 1.0 so flat-entropy prose (low g0) does not over-inflate AV q_len.
        rem0 = tl.maximum(1.0 - g0, 0.0)
        raw_a0 = tl.where(u_a0 > 0.0, g0 * e_neg_m01, 0.0)
        raw_b0 = tl.where(u_b0 > 0.0, g0 * e_neg_m02, 0.0)
        raw_sum0 = raw_a0 + raw_b0
        cap_scale = tl.where(raw_sum0 > rem0, rem0 / tl.maximum(raw_sum0, 1e-6), 1.0)
        cal_a0 = raw_a0 * cap_scale
        cal_b0 = raw_b0 * cap_scale
        cal_a1 = tl.where((~is_prob_tree) & (u_a1 > 0.0), cal_a0 * c1_c, 0.0)
        cal_deep = tl.where(
            u_deep > 0.0,
            tl.minimum(rem0, u_deep * g0 / tl.maximum(q0, 1e-4)),
            0.0,
        )
        best_b1 = av_boost_eff * tl.minimum(g0, tl.maximum(cal_a0, cal_deep))
        best_b2 = av_boost_eff * tl.minimum(g0, tl.maximum(cal_a1, cal_b0))

        ins1 = best_b1
        n1 = tl.maximum(g1, ins1)
        ins1 = tl.minimum(g1, ins1)
        n2 = tl.maximum(g2, ins1)
        ins1 = tl.minimum(g2, ins1)
        n3 = tl.maximum(g3, ins1)
        ins1 = tl.minimum(g3, ins1)
        n4 = tl.maximum(g4, ins1)
        ins1 = tl.minimum(g4, ins1)
        n5 = tl.maximum(g5, ins1)
        ins1 = tl.minimum(g5, ins1)
        n6 = tl.maximum(g6, ins1)
        g1, g2, g3, g4, g5, g6 = n1, n2, n3, n4, n5, n6

        ins2 = best_b2
        n1 = tl.maximum(g1, ins2)
        ins2 = tl.minimum(g1, ins2)
        n2 = tl.maximum(g2, ins2)
        ins2 = tl.minimum(g2, ins2)
        n3 = tl.maximum(g3, ins2)
        ins2 = tl.minimum(g3, ins2)
        n4 = tl.maximum(g4, ins2)
        ins2 = tl.minimum(g4, ins2)
        n5 = tl.maximum(g5, ins2)
        ins2 = tl.minimum(g5, ins2)
        n6 = tl.maximum(g6, ins2)
        g1, g2, g3, g4, g5, g6 = n1, n2, n3, n4, n5, n6

        if HAS_T5_CANDS:
            zero_f = tl.zeros((), dtype=tl.float32)
            rem_d0 = tl.maximum(g0 - (g0 * c1_c), zero_f)
            cal_d1_alt = tl.where(
                (~is_prob_tree) & (u_d1_alt > 0.0),
                tl.minimum(rem_d0, (g0 * c1_c) * e_neg_m11),
                zero_f,
            ).to(tl.float32)
            rem_a0 = tl.maximum(cal_a0 - cal_a1, zero_f)
            cal_a1_alt = tl.where(
                (~is_prob_tree) & (u_a1_alt > 0.0),
                tl.minimum(rem_a0, cal_a1 * e_neg_m1_alt),
                zero_f,
            ).to(tl.float32)
            ins3 = (av_boost_eff * tl.minimum(g0, cal_d1_alt)).to(tl.float32)
            n1 = tl.maximum(g1, ins3)
            ins3 = tl.minimum(g1, ins3)
            n2 = tl.maximum(g2, ins3)
            ins3 = tl.minimum(g2, ins3)
            n3 = tl.maximum(g3, ins3)
            ins3 = tl.minimum(g3, ins3)
            n4 = tl.maximum(g4, ins3)
            ins3 = tl.minimum(g4, ins3)
            n5 = tl.maximum(g5, ins3)
            ins3 = tl.minimum(g5, ins3)
            n6 = tl.maximum(g6, ins3)
            g1, g2, g3, g4, g5, g6 = n1, n2, n3, n4, n5, n6

            ins4 = (av_boost_eff * tl.minimum(g0, cal_a1_alt)).to(tl.float32)
            n1 = tl.maximum(g1, ins4)
            ins4 = tl.minimum(g1, ins4)
            n2 = tl.maximum(g2, ins4)
            ins4 = tl.minimum(g2, ins4)
            n3 = tl.maximum(g3, ins4)
            ins4 = tl.minimum(g3, ins4)
            n4 = tl.maximum(g4, ins4)
            ins4 = tl.minimum(g4, ins4)
            n5 = tl.maximum(g5, ins4)
            ins4 = tl.minimum(g5, ins4)
            n6 = tl.maximum(g6, ins4)
            g1, g2, g3, g4, g5, g6 = n1, n2, n3, n4, n5, n6

        ec0 = g0
        ec1 = tl.where(g0 > 1e-6, tl.minimum(1.0, g1 / tl.maximum(g0, 1e-6)), 0.0)
        ec2 = tl.where(g1 > 1e-6, tl.minimum(1.0, g2 / tl.maximum(g1, 1e-6)), 0.0)
        ec3 = tl.where(g2 > 1e-6, tl.minimum(1.0, g3 / tl.maximum(g2, 1e-6)), 0.0)
        ec4 = tl.where(g3 > 1e-6, tl.minimum(1.0, g4 / tl.maximum(g3, 1e-6)), 0.0)
        ec5 = tl.where(g4 > 1e-6, tl.minimum(1.0, g5 / tl.maximum(g4, 1e-6)), 0.0)
        ec6 = tl.where(g5 > 1e-6, tl.minimum(1.0, g6 / tl.maximum(g5, 1e-6)), 0.0)
        tl.store(av_conf_out_ptr + req * av_conf_stride + 0, ec0)
        tl.store(av_conf_out_ptr + req * av_conf_stride + 1, ec1)
        tl.store(av_conf_out_ptr + req * av_conf_stride + 2, ec2)
        tl.store(av_conf_out_ptr + req * av_conf_stride + 3, ec3)
        tl.store(av_conf_out_ptr + req * av_conf_stride + 4, ec4)
        tl.store(av_conf_out_ptr + req * av_conf_stride + 5, ec5)
        tl.store(av_conf_out_ptr + req * av_conf_stride + 6, ec6)


# =============================================================================
# 2. Deferred Multi-Topology Batch Packing (`int32[64, 8]` `YTREE_STEP_STATE`)
# =============================================================================


@triton.jit
def _trunk_prefix_sum(s0, s1, s2, s3, s4, s5, s6, count):
    return (
        tl.where(count > 0, s0, 0.0)
        + tl.where(count > 1, s1, 0.0)
        + tl.where(count > 2, s2, 0.0)
        + tl.where(count > 3, s3, 0.0)
        + tl.where(count > 4, s4, 0.0)
        + tl.where(count > 5, s5, 0.0)
        + tl.where(count > 6, s6, 0.0)
    )


@triton.jit
def _prepare_sparkspec_batch_kernel(
    step_state_ptr,         # int32 [64, 8] (out; rows 0..3 written)
    topo_out_ptr,           # int32 [4] (out: chosen topology code 0..4 per req)
    positions_ptr,          # int64 [num_tokens_padded] (in/out)
    input_ids_ptr,          # int32 [num_tokens_padded] (in/out)
    query_start_loc_ptr,    # int32 [num_reqs + 1]
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    idx_mapping_ptr,        # int64/int32 [num_reqs]
    prefill_len_ptr,        # int32 [max_reqs]
    req_disallow_tree_ptr,  # int32 [max_reqs]
    req_has_tree_ptr,       # int32 [max_reqs] (consumed -> 0)
    req_cand_tok_ptr,       # int64 [max_reqs, 4]
    req_cand_util_ptr,      # float32 [max_reqs, 4]
    req_deep_split_ptr,     # int32 [max_reqs]
    req_trunk_surv_ptr,     # float32 [max_reqs, 7]
    child_tok_ptr,          # int32 [max_logits, 4] (out)
    child_row_ptr,          # int32 [max_logits, 4] (out)
    child_stride0,
    prefix_lens_ptr,        # int32 [max_reqs] (out)
    num_reqs,
    force_linear,           # int32
    ALLOW_BUSH: tl.constexpr,
    MAX_Q: tl.constexpr,    # 8
    dcs_ema_ptr=None,
    ENABLE_DCS: tl.constexpr = False,
    ALLOW_T5: tl.constexpr = False,
    t5_max_alpha=0.55,
    CAND_STRIDE: tl.constexpr = 6,
):
    req = tl.program_id(0)
    st_base = step_state_ptr + req * 8
    if req >= num_reqs:
        for k in tl.static_range(0, 8):
            tl.store(st_base + k, 0)
        tl.store(topo_out_ptr + req, 0)
        return

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    q_len = q_end - q_start
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    l_len = l_end - l_start

    state = tl.load(idx_mapping_ptr + req)
    computed = tl.load(positions_ptr + q_start).to(tl.int32)
    prefill = tl.load(prefill_len_ptr + state)
    tl.store(prefix_lens_ptr + req, computed)

    has_tree = tl.load(req_has_tree_ptr + state)
    tl.store(req_has_tree_ptr + state, 0)

    disallowed = (
        (force_linear != 0)
        | (req >= 4)
        | (tl.load(req_disallow_tree_ptr + state) != 0)
    )
    is_pure_decode = (
        (computed >= prefill)
        & (q_len == l_len)
        & (q_len >= 2)
        & (q_len <= MAX_Q)
    )

    for k in tl.static_range(0, 8):
        tl.store(st_base + k, 0)
    tl.store(topo_out_ptr + req, 0)

    c_base = req_cand_tok_ptr + state * CAND_STRIDE
    u_base = req_cand_util_ptr + state * CAND_STRIDE
    a0 = tl.load(c_base + 0).to(tl.int32)
    a1 = tl.load(c_base + 1).to(tl.int32)
    b0 = tl.load(c_base + 2).to(tl.int32)
    deep_tok = tl.load(c_base + 3).to(tl.int32)
    if ALLOW_T5 and (CAND_STRIDE >= 6):
        d1_alt = tl.load(c_base + 4).to(tl.int32)
        a1_alt = tl.load(c_base + 5).to(tl.int32)
    else:
        d1_alt = tl.zeros((), dtype=tl.int32) - 1
        a1_alt = tl.zeros((), dtype=tl.int32) - 1

    u_a0 = tl.load(u_base + 0)
    u_a1 = tl.load(u_base + 1)
    u_b0 = tl.load(u_base + 2)
    u_deep = tl.load(u_base + 3)
    if ALLOW_T5 and (CAND_STRIDE >= 6):
        u_d1_alt = tl.load(u_base + 4)
        u_a1_alt = tl.load(u_base + 5)
    else:
        u_d1_alt = tl.zeros((), dtype=tl.float32)
        u_a1_alt = tl.zeros((), dtype=tl.float32)
    deep_d = tl.load(req_deep_split_ptr + state)

    ts_base = req_trunk_surv_ptr + state * 7
    s0 = tl.load(ts_base + 0)
    s1 = tl.load(ts_base + 1)
    s2 = tl.load(ts_base + 2)
    s3 = tl.load(ts_base + 3)
    s4 = tl.load(ts_base + 4)
    s5 = tl.load(ts_base + 5)
    s6 = tl.load(ts_base + 6)

    can_eval = (~disallowed) & (has_tree != 0) & is_pure_decode & (q_len >= 3)
    safe_d0_idx = q_start + tl.minimum(1, tl.maximum(q_len - 1, 0))
    d0_tok = tl.load(input_ids_ptr + safe_d0_idx)

    pos_d1 = computed + 1
    pos_d2 = computed + 2
    pool_d1_ok = (pos_d1 & 3) != 3
    pool_d2_ok = pool_d1_ok & ((pos_d2 & 3) != 3) & ((pos_d2 >> 2) == (pos_d1 >> 2))

    e0 = _trunk_prefix_sum(s0, s1, s2, s3, s4, s5, s6, q_len - 1)

    ok_t1 = can_eval & pool_d1_ok & (a0 >= 0) & (a0 != d0_tok) & (u_a0 > 0.0)
    e1 = tl.where(
        ok_t1,
        _trunk_prefix_sum(s0, s1, s2, s3, s4, s5, s6, q_len - 2) + u_a0,
        -1.0,
    )

    ok_t2 = (
        ALLOW_BUSH
        & ok_t1
        & (q_len >= 4)
        & (b0 >= 0)
        & (b0 != d0_tok)
        & (b0 != a0)
        & (u_b0 > 0.0)
    )
    e2 = tl.where(
        ok_t2,
        _trunk_prefix_sum(s0, s1, s2, s3, s4, s5, s6, q_len - 3) + u_a0 + u_b0,
        -1.0,
    )

    ok_t3 = ALLOW_BUSH & ok_t1 & pool_d2_ok & (q_len >= 4) & (a1 >= 0) & (u_a1 > 0.0)
    e3 = tl.where(
        ok_t3,
        _trunk_prefix_sum(s0, s1, s2, s3, s4, s5, s6, q_len - 3) + u_a0 + u_a1,
        -1.0,
    )

    safe_deep_prim_idx = q_start + tl.minimum(tl.maximum(deep_d + 1, 0), tl.maximum(q_len - 1, 0))
    deep_prim_tok = tl.load(input_ids_ptr + safe_deep_prim_idx)
    deep_pos = computed + deep_d + 1
    ok_t4 = (
        can_eval
        & (deep_d >= 1)
        & (deep_d < q_len - 2)
        & ((deep_pos & 3) != 3)
        & (deep_tok >= 0)
        & (deep_tok != deep_prim_tok)
        & (u_deep > 0.0)
    )
    e4 = tl.where(
        ok_t4,
        _trunk_prefix_sum(s0, s1, s2, s3, s4, s5, s6, q_len - 2) + u_deep,
        -1.0,
    )

    if ENABLE_DCS:
        a_ema = tl.clamp(tl.load(dcs_ema_ptr + state * 2 + 0, mask=can_eval, other=0.65), 0.0, 1.0)
        dcs_h = tl.clamp((a_ema - 0.72) / 0.28, 0.0, 1.0)
        two_alt_hurdle = 1.0e-4 + 0.14 * dcs_h
        t5_alpha_ok = a_ema < t5_max_alpha
    else:
        two_alt_hurdle = 1.0e-4
        t5_alpha_ok = tl.full((), True, dtype=tl.int1)

    safe_d1_idx = q_start + tl.minimum(2, tl.maximum(q_len - 1, 0))
    d1_tok = tl.load(input_ids_ptr + safe_d1_idx)
    ok_d1_alt = (
        ALLOW_BUSH
        & ALLOW_T5
        & t5_alpha_ok
        & ok_t1
        & pool_d2_ok
        & (d1_alt >= 0)
        & (d1_alt != d1_tok)
        & (u_d1_alt > 0.0)
    )
    ok_t7 = ok_d1_alt & (q_len >= 5)
    e7 = tl.where(
        ok_t7,
        _trunk_prefix_sum(s0, s1, s2, s3, s4, s5, s6, q_len - 3) + u_a0 + u_d1_alt,
        -1.0,
    )
    ok_t6 = ok_t3 & ok_d1_alt & (q_len >= 6)
    e6 = tl.where(
        ok_t6,
        _trunk_prefix_sum(s0, s1, s2, s3, s4, s5, s6, q_len - 4) + u_a0 + u_a1 + u_d1_alt,
        -1.0,
    )
    ok_t5 = ok_t6 & (q_len >= 7) & (a1_alt >= 0) & (a1_alt != a1) & (u_a1_alt > 0.0)
    e5 = tl.where(
        ok_t5,
        _trunk_prefix_sum(s0, s1, s2, s3, s4, s5, s6, q_len - 5) + u_a0 + u_a1 + u_d1_alt + u_a1_alt,
        -1.0,
    )

    best_topo = tl.zeros((), dtype=tl.int32)
    best_e = e0 + 1.0e-4
    take1 = e1 > best_e
    best_topo = tl.where(take1, 1, best_topo)
    best_e = tl.where(take1, e1, best_e)

    take4 = e4 > best_e
    best_topo = tl.where(take4, 4, best_topo)
    best_e = tl.where(take4, e4, best_e)

    one_alt_best = best_e
    hurdle_2 = tl.maximum(e0 + two_alt_hurdle, one_alt_best + (two_alt_hurdle - 1.0e-4))
    take2 = (e2 > best_e) & (e2 > hurdle_2)
    best_topo = tl.where(take2, 2, best_topo)
    best_e = tl.where(take2, e2, best_e)

    is_prob_tr = has_tree == 2
    root_multi_ok = take1 | take2
    raw_take3 = ok_t3 & (e3 >= best_e - 1.0e-6) & (e3 > hurdle_2)
    # On probabilistic Plackett-Luce trees, (C_{0,0}, C_{0,1})-conditioned topologies
    # (T3, T7, T6, T5) may only upgrade an already-selected multi-sibling root (T1 or T2),
    # never T0 (W_0=1), keeping W_0=1 vs W_0>=2 strictly H_{-1}-measurable (exact KL=0).
    take3 = tl.where(is_prob_tr, root_multi_ok & raw_take3, raw_take3)
    best_topo = tl.where(take3, 3, best_topo)
    best_e = tl.where(take3, e3, best_e)

    raw_take7 = ok_t7 & (e7 > best_e) & (e7 > hurdle_2)
    take7 = tl.where(is_prob_tr, root_multi_ok & raw_take7, raw_take7)
    best_topo = tl.where(take7, 7, best_topo)
    best_e = tl.where(take7, e7, best_e)

    raw_take6 = ok_t6 & (e6 > best_e + 1.0e-4) & (e6 > hurdle_2)
    take6 = tl.where(is_prob_tr, root_multi_ok & raw_take6, raw_take6)
    best_topo = tl.where(take6, 6, best_topo)
    best_e = tl.where(take6, e6, best_e)

    raw_take5 = ok_t5 & (e5 > best_e + 1.0e-4) & (e5 > hurdle_2)
    take5 = tl.where(is_prob_tr, root_multi_ok & raw_take5, raw_take5)
    best_topo = tl.where(take5, 5, best_topo)
    best_e = tl.where(take5, e5, best_e)

    use_tree = best_topo != 0
    n_alt = tl.where(
        best_topo == 5,
        4,
        tl.where(
            best_topo == 6,
            3,
            tl.where(
                (best_topo == 2) | (best_topo == 3) | (best_topo == 7),
                2,
                tl.where(use_tree, 1, 0),
            ),
        ),
    )
    trunk_len = q_len - n_alt
    u1 = trunk_len
    u2 = trunk_len + 1
    u3 = trunk_len + 2
    u4 = trunk_len + 3

    for u in tl.static_range(0, MAX_Q):
        in_l = u < l_len
        row_g = l_start + u
        for b in tl.static_range(0, 4):
            tl.store(child_tok_ptr + row_g * child_stride0 + b, -1, mask=in_l)
            tl.store(child_row_ptr + row_g * child_stride0 + b, -1, mask=in_l)

    if use_tree:
        tok_u1 = tl.where(best_topo == 4, deep_tok, a0)
        dep_u1 = tl.where(best_topo == 4, deep_d + 1, 1)
        tl.store(input_ids_ptr + q_start + u1, tok_u1)
        tl.store(positions_ptr + q_start + u1, (computed + dep_u1).to(tl.int64))
        if n_alt >= 2:
            tok_u2 = tl.where(best_topo == 2, b0, tl.where(best_topo == 7, d1_alt, a1))
            dep_u2 = tl.where(best_topo == 2, 1, 2)
            tl.store(input_ids_ptr + q_start + u2, tok_u2)
            tl.store(positions_ptr + q_start + u2, (computed + dep_u2).to(tl.int64))
        if n_alt >= 3:
            tl.store(input_ids_ptr + q_start + u3, d1_alt)
            tl.store(positions_ptr + q_start + u3, (computed + 2).to(tl.int64))
        if n_alt >= 4:
            tl.store(input_ids_ptr + q_start + u4, a1_alt)
            tl.store(positions_ptr + q_start + u4, (computed + 2).to(tl.int64))

    for u in tl.static_range(0, MAX_Q - 1):
        has_p = is_pure_decode & (u + 1 < trunk_len) & (u < l_len)
        safe_nxt = q_start + tl.minimum(u + 1, tl.maximum(q_len - 1, 0))
        ptok = tl.load(input_ids_ptr + safe_nxt, mask=has_p, other=-1)
        tl.store(child_tok_ptr + (l_start + u) * child_stride0 + 0, ptok, mask=has_p)
        tl.store(child_row_ptr + (l_start + u) * child_stride0 + 0, u + 1, mask=has_p)

    if use_tree:
        if best_topo == 4:
            tl.store(child_tok_ptr + (l_start + deep_d) * child_stride0 + 1, deep_tok)
            tl.store(child_row_ptr + (l_start + deep_d) * child_stride0 + 1, u1)
        else:
            tl.store(child_tok_ptr + (l_start + 0) * child_stride0 + 1, a0)
            tl.store(child_row_ptr + (l_start + 0) * child_stride0 + 1, u1)
            if best_topo == 2:
                tl.store(child_tok_ptr + (l_start + 0) * child_stride0 + 2, b0)
                tl.store(child_row_ptr + (l_start + 0) * child_stride0 + 2, u2)
            elif best_topo == 7:
                tl.store(child_tok_ptr + (l_start + 1) * child_stride0 + 1, d1_alt)
                tl.store(child_row_ptr + (l_start + 1) * child_stride0 + 1, u2)
            elif (best_topo == 3) | (best_topo == 6) | (best_topo == 5):
                tl.store(child_tok_ptr + (l_start + u1) * child_stride0 + 0, a1)
                tl.store(child_row_ptr + (l_start + u1) * child_stride0 + 0, u2)
                if (best_topo == 6) | (best_topo == 5):
                    tl.store(child_tok_ptr + (l_start + 1) * child_stride0 + 1, d1_alt)
                    tl.store(child_row_ptr + (l_start + 1) * child_stride0 + 1, u3)
                if best_topo == 5:
                    tl.store(child_tok_ptr + (l_start + u1) * child_stride0 + 1, a1_alt)
                    tl.store(child_row_ptr + (l_start + u1) * child_stride0 + 1, u4)

        id_chain = tl.full((), 0x76543210, dtype=tl.uint32)
        one_u32 = tl.full((), 1, dtype=tl.uint32)
        depth_pack = tl.zeros((), dtype=tl.uint32)
        parent_pack = tl.zeros((), dtype=tl.uint32)
        for u in tl.static_range(0, MAX_Q):
            in_q = u < q_len
            is_u1 = (u == u1) & (n_alt >= 1)
            is_u2 = (u == u2) & (n_alt >= 2)
            is_u3 = (u == u3) & (n_alt >= 3)
            is_u4 = (u == u4) & (n_alt >= 4)
            d_u = tl.where(
                is_u1,
                tl.where(best_topo == 4, deep_d + 1, 1),
                tl.where(
                    is_u2,
                    tl.where(best_topo == 2, 1, 2),
                    tl.where(is_u3 | is_u4, 2, u),
                ),
            )
            p_u = tl.where(
                u == 0,
                15,
                tl.where(
                    is_u1,
                    tl.where(best_topo == 4, deep_d, 0),
                    tl.where(
                        is_u2,
                        tl.where(best_topo == 2, 0, tl.where(best_topo == 7, 1, u1)),
                        tl.where(is_u3, 1, tl.where(is_u4, u1, u - 1)),
                    ),
                ),
            )
            d_u_c = tl.where(in_q, d_u, 0).to(tl.uint32)
            p_u_c = tl.where(in_q, p_u, 15).to(tl.uint32)
            shift4 = tl.full((), 4 * u, dtype=tl.uint32)
            depth_pack = depth_pack | ((d_u_c & 0xF) << shift4)
            parent_pack = parent_pack | ((p_u_c & 0xF) << shift4)

        deep_shift = (4 * tl.minimum(tl.maximum(deep_d + 1, 1), 7)).to(tl.uint32)
        deep_mask = (one_u32 << deep_shift) - one_u32
        anc_deep = (id_chain & deep_mask) | ((u1.to(tl.uint32) & 0xF) << deep_shift)
        anc_root1 = (u1.to(tl.uint32) & 0xF) << 4
        anc_root2 = (u2.to(tl.uint32) & 0xF) << 4
        anc_bush2 = ((u2.to(tl.uint32) & 0xF) << 8) | ((u1.to(tl.uint32) & 0xF) << 4)
        anc_fork2 = ((u2.to(tl.uint32) & 0xF) << 8) | (one_u32 << 4)

        anc_u1 = tl.where(best_topo == 4, anc_deep, anc_root1)
        anc_u2 = tl.where(
            best_topo == 2,
            anc_root2,
            tl.where(
                best_topo == 7,
                anc_fork2,
                tl.where(
                    (best_topo == 3) | (best_topo == 6) | (best_topo == 5),
                    anc_bush2,
                    tl.zeros((), dtype=tl.uint32),
                ),
            ),
        )

        tl.store(st_base + 0, n_alt)
        tl.store(st_base + 1, q_start)
        tl.store(st_base + 2, q_len)
        tl.store(st_base + 3, computed)
        tl.store(st_base + 4, depth_pack.to(tl.int32))
        tl.store(st_base + 5, parent_pack.to(tl.int32))
        tl.store(st_base + 6, anc_u1.to(tl.int32))
        tl.store(st_base + 7, anc_u2.to(tl.int32))
        tl.store(topo_out_ptr + req, best_topo)


# =============================================================================
# 3. 16 B/row Greedy & 32 B/row Stochastic Multi-Sibling (`W <= 4`) Verifiers
# =============================================================================


@triton.jit
def _pair_row_first_argmax(
    pairs_ptr,
    row_idx,
    pairs_stride,
    valid,
    PAIR_WIDTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
):
    base = pairs_ptr + tl.cast(row_idx, tl.int64) * pairs_stride
    best_v = tl.load(base + 0, mask=valid, other=0.0)
    best_i = tl.load(base + 1, mask=valid, other=0.0).to(tl.int32)
    for r in tl.static_range(1, TP_SIZE):
        v_r = tl.load(base + r * PAIR_WIDTH + 0, mask=valid, other=0.0)
        i_r = tl.load(base + r * PAIR_WIDTH + 1, mask=valid, other=0.0).to(tl.int32)
        a_nan = best_v != best_v
        b_nan = v_r != v_r
        keep = (
            (~a_nan)
            & (b_nan | (best_v > v_r) | ((best_v == v_r) & (best_i < i_r)))
        ) | (a_nan & b_nan & (best_i < i_r))
        best_v = tl.where(keep, best_v, v_r)
        best_i = tl.where(keep, best_i, i_r)
    return best_i.to(tl.int64)


@triton.jit
def _greedy_multisib_tp_local_verify_kernel(
    sampled_ptr,            # int64 [num_reqs, sampled_stride]
    sampled_stride,
    num_sampled_ptr,        # int32 [num_reqs]
    accepted_nodes_ptr,     # int32 [num_reqs, nodes_stride]
    nodes_stride,
    off_trunk_moves_ptr,    # int32 [num_reqs]
    move_src_ptr,           # int32 [num_reqs, 3]
    move_dst_ptr,           # int32 [num_reqs, 3]
    pairs_ptr,              # float32 [total_logits, PAIR_WIDTH * TP_SIZE]
    pairs_stride,
    input_ids_ptr,          # int32 [num_tokens]
    positions_ptr,          # int64 [num_tokens]
    query_start_loc_ptr,    # int32 [num_reqs + 1]
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    idx_mapping_ptr,        # int64/int32 [num_reqs]
    prefill_len_ptr,        # int32 [max_reqs]
    child_tok_ptr,          # int32 [max_logits, 4]
    child_row_ptr,          # int32 [max_logits, 4]
    child_stride0,
    dcs_ema_ptr=None,
    dcs_decay=0.85,
    IS_TREE_STEP: tl.constexpr = False,
    MAX_DEPTH: tl.constexpr = 7,
    PAIR_WIDTH: tl.constexpr = 4,
    TP_SIZE: tl.constexpr = 2,
    UPDATE_DCS: tl.constexpr = False,
    step_state_ptr=None,
    HAS_STEP_STATE: tl.constexpr = False,
):
    req = tl.program_id(0)
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = l_end - l_start
    max_node = tl.maximum(n_nodes - 1, 0)

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    first_tok_row = q_end - n_nodes
    state = tl.load(idx_mapping_ptr + req)
    prefill_len = tl.load(prefill_len_ptr + state)
    root_pos = tl.load(positions_ptr + tl.maximum(first_tok_row, q_start))
    past_prefill = root_pos >= prefill_len

    for col in tl.static_range(0, MAX_DEPTH + 1):
        tl.store(sampled_ptr + req * sampled_stride + col, -1)

    cur = tl.zeros((), dtype=tl.int32)
    acc = tl.zeros((), dtype=tl.int32)
    n_moves = tl.zeros((), dtype=tl.int32)
    alive = n_nodes > 0

    if IS_TREE_STEP:
        tl.store(accepted_nodes_ptr + req * nodes_stride + 0, 0)
        for m in tl.static_range(0, 3):
            tl.store(move_src_ptr + req * 3 + m, -1)
            tl.store(move_dst_ptr + req * 3 + m, -1)

    for _ in tl.static_range(0, MAX_DEPTH):
        safe_cur = tl.minimum(cur, max_node)
        g_cur = l_start + safe_cur
        tgt = _pair_row_first_argmax(
            pairs_ptr, g_cur, pairs_stride, alive, PAIR_WIDTH, TP_SIZE
        )
        if IS_TREE_STEP:
            c_base = g_cur * child_stride0
            c0 = tl.load(child_tok_ptr + c_base + 0, mask=alive, other=-1).to(tl.int64)
            r0 = tl.load(child_row_ptr + c_base + 0, mask=alive, other=-1)
            c1 = tl.load(child_tok_ptr + c_base + 1, mask=alive, other=-1).to(tl.int64)
            r1 = tl.load(child_row_ptr + c_base + 1, mask=alive, other=-1)
            c2 = tl.load(child_tok_ptr + c_base + 2, mask=alive, other=-1).to(tl.int64)
            r2 = tl.load(child_row_ptr + c_base + 2, mask=alive, other=-1)
            c3 = tl.load(child_tok_ptr + c_base + 3, mask=alive, other=-1).to(tl.int64)
            r3 = tl.load(child_row_ptr + c_base + 3, mask=alive, other=-1)
        else:
            r0 = cur + 1
            has_p = past_prefill & (r0 < n_nodes)
            safe_q = first_tok_row + tl.minimum(r0, max_node)
            c0 = tl.where(
                has_p,
                tl.load(input_ids_ptr + safe_q, mask=alive & has_p, other=-1).to(tl.int64),
                -1,
            )
            r0 = tl.where(has_p, r0, -1)
            c1 = tl.zeros((), dtype=tl.int64) - 1
            r1 = tl.zeros((), dtype=tl.int32) - 1
            c2 = tl.zeros((), dtype=tl.int64) - 1
            r2 = tl.zeros((), dtype=tl.int32) - 1
            c3 = tl.zeros((), dtype=tl.int64) - 1
            r3 = tl.zeros((), dtype=tl.int32) - 1

        take0 = alive & (c0 >= 0) & (r0 > cur) & (tgt == c0)
        take1 = alive & (~take0) & (c1 >= 0) & (r1 > cur) & (tgt == c1)
        take2 = alive & (~take0) & (~take1) & (c2 >= 0) & (r2 > cur) & (tgt == c2)
        take3 = alive & (~take0) & (~take1) & (~take2) & (c3 >= 0) & (r3 > cur) & (tgt == c3)
        step_ok = take0 | take1 | take2 | take3

        win_tok = tl.where(
            take0, c0, tl.where(take1, c1, tl.where(take2, c2, tl.where(take3, c3, tgt)))
        )
        win_row = tl.where(
            take0, r0, tl.where(take1, r1, tl.where(take2, r2, tl.where(take3, r3, cur)))
        )
        tl.store(sampled_ptr + req * sampled_stride + acc, win_tok, mask=alive)

        next_acc = tl.where(step_ok, acc + 1, acc)
        if IS_TREE_STEP:
            tl.store(
                accepted_nodes_ptr + req * nodes_stride + next_acc,
                win_row,
                mask=step_ok,
            )
            moved = step_ok & (win_row != next_acc)
            if moved & (n_moves < 3):
                tl.store(move_src_ptr + req * 3 + n_moves, win_row)
                tl.store(move_dst_ptr + req * 3 + n_moves, next_acc)
            n_moves = tl.where(moved, tl.minimum(n_moves + 1, 3), n_moves)

        cur = win_row
        acc = next_acc
        alive = step_ok

    safe_leaf = tl.minimum(cur, max_node)
    tgt_leaf = _pair_row_first_argmax(
        pairs_ptr, l_start + safe_leaf, pairs_stride, alive, PAIR_WIDTH, TP_SIZE
    )
    tl.store(sampled_ptr + req * sampled_stride + acc, tgt_leaf, mask=alive)
    tl.store(num_sampled_ptr + req, acc + 1)
    if IS_TREE_STEP:
        tl.store(off_trunk_moves_ptr + req, n_moves)
    if UPDATE_DCS:
        if past_prefill & (n_nodes > 1) & (n_nodes <= 8) & (state >= 0):
            if HAS_STEP_STATE and IS_TREE_STEP:
                in_yt_dcs = (req >= 0) & (req < 4)
                ydrop_dcs = tl.load(
                    step_state_ptr + tl.where(in_yt_dcs, req, 0) * 8 + 0,
                    mask=in_yt_dcs,
                    other=0,
                )
            else:
                ydrop_dcs = tl.zeros((), dtype=tl.int32)
            trunk_drafts = tl.maximum(n_nodes - ydrop_dcs - 1, 1)
            step_alpha = tl.clamp(
                acc.to(tl.float32) / trunk_drafts.to(tl.float32),
                0.0,
                1.0,
            )
            old_a = tl.load(dcs_ema_ptr + state * 2 + 0)
            old_r = tl.load(dcs_ema_ptr + state * 2 + 1)
            new_a = tl.where(
                n_moves > 0,
                old_a,
                dcs_decay * old_a + (1.0 - dcs_decay) * step_alpha,
            )
            step_rescue = tl.where(
                n_moves > 0,
                tl.full((), 1.0, dtype=tl.float32),
                tl.zeros((), dtype=tl.float32),
            )
            new_r = tl.where(
                ydrop_dcs > 0,
                dcs_decay * old_r + (1.0 - dcs_decay) * step_rescue,
                old_r,
            ).to(tl.float32)
            tl.store(dcs_ema_ptr + state * 2 + 0, new_a.to(tl.float32))
            tl.store(dcs_ema_ptr + state * 2 + 1, new_r)


@triton.jit
def _resolve_multisib_row_meta(
    row_i32,
    num_reqs,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    positions_ptr,
    input_ids_ptr,
    child_tok_ptr,
    child_row_ptr,
    child_stride0,
    IS_TREE_STEP: tl.constexpr,
):
    lo = tl.zeros((), dtype=tl.int32)
    hi = num_reqs
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        c_mid = tl.load(
            cu_num_logits_ptr + mid, mask=mid <= num_reqs, other=0x7FFFFFFF
        )
        take_hi = c_mid <= row_i32
        lo = tl.where(take_hi, mid, lo)
        hi = tl.where(take_hi, hi, mid)
    req = lo
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = tl.maximum(l_end - l_start, 1)
    local_u = row_i32 - l_start

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    first_tok_row = q_end - n_nodes
    tok_row = tl.maximum(first_tok_row + local_u, q_start)

    state = tl.load(idx_mapping_ptr + req)
    step_pos = tl.load(positions_ptr + tok_row).to(tl.int64)

    if IS_TREE_STEP:
        c_base = row_i32 * child_stride0
        r0 = tl.load(child_row_ptr + c_base + 0)
        raw0 = tl.load(child_tok_ptr + c_base + 0)
        has0 = (raw0 >= 0) & (r0 > local_u)
        c0 = tl.where(has0, raw0, -1)

        r1 = tl.load(child_row_ptr + c_base + 1)
        raw1 = tl.load(child_tok_ptr + c_base + 1)
        has1 = has0 & (raw1 >= 0) & (r1 > local_u) & (raw1 != c0)
        c1 = tl.where(has1, raw1, -1)

        r2 = tl.load(child_row_ptr + c_base + 2)
        raw2 = tl.load(child_tok_ptr + c_base + 2)
        has2 = has1 & (raw2 >= 0) & (r2 > local_u) & (raw2 != c0) & (raw2 != c1)
        c2 = tl.where(has2, raw2, -1)

        r3 = tl.load(child_row_ptr + c_base + 3)
        raw3 = tl.load(child_tok_ptr + c_base + 3)
        has3 = (
            has2
            & (raw3 >= 0)
            & (r3 > local_u)
            & (raw3 != c0)
            & (raw3 != c1)
            & (raw3 != c2)
        )
        c3 = tl.where(has3, raw3, -1)
    else:
        prefill_len = tl.load(prefill_len_ptr + state)
        root_pos = tl.load(positions_ptr + tl.maximum(first_tok_row, q_start))
        past_prefill = root_pos >= prefill_len
        r0 = local_u + 1
        has0 = past_prefill & (r0 < n_nodes)
        safe_q = first_tok_row + tl.minimum(r0, n_nodes - 1)
        c0 = tl.where(
            has0, tl.load(input_ids_ptr + safe_q, mask=has0, other=-1), -1
        )
        c1 = tl.zeros((), dtype=tl.int32) - 1
        c2 = tl.zeros((), dtype=tl.int32) - 1
        c3 = tl.zeros((), dtype=tl.int32) - 1

    return state, step_pos, c0, c1, c2, c3, local_u, has0


@triton.jit
def _tp_local_multisib_block_kernel(
    local_logits_ptr,       # float32/bfloat16 [num_logits, V_shard]
    logits_stride,
    bmax_ptr,               # float32 [num_logits, blk_stride]
    bsum_ptr,               # float32 [num_logits, blk_stride]
    gval_ptr,               # float32 [num_logits, blk_stride]
    gtok_ptr,               # int32   [num_logits, blk_stride]
    blk_stride,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    positions_ptr,
    input_ids_ptr,
    seeds_ptr,
    temperature_ptr,
    child_tok_ptr,
    child_row_ptr,
    child_stride0,
    num_reqs,
    vocab_start,
    valid_vocab,
    VOCAB_BLOCK: tl.constexpr,
    IS_TREE_STEP: tl.constexpr,
):
    row_i32 = tl.program_id(0)
    row = row_i32.to(tl.int64)
    blk = tl.program_id(1)

    state, step_pos, c0, c1, c2, c3, _local_u, _has0 = _resolve_multisib_row_meta(
        row_i32,
        num_reqs,
        cu_num_logits_ptr,
        query_start_loc_ptr,
        idx_mapping_ptr,
        prefill_len_ptr,
        positions_ptr,
        input_ids_ptr,
        child_tok_ptr,
        child_row_ptr,
        child_stride0,
        IS_TREE_STEP=IS_TREE_STEP,
    )

    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    temp = tl.maximum(raw_temp, 1e-6)
    inv_temp = tl.where(is_greedy, 1.0, 1.0 / temp)
    base_seed = tl.load(seeds_ptr + state)

    local_offs = blk * VOCAB_BLOCK + tl.arange(0, VOCAB_BLOCK)
    m = local_offs < valid_vocab
    global_offs = vocab_start + local_offs

    vals = tl.load(
        local_logits_ptr + row * logits_stride + local_offs,
        mask=m,
        other=-float("inf"),
    ).to(tl.float32)
    vals = vals * inv_temp
    vals = tl.where(vals != vals, -float("inf"), vals)

    bmax = tl.max(vals, axis=0)
    bsum = tl.where(bmax > -float("inf"), tl.sum(tl.exp(vals - bmax), axis=0), 0.0)

    if is_greedy:
        li_g = tl.min(
            tl.where(m & (vals == bmax), tl.arange(0, VOCAB_BLOCK), VOCAB_BLOCK),
            axis=0,
        )
        bv_g = bmax
        bi_g = tl.where(
            bmax > -float("inf"),
            (vocab_start + blk * VOCAB_BLOCK + li_g).to(tl.int32),
            -1,
        )
    else:
        g_seed = spec_step_seed(base_seed, 1)
        bv_b, li_b = gumbel_noised_argmax(
            vals,
            global_offs,
            m,
            g_seed,
            step_pos,
            temp,
            IS_DRAFTING=False,
            USE_FP64=False,
            APPLY_TEMPERATURE=False,
        )
        bi_b = (vocab_start + blk * VOCAB_BLOCK + li_b).to(tl.int32)
        hit_cand = (
            ((c0 >= 0) & (bi_b == c0))
            | ((c1 >= 0) & (bi_b == c1))
            | ((c2 >= 0) & (bi_b == c2))
            | ((c3 >= 0) & (bi_b == c3))
        )
        if hit_cand:
            is_cand = (
                ((c0 >= 0) & (global_offs == c0))
                | ((c1 >= 0) & (global_offs == c1))
                | ((c2 >= 0) & (global_offs == c2))
                | ((c3 >= 0) & (global_offs == c3))
            )
            vals_r = tl.where(is_cand, -float("inf"), vals)
            bv_g, li_r = gumbel_noised_argmax(
                vals_r,
                global_offs,
                m,
                g_seed,
                step_pos,
                temp,
                IS_DRAFTING=False,
                USE_FP64=False,
                APPLY_TEMPERATURE=False,
            )
            bi_g = tl.where(
                bv_g > -float("inf"),
                (vocab_start + blk * VOCAB_BLOCK + li_r).to(tl.int32),
                -1,
            )
        else:
            bv_g = bv_b
            bi_g = tl.where(bv_b > -float("inf"), bi_b, -1)

    out_idx = row * blk_stride + blk
    tl.store(bmax_ptr + out_idx, bmax)
    tl.store(bsum_ptr + out_idx, bsum)
    tl.store(gval_ptr + out_idx, bv_g)
    tl.store(gtok_ptr + out_idx, bi_g)


@triton.jit
def _tp_local_multisib_pack_kernel(
    local_logits_ptr,
    logits_stride,
    bmax_ptr,
    bsum_ptr,
    gval_ptr,
    gtok_ptr,
    blk_stride,
    pack_out_ptr,           # float32 [num_logits, 8] (strict 32 B/row)
    pack_stride,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    positions_ptr,
    input_ids_ptr,
    temperature_ptr,
    child_tok_ptr,
    child_row_ptr,
    child_stride0,
    num_reqs,
    vocab_start,
    valid_vocab,
    num_shard_blks,
    PADDED_BLOCKS: tl.constexpr,
    IS_TREE_STEP: tl.constexpr,
):
    row_i32 = tl.program_id(0)
    row = row_i32.to(tl.int64)

    state, _step_pos, c0, c1, c2, c3, _local_u, _has0 = _resolve_multisib_row_meta(
        row_i32,
        num_reqs,
        cu_num_logits_ptr,
        query_start_loc_ptr,
        idx_mapping_ptr,
        prefill_len_ptr,
        positions_ptr,
        input_ids_ptr,
        child_tok_ptr,
        child_row_ptr,
        child_stride0,
        IS_TREE_STEP=IS_TREE_STEP,
    )

    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    temp = tl.maximum(raw_temp, 1e-6)
    inv_temp = tl.where(is_greedy, 1.0, 1.0 / temp)

    blk_offs = tl.arange(0, PADDED_BLOCKS)
    b_mask = blk_offs < num_shard_blks
    base_b = row * blk_stride + blk_offs

    bmaxs = tl.load(bmax_ptr + base_b, mask=b_mask, other=-float("inf"))
    bsums = tl.load(bsum_ptr + base_b, mask=b_mask, other=0.0)
    shard_max = tl.max(bmaxs, axis=0)
    shard_sum = tl.where(
        shard_max > -float("inf"),
        tl.sum(
            tl.where(bmaxs > -float("inf"), bsums * tl.exp(bmaxs - shard_max), 0.0),
            axis=0,
        ),
        0.0,
    )

    gv = tl.load(gval_ptr + base_b, mask=b_mask, other=-float("inf"))
    best_v = tl.max(gv, axis=0)
    blk_g = tl.min(
        tl.where(b_mask & (gv == best_v), blk_offs, PADDED_BLOCKS),
        axis=0,
    )
    best_t = tl.where(
        best_v > -float("inf"),
        tl.load(gtok_ptr + row * blk_stride + tl.minimum(blk_g, num_shard_blks - 1)),
        -1,
    )

    c0_loc = c0 - vocab_start
    in0 = (c0 >= vocab_start) & (c0_loc < valid_vocab)
    lc0 = tl.load(
        local_logits_ptr + row * logits_stride + tl.maximum(c0_loc, 0),
        mask=in0,
        other=-float("inf"),
    ).to(tl.float32)
    lc0 = tl.where(in0 & (lc0 == lc0), lc0 * inv_temp, -float("inf"))

    c1_loc = c1 - vocab_start
    in1 = (c1 >= vocab_start) & (c1_loc < valid_vocab)
    lc1 = tl.load(
        local_logits_ptr + row * logits_stride + tl.maximum(c1_loc, 0),
        mask=in1,
        other=-float("inf"),
    ).to(tl.float32)
    lc1 = tl.where(in1 & (lc1 == lc1), lc1 * inv_temp, -float("inf"))

    c2_loc = c2 - vocab_start
    in2 = (c2 >= vocab_start) & (c2_loc < valid_vocab)
    lc2 = tl.load(
        local_logits_ptr + row * logits_stride + tl.maximum(c2_loc, 0),
        mask=in2,
        other=-float("inf"),
    ).to(tl.float32)
    lc2 = tl.where(in2 & (lc2 == lc2), lc2 * inv_temp, -float("inf"))

    c3_loc = c3 - vocab_start
    in3 = (c3 >= vocab_start) & (c3_loc < valid_vocab)
    lc3 = tl.load(
        local_logits_ptr + row * logits_stride + tl.maximum(c3_loc, 0),
        mask=in3,
        other=-float("inf"),
    ).to(tl.float32)
    lc3 = tl.where(in3 & (lc3 == lc3), lc3 * inv_temp, -float("inf"))

    p_base = pack_out_ptr + row * pack_stride
    tl.store(p_base + 0, shard_max)
    tl.store(p_base + 1, shard_sum)
    tl.store(p_base + 2, lc0)
    tl.store(p_base + 3, lc1)
    tl.store(p_base + 4, lc2)
    tl.store(p_base + 5, lc3)
    tl.store(p_base + 6, best_v)
    tl.store(p_base + 7, best_t.to(tl.float32))


@triton.jit
def _combine_multisib_pack_row(
    pack_ptr,
    row_idx,
    pack_stride,
    valid,
    TP_SIZE: tl.constexpr,
):
    base = pack_ptr + tl.cast(row_idx, tl.int64) * pack_stride
    gmax = tl.load(base + 0, mask=valid, other=-float("inf"))
    lc0 = tl.load(base + 2, mask=valid, other=-float("inf"))
    lc1 = tl.load(base + 3, mask=valid, other=-float("inf"))
    lc2 = tl.load(base + 4, mask=valid, other=-float("inf"))
    lc3 = tl.load(base + 5, mask=valid, other=-float("inf"))
    best_v = tl.load(base + 6, mask=valid, other=-float("inf"))
    best_t = tl.load(base + 7, mask=valid, other=-1.0).to(tl.int32)

    for r in tl.static_range(1, TP_SIZE):
        off = r * 8
        m_r = tl.load(base + off + 0, mask=valid, other=-float("inf"))
        l0_r = tl.load(base + off + 2, mask=valid, other=-float("inf"))
        l1_r = tl.load(base + off + 3, mask=valid, other=-float("inf"))
        l2_r = tl.load(base + off + 4, mask=valid, other=-float("inf"))
        l3_r = tl.load(base + off + 5, mask=valid, other=-float("inf"))
        vg_r = tl.load(base + off + 6, mask=valid, other=-float("inf"))
        tg_r = tl.load(base + off + 7, mask=valid, other=-1.0).to(tl.int32)

        gmax = tl.maximum(gmax, m_r)
        lc0 = tl.maximum(lc0, l0_r)
        lc1 = tl.maximum(lc1, l1_r)
        lc2 = tl.maximum(lc2, l2_r)
        lc3 = tl.maximum(lc3, l3_r)

        take_g = (tg_r >= 0) & (
            (best_t < 0)
            | (vg_r > best_v)
            | ((vg_r == best_v) & (tg_r < best_t))
        )
        best_v = tl.where(take_g, vg_r, best_v)
        best_t = tl.where(take_g, tg_r, best_t)

    gsum = tl.zeros((), dtype=tl.float32)
    for r in tl.static_range(0, TP_SIZE):
        off = r * 8
        m_r = tl.load(base + off + 0, mask=valid, other=-float("inf"))
        s_r = tl.load(base + off + 1, mask=valid, other=0.0)
        gsum += tl.where(
            valid & (gmax > -float("inf")) & (m_r > -float("inf")),
            s_r * tl.exp(m_r - gmax),
            0.0,
        )
    lse = tl.where(gmax > -float("inf"), gmax + tl.log(gsum), 0.0)
    has_g = (best_t >= 0) & (best_v > -float("inf"))
    out_t = tl.where(has_g, best_t, -1)
    return lse, lc0, lc1, lc2, lc3, out_t.to(tl.int64)


@triton.jit
def _multisib_tp_local_verify_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    accepted_nodes_ptr,
    nodes_stride,
    off_trunk_moves_ptr,
    move_src_ptr,
    move_dst_ptr,
    gathered_pack_ptr,
    pack_stride,
    input_ids_ptr,
    positions_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    seeds_ptr,
    temperature_ptr,
    child_tok_ptr,
    child_row_ptr,
    child_stride0,
    dcs_ema_ptr=None,
    dcs_decay=0.85,
    IS_TREE_STEP: tl.constexpr = False,
    MAX_DEPTH: tl.constexpr = 7,
    TP_SIZE: tl.constexpr = 2,
    UPDATE_DCS: tl.constexpr = False,
    step_state_ptr=None,
    HAS_STEP_STATE: tl.constexpr = False,
):
    req = tl.program_id(0)
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = l_end - l_start
    max_node = tl.maximum(n_nodes - 1, 0)

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    first_tok_row = q_end - n_nodes
    state = tl.load(idx_mapping_ptr + req)
    prefill_len = tl.load(prefill_len_ptr + state)
    root_pos = tl.load(positions_ptr + tl.maximum(first_tok_row, q_start))
    past_prefill = root_pos >= prefill_len

    base_seed = tl.load(seeds_ptr + state)
    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0

    for col in tl.static_range(0, MAX_DEPTH + 1):
        tl.store(sampled_ptr + req * sampled_stride + col, -1)

    cur = tl.zeros((), dtype=tl.int32)
    acc = tl.zeros((), dtype=tl.int32)
    n_moves = tl.zeros((), dtype=tl.int32)
    alive = n_nodes > 0

    if IS_TREE_STEP:
        tl.store(accepted_nodes_ptr + req * nodes_stride + 0, 0)
        for m in tl.static_range(0, 3):
            tl.store(move_src_ptr + req * 3 + m, -1)
            tl.store(move_dst_ptr + req * 3 + m, -1)

    for _ in tl.static_range(0, MAX_DEPTH):
        safe_cur = tl.minimum(cur, max_node)
        g_cur = l_start + safe_cur
        lse, lc0, lc1, lc2, lc3, tok_g = _combine_multisib_pack_row(
            gathered_pack_ptr,
            g_cur,
            pack_stride,
            alive,
            TP_SIZE,
        )
        if IS_TREE_STEP:
            c_base = g_cur * child_stride0
            c0 = tl.load(child_tok_ptr + c_base + 0, mask=alive, other=-1).to(tl.int64)
            r0 = tl.load(child_row_ptr + c_base + 0, mask=alive, other=-1)
            c1 = tl.load(child_tok_ptr + c_base + 1, mask=alive, other=-1).to(tl.int64)
            r1 = tl.load(child_row_ptr + c_base + 1, mask=alive, other=-1)
            c2 = tl.load(child_tok_ptr + c_base + 2, mask=alive, other=-1).to(tl.int64)
            r2 = tl.load(child_row_ptr + c_base + 2, mask=alive, other=-1)
            c3 = tl.load(child_tok_ptr + c_base + 3, mask=alive, other=-1).to(tl.int64)
            r3 = tl.load(child_row_ptr + c_base + 3, mask=alive, other=-1)
        else:
            r0 = cur + 1
            has_p_lin = past_prefill & (r0 < n_nodes)
            safe_q = first_tok_row + tl.minimum(r0, max_node)
            c0 = tl.where(
                has_p_lin,
                tl.load(input_ids_ptr + safe_q, mask=alive & has_p_lin, other=-1).to(tl.int64),
                -1,
            )
            r0 = tl.where(has_p_lin, r0, -1)
            c1 = tl.zeros((), dtype=tl.int64) - 1
            r1 = tl.zeros((), dtype=tl.int32) - 1
            c2 = tl.zeros((), dtype=tl.int64) - 1
            r2 = tl.zeros((), dtype=tl.int32) - 1
            c3 = tl.zeros((), dtype=tl.int64) - 1
            r3 = tl.zeros((), dtype=tl.int32) - 1

        has0 = alive & (c0 >= 0) & (r0 > cur)
        has1 = has0 & (c1 >= 0) & (r1 > cur) & (c1 != c0)
        has2 = has1 & (c2 >= 0) & (r2 > cur) & (c2 != c0) & (c2 != c1)
        has3 = has2 & (c3 >= 0) & (r3 > cur) & (c3 != c0) & (c3 != c1) & (c3 != c2)

        if is_greedy:
            take0 = has0 & (tok_g == c0)
            take1 = has1 & (~take0) & (tok_g == c1)
            take2 = has2 & (~take0) & (~take1) & (tok_g == c2)
            take3 = has3 & (~take0) & (~take1) & (~take2) & (tok_g == c3)
            rej_tok = tl.where(tok_g >= 0, tok_g, tl.maximum(c0, 0))
        else:
            p0 = tl.where(has0 & (lc0 > -float("inf")), tl.exp(lc0 - lse), 0.0)
            p1 = tl.where(has1 & (lc1 > -float("inf")), tl.exp(lc1 - lse), 0.0)
            p2 = tl.where(has2 & (lc2 > -float("inf")), tl.exp(lc2 - lse), 0.0)
            p3 = tl.where(has3 & (lc3 > -float("inf")), tl.exp(lc3 - lse), 0.0)

            tok_pos_row = tl.maximum(first_tok_row + safe_cur, q_start)
            step_pos = tl.load(positions_ptr + tok_pos_row, mask=alive, other=0).to(tl.int64)
            u = tl_rand32(spec_step_seed(base_seed, 0), step_pos, False)

            c_sum0 = p0
            c_sum1 = c_sum0 + p1
            c_sum2 = c_sum1 + p2
            c_sum3 = c_sum2 + p3

            take0 = has0 & (u < c_sum0)
            take1 = has1 & (~take0) & (u < c_sum1)
            take2 = has2 & (~take0) & (~take1) & (u < c_sum2)
            take3 = has3 & (~take0) & (~take1) & (~take2) & (u < c_sum3)

            fb_tok = c0
            fb_l = lc0
            fb_tok = tl.where(has1 & (lc1 > fb_l), c1, fb_tok)
            fb_l = tl.where(has1 & (lc1 > fb_l), lc1, fb_l)
            fb_tok = tl.where(has2 & (lc2 > fb_l), c2, fb_tok)
            fb_l = tl.where(has2 & (lc2 > fb_l), lc2, fb_l)
            fb_tok = tl.where(has3 & (lc3 > fb_l), c3, fb_tok)
            rej_tok = tl.where(tok_g >= 0, tok_g, tl.maximum(fb_tok, 0))

        step_ok = take0 | take1 | take2 | take3
        emit_tok = tl.where(
            take0,
            c0,
            tl.where(take1, c1, tl.where(take2, c2, tl.where(take3, c3, rej_tok))),
        )
        win_row = tl.where(
            take0,
            r0,
            tl.where(take1, r1, tl.where(take2, r2, tl.where(take3, r3, cur))),
        )
        tl.store(sampled_ptr + req * sampled_stride + acc, emit_tok.to(tl.int64), mask=alive)

        next_acc = tl.where(step_ok, acc + 1, acc)
        if IS_TREE_STEP:
            tl.store(
                accepted_nodes_ptr + req * nodes_stride + next_acc,
                win_row,
                mask=step_ok,
            )
            moved = step_ok & (win_row != next_acc)
            if moved & (n_moves < 3):
                tl.store(move_src_ptr + req * 3 + n_moves, win_row)
                tl.store(move_dst_ptr + req * 3 + n_moves, next_acc)
            n_moves = tl.where(moved, tl.minimum(n_moves + 1, 3), n_moves)

        cur = win_row
        acc = next_acc
        alive = step_ok

    safe_leaf = tl.minimum(cur, max_node)
    _lse_l, _l0_l, _l1_l, _l2_l, _l3_l, tok_leaf = _combine_multisib_pack_row(
        gathered_pack_ptr,
        l_start + safe_leaf,
        pack_stride,
        alive,
        TP_SIZE,
    )
    tl.store(
        sampled_ptr + req * sampled_stride + acc,
        tl.maximum(tok_leaf, 0),
        mask=alive,
    )
    tl.store(num_sampled_ptr + req, acc + 1)
    if IS_TREE_STEP:
        tl.store(off_trunk_moves_ptr + req, n_moves)
    if UPDATE_DCS:
        if past_prefill & (n_nodes > 1) & (n_nodes <= 8) & (state >= 0):
            if HAS_STEP_STATE and IS_TREE_STEP:
                in_yt_dcs = (req >= 0) & (req < 4)
                ydrop_dcs = tl.load(
                    step_state_ptr + tl.where(in_yt_dcs, req, 0) * 8 + 0,
                    mask=in_yt_dcs,
                    other=0,
                )
            else:
                ydrop_dcs = tl.zeros((), dtype=tl.int32)
            trunk_drafts = tl.maximum(n_nodes - ydrop_dcs - 1, 1)
            step_alpha = tl.clamp(
                acc.to(tl.float32) / trunk_drafts.to(tl.float32),
                0.0,
                1.0,
            )
            old_a = tl.load(dcs_ema_ptr + state * 2 + 0)
            old_r = tl.load(dcs_ema_ptr + state * 2 + 1)
            new_a = tl.where(
                n_moves > 0,
                old_a,
                dcs_decay * old_a + (1.0 - dcs_decay) * step_alpha,
            )
            step_rescue = tl.where(
                n_moves > 0,
                tl.full((), 1.0, dtype=tl.float32),
                tl.zeros((), dtype=tl.float32),
            )
            new_r = tl.where(
                ydrop_dcs > 0,
                dcs_decay * old_r + (1.0 - dcs_decay) * step_rescue,
                old_r,
            ).to(tl.float32)
            tl.store(dcs_ema_ptr + state * 2 + 0, new_a.to(tl.float32))
            tl.store(dcs_ema_ptr + state * 2 + 1, new_r)




# =============================================================================
# 3b. Unified 64 B/row Plackett-Luce Probabilistic Multi-Sibling (`W <= 4`) Kernels
# =============================================================================


@triton.jit
def _resolve_multisib_prob_row_meta(
    row_i32,
    num_reqs,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    positions_ptr,
    input_ids_ptr,
    step_state_ptr,
    child_tok_ptr,
    child_row_ptr,
    child_stride0,
    sparse_chosen_prob_ptr,
    sparse_chosen_id_ptr,
):
    lo = tl.zeros((), dtype=tl.int32)
    hi = num_reqs
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        c_mid = tl.load(
            cu_num_logits_ptr + mid, mask=mid <= num_reqs, other=0x7FFFFFFF
        )
        take_hi = c_mid <= row_i32
        lo = tl.where(take_hi, mid, lo)
        hi = tl.where(take_hi, hi, mid)
    req = lo
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = tl.maximum(l_end - l_start, 1)
    local_u = row_i32 - l_start

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    first_tok_row = q_end - n_nodes
    tok_row = tl.maximum(first_tok_row + local_u, q_start)

    state = tl.load(idx_mapping_ptr + req)
    prefill_len = tl.load(prefill_len_ptr + state)
    step_pos = tl.load(positions_ptr + tok_row).to(tl.int64)
    past_prefill = step_pos >= prefill_len

    c_base = row_i32.to(tl.int64) * child_stride0
    c0 = tl.load(child_tok_ptr + c_base + 0)
    r0 = tl.load(child_row_ptr + c_base + 0)
    c1 = tl.load(child_tok_ptr + c_base + 1)
    r1 = tl.load(child_row_ptr + c_base + 1)
    c2 = tl.load(child_tok_ptr + c_base + 2)
    r2 = tl.load(child_row_ptr + c_base + 2)
    c3 = tl.load(child_tok_ptr + c_base + 3)
    r3 = tl.load(child_row_ptr + c_base + 3)

    has0 = past_prefill & (c0 >= 0) & (r0 > local_u)
    c0 = tl.where(has0, c0, -1)
    c1 = tl.where(has0 & (c1 >= 0) & (r1 > local_u) & (c1 != c0), c1, -1)
    c2 = tl.where(has0 & (c2 >= 0) & (r2 > local_u) & (c2 != c0) & (c2 != c1), c2, -1)
    c3 = tl.where(
        has0 & (c3 >= 0) & (r3 > local_u) & (c3 != c0) & (c3 != c1) & (c3 != c2),
        c3,
        -1,
    )

    in_yt = (req >= 0) & (req < 4)
    st_base = step_state_ptr + tl.where(in_yt, req, 0) * 8
    ydrop = tl.load(st_base + 0, mask=in_yt, other=0)
    st_qlen = tl.load(st_base + 2, mask=in_yt, other=0)
    trunk_len = tl.where(ydrop > 0, st_qlen - ydrop, n_nodes)

    in_trunk = has0 & (state >= 0) & (local_u >= 0) & (local_u < trunk_len) & (local_u < 7)
    q_off = (
        tl.maximum(state, 0).to(tl.int64) * 7
        + tl.minimum(tl.maximum(local_u, 0), 6).to(tl.int64)
    )
    q_chosen = tl.load(sparse_chosen_prob_ptr + q_off, mask=in_trunk, other=0.0).to(tl.float32)
    q_cid = tl.load(sparse_chosen_id_ptr + q_off, mask=in_trunk, other=-1).to(tl.int32)
    is_prob_trunk = in_trunk & (q_chosen > 0.0) & (c0 == q_cid)
    return state, step_pos, c0, c1, c2, c3, local_u, has0, is_prob_trunk, q_off


@triton.jit
def _tp_local_multisib_prob_block_kernel(
    local_logits_ptr,
    logits_stride,
    bmax_ptr,
    bsum_ptr,
    gval_ptr,
    gtok_ptr,
    blk_stride,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    positions_ptr,
    input_ids_ptr,
    seeds_ptr,
    temperature_ptr,
    step_state_ptr,
    child_tok_ptr,
    child_row_ptr,
    child_stride0,
    sparse_ids_ptr,
    sparse_chosen_prob_ptr,
    sparse_chosen_id_ptr,
    num_reqs,
    vocab_start,
    valid_vocab,
    VOCAB_BLOCK: tl.constexpr,
):
    row_i32 = tl.program_id(0)
    row = row_i32.to(tl.int64)
    blk = tl.program_id(1)

    state, step_pos, c0, c1, c2, c3, _local_u, has0, is_prob_trunk, q_off = (
        _resolve_multisib_prob_row_meta(
            row_i32,
            num_reqs,
            cu_num_logits_ptr,
            query_start_loc_ptr,
            idx_mapping_ptr,
            prefill_len_ptr,
            positions_ptr,
            input_ids_ptr,
            step_state_ptr,
            child_tok_ptr,
            child_row_ptr,
            child_stride0,
            sparse_chosen_prob_ptr,
            sparse_chosen_id_ptr,
        )
    )

    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    temp = tl.maximum(raw_temp, 1e-6)

    offs = blk * VOCAB_BLOCK + tl.arange(0, VOCAB_BLOCK)
    m = offs < valid_vocab
    global_offs = vocab_start + offs

    vals = tl.load(
        local_logits_ptr + row * logits_stride + offs,
        mask=m,
        other=-float("inf"),
    ).to(tl.float32)
    vals = tl.where(is_greedy, vals, vals * (1.0 / temp))
    vals = tl.where(vals != vals, -float("inf"), vals)

    bmax = tl.max(vals, axis=0)
    bsum = tl.where(
        (~is_greedy) & (bmax > -float("inf")),
        tl.sum(tl.exp(vals - bmax), axis=0),
        0.0,
    )

    if is_greedy:
        bv_g = bmax
        li_g = tl.min(
            tl.where(m & (vals == bmax), tl.arange(0, VOCAB_BLOCK), VOCAB_BLOCK),
            axis=0,
        )
        bi_g = tl.where(
            bmax > -float("inf"),
            (vocab_start + blk * VOCAB_BLOCK + li_g).to(tl.int32),
            -1,
        )
    else:
        base_seed = tl.load(seeds_ptr + state)
        g_seed = spec_step_seed(base_seed, 1)
        bv_b, li_b = gumbel_noised_argmax(
            vals,
            global_offs,
            m,
            g_seed,
            step_pos,
            temp,
            IS_DRAFTING=False,
            USE_FP64=False,
            APPLY_TEMPERATURE=False,
        )
        bi_b = tl.where(
            bv_b > -float("inf"),
            (vocab_start + blk * VOCAB_BLOCK + li_b).to(tl.int32),
            -1,
        )
        if is_prob_trunk:
            s0 = tl.load(sparse_ids_ptr + q_off * 8 + 0)
            s1 = tl.load(sparse_ids_ptr + q_off * 8 + 1)
            s2 = tl.load(sparse_ids_ptr + q_off * 8 + 2)
            s3 = tl.load(sparse_ids_ptr + q_off * 8 + 3)
            s4 = tl.load(sparse_ids_ptr + q_off * 8 + 4)
            s5 = tl.load(sparse_ids_ptr + q_off * 8 + 5)
            s6 = tl.load(sparse_ids_ptr + q_off * 8 + 6)
            s7 = tl.load(sparse_ids_ptr + q_off * 8 + 7)
            hit_s8 = (
                ((s0 >= 0) & (bi_b == s0))
                | ((s1 >= 0) & (bi_b == s1))
                | ((s2 >= 0) & (bi_b == s2))
                | ((s3 >= 0) & (bi_b == s3))
                | ((s4 >= 0) & (bi_b == s4))
                | ((s5 >= 0) & (bi_b == s5))
                | ((s6 >= 0) & (bi_b == s6))
                | ((s7 >= 0) & (bi_b == s7))
            )
            if hit_s8:
                is_s8 = (
                    ((s0 >= 0) & (global_offs == s0))
                    | ((s1 >= 0) & (global_offs == s1))
                    | ((s2 >= 0) & (global_offs == s2))
                    | ((s3 >= 0) & (global_offs == s3))
                    | ((s4 >= 0) & (global_offs == s4))
                    | ((s5 >= 0) & (global_offs == s5))
                    | ((s6 >= 0) & (global_offs == s6))
                    | ((s7 >= 0) & (global_offs == s7))
                )
                vals_r = tl.where(is_s8, -float("inf"), vals)
                bv_r, li_r = gumbel_noised_argmax(
                    vals_r,
                    global_offs,
                    m,
                    g_seed,
                    step_pos,
                    temp,
                    IS_DRAFTING=False,
                    USE_FP64=False,
                    APPLY_TEMPERATURE=False,
                )
                bv_g = bv_r
                bi_g = tl.where(
                    bv_r > -float("inf"),
                    (vocab_start + blk * VOCAB_BLOCK + li_r).to(tl.int32),
                    -1,
                )
            else:
                bv_g = bv_b
                bi_g = bi_b
        else:
            hit_c = (
                has0
                & (
                    ((c0 >= 0) & (bi_b == c0))
                    | ((c1 >= 0) & (bi_b == c1))
                    | ((c2 >= 0) & (bi_b == c2))
                    | ((c3 >= 0) & (bi_b == c3))
                )
            )
            if hit_c:
                is_c = (
                    ((c0 >= 0) & (global_offs == c0))
                    | ((c1 >= 0) & (global_offs == c1))
                    | ((c2 >= 0) & (global_offs == c2))
                    | ((c3 >= 0) & (global_offs == c3))
                )
                vals_r = tl.where(is_c, -float("inf"), vals)
                bv_r, li_r = gumbel_noised_argmax(
                    vals_r,
                    global_offs,
                    m,
                    g_seed,
                    step_pos,
                    temp,
                    IS_DRAFTING=False,
                    USE_FP64=False,
                    APPLY_TEMPERATURE=False,
                )
                bv_g = bv_r
                bi_g = tl.where(
                    bv_r > -float("inf"),
                    (vocab_start + blk * VOCAB_BLOCK + li_r).to(tl.int32),
                    -1,
                )
            else:
                bv_g = bv_b
                bi_g = bi_b

    out_idx = row * blk_stride + blk
    tl.store(bmax_ptr + out_idx, bmax)
    tl.store(bsum_ptr + out_idx, bsum)
    tl.store(gval_ptr + out_idx, bv_g)
    tl.store(gtok_ptr + out_idx, bi_g)


@triton.jit
def _tp_local_multisib_prob_pack_kernel(
    local_logits_ptr,
    logits_stride,
    bmax_ptr,
    bsum_ptr,
    gval_ptr,
    gtok_ptr,
    blk_stride,
    pack_out_ptr,           # float32 [num_logits, 16] (64 B/row)
    pack_stride,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    positions_ptr,
    input_ids_ptr,
    temperature_ptr,
    step_state_ptr,
    child_tok_ptr,
    child_row_ptr,
    child_stride0,
    sparse_ids_ptr,
    sparse_chosen_prob_ptr,
    sparse_chosen_id_ptr,
    num_reqs,
    vocab_start,
    valid_vocab,
    num_shard_blks,
    PADDED_BLOCKS: tl.constexpr,
):
    row_i32 = tl.program_id(0)
    row = row_i32.to(tl.int64)

    state, _step_pos, c0, c1, c2, c3, _local_u, _has0, is_prob_trunk, q_off = (
        _resolve_multisib_prob_row_meta(
            row_i32,
            num_reqs,
            cu_num_logits_ptr,
            query_start_loc_ptr,
            idx_mapping_ptr,
            prefill_len_ptr,
            positions_ptr,
            input_ids_ptr,
            step_state_ptr,
            child_tok_ptr,
            child_row_ptr,
            child_stride0,
            sparse_chosen_prob_ptr,
            sparse_chosen_id_ptr,
        )
    )

    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    temp = tl.maximum(raw_temp, 1e-6)
    inv_temp = tl.where(is_greedy, 1.0, 1.0 / temp)

    blk_offs = tl.arange(0, PADDED_BLOCKS)
    b_mask = blk_offs < num_shard_blks
    base_b = row * blk_stride + blk_offs

    bmaxs = tl.load(bmax_ptr + base_b, mask=b_mask, other=-float("inf"))
    bsums = tl.load(bsum_ptr + base_b, mask=b_mask, other=0.0)
    shard_max = tl.max(bmaxs, axis=0)
    shard_sum = tl.where(
        shard_max > -float("inf"),
        tl.sum(
            tl.where(bmaxs > -float("inf"), bsums * tl.exp(bmaxs - shard_max), 0.0),
            axis=0,
        ),
        0.0,
    )

    gv = tl.load(gval_ptr + base_b, mask=b_mask, other=-float("inf"))
    best_v = tl.max(gv, axis=0)
    blk_g = tl.min(
        tl.where(b_mask & (gv == best_v), blk_offs, PADDED_BLOCKS),
        axis=0,
    )
    best_t = tl.where(
        best_v > -float("inf"),
        tl.load(gtok_ptr + row * blk_stride + tl.minimum(blk_g, num_shard_blks - 1)),
        -1,
    )

    c0_loc = c0 - vocab_start
    in0 = (c0 >= vocab_start) & (c0_loc < valid_vocab)
    lc0 = tl.load(local_logits_ptr + row * logits_stride + tl.maximum(c0_loc, 0), mask=in0, other=-float("inf")).to(tl.float32)
    lc0 = tl.where(in0 & (lc0 == lc0), lc0 * inv_temp, -float("inf"))

    c1_loc = c1 - vocab_start
    in1 = (c1 >= vocab_start) & (c1_loc < valid_vocab)
    lc1 = tl.load(local_logits_ptr + row * logits_stride + tl.maximum(c1_loc, 0), mask=in1, other=-float("inf")).to(tl.float32)
    lc1 = tl.where(in1 & (lc1 == lc1), lc1 * inv_temp, -float("inf"))

    c2_loc = c2 - vocab_start
    in2 = (c2 >= vocab_start) & (c2_loc < valid_vocab)
    lc2 = tl.load(local_logits_ptr + row * logits_stride + tl.maximum(c2_loc, 0), mask=in2, other=-float("inf")).to(tl.float32)
    lc2 = tl.where(in2 & (lc2 == lc2), lc2 * inv_temp, -float("inf"))

    c3_loc = c3 - vocab_start
    in3 = (c3 >= vocab_start) & (c3_loc < valid_vocab)
    lc3 = tl.load(local_logits_ptr + row * logits_stride + tl.maximum(c3_loc, 0), mask=in3, other=-float("inf")).to(tl.float32)
    lc3 = tl.where(in3 & (lc3 == lc3), lc3 * inv_temp, -float("inf"))

    use_sp8 = (~is_greedy) & is_prob_trunk
    offs8 = tl.arange(0, 8)
    ck = tl.load(sparse_ids_ptr + q_off * 8 + offs8, mask=use_sp8, other=-1)
    ck_loc = ck - vocab_start
    ck_in = use_sp8 & (ck >= vocab_start) & (ck_loc < valid_vocab)
    lk = tl.load(
        local_logits_ptr + row * logits_stride + tl.maximum(ck_loc, 0),
        mask=ck_in,
        other=-float("inf"),
    ).to(tl.float32)
    lk = tl.where(ck_in & (lk == lk), lk * inv_temp, -float("inf"))

    p_base = pack_out_ptr + row * pack_stride
    tl.store(p_base + 0, shard_max)
    tl.store(p_base + 1, shard_sum)
    tl.store(p_base + 2, best_v)
    tl.store(p_base + 3, best_t.to(tl.float32))
    tl.store(p_base + 4 + offs8, lk)
    tl.store(p_base + 12, lc0)
    tl.store(p_base + 13, lc1)
    tl.store(p_base + 14, lc2)
    tl.store(p_base + 15, lc3)


@triton.jit
def _combine_multisib_prob_pack_row(
    pack_ptr,
    row_idx,
    pack_stride,
    valid,
    TP_SIZE: tl.constexpr,
):
    base = pack_ptr + tl.cast(row_idx, tl.int64) * pack_stride
    gmax = tl.load(base + 0, mask=valid, other=-float("inf"))
    best_v = tl.load(base + 2, mask=valid, other=-float("inf"))
    best_t = tl.load(base + 3, mask=valid, other=-1.0).to(tl.int32)
    lc0 = tl.load(base + 12, mask=valid, other=-float("inf"))
    lc1 = tl.load(base + 13, mask=valid, other=-float("inf"))
    lc2 = tl.load(base + 14, mask=valid, other=-float("inf"))
    lc3 = tl.load(base + 15, mask=valid, other=-float("inf"))

    for r in tl.static_range(1, TP_SIZE):
        off = r * 16
        m_r = tl.load(base + off + 0, mask=valid, other=-float("inf"))
        vg_r = tl.load(base + off + 2, mask=valid, other=-float("inf"))
        tg_r = tl.load(base + off + 3, mask=valid, other=-1.0).to(tl.int32)
        l0_r = tl.load(base + off + 12, mask=valid, other=-float("inf"))
        l1_r = tl.load(base + off + 13, mask=valid, other=-float("inf"))
        l2_r = tl.load(base + off + 14, mask=valid, other=-float("inf"))
        l3_r = tl.load(base + off + 15, mask=valid, other=-float("inf"))

        gmax = tl.maximum(gmax, m_r)
        lc0 = tl.maximum(lc0, l0_r)
        lc1 = tl.maximum(lc1, l1_r)
        lc2 = tl.maximum(lc2, l2_r)
        lc3 = tl.maximum(lc3, l3_r)

        take_g = (tg_r >= 0) & (
            (best_t < 0)
            | (vg_r > best_v)
            | ((vg_r == best_v) & (tg_r < best_t))
        )
        best_v = tl.where(take_g, vg_r, best_v)
        best_t = tl.where(take_g, tg_r, best_t)

    gsum = tl.zeros((), dtype=tl.float32)
    for r in tl.static_range(0, TP_SIZE):
        off = r * 16
        m_r = tl.load(base + off + 0, mask=valid, other=-float("inf"))
        s_r = tl.load(base + off + 1, mask=valid, other=0.0)
        gsum += tl.where(
            valid & (gmax > -float("inf")) & (m_r > -float("inf")),
            s_r * tl.exp(m_r - gmax),
            0.0,
        )
    lse = tl.where(gmax > -float("inf"), gmax + tl.log(gsum), 0.0)
    has_g = (best_t >= 0) & (best_v > -float("inf"))
    raw_vr = tl.where(has_g, best_v, -float("inf"))
    out_t = tl.where(has_g, best_t, -1)
    return lse, lc0, lc1, lc2, lc3, raw_vr, out_t.to(tl.int64)


@triton.jit
def _multisib_prob_tp_local_verify_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    accepted_nodes_ptr,
    nodes_stride,
    off_trunk_moves_ptr,
    move_src_ptr,
    move_dst_ptr,
    gathered_pack_ptr,
    pack_stride,
    input_ids_ptr,
    positions_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    seeds_ptr,
    temperature_ptr,
    step_state_ptr,
    child_tok_ptr,
    child_row_ptr,
    child_stride0,
    sparse_ids_ptr,
    sparse_probs_ptr,
    sparse_chosen_prob_ptr,
    sparse_chosen_id_ptr,
    dcs_ema_ptr,
    dcs_decay,
    MAX_DEPTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
    UPDATE_DCS: tl.constexpr = False,
):
    req = tl.program_id(0)
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = l_end - l_start
    max_node = tl.maximum(n_nodes - 1, 0)

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    first_tok_row = q_end - n_nodes
    state = tl.load(idx_mapping_ptr + req)
    prefill_len = tl.load(prefill_len_ptr + state)
    root_pos = tl.load(positions_ptr + tl.maximum(first_tok_row, q_start))
    past_prefill = root_pos >= prefill_len

    in_yt = (req >= 0) & (req < 4)
    st_base = step_state_ptr + tl.where(in_yt, req, 0) * 8
    ydrop = tl.load(st_base + 0, mask=in_yt, other=0)
    st_qlen = tl.load(st_base + 2, mask=in_yt, other=0)
    trunk_len = tl.where(ydrop > 0, st_qlen - ydrop, n_nodes)

    base_seed = tl.load(seeds_ptr + state)
    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    temp_eff = tl.maximum(raw_temp, 1e-6)

    for col in tl.static_range(0, MAX_DEPTH + 1):
        tl.store(sampled_ptr + req * sampled_stride + col, -1)
    tl.store(accepted_nodes_ptr + req * nodes_stride + 0, 0)
    for m in tl.static_range(0, 3):
        tl.store(move_src_ptr + req * 3 + m, -1)
        tl.store(move_dst_ptr + req * 3 + m, -1)

    cur = tl.zeros((), dtype=tl.int32)
    acc = tl.zeros((), dtype=tl.int32)
    n_moves = tl.zeros((), dtype=tl.int32)
    alive = n_nodes > 0
    offs8 = tl.arange(0, 8)

    for _ in tl.static_range(0, MAX_DEPTH):
        safe_cur = tl.minimum(cur, max_node)
        g_cur = l_start + safe_cur
        lse, lc0, lc1, lc2, lc3, raw_vr, tok_g = _combine_multisib_prob_pack_row(
            gathered_pack_ptr,
            g_cur,
            pack_stride,
            alive,
            TP_SIZE,
        )
        c_base = g_cur * child_stride0
        c0 = tl.load(child_tok_ptr + c_base + 0, mask=alive, other=-1).to(tl.int64)
        r0 = tl.load(child_row_ptr + c_base + 0, mask=alive, other=-1)
        c1 = tl.load(child_tok_ptr + c_base + 1, mask=alive, other=-1).to(tl.int64)
        r1 = tl.load(child_row_ptr + c_base + 1, mask=alive, other=-1)
        c2 = tl.load(child_tok_ptr + c_base + 2, mask=alive, other=-1).to(tl.int64)
        r2 = tl.load(child_row_ptr + c_base + 2, mask=alive, other=-1)
        c3 = tl.load(child_tok_ptr + c_base + 3, mask=alive, other=-1).to(tl.int64)
        r3 = tl.load(child_row_ptr + c_base + 3, mask=alive, other=-1)

        has0 = alive & (c0 >= 0) & (r0 > cur)
        has1 = has0 & (c1 >= 0) & (r1 > cur) & (c1 != c0)
        has2 = has1 & (c2 >= 0) & (r2 > cur) & (c2 != c0) & (c2 != c1)
        has3 = has2 & (c3 >= 0) & (r3 > cur) & (c3 != c0) & (c3 != c1) & (c3 != c2)

        if is_greedy:
            take0 = has0 & (tok_g == c0)
            take1 = has1 & (~take0) & (tok_g == c1)
            take2 = has2 & (~take0) & (~take1) & (tok_g == c2)
            take3 = has3 & (~take0) & (~take1) & (~take2) & (tok_g == c3)
            rej_tok = tl.where(tok_g >= 0, tok_g, tl.maximum(c0, 0))
        else:
            tok_pos_row = tl.maximum(first_tok_row + safe_cur, q_start)
            step_pos = tl.load(positions_ptr + tok_pos_row, mask=alive, other=0).to(tl.int64)

            in_trunk = has0 & (state >= 0) & (safe_cur >= 0) & (safe_cur < trunk_len) & (safe_cur < 7)
            q_off = (
                tl.maximum(state, 0).to(tl.int64) * 7
                + tl.minimum(tl.maximum(safe_cur, 0), 6).to(tl.int64)
            )
            q_chosen = tl.load(sparse_chosen_prob_ptr + q_off, mask=in_trunk, other=0.0).to(tl.float32)
            q_cid = tl.load(sparse_chosen_id_ptr + q_off, mask=in_trunk, other=-1).to(tl.int64)
            is_prob_trunk = in_trunk & (q_chosen > 0.0) & (c0 == q_cid)

            fb_tok = c0
            fb_l = lc0
            fb_tok = tl.where(has1 & (lc1 > fb_l), c1, fb_tok)
            fb_l = tl.where(has1 & (lc1 > fb_l), lc1, fb_l)
            fb_tok = tl.where(has2 & (lc2 > fb_l), c2, fb_tok)
            fb_l = tl.where(has2 & (lc2 > fb_l), lc2, fb_l)
            fb_tok = tl.where(has3 & (lc3 > fb_l), c3, fb_tok)

            if is_prob_trunk:
                zero_f32 = tl.zeros((), dtype=tl.float32)
                one_f32 = tl.full((), 1.0, dtype=tl.float32)
                eps_f32 = tl.full((), 1e-38, dtype=tl.float32)
                g_base = gathered_pack_ptr + tl.cast(g_cur, tl.int64) * pack_stride
                lk = tl.load(g_base + 4 + offs8)
                for r in tl.static_range(1, TP_SIZE):
                    lk = tl.maximum(lk, tl.load(g_base + r * 16 + 4 + offs8))
                ck = tl.load(sparse_ids_ptr + q_off * 8 + offs8).to(tl.int32)
                qk = tl.load(sparse_probs_ptr + q_off * 8 + offs8).to(tl.float32)
                valid_k = (ck >= 0) & (qk > 0.0)
                tp_k = tl.where((ck >= 0) & (lk > -float("inf")), tl.exp(lk - lse), zero_f32).to(tl.float32)
                non_s_mass = tl.maximum(zero_f32, one_f32 - tl.sum(tp_k, axis=0)).to(tl.float32)
                rem_k = valid_k
                log_M = zero_f32

                # Round 0 (c0)
                q_rem0 = tl.sum(tl.where(rem_k, qk, zero_f32), axis=0).to(tl.float32)
                qb0 = tl.where(rem_k & (q_rem0 > 0.0), qk / tl.maximum(q_rem0, eps_f32), zero_f32).to(tl.float32)
                tp_c0 = tl.sum(tl.where(ck == c0, tp_k, zero_f32), axis=0).to(tl.float32)
                qb_c0 = tl.sum(tl.where(ck == c0, qb0, zero_f32), axis=0).to(tl.float32)
                u0 = tl_rand32(spec_step_seed(base_seed, 0), step_pos, False)
                take0 = has0 & (qb_c0 > 0.0) & ((u0 * qb_c0) < tp_c0)
                if ~take0:
                    rem_tp0 = tl.maximum(zero_f32, tp_k - qb0).to(tl.float32)
                    omb0 = (tl.sum(rem_tp0, axis=0) + non_s_mass).to(tl.float32)
                    hm0 = omb0 > 1e-30
                    omb0_safe = tl.where(hm0, omb0, one_f32).to(tl.float32)
                    tp_k = tl.where(hm0, rem_tp0 / omb0_safe, zero_f32).to(tl.float32)
                    non_s_mass = tl.where(hm0, non_s_mass / omb0_safe, zero_f32).to(tl.float32)
                    log_M = tl.where(hm0, log_M - tl.log(omb0_safe), log_M).to(tl.float32)
                    rem_k = rem_k & (ck != c0)

                # Round 1 (c1)
                q_rem1 = tl.sum(tl.where(rem_k, qk, zero_f32), axis=0).to(tl.float32)
                qb1 = tl.where(rem_k & (q_rem1 > 0.0), qk / tl.maximum(q_rem1, eps_f32), zero_f32).to(tl.float32)
                tp_c1 = tl.sum(tl.where(ck == c1, tp_k, zero_f32), axis=0).to(tl.float32)
                qb_c1 = tl.sum(tl.where(ck == c1, qb1, zero_f32), axis=0).to(tl.float32)
                u1_r = tl_rand32(spec_step_seed(base_seed, 4), step_pos, False)
                try1 = has1 & (~take0) & (qb_c1 > 0.0)
                take1 = try1 & ((u1_r * qb_c1) < tp_c1)
                if try1 & (~take1):
                    rem_tp1 = tl.maximum(zero_f32, tp_k - qb1).to(tl.float32)
                    omb1 = (tl.sum(rem_tp1, axis=0) + non_s_mass).to(tl.float32)
                    hm1 = omb1 > 1e-30
                    omb1_safe = tl.where(hm1, omb1, one_f32).to(tl.float32)
                    tp_k = tl.where(hm1, rem_tp1 / omb1_safe, zero_f32).to(tl.float32)
                    non_s_mass = tl.where(hm1, non_s_mass / omb1_safe, zero_f32).to(tl.float32)
                    log_M = tl.where(hm1, log_M - tl.log(omb1_safe), log_M).to(tl.float32)
                    rem_k = rem_k & (ck != c1)

                # Round 2 (c2)
                q_rem2 = tl.sum(tl.where(rem_k, qk, zero_f32), axis=0).to(tl.float32)
                qb2 = tl.where(rem_k & (q_rem2 > 0.0), qk / tl.maximum(q_rem2, eps_f32), zero_f32).to(tl.float32)
                tp_c2 = tl.sum(tl.where(ck == c2, tp_k, zero_f32), axis=0).to(tl.float32)
                qb_c2 = tl.sum(tl.where(ck == c2, qb2, zero_f32), axis=0).to(tl.float32)
                u2_r = tl_rand32(spec_step_seed(base_seed, 8), step_pos, False)
                try2 = has2 & try1 & (~take1) & (qb_c2 > 0.0)
                take2 = try2 & ((u2_r * qb_c2) < tp_c2)
                if try2 & (~take2):
                    rem_tp2 = tl.maximum(zero_f32, tp_k - qb2).to(tl.float32)
                    omb2 = (tl.sum(rem_tp2, axis=0) + non_s_mass).to(tl.float32)
                    hm2 = omb2 > 1e-30
                    omb2_safe = tl.where(hm2, omb2, one_f32).to(tl.float32)
                    tp_k = tl.where(hm2, rem_tp2 / omb2_safe, zero_f32).to(tl.float32)
                    non_s_mass = tl.where(hm2, non_s_mass / omb2_safe, zero_f32).to(tl.float32)
                    log_M = tl.where(hm2, log_M - tl.log(omb2_safe), log_M).to(tl.float32)

                take3 = tl.zeros((), dtype=tl.int1)
                if ~(take0 | take1 | take2):
                    keep_k = (ck >= 0) & (tp_k > 1e-38) & (lk > -float("inf"))
                    res_lk = tl.where(
                        keep_k,
                        lse + tl.log(tl.maximum(tp_k, eps_f32)) - log_M,
                        -float("inf"),
                    ).to(tl.float32)
                    g_seed = spec_step_seed(base_seed, 1)
                    cand_v, cand_idx = gumbel_noised_argmax(
                        res_lk,
                        tl.maximum(ck.to(tl.int32), 0),
                        keep_k,
                        g_seed,
                        step_pos,
                        temp_eff,
                        IS_DRAFTING=False,
                        USE_FP64=False,
                        APPLY_TEMPERATURE=False,
                    )
                    cand_tok = tl.sum(tl.where(offs8 == cand_idx, ck, 0), axis=0).to(tl.int64)
                    take_s8 = (cand_v > -float("inf")) & (
                        (tok_g < 0)
                        | (cand_v > raw_vr)
                        | ((cand_v == raw_vr) & (cand_tok < tok_g))
                    )
                    rej_tok = tl.where(
                        take_s8,
                        cand_tok,
                        tl.where(tok_g >= 0, tok_g, tl.maximum(fb_tok, 0)),
                    )
                else:
                    rej_tok = tl.maximum(fb_tok, 0)
            else:
                p0 = tl.where(has0 & (lc0 > -float("inf")), tl.exp(lc0 - lse), 0.0)
                p1 = tl.where(has1 & (lc1 > -float("inf")), tl.exp(lc1 - lse), 0.0)
                p2 = tl.where(has2 & (lc2 > -float("inf")), tl.exp(lc2 - lse), 0.0)
                p3 = tl.where(has3 & (lc3 > -float("inf")), tl.exp(lc3 - lse), 0.0)
                u = tl_rand32(spec_step_seed(base_seed, 0), step_pos, False)
                take0 = has0 & (u < p0)
                take1 = has1 & (~take0) & (u < (p0 + p1))
                take2 = has2 & (~take0) & (~take1) & (u < (p0 + p1 + p2))
                take3 = has3 & (~take0) & (~take1) & (~take2) & (u < (p0 + p1 + p2 + p3))
                rej_tok = tl.where(tok_g >= 0, tok_g, tl.maximum(fb_tok, 0))

        step_ok = take0 | take1 | take2 | take3
        emit_tok = tl.where(
            take0,
            c0,
            tl.where(take1, c1, tl.where(take2, c2, tl.where(take3, c3, rej_tok))),
        )
        win_row = tl.where(
            take0,
            r0,
            tl.where(take1, r1, tl.where(take2, r2, tl.where(take3, r3, cur))),
        )
        tl.store(sampled_ptr + req * sampled_stride + acc, emit_tok.to(tl.int64), mask=alive)

        next_acc = tl.where(step_ok, acc + 1, acc)
        tl.store(
            accepted_nodes_ptr + req * nodes_stride + next_acc,
            win_row,
            mask=step_ok,
        )
        moved = step_ok & (win_row != next_acc)
        if moved & (n_moves < 3):
            tl.store(move_src_ptr + req * 3 + n_moves, win_row)
            tl.store(move_dst_ptr + req * 3 + n_moves, next_acc)
        n_moves = tl.where(moved, tl.minimum(n_moves + 1, 3), n_moves)

        cur = win_row
        acc = next_acc
        alive = step_ok

    safe_leaf = tl.minimum(cur, max_node)
    _lse_l, _l0_l, _l1_l, _l2_l, _l3_l, _rv_l, tok_leaf = _combine_multisib_prob_pack_row(
        gathered_pack_ptr,
        l_start + safe_leaf,
        pack_stride,
        alive,
        TP_SIZE,
    )
    tl.store(
        sampled_ptr + req * sampled_stride + acc,
        tl.maximum(tok_leaf, 0),
        mask=alive,
    )
    tl.store(num_sampled_ptr + req, acc + 1)
    tl.store(off_trunk_moves_ptr + req, n_moves)
    if UPDATE_DCS:
        if past_prefill & (n_nodes > 1) & (n_nodes <= 8) & (state >= 0):
            trunk_drafts = tl.maximum(n_nodes - ydrop - 1, 1)
            step_alpha = tl.clamp(
                acc.to(tl.float32) / trunk_drafts.to(tl.float32),
                0.0,
                1.0,
            )
            old_a = tl.load(dcs_ema_ptr + state * 2 + 0)
            old_r = tl.load(dcs_ema_ptr + state * 2 + 1)
            new_a = tl.where(
                n_moves > 0,
                old_a,
                dcs_decay * old_a + (1.0 - dcs_decay) * step_alpha,
            )
            step_rescue = tl.where(
                n_moves > 0,
                tl.full((), 1.0, dtype=tl.float32),
                tl.zeros((), dtype=tl.float32),
            )
            new_r = tl.where(
                ydrop > 0,
                dcs_decay * old_r + (1.0 - dcs_decay) * step_rescue,
                old_r,
            ).to(tl.float32)
            tl.store(dcs_ema_ptr + state * 2 + 0, new_a.to(tl.float32))
            tl.store(dcs_ema_ptr + state * 2 + 1, new_r)


# =============================================================================
# 4. Legacy 64 B/row Sparse Top-8 Kernels (Preserved for Sparse Prob Draft)
# =============================================================================


@triton.jit
def _resolve_tp_local_row_meta(
    row_i32,
    num_reqs,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    positions_ptr,
    input_ids_ptr,
    next_primary_ptr,
    next_primary_row_ptr,
    next_alt_ptr,
    next_alt_row_ptr,
    IS_YTREE: tl.constexpr,
):
    lo = tl.zeros((), dtype=tl.int32)
    hi = num_reqs
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        c_mid = tl.load(
            cu_num_logits_ptr + mid, mask=mid <= num_reqs, other=0x7FFFFFFF
        )
        take_hi = c_mid <= row_i32
        lo = tl.where(take_hi, mid, lo)
        hi = tl.where(take_hi, hi, mid)
    req = lo
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = tl.maximum(l_end - l_start, 1)
    local_u = row_i32 - l_start

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    first_tok_row = q_end - n_nodes
    tok_row = tl.maximum(first_tok_row + local_u, q_start)

    state = tl.load(idx_mapping_ptr + req)
    step_pos = tl.load(positions_ptr + tok_row).to(tl.int64)

    if IS_YTREE:
        p_row = tl.load(next_primary_row_ptr + row_i32)
        p_raw = tl.load(next_primary_ptr + row_i32)
        has_p = (p_raw >= 0) & (p_row > local_u)
        p_tok = tl.where(has_p, p_raw, -1)
        a_row = tl.load(next_alt_row_ptr + row_i32)
        a_raw = tl.load(next_alt_ptr + row_i32)
        has_a = has_p & (a_raw >= 0) & (a_row > local_u) & (a_raw != p_tok)
        a_tok = tl.where(has_a, a_raw, -1)
    else:
        prefill_len = tl.load(prefill_len_ptr + state)
        root_pos = tl.load(positions_ptr + tl.maximum(first_tok_row, q_start))
        past_prefill = root_pos >= prefill_len
        p_row = local_u + 1
        has_p = past_prefill & (p_row < n_nodes)
        safe_q = first_tok_row + tl.minimum(p_row, n_nodes - 1)
        p_tok = tl.where(
            has_p, tl.load(input_ids_ptr + safe_q, mask=has_p, other=-1), -1
        )
        a_tok = tl.zeros((), dtype=tl.int32) - 1

    return state, step_pos, p_tok, a_tok, local_u, has_p


@triton.jit
def _tp_local_stochastic_block_kernel(
    local_logits_ptr,
    logits_stride,
    bmax_ptr,
    bsum_ptr,
    gval_b_ptr,
    gtok_b_ptr,
    gval_r_ptr,
    gtok_r_ptr,
    blk_stride,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    positions_ptr,
    input_ids_ptr,
    seeds_ptr,
    temperature_ptr,
    next_primary_ptr,
    next_primary_row_ptr,
    next_alt_ptr,
    next_alt_row_ptr,
    sparse_ids_ptr,
    sparse_chosen_prob_ptr,
    sparse_chosen_id_ptr,
    num_reqs,
    vocab_start,
    valid_vocab,
    VOCAB_BLOCK: tl.constexpr,
    IS_YTREE: tl.constexpr,
    HAS_SPARSE_TOP8: tl.constexpr = False,
):
    row_i32 = tl.program_id(0)
    row = row_i32.to(tl.int64)
    blk = tl.program_id(1)

    state, step_pos, p_tok, a_tok, local_u, has_p = _resolve_tp_local_row_meta(
        row_i32,
        num_reqs,
        cu_num_logits_ptr,
        query_start_loc_ptr,
        idx_mapping_ptr,
        prefill_len_ptr,
        positions_ptr,
        input_ids_ptr,
        next_primary_ptr,
        next_primary_row_ptr,
        next_alt_ptr,
        next_alt_row_ptr,
        IS_YTREE=IS_YTREE,
    )

    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    temp = tl.maximum(raw_temp, 1e-6)
    inv_temp = tl.where(is_greedy, 1.0, 1.0 / temp)
    base_seed = tl.load(seeds_ptr + state)

    local_offs = blk * VOCAB_BLOCK + tl.arange(0, VOCAB_BLOCK)
    m = local_offs < valid_vocab
    global_offs = vocab_start + local_offs

    vals = tl.load(
        local_logits_ptr + row * logits_stride + local_offs,
        mask=m,
        other=-float("inf"),
    ).to(tl.float32)
    vals = vals * inv_temp
    vals = tl.where(vals != vals, -float("inf"), vals)

    bmax = tl.max(vals, axis=0)
    bsum = tl.where(bmax > -float("inf"), tl.sum(tl.exp(vals - bmax), axis=0), 0.0)

    if is_greedy:
        li_g = tl.min(
            tl.where(m & (vals == bmax), tl.arange(0, VOCAB_BLOCK), VOCAB_BLOCK),
            axis=0,
        )
        li_g = tl.where(bmax > -float("inf"), li_g, 0)
        bv_b = bmax
        bi_b = (vocab_start + blk * VOCAB_BLOCK + li_g).to(tl.int32)
        bv_r = bv_b
        bi_r = bi_b
    else:
        g_seed = spec_step_seed(base_seed, 1)
        bv_b, li_b = gumbel_noised_argmax(
            vals,
            global_offs,
            m,
            g_seed,
            step_pos,
            temp,
            IS_DRAFTING=False,
            USE_FP64=False,
            APPLY_TEMPERATURE=False,
        )
        bi_b = (vocab_start + blk * VOCAB_BLOCK + li_b).to(tl.int32)
        if HAS_SPARSE_TOP8:
            in_dfly = (
                (not IS_YTREE)
                & has_p
                & (state >= 0)
                & (local_u >= 0)
                & (local_u < 7)
            )
            q_off = (
                tl.maximum(state, 0).to(tl.int64) * 7
                + tl.minimum(tl.maximum(local_u, 0), 6).to(tl.int64)
            )
            q_chosen = tl.load(
                sparse_chosen_prob_ptr + q_off, mask=in_dfly, other=0.0
            ).to(tl.float32)
            q_cid = tl.load(
                sparse_chosen_id_ptr + q_off, mask=in_dfly, other=-1
            ).to(tl.int32)
            use_sparse = in_dfly & (q_chosen > 0.0) & (p_tok == q_cid)
        else:
            use_sparse = False
            q_off = tl.zeros((), dtype=tl.int64)

        if HAS_SPARSE_TOP8 and use_sparse:
            base8 = q_off * 8
            c0 = tl.load(sparse_ids_ptr + base8 + 0)
            c1 = tl.load(sparse_ids_ptr + base8 + 1)
            c2 = tl.load(sparse_ids_ptr + base8 + 2)
            c3 = tl.load(sparse_ids_ptr + base8 + 3)
            c4 = tl.load(sparse_ids_ptr + base8 + 4)
            c5 = tl.load(sparse_ids_ptr + base8 + 5)
            c6 = tl.load(sparse_ids_ptr + base8 + 6)
            c7 = tl.load(sparse_ids_ptr + base8 + 7)
            hit_s8 = (
                ((c0 >= 0) & (bi_b == c0))
                | ((c1 >= 0) & (bi_b == c1))
                | ((c2 >= 0) & (bi_b == c2))
                | ((c3 >= 0) & (bi_b == c3))
                | ((c4 >= 0) & (bi_b == c4))
                | ((c5 >= 0) & (bi_b == c5))
                | ((c6 >= 0) & (bi_b == c6))
                | ((c7 >= 0) & (bi_b == c7))
            )
            if hit_s8:
                is_c8 = (
                    ((c0 >= 0) & (global_offs == c0))
                    | ((c1 >= 0) & (global_offs == c1))
                    | ((c2 >= 0) & (global_offs == c2))
                    | ((c3 >= 0) & (global_offs == c3))
                    | ((c4 >= 0) & (global_offs == c4))
                    | ((c5 >= 0) & (global_offs == c5))
                    | ((c6 >= 0) & (global_offs == c6))
                    | ((c7 >= 0) & (global_offs == c7))
                )
                vals_r = tl.where(is_c8, -float("inf"), vals)
                bv_r, li_r = gumbel_noised_argmax(
                    vals_r,
                    global_offs,
                    m,
                    g_seed,
                    step_pos,
                    temp,
                    IS_DRAFTING=False,
                    USE_FP64=False,
                    APPLY_TEMPERATURE=False,
                )
                bi_r = tl.where(
                    bv_r > -float("inf"),
                    (vocab_start + blk * VOCAB_BLOCK + li_r).to(tl.int32),
                    -1,
                )
            else:
                bv_r = bv_b
                bi_r = tl.where(bv_b > -float("inf"), bi_b, -1)
        else:
            hit_mask = ((p_tok >= 0) & (bi_b == p_tok)) | ((a_tok >= 0) & (bi_b == a_tok))
            if hit_mask:
                vals_r = tl.where(
                    (global_offs == p_tok) | (global_offs == a_tok),
                    -float("inf"),
                    vals,
                )
                bv_r, li_r = gumbel_noised_argmax(
                    vals_r,
                    global_offs,
                    m,
                    g_seed,
                    step_pos,
                    temp,
                    IS_DRAFTING=False,
                    USE_FP64=False,
                    APPLY_TEMPERATURE=False,
                )
                bi_r = tl.where(
                    bv_r > -float("inf"),
                    (vocab_start + blk * VOCAB_BLOCK + li_r).to(tl.int32),
                    -1,
                )
            else:
                bv_r = bv_b
                bi_r = tl.where(bv_b > -float("inf"), bi_b, -1)

    out_idx = row * blk_stride + blk
    tl.store(bmax_ptr + out_idx, bmax)
    tl.store(bsum_ptr + out_idx, bsum)
    tl.store(gval_b_ptr + out_idx, bv_b)
    tl.store(gtok_b_ptr + out_idx, bi_b)
    tl.store(gval_r_ptr + out_idx, bv_r)
    tl.store(gtok_r_ptr + out_idx, bi_r)


@triton.jit
def _tp_local_stochastic_pack_kernel(
    local_logits_ptr,
    logits_stride,
    bmax_ptr,
    bsum_ptr,
    gval_b_ptr,
    gtok_b_ptr,
    gval_r_ptr,
    gtok_r_ptr,
    blk_stride,
    pack_out_ptr,
    pack_stride,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    positions_ptr,
    input_ids_ptr,
    temperature_ptr,
    next_primary_ptr,
    next_primary_row_ptr,
    next_alt_ptr,
    next_alt_row_ptr,
    sparse_ids_ptr,
    sparse_chosen_prob_ptr,
    sparse_chosen_id_ptr,
    num_reqs,
    vocab_start,
    valid_vocab,
    num_shard_blks,
    PADDED_BLOCKS: tl.constexpr,
    IS_YTREE: tl.constexpr,
    HAS_SPARSE_TOP8: tl.constexpr = False,
):
    row_i32 = tl.program_id(0)
    row = row_i32.to(tl.int64)

    state, _step_pos, p_tok, a_tok, local_u, has_p = _resolve_tp_local_row_meta(
        row_i32,
        num_reqs,
        cu_num_logits_ptr,
        query_start_loc_ptr,
        idx_mapping_ptr,
        prefill_len_ptr,
        positions_ptr,
        input_ids_ptr,
        next_primary_ptr,
        next_primary_row_ptr,
        next_alt_ptr,
        next_alt_row_ptr,
        IS_YTREE=IS_YTREE,
    )

    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    temp = tl.maximum(raw_temp, 1e-6)
    inv_temp = tl.where(is_greedy, 1.0, 1.0 / temp)

    blk_offs = tl.arange(0, PADDED_BLOCKS)
    b_mask = blk_offs < num_shard_blks
    base_b = row * blk_stride + blk_offs

    bmaxs = tl.load(bmax_ptr + base_b, mask=b_mask, other=-float("inf"))
    bsums = tl.load(bsum_ptr + base_b, mask=b_mask, other=0.0)
    shard_max = tl.max(bmaxs, axis=0)
    shard_sum = tl.where(
        shard_max > -float("inf"),
        tl.sum(
            tl.where(bmaxs > -float("inf"), bsums * tl.exp(bmaxs - shard_max), 0.0),
            axis=0,
        ),
        0.0,
    )

    gvb = tl.load(gval_b_ptr + base_b, mask=b_mask, other=-float("inf"))
    best_vb = tl.max(gvb, axis=0)
    blk_b = tl.min(
        tl.where(b_mask & (gvb == best_vb), blk_offs, PADDED_BLOCKS),
        axis=0,
    )
    blk_b = tl.where(best_vb > -float("inf"), blk_b, 0)
    best_tb = tl.load(gtok_b_ptr + row * blk_stride + blk_b)

    gvr = tl.load(gval_r_ptr + base_b, mask=b_mask, other=-float("inf"))
    best_vr = tl.max(gvr, axis=0)
    blk_r = tl.min(
        tl.where(b_mask & (gvr == best_vr), blk_offs, PADDED_BLOCKS),
        axis=0,
    )
    best_tr = tl.where(
        best_vr > -float("inf"),
        tl.load(gtok_r_ptr + row * blk_stride + tl.minimum(blk_r, num_shard_blks - 1)),
        -1,
    )

    p_local = p_tok - vocab_start
    p_in_shard = (p_tok >= vocab_start) & (p_local < valid_vocab)
    lp = tl.load(
        local_logits_ptr + row * logits_stride + tl.maximum(p_local, 0),
        mask=p_in_shard,
        other=-float("inf"),
    ).to(tl.float32)
    lp = tl.where(p_in_shard & (lp == lp), lp * inv_temp, -float("inf"))

    a_local = a_tok - vocab_start
    a_in_shard = (a_tok >= vocab_start) & (a_local < valid_vocab)
    la = tl.load(
        local_logits_ptr + row * logits_stride + tl.maximum(a_local, 0),
        mask=a_in_shard,
        other=-float("inf"),
    ).to(tl.float32)
    la = tl.where(a_in_shard & (la == la), la * inv_temp, -float("inf"))

    p_base = pack_out_ptr + row * pack_stride
    tl.store(p_base + 0, shard_max)
    tl.store(p_base + 1, shard_sum)
    tl.store(p_base + 2, lp)
    tl.store(p_base + 3, la)
    tl.store(p_base + 4, best_vb)
    tl.store(p_base + 5, best_tb.to(tl.float32))
    tl.store(p_base + 6, best_vr)
    tl.store(p_base + 7, best_tr.to(tl.float32))

    if HAS_SPARSE_TOP8:
        in_dfly = (
            (not is_greedy)
            & (not IS_YTREE)
            & has_p
            & (state >= 0)
            & (local_u >= 0)
            & (local_u < 7)
        )
        q_off = (
            tl.maximum(state, 0).to(tl.int64) * 7
            + tl.minimum(tl.maximum(local_u, 0), 6).to(tl.int64)
        )
        q_chosen = tl.load(
            sparse_chosen_prob_ptr + q_off, mask=in_dfly, other=0.0
        ).to(tl.float32)
        q_cid = tl.load(
            sparse_chosen_id_ptr + q_off, mask=in_dfly, other=-1
        ).to(tl.int32)
        use_sparse = in_dfly & (q_chosen > 0.0) & (p_tok == q_cid)
        offs8 = tl.arange(0, 8)
        ck = tl.load(sparse_ids_ptr + q_off * 8 + offs8, mask=use_sparse, other=-1)
        ck_local = ck - vocab_start
        ck_in = use_sparse & (ck >= vocab_start) & (ck_local < valid_vocab)
        lk = tl.load(
            local_logits_ptr + row * logits_stride + tl.maximum(ck_local, 0),
            mask=ck_in,
            other=-float("inf"),
        ).to(tl.float32)
        lk = tl.where(ck_in & (lk == lk), lk * inv_temp, -float("inf"))
        tl.store(p_base + 8 + offs8, lk)


@triton.jit
def _combine_stochastic_pack_row(
    pack_ptr,
    row_idx,
    pack_stride,
    valid,
    PACK_WIDTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
):
    base = pack_ptr + tl.cast(row_idx, tl.int64) * pack_stride
    gmax = tl.load(base + 0, mask=valid, other=-float("inf"))
    lp = tl.load(base + 2, mask=valid, other=-float("inf"))
    la = tl.load(base + 3, mask=valid, other=-float("inf"))
    best_vb = tl.load(base + 4, mask=valid, other=-float("inf"))
    best_tb = tl.load(base + 5, mask=valid, other=0.0).to(tl.int32)
    best_vr = tl.load(base + 6, mask=valid, other=-float("inf"))
    best_tr = tl.load(base + 7, mask=valid, other=-1.0).to(tl.int32)

    for r in tl.static_range(1, TP_SIZE):
        off = r * PACK_WIDTH
        m_r = tl.load(base + off + 0, mask=valid, other=-float("inf"))
        lp_r = tl.load(base + off + 2, mask=valid, other=-float("inf"))
        la_r = tl.load(base + off + 3, mask=valid, other=-float("inf"))
        vb_r = tl.load(base + off + 4, mask=valid, other=-float("inf"))
        tb_r = tl.load(base + off + 5, mask=valid, other=0.0).to(tl.int32)
        vr_r = tl.load(base + off + 6, mask=valid, other=-float("inf"))
        tr_r = tl.load(base + off + 7, mask=valid, other=-1.0).to(tl.int32)

        gmax = tl.maximum(gmax, m_r)
        lp = tl.maximum(lp, lp_r)
        la = tl.maximum(la, la_r)

        take_b = (vb_r > best_vb) | ((vb_r == best_vb) & (tb_r < best_tb))
        best_vb = tl.where(take_b, vb_r, best_vb)
        best_tb = tl.where(take_b, tb_r, best_tb)

        take_r = (tr_r >= 0) & (
            (best_tr < 0)
            | (vr_r > best_vr)
            | ((vr_r == best_vr) & (tr_r < best_tr))
        )
        best_vr = tl.where(take_r, vr_r, best_vr)
        best_tr = tl.where(take_r, tr_r, best_tr)

    gsum = tl.zeros((), dtype=tl.float32)
    for r in tl.static_range(0, TP_SIZE):
        off = r * PACK_WIDTH
        m_r = tl.load(base + off + 0, mask=valid, other=-float("inf"))
        s_r = tl.load(base + off + 1, mask=valid, other=0.0)
        gsum += tl.where(
            valid & (gmax > -float("inf")) & (m_r > -float("inf")),
            s_r * tl.exp(m_r - gmax),
            0.0,
        )
    lse = tl.where(gmax > -float("inf"), gmax + tl.log(gsum), 0.0)
    has_r = (best_tr >= 0) & (best_vr > -float("inf"))
    raw_vr = tl.where(has_r, best_vr, -float("inf"))
    raw_tr = tl.where(has_r, best_tr, -1)
    return lse, lp, la, best_tb.to(tl.int64), raw_vr, raw_tr.to(tl.int64)


@triton.jit
def _stochastic_tp_local_verify_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    accepted_nodes_ptr,
    nodes_stride,
    alt_branch_won_ptr,
    gathered_pack_ptr,
    pack_stride,
    input_ids_ptr,
    positions_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    seeds_ptr,
    temperature_ptr,
    next_primary_ptr,
    next_primary_row_ptr,
    next_alt_ptr,
    next_alt_row_ptr,
    sparse_ids_ptr,
    sparse_probs_ptr,
    sparse_chosen_prob_ptr,
    sparse_chosen_id_ptr,
    IS_YTREE: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    PACK_WIDTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
    HAS_SPARSE_TOP8: tl.constexpr = False,
    dcs_ema_ptr=None,
    dcs_decay=0.85,
    UPDATE_DCS: tl.constexpr = False,
):
    req = tl.program_id(0)
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = l_end - l_start
    max_node = tl.maximum(n_nodes - 1, 0)

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    first_tok_row = q_end - n_nodes
    state = tl.load(idx_mapping_ptr + req)
    prefill_len = tl.load(prefill_len_ptr + state)
    root_pos = tl.load(positions_ptr + tl.maximum(first_tok_row, q_start))
    past_prefill = root_pos >= prefill_len

    base_seed = tl.load(seeds_ptr + state)
    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0

    for col in tl.static_range(0, MAX_DEPTH + 1):
        tl.store(sampled_ptr + req * sampled_stride + col, -1)

    cur = tl.zeros((), dtype=tl.int32)
    acc = tl.zeros((), dtype=tl.int32)
    took_alt = tl.zeros((), dtype=tl.int32)
    alive = n_nodes > 0
    if IS_YTREE:
        tl.store(accepted_nodes_ptr + req * nodes_stride + 0, 0)

    for _ in tl.static_range(0, MAX_DEPTH):
        safe_cur = tl.minimum(cur, max_node)
        g_cur = l_start + safe_cur
        lse, lp, la, tok_bonus, raw_vr, raw_tr = _combine_stochastic_pack_row(
            gathered_pack_ptr,
            g_cur,
            pack_stride,
            alive,
            PACK_WIDTH,
            TP_SIZE,
        )
        if IS_YTREE:
            p_tok = tl.load(next_primary_ptr + g_cur, mask=alive, other=-1).to(tl.int64)
            p_row = tl.load(next_primary_row_ptr + g_cur, mask=alive, other=-1)
            a_tok = tl.load(next_alt_ptr + g_cur, mask=alive, other=-1).to(tl.int64)
            a_row = tl.load(next_alt_row_ptr + g_cur, mask=alive, other=-1)
        else:
            p_row = cur + 1
            has_p_lin = past_prefill & (p_row < n_nodes)
            safe_q = first_tok_row + tl.minimum(p_row, max_node)
            p_tok = tl.where(
                has_p_lin,
                tl.load(input_ids_ptr + safe_q, mask=alive & has_p_lin, other=-1).to(tl.int64),
                -1,
            )
            p_row = tl.where(has_p_lin, p_row, -1)
            a_tok = tl.zeros((), dtype=tl.int64) - 1
            a_row = tl.zeros((), dtype=tl.int32) - 1

        has_edge = alive & (p_tok >= 0) & (p_row > cur)
        has_alt = has_edge & (a_tok >= 0) & (a_row > cur) & (a_tok != p_tok)

        if is_greedy:
            take_p = has_edge & (tok_bonus == p_tok)
            take_a = has_alt & (~take_p) & (tok_bonus == a_tok)
            rej_tok = tok_bonus
        else:
            p1 = tl.where(has_edge & (lp > -float("inf")), tl.exp(lp - lse), 0.0)
            p2 = tl.where(has_alt & (la > -float("inf")), tl.exp(la - lse), 0.0)
            tok_pos_row = tl.maximum(first_tok_row + safe_cur, q_start)
            step_pos = tl.load(positions_ptr + tok_pos_row, mask=alive, other=0).to(tl.int64)
            u = tl_rand32(spec_step_seed(base_seed, 0), step_pos, False)

            if HAS_SPARSE_TOP8:
                in_dfly = (
                    (not IS_YTREE)
                    & has_edge
                    & (state >= 0)
                    & (cur >= 0)
                    & (cur < 7)
                )
                q_off = (
                    tl.maximum(state, 0).to(tl.int64) * 7
                    + tl.minimum(tl.maximum(cur, 0), 6).to(tl.int64)
                )
                q_chosen = tl.load(
                    sparse_chosen_prob_ptr + q_off, mask=in_dfly, other=0.0
                ).to(tl.float32)
                q_cid = tl.load(
                    sparse_chosen_id_ptr + q_off, mask=in_dfly, other=-1
                ).to(tl.int64)
                use_sparse = in_dfly & (q_chosen > 0.0) & (p_tok == q_cid)
            else:
                use_sparse = False
                q_off = tl.zeros((), dtype=tl.int64)
                q_chosen = tl.zeros((), dtype=tl.float32)

            p1_acc = tl.where(
                use_sparse,
                tl.minimum(1.0, p1 / tl.maximum(q_chosen, 1e-38)),
                p1,
            )
            take_p = has_edge & (u < p1_acc)
            take_a = (~use_sparse) & has_alt & (~take_p) & (u < (p1 + p2))

            if HAS_SPARSE_TOP8 and (use_sparse & (~take_p)):
                offs8 = tl.arange(0, 8)
                g_base = gathered_pack_ptr + tl.cast(g_cur, tl.int64) * pack_stride
                lk = tl.load(g_base + 8 + offs8)
                for r in tl.static_range(1, TP_SIZE):
                    lk = tl.maximum(lk, tl.load(g_base + r * PACK_WIDTH + 8 + offs8))
                ck = tl.load(sparse_ids_ptr + q_off * 8 + offs8)
                qk = tl.load(sparse_probs_ptr + q_off * 8 + offs8)
                valid_k = (ck >= 0) & (qk > 0.0) & (lk > -float("inf"))
                log_pk = lk - lse
                log_qk = tl.log(tl.maximum(qk, 1e-38))
                ratio_k = tl.exp(log_qk - log_pk)
                keep_k = valid_k & (ratio_k < 1.0)
                res_lk = tl.where(
                    keep_k,
                    lk + tldevice.log1p(-tl.minimum(ratio_k, 1.0)).to(tl.float32),
                    -float("inf"),
                )
                g_seed = spec_step_seed(base_seed, 1)
                temp_eff = tl.maximum(raw_temp, 1e-6)
                cand_v, cand_idx = gumbel_noised_argmax(
                    res_lk,
                    tl.maximum(ck, 0),
                    keep_k,
                    g_seed,
                    step_pos,
                    temp_eff,
                    IS_DRAFTING=False,
                    USE_FP64=False,
                    APPLY_TEMPERATURE=False,
                )
                cand_tok = tl.sum(
                    tl.where(offs8 == cand_idx, ck, 0), axis=0
                ).to(tl.int64)
                take_c8 = (cand_v > -float("inf")) & (
                    (raw_tr < 0)
                    | (cand_v > raw_vr)
                    | ((cand_v == raw_vr) & (cand_tok < raw_tr))
                )
                tok_resid = tl.where(
                    take_c8,
                    cand_tok,
                    tl.where(raw_tr >= 0, raw_tr, tok_bonus),
                )
            else:
                tok_resid = tl.where(raw_tr >= 0, raw_tr, tok_bonus)
            rej_tok = tl.where(has_edge, tok_resid, tok_bonus)

        step_ok = take_p | take_a
        emit_tok = tl.where(take_p, p_tok, tl.where(take_a, a_tok, rej_tok))
        tl.store(sampled_ptr + req * sampled_stride + acc, emit_tok.to(tl.int64), mask=alive)

        next_cur = tl.where(take_p, p_row, tl.where(take_a, a_row, cur))
        next_acc = tl.where(step_ok, acc + 1, acc)
        if IS_YTREE:
            tl.store(
                accepted_nodes_ptr + req * nodes_stride + next_acc,
                next_cur,
                mask=step_ok,
            )
        cur = next_cur
        acc = next_acc
        took_alt = tl.where(take_a, 1, took_alt)
        alive = step_ok

    safe_leaf = tl.minimum(cur, max_node)
    _lse_l, _lp_l, _la_l, tok_leaf, _vr_l, _tr_l = _combine_stochastic_pack_row(
        gathered_pack_ptr,
        l_start + safe_leaf,
        pack_stride,
        alive,
        PACK_WIDTH,
        TP_SIZE,
    )
    tl.store(sampled_ptr + req * sampled_stride + acc, tok_leaf, mask=alive)
    tl.store(num_sampled_ptr + req, acc + 1)
    if IS_YTREE:
        tl.store(alt_branch_won_ptr + req, took_alt)
    if UPDATE_DCS:
        if past_prefill & (n_nodes > 1) & (n_nodes <= 8) & (state >= 0):
            step_alpha = tl.clamp(
                acc.to(tl.float32) / tl.maximum(n_nodes - 1, 1).to(tl.float32),
                0.0,
                1.0,
            )
            old_a = tl.load(dcs_ema_ptr + state * 2 + 0)
            tl.store(
                dcs_ema_ptr + state * 2 + 0,
                dcs_decay * old_a + (1.0 - dcs_decay) * step_alpha,
            )


# =============================================================================
# 5. Full-Vocab Multi-Request (`C <= 4`) Multi-Sibling Stochastic Fallback
# =============================================================================


@triton.jit
def _sparkspec_full_lse_block_kernel(
    logits_ptr,
    logits_stride,
    local_max_ptr,
    local_sumexp_ptr,
    local_arg_ptr,          # int32 [num_logits, num_blocks] (exact tie-broken argmax for T=0 rows!)
    local_stride,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temperature_ptr,
    num_reqs,
    vocab_size,
    VOCAB_BLOCK: tl.constexpr,
    APPLY_TEMP: tl.constexpr,
):
    row_i32 = tl.program_id(0)
    row = row_i32.to(tl.int64)
    blk = tl.program_id(1)
    offs = blk * VOCAB_BLOCK + tl.arange(0, VOCAB_BLOCK)
    m = offs < vocab_size
    vals = tl.load(
        logits_ptr + row * logits_stride + offs, mask=m, other=-float("inf")
    ).to(tl.float32)
    if APPLY_TEMP:
        lo = tl.zeros((), dtype=tl.int32)
        hi = num_reqs
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            c_mid = tl.load(
                cu_num_logits_ptr + mid, mask=mid <= num_reqs, other=0x7FFFFFFF
            )
            take_hi = c_mid <= row_i32
            lo = tl.where(take_hi, mid, lo)
            hi = tl.where(take_hi, hi, mid)
        state = tl.load(idx_mapping_ptr + lo)
        raw_t = tl.load(temperature_ptr + state).to(tl.float32)
        inv_t = tl.where(raw_t <= 0.0, 1.0, 1.0 / tl.maximum(raw_t, 1e-6))
        vals = vals * inv_t
    vals = tl.where(vals != vals, -float("inf"), vals)
    bmax = tl.max(vals, axis=0)
    bsum = tl.where(bmax > -float("inf"), tl.sum(tl.exp(vals - bmax), axis=0), 0.0)
    li_g = tl.min(
        tl.where(m & (vals == bmax), tl.arange(0, VOCAB_BLOCK), VOCAB_BLOCK),
        axis=0,
    )
    barg = tl.where(bmax > -float("inf"), blk * VOCAB_BLOCK + li_g, -1).to(tl.int32)
    out_idx = row * local_stride + blk
    tl.store(local_max_ptr + out_idx, bmax)
    tl.store(local_sumexp_ptr + out_idx, bsum)
    tl.store(local_arg_ptr + out_idx, barg)


@triton.jit
def _sparkspec_full_walk_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    accepted_nodes_ptr,
    nodes_stride,
    off_trunk_moves_ptr,
    move_src_ptr,
    move_dst_ptr,
    terminal_row_ptr,
    mask_toks_ptr,          # int32 [num_reqs, 4]
    fb_tok_ptr,             # int32 [num_reqs]
    logits_ptr,
    logits_stride,
    local_max_ptr,
    local_sumexp_ptr,
    local_arg_ptr,
    local_stride,
    child_tok_ptr,
    child_row_ptr,
    child_stride0,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    seeds_ptr,
    temperature_ptr,
    prefix_lens_ptr,
    vocab_num_blocks,
    step_state_ptr=None,
    sparse_ids_ptr=None,
    sparse_probs_ptr=None,
    sparse_chosen_prob_ptr=None,
    sparse_chosen_id_ptr=None,
    res_use_s8_ptr=None,
    res_s8_ids_ptr=None,
    res_s8_logits_ptr=None,
    dcs_ema_ptr=None,
    dcs_decay=0.85,
    prefill_len_ptr=None,
    PADDED_BLOCKS: tl.constexpr = 32,
    MAX_DEPTH: tl.constexpr = 7,
    APPLY_TEMP: tl.constexpr = False,
    HAS_PROB_TREE: tl.constexpr = False,
    UPDATE_DCS: tl.constexpr = False,
    HAS_PREFILL_LEN: tl.constexpr = False,
):
    req = tl.program_id(0)
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = l_end - l_start
    max_node = tl.maximum(n_nodes - 1, 0)
    state = tl.load(idx_mapping_ptr + req)
    base_seed = tl.load(seeds_ptr + state)
    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    inv_temp = (
        tl.where(is_greedy, 1.0, 1.0 / tl.maximum(raw_temp, 1e-6))
        if APPLY_TEMP
        else 1.0
    )
    prefix_len = tl.load(prefix_lens_ptr + req)
    if HAS_PREFILL_LEN:
        prefill_len = tl.load(prefill_len_ptr + state)
        past_prefill = prefix_len >= prefill_len
    else:
        past_prefill = prefix_len >= 0

    for col in tl.static_range(0, MAX_DEPTH + 1):
        tl.store(sampled_ptr + req * sampled_stride + col, -1)
    for b in tl.static_range(0, 4):
        tl.store(mask_toks_ptr + req * 4 + b, -1)
    for m in tl.static_range(0, 3):
        tl.store(move_src_ptr + req * 3 + m, -1)
        tl.store(move_dst_ptr + req * 3 + m, -1)

    cur = tl.zeros((), dtype=tl.int32)
    acc = tl.zeros((), dtype=tl.int32)
    n_moves = tl.zeros((), dtype=tl.int32)
    tm0 = tl.zeros((), dtype=tl.int32) - 1
    tm1 = tl.zeros((), dtype=tl.int32) - 1
    tm2 = tl.zeros((), dtype=tl.int32) - 1
    tm3 = tl.zeros((), dtype=tl.int32) - 1
    fb_tok = tl.zeros((), dtype=tl.int32) - 1
    used_s8 = tl.zeros((), dtype=tl.int32)
    alive = n_nodes > 0
    tl.store(accepted_nodes_ptr + req * nodes_stride + 0, 0)
    if HAS_PROB_TREE or UPDATE_DCS:
        in_yt = (req >= 0) & (req < 4)
        st_b = step_state_ptr + tl.where(in_yt, req, 0) * 8
        yd = tl.load(st_b + 0, mask=in_yt, other=0)
        sq = tl.load(st_b + 2, mask=in_yt, other=0)
        trunk_len = tl.where(yd > 0, sq - yd, n_nodes)
    if HAS_PROB_TREE:
        offs8 = tl.arange(0, 8)
        tl.store(res_use_s8_ptr + req, 0)
        tl.store(res_s8_ids_ptr + req * 8 + offs8, -1)
        tl.store(res_s8_logits_ptr + req * 8 + offs8, -float("inf"))

    blk_offs = tl.arange(0, PADDED_BLOCKS)
    blk_mask = blk_offs < vocab_num_blocks

    for _ in tl.static_range(0, MAX_DEPTH):
        safe_cur = tl.minimum(cur, max_node)
        g_cur = l_start + safe_cur
        c_base = g_cur * child_stride0
        c0 = tl.load(child_tok_ptr + c_base + 0, mask=alive, other=-1)
        r0 = tl.load(child_row_ptr + c_base + 0, mask=alive, other=-1)
        c1 = tl.load(child_tok_ptr + c_base + 1, mask=alive, other=-1)
        r1 = tl.load(child_row_ptr + c_base + 1, mask=alive, other=-1)
        c2 = tl.load(child_tok_ptr + c_base + 2, mask=alive, other=-1)
        r2 = tl.load(child_row_ptr + c_base + 2, mask=alive, other=-1)
        c3 = tl.load(child_tok_ptr + c_base + 3, mask=alive, other=-1)
        r3 = tl.load(child_row_ptr + c_base + 3, mask=alive, other=-1)

        has0 = alive & (c0 >= 0) & (r0 > cur)
        has1 = has0 & (c1 >= 0) & (r1 > cur) & (c1 != c0)
        has2 = has1 & (c2 >= 0) & (r2 > cur) & (c2 != c0) & (c2 != c1)
        has3 = has2 & (c3 >= 0) & (r3 > cur) & (c3 != c0) & (c3 != c1) & (c3 != c2)

        maxes = tl.load(
            local_max_ptr + g_cur.to(tl.int64) * local_stride + blk_offs,
            mask=blk_mask & has0,
            other=-float("inf"),
        )
        gmax = tl.max(maxes, axis=0)
        gmax_blk = tl.min(
            tl.where(blk_mask & (maxes == gmax), blk_offs, PADDED_BLOCKS),
            axis=0,
        )
        gmax_blk = tl.where(gmax > -float("inf"), gmax_blk, 0)
        greedy_tok = tl.load(
            local_arg_ptr + g_cur.to(tl.int64) * local_stride + gmax_blk,
            mask=has0,
            other=-1,
        )

        sums = tl.load(
            local_sumexp_ptr + g_cur.to(tl.int64) * local_stride + blk_offs,
            mask=blk_mask & has0 & (~is_greedy),
            other=0.0,
        )
        lse = tl.where(
            gmax > -float("inf"),
            gmax + tl.log(tl.sum(sums * tl.exp(maxes - gmax), axis=0)),
            0.0,
        )

        l0 = tl.load(logits_ptr + g_cur.to(tl.int64) * logits_stride + tl.maximum(c0, 0), mask=has0 & (~is_greedy), other=-float("inf")).to(tl.float32) * inv_temp
        l1 = tl.load(logits_ptr + g_cur.to(tl.int64) * logits_stride + tl.maximum(c1, 0), mask=has1 & (~is_greedy), other=-float("inf")).to(tl.float32) * inv_temp
        l2 = tl.load(logits_ptr + g_cur.to(tl.int64) * logits_stride + tl.maximum(c2, 0), mask=has2 & (~is_greedy), other=-float("inf")).to(tl.float32) * inv_temp
        l3 = tl.load(logits_ptr + g_cur.to(tl.int64) * logits_stride + tl.maximum(c3, 0), mask=has3 & (~is_greedy), other=-float("inf")).to(tl.float32) * inv_temp

        p0 = tl.where(has0 & (~is_greedy) & (l0 > -float("inf")), tl.exp(l0 - lse), 0.0)
        p1 = tl.where(has1 & (~is_greedy) & (l1 > -float("inf")), tl.exp(l1 - lse), 0.0)
        p2 = tl.where(has2 & (~is_greedy) & (l2 > -float("inf")), tl.exp(l2 - lse), 0.0)
        p3 = tl.where(has3 & (~is_greedy) & (l3 > -float("inf")), tl.exp(l3 - lse), 0.0)

        step_pos = (prefix_len + acc).to(tl.int64)
        is_prob_node = tl.zeros((), dtype=tl.int1)
        if HAS_PROB_TREE:
            in_tr = has0 & (~is_greedy) & (state >= 0) & (safe_cur >= 0) & (safe_cur < trunk_len) & (safe_cur < 7)
            q_off = tl.maximum(state, 0).to(tl.int64) * 7 + tl.minimum(tl.maximum(safe_cur, 0), 6).to(tl.int64)
            qc = tl.load(sparse_chosen_prob_ptr + q_off, mask=in_tr, other=0.0).to(tl.float32)
            q_cid = tl.load(sparse_chosen_id_ptr + q_off, mask=in_tr, other=-1).to(tl.int32)
            is_prob_node = in_tr & (qc > 0.0) & (c0 == q_cid)
            if is_prob_node:
                zero_f32 = tl.zeros((), dtype=tl.float32)
                one_f32 = tl.full((), 1.0, dtype=tl.float32)
                eps_f32 = tl.full((), 1e-38, dtype=tl.float32)
                ck = tl.load(sparse_ids_ptr + q_off * 8 + offs8)
                qk = tl.load(sparse_probs_ptr + q_off * 8 + offs8).to(tl.float32)
                lk_s8 = tl.load(
                    logits_ptr + g_cur.to(tl.int64) * logits_stride + tl.maximum(ck, 0),
                    mask=(ck >= 0),
                    other=-float("inf"),
                ).to(tl.float32) * inv_temp
                tp_k = tl.where((ck >= 0) & (lk_s8 > -float("inf")), tl.exp(lk_s8 - lse), zero_f32).to(tl.float32)
                non_s_mass = tl.maximum(zero_f32, one_f32 - tl.sum(tp_k, axis=0)).to(tl.float32)
                rem_k = (ck >= 0) & (qk > 0.0)
                log_M = zero_f32

                qr0 = tl.sum(tl.where(rem_k, qk, zero_f32), axis=0).to(tl.float32)
                qb0 = tl.where(rem_k & (qr0 > 0.0), qk / tl.maximum(qr0, eps_f32), zero_f32).to(tl.float32)
                tp_c0 = tl.sum(tl.where(ck == c0, tp_k, zero_f32), axis=0).to(tl.float32)
                qb_c0 = tl.sum(tl.where(ck == c0, qb0, zero_f32), axis=0).to(tl.float32)
                u0 = tl_rand32(spec_step_seed(base_seed, 0), step_pos, False)
                take0 = has0 & (qb_c0 > 0.0) & ((u0 * qb_c0) < tp_c0)
                if ~take0:
                    rem_tp0 = tl.maximum(zero_f32, tp_k - qb0).to(tl.float32)
                    omb0 = (tl.sum(rem_tp0, axis=0) + non_s_mass).to(tl.float32)
                    hm0 = omb0 > 1e-30
                    omb0_safe = tl.where(hm0, omb0, one_f32).to(tl.float32)
                    tp_k = tl.where(hm0, rem_tp0 / omb0_safe, zero_f32).to(tl.float32)
                    non_s_mass = tl.where(hm0, non_s_mass / omb0_safe, zero_f32).to(tl.float32)
                    log_M = tl.where(hm0, log_M - tl.log(omb0_safe), log_M).to(tl.float32)
                    rem_k = rem_k & (ck != c0)

                qr1 = tl.sum(tl.where(rem_k, qk, zero_f32), axis=0).to(tl.float32)
                qb1 = tl.where(rem_k & (qr1 > 0.0), qk / tl.maximum(qr1, eps_f32), zero_f32).to(tl.float32)
                tp_c1 = tl.sum(tl.where(ck == c1, tp_k, zero_f32), axis=0).to(tl.float32)
                qb_c1 = tl.sum(tl.where(ck == c1, qb1, zero_f32), axis=0).to(tl.float32)
                u1_r = tl_rand32(spec_step_seed(base_seed, 4), step_pos, False)
                try1 = has1 & (~take0) & (qb_c1 > 0.0)
                take1 = try1 & ((u1_r * qb_c1) < tp_c1)
                if try1 & (~take1):
                    rem_tp1 = tl.maximum(zero_f32, tp_k - qb1).to(tl.float32)
                    omb1 = (tl.sum(rem_tp1, axis=0) + non_s_mass).to(tl.float32)
                    hm1 = omb1 > 1e-30
                    omb1_safe = tl.where(hm1, omb1, one_f32).to(tl.float32)
                    tp_k = tl.where(hm1, rem_tp1 / omb1_safe, zero_f32).to(tl.float32)
                    non_s_mass = tl.where(hm1, non_s_mass / omb1_safe, zero_f32).to(tl.float32)
                    log_M = tl.where(hm1, log_M - tl.log(omb1_safe), log_M).to(tl.float32)
                    rem_k = rem_k & (ck != c1)

                qr2 = tl.sum(tl.where(rem_k, qk, zero_f32), axis=0).to(tl.float32)
                qb2 = tl.where(rem_k & (qr2 > 0.0), qk / tl.maximum(qr2, eps_f32), zero_f32).to(tl.float32)
                tp_c2 = tl.sum(tl.where(ck == c2, tp_k, zero_f32), axis=0).to(tl.float32)
                qb_c2 = tl.sum(tl.where(ck == c2, qb2, zero_f32), axis=0).to(tl.float32)
                u2_r = tl_rand32(spec_step_seed(base_seed, 8), step_pos, False)
                try2 = has2 & try1 & (~take1) & (qb_c2 > 0.0)
                take2 = try2 & ((u2_r * qb_c2) < tp_c2)
                if try2 & (~take2):
                    rem_tp2 = tl.maximum(zero_f32, tp_k - qb2).to(tl.float32)
                    omb2 = (tl.sum(rem_tp2, axis=0) + non_s_mass).to(tl.float32)
                    hm2 = omb2 > 1e-30
                    omb2_safe = tl.where(hm2, omb2, one_f32).to(tl.float32)
                    tp_k = tl.where(hm2, rem_tp2 / omb2_safe, zero_f32).to(tl.float32)
                    non_s_mass = tl.where(hm2, non_s_mass / omb2_safe, zero_f32).to(tl.float32)
                    log_M = tl.where(hm2, log_M - tl.log(omb2_safe), log_M).to(tl.float32)
                take3 = tl.zeros((), dtype=tl.int1)
                if ~(take0 | take1 | take2):
                    keep_k = (ck >= 0) & (tp_k > 1e-38) & (lk_s8 > -float("inf"))
                    res_lk = tl.where(keep_k, lse + tl.log(tl.maximum(tp_k, eps_f32)) - log_M, -float("inf")).to(tl.float32)
                    used_s8 = tl.full((), 1, dtype=tl.int32)
                    tl.store(res_s8_ids_ptr + req * 8 + offs8, ck)
                    tl.store(res_s8_logits_ptr + req * 8 + offs8, res_lk)
            else:
                u = tl_rand32(spec_step_seed(base_seed, 0), step_pos, False)
                take0 = has0 & tl.where(is_greedy, greedy_tok == c0, u < p0)
                take1 = has1 & (~take0) & tl.where(is_greedy, greedy_tok == c1, u < (p0 + p1))
                take2 = has2 & (~take0) & (~take1) & tl.where(is_greedy, greedy_tok == c2, u < (p0 + p1 + p2))
                take3 = has3 & (~take0) & (~take1) & (~take2) & tl.where(is_greedy, greedy_tok == c3, u < (p0 + p1 + p2 + p3))
        else:
            u = tl_rand32(spec_step_seed(base_seed, 0), step_pos, False)
            take0 = has0 & tl.where(is_greedy, greedy_tok == c0, u < p0)
            take1 = has1 & (~take0) & tl.where(is_greedy, greedy_tok == c1, u < (p0 + p1))
            take2 = has2 & (~take0) & (~take1) & tl.where(is_greedy, greedy_tok == c2, u < (p0 + p1 + p2))
            take3 = has3 & (~take0) & (~take1) & (~take2) & tl.where(is_greedy, greedy_tok == c3, u < (p0 + p1 + p2 + p3))

        step_ok = take0 | take1 | take2 | take3

        emit_tok = tl.where(
            take0, c0, tl.where(take1, c1, tl.where(take2, c2, c3))
        ).to(tl.int64)
        win_row = tl.where(
            take0, r0, tl.where(take1, r1, tl.where(take2, r2, tl.where(take3, r3, cur)))
        )
        tl.store(sampled_ptr + req * sampled_stride + acc, emit_tok, mask=step_ok)

        rej_here = alive & (~step_ok) & (~is_greedy) & (~is_prob_node)
        f0 = has0 & (l0 > -float("inf"))
        f1 = has1 & (l1 > -float("inf"))
        f2 = has2 & (l2 > -float("inf"))
        f3 = has3 & (l3 > -float("inf"))
        tm0 = tl.where(rej_here & f0, c0, tm0)
        tm1 = tl.where(rej_here & f1, c1, tm1)
        tm2 = tl.where(rej_here & f2, c2, tm2)
        tm3 = tl.where(rej_here & f3, c3, tm3)
        fb_v = tl.where(f0, l0, -float("inf"))
        fb_c = tl.where(f0, c0, -1)
        take_f1 = f1 & (l1 > fb_v)
        fb_v = tl.where(take_f1, l1, fb_v)
        fb_c = tl.where(take_f1, c1, fb_c)
        take_f2 = f2 & (l2 > fb_v)
        fb_v = tl.where(take_f2, l2, fb_v)
        fb_c = tl.where(take_f2, c2, fb_c)
        take_f3 = f3 & (l3 > fb_v)
        fb_c = tl.where(take_f3, c3, fb_c)
        rej_prob_here = alive & (~step_ok) & (~is_greedy) & is_prob_node
        fb_prob = tl.where(greedy_tok >= 0, greedy_tok, fb_c)
        fb_tok = tl.where(rej_here, fb_c, tl.where(rej_prob_here, fb_prob, fb_tok))

        next_acc = tl.where(step_ok, acc + 1, acc)
        tl.store(accepted_nodes_ptr + req * nodes_stride + next_acc, win_row, mask=step_ok)
        moved = step_ok & (win_row != next_acc)
        if moved & (n_moves < 3):
            tl.store(move_src_ptr + req * 3 + n_moves, win_row)
            tl.store(move_dst_ptr + req * 3 + n_moves, next_acc)
        n_moves = tl.where(moved, tl.minimum(n_moves + 1, 3), n_moves)

        cur = win_row
        acc = next_acc
        alive = step_ok

    tl.store(terminal_row_ptr + req, l_start + tl.minimum(cur, max_node))
    tl.store(mask_toks_ptr + req * 4 + 0, tm0)
    tl.store(mask_toks_ptr + req * 4 + 1, tm1)
    tl.store(mask_toks_ptr + req * 4 + 2, tm2)
    tl.store(mask_toks_ptr + req * 4 + 3, tm3)
    tl.store(fb_tok_ptr + req, fb_tok)
    if HAS_PROB_TREE:
        tl.store(res_use_s8_ptr + req, used_s8)
    tl.store(num_sampled_ptr + req, acc + 1)
    tl.store(off_trunk_moves_ptr + req, n_moves)
    if UPDATE_DCS:
        if past_prefill & (n_nodes > 1) & (n_nodes <= 8) & (state >= 0):
            trunk_drafts = tl.maximum(n_nodes - yd - 1, 1)
            step_alpha = tl.clamp(
                acc.to(tl.float32) / trunk_drafts.to(tl.float32),
                0.0,
                1.0,
            )
            old_a = tl.load(dcs_ema_ptr + state * 2 + 0)
            old_r = tl.load(dcs_ema_ptr + state * 2 + 1)
            new_a = tl.where(
                n_moves > 0,
                old_a,
                dcs_decay * old_a + (1.0 - dcs_decay) * step_alpha,
            )
            step_rescue = tl.where(
                n_moves > 0,
                tl.full((), 1.0, dtype=tl.float32),
                tl.zeros((), dtype=tl.float32),
            )
            new_r = tl.where(
                yd > 0,
                dcs_decay * old_r + (1.0 - dcs_decay) * step_rescue,
                old_r,
            ).to(tl.float32)
            tl.store(dcs_ema_ptr + state * 2 + 0, new_a.to(tl.float32))
            tl.store(dcs_ema_ptr + state * 2 + 1, new_r)


@triton.jit
def _sparkspec_full_gumbel_block_kernel(
    logits_ptr,
    logits_stride,
    terminal_row_ptr,
    mask_toks_ptr,
    idx_mapping_ptr,
    seeds_ptr,
    temperature_ptr,
    prefix_lens_ptr,
    num_sampled_ptr,
    block_max_ptr,
    block_arg_ptr,
    blk_stride,
    vocab_size,
    res_use_s8_ptr=None,
    res_s8_ids_ptr=None,
    VOCAB_BLOCK: tl.constexpr = 4096,
    APPLY_TEMP: tl.constexpr = False,
    HAS_PROB_TREE: tl.constexpr = False,
):
    req = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * VOCAB_BLOCK + tl.arange(0, VOCAB_BLOCK)
    m = offs < vocab_size
    row = tl.load(terminal_row_ptr + req).to(tl.int64)
    m0 = tl.load(mask_toks_ptr + req * 4 + 0)
    m1 = tl.load(mask_toks_ptr + req * 4 + 1)
    m2 = tl.load(mask_toks_ptr + req * 4 + 2)
    m3 = tl.load(mask_toks_ptr + req * 4 + 3)

    vals = tl.load(
        logits_ptr + row * logits_stride + offs, mask=m, other=-float("inf")
    ).to(tl.float32)

    state = tl.load(idx_mapping_ptr + req)
    base_seed = tl.load(seeds_ptr + state)
    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    temp = tl.maximum(raw_temp, 1e-6)
    if APPLY_TEMP:
        vals = tl.where(is_greedy, vals, vals * (1.0 / temp))

    is_masked = (offs == m0) | (offs == m1) | (offs == m2) | (offs == m3) | (vals != vals)
    if HAS_PROB_TREE:
        if tl.load(res_use_s8_ptr + req) != 0:
            for k in tl.static_range(0, 8):
                sk = tl.load(res_s8_ids_ptr + req * 8 + k)
                is_masked = is_masked | ((sk >= 0) & (offs == sk))
    vals = tl.where(is_masked, -float("inf"), vals)

    if is_greedy:
        best_val = tl.max(vals, axis=0)
        li_g = tl.min(
            tl.where(m & (vals == best_val), tl.arange(0, VOCAB_BLOCK), VOCAB_BLOCK),
            axis=0,
        )
        local_idx = tl.where(best_val > -float("inf"), li_g, 0)
    else:
        acc = tl.load(num_sampled_ptr + req) - 1
        pos = (tl.load(prefix_lens_ptr + req) + acc).to(tl.int64)
        g_seed = spec_step_seed(base_seed, 1)
        best_val, local_idx = gumbel_noised_argmax(
            vals,
            offs,
            m,
            g_seed,
            pos,
            temp,
            IS_DRAFTING=False,
            USE_FP64=False,
            APPLY_TEMPERATURE=False,
        )
    best_tok = blk * VOCAB_BLOCK + local_idx
    tl.store(block_max_ptr + req * blk_stride + blk, best_val)
    tl.store(block_arg_ptr + req * blk_stride + blk, best_tok.to(tl.int32))


@triton.jit
def _sparkspec_full_gumbel_reduce_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    block_max_ptr,
    block_arg_ptr,
    blk_stride,
    fb_tok_ptr,
    vocab_num_blocks,
    idx_mapping_ptr=None,
    seeds_ptr=None,
    temperature_ptr=None,
    prefix_lens_ptr=None,
    res_use_s8_ptr=None,
    res_s8_ids_ptr=None,
    res_s8_logits_ptr=None,
    PADDED_BLOCKS: tl.constexpr = 32,
    HAS_PROB_TREE: tl.constexpr = False,
):
    req = tl.program_id(0)
    offs = tl.arange(0, PADDED_BLOCKS)
    m = offs < vocab_num_blocks
    vals = tl.load(block_max_ptr + req * blk_stride + offs, mask=m, other=-float("inf"))
    vals = tl.where(vals != vals, -float("inf"), vals)
    best_val = tl.max(vals, axis=0)
    best_blk = tl.min(
        tl.where(m & (vals == best_val), offs, PADDED_BLOCKS),
        axis=0,
    )
    best_blk = tl.where(best_val > -float("inf"), best_blk, 0)
    tok = tl.load(block_arg_ptr + req * blk_stride + best_blk).to(tl.int64)
    acc = tl.load(num_sampled_ptr + req) - 1
    if HAS_PROB_TREE:
        if tl.load(res_use_s8_ptr + req) != 0:
            offs8 = tl.arange(0, 8)
            ck = tl.load(res_s8_ids_ptr + req * 8 + offs8)
            rlk = tl.load(res_s8_logits_ptr + req * 8 + offs8)
            keep_k = (ck >= 0) & (rlk > -float("inf"))
            state = tl.load(idx_mapping_ptr + req)
            base_seed = tl.load(seeds_ptr + state)
            temp_eff = tl.maximum(tl.load(temperature_ptr + state).to(tl.float32), 1e-6)
            pos = (tl.load(prefix_lens_ptr + req) + tl.maximum(acc, 0)).to(tl.int64)
            g_seed = spec_step_seed(base_seed, 1)
            cand_v, cand_idx = gumbel_noised_argmax(
                rlk,
                tl.maximum(ck, 0),
                keep_k,
                g_seed,
                pos,
                temp_eff,
                IS_DRAFTING=False,
                USE_FP64=False,
                APPLY_TEMPERATURE=False,
            )
            cand_tok = tl.sum(tl.where(offs8 == cand_idx, ck, 0), axis=0).to(tl.int64)
            take_s8 = (cand_v > -float("inf")) & (
                (best_val == -float("inf"))
                | (cand_v > best_val)
                | ((cand_v == best_val) & (cand_tok < tok))
            )
            best_val = tl.where(take_s8, cand_v, best_val)
            tok = tl.where(take_s8, cand_tok, tok)
    if best_val == -float("inf"):
        fb = tl.load(fb_tok_ptr + req).to(tl.int64)
        tok = tl.where(fb >= 0, fb, 0)
    if acc >= 0:
        tl.store(sampled_ptr + req * sampled_stride + acc, tok)


# =============================================================================
# 6. Multi-Request (`1 <= C <= 4`) & Multi-Hop (`2x2` Bush) State Compaction
# =============================================================================


@triton.jit
def _compact_ytree_mla_kv_and_state_kernel(
    step_state_ptr,         # int32 [64, 8]
    off_trunk_moves_ptr,    # int32 [num_reqs]
    move_src_ptr,           # int32 [num_reqs, 3]
    move_dst_ptr,           # int32 [num_reqs, 3]
    positions_ptr,          # int64 [num_tokens] (restored to prefix_len + j)
    hidden_ptr,             # bfloat16 [num_tokens, hidden_size]
    hidden_stride0,
    spec_hidden_ptr,        # bfloat16 [num_tokens, hidden_size]
    spec_hidden_stride0,
    hidden_size,
    mla_base_ptrs,          # uint64 [num_mla_layers]
    mla_block_sizes,        # int32 [num_mla_layers]
    mla_block_strides,      # int64 [num_mla_layers]
    mla_row_strides,        # int64 [num_mla_layers]
    mla_slot_ptrs,          # uint64 [num_mla_layers]
    num_mla_layers,
    tail_base_ptrs,         # uint64 [num_tail_layers]
    tail_block_strides,     # int64 [num_tail_layers]
    tail_row_strides,       # int64 [num_tail_layers]
    tail_ring_sizes,        # int32 [num_tail_layers]
    tail_table_ptrs,        # uint64 [num_tail_layers]
    tail_table_stride0,     # int64 (tm.block_table.stride(0))
    num_tail_layers,
    snapshots_ptr,          # int32 [num_snaps, snap_tokens, snap_width] or dummy
    snap_stride0,
    snap_stride1,
    num_snaps,
    snap_width,
    HAS_SEPARATE_SPEC_HIDDEN: tl.constexpr,
    HAS_SNAPSHOTS: tl.constexpr,
    MAX_Q: tl.constexpr,
    MLA_ROW_BYTES: tl.constexpr,  # 656
):
    pid = tl.program_id(0)
    req = tl.program_id(1)
    st_base = step_state_ptr + req * 8
    if tl.load(st_base + 0) == 0:
        return

    q_start = tl.load(st_base + 1)
    q_len = tl.load(st_base + 2)
    prefix_len = tl.load(st_base + 3)

    if pid == 0:
        j_offs = tl.arange(0, MAX_Q)
        tl.store(
            positions_ptr + q_start + j_offs,
            (prefix_len + j_offs).to(tl.int64),
            mask=j_offs < q_len,
        )

    n_moves = tl.load(off_trunk_moves_ptr + req)
    if n_moves <= 0:
        return

    s0 = tl.load(move_src_ptr + req * 3 + 0)
    d0 = tl.load(move_dst_ptr + req * 3 + 0)
    s1 = tl.load(move_src_ptr + req * 3 + 1)
    d1 = tl.load(move_dst_ptr + req * 3 + 1)
    s2 = tl.load(move_src_ptr + req * 3 + 2)
    d2 = tl.load(move_dst_ptr + req * 3 + 2)

    if pid < num_mla_layers:
        kv_base = tl.load(mla_base_ptrs + pid).to(tl.pointer_type(tl.uint8))
        bsize = tl.load(mla_block_sizes + pid).to(tl.int64)
        bstride = tl.load(mla_block_strides + pid)
        rstride = tl.load(mla_row_strides + pid)
        slot_ptr = tl.load(mla_slot_ptrs + pid).to(tl.pointer_type(tl.int64))
        b_offs = tl.arange(0, 1024)
        bm = b_offs < MLA_ROW_BYTES
        for m_idx in tl.static_range(0, 3):
            if m_idx < n_moves:
                src_rel = tl.where(m_idx == 0, s0, tl.where(m_idx == 1, s1, s2))
                dst_rel = tl.where(m_idx == 0, d0, tl.where(m_idx == 1, d1, d2))
                s_slot = tl.load(slot_ptr + q_start + src_rel)
                d_slot = tl.load(slot_ptr + q_start + dst_rel)
                if (s_slot >= 0) & (d_slot >= 0) & (s_slot != d_slot):
                    s_off = (s_slot // bsize) * bstride + (s_slot % bsize) * rstride
                    d_off = (d_slot // bsize) * bstride + (d_slot % bsize) * rstride
                    vals = tl.load(kv_base + s_off + b_offs, mask=bm, other=0)
                    tl.store(kv_base + d_off + b_offs, vals, mask=bm)
        return

    t_idx = pid - num_mla_layers
    if t_idx < num_tail_layers:
        t_base = tl.load(tail_base_ptrs + t_idx).to(tl.pointer_type(tl.float32))
        tb_stride = tl.load(tail_block_strides + t_idx)
        tr_stride = tl.load(tail_row_strides + t_idx)
        ring = tl.load(tail_ring_sizes + t_idx)
        tbl_ptr = tl.load(tail_table_ptrs + t_idx).to(tl.pointer_type(tl.int32))
        blk = tl.load(tbl_ptr + req.to(tl.int64) * tail_table_stride0).to(tl.int64)
        c_offs = tl.arange(0, 256)
        cm = c_offs < 131
        for m_idx in tl.static_range(0, 3):
            if m_idx < n_moves:
                src_rel = tl.where(m_idx == 0, s0, tl.where(m_idx == 1, s1, s2))
                dst_rel = tl.where(m_idx == 0, d0, tl.where(m_idx == 1, d1, d2))
                s_ring = (prefix_len + src_rel) % ring
                d_ring = (prefix_len + dst_rel) % ring
                if s_ring != d_ring:
                    tvals = tl.load(
                        t_base + blk * tb_stride + s_ring * tr_stride + c_offs,
                        mask=cm,
                        other=0.0,
                    )
                    tl.store(
                        t_base + blk * tb_stride + d_ring * tr_stride + c_offs,
                        tvals,
                        mask=cm,
                    )
        return

    extra_id = t_idx - num_tail_layers
    if extra_id == 0:
        for m_idx in tl.static_range(0, 3):
            if m_idx < n_moves:
                src_row = (q_start + tl.where(m_idx == 0, s0, tl.where(m_idx == 1, s1, s2))).to(tl.int64)
                dst_row = (q_start + tl.where(m_idx == 0, d0, tl.where(m_idx == 1, d1, d2))).to(tl.int64)
                for col0 in range(0, hidden_size, 1024):
                    cols = col0 + tl.arange(0, 1024)
                    hm = cols < hidden_size
                    hvals = tl.load(hidden_ptr + src_row * hidden_stride0 + cols, mask=hm, other=0.0)
                    tl.store(hidden_ptr + dst_row * hidden_stride0 + cols, hvals, mask=hm)
                    if HAS_SEPARATE_SPEC_HIDDEN:
                        shvals = tl.load(
                            spec_hidden_ptr + src_row * spec_hidden_stride0 + cols,
                            mask=hm,
                            other=0.0,
                        )
                        tl.store(
                            spec_hidden_ptr + dst_row * spec_hidden_stride0 + cols,
                            shvals,
                            mask=hm,
                        )
        return

    if HAS_SNAPSHOTS:
        s_id = extra_id - 1
        if s_id < num_snaps:
            p_s0 = prefix_len + s0
            p_d0 = prefix_len + d0
            p_s1 = prefix_len + s1
            p_d1 = prefix_len + d1
            p_s2 = prefix_len + s2
            p_d2 = prefix_len + d2
            for m_idx in tl.static_range(0, 3):
                if m_idx < n_moves:
                    src_row = (q_start + tl.where(m_idx == 0, s0, tl.where(m_idx == 1, s1, s2))).to(tl.int64)
                    dst_row = (q_start + tl.where(m_idx == 0, d0, tl.where(m_idx == 1, d1, d2))).to(tl.int64)
                    for col0 in range(0, snap_width, 1024):
                        cols = col0 + tl.arange(0, 1024)
                        sm = cols < snap_width
                        sv = tl.load(
                            snapshots_ptr
                            + s_id.to(tl.int64) * snap_stride0
                            + src_row * snap_stride1
                            + cols,
                            mask=sm,
                            other=-1,
                        )
                        sv = tl.where(
                            (n_moves >= 1) & (sv == p_s0),
                            p_d0,
                            tl.where(
                                (n_moves >= 2) & (sv == p_s1),
                                p_d1,
                                tl.where((n_moves >= 3) & (sv == p_s2), p_d2, sv),
                            ),
                        )
                        tl.store(
                            snapshots_ptr
                            + s_id.to(tl.int64) * snap_stride0
                            + dst_row * snap_stride1
                            + cols,
                            sv,
                            mask=sm,
                        )


_compact_sparkspec_kv_and_state_kernel = _compact_ytree_mla_kv_and_state_kernel


# =============================================================================
# 7. Hy41YTreeManager (Wave 17 Multi-Topology Bush & Multi-Sibling Manager)
# =============================================================================


class Hy41YTreeManager:
    """Manages persistent GPU buffers for Wave 17 SparkSpec Multi-Topology
    Dynamic Bush/Star Trees (`1 <= C <= 4`) and 16 B / 32 B TP-Local Verification."""

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        num_draft_steps: int,
        max_verify_steps: int,
        vocab_start: int,
        valid_vocab: int,
        tp_size: int,
        device: torch.device,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.num_draft_steps = num_draft_steps
        self.max_verify_steps = max_verify_steps
        self.vocab_start = int(vocab_start)
        self.valid_vocab = int(valid_vocab)
        self.tp_size = int(tp_size)
        self.device = device
        self.step_state = get_ytree_step_state(device)
        self.max_ytree_reqs = spark_hy41_ytree_max_reqs()

        self.req_disallow_tree = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self.req_disallow_tree_np = np.zeros(max_num_reqs, dtype=np.bool_)
        self.req_allow_local_greedy_np = np.zeros(max_num_reqs, dtype=np.bool_)
        self.req_allow_local_stochastic_np = np.zeros(max_num_reqs, dtype=np.bool_)
        self.req_temp_np = np.zeros(max_num_reqs, dtype=np.float32)
        self._pending_clears: list[int] = []
        self._pending_disallow_writes: dict[int, int] = {}
        self._pending_tree_slots: set[int] = set()

        self.req_has_tree = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.req_cand_tok = torch.full(
            (max_num_reqs, SPARKSPEC_CAND_COLS), -1, dtype=torch.int64, device=device
        )
        self.req_cand_util = torch.zeros(
            (max_num_reqs, SPARKSPEC_CAND_COLS), dtype=torch.float32, device=device
        )
        self.req_deep_split = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=device
        )
        self.req_trunk_surv = torch.zeros(
            (max_num_reqs, 7), dtype=torch.float32, device=device
        )
        self.av_conf_scratch = torch.zeros(
            (max_num_reqs, max(7, num_draft_steps, max_verify_steps)),
            dtype=torch.float32,
            device=device,
        )
        self.step_topos = torch.zeros(YTREE_MAX_REQS, dtype=torch.int32, device=device)

        max_logit_rows = max(64, max_num_reqs * (max_verify_steps + 1))
        self.child_tok = torch.full(
            (max_logit_rows, SPARKSPEC_MAX_SIBLINGS),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.child_row = torch.full(
            (max_logit_rows, SPARKSPEC_MAX_SIBLINGS),
            -1,
            dtype=torch.int32,
            device=device,
        )
        # Contiguous 1D buffers preserved for Sparse Top-8 linear path compatibility
        self.next_primary = torch.full(
            (max_logit_rows,), -1, dtype=torch.int32, device=device
        )
        self.next_primary_row = torch.full(
            (max_logit_rows,), -1, dtype=torch.int32, device=device
        )
        self.next_alt = torch.full(
            (max_logit_rows,), -1, dtype=torch.int32, device=device
        )
        self.next_alt_row = torch.full(
            (max_logit_rows,), -1, dtype=torch.int32, device=device
        )
        self.prefix_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)

        self._local_pack_buf = torch.empty(
            (max_logit_rows, 4), dtype=torch.float32, device=device
        )
        self._local_stoch_pack_buf = torch.empty(
            (max_logit_rows, 16), dtype=torch.float32, device=device
        )
        self._num_shard_blks = max(1, (max(1, self.valid_vocab) + 1023) // 1024)
        self._padded_shard_blks = max(
            1, triton.next_power_of_2(self._num_shard_blks)
        )
        _blk_cap = max(64, self._padded_shard_blks)
        self._local_stoch_bmax = torch.empty(
            (max_logit_rows, _blk_cap), dtype=torch.float32, device=device
        )
        self._local_stoch_bsum = torch.empty(
            (max_logit_rows, _blk_cap), dtype=torch.float32, device=device
        )
        self._local_stoch_gval_b = torch.empty(
            (max_logit_rows, _blk_cap), dtype=torch.float32, device=device
        )
        self._local_stoch_gtok_b = torch.empty(
            (max_logit_rows, _blk_cap), dtype=torch.int32, device=device
        )
        self._local_stoch_gval_r = torch.empty(
            (max_logit_rows, _blk_cap), dtype=torch.float32, device=device
        )
        self._local_stoch_gtok_r = torch.empty(
            (max_logit_rows, _blk_cap), dtype=torch.int32, device=device
        )
        self._stoch_warmed = False

        # Full-vocab multi-request (`1 <= C <= 4`) fallback scratch
        self._stoch_max = torch.empty(
            (YTREE_MAX_TOKENS, 256), dtype=torch.float32, device=device
        )
        self._stoch_sum = torch.empty(
            (YTREE_MAX_TOKENS, 256), dtype=torch.float32, device=device
        )
        self._stoch_arg = torch.empty(
            (YTREE_MAX_TOKENS, 256), dtype=torch.int32, device=device
        )
        self._stoch_blk_max = torch.empty(
            (YTREE_MAX_REQS, 256), dtype=torch.float32, device=device
        )
        self._stoch_blk_arg = torch.empty(
            (YTREE_MAX_REQS, 256), dtype=torch.int32, device=device
        )
        self._stoch_term_row = torch.zeros(
            YTREE_MAX_REQS, dtype=torch.int32, device=device
        )
        self._stoch_mask_toks = torch.full(
            (YTREE_MAX_REQS, 4), -1, dtype=torch.int32, device=device
        )
        self._stoch_fb_tok = torch.full(
            (YTREE_MAX_REQS,), -1, dtype=torch.int32, device=device
        )
        self.sparkspec_cfg = SparkSpecConfig.from_env(
            default_max_reqs=YTREE_MAX_REQS, default_max_q=YTREE_MAX_Q
        )
        self.attn_adapter: SparkSpecAttentionAdapter = BlockPooledIndexAdapter(ratio=4)
        self.dcs_controller = SparkSpecDCSController(
            max_num_reqs, device, decay=self.sparkspec_cfg.dcs_decay
        )
        self.req_dcs_ema = self.dcs_controller.ema_state
        self._stoch_use_s8 = torch.zeros(
            YTREE_MAX_REQS, dtype=torch.int32, device=device
        )
        self._stoch_res_s8_ids = torch.full(
            (YTREE_MAX_REQS, 8), -1, dtype=torch.int32, device=device
        )
        self._stoch_res_s8_logits = torch.full(
            (YTREE_MAX_REQS, 8), -float("inf"), dtype=torch.float32, device=device
        )

        self._caches_bound = False
        self._mla_layer_names: list[str] = []
        self._tail_layer_names: list[str] = []
        self._mla_base_ptrs: torch.Tensor | None = None
        self._mla_block_sizes: torch.Tensor | None = None
        self._mla_block_strides: torch.Tensor | None = None
        self._mla_row_strides: torch.Tensor | None = None
        self._mla_slot_ptrs_buf: torch.Tensor | None = None
        self._tail_base_ptrs: torch.Tensor | None = None
        self._tail_block_strides: torch.Tensor | None = None
        self._tail_row_strides: torch.Tensor | None = None
        self._tail_ring_sizes: torch.Tensor | None = None
        self._tail_table_ptrs_buf: torch.Tensor | None = None
        self._last_slot_ptrs: tuple[int, ...] | None = None
        self._last_tbl_ptrs: tuple[int, ...] | None = None

        self.active_step = False
        self.active_num_reqs = 0
        self.pending_verdict: Hy41YTreeVerdict | None = None

    def bind_model_caches(self, model: torch.nn.Module) -> None:
        if self._caches_bound:
            return
        lm = model.get_language_model() if hasattr(model, "get_language_model") else model
        layers = getattr(getattr(lm, "model", None), "layers", ())
        mla_names: list[str] = []
        mla_ptrs: list[int] = []
        mla_bsizes: list[int] = []
        mla_bstrides: list[int] = []
        mla_rstrides: list[int] = []

        tail_names: list[str] = []
        tail_ptrs: list[int] = []
        tail_bstrides: list[int] = []
        tail_rstrides: list[int] = []
        tail_rings: list[int] = []

        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            mla = getattr(attn, "mla_attn", None)
            if mla is not None and getattr(mla, "kv_cache", None) is not None:
                kv = mla.kv_cache
                if isinstance(kv, list):
                    kv = kv[0] if kv else None
                if kv is not None and kv.numel() > 0:
                    kv_u8 = kv.view(torch.uint8)
                    mla_names.append(mla.layer_name)
                    mla_ptrs.append(int(kv_u8.data_ptr()))
                    mla_bsizes.append(int(kv_u8.shape[1]))
                    mla_bstrides.append(int(kv_u8.stride(0)))
                    mla_rstrides.append(int(kv_u8.stride(1)))
            indexer = getattr(attn, "indexer", None)
            tail_cache = getattr(indexer, "tail_cache", None)
            if tail_cache is not None and getattr(tail_cache, "kv_cache", None) is not None:
                tkv = tail_cache.kv_cache
                if isinstance(tkv, list):
                    tkv = tkv[0] if tkv else None
                if tkv is not None and tkv.numel() > 0:
                    tail_names.append(tail_cache.prefix)
                    tail_ptrs.append(int(tkv.data_ptr()))
                    tail_bstrides.append(int(tkv.stride(0)))
                    tail_rstrides.append(int(tkv.stride(1)))
                    tail_rings.append(int(tkv.shape[1]))

        dev = self.device
        self._mla_layer_names = mla_names
        self._mla_base_ptrs = torch.tensor(mla_ptrs, dtype=torch.uint64, device=dev)
        self._mla_block_sizes = torch.tensor(mla_bsizes, dtype=torch.int32, device=dev)
        self._mla_block_strides = torch.tensor(mla_bstrides, dtype=torch.int64, device=dev)
        self._mla_row_strides = torch.tensor(mla_rstrides, dtype=torch.int64, device=dev)
        self._mla_slot_ptrs_buf = torch.zeros(len(mla_names), dtype=torch.uint64, device=dev)

        self._tail_layer_names = tail_names
        self._tail_base_ptrs = torch.tensor(tail_ptrs, dtype=torch.uint64, device=dev)
        self._tail_block_strides = torch.tensor(tail_bstrides, dtype=torch.int64, device=dev)
        self._tail_row_strides = torch.tensor(tail_rstrides, dtype=torch.int64, device=dev)
        self._tail_ring_sizes = torch.tensor(tail_rings, dtype=torch.int32, device=dev)
        self._tail_table_ptrs_buf = torch.zeros(len(tail_names), dtype=torch.uint64, device=dev)
        self._caches_bound = True
        self._debug_steps = 0

        self.step_state.zero_()
        _dummy_moves = torch.zeros(YTREE_MAX_REQS, dtype=torch.int32, device=dev)
        _dummy_msrc = torch.full((YTREE_MAX_REQS, 3), -1, dtype=torch.int32, device=dev)
        _dummy_pos = torch.zeros(YTREE_MAX_TOKENS, dtype=torch.int64, device=dev)
        _dummy_h = torch.empty((1, 3072), dtype=torch.bfloat16, device=dev)
        _dummy_snap = torch.empty((1, 1, 1), dtype=torch.int32, device=dev)
        for _sep in (False, True):
            for _hsnap in (True, False):
                _compact_ytree_mla_kv_and_state_kernel[(1, 1)](
                    self.step_state,
                    _dummy_moves,
                    _dummy_msrc,
                    _dummy_msrc,
                    _dummy_pos,
                    _dummy_h,
                    3072,
                    _dummy_h,
                    3072,
                    3072,
                    self._mla_base_ptrs,
                    self._mla_block_sizes,
                    self._mla_block_strides,
                    self._mla_row_strides,
                    self._mla_slot_ptrs_buf,
                    len(mla_names),
                    self._tail_base_ptrs,
                    self._tail_block_strides,
                    self._tail_row_strides,
                    self._tail_ring_sizes,
                    self._tail_table_ptrs_buf,
                    1,
                    len(tail_names),
                    _dummy_snap,
                    1,
                    1,
                    1 if _hsnap else 0,
                    2048 if _hsnap else 0,
                    HAS_SEPARATE_SPEC_HIDDEN=_sep,
                    HAS_SNAPSHOTS=_hsnap,
                    MAX_Q=YTREE_MAX_Q,
                    MLA_ROW_BYTES=656,
                )
        del _dummy_moves, _dummy_msrc, _dummy_pos, _dummy_h, _dummy_snap

    def add_request(self, req_idx: int, sampling_params: Any) -> None:
        disallow = sampling_params_disallow_ytree(sampling_params)
        allow_greedy = sampling_params_allow_tp_local_greedy(sampling_params)
        allow_stoch = sampling_params_allow_tp_local_stochastic(sampling_params)
        temp_val = float(getattr(sampling_params, "temperature", 0.0) or 0.0)
        self.req_disallow_tree_np[req_idx] = disallow
        self.req_allow_local_greedy_np[req_idx] = allow_greedy
        self.req_allow_local_stochastic_np[req_idx] = allow_stoch
        self.req_temp_np[req_idx] = temp_val
        self._pending_clears.append(req_idx)
        self._pending_disallow_writes[req_idx] = 1 if disallow else 0
        self._pending_tree_slots.discard(req_idx)

    def apply_staged_writes(self) -> None:
        if self._pending_clears:
            uniq_clears = list(dict.fromkeys(self._pending_clears))
            self._pending_clears.clear()
            idx = torch.tensor(
                uniq_clears, dtype=torch.int64, device=self.device
            )
            self.req_has_tree.index_fill_(0, idx, 0)
            self.dcs_controller.reset_slots(idx)
        if self._pending_disallow_writes:
            items = list(self._pending_disallow_writes.items())
            self._pending_disallow_writes.clear()
            d_idx = torch.tensor(
                [k for k, _ in items], dtype=torch.int64, device=self.device
            )
            d_val = torch.tensor(
                [v for _, v in items], dtype=torch.int32, device=self.device
            )
            self.req_disallow_tree.index_copy_(0, d_idx, d_val)

    def any_disallowed(self, idx_mapping_np: np.ndarray) -> bool:
        if idx_mapping_np.size == 0:
            return False
        valid = idx_mapping_np[idx_mapping_np >= 0]
        if valid.size == 0:
            return False
        return bool(np.any(self.req_disallow_tree_np[valid]))

    def all_disallowed(self, idx_mapping_np: np.ndarray) -> bool:
        if idx_mapping_np.size == 0:
            return True
        valid = idx_mapping_np[idx_mapping_np >= 0]
        if valid.size == 0:
            return True
        return bool(np.all(self.req_disallow_tree_np[valid]))

    def can_tp_local_greedy(
        self,
        idx_mapping_np: np.ndarray,
        *,
        grammar_output: Any,
        masked_token_ids: torch.Tensor | None,
        has_watermark: bool,
        compute_nans: bool,
        return_sampling_mask: bool,
        has_trace_replay: bool,
    ) -> bool:
        if (
            not spark_hy41_target_local_greedy_enabled()
            or grammar_output is not None
            or masked_token_ids is not None
            or has_watermark
            or compute_nans
            or return_sampling_mask
            or has_trace_replay
            or self.valid_vocab <= 0
            or idx_mapping_np.size == 0
        ):
            return False
        if np.any(idx_mapping_np < 0):
            return False
        return bool(np.all(self.req_allow_local_greedy_np[idx_mapping_np]))

    def can_tp_local_stochastic(
        self,
        idx_mapping_np: np.ndarray,
        *,
        grammar_output: Any,
        masked_token_ids: torch.Tensor | None,
        has_watermark: bool,
        compute_nans: bool,
        return_sampling_mask: bool,
        has_trace_replay: bool,
    ) -> bool:
        if (
            not spark_hy41_target_local_stochastic_enabled()
            or grammar_output is not None
            or masked_token_ids is not None
            or has_watermark
            or compute_nans
            or return_sampling_mask
            or has_trace_replay
            or self.valid_vocab <= 0
            or self.tp_size not in (1, 2)
            or (self.vocab_start & 1023) != 0
            or (self.tp_size > 1 and (self.valid_vocab & 1023) != 0)
            or idx_mapping_np.size == 0
        ):
            return False
        if np.any(idx_mapping_np < 0):
            return False
        return bool(np.all(self.req_allow_local_stochastic_np[idx_mapping_np]))

    def clear_batch_trees(
        self,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray | None = None,
    ) -> None:
        if idx_mapping_np is not None:
            if not self._pending_tree_slots:
                return
            overlap = [
                int(s)
                for s in idx_mapping_np
                if int(s) >= 0 and int(s) in self._pending_tree_slots
            ]
            if not overlap:
                return
            clear_idx = torch.tensor(overlap, dtype=torch.int64, device=self.device)
            self.req_has_tree.index_fill_(0, clear_idx, 0)
            self._pending_tree_slots.difference_update(overlap)
        elif idx_mapping.numel() > 0:
            valid_mask = idx_mapping >= 0
            safe_idx = torch.clamp(idx_mapping.long(), 0, self.max_num_reqs - 1)
            cur = self.req_has_tree.index_select(0, safe_idx)
            cleared = torch.where(valid_mask, torch.zeros_like(cur), cur)
            self.req_has_tree.index_copy_(0, safe_idx, cleared)
            self._pending_tree_slots.clear()

    def propose_from_dfly(
        self,
        draft_tokens: torch.Tensor,
        runner_up_tokens: torch.Tensor,
        top2_margins: torch.Tensor,
        confidence_probs: torch.Tensor | None,
        has_conf_head: bool,
        idx_mapping: torch.Tensor,
        next_prefix_len_gpu: torch.Tensor,
        temperature_gpu: torch.Tensor,
        *,
        top3_ids: torch.Tensor | None = None,
        top3_margins: torch.Tensor | None = None,
        alt1_ids: torch.Tensor | None = None,
        alt1_margins: torch.Tensor | None = None,
        alt1_top2_ids: torch.Tensor | None = None,
        idx_mapping_np: np.ndarray | None = None,
        has_structured_output_reqs: bool = False,
        copy_override_active: bool = False,
        copy_int_state: torch.Tensor | None = None,
        return_av_conf: bool = False,
    ) -> torch.Tensor | None:
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs == 0:
            return confidence_probs if return_av_conf else None
        max_tree_reqs = spark_hy41_ytree_max_reqs()
        if (
            not spark_hy41_ytree_enabled()
            or copy_override_active
            or has_structured_output_reqs
            or num_reqs > max_tree_reqs
            or self.num_draft_steps != 7
            or (idx_mapping_np is not None and self.all_disallowed(idx_mapping_np))
        ):
            self.clear_batch_trees(idx_mapping, idx_mapping_np)
            return confidence_probs if return_av_conf else None

        tau_s = min(max(spark_hy41_ytree_tau_split(), 1e-4), 1.0 - 1e-4)
        logit_tau = math.log(tau_s / (1.0 - tau_s))
        conf_in = (
            confidence_probs
            if confidence_probs is not None
            else top2_margins
        )
        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
            get_active_sparse_prob_draft_state,
        )

        _sp_state = get_active_sparse_prob_draft_state()
        prob_draft_active = bool(_sp_state is not None and _sp_state.enabled)
        prob_tree_ok = spark_hy41_sparkspec_prob_tree_enabled()
        dcs_ok = spark_hy41_sparkspec_dcs_enabled()
        if prob_draft_active and (not prob_tree_ok) and idx_mapping_np is not None:
            valid_slots = [int(s) for s in idx_mapping_np[:num_reqs] if int(s) >= 0]
            if valid_slots and any(self.req_temp_np[si] > 0.0 for si in valid_slots):
                self.clear_batch_trees(idx_mapping, idx_mapping_np)
                return confidence_probs if return_av_conf else None

        has_bush = (
            spark_hy41_sparkspec_bush_enabled()
            and top3_ids is not None
            and top3_margins is not None
            and alt1_ids is not None
            and alt1_margins is not None
        )
        has_t5 = (
            has_bush
            and spark_hy41_sparkspec_t5_enabled()
            and alt1_top2_ids is not None
            and num_reqs <= spark_hy41_sparkspec_t5_max_reqs()
        )
        has_av_out = bool(
            return_av_conf and has_conf_head and confidence_probs is not None
        )
        if has_av_out:
            av_cols = int(confidence_probs.shape[1])
            if av_cols > int(self.av_conf_scratch.shape[1]):
                self.av_conf_scratch = torch.zeros(
                    (self.max_num_reqs, av_cols),
                    dtype=torch.float32,
                    device=self.device,
                )
            av_out = self.av_conf_scratch[:num_reqs, :av_cols]
            av_out.copy_(confidence_probs[:num_reqs])
        else:
            av_out = conf_in
        has_copy_state = copy_int_state is not None

        _propose_sparkspec_tree_kernel[(num_reqs,)](
            draft_tokens,
            draft_tokens.stride(0),
            runner_up_tokens,
            runner_up_tokens.stride(0),
            top2_margins,
            top2_margins.stride(0),
            top3_ids if has_bush else runner_up_tokens[:, 0],
            top3_margins if has_bush else top2_margins[:, 0],
            alt1_ids if has_bush else runner_up_tokens[:, 0],
            alt1_margins if has_bush else top2_margins[:, 0],
            conf_in,
            conf_in.stride(0),
            av_out,
            av_out.stride(0),
            1 if (has_conf_head and confidence_probs is not None) else 0,
            idx_mapping,
            next_prefix_len_gpu,
            temperature_gpu,
            self.req_disallow_tree,
            copy_int_state if has_copy_state else self.req_disallow_tree,
            self.req_has_tree,
            self.req_cand_tok,
            self.req_cand_util,
            self.req_deep_split,
            self.req_trunk_surv,
            float(logit_tau),
            float(tau_s),
            float(spark_hy41_ytree_min_alt_utility_t0()),
            float(spark_hy41_ytree_min_alt_utility_t1()),
            float(spark_hy41_ytree_temp_calib_beta()),
            float(spark_hy41_ytree_av_boost_scale()),
            HAS_COPY_STATE=has_copy_state,
            dcs_ema_ptr=self.req_dcs_ema,
            HAS_BUSH_CANDS=has_bush,
            HAS_AV_OUT=has_av_out,
            PROB_DRAFT_ACTIVE=prob_draft_active,
            ALLOW_PROB_TREE=prob_tree_ok,
            ENABLE_DCS=dcs_ok,
            alt1_top2_id_ptr=(alt1_top2_ids if has_t5 else runner_up_tokens[:, 0]),
            t5_max_alpha=float(spark_hy41_sparkspec_t5_max_alpha()),
            HAS_T5_CANDS=has_t5,
            CAND_STRIDE=SPARKSPEC_CAND_COLS,
        )
        block_prob_t = prob_draft_active and (not prob_tree_ok)
        if idx_mapping_np is not None:
            for s in idx_mapping_np:
                si = int(s)
                if (
                    si >= 0
                    and not self.req_disallow_tree_np[si]
                    and not (block_prob_t and self.req_temp_np[si] > 0.0)
                ):
                    self._pending_tree_slots.add(si)
        else:
            for si in range(self.max_num_reqs):
                if not self.req_disallow_tree_np[si] and not (
                    block_prob_t and self.req_temp_np[si] > 0.0
                ):
                    self._pending_tree_slots.add(si)
        if return_av_conf:
            return av_out if has_av_out else confidence_probs
        return None

    def mask_copy_overrides(
        self,
        idx_mapping: torch.Tensor,
        copy_int_state: torch.Tensor,
    ) -> None:
        if idx_mapping.numel() <= 0:
            return
        safe_idx = torch.clamp(idx_mapping.long(), 0, self.max_num_reqs - 1)
        is_copy = (idx_mapping >= 0) & (copy_int_state.index_select(0, safe_idx)[:, 1] > 0)
        cur = self.req_has_tree.index_select(0, safe_idx)
        updated = torch.where(is_copy, torch.zeros_like(cur), cur)
        self.req_has_tree.index_copy_(0, safe_idx, updated)

    def prepare_batch(
        self,
        input_batch: Any,
        prefill_len_gpu: torch.Tensor,
        *,
        dummy_run: bool,
    ) -> bool:
        self.active_step = False
        self.active_num_reqs = 0
        self.pending_verdict = None
        if dummy_run or not spark_hy41_ytree_enabled():
            self.step_state[:YTREE_MAX_REQS].zero_()
            if not dummy_run and getattr(input_batch, "num_reqs", 0) > 0:
                self.clear_batch_trees(
                    input_batch.idx_mapping,
                    getattr(input_batch, "idx_mapping_np", None),
                )
            return False

        num_reqs = int(input_batch.num_reqs)
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        max_tree_reqs = spark_hy41_ytree_max_reqs()
        self.max_ytree_reqs = max_tree_reqs
        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
            get_active_sparse_prob_draft_state,
        )

        _sp_state = get_active_sparse_prob_draft_state()
        prob_draft_active = bool(_sp_state is not None and _sp_state.enabled)

        per_req_q_ok = True
        drafts_per_req = getattr(input_batch, "num_draft_tokens_per_req", None)
        if drafts_per_req is not None and len(drafts_per_req) >= num_reqs and num_reqs > 0:
            if int(np.max(drafts_per_req[:num_reqs])) > self.num_draft_steps:
                per_req_q_ok = False
        qsl_np = getattr(input_batch, "query_start_loc_np", None)
        if per_req_q_ok and qsl_np is not None and len(qsl_np) >= num_reqs + 1 and num_reqs > 0:
            if int(np.max(qsl_np[1 : num_reqs + 1] - qsl_np[:num_reqs])) > YTREE_MAX_Q:
                per_req_q_ok = False
        cu_np = getattr(input_batch, "cu_num_logits_np", None)
        if per_req_q_ok and cu_np is not None and len(cu_np) >= num_reqs + 1 and num_reqs > 0:
            if (
                int(cu_np[num_reqs]) > YTREE_MAX_TOKENS
                or int(np.max(cu_np[1 : num_reqs + 1] - cu_np[:num_reqs])) > YTREE_MAX_Q
            ):
                per_req_q_ok = False

        has_any_pending = True
        all_prob_blocked = False
        if idx_np is not None and idx_np.size > 0:
            valid_slots = [int(s) for s in idx_np[:num_reqs] if int(s) >= 0]
            if valid_slots:
                has_any_pending = any(s in self._pending_tree_slots for s in valid_slots)
                if prob_draft_active and not spark_hy41_sparkspec_prob_tree_enabled():
                    all_prob_blocked = any(self.req_temp_np[s] > 0.0 for s in valid_slots)

        if (
            num_reqs <= 0
            or num_reqs > max_tree_reqs
            or input_batch.has_prefill
            or input_batch.num_draft_tokens <= 0
            or int(input_batch.num_tokens_after_padding) > YTREE_MAX_TOKENS
            or not per_req_q_ok
            or bool(getattr(input_batch, "has_structured_output_reqs", False))
            or (idx_np is not None and self.any_disallowed(idx_np[:num_reqs]))
            or not has_any_pending
            or all_prob_blocked
        ):
            self.step_state[:YTREE_MAX_REQS].zero_()
            if num_reqs > 0:
                self.clear_batch_trees(input_batch.idx_mapping, idx_np)
            return False

        total_logits = int(input_batch.num_tokens_after_padding)
        if total_logits > self.child_tok.shape[0]:
            new_rows = max(64, total_logits * 2)
            self.child_tok = torch.full(
                (new_rows, SPARKSPEC_MAX_SIBLINGS),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            self.child_row = torch.full(
                (new_rows, SPARKSPEC_MAX_SIBLINGS),
                -1,
                dtype=torch.int32,
                device=self.device,
            )

        _prepare_sparkspec_batch_kernel[(YTREE_MAX_REQS,)](
            self.step_state,
            self.step_topos,
            input_batch.positions,
            input_batch.input_ids,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            prefill_len_gpu,
            self.req_disallow_tree,
            self.req_has_tree,
            self.req_cand_tok,
            self.req_cand_util,
            self.req_deep_split,
            self.req_trunk_surv,
            self.child_tok,
            self.child_row,
            self.child_tok.stride(0),
            self.prefix_lens,
            num_reqs,
            0,
            ALLOW_BUSH=spark_hy41_sparkspec_bush_enabled(),
            MAX_Q=YTREE_MAX_Q,
            dcs_ema_ptr=self.req_dcs_ema,
            ENABLE_DCS=spark_hy41_sparkspec_dcs_enabled(),
            ALLOW_T5=(
                spark_hy41_sparkspec_bush_enabled()
                and spark_hy41_sparkspec_t5_enabled()
                and num_reqs <= spark_hy41_sparkspec_t5_max_reqs()
            ),
            t5_max_alpha=float(spark_hy41_sparkspec_t5_max_alpha()),
            CAND_STRIDE=SPARKSPEC_CAND_COLS,
        )
        if idx_np is not None and self._pending_tree_slots:
            self._pending_tree_slots.difference_update(
                int(s) for s in idx_np[:num_reqs] if int(s) >= 0
            )
        self.active_step = True
        self.active_num_reqs = num_reqs
        return True

    def verify_greedy_tp_local(
        self,
        local_logits: torch.Tensor,
        input_batch: Any,
        prefill_len_gpu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """16 B/row TP-local shard argmax greedy verification covering C=1..4
        multi-topology trees and C=1..8 linear / CopyDrafter(31) steps."""
        from vllm.distributed import tensor_model_parallel_all_gather

        num_logits = int(local_logits.shape[0])
        if num_logits > self._local_pack_buf.shape[0]:
            self._local_pack_buf = torch.empty(
                (num_logits, 4), dtype=torch.float32, device=self.device
            )
        pack = self._local_pack_buf[:num_logits]
        torch.ops.hy41_sm121.local_argmax_bf16(
            local_logits,
            self.vocab_start,
            self.valid_vocab,
            pack,
        )
        gathered = (
            tensor_model_parallel_all_gather(pack, dim=-1)
            if self.tp_size > 1
            else pack
        )

        num_reqs = int(input_batch.num_reqs)
        is_tree = bool(self.active_step and 1 <= num_reqs <= self.max_ytree_reqs)
        max_depth = self.num_draft_steps if is_tree else self.max_verify_steps
        out_cols = self.max_verify_steps + 1

        sampled = input_batch.cu_num_logits.new_full(
            (num_reqs, out_cols), -1, dtype=torch.int64
        )
        num_sampled = input_batch.cu_num_logits.new_empty(
            (num_reqs,), dtype=torch.int32
        )
        accepted_nodes = input_batch.cu_num_logits.new_empty(
            (num_reqs, YTREE_MAX_Q), dtype=torch.int32
        )
        off_trunk_moves = input_batch.cu_num_logits.new_zeros(
            (num_reqs,), dtype=torch.int32
        )
        move_src = input_batch.cu_num_logits.new_empty(
            (num_reqs, SPARKSPEC_MAX_MOVES), dtype=torch.int32
        )
        move_dst = input_batch.cu_num_logits.new_empty(
            (num_reqs, SPARKSPEC_MAX_MOVES), dtype=torch.int32
        )

        _greedy_multisib_tp_local_verify_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            accepted_nodes,
            accepted_nodes.stride(0),
            off_trunk_moves,
            move_src,
            move_dst,
            gathered,
            gathered.stride(0),
            input_batch.input_ids,
            input_batch.positions,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            prefill_len_gpu,
            self.child_tok,
            self.child_row,
            self.child_tok.stride(0),
            self.req_dcs_ema,
            float(spark_hy41_sparkspec_dcs_decay()),
            IS_TREE_STEP=is_tree,
            MAX_DEPTH=max_depth,
            PAIR_WIDTH=4,
            TP_SIZE=self.tp_size,
            UPDATE_DCS=spark_hy41_sparkspec_dcs_enabled(),
            step_state_ptr=self.step_state,
            HAS_STEP_STATE=True,
        )
        if is_tree:
            self.pending_verdict = Hy41YTreeVerdict(
                accepted_nodes=accepted_nodes,
                alt_branch_won=off_trunk_moves,
                move_src_rel=move_src,
                move_dst_rel=move_dst,
                prefix_lens=self.prefix_lens[:num_reqs],
                is_ytree_step=True,
            )
        return sampled, num_sampled

    def _ensure_local_stoch_scratch(self, num_logits: int) -> None:
        if (
            num_logits <= self._local_stoch_pack_buf.shape[0]
            and self._local_stoch_pack_buf.shape[1] >= 16
        ):
            return
        _blk_cap = max(64, self._padded_shard_blks)
        self._local_stoch_pack_buf = torch.empty(
            (num_logits, 16), dtype=torch.float32, device=self.device
        )
        self._local_stoch_bmax = torch.empty(
            (num_logits, _blk_cap), dtype=torch.float32, device=self.device
        )
        self._local_stoch_bsum = torch.empty(
            (num_logits, _blk_cap), dtype=torch.float32, device=self.device
        )
        self._local_stoch_gval_b = torch.empty(
            (num_logits, _blk_cap), dtype=torch.float32, device=self.device
        )
        self._local_stoch_gtok_b = torch.empty(
            (num_logits, _blk_cap), dtype=torch.int32, device=self.device
        )
        self._local_stoch_gval_r = torch.empty(
            (num_logits, _blk_cap), dtype=torch.float32, device=self.device
        )
        self._local_stoch_gtok_r = torch.empty(
            (num_logits, _blk_cap), dtype=torch.int32, device=self.device
        )

    def warmup_stochastic_kernels(self) -> None:
        """Pre-compile Triton kernels for 32 B/row multi-sibling & 64 B/row Sparse Top-8 verify."""
        if (
            self._stoch_warmed
            or self.valid_vocab <= 0
            or self.tp_size not in (1, 2)
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        self._stoch_warmed = True
        dev = self.device
        d_logits = torch.zeros((2, self.valid_vocab), dtype=torch.float32, device=dev)
        d_cu = torch.tensor([0, 2], dtype=torch.int32, device=dev)
        d_qsl = torch.tensor([0, 2], dtype=torch.int32, device=dev)
        d_idx = torch.tensor([0], dtype=torch.int32, device=dev)
        d_pref = torch.zeros((self.max_num_reqs,), dtype=torch.int32, device=dev)
        d_pos = torch.tensor([1, 2], dtype=torch.int64, device=dev)
        d_ids = torch.tensor([10, 11], dtype=torch.int32, device=dev)
        d_seeds = torch.ones((self.max_num_reqs,), dtype=torch.int64, device=dev)
        d_temp = torch.full((self.max_num_reqs,), 0.9, dtype=torch.float32, device=dev)
        out_cols = self.max_verify_steps + 1
        d_samp = torch.empty((1, out_cols), dtype=torch.int64, device=dev)
        d_nsamp = torch.empty((1,), dtype=torch.int32, device=dev)
        d_nodes = torch.empty((1, YTREE_MAX_Q), dtype=torch.int32, device=dev)
        d_moves = torch.zeros((1,), dtype=torch.int32, device=dev)
        d_msrc = torch.full((1, 3), -1, dtype=torch.int32, device=dev)
        d_mdst = torch.full((1, 3), -1, dtype=torch.int32, device=dev)
        d_ema = torch.zeros((self.max_num_reqs, 2), dtype=torch.float32, device=dev)
        d_dcs_on = spark_hy41_sparkspec_dcs_enabled()
        d_dcs_dec = float(spark_hy41_sparkspec_dcs_decay())
        blk_stride = self._local_stoch_bmax.stride(0)

        for is_tr in (False, True):
            d_pack = (
                self._local_stoch_pack_buf.view(-1)[:16].view(2, 8)
            )
            d_gpack = torch.zeros((2, 8 * self.tp_size), dtype=torch.float32, device=dev)
            _tp_local_multisib_block_kernel[(2, self._num_shard_blks)](
                d_logits,
                d_logits.stride(0),
                self._local_stoch_bmax,
                self._local_stoch_bsum,
                self._local_stoch_gval_r,
                self._local_stoch_gtok_r,
                blk_stride,
                d_cu,
                d_qsl,
                d_idx,
                d_pref,
                d_pos,
                d_ids,
                d_seeds,
                d_temp,
                self.child_tok,
                self.child_row,
                self.child_tok.stride(0),
                1,
                self.vocab_start,
                self.valid_vocab,
                VOCAB_BLOCK=1024,
                IS_TREE_STEP=is_tr,
            )
            _tp_local_multisib_pack_kernel[(2,)](
                d_logits,
                d_logits.stride(0),
                self._local_stoch_bmax,
                self._local_stoch_bsum,
                self._local_stoch_gval_r,
                self._local_stoch_gtok_r,
                blk_stride,
                d_pack,
                d_pack.stride(0),
                d_cu,
                d_qsl,
                d_idx,
                d_pref,
                d_pos,
                d_ids,
                d_temp,
                self.child_tok,
                self.child_row,
                self.child_tok.stride(0),
                1,
                self.vocab_start,
                self.valid_vocab,
                self._num_shard_blks,
                PADDED_BLOCKS=self._padded_shard_blks,
                IS_TREE_STEP=is_tr,
            )
            _multisib_tp_local_verify_kernel[(1,)](
                d_samp,
                d_samp.stride(0),
                d_nsamp,
                d_nodes,
                d_nodes.stride(0),
                d_moves,
                d_msrc,
                d_mdst,
                d_gpack,
                d_gpack.stride(0),
                d_ids,
                d_pos,
                d_qsl,
                d_cu,
                d_idx,
                d_pref,
                d_seeds,
                d_temp,
                self.child_tok,
                self.child_row,
                self.child_tok.stride(0),
                d_ema,
                d_dcs_dec,
                IS_TREE_STEP=is_tr,
                MAX_DEPTH=self.num_draft_steps if is_tr else self.max_verify_steps,
                TP_SIZE=self.tp_size,
                UPDATE_DCS=d_dcs_on,
                step_state_ptr=self.step_state,
                HAS_STEP_STATE=True,
            )

        # Also pre-warm Sparse Top-8 linear variant
        d_sp_ids = torch.full((self.max_num_reqs, 7, 8), -1, dtype=torch.int32, device=dev)
        d_sp_probs = torch.zeros((self.max_num_reqs, 7, 8), dtype=torch.float32, device=dev)
        d_sp_cprob = torch.zeros((self.max_num_reqs, 7), dtype=torch.float32, device=dev)
        d_sp_cid = torch.full((self.max_num_reqs, 7), -1, dtype=torch.int32, device=dev)
        d_pack16 = self._local_stoch_pack_buf[:2, :16]
        d_gpack16 = torch.zeros((2, 16 * self.tp_size), dtype=torch.float32, device=dev)
        _tp_local_stochastic_block_kernel[(2, self._num_shard_blks)](
            d_logits,
            d_logits.stride(0),
            self._local_stoch_bmax,
            self._local_stoch_bsum,
            self._local_stoch_gval_b,
            self._local_stoch_gtok_b,
            self._local_stoch_gval_r,
            self._local_stoch_gtok_r,
            blk_stride,
            d_cu,
            d_qsl,
            d_idx,
            d_pref,
            d_pos,
            d_ids,
            d_seeds,
            d_temp,
            self.next_primary,
            self.next_primary_row,
            self.next_alt,
            self.next_alt_row,
            d_sp_ids,
            d_sp_cprob,
            d_sp_cid,
            1,
            self.vocab_start,
            self.valid_vocab,
            VOCAB_BLOCK=1024,
            IS_YTREE=False,
            HAS_SPARSE_TOP8=True,
        )
        _tp_local_stochastic_pack_kernel[(2,)](
            d_logits,
            d_logits.stride(0),
            self._local_stoch_bmax,
            self._local_stoch_bsum,
            self._local_stoch_gval_b,
            self._local_stoch_gtok_b,
            self._local_stoch_gval_r,
            self._local_stoch_gtok_r,
            blk_stride,
            d_pack16,
            d_pack16.stride(0),
            d_cu,
            d_qsl,
            d_idx,
            d_pref,
            d_pos,
            d_ids,
            d_temp,
            self.next_primary,
            self.next_primary_row,
            self.next_alt,
            self.next_alt_row,
            d_sp_ids,
            d_sp_cprob,
            d_sp_cid,
            1,
            self.vocab_start,
            self.valid_vocab,
            self._num_shard_blks,
            PADDED_BLOCKS=self._padded_shard_blks,
            IS_YTREE=False,
            HAS_SPARSE_TOP8=True,
        )
        _stochastic_tp_local_verify_kernel[(1,)](
            d_samp,
            d_samp.stride(0),
            d_nsamp,
            d_nodes,
            d_nodes.stride(0),
            d_moves,
            d_gpack16,
            d_gpack16.stride(0),
            d_ids,
            d_pos,
            d_qsl,
            d_cu,
            d_idx,
            d_pref,
            d_seeds,
            d_temp,
            self.next_primary,
            self.next_primary_row,
            self.next_alt,
            self.next_alt_row,
            d_sp_ids,
            d_sp_probs,
            d_sp_cprob,
            d_sp_cid,
            IS_YTREE=False,
            MAX_DEPTH=self.max_verify_steps,
            PACK_WIDTH=16,
            TP_SIZE=self.tp_size,
            HAS_SPARSE_TOP8=True,
            dcs_ema_ptr=d_ema,
            dcs_decay=d_dcs_dec,
            UPDATE_DCS=d_dcs_on,
        )
        if spark_hy41_sparkspec_prob_tree_enabled():
            _tp_local_multisib_prob_block_kernel[(2, self._num_shard_blks)](
                d_logits,
                d_logits.stride(0),
                self._local_stoch_bmax,
                self._local_stoch_bsum,
                self._local_stoch_gval_r,
                self._local_stoch_gtok_r,
                blk_stride,
                d_cu,
                d_qsl,
                d_idx,
                d_pref,
                d_pos,
                d_ids,
                d_seeds,
                d_temp,
                self.step_state,
                self.child_tok,
                self.child_row,
                self.child_tok.stride(0),
                d_sp_ids,
                d_sp_cprob,
                d_sp_cid,
                1,
                self.vocab_start,
                self.valid_vocab,
                VOCAB_BLOCK=1024,
            )
            _tp_local_multisib_prob_pack_kernel[(2,)](
                d_logits,
                d_logits.stride(0),
                self._local_stoch_bmax,
                self._local_stoch_bsum,
                self._local_stoch_gval_r,
                self._local_stoch_gtok_r,
                blk_stride,
                d_pack16,
                d_pack16.stride(0),
                d_cu,
                d_qsl,
                d_idx,
                d_pref,
                d_pos,
                d_ids,
                d_temp,
                self.step_state,
                self.child_tok,
                self.child_row,
                self.child_tok.stride(0),
                d_sp_ids,
                d_sp_cprob,
                d_sp_cid,
                1,
                self.vocab_start,
                self.valid_vocab,
                self._num_shard_blks,
                PADDED_BLOCKS=self._padded_shard_blks,
            )
            _multisib_prob_tp_local_verify_kernel[(1,)](
                d_samp,
                d_samp.stride(0),
                d_nsamp,
                d_nodes,
                d_nodes.stride(0),
                d_moves,
                d_msrc,
                d_mdst,
                d_gpack16,
                d_gpack16.stride(0),
                d_ids,
                d_pos,
                d_qsl,
                d_cu,
                d_idx,
                d_pref,
                d_seeds,
                d_temp,
                self.step_state,
                self.child_tok,
                self.child_row,
                self.child_tok.stride(0),
                d_sp_ids,
                d_sp_probs,
                d_sp_cprob,
                d_sp_cid,
                d_ema,
                d_dcs_dec,
                MAX_DEPTH=self.num_draft_steps,
                TP_SIZE=self.tp_size,
                UPDATE_DCS=d_dcs_on,
            )

    def verify_stochastic_tp_local(
        self,
        local_logits: torch.Tensor,
        input_batch: Any,
        prefill_len_gpu: torch.Tensor,
        seeds_gpu: torch.Tensor,
        temperature_gpu: torch.Tensor,
        sparse_state: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """32 B/row multi-sibling (`W <= 4`) or 64 B/row (Sparse Top-8 linear)
        TP-local sharded LSE + Philox Gumbel-Max exact KL=0 verification."""
        from vllm.distributed import tensor_model_parallel_all_gather
        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
            get_active_sparse_prob_draft_state,
        )

        num_logits = int(local_logits.shape[0])
        num_reqs = int(input_batch.num_reqs)
        is_tree = bool(self.active_step and 1 <= num_reqs <= self.max_ytree_reqs)
        spd = (
            sparse_state
            if sparse_state is not None
            else get_active_sparse_prob_draft_state()
        )
        spd_on = bool(spd is not None and getattr(spd, "enabled", False))
        has_sp_tree = bool(
            spd_on and is_tree and spark_hy41_sparkspec_prob_tree_enabled()
        )
        has_sp = bool(spd_on and not is_tree)
        self._ensure_local_stoch_scratch(num_logits)
        blk_stride = self._local_stoch_bmax.stride(0)
        dcs_on = spark_hy41_sparkspec_dcs_enabled()
        dcs_dec = float(spark_hy41_sparkspec_dcs_decay())

        out_cols = self.max_verify_steps + 1
        sampled = input_batch.cu_num_logits.new_full(
            (num_reqs, out_cols), -1, dtype=torch.int64
        )
        num_sampled = input_batch.cu_num_logits.new_empty(
            (num_reqs,), dtype=torch.int32
        )

        if has_sp_tree:
            pack16 = (
                self._local_stoch_pack_buf.view(-1)[: num_logits * 16].view(
                    num_logits, 16
                )
            )
            _tp_local_multisib_prob_block_kernel[(num_logits, self._num_shard_blks)](
                local_logits,
                local_logits.stride(0),
                self._local_stoch_bmax,
                self._local_stoch_bsum,
                self._local_stoch_gval_r,
                self._local_stoch_gtok_r,
                blk_stride,
                input_batch.cu_num_logits,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                prefill_len_gpu,
                input_batch.positions,
                input_batch.input_ids,
                seeds_gpu,
                temperature_gpu,
                self.step_state,
                self.child_tok,
                self.child_row,
                self.child_tok.stride(0),
                spd.sparse_ids,
                spd.sparse_chosen_prob,
                spd.sparse_chosen_id,
                num_reqs,
                self.vocab_start,
                self.valid_vocab,
                VOCAB_BLOCK=1024,
            )
            _tp_local_multisib_prob_pack_kernel[(num_logits,)](
                local_logits,
                local_logits.stride(0),
                self._local_stoch_bmax,
                self._local_stoch_bsum,
                self._local_stoch_gval_r,
                self._local_stoch_gtok_r,
                blk_stride,
                pack16,
                pack16.stride(0),
                input_batch.cu_num_logits,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                prefill_len_gpu,
                input_batch.positions,
                input_batch.input_ids,
                temperature_gpu,
                self.step_state,
                self.child_tok,
                self.child_row,
                self.child_tok.stride(0),
                spd.sparse_ids,
                spd.sparse_chosen_prob,
                spd.sparse_chosen_id,
                num_reqs,
                self.vocab_start,
                self.valid_vocab,
                self._num_shard_blks,
                PADDED_BLOCKS=self._padded_shard_blks,
            )
            gathered16 = (
                tensor_model_parallel_all_gather(pack16, dim=-1)
                if self.tp_size > 1
                else pack16
            )
            accepted_nodes = input_batch.cu_num_logits.new_empty(
                (num_reqs, YTREE_MAX_Q), dtype=torch.int32
            )
            off_trunk_moves = input_batch.cu_num_logits.new_zeros(
                (num_reqs,), dtype=torch.int32
            )
            move_src = input_batch.cu_num_logits.new_empty(
                (num_reqs, SPARKSPEC_MAX_MOVES), dtype=torch.int32
            )
            move_dst = input_batch.cu_num_logits.new_empty(
                (num_reqs, SPARKSPEC_MAX_MOVES), dtype=torch.int32
            )
            _multisib_prob_tp_local_verify_kernel[(num_reqs,)](
                sampled,
                sampled.stride(0),
                num_sampled,
                accepted_nodes,
                accepted_nodes.stride(0),
                off_trunk_moves,
                move_src,
                move_dst,
                gathered16,
                gathered16.stride(0),
                input_batch.input_ids,
                input_batch.positions,
                input_batch.query_start_loc,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                prefill_len_gpu,
                seeds_gpu,
                temperature_gpu,
                self.step_state,
                self.child_tok,
                self.child_row,
                self.child_tok.stride(0),
                spd.sparse_ids,
                spd.sparse_probs,
                spd.sparse_chosen_prob,
                spd.sparse_chosen_id,
                self.req_dcs_ema,
                dcs_dec,
                MAX_DEPTH=self.num_draft_steps,
                TP_SIZE=self.tp_size,
                UPDATE_DCS=dcs_on,
            )
            self.pending_verdict = Hy41YTreeVerdict(
                accepted_nodes=accepted_nodes,
                alt_branch_won=off_trunk_moves,
                move_src_rel=move_src,
                move_dst_rel=move_dst,
                prefix_lens=self.prefix_lens[:num_reqs],
                is_ytree_step=True,
            )
            return sampled, num_sampled

        if has_sp:
            pack16 = (
                self._local_stoch_pack_buf.view(-1)[: num_logits * 16].view(
                    num_logits, 16
                )
            )
            _tp_local_stochastic_block_kernel[(num_logits, self._num_shard_blks)](
                local_logits,
                local_logits.stride(0),
                self._local_stoch_bmax,
                self._local_stoch_bsum,
                self._local_stoch_gval_b,
                self._local_stoch_gtok_b,
                self._local_stoch_gval_r,
                self._local_stoch_gtok_r,
                blk_stride,
                input_batch.cu_num_logits,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                prefill_len_gpu,
                input_batch.positions,
                input_batch.input_ids,
                seeds_gpu,
                temperature_gpu,
                self.next_primary,
                self.next_primary_row,
                self.next_alt,
                self.next_alt_row,
                spd.sparse_ids,
                spd.sparse_chosen_prob,
                spd.sparse_chosen_id,
                num_reqs,
                self.vocab_start,
                self.valid_vocab,
                VOCAB_BLOCK=1024,
                IS_YTREE=False,
                HAS_SPARSE_TOP8=True,
            )
            _tp_local_stochastic_pack_kernel[(num_logits,)](
                local_logits,
                local_logits.stride(0),
                self._local_stoch_bmax,
                self._local_stoch_bsum,
                self._local_stoch_gval_b,
                self._local_stoch_gtok_b,
                self._local_stoch_gval_r,
                self._local_stoch_gtok_r,
                blk_stride,
                pack16,
                pack16.stride(0),
                input_batch.cu_num_logits,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                prefill_len_gpu,
                input_batch.positions,
                input_batch.input_ids,
                temperature_gpu,
                self.next_primary,
                self.next_primary_row,
                self.next_alt,
                self.next_alt_row,
                spd.sparse_ids,
                spd.sparse_chosen_prob,
                spd.sparse_chosen_id,
                num_reqs,
                self.vocab_start,
                self.valid_vocab,
                self._num_shard_blks,
                PADDED_BLOCKS=self._padded_shard_blks,
                IS_YTREE=False,
                HAS_SPARSE_TOP8=True,
            )
            gathered16 = (
                tensor_model_parallel_all_gather(pack16, dim=-1)
                if self.tp_size > 1
                else pack16
            )
            acc_dummy = input_batch.cu_num_logits.new_empty(
                (num_reqs, YTREE_MAX_Q), dtype=torch.int32
            )
            alt_dummy = input_batch.cu_num_logits.new_zeros(
                (num_reqs,), dtype=torch.int32
            )
            _stochastic_tp_local_verify_kernel[(num_reqs,)](
                sampled,
                sampled.stride(0),
                num_sampled,
                acc_dummy,
                acc_dummy.stride(0),
                alt_dummy,
                gathered16,
                gathered16.stride(0),
                input_batch.input_ids,
                input_batch.positions,
                input_batch.query_start_loc,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                prefill_len_gpu,
                seeds_gpu,
                temperature_gpu,
                self.next_primary,
                self.next_primary_row,
                self.next_alt,
                self.next_alt_row,
                spd.sparse_ids,
                spd.sparse_probs,
                spd.sparse_chosen_prob,
                spd.sparse_chosen_id,
                IS_YTREE=False,
                MAX_DEPTH=self.max_verify_steps,
                PACK_WIDTH=16,
                TP_SIZE=self.tp_size,
                HAS_SPARSE_TOP8=True,
                dcs_ema_ptr=self.req_dcs_ema,
                dcs_decay=dcs_dec,
                UPDATE_DCS=dcs_on,
            )
            return sampled, num_sampled

        _tp_local_multisib_block_kernel[(num_logits, self._num_shard_blks)](
            local_logits,
            local_logits.stride(0),
            self._local_stoch_bmax,
            self._local_stoch_bsum,
            self._local_stoch_gval_r,
            self._local_stoch_gtok_r,
            blk_stride,
            input_batch.cu_num_logits,
            input_batch.query_start_loc,
            input_batch.idx_mapping,
            prefill_len_gpu,
            input_batch.positions,
            input_batch.input_ids,
            seeds_gpu,
            temperature_gpu,
            self.child_tok,
            self.child_row,
            self.child_tok.stride(0),
            num_reqs,
            self.vocab_start,
            self.valid_vocab,
            VOCAB_BLOCK=1024,
            IS_TREE_STEP=is_tree,
        )

        pack8 = (
            self._local_stoch_pack_buf.view(-1)[: num_logits * 8].view(
                num_logits, 8
            )
        )
        _tp_local_multisib_pack_kernel[(num_logits,)](
            local_logits,
            local_logits.stride(0),
            self._local_stoch_bmax,
            self._local_stoch_bsum,
            self._local_stoch_gval_r,
            self._local_stoch_gtok_r,
            blk_stride,
            pack8,
            pack8.stride(0),
            input_batch.cu_num_logits,
            input_batch.query_start_loc,
            input_batch.idx_mapping,
            prefill_len_gpu,
            input_batch.positions,
            input_batch.input_ids,
            temperature_gpu,
            self.child_tok,
            self.child_row,
            self.child_tok.stride(0),
            num_reqs,
            self.vocab_start,
            self.valid_vocab,
            self._num_shard_blks,
            PADDED_BLOCKS=self._padded_shard_blks,
            IS_TREE_STEP=is_tree,
        )

        gathered8 = (
            tensor_model_parallel_all_gather(pack8, dim=-1)
            if self.tp_size > 1
            else pack8
        )

        max_depth = self.num_draft_steps if is_tree else self.max_verify_steps
        accepted_nodes = input_batch.cu_num_logits.new_empty(
            (num_reqs, YTREE_MAX_Q), dtype=torch.int32
        )
        off_trunk_moves = input_batch.cu_num_logits.new_zeros(
            (num_reqs,), dtype=torch.int32
        )
        move_src = input_batch.cu_num_logits.new_empty(
            (num_reqs, SPARKSPEC_MAX_MOVES), dtype=torch.int32
        )
        move_dst = input_batch.cu_num_logits.new_empty(
            (num_reqs, SPARKSPEC_MAX_MOVES), dtype=torch.int32
        )

        _multisib_tp_local_verify_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            accepted_nodes,
            accepted_nodes.stride(0),
            off_trunk_moves,
            move_src,
            move_dst,
            gathered8,
            gathered8.stride(0),
            input_batch.input_ids,
            input_batch.positions,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            prefill_len_gpu,
            seeds_gpu,
            temperature_gpu,
            self.child_tok,
            self.child_row,
            self.child_tok.stride(0),
            self.req_dcs_ema,
            dcs_dec,
            IS_TREE_STEP=is_tree,
            MAX_DEPTH=max_depth,
            TP_SIZE=self.tp_size,
            UPDATE_DCS=dcs_on,
            step_state_ptr=self.step_state,
            HAS_STEP_STATE=True,
        )
        if is_tree:
            self.pending_verdict = Hy41YTreeVerdict(
                accepted_nodes=accepted_nodes,
                alt_branch_won=off_trunk_moves,
                move_src_rel=move_src,
                move_dst_rel=move_dst,
                prefix_lens=self.prefix_lens[:num_reqs],
                is_ytree_step=True,
            )
        return sampled, num_sampled

    def verify_stochastic_ytree(
        self,
        processed_logits: torch.Tensor,
        input_batch: Any,
        seeds_gpu: torch.Tensor,
        temperature_gpu: torch.Tensor,
        *,
        apply_temperature: bool = False,
        sparse_state: Any = None,
        prefill_len_gpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-vocab processed-logits fallback (`top_p < 1.0` / `top_k` / mixed
        `T = 0` + `T > 0` batches) for `1 <= C <= 4` multi-sibling bush/star trees."""
        num_logits, vocab_size = processed_logits.shape
        num_reqs = int(input_batch.num_reqs)
        v_blk = 4096
        num_blocks = (vocab_size + v_blk - 1) // v_blk
        assert (
            1 <= num_reqs <= YTREE_MAX_REQS
            and num_logits <= YTREE_MAX_TOKENS
            and num_blocks <= 256
        )

        _sparkspec_full_lse_block_kernel[(num_logits, num_blocks)](
            processed_logits,
            processed_logits.stride(0),
            self._stoch_max,
            self._stoch_sum,
            self._stoch_arg,
            self._stoch_max.stride(0),
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            temperature_gpu,
            num_reqs,
            vocab_size,
            VOCAB_BLOCK=v_blk,
            APPLY_TEMP=bool(apply_temperature),
        )

        out_cols = self.max_verify_steps + 1
        sampled = input_batch.cu_num_logits.new_full(
            (num_reqs, out_cols), -1, dtype=torch.int64
        )
        num_sampled = input_batch.cu_num_logits.new_empty(
            (num_reqs,), dtype=torch.int32
        )
        accepted_nodes = input_batch.cu_num_logits.new_empty(
            (num_reqs, YTREE_MAX_Q), dtype=torch.int32
        )
        off_trunk_moves = input_batch.cu_num_logits.new_zeros(
            (num_reqs,), dtype=torch.int32
        )
        move_src = input_batch.cu_num_logits.new_empty(
            (num_reqs, SPARKSPEC_MAX_MOVES), dtype=torch.int32
        )
        move_dst = input_batch.cu_num_logits.new_empty(
            (num_reqs, SPARKSPEC_MAX_MOVES), dtype=torch.int32
        )

        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
            get_active_sparse_prob_draft_state,
        )

        spd = (
            sparse_state
            if sparse_state is not None
            else get_active_sparse_prob_draft_state()
        )
        has_prob_tr = bool(
            spd is not None
            and getattr(spd, "enabled", False)
            and spark_hy41_sparkspec_prob_tree_enabled()
        )
        dcs_on = spark_hy41_sparkspec_dcs_enabled()
        dcs_dec = float(spark_hy41_sparkspec_dcs_decay())

        _sparkspec_full_walk_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            accepted_nodes,
            accepted_nodes.stride(0),
            off_trunk_moves,
            move_src,
            move_dst,
            self._stoch_term_row,
            self._stoch_mask_toks,
            self._stoch_fb_tok,
            processed_logits,
            processed_logits.stride(0),
            self._stoch_max,
            self._stoch_sum,
            self._stoch_arg,
            self._stoch_max.stride(0),
            self.child_tok,
            self.child_row,
            self.child_tok.stride(0),
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            seeds_gpu,
            temperature_gpu,
            self.prefix_lens,
            num_blocks,
            self.step_state,
            spd.sparse_ids if has_prob_tr else self.step_state,
            spd.sparse_probs if has_prob_tr else self.req_dcs_ema,
            spd.sparse_chosen_prob if has_prob_tr else self.req_dcs_ema,
            spd.sparse_chosen_id if has_prob_tr else self.step_state,
            self._stoch_use_s8,
            self._stoch_res_s8_ids,
            self._stoch_res_s8_logits,
            self.req_dcs_ema,
            dcs_dec,
            prefill_len_gpu if prefill_len_gpu is not None else self.prefix_lens,
            PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
            MAX_DEPTH=self.num_draft_steps,
            APPLY_TEMP=bool(apply_temperature),
            HAS_PROB_TREE=has_prob_tr,
            UPDATE_DCS=dcs_on,
            HAS_PREFILL_LEN=(prefill_len_gpu is not None),
        )
        _sparkspec_full_gumbel_block_kernel[(num_reqs, num_blocks)](
            processed_logits,
            processed_logits.stride(0),
            self._stoch_term_row,
            self._stoch_mask_toks,
            input_batch.idx_mapping,
            seeds_gpu,
            temperature_gpu,
            self.prefix_lens,
            num_sampled,
            self._stoch_blk_max,
            self._stoch_blk_arg,
            self._stoch_blk_max.stride(0),
            vocab_size,
            self._stoch_use_s8,
            self._stoch_res_s8_ids,
            VOCAB_BLOCK=v_blk,
            APPLY_TEMP=bool(apply_temperature),
            HAS_PROB_TREE=has_prob_tr,
        )
        _sparkspec_full_gumbel_reduce_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            self._stoch_blk_max,
            self._stoch_blk_arg,
            self._stoch_blk_max.stride(0),
            self._stoch_fb_tok,
            num_blocks,
            input_batch.idx_mapping,
            seeds_gpu,
            temperature_gpu,
            self.prefix_lens,
            self._stoch_use_s8,
            self._stoch_res_s8_ids,
            self._stoch_res_s8_logits,
            PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
            HAS_PROB_TREE=has_prob_tr,
        )
        self.pending_verdict = Hy41YTreeVerdict(
            accepted_nodes=accepted_nodes,
            alt_branch_won=off_trunk_moves,
            move_src_rel=move_src,
            move_dst_rel=move_dst,
            prefix_lens=self.prefix_lens[:num_reqs],
            is_ytree_step=True,
        )
        return sampled, num_sampled

    def compact_post_verify(
        self,
        model: torch.nn.Module,
        speculator: Any,
        input_batch: Any,
        attn_metadata: dict[str, Any] | None,
        slot_mappings_by_layer: dict[str, torch.Tensor] | None,
        hidden_states: torch.Tensor,
    ) -> None:
        verdict = self.pending_verdict
        self.pending_verdict = None
        num_yt_reqs = max(1, min(YTREE_MAX_REQS, int(self.active_num_reqs or 1)))
        self.active_step = False
        self.active_num_reqs = 0
        if verdict is None or not verdict.is_ytree_step:
            self.step_state[:YTREE_MAX_REQS].zero_()
            return

        self.bind_model_caches(model)
        assert self._mla_base_ptrs is not None
        assert self._mla_block_sizes is not None
        assert self._mla_block_strides is not None
        assert self._mla_row_strides is not None
        assert self._mla_slot_ptrs_buf is not None
        assert self._tail_base_ptrs is not None
        assert self._tail_block_strides is not None
        assert self._tail_row_strides is not None
        assert self._tail_ring_sizes is not None
        assert self._tail_table_ptrs_buf is not None

        num_mla = len(self._mla_layer_names)
        num_tail = len(self._tail_layer_names)

        if slot_mappings_by_layer is not None and num_mla > 0:
            slot_ptrs = tuple(
                int(slot_mappings_by_layer[name].data_ptr())
                for name in self._mla_layer_names
            )
            if slot_ptrs != self._last_slot_ptrs:
                self._mla_slot_ptrs_buf.copy_(
                    torch.tensor(slot_ptrs, dtype=torch.uint64, device="cpu"),
                    non_blocking=True,
                )
                self._last_slot_ptrs = slot_ptrs
        else:
            num_mla = 0

        tail_tbl_stride0 = 1
        if isinstance(attn_metadata, dict) and num_tail > 0:
            tail_tbl_stride0 = int(
                attn_metadata[self._tail_layer_names[0]].block_table.stride(0)
            )
            tbl_ptrs = tuple(
                int(attn_metadata[name].block_table.data_ptr())
                for name in self._tail_layer_names
            )
            if tbl_ptrs != self._last_tbl_ptrs:
                self._tail_table_ptrs_buf.copy_(
                    torch.tensor(tbl_ptrs, dtype=torch.uint64, device="cpu"),
                    non_blocking=True,
                )
                self._last_tbl_ptrs = tbl_ptrs
        else:
            num_tail = 0

        reuse = getattr(speculator, "reuse", None)
        snapshots = getattr(reuse, "snapshots", None)
        has_snaps = isinstance(snapshots, torch.Tensor) and snapshots.ndim == 3
        num_snaps = int(snapshots.shape[0]) if has_snaps else 0
        snap_width = int(snapshots.shape[2]) if has_snaps else 0
        snap_arg = snapshots if has_snaps else self.step_state

        total_progs = max(1, num_mla + num_tail + 1 + num_snaps)
        from vllm.v1.worker.gpu.spec_decode.utils import get_drafter_hidden_states

        spec_h = get_drafter_hidden_states(model, hidden_states)
        has_sep_spec_h = spec_h.data_ptr() != hidden_states.data_ptr()
        _compact_ytree_mla_kv_and_state_kernel[(total_progs, num_yt_reqs)](
            self.step_state,
            verdict.alt_branch_won,
            verdict.move_src_rel,
            verdict.move_dst_rel,
            input_batch.positions,
            hidden_states,
            hidden_states.stride(0),
            spec_h,
            spec_h.stride(0),
            int(hidden_states.shape[-1]),
            self._mla_base_ptrs,
            self._mla_block_sizes,
            self._mla_block_strides,
            self._mla_row_strides,
            self._mla_slot_ptrs_buf,
            num_mla,
            self._tail_base_ptrs,
            self._tail_block_strides,
            self._tail_row_strides,
            self._tail_ring_sizes,
            self._tail_table_ptrs_buf,
            tail_tbl_stride0,
            num_tail,
            snap_arg,
            int(snapshots.stride(0)) if has_snaps else 0,
            int(snapshots.stride(1)) if has_snaps else 0,
            num_snaps,
            snap_width,
            HAS_SEPARATE_SPEC_HIDDEN=has_sep_spec_h,
            HAS_SNAPSHOTS=has_snaps,
            MAX_Q=YTREE_MAX_Q,
            MLA_ROW_BYTES=656,
        )
        self.step_state[:YTREE_MAX_REQS].zero_()
