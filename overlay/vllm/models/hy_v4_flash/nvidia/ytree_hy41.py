# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-CPU-sync 1-Split Dynamic Y-Tree & TP-Local Sharded Greedy Verification
for Tencent Hy4.1-flash (DFly2.1 + FlashWindowIndexer + FlashCompressedIndexer
+ FlashEngram + AdaptiveVerification).

Key architectural invariants:
  1. `req_states.draft_tokens[slot, 0..6]` always retains the unmodified 7-token
     linear DFly2.1 trunk; `(split_d, alt_token, insert_pos)` live in side GPU
     arrays and are injected into `input_ids[q_start + alt_start]` only inside
     `prepare_batch` when `use_tree` activates. Any fallback (adaptive budget
     truncation below `insert_pos + 1`, `C >= 2`, or group-boundary guard)
     automatically sees the untouched linear trunk.
  2. `prepare_batch` runs AFTER `runner.prepare_attn` (so `alt_start` receives
     distinct physical KV storage at logical offset `prefix_len + alt_start`)
     and BEFORE `prepare_inputs_embeds` / `model_state.prepare_inputs` (so
     embeddings and all 3 MRoPE planes see `c2` and `tree_pos = prefix_len +
     split_d + 1`).
  3. Guarding `((prefix_len + split_d + 1) & 3) != 3` guarantees that `c2` never
     completes a 4-token IndexPool group (`next_context % 4 != 0`), so `0`
     post-verify `k_cache` re-pooling is needed.
  4. Persistent device buffer `YTREE_STEP_STATE` (`int32[8]`) is captured by
     pointer inside `<= 8`-token FULL decode CUDA graphs (`swa.py`,
     `indexpool_prepare.py`, `indexpool_ops.py`, `engram_ops.py`) and updated
     in-place before graph replay (`0` extra graph captures, `0` host syncs).
  5. Both `T = 0` (16 B/row TP-local shard argmax, covering Y-Tree AND linear
     `C >= 1` batches with `0` full-vocab `120,832` AllGathers) and `T > 0`
     (disjoint residual rejection + Gumbel-Max resampling) are `KL = 0` exact.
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

YTREE_MAX_Q = 8
YTREE_MAX_REQS = 4
YTREE_MAX_TOKENS = YTREE_MAX_REQS * YTREE_MAX_Q  # 32 (<= 64 FULL CUDA Graph cap)
YTREE_STATE_SLOTS = 64

# Layout of persistent `YTREE_STEP_STATE` (`int32[64, 8]`, active slots `0..YTREE_MAX_REQS-1`):
#   [req, 0] active      (1 when Y-Tree active on request `req`, else 0)
#   [req, 1] q_start     (query start row of request `req`)
#   [req, 2] q_len       (query length of request `req`, <= 8)
#   [req, 3] prefix_len  (committed token count before root)
#   [req, 4] split_d     (0 <= split_d < alt_start - 1; parent of c2 is q_start + split_d)
#   [req, 5] alt_start   (batch row offset of c2 inside request, == q_len - 1)
#   [req, 6] eff_alt     (1 when active, else 0)
#   [req, 7] l_start     (logits start row of request `req`)
_YTREE_STATE_BY_DEV: dict[int, torch.Tensor] = {}


def get_ytree_step_state(device: torch.device | int | str | None = None) -> torch.Tensor:
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    elif isinstance(device, str):
        dev = torch.device(device)
    else:
        dev = device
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


def reset_ytree_step_state(device: torch.device | int | str | None = None) -> None:
    st = get_ytree_step_state(device)
    st.zero_()


def spark_hy41_ytree_enabled() -> bool:
    return os.environ.get("SPARK_HY41_YTREE", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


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
    return float(os.environ.get("SPARK_HY41_YTREE_TAU_SPLIT", "0.85"))


def spark_hy41_ytree_min_alt_utility_t0() -> float:
    return float(os.environ.get("SPARK_HY41_YTREE_MIN_ALT_UTILITY_T0", "0.075"))


def spark_hy41_ytree_min_alt_utility_t1() -> float:
    return float(os.environ.get("SPARK_HY41_YTREE_MIN_ALT_UTILITY_T1", "0.105"))


def spark_hy41_ytree_temp_calib_beta() -> float:
    return float(os.environ.get("SPARK_HY41_YTREE_TEMP_BETA", "0.12"))


def spark_hy41_ytree_max_reqs() -> int:
    raw = os.environ.get("SPARK_HY41_YTREE_MAX_REQS", str(YTREE_MAX_REQS)).strip()
    val = int(raw) if (raw and raw.lstrip("-").isdigit()) else YTREE_MAX_REQS
    return max(1, min(YTREE_MAX_REQS, val))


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
    verification applies (`temperature >= 0`, `top_p == 1.0`, no top_k/min_p/penalties/logprobs)."""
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


@dataclass
class Hy41YTreeVerdict:
    accepted_nodes: torch.Tensor   # int32 [num_reqs, max_cols]
    alt_branch_won: torch.Tensor   # int32 [num_reqs]
    prefix_lens: torch.Tensor      # int32 [num_reqs]
    is_ytree_step: bool


@triton.jit
def _propose_ytree_hy41_kernel(
    draft_tokens_ptr,       # int64 [batch, draft_stride] (read-only!)
    draft_stride,
    runner_up_ptr,          # int64 [batch, ru_stride]
    ru_stride,
    margins_ptr,            # float32 [batch, margin_stride]
    margin_stride,
    conf_probs_ptr,         # float32 [batch, conf_stride] (in/out)
    conf_stride,
    has_conf_head,          # int32: 1 when conf_probs_ptr holds DFly confidence_head
    idx_mapping_ptr,        # int64/int32 [num_reqs]
    next_prefix_len_ptr,    # int32 [max_reqs]: req_states.num_computed_tokens.gpu
    temperature_ptr,        # float32 [max_reqs]
    req_disallow_tree_ptr,  # int32 [max_reqs]
    copy_int_state_ptr,     # int32 [max_reqs, 2] or dummy
    req_has_tree_ptr,       # int32 [max_reqs] (out)
    req_split_depth_ptr,    # int32 [max_reqs] (out)
    req_alt_token_ptr,      # int64 [max_reqs] (out)
    req_insert_pos_ptr,     # int32 [max_reqs] (out)
    logit_tau_split,        # float32
    tau_split,              # float32
    tau_util_t0,            # float32
    tau_util_t1,            # float32
    temp_beta,              # float32
    HAS_COPY_STATE: tl.constexpr,
    PROB_DRAFT_ACTIVE: tl.constexpr = False,
):
    req = tl.program_id(0)
    state = tl.load(idx_mapping_ptr + req)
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
    if PROB_DRAFT_ACTIVE:
        if temp > 0.0:
            tl.store(req_has_tree_ptr + state, 0)
            return
    use_temp_cal = (temp > 0.0) & (temp_beta > 0.0)
    inv_t = tl.where(use_temp_cal, 1.0 / tl.maximum(temp, 1e-4), 1.0)
    step_mass = tl.where(use_temp_cal, 1.0 / (1.0 + temp_beta * temp), 1.0)
    tau_util = tl.where(temp == 0.0, tau_util_t0, tau_util_t1)

    # Derive trunk survivals S_0 .. S_6 strictly from AllGathered Top-2 logit
    # margins (`margins_ptr`), NEVER reading or mutating rank-local `conf_probs_ptr`.
    # This guarantees:
    #   1) 100% bit-identical (has_tree, split_d, alt_token, insert_pos) across TP=2 ranks.
    #   2) 0 perturbation of AdaptiveVerification's 2-step confidence_head ring buffer.
    m0 = tl.load(margins_ptr + req * margin_stride + 0) * inv_t
    m1 = tl.load(margins_ptr + req * margin_stride + 1) * inv_t
    m2 = tl.load(margins_ptr + req * margin_stride + 2) * inv_t
    m3 = tl.load(margins_ptr + req * margin_stride + 3) * inv_t
    m4 = tl.load(margins_ptr + req * margin_stride + 4) * inv_t
    m5 = tl.load(margins_ptr + req * margin_stride + 5) * inv_t
    m6 = tl.load(margins_ptr + req * margin_stride + 6) * inv_t

    t0 = tl.load(draft_tokens_ptr + req * draft_stride + 0)
    t1 = tl.load(draft_tokens_ptr + req * draft_stride + 1)
    t2 = tl.load(draft_tokens_ptr + req * draft_stride + 2)
    t3 = tl.load(draft_tokens_ptr + req * draft_stride + 3)
    t4 = tl.load(draft_tokens_ptr + req * draft_stride + 4)
    t5 = tl.load(draft_tokens_ptr + req * draft_stride + 5)
    t6 = tl.load(draft_tokens_ptr + req * draft_stride + 6)

    q0 = tl.where(t0 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m0, -20.0, 20.0))), 0.0)
    q1 = tl.where(t1 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m1, -20.0, 20.0))), 0.0)
    q2 = tl.where(t2 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m2, -20.0, 20.0))), 0.0)
    q3 = tl.where(t3 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m3, -20.0, 20.0))), 0.0)
    q4 = tl.where(t4 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m4, -20.0, 20.0))), 0.0)
    q5 = tl.where(t5 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m5, -20.0, 20.0))), 0.0)
    q6 = tl.where(t6 >= 0, step_mass / (1.0 + tl.math.exp(-tl.clamp(m6, -20.0, 20.0))), 0.0)

    s0 = q0
    s1 = s0 * q1
    s2 = s1 * q2
    s3 = s2 * q3
    s4 = s3 * q4
    s5 = s4 * q5
    s6 = s5 * q6

    chosen_d = -1
    chosen_u = 0.0
    chosen_ru = tl.zeros((), dtype=tl.int64) - 1

    # Check split depths d in 0..5 (`d == 6` has no trailing trunk slot to trade).
    for d in tl.static_range(0, 6):
        tok_d = tl.load(draft_tokens_ptr + req * draft_stride + d)
        ru_d = tl.load(runner_up_ptr + req * ru_stride + d)
        md_raw = tl.load(margins_ptr + req * margin_stride + d)
        md = md_raw * inv_t
        sig_d = 1.0 / (1.0 + tl.math.exp(-tl.clamp(md, -20.0, 20.0)))
        p1_d = step_mass * sig_d
        p2_d = step_mass * (1.0 - sig_d)
        s_prev = tl.where(
            d == 0,
            1.0,
            tl.where(
                d == 1,
                s0,
                tl.where(d == 2, s1, tl.where(d == 3, s2, tl.where(d == 4, s3, s4))),
            ),
        )
        # Estimate runner-up acceptance survival from parent reach * 2-way runner-up share.
        u_d = s_prev * p2_d
        # IndexPool ratio=4 boundary guard: ensure tree_pos = next_prefix_len + d + 1
        # never completes a 4-token group (`tree_pos % 4 != 3`).
        pool_ok = ((next_prefix_len + d + 1) & 3) != 3
        cand_ok = (
            (chosen_d < 0)
            & pool_ok
            & (tok_d >= 0)
            & (ru_d >= 0)
            & (ru_d != tok_d)
            & tl.where(use_temp_cal, p1_d < tau_split, md_raw < logit_tau_split)
            & (u_d >= tau_util)
            & (u_d > s6)
        )
        chosen_d = tl.where(cand_ok, d, chosen_d)
        chosen_u = tl.where(cand_ok, u_d, chosen_u)
        chosen_ru = tl.where(cand_ok, ru_d, chosen_ru)

    if chosen_d < 0:
        tl.store(req_has_tree_ptr + state, 0)
        return

    # Cap u_alt <= s_{chosen_d} so the 7 sorted survival scores [S'_0 .. S'_6]
    # remain monotonically non-increasing and insert_pos >= chosen_d + 1.
    s_split = tl.where(
        chosen_d == 0,
        s0,
        tl.where(
            chosen_d == 1,
            s1,
            tl.where(
                chosen_d == 2,
                s2,
                tl.where(chosen_d == 3, s3, tl.where(chosen_d == 4, s4, s5)),
            ),
        ),
    )
    u_alt = tl.minimum(chosen_u, s_split)

    # Count how many trunk positions m in [0..5] satisfy m <= chosen_d or S_m >= u_alt.
    # Since S_0 >= S_1 >= ... >= S_5 and u_alt <= S_{chosen_d}, this equals insert_pos in [chosen_d + 1 .. 6]!
    insert_pos = (
        ((0 <= chosen_d) | (s0 >= u_alt)).to(tl.int32)
        + ((1 <= chosen_d) | (s1 >= u_alt)).to(tl.int32)
        + ((2 <= chosen_d) | (s2 >= u_alt)).to(tl.int32)
        + ((3 <= chosen_d) | (s3 >= u_alt)).to(tl.int32)
        + ((4 <= chosen_d) | (s4 >= u_alt)).to(tl.int32)
        + ((5 <= chosen_d) | (s5 >= u_alt)).to(tl.int32)
    )

    tl.store(req_has_tree_ptr + state, 1)
    tl.store(req_split_depth_ptr + state, chosen_d)
    tl.store(req_alt_token_ptr + state, chosen_ru)
    tl.store(req_insert_pos_ptr + state, insert_pos)


@triton.jit
def _prepare_ytree_hy41_batch_kernel(
    step_state_ptr,         # int32 [>=4, 8] (out)
    positions_ptr,          # int64 [num_tokens_padded] (in/out)
    input_ids_ptr,          # int32 [num_tokens_padded] (in/out)
    query_start_loc_ptr,    # int32 [num_reqs + 1]
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    idx_mapping_ptr,        # int64/int32 [num_reqs]
    prefill_len_ptr,        # int32 [max_reqs]
    req_disallow_tree_ptr,  # int32 [max_reqs]
    req_has_tree_ptr,       # int32 [max_reqs] (consumed -> 0)
    req_split_depth_ptr,    # int32 [max_reqs]
    req_alt_token_ptr,      # int64 [max_reqs]
    req_insert_pos_ptr,     # int32 [max_reqs]
    next_primary_ptr,       # int32 [total_logits] (out)
    next_primary_row_ptr,   # int32 [total_logits] (out)
    next_alt_ptr,           # int32 [total_logits] (out)
    next_alt_row_ptr,       # int32 [total_logits] (out)
    prefix_lens_ptr,        # int32 [num_reqs] (out)
    num_reqs,               # int32 (1 <= num_reqs <= 4)
    force_linear,           # int32
    MAX_Q: tl.constexpr,    # 8
):
    req = tl.program_id(0)
    st_base = step_state_ptr + req * 8
    if req >= num_reqs:
        tl.store(st_base + 0, 0)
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

    disallowed = (force_linear != 0) | (tl.load(req_disallow_tree_ptr + state) != 0)
    has_tree = tl.load(req_has_tree_ptr + state)
    split_d = tl.load(req_split_depth_ptr + state)
    alt_tok = tl.load(req_alt_token_ptr + state).to(tl.int32)
    insert_pos = tl.load(req_insert_pos_ptr + state)
    # Always consume the one-step Y-Tree proposal flag.
    tl.store(req_has_tree_ptr + state, 0)

    num_drafts = l_len - 1
    alt_start = q_len - 1
    eff_trunk = q_len - 2
    tree_pos = computed + split_d + 1
    pool_ok = (tree_pos & 3) != 3

    is_pure_decode = (
        (computed >= prefill)
        & (q_len == l_len)
        & (q_len >= 2)
        & (q_len <= MAX_Q)
    )
    # Primary child of split_d sits at q_start + split_d + 1.
    safe_prim_idx = q_start + tl.minimum(split_d + 1, tl.maximum(q_len - 1, 0))
    prim_tok_at_split = tl.load(input_ids_ptr + safe_prim_idx)

    use_tree = (
        (~disallowed)
        & (has_tree != 0)
        & is_pure_decode
        & (q_len >= 3)
        & pool_ok
        & (split_d >= 0)
        & (split_d < eff_trunk)
        & (insert_pos >= split_d + 1)
        & (num_drafts >= insert_pos + 1)
        & (alt_tok >= 0)
        & (alt_tok != prim_tok_at_split)
    )

    if use_tree:
        tl.store(input_ids_ptr + q_start + alt_start, alt_tok)
        tl.store(positions_ptr + q_start + alt_start, tree_pos.to(tl.int64))
        tl.store(st_base + 0, 1)
        tl.store(st_base + 1, q_start)
        tl.store(st_base + 2, q_len)
        tl.store(st_base + 3, computed)
        tl.store(st_base + 4, split_d)
        tl.store(st_base + 5, alt_start)
        tl.store(st_base + 6, 1)
        tl.store(st_base + 7, l_start)
    else:
        tl.store(st_base + 0, 0)

    u_offs = tl.arange(0, MAX_Q)
    in_l = u_offs < l_len
    next_u = u_offs + 1
    has_next_primary = is_pure_decode & tl.where(
        use_tree,
        u_offs < eff_trunk,
        next_u <= num_drafts,
    )
    safe_next_idx = q_start + tl.minimum(next_u, tl.maximum(q_len - 1, 0))
    next_tok = tl.load(input_ids_ptr + safe_next_idx, mask=in_l, other=-1)
    p_tok = tl.where(has_next_primary, next_tok, -1)
    p_row = tl.where(has_next_primary, next_u, -1)

    is_split = use_tree & (u_offs == split_d)
    a_tok = tl.where(is_split, alt_tok, -1)
    a_row = tl.where(is_split, alt_start, -1)

    tl.store(next_primary_ptr + l_start + u_offs, p_tok, mask=in_l)
    tl.store(next_primary_row_ptr + l_start + u_offs, p_row, mask=in_l)
    tl.store(next_alt_ptr + l_start + u_offs, a_tok, mask=in_l)
    tl.store(next_alt_row_ptr + l_start + u_offs, a_row, mask=in_l)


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
        keep = (a_nan & ((~b_nan) | (best_i < i_r))) | (
            (~a_nan)
            & (~b_nan)
            & ((best_v > v_r) | ((best_v == v_r) & (best_i < i_r)))
        )
        best_v = tl.where(keep, best_v, v_r)
        best_i = tl.where(keep, best_i, i_r)
    return best_i.to(tl.int64)


@triton.jit
def _greedy_tp_local_verify_kernel(
    sampled_ptr,            # int64 [num_reqs, sampled_stride]
    sampled_stride,
    num_sampled_ptr,        # int32 [num_reqs]
    accepted_nodes_ptr,     # int32 [num_reqs, nodes_stride]
    nodes_stride,
    alt_branch_won_ptr,     # int32 [num_reqs]
    pairs_ptr,              # float32 [total_logits, PAIR_WIDTH * TP_SIZE]
    pairs_stride,
    input_ids_ptr,          # int32 [num_tokens] (used when IS_YTREE == False)
    positions_ptr,          # int64 [num_tokens]
    query_start_loc_ptr,    # int32 [num_reqs + 1]
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    idx_mapping_ptr,        # int64/int32 [num_reqs]
    prefill_len_ptr,        # int32 [max_reqs]
    next_primary_ptr,       # int32 [total_logits] (used when IS_YTREE == True)
    next_primary_row_ptr,   # int32 [total_logits]
    next_alt_ptr,           # int32 [total_logits]
    next_alt_row_ptr,       # int32 [total_logits]
    IS_YTREE: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    PAIR_WIDTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
):
    req = tl.program_id(0)
    l_start = tl.load(cu_num_logits_ptr + req)
    l_end = tl.load(cu_num_logits_ptr + req + 1)
    n_nodes = l_end - l_start
    max_node = tl.maximum(n_nodes - 1, 0)

    q_start = tl.load(query_start_loc_ptr + req)
    q_end = tl.load(query_start_loc_ptr + req + 1)
    #combine_sampled_and_draft_tokens places a request's logits rows at [q_end - n_nodes, q_end).
    first_tok_row = q_end - n_nodes
    state = tl.load(idx_mapping_ptr + req)
    prefill_len = tl.load(prefill_len_ptr + state)
    root_pos = tl.load(positions_ptr + tl.maximum(first_tok_row, q_start))
    past_prefill = root_pos >= prefill_len

    # Fill unused sampled columns with -1 to match stock SamplerOutput contract.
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
        tgt = _pair_row_first_argmax(
            pairs_ptr, g_cur, pairs_stride, alive, PAIR_WIDTH, TP_SIZE
        )
        if IS_YTREE:
            p_tok = tl.load(next_primary_ptr + g_cur, mask=alive, other=-1).to(tl.int64)
            p_row = tl.load(next_primary_row_ptr + g_cur, mask=alive, other=-1)
            a_tok = tl.load(next_alt_ptr + g_cur, mask=alive, other=-1).to(tl.int64)
            a_row = tl.load(next_alt_row_ptr + g_cur, mask=alive, other=-1)
        else:
            p_row = cur + 1
            has_p = past_prefill & (p_row < n_nodes)
            safe_q = first_tok_row + tl.minimum(p_row, max_node)
            p_tok = tl.where(
                has_p,
                tl.load(input_ids_ptr + safe_q, mask=alive & has_p, other=-1).to(tl.int64),
                -1,
            )
            p_row = tl.where(has_p, p_row, -1)
            a_tok = tl.zeros((), dtype=tl.int64) - 1
            a_row = tl.zeros((), dtype=tl.int32) - 1

        take_p = alive & (p_tok >= 0) & (p_row > cur) & (tgt == p_tok)
        take_a = (
            alive
            & (~take_p)
            & (a_tok >= 0)
            & (a_row > cur)
            & (a_tok != p_tok)
            & (tgt == a_tok)
        )
        emit_tok = tl.where(take_p, p_tok, tl.where(take_a, a_tok, tgt))
        tl.store(sampled_ptr + req * sampled_stride + acc, emit_tok, mask=alive)
        step_ok = take_p | take_a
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
    tgt_leaf = _pair_row_first_argmax(
        pairs_ptr, l_start + safe_leaf, pairs_stride, alive, PAIR_WIDTH, TP_SIZE
    )
    tl.store(sampled_ptr + req * sampled_stride + acc, tgt_leaf, mask=alive)
    tl.store(num_sampled_ptr + req, acc + 1)
    if IS_YTREE:
        tl.store(alt_branch_won_ptr + req, took_alt)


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
    local_logits_ptr,       # float32/bfloat16 [num_logits, V_shard]
    logits_stride,
    bmax_ptr,               # float32 [num_logits, blk_stride]
    bsum_ptr,               # float32 [num_logits, blk_stride]
    gval_b_ptr,             # float32 [num_logits, blk_stride]
    gtok_b_ptr,             # int32   [num_logits, blk_stride]
    gval_r_ptr,             # float32 [num_logits, blk_stride]
    gtok_r_ptr,             # int32   [num_logits, blk_stride]
    blk_stride,
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    query_start_loc_ptr,    # int32 [num_reqs + 1]
    idx_mapping_ptr,        # int32/int64 [num_reqs]
    prefill_len_ptr,        # int32 [max_reqs]
    positions_ptr,          # int64 [num_tokens]
    input_ids_ptr,          # int32 [num_tokens]
    seeds_ptr,              # int64 [max_reqs]
    temperature_ptr,        # float32 [max_reqs]
    next_primary_ptr,       # int32 [YTREE_MAX_Q]
    next_primary_row_ptr,   # int32 [YTREE_MAX_Q]
    next_alt_ptr,           # int32 [YTREE_MAX_Q]
    next_alt_row_ptr,       # int32 [YTREE_MAX_Q]
    sparse_ids_ptr,         # int32 [max_reqs, 7, 8] or dummy
    sparse_chosen_prob_ptr, # float32 [max_reqs, 7] or dummy
    sparse_chosen_id_ptr,   # int32 [max_reqs, 7] or dummy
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
    is_greedy = raw_temp == 0.0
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
    local_logits_ptr,       # float32/bfloat16 [num_logits, V_shard]
    logits_stride,
    bmax_ptr,               # float32 [num_logits, blk_stride]
    bsum_ptr,               # float32 [num_logits, blk_stride]
    gval_b_ptr,             # float32 [num_logits, blk_stride]
    gtok_b_ptr,             # int32   [num_logits, blk_stride]
    gval_r_ptr,             # float32 [num_logits, blk_stride]
    gtok_r_ptr,             # int32   [num_logits, blk_stride]
    blk_stride,
    pack_out_ptr,           # float32 [num_logits, 8 or 16] (32 or 64 B/row)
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
    is_greedy = raw_temp == 0.0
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
    sampled_ptr,            # int64 [num_reqs, sampled_stride]
    sampled_stride,
    num_sampled_ptr,        # int32 [num_reqs]
    accepted_nodes_ptr,     # int32 [num_reqs, nodes_stride]
    nodes_stride,
    alt_branch_won_ptr,     # int32 [num_reqs]
    gathered_pack_ptr,      # float32 [num_logits, PACK_WIDTH * TP_SIZE]
    pack_stride,
    input_ids_ptr,          # int32 [num_tokens]
    positions_ptr,          # int64 [num_tokens]
    query_start_loc_ptr,    # int32 [num_reqs + 1]
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    idx_mapping_ptr,        # int32/int64 [num_reqs]
    prefill_len_ptr,        # int32 [max_reqs]
    seeds_ptr,              # int64 [max_reqs]
    temperature_ptr,        # float32 [max_reqs]
    next_primary_ptr,       # int32 [YTREE_MAX_Q]
    next_primary_row_ptr,   # int32 [YTREE_MAX_Q]
    next_alt_ptr,           # int32 [YTREE_MAX_Q]
    next_alt_row_ptr,       # int32 [YTREE_MAX_Q]
    sparse_ids_ptr,         # int32 [max_reqs, 7, 8] or dummy
    sparse_probs_ptr,       # float32 [max_reqs, 7, 8] or dummy
    sparse_chosen_prob_ptr, # float32 [max_reqs, 7] or dummy
    sparse_chosen_id_ptr,   # int32 [max_reqs, 7] or dummy
    IS_YTREE: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    PACK_WIDTH: tl.constexpr,
    TP_SIZE: tl.constexpr,
    HAS_SPARSE_TOP8: tl.constexpr = False,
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
    is_greedy = raw_temp == 0.0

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
        tl.store(sampled_ptr + req * sampled_stride + acc, emit_tok, mask=alive)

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


@triton.jit
def _ytree_stochastic_lse_block_kernel(
    logits_ptr,             # float32/bfloat16 [num_logits, vocab_size]
    logits_stride,
    local_max_ptr,          # float32 [num_logits, num_blocks]
    local_sumexp_ptr,       # float32 [num_logits, num_blocks]
    local_arg_ptr,          # int32 [num_logits, num_blocks]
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
    vals = tl.load(logits_ptr + row * logits_stride + offs, mask=m, other=-float("inf")).to(tl.float32)
    if APPLY_TEMP:
        lo = tl.zeros((), dtype=tl.int32)
        hi = num_reqs
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            c_mid = tl.load(cu_num_logits_ptr + mid, mask=mid <= num_reqs, other=0x7FFFFFFF)
            take_hi = c_mid <= row_i32
            lo = tl.where(take_hi, mid, lo)
            hi = tl.where(take_hi, hi, mid)
        state = tl.load(idx_mapping_ptr + lo)
        raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
        vals = tl.where(
            raw_temp > 0.0,
            vals * (1.0 / tl.maximum(raw_temp, 1e-6)),
            vals,
        )
    vals = tl.where(vals != vals, -float("inf"), vals)
    bmax = tl.max(vals, axis=0)
    li_g = tl.min(
        tl.where(m & (vals == bmax), tl.arange(0, VOCAB_BLOCK), VOCAB_BLOCK),
        axis=0,
    )
    barg = blk * VOCAB_BLOCK + tl.where(bmax > -float("inf"), li_g, 0)
    bsum = tl.where(bmax > -float("inf"), tl.sum(tl.exp(vals - bmax), axis=0), 0.0)
    tl.store(local_max_ptr + row * local_stride + blk, bmax)
    tl.store(local_sumexp_ptr + row * local_stride + blk, bsum)
    tl.store(local_arg_ptr + row * local_stride + blk, barg.to(tl.int32))


@triton.jit
def _ytree_stochastic_walk_kernel(
    sampled_ptr,            # int64 [num_reqs, sampled_stride]
    sampled_stride,
    num_sampled_ptr,        # int32 [num_reqs]
    accepted_nodes_ptr,     # int32 [num_reqs, nodes_stride]
    nodes_stride,
    alt_branch_won_ptr,     # int32 [num_reqs]
    terminal_row_ptr,       # int32 [num_reqs]
    mask_tok0_ptr,          # int32 [num_reqs]
    mask_tok1_ptr,          # int32 [num_reqs]
    logits_ptr,             # float32/bfloat16 [num_logits, vocab_size]
    logits_stride,
    local_max_ptr,          # float32 [num_logits, num_blocks]
    local_sumexp_ptr,       # float32 [num_logits, num_blocks]
    local_arg_ptr,          # int32 [num_logits, num_blocks]
    local_stride,
    next_primary_ptr,       # int32 [num_logits]
    next_primary_row_ptr,   # int32 [num_logits]
    next_alt_ptr,           # int32 [num_logits]
    next_alt_row_ptr,       # int32 [num_logits]
    cu_num_logits_ptr,      # int32 [num_reqs + 1]
    idx_mapping_ptr,        # int64/int32 [num_reqs]
    seeds_ptr,              # int64 [max_reqs]
    temperature_ptr,        # float32 [max_reqs]
    prefix_lens_ptr,        # int32 [num_reqs]
    vocab_num_blocks,
    PADDED_BLOCKS: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    APPLY_TEMP: tl.constexpr,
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

    cur = tl.zeros((), dtype=tl.int32)
    acc = tl.zeros((), dtype=tl.int32)
    took_alt = tl.zeros((), dtype=tl.int32)
    term_m0 = tl.zeros((), dtype=tl.int32) - 1
    term_m1 = tl.zeros((), dtype=tl.int32) - 1
    alive = n_nodes > 0
    tl.store(accepted_nodes_ptr + req * nodes_stride + 0, 0)

    blk_offs = tl.arange(0, PADDED_BLOCKS)
    blk_mask = blk_offs < vocab_num_blocks

    for _ in tl.static_range(0, MAX_DEPTH):
        safe_cur = tl.minimum(cur, max_node)
        g_cur = l_start + safe_cur
        p_tok = tl.load(next_primary_ptr + g_cur, mask=alive, other=-1)
        p_row = tl.load(next_primary_row_ptr + g_cur, mask=alive, other=-1)
        a_tok = tl.load(next_alt_ptr + g_cur, mask=alive, other=-1)
        a_row = tl.load(next_alt_row_ptr + g_cur, mask=alive, other=-1)

        has_edge = alive & (p_tok >= 0) & (p_row > cur)
        has_alt = has_edge & (a_tok >= 0) & (a_row > cur) & (a_tok != p_tok)
        maxes = tl.load(
            local_max_ptr + g_cur.to(tl.int64) * local_stride + blk_offs,
            mask=blk_mask & has_edge,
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
            mask=has_edge & is_greedy,
            other=-1,
        )
        take_p_g = has_edge & (greedy_tok == p_tok)
        take_a_g = has_alt & (~take_p_g) & (greedy_tok == a_tok)

        sums = tl.load(
            local_sumexp_ptr + g_cur.to(tl.int64) * local_stride + blk_offs,
            mask=blk_mask & has_edge & (~is_greedy),
            other=0.0,
        )
        lse = tl.where(
            gmax > -float("inf"),
            gmax + tl.log(tl.sum(sums * tl.exp(maxes - gmax), axis=0)),
            0.0,
        )

        p_logit = tl.load(
            logits_ptr + g_cur.to(tl.int64) * logits_stride + tl.maximum(p_tok, 0),
            mask=has_edge & (~is_greedy),
            other=-float("inf"),
        ).to(tl.float32)
        if APPLY_TEMP:
            p_logit = p_logit * inv_temp
        p1 = tl.where(has_edge & (~is_greedy), tl.exp(p_logit - lse), 0.0)

        a_logit = tl.load(
            logits_ptr + g_cur.to(tl.int64) * logits_stride + tl.maximum(a_tok, 0),
            mask=has_alt & (~is_greedy),
            other=-float("inf"),
        ).to(tl.float32)
        if APPLY_TEMP:
            a_logit = a_logit * inv_temp
        p2 = tl.where(has_alt & (~is_greedy), tl.exp(a_logit - lse), 0.0)

        step_pos = (prefix_len + acc).to(tl.int64)
        u = tl_rand32(spec_step_seed(base_seed, 0), step_pos, False)
        take_p_s = has_edge & (u < p1)
        take_a_s = has_alt & (~take_p_s) & (u < (p1 + p2))

        take_p = tl.where(is_greedy, take_p_g, take_p_s)
        take_a = tl.where(is_greedy, take_a_g, take_a_s)
        step_ok = take_p | take_a

        emit_tok = tl.where(take_p, p_tok, a_tok).to(tl.int64)
        tl.store(sampled_ptr + req * sampled_stride + acc, emit_tok, mask=step_ok)
        rej_here = alive & (~step_ok)
        term_m0 = tl.where(rej_here & has_edge & (~is_greedy), p_tok, term_m0)
        term_m1 = tl.where(rej_here & has_alt & (~is_greedy), a_tok, term_m1)

        next_cur = tl.where(take_p, p_row, tl.where(take_a, a_row, cur))
        next_acc = tl.where(step_ok, acc + 1, acc)
        tl.store(accepted_nodes_ptr + req * nodes_stride + next_acc, next_cur, mask=step_ok)
        cur = next_cur
        acc = next_acc
        took_alt = tl.where(take_a, 1, took_alt)
        alive = step_ok

    tl.store(terminal_row_ptr + req, l_start + tl.minimum(cur, max_node))
    tl.store(mask_tok0_ptr + req, term_m0)
    tl.store(mask_tok1_ptr + req, term_m1)
    tl.store(num_sampled_ptr + req, acc + 1)
    tl.store(alt_branch_won_ptr + req, took_alt)


@triton.jit
def _ytree_stochastic_gumbel_block_kernel(
    logits_ptr,
    logits_stride,
    terminal_row_ptr,
    mask_tok0_ptr,
    mask_tok1_ptr,
    idx_mapping_ptr,
    seeds_ptr,
    temperature_ptr,
    prefix_lens_ptr,
    num_sampled_ptr,
    block_max_ptr,
    block_arg_ptr,
    blk_stride,
    vocab_size,
    VOCAB_BLOCK: tl.constexpr,
    APPLY_TEMP: tl.constexpr,
):
    blk = tl.program_id(0)
    req = tl.program_id(1)
    offs = blk * VOCAB_BLOCK + tl.arange(0, VOCAB_BLOCK)
    m = offs < vocab_size
    row = tl.load(terminal_row_ptr + req).to(tl.int64)
    m0 = tl.load(mask_tok0_ptr + req)
    m1 = tl.load(mask_tok1_ptr + req)
    vals = tl.load(logits_ptr + row * logits_stride + offs, mask=m, other=-float("inf")).to(tl.float32)

    state = tl.load(idx_mapping_ptr + req)
    base_seed = tl.load(seeds_ptr + state)
    raw_temp = tl.load(temperature_ptr + state).to(tl.float32)
    is_greedy = raw_temp <= 0.0
    temp = tl.maximum(raw_temp, 1e-6)
    if APPLY_TEMP:
        vals = tl.where(is_greedy, vals, vals * (1.0 / temp))
    vals = tl.where((offs == m0) | (offs == m1) | (vals != vals), -float("inf"), vals)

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
def _ytree_stochastic_gumbel_reduce_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    block_max_ptr,
    block_arg_ptr,
    blk_stride,
    mask_tok0_ptr,
    mask_tok1_ptr,
    vocab_num_blocks,
    PADDED_BLOCKS: tl.constexpr,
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
    if best_val == -float("inf"):
        m1 = tl.load(mask_tok1_ptr + req).to(tl.int64)
        m0 = tl.load(mask_tok0_ptr + req).to(tl.int64)
        fb = tl.where(m1 >= 0, m1, m0)
        tok = tl.where(fb >= 0, fb, 0)
    acc = tl.load(num_sampled_ptr + req) - 1
    if acc >= 0:
        tl.store(sampled_ptr + req * sampled_stride + acc, tok)


@triton.jit
def _compact_ytree_mla_kv_and_state_kernel(
    step_state_ptr,         # int32 [>=4, 8]
    alt_branch_won_ptr,     # int32 [num_reqs]
    positions_ptr,          # int64 [num_tokens] (restored to prefix_len + j)
    hidden_ptr,             # bfloat16 [num_tokens, hidden_size]
    hidden_stride0,
    spec_hidden_ptr,        # bfloat16 [num_tokens, hidden_size] (if distinct)
    spec_hidden_stride0,
    hidden_size,
    mla_base_ptrs,          # uint64 [num_mla_layers]
    mla_block_sizes,        # int32 [num_mla_layers]
    mla_block_strides,      # int64 [num_mla_layers]
    mla_row_strides,        # int64 [num_mla_layers]
    mla_slot_ptrs,          # uint64 [num_mla_layers] (per-layer slot_mapping ptr)
    num_mla_layers,
    tail_base_ptrs,         # uint64 [num_tail_layers]
    tail_block_strides,     # int64 [num_tail_layers]
    tail_row_strides,       # int64 [num_tail_layers]
    tail_ring_sizes,        # int32 [num_tail_layers]
    tail_table_ptrs,        # uint64 [num_tail_layers] (per-layer tm.block_table ptr)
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
    split_d = tl.load(st_base + 4)
    alt_start = tl.load(st_base + 5)

    # Program 0 per active request restores linear positions [q_start .. q_start + q_len).
    if pid == 0:
        j_offs = tl.arange(0, MAX_Q)
        tl.store(
            positions_ptr + q_start + j_offs,
            (prefix_len + j_offs).to(tl.int64),
            mask=j_offs < q_len,
        )

    if tl.load(alt_branch_won_ptr + req) == 0:
        return

    dst_rel = split_d + 1
    src_row = q_start + alt_start
    dst_row = q_start + dst_rel
    src_logical = prefix_len + alt_start
    dst_logical = prefix_len + dst_rel

    # Programs [0 .. num_mla_layers - 1]: compact 42 target MLA fp8_ds_mla KV slots (656 B each).
    if pid < num_mla_layers:
        kv_base = tl.load(mla_base_ptrs + pid).to(tl.pointer_type(tl.uint8))
        bsize = tl.load(mla_block_sizes + pid).to(tl.int64)
        bstride = tl.load(mla_block_strides + pid)
        rstride = tl.load(mla_row_strides + pid)
        slot_ptr = tl.load(mla_slot_ptrs + pid).to(tl.pointer_type(tl.int64))
        s_slot = tl.load(slot_ptr + src_row)
        d_slot = tl.load(slot_ptr + dst_row)
        if (s_slot >= 0) & (d_slot >= 0) & (s_slot != d_slot):
            s_off = (s_slot // bsize) * bstride + (s_slot % bsize) * rstride
            d_off = (d_slot // bsize) * bstride + (d_slot % bsize) * rstride
            b_offs = tl.arange(0, 1024)
            bm = b_offs < MLA_ROW_BYTES
            vals = tl.load(kv_base + s_off + b_offs, mask=bm, other=0)
            tl.store(kv_base + d_off + b_offs, vals, mask=bm)
        return

    # Programs [num_mla_layers .. num_mla_layers + num_tail_layers - 1]: compact 12 IndexPool tail_caches (131 fp32).
    t_idx = pid - num_mla_layers
    if t_idx < num_tail_layers:
        t_base = tl.load(tail_base_ptrs + t_idx).to(tl.pointer_type(tl.float32))
        tb_stride = tl.load(tail_block_strides + t_idx)
        tr_stride = tl.load(tail_row_strides + t_idx)
        ring = tl.load(tail_ring_sizes + t_idx)
        tbl_ptr = tl.load(tail_table_ptrs + t_idx).to(tl.pointer_type(tl.int32))
        blk = tl.load(tbl_ptr + req.to(tl.int64) * tail_table_stride0).to(tl.int64)
        s_ring = src_logical % ring
        d_ring = dst_logical % ring
        if s_ring != d_ring:
            c_offs = tl.arange(0, 256)
            cm = c_offs < 131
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

    # Program num_mla_layers + num_tail_layers: compact hidden_states [3072] BF16.
    extra_id = t_idx - num_tail_layers
    if extra_id == 0:
        for col0 in range(0, hidden_size, 1024):
            cols = col0 + tl.arange(0, 1024)
            hm = cols < hidden_size
            hvals = tl.load(
                hidden_ptr + src_row.to(tl.int64) * hidden_stride0 + cols,
                mask=hm,
                other=0.0,
            )
            tl.store(
                hidden_ptr + dst_row.to(tl.int64) * hidden_stride0 + cols,
                hvals,
                mask=hm,
            )
            if HAS_SEPARATE_SPEC_HIDDEN:
                shvals = tl.load(
                    spec_hidden_ptr + src_row.to(tl.int64) * spec_hidden_stride0 + cols,
                    mask=hm,
                    other=0.0,
                )
                tl.store(
                    spec_hidden_ptr + dst_row.to(tl.int64) * spec_hidden_stride0 + cols,
                    shvals,
                    mask=hm,
                )
        return

    # Remaining programs: compact HYV4DFlyTargetReuse.snapshots [num_snaps, max_toks, 2048] + remap src_logical -> dst_logical!
    if HAS_SNAPSHOTS:
        s_id = extra_id - 1
        if s_id < num_snaps:
            for col0 in range(0, snap_width, 1024):
                cols = col0 + tl.arange(0, 1024)
                sm = cols < snap_width
                sv = tl.load(
                    snapshots_ptr
                    + s_id.to(tl.int64) * snap_stride0
                    + src_row.to(tl.int64) * snap_stride1
                    + cols,
                    mask=sm,
                    other=-1,
                )
                sv = tl.where(sv == src_logical, dst_logical, sv)
                tl.store(
                    snapshots_ptr
                    + s_id.to(tl.int64) * snap_stride0
                    + dst_row.to(tl.int64) * snap_stride1
                    + cols,
                    sv,
                    mask=sm,
                )


class Hy41YTreeManager:
    """Manages persistent GPU buffers for Hy4.1-flash 1-Split Dynamic Y-Tree
    and 16 B/row TP-Local Sharded Target Greedy Verification."""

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
        self.req_split_depth = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self.req_alt_token = torch.full(
            (max_num_reqs,), -1, dtype=torch.int64, device=device
        )
        self.req_insert_pos = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )

        self.max_ytree_reqs = spark_hy41_ytree_max_reqs()
        self.next_primary = torch.full(
            (YTREE_MAX_TOKENS,), -1, dtype=torch.int32, device=device
        )
        self.next_primary_row = torch.full(
            (YTREE_MAX_TOKENS,), -1, dtype=torch.int32, device=device
        )
        self.next_alt = torch.full(
            (YTREE_MAX_TOKENS,), -1, dtype=torch.int32, device=device
        )
        self.next_alt_row = torch.full(
            (YTREE_MAX_TOKENS,), -1, dtype=torch.int32, device=device
        )
        self.prefix_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)

        max_logit_rows = max(64, max_num_reqs * (max_verify_steps + 1))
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

        # Stochastic Y-Tree scratch (up to 32 rows across <=4 requests x 256 blocks)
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
        self._stoch_mask0 = torch.full(
            (YTREE_MAX_REQS,), -1, dtype=torch.int32, device=device
        )
        self.active_num_reqs = 0
        self._stoch_mask1 = torch.full(
            (YTREE_MAX_REQS,), -1, dtype=torch.int32, device=device
        )

        # Bound model cache pointer tables (populated once after KV cache init)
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
        # Pre-warm Triton JIT for _compact_ytree_mla_kv_and_state_kernel at startup
        # (step_state[0] == 0 exits immediately on the first instruction with 0 writes).
        self.step_state.zero_()
        _dummy_won = torch.zeros(1, dtype=torch.int32, device=dev)
        _dummy_pos = torch.zeros(YTREE_MAX_Q, dtype=torch.int64, device=dev)
        _dummy_h = torch.empty((1, 3072), dtype=torch.bfloat16, device=dev)
        _dummy_snap = torch.empty((1, 1, 1), dtype=torch.int32, device=dev)
        for _sep in (False, True):
            for _hsnap in (True, False):
                _compact_ytree_mla_kv_and_state_kernel[(1, 1)](
                    self.step_state,
                    _dummy_won,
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
        del _dummy_won, _dummy_pos, _dummy_h, _dummy_snap
        if os.environ.get("SPARK_HY41_YTREE_DEBUG", "0") == "1":
            print(
                f"[YTREE_BIND] mla={len(mla_names)} bsizes={set(mla_bsizes)} "
                f"rstrides={set(mla_rstrides)} bstrides={set(mla_bstrides)} "
                f"tail={len(tail_names)} rings={set(tail_rings)} "
                f"tr_strides={set(tail_rstrides)} tb_strides={set(tail_bstrides)}",
                flush=True,
            )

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
            idx = torch.tensor(
                self._pending_clears, dtype=torch.int64, device=self.device
            )
            self.req_has_tree.index_fill_(0, idx, 0)
            self._pending_clears.clear()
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
            self.req_has_tree.index_fill_(0, idx_mapping, 0)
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
        idx_mapping_np: np.ndarray | None = None,
        has_structured_output_reqs: bool = False,
        copy_override_active: bool = False,
        copy_int_state: torch.Tensor | None = None,
    ) -> None:
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs == 0:
            return
        if (
            not spark_hy41_ytree_enabled()
            or copy_override_active
            or has_structured_output_reqs
            or num_reqs > self.max_ytree_reqs
            or self.num_draft_steps != 7
            or (idx_mapping_np is not None and self.any_disallowed(idx_mapping_np))
        ):
            self.clear_batch_trees(idx_mapping, idx_mapping_np)
            return

        tau_s = min(max(spark_hy41_ytree_tau_split(), 1e-4), 1.0 - 1e-4)
        logit_tau = math.log(tau_s / (1.0 - tau_s))
        conf_buf = (
            confidence_probs
            if confidence_probs is not None
            else top2_margins
        )
        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
            get_active_sparse_prob_draft_state,
        )
        _sp_state = get_active_sparse_prob_draft_state()
        prob_draft_active = bool(_sp_state is not None and _sp_state.enabled)
        if prob_draft_active and idx_mapping_np is not None:
            valid_slots = [int(s) for s in idx_mapping_np[:num_reqs] if int(s) >= 0]
            if valid_slots and any(self.req_temp_np[si] > 0.0 for si in valid_slots):
                self.clear_batch_trees(idx_mapping, idx_mapping_np)
                return
        has_copy_state = copy_int_state is not None
        _propose_ytree_hy41_kernel[(num_reqs,)](
            draft_tokens,
            draft_tokens.stride(0),
            runner_up_tokens,
            runner_up_tokens.stride(0),
            top2_margins,
            top2_margins.stride(0),
            conf_buf,
            conf_buf.stride(0),
            1 if (has_conf_head and confidence_probs is not None) else 0,
            idx_mapping,
            next_prefix_len_gpu,
            temperature_gpu,
            self.req_disallow_tree,
            copy_int_state if has_copy_state else self.req_disallow_tree,
            self.req_has_tree,
            self.req_split_depth,
            self.req_alt_token,
            self.req_insert_pos,
            float(logit_tau),
            float(tau_s),
            float(spark_hy41_ytree_min_alt_utility_t0()),
            float(spark_hy41_ytree_min_alt_utility_t1()),
            float(spark_hy41_ytree_temp_calib_beta()),
            HAS_COPY_STATE=has_copy_state,
            PROB_DRAFT_ACTIVE=prob_draft_active,
        )
        if idx_mapping_np is not None:
            for s in idx_mapping_np:
                si = int(s)
                if (
                    si >= 0
                    and not self.req_disallow_tree_np[si]
                    and not (prob_draft_active and self.req_temp_np[si] > 0.0)
                ):
                    self._pending_tree_slots.add(si)
        else:
            for si in range(self.max_num_reqs):
                if not self.req_disallow_tree_np[si] and not (
                    prob_draft_active and self.req_temp_np[si] > 0.0
                ):
                    self._pending_tree_slots.add(si)

    def mask_copy_overrides(
        self,
        idx_mapping: torch.Tensor,
        copy_int_state: torch.Tensor,
    ) -> None:
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs <= 0 or num_reqs > self.max_ytree_reqs:
            return
        # When CopyDrafter owns a pending copy proposal (int_state[slot, 1] > 0),
        # disable Y-Tree on that slot so the linear copy sequence runs untouched.
        slots = idx_mapping[:num_reqs]
        zeros = torch.zeros_like(self.req_has_tree[slots])
        self.req_has_tree[slots] = torch.where(
            copy_int_state[slots, 1] > 0,
            zeros,
            self.req_has_tree[slots],
        )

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
                if prob_draft_active:
                    all_prob_blocked = any(self.req_temp_np[s] > 0.0 for s in valid_slots)

        if (
            num_reqs <= 0
            or num_reqs > self.max_ytree_reqs
            or input_batch.has_prefill
            or input_batch.num_draft_tokens <= 0
            or int(input_batch.num_tokens_after_padding) > YTREE_MAX_TOKENS
            or not per_req_q_ok
            or bool(getattr(input_batch, "has_structured_output_reqs", False))
            or (idx_np is not None and self.any_disallowed(idx_np))
            or not has_any_pending
            or all_prob_blocked
        ):
            self.step_state[:YTREE_MAX_REQS].zero_()
            if num_reqs > 0:
                self.clear_batch_trees(input_batch.idx_mapping, idx_np)
            return False

        _prepare_ytree_hy41_batch_kernel[(YTREE_MAX_REQS,)](
            self.step_state,
            input_batch.positions,
            input_batch.input_ids,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            prefill_len_gpu,
            self.req_disallow_tree,
            self.req_has_tree,
            self.req_split_depth,
            self.req_alt_token,
            self.req_insert_pos,
            self.next_primary,
            self.next_primary_row,
            self.next_alt,
            self.next_alt_row,
            self.prefix_lens,
            num_reqs,
            0,
            MAX_Q=YTREE_MAX_Q,
        )
        if idx_np is not None and self._pending_tree_slots:
            self._pending_tree_slots.difference_update(
                int(s) for s in idx_np if int(s) >= 0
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
        """16 B/row TP-local shard argmax greedy verification for BOTH C=1 Y-Tree
        steps and C=1..8 linear speculative decode steps (0 full-vocab AllGather!)."""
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
        is_ytree = bool(self.active_step and 1 <= num_reqs <= self.max_ytree_reqs)
        max_depth = self.num_draft_steps if is_ytree else self.max_verify_steps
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
        alt_branch_won = input_batch.cu_num_logits.new_zeros(
            (num_reqs,), dtype=torch.int32
        )

        _greedy_tp_local_verify_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            accepted_nodes,
            accepted_nodes.stride(0),
            alt_branch_won,
            gathered,
            gathered.stride(0),
            input_batch.input_ids,
            input_batch.positions,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            prefill_len_gpu,
            self.next_primary,
            self.next_primary_row,
            self.next_alt,
            self.next_alt_row,
            IS_YTREE=is_ytree,
            MAX_DEPTH=max_depth,
            PAIR_WIDTH=4,
            TP_SIZE=self.tp_size,
        )
        if is_ytree:
            self.pending_verdict = Hy41YTreeVerdict(
                accepted_nodes=accepted_nodes,
                alt_branch_won=alt_branch_won,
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
        """Pre-compile Triton kernels for TP-local stochastic verify at worker startup."""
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
        d_sp_ids = torch.full((self.max_num_reqs, 7, 8), -1, dtype=torch.int32, device=dev)
        d_sp_probs = torch.zeros((self.max_num_reqs, 7, 8), dtype=torch.float32, device=dev)
        d_sp_cprob = torch.zeros((self.max_num_reqs, 7), dtype=torch.float32, device=dev)
        d_sp_cid = torch.full((self.max_num_reqs, 7), -1, dtype=torch.int32, device=dev)
        out_cols = self.max_verify_steps + 1
        d_samp = torch.empty((1, out_cols), dtype=torch.int64, device=dev)
        d_nsamp = torch.empty((1,), dtype=torch.int32, device=dev)
        d_nodes = torch.empty((1, YTREE_MAX_Q), dtype=torch.int32, device=dev)
        d_alt = torch.zeros((1,), dtype=torch.int32, device=dev)
        blk_stride = self._local_stoch_bmax.stride(0)
        for is_yt, has_sp in ((False, False), (True, False), (False, True)):
            pw = 16 if has_sp else 8
            d_pack = self._local_stoch_pack_buf[:2, :pw]
            d_gpack = torch.zeros((2, pw * self.tp_size), dtype=torch.float32, device=dev)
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
                IS_YTREE=is_yt,
                HAS_SPARSE_TOP8=has_sp,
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
                d_pack,
                d_pack.stride(0),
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
                IS_YTREE=is_yt,
                HAS_SPARSE_TOP8=has_sp,
            )
            _stochastic_tp_local_verify_kernel[(1,)](
                d_samp,
                d_samp.stride(0),
                d_nsamp,
                d_nodes,
                d_nodes.stride(0),
                d_alt,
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
                self.next_primary,
                self.next_primary_row,
                self.next_alt,
                self.next_alt_row,
                d_sp_ids,
                d_sp_probs,
                d_sp_cprob,
                d_sp_cid,
                IS_YTREE=is_yt,
                MAX_DEPTH=self.num_draft_steps if is_yt else self.max_verify_steps,
                PACK_WIDTH=pw,
                TP_SIZE=self.tp_size,
                HAS_SPARSE_TOP8=has_sp,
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
        """32 B/row (one-hot) or 64 B/row (Sparse Top-8) TP-local sharded LSE +
        Murmur3 Gumbel-Max exact KL=0 T > 0 verification covering C=1 1-Split Y-Tree,
        C=1..8 Sparse Top-8 DFly probabilistic drafts, and CopyDrafter(31) steps."""
        from vllm.distributed import tensor_model_parallel_all_gather
        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
            get_active_sparse_prob_draft_state,
        )

        num_logits = int(local_logits.shape[0])
        num_reqs = int(input_batch.num_reqs)
        is_ytree = bool(self.active_step and 1 <= num_reqs <= self.max_ytree_reqs)
        spd = sparse_state if sparse_state is not None else get_active_sparse_prob_draft_state()
        has_sp = bool(spd is not None and getattr(spd, "enabled", False) and not is_ytree)
        pack_width = 16 if has_sp else 8
        sp_ids = spd.sparse_ids if has_sp else self.next_primary
        sp_probs = spd.sparse_probs if has_sp else self._local_stoch_bmax
        sp_cprob = spd.sparse_chosen_prob if has_sp else self._local_stoch_bmax
        sp_cid = spd.sparse_chosen_id if has_sp else self.next_primary

        self._ensure_local_stoch_scratch(num_logits)
        blk_stride = self._local_stoch_bmax.stride(0)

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
            sp_ids,
            sp_cprob,
            sp_cid,
            num_reqs,
            self.vocab_start,
            self.valid_vocab,
            VOCAB_BLOCK=1024,
            IS_YTREE=is_ytree,
            HAS_SPARSE_TOP8=has_sp,
        )

        pack = (
            self._local_stoch_pack_buf.view(-1)[: num_logits * pack_width].view(
                num_logits, pack_width
            )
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
            pack,
            pack.stride(0),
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
            sp_ids,
            sp_cprob,
            sp_cid,
            num_reqs,
            self.vocab_start,
            self.valid_vocab,
            self._num_shard_blks,
            PADDED_BLOCKS=self._padded_shard_blks,
            IS_YTREE=is_ytree,
            HAS_SPARSE_TOP8=has_sp,
        )

        gathered = (
            tensor_model_parallel_all_gather(pack, dim=-1)
            if self.tp_size > 1
            else pack
        )

        max_depth = self.num_draft_steps if is_ytree else self.max_verify_steps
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
        alt_branch_won = input_batch.cu_num_logits.new_zeros(
            (num_reqs,), dtype=torch.int32
        )

        _stochastic_tp_local_verify_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            accepted_nodes,
            accepted_nodes.stride(0),
            alt_branch_won,
            gathered,
            gathered.stride(0),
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
            sp_ids,
            sp_probs,
            sp_cprob,
            sp_cid,
            IS_YTREE=is_ytree,
            MAX_DEPTH=max_depth,
            PACK_WIDTH=pack_width,
            TP_SIZE=self.tp_size,
            HAS_SPARSE_TOP8=has_sp,
        )
        if is_ytree:
            self.pending_verdict = Hy41YTreeVerdict(
                accepted_nodes=accepted_nodes,
                alt_branch_won=alt_branch_won,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact KL=0 T > 0 stochastic verification over the 1-Split Y-Tree."""
        num_logits, vocab_size = processed_logits.shape
        num_reqs = int(input_batch.num_reqs)
        v_blk = 4096
        num_blocks = (vocab_size + v_blk - 1) // v_blk
        assert (
            1 <= num_reqs <= YTREE_MAX_REQS
            and num_logits <= YTREE_MAX_TOKENS
            and num_blocks <= 256
        )

        _ytree_stochastic_lse_block_kernel[(num_logits, num_blocks)](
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
        alt_branch_won = input_batch.cu_num_logits.new_zeros(
            (num_reqs,), dtype=torch.int32
        )

        _ytree_stochastic_walk_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            accepted_nodes,
            accepted_nodes.stride(0),
            alt_branch_won,
            self._stoch_term_row,
            self._stoch_mask0,
            self._stoch_mask1,
            processed_logits,
            processed_logits.stride(0),
            self._stoch_max,
            self._stoch_sum,
            self._stoch_arg,
            self._stoch_max.stride(0),
            self.next_primary,
            self.next_primary_row,
            self.next_alt,
            self.next_alt_row,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            seeds_gpu,
            temperature_gpu,
            self.prefix_lens,
            num_blocks,
            PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
            MAX_DEPTH=self.num_draft_steps,
            APPLY_TEMP=bool(apply_temperature),
        )
        _ytree_stochastic_gumbel_block_kernel[(num_blocks, num_reqs)](
            processed_logits,
            processed_logits.stride(0),
            self._stoch_term_row,
            self._stoch_mask0,
            self._stoch_mask1,
            input_batch.idx_mapping,
            seeds_gpu,
            temperature_gpu,
            self.prefix_lens,
            num_sampled,
            self._stoch_blk_max,
            self._stoch_blk_arg,
            self._stoch_blk_max.stride(0),
            vocab_size,
            VOCAB_BLOCK=v_blk,
            APPLY_TEMP=bool(apply_temperature),
        )
        _ytree_stochastic_gumbel_reduce_kernel[(num_reqs,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            self._stoch_blk_max,
            self._stoch_blk_arg,
            self._stoch_blk_max.stride(0),
            self._stoch_mask0,
            self._stoch_mask1,
            num_blocks,
            PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
        )
        self.pending_verdict = Hy41YTreeVerdict(
            accepted_nodes=accepted_nodes,
            alt_branch_won=alt_branch_won,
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
        if os.environ.get("SPARK_HY41_YTREE_DEBUG", "0") == "1" and self._debug_steps < 20:
            self._debug_steps += 1
            st_cpu = self.step_state[:num_yt_reqs].detach().cpu().tolist()
            won_cpu = verdict.alt_branch_won[:num_yt_reqs].detach().cpu().tolist()
            acc_cpu = verdict.accepted_nodes[:num_yt_reqs].detach().cpu().tolist()
            print(
                f"[YTREE_STEP #{self._debug_steps}] reqs={num_yt_reqs} st={st_cpu} won={won_cpu} "
                f"acc_nodes={acc_cpu} snaps={num_snaps}x{snap_width}",
                flush=True,
            )
        from vllm.v1.worker.gpu.spec_decode.utils import get_drafter_hidden_states

        spec_h = get_drafter_hidden_states(model, hidden_states)
        has_sep_spec_h = spec_h.data_ptr() != hidden_states.data_ptr()
        _compact_ytree_mla_kv_and_state_kernel[(total_progs, num_yt_reqs)](
            self.step_state,
            verdict.alt_branch_won,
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
