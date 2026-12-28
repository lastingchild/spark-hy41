# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""TP-local Sparse Top-K probabilistic drafting and exact 0-KLD sparse residual
rejection sampling for Hy4.1-flash DFly2.1 on NVIDIA DGX Spark (GB10, TP=2).

Mathematical invariant (Leviathan et al., 2023):
For any sparse normalized proposal distribution q_i supported on Top-K tokens
S_i = {v_0 .. v_{K-1}} (with sum_{k=0}^{K-1} q_i(v_k) = 1 and q_i(x not in S_i) = 0):
  1. Draft samples d_i ~ q_i identically on all TP ranks from the 128 B/req
     AllGathered Top-8 (logit, id) packet inside DFly's FULL CUDA Graph, feeding
     d_i into step i+1's LogitCorrection.
  2. Target verifies d_i with acceptance probability min(1, p_T(d_i) / q_i(d_i)).
  3. On rejection, the residual distribution r(x) proportional to max(p_T(x) - q_i(x), 0)
     leaves all V - K = 120,824 non-candidate target logits untouched (since q_i(x) = 0)
     and adjusts only the K = 8 candidate indices in registers via:
       tilde_L(v_k) = L(v_k) + log1p(-q_i(v_k) / p_T(v_k))  if p_T(v_k) > q_i(v_k)
                    = -inf                                   otherwise.
Because min(p_T(x), q_i(x)) + max(p_T(x) - q_i(x), 0) == p_T(x) holds identically
for all x in [0, V) and any draft temperature scale, target distribution KLD drift
is identically 0.000000 while raising high-entropy prose acceptance from
p_T(argmax q) to sum_{v in S_i} min(p_T(v), q_i(v)) = 1 - TVD(p_T, q_i).
"""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    gumbel_noised_argmax,
    spec_step_seed,
    tl_rand32,
)

SPARSE_TOPK: int = 8
MAX_DFLY_STEPS: int = 7


def spark_hy41_dfly_topk_prob() -> int:
    raw = os.environ.get("SPARK_HY41_DFLY_TOPK_PROB", "8").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 8
    return SPARSE_TOPK if val >= SPARSE_TOPK else 0


def spark_hy41_dfly_temp_scale() -> float:
    raw = os.environ.get("SPARK_HY41_DFLY_TEMP_SCALE", "0.75").strip()
    try:
        val = float(raw)
    except ValueError:
        val = 0.75
    return max(0.10, min(val, 2.0))


class HY41SparseProbDraftState:
    """Persistent CUDA-Graph-safe per-request-slot Top-8 proposal tables."""

    def __init__(
        self,
        max_num_reqs: int,
        num_steps: int,
        device: torch.device,
    ) -> None:
        self.max_num_reqs = int(max_num_reqs)
        self.num_steps = int(num_steps)
        self.device = device
        self.temp_scale: float = spark_hy41_dfly_temp_scale()
        self.enabled: bool = (
            spark_hy41_dfly_topk_prob() == SPARSE_TOPK
            and self.num_steps == MAX_DFLY_STEPS
        )
        self.sparse_ids = torch.full(
            (self.max_num_reqs, MAX_DFLY_STEPS, SPARSE_TOPK),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.sparse_probs = torch.zeros(
            (self.max_num_reqs, MAX_DFLY_STEPS, SPARSE_TOPK),
            dtype=torch.float32,
            device=device,
        )
        # > 0.0 when slot (req_state_idx, step) holds a live stochastic Top-8 proposal;
        # 0.0 when greedy (T=0) or overridden by deterministic CopyDrafter(31).
        self.sparse_chosen_prob = torch.zeros(
            (self.max_num_reqs, MAX_DFLY_STEPS),
            dtype=torch.float32,
            device=device,
        )
        self.sparse_chosen_id = torch.full(
            (self.max_num_reqs, MAX_DFLY_STEPS),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._pending_clears: list[int] = []

    def add_request(self, req_idx: int) -> None:
        if 0 <= int(req_idx) < self.max_num_reqs:
            self._pending_clears.append(int(req_idx))

    def apply_staged_writes(self) -> None:
        if not self._pending_clears:
            return
        uniq = list(dict.fromkeys(self._pending_clears))
        self._pending_clears.clear()
        idx = torch.tensor(uniq, dtype=torch.int64, device=self.device)
        self.sparse_chosen_prob.index_fill_(0, idx, 0.0)
        self.sparse_chosen_id.index_fill_(0, idx, -1)

    def clear_all(self) -> None:
        self.sparse_chosen_prob.zero_()
        self.sparse_chosen_id.fill_(-1)
        self._pending_clears.clear()

    def clear_batch_slots(
        self,
        idx_mapping: torch.Tensor,
        idx_mapping_np: Any = None,
    ) -> None:
        if not self.enabled:
            return
        if idx_mapping_np is not None:
            valid = [int(s) for s in idx_mapping_np if 0 <= int(s) < self.max_num_reqs]
            if not valid:
                return
            rows = torch.tensor(valid, dtype=torch.int64, device=self.device)
            self.sparse_chosen_prob.index_fill_(0, rows, 0.0)
        elif idx_mapping.numel() > 0:
            valid_mask = idx_mapping >= 0
            safe_idx = torch.clamp(idx_mapping.long(), 0, self.max_num_reqs - 1)
            cur = self.sparse_chosen_prob.index_select(0, safe_idx)
            cleared = torch.where(
                valid_mask.unsqueeze(1), torch.zeros_like(cur), cur
            )
            self.sparse_chosen_prob.index_copy_(0, safe_idx, cleared)

    def mask_copy_overrides(
        self,
        idx_mapping: torch.Tensor,
        copy_int_state: torch.Tensor,
    ) -> None:
        """Zero sparse proposal probabilities on any request slot overridden by
        CopyDrafter(31) (`copy_int_state[slot, 1] > 0`) with 0 CPU syncs."""
        if not self.enabled or idx_mapping.numel() <= 0:
            return
        safe_idx = torch.clamp(idx_mapping.long(), 0, self.max_num_reqs - 1)
        is_copy = (idx_mapping >= 0) & (copy_int_state.index_select(0, safe_idx)[:, 1] > 0)
        cur = self.sparse_chosen_prob.index_select(0, safe_idx)
        updated = torch.where(is_copy.unsqueeze(1), torch.zeros_like(cur), cur)
        self.sparse_chosen_prob.index_copy_(0, safe_idx, updated)


_ACTIVE_SPARSE_DRAFT_STATE: HY41SparseProbDraftState | None = None


def set_active_sparse_prob_draft_state(
    state: HY41SparseProbDraftState | None,
) -> None:
    global _ACTIVE_SPARSE_DRAFT_STATE
    _ACTIVE_SPARSE_DRAFT_STATE = state


def get_active_sparse_prob_draft_state() -> HY41SparseProbDraftState | None:
    return _ACTIVE_SPARSE_DRAFT_STATE


@triton.jit
def _is_bonus_logit_hy41(expanded_local_pos_ptr, logit_idx, num_logits):
    next_local_pos = tl.load(
        expanded_local_pos_ptr + logit_idx + 1,
        mask=logit_idx + 1 < num_logits,
        other=0,
    )
    return next_local_pos == 0


@triton.jit
def _global_lse_hy41(
    local_max_ptr,
    local_max_stride,
    local_sumexp_ptr,
    local_sumexp_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    bmask = blocks < vocab_num_blocks
    maxes = tl.load(
        local_max_ptr + logit_idx * local_max_stride + blocks,
        mask=bmask,
        other=float("-inf"),
    )
    sums = tl.load(
        local_sumexp_ptr + logit_idx * local_sumexp_stride + blocks,
        mask=bmask,
        other=0.0,
    )
    gmax = tl.max(maxes, axis=0)
    return tl.where(
        gmax > float("-inf"),
        gmax + tl.log(tl.sum(sums * tl.exp(maxes - gmax), axis=0)),
        0.0,
    )


@triton.jit
def _global_argmax_hy41(
    local_max_ptr,
    local_max_stride,
    local_argmax_ptr,
    local_argmax_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    bmask = blocks < vocab_num_blocks
    lmax = tl.load(
        local_max_ptr + logit_idx * local_max_stride + blocks,
        mask=bmask,
        other=float("-inf"),
    )
    lmax = tl.where(lmax != lmax, float("-inf"), lmax)
    best_blk = tl.argmax(lmax, axis=0)
    return tl.load(
        local_argmax_ptr + logit_idx * local_argmax_stride + best_blk
    ).to(tl.int64)


@triton.jit(do_not_specialize=["num_logits"])
def _sparse_local_logits_stats_kernel(
    target_local_argmax_ptr,
    target_local_argmax_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    target_logits_ptr,
    target_logits_stride,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    vocab_size,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
    APPLY_TEMP: tl.constexpr,
):
    logit_idx = tl.program_id(0).to(tl.int64)
    if _is_bonus_logit_hy41(expanded_local_pos_ptr, logit_idx, num_logits):
        return

    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)

    block_idx = tl.program_id(1)
    offs = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tmask = offs < vocab_size
    vals = tl.load(
        target_logits_ptr + logit_idx * target_logits_stride + offs,
        mask=tmask,
        other=float("-inf"),
    ).to(tl.float32)

    if temp == 0.0:
        vmax, idx = tl.max(vals, axis=0, return_indices=True)
        tl.store(
            target_local_argmax_ptr
            + logit_idx * target_local_argmax_stride
            + block_idx,
            block_idx * BLOCK_SIZE + idx,
        )
        tl.store(
            target_local_max_ptr + logit_idx * target_local_max_stride + block_idx,
            vmax,
        )
    else:
        if APPLY_TEMP and temp != 1.0:
            vals = vals / temp
        vmax = tl.max(vals, axis=0)
        vsum = tl.where(
            vmax > float("-inf"),
            tl.sum(tl.exp(vals - vmax), axis=0),
            0.0,
        )
        tl.store(
            target_local_max_ptr + logit_idx * target_local_max_stride + block_idx,
            vmax,
        )
        tl.store(
            target_local_sumexp_ptr
            + logit_idx * target_local_sumexp_stride
            + block_idx,
            vsum,
        )


@triton.jit
def _sparse_rejection_kernel(
    sampled_ptr,
    sampled_stride,
    rejected_steps_ptr,
    target_rejected_lse_ptr,
    target_logits_ptr,
    target_logits_stride,
    target_local_argmax_ptr,
    target_local_argmax_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_sampled_ptr,
    sparse_chosen_prob_ptr,
    sparse_chosen_id_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    APPLY_TEMP: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0

    accepted_length = tl.zeros((), tl.int64)
    target_lse = 0.0
    verifying = True

    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid_draft = draft_tok >= 0
        safe_draft_tok = tl.maximum(0, draft_tok)
        if not is_greedy:
            verifying &= is_valid_draft
        if verifying:
            target_argmax = tl.full((), 0, tl.int64)
            accepted = False
            pos = tl.load(pos_ptr + logit_idx)
            u = tl_rand32(spec_step_seed(seed, 0), pos, includes_zero=False)
            if is_greedy:
                target_argmax = _global_argmax_hy41(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_argmax_ptr,
                    target_local_argmax_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                accepted = (target_argmax == safe_draft_tok) & is_valid_draft
            else:
                t_logit = tl.load(
                    target_logits_ptr
                    + logit_idx * target_logits_stride
                    + safe_draft_tok,
                    mask=is_valid_draft,
                    other=float("-inf"),
                ).to(tl.float32)
                if APPLY_TEMP and temp != 1.0:
                    t_logit = t_logit / temp
                step_lse = _global_lse_hy41(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_sumexp_ptr,
                    target_local_sumexp_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                target_lse = step_lse
                target_logprob = t_logit - step_lse

                in_dfly_range = (req_state_idx >= 0) & (i < 7)
                q_off = tl.maximum(req_state_idx, 0) * 7 + tl.minimum(i, 6)
                q_prob = tl.load(
                    sparse_chosen_prob_ptr + q_off, mask=in_dfly_range, other=0.0
                )
                q_cid = tl.load(
                    sparse_chosen_id_ptr + q_off, mask=in_dfly_range, other=-1
                ).to(tl.int64)
                use_sparse = in_dfly_range & (q_prob > 0.0) & (safe_draft_tok == q_cid)
                draft_logprob = tl.where(
                    use_sparse, tl.log(tl.maximum(q_prob, 1e-38)), 0.0
                )
                accepted = target_logprob > (tl.log(u) + draft_logprob)

            verifying = accepted
            accepted_length += accepted
            tl.store(
                sampled_ptr + req_idx * sampled_stride + i,
                target_argmax if (is_greedy and not accepted) else safe_draft_tok,
            )

    tl.store(rejected_steps_ptr + req_idx, accepted_length)
    tl.store(target_rejected_lse_ptr + req_idx, target_lse)


@triton.jit
def _sparse_resample_kernel(
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    resampled_local_max_ptr,
    resampled_local_max_stride,
    target_logits_ptr,
    target_logits_stride,
    target_rejected_lse_ptr,
    sparse_ids_ptr,
    sparse_probs_ptr,
    sparse_chosen_prob_ptr,
    sparse_chosen_id_ptr,
    rejected_step_ptr,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    USE_FP64: tl.constexpr,
    SKIP_MASKED_BLOCKS: tl.constexpr,
    APPLY_TEMP: tl.constexpr,
):
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    resample_token_idx = start_idx + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    if temp == 0.0 and not is_bonus:
        return

    rejected_draft_token = tl.load(
        draft_sampled_ptr + resample_token_idx + 1,
        mask=not is_bonus,
        other=-1,
    ).to(tl.int64)
    is_valid_rejected_draft = rejected_draft_token >= 0

    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tmask = block < vocab_size
    target_logits = tl.load(
        target_logits_ptr + resample_token_idx * target_logits_stride + block,
        mask=tmask,
        other=float("-inf"),
    ).to(tl.float32)

    if SKIP_MASKED_BLOCKS and tl.max(target_logits, axis=0) == float("-inf"):
        tl.store(
            resampled_local_argmax_ptr
            + req_idx * resampled_local_argmax_stride
            + block_idx,
            block_idx * BLOCK_SIZE,
        )
        tl.store(
            resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
            float("-inf"),
        )
        return

    if APPLY_TEMP and temp != 0.0 and temp != 1.0:
        target_logits = target_logits / temp

    if is_bonus or not is_valid_rejected_draft:
        residual_logits = target_logits
    else:
        in_dfly = (req_state_idx >= 0) & (resample_idx < 7)
        q_off = tl.maximum(req_state_idx, 0) * 7 + tl.minimum(resample_idx, 6)
        q_chosen = tl.load(sparse_chosen_prob_ptr + q_off, mask=in_dfly, other=0.0)
        q_cid = tl.load(sparse_chosen_id_ptr + q_off, mask=in_dfly, other=-1).to(
            tl.int64
        )
        use_sparse = in_dfly & (q_chosen > 0.0) & (rejected_draft_token == q_cid)
        if use_sparse:
            target_lse = tl.load(target_rejected_lse_ptr + req_idx)
            residual_logits = target_logits
            base8 = q_off * 8
            for k in tl.static_range(0, 8):
                cid = tl.load(sparse_ids_ptr + base8 + k).to(tl.int64)
                cq = tl.load(sparse_probs_ptr + base8 + k)
                is_cand = (cid >= 0) & (cq > 0.0) & (block == cid)
                log_p = target_logits - target_lse
                log_q = tl.log(tl.maximum(cq, 1e-38))
                ratio = tl.exp(log_q - log_p)
                cand_res = tl.where(
                    ratio < 1.0,
                    target_logits + tldevice.log1p(-ratio),
                    float("-inf"),
                ).to(tl.float32)
                residual_logits = tl.where(is_cand, cand_res, residual_logits)
        else:
            residual_logits = tl.where(
                block != rejected_draft_token,
                target_logits,
                float("-inf"),
            )

    seed = tl.load(seed_ptr + req_state_idx)
    g_seed = spec_step_seed(seed, 1)
    pos = tl.load(pos_ptr + resample_token_idx)
    val, idx = gumbel_noised_argmax(
        residual_logits,
        block,
        tmask,
        g_seed,
        pos,
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    tl.store(
        resampled_local_argmax_ptr
        + req_idx * resampled_local_argmax_stride
        + block_idx,
        block_idx * BLOCK_SIZE + idx,
    )
    tl.store(
        resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
        val,
    )


@triton.jit
def _sparse_insert_resampled_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    resampled_local_max_ptr,
    resampled_local_max_stride,
    resample_num_blocks,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    PADDED_RESAMPLE_NUM_BLOCKS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_sampled = tl.load(num_sampled_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + num_sampled
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx)

    tl.store(num_sampled_ptr + req_idx, num_sampled + 1)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    if temp == 0.0 and not is_bonus:
        return

    block = tl.arange(0, PADDED_RESAMPLE_NUM_BLOCKS)
    mask = block < resample_num_blocks
    rmax = tl.load(
        resampled_local_max_ptr + req_idx * resampled_local_max_stride + block,
        mask=mask,
        other=float("-inf"),
    )
    rmax = tl.where(rmax != rmax, float("-inf"), rmax)
    best_val = tl.max(rmax, axis=0)
    best_blk = tl.argmax(rmax, axis=0)
    resampled = tl.load(
        resampled_local_argmax_ptr
        + req_idx * resampled_local_argmax_stride
        + best_blk,
    ).to(tl.int64)
    if not is_bonus and best_val == float("-inf"):
        fb = tl.load(draft_sampled_ptr + resample_token_idx + 1).to(tl.int64)
        resampled = tl.where(fb >= 0, fb, resampled)
    tl.store(
        sampled_ptr + req_idx * sampled_stride + num_sampled,
        resampled,
    )


def rejection_sample_sparse_hy41(
    target_logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    sparse_state: HY41SparseProbDraftState,
    *,
    use_fp64: bool = False,
    skip_masked_vocab_blocks: bool = False,
    apply_temperature: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 0-KLD verification for Sparse Top-8 DFly proposals + one-hot CopyDrafter."""
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1
    num_reqs = int(cu_num_logits.shape[0]) - 1
    num_logits, vocab_size = target_logits.shape

    VOCAB_BLOCK_SIZE = 8192
    vocab_num_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
    padded_vocab_num_blocks = triton.next_power_of_2(vocab_num_blocks)

    target_local_argmax = target_logits.new_empty(
        (num_logits, vocab_num_blocks), dtype=torch.int64
    )
    target_local_max = target_logits.new_empty(
        (num_logits, vocab_num_blocks), dtype=torch.float32
    )
    target_local_sumexp = target_logits.new_empty(
        (num_logits, vocab_num_blocks), dtype=torch.float32
    )

    _sparse_local_logits_stats_kernel[(num_logits, vocab_num_blocks)](
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        target_logits,
        target_logits.stride(0),
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        vocab_size,
        num_logits,
        BLOCK_SIZE=VOCAB_BLOCK_SIZE,
        APPLY_TEMP=apply_temperature,
    )

    sampled = draft_sampled.new_full(
        (num_reqs, num_speculative_steps + 1), -1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty((num_reqs,), dtype=torch.int32)
    target_rejected_lse = target_logits.new_empty((num_reqs,), dtype=torch.float32)

    _sparse_rejection_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_rejected_lse,
        target_logits,
        target_logits.stride(0),
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        draft_sampled,
        sparse_state.sparse_chosen_prob,
        sparse_state.sparse_chosen_id,
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
        APPLY_TEMP=apply_temperature,
        num_warps=1,
    )

    RESAMPLE_BLOCK_SIZE = 1024
    resample_num_blocks = triton.cdiv(vocab_size, RESAMPLE_BLOCK_SIZE)
    padded_resample_num_blocks = triton.next_power_of_2(resample_num_blocks)
    resampled_local_argmax = sampled.new_empty(
        (num_reqs, resample_num_blocks), dtype=torch.int64
    )
    resampled_local_max = target_logits.new_empty(
        (num_reqs, resample_num_blocks), dtype=torch.float32
    )

    _sparse_resample_kernel[(num_reqs, resample_num_blocks)](
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        target_logits,
        target_logits.stride(0),
        target_rejected_lse,
        sparse_state.sparse_ids,
        sparse_state.sparse_probs,
        sparse_state.sparse_chosen_prob,
        sparse_state.sparse_chosen_id,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        seed,
        pos,
        vocab_size,
        BLOCK_SIZE=RESAMPLE_BLOCK_SIZE,
        USE_FP64=use_fp64,
        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,
        APPLY_TEMP=apply_temperature,
    )

    _sparse_insert_resampled_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        resampled_local_argmax,
        resampled_local_argmax.stride(0),
        resampled_local_max,
        resampled_local_max.stride(0),
        resample_num_blocks,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        PADDED_RESAMPLE_NUM_BLOCKS=padded_resample_num_blocks,
        num_warps=1,
    )
    return sampled, num_sampled
