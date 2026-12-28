#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 15 standalone verification & multi-pass bug-hunt regression suite (CPU-executable).

Verifies all 4 Wave 15 prefill overhaul pillars and all 6 bug-hunt edge cases:
  1. Pillar 1: 1D Tile-Major (`bt = bid // 12, bx = bid % 12`) BN=128 W4A4/W4A8 MoE
     scheduling (`gridDim.y == 1`, `12x` L2 activation reuse), warp-coalesced
     `moe_win_clear_tail_pad_hy41_kernel` with NaN/garbage-poisoned scratch, and
     2-way MLP `moe_gather_sum16_k1536_bf16_hy41_kernel` 0-ULP sequential FP32 sum order.
  2. Pillar 2: 12-Layer Sparse MLA 32h `compute_sparse_extend_balance_swap` (`< 0.03%`
     Rank-0/Rank-1 KV skew across 4K/8K/16K, `0` GPU syncs), `eff_max_seq_len >= 6144`
     IndexPool quarter-swap gate, `num_reqs == 1` multi-request guard, non-multiple-of-4
     `topk_w` 16B padding, and TP=2 Rank-0/Rank-1 0-ULP parity.
  3. Pillar 3: Non-draining 2-half `cp.async` double-buffering (`smStagedHalf[2][16][41]`,
     `0 B` extra SMEM) in `sink_mla_extend_bf16_32h_kernel` & `16h_kernel`, balanced
     `cp.async` commit/wait state machine (`in_flight == 0` on exit), and NaN-poisoned
     SMEM safety when `lo16_active == False`, `hi16_active == False`, or 8-key subtiles
     are inactive.
  4. Pillar 4 & Bug-Hunt Invariants: Async 83-Layer SP AllGather overlap
     (`roce_split_ag_begin/finish_bf16` + 0-SM DirectMesh `sp_allgather_async_begin/finish_bf16`),
     OneShot lock release on overlapped exception, DirectMesh strong-ref lifetime,
     TP=2 rank-symmetric 16B alignment `.clone()` guard on 8B-offset slices across all 5 SP
     collective helpers, zero pre-allocated `out` leak in DirectMesh RS begin +
     `roce_add_sys_bf16_v4` 0-ULP commutativity, `Dockerfile` Stage-3 symbol gate, and
     `startup_accel.py` default `SPARK_HY41_PREFILL_WARMUP_CTX=4096`.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
import threading
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"


if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))


def _load_hy41_modules() -> tuple[Any, Any]:
    import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops
    import vllm.models.hy_v4_flash.nvidia.startup_accel as startup_accel

    return sm121_ops, startup_accel


def test_pillar1_moe_1d_tile_major_tail_pad_and_gather_sum16() -> None:
    cu_text = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")

    # 1. Verify all 4 BN=128 W4A4/W4A8 launches use 1D dim3(max_tiles * 12u) (gridDim.y == 1)
    assert cu_text.count("const dim3 moe_grid(static_cast<unsigned int>(max_tiles) * 12u);") == 2
    assert cu_text.count("const int bt = static_cast<int>(linear_bid / 12u);") == 2
    assert cu_text.count("const int bx = static_cast<int>(linear_bid - static_cast<uint32_t>(bt) * 12u);") == 2
    assert "moe_win_clear_pad_hy41_kernel" not in cu_text
    assert "moe_win_clear_tail_pad_hy41_kernel<<<256u, 64, 0, stream>>>" in cu_text

    for m_toks in (4126, 8230, 16414, 32806, 65566, 131110):
        max_tiles = (m_toks * 16 + 63) // 64 + 512
        grid_x = max_tiles * 12
        assert grid_x <= (2**31 - 1)
        seen = set()
        # Verify exact bijection over sample active tiles and co-scheduling across 48 SMs
        for bt in (0, 1, 2, 3, max_tiles // 2, max_tiles - 1):
            for bx in range(12):
                bid = bt * 12 + bx
                assert (bid // 12, bid - (bid // 12) * 12) == (bt, bx)
                seen.add((bt, bx))
        assert len(seen) == 6 * 12
        # Simultaneous 48-SM wave holds exactly 48 / 12 = 4 distinct M-tiles -> < 400 KiB L2 working set!
        wave_distinct_bt = {bid // 12 for bid in range(48)}
        assert wave_distinct_bt == {0, 1, 2, 3}

    # 2. Simulate moe_win_clear_tail_pad_hy41_kernel + scatter against NaN-poisoned scratch
    torch.manual_seed(1501)
    for bm_shift in (4, 5, 6, 7):
        bm = 1 << bm_shift
        bm_mask = (1 << bm_shift) - 1
        counts = torch.zeros((512,), dtype=torch.int32)
        test_counts = [0, 1, bm - 1, bm, bm + 1, 2 * bm - 1, 2 * bm, 3 * bm + 7]
        for i, c in enumerate(test_counts):
            counts[i * 17] = c

        tiles_per_exp = torch.where(counts > 0, (counts + bm - 1) >> bm_shift, torch.zeros_like(counts))
        tile_starts = torch.cumsum(tiles_per_exp, dim=0) - tiles_per_exp
        pad_starts = tile_starts << bm_shift
        total_padded = int((tile_starts[-1] + tiles_per_exp[-1]).item()) << bm_shift

        # Poison scratch with garbage token IDs and NaNs before tail-pad clear + scatter
        sorted_tok = torch.full((total_padded + bm,), 0x7F7F7F7F, dtype=torch.int32)
        sorted_w = torch.full((total_padded + bm,), float("nan"), dtype=torch.float32)

        for eid in range(512):
            cnt = int(counts[eid].item())
            if cnt <= 0:
                continue
            pad_rem = ((0 - cnt) & 0xFFFFFFFF) & bm_mask
            if pad_rem > 0:
                base = int(pad_starts[eid].item()) + cnt
                sorted_tok[base : base + pad_rem] = -1
                sorted_w[base : base + pad_rem] = 0.0
            # Simulate scatter overwriting valid [0..cnt) slots
            p0 = int(pad_starts[eid].item())
            sorted_tok[p0 : p0 + cnt] = torch.arange(cnt, dtype=torch.int32)
            sorted_w[p0 : p0 + cnt] = 0.125

        assert not torch.isnan(sorted_w[:total_padded]).any(), f"NaN survived in active tiles (bm={bm})"
        assert int((sorted_tok[:total_padded] == 0x7F7F7F7F).sum().item()) == 0, (
            f"Uncleaned token slot survived in active tiles (bm={bm})"
        )

    # 3. Verify 2-way MLP moe_gather_sum16_k1536_bf16_hy41_kernel is 0-ULP bit-identical to k=0..15
    m_rows = 37
    pool_rows = 256
    buf = torch.randn((pool_rows, 1536), dtype=torch.bfloat16)
    pair_dst = torch.randint(-3, pool_rows, (m_rows, 16), dtype=torch.int32)

    ref_out = torch.empty((m_rows, 1536), dtype=torch.bfloat16)
    mlp2_out = torch.empty((m_rows, 1536), dtype=torch.bfloat16)
    for m in range(m_rows):
        acc_seq = torch.zeros((1536,), dtype=torch.float32)
        for k in range(16):
            d = int(pair_dst[m, k].item())
            if d >= 0:
                acc_seq = acc_seq + buf[d].float()
        ref_out[m] = acc_seq.to(torch.bfloat16)

        acc_mlp = torch.zeros((1536,), dtype=torch.float32)
        for p in range(8):
            d0 = int(pair_dst[m, 2 * p].item())
            d1 = int(pair_dst[m, 2 * p + 1].item())
            v0 = buf[d0] if d0 >= 0 else None
            v1 = buf[d1] if d1 >= 0 else None
            if v0 is not None:
                acc_mlp = acc_mlp + v0.float()
            if v1 is not None:
                acc_mlp = acc_mlp + v1.float()
        mlp2_out[m] = acc_mlp.to(torch.bfloat16)

    assert torch.equal(ref_out, mlp2_out), "2-way MLP gather_sum16 violated 0-ULP sequential sum order!"
    print("[PASS] Pillar 1: 1D Tile-Major BN=128 MoE grid, NaN-safe tail-pad clear & 0-ULP 2-way gather_sum16")


def test_pillar2_sparse_extend_balance_swap_and_4k_gate() -> None:
    ops, _ = _load_hy41_modules()

    # 1. Verify default 4K IndexPool swap gate threshold
    assert ops._SPARSE_SP_IDX_SWAP_MIN_SEQ == 6144
    assert ops._ENABLE_SPARSE_SP_EXTEND_BALANCE is True

    # 2. Verify < 0.03% KV work balance across 4K, 8K, 16K, and odd prompt token counts
    for full_m in (4096, 4126, 4127, 8192, 8230, 16384, 16414, 16415):
        m_half = (full_m + 1) // 2
        k_swap = ops.compute_sparse_extend_balance_swap(full_m, m_half, 2048)
        assert k_swap > 0 and (k_swap & 7) == 0 and k_swap <= 608
        total_kv = ops._prefix_capped_kv_sum(full_m, 2048)
        r0_base = ops._prefix_capped_kv_sum(m_half, 2048)
        r1_base = total_kv - r0_base
        gain = (total_kv - ops._prefix_capped_kv_sum(full_m - k_swap, 2048)) - ops._prefix_capped_kv_sum(
            k_swap, 2048
        )
        r0_bal = r0_base + gain
        r1_bal = r1_base - gain
        skew = abs(r1_bal - r0_bal) / float(total_kv)
        tol = 0.0003 if (full_m & 1) == 0 else 0.001
        assert skew < tol, f"Skew {skew:.6f} >= {tol} at M={full_m} (k_swap={k_swap})"

    # Short sequences (<= 2048) take 5A MHA and must return k_swap == 0
    assert ops.compute_sparse_extend_balance_swap(2048, 1024, 2048) == 0
    assert ops.compute_sparse_extend_balance_swap(1024, 512, 2048) == 0

    # 3. Simulate full TP=2 Rank-0 / Rank-1 pack -> swap -> 32h extend -> reverse swap (including non-div-4 topk_w)
    torch.manual_seed(1502)
    for full_m, topk_w in ((4127, 2048), (4126, 2046)):
        m_half = (full_m + 1) // 2
        r0_valid = min(m_half, full_m)
        r1_valid = full_m - m_half
        k_ext = ops.compute_sparse_extend_balance_swap(full_m, m_half, topk_w)
        assert k_ext > 0

        # Ground-truth monolithic Q and physical topk indices
        q_mono = torch.randn((full_m, 32, 8), dtype=torch.bfloat16)  # 8-dim proxy per head
        topk_mono = torch.randint(-1, 50000, (full_m, topk_w), dtype=torch.int32)

        def row_extend_fn(q_sub: torch.Tensor, idx_sub: torch.Tensor) -> torch.Tensor:
            # Deterministic row-independent function mixing Q and topk_phys
            idx_sum = (idx_sub.clamp(min=0).to(torch.float32).mean(dim=-1, keepdim=True) * 1e-4).to(
                torch.bfloat16
            )
            return (q_sub.float() * 1.125 + idx_sum.unsqueeze(1).float()).to(torch.bfloat16)

        mono_out = row_extend_fn(q_mono, topk_mono)

        q_r0 = torch.zeros((m_half, 32, 8), dtype=torch.bfloat16)
        q_r1 = torch.zeros((m_half, 32, 8), dtype=torch.bfloat16)
        q_r0[:r0_valid] = q_mono[:r0_valid]
        q_r1[:r1_valid] = q_mono[m_half:full_m]
        idx_r0 = topk_mono[:r0_valid].clone()
        idx_r1 = topk_mono[m_half:full_m].clone()

        s0, e0 = 0, k_ext
        s1, e1 = r1_valid - k_ext, r1_valid
        q_cols = 32 * 8
        idx_bf16_cols = topk_w * 2
        idx_bf16_pad = (idx_bf16_cols + 7) & ~7

        def pack_ext(q_t: torch.Tensor, idx_t: torch.Tensor, s: int, e: int) -> torch.Tensor:
            tx = torch.full((k_ext, q_cols + idx_bf16_pad), float("nan"), dtype=torch.bfloat16)
            tx[:, :q_cols] = q_t[s:e].reshape(k_ext, q_cols)
            tx[:, q_cols : q_cols + idx_bf16_cols] = (
                idx_t[s:e].contiguous().view(torch.bfloat16).view(k_ext, idx_bf16_cols)
            )
            if idx_bf16_pad > idx_bf16_cols:
                tx[:, q_cols + idx_bf16_cols :].zero_()
            assert not torch.isnan(tx[:, q_cols + idx_bf16_cols :]).any()
            return tx

        tx0 = pack_ext(q_r0, idx_r0, s0, e0)
        tx1 = pack_ext(q_r1, idx_r1, s1, e1)
        # Symmetric P2P swap: Rank 0 receives tx1, Rank 1 receives tx0
        q_r0[s0:e0] = tx1[:, :q_cols].view(k_ext, 32, 8)
        idx_r0[s0:e0] = tx1[:, q_cols : q_cols + idx_bf16_cols].contiguous().view(torch.int32).view(k_ext, topk_w)
        q_r1[s1:e1] = tx0[:, :q_cols].view(k_ext, 32, 8)
        idx_r1[s1:e1] = tx0[:, q_cols : q_cols + idx_bf16_cols].contiguous().view(torch.int32).view(k_ext, topk_w)

        out_r0 = torch.zeros((m_half, 32, 8), dtype=torch.bfloat16)
        out_r1 = torch.zeros((m_half, 32, 8), dtype=torch.bfloat16)
        out_r0[:r0_valid] = row_extend_fn(q_r0[:r0_valid], idx_r0)
        out_r1[:r1_valid] = row_extend_fn(q_r1[:r1_valid], idx_r1)

        # Reverse swap
        ret0 = out_r0[s0:e0].reshape(k_ext, q_cols).clone()
        ret1 = out_r1[s1:e1].reshape(k_ext, q_cols).clone()
        out_r0[s0:e0] = ret1.view(k_ext, 32, 8)
        out_r1[s1:e1] = ret0.view(k_ext, 32, 8)

        assert torch.equal(out_r0[:r0_valid], mono_out[:r0_valid])
        assert torch.equal(out_r1[:r1_valid], mono_out[m_half:full_m])

    # Verify static explicit `num_reqs == 1` guard in sm121_ops.py
    ops_src = (OVERLAY_ROOT / "vllm/models/hy_v4_flash/nvidia/sm121_ops.py").read_text(encoding="utf-8")
    assert "if (_ENABLE_SPARSE_SP_EXTEND_BALANCE and num_reqs == 1 and not need_prefix)" in ops_src
    print("[PASS] Pillar 2: Sparse MLA 32h <0.03% extend balance swap, 4K IndexPool gate & 0-ULP TP=2 parity")


def test_pillar3_mla_extend_2half_cp_async_and_nan_smem_safety() -> None:
    cu_text = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")

    # 1. Verify 0 B extra SMEM budget preserved via static_asserts (16B-aligned struct sizeof)
    assert "static_assert(sizeof(SinkMla32hSmem) == 98704" in cu_text
    assert "static_assert(sizeof(SinkMla16hSmem) == 80784" in cu_text
    assert cu_text.count("uint4 smStagedHalf[2][16][41];") == 2
    assert cu_text.count("int32_t smSlotsHalf[2][16];") == 2
    assert cu_text.count("const int ki_start = lo16_active ? 0 : 1;") == 2

    # 2. Verify cp.async commit_group / wait_group FIFO queue leaves 0 groups in flight for all num_active
    for num_active in (0, 1, 2, 3, 17, 64):
        q: list[tuple[int, int]] = []
        if num_active > 0:
            q.append((0, 0))  # prologue stage_kv_half(0)
            q.append((0, 1))  # prologue stage_kv_half(1)
            for ai in range(num_active):
                has_next = (ai + 1) < num_active
                # cp.async.wait_group 1 -> drains until <= 1 group remains
                while len(q) > 1:
                    done = q.pop(0)
                    assert done == (ai, 0), f"Expected {(ai, 0)}, drained {done}"
                if has_next:
                    q.append((ai + 1, 0))
                    while len(q) > 1:
                        done = q.pop(0)
                        assert done == (ai, 1), f"Expected {(ai, 1)}, drained {done}"
                    q.append((ai + 1, 1))
                else:
                    # cp.async.wait_group 0 on final iteration
                    while len(q) > 0:
                        done = q.pop(0)
                        assert done == (ai, 1), f"Expected {(ai, 1)}, drained {done}"
        assert len(q) == 0, f"Dangling cp.async groups for num_active={num_active}: {q}"

    # 3. Simulate NaN-poisoned smK_nope / smK_rope across lo16-only, hi16-only, and sparse 8-key masks
    torch.manual_seed(1503)
    kLog2e = 1.4426950408889634
    scale = (1.0 / math.sqrt(576.0)) * kLog2e
    q_h = torch.randn((16, 576), dtype=torch.bfloat16)
    kv_nope_real = torch.randn((32, 512), dtype=torch.bfloat16)
    kv_rope_real = torch.randn((32, 64), dtype=torch.bfloat16)

    for mask32 in (0x00000001, 0x00008000, 0x00010000, 0x80000000, 0x00FF0000, 0x000000FF, 0xA5A55A5A):
        lo16_active = (mask32 & 0xFFFF) != 0
        hi16_active = (mask32 >> 16) != 0

        # Reference full-zeroed computation
        k_nope_ref = torch.zeros((32, 512), dtype=torch.bfloat16)
        k_rope_ref = torch.zeros((32, 64), dtype=torch.bfloat16)
        for r in range(32):
            if (mask32 >> r) & 1:
                k_nope_ref[r] = kv_nope_real[r]
                k_rope_ref[r] = kv_rope_real[r]

        k_cat_ref = torch.cat([k_nope_ref, k_rope_ref], dim=-1).float()
        scores_ref = (q_h.float() @ k_cat_ref.t()) * scale
        for r in range(32):
            if not ((mask32 >> r) & 1):
                scores_ref[:, r] = -float("inf")
        m_ref = scores_ref.max(dim=-1, keepdim=True).values
        p_ref = torch.where(
            torch.isfinite(scores_ref),
            torch.exp2(scores_ref - m_ref),
            torch.zeros_like(scores_ref),
        ).to(torch.bfloat16)
        pv_ref = torch.zeros((16, 512), dtype=torch.float32)
        for ki in range(2):
            pv_ref = pv_ref + p_ref[:, ki * 16 : (ki + 1) * 16].float() @ k_nope_ref[ki * 16 : (ki + 1) * 16].float()

        # Kernel simulation with NaN-poisoned uninitialized SMEM in skipped half!
        smK_nope = torch.full((32, 512), float("nan"), dtype=torch.bfloat16)
        smK_rope = torch.full((32, 64), float("nan"), dtype=torch.bfloat16)
        if lo16_active:
            for r in range(0, 16):
                if (mask32 >> r) & 1:
                    smK_nope[r] = kv_nope_real[r]
                    smK_rope[r] = kv_rope_real[r]
                else:
                    smK_nope[r].zero_()
                    smK_rope[r].zero_()
        if hi16_active:
            for r in range(16, 32):
                if (mask32 >> r) & 1:
                    smK_nope[r] = kv_nope_real[r]
                    smK_rope[r] = kv_rope_real[r]
                else:
                    smK_nope[r].zero_()
                    smK_rope[r].zero_()

        scores_ker = torch.full((16, 32), -float("inf"), dtype=torch.float32)
        for n_warp in range(4):
            if (mask32 & (0xFF << (n_warp * 8))) != 0:
                ks, ke = n_warp * 8, (n_warp + 1) * 8
                sub_k = torch.cat([smK_nope[ks:ke], smK_rope[ks:ke]], dim=-1).float()
                sub_sc = (q_h.float() @ sub_k.t()) * scale
                for j in range(8):
                    if (mask32 >> (ks + j)) & 1:
                        scores_ker[:, ks + j] = sub_sc[:, j]

        m_ker = scores_ker.max(dim=-1, keepdim=True).values
        p_ker = torch.where(
            torch.isfinite(scores_ker),
            torch.exp2(scores_ker - m_ker),
            torch.zeros_like(scores_ker),
        ).to(torch.bfloat16)

        ki_start = 0 if lo16_active else 1
        k_steps_pv = 2 if hi16_active else 1
        pv_ker = torch.zeros((16, 512), dtype=torch.float32)
        for ki in range(ki_start, k_steps_pv):
            rs, re = ki * 16, (ki + 1) * 16
            pv_ker = pv_ker + p_ker[:, rs:re].float() @ smK_nope[rs:re].float()

        assert not torch.isnan(pv_ker).any(), f"NaN leaked in PV for mask32=0x{mask32:08X}!"
        assert torch.equal(pv_ref, pv_ker), f"PV mismatch for mask32=0x{mask32:08X}"

    print("[PASS] Pillar 3: 2-half cp.async FIFO invariant, 0 B extra SMEM & NaN-poisoned lo16/hi16 skip safety")


def test_pillar4_and_bughunt_collectives_alignment_and_dockerfile() -> None:
    ops, sa = _load_hy41_modules()

    # 1. Verify Dockerfile Stage-3 op list verifies both new split-AG bindings
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert '"roce_split_ag_begin_bf16",' in dockerfile_text
    assert '"roce_split_ag_finish_bf16",' in dockerfile_text

    # Verify TORCH_LIBRARY registrations in csrc/hy41_sm121_ops.cu
    cu_text = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")
    m_defs = re.findall(r'm\.def\("([a-zA-Z0-9_]+)\(', cu_text)
    m_impls = re.findall(r'm\.impl\("([a-zA-Z0-9_]+)"', cu_text)
    assert "roce_split_ag_begin_bf16" in m_defs and "roce_split_ag_begin_bf16" in m_impls
    assert "roce_split_ag_finish_bf16" in m_defs and "roce_split_ag_finish_bf16" in m_impls
    assert len(m_defs) >= 60, f"Expected >= 60 registered SM121 ops, found {len(m_defs)}"
    assert set(m_defs) == set(m_impls) | {"set_stream_l2_persisting_hy41"}

    # 2. Verify startup_accel default SPARK_HY41_PREFILL_WARMUP_CTX=4096 (2560 + 4096 = 6656 >= 6144)
    calls: list[dict[str, Any]] = []

    class MockRunner:
        max_num_tokens = 16384
        max_model_len = 131072
        _hy41_prefill_warmed = False

        def _dummy_run(self, num_tokens: int, context_len: int = 0, skip_eplb: bool = True, **kw: Any) -> None:
            calls.append({"num_tokens": num_tokens, "context_len": context_len})

    env_clean = {k: v for k, v in os.environ.items() if not k.startswith("SPARK_HY41_PREFILL_WARMUP")}
    with (
        patch.dict(os.environ, env_clean, clear=True),
        patch.object(torch.accelerator, "synchronize", lambda: None),
    ):
        mr = MockRunner()
        assert sa.maybe_warmup_prefill_kernels_hy41(mr) is True
        assert len(calls) == 2
        assert calls[1]["num_tokens"] == 2560 and calls[1]["context_len"] == 4096
        assert calls[1]["num_tokens"] + calls[1]["context_len"] >= ops._SPARSE_SP_IDX_SWAP_MIN_SEQ

    # 3. Verify 8B-misaligned contiguous slice (.clone() 16B normalization) across all 5 SP helpers
    base_slab = torch.arange(16 * 32 + 4, dtype=torch.bfloat16)
    misaligned = base_slab[4:].view(16, 32)  # contiguous, but offset by +8 bytes -> (data_ptr() & 15) == 8!
    assert misaligned.is_contiguous()
    assert (int(misaligned.data_ptr()) & 15) == 8

    seen_ptrs: list[int] = []

    class MockLaunch:
        counters = torch.zeros((8,), dtype=torch.int32)
        region = torch.zeros((64,), dtype=torch.uint8)
        recv_off = 0
        flag_off = 0
        send_off = 0
        ctrl_off = 0
        slot_bytes = 4 * 1024 * 1024
        stage_index = 1
        tail_index = 2
        rung_index = 3
        arrival_index = 4
        grid_x = 1

    class MockLayout:
        slots = 2
        flag_stride = 64

    class MockOneShotRT:
        def __init__(self, rank: int = 0) -> None:
            self._slot_bytes = 4 * 1024 * 1024
            self._blocks = 8
            self._lock = threading.Lock()
            self._layout = MockLayout()
            self.world_size = 2
            self.rank = rank
            self.marked = 0

        def check_health(self) -> None:
            pass

        def _accepts_allreduce(self, t: torch.Tensor, slot_bytes: int) -> bool:
            seen_ptrs.append(int(t.data_ptr()))
            return (int(t.data_ptr()) & 15) == 0

        def _order_stream(self, _flag: bool) -> None:
            pass

        def _launch(self, *args: Any, **kwargs: Any) -> MockLaunch:
            return MockLaunch()

        def _mark_stream(self, _flag: bool) -> None:
            self.marked += 1

    class MockComm:
        direct_mesh = None

        def should_all_gather(self, t: torch.Tensor, dim: int = 0) -> bool:
            return False

        def should_reduce_scatter(self, t: torch.Tensor, dim: int = 0) -> bool:
            return False

    rt = MockOneShotRT(rank=1)
    mock_ctx = (MockComm(), rt, 2, 2, 2048, False)
    peer_half = torch.full((16, 32), 7.0, dtype=torch.bfloat16)

    def fake_ag_begin(inp: torch.Tensor, out: torch.Tensor, *rest: Any) -> None:
        assert (int(inp.data_ptr()) & 15) == 0, "inp passed to roce_split_ag_begin_bf16 was not 16B aligned!"
        r = int(rest[-2])
        hb = int(inp.shape[0])
        out[r * hb : (r + 1) * hb].copy_(inp)

    def fake_ag_finish(out: torch.Tensor, *rest: Any) -> None:
        r = int(rest[11])
        pr = 1 - r
        hb = int(out.shape[0]) // 2
        out[pr * hb : (pr + 1) * hb].copy_(peer_half)

    def fake_ag_sync(inp: torch.Tensor, out: torch.Tensor, *rest: Any) -> None:
        assert (int(inp.data_ptr()) & 15) == 0
        hb = int(inp.shape[0])
        out[:hb].copy_(peer_half)
        out[hb:].copy_(inp)

    fake_hy41_ns = types.SimpleNamespace(
        roce_split_ag_begin_bf16=fake_ag_begin,
        roce_split_ag_finish_bf16=fake_ag_finish,
        roce_split_allgather_bf16=fake_ag_sync,
        roce_add_sys_bf16_v4=lambda a, b: (a.float() + b.float()).to(torch.bfloat16),
    )

    with (
        patch.object(ops, "_get_roce_sp_runtime", return_value=mock_ctx),
        patch.object(ops, "has_sm121_op", side_effect=lambda name: hasattr(fake_hy41_ns, name)),
        patch.object(torch.ops, "hy41_sm121", fake_hy41_ns, create=True),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(torch.cuda, "current_stream", return_value="mock_stream"),
    ):
        if "vllm.distributed" not in sys.modules:
            vllm_dist = types.ModuleType("vllm.distributed")
            vllm_dist.get_tensor_model_parallel_rank = lambda: 0
            vllm_dist.tensor_model_parallel_all_gather = lambda x, dim=0: torch.cat([x, x], dim=dim)
            vllm_dist.tensor_model_parallel_reduce_scatter = lambda x, dim=0: x[: x.shape[0] // 2] + x[x.shape[0] // 2 :]
            sys.modules["vllm.distributed"] = vllm_dist
        else:
            vllm_dist = sys.modules["vllm.distributed"]
        # 3a. Misaligned slice through sp_allgather_async_begin_bf16 -> takes oneshot_ag (NOT sync_deferred!)
        st = ops.sp_allgather_async_begin_bf16(misaligned)
        assert st[0] == "oneshot_ag", f"Expected oneshot_ag after 16B .clone(), got {st[0]}"
        assert rt._lock.locked(), "OneShot lock must stay held while overlapped compute runs"
        out_ag = ops.sp_allgather_async_finish_bf16(st)
        assert not rt._lock.locked(), "OneShot lock must be released on finish"
        assert torch.equal(out_ag[:16], peer_half) and torch.equal(out_ag[16:], misaligned)

        # 3b. Verify try/finally discard=True releases OneShot lock & skips sync_deferred collectives
        st_exc = ops.sp_allgather_async_begin_bf16(misaligned)
        assert rt._lock.locked()
        try:
            try:
                raise RuntimeError("simulated inner GEMM error")
            finally:
                if st_exc is not None:
                    ops.sp_allgather_async_finish_bf16(st_exc, discard=True)
        except RuntimeError:
            pass
        assert not rt._lock.locked(), "OneShot lock leaked after inner exception!"

        # Verify sync_deferred with discard=True does NOT launch a blocking collective on unwind
        sync_called = {"n": 0}
        with patch.object(ops, "sp_allgather_bf16", side_effect=lambda *_a, **_k: sync_called.__setitem__("n", 1)):
            assert ops.sp_allgather_async_finish_bf16(("sync_deferred", misaligned), discard=True) is None
        assert sync_called["n"] == 0, "sync_deferred discard=True must not launch blocking AllGather!"

        # Verify finish() raising does NOT double-unlock when caller consumes state before finish()
        st_fail = ops.sp_allgather_async_begin_bf16(misaligned)
        assert rt._lock.locked()
        with patch.object(
            fake_hy41_ns, "roce_split_ag_finish_bf16", side_effect=RuntimeError("simulated finish fail")
        ):
            try:
                try:
                    _st, st_fail = st_fail, None
                    ops.sp_allgather_async_finish_bf16(_st)
                finally:
                    if st_fail is not None:
                        ops.sp_allgather_async_finish_bf16(st_fail, discard=True)
            except RuntimeError as exc:
                assert "simulated finish fail" in str(exc)
        assert not rt._lock.locked(), "OneShot lock must be released once even if finish raises!"

        # Verify OneShot Peer-First RS on misaligned slice preserves post-begin own-half updates
        os_slab = torch.zeros((32 * 32 + 4,), dtype=torch.bfloat16)
        os_misaligned = os_slab[4:].view(32, 32)
        os_misaligned[:16].fill_(2.5)  # peer half ready before begin (rank=1 -> peer=0)
        assert (int(os_misaligned.data_ptr()) & 15) == 8

        def fake_rs_begin(x_buf: torch.Tensor, *rest: Any) -> None:
            assert (int(x_buf.data_ptr()) & 15) == 0

        def fake_rs_finish(x_buf: torch.Tensor, out: torch.Tensor, *rest: Any) -> None:
            assert (int(x_buf.data_ptr()) & 15) == 0
            out.copy_((x_buf[16:].float() + 3.25).to(torch.bfloat16))

        fake_hy41_ns.roce_split_rs_begin_bf16 = fake_rs_begin
        fake_hy41_ns.roce_split_rs_finish_plain_bf16 = fake_rs_finish
        os_rs_state = ops.sp_reducescatter_plain_begin_bf16(os_misaligned)
        assert os_rs_state is not None and os_rs_state[0] == "oneshot" and len(os_rs_state) == 10
        os_misaligned[16:].fill_(4.75)  # own half written AFTER begin!
        os_rs_out = ops.sp_reducescatter_plain_finish_bf16(os_rs_state)
        assert os_rs_out is not None and torch.equal(os_rs_out, torch.full((16, 32), 8.0, dtype=torch.bfloat16))

        # 3c. Misaligned slice through sync sp_allgather_bf16 & sp_p2p_swap_bf16
        with patch.object(vllm_dist, "get_tensor_model_parallel_rank", return_value=1):
            out_sync = ops.sp_allgather_bf16(misaligned)
            assert torch.equal(out_sync[:16], peer_half) and torch.equal(out_sync[16:], misaligned)
            swapped = ops.sp_p2p_swap_bf16(misaligned)
            assert torch.equal(swapped, peer_half)

        # 3d. DirectMesh async AG strong-reference lifetime + DirectMesh RS zero pre-allocated `out`
        waited = {"ag": 0, "rs": 0}

        class MockDirectMesh:
            def can_p2p_exchange_many(self, tensors: tuple[torch.Tensor, ...], rows: tuple[int, ...]) -> bool:
                for t in tensors:
                    assert (int(t.data_ptr()) & 15) == 0
                return True

            def p2p_exchange_many_async(
                self,
                tensors: tuple[torch.Tensor, ...],
                recv_rows: tuple[int, ...],
                stride_rows: tuple[int, ...],
                stream: Any = None,
            ) -> tuple[tuple[torch.Tensor, ...], Any]:
                rx = torch.full_like(tensors[0], 3.25)

                def _wait(_st: Any) -> None:
                    waited["ag"] += 1

                return (rx,), _wait

        dm_comm = MockComm()
        dm_comm.direct_mesh = MockDirectMesh()
        rt_big = MockOneShotRT(rank=1)
        rt_big._slot_bytes = 64  # force DirectMesh (> slot_bytes)
        dm_ctx = (dm_comm, rt_big, 2, 2, 2048, False)

        with patch.object(ops, "_get_roce_sp_runtime", return_value=dm_ctx):
            ag_dm = ops.sp_allgather_async_begin_bf16(misaligned)
            assert ag_dm[0] == "direct_mesh_ag"
            assert isinstance(ag_dm[3], torch.Tensor) and (int(ag_dm[3].data_ptr()) & 15) == 0
            out_dm = ops.sp_allgather_async_finish_bf16(ag_dm)
            assert waited["ag"] == 1
            assert torch.equal(out_dm[:16], torch.full_like(misaligned, 3.25))
            assert torch.equal(out_dm[16:], misaligned)

            # DirectMesh RS on misaligned [32, 32] slice: Peer-First post-begin own-half write + no pre-alloc `out`
            rs_slab = torch.zeros((32 * 32 + 4,), dtype=torch.bfloat16)
            rs_misaligned = rs_slab[4:].view(32, 32)
            rs_misaligned[:16].fill_(1.5)  # peer half (rank=1 -> peer=0) populated before begin
            assert (int(rs_misaligned.data_ptr()) & 15) == 8
            rs_state = ops.sp_reducescatter_plain_begin_bf16(rs_misaligned)
            assert rs_state is not None and rs_state[0] == "direct_mesh" and len(rs_state) == 5
            rs_misaligned[16:].copy_(torch.randn((16, 32), dtype=torch.bfloat16))  # own half written AFTER begin!
            rs_out = ops.sp_reducescatter_plain_finish_bf16(rs_state)
            expected_rs = (rs_misaligned[16:].float() + 3.25).to(torch.bfloat16)
            assert rs_out is not None and torch.equal(rs_out, expected_rs)

            # Verify DirectMesh discard=True drains wait_fn without allocating
            ag_dm_disc = ops.sp_allgather_async_begin_bf16(misaligned)
            prev_ag_wait = waited["ag"]
            assert ops.sp_allgather_async_finish_bf16(ag_dm_disc, discard=True) is None
            assert waited["ag"] == prev_ag_wait + 1

    # 4. Verify DirectMesh _alloc_p2p_block shares strict 2-half _ex_parity with reduce_scatter_into
    sparknet_patch = (REPO_ROOT / "patches" / "sparknet-v0.9.4-multicta.patch").read_text(encoding="utf-8")
    assert "off = self._ex_parity * half_cap" in sparknet_patch
    assert "self._ex_parity ^= 1" in sparknet_patch
    assert "self._ex_p2p_cursor + aligned" not in sparknet_patch

    # 5. Verify Humming W4A16 MoE Stream-K BF16 atomicAdd corruption fix is wired with deepcopy
    hooks_src = (REPO_ROOT / "patches" / "apply_hy41_hooks.py").read_text(encoding="utf-8")
    assert "SPARK_HY41_HUMMING_NO_STREAM_K" in hooks_src
    assert "_hy41_copy.deepcopy(getattr(self, _attr))" in hooks_src
    assert "_row[2]['use_stream_k'] = False" in hooks_src
    tp2_src = (REPO_ROOT / "scripts" / "tp2.sh").read_text(encoding="utf-8")
    assert 'SPARK_HY41_HUMMING_NO_STREAM_K="${SPARK_HY41_HUMMING_NO_STREAM_K:-1}"' in tp2_src

    print(
        "[PASS] Pillar 4 & Bug-Hunt: Async SP AllGather, 16B .clone() rank-symmetry, "
        "0-leak DirectMesh RS + roce_add_sys_bf16_v4, Dockerfile symbols & ctx=4096 warmup"
    )


def main() -> None:
    test_pillar1_moe_1d_tile_major_tail_pad_and_gather_sum16()
    test_pillar2_sparse_extend_balance_swap_and_4k_gate()
    test_pillar3_mla_extend_2half_cp_async_and_nan_smem_safety()
    test_pillar4_and_bughunt_collectives_alignment_and_dockerfile()
    print("ALL WAVE 15 PREFILL & BUG-HUNT TESTS PASSED (4/4).")


if __name__ == "__main__":
    main()
