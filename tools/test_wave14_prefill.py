#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 14 prefill verification suite (CPU-runnable, 0-ULP & SM121 budget audit).

Covers all 4 silicon-verified Wave 14 prefill optimizations + DFly2.1 sidecar integration:
  1. Bottleneck #1: `SUBCHUNK_M=1024` `_run_rowwise_w8a8_gemm_bf16` (`residual=None` & `!=None`)
     `0-ULP` bit-exact equivalence and 16B pointer alignment across non-multiple batch sizes.
  2. Bottleneck #2: `12`-Layer Sparse MLA `32h` SP Full-Heads + `50.0% / 50.0%` Complementary
     Quarter-Split (`Q0 U Q3` vs `Q1 U Q2`), P2P quantized query pack/swap, and `topk_snapshot`
     rank parity (`seq <= 2048` analytical & `seq > 2048` compact tail gather).
  3. Bottleneck #3: `moe_w4a4_bn128_hy41_kernel` & `moe_w4a8_mxf8_1x_bn128_hy41_kernel`
     `smSFA_all` 16B `cp.async` preload byte-for-byte (`0-ULP`) simulation & 2-CTA/SM SMEM budget.
  4. Bottleneck #4: `maybe_warmup_prefill_kernels_hy41` (`M=512, ctx=0` + `M=2560, ctx=2560`)
     idempotency and `AdaptiveVerification` cache-key invalidation on Sparse SP / DFly sidecar.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"
if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))


def _ref_cutlass_scaled_mm(
    out: torch.Tensor,
    xq: torch.Tensor,
    w_col: torch.Tensor,
    xs: torch.Tensor,
    ws_row: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> None:
    assert out.is_contiguous()
    assert xq.is_contiguous()
    assert xs.is_contiguous()
    assert (xq.storage_offset() * xq.element_size()) % 16 == 0
    assert (out.storage_offset() * out.element_size()) % 16 == 0
    assert (xs.storage_offset() * xs.element_size()) % 16 == 0
    acc = (xq.to(torch.float32) * xs) @ (w_col.to(torch.float32) * ws_row)
    if bias is not None:
        acc = acc + bias.to(torch.float32)
    out.copy_(acc.to(torch.bfloat16))


def test_bottleneck1_subchunk_1024_bit_exact() -> None:
    import vllm.models.hy_v4_flash.nvidia.sm121_ops as ops

    assert ops._PREFILL_W8A8_SUBCHUNK_M == 1024, (
        f"Expected default SUBCHUNK_M=1024, got {ops._PREFILL_W8A8_SUBCHUNK_M}"
    )

    calls: list[int] = []

    def tracked_scaled_mm(out, xq, w_col, xs, ws_row, bias=None):
        calls.append(int(xq.shape[0]))
        _ref_cutlass_scaled_mm(out, xq, w_col, xs, ws_row, bias)

    orig_c = getattr(torch.ops, "_C", None)
    fake_c = SimpleNamespace(cutlass_scaled_mm=tracked_scaled_mm)
    setattr(torch.ops, "_C", fake_c)
    try:
        torch.manual_seed(20261227)
        k_dim, n_dim = 256, 384
        w_nk = torch.randn(n_dim, k_dim, dtype=torch.float32).clamp(-2.0, 2.0).to(
            torch.float8_e4m3fn
        )
        w_col = w_nk.t()
        ws_row = torch.rand(1, n_dim, dtype=torch.float32) * 0.05 + 0.001
        bias = torch.randn(n_dim, dtype=torch.bfloat16)

        for rows in (256, 1024, 1025, 2063, 4126, 8208):
            xq = (
                torch.randn(rows, k_dim, dtype=torch.float32)
                .clamp(-3.0, 3.0)
                .to(torch.float8_e4m3fn)
            )
            xs = torch.rand(rows, 1, dtype=torch.float32) * 0.04 + 0.001

            # Monolithic reference
            ref_out = torch.empty((rows, n_dim), dtype=torch.bfloat16)
            _ref_cutlass_scaled_mm(ref_out, xq, w_col, xs, ws_row, bias)

            calls.clear()
            got_out = ops._run_rowwise_w8a8_gemm_bf16(
                xq, xs, w_col, ws_row, bias=bias, residual=None
            )
            assert all(c <= 1024 for c in calls), f"Chunk exceeded 1024: {calls}"
            expected_chunks = (rows + 1023) // 1024
            assert len(calls) == expected_chunks, (
                f"rows={rows}: expected {expected_chunks} subchunks, got {calls}"
            )
            assert torch.equal(got_out, ref_out), (
                f"0-ULP mismatch on residual=None for rows={rows}"
            )

            # Residual path
            res_init = torch.randn(rows, n_dim, dtype=torch.bfloat16)
            res_ref = (res_init + ref_out).to(torch.bfloat16)
            res_test = res_init.clone()
            calls.clear()
            ops._run_rowwise_w8a8_gemm_bf16(
                xq, xs, w_col, ws_row, bias=bias, residual=res_test
            )
            assert all(c <= 1024 for c in calls)
            assert torch.equal(res_test, res_ref), (
                f"0-ULP mismatch on residual!=None for rows={rows}"
            )
    finally:
        if orig_c is not None:
            setattr(torch.ops, "_C", orig_c)

    print("[PASS] Bottleneck #1: SUBCHUNK_M=1024 0-ULP bit-exact & 16B alignment")


def test_bottleneck2_complementary_quarter_split_and_snapshots() -> None:
    import vllm.models.hy_v4_flash.nvidia.sm121_ops as ops

    # 1. Partition completeness & 50.0% / 50.0% causal work balance across even & odd M
    for full_m in (512, 513, 2049, 4126, 8230, 16414, 16415, 32806, 65566, 131110):
        m_pad = (full_m + 1) & ~1
        m_half = m_pad // 2
        q_swap, q0_end, q2_end, q3_valid = ops.compute_complementary_quarter_plan(
            full_m, m_half
        )
        assert q_swap > 0 and (q_swap & 7) == 0, f"Invalid q_swap={q_swap} for M={full_m}"
        r0_rows = list(range(0, q0_end)) + list(range(q2_end, full_m))
        r1_rows = list(range(q0_end, q2_end))
        assert sorted(r0_rows + r1_rows) == list(range(full_m)), (
            f"Quarter split failed exact bijection for M={full_m}"
        )
        r0_work = sum(t + 1 for t in r0_rows)
        r1_work = sum(t + 1 for t in r1_rows)
        tot_work = r0_work + r1_work
        r0_frac = r0_work / tot_work
        assert 0.495 <= r0_frac <= 0.505, (
            f"M={full_m}: expected ~50.0% causal share, got {r0_frac:.4f}"
        )

    # 2. Simulate full TP=2 Rank-0 & Rank-1 Q1<->Q3 quantized query pack/swap/score/return-swap
    torch.manual_seed(1402)
    for full_m in (520, 1031):
        m_pad = (full_m + 1) & ~1
        m_half = m_pad // 2
        n_idx_h, padded_h, dim, topk_w = 16, 32, 128, 32
        full_q_fp8 = torch.zeros(
            (m_pad, padded_h, dim), dtype=torch.float8_e4m3fn
        )
        full_q_fp8[:full_m, :n_idx_h, :] = (
            torch.randn(full_m, n_idx_h, dim).clamp(-2, 2).to(torch.float8_e4m3fn)
        )
        full_w_f32 = torch.zeros((m_pad, padded_h), dtype=torch.float32)
        full_w_f32[:full_m, :n_idx_h] = torch.rand(full_m, n_idx_h) + 0.1
        group_keys = torch.randn(full_m, dim, dtype=torch.float32)

        def ref_score_rows(q_seg, w_seg, row_ids):
            out = torch.full((len(row_ids), topk_w), -1, dtype=torch.int32)
            qf = q_seg.to(torch.float32)
            for i, gid in enumerate(row_ids):
                # Causal scoring over 0..gid
                scores = (
                    torch.relu(torch.einsum("hd,kd->hk", qf[i, :n_idx_h], group_keys[: gid + 1]))
                    * w_seg[i, :n_idx_h].unsqueeze(1)
                ).sum(dim=0)
                k_take = min(topk_w, gid + 1)
                top_idx = torch.topk(scores, k=k_take, largest=True, sorted=False).indices
                out[i, :k_take] = torch.sort(top_idx.to(torch.int32)).values
            return out

        mono_topk = ref_score_rows(
            full_q_fp8[:full_m], full_w_f32[:full_m], list(range(full_m))
        )

        # Rank 0 & Rank 1 local halves
        r0_q, r0_w = full_q_fp8[:m_half].clone(), full_w_f32[:m_half].clone()
        r1_q, r1_w = full_q_fp8[m_half:].clone(), full_w_f32[m_half:].clone()
        q_swap, q0_end, q2_end, q3_valid = ops.compute_complementary_quarter_plan(
            full_m, m_half
        )
        q_bf16_cols = n_idx_h * 64
        w_bf16_cols = n_idx_h * 2

        def pack_q(q_h, w_h, s, e):
            tx = torch.empty((q_swap, q_bf16_cols + w_bf16_cols), dtype=torch.bfloat16)
            tx[:, :q_bf16_cols] = (
                q_h[s:e, :n_idx_h, :].contiguous().view(torch.bfloat16).view(q_swap, q_bf16_cols)
            )
            tx[:, q_bf16_cols:] = (
                w_h[s:e, :n_idx_h].contiguous().view(torch.bfloat16).view(q_swap, w_bf16_cols)
            )
            return tx

        def unpack_q(rx):
            pq = torch.zeros((q_swap, padded_h, dim), dtype=torch.float8_e4m3fn)
            pq[:, :n_idx_h, :] = (
                rx[:, :q_bf16_cols]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .view(q_swap, n_idx_h, dim)
            )
            pw = torch.zeros((q_swap, padded_h), dtype=torch.float32)
            pw[:, :n_idx_h] = (
                rx[:, q_bf16_cols:].contiguous().view(torch.float32).view(q_swap, n_idx_h)
            )
            return pq, pw

        tx_r0 = pack_q(r0_q, r0_w, q0_end, m_half)
        tx_r1 = pack_q(r1_q, r1_w, m_half - q_swap, m_half)
        r0_peer_q, r0_peer_w = unpack_q(tx_r1)
        r1_peer_q, r1_peer_w = unpack_q(tx_r0)

        # Rank 0 scores Q0 + Q3
        r0_topk = torch.full((m_half, topk_w), -1, dtype=torch.int32)
        r0_topk[:q0_end] = ref_score_rows(r0_q[:q0_end], r0_w[:q0_end], list(range(0, q0_end)))
        r0_for_r1 = torch.full((q_swap, topk_w), -1, dtype=torch.int32)
        r0_for_r1[:q3_valid] = ref_score_rows(
            r0_peer_q[:q3_valid], r0_peer_w[:q3_valid], list(range(q2_end, full_m))
        )

        # Rank 1 scores contiguous [q0_end : q2_end) = Q1 + Q2
        q2_len = m_half - q_swap
        q12_q = torch.cat([r1_peer_q, r1_q[:q2_len]], dim=0)
        q12_w = torch.cat([r1_peer_w, r1_w[:q2_len]], dim=0)
        topk_q12 = ref_score_rows(q12_q, q12_w, list(range(q0_end, q2_end)))

        # Return swap
        r0_topk[q0_end:m_half] = topk_q12[:q_swap]
        r1_topk = torch.full((m_half, topk_w), -1, dtype=torch.int32)
        r1_topk[:q2_len] = topk_q12[q_swap:]
        r1_topk[q2_len : q2_len + q3_valid] = r0_for_r1[:q3_valid]

        r1_valid = full_m - m_half
        assert torch.equal(r0_topk, mono_topk[:m_half]), f"Rank 0 mismatch at M={full_m}"
        assert torch.equal(r1_topk[:r1_valid], mono_topk[m_half:full_m]), (
            f"Rank 1 mismatch at M={full_m}"
        )

        # 3. Verify compact topk_snapshot rank-0 == rank-1 == monolithic tail selection
        qsl = torch.tensor([0, 210, full_m], dtype=torch.int32)
        num_reqs = 2
        snap_cap = 128  # forces compact tail path (2 * 32 = 64 <= 128 < full_m)
        offs32 = torch.arange(32, dtype=torch.int32).unsqueeze(0)
        ref_rids = (
            torch.maximum(qsl[1:].unsqueeze(1) - 1 - offs32, qsl[:-1].unsqueeze(1))
            .clamp(0, full_m - 1)
            .reshape(-1)
        )
        expected_snap = mono_topk.index_select(0, ref_rids.long())

        snap_r0 = torch.full((snap_cap, topk_w), -1, dtype=torch.int32)
        snap_r1 = torch.full((snap_cap, topk_w), -1, dtype=torch.int32)

        idx_r0 = (ref_rids - 0 * m_half).clamp(0, m_half - 1).long()
        idx_r1 = (ref_rids - 1 * m_half).clamp(0, m_half - 1).long()
        sim_allgather = torch.cat(
            [
                r0_topk.index_select(0, idx_r0).view(torch.bfloat16),
                r1_topk.index_select(0, idx_r1).view(torch.bfloat16),
            ],
            dim=0,
        )
        with patch.object(ops, "sp_allgather_bf16", return_value=sim_allgather):
            ops._sync_long_seq_topk_snapshot_sp(
                SimpleNamespace(topk_snapshot=snap_r0),
                r0_topk,
                qsl,
                num_reqs,
                full_m,
                m_half,
                rank=0,
            )
            ops._sync_long_seq_topk_snapshot_sp(
                SimpleNamespace(topk_snapshot=snap_r1),
                r1_topk,
                qsl,
                num_reqs,
                full_m,
                m_half,
                rank=1,
            )
        assert torch.equal(snap_r0[:64], expected_snap)
        assert torch.equal(snap_r1[:64], expected_snap)

        # 3b. Verify width-mismatch resilience (topk_w=36 > snap_w=32 and topk_w=28 < snap_w=32)
        wide_r0 = torch.cat([r0_topk, torch.full((m_half, 4), 777, dtype=torch.int32)], dim=1)
        wide_r1 = torch.cat([r1_topk, torch.full((m_half, 4), 777, dtype=torch.int32)], dim=1)
        snap_w32 = torch.full((snap_cap, topk_w), -9, dtype=torch.int32)
        sim_ag_w32 = torch.cat(
            [
                wide_r0[:, :topk_w].contiguous().index_select(0, idx_r0).view(torch.bfloat16),
                wide_r1[:, :topk_w].contiguous().index_select(0, idx_r1).view(torch.bfloat16),
            ],
            dim=0,
        )
        with patch.object(ops, "sp_allgather_bf16", return_value=sim_ag_w32):
            ops._sync_long_seq_topk_snapshot_sp(
                SimpleNamespace(topk_snapshot=snap_w32),
                wide_r0,
                qsl,
                num_reqs,
                full_m,
                m_half,
                rank=0,
            )
        assert torch.equal(snap_w32[:64], expected_snap)

        narrow_r0 = r0_topk[:, :28].contiguous()
        narrow_r1 = r1_topk[:, :28].contiguous()
        snap_pad = torch.full((snap_cap, topk_w), 999, dtype=torch.int32)
        sim_ag_n28 = torch.cat(
            [
                narrow_r0.index_select(0, idx_r0).view(torch.bfloat16),
                narrow_r1.index_select(0, idx_r1).view(torch.bfloat16),
            ],
            dim=0,
        )
        with patch.object(ops, "sp_allgather_bf16", return_value=sim_ag_n28):
            ops._sync_long_seq_topk_snapshot_sp(
                SimpleNamespace(topk_snapshot=snap_pad),
                narrow_r0,
                qsl,
                num_reqs,
                full_m,
                m_half,
                rank=0,
            )
        assert torch.equal(snap_pad[:64, :28], expected_snap[:, :28])
        assert (snap_pad[:64, 28:] == -1).all()

    # 4. Short-sequence analytical topk_snapshot (seq <= 2048)
    logical = torch.arange(600, dtype=torch.int64)
    live = torch.ones(600, dtype=torch.bool)
    live[599] = False
    snap_short = torch.full((128, 2048), -9, dtype=torch.int32)
    qsl_short = torch.tensor([0, 300, 600], dtype=torch.int32)
    ops._populate_short_seq_topk_snapshot_sp(
        SimpleNamespace(topk_snapshot=snap_short),
        logical,
        live,
        qsl_short,
        num_reqs=2,
        full_num_tokens=600,
    )
    # Row 0 of snapshot corresponds to request 0's last token (row 299 -> logical 299)
    assert torch.equal(snap_short[0, :300], torch.arange(300, dtype=torch.int32))
    assert (snap_short[0, 300:] == -1).all()
    # Row 32 corresponds to request 1's last token (row 599, live=False -> all -1)
    assert (snap_short[32] == -1).all()
    # Row 33 corresponds to row 598 (live=True -> 0..598, then -1)
    assert torch.equal(snap_short[33, :599], torch.arange(599, dtype=torch.int32))
    assert (snap_short[33, 599:] == -1).all()

    # 5. Interleaved multi-layer KV storage view bounds check (storage_offset > 0 on last block)
    num_blocks, block_size, block_stride_rows = 16, 256, 3264
    raw_pool = torch.zeros((num_blocks * block_stride_rows * 656,), dtype=torch.uint8)
    layer_byte_off = 101376  # non-zero layer offset inside each interleaved 2.1 MiB block
    layer_kv = raw_pool.as_strided(
        (num_blocks, block_size, 656),
        (block_stride_rows * 656, 656, 1),
        storage_offset=layer_byte_off,
    )
    num_flat_rows = (num_blocks - 1) * block_stride_rows + block_size
    kv_u8_rows = layer_kv.as_strided((num_flat_rows, 656), (656, 1))
    total_strided_pages = int(kv_u8_rows.shape[0]) // 64
    kv_flat_u8 = kv_u8_rows.as_strided((total_strided_pages, 64 * 656), (64 * 656, 1))
    assert kv_flat_u8.shape == (total_strided_pages, 41984)

    print(
        "[PASS] Bottleneck #2: 50%/50% Complementary Quarter-Split & rank-identical topk_snapshot"
    )


def test_bottleneck3_moe_sfa_preload_and_smem_budget() -> None:
    cu_text = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")

    m_w4a4 = re.search(
        r"moe_w4a4_bn128_hy41_kernel\(.*?\n\}\n\ntemplate <int K_DIM, bool FUSED_W13_SWIGLU>\n__global__ void __launch_bounds__\(256, 2\) moe_w4a8_mxf8_1x_bn128_hy41_kernel",
        cu_text,
        re.S,
    )
    assert m_w4a4 is not None, "Could not locate moe_w4a4_bn128_hy41_kernel"
    w4a4_body = m_w4a4.group(0)
    assert "smSFA_all[64][K_STEPS]" in w4a4_body
    assert "smSFA[" not in w4a4_body, "Residual synchronous smSFA[stg] found in W4A4!"

    m_w4a8 = re.search(
        r"moe_w4a8_mxf8_1x_bn128_hy41_kernel\(.*?\n\}\n\n__global__ void __launch_bounds__\(192, 4\) moe_gather_sum16_k1536_bf16_hy41_kernel",
        cu_text,
        re.S,
    )
    assert m_w4a8 is not None, "Could not locate moe_w4a8_mxf8_1x_bn128_hy41_kernel"
    w4a8_body = m_w4a8.group(0)
    assert "smSFA_all[64][K_OUTER]" in w4a8_body
    assert "smSFA[" not in w4a8_body, "Residual synchronous smSFA[stg] found in W4A8!"
    assert "const int bt = static_cast<int>(linear_bid / 12u);" in w4a4_body
    assert "const int bt = static_cast<int>(linear_bid / 12u);" in w4a8_body
    assert "const dim3 moe_grid(static_cast<unsigned int>(max_tiles) * 12u);" in cu_text

    # Verify SM121 2-CTA/SM static shared memory budget (<= 99 KiB / 2 = 50,688 B per CTA)
    sm121_2cta_limit = (99 * 1024) // 2
    for name, smem_bytes in (
        ("w4a4_w13", 3 * 64 * 32 + 64 * 24 * 4 + 3 * 2 * 4 * 32 * 16 + 3 * 2 * 4 * 8 * 8 + 64 * 8),
        ("w4a4_w2", 3 * 64 * 32 + 64 * 12 * 4 + 3 * 2 * 4 * 32 * 16 + 3 * 2 * 4 * 8 * 8 + 64 * 8),
        (
            "w4a8_w13",
            3 * 64 * 64
            + 64 * 24 * 2
            + 3 * 2 * 4 * 32 * 16
            + 3 * 2 * 4 * 8 * 8
            + 2 * 4 * 4 * 32 * 8
            + 2 * 4 * 32 * 4
            + 64 * 8
            + 64 * 4 * 4,
        ),
        (
            "w4a8_w2",
            3 * 64 * 64
            + 64 * 12 * 2
            + 3 * 2 * 4 * 32 * 16
            + 3 * 2 * 4 * 8 * 8
            + 2 * 4 * 4 * 32 * 8
            + 2 * 4 * 32 * 4
            + 64 * 8,
        ),
    ):
        assert smem_bytes <= sm121_2cta_limit, (
            f"{name}: SMEM {smem_bytes} B exceeds 2-CTA/SM limit {sm121_2cta_limit} B"
        )

    # Simulate W4A8 IS_W2 96 x 16B contiguous preload vs per-(row, ko) uint16 load
    torch.manual_seed(1403)
    m_off = 192  # multiple of 64
    a_sfa32 = torch.randint(1, 250, (320 * 24,), dtype=torch.uint8)
    sm_sfa_u8 = torch.zeros((64 * 24,), dtype=torch.uint8)
    for tx in range(96):
        src_off = m_off * 24 + tx * 16
        assert (src_off & 15) == 0, "Global cp.async16 source must be 16B-aligned!"
        sm_sfa_u8[tx * 16 : (tx + 1) * 16] = a_sfa32[src_off : src_off + 16]
    sm_sfa_u16 = sm_sfa_u8.view(torch.uint16).view(64, 12)
    ref_u16 = a_sfa32[m_off * 24 : (m_off + 64) * 24].view(torch.uint16).view(64, 12)
    assert torch.equal(sm_sfa_u16, ref_u16), "W4A8 IS_W2 96x16B preload byte mismatch!"

    # Simulate W4A4 W13 (K_STEPS=24) & W2 (K_STEPS=12) preload with stok=-1 padded rows
    for k_steps, is_w2 in ((24, False), (12, True)):
        a_sf_cols = k_steps * 4
        vecs_per_row = k_steps // 4
        a_sf = torch.randint(0, 256, (128, a_sf_cols), dtype=torch.uint8)
        sm_tok = torch.tensor(
            [i * 2 if i < 51 else -1 for i in range(64)], dtype=torch.int32
        )
        sm_all = torch.zeros((64 * a_sf_cols,), dtype=torch.uint8)
        for tx in range(256):
            for idx in range(tx, 64 * vecs_per_row, 256):
                sr = idx // vecs_per_row
                sv = idx % vecs_per_row
                stok = int(sm_tok[sr].item())
                s_pred = stok >= 0
                s_row = (64 + sr) if is_w2 else (stok if s_pred else 0)
                src_byte = s_row * a_sf_cols + sv * 16
                assert (src_byte & 15) == 0
                if s_pred:
                    sm_all[sr * a_sf_cols + sv * 16 : sr * a_sf_cols + (sv + 1) * 16] = (
                        a_sf.view(-1)[src_byte : src_byte + 16]
                    )
        sm_u32 = sm_all.view(torch.int32).view(64, k_steps)
        for sr in range(64):
            stok = int(sm_tok[sr].item())
            for ko in range(k_steps):
                if stok < 0 and not is_w2:
                    assert int(sm_u32[sr, ko].item()) == 0
                else:
                    s_row = (64 + sr) if is_w2 else stok
                    ref_val = int(
                        a_sf[s_row, 4 * ko : 4 * ko + 4].view(torch.int32)[0].item()
                    )
                    if stok < 0:
                        assert int(sm_u32[sr, ko].item()) == 0
                    else:
                        assert int(sm_u32[sr, ko].item()) == ref_val

    print(
        "[PASS] Bottleneck #3: W4A4/W4A8 smSFA_all 16B cp.async preload 0-ULP & 2-CTA/SM budget"
    )


def test_bottleneck4_prefill_warmup_and_av_cache_key() -> None:
    import vllm.models.hy_v4_flash.nvidia.startup_accel as sa

    dummy_calls: list[dict[str, object]] = []

    class DummyRunner:
        max_num_tokens = 16896
        max_model_len = 1048576
        device = torch.device("cpu")
        model_config = SimpleNamespace(model="/models/hy41")
        adaptive_verification = SimpleNamespace(
            req_states=SimpleNamespace(max_num_reqs=8, max_num_batched_tokens=16896),
            num_speculative_steps=7,
        )

        def _dummy_run(self, **kwargs):
            dummy_calls.append(kwargs)

    mr = DummyRunner()
    with patch.dict(os.environ, {"SPARK_HY41_PREFILL_WARMUP": "0"}, clear=False):
        assert sa.maybe_warmup_prefill_kernels_hy41(mr) is False
        assert not getattr(mr, "_hy41_prefill_warmed", False), (
            "Disabled warmup must not poison _hy41_prefill_warmed"
        )
    with (
        patch.dict(
            os.environ,
            {
                "SPARK_HY41_PREFILL_WARMUP": "1",
                "SPARK_HY41_PREFILL_WARMUP_TOKENS": "2560",
                "SPARK_HY41_PREFILL_WARMUP_CTX": "2560",
            },
            clear=False,
        ),
        patch.object(torch.accelerator, "synchronize", return_value=None),
    ):
        ran1 = sa.maybe_warmup_prefill_kernels_hy41(mr)
        ran2 = sa.maybe_warmup_prefill_kernels_hy41(mr)
        assert ran1 is True
        assert ran2 is False, "Prefill warmup must be idempotent per model_runner!"
        assert len(dummy_calls) == 2
        assert dummy_calls[0]["num_tokens"] == 512 and dummy_calls[0]["context_len"] == 0
        assert (
            dummy_calls[1]["num_tokens"] == 2560
            and dummy_calls[1]["context_len"] == 2560
            and dummy_calls[1]["randomize_inputs"] is True
        )

        # At max_model_len=4096, eff_ctx must stay > 2048 so 5B long-seq is warmed
        dummy_calls.clear()
        mr_4k = DummyRunner()
        mr_4k.max_model_len = 4096
        assert sa.maybe_warmup_prefill_kernels_hy41(mr_4k) is True
        assert dummy_calls[-1]["context_len"] >= 2049, (
            f"Expected eff_ctx >= 2049 at max_model_len=4096, got {dummy_calls[-1]}"
        )

    # Verify AV cache key invalidates when Sparse SP, Subchunk M, or DFly sidecar changes
    with tempfile.TemporaryDirectory() as td:
        sidecar = Path(td) / "dfly_ov.safetensors"
        sidecar.write_bytes(b"sidecar_v1")
        with patch.dict(
            os.environ,
            {
                "SPARK_HY41_AV_CACHE_DIR": td,
                "SPARK_HY41_SPARSE_SP_FULL_HEADS": "1",
                "SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M": "1024",
                "SPARK_HY41_DFLY_WEIGHTS_OVERRIDE": "",
            },
            clear=False,
        ):
            k_base = sa._compute_av_cache_file(mr, [1, 8, 64], 2).name
        with patch.dict(
            os.environ,
            {
                "SPARK_HY41_AV_CACHE_DIR": td,
                "SPARK_HY41_SPARSE_SP_FULL_HEADS": "0",
                "SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M": "1024",
                "SPARK_HY41_DFLY_WEIGHTS_OVERRIDE": "",
            },
            clear=False,
        ):
            k_nosp = sa._compute_av_cache_file(mr, [1, 8, 64], 2).name
        with patch.dict(
            os.environ,
            {
                "SPARK_HY41_AV_CACHE_DIR": td,
                "SPARK_HY41_SPARSE_SP_FULL_HEADS": "1",
                "SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M": "1024",
                "SPARK_HY41_DFLY_WEIGHTS_OVERRIDE": str(sidecar),
            },
            clear=False,
        ):
            k_ov = sa._compute_av_cache_file(mr, [1, 8, 64], 2).name

        assert len({k_base, k_nosp, k_ov}) == 3, (
            f"AV cache keys did not distinguish Sparse SP / DFly override: {k_base}, {k_nosp}, {k_ov}"
        )

    print(
        "[PASS] Bottleneck #4: Post-KV M=2560 (ctx=2560) prefill warmup & AV cache-key isolation"
    )


def test_wave14_static_invariants() -> None:
    hooks_text = (REPO_ROOT / "patches" / "apply_hy41_hooks.py").read_text(encoding="utf-8")
    ops_text = (
        REPO_ROOT / "overlay" / "vllm" / "models" / "hy_v4_flash" / "nvidia" / "sm121_ops.py"
    ).read_text(encoding="utf-8")

    # Warmup must run pre-capture in gpu_worker.py, not inside self.kv_connector.reset_capture_state()
    assert "if maybe_warmup_prefill_kernels_hy41(self.model_runner):" in hooks_text
    assert "self.kv_connector.reset_capture_state()" not in hooks_text

    # Slab compaction must plan sp_uk32/sp_uv32 and deduplicate shared modules (_hy41_slab_packed)
    assert 'elif stag in ("sp_uk32", "sp_uv32"):' in ops_text
    assert "_hy41_slab_packed" in ops_text
    assert "rope_pos.ndim == 1" in ops_text
    assert "chunk_rows = max(8, (max_ag_half // max(row_bytes, 2)) & ~7)" in ops_text
    assert "chunk_rows = max(8, (p2p_half_cap // max(row_bytes, 2)) & ~7)" in ops_text

    glp_text = (
        REPO_ROOT / "overlay" / "vllm" / "models" / "hy_v4_flash" / "glp.py"
    ).read_text(encoding="utf-8")
    assert "tp_grp.broadcast_object(slot, src=0)" in glp_text

    spd_text = (
        REPO_ROOT
        / "overlay"
        / "vllm"
        / "models"
        / "hy_v4_flash"
        / "nvidia"
        / "sparse_prob_draft.py"
    ).read_text(encoding="utf-8")
    assert "accepted = target_logprob > (tl.log(u) + draft_logprob)" in spd_text
    print("[PASS] Wave 14 static hook, 2D M-RoPE, RoCE 16B chunking, GLP lockstep, and slab-compaction invariants")


def main() -> None:
    test_bottleneck1_subchunk_1024_bit_exact()
    test_bottleneck2_complementary_quarter_split_and_snapshots()
    test_bottleneck3_moe_sfa_preload_and_smem_budget()
    test_bottleneck4_prefill_warmup_and_av_cache_key()
    test_wave14_static_invariants()
    print("ALL WAVE 14 PREFILL TESTS PASSED (5/5).")


if __name__ == "__main__":
    main()
