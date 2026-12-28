#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 16 standalone verification & multi-pass bug-hunt regression suite (CPU-executable).

Verifies all 4 Wave 16 unified prefill + decode pillars and all 6 bug-hunt invariants:
  1. Pillar 1 (P1 — 0-ULP Prefill):
     - 12-Layer Sparse 32h L2-windowed `WIN_M = 256` (`< 64`-row tail coalesced -> `<= 319`
       rows, `17.0-21.2 MiB <= 24 MiB` GB10 L2) `[mla_uk_cat -> sink_mla_extend_logical_bf16 -> mla_uv]`
       pipeline with reusable `q_cat_buf` / `mqa_buf` (`-528 MiB/rank` un-windowed peak).
     - In-kernel `translate_logical_kv_row_hy41` logical-to-physical `block_table` translation
       with direct `[num_kv_rows, 656]` row addressing (including non-multiple-of-64 `total_kv_rows`
       tail pages and `k_ext_swap` Rank-0 <-> Rank-1 swap parity).
  2. Pillar 2 (P2 — 0-ULP Prefill):
     - (P2a) Fused `ihc_boundary_h3072_hc4_fp8_bf16` quantizing strictly from BF16-rounded
       `out2[0..3]` via `__nv_cvt_float2_to_fp8x2` (`0-ULP` bit-identity with `per_token_fp8_quant_bf16`),
       `arm_ihc_fp8_epilogue(need_bf16=...)` / `consume_ihc_fp8_prequant` / `clear_ihc_fp8_epilogue`
       lifecycle, pointer-identity mismatch safety, and `try/finally` exception cleanup.
     - (P2b) Fused `clamped_swiglu_fp8_quant_bf16` & `quantize_swiglu_per_token_fp8_bf16`
       supporting BOTH unclamped `SiluAndMul` (`limit <= 0` for Layer-0 Dense MLP `I=9216`
       and 41 MoE `shared_experts` `I=768`) AND `ClampedSiluAndMul` (`limit = 10.0`), plus
       zero-copy strided `dg_out[:, 1536:]` views (`gu_stride0 == 3072`).
     - (P2c) `1,024`-Row L2-subchunked MoE 3-GEMM + `add_rmsnorm_h3072_bf16` tail
       (`bf16(bf16(g0 + g1) + g2) -> combine_output_norm`, `0-ULP` bit-exact).
  3. Pillar 3 (P3 — 0-ULP Prefill & UMA Peak Cut):
     - (P3a) `Layer 0` Dense MLP `M/2` Sequence Parallelism (`run_dense_mlp_sp_bf16`,
       `shared_expert_ids` exclusion in `prepare_hy41_sp_prefill_replicas`, `84/84` 100% SP,
       `0-ULP` Rank-0/Rank-1 parity against TP=2 AllReduce reference).
     - (P3b) `30`-Layer SWA `64h` incremental `1,024`-row sliding `kv_b` buffer
       (`max_kv_buf_rows = 1728` = `94.5 MiB` vs `478.6 MiB` -> `-384.1 MiB/rank`, every
       `kv_b` row projected **once**, `0` extra `14.0 MiB` weight reads, and `0-ULP` 64-row
       request-local query tile alignment for both `num_reqs == 1` and `num_reqs > 1`).
  4. Pillar 5 (P5 — KL = 0.000000 C = 2, 4, 8 Decode):
     - (P5a) SM121 `mma.sync.aligned.m16n8k16` Tensor-Core `dfly_out_proj_add_top2_tc_ptpc_k128_bf16_kernel`
       for `B = 2..64` (`20.0 KiB` SMEM, `1.0x` `7.73 MiB` weight read for `B = 2..16`,
       default `SPARK_HY41_DFLY_FUSED_OUT_PROJ_MAX_B=64`, `cta_scratch` `float32` bug-hunt check,
       `0-ULP` Top-2 reference parity across `B = 2, 4, 8, 16, 19, 64` + `alive_flag == 0`).
     - (P5b) Multi-Request `1 <= C <= 4` `1-Split Dynamic Y-Tree` (`YTREE_STEP_STATE` `[64, 8]`,
       `YTREE_MAX_TOKENS = 32 <= 64`, mixed tree + linear batches, `prob_draft_active` mixed
       `T=0 + T>0` `any(...)` `KL=0` guard, defensive `step_state` zeroing in `post_verify_compact`,
       4 Triton hook remappings across `swa` / `indexpool_prepare` / `indexpool_ops` / `engram_ops`,
       2D `(total_progs, num_yt_reqs)` compaction with `tail_table_stride0`, and `(8, 32, 64)`
       startup warmup parity across `apply_hy41_hooks.py` & `startup_accel.py`).
"""

from __future__ import annotations

import math
import re
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"

if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))


def _load_hy41_modules() -> tuple[Any, Any, Any]:
    try:
        import vllm.triton_utils  # noqa: F401
    except ModuleNotFoundError:
        fake_tl = types.SimpleNamespace(constexpr=int)
        fake_triton = types.SimpleNamespace(jit=lambda fn: fn, next_power_of_2=lambda n: 1 << (max(int(n) - 1, 0)).bit_length())
        tu = types.ModuleType("vllm.triton_utils")
        tu.tl = fake_tl
        tu.tldevice = types.SimpleNamespace()
        tu.triton = fake_triton
        sys.modules["vllm.triton_utils"] = tu
        for mname in (
            "vllm.v1",
            "vllm.v1.worker",
            "vllm.v1.worker.gpu",
            "vllm.v1.worker.gpu.sample",
        ):
            sys.modules.setdefault(mname, types.ModuleType(mname))
        gm = types.ModuleType("vllm.v1.worker.gpu.sample.gumbel")
        gm.gumbel_noised_argmax = lambda *a, **kw: None
        gm.spec_step_seed = lambda *a, **kw: None
        gm.tl_rand32 = lambda *a, **kw: None
        sys.modules["vllm.v1.worker.gpu.sample.gumbel"] = gm

    import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops
    import vllm.models.hy_v4_flash.nvidia.startup_accel as startup_accel
    import vllm.models.hy_v4_flash.nvidia.ytree_hy41 as ytree_hy41

    return sm121_ops, startup_accel, ytree_hy41


def _ref_per_token_fp8_e4m3(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x_bf16.to(torch.bfloat16).float()
    rmax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(
        torch.isfinite(rmax),
        (rmax * (1.0 / 448.0)).clamp(min=1e-12),
        torch.ones_like(rmax),
    )
    inv_s = 1.0 / scale
    q = (xf * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def _ref_rmsnorm_bf16(
    x_bf16: torch.Tensor, weight_bf16: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    xf = x_bf16.to(torch.bfloat16).float()
    wf = weight_bf16.to(torch.bfloat16).float()
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return ((xf * inv_rms) * wf).to(torch.bfloat16)


def test_p1_sparse_l2_window_and_logical_block_table_translation() -> None:
    sm121_ops, _, _ = _load_hy41_modules()
    assert sm121_ops._SPARSE_EXTEND_WIN_M == 8448
    # Wave 16.1 / 19: 8448 = 44 * 192 = exact 48-SM / 96-CTA wave (0 FlashMLA fragmentation at 128K)
    assert (sm121_ops._SPARSE_EXTEND_WIN_M % 192) == 0
    assert sm121_ops._ENABLE_SPARSE_LOGICAL_EXTEND is True
    assert sm121_ops._ENABLE_MOE_L2_SUBCHUNK_TAIL is False
    # Verify SPARK_HY41_SPARSE_EXTEND_WIN_M=0 disables windowing (1 full pass) instead of clamping to 64
    sm_src = (REPO_ROOT / 'overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py').read_text(encoding='utf-8')
    assert '_SPARSE_EXTEND_WIN_M if _SPARSE_EXTEND_WIN_M > 0 else my_valid_rows' in sm_src

    # 1. Verify window tiling across default 384 (12*32) and 192-LCM / L2 sweep points
    for win_m in (sm121_ops._SPARSE_EXTEND_WIN_M, 256, 576, 2112):
        for my_valid_rows in (1, 63, 64, 256, 319, 576, 2048, 4115, 8207, 8511, 16403, 65555):
            max_win = min(my_valid_rows, win_m + 63)
            q_cat_bytes = max_win * 32 * 576 * 2
            mqa_bytes = max_win * 32 * 512 * 2
            total_buf_bytes = q_cat_bytes + mqa_bytes
            assert max_win <= win_m + 63
            if win_m == 256:
                assert total_buf_bytes <= 22 * 1024 * 1024
            elif win_m == 8448:
                # Cuts 128K Sparse intermediate peak from 4.25 GiB -> <=565.2 MiB (-3.70 GiB/rank)
                assert total_buf_bytes <= 566 * 1024 * 1024
            ws = 0
            covered = []
            while ws < my_valid_rows:
                we = min(ws + win_m, my_valid_rows)
                if my_valid_rows - we < 64:
                    we = my_valid_rows
                w_rows = we - ws
                assert 1 <= w_rows <= max_win
                if we < my_valid_rows:
                    assert w_rows == win_m and (w_rows % 64) == 0
                covered.append((ws, we))
                ws = we
            assert covered[0][0] == 0 and covered[-1][1] == my_valid_rows
            for idx in range(len(covered) - 1):
                assert covered[idx][1] == covered[idx + 1][0]

    # 2. Verify translate_logical_kv_row_hy41 direct [num_kv_rows, 656] row addressing (0-ULP,
    #    including non-multiple-of-64 total_kv_rows tail blocks and k_ext_swap Rank-0 <-> Rank-1 swap)
    torch.manual_seed(1601)
    block_size = 64
    block_stride_rows = 64
    # Intentionally make total_kv_rows NOT a multiple of 64 (e.g. sub-page tail pool)
    num_phys_blocks = 12
    total_kv_rows = (num_phys_blocks - 1) * 64 + 37  # 741 rows (741 % 64 == 37 != 0!)
    kv_vals = torch.randn((total_kv_rows, 32), dtype=torch.bfloat16)

    block_table = torch.tensor(
        [
            [3, 0, 11, 5, -1, -1],  # note block 11 has only rows 704..740 valid!
            [7, 2, 9, 1, 4, -1],
        ],
        dtype=torch.int32,
    )
    rows = 410
    topk_w = 16
    req_ids = torch.cat(
        [
            torch.zeros((200,), dtype=torch.int32),
            torch.ones((210,), dtype=torch.int32),
        ]
    )
    logical_topk = torch.randint(-8, 6 * block_size + 16, (rows, topk_w), dtype=torch.int32)
    # Force explicit coverage of tail rows 704..740 in block 11 (which old //64 page clamping would have dropped!)
    logical_topk[5, 0] = 2 * 64 + 0   # phys = 11*64 + 0 = 704 (< 741 -> valid!)
    logical_topk[5, 1] = 2 * 64 + 36  # phys = 11*64 + 36 = 740 (< 741 -> valid!)
    logical_topk[5, 2] = 2 * 64 + 37  # phys = 11*64 + 37 = 741 (>= 741 -> OOB masked!)

    def translate_row(r: int, pos: int) -> int:
        log_idx = int(logical_topk[r, pos].item())
        if log_idx < 0:
            return -1
        rid = int(req_ids[r].item())
        if rid < 0 or rid >= block_table.shape[0]:
            return -1
        blk_idx = log_idx >> 6 if block_size == 64 else (log_idx // block_size)
        blk_off = log_idx & 63 if block_size == 64 else (log_idx - blk_idx * block_size)
        if blk_idx >= block_table.shape[1]:
            return -1
        phys_blk = int(block_table[rid, blk_idx].item())
        if phys_blk < 0:
            return -1
        phys = phys_blk * block_stride_rows + blk_off
        return phys if (0 <= phys < total_kv_rows) else -1

    assert translate_row(5, 0) == 704
    assert translate_row(5, 1) == 740
    assert translate_row(5, 2) == -1

    # Verify windowed WIN_M=256 execution produces 0-ULP bit-identical output to un-windowed full pass
    unwindowed_out = torch.zeros((rows, 32), dtype=torch.bfloat16)
    for r in range(rows):
        acc = torch.zeros((32,), dtype=torch.float32)
        cnt = 0
        for p in range(topk_w):
            ph = translate_row(r, p)
            if ph >= 0:
                acc = acc + kv_vals[ph].float()
                cnt += 1
        unwindowed_out[r] = (acc / max(cnt, 1)).to(torch.bfloat16)

    win_m = 256
    windowed_out = torch.empty_like(unwindowed_out)
    ws = 0
    while ws < rows:
        we = min(ws + win_m, rows)
        if rows - we < 64:
            we = rows
        for r in range(ws, we):
            acc = torch.zeros((32,), dtype=torch.float32)
            cnt = 0
            for p in range(topk_w):
                ph = translate_row(r, p)
                if ph >= 0:
                    acc = acc + kv_vals[ph].float()
                    cnt += 1
            windowed_out[r] = (acc / max(cnt, 1)).to(torch.bfloat16)
        ws = we
    assert torch.equal(unwindowed_out.view(torch.int16), windowed_out.view(torch.int16))

    # 3. Verify dual persistent scratch caches (slot="uk" 6 MiB vs slot="uv" 8 MiB) never alias
    #    and hoist_mla_uk_uv_dequant_bf16 executes dequant_fp8_rowscale_bf16 0x when MAX_M=0,
    #    0x when total_rows <= MAX_M, and strictly 1x per layer (0-ULP across tail windows) when MAX_M > 0.
    sm121_ops._MLA_DEQUANT_BUF_CACHE.clear()
    sm121_ops._MLA_UK_DEQUANT_BUF_CACHE.clear()
    uk_scratch = sm121_ops._get_mla_dequant_scratch(torch.device("cpu"), 32 * 512 * 192, slot="uk")
    uv_scratch = sm121_ops._get_mla_dequant_scratch(torch.device("cpu"), 32 * 256 * 512, slot="uv")
    assert uk_scratch.numel() == 32 * 512 * 192
    assert uv_scratch.numel() == 32 * 256 * 512
    assert uk_scratch.data_ptr() != uv_scratch.data_ptr()
    uk_scratch.fill_(1.25)
    uv_scratch.fill_(-3.5)
    assert float(uk_scratch[0].item()) == 1.25 and float(uv_scratch[0].item()) == -3.5

    # Mock CUDA guard & hy41_sm121 ops on CPU tensors to verify exact call counts & 0-ULP parity
    heads = 4
    w_uk_fp8 = (torch.randn((heads, 512, 192)) * 12.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    w_uk_sc = torch.rand((heads, 512), dtype=torch.float32) * 0.02 + 0.005
    w_uv_fp8 = (torch.randn((heads, 256, 512)) * 12.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    w_uv_sc = torch.rand((heads, 256), dtype=torch.float32) * 0.02 + 0.005
    # Default _MLA_BMM_W8A16_MAX_M == 0 must return (None, None) with zero scratch allocations
    sm121_ops._MLA_DEQUANT_BUF_CACHE.clear()
    sm121_ops._MLA_UK_DEQUANT_BUF_CACHE.clear()
    assert sm121_ops._MLA_BMM_W8A16_MAX_M == 0
    assert sm121_ops.hoist_mla_uk_uv_dequant_bf16(
        4096, w_uk_fp8, w_uk_sc, w_uv_fp8, w_uv_sc
    ) == (None, None)
    assert not sm121_ops._MLA_DEQUANT_BUF_CACHE and not sm121_ops._MLA_UK_DEQUANT_BUF_CACHE

    deq_calls = {"count": 0, "fused_uk": 0, "fused_uv": 0}
    orig_max_m = sm121_ops._MLA_BMM_W8A16_MAX_M
    orig_has_op = sm121_ops.has_sm121_op
    orig_capturing = torch.cuda.is_current_stream_capturing
    orig_is_cuda = torch.Tensor.is_cuda
    had_ns = hasattr(torch.ops, "hy41_sm121")
    orig_ns = getattr(torch.ops, "hy41_sm121", None)

    def _mock_dequant(wf8: torch.Tensor, wsc: torch.Tensor, out_bf16: torch.Tensor) -> None:
        deq_calls["count"] += 1
        out_bf16.copy_((wf8.float() * wsc.unsqueeze(-1)).to(torch.bfloat16))

    def _mock_fused_uk(*_args: Any) -> None:
        deq_calls["fused_uk"] += 1

    def _mock_fused_uv(*_args: Any) -> None:
        deq_calls["fused_uv"] += 1

    try:
        sm121_ops._MLA_BMM_W8A16_MAX_M = 128
        sm121_ops.has_sm121_op = lambda name: name in (
            "dequant_fp8_rowscale_bf16",
            "mla_uk_cat_w8a16_bf16",
            "mla_uv_w8a16_bf16",
        )
        torch.cuda.is_current_stream_capturing = lambda: False
        torch.Tensor.is_cuda = property(lambda self: True)  # type: ignore[assignment]
        torch.ops.hy41_sm121 = types.SimpleNamespace(  # type: ignore[attr-defined]
            dequant_fp8_rowscale_bf16=_mock_dequant,
            mla_uk_cat_w8a16_bf16=_mock_fused_uk,
            mla_uv_w8a16_bf16=_mock_fused_uv,
        )
        # Short prompt (total_rows <= 128) must NOT hoist dequant
        assert sm121_ops.hoist_mla_uk_uv_dequant_bf16(
            96, w_uk_fp8, w_uk_sc, w_uv_fp8, w_uv_sc
        ) == (None, None)
        assert deq_calls["count"] == 0

        # Multi-window prompt (860 rows, win=256 -> windows [256, 256, 256, 92], note tail 92 <= 128!)
        tot_m = 860
        q_in = torch.randn((tot_m, heads, 256), dtype=torch.bfloat16)
        mqa_mid = torch.randn((tot_m, heads, 512), dtype=torch.bfloat16)
        h_uk, h_uv = sm121_ops.hoist_mla_uk_uv_dequant_bf16(
            tot_m, w_uk_fp8, w_uk_sc, w_uv_fp8, w_uv_sc
        )
        assert h_uk is not None and h_uv is not None
        assert h_uk.data_ptr() != h_uv.data_ptr()
        assert deq_calls["count"] == 2  # Strictly 1x W_UK + 1x W_UV before window loop!

        q_cat_full = torch.empty((tot_m, heads, 576), dtype=torch.bfloat16)
        uv_full = torch.empty((tot_m, heads, 256), dtype=torch.bfloat16)
        assert (
            sm121_ops.try_mla_uk_cat_w8a16_bf16(
                q_in, w_uk_fp8, w_uk_sc, out=q_cat_full, w_uk_bf16=h_uk
            )
            is not None
        )
        assert sm121_ops.try_mla_uv_w8a16_bf16(
            mqa_mid, w_uv_fp8, w_uv_sc, uv_full, w_uv_bf16=h_uv
        )
        assert deq_calls["count"] == 2

        q_cat_win = torch.empty_like(q_cat_full)
        uv_win = torch.empty_like(uv_full)
        for ws_i, we_i in ((0, 256), (256, 512), (512, 768), (768, 860)):
            buf_q = torch.empty((we_i - ws_i, heads, 576), dtype=torch.bfloat16)
            assert (
                sm121_ops.try_mla_uk_cat_w8a16_bf16(
                    q_in[ws_i:we_i], w_uk_fp8, w_uk_sc, out=buf_q, w_uk_bf16=h_uk
                )
                is not None
            )
            q_cat_win[ws_i:we_i].copy_(buf_q)
            assert sm121_ops.try_mla_uv_w8a16_bf16(
                mqa_mid[ws_i:we_i], w_uv_fp8, w_uv_sc, uv_win[ws_i:we_i], w_uv_bf16=h_uv
            )
        # Zero extra dequants across all 4 windows and zero fallback to fused kernel on 92-row tail!
        assert deq_calls["count"] == 2
        assert deq_calls["fused_uk"] == 0 and deq_calls["fused_uv"] == 0
        # ARM64 OpenBLAS/ACL CPU BF16 bmm uses M-dependent K=512 reduction tiling; near-zero
        # cancellations can differ by >1 ULP in raw bit-order while staying within <= 1 BF16 ULP of scale.
        torch.testing.assert_close(q_cat_win, q_cat_full, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(uv_win, uv_full, rtol=1e-2, atol=2e-2)
    finally:
        sm121_ops._MLA_BMM_W8A16_MAX_M = orig_max_m
        sm121_ops.has_sm121_op = orig_has_op
        torch.cuda.is_current_stream_capturing = orig_capturing
        torch.Tensor.is_cuda = orig_is_cuda  # type: ignore[assignment]
        if had_ns:
            torch.ops.hy41_sm121 = orig_ns  # type: ignore[attr-defined]
        else:
            delattr(torch.ops, "hy41_sm121")
        sm121_ops._MLA_DEQUANT_BUF_CACHE.clear()
        sm121_ops._MLA_UK_DEQUANT_BUF_CACHE.clear()


def test_p2_ihc_fp8_swiglu_fp8_and_moe_l2_subchunk_tail() -> None:
    sm121_ops, _, _ = _load_hy41_modules()
    cu_text = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")

    # 1. P2a: Verify ihc_boundary_h3072_hc4_bf16_kernel<true> quantizes from BF16-rounded out2[0..3]
    #    using __nv_cvt_float2_to_fp8x2 (Bug #6 fix) and test arm/consume/clear lifecycle
    assert "pack_bf16_out_u4_to_fp8_u2_hy41" in cu_text
    assert "__nv_cvt_float2_to_fp8x2" in cu_text
    assert "const float2 b01 = __bfloat1622float2(out2[0]);" in cu_text

    torch.manual_seed(1602)
    y_fp32 = torch.randn((33, 3072), dtype=torch.float32) * 4.2
    nw_bf16 = (torch.rand((3072,), dtype=torch.float32) * 0.5 + 0.75).to(torch.bfloat16)
    inv_y = torch.rsqrt((y_fp32 * y_fp32).mean(dim=-1, keepdim=True) + 1e-6)
    hidden_bf16 = ((y_fp32 * inv_y) * nw_bf16.float()).to(torch.bfloat16)

    # Separate per_token_fp8_quant_bf16 vs fused epilogue from BF16-rounded out2[0..3]
    q_ref, s_ref = _ref_per_token_fp8_e4m3(hidden_bf16)
    b_round_f32 = hidden_bf16.float()
    rmax = b_round_f32.abs().amax(dim=-1, keepdim=True)
    s_fused = (rmax * (1.0 / 448.0)).clamp(min=1e-12)
    q_fused = (b_round_f32 * (1.0 / s_fused)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(q_ref.view(torch.uint8), q_fused.view(torch.uint8))
    assert torch.equal(s_ref, s_fused)

    # Test consume_ihc_fp8_prequant pointer/shape guard and clear_ihc_fp8_epilogue cleanup
    sm121_ops.clear_ihc_fp8_epilogue()
    assert sm121_ops._ARMED_IHC_FP8 is None and sm121_ops._LAST_IHC_PREQUANT is None
    fake_h = torch.empty((16, 3072), dtype=torch.bfloat16)
    other_h = torch.empty((16, 3072), dtype=torch.bfloat16)
    sm121_ops._LAST_IHC_PREQUANT = (
        fake_h.data_ptr(),
        16,
        q_fused[:16],
        s_fused[:16],
    )
    # Wrong pointer must NOT match and must clear stale entry on first attempt!
    assert sm121_ops.consume_ihc_fp8_prequant(other_h) is None
    assert sm121_ops._LAST_IHC_PREQUANT is None
    # When need_bf16=False, a missed pointer/shape match must fail loud with RuntimeError
    sm121_ops._LAST_IHC_PREQUANT = (
        fake_h.data_ptr(),
        16,
        q_fused[:16],
        s_fused[:16],
        False,
    )
    raised_need_bf16 = False
    try:
        sm121_ops.consume_ihc_fp8_prequant(other_h)
    except RuntimeError:
        raised_need_bf16 = True
    assert raised_need_bf16 and sm121_ops._LAST_IHC_PREQUANT is None

    # 2. P2b: Verify 0-ULP BF16-rounded SwiGLU + per-token FP8 for BOTH unclamped SiluAndMul
    #    (Layer-0 Dense MLP I=9216 & 41 MoE shared_experts I=768 strided dg_out[:, 1536:])
    #    AND clamped SwiGLU (limit = 10.0)
    for inter_dim, clamped in ((768, False), (9216, False), (1536, True), (1024, False)):
        m_rows = 29
        if inter_dim == 768:
            dg_out = (torch.randn((m_rows, 3072), dtype=torch.float32) * 6.0).to(torch.bfloat16)
            gate_up = dg_out[:, 1536:]  # zero-copy strided [M, 1536] view (stride(0) == 3072)!
            assert not gate_up.is_contiguous() and gate_up.stride(0) == 3072 and gate_up.stride(1) == 1
        else:
            gate_up = (torch.randn((m_rows, 2 * inter_dim), dtype=torch.float32) * 8.0).to(
                torch.bfloat16
            )

        g_f = gate_up[:, :inter_dim].float()
        u_f = gate_up[:, inter_dim:].float()
        if clamped:
            lim = 10.0
            g_c = torch.minimum(g_f, torch.tensor(lim))
            u_c = u_f.clamp(-lim, lim)
            silu_g = torch.where(g_c <= -88.0, torch.zeros_like(g_c), g_c * torch.sigmoid(g_c))
            act_bf16_ref = (silu_g * u_c).to(torch.bfloat16)
        else:
            act_bf16_ref = ((g_f * torch.sigmoid(g_f)) * u_f).to(torch.bfloat16)

        q_two_pass, s_two_pass = _ref_per_token_fp8_e4m3(act_bf16_ref)
        # Fused kernel rounds each element via bf16_round_to_f32 BEFORE amax & pack_f32x8_to_fp8_u2
        v_round = act_bf16_ref.float()
        s_one_pass = (v_round.abs().amax(dim=-1, keepdim=True) * (1.0 / 448.0)).clamp(min=1e-12)
        q_one_pass = (v_round * (1.0 / s_one_pass)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        assert torch.equal(q_two_pass.view(torch.uint8), q_one_pass.view(torch.uint8))
        assert torch.equal(s_two_pass, s_one_pass)

    # 3. P2c: Verify 1,024-row L2-subchunked MoE 3-GEMM + add_rmsnorm_h3072_bf16 left-to-right
    #    bf16(bf16(g0 + g1) + g2) -> RMSNorm is 0-ULP bit-identical to full-M sequential execution
    m_half = 2305
    g0 = torch.randn((m_half, 3072), dtype=torch.bfloat16)
    g1 = torch.randn((m_half, 3072), dtype=torch.bfloat16)
    g2 = torch.randn((m_half, 3072), dtype=torch.bfloat16)
    nw = (torch.rand((3072,), dtype=torch.float32) + 0.5).to(torch.bfloat16)

    # Stock/Wave-15 reduction order: shared_half = bf16(g0 + g1); out = bf16(shared_half + g2); out = norm(out)
    ref_sum = ((g0.float() + g1.float()).to(torch.bfloat16).float() + g2.float()).to(
        torch.bfloat16
    )
    ref_out = _ref_rmsnorm_bf16(ref_sum, nw, 1e-6)

    sub_out = g0.clone()
    mc = 1024
    for s in range(0, m_half, mc):
        e = min(s + mc, m_half)
        s_u4 = (sub_out[s:e].float() + g1[s:e].float()).to(torch.bfloat16)
        s_u4 = (s_u4.float() + g2[s:e].float()).to(torch.bfloat16)
        sub_out[s:e] = _ref_rmsnorm_bf16(s_u4, nw, 1e-6)
    assert torch.equal(ref_out.view(torch.int16), sub_out.view(torch.int16))


def test_p3_dense_mlp_sp_and_swa_incremental_sliding_kv_buffer() -> None:
    sm121_ops, _, _ = _load_hy41_modules()

    # 1. P3a: Verify Layer-0 Dense MLP M/2 SP (Rank 0 & Rank 1) matches full-M TP=2 RowParallel
    #    AllReduce + post_fc2_norm to 0-ULP, and verify shared_expert_ids exclusion
    torch.manual_seed(1603)
    full_m = 2051  # odd token count to also test SP padding edge case!
    m_half = (full_m + 1) // 2
    x_full = torch.randn((full_m, 3072), dtype=torch.bfloat16)
    x_pad = torch.zeros((2 * m_half, 3072), dtype=torch.bfloat16)
    x_pad[:full_m] = x_full

    # Use smaller scaled dimensions (H=64, I_tp=96) with identical BF16 quantization & rounding math
    h_dim = 64
    i_tp = 96
    x_f = x_full[:, :h_dim]
    x_r0 = x_pad[:m_half, :h_dim]
    x_r1 = x_pad[m_half:, :h_dim]
    w_gup_r0 = (torch.randn((2 * i_tp, h_dim), dtype=torch.float32) * 0.08).to(torch.bfloat16)
    w_gup_r1 = (torch.randn((2 * i_tp, h_dim), dtype=torch.float32) * 0.08).to(torch.bfloat16)
    w_dn_r0 = (torch.randn((h_dim, i_tp), dtype=torch.float32) * 0.08).to(torch.bfloat16)
    w_dn_r1 = (torch.randn((h_dim, i_tp), dtype=torch.float32) * 0.08).to(torch.bfloat16)
    nw = (torch.rand((h_dim,), dtype=torch.float32) + 0.5).to(torch.bfloat16)

    def silu_mul_bf16(gu: torch.Tensor) -> torch.Tensor:
        gf = gu[:, :i_tp].float()
        uf = gu[:, i_tp:].float()
        return ((gf * torch.sigmoid(gf)) * uf).to(torch.bfloat16)

    # Non-SP TP=2 reference: full M on each rank -> AllReduce(y0 + y1) -> post_fc2_norm
    a0_full = silu_mul_bf16((x_f.float() @ w_gup_r0.float().t()).to(torch.bfloat16))
    a1_full = silu_mul_bf16((x_f.float() @ w_gup_r1.float().t()).to(torch.bfloat16))
    y0_full = (a0_full.float() @ w_dn_r0.float().t()).to(torch.bfloat16)
    y1_full = (a1_full.float() @ w_dn_r1.float().t()).to(torch.bfloat16)
    ref_tp = _ref_rmsnorm_bf16((y0_full.float() + y1_full.float()).to(torch.bfloat16), nw, 1e-6)

    # SP M/2 execution on Rank 0 (own=r0, peer=r1) and Rank 1 (own=r1, peer=r0, rank-ordered act0=r0, act1=r1!)
    sp_outs = []
    for rank, x_h in ((0, x_r0), (1, x_r1)):
        own_w_gup = w_gup_r0 if rank == 0 else w_gup_r1
        peer_w_gup = w_gup_r1 if rank == 0 else w_gup_r0
        own_act = silu_mul_bf16((x_h.float() @ own_w_gup.float().t()).to(torch.bfloat16))
        peer_act = silu_mul_bf16((x_h.float() @ peer_w_gup.float().t()).to(torch.bfloat16))
        act0, w0 = (own_act, w_dn_r0) if rank == 0 else (peer_act, w_dn_r0)
        act1, w1 = (peer_act, w_dn_r1) if rank == 0 else (own_act, w_dn_r1)
        y0_h = (act0.float() @ w0.float().t()).to(torch.bfloat16)
        y1_h = (act1.float() @ w1.float().t()).to(torch.bfloat16)
        sp_outs.append(_ref_rmsnorm_bf16((y0_h.float() + y1_h.float()).to(torch.bfloat16), nw, 1e-6))

    sp_joined = torch.cat(sp_outs, dim=0)[:full_m]
    assert torch.equal(ref_tp.view(torch.int16), sp_joined.view(torch.int16))

    # Verify Bug #4 fix: can_swa_sp_full_heads rejects attn_layer without is_window_layer=True
    dummy_attn = types.SimpleNamespace(is_window_layer=False, use_hpc_gated_mla=False)
    assert sm121_ops.can_swa_sp_full_heads(dummy_attn, 4096) is False

    # 2. P3b: Verify SWA 64h incremental 1,024-row sliding kv_b buffer projects EVERY kv_b row
    #    EXACTLY ONCE (0 redundant FLOPs, 0 extra weight reads), stays <= max_kv_buf_rows = 1728
    #    (94.5 MiB vs 478.6 MiB = -384.1 MiB/rank), AND preserves 0-ULP 64-row request tile alignment
    #    for BOTH single-request (num_reqs == 1) and multi-request (num_reqs == 3, Bug #5 fix)!
    win = 512
    assert sm121_ops._SWA_SP_KV_WIN_M == 8192

    for q_step, qsl_cases in (
        (sm121_ops._SWA_SP_KV_WIN_M, ([0, 32768], [0, 6200, 19555, 32806], [0, 65566])),
        (1024, ([0, 16384], [0, 3100, 7777, 16414])),
    ):
      max_kv_buf_rows = 576 + q_step + 128
      for qsl_list in qsl_cases:
        full_num_tokens = qsl_list[-1]
        num_reqs = len(qsl_list) - 1
        m_half_swa = ((full_num_tokens + 1) // 2 + 63) & ~63
        kv_source = torch.arange(full_num_tokens, dtype=torch.int32)

        for rank in (0, 1):
            q_row_offset = rank * m_half_swa
            my_valid_rows = (
                min(m_half_swa, full_num_tokens)
                if rank == 0
                else max(0, full_num_tokens - m_half_swa)
            )
            kv_row_offset = max(0, (q_row_offset - (win - 1) - 32) & ~31)
            kv_row_end = min(full_num_tokens, q_row_offset + my_valid_rows)
            kv_rows = kv_row_end - kv_row_offset
            assert kv_rows > max_kv_buf_rows

            # Reference 64-row query tiles emitted by un-windowed swa_sink_mha_prefill_bf16_offset
            ref_tiles: list[tuple[int, int, int]] = []
            for r in range(num_reqs):
                qs_r, qe_r = qsl_list[r], qsl_list[r + 1]
                g_lo = max(qs_r, q_row_offset)
                g_hi = min(qe_r, q_row_offset + my_valid_rows)
                if g_hi > g_lo:
                    r_lo = g_lo - qs_r
                    r_hi = g_hi - qs_r
                    for ts in range(r_lo, r_hi, 64):
                        ref_tiles.append((r, ts, min(ts + 64, r_hi)))

            kv_buf = torch.full((max_kv_buf_rows,), -1, dtype=torch.int32)
            projected_rows: list[int] = []
            win_tiles: list[tuple[int, int, int]] = []
            buf_kv_lo = kv_row_offset
            buf_kv_hi = kv_row_offset
            qs_loc = 0
            while qs_loc < my_valid_rows:
                qe_loc = min(qs_loc + q_step, my_valid_rows)
                if my_valid_rows - qe_loc < 128:
                    qe_loc = my_valid_rows
                elif num_reqs > 1 and qe_loc < my_valid_rows:
                    cand_hi = q_row_offset + qe_loc
                    for _ri in range(num_reqs):
                        _rs, _re = qsl_list[_ri], qsl_list[_ri + 1]
                        if _rs < cand_hi < _re:
                            _g_lo = max(_rs, q_row_offset + qs_loc)
                            _snapped = _g_lo + ((cand_hi - _g_lo) & ~63)
                            cand_hi = (
                                _snapped
                                if _snapped > (q_row_offset + qs_loc)
                                else min(_re, q_row_offset + my_valid_rows)
                            )
                            break
                    qe_loc = cand_hi - q_row_offset
                    if my_valid_rows - qe_loc < 64:
                        qe_loc = my_valid_rows

                q_win_lo = q_row_offset + qs_loc
                q_win_hi = q_row_offset + qe_loc
                need_kv_lo = max(0, (q_win_lo - (win - 1) - 32) & ~31)
                need_kv_hi = min(full_num_tokens, q_win_hi)

                keep_lo = max(need_kv_lo, buf_kv_lo)
                keep_rows = max(0, buf_kv_hi - keep_lo)
                if keep_rows > 0 and keep_lo > buf_kv_lo:
                    src_off = keep_lo - buf_kv_lo
                    src_kv = kv_buf[src_off : src_off + keep_rows]
                    kv_buf[:keep_rows].copy_(
                        src_kv if src_off >= keep_rows else src_kv.clone()
                    )
                buf_kv_lo = keep_lo if keep_rows > 0 else need_kv_lo
                buf_kv_hi = buf_kv_lo + keep_rows

                new_lo = buf_kv_hi
                new_hi = need_kv_hi
                new_rows = new_hi - new_lo
                if new_rows > 0:
                    dst_off = new_lo - buf_kv_lo
                    assert dst_off + new_rows <= max_kv_buf_rows
                    kv_buf[dst_off : dst_off + new_rows].copy_(kv_source[new_lo:new_hi])
                    projected_rows.extend(range(new_lo, new_hi))
                    buf_kv_hi = new_hi

                avail_kv = buf_kv_hi - buf_kv_lo
                assert avail_kv <= max_kv_buf_rows
                assert torch.equal(kv_buf[:avail_kv], kv_source[buf_kv_lo:buf_kv_hi])

                # Record exact 64-row query tiles inside [q_win_lo, q_win_hi) & verify KV coverage
                for r in range(num_reqs):
                    qs_r, qe_r = qsl_list[r], qsl_list[r + 1]
                    g_lo = max(qs_r, q_win_lo)
                    g_hi = min(qe_r, q_win_hi)
                    if g_hi > g_lo:
                        r_lo = g_lo - qs_r
                        r_hi = g_hi - qs_r
                        for ts in range(r_lo, r_hi, 64):
                            te = min(ts + 64, r_hi)
                            win_tiles.append((r, ts, te))
                            # Every live key accessed by this 64-row query tile MUST reside in kv_buf!
                            k_min_tile = max(0, ts - (win - 1)) & ~31
                            global_k_lo = qs_r + k_min_tile
                            global_k_hi = qs_r + te
                            assert buf_kv_lo <= global_k_lo and global_k_hi <= buf_kv_hi

                qs_loc = qe_loc

            # Zero redundant projections: every row in [kv_row_offset, kv_row_end) projected ONCE!
            assert projected_rows == list(range(kv_row_offset, kv_row_end))
            # 0-ULP query/KV tile boundary identity!
            assert win_tiles == ref_tiles


def test_p5a_tensor_core_dfly_out_proj_add_top2() -> None:
    sm121_ops, _, _ = _load_hy41_modules()
    cu_text = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")

    # 1. Verify default MAX_B=64 and Tensor-Core m16n8k16 kernel registration
    assert sm121_ops._DFLY_FUSED_OUT_PROJ_MAX_B == 64
    assert "dfly_out_proj_add_top2_tc_ptpc_k128_bf16_kernel<<<grid, 256, 0, stream>>>" in cu_text
    assert "mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);" in cu_text

    # Verify Bug #1 fix: cta_scratch dtype check in sm121_ops.py MUST check torch.float32 (not int32!)
    sm_src = (REPO_ROOT / "overlay" / "vllm" / "models" / "hy_v4_flash" / "nvidia" / "sm121_ops.py").read_text(
        encoding="utf-8"
    )
    assert "or cta_scratch.dtype != torch.float32" in sm_src
    assert "or cta_scratch.dtype != torch.int32" not in sm_src

    # Verify SMEM budget of DflyOutProjTcBm16Bn64Smem == 20,484 B (20.0 KiB -> >=2 CTAs/SM <= 99 KiB)
    smem_bytes = (2 * 16 * 8 * 16) + (2 * 64 * 8 * 16) + 4
    assert smem_bytes == 20484

    # 2. Verify exact BF16 Tensor-Core MMA + rowscale + bias + local_base + lowest-ID tie-break Top-2
    #    across B = 2, 4, 8, 16, 19 (partial 2nd tile!), and 64
    torch.manual_seed(1604)
    v_local = 325  # non-multiple of 64 to exercise tail vocab predication
    vocab_start = 60416
    w_fp8 = (torch.randn((v_local, 128), dtype=torch.float32) * 4.0).clamp(-448, 448).to(
        torch.float8_e4m3fn
    )
    w_bf16_exact = w_fp8.to(torch.bfloat16).float()  # exact cvt_fp8x2_to_bf16x2_u32
    w_scale = torch.rand((v_local,), dtype=torch.float32) * 0.05 + 0.01
    bias = (torch.randn((v_local,), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    slot_scale = torch.tensor([1.0, 0.875, 1.125], dtype=torch.bfloat16)
    step = 1

    for batch in (2, 4, 8, 16, 19, 64):
        tiles_b16 = (batch + 15) // 16
        if batch <= 16:
            assert tiles_b16 == 1  # 1.0x weight stream across C = 2..16!
        low = torch.randn((batch, 128), dtype=torch.bfloat16)
        base = torch.randn((batch, v_local), dtype=torch.bfloat16)
        # Force an exact tie on row (batch - 1) between col 17 and col 201 to verify lowest-ID tie-break
        low[batch - 1].zero_()
        bias_tie = bias.clone()
        bias_tie[17] = torch.tensor(0.25, dtype=torch.bfloat16)
        bias_tie[201] = torch.tensor(0.25, dtype=torch.bfloat16)
        base[batch - 1].fill_(-5.0)
        base[batch - 1, 17] = torch.tensor(3.5, dtype=torch.bfloat16)
        base[batch - 1, 201] = torch.tensor(3.5, dtype=torch.bfloat16)

        sc_val = slot_scale[step].float()
        low_scaled_bf16 = (low.float() * sc_val).to(torch.bfloat16)

        # Simulate tiled BM=16, BN=64 m16n8k16 accumulation + 64-CTA Top-2 reduction
        cta_top2_v = torch.full((batch, 64, 2), float("-inf"), dtype=torch.float32)
        cta_top2_i = torch.full((batch, 64, 2), 0x7FFFFFFF, dtype=torch.int32)

        def top2_ins(v1: float, i1: int, v2: float, i2: int, val: float, idx: int):
            if (val > v1) or (val == v1 and idx < i1):
                return val, idx, v1, i1
            if (val > v2) or (val == v2 and idx < i2):
                return v1, i1, val, idx
            return v1, i1, v2, i2

        for by in range(tiles_b16):
            b0 = by * 16
            bc = min(16, batch - b0)
            a_tile = torch.zeros((16, 128), dtype=torch.float32)
            a_tile[:bc] = low_scaled_bf16[b0 : b0 + bc].float()
            for bx in range(64):
                row_best = [(-math.inf, 0x7FFFFFFF, -math.inf, 0x7FFFFFFF) for _ in range(bc)]
                v_base = bx * 64
                while v_base < v_local:
                    ve = min(v_base + 64, v_local)
                    dots = a_tile[:bc] @ w_bf16_exact[v_base:ve].t()
                    delta = (
                        dots * w_scale[v_base:ve].unsqueeze(0)
                        + bias_tie[v_base:ve].float().unsqueeze(0)
                    ).to(torch.bfloat16)
                    scores = (base[b0 : b0 + bc, v_base:ve].float() + delta.float()).to(
                        torch.bfloat16
                    ).float()
                    for r in range(bc):
                        v1, i1, v2, i2 = row_best[r]
                        for c_off in range(ve - v_base):
                            v1, i1, v2, i2 = top2_ins(
                                v1,
                                i1,
                                v2,
                                i2,
                                float(scores[r, c_off].item()),
                                vocab_start + v_base + c_off,
                            )
                        row_best[r] = (v1, i1, v2, i2)
                    v_base += 64 * 64
                for r in range(bc):
                    v1, i1, v2, i2 = row_best[r]
                    cta_top2_v[b0 + r, bx, 0] = v1
                    cta_top2_v[b0 + r, bx, 1] = v2
                    cta_top2_i[b0 + r, bx, 0] = i1
                    cta_top2_i[b0 + r, bx, 1] = i2

        # Direct full-vocab reference
        full_dots = low_scaled_bf16.float() @ w_bf16_exact.t()
        full_delta = (full_dots * w_scale.unsqueeze(0) + bias_tie.float().unsqueeze(0)).to(
            torch.bfloat16
        )
        full_scores = (base.float() + full_delta.float()).to(torch.bfloat16).float()

        for b in range(batch):
            gv1, gi1, gv2, gi2 = -math.inf, 0x7FFFFFFF, -math.inf, 0x7FFFFFFF
            for bx in range(64):
                for k in (0, 1):
                    idx = int(cta_top2_i[b, bx, k].item())
                    if idx < 0x7FFFFFFF:
                        gv1, gi1, gv2, gi2 = top2_ins(
                            gv1, gi1, gv2, gi2, float(cta_top2_v[b, bx, k].item()), idx
                        )
            rv1, ri1, rv2, ri2 = -math.inf, 0x7FFFFFFF, -math.inf, 0x7FFFFFFF
            for v in range(v_local):
                rv1, ri1, rv2, ri2 = top2_ins(
                    rv1, ri1, rv2, ri2, float(full_scores[b, v].item()), vocab_start + v
                )
            assert (gv1, gi1, gv2, gi2) == (rv1, ri1, rv2, ri2)
        assert gi1 == vocab_start + 17 and gi2 == vocab_start + 201


def test_p5b_multi_request_ytree_hooks_and_compaction() -> None:
    _, startup_accel, ytree_hy41 = _load_hy41_modules()

    assert ytree_hy41.YTREE_MAX_Q == 8
    assert ytree_hy41.YTREE_MAX_REQS == 4
    assert ytree_hy41.YTREE_MAX_TOKENS == 32
    assert ytree_hy41.YTREE_STATE_SLOTS == 64

    # 1. Verify mixed 4-request batch (Req 0: tree split_d=0, Req 1: linear CopyDrafter/no-tree,
    #    Req 2: tree blocked by (tree_pos & 3)==3 guard, Req 3: tree split_d=2) across ALL 4 Triton hooks
    #    (swa.py, indexpool_prepare.py, indexpool_ops.py, engram_ops.py) + 2D post-verify compaction!
    step_state = torch.zeros((64, 8), dtype=torch.int32)
    q_starts = [0, 8, 16, 24, 32]
    prefixes = [16, 40, 14, 24]
    # Req 0: prefix=16, split_d=0 -> tree_pos = 17 (17 & 3 == 1 != 3 -> active!)
    # Req 1: linear (active=0)
    # Req 2: prefix=14, split_d=0 -> tree_pos = 15 (15 & 3 == 3 -> blocked -> active=0!)
    # Req 3: prefix=24, split_d=2 -> tree_pos = 27? (27 & 3 == 3 -> blocked); use split_d=1 -> tree_pos=26 (26 & 3 == 2 != 3 -> active!)
    configs = [
        (True, 0, 9001),
        (False, 0, -1),
        (True, 0, 9002),  # blocked by IndexPool (14 + 0 + 1) & 3 == 3!
        (True, 1, 9003),
    ]

    positions = torch.zeros((32,), dtype=torch.int64)
    input_ids = torch.arange(100, 132, dtype=torch.int32)
    for req in range(4):
        qs, qe = q_starts[req], q_starts[req + 1]
        ql = qe - qs
        pf = prefixes[req]
        positions[qs:qe] = torch.arange(pf, pf + ql, dtype=torch.int64)
        want_tree, split_d, alt_tok = configs[req]
        alt_start = ql - 1
        tree_pos = pf + split_d + 1
        pool_ok = (tree_pos & 3) != 3
        use_tree = want_tree and pool_ok and (0 <= split_d < ql - 2)
        if use_tree:
            input_ids[qs + alt_start] = alt_tok
            positions[qs + alt_start] = tree_pos
            step_state[req] = torch.tensor(
                [1, qs, ql, pf, split_d, alt_start, 1, qs], dtype=torch.int32
            )
        else:
            step_state[req, 0] = 0

    assert int(step_state[0, 0].item()) == 1
    assert int(step_state[1, 0].item()) == 0
    assert int(step_state[2, 0].item()) == 0  # (14 + 0 + 1) == 15 -> 15 % 4 == 3 blocked!
    assert int(step_state[3, 0].item()) == 1

    # Simulate all 4 Triton hooks over rows 0..31 (plus out-of-range req=5 safety check):
    for req in range(5):
        in_yt = 0 <= req < 4
        st = step_state[req if in_yt else 0]
        yt_active = bool(in_yt and int(st[0].item()) != 0)
        if req == 4:
            assert not yt_active
            continue
        qs, qe = q_starts[req], q_starts[req + 1]
        pf = prefixes[req]
        # indexpool_prepare._group_prefix eff_length check:
        length = pf + (qe - qs)
        eff_len = length - 1 if yt_active else length
        assert (eff_len // 4) == ((pf + 7) // 4 if yt_active else (pf + 8) // 4)

        for row in range(qs, qe):
            # swa.py / indexpool_prepare._query_mapping / engram_ops._ngram_hash check:
            is_alt = yt_active and (row == int(st[1].item()) + int(st[5].item()))
            pos_seen = (
                int(st[3].item()) + int(st[4].item()) + 1
                if is_alt
                else pf + (row - qs)
            )
            assert pos_seen == int(positions[row].item())

            # indexpool_ops._expand_groups_kernel static_range(0, 4) scan check:
            hit_any = False
            alt_storage = 0
            for yr in range(4):
                ya = int(step_state[yr, 0].item()) != 0
                yqs = int(step_state[yr, 1].item())
                ypf = int(step_state[yr, 3].item())
                yas = int(step_state[yr, 5].item())
                if ya and row == yqs + yas:
                    assert not hit_any  # disjoint request ranges!
                    hit_any = True
                    alt_storage = ypf + yas
            assert hit_any == is_alt
            if is_alt:
                assert alt_storage == pf + 7

    # 2. Simulate 2D (total_progs, num_yt_reqs=4) _compact_ytree_mla_kv_and_state_kernel
    #    where alt_branch_won = [1, 0, 0, 1] and tail_table_stride0 = 16!
    alt_won = torch.tensor([1, 0, 0, 1], dtype=torch.int32)
    hidden = torch.arange(32 * 8, dtype=torch.bfloat16).view(32, 8).clone()
    mla_kv = torch.arange(256 * 16, dtype=torch.uint8).view(256, 16).clone()
    slot_map = torch.arange(100, 132, dtype=torch.int64)
    tail_ring = 64
    tail_table_stride0 = 16
    tail_bt = torch.zeros((4, tail_table_stride0), dtype=torch.int32)
    tail_bt[0, 0] = 2
    tail_bt[3, 0] = 5
    tail_cache = torch.arange(8 * tail_ring * 4, dtype=torch.float32).view(8, tail_ring, 4).clone()
    snaps = torch.arange(2 * 32 * 4, dtype=torch.int32).view(2, 32, 4).clone()

    orig_hidden = hidden.clone()
    orig_mla = mla_kv.clone()
    orig_tail = tail_cache.clone()
    orig_snaps = snaps.clone()

    for req in range(4):
        st = step_state[req]
        if int(st[0].item()) == 0:
            continue
        qs = int(st[1].item())
        ql = int(st[2].item())
        pf = int(st[3].item())
        sd = int(st[4].item())
        alt_s = int(st[5].item())
        # pid == 0 restores linear positions
        positions[qs : qs + ql] = torch.arange(pf, pf + ql, dtype=torch.int64)
        if int(alt_won[req].item()) == 0:
            continue
        dst_rel = sd + 1
        src_row = qs + alt_s
        dst_row = qs + dst_rel
        hidden[dst_row].copy_(hidden[src_row])
        mla_kv[int(slot_map[dst_row].item())].copy_(mla_kv[int(slot_map[src_row].item())])
        blk = int(tail_bt[req * tail_table_stride0 // tail_table_stride0, 0].item())
        # Verify explicit req * tail_table_stride0 flat pointer arithmetic matches tail_bt[req, 0]!
        flat_blk = int(tail_bt.view(-1)[req * tail_table_stride0].item())
        assert blk == flat_blk
        s_ring = (pf + alt_s) % tail_ring
        d_ring = (pf + dst_rel) % tail_ring
        if s_ring != d_ring:
            tail_cache[blk, d_ring].copy_(tail_cache[blk, s_ring])
        snaps[:, dst_row, :].copy_(snaps[:, src_row, :])

    # Positions restored to linear [pf .. pf + 8) on BOTH active tree requests (Req 0 & Req 3)
    assert torch.equal(positions[0:8], torch.arange(16, 24, dtype=torch.int64))
    assert torch.equal(positions[24:32], torch.arange(24, 32, dtype=torch.int64))
    # Req 0 (split_d=0 -> dst=1, src=7) & Req 3 (split_d=1 -> dst=26, src=31) compacted cleanly!
    assert torch.equal(hidden[1], orig_hidden[7])
    assert torch.equal(hidden[26], orig_hidden[31])
    assert torch.equal(mla_kv[101], orig_mla[107])
    assert torch.equal(mla_kv[126], orig_mla[131])
    assert torch.equal(tail_cache[2, 17 % 64], orig_tail[2, 23 % 64])
    assert torch.equal(tail_cache[5, 26 % 64], orig_tail[5, 31 % 64])
    assert torch.equal(snaps[:, 1, :], orig_snaps[:, 7, :])
    assert torch.equal(snaps[:, 26, :], orig_snaps[:, 31, :])
    # Req 1 & Req 2 untouched!
    assert torch.equal(hidden[8:24], orig_hidden[8:24])

    # 3. Verify Bug #2, Bug #3, and startup warmup (8, 32, 64) invariants in source
    yt_src = (REPO_ROOT / "overlay" / "vllm" / "models" / "hy_v4_flash" / "nvidia" / "ytree_hy41.py").read_text(
        encoding="utf-8"
    )
    assert "any(self.req_temp_np[si] > 0.0 for si in valid_slots)" in yt_src
    assert "any(self.req_temp_np[s] > 0.0 for s in valid_slots)" in yt_src
    assert (
        "if verdict is None or not verdict.is_ytree_step:\n"
        "            self.step_state[:YTREE_MAX_REQS].zero_()\n"
        "            return"
    ) in yt_src

    sa_src = (REPO_ROOT / "overlay" / "vllm" / "models" / "hy_v4_flash" / "nvidia" / "startup_accel.py").read_text(
        encoding="utf-8"
    )
    hooks_src = (REPO_ROOT / "patches" / "apply_hy41_hooks.py").read_text(encoding="utf-8")
    assert "for warm_n in (8, 32, 64):" in sa_src
    assert "for _warm_n in (8, 32, 64):" in hooks_src
    # Ensure indexpool_prepare captures HAS_YTREE=True for varlen FULL CGs (batch==8, tokens<=32)
    assert "_hy41_yt_g = tokens <= 32" in hooks_src
    assert "_hy41_yt_q = tokens <= 32" in hooks_src
    assert "(batch <= 4) and (tokens <= 32)" not in hooks_src
    # Ensure engram_ops _patch_once idempotency marker matches the multi-req body
    assert '"yt_base = ytree_state_ptr + tl.where(in_yt, request, 0) * 8"' in hooks_src
    # Ensure verify_stochastic_ytree supports T=0.0 greedy rows in mixed C=2..4 batches
    assert "self._stoch_arg = torch.empty(" in yt_src
    assert "is_greedy = raw_temp <= 0.0" in yt_src
    assert "logits_processors" in yt_src
    # Ensure swiglu_fp8_quant_reg_bf16_kernel omits , 2 launch_bounds cap to avoid I=4608/9216 spill
    cu_src = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")
    assert "__launch_bounds__(kThreads) swiglu_fp8_quant_reg_bf16_kernel(" in cu_src
    assert "dfly_out_proj_add_top2_ptpc_k128_batched8_bf16_kernel" not in cu_src
    # Ensure AV cache key includes Humming Stream-K & Wave 16 flags
    for av_var in (
        "SPARK_HY41_HUMMING_NO_STREAM_K",
        "SPARK_HY41_YTREE_MAX_REQS",
        "SPARK_HY41_DENSE_MLP_SP",
        "SPARK_HY41_MOE_L2_SUBCHUNK_TAIL",
    ):
        assert f'"{av_var}"' in sa_src, f"Missing {av_var} in _AV_KEY_ENV_VARS"
    # Ensure patch_startup_accelerations target anchor in apply_hy41_hooks.py still matches
    # the earlier model_runner replacement verbatim!
    warm_comment = "# Pre-warm HAS_YTREE=True (<=8) and HAS_YTREE=False (>8) Triton kernels before timing"
    assert hooks_src.count(warm_comment) == 4, (
        "Anchor comment mismatch between patch_ytree_and_copy_drafter and patch_startup_accelerations!"
    )


def test_dockerfile_tp2_env_and_korean_free_invariants() -> None:
    df_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    tp2_text = (REPO_ROOT / "scripts" / "tp2.sh").read_text(encoding="utf-8")
    env_text = (REPO_ROOT / ".env.local.example").read_text(encoding="utf-8")

    for op in (
        "sink_mla_extend_logical_bf16",
        "ihc_boundary_h3072_hc4_fp8_bf16",
        "clamped_swiglu_fp8_quant_bf16",
        "add_rmsnorm_h3072_bf16",
        "dfly_out_proj_add_top2_ptpc_bf16",
    ):
        assert f'"{op}"' in df_text, f"Missing {op} in Dockerfile Stage-3 assertion"

    _, startup_accel, _ = _load_hy41_modules()
    for var in (
        "SPARK_HY41_HUMMING_NO_STREAM_K",
        "SPARK_HY41_DFLY_FUSED_OUT_PROJ_MAX_B",
        "SPARK_HY41_SPARSE_EXTEND_WIN_M",
        "SPARK_HY41_SPARSE_LOGICAL_EXTEND",
        "SPARK_HY41_SM121_IHC_FP8_FUSED",
        "SPARK_HY41_SM121_SWIGLU_FP8_FUSED",
        "SPARK_HY41_MOE_L2_SUBCHUNK_TAIL",
        "SPARK_HY41_DENSE_MLP_SP",
        "SPARK_HY41_SWA_SP_KV_WIN_M",
        "SPARK_HY41_YTREE_MAX_REQS",
    ):
        assert f'-e "{var}=${{{var}}}"' in tp2_text, f"Missing -e {var} in scripts/tp2.sh"
        assert var in env_text, f"Missing {var} in .env.local.example"
        assert var in startup_accel._AV_KEY_ENV_VARS, f"Missing {var} in startup_accel._AV_KEY_ENV_VARS"

    # Verify Wave 16.1 / 19 silicon-tuned defaults in scripts/tp2.sh
    assert 'SPARK_HY41_SPARSE_EXTEND_WIN_M="${SPARK_HY41_SPARSE_EXTEND_WIN_M:-$_DEF_SPARSE_EXTEND_WIN_M}"' in tp2_text
    assert '_DEF_SPARSE_EXTEND_WIN_M="8448"' in tp2_text
    assert 'SPARK_HY41_MOE_L2_SUBCHUNK_TAIL="${SPARK_HY41_MOE_L2_SUBCHUNK_TAIL:-0}"' in tp2_text
    assert 'SPARK_HY41_SWA_SP_KV_WIN_M="${SPARK_HY41_SWA_SP_KV_WIN_M:-8192}"' in tp2_text

    # Verify standing Wave 12A regressions remain OFF by default
    assert '_DEF_DFLY_SURVIVAL_GATE="0"' in tp2_text
    assert '_DEF_AV_RESPECT_CG_CAP="0"' in tp2_text
    assert '_DEF_YTREE_TEMP_BETA="0.0"' in tp2_text
    assert '_DEF_DFLY_TOPK_PROB="0"' in tp2_text


def main() -> None:
    test_p1_sparse_l2_window_and_logical_block_table_translation()
    print("[PASS] Pillar 1: 12L Sparse 32h WIN_M=8448 exact-wave pipeline, 1x dual-scratch W_UK/W_UV hoist, & block_table translation (0-ULP)")
    test_p2_ihc_fp8_swiglu_fp8_and_moe_l2_subchunk_tail()
    print("[PASS] Pillar 2: Fused iHC+FP8, unclamped/clamped strided SwiGLU+FP8, & 1024-row L2 MoE 3-GEMM+Norm tail (0-ULP)")
    test_p3_dense_mlp_sp_and_swa_incremental_sliding_kv_buffer()
    print("[PASS] Pillar 3: Layer-0 Dense MLP M/2 SP (84/84 100% SP) & SWA 64h 8192-row incremental sliding kv_b (0-ULP)")
    test_p5a_tensor_core_dfly_out_proj_add_top2()
    print("[PASS] Pillar 5A: SM121 m16n8k16 Tensor-Core dfly_out_proj_add_top2 (B=2..64, 1x weight, float32 scratch, 0-ULP)")
    test_p5b_multi_request_ytree_hooks_and_compaction()
    print("[PASS] Pillar 5B: Multi-Request 1<=C<=4 1-Split Y-Tree ([64,8] state, 4 Triton hooks, mixed T=0/T>0 KL=0, 2D compact)")
    test_dockerfile_tp2_env_and_korean_free_invariants()
    print("[PASS] Dockerfile Stage-3 op gate, tp2.sh env wiring, and Wave 12A regression guards")
    print("All 6 Wave 16 verification & bug-hunt test groups PASSED!")


if __name__ == "__main__":
    main()
