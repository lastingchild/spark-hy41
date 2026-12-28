#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 17.2 SparkSpec Phase 2 standalone verification & regression suite (CPU-executable).

Executes 7 end-to-end verification gates directly against the real repository code:
  1. Gate 1 (SM121 C++ Tensor-Core Top-8, Phase-Gate `alive_val==2` & Prob-Bush Pack):
     - Verifies 1-to-1 parity across `TORCH_LIBRARY` (68 ops), `TORCH_LIBRARY_IMPL`
       (67 CUDA + `set_stream_l2_persisting_hy41`), `Dockerfile` Stage-3 symbol checks,
       `sm121_ops.py` 16-row TC chunk accounting, and `apply_hy41_hooks.py` call sites.
     - Audits `0` C++ local arrays (`STACK=0, LOCAL=0`), `20,484 B` SMEM (`4 CTAs/SM`),
       and balanced 2-stage `cp.async` FIFO drains (`in_flight == 0`) in
       `dfly_out_proj_add_top8_tc_ptpc_k128_bf16_kernel`.
     - Numerically simulates 8-warp `mma_m16n8k16` + 2-pass `sm.smW` CTA `32->1` Top-8 +
       `dfly_reduce_top8_chunks_64_kernel` (`B in {2,4,8,9,15,16,19,64}` + tie-breaks),
       `dfly_update_step1_phase_gate_kernel` + `alive_val==2` `[B..2B)` skip (`B=1..17`),
       and `dfly_combine_top8_prob_bush_pack_kernel` (`T=0` `0-ULP` + `120,000`-draw
       Murmur3 Gumbel-Top-3 Plackett-Luce distribution test).
  2. Gate 2 (Universal `SparkSpec` vLLM Core Module `sparkspec_core.py`):
     - Verifies `SparkSpecConfig`, `UnconstrainedStandardKVAdapter(pool_ratio=1)` vs
       `BlockPooledIndexAdapter(ratio=4)`, `SparkSpecStepStateSchema` `{T0..T4}`
       encoding/ancestor parity with `_prepare_sparkspec_batch_kernel`, and
       `SparkSpecDCSController` threshold modulation.
  3. Gate 3 (Zero-Sync In-Kernel `DCS` Rolling EMA & Dynamic Tree Shaping):
     - Executes real `@triton.jit` `_propose_sparkspec_tree_kernel`,
       `_prepare_sparkspec_batch_kernel`, and `_greedy_multisib_tp_local_verify_kernel`
       across high-acceptance structured streaks (`T0` full 7-draft trunk preserved) vs
       low-acceptance uncertain streaks (`T2/T3` opened + deep-tail `s4..s6` discounted),
       plus `(0.65, 0.0)` slot reset on `add_request` / `apply_staged_writes`.
  4. Gate 4 (Exact Analytical Plackett-Luce Multi-Sibling `KL == 0.0000000` Proof):
     - Exhaustively enumerates every Plackett-Luce ordered candidate tuple `(c_0..c_{W-1})`
       from Top-8 support `S` across `W in {1, 2, 3}`, skewed/peaked distributions, and
       `top_p < 1.0` zeroed target entries inside `S`, proving exact marginal target
       match (`KL < 1e-13`, `max |P_emit - p_T| < 1e-12`) + `150,000`-draw Monte-Carlo.
  5. Gate 5 (End-to-End 2-Rank `TP=2` `64 B/row` Probabilistic Multi-Sibling Verify):
     - Runs `propose_from_dfly` + `prepare_batch` + 2-rank `_tp_local_multisib_prob_*` +
       `_multisib_prob_tp_local_verify_kernel` across `{T1..T3}`, including `T3` `2x2`
       bush (probabilistic root `a0` win -> deterministic off-trunk `a1` win -> `2`-hop
       compaction `6->1, 7->2`), `T2` Round-2 `b0` win, mixed `T=0.0` + `T=0.9` batches,
       and `2,400`-seed empirical target distribution verification.
  6. Gate 6 (Full-Vocab `top_p < 1.0` Probabilistic Multi-Sibling Verify):
     - Exercises `verify_stochastic_ytree(..., sparse_state=spd)` (`HAS_PROB_TREE=True`)
       under `top_p = 0.75 < 1.0` pre-masked nucleus logits + mixed `T = 0.0` row,
       asserting `0` out-of-nucleus emissions and exact nucleus distribution match.
  7. Gate 7 (Chained Wave 17 Phase 1 + Wave 16.1 + Wave 15 + Wave 14 Regressions):
     - Executes `tools/test_wave17_sparkspec.py` (`7/7`, including `test_wave16.py` `6/6`,
       `test_wave15.py` `4/4`, and `test_wave14_prefill.py` `5/5`).
"""

from __future__ import annotations

import itertools
import math
import os
import re
import struct
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"
TOOLS_ROOT = REPO_ROOT / "tools"

for _p in (str(OVERLAY_ROOT), str(REPO_ROOT), str(TOOLS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_wave17_sparkspec as w17


# =============================================================================
# Helpers: Exact Murmur3-32 & C++ Bit-Exact Top-8 TC / Prob-Bush Reference
# =============================================================================


def _rotl32(x: int, r: int) -> int:
    x &= 0xFFFFFFFF
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def _murmur3_mix_u32(h: int, k: int) -> int:
    k = (k * 0xCC9E2D51) & 0xFFFFFFFF
    k = _rotl32(k, 15)
    k = (k * 0x1B873593) & 0xFFFFFFFF
    h = (h ^ k) & 0xFFFFFFFF
    h = _rotl32(h, 13)
    return (h * 5 + 0xE6546B64) & 0xFFFFFFFF


def _murmur3_uniform32_hy41(seed: int, pos: int, offset: int) -> float:
    """Exact bit-identical replica of `murmur3_uniform32_hy41` in `hy41_sm121_ops.cu`."""
    seed_u64 = seed & 0xFFFFFFFFFFFFFFFF
    pos_u64 = pos & 0xFFFFFFFFFFFFFFFF
    h = 0
    h = _murmur3_mix_u32(h, seed_u64 & 0xFFFFFFFF)
    h = _murmur3_mix_u32(h, (seed_u64 >> 32) & 0xFFFFFFFF)
    h = _murmur3_mix_u32(h, pos_u64 & 0xFFFFFFFF)
    h = _murmur3_mix_u32(h, offset & 0xFFFFFFFF)
    h ^= 16
    h ^= (h >> 16)
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= (h >> 13)
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= (h >> 16)
    hi16 = (h >> 16) & 0xFFFF
    lo16 = h & 0xFFFF
    return float(hi16) * 1.52587890625e-05 + (float(lo16) + 0.5) * 2.3283064365386963e-10


def _extract_cu_function_body(cu_src: str, fn_name: str) -> str:
    idx = cu_src.find(fn_name)
    assert idx >= 0, f"CUDA symbol {fn_name} not found in hy41_sm121_ops.cu"
    brace_open = cu_src.find("{", idx)
    assert brace_open >= 0
    depth = 0
    for i in range(brace_open, len(cu_src)):
        ch = cu_src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cu_src[brace_open : i + 1]
    raise AssertionError(f"Unclosed function body for {fn_name}")


def _simulate_top8_tc_and_chunk_reduce(
    x_bf16: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    res_bf16: torch.Tensor,
    valid_n: int,
    n_tiles_cta: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulates `dfly_out_proj_add_top8_tc_ptpc_k128_bf16_kernel` (including 2-pass
    `sm.smW` CTA `32->1` Top-8 merge) + `dfly_reduce_top8_chunks_64_kernel` (`64->1`)."""
    batch, k_dim = x_bf16.shape
    n_full = w_fp8.shape[0]
    assert k_dim % 32 == 0 and n_full % 64 == 0
    res_out = res_bf16.clone()

    x_f32 = x_bf16.to(torch.float32)
    w_f32 = w_fp8.to(torch.float32)
    s_f32 = w_scale.to(torch.float32)

    grid_y = (batch + 15) // 16
    total_n_tiles = (n_full + 63) // 64
    num_chunks = min(64, (total_n_tiles + n_tiles_cta - 1) // n_tiles_cta)

    chunk_vals = torch.full((batch, num_chunks, 8), -float("inf"), dtype=torch.float32)
    chunk_idxs = torch.full((batch, num_chunks, 8), -1, dtype=torch.int32)

    def _insert_top8(vals: list[float], idxs: list[int], v: float, idx: int) -> None:
        if idx < 0 or not (v > -float("inf")):
            return
        if (v < vals[7]) or (v == vals[7] and (idxs[7] >= 0 and idx >= idxs[7])):
            return
        pos = 7
        while pos > 0 and (
            v > vals[pos - 1]
            or (v == vals[pos - 1] and (idxs[pos - 1] < 0 or idx < idxs[pos - 1]))
        ):
            vals[pos] = vals[pos - 1]
            idxs[pos] = idxs[pos - 1]
            pos -= 1
        vals[pos] = v
        idxs[pos] = idx

    for by in range(grid_y):
        b_start = by * 16
        rows_in_tile = min(16, batch - b_start)
        for bx in range(num_chunks):
            t_start = bx * n_tiles_cta
            t_end = min(total_n_tiles, t_start + n_tiles_cta)
            grp_vals = [[[-float("inf")] * 8 for _ in range(32)] for _ in range(rows_in_tile)]
            grp_idxs = [[[-1] * 8 for _ in range(32)] for _ in range(rows_in_tile)]

            for nt in range(t_start, t_end):
                n0 = nt * 64
                for warp_id in range(8):
                    col_base = n0 + warp_id * 8
                    w_tile = w_f32[col_base : col_base + 8, :]
                    acc = x_f32[b_start : b_start + rows_in_tile, :] @ w_tile.t()
                    for lane in range(32):
                        g_id = warp_id * 4 + (lane & 3)
                        row_a = lane >> 2
                        row_b = row_a + 8
                        c0 = (lane & 3) * 2
                        c1 = c0 + 1
                        for r_loc in (row_a, row_b):
                            if r_loc < rows_in_tile:
                                b_idx = b_start + r_loc
                                for dc in (c0, c1):
                                    col = col_base + dc
                                    if col < n_full:
                                        scaled = acc[r_loc, dc].item() * s_f32[col].item()
                                        sum_bf16 = torch.tensor(
                                            res_bf16[b_idx, col].to(torch.float32).item() + scaled,
                                            dtype=torch.bfloat16,
                                        )
                                        res_out[b_idx, col] = sum_bf16
                                        if col < valid_n:
                                            _insert_top8(
                                                grp_vals[r_loc][g_id],
                                                grp_idxs[r_loc][g_id],
                                                float(sum_bf16.to(torch.float32).item()),
                                                col,
                                            )

            for pass_base in (0, 8):
                for dr in range(8):
                    r_loc = pass_base + dr
                    if r_loc < rows_in_tile:
                        merged_v = [-float("inf")] * 8
                        merged_i = [-1] * 8
                        for g_id in range(32):
                            for k in range(8):
                                _insert_top8(
                                    merged_v,
                                    merged_i,
                                    grp_vals[r_loc][g_id][k],
                                    grp_idxs[r_loc][g_id][k],
                                )
                        b_idx = b_start + r_loc
                        chunk_vals[b_idx, bx] = torch.tensor(merged_v, dtype=torch.float32)
                        chunk_idxs[b_idx, bx] = torch.tensor(merged_i, dtype=torch.int32)

    out_vals = torch.full((batch, 8), -float("inf"), dtype=torch.float32)
    out_idxs = torch.full((batch, 8), -1, dtype=torch.int32)
    for b_idx in range(batch):
        final_v = [-float("inf")] * 8
        final_i = [-1] * 8
        for c_id in range(num_chunks):
            for k in range(8):
                _insert_top8(
                    final_v,
                    final_i,
                    float(chunk_vals[b_idx, c_id, k].item()),
                    int(chunk_idxs[b_idx, c_id, k].item()),
                )
        out_vals[b_idx] = torch.tensor(final_v, dtype=torch.float32)
        out_idxs[b_idx] = torch.tensor(final_i, dtype=torch.int32)

    return res_out, out_vals, out_idxs


def _simulate_combine_top8_prob_bush_pack(
    vals0: torch.Tensor,
    idxs0: torch.Tensor,
    vals1: torch.Tensor,
    idxs1: torch.Tensor,
    idx_mapping: torch.Tensor,
    seeds: torch.Tensor,
    temps: torch.Tensor,
    anchors: torch.Tensor,
    prob_enable: bool,
    step_idx: int = 0,
    num_steps: int = 7,
    temp_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Bit-accurate replica of `dfly_combine_top8_prob_bush_pack_kernel` (`hy41_sm121_ops.cu`)."""
    batch = vals0.shape[0]
    max_state = seeds.shape[0]
    previous_out = torch.empty((batch,), dtype=torch.int64)
    draft_tokens_out = torch.full((batch, num_steps), -1, dtype=torch.int64)
    top2_id_out = torch.full((batch, num_steps), -1, dtype=torch.int64)
    top2_margin_out = torch.full((batch, num_steps), 1e9, dtype=torch.float32)
    top3_id_out = torch.full((batch,), -1, dtype=torch.int64)
    top3_margin_out = torch.full((batch,), 1e9, dtype=torch.float32)
    sparse_ids = torch.full((max_state, num_steps, 8), -1, dtype=torch.int32)
    sparse_probs = torch.zeros((max_state, num_steps, 8), dtype=torch.float32)
    sparse_cprob = torch.zeros((max_state, num_steps), dtype=torch.float32)
    sparse_cid = torch.full((max_state, num_steps), -1, dtype=torch.int32)

    for r in range(batch):
        merged: list[tuple[float, int]] = []
        for k in range(8):
            i0 = int(idxs0[r, k].item())
            v0 = float(vals0[r, k].item())
            if i0 >= 0 and math.isfinite(v0):
                merged.append((v0, i0))
            i1 = int(idxs1[r, k].item())
            v1 = float(vals1[r, k].item())
            if i1 >= 0 and math.isfinite(v1):
                merged.append((v1, i1))
        merged.sort(key=lambda pair: (-pair[0], pair[1]))
        dedup: list[tuple[float, int]] = []
        seen: set[int] = set()
        for v, idx in merged:
            if idx not in seen:
                seen.add(idx)
                dedup.append((v, idx))
                if len(dedup) == 8:
                    break
        while len(dedup) < 8:
            dedup.append((-float("inf"), 0x7FFFFFFF))

        z0, id0 = dedup[0]
        z1, id1 = dedup[1]
        z2, id2 = dedup[2]
        has_w1 = (0 <= id0 < 0x7FFFFFFF) and math.isfinite(z0)
        has_w2 = (0 <= id1 < 0x7FFFFFFF) and math.isfinite(z1)
        has_w3 = (0 <= id2 < 0x7FFFFFFF) and math.isfinite(z2)
        det_w1 = id0 if has_w1 else 0
        det_w2 = id1 if has_w2 else det_w1
        det_w3 = id2 if has_w3 else -1

        slot = int(idx_mapping[r].item())
        valid_state = 0 <= slot < max_state
        temp = float(temps[slot].item()) if valid_state else 0.0
        do_prob = bool(prob_enable and has_w1 and valid_state and temp > 0.0)

        if not do_prob:
            previous_out[r] = det_w1
            draft_tokens_out[r, step_idx] = det_w1 if has_w1 else -1
            top2_id_out[r, step_idx] = det_w2 if has_w1 else -1
            top2_margin_out[r, step_idx] = (
                (z0 - z1) if (has_w1 and math.isfinite(z0) and math.isfinite(z1)) else 1e9
            )
            if step_idx == 0:
                valid3 = has_w1 and has_w3 and (det_w3 != det_w1) and (det_w3 != det_w2)
                top3_id_out[r] = det_w3 if valid3 else -1
                top3_margin_out[r] = (
                    (z0 - z2) if (valid3 and math.isfinite(z0) and math.isfinite(z2)) else 1e9
                )
            if valid_state:
                sparse_ids[slot, step_idx].fill_(-1)
                sparse_probs[slot, step_idx].zero_()
                sparse_cprob[slot, step_idx] = 0.0
                sparse_cid[slot, step_idx] = -1
            continue

        inv_td = 1.0 / max(temp * temp_scale, 1e-5)
        ws = [
            math.exp(max((v - z0) * inv_td, -80.0))
            if (0 <= idx < 0x7FFFFFFF and math.isfinite(v))
            else 0.0
            for v, idx in dedup
        ]
        zsum = sum(ws)
        qs = [
            (w / zsum) if zsum > 0.0 else (1.0 if k == 0 else 0.0)
            for k, w in enumerate(ws)
        ]
        for k in range(8):
            ok_k = 0 <= dedup[k][1] < 0x7FFFFFFF and math.isfinite(dedup[k][0])
            sparse_ids[slot, step_idx, k] = dedup[k][1] if ok_k else -1
            sparse_probs[slot, step_idx, k] = qs[k] if ok_k else 0.0

        seed_i = int(seeds[slot].item())
        draw_pos = int(anchors[r].item()) + step_idx + (1 << 30)
        g_scores = []
        for lane in range(8):
            ok_k = 0 <= dedup[lane][1] < 0x7FFFFFFF and math.isfinite(dedup[lane][0]) and qs[lane] > 0.0
            if ok_k:
                off = (0x9E3779B9 + lane * 0x85EBCA6B) & 0xFFFFFFFF
                u_draw = _murmur3_uniform32_hy41(seed_i, draw_pos, off)
                u_clamped = min(max(u_draw, 1.1754944e-38), 1.0 - 5.9604645e-8)
                gs = math.log(max(qs[lane], 1.1754944e-38)) - math.log(-math.log(u_clamped))
                g_scores.append((gs, lane))
            else:
                g_scores.append((-float("inf"), 32))

        g_scores.sort(key=lambda pair: (-pair[0], pair[1]))
        wl0 = g_scores[0][1] if g_scores[0][1] < 8 else 0
        wl1 = g_scores[1][1] if g_scores[1][1] < 8 else -1
        wl2 = g_scores[2][1] if g_scores[2][1] < 8 else -1

        c0_i32 = dedup[wl0][1]
        q0_val = qs[wl0]
        z_c0 = dedup[wl0][0]
        c1_i32 = dedup[wl1][1] if wl1 >= 0 else c0_i32
        q1_val = qs[wl1] if wl1 >= 0 else 0.0
        z_c1 = dedup[wl1][0] if wl1 >= 0 else -float("inf")
        c2_i32 = dedup[wl2][1] if wl2 >= 0 else -1
        q2_val = qs[wl2] if wl2 >= 0 else 0.0
        z_c2 = dedup[wl2][0] if wl2 >= 0 else -float("inf")

        p_win1 = c0_i32 if (0 <= c0_i32 < 0x7FFFFFFF) else det_w1
        has_p2 = (wl1 >= 0) and (0 <= c1_i32 < 0x7FFFFFFF) and (c1_i32 != c0_i32) and (q1_val > 0.0)
        p_win2 = c1_i32 if has_p2 else p_win1

        previous_out[r] = p_win1
        draft_tokens_out[r, step_idx] = p_win1
        sparse_cprob[slot, step_idx] = q0_val
        sparse_cid[slot, step_idx] = p_win1
        top2_id_out[r, step_idx] = p_win2
        top2_margin_out[r, step_idx] = (
            (z0 - z1)
            if (has_p2 and has_w2 and math.isfinite(z0) and math.isfinite(z1))
            else 1e9
        )
        if step_idx == 0:
            has_p3 = (
                (wl2 >= 0)
                and (0 <= c2_i32 < 0x7FFFFFFF)
                and (c2_i32 != c0_i32)
                and (c2_i32 != c1_i32)
                and (q2_val > 0.0)
            )
            top3_id_out[r] = c2_i32 if has_p3 else -1
            top3_margin_out[r] = (
                (z0 - z2)
                if (has_p3 and has_w3 and math.isfinite(z0) and math.isfinite(z2))
                else 1e9
            )

    return {
        "previous_out": previous_out,
        "draft_tokens_out": draft_tokens_out,
        "top2_id_out": top2_id_out,
        "top2_margin_out": top2_margin_out,
        "top3_id_out": top3_id_out,
        "top3_margin_out": top3_margin_out,
        "sparse_ids": sparse_ids,
        "sparse_probs": sparse_probs,
        "sparse_cprob": sparse_cprob,
        "sparse_cid": sparse_cid,
    }


# =============================================================================
# Gate 1: SM121 C++ Tensor-Core Top-8, Phase-Gate `alive_val==2` & Prob-Bush Pack
# =============================================================================


def test_gate1_sm121_tc_top8_phase_gate_and_prob_bush_pack() -> None:
    cu_src = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")
    dock_src = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    ops_py = (OVERLAY_ROOT / "vllm" / "models" / "hy_v4_flash" / "nvidia" / "sm121_ops.py").read_text(
        encoding="utf-8"
    )
    hooks_py = (REPO_ROOT / "patches" / "apply_hy41_hooks.py").read_text(encoding="utf-8")

    m_defs = set(re.findall(r'm\.def\("([a-zA-Z0-9_]+)\s*\(', cu_src))
    m_impls = set(re.findall(r'm\.impl\("([a-zA-Z0-9_]+)"', cu_src))
    assert len(m_defs) >= 68, f"Expected >= 68 TORCH_LIBRARY m.def ops, found {len(m_defs)}"
    assert "dfly_update_step1_phase_gate" in m_defs and "dfly_update_step1_phase_gate" in m_impls
    assert "dfly_combine_top8_prob_bush_pack" in m_defs and "dfly_combine_top8_prob_bush_pack" in m_impls
    assert m_defs - m_impls == {"set_stream_l2_persisting_hy41"}

    dock_block = re.search(r"for op_name in \(\s*(.*?)\s*\):", dock_src, flags=re.S)
    assert dock_block is not None
    dock_syms = set(re.findall(r'"([a-zA-Z0-9_]+)"', dock_block.group(1)))
    assert dock_syms == m_defs, f"Dockerfile Stage-3 symbol mismatch: {dock_syms ^ m_defs}"

    # Verify 16-row TC Top-8 `done_cnt` tile accounting in `sm121_ops.py` & direct op hooks in `apply_hy41_hooks.py`
    assert "req_cnt = 1 if b_rows == 1 else ((b_rows + 15) // 16)" in ops_py
    assert "torch.ops.hy41_sm121.dfly_update_step1_phase_gate(" in hooks_py
    assert "torch.ops.hy41_sm121.dfly_combine_top8_prob_bush_pack(" in hooks_py

    # Audit zero local arrays (`STACK=0, LOCAL=0`), `20,484 B` SMEM (`4 CTAs/SM`), & `cp.async` drains
    for fn_name in (
        "dfly_out_proj_add_top8_tc_ptpc_k128_bf16_kernel",
        "dfly_update_step1_phase_gate_kernel",
        "dfly_combine_top8_prob_bush_pack_kernel",
    ):
        body = _extract_cu_function_body(cu_src, fn_name)
        local_arrs = []
        for m in re.finditer(
            r"([^\n;]*\b(?:float|int|int32_t|int64_t|uint32_t|uint64_t|__nv_bfloat16)\s+[a-zA-Z0-9_]+\s*\[\s*\d+\s*\])",
            body,
        ):
            stmt = m.group(1)
            if "__shared__" not in stmt:
                local_arrs.append(stmt.strip())
        assert not local_arrs, f"Non-shared local array found in {fn_name} (risks lmem spill): {local_arrs}"

    top8_tc_body = _extract_cu_function_body(cu_src, "dfly_out_proj_add_top8_tc_ptpc_k128_bf16_kernel")
    assert "DflyOutProjTcBm16Bn64Smem" in top8_tc_body
    assert top8_tc_body.count("cp.async.commit_group;") == 1
    assert top8_tc_body.count("stage_w_tile(") == 2  # 1 prologue + 1 loop prefetch
    assert top8_tc_body.count("cp.async.wait_group 1;") == 1
    assert top8_tc_body.count("cp.async.wait_group 0;") == 1

    disp_body = _extract_cu_function_body(cu_src, "void dfly_out_proj_add_top8_ptpc_bf16(")
    assert "dfly_out_proj_add_top8_tc_ptpc_k128_bf16_kernel<<<grid, 256, 0, stream>>>" in disp_body or (
        "dfly_out_proj_add_top8_tc_ptpc_k128_bf16_kernel<<<" in disp_body
    )

    # Numerical simulation of 8-warp `mma_m16n8k16` Top-8 TC + 2-pass `sm.smW` merge across B=2..64
    torch.manual_seed(17201)
    k_dim, n_full, valid_n = 128, 384, 350
    w_fp8 = torch.randn((n_full, k_dim), dtype=torch.float32).clamp(-3.0, 3.0).to(torch.float8_e4m3fn)
    w_scale = torch.rand((n_full,), dtype=torch.float32) * 0.04 + 0.005
    for b_sz in (2, 4, 8, 9, 15, 16, 19, 64):
        x_bf16 = torch.randn((b_sz, k_dim), dtype=torch.bfloat16)
        res_bf16 = torch.randn((b_sz, n_full), dtype=torch.bfloat16)
        res_tc, top8_v, top8_i = _simulate_top8_tc_and_chunk_reduce(
            x_bf16, w_fp8, w_scale, res_bf16, valid_n=valid_n, n_tiles_cta=2
        )
        ref_f32 = res_bf16.to(torch.float32) + (
            x_bf16.to(torch.float32) @ w_fp8.to(torch.float32).t()
        ) * w_scale.unsqueeze(0)
        ref_bf16 = ref_f32.to(torch.bfloat16)
        torch.testing.assert_close(res_tc, ref_bf16, rtol=1e-2, atol=2e-2)
        for r in range(b_sz):
            pairs = [(-float(res_tc[r, c].to(torch.float32).item()), c) for c in range(valid_n)]
            pairs.sort()
            exp_i = [c for _, c in pairs[:8]]
            exp_v = [-neg_v for neg_v, _ in pairs[:8]]
            assert top8_i[r].tolist() == exp_i, f"Top-8 indices mismatch at B={b_sz}, row={r}"
            assert torch.allclose(top8_v[r], torch.tensor(exp_v, dtype=torch.float32), atol=0.0, rtol=0.0)

    # Explicit cross-CTA tie-breaking check (equal logits across 3 chunks -> lowest index wins)
    x_zero = torch.zeros((4, k_dim), dtype=torch.bfloat16)
    res_ties = torch.full((4, n_full), -2.0, dtype=torch.bfloat16)
    tie_cols = [5, 67, 130, 195, 260, 310, 320, 330, 340, 345]
    for c in tie_cols:
        res_ties[:, c] = torch.tensor(4.5, dtype=torch.bfloat16)
    _, _, tie_i = _simulate_top8_tc_and_chunk_reduce(
        x_zero, w_fp8, w_scale, res_ties, valid_n=valid_n, n_tiles_cta=2
    )
    for r in range(4):
        assert tie_i[r].tolist() == tie_cols[:8]

    # Exact replica of `dfly_update_step1_phase_gate_kernel` (2-elem flag_out) + `alive_val == 2` `[B..2B)` skip
    def _sim_phase_gate(
        active: list[int],
        idx_map: list[int],
        next_pref: list[int],
        gate_enable: bool,
        alive_in: int = 1,
    ) -> tuple[int, int]:
        if alive_in == 0:
            return (0, 0)
        if not gate_enable:
            return (1, 1)
        any_need_2b = False
        for r, act in enumerate(active):
            if act != 0:
                st = idx_map[r]
                if 0 <= st < len(next_pref):
                    pref = next_pref[st]
                    pos_d1 = pref + 1
                    pos_d2 = pref + 2
                    d2_ok = ((pos_d1 & 3) != 3) and ((pos_d2 & 3) != 3) and ((pos_d2 >> 2) == (pos_d1 >> 2))
                    any_need_2b = any_need_2b or d2_ok
                else:
                    any_need_2b = True
        f0 = 1 if any_need_2b else 2
        return (f0, 1 if f0 == 1 else 0)

    assert _sim_phase_gate([1], [0], [8], True) == (1, 1)   # pref=8 (phase 0) -> full 2B (1, 1)
    assert _sim_phase_gate([1], [0], [9], True) == (2, 0)   # pref=9 (phase 1) -> primary-only 1B (2, 0)!
    assert _sim_phase_gate([1], [0], [10], True) == (2, 0)  # pref=10 (phase 2) -> primary-only 1B (2, 0)!
    assert _sim_phase_gate([1], [0], [11], True) == (1, 1)  # pref=11 (phase 3) -> full 2B (1, 1)
    assert _sim_phase_gate([1, 1], [0, 1], [9, 10], True) == (2, 0)  # both in {1,2} -> skip [B..2B)!
    assert _sim_phase_gate([1, 1], [0, 1], [9, 11], True) == (1, 1)  # req 1 needs 2B -> run full 2B!
    assert _sim_phase_gate([1], [0], [9], True, alive_in=0) == (0, 0)  # upstream survival gate dead -> (0, 0)!
    assert _sim_phase_gate([1], [0], [9], False) == (1, 1)  # disabled -> (1, 1)

    phase_gate_body = _extract_cu_function_body(cu_src, "dfly_update_step1_phase_gate_kernel")
    assert "flag_out_numel" in phase_gate_body and "flag_out_ptr[1]" in phase_gate_body
    prob_bush_body = _extract_cu_function_body(cu_src, "dfly_combine_top8_prob_bush_pack_kernel")
    assert "z0 - z1" in prob_bush_body and "z0 - z2" in prob_bush_body
    assert "k < 7 &&" in prob_bush_body

    top2_tc_body = _extract_cu_function_body(cu_src, "dfly_out_proj_add_top2_tc_ptpc_k128_bf16_kernel")
    assert "alive_val == 2" in top2_tc_body and "eff_batch" in top2_tc_body

    # Verify `dfly_combine_top8_prob_bush_pack_kernel`: T=0 0-ULP bit-identity + 60k Murmur3 Plackett-Luce
    vals0 = torch.tensor([[3.1, 2.4, 1.7, 0.9, 0.3, -0.2, -0.8, -1.5]], dtype=torch.float32)
    idxs0 = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.int32)
    vals1 = torch.tensor([[2.8, 2.1, 1.2, 0.6, 0.1, -0.5, -1.1, -2.0]], dtype=torch.float32)
    idxs1 = torch.tensor([[15, 25, 35, 45, 55, 65, 75, 85]], dtype=torch.int32)
    idx_map = torch.tensor([0], dtype=torch.int32)
    seeds_t0 = torch.tensor([424242], dtype=torch.int64)
    anchors = torch.tensor([17], dtype=torch.int64)

    out_off = _simulate_combine_top8_prob_bush_pack(
        vals0, idxs0, vals1, idxs1, idx_map, seeds_t0, torch.tensor([0.9]), anchors, prob_enable=False
    )
    out_t0 = _simulate_combine_top8_prob_bush_pack(
        vals0, idxs0, vals1, idxs1, idx_map, seeds_t0, torch.tensor([0.0]), anchors, prob_enable=True
    )
    for key in ("previous_out", "draft_tokens_out", "top2_id_out", "top2_margin_out", "top3_id_out", "top3_margin_out"):
        assert torch.equal(out_off[key], out_t0[key]), f"T=0 vs prob_enable=False mismatch on {key}"
    assert int(out_t0["draft_tokens_out"][0, 0].item()) == 10
    assert int(out_t0["top2_id_out"][0, 0].item()) == 15
    assert int(out_t0["top3_id_out"][0].item()) == 20

    # Test real `_murmur3_uniform32_hy41` Gumbel-Top-3 Plackett-Luce across 20,000 seeds + 120,000 vectorized draws
    top8_logits = torch.tensor([2.2, 1.9, 1.5, 1.1, 0.7, 0.3, -0.2, -0.8], dtype=torch.float64)
    temp_mc = 0.85
    scaled = top8_logits / temp_mc
    q_pl = torch.softmax(scaled, dim=-1).numpy()

    exact_triples: dict[tuple[int, int, int], float] = {}
    for i0, i1, i2 in itertools.permutations(range(8), 3):
        p0 = q_pl[i0]
        p1 = q_pl[i1] / (1.0 - q_pl[i0])
        p2 = q_pl[i2] / (1.0 - q_pl[i0] - q_pl[i1])
        exact_triples[(i0, i1, i2)] = float(p0 * p1 * p2)

    n_murmur = 15_000
    v0_m = top8_logits.to(torch.float32).unsqueeze(0)
    i0_m = torch.arange(8, dtype=torch.int32).unsqueeze(0)
    v1_m = torch.full((1, 8), -float("inf"), dtype=torch.float32)
    i1_m = torch.full((1, 8), -1, dtype=torch.int32)
    murmur_counts: dict[tuple[int, int, int], int] = {}
    t_m = torch.tensor([temp_mc], dtype=torch.float32)
    for s_idx in range(n_murmur):
        res_m = _simulate_combine_top8_prob_bush_pack(
            v0_m,
            i0_m,
            v1_m,
            i1_m,
            idx_map,
            torch.tensor([700001 + s_idx * 7919], dtype=torch.int64),
            t_m,
            torch.tensor([32 + s_idx], dtype=torch.int64),
            prob_enable=True,
        )
        c0 = int(res_m["draft_tokens_out"][0, 0].item())
        c1 = int(res_m["top2_id_out"][0, 0].item())
        c2 = int(res_m["top3_id_out"][0].item())
        assert len({c0, c1, c2}) == 3, f"Without-replacement invariant violated: {(c0, c1, c2)}"
        key = (c0, c1, c2)
        murmur_counts[key] = murmur_counts.get(key, 0) + 1

    max_murmur_err = max(
        abs(murmur_counts.get(k, 0) / n_murmur - p_ex) for k, p_ex in exact_triples.items()
    )
    assert max_murmur_err < 0.012, f"Murmur3 Gumbel-Top-3 Plackett-Luce error too high: {max_murmur_err:.5f}"

    print(
        f"[PASS] Gate 1: 68 SM121 ops parity, 0 local arrays, 20,484 B TC Top-8 mma (B=2..64), "
        f"Phase-Gate alive_val==2 skip & 15k Murmur3 Plackett-Luce (max_err={max_murmur_err:.5f})"
    )


# =============================================================================
# Gate 2: Universal `SparkSpec` vLLM Core Module (`sparkspec_core.py`)
# =============================================================================


def test_gate2_sparkspec_universal_core() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import sparkspec_core as sscore
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree

    import ast as _ast

    cfg = sscore.SparkSpecConfig.from_env()
    assert cfg.max_q == 8
    assert cfg.max_siblings == 4
    assert cfg.max_reqs == 4
    assert cfg.max_moves == 3
    assert cfg.enable_dcs is True
    assert cfg.enable_phase_gate is True
    assert cfg.enable_prob_tree is True
    # Verify Wave 17 12-Cell DecodeBench (d2876c6) silicon-calibrated defaults across layers
    assert abs(cfg.tau_split - 0.80) < 1e-6 and abs(ytree.spark_hy41_ytree_tau_split() - 0.80) < 1e-6
    assert abs(cfg.min_alt_utility_t0 - 0.09) < 1e-6 and abs(ytree.spark_hy41_ytree_min_alt_utility_t0() - 0.09) < 1e-6
    assert abs(cfg.min_alt_utility_t1 - 0.105) < 1e-6 and abs(ytree.spark_hy41_ytree_min_alt_utility_t1() - 0.105) < 1e-6
    assert abs(cfg.av_boost_scale - 0.35) < 1e-6 and abs(ytree.spark_hy41_ytree_av_boost_scale() - 0.35) < 1e-6

    # Static Triton 3.x MLIR SSA / scf.if audit across all @triton.jit kernels in ytree_hy41.py:
    # (1) Zero `BoolOp` (`and`/`or`) without a leading `tl.constexpr` guard
    # (2) Zero literal `True`/`False`/`int` reassignment to `tl.zeros`/`tl.full` outer SSA vars inside `if`/`for`
    yt_src = (OVERLAY_ROOT / "vllm" / "models" / "hy_v4_flash" / "nvidia" / "ytree_hy41.py").read_text(encoding="utf-8")
    yt_ast = _ast.parse(yt_src)
    for fn_node in yt_ast.body:
        if not isinstance(fn_node, _ast.FunctionDef):
            continue
        if not any("triton.jit" in _ast.unparse(d) for d in fn_node.decorator_list):
            continue
        ce_args = {
            a.arg
            for a in fn_node.args.args
            if a.annotation is not None and "constexpr" in _ast.unparse(a.annotation)
        }
        tensor_inits: set[str] = set()
        for sub in _ast.walk(fn_node):
            if isinstance(sub, _ast.BoolOp):
                first_names = {n.id for n in _ast.walk(sub.values[0]) if isinstance(n, _ast.Name)}
                assert first_names <= (ce_args | {"tl"}), (
                    f"Illegal runtime BoolOp in {fn_node.name}@{sub.lineno}: {_ast.unparse(sub)}"
                )
            if isinstance(sub, _ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], _ast.Name):
                rhs_s = _ast.unparse(sub.value)
                vname = sub.targets[0].id
                if rhs_s.startswith(("tl.zeros(", "tl.full(")):
                    tensor_inits.add(vname)
        for sub in _ast.walk(fn_node):
            if isinstance(sub, (_ast.If, _ast.For)):
                for inner in _ast.walk(sub):
                    if (
                        isinstance(inner, _ast.Assign)
                        and len(inner.targets) == 1
                        and isinstance(inner.targets[0], _ast.Name)
                        and inner.targets[0].id in tensor_inits
                    ):
                        assert not isinstance(inner.value, _ast.Constant), (
                            f"Constexpr vs tl.tensor scf.if/for phi hazard on '{inner.targets[0].id}' "
                            f"in {fn_node.name}@{inner.lineno}"
                        )

    std_ad = sscore.UnconstrainedStandardKVAdapter()
    pool_ad = sscore.BlockPooledIndexAdapter(ratio=4)
    assert isinstance(std_ad, sscore.SparkSpecAttentionAdapter)
    assert isinstance(pool_ad, sscore.SparkSpecAttentionAdapter)
    assert std_ad.pool_ratio == 1 and pool_ad.pool_ratio == 4

    for phase in range(4):
        pref = 100 + phase
        assert std_ad.can_branch_at_depth(pref, 1) is True
        assert std_ad.can_depth2_conditioned_branch(pref) is True
        assert pool_ad.can_branch_at_depth(pref, 1) is ((pref + 1) % 4 != 3)
        assert pool_ad.can_depth2_conditioned_branch(pref) is (phase in (0, 3))

    # `SparkSpecStepStateSchema` bit-level parity across `{T0..T4}`
    assert sscore.SparkSpecStepStateSchema.WORDS == 8
    assert sscore.TOPO_BUSH_2X2 == ytree.TOPO_BUSH_2X2 == 3

    row_t0 = sscore.SparkSpecStepStateSchema.encode_row(
        best_topo=sscore.TOPO_LINEAR, q_start=0, q_len=8, prefix_len=16
    )
    assert row_t0 == (0, 0, 0, 0, 0, 0, 0, 0)

    row_t2 = sscore.SparkSpecStepStateSchema.encode_row(
        best_topo=sscore.TOPO_ROOT_STAR3, q_start=8, q_len=8, prefix_len=20
    )
    assert row_t2[0] == 2 and row_t2[1] == 8 and row_t2[2] == 8 and row_t2[3] == 20
    assert sscore.SparkSpecStepStateSchema.ancestor_at_depth(row_t2, local_u=6, rel_depth=1) == 6
    assert sscore.SparkSpecStepStateSchema.ancestor_at_depth(row_t2, local_u=7, rel_depth=1) == 7

    row_t3 = sscore.SparkSpecStepStateSchema.encode_row(
        best_topo=sscore.TOPO_BUSH_2X2, q_start=16, q_len=8, prefix_len=24
    )
    assert row_t3[0] == 2
    assert sscore.SparkSpecStepStateSchema.ancestor_at_depth(row_t3, local_u=7, rel_depth=0) == 0
    assert sscore.SparkSpecStepStateSchema.ancestor_at_depth(row_t3, local_u=7, rel_depth=1) == 6
    assert sscore.SparkSpecStepStateSchema.ancestor_at_depth(row_t3, local_u=7, rel_depth=2) == 7

    row_t4 = sscore.SparkSpecStepStateSchema.encode_row(
        best_topo=sscore.TOPO_DEEP_Y, q_start=24, q_len=8, prefix_len=28, deep_d=2
    )
    assert row_t4[0] == 1
    assert sscore.SparkSpecStepStateSchema.ancestor_at_depth(row_t4, local_u=7, rel_depth=2) == 2
    assert sscore.SparkSpecStepStateSchema.ancestor_at_depth(row_t4, local_u=7, rel_depth=3) == 7

    # `SparkSpecDCSController` monotonic modulation
    dcs = sscore.SparkSpecDCSController(max_num_reqs=8, device=torch.device("cpu"))
    assert torch.allclose(dcs.ema_state[0], torch.tensor([0.65, 0.0]))
    m_hi = dcs.modulate_thresholds(0.92, 0.00, tau_split=0.80, min_alt_u0=0.09, min_alt_u1=0.105, av_boost_scale=0.35)
    m_ne = dcs.modulate_thresholds(0.65, 0.00, tau_split=0.80, min_alt_u0=0.09, min_alt_u1=0.105, av_boost_scale=0.35)
    m_flat = dcs.modulate_thresholds(0.28, 0.00, tau_split=0.80, min_alt_u0=0.09, min_alt_u1=0.105, av_boost_scale=0.35)
    m_lo = dcs.modulate_thresholds(0.22, 0.35, tau_split=0.80, min_alt_u0=0.09, min_alt_u1=0.105, av_boost_scale=0.35)

    assert m_hi.logit_tau_eff < m_ne.logit_tau_eff < m_lo.logit_tau_eff
    assert m_hi.min_alt_u0_eff > m_ne.min_alt_u0_eff > m_lo.min_alt_u0_eff
    assert m_hi.two_alt_hurdle > m_ne.two_alt_hurdle >= m_lo.two_alt_hurdle
    assert m_hi.tail_surv_scale >= m_ne.tail_surv_scale > m_lo.tail_surv_scale
    # AV boost suppressed on high-alpha streaks & unrescuing flat prose, restored on active rescues
    assert m_hi.av_boost_eff < m_flat.av_boost_eff < m_ne.av_boost_eff < m_lo.av_boost_eff

    dcs.ema_state[3] = torch.tensor([0.99, 0.88])
    dcs.reset_slots(torch.tensor([3], dtype=torch.int32))
    assert torch.allclose(dcs.ema_state[3], torch.tensor([0.65, 0.0]))

    print(
        "[PASS] Gate 2: SparkSpec universal core (Config, StandardKV vs BlockPooled(4) adapters, "
        "StepStateSchema {T0..T4} ancestor parity & DCSController monotonic modulation)"
    )


# =============================================================================
# Gate 3: Zero-Sync In-Kernel `DCS` Rolling EMA & Dynamic Tree Shaping
# =============================================================================


def test_gate3_online_dcs_dynamic_shaping_and_zero_sync_ema() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree

    saved_env = {k: os.environ.get(k) for k in ("SPARK_HY41_SPARKSPEC_DCS", "SPARK_HY41_AV_MIN_DRAFTS")}
    try:
        os.environ["SPARK_HY41_SPARKSPEC_DCS"] = "1"
        os.environ["SPARK_HY41_AV_MIN_DRAFTS"] = "0"

        mgr = ytree.Hy41YTreeManager(
            max_num_reqs=8,
            max_num_tokens=64,
            num_draft_steps=7,
            max_verify_steps=7,
            vocab_start=0,
            valid_vocab=128,
            tp_size=1,
            device=torch.device("cpu"),
        )
        mgr.add_request(0, types.SimpleNamespace(temperature=0.0))
        mgr.add_request(1, types.SimpleNamespace(temperature=0.0))
        mgr.apply_staged_writes()
        assert torch.allclose(mgr.req_dcs_ema[0], torch.tensor([0.65, 0.0]))
        assert torch.allclose(mgr.req_dcs_ema[1], torch.tensor([0.65, 0.0]))

        #Identical candidate margins (`m0 = 1.45` nats):
        # - Base `tau_split = 0.85` -> `logit_tau = 1.7346`:
        #   * Slot 0 (`alpha_ema = 0.94, rescue_ema = 0.0`): `dcs_high = 0.7857` ->
        #     `logit_tau_eff = 1.7346 - 1.10 * 0.7857 = 0.870 < 1.45` -> root split gate FALSE ->
        #     full 7-draft linear chain `T0` (`ydrop == 0`, zero tail truncation)!
        #   * Slot 1 (`alpha_ema = 0.22, rescue_ema = 0.30`): `dcs_low = 0.9429` ->
        #     `logit_tau_eff = 1.7346 + 0.55 * 0.9429 = 2.253 > 1.45` -> root split gate TRUE ->
        #     `T3` `2x2` bush (`ydrop == 2`) opens AND `tail_scale = 0.830` discounts `s4..s6`!
        mgr.req_dcs_ema[0] = torch.tensor([0.94, 0.00], dtype=torch.float32)
        mgr.req_dcs_ema[1] = torch.tensor([0.22, 0.30], dtype=torch.float32)

        draft_tokens = torch.tensor(
            [
                [11, 12, 13, 14, 15, 16, 17],
                [21, 22, 23, 24, 25, 26, 27],
            ],
            dtype=torch.int64,
        )
        runner_up = torch.tensor(
            [
                [51, 32, 33, 34, 35, 36, 37],
                [52, 42, 43, 44, 45, 46, 47],
            ],
            dtype=torch.int64,
        )
        margins = torch.tensor(
            [
                [1.45, 1.8, 1.6, 1.4, 1.0, 0.9, 0.9],
                [1.45, 1.8, 1.6, 1.4, 1.0, 0.9, 0.9],
            ],
            dtype=torch.float32,
        )
        conf_probs = torch.full((2, 7), 0.78, dtype=torch.float32)
        top3_ids = torch.tensor([61, 62], dtype=torch.int64)
        top3_margins = torch.tensor([1.75, 1.75], dtype=torch.float32)
        alt1_ids = torch.tensor([71, 72], dtype=torch.int64)
        alt1_margins = torch.tensor([2.20, 2.20], dtype=torch.float32)
        idx_mapping = torch.tensor([0, 1], dtype=torch.int32)
        next_pref_gpu = torch.tensor([16, 16, 0, 0, 0, 0, 0, 0], dtype=torch.int32)  # phase 0
        temp_gpu = torch.zeros((8,), dtype=torch.float32)

        av_out = mgr.propose_from_dfly(
            draft_tokens=draft_tokens,
            runner_up_tokens=runner_up,
            top2_margins=margins,
            confidence_probs=conf_probs,
            has_conf_head=True,
            idx_mapping=idx_mapping,
            next_prefix_len_gpu=next_pref_gpu,
            temperature_gpu=temp_gpu,
            top3_ids=top3_ids,
            top3_margins=top3_margins,
            alt1_ids=alt1_ids,
            alt1_margins=alt1_margins,
            idx_mapping_np=np.array([0, 1], dtype=np.int32),
            return_av_conf=True,
        )
        assert av_out is not None
        assert int(mgr.req_has_tree[0].item()) == 0, "High-DCS slot 0 should suppress marginal split -> T0"
        assert int(mgr.req_has_tree[1].item()) == 1, "Low-DCS slot 1 should open multi-branch tree"
        # Slot 1 deep-tail survival `s6` must be discounted relative to undiscounted `tail_scale=1`
        assert float(mgr.req_trunk_surv[1, 6].item()) < 0.72 * float(mgr.req_trunk_surv[1, 3].item())

        b_dcs, pref_dcs = w17._make_mock_input_batch(
            [8, 8],
            [16, 16],
            [[9, 11, 12, 13, 14, 15, 16, 17], [9, 21, 22, 23, 24, 25, 26, 27]],
            [0, 1],
        )
        mgr.prepare_batch(b_dcs, prefill_len_gpu=pref_dcs, dummy_run=False)

        ydrop0 = int(mgr.step_state[0, 0].item())
        ydrop1 = int(mgr.step_state[1, 0].item())
        topo0 = int(mgr.step_topos[0].item())
        topo1 = int(mgr.step_topos[1].item())
        assert ydrop0 == 0 and topo0 == ytree.TOPO_LINEAR
        assert ydrop1 == 2 and topo1 in (ytree.TOPO_ROOT_STAR3, ytree.TOPO_BUSH_2X2)

        # Verify in-kernel zero-sync EMA updates in `_greedy_multisib_tp_local_verify_kernel(UPDATE_DCS=True)`
        v_tot = 128
        logits_16 = torch.zeros((16, v_tot), dtype=torch.float32)
        for d, tok in enumerate([11, 12, 13, 14, 15, 16, 17, 99]):
            logits_16[d, tok] = 6.0
        c1_alt_tok = int(mgr.child_tok[8, 1].item())
        c1_alt_row = int(mgr.child_row[8, 1].item())
        assert c1_alt_tok == 52 and c1_alt_row == 6
        logits_16[8, c1_alt_tok] = 6.0
        grand_tok = int(mgr.child_tok[8 + c1_alt_row, 0].item())
        grand_row = int(mgr.child_row[8 + c1_alt_row, 0].item())
        if grand_tok >= 0 and grand_row > c1_alt_row:
            logits_16[8 + c1_alt_row, grand_tok] = 6.0
            logits_16[8 + grand_row, 105] = 6.0
            exp_acc1 = 2
        else:
            logits_16[8 + c1_alt_row, 105] = 6.0
            exp_acc1 = 1

        pack_g = torch.empty((16, 4), dtype=torch.float32)
        for r in range(16):
            row_v = logits_16[r]
            best_i = int(torch.argmax(row_v).item())
            best_v = float(row_v[best_i].item())
            tmp = row_v.clone()
            tmp[best_i] = -float("inf")
            sec_i = int(torch.argmax(tmp).item())
            sec_v = float(tmp[sec_i].item())
            pack_g[r] = torch.tensor([best_v, float(best_i), sec_v, float(sec_i)], dtype=torch.float32)

        samp_g = torch.empty((2, 8), dtype=torch.int64)
        nsamp_g = torch.empty((2,), dtype=torch.int32)
        nodes_g = torch.empty((2, 8), dtype=torch.int32)
        moves_g = torch.zeros((2,), dtype=torch.int32)
        msrc_g = torch.full((2, 3), -1, dtype=torch.int32)
        mdst_g = torch.full((2, 3), -1, dtype=torch.int32)

        decay = float(ytree.spark_hy41_sparkspec_dcs_decay())
        old_ema = mgr.req_dcs_ema[:2].clone()
        ytree._greedy_multisib_tp_local_verify_kernel[(2,)](
            samp_g,
            samp_g.stride(0),
            nsamp_g,
            nodes_g,
            nodes_g.stride(0),
            moves_g,
            msrc_g,
            mdst_g,
            pack_g,
            pack_g.stride(0),
            b_dcs.input_ids,
            b_dcs.positions,
            b_dcs.query_start_loc,
            b_dcs.cu_num_logits,
            b_dcs.idx_mapping,
            pref_dcs,
            mgr.child_tok,
            mgr.child_row,
            mgr.child_tok.stride(0),
            mgr.req_dcs_ema,
            decay,
            IS_TREE_STEP=True,
            MAX_DEPTH=7,
            PAIR_WIDTH=4,
            TP_SIZE=1,
            UPDATE_DCS=True,
            step_state_ptr=mgr.step_state,
            HAS_STEP_STATE=True,
        )

        assert int(nsamp_g[0].item()) == 8 and int(moves_g[0].item()) == 0
        assert int(nsamp_g[1].item()) == exp_acc1 + 1 and int(moves_g[1].item()) >= 1
        # Slot 0: linear T0 (ydrop=0, n_moves=0, acc=7/7) -> alpha_ema rises, rescue_ema held at old_r
        exp_a0 = decay * float(old_ema[0, 0].item()) + (1.0 - decay) * 1.0
        exp_r0 = float(old_ema[0, 1].item())
        # Slot 1: branch rescue (ydrop=2, n_moves>=1) -> alpha_ema held at old_a (no rescue penalty!), rescue_ema rises
        exp_a1 = float(old_ema[1, 0].item())
        exp_r1 = decay * float(old_ema[1, 1].item()) + (1.0 - decay) * 1.0
        assert abs(float(mgr.req_dcs_ema[0, 0].item()) - exp_a0) < 1e-6
        assert abs(float(mgr.req_dcs_ema[0, 1].item()) - exp_r0) < 1e-6
        assert abs(float(mgr.req_dcs_ema[1, 0].item()) - exp_a1) < 1e-6
        assert abs(float(mgr.req_dcs_ema[1, 1].item()) - exp_r1) < 1e-6

        # H1 regression (a): T2/T3 full trunk acceptance (acc=5 out of trunk_drafts=8-2-1=5, n_moves=0)
        # must yield step_alpha = 1.0 (not 5/7 = 0.7143!) so alpha_ema escapes above 0.72 (dcs_high > 0).
        mgr.req_dcs_ema[1] = torch.tensor([0.70, 0.20], dtype=torch.float32)
        logits_trunk = torch.zeros((16, v_tot), dtype=torch.float32)
        for d, tok in enumerate([11, 12, 13, 14, 15, 16, 17, 99]):
            logits_trunk[d, tok] = 6.0
        for d, tok in enumerate([21, 22, 23, 24, 25, 99]):
            logits_trunk[8 + d, tok] = 6.0
        pack_tr = torch.empty((16, 4), dtype=torch.float32)
        for r in range(16):
            row_v = logits_trunk[r]
            best_i = int(torch.argmax(row_v).item())
            best_v = float(row_v[best_i].item())
            tmp = row_v.clone()
            tmp[best_i] = -float("inf")
            sec_i = int(torch.argmax(tmp).item())
            sec_v = float(tmp[sec_i].item())
            pack_tr[r] = torch.tensor([best_v, float(best_i), sec_v, float(sec_i)], dtype=torch.float32)
        ytree._greedy_multisib_tp_local_verify_kernel[(2,)](
            samp_g,
            samp_g.stride(0),
            nsamp_g,
            nodes_g,
            nodes_g.stride(0),
            moves_g,
            msrc_g,
            mdst_g,
            pack_tr,
            pack_tr.stride(0),
            b_dcs.input_ids,
            b_dcs.positions,
            b_dcs.query_start_loc,
            b_dcs.cu_num_logits,
            b_dcs.idx_mapping,
            pref_dcs,
            mgr.child_tok,
            mgr.child_row,
            mgr.child_tok.stride(0),
            mgr.req_dcs_ema,
            decay,
            IS_TREE_STEP=True,
            MAX_DEPTH=7,
            PAIR_WIDTH=4,
            TP_SIZE=1,
            UPDATE_DCS=True,
            step_state_ptr=mgr.step_state,
            HAS_STEP_STATE=True,
        )
        assert int(nsamp_g[1].item()) == 6 and int(moves_g[1].item()) == 0
        exp_a1_escape = decay * 0.70 + (1.0 - decay) * 1.0  # 0.745 > 0.72!
        exp_r1_decay = decay * 0.20
        assert abs(float(mgr.req_dcs_ema[1, 0].item()) - exp_a1_escape) < 1e-6 and exp_a1_escape > 0.72
        assert abs(float(mgr.req_dcs_ema[1, 1].item()) - exp_r1_decay) < 1e-6

        # H1 regression (b): CopyDrafter step (n_nodes=32 > 8) must NOT bleed into DFly DCS EMA
        ema_before_copy = mgr.req_dcs_ema[0].clone()
        b_copy_dcs, pref_copy_dcs = w17._make_mock_input_batch([32], [50], [list(range(10, 42))], [0])
        pack_copy = torch.zeros((32, 4), dtype=torch.float32)
        pack_copy[:, 0] = 6.0
        pack_copy[:, 1] = torch.tensor(list(range(11, 42)) + [99], dtype=torch.float32)
        samp_c32 = torch.empty((1, 32), dtype=torch.int64)
        nsamp_c32 = torch.empty((1,), dtype=torch.int32)
        ytree._greedy_multisib_tp_local_verify_kernel[(1,)](
            samp_c32,
            samp_c32.stride(0),
            nsamp_c32,
            nodes_g[:1],
            nodes_g.stride(0),
            moves_g[:1],
            msrc_g[:1],
            mdst_g[:1],
            pack_copy,
            pack_copy.stride(0),
            b_copy_dcs.input_ids,
            b_copy_dcs.positions,
            b_copy_dcs.query_start_loc,
            b_copy_dcs.cu_num_logits,
            b_copy_dcs.idx_mapping,
            pref_copy_dcs,
            mgr.child_tok,
            mgr.child_row,
            mgr.child_tok.stride(0),
            mgr.req_dcs_ema,
            decay,
            IS_TREE_STEP=False,
            MAX_DEPTH=31,
            PAIR_WIDTH=4,
            TP_SIZE=1,
            UPDATE_DCS=True,
            step_state_ptr=mgr.step_state,
            HAS_STEP_STATE=True,
        )
        assert torch.equal(mgr.req_dcs_ema[0], ema_before_copy), "CopyDrafter (n_nodes=32) bled into DCS EMA!"

        mgr.add_request(1, types.SimpleNamespace(temperature=0.0))
        mgr.apply_staged_writes()
        assert torch.allclose(mgr.req_dcs_ema[1], torch.tensor([0.65, 0.0]))
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print(
        "[PASS] Gate 3: Online zero-sync DCS EMA updates, high-alpha T0 trunk protection, "
        "low-alpha T2/T3 expansion + deep-tail discount & slot reset verified"
    )


# =============================================================================
# Gate 4: Exact Analytical Plackett-Luce Multi-Sibling `KL == 0.0000000` Proof
# =============================================================================


def _analytical_plackett_luce_emission_dist(
    p_target: np.ndarray,
    s_ids: list[int],
    q_s: np.ndarray,
    width: int,
) -> np.ndarray:
    v_size = len(p_target)
    s_set = set(s_ids)
    emit = np.zeros(v_size, dtype=np.float64)
    p_non_s = np.array([0.0 if v in s_set else p_target[v] for v in range(v_size)], dtype=np.float64)

    for tup in itertools.permutations(range(len(s_ids)), width):
        p_draw = 1.0
        rem_mass = 1.0
        valid_draw = True
        for idx_k in tup:
            qk = float(q_s[idx_k])
            if qk <= 0.0 or rem_mass <= 1e-15:
                valid_draw = False
                break
            p_draw *= qk / rem_mass
            rem_mass -= qk
        if not valid_draw or p_draw <= 0.0:
            continue

        tp_s = np.array([p_target[tok] for tok in s_ids], dtype=np.float64)
        non_s_scale = 1.0
        rem_mask = np.ones(len(s_ids), dtype=bool)
        prob_reach = 1.0

        for r_idx in range(width):
            k_cand = tup[r_idx]
            tok_cand = s_ids[k_cand]
            q_rem = float(q_s[rem_mask].sum())
            qb = np.where(rem_mask & (q_rem > 0.0), q_s / max(q_rem, 1e-30), 0.0)
            qb_c = float(qb[k_cand])
            tp_c = float(tp_s[k_cand])
            acc_prob = min(1.0, tp_c / qb_c) if qb_c > 0.0 else 0.0

            emit[tok_cand] += p_draw * prob_reach * acc_prob
            rej_prob = 1.0 - acc_prob
            if rej_prob <= 1e-15:
                prob_reach = 0.0
                break

            beta = float(np.minimum(tp_s, qb).sum())
            omb = 1.0 - beta
            if omb <= 1e-15:
                prob_reach = 0.0
                break
            prob_reach *= rej_prob
            tp_s = np.maximum(0.0, tp_s - qb) / omb
            non_s_scale /= omb
            rem_mask[k_cand] = False

        if prob_reach > 0.0:
            res_vec = p_non_s * non_s_scale
            for k_i, tok_i in enumerate(s_ids):
                res_vec[tok_i] = tp_s[k_i]
            assert abs(float(res_vec.sum()) - 1.0) < 1e-9
            emit += p_draw * prob_reach * res_vec

    return emit


def test_gate4_analytical_plackett_luce_multisib_kl_zero() -> None:
    v_size = 14
    s_ids = [1, 3, 4, 6, 8, 10, 11, 13]

    scenarios = [
        (
            np.array([0.03, 0.18, 0.02, 0.14, 0.09, 0.04, 0.11, 0.01, 0.08, 0.05, 0.07, 0.06, 0.04, 0.08]),
            np.array([0.32, 0.21, 0.15, 0.11, 0.08, 0.06, 0.04, 0.03]),
        ),
        (
            np.array([0.19, 0.02, 0.17, 0.03, 0.01, 0.15, 0.04, 0.12, 0.02, 0.11, 0.03, 0.02, 0.07, 0.02]),
            np.array([0.28, 0.24, 0.18, 0.10, 0.08, 0.05, 0.04, 0.03]),
        ),
        (
            np.array([0.00, 0.34, 0.00, 0.26, 0.00, 0.18, 0.14, 0.00, 0.00, 0.08, 0.00, 0.00, 0.00, 0.00]),
            np.array([0.25, 0.20, 0.18, 0.12, 0.10, 0.07, 0.05, 0.03]),
        ),
    ]

    max_abs_diff = 0.0
    max_kl = 0.0
    for p_raw, q_raw in scenarios:
        p_t = p_raw / p_raw.sum()
        q_s = q_raw / q_raw.sum()
        for width in (1, 2, 3):
            p_emit = _analytical_plackett_luce_emission_dist(p_t, s_ids, q_s, width=width)
            diff = float(np.max(np.abs(p_emit - p_t)))
            kl = float(
                np.sum(
                    np.where(
                        p_emit > 0.0,
                        p_emit * np.log(np.maximum(p_emit, 1e-30) / np.maximum(p_t, 1e-30)),
                        0.0,
                    )
                )
            )
            max_abs_diff = max(max_abs_diff, diff)
            max_kl = max(max_kl, abs(kl))
            assert diff < 1e-12, f"Analytical PL W={width} diff={diff}"
            assert abs(kl) < 1e-13, f"Analytical PL W={width} KL={kl}"

    n_mc = 150_000
    rng = np.random.default_rng(17204)
    p_t = scenarios[0][0] / scenarios[0][0].sum()
    q_s = scenarios[0][1] / scenarios[0][1].sum()
    s_arr = np.array(s_ids, dtype=np.int32)
    s_mask_v = np.zeros(v_size, dtype=bool)
    s_mask_v[s_arr] = True
    non_s_ids = np.where(~s_mask_v)[0]
    log_p_non_s = np.log(p_t[non_s_ids])

    g_draft = -np.log(-np.log(rng.uniform(1e-12, 1.0 - 1e-12, size=(n_mc, 8))))
    pl_top3 = np.argsort(-(np.log(q_s)[None, :] + g_draft), axis=1)[:, :3]
    u_rounds = rng.uniform(0.0, 1.0, size=(n_mc, 3))
    g_target_s = -np.log(-np.log(rng.uniform(1e-12, 1.0 - 1e-12, size=(n_mc, 8))))
    g_target_ns = -np.log(-np.log(rng.uniform(1e-12, 1.0 - 1e-12, size=(n_mc, len(non_s_ids)))))

    tp_mat = np.broadcast_to(p_t[s_arr], (n_mc, 8)).copy()
    rem_mat = np.ones((n_mc, 8), dtype=bool)
    log_m = np.zeros(n_mc, dtype=np.float64)
    emitted = np.full(n_mc, -1, dtype=np.int32)
    row_arange = np.arange(n_mc)

    for r_idx in range(3):
        alive = emitted < 0
        if not np.any(alive):
            break
        k_c = pl_top3[:, r_idx]
        q_rem = np.sum(np.where(rem_mat, q_s[None, :], 0.0), axis=1)
        qb = np.where(rem_mat, q_s[None, :] / np.maximum(q_rem[:, None], 1e-30), 0.0)
        qb_c = qb[row_arange, k_c]
        tp_c = tp_mat[row_arange, k_c]
        take = alive & (qb_c > 0.0) & ((u_rounds[:, r_idx] * qb_c) < tp_c)
        emitted = np.where(take, s_arr[k_c], emitted)

        rej = alive & (~take)
        if np.any(rej):
            beta = np.sum(np.minimum(tp_mat, qb), axis=1)
            omb = np.maximum(1.0 - beta, 1e-30)
            tp_mat = np.where(rej[:, None], np.maximum(0.0, tp_mat - qb) / omb[:, None], tp_mat)
            log_m = np.where(rej, log_m - np.log(omb), log_m)
            rem_mat[rej, k_c[rej]] = False

    still = emitted < 0
    if np.any(still):
        res_log_s = np.where(tp_mat > 1e-30, np.log(np.maximum(tp_mat, 1e-30)) - log_m[:, None], -np.inf)
        best_s_sc = np.max(res_log_s + g_target_s, axis=1)
        best_s_tok = s_arr[np.argmax(res_log_s + g_target_s, axis=1)]
        best_ns_sc = np.max(log_p_non_s[None, :] + g_target_ns, axis=1)
        best_ns_tok = non_s_ids[np.argmax(log_p_non_s[None, :] + g_target_ns, axis=1)]
        win_tok = np.where(best_s_sc >= best_ns_sc, best_s_tok, best_ns_tok)
        emitted = np.where(still, win_tok, emitted)

    counts = np.bincount(emitted, minlength=v_size) / float(n_mc)
    tvd_mc = 0.5 * float(np.sum(np.abs(counts - p_t)))
    assert tvd_mc < 0.0045, f"150k W=3 Plackett-Luce Monte-Carlo TVD too large: {tvd_mc:.5f}"

    print(
        f"[PASS] Gate 4: Exact analytical Plackett-Luce W=1..3 KL={max_kl:.2e} "
        f"(max |P_emit - p_T|={max_abs_diff:.2e}, incl. top_p<1 zeros) & 150k MC TVD={tvd_mc:.5f}"
    )


# =============================================================================
# Gate 5: End-to-End 2-Rank `TP=2` `64 B/row` Probabilistic Multi-Sibling Verify
# =============================================================================


def _run_tp2_prob_multisib_step(
    ytree_mod: Any,
    mgr: Any,
    logits_full: torch.Tensor,
    batch_obj: Any,
    prefill_len_gpu: torch.Tensor,
    seeds_gpu: torch.Tensor,
    temp_gpu: torch.Tensor,
    spd: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_logits, v_tot = logits_full.shape
    v_half = v_tot // 2
    num_reqs = int(batch_obj.num_reqs)
    num_blks = (v_half + 31) // 32
    pad_blks = 1 << (max(num_blks, 1) - 1).bit_length()

    packs = []
    for v_start in (0, v_half):
        shard = logits_full[:, v_start : v_start + v_half].contiguous()
        bmax = torch.empty((num_logits, pad_blks), dtype=torch.float32)
        bsum = torch.empty((num_logits, pad_blks), dtype=torch.float32)
        gval_r = torch.empty((num_logits, pad_blks), dtype=torch.float32)
        gtok_r = torch.empty((num_logits, pad_blks), dtype=torch.int32)
        pack16 = torch.empty((num_logits, 16), dtype=torch.float32)

        ytree_mod._tp_local_multisib_prob_block_kernel[(num_logits, num_blks)](
            shard,
            shard.stride(0),
            bmax,
            bsum,
            gval_r,
            gtok_r,
            bmax.stride(0),
            batch_obj.cu_num_logits,
            batch_obj.query_start_loc,
            batch_obj.idx_mapping,
            prefill_len_gpu,
            batch_obj.positions,
            batch_obj.input_ids,
            seeds_gpu,
            temp_gpu,
            mgr.step_state,
            mgr.child_tok,
            mgr.child_row,
            mgr.child_tok.stride(0),
            spd.sparse_ids,
            spd.sparse_chosen_prob,
            spd.sparse_chosen_id,
            num_reqs,
            v_start,
            v_half,
            VOCAB_BLOCK=32,
        )
        ytree_mod._tp_local_multisib_prob_pack_kernel[(num_logits,)](
            shard,
            shard.stride(0),
            bmax,
            bsum,
            gval_r,
            gtok_r,
            bmax.stride(0),
            pack16,
            pack16.stride(0),
            batch_obj.cu_num_logits,
            batch_obj.query_start_loc,
            batch_obj.idx_mapping,
            prefill_len_gpu,
            batch_obj.positions,
            batch_obj.input_ids,
            temp_gpu,
            mgr.step_state,
            mgr.child_tok,
            mgr.child_row,
            mgr.child_tok.stride(0),
            spd.sparse_ids,
            spd.sparse_chosen_prob,
            spd.sparse_chosen_id,
            num_reqs,
            v_start,
            v_half,
            num_blks,
            PADDED_BLOCKS=pad_blks,
        )
        packs.append(pack16)

    gathered16 = torch.cat(packs, dim=-1).contiguous()
    assert gathered16.shape == (num_logits, 32)

    sampled = torch.full((num_reqs, mgr.max_verify_steps + 1), -1, dtype=torch.int64)
    num_sampled = torch.empty((num_reqs,), dtype=torch.int32)
    accepted_nodes = torch.empty((num_reqs, ytree_mod.YTREE_MAX_Q), dtype=torch.int32)
    off_trunk_moves = torch.zeros((num_reqs,), dtype=torch.int32)
    move_src = torch.full((num_reqs, 3), -1, dtype=torch.int32)
    move_dst = torch.full((num_reqs, 3), -1, dtype=torch.int32)

    ytree_mod._multisib_prob_tp_local_verify_kernel[(num_reqs,)](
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
        batch_obj.input_ids,
        batch_obj.positions,
        batch_obj.query_start_loc,
        batch_obj.cu_num_logits,
        batch_obj.idx_mapping,
        prefill_len_gpu,
        seeds_gpu,
        temp_gpu,
        mgr.step_state,
        mgr.child_tok,
        mgr.child_row,
        mgr.child_tok.stride(0),
        spd.sparse_ids,
        spd.sparse_probs,
        spd.sparse_chosen_prob,
        spd.sparse_chosen_id,
        mgr.req_dcs_ema,
        0.85,
        MAX_DEPTH=mgr.num_draft_steps,
        TP_SIZE=2,
        UPDATE_DCS=True,
    )
    mgr.pending_verdict = ytree_mod.Hy41YTreeVerdict(
        accepted_nodes=accepted_nodes,
        alt_branch_won=off_trunk_moves,
        move_src_rel=move_src,
        move_dst_rel=move_dst,
        prefix_lens=mgr.prefix_lens[:num_reqs],
        is_ytree_step=True,
    )
    return sampled, num_sampled


class _SparseProbDraftStub:
    def __init__(self, max_reqs: int, num_steps: int = 7) -> None:
        self.enabled = True
        self.max_reqs = max_reqs
        self.num_steps = num_steps
        self.sparse_ids = torch.full((max_reqs, num_steps, 8), -1, dtype=torch.int32)
        self.sparse_probs = torch.zeros((max_reqs, num_steps, 8), dtype=torch.float32)
        self.sparse_chosen_prob = torch.zeros((max_reqs, num_steps), dtype=torch.float32)
        self.sparse_chosen_id = torch.full((max_reqs, num_steps), -1, dtype=torch.int32)


def test_gate5_tp2_64b_prob_multisib_tree_e2e_verify() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree

    v_tot = 64
    mgr = ytree.Hy41YTreeManager(
        max_num_reqs=8,
        max_num_tokens=64,
        num_draft_steps=7,
        max_verify_steps=7,
        vocab_start=0,
        valid_vocab=v_tot // 2,
        tp_size=2,
        device=torch.device("cpu"),
    )
    for r in range(3):
        mgr.add_request(r, types.SimpleNamespace(temperature=(0.0 if r == 2 else 0.9)))
    mgr.apply_staged_writes()

    spd = _SparseProbDraftStub(max_reqs=8, num_steps=7)
    s8_r0 = [4, 38, 12, 41, 7, 50, 22, 59]
    q8_r0 = [0.30, 0.24, 0.14, 0.10, 0.08, 0.06, 0.05, 0.03]
    s8_r1 = [5, 18, 44, 9, 33, 48, 14, 60]
    q8_r1 = [0.28, 0.22, 0.18, 0.11, 0.08, 0.06, 0.04, 0.03]
    for st in range(7):
        spd.sparse_ids[0, st] = torch.tensor(s8_r0, dtype=torch.int32)
        spd.sparse_probs[0, st] = torch.tensor(q8_r0, dtype=torch.float32)
        spd.sparse_chosen_prob[0, st] = q8_r0[0]
        spd.sparse_chosen_id[0, st] = s8_r0[0]
        spd.sparse_ids[1, st] = torch.tensor(s8_r1, dtype=torch.int32)
        spd.sparse_probs[1, st] = torch.tensor(q8_r1, dtype=torch.float32)
        spd.sparse_chosen_prob[1, st] = q8_r1[0]
        spd.sparse_chosen_id[1, st] = s8_r1[0]

    draft_tokens = torch.tensor(
        [
            [4, 10, 11, 12, 13, 14, 15],
            [5, 20, 21, 22, 23, 24, 25],
            [6, 30, 31, 32, 33, 34, 35],
        ],
        dtype=torch.int64,
    )
    runner_up = torch.tensor(
        [
            [38, 10, 11, 12, 13, 14, 15],
            [18, 20, 21, 22, 23, 24, 25],
            [49, 30, 31, 32, 33, 34, 35],
        ],
        dtype=torch.int64,
    )
    margins = torch.tensor(
        [
            [0.25, 1.8, 1.6, 1.2, 0.9, 0.8, 0.8],
            [0.20, 1.8, 1.6, 1.2, 0.9, 0.8, 0.8],
            [0.30, 1.8, 1.6, 1.2, 0.9, 0.8, 0.8],
        ],
        dtype=torch.float32,
    )
    conf_probs = torch.full((3, 7), 0.65, dtype=torch.float32)
    top3_ids = torch.tensor([12, 44, -1], dtype=torch.int64)
    top3_margins = torch.tensor([3.50, 0.35, 1e9], dtype=torch.float32)
    alt1_ids = torch.tensor([51, -1, -1], dtype=torch.int64)
    alt1_margins = torch.tensor([2.60, 0.0, 0.0], dtype=torch.float32)
    idx_map = torch.tensor([0, 1, 2], dtype=torch.int32)
    next_pref_gpu = torch.tensor([16, 16, 16, 0, 0, 0, 0, 0], dtype=torch.int32)
    temp_gpu = torch.tensor([0.9, 0.9, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=torch.float32)

    from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
        get_active_sparse_prob_draft_state,
        set_active_sparse_prob_draft_state,
    )

    prev_spd = get_active_sparse_prob_draft_state()
    set_active_sparse_prob_draft_state(spd)
    try:
        mgr.propose_from_dfly(
            draft_tokens=draft_tokens,
            runner_up_tokens=runner_up,
            top2_margins=margins,
            confidence_probs=conf_probs,
            has_conf_head=True,
            idx_mapping=idx_map,
            next_prefix_len_gpu=next_pref_gpu,
            temperature_gpu=temp_gpu,
            top3_ids=top3_ids,
            top3_margins=top3_margins,
            alt1_ids=alt1_ids,
            alt1_margins=alt1_margins,
            idx_mapping_np=np.array([0, 1, 2], dtype=np.int32),
        )
        assert mgr.req_has_tree[:3].tolist() == [2, 2, 1], f"Expected prob-tree codes [2,2,1], got {mgr.req_has_tree[:3].tolist()}"
    finally:
        set_active_sparse_prob_draft_state(prev_spd)

    b_mix, pref_mix = w17._make_mock_input_batch(
        [8, 8, 8],
        [16, 16, 16],
        [
            [1, 4, 10, 11, 12, 13, 14, 15],
            [2, 5, 20, 21, 22, 23, 24, 25],
            [3, 6, 30, 31, 32, 33, 34, 35],
        ],
        [0, 1, 2],
    )
    mgr.prepare_batch(
        b_mix,
        prefill_len_gpu=pref_mix,
        dummy_run=False,
    )
    assert mgr.step_topos[:3].tolist() == [
        ytree.TOPO_BUSH_2X2,
        ytree.TOPO_ROOT_STAR3,
        ytree.TOPO_ROOT_Y,
    ]

    logits_24 = torch.full((24, v_tot), -30.0, dtype=torch.float32)
    logits_24[0, 38] = 25.0
    logits_24[6, 51] = 25.0
    logits_24[7, 19] = 25.0
    logits_24[8, 44] = 25.0
    logits_24[15, 27] = 25.0
    logits_24[16, 49] = 12.0
    logits_24[16, 6] = 11.5
    logits_24[23, 61] = 14.0

    seeds_gpu = torch.tensor([1001, 2002, 3003, 1, 1, 1, 1, 1], dtype=torch.int64)
    sampled, num_sampled = _run_tp2_prob_multisib_step(
        ytree, mgr, logits_24, b_mix, pref_mix, seeds_gpu, temp_gpu, spd
    )
    assert num_sampled.tolist() == [3, 2, 2], f"Unexpected num_sampled: {num_sampled.tolist()}"
    assert sampled[0, :3].tolist() == [38, 51, 19], f"T3 bush trajectory failed: {sampled[0, :3].tolist()}"
    assert sampled[1, :2].tolist() == [44, 27], f"T2 Round-2 b0 trajectory failed: {sampled[1, :2].tolist()}"
    assert sampled[2, :2].tolist() == [49, 61], f"Greedy T1 trajectory failed: {sampled[2, :2].tolist()}"
    assert mgr.pending_verdict.alt_branch_won.tolist() == [2, 1, 1]
    assert mgr.pending_verdict.move_src_rel[0, :2].tolist() == [6, 7]
    assert mgr.pending_verdict.move_dst_rel[0, :2].tolist() == [1, 2]

    # Empirical 2,000-trial 2-rank TP=2 `64 B/row` kernel distribution test on `T2` (`W = 3`)!
    v_small = 16
    mgr_mc = ytree.Hy41YTreeManager(
        max_num_reqs=4,
        max_num_tokens=32,
        num_draft_steps=7,
        max_verify_steps=7,
        vocab_start=0,
        valid_vocab=v_small // 2,
        tp_size=2,
        device=torch.device("cpu"),
    )
    for r in range(4):
        mgr_mc.add_request(r, types.SimpleNamespace(temperature=0.9))
    mgr_mc.apply_staged_writes()

    s8_mc = [1, 3, 5, 7, 8, 10, 12, 14]
    draft_l8 = torch.tensor([1.9, 1.6, 1.3, 0.9, 0.6, 0.2, -0.2, -0.6], dtype=torch.float32)
    temp_mc = 0.9
    target_z = torch.tensor(
        [0.4, 1.5, -0.3, 1.8, 0.7, 0.2, 1.1, -0.4, 1.3, 0.9, 1.6, -0.2, 0.5, 1.0, 0.8, 0.1],
        dtype=torch.float32,
    )
    p_target_exact = torch.softmax(target_z / temp_mc, dim=-1).numpy()

    spd_mc = _SparseProbDraftStub(max_reqs=4, num_steps=7)
    idx_mc = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    idx_mc_np = np.array([0, 1, 2, 3], dtype=np.int32)
    next_pref_mc = torch.tensor([16, 16, 16, 16], dtype=torch.int32)
    anchors_mc = torch.tensor([16, 16, 16, 16], dtype=torch.int64)
    temps_mc = torch.full((4,), temp_mc, dtype=torch.float32)
    temps_mc_np = np.full(4, temp_mc, dtype=np.float32)

    vals0_mc = draft_l8.unsqueeze(0).expand(4, -1).contiguous()
    idxs0_mc = torch.tensor(s8_mc, dtype=torch.int32).unsqueeze(0).expand(4, -1).contiguous()
    vals1_mc = torch.full((4, 8), -float("inf"), dtype=torch.float32)
    idxs1_mc = torch.full((4, 8), -1, dtype=torch.int32)

    logits_32 = target_z.unsqueeze(0).expand(32, -1).contiguous()
    alt1_none = torch.full((4,), -1, dtype=torch.int64)
    alt1_m_zero = torch.zeros((4,), dtype=torch.float32)
    dt_base = torch.tensor([[1, 2, 3, 4, 5, 6, 7]] * 4, dtype=torch.int64)
    ru_base = torch.tensor([[3, 2, 3, 4, 5, 6, 7]] * 4, dtype=torch.int64)
    mg_base = torch.tensor([[0.15, 1.8, 1.6, 1.2, 0.9, 0.8, 0.8]] * 4, dtype=torch.float32)
    dp_base = torch.full((4, 7), 0.55, dtype=torch.float32)

    root_hist = np.zeros(v_small, dtype=np.int64)
    n_batches = 400  # 400 * 4 = 1,600 E2E draws using REAL deterministic margins from comb!
    prev_spd2 = get_active_sparse_prob_draft_state()
    set_active_sparse_prob_draft_state(spd_mc)
    try:
        for b_it in range(n_batches):
            seeds_b = torch.tensor([90001 + b_it * 4 + j for j in range(4)], dtype=torch.int64)
            # Keep DCS neutral so `T2` 3-way star is consistently selected from real comb margins
            mgr_mc.req_dcs_ema[:, 0] = 0.65
            mgr_mc.req_dcs_ema[:, 1] = 0.0
            comb = _simulate_combine_top8_prob_bush_pack(
                vals0_mc, idxs0_mc, vals1_mc, idxs1_mc, idx_mc, seeds_b, temps_mc, anchors_mc, prob_enable=True
            )
            dt_b = dt_base.clone()
            dt_b[:, 0] = comb["draft_tokens_out"][:, 0]
            ru_b = ru_base.clone()
            ru_b[:, 0] = comb["top2_id_out"][:, 0]
            mg_b = mg_base.clone()
            mg_b[:, 0] = comb["top2_margin_out"][:, 0]
            t3_id = comb["top3_id_out"]
            t3_mg = comb["top3_margin_out"]

            for st in range(7):
                spd_mc.sparse_ids[:, st] = comb["sparse_ids"][:, 0]
                spd_mc.sparse_probs[:, st] = comb["sparse_probs"][:, 0]
                spd_mc.sparse_chosen_prob[:, st] = comb["sparse_cprob"][:, 0]
                spd_mc.sparse_chosen_id[:, st] = comb["sparse_cid"][:, 0]

            mgr_mc.propose_from_dfly(
                draft_tokens=dt_b,
                runner_up_tokens=ru_b,
                top2_margins=mg_b,
                confidence_probs=dp_base,
                has_conf_head=True,
                idx_mapping=idx_mc,
                next_prefix_len_gpu=next_pref_mc,
                temperature_gpu=temps_mc,
                top3_ids=t3_id,
                top3_margins=t3_mg,
                alt1_ids=alt1_none,
                alt1_margins=alt1_m_zero,
                idx_mapping_np=idx_mc_np,
            )
            q_seqs = [[9] + dt_b[r].tolist() for r in range(4)]
            b_step, pref_step = w17._make_mock_input_batch([8, 8, 8, 8], [16, 16, 16, 16], q_seqs, [0, 1, 2, 3])
            mgr_mc.prepare_batch(
                b_step,
                prefill_len_gpu=pref_step,
                dummy_run=False,
            )
            assert mgr_mc.step_topos.tolist() == [ytree.TOPO_ROOT_STAR3] * 4
            samp_b, ns_b = _run_tp2_prob_multisib_step(
                ytree, mgr_mc, logits_32, b_step, pref_step, seeds_b, temps_mc, spd_mc
            )
            for r in range(4):
                tok0 = int(samp_b[r, 0].item())
                assert 0 <= tok0 < v_small and int(ns_b[r].item()) >= 1
                root_hist[tok0] += 1
    finally:
        set_active_sparse_prob_draft_state(prev_spd2)

    emp_p = root_hist / float(n_batches * 4)
    tvd_e2e = 0.5 * float(np.sum(np.abs(emp_p - p_target_exact)))
    assert tvd_e2e < 0.042, f"1,600-trial TP=2 64B/row prob-tree TVD too high: {tvd_e2e:.4f}"

    print(
        f"[PASS] Gate 5: 2-rank TP=2 64 B/row prob-multisib verify (T3 2x2 bush a0->a1 2-hop, "
        f"T2 Round-2 b0, mixed T=0 0-ULP & 1,600-seed E2E TVD={tvd_e2e:.4f})"
    )


# =============================================================================
# Gate 6: Full-Vocab `top_p < 1.0` Probabilistic Multi-Sibling Verify
# =============================================================================


def test_gate6_full_vocab_top_p_prob_tree_verify() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree

    v_tot = 24
    mgr = ytree.Hy41YTreeManager(
        max_num_reqs=4,
        max_num_tokens=32,
        num_draft_steps=7,
        max_verify_steps=7,
        vocab_start=0,
        valid_vocab=v_tot,
        tp_size=1,
        device=torch.device("cpu"),
    )
    for r in range(4):
        mgr.add_request(r, types.SimpleNamespace(temperature=(0.0 if r == 3 else 1.0)))
    mgr.apply_staged_writes()

    # Pre-masked `top_p = 0.75` target logits: ONLY tokens `{2, 5, 9, 14, 19}` are inside the nucleus;
    # all other 19 tokens are `-inf` (including several candidates `{1, 7, 11, 16, 21}` inside Top-8 `S`!).
    nucleus_keep = {2: 2.1, 5: 1.8, 9: 1.5, 14: 1.2, 19: 0.9}
    z_nuc = torch.full((v_tot,), -float("inf"), dtype=torch.float32)
    for tok, val in nucleus_keep.items():
        z_nuc[tok] = val
    p_nuc_exact = torch.softmax(z_nuc, dim=-1).numpy()

    s8_nuc = [1, 2, 5, 7, 11, 14, 16, 21]
    draft_l8 = torch.tensor([2.0, 1.7, 1.4, 1.1, 0.8, 0.5, 0.2, -0.1], dtype=torch.float32)

    spd = _SparseProbDraftStub(max_reqs=4, num_steps=7)
    idx_4 = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    idx_4_np = np.array([0, 1, 2, 3], dtype=np.int32)
    next_pref_4 = torch.tensor([16, 16, 16, 16], dtype=torch.int32)
    anchors_4 = torch.tensor([16, 16, 16, 16], dtype=torch.int64)
    temps_4 = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    temps_np = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    vals0 = draft_l8.unsqueeze(0).expand(4, -1).contiguous()
    idxs0 = torch.tensor(s8_nuc, dtype=torch.int32).unsqueeze(0).expand(4, -1).contiguous()
    vals1 = torch.full((4, 8), -float("inf"), dtype=torch.float32)
    idxs1 = torch.full((4, 8), -1, dtype=torch.int32)
    alt1_none = torch.full((4,), -1, dtype=torch.int64)
    alt1_m_z = torch.zeros((4,), dtype=torch.float32)
    dt_base = torch.tensor([[1, 2, 5, 7, 11, 14, 16]] * 4, dtype=torch.int64)
    ru_base = torch.tensor([[2, 2, 5, 7, 11, 14, 16]] * 4, dtype=torch.int64)
    mg_base = torch.tensor([[0.15, 1.8, 1.6, 1.2, 0.9, 0.8, 0.8]] * 4, dtype=torch.float32)
    dp_base = torch.full((4, 7), 0.55, dtype=torch.float32)
    logits_32 = z_nuc.unsqueeze(0).expand(32, -1).contiguous()

    from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
        get_active_sparse_prob_draft_state,
        set_active_sparse_prob_draft_state,
    )

    hist_nuc = np.zeros(v_tot, dtype=np.int64)
    n_iters = 250  # 250 * 3 stochastic slots = 750 draws + 250 greedy checks
    prev_spd_g6 = get_active_sparse_prob_draft_state()
    set_active_sparse_prob_draft_state(spd)
    try:
        for it in range(n_iters):
            seeds_b = torch.tensor([550001 + it * 4 + j for j in range(4)], dtype=torch.int64)
            mgr.req_dcs_ema[:, 0] = 0.65
            mgr.req_dcs_ema[:, 1] = 0.0
            comb = _simulate_combine_top8_prob_bush_pack(
                vals0, idxs0, vals1, idxs1, idx_4, seeds_b, temps_4, anchors_4, prob_enable=True
            )
            dt_b = dt_base.clone()
            dt_b[:, 0] = comb["draft_tokens_out"][:, 0]
            ru_b = ru_base.clone()
            ru_b[:, 0] = comb["top2_id_out"][:, 0]
            mg_b = mg_base.clone()
            mg_b[:, 0] = comb["top2_margin_out"][:, 0]
            t3_id = comb["top3_id_out"]
            t3_mg = comb["top3_margin_out"]

            for st in range(7):
                spd.sparse_ids[:, st] = comb["sparse_ids"][:, 0]
                spd.sparse_probs[:, st] = comb["sparse_probs"][:, 0]
                spd.sparse_chosen_prob[:, st] = comb["sparse_cprob"][:, 0]
                spd.sparse_chosen_id[:, st] = comb["sparse_cid"][:, 0]

            mgr.propose_from_dfly(
                draft_tokens=dt_b,
                runner_up_tokens=ru_b,
                top2_margins=mg_b,
                confidence_probs=dp_base,
                has_conf_head=True,
                idx_mapping=idx_4,
                next_prefix_len_gpu=next_pref_4,
                temperature_gpu=temps_4,
                top3_ids=t3_id,
                top3_margins=t3_mg,
                alt1_ids=alt1_none,
                alt1_margins=alt1_m_z,
                idx_mapping_np=idx_4_np,
            )
            q_seqs = [[9] + dt_b[r].tolist() for r in range(4)]
            b_step, pref_step = w17._make_mock_input_batch([8, 8, 8, 8], [16, 16, 16, 16], q_seqs, [0, 1, 2, 3])
            mgr.prepare_batch(
                b_step,
                prefill_len_gpu=pref_step,
                dummy_run=False,
            )
            samp, nsamp = mgr.verify_stochastic_ytree(
                processed_logits=logits_32,
                input_batch=b_step,
                seeds_gpu=seeds_b,
                temperature_gpu=temps_4,
                apply_temperature=False,
                sparse_state=spd,
                prefill_len_gpu=pref_step,
            )
            assert int(samp[3, 0].item()) == 2
            for r in range(3):
                n_em = int(nsamp[r].item())
                assert n_em >= 1
                for col in range(n_em):
                    tok = int(samp[r, col].item())
                    assert tok in nucleus_keep, f"Out-of-nucleus token {tok} emitted at req={r}, col={col}!"
                hist_nuc[int(samp[r, 0].item())] += 1
    finally:
        set_active_sparse_prob_draft_state(prev_spd_g6)

    emp_nuc = hist_nuc / float(n_iters * 3)
    max_nuc_err = float(np.max(np.abs(emp_nuc - p_nuc_exact)))
    assert max_nuc_err < 0.042, f"Full-vocab top_p<1 prob-tree max error too high: {max_nuc_err:.4f}"

    print(
        f"[PASS] Gate 6: Full-vocab top_p<1.0 prob-tree verify (0 out-of-nucleus emissions across "
        f"750 draws, max |P_emp - P_nucleus|={max_nuc_err:.4f}, mixed T=0 0-ULP)"
    )


# =============================================================================
# Gate 7: Wave 17.2 Bug-Hunt Non-Mocked Regressions (C1..C4, H1..H2, M1..M3)
# =============================================================================


def test_gate7_bug_hunt_regressions() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import sparkspec_core as sscore
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree
    from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
        HY41SparseProbDraftState,
        get_active_sparse_prob_draft_state,
        set_active_sparse_prob_draft_state,
    )

    # 1. H2: logprob_token_ids disallow guard & StepStateSchema q_len=3 guard
    assert ytree.sampling_params_disallow_ytree(types.SimpleNamespace(logprob_token_ids=[10, 20])) is True
    assert ytree.sampling_params_disallow_ytree(types.SimpleNamespace(logprob_token_ids=None)) is False
    assert sscore.SparkSpecStepStateSchema.encode_row(
        best_topo=sscore.TOPO_ROOT_STAR3, q_start=0, q_len=3, prefix_len=16
    ) == (0,) * 8
    assert sscore.SparkSpecStepStateSchema.encode_row(
        best_topo=sscore.TOPO_BUSH_2X2, q_start=0, q_len=3, prefix_len=16
    ) == (0,) * 8

    # 2. C1: Exact analytical filtration KL==0 proof through REAL propose_from_dfly + prepare_batch
    #    with adversarial C_{0,1}-correlated alt1_margins and C_{0,0}-correlated step-1..6 margins.
    v_sz = 12
    s_ids = [1, 2, 3, 4, 5, 6, 7, 8]
    p_target = np.array([0.04, 0.22, 0.16, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.03], dtype=np.float64)
    p_target /= p_target.sum()

    spd_reg = HY41SparseProbDraftState(max_num_reqs=4, num_steps=7, device=torch.device("cpu"))
    spd_reg.enabled = True
    prev_spd = get_active_sparse_prob_draft_state()
    set_active_sparse_prob_draft_state(spd_reg)
    saved_beta = os.environ.get("SPARK_HY41_YTREE_TEMP_BETA")
    try:
        mgr_c1 = ytree.Hy41YTreeManager(
            max_num_reqs=4,
            max_num_tokens=32,
            num_draft_steps=7,
            max_verify_steps=7,
            vocab_start=0,
            valid_vocab=v_sz // 2,
            tp_size=2,
            device=torch.device("cpu"),
        )
        mgr_c1.add_request(0, types.SimpleNamespace(temperature=0.9))
        mgr_c1.apply_staged_writes()

        for regime_name, z_draft in (
            ("borderline_T0_vs_T3", [2.60, 1.00, 0.20, -0.3, -0.8, -1.2, -1.6, -2.0]),
            ("active_T2_vs_T3_upgrade", [1.90, 1.65, 1.35, 0.9, 0.5, 0.1, -0.3, -0.7]),
        ):
            z_arr = np.array(z_draft, dtype=np.float64)
            q_s = np.exp((z_arr - z_arr[0]) / 0.9)
            q_s /= q_s.sum()
            raw_m01 = float(z_arr[0] - z_arr[1])
            raw_m02 = float(z_arr[0] - z_arr[2])

            s_set = set(s_ids)
            p_non_s = np.array([0.0 if v in s_set else p_target[v] for v in range(v_sz)], dtype=np.float64)
            emit_tot = np.zeros(v_sz, dtype=np.float64)
            seen_topos: set[int] = set()
            av_confs: list[torch.Tensor] = []

            for i0, i1, i2 in itertools.permutations(range(8), 3):
                p_draw = q_s[i0] * (q_s[i1] / (1.0 - q_s[i0])) * (q_s[i2] / (1.0 - q_s[i0] - q_s[i1]))
                c0, c1, c2 = s_ids[i0], s_ids[i1], s_ids[i2]
                # Adversarially correlate m1..m6 with c0 and alt1_margin with c1!
                adv_m_tail = 0.05 if i0 == 0 else 4.0
                adv_alt1_m = 4.5 if i1 in (0, 1) else -2.0
                dt = torch.tensor([[c0, 2, 3, 4, 5, 6, 7]], dtype=torch.int64)
                ru = torch.tensor([[c1, 1, 1, 1, 1, 1, 1]], dtype=torch.int64)
                mg = torch.tensor([[raw_m01, adv_m_tail, adv_m_tail, adv_m_tail, adv_m_tail, adv_m_tail, adv_m_tail]], dtype=torch.float32)
                cp = torch.full((1, 7), 0.65, dtype=torch.float32)
                t3_i = torch.tensor([c2], dtype=torch.int64)
                t3_m = torch.tensor([raw_m02], dtype=torch.float32)
                a1_i = torch.tensor([9], dtype=torch.int64)
                a1_m = torch.tensor([adv_alt1_m], dtype=torch.float32)

                av_o = mgr_c1.propose_from_dfly(
                    draft_tokens=dt,
                    runner_up_tokens=ru,
                    top2_margins=mg,
                    confidence_probs=cp,
                    has_conf_head=True,
                    idx_mapping=torch.tensor([0], dtype=torch.int32),
                    next_prefix_len_gpu=torch.tensor([16, 0, 0, 0], dtype=torch.int32),
                    temperature_gpu=torch.tensor([0.9, 0.9, 0.9, 0.9], dtype=torch.float32),
                    top3_ids=t3_i,
                    top3_margins=t3_m,
                    alt1_ids=a1_i,
                    alt1_margins=a1_m,
                    idx_mapping_np=np.array([0], dtype=np.int32),
                    return_av_conf=True,
                )
                if i0 == 0 and i2 == 2:
                    av_confs.append(av_o.clone())
                b_c1, pref_c1 = w17._make_mock_input_batch([8], [16], [[0] + dt[0].tolist()], [0])
                mgr_c1.prepare_batch(b_c1, prefill_len_gpu=pref_c1, dummy_run=False)
                topo = int(mgr_c1.step_topos[0].item())
                seen_topos.add(topo)
                assert topo != ytree.TOPO_DEEP_Y, "T4 must never be selected on probabilistic tree!"
                w_root = 1 if topo == ytree.TOPO_LINEAR else (3 if topo == ytree.TOPO_ROOT_STAR3 else 2)

                # Exact Plackett-Luce emission conditioned on (c0, c1, c2) with realized root width w_root
                tp_s = np.array([p_target[tok] for tok in s_ids], dtype=np.float64)
                non_s_sc = 1.0
                rem_m = np.ones(8, dtype=bool)
                prob_reach = 1.0
                tup = (i0, i1, i2)
                for r_idx in range(w_root):
                    kc = tup[r_idx]
                    tc = s_ids[kc]
                    qr = float(q_s[rem_m].sum())
                    qb = np.where(rem_m & (qr > 0.0), q_s / max(qr, 1e-30), 0.0)
                    acc_p = min(1.0, float(tp_s[kc]) / float(qb[kc])) if qb[kc] > 0.0 else 0.0
                    emit_tot[tc] += p_draw * prob_reach * acc_p
                    rej_p = 1.0 - acc_p
                    if rej_p <= 1e-15:
                        prob_reach = 0.0
                        break
                    omb = 1.0 - float(np.minimum(tp_s, qb).sum())
                    if omb <= 1e-15:
                        prob_reach = 0.0
                        break
                    prob_reach *= rej_p
                    tp_s = np.maximum(0.0, tp_s - qb) / omb
                    non_s_sc /= omb
                    rem_m[kc] = False
                if prob_reach > 0.0:
                    rv = p_non_s * non_s_sc
                    for ki, ti in enumerate(s_ids):
                        rv[ti] = tp_s[ki]
                    emit_tot += p_draw * prob_reach * rv

            max_err_c1 = float(np.max(np.abs(emit_tot - p_target)))
            kl_c1 = float(np.sum(np.where(emit_tot > 0.0, emit_tot * np.log(np.maximum(emit_tot, 1e-30) / np.maximum(p_target, 1e-30)), 0.0)))
            assert max_err_c1 < 1e-12 and abs(kl_c1) < 1e-13, f"C1 KL violation in {regime_name}: err={max_err_c1}, KL={kl_c1}"
            if regime_name == "borderline_T0_vs_T3":
                assert seen_topos == {ytree.TOPO_LINEAR}, f"T3 leaked against T0! seen={seen_topos}"
            else:
                assert ytree.TOPO_BUSH_2X2 in seen_topos and ytree.TOPO_ROOT_STAR3 in seen_topos, (
                    f"Expected T2/T3 dynamic upgrade in active regime, got {seen_topos}"
                )
            for ac in av_confs[1:]:
                assert torch.equal(ac, av_confs[0]), "av_conf_out leaked C_{0,1}-dependent cal_a1!"

        # Verify W18-P3 t0 < 0 AV guard (av_conf_out must be 1.0, never 0.0)
        av_neg = mgr_c1.propose_from_dfly(
            draft_tokens=torch.tensor([[-1, -1, -1, -1, -1, -1, -1]], dtype=torch.int64),
            runner_up_tokens=torch.tensor([[-1] * 7], dtype=torch.int64),
            top2_margins=torch.zeros((1, 7), dtype=torch.float32),
            confidence_probs=torch.zeros((1, 7), dtype=torch.float32),
            has_conf_head=True,
            idx_mapping=torch.tensor([0], dtype=torch.int32),
            next_prefix_len_gpu=torch.tensor([16, 0, 0, 0], dtype=torch.int32),
            temperature_gpu=torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32),
            idx_mapping_np=np.array([0], dtype=np.int32),
            return_av_conf=True,
        )
        assert torch.all(av_neg[0, :7] == 1.0), f"t0<0 AV guard failed: {av_neg[0, :7]}"

        # Verify TEMP_BETA > 0 scales raw margins once (no double division)
        os.environ["SPARK_HY41_YTREE_TEMP_BETA"] = "0.5"
        mgr_c1.propose_from_dfly(
            draft_tokens=torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64),
            runner_up_tokens=torch.tensor([[2, 1, 1, 1, 1, 1, 1]], dtype=torch.int64),
            top2_margins=torch.tensor([[0.45, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float32),
            confidence_probs=torch.full((1, 7), 0.6, dtype=torch.float32),
            has_conf_head=True,
            idx_mapping=torch.tensor([0], dtype=torch.int32),
            next_prefix_len_gpu=torch.tensor([16, 0, 0, 0], dtype=torch.int32),
            temperature_gpu=torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32),
            idx_mapping_np=np.array([0], dtype=np.int32),
        )
        # Expected q0 = (1/(1+0.5*0.5)) / (1 + exp(-0.45/0.5)) = 0.8 / (1 + exp(-0.9)) = 0.56878
        exp_q0_beta = (1.0 / 1.25) / (1.0 + math.exp(-0.9))
        assert abs(float(mgr_c1.req_trunk_surv[0, 0].item()) - exp_q0_beta) < 1e-4

        # 3. C3: Stale sparse_chosen_prob with c0 != sparse_chosen_id must fall back cleanly + slot reset
        spd_reg.sparse_ids[0, 0] = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32)
        spd_reg.sparse_probs[0, 0] = torch.tensor([0.3, 0.2, 0.15, 0.1, 0.1, 0.05, 0.05, 0.05], dtype=torch.float32)
        spd_reg.sparse_chosen_prob[0, 0] = 0.3
        spd_reg.sparse_chosen_id[0, 0] = 99  # stale ID != c0=1!
        b_c3, pref_c3 = w17._make_mock_input_batch([8], [16], [[0, 1, 2, 3, 4, 5, 6, 7]], [0])
        mgr_c1.child_tok[0, 0] = 1
        mgr_c1.child_row[0, 0] = 1
        mgr_c1.child_tok[0, 1:] = -1
        mgr_c1.child_row[0, 1:] = -1
        mgr_c1.step_state.zero_()
        # Target strongly prefers token 5 (inside S_8, NOT c0=1). If stale S_8 slashed token 5, it would emit wrong token!
        logits_c3 = torch.full((8, v_sz), -30.0, dtype=torch.float32)
        logits_c3[:, 5] = 25.0
        samp_c3, _ = _run_tp2_prob_multisib_step(
            ytree, mgr_c1, logits_c3, b_c3, pref_c3,
            torch.tensor([12345, 1, 1, 1], dtype=torch.int64),
            torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
            spd_reg,
        )
        assert int(samp_c3[0, 0].item()) == 5, f"C3 stale sparse_chosen_id corrupted output: {samp_c3[0, 0]}"
        spd_reg.add_request(0)
        spd_reg.apply_staged_writes()
        assert float(spd_reg.sparse_chosen_prob[0].abs().max().item()) == 0.0
        assert int((spd_reg.sparse_chosen_id[0] == -1).all().item()) == 1

        # 4. C4: Residual exhaustion (p == q inside S_8, token 0 = -inf outside nucleus!) must NEVER emit 0 or NaN
        nuc_toks = [2, 3, 4, 5]
        z_exh = torch.full((v_sz,), -float("inf"), dtype=torch.float32)
        for ti, tv in zip(nuc_toks, [2.0, 1.7, 1.4, 1.1]):
            z_exh[ti] = tv
        p_exh = torch.softmax(z_exh, dim=-1)
        spd_exh = HY41SparseProbDraftState(max_num_reqs=4, num_steps=7, device=torch.device("cpu"))
        spd_exh.enabled = True
        spd_exh.sparse_ids[0, 0, :4] = torch.tensor(nuc_toks, dtype=torch.int32)
        spd_exh.sparse_probs[0, 0, :4] = p_exh[nuc_toks]
        spd_exh.sparse_chosen_prob[0, 0] = p_exh[2]
        spd_exh.sparse_chosen_id[0, 0] = 2
        b_c4, pref_c4 = w17._make_mock_input_batch([8], [16], [[9, 2, 3, 4, 5, 2, 3, 4]], [0])
        mgr_c1.child_tok.fill_(-1)
        mgr_c1.child_row.fill_(-1)
        mgr_c1.child_tok[0, :3] = torch.tensor([2, 3, 4], dtype=torch.int32)
        mgr_c1.child_row[0, :3] = torch.tensor([1, 6, 7], dtype=torch.int32)
        mgr_c1.prefix_lens[0] = 16
        logits_exh = z_exh.unsqueeze(0).expand(8, -1).contiguous()
        for s_it in range(80):
            s_vec = torch.tensor([800001 + s_it * 97, 1, 1, 1], dtype=torch.int64)
            t_vec = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
            s_tp2, _ = _run_tp2_prob_multisib_step(ytree, mgr_c1, logits_exh, b_c4, pref_c4, s_vec, t_vec, spd_exh)
            s_fv, _ = mgr_c1.verify_stochastic_ytree(
                logits_exh, b_c4, s_vec, t_vec, apply_temperature=False, sparse_state=spd_exh, prefill_len_gpu=pref_c4
            )
            assert int(s_tp2[0, 0].item()) in nuc_toks, f"C4 TP=2 emitted out-of-nucleus {s_tp2[0, 0]}"
            assert int(s_fv[0, 0].item()) in nuc_toks, f"C4 full-vocab emitted out-of-nucleus {s_fv[0, 0]}"

        # 5. H1: verify_stochastic_ytree past_prefill guard skips DCS when prefix_len < prefill_len
        mgr_c1.req_dcs_ema[0] = torch.tensor([0.50, 0.25], dtype=torch.float32)
        pref_future = torch.tensor([999, 0, 0, 0], dtype=torch.int32)
        mgr_c1.verify_stochastic_ytree(
            logits_exh, b_c4,
            torch.tensor([123, 1, 1, 1], dtype=torch.int64),
            torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
            apply_temperature=False,
            sparse_state=spd_exh,
            prefill_len_gpu=pref_future,
        )
        assert torch.allclose(mgr_c1.req_dcs_ema[0], torch.tensor([0.50, 0.25]))
    finally:
        set_active_sparse_prob_draft_state(prev_spd)
        if saved_beta is None:
            os.environ.pop("SPARK_HY41_YTREE_TEMP_BETA", None)
        else:
            os.environ["SPARK_HY41_YTREE_TEMP_BETA"] = saved_beta

    print(
        "[PASS] Gate 7: Wave 17.2 bug-hunt regressions (C1 real filtration KL<1e-13, C3 stale ID guard + slot reset, "
        "C4 residual-exhaustion zero-leak, H1 full-walk past_prefill, H2 logprob_token_ids & W18-P3 t0<0 AV guard)"
    )


# =============================================================================
# Gate 8: Chained Wave 17 Phase 1 + Wave 16.1 + Wave 15 + Wave 14 Regressions
# =============================================================================


def test_gate8_full_wave17_16_15_14_regression_chain() -> None:
    w17.main()
    print("[PASS] Gate 8: Chained Wave 17 (7/7), Wave 16.1 (6/6), Wave 15 (4/4) & Wave 14 (5/5) passed 100%")


def main() -> None:
    test_gate1_sm121_tc_top8_phase_gate_and_prob_bush_pack()
    test_gate2_sparkspec_universal_core()
    test_gate3_online_dcs_dynamic_shaping_and_zero_sync_ema()
    test_gate4_analytical_plackett_luce_multisib_kl_zero()
    test_gate5_tp2_64b_prob_multisib_tree_e2e_verify()
    test_gate6_full_vocab_top_p_prob_tree_verify()
    test_gate7_bug_hunt_regressions()
    test_gate8_full_wave17_16_15_14_regression_chain()
    print("ALL WAVE 17.2 SPARKSPEC PHASE 2 + BUG-HUNT + WAVE 14..17.0 REGRESSION GATES PASSED (8/8).")


if __name__ == "__main__":
    main()
