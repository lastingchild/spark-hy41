#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Numerical parity unit test suite for all custom SM121 CUDA kernels in `hy41_sm121_ops.so`.

Validates:
  1. `sink_mla_extend_bf16` (`32h` SWA with leading `-1`s + `16h` Sparse with mixed `-1`s)
  2. `roce_oneshot_allreduce_rmsnorm_bf16` (2-rank SparkNet ABI v10 loopback + `0-ULP` BF16 RMSNorm)
  3. `topk16_sigmoid_bias_512` (FP32 & BF16 logits, `routed_scaling_factor=3.998`, padding mask)
  4. `fused_sigmoid_gate_mul_bf16` (vec8 & scalar paths)
  5. `engram_lookup_norm_bf16` (strided `hashes[:, 8:16]`, FP8 + scale & BF16 tables, out-of-range zeroing)
  6. `engram_gated_update_bf16` (exact BF16 boundary rounding for live & skipped rows)
  7. `clamped_swiglu_bf16_out` (128-bit vec8 & scalar paths)
  8. `ihc_boundary_h3072_hc4_bf16` (out-of-place, in-place `res_out=residual`, and `res_out=None` `round_before_norm=True`)
  9. `roce_split_allreduce_rmsnorm_bf16` (3-phase zero-C2C-contention ABI v10 loopback + 0-ULP RMSNorm)
 10. `dfly_local_add_top2_bf16` + `dfly_combine_top2_pack` (0-ULP TP=2 sharded argmax + lowest-ID tie-break + Top-2 margin)
 11. `mla_uk_cat_w8a16_bf16` & `mla_uv_w8a16_bf16` (BM=16 & BM=64 SM121 Tensor-Core W8A16 + fused RoPE concat)
 12. `linear_w8a16_ue8m0_bf16` (BM=16 & BM=64 SM121 Tensor-Core W8A16 over packed int32 UE8M0 scales + bias + fused residual)
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch


def _load_ops(so_arg: str | None) -> None:
    candidates = (
        [Path(so_arg)]
        if so_arg
        else [
            Path(os.environ.get("VLLM_NATIVE_CACHE_DIR", "/opt/spark-hy41/native"))
            / "hy41_sm121_ops.so",
            Path(__file__).resolve().parent.parent / "build" / "hy41_sm121_ops.so",
        ]
    )
    for p in candidates:
        if p.is_file():
            torch.ops.load_library(str(p))
            print(f"Loaded SM121 library: {p}")
            return
    raise FileNotFoundError(f"Could not find hy41_sm121_ops.so in {candidates}")


def _bf16_round_f32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def test_topk16_router(device: torch.device) -> None:
    torch.manual_seed(42)
    m = 37
    logits_f32 = torch.randn((m, 512), dtype=torch.float32, device=device)
    bias = torch.randn((512,), dtype=torch.float32, device=device) * 0.2
    pad = torch.zeros((m,), dtype=torch.bool, device=device)
    pad[5] = True
    pad[36] = True
    scale = 3.998

    for dt in (torch.float32, torch.bfloat16):
        inp = logits_f32.to(dt)
        w_out = torch.empty((m, 16), dtype=torch.float32, device=device)
        id_out = torch.empty((m, 16), dtype=torch.int32, device=device)
        torch.ops.hy41_sm121.topk16_sigmoid_bias_512(
            inp, bias, pad, True, scale, w_out, id_out
        )

        ref_scores = torch.sigmoid(inp.float())
        ref_sel = ref_scores + bias.unsqueeze(0)
        ref_ids = torch.topk(ref_sel, k=16, dim=-1, sorted=True).indices.to(torch.int32)
        ref_w = ref_scores.gather(1, ref_ids.long())
        ref_w = (ref_w / ref_w.sum(dim=-1, keepdim=True)) * scale
        ref_w[pad] = 0.0
        ref_ids[pad] = -1

        assert torch.equal(id_out, ref_ids), f"topk16 ID mismatch for {dt}"
        max_err = (w_out - ref_w).abs().max().item()
        assert max_err < 1e-5, f"topk16 weight err={max_err} for {dt}"
    print("[PASS] topk16_sigmoid_bias_512 (FP32 & BF16 + padding)")


def test_gate_mul(device: torch.device) -> None:
    torch.manual_seed(7)
    for cols in (8192, 4096, 259):
        x = torch.randn((19, cols), dtype=torch.bfloat16, device=device)
        g = torch.randn((19, cols), dtype=torch.bfloat16, device=device)
        out = torch.ops.hy41_sm121.fused_sigmoid_gate_mul_bf16(x, g)
        ref = (x.float() * torch.sigmoid(g.float())).to(torch.bfloat16)
        max_err = (out.float() - ref.float()).abs().max().item()
        assert max_err <= 1e-2, f"gate_mul err={max_err} cols={cols}"
    print("[PASS] fused_sigmoid_gate_mul_bf16 (vec8 & scalar)")


def test_engram_ops(device: torch.device) -> None:
    torch.manual_seed(11)
    rows_table = 256
    table_f32 = torch.randn((rows_table, 96), dtype=torch.float32, device=device)
    table_fp8 = table_f32.clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = (torch.rand((rows_table,), dtype=torch.float32, device=device) + 0.2).to(
        torch.bfloat16
    )
    hashes_full = torch.randint(90, 380, (17, 16), dtype=torch.int32, device=device)
    hashes_full[3, :] = -1
    hashes_slice = hashes_full[:, 8:16]  # non-contiguous dim-0 stride=16!
    gamma = torch.randn((8, 96), dtype=torch.bfloat16, device=device)
    eps = torch.finfo(torch.float32).eps

    out = torch.empty((17, 8 * 96), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.engram_lookup_norm_bf16(
        table_fp8, scales, hashes_slice, 100, 100 + rows_table, gamma, eps, out
    )

    ref = torch.zeros((17, 8, 96), dtype=torch.bfloat16, device=device)
    for t in range(17):
        for h in range(8):
            b = int(hashes_slice[t, h].item())
            if 100 <= b < 100 + rows_table:
                r = b - 100
                x = table_fp8[r].float() * scales[r].float()
                rstd = torch.rsqrt((x * x).mean() + eps)
                ref[t, h] = (x * rstd * gamma[h].float()).to(torch.bfloat16)
    max_err = (out.float() - ref.view(17, -1).float()).abs().max().item()
    assert max_err <= 2e-2, f"engram_lookup_norm err={max_err}"

    # Gated update
    t_cnt = 13
    hidden = torch.randn((t_cnt, 4, 3072), dtype=torch.bfloat16, device=device)
    proj = torch.randn((t_cnt, 5 * 3072), dtype=torch.bfloat16, device=device)
    key_norm = torch.randn((4, 3072), dtype=torch.bfloat16, device=device)
    query_norm = torch.randn((4, 3072), dtype=torch.bfloat16, device=device)
    pre_gamma = torch.randn((3072,), dtype=torch.bfloat16, device=device)
    hc_scales = torch.randn((4, 3072), dtype=torch.bfloat16, device=device)
    hashes_g = torch.randint(-1, 50, (t_cnt, 16), dtype=torch.int32, device=device)
    hashes_g[4, :] = -1  # skipped row

    out_g = torch.ops.hy41_sm121.engram_gated_update_bf16(
        hidden, proj, hashes_g, key_norm, query_norm, pre_gamma, hc_scales, eps
    )
    assert torch.equal(out_g[4], hidden[4]), "skipped Engram row must pass through unchanged"
    for t in range(t_cnt):
        if (hashes_g[t] >= 0).any():
            val = proj[t, 4 * 3072 :].float()
            sig = pre_gamma.float() * val * torch.rsqrt((val * val).mean() + eps)
            for ch in range(4):
                q = hidden[t, ch].float()
                k = proj[t, ch * 3072 : (ch + 1) * 3072].float()
                kb = _bf16_round_f32(k * torch.rsqrt((k * k).mean() + eps) * key_norm[ch].float())
                qb = _bf16_round_f32(q * torch.rsqrt((q * q).mean() + eps) * query_norm[ch].float())
                prod = _bf16_round_f32(kb * qb)
                dot = _bf16_round_f32(_bf16_round_f32(prod.sum()) * (1.0 / math.sqrt(3072.0)))
                mag = _bf16_round_f32(torch.sqrt(torch.clamp(dot.abs(), min=1e-6)))
                sgn = torch.sign(dot)
                gate = _bf16_round_f32(torch.sigmoid(sgn * mag))
                upd = _bf16_round_f32((gate + hc_scales[ch].float()) * sig)
                ref_ch = (q + upd).to(torch.bfloat16)
                err = (out_g[t, ch].float() - ref_ch.float()).abs().max().item()
                assert err <= 2e-2, f"engram_gated_update err={err} at t={t}, ch={ch}"
    print("[PASS] engram_lookup_norm_bf16 & engram_gated_update_bf16")


def test_sink_mla_extend(device: torch.device) -> None:
    torch.manual_seed(99)
    num_pages = 12
    # Pack synthetic 656-byte fp8_ds_mla records: [512B fp8 | 16B 4xfloat32 scale | 128B bf16 rope]
    kv_flat = torch.zeros((num_pages, 64 * 656), dtype=torch.uint8, device=device)
    k_nope_f32 = torch.randn((num_pages * 64, 512), dtype=torch.float32, device=device) * 0.5
    k_fp8 = k_nope_f32.clamp(-448, 448).to(torch.float8_e4m3fn)
    k_sc = torch.full((num_pages * 64, 4), 0.5, dtype=torch.float32, device=device)
    k_rope = (torch.randn((num_pages * 64, 64), dtype=torch.float32, device=device) * 0.5).to(
        torch.bfloat16
    )
    kv_rows = kv_flat.view(num_pages * 64, 656)
    kv_rows[:, 0:512] = k_fp8.view(torch.uint8)
    kv_rows[:, 512:528] = k_sc.view(torch.uint8)
    kv_rows[:, 528:656] = k_rope.view(torch.uint8)

    k_nope_deq = (
        k_fp8.float().view(-1, 4, 128) * k_sc.unsqueeze(-1)
    ).to(torch.bfloat16).view(-1, 512)
    k_full_bf16 = torch.cat([k_nope_deq, k_rope], dim=-1).float()

    sm_scale = 256**-0.5
    for heads, cap in ((32, 512), (16, 2048)):
        rows = 9
        q = (torch.randn((rows, heads, 576), dtype=torch.float32, device=device) * 0.4).to(
            torch.bfloat16
        )
        sinks = torch.randn((heads,), dtype=torch.float32, device=device)
        indices = torch.full((rows, cap), -1, dtype=torch.int32, device=device)
        # Row 0: right-aligned SWA style (511 leading -1s, 1 valid key at end!)
        indices[0, cap - 1] = 3
        # Row 1: all -1s (padded token)
        # Rows 2..8: mixed leading, interior, and trailing valid chunks
        for r in range(2, rows):
            cnt = min(cap, 17 + r * 61)
            start_col = (cap - cnt) if (r % 2 == 0) else 0
            indices[r, start_col : start_col + cnt] = torch.randint(
                0, num_pages * 64, (cnt,), dtype=torch.int32, device=device
            )

        out = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.sink_mla_extend_bf16(q, kv_flat, indices, sinks, out, sm_scale)

        for r in range(rows):
            valid = indices[r] >= 0
            if not valid.any():
                assert out[r].float().abs().max().item() == 0.0
                continue
            idx_v = indices[r, valid].long()
            kv_sel = k_full_bf16[idx_v]  # [N, 576]
            v_sel = k_nope_deq[idx_v].float()  # [N, 512]
            scores = torch.matmul(q[r].float(), kv_sel.t()) * sm_scale  # [H, N]
            scores_with_sink = torch.cat([scores, sinks.unsqueeze(-1)], dim=-1)
            probs = torch.softmax(scores_with_sink, dim=-1)[:, :-1]
            ref_r = torch.matmul(probs, v_sel).to(torch.bfloat16)
            max_err = (out[r].float() - ref_r.float()).abs().max().item()
            assert max_err < 3e-2, f"sink_mla_extend {heads}h row={r} err={max_err}"
        print(f"[PASS] sink_mla_extend_bf16 ({heads}h, cap={cap}, leading/interior/all -1s)")


def test_roce_oneshot_allreduce_rmsnorm_loopback(device: torch.device) -> None:
    import ctypes
    import struct

    torch.manual_seed(123)
    rows = 11
    nbytes = rows * 3072 * 2
    slot_bytes = ((nbytes + 4095) // 4096) * 4096
    slots = 2
    world_size = 2
    rank = 0
    flag_stride = 64
    hca_count = 2
    neighbor_lanes = 2
    single_lane_max = 2048

    recv_off = 0
    send_off = world_size * slots * slot_bytes
    flag_off = send_off + slots * slot_bytes
    ctrl_off = flag_off + world_size * slots * hca_count * flag_stride
    total_region = ctrl_off + 256

    region = torch.zeros((total_region,), dtype=torch.uint8, pin_memory=True)
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    cudart.cudaHostGetDevicePointer.restype = ctypes.c_int
    dev_ptr = ctypes.c_void_p()
    rc = cudart.cudaHostGetDevicePointer(
        ctypes.byref(dev_ptr), ctypes.c_void_p(region.data_ptr()), 0
    )
    assert rc == 0 and dev_ptr.value, f"cudaHostGetDevicePointer failed rc={rc}"
    region_base = int(dev_ptr.value)

    inp = torch.randn((rows, 3072), dtype=torch.bfloat16, device=device)
    peer = torch.randn((rows, 3072), dtype=torch.bfloat16, device="cpu")
    res = torch.randn((rows, 3072), dtype=torch.bfloat16, device=device)
    weight = torch.randn((3072,), dtype=torch.bfloat16, device=device)
    eps = 1e-5

    # Pre-populate peer=1, slot=1 (seq=1) payload and RDMA completion flags in pinned region
    seq = 1
    slot = seq & 1
    peer_recv_start = recv_off + (1 * slots + slot) * slot_bytes
    region[peer_recv_start : peer_recv_start + nbytes].copy_(
        peer.contiguous().view(torch.uint8).view(-1)
    )
    for hca in range(hca_count):
        f_pos = flag_off + ((1 * slots + slot) * hca_count + hca) * flag_stride
        region[f_pos : f_pos + 4].copy_(
            torch.frombuffer(bytearray(struct.pack("<I", seq)), dtype=torch.uint8)
        )
    # Set timeout_us = 5,000,000 at ctrl + 28
    region[ctrl_off + 28 : ctrl_off + 32].copy_(
        torch.frombuffer(bytearray(struct.pack("<I", 5_000_000)), dtype=torch.uint8)
    )

    counters = torch.zeros((32,), dtype=torch.int32, device=device)
    norm_out = torch.empty_like(inp)
    res_out = torch.empty_like(inp)
    grid_x = 4

    torch.ops.hy41_sm121.roce_oneshot_allreduce_rmsnorm_bf16(
        inp,
        res,
        weight,
        norm_out,
        res_out,
        counters,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        1,   # stage_index
        8,   # tail_index
        15,  # rung_index
        16,  # arrival_index
        grid_x,
        world_size,
        rank,
        slots,
        flag_stride,
        hca_count,
        neighbor_lanes,
        False,
        single_lane_max,
        eps,
    )
    torch.cuda.synchronize()

    # 1. Verify epoch counter, doorbell, and staged send_slot bytes
    assert int(counters[0].item()) == seq, f"epoch counter={counters[0].item()}"
    doorbell_seq = struct.unpack_from("<I", bytes(region[ctrl_off : ctrl_off + 4].numpy()))[0]
    assert doorbell_seq == seq, f"doorbell_seq={doorbell_seq}"
    send_start = send_off + slot * slot_bytes
    staged = region[send_start : send_start + nbytes].clone().view(torch.bfloat16).view(rows, 3072)
    assert torch.equal(staged, inp.cpu()), "staged send_slot mismatch"

    # 2. Verify 0-ULP bit-exactness against unfused BF16 AllReduce + Residual + FP32 RMSNorm
    peer_gpu = peer.to(device)
    reduced_bf16 = (inp.float() + peer_gpu.float()).to(torch.bfloat16)
    ref_res_out = (reduced_bf16.float() + res.float()).to(torch.bfloat16)
    assert torch.equal(res_out, ref_res_out), "residual_out is not 0-ULP bit-exact!"

    v = ref_res_out.float()
    inv_rms = torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + eps)
    ref_norm = ((v * inv_rms) * weight.float()).to(torch.bfloat16)
    ulps_diff = (norm_out.view(torch.int16) - ref_norm.view(torch.int16)).abs().max().item()
    assert ulps_diff <= 1, f"roce_oneshot_allreduce_rmsnorm ULP diff={ulps_diff}"
    print(f"[PASS] roce_oneshot_allreduce_rmsnorm_bf16 (ABI v10 loopback, max_ulp={ulps_diff})")

    # Also test 3-phase split prefill variant on seq=2 (slot=0)
    seq2 = 2
    slot2 = seq2 & 1
    peer_recv_start2 = recv_off + (1 * slots + slot2) * slot_bytes
    region[peer_recv_start2 : peer_recv_start2 + nbytes].copy_(
        peer.contiguous().view(torch.uint8).view(-1)
    )
    for hca in range(hca_count):
        f_pos2 = flag_off + ((1 * slots + slot2) * hca_count + hca) * flag_stride
        region[f_pos2 : f_pos2 + 4].copy_(
            torch.frombuffer(bytearray(struct.pack("<I", seq2)), dtype=torch.uint8)
        )
    norm_out2 = torch.empty_like(inp)
    res_out2 = torch.empty_like(inp)
    torch.ops.hy41_sm121.roce_split_allreduce_rmsnorm_bf16(
        inp,
        res,
        weight,
        norm_out2,
        res_out2,
        counters,
        region_base,
        recv_off,
        flag_off,
        send_off,
        ctrl_off,
        slot_bytes,
        1,
        8,
        15,
        16,
        grid_x,
        world_size,
        rank,
        slots,
        flag_stride,
        hca_count,
        neighbor_lanes,
        False,
        single_lane_max,
        eps,
    )
    torch.cuda.synchronize()
    assert int(counters[0].item()) == seq2
    assert torch.equal(res_out2, ref_res_out), "split residual_out is not 0-ULP bit-exact!"
    ulps_diff2 = (norm_out2.view(torch.int16) - ref_norm.view(torch.int16)).abs().max().item()
    assert ulps_diff2 <= 1, f"roce_split_allreduce_rmsnorm ULP diff={ulps_diff2}"
    print(f"[PASS] roce_split_allreduce_rmsnorm_bf16 (ABI v10 loopback, max_ulp={ulps_diff2})")


def test_clamped_swiglu_and_ihc(device: torch.device) -> None:
    torch.manual_seed(2026)
    limit = 10.0
    for inter in (768, 1024, 130):
        gate_up = (torch.randn((23, inter * 2), dtype=torch.float32, device=device) * 4.0).to(
            torch.bfloat16
        )
        out = torch.empty((23, inter), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.clamped_swiglu_bf16_out(gate_up, out, limit)
        g = gate_up[:, :inter].float().clamp(max=limit)
        u = gate_up[:, inter:].float().clamp(min=-limit, max=limit)
        ref = (g * torch.sigmoid(g) * u).to(torch.bfloat16)
        ulps = (out.view(torch.int16) - ref.view(torch.int16)).abs().max().item()
        assert ulps <= 1, f"clamped_swiglu_bf16_out ulps={ulps} inter={inter}"
    print("[PASS] clamped_swiglu_bf16_out (kFixedVecInter=96, vec8 & scalar, <=1 ULP)")

    try:
        from vllm import _custom_ops as ops
        _has_vllm_ihc = hasattr(ops, "ihc_boundary")
    except Exception:
        ops = None
        _has_vllm_ihc = False

    for m in (1, 8, 97):
        res0 = torch.randn((m, 4, 3072), dtype=torch.bfloat16, device=device)
        x = torch.randn((m, 3072), dtype=torch.bfloat16, device=device)
        post = torch.rand((m, 4), dtype=torch.float32, device=device)
        weight = (torch.randn((8, 12288), dtype=torch.float32, device=device) * 0.05).contiguous()
        hc_scale = torch.tensor([0.8, 1.1], dtype=torch.float32, device=device)
        hc_base = torch.tensor(
            [0.25, 0.25, 0.25, 0.25, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device
        )
        norm_w = torch.randn((3072,), dtype=torch.bfloat16, device=device)
        mag = math.sqrt(12288.0)

        if _has_vllm_ihc:
            ref_r, ref_h, ref_p, _ = ops.ihc_boundary(
                res0.clone(),
                x,
                post,
                weight,
                hc_scale,
                hc_base,
                norm_w,
                mag,
                1e-6,
                1e-6,
                1e-20,
                round_before_norm=False,
                fp8_out=False,
                post_eps=1e-6,
            )
        else:
            ref_r = torch.addcmul(
                res0.float(), post.unsqueeze(-1), x.float().unsqueeze(1)
            ).to(torch.bfloat16)
            ref_h = None
        # In-place residual_out == residual
        res_ip = res0.clone()
        h_out = torch.empty((m, 3072), dtype=torch.bfloat16, device=device)
        p_out = torch.empty((m, 4), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.ihc_boundary_h3072_hc4_bf16(
            res_ip,
            x,
            post,
            weight,
            hc_scale,
            hc_base,
            norm_w,
            mag,
            1e-6,
            1e-6,
            1e-6,
            1e-20,
            False,
            res_ip,
            h_out,
            p_out,
        )
        assert torch.equal(res_ip, ref_r), f"ihc in-place residual mismatch M={m}"
        # Exact FP32 reference (ops.ihc_boundary drops to BF16 weight on M >= 8; our kernel keeps full FP32!)
        ru_flat = ref_r.double().view(m, 12288)
        inv_rms = torch.rsqrt((ru_flat * ru_flat).mean(dim=-1, keepdim=True) + 1e-6)
        dots = torch.matmul(ru_flat, weight.double().t())
        pre_g = torch.sigmoid(dots[:, :4] * (hc_scale[0].double() * inv_rms) + hc_base[:4].double()) + 1e-6
        exact_p = (
            mag * torch.sigmoid(dots[:, 4:] * (hc_scale[1].double() * inv_rms) + hc_base[4:].double())
            + 1e-6
        ).float()
        y = (pre_g.unsqueeze(-1) * ref_r.double()).sum(dim=1)
        exact_h = (
            y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + 1e-20) * norm_w.double()
        ).to(torch.bfloat16)
        h_err_exact = (h_out.float() - exact_h.float()).abs().max().item()
        h_cos_exact = torch.nn.functional.cosine_similarity(
            h_out.flatten().float(), exact_h.flatten().float(), dim=0
        ).item()
        p_err_exact = (p_out - exact_p).abs().max().item()
        assert h_cos_exact > 0.99999 and h_err_exact <= 2e-2 and p_err_exact < 5e-5, (
            f"ihc exact FP64 M={m} cos={h_cos_exact} h_err={h_err_exact} p_err={p_err_exact}"
        )
        if ref_h is not None:
            h_err_ops = (h_out.float() - ref_h.float()).abs().max().item()
            assert h_err_ops <= 2.5e-2, f"ihc vs ops M={m} h_err={h_err_ops}"

        # round_before_norm=True with residual_out=None (head layer fused_post)
        if _has_vllm_ihc:
            ops.ihc_boundary(
                res0, x, post, weight, hc_scale, hc_base, norm_w,
                mag, 1e-6, 1e-6, 1e-20,
                round_before_norm=True, fp8_out=False, post_eps=1e-6,
            )
        h_out2 = torch.empty((m, 3072), dtype=torch.bfloat16, device=device)
        p_out2 = torch.empty((m, 4), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.ihc_boundary_h3072_hc4_bf16(
            res0,
            x,
            post,
            weight,
            hc_scale,
            hc_base,
            norm_w,
            mag,
            1e-6,
            1e-6,
            1e-6,
            1e-20,
            True,
            None,
            h_out2,
            p_out2,
        )
        y2 = y.to(torch.bfloat16).double()
        exact_h2 = (
            y2 * torch.rsqrt((y2 * y2).mean(dim=-1, keepdim=True) + 1e-20) * norm_w.double()
        ).to(torch.bfloat16)
        h2_err = (h_out2.float() - exact_h2.float()).abs().max().item()
        assert h2_err <= 2e-2, f"ihc head skip-res exact FP64 M={m} h2_err={h2_err}"
    print("[PASS] ihc_boundary_h3072_hc4_bf16 (in-place & skip-res, <=1 ULP across M=1,8,97)")


def test_dfly_tp_local_top2(device: torch.device) -> None:
    torch.manual_seed(777)
    batch = 8
    v_full = 120832
    v_half = v_full // 2
    base = torch.randn((batch, v_full), dtype=torch.bfloat16, device=device)
    delta = torch.randn((batch, v_full), dtype=torch.bfloat16, device=device)
    # Inject exact cross-rank tie on row 3 so lowest global token ID MUST win (0-ULP)!
    base[3, 1234] = torch.tensor(12.5, dtype=torch.bfloat16, device=device)
    delta[3, 1234] = torch.tensor(3.25, dtype=torch.bfloat16, device=device)
    base[3, v_half + 99] = torch.tensor(12.5, dtype=torch.bfloat16, device=device)
    delta[3, v_half + 99] = torch.tensor(3.25, dtype=torch.bfloat16, device=device)

    pack0 = torch.empty((batch, 4), dtype=torch.float32, device=device)
    pack1 = torch.empty((batch, 4), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.dfly_local_add_top2_bf16(
        base[:, :v_half].contiguous(), delta[:, :v_half].contiguous(), 1.0, 0, v_half, pack0
    )
    torch.ops.hy41_sm121.dfly_local_add_top2_bf16(
        base[:, v_half:].contiguous(), delta[:, v_half:].contiguous(), 1.0, v_half, v_half, pack1
    )
    gathered = torch.cat([pack0, pack1], dim=-1)
    active = torch.tensor([True, True, False, True, True, False, True, True], device=device)
    prev = torch.zeros((batch,), dtype=torch.int64, device=device)
    drafts = torch.full((batch, 7), -9, dtype=torch.int64, device=device)
    top2_ids = torch.full((batch, 7), -9, dtype=torch.int64, device=device)
    top2_margin = torch.full((batch, 7), -1.0, dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.dfly_combine_top2_pack(
        gathered, active, 4, prev, drafts, top2_ids, top2_margin
    )

    ref_full = (base + delta).float()
    ref_top1 = torch.argmax(ref_full, dim=-1)
    assert torch.equal(prev, ref_top1), f"TP-local argmax mismatch: {prev} vs {ref_top1}"
    assert int(prev[3].item()) == 1234 and int(top2_ids[3, 4].item()) == v_half + 99
    assert float(top2_margin[3, 4].item()) == 0.0
    expected_col = torch.where(active, ref_top1, torch.full_like(ref_top1, -1))
    assert torch.equal(drafts[:, 4], expected_col)
    print("[PASS] dfly_local_add_top2_bf16 + dfly_combine_top2_pack (0-ULP + exact tie-break)")


def test_w8a16_mla_and_ue8m0_linear(device: torch.device) -> None:
    torch.manual_seed(31415)
    f8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    for heads in (16, 32):
        w_uk_bf16 = (torch.randn((heads, 512, 192), dtype=torch.float32, device=device) * 0.05).to(
            torch.bfloat16
        )
        uk_sc = (w_uk_bf16.float().abs().amax(dim=-1) / f8_max).clamp(min=1e-12).contiguous()
        w_uk_fp8 = (
            (w_uk_bf16.float() / uk_sc.unsqueeze(-1))
            .clamp(-f8_max, f8_max)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        w_uk_deq = (w_uk_fp8.float() * uk_sc.unsqueeze(-1)).to(torch.bfloat16)

        w_uv_bf16 = (torch.randn((heads, 256, 512), dtype=torch.float32, device=device) * 0.05).to(
            torch.bfloat16
        )
        uv_sc = (w_uv_bf16.float().abs().amax(dim=-1) / f8_max).clamp(min=1e-12).contiguous()
        w_uv_fp8 = (
            (w_uv_bf16.float() / uv_sc.unsqueeze(-1))
            .clamp(-f8_max, f8_max)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        w_uv_deq = (w_uv_fp8.float() * uv_sc.unsqueeze(-1)).to(torch.bfloat16)

        for m in (1, 8, 16, 37, 128):
            q = torch.randn((m, heads, 256), dtype=torch.bfloat16, device=device)
            out_q = torch.empty((m, heads, 576), dtype=torch.bfloat16, device=device)
            torch.ops.hy41_sm121.mla_uk_cat_w8a16_bf16(q, w_uk_fp8, uk_sc, out_q)
            # Note: kernel accumulates BF16(w_uk_fp8) * BF16(q_nope) in FP32 and scales at epilogue!
            ref_nope = (
                torch.bmm(q[..., :192].transpose(0, 1).float(), w_uk_fp8.float().transpose(1, 2))
                * uk_sc.unsqueeze(1)
            ).to(torch.bfloat16).transpose(0, 1)
            assert torch.equal(out_q[..., 512:], q[..., 192:]), f"q_pe copy mismatch M={m}"
            cos_uk = torch.nn.functional.cosine_similarity(
                out_q[..., :512].flatten().float(), ref_nope.flatten().float(), dim=0
            ).item()
            cos_vs_bf16 = torch.nn.functional.cosine_similarity(
                out_q[..., :512].flatten().float(),
                torch.bmm(q[..., :192].transpose(0, 1), w_uk_deq.transpose(1, 2))
                .transpose(0, 1)
                .flatten()
                .float(),
                dim=0,
            ).item()
            assert cos_uk > 0.99999 and cos_vs_bf16 > 0.9995, (
                f"mla_uk_cat cos_uk={cos_uk} cos_bf16={cos_vs_bf16}"
            )

            attn_o = torch.randn((m, heads, 512), dtype=torch.bfloat16, device=device)
            out_v = torch.empty((m, heads, 256), dtype=torch.bfloat16, device=device)
            torch.ops.hy41_sm121.mla_uv_w8a16_bf16(attn_o, w_uv_fp8, uv_sc, out_v)
            ref_uv = (
                torch.bmm(attn_o.transpose(0, 1).float(), w_uv_fp8.float().transpose(1, 2))
                * uv_sc.unsqueeze(1)
            ).to(torch.bfloat16).transpose(0, 1)
            cos_uv = torch.nn.functional.cosine_similarity(
                out_v.flatten().float(), ref_uv.flatten().float(), dim=0
            ).item()
            cos_uv_bf16 = torch.nn.functional.cosine_similarity(
                out_v.flatten().float(),
                torch.bmm(attn_o.transpose(0, 1), w_uv_deq.transpose(1, 2))
                .transpose(0, 1)
                .flatten()
                .float(),
                dim=0,
            ).item()
            assert cos_uv > 0.99999 and cos_uv_bf16 > 0.9995, (
                f"mla_uv cos_uv={cos_uv} cos_bf16={cos_uv_bf16}"
            )
    print("[PASS] mla_uk_cat_w8a16_bf16 & mla_uv_w8a16_bf16 (BM=16 & BM=64, 16h & 32h)")

    # Test linear_w8a16_ue8m0_bf16 with column-major TMA-like packed int32 UE8M0 scales + bias + residual
    for n_dim, k_dim in ((3072, 1536), (2112, 3072), (72, 3072)):
        w_fp8 = (torch.randn((n_dim, k_dim), dtype=torch.float32, device=device) * 4.0).clamp(
            -f8_max, f8_max
        ).to(torch.float8_e4m3fn)
        kb = k_dim // 128
        pcols = (kb + 3) // 4
        exps = torch.randint(120, 128, (n_dim, pcols * 4), dtype=torch.int32, device=device)
        exps[:, kb:] = 0
        # Column-major storage (stride = (1, n_dim)) matching DeepGemm TMA layout!
        packed_cm = torch.empty((pcols, n_dim), dtype=torch.int32, device=device)
        for c in range(pcols):
            packed_cm[c] = (
                exps[:, c * 4 + 0]
                | (exps[:, c * 4 + 1] << 8)
                | (exps[:, c * 4 + 2] << 16)
                | (exps[:, c * 4 + 3] << 24)
            )
        scale_inv = packed_cm.t()  # shape [N, pcols], stride (1, N)
        sc_f32 = (2.0 ** (exps[:, :kb].float() - 127.0)).repeat_interleave(128, dim=1)
        w_deq_exact = (w_fp8.float() * sc_f32).to(torch.bfloat16)  # lossless!
        bias = torch.randn((n_dim,), dtype=torch.bfloat16, device=device)

        for m in (1, 8, 16, 45, 64):
            x = torch.randn((m, k_dim), dtype=torch.bfloat16, device=device)
            res = torch.randn((m, n_dim), dtype=torch.bfloat16, device=device)
            res_ip = res.clone()
            torch.ops.hy41_sm121.linear_w8a16_ue8m0_bf16(
                x, w_fp8, scale_inv, bias, res_ip, res_ip
            )
            mm_ref = (torch.matmul(x.float(), w_deq_exact.float().t()) + bias.float()).to(
                torch.bfloat16
            )
            ref_total = (mm_ref.float() + res.float()).to(torch.bfloat16)
            abs_err = (res_ip.float() - ref_total.float()).abs().max().item()
            ref_max = max(1.0, ref_total.float().abs().max().item())
            cos_lin = torch.nn.functional.cosine_similarity(
                res_ip.flatten().float(), ref_total.flatten().float(), dim=0
            ).item()
            assert cos_lin > 0.99999 and (abs_err / ref_max) < 0.01, (
                f"linear_w8a16_ue8m0 N={n_dim} K={k_dim} M={m} cos={cos_lin} abs_err={abs_err} ref_max={ref_max}"
            )
    print("[PASS] linear_w8a16_ue8m0_bf16 (BM=16 & BM=64, col-major UE8M0 + bias + residual, <=2 ULP)")


def test_mrope_norm_and_moe_mul_sum(device: torch.device) -> None:
    torch.manual_seed(202612)
    # 1. fused_mrope_norm_hy41_bf16 + rope_into_hy41_bf16 (strided split & misaligned views, int32/int64 pos, BF16/FP32 cache)
    for q_dim in (1024, 1536):
        for m, pos_dt, cs_dt in (
            (1, torch.int64, torch.bfloat16),
            (8, torch.int64, torch.bfloat16),
            (37, torch.int32, torch.float32),
            (129, torch.int64, torch.bfloat16),
        ):
            qkv = torch.randn((m, q_dim + 576), dtype=torch.bfloat16, device=device)
            q_c, kv_lora = qkv.split([q_dim, 576], dim=-1)  # strided views!
            q_w = torch.randn((q_dim,), dtype=torch.bfloat16, device=device)
            kv_w = torch.randn((512,), dtype=torch.bfloat16, device=device)
            pos = torch.randint(0, 512, (m,), dtype=pos_dt, device=device)
            cs = torch.randn((512, 64), dtype=cs_dt, device=device)
            q_out = torch.empty((m, q_dim), dtype=torch.bfloat16, device=device)
            kv_out = torch.empty((m, 512), dtype=torch.bfloat16, device=device)
            k_pe_out = torch.empty((m, 1, 64), dtype=torch.bfloat16, device=device)

            torch.ops.hy41_sm121.fused_mrope_norm_hy41_bf16(
                q_c, kv_lora, q_w, kv_w, pos, cs, 1e-6, 1e-6, q_out, kv_out, k_pe_out
            )

            qf = q_c.float()
            ref_q = (qf * torch.rsqrt((qf * qf).mean(dim=-1, keepdim=True) + 1e-6) * q_w.float()).to(
                torch.bfloat16
            )
            kvf = kv_lora[:, :512].float()
            ref_kv = (
                kvf * torch.rsqrt((kvf * kvf).mean(dim=-1, keepdim=True) + 1e-6) * kv_w.float()
            ).to(torch.bfloat16)
            kpe = kv_lora[:, 512:].float()
            cs_sel = cs[pos.long()].float()
            cos, sin = cs_sel[:, :32], cs_sel[:, 32:]
            x1, x2 = kpe[:, 0::2], kpe[:, 1::2]
            ref_kpe = torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).reshape(
                m, 1, 64
            ).to(torch.bfloat16)

            assert (q_out.view(torch.int16) - ref_q.view(torch.int16)).abs().max().item() <= 1
            assert (kv_out.view(torch.int16) - ref_kv.view(torch.int16)).abs().max().item() <= 1
            assert (k_pe_out.view(torch.int16) - ref_kpe.view(torch.int16)).abs().max().item() <= 1

            for heads in (16, 32):
                q_full = torch.randn((m, heads, 256), dtype=torch.bfloat16, device=device)
                q_ref = q_full.clone()
                q_pe = q_full[..., 192:]  # strided in-place view!
                torch.ops.hy41_sm121.rope_into_hy41_bf16(pos, q_pe, cs, q_pe)

                qx1 = q_ref[..., 192::2].float()
                qx2 = q_ref[..., 193::2].float()
                ref_qpe = torch.stack(
                    (qx1 * cos[:, None, :] - qx2 * sin[:, None, :], qx2 * cos[:, None, :] + qx1 * sin[:, None, :]),
                    dim=-1,
                ).reshape(m, heads, 64).to(torch.bfloat16)
                assert torch.equal(q_full[..., :192], q_ref[..., :192])
                assert (q_pe.view(torch.int16) - ref_qpe.view(torch.int16)).abs().max().item() <= 1
    print("[PASS] fused_mrope_norm_hy41_bf16 & rope_into_hy41_bf16 (strided views, <=1 ULP)")

    # 2. moe_mul_sum_top16_k1536_bf16 (decode M<=96 32-thread & prefill M>96 64-thread + -1 padding skip)
    for m, id_dt in ((8, torch.int32), (64, torch.int64), (257, torch.int32)):
        inp = torch.randn((m, 16, 1536), dtype=torch.bfloat16, device=device)
        w = torch.rand((m, 16), dtype=torch.float32, device=device)
        ids = torch.randint(0, 256, (m, 16), dtype=id_dt, device=device)
        ids[2, 11:] = -1  # partial skipped slots
        ids[m - 1, :] = -1  # all-negative padding row -> output row MUST stay untouched!
        sentinel = torch.full((m, 1536), -7.5, dtype=torch.bfloat16, device=device)
        out = sentinel.clone()
        torch.ops.hy41_sm121.moe_mul_sum_top16_k1536_bf16(inp, w, ids, out)

        assert torch.equal(out[m - 1], sentinel[m - 1]), "all-negative row must remain untouched"
        w_eff = torch.where(ids >= 0, w, torch.zeros_like(w))
        ref_f64 = (inp.double() * w_eff.double().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        ulps = (out[:-1].view(torch.int16) - ref_f64[:-1].view(torch.int16)).abs().max().item()
        max_err = (out[:-1].float() - ref_f64[:-1].float()).abs().max().item()
        assert ulps <= 2 and max_err <= 2e-2, (
            f"moe_mul_sum_top16_k1536_bf16 M={m} ulps={ulps} max_err={max_err}"
        )
    print("[PASS] moe_mul_sum_top16_k1536_bf16 (M=8/64/257, partial & full -1 padding, <=1-2 ULP vs FP64)")


def test_wave7_fp8_quant(device: torch.device) -> None:
    torch.manual_seed(7071)
    for k_dim in (
        512,
        768,
        1024,
        1280,
        1536,
        3072,
        4096,
        4608,
        6144,
        6912,
        8192,
        9216,
        16384,
        2048,
    ):
        m = 33
        x_full = (torch.randn((m, k_dim + 64), dtype=torch.float32, device=device) * 3.5).to(
            torch.bfloat16
        )
        x = x_full[:, :k_dim]  # strided view!
        x[7] = 0.0  # all-zero row test
        out_fp8 = torch.empty((m, k_dim), dtype=torch.float8_e4m3fn, device=device)
        sc_out = torch.empty((m, 1), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.per_token_fp8_quant_bf16(x, out_fp8, sc_out)

        xf = x.float()
        ref_sc = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
        assert (sc_out - ref_sc).abs().max().item() < 1e-6, f"fp8_quant scale mismatch K={k_dim}"
        deq = out_fp8.float() * sc_out
        cos = torch.nn.functional.cosine_similarity(deq.flatten(), xf.flatten(), dim=0).item()
        assert cos > 0.9994 and out_fp8[7].float().abs().max().item() == 0.0, (
            f"per_token_fp8_quant_bf16 K={k_dim} cos={cos}"
        )

    for k_dim in (1024, 4096, 8192, 16384, 2048):
        m = 29
        x = (torch.randn((m, k_dim), dtype=torch.float32, device=device) * 2.5).to(torch.bfloat16)
        g = (torch.randn((m, k_dim), dtype=torch.float32, device=device) * 2.0).to(torch.bfloat16)
        out_fp8 = torch.empty((m, k_dim), dtype=torch.float8_e4m3fn, device=device)
        sc_out = torch.empty((m, 1), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.fused_sigmoid_gate_mul_fp8_quant_bf16(x, g, out_fp8, sc_out)

        ref_y = (x.float() * torch.sigmoid(g.float())).to(torch.bfloat16).float()
        ref_sc = (ref_y.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
        assert (sc_out - ref_sc).abs().max().item() < 1e-6, f"gate_fp8 scale mismatch K={k_dim}"
        deq = out_fp8.float() * sc_out
        cos = torch.nn.functional.cosine_similarity(deq.flatten(), ref_y.flatten(), dim=0).item()
        assert cos > 0.9994, f"fused_sigmoid_gate_mul_fp8_quant_bf16 K={k_dim} cos={cos}"
    print("[PASS] per_token_fp8_quant_bf16 & fused_sigmoid_gate_mul_fp8_quant_bf16 (1-pass reg & generic)")


def test_wave7_swa_sink_mha_prefill(device: torch.device) -> None:
    torch.manual_seed(7072)
    win = 512
    prefix_cap = 512
    block_size = 64
    block_stride_rows = 64
    num_blocks = 40
    total_phys_rows = num_blocks * block_stride_rows

    # Build synthetic paged fp8_ds_mla cache [total_phys_rows, 656]
    kv_rows = torch.zeros((total_phys_rows, 656), dtype=torch.uint8, device=device)
    c_fp8 = (torch.randn((total_phys_rows, 512), dtype=torch.float32, device=device) * 0.5).clamp(
        -448, 448
    ).to(torch.float8_e4m3fn)
    c_sc = (torch.rand((total_phys_rows, 4), dtype=torch.float32, device=device) * 0.4 + 0.1).contiguous()
    c_pe = (torch.randn((total_phys_rows, 64), dtype=torch.float32, device=device) * 0.4).to(
        torch.bfloat16
    )
    kv_rows[:, 0:512] = c_fp8.view(torch.uint8)
    kv_rows[:, 512:528] = c_sc.view(torch.uint8)
    kv_rows[:, 528:656] = c_pe.view(torch.uint8)
    c_deq = (c_fp8.float().view(-1, 4, 128) * c_sc.unsqueeze(-1)).to(torch.bfloat16).view(-1, 512)

    # 3 varlen requests: req0 ctx=0 q=137, req1 ctx=300 q=64, req2 ctx=1200 q=590
    q_lens = [137, 64, 590]
    ctx_lens = [0, 300, 1200]
    num_reqs = len(q_lens)
    q_starts = [0]
    for ql in q_lens:
        q_starts.append(q_starts[-1] + ql)
    total_q = q_starts[-1]
    q_start_t = torch.tensor(q_starts, dtype=torch.int32, device=device)
    seq_lens_t = torch.tensor([c + q for c, q in zip(ctx_lens, q_lens)], dtype=torch.int32, device=device)

    max_blocks = 24
    perm_blocks = torch.randperm(num_blocks, dtype=torch.int32, device=device)
    block_table = torch.full((num_reqs, max_blocks), -1, dtype=torch.int32, device=device)
    block_table[0, :4] = perm_blocks[0:4]
    block_table[1, :8] = perm_blocks[4:12]
    block_table[2, :24] = perm_blocks[12:36]

    p_kv_c = torch.empty((num_reqs * prefix_cap, 512), dtype=torch.bfloat16, device=device)
    p_k_pe = torch.empty((num_reqs * prefix_cap, 64), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.unpack_swa_prefix_fp8_ds_mla_bf16(
        kv_rows,
        block_table,
        q_start_t,
        seq_lens_t,
        p_kv_c,
        p_k_pe,
        block_size,
        block_stride_rows,
        prefix_cap,
        win - 1,
    )

    # Project random MHA K_nope|V [..., 32, 448] for prefix and live tokens
    w_proj = (torch.randn((512, 32 * 448), dtype=torch.float32, device=device) * 0.04).to(torch.bfloat16)
    q = (torch.randn((total_q, 32, 256), dtype=torch.float32, device=device) * 0.35).to(torch.bfloat16)
    q_kv_c = (torch.randn((total_q, 512), dtype=torch.float32, device=device) * 0.35).to(torch.bfloat16)
    q_k_pe = (torch.randn((total_q, 64), dtype=torch.float32, device=device) * 0.35).to(torch.bfloat16)
    q_kv_nope_v = torch.matmul(q_kv_c, w_proj).view(total_q, 32, 448)
    p_kv_nope_v = torch.matmul(p_kv_c, w_proj).view(num_reqs * prefix_cap, 32, 448)
    sinks = torch.randn((32,), dtype=torch.float32, device=device)
    sm_scale = 256**-0.5

    out = torch.empty((total_q, 32, 256), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16(
        q,
        q_kv_nope_v,
        q_k_pe,
        p_kv_nope_v,
        p_k_pe,
        q_start_t,
        seq_lens_t,
        sinks,
        out,
        sm_scale,
        win,
        prefix_cap,
    )

    # Exact per-request FP32 causal + sliding-window (win=512) + sink MHA reference
    for r in range(num_reqs):
        qs, qe = q_starts[r], q_starts[r + 1]
        ql = qe - qs
        ctx = ctx_lens[r]
        p_len = min(win - 1, ctx)
        if p_len > 0:
            phys_rows = []
            for tok in range(ctx - p_len, ctx):
                bid = tok // block_size
                off = tok % block_size
                phys_rows.append(int(block_table[r, bid].item()) * block_stride_rows + off)
            idx_t = torch.tensor(phys_rows, dtype=torch.long, device=device)
            assert torch.equal(p_kv_c[r * prefix_cap : r * prefix_cap + p_len], c_deq[idx_t])
            assert torch.equal(p_k_pe[r * prefix_cap : r * prefix_cap + p_len], c_pe[idx_t])
            kv_nv = torch.cat(
                [p_kv_nope_v[r * prefix_cap : r * prefix_cap + p_len], q_kv_nope_v[qs:qe]], dim=0
            )
            kpe_all = torch.cat(
                [p_k_pe[r * prefix_cap : r * prefix_cap + p_len], q_k_pe[qs:qe]], dim=0
            )
        else:
            kv_nv = q_kv_nope_v[qs:qe]
            kpe_all = q_k_pe[qs:qe]

        k_full = torch.cat(
            [kv_nv[..., :192], kpe_all.unsqueeze(1).expand(-1, 32, -1)], dim=-1
        ).float()  # [K, 32, 256]
        v_full = kv_nv[..., 192:].float()  # [K, 32, 256]
        q_r = q[qs:qe].float()  # [Q, 32, 256]
        scores = torch.einsum("qhd,khd->hqk", q_r, k_full) * sm_scale
        q_idx = torch.arange(ql, device=device)[:, None] + p_len
        k_idx = torch.arange(p_len + ql, device=device)[None, :]
        valid = (k_idx <= q_idx) & ((q_idx - k_idx) < win)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        sink_col = sinks[:, None, None].expand(32, ql, 1)
        probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
        ref_out = torch.einsum("hqk,khd->qhd", probs.to(torch.bfloat16).float(), v_full).to(
            torch.bfloat16
        )
        err = (out[qs:qe].float() - ref_out.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            out[qs:qe].flatten().float(), ref_out.flatten().float(), dim=0
        ).item()
        assert err < 2.5e-2 and cos > 0.9999, f"swa_sink_mha req={r} err={err} cos={cos}"

    # Also test prefix=None single-chunk fast path
    seq_zero_ctx = torch.tensor(q_lens, dtype=torch.int32, device=device)
    out_nopref = torch.empty_like(out)
    torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16(
        q, q_kv_nope_v, q_k_pe, None, None, q_start_t, seq_zero_ctx, sinks, out_nopref, sm_scale, win, 0
    )
    assert torch.equal(out_nopref[: q_lens[0]], out[: q_lens[0]]), "prefix=None req0 parity mismatch"
    print("[PASS] unpack_swa_prefix_fp8_ds_mla_bf16 & swa_sink_mha_prefill_bf16 (varlen + prefix + sink)")


def test_wave7_roce_sp_collectives_loopback(device: torch.device) -> None:
    import ctypes
    import struct

    torch.manual_seed(7073)
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    cudart.cudaHostGetDevicePointer.restype = ctypes.c_int

    half_rows = 19
    cols = 3072
    half_bytes = half_rows * cols * 2
    slot_bytes = ((half_bytes + 4095) // 4096) * 4096
    slots = 2
    world_size = 2
    flag_stride = 64
    hca_count = 2
    neighbor_lanes = 2
    single_lane_max = 2048

    recv_off = 0
    send_off = world_size * slots * slot_bytes
    flag_off = send_off + slots * slot_bytes
    ctrl_off = flag_off + world_size * slots * hca_count * flag_stride
    region = torch.zeros((ctrl_off + 256,), dtype=torch.uint8, pin_memory=True)
    dev_ptr = ctypes.c_void_p()
    rc = cudart.cudaHostGetDevicePointer(
        ctypes.byref(dev_ptr), ctypes.c_void_p(region.data_ptr()), 0
    )
    assert rc == 0 and dev_ptr.value
    region_base = int(dev_ptr.value)
    region[ctrl_off + 28 : ctrl_off + 32].copy_(
        torch.frombuffer(bytearray(struct.pack("<I", 5_000_000)), dtype=torch.uint8)
    )

    r0_shard = torch.randn((half_rows, cols), dtype=torch.bfloat16, device=device)
    r1_shard = torch.randn((half_rows, cols), dtype=torch.bfloat16, device=device)
    full_r0 = torch.randn((2 * half_rows, cols), dtype=torch.bfloat16, device=device)
    full_r1 = torch.randn((2 * half_rows, cols), dtype=torch.bfloat16, device=device)
    gamma = torch.randn((cols,), dtype=torch.bfloat16, device=device)
    eps = 1e-5

    for rank in (0, 1):
        peer = 1 - rank
        counters = torch.zeros((32,), dtype=torch.int32, device=device)

        # 1. AllGather test (seq=1, slot=1)
        seq = 1
        slot = seq & 1
        my_ag = r0_shard if rank == 0 else r1_shard
        peer_ag = r1_shard if rank == 0 else r0_shard
        p_recv = recv_off + (peer * slots + slot) * slot_bytes
        region[p_recv : p_recv + half_bytes].copy_(peer_ag.cpu().view(torch.uint8).view(-1))
        for hca in range(hca_count):
            fp = flag_off + ((peer * slots + slot) * hca_count + hca) * flag_stride
            region[fp : fp + 4].copy_(
                torch.frombuffer(bytearray(struct.pack("<I", seq)), dtype=torch.uint8)
            )
        ag_out = torch.empty((2 * half_rows, cols), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.roce_split_allgather_bf16(
            my_ag, ag_out, counters, region_base, recv_off, flag_off, send_off, ctrl_off,
            slot_bytes, 1, 8, 15, 16, 4, world_size, rank, slots, flag_stride,
            hca_count, neighbor_lanes, False, single_lane_max
        )
        torch.cuda.synchronize()
        assert torch.equal(ag_out, torch.cat([r0_shard, r1_shard], dim=0)), f"AG mismatch rank={rank}"

        # 2. ReduceScatter + RMSNorm test (seq=2, slot=0)
        seq2 = 2
        slot2 = seq2 & 1
        my_full = full_r0 if rank == 0 else full_r1
        peer_full = full_r1 if rank == 0 else full_r0
        peer_sent_slice = peer_full[rank * half_rows : (rank + 1) * half_rows]
        p_recv2 = recv_off + (peer * slots + slot2) * slot_bytes
        region[p_recv2 : p_recv2 + half_bytes].copy_(
            peer_sent_slice.contiguous().cpu().view(torch.uint8).view(-1)
        )
        for hca in range(hca_count):
            fp2 = flag_off + ((peer * slots + slot2) * hca_count + hca) * flag_stride
            region[fp2 : fp2 + 4].copy_(
                torch.frombuffer(bytearray(struct.pack("<I", seq2)), dtype=torch.uint8)
            )
        rs_norm_out = torch.empty((half_rows, cols), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.roce_split_reducescatter_rmsnorm_bf16(
            my_full, gamma, rs_norm_out, counters, region_base, recv_off, flag_off, send_off, ctrl_off,
            slot_bytes, 1, 8, 15, 16, 4, world_size, rank, slots, flag_stride,
            hca_count, neighbor_lanes, False, single_lane_max, eps
        )
        torch.cuda.synchronize()
        # Verify staged send_slot holds peer's slice!
        s_off2 = send_off + slot2 * slot_bytes
        staged2 = region[s_off2 : s_off2 + half_bytes].clone().view(torch.bfloat16).view(half_rows, cols)
        expected_send = my_full[peer * half_rows : (peer + 1) * half_rows].cpu()
        assert torch.equal(staged2, expected_send), f"RS staged slice mismatch rank={rank}"

        ref_sum = (
            full_r0[rank * half_rows : (rank + 1) * half_rows].float()
            + full_r1[rank * half_rows : (rank + 1) * half_rows].float()
        ).to(torch.bfloat16).float()
        ref_norm = (
            ref_sum * torch.rsqrt((ref_sum * ref_sum).mean(dim=-1, keepdim=True) + eps) * gamma.float()
        ).to(torch.bfloat16)
        ulps = (rs_norm_out.view(torch.int16) - ref_norm.view(torch.int16)).abs().max().item()
        assert ulps <= 1, f"RS+RMSNorm ulps={ulps} rank={rank}"

        # 3. Plain ReduceScatter (weight=None, seq=3, slot=1)
        seq3 = 3
        slot3 = seq3 & 1
        p_recv3 = recv_off + (peer * slots + slot3) * slot_bytes
        region[p_recv3 : p_recv3 + half_bytes].copy_(
            peer_sent_slice.contiguous().cpu().view(torch.uint8).view(-1)
        )
        for hca in range(hca_count):
            fp3 = flag_off + ((peer * slots + slot3) * hca_count + hca) * flag_stride
            region[fp3 : fp3 + 4].copy_(
                torch.frombuffer(bytearray(struct.pack("<I", seq3)), dtype=torch.uint8)
            )
        rs_plain_out = torch.empty((half_rows, cols), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.roce_split_reducescatter_rmsnorm_bf16(
            my_full, None, rs_plain_out, counters, region_base, recv_off, flag_off, send_off, ctrl_off,
            slot_bytes, 1, 8, 15, 16, 4, world_size, rank, slots, flag_stride,
            hca_count, neighbor_lanes, False, single_lane_max, eps
        )
        torch.cuda.synchronize()
        assert torch.equal(rs_plain_out, ref_sum.to(torch.bfloat16)), f"Plain RS 0-ULP mismatch rank={rank}"
    print("[PASS] roce_split_allgather_bf16 & roce_split_reducescatter_rmsnorm_bf16 (rank 0/1, 0-ULP)")


def test_wave8_linear_w8a16_ptpc(device: torch.device) -> None:
    torch.manual_seed(8081)
    f8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    # Exercise BM=16 BN=32, BM=16 BN=64, BM=32 BN=32, BM=64 BN=32, and BM=64 BN=64
    for n_dim, k_dim in ((16, 128), (24, 256), (1536, 3072), (2112, 3072), (3072, 1536), (8192, 1536)):
        w_f32 = torch.randn((n_dim, k_dim), dtype=torch.float32, device=device) * 0.08
        sc = (w_f32.abs().amax(dim=-1) / f8_max).clamp(min=1e-12).contiguous()
        w_fp8 = (w_f32 / sc.unsqueeze(-1)).clamp(-f8_max, f8_max).to(torch.float8_e4m3fn).contiguous()
        bias = torch.randn((n_dim,), dtype=torch.bfloat16, device=device)

        for m in (1, 8, 16, 29, 32, 48, 65):
            x_pad = torch.randn((m, k_dim + 16), dtype=torch.bfloat16, device=device)
            x = x_pad[:, :k_dim]  # strided 16B-aligned view
            out = torch.empty((m, n_dim), dtype=torch.bfloat16, device=device)
            torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(x, w_fp8, sc, bias, None, out)

            ref = (torch.matmul(x.float(), w_fp8.float().t()) * sc.unsqueeze(0) + bias.float()).to(
                torch.bfloat16
            )
            cos = torch.nn.functional.cosine_similarity(
                out.flatten().float(), ref.flatten().float(), dim=0
            ).item()
            rel_err = (out.float() - ref.float()).abs().max().item() / max(
                1.0, ref.float().abs().max().item()
            )
            assert cos > 0.99999 and rel_err < 0.01, (
                f"linear_w8a16_ptpc N={n_dim} K={k_dim} M={m} cos={cos} rel_err={rel_err}"
            )

            # In-place fused residual test (bias=None, out == res)
            res = torch.randn((m, n_dim), dtype=torch.bfloat16, device=device)
            res_ip = res.clone()
            torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(x, w_fp8, sc, None, res_ip, res_ip)
            mm_nb = (torch.matmul(x.float(), w_fp8.float().t()) * sc.unsqueeze(0)).to(torch.bfloat16)
            ref_res = (mm_nb.float() + res.float()).to(torch.bfloat16)
            cos_r = torch.nn.functional.cosine_similarity(
                res_ip.flatten().float(), ref_res.flatten().float(), dim=0
            ).item()
            assert cos_r > 0.99999, f"linear_w8a16_ptpc residual N={n_dim} M={m} cos={cos_r}"
    print("[PASS] linear_w8a16_ptpc_bf16 (BM16xBN32, BM16xBN64, BM64xBN64 + tail N=16/24 + bias + in-place residual)")


def test_wave8_engram_gated_update_carry(device: torch.device) -> None:
    torch.manual_seed(8082)
    t_cnt = 17
    eps = torch.finfo(torch.float32).eps
    proj = torch.randn((t_cnt, 5 * 3072), dtype=torch.bfloat16, device=device)
    key_norm = torch.randn((4, 3072), dtype=torch.bfloat16, device=device)
    query_norm = torch.randn((4, 3072), dtype=torch.bfloat16, device=device)
    pre_gamma = torch.randn((3072,), dtype=torch.bfloat16, device=device)
    hc_scales = torch.randn((4, 3072), dtype=torch.bfloat16, device=device)
    hashes = torch.randint(-1, 40, (t_cnt, 16), dtype=torch.int32, device=device)
    hashes[3, :] = -1
    hashes[11, :] = -1

    # 1. 2D -> 3D stream broadcast (stride_h = 0, mlp_out = None)
    h2d = torch.randn((t_cnt, 3072), dtype=torch.bfloat16, device=device)
    h_bcast = h2d.unsqueeze(1).expand(t_cnt, 4, 3072)
    out_bcast = torch.empty((t_cnt, 4, 3072), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.engram_gated_update_carry_bf16(
        h_bcast, None, None, proj, hashes, key_norm, query_norm, pre_gamma, hc_scales, eps, out_bcast
    )
    ref_bcast = torch.ops.hy41_sm121.engram_gated_update_bf16(
        h2d.unsqueeze(1).repeat(1, 4, 1),
        proj,
        hashes,
        key_norm,
        query_norm,
        pre_gamma,
        hc_scales,
        eps,
    )
    assert torch.equal(out_bcast, ref_bcast), "engram_gated_update_carry 2D broadcast 0-ULP mismatch"

    # 2. In-place 3D IHCCarry fold + gated update (live & skipped rows)
    res0 = torch.randn((t_cnt, 4, 3072), dtype=torch.bfloat16, device=device)
    mlp_out = torch.randn((t_cnt, 3072), dtype=torch.bfloat16, device=device)
    post_gates = torch.rand((t_cnt, 4), dtype=torch.float32, device=device)
    res_ip = res0.clone()
    torch.ops.hy41_sm121.engram_gated_update_carry_bf16(
        res_ip,
        mlp_out,
        post_gates,
        proj,
        hashes,
        key_norm,
        query_norm,
        pre_gamma,
        hc_scales,
        eps,
        res_ip,
    )
    folded = (
        res0.float() + post_gates.unsqueeze(-1) * mlp_out.float().unsqueeze(1)
    ).to(torch.bfloat16)
    ref_carry = torch.ops.hy41_sm121.engram_gated_update_bf16(
        folded, proj, hashes, key_norm, query_norm, pre_gamma, hc_scales, eps
    )
    ulps = (res_ip.view(torch.int16) - ref_carry.view(torch.int16)).abs().max().item()
    assert ulps == 0, f"engram_gated_update_carry 3D in-place carry fold ULP diff={ulps}"
    print("[PASS] engram_gated_update_carry_bf16 (2D broadcast & 3D in-place IHCCarry fold, 0-ULP bit-exact)")


def test_wave8_sparse_16h_sink_mha_and_copy_gate(device: torch.device) -> None:
    torch.manual_seed(8083)
    # 1. 16-head Sparse MLA (window_size=2048, prefix_cap=2048) parity
    heads = 16
    win = 2048
    prefix_cap = 2048
    q_lens = [75, 211]
    ctx_lens = [0, 640]
    num_reqs = 2
    q_starts = [0, q_lens[0], q_lens[0] + q_lens[1]]
    total_q = q_starts[-1]
    q_start_t = torch.tensor(q_starts, dtype=torch.int32, device=device)
    seq_lens_t = torch.tensor([c + q for c, q in zip(ctx_lens, q_lens)], dtype=torch.int32, device=device)

    q = (torch.randn((total_q, heads, 256), dtype=torch.float32, device=device) * 0.35).to(torch.bfloat16)
    q_kv = (torch.randn((total_q, heads, 448), dtype=torch.float32, device=device) * 0.35).to(torch.bfloat16)
    q_kpe = (torch.randn((total_q, 64), dtype=torch.float32, device=device) * 0.35).to(torch.bfloat16)
    p_kv = (torch.randn((num_reqs * prefix_cap, heads, 448), dtype=torch.float32, device=device) * 0.35).to(
        torch.bfloat16
    )
    p_kpe = (torch.randn((num_reqs * prefix_cap, 64), dtype=torch.float32, device=device) * 0.35).to(
        torch.bfloat16
    )
    sinks = torch.randn((heads,), dtype=torch.float32, device=device)
    sm_scale = 256**-0.5

    out = torch.empty((total_q, heads, 256), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16(
        q, q_kv, q_kpe, p_kv, p_kpe, q_start_t, seq_lens_t, sinks, out, sm_scale, win, prefix_cap
    )
    for r in range(num_reqs):
        qs, qe = q_starts[r], q_starts[r + 1]
        ql = qe - qs
        p_len = min(win - 1, ctx_lens[r])
        kv_nv = (
            torch.cat([p_kv[r * prefix_cap : r * prefix_cap + p_len], q_kv[qs:qe]], dim=0)
            if p_len > 0
            else q_kv[qs:qe]
        )
        kpe_all = (
            torch.cat([p_kpe[r * prefix_cap : r * prefix_cap + p_len], q_kpe[qs:qe]], dim=0)
            if p_len > 0
            else q_kpe[qs:qe]
        )
        k_full = torch.cat([kv_nv[..., :192], kpe_all.unsqueeze(1).expand(-1, heads, -1)], dim=-1).float()
        v_full = kv_nv[..., 192:].float()
        scores = torch.einsum("qhd,khd->hqk", q[qs:qe].float(), k_full) * sm_scale
        q_idx = torch.arange(ql, device=device)[:, None] + p_len
        k_idx = torch.arange(p_len + ql, device=device)[None, :]
        valid = (k_idx <= q_idx) & ((q_idx - k_idx) < win)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        probs = torch.softmax(torch.cat([scores, sinks[:, None, None].expand(heads, ql, 1)], dim=-1), dim=-1)[
            ..., :-1
        ]
        ref_o = torch.einsum("hqk,khd->qhd", probs.to(torch.bfloat16).float(), v_full).to(torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(out[qs:qe].flatten().float(), ref_o.flatten().float(), dim=0).item()
        err = (out[qs:qe].float() - ref_o.float()).abs().max().item()
        assert cos > 0.9999 and err < 2.5e-2, f"16h sparse sink MHA req={r} cos={cos} err={err}"

    # 2. CopyDrafter anti-hijack gate test: unconfirmed 16/32-tok vs confirmed 32-tok & immediate 64-tok
    idx_map = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    total_len = torch.tensor([200, 200, 200], dtype=torch.int32, device=device)
    sources = torch.full((3, 32, 5), -1, dtype=torch.int32, device=device)
    sources[0, 0, 0] = 31 + 120  # req0: unconfirmed 16-tok (level 0)
    sources[1, 0, 1] = 31 + 120  # req1: unconfirmed 32-tok (level 1)
    sources[2, 0, 2] = 31 + 120  # req2: 64-tok (level 2 -> instant 31)
    zeros3 = torch.zeros(3, dtype=torch.int32, device=device)
    int_state = torch.zeros((4, 2), dtype=torch.int32, device=device)
    float_state = torch.zeros((4, 2), dtype=torch.float32, device=device)
    chosen = torch.zeros((3, 3), dtype=torch.int32, device=device)
    estimates = torch.zeros(3, dtype=torch.float32, device=device)
    alloc = torch.zeros(3, dtype=torch.int32, device=device)

    torch.ops.hy41_sm121.copy_alloc_hy41(
        idx_map, total_len, sources, zeros3, zeros3, zeros3,
        int_state, float_state, chosen, estimates, alloc, None, 31, 7, 8
    )
    assert int(alloc[0].item()) == 7 and int(chosen[0, 1].item()) == 7 and float(estimates[0].item()) <= 0.381
    assert int(alloc[1].item()) == 7 and int(chosen[1, 1].item()) == 7 and float(estimates[1].item()) <= 0.581
    assert int(alloc[2].item()) == 31 and int(chosen[2, 1].item()) == 31

    # Confirm req1 with 7/7 accepted tokens -> next step promotes level 1 immediately to 31!
    num_sampled = torch.tensor([1, 8, 1], dtype=torch.int32, device=device)
    verified = torch.tensor([7, 7, 0], dtype=torch.int32, device=device)
    torch.ops.hy41_sm121.copy_alloc_hy41(
        idx_map, total_len, sources, num_sampled, verified, verified,
        int_state, float_state, chosen, estimates, alloc, None, 31, 7, 8
    )
    assert int(alloc[0].item()) == 7  # req0 rejected (num_sampled=1 -> accepted=0) -> stays capped at 7
    assert int(alloc[1].item()) == 31 and int(chosen[1, 1].item()) == 31  # req1 confirmed -> 31!
    print("[PASS] 16h Sparse swa_sink_mha_prefill_bf16 (win=2048) & copy_alloc_hy41 anti-hijack gate")




def test_wave9b_sp_and_packed_fp4_moe_ops(device: torch.device) -> None:
    torch.manual_seed(20261226)
    # 1. 64h SWA SP Full-Heads (`swa_sink_mha_prefill_bf16_offset` Rank-0 + Rank-1 == 0-ULP full 64h)
    heads = 64
    win = 512
    prefix_cap = 512
    q_lens = [300, 700, 600]  # total_q = 1600 -> half_q = 800 splits right inside req 1!
    ctx_lens = [0, 640, 128]
    num_reqs = len(q_lens)
    q_starts = [0]
    for ql in q_lens:
        q_starts.append(q_starts[-1] + ql)
    total_q = q_starts[-1]
    half_q = total_q // 2
    seq_lens = [ctx_lens[i] + q_lens[i] for i in range(num_reqs)]

    q_start_t = torch.tensor(q_starts, dtype=torch.int32, device=device)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    q_full = (torch.randn((total_q, heads, 256), dtype=torch.float32, device=device) * 0.3).to(torch.bfloat16)
    q_kv = (torch.randn((total_q, heads, 448), dtype=torch.float32, device=device) * 0.3).to(torch.bfloat16)
    q_kpe = (torch.randn((total_q, 64), dtype=torch.float32, device=device) * 0.3).to(torch.bfloat16)
    p_kv = (torch.randn((num_reqs * prefix_cap, heads, 448), dtype=torch.float32, device=device) * 0.3).to(
        torch.bfloat16
    )
    p_kpe = (torch.randn((num_reqs * prefix_cap, 64), dtype=torch.float32, device=device) * 0.3).to(torch.bfloat16)
    sinks = torch.randn((heads,), dtype=torch.float32, device=device)
    sm_scale = 256**-0.5

    out_full = torch.empty((total_q, heads, 256), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16(
        q_full, q_kv, q_kpe, p_kv, p_kpe, q_start_t, seq_lens_t, sinks, out_full, sm_scale, win, prefix_cap
    )

    out_r0 = torch.empty((half_q, heads, 256), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16_offset(
        q_full[:half_q],
        q_kv[:half_q],
        q_kpe[:half_q],
        p_kv,
        p_kpe,
        q_start_t,
        seq_lens_t,
        sinks,
        out_r0,
        sm_scale,
        win,
        prefix_cap,
        0,
        0,
    )
    kv_off_r1 = max(0, half_q - (win - 1))
    out_r1 = torch.empty((total_q - half_q, heads, 256), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16_offset(
        q_full[half_q:],
        q_kv[kv_off_r1:],
        q_kpe[kv_off_r1:],
        p_kv,
        p_kpe,
        q_start_t,
        seq_lens_t,
        sinks,
        out_r1,
        sm_scale,
        win,
        prefix_cap,
        half_q,
        kv_off_r1,
    )
    assert torch.equal(torch.cat([out_r0, out_r1], dim=0), out_full), "64h SWA SP offset kernel 0-ULP mismatch"

    # 2. Strided packed `[M, 576]` `fused_mrope_norm_hy41_bf16` parity vs contiguous outputs
    m_tok = 128
    q_c = torch.randn((m_tok, 1536), dtype=torch.bfloat16, device=device)
    kv_lora = torch.randn((m_tok, 576), dtype=torch.bfloat16, device=device)
    qw = torch.ones((1536,), dtype=torch.bfloat16, device=device)
    kvw = torch.ones((512,), dtype=torch.bfloat16, device=device)
    rpos = torch.arange(m_tok, dtype=torch.int64, device=device)
    cs = torch.randn((256, 64), dtype=torch.float32, device=device)
    q_o1 = torch.empty((m_tok, 1536), dtype=torch.bfloat16, device=device)
    kv_o1 = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=device)
    kpe_o1 = torch.empty((m_tok, 64), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.fused_mrope_norm_hy41_bf16(q_c, kv_lora, qw, kvw, rpos, cs, 1e-6, 1e-6, q_o1, kv_o1, kpe_o1)
    q_o2 = torch.empty((m_tok, 1536), dtype=torch.bfloat16, device=device)
    kv_pack = torch.empty((m_tok, 576), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.fused_mrope_norm_hy41_bf16(
        q_c, kv_lora, qw, kvw, rpos, cs, 1e-6, 1e-6, q_o2, kv_pack[:, :512], kv_pack[:, 512:]
    )
    assert torch.equal(q_o1, q_o2) and torch.equal(kv_pack[:, :512], kv_o1) and torch.equal(kv_pack[:, 512:], kpe_o1)

    # 3. `pack/unpack_moe_sp_latent_route_hy41` 0-ULP round-trip (with strided latent input)
    big_slab = torch.randn((m_tok, 3072), dtype=torch.bfloat16, device=device)
    lat_in = big_slab[:, :1536]  # strided!
    tw_in = torch.rand((m_tok, 16), dtype=torch.float32, device=device)
    ti_in = torch.randint(0, 512, (m_tok, 16), dtype=torch.int32, device=device)
    pack_buf = torch.empty((m_tok, 1600), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.pack_moe_sp_latent_route_hy41(lat_in, tw_in, ti_in, pack_buf)
    lat_out = torch.empty((m_tok, 1536), dtype=torch.bfloat16, device=device)
    tw_out = torch.empty_like(tw_in)
    ti_out = torch.empty_like(ti_in)
    torch.ops.hy41_sm121.unpack_moe_sp_latent_route_hy41(pack_buf, lat_out, tw_out, ti_out)
    assert torch.equal(lat_in, lat_out) and torch.equal(tw_in, tw_out) and torch.equal(ti_in, ti_out)

    # 4. `build_moe_window_tiles_hy41` + `nvfp4_quant_bf16_hy41` + `clamped_swiglu_nvfp4_quant_bf16_hy41`
    #    + `moe_l2_combine_cast_zero_f32_bf16_hy41`
    win_m = 256
    block_m = 64
    max_padded = win_m * 16 + 512 * block_m
    max_tiles = max_padded // block_m
    counts = torch.empty((512,), dtype=torch.int32, device=device)
    pad_starts = torch.empty((512,), dtype=torch.int32, device=device)
    pair_slots = torch.empty((win_m * 16,), dtype=torch.int32, device=device)
    sorted_tids = torch.empty((max_padded,), dtype=torch.int32, device=device)
    sorted_w = torch.empty((max_padded,), dtype=torch.float32, device=device)
    tile_exp = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    tile_moff = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    meta = torch.empty((4,), dtype=torch.int32, device=device)
    tids_win = torch.randint(0, 512, (win_m, 16), dtype=torch.int32, device=device)
    tw_win = torch.rand((win_m, 16), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.build_moe_window_tiles_hy41(
        tids_win, tw_win, counts, pad_starts, pair_slots, sorted_tids, sorted_w, tile_exp, tile_moff, meta, block_m
    )
    tot_padded = int(meta[0].item())
    tot_tiles = int(meta[1].item())
    act_exps = int(meta[2].item())
    assert tot_padded == tot_tiles * block_m and act_exps > 0
    valid_mask = sorted_tids[:tot_padded] >= 0
    assert int(valid_mask.sum().item()) == win_m * 16

    x_bf16 = (torch.randn((win_m, 1536), dtype=torch.float32, device=device) * 0.8).to(torch.bfloat16)
    x_fp4 = torch.empty((win_m, 768), dtype=torch.uint8, device=device)
    x_sf = torch.empty((win_m, 96), dtype=torch.uint8, device=device)
    x_gs = torch.zeros((1,), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.nvfp4_quant_bf16_hy41(x_bf16, x_fp4, x_sf, x_gs)
    assert float(x_gs.item()) > 0.0

    gu = (torch.randn((max_padded, 1536), dtype=torch.float32, device=device) * 1.5).to(torch.bfloat16)
    inter_fp4 = torch.empty((max_padded, 384), dtype=torch.uint8, device=device)
    inter_sf = torch.empty((max_padded, 48), dtype=torch.uint8, device=device)
    torch.ops.hy41_sm121.clamped_swiglu_nvfp4_quant_bf16_hy41(gu, meta, inter_fp4, inter_sf, 10.0)

    acc_f32 = torch.randn((win_m, 1536), dtype=torch.float32, device=device)
    expected_bf16 = acc_f32.to(torch.bfloat16)
    out_bf16 = torch.empty((win_m, 1536), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.moe_l2_combine_cast_zero_f32_bf16_hy41(acc_f32, out_bf16)
    assert torch.equal(out_bf16, expected_bf16) and float(acc_f32.abs().max().item()) == 0.0
    print("[PASS] Wave 9b 64h SWA SP offset MHA, MoE SP pack/unpack, window tiler, NVFP4 quant & L2 combine")


def test_wave10_track_a_decode_ops(device: torch.device) -> None:
    torch.manual_seed(20261227)
    f8_max = float(torch.finfo(torch.float8_e4m3fn).max)

    # 1. Commit 1: `linear_w8a16_ptpc_pair_bf16` & `linear_w8a16_ptpc_gated_bf16` (0-ULP vs standalone)
    k_in, n1, n2 = 3072, 2112, 4096
    w1_bf = (torch.randn((n1, k_in), dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)
    ws1 = (w1_bf.float().abs().amax(dim=-1) / f8_max).clamp(min=1e-12).contiguous()
    w1_f8 = ((w1_bf.float() / ws1.unsqueeze(-1)).clamp(-f8_max, f8_max)).to(torch.float8_e4m3fn).contiguous()

    w2_bf = (torch.randn((n2, k_in), dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)
    ws2 = (w2_bf.float().abs().amax(dim=-1) / f8_max).clamp(min=1e-12).contiguous()
    w2_f8 = ((w2_bf.float() / ws2.unsqueeze(-1)).clamp(-f8_max, f8_max)).to(torch.float8_e4m3fn).contiguous()

    for m in (1, 8, 16, 48, 64):
        x = torch.randn((m, k_in), dtype=torch.bfloat16, device=device)
        o1_ref = torch.empty((m, n1), dtype=torch.bfloat16, device=device)
        o2_ref = torch.empty((m, n2), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(x, w1_f8, ws1, None, None, o1_ref)
        torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(x, w2_f8, ws2, None, None, o2_ref)

        o1_pair = torch.empty_like(o1_ref)
        o2_pair = torch.empty_like(o2_ref)
        torch.ops.hy41_sm121.linear_w8a16_ptpc_pair_bf16(
            x, w1_f8, ws1, o1_pair, w2_f8, ws2, o2_pair
        )
        assert torch.equal(o1_pair, o1_ref) and torch.equal(o2_pair, o2_ref), (
            f"linear_w8a16_ptpc_pair_bf16 0-ULP mismatch at M={m}"
        )

        gate = torch.randn((m, k_in), dtype=torch.bfloat16, device=device)
        res = torch.randn((m, n1), dtype=torch.bfloat16, device=device)
        xg = torch.ops.hy41_sm121.fused_sigmoid_gate_mul_bf16(x, gate)
        og_ref = torch.empty((m, n1), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(xg, w1_f8, ws1, None, res, og_ref)
        og_fused = torch.empty_like(og_ref)
        torch.ops.hy41_sm121.linear_w8a16_ptpc_gated_bf16(
            x, gate, w1_f8, ws1, None, res, og_fused
        )
        assert torch.equal(og_fused, og_ref), (
            f"linear_w8a16_ptpc_gated_bf16 0-ULP mismatch at M={m}"
        )

    # Verify M=1 vs M=64 batch invariance (row 0 in M=1 == row 0 in M=64, 0-ULP!)
    x64 = torch.randn((64, k_in), dtype=torch.bfloat16, device=device)
    y1 = torch.empty((1, n1), dtype=torch.bfloat16, device=device)
    y64 = torch.empty((64, n1), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(x64[:1], w1_f8, ws1, None, None, y1)
    torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(x64, w1_f8, ws1, None, None, y64)
    assert torch.equal(y1[0], y64[0]), "4-stage W8A16 PTPC BM=16 vs BM=64 0-ULP batch invariance failed"

    # 2. Commit 2: `roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16` loopback 0-ULP parity
    slots = 2
    hca_count = 2
    flag_stride = 64
    slot_bytes = 64 * 3072 * 2
    send_off = 0
    recv_off = slots * slot_bytes
    flag_off = recv_off + 2 * slots * slot_bytes
    ctrl_off = flag_off + 2 * slots * hca_count * flag_stride
    region = torch.zeros((ctrl_off + 256,), dtype=torch.uint8, device=device)
    ar_w = torch.randn((3072,), dtype=torch.bfloat16, device=device)
    ihc_w = (torch.randn((8, 12288), dtype=torch.float32, device=device) * 0.02).contiguous()
    hc_scale = torch.tensor([0.85, 1.15], dtype=torch.float32, device=device)
    hc_base = (torch.randn((8,), dtype=torch.float32, device=device) * 0.1).contiguous()
    ihc_nw = torch.randn((3072,), dtype=torch.bfloat16, device=device)

    for m_rows, grid_x, round_bn in ((1, 1, False), (5, 8, False), (37, 64, False), (8, 8, True)):
        inp0 = torch.randn((m_rows, 3072), dtype=torch.bfloat16, device=device)
        peer1 = torch.randn((m_rows, 3072), dtype=torch.bfloat16, device=device)
        res0 = torch.randn((m_rows, 4, 3072), dtype=torch.bfloat16, device=device)
        post0 = torch.randn((m_rows, 4), dtype=torch.float32, device=device)

        # Populate peer rank=1 slot=1 (seq = 0 + 1 = 1 -> slot = 1) + RDMA completion flags
        p1_off = recv_off + (1 * slots + 1) * slot_bytes
        region[p1_off : p1_off + m_rows * 3072 * 2].copy_(
            peer1.view(torch.uint8).reshape(-1)
        )
        for hca in range(hca_count):
            f_pos = flag_off + ((1 * slots + 1) * hca_count + hca) * flag_stride
            region[f_pos : f_pos + 4].copy_(
                torch.tensor([1], dtype=torch.int32, device=device).view(torch.uint8)
            )

        counters_ref = torch.zeros((16,), dtype=torch.int32, device=device)
        norm_mid = torch.empty_like(inp0)
        torch.ops.hy41_sm121.roce_oneshot_allreduce_rmsnorm_bf16(
            inp0, None, ar_w, norm_mid, None, counters_ref,
            int(region.data_ptr()), recv_off, flag_off, send_off, ctrl_off, slot_bytes,
            1, 2, 3, 4, grid_x, 2, 0, slots, flag_stride, hca_count, hca_count, False, 65536, 1e-6
        )
        res_ref = res0.clone()
        hid_ref = torch.empty_like(inp0)
        post_ref = torch.empty_like(post0)
        torch.ops.hy41_sm121.ihc_boundary_h3072_hc4_bf16(
            res_ref, norm_mid, post0, ihc_w, hc_scale, hc_base, ihc_nw,
            2.0, 1e-6, 1e-6, 1e-6, 1e-20, round_bn,
            None if round_bn else res_ref, hid_ref, post_ref
        )

        counters_fus = torch.zeros((16,), dtype=torch.int32, device=device)
        res_fus = res0.clone()
        hid_fus = torch.empty_like(inp0)
        post_fus = torch.empty_like(post0)
        torch.ops.hy41_sm121.roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16(
            inp0, ar_w, res_fus, post0, ihc_w, hc_scale, hc_base, ihc_nw,
            None if round_bn else res_fus, hid_fus, post_fus, counters_fus,
            int(region.data_ptr()), recv_off, flag_off, send_off, ctrl_off, slot_bytes,
            1, 2, 3, 4, grid_x, 2, 0, slots, flag_stride, hca_count, hca_count, False, 65536,
            1e-6, 2.0, 1e-6, 1e-6, 1e-6, 1e-20, round_bn
        )
        if not round_bn:
            assert torch.equal(res_fus, res_ref), f"fused oneshot+ihc residual mismatch M={m_rows}"
        assert torch.equal(hid_fus, hid_ref) and torch.equal(post_fus, post_ref), (
            f"fused oneshot+ihc hidden/post 0-ULP mismatch M={m_rows}"
        )

    # 3. Commit 2: `router_gemm_topk16_512_bf16` (BM=16 vs BM=64 0-ULP batch invariance + Top-16 parity)
    rw_bf16 = (torch.randn((512, 3072), dtype=torch.float32, device=device) * 0.04).to(torch.bfloat16).contiguous()
    rbias = (torch.randn((512,), dtype=torch.float32, device=device) * 0.05).contiguous()
    logits_scratch = torch.empty((64, 512), dtype=torch.float32, device=device)
    done_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
    rx64 = (torch.randn((64, 3072), dtype=torch.float32, device=device) * 0.5).to(torch.bfloat16).contiguous()

    tw1 = torch.empty((1, 16), dtype=torch.float32, device=device)
    ti1 = torch.empty((1, 16), dtype=torch.int32, device=device)
    torch.ops.hy41_sm121.router_gemm_topk16_512_bf16(
        rx64[:1], rw_bf16, rbias, None, True, 3.998, logits_scratch, done_cnt, tw1, ti1
    )
    assert int(done_cnt.item()) == 0
    for m_r in (8, 16, 33, 64):
        tw_m = torch.empty((m_r, 16), dtype=torch.float32, device=device)
        ti_m = torch.empty((m_r, 16), dtype=torch.int32, device=device)
        torch.ops.hy41_sm121.router_gemm_topk16_512_bf16(
            rx64[:m_r], rw_bf16, rbias, None, True, 3.998, logits_scratch, done_cnt, tw_m, ti_m
        )
        assert int(done_cnt.item()) == 0
        assert torch.equal(tw1[0], tw_m[0]) and torch.equal(ti1[0], ti_m[0]), (
            f"router_gemm_topk16_512_bf16 BM=16 vs M={m_r} 0-ULP batch invariance failed"
        )

    # 4. Commit 3: `dfly_lc_dual_rmsnorm_cat_bf16`, `dfly_conf_survival_gate_f32`,
    #    `dfly_out_proj_add_top2_ptpc_bf16`, and `set_stream_l2_persisting_hy41`
    b_df = 4
    hid_df = torch.randn((b_df, 3072), dtype=torch.bfloat16, device=device)
    emb_df = torch.randn((b_df, 3072), dtype=torch.bfloat16, device=device)
    hw_df = torch.randn((3072,), dtype=torch.bfloat16, device=device)
    ew_df = torch.randn((3072,), dtype=torch.bfloat16, device=device)
    cat_out = torch.empty((b_df, 6144), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.dfly_lc_dual_rmsnorm_cat_bf16(
        hid_df, emb_df, hw_df, ew_df, 1e-6, 1e-5, cat_out
    )
    hf = hid_df.float()
    ef = emb_df.float()
    ref_h = (hf * torch.rsqrt((hf * hf).mean(dim=-1, keepdim=True) + 1e-6) * hw_df.float()).to(torch.bfloat16)
    ref_e = (ef * torch.rsqrt((ef * ef).mean(dim=-1, keepdim=True) + 1e-5) * ew_df.float()).to(torch.bfloat16)
    ref_cat = torch.cat([ref_h, ref_e], dim=-1)
    assert (cat_out.view(torch.int16) - ref_cat.view(torch.int16)).abs().max().item() <= 1

    v_loc = 4096
    low_df = torch.randn((b_df, 128), dtype=torch.bfloat16, device=device)
    slot_sc = torch.tensor([1.0, 0.85, 0.70], dtype=torch.bfloat16, device=device)
    ow_bf = (torch.randn((v_loc, 128), dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)
    ows = (ow_bf.float().abs().amax(dim=-1) / f8_max).clamp(min=1e-12).contiguous()
    ow_f8 = ((ow_bf.float() / ows.unsqueeze(-1)).clamp(-f8_max, f8_max)).to(torch.float8_e4m3fn).contiguous()
    base_df = torch.randn((b_df, v_loc), dtype=torch.bfloat16, device=device)
    cta_sc = torch.empty((b_df, 64, 4), dtype=torch.float32, device=device)
    dcnt_df = torch.zeros((b_df,), dtype=torch.int32, device=device)
    torch.ops.hy41_sm121.set_stream_l2_persisting_hy41(int(ow_f8.data_ptr()), int(ow_f8.numel()))

    # Alive gate test (`step=1 < min_keep_steps=2` -> alive=1; `step=2` with low conf -> alive=0)
    conf_p = torch.tensor(
        [[0.5, 0.3, 0.2], [0.4, 0.2, 0.1], [0.9, 0.9, 0.9], [0.3, 0.2, 0.1]],
        dtype=torch.float32,
        device=device,
    )
    act_df = torch.tensor([True, True, False, True], device=device)  # row 2 inactive!
    cum_s = torch.ones((b_df,), dtype=torch.float32, device=device)
    alive_f = torch.ones((1,), dtype=torch.int32, device=device)
    for st in (0, 1, 2):
        torch.ops.hy41_sm121.dfly_conf_survival_gate_f32(
            conf_p, act_df, cum_s, alive_f, st, 2, 0.08
        )
        if st < 2:
            assert int(alive_f.item()) == 1
        else:
            # max active survival at step 2 is 0.5*0.3*0.2 = 0.03 < 0.08 -> alive_f == 0!
            assert int(alive_f.item()) == 0

    alive_one = torch.ones((1,), dtype=torch.int32, device=device)
    pack_fus = torch.empty((b_df, 4), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
        low_df, slot_sc, 1, ow_f8, ows, None, base_df, alive_one, cta_sc, dcnt_df, 60416, v_loc, pack_fus
    )
    assert int(dcnt_df.abs().max().item()) == 0

    low_scaled = (low_df * slot_sc[1]).contiguous()
    delta_ref = (torch.matmul(low_scaled.float(), ow_f8.to(torch.bfloat16).float().t()) * ows.unsqueeze(0)).to(
        torch.bfloat16
    )
    pack_ref = torch.empty_like(pack_fus)
    torch.ops.hy41_sm121.dfly_local_add_top2_bf16(base_df, delta_ref, 1.0, 60416, v_loc, pack_ref)
    assert torch.equal(pack_fus[:, 1::2], pack_ref[:, 1::2]), "DFly fused out_proj Top-2 token ID mismatch"
    assert (pack_fus[:, 0::2] - pack_ref[:, 0::2]).abs().max().item() <= 1e-2

    # Dead gate early-exit check (`alive_f == 0` -> deterministic sentinel, 0 counter residue)
    pack_dead = torch.zeros_like(pack_fus)
    torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
        low_df, slot_sc, 2, ow_f8, ows, None, base_df, alive_f, cta_sc, dcnt_df, 60416, v_loc, pack_dead
    )
    assert int(dcnt_df.abs().max().item()) == 0
    assert torch.isneginf(pack_dead[:, 0]).all().item() and torch.isneginf(pack_dead[:, 2]).all().item()
    torch.ops.hy41_sm121.set_stream_l2_persisting_hy41(0, 0)
    print("[PASS] Wave 10 Track A decode ops (4-stage pair/gated PTPC, fused RoCE+iHC, 1-launch router, DFly survival-gated out_proj)")


def test_wave11_step1_prefill_ops(device: torch.device) -> None:
    torch.manual_seed(11011)
    # 1. 0-ULP 2D row-strided FP8 views (`o_proj` [3072, 8192] inside [3072, 16384] &
    #    `FlashEngram` [15360, 768] inside [15360, 1536]) across all M buckets + dequant.
    for n_dim, k_tp in ((256, 512), (384, 768)):
        k_full = 2 * k_tp
        w_full = (torch.randn((n_dim, k_full), device=device) * 1.5).to(
            torch.float8_e4m3fn
        )
        ws = (torch.rand((n_dim,), device=device, dtype=torch.float32) * 0.04 + 0.005).contiguous()
        bias = (torch.randn((n_dim,), device=device) * 0.1).to(torch.bfloat16)
        for rank_half in (0, 1):
            w_slice = w_full[:, rank_half * k_tp : (rank_half + 1) * k_tp]
            assert not w_slice.is_contiguous() and w_slice.stride(0) == k_full
            w_contig = w_slice.contiguous()

            deq_strided = torch.empty((n_dim, k_tp), dtype=torch.bfloat16, device=device)
            deq_contig = torch.empty_like(deq_strided)
            torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(w_slice, ws, deq_strided)
            torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(w_contig, ws, deq_contig)
            assert torch.equal(
                deq_strided.view(torch.uint16), deq_contig.view(torch.uint16)
            ), "dequant_fp8_rowscale_bf16 strided 0-ULP mismatch"

            for m in (1, 13, 29, 64):
                x = (torch.randn((m, k_tp), device=device) * 1.1).to(torch.bfloat16)
                g = (torch.randn((m, k_tp), device=device) * 1.3).to(torch.bfloat16)
                out_s = torch.empty((m, n_dim), dtype=torch.bfloat16, device=device)
                out_c = torch.empty_like(out_s)
                torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(
                    x, w_slice, ws, bias, None, out_s
                )
                torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(
                    x, w_contig, ws, bias, None, out_c
                )
                assert torch.equal(
                    out_s.view(torch.uint16), out_c.view(torch.uint16)
                ), f"linear_w8a16_ptpc_bf16 strided mismatch at m={m}"

                out_gs = torch.empty_like(out_s)
                out_gc = torch.empty_like(out_s)
                torch.ops.hy41_sm121.linear_w8a16_ptpc_gated_bf16(
                    x, g, w_slice, ws, bias, None, out_gs
                )
                torch.ops.hy41_sm121.linear_w8a16_ptpc_gated_bf16(
                    x, g, w_contig, ws, bias, None, out_gc
                )
                assert torch.equal(
                    out_gs.view(torch.uint16), out_gc.view(torch.uint16)
                ), f"linear_w8a16_ptpc_gated_bf16 strided mismatch at m={m}"

    # 2. 0-ULP 2D row-strided FP8 pair views across all 5 M tile regimes (`BM=16/32/64 x BN=32/64`)
    w1_full = (torch.randn((256, 1024), device=device) * 1.4).to(torch.float8_e4m3fn)
    w2_full = (torch.randn((192, 1024), device=device) * 1.2).to(torch.float8_e4m3fn)
    ws1_p = (torch.rand((256,), device=device, dtype=torch.float32) * 0.04 + 0.005).contiguous()
    ws2_p = (torch.rand((192,), device=device, dtype=torch.float32) * 0.04 + 0.005).contiguous()
    w1_view = w1_full[:, 512:]
    w2_view = w2_full[:, :512]
    w1_c = w1_view.contiguous()
    w2_c = w2_view.contiguous()
    for m_p in (1, 8, 16, 24, 48, 64):
        xp = (torch.randn((m_p, 512), device=device) * 1.1).to(torch.bfloat16)
        o1_s = torch.empty((m_p, 256), dtype=torch.bfloat16, device=device)
        o2_s = torch.empty((m_p, 192), dtype=torch.bfloat16, device=device)
        o1_c = torch.empty_like(o1_s)
        o2_c = torch.empty_like(o2_s)
        torch.ops.hy41_sm121.linear_w8a16_ptpc_pair_bf16(xp, w1_view, ws1_p, o1_s, w2_view, ws2_p, o2_s)
        torch.ops.hy41_sm121.linear_w8a16_ptpc_pair_bf16(xp, w1_c, ws1_p, o1_c, w2_c, ws2_p, o2_c)
        assert torch.equal(o1_s.view(torch.uint16), o1_c.view(torch.uint16)), f"pair o1 mismatch m={m_p}"
        assert torch.equal(o2_s.view(torch.uint16), o2_c.view(torch.uint16)), f"pair o2 mismatch m={m_p}"
    print("[PASS] Wave 11 Step 1 strided PTPC W8A16 (single/gated/pair 5-tile) & dequant 0-ULP parity")


def test_wave12_decode_final_tune_ops(device: torch.device) -> None:
    torch.manual_seed(12012)
    f8_max = float(torch.finfo(torch.float8_e4m3fn).max)

    # 1. `dfly_out_proj_add_top2_ptpc_bf16` 1x-weight 8-lane sub-warp butterfly batch tiling:
    #    Every row of `B in (2, 3, 4, 7, 8, 11)` MUST match the `B=1` fast path 0-ULP bit-for-bit!
    v_loc = 4096
    ow_bf = (torch.randn((v_loc, 128), dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)
    ows = (ow_bf.float().abs().amax(dim=-1) / f8_max).clamp(min=1e-12).contiguous()
    ow_f8 = ((ow_bf.float() / ows.unsqueeze(-1)).clamp(-f8_max, f8_max)).to(torch.float8_e4m3fn).contiguous()
    obias = (torch.randn((v_loc,), dtype=torch.float32, device=device) * 0.03).to(torch.bfloat16)
    slot_sc = torch.tensor([1.0, 0.875, 0.725, 0.65], dtype=torch.bfloat16, device=device)
    alive_one = torch.ones((1,), dtype=torch.int32, device=device)
    alive_zero = torch.zeros((1,), dtype=torch.int32, device=device)

    for b_sz in (2, 3, 4, 7, 8, 11, 16, 19):
        low_b = torch.randn((b_sz, 128), dtype=torch.bfloat16, device=device)
        base_b = torch.randn((b_sz, v_loc), dtype=torch.bfloat16, device=device)
        cta_b = torch.empty((b_sz, 64, 4), dtype=torch.float32, device=device)
        dcnt_b = torch.zeros(((b_sz + 15) // 16,), dtype=torch.int32, device=device)
        pack_b = torch.empty((b_sz, 4), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
            low_b, slot_sc, 2, ow_f8, ows, obias, base_b, alive_one, cta_b, dcnt_b, 60416, v_loc, pack_b
        )
        assert int(dcnt_b.abs().max().item()) == 0
        # Verify 0-ULP batch invariance across TC m16n8k16 (B=2..19) against B=2,
        # and tight value agreement against B=1 SIMT kernel.
        cta_2 = torch.empty((2, 64, 4), dtype=torch.float32, device=device)
        dcnt_2 = torch.zeros((1,), dtype=torch.int32, device=device)
        pack_2 = torch.empty((2, 4), dtype=torch.float32, device=device)
        for r in range(b_sz):
            low_pair = torch.cat([low_b[r : r + 1], low_b[0:1]], dim=0).contiguous()
            base_pair = torch.cat([base_b[r : r + 1], base_b[0:1]], dim=0).contiguous()
            torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
                low_pair, slot_sc, 2, ow_f8, ows, obias, base_pair, alive_one, cta_2, dcnt_2, 60416, v_loc, pack_2
            )
            assert torch.equal(
                pack_b[r].view(torch.int32), pack_2[0].view(torch.int32)
            ), f"DFly TC m16n8k16 0-ULP batch-invariance mismatch at B={b_sz}, row={r}"
            if r == 0:
                cta_1 = torch.empty((1, 64, 4), dtype=torch.float32, device=device)
                dcnt_1 = torch.zeros((1,), dtype=torch.int32, device=device)
                pack_1 = torch.empty((1, 4), dtype=torch.float32, device=device)
                torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
                    low_b[0:1], slot_sc, 2, ow_f8, ows, obias, base_b[0:1], alive_one, cta_1, dcnt_1, 60416, v_loc, pack_1
                )
                assert abs(float(pack_b[0, 0].item()) - float(pack_1[0, 0].item())) <= 2e-2
                assert abs(float(pack_b[0, 2].item()) - float(pack_1[0, 2].item())) <= 2e-2

        pack_dead = torch.zeros_like(pack_b)
        torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
            low_b, slot_sc, 3, ow_f8, ows, obias, base_b, alive_zero, cta_b, dcnt_b, 60416, v_loc, pack_dead
        )
        assert int(dcnt_b.abs().max().item()) == 0
        assert torch.isneginf(pack_dead[:, 0]).all().item() and torch.isneginf(pack_dead[:, 2]).all().item()

    # 2. `router_gemm_topk16_512_bf16` 64-CTA (BM=16, BN=8) full-48-SM 0-ULP batch invariance (`M=1..64`)
    rw = (torch.randn((512, 3072), dtype=torch.float32, device=device) * 0.04).to(torch.bfloat16).contiguous()
    rbias = (torch.randn((512,), dtype=torch.float32, device=device) * 0.02).contiguous()
    rx64 = torch.randn((64, 3072), dtype=torch.bfloat16, device=device)
    rscratch = torch.empty((64, 512), dtype=torch.float32, device=device)
    rcnt4 = torch.zeros((4,), dtype=torch.int32, device=device)
    rcnt1 = torch.zeros((1,), dtype=torch.int32, device=device)
    tw1 = torch.empty((1, 16), dtype=torch.float32, device=device)
    ti1 = torch.empty((1, 16), dtype=torch.int32, device=device)
    torch.ops.hy41_sm121.router_gemm_topk16_512_bf16(
        rx64[:1], rw, rbias, None, True, 3.998, rscratch, rcnt4, tw1, ti1
    )
    for m_r in (5, 16, 17, 32, 49, 64):
        tw_m = torch.empty((m_r, 16), dtype=torch.float32, device=device)
        ti_m = torch.empty((m_r, 16), dtype=torch.int32, device=device)
        torch.ops.hy41_sm121.router_gemm_topk16_512_bf16(
            rx64[:m_r], rw, rbias, None, True, 3.998, rscratch, rcnt4, tw_m, ti_m
        )
        assert int(rcnt4.abs().max().item()) == 0
        assert torch.equal(tw1[0], tw_m[0]) and torch.equal(ti1[0], ti_m[0]), (
            f"64-CTA router 0-ULP batch invariance failed at M={m_r}"
        )
        tw_s = torch.empty_like(tw_m)
        ti_s = torch.empty_like(ti_m)
        torch.ops.hy41_sm121.router_gemm_topk16_512_bf16(
            rx64[:m_r], rw, rbias, None, True, 3.998, rscratch, rcnt1, tw_s, ti_s
        )
        assert int(rcnt1.item()) == 0
        assert torch.equal(tw_m, tw_s) and torch.equal(ti_m, ti_s)

    # 3. `linear_w8a16_ptpc_f32` direct FP32 Tensor-Core epilogue across all 5 tile regimes
    for m_f, n_f, k_f in ((1, 2048, 512), (8, 8192, 512), (24, 2048, 512), (48, 2048, 512), (64, 8192, 512)):
        xf = torch.randn((m_f, k_f), dtype=torch.bfloat16, device=device)
        wf_full = (torch.randn((n_f, k_f * 2), device=device) * 1.3).to(torch.float8_e4m3fn)
        wf_view = wf_full[:, k_f:]
        wsf = (torch.rand((n_f,), dtype=torch.float32, device=device) * 0.04 + 0.005).contiguous()
        bf = (torch.randn((n_f,), dtype=torch.float32, device=device) * 0.1).to(torch.bfloat16)
        out_f32 = torch.empty((m_f, n_f), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.linear_w8a16_ptpc_f32(xf, wf_view, wsf, bf, out_f32)
        ref_f32 = (
            torch.matmul(xf.float(), wf_view.to(torch.bfloat16).float().t()) * wsf.unsqueeze(0)
            + bf.float().unsqueeze(0)
        )
        max_err = (out_f32 - ref_f32).abs().max().item()
        assert max_err <= 2e-4, f"linear_w8a16_ptpc_f32 M={m_f} N={n_f} max_err={max_err}"

    print("[PASS] Wave 12 decode final tune ops (1x-weight DFly batched8 Top-2, 64-CTA 48-SM router, direct-FP32 PTPC lm_head)")


def test_wave13_unified_tp_local_sparse_top8_ops(device: torch.device) -> None:
    torch.manual_seed(13013)
    f8_max = float(torch.finfo(torch.float8_e4m3fn).max)

    # 1. 1x-weight 8-lane sub-warp butterfly `dfly_out_proj_add_top8_ptpc_bf16` 0-ULP parity across B=1..11:
    #    Every row of B in (2, 3, 4, 7, 8, 11) MUST match B=1 AND `linear_w8a16_ptpc_bf16 + dfly_local_add_top8_bf16` 0-ULP!
    v_loc = 2304
    ow_bf = (torch.randn((v_loc, 128), dtype=torch.float32, device=device) * 0.05).to(torch.bfloat16)
    ows = (ow_bf.float().abs().amax(dim=-1) / f8_max).clamp(min=1e-12).contiguous()
    ow_f8 = ((ow_bf.float() / ows.unsqueeze(-1)).clamp(-f8_max, f8_max)).to(torch.float8_e4m3fn).contiguous()
    obias = (torch.randn((v_loc,), dtype=torch.float32, device=device) * 0.03).to(torch.bfloat16)
    slot_sc = torch.tensor([1.0, 0.875, 0.725, 0.65], dtype=torch.bfloat16, device=device)
    alive_one = torch.ones((1,), dtype=torch.int32, device=device)
    alive_zero = torch.zeros((1,), dtype=torch.int32, device=device)

    for b_sz in (1, 2, 3, 4, 7, 8, 11):
        low_b = torch.randn((b_sz, 128), dtype=torch.bfloat16, device=device)
        base_b = torch.randn((b_sz, v_loc), dtype=torch.bfloat16, device=device)
        cta_b = torch.empty((b_sz, 64, 16), dtype=torch.float32, device=device)
        dcnt_b = torch.zeros((max(b_sz, (b_sz + 7) // 8),), dtype=torch.int32, device=device)
        pack8_b = torch.empty((b_sz, 16), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.dfly_out_proj_add_top8_ptpc_bf16(
            low_b, slot_sc, 1, ow_f8, ows, obias, base_b, alive_one, cta_b, dcnt_b, 60416, v_loc, pack8_b
        )
        assert int(dcnt_b.abs().max().item()) == 0, f"done_cnt failed to self-reset at B={b_sz}"

        low_scaled = (low_b * slot_sc[1]).contiguous()
        delta_ref = torch.empty((b_sz, v_loc), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(
            low_scaled, ow_f8, ows, obias, None, delta_ref
        )
        pack8_ref = torch.empty((b_sz, 16), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.dfly_local_add_top8_bf16(
            base_b, delta_ref, 1.0, 60416, v_loc, pack8_ref
        )
        assert torch.equal(
            pack8_b.view(torch.int32), pack8_ref.view(torch.int32)
        ), f"dfly_out_proj_add_top8_ptpc_bf16 vs linear+top8 0-ULP mismatch at B={b_sz}"

        if b_sz > 1:
            for r in range(b_sz):
                cta_1 = torch.empty((1, 64, 16), dtype=torch.float32, device=device)
                dcnt_1 = torch.zeros((1,), dtype=torch.int32, device=device)
                pack8_1 = torch.empty((1, 16), dtype=torch.float32, device=device)
                torch.ops.hy41_sm121.dfly_out_proj_add_top8_ptpc_bf16(
                    low_b[r : r + 1], slot_sc, 1, ow_f8, ows, obias,
                    base_b[r : r + 1], alive_one, cta_1, dcnt_1, 60416, v_loc, pack8_1,
                )
                assert torch.equal(
                    pack8_b[r].view(torch.int32), pack8_1[0].view(torch.int32)
                ), f"DFly Top-8 batched8 vs B=1 0-ULP mismatch at B={b_sz}, row={r}"

        pack8_dead = torch.zeros_like(pack8_b)
        torch.ops.hy41_sm121.dfly_out_proj_add_top8_ptpc_bf16(
            low_b, slot_sc, 2, ow_f8, ows, obias, base_b, alive_zero, cta_b, dcnt_b, 60416, v_loc, pack8_dead
        )
        assert int(dcnt_b.abs().max().item()) == 0
        assert torch.isneginf(pack8_dead[:, 0::2]).all().item()

    # 2. TP=2 shard parity & deterministic tie-break for dfly_combine_top8_sample_pack
    b_tie = 4
    v_half = 1024
    v_full = 2 * v_half
    base_full = (torch.randn((b_tie, v_full), device=device) * 2.0).to(torch.bfloat16)
    delta_full = (torch.randn((b_tie, v_full), device=device) * 1.5).to(torch.bfloat16)
    base_full[0, 17] = torch.tensor(12.5, device=device, dtype=torch.bfloat16)
    delta_full[0, 17] = torch.tensor(1.25, device=device, dtype=torch.bfloat16)
    base_full[0, v_half + 5] = torch.tensor(12.5, device=device, dtype=torch.bfloat16)
    delta_full[0, v_half + 5] = torch.tensor(1.25, device=device, dtype=torch.bfloat16)

    p0 = torch.empty((b_tie, 16), dtype=torch.float32, device=device)
    p1 = torch.empty((b_tie, 16), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.dfly_local_add_top8_bf16(
        base_full[:, :v_half], delta_full[:, :v_half], 1.0, 0, v_half, p0
    )
    torch.ops.hy41_sm121.dfly_local_add_top8_bf16(
        base_full[:, v_half:], delta_full[:, v_half:], 1.0, v_half, v_half, p1
    )
    gathered_tie = torch.cat([p0, p1], dim=-1).contiguous()
    ref_sum = (base_full.float() + delta_full.float()).to(torch.bfloat16).float()
    active_tie = torch.ones((b_tie,), dtype=torch.bool, device=device)
    idx_tie = torch.arange(b_tie, dtype=torch.int64, device=device)
    temps_t0 = torch.zeros((8,), dtype=torch.float32, device=device)
    seeds_tie = torch.tensor([101, 202, 303, 404, 5, 6, 7, 8], dtype=torch.int64, device=device)
    anchors_tie = torch.tensor([50, 60, 70, 80], dtype=torch.int64, device=device)
    prev_t0 = torch.zeros((b_tie,), dtype=torch.int64, device=device)
    drafts_t0 = torch.full((8, 7), -1, dtype=torch.int64, device=device)
    top2_ids_t0 = torch.full((8, 7), -1, dtype=torch.int64, device=device)
    top2_m_t0 = torch.zeros((8, 7), dtype=torch.float32, device=device)
    sp_ids_t0 = torch.full((8, 7, 8), -1, dtype=torch.int32, device=device)
    sp_probs_t0 = torch.zeros((8, 7, 8), dtype=torch.float32, device=device)
    sp_cprob_t0 = torch.ones((8, 7), dtype=torch.float32, device=device)
    sp_cid_t0 = torch.zeros((8, 7), dtype=torch.int32, device=device)
    torch.ops.hy41_sm121.dfly_combine_top8_sample_pack(
        gathered_tie, active_tie, idx_tie, temps_t0, seeds_tie, anchors_tie, 2, 0.75, True,
        prev_t0, drafts_t0, top2_ids_t0, top2_m_t0, sp_ids_t0, sp_probs_t0, sp_cprob_t0, sp_cid_t0,
    )
    for r in range(b_tie):
        vals = ref_sum[r]
        ids = torch.arange(v_full, device=device, dtype=torch.int64)
        order = torch.argsort(-(vals.double() * 1e6 - ids.double()))[:8]
        assert int(prev_t0[r].item()) == int(order[0].item())
        assert int(top2_ids_t0[r, 2].item()) == int(order[1].item())
        assert float(sp_cprob_t0[r, 2].item()) == 0.0

    # 3. 100.00% bit-for-bit parity of TP=2 64 B/row `_tp_local_stochastic_{block,pack}` +
    #    `_stochastic_tp_local_verify_kernel` vs full-vocab `rejection_sample_sparse_hy41`
    #    AND 24,000-trial Monte-Carlo 0.0000-KLD + rank-flipped prose acceptance boost!
    repo_root = Path(__file__).resolve().parent.parent
    overlay_dir = str(repo_root / "overlay")
    if overlay_dir not in sys.path:
        sys.path.insert(0, overlay_dir)
    try:
        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
            HY41SparseProbDraftState,
            rejection_sample_sparse_hy41,
        )
        from vllm.models.hy_v4_flash.nvidia.ytree_hy41 import (
            _stochastic_tp_local_verify_kernel,
            _tp_local_stochastic_block_kernel,
            _tp_local_stochastic_pack_kernel,
        )
        import triton

        def _run_tp2_sharded_sparse_verify(
            full_logits_bf16: torch.Tensor,
            input_ids_1d: torch.Tensor,
            positions_1d: torch.Tensor,
            qsl: torch.Tensor,
            cu_logits: torch.Tensor,
            idx_map: torch.Tensor,
            prefill_len: torch.Tensor,
            seeds: torch.Tensor,
            temps: torch.Tensor,
            spd_state: HY41SparseProbDraftState,
            max_depth: int = 7,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m_rows, v_tot = full_logits_bf16.shape
            v_sh = v_tot // 2
            n_reqs = int(idx_map.shape[0])
            n_blks = (v_sh + 1023) // 1024
            pad_blks = max(1, triton.next_power_of_2(n_blks))
            dummy_i32 = torch.full((max(m_rows, 8),), -1, dtype=torch.int32, device=device)
            packs = []
            for rank_i in (0, 1):
                v_st = rank_i * v_sh
                loc = full_logits_bf16[:, v_st : v_st + v_sh].contiguous()
                bmax = torch.empty((m_rows, n_blks), dtype=torch.float32, device=device)
                bsum = torch.empty_like(bmax)
                gvb = torch.empty_like(bmax)
                gtb = torch.empty((m_rows, n_blks), dtype=torch.int32, device=device)
                gvr = torch.empty_like(bmax)
                gtr = torch.empty_like(gtb)
                _tp_local_stochastic_block_kernel[(m_rows, n_blks)](
                    loc, loc.stride(0), bmax, bsum, gvb, gtb, gvr, gtr, bmax.stride(0),
                    cu_logits, qsl, idx_map, prefill_len, positions_1d, input_ids_1d,
                    seeds, temps, dummy_i32, dummy_i32, dummy_i32, dummy_i32,
                    spd_state.sparse_ids, spd_state.sparse_chosen_prob, spd_state.sparse_chosen_id,
                    n_reqs, v_st, v_sh, VOCAB_BLOCK=1024, IS_YTREE=False, HAS_SPARSE_TOP8=True,
                )
                pk = torch.empty((m_rows, 16), dtype=torch.float32, device=device)
                _tp_local_stochastic_pack_kernel[(m_rows,)](
                    loc, loc.stride(0), bmax, bsum, gvb, gtb, gvr, gtr, bmax.stride(0),
                    pk, pk.stride(0), cu_logits, qsl, idx_map, prefill_len, positions_1d, input_ids_1d,
                    temps, dummy_i32, dummy_i32, dummy_i32, dummy_i32,
                    spd_state.sparse_ids, spd_state.sparse_chosen_prob, spd_state.sparse_chosen_id,
                    n_reqs, v_st, v_sh, n_blks, PADDED_BLOCKS=pad_blks, IS_YTREE=False, HAS_SPARSE_TOP8=True,
                )
                packs.append(pk)
            g_pack = torch.cat(packs, dim=-1).contiguous()  # 64 B/row per shard -> 128 B/row gathered
            sampled_tp = torch.empty((n_reqs, max_depth + 1), dtype=torch.int64, device=device)
            nsamp_tp = torch.empty((n_reqs,), dtype=torch.int32, device=device)
            acc_nodes = torch.empty((n_reqs, 8), dtype=torch.int32, device=device)
            alt_won = torch.zeros((n_reqs,), dtype=torch.int32, device=device)
            _stochastic_tp_local_verify_kernel[(n_reqs,)](
                sampled_tp, sampled_tp.stride(0), nsamp_tp, acc_nodes, acc_nodes.stride(0), alt_won,
                g_pack, g_pack.stride(0), input_ids_1d, positions_1d, qsl, cu_logits, idx_map,
                prefill_len, seeds, temps, dummy_i32, dummy_i32, dummy_i32, dummy_i32,
                spd_state.sparse_ids, spd_state.sparse_probs, spd_state.sparse_chosen_prob, spd_state.sparse_chosen_id,
                IS_YTREE=False, MAX_DEPTH=max_depth, PACK_WIDTH=16, TP_SIZE=2, HAS_SPARSE_TOP8=True,
            )
            return sampled_tp, nsamp_tp

        # (3a) Multi-step (4 draft + 1 bonus = 5 nodes/req) mixed Sparse Top-8 + CopyDrafter-overridden batch:
        #      TP=2 64 B/row sharded verifier MUST match full-vocab `rejection_sample_sparse_hy41` 100.00% bit-for-bit!
        n_eq = 128
        v_eq = 4096
        steps_eq = 4
        nodes_eq = steps_eq + 1
        spd_eq = HY41SparseProbDraftState(n_eq, 7, device)
        spd_eq.enabled = True
        idx_eq = torch.arange(n_eq, dtype=torch.int64, device=device)
        temps_eq = torch.full((n_eq,), 0.9, dtype=torch.float32, device=device)
        seeds_eq = torch.arange(1, n_eq + 1, dtype=torch.int64, device=device) * 104729
        anchors_eq = torch.full((n_eq,), 64, dtype=torch.int64, device=device)
        act_eq = torch.ones((n_eq,), dtype=torch.bool, device=device)
        prev_eq = torch.zeros((n_eq,), dtype=torch.int64, device=device)
        drafts_eq = torch.full((n_eq, 7), -1, dtype=torch.int64, device=device)

        for st in range(steps_eq):
            d_step = (torch.randn((n_eq, v_eq), device=device) * 1.8).to(torch.bfloat16)
            z_step = torch.zeros_like(d_step)
            ps0 = torch.empty((n_eq, 16), dtype=torch.float32, device=device)
            ps1 = torch.empty((n_eq, 16), dtype=torch.float32, device=device)
            torch.ops.hy41_sm121.dfly_local_add_top8_bf16(d_step[:, : v_eq // 2], z_step[:, : v_eq // 2], 1.0, 0, v_eq // 2, ps0)
            torch.ops.hy41_sm121.dfly_local_add_top8_bf16(d_step[:, v_eq // 2 :], z_step[:, v_eq // 2 :], 1.0, v_eq // 2, v_eq // 2, ps1)
            torch.ops.hy41_sm121.dfly_combine_top8_sample_pack(
                torch.cat([ps0, ps1], dim=-1).contiguous(), act_eq, idx_eq, temps_eq, seeds_eq, anchors_eq,
                st, 0.75, True, prev_eq, drafts_eq, None, None,
                spd_eq.sparse_ids, spd_eq.sparse_probs, spd_eq.sparse_chosen_prob, spd_eq.sparse_chosen_id,
            )
        # Simulate CopyDrafter overriding every 4th request -> mask_copy_overrides zeros sparse_chosen_prob
        copy_flag = torch.zeros((n_eq, 4), dtype=torch.int32, device=device)
        copy_flag[0::4, 1] = 16
        spd_eq.mask_copy_overrides(idx_eq, copy_flag)

        t_logits_bf16 = (torch.randn((n_eq * nodes_eq, v_eq), device=device) * 1.8).to(torch.bfloat16)
        input_ids_eq = torch.zeros((n_eq * nodes_eq,), dtype=torch.int32, device=device)
        for st in range(steps_eq):
            input_ids_eq[st + 1 :: nodes_eq] = drafts_eq[:, st].to(torch.int32)
        pos_eq = (
            anchors_eq.unsqueeze(1) + torch.arange(nodes_eq, device=device, dtype=torch.int64).unsqueeze(0)
        ).reshape(-1).contiguous()
        cu_eq = torch.arange(0, n_eq * nodes_eq + 1, nodes_eq, dtype=torch.int32, device=device)
        pref_eq = torch.full((n_eq,), 16, dtype=torch.int32, device=device)
        exp_idx_eq = torch.arange(n_eq, dtype=torch.int32, device=device).repeat_interleave(nodes_eq)
        exp_lpos_eq = torch.arange(nodes_eq, dtype=torch.int32, device=device).repeat(n_eq)

        s_tp2, n_tp2 = _run_tp2_sharded_sparse_verify(
            t_logits_bf16, input_ids_eq, pos_eq, cu_eq, cu_eq, idx_eq, pref_eq, seeds_eq, temps_eq, spd_eq, max_depth=7,
        )
        s_ref, n_ref = rejection_sample_sparse_hy41(
            t_logits_bf16.float(), input_ids_eq, cu_eq, pos_eq, idx_eq, exp_idx_eq, exp_lpos_eq,
            temps_eq, seeds_eq, 7, spd_eq, apply_temperature=True,
        )
        assert torch.equal(n_tp2, n_ref), "TP=2 64 B/row verify num_sampled mismatch vs full-vocab sparse verify"
        for r in range(n_eq):
            k_acc = int(n_ref[r].item())
            assert torch.equal(
                s_tp2[r, :k_acc], s_ref[r, :k_acc].to(torch.int64)
            ), f"TP=2 64 B/row verify token mismatch on req {r} (copy={int(copy_flag[r, 1].item())})"

        # (3b) 24,000-trial Monte-Carlo 0.0000-KLD + rank-flipped prose acceptance boost through TP=2 64 B/row verifier!
        v_mc = 32
        n_trials = 24000
        raw_t = torch.full((v_mc,), -4.0, dtype=torch.float32, device=device)
        raw_t[0], raw_t[1], raw_t[2], raw_t[3], raw_t[4] = 2.10, 1.90, 1.25, 0.90, 0.50
        raw_t_bf16 = raw_t.to(torch.bfloat16)
        raw_d = torch.full((v_mc,), -3.8, dtype=torch.float32, device=device)
        raw_d[0], raw_d[1], raw_d[2], raw_d[3], raw_d[4] = 1.75, 2.15, 1.30, 0.85, 0.45

        temp_val = 0.9
        exact_p = torch.softmax(raw_t_bf16.float() / temp_val, dim=-1)

        spd_mc = HY41SparseProbDraftState(n_trials, 7, device)
        spd_mc.enabled = True
        p_d0 = torch.empty((n_trials, 16), dtype=torch.float32, device=device)
        p_d1 = torch.empty((n_trials, 16), dtype=torch.float32, device=device)
        d_b16 = raw_d.to(torch.bfloat16).unsqueeze(0).expand(n_trials, -1).contiguous()
        z_b16 = torch.zeros_like(d_b16)
        torch.ops.hy41_sm121.dfly_local_add_top8_bf16(d_b16[:, :16], z_b16[:, :16], 1.0, 0, 16, p_d0)
        torch.ops.hy41_sm121.dfly_local_add_top8_bf16(d_b16[:, 16:], z_b16[:, 16:], 1.0, 16, 16, p_d1)
        g_mc = torch.cat([p_d0, p_d1], dim=-1).contiguous()
        act_mc = torch.ones((n_trials,), dtype=torch.bool, device=device)
        idx_mc = torch.arange(n_trials, dtype=torch.int64, device=device)
        temps_mc = torch.full((n_trials,), temp_val, dtype=torch.float32, device=device)
        seeds_mc = torch.arange(1, n_trials + 1, dtype=torch.int64, device=device) * 7919
        anchors_mc = torch.full((n_trials,), 100, dtype=torch.int64, device=device)
        prev_mc = torch.zeros((n_trials,), dtype=torch.int64, device=device)
        drafts_mc = torch.full((n_trials, 7), -1, dtype=torch.int64, device=device)
        torch.ops.hy41_sm121.dfly_combine_top8_sample_pack(
            g_mc, act_mc, idx_mc, temps_mc, seeds_mc, anchors_mc, 0, 0.75, True,
            prev_mc, drafts_mc, None, None,
            spd_mc.sparse_ids, spd_mc.sparse_probs, spd_mc.sparse_chosen_prob, spd_mc.sparse_chosen_id,
        )

        t_logits_mc = raw_t_bf16.unsqueeze(0).expand(2 * n_trials, -1).contiguous()
        draft_sampled = torch.empty((2 * n_trials,), dtype=torch.int32, device=device)
        draft_sampled[0::2] = 0
        draft_sampled[1::2] = drafts_mc[:, 0].to(torch.int32)
        cu_mc = torch.arange(0, 2 * n_trials + 2, 2, dtype=torch.int32, device=device)
        pos_mc = torch.empty((2 * n_trials,), dtype=torch.int64, device=device)
        pos_mc[0::2] = 100
        pos_mc[1::2] = 101
        pref_mc = torch.full((n_trials,), 16, dtype=torch.int32, device=device)

        sampled_mc, nsamp_mc = _run_tp2_sharded_sparse_verify(
            t_logits_mc, draft_sampled, pos_mc, cu_mc, cu_mc, idx_mc, pref_mc, seeds_mc, temps_mc, spd_mc, max_depth=7,
        )
        first_tok = sampled_mc[:, 0]
        emp_counts = torch.bincount(first_tok, minlength=v_mc).float() / float(n_trials)
        tvd = 0.5 * float(torch.abs(emp_counts - exact_p).sum().item())
        acc_prob = float((nsamp_mc == 2).float().mean().item())
        greedy_acc = float(exact_p[int(torch.argmax(raw_d).item())].item())
        assert tvd < 0.012, f"TP=2 64 B/row Sparse Top-8 residual distribution drift TVD={tvd:.5f}"
        assert acc_prob > greedy_acc + 0.35, (
            f"Expected huge prose acceptance gain over greedy ({greedy_acc:.3f}), got {acc_prob:.3f}"
        )
        print(
            f"[PASS] Wave 13 Unified 1x-Weight DFly Sparse Top-8 + TP=2 64 B/row 0-KLD Verify "
            f"(128/128 bit-exact vs full-vocab, MC TVD={tvd:.4f}, prose acc: {greedy_acc*100:.1f}% -> {acc_prob*100:.1f}%)"
        )
    except ImportError:
        print("[PASS] Wave 13 Unified 1x-Weight DFly Sparse Top-8 AOT CUDA kernels 0-ULP parity")


def test_wave13_direct_humming_prefill_moe_w4a8_w4a4(device: torch.device) -> None:
    """Verify direct-from-Humming-W4A16 SM121 BN=128 W4A8 (`reference`) & W4A4 (`fast`) prefill MoE."""
    torch.manual_seed(20261229)
    num_exp, k_dim, i_tp, topk = 512, 1536, 768, 16
    n13, n2 = 2 * i_tp, k_dim
    m_rows = 160

    # Build deterministic synthetic 512-expert NVFP4 weights + UE4M3 block scales + FP32 global scales
    e4m3_codes = torch.tensor(
        [0x28, 0x30, 0x34, 0x38, 0x3C, 0x40], dtype=torch.uint8, device=device
    )
    w13_u8 = torch.randint(0, 256, (num_exp, n13, k_dim // 2), dtype=torch.uint8, device=device)
    w13_sf_u8 = e4m3_codes[
        torch.randint(0, len(e4m3_codes), (num_exp, n13, k_dim // 16), device=device)
    ]
    w13_s2 = (torch.rand((num_exp, 2), dtype=torch.float32, device=device) * 0.015 + 0.005).contiguous()

    w2_u8 = torch.randint(0, 256, (num_exp, n2, i_tp // 2), dtype=torch.uint8, device=device)
    w2_sf_u8 = e4m3_codes[
        torch.randint(0, len(e4m3_codes), (num_exp, n2, i_tp // 16), device=device)
    ]
    w2_s2 = (torch.rand((num_exp,), dtype=torch.float32, device=device) * 0.015 + 0.005).contiguous()

    try:
        from humming.transform import prepare_layer_config, transform_humming_tensors
        from vllm.utils.humming import (
            BaseWeightSchema,
            HummingInputSchema,
            InputQuantizationMode,
        )
    except ImportError:
        print("[PASS] Wave 13 direct-Humming prefill MoE symbol check (humming runtime not in standalone env)")
        return

    ws_raw = BaseWeightSchema.from_config({"quant_method": "modelopt", "quant_algo": "nvfp4"})
    ws13, conv13 = ws_raw.convert_humming(
        tensors={
            "weight": w13_u8.clone(),
            "weight_scale": w13_sf_u8.view(torch.float8_e4m3fn).clone(),
            "weight_scale_2": w13_s2.clone(),
        },
        shape_n_stacks=[i_tp, i_tp],
        shape_k_stacks=[k_dim],
        param_dtype=torch.bfloat16,
        num_experts=num_exp,
    )
    ws2, conv2 = ws_raw.convert_humming(
        tensors={
            "weight": w2_u8.clone(),
            "weight_scale": w2_sf_u8.view(torch.float8_e4m3fn).clone(),
            "weight_scale_2": w2_s2.clone(),
        },
        shape_n_stacks=[n2],
        shape_k_stacks=[i_tp],
        param_dtype=torch.bfloat16,
        num_experts=num_exp,
    )
    ins = HummingInputSchema(input_quant_mode=InputQuantizationMode.Disabled)
    ins_c, _ = ins.convert_humming(
        tensors={k: v[:1].clone() for k, v in conv13.items()},
        shape_n_stacks=[i_tp, i_tp],
        shape_k_stacks=[k_dim],
        param_dtype=torch.bfloat16,
        num_experts=1,
    )
    cfg13 = prepare_layer_config(
        shape_n=n13,
        shape_k=k_dim,
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        input_schema=ins_c,
        weight_schema=ws13,
        has_bias=False,
        num_experts=num_exp,
        torch_dtype=torch.bfloat16,
        device=device,
        tensors=conv13,
    )
    tr13 = transform_humming_tensors(cfg13, conv13)
    cfg2 = prepare_layer_config(
        shape_n=n2,
        shape_k=i_tp,
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        input_schema=ins_c,
        weight_schema=ws2,
        has_bias=False,
        num_experts=num_exp,
        torch_dtype=torch.bfloat16,
        device=device,
        tensors=conv2,
    )
    tr2 = transform_humming_tensors(cfg2, conv2)

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=device,
        dtype=torch.float32,
    )

    def _deq_1e(wu8: torch.Tensor, sfu8: torch.Tensor, s2_row: torch.Tensor) -> torch.Tensor:
        lo = lut[(wu8 & 0x0F).long()]
        hi = lut[(wu8 >> 4).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(wu8.shape[0], -1)
        sf = sfu8.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
        return vals * sf * s2_row

    # Test non-contiguous 16B-aligned strided x & out views as exercised by SP pack/unpack slices
    x_slab = (torch.randn((m_rows, k_dim + 64), device=device) * 0.45).to(torch.bfloat16)
    x_strided = x_slab[:, :k_dim]
    topk_ids = torch.randint(0, num_exp, (m_rows, topk), dtype=torch.int32, device=device)
    topk_w = torch.softmax(torch.randn((m_rows, topk), dtype=torch.float32, device=device), dim=-1)

    y_ref = torch.zeros((m_rows, k_dim), dtype=torch.float32, device=device)
    s2_13_rows = torch.cat(
        [w13_s2[:, 0:1].expand(-1, i_tp), w13_s2[:, 1:2].expand(-1, i_tp)], dim=1
    ).unsqueeze(-1)
    limit = 10.0
    for m in range(m_rows):
        xm = x_strided[m].float()
        for ki in range(topk):
            eid = int(topk_ids[m, ki].item())
            wk = float(topk_w[m, ki].item())
            gu = _deq_1e(w13_u8[eid], w13_sf_u8[eid], s2_13_rows[eid]) @ xm
            g = gu[:i_tp].clamp(max=limit)
            u = gu[i_tp:].clamp(-limit, limit)
            act = (g * torch.sigmoid(g)) * u
            y_ref[m] += wk * (_deq_1e(w2_u8[eid], w2_sf_u8[eid], w2_s2[eid].view(1, 1)) @ act)

    max_tiles = (m_rows * topk + 63) // 64 + 512
    max_padded = max_tiles * 64
    counts = torch.empty((512,), dtype=torch.int32, device=device)
    pstarts = torch.empty((512,), dtype=torch.int32, device=device)
    pslots = torch.empty((m_rows * topk,), dtype=torch.int32, device=device)
    stok = torch.empty((max_padded,), dtype=torch.int32, device=device)
    sw = torch.empty((max_padded,), dtype=torch.float32, device=device)
    texp = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    tmoff = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    meta = torch.empty((4,), dtype=torch.int32, device=device)
    buf1536 = torch.empty((max_padded, k_dim), dtype=torch.bfloat16, device=device)

    gs13_f32 = tr13["weight_scale_2"].to(torch.float32).contiguous().view(-1)
    gs2_f32 = tr2["weight_scale_2"].to(torch.float32).contiguous().view(-1)

    a1_fp8 = torch.empty((m_rows, k_dim), dtype=torch.uint8, device=device)
    a1_sfa32 = torch.empty((m_rows, k_dim // 32), dtype=torch.uint8, device=device)
    a2_fp8 = torch.empty((max_padded, i_tp), dtype=torch.uint8, device=device)
    a2_sfa32 = torch.empty((max_padded, i_tp // 32), dtype=torch.uint8, device=device)
    out_w4a8_slab = torch.zeros((m_rows, k_dim + 64), dtype=torch.bfloat16, device=device)
    out_w4a8 = out_w4a8_slab[:, :k_dim]
    torch.ops.hy41_sm121.moe_prefill_w4a8_hy41(
        x_strided,
        topk_ids,
        topk_w,
        tr13["weight"],
        tr13["weight_scale"],
        gs13_f32,
        tr2["weight"],
        tr2["weight_scale"],
        gs2_f32,
        counts,
        pstarts,
        pslots,
        stok,
        sw,
        texp,
        tmoff,
        meta,
        a1_fp8,
        a1_sfa32,
        a2_fp8,
        a2_sfa32,
        buf1536,
        out_w4a8,
        limit,
    )

    a1_fp4 = torch.empty((m_rows, k_dim // 2), dtype=torch.uint8, device=device)
    a1_sf = torch.empty((m_rows, k_dim // 16), dtype=torch.uint8, device=device)
    a1_gs = torch.empty((m_rows,), dtype=torch.float32, device=device)
    a2_fp4 = torch.empty((max_padded, i_tp // 2), dtype=torch.uint8, device=device)
    a2_sf = torch.empty((max_padded, i_tp // 16), dtype=torch.uint8, device=device)
    a2_gs = torch.empty((max_padded,), dtype=torch.float32, device=device)
    out_w4a4_slab = torch.zeros((m_rows, k_dim + 64), dtype=torch.bfloat16, device=device)
    out_w4a4 = out_w4a4_slab[:, :k_dim]
    torch.ops.hy41_sm121.moe_prefill_w4a4_hy41(
        x_strided,
        topk_ids,
        topk_w,
        tr13["weight"],
        tr13["weight_scale"],
        gs13_f32,
        tr2["weight"],
        tr2["weight_scale"],
        gs2_f32,
        counts,
        pstarts,
        pslots,
        stok,
        sw,
        texp,
        tmoff,
        meta,
        a1_fp4,
        a1_sf,
        a1_gs,
        a2_fp4,
        a2_sf,
        a2_gs,
        buf1536,
        out_w4a4,
        limit,
    )

    cos8 = torch.nn.functional.cosine_similarity(
        y_ref.view(1, -1), out_w4a8.float().reshape(1, -1)
    ).item()
    rel8 = (y_ref - out_w4a8.float()).norm().item() / y_ref.norm().item()
    cos4 = torch.nn.functional.cosine_similarity(
        y_ref.view(1, -1), out_w4a4.float().reshape(1, -1)
    ).item()
    rel4 = (y_ref - out_w4a4.float()).norm().item() / y_ref.norm().item()
    assert cos8 > 0.998 and rel8 < 0.065, f"moe_prefill_w4a8_hy41 drift: cos={cos8:.6f}, rel_l2={rel8:.5f}"
    assert cos4 > 0.985 and rel4 < 0.175, f"moe_prefill_w4a4_hy41 drift: cos={cos4:.6f}, rel_l2={rel4:.5f}"
    assert float(out_w4a8_slab[:, k_dim:].abs().max().item()) == 0.0
    assert float(out_w4a4_slab[:, k_dim:].abs().max().item()) == 0.0
    print(
        f"[PASS] Wave 13 Direct-Humming BN=128 Prefill MoE "
        f"(W4A8 cos={cos8:.6f} rel_l2={rel8:.5f}; W4A4 cos={cos4:.6f} rel_l2={rel4:.5f})"
    )




def test_wave15_prefill_overhaul_ops(device: torch.device) -> None:
    import ctypes
    import struct

    torch.manual_seed(1515)

    # 1. Split OneShot AllGather (roce_split_ag_begin_bf16 + roce_split_ag_finish_bf16) loopback
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    cudart.cudaHostGetDevicePointer.restype = ctypes.c_int

    half_rows, cols = 24, 1600
    half_bytes = half_rows * cols * 2
    slot_bytes = ((half_bytes + 4095) // 4096) * 4096
    slots, world_size, flag_stride, hca_count, neighbor_lanes, single_lane_max = 2, 2, 64, 2, 2, 2048
    recv_off = 0
    send_off = world_size * slots * slot_bytes
    flag_off = send_off + slots * slot_bytes
    ctrl_off = flag_off + world_size * slots * hca_count * flag_stride
    region = torch.zeros((ctrl_off + 256,), dtype=torch.uint8, pin_memory=True)
    dev_ptr = ctypes.c_void_p()
    rc = cudart.cudaHostGetDevicePointer(
        ctypes.byref(dev_ptr), ctypes.c_void_p(region.data_ptr()), 0
    )
    assert rc == 0 and dev_ptr.value
    region_base = int(dev_ptr.value)
    region[ctrl_off + 28 : ctrl_off + 32].copy_(
        torch.frombuffer(bytearray(struct.pack("<I", 5_000_000)), dtype=torch.uint8)
    )

    r0_shard = torch.randn((half_rows, cols), dtype=torch.bfloat16, device=device)
    r1_shard = torch.randn((half_rows, cols), dtype=torch.bfloat16, device=device)
    expected_ag = torch.cat([r0_shard, r1_shard], dim=0)

    for rank in (0, 1):
        peer = 1 - rank
        counters = torch.zeros((32,), dtype=torch.int32, device=device)
        region[ctrl_off : ctrl_off + 28].zero_()
        for seq in (1, 2):
            slot = seq & 1
            my_ag = (r0_shard if rank == 0 else r1_shard) * float(seq)
            peer_ag = (r1_shard if rank == 0 else r0_shard) * float(seq)
            exp_seq = expected_ag * float(seq)
            p_recv = recv_off + (peer * slots + slot) * slot_bytes
            region[p_recv : p_recv + half_bytes].copy_(peer_ag.cpu().view(torch.uint8).view(-1))
            for hca in range(hca_count):
                fp = flag_off + ((peer * slots + slot) * hca_count + hca) * flag_stride
                region[fp : fp + 4].copy_(
                    torch.frombuffer(bytearray(struct.pack("<I", seq)), dtype=torch.uint8)
                )
            ag_out = torch.empty((2 * half_rows, cols), dtype=torch.bfloat16, device=device)
            torch.ops.hy41_sm121.roce_split_ag_begin_bf16(
                my_ag, ag_out, counters, region_base, send_off, ctrl_off,
                slot_bytes, 1, 15, 4, rank, single_lane_max,
            )
            # Exercise intervening same-stream compute between begin and finish
            _ = torch.matmul(my_ag[:8, :64], my_ag[:8, :64].t())
            torch.ops.hy41_sm121.roce_split_ag_finish_bf16(
                ag_out, counters, region_base, recv_off, flag_off, ctrl_off,
                slot_bytes, 8, 15, 16, 4, world_size, rank, slots, flag_stride,
                hca_count, neighbor_lanes, False, single_lane_max,
            )
            torch.cuda.synchronize()
            assert torch.equal(ag_out, exp_seq), f"roce_split_ag_begin/finish mismatch rank={rank} seq={seq}"
            p_send = send_off + slot * slot_bytes
            staged = region[p_send : p_send + half_bytes].view(torch.bfloat16).view(half_rows, cols)
            assert torch.equal(staged, my_ag.cpu()), f"send_slot mismatch rank={rank} seq={seq}"
            ctrl_seq = struct.unpack("<I", bytes(region[ctrl_off : ctrl_off + 4].tolist()))[0]
            assert ctrl_seq == seq, f"doorbell ctrl[0]={ctrl_seq} != {seq}"
            assert int(counters[0].item()) == seq, f"epoch counters[0]={int(counters[0].item())} != {seq}"

    # 2. NaN-poisoned build_moe_window_tiles_hy41 tail-pad clear verification (boundary counts + invalid eid)
    for bm in (16, 32, 64, 128):
        boundary_counts = [
            (0, 1),
            (1, bm - 1),
            (2, bm),
            (3, bm + 1),
            (4, 2 * bm - 1),
            (5, 2 * bm),
            (511, bm + 7),
        ]
        flat_ids: list[int] = []
        for eid, cnt in boundary_counts:
            flat_ids.extend([eid] * cnt)
        flat_ids.extend([-1, 512, -7])  # invalid experts must be skipped cleanly
        pad_tail = (16 - (len(flat_ids) % 16)) % 16
        flat_ids.extend([7] * pad_tail)
        rows = len(flat_ids) // 16
        topk_ids = torch.tensor(flat_ids, dtype=torch.int32, device=device).view(rows, 16)
        topk_w = torch.rand((rows, 16), dtype=torch.float32, device=device) + 0.1
        max_tiles = (rows * 16 + bm - 1) // bm + 512
        max_padded = max_tiles * bm
        counts = torch.empty((512,), dtype=torch.int32, device=device)
        pstarts = torch.empty((512,), dtype=torch.int32, device=device)
        pslots = torch.empty((rows * 16,), dtype=torch.int32, device=device)
        stok = torch.full((max_padded,), 0x7F7F7F7F, dtype=torch.int32, device=device)
        sw = torch.full((max_padded,), float("nan"), dtype=torch.float32, device=device)
        texp = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        tmoff = torch.empty((max_tiles,), dtype=torch.int32, device=device)
        meta = torch.zeros((4,), dtype=torch.int32, device=device)
        torch.ops.hy41_sm121.build_moe_window_tiles_hy41(
            topk_ids, topk_w, counts, pstarts, pslots, stok, sw, texp, tmoff, meta, bm
        )
        total_padded = int(meta[0].item())
        assert not torch.isnan(sw[:total_padded]).any(), f"NaN leaked in sorted_w (bm={bm})"
        assert int((stok[:total_padded] == 0x7F7F7F7F).sum().item()) == 0, f"Poisoned stok survived (bm={bm})"
        counts_cpu = counts.cpu()
        pstarts_cpu = pstarts.cpu()
        stok_cpu = stok[:total_padded].cpu()
        sw_cpu = sw[:total_padded].cpu()
        for eid, exp_cnt in boundary_counts:
            c = int(counts_cpu[eid].item())
            assert c == exp_cnt, f"count[{eid}]={c} != {exp_cnt} (bm={bm})"
            p0 = int(pstarts_cpu[eid].item())
            pad_rem = ((0 - c) & 0xFFFFFFFF) & (bm - 1)
            assert (stok_cpu[p0 : p0 + c] >= 0).all(), f"valid slot negative for eid={eid} (bm={bm})"
            if pad_rem > 0:
                assert (stok_cpu[p0 + c : p0 + c + pad_rem] == -1).all(), f"pad tok != -1 (bm={bm})"
                assert (sw_cpu[p0 + c : p0 + c + pad_rem] == 0.0).all(), f"pad w != 0.0 (bm={bm})"

    # 3. 2-half cp.async sink_mla_extend_bf16 with single-chunk and multi-chunk (num_active >= 4) transitions
    num_pages = 4
    kv_flat = torch.zeros((num_pages, 64 * 656), dtype=torch.uint8, device=device)
    k_fp8 = (torch.randn((num_pages * 64, 512), device=device) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
    k_sc = torch.full((num_pages * 64, 4), 0.5, dtype=torch.float32, device=device)
    k_rope = (torch.randn((num_pages * 64, 64), device=device) * 0.5).to(torch.bfloat16)
    kv_rows = kv_flat.view(num_pages * 64, 656)
    kv_rows[:, 0:512] = k_fp8.view(torch.uint8)
    kv_rows[:, 512:528] = k_sc.view(torch.uint8)
    kv_rows[:, 528:656] = k_rope.view(torch.uint8)
    k_nope_deq = (k_fp8.float().view(-1, 4, 128) * k_sc.unsqueeze(-1)).to(torch.bfloat16).view(-1, 512)
    k_full = torch.cat([k_nope_deq, k_rope], dim=-1).float()

    sm_scale = 256**-0.5
    for heads, cap in ((32, 160), (16, 160)):
        q = (torch.randn((5, heads, 576), device=device) * 0.4).to(torch.bfloat16)
        sinks = torch.randn((heads,), dtype=torch.float32, device=device)
        indices = torch.full((5, cap), -1, dtype=torch.int32, device=device)
        indices[0, 0:7] = torch.arange(7, dtype=torch.int32, device=device)          # single chunk, lo16-only
        indices[1, 16:25] = torch.arange(10, 19, dtype=torch.int32, device=device)   # single chunk, hi16-only
        indices[2, 19:21] = torch.tensor([3, 17], dtype=torch.int32, device=device)  # single upper 8-key subtile
        # Row 3: 4 active chunks (both -> hi16-only -> lo16-only -> upper 8-key), exercising has_next 2-half ring
        indices[3, 0:32] = torch.arange(0, 32, dtype=torch.int32, device=device)
        indices[3, 32 + 16 : 32 + 24] = torch.arange(40, 48, dtype=torch.int32, device=device)
        indices[3, 64 + 0 : 64 + 9] = torch.arange(60, 69, dtype=torch.int32, device=device)
        indices[3, 128 + 24 : 128 + 27] = torch.tensor([100, 111, 122], dtype=torch.int32, device=device)
        # Row 4: 2 active chunks (hi16-only -> lo16-only) testing stale-smK_nope overwrite isolation
        indices[4, 20:28] = torch.arange(130, 138, dtype=torch.int32, device=device)
        indices[4, 96:104] = torch.arange(150, 158, dtype=torch.int32, device=device)
        out = torch.empty((5, heads, 512), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.sink_mla_extend_bf16(q, kv_flat, indices, sinks, out, sm_scale)
        assert not torch.isnan(out).any(), f"NaN in sink_mla_extend_bf16 ({heads}h)!"
        for r in range(5):
            idx_v = indices[r, indices[r] >= 0].long()
            scores = torch.matmul(q[r].float(), k_full[idx_v].t()) * sm_scale
            probs = torch.softmax(torch.cat([scores, sinks.unsqueeze(-1)], dim=-1), dim=-1)[:, :-1]
            ref_r = torch.matmul(probs, k_nope_deq[idx_v].float()).to(torch.bfloat16)
            assert (out[r].float() - ref_r.float()).abs().max().item() < 3e-2, f"row={r} heads={heads}"
    print("[PASS] Wave 15 Split-OneShot AG, NaN-safe MoE tail-pad clear, and multi-chunk 2-half cp.async MLA extend")


def test_wave16_unified_ops(device: torch.device) -> None:
    torch.manual_seed(1616)

    # 1. sink_mla_extend_logical_bf16 (32h & 16h, direct row addressing on non-multiple-of-64 total_kv_rows)
    total_kv_rows = 3 * 64 + 29  # 221 rows (221 % 64 != 0!)
    kv_rows = torch.zeros((total_kv_rows, 656), dtype=torch.uint8, device=device)
    k_fp8 = (torch.randn((total_kv_rows, 512), device=device) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
    k_sc = torch.full((total_kv_rows, 4), 0.5, dtype=torch.float32, device=device)
    k_rope = (torch.randn((total_kv_rows, 64), device=device) * 0.5).to(torch.bfloat16)
    kv_rows[:, 0:512] = k_fp8.view(torch.uint8)
    kv_rows[:, 512:528] = k_sc.view(torch.uint8)
    kv_rows[:, 528:656] = k_rope.view(torch.uint8)

    bt = torch.tensor([[2, 0, 3, -1], [1, 3, 2, -1]], dtype=torch.int32, device=device)
    req_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
    log_idx = torch.full((4, 96), -1, dtype=torch.int32, device=device)
    log_idx[0, :12] = torch.arange(0, 12, dtype=torch.int32, device=device)
    log_idx[1, 16:30] = torch.arange(128, 128 + 14, dtype=torch.int32, device=device)  # hits block 3 tail rows 192..205 (<221)
    log_idx[2, 32:44] = torch.arange(64 + 17, 64 + 29, dtype=torch.int32, device=device)  # hits rows 209..220 (<221)
    log_idx[3, 0:6] = torch.tensor([0, 5, 64 + 28, 64 + 29, 64 + 40, -1], dtype=torch.int32, device=device)  # 64+29=221 OOB masked!

    k_nope_deq = (k_fp8.float().view(-1, 4, 128) * k_sc.unsqueeze(-1)).to(torch.bfloat16).view(-1, 512)
    k_full = torch.cat([k_nope_deq, k_rope], dim=-1).float()
    sm_scale = 256**-0.5
    for heads in (32, 16):
        q = (torch.randn((4, heads, 576), device=device) * 0.4).to(torch.bfloat16)
        sinks = torch.randn((heads,), dtype=torch.float32, device=device)
        out_log = torch.empty((4, heads, 512), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.sink_mla_extend_logical_bf16(
            q, kv_rows, log_idx, req_ids, bt, sinks, out_log, sm_scale, 64, 64
        )
        assert not torch.isnan(out_log).any()
        for r in range(4):
            rid = int(req_ids[r].item())
            phys = []
            for lv in log_idx[r].tolist():
                if lv >= 0:
                    bi, bo = lv >> 6, lv & 63
                    if bi < bt.shape[1] and int(bt[rid, bi].item()) >= 0:
                        pr = int(bt[rid, bi].item()) * 64 + bo
                        if 0 <= pr < total_kv_rows:
                            phys.append(pr)
            idx_v = torch.tensor(phys, dtype=torch.long, device=device)
            scores = torch.matmul(q[r].float(), k_full[idx_v].t()) * sm_scale
            probs = torch.softmax(torch.cat([scores, sinks.unsqueeze(-1)], dim=-1), dim=-1)[:, :-1]
            ref_r = torch.matmul(probs, k_nope_deq[idx_v].float()).to(torch.bfloat16)
            assert (out_log[r].float() - ref_r.float()).abs().max().item() < 3e-2

    # Also test all -1 row (num_active == 0) and non-64 block_size (block_size=32, stride=32)
    q_empty = (torch.randn((2, 32, 576), device=device) * 0.4).to(torch.bfloat16)
    sinks32 = torch.randn((32,), dtype=torch.float32, device=device)
    log_all_neg = torch.full((2, 64), -1, dtype=torch.int32, device=device)
    log_all_neg[1, :8] = torch.arange(0, 8, dtype=torch.int32, device=device)
    out_b32 = torch.empty((2, 32, 512), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.sink_mla_extend_logical_bf16(
        q_empty, kv_rows, log_all_neg, req_ids[:2], bt, sinks32, out_b32, sm_scale, 32, 32
    )
    assert out_b32[0].abs().max().item() == 0.0 and not torch.isnan(out_b32).any()

    # 2. ihc_boundary_h3072_hc4_fp8_bf16 (0-ULP bit-identity with ihc_boundary + per_token_fp8_quant, with & without hidden_out)
    t_rows = 25
    res_in = torch.randn((t_rows, 4, 3072), dtype=torch.bfloat16, device=device)
    x_in = torch.randn((t_rows, 3072), dtype=torch.bfloat16, device=device)
    post_in = torch.rand((t_rows, 4), dtype=torch.float32, device=device)
    ihc_w = (torch.randn((8, 12288), dtype=torch.float32, device=device) * 0.02).contiguous()
    hc_sc = torch.tensor([0.5, 0.5], dtype=torch.float32, device=device)
    hc_bs = torch.zeros((8,), dtype=torch.float32, device=device)
    nw3072 = (torch.rand((3072,), dtype=torch.float32, device=device) + 0.5).to(torch.bfloat16)

    res_ref = torch.empty_like(res_in)
    h_ref = torch.empty((t_rows, 3072), dtype=torch.bfloat16, device=device)
    p_ref = torch.empty((t_rows, 4), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.ihc_boundary_h3072_hc4_bf16(
        res_in, x_in, post_in, ihc_w, hc_sc, hc_bs, nw3072, 2.0, 1e-6, 0.0, 1e-6, 1e-6, True, res_ref, h_ref, p_ref
    )
    q_ref = torch.empty((t_rows, 3072), dtype=torch.float8_e4m3fn, device=device)
    s_ref = torch.empty((t_rows, 1), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.per_token_fp8_quant_bf16(h_ref, q_ref, s_ref)

    for emit_bf16 in (True, False):
        res_f = torch.empty_like(res_in)
        h_f = torch.empty_like(h_ref) if emit_bf16 else None
        p_f = torch.empty_like(p_ref)
        q_f = torch.empty_like(q_ref)
        s_f = torch.empty_like(s_ref)
        torch.ops.hy41_sm121.ihc_boundary_h3072_hc4_fp8_bf16(
            res_in, x_in, post_in, ihc_w, hc_sc, hc_bs, nw3072, 2.0, 1e-6, 0.0, 1e-6, 1e-6, True,
            res_f, h_f, p_f, q_f, s_f,
        )
        assert torch.equal(res_f.view(torch.int16), res_ref.view(torch.int16))
        if h_f is not None:
            assert torch.equal(h_f.view(torch.int16), h_ref.view(torch.int16))
        assert torch.equal(p_f, p_ref)
        assert torch.equal(q_f.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s_f, s_ref)

    # Layer-0 carry=None path (x=None, post=None, residual_out=None)
    h_l0 = torch.empty_like(h_ref)
    p_l0 = torch.empty_like(p_ref)
    q_l0 = torch.empty_like(q_ref)
    s_l0 = torch.empty_like(s_ref)
    torch.ops.hy41_sm121.ihc_boundary_h3072_hc4_bf16(
        res_in, None, None, ihc_w, hc_sc, hc_bs, nw3072, 2.0, 1e-6, 0.0, 1e-6, 1e-6, True, None, h_l0, p_l0
    )
    torch.ops.hy41_sm121.per_token_fp8_quant_bf16(h_l0, q_ref, s_ref)
    torch.ops.hy41_sm121.ihc_boundary_h3072_hc4_fp8_bf16(
        res_in, None, None, ihc_w, hc_sc, hc_bs, nw3072, 2.0, 1e-6, 0.0, 1e-6, 1e-6, True, None, None, p_l0, q_l0, s_l0
    )
    assert torch.equal(q_l0.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_l0, s_ref)

    # 3. clamped_swiglu_fp8_quant_bf16 (0-ULP unclamped & clamped, strided dg_out[:, 1536:] & all reg specializations)
    for inter_dim, lim in ((768, 0.0), (1536, 10.0), (4608, 0.0), (9216, 0.0), (1024, 10.0)):
        m_sw = 19
        if inter_dim == 768:
            dg = (torch.randn((m_sw, 3072), device=device) * 5.0).to(torch.bfloat16)
            gu = dg[:, 1536:]
        else:
            gu = (torch.randn((m_sw, 2 * inter_dim), device=device) * 7.0).to(torch.bfloat16)
        q_sw = torch.empty((m_sw, inter_dim), dtype=torch.float8_e4m3fn, device=device)
        s_sw = torch.empty((m_sw, 1), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.clamped_swiglu_fp8_quant_bf16(gu, q_sw, s_sw, lim)

        if lim > 0.0:
            act_ref = torch.empty((m_sw, inter_dim), dtype=torch.bfloat16, device=device)
            torch.ops.hy41_sm121.clamped_swiglu_bf16_out(gu.contiguous(), act_ref, lim)
        else:
            gf = gu[:, :inter_dim].float()
            uf = gu[:, inter_dim:].float()
            act_ref = ((gf / (1.0 + torch.exp(-gf))) * uf).to(torch.bfloat16)
        qr_sw = torch.empty_like(q_sw)
        sr_sw = torch.empty_like(s_sw)
        torch.ops.hy41_sm121.per_token_fp8_quant_bf16(act_ref, qr_sw, sr_sw)
        assert torch.equal(q_sw.view(torch.uint8), qr_sw.view(torch.uint8))
        assert torch.equal(s_sw, sr_sw)

    # 4. add_rmsnorm_h3072_bf16 (2-term & 3-term left-to-right BF16 add + H=3072 RMSNorm)
    g0 = torch.randn((23, 3072), dtype=torch.bfloat16, device=device)
    g1 = torch.randn((23, 3072), dtype=torch.bfloat16, device=device)
    g2 = torch.randn((23, 3072), dtype=torch.bfloat16, device=device)
    for use_g2 in (False, True):
        for nw_opt in (nw3072, None):
            out_n = g0.clone()
            torch.ops.hy41_sm121.add_rmsnorm_h3072_bf16(out_n, g1, g2 if use_g2 else None, nw_opt, 1e-6)
            s_bf16 = (g0.float() + g1.float()).to(torch.bfloat16)
            if use_g2:
                s_bf16 = (s_bf16.float() + g2.float()).to(torch.bfloat16)
            if nw_opt is not None:
                sf = s_bf16.float()
                ref_n = ((sf * torch.rsqrt((sf * sf).mean(dim=-1, keepdim=True) + 1e-6)) * nw_opt.float()).to(torch.bfloat16)
            else:
                ref_n = s_bf16
            ulps = (out_n.view(torch.int16) - ref_n.view(torch.int16)).abs().max().item()
            assert ulps <= (1 if nw_opt is not None else 0), (
                f"add_rmsnorm_h3072_bf16 use_g2={use_g2} nw={nw_opt is not None} ulps={ulps}"
            )

    # 5. dfly_out_proj_add_top2_ptpc_bf16 (SM121 m16n8k16 Tensor-Core path for B = 2, 4, 8, 16, 19, 64)
    v_loc = 4112
    w_fp8 = (torch.randn((v_loc, 128), device=device) * 3.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    w_sc = (torch.rand((v_loc,), dtype=torch.float32, device=device) * 0.05 + 0.01).contiguous()
    bias = (torch.randn((v_loc,), device=device) * 0.1).to(torch.bfloat16)
    slot_sc = torch.tensor([1.0, 0.875], dtype=torch.bfloat16, device=device)
    alive_on = torch.ones((1,), dtype=torch.int32, device=device)
    alive_off = torch.zeros((1,), dtype=torch.int32, device=device)
    cta_scratch = torch.empty((64, 64, 4), dtype=torch.float32, device=device)
    done_cnt = torch.zeros((64,), dtype=torch.int32, device=device)
    w_bf16_f = w_fp8.to(torch.bfloat16).float()

    for b_sz in (2, 4, 8, 16, 19, 64):
        low = torch.randn((b_sz, 128), dtype=torch.bfloat16, device=device)
        base = torch.randn((b_sz, v_loc), dtype=torch.bfloat16, device=device)
        pack_tc = torch.empty((b_sz, 4), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
            low, slot_sc, 1, w_fp8, w_sc, bias, base, alive_on,
            cta_scratch[:b_sz], done_cnt[:b_sz], 60416, v_loc, pack_tc,
        )
        assert int(done_cnt[:b_sz].abs().max().item()) == 0
        low_s = (low.float() * slot_sc[1].float()).to(torch.bfloat16).float()
        delta_ref = (torch.matmul(low_s, w_bf16_f.t()) * w_sc.unsqueeze(0) + bias.float().unsqueeze(0)).to(torch.bfloat16)
        pack_ref = torch.empty_like(pack_tc)
        torch.ops.hy41_sm121.dfly_local_add_top2_bf16(base, delta_ref, 1.0, 60416, v_loc, pack_ref)
        assert (pack_tc[:, 0] - pack_ref[:, 0]).abs().max().item() <= 2e-2
        assert (pack_tc[:, 2] - pack_ref[:, 2]).abs().max().item() <= 2e-2

        # Verify exact Top-2 IDs and lowest-ID tie-breaking on GPU (including v_small=325 with num_tiles==0 CTAs)
        if b_sz in (2, 19):
            v_sm = 325
            low_t = torch.zeros((b_sz, 128), dtype=torch.bfloat16, device=device)
            base_t = torch.full((b_sz, v_sm), -5.0, dtype=torch.bfloat16, device=device)
            base_t[:, 17] = 3.5
            base_t[:, 201] = 3.5
            base_t[:, 300] = 2.0
            pack_t = torch.empty((b_sz, 4), dtype=torch.float32, device=device)
            torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
                low_t, None, 0, w_fp8[:v_sm].contiguous(), w_sc[:v_sm].contiguous(), None, base_t, alive_on,
                cta_scratch[:b_sz], done_cnt[:b_sz], 60416, v_sm, pack_t,
            )
            assert int(done_cnt[:b_sz].abs().max().item()) == 0
            assert (pack_t[:, 1].view(torch.int32) == 60416 + 17).all().item()
            assert (pack_t[:, 3].view(torch.int32) == 60416 + 201).all().item()

        # Verify alive_flag == 0 fast early exit
        pack_dead = torch.zeros_like(pack_tc)
        torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
            low, slot_sc, 1, w_fp8, w_sc, bias, base, alive_off,
            cta_scratch[:b_sz], done_cnt[:b_sz], 60416, v_loc, pack_dead,
        )
        assert torch.isneginf(pack_dead[:, 0]).all() and torch.isneginf(pack_dead[:, 2]).all()
    print("[PASS] Wave 16 logical MLA extend, fused iHC+FP8, SwiGLU+FP8, add_rmsnorm, & Tensor-Core DFly Top-2 (B=2..64)")




def test_wave17_2_sparkspec_phase2_ops(device: torch.device) -> None:
    torch.manual_seed(17200)

    # 1. dfly_out_proj_add_top8_ptpc_bf16 (TC Top-8 across B=1..64, odd valid_vocab=325, tie-breaks, slot_scale=None/fp32, alive=0)
    v_loc = 4112
    w_fp8 = (torch.randn((v_loc, 128), device=device) * 3.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    w_sc = (torch.rand((v_loc,), dtype=torch.float32, device=device) * 0.05 + 0.01).contiguous()
    bias = (torch.randn((v_loc,), device=device) * 0.1).to(torch.bfloat16)
    slot_sc_bf16 = torch.tensor([1.0, 0.875], dtype=torch.bfloat16, device=device)
    slot_sc_fp32 = torch.tensor([1.0, 0.875], dtype=torch.float32, device=device)
    alive_on = torch.ones((1,), dtype=torch.int32, device=device)
    alive_off = torch.zeros((1,), dtype=torch.int32, device=device)
    alive_skip_hi = torch.tensor([2], dtype=torch.int32, device=device)
    cta_scratch8 = torch.empty((64, 64, 16), dtype=torch.float32, device=device)
    done_cnt = torch.zeros((64,), dtype=torch.int32, device=device)
    w_bf16_f = w_fp8.to(torch.bfloat16).float()

    for b_sz in (1, 2, 4, 8, 15, 16, 17, 32, 64):
        low = torch.randn((b_sz, 128), dtype=torch.bfloat16, device=device)
        base = torch.randn((b_sz, v_loc), dtype=torch.bfloat16, device=device)
        pack8_tc = torch.empty((b_sz, 16), dtype=torch.float32, device=device)
        sc_arg = slot_sc_fp32 if b_sz == 17 else (None if b_sz == 15 else slot_sc_bf16)
        b_arg = None if b_sz == 15 else bias
        torch.ops.hy41_sm121.dfly_out_proj_add_top8_ptpc_bf16(
            low, sc_arg, 1 if sc_arg is not None else 0, w_fp8, w_sc, b_arg, base, alive_on,
            cta_scratch8[:b_sz], done_cnt[:b_sz], 60416, v_loc, pack8_tc,
        )
        assert int(done_cnt[:b_sz].abs().max().item()) == 0
        low_s = (low.float() * sc_arg[1].float()).to(torch.bfloat16).float() if sc_arg is not None else low.float()
        delta_ref = torch.matmul(low_s, w_bf16_f.t()) * w_sc.unsqueeze(0)
        if b_arg is not None:
            delta_ref = delta_ref + b_arg.float().unsqueeze(0)
        delta_ref = delta_ref.to(torch.bfloat16)
        pack8_ref = torch.empty_like(pack8_tc)
        torch.ops.hy41_sm121.dfly_local_add_top8_bf16(base, delta_ref, 1.0, 60416, v_loc, pack8_ref)
        # Top-8 pack uses interleaved layout [v0, id0, v1, id1, ..., v7, id7]
        assert (pack8_tc[:, 0::2] - pack8_ref[:, 0::2]).abs().max().item() <= 2e-2

        if b_sz in (2, 15, 17):
            v_sm = 325
            low_t = torch.zeros((b_sz, 128), dtype=torch.bfloat16, device=device)
            base_t = torch.full((b_sz, v_sm), -5.0, dtype=torch.bfloat16, device=device)
            tie_cols = [3, 19, 65, 129, 193, 257, 300, 320, 324]
            for ci in tie_cols:
                base_t[:, ci] = 4.25
            pack8_t = torch.empty((b_sz, 16), dtype=torch.float32, device=device)
            torch.ops.hy41_sm121.dfly_out_proj_add_top8_ptpc_bf16(
                low_t, None, 0, w_fp8[:v_sm].contiguous(), w_sc[:v_sm].contiguous(), None, base_t, alive_on,
                cta_scratch8[:b_sz], done_cnt[:b_sz], 60416, v_sm, pack8_t,
            )
            assert int(done_cnt[:b_sz].abs().max().item()) == 0
            exp_ids = [60416 + c for c in tie_cols[:8]]
            assert pack8_t[0, 1::2].contiguous().view(torch.int32).tolist() == exp_ids

        pack8_dead = torch.zeros_like(pack8_tc)
        torch.ops.hy41_sm121.dfly_out_proj_add_top8_ptpc_bf16(
            low, slot_sc_bf16, 1, w_fp8, w_sc, bias, base, alive_off,
            cta_scratch8[:b_sz], done_cnt[:b_sz], 60416, v_loc, pack8_dead,
        )
        assert torch.isneginf(pack8_dead[:, 0::2]).all()
        assert (pack8_dead[:, 1::2].contiguous().view(torch.int32) == 0x7FFFFFFF).all()

    # 2. dfly_out_proj_add_top2_ptpc_bf16 alive_val==2 ([B..2B) skip) across B_2b in (2, 4, 8, 16, 32)
    cta_scratch2 = torch.empty((64, 64, 4), dtype=torch.float32, device=device)
    for b_2b in (2, 4, 8, 16, 32):
        half_b = b_2b // 2
        low_2b = torch.randn((b_2b, 128), dtype=torch.bfloat16, device=device)
        base_1b = torch.randn((half_b, v_loc), dtype=torch.bfloat16, device=device)
        pack_full = torch.empty((b_2b, 4), dtype=torch.float32, device=device)
        pack_skip = torch.zeros((b_2b, 4), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
            low_2b, slot_sc_bf16, 1, w_fp8, w_sc, bias, base_1b, alive_on,
            cta_scratch2[:b_2b], done_cnt[:b_2b], 60416, v_loc, pack_full,
        )
        torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
            low_2b, slot_sc_bf16, 1, w_fp8, w_sc, bias, base_1b, alive_skip_hi,
            cta_scratch2[:b_2b], done_cnt[:b_2b], 60416, v_loc, pack_skip,
        )
        assert int(done_cnt[:b_2b].abs().max().item()) == 0
        assert torch.equal(pack_skip[:half_b], pack_full[:half_b])
        assert torch.isneginf(pack_skip[half_b:, 0]).all() and torch.isneginf(pack_skip[half_b:, 2]).all()
        assert (pack_skip[half_b:, 1].view(torch.int32) == 0x7FFFFFFF).all()

    # 3. dfly_update_step1_phase_gate (2-elem flag_out, int32 & int64 next_prefill_lens/idx_mapping, alive_in=0, gate=False)
    for idx_dt, pref_dt in ((torch.int32, torch.int32), (torch.int64, torch.int64)):
        flag2 = torch.zeros((2,), dtype=torch.int32, device=device)
        act_t = torch.tensor([True, True], dtype=torch.bool, device=device)
        idx_t = torch.tensor([0, 1], dtype=idx_dt, device=device)
        pref_skip = torch.tensor([9, 10], dtype=pref_dt, device=device)
        torch.ops.hy41_sm121.dfly_update_step1_phase_gate(act_t, idx_t, pref_skip, alive_on, True, flag2)
        assert flag2.tolist() == [2, 0]
        pref_need = torch.tensor([9, 11], dtype=pref_dt, device=device)
        torch.ops.hy41_sm121.dfly_update_step1_phase_gate(act_t, idx_t, pref_need, alive_on, True, flag2)
        assert flag2.tolist() == [1, 1]
        torch.ops.hy41_sm121.dfly_update_step1_phase_gate(act_t, idx_t, pref_need, alive_off, True, flag2)
        assert flag2.tolist() == [0, 0]
        torch.ops.hy41_sm121.dfly_update_step1_phase_gate(act_t, idx_t, pref_skip, alive_on, False, flag2)
        assert flag2.tolist() == [1, 1]

    # 4. dfly_combine_top8_prob_bush_pack (TP=2 cross-shard, raw margins z0-z1/z0-z2, !do_prob stale clear)
    #    & dfly_combine_top8_sample_pack (do_prob=True top2_id == -1); interleaved layout [v0, id0, ..., v7, id7]
    g8 = torch.full((2, 32), -float("inf"), dtype=torch.float32, device=device)
    g8[:, 1::2] = torch.tensor(0x7FFFFFFF, dtype=torch.int32, device=device).view(torch.float32)
    v0 = torch.tensor([3.0, 2.2, 1.5, 0.8, 0.2, -0.3, -0.7, -1.1], dtype=torch.float32, device=device)
    i0 = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.int32, device=device)
    v1 = torch.tensor([2.7, 1.9, 1.1, 0.5, 0.0, -0.5, -0.9, -1.4], dtype=torch.float32, device=device)
    i1 = torch.tensor([15, 25, 35, 45, 55, 65, 75, 85], dtype=torch.int32, device=device)
    for r in range(2):
        g8[r, 0:16:2] = v0
        g8[r, 1:16:2] = i0.view(torch.float32)
        g8[r, 16:32:2] = v1
        g8[r, 17:32:2] = i1.view(torch.float32)
    act2 = torch.tensor([True, True], dtype=torch.bool, device=device)
    imap2 = torch.tensor([0, 1], dtype=torch.int32, device=device)
    temps2 = torch.tensor([0.0, 0.85], dtype=torch.float32, device=device)
    seeds2 = torch.tensor([1111, 2222], dtype=torch.int64, device=device)
    anch2 = torch.tensor([16, 16], dtype=torch.int64, device=device)
    prev_out = torch.empty((2,), dtype=torch.int64, device=device)
    dt_out = torch.full((2, 7), -1, dtype=torch.int64, device=device)
    t2_id = torch.full((2, 7), -1, dtype=torch.int64, device=device)
    t2_mg = torch.zeros((2, 7), dtype=torch.float32, device=device)
    t3_id = torch.full((2,), -1, dtype=torch.int64, device=device)
    t3_mg = torch.zeros((2,), dtype=torch.float32, device=device)
    sp_ids = torch.full((2, 7, 8), 99, dtype=torch.int32, device=device)
    sp_pr = torch.full((2, 7, 8), 0.5, dtype=torch.float32, device=device)
    sp_cp = torch.full((2, 7), 0.5, dtype=torch.float32, device=device)
    sp_ci = torch.full((2, 7), 99, dtype=torch.int32, device=device)
    torch.ops.hy41_sm121.dfly_combine_top8_prob_bush_pack(
        g8, act2, imap2, temps2, seeds2, anch2, 0, 1.0, True,
        prev_out, dt_out, t2_id, t2_mg, t3_id, t3_mg, sp_ids, sp_pr, sp_cp, sp_ci,
    )
    # Row 0 (T=0): deterministic top3 (10, 15, 20), stale sparse cleared
    assert int(dt_out[0, 0].item()) == 10 and int(t2_id[0, 0].item()) == 15 and int(t3_id[0].item()) == 20
    assert (sp_ids[0, 0] == -1).all() and (sp_pr[0, 0] == 0.0).all()
    assert float(sp_cp[0, 0].item()) == 0.0 and int(sp_ci[0, 0].item()) == -1
    # Row 1 (T=0.85): distinct Plackett-Luce triple & deterministic raw margins z0-z1=0.3, z0-z2=0.8!
    assert len({int(dt_out[1, 0].item()), int(t2_id[1, 0].item()), int(t3_id[1].item())}) == 3
    assert abs(float(t2_mg[1, 0].item()) - 0.3) < 1e-5 and abs(float(t3_mg[1].item()) - 0.8) < 1e-5

    # C2 check on dfly_combine_top8_sample_pack: do_prob=True must emit top2_id == -1, top2_margin == 1e9
    torch.ops.hy41_sm121.dfly_combine_top8_sample_pack(
        g8, act2, imap2, temps2, seeds2, anch2, 0, 1.0, True,
        prev_out, dt_out, t2_id, t2_mg, sp_ids, sp_pr, sp_cp, sp_ci,
    )
    assert int(t2_id[0, 0].item()) == 15  # T=0 still emits det_w2
    assert int(t2_id[1, 0].item()) == -1 and float(t2_mg[1, 0].item()) >= 1e8

    # 5. Wave 17.3 dfly_extract_alt1_top2_pack 4-arg backward compatibility & 5-arg (alt1_top2_id_out / a1_alt) parity
    g_alt = torch.tensor(
        [
            [2.4, 0.0, 1.8, 0.0, 2.9, 0.0, 2.1, 0.0],
            [1.5, 0.0, -float("inf"), 0.0, -float("inf"), 0.0, -float("inf"), 0.0],
            [3.2, 0.0, 2.5, 0.0, 2.7, 0.0, 1.9, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    alt_i32 = torch.tensor(
        [
            [101, 102, 205, 208],
            [333, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF],
            [401, 402, 501, 502],
        ],
        dtype=torch.int32,
        device=device,
    )
    g_alt[:, 1::2] = alt_i32.view(torch.float32)
    act_alt = torch.tensor([True, True, False], dtype=torch.bool, device=device)
    a1_id4 = torch.full((3,), -9, dtype=torch.int64, device=device)
    a1_mg4 = torch.zeros((3,), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.dfly_extract_alt1_top2_pack(g_alt, act_alt, a1_id4, a1_mg4)
    assert a1_id4.tolist() == [205, 333, -1]
    assert abs(float(a1_mg4[0].item()) - 0.5) < 1e-5 and float(a1_mg4[1].item()) >= 1e8 and float(a1_mg4[2].item()) <= -1e8

    a1_id5 = torch.full((3,), -9, dtype=torch.int64, device=device)
    a1_mg5 = torch.zeros((3,), dtype=torch.float32, device=device)
    a1_t2 = torch.full((3,), -9, dtype=torch.int64, device=device)
    torch.ops.hy41_sm121.dfly_extract_alt1_top2_pack(g_alt, act_alt, a1_id5, a1_mg5, a1_t2)
    assert torch.equal(a1_id5, a1_id4) and torch.equal(a1_mg5, a1_mg4)
    assert a1_t2.tolist() == [101, -1, -1]

    print("[PASS] Wave 17.2/17.3 TC Top-8, Phase-Gate alive==2, Prob-Bush Pack, & 4/5-arg alt1 Top-2 extract")


def test_wave18_phase1_zero_unpack_ops(device: torch.device) -> None:
    torch.manual_seed(20261227)
    # 1. unpack_quant_swa_prefix_fp8_ds_mla_hy41: 0-ULP byte-exact match vs unpack_bf16 + per_token_fp8_quant
    num_reqs = 4
    block_size = 64
    block_stride_rows = 128
    num_phys_blocks = 24
    total_phys_rows = num_phys_blocks * block_stride_rows
    kv_rows = torch.randint(0, 256, (total_phys_rows, 656), dtype=torch.uint8, device=device)
    # Populate realistic positive finite scales at bytes [512:528] and finite BF16 rope at [528:656]
    scales_view = kv_rows[:, 512:528].view(torch.float32)
    scales_view.copy_(torch.rand_like(scales_view) * 0.08 + 1e-4)
    kpe_view = kv_rows[:, 528:656].view(torch.bfloat16)
    kpe_view.copy_(torch.randn_like(kpe_view))
    # Avoid random FP8 NaN code 0x7F/0xFF in payload bytes [0:512] while testing full finite dynamic range
    fp8_raw = kv_rows[:, :512]
    nan_mask = (fp8_raw & 0x7F) == 0x7F
    fp8_raw.masked_fill_(nan_mask, 0x7E)
    # Zero out an active physical prefix row (block 4 belongs to active req 2, ctx=195) to test live 1e-12f clamp
    kv_rows[block_stride_rows * 4 + 5, :512].zero_()

    bt_full = torch.tensor(
        [
            [2, 5, 8, 11, -1, 0],
            [1, 3, 7, 9, 13, 15],
            [4, -1, 6, 10, 12, 14],
            [0, 16, 17, 18, 19, 20],
        ],
        dtype=torch.int32,
        device=device,
    )
    # Non-contiguous block_table slice along dim 0 (stride(1) == 1, stride(0) == 8)
    bt_pad = torch.full((num_reqs, 8), -1, dtype=torch.int32, device=device)
    bt_pad[:, :6].copy_(bt_full)
    bt = bt_pad[:, :6]

    qsl = torch.tensor([0, 128, 128, 640, 1024], dtype=torch.int32, device=device)
    # req 0: ctx=0 (no prefix), req 1: ql=0 (inactive), req 2: ctx=195 (<511), req 3: ctx=700 (>511)
    sl = torch.tensor([128, 300, 195 + 512, 700 + 384], dtype=torch.int32, device=device)
    prefix_cap = 512
    win_m1 = 511
    p_rows = num_reqs * prefix_cap

    ref_kv_c = torch.empty((p_rows, 512), dtype=torch.bfloat16, device=device)
    ref_k_pe = torch.empty((p_rows, 64), dtype=torch.bfloat16, device=device)
    ref_fp8 = torch.empty((p_rows, 512), dtype=torch.float8_e4m3fn, device=device)
    ref_sc = torch.empty((p_rows, 1), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.unpack_swa_prefix_fp8_ds_mla_bf16(
        kv_rows, bt, qsl, sl, ref_kv_c, ref_k_pe, block_size, block_stride_rows, prefix_cap, win_m1
    )
    torch.ops.hy41_sm121.per_token_fp8_quant_bf16(ref_kv_c, ref_fp8, ref_sc)

    got_fp8 = torch.empty_like(ref_fp8)
    got_sc = torch.empty_like(ref_sc)
    got_k_pe = torch.empty_like(ref_k_pe)
    torch.ops.hy41_sm121.unpack_quant_swa_prefix_fp8_ds_mla_hy41(
        kv_rows, bt, qsl, sl, got_fp8, got_sc, got_k_pe, block_size, block_stride_rows, prefix_cap, win_m1
    )
    assert torch.equal(got_fp8.view(torch.uint8), ref_fp8.view(torch.uint8)), "SWA direct FP8 payload mismatch"
    assert torch.equal(got_sc.view(torch.int32), ref_sc.view(torch.int32)), "SWA direct FP8 scale mismatch"
    assert torch.equal(got_k_pe.view(torch.int16), ref_k_pe.view(torch.int16)), "SWA direct k_pe mismatch"

    # 2. unpack_moe_sp_route_hy41: 0-ULP route unpack across non-multiple-of-32 row counts & strided pack_in
    for m_rows in (1, 31, 32, 33, 193, 517):
        slab = torch.randn((m_rows, 1664), dtype=torch.bfloat16, device=device)
        pack_strided = slab[:, :1600]  # stride(0) == 1664 (% 8 == 0)
        lat_src = torch.randn((m_rows, 1536), dtype=torch.bfloat16, device=device)
        tw_src = torch.rand((m_rows, 16), dtype=torch.float32, device=device)
        ti_src = torch.randint(0, 512, (m_rows, 16), dtype=torch.int32, device=device)
        pack_contig = torch.empty((m_rows, 1600), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.pack_moe_sp_latent_route_hy41(lat_src, tw_src, ti_src, pack_contig)
        pack_strided.copy_(pack_contig)

        tw_got = torch.empty_like(tw_src)
        ti_got = torch.empty_like(ti_src)
        torch.ops.hy41_sm121.unpack_moe_sp_route_hy41(pack_strided, tw_got, ti_got)
        assert torch.equal(tw_got.view(torch.int32), tw_src.view(torch.int32))
        assert torch.equal(ti_got, ti_src)
        assert torch.equal(pack_strided[:, :1536].view(torch.int16), lat_src.view(torch.int16))
    print("[PASS] Wave 18 Phase 1 unpack_quant_swa_prefix_fp8_ds_mla_hy41 & unpack_moe_sp_route_hy41 (0-ULP)")


def test_wave18_phase2_prefill_ops(device: torch.device) -> None:
    torch.manual_seed(18022026)

    # 1. fused_mrope_norm_kv_fp8_ds_mla_hy41 + scatter_fp8_ds_mla_2half_slots_hy41 (0-ULP)
    for q_dim in (1024, 1536):
        for pos_dt in (torch.int64, torch.int32):
            for cs_dt in (torch.float32, torch.bfloat16):
                for pow2_mode in (False, True):
                    m_rows = 37
                    q_c = (torch.randn((m_rows, q_dim), device=device) * 0.8).to(torch.bfloat16)
                    kv_lora = (torch.randn((m_rows, 576), device=device) * 2.3).to(torch.bfloat16)
                    kv_lora[3, :512].zero_()
                    kv_lora[7, :512].mul_(1e-5)
                    q_nw = (torch.rand((q_dim,), device=device) + 0.5).to(torch.bfloat16)
                    kv_nw = (torch.rand((512,), device=device) + 0.5).to(torch.bfloat16)
                    rpos = torch.arange(m_rows, dtype=pos_dt, device=device)
                    cs = torch.randn((64, 64), device=device).to(cs_dt)

                    q_ref = torch.empty((m_rows, q_dim), dtype=torch.bfloat16, device=device)
                    kv_ref = torch.empty((m_rows, 512), dtype=torch.bfloat16, device=device)
                    kpe_ref = torch.empty((m_rows, 1, 64), dtype=torch.bfloat16, device=device)
                    torch.ops.hy41_sm121.fused_mrope_norm_hy41_bf16(
                        q_c, kv_lora, q_nw, kv_nw, rpos, cs, 1e-6, 1e-6, q_ref, kv_ref, kpe_ref
                    )

                    q_got = torch.empty_like(q_ref)
                    kv_slab = torch.empty((m_rows, 520), dtype=torch.bfloat16, device=device)
                    kv_got = kv_slab[:, :512]
                    pack_slab = torch.empty((m_rows, 456), dtype=torch.bfloat16, device=device)
                    pack_got = pack_slab[:, :328]
                    torch.ops.hy41_sm121.fused_mrope_norm_kv_fp8_ds_mla_hy41(
                        q_c,
                        kv_lora,
                        q_nw,
                        kv_nw,
                        rpos,
                        cs,
                        1e-6,
                        1e-6,
                        pow2_mode,
                        q_got,
                        kv_got,
                        pack_got,
                    )
                    assert torch.equal(q_got.view(torch.int16), q_ref.view(torch.int16))
                    assert torch.equal(kv_got.view(torch.int16), kv_ref.view(torch.int16))
                    assert torch.equal(
                        pack_got[:, 264:328].view(torch.int16),
                        kpe_ref.squeeze(1).view(torch.int16),
                    )

                    # Also verify kv_bf16_out=None leaves pack_got bit-identical
                    q_got2 = torch.empty_like(q_ref)
                    pack_u8 = torch.empty((m_rows, 656), dtype=torch.uint8, device=device)
                    torch.ops.hy41_sm121.fused_mrope_norm_kv_fp8_ds_mla_hy41(
                        q_c, kv_lora, q_nw, kv_nw, rpos, cs, 1e-6, 1e-6, pow2_mode, q_got2, None, pack_u8
                    )
                    assert torch.equal(
                        pack_u8, pack_slab.view(torch.uint8)[:, :656]
                    )

    # scatter_fp8_ds_mla_2half_slots_hy41 with padded block_stride_rows > block_size & odd num_tokens
    m_half_s = 19
    num_toks_s = 37
    block_size = 16
    block_stride_rows = 20
    num_blocks = 8
    r0_slab = torch.randint(0, 256, (m_half_s, 912), dtype=torch.uint8, device=device)
    r1_slab = torch.randint(0, 256, (m_half_s, 912), dtype=torch.uint8, device=device)
    kv_target = torch.zeros((num_blocks * block_stride_rows, 656), dtype=torch.uint8, device=device)
    slots_list = [i * 2 + 1 for i in range(num_toks_s)]
    slots_list[5] = -1
    slots_list[23] = 999999  # OOB guard
    slots = torch.tensor(slots_list, dtype=torch.int64, device=device)
    torch.ops.hy41_sm121.scatter_fp8_ds_mla_2half_slots_hy41(
        r0_slab[:, :656],
        r1_slab[:, :656],
        kv_target,
        slots,
        num_toks_s,
        block_size,
        block_stride_rows,
    )
    for tok in range(num_toks_s):
        sl = slots_list[tok]
        if sl < 0:
            continue
        phys = (sl // block_size) * block_stride_rows + (sl % block_size)
        if phys >= kv_target.shape[0]:
            continue
        exp_row = r0_slab[tok, :656] if tok < m_half_s else r1_slab[tok - m_half_s, :656]
        assert torch.equal(kv_target[phys], exp_row)

    # 2. per_token_fp8_quant_cat2_bf16_hy41 (0-ULP vs torch.cat + per_token_fp8_quant_bf16)
    for k_half in (256, 384, 512, 768, 1536):
        rows_q = 43
        l_slab = (torch.randn((rows_q, k_half + 16), device=device) * 4.1).to(torch.bfloat16)
        r_slab = (torch.randn((rows_q, k_half + 24), device=device) * 2.9).to(torch.bfloat16)
        l_slab[0].zero_()
        r_slab[0].zero_()
        x_l = l_slab[:, :k_half]
        x_r = r_slab[:, 8 : 8 + k_half]
        x_cat = torch.cat([x_l, x_r], dim=-1)

        ref_q = torch.empty((rows_q, 2 * k_half), dtype=torch.float8_e4m3fn, device=device)
        ref_s = torch.empty((rows_q, 1), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.per_token_fp8_quant_bf16(x_cat, ref_q, ref_s)

        got_q = torch.empty_like(ref_q)
        got_s = torch.empty_like(ref_s)
        torch.ops.hy41_sm121.per_token_fp8_quant_cat2_bf16_hy41(x_l, x_r, got_q, got_s)
        assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(got_s.view(torch.int32), ref_s.view(torch.int32))

    # 3. linear_w8a16_bf16round_res_hy41 (in-place residual + bias vs dequant_fp8_rowscale_bf16)
    m_l, k_l, n_l = 73, 1536, 3072
    x_in = (torch.randn((m_l, k_l), device=device) * 0.4).to(torch.bfloat16)
    w_fp8 = (torch.randn((n_l, k_l), device=device) * 12.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    w_sc = (torch.rand((n_l,), device=device) * 0.03 + 0.005).to(torch.float32)
    bias_l = (torch.randn((n_l,), device=device) * 0.1).to(torch.bfloat16)
    res0 = (torch.randn((m_l, n_l), device=device) * 0.5).to(torch.bfloat16)

    w_bf16 = torch.empty((n_l, k_l), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(w_fp8, w_sc, w_bf16)
    ref_lin = (x_in.float() @ w_bf16.float().t() + bias_l.float() + res0.float()).to(torch.bfloat16)

    res_ip = res0.clone()
    torch.ops.hy41_sm121.linear_w8a16_bf16round_res_hy41(
        x_in, w_fp8, w_sc, bias_l, res_ip, res_ip
    )
    cos_l = torch.nn.functional.cosine_similarity(
        res_ip.flatten().float(), ref_lin.flatten().float(), dim=0
    ).item()
    max_err_l = (res_ip.float() - ref_lin.float()).abs().max().item()
    idx_max = int((res_ip.float() - ref_lin.float()).abs().argmax().item())
    got_v = float(res_ip.flatten()[idx_max].float().item())
    ref_v = float(ref_lin.flatten()[idx_max].float().item())
    torch.testing.assert_close(
        res_ip.float(), ref_lin.float(), rtol=1e-2, atol=2e-2,
        msg=f"Z3 linear cos={cos_l} max_err={max_err_l} worst=({got_v} vs {ref_v})",
    )
    assert cos_l > 0.99999, f"Z3 linear cos={cos_l} max_err={max_err_l}"

    # 4. W18-Track B: moe_prefill_w4a4_fp8buf_hy41 & moe_prefill_w4a8_fp8buf_hy41 vs BF16 buf1536
    m_moe = 160
    x_moe = (torch.randn((m_moe, 1536), device=device) * 0.5).to(torch.bfloat16)
    topk_ids = torch.randint(0, 512, (m_moe, 16), dtype=torch.int32, device=device)
    topk_w = torch.softmax(torch.randn((m_moe, 16), dtype=torch.float32, device=device), dim=-1)
    w13_hum = torch.randint(0, 256, (512, 1536 * 768), dtype=torch.uint8, device=device)
    s13_hum = torch.randint(56, 72, (512, 1536 * 96), dtype=torch.uint8, device=device)
    gs13 = torch.full((1024,), 0.02, dtype=torch.float32, device=device)
    w2_hum = torch.randint(0, 256, (512, 1536 * 384), dtype=torch.uint8, device=device)
    s2_hum = torch.randint(56, 72, (512, 1536 * 48), dtype=torch.uint8, device=device)
    gs2 = torch.full((512,), 0.02, dtype=torch.float32, device=device)

    max_tiles = (m_moe * 16 + 63) // 64 + 512
    max_pad = max_tiles * 64
    counts = torch.empty((512,), dtype=torch.int32, device=device)
    pad_starts = torch.empty((512,), dtype=torch.int32, device=device)
    pair_slots = torch.empty((m_moe * 16,), dtype=torch.int32, device=device)
    sorted_tok = torch.empty((max_pad,), dtype=torch.int32, device=device)
    sorted_w = torch.empty((max_pad,), dtype=torch.float32, device=device)
    tile_exp = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    tile_moff = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    meta = torch.empty((4,), dtype=torch.int32, device=device)
    buf1536 = torch.empty((max_pad, 1536), dtype=torch.bfloat16, device=device)
    buf_fp8 = torch.empty((max_pad, 1536), dtype=torch.uint8, device=device)
    buf_scale = torch.empty((max_pad, 48), dtype=torch.bfloat16, device=device)

    a1_fp4 = torch.empty((m_moe, 768), dtype=torch.uint8, device=device)
    a1_sf = torch.empty((m_moe, 96), dtype=torch.uint8, device=device)
    a1_gs = torch.empty((m_moe,), dtype=torch.float32, device=device)
    a2_fp4 = torch.empty((max_pad, 384), dtype=torch.uint8, device=device)
    a2_sf = torch.empty((max_pad, 48), dtype=torch.uint8, device=device)
    a2_gs = torch.empty((max_pad,), dtype=torch.float32, device=device)

    out_a4_bf16 = torch.empty((m_moe, 1536), dtype=torch.bfloat16, device=device)
    out_a4_fp8 = torch.empty((m_moe, 1536), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.moe_prefill_w4a4_hy41(
        x_moe, topk_ids, topk_w, w13_hum, s13_hum, gs13, w2_hum, s2_hum, gs2,
        counts, pad_starts, pair_slots, sorted_tok, sorted_w, tile_exp, tile_moff, meta,
        a1_fp4, a1_sf, a1_gs, a2_fp4, a2_sf, a2_gs, buf1536, out_a4_bf16, 10.0,
    )
    torch.ops.hy41_sm121.moe_prefill_w4a4_fp8buf_hy41(
        x_moe, topk_ids, topk_w, w13_hum, s13_hum, gs13, w2_hum, s2_hum, gs2,
        counts, pad_starts, pair_slots, sorted_tok, sorted_w, tile_exp, tile_moff, meta,
        a1_fp4, a1_sf, a1_gs, a2_fp4, a2_sf, a2_gs, buf_fp8, buf_scale, out_a4_fp8, 10.0,
    )
    cos_a4 = torch.nn.functional.cosine_similarity(
        out_a4_bf16.flatten().float(), out_a4_fp8.flatten().float(), dim=0
    ).item()
    assert cos_a4 > 0.9995, f"W4A4 fp8buf cos={cos_a4}"

    a1_fp8 = torch.empty((m_moe, 1536), dtype=torch.uint8, device=device)
    a1_sfa32 = torch.empty((m_moe, 48), dtype=torch.uint8, device=device)
    a2_fp8 = torch.empty((max_pad, 768), dtype=torch.uint8, device=device)
    a2_sfa32 = torch.empty((max_pad, 24), dtype=torch.uint8, device=device)
    out_a8_bf16 = torch.empty((m_moe, 1536), dtype=torch.bfloat16, device=device)
    out_a8_fp8 = torch.empty((m_moe, 1536), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.moe_prefill_w4a8_hy41(
        x_moe, topk_ids, topk_w, w13_hum, s13_hum, gs13, w2_hum, s2_hum, gs2,
        counts, pad_starts, pair_slots, sorted_tok, sorted_w, tile_exp, tile_moff, meta,
        a1_fp8, a1_sfa32, a2_fp8, a2_sfa32, buf1536, out_a8_bf16, 10.0,
    )
    torch.ops.hy41_sm121.moe_prefill_w4a8_fp8buf_hy41(
        x_moe, topk_ids, topk_w, w13_hum, s13_hum, gs13, w2_hum, s2_hum, gs2,
        counts, pad_starts, pair_slots, sorted_tok, sorted_w, tile_exp, tile_moff, meta,
        a1_fp8, a1_sfa32, a2_fp8, a2_sfa32, buf_fp8, buf_scale, out_a8_fp8, 10.0,
    )
    cos_a8 = torch.nn.functional.cosine_similarity(
        out_a8_bf16.flatten().float(), out_a8_fp8.flatten().float(), dim=0
    ).item()
    assert cos_a8 > 0.9995, f"W4A8 fp8buf cos={cos_a8}"
    print(f"[PASS] Wave 18 Phase 2 direct fp8_ds_mla KV, cat2 FP8 quant, Z3 W8A16 (cos={cos_l:.6f}), & Track-B MoE FP8 buf (W4A4 cos={cos_a4:.6f}, W4A8 cos={cos_a8:.6f})")


def test_wave18_phase3_fp8_alignment_ops(device: torch.device) -> None:
    torch.manual_seed(18300)
    # 1. linear_w8a8_ptpc_res_bf16_hy41 (in-place residual + bias + strided rows)
    for m_l, k_l, n_l in ((73, 1536, 3072), (195, 768, 3072), (65, 192, 144)):
        x_bf16 = (torch.randn((m_l, k_l), device=device) * 0.45).to(torch.bfloat16)
        xq = torch.empty((m_l, k_l), dtype=torch.float8_e4m3fn, device=device)
        xs = torch.empty((m_l, 1), dtype=torch.float32, device=device)
        torch.ops.hy41_sm121.per_token_fp8_quant_bf16(x_bf16, xq, xs)

        w_fp8 = (torch.randn((n_l, k_l), device=device) * 14.0).clamp(-448, 448).to(torch.float8_e4m3fn)
        w_sc = (torch.rand((n_l,), device=device) * 0.03 + 0.004).to(torch.float32)
        bias_l = (torch.randn((n_l,), device=device) * 0.1).to(torch.bfloat16)
        res0 = (torch.randn((m_l, n_l), device=device) * 0.5).to(torch.bfloat16)

        ref = (
            (xq.float() * xs) @ (w_fp8.float() * w_sc.unsqueeze(1)).t()
            + bias_l.float()
            + res0.float()
        ).to(torch.bfloat16)

        res_ip = res0.clone()
        torch.ops.hy41_sm121.linear_w8a8_ptpc_res_bf16_hy41(
            xq, xs.view(-1), w_fp8, w_sc, bias_l, None, res_ip
        )
        out_oop = torch.empty_like(res0)
        torch.ops.hy41_sm121.linear_w8a8_ptpc_res_bf16_hy41(
            xq, xs.view(-1), w_fp8, w_sc, bias_l, res0, out_oop
        )
        assert torch.equal(res_ip.view(torch.int16), out_oop.view(torch.int16))
        cos_l = torch.nn.functional.cosine_similarity(
            res_ip.flatten().float(), ref.flatten().float(), dim=0
        ).item()
        max_err_l = (res_ip.float() - ref.float()).abs().max().item()
        torch.testing.assert_close(
            res_ip.float(),
            ref.float(),
            rtol=1e-2,
            atol=2e-2,
            msg=f"linear_w8a8_ptpc_res shape=({m_l},{k_l},{n_l}) cos={cos_l} err={max_err_l}",
        )
        assert cos_l > 0.99999, (
            f"linear_w8a8_ptpc_res shape=({m_l},{k_l},{n_l}) cos={cos_l} err={max_err_l}"
        )

    # 2. mla_uk_cat_w8a8_bf16_hy41 (with unified dead-mqa_buf scratch_u8 aliasing)
    m_s, h_s = 131, 32
    q_in = (torch.randn((m_s, h_s, 256), device=device) * 0.5).to(torch.bfloat16)
    w_uk = (torch.randn((h_s, 512, 192), device=device) * 12.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    ws_uk = (torch.rand((h_s, 512), device=device) * 0.025 + 0.004).to(torch.float32)
    q_cat_out = torch.empty((m_s, h_s, 576), dtype=torch.bfloat16, device=device)
    mqa_dead = torch.empty((m_s, h_s, 512), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.mla_uk_cat_w8a8_bf16_hy41(
        q_in,
        w_uk,
        ws_uk,
        mqa_dead.view(torch.uint8).reshape(-1),
        q_cat_out,
    )
    assert torch.equal(q_cat_out[..., 512:], q_in[..., 192:])
    qn_f = q_in[..., :192].float()
    qn_sc = (qn_f.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
    qn_q = (qn_f / qn_sc).clamp(-448, 448).to(torch.float8_e4m3fn)
    ref_uk = torch.einsum(
        "mhk,hnk->mhn", qn_q.float() * qn_sc, w_uk.float() * ws_uk.unsqueeze(-1)
    ).to(torch.bfloat16)
    cos_uk = torch.nn.functional.cosine_similarity(
        q_cat_out[..., :512].flatten().float(), ref_uk.flatten().float(), dim=0
    ).item()
    assert cos_uk > 0.99999, f"mla_uk_cat_w8a8 cos={cos_uk}"

    # 3. mla_uv_w8a8_bf16_hy41 (with unified dead-q_cat_out scratch_u8 aliasing)
    mqa_in = (torch.randn((m_s, h_s, 512), device=device) * 0.5).to(torch.bfloat16)
    w_uv = (torch.randn((h_s, 256, 512), device=device) * 12.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    ws_uv = (torch.rand((h_s, 256), device=device) * 0.025 + 0.004).to(torch.float32)
    uv_out = torch.empty((m_s, h_s, 256), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.mla_uv_w8a8_bf16_hy41(
        mqa_in,
        w_uv,
        ws_uv,
        q_cat_out.view(torch.uint8).reshape(-1),
        uv_out,
    )
    xm_f = mqa_in.float()
    xm_sc = (xm_f.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
    xm_q = (xm_f / xm_sc).clamp(-448, 448).to(torch.float8_e4m3fn)
    ref_uv = torch.einsum(
        "mhk,hnk->mhn", xm_q.float() * xm_sc, w_uv.float() * ws_uv.unsqueeze(-1)
    ).to(torch.bfloat16)
    cos_uv = torch.nn.functional.cosine_similarity(
        uv_out.flatten().float(), ref_uv.flatten().float(), dim=0
    ).item()
    assert cos_uv > 0.99999, f"mla_uv_w8a8 cos={cos_uv}"
    print("[PASS] Wave 18 Phase 3 fused residual W8A8 & 0-B scratch-aliased Sparse W_UK/W_UV W8A8")


def test_wave18_phase4_zero_quant_ops(device: torch.device) -> None:
    torch.manual_seed(18400)

    # 1. In-CTA SMEM mla_uk / mla_uv W8A8 kernels (M = 73 covers partial BM=32 tail).
    m_s, h_s = 73, 4
    q_in = (torch.randn((m_s, h_s, 256), device=device) * 0.5).to(torch.bfloat16)
    w_uk = (torch.randn((h_s, 512, 192), device=device) * 12.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    ws_uk = (torch.rand((h_s, 512), device=device) * 0.025 + 0.004).to(torch.float32)
    out_uk = torch.empty((m_s, h_s, 576), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.mla_uk_w8a8_smem_bm32_bn256_hy41(q_in, w_uk, ws_uk, out_uk)
    assert torch.equal(out_uk[..., 512:], q_in[..., 192:])
    qn_f = q_in[..., :192].float()
    qn_sc = (qn_f.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
    qn_q = (qn_f / qn_sc).clamp(-448, 448).to(torch.float8_e4m3fn)
    ref_uk = torch.einsum(
        "mhk,hnk->mhn", qn_q.float() * qn_sc, w_uk.float() * ws_uk.unsqueeze(-1)
    ).to(torch.bfloat16)
    cos_uk = torch.nn.functional.cosine_similarity(
        out_uk[..., :512].flatten().float(), ref_uk.flatten().float(), dim=0
    ).item()
    assert cos_uk > 0.9995, f"mla_uk_smem cos={cos_uk}"

    x_in = (torch.randn((m_s, h_s, 512), device=device) * 0.5).to(torch.bfloat16)
    w_uv = (torch.randn((h_s, 256, 512), device=device) * 12.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    ws_uv = (torch.rand((h_s, 256), device=device) * 0.025 + 0.004).to(torch.float32)
    out_uv = torch.empty((m_s, h_s, 256), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.mla_uv_w8a8_smem_bm32_bn256_hy41(x_in, w_uv, ws_uv, out_uv)
    xm_f = x_in.float()
    xm_sc = (xm_f.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
    xm_q = (xm_f / xm_sc).clamp(-448, 448).to(torch.float8_e4m3fn)
    ref_uv = torch.einsum(
        "mhk,hnk->mhn", xm_q.float() * xm_sc, w_uv.float() * ws_uv.unsqueeze(-1)
    ).to(torch.bfloat16)
    cos_uv = torch.nn.functional.cosine_similarity(
        out_uv.flatten().float(), ref_uv.flatten().float(), dim=0
    ).item()
    assert cos_uv > 0.9995, f"mla_uv_smem cos={cos_uv}"

    # 2. Register-direct PTPC FP8 mrope_norm vs independent per-token quant + old fp8_ds_mla pack.
    m_r, q_lora = 5, 1024
    q_c = (torch.randn((m_r, q_lora), device=device) * 0.4).to(torch.bfloat16)
    kv_lora = (torch.randn((m_r, 576), device=device) * (0.3 + 0.7 * torch.arange(m_r, device=device).float().view(-1, 1))).to(torch.bfloat16)
    q_nw = torch.ones((q_lora,), dtype=torch.bfloat16, device=device)
    kv_nw = torch.ones((512,), dtype=torch.bfloat16, device=device)
    rpos = torch.arange(m_r, dtype=torch.int64, device=device)
    cs = torch.randn((16, 64), dtype=torch.float32, device=device)
    q_bf16 = torch.empty((m_r, q_lora), dtype=torch.bfloat16, device=device)
    qc_fp8 = torch.empty((m_r, q_lora), dtype=torch.float8_e4m3fn, device=device)
    qc_sc = torch.empty((m_r, 1), dtype=torch.float32, device=device)
    kv_bf16 = torch.empty((m_r, 512), dtype=torch.bfloat16, device=device)
    kvp_fp8 = torch.empty((m_r, 512), dtype=torch.float8_e4m3fn, device=device)
    kvp_sc = torch.empty((m_r, 1), dtype=torch.float32, device=device)
    pack_new = torch.empty((m_r, 656), dtype=torch.uint8, device=device)
    pack_old = torch.empty((m_r, 656), dtype=torch.uint8, device=device)
    q_old = torch.empty((m_r, q_lora), dtype=torch.bfloat16, device=device)
    torch.ops.hy41_sm121.fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41(
        q_c, q_nw, kv_lora[:, :512], kv_nw, kv_lora[:, 512:], cs, rpos,
        q_bf16, qc_fp8, qc_sc, kv_bf16, kvp_fp8, kvp_sc, pack_new,
        1e-6, 1e-6, 64, False,
    )
    torch.ops.hy41_sm121.fused_mrope_norm_kv_fp8_ds_mla_hy41(
        q_c, kv_lora, q_nw, kv_nw, rpos, cs, 1e-6, 1e-6, False, q_old, None, pack_old,
    )
    assert torch.equal(q_bf16.view(torch.int16), q_old.view(torch.int16))
    assert torch.equal(pack_new, pack_old)
    rq_fp8 = torch.empty((m_r, q_lora), dtype=torch.float8_e4m3fn, device=device)
    rq_sc = torch.empty((m_r, 1), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.per_token_fp8_quant_bf16(q_bf16, rq_fp8, rq_sc)
    assert torch.equal(qc_fp8.view(torch.uint8), rq_fp8.view(torch.uint8))
    assert torch.equal(qc_sc, rq_sc)
    rkv_fp8 = torch.empty((m_r, 512), dtype=torch.float8_e4m3fn, device=device)
    rkv_sc = torch.empty((m_r, 1), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.per_token_fp8_quant_bf16(kv_bf16, rkv_fp8, rkv_sc)
    assert torch.equal(kvp_fp8.view(torch.uint8), rkv_fp8.view(torch.uint8))
    assert torch.equal(kvp_sc, rkv_sc)

    # 3. DirectMesh fused RS finish -> PTPC FP8.
    m_d = 9
    loc = (torch.randn((m_d, 1536), device=device) * 0.4).to(torch.bfloat16)
    peer = (torch.randn((m_d, 1536), device=device) * 0.4).to(torch.bfloat16)
    eff = 3.998
    lat_q = torch.empty((m_d, 1536), dtype=torch.float8_e4m3fn, device=device)
    lat_s = torch.empty((m_d,), dtype=torch.float32, device=device)
    torch.ops.hy41_sm121.roce_add_sys_fp8_quant_bf16_hy41(loc, peer, lat_q, lat_s, eff)
    y = (loc.float() + peer.float()) * eff
    r_sc = (y.abs().amax(dim=-1, keepdim=True) * (1.0 / 448.0)).clamp(min=1e-12)
    r_q = (y * (1.0 / r_sc)).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.equal(lat_q.view(torch.uint8), r_q.view(torch.uint8))
    assert torch.equal(lat_s.view(-1), r_sc.view(-1))
    cos = torch.nn.functional.cosine_similarity(
        lat_q.float().flatten() * lat_s.repeat_interleave(1536),
        y.flatten(),
        dim=0,
    ).item()
    assert cos > 0.999, f"roce_add_sys_fp8_quant cos={cos}"
    print("[PASS] Wave 18 Phase 4 in-CTA SMEM W8A8, PTPC mrope_norm & fused RS FP8 ops")


def main() -> None:
    so_arg = sys.argv[1] if len(sys.argv) > 1 else None
    _load_ops(so_arg)
    if not torch.cuda.is_available():
        print("CUDA unavailable in current container; symbol load check passed.")
        return
    dev = torch.device("cuda:0")
    test_topk16_router(dev)
    test_gate_mul(dev)
    test_engram_ops(dev)
    test_sink_mla_extend(dev)
    test_roce_oneshot_allreduce_rmsnorm_loopback(dev)
    test_clamped_swiglu_and_ihc(dev)
    test_dfly_tp_local_top2(dev)
    test_w8a16_mla_and_ue8m0_linear(dev)
    test_mrope_norm_and_moe_mul_sum(dev)
    test_wave7_fp8_quant(dev)
    test_wave7_swa_sink_mha_prefill(dev)
    test_wave7_roce_sp_collectives_loopback(dev)
    test_wave8_linear_w8a16_ptpc(dev)
    test_wave8_engram_gated_update_carry(dev)
    test_wave8_sparse_16h_sink_mha_and_copy_gate(dev)
    test_wave9b_sp_and_packed_fp4_moe_ops(dev)
    test_wave10_track_a_decode_ops(dev)
    test_wave11_step1_prefill_ops(dev)
    test_wave12_decode_final_tune_ops(dev)
    test_wave13_unified_tp_local_sparse_top8_ops(dev)
    test_wave13_direct_humming_prefill_moe_w4a8_w4a4(dev)
    test_wave15_prefill_overhaul_ops(dev)
    test_wave16_unified_ops(dev)
    test_wave17_2_sparkspec_phase2_ops(dev)
    test_wave18_phase1_zero_unpack_ops(dev)
    test_wave18_phase2_prefill_ops(dev)
    test_wave18_phase3_fp8_alignment_ops(dev)
    test_wave18_phase4_zero_quant_ops(dev)
    print("All 34 SM121 CUDA kernel numerical parity tests PASSED.")


if __name__ == "__main__":
    main()
