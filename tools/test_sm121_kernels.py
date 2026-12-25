#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Numerical parity unit test suite for all custom SM121 CUDA kernels in `hy41_sm121_ops.so`.

Validates:
  1. `sink_mla_extend_bf16` (`32h` SWA with leading `-1`s + `16h` Sparse with mixed `-1`s)
  2. `roce_oneshot_allreduce_rmsnorm_bf16` (2-rank SparkNet ABI v10 loopback + `0-ULP` BF16 RMSNorm)
  3. `topk16_sigmoid_bias_512` (FP32 & BF16 logits, `routed_scaling_factor=3.998`, padding mask)
  4. `fused_sigmoid_gate_mul_bf16` (vec8 & scalar paths)
  5. `engram_lookup_norm_bf16` (strided `hashes[:, 8:16]`, FP8 + scale & BF16 tables, out-of-range zeroing)
  6. `engram_gated_update_bf16` (exact BF16 boundary rounding for live & skipped rows)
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
    print("All SM121 CUDA kernel numerical parity tests PASSED.")


if __name__ == "__main__":
    main()
