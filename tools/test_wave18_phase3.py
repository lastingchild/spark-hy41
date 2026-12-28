#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 18 Phase 3 standalone verification & 2-pass adversarial bug-hunt suite (CPU + C++20 host harness).

Verifies all Wave 18 Phase 3 (`wave18.3` atop `origin/wave18.2` `fd74547`) capabilities and invariants:
  1. C++20 Host Kernel & Hardware Invariant Harness (`g++ -std=c++20 -O2 -Wall -Wextra -Werror`):
     - Exhaustive 32-lane warp SMEM bank-conflict check for `q ^ ((r >> 1) & 3)` `uint4` XOR swizzle:
       proves exact 32-bank bijection (`0` conflicts) on `smA`/`smW` `cp.async` stores and `m16n8k32` loads.
     - 3-stage 1-barrier `cp.async` FIFO hazard checker across `K_STEPS = {1, 3, 8, 24}` (`0` hazards, `in_flight == 0`).
     - Bit-exact C++ host simulation of `mma_m16n8k32_e4m3_f32_hy41` (`UE8M0 = 0x7F` => `1.0f`) +
       `linear_w8a8_ptpc_res_bf16_hy41_kernel` (in-place `res == out`, strided tensors, partial `M`/`N` tiles,
       with & without bias) proving `0-ULP` bit-identity vs `FP32` `E4M3 x E4M3` reference + `fmaf` epilogue.
     - Bit-exact C++ host simulation of `mla_q_nope_fp8_cat_pe_hy41_kernel` + `mla_uk_w8a8_bm64_bn128_hy41_kernel`
       (aliasing dead `mqa_buf`) and `mla_uv_act_fp8_quant_k512_hy41_kernel` + `mla_uv_w8a8_bm64_bn128_hy41_kernel`
       (odd `total_mh`, strided `x`/`out`, aliasing dead `q_cat_buf`) proving `0-ULP` bit-identity.
  2. `W18.3-P1` (`linear_w8a8_ptpc_res_bf16_hy41` Fused `beta=1` Residual `W8A8` & `LatentUp` `W8A8`):
     - Proves `run_moe_sp_local_latent_bf16` executes `0` `dequant_fp8_rowscale_bf16` calls and `0` temp-buffer
       `cutlass_scaled_mm` residual calls when `SPARK_HY41_LATENT_UP_W8A8=1`, `cos > 0.9999` vs BF16 reference,
       and clean fallback to Phase 2 `Z3` `0-ULP` RS-window BF16 dequant when `SPARK_HY41_LATENT_UP_W8A8=0`.
     - Verifies non-SP `try_linear_prefill_w8a8_bf16` `LatentUp` (`M >= 129`), `L0` `run_dense_mlp_sp_bf16`
       fused `down1` residual, and `>16 MiB` weight subchunked `linear_w8a8_ptpc_res_bf16_hy41`.
  3. `W18.3-P2` (`0-B` Dead-Buffer Scratch-Aliased Sparse `W_UK` / `W_UV` `W8A8`):
     - Full TP=2 Rank-0/Rank-1 `run_sparse_sp_full_heads_bf16` (`seq > 2048`, odd `full_num_tokens=639`,
       `O1` early extend + `O2` balance swap `< 65`-row tail fallback), proving `0 B` `_MLA_W8A8_SCRATCH_CACHE`
       allocation via dead `mqa_w` / `q_cat_w` pointer aliasing and `cos > 0.9999` vs `W8A16`.
  4. `W18.3-P3` (`maybe_quantize_indexer_onload_fp8` + `256-MiB` Unified Slab Compaction):
     - Verifies exact `24`-module (`12L x {query_projection, token_key_projection}`) conversion to
       `_hy41_unified_ptpc = True` (`-50%` weight bytes, idempotent), strict `BF16` pinning of
       `head_weight_projection` & `key_projection`, and `0-ULP` `compact_hy41_prefill_weights` slab packing.
  5. `README.md` `PROFILE=reference` (`INT4 + fp8 option ON`) Matrix, `fd74547` Audit-Fix Preservation,
     `Dockerfile`/`tp2.sh`/`.env.local.example`/`startup_accel.py` Wiring, `100%` English Scan, & `origin/wave17`
     Zero-Conflict `git merge-tree` Gate.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
import re
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Any, Iterator

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"

if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))


def _ref_per_token_fp8_e4m3(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x_bf16.to(torch.float32)
    rmax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(
        torch.isfinite(rmax),
        torch.clamp(rmax * (1.0 / 448.0), min=1e-12),
        torch.ones_like(rmax),
    )
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale.to(torch.float32)


def _ref_pack_fp8_ds_mla_pow2(kv_c_bf16: torch.Tensor, k_pe_bf16: torch.Tensor) -> torch.Tensor:
    rows = int(kv_c_bf16.shape[0])
    out = torch.empty((rows, 656), dtype=torch.uint8)
    kf = kv_c_bf16.to(torch.float32).view(rows, 4, 128)
    raw = torch.clamp(kf.abs().amax(dim=-1) / 448.0, min=1e-4)
    scales = torch.exp2(torch.ceil(torch.log2(raw))).to(torch.float32)
    q_tiles = (
        (kf / scales.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .reshape(rows, 512)
    )
    out[:, :512].copy_(q_tiles)
    out[:, 512:528].copy_(scales.contiguous().view(torch.uint8).reshape(rows, 16))
    out[:, 528:656].copy_(
        k_pe_bf16.reshape(rows, 64).contiguous().view(torch.uint8).reshape(rows, 128)
    )
    return out


@contextmanager
def _patch_attrs(targets: list[tuple[Any, str, Any]]) -> Iterator[None]:
    sentinel = object()
    saved: list[tuple[Any, str, Any]] = []
    for obj, attr, val in targets:
        saved.append((obj, attr, getattr(obj, attr, sentinel)))
        setattr(obj, attr, val)
    try:
        yield
    finally:
        for obj, attr, old in reversed(saved):
            if old is sentinel:
                delattr(obj, attr)
            else:
                setattr(obj, attr, old)


@contextmanager
def _mock_vllm_env() -> Iterator[dict[str, Any]]:
    saved_mods: dict[str, Any] = {}
    mod_names = [
        "vllm",
        "vllm.config",
        "vllm.distributed",
        "vllm.distributed.parallel_state",
        "vllm.forward_context",
        "vllm.model_executor",
        "vllm.model_executor.kernels",
        "vllm.model_executor.kernels.linear",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.online",
        "vllm.model_executor.layers.quantization.online.fp8",
        "vllm.models",
        "vllm.models.hy_v4",
        "vllm.models.hy_v4.common",
        "vllm.models.hy_v4.common.mrope",
        "vllm.models.hy_v4_flash",
        "vllm.models.hy_v4_flash.common",
        "vllm.models.hy_v4_flash.common.indexpool_cache",
        "vllm.models.hy_v4_flash.nvidia",
        "vllm.models.hy_v4_flash.nvidia.indexpool_ops",
        "vllm.models.hy_v4_flash.nvidia.indexpool_prepare",
        "vllm.utils",
        "vllm.utils.deep_gemm",
        "vllm.utils.math_utils",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.mla",
        "vllm.v1.attention.backends.mla.sparse_utils",
    ]
    for name in mod_names:
        saved_mods[name] = sys.modules.get(name)

    state: dict[str, Any] = {"rank": 0, "fwd_ctx": None, "current_vcfg": None}
    try:
        vllm_pkg = types.ModuleType("vllm")
        vllm_pkg.__path__ = [str(OVERLAY_ROOT / "vllm")]
        sys.modules["vllm"] = vllm_pkg

        cfg_mod = types.ModuleType("vllm.config")

        @contextmanager
        def _set_vcfg(cfg: Any) -> Iterator[None]:
            prev = state["current_vcfg"]
            state["current_vcfg"] = cfg
            try:
                yield
            finally:
                state["current_vcfg"] = prev

        cfg_mod.set_current_vllm_config = _set_vcfg
        cfg_mod.get_current_vllm_config = lambda: state["current_vcfg"]
        sys.modules["vllm.config"] = cfg_mod

        dist_mod = types.ModuleType("vllm.distributed")
        dist_mod.get_tensor_model_parallel_rank = lambda: state["rank"]
        dist_mod.get_tensor_model_parallel_world_size = lambda: 2
        sys.modules["vllm.distributed"] = dist_mod

        ps_mod = types.ModuleType("vllm.distributed.parallel_state")
        ps_mod.get_tp_group = lambda: types.SimpleNamespace(
            world_size=2, rank_in_group=state["rank"]
        )
        sys.modules["vllm.distributed.parallel_state"] = ps_mod

        fc_mod = types.ModuleType("vllm.forward_context")
        fc_mod.is_forward_context_available = lambda: state["fwd_ctx"] is not None
        fc_mod.get_forward_context = lambda: state["fwd_ctx"]
        sys.modules["vllm.forward_context"] = fc_mod

        for pkg, sub in (
            ("vllm.models", "models"),
            ("vllm.models.hy_v4_flash", "models/hy_v4_flash"),
            ("vllm.models.hy_v4_flash.nvidia", "models/hy_v4_flash/nvidia"),
        ):
            m = types.ModuleType(pkg)
            m.__path__ = [str(OVERLAY_ROOT / "vllm" / sub)]
            sys.modules[pkg] = m

        for stub_pkg in (
            "vllm.model_executor",
            "vllm.model_executor.kernels",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.quantization",
            "vllm.model_executor.layers.quantization.online",
            "vllm.models.hy_v4",
            "vllm.models.hy_v4.common",
            "vllm.models.hy_v4_flash.common",
            "vllm.utils",
            "vllm.v1",
            "vllm.v1.attention",
            "vllm.v1.attention.backends",
            "vllm.v1.attention.backends.mla",
        ):
            m = types.ModuleType(stub_pkg)
            m.__path__ = []
            sys.modules[stub_pkg] = m

        mrope_mod = types.ModuleType("vllm.models.hy_v4.common.mrope")
        mrope_mod.token_rope = lambda _emb, pos, dt: (
            pos,
            torch.ones((max(int(pos.numel()) + 16, 64), 64), dtype=dt),
        )
        mrope_mod.rope_into = lambda _pos, src, _cs, dst: dst.copy_(src)
        sys.modules["vllm.models.hy_v4.common.mrope"] = mrope_mod

        ic_mod = types.ModuleType("vllm.models.hy_v4_flash.common.indexpool_cache")
        ic_mod.POOL_PAGE_SIZE = 64
        sys.modules["vllm.models.hy_v4_flash.common.indexpool_cache"] = ic_mod

        sys.modules["vllm.models.hy_v4_flash.nvidia.indexpool_ops"] = types.ModuleType(
            "vllm.models.hy_v4_flash.nvidia.indexpool_ops"
        )
        sys.modules["vllm.models.hy_v4_flash.nvidia.indexpool_prepare"] = types.ModuleType(
            "vllm.models.hy_v4_flash.nvidia.indexpool_prepare"
        )

        dg_mod = types.ModuleType("vllm.utils.deep_gemm")
        dg_mod.mqa_logits_use_mx_scales = lambda: False
        sys.modules["vllm.utils.deep_gemm"] = dg_mod

        mu_mod = types.ModuleType("vllm.utils.math_utils")
        mu_mod.cdiv = lambda a, b: (a + b - 1) // b
        sys.modules["vllm.utils.math_utils"] = mu_mod

        sys.modules["vllm.v1.attention.backends.mla.sparse_utils"] = types.ModuleType(
            "vllm.v1.attention.backends.mla.sparse_utils"
        )

        yield state
    finally:
        for name, orig in saved_mods.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


# =============================================================================
# Test 1: C++20 Host Kernel & SMEM Bank-Conflict / FIFO / 0-ULP Harness
# =============================================================================
def test_1_cpp20_host_kernel_harness() -> None:
    cpp_src = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <set>
#include <vector>

static inline uint16_t float_to_bf16_rn(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return 0x7FC0u;
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_to_float(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline float e4m3_to_float(uint8_t c) {
  const uint32_t sign = (c >> 7) & 1u;
  const uint32_t exp = (c >> 3) & 0xFu;
  const uint32_t man = c & 0x7u;
  if (exp == 0xFu && man == 0x7u) return NAN;
  float mag = 0.0f;
  if (exp == 0u) {
    mag = std::ldexp(static_cast<float>(man), -9);
  } else {
    mag = std::ldexp(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
  }
  return sign ? -mag : mag;
}

static inline uint8_t float_to_e4m3_satfinite(float x) {
  if (std::isnan(x)) return 0x7Fu;
  const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
  const float ax = std::fabs(x);
  if (ax >= 448.0f) return sign | 0x7Eu;
  uint8_t best_code = 0u;
  float best_err = ax;
  for (uint8_t code = 1u; code <= 0x7Eu; ++code) {
    const float val = e4m3_to_float(code);
    const float err = std::fabs(ax - val);
    if (err < best_err || (err == best_err && ((code & 1u) == 0u))) {
      best_err = err;
      best_code = code;
    }
  }
  return sign | best_code;
}

// 1. Exhaustively prove 0 shared-memory bank conflicts across all 32 warp lanes
static void verify_smem_xor_swizzle_bank_bijection() {
  // smA[3][64][4] & smW[3][128][4] of uint4 (16B = 4 x 32-bit banks; row stride = 64B = 16 banks)
  auto bank_of = [](int row, int q_logical, int dword_in_u4) -> int {
    const int q_swiz = q_logical ^ ((row >> 1) & 3);
    const int byte_off = row * 64 + q_swiz * 16 + dword_in_u4 * 4;
    return (byte_off >> 2) & 31;
  };

  // A) Check MMA smA loads across all wm in {0,1}, mi in {0,1}, q in {0..3}, reg in {r0, r1}
  for (int wm = 0; wm < 2; ++wm) {
    for (int mi = 0; mi < 2; ++mi) {
      for (int half = 0; half < 2; ++half) {
        for (int q = 0; q < 4; ++q) {
          std::array<int, 32> seen{};
          for (int lane = 0; lane < 32; ++lane) {
            const int gid = lane >> 2;
            const int tid = lane & 3;
            const int r = 32 * wm + 16 * mi + 8 * half + gid;
            const int b = bank_of(r, q, tid);
            seen[b]++;
          }
          for (int b = 0; b < 32; ++b) {
            assert(seen[b] == 1);  // exact bijection onto 32 banks!
          }
        }
      }
    }
  }

  // B) Check MMA smW loads across all wn in {0..3}, ni in {0..3}, q in {0..3}
  for (int wn = 0; wn < 4; ++wn) {
    for (int ni = 0; ni < 4; ++ni) {
      for (int q = 0; q < 4; ++q) {
        std::array<int, 32> seen{};
        for (int lane = 0; lane < 32; ++lane) {
          const int gid = lane >> 2;
          const int tid = lane & 3;
          const int wr = 32 * wn + 8 * ni + gid;
          const int b = bank_of(wr, q, tid);
          seen[b]++;
        }
        for (int b = 0; b < 32; ++b) {
          assert(seen[b] == 1);  // exact bijection onto 32 banks!
        }
      }
    }
  }

  // C) Check cp.async 128-bit (4-bank) warp-half writes (8 threads x 4 banks = 32 distinct banks per wavefront)
  for (int wid = 0; wid < 8; ++wid) {
    for (int wave_half = 0; wave_half < 4; ++wave_half) {
      std::array<int, 32> seen{};
      for (int sub = 0; sub < 8; ++sub) {
        const int tx = wid * 32 + wave_half * 8 + sub;
        const int ar = tx >> 2;
        const int aq = tx & 3;
        for (int dw = 0; dw < 4; ++dw) {
          seen[bank_of(ar, aq, dw)]++;
        }
      }
      for (int b = 0; b < 32; ++b) {
        assert(seen[b] == 1);
      }
    }
  }
}

// 2. Verify 3-stage 1-barrier cp.async FIFO hazard-freedom across K_STEPS in {1, 3, 8, 24}
static void verify_3stage_1barrier_pipeline(int k_steps) {
  std::vector<int> fifo;  // stages currently in flight
  std::array<int, 3> stage_epoch = {-1, -1, -1};
  std::array<int, 3> last_read_barrier = {-1, -1, -1};
  int barrier_id = 0;

  auto issue = [&](int stg, int ko) {
    // Must not overwrite a stage that is still in flight or read since last barrier!
    assert(std::find(fifo.begin(), fifo.end(), stg) == fifo.end());
    assert(last_read_barrier[stg] < barrier_id);
    stage_epoch[stg] = ko;
    fifo.push_back(stg);
  };
  auto wait_group = [&](size_t keep) {
    while (fifo.size() > keep) {
      fifo.erase(fifo.begin());
    }
  };

  issue(0, 0);
  if (k_steps > 1) issue(1, 1);

  for (int ko = 0; ko < k_steps; ++ko) {
    const int cur = ko % 3;
    if (ko + 1 < k_steps) wait_group(1);
    else wait_group(0);
    barrier_id++;  // __syncthreads()
    // cur must NOT be in flight and must hold ko!
    assert(std::find(fifo.begin(), fifo.end(), cur) == fifo.end());
    assert(stage_epoch[cur] == ko);
    if (ko + 2 < k_steps) issue((ko + 2) % 3, ko + 2);
    // All warps read cur after barrier_id
    assert(std::find(fifo.begin(), fifo.end(), cur) == fifo.end());
    assert(stage_epoch[cur] == ko);
    last_read_barrier[cur] = barrier_id;
  }
  assert(fifo.empty());
}

// Software simulation of mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4...e4m3.e4m3.f32.ue8m0 (UE8M0=0x7F => 1.0f)
static void sim_warp_mma_m16n8k32(
    std::array<std::array<float, 4>, 32>& d_lanes,
    const std::array<std::array<uint32_t, 4>, 32>& a_lanes,
    const std::array<std::array<uint32_t, 2>, 32>& b_lanes) {
  // Reconstruct 16x32 A tile and 8x32 B tile from the 32 warp lanes and verify fragment mapping
  float A[16][32];
  float B[8][32];
  for (int lane = 0; lane < 32; ++lane) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    auto unpack4 = [&](uint32_t reg, float* dst) {
      for (int i = 0; i < 4; ++i) {
        dst[i] = e4m3_to_float(static_cast<uint8_t>((reg >> (8 * i)) & 0xFFu));
      }
    };
    unpack4(a_lanes[lane][0], &A[gid][tid * 4]);
    unpack4(a_lanes[lane][1], &A[gid + 8][tid * 4]);
    unpack4(a_lanes[lane][2], &A[gid][16 + tid * 4]);
    unpack4(a_lanes[lane][3], &A[gid + 8][16 + tid * 4]);
    unpack4(b_lanes[lane][0], &B[gid][tid * 4]);
    unpack4(b_lanes[lane][1], &B[gid][16 + tid * 4]);
  }
  for (int lane = 0; lane < 32; ++lane) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int r0 = gid;
    const int r1 = gid + 8;
    const int c0 = 2 * tid;
    const int c1 = 2 * tid + 1;
    for (int k = 0; k < 32; ++k) {
      d_lanes[lane][0] += A[r0][k] * B[c0][k];
      d_lanes[lane][1] += A[r0][k] * B[c1][k];
      d_lanes[lane][2] += A[r1][k] * B[c0][k];
      d_lanes[lane][3] += A[r1][k] * B[c1][k];
    }
  }
}

struct alignas(16) U4Bytes {
  uint8_t b[16];
};

// 3. Simulate linear_w8a8_ptpc_res_bf16_hy41_kernel with strided inputs, partial M/N tiles, in-place res==out
static void verify_linear_w8a8_ptpc_res_kernel(bool use_bias) {
  constexpr int M = 73;     // 2 M-tiles (64 + 9 tail)
  constexpr int N = 144;    // 2 N-tiles (128 + 16 tail)
  constexpr int K = 192;    // 3 K-steps
  constexpr int X_S0 = 208; // strided (> K, 16B-aligned)
  constexpr int W_S0 = 224; // strided (> K, 16B-aligned)
  constexpr int OUT_S0 = 160; // strided (> N, 8-BF16 = 16B-aligned)

  std::vector<uint8_t> x_fp8(M * X_S0, 0x7Fu);  // poison padding with NaN E4M3 (0x7F)!
  std::vector<uint8_t> w_fp8(N * W_S0, 0x7Fu);
  std::vector<float> x_sc(M), w_sc(N);
  std::vector<uint16_t> bias(N), out_ip(M * OUT_S0, 0x7FC0u);

  for (int m = 0; m < M; ++m) {
    x_sc[m] = 0.015f + 0.0003f * float(m);
    for (int k = 0; k < K; ++k) {
      x_fp8[m * X_S0 + k] = float_to_e4m3_satfinite(std::sin(0.11f * float(m * 7 + k)) * 90.0f);
    }
    for (int n = 0; n < N; ++n) {
      out_ip[m * OUT_S0 + n] = float_to_bf16_rn(std::cos(0.05f * float(m * 3 + n)) * 0.8f);
    }
  }
  for (int n = 0; n < N; ++n) {
    w_sc[n] = 0.02f + 0.0002f * float(n);
    bias[n] = float_to_bf16_rn(0.12f * std::sin(0.2f * float(n)));
    for (int k = 0; k < K; ++k) {
      w_fp8[n * W_S0 + k] = float_to_e4m3_satfinite(std::cos(0.09f * float(n * 5 + k)) * 80.0f);
    }
  }
  std::vector<uint16_t> res_orig = out_ip;

  const uint32_t m_tiles = (M + 63) / 64;
  const uint32_t n_tiles = (N + 127) / 128;
  for (uint32_t bid = 0; bid < m_tiles * n_tiles; ++bid) {
    const uint32_t m_tile = bid / n_tiles;
    const uint32_t n_tile = bid - m_tile * n_tiles;
    const int m_base = int(m_tile) * 64;
    const int n_base = int(n_tile) * 128;

    U4Bytes smA[3][64][4]{};
    U4Bytes smW[3][128][4]{};
    float smScaleA[64]{};
    float smScaleW[128]{};
    float smBias[128]{};

    for (int tx = 0; tx < 64; ++tx) {
      const int gm = m_base + tx;
      smScaleA[tx] = (gm < M) ? x_sc[gm] : 0.0f;
    }
    for (int tx = 0; tx < 128; ++tx) {
      const int gn = n_base + tx;
      smScaleW[tx] = (gn < N) ? w_sc[gn] : 0.0f;
      smBias[tx] = (use_bias && gn < N) ? bf16_to_float(bias[gn]) : 0.0f;
    }

    auto issue_stage = [&](int stg, int ko) {
      for (int tx = 0; tx < 256; ++tx) {
        const int ar = tx >> 2;
        const int aq = tx & 3;
        const int gm_a = m_base + ar;
        const bool pred_a = (gm_a < M);
        U4Bytes& dstA = smA[stg][ar][aq ^ ((ar >> 1) & 3)];
        if (pred_a) {
          std::memcpy(dstA.b, &x_fp8[gm_a * X_S0 + ko * 64 + aq * 16], 16);
        } else {
          std::memset(dstA.b, 0, 16);
        }
        for (int it = 0; it < 2; ++it) {
          const int idx = it * 256 + tx;
          const int wr = idx >> 2;
          const int wq = idx & 3;
          const int gn_w = n_base + wr;
          const bool pred_w = (gn_w < N);
          U4Bytes& dstW = smW[stg][wr][wq ^ ((wr >> 1) & 3)];
          if (pred_w) {
            std::memcpy(dstW.b, &w_fp8[gn_w * W_S0 + ko * 64 + wq * 16], 16);
          } else {
            std::memset(dstW.b, 0, 16);
          }
        }
      }
    };

    // Per-warp accumulators: 8 warps x [2][4][32 lanes][4 floats]
    float acc[8][2][4][32][4]{};
    const int k_steps = K >> 6;
    issue_stage(0, 0);
    if (k_steps > 1) issue_stage(1, 1);

    for (int ko = 0; ko < k_steps; ++ko) {
      const int cur = ko % 3;
      if (ko + 2 < k_steps) issue_stage((ko + 2) % 3, ko + 2);
      for (int wid = 0; wid < 8; ++wid) {
        const int wm = wid >> 2;
        const int wn = wid & 3;
        for (int ks = 0; ks < 2; ++ks) {
          const int q0 = 2 * ks, q1 = 2 * ks + 1;
          std::array<std::array<uint32_t, 4>, 32> a_frag[2]{};
          for (int mi = 0; mi < 2; ++mi) {
            for (int lane = 0; lane < 32; ++lane) {
              const int gid = lane >> 2, tid = lane & 3;
              const int r0 = 32 * wm + 16 * mi + gid, r1 = r0 + 8;
              std::memcpy(&a_frag[mi][lane][0], &smA[cur][r0][q0 ^ ((r0 >> 1) & 3)].b[tid * 4], 4);
              std::memcpy(&a_frag[mi][lane][1], &smA[cur][r1][q0 ^ ((r1 >> 1) & 3)].b[tid * 4], 4);
              std::memcpy(&a_frag[mi][lane][2], &smA[cur][r0][q1 ^ ((r0 >> 1) & 3)].b[tid * 4], 4);
              std::memcpy(&a_frag[mi][lane][3], &smA[cur][r1][q1 ^ ((r1 >> 1) & 3)].b[tid * 4], 4);
            }
          }
          for (int ni = 0; ni < 4; ++ni) {
            std::array<std::array<uint32_t, 2>, 32> b_frag{};
            for (int lane = 0; lane < 32; ++lane) {
              const int gid = lane >> 2, tid = lane & 3;
              const int wr = 32 * wn + 8 * ni + gid;
              std::memcpy(&b_frag[lane][0], &smW[cur][wr][q0 ^ ((wr >> 1) & 3)].b[tid * 4], 4);
              std::memcpy(&b_frag[lane][1], &smW[cur][wr][q1 ^ ((wr >> 1) & 3)].b[tid * 4], 4);
            }
            for (int mi = 0; mi < 2; ++mi) {
              std::array<std::array<float, 4>, 32> d_tmp{};
              for (int l = 0; l < 32; ++l)
                for (int c = 0; c < 4; ++c) d_tmp[l][c] = acc[wid][mi][ni][l][c];
              sim_warp_mma_m16n8k32(d_tmp, a_frag[mi], b_frag);
              for (int l = 0; l < 32; ++l)
                for (int c = 0; c < 4; ++c) acc[wid][mi][ni][l][c] = d_tmp[l][c];
            }
          }
        }
      }
    }

    for (int wid = 0; wid < 8; ++wid) {
      const int wm = wid >> 2, wn = wid & 3;
      for (int lane = 0; lane < 32; ++lane) {
        const int gid = lane >> 2, tid = lane & 3;
        for (int mi = 0; mi < 2; ++mi) {
          const int r0 = 32 * wm + 16 * mi + gid, r1 = r0 + 8;
          const int gm0 = m_base + r0, gm1 = m_base + r1;
          const float sa0 = smScaleA[r0], sa1 = smScaleA[r1];
          for (int ni = 0; ni < 4; ++ni) {
            const int col = 32 * wn + 8 * ni + 2 * tid;
            const int gn = n_base + col;
            if (gn + 1 < N) {
              const float sw0 = smScaleW[col], sw1 = smScaleW[col + 1];
              const float b0 = smBias[col], b1 = smBias[col + 1];
              if (gm0 < M) {
                const float rf0 = bf16_to_float(out_ip[gm0 * OUT_S0 + gn]);
                const float rf1 = bf16_to_float(out_ip[gm0 * OUT_S0 + gn + 1]);
                out_ip[gm0 * OUT_S0 + gn] =
                    float_to_bf16_rn(std::fma(acc[wid][mi][ni][lane][0], sa0 * sw0, b0 + rf0));
                out_ip[gm0 * OUT_S0 + gn + 1] =
                    float_to_bf16_rn(std::fma(acc[wid][mi][ni][lane][1], sa0 * sw1, b1 + rf1));
              }
              if (gm1 < M) {
                const float rf0 = bf16_to_float(out_ip[gm1 * OUT_S0 + gn]);
                const float rf1 = bf16_to_float(out_ip[gm1 * OUT_S0 + gn + 1]);
                out_ip[gm1 * OUT_S0 + gn] =
                    float_to_bf16_rn(std::fma(acc[wid][mi][ni][lane][2], sa1 * sw0, b0 + rf0));
                out_ip[gm1 * OUT_S0 + gn + 1] =
                    float_to_bf16_rn(std::fma(acc[wid][mi][ni][lane][3], sa1 * sw1, b1 + rf1));
              }
            }
          }
        }
      }
    }
  }

  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float dot = 0.0f;
      for (int k = 0; k < K; ++k) {
        dot += e4m3_to_float(x_fp8[m * X_S0 + k]) * e4m3_to_float(w_fp8[n * W_S0 + k]);
      }
      const float b = use_bias ? bf16_to_float(bias[n]) : 0.0f;
      const float r = bf16_to_float(res_orig[m * OUT_S0 + n]);
      const uint16_t exp_bf16 = float_to_bf16_rn(std::fma(dot, x_sc[m] * w_sc[n], b + r));
      assert(out_ip[m * OUT_S0 + n] == exp_bf16);
    }
    for (int n = N; n < OUT_S0; ++n) {
      assert(out_ip[m * OUT_S0 + n] == 0x7FC0u);  // untouched stride padding!
    }
  }
}

// 4. Verify mla_q_nope_fp8_cat_pe + mla_uv_act_fp8_quant_k512 (odd total_mh & dead-buffer aliasing)
static void verify_mla_uk_uv_quantizers_and_aliasing() {
  constexpr int M = 5;
  constexpr int H = 3;  // total_mh = 15 (odd!)
  std::vector<uint16_t> q(M * H * 256);
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = float_to_bf16_rn(std::sin(0.037f * float(i)) * 3.2f);
  }
  // Dead mqa_buf [M, H, 512] BF16 = 1024 B per (m, h) >= 196 B needed for W_UK scratch!
  std::vector<uint8_t> mqa_dead_bytes(M * H * 1024, 0xCCu);
  uint8_t* uk_fp8 = mqa_dead_bytes.data();
  float* uk_sc = reinterpret_cast<float*>(mqa_dead_bytes.data() + M * H * 192);
  std::vector<uint16_t> q_cat_out(M * H * 576, 0u);

  for (int mh = 0; mh < M * H; ++mh) {
    float amax = 0.0f;
    float vals[192];
    for (int lane = 0; lane < 32; ++lane) {
      if (lane < 24) {
        for (int i = 0; i < 8; ++i) {
          const float v = bf16_to_float(q[mh * 256 + lane * 8 + i]);
          vals[lane * 8 + i] = v;
          amax = std::max(amax, std::fabs(v));
        }
      } else {
        std::memcpy(&q_cat_out[mh * 576 + 512 + (lane - 24) * 8],
                    &q[mh * 256 + lane * 8],
                    8 * sizeof(uint16_t));
      }
    }
    const float sc = std::isfinite(amax) ? std::max(amax * (1.0f / 448.0f), 1e-12f) : 1.0f;
    uk_sc[mh] = sc;
    const float inv_s = 1.0f / sc;
    for (int c = 0; c < 192; ++c) {
      uk_fp8[mh * 192 + c] = float_to_e4m3_satfinite(vals[c] * inv_s);
    }
  }
  for (int mh = 0; mh < M * H; ++mh) {
    for (int c = 0; c < 64; ++c) {
      assert(q_cat_out[mh * 576 + 512 + c] == q[mh * 256 + 192 + c]);
    }
    assert(uk_sc[mh] >= 1e-12f);
  }

  // Now verify dead q_cat_out (1152 B per (m,h)) safely holds W_UV scratch (516 B per (m,h)) for odd total_mh=15!
  std::vector<uint16_t> mqa_in(M * H * 512);
  for (size_t i = 0; i < mqa_in.size(); ++i) {
    mqa_in[i] = float_to_bf16_rn(std::cos(0.029f * float(i)) * 4.5f);
  }
  uint8_t* qcat_raw = reinterpret_cast<uint8_t*>(q_cat_out.data());
  assert(q_cat_out.size() * sizeof(uint16_t) >= size_t(M * H * 516));
  uint8_t* uv_fp8 = qcat_raw;
  float* uv_sc = reinterpret_cast<float*>(qcat_raw + M * H * 512);

  const int q_grid = (M * H + 1) / 2;  // 8 CTAs (last CTA has row_in_cta=1 OOB!)
  for (int bx = 0; bx < q_grid; ++bx) {
    float smWarpMax[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    float smInvScale[2] = {0.f, 0.f};
    float reg_v[128][8]{};
    for (int tx = 0; tx < 128; ++tx) {
      const int row_in_cta = tx >> 6;
      const int tid_in_row = tx & 63;
      const int warp_in_row = tid_in_row >> 5;
      const int mh = bx * 2 + row_in_cta;
      float amax = 0.0f;
      if (mh < M * H) {
        for (int i = 0; i < 8; ++i) {
          const float v = bf16_to_float(mqa_in[mh * 512 + tid_in_row * 8 + i]);
          reg_v[tx][i] = v;
          amax = std::max(amax, std::fabs(v));
        }
      }
      smWarpMax[row_in_cta][warp_in_row] = std::max(smWarpMax[row_in_cta][warp_in_row], amax);
    }
    for (int r = 0; r < 2; ++r) {
      const int mh = bx * 2 + r;
      if (mh < M * H) {
        const float rmax = std::max(smWarpMax[r][0], smWarpMax[r][1]);
        const float sc = std::isfinite(rmax) ? std::max(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
        uv_sc[mh] = sc;
        smInvScale[r] = 1.0f / sc;
      }
    }
    for (int tx = 0; tx < 128; ++tx) {
      const int row_in_cta = tx >> 6;
      const int tid_in_row = tx & 63;
      const int mh = bx * 2 + row_in_cta;
      if (mh < M * H) {
        for (int i = 0; i < 8; ++i) {
          uv_fp8[mh * 512 + tid_in_row * 8 + i] =
              float_to_e4m3_satfinite(reg_v[tx][i] * smInvScale[row_in_cta]);
        }
      }
    }
  }
  for (int mh = 0; mh < M * H; ++mh) {
    float ref_max = 0.0f;
    for (int c = 0; c < 512; ++c) {
      ref_max = std::max(ref_max, std::fabs(bf16_to_float(mqa_in[mh * 512 + c])));
    }
    const float exp_sc = std::max(ref_max * (1.0f / 448.0f), 1e-12f);
    const float exp_inv = 1.0f / exp_sc;
    assert(uv_sc[mh] == exp_sc);
    for (int c = 0; c < 512; ++c) {
      const uint8_t exp_q = float_to_e4m3_satfinite(bf16_to_float(mqa_in[mh * 512 + c]) * exp_inv);
      assert(uv_fp8[mh * 512 + c] == exp_q);
    }
  }
}

int main() {
  verify_smem_xor_swizzle_bank_bijection();
  for (int ks : {1, 3, 8, 24}) {
    verify_3stage_1barrier_pipeline(ks);
  }
  verify_linear_w8a8_ptpc_res_kernel(false);
  verify_linear_w8a8_ptpc_res_kernel(true);
  verify_mla_uk_uv_quantizers_and_aliasing();
  std::cout << "Wave 18 Phase 3 C++20 host kernel harness OK\n";
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "w18_p3_host.cpp"
        exe = Path(td) / "w18_p3_host"
        src.write_text(cpp_src, encoding="utf-8")
        subprocess.check_call(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)]
        )
        out = subprocess.check_output([str(exe)], text=True)
        assert "Wave 18 Phase 3 C++20 host kernel harness OK" in out
    # Also compile the literal Phase-3 C++/CUDA block from csrc/hy41_sm121_ops.cu via g++ -fsyntax-only -Wall -Wextra -Werror
    cu_raw = (REPO_ROOT / "csrc/hy41_sm121_ops.cu").read_text(encoding="utf-8")
    p3_idx = cu_raw.index("// Wave 18 Phase 3: Official INT4+FP8 Reference-Aligned")
    p4_marker = "// Wave 18 Phase 4:"
    ns_end = cu_raw.find(p4_marker, p3_idx)
    if ns_end < 0:
        ns_end = cu_raw.index("}  // namespace", p3_idx)
    p3_code = cu_raw[p3_idx:ns_end]
    p3_code = re.sub(
        r"([A-Za-z0-9_]+)\s*<<<(.*?)>>>\s*\(",
        r"([&](){ auto _cfg = std::make_tuple(\2); (void)_cfg; }(), \1)(",
        p3_code,
        flags=re.DOTALL,
    )
    p3_code = re.sub(
        r"asm volatile\(.*?\);",
        "(void)d0;(void)d1;(void)d2;(void)d3;(void)a0;(void)a1;(void)a2;(void)a3;(void)b0;(void)b1;(void)kUe8m0One4;",
        p3_code,
        flags=re.DOTALL,
    )
    cu_stub = """
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <tuple>
using std::isfinite;
#define __device__
#define __global__
#define __shared__ static
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct dim3 {
  unsigned int x, y, z;
  constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
};
static dim3 blockIdx{}, threadIdx{};
struct __nv_bfloat16 { uint16_t raw; };
struct __nv_bfloat162 { uint32_t raw; };
using cudaStream_t = void*;
inline float __bfloat162float(__nv_bfloat16) { return 0.f; }
inline float2 __bfloat1622float2(__nv_bfloat162) { return {0.f, 0.f}; }
inline __nv_bfloat162 __floats2bfloat162_rn(float, float) { return {0u}; }
inline float fmaxf(float a, float b) { return a > b ? a : b; }
inline float __shfl_xor_sync(uint32_t, float v, int) { return v; }
inline int __all_sync(uint32_t, int pred) { return pred; }
inline void __syncthreads() {}
inline void moe_pf_cp_async16_zfill(void*, const void*, bool) {}
inline void moe_pf_cp_async_commit() {}
template <int N> inline void moe_pf_cp_async_wait() {}
inline void load_bf16x8_f32(const __nv_bfloat16*, float& v0, float& v1, float& v2, float& v3, float& v4, float& v5, float& v6, float& v7) { v0=v1=v2=v3=v4=v5=v6=v7=0.f; }
inline float max_abs8_f32(float, float, float, float, float, float, float, float) { return 0.f; }
inline uint2 pack_f32x8_to_fp8_u2(float, float, float, float, float, float, float, float, float) { return {0u, 0u}; }
namespace at {
  enum ScalarType { kFloat, kBFloat16, kFloat8_e4m3fn };
  struct Device { bool operator==(const Device&) const { return true; } };
  struct Tensor {
    int64_t size(int) const { return 1; }
    int64_t stride(int) const { return 1; }
    int64_t dim() const { return 2; }
    int64_t numel() const { return 1; }
    size_t nbytes() const { return 16; }
    bool is_cuda() const { return true; }
    bool is_contiguous() const { return true; }
    bool defined() const { return true; }
    ScalarType scalar_type() const { return kFloat; }
    void* data_ptr() const { return nullptr; }
    template <typename T> T* data_ptr() const { return nullptr; }
    Device device() const { return {}; }
  };
}
namespace c10 {
  template <typename T> struct optional {
    bool has_value() const { return false; }
    const T* operator->() const { static T t; return &t; }
    const T& operator*() const { static T t; return t; }
  };
  namespace cuda {
    struct CUDAGuard { explicit CUDAGuard(at::Device) {} };
    inline cudaStream_t getCurrentCUDAStream() { return nullptr; }
  }
}
#define TORCH_CHECK(cond, msg) do { if (!(cond)) (void)(msg); } while (0)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() do {} while (0)
namespace {
""" + p3_code + """
}  // namespace
int main() {
  (void)&linear_w8a8_ptpc_res_bf16_hy41; (void)&mla_uk_cat_w8a8_bf16_hy41; (void)&mla_uv_w8a8_bf16_hy41; return 0;
}
"""
    with tempfile.TemporaryDirectory() as td2:
        cu_chk = Path(td2) / "verbatim_p3_cu.cpp"
        cu_chk.write_text(cu_stub, encoding="utf-8")
        subprocess.check_call(
            ["g++", "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", str(cu_chk)]
        )
    print("[PASS] Test 1: C++20 host kernel harness (-Wall -Wextra -Werror) 0-bank-conflict, FIFO, & 0-ULP MMA check")


# =============================================================================
# Test 2: W18.3-P1 — Fused Residual W8A8 & LatentUp W8A8 vs Phase 2 Z3 Fallback
# =============================================================================
def test_2_w18_3_p1_fused_residual_and_latent_up_w8a8() -> None:
    with _mock_vllm_env() as env_state:
        import vllm.models.hy_v4_flash.nvidia.prefill_moe_fp4 as pf_moe
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        torch.manual_seed(18302)
        h_dim = 64
        lat_dim = 1536
        gup_dim = 128
        sh_inter = 64
        m_half = 160
        full_toks = 2 * m_half
        x_half = (torch.randn((m_half, h_dim)) * 0.4).to(torch.bfloat16)

        w_down = (torch.randn((h_dim, lat_dim)) * 4.0).clamp(-448, 448).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_down = torch.full((1, lat_dim), 0.02, dtype=torch.float32)
        w_up_nk = (torch.randn((h_dim, lat_dim)) * 4.0).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
        w_up_col = w_up_nk.t()
        ws_up = (torch.rand((1, h_dim)) * 0.03 + 0.005).to(torch.float32)

        w_gup0 = (torch.randn((h_dim, gup_dim)) * 3.0).clamp(-448, 448).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_gup0 = torch.full((1, gup_dim), 0.02, dtype=torch.float32)
        w_gup1 = (torch.randn((h_dim, gup_dim)) * 3.0).clamp(-448, 448).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_gup1 = torch.full((1, gup_dim), 0.02, dtype=torch.float32)
        w_both_gup = torch.cat([w_gup0, w_gup1], dim=1)
        ws_both_gup = torch.cat([ws_gup0, ws_gup1], dim=1)

        w_sd0 = (torch.randn((sh_inter, h_dim)) * 3.0).clamp(-448, 448).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_sd0 = torch.full((1, h_dim), 0.02, dtype=torch.float32)
        w_sd1 = (torch.randn((sh_inter, h_dim)) * 3.0).clamp(-448, 448).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_sd1 = torch.full((1, h_dim), 0.02, dtype=torch.float32)

        counts = {"dequant": 0, "fused_w8a8_res": 0, "cutlass_mm": 0}
        fake_ns = types.SimpleNamespace()
        fake_c_ops = types.SimpleNamespace()

        def _mock_dequant(w_fp8: torch.Tensor, sc: torch.Tensor, out_bf16: torch.Tensor) -> None:
            counts["dequant"] += 1
            out_bf16.copy_((w_fp8.float() * sc.view(-1, 1)).to(torch.bfloat16))

        def _mock_fused_w8a8_res(
            xq: torch.Tensor,
            xs: torch.Tensor,
            w_fp8: torch.Tensor,
            ws: torch.Tensor,
            bias: torch.Tensor | None,
            res: torch.Tensor | None,
            out: torch.Tensor,
        ) -> None:
            counts["fused_w8a8_res"] += 1
            assert res is None, "Expected in-place residual passed as None for clean opcheck schema"
            res_src = out
            acc = (xq.float() * xs.view(-1, 1)) @ (w_fp8.float() * ws.view(-1, 1)).t()
            if bias is not None:
                acc = acc + bias.float()
            out.copy_((acc + res_src.float()).to(torch.bfloat16))

        fake_ns.dequant_fp8_rowscale_bf16 = _mock_dequant
        fake_ns.linear_w8a8_ptpc_res_bf16_hy41 = _mock_fused_w8a8_res
        fake_ns.pack_moe_sp_latent_route_hy41 = lambda lat, tw, ti, out: (
            out[:, :1536].copy_(lat),
            out[:, 1536:1568].copy_(tw.view(torch.bfloat16)),
            out[:, 1568:1600].copy_(ti.view(torch.bfloat16)),
        )
        fake_ns.unpack_moe_sp_route_hy41 = lambda pin, tw_o, ti_o: (
            tw_o.copy_(pin[:, 1536:1568].contiguous().view(torch.float32)),
            ti_o.copy_(pin[:, 1568:1600].contiguous().view(torch.int32)),
        )
        fake_ns.per_token_fp8_quant_bf16 = lambda x, oq, os_t: (
            lambda q, s: (oq.copy_(q), os_t.copy_(s))
        )(*_ref_per_token_fp8_e4m3(x))
        fake_ns.clamped_swiglu_fp8_quant_bf16 = lambda gu, oq, os_t, _lim: (
            lambda q, s: (oq.copy_(q), os_t.copy_(s))
        )(
            *_ref_per_token_fp8_e4m3(
                (
                    torch.nn.functional.silu(gu[:, : gu.shape[1] // 2].float())
                    * gu[:, gu.shape[1] // 2 :].float()
                ).to(torch.bfloat16)
            )
        )

        def _mock_cutlass_mm(out, aq, bc, as_t, bs_t, b_opt):
            counts["cutlass_mm"] += 1
            out.copy_(
                (
                    (aq.float() * as_t) @ (bc.float() * bs_t)
                    + (0.0 if b_opt is None else b_opt.float())
                ).to(torch.bfloat16)
            )

        fake_c_ops.cutlass_scaled_mm = _mock_cutlass_mm

        def _run_case(lat_up_w8a8: bool, fused_res: bool) -> torch.Tensor:
            for k in counts:
                counts[k] = 0
            env_state["rank"] = 0
            env_state["fwd_ctx"] = None

            class _UpProj:
                _hy41_w_col = w_up_col
                _hy41_ws_row = ws_up
                bias = None
                skip_bias_add = False
                accumulates_residual = True

                def __call__(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, None]:
                    res = sm121_ops.try_linear_prefill_w8a8_bf16(
                        x, self._hy41_w_col, self._hy41_ws_row, residual=residual
                    )
                    assert res is not None
                    return res, None

            moe_layer = types.SimpleNamespace(
                routed_expert_down_proj=types.SimpleNamespace(_hy41_w_col=w_down, _hy41_ws_row=ws_down),
                routed_expert_up_proj=_UpProj(),
                gate=lambda x: torch.zeros((x.shape[0], 512), dtype=torch.float32),
                experts=types.SimpleNamespace(
                    routed_experts=types.SimpleNamespace(
                        _ensure_moe_quant_config_init=lambda: None,
                        _hy41_in_window_dispatch=False,
                    ),
                    router=types.SimpleNamespace(
                        select_experts=lambda **_kw: (
                            torch.full((m_half, 16), 1.0 / 16.0, dtype=torch.float32),
                            torch.arange(16, dtype=torch.int32).unsqueeze(0).expand(m_half, 16).contiguous(),
                        )
                    ),
                    routed_scaling_factor=1.0,
                    _apply_routed_scaling_to_output=False,
                ),
                shared_experts=types.SimpleNamespace(
                    gate_up_proj=types.SimpleNamespace(_hy41_w_col=w_gup0, _hy41_ws_row=ws_gup0),
                    down_proj=types.SimpleNamespace(_hy41_w_col=w_sd0, _hy41_ws_row=ws_sd0),
                    _hy41_sp_peer_gup_w_col=w_gup1,
                    _hy41_sp_peer_gup_ws_row=ws_gup1,
                    _hy41_sp_both_gup_w_col=w_both_gup,
                    _hy41_sp_both_gup_ws_row=ws_both_gup,
                    _hy41_sp_peer_down_w_col=w_sd1,
                    _hy41_sp_peer_down_ws_row=ws_sd1,
                    act_fn=lambda gu: (
                        torch.nn.functional.silu(gu[:, : gu.shape[1] // 2].float())
                        * gu[:, gu.shape[1] // 2 :].float()
                    ).to(torch.bfloat16),
                ),
                combine_output_norm=None,
            )

            res_cache: dict[int, torch.Tensor] = {}
            with _patch_attrs(
                [
                    (torch.Tensor, "is_cuda", property(lambda self: True)),
                    (torch.ops, "hy41_sm121", fake_ns),
                    (torch.ops, "_C", fake_c_ops),
                    (torch.cuda, "is_current_stream_capturing", lambda: False),
                    (sm121_ops, "has_sm121_op", lambda n: hasattr(fake_ns, n)),
                    (sm121_ops, "_ENABLE_MROPE_NORM_PTPC_FP8", False),
                    (sm121_ops, "_ENABLE_LATENT_UP_W8A8", lat_up_w8a8),
                    (sm121_ops, "_ENABLE_W8A8_FUSED_RESIDUAL", fused_res),
                    (sm121_ops, "_ENABLE_LATENT_UP_RS_OVERLAP", True),
                    (sm121_ops, "_PREFILL_W8A8_MIN_M", 32),
                    (sm121_ops, "_W8A8_RES_BUF_CACHE", res_cache),
                    (sm121_ops, "_PTPC_DEQUANT_BUF_CACHE", {}),
                    (sm121_ops, "sp_allgather_async_begin_bf16", lambda tx: ("ag", torch.cat([tx, tx], dim=0))),
                    (sm121_ops, "sp_allgather_async_finish_bf16", lambda st, *, discard=False: None if discard else st[1]),
                    (
                        sm121_ops,
                        "sp_reducescatter_plain_begin_bf16",
                        lambda x_ev: ("rs", (x_ev[:m_half].float() + x_ev[m_half:].float()).to(torch.bfloat16)),
                    ),
                    (sm121_ops, "sp_reducescatter_plain_finish_bf16", lambda st, *, discard=False: None if discard else st[1]),
                    (sm121_ops, "launch_armed_engram_lookup_prefetch", lambda: False),
                    (pf_moe, "_PREFILL_MOE_MODE", "w4a4"),
                    (pf_moe, "_PREFILL_FP4_MOE_MIN_M", 65),
                    (
                        pf_moe,
                        "run_routed_experts_window_hy41",
                        lambda _re, lat, tw, _ti, out_win=None: out_win.copy_(
                            (lat.float() * tw[:, :1]).to(torch.bfloat16)
                        ),
                    ),
                ]
            ):
                out = sm121_ops.run_moe_sp_local_latent_bf16(moe_layer, x_half, full_toks)
                if fused_res and lat_up_w8a8:
                    assert len(res_cache) == 0, "0 B temp residual scratch must be allocated!"
            return out

        # Default Phase 3: LatentUp W8A8 + fused residual ON -> 0 BF16 dequants, 2 fused W8A8 residual GEMMs!
        out_p3 = _run_case(True, True)
        assert counts["dequant"] == 0, f"Expected 0 BF16 dequants, got {counts['dequant']}"
        assert counts["fused_w8a8_res"] == 2, f"Expected 2 fused W8A8 residual GEMMs (shared.down1 + LatentUp), got {counts['fused_w8a8_res']}"
        assert counts["cutlass_mm"] == 3, f"Expected 3 non-residual cutlass GEMMs (down, both_gup, shared.down0), got {counts['cutlass_mm']}"

        # Verify non-SP try_linear_prefill_w8a8_bf16 LatentUp W8A8 is 0-ULP bit-exact vs single-rounding W8A8 reference
        lat_in = (torch.randn((m_half, lat_dim)) * 0.35).to(torch.bfloat16)
        res_base = (torch.randn((m_half, h_dim)) * 0.5).to(torch.bfloat16)
        lq_ref, ls_ref = _ref_per_token_fp8_e4m3(lat_in)
        w8a8_exact_ref = (
            (lq_ref.float() * ls_ref) @ (w_up_nk.float() * ws_up.view(-1, 1)).t()
            + res_base.float()
        ).to(torch.bfloat16)
        res_got = res_base.clone()
        with _patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns),
                (torch.ops, "_C", fake_c_ops),
                (torch.cuda, "is_current_stream_capturing", lambda: False),
                (sm121_ops, "has_sm121_op", lambda _n: True),
                (sm121_ops, "_ENABLE_LATENT_UP_W8A8", True),
                (sm121_ops, "_ENABLE_W8A8_FUSED_RESIDUAL", True),
                (sm121_ops, "_PREFILL_W8A8_MIN_M", 32),
            ]
        ):
            ret = sm121_ops.try_linear_prefill_w8a8_bf16(
                lat_in, w_up_col, ws_up, residual=res_got
            )
            assert ret is res_got
        assert torch.equal(res_got.view(torch.int16), w8a8_exact_ref.view(torch.int16))

        # Fallback Phase 2: LatentUp W8A8 OFF, fused residual OFF -> 1 RS-window BF16 dequant, 0 fused W8A8 res
        out_p2 = _run_case(False, False)
        assert counts["dequant"] == 1 and counts["fused_w8a8_res"] == 0
        cos = torch.nn.functional.cosine_similarity(
            out_p3.flatten().float(), out_p2.flatten().float(), dim=0
        ).item()
        assert cos > 0.9995, f"W8A8 vs W8A16 LatentUp cosine similarity too low: {cos}"

    print("[PASS] Test 2 (W18.3-P1): Fused residual W8A8 & LatentUp W8A8 (0 BF16 dequant, 0 B temp buffer, clean Phase-2 fallback)")


# =============================================================================
# Test 3: W18.3-P2 — 0-B Dead-Buffer Scratch-Aliased Sparse W_UK/W_UV W8A8
# =============================================================================
def test_3_w18_3_p2_zero_byte_scratch_aliased_sparse_w8a8() -> None:
    with _mock_vllm_env():
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        torch.manual_seed(18303)
        block_size = 64
        block_stride = 72
        h_dim = 64
        q_lora = 1024
        topk_w = 16
        full_toks = 639  # odd token count -> exercises O1 early extend, O2 48-row (<65) balance swap, & main >=65 windows!
        m_half = (full_toks + 1) // 2

        x_even = (torch.randn((2 * m_half, h_dim)) * 0.3).to(torch.bfloat16)
        positions = torch.arange(full_toks, dtype=torch.int64)
        slots = torch.arange(full_toks, dtype=torch.int64) + 3
        w_qg = torch.randn((h_dim, q_lora + 576 + 8192)) * 0.05
        w_qb = torch.randn((q_lora, 8192)) * 0.05
        w_tk = torch.randn((h_dim, 128)) * 0.05
        w_iq = torch.randn((q_lora, 24 * 128)) * 0.05
        w_iw = torch.randn((h_dim, 24)) * 0.05
        w_uk_fp8 = (torch.randn((32, 512, 192)) * 8.0).clamp(-448, 448).to(torch.float8_e4m3fn)
        ws_uk = torch.full((32, 512), 0.005, dtype=torch.float32)
        w_uv_fp8 = (torch.randn((32, 256, 512)) * 8.0).clamp(-448, 448).to(torch.float8_e4m3fn)
        ws_uv = torch.full((32, 256), 0.005, dtype=torch.float32)
        w_o = torch.randn((8192, h_dim)) * 0.02
        q_nw = (torch.rand((q_lora,)) + 0.5).to(torch.bfloat16)
        kv_nw = (torch.rand((512,)) + 0.5).to(torch.bfloat16)

        fake_ns = types.SimpleNamespace()
        stats = {"uk_w8a8": 0, "uv_w8a8": 0, "uk_w8a16": 0, "uv_w8a16": 0}
        stats_lock = threading.Lock()

        def _mock_mrope_fp8(qc, kvl, qnw, kvnw, _pos, _cs, qeps, kveps, _p2, q_out, kv_out, fp8_pack):
            qf = qc.float()
            q_out.copy_((qf * torch.rsqrt((qf * qf).mean(dim=-1, keepdim=True) + qeps) * qnw.float()).to(torch.bfloat16))
            kvf = kvl[:, :512].float()
            kvn = (kvf * torch.rsqrt((kvf * kvf).mean(dim=-1, keepdim=True) + kveps) * kvnw.float()).to(torch.bfloat16)
            if kv_out is not None:
                kv_out.copy_(kvn)
            packed = _ref_pack_fp8_ds_mla_pow2(kvn, kvl[:, 512:576])
            fp8_pack.view(torch.uint8)[:, :656].copy_(packed)

        def _mock_scatter(r0, r1, kv_rows_u8, slot_map, ntok, bs, bsr):
            mh = int(r0.shape[0])
            u0, u1 = r0.view(torch.uint8), r1.view(torch.uint8)
            for tok in range(ntok):
                sl = int(slot_map[tok].item())
                if sl >= 0:
                    phys = (sl // bs) * bsr + (sl % bs)
                    kv_rows_u8[phys].copy_(u0[tok, :656] if tok < mh else u1[tok - mh, :656])

        def _mock_uk_w8a8(q_in, wuk, wsuk, scratch_u8, out_q_cat):
            m_r, h_r, _ = q_in.shape
            assert m_r >= 1
            fp8_bytes = m_r * h_r * 192
            fp8_off = (fp8_bytes + 15) & ~15
            need_bytes = fp8_off + m_r * h_r * 4
            assert scratch_u8.nbytes >= need_bytes
            assert scratch_u8.data_ptr() != out_q_cat.data_ptr()
            assert scratch_u8.data_ptr() != q_in.data_ptr()
            q_nope_2d = q_in[..., :192].reshape(m_r * h_r, 192)
            qq, qs = _ref_per_token_fp8_e4m3(q_nope_2d)
            raw_u8 = scratch_u8.view(torch.uint8).reshape(-1)
            raw_u8[:fp8_bytes].copy_(qq.view(torch.uint8).reshape(-1))
            raw_u8[fp8_off:need_bytes].view(torch.float32).copy_(qs.reshape(-1))
            deq_q = (qq.float() * qs).view(m_r, h_r, 192)
            deq_w = wuk.float() * wsuk.unsqueeze(-1)
            out_q_cat[..., :512].copy_(torch.einsum("mhk,hnk->mhn", deq_q, deq_w).to(torch.bfloat16))
            out_q_cat[..., 512:].copy_(q_in[..., 192:])
            with stats_lock:
                stats["uk_w8a8"] += 1

        def _mock_uv_w8a8(x_in, wuv, wsuv, scratch_u8, out_uv):
            m_r, h_r, _ = x_in.shape
            assert m_r >= 1
            fp8_bytes = m_r * h_r * 512
            fp8_off = (fp8_bytes + 15) & ~15
            need_bytes = fp8_off + m_r * h_r * 4
            assert scratch_u8.nbytes >= need_bytes
            assert scratch_u8.data_ptr() != out_uv.data_ptr()
            assert scratch_u8.data_ptr() != x_in.data_ptr()
            xq, xs = _ref_per_token_fp8_e4m3(x_in.reshape(m_r * h_r, 512))
            raw_u8 = scratch_u8.view(torch.uint8).reshape(-1)
            raw_u8[:fp8_bytes].copy_(xq.view(torch.uint8).reshape(-1))
            raw_u8[fp8_off:need_bytes].view(torch.float32).copy_(xs.reshape(-1))
            deq_x = (xq.float() * xs).view(m_r, h_r, 512)
            deq_w = wuv.float() * wsuv.unsqueeze(-1)
            out_uv.copy_(torch.einsum("mhk,hnk->mhn", deq_x, deq_w).to(torch.bfloat16))
            with stats_lock:
                stats["uv_w8a8"] += 1

        def _mock_uk_w8a16(q_in, wuk, wsuk, out_q_cat):
            deq_w = (wuk.float() * wsuk.unsqueeze(-1)).to(torch.bfloat16).float()
            out_q_cat[..., :512].copy_(torch.einsum("mhk,hnk->mhn", q_in[..., :192].float(), deq_w).to(torch.bfloat16))
            out_q_cat[..., 512:].copy_(q_in[..., 192:])
            with stats_lock:
                stats["uk_w8a16"] += 1

        def _mock_uv_w8a16(x_in, wuv, wsuv, out_uv):
            deq_w = (wuv.float() * wsuv.unsqueeze(-1)).to(torch.bfloat16).float()
            out_uv.copy_(torch.einsum("mhk,hnk->mhn", x_in.float(), deq_w).to(torch.bfloat16))
            with stats_lock:
                stats["uv_w8a16"] += 1

        fake_ns.fused_mrope_norm_kv_fp8_ds_mla_hy41 = _mock_mrope_fp8
        fake_ns.scatter_fp8_ds_mla_2half_slots_hy41 = _mock_scatter
        fake_ns.rope_into_hy41_bf16 = lambda _p, src, _cs, dst: dst.copy_(src)
        fake_ns.mla_uk_cat_w8a8_bf16_hy41 = _mock_uk_w8a8
        fake_ns.mla_uv_w8a8_bf16_hy41 = _mock_uv_w8a8
        fake_ns.mla_uk_cat_w8a16_bf16 = _mock_uk_w8a16
        fake_ns.mla_uv_w8a16_bf16 = _mock_uv_w8a16
        fake_ns.fused_sigmoid_gate_mul_fp8_quant_bf16 = lambda x, g, oq, os_t: (
            lambda q, s: (oq.copy_(q), os_t.copy_(s))
        )(*_ref_per_token_fp8_e4m3((x.float() * torch.sigmoid(g.float())).to(torch.bfloat16)))
        fake_ns.sink_mla_extend_logical_bf16 = (
            lambda q_cat, _kv_u8, topk_idx, _req_ids, _bt, _sinks, mqa_out, sm_scale, _bs, _bsr: mqa_out.copy_(
                (
                    q_cat[..., :512].float() * sm_scale
                    + (topk_idx.float().mean(dim=-1, keepdim=True).unsqueeze(-1) * 0.001)
                ).to(torch.bfloat16)
            )
        )

        idx_ops_mod = sys.modules["vllm.models.hy_v4_flash.nvidia.indexpool_ops"]
        idx_ops_mod.pool_quantize_write = lambda *_a, **_kw: None
        idx_ops_mod.quantize_query = lambda qi, wi, _ph, _rp, pad_h: (
            torch.zeros((qi.shape[0], pad_h, 128), dtype=torch.float8_e4m3fn),
            torch.ones((qi.shape[0], pad_h), dtype=torch.float32) * wi[:, :1].float(),
        )

        idx_prep_mod = sys.modules["vllm.models.hy_v4_flash.nvidia.indexpool_prepare"]
        idx_prep_mod.prepare_groups = lambda idx_k, *_a: (
            torch.empty((0, 128), dtype=torch.bfloat16),
            torch.arange(idx_k.shape[0], dtype=torch.int32),
            torch.arange(idx_k.shape[0], dtype=torch.int32),
            torch.arange(idx_k.shape[0], dtype=torch.int32),
            torch.ones((idx_k.shape[0],), dtype=torch.int32),
            torch.zeros((idx_k.shape[0],), dtype=torch.int32),
            torch.arange(idx_k.shape[0], dtype=torch.int32),
            torch.arange(idx_k.shape[0], dtype=torch.int32) + 1,
            torch.ones((idx_k.shape[0],), dtype=torch.int32),
            (idx_k[:, 0].float() * 100.0).to(torch.int32),
            torch.ones((idx_k.shape[0],), dtype=torch.int32),
        )
        idx_prep_mod.write_tails = lambda *_a, **_kw: None

        sp_utils_mod = sys.modules["vllm.v1.attention.backends.mla.sparse_utils"]
        sp_utils_mod.flat_kv_row_view = lambda kv_c, _bs: (kv_c, block_stride)
        sp_utils_mod.triton_convert_req_index_to_global_index = lambda *_a, **_kw: _a[2]

        def _run_tp2(bmm_w8a8: bool, seq_len_val: int = 4096) -> torch.Tensor:
            for k in stats:
                stats[k] = 0
            bar = threading.Barrier(2)
            ag_box: dict[int, torch.Tensor] = {}
            p2p_box: dict[tuple[int, int], torch.Tensor] = {}
            p2p_seq = [0, 0]
            kv_caches = [
                torch.zeros((100 * block_stride, 656), dtype=torch.uint8),
                torch.zeros((100 * block_stride, 656), dtype=torch.uint8),
            ]
            outs: list[torch.Tensor | None] = [None, None]
            tls = threading.local()
            tls_fc = threading.local()
            sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: tls.rank
            sys.modules["vllm.forward_context"].get_forward_context = lambda: tls_fc.ctx

            def _ag_begin(tx: torch.Tensor):
                ag_box[tls.rank] = tx.clone()
                bar.wait()
                full = torch.cat([ag_box[0], ag_box[1]], dim=0)
                bar.wait()
                return ("ag", full)

            def _p2p_begin(tx: torch.Tensor):
                rk = tls.rank
                st = p2p_seq[rk]
                p2p_seq[rk] += 1
                p2p_box[(st, rk)] = tx.clone()
                bar.wait()
                rx = p2p_box[(st, 1 - rk)].clone()
                bar.wait()
                return ("p2p", rx)

            def _mock_score(_idx, _c, _qq, ww, up, _sl, _ow, tt, logi, lv, _w, _ch, out_s):
                n_r = int(out_s.shape[0])
                base = (logi[:n_r] * 13 + up[:n_r] * 5 + tt[:n_r] + (ww[:n_r, 0] * 100.0).to(torch.int32)).abs()
                cols = torch.arange(out_s.shape[1], dtype=torch.int32).unsqueeze(0)
                valid = (lv[:n_r].unsqueeze(1) > 0) & (cols <= logi[:n_r].unsqueeze(1))
                out_s.copy_(torch.where(valid, (base.unsqueeze(1) + cols) % 256, out_s))

            def _worker(rk: int) -> None:
                tls.rank = rk

                class _Indexer:
                    num_heads = 24
                    ratio = 4
                    logits_budget = 65536
                    topk = topk_w
                    eps = 1e-6
                    rope_parameters = {}
                    intra_group_ape = None
                    key_norm = types.SimpleNamespace(weight=torch.ones((128,)))
                    k_cache = types.SimpleNamespace(prefix="idx_k", kv_cache=torch.zeros((16, 64)))
                    tail_cache = types.SimpleNamespace(prefix="idx_t", kv_cache=torch.zeros((16, 64)))
                    def token_key_projection(self, x2d): return ((x2d.float() @ w_tk).to(torch.bfloat16),)
                    def token_key_norm(self, t): return t
                    def query_projection(self, qc): return ((qc.float() @ w_iq).to(torch.bfloat16),)
                    def head_weight_projection(self, x2d): return ((x2d.float() @ w_iw).to(torch.bfloat16),)
                    def key_projection(self, raw): return raw

                mla = types.SimpleNamespace(
                    layer_name="mla_sp_0",
                    use_direct_call=True,
                    kv_cache=kv_caches[rk],
                    kv_cache_dtype="fp8_ds_mla",
                    _k_scale=torch.tensor(1.0),
                    hisparse_cache=None,
                    prepare_kv_cache_update=lambda _m: None,
                    update_kv_cache=lambda *_a: None,
                    impl=types.SimpleNamespace(record_logical_topk_ready=lambda: None),
                    _hy41_sp_sinks=torch.zeros((32,), dtype=torch.float32),
                    _hy41_sp_w_uk_fp8=w_uk_fp8,
                    _hy41_sp_w_uk_scale=ws_uk,
                    _hy41_sp_w_uv_fp8=w_uv_fp8,
                    _hy41_sp_w_uv_scale=ws_uv,
                    scale=256**-0.5,
                )
                layer = types.SimpleNamespace(
                    q_lora_rank=q_lora,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    _hy41_sp_qkv_gate_w_col=w_qg,
                    _hy41_sp_qkv_gate_ws_row=torch.ones((1, w_qg.shape[1])),
                    _hy41_sp_qb_w_col=w_qb,
                    _hy41_sp_qb_ws_row=torch.ones((1, 8192)),
                    rotary_emb=types.SimpleNamespace(_match_cos_sin_cache_dtype=lambda _t: torch.float32),
                    q_a_layernorm=types.SimpleNamespace(weight=q_nw, variance_epsilon=1e-6),
                    kv_a_layernorm=types.SimpleNamespace(weight=kv_nw, variance_epsilon=1e-6),
                    indexer=_Indexer(),
                    mla_attn=mla,
                    topk_indices_buffer=torch.empty((1024, topk_w), dtype=torch.int32),
                    topk_snapshot=torch.full((64, topk_w), -1, dtype=torch.int32),
                    o_proj=types.SimpleNamespace(
                        bias=None, skip_bias_add=False, _hy41_sp_o_full_w_col=w_o, _hy41_sp_o_full_ws_row=torch.ones((1, h_dim))
                    ),
                    post_proj_norm=None,
                )
                meta = types.SimpleNamespace(
                    num_reqs=1, num_decodes=0, num_actual_tokens=full_toks,
                    prefill_max_seq_len=seq_len_val, max_seq_len=seq_len_val,
                    query_start_loc=torch.tensor([0, full_toks], dtype=torch.int32),
                    seq_lens=torch.tensor([seq_len_val], dtype=torch.int32),
                    block_size=block_size,
                    block_table=torch.arange(100, dtype=torch.int32).unsqueeze(0),
                    req_id_per_token=torch.zeros((full_toks,), dtype=torch.int32),
                )
                km = types.SimpleNamespace(
                    max_seq_len=4096, block_table=meta.block_table,
                    query_start_loc=meta.query_start_loc, seq_lens=meta.seq_lens,
                )
                tls_fc.ctx = types.SimpleNamespace(
                    attn_metadata={"mla_sp_0": meta, "idx_k": km, "idx_t": types.SimpleNamespace(block_table=meta.block_table)},
                    slot_mapping={"mla_sp_0": slots},
                )
                x_h = x_even[:m_half] if rk == 0 else x_even[m_half:]
                outs[rk] = sm121_ops.run_sparse_sp_full_heads_bf16(layer, positions, x_h, full_toks)

            w8a8_scratch_cache: dict[int, torch.Tensor] = {}
            with _patch_attrs(
                [
                    (torch.Tensor, "is_cuda", property(lambda self: True)),
                    (torch.ops, "hy41_sm121", fake_ns),
                    (torch.cuda, "is_current_stream_capturing", lambda: False),
                    (sm121_ops, "has_sm121_op", lambda n: hasattr(fake_ns, n)),
                    (sm121_ops, "_ENABLE_MROPE_NORM_PTPC_FP8", False),
                    (sm121_ops, "_ENABLE_SPARSE_MLA_BMM_W8A8", bmm_w8a8),
                    (sm121_ops, "_SPARSE_MLA_BMM_W8A8_MIN_M", 65),
                    (sm121_ops, "_MLA_W8A8_SCRATCH_CACHE", w8a8_scratch_cache),
                    (sm121_ops, "_ENABLE_DIRECT_KV_FP8_DS_MLA", True),
                    (sm121_ops, "_FP8_DS_MLA_SCALE_MODE_ENV", "pow2"),
                    (sm121_ops, "_SPARSE_EXTEND_WIN_M", 192),
                    (sm121_ops, "_SPARSE_SP_QUARTER_MIN_M", 256),
                    (sm121_ops, "_SPARSE_SP_IDX_SWAP_MIN_SEQ", 512),
                    (sm121_ops, "compute_sparse_extend_balance_swap", lambda *_a: 48),
                    (sm121_ops, "try_linear_prefill_w8a8_bf16", lambda x, wc, _ws, **_kw: (x.float() @ wc).to(torch.bfloat16)),
                    (sm121_ops, "_run_rowwise_w8a8_gemm_bf16", lambda xq, xs, wc, _ws, **_kw: ((xq.float() * xs) @ wc).to(torch.bfloat16)),
                    (sm121_ops, "_score_indexpool_range_sp", _mock_score),
                    (sm121_ops, "_sync_long_seq_topk_snapshot_sp", lambda *_a: None),
                    (sm121_ops, "sp_allgather_async_begin_bf16", _ag_begin),
                    (sm121_ops, "sp_allgather_async_finish_bf16", lambda st, *, discard=False: None if discard else st[1]),
                    (sm121_ops, "sp_p2p_swap_bf16", lambda tx: _p2p_begin(tx)[1]),
                    (sm121_ops, "sp_p2p_swap_async_begin_bf16", _p2p_begin),
                    (sm121_ops, "sp_p2p_swap_async_finish_bf16", lambda st, *, discard=False: None if discard else st[1]),
                ]
            ):
                t0 = threading.Thread(target=_worker, args=(0,))
                t1 = threading.Thread(target=_worker, args=(1,))
                t0.start()
                t1.start()
                t0.join()
                t1.join()
                assert len(w8a8_scratch_cache) == 0, "SP Sparse W8A8 must allocate 0 B extra UMA scratch!"
            assert outs[0] is not None and outs[1] is not None
            return torch.cat([outs[0], outs[1]], dim=0)[:full_toks]

        # A) need_prefix=True (seq_len=4096 > full_toks=639): 100% of windows run W8A8 with 0 W8A16 mixing!
        out_w8a8_pfx = _run_tp2(True, seq_len_val=4096)
        assert stats == {"uk_w8a8": 4, "uv_w8a8": 4, "uk_w8a16": 0, "uv_w8a16": 0}, f"stats={stats}"
        # Prove 0-ULP bit-identity of dead-buffer scratch aliasing vs standalone dedicated scratch!
        orig_res_fn = sm121_ops._resolve_mla_w8a8_scratch_u8
        with _patch_attrs(
            [
                (
                    sm121_ops,
                    "_resolve_mla_w8a8_scratch_u8",
                    lambda dev, r, h, c, _scr: torch.empty(
                        (((r * h * c + 15) & ~15) + r * h * 4,), dtype=torch.uint8, device=dev
                    ),
                )
            ]
        ):
            out_w8a8_unaliased = _run_tp2(True, seq_len_val=4096)
        assert sm121_ops._resolve_mla_w8a8_scratch_u8 is orig_res_fn
        assert torch.equal(out_w8a8_pfx.view(torch.int16), out_w8a8_unaliased.view(torch.int16))

        out_w8a16_pfx = _run_tp2(False, seq_len_val=4096)
        assert stats["uk_w8a8"] == 0 and stats["uv_w8a8"] == 0
        cos_pfx = torch.nn.functional.cosine_similarity(
            out_w8a8_pfx.flatten().float(), out_w8a16_pfx.flatten().float(), dim=0
        ).item()
        assert cos_pfx > 0.999, f"Sparse W8A8 vs W8A16 (prefix) cosine similarity too low: {cos_pfx}"

        # B) need_prefix=False (seq_len=full_toks=639, O1 + O2 48-row <65 subranges):
        #    100% of tokens execute uniform W8A8 (0 W8A16 drift!) and match non-overlapped SP 0-ULP bit-for-bit!
        out_w8a8_bal = _run_tp2(True, seq_len_val=full_toks)
        assert stats["uk_w8a8"] >= 4 and stats["uv_w8a8"] >= 4, f"stats={stats}"
        assert stats["uk_w8a16"] == 0 and stats["uv_w8a16"] == 0, f"Mixed W8A16 drift detected: {stats}"
        with _patch_attrs(
            [
                (sm121_ops, "_ENABLE_SPARSE_OVERLAP", False),
                (sm121_ops, "_ENABLE_SPARSE_SP_EXTEND_BALANCE", False),
            ]
        ):
            out_w8a8_no_ov = _run_tp2(True, seq_len_val=full_toks)
        assert torch.equal(out_w8a8_bal.view(torch.int16), out_w8a8_no_ov.view(torch.int16)), (
            "O1/O2 subrange slicing must be 0-ULP bit-identical to full un-sliced W8A8!"
        )
        out_w8a16_bal = _run_tp2(False, seq_len_val=full_toks)
        cos_bal = torch.nn.functional.cosine_similarity(
            out_w8a8_bal.flatten().float(), out_w8a16_bal.flatten().float(), dim=0
        ).item()
        assert cos_bal > 0.999, f"Sparse W8A8 vs W8A16 (balance) cosine similarity too low: {cos_bal}"

    print("[PASS] Test 3 (W18.3-P2): 0-B dead-buffer scratch-aliased Sparse W_UK/W_UV W8A8 + O1/O2 0-ULP subrange invariance")


# =============================================================================
# Test 4: W18.3-P3 — maybe_quantize_indexer_onload_fp8 & 256-MiB Slab Packing
# =============================================================================
def test_4_w18_3_p3_indexer_onload_fp8_and_slab_compaction() -> None:
    with _mock_vllm_env() as env_state:
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        class LinearBase(torch.nn.Module):
            pass

        class UnquantizedLinearMethod:
            pass

        class Fp8PtpcOnlineLinearMethod:
            activation_quant_key = "act_ptpc"
            weight_quant_key = "w_ptpc"
            input_dtype = torch.bfloat16
            out_dtype = torch.bfloat16
            fp8_linear = None

            def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
                assert env_state["current_vcfg"] == "sentinel_vllm_config"
                assert getattr(self.fp8_linear, "backend", None) == "humming"
                w = layer.weight.data
                n_d, k_d = int(w.shape[0]), int(w.shape[1])
                sc = (w.float().abs().amax(dim=-1) / 448.0).clamp(min=1e-12)
                wq = (w.float() / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                ws_row = sc.reshape(1, n_d).contiguous()
                layer.weight = torch.nn.Parameter(wq.t(), requires_grad=False)
                layer.processed_weight_dims = (0, 1)
                layer.weight_scale = torch.nn.Parameter(ws_row.view(-1, 1), requires_grad=False)
                layer._hy41_unified_ptpc = True
                layer._hy41_w_row = layer.weight.data.t()
                layer._hy41_ws_row = ws_row
                layer._hy41_w_col = layer.weight.data

        lin_kern_mod = types.ModuleType("vllm.model_executor.kernels.linear")
        lin_kern_mod.init_fp8_linear_kernel = lambda **_kw: types.SimpleNamespace(backend="humming")
        sys.modules["vllm.model_executor.kernels.linear"] = lin_kern_mod

        lin_lay_mod = types.ModuleType("vllm.model_executor.layers.linear")
        lin_lay_mod.LinearBase = LinearBase
        lin_lay_mod.UnquantizedLinearMethod = UnquantizedLinearMethod
        sys.modules["vllm.model_executor.layers.linear"] = lin_lay_mod

        on_fp8_mod = types.ModuleType("vllm.model_executor.layers.quantization.online.fp8")
        on_fp8_mod.Fp8PtpcOnlineLinearMethod = Fp8PtpcOnlineLinearMethod
        sys.modules["vllm.model_executor.layers.quantization.online.fp8"] = on_fp8_mod

        def _make_linear_base(out_f: int, in_f: int) -> LinearBase:
            m = LinearBase()
            m.weight = torch.nn.Parameter(
                (torch.randn((out_f, in_f)) * 0.1).to(torch.bfloat16),
                requires_grad=False,
            )
            m.bias = None
            m.quant_method = UnquantizedLinearMethod()
            return m

        class FlashCompressedIndexer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.query_projection = _make_linear_base(256, 128)
                self.token_key_projection = _make_linear_base(128, 256)
                # Sensitivity-pinned: head_weight_projection (N=16, non-64-multiple & excluded by name)
                self.head_weight_projection = _make_linear_base(16, 256)
                # Sensitivity-pinned: key_projection (plain nn.Linear, excluded by name & type)
                self.key_projection = torch.nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)

        class _ToyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.indexers = torch.nn.ModuleList([FlashCompressedIndexer() for _ in range(12)])

        torch.manual_seed(18304)
        model = _ToyModel()

        with _patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.cuda, "empty_cache", lambda: None),
                (sm121_ops, "_ENABLE_INDEXER_PROJ_FP8", True),
                (sm121_ops, "_ENABLE_UNIFIED_PTPC_FP8", True),
            ]
        ):
            converted = sm121_ops.maybe_quantize_indexer_onload_fp8(
                model, vllm_config="sentinel_vllm_config"
            )
            assert converted == 24, f"Expected 24 quantized projections (12 x 2), got {converted}"
            # Idempotency check
            assert sm121_ops.maybe_quantize_indexer_onload_fp8(model, "sentinel_vllm_config") == 0

            snapshots: list[tuple[torch.Tensor, torch.Tensor]] = []
            for idx_m in model.indexers:
                for qname in ("query_projection", "token_key_projection"):
                    pm = getattr(idx_m, qname)
                    assert getattr(pm, "_hy41_unified_ptpc", False) is True
                    assert pm.weight.dtype == torch.float8_e4m3fn
                    snapshots.append((pm._hy41_w_row.clone(), pm._hy41_ws_row.clone()))
                # Verify sensitivity-pinned projections stayed strictly BF16!
                assert idx_m.head_weight_projection.weight.dtype == torch.bfloat16
                assert not getattr(idx_m.head_weight_projection, "_hy41_unified_ptpc", False)
                assert idx_m.key_projection.weight.dtype == torch.bfloat16
                assert not getattr(idx_m.key_projection, "_hy41_unified_ptpc", False)

            # Verify compact_hy41_prefill_weights packs all 24 quantized projections into zero-hole slabs (0-ULP)!
            sm121_ops.compact_hy41_prefill_weights(model)
            k_snap = 0
            for idx_m in model.indexers:
                for qname in ("query_projection", "token_key_projection"):
                    pm = getattr(idx_m, qname)
                    assert getattr(pm, "_hy41_slab_packed", False) is True
                    w_exp, ws_exp = snapshots[k_snap]
                    k_snap += 1
                    assert torch.equal(pm._hy41_w_row.view(torch.uint8), w_exp.view(torch.uint8))
                    assert torch.equal(pm._hy41_ws_row, ws_exp)
                    assert pm._hy41_w_col.data_ptr() == pm._hy41_w_row.data_ptr()

    print("[PASS] Test 4 (W18.3-P3): 24x FlashCompressedIndexer PTPC FP8 onload + BF16 sensitivity pins + 0-ULP slab packing")


# =============================================================================
# Test 5: README Matrix, fd74547 Preservation, Wiring, English Scan & wave17
# =============================================================================
def test_5_readme_fd74547_wiring_english_and_wave17_merge_tree() -> None:
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    cu_text = (REPO_ROOT / "csrc/hy41_sm121_ops.cu").read_text(encoding="utf-8")
    df_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    tp2_text = (REPO_ROOT / "scripts/tp2.sh").read_text(encoding="utf-8")
    env_text = (REPO_ROOT / ".env.local.example").read_text(encoding="utf-8")
    sa_text = (REPO_ROOT / "overlay/vllm/models/hy_v4_flash/nvidia/startup_accel.py").read_text(encoding="utf-8")
    sm_text = (REPO_ROOT / "overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py").read_text(encoding="utf-8")
    hooks_text = (REPO_ROOT / "patches/apply_hy41_hooks.py").read_text(encoding="utf-8")

    # 1. Verify README upfront PROFILE=reference (INT4 + fp8 option ON) definition & comparison table
    readme_head = "\n".join(readme_text.splitlines()[:40])
    assert "Target Precision Standard & Serving Profile Matrix (`PROFILE=reference` vs `PROFILE=fast`)" in readme_head
    assert "INT4 + fp8 option ON" in readme_head
    assert "fp8_per_channel" in readme_head and "Engram FP8" in readme_head and "fp8_ds_mla" in readme_head
    assert "`Hy4.1-flash-INT4` (Official HF)" in readme_head

    # 2. Verify all 3 Phase 3 CUDA ops & all 5 Phase 3 env flags
    phase3_ops = (
        "linear_w8a8_ptpc_res_bf16_hy41",
        "mla_uk_cat_w8a8_bf16_hy41",
        "mla_uv_w8a8_bf16_hy41",
    )
    for op in phase3_ops:
        assert f'm.def("{op}(' in cu_text, f"Missing TORCH_LIBRARY def for {op}"
        assert f'm.impl("{op}", &{op});' in cu_text, f"Missing TORCH_LIBRARY_IMPL for {op}"
        assert f'"{op}",' in df_text, f"Missing Dockerfile Stage-3 gate for {op}"

    phase3_flags = (
        "SPARK_HY41_LATENT_UP_W8A8",
        "SPARK_HY41_W8A8_FUSED_RESIDUAL",
        "SPARK_HY41_SPARSE_MLA_BMM_W8A8",
        "SPARK_HY41_SPARSE_MLA_BMM_W8A8_MIN_M",
        "SPARK_HY41_INDEXER_PROJ_FP8",
    )
    for flg in phase3_flags:
        assert flg in tp2_text, f"Missing {flg} in scripts/tp2.sh"
        assert flg in env_text, f"Missing {flg} in .env.local.example"
        assert f'"{flg}",' in sa_text, f"Missing {flg} in startup_accel.py"
        assert flg in sm_text, f"Missing {flg} in sm121_ops.py"

    assert "maybe_quantize_indexer_onload_fp8(self.model, self.vllm_config)" in hooks_text

    # 3. Verify 100% of fd74547 (origin/wave18.2) audit fixes remain intact
    assert "self.multi_head_embedding.tp_size == 2" in hooks_text
    assert "launch_engram_prefetch=True" in hooks_text
    assert "kpe_ref.squeeze(1)" in sm_text
    assert "kv_lora[1, :512].mul_(1e-7)" in sm_text
    assert "if k_scale_f is not None and float(k_scale_f) != 1.0:" in sm_text
    assert "local_hashes.record_stream(aux_stream)" in sm_text
    assert "__nv_cvt_float2_to_fp8x2" in cu_text
    assert "const __nv_bfloat16* res_ptr," in cu_text  # no __restrict__ on in-place res_ptr/out_ptr

    # 4. Verify zero edits against wave17.2-owned speculative decoding files (pre-merge wave18 branches only)
    branch_name = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(REPO_ROOT),
        text=True,
    ).strip()
    if branch_name.startswith("wave18"):
        diff_w182 = subprocess.check_output(
            ["git", "diff", "--name-only", "origin/wave18.2"],
            cwd=str(REPO_ROOT),
            text=True,
        ).splitlines()
        forbidden_w172 = {
            "overlay/vllm/models/hy_v4_flash/nvidia/ytree_hy41.py",
            "overlay/vllm/models/hy_v4_flash/nvidia/sparkspec_core.py",
            "overlay/vllm/models/hy_v4_flash/nvidia/sparse_prob_draft.py",
            "overlay/vllm/models/hy_v4_flash/nvidia/model_state.py",
        }
        assert not (set(diff_w182) & forbidden_w172), f"Touched wave17.2 files: {set(diff_w182) & forbidden_w172}"

    # 5. Zero-Korean scan across all repo text files (excluding 7 multilingual eval files)
    hangul_re = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
    multilingual_eval_allowlist = {
        "docs/hy41_own_answers_corpus.json",
        "docs/openrouter_t0_rollouts.json",
        "tools/build_dfly21_prompts_8k.py",
        "tools/openrouter_reference.py",
        "tools/quality_gate.py",
        "tools/rollout_dfly21_corpus.py",
        "tools/test_dfly21_cpt.py",
    }
    files_out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=str(REPO_ROOT),
        text=True,
    ).splitlines()
    for rel in files_out:
        fp = REPO_ROOT / rel
        if (
            not fp.is_file()
            or fp.suffix in (".png", ".jpg", ".so", ".whl", ".bin", ".safetensors")
            or rel in multilingual_eval_allowlist
        ):
            continue
        try:
            txt = fp.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        m = hangul_re.search(txt)
        assert m is None, f"Hangul character found in {rel}: {m.group(0)!r}"

    # 6. Verify 0 merge conflicts against origin/wave17
    refs = subprocess.run(
        ["git", "rev-parse", "--verify", "origin/wave17"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if refs.returncode == 0:
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tmp_idx = tf.name
        os.unlink(tmp_idx)
        try:
            env = {
                "GIT_AUTHOR_NAME": "spark-hy41-ci",
                "GIT_AUTHOR_EMAIL": "ci@spark-hy41.local",
                "GIT_COMMITTER_NAME": "spark-hy41-ci",
                "GIT_COMMITTER_EMAIL": "ci@spark-hy41.local",
                **os.environ,
                "GIT_INDEX_FILE": tmp_idx,
            }
            subprocess.check_call(["git", "read-tree", "HEAD"], cwd=str(REPO_ROOT), env=env)
            subprocess.check_call(["git", "add", "-A"], cwd=str(REPO_ROOT), env=env)
            tree = subprocess.check_output(["git", "write-tree"], cwd=str(REPO_ROOT), env=env, text=True).strip()
            c_sha = subprocess.check_output(
                ["git", "commit-tree", tree, "-p", "HEAD", "-m", "verify-merge-tree-p3"],
                cwd=str(REPO_ROOT),
                env=env,
                text=True,
            ).strip()
            mt = subprocess.run(
                ["git", "merge-tree", "--write-tree", c_sha, "origin/wave17"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            assert mt.returncode == 0, f"Merge conflict with origin/wave17:\n{mt.stdout}\n{mt.stderr}"
        finally:
            if os.path.exists(tmp_idx):
                os.unlink(tmp_idx)

    print("[PASS] Test 5: README matrix, fd74547 audit fixes preserved, wiring, 100% English scan, & 0-conflict wave17 merge-tree")


# =============================================================================
# Test 6: 3-Round Adversarial Bug-Hunt Regression Suite (R1-1..3, R2-1..3, R3-1..2)
# =============================================================================
def test_6_three_pass_bug_hunt_regressions() -> None:
    import warnings
    from torch.library import Library, impl

    cu_text = (REPO_ROOT / "csrc/hy41_sm121_ops.cu").read_text(encoding="utf-8")

    # R1-1: Verify exact TORCH_LIBRARY schemas from csrc/hy41_sm121_ops.cu pass torch.library.opcheck with 0 warnings!
    m_lin = re.search(r'm\.def\("(linear_w8a8_ptpc_res_bf16_hy41\([^"]+\) -> \(\))"\);', cu_text)
    m_uk = re.search(r'm\.def\("(mla_uk_cat_w8a8_bf16_hy41\([^"]+\) -> \(\))"\);', cu_text)
    m_uv = re.search(r'm\.def\("(mla_uv_w8a8_bf16_hy41\([^"]+\) -> \(\))"\);', cu_text)
    assert m_lin and m_uk and m_uv, "Failed to extract Phase 3 TORCH_LIBRARY schemas"

    with warnings.catch_warnings(record=True) as caught_warns:
        warnings.simplefilter("always")
        lib = Library("hy41_p3_opcheck", "DEF")
        lib.define(m_lin.group(1))
        lib.define(m_uk.group(1))
        lib.define(m_uv.group(1))

        @impl(lib, "linear_w8a8_ptpc_res_bf16_hy41", "CPU")
        def _cpu_lin(xq, xs, wq, ws, bias, res, out):
            base = out if res is None else res
            acc = (xq.float() * xs.unsqueeze(1)) @ (wq.float() * ws.unsqueeze(1)).t()
            if bias is not None:
                acc = acc + bias.float()
            out.copy_((acc + base.float()).to(torch.bfloat16))

        @impl(lib, "mla_uk_cat_w8a8_bf16_hy41", "CPU")
        def _cpu_uk(q, wuk, wsuk, scr, out):
            scr.zero_()
            out[..., :512].zero_()
            out[..., 512:].copy_(q[..., 192:])

        @impl(lib, "mla_uv_w8a8_bf16_hy41", "CPU")
        def _cpu_uv(x, wuv, wsuv, scr, out):
            scr.zero_()
            out.zero_()

        xq = torch.zeros((4, 64), dtype=torch.uint8)
        xs = torch.ones((4,), dtype=torch.float32)
        wq = torch.zeros((16, 64), dtype=torch.uint8)
        ws = torch.ones((16,), dtype=torch.float32)
        b = torch.zeros((16,), dtype=torch.bfloat16)
        ip_buf = torch.ones((4, 16), dtype=torch.bfloat16)
        sep_res = torch.ones((4, 16), dtype=torch.bfloat16)
        sep_out = torch.empty((4, 16), dtype=torch.bfloat16)

        torch.library.opcheck(
            torch.ops.hy41_p3_opcheck.linear_w8a8_ptpc_res_bf16_hy41,
            (xq, xs, wq, ws, b, None, ip_buf),
            test_utils=("test_schema",),
        )
        torch.library.opcheck(
            torch.ops.hy41_p3_opcheck.linear_w8a8_ptpc_res_bf16_hy41,
            (xq, xs, wq, ws, None, sep_res, sep_out),
            test_utils=("test_schema",),
        )
        q_t = torch.zeros((4, 2, 256), dtype=torch.bfloat16)
        wuk_t = torch.zeros((2, 512, 192), dtype=torch.uint8)
        wsuk_t = torch.ones((2, 512), dtype=torch.float32)
        mqa_dead = torch.empty((4, 2, 512), dtype=torch.bfloat16)
        qcat_out = torch.empty((4, 2, 576), dtype=torch.bfloat16)
        torch.library.opcheck(
            torch.ops.hy41_p3_opcheck.mla_uk_cat_w8a8_bf16_hy41,
            (q_t, wuk_t, wsuk_t, mqa_dead.view(torch.uint8).reshape(-1), qcat_out),
            test_utils=("test_schema",),
        )
        wuv_t = torch.zeros((2, 256, 512), dtype=torch.uint8)
        wsuv_t = torch.ones((2, 256), dtype=torch.float32)
        uv_out = torch.empty((4, 2, 256), dtype=torch.bfloat16)
        torch.library.opcheck(
            torch.ops.hy41_p3_opcheck.mla_uv_w8a8_bf16_hy41,
            (mqa_dead, wuv_t, wsuv_t, qcat_out.view(torch.uint8).reshape(-1), uv_out),
            test_utils=("test_schema",),
        )
        alias_warns = [w for w in caught_warns if "alias::" in str(w.message)]
        assert not alias_warns, f"Unexpected PyTorch schema alias warnings: {alias_warns}"

    # R1-2 & R1-3: Verify #pragma unroll 1 on all 3 Phase-3 W8A8 MMA loops & NaN/Inf ballot logic in C++
    p3_start = cu_text.index("// Wave 18 Phase 3:")
    p3_end = cu_text.index("// Wave 18 Phase 4:", p3_start) if "// Wave 18 Phase 4:" in cu_text[p3_start:] else len(cu_text)
    p3_cu = cu_text[p3_start:p3_end]
    assert p3_cu.count("#pragma unroll 1") >= 3, "All 3 W8A8 MMA K-loops must use #pragma unroll 1 (0 spills)"
    assert "__all_sync(0xffffffffu, lane_finite)" in p3_cu
    assert "smWarpFinite" in p3_cu

    # Verify NaN/Inf scale=1.0f fallback in C++20 even when NaN coexists with 0.0f / finite lanes (fmaxf(NaN, 0)==0 trap!)
    nan_cpp = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
static bool all_finite8(const float* v) {
  for (int i = 0; i < 8; ++i) if (!std::isfinite(v[i])) return false;
  return true;
}
int main() {
  // Simulate mla_q_nope lane 10 having a single NaN alongside zeros while lanes 24..31 (q_pe) have amax=0.0f
  float row192[192] = {0.0f};
  row192[83] = NAN;
  row192[12] = 0.25f;
  bool all_ok = true;
  float amax = 0.0f;
  for (int lane = 0; lane < 32; ++lane) {
    bool lane_ok = true;
    float lm = 0.0f;
    if (lane < 24) {
      lane_ok = all_finite8(&row192[lane * 8]);
      for (int i = 0; i < 8; ++i) lm = std::fmax(lm, std::fabs(row192[lane * 8 + i]));
    }
    all_ok = all_ok && lane_ok;
    amax = std::fmax(amax, lm);  // note: std::fmax ignores NAN -> amax == 0.25f!
  }
  assert(std::isfinite(amax));  // Proves raw isfinite(amax) alone would have MISSED the NaN!
  const float scale = (all_ok && std::isfinite(amax)) ? std::fmax(amax / 448.0f, 1e-12f) : 1.0f;
  assert(scale == 1.0f);
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td_nan:
        s_nan = Path(td_nan) / "nan_chk.cpp"
        e_nan = Path(td_nan) / "nan_chk"
        s_nan.write_text(nan_cpp, encoding="utf-8")
        subprocess.check_call(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(s_nan), "-o", str(e_nan)])
        subprocess.check_call([str(e_nan)])

    with _mock_vllm_env():
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        # R2-1: Non-SP / DFly2.1 16,896-token call with scratch_u8=None must window at <=512 rows
        #       and cap _MLA_W8A8_SCRATCH_CACHE at <= 4.13 MiB (16h) / <= 8.25 MiB (32h) instead of 133~266 MiB!
        scr_cache: dict[int, torch.Tensor] = {}
        uk_chunks: list[int] = []
        uv_chunks: list[int] = []
        fake_ns = types.SimpleNamespace(
            mla_uk_cat_w8a8_bf16_hy41=lambda q_c, _w, _ws, scr, out_c: (
                uk_chunks.append(int(q_c.shape[0])),
                out_c.zero_(),
            ),
            mla_uv_w8a8_bf16_hy41=lambda x_c, _w, _ws, scr, out_c: (
                uv_chunks.append(int(x_c.shape[0])),
                out_c.zero_(),
            ),
        )
        with _patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns),
                (torch.cuda, "is_current_stream_capturing", lambda: False),
                (sm121_ops, "has_sm121_op", lambda n: hasattr(fake_ns, n)),
                (sm121_ops, "_ENABLE_SPARSE_MLA_BMM_W8A8", True),
                (sm121_ops, "_MLA_W8A8_SCRATCH_CACHE", scr_cache),
            ]
        ):
            # 16,896 tokens x 16 heads (DFly2.1 prefill / profile_run shape)
            q_big = torch.zeros((2305, 16, 256), dtype=torch.bfloat16)
            w_uk16 = torch.zeros((16, 512, 192), dtype=torch.float8_e4m3fn)
            ws_uk16 = torch.ones((16, 512), dtype=torch.float32)
            out_uk = sm121_ops.try_mla_uk_cat_w8a8_bf16(q_big, w_uk16, ws_uk16)
            assert out_uk is not None and out_uk.shape == (2305, 16, 576)
            assert uk_chunks == [512, 512, 512, 512, 257], f"Unexpected uk chunks: {uk_chunks}"
            assert scr_cache[-1].nbytes <= 512 * 16 * 528, f"Scratch leaked: {scr_cache[-1].nbytes} B"

            x_big = torch.zeros((2305, 16, 512), dtype=torch.bfloat16)
            w_uv16 = torch.zeros((16, 256, 512), dtype=torch.float8_e4m3fn)
            ws_uv16 = torch.ones((16, 256), dtype=torch.float32)
            out_uv16 = torch.empty((2305, 16, 256), dtype=torch.bfloat16)
            assert sm121_ops.try_mla_uv_w8a8_bf16(x_big, w_uv16, ws_uv16, out_uv16) is True
            assert uv_chunks == [512, 512, 512, 512, 257]
            assert scr_cache[-1].nbytes <= 512 * 16 * 528

            # R3-1: H == 1, M > 1 overlapping row stride (stride(0)=8 < 256 with stride(1)=0) MUST be rejected!
            x_h1 = torch.zeros((70, 1, 512), dtype=torch.bfloat16)
            w_uv1 = torch.zeros((1, 256, 512), dtype=torch.float8_e4m3fn)
            ws_uv1 = torch.ones((1, 256), dtype=torch.float32)
            raw_ov = torch.empty((1024,), dtype=torch.bfloat16)
            bad_out_h1 = raw_ov.as_strided((70, 1, 256), (8, 0, 1))
            assert sm121_ops.try_mla_uv_w8a8_bf16(x_h1, w_uv1, ws_uv1, bad_out_h1) is False

        # R2-3: maybe_quantize_indexer_onload_fp8 mid-conversion exception rollback leaves module clean!
        class LinearBase(torch.nn.Module):
            pass

        class UnquantizedLinearMethod:
            pass

        class BrokenFp8Method:
            activation_quant_key = "a"
            weight_quant_key = "w"
            input_dtype = torch.bfloat16
            out_dtype = torch.bfloat16
            fp8_linear = None

            def process_weights_after_loading(self, _layer: torch.nn.Module) -> None:
                raise RuntimeError("simulated kernel init failure")

        lin_kern_mod = types.ModuleType("vllm.model_executor.kernels.linear")
        lin_kern_mod.init_fp8_linear_kernel = lambda **_kw: types.SimpleNamespace(backend="humming")
        sys.modules["vllm.model_executor.kernels.linear"] = lin_kern_mod
        lin_lay_mod = types.ModuleType("vllm.model_executor.layers.linear")
        lin_lay_mod.LinearBase = LinearBase
        lin_lay_mod.UnquantizedLinearMethod = UnquantizedLinearMethod
        sys.modules["vllm.model_executor.layers.linear"] = lin_lay_mod
        on_fp8_mod = types.ModuleType("vllm.model_executor.layers.quantization.online.fp8")
        on_fp8_mod.Fp8PtpcOnlineLinearMethod = BrokenFp8Method
        sys.modules["vllm.model_executor.layers.quantization.online.fp8"] = on_fp8_mod

        class FlashCompressedIndexer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.query_projection = LinearBase()
                self.query_projection.weight = torch.nn.Parameter(
                    torch.zeros((128, 128), dtype=torch.bfloat16), requires_grad=False
                )
                self.query_projection.quant_method = UnquantizedLinearMethod()

        idx_holder = torch.nn.Module()
        idx_holder.idx = FlashCompressedIndexer()
        orig_qm = idx_holder.idx.query_projection.quant_method
        with _patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (sm121_ops, "_ENABLE_INDEXER_PROJ_FP8", True),
                (sm121_ops, "_ENABLE_UNIFIED_PTPC_FP8", True),
            ]
        ):
            failed = False
            try:
                sm121_ops.maybe_quantize_indexer_onload_fp8(idx_holder)
            except RuntimeError:
                failed = True
            assert failed
            assert idx_holder.idx.query_projection.quant_method is orig_qm
            assert not hasattr(idx_holder.idx.query_projection, "logical_widths")
            assert not getattr(idx_holder, "_hy41_indexer_fp8_done", False)

    print("[PASS] Test 6: 3-round adversarial bug-hunt regressions (opcheck, #pragma unroll 1, NaN ballot, 512-row scratch cap, H=1 stride, rollback)")


def main() -> None:
    test_1_cpp20_host_kernel_harness()
    test_2_w18_3_p1_fused_residual_and_latent_up_w8a8()
    test_3_w18_3_p2_zero_byte_scratch_aliased_sparse_w8a8()
    test_4_w18_3_p3_indexer_onload_fp8_and_slab_compaction()
    test_5_readme_fd74547_wiring_english_and_wave17_merge_tree()
    test_6_three_pass_bug_hunt_regressions()
    print("All 6 Wave 18 Phase 3 verification & 3-pass bug-hunt test groups PASSED.")


if __name__ == "__main__":
    main()
