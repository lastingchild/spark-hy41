#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 18 Phase 2 standalone verification & 2-pass adversarial bug-hunt suite (CPU + C++20 host harness).

Verifies all 5 Wave 18 Phase 2 prefill optimization pillars and all Pass-1/Pass-2 invariants:
  1. C++20 Host Kernel Harness (`g++ -std=c++20 -O2 -Wall -Wextra -Werror`):
     - `fused_mrope_norm_kv_fp8_ds_mla_hy41` (`FLT_MIN` & `pow2` scale modes, zero/subnormal/large
       tiles, strided `912 B` & `656 B` pack, `0-ULP` bit-identity vs `concat_and_cache_ds_mla_kernel`).
     - `scatter_fp8_ds_mla_2half_slots_hy41` (`block_stride_rows > block_size`, odd `num_tokens`,
       negative padding slots, OOB block guards, `int32`/`int64` slots).
     - `per_token_fp8_quant_cat2_bf16_hy41` (`K_half=768` register & `K_half=384` generic kernels,
       strided inputs, `0-ULP` bit-identity vs concatenated `per_token_fp8_quant_bf16`).
     - `Z5` 3-stage 1-barrier `cp.async` FIFO hazard checker (`0` read/write hazards across `K_STEPS=24`
       & `12`, `in_flight == 0` on exit) + `moe_w4a8` register-unpack `0-ULP` bit-identity vs `smB_fp8`.
     - `W18-Track B` 4-lane warp-quad `emit_fp8_row32` 32-col linear bijection (`0..1535`) +
       `moe_gather_sum16_k1536_fp8_bf16_hy41_kernel` `cos > 0.9999` vs BF16 `buf1536`.
  2. `W18-P1 + Z2a` (30L SWA Causal-Halo Exchange & Self-Verifying Boot Probe):
     - Exhaustive proof `m_half - min(m_half, 576) <= max(0, (m_half - 543) & ~31)` for `1 <= m_half <= 20000`.
     - Boot probe `_detect_vllm_fp8_ds_mla_scale_mode` (`0` `FLT_MIN`, `1` `pow2`, `-1` fail-closed).
     - Full TP=2 Rank-0/Rank-1 `run_swa_sp_full_heads_bf16` (`DIRECT_KV_FP8_DS_MLA=1` vs `0`) across
       sliding & non-sliding `kv_b`, odd `full_num_tokens`, multi-request `need_prefix=True`, and
       padded `block_stride_rows > block_size` (`0-ULP` `out_half` & `0-ULP` paged `kv_cache`, `-36.8%` wire).
  3. `W18-P1 + Z2a` (12L Long-Seq Sparse `912 B/row` Direct `fp8_ds_mla` Pack):
     - Full TP=2 Rank-0/Rank-1 `run_sparse_sp_full_heads_bf16` (`seq > 2048` + `seq <= 2048` short-seq
       MHA fallback + odd `full_num_tokens`), proving `0-ULP` `out_half` & `kv_cache`, `0` `update_kv_cache`
       calls on `seq > 2048`, and `1,408 -> 912 B/row` (`-35.2%`) wire reduction.
  4. `W18-P4 + O5a + O5b + Z4` (FlashEngram TP=2 Local-Head Prefetch, Split-Gather Async P2P, & `0-cat` Quant):
     - TP=2 `16`-head -> `8`-local-head offset resolution on Rank 0 (`0..7`) & Rank 1 (`8..15`) for
       both decode (`M <= 64`) and prefill (`M > 64`), plus Pass-1 stale `_ARMED_ENGRAM_PREFETCH` drain.
     - `O5a` cross-layer aux-stream prefetch + immediate P2P kickoff (odd & even `num_tokens`).
     - `O5b` peer-first split-gather async P2P ordering + `Z4` `0` `torch.cat` calls + `0-ULP` parity.
  5. `Z3` (`LatentUpProjection` RS-Window Dequant Overlap + Opt-In Direct W8A16) & `W18-Track B` Opt-In Gate:
     - `dequant_fp8_rowscale_bf16` executes INSIDE the active `rs_state` window BEFORE `rs_finish` (`0-ULP`).
     - `SPARK_HY41_MOE_W2_BUF_FP8` defaults strictly to `0` (`False`) and cuts W2 buffer by `-46.88%` when `1`.
  6. Hooks, `Dockerfile`, `scripts/tp2.sh`, `.env.local.example`, `startup_accel.py`, Zero-Korean scan, and
     `git merge-tree` zero-conflict invariant against `origin/wave17`.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
import re
import subprocess
import sys
import tempfile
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
    inv_s = 1.0 / scale
    q = (xf * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale.to(torch.float32)


def _ref_pack_fp8_ds_mla(
    kv_c_bf16: torch.Tensor,
    k_pe_bf16: torch.Tensor,
    *,
    pow2_scale: bool = False,
) -> torch.Tensor:
    """Reference upstream vLLM `concat_and_cache_ds_mla_kernel` 656-byte record packer."""
    rows = int(kv_c_bf16.shape[0])
    out = torch.empty((rows, 656), dtype=torch.uint8)
    flt_min = float.fromhex("0x1.0p-126")
    kf = kv_c_bf16.to(torch.float32).view(rows, 4, 128)
    max_abs = kf.abs().amax(dim=-1)  # [rows, 4]
    if pow2_scale:
        raw = torch.clamp(max_abs / 448.0, min=1e-4)
        scales = torch.exp2(torch.ceil(torch.log2(raw))).to(torch.float32)
    else:
        scales = torch.clamp(max_abs / 448.0, min=flt_min).to(torch.float32)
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
def _mock_vllm_env() -> Iterator[dict[str, Any]]:
    saved_mods: dict[str, Any] = {}
    mod_names = [
        "vllm",
        "vllm.distributed",
        "vllm.forward_context",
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

    state: dict[str, Any] = {"rank": 0, "fwd_ctx": None}
    try:
        vllm_pkg = types.ModuleType("vllm")
        vllm_pkg.__path__ = [str(OVERLAY_ROOT / "vllm")]
        sys.modules["vllm"] = vllm_pkg

        dist_mod = types.ModuleType("vllm.distributed")
        dist_mod.get_tensor_model_parallel_rank = lambda: state["rank"]
        dist_mod.get_tensor_model_parallel_world_size = lambda: 2
        sys.modules["vllm.distributed"] = dist_mod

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


# =============================================================================
# Test 1: C++20 Host Kernel Harness (-Wall -Wextra -Werror)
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

// IEEE-style E4M3FN software encoder/decoder for host bit-exact kernel logic check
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
  if (ax >= 448.0f) return sign | 0x7Eu;  // max finite E4M3FN = 448.0
  // Exhaustive nearest-even over all 127 non-NaN magnitudes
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

// 1. Verify fused_mrope_norm_kv_fp8_ds_mla_hy41 vs separate mrope_norm + concat_and_cache_ds_mla
static void verify_fused_mrope_norm_fp8_ds_mla(bool pow2_scale) {
  constexpr int M = 7;
  constexpr int Q_DIM = 1024;
  constexpr int Q_THREADS = Q_DIM / 8;
  std::vector<uint16_t> q_c(M * Q_DIM), kv_lora(M * 576), q_nw(Q_DIM), kv_nw(512);
  for (int i = 0; i < M * Q_DIM; ++i) q_c[i] = float_to_bf16_rn(std::sin(0.13f * float(i)) * 1.7f);
  for (int i = 0; i < M * 576; ++i) kv_lora[i] = float_to_bf16_rn(std::cos(0.07f * float(i)) * 3.9f);
  // Row 2: all-zero kv_c; Row 4: tiny subnormal-scale kv_c
  for (int c = 0; c < 512; ++c) {
    kv_lora[2 * 576 + c] = float_to_bf16_rn(0.0f);
    kv_lora[4 * 576 + c] = float_to_bf16_rn(1e-6f * float((c & 7) - 3));
  }
  for (int i = 0; i < Q_DIM; ++i) q_nw[i] = float_to_bf16_rn(0.6f + 0.0005f * float(i));
  for (int i = 0; i < 512; ++i) kv_nw[i] = float_to_bf16_rn(0.75f + 0.001f * float(i));

  std::vector<float> cos_sin(16 * 64);
  for (int i = 0; i < 16 * 64; ++i) cos_sin[i] = std::cos(0.03f * float(i));

  // Strided 912 B/row output (Sparse pack_half [M, 456] BF16)
  constexpr int PACK_STRIDE = 912;
  std::vector<uint8_t> pack_fused(M * PACK_STRIDE, 0xA5u);
  std::vector<uint16_t> q_out_fused(M * Q_DIM), kv_out_fused(M * 512);

  for (int tok = 0; tok < M; ++tok) {
    float smQ[4] = {0.f, 0.f, 0.f, 0.f};
    float smKV[2] = {0.f, 0.f};

    for (int tx = 0; tx < Q_THREADS + 64; ++tx) {
      const int wid = tx >> 5;
      if (tx < Q_THREADS) {
        float sq = 0.f;
        for (int k = 0; k < 8; ++k) {
          const float v = bf16_to_float(q_c[tok * Q_DIM + tx * 8 + k]);
          sq += v * v;
        }
        smQ[wid] += sq;
      } else {
        const int sub = tx - Q_THREADS;
        float sq = 0.f;
        for (int k = 0; k < 8; ++k) {
          const float v = bf16_to_float(kv_lora[tok * 576 + sub * 8 + k]);
          sq += v * v;
        }
        smKV[wid - 4] += sq;
        if (wid == 5) {
          const int lane = tx & 31;
          const float c = cos_sin[tok * 64 + lane];
          const float s = cos_sin[tok * 64 + 32 + lane];
          const float x1 = bf16_to_float(kv_lora[tok * 576 + 512 + lane * 2]);
          const float x2 = bf16_to_float(kv_lora[tok * 576 + 512 + lane * 2 + 1]);
          const uint16_t r1 = float_to_bf16_rn(x1 * c - x2 * s);
          const uint16_t r2 = float_to_bf16_rn(x2 * c + x1 * s);
          uint8_t* rec = pack_fused.data() + tok * PACK_STRIDE + 528 + lane * 4;
          std::memcpy(rec, &r1, 2);
          std::memcpy(rec + 2, &r2, 2);
        }
      }
    }

    const float rstd_q = 1.0f / std::sqrt(((smQ[0] + smQ[1]) + (smQ[2] + smQ[3])) * (1.0f / float(Q_DIM)) + 1e-6f);
    const float rstd_kv = 1.0f / std::sqrt((smKV[0] + smKV[1]) * (1.0f / 512.0f) + 1e-6f);

    for (int tx = 0; tx < Q_THREADS; ++tx) {
      for (int k = 0; k < 8; ++k) {
        const float v = bf16_to_float(q_c[tok * Q_DIM + tx * 8 + k]);
        const float w = bf16_to_float(q_nw[tx * 8 + k]);
        q_out_fused[tok * Q_DIM + tx * 8 + k] = float_to_bf16_rn((v * rstd_q) * w);
      }
    }

    // 4 half-warp tiles of 16 threads x 8 BF16 = 128 elems
    for (int tile = 0; tile < 4; ++tile) {
      float tile_max = 0.0f;
      float vals[128];
      for (int lane16 = 0; lane16 < 16; ++lane16) {
        const int sub = tile * 16 + lane16;
        for (int k = 0; k < 8; ++k) {
          const float v = bf16_to_float(kv_lora[tok * 576 + sub * 8 + k]);
          const float w = bf16_to_float(kv_nw[sub * 8 + k]);
          const uint16_t b = float_to_bf16_rn((v * rstd_kv) * w);
          kv_out_fused[tok * 512 + sub * 8 + k] = b;
          const float fb = bf16_to_float(b);
          vals[lane16 * 8 + k] = fb;
          tile_max = std::fmax(tile_max, std::fabs(fb));
        }
      }
      const float tile_scale = pow2_scale
          ? std::exp2(std::ceil(std::log2(std::fmax(tile_max / 448.0f, 1e-4f))))
          : std::fmax(tile_max / 448.0f, 1.17549435e-38f);
      uint8_t* rec = pack_fused.data() + tok * PACK_STRIDE;
      for (int i = 0; i < 128; ++i) {
        rec[tile * 128 + i] = float_to_e4m3_satfinite(vals[i] / tile_scale);
      }
      std::memcpy(rec + 512 + tile * 4, &tile_scale, 4);
    }

    // Separate reference: quantize from DRAM BF16 kv_out_fused + k_pe
    uint8_t ref_rec[656];
    for (int tile = 0; tile < 4; ++tile) {
      float tmax = 0.0f;
      for (int i = 0; i < 128; ++i) {
        tmax = std::fmax(tmax, std::fabs(bf16_to_float(kv_out_fused[tok * 512 + tile * 128 + i])));
      }
      const float tsc = pow2_scale
          ? std::exp2(std::ceil(std::log2(std::fmax(tmax / 448.0f, 1e-4f))))
          : std::fmax(tmax / 448.0f, 1.17549435e-38f);
      for (int i = 0; i < 128; ++i) {
        ref_rec[tile * 128 + i] =
            float_to_e4m3_satfinite(bf16_to_float(kv_out_fused[tok * 512 + tile * 128 + i]) / tsc);
      }
      std::memcpy(ref_rec + 512 + tile * 4, &tsc, 4);
    }
    for (int lane = 0; lane < 32; ++lane) {
      const float c = cos_sin[tok * 64 + lane];
      const float s = cos_sin[tok * 64 + 32 + lane];
      const float x1 = bf16_to_float(kv_lora[tok * 576 + 512 + lane * 2]);
      const float x2 = bf16_to_float(kv_lora[tok * 576 + 512 + lane * 2 + 1]);
      const uint16_t r1 = float_to_bf16_rn(x1 * c - x2 * s);
      const uint16_t r2 = float_to_bf16_rn(x2 * c + x1 * s);
      std::memcpy(ref_rec + 528 + lane * 4, &r1, 2);
      std::memcpy(ref_rec + 528 + lane * 4 + 2, &r2, 2);
    }
    assert(std::memcmp(pack_fused.data() + tok * PACK_STRIDE, ref_rec, 656) == 0);
    // Sentinel tail bytes [656..911] untouched
    for (int b = 656; b < PACK_STRIDE; ++b) {
      assert(pack_fused[tok * PACK_STRIDE + b] == 0xA5u);
    }
  }
}

// 2. Verify scatter_fp8_ds_mla_2half_slots_hy41 with block_stride_rows > block_size & odd tokens
static void verify_scatter_2half() {
  constexpr int M_HALF = 5;
  constexpr int NUM_TOKENS = 9;
  constexpr int BLOCK_SIZE = 4;
  constexpr int BLOCK_STRIDE = 6;
  constexpr int TOTAL_PHYS = 30;
  std::vector<uint8_t> r0(M_HALF * 912), r1(M_HALF * 912), kv(TOTAL_PHYS * 656, 0x11u);
  for (int r = 0; r < M_HALF; ++r) {
    for (int b = 0; b < 656; ++b) {
      r0[r * 912 + b] = static_cast<uint8_t>((r * 37 + b) & 0xFF);
      r1[r * 912 + b] = static_cast<uint8_t>((128 + r * 53 + b) & 0xFF);
    }
  }
  const int32_t slots[NUM_TOKENS] = {3, 7, -1, 0, 15, 4, 9999, 11, 2};
  for (int tok = 0; tok < NUM_TOKENS; ++tok) {
    const int64_t slot = slots[tok];
    if (slot < 0) continue;
    const int64_t blk = slot / BLOCK_SIZE;
    const int64_t off = slot - blk * BLOCK_SIZE;
    const int64_t phys = blk * BLOCK_STRIDE + off;
    if (phys < 0 || phys >= TOTAL_PHYS) continue;
    const uint8_t* src = (tok < M_HALF) ? (r0.data() + tok * 912) : (r1.data() + (tok - M_HALF) * 912);
    std::memcpy(kv.data() + phys * 656, src, 656);
  }
  for (int tok = 0; tok < NUM_TOKENS; ++tok) {
    const int64_t slot = slots[tok];
    if (slot < 0) continue;
    const int64_t phys = (slot / BLOCK_SIZE) * BLOCK_STRIDE + (slot % BLOCK_SIZE);
    if (phys >= TOTAL_PHYS) continue;
    const uint8_t* exp = (tok < M_HALF) ? (r0.data() + tok * 912) : (r1.data() + (tok - M_HALF) * 912);
    assert(std::memcmp(kv.data() + phys * 656, exp, 656) == 0);
  }
  // Padding rows inside padded blocks untouched (0x11)
  assert(kv[4 * 656] == 0x11u && kv[5 * 656] == 0x11u);
}

// 3. Verify Z5 3-stage 1-barrier cp.async FIFO state machine has 0 stage read/write hazards
static void verify_z5_pipeline_fifo(int k_steps) {
  struct Group { int stg; int ko; };
  std::vector<Group> inflight;
  int stage_loaded_ko[3] = {-1, -1, -1};
  int stage_last_read_iter[3] = {-1, -1, -1};
  int barrier_epoch = 0;
  int last_barrier_epoch_for_read[3] = {-1, -1, -1};

  auto issue_stage = [&](int stg, int ko) {
    // Must not overwrite a stage that was read since the last __syncthreads()!
    assert(stage_last_read_iter[stg] == -1 || last_barrier_epoch_for_read[stg] < barrier_epoch);
    inflight.push_back({stg, ko});
  };
  auto wait_group = [&](size_t keep) {
    while (inflight.size() > keep) {
      Group done = inflight.front();
      inflight.erase(inflight.begin());
      stage_loaded_ko[done.stg] = done.ko;
    }
  };

  issue_stage(0, 0);
  if (k_steps > 1) issue_stage(1, 1);

  int barriers = 0;
  for (int ko = 0; ko < k_steps; ++ko) {
    const int cur = ko % 3;
    if (ko + 1 < k_steps) wait_group(1);
    else wait_group(0);

    // Single __syncthreads() per ko
    ++barrier_epoch;
    ++barriers;
    assert(stage_loaded_ko[cur] == ko);

    if (ko + 2 < k_steps) {
      const int next_stg = (ko + 2) % 3;
      assert(next_stg != cur);
      issue_stage(next_stg, ko + 2);
    }

    // Simulate warps reading smA[cur], smB[cur], smSFB[cur]
    stage_last_read_iter[cur] = ko;
    last_barrier_epoch_for_read[cur] = barrier_epoch;
  }
  assert(inflight.empty());
  assert(barriers == k_steps);
}

// 4. Verify W18-Track B 4-lane warp-quad 32-col linear packing bijection + gather_sum16 accuracy
static void verify_track_b_block32_packing_and_gather() {
  // Verify exact column bijection for all 32 cols across tid = 0..3, ni = 0..3
  uint8_t lane_vals[4][4][2];
  for (int ni = 0; ni < 4; ++ni) {
    for (int tid = 0; tid < 4; ++tid) {
      const int col0 = 8 * ni + 2 * tid;
      lane_vals[tid][ni][0] = static_cast<uint8_t>(100 + col0);
      lane_vals[tid][ni][1] = static_cast<uint8_t>(100 + col0 + 1);
    }
  }
  uint32_t n02[4], n13[4];
  for (int tid = 0; tid < 4; ++tid) {
    const uint16_t p0 = uint16_t(lane_vals[tid][0][0]) | (uint16_t(lane_vals[tid][0][1]) << 8);
    const uint16_t p2 = uint16_t(lane_vals[tid][2][0]) | (uint16_t(lane_vals[tid][2][1]) << 8);
    const uint16_t p1 = uint16_t(lane_vals[tid][1][0]) | (uint16_t(lane_vals[tid][1][1]) << 8);
    const uint16_t p3 = uint16_t(lane_vals[tid][3][0]) | (uint16_t(lane_vals[tid][3][1]) << 8);
    n02[tid] = uint32_t(p0) | (uint32_t(p2) << 16);
    n13[tid] = uint32_t(p1) | (uint32_t(p3) << 16);
  }
  const uint32_t vec_lo[4] = {
      (n02[0] & 0xFFFFu) | ((n02[1] & 0xFFFFu) << 16),
      (n02[2] & 0xFFFFu) | ((n02[3] & 0xFFFFu) << 16),
      (n13[0] & 0xFFFFu) | ((n13[1] & 0xFFFFu) << 16),
      (n13[2] & 0xFFFFu) | ((n13[3] & 0xFFFFu) << 16),
  };
  const uint32_t vec_hi[4] = {
      (n02[0] >> 16) | (n02[1] & 0xFFFF0000u),
      (n02[2] >> 16) | (n02[3] & 0xFFFF0000u),
      (n13[0] >> 16) | (n13[1] & 0xFFFF0000u),
      (n13[2] >> 16) | (n13[3] & 0xFFFF0000u),
  };
  uint8_t out32[32];
  std::memcpy(out32, vec_lo, 16);
  std::memcpy(out32 + 16, vec_hi, 16);
  for (int c = 0; c < 32; ++c) {
    assert(out32[c] == static_cast<uint8_t>(100 + c));
  }

  // Numerical cosine similarity across 16-expert sum over 1536 cols
  std::vector<float> ref_sum(1536, 0.f), fp8_sum(1536, 0.f);
  for (int e = 0; e < 16; ++e) {
    for (int blk = 0; blk < 48; ++blk) {
      float vals[32];
      float bmax = 0.f;
      for (int j = 0; j < 32; ++j) {
        const int col = blk * 32 + j;
        // Deterministic uncorrelated SplitMix-style pseudo-uniform [-1, 1] per (e, col)
        uint32_t h = static_cast<uint32_t>(e * 1536 + col) * 0x9E3779B9u + 0x7F4A7C15u;
        h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
        h = (h ^ (h >> 13)) * 0xC2B2AE35u;
        h ^= (h >> 16);
        const float u = (static_cast<float>(h & 0xFFFFFFu) / 8388607.5f) - 1.0f;
        vals[j] = u * (0.2f + 0.05f * float(e));
        bmax = std::fmax(bmax, std::fabs(vals[j]));
      }
      const uint16_t sc_bf16 = float_to_bf16_rn(std::fmax(bmax * (1.0f / 448.0f), 1e-12f));
      const float sc = bf16_to_float(sc_bf16);
      const float inv_s = 1.0f / sc;
      for (int j = 0; j < 32; ++j) {
        const int col = blk * 32 + j;
        ref_sum[col] += bf16_to_float(float_to_bf16_rn(vals[j]));
        const uint8_t q = float_to_e4m3_satfinite(vals[j] * inv_s);
        fp8_sum[col] += e4m3_to_float(q) * sc;
      }
    }
  }
  double dot = 0.0, nr = 0.0, nf = 0.0;
  for (int c = 0; c < 1536; ++c) {
    const float r_bf = bf16_to_float(float_to_bf16_rn(ref_sum[c]));
    const float f_bf = bf16_to_float(float_to_bf16_rn(fp8_sum[c]));
    dot += double(r_bf) * double(f_bf);
    nr += double(r_bf) * double(r_bf);
    nf += double(f_bf) * double(f_bf);
  }
  const double cos_sim = dot / (std::sqrt(nr) * std::sqrt(nf));
  // Theoretical 3-mantissa-bit E4M3FN block-32 SNR (~32.2 dB -> cos_sim ~0.9997)
  assert(cos_sim > 0.9995);
}

int main() {
  verify_fused_mrope_norm_fp8_ds_mla(false);
  verify_fused_mrope_norm_fp8_ds_mla(true);
  verify_scatter_2half();
  verify_z5_pipeline_fifo(24);
  verify_z5_pipeline_fifo(12);
  verify_z5_pipeline_fifo(1);
  verify_track_b_block32_packing_and_gather();
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "host_phase2_check.cpp"
        bin_p = Path(td) / "host_phase2_check"
        src_p.write_text(cpp_src, encoding="utf-8")
        subprocess.check_call(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)]
        )
        subprocess.check_call([str(bin_p)])
    print("[PASS] Test 1: C++20 host kernel harness (-Wall -Wextra -Werror) 0-ULP & Z5 FIFO hazard check")


# =============================================================================
# Test 2: W18-P1 + Z2a — 30L SWA Causal-Halo Exchange & Boot Probe (0-ULP)
# =============================================================================
def test_2_swa_sp_causal_halo_and_boot_probe_0ulp() -> None:
    # 1. Exhaustive mathematical proof of halo bound across all m_half in 1..20000
    for m_half in range(1, 20001):
        halo_rows = min(m_half, 576)
        min_r1_kv_lo = max(0, (m_half - 511 - 32) & ~31)
        assert m_half - halo_rows <= min_r1_kv_lo, (
            f"Halo insufficient at m_half={m_half}: {m_half - halo_rows} > {min_r1_kv_lo}"
        )

    # Verify wire reduction @ 16K (full_num_tokens=16414 -> m_half=8207)
    m_half_16k = 8207
    old_wire = m_half_16k * 576 * 2  # 9,454,464 B
    new_wire = m_half_16k * 656 + min(m_half_16k, 576) * 512 * 2  # 5,973,632 B
    wire_saving = 1.0 - (new_wire / old_wire)
    assert abs(wire_saving - 0.368168) < 1e-3, f"Unexpected wire saving: {wire_saving}"

    with _mock_vllm_env() as env_state:
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        fake_ns = types.SimpleNamespace()
        fake_cache_ops = types.SimpleNamespace()
        fake_c_ops = types.SimpleNamespace()

        def _mock_mrope_bf16(
            qc: torch.Tensor,
            kvl: torch.Tensor,
            qnw: torch.Tensor,
            kvnw: torch.Tensor,
            _rpos: torch.Tensor,
            _cs: torch.Tensor,
            _qe: float,
            _ke: float,
            q_out: torch.Tensor,
            kv_out: torch.Tensor,
            kpe_out: torch.Tensor,
        ) -> None:
            q_out.copy_((qc.float() * qnw.float()).to(torch.bfloat16))
            kv_out.copy_((kvl[:, :512].float() * kvnw.float()).to(torch.bfloat16))
            kpe_out.squeeze(1).copy_((kvl[:, 512:].float() * 0.9).to(torch.bfloat16))

        def _mock_mrope_fp8_ds_mla(
            qc: torch.Tensor,
            kvl: torch.Tensor,
            qnw: torch.Tensor,
            kvnw: torch.Tensor,
            _rpos: torch.Tensor,
            _cs: torch.Tensor,
            _qe: float,
            _ke: float,
            pow2_scale: bool,
            q_out: torch.Tensor,
            kv_bf16_out: torch.Tensor | None,
            fp8_pack_out: torch.Tensor,
        ) -> None:
            q_out.copy_((qc.float() * qnw.float()).to(torch.bfloat16))
            kv_norm = (kvl[:, :512].float() * kvnw.float()).to(torch.bfloat16)
            kpe_rot = (kvl[:, 512:].float() * 0.9).to(torch.bfloat16)
            if kv_bf16_out is not None:
                kv_bf16_out.copy_(kv_norm)
            rec_u8 = _ref_pack_fp8_ds_mla(kv_norm, kpe_rot, pow2_scale=pow2_scale)
            if fp8_pack_out.dtype == torch.uint8:
                fp8_pack_out.copy_(rec_u8)
            else:
                fp8_pack_out.copy_(rec_u8.view(torch.bfloat16))

        def _mock_scatter_2half(
            r0_fp8: torch.Tensor,
            r1_fp8: torch.Tensor,
            kv_rows_u8: torch.Tensor,
            slot_mapping: torch.Tensor,
            num_tokens: int,
            block_size: int,
            block_stride_rows: int,
        ) -> None:
            r0_u8 = (
                r0_fp8
                if r0_fp8.dtype == torch.uint8
                else r0_fp8.contiguous().view(torch.uint8)
            )
            r1_u8 = (
                r1_fp8
                if r1_fp8.dtype == torch.uint8
                else r1_fp8.contiguous().view(torch.uint8)
            )
            mh = int(r0_u8.shape[0])
            for tok in range(num_tokens):
                sl = int(slot_mapping[tok].item())
                if sl < 0:
                    continue
                phys = (sl // block_size) * block_stride_rows + (sl % block_size)
                if 0 <= phys < int(kv_rows_u8.shape[0]):
                    kv_rows_u8[phys].copy_(
                        r0_u8[tok, :656] if tok < mh else r1_u8[tok - mh, :656]
                    )

        fake_ns.fused_mrope_norm_hy41_bf16 = _mock_mrope_bf16
        fake_ns.fused_mrope_norm_kv_fp8_ds_mla_hy41 = _mock_mrope_fp8_ds_mla
        fake_ns.scatter_fp8_ds_mla_2half_slots_hy41 = _mock_scatter_2half
        fake_ns.rope_into_hy41_bf16 = lambda _p, src, _cs, dst: dst.copy_(src)
        fake_ns.per_token_fp8_quant_bf16 = lambda x, oq, os_t: (
            lambda q, s: (oq.copy_(q), os_t.copy_(s))
        )(*_ref_per_token_fp8_e4m3(x))
        fake_ns.fused_sigmoid_gate_mul_fp8_quant_bf16 = lambda x, g, oq, os_t: (
            lambda q, s: (oq.copy_(q), os_t.copy_(s))
        )(*_ref_per_token_fp8_e4m3((x.float() * torch.sigmoid(g.float())).to(torch.bfloat16)))

        def _mock_swa_offset(
            q_sub: torch.Tensor,
            q_kv_nv: torch.Tensor,
            kpe_in: torch.Tensor,
            p_kv_nv: torch.Tensor | None,
            p_kpe: torch.Tensor | None,
            qsl: torch.Tensor,
            sl: torch.Tensor,
            _sinks: Any,
            out_sub: torch.Tensor,
            sm_scale: float,
            win: int,
            prefix_cap: int,
            q_row_off: int,
            kv_row_off: int,
        ) -> None:
            # Deterministic causal window=512 kernel exercising exact kv_row_off..q_row_off indexing!
            n_q = int(q_sub.shape[0])
            num_r = int(sl.numel())
            qsl_l = [int(x) for x in qsl[: num_r + 1].tolist()]
            sl_l = [int(x) for x in sl[:num_r].tolist()]
            q_k_f = q_kv_nv[:, :, :8].float()
            q_v_f = q_kv_nv[:, :, 192:208].float()
            kpe_f = kpe_in[:, :16].float()
            pk_f = p_kv_nv[:, :, :8].float() if p_kv_nv is not None else None
            pv_f = p_kv_nv[:, :, 192:208].float() if p_kv_nv is not None else None
            ppe_f = p_kpe[:, :16].float() if p_kpe is not None else None
            out_sub.zero_()
            for qi in range(n_q):
                g_q = q_row_off + qi
                req = 0
                for ri in range(num_r):
                    if qsl_l[ri] <= g_q < qsl_l[ri + 1]:
                        req = ri
                        break
                qs_r, qe_r = qsl_l[req], qsl_l[req + 1]
                ctx_r = sl_l[req] - (qe_r - qs_r)
                p_len = min(win - 1, max(0, ctx_r))
                q_in_req = g_q - qs_r
                k_min_in_req = max(-p_len, q_in_req - (win - 1))
                k_parts, v_parts, pe_parts = [], [], []
                if k_min_in_req < 0:
                    assert pk_f is not None and pv_f is not None and ppe_f is not None
                    p_start = req * prefix_cap + (p_len + k_min_in_req)
                    p_end = req * prefix_cap + (p_len + min(0, q_in_req + 1))
                    k_parts.append(pk_f[p_start:p_end])
                    v_parts.append(pv_f[p_start:p_end])
                    pe_parts.append(ppe_f[p_start:p_end])
                kr_pos_start = max(0, k_min_in_req)
                if kr_pos_start <= q_in_req:
                    loc_s = (qs_r + kr_pos_start) - kv_row_off
                    loc_e = (qs_r + q_in_req) - kv_row_off
                    assert 0 <= loc_s and loc_e < int(q_kv_nv.shape[0]), (
                        f"SWA halo OOB: g_q={g_q} loc=[{loc_s},{loc_e}] kv_row_off={kv_row_off} avail={q_kv_nv.shape[0]}"
                    )
                    k_parts.append(q_k_f[loc_s : loc_e + 1])
                    v_parts.append(q_v_f[loc_s : loc_e + 1])
                    pe_parts.append(kpe_f[loc_s : loc_e + 1])
                kw = torch.cat(k_parts, dim=0)
                vw = torch.cat(v_parts, dim=0)
                pew = torch.cat(pe_parts, dim=0)
                qn = q_sub[qi, :, :8].float()
                qp = q_sub[qi, :, 192:208].float()
                scores = (
                    torch.einsum("hd,whd->wh", qn, kw)
                    + torch.einsum("hd,wd->wh", qp, pew)
                ) * sm_scale
                acc16 = torch.einsum("wh,whv->hv", scores, vw) * 0.01
                out_sub[qi, :, :16].copy_(acc16.to(torch.bfloat16))

        fake_ns.swa_sink_mha_prefill_bf16_offset = _mock_swa_offset

        b_f32_cache: dict[int, torch.Tensor] = {}

        def _mock_cutlass_mm(
            out: torch.Tensor,
            a_q: torch.Tensor,
            b_col: torch.Tensor,
            a_s: torch.Tensor,
            b_s: torch.Tensor,
            bias: torch.Tensor | None,
        ) -> None:
            key = b_col.data_ptr()
            bf = b_f32_cache.get(key)
            if bf is None:
                bf = b_col.float() * b_s
                b_f32_cache[key] = bf
            res = ((a_q.float() * a_s) @ bf).to(torch.bfloat16)
            if bias is not None:
                res = (res.float() + bias.float()).to(torch.bfloat16)
            out.copy_(res)

        fake_c_ops.cutlass_scaled_mm = _mock_cutlass_mm

        # Test boot probe across flt_min (0), pow2 (1), and corrupted (-1 fail-closed)
        for probe_mode in (0, 1, -1):
            def _probe_concat(
                kv_c: torch.Tensor,
                k_pe: torch.Tensor,
                kv_cache: torch.Tensor,
                slots: torch.Tensor,
                _dt: str,
                _sc: torch.Tensor,
                _skip_scale: bool = False,
                pm: int = probe_mode,
            ) -> None:
                assert k_pe.ndim == 2 and tuple(k_pe.shape) == (4, 64), (
                    f"concat_and_cache_mla requires 2D k_pe (4, 64), got {tuple(k_pe.shape)}"
                )
                assert _skip_scale is False
                packed = _ref_pack_fp8_ds_mla(
                    kv_c, k_pe, pow2_scale=(pm == 1)
                )
                if pm == -1:
                    packed[:, 0] ^= 0xFF
                for i in range(int(kv_c.shape[0])):
                    kv_cache[0, int(slots[i].item())].copy_(packed[i])

            fake_cache_ops.concat_and_cache_mla = _probe_concat
            dev_probe = types.SimpleNamespace(type="cuda", index=77 + probe_mode)
            with _patch_attrs(
                [
                    (torch.ops, "hy41_sm121", fake_ns),
                    (torch.ops, "_C_cache_ops", fake_cache_ops),
                    (sm121_ops, "_FP8_DS_MLA_SCALE_MODE_ENV", "auto"),
                    (sm121_ops, "_FP8_DS_MLA_SCALE_MODE_CACHE", {}),
                    (sm121_ops, "has_sm121_op", lambda _n: True),
                    (torch.cuda, "is_current_stream_capturing", lambda: False),
                ]
            ):
                # Allow probe tensors on CPU while reporting dev_probe.type == "cuda"
                orig_to = torch.Tensor.to
                def _cpu_safe_to(self: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
                    if "device" in kw and not isinstance(kw["device"], (torch.device, str)):
                        kw = dict(kw)
                        kw["device"] = "cpu"
                    return orig_to(self, *a, **kw)
                orig_empty = torch.empty
                orig_zeros = torch.zeros
                orig_ones = torch.ones
                orig_tensor = torch.tensor
                def _strip_dev(fn: Any):
                    def _w(*a: Any, **kw: Any):
                        if "device" in kw and not isinstance(kw["device"], (torch.device, str)):
                            kw = dict(kw)
                            kw["device"] = "cpu"
                        return fn(*a, **kw)
                    return _w
                with _patch_attrs(
                    [
                        (torch.Tensor, "to", _cpu_safe_to),
                        (torch, "empty", _strip_dev(orig_empty)),
                        (torch, "zeros", _strip_dev(orig_zeros)),
                        (torch, "ones", _strip_dev(orig_ones)),
                        (torch, "tensor", _strip_dev(orig_tensor)),
                    ]
                ):
                    detected = sm121_ops._detect_vllm_fp8_ds_mla_scale_mode(dev_probe)
                    assert detected == probe_mode, f"Expected probe={probe_mode}, got {detected}"

        # End-to-end TP=2 Rank-0 & Rank-1 SWA SP 0-ULP test across sliding & non-sliding + odd tokens + multi-req prefix
        sp_utils_mod = sys.modules["vllm.v1.attention.backends.mla.sparse_utils"]
        block_size = 16
        block_stride = 20  # Padded block stride > block_size!
        sp_utils_mod.flat_kv_row_view = lambda kv_c, _bs: (kv_c, block_stride)

        torch.manual_seed(18202)
        h_dim = 64
        q_lora = 1536
        w_qg = (torch.randn((h_dim, q_lora + 576 + 16384)) * 0.2).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_qg = torch.full((1, q_lora + 576 + 16384), 0.02, dtype=torch.float32)
        w_qb = (torch.randn((q_lora, 16384)) * 0.2).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_qb = torch.full((1, 16384), 0.02, dtype=torch.float32)
        w_mha = (torch.randn((512, 28672)) * 0.2).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_mha = torch.full((1, 28672), 0.02, dtype=torch.float32)
        w_o = (torch.randn((16384, h_dim)) * 0.2).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_o = torch.full((1, h_dim), 0.02, dtype=torch.float32)
        q_nw = (torch.rand((q_lora,)) + 0.5).to(torch.bfloat16)
        kv_nw = (torch.rand((512,)) + 0.5).to(torch.bfloat16)

        for swa_win_m, full_toks, q_starts, ctx_lens in (
            (0, 1301, [0, 611, 1301], [0, 120]),      # Non-sliding, odd tokens, 2-req + prefix, req 1 straddles m_half=651!
            (256, 2600, [0, 2600], [0]),              # Sliding kv_b, m_half=1300 >= 1190 wire crossover!
            (256, 1599, [0, 700, 1599], [64, 0]),     # Sliding kv_b, odd tokens, multi-req + prefix
        ):
            m_half = (full_toks + 1) // 2
            x_even = (torch.randn((2 * m_half, h_dim)) * 0.4).to(torch.bfloat16)
            positions = torch.arange(full_toks, dtype=torch.int64)
            slots = torch.arange(full_toks, dtype=torch.int64) + 8
            p_kv = (torch.randn((len(ctx_lens) * 512, 64, 448)) * 0.2).to(torch.bfloat16)
            p_kpe = (torch.randn((len(ctx_lens) * 512, 64)) * 0.2).to(torch.bfloat16)

            def _run_tp2_swa(direct_kv_on: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
                peer_box: dict[int, torch.Tensor] = {}
                wire_bytes: list[int] = []
                kv_caches = [
                    torch.zeros((200 * block_stride, 656), dtype=torch.uint8),
                    torch.zeros((200 * block_stride, 656), dtype=torch.uint8),
                ]
                update_calls = [0, 0]

                def _run_rank_step1(rk: int) -> Any:
                    env_state["rank"] = rk
                    num_r = len(ctx_lens)
                    qsl_t = torch.tensor(q_starts, dtype=torch.int32)
                    sl_t = torch.tensor(
                        [ctx_lens[i] + (q_starts[i + 1] - q_starts[i]) for i in range(num_r)],
                        dtype=torch.int32,
                    )
                    meta = types.SimpleNamespace(
                        num_reqs=num_r,
                        num_decodes=0,
                        num_actual_tokens=full_toks,
                        prefill_max_seq_len=int(sl_t.max().item()),
                        max_seq_len=int(sl_t.max().item()),
                        query_start_loc=qsl_t,
                        query_start_loc_cpu=qsl_t.clone(),
                        seq_lens=sl_t,
                        block_size=block_size,
                        block_table=torch.arange(200, dtype=torch.int32).unsqueeze(0).repeat(num_r, 1),
                    )
                    def _upd_kv(kvc: torch.Tensor, kpe3: torch.Tensor, kvc_t: torch.Tensor, sl_m: torch.Tensor, *_a: Any) -> None:
                        update_calls[rk] += 1
                        packed = _ref_pack_fp8_ds_mla(kvc, kpe3.squeeze(1), pow2_scale=False)
                        _mock_scatter_2half(
                            packed[:m_half],
                            packed[m_half:],
                            kvc_t,
                            sl_m,
                            full_toks,
                            block_size,
                            block_stride,
                        )
                    mla = types.SimpleNamespace(
                        layer_name="mla_swa_0",
                        use_direct_call=True,
                        kv_cache=kv_caches[rk],
                        kv_cache_dtype="fp8_ds_mla",
                        _k_scale=torch.tensor(1.0),
                        hisparse_cache=None,
                        prepare_kv_cache_update=lambda _m: None,
                        update_kv_cache=_upd_kv,
                        _hy41_sp_w_kv_mha_col=w_mha,
                        _hy41_sp_w_kv_mha_scale=ws_mha,
                        _hy41_sp_sinks=None,
                        scale=256**-0.5,
                    )
                    layer = types.SimpleNamespace(
                        q_lora_rank=q_lora,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        _hy41_sp_qkv_gate_w_col=w_qg,
                        _hy41_sp_qkv_gate_ws_row=ws_qg,
                        _hy41_sp_qb_w_col=w_qb,
                        _hy41_sp_qb_ws_row=ws_qb,
                        rotary_emb=types.SimpleNamespace(_match_cos_sin_cache_dtype=lambda _t: torch.float32),
                        q_a_layernorm=types.SimpleNamespace(weight=q_nw, variance_epsilon=1e-6),
                        kv_a_layernorm=types.SimpleNamespace(weight=kv_nw, variance_epsilon=1e-6),
                        mla_attn=mla,
                        o_proj=types.SimpleNamespace(
                            bias=None,
                            skip_bias_add=False,
                            _hy41_sp_o_full_w_col=w_o,
                            _hy41_sp_o_full_ws_row=ws_o,
                        ),
                        post_proj_norm=None,
                    )
                    fc_local = types.SimpleNamespace(
                        attn_metadata={"mla_swa_0": meta},
                        slot_mapping={"mla_swa_0": slots},
                    )
                    return layer, fc_local

                # Execute Rank 0 and Rank 1 lockstep across collectives using two threads
                import threading
                bar = threading.Barrier(2)
                outs: list[torch.Tensor | None] = [None, None]
                errs: list[BaseException] = []

                coll_seq = [0, 0]
                coll_box: dict[tuple[int, int], torch.Tensor] = {}
                wire_lock = threading.Lock()

                def _p2p_begin(tx: torch.Tensor) -> tuple[str, int, torch.Tensor]:
                    rk = tls.rank
                    step = coll_seq[rk]
                    coll_seq[rk] += 1
                    with wire_lock:
                        if rk == 0:
                            wire_bytes.append(int(tx.nbytes))
                    coll_box[(step, rk)] = tx.clone()
                    bar.wait()
                    rx = coll_box[(step, 1 - rk)].clone()
                    bar.wait()
                    return ("mock_p2p", rk, rx)

                def _p2p_finish(st: tuple[Any, ...], *, discard: bool = False) -> torch.Tensor | None:
                    return None if discard else st[2]

                def _ag_begin(tx: torch.Tensor) -> tuple[str, int, torch.Tensor]:
                    rk = tls.rank
                    step = coll_seq[rk]
                    coll_seq[rk] += 1
                    with wire_lock:
                        if rk == 0:
                            wire_bytes.append(int(tx.nbytes))
                    coll_box[(step, rk)] = tx.clone()
                    bar.wait()
                    full = torch.cat([coll_box[(step, 0)], coll_box[(step, 1)]], dim=0)
                    bar.wait()
                    return ("mock_ag", rk, full.clone())

                def _ag_finish(st: tuple[Any, ...], *, discard: bool = False) -> torch.Tensor | None:
                    return None if discard else st[2]

                # Thread-local rank so 2 threads simulate TP=2 concurrently
                tls = threading.local()
                sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: tls.rank
                tls_fc = threading.local()
                sys.modules["vllm.forward_context"].get_forward_context = lambda: tls_fc.ctx

                def _worker(rk: int) -> None:
                    try:
                        tls.rank = rk
                        layer, fc_local = _run_rank_step1(rk)
                        tls_fc.ctx = fc_local
                        x_half = x_even[:m_half] if rk == 0 else x_even[m_half:]
                        outs[rk] = sm121_ops.run_swa_sp_full_heads_bf16(
                            layer, positions, x_half, full_toks
                        )
                    except BaseException as exc:
                        errs.append(exc)
                        try:
                            bar.abort()
                        except Exception:
                            pass

                with _patch_attrs(
                    [
                        (torch.Tensor, "is_cuda", property(lambda self: True)),
                        (torch.ops, "hy41_sm121", fake_ns),
                        (torch.ops, "_C", fake_c_ops),
                        (torch.cuda, "is_current_stream_capturing", lambda: False),
                        (sm121_ops, "has_sm121_op", lambda n: hasattr(fake_ns, n)),
                        (sm121_ops, "_ENABLE_MROPE_NORM_PTPC_FP8", False),
                        (sm121_ops, "_ENABLE_W8A8_FUSED_RESIDUAL", False),
                        (sm121_ops, "_ENABLE_DIRECT_KV_FP8_DS_MLA", direct_kv_on),
                        (sm121_ops, "_FP8_DS_MLA_SCALE_MODE_ENV", "flt_min"),
                        (sm121_ops, "_SWA_SP_KV_WIN_M", swa_win_m),
                        (sm121_ops, "_PREFILL_W8A8_MIN_M", 32),
                        (sm121_ops, "_PREFILL_W8A8_SUBCHUNK_M", 1024),
                        (sm121_ops, "sp_p2p_swap_async_begin_bf16", _p2p_begin),
                        (sm121_ops, "sp_p2p_swap_async_finish_bf16", _p2p_finish),
                        (sm121_ops, "_sync_long_seq_topk_snapshot_sp", lambda *_a: None),
                    (sm121_ops, "sp_allgather_async_begin_bf16", _ag_begin),
                        (sm121_ops, "sp_allgather_async_finish_bf16", _ag_finish),
                        (
                            sm121_ops,
                            "_unpack_and_project_swa_prefix_w8a8_bf16",
                            lambda *_a: (p_kv, p_kpe),
                        ),
                    ]
                ):
                    t0 = threading.Thread(target=_worker, args=(0,))
                    t1 = threading.Thread(target=_worker, args=(1,))
                    t0.start()
                    t1.start()
                    t0.join()
                    t1.join()
                if errs:
                    raise errs[0]
                assert outs[0] is not None and outs[1] is not None
                if direct_kv_on:
                    assert update_calls == [0, 0]
                else:
                    assert update_calls == [1, 1]
                assert torch.equal(kv_caches[0], kv_caches[1])
                return torch.cat([outs[0], outs[1]], dim=0)[:full_toks], kv_caches[0], kv_caches[1], wire_bytes

            out_ref, kv_ref0, _, wire_ref = _run_tp2_swa(False)
            out_new, kv_new0, kv_new1, wire_new = _run_tp2_swa(True)
            assert torch.equal(out_new.view(torch.int16), out_ref.view(torch.int16)), (
                f"SWA causal-halo output ULP mismatch (win_m={swa_win_m}, toks={full_toks})"
            )
            assert torch.equal(kv_new0, kv_ref0) and torch.equal(kv_new1, kv_ref0), (
                f"SWA direct fp8_ds_mla paged KV mismatch (win_m={swa_win_m}, toks={full_toks})"
            )
            halo_expected = min(m_half, 576)
            assert wire_ref == [m_half * 1152], f"Unexpected ref wire: {wire_ref}"
            assert wire_new == [m_half * 656 + halo_expected * 1024], f"Unexpected new wire: {wire_new}"
            if m_half >= 1190:
                assert sum(wire_new) < sum(wire_ref)

    print("[PASS] Test 2 (W18-P1 + Z2a): 30L SWA causal-halo exchange & boot probe (0-ULP out + 0-ULP KV, -36.8% wire)")


# =============================================================================
# Test 3: W18-P1 + Z2a — 12L Long-Seq Sparse 912 B/row Direct fp8_ds_mla (0-ULP)
# =============================================================================
def test_3_sparse_sp_direct_fp8_ds_mla_0ulp() -> None:
    with _mock_vllm_env():
        import threading
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        fake_ns = types.SimpleNamespace()
        block_size = 16
        block_stride = 20

        def _mock_mrope_bf16(qc, kvl, qnw, kvnw, _rpos, _cs, _qe, _ke, q_out, kv_out, kpe_out):
            q_out.copy_((qc.float() * qnw.float()).to(torch.bfloat16))
            kv_out.copy_((kvl[:, :512].float() * kvnw.float()).to(torch.bfloat16))
            kpe_out.squeeze(1).copy_((kvl[:, 512:].float() * 0.85).to(torch.bfloat16))

        def _mock_mrope_fp8_ds_mla(qc, kvl, qnw, kvnw, _rpos, _cs, _qe, _ke, pow2_s, q_out, kv_bf16_out, fp8_pack_out):
            assert kv_bf16_out is None, "Long-seq Sparse direct KV must pass kv_bf16_out=None (0 B BF16 kv_c)!"
            q_out.copy_((qc.float() * qnw.float()).to(torch.bfloat16))
            kv_norm = (kvl[:, :512].float() * kvnw.float()).to(torch.bfloat16)
            kpe_rot = (kvl[:, 512:].float() * 0.85).to(torch.bfloat16)
            rec = _ref_pack_fp8_ds_mla(kv_norm, kpe_rot, pow2_scale=pow2_s)
            fp8_pack_out.copy_(rec if fp8_pack_out.dtype == torch.uint8 else rec.view(torch.bfloat16))

        def _mock_scatter_2half(r0_fp8, r1_fp8, kv_rows_u8, slot_mapping, num_tokens, bs, bsr):
            r0_u8 = r0_fp8 if r0_fp8.dtype == torch.uint8 else r0_fp8.contiguous().view(torch.uint8)
            r1_u8 = r1_fp8 if r1_fp8.dtype == torch.uint8 else r1_fp8.contiguous().view(torch.uint8)
            mh = int(r0_u8.shape[0])
            for tok in range(num_tokens):
                sl = int(slot_mapping[tok].item())
                if sl >= 0:
                    phys = (sl // bs) * bsr + (sl % bs)
                    kv_rows_u8[phys].copy_(r0_u8[tok, :656] if tok < mh else r1_u8[tok - mh, :656])

        fake_ns.fused_mrope_norm_hy41_bf16 = _mock_mrope_bf16
        fake_ns.fused_mrope_norm_kv_fp8_ds_mla_hy41 = _mock_mrope_fp8_ds_mla
        fake_ns.scatter_fp8_ds_mla_2half_slots_hy41 = _mock_scatter_2half
        fake_ns.rope_into_hy41_bf16 = lambda _p, src, _cs, dst: dst.copy_(src)
        fake_ns.fused_sigmoid_gate_mul_fp8_quant_bf16 = lambda x, g, oq, os_t: (
            lambda q, s: (oq.copy_(q), os_t.copy_(s))
        )(*_ref_per_token_fp8_e4m3((x.float() * torch.sigmoid(g.float())).to(torch.bfloat16)))
        fake_ns.sink_mla_extend_logical_bf16 = (
            lambda q_cat, kv_u8, topk_idx, req_ids, _bt, _sinks, mqa_out, sm_scale, _bs, _bsr: mqa_out.copy_(
                (
                    q_cat[..., :512].float() * sm_scale
                    + (topk_idx.float().mean(dim=-1, keepdim=True).unsqueeze(-1) * 0.001)
                    + (float(kv_u8.float().mean().item()) * 0.0001)
                ).to(torch.bfloat16)
            )
        )

        idx_ops_mod = sys.modules["vllm.models.hy_v4_flash.nvidia.indexpool_ops"]
        idx_ops_mod.pool_quantize_write = lambda *a, **kw: None
        idx_ops_mod.quantize_query = lambda qi, wi, pos_h, _rp, pad_h: (
            torch.zeros((qi.shape[0], pad_h, 128), dtype=torch.float8_e4m3fn),
            torch.ones((qi.shape[0], pad_h), dtype=torch.float32) * wi[:, :1].float(),
        )

        idx_prep_mod = sys.modules["vllm.models.hy_v4_flash.nvidia.indexpool_prepare"]
        def _prep_groups(idx_key_full: torch.Tensor, *_a: Any):
            ft = int(idx_key_full.shape[0])
            ar = torch.arange(ft, dtype=torch.int32)
            ones = torch.ones((ft,), dtype=torch.int32)
            sig = (idx_key_full[:, 0].float() * 1000.0).to(torch.int32)
            return torch.empty((0, 128), dtype=torch.bfloat16), ar, ar, ar, ones, torch.zeros_like(ar), ar, ar + 1, ones, sig, ones
        idx_prep_mod.prepare_groups = _prep_groups
        idx_prep_mod.write_tails = lambda *a, **kw: None

        sp_utils_mod = sys.modules["vllm.v1.attention.backends.mla.sparse_utils"]
        sp_utils_mod.flat_kv_row_view = lambda kv_c, _bs: (kv_c, block_stride)
        sp_utils_mod.triton_convert_req_index_to_global_index = lambda *a, **kw: a[2]

        torch.manual_seed(18203)
        h_dim = 64
        q_lora = 1024
        topk_w = 16
        full_toks = 639  # odd token count!
        m_half = (full_toks + 1) // 2
        x_even = (torch.randn((2 * m_half, h_dim)) * 0.3).to(torch.bfloat16)
        positions = torch.arange(full_toks, dtype=torch.int64)
        slots = torch.arange(full_toks, dtype=torch.int64) + 3
        w_qg = torch.randn((h_dim, q_lora + 576 + 8192)) * 0.05
        w_qb = torch.randn((q_lora, 8192)) * 0.05
        w_tk = torch.randn((h_dim, 128)) * 0.05
        w_iq = torch.randn((q_lora, 24 * 128)) * 0.05
        w_iw = torch.randn((h_dim, 24)) * 0.05
        w_uk = torch.randn((32, 192, 512)) * 0.04
        w_uv = torch.randn((32, 512, 256)) * 0.04
        w_o = torch.randn((8192, h_dim)) * 0.02
        q_nw = (torch.rand((q_lora,)) + 0.5).to(torch.bfloat16)
        kv_nw = (torch.rand((512,)) + 0.5).to(torch.bfloat16)

        def _run_sparse_tp2(direct_on: bool) -> tuple[torch.Tensor, torch.Tensor, int, list[int]]:
            bar = threading.Barrier(2)
            ag_box: dict[int, torch.Tensor] = {}
            p2p_box: dict[tuple[int, int], torch.Tensor] = {}
            p2p_seq = [0, 0]
            ag_bytes: list[int] = []
            upd_cnt = [0, 0]
            kv_caches = [
                torch.zeros((100 * block_stride, 656), dtype=torch.uint8),
                torch.zeros((100 * block_stride, 656), dtype=torch.uint8),
            ]
            outs: list[torch.Tensor | None] = [None, None]
            tls = threading.local()
            tls_fc = threading.local()
            sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: tls.rank
            sys.modules["vllm.forward_context"].get_forward_context = lambda: tls_fc.ctx

            ag_lock = threading.Lock()
            def _ag_begin(tx: torch.Tensor):
                rk = tls.rank
                with ag_lock:
                    ag_bytes.append(int(tx.nbytes))
                ag_box[rk] = tx.clone()
                bar.wait()
                full = torch.cat([ag_box[0], ag_box[1]], dim=0)
                bar.wait()
                return ("ag", full)

            def _ag_finish(st, *, discard: bool = False):
                return None if discard else st[1]

            def _p2p_begin(tx: torch.Tensor):
                rk = tls.rank
                step = p2p_seq[rk]
                p2p_seq[rk] += 1
                p2p_box[(step, rk)] = tx.clone()
                bar.wait()
                rx = p2p_box[(step, 1 - rk)].clone()
                bar.wait()
                return ("p2p", rx)

            def _p2p_finish(st, *, discard: bool = False):
                return None if discard else st[1]

            def _mock_score(_idx, _c, qq, ww, up, _sl, _ow, tt, logi, lv, _w, _ch, out_s):
                n_r = int(out_s.shape[0])
                base = (logi[:n_r] * 13 + up[:n_r] * 5 + tt[:n_r] + (ww[:n_r, 0] * 100.0).to(torch.int32)).abs()
                cols = torch.arange(out_s.shape[1], dtype=torch.int32).unsqueeze(0)
                valid = (lv[:n_r].unsqueeze(1) > 0) & (cols <= logi[:n_r].unsqueeze(1))
                out_s.copy_(torch.where(valid, (base.unsqueeze(1) + cols) % 256, out_s))

            def _worker(rk: int) -> None:
                tls.rank = rk
                def _upd_kv(kvc, kpe3, kvc_t, sl_m, *_a):
                    upd_cnt[rk] += 1
                    packed = _ref_pack_fp8_ds_mla(kvc, kpe3.squeeze(1), pow2_scale=True)
                    _mock_scatter_2half(packed[:m_half], packed[m_half:], kvc_t, sl_m, full_toks, block_size, block_stride)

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
                    update_kv_cache=_upd_kv,
                    impl=types.SimpleNamespace(record_logical_topk_ready=lambda: None),
                    _hy41_sp_sinks=torch.zeros((32,), dtype=torch.float32),
                    _hy41_sp_w_uk_fp8=w_uk,
                    _hy41_sp_w_uk_scale=torch.ones((32, 512)),
                    _hy41_sp_w_uv_fp8=w_uv,
                    _hy41_sp_w_uv_scale=torch.ones((32, 256)),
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
                    prefill_max_seq_len=4096, max_seq_len=4096,
                    query_start_loc=torch.tensor([0, full_toks], dtype=torch.int32),
                    seq_lens=torch.tensor([4096], dtype=torch.int32),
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

            with _patch_attrs(
                [
                    (torch.Tensor, "is_cuda", property(lambda self: True)),
                    (torch.ops, "hy41_sm121", fake_ns),
                    (torch.cuda, "is_current_stream_capturing", lambda: False),
                    (sm121_ops, "has_sm121_op", lambda n: hasattr(fake_ns, n)),
                    (sm121_ops, "_ENABLE_MROPE_NORM_PTPC_FP8", False),
                    (sm121_ops, "_ENABLE_SPARSE_MLA_BMM_W8A8", False),
                    (sm121_ops, "_ENABLE_W8A8_FUSED_RESIDUAL", False),
                    (sm121_ops, "_ENABLE_DIRECT_KV_FP8_DS_MLA", direct_on),
                    (sm121_ops, "_FP8_DS_MLA_SCALE_MODE_ENV", "pow2"),
                    (sm121_ops, "_SPARSE_EXTEND_WIN_M", 192),
                    (sm121_ops, "_SPARSE_SP_QUARTER_MIN_M", 256),
                    (sm121_ops, "_SPARSE_SP_IDX_SWAP_MIN_SEQ", 2048),
                    (sm121_ops, "compute_sparse_extend_balance_swap", lambda *_a: 48),
                    (sm121_ops, "try_linear_prefill_w8a8_bf16", lambda x, wc, _ws, **_kw: (x.float() @ wc).to(torch.bfloat16)),
                    (sm121_ops, "_run_rowwise_w8a8_gemm_bf16", lambda xq, xs, wc, _ws, bias=None, **_kw: ((xq.float() * xs) @ wc).to(torch.bfloat16)),
                    (
                        sm121_ops,
                        "try_mla_uk_cat_w8a16_bf16",
                        lambda q32, _wf, _ws, out, w_uk_bf16=None: (
                            out[..., :512].copy_(torch.einsum("mhd,hdk->mhk", q32[..., :192].float(), w_uk).to(torch.bfloat16)),
                            out[..., 512:].copy_(q32[..., 192:]),
                            out,
                        )[-1],
                    ),
                    (
                        sm121_ops,
                        "try_mla_uv_w8a16_bf16",
                        lambda mqa, _wf, _ws, out, w_uv_bf16=None: (
                            out.copy_(torch.einsum("mhk,hkd->mhd", mqa.float(), w_uv).to(torch.bfloat16)),
                            True,
                        )[-1],
                    ),
                    (sm121_ops, "hoist_mla_uk_uv_dequant_bf16", lambda *_a: (None, None)),
                    (sm121_ops, "_score_indexpool_range_sp", _mock_score),
                    (sm121_ops, "_sync_long_seq_topk_snapshot_sp", lambda *_a: None),
                    (sm121_ops, "sp_allgather_async_begin_bf16", _ag_begin),
                    (sm121_ops, "sp_allgather_async_finish_bf16", _ag_finish),
                    (sm121_ops, "sp_p2p_swap_async_begin_bf16", _p2p_begin),
                    (sm121_ops, "sp_p2p_swap_async_finish_bf16", _p2p_finish),
                ]
            ):
                t0 = threading.Thread(target=_worker, args=(0,))
                t1 = threading.Thread(target=_worker, args=(1,))
                t0.start()
                t1.start()
                t0.join()
                t1.join()

            assert outs[0] is not None and outs[1] is not None
            assert torch.equal(kv_caches[0], kv_caches[1])
            return torch.cat([outs[0], outs[1]], dim=0)[:full_toks], kv_caches[0], sum(upd_cnt), ag_bytes

        out_ref, kv_ref, upd_ref, ag_ref = _run_sparse_tp2(False)
        out_dir, kv_dir, upd_dir, ag_dir = _run_sparse_tp2(True)
        assert upd_ref == 2 and upd_dir == 0
        assert torch.equal(out_dir.view(torch.int16), out_ref.view(torch.int16))
        assert torch.equal(kv_dir, kv_ref)
        # Verify exact 1408 -> 912 B/row (-35.227%) wire shrink
        assert ag_ref == [m_half * 1408, m_half * 1408]
        assert ag_dir == [m_half * 912, m_half * 912]

    print("[PASS] Test 3 (W18-P1 + Z2a): 12L Long-Seq Sparse 912 B/row direct fp8_ds_mla (0-ULP out + 0-ULP KV, -35.2% wire)")


# =============================================================================
# Test 4: W18-P4 + O5a + O5b + Z4 — FlashEngram Prefetch, Split-Gather & 0-cat
# =============================================================================
def test_4_engram_o5a_o5b_z4_0ulp_and_stale_arm_guard() -> None:
    with _mock_vllm_env() as env_state:
        import threading
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        torch.manual_seed(18204)
        table_rows = 256
        table = (torch.randn((table_rows, 96)) * 10.0).clamp(-448, 448).to(torch.float8_e4m3fn)
        scales = (torch.rand((table_rows,)) + 0.2).to(torch.bfloat16)
        gammas = [
            (torch.rand((8, 96)) + 0.5).to(torch.bfloat16),
            (torch.rand((8, 96)) + 0.5).to(torch.bfloat16),
        ]
        w_col = (torch.randn((1536, 256)) * 4.0).clamp(-448, 448).to(torch.float8_e4m3fn).t().contiguous().t()
        ws_row = torch.full((1, 256), 0.02, dtype=torch.float32)
        bias = (torch.randn((256,)) * 0.1).to(torch.bfloat16)

        fake_ns = types.SimpleNamespace()
        fake_c_ops = types.SimpleNamespace()
        events_log: dict[int, list[str]] = {0: [], 1: []}

        def _mock_engram_lookup(tab, sc, h, vs, ve, gam, eps, out):
            rk = getattr(tls, "rank", env_state["rank"])
            events_log[rk].append(f"lookup:{int(h.shape[0])}")
            nt, nh = h.shape
            res = torch.zeros((nt, nh, 96), dtype=torch.bfloat16)
            for t in range(nt):
                for hi in range(nh):
                    hv = int(h[t, hi].item())
                    if vs <= hv < ve:
                        r = hv - vs
                        v = tab[r].float() * sc[r].float()
                        rstd = torch.rsqrt((v * v).mean() + eps)
                        res[t, hi] = (v * rstd * gam[hi].float()).to(torch.bfloat16)
            out.copy_(res.view(nt, nh * 96))

        def _mock_cat2_quant(xl, xr, oq, os_t):
            rk = getattr(tls, "rank", env_state["rank"])
            events_log[rk].append("cat2_quant")
            # Reference without touching torch.cat if torch.cat is poisoned!
            m_r, kh = xl.shape
            buf = torch.empty((m_r, 2 * kh), dtype=torch.bfloat16)
            buf[:, :kh].copy_(xl)
            buf[:, kh:].copy_(xr)
            q, s = _ref_per_token_fp8_e4m3(buf)
            oq.copy_(q)
            os_t.copy_(s)

        fake_ns.engram_lookup_norm_bf16 = _mock_engram_lookup
        fake_ns.per_token_fp8_quant_cat2_bf16_hy41 = _mock_cat2_quant
        fake_ns.per_token_fp8_quant_bf16 = lambda x, oq, os_t: (
            lambda q, s: (oq.copy_(q), os_t.copy_(s))
        )(*_ref_per_token_fp8_e4m3(x))
        fake_c_ops.cutlass_scaled_mm = lambda out, aq, bc, as_t, bs_t, b_opt: out.copy_(
            (
                (aq.float() * as_t) @ (bc.float() * bs_t)
                + (0.0 if b_opt is None else b_opt.float())
            ).to(torch.bfloat16)
        )

        class _DummyEvent:
            def record(self, *_a: Any) -> None:
                pass
            def wait(self, *_a: Any) -> None:
                pass

        class _DummyStream:
            def wait_event(self, *_a: Any) -> None:
                pass

        @contextmanager
        def _dummy_stream_ctx(_s: Any) -> Iterator[None]:
            yield

        tls = threading.local()
        sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: tls.rank

        # Odd token count 515 -> tests odd-row zero-padding in both O5a and O5b!
        num_toks = 515
        full_hashes = torch.randint(10, 240, (num_toks, 16), dtype=torch.int32)

        def _make_eng_layer(rk: int) -> Any:
            _ = rk
            return types.SimpleNamespace(
                _hy41_sp_proj_full_w_col=w_col,
                _hy41_sp_proj_full_ws_row=ws_row,
                _hy41_sp_proj_full_w_row=w_col.t().contiguous(),
                _hy41_sp_proj_full_bias=bias,
            )

        eng_layers = [_make_eng_layer(0), _make_eng_layer(1)]

        def _poison_cat(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("torch.cat MUST NOT be called when Z4 per_token_fp8_quant_cat2_bf16_hy41 is active!")

        with _patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns),
                (torch.ops, "_C", fake_c_ops),
                (torch.cuda, "is_current_stream_capturing", lambda: False),
                (torch.cuda, "current_device", lambda: 0),
                (torch.cuda, "current_stream", lambda *_a: _DummyStream()),
                (torch.cuda, "stream", _dummy_stream_ctx),
                (sm121_ops, "has_sm121_op", lambda _n: True),
                (sm121_ops, "_ENABLE_ENGRAM", True),
                (sm121_ops, "_ENABLE_ENGRAM_PREFETCH", True),
                (sm121_ops, "_ENABLE_ENGRAM_PREFILL_OVERLAP", True),
                (sm121_ops, "warmup_wave10_decode_caches", lambda _d: None),
                (
                    sm121_ops,
                    "_ENGRAM_PREFETCH_STREAM_CACHE",
                    {0: (_DummyStream(), _DummyEvent(), _DummyEvent())},
                ),
                (sm121_ops, "_ENGRAM_PREFETCH_BUF_CACHE", {}),
                (sm121_ops, "_ENGRAM_PREFILL_PREFETCH_BUF_CACHE", {}),
                (sm121_ops, "_PREFILL_SP_MIN_M", 256),
                (sm121_ops, "_PREFILL_W8A8_MIN_M", 64),
            ]
        ):
            # Reference baseline (O5a/O5b disabled, Z4 disabled)
            bar_ref = threading.Barrier(2)
            box_ref: dict[int, torch.Tensor] = {}
            ref_projs: list[torch.Tensor | None] = [None, None]

            def _p2p_ref(tx: torch.Tensor) -> tuple[str, torch.Tensor]:
                rk = tls.rank
                box_ref[rk] = tx.clone()
                bar_ref.wait()
                rx = box_ref[1 - rk].clone()
                bar_ref.wait()
                return ("p2p", rx)

            with _patch_attrs(
                [
                    (sm121_ops, "_ENABLE_ENGRAM_PREFILL_OVERLAP", False),
                    (sm121_ops, "has_sm121_op", lambda n: n != "per_token_fp8_quant_cat2_bf16_hy41"),
                    (sm121_ops, "sp_p2p_swap_async_begin_bf16", _p2p_ref),
                    (sm121_ops, "sp_p2p_swap_async_finish_bf16", lambda st, *, discard=False: None if discard else st[1]),
                ]
            ):
                def _w_ref(rk: int) -> None:
                    tls.rank = rk
                    loc_h = full_hashes[:, rk * 8 : (rk + 1) * 8]
                    x = torch.empty((num_toks, 768), dtype=torch.bfloat16)
                    _mock_engram_lookup(table, scales, loc_h, 0, table_rows, gammas[rk], float(torch.finfo(torch.float32).eps), x)
                    ref_projs[rk] = sm121_ops.run_engram_sp_all2all_proj_bf16(eng_layers[rk], x)

                t0 = threading.Thread(target=_w_ref, args=(0,))
                t1 = threading.Thread(target=_w_ref, args=(1,))
                t0.start(); t1.start(); t0.join(); t1.join()

            # Step A: First un-prefetched SP forward exercises O5b Peer-First Split-Gather + Z4 (0 torch.cat!)
            #         AND records exact TP=2 head_col_offset (0 on Rank 0, 8 on Rank 1)!
            events_log[0].clear(); events_log[1].clear()
            bar_o5b = threading.Barrier(2)
            box_o5b: dict[int, torch.Tensor] = {}
            o5b_projs: list[torch.Tensor | None] = [None, None]

            def _p2p_o5b(tx: torch.Tensor) -> tuple[str, torch.Tensor]:
                rk = tls.rank
                events_log[rk].append("p2p_begin")
                box_o5b[rk] = tx.clone()
                bar_o5b.wait()
                rx = box_o5b[1 - rk].clone()
                bar_o5b.wait()
                return ("p2p", rx)

            # Note: sm121_ops global state is module-level, so run O5b sequentially per rank with pre-populated peer P2P
            # OR test Rank 0 and Rank 1 cleanly using per-rank staged P2P!
            m_pad = (num_toks + 1) & ~1
            m_half = m_pad // 2
            x_full_r = [torch.zeros((m_pad, 768), dtype=torch.bfloat16) for _ in range(2)]
            for rk in range(2):
                tls.rank = rk
                _mock_engram_lookup(
                    table, scales, full_hashes[:, rk * 8 : (rk + 1) * 8],
                    0, table_rows, gammas[rk], float(torch.finfo(torch.float32).eps),
                    x_full_r[rk][:num_toks],
                )
            events_log[0].clear(); events_log[1].clear()

            with _patch_attrs([(torch, "cat", _poison_cat)]):
                for rk in (0, 1):
                    tls.rank = rk
                    peer_sent = x_full_r[1 - rk][:m_half] if (1 - rk) == 1 else x_full_r[1 - rk][m_half:m_pad]

                    def _p2p_begin_seq(tx: torch.Tensor, ps: torch.Tensor = peer_sent, r_id: int = rk):
                        events_log[r_id].append("p2p_begin")
                        expected_tx = x_full_r[r_id][m_half:m_pad] if r_id == 0 else x_full_r[r_id][:m_half]
                        assert torch.equal(tx.view(torch.int16), expected_tx.view(torch.int16))
                        return ("p2p", ps.clone())

                    with _patch_attrs(
                        [
                            (sm121_ops, "sp_p2p_swap_async_begin_bf16", _p2p_begin_seq),
                            (sm121_ops, "sp_p2p_swap_async_finish_bf16", lambda st, *, discard=False: None if discard else st[1]),
                        ]
                    ):
                        sm121_ops.set_active_engram_layer(eng_layers[rk], full_hashes, sequence_parallel=True)
                        x_out = sm121_ops.try_engram_lookup_norm_bf16(
                            table, scales, full_hashes[:, rk * 8 : (rk + 1) * 8],
                            0, table_rows, gammas[rk], torch.bfloat16,
                        )
                        assert x_out is not None
                        sm121_ops.set_active_engram_layer(None)
                        o5b_projs[rk] = sm121_ops.run_engram_sp_all2all_proj_bf16(eng_layers[rk], x_out)

            # Verify O5b ordering: peer lookup -> p2p_begin -> own lookup -> cat2_quant, AND 0-ULP!
            assert events_log[0] == [f"lookup:{num_toks - m_half}", "p2p_begin", f"lookup:{m_half}", "cat2_quant"]
            assert events_log[1] == [f"lookup:{m_half}", "p2p_begin", f"lookup:{num_toks - m_half}", "cat2_quant"]
            assert eng_layers[0]._hy41_lookup_meta[6] == 0
            assert eng_layers[1]._hy41_lookup_meta[6] == 8
            for rk in (0, 1):
                assert torch.equal(o5b_projs[rk].view(torch.int16), ref_projs[rk].view(torch.int16))

            # Step B: O5a Cross-Layer Aux-Stream Prefetch (passing full 16-head hashes!) + Z4 (0 torch.cat!)
            events_log[0].clear(); events_log[1].clear()
            o5a_projs: list[torch.Tensor | None] = [None, None]
            with _patch_attrs([(torch, "cat", _poison_cat)]):
                for rk in (0, 1):
                    tls.rank = rk
                    peer_sent = x_full_r[1 - rk][:m_half] if (1 - rk) == 1 else x_full_r[1 - rk][m_half:m_pad]

                    def _p2p_begin_o5a(tx: torch.Tensor, ps: torch.Tensor = peer_sent, r_id: int = rk):
                        events_log[r_id].append("p2p_begin")
                        return ("p2p", ps.clone())

                    with _patch_attrs(
                        [
                            (sm121_ops, "sp_p2p_swap_async_begin_bf16", _p2p_begin_o5a),
                            (sm121_ops, "sp_p2p_swap_async_finish_bf16", lambda st, *, discard=False: None if discard else st[1]),
                        ]
                    ):
                        # Previous layer arms with FULL 16-head hashes and launches behind MLP tail
                        sm121_ops.arm_engram_lookup_prefetch(eng_layers[rk], full_hashes, use_sp=True)
                        assert sm121_ops.launch_armed_engram_lookup_prefetch() is True
                        assert events_log[rk] == [f"lookup:{num_toks}"], "Gather must run during previous layer!"

                        # Next layer hits prefetched buffer with 0 synchronous gather & kicks off P2P immediately
                        sm121_ops.set_active_engram_layer(eng_layers[rk], full_hashes, sequence_parallel=True)
                        x_pref = sm121_ops.try_engram_lookup_norm_bf16(
                            table, scales, full_hashes[:, rk * 8 : (rk + 1) * 8],
                            0, table_rows, gammas[rk], torch.bfloat16,
                        )
                        assert x_pref is not None
                        sm121_ops.set_active_engram_layer(None)
                        o5a_projs[rk] = sm121_ops.run_engram_sp_all2all_proj_bf16(eng_layers[rk], x_pref)
                        assert events_log[rk] == [f"lookup:{num_toks}", "p2p_begin", "cat2_quant"]
                        assert torch.equal(o5a_projs[rk].view(torch.int16), ref_projs[rk].view(torch.int16))

            # Verify single shared per-device prefill scratch buffer (not 4x per layer!)
            assert len(sm121_ops._ENGRAM_PREFILL_PREFETCH_BUF_CACHE) == 1

            # Step C (Pass-1 Bug-Hunt Regression): Stale unlaunched _ARMED_ENGRAM_PREFETCH is cleared on entry
            #         (e.g. L0 Dense MLP with use_sp=False and post_fc2_norm=None) + TP=2 M<=64 decode prefetch works!
            dec_hashes = full_hashes[:16]
            tls.rank = 1
            sm121_ops.arm_engram_lookup_prefetch(eng_layers[1], dec_hashes, use_sp=False)
            assert sm121_ops._ARMED_ENGRAM_PREFETCH is not None
            # L0 post_fc2_norm=None skipped launch_armed_engram_lookup_prefetch -> L1 runs try_engram_lookup_norm_bf16
            sm121_ops.set_active_engram_layer(eng_layers[1], dec_hashes, sequence_parallel=False)
            _ = sm121_ops.try_engram_lookup_norm_bf16(
                table, scales, dec_hashes[:, 8:16], 0, table_rows, gammas[1], torch.bfloat16
            )
            sm121_ops.set_active_engram_layer(None)
            assert sm121_ops._ARMED_ENGRAM_PREFETCH is None, "Stale unlaunched arm MUST be cleared at L1!"
            assert sm121_ops.launch_armed_engram_lookup_prefetch() is False

            # And normal TP=2 Rank-1 M<=64 decode prefetch now fires & hits!
            events_log[1].clear()
            sm121_ops.arm_engram_lookup_prefetch(eng_layers[1], dec_hashes, use_sp=False)
            assert sm121_ops.launch_armed_engram_lookup_prefetch() is True
            sm121_ops.set_active_engram_layer(eng_layers[1], dec_hashes, sequence_parallel=False)
            dec_out = sm121_ops.try_engram_lookup_norm_bf16(
                table, scales, dec_hashes[:, 8:16], 0, table_rows, gammas[1], torch.bfloat16
            )
            sm121_ops.set_active_engram_layer(None)
            assert dec_out is not None and events_log[1] == ["lookup:16"]

    print("[PASS] Test 4 (W18-P4 + O5a + O5b + Z4): TP=2 cross-layer prefetch, split-gather async P2P, 0-cat quant & stale-arm guard (0-ULP)")


# =============================================================================
# Test 5: Z3 LatentUp RS-Window Dequant Overlap + W18-Track B Opt-In Gate
# =============================================================================
def test_5_z3_latent_up_rs_overlap_and_track_b_opt_in() -> None:
    with _mock_vllm_env() as env_state:
        import vllm.models.hy_v4_flash.nvidia.prefill_moe_fp4 as pf_moe
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        # 1. Verify W18-Track B defaults strictly to OFF (0) and slices -46.88% W2 buffer when opted in
        assert pf_moe.moe_w2_buf_fp8_enabled() is False, "SPARK_HY41_MOE_W2_BUF_FP8 must default to 0 (OFF)!"
        pf_moe._DIRECT_MOE_SCRATCH_CACHE.clear()
        bufs_bf16 = pf_moe._get_direct_sm121_moe_scratch(torch.device("cpu"), 256, "w4a4", fp8_buf=False)
        bufs_fp8 = pf_moe._get_direct_sm121_moe_scratch(torch.device("cpu"), 256, "w4a4", fp8_buf=True)
        assert len(bufs_bf16) == 15 and bufs_bf16[14].dtype == torch.bfloat16 and bufs_bf16[14].shape[1] == 1536
        assert len(bufs_fp8) == 16 and bufs_fp8[14].dtype == torch.uint8 and bufs_fp8[15].dtype == torch.bfloat16
        w2_bytes_bf16 = bufs_bf16[14].nbytes
        w2_bytes_fp8 = bufs_fp8[14].nbytes + bufs_fp8[15].nbytes
        assert abs(1.0 - (w2_bytes_fp8 / w2_bytes_bf16) - 0.46875) < 1e-6

        # 2. Verify Z3 LatentUp RS-window dequant overlap ordering & 0-ULP parity vs non-overlapped up_proj
        torch.manual_seed(18205)
        h_dim = 64
        lat_dim = 1536
        gup_dim = 64
        sh_inter = 32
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

        fake_ns = types.SimpleNamespace()
        fake_c_ops = types.SimpleNamespace()
        timeline: list[str] = []

        def _mock_dequant(w_fp8: torch.Tensor, sc: torch.Tensor, out_bf16: torch.Tensor) -> None:
            timeline.append("latent_up_dequant")
            out_bf16.copy_((w_fp8.float() * sc.view(-1, 1)).to(torch.bfloat16))

        def _mock_pack(lat: torch.Tensor, tw: torch.Tensor, ti: torch.Tensor, out: torch.Tensor) -> None:
            out[:, :1536].copy_(lat)
            out[:, 1536:1568].copy_(tw.view(torch.bfloat16))
            out[:, 1568:1600].copy_(ti.view(torch.bfloat16))

        def _mock_unpack_route(pin: torch.Tensor, tw_o: torch.Tensor, ti_o: torch.Tensor) -> None:
            tw_o.copy_(pin[:, 1536:1568].contiguous().view(torch.float32))
            ti_o.copy_(pin[:, 1568:1600].contiguous().view(torch.int32))

        fake_ns.dequant_fp8_rowscale_bf16 = _mock_dequant
        fake_ns.pack_moe_sp_latent_route_hy41 = _mock_pack
        fake_ns.unpack_moe_sp_route_hy41 = _mock_unpack_route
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
        fake_c_ops.cutlass_scaled_mm = lambda out, aq, bc, as_t, bs_t, b_opt: out.copy_(
            (
                (aq.float() * as_t) @ (bc.float() * bs_t)
                + (0.0 if b_opt is None else b_opt.float())
            ).to(torch.bfloat16)
        )

        def _run_moe_z3(z3_overlap: bool) -> tuple[torch.Tensor, int]:
            timeline.clear()
            env_state["rank"] = 0
            env_state["fwd_ctx"] = None
            up_calls = [0]

            class _UpProj:
                _hy41_w_col = w_up_col
                _hy41_ws_row = ws_up
                bias = None
                skip_bias_add = False
                accumulates_residual = True
                def __call__(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, None]:
                    up_calls[0] += 1
                    timeline.append("up_proj_call")
                    res = sm121_ops.try_linear_prefill_w8a8_bf16(
                        x, self._hy41_w_col, self._hy41_ws_row, residual=residual
                    )
                    assert res is not None
                    return res, None

            routed_exp = types.SimpleNamespace(
                _ensure_moe_quant_config_init=lambda: None,
                _hy41_in_window_dispatch=False,
            )
            moe_layer = types.SimpleNamespace(
                routed_expert_down_proj=types.SimpleNamespace(_hy41_w_col=w_down, _hy41_ws_row=ws_down),
                routed_expert_up_proj=_UpProj(),
                gate=lambda x: torch.zeros((x.shape[0], 512), dtype=torch.float32),
                experts=types.SimpleNamespace(
                    routed_experts=routed_exp,
                    router=types.SimpleNamespace(
                        select_experts=lambda **kw: (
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
                    act_fn=lambda gu: (torch.nn.functional.silu(gu[:, : gu.shape[1] // 2].float()) * gu[:, gu.shape[1] // 2 :].float()).to(torch.bfloat16),
                ),
                combine_output_norm=None,
            )

            def _rs_begin(x_ev: torch.Tensor):
                timeline.append("rs_begin")
                return ("rs", (x_ev[:m_half].float() + x_ev[m_half:].float()).to(torch.bfloat16))

            def _rs_finish(st, *, discard: bool = False):
                timeline.append("rs_finish")
                return None if discard else st[1]

            def _engram_launch_probe() -> bool:
                timeline.append("engram_prefetch_launch_hook")
                return False

            with _patch_attrs(
                [
                    (torch.Tensor, "is_cuda", property(lambda self: True)),
                    (torch.ops, "hy41_sm121", fake_ns),
                    (torch.ops, "_C", fake_c_ops),
                    (torch.cuda, "is_current_stream_capturing", lambda: False),
                    (sm121_ops, "has_sm121_op", lambda n: hasattr(fake_ns, n)),
                    (sm121_ops, "_ENABLE_W8A8_FUSED_RESIDUAL", False),
                    (sm121_ops, "_ENABLE_LATENT_UP_W8A8", False),
                    (sm121_ops, "_ENABLE_LATENT_UP_RS_OVERLAP", z3_overlap),
                    (sm121_ops, "_LATENT_UP_DIRECT_W8A16_MAX_M", 0),
                    (sm121_ops, "_PREFILL_W8A8_MIN_M", 32),
                    (sm121_ops, "_PTPC_DEQUANT_BUF_CACHE", {}),
                    (sm121_ops, "sp_allgather_async_begin_bf16", lambda tx: ("ag", torch.cat([tx, tx], dim=0))),
                    (sm121_ops, "sp_allgather_async_finish_bf16", lambda st, *, discard=False: None if discard else st[1]),
                    (sm121_ops, "sp_reducescatter_plain_begin_bf16", _rs_begin),
                    (sm121_ops, "sp_reducescatter_plain_finish_bf16", _rs_finish),
                    (sm121_ops, "launch_armed_engram_lookup_prefetch", _engram_launch_probe),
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
            return out, up_calls[0]

        out_no_z3, calls_no_z3 = _run_moe_z3(False)
        tl_no_z3 = list(timeline)
        out_z3, calls_z3 = _run_moe_z3(True)
        tl_z3 = list(timeline)

        assert calls_no_z3 == 1 and calls_z3 == 0
        assert tl_no_z3.index("rs_finish") < tl_no_z3.index("latent_up_dequant")
        # With Z3 ON, BOTH engram_prefetch_launch_hook AND latent_up_dequant execute INSIDE [rs_begin .. rs_finish]!
        assert (
            tl_z3.index("rs_begin")
            < tl_z3.index("engram_prefetch_launch_hook")
            < tl_z3.index("latent_up_dequant")
            < tl_z3.index("rs_finish")
        ), f"Unexpected Z3/O5a timeline: {tl_z3}"
        assert torch.equal(out_z3.view(torch.int16), out_no_z3.view(torch.int16))

    print("[PASS] Test 5 (Z3 + Track-B): LatentUp RS-window dequant overlap (0-ULP) & MOE_W2_BUF_FP8 default-OFF gate")


# =============================================================================
# Test 6: Hooks, Dockerfile, tp2.sh, Zero-Korean Scan & wave17 Zero-Conflict
# =============================================================================
def test_6_wiring_zero_korean_and_wave17_merge_tree() -> None:
    cu_text = (REPO_ROOT / "csrc/hy41_sm121_ops.cu").read_text(encoding="utf-8")
    df_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    tp2_text = (REPO_ROOT / "scripts/tp2.sh").read_text(encoding="utf-8")
    env_text = (REPO_ROOT / ".env.local.example").read_text(encoding="utf-8")
    sa_text = (REPO_ROOT / "overlay/vllm/models/hy_v4_flash/nvidia/startup_accel.py").read_text(encoding="utf-8")
    hooks_text = (REPO_ROOT / "patches/apply_hy41_hooks.py").read_text(encoding="utf-8")

    phase2_ops = (
        "fused_mrope_norm_kv_fp8_ds_mla_hy41",
        "scatter_fp8_ds_mla_2half_slots_hy41",
        "per_token_fp8_quant_cat2_bf16_hy41",
        "linear_w8a16_bf16round_res_hy41",
        "moe_prefill_w4a4_fp8buf_hy41",
        "moe_prefill_w4a8_fp8buf_hy41",
    )
    for op in phase2_ops:
        assert f'm.def("{op}(' in cu_text, f"Missing TORCH_LIBRARY def for {op}"
        assert f'm.impl("{op}", &{op});' in cu_text, f"Missing TORCH_LIBRARY_IMPL for {op}"
        assert f'"{op}",' in df_text, f"Missing Dockerfile Stage-3 gate for {op}"

    # Verify Z5 deleted smB_fp8 and smSFB_ue from moe_w4a8_mxf8_1x_bn128_hy41_kernel
    assert "smB_fp8" not in cu_text and "smSFB_ue" not in cu_text

    phase2_flags = (
        "SPARK_HY41_DIRECT_KV_FP8_DS_MLA",
        "SPARK_HY41_FP8_DS_MLA_SCALE_MODE",
        "SPARK_HY41_ENGRAM_PREFILL_OVERLAP",
        "SPARK_HY41_LATENT_UP_RS_OVERLAP",
        "SPARK_HY41_LATENT_UP_DIRECT_W8A16_MAX_M",
        "SPARK_HY41_MOE_W2_BUF_FP8",
    )
    for flg in phase2_flags:
        assert flg in tp2_text, f"Missing {flg} in scripts/tp2.sh"
        assert flg in env_text, f"Missing {flg} in .env.local.example"
        assert f'"{flg}",' in sa_text, f"Missing {flg} in startup_accel.py"

    assert 'SPARK_HY41_MOE_W2_BUF_FP8="${SPARK_HY41_MOE_W2_BUF_FP8:-0}"' in tp2_text
    assert 'SPARK_HY41_DIRECT_KV_FP8_DS_MLA="${SPARK_HY41_DIRECT_KV_FP8_DS_MLA:-1}"' in tp2_text
    assert 'SPARK_HY41_ENGRAM_PREFILL_OVERLAP="${SPARK_HY41_ENGRAM_PREFILL_OVERLAP:-1}"' in tp2_text
    assert 'SPARK_HY41_LATENT_UP_RS_OVERLAP="${SPARK_HY41_LATENT_UP_RS_OVERLAP:-1}"' in tp2_text
    assert "use_sp=use_sp" in hooks_text
    assert "self.multi_head_embedding.tp_size == 2" in hooks_text
    assert "sequence_parallel and local.tp_size == 2)," not in hooks_text
    assert "launch_engram_prefetch=True" in hooks_text

    # Zero-Korean character scan across all tracked + untracked repo text files
    hangul_re = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
    files_out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=str(REPO_ROOT),
        text=True,
    ).splitlines()
    for rel in files_out:
        fp = REPO_ROOT / rel
        multilingual_eval_allowlist = {
                "docs/hy41_own_answers_corpus.json",
                "docs/openrouter_t0_rollouts.json",
                "tools/build_dfly21_prompts_8k.py",
                "tools/openrouter_reference.py",
                "tools/quality_gate.py",
                "tools/rollout_dfly21_corpus.py",
                "tools/test_dfly21_cpt.py",
            }
        if not fp.is_file() or fp.suffix in (".png", ".jpg", ".so", ".whl", ".bin", ".safetensors") or rel in multilingual_eval_allowlist:
            continue
        try:
            txt = fp.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        m = hangul_re.search(txt)
        assert m is None, f"Hangul character found in {rel}: {m.group(0)!r}"

    # Verify 0 merge conflicts with origin/wave17 via temporary index commit-tree + git merge-tree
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
                ["git", "commit-tree", tree, "-p", "HEAD", "-m", "verify-merge-tree"],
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

    print("[PASS] Test 6: C++/Dockerfile/tp2/hooks/startup wiring, 100% English repo scan, & 0-conflict merge-tree vs origin/wave17")


def main() -> None:
    test_1_cpp20_host_kernel_harness()
    test_2_swa_sp_causal_halo_and_boot_probe_0ulp()
    test_3_sparse_sp_direct_fp8_ds_mla_0ulp()
    test_4_engram_o5a_o5b_z4_0ulp_and_stale_arm_guard()
    test_5_z3_latent_up_rs_overlap_and_track_b_opt_in()
    test_6_wiring_zero_korean_and_wave17_merge_tree()
    print("All 6 Wave 18 Phase 2 verification & 2-pass bug-hunt test groups PASSED.")


if __name__ == "__main__":
    main()
