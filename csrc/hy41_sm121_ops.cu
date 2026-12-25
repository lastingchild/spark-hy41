// SPDX-License-Identifier: Apache-2.0
// Zero-spill AOT SM121 native CUDA kernels for Tencent Hy4.1-flash on NVIDIA GB10.
// Every kernel is verified at image build time by csrc/build_ops.py for
// STACK=0, LOCAL=0 under -gencode=arch=compute_121a,code=sm_121a.
//
// Operators registered under `torch.ops.hy41_sm121`:
//   1. `ihc_fold_mean_f32`: exact 4-stream iHC fold mean in FP32 (`hc_fold_pre_engram`)
//   2. `clamped_swiglu_bf16`: branchless clamped SwiGLU (`swiglu_limit = 10.0`)
//   3. `roce_stage_v4`: 128-bit streaming RoCE DirectMesh staging
//   4. `roce_add_sys_bf16_v4`: 128-bit system-scope peer BF16 reduce
//   5. `sink_mla_extend_bf16`: zero-spill SM121 Tensor-Core (`m16n8k16`) sink-aware
//      paged `fp8_ds_mla` (656 B/tok) prefill extend kernel for BOTH 32-head SWA
//      layers (`win=512`, missing in FlashInfer 0.7.7 prefill!) and 16-head Sparse
//      layers (`top-2048`), with active-chunk `-1` bitmask compaction
//   6. `roce_oneshot_allreduce_rmsnorm_bf16`: SparkNet ABI v10 one-shot RoCE AllReduce
//      + optional residual + FP32 `H=3072` Sandwich RMSNorm in 1 kernel launch
//      (saves 84 kernel launches + 168 x [T, 3072] global transfers per forward pass)
//   7. `topk16_sigmoid_bias_512`: single-warp 512-expert Top-16 sigmoid + expert_bias
//      + renormalize + scale router (`0 B` SMEM, `0` extra scratch allocations)
//   8. `fused_sigmoid_gate_mul_bf16`: 128-bit vectorized `x * sigmoid(gate)` for Gated MLA
//   9. `engram_lookup_norm_bf16` & `engram_gated_update_bf16`: zero-spill SM121 native
//      FlashEngram gather+dequant+RMSNorm and 4-stream gated update (`L1, L11, L21, L31`)

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Optional.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

// =============================================================================
// Common PTX, FP8/BF16 conversion, and math helpers
// =============================================================================

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNegFltMax = -3.4028234663852886e38f;

__device__ __forceinline__ float exact_sigmoid(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float bf16_round_to_f32(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float decode_e4m3_u8(uint8_t b) {
  const __nv_fp8_storage_t st = static_cast<__nv_fp8_storage_t>(b);
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(st, __NV_E4M3);
  return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ uint4 dequant_fp8x8_to_bf16_u4(uint2 fp8_8, float scale) {
  uint4 out_v;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
  const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&fp8_8);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __half2_raw hr2 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p16[i]), __NV_E4M3);
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr2));
    op[i] = __floats2bfloat162_rn(__fmul_rn(f2.x, scale), __fmul_rn(f2.y, scale));
  }
  return out_v;
}

__device__ __forceinline__ void cp_async_16b_pred(
    uint32_t smem_addr,
    const void* gmem_ptr,
    int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
               : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_b16(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans_b16(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  const uint32_t u = (f == 0.0f) ? 0x00000000u : __float_as_uint(f);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float clamp_router_sel(float score, float bias) {
  const float sel = __fadd_rn(score, bias);
  return (sel == sel && sel > kNegFltMax) ? sel : kNegFltMax;
}

template <typename InT>
__device__ __forceinline__ float load_float_scalar(const InT* src);

template <>
__device__ __forceinline__ float load_float_scalar<__nv_bfloat16>(const __nv_bfloat16* src) {
  return __bfloat162float(*src);
}

// =============================================================================
// 1. Exact 4-stream iHC fold mean extraction in FP32 (`hc_fold_pre_engram`)
// =============================================================================

__global__ __launch_bounds__(256) void ihc_fold_mean_f32_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ post_gates,
    int64_t row_idx,
    int64_t hidden) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= hidden) {
    return;
  }
  const float p0 = post_gates[row_idx * 4 + 0];
  const float p1 = post_gates[row_idx * 4 + 1];
  const float p2 = post_gates[row_idx * 4 + 2];
  const float p3 = post_gates[row_idx * 4 + 3];

  const float xv = __bfloat162float(x[row_idx * hidden + idx]);
  const int64_t base = row_idx * 4 * hidden + idx;
  const float r0 = __bfloat162float(residual[base + 0 * hidden]);
  const float r1 = __bfloat162float(residual[base + 1 * hidden]);
  const float r2 = __bfloat162float(residual[base + 2 * hidden]);
  const float r3 = __bfloat162float(residual[base + 3 * hidden]);

  const float h0 = __bfloat162float(__float2bfloat16_rn(fmaf(p0, xv, r0)));
  const float h1 = __bfloat162float(__float2bfloat16_rn(fmaf(p1, xv, r1)));
  const float h2 = __bfloat162float(__float2bfloat16_rn(fmaf(p2, xv, r2)));
  const float h3 = __bfloat162float(__float2bfloat16_rn(fmaf(p3, xv, r3)));

  out[idx] = 0.25f * ((h0 + h1) + (h2 + h3));
}

// =============================================================================
// 2. Branchless clamped SwiGLU (`swiglu_limit = 10.0` for Hy4.1-flash MoE)
// =============================================================================

__global__ __launch_bounds__(256) void clamped_swiglu_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate_up,
    int64_t num_rows,
    int64_t inter_dim,
    float limit) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = num_rows * inter_dim;
  if (tid >= total) {
    return;
  }
  const int64_t row = tid / inter_dim;
  const int64_t col = tid - row * inter_dim;
  float g = __bfloat162float(gate_up[row * (2 * inter_dim) + col]);
  float u = __bfloat162float(gate_up[row * (2 * inter_dim) + inter_dim + col]);
  g = fminf(g, limit);
  u = fminf(fmaxf(u, -limit), limit);
  const float silu_g = g / (1.0f + expf(-g));
  out[tid] = __float2bfloat16_rn(silu_g * u);
}

// =============================================================================
// 3 & 4. 128-bit streaming RoCE DirectMesh staging & volatile peer BF16 reduce
// =============================================================================

__global__ __launch_bounds__(256) void roce_stage_v4_kernel(
    uint4* __restrict__ dst_sys,
    const uint4* __restrict__ src_gpu,
    int64_t n_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec4) {
    return;
  }
  const uint4 v = __ldcs(src_gpu + idx);
  __stcs(dst_sys + idx, v);
}

__global__ __launch_bounds__(256) void roce_add_sys_bf16_v4_kernel(
    uint4* __restrict__ out_vec,
    const uint4* __restrict__ local_vec,
    const uint4* __restrict__ peer_sys_vec,
    int64_t n_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec4) {
    return;
  }
  const uint4 lv = local_vec[idx];
  uint4 pv;
  asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
               : "l"(peer_sys_vec + idx)
               : "memory");

  uint4 ov;
  const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 lf = __bfloat1622float2(l2[i]);
    const float2 pf = __bfloat1622float2(p2[i]);
    o2[i] = __floats2bfloat162_rn(lf.x + pf.x, lf.y + pf.y);
  }
  out_vec[idx] = ov;
}

// =============================================================================
// 5. Sink-Aware SM121 MLA Prefill Extend Kernels (`32h` SWA + `16h` Sparse)
//    - Supports arbitrary `-1` positions (leading `-1`s in FlashWindowIndexer
//      and trailing/interior `-1`s in FlashCompressedIndexer) via 1-pass
//      active-chunk bitmask compaction (`capacity <= 4096` = `128` chunks).
//    - Writes directly to `[rows, num_heads, 512]` BF16 with `__stcs` (0 transpose).
// =============================================================================

constexpr int kMlaMaxChunks = 128;  // up to 4096 top-k / window capacity

#define HY41_MLA_16_TILES(OP) \
  OP(0); OP(1); OP(2); OP(3); OP(4); OP(5); OP(6); OP(7); \
  OP(8); OP(9); OP(10); OP(11); OP(12); OP(13); OP(14); OP(15)

#define HY41_MLA_8_TILES(OP) \
  OP(0); OP(1); OP(2); OP(3); OP(4); OP(5); OP(6); OP(7)

struct SinkMla32hSmem {
  uint4 smQ[32][72];                     // 36,864 B
  uint4 smK_nope[32][64];                // 32,768 B
  uint4 smK_rope[32][8];                 //  4,096 B
  uint4 smStaged[32][41];                // 20,992 B
  uint4 smP[32][4];                      //  2,048 B
  float smMax[32][4];                    //    512 B
  float smSum[32][4];                    //    512 B
  uint32_t smChunkMask[kMlaMaxChunks];   //    512 B
  uint16_t smActiveChunks[kMlaMaxChunks];//    256 B
  int32_t smSlotsNxt[32];                //    128 B
  int32_t smNumActive;                   //      4 B
};  // Total = 98,692 B (96.38 KiB <= 99.0 KiB SM121 max dynamic SMEM)

struct SinkMla16hSmem {
  uint4 smQ[16][72];                     // 18,432 B
  uint4 smK_nope[32][64];                // 32,768 B
  uint4 smK_rope[32][8];                 //  4,096 B
  uint4 smStaged[32][41];                // 20,992 B
  float4 smQktHalf[4][32];               //  2,048 B
  uint4 smP[16][4];                      //  1,024 B
  float smMax[16][4];                    //    256 B
  float smSum[16][4];                    //    256 B
  uint32_t smChunkMask[kMlaMaxChunks];   //    512 B
  uint16_t smActiveChunks[kMlaMaxChunks];//    256 B
  int32_t smSlotsNxt[32];                //    128 B
  int32_t smNumActive;                   //      4 B
};  // Total = 80,772 B (78.88 KiB <= 99.0 KiB SM121 max dynamic SMEM)

__global__ void __launch_bounds__(256, 1) sink_mla_extend_bf16_32h_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,      // [rows, 32, 576]
    const uint8_t* __restrict__ kv_ptr,           // [num_pages, >= 64 * 656]
    const int32_t* __restrict__ indices_ptr,      // [rows, capacity]
    const float* __restrict__ sinks_ptr,          // [32] or nullptr
    __nv_bfloat16* __restrict__ out_ptr,          // [rows, 32, 512] contiguous
    int64_t rows,
    int64_t num_pages,
    int64_t page_stride_bytes,
    int64_t q_stride_row,
    int64_t q_stride_h,
    int64_t idx_stride_row,
    int capacity,
    float scale_log2) {
  constexpr int kBI = 32;
  constexpr int kSegsPerRec = 41;
  constexpr int kFullCopies = kBI * kSegsPerRec;  // 1312

  extern __shared__ __align__(16) uint8_t smem_raw[];
  SinkMla32hSmem& sm = *reinterpret_cast<SinkMla32hSmem*>(smem_raw);

  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int m_warp = warp_id >> 2;  // 0..1 -> 16 heads each
  const int n_warp = warp_id & 3;   // 0..3 -> 8 keys in QK^T, 128 dims in PV
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int a_r = lane & 15;
  const int a_c_lane = lane >> 4;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  const int h_lo = m_warp * 16 + grp;
  const int h_hi = h_lo + 8;

  const float sink_lo = (sinks_ptr != nullptr) ? __ldg(sinks_ptr + h_lo) : -INFINITY;
  const float sink_hi = (sinks_ptr != nullptr) ? __ldg(sinks_ptr + h_hi) : -INFINITY;
  float m_lo = isfinite(sink_lo) ? (sink_lo * kLog2e) : -INFINITY;
  float m_hi = isfinite(sink_hi) ? (sink_hi * kLog2e) : -INFINITY;
  float l_lo = isfinite(sink_lo) ? 1.0f : 0.0f;
  float l_hi = isfinite(sink_hi) ? 1.0f : 0.0f;

  float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
  float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
  float o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;
  float o3_0 = 0.0f, o3_1 = 0.0f, o3_2 = 0.0f, o3_3 = 0.0f;
  float o4_0 = 0.0f, o4_1 = 0.0f, o4_2 = 0.0f, o4_3 = 0.0f;
  float o5_0 = 0.0f, o5_1 = 0.0f, o5_2 = 0.0f, o5_3 = 0.0f;
  float o6_0 = 0.0f, o6_1 = 0.0f, o6_2 = 0.0f, o6_3 = 0.0f;
  float o7_0 = 0.0f, o7_1 = 0.0f, o7_2 = 0.0f, o7_3 = 0.0f;
  float o8_0 = 0.0f, o8_1 = 0.0f, o8_2 = 0.0f, o8_3 = 0.0f;
  float o9_0 = 0.0f, o9_1 = 0.0f, o9_2 = 0.0f, o9_3 = 0.0f;
  float o10_0 = 0.0f, o10_1 = 0.0f, o10_2 = 0.0f, o10_3 = 0.0f;
  float o11_0 = 0.0f, o11_1 = 0.0f, o11_2 = 0.0f, o11_3 = 0.0f;
  float o12_0 = 0.0f, o12_1 = 0.0f, o12_2 = 0.0f, o12_3 = 0.0f;
  float o13_0 = 0.0f, o13_1 = 0.0f, o13_2 = 0.0f, o13_3 = 0.0f;
  float o14_0 = 0.0f, o14_1 = 0.0f, o14_2 = 0.0f, o14_3 = 0.0f;
  float o15_0 = 0.0f, o15_1 = 0.0f, o15_2 = 0.0f, o15_3 = 0.0f;

  const int32_t* row_idx = indices_ptr + row * idx_stride_row;
  const int num_chunks = (capacity + kBI - 1) / kBI;

  for (int c = warp_id; c < num_chunks; c += 8) {
    const int pos = (c << 5) + lane;
    const int32_t sl = (pos < capacity) ? row_idx[pos] : -1;
    const uint32_t mask = __ballot_sync(0xffffffffu, sl >= 0 && (sl >> 6) < num_pages);
    if (lane == 0) {
      sm.smChunkMask[c] = mask;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    int count = 0;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    for (int base_c = 0; base_c < num_chunks; base_c += 32) {
      const int c = base_c + lane;
      const bool active = (c < num_chunks) && (sm.smChunkMask[c] != 0u);
      const uint32_t bmask = __ballot_sync(0xffffffffu, active);
      if (active) {
        sm.smActiveChunks[count + __popc(bmask & lane_lt_mask)] = static_cast<uint16_t>(c);
      }
      count += __popc(bmask);
    }
    if (lane == 0) {
      sm.smNumActive = count;
    }
  }
  __syncthreads();

  auto stage_kv_full = [&](const int32_t* slots_arr) {
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int e = k * 256 + tx;
      if (e < kFullCopies) {
        const int ri = e / kSegsPerRec;
        const int si = e - ri * kSegsPerRec;
        const int32_t sl = slots_arr[ri];
        const uint32_t dst_s = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smStaged[ri][si]));
        if (sl >= 0 && (sl >> 6) < num_pages) {
          const uint8_t* gsrc = kv_ptr + static_cast<int64_t>(sl >> 6) * page_stride_bytes +
                                static_cast<int64_t>(sl & 63) * 656 + si * 16;
          cp_async_16b_pred(dst_s, gsrc, 16);
        } else {
          cp_async_16b_pred(dst_s, kv_ptr, 0);
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  const int num_active = sm.smNumActive;
  if (num_active > 0) {
    if (tx < 32) {
      const int c0 = static_cast<int>(sm.smActiveChunks[0]);
      const int pos = (c0 << 5) + tx;
      sm.smSlotsNxt[tx] = (pos < capacity) ? row_idx[pos] : -1;
    }
    __syncthreads();

    stage_kv_full(sm.smSlotsNxt);

    const __nv_bfloat16* q_row = q_ptr + row * q_stride_row;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int idx = tx + i * 256;  // 0..2303 (32 * 72)
      const int h = idx / 72;
      const int v8 = idx - h * 72;
      const __nv_bfloat16* gq = q_row + static_cast<int64_t>(h) * q_stride_h + v8 * 8;
      uint4 qv;
      if ((reinterpret_cast<uintptr_t>(gq) & 15u) == 0u) {
        qv = *reinterpret_cast<const uint4*>(gq);
      } else {
        const uint2 lo2 = *reinterpret_cast<const uint2*>(gq);
        const uint2 hi2 = *reinterpret_cast<const uint2*>(gq + 4);
        qv = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
      }
      sm.smQ[h][v8 ^ (h & 7)] = qv;
    }

    const int qh_r = m_warp * 16 + a_r;
    const int key_r_qkt = n_warp * 8 + (lane & 7);
    const int b_c_lane = (lane >> 3) & 1;

#pragma unroll 1
    for (int ai = 0; ai < num_active; ++ai) {
      const int cur_c = static_cast<int>(sm.smActiveChunks[ai]);
      const uint32_t cur_mask32 = sm.smChunkMask[cur_c];

      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncthreads();

      if (ai + 1 < num_active && tx < 32) {
        const int nxt_c = static_cast<int>(sm.smActiveChunks[ai + 1]);
        const int pos = (nxt_c << 5) + tx;
        sm.smSlotsNxt[tx] = (pos < capacity) ? row_idx[pos] : -1;
      }

#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int key_row = half * 16 + (tx >> 4);
        const int sub = tx & 15;
        const bool valid = ((cur_mask32 >> key_row) & 1u) != 0u;
        const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
          const float4 sc4 = *reinterpret_cast<const float4*>(&sm.smStaged[key_row][32]);
          const uint2* fp8_base = reinterpret_cast<const uint2*>(&sm.smStaged[key_row][0]);
          sm.smK_nope[key_row][(0 + sub) ^ (key_row & 7)] =
              dequant_fp8x8_to_bf16_u4(fp8_base[0 + sub], sc4.x);
          sm.smK_nope[key_row][(16 + sub) ^ (key_row & 7)] =
              dequant_fp8x8_to_bf16_u4(fp8_base[16 + sub], sc4.y);
          sm.smK_nope[key_row][(32 + sub) ^ (key_row & 7)] =
              dequant_fp8x8_to_bf16_u4(fp8_base[32 + sub], sc4.z);
          sm.smK_nope[key_row][(48 + sub) ^ (key_row & 7)] =
              dequant_fp8x8_to_bf16_u4(fp8_base[48 + sub], sc4.w);
          if (sub < 8) {
            sm.smK_rope[key_row][sub ^ (key_row & 7)] = sm.smStaged[key_row][33 + sub];
          }
        } else {
          sm.smK_nope[key_row][(0 + sub) ^ (key_row & 7)] = zero_v;
          sm.smK_nope[key_row][(16 + sub) ^ (key_row & 7)] = zero_v;
          sm.smK_nope[key_row][(32 + sub) ^ (key_row & 7)] = zero_v;
          sm.smK_nope[key_row][(48 + sub) ^ (key_row & 7)] = zero_v;
          if (sub < 8) {
            sm.smK_rope[key_row][sub ^ (key_row & 7)] = zero_v;
          }
        }
      }
      __syncthreads();

      if (ai + 1 < num_active) {
        stage_kv_full(sm.smSlotsNxt);
      }

      float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
#pragma unroll 4
      for (int ks = 0; ks < 32; ++ks) {
        uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
        ldmatrix_x4_b16(
            qa0,
            qa1,
            qa2,
            qa3,
            static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm.smQ[qh_r][(ks * 2 + a_c_lane) ^ (qh_r & 7)])));
        ldmatrix_x2_b16(
            kb0,
            kb1,
            static_cast<uint32_t>(__cvta_generic_to_shared(
                &sm.smK_nope[key_r_qkt][(ks * 2 + b_c_lane) ^ (key_r_qkt & 7)])));
        mma_m16n8k16_bf16_f32(sc0, sc1, sc2, sc3, qa0, qa1, qa2, qa3, kb0, kb1);
      }
#pragma unroll
      for (int kr = 0; kr < 4; ++kr) {
        uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
        ldmatrix_x4_b16(
            qa0,
            qa1,
            qa2,
            qa3,
            static_cast<uint32_t>(__cvta_generic_to_shared(
                &sm.smQ[qh_r][(64 + kr * 2 + a_c_lane) ^ (qh_r & 7)])));
        ldmatrix_x2_b16(
            kb0,
            kb1,
            static_cast<uint32_t>(__cvta_generic_to_shared(
                &sm.smK_rope[key_r_qkt][(kr * 2 + b_c_lane) ^ (key_r_qkt & 7)])));
        mma_m16n8k16_bf16_f32(sc0, sc1, sc2, sc3, qa0, qa1, qa2, qa3, kb0, kb1);
      }

      const int k0 = n_warp * 8 + tig * 2;
      const int k1 = k0 + 1;
      const bool v0 = ((cur_mask32 >> k0) & 1u) != 0u;
      const bool v1 = ((cur_mask32 >> k1) & 1u) != 0u;
      sc0 = v0 ? (sc0 * scale_log2) : -INFINITY;
      sc1 = v1 ? (sc1 * scale_log2) : -INFINITY;
      sc2 = v0 ? (sc2 * scale_log2) : -INFINITY;
      sc3 = v1 ? (sc3 * scale_log2) : -INFINITY;

      float wmax_lo = fmaxf(sc0, sc1);
      float wmax_hi = fmaxf(sc2, sc3);
      wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 2));
      wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 1));
      wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 2));
      wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 1));
      if (tig == 0) {
        sm.smMax[h_lo][n_warp] = wmax_lo;
        sm.smMax[h_hi][n_warp] = wmax_hi;
      }
      __syncthreads();

      const float cm_lo =
          fmaxf(fmaxf(sm.smMax[h_lo][0], sm.smMax[h_lo][1]), fmaxf(sm.smMax[h_lo][2], sm.smMax[h_lo][3]));
      const float cm_hi =
          fmaxf(fmaxf(sm.smMax[h_hi][0], sm.smMax[h_hi][1]), fmaxf(sm.smMax[h_hi][2], sm.smMax[h_hi][3]));
      const float m_new_lo = fmaxf(m_lo, cm_lo);
      const float m_new_hi = fmaxf(m_hi, cm_hi);
      const float alpha_lo = (m_new_lo == -INFINITY) ? 0.0f : exp2f(m_lo - m_new_lo);
      const float alpha_hi = (m_new_hi == -INFINITY) ? 0.0f : exp2f(m_hi - m_new_hi);
      m_lo = m_new_lo;
      m_hi = m_new_hi;

      const float p0 = v0 ? exp2f(sc0 - m_lo) : 0.0f;
      const float p1 = v1 ? exp2f(sc1 - m_lo) : 0.0f;
      const float p2 = v0 ? exp2f(sc2 - m_hi) : 0.0f;
      const float p3 = v1 ? exp2f(sc3 - m_hi) : 0.0f;

      reinterpret_cast<__nv_bfloat162*>(&sm.smP[h_lo][n_warp ^ ((h_lo >> 1) & 3)])[tig] =
          __floats2bfloat162_rn(p0, p1);
      reinterpret_cast<__nv_bfloat162*>(&sm.smP[h_hi][n_warp ^ ((h_hi >> 1) & 3)])[tig] =
          __floats2bfloat162_rn(p2, p3);

      float wsum_lo = p0 + p1;
      float wsum_hi = p2 + p3;
      wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 2);
      wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 1);
      wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 2);
      wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 1);
      if (tig == 0) {
        sm.smSum[h_lo][n_warp] = wsum_lo;
        sm.smSum[h_hi][n_warp] = wsum_hi;
      }

#define HY41_RESCALE_32H(NI) \
  o##NI##_0 *= alpha_lo;     \
  o##NI##_1 *= alpha_lo;     \
  o##NI##_2 *= alpha_hi;     \
  o##NI##_3 *= alpha_hi
      HY41_MLA_16_TILES(HY41_RESCALE_32H);
#undef HY41_RESCALE_32H

      __syncthreads();

      l_lo = fmaf(l_lo, alpha_lo, (sm.smSum[h_lo][0] + sm.smSum[h_lo][1]) + (sm.smSum[h_lo][2] + sm.smSum[h_lo][3]));
      l_hi = fmaf(l_hi, alpha_hi, (sm.smSum[h_hi][0] + sm.smSum[h_hi][1]) + (sm.smSum[h_hi][2] + sm.smSum[h_hi][3]));

      const int k_steps_pv = ((cur_mask32 >> 16) != 0u) ? 2 : 1;
      for (int ki = 0; ki < k_steps_pv; ++ki) {
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4_b16(
            pa0,
            pa1,
            pa2,
            pa3,
            static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm.smP[qh_r][(ki * 2 + a_c_lane) ^ ((qh_r >> 1) & 3)])));
        const int kn_row = ki * 16 + a_r;
#define HY41_PV_32H(NI)                                                                          \
  do {                                                                                           \
    uint32_t kb0, kb1;                                                                           \
    ldmatrix_x2_trans_b16(                                                                       \
        kb0,                                                                                     \
        kb1,                                                                                     \
        static_cast<uint32_t>(__cvta_generic_to_shared(                                          \
            &sm.smK_nope[kn_row][(n_warp * 16 + (NI)) ^ (kn_row & 7)])));                        \
    mma_m16n8k16_bf16_f32(o##NI##_0, o##NI##_1, o##NI##_2, o##NI##_3, pa0, pa1, pa2, pa3, kb0, kb1); \
  } while (0)
        HY41_MLA_16_TILES(HY41_PV_32H);
#undef HY41_PV_32H
      }
    }
  }

  __syncthreads();
  const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
#define HY41_STAGE_OUT_32H(NI)                                                       \
  reinterpret_cast<__nv_bfloat162*>(&sm.smK_nope[h_lo][n_warp * 16 + (NI)])[tig] =   \
      __floats2bfloat162_rn(o##NI##_0 * inv_l_lo, o##NI##_1 * inv_l_lo);             \
  reinterpret_cast<__nv_bfloat162*>(&sm.smK_nope[h_hi][n_warp * 16 + (NI)])[tig] =   \
      __floats2bfloat162_rn(o##NI##_2 * inv_l_hi, o##NI##_3 * inv_l_hi)
  HY41_MLA_16_TILES(HY41_STAGE_OUT_32H);
#undef HY41_STAGE_OUT_32H
  __syncthreads();

#pragma unroll
  for (int hi = 0; hi < 4; ++hi) {
    const int h = warp_id * 4 + hi;
    __nv_bfloat16* dst_row = out_ptr + (row * 32 + h) * 512;
    __stcs(reinterpret_cast<uint4*>(dst_row) + lane, sm.smK_nope[h][lane]);
    __stcs(reinterpret_cast<uint4*>(dst_row) + 32 + lane, sm.smK_nope[h][32 + lane]);
  }
}

__global__ void __launch_bounds__(256, 1) sink_mla_extend_bf16_16h_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,      // [rows, 16, 576]
    const uint8_t* __restrict__ kv_ptr,           // [num_pages, >= 64 * 656]
    const int32_t* __restrict__ indices_ptr,      // [rows, capacity]
    const float* __restrict__ sinks_ptr,          // [16] or nullptr
    __nv_bfloat16* __restrict__ out_ptr,          // [rows, 16, 512] contiguous
    int64_t rows,
    int64_t num_pages,
    int64_t page_stride_bytes,
    int64_t q_stride_row,
    int64_t q_stride_h,
    int64_t idx_stride_row,
    int capacity,
    float scale_log2) {
  constexpr int kBI = 32;
  constexpr int kSegsPerRec = 41;
  constexpr int kFullCopies = kBI * kSegsPerRec;  // 1312

  extern __shared__ __align__(16) uint8_t smem_raw[];
  SinkMla16hSmem& sm = *reinterpret_cast<SinkMla16hSmem*>(smem_raw);

  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int k_half = warp_id >> 2;  // 0..1 -> splits K=576 in QK^T and D_V=512 in PV
  const int n_warp = warp_id & 3;   // 0..3 -> 8 keys in QK^T
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int a_r = lane & 15;
  const int a_c_lane = lane >> 4;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  const int h_lo = grp;
  const int h_hi = grp + 8;

  const float sink_lo = (sinks_ptr != nullptr) ? __ldg(sinks_ptr + h_lo) : -INFINITY;
  const float sink_hi = (sinks_ptr != nullptr) ? __ldg(sinks_ptr + h_hi) : -INFINITY;
  float m_lo = isfinite(sink_lo) ? (sink_lo * kLog2e) : -INFINITY;
  float m_hi = isfinite(sink_hi) ? (sink_hi * kLog2e) : -INFINITY;
  float l_lo = isfinite(sink_lo) ? 1.0f : 0.0f;
  float l_hi = isfinite(sink_hi) ? 1.0f : 0.0f;

  // Each of the 8 warps owns 64 output dims (8 m16n8k16 tiles = 32 scalar regs/thread)
  float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
  float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
  float o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;
  float o3_0 = 0.0f, o3_1 = 0.0f, o3_2 = 0.0f, o3_3 = 0.0f;
  float o4_0 = 0.0f, o4_1 = 0.0f, o4_2 = 0.0f, o4_3 = 0.0f;
  float o5_0 = 0.0f, o5_1 = 0.0f, o5_2 = 0.0f, o5_3 = 0.0f;
  float o6_0 = 0.0f, o6_1 = 0.0f, o6_2 = 0.0f, o6_3 = 0.0f;
  float o7_0 = 0.0f, o7_1 = 0.0f, o7_2 = 0.0f, o7_3 = 0.0f;

  const int32_t* row_idx = indices_ptr + row * idx_stride_row;
  const int num_chunks = (capacity + kBI - 1) / kBI;

  for (int c = warp_id; c < num_chunks; c += 8) {
    const int pos = (c << 5) + lane;
    const int32_t sl = (pos < capacity) ? row_idx[pos] : -1;
    const uint32_t mask = __ballot_sync(0xffffffffu, sl >= 0 && (sl >> 6) < num_pages);
    if (lane == 0) {
      sm.smChunkMask[c] = mask;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    int count = 0;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    for (int base_c = 0; base_c < num_chunks; base_c += 32) {
      const int c = base_c + lane;
      const bool active = (c < num_chunks) && (sm.smChunkMask[c] != 0u);
      const uint32_t bmask = __ballot_sync(0xffffffffu, active);
      if (active) {
        sm.smActiveChunks[count + __popc(bmask & lane_lt_mask)] = static_cast<uint16_t>(c);
      }
      count += __popc(bmask);
    }
    if (lane == 0) {
      sm.smNumActive = count;
    }
  }
  __syncthreads();

  auto stage_kv_full = [&](const int32_t* slots_arr) {
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int e = k * 256 + tx;
      if (e < kFullCopies) {
        const int ri = e / kSegsPerRec;
        const int si = e - ri * kSegsPerRec;
        const int32_t sl = slots_arr[ri];
        const uint32_t dst_s = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smStaged[ri][si]));
        if (sl >= 0 && (sl >> 6) < num_pages) {
          const uint8_t* gsrc = kv_ptr + static_cast<int64_t>(sl >> 6) * page_stride_bytes +
                                static_cast<int64_t>(sl & 63) * 656 + si * 16;
          cp_async_16b_pred(dst_s, gsrc, 16);
        } else {
          cp_async_16b_pred(dst_s, kv_ptr, 0);
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  const int num_active = sm.smNumActive;
  if (num_active > 0) {
    if (tx < 32) {
      const int c0 = static_cast<int>(sm.smActiveChunks[0]);
      const int pos = (c0 << 5) + tx;
      sm.smSlotsNxt[tx] = (pos < capacity) ? row_idx[pos] : -1;
    }
    __syncthreads();

    stage_kv_full(sm.smSlotsNxt);

    const __nv_bfloat16* q_row = q_ptr + row * q_stride_row;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int idx = tx + i * 256;  // 0..1151 (16 * 72)
      if (idx < 16 * 72) {
        const int h = idx / 72;
        const int v8 = idx - h * 72;
        const __nv_bfloat16* gq = q_row + static_cast<int64_t>(h) * q_stride_h + v8 * 8;
        uint4 qv;
        if ((reinterpret_cast<uintptr_t>(gq) & 15u) == 0u) {
          qv = *reinterpret_cast<const uint4*>(gq);
        } else {
          const uint2 lo2 = *reinterpret_cast<const uint2*>(gq);
          const uint2 hi2 = *reinterpret_cast<const uint2*>(gq + 4);
          qv = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
        }
        sm.smQ[h][v8 ^ (h & 7)] = qv;
      }
    }

    const int qh_r = a_r;
    const int key_r_qkt = n_warp * 8 + (lane & 7);
    const int b_c_lane = (lane >> 3) & 1;

#pragma unroll 1
    for (int ai = 0; ai < num_active; ++ai) {
      const int cur_c = static_cast<int>(sm.smActiveChunks[ai]);
      const uint32_t cur_mask32 = sm.smChunkMask[cur_c];

      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncthreads();

      if (ai + 1 < num_active && tx < 32) {
        const int nxt_c = static_cast<int>(sm.smActiveChunks[ai + 1]);
        const int pos = (nxt_c << 5) + tx;
        sm.smSlotsNxt[tx] = (pos < capacity) ? row_idx[pos] : -1;
      }

#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int key_row = half * 16 + (tx >> 4);
        const int sub = tx & 15;
        const bool valid = ((cur_mask32 >> key_row) & 1u) != 0u;
        const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
          const float4 sc4 = *reinterpret_cast<const float4*>(&sm.smStaged[key_row][32]);
          const uint2* fp8_base = reinterpret_cast<const uint2*>(&sm.smStaged[key_row][0]);
          sm.smK_nope[key_row][(0 + sub) ^ (key_row & 7)] =
              dequant_fp8x8_to_bf16_u4(fp8_base[0 + sub], sc4.x);
          sm.smK_nope[key_row][(16 + sub) ^ (key_row & 7)] =
              dequant_fp8x8_to_bf16_u4(fp8_base[16 + sub], sc4.y);
          sm.smK_nope[key_row][(32 + sub) ^ (key_row & 7)] =
              dequant_fp8x8_to_bf16_u4(fp8_base[32 + sub], sc4.z);
          sm.smK_nope[key_row][(48 + sub) ^ (key_row & 7)] =
              dequant_fp8x8_to_bf16_u4(fp8_base[48 + sub], sc4.w);
          if (sub < 8) {
            sm.smK_rope[key_row][sub ^ (key_row & 7)] = sm.smStaged[key_row][33 + sub];
          }
        } else {
          sm.smK_nope[key_row][(0 + sub) ^ (key_row & 7)] = zero_v;
          sm.smK_nope[key_row][(16 + sub) ^ (key_row & 7)] = zero_v;
          sm.smK_nope[key_row][(32 + sub) ^ (key_row & 7)] = zero_v;
          sm.smK_nope[key_row][(48 + sub) ^ (key_row & 7)] = zero_v;
          if (sub < 8) {
            sm.smK_rope[key_row][sub ^ (key_row & 7)] = zero_v;
          }
        }
      }
      __syncthreads();

      if (ai + 1 < num_active) {
        stage_kv_full(sm.smSlotsNxt);
      }

      float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
      if (k_half == 0) {
#pragma unroll 3
        for (int ks = 0; ks < 18; ++ks) {
          uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
          ldmatrix_x4_b16(
              qa0,
              qa1,
              qa2,
              qa3,
              static_cast<uint32_t>(
                  __cvta_generic_to_shared(&sm.smQ[qh_r][(ks * 2 + a_c_lane) ^ (qh_r & 7)])));
          ldmatrix_x2_b16(
              kb0,
              kb1,
              static_cast<uint32_t>(__cvta_generic_to_shared(
                  &sm.smK_nope[key_r_qkt][(ks * 2 + b_c_lane) ^ (key_r_qkt & 7)])));
          mma_m16n8k16_bf16_f32(sc0, sc1, sc2, sc3, qa0, qa1, qa2, qa3, kb0, kb1);
        }
      } else {
#pragma unroll 2
        for (int ks = 18; ks < 32; ++ks) {
          uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
          ldmatrix_x4_b16(
              qa0,
              qa1,
              qa2,
              qa3,
              static_cast<uint32_t>(
                  __cvta_generic_to_shared(&sm.smQ[qh_r][(ks * 2 + a_c_lane) ^ (qh_r & 7)])));
          ldmatrix_x2_b16(
              kb0,
              kb1,
              static_cast<uint32_t>(__cvta_generic_to_shared(
                  &sm.smK_nope[key_r_qkt][(ks * 2 + b_c_lane) ^ (key_r_qkt & 7)])));
          mma_m16n8k16_bf16_f32(sc0, sc1, sc2, sc3, qa0, qa1, qa2, qa3, kb0, kb1);
        }
#pragma unroll
        for (int kr = 0; kr < 4; ++kr) {
          uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
          ldmatrix_x4_b16(
              qa0,
              qa1,
              qa2,
              qa3,
              static_cast<uint32_t>(__cvta_generic_to_shared(
                  &sm.smQ[qh_r][(64 + kr * 2 + a_c_lane) ^ (qh_r & 7)])));
          ldmatrix_x2_b16(
              kb0,
              kb1,
              static_cast<uint32_t>(__cvta_generic_to_shared(
                  &sm.smK_rope[key_r_qkt][(kr * 2 + b_c_lane) ^ (key_r_qkt & 7)])));
          mma_m16n8k16_bf16_f32(sc0, sc1, sc2, sc3, qa0, qa1, qa2, qa3, kb0, kb1);
        }
        sm.smQktHalf[n_warp][lane] = make_float4(sc0, sc1, sc2, sc3);
      }
      __syncthreads();

      const int k0 = n_warp * 8 + tig * 2;
      const int k1 = k0 + 1;
      const bool v0 = ((cur_mask32 >> k0) & 1u) != 0u;
      const bool v1 = ((cur_mask32 >> k1) & 1u) != 0u;
      if (k_half == 0) {
        const float4 h1 = sm.smQktHalf[n_warp][lane];
        sc0 += h1.x;
        sc1 += h1.y;
        sc2 += h1.z;
        sc3 += h1.w;
        sc0 = v0 ? (sc0 * scale_log2) : -INFINITY;
        sc1 = v1 ? (sc1 * scale_log2) : -INFINITY;
        sc2 = v0 ? (sc2 * scale_log2) : -INFINITY;
        sc3 = v1 ? (sc3 * scale_log2) : -INFINITY;

        float wmax_lo = fmaxf(sc0, sc1);
        float wmax_hi = fmaxf(sc2, sc3);
        wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 2));
        wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 1));
        wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 2));
        wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 1));
        if (tig == 0) {
          sm.smMax[h_lo][n_warp] = wmax_lo;
          sm.smMax[h_hi][n_warp] = wmax_hi;
        }
      }
      __syncthreads();

      const float cm_lo =
          fmaxf(fmaxf(sm.smMax[h_lo][0], sm.smMax[h_lo][1]), fmaxf(sm.smMax[h_lo][2], sm.smMax[h_lo][3]));
      const float cm_hi =
          fmaxf(fmaxf(sm.smMax[h_hi][0], sm.smMax[h_hi][1]), fmaxf(sm.smMax[h_hi][2], sm.smMax[h_hi][3]));
      const float m_new_lo = fmaxf(m_lo, cm_lo);
      const float m_new_hi = fmaxf(m_hi, cm_hi);
      const float alpha_lo = (m_new_lo == -INFINITY) ? 0.0f : exp2f(m_lo - m_new_lo);
      const float alpha_hi = (m_new_hi == -INFINITY) ? 0.0f : exp2f(m_hi - m_new_hi);
      m_lo = m_new_lo;
      m_hi = m_new_hi;

      if (k_half == 0) {
        const float p0 = v0 ? exp2f(sc0 - m_lo) : 0.0f;
        const float p1 = v1 ? exp2f(sc1 - m_lo) : 0.0f;
        const float p2 = v0 ? exp2f(sc2 - m_hi) : 0.0f;
        const float p3 = v1 ? exp2f(sc3 - m_hi) : 0.0f;

        reinterpret_cast<__nv_bfloat162*>(&sm.smP[h_lo][n_warp ^ ((h_lo >> 1) & 3)])[tig] =
            __floats2bfloat162_rn(p0, p1);
        reinterpret_cast<__nv_bfloat162*>(&sm.smP[h_hi][n_warp ^ ((h_hi >> 1) & 3)])[tig] =
            __floats2bfloat162_rn(p2, p3);

        float wsum_lo = p0 + p1;
        float wsum_hi = p2 + p3;
        wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 2);
        wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 1);
        wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 2);
        wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 1);
        if (tig == 0) {
          sm.smSum[h_lo][n_warp] = wsum_lo;
          sm.smSum[h_hi][n_warp] = wsum_hi;
        }
      }

#define HY41_RESCALE_16H(NI) \
  o##NI##_0 *= alpha_lo;     \
  o##NI##_1 *= alpha_lo;     \
  o##NI##_2 *= alpha_hi;     \
  o##NI##_3 *= alpha_hi
      HY41_MLA_8_TILES(HY41_RESCALE_16H);
#undef HY41_RESCALE_16H

      __syncthreads();

      l_lo = fmaf(l_lo, alpha_lo, (sm.smSum[h_lo][0] + sm.smSum[h_lo][1]) + (sm.smSum[h_lo][2] + sm.smSum[h_lo][3]));
      l_hi = fmaf(l_hi, alpha_hi, (sm.smSum[h_hi][0] + sm.smSum[h_hi][1]) + (sm.smSum[h_hi][2] + sm.smSum[h_hi][3]));

      const int k_steps_pv = ((cur_mask32 >> 16) != 0u) ? 2 : 1;
      for (int ki = 0; ki < k_steps_pv; ++ki) {
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4_b16(
            pa0,
            pa1,
            pa2,
            pa3,
            static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm.smP[qh_r][(ki * 2 + a_c_lane) ^ ((qh_r >> 1) & 3)])));
        const int kn_row = ki * 16 + a_r;
        const int col_base = warp_id * 8;
#define HY41_PV_16H(NI)                                                                          \
  do {                                                                                           \
    uint32_t kb0, kb1;                                                                           \
    ldmatrix_x2_trans_b16(                                                                       \
        kb0,                                                                                     \
        kb1,                                                                                     \
        static_cast<uint32_t>(__cvta_generic_to_shared(                                          \
            &sm.smK_nope[kn_row][(col_base + (NI)) ^ (kn_row & 7)])));                           \
    mma_m16n8k16_bf16_f32(o##NI##_0, o##NI##_1, o##NI##_2, o##NI##_3, pa0, pa1, pa2, pa3, kb0, kb1); \
  } while (0)
        HY41_MLA_8_TILES(HY41_PV_16H);
#undef HY41_PV_16H
      }
    }
  }

  __syncthreads();
  const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
#define HY41_STAGE_OUT_16H(NI)                                                       \
  reinterpret_cast<__nv_bfloat162*>(&sm.smK_nope[h_lo][warp_id * 8 + (NI)])[tig] =   \
      __floats2bfloat162_rn(o##NI##_0 * inv_l_lo, o##NI##_1 * inv_l_lo);             \
  reinterpret_cast<__nv_bfloat162*>(&sm.smK_nope[h_hi][warp_id * 8 + (NI)])[tig] =   \
      __floats2bfloat162_rn(o##NI##_2 * inv_l_hi, o##NI##_3 * inv_l_hi)
  HY41_MLA_8_TILES(HY41_STAGE_OUT_16H);
#undef HY41_STAGE_OUT_16H
  __syncthreads();

#pragma unroll
  for (int hi = 0; hi < 2; ++hi) {
    const int h = warp_id * 2 + hi;
    __nv_bfloat16* dst_row = out_ptr + (row * 16 + h) * 512;
    __stcs(reinterpret_cast<uint4*>(dst_row) + lane, sm.smK_nope[h][lane]);
    __stcs(reinterpret_cast<uint4*>(dst_row) + 32 + lane, sm.smK_nope[h][32 + lane]);
  }
}

#undef HY41_MLA_8_TILES
#undef HY41_MLA_16_TILES

// =============================================================================
// 6. SparkNet ABI v10 One-Shot RoCE AllReduce + Residual + FP32 RMSNorm (H=3072)
//    Exact 5-phase ABI v10 protocol (`stage`, `doorbell`, `wait_peers`,
//    `fixed-rank-order FP32 reduce -> BF16 round -> RMSNorm`, `tail`),
//    sharing `RoceOneshotAllReduce`'s device counters and pinned region.
// =============================================================================

struct RocePack {
  uint32_t w[4];
};

constexpr uint32_t kRoceModeExchange = 0x80000000u;
constexpr uint32_t kRoceModeSingleLane = 0x40000000u;
constexpr int kRoceCtrlTimeoutUs = 28;
constexpr int kRoceCtrlWaitedUs = 32;

__device__ __forceinline__ uint32_t roce_ld_relaxed_gpu_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t roce_ld_relaxed_sys_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t roce_atomic_add_relaxed_gpu_u32(void* p, uint32_t x) {
  uint32_t prior;
  asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prior)
               : "l"(p), "r"(x)
               : "memory");
  return prior;
}

__device__ __forceinline__ void roce_st_release_gpu_u32(void* p, uint32_t x) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(x) : "memory");
}

__device__ __forceinline__ void roce_st_relaxed_sys_u32(void* p, uint32_t x) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(x) : "memory");
}

__device__ __forceinline__ unsigned long long roce_globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void roce_fence_sc_sys() {
  asm volatile("fence.sc.sys;" ::: "memory");
}

__device__ __forceinline__ void roce_fence_sc_gpu() {
  asm volatile("fence.sc.gpu;" ::: "memory");
}

__device__ __forceinline__ void roce_trap() {
  asm volatile("trap;");
}

__device__ __forceinline__ RocePack roce_ld_global_pack(const void* src) {
  RocePack p;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(p.w[0]), "=r"(p.w[1]), "=r"(p.w[2]), "=r"(p.w[3])
               : "l"(src)
               : "memory");
  return p;
}

__device__ __forceinline__ RocePack roce_ld_relaxed_sys_pack(const void* src) {
  RocePack p;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(p.w[0]), "=r"(p.w[1]), "=r"(p.w[2]), "=r"(p.w[3])
               : "l"(src)
               : "memory");
  return p;
}

__device__ __forceinline__ void roce_st_global_pack(void* dst, RocePack p) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(dst), "r"(p.w[0]), "r"(p.w[1]), "r"(p.w[2]), "r"(p.w[3])
               : "memory");
}

__device__ __forceinline__ void roce_unpack_bf16x2(uint32_t w, float& lo, float& hi) {
  const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w);
  const float2 f2 = __bfloat1622float2(b2);
  lo = f2.x;
  hi = f2.y;
}

__device__ __forceinline__ uint32_t roce_pack_f32x2_to_bf16x2(float lo, float hi) {
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t hy41_roce_wait_until_eq_acquire_sys(
    const void* p,
    uint32_t expected,
    const uint8_t* ctrl) {
  unsigned long long start = 0ull, limit = 0ull;
  for (uint32_t polls = 1u;; ++polls) {
    uint32_t seen;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(p) : "memory");
    if (seen == expected) {
      return 0u;
    }
    if ((polls & 63u) == 0u) {
      const unsigned long long now = roce_globaltimer();
      if (start == 0ull) {
        start = now;
        limit = 1000ull * static_cast<unsigned long long>(
                              roce_ld_relaxed_sys_u32(ctrl + kRoceCtrlTimeoutUs));
      } else if (now - start >= limit) {
        const uint32_t waited = static_cast<uint32_t>((now - start) / 1000ull);
        return (waited == 0u) ? 1u : waited;
      }
    }
  }
}

__device__ __forceinline__ void hy41_roce_wait_device_eq(
    const void* word,
    uint32_t seq,
    const uint8_t* ctrl) {
  unsigned long long start = 0ull, limit = 0ull;
  for (uint32_t polls = 1u;; ++polls) {
    uint32_t seen;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(word) : "memory");
    if (seen == seq) {
      return;
    }
    if ((polls & 63u) == 0u) {
      const unsigned long long now = roce_globaltimer();
      if (start == 0ull) {
        start = now;
        limit = 1000ull * static_cast<unsigned long long>(
                              roce_ld_relaxed_sys_u32(ctrl + kRoceCtrlTimeoutUs));
      } else if (now - start >= limit) {
        roce_trap();
      }
    }
  }
}

__device__ __forceinline__ uint32_t hy41_roce_doorbell(
    void* stage_counter,
    uint32_t grid,
    uint8_t* ctrl,
    uint32_t nbytes,
    uint32_t seq,
    int single_lane_max_bytes) {
  roce_fence_sc_sys();
  const uint32_t prior = roce_atomic_add_relaxed_gpu_u32(stage_counter, 1u);
  if ((prior + 1u) % grid == 0u) {
    uint32_t raw = nbytes;
    if (single_lane_max_bytes > 0 &&
        (raw & ~(kRoceModeExchange | kRoceModeSingleLane)) <=
            static_cast<uint32_t>(single_lane_max_bytes)) {
      raw |= kRoceModeSingleLane;
    }
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    roce_st_relaxed_sys_u32(ctrl + 4, raw);
    roce_st_relaxed_sys_u32(ctrl + 16 + slot * 4, raw);
    roce_fence_sc_sys();
    roce_st_relaxed_sys_u32(ctrl, seq);
    return 1u;
  }
  return 0u;
}

__device__ __forceinline__ void hy41_roce_wait_peers(
    int block,
    int tidx,
    const uint8_t* flags,
    uint32_t seq,
    uint8_t* ctrl,
    const void* rung,
    const void* arrival,
    uint32_t nbytes,
    int world_size,
    int rank,
    int slots,
    int flag_stride,
    int hca_count,
    int neighbor_lanes,
    bool ring4,
    int single_lane_max_bytes) {
  if (block == 0) {
    if (tidx < world_size * hca_count) {
      hy41_roce_wait_device_eq(rung, seq, ctrl);
      const int peer = tidx / hca_count;
      const int hca = tidx - peer * hca_count;
      bool active = (peer != rank);
      if (neighbor_lanes != hca_count) {
        active = active && ((peer == (rank + 2) % world_size) || (hca < neighbor_lanes));
      }
      if (single_lane_max_bytes > 0 && nbytes <= static_cast<uint32_t>(single_lane_max_bytes)) {
        if (ring4) {
          active = active && (hca < ((peer == (rank + 2) % world_size) ? 2 : 1));
        } else {
          active = active && (hca == 0);
        }
      }
      if (active) {
        const int64_t slot = static_cast<int64_t>(seq & 1u);
        const uint8_t* flag =
            flags + (((static_cast<int64_t>(peer) * slots + slot) * hca_count + hca) * flag_stride);
        const uint32_t waited = hy41_roce_wait_until_eq_acquire_sys(flag, seq, ctrl);
        if (waited != 0u) {
          roce_st_relaxed_sys_u32(ctrl + 12, static_cast<uint32_t>(peer));
          roce_st_relaxed_sys_u32(ctrl + 24, static_cast<uint32_t>(hca));
          roce_st_relaxed_sys_u32(ctrl + kRoceCtrlWaitedUs, waited);
          roce_fence_sc_sys();
          roce_st_relaxed_sys_u32(ctrl + 8, seq);
          roce_fence_sc_sys();
          roce_trap();
        }
      }
    }
  } else if (tidx == 0) {
    hy41_roce_wait_device_eq(arrival, seq, ctrl);
  }
}

__device__ __forceinline__ uint32_t hy41_roce_tail(
    void* tail_counter,
    uint32_t grid,
    void* epoch,
    uint32_t seq) {
  const uint32_t prior = roce_atomic_add_relaxed_gpu_u32(tail_counter, 1u);
  if ((prior + 1u) % grid == 0u) {
    roce_fence_sc_gpu();
    roce_st_release_gpu_u32(epoch, seq);
    return 1u;
  }
  return 0u;
}

__global__ void __launch_bounds__(384, 3) roce_oneshot_allreduce_rmsnorm_bf16_kernel(
    const uint8_t* __restrict__ inp_bytes,
    const uint8_t* __restrict__ res_bytes,      // optional [rows, 3072] BF16 or nullptr
    const uint8_t* __restrict__ weight_bytes,   // [3072] BF16
    uint8_t* __restrict__ norm_out_bytes,       // [rows, 3072] BF16
    uint8_t* __restrict__ res_out_bytes,        // optional [rows, 3072] BF16 or nullptr
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t num_rows,
    int32_t recv_off,
    int32_t flag_off,
    int32_t send_off,
    int32_t ctrl_off,
    int32_t slot_bytes,
    int32_t stage_index,
    int32_t tail_index,
    int32_t rung_index,
    int32_t arrival_index,
    int32_t grid_x,
    int32_t world_size,
    int32_t rank,
    int32_t slots,
    int32_t flag_stride,
    int32_t hca_count,
    int32_t neighbor_lanes,
    int32_t ring4,
    int32_t single_lane_max_bytes,
    float eps) {
  __shared__ float smWarpSq[12];
  __shared__ float smInvRms;

  const int bx = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
  const uint32_t seq = epoch + 1u;
  const int64_t slot = static_cast<int64_t>(seq & 1u);
  uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
  uint8_t* send_slot = region + send_off + slot * static_cast<int64_t>(slot_bytes);

  const int32_t size_packs = num_rows * 384;
  const uint32_t nbytes = static_cast<uint32_t>(size_packs) * 16u;

  // 1. Stage local input into pinned send slot
  for (int32_t pack = bx * 384 + tx; pack < size_packs; pack += grid_x * 384) {
    const int64_t off = static_cast<int64_t>(pack) * 16;
    roce_st_global_pack(send_slot + off, roce_ld_global_pack(inp_bytes + off));
  }
  __syncthreads();

  // 2. Last block to finish staging rings the proxy doorbell
  uint8_t* ctrl = region + ctrl_off;
  if (tx == 0) {
    const uint32_t rang = hy41_roce_doorbell(
        &counters[stage_index],
        static_cast<uint32_t>(grid_x),
        ctrl,
        nbytes,
        seq,
        single_lane_max_bytes);
    if (rang != 0u) {
      roce_st_release_gpu_u32(&counters[rung_index], seq);
    }
  }

  // 3. Block 0 waits for peer RDMA flags; blocks > 0 wait for block 0's arrival word
  const uint8_t* flags = region + flag_off;
  hy41_roce_wait_peers(
      bx,
      tx,
      flags,
      seq,
      ctrl,
      &counters[rung_index],
      &counters[arrival_index],
      nbytes,
      world_size,
      rank,
      slots,
      flag_stride,
      hca_count,
      neighbor_lanes,
      ring4 != 0,
      single_lane_max_bytes);
  __syncthreads();
  if (bx == 0 && tx == 0) {
    roce_st_release_gpu_u32(&counters[arrival_index], seq);
  }

  // 4. Fixed-rank-order FP32 reduce -> exact BF16 boundary round -> FP32 RMSNorm
  const RocePack wp = roce_ld_global_pack(weight_bytes + tx * 16);
  float w0, w1, w2, w3, w4, w5, w6, w7;
  roce_unpack_bf16x2(wp.w[0], w0, w1);
  roce_unpack_bf16x2(wp.w[1], w2, w3);
  roce_unpack_bf16x2(wp.w[2], w4, w5);
  roce_unpack_bf16x2(wp.w[3], w6, w7);

  const uint8_t* recv_base = region + recv_off;
  for (int32_t row = bx; row < num_rows; row += grid_x) {
    const int64_t off = (static_cast<int64_t>(row) * 384 + tx) * 16;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int src = 0; src < world_size; ++src) {
      const RocePack p =
          (src == rank)
              ? roce_ld_global_pack(inp_bytes + off)
              : roce_ld_relaxed_sys_pack(
                    recv_base +
                    ((static_cast<int64_t>(src) * slots + slot) * static_cast<int64_t>(slot_bytes)) +
                    off);
      float x0, x1, x2, x3, x4, x5, x6, x7;
      roce_unpack_bf16x2(p.w[0], x0, x1);
      roce_unpack_bf16x2(p.w[1], x2, x3);
      roce_unpack_bf16x2(p.w[2], x4, x5);
      roce_unpack_bf16x2(p.w[3], x6, x7);
      if (src == 0) {
        a0 = x0; a1 = x1; a2 = x2; a3 = x3;
        a4 = x4; a5 = x5; a6 = x6; a7 = x7;
      } else {
        a0 += x0; a1 += x1; a2 += x2; a3 += x3;
        a4 += x4; a5 += x5; a6 += x6; a7 += x7;
      }
    }

    // Round to BF16 to match unfused `oneshot_allreduce -> RMSNorm` bit-for-bit (0-ULP)
    float v0 = bf16_round_to_f32(a0);
    float v1 = bf16_round_to_f32(a1);
    float v2 = bf16_round_to_f32(a2);
    float v3 = bf16_round_to_f32(a3);
    float v4 = bf16_round_to_f32(a4);
    float v5 = bf16_round_to_f32(a5);
    float v6 = bf16_round_to_f32(a6);
    float v7 = bf16_round_to_f32(a7);

    if (res_bytes != nullptr) {
      const RocePack rp = roce_ld_global_pack(res_bytes + off);
      float r0, r1, r2, r3, r4, r5, r6, r7;
      roce_unpack_bf16x2(rp.w[0], r0, r1);
      roce_unpack_bf16x2(rp.w[1], r2, r3);
      roce_unpack_bf16x2(rp.w[2], r4, r5);
      roce_unpack_bf16x2(rp.w[3], r6, r7);
      v0 = bf16_round_to_f32(v0 + r0);
      v1 = bf16_round_to_f32(v1 + r1);
      v2 = bf16_round_to_f32(v2 + r2);
      v3 = bf16_round_to_f32(v3 + r3);
      v4 = bf16_round_to_f32(v4 + r4);
      v5 = bf16_round_to_f32(v5 + r5);
      v6 = bf16_round_to_f32(v6 + r6);
      v7 = bf16_round_to_f32(v7 + r7);
    }

    if (res_out_bytes != nullptr) {
      RocePack rop;
      rop.w[0] = roce_pack_f32x2_to_bf16x2(v0, v1);
      rop.w[1] = roce_pack_f32x2_to_bf16x2(v2, v3);
      rop.w[2] = roce_pack_f32x2_to_bf16x2(v4, v5);
      rop.w[3] = roce_pack_f32x2_to_bf16x2(v6, v7);
      roce_st_global_pack(res_out_bytes + off, rop);
    }

    float sq = ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
               ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) {
      smWarpSq[warp_id] = sq;
    }
    __syncthreads();

    if (warp_id == 0) {
      float wsq = (lane < 12) ? smWarpSq[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        wsq += __shfl_xor_sync(0xffffffffu, wsq, mask);
      }
      if (lane == 0) {
        smInvRms = rsqrtf(wsq * (1.0f / 3072.0f) + eps);
      }
    }
    __syncthreads();

    const float inv_rms = smInvRms;
    RocePack outp;
    outp.w[0] = roce_pack_f32x2_to_bf16x2((v0 * inv_rms) * w0, (v1 * inv_rms) * w1);
    outp.w[1] = roce_pack_f32x2_to_bf16x2((v2 * inv_rms) * w2, (v3 * inv_rms) * w3);
    outp.w[2] = roce_pack_f32x2_to_bf16x2((v4 * inv_rms) * w4, (v5 * inv_rms) * w5);
    outp.w[3] = roce_pack_f32x2_to_bf16x2((v6 * inv_rms) * w6, (v7 * inv_rms) * w7);
    roce_st_global_pack(norm_out_bytes + off, outp);

    if (row + grid_x < num_rows) {
      __syncthreads();
    }
  }

  // 5. Last block to finish publishes the next epoch
  roce_fence_sc_gpu();
  __syncthreads();
  if (tx == 0) {
    hy41_roce_tail(
        &counters[tail_index],
        static_cast<uint32_t>(grid_x),
        &counters[0],
        seq);
  }
}

// =============================================================================
// 7. Single-Warp 512-Expert Top-16 Sigmoid + Expert-Bias Router (`0 B` SMEM)
// =============================================================================

constexpr int kHy41Experts = 512;
constexpr int kHy41TopK = 16;
constexpr int kRouterWarpsPerBlock = 4;
constexpr int kRouterThreads = kRouterWarpsPerBlock * 32;

template <typename LogitT, typename IdxT>
__global__ __launch_bounds__(kRouterThreads) void topk16_sigmoid_bias_512_kernel(
    const LogitT* __restrict__ logits_ptr,
    const float* __restrict__ bias_ptr,
    const uint8_t* __restrict__ pad_ptr,
    float* __restrict__ weights_out,
    IdxT* __restrict__ ids_out,
    int64_t num_tokens,
    int64_t logits_row_stride,
    bool renormalize,
    float routed_scaling_factor) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRouterWarpsPerBlock + warp_id;
  if (row >= num_tokens) {
    return;
  }

  const LogitT* row_logits = logits_ptr + row * logits_row_stride;
  const int b0 = lane * 4;
  const int b1 = 128 + b0;
  const int b2 = 256 + b0;
  const int b3 = 384 + b0;

  const float4 bias0 = *reinterpret_cast<const float4*>(bias_ptr + b0);
  const float4 bias1 = *reinterpret_cast<const float4*>(bias_ptr + b1);
  const float4 bias2 = *reinterpret_cast<const float4*>(bias_ptr + b2);
  const float4 bias3 = *reinterpret_cast<const float4*>(bias_ptr + b3);

  float s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
  if constexpr (std::is_same_v<LogitT, float>) {
    if ((logits_row_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
      const float4 v0 = *reinterpret_cast<const float4*>(row_logits + b0);
      const float4 v1 = *reinterpret_cast<const float4*>(row_logits + b1);
      const float4 v2 = *reinterpret_cast<const float4*>(row_logits + b2);
      const float4 v3 = *reinterpret_cast<const float4*>(row_logits + b3);
      s0 = exact_sigmoid(v0.x); s1 = exact_sigmoid(v0.y);
      s2 = exact_sigmoid(v0.z); s3 = exact_sigmoid(v0.w);
      s4 = exact_sigmoid(v1.x); s5 = exact_sigmoid(v1.y);
      s6 = exact_sigmoid(v1.z); s7 = exact_sigmoid(v1.w);
      s8 = exact_sigmoid(v2.x); s9 = exact_sigmoid(v2.y);
      s10 = exact_sigmoid(v2.z); s11 = exact_sigmoid(v2.w);
      s12 = exact_sigmoid(v3.x); s13 = exact_sigmoid(v3.y);
      s14 = exact_sigmoid(v3.z); s15 = exact_sigmoid(v3.w);
    } else {
      s0 = exact_sigmoid(row_logits[b0 + 0]); s1 = exact_sigmoid(row_logits[b0 + 1]);
      s2 = exact_sigmoid(row_logits[b0 + 2]); s3 = exact_sigmoid(row_logits[b0 + 3]);
      s4 = exact_sigmoid(row_logits[b1 + 0]); s5 = exact_sigmoid(row_logits[b1 + 1]);
      s6 = exact_sigmoid(row_logits[b1 + 2]); s7 = exact_sigmoid(row_logits[b1 + 3]);
      s8 = exact_sigmoid(row_logits[b2 + 0]); s9 = exact_sigmoid(row_logits[b2 + 1]);
      s10 = exact_sigmoid(row_logits[b2 + 2]); s11 = exact_sigmoid(row_logits[b2 + 3]);
      s12 = exact_sigmoid(row_logits[b3 + 0]); s13 = exact_sigmoid(row_logits[b3 + 1]);
      s14 = exact_sigmoid(row_logits[b3 + 2]); s15 = exact_sigmoid(row_logits[b3 + 3]);
    }
  } else {
    s0 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b0 + 0));
    s1 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b0 + 1));
    s2 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b0 + 2));
    s3 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b0 + 3));
    s4 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b1 + 0));
    s5 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b1 + 1));
    s6 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b1 + 2));
    s7 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b1 + 3));
    s8 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b2 + 0));
    s9 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b2 + 1));
    s10 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b2 + 2));
    s11 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b2 + 3));
    s12 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b3 + 0));
    s13 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b3 + 1));
    s14 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b3 + 2));
    s15 = exact_sigmoid(load_float_scalar<LogitT>(row_logits + b3 + 3));
  }

  uint32_t o0 = float_to_ordered_u32(clamp_router_sel(s0, bias0.x));
  uint32_t o1 = float_to_ordered_u32(clamp_router_sel(s1, bias0.y));
  uint32_t o2 = float_to_ordered_u32(clamp_router_sel(s2, bias0.z));
  uint32_t o3 = float_to_ordered_u32(clamp_router_sel(s3, bias0.w));
  uint32_t o4 = float_to_ordered_u32(clamp_router_sel(s4, bias1.x));
  uint32_t o5 = float_to_ordered_u32(clamp_router_sel(s5, bias1.y));
  uint32_t o6 = float_to_ordered_u32(clamp_router_sel(s6, bias1.z));
  uint32_t o7 = float_to_ordered_u32(clamp_router_sel(s7, bias1.w));
  uint32_t o8 = float_to_ordered_u32(clamp_router_sel(s8, bias2.x));
  uint32_t o9 = float_to_ordered_u32(clamp_router_sel(s9, bias2.y));
  uint32_t o10 = float_to_ordered_u32(clamp_router_sel(s10, bias2.z));
  uint32_t o11 = float_to_ordered_u32(clamp_router_sel(s11, bias2.w));
  uint32_t o12 = float_to_ordered_u32(clamp_router_sel(s12, bias3.x));
  uint32_t o13 = float_to_ordered_u32(clamp_router_sel(s13, bias3.y));
  uint32_t o14 = float_to_ordered_u32(clamp_router_sel(s14, bias3.z));
  uint32_t o15 = float_to_ordered_u32(clamp_router_sel(s15, bias3.w));

  int sel_id = kHy41Experts;
  float sel_w = 0.0f;

#pragma unroll
  for (int k = 0; k < kHy41TopK; ++k) {
    uint64_t best_pack =
        (static_cast<uint64_t>(o0) << 32) | static_cast<uint64_t>(511 - (b0 + 0));
    auto cand = [&](uint32_t ord, int idx) {
      const uint64_t p = (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(511 - idx);
      if (p > best_pack) {
        best_pack = p;
      }
    };
    cand(o1, b0 + 1);
    cand(o2, b0 + 2);
    cand(o3, b0 + 3);
    cand(o4, b1 + 0);
    cand(o5, b1 + 1);
    cand(o6, b1 + 2);
    cand(o7, b1 + 3);
    cand(o8, b2 + 0);
    cand(o9, b2 + 1);
    cand(o10, b2 + 2);
    cand(o11, b2 + 3);
    cand(o12, b3 + 0);
    cand(o13, b3 + 1);
    cand(o14, b3 + 2);
    cand(o15, b3 + 3);

#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xffffffffu, best_pack, mask);
      if (other > best_pack) {
        best_pack = other;
      }
    }

    const int win_idx = 511 - static_cast<int>(static_cast<uint32_t>(best_pack));
    const int owner_lane = (win_idx >> 2) & 31;

    float lane_win_score = 0.0f;
    if (lane == owner_lane) {
      if (win_idx == b0 + 0) { lane_win_score = s0; o0 = 0u; }
      else if (win_idx == b0 + 1) { lane_win_score = s1; o1 = 0u; }
      else if (win_idx == b0 + 2) { lane_win_score = s2; o2 = 0u; }
      else if (win_idx == b0 + 3) { lane_win_score = s3; o3 = 0u; }
      else if (win_idx == b1 + 0) { lane_win_score = s4; o4 = 0u; }
      else if (win_idx == b1 + 1) { lane_win_score = s5; o5 = 0u; }
      else if (win_idx == b1 + 2) { lane_win_score = s6; o6 = 0u; }
      else if (win_idx == b1 + 3) { lane_win_score = s7; o7 = 0u; }
      else if (win_idx == b2 + 0) { lane_win_score = s8; o8 = 0u; }
      else if (win_idx == b2 + 1) { lane_win_score = s9; o9 = 0u; }
      else if (win_idx == b2 + 2) { lane_win_score = s10; o10 = 0u; }
      else if (win_idx == b2 + 3) { lane_win_score = s11; o11 = 0u; }
      else if (win_idx == b3 + 0) { lane_win_score = s12; o12 = 0u; }
      else if (win_idx == b3 + 1) { lane_win_score = s13; o13 = 0u; }
      else if (win_idx == b3 + 2) { lane_win_score = s14; o14 = 0u; }
      else { lane_win_score = s15; o15 = 0u; }
    }
    const float win_score = __shfl_sync(0xffffffffu, lane_win_score, owner_lane);

    if (lane == k) {
      sel_id = win_idx;
      sel_w = win_score;
    }
  }

  float out_w = sel_w;
  int out_id = sel_id;

  if (renormalize) {
    float acc = (lane < kHy41TopK) ? out_w : 0.0f;
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    const float total = fmaxf(acc, 1e-20f);
    if (lane < kHy41TopK) {
      out_w = __fdiv_rn(out_w, total);
    }
  }

  if (lane < kHy41TopK) {
    if (routed_scaling_factor != 1.0f) {
      out_w = __fmul_rn(out_w, routed_scaling_factor);
    }
    if (pad_ptr != nullptr && pad_ptr[row] != 0) {
      out_w = 0.0f;
      out_id = -1;
    }
    weights_out[row * kHy41TopK + lane] = out_w;
    ids_out[row * kHy41TopK + lane] = static_cast<IdxT>(out_id);
  }
}

// =============================================================================
// 8. 128-bit Vectorized `x * sigmoid(gate)` for Gated MLA (`42` layers)
// =============================================================================

__global__ __launch_bounds__(256) void fused_sigmoid_gate_mul_bf16_vec8_kernel(
    uint4* __restrict__ out_vec,
    const uint4* __restrict__ x_vec,
    const uint4* __restrict__ gate_vec,
    int64_t n_vec4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec4) {
    return;
  }
  const uint4 xv = x_vec[idx];
  const uint4 gv = gate_vec[idx];
  uint4 ov;
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(x2[i]);
    const float2 gf = __bfloat1622float2(g2[i]);
    const float y0 = xf.x / (1.0f + expf(-gf.x));
    const float y1 = xf.y / (1.0f + expf(-gf.y));
    o2[i] = __floats2bfloat162_rn(y0, y1);
  }
  out_vec[idx] = ov;
}

__global__ __launch_bounds__(256) void fused_sigmoid_gate_mul_bf16_scalar_kernel(
    __nv_bfloat16* __restrict__ out_ptr,
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) {
    return;
  }
  const float xv = __bfloat162float(x_ptr[idx]);
  const float gv = __bfloat162float(gate_ptr[idx]);
  out_ptr[idx] = __float2bfloat16_rn(xv / (1.0f + expf(-gv)));
}

// =============================================================================
// 9. FlashEngram SM121 Native Kernels (`lookup_norm` & `gated_update`)
// =============================================================================

template <bool kIsFp8>
__global__ __launch_bounds__(128) void engram_lookup_norm_dim96_bf16_kernel(
    const uint8_t* __restrict__ table_bytes,
    const __nv_bfloat16* __restrict__ scales_ptr,
    const int32_t* __restrict__ hashes_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t total_items,  // num_tokens * heads
    int64_t heads,
    int64_t hashes_stride0,
    int64_t vocab_start,
    int64_t vocab_end,
    float eps) {
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t item = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
  if (item >= total_items) {
    return;
  }
  const int64_t token = item / heads;
  const int64_t head = item - token * heads;
  const int64_t bucket = static_cast<int64_t>(hashes_ptr[token * hashes_stride0 + head]);
  __nv_bfloat16* dst = out_ptr + item * 96;

  if (bucket < vocab_start || bucket >= vocab_end) {
    const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
    dst[lane] = zero_bf16;
    dst[lane + 32] = zero_bf16;
    dst[lane + 64] = zero_bf16;
    return;
  }

  const int64_t row = bucket - vocab_start;
  float x0, x1, x2;
  if constexpr (kIsFp8) {
    const uint8_t* rptr = table_bytes + row * 96;
    const float sc = (scales_ptr != nullptr) ? __bfloat162float(scales_ptr[row]) : 1.0f;
    x0 = decode_e4m3_u8(rptr[lane]) * sc;
    x1 = decode_e4m3_u8(rptr[lane + 32]) * sc;
    x2 = decode_e4m3_u8(rptr[lane + 64]) * sc;
  } else {
    const __nv_bfloat16* rptr = reinterpret_cast<const __nv_bfloat16*>(table_bytes) + row * 96;
    x0 = __bfloat162float(rptr[lane]);
    x1 = __bfloat162float(rptr[lane + 32]);
    x2 = __bfloat162float(rptr[lane + 64]);
  }

  float sq = x0 * x0 + x1 * x1 + x2 * x2;
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, mask);
  }
  const float rstd = rsqrtf(sq * (1.0f / 96.0f) + eps);
  const __nv_bfloat16* gptr = gamma_ptr + head * 96;
  dst[lane] = __float2bfloat16_rn(x0 * rstd * __bfloat162float(gptr[lane]));
  dst[lane + 32] = __float2bfloat16_rn(x1 * rstd * __bfloat162float(gptr[lane + 32]));
  dst[lane + 64] = __float2bfloat16_rn(x2 * rstd * __bfloat162float(gptr[lane + 64]));
}

__global__ __launch_bounds__(384, 2) void engram_gated_update_h3072_hc4_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden_ptr,     // [T, 4, 3072]
    const __nv_bfloat16* __restrict__ proj_ptr,       // [T, 5 * 3072]
    const int32_t* __restrict__ hashes_ptr,           // [T, num_hash_cols]
    const __nv_bfloat16* __restrict__ key_norm_ptr,   // [4, 3072]
    const __nv_bfloat16* __restrict__ query_norm_ptr, // [4, 3072]
    const __nv_bfloat16* __restrict__ pre_gamma_ptr,  // [3072]
    const __nv_bfloat16* __restrict__ hc_scales_ptr,  // [4, 3072]
    __nv_bfloat16* __restrict__ out_ptr,              // [T, 4, 3072]
    int64_t hidden_stride_t,
    int64_t hidden_stride_h,
    int64_t proj_stride_t,
    int64_t hashes_stride_t,
    int64_t out_stride_t,
    int64_t out_stride_h,
    int32_t num_hash_cols,
    float eps) {
  __shared__ float2 smWarpPair[12];
  __shared__ float smScalar0;
  __shared__ float smScalar1;
  __shared__ int smLive;

  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int col = tx * 8;

  if (warp_id == 0) {
    bool any_pos = false;
    for (int c = lane; c < num_hash_cols; c += 32) {
      if (hashes_ptr[token * hashes_stride_t + c] >= 0) {
        any_pos = true;
      }
    }
    const uint32_t m = __ballot_sync(0xffffffffu, any_pos);
    if (lane == 0) {
      smLive = (m != 0u) ? 1 : 0;
    }
  }
  __syncthreads();

  if (smLive == 0) {
    for (int ch = 0; ch < 4; ++ch) {
      const __nv_bfloat16* src = hidden_ptr + token * hidden_stride_t + ch * hidden_stride_h + col;
      __nv_bfloat16* dst = out_ptr + token * out_stride_t + ch * out_stride_h + col;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dst[i] = src[i];
      }
    }
    return;
  }

  // Load `value [3072]` and `pre_gamma [3072]` ONCE per token across all 4 streams!
  const __nv_bfloat16* val_base = proj_ptr + token * proj_stride_t + 4 * 3072 + col;
  const uint4 pg_u4 = *reinterpret_cast<const uint4*>(pre_gamma_ptr + col);
  const __nv_bfloat162* pg2 = reinterpret_cast<const __nv_bfloat162*>(&pg_u4);
  const float2 pgf0 = __bfloat1622float2(pg2[0]);
  const float2 pgf1 = __bfloat1622float2(pg2[1]);
  const float2 pgf2 = __bfloat1622float2(pg2[2]);
  const float2 pgf3 = __bfloat1622float2(pg2[3]);

  const float val0 = __bfloat162float(val_base[0]);
  const float val1 = __bfloat162float(val_base[1]);
  const float val2 = __bfloat162float(val_base[2]);
  const float val3 = __bfloat162float(val_base[3]);
  const float val4 = __bfloat162float(val_base[4]);
  const float val5 = __bfloat162float(val_base[5]);
  const float val6 = __bfloat162float(val_base[6]);
  const float val7 = __bfloat162float(val_base[7]);

  float vsq = ((val0 * val0 + val1 * val1) + (val2 * val2 + val3 * val3)) +
              ((val4 * val4 + val5 * val5) + (val6 * val6 + val7 * val7));
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    vsq += __shfl_xor_sync(0xffffffffu, vsq, mask);
  }
  if (lane == 0) {
    smWarpPair[warp_id].x = vsq;
  }
  __syncthreads();
  if (warp_id == 0) {
    float acc = (lane < 12) ? smWarpPair[lane].x : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) {
      smScalar0 = rsqrtf(acc * (1.0f / 3072.0f) + eps);
    }
  }
  __syncthreads();

  const float val_rstd = smScalar0;
  const float sig0 = pgf0.x * val0 * val_rstd;
  const float sig1 = pgf0.y * val1 * val_rstd;
  const float sig2 = pgf1.x * val2 * val_rstd;
  const float sig3 = pgf1.y * val3 * val_rstd;
  const float sig4 = pgf2.x * val4 * val_rstd;
  const float sig5 = pgf2.y * val5 * val_rstd;
  const float sig6 = pgf3.x * val6 * val_rstd;
  const float sig7 = pgf3.y * val7 * val_rstd;

  const float inv_sqrt_dim = 1.0f / sqrtf(3072.0f);

#pragma unroll 1
  for (int ch = 0; ch < 4; ++ch) {
    const __nv_bfloat16* q_src = hidden_ptr + token * hidden_stride_t + ch * hidden_stride_h + col;
    const __nv_bfloat16* k_src = proj_ptr + token * proj_stride_t + ch * 3072 + col;
    const uint4 kn_u4 = *reinterpret_cast<const uint4*>(key_norm_ptr + ch * 3072 + col);
    const uint4 qn_u4 = *reinterpret_cast<const uint4*>(query_norm_ptr + ch * 3072 + col);
    const uint4 hc_u4 = *reinterpret_cast<const uint4*>(hc_scales_ptr + ch * 3072 + col);

    const float q0 = __bfloat162float(q_src[0]);
    const float q1 = __bfloat162float(q_src[1]);
    const float q2 = __bfloat162float(q_src[2]);
    const float q3 = __bfloat162float(q_src[3]);
    const float q4 = __bfloat162float(q_src[4]);
    const float q5 = __bfloat162float(q_src[5]);
    const float q6 = __bfloat162float(q_src[6]);
    const float q7 = __bfloat162float(q_src[7]);

    const float k0 = __bfloat162float(k_src[0]);
    const float k1 = __bfloat162float(k_src[1]);
    const float k2 = __bfloat162float(k_src[2]);
    const float k3 = __bfloat162float(k_src[3]);
    const float k4 = __bfloat162float(k_src[4]);
    const float k5 = __bfloat162float(k_src[5]);
    const float k6 = __bfloat162float(k_src[6]);
    const float k7 = __bfloat162float(k_src[7]);

    float ksq = ((k0 * k0 + k1 * k1) + (k2 * k2 + k3 * k3)) +
                ((k4 * k4 + k5 * k5) + (k6 * k6 + k7 * k7));
    float qsq = ((q0 * q0 + q1 * q1) + (q2 * q2 + q3 * q3)) +
                ((q4 * q4 + q5 * q5) + (q6 * q6 + q7 * q7));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      ksq += __shfl_xor_sync(0xffffffffu, ksq, mask);
      qsq += __shfl_xor_sync(0xffffffffu, qsq, mask);
    }
    if (lane == 0) {
      smWarpPair[warp_id] = make_float2(ksq, qsq);
    }
    __syncthreads();
    if (warp_id == 0) {
      float ak = (lane < 12) ? smWarpPair[lane].x : 0.0f;
      float aq = (lane < 12) ? smWarpPair[lane].y : 0.0f;
#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        ak += __shfl_xor_sync(0xffffffffu, ak, mask);
        aq += __shfl_xor_sync(0xffffffffu, aq, mask);
      }
      if (lane == 0) {
        smScalar0 = rsqrtf(ak * (1.0f / 3072.0f) + eps);
        smScalar1 = rsqrtf(aq * (1.0f / 3072.0f) + eps);
      }
    }
    __syncthreads();

    const float krstd = smScalar0;
    const float qrstd = smScalar1;

    const __nv_bfloat162* kn2 = reinterpret_cast<const __nv_bfloat162*>(&kn_u4);
    const __nv_bfloat162* qn2 = reinterpret_cast<const __nv_bfloat162*>(&qn_u4);
    const float2 knf0 = __bfloat1622float2(kn2[0]);
    const float2 knf1 = __bfloat1622float2(kn2[1]);
    const float2 knf2 = __bfloat1622float2(kn2[2]);
    const float2 knf3 = __bfloat1622float2(kn2[3]);
    const float2 qnf0 = __bfloat1622float2(qn2[0]);
    const float2 qnf1 = __bfloat1622float2(qn2[1]);
    const float2 qnf2 = __bfloat1622float2(qn2[2]);
    const float2 qnf3 = __bfloat1622float2(qn2[3]);

    // Match exact BF16 intermediate tensor boundaries of `engram_ops.py:155-167`
    const float p0 = bf16_round_to_f32(bf16_round_to_f32(k0 * krstd * knf0.x) * bf16_round_to_f32(q0 * qrstd * qnf0.x));
    const float p1 = bf16_round_to_f32(bf16_round_to_f32(k1 * krstd * knf0.y) * bf16_round_to_f32(q1 * qrstd * qnf0.y));
    const float p2 = bf16_round_to_f32(bf16_round_to_f32(k2 * krstd * knf1.x) * bf16_round_to_f32(q2 * qrstd * qnf1.x));
    const float p3 = bf16_round_to_f32(bf16_round_to_f32(k3 * krstd * knf1.y) * bf16_round_to_f32(q3 * qrstd * qnf1.y));
    const float p4 = bf16_round_to_f32(bf16_round_to_f32(k4 * krstd * knf2.x) * bf16_round_to_f32(q4 * qrstd * qnf2.x));
    const float p5 = bf16_round_to_f32(bf16_round_to_f32(k5 * krstd * knf2.y) * bf16_round_to_f32(q5 * qrstd * qnf2.y));
    const float p6 = bf16_round_to_f32(bf16_round_to_f32(k6 * krstd * knf3.x) * bf16_round_to_f32(q6 * qrstd * qnf3.x));
    const float p7 = bf16_round_to_f32(bf16_round_to_f32(k7 * krstd * knf3.y) * bf16_round_to_f32(q7 * qrstd * qnf3.y));

    float dot_part = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      dot_part += __shfl_xor_sync(0xffffffffu, dot_part, mask);
    }
    if (lane == 0) {
      smWarpPair[warp_id].x = dot_part;
    }
    __syncthreads();
    if (warp_id == 0) {
      float acc = (lane < 12) ? smWarpPair[lane].x : 0.0f;
#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
      }
      if (lane == 0) {
        const float dot = bf16_round_to_f32(bf16_round_to_f32(acc) * inv_sqrt_dim);
        const float mag = bf16_round_to_f32(sqrtf(fmaxf(fabsf(dot), 1e-6f)));
        const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        smScalar0 = bf16_round_to_f32(1.0f / (1.0f + expf(-(sgn * mag))));
      }
    }
    __syncthreads();

    const float gate = smScalar0;
    const __nv_bfloat162* hc2 = reinterpret_cast<const __nv_bfloat162*>(&hc_u4);
    const float2 hcf0 = __bfloat1622float2(hc2[0]);
    const float2 hcf1 = __bfloat1622float2(hc2[1]);
    const float2 hcf2 = __bfloat1622float2(hc2[2]);
    const float2 hcf3 = __bfloat1622float2(hc2[3]);

    __nv_bfloat16* dst = out_ptr + token * out_stride_t + ch * out_stride_h + col;
    dst[0] = __float2bfloat16_rn(q0 + bf16_round_to_f32((gate + hcf0.x) * sig0));
    dst[1] = __float2bfloat16_rn(q1 + bf16_round_to_f32((gate + hcf0.y) * sig1));
    dst[2] = __float2bfloat16_rn(q2 + bf16_round_to_f32((gate + hcf1.x) * sig2));
    dst[3] = __float2bfloat16_rn(q3 + bf16_round_to_f32((gate + hcf1.y) * sig3));
    dst[4] = __float2bfloat16_rn(q4 + bf16_round_to_f32((gate + hcf2.x) * sig4));
    dst[5] = __float2bfloat16_rn(q5 + bf16_round_to_f32((gate + hcf2.y) * sig5));
    dst[6] = __float2bfloat16_rn(q6 + bf16_round_to_f32((gate + hcf3.x) * sig6));
    dst[7] = __float2bfloat16_rn(q7 + bf16_round_to_f32((gate + hcf3.y) * sig7));
    __syncthreads();
  }
}

// =============================================================================
// Host C++ Launchers
// =============================================================================

at::Tensor ihc_fold_mean_f32(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_gates,
    int64_t row_idx) {
  TORCH_CHECK(x.is_cuda() && residual.is_cuda() && post_gates.is_cuda(),
              "ihc_fold_mean_f32 expects CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && residual.scalar_type() == at::kBFloat16,
              "ihc_fold_mean_f32 expects BF16 x and residual");
  TORCH_CHECK(post_gates.scalar_type() == at::kFloat,
              "ihc_fold_mean_f32 expects FP32 post_gates");
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && post_gates.is_contiguous(),
              "ihc_fold_mean_f32 expects contiguous inputs");
  TORCH_CHECK(residual.dim() == 3 && residual.size(1) == 4,
              "ihc_fold_mean_f32 expects residual [T, 4, H]");
  const int64_t num_rows = x.size(0);
  const int64_t hidden = x.size(1);
  TORCH_CHECK(row_idx >= 0 && row_idx < num_rows, "row_idx out of bounds");

  const c10::cuda::CUDAGuard device_guard(x.device());
  auto out = at::empty({hidden}, x.options().dtype(at::kFloat));
  const int threads = 256;
  const int blocks = static_cast<int>((hidden + threads - 1) / threads);
  ihc_fold_mean_f32_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      out.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
      post_gates.data_ptr<float>(),
      row_idx,
      hidden);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor clamped_swiglu_bf16(const at::Tensor& gate_up, double limit) {
  TORCH_CHECK(gate_up.is_cuda() && gate_up.scalar_type() == at::kBFloat16,
              "clamped_swiglu_bf16 expects CUDA BF16 gate_up");
  TORCH_CHECK(gate_up.is_contiguous() && gate_up.dim() == 2 && (gate_up.size(1) % 2 == 0),
              "clamped_swiglu_bf16 expects contiguous [T, 2*I] tensor");
  const int64_t num_rows = gate_up.size(0);
  const int64_t inter_dim = gate_up.size(1) / 2;
  const c10::cuda::CUDAGuard device_guard(gate_up.device());
  auto out = at::empty({num_rows, inter_dim}, gate_up.options());
  const int64_t total = num_rows * inter_dim;
  if (total == 0) {
    return out;
  }
  const int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  clamped_swiglu_bf16_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      num_rows,
      inter_dim,
      static_cast<float>(limit));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void roce_stage_v4(at::Tensor& dst_sys, const at::Tensor& src_gpu) {
  TORCH_CHECK(dst_sys.is_cuda() && src_gpu.is_cuda(), "roce_stage_v4 expects CUDA tensors");
  TORCH_CHECK(dst_sys.is_contiguous() && src_gpu.is_contiguous(), "contiguous tensors required");
  const int64_t nbytes = static_cast<int64_t>(src_gpu.nbytes());
  TORCH_CHECK(static_cast<int64_t>(dst_sys.nbytes()) >= nbytes && (nbytes % 16 == 0),
              "roce_stage_v4 expects 16-byte aligned byte size");
  if (nbytes == 0) {
    return;
  }
  const c10::cuda::CUDAGuard device_guard(src_gpu.device());
  const int64_t n_vec4 = nbytes / 16;
  const int threads = 256;
  const int blocks = static_cast<int>((n_vec4 + threads - 1) / threads);
  roce_stage_v4_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint4*>(dst_sys.data_ptr()),
      reinterpret_cast<const uint4*>(src_gpu.data_ptr()),
      n_vec4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor roce_add_sys_bf16_v4(const at::Tensor& local_bf16, const at::Tensor& peer_sys_bf16) {
  TORCH_CHECK(local_bf16.is_cuda() && peer_sys_bf16.is_cuda(),
              "roce_add_sys_bf16_v4 expects CUDA tensors");
  TORCH_CHECK(local_bf16.scalar_type() == at::kBFloat16 &&
                  peer_sys_bf16.scalar_type() == at::kBFloat16,
              "roce_add_sys_bf16_v4 expects BF16 tensors");
  TORCH_CHECK(local_bf16.is_contiguous() && peer_sys_bf16.is_contiguous(),
              "contiguous tensors required");
  const int64_t numel = local_bf16.numel();
  TORCH_CHECK(peer_sys_bf16.numel() >= numel && (numel % 8 == 0),
              "roce_add_sys_bf16_v4 expects 8-element aligned BF16 tensors");
  const c10::cuda::CUDAGuard device_guard(local_bf16.device());
  auto out = at::empty_like(local_bf16);
  if (numel == 0) {
    return out;
  }
  const int64_t n_vec4 = numel / 8;
  const int threads = 256;
  const int blocks = static_cast<int>((n_vec4 + threads - 1) / threads);
  roce_add_sys_bf16_v4_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint4*>(out.data_ptr()),
      reinterpret_cast<const uint4*>(local_bf16.data_ptr()),
      reinterpret_cast<const uint4*>(peer_sys_bf16.data_ptr()),
      n_vec4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void sink_mla_extend_bf16(
    const at::Tensor& q,
    const at::Tensor& kv_flat,
    const at::Tensor& indices,
    const c10::optional<at::Tensor>& sinks,
    at::Tensor& out,
    double sm_scale) {
  const int64_t rows = q.size(0);
  if (rows <= 0) {
    return;
  }
  const int64_t heads = q.size(1);
  TORCH_CHECK(q.is_cuda() && kv_flat.is_cuda() && indices.is_cuda() && out.is_cuda(),
              "sink_mla_extend_bf16 requires CUDA tensors");
  TORCH_CHECK(q.dim() == 3 && (heads == 32 || heads == 16) && q.size(2) == 576 &&
                  q.stride(2) == 1 && q.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(q.data_ptr()) & 3u) == 0u &&
                  (q.stride(0) & 1) == 0 && (q.stride(1) & 1) == 0,
              "sink_mla_extend_bf16 expects BF16 q [rows, 16|32, 576]");
  TORCH_CHECK(kv_flat.dim() == 2 && kv_flat.size(1) >= 64 * 656 &&
                  kv_flat.stride(1) == 1 && kv_flat.scalar_type() == at::kByte &&
                  (reinterpret_cast<uintptr_t>(kv_flat.data_ptr()) & 15u) == 0u &&
                  (kv_flat.stride(0) & 15) == 0,
              "sink_mla_extend_bf16 expects 16B-aligned uint8 kv_flat [num_pages, >=41984]");
  const int64_t capacity = indices.size(1);
  TORCH_CHECK(indices.dim() == 2 && indices.size(0) == rows &&
                  indices.stride(1) == 1 && indices.scalar_type() == at::kInt &&
                  capacity >= 0 && capacity <= kMlaMaxChunks * 32,
              "sink_mla_extend_bf16 expects int32 indices [rows, <=4096]");
  const float* sinks_ptr = nullptr;
  if (sinks.has_value() && sinks->defined()) {
    TORCH_CHECK(sinks->is_cuda() && sinks->is_contiguous() &&
                    sinks->numel() == heads && sinks->scalar_type() == at::kFloat,
                "sink_mla_extend_bf16 expects contiguous float32 sinks [heads]");
    sinks_ptr = sinks->data_ptr<float>();
  }
  TORCH_CHECK(out.is_contiguous() && out.dim() == 3 &&
                  out.size(0) == rows && out.size(1) == heads && out.size(2) == 512 &&
                  out.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u,
              "sink_mla_extend_bf16 expects contiguous 16B-aligned BF16 out [rows, heads, 512]");

  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(rows));
  const float scale_log2 = static_cast<float>(sm_scale * 1.4426950408889634);
  const int dev = q.get_device();

  if (heads == 32) {
    constexpr int kDynSmem32 = static_cast<int>(sizeof(SinkMla32hSmem));
    static int attr_set_dev32 = -1;
    if (attr_set_dev32 != dev) {
      cudaError_t aerr = cudaFuncSetAttribute(
          sink_mla_extend_bf16_32h_kernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          kDynSmem32);
      TORCH_CHECK(aerr == cudaSuccess,
                  "sink_mla_extend_bf16_32h_kernel smem attr error: ",
                  cudaGetErrorString(aerr));
      attr_set_dev32 = dev;
    }
    sink_mla_extend_bf16_32h_kernel<<<grid, 256, kDynSmem32, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        kv_flat.data_ptr<uint8_t>(),
        indices.data_ptr<int32_t>(),
        sinks_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows,
        kv_flat.size(0),
        kv_flat.stride(0),
        q.stride(0),
        q.stride(1),
        indices.stride(0),
        static_cast<int>(capacity),
        scale_log2);
  } else {
    constexpr int kDynSmem16 = static_cast<int>(sizeof(SinkMla16hSmem));
    static int attr_set_dev16 = -1;
    if (attr_set_dev16 != dev) {
      cudaError_t aerr = cudaFuncSetAttribute(
          sink_mla_extend_bf16_16h_kernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          kDynSmem16);
      TORCH_CHECK(aerr == cudaSuccess,
                  "sink_mla_extend_bf16_16h_kernel smem attr error: ",
                  cudaGetErrorString(aerr));
      attr_set_dev16 = dev;
    }
    sink_mla_extend_bf16_16h_kernel<<<grid, 256, kDynSmem16, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        kv_flat.data_ptr<uint8_t>(),
        indices.data_ptr<int32_t>(),
        sinks_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows,
        kv_flat.size(0),
        kv_flat.stride(0),
        q.stride(0),
        q.stride(1),
        indices.stride(0),
        static_cast<int>(capacity),
        scale_log2);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void roce_oneshot_allreduce_rmsnorm_bf16(
    const at::Tensor& inp,
    const c10::optional<at::Tensor>& residual,
    const at::Tensor& weight,
    at::Tensor& norm_out,
    const c10::optional<at::Tensor>& residual_out,
    at::Tensor& counters,
    int64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int64_t stage_index,
    int64_t tail_index,
    int64_t rung_index,
    int64_t arrival_index,
    int64_t grid_x,
    int64_t world_size,
    int64_t rank,
    int64_t slots,
    int64_t flag_stride,
    int64_t hca_count,
    int64_t neighbor_lanes,
    bool ring4,
    int64_t single_lane_max_bytes,
    double eps) {
  TORCH_CHECK(inp.is_cuda() && weight.is_cuda() && norm_out.is_cuda() && counters.is_cuda(),
              "roce_oneshot_allreduce_rmsnorm_bf16 requires CUDA tensors");
  TORCH_CHECK(inp.scalar_type() == at::kBFloat16 &&
                  weight.scalar_type() == at::kBFloat16 &&
                  norm_out.scalar_type() == at::kBFloat16,
              "roce_oneshot_allreduce_rmsnorm_bf16 expects BF16 tensors");
  TORCH_CHECK(inp.is_contiguous() && weight.is_contiguous() && norm_out.is_contiguous() &&
                  counters.is_contiguous() && counters.scalar_type() == at::kInt,
              "roce_oneshot_allreduce_rmsnorm_bf16 expects contiguous inputs");
  TORCH_CHECK(inp.dim() == 2 && inp.size(1) == 3072 &&
                  weight.numel() == 3072 && norm_out.sizes() == inp.sizes(),
              "roce_oneshot_allreduce_rmsnorm_bf16 expects [T, 3072] BF16 shape");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
                reinterpret_cast<uintptr_t>(weight.data_ptr()) |
                reinterpret_cast<uintptr_t>(norm_out.data_ptr())) & 15u) == 0u,
              "roce_oneshot_allreduce_rmsnorm_bf16 requires 16-byte aligned pointers");

  const int64_t num_rows = inp.size(0);
  if (num_rows <= 0) {
    return;
  }

  const uint8_t* res_ptr = nullptr;
  if (residual.has_value() && residual->defined()) {
    TORCH_CHECK(residual->is_cuda() && residual->is_contiguous() &&
                    residual->scalar_type() == at::kBFloat16 &&
                    residual->sizes() == inp.sizes() &&
                    (reinterpret_cast<uintptr_t>(residual->data_ptr()) & 15u) == 0u,
                "roce_oneshot_allreduce_rmsnorm_bf16 invalid residual tensor");
    res_ptr = static_cast<const uint8_t*>(residual->data_ptr());
  }

  uint8_t* res_out_ptr = nullptr;
  if (residual_out.has_value() && residual_out->defined()) {
    TORCH_CHECK(residual_out->is_cuda() && residual_out->is_contiguous() &&
                    residual_out->scalar_type() == at::kBFloat16 &&
                    residual_out->sizes() == inp.sizes() &&
                    (reinterpret_cast<uintptr_t>(residual_out->data_ptr()) & 15u) == 0u,
                "roce_oneshot_allreduce_rmsnorm_bf16 invalid residual_out tensor");
    res_out_ptr = static_cast<uint8_t*>(residual_out->data_ptr());
  }

  TORCH_CHECK(grid_x >= 1 && (grid_x & (grid_x - 1)) == 0,
              "roce_oneshot_allreduce_rmsnorm_bf16 requires power-of-two grid_x");
  TORCH_CHECK(world_size >= 2 && world_size * hca_count <= 384,
              "roce_oneshot_allreduce_rmsnorm_bf16 invalid world_size/hca_count");

  const c10::cuda::CUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  roce_oneshot_allreduce_rmsnorm_bf16_kernel<<<static_cast<unsigned int>(grid_x), 384, 0, stream>>>(
      static_cast<const uint8_t*>(inp.data_ptr()),
      res_ptr,
      static_cast<const uint8_t*>(weight.data_ptr()),
      static_cast<uint8_t*>(norm_out.data_ptr()),
      res_out_ptr,
      counters.data_ptr<int32_t>(),
      region_base,
      static_cast<int32_t>(num_rows),
      static_cast<int32_t>(recv_off),
      static_cast<int32_t>(flag_off),
      static_cast<int32_t>(send_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(stage_index),
      static_cast<int32_t>(tail_index),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(arrival_index),
      static_cast<int32_t>(grid_x),
      static_cast<int32_t>(world_size),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots),
      static_cast<int32_t>(flag_stride),
      static_cast<int32_t>(hca_count),
      static_cast<int32_t>(neighbor_lanes),
      ring4 ? 1 : 0,
      static_cast<int32_t>(single_lane_max_bytes),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void topk16_sigmoid_bias_512(
    const at::Tensor& logits,
    const at::Tensor& bias,
    const c10::optional<at::Tensor>& is_padding,
    bool renormalize,
    double routed_scaling_factor,
    at::Tensor& weights_out,
    at::Tensor& ids_out) {
  const int64_t num_tokens = logits.size(0);
  if (num_tokens <= 0) {
    return;
  }
  TORCH_CHECK(logits.is_cuda() && bias.is_cuda() && weights_out.is_cuda() && ids_out.is_cuda(),
              "topk16_sigmoid_bias_512 requires CUDA tensors");
  TORCH_CHECK(logits.dim() == 2 && logits.size(1) == kHy41Experts && logits.stride(1) == 1,
              "topk16_sigmoid_bias_512 expects [T, 512] row-contiguous logits");
  TORCH_CHECK(logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16,
              "topk16_sigmoid_bias_512 expects float32 or bfloat16 logits");
  TORCH_CHECK(bias.is_contiguous() && bias.numel() == kHy41Experts &&
                  bias.scalar_type() == at::kFloat &&
                  (reinterpret_cast<uintptr_t>(bias.data_ptr()) & 15u) == 0u,
              "topk16_sigmoid_bias_512 expects 16B-aligned float32 bias [512]");
  TORCH_CHECK(weights_out.is_contiguous() && weights_out.dim() == 2 &&
                  weights_out.size(0) == num_tokens && weights_out.size(1) == kHy41TopK &&
                  weights_out.scalar_type() == at::kFloat,
              "topk16_sigmoid_bias_512 expects contiguous float32 weights_out [T, 16]");
  TORCH_CHECK(ids_out.is_contiguous() && ids_out.dim() == 2 &&
                  ids_out.size(0) == num_tokens && ids_out.size(1) == kHy41TopK &&
                  (ids_out.scalar_type() == at::kInt || ids_out.scalar_type() == at::kLong),
              "topk16_sigmoid_bias_512 expects contiguous int32/int64 ids_out [T, 16]");

  const uint8_t* pad_ptr = nullptr;
  if (is_padding.has_value() && is_padding->defined()) {
    TORCH_CHECK(is_padding->is_cuda() && is_padding->is_contiguous() &&
                    is_padding->numel() >= num_tokens && is_padding->element_size() == 1,
                "topk16_sigmoid_bias_512 expects contiguous bool/uint8 is_padding");
    pad_ptr = static_cast<const uint8_t*>(is_padding->data_ptr());
  }

  const c10::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int blocks =
      static_cast<int>((num_tokens + kRouterWarpsPerBlock - 1) / kRouterWarpsPerBlock);
  const float scale_f = static_cast<float>(routed_scaling_factor);

  if (logits.scalar_type() == at::kFloat) {
    if (ids_out.scalar_type() == at::kInt) {
      topk16_sigmoid_bias_512_kernel<float, int32_t><<<blocks, kRouterThreads, 0, stream>>>(
          logits.data_ptr<float>(),
          bias.data_ptr<float>(),
          pad_ptr,
          weights_out.data_ptr<float>(),
          ids_out.data_ptr<int32_t>(),
          num_tokens,
          logits.stride(0),
          renormalize,
          scale_f);
    } else {
      topk16_sigmoid_bias_512_kernel<float, int64_t><<<blocks, kRouterThreads, 0, stream>>>(
          logits.data_ptr<float>(),
          bias.data_ptr<float>(),
          pad_ptr,
          weights_out.data_ptr<float>(),
          ids_out.data_ptr<int64_t>(),
          num_tokens,
          logits.stride(0),
          renormalize,
          scale_f);
    }
  } else {
    if (ids_out.scalar_type() == at::kInt) {
      topk16_sigmoid_bias_512_kernel<__nv_bfloat16, int32_t><<<blocks, kRouterThreads, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
          bias.data_ptr<float>(),
          pad_ptr,
          weights_out.data_ptr<float>(),
          ids_out.data_ptr<int32_t>(),
          num_tokens,
          logits.stride(0),
          renormalize,
          scale_f);
    } else {
      topk16_sigmoid_bias_512_kernel<__nv_bfloat16, int64_t><<<blocks, kRouterThreads, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
          bias.data_ptr<float>(),
          pad_ptr,
          weights_out.data_ptr<float>(),
          ids_out.data_ptr<int64_t>(),
          num_tokens,
          logits.stride(0),
          renormalize,
          scale_f);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor fused_sigmoid_gate_mul_bf16(const at::Tensor& x, const at::Tensor& gate) {
  TORCH_CHECK(x.is_cuda() && gate.is_cuda(), "fused_sigmoid_gate_mul_bf16 requires CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16,
              "fused_sigmoid_gate_mul_bf16 expects BF16 tensors");
  TORCH_CHECK(x.is_contiguous() && gate.is_contiguous() && x.sizes() == gate.sizes(),
              "fused_sigmoid_gate_mul_bf16 expects matching contiguous tensors");

  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty_like(x);
  const int64_t numel = x.numel();
  if (numel == 0) {
    return out;
  }
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const bool vec8_ok =
      ((numel & 7) == 0) &&
      (((reinterpret_cast<uintptr_t>(x.data_ptr()) |
         reinterpret_cast<uintptr_t>(gate.data_ptr()) |
         reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u);
  const int threads = 256;
  if (vec8_ok) {
    const int64_t n_vec4 = numel >> 3;
    const int blocks = static_cast<int>((n_vec4 + threads - 1) / threads);
    fused_sigmoid_gate_mul_bf16_vec8_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<uint4*>(out.data_ptr()),
        reinterpret_cast<const uint4*>(x.data_ptr()),
        reinterpret_cast<const uint4*>(gate.data_ptr()),
        n_vec4);
  } else {
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    fused_sigmoid_gate_mul_bf16_scalar_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
        numel);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void engram_lookup_norm_bf16(
    const at::Tensor& table,
    const c10::optional<at::Tensor>& scales,
    const at::Tensor& hashes,
    int64_t vocab_start,
    int64_t vocab_end,
    const at::Tensor& gamma,
    double eps,
    at::Tensor& out) {
  const int64_t num_tokens = hashes.size(0);
  const int64_t heads = hashes.size(1);
  if (num_tokens <= 0 || heads <= 0) {
    out.zero_();
    return;
  }
  TORCH_CHECK(table.is_cuda() && hashes.is_cuda() && gamma.is_cuda() && out.is_cuda(),
              "engram_lookup_norm_bf16 requires CUDA/UVA tensors");
  TORCH_CHECK(table.is_contiguous() && table.dim() == 2 && table.size(1) == 96,
              "engram_lookup_norm_bf16 expects contiguous [rows, 96] table");
  const bool is_fp8 = (table.scalar_type() == at::kFloat8_e4m3fn);
  TORCH_CHECK(is_fp8 || table.scalar_type() == at::kBFloat16,
              "engram_lookup_norm_bf16 expects FP8 e4m3fn or BF16 table");
  TORCH_CHECK(hashes.dim() == 2 && hashes.stride(1) == 1 && hashes.scalar_type() == at::kInt,
              "engram_lookup_norm_bf16 expects row-slice int32 hashes [T, heads]");
  TORCH_CHECK(gamma.is_contiguous() && gamma.dim() == 2 &&
                  gamma.size(0) == heads && gamma.size(1) == 96 &&
                  gamma.scalar_type() == at::kBFloat16,
              "engram_lookup_norm_bf16 expects contiguous BF16 gamma [heads, 96]");
  TORCH_CHECK(out.is_contiguous() && out.dim() == 2 &&
                  out.size(0) == num_tokens && out.size(1) == heads * 96 &&
                  out.scalar_type() == at::kBFloat16,
              "engram_lookup_norm_bf16 expects contiguous BF16 out [T, heads*96]");

  const __nv_bfloat16* scales_ptr = nullptr;
  if (scales.has_value() && scales->defined()) {
    TORCH_CHECK(scales->is_cuda() && scales->is_contiguous() &&
                    scales->numel() == table.size(0) &&
                    scales->scalar_type() == at::kBFloat16,
                "engram_lookup_norm_bf16 expects contiguous BF16 scales");
    scales_ptr = reinterpret_cast<const __nv_bfloat16*>(scales->data_ptr());
  }

  const c10::cuda::CUDAGuard guard(hashes.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int64_t total_items = num_tokens * heads;
  const int blocks = static_cast<int>((total_items + 3) / 4);
  if (is_fp8) {
    engram_lookup_norm_dim96_bf16_kernel<true><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(table.data_ptr()),
        scales_ptr,
        hashes.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        total_items,
        heads,
        hashes.stride(0),
        vocab_start,
        vocab_end,
        static_cast<float>(eps));
  } else {
    engram_lookup_norm_dim96_bf16_kernel<false><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(table.data_ptr()),
        scales_ptr,
        hashes.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        total_items,
        heads,
        hashes.stride(0),
        vocab_start,
        vocab_end,
        static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor engram_gated_update_bf16(
    const at::Tensor& hidden,
    const at::Tensor& proj,
    const at::Tensor& hashes,
    const at::Tensor& key_norm,
    const at::Tensor& query_norm,
    const at::Tensor& pre_gamma,
    const at::Tensor& hc_scales,
    double eps) {
  TORCH_CHECK(hidden.is_cuda() && proj.is_cuda() && hashes.is_cuda() &&
                  key_norm.is_cuda() && query_norm.is_cuda() &&
                  pre_gamma.is_cuda() && hc_scales.is_cuda(),
              "engram_gated_update_bf16 requires CUDA tensors");
  TORCH_CHECK(hidden.dim() == 3 && hidden.size(1) == 4 && hidden.size(2) == 3072 &&
                  hidden.stride(2) == 1 && hidden.scalar_type() == at::kBFloat16,
              "engram_gated_update_bf16 expects BF16 hidden [T, 4, 3072]");
  const int64_t num_tokens = hidden.size(0);
  auto out = at::empty_like(hidden);
  if (num_tokens <= 0) {
    return out;
  }
  TORCH_CHECK(proj.dim() == 2 && proj.size(0) == num_tokens && proj.size(1) == 5 * 3072 &&
                  proj.stride(1) == 1 && proj.scalar_type() == at::kBFloat16,
              "engram_gated_update_bf16 expects BF16 proj [T, 15360]");
  TORCH_CHECK(hashes.dim() == 2 && hashes.size(0) == num_tokens &&
                  hashes.stride(1) == 1 && hashes.scalar_type() == at::kInt,
              "engram_gated_update_bf16 expects int32 hashes [T, cols]");
  TORCH_CHECK(key_norm.is_contiguous() && query_norm.is_contiguous() &&
                  pre_gamma.is_contiguous() && hc_scales.is_contiguous() &&
                  key_norm.scalar_type() == at::kBFloat16 &&
                  query_norm.scalar_type() == at::kBFloat16 &&
                  pre_gamma.scalar_type() == at::kBFloat16 &&
                  hc_scales.scalar_type() == at::kBFloat16 &&
                  key_norm.numel() == 4 * 3072 && query_norm.numel() == 4 * 3072 &&
                  pre_gamma.numel() == 3072 && hc_scales.numel() == 4 * 3072,
              "engram_gated_update_bf16 expects contiguous BF16 norm/scale weights");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(key_norm.data_ptr()) |
                reinterpret_cast<uintptr_t>(query_norm.data_ptr()) |
                reinterpret_cast<uintptr_t>(pre_gamma.data_ptr()) |
                reinterpret_cast<uintptr_t>(hc_scales.data_ptr())) & 15u) == 0u,
              "engram_gated_update_bf16 requires 16-byte aligned weight tensors");

  const c10::cuda::CUDAGuard guard(hidden.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  engram_gated_update_h3072_hc4_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr()),
      hashes.data_ptr<int32_t>(),
      reinterpret_cast<const __nv_bfloat16*>(key_norm.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(query_norm.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(pre_gamma.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(hc_scales.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      hidden.stride(0),
      hidden.stride(1),
      proj.stride(0),
      hashes.stride(0),
      out.stride(0),
      out.stride(1),
      static_cast<int32_t>(hashes.size(1)),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

TORCH_LIBRARY(hy41_sm121, m) {
  m.def("ihc_fold_mean_f32(Tensor x, Tensor residual, Tensor post_gates, int row_idx) -> Tensor");
  m.def("clamped_swiglu_bf16(Tensor gate_up, float limit) -> Tensor");
  m.def("roce_stage_v4(Tensor(a!) dst_sys, Tensor src_gpu) -> ()");
  m.def("roce_add_sys_bf16_v4(Tensor local_bf16, Tensor peer_sys_bf16) -> Tensor");
  m.def("sink_mla_extend_bf16(Tensor q, Tensor kv_flat, Tensor indices, Tensor? sinks, Tensor(a!) out, float sm_scale) -> ()");
  m.def("roce_oneshot_allreduce_rmsnorm_bf16(Tensor inp, Tensor? residual, Tensor weight, Tensor(a!) norm_out, Tensor(b!)? residual_out, Tensor(c!) counters, int region_base, int recv_off, int flag_off, int send_off, int ctrl_off, int slot_bytes, int stage_index, int tail_index, int rung_index, int arrival_index, int grid_x, int world_size, int rank, int slots, int flag_stride, int hca_count, int neighbor_lanes, bool ring4, int single_lane_max_bytes, float eps) -> ()");
  m.def("topk16_sigmoid_bias_512(Tensor logits, Tensor bias, Tensor? is_padding, bool renormalize, float routed_scaling_factor, Tensor(a!) weights_out, Tensor(b!) ids_out) -> ()");
  m.def("fused_sigmoid_gate_mul_bf16(Tensor x, Tensor gate) -> Tensor");
  m.def("engram_lookup_norm_bf16(Tensor table, Tensor? scales, Tensor hashes, int vocab_start, int vocab_end, Tensor gamma, float eps, Tensor(a!) out) -> ()");
  m.def("engram_gated_update_bf16(Tensor hidden, Tensor proj, Tensor hashes, Tensor key_norm, Tensor query_norm, Tensor pre_gamma, Tensor hc_scales, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(hy41_sm121, CUDA, m) {
  m.impl("ihc_fold_mean_f32", &ihc_fold_mean_f32);
  m.impl("clamped_swiglu_bf16", &clamped_swiglu_bf16);
  m.impl("roce_stage_v4", &roce_stage_v4);
  m.impl("roce_add_sys_bf16_v4", &roce_add_sys_bf16_v4);
  m.impl("sink_mla_extend_bf16", &sink_mla_extend_bf16);
  m.impl("roce_oneshot_allreduce_rmsnorm_bf16", &roce_oneshot_allreduce_rmsnorm_bf16);
  m.impl("topk16_sigmoid_bias_512", &topk16_sigmoid_bias_512);
  m.impl("fused_sigmoid_gate_mul_bf16", &fused_sigmoid_gate_mul_bf16);
  m.impl("engram_lookup_norm_bf16", &engram_lookup_norm_bf16);
  m.impl("engram_gated_update_bf16", &engram_gated_update_bf16);
}
