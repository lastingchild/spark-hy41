// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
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
//  10. `clamped_swiglu_bf16_out`: in-place 128-bit `uint4` vectorized clamped SwiGLU
//      replacing Humming's `process_input_kernel` (`100x` faster decode, `4.5x` faster prefill)
//  11. `ihc_boundary_h3072_hc4_bf16`: single-pass register-resident 4-stream iHC boundary
//      (post-fold + 12288-dim RMS/hc_fn gate + pre-reduce + 3072-dim RMSNorm in 1 launch)

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Optional.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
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

__device__ __forceinline__ uint4 cvt_fp8x8_to_bf16_u4(uint2 fp8_8) {
  uint4 out_v;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
  const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&fp8_8);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __half2_raw hr2 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p16[i]), __NV_E4M3);
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr2));
    op[i] = __floats2bfloat162_rn(f2.x, f2.y);
  }
  return out_v;
}

__device__ __forceinline__ uint32_t cvt_fp8x2_to_bf16x2_u32(uint16_t fp8x2) {
  const __half2_raw hr2 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp8x2), __NV_E4M3);
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr2));
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ int w_swz4(int wr) {
  return (wr & 3) ^ ((wr >> 2) & 1);
}

__device__ __forceinline__ uint4 mul_sigmoid_bf16x8_u4(uint4 xv, uint4 gv) {
  uint4 ov;
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(x2[i]);
    const float2 gf = __bfloat1622float2(g2[i]);
    o2[i] = __floats2bfloat162_rn(xf.x / (1.0f + expf(-gf.x)), xf.y / (1.0f + expf(-gf.y)));
  }
  return ov;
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
  const float silu_g = (g <= -88.0f) ? 0.0f : (g / (1.0f + expf(-g)));
  out[tid] = __float2bfloat16_rn(silu_g * u);
}

template <uint32_t kFixedVecInter>
__global__ __launch_bounds__(256) void clamped_swiglu_bf16_vec8_kernel(
    uint4* __restrict__ out_vec,
    const uint4* __restrict__ gate_up_vec,
    uint32_t total_vec,
    uint32_t vec_inter_rt,
    float limit) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total_vec) {
    return;
  }
  const uint32_t vec_inter = (kFixedVecInter > 0u) ? kFixedVecInter : vec_inter_rt;
  const uint32_t row = (kFixedVecInter > 0u) ? (tid / kFixedVecInter) : (tid / vec_inter);
  const uint32_t vcol = tid - row * vec_inter;
  const uint64_t row_base = static_cast<uint64_t>(row) * (2u * vec_inter);
  const uint4 gv = gate_up_vec[row_base + vcol];
  const uint4 uv = gate_up_vec[row_base + vec_inter + vcol];
  uint4 ov;
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf = __bfloat1622float2(g2[i]);
    const float2 uf = __bfloat1622float2(u2[i]);
    const float gx = fminf(gf.x, limit);
    const float gy = fminf(gf.y, limit);
    const float ux = fminf(fmaxf(uf.x, -limit), limit);
    const float uy = fminf(fmaxf(uf.y, -limit), limit);
    const float y0 = ((gx <= -88.0f) ? 0.0f : (gx / (1.0f + expf(-gx)))) * ux;
    const float y1 = ((gy <= -88.0f) ? 0.0f : (gy / (1.0f + expf(-gy)))) * uy;
    o2[i] = __floats2bfloat162_rn(y0, y1);
  }
  out_vec[tid] = ov;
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
//    - Writes directly to `[rows, num_heads, 512]` BF16 with L2-retaining 128-bit stores
//      (0 transpose; keeps output warm in L2 for immediate `_v_up_proj` consumption).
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
  uint4 smStagedHalf[2][16][41];         // 20,992 B (2-stage 16-key non-draining cp.async ring)
  uint4 smP[32][4];                      //  2,048 B
  float smMax[32][4];                    //    512 B
  float smSum[32][4];                    //    512 B
  uint32_t smChunkMask[kMlaMaxChunks];   //    512 B
  uint16_t smActiveChunks[kMlaMaxChunks];//    256 B
  int32_t smSlotsHalf[2][16];            //    128 B
  int32_t smNumActive;                   //      4 B (+ 12 B 16B-struct tail padding)
};  // Total = 98,704 B (96.39 KiB <= 99.0 KiB SM121 max dynamic SMEM)
static_assert(sizeof(SinkMla32hSmem) == 98704, "SinkMla32hSmem SMEM budget changed");

struct SinkMla16hSmem {
  uint4 smQ[16][72];                     // 18,432 B
  uint4 smK_nope[32][64];                // 32,768 B
  uint4 smK_rope[32][8];                 //  4,096 B
  uint4 smStagedHalf[2][16][41];         // 20,992 B (2-stage 16-key non-draining cp.async ring)
  float4 smQktHalf[4][32];               //  2,048 B
  uint4 smP[16][4];                      //  1,024 B
  float smMax[16][4];                    //    256 B
  float smSum[16][4];                    //    256 B
  uint32_t smChunkMask[kMlaMaxChunks];   //    512 B
  uint16_t smActiveChunks[kMlaMaxChunks];//    256 B
  int32_t smSlotsHalf[2][16];            //    128 B
  int32_t smNumActive;                   //      4 B (+ 12 B 16B-struct tail padding)
};  // Total = 80,784 B (78.89 KiB <= 99.0 KiB SM121 max dynamic SMEM)
static_assert(sizeof(SinkMla16hSmem) == 80784, "SinkMla16hSmem SMEM budget changed");

__device__ __forceinline__ int32_t translate_logical_kv_row_hy41(
    int32_t log_idx,
    const int32_t* __restrict__ req_bt_row,
    int32_t max_blocks,
    int32_t block_size,
    int32_t block_stride_rows,
    int64_t num_kv_rows) {
  if (log_idx < 0 || req_bt_row == nullptr) {
    return -1;
  }
  const int32_t blk_idx = (block_size == 64) ? (log_idx >> 6) : (log_idx / block_size);
  const int32_t blk_off =
      (block_size == 64) ? (log_idx & 63) : (log_idx - blk_idx * block_size);
  if (blk_idx >= max_blocks) {
    return -1;
  }
  const int32_t phys_blk = __ldg(req_bt_row + blk_idx);
  if (phys_blk < 0) {
    return -1;
  }
  const int64_t phys_row =
      static_cast<int64_t>(phys_blk) * static_cast<int64_t>(block_stride_rows) +
      static_cast<int64_t>(blk_off);
  if (phys_row < 0 || phys_row >= num_kv_rows || phys_row > INT32_MAX) {
    return -1;
  }
  return static_cast<int32_t>(phys_row);
}

template <bool kLogical>
__global__ void __launch_bounds__(256, 1) sink_mla_extend_bf16_32h_kernel_impl(
    const __nv_bfloat16* __restrict__ q_ptr,      // [rows, 32, 576]
    const uint8_t* __restrict__ kv_ptr,           // [num_pages, >= 64 * 656] or [num_kv_rows, >= 656]
    const int32_t* __restrict__ indices_ptr,      // [rows, capacity] (physical or logical)
    const int32_t* __restrict__ req_ids_ptr,      // optional [rows] when kLogical
    const int32_t* __restrict__ block_table_ptr,  // optional [num_bt_reqs, max_blocks] when kLogical
    const float* __restrict__ sinks_ptr,          // [32] or nullptr
    __nv_bfloat16* __restrict__ out_ptr,          // [rows, 32, 512] contiguous
    int64_t rows,
    int64_t num_pages,
    int64_t page_stride_bytes,
    int64_t q_stride_row,
    int64_t q_stride_h,
    int64_t idx_stride_row,
    int64_t req_stride0,
    int64_t bt_stride0,
    int32_t num_bt_reqs,
    int32_t max_blocks,
    int32_t block_size,
    int32_t block_stride_rows,
    int capacity,
    float scale_log2) {
  constexpr int kBI = 32;
  constexpr int kHalfBI = 16;
  constexpr int kSegsPerRec = 41;
  constexpr int kHalfCopies = kHalfBI * kSegsPerRec;  // 656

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
  const int32_t* req_bt_row = nullptr;
  if constexpr (kLogical) {
    const int32_t req_id = req_ids_ptr[row * req_stride0];
    if (req_id >= 0 && req_id < num_bt_reqs) {
      req_bt_row = block_table_ptr + static_cast<int64_t>(req_id) * bt_stride0;
    }
  }
  auto load_slot_32h = [&](int pos) -> int32_t {
    if (pos >= capacity) {
      return -1;
    }
    const int32_t raw = row_idx[pos];
    if constexpr (kLogical) {
      return translate_logical_kv_row_hy41(
          raw, req_bt_row, max_blocks, block_size, block_stride_rows, num_pages);
    } else {
      return raw;
    }
  };
  auto slot_valid_32h = [&](int32_t sl) -> bool {
    if constexpr (kLogical) {
      return sl >= 0 && static_cast<int64_t>(sl) < num_pages;
    } else {
      return sl >= 0 && (sl >> 6) < num_pages;
    }
  };
  const int num_chunks = (capacity + kBI - 1) / kBI;

  for (int c = warp_id; c < num_chunks; c += 8) {
    const int pos = (c << 5) + lane;
    const int32_t sl = load_slot_32h(pos);
    const uint32_t mask = __ballot_sync(0xffffffffu, slot_valid_32h(sl));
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

  auto stage_kv_half = [&](int buf, const int32_t* slots16) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int e = k * 256 + tx;
      if (e < kHalfCopies) {
        const int ri = e / kSegsPerRec;
        const int si = e - ri * kSegsPerRec;
        const int32_t sl = slots16[ri];
        const uint32_t dst_s =
            static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smStagedHalf[buf][ri][si]));
        if constexpr (kLogical) {
          if (sl >= 0 && static_cast<int64_t>(sl) < num_pages) {
            const uint8_t* gsrc =
                kv_ptr + static_cast<int64_t>(sl) * page_stride_bytes + si * 16;
            cp_async_16b_pred(dst_s, gsrc, 16);
          } else {
            cp_async_16b_pred(dst_s, kv_ptr, 0);
          }
        } else {
          if (sl >= 0 && (sl >> 6) < num_pages) {
            const uint8_t* gsrc = kv_ptr + static_cast<int64_t>(sl >> 6) * page_stride_bytes +
                                  static_cast<int64_t>(sl & 63) * 656 + si * 16;
            cp_async_16b_pred(dst_s, gsrc, 16);
          } else {
            cp_async_16b_pred(dst_s, kv_ptr, 0);
          }
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  auto dequant_kv_half = [&](int buf, int row_base, uint32_t mask32) {
    const int src_row = tx >> 4;
    const int key_row = row_base + src_row;
    const int sub = tx & 15;
    const bool valid = ((mask32 >> key_row) & 1u) != 0u;
    const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
      const float4 sc4 = *reinterpret_cast<const float4*>(&sm.smStagedHalf[buf][src_row][32]);
      const uint2* fp8_base = reinterpret_cast<const uint2*>(&sm.smStagedHalf[buf][src_row][0]);
      sm.smK_nope[key_row][(0 + sub) ^ (key_row & 7)] =
          dequant_fp8x8_to_bf16_u4(fp8_base[0 + sub], sc4.x);
      sm.smK_nope[key_row][(16 + sub) ^ (key_row & 7)] =
          dequant_fp8x8_to_bf16_u4(fp8_base[16 + sub], sc4.y);
      sm.smK_nope[key_row][(32 + sub) ^ (key_row & 7)] =
          dequant_fp8x8_to_bf16_u4(fp8_base[32 + sub], sc4.z);
      sm.smK_nope[key_row][(48 + sub) ^ (key_row & 7)] =
          dequant_fp8x8_to_bf16_u4(fp8_base[48 + sub], sc4.w);
      if (sub < 8) {
        sm.smK_rope[key_row][sub ^ (key_row & 7)] = sm.smStagedHalf[buf][src_row][33 + sub];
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
  };

  const int num_active = sm.smNumActive;
  if (num_active > 0) {
    if (tx < 32) {
      const int c0 = static_cast<int>(sm.smActiveChunks[0]);
      const int pos = (c0 << 5) + tx;
      sm.smSlotsHalf[tx >> 4][tx & 15] = load_slot_32h(pos);
    }
    __syncthreads();

    stage_kv_half(0, sm.smSlotsHalf[0]);
    stage_kv_half(1, sm.smSlotsHalf[1]);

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
      const bool has_next = (ai + 1 < num_active);
      const bool lo16_active = (cur_mask32 & 0xFFFFu) != 0u;
      const bool hi16_active = (cur_mask32 >> 16) != 0u;

      // Stage 0 (keys 0..15) ready while Stage 1 (keys 16..31) continues streaming over LPDDR5X
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      __syncthreads();

      if (has_next && tx < 32) {
        const int nxt_c = static_cast<int>(sm.smActiveChunks[ai + 1]);
        const int pos = (nxt_c << 5) + tx;
        sm.smSlotsHalf[tx >> 4][tx & 15] = load_slot_32h(pos);
      }

      if (lo16_active) {
        dequant_kv_half(0, 0, cur_mask32);
      }
      __syncthreads();

      if (has_next) {
        stage_kv_half(0, sm.smSlotsHalf[0]);
      }

      // Stage 1 (keys 16..31) ready while next chunk's Stage 0 continues streaming over LPDDR5X
      if (has_next) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncthreads();

      if (hi16_active) {
        dequant_kv_half(1, 16, cur_mask32);
      }
      __syncthreads();

      if (has_next) {
        stage_kv_half(1, sm.smSlotsHalf[1]);
      }

      float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
      if ((cur_mask32 & (0xFFu << (n_warp * 8))) != 0u) {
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

      const int ki_start = lo16_active ? 0 : 1;
      const int k_steps_pv = hi16_active ? 2 : 1;
      for (int ki = ki_start; ki < k_steps_pv; ++ki) {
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
    uint4* dst_vec = reinterpret_cast<uint4*>(out_ptr + (row * 32 + h) * 512);
    dst_vec[lane] = sm.smK_nope[h][lane];
    dst_vec[32 + lane] = sm.smK_nope[h][32 + lane];
  }
}

template <bool kLogical>
__global__ void __launch_bounds__(256, 1) sink_mla_extend_bf16_16h_kernel_impl(
    const __nv_bfloat16* __restrict__ q_ptr,      // [rows, 16, 576]
    const uint8_t* __restrict__ kv_ptr,           // [num_pages, >= 64 * 656] or [num_kv_rows, >= 656]
    const int32_t* __restrict__ indices_ptr,      // [rows, capacity] (physical or logical)
    const int32_t* __restrict__ req_ids_ptr,      // optional [rows] when kLogical
    const int32_t* __restrict__ block_table_ptr,  // optional [num_bt_reqs, max_blocks] when kLogical
    const float* __restrict__ sinks_ptr,          // [16] or nullptr
    __nv_bfloat16* __restrict__ out_ptr,          // [rows, 16, 512] contiguous
    int64_t rows,
    int64_t num_pages,
    int64_t page_stride_bytes,
    int64_t q_stride_row,
    int64_t q_stride_h,
    int64_t idx_stride_row,
    int64_t req_stride0,
    int64_t bt_stride0,
    int32_t num_bt_reqs,
    int32_t max_blocks,
    int32_t block_size,
    int32_t block_stride_rows,
    int capacity,
    float scale_log2) {
  constexpr int kBI = 32;
  constexpr int kHalfBI = 16;
  constexpr int kSegsPerRec = 41;
  constexpr int kHalfCopies = kHalfBI * kSegsPerRec;  // 656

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
  const int32_t* req_bt_row = nullptr;
  if constexpr (kLogical) {
    const int32_t req_id = req_ids_ptr[row * req_stride0];
    if (req_id >= 0 && req_id < num_bt_reqs) {
      req_bt_row = block_table_ptr + static_cast<int64_t>(req_id) * bt_stride0;
    }
  }
  auto load_slot_16h = [&](int pos) -> int32_t {
    if (pos >= capacity) {
      return -1;
    }
    const int32_t raw = row_idx[pos];
    if constexpr (kLogical) {
      return translate_logical_kv_row_hy41(
          raw, req_bt_row, max_blocks, block_size, block_stride_rows, num_pages);
    } else {
      return raw;
    }
  };
  auto slot_valid_16h = [&](int32_t sl) -> bool {
    if constexpr (kLogical) {
      return sl >= 0 && static_cast<int64_t>(sl) < num_pages;
    } else {
      return sl >= 0 && (sl >> 6) < num_pages;
    }
  };
  const int num_chunks = (capacity + kBI - 1) / kBI;

  for (int c = warp_id; c < num_chunks; c += 8) {
    const int pos = (c << 5) + lane;
    const int32_t sl = load_slot_16h(pos);
    const uint32_t mask = __ballot_sync(0xffffffffu, slot_valid_16h(sl));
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

  auto stage_kv_half = [&](int buf, const int32_t* slots16) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int e = k * 256 + tx;
      if (e < kHalfCopies) {
        const int ri = e / kSegsPerRec;
        const int si = e - ri * kSegsPerRec;
        const int32_t sl = slots16[ri];
        const uint32_t dst_s =
            static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smStagedHalf[buf][ri][si]));
        if constexpr (kLogical) {
          if (sl >= 0 && static_cast<int64_t>(sl) < num_pages) {
            const uint8_t* gsrc =
                kv_ptr + static_cast<int64_t>(sl) * page_stride_bytes + si * 16;
            cp_async_16b_pred(dst_s, gsrc, 16);
          } else {
            cp_async_16b_pred(dst_s, kv_ptr, 0);
          }
        } else {
          if (sl >= 0 && (sl >> 6) < num_pages) {
            const uint8_t* gsrc = kv_ptr + static_cast<int64_t>(sl >> 6) * page_stride_bytes +
                                  static_cast<int64_t>(sl & 63) * 656 + si * 16;
            cp_async_16b_pred(dst_s, gsrc, 16);
          } else {
            cp_async_16b_pred(dst_s, kv_ptr, 0);
          }
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  auto dequant_kv_half = [&](int buf, int row_base, uint32_t mask32) {
    const int src_row = tx >> 4;
    const int key_row = row_base + src_row;
    const int sub = tx & 15;
    const bool valid = ((mask32 >> key_row) & 1u) != 0u;
    const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
      const float4 sc4 = *reinterpret_cast<const float4*>(&sm.smStagedHalf[buf][src_row][32]);
      const uint2* fp8_base = reinterpret_cast<const uint2*>(&sm.smStagedHalf[buf][src_row][0]);
      sm.smK_nope[key_row][(0 + sub) ^ (key_row & 7)] =
          dequant_fp8x8_to_bf16_u4(fp8_base[0 + sub], sc4.x);
      sm.smK_nope[key_row][(16 + sub) ^ (key_row & 7)] =
          dequant_fp8x8_to_bf16_u4(fp8_base[16 + sub], sc4.y);
      sm.smK_nope[key_row][(32 + sub) ^ (key_row & 7)] =
          dequant_fp8x8_to_bf16_u4(fp8_base[32 + sub], sc4.z);
      sm.smK_nope[key_row][(48 + sub) ^ (key_row & 7)] =
          dequant_fp8x8_to_bf16_u4(fp8_base[48 + sub], sc4.w);
      if (sub < 8) {
        sm.smK_rope[key_row][sub ^ (key_row & 7)] = sm.smStagedHalf[buf][src_row][33 + sub];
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
  };

  const int num_active = sm.smNumActive;
  if (num_active > 0) {
    if (tx < 32) {
      const int c0 = static_cast<int>(sm.smActiveChunks[0]);
      const int pos = (c0 << 5) + tx;
      sm.smSlotsHalf[tx >> 4][tx & 15] = load_slot_16h(pos);
    }
    __syncthreads();

    stage_kv_half(0, sm.smSlotsHalf[0]);
    stage_kv_half(1, sm.smSlotsHalf[1]);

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
      const bool has_next = (ai + 1 < num_active);
      const bool lo16_active = (cur_mask32 & 0xFFFFu) != 0u;
      const bool hi16_active = (cur_mask32 >> 16) != 0u;

      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      __syncthreads();

      if (has_next && tx < 32) {
        const int nxt_c = static_cast<int>(sm.smActiveChunks[ai + 1]);
        const int pos = (nxt_c << 5) + tx;
        sm.smSlotsHalf[tx >> 4][tx & 15] = load_slot_16h(pos);
      }

      if (lo16_active) {
        dequant_kv_half(0, 0, cur_mask32);
      }
      __syncthreads();

      if (has_next) {
        stage_kv_half(0, sm.smSlotsHalf[0]);
      }

      if (has_next) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncthreads();

      if (hi16_active) {
        dequant_kv_half(1, 16, cur_mask32);
      }
      __syncthreads();

      if (has_next) {
        stage_kv_half(1, sm.smSlotsHalf[1]);
      }

      float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
      const bool subtile_active = (cur_mask32 & (0xFFu << (n_warp * 8))) != 0u;
      if (subtile_active) {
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
      } else if (k_half == 1) {
        sm.smQktHalf[n_warp][lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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

      const int ki_start = lo16_active ? 0 : 1;
      const int k_steps_pv = hi16_active ? 2 : 1;
      for (int ki = ki_start; ki < k_steps_pv; ++ki) {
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
    uint4* dst_vec = reinterpret_cast<uint4*>(out_ptr + (row * 16 + h) * 512);
    dst_vec[lane] = sm.smK_nope[h][lane];
    dst_vec[32 + lane] = sm.smK_nope[h][32 + lane];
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

__device__ __forceinline__ void roce_st_relaxed_sys_pack(void* dst, RocePack p) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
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
    const uint8_t* ctrl,
    bool exp_backoff = false) {
  unsigned long long start = 0ull, limit = 0ull;
  for (uint32_t polls = 1u;; ++polls) {
    uint32_t seen;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(p) : "memory");
    if (seen == expected) {
      return 0u;
    }
    if (polls > 256u) {
      if (exp_backoff) {
        const uint32_t shift = (polls - 256u) >> 7;
        const uint32_t sleep_ns = (shift >= 4u) ? 1024u : (64u << shift);
        __nanosleep(sleep_ns);
      } else {
        __nanosleep(64u);
      }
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
    if (polls > 256u) {
      __nanosleep(64u);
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
    int single_lane_max_bytes,
    bool exp_backoff = false) {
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
        const uint32_t waited = hy41_roce_wait_until_eq_acquire_sys(flag, seq, ctrl, exp_backoff);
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

  // 1. Stage local input into pinned send slot (system scope avoids GPU L2 dirty snoop during NIC DMA)
  for (int32_t pack = bx * 384 + tx; pack < size_packs; pack += grid_x * 384) {
    const int64_t off = static_cast<int64_t>(pack) * 16;
    roce_st_relaxed_sys_pack(send_slot + off, roce_ld_global_pack(inp_bytes + off));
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
      single_lane_max_bytes,
      /*exp_backoff=*/true);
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

// Split-phase RoCE AllReduce + RMSNorm for large Prefill payloads (>528 KiB):
// releases all 48 SMs during dual-rail ConnectX-7 RDMA DMA so 63 idle CTAs do
// not spin-poll C2C coherency fabric while NICs transfer 50+ MB.
__global__ void __launch_bounds__(256, 4) roce_split_stage_bf16_kernel(
    const uint8_t* __restrict__ inp_bytes,
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t num_rows,
    int32_t send_off,
    int32_t ctrl_off,
    int32_t slot_bytes,
    int32_t stage_index,
    int32_t rung_index,
    int32_t grid_x,
    int32_t single_lane_max_bytes) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
  const uint32_t seq = epoch + 1u;
  const int64_t slot = static_cast<int64_t>(seq & 1u);
  uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
  uint8_t* send_slot = region + send_off + slot * static_cast<int64_t>(slot_bytes);

  const int32_t size_packs = num_rows * 384;
  const uint32_t nbytes = static_cast<uint32_t>(size_packs) * 16u;
  for (int32_t pack = bx * 256 + tx; pack < size_packs; pack += grid_x * 256) {
    const int64_t off = static_cast<int64_t>(pack) * 16;
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(inp_bytes + off));
    RocePack rp;
    rp.w[0] = v.x;
    rp.w[1] = v.y;
    rp.w[2] = v.z;
    rp.w[3] = v.w;
    roce_st_relaxed_sys_pack(send_slot + off, rp);
  }
  __syncthreads();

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
}

__global__ void __launch_bounds__(32, 1) roce_split_wait_kernel(
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t num_rows,
    int32_t flag_off,
    int32_t ctrl_off,
    int32_t rung_index,
    int32_t arrival_index,
    int32_t world_size,
    int32_t rank,
    int32_t slots,
    int32_t flag_stride,
    int32_t hca_count,
    int32_t neighbor_lanes,
    int32_t ring4,
    int32_t single_lane_max_bytes) {
  const int tx = static_cast<int>(threadIdx.x);
  const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
  const uint32_t seq = epoch + 1u;
  const uint32_t nbytes = static_cast<uint32_t>(num_rows * 384) * 16u;
  uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
  uint8_t* ctrl = region + ctrl_off;
  const uint8_t* flags = region + flag_off;

  hy41_roce_wait_peers(
      0,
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
      single_lane_max_bytes,
      /*exp_backoff=*/true);
  __syncwarp();
  if (tx == 0) {
    roce_st_release_gpu_u32(&counters[arrival_index], seq);
  }
}

__global__ void __launch_bounds__(384, 3) roce_split_reduce_rmsnorm_bf16_kernel(
    const uint8_t* __restrict__ inp_bytes,
    const uint8_t* __restrict__ res_bytes,
    const uint8_t* __restrict__ weight_bytes,
    uint8_t* __restrict__ norm_out_bytes,
    uint8_t* __restrict__ res_out_bytes,
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t num_rows,
    int32_t recv_off,
    int32_t slot_bytes,
    int32_t tail_index,
    int32_t grid_x,
    int32_t world_size,
    int32_t rank,
    int32_t slots,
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
  const uint8_t* region = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(region_base));
  const uint8_t* recv_base = region + recv_off;

  const RocePack wp = roce_ld_global_pack(weight_bytes + tx * 16);
  float w0, w1, w2, w3, w4, w5, w6, w7;
  roce_unpack_bf16x2(wp.w[0], w0, w1);
  roce_unpack_bf16x2(wp.w[1], w2, w3);
  roce_unpack_bf16x2(wp.w[2], w4, w5);
  roce_unpack_bf16x2(wp.w[3], w6, w7);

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

template <typename LogitT, typename IdxT, bool kCoherentLoad = false>
__device__ __forceinline__ void topk16_sigmoid_bias_512_row_device(
    const LogitT* __restrict__ logits_ptr,
    const float* __restrict__ bias_ptr,
    const uint8_t* __restrict__ pad_ptr,
    float* __restrict__ weights_out,
    IdxT* __restrict__ ids_out,
    int64_t row,
    int64_t logits_row_stride,
    bool renormalize,
    float routed_scaling_factor,
    int lane) {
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
      const float4 v0 = kCoherentLoad
                            ? __ldcg(reinterpret_cast<const float4*>(row_logits + b0))
                            : *reinterpret_cast<const float4*>(row_logits + b0);
      const float4 v1 = kCoherentLoad
                            ? __ldcg(reinterpret_cast<const float4*>(row_logits + b1))
                            : *reinterpret_cast<const float4*>(row_logits + b1);
      const float4 v2 = kCoherentLoad
                            ? __ldcg(reinterpret_cast<const float4*>(row_logits + b2))
                            : *reinterpret_cast<const float4*>(row_logits + b2);
      const float4 v3 = kCoherentLoad
                            ? __ldcg(reinterpret_cast<const float4*>(row_logits + b3))
                            : *reinterpret_cast<const float4*>(row_logits + b3);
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
  topk16_sigmoid_bias_512_row_device<LogitT, IdxT, false>(
      logits_ptr,
      bias_ptr,
      pad_ptr,
      weights_out,
      ids_out,
      row,
      logits_row_stride,
      renormalize,
      routed_scaling_factor,
      lane);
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
// 11. Single-Pass Register-Resident 4-Stream iHC Boundary (`H=3072, hc=4`)
// =============================================================================

__device__ __forceinline__ uint4 ihc_fold_stream_u4(
    uint4 res_u4,
    uint4 x_u4,
    float pg) {
  uint4 out_u4;
  const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&res_u4);
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_u4);
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 rf = __bfloat1622float2(r2[i]);
    const float2 xf = __bfloat1622float2(x2[i]);
    o2[i] = __floats2bfloat162_rn(fmaf(pg, xf.x, rf.x), fmaf(pg, xf.y, rf.y));
  }
  return out_u4;
}

__device__ __forceinline__ void ihc_accum_stream_dot8(
    uint4 ru,
    const float* __restrict__ w_base,
    int col,
    float& sq,
    float& m0,
    float& m1,
    float& m2,
    float& m3,
    float& m4,
    float& m5,
    float& m6,
    float& m7) {
  const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&ru);
  const float2 rf0 = __bfloat1622float2(r2[0]);
  const float2 rf1 = __bfloat1622float2(r2[1]);
  const float2 rf2 = __bfloat1622float2(r2[2]);
  const float2 rf3 = __bfloat1622float2(r2[3]);

  sq += ((rf0.x * rf0.x + rf0.y * rf0.y) + (rf1.x * rf1.x + rf1.y * rf1.y)) +
        ((rf2.x * rf2.x + rf2.y * rf2.y) + (rf3.x * rf3.x + rf3.y * rf3.y));

  auto dot_row = [&](int row_idx) -> float {
    const float* wp = w_base + row_idx * 12288 + col;
    const float4 wlo = *reinterpret_cast<const float4*>(wp);
    const float4 whi = *reinterpret_cast<const float4*>(wp + 4);
    return ((rf0.x * wlo.x + rf0.y * wlo.y) + (rf1.x * wlo.z + rf1.y * wlo.w)) +
           ((rf2.x * whi.x + rf2.y * whi.y) + (rf3.x * whi.z + rf3.y * whi.w));
  };

  m0 += dot_row(0);
  m1 += dot_row(1);
  m2 += dot_row(2);
  m3 += dot_row(3);
  m4 += dot_row(4);
  m5 += dot_row(5);
  m6 += dot_row(6);
  m7 += dot_row(7);
}

__device__ __forceinline__ uint2 pack_bf16_out_u4_to_fp8_u2_hy41(
    const float2& b01,
    const float2& b23,
    const float2& b45,
    const float2& b67,
    float inv_scale) {
  uint2 out_u2;
  uint16_t* p16 = reinterpret_cast<uint16_t*>(&out_u2);
  p16[0] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(b01.x * inv_scale, b01.y * inv_scale), __NV_SATFINITE, __NV_E4M3));
  p16[1] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(b23.x * inv_scale, b23.y * inv_scale), __NV_SATFINITE, __NV_E4M3));
  p16[2] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(b45.x * inv_scale, b45.y * inv_scale), __NV_SATFINITE, __NV_E4M3));
  p16[3] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(b67.x * inv_scale, b67.y * inv_scale), __NV_SATFINITE, __NV_E4M3));
  return out_u2;
}

template <bool kEmitFp8 = false>
__global__ __launch_bounds__(384, 2) void ihc_boundary_h3072_hc4_bf16_kernel(
    const uint4* __restrict__ res_in_vec,     // [T, 4 * 384] uint4
    const uint4* __restrict__ x_in_vec,       // optional [T, 384] uint4 or nullptr
    const float* __restrict__ post_in_ptr,    // optional [T, 4] float or nullptr
    const float* __restrict__ weight_ptr,     // [8, 12288] float
    const float* __restrict__ scale_ptr,      // [2] float
    const float* __restrict__ base_ptr,       // [8] float
    const uint4* __restrict__ norm_w_vec,     // optional [384] uint4 or nullptr
    uint4* __restrict__ res_out_vec,          // optional [T, 4 * 384] uint4 or nullptr
    uint4* __restrict__ hidden_out_vec,       // optional [T, 384] uint4 (may be nullptr when kEmitFp8)
    float* __restrict__ post_out_ptr,         // [T, 4] float
    uint2* __restrict__ out_fp8_vec8,         // optional [T, 384] uint2 when kEmitFp8
    float* __restrict__ scale_out_ptr,        // optional [T] float when kEmitFp8
    float magnitude,
    float hc_eps,
    float post_eps,
    float rms_eps,
    float variance_eps,
    bool round_before_norm) {
  __shared__ float smRed[12][10];
  __shared__ float smPre[4];
  __shared__ float smInvY;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const uint4* res_row = res_in_vec + row * (4 * 384);
  uint4 ru0 = res_row[0 * 384 + tx];
  uint4 ru1 = res_row[1 * 384 + tx];
  uint4 ru2 = res_row[2 * 384 + tx];
  uint4 ru3 = res_row[3 * 384 + tx];

  if (x_in_vec != nullptr && post_in_ptr != nullptr) {
    const uint4 xu = x_in_vec[row * 384 + tx];
    const float4 pg = *reinterpret_cast<const float4*>(post_in_ptr + row * 4);
    ru0 = ihc_fold_stream_u4(ru0, xu, pg.x);
    ru1 = ihc_fold_stream_u4(ru1, xu, pg.y);
    ru2 = ihc_fold_stream_u4(ru2, xu, pg.z);
    ru3 = ihc_fold_stream_u4(ru3, xu, pg.w);
    if (res_out_vec != nullptr) {
      uint4* dst_res = res_out_vec + row * (4 * 384);
      dst_res[0 * 384 + tx] = ru0;
      dst_res[1 * 384 + tx] = ru1;
      dst_res[2 * 384 + tx] = ru2;
      dst_res[3 * 384 + tx] = ru3;
    }
  }

  if (norm_w_vec == nullptr) {
    return;
  }

  const int col = tx * 8;
  float sq = 0.0f;
  float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
  float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;

  ihc_accum_stream_dot8(ru0, weight_ptr + 0 * 3072, col, sq, m0, m1, m2, m3, m4, m5, m6, m7);
  ihc_accum_stream_dot8(ru1, weight_ptr + 1 * 3072, col, sq, m0, m1, m2, m3, m4, m5, m6, m7);
  ihc_accum_stream_dot8(ru2, weight_ptr + 2 * 3072, col, sq, m0, m1, m2, m3, m4, m5, m6, m7);
  ihc_accum_stream_dot8(ru3, weight_ptr + 3 * 3072, col, sq, m0, m1, m2, m3, m4, m5, m6, m7);

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    m0 += __shfl_xor_sync(0xffffffffu, m0, mask);
    m1 += __shfl_xor_sync(0xffffffffu, m1, mask);
    m2 += __shfl_xor_sync(0xffffffffu, m2, mask);
    m3 += __shfl_xor_sync(0xffffffffu, m3, mask);
    m4 += __shfl_xor_sync(0xffffffffu, m4, mask);
    m5 += __shfl_xor_sync(0xffffffffu, m5, mask);
    m6 += __shfl_xor_sync(0xffffffffu, m6, mask);
    m7 += __shfl_xor_sync(0xffffffffu, m7, mask);
  }
  if (lane == 0) {
    smRed[warp_id][0] = sq;
    smRed[warp_id][1] = m0;
    smRed[warp_id][2] = m1;
    smRed[warp_id][3] = m2;
    smRed[warp_id][4] = m3;
    smRed[warp_id][5] = m4;
    smRed[warp_id][6] = m5;
    smRed[warp_id][7] = m6;
    smRed[warp_id][8] = m7;
  }
  __syncthreads();

  if (warp_id == 0) {
    float asq = (lane < 12) ? smRed[lane][0] : 0.0f;
    float am0 = (lane < 12) ? smRed[lane][1] : 0.0f;
    float am1 = (lane < 12) ? smRed[lane][2] : 0.0f;
    float am2 = (lane < 12) ? smRed[lane][3] : 0.0f;
    float am3 = (lane < 12) ? smRed[lane][4] : 0.0f;
    float am4 = (lane < 12) ? smRed[lane][5] : 0.0f;
    float am5 = (lane < 12) ? smRed[lane][6] : 0.0f;
    float am6 = (lane < 12) ? smRed[lane][7] : 0.0f;
    float am7 = (lane < 12) ? smRed[lane][8] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      asq += __shfl_xor_sync(0xffffffffu, asq, mask);
      am0 += __shfl_xor_sync(0xffffffffu, am0, mask);
      am1 += __shfl_xor_sync(0xffffffffu, am1, mask);
      am2 += __shfl_xor_sync(0xffffffffu, am2, mask);
      am3 += __shfl_xor_sync(0xffffffffu, am3, mask);
      am4 += __shfl_xor_sync(0xffffffffu, am4, mask);
      am5 += __shfl_xor_sync(0xffffffffu, am5, mask);
      am6 += __shfl_xor_sync(0xffffffffu, am6, mask);
      am7 += __shfl_xor_sync(0xffffffffu, am7, mask);
    }
    if (lane == 0) {
      const float inv_rms = rsqrtf(asq * (1.0f / 12288.0f) + rms_eps);
      const float s_pre = scale_ptr[0] * inv_rms;
      const float s_post = scale_ptr[1] * inv_rms;
      const float4 b_pre = *reinterpret_cast<const float4*>(base_ptr);
      const float4 b_post = *reinterpret_cast<const float4*>(base_ptr + 4);
      smPre[0] = exact_sigmoid(fmaf(am0, s_pre, b_pre.x)) + hc_eps;
      smPre[1] = exact_sigmoid(fmaf(am1, s_pre, b_pre.y)) + hc_eps;
      smPre[2] = exact_sigmoid(fmaf(am2, s_pre, b_pre.z)) + hc_eps;
      smPre[3] = exact_sigmoid(fmaf(am3, s_pre, b_pre.w)) + hc_eps;
      const float4 po = make_float4(
          fmaf(magnitude, exact_sigmoid(fmaf(am4, s_post, b_post.x)), post_eps),
          fmaf(magnitude, exact_sigmoid(fmaf(am5, s_post, b_post.y)), post_eps),
          fmaf(magnitude, exact_sigmoid(fmaf(am6, s_post, b_post.z)), post_eps),
          fmaf(magnitude, exact_sigmoid(fmaf(am7, s_post, b_post.w)), post_eps));
      *reinterpret_cast<float4*>(post_out_ptr + row * 4) = po;
    }
  }
  __syncthreads();

  const float p0 = smPre[0];
  const float p1 = smPre[1];
  const float p2 = smPre[2];
  const float p3 = smPre[3];

  const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&ru0);
  const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&ru1);
  const __nv_bfloat162* r2_2 = reinterpret_cast<const __nv_bfloat162*>(&ru2);
  const __nv_bfloat162* r3_2 = reinterpret_cast<const __nv_bfloat162*>(&ru3);

  auto mix_pair = [&](int idx) -> float2 {
    const float2 a = __bfloat1622float2(r0_2[idx]);
    const float2 b = __bfloat1622float2(r1_2[idx]);
    const float2 c = __bfloat1622float2(r2_2[idx]);
    const float2 d = __bfloat1622float2(r3_2[idx]);
    float yx = (p0 * a.x + p1 * b.x) + (p2 * c.x + p3 * d.x);
    float yy = (p0 * a.y + p1 * b.y) + (p2 * c.y + p3 * d.y);
    if (round_before_norm) {
      yx = bf16_round_to_f32(yx);
      yy = bf16_round_to_f32(yy);
    }
    return make_float2(yx, yy);
  };

  const float2 y01 = mix_pair(0);
  const float2 y23 = mix_pair(1);
  const float2 y45 = mix_pair(2);
  const float2 y67 = mix_pair(3);

  float ysq = ((y01.x * y01.x + y01.y * y01.y) + (y23.x * y23.x + y23.y * y23.y)) +
              ((y45.x * y45.x + y45.y * y45.y) + (y67.x * y67.x + y67.y * y67.y));
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    ysq += __shfl_xor_sync(0xffffffffu, ysq, mask);
  }
  if (lane == 0) {
    smRed[warp_id][0] = ysq;
  }
  __syncthreads();
  if (warp_id == 0) {
    float acc = (lane < 12) ? smRed[lane][0] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) {
      smInvY = rsqrtf(acc * (1.0f / 3072.0f) + variance_eps);
    }
  }
  __syncthreads();

  const float inv_y = smInvY;
  const uint4 nw_u4 = norm_w_vec[tx];
  const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u4);
  const float2 nwf0 = __bfloat1622float2(nw2[0]);
  const float2 nwf1 = __bfloat1622float2(nw2[1]);
  const float2 nwf2 = __bfloat1622float2(nw2[2]);
  const float2 nwf3 = __bfloat1622float2(nw2[3]);

  uint4 out_u4;
  __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
  out2[0] = __floats2bfloat162_rn((y01.x * inv_y) * nwf0.x, (y01.y * inv_y) * nwf0.y);
  out2[1] = __floats2bfloat162_rn((y23.x * inv_y) * nwf1.x, (y23.y * inv_y) * nwf1.y);
  out2[2] = __floats2bfloat162_rn((y45.x * inv_y) * nwf2.x, (y45.y * inv_y) * nwf2.y);
  out2[3] = __floats2bfloat162_rn((y67.x * inv_y) * nwf3.x, (y67.y * inv_y) * nwf3.y);
  if (hidden_out_vec != nullptr) {
    hidden_out_vec[row * 384 + tx] = out_u4;
  }
  if constexpr (kEmitFp8) {
    // Quantize strictly from BF16-rounded out2[0..3] for 0-ULP bit-identity with per_token_fp8_quant_bf16.
    const float2 b01 = __bfloat1622float2(out2[0]);
    const float2 b23 = __bfloat1622float2(out2[1]);
    const float2 b45 = __bfloat1622float2(out2[2]);
    const float2 b67 = __bfloat1622float2(out2[3]);
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(b01.x), fabsf(b01.y)), fmaxf(fabsf(b23.x), fabsf(b23.y))),
        fmaxf(fmaxf(fabsf(b45.x), fabsf(b45.y)), fmaxf(fabsf(b67.x), fabsf(b67.y))));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    if (lane == 0) {
      smRed[warp_id][0] = amax;
    }
    __syncthreads();
    if (warp_id == 0) {
      float rmax = (lane < 12) ? smRed[lane][0] : 0.0f;
#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, mask));
      }
      if (lane == 0) {
        const float scale = isfinite(rmax) ? fmaxf(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
        scale_out_ptr[row] = scale;
        smInvY = 1.0f / scale;
      }
    }
    __syncthreads();
    const float inv_s = smInvY;
    out_fp8_vec8[row * 384 + tx] =
        pack_bf16_out_u4_to_fp8_u2_hy41(b01, b23, b45, b67, inv_s);
  }
}

// =============================================================================
// 12. DFly2.1 TP-Local Sharded LogitCorrection + Top-2 Argmax (`16 B/req` wire)
// =============================================================================

__device__ __forceinline__ bool top2_better(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void top2_insert(
    float& v1,
    int32_t& i1,
    float& v2,
    int32_t& i2,
    float v,
    int32_t id) {
  const float sv = isnan(v) ? INFINITY : v;
  if (top2_better(sv, id, v1, i1)) {
    v2 = v1;
    i2 = i1;
    v1 = sv;
    i1 = id;
  } else if (top2_better(sv, id, v2, i2)) {
    v2 = sv;
    i2 = id;
  }
}

__global__ __launch_bounds__(256) void dfly_local_add_top2_bf16_kernel(
    const __nv_bfloat16* __restrict__ base_ptr,
    const __nv_bfloat16* __restrict__ delta_ptr,
    float* __restrict__ pack_out_ptr,  // [batch, 4] float32 (16B aligned)
    int64_t base_stride0,
    int64_t delta_stride0,
    float scale,
    int32_t vocab_start,
    int32_t valid_vocab) {
  __shared__ float smVal[8][2];
  __shared__ int32_t smIdx[8][2];

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const __nv_bfloat16* b_row = base_ptr + row * base_stride0;
  const __nv_bfloat16* d_row = delta_ptr + row * delta_stride0;

  float v1 = -INFINITY;
  float v2 = -INFINITY;
  int32_t i1 = 0x7fffffff;
  int32_t i2 = 0x7fffffff;

  const bool aligned16 =
      (((reinterpret_cast<uintptr_t>(b_row) | reinterpret_cast<uintptr_t>(d_row)) & 15u) == 0u);
  int32_t vec_end = 0;
  if (aligned16 && valid_vocab >= 8) {
    vec_end = valid_vocab & ~7;
    for (int32_t col = tx * 8; col < vec_end; col += 256 * 8) {
      const uint4 bv = *reinterpret_cast<const uint4*>(b_row + col);
      const uint4 dv = *reinterpret_cast<const uint4*>(d_row + col);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
      const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 bf = __bfloat1622float2(b2[k]);
        const float2 df = __bfloat1622float2(d2[k]);
        float s0 = bf16_round_to_f32(bf.x + df.x);
        float s1 = bf16_round_to_f32(bf.y + df.y);
        if (scale != 1.0f) {
          s0 *= scale;
          s1 *= scale;
        }
        top2_insert(v1, i1, v2, i2, s0, vocab_start + col + 2 * k);
        top2_insert(v1, i1, v2, i2, s1, vocab_start + col + 2 * k + 1);
      }
    }
  }
  for (int32_t col = vec_end + tx; col < valid_vocab; col += 256) {
    float s = bf16_round_to_f32(__bfloat162float(b_row[col]) + __bfloat162float(d_row[col]));
    if (scale != 1.0f) {
      s *= scale;
    }
    top2_insert(v1, i1, v2, i2, s, vocab_start + col);
  }

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, v1, mask);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, mask);
    const float ov2 = __shfl_xor_sync(0xffffffffu, v2, mask);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, mask);
    top2_insert(v1, i1, v2, i2, ov1, oi1);
    top2_insert(v1, i1, v2, i2, ov2, oi2);
  }

  if (lane == 0) {
    smVal[warp_id][0] = v1;
    smVal[warp_id][1] = v2;
    smIdx[warp_id][0] = i1;
    smIdx[warp_id][1] = i2;
  }
  __syncthreads();

  if (tx == 0) {
    float fv1 = -INFINITY, fv2 = -INFINITY;
    int32_t fi1 = 0x7fffffff, fi2 = 0x7fffffff;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (smIdx[w][0] < 0x7fffffff) {
        top2_insert(fv1, fi1, fv2, fi2, smVal[w][0], smIdx[w][0]);
      }
      if (smIdx[w][1] < 0x7fffffff) {
        top2_insert(fv1, fi1, fv2, fi2, smVal[w][1], smIdx[w][1]);
      }
    }
    *reinterpret_cast<float4*>(pack_out_ptr + row * 4) =
        make_float4(fv1, __int_as_float(fi1), fv2, __int_as_float(fi2));
  }
}

__global__ __launch_bounds__(64) void dfly_combine_top2_pack_kernel(
    const float* __restrict__ gathered_ptr,  // [batch, 4 * tp_size]
    const uint8_t* __restrict__ active_ptr,  // [batch] bool
    int64_t* __restrict__ previous_out,      // [batch] int64
    int64_t* __restrict__ draft_tokens_out,  // [max_reqs, num_steps] int64
    int64_t* __restrict__ top2_id_out,       // optional [max_reqs, num_steps] int64
    float* __restrict__ top2_margin_out,     // optional [max_reqs, num_steps] float32
    int64_t batch,
    int64_t gathered_stride0,
    int64_t draft_stride0,
    int64_t top2_stride0,
    int32_t tp_size,
    int32_t step) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch) {
    return;
  }
  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;
  const float* row_g = gathered_ptr + row * gathered_stride0;
  for (int r = 0; r < tp_size; ++r) {
    const float va = row_g[r * 4 + 0];
    const int32_t ia = __float_as_int(row_g[r * 4 + 1]);
    const float vb = row_g[r * 4 + 2];
    const int32_t ib = __float_as_int(row_g[r * 4 + 3]);
    if (ia >= 0 && ia < 0x7fffffff) {
      top2_insert(v1, i1, v2, i2, va, ia);
    }
    if (ib >= 0 && ib < 0x7fffffff) {
      top2_insert(v1, i1, v2, i2, vb, ib);
    }
  }
  const bool has_win1 = (i1 >= 0) && (i1 < 0x7fffffff) && isfinite(v1);
  const int64_t win1 = has_win1 ? static_cast<int64_t>(i1) : 0LL;
  const bool is_act = (active_ptr[row] != 0) && has_win1;
  previous_out[row] = win1;
  draft_tokens_out[row * draft_stride0 + step] = is_act ? win1 : -1LL;
  if (top2_id_out != nullptr) {
    const int64_t win2 =
        ((i2 >= 0) && (i2 < 0x7fffffff) && isfinite(v2)) ? static_cast<int64_t>(i2) : win1;
    top2_id_out[row * top2_stride0 + step] = is_act ? win2 : -1LL;
  }
  if (top2_margin_out != nullptr) {
    const float margin = (isfinite(v1) && isfinite(v2)) ? (v1 - v2) : 1e9f;
    top2_margin_out[row * top2_stride0 + step] = is_act ? margin : -1e9f;
  }
}

__device__ __forceinline__ bool top_better_hy41(
    float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || ((va == vb) && (ia < ib));
}

__global__ __launch_bounds__(64) void dfly_extract_alt1_top2_pack_kernel(
    const float* __restrict__ gathered_ptr,    // [batch, 4 * tp_size]
    const uint8_t* __restrict__ active_ptr,    // [batch] bool
    int64_t* __restrict__ alt1_id_out,         // [>=batch] int64
    float* __restrict__ alt1_margin_out,       // [>=batch] float32
    int64_t* __restrict__ alt1_top2_id_out,    // optional [>=batch] int64 (a1_alt)
    int64_t batch,
    int64_t gathered_stride0,
    int32_t tp_size) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch) {
    return;
  }
  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;
  const float* row_g = gathered_ptr + row * gathered_stride0;
  for (int r = 0; r < tp_size; ++r) {
    const float va = row_g[r * 4 + 0];
    const int32_t ia = __float_as_int(row_g[r * 4 + 1]);
    const float vb = row_g[r * 4 + 2];
    const int32_t ib = __float_as_int(row_g[r * 4 + 3]);
    if (ia >= 0 && ia < 0x7fffffff) {
      top2_insert(v1, i1, v2, i2, va, ia);
    }
    if (ib >= 0 && ib < 0x7fffffff) {
      top2_insert(v1, i1, v2, i2, vb, ib);
    }
  }
  const bool has_win1 = (i1 >= 0) && (i1 < 0x7fffffff) && isfinite(v1);
  const bool is_act = (active_ptr[row] != 0) && has_win1;
  alt1_id_out[row] = is_act ? static_cast<int64_t>(i1) : -1LL;
  const float margin = (isfinite(v1) && isfinite(v2)) ? (v1 - v2) : 1e9f;
  alt1_margin_out[row] = is_act ? margin : -1e9f;
  if (alt1_top2_id_out != nullptr) {
    const bool has_win2 =
        (i2 >= 0) && (i2 < 0x7fffffff) && isfinite(v2) && (i2 != i1);
    alt1_top2_id_out[row] = (is_act && has_win2) ? static_cast<int64_t>(i2) : -1LL;
  }
}

__global__ __launch_bounds__(32) void dfly_combine_top8_bush_step0_pack_kernel(
    const float* __restrict__ gathered_ptr,  // [batch, 16 * tp_size]
    const uint8_t* __restrict__ active_ptr,  // [batch] bool
    int64_t* __restrict__ previous_out,      // [batch] int64
    int64_t* __restrict__ draft_tokens_out,  // [max_reqs, num_steps] int64
    int64_t* __restrict__ top2_id_out,       // [max_reqs, num_steps] int64
    float* __restrict__ top2_margin_out,     // [max_reqs, num_steps] float32
    int64_t* __restrict__ top3_id_out,       // [max_reqs] int64
    float* __restrict__ top3_margin_out,     // [max_reqs] float32
    int64_t gathered_stride0,
    int64_t draft_stride0,
    int64_t top2_stride0,
    int32_t tp_size,
    int32_t step) {
  __shared__ float smTopV[3];
  __shared__ int32_t smTopI[3];

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const float* row_g = gathered_ptr + row * gathered_stride0;
  const int total_cands = 8 * tp_size;

  float cand_v = -INFINITY;
  int32_t cand_i = 0x7fffffff;
  for (int idx = lane; idx < total_cands; idx += 32) {
    const float v = row_g[2 * idx + 0];
    const int32_t id = __float_as_int(row_g[2 * idx + 1]);
    if (id >= 0 && id < 0x7fffffff && isfinite(v) && top_better_hy41(v, id, cand_v, cand_i)) {
      cand_v = v;
      cand_i = id;
    }
  }

#pragma unroll
  for (int k = 0; k < 3; ++k) {
    float bv = cand_v;
    int32_t bi = cand_i;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
      if (top_better_hy41(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      smTopV[k] = bv;
      smTopI[k] = bi;
    }
    __syncwarp();
    if (k < 2 && bi < 0x7fffffff && cand_i == bi) {
      cand_v = -INFINITY;
      cand_i = 0x7fffffff;
      for (int idx = lane; idx < total_cands; idx += 32) {
        const float v = row_g[2 * idx + 0];
        const int32_t id = __float_as_int(row_g[2 * idx + 1]);
        bool already = false;
        for (int p = 0; p <= k; ++p) {
          already = already || (id == smTopI[p]);
        }
        if (!already && id >= 0 && id < 0x7fffffff && isfinite(v) &&
            top_better_hy41(v, id, cand_v, cand_i)) {
          cand_v = v;
          cand_i = id;
        }
      }
    }
    __syncwarp();
  }

  if (lane == 0) {
    const int32_t id0 = smTopI[0];
    const int32_t id1 = smTopI[1];
    const int32_t id2 = smTopI[2];
    const float z0 = smTopV[0];
    const float z1 = smTopV[1];
    const float z2 = smTopV[2];
    const bool has_win1 = (id0 >= 0) && (id0 < 0x7fffffff) && isfinite(z0);
    const bool has_win2 = (id1 >= 0) && (id1 < 0x7fffffff) && isfinite(z1);
    const bool has_win3 = (id2 >= 0) && (id2 < 0x7fffffff) && isfinite(z2);
    const int64_t win1 = has_win1 ? static_cast<int64_t>(id0) : 0LL;
    const int64_t win2 = has_win2 ? static_cast<int64_t>(id1) : win1;
    const int64_t win3 = has_win3 ? static_cast<int64_t>(id2) : -1LL;
    const bool is_act = (active_ptr[row] != 0) && has_win1;
    previous_out[row] = win1;
    draft_tokens_out[row * draft_stride0 + step] = is_act ? win1 : -1LL;
    if (top2_id_out != nullptr) {
      top2_id_out[row * top2_stride0 + step] = is_act ? win2 : -1LL;
    }
    if (top2_margin_out != nullptr) {
      const float m12 = (isfinite(z0) && isfinite(z1)) ? (z0 - z1) : 1e9f;
      top2_margin_out[row * top2_stride0 + step] = is_act ? m12 : -1e9f;
    }
    const bool valid3 = is_act && has_win3 && (win3 != win1) && (win3 != win2);
    top3_id_out[row] = valid3 ? win3 : -1LL;
    const float m13 = (isfinite(z0) && isfinite(z2)) ? (z0 - z2) : 1e9f;
    top3_margin_out[row] = valid3 ? m13 : 1e9f;
  }
}

__global__ __launch_bounds__(32) void dfly_update_step1_phase_gate_kernel(
    const uint8_t* __restrict__ active_ptr,       // [batch] bool/uint8
    const void* __restrict__ idx_mapping_ptr,     // [batch] int32 or int64
    const void* __restrict__ next_pref_ptr,       // [max_state_reqs] int32 or int64
    const int32_t* __restrict__ alive_in_ptr,     // optional [>=1] int32
    int32_t* __restrict__ flag_out_ptr,           // [>=1] int32 (0=dead, 1=full 2B, 2=primary-only 1B; optional [1]=binary alt flag)
    int32_t batch,
    int32_t max_state_reqs,
    int32_t flag_out_numel,
    bool idx_is_i64,
    bool pref_is_i64,
    bool gate_enable) {
  const int lane = static_cast<int>(threadIdx.x);
  if (alive_in_ptr != nullptr &&
      *reinterpret_cast<const volatile int32_t*>(alive_in_ptr) == 0) {
    if (lane == 0) {
      flag_out_ptr[0] = 0;
      if (flag_out_numel >= 2) {
        flag_out_ptr[1] = 0;
      }
    }
    return;
  }
  if (!gate_enable) {
    if (lane == 0) {
      flag_out_ptr[0] = 1;
      if (flag_out_numel >= 2) {
        flag_out_ptr[1] = 1;
      }
    }
    return;
  }
  bool any_need_2b = false;
  for (int r = lane; r < batch; r += 32) {
    if (active_ptr[r] != 0) {
      const int64_t st = idx_is_i64
          ? static_cast<const int64_t*>(idx_mapping_ptr)[r]
          : static_cast<int64_t>(static_cast<const int32_t*>(idx_mapping_ptr)[r]);
      if (st >= 0 && st < static_cast<int64_t>(max_state_reqs)) {
        const int64_t pref = pref_is_i64
            ? static_cast<const int64_t*>(next_pref_ptr)[st]
            : static_cast<int64_t>(static_cast<const int32_t*>(next_pref_ptr)[st]);
        const int64_t pos_d1 = pref + 1LL;
        const int64_t pos_d2 = pref + 2LL;
        const bool d2_ok =
            ((pos_d1 & 3LL) != 3LL) && ((pos_d2 & 3LL) != 3LL) && ((pos_d2 >> 2) == (pos_d1 >> 2));
        any_need_2b = any_need_2b || d2_ok;
      } else {
        any_need_2b = true;
      }
    }
  }
  const uint32_t mask = __ballot_sync(0xffffffffu, any_need_2b);
  if (lane == 0) {
    const int32_t fval = (mask != 0u) ? 1 : 2;
    flag_out_ptr[0] = fval;
    if (flag_out_numel >= 2) {
      flag_out_ptr[1] = (fval == 1) ? 1 : 0;
    }
  }
}

__device__ __forceinline__ void top8_insert_hy41(
    float& v0, int32_t& i0,
    float& v1, int32_t& i1,
    float& v2, int32_t& i2,
    float& v3, int32_t& i3,
    float& v4, int32_t& i4,
    float& v5, int32_t& i5,
    float& v6, int32_t& i6,
    float& v7, int32_t& i7,
    float sv, int32_t id) {
  if (!isfinite(sv) || !top_better_hy41(sv, id, v7, i7)) {
    return;
  }
  v7 = sv;
  i7 = id;
  if (top_better_hy41(v7, i7, v6, i6)) {
    float tv = v6; int32_t ti = i6; v6 = v7; i6 = i7; v7 = tv; i7 = ti;
  } else {
    return;
  }
  if (top_better_hy41(v6, i6, v5, i5)) {
    float tv = v5; int32_t ti = i5; v5 = v6; i5 = i6; v6 = tv; i6 = ti;
  } else {
    return;
  }
  if (top_better_hy41(v5, i5, v4, i4)) {
    float tv = v4; int32_t ti = i4; v4 = v5; i4 = i5; v5 = tv; i5 = ti;
  } else {
    return;
  }
  if (top_better_hy41(v4, i4, v3, i3)) {
    float tv = v3; int32_t ti = i3; v3 = v4; i3 = i4; v4 = tv; i4 = ti;
  } else {
    return;
  }
  if (top_better_hy41(v3, i3, v2, i2)) {
    float tv = v2; int32_t ti = i2; v2 = v3; i2 = i3; v3 = tv; i3 = ti;
  } else {
    return;
  }
  if (top_better_hy41(v2, i2, v1, i1)) {
    float tv = v1; int32_t ti = i1; v1 = v2; i1 = i2; v2 = tv; i2 = ti;
  } else {
    return;
  }
  if (top_better_hy41(v1, i1, v0, i0)) {
    float tv = v0; int32_t ti = i0; v0 = v1; i0 = i1; v1 = tv; i1 = ti;
  }
}

__global__ __launch_bounds__(256) void dfly_local_add_top8_bf16_kernel(
    const __nv_bfloat16* __restrict__ base_ptr,
    const __nv_bfloat16* __restrict__ delta_ptr,
    float* __restrict__ pack_out_ptr,  // [batch, 16] float32 (64B/row)
    int64_t base_stride0,
    int64_t delta_stride0,
    float scale,
    int32_t vocab_start,
    int32_t valid_vocab) {
  __shared__ float smVal[256][8];
  __shared__ int32_t smIdx[256][8];

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const __nv_bfloat16* b_row = base_ptr + row * base_stride0;
  const __nv_bfloat16* d_row = delta_ptr + row * delta_stride0;

  float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
  float v4 = -INFINITY, v5 = -INFINITY, v6 = -INFINITY, v7 = -INFINITY;
  int32_t i0 = 0x7fffffff, i1 = 0x7fffffff, i2 = 0x7fffffff, i3 = 0x7fffffff;
  int32_t i4 = 0x7fffffff, i5 = 0x7fffffff, i6 = 0x7fffffff, i7 = 0x7fffffff;

  const bool aligned16 =
      (((reinterpret_cast<uintptr_t>(b_row) | reinterpret_cast<uintptr_t>(d_row)) & 15u) == 0u);
  int32_t vec_end = 0;
  if (aligned16 && valid_vocab >= 8) {
    vec_end = valid_vocab & ~7;
    for (int32_t col = tx * 8; col < vec_end; col += 256 * 8) {
      const uint4 bv = *reinterpret_cast<const uint4*>(b_row + col);
      const uint4 dv = *reinterpret_cast<const uint4*>(d_row + col);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
      const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 bf = __bfloat1622float2(b2[k]);
        const float2 df = __bfloat1622float2(d2[k]);
        float s0 = bf16_round_to_f32(bf.x + df.x);
        float s1 = bf16_round_to_f32(bf.y + df.y);
        if (scale != 1.0f) {
          s0 *= scale;
          s1 *= scale;
        }
        top8_insert_hy41(v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5, v6, i6, v7, i7,
                         s0, vocab_start + col + 2 * k);
        top8_insert_hy41(v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5, v6, i6, v7, i7,
                         s1, vocab_start + col + 2 * k + 1);
      }
    }
  }
  for (int32_t col = vec_end + tx; col < valid_vocab; col += 256) {
    float s = bf16_round_to_f32(__bfloat162float(b_row[col]) + __bfloat162float(d_row[col]));
    if (scale != 1.0f) {
      s *= scale;
    }
    top8_insert_hy41(v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5, v6, i6, v7, i7,
                     s, vocab_start + col);
  }

  smVal[tx][0] = v0; smVal[tx][1] = v1; smVal[tx][2] = v2; smVal[tx][3] = v3;
  smVal[tx][4] = v4; smVal[tx][5] = v5; smVal[tx][6] = v6; smVal[tx][7] = v7;
  smIdx[tx][0] = i0; smIdx[tx][1] = i1; smIdx[tx][2] = i2; smIdx[tx][3] = i3;
  smIdx[tx][4] = i4; smIdx[tx][5] = i5; smIdx[tx][6] = i6; smIdx[tx][7] = i7;
  __syncthreads();

  for (int stride = 128; stride >= 1; stride >>= 1) {
    if (tx < stride) {
      int pa = 0;
      int pb = 0;
      float mv0, mv1, mv2, mv3, mv4, mv5, mv6, mv7;
      int32_t mi0, mi1, mi2, mi3, mi4, mi5, mi6, mi7;
#define MERGE_STEP_HY41(MV, MI)                                              \
  do {                                                                       \
    const float va = smVal[tx][pa];                                          \
    const int32_t ia = smIdx[tx][pa];                                        \
    const float vb = smVal[tx + stride][pb];                                 \
    const int32_t ib = smIdx[tx + stride][pb];                               \
    if (top_better_hy41(va, ia, vb, ib)) {                                   \
      MV = va; MI = ia; ++pa;                                                \
    } else {                                                                 \
      MV = vb; MI = ib; ++pb;                                                \
    }                                                                        \
  } while (0)
      MERGE_STEP_HY41(mv0, mi0);
      MERGE_STEP_HY41(mv1, mi1);
      MERGE_STEP_HY41(mv2, mi2);
      MERGE_STEP_HY41(mv3, mi3);
      MERGE_STEP_HY41(mv4, mi4);
      MERGE_STEP_HY41(mv5, mi5);
      MERGE_STEP_HY41(mv6, mi6);
      MERGE_STEP_HY41(mv7, mi7);
#undef MERGE_STEP_HY41
      smVal[tx][0] = mv0; smVal[tx][1] = mv1; smVal[tx][2] = mv2; smVal[tx][3] = mv3;
      smVal[tx][4] = mv4; smVal[tx][5] = mv5; smVal[tx][6] = mv6; smVal[tx][7] = mv7;
      smIdx[tx][0] = mi0; smIdx[tx][1] = mi1; smIdx[tx][2] = mi2; smIdx[tx][3] = mi3;
      smIdx[tx][4] = mi4; smIdx[tx][5] = mi5; smIdx[tx][6] = mi6; smIdx[tx][7] = mi7;
    }
    __syncthreads();
  }

  if (tx < 8) {
    pack_out_ptr[row * 16 + 2 * tx + 0] = smVal[0][tx];
    pack_out_ptr[row * 16 + 2 * tx + 1] = __int_as_float(smIdx[0][tx]);
  }
}

__device__ __forceinline__ uint32_t murmur3_rotl32_hy41(uint32_t v, int shift) {
  return (v << shift) | (v >> (32 - shift));
}

__device__ __forceinline__ uint32_t murmur3_mix_hy41(uint32_t h, uint32_t k) {
  k *= 0xcc9e2d51u;
  k = murmur3_rotl32_hy41(k, 15);
  k *= 0x1b873593u;
  h ^= k;
  h = murmur3_rotl32_hy41(h, 13);
  return h * 5u + 0xe6546b64u;
}

__device__ __forceinline__ float murmur3_uniform32_hy41(
    int64_t seed, int64_t pos, uint32_t offset) {
  uint32_t h = 0u;
  h = murmur3_mix_hy41(h, static_cast<uint32_t>(seed & 0xffffffffLL));
  h = murmur3_mix_hy41(h, static_cast<uint32_t>((static_cast<uint64_t>(seed) >> 32) & 0xffffffffULL));
  h = murmur3_mix_hy41(h, static_cast<uint32_t>(pos & 0xffffffffLL));
  h = murmur3_mix_hy41(h, offset);
  h ^= 16u;
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  const int32_t hi16 = static_cast<int32_t>(h >> 16);
  const int32_t lo16 = static_cast<int32_t>(h & 0xffffu);
  return static_cast<float>(hi16) * 1.52587890625e-05f +
         (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

__global__ __launch_bounds__(32) void dfly_combine_top8_prob_bush_pack_kernel(
    const float* __restrict__ gathered_ptr,       // [batch, 16 * tp_size]
    const uint8_t* __restrict__ active_ptr,       // [batch] bool
    const void* __restrict__ idx_mapping_ptr,     // [batch] int32 or int64
    const float* __restrict__ temp_ptr,           // [max_state_reqs] float32
    const int64_t* __restrict__ seeds_ptr,        // [max_state_reqs] int64
    const int64_t* __restrict__ anchors_ptr,      // [>=batch] int64
    int64_t* __restrict__ previous_out,           // [batch] int64
    int64_t* __restrict__ draft_tokens_out,       // [max_reqs, num_steps] int64
    int64_t* __restrict__ top2_id_out,            // optional [max_reqs, num_steps] int64
    float* __restrict__ top2_margin_out,          // optional [max_reqs, num_steps] float32
    int64_t* __restrict__ top3_id_out,            // optional [max_reqs] int64 (used at step == 0)
    float* __restrict__ top3_margin_out,          // optional [max_reqs] float32 (used at step == 0)
    int32_t* __restrict__ sparse_ids_out,         // [max_state_reqs, max_steps, 8] int32
    float* __restrict__ sparse_probs_out,         // [max_state_reqs, max_steps, 8] float32
    float* __restrict__ sparse_chosen_prob_out,   // [max_state_reqs, max_steps] float32
    int32_t* __restrict__ sparse_chosen_id_out,   // [max_state_reqs, max_steps] int32
    int64_t gathered_stride0,
    int64_t draft_stride0,
    int64_t top2_stride0,
    int32_t tp_size,
    int32_t step,
    int32_t max_state_reqs,
    int32_t max_steps,
    float temp_scale,
    bool idx_is_i64,
    bool prob_enable) {
  __shared__ float smTopV[8];
  __shared__ int32_t smTopI[8];

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const float* row_g = gathered_ptr + row * gathered_stride0;
  const int total_cands = 8 * tp_size;

  float cand_v = -INFINITY;
  int32_t cand_i = 0x7fffffff;
  for (int idx = lane; idx < total_cands; idx += 32) {
    const float v = row_g[2 * idx + 0];
    const int32_t id = __float_as_int(row_g[2 * idx + 1]);
    if (id >= 0 && id < 0x7fffffff && isfinite(v) && top_better_hy41(v, id, cand_v, cand_i)) {
      cand_v = v;
      cand_i = id;
    }
  }

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = cand_v;
    int32_t bi = cand_i;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
      if (top_better_hy41(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      smTopV[k] = bv;
      smTopI[k] = bi;
    }
    __syncwarp();
    if (k < 7 && bi < 0x7fffffff && cand_i == bi) {
      cand_v = -INFINITY;
      cand_i = 0x7fffffff;
      for (int idx = lane; idx < total_cands; idx += 32) {
        const float v = row_g[2 * idx + 0];
        const int32_t id = __float_as_int(row_g[2 * idx + 1]);
        bool already = false;
        for (int p = 0; p <= k; ++p) {
          already = already || (id == smTopI[p]);
        }
        if (!already && id >= 0 && id < 0x7fffffff && isfinite(v) &&
            top_better_hy41(v, id, cand_v, cand_i)) {
          cand_v = v;
          cand_i = id;
        }
      }
    }
    __syncwarp();
  }

  const float my_z = (lane < 8) ? smTopV[lane] : -INFINITY;
  const int32_t my_id = (lane < 8) ? smTopI[lane] : 0x7fffffff;
  const int32_t id0 = smTopI[0];
  const int32_t id1 = smTopI[1];
  const int32_t id2 = smTopI[2];
  const float z0 = smTopV[0];
  const float z1 = smTopV[1];
  const float z2 = smTopV[2];
  const bool has_win1 = (id0 >= 0) && (id0 < 0x7fffffff) && isfinite(z0);
  const bool has_win2 = (id1 >= 0) && (id1 < 0x7fffffff) && isfinite(z1);
  const bool has_win3 = (id2 >= 0) && (id2 < 0x7fffffff) && isfinite(z2);
  const int64_t det_win1 = has_win1 ? static_cast<int64_t>(id0) : 0LL;
  const int64_t det_win2 = has_win2 ? static_cast<int64_t>(id1) : det_win1;
  const int64_t det_win3 = has_win3 ? static_cast<int64_t>(id2) : -1LL;

  const bool raw_act = (active_ptr[row] != 0);
  const bool is_act = raw_act && has_win1;
  const int64_t req_state_idx = idx_is_i64
      ? static_cast<const int64_t*>(idx_mapping_ptr)[row]
      : static_cast<int64_t>(static_cast<const int32_t*>(idx_mapping_ptr)[row]);
  const bool valid_state =
      raw_act && (req_state_idx >= 0) && (req_state_idx < static_cast<int64_t>(max_state_reqs));
  const float temp = valid_state ? temp_ptr[req_state_idx] : 0.0f;
  const bool do_prob =
      prob_enable && is_act && valid_state && (temp > 0.0f) &&
      (step >= 0) && (step < max_steps);

  if (!do_prob) {
    if (valid_state && step >= 0 && step < max_steps && lane < 8) {
      const int64_t q_off = req_state_idx * max_steps + step;
      sparse_ids_out[q_off * 8 + lane] = -1;
      sparse_probs_out[q_off * 8 + lane] = 0.0f;
    }
    if (lane == 0) {
      previous_out[row] = det_win1;
      draft_tokens_out[row * draft_stride0 + step] = is_act ? det_win1 : -1LL;
      if (top2_id_out != nullptr) {
        top2_id_out[row * top2_stride0 + step] = is_act ? det_win2 : -1LL;
      }
      if (top2_margin_out != nullptr) {
        const float m12 = (isfinite(z0) && isfinite(z1)) ? (z0 - z1) : 1e9f;
        top2_margin_out[row * top2_stride0 + step] = is_act ? m12 : -1e9f;
      }
      if (step == 0) {
        const bool valid3 = is_act && has_win3 && (det_win3 != det_win1) && (det_win3 != det_win2);
        if (top3_id_out != nullptr) {
          top3_id_out[row] = valid3 ? det_win3 : -1LL;
        }
        if (top3_margin_out != nullptr) {
          const float m13 = (isfinite(z0) && isfinite(z2)) ? (z0 - z2) : 1e9f;
          top3_margin_out[row] = valid3 ? m13 : 1e9f;
        }
      }
      if (valid_state && step >= 0 && step < max_steps) {
        const int64_t q_off = req_state_idx * max_steps + step;
        sparse_chosen_prob_out[q_off] = 0.0f;
        sparse_chosen_id_out[q_off] = -1;
      }
    }
    return;
  }

  // Normalized Top-8 proposal q[0..7] at draft temperature T_d = max(temp * temp_scale, 1e-5)
  const float inv_td = 1.0f / fmaxf(temp * temp_scale, 1e-5f);
  const bool cand_ok = (lane < 8) && (my_id >= 0) && (my_id < 0x7fffffff) && isfinite(my_z);
  const float w = cand_ok ? expf(fmaxf((my_z - z0) * inv_td, -80.0f)) : 0.0f;
  float zsum = w;
  zsum += __shfl_xor_sync(0xffffffffu, zsum, 4);
  zsum += __shfl_xor_sync(0xffffffffu, zsum, 2);
  zsum += __shfl_xor_sync(0xffffffffu, zsum, 1);
  const float q = (zsum > 0.0f && lane < 8) ? (w / zsum) : ((lane == 0) ? 1.0f : 0.0f);

  const int64_t q_off = req_state_idx * max_steps + step;
  if (lane < 8) {
    sparse_ids_out[q_off * 8 + lane] = cand_ok ? my_id : -1;
    sparse_probs_out[q_off * 8 + lane] = cand_ok ? q : 0.0f;
  }

  // Gumbel-Top-3 without-replacement Plackett-Luce draw (Kool et al., ICML 2019):
  const int64_t seed = seeds_ptr[req_state_idx];
  const int64_t draw_pos = anchors_ptr[row] + static_cast<int64_t>(step) + (1LL << 30);
  const float u_draw = murmur3_uniform32_hy41(
      seed, draw_pos, 0x9e3779b9u + static_cast<uint32_t>(lane) * 0x85ebca6bu);
  const float u_clamped = fminf(fmaxf(u_draw, 1.1754944e-38f), 1.0f - 5.9604645e-8f);
  float g_score = (cand_ok && q > 0.0f)
      ? (logf(fmaxf(q, 1.1754944e-38f)) - logf(-logf(u_clamped)))
      : -INFINITY;

  int wl0 = 0;
  int wl1 = -1;
  int wl2 = -1;
#pragma unroll
  for (int pick = 0; pick < 3; ++pick) {
    float bg = g_score;
    int bl = (cand_ok && q > 0.0f && isfinite(g_score)) ? lane : 32;
#pragma unroll
    for (int mask = 4; mask >= 1; mask >>= 1) {
      const float og = __shfl_xor_sync(0xffffffffu, bg, mask);
      const int ol = __shfl_xor_sync(0xffffffffu, bl, mask);
      if ((ol < 8) && ((bl >= 8) || (og > bg) || ((og == bg) && (ol < bl)))) {
        bg = og;
        bl = ol;
      }
    }
    const int chosen_l = __shfl_sync(0xffffffffu, bl, 0);
    const int valid_l = (chosen_l < 8) ? chosen_l : -1;
    if (pick == 0) {
      wl0 = valid_l;
    } else if (pick == 1) {
      wl1 = valid_l;
    } else {
      wl2 = valid_l;
    }
    if (lane == chosen_l) {
      g_score = -INFINITY;
    }
  }

  const int l0 = (wl0 >= 0) ? wl0 : 0;
  const int l1 = wl1;
  const int l2 = wl2;

  const int32_t c0_i32 = __shfl_sync(0xffffffffu, my_id, l0);
  const float q0_val = __shfl_sync(0xffffffffu, q, l0);
  const float z_c0 = __shfl_sync(0xffffffffu, my_z, l0);

  const int32_t c1_i32 = (l1 >= 0) ? __shfl_sync(0xffffffffu, my_id, l1) : c0_i32;
  const float q1_val = (l1 >= 0) ? __shfl_sync(0xffffffffu, q, l1) : 0.0f;
  const float z_c1 = (l1 >= 0) ? __shfl_sync(0xffffffffu, my_z, l1) : -INFINITY;

  const int32_t c2_i32 = (l2 >= 0) ? __shfl_sync(0xffffffffu, my_id, l2) : -1;
  const float q2_val = (l2 >= 0) ? __shfl_sync(0xffffffffu, q, l2) : 0.0f;
  const float z_c2 = (l2 >= 0) ? __shfl_sync(0xffffffffu, my_z, l2) : -INFINITY;

  if (lane == 0) {
    const int64_t p_win1 = (c0_i32 >= 0 && c0_i32 < 0x7fffffff) ? static_cast<int64_t>(c0_i32) : det_win1;
    const bool has_p2 = (l1 >= 0) && (c1_i32 >= 0) && (c1_i32 < 0x7fffffff) && (c1_i32 != c0_i32) && (q1_val > 0.0f);
    const int64_t p_win2 = has_p2 ? static_cast<int64_t>(c1_i32) : p_win1;
    previous_out[row] = p_win1;
    draft_tokens_out[row * draft_stride0 + step] = p_win1;
    sparse_chosen_prob_out[q_off] = q0_val;
    sparse_chosen_id_out[q_off] = static_cast<int32_t>(p_win1);

    if (top2_id_out != nullptr) {
      top2_id_out[row * top2_stride0 + step] = p_win2;
    }
    if (top2_margin_out != nullptr) {
      // Deterministic H_{k-1}-measurable raw logit gap (z0 - z1):
      // preserves Plackett-Luce filtration (independent of random draws c0, c1, c2)
      // and avoids double temperature scaling when SPARK_HY41_YTREE_TEMP_BETA > 0.
      const float m12 = (has_p2 && isfinite(z0) && isfinite(z1)) ? (z0 - z1) : 1e9f;
      top2_margin_out[row * top2_stride0 + step] = m12;
    }
    if (step == 0) {
      const bool has_p3 = (l2 >= 0) && (c2_i32 >= 0) && (c2_i32 < 0x7fffffff) &&
                          (c2_i32 != c0_i32) && (c2_i32 != c1_i32) && (q2_val > 0.0f);
      if (top3_id_out != nullptr) {
        top3_id_out[row] = has_p3 ? static_cast<int64_t>(c2_i32) : -1LL;
      }
      if (top3_margin_out != nullptr) {
        const float m13 = (has_p3 && isfinite(z0) && isfinite(z2)) ? (z0 - z2) : 1e9f;
        top3_margin_out[row] = m13;
      }
    }
  }
}

__global__ __launch_bounds__(32) void dfly_combine_top8_sample_pack_kernel(
    const float* __restrict__ gathered_ptr,       // [batch, 16 * tp_size]
    const uint8_t* __restrict__ active_ptr,       // [batch] bool
    const void* __restrict__ idx_mapping_ptr,     // [batch] int32 or int64
    const float* __restrict__ temp_ptr,           // [max_state_reqs] float32
    const int64_t* __restrict__ seeds_ptr,        // [max_state_reqs] int64
    const int64_t* __restrict__ anchors_ptr,      // [>=batch] int64
    int64_t* __restrict__ previous_out,           // [batch] int64
    int64_t* __restrict__ draft_tokens_out,       // [max_reqs, num_steps] int64
    int64_t* __restrict__ top2_id_out,            // optional [max_reqs, num_steps] int64
    float* __restrict__ top2_margin_out,          // optional [max_reqs, num_steps] float32
    int32_t* __restrict__ sparse_ids_out,         // [max_state_reqs, max_steps, 8] int32
    float* __restrict__ sparse_probs_out,         // [max_state_reqs, max_steps, 8] float32
    float* __restrict__ sparse_chosen_prob_out,   // [max_state_reqs, max_steps] float32
    int32_t* __restrict__ sparse_chosen_id_out,   // [max_state_reqs, max_steps] int32
    int64_t gathered_stride0,
    int64_t draft_stride0,
    int64_t top2_stride0,
    int32_t tp_size,
    int32_t step,
    int32_t max_state_reqs,
    int32_t max_steps,
    float temp_scale,
    bool idx_is_i64,
    bool prob_enable) {
  __shared__ float smTopV[8];
  __shared__ int32_t smTopI[8];

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const float* row_g = gathered_ptr + row * gathered_stride0;
  const int total_cands = 8 * tp_size;

  float cand_v = -INFINITY;
  int32_t cand_i = 0x7fffffff;
  for (int idx = lane; idx < total_cands; idx += 32) {
    const float v = row_g[2 * idx + 0];
    const int32_t id = __float_as_int(row_g[2 * idx + 1]);
    if (id >= 0 && id < 0x7fffffff && isfinite(v) && top_better_hy41(v, id, cand_v, cand_i)) {
      cand_v = v;
      cand_i = id;
    }
  }

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = cand_v;
    int32_t bi = cand_i;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
      if (top_better_hy41(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      smTopV[k] = bv;
      smTopI[k] = bi;
    }
    if (bi < 0x7fffffff && cand_i == bi) {
      cand_v = -INFINITY;
      cand_i = 0x7fffffff;
      for (int idx = lane; idx < total_cands; idx += 32) {
        const float v = row_g[2 * idx + 0];
        const int32_t id = __float_as_int(row_g[2 * idx + 1]);
        bool already = (id == bi);
        for (int p = 0; p < k; ++p) {
          already = already || (id == smTopI[p]);
        }
        if (!already && id >= 0 && id < 0x7fffffff && isfinite(v) &&
            top_better_hy41(v, id, cand_v, cand_i)) {
          cand_v = v;
          cand_i = id;
        }
      }
    }
    __syncwarp();
  }

  const float my_z = (lane < 8) ? smTopV[lane] : -INFINITY;
  const int32_t my_id = (lane < 8) ? smTopI[lane] : 0x7fffffff;
  const int32_t id0 = smTopI[0];
  const int32_t id1 = smTopI[1];
  const float z0 = smTopV[0];
  const float z1 = smTopV[1];
  const bool has_win1 = (id0 >= 0) && (id0 < 0x7fffffff) && isfinite(z0);
  const int64_t win1 = has_win1 ? static_cast<int64_t>(id0) : 0LL;
  const int64_t win2 =
      ((id1 >= 0) && (id1 < 0x7fffffff) && isfinite(z1)) ? static_cast<int64_t>(id1) : win1;
  const float margin = (isfinite(z0) && isfinite(z1)) ? (z0 - z1) : 1e9f;

  const bool raw_act = (active_ptr[row] != 0);
  const bool is_act = raw_act && has_win1;
  const int64_t req_state_idx = idx_is_i64
      ? static_cast<const int64_t*>(idx_mapping_ptr)[row]
      : static_cast<int64_t>(static_cast<const int32_t*>(idx_mapping_ptr)[row]);
  const bool valid_state =
      raw_act && (req_state_idx >= 0) && (req_state_idx < static_cast<int64_t>(max_state_reqs));
  const float temp = valid_state ? temp_ptr[req_state_idx] : 0.0f;
  const bool do_prob =
      prob_enable && is_act && valid_state && (temp > 0.0f) &&
      (step >= 0) && (step < max_steps);

  if (!do_prob) {
    if (lane == 0) {
      previous_out[row] = win1;
      draft_tokens_out[row * draft_stride0 + step] = is_act ? win1 : -1LL;
      if (top2_id_out != nullptr) {
        top2_id_out[row * top2_stride0 + step] = is_act ? win2 : -1LL;
      }
      if (top2_margin_out != nullptr) {
        top2_margin_out[row * top2_stride0 + step] = is_act ? margin : -1e9f;
      }
      if (valid_state && step >= 0 && step < max_steps) {
        const int64_t q_off = req_state_idx * max_steps + step;
        sparse_chosen_prob_out[q_off] = 0.0f;
        sparse_chosen_id_out[q_off] = -1;
      }
    }
    return;
  }

  const float inv_td = 1.0f / fmaxf(temp * temp_scale, 1e-5f);
  const float w = (lane < 8 && my_id < 0x7fffffff && isfinite(my_z))
      ? expf(fmaxf((my_z - z0) * inv_td, -80.0f))
      : 0.0f;
  float zsum = w;
  zsum += __shfl_xor_sync(0xffffffffu, zsum, 4);
  zsum += __shfl_xor_sync(0xffffffffu, zsum, 2);
  zsum += __shfl_xor_sync(0xffffffffu, zsum, 1);
  const float q = (zsum > 0.0f && lane < 8) ? (w / zsum) : ((lane == 0) ? 1.0f : 0.0f);

  float cdf = q;
#pragma unroll
  for (int d = 1; d <= 4; d <<= 1) {
    const float prev = __shfl_up_sync(0xffffffffu, cdf, d);
    if (lane >= d && lane < 8) {
      cdf += prev;
    }
  }

  const int64_t seed = seeds_ptr[req_state_idx];
  const int64_t draw_pos = anchors_ptr[row] + static_cast<int64_t>(step) + (1LL << 30);
  const float u = murmur3_uniform32_hy41(seed, draw_pos, 0x9e3779b9u);

  const uint32_t hit_mask = __ballot_sync(0xffffffffu, (lane < 8) && (q > 0.0f) && (u <= cdf));
  const uint32_t pos_mask = __ballot_sync(0xffffffffu, (lane < 8) && (q > 0.0f));
  const int win_lane = (hit_mask != 0u)
      ? (__ffs(hit_mask) - 1)
      : ((pos_mask != 0u) ? (31 - __clz(pos_mask)) : 0);

  const int32_t chosen_i32 = __shfl_sync(0xffffffffu, my_id, win_lane);
  const float chosen_q = __shfl_sync(0xffffffffu, q, win_lane);
  const int64_t chosen_i64 =
      (chosen_i32 < 0x7fffffff) ? static_cast<int64_t>(chosen_i32) : win1;

  const int64_t q_off = req_state_idx * max_steps + step;
  if (lane < 8) {
    sparse_ids_out[q_off * 8 + lane] =
        (my_id < 0x7fffffff && q > 0.0f) ? my_id : -1;
    sparse_probs_out[q_off * 8 + lane] = q;
  }
  if (lane == 0) {
    previous_out[row] = chosen_i64;
    draft_tokens_out[row * draft_stride0 + step] = chosen_i64;
    // Never expose deterministic win2 on the stochastic path so downstream Plackett-Luce
    // tree verifiers cannot mistakenly treat deterministic win2 as a without-replacement draw.
    if (top2_id_out != nullptr) {
      top2_id_out[row * top2_stride0 + step] = -1LL;
    }
    if (top2_margin_out != nullptr) {
      top2_margin_out[row * top2_stride0 + step] = 1e9f;
    }
    sparse_chosen_prob_out[q_off] = chosen_q;
    sparse_chosen_id_out[q_off] = static_cast<int32_t>(chosen_i64);
  }
}

// =============================================================================
// 13. Zero-Spill SM121 Tensor-Core (`m16n8k16`) W8A16 MLA BMM & UE8M0 Linear
//     - `mla_uk_cat_w8a16_bf16`: `[M, H, 256]` x `[H, 512, 192]` FP8 + fused
//       `q_pe [192:256]` concat -> `[M, H, 576]` BF16 (0 split/transpose/copy!)
//     - `mla_uv_w8a16_bf16`: `[M, H, 512]` x `[H, 256, 512]` FP8 -> `[M, H*256]`
//       BF16 (0 transpose!)
//     - `linear_w8a16_ue8m0_bf16`: `[M, K]` x `[N, K]` FP8 + `[N, K/512]` UE8M0
//       + optional `bias` + optional `residual` -> `[M, N]` BF16 (shares the
//       exact unswizzled DeepGemm FP8 weights for M <= 64 Decode!)
// =============================================================================

struct W8A16Bm16Smem {
  uint4 smA[2][16][8];  // 4,096 B
  uint4 smW[2][64][4];  // 8,192 B
  uint4 smB[64][8];     // 8,192 B
};                      // Preserved for legacy UE8M0 block-scaled fallback

struct W8A16Bm64Smem {
  uint4 smA[2][64][8];  // 16,384 B
  uint4 smW[2][64][4];  //  8,192 B
  uint4 smB[64][8];     //  8,192 B
};                      // Preserved for legacy UE8M0 block-scaled fallback

struct W8A16Bm16Bn32Smem4Stage {
  uint4 smA[4][16][8];  //  8,192 B
  uint4 smW[4][32][4];  //  8,192 B
};                      // Total = 16,384 B (16 KiB, 0 smB -> 4-6 CTAs/SM, 3 tiles in-flight!)

struct W8A16Bm16Bn64Smem4Stage {
  uint4 smA[4][16][8];  //  8,192 B
  uint4 smW[4][64][4];  // 16,384 B
};                      // Total = 24,576 B (24 KiB, 0 smB -> 4 CTAs/SM, 3 tiles in-flight!)

struct W8A16Bm32Bn32Smem4Stage {
  uint4 smA[4][32][8];  // 16,384 B
  uint4 smW[4][32][4];  //  8,192 B
};                      // Total = 24,576 B (24 KiB, 0 smB -> 4 CTAs/SM, 3 tiles in-flight!)

struct W8A16Bm64Bn32Smem3Stage {
  uint4 smA[3][64][8];  // 24,576 B
  uint4 smW[3][32][4];  //  6,144 B
};                      // Total = 30,720 B (30 KiB, 0 smB -> 3 CTAs/SM, 2 tiles in-flight!)

struct W8A16Bm64Bn64Smem3Stage {
  uint4 smA[3][64][8];  // 24,576 B
  uint4 smW[3][64][4];  // 12,288 B
};                      // Total = 36,864 B (36 KiB <= 48 KiB static SMEM, 0 smB -> 2 CTAs/SM!)

__device__ __forceinline__ uint4 add_bf16x8_u4(uint4 a, uint4 b) {
  uint4 out;
  const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 af = __bfloat1622float2(a2[i]);
    const float2 bf = __bfloat1622float2(b2[i]);
    o2[i] = __floats2bfloat162_rn(af.x + bf.x, af.y + bf.y);
  }
  return out;
}

__global__ void __launch_bounds__(128, 4) mla_uk_cat_w8a16_bm16_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,  // [M, H, 256] (stride_m, stride_h, 1)
    const uint8_t* __restrict__ w_fp8_ptr,    // [H, 512, 192] contiguous
    const float* __restrict__ w_scale_ptr,    // [H, 512] contiguous
    __nv_bfloat16* __restrict__ out_ptr,      // [M, H, 576] contiguous
    int32_t M,
    int64_t q_stride_m,
    int64_t q_stride_h) {
  const int bx = static_cast<int>(blockIdx.x);  // 0..8 (0..7 = 512 NoPE GEMM, 8 = 64 RoPE copy)
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int h = static_cast<int>(blockIdx.z);
  const int tx = static_cast<int>(threadIdx.x);

  if (bx == 8) {
    const int mr = tx >> 3;
    const int vc = tx & 7;
    if (m_base + mr < M) {
      const __nv_bfloat16* src_pe =
          q_ptr + static_cast<int64_t>(m_base + mr) * q_stride_m +
          static_cast<int64_t>(h) * q_stride_h + 192 + vc * 8;
      __nv_bfloat16* dst_pe =
          out_ptr + (static_cast<int64_t>(m_base + mr) * gridDim.z + h) * 576 + 512 + vc * 8;
      *reinterpret_cast<uint4*>(dst_pe) = *reinterpret_cast<const uint4*>(src_pe);
    }
    return;
  }

  __shared__ __align__(16) W8A16Bm16Bn64Smem4Stage sm;
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int n_base = bx * 64;
  const uint8_t* w_head = w_fp8_ptr + static_cast<int64_t>(h) * (512 * 192);

  auto stage_tile = [&](int st, int k0) {
    const int ar = tx >> 3;
    const int ac = tx & 7;
    const uint32_t dst_a =
        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
    if (m_base + ar < M) {
      const __nv_bfloat16* gsrc_a =
          q_ptr + static_cast<int64_t>(m_base + ar) * q_stride_m +
          static_cast<int64_t>(h) * q_stride_h + k0 + ac * 8;
      cp_async_16b_pred(dst_a, gsrc_a, 16);
    } else {
      cp_async_16b_pred(dst_a, q_ptr, 0);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int wr = idx >> 2;
      const int wc = idx & 3;
      const uint32_t dst_w =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
      const uint8_t* gsrc_w = w_head + static_cast<int64_t>(n_base + wr) * 192 + k0 + wc * 16;
      cp_async_16b_pred(dst_w, gsrc_w, 16);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
  float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

  // Preload all 3 K=64 tiles (K=192) asynchronously up front!
  stage_tile(0, 0);
  stage_tile(1, 64);
  stage_tile(2, 128);

  const int a_r = lane & 15;
  const int a_c = lane >> 4;
  const int wr0 = warp_id * 16 + grp;
  const int wr1 = wr0 + 8;
  const int sw0 = w_swz4(wr0);
  const int sw1 = w_swz4(wr1);

#pragma unroll
  for (int kt = 0; kt < 3; ++kt) {
    if (kt == 0) {
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (kt == 1) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4_b16(
          a0,
          a1,
          a2,
          a3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[kt][a_r][(ks * 2 + a_c) ^ (a_r & 7)])));
      const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&sm.smW[kt][wr0][ks ^ sw0]);
      const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&sm.smW[kt][wr1][ks ^ sw1]);
      const uint32_t b0_0 = cvt_fp8x2_to_bf16x2_u32(w16_0[tig]);
      const uint32_t b0_1 = cvt_fp8x2_to_bf16x2_u32(w16_0[4 + tig]);
      const uint32_t b1_0 = cvt_fp8x2_to_bf16x2_u32(w16_1[tig]);
      const uint32_t b1_1 = cvt_fp8x2_to_bf16x2_u32(w16_1[4 + tig]);
      mma_m16n8k16_bf16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1);
      mma_m16n8k16_bf16_f32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_0, b1_1);
    }
  }
  __syncthreads();

  uint4 (*smOut)[8] = reinterpret_cast<uint4 (*)[8]>(sm.smW);
  const float* sc_head = w_scale_ptr + static_cast<int64_t>(h) * 512 + n_base + warp_id * 16;
  const float2 sc0 = *reinterpret_cast<const float2*>(sc_head + tig * 2);
  const float2 sc1 = *reinterpret_cast<const float2*>(sc_head + 8 + tig * 2);

  reinterpret_cast<__nv_bfloat162*>(&smOut[grp][warp_id * 2 + 0])[tig] =
      __floats2bfloat162_rn(d0_0 * sc0.x, d0_1 * sc0.y);
  reinterpret_cast<__nv_bfloat162*>(&smOut[grp + 8][warp_id * 2 + 0])[tig] =
      __floats2bfloat162_rn(d0_2 * sc0.x, d0_3 * sc0.y);
  reinterpret_cast<__nv_bfloat162*>(&smOut[grp][warp_id * 2 + 1])[tig] =
      __floats2bfloat162_rn(d1_0 * sc1.x, d1_1 * sc1.y);
  reinterpret_cast<__nv_bfloat162*>(&smOut[grp + 8][warp_id * 2 + 1])[tig] =
      __floats2bfloat162_rn(d1_2 * sc1.x, d1_3 * sc1.y);
  __syncthreads();

  const int mr = tx >> 3;
  const int vc = tx & 7;
  if (m_base + mr < M) {
    __nv_bfloat16* dst =
        out_ptr + (static_cast<int64_t>(m_base + mr) * gridDim.z + h) * 576 + n_base + vc * 8;
    *reinterpret_cast<uint4*>(dst) = smOut[mr][vc];
  }
}

__global__ void __launch_bounds__(128, 2) mla_uk_cat_w8a16_bm64_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,  // [M, H, 256]
    const uint8_t* __restrict__ w_fp8_ptr,    // [H, 512, 192]
    const float* __restrict__ w_scale_ptr,    // [H, 512]
    __nv_bfloat16* __restrict__ out_ptr,      // [M, H, 576]
    int32_t M,
    int64_t q_stride_m,
    int64_t q_stride_h) {
  const int bx = static_cast<int>(blockIdx.x);  // 0..8
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int h = static_cast<int>(blockIdx.z);
  const int tx = static_cast<int>(threadIdx.x);

  if (bx == 8) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tx;
      const int mr = idx >> 3;
      const int vc = idx & 7;
      if (m_base + mr < M) {
        const __nv_bfloat16* src_pe =
            q_ptr + static_cast<int64_t>(m_base + mr) * q_stride_m +
            static_cast<int64_t>(h) * q_stride_h + 192 + vc * 8;
        __nv_bfloat16* dst_pe =
            out_ptr + (static_cast<int64_t>(m_base + mr) * gridDim.z + h) * 576 + 512 + vc * 8;
        *reinterpret_cast<uint4*>(dst_pe) = *reinterpret_cast<const uint4*>(src_pe);
      }
    }
    return;
  }

  __shared__ __align__(16) W8A16Bm64Bn64Smem3Stage sm;
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int m_warp = warp_id >> 1;
  const int n_warp = warp_id & 1;
  const int n_base = bx * 64;
  const uint8_t* w_head = w_fp8_ptr + static_cast<int64_t>(h) * (512 * 192);

  auto stage_tile = [&](int st, int k0) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tx;
      const int ar = idx >> 3;
      const int ac = idx & 7;
      const uint32_t dst_a =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
      if (m_base + ar < M) {
        const __nv_bfloat16* gsrc_a =
            q_ptr + static_cast<int64_t>(m_base + ar) * q_stride_m +
            static_cast<int64_t>(h) * q_stride_h + k0 + ac * 8;
        cp_async_16b_pred(dst_a, gsrc_a, 16);
      } else {
        cp_async_16b_pred(dst_a, q_ptr, 0);
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int wr = idx >> 2;
      const int wc = idx & 3;
      const uint32_t dst_w =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
      const uint8_t* gsrc_w = w_head + static_cast<int64_t>(n_base + wr) * 192 + k0 + wc * 16;
      cp_async_16b_pred(dst_w, gsrc_w, 16);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
  float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
  float c02_0 = 0.0f, c02_1 = 0.0f, c02_2 = 0.0f, c02_3 = 0.0f;
  float c03_0 = 0.0f, c03_1 = 0.0f, c03_2 = 0.0f, c03_3 = 0.0f;
  float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
  float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;
  float c12_0 = 0.0f, c12_1 = 0.0f, c12_2 = 0.0f, c12_3 = 0.0f;
  float c13_0 = 0.0f, c13_1 = 0.0f, c13_2 = 0.0f, c13_3 = 0.0f;

  stage_tile(0, 0);
  stage_tile(1, 64);
  stage_tile(2, 128);
  const int ar0 = m_warp * 32 + (lane & 15);
  const int ar1 = ar0 + 16;
  const int a_c = lane >> 4;

#pragma unroll
  for (int kt = 0; kt < 3; ++kt) {
    if (kt == 0) {
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (kt == 1) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
      ldmatrix_x4_b16(
          a0_0,
          a0_1,
          a0_2,
          a0_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[kt][ar0][(ks * 2 + a_c) ^ (ar0 & 7)])));
      ldmatrix_x4_b16(
          a1_0,
          a1_1,
          a1_2,
          a1_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[kt][ar1][(ks * 2 + a_c) ^ (ar1 & 7)])));
#define HY41_BM64_STEP(NI)                                                                       \
  do {                                                                                           \
    const int wr = n_warp * 32 + (NI) * 8 + grp;                                                 \
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&sm.smW[kt][wr][ks ^ w_swz4(wr)]);   \
    const uint32_t b0 = cvt_fp8x2_to_bf16x2_u32(w16[tig]);                                       \
    const uint32_t b1 = cvt_fp8x2_to_bf16x2_u32(w16[4 + tig]);                                   \
    mma_m16n8k16_bf16_f32(c0##NI##_0, c0##NI##_1, c0##NI##_2, c0##NI##_3, a0_0, a0_1, a0_2, a0_3, b0, b1); \
    mma_m16n8k16_bf16_f32(c1##NI##_0, c1##NI##_1, c1##NI##_2, c1##NI##_3, a1_0, a1_1, a1_2, a1_3, b0, b1); \
  } while (0)
      HY41_BM64_STEP(0);
      HY41_BM64_STEP(1);
      HY41_BM64_STEP(2);
      HY41_BM64_STEP(3);
#undef HY41_BM64_STEP
    }
  }
  __syncthreads();

  uint4 (*smOut)[8] = reinterpret_cast<uint4 (*)[8]>(sm.smW);
  const int r0 = m_warp * 32 + grp;
  const float* sc_head = w_scale_ptr + static_cast<int64_t>(h) * 512 + n_base + n_warp * 32;
#define HY41_BM64_OUT_UK(NI)                                                               \
  do {                                                                                     \
    const float2 sc = *reinterpret_cast<const float2*>(sc_head + (NI) * 8 + tig * 2);      \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0][n_warp * 4 + (NI)])[tig] =                \
        __floats2bfloat162_rn(c0##NI##_0 * sc.x, c0##NI##_1 * sc.y);                       \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 8][n_warp * 4 + (NI)])[tig] =            \
        __floats2bfloat162_rn(c0##NI##_2 * sc.x, c0##NI##_3 * sc.y);                       \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 16][n_warp * 4 + (NI)])[tig] =           \
        __floats2bfloat162_rn(c1##NI##_0 * sc.x, c1##NI##_1 * sc.y);                       \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 24][n_warp * 4 + (NI)])[tig] =           \
        __floats2bfloat162_rn(c1##NI##_2 * sc.x, c1##NI##_3 * sc.y);                       \
  } while (0)
  HY41_BM64_OUT_UK(0);
  HY41_BM64_OUT_UK(1);
  HY41_BM64_OUT_UK(2);
  HY41_BM64_OUT_UK(3);
#undef HY41_BM64_OUT_UK
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 128 + tx;
    const int mr = idx >> 3;
    const int vc = idx & 7;
    if (m_base + mr < M) {
      __nv_bfloat16* dst =
          out_ptr + (static_cast<int64_t>(m_base + mr) * gridDim.z + h) * 576 + n_base + vc * 8;
      *reinterpret_cast<uint4*>(dst) = smOut[mr][vc];
    }
  }
}

__global__ void __launch_bounds__(128, 4) mla_uv_w8a16_bm16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,  // [M, H, 512]
    const uint8_t* __restrict__ w_fp8_ptr,    // [H, 256, 512] contiguous
    const float* __restrict__ w_scale_ptr,    // [H, 256] contiguous
    __nv_bfloat16* __restrict__ out_ptr,      // [M, H, 256]
    int32_t M,
    int64_t x_stride_m,
    int64_t x_stride_h,
    int64_t out_stride_m,
    int64_t out_stride_h) {
  __shared__ __align__(16) W8A16Bm16Bn64Smem4Stage sm;
  const int bx = static_cast<int>(blockIdx.x);  // 0..3 (256 / 64)
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int h = static_cast<int>(blockIdx.z);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int n_base = bx * 64;
  const uint8_t* w_head = w_fp8_ptr + static_cast<int64_t>(h) * (256 * 512);

  auto stage_tile = [&](int st, int k0) {
    const int ar = tx >> 3;
    const int ac = tx & 7;
    const uint32_t dst_a =
        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
    if (m_base + ar < M) {
      const __nv_bfloat16* gsrc_a =
          x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m +
          static_cast<int64_t>(h) * x_stride_h + k0 + ac * 8;
      cp_async_16b_pred(dst_a, gsrc_a, 16);
    } else {
      cp_async_16b_pred(dst_a, x_ptr, 0);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int wr = idx >> 2;
      const int wc = idx & 3;
      const uint32_t dst_w =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
      const uint8_t* gsrc_w = w_head + static_cast<int64_t>(n_base + wr) * 512 + k0 + wc * 16;
      cp_async_16b_pred(dst_w, gsrc_w, 16);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
  float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

  stage_tile(0, 0);
  stage_tile(1, 64);
  stage_tile(2, 128);
  const int a_r = lane & 15;
  const int a_c = lane >> 4;
  const int wr0 = warp_id * 16 + grp;
  const int wr1 = wr0 + 8;
  const int sw0 = w_swz4(wr0);
  const int sw1 = w_swz4(wr1);

#pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
    const int cur = kt & 3;
    if (kt + 2 < 8) {
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (kt + 1 < 8) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    if (kt + 3 < 8) {
      stage_tile((kt + 3) & 3, (kt + 3) * 64);
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4_b16(
          a0,
          a1,
          a2,
          a3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][a_r][(ks * 2 + a_c) ^ (a_r & 7)])));
      const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr0][ks ^ sw0]);
      const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr1][ks ^ sw1]);
      const uint32_t b0_0 = cvt_fp8x2_to_bf16x2_u32(w16_0[tig]);
      const uint32_t b0_1 = cvt_fp8x2_to_bf16x2_u32(w16_0[4 + tig]);
      const uint32_t b1_0 = cvt_fp8x2_to_bf16x2_u32(w16_1[tig]);
      const uint32_t b1_1 = cvt_fp8x2_to_bf16x2_u32(w16_1[4 + tig]);
      mma_m16n8k16_bf16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1);
      mma_m16n8k16_bf16_f32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_0, b1_1);
    }
  }
  __syncthreads();

  uint4 (*smOut)[8] = reinterpret_cast<uint4 (*)[8]>(sm.smW);
  const float* sc_head = w_scale_ptr + static_cast<int64_t>(h) * 256 + n_base + warp_id * 16;
  const float2 sc0 = *reinterpret_cast<const float2*>(sc_head + tig * 2);
  const float2 sc1 = *reinterpret_cast<const float2*>(sc_head + 8 + tig * 2);

  reinterpret_cast<__nv_bfloat162*>(&smOut[grp][warp_id * 2 + 0])[tig] =
      __floats2bfloat162_rn(d0_0 * sc0.x, d0_1 * sc0.y);
  reinterpret_cast<__nv_bfloat162*>(&smOut[grp + 8][warp_id * 2 + 0])[tig] =
      __floats2bfloat162_rn(d0_2 * sc0.x, d0_3 * sc0.y);
  reinterpret_cast<__nv_bfloat162*>(&smOut[grp][warp_id * 2 + 1])[tig] =
      __floats2bfloat162_rn(d1_0 * sc1.x, d1_1 * sc1.y);
  reinterpret_cast<__nv_bfloat162*>(&smOut[grp + 8][warp_id * 2 + 1])[tig] =
      __floats2bfloat162_rn(d1_2 * sc1.x, d1_3 * sc1.y);
  __syncthreads();

  const int mr = tx >> 3;
  const int vc = tx & 7;
  if (m_base + mr < M) {
    __nv_bfloat16* dst =
        out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m +
        static_cast<int64_t>(h) * out_stride_h + n_base + vc * 8;
    *reinterpret_cast<uint4*>(dst) = smOut[mr][vc];
  }
}

__global__ void __launch_bounds__(128, 2) mla_uv_w8a16_bm64_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,  // [M, H, 512]
    const uint8_t* __restrict__ w_fp8_ptr,    // [H, 256, 512]
    const float* __restrict__ w_scale_ptr,    // [H, 256]
    __nv_bfloat16* __restrict__ out_ptr,      // [M, H, 256]
    int32_t M,
    int64_t x_stride_m,
    int64_t x_stride_h,
    int64_t out_stride_m,
    int64_t out_stride_h) {
  __shared__ __align__(16) W8A16Bm64Bn64Smem3Stage sm;
  const int bx = static_cast<int>(blockIdx.x);  // 0..3
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int h = static_cast<int>(blockIdx.z);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int m_warp = warp_id >> 1;
  const int n_warp = warp_id & 1;
  const int n_base = bx * 64;
  const uint8_t* w_head = w_fp8_ptr + static_cast<int64_t>(h) * (256 * 512);

  auto stage_tile = [&](int st, int k0) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tx;
      const int ar = idx >> 3;
      const int ac = idx & 7;
      const uint32_t dst_a =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
      if (m_base + ar < M) {
        const __nv_bfloat16* gsrc_a =
            x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m +
            static_cast<int64_t>(h) * x_stride_h + k0 + ac * 8;
        cp_async_16b_pred(dst_a, gsrc_a, 16);
      } else {
        cp_async_16b_pred(dst_a, x_ptr, 0);
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int wr = idx >> 2;
      const int wc = idx & 3;
      const uint32_t dst_w =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
      const uint8_t* gsrc_w = w_head + static_cast<int64_t>(n_base + wr) * 512 + k0 + wc * 16;
      cp_async_16b_pred(dst_w, gsrc_w, 16);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
  float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
  float c02_0 = 0.0f, c02_1 = 0.0f, c02_2 = 0.0f, c02_3 = 0.0f;
  float c03_0 = 0.0f, c03_1 = 0.0f, c03_2 = 0.0f, c03_3 = 0.0f;
  float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
  float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;
  float c12_0 = 0.0f, c12_1 = 0.0f, c12_2 = 0.0f, c12_3 = 0.0f;
  float c13_0 = 0.0f, c13_1 = 0.0f, c13_2 = 0.0f, c13_3 = 0.0f;

  stage_tile(0, 0);
  stage_tile(1, 64);
  const int ar0 = m_warp * 32 + (lane & 15);
  const int ar1 = ar0 + 16;
  const int a_c = lane >> 4;

#pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
    const int cur = kt % 3;
    if (kt + 1 < 8) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    if (kt + 2 < 8) {
      stage_tile((kt + 2) % 3, (kt + 2) * 64);
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
      ldmatrix_x4_b16(
          a0_0,
          a0_1,
          a0_2,
          a0_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar0][(ks * 2 + a_c) ^ (ar0 & 7)])));
      ldmatrix_x4_b16(
          a1_0,
          a1_1,
          a1_2,
          a1_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar1][(ks * 2 + a_c) ^ (ar1 & 7)])));
#define HY41_BM64_STEP_UV(NI)                                                                    \
  do {                                                                                           \
    const int wr = n_warp * 32 + (NI) * 8 + grp;                                                 \
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr][ks ^ w_swz4(wr)]);  \
    const uint32_t b0 = cvt_fp8x2_to_bf16x2_u32(w16[tig]);                                       \
    const uint32_t b1 = cvt_fp8x2_to_bf16x2_u32(w16[4 + tig]);                                   \
    mma_m16n8k16_bf16_f32(c0##NI##_0, c0##NI##_1, c0##NI##_2, c0##NI##_3, a0_0, a0_1, a0_2, a0_3, b0, b1); \
    mma_m16n8k16_bf16_f32(c1##NI##_0, c1##NI##_1, c1##NI##_2, c1##NI##_3, a1_0, a1_1, a1_2, a1_3, b0, b1); \
  } while (0)
      HY41_BM64_STEP_UV(0);
      HY41_BM64_STEP_UV(1);
      HY41_BM64_STEP_UV(2);
      HY41_BM64_STEP_UV(3);
#undef HY41_BM64_STEP_UV
    }
  }
  __syncthreads();

  uint4 (*smOut)[8] = reinterpret_cast<uint4 (*)[8]>(sm.smW);
  const int r0 = m_warp * 32 + grp;
  const float* sc_head = w_scale_ptr + static_cast<int64_t>(h) * 256 + n_base + n_warp * 32;
#define HY41_BM64_OUT_UV(NI)                                                               \
  do {                                                                                     \
    const float2 sc = *reinterpret_cast<const float2*>(sc_head + (NI) * 8 + tig * 2);      \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0][n_warp * 4 + (NI)])[tig] =                \
        __floats2bfloat162_rn(c0##NI##_0 * sc.x, c0##NI##_1 * sc.y);                       \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 8][n_warp * 4 + (NI)])[tig] =            \
        __floats2bfloat162_rn(c0##NI##_2 * sc.x, c0##NI##_3 * sc.y);                       \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 16][n_warp * 4 + (NI)])[tig] =           \
        __floats2bfloat162_rn(c1##NI##_0 * sc.x, c1##NI##_1 * sc.y);                       \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 24][n_warp * 4 + (NI)])[tig] =           \
        __floats2bfloat162_rn(c1##NI##_2 * sc.x, c1##NI##_3 * sc.y);                       \
  } while (0)
  HY41_BM64_OUT_UV(0);
  HY41_BM64_OUT_UV(1);
  HY41_BM64_OUT_UV(2);
  HY41_BM64_OUT_UV(3);
#undef HY41_BM64_OUT_UV
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 128 + tx;
    const int mr = idx >> 3;
    const int vc = idx & 7;
    if (m_base + mr < M) {
      __nv_bfloat16* dst =
          out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m +
          static_cast<int64_t>(h) * out_stride_h + n_base + vc * 8;
      *reinterpret_cast<uint4*>(dst) = smOut[mr][vc];
    }
  }
}

__device__ __forceinline__ float load_ue8m0_block_scale(
    const int32_t* __restrict__ scale_inv_ptr,
    int64_t scale_stride_n,
    int64_t scale_stride_k,
    int n_idx,
    int N,
    int kb) {
  if (n_idx >= N) {
    return 0.0f;
  }
  const int32_t packed =
      scale_inv_ptr[static_cast<int64_t>(n_idx) * scale_stride_n +
                    static_cast<int64_t>(kb >> 2) * scale_stride_k];
  const uint32_t eb = (static_cast<uint32_t>(packed) >> ((kb & 3) * 8)) & 0xffu;
  return __uint_as_float(eb << 23);
}

__global__ void __launch_bounds__(128, 4) linear_w8a16_ue8m0_bm16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, K]
    const uint8_t* __restrict__ w_fp8_ptr,       // [N, K] contiguous
    const int32_t* __restrict__ scale_inv_ptr,   // [N, ceil(K/512)] packed UE8M0
    const __nv_bfloat16* __restrict__ bias_ptr,  // optional [N] BF16 or nullptr
    const __nv_bfloat16* __restrict__ res_ptr,   // optional [M, N] BF16 or nullptr
    __nv_bfloat16* __restrict__ out_ptr,         // [M, N] BF16 (may alias res_ptr)
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t x_stride_m,
    int64_t scale_stride_n,
    int64_t scale_stride_k,
    int64_t res_stride_m,
    int64_t out_stride_m) {
  __shared__ __align__(16) W8A16Bm16Smem sm;
  const int n_base = static_cast<int>(blockIdx.x) * 64;
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  auto stage_tile = [&](int st, int k0) {
    const int ar = tx >> 3;
    const int ac = tx & 7;
    const uint32_t dst_a =
        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
    if (m_base + ar < M) {
      const __nv_bfloat16* gsrc_a =
          x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8;
      cp_async_16b_pred(dst_a, gsrc_a, 16);
    } else {
      cp_async_16b_pred(dst_a, x_ptr, 0);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int wr = idx >> 2;
      const int wc = idx & 3;
      const uint32_t dst_w =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc]));
      if (n_base + wr < N) {
        const uint8_t* gsrc_w =
            w_fp8_ptr + static_cast<int64_t>(n_base + wr) * K + k0 + wc * 16;
        cp_async_16b_pred(dst_w, gsrc_w, 16);
      } else {
        cp_async_16b_pred(dst_w, w_fp8_ptr, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
  float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

  const int num_kt = K >> 6;
  stage_tile(0, 0);
  const int a_r = lane & 15;
  const int a_c = lane >> 4;
  const int b_c = (lane >> 3) & 1;
  const int nr0 = warp_id * 16 + (lane & 7);
  const int nr1 = nr0 + 8;
  const int wr_deq = tx >> 1;
  const int half_deq = tx & 1;

#pragma unroll 1
  for (int kt = 0; kt < num_kt; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < num_kt) {
      stage_tile(cur ^ 1, (kt + 1) * 64);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const float sc = load_ue8m0_block_scale(
        scale_inv_ptr, scale_stride_n, scale_stride_k, n_base + wr_deq, N, kt >> 1);
    const uint2* fp8_row = reinterpret_cast<const uint2*>(&sm.smW[cur][wr_deq][0]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int v8 = half_deq * 4 + j;
      sm.smB[wr_deq][v8 ^ (wr_deq & 7)] = dequant_fp8x8_to_bf16_u4(fp8_row[v8], sc);
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0, a1, a2, a3, b0_0, b0_1, b1_0, b1_1;
      ldmatrix_x4_b16(
          a0,
          a1,
          a2,
          a3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][a_r][(ks * 2 + a_c) ^ (a_r & 7)])));
      ldmatrix_x2_b16(
          b0_0,
          b0_1,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smB[nr0][(ks * 2 + b_c) ^ (nr0 & 7)])));
      ldmatrix_x2_b16(
          b1_0,
          b1_1,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smB[nr1][(ks * 2 + b_c) ^ (nr1 & 7)])));
      mma_m16n8k16_bf16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1);
      mma_m16n8k16_bf16_f32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_0, b1_1);
    }
    __syncthreads();
  }

  const int grp = lane >> 2;
  const int tig = lane & 3;
  float2 bias0 = make_float2(0.0f, 0.0f);
  float2 bias1 = make_float2(0.0f, 0.0f);
  if (bias_ptr != nullptr) {
    const int c0 = n_base + warp_id * 16 + tig * 2;
    const int c1 = c0 + 8;
    if (c0 + 1 < N) {
      bias0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + c0));
    }
    if (c1 + 1 < N) {
      bias1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + c1));
    }
  }

  reinterpret_cast<__nv_bfloat162*>(&sm.smB[grp][warp_id * 2 + 0])[tig] =
      __floats2bfloat162_rn(d0_0 + bias0.x, d0_1 + bias0.y);
  reinterpret_cast<__nv_bfloat162*>(&sm.smB[grp + 8][warp_id * 2 + 0])[tig] =
      __floats2bfloat162_rn(d0_2 + bias0.x, d0_3 + bias0.y);
  reinterpret_cast<__nv_bfloat162*>(&sm.smB[grp][warp_id * 2 + 1])[tig] =
      __floats2bfloat162_rn(d1_0 + bias1.x, d1_1 + bias1.y);
  reinterpret_cast<__nv_bfloat162*>(&sm.smB[grp + 8][warp_id * 2 + 1])[tig] =
      __floats2bfloat162_rn(d1_2 + bias1.x, d1_3 + bias1.y);
  __syncthreads();

  const int mr = tx >> 3;
  const int vc = tx & 7;
  if (m_base + mr < M && n_base + vc * 8 < N) {
    uint4 out_v = sm.smB[mr][vc];
    if (res_ptr != nullptr) {
      const uint4 rv = *reinterpret_cast<const uint4*>(
          res_ptr + static_cast<int64_t>(m_base + mr) * res_stride_m + n_base + vc * 8);
      out_v = add_bf16x8_u4(out_v, rv);
    }
    *reinterpret_cast<uint4*>(
        out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m + n_base + vc * 8) = out_v;
  }
}

__global__ void __launch_bounds__(128, 2) linear_w8a16_ue8m0_bm64_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, K]
    const uint8_t* __restrict__ w_fp8_ptr,       // [N, K] contiguous
    const int32_t* __restrict__ scale_inv_ptr,   // [N, ceil(K/512)] packed UE8M0
    const __nv_bfloat16* __restrict__ bias_ptr,  // optional [N] BF16 or nullptr
    const __nv_bfloat16* __restrict__ res_ptr,   // optional [M, N] BF16 or nullptr
    __nv_bfloat16* __restrict__ out_ptr,         // [M, N] BF16
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t x_stride_m,
    int64_t scale_stride_n,
    int64_t scale_stride_k,
    int64_t res_stride_m,
    int64_t out_stride_m) {
  __shared__ __align__(16) W8A16Bm64Smem sm;
  const int n_base = static_cast<int>(blockIdx.x) * 64;
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int m_warp = warp_id >> 1;
  const int n_warp = warp_id & 1;

  auto stage_tile = [&](int st, int k0) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tx;
      const int ar = idx >> 3;
      const int ac = idx & 7;
      const uint32_t dst_a =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
      if (m_base + ar < M) {
        const __nv_bfloat16* gsrc_a =
            x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8;
        cp_async_16b_pred(dst_a, gsrc_a, 16);
      } else {
        cp_async_16b_pred(dst_a, x_ptr, 0);
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int wr = idx >> 2;
      const int wc = idx & 3;
      const uint32_t dst_w =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc]));
      if (n_base + wr < N) {
        const uint8_t* gsrc_w =
            w_fp8_ptr + static_cast<int64_t>(n_base + wr) * K + k0 + wc * 16;
        cp_async_16b_pred(dst_w, gsrc_w, 16);
      } else {
        cp_async_16b_pred(dst_w, w_fp8_ptr, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
  float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
  float c02_0 = 0.0f, c02_1 = 0.0f, c02_2 = 0.0f, c02_3 = 0.0f;
  float c03_0 = 0.0f, c03_1 = 0.0f, c03_2 = 0.0f, c03_3 = 0.0f;
  float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
  float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;
  float c12_0 = 0.0f, c12_1 = 0.0f, c12_2 = 0.0f, c12_3 = 0.0f;
  float c13_0 = 0.0f, c13_1 = 0.0f, c13_2 = 0.0f, c13_3 = 0.0f;

  const int num_kt = K >> 6;
  stage_tile(0, 0);
  const int ar0 = m_warp * 32 + (lane & 15);
  const int ar1 = ar0 + 16;
  const int a_c = lane >> 4;
  const int b_c = (lane >> 3) & 1;
  const int wr_deq = tx >> 1;
  const int half_deq = tx & 1;

#pragma unroll 1
  for (int kt = 0; kt < num_kt; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < num_kt) {
      stage_tile(cur ^ 1, (kt + 1) * 64);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const float sc = load_ue8m0_block_scale(
        scale_inv_ptr, scale_stride_n, scale_stride_k, n_base + wr_deq, N, kt >> 1);
    const uint2* fp8_row = reinterpret_cast<const uint2*>(&sm.smW[cur][wr_deq][0]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int v8 = half_deq * 4 + j;
      sm.smB[wr_deq][v8 ^ (wr_deq & 7)] = dequant_fp8x8_to_bf16_u4(fp8_row[v8], sc);
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
      ldmatrix_x4_b16(
          a0_0,
          a0_1,
          a0_2,
          a0_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar0][(ks * 2 + a_c) ^ (ar0 & 7)])));
      ldmatrix_x4_b16(
          a1_0,
          a1_1,
          a1_2,
          a1_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar1][(ks * 2 + a_c) ^ (ar1 & 7)])));
#define HY41_BM64_STEP_LIN(NI)                                                                   \
  do {                                                                                           \
    const int nr = n_warp * 32 + (NI) * 8 + (lane & 7);                                          \
    uint32_t b0, b1;                                                                             \
    ldmatrix_x2_b16(                                                                             \
        b0, b1, static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smB[nr][(ks * 2 + b_c) ^ (nr & 7)]))); \
    mma_m16n8k16_bf16_f32(c0##NI##_0, c0##NI##_1, c0##NI##_2, c0##NI##_3, a0_0, a0_1, a0_2, a0_3, b0, b1); \
    mma_m16n8k16_bf16_f32(c1##NI##_0, c1##NI##_1, c1##NI##_2, c1##NI##_3, a1_0, a1_1, a1_2, a1_3, b0, b1); \
  } while (0)
      HY41_BM64_STEP_LIN(0);
      HY41_BM64_STEP_LIN(1);
      HY41_BM64_STEP_LIN(2);
      HY41_BM64_STEP_LIN(3);
#undef HY41_BM64_STEP_LIN
    }
    __syncthreads();
  }

  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int r0 = m_warp * 32 + grp;
#define HY41_BM64_OUT_LIN(NI)                                                              \
  do {                                                                                     \
    float2 b2f = make_float2(0.0f, 0.0f);                                                  \
    const int col = n_base + n_warp * 32 + (NI) * 8 + tig * 2;                             \
    if (bias_ptr != nullptr && col + 1 < N) {                                              \
      b2f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + col));  \
    }                                                                                      \
    reinterpret_cast<__nv_bfloat162*>(&sm.smB[r0][n_warp * 4 + (NI)])[tig] =               \
        __floats2bfloat162_rn(c0##NI##_0 + b2f.x, c0##NI##_1 + b2f.y);                     \
    reinterpret_cast<__nv_bfloat162*>(&sm.smB[r0 + 8][n_warp * 4 + (NI)])[tig] =           \
        __floats2bfloat162_rn(c0##NI##_2 + b2f.x, c0##NI##_3 + b2f.y);                     \
    reinterpret_cast<__nv_bfloat162*>(&sm.smB[r0 + 16][n_warp * 4 + (NI)])[tig] =          \
        __floats2bfloat162_rn(c1##NI##_0 + b2f.x, c1##NI##_1 + b2f.y);                     \
    reinterpret_cast<__nv_bfloat162*>(&sm.smB[r0 + 24][n_warp * 4 + (NI)])[tig] =          \
        __floats2bfloat162_rn(c1##NI##_2 + b2f.x, c1##NI##_3 + b2f.y);                     \
  } while (0)
  HY41_BM64_OUT_LIN(0);
  HY41_BM64_OUT_LIN(1);
  HY41_BM64_OUT_LIN(2);
  HY41_BM64_OUT_LIN(3);
#undef HY41_BM64_OUT_LIN
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 128 + tx;
    const int mr = idx >> 3;
    const int vc = idx & 7;
    if (m_base + mr < M && n_base + vc * 8 < N) {
      uint4 out_v = sm.smB[mr][vc];
      if (res_ptr != nullptr) {
        const uint4 rv = *reinterpret_cast<const uint4*>(
            res_ptr + static_cast<int64_t>(m_base + mr) * res_stride_m + n_base + vc * 8);
        out_v = add_bf16x8_u4(out_v, rv);
      }
      *reinterpret_cast<uint4*>(
          out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m + n_base + vc * 8) = out_v;
    }
  }
}

// =============================================================================
// 14. Wave 5 Prefill & Speculative Decode Kernels (`STACK=0, LOCAL=0`):
//     - `dequant_fp8_rowscale_bf16_vec8_kernel`: fast 128-bit FP8->BF16 weight
//       dequantization for M > 64 cuBLAS Tensor-Core MLA BMM prefill
//     - `local_argmax_{f32,bf16}_kernel`: TP-local shard argmax (16 B/row wire
//       pack, 0 full-vocab AllGathers) for T=0 Y-Tree & linear greedy verify
//     - `copy_match_hy41_kernel`, `copy_alloc_hy41_kernel`,
//       `copy_check_skip_dfly_kernel`, `copy_apply_hy41_kernel`: zero-spill AOT
//       SM121 native CopyDrafter (min_match=16, max_drafts=31)
// =============================================================================

__global__ __launch_bounds__(256) void dequant_fp8_rowscale_bf16_vec8_kernel(
    const uint8_t* __restrict__ w_fp8_ptr,
    const float* __restrict__ scale_ptr,
    uint4* __restrict__ out_bf16_vec8,
    uint32_t total_vec8,
    uint32_t vec8_per_row,
    int64_t w_row_stride_bytes) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total_vec8) {
    return;
  }
  const uint32_t row = tid / vec8_per_row;
  const uint32_t col_vec = tid - row * vec8_per_row;
  const float scale = __ldg(scale_ptr + row);
  const uint2 v = *reinterpret_cast<const uint2*>(
      w_fp8_ptr + static_cast<int64_t>(row) * w_row_stride_bytes +
      static_cast<int64_t>(col_vec) * 8);
  out_bf16_vec8[tid] = dequant_fp8x8_to_bf16_u4(v, scale);
}

__device__ __forceinline__ void top1_insert(
    float& v1,
    int32_t& i1,
    float val,
    int32_t idx) {
  if (idx >= 0x7fffffff) {
    return;
  }
  const bool cur_valid = (i1 < 0x7fffffff);
  const bool cur_nan = (v1 != v1);
  const bool val_nan = (val != val);
  bool take = false;
  if (!cur_valid) {
    take = true;
  } else if (cur_nan) {
    take = (!val_nan) || (idx < i1);
  } else if (!val_nan) {
    take = (val > v1) || ((val == v1) && (idx < i1));
  }
  if (take) {
    v1 = val;
    i1 = idx;
  }
}

__global__ __launch_bounds__(256) void local_argmax_f32_kernel(
    const float* __restrict__ logits_ptr,
    float* __restrict__ pack_out_ptr,
    int64_t logits_stride0,
    int32_t vocab_start,
    int32_t valid_vocab) {
  __shared__ float smVal[8];
  __shared__ int32_t smIdx[8];

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const float* l_row = logits_ptr + row * logits_stride0;
  float v1 = -INFINITY;
  int32_t i1 = 0x7fffffff;

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(l_row) & 15u) == 0u);
  int32_t vec_end = 0;
  if (aligned16 && valid_vocab >= 4) {
    vec_end = valid_vocab & ~3;
    for (int32_t col = tx * 4; col < vec_end; col += 256 * 4) {
      const float4 lv = *reinterpret_cast<const float4*>(l_row + col);
      top1_insert(v1, i1, lv.x, vocab_start + col + 0);
      top1_insert(v1, i1, lv.y, vocab_start + col + 1);
      top1_insert(v1, i1, lv.z, vocab_start + col + 2);
      top1_insert(v1, i1, lv.w, vocab_start + col + 3);
    }
  }
  for (int32_t col = vec_end + tx; col < valid_vocab; col += 256) {
    top1_insert(v1, i1, l_row[col], vocab_start + col);
  }

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v1, mask);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, i1, mask);
    top1_insert(v1, i1, ov, oi);
  }

  if (lane == 0) {
    smVal[warp_id] = v1;
    smIdx[warp_id] = i1;
  }
  __syncthreads();

  if (tx == 0) {
    float fv = -INFINITY;
    int32_t fi = 0x7fffffff;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      top1_insert(fv, fi, smVal[w], smIdx[w]);
    }
    const int32_t out_id = (fi < 0x7fffffff) ? fi : vocab_start;
    *reinterpret_cast<float4*>(pack_out_ptr + row * 4) =
        make_float4(fv, static_cast<float>(out_id), 0.0f, 0.0f);
  }
}

__global__ __launch_bounds__(256) void local_argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits_ptr,
    float* __restrict__ pack_out_ptr,
    int64_t logits_stride0,
    int32_t vocab_start,
    int32_t valid_vocab) {
  __shared__ float smVal[8];
  __shared__ int32_t smIdx[8];

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const __nv_bfloat16* l_row = logits_ptr + row * logits_stride0;
  float v1 = -INFINITY;
  int32_t i1 = 0x7fffffff;

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(l_row) & 15u) == 0u);
  int32_t vec_end = 0;
  if (aligned16 && valid_vocab >= 8) {
    vec_end = valid_vocab & ~7;
    for (int32_t col = tx * 8; col < vec_end; col += 256 * 8) {
      const uint4 lv = *reinterpret_cast<const uint4*>(l_row + col);
      const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 lf = __bfloat1622float2(l2[k]);
        top1_insert(v1, i1, lf.x, vocab_start + col + 2 * k);
        top1_insert(v1, i1, lf.y, vocab_start + col + 2 * k + 1);
      }
    }
  }
  for (int32_t col = vec_end + tx; col < valid_vocab; col += 256) {
    top1_insert(v1, i1, __bfloat162float(l_row[col]), vocab_start + col);
  }

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v1, mask);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, i1, mask);
    top1_insert(v1, i1, ov, oi);
  }

  if (lane == 0) {
    smVal[warp_id] = v1;
    smIdx[warp_id] = i1;
  }
  __syncthreads();

  if (tx == 0) {
    float fv = -INFINITY;
    int32_t fi = 0x7fffffff;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      top1_insert(fv, fi, smVal[w], smIdx[w]);
    }
    const int32_t out_id = (fi < 0x7fffffff) ? fi : vocab_start;
    *reinterpret_cast<float4*>(pack_out_ptr + row * 4) =
        make_float4(fv, static_cast<float>(out_id), 0.0f, 0.0f);
  }
}

constexpr int kCopyMaxLevel = 256;
constexpr int kCopyChunks = 32;
constexpr int kCopyMatchThreads = 256;
constexpr int kCopyMatchWarps = 8;
constexpr int kCopyMaxLevels = 6;
constexpr int kCopyDenseScanLimit = 65536;
constexpr int kCopyRecentWindow = 32768;
constexpr int kCopyPrefixWindow = 16384;
constexpr float kCopyPriorHits = 19.0f;
constexpr float kCopyPriorTrials = 20.0f;
constexpr float kCopyDecay = 0.9f;
constexpr int kCopyMaxDoublings = 16;

__device__ __forceinline__ int32_t copy_count_run_dev(
    const int32_t* __restrict__ h_row,
    const int32_t* __restrict__ key,
    int32_t e) {
  int32_t run = 0;
  while (run + 8 <= kCopyMaxLevel && run + 8 <= e) {
    const bool ok =
        (h_row[e - 1 - run] == key[run + 0]) &&
        (h_row[e - 2 - run] == key[run + 1]) &&
        (h_row[e - 3 - run] == key[run + 2]) &&
        (h_row[e - 4 - run] == key[run + 3]) &&
        (h_row[e - 5 - run] == key[run + 4]) &&
        (h_row[e - 6 - run] == key[run + 5]) &&
        (h_row[e - 7 - run] == key[run + 6]) &&
        (h_row[e - 8 - run] == key[run + 7]);
    if (ok) {
      run += 8;
    } else {
      break;
    }
  }
  while (run < kCopyMaxLevel && run < e && h_row[e - 1 - run] == key[run]) {
    ++run;
  }
  return run;
}

__device__ __forceinline__ void copy_update_bests_dev(
    int32_t run,
    int32_t prio,
    int32_t min_match,
    int32_t num_levels,
    int32_t& b0,
    int32_t& b1,
    int32_t& b2,
    int32_t& b3,
    int32_t& b4,
    int32_t& b5) {
  if (num_levels > 0 && run >= (min_match << 0) && prio > b0) b0 = prio;
  if (num_levels > 1 && run >= (min_match << 1) && prio > b1) b1 = prio;
  if (num_levels > 2 && run >= (min_match << 2) && prio > b2) b2 = prio;
  if (num_levels > 3 && run >= (min_match << 3) && prio > b3) b3 = prio;
  if (num_levels > 4 && run >= (min_match << 4) && prio > b4) b4 = prio;
  if (num_levels > 5 && run >= (min_match << 5) && prio > b5) b5 = prio;
}

__device__ __forceinline__ int32_t warp_max_i32(int32_t v) {
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    const int32_t o = __shfl_xor_sync(0xffffffffu, v, d);
    if (o > v) v = o;
  }
  return v;
}

__device__ __forceinline__ void copy_sync_warp_state_dev(
    const int32_t* __restrict__ key,
    int32_t min_match,
    int32_t num_levels,
    int32_t& b0,
    int32_t& b1,
    int32_t& b2,
    int32_t& b3,
    int32_t& b4,
    int32_t& b5,
    int32_t& need_len,
    int32_t& half_idx,
    int32_t& k_half,
    int32_t& k_need,
    bool& searching) {
  if (num_levels > 0) b0 = warp_max_i32(b0);
  if (num_levels > 1) b1 = warp_max_i32(b1);
  if (num_levels > 2) b2 = warp_max_i32(b2);
  if (num_levels > 3) b3 = warp_max_i32(b3);
  if (num_levels > 4) b4 = warp_max_i32(b4);
  if (num_levels > 5) b5 = warp_max_i32(b5);

  if (num_levels > 1 && b0 >= 0) need_len = (min_match << 1);
  if (num_levels > 2 && b1 >= 0) need_len = (min_match << 2);
  if (num_levels > 3 && b2 >= 0) need_len = (min_match << 3);
  if (num_levels > 4 && b3 >= 0) need_len = (min_match << 4);
  if (num_levels > 5 && b4 >= 0) need_len = (min_match << 5);

  half_idx = need_len >> 1;
  if (half_idx < 1) half_idx = 1;
  if (half_idx > kCopyMaxLevel - 1) half_idx = kCopyMaxLevel - 1;
  k_half = key[half_idx];
  k_need = key[need_len - 1];

  const int32_t top_b =
      (num_levels == 1) ? b0 :
      (num_levels == 2) ? b1 :
      (num_levels == 3) ? b2 :
      (num_levels == 4) ? b3 :
      (num_levels == 5) ? b4 : b5;
  if (top_b >= 0) {
    searching = false;
  }
}

template <typename IdxT>
__global__ __launch_bounds__(256) void copy_match_hy41_kernel(
    const IdxT* __restrict__ idx_mapping_ptr,
    const int32_t* __restrict__ history_ptr,
    const int32_t* __restrict__ total_len_ptr,
    int32_t* __restrict__ sources_ptr,
    int64_t history_stride0,
    int32_t min_match,
    int32_t lookahead,
    int32_t num_levels) {
  __shared__ int32_t key[kCopyMaxLevel];
  __shared__ int32_t partial[kCopyMatchWarps][kCopyMaxLevels];

  const int r = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(blockIdx.y);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const int64_t slot = static_cast<int64_t>(idx_mapping_ptr[r]);
  const int32_t length = (slot >= 0) ? total_len_ptr[slot] : 0;
  const int32_t full_last = length - lookahead;
  const int32_t top_aligned = (full_last >= min_match) ? (((full_last + 31) / 32) * 32) : 0;

  int32_t* block_out = sources_ptr + (static_cast<int64_t>(r) * kCopyChunks + c) * num_levels;
  if (length <= min_match || (c > 0 && top_aligned - c * kCopyMatchThreads < min_match)) {
    if (tx < num_levels) {
      block_out[tx] = -1;
    }
    return;
  }

  const int32_t* h_row = history_ptr + slot * history_stride0;
  key[tx] = (tx < length) ? h_row[length - 1 - tx] : -1;
  __syncthreads();

  const int32_t second_offset = (min_match >= 2) ? 2 : 1;
  const int32_t k0 = key[0];
  const int32_t k1 = key[second_offset - 1];
  const int32_t k31 = key[31];
  const int32_t k63 = key[63];

  int32_t b0 = -1, b1 = -1, b2 = -1, b3 = -1, b4 = -1, b5 = -1;
  int32_t need_len = min_match;
  int32_t half_idx = min_match >> 1;
  if (half_idx < 1) half_idx = 1;
  if (half_idx > kCopyMaxLevel - 1) half_idx = kCopyMaxLevel - 1;
  int32_t k_half = key[half_idx];
  int32_t k_need = key[min_match - 1];

  constexpr int32_t kSpan = kCopyChunks * kCopyMatchThreads;
  constexpr int32_t kSparseSpan = kCopyChunks * kCopyMatchWarps * 64;

  auto eval_end = [&](int32_t e, int32_t prio, bool& hit) {
    if (e >= need_len &&
        h_row[e - 1] == k0 &&
        h_row[e - second_offset] == k1 &&
        h_row[e - 1 - half_idx] == k_half &&
        h_row[e - need_len] == k_need) {
      const int32_t run = copy_count_run_dev(h_row, key, e);
      if (run >= need_len) {
        hit = true;
        copy_update_bests_dev(run, prio, min_match, num_levels, b0, b1, b2, b3, b4, b5);
      }
    }
  };

  int32_t warp_tile = top_aligned - (c + 1) * kCopyMatchThreads + warp_id * 32;
  bool searching = true;

  if (top_aligned <= kCopyDenseScanLimit) {
    while (warp_tile + 32 >= min_match && searching) {
      bool hit = false;
      const int32_t e = warp_tile + lane + 1;
      if (min_match <= e && e <= full_last) {
        eval_end(e, e + lookahead, hit);
      }
      if (__any_sync(0xffffffffu, hit)) {
        copy_sync_warp_state_dev(
            key, min_match, num_levels, b0, b1, b2, b3, b4, b5,
            need_len, half_idx, k_half, k_need, searching);
      }
      warp_tile -= kSpan;
    }
  } else {
    const int32_t recent_floor = top_aligned - kCopyRecentWindow;
    while (warp_tile >= recent_floor && searching) {
      bool hit = false;
      const int32_t e = warp_tile + lane + 1;
      if (min_match <= e && e <= full_last) {
        eval_end(e, e + lookahead, hit);
      }
      if (__any_sync(0xffffffffu, hit)) {
        copy_sync_warp_state_dev(
            key, min_match, num_levels, b0, b1, b2, b3, b4, b5,
            need_len, half_idx, k_half, k_need, searching);
      }
      warp_tile -= kSpan;
    }

    const int32_t mid_top = (recent_floor / 64) * 64;
    int32_t sparse_base = mid_top - (c + 1) * kCopyMatchWarps * 64 + warp_id * 64;
    while (sparse_base + 64 >= kCopyPrefixWindow && searching) {
      bool hit = false;
      int32_t e_cand = 0;
      if (sparse_base >= 0 && sparse_base + lane < full_last) {
        const int32_t tok = h_row[sparse_base + lane];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          if (tok == key[32 * m]) {
            const int32_t e_try = sparse_base + 32 * m + lane + 1;
            if (64 <= e_try &&
                e_try >= need_len &&
                e_try <= recent_floor &&
                h_row[e_try - 1] == k0 &&
                h_row[e_try - second_offset] == k1 &&
                h_row[e_try - 32] == k31 &&
                h_row[e_try - 64] == k63) {
              e_cand = e_try;
            }
          }
        }
      }
      if (e_cand > 0) {
        const int32_t run = copy_count_run_dev(h_row, key, e_cand);
        if (run >= 64 && run >= need_len) {
          hit = true;
          copy_update_bests_dev(
              run, e_cand + lookahead, min_match, num_levels, b0, b1, b2, b3, b4, b5);
        }
      }
      if (__any_sync(0xffffffffu, hit)) {
        copy_sync_warp_state_dev(
            key, min_match, num_levels, b0, b1, b2, b3, b4, b5,
            need_len, half_idx, k_half, k_need, searching);
      }
      sparse_base -= kSparseSpan;
    }

    warp_tile = kCopyPrefixWindow - (c + 1) * kCopyMatchThreads + warp_id * 32;
    while (warp_tile + 32 >= min_match && searching) {
      bool hit = false;
      const int32_t e = warp_tile + lane + 1;
      if (min_match <= e && e <= full_last) {
        eval_end(e, e + lookahead, hit);
      }
      if (__any_sync(0xffffffffu, hit)) {
        copy_sync_warp_state_dev(
            key, min_match, num_levels, b0, b1, b2, b3, b4, b5,
            need_len, half_idx, k_half, k_need, searching);
      }
      warp_tile -= kSpan;
    }
  }

  if (c == 0 && searching) {
    bool hit = false;
    const int32_t base_short = (min_match > full_last + 1) ? min_match : (full_last + 1);
    const int32_t e_short = base_short + tx;
    if (e_short < length) {
      eval_end(e_short, length - e_short, hit);
    }
  }

  if (num_levels > 0) b0 = warp_max_i32(b0);
  if (num_levels > 1) b1 = warp_max_i32(b1);
  if (num_levels > 2) b2 = warp_max_i32(b2);
  if (num_levels > 3) b3 = warp_max_i32(b3);
  if (num_levels > 4) b4 = warp_max_i32(b4);
  if (num_levels > 5) b5 = warp_max_i32(b5);

  if (lane == 0) {
    partial[warp_id][0] = b0;
    partial[warp_id][1] = b1;
    partial[warp_id][2] = b2;
    partial[warp_id][3] = b3;
    partial[warp_id][4] = b4;
    partial[warp_id][5] = b5;
  }
  __syncthreads();

  if (tx < num_levels) {
    int32_t latest = -1;
#pragma unroll
    for (int w = 0; w < kCopyMatchWarps; ++w) {
      if (partial[w][tx] > latest) {
        latest = partial[w][tx];
      }
    }
    block_out[tx] = latest;
  }
}

template <typename IdxT>
__global__ __launch_bounds__(32) void copy_alloc_hy41_kernel(
    const IdxT* __restrict__ idx_mapping_ptr,
    const int32_t* __restrict__ total_len_ptr,
    const int32_t* __restrict__ sources_ptr,
    const int32_t* __restrict__ num_sampled_ptr,
    const int32_t* __restrict__ verified_ptr,
    const int32_t* __restrict__ cut_ptr,
    int32_t* __restrict__ int_state_ptr,
    float* __restrict__ float_state_ptr,
    int32_t* __restrict__ chosen_ptr,
    float* __restrict__ estimates_ptr,
    int32_t* __restrict__ alloc_ptr,
    int32_t lookahead,
    int32_t block_steps,
    int32_t initial,
    int32_t num_levels) {
  const int r = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int64_t slot = static_cast<int64_t>(idx_mapping_ptr[r]);

  int32_t source = -1;
  int32_t matched_level = -1;
  const int32_t* r_sources = sources_ptr + static_cast<int64_t>(r) * kCopyChunks * num_levels;
  for (int i = 0; i < num_levels; ++i) {
    int32_t latest = r_sources[tx * num_levels + i];
    latest = warp_max_i32(latest);
    if (latest >= 0) {
      source = latest;
      matched_level = i;
    }
  }

  if (tx == 0) {
    if (slot < 0) {
      chosen_ptr[r * 3 + 0] = -1;
      chosen_ptr[r * 3 + 1] = 0;
      chosen_ptr[r * 3 + 2] = 0;
      estimates_ptr[r] = kCopyPriorHits / kCopyPriorTrials;
      alloc_ptr[r] = block_steps;
    } else {
      const int32_t length = total_len_ptr[slot];
      if (source >= 0) {
        source = (source >= lookahead) ? (source - lookahead) : (length - source);
      }
      int32_t doublings = int_state_ptr[slot * 2 + 0];
      const int32_t pending = int_state_ptr[slot * 2 + 1];
      float hits = float_state_ptr[slot * 2 + 0];
      float trials = float_state_ptr[slot * 2 + 1];
      const int32_t n_samp = num_sampled_ptr[r];
      if (pending > 0 && n_samp > 0) {
        int32_t live = verified_ptr[r];
        if (cut_ptr[r] < live) live = cut_ptr[r];
        if (pending < live) live = pending;
        if (live > 0) {
          int32_t accepted = n_samp - 1;
          if (live < accepted) accepted = live;
          if (accepted >= live) {
            doublings = (doublings + 1 < kCopyMaxDoublings) ? (doublings + 1) : kCopyMaxDoublings;
          } else if (accepted >= initial) {
            doublings = (doublings > 0) ? (doublings - 1) : 0;
          } else {
            doublings = 0;
          }
          hits = hits * kCopyDecay + static_cast<float>(accepted);
          const int32_t judged = (accepted + 1 < live) ? (accepted + 1) : live;
          trials = trials * kCopyDecay + static_cast<float>(judged);
        }
      }
      const bool confirmed_burst = (doublings > 0);
      if (source >= 0) {
        if (matched_level >= 2 && doublings < 2) {
          doublings = 2;
        } else if (matched_level == 1 && confirmed_burst && doublings < 2) {
          doublings = 2;
        }
      }
      const bool unconfirmed_short = (source >= 0 && !confirmed_burst && matched_level <= 1);
      int32_t cap = unconfirmed_short ? block_steps : (initial << doublings);
      if (cap > lookahead) cap = lookahead;
      const int32_t distance = length - source;
      const int32_t offered = (source >= 0) ? ((cap < distance) ? cap : distance) : 0;
      int32_t two_cap = unconfirmed_short ? block_steps : (cap * 2);
      if (two_cap > lookahead) two_cap = lookahead;
      const int32_t after = (source >= 0) ? ((two_cap < distance) ? two_cap : distance) : 0;

      float est = (hits + kCopyPriorHits) / (trials + kCopyPriorTrials);
      if (unconfirmed_short) {
        const float max_unconf_est = (matched_level == 0) ? 0.38f : 0.58f;
        if (est > max_unconf_est) {
          est = max_unconf_est;
        }
      }

      int_state_ptr[slot * 2 + 0] = (source >= 0) ? doublings : 0;
      int_state_ptr[slot * 2 + 1] = offered;
      float_state_ptr[slot * 2 + 0] = hits;
      float_state_ptr[slot * 2 + 1] = trials;
      chosen_ptr[r * 3 + 0] = source;
      chosen_ptr[r * 3 + 1] = offered;
      chosen_ptr[r * 3 + 2] = after;
      estimates_ptr[r] = est;
      alloc_ptr[r] = (after > block_steps) ? after : block_steps;
    }
  }
}

__global__ __launch_bounds__(32) void copy_check_skip_dfly_kernel(
    const int32_t* __restrict__ chosen_ptr,
    const float* __restrict__ estimates_ptr,
    int32_t* __restrict__ out_flag_ptr,
    int32_t num_reqs,
    float min_guaranteed_yield) {
  const int lane = static_cast<int>(threadIdx.x);
  bool ok = true;
  for (int r = lane; r < num_reqs; r += 32) {
    const int32_t src = chosen_ptr[r * 3 + 0];
    const int32_t offered = chosen_ptr[r * 3 + 1];
    const float est = estimates_ptr[r];
    if (src < 0 || (static_cast<float>(offered) * est < min_guaranteed_yield)) {
      ok = false;
    }
  }
  const uint32_t all_ok = __all_sync(0xffffffffu, ok);
  if (lane == 0) {
    out_flag_ptr[0] = (num_reqs > 0 && all_ok != 0u) ? 1 : 0;
  }
}

template <typename IdxT>
__global__ __launch_bounds__(32) void copy_apply_hy41_kernel(
    const IdxT* __restrict__ idx_mapping_ptr,
    const int32_t* __restrict__ history_ptr,
    const int32_t* __restrict__ chosen_ptr,
    const float* __restrict__ estimates_ptr,
    int32_t* __restrict__ int_state_ptr,
    const int64_t* __restrict__ dfly_drafts_ptr,
    const float* __restrict__ dfly_conf_ptr,
    int64_t* __restrict__ drafts_out_ptr,
    float* __restrict__ conf_out_ptr,
    float* __restrict__ planned_out_ptr,
    int64_t history_stride0,
    int64_t dfly_draft_stride0,
    int64_t dfly_conf_stride0,
    int32_t lookahead,
    int32_t block_steps,
    bool force_copy) {
  const int r = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int64_t slot = static_cast<int64_t>(idx_mapping_ptr[r]);
  const int32_t start = chosen_ptr[r * 3 + 0];
  const int32_t offered = chosen_ptr[r * 3 + 1];
  const int32_t after = chosen_ptr[r * 3 + 2];
  const float estimate = estimates_ptr[r];

  bool use_copy = false;
  if (force_copy) {
    use_copy = (slot >= 0 && start >= 0 && offered > 0);
  } else {
    float dfly_yield = 0.0f;
    float dfly_surv = 1.0f;
    for (int j = 0; j < block_steps; ++j) {
      dfly_surv *= dfly_conf_ptr[static_cast<int64_t>(r) * dfly_conf_stride0 + j];
      dfly_yield += dfly_surv;
    }
    if (slot >= 0 && start >= 0 && (static_cast<float>(offered) * estimate >= dfly_yield)) {
      use_copy = true;
    }
  }

  if (slot >= 0 && start >= 0 && !use_copy && tx == 0) {
    int_state_ptr[slot * 2 + 0] = 0;
    int_state_ptr[slot * 2 + 1] = 0;
  }

  const int32_t* h_row = (slot >= 0) ? (history_ptr + slot * history_stride0) : nullptr;
  for (int col = tx; col < lookahead; col += 32) {
    const int64_t out_off = static_cast<int64_t>(r) * lookahead + col;
    if (use_copy) {
      drafts_out_ptr[out_off] =
          (col < offered) ? static_cast<int64_t>(h_row[start + col]) : static_cast<int64_t>(-1);
      conf_out_ptr[out_off] = (col < offered) ? estimate : 0.0f;
      planned_out_ptr[out_off] = (col < after) ? estimate : 0.0f;
    } else {
      if (col < block_steps && !force_copy) {
        const float cval = dfly_conf_ptr[static_cast<int64_t>(r) * dfly_conf_stride0 + col];
        drafts_out_ptr[out_off] =
            dfly_drafts_ptr[static_cast<int64_t>(r) * dfly_draft_stride0 + col];
        conf_out_ptr[out_off] = cval;
        planned_out_ptr[out_off] = cval;
      } else {
        drafts_out_ptr[out_off] = -1;
        conf_out_ptr[out_off] = 0.0f;
        planned_out_ptr[out_off] = 0.0f;
      }
    }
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

void clamped_swiglu_bf16_out(
    const at::Tensor& gate_up,
    at::Tensor& out,
    double limit) {
  TORCH_CHECK(gate_up.is_cuda() && out.is_cuda() &&
                  gate_up.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              "clamped_swiglu_bf16_out expects CUDA BF16 tensors");
  TORCH_CHECK(gate_up.is_contiguous() && out.is_contiguous() &&
                  gate_up.dim() == 2 && out.dim() == 2 &&
                  (gate_up.size(1) % 2 == 0),
              "clamped_swiglu_bf16_out expects contiguous [T, 2*I] and [T, I] tensors");
  const int64_t num_rows = gate_up.size(0);
  const int64_t inter_dim = gate_up.size(1) / 2;
  TORCH_CHECK(out.size(0) == num_rows && out.size(1) == inter_dim,
              "clamped_swiglu_bf16_out output shape mismatch");
  const int64_t total = num_rows * inter_dim;
  if (total == 0) {
    return;
  }
  const c10::cuda::CUDAGuard device_guard(gate_up.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int threads = 256;
  const bool vec8_ok = ((inter_dim & 7) == 0) &&
                       ((total >> 3) <= 0x7fffffffLL) &&
                       (((reinterpret_cast<uintptr_t>(gate_up.data_ptr()) |
                          reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u);
  if (vec8_ok) {
    const uint32_t total_vec = static_cast<uint32_t>(total >> 3);
    const uint32_t vec_inter = static_cast<uint32_t>(inter_dim >> 3);
    const int blocks = static_cast<int>((total_vec + threads - 1) / threads);
    if (vec_inter == 96u) {
      clamped_swiglu_bf16_vec8_kernel<96u><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<uint4*>(out.data_ptr()),
          reinterpret_cast<const uint4*>(gate_up.data_ptr()),
          total_vec,
          96u,
          static_cast<float>(limit));
    } else {
      clamped_swiglu_bf16_vec8_kernel<0u><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<uint4*>(out.data_ptr()),
          reinterpret_cast<const uint4*>(gate_up.data_ptr()),
          total_vec,
          vec_inter,
          static_cast<float>(limit));
    }
  } else {
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    clamped_swiglu_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
        num_rows,
        inter_dim,
        static_cast<float>(limit));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor clamped_swiglu_bf16(const at::Tensor& gate_up, double limit) {
  TORCH_CHECK(gate_up.is_cuda() && gate_up.scalar_type() == at::kBFloat16,
              "clamped_swiglu_bf16 expects CUDA BF16 gate_up");
  TORCH_CHECK(gate_up.is_contiguous() && gate_up.dim() == 2 && (gate_up.size(1) % 2 == 0),
              "clamped_swiglu_bf16 expects contiguous [T, 2*I] tensor");
  const int64_t num_rows = gate_up.size(0);
  const int64_t inter_dim = gate_up.size(1) / 2;
  auto out = at::empty({num_rows, inter_dim}, gate_up.options());
  clamped_swiglu_bf16_out(gate_up, out, limit);
  return out;
}

void roce_stage_v4(at::Tensor& dst_sys, const at::Tensor& src_gpu) {
  TORCH_CHECK(dst_sys.is_cuda() && src_gpu.is_cuda(), "roce_stage_v4 expects CUDA tensors");
  TORCH_CHECK(dst_sys.is_contiguous() && src_gpu.is_contiguous(), "contiguous tensors required");
  const int64_t nbytes = static_cast<int64_t>(src_gpu.nbytes());
  TORCH_CHECK(static_cast<int64_t>(dst_sys.nbytes()) >= nbytes && (nbytes % 16 == 0) &&
                  (((reinterpret_cast<uintptr_t>(dst_sys.data_ptr()) |
                     reinterpret_cast<uintptr_t>(src_gpu.data_ptr())) & 15u) == 0u),
              "roce_stage_v4 expects 16-byte aligned pointers and byte size");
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
  TORCH_CHECK(peer_sys_bf16.numel() >= numel && (numel % 8 == 0) &&
                  (((reinterpret_cast<uintptr_t>(local_bf16.data_ptr()) |
                     reinterpret_cast<uintptr_t>(peer_sys_bf16.data_ptr())) & 15u) == 0u),
              "roce_add_sys_bf16_v4 expects 16B-aligned 8-element BF16 tensors");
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
                  (reinterpret_cast<uintptr_t>(q.data_ptr()) & 7u) == 0u &&
                  (q.stride(0) & 3) == 0 && (q.stride(1) & 3) == 0,
              "sink_mla_extend_bf16 expects 8B-aligned BF16 q [rows, 16|32, 576]");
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
          sink_mla_extend_bf16_32h_kernel_impl<false>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          kDynSmem32);
      TORCH_CHECK(aerr == cudaSuccess,
                  "sink_mla_extend_bf16_32h_kernel smem attr error: ",
                  cudaGetErrorString(aerr));
      attr_set_dev32 = dev;
    }
    sink_mla_extend_bf16_32h_kernel_impl<false><<<grid, 256, kDynSmem32, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        kv_flat.data_ptr<uint8_t>(),
        indices.data_ptr<int32_t>(),
        nullptr,
        nullptr,
        sinks_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows,
        kv_flat.size(0),
        kv_flat.stride(0),
        q.stride(0),
        q.stride(1),
        indices.stride(0),
        0,
        0,
        0,
        0,
        64,
        64,
        static_cast<int>(capacity),
        scale_log2);
  } else {
    constexpr int kDynSmem16 = static_cast<int>(sizeof(SinkMla16hSmem));
    static int attr_set_dev16 = -1;
    if (attr_set_dev16 != dev) {
      cudaError_t aerr = cudaFuncSetAttribute(
          sink_mla_extend_bf16_16h_kernel_impl<false>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          kDynSmem16);
      TORCH_CHECK(aerr == cudaSuccess,
                  "sink_mla_extend_bf16_16h_kernel smem attr error: ",
                  cudaGetErrorString(aerr));
      attr_set_dev16 = dev;
    }
    sink_mla_extend_bf16_16h_kernel_impl<false><<<grid, 256, kDynSmem16, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        kv_flat.data_ptr<uint8_t>(),
        indices.data_ptr<int32_t>(),
        nullptr,
        nullptr,
        sinks_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows,
        kv_flat.size(0),
        kv_flat.stride(0),
        q.stride(0),
        q.stride(1),
        indices.stride(0),
        0,
        0,
        0,
        0,
        64,
        64,
        static_cast<int>(capacity),
        scale_log2);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sink_mla_extend_logical_bf16(
    const at::Tensor& q,
    const at::Tensor& kv_rows,
    const at::Tensor& logical_indices,
    const at::Tensor& req_ids,
    const at::Tensor& block_table,
    const c10::optional<at::Tensor>& sinks,
    at::Tensor& out,
    double sm_scale,
    int64_t block_size,
    int64_t block_stride_rows) {
  const int64_t rows = q.size(0);
  if (rows <= 0) {
    return;
  }
  const int64_t heads = q.size(1);
  TORCH_CHECK(q.is_cuda() && kv_rows.is_cuda() && logical_indices.is_cuda() &&
                  req_ids.is_cuda() && block_table.is_cuda() && out.is_cuda(),
              "sink_mla_extend_logical_bf16 requires CUDA tensors");
  TORCH_CHECK(q.dim() == 3 && (heads == 32 || heads == 16) && q.size(2) == 576 &&
                  q.stride(2) == 1 && q.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(q.data_ptr()) & 7u) == 0u &&
                  (q.stride(0) & 3) == 0 && (q.stride(1) & 3) == 0,
              "sink_mla_extend_logical_bf16 expects 8B-aligned BF16 q [rows, 16|32, 576]");
  TORCH_CHECK(kv_rows.dim() == 2 && kv_rows.size(1) >= 656 &&
                  kv_rows.stride(1) == 1 && kv_rows.stride(0) >= 0 &&
                  kv_rows.scalar_type() == at::kByte &&
                  (reinterpret_cast<uintptr_t>(kv_rows.data_ptr()) & 15u) == 0u &&
                  (kv_rows.stride(0) & 15) == 0,
              "sink_mla_extend_logical_bf16 expects 16B-aligned uint8 kv_rows [num_kv_rows, >=656]");
  const int64_t capacity = logical_indices.size(1);
  TORCH_CHECK(logical_indices.dim() == 2 && logical_indices.size(0) == rows &&
                  logical_indices.stride(1) == 1 && logical_indices.scalar_type() == at::kInt &&
                  capacity >= 0 && capacity <= kMlaMaxChunks * 32,
              "sink_mla_extend_logical_bf16 expects int32 logical_indices [rows, <=4096]");
  TORCH_CHECK(req_ids.dim() == 1 && req_ids.size(0) >= rows &&
                  req_ids.scalar_type() == at::kInt && req_ids.stride(0) >= 0,
              "sink_mla_extend_logical_bf16 expects 1D int32 req_ids [>=rows]");
  TORCH_CHECK(block_table.dim() == 2 && block_table.stride(1) == 1 &&
                  block_table.stride(0) >= 0 &&
                  block_table.size(0) <= INT32_MAX && block_table.size(1) <= INT32_MAX &&
                  block_table.scalar_type() == at::kInt &&
                  block_size > 0 && block_size <= INT32_MAX &&
                  block_stride_rows >= block_size && block_stride_rows <= INT32_MAX,
              "sink_mla_extend_logical_bf16 expects row-contiguous 2D int32 block_table");
  const float* sinks_ptr = nullptr;
  if (sinks.has_value() && sinks->defined()) {
    TORCH_CHECK(sinks->is_cuda() && sinks->is_contiguous() &&
                    sinks->numel() == heads && sinks->scalar_type() == at::kFloat,
                "sink_mla_extend_logical_bf16 expects contiguous float32 sinks [heads]");
    sinks_ptr = sinks->data_ptr<float>();
  }
  TORCH_CHECK(out.is_contiguous() && out.dim() == 3 &&
                  out.size(0) == rows && out.size(1) == heads && out.size(2) == 512 &&
                  out.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u,
              "sink_mla_extend_logical_bf16 expects contiguous 16B-aligned BF16 out [rows, heads, 512]");

  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(rows));
  const float scale_log2 = static_cast<float>(sm_scale * 1.4426950408889634);
  const int dev = q.get_device();

  if (heads == 32) {
    constexpr int kDynSmem32 = static_cast<int>(sizeof(SinkMla32hSmem));
    static int attr_set_dev32_log = -1;
    if (attr_set_dev32_log != dev) {
      cudaError_t aerr = cudaFuncSetAttribute(
          sink_mla_extend_bf16_32h_kernel_impl<true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          kDynSmem32);
      TORCH_CHECK(aerr == cudaSuccess,
                  "sink_mla_extend_bf16_32h_kernel_impl<true> smem attr error: ",
                  cudaGetErrorString(aerr));
      attr_set_dev32_log = dev;
    }
    sink_mla_extend_bf16_32h_kernel_impl<true><<<grid, 256, kDynSmem32, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        kv_rows.data_ptr<uint8_t>(),
        logical_indices.data_ptr<int32_t>(),
        req_ids.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(),
        sinks_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows,
        kv_rows.size(0),
        kv_rows.stride(0),
        q.stride(0),
        q.stride(1),
        logical_indices.stride(0),
        req_ids.stride(0),
        block_table.stride(0),
        static_cast<int32_t>(block_table.size(0)),
        static_cast<int32_t>(block_table.size(1)),
        static_cast<int32_t>(block_size),
        static_cast<int32_t>(block_stride_rows),
        static_cast<int>(capacity),
        scale_log2);
  } else {
    constexpr int kDynSmem16 = static_cast<int>(sizeof(SinkMla16hSmem));
    static int attr_set_dev16_log = -1;
    if (attr_set_dev16_log != dev) {
      cudaError_t aerr = cudaFuncSetAttribute(
          sink_mla_extend_bf16_16h_kernel_impl<true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          kDynSmem16);
      TORCH_CHECK(aerr == cudaSuccess,
                  "sink_mla_extend_bf16_16h_kernel_impl<true> smem attr error: ",
                  cudaGetErrorString(aerr));
      attr_set_dev16_log = dev;
    }
    sink_mla_extend_bf16_16h_kernel_impl<true><<<grid, 256, kDynSmem16, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        kv_rows.data_ptr<uint8_t>(),
        logical_indices.data_ptr<int32_t>(),
        req_ids.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(),
        sinks_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows,
        kv_rows.size(0),
        kv_rows.stride(0),
        q.stride(0),
        q.stride(1),
        logical_indices.stride(0),
        req_ids.stride(0),
        block_table.stride(0),
        static_cast<int32_t>(block_table.size(0)),
        static_cast<int32_t>(block_table.size(1)),
        static_cast<int32_t>(block_size),
        static_cast<int32_t>(block_stride_rows),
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
  TORCH_CHECK(num_rows <= INT32_MAX && slot_bytes > 0 && slot_bytes <= INT32_MAX &&
                  num_rows * 6144LL <= slot_bytes,
              "roce_oneshot_allreduce_rmsnorm_bf16 payload exceeds slot_bytes");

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

void ihc_boundary_h3072_hc4_bf16(
    const at::Tensor& residual,
    const c10::optional<at::Tensor>& x,
    const c10::optional<at::Tensor>& post,
    const at::Tensor& weight,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const c10::optional<at::Tensor>& norm_weight,
    double magnitude,
    double hc_eps,
    double post_eps,
    double rms_eps,
    double variance_eps,
    bool round_before_norm,
    const c10::optional<at::Tensor>& residual_out,
    at::Tensor& hidden_out,
    at::Tensor& post_out) {
  TORCH_CHECK(residual.is_cuda() && weight.is_cuda() &&
                  hc_scale.is_cuda() && hc_base.is_cuda() &&
                  hidden_out.is_cuda() && post_out.is_cuda(),
              "ihc_boundary_h3072_hc4_bf16 requires CUDA tensors");
  TORCH_CHECK(residual.is_contiguous() && residual.dim() == 3 &&
                  residual.size(1) == 4 && residual.size(2) == 3072 &&
                  residual.scalar_type() == at::kBFloat16,
              "ihc_boundary_h3072_hc4_bf16 expects contiguous BF16 residual [T, 4, 3072]");
  const int64_t num_tokens = residual.size(0);
  if (num_tokens <= 0) {
    return;
  }
  TORCH_CHECK(weight.is_contiguous() && weight.scalar_type() == at::kFloat &&
                  weight.dim() == 2 && weight.size(0) == 8 && weight.size(1) == 12288,
              "ihc_boundary_h3072_hc4_bf16 expects FP32 weight [8, 12288]");
  TORCH_CHECK(hc_scale.is_contiguous() && hc_scale.scalar_type() == at::kFloat &&
                  hc_scale.numel() == 2 &&
                  hc_base.is_contiguous() && hc_base.scalar_type() == at::kFloat &&
                  hc_base.numel() == 8,
              "ihc_boundary_h3072_hc4_bf16 expects FP32 scale[2] and base[8]");
  TORCH_CHECK(hidden_out.is_contiguous() && hidden_out.scalar_type() == at::kBFloat16 &&
                  hidden_out.dim() == 2 && hidden_out.size(0) == num_tokens &&
                  hidden_out.size(1) == 3072 &&
                  post_out.is_contiguous() && post_out.scalar_type() == at::kFloat &&
                  post_out.dim() == 2 && post_out.size(0) == num_tokens &&
                  post_out.size(1) == 4,
              "ihc_boundary_h3072_hc4_bf16 output tensor shape/dtype mismatch");

  const uint4* x_ptr = nullptr;
  const float* post_in_ptr = nullptr;
  uint4* res_out_ptr = nullptr;
  if (x.has_value() && x->defined()) {
    TORCH_CHECK(post.has_value() && post->defined(),
                "ihc_boundary_h3072_hc4_bf16 requires post when x is provided");
    TORCH_CHECK(x->is_cuda() && x->is_contiguous() &&
                    x->scalar_type() == at::kBFloat16 &&
                    x->dim() == 2 && x->size(0) == num_tokens && x->size(1) == 3072,
                "ihc_boundary_h3072_hc4_bf16 expects contiguous BF16 x [T, 3072]");
    TORCH_CHECK(post->is_cuda() && post->is_contiguous() &&
                    post->scalar_type() == at::kFloat &&
                    post->dim() == 2 && post->size(0) == num_tokens && post->size(1) == 4,
                "ihc_boundary_h3072_hc4_bf16 expects contiguous FP32 post [T, 4]");
    x_ptr = reinterpret_cast<const uint4*>(x->data_ptr());
    post_in_ptr = post->data_ptr<float>();
    if (residual_out.has_value() && residual_out->defined()) {
      TORCH_CHECK(residual_out->is_cuda() && residual_out->is_contiguous() &&
                      residual_out->scalar_type() == at::kBFloat16 &&
                      residual_out->sizes() == residual.sizes(),
                  "ihc_boundary_h3072_hc4_bf16 expects contiguous BF16 residual_out [T, 4, 3072]");
      res_out_ptr = reinterpret_cast<uint4*>(residual_out->data_ptr());
    }
  }

  const uint4* norm_w_ptr = nullptr;
  if (norm_weight.has_value() && norm_weight->defined()) {
    TORCH_CHECK(norm_weight->is_cuda() && norm_weight->is_contiguous() &&
                    norm_weight->scalar_type() == at::kBFloat16 &&
                    norm_weight->numel() == 3072,
                "ihc_boundary_h3072_hc4_bf16 expects contiguous BF16 norm_weight [3072]");
    norm_w_ptr = reinterpret_cast<const uint4*>(norm_weight->data_ptr());
  }

  uintptr_t align_mask = reinterpret_cast<uintptr_t>(residual.data_ptr()) |
                         reinterpret_cast<uintptr_t>(weight.data_ptr()) |
                         reinterpret_cast<uintptr_t>(hc_base.data_ptr()) |
                         reinterpret_cast<uintptr_t>(hidden_out.data_ptr()) |
                         reinterpret_cast<uintptr_t>(post_out.data_ptr());
  if (x_ptr != nullptr) {
    align_mask |= reinterpret_cast<uintptr_t>(x_ptr) |
                  reinterpret_cast<uintptr_t>(post_in_ptr);
    if (res_out_ptr != nullptr) {
      align_mask |= reinterpret_cast<uintptr_t>(res_out_ptr);
    }
  }
  if (norm_w_ptr != nullptr) {
    align_mask |= reinterpret_cast<uintptr_t>(norm_w_ptr);
  }
  TORCH_CHECK((align_mask & 15u) == 0u,
              "ihc_boundary_h3072_hc4_bf16 requires 16-byte aligned pointers");

  const c10::cuda::CUDAGuard guard(residual.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  ihc_boundary_h3072_hc4_bf16_kernel<false><<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
      reinterpret_cast<const uint4*>(residual.data_ptr()),
      x_ptr,
      post_in_ptr,
      weight.data_ptr<float>(),
      hc_scale.data_ptr<float>(),
      hc_base.data_ptr<float>(),
      norm_w_ptr,
      res_out_ptr,
      reinterpret_cast<uint4*>(hidden_out.data_ptr()),
      post_out.data_ptr<float>(),
      nullptr,
      nullptr,
      static_cast<float>(magnitude),
      static_cast<float>(hc_eps),
      static_cast<float>(post_eps),
      static_cast<float>(rms_eps),
      static_cast<float>(variance_eps),
      round_before_norm);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ihc_boundary_h3072_hc4_fp8_bf16(
    const at::Tensor& residual,
    const c10::optional<at::Tensor>& x,
    const c10::optional<at::Tensor>& post,
    const at::Tensor& weight,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_weight,
    double magnitude,
    double hc_eps,
    double post_eps,
    double rms_eps,
    double variance_eps,
    bool round_before_norm,
    const c10::optional<at::Tensor>& residual_out,
    const c10::optional<at::Tensor>& hidden_out,
    at::Tensor& post_out,
    at::Tensor& out_fp8,
    at::Tensor& scale_out) {
  TORCH_CHECK(residual.is_cuda() && weight.is_cuda() &&
                  hc_scale.is_cuda() && hc_base.is_cuda() &&
                  norm_weight.is_cuda() && post_out.is_cuda() &&
                  out_fp8.is_cuda() && scale_out.is_cuda(),
              "ihc_boundary_h3072_hc4_fp8_bf16 requires CUDA tensors");
  TORCH_CHECK(residual.is_contiguous() && residual.dim() == 3 &&
                  residual.size(1) == 4 && residual.size(2) == 3072 &&
                  residual.scalar_type() == at::kBFloat16,
              "ihc_boundary_h3072_hc4_fp8_bf16 expects contiguous BF16 residual [T, 4, 3072]");
  const int64_t num_tokens = residual.size(0);
  if (num_tokens <= 0) {
    return;
  }
  TORCH_CHECK(weight.is_contiguous() && weight.scalar_type() == at::kFloat &&
                  weight.dim() == 2 && weight.size(0) == 8 && weight.size(1) == 12288,
              "ihc_boundary_h3072_hc4_fp8_bf16 expects FP32 weight [8, 12288]");
  TORCH_CHECK(hc_scale.is_contiguous() && hc_scale.scalar_type() == at::kFloat &&
                  hc_scale.numel() == 2 &&
                  hc_base.is_contiguous() && hc_base.scalar_type() == at::kFloat &&
                  hc_base.numel() == 8,
              "ihc_boundary_h3072_hc4_fp8_bf16 expects FP32 scale[2] and base[8]");
  TORCH_CHECK(norm_weight.is_contiguous() && norm_weight.scalar_type() == at::kBFloat16 &&
                  norm_weight.numel() == 3072,
              "ihc_boundary_h3072_hc4_fp8_bf16 expects contiguous BF16 norm_weight [3072]");
  TORCH_CHECK(post_out.is_contiguous() && post_out.scalar_type() == at::kFloat &&
                  post_out.dim() == 2 && post_out.size(0) == num_tokens &&
                  post_out.size(1) == 4 &&
                  out_fp8.is_contiguous() && out_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  out_fp8.dim() == 2 && out_fp8.size(0) == num_tokens &&
                  out_fp8.size(1) == 3072 &&
                  (reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) & 7u) == 0u &&
                  scale_out.is_contiguous() && scale_out.scalar_type() == at::kFloat &&
                  scale_out.numel() == num_tokens,
              "ihc_boundary_h3072_hc4_fp8_bf16 output tensor shape/dtype mismatch");

  uint4* hidden_out_ptr = nullptr;
  if (hidden_out.has_value() && hidden_out->defined()) {
    TORCH_CHECK(hidden_out->is_cuda() && hidden_out->is_contiguous() &&
                    hidden_out->scalar_type() == at::kBFloat16 &&
                    hidden_out->dim() == 2 && hidden_out->size(0) == num_tokens &&
                    hidden_out->size(1) == 3072,
                "ihc_boundary_h3072_hc4_fp8_bf16 invalid optional hidden_out");
    hidden_out_ptr = reinterpret_cast<uint4*>(hidden_out->data_ptr());
  }

  const uint4* x_ptr = nullptr;
  const float* post_in_ptr = nullptr;
  uint4* res_out_ptr = nullptr;
  if (x.has_value() && x->defined()) {
    TORCH_CHECK(post.has_value() && post->defined(),
                "ihc_boundary_h3072_hc4_fp8_bf16 requires post when x is provided");
    TORCH_CHECK(x->is_cuda() && x->is_contiguous() &&
                    x->scalar_type() == at::kBFloat16 &&
                    x->dim() == 2 && x->size(0) == num_tokens && x->size(1) == 3072,
                "ihc_boundary_h3072_hc4_fp8_bf16 expects contiguous BF16 x [T, 3072]");
    TORCH_CHECK(post->is_cuda() && post->is_contiguous() &&
                    post->scalar_type() == at::kFloat &&
                    post->dim() == 2 && post->size(0) == num_tokens && post->size(1) == 4,
                "ihc_boundary_h3072_hc4_fp8_bf16 expects contiguous FP32 post [T, 4]");
    x_ptr = reinterpret_cast<const uint4*>(x->data_ptr());
    post_in_ptr = post->data_ptr<float>();
    if (residual_out.has_value() && residual_out->defined()) {
      TORCH_CHECK(residual_out->is_cuda() && residual_out->is_contiguous() &&
                      residual_out->scalar_type() == at::kBFloat16 &&
                      residual_out->sizes() == residual.sizes(),
                  "ihc_boundary_h3072_hc4_fp8_bf16 expects contiguous BF16 residual_out [T, 4, 3072]");
      res_out_ptr = reinterpret_cast<uint4*>(residual_out->data_ptr());
    }
  }

  const uint4* norm_w_ptr = reinterpret_cast<const uint4*>(norm_weight.data_ptr());
  uintptr_t align_mask = reinterpret_cast<uintptr_t>(residual.data_ptr()) |
                         reinterpret_cast<uintptr_t>(weight.data_ptr()) |
                         reinterpret_cast<uintptr_t>(hc_base.data_ptr()) |
                         reinterpret_cast<uintptr_t>(norm_w_ptr) |
                         reinterpret_cast<uintptr_t>(post_out.data_ptr());
  if (hidden_out_ptr != nullptr) {
    align_mask |= reinterpret_cast<uintptr_t>(hidden_out_ptr);
  }
  if (x_ptr != nullptr) {
    align_mask |= reinterpret_cast<uintptr_t>(x_ptr) |
                  reinterpret_cast<uintptr_t>(post_in_ptr);
    if (res_out_ptr != nullptr) {
      align_mask |= reinterpret_cast<uintptr_t>(res_out_ptr);
    }
  }
  TORCH_CHECK((align_mask & 15u) == 0u,
              "ihc_boundary_h3072_hc4_fp8_bf16 requires 16-byte aligned pointers");

  const c10::cuda::CUDAGuard guard(residual.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  ihc_boundary_h3072_hc4_bf16_kernel<true><<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
      reinterpret_cast<const uint4*>(residual.data_ptr()),
      x_ptr,
      post_in_ptr,
      weight.data_ptr<float>(),
      hc_scale.data_ptr<float>(),
      hc_base.data_ptr<float>(),
      norm_w_ptr,
      res_out_ptr,
      hidden_out_ptr,
      post_out.data_ptr<float>(),
      reinterpret_cast<uint2*>(out_fp8.data_ptr()),
      scale_out.data_ptr<float>(),
      static_cast<float>(magnitude),
      static_cast<float>(hc_eps),
      static_cast<float>(post_eps),
      static_cast<float>(rms_eps),
      static_cast<float>(variance_eps),
      round_before_norm);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void roce_split_allreduce_rmsnorm_bf16(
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
              "roce_split_allreduce_rmsnorm_bf16 requires CUDA tensors");
  TORCH_CHECK(inp.scalar_type() == at::kBFloat16 &&
                  weight.scalar_type() == at::kBFloat16 &&
                  norm_out.scalar_type() == at::kBFloat16,
              "roce_split_allreduce_rmsnorm_bf16 expects BF16 tensors");
  TORCH_CHECK(inp.is_contiguous() && weight.is_contiguous() && norm_out.is_contiguous() &&
                  counters.is_contiguous() && counters.scalar_type() == at::kInt,
              "roce_split_allreduce_rmsnorm_bf16 expects contiguous inputs");
  TORCH_CHECK(inp.dim() == 2 && inp.size(1) == 3072 &&
                  weight.numel() == 3072 && norm_out.sizes() == inp.sizes(),
              "roce_split_allreduce_rmsnorm_bf16 expects [T, 3072] BF16 shape");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
                reinterpret_cast<uintptr_t>(weight.data_ptr()) |
                reinterpret_cast<uintptr_t>(norm_out.data_ptr())) & 15u) == 0u,
              "roce_split_allreduce_rmsnorm_bf16 requires 16-byte aligned pointers");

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
                "roce_split_allreduce_rmsnorm_bf16 invalid residual tensor");
    res_ptr = static_cast<const uint8_t*>(residual->data_ptr());
  }

  uint8_t* res_out_ptr = nullptr;
  if (residual_out.has_value() && residual_out->defined()) {
    TORCH_CHECK(residual_out->is_cuda() && residual_out->is_contiguous() &&
                    residual_out->scalar_type() == at::kBFloat16 &&
                    residual_out->sizes() == inp.sizes() &&
                    (reinterpret_cast<uintptr_t>(residual_out->data_ptr()) & 15u) == 0u,
                "roce_split_allreduce_rmsnorm_bf16 invalid residual_out tensor");
    res_out_ptr = static_cast<uint8_t*>(residual_out->data_ptr());
  }

  TORCH_CHECK(grid_x >= 1 && (grid_x & (grid_x - 1)) == 0,
              "roce_split_allreduce_rmsnorm_bf16 requires power-of-two grid_x");
  TORCH_CHECK(world_size >= 2 && world_size * hca_count <= 32,
              "roce_split_allreduce_rmsnorm_bf16 requires world_size * hca_count <= 32");
  TORCH_CHECK(num_rows <= INT32_MAX && slot_bytes > 0 && slot_bytes <= INT32_MAX &&
                  num_rows * 6144LL <= slot_bytes,
              "roce_split_allreduce_rmsnorm_bf16 payload exceeds slot_bytes");

  const c10::cuda::CUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  roce_split_stage_bf16_kernel<<<static_cast<unsigned int>(grid_x), 256, 0, stream>>>(
      static_cast<const uint8_t*>(inp.data_ptr()),
      counters.data_ptr<int32_t>(),
      region_base,
      static_cast<int32_t>(num_rows),
      static_cast<int32_t>(send_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(stage_index),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(grid_x),
      static_cast<int32_t>(single_lane_max_bytes));
  roce_split_wait_kernel<<<1, 32, 0, stream>>>(
      counters.data_ptr<int32_t>(),
      region_base,
      static_cast<int32_t>(num_rows),
      static_cast<int32_t>(flag_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(arrival_index),
      static_cast<int32_t>(world_size),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots),
      static_cast<int32_t>(flag_stride),
      static_cast<int32_t>(hca_count),
      static_cast<int32_t>(neighbor_lanes),
      ring4 ? 1 : 0,
      static_cast<int32_t>(single_lane_max_bytes));
  roce_split_reduce_rmsnorm_bf16_kernel<<<static_cast<unsigned int>(grid_x), 384, 0, stream>>>(
      static_cast<const uint8_t*>(inp.data_ptr()),
      res_ptr,
      static_cast<const uint8_t*>(weight.data_ptr()),
      static_cast<uint8_t*>(norm_out.data_ptr()),
      res_out_ptr,
      counters.data_ptr<int32_t>(),
      region_base,
      static_cast<int32_t>(num_rows),
      static_cast<int32_t>(recv_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(tail_index),
      static_cast<int32_t>(grid_x),
      static_cast<int32_t>(world_size),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dfly_local_add_top2_bf16(
    const at::Tensor& base_logits,
    const at::Tensor& delta_logits,
    double scale,
    int64_t vocab_start,
    int64_t valid_vocab,
    at::Tensor& pack_out) {
  TORCH_CHECK(base_logits.is_cuda() && delta_logits.is_cuda() && pack_out.is_cuda(),
              "dfly_local_add_top2_bf16 requires CUDA tensors");
  TORCH_CHECK(base_logits.scalar_type() == at::kBFloat16 &&
                  delta_logits.scalar_type() == at::kBFloat16 &&
                  pack_out.scalar_type() == at::kFloat,
              "dfly_local_add_top2_bf16 expects BF16 inputs and FP32 pack_out");
  TORCH_CHECK(base_logits.dim() == 2 && delta_logits.dim() == 2 &&
                  base_logits.sizes() == delta_logits.sizes() &&
                  base_logits.stride(1) == 1 && delta_logits.stride(1) == 1,
              "dfly_local_add_top2_bf16 expects row-major [B, V_local] BF16 logits");
  const int64_t batch = base_logits.size(0);
  if (batch <= 0) {
    return;
  }
  const int64_t local_vocab = base_logits.size(1);
  TORCH_CHECK(pack_out.is_contiguous() && pack_out.dim() == 2 &&
                  pack_out.size(0) == batch && pack_out.size(1) == 4 &&
                  (reinterpret_cast<uintptr_t>(pack_out.data_ptr()) & 15u) == 0u,
              "dfly_local_add_top2_bf16 expects 16B-aligned contiguous FP32 pack_out [B, 4]");
  const int32_t eff_valid =
      static_cast<int32_t>(std::max<int64_t>(0, std::min<int64_t>(local_vocab, valid_vocab)));

  const c10::cuda::CUDAGuard guard(base_logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dfly_local_add_top2_bf16_kernel<<<static_cast<unsigned int>(batch), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(base_logits.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(delta_logits.data_ptr()),
      pack_out.data_ptr<float>(),
      base_logits.stride(0),
      delta_logits.stride(0),
      static_cast<float>(scale),
      static_cast<int32_t>(vocab_start),
      eff_valid);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dfly_combine_top2_pack(
    const at::Tensor& gathered_pack,
    const at::Tensor& active,
    int64_t step,
    at::Tensor& previous_out,
    at::Tensor& draft_tokens_out,
    const c10::optional<at::Tensor>& top2_id_out,
    const c10::optional<at::Tensor>& top2_margin_out) {
  TORCH_CHECK(gathered_pack.is_cuda() && active.is_cuda() &&
                  previous_out.is_cuda() && draft_tokens_out.is_cuda(),
              "dfly_combine_top2_pack requires CUDA tensors");
  TORCH_CHECK(gathered_pack.dim() == 2 && gathered_pack.stride(1) == 1 &&
                  gathered_pack.scalar_type() == at::kFloat &&
                  (gathered_pack.size(1) % 4 == 0),
              "dfly_combine_top2_pack expects [B, 4*TP] FP32 gathered_pack");
  const int64_t batch = gathered_pack.size(0);
  if (batch <= 0) {
    return;
  }
  const int32_t tp_size = static_cast<int32_t>(gathered_pack.size(1) / 4);
  TORCH_CHECK(active.is_contiguous() && active.numel() >= batch && active.element_size() == 1,
              "dfly_combine_top2_pack expects contiguous bool/uint8 active [B]");
  TORCH_CHECK(previous_out.is_contiguous() && previous_out.numel() == batch &&
                  previous_out.scalar_type() == at::kLong,
              "dfly_combine_top2_pack expects contiguous int64 previous_out [B]");
  TORCH_CHECK(draft_tokens_out.dim() == 2 && draft_tokens_out.stride(1) == 1 &&
                  draft_tokens_out.size(0) >= batch && step >= 0 &&
                  step < draft_tokens_out.size(1) &&
                  draft_tokens_out.scalar_type() == at::kLong,
              "dfly_combine_top2_pack invalid draft_tokens_out / step");

  int64_t* top2_id_ptr = nullptr;
  int64_t top2_stride0 = 0;
  if (top2_id_out.has_value() && top2_id_out->defined()) {
    TORCH_CHECK(top2_id_out->is_cuda() && top2_id_out->dim() == 2 &&
                    top2_id_out->stride(1) == 1 && top2_id_out->size(0) >= batch &&
                    step < top2_id_out->size(1) && top2_id_out->scalar_type() == at::kLong,
                "dfly_combine_top2_pack invalid top2_id_out");
    top2_id_ptr = top2_id_out->data_ptr<int64_t>();
    top2_stride0 = top2_id_out->stride(0);
  }
  float* top2_margin_ptr = nullptr;
  if (top2_margin_out.has_value() && top2_margin_out->defined()) {
    TORCH_CHECK(top2_margin_out->is_cuda() && top2_margin_out->dim() == 2 &&
                    top2_margin_out->stride(1) == 1 && top2_margin_out->size(0) >= batch &&
                    step < top2_margin_out->size(1) &&
                    top2_margin_out->scalar_type() == at::kFloat,
                "dfly_combine_top2_pack invalid top2_margin_out");
    top2_margin_ptr = top2_margin_out->data_ptr<float>();
    if (top2_stride0 == 0) {
      top2_stride0 = top2_margin_out->stride(0);
    } else {
      TORCH_CHECK(top2_margin_out->stride(0) == top2_stride0,
                  "dfly_combine_top2_pack top2 stride mismatch");
    }
  }

  const c10::cuda::CUDAGuard guard(gathered_pack.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int blocks = static_cast<unsigned int>((batch + 63) / 64);
  dfly_combine_top2_pack_kernel<<<blocks, 64, 0, stream>>>(
      gathered_pack.data_ptr<float>(),
      static_cast<const uint8_t*>(active.data_ptr()),
      previous_out.data_ptr<int64_t>(),
      draft_tokens_out.data_ptr<int64_t>(),
      top2_id_ptr,
      top2_margin_ptr,
      batch,
      gathered_pack.stride(0),
      draft_tokens_out.stride(0),
      top2_stride0,
      tp_size,
      static_cast<int32_t>(step));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dfly_extract_alt1_top2_pack(
    const at::Tensor& gathered_pack,
    const at::Tensor& active,
    at::Tensor& alt1_id_out,
    at::Tensor& alt1_margin_out,
    const c10::optional<at::Tensor>& alt1_top2_id_out) {
  TORCH_CHECK(gathered_pack.is_cuda() && active.is_cuda() &&
                  alt1_id_out.is_cuda() && alt1_margin_out.is_cuda(),
              "dfly_extract_alt1_top2_pack requires CUDA tensors");
  TORCH_CHECK(gathered_pack.dim() == 2 && gathered_pack.stride(1) == 1 &&
                  gathered_pack.scalar_type() == at::kFloat &&
                  gathered_pack.size(1) > 0 && (gathered_pack.size(1) % 4 == 0),
              "dfly_extract_alt1_top2_pack expects [B, 4*TP] FP32 gathered_pack");
  const int64_t batch = gathered_pack.size(0);
  if (batch <= 0) {
    return;
  }
  const int32_t tp_size = static_cast<int32_t>(gathered_pack.size(1) / 4);
  TORCH_CHECK(active.is_contiguous() && active.numel() >= batch && active.element_size() == 1,
              "dfly_extract_alt1_top2_pack expects contiguous bool/uint8 active [B]");
  TORCH_CHECK(alt1_id_out.is_contiguous() && alt1_id_out.numel() >= batch &&
                  alt1_id_out.scalar_type() == at::kLong &&
                  alt1_margin_out.is_contiguous() && alt1_margin_out.numel() >= batch &&
                  alt1_margin_out.scalar_type() == at::kFloat,
              "dfly_extract_alt1_top2_pack invalid alt1 outputs");
  int64_t* alt1_top2_ptr = nullptr;
  if (alt1_top2_id_out.has_value() && alt1_top2_id_out->defined()) {
    TORCH_CHECK(alt1_top2_id_out->is_cuda() &&
                    alt1_top2_id_out->device() == gathered_pack.device() &&
                    alt1_top2_id_out->is_contiguous() &&
                    alt1_top2_id_out->numel() >= batch &&
                    alt1_top2_id_out->scalar_type() == at::kLong,
                "dfly_extract_alt1_top2_pack invalid alt1_top2_id_out");
    alt1_top2_ptr = alt1_top2_id_out->data_ptr<int64_t>();
  }
  const c10::cuda::CUDAGuard guard(gathered_pack.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int blocks = static_cast<unsigned int>((batch + 63) / 64);
  dfly_extract_alt1_top2_pack_kernel<<<blocks, 64, 0, stream>>>(
      gathered_pack.data_ptr<float>(),
      static_cast<const uint8_t*>(active.data_ptr()),
      alt1_id_out.data_ptr<int64_t>(),
      alt1_margin_out.data_ptr<float>(),
      alt1_top2_ptr,
      batch,
      gathered_pack.stride(0),
      tp_size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dfly_combine_top8_bush_step0_pack(
    const at::Tensor& gathered_pack,
    const at::Tensor& active,
    int64_t step,
    at::Tensor& previous_out,
    at::Tensor& draft_tokens_out,
    const c10::optional<at::Tensor>& top2_id_out,
    const c10::optional<at::Tensor>& top2_margin_out,
    at::Tensor& top3_id_out,
    at::Tensor& top3_margin_out) {
  TORCH_CHECK(gathered_pack.is_cuda() && active.is_cuda() &&
                  previous_out.is_cuda() && draft_tokens_out.is_cuda() &&
                  top3_id_out.is_cuda() && top3_margin_out.is_cuda(),
              "dfly_combine_top8_bush_step0_pack requires CUDA tensors");
  TORCH_CHECK(gathered_pack.dim() == 2 && gathered_pack.stride(1) == 1 &&
                  gathered_pack.scalar_type() == at::kFloat &&
                  gathered_pack.size(1) > 0 && (gathered_pack.size(1) % 16 == 0),
              "dfly_combine_top8_bush_step0_pack expects [B, 16*TP] FP32 gathered_pack");
  const int64_t batch = gathered_pack.size(0);
  if (batch <= 0) {
    return;
  }
  const int32_t tp_size = static_cast<int32_t>(gathered_pack.size(1) / 16);
  TORCH_CHECK(active.is_contiguous() && active.numel() >= batch && active.element_size() == 1,
              "dfly_combine_top8_bush_step0_pack invalid active");
  TORCH_CHECK(previous_out.is_contiguous() && previous_out.numel() == batch &&
                  previous_out.scalar_type() == at::kLong &&
                  draft_tokens_out.dim() == 2 && draft_tokens_out.stride(1) == 1 &&
                  draft_tokens_out.size(0) >= batch && step >= 0 &&
                  step < draft_tokens_out.size(1) &&
                  draft_tokens_out.scalar_type() == at::kLong,
              "dfly_combine_top8_bush_step0_pack invalid previous/draft_tokens");
  TORCH_CHECK(top3_id_out.is_contiguous() && top3_id_out.numel() >= batch &&
                  top3_id_out.scalar_type() == at::kLong &&
                  top3_margin_out.is_contiguous() && top3_margin_out.numel() >= batch &&
                  top3_margin_out.scalar_type() == at::kFloat,
              "dfly_combine_top8_bush_step0_pack invalid top3 outputs");

  int64_t* top2_id_ptr = nullptr;
  int64_t top2_stride0 = 0;
  if (top2_id_out.has_value() && top2_id_out->defined()) {
    TORCH_CHECK(top2_id_out->is_cuda() && top2_id_out->dim() == 2 &&
                    top2_id_out->stride(1) == 1 && top2_id_out->size(0) >= batch &&
                    step < top2_id_out->size(1) && top2_id_out->scalar_type() == at::kLong,
                "dfly_combine_top8_bush_step0_pack invalid top2_id_out");
    top2_id_ptr = top2_id_out->data_ptr<int64_t>();
    top2_stride0 = top2_id_out->stride(0);
  }
  float* top2_margin_ptr = nullptr;
  if (top2_margin_out.has_value() && top2_margin_out->defined()) {
    TORCH_CHECK(top2_margin_out->is_cuda() && top2_margin_out->dim() == 2 &&
                    top2_margin_out->stride(1) == 1 && top2_margin_out->size(0) >= batch &&
                    step < top2_margin_out->size(1) &&
                    top2_margin_out->scalar_type() == at::kFloat,
                "dfly_combine_top8_bush_step0_pack invalid top2_margin_out");
    top2_margin_ptr = top2_margin_out->data_ptr<float>();
    if (top2_stride0 == 0) {
      top2_stride0 = top2_margin_out->stride(0);
    } else {
      TORCH_CHECK(top2_margin_out->stride(0) == top2_stride0,
                  "dfly_combine_top8_bush_step0_pack top2 stride mismatch");
    }
  }

  const c10::cuda::CUDAGuard guard(gathered_pack.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dfly_combine_top8_bush_step0_pack_kernel<<<static_cast<unsigned int>(batch), 32, 0, stream>>>(
      gathered_pack.data_ptr<float>(),
      static_cast<const uint8_t*>(active.data_ptr()),
      previous_out.data_ptr<int64_t>(),
      draft_tokens_out.data_ptr<int64_t>(),
      top2_id_ptr,
      top2_margin_ptr,
      top3_id_out.data_ptr<int64_t>(),
      top3_margin_out.data_ptr<float>(),
      gathered_pack.stride(0),
      draft_tokens_out.stride(0),
      top2_stride0,
      tp_size,
      static_cast<int32_t>(step));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dfly_update_step1_phase_gate(
    const at::Tensor& active,
    const at::Tensor& idx_mapping,
    const at::Tensor& next_prefill_lens,
    const c10::optional<at::Tensor>& alive_in,
    bool gate_enable,
    at::Tensor& flag_out) {
  TORCH_CHECK(active.is_cuda() && idx_mapping.is_cuda() &&
                  next_prefill_lens.is_cuda() && flag_out.is_cuda(),
              "dfly_update_step1_phase_gate requires CUDA tensors");
  const auto dev = active.device();
  TORCH_CHECK(idx_mapping.device() == dev && next_prefill_lens.device() == dev &&
                  flag_out.device() == dev,
              "dfly_update_step1_phase_gate requires all tensors on the same CUDA device");
  const int64_t batch = active.numel();
  TORCH_CHECK(active.is_contiguous() && active.element_size() == 1 &&
                  idx_mapping.is_contiguous() && idx_mapping.numel() >= batch &&
                  (idx_mapping.scalar_type() == at::kInt || idx_mapping.scalar_type() == at::kLong) &&
                  next_prefill_lens.is_contiguous() &&
                  (next_prefill_lens.scalar_type() == at::kInt ||
                   next_prefill_lens.scalar_type() == at::kLong) &&
                  flag_out.is_contiguous() && flag_out.numel() >= 1 &&
                  flag_out.scalar_type() == at::kInt,
              "dfly_update_step1_phase_gate invalid tensor shapes/dtypes");
  const int32_t* alive_ptr = nullptr;
  if (alive_in.has_value() && alive_in->defined()) {
    TORCH_CHECK(alive_in->is_cuda() && alive_in->device() == dev &&
                    alive_in->is_contiguous() && alive_in->numel() >= 1 &&
                    alive_in->scalar_type() == at::kInt,
                "dfly_update_step1_phase_gate invalid alive_in");
    alive_ptr = alive_in->data_ptr<int32_t>();
  }
  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dfly_update_step1_phase_gate_kernel<<<1u, 32, 0, stream>>>(
      static_cast<const uint8_t*>(active.data_ptr()),
      idx_mapping.data_ptr(),
      next_prefill_lens.data_ptr(),
      alive_ptr,
      flag_out.data_ptr<int32_t>(),
      static_cast<int32_t>(batch),
      static_cast<int32_t>(next_prefill_lens.numel()),
      static_cast<int32_t>(flag_out.numel()),
      idx_mapping.scalar_type() == at::kLong,
      next_prefill_lens.scalar_type() == at::kLong,
      gate_enable);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dfly_combine_top8_prob_bush_pack(
    const at::Tensor& gathered_pack,
    const at::Tensor& active,
    const at::Tensor& idx_mapping,
    const at::Tensor& temperatures,
    const at::Tensor& seeds,
    const at::Tensor& anchors,
    int64_t step,
    double temp_scale,
    bool prob_enable,
    at::Tensor& previous_out,
    at::Tensor& draft_tokens_out,
    const c10::optional<at::Tensor>& top2_id_out,
    const c10::optional<at::Tensor>& top2_margin_out,
    const c10::optional<at::Tensor>& top3_id_out,
    const c10::optional<at::Tensor>& top3_margin_out,
    at::Tensor& sparse_ids_out,
    at::Tensor& sparse_probs_out,
    at::Tensor& sparse_chosen_prob_out,
    at::Tensor& sparse_chosen_id_out) {
  TORCH_CHECK(gathered_pack.is_cuda() && active.is_cuda() && idx_mapping.is_cuda() &&
                  temperatures.is_cuda() && seeds.is_cuda() && anchors.is_cuda() &&
                  previous_out.is_cuda() && draft_tokens_out.is_cuda() &&
                  sparse_ids_out.is_cuda() && sparse_probs_out.is_cuda() &&
                  sparse_chosen_prob_out.is_cuda() && sparse_chosen_id_out.is_cuda(),
              "dfly_combine_top8_prob_bush_pack requires CUDA tensors");
  const auto dev = gathered_pack.device();
  TORCH_CHECK(active.device() == dev && idx_mapping.device() == dev &&
                  temperatures.device() == dev && seeds.device() == dev &&
                  anchors.device() == dev && previous_out.device() == dev &&
                  draft_tokens_out.device() == dev && sparse_ids_out.device() == dev &&
                  sparse_probs_out.device() == dev && sparse_chosen_prob_out.device() == dev &&
                  sparse_chosen_id_out.device() == dev,
              "dfly_combine_top8_prob_bush_pack requires all tensors on the same CUDA device");
  TORCH_CHECK(gathered_pack.dim() == 2 && gathered_pack.stride(1) == 1 &&
                  gathered_pack.scalar_type() == at::kFloat &&
                  gathered_pack.size(1) > 0 && (gathered_pack.size(1) % 16 == 0),
              "dfly_combine_top8_prob_bush_pack expects [B, 16*TP] FP32 gathered_pack");
  TORCH_CHECK(sparse_ids_out.is_contiguous() && sparse_ids_out.dim() == 3 &&
                  sparse_ids_out.size(2) == 8 && sparse_ids_out.scalar_type() == at::kInt &&
                  sparse_probs_out.is_contiguous() && sparse_probs_out.sizes() == sparse_ids_out.sizes() &&
                  sparse_probs_out.scalar_type() == at::kFloat &&
                  sparse_chosen_prob_out.is_contiguous() && sparse_chosen_prob_out.dim() == 2 &&
                  sparse_chosen_prob_out.size(0) == sparse_ids_out.size(0) &&
                  sparse_chosen_prob_out.size(1) == sparse_ids_out.size(1) &&
                  sparse_chosen_prob_out.scalar_type() == at::kFloat &&
                  sparse_chosen_id_out.is_contiguous() &&
                  sparse_chosen_id_out.sizes() == sparse_chosen_prob_out.sizes() &&
                  sparse_chosen_id_out.scalar_type() == at::kInt,
              "dfly_combine_top8_prob_bush_pack invalid sparse outputs");
  const int64_t batch = gathered_pack.size(0);
  if (batch <= 0) {
    return;
  }
  const int32_t tp_size = static_cast<int32_t>(gathered_pack.size(1) / 16);
  TORCH_CHECK(active.is_contiguous() && active.numel() >= batch && active.element_size() == 1,
              "dfly_combine_top8_prob_bush_pack invalid active");
  TORCH_CHECK(idx_mapping.is_contiguous() && idx_mapping.numel() >= batch &&
                  (idx_mapping.scalar_type() == at::kInt || idx_mapping.scalar_type() == at::kLong),
              "dfly_combine_top8_prob_bush_pack invalid idx_mapping");
  const int64_t max_state_reqs = std::min<int64_t>(
      sparse_ids_out.size(0),
      std::min<int64_t>(temperatures.numel(), seeds.numel()));
  const int64_t max_steps = sparse_ids_out.size(1);
  TORCH_CHECK(temperatures.is_contiguous() && temperatures.scalar_type() == at::kFloat &&
                  seeds.is_contiguous() && seeds.scalar_type() == at::kLong &&
                  anchors.is_contiguous() && anchors.scalar_type() == at::kLong &&
                  anchors.numel() >= batch,
              "dfly_combine_top8_prob_bush_pack invalid sampling state buffers");
  TORCH_CHECK(previous_out.is_contiguous() && previous_out.numel() == batch &&
                  previous_out.scalar_type() == at::kLong &&
                  draft_tokens_out.dim() == 2 && draft_tokens_out.stride(1) == 1 &&
                  (batch <= 1 || draft_tokens_out.stride(0) > 0) &&
                  draft_tokens_out.size(0) >= batch && step >= 0 &&
                  step < draft_tokens_out.size(1) &&
                  draft_tokens_out.scalar_type() == at::kLong,
              "dfly_combine_top8_prob_bush_pack invalid previous/draft_tokens");

  int64_t* top2_id_ptr = nullptr;
  int64_t top2_stride0 = 0;
  if (top2_id_out.has_value() && top2_id_out->defined()) {
    TORCH_CHECK(top2_id_out->is_cuda() && top2_id_out->device() == dev &&
                    top2_id_out->dim() == 2 && top2_id_out->stride(1) == 1 &&
                    (batch <= 1 || top2_id_out->stride(0) > 0) &&
                    top2_id_out->size(0) >= batch && step < top2_id_out->size(1) &&
                    top2_id_out->scalar_type() == at::kLong,
                "dfly_combine_top8_prob_bush_pack invalid top2_id_out");
    top2_id_ptr = top2_id_out->data_ptr<int64_t>();
    top2_stride0 = top2_id_out->stride(0);
  }
  float* top2_margin_ptr = nullptr;
  if (top2_margin_out.has_value() && top2_margin_out->defined()) {
    TORCH_CHECK(top2_margin_out->is_cuda() && top2_margin_out->device() == dev &&
                    top2_margin_out->dim() == 2 && top2_margin_out->stride(1) == 1 &&
                    (batch <= 1 || top2_margin_out->stride(0) > 0) &&
                    top2_margin_out->size(0) >= batch && step < top2_margin_out->size(1) &&
                    top2_margin_out->scalar_type() == at::kFloat,
                "dfly_combine_top8_prob_bush_pack invalid top2_margin_out");
    top2_margin_ptr = top2_margin_out->data_ptr<float>();
    if (top2_id_ptr == nullptr) {
      top2_stride0 = top2_margin_out->stride(0);
    } else {
      TORCH_CHECK(top2_margin_out->stride(0) == top2_stride0,
                  "dfly_combine_top8_prob_bush_pack top2 stride mismatch");
    }
  }
  int64_t* top3_id_ptr = nullptr;
  if (top3_id_out.has_value() && top3_id_out->defined()) {
    TORCH_CHECK(top3_id_out->is_cuda() && top3_id_out->device() == dev &&
                    top3_id_out->is_contiguous() && top3_id_out->numel() >= batch &&
                    top3_id_out->scalar_type() == at::kLong,
                "dfly_combine_top8_prob_bush_pack invalid top3_id_out");
    top3_id_ptr = top3_id_out->data_ptr<int64_t>();
  }
  float* top3_margin_ptr = nullptr;
  if (top3_margin_out.has_value() && top3_margin_out->defined()) {
    TORCH_CHECK(top3_margin_out->is_cuda() && top3_margin_out->device() == dev &&
                    top3_margin_out->is_contiguous() && top3_margin_out->numel() >= batch &&
                    top3_margin_out->scalar_type() == at::kFloat,
                "dfly_combine_top8_prob_bush_pack invalid top3_margin_out");
    top3_margin_ptr = top3_margin_out->data_ptr<float>();
  }

  const c10::cuda::CUDAGuard guard(gathered_pack.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dfly_combine_top8_prob_bush_pack_kernel<<<static_cast<unsigned int>(batch), 32, 0, stream>>>(
      gathered_pack.data_ptr<float>(),
      static_cast<const uint8_t*>(active.data_ptr()),
      idx_mapping.data_ptr(),
      temperatures.data_ptr<float>(),
      seeds.data_ptr<int64_t>(),
      anchors.data_ptr<int64_t>(),
      previous_out.data_ptr<int64_t>(),
      draft_tokens_out.data_ptr<int64_t>(),
      top2_id_ptr,
      top2_margin_ptr,
      top3_id_ptr,
      top3_margin_ptr,
      sparse_ids_out.data_ptr<int32_t>(),
      sparse_probs_out.data_ptr<float>(),
      sparse_chosen_prob_out.data_ptr<float>(),
      sparse_chosen_id_out.data_ptr<int32_t>(),
      gathered_pack.stride(0),
      draft_tokens_out.stride(0),
      top2_stride0,
      tp_size,
      static_cast<int32_t>(step),
      static_cast<int32_t>(max_state_reqs),
      static_cast<int32_t>(max_steps),
      static_cast<float>(temp_scale),
      idx_mapping.scalar_type() == at::kLong,
      prob_enable);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dfly_local_add_top8_bf16(
    const at::Tensor& base_logits,
    const at::Tensor& delta_logits,
    double scale,
    int64_t vocab_start,
    int64_t valid_vocab,
    at::Tensor& pack_out) {
  TORCH_CHECK(base_logits.is_cuda() && delta_logits.is_cuda() && pack_out.is_cuda(),
              "dfly_local_add_top8_bf16 requires CUDA tensors");
  TORCH_CHECK(base_logits.scalar_type() == at::kBFloat16 &&
                  delta_logits.scalar_type() == at::kBFloat16 &&
                  pack_out.scalar_type() == at::kFloat,
              "dfly_local_add_top8_bf16 expects BF16 inputs and FP32 pack_out");
  TORCH_CHECK(base_logits.dim() == 2 && delta_logits.dim() == 2 &&
                  base_logits.sizes() == delta_logits.sizes() &&
                  base_logits.stride(1) == 1 && delta_logits.stride(1) == 1,
              "dfly_local_add_top8_bf16 expects row-major [B, V_local] BF16 logits");
  const int64_t batch = base_logits.size(0);
  if (batch <= 0) {
    return;
  }
  const int64_t local_vocab = base_logits.size(1);
  TORCH_CHECK(pack_out.is_contiguous() && pack_out.dim() == 2 &&
                  pack_out.size(0) == batch && pack_out.size(1) == 16 &&
                  (reinterpret_cast<uintptr_t>(pack_out.data_ptr()) & 15u) == 0u,
              "dfly_local_add_top8_bf16 expects 16B-aligned contiguous FP32 pack_out [B, 16]");
  const int32_t eff_valid =
      static_cast<int32_t>(std::max<int64_t>(0, std::min<int64_t>(local_vocab, valid_vocab)));

  const c10::cuda::CUDAGuard guard(base_logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dfly_local_add_top8_bf16_kernel<<<static_cast<unsigned int>(batch), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(base_logits.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(delta_logits.data_ptr()),
      pack_out.data_ptr<float>(),
      base_logits.stride(0),
      delta_logits.stride(0),
      static_cast<float>(scale),
      static_cast<int32_t>(vocab_start),
      eff_valid);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dfly_combine_top8_sample_pack(
    const at::Tensor& gathered_pack,
    const at::Tensor& active,
    const at::Tensor& idx_mapping,
    const at::Tensor& temperature,
    const at::Tensor& seeds,
    const at::Tensor& anchors,
    int64_t step,
    double temp_scale,
    bool prob_enable,
    at::Tensor& previous_out,
    at::Tensor& draft_tokens_out,
    const c10::optional<at::Tensor>& top2_id_out,
    const c10::optional<at::Tensor>& top2_margin_out,
    at::Tensor& sparse_ids_out,
    at::Tensor& sparse_probs_out,
    at::Tensor& sparse_chosen_prob_out,
    at::Tensor& sparse_chosen_id_out) {
  TORCH_CHECK(gathered_pack.is_cuda() && active.is_cuda() && idx_mapping.is_cuda() &&
                  temperature.is_cuda() && seeds.is_cuda() && anchors.is_cuda() &&
                  previous_out.is_cuda() && draft_tokens_out.is_cuda() &&
                  sparse_ids_out.is_cuda() && sparse_probs_out.is_cuda() &&
                  sparse_chosen_prob_out.is_cuda() && sparse_chosen_id_out.is_cuda(),
              "dfly_combine_top8_sample_pack requires CUDA tensors");
  TORCH_CHECK(gathered_pack.dim() == 2 && gathered_pack.stride(1) == 1 &&
                  gathered_pack.scalar_type() == at::kFloat &&
                  (gathered_pack.size(1) % 16 == 0),
              "dfly_combine_top8_sample_pack expects [B, 16*TP] FP32 gathered_pack");
  const int64_t batch = gathered_pack.size(0);
  if (batch <= 0) {
    return;
  }
  const int32_t tp_size = static_cast<int32_t>(gathered_pack.size(1) / 16);
  TORCH_CHECK(active.is_contiguous() && active.numel() >= batch && active.element_size() == 1,
              "dfly_combine_top8_sample_pack invalid active");
  TORCH_CHECK(idx_mapping.is_contiguous() && idx_mapping.numel() >= batch &&
                  (idx_mapping.scalar_type() == at::kInt || idx_mapping.scalar_type() == at::kLong),
              "dfly_combine_top8_sample_pack invalid idx_mapping");
  TORCH_CHECK(temperature.is_contiguous() && temperature.scalar_type() == at::kFloat &&
                  seeds.is_contiguous() && seeds.scalar_type() == at::kLong &&
                  anchors.is_contiguous() && anchors.numel() >= batch &&
                  anchors.scalar_type() == at::kLong,
              "dfly_combine_top8_sample_pack invalid sampling state buffers");
  const int32_t max_state_reqs = static_cast<int32_t>(
      std::min<int64_t>({temperature.numel(), seeds.numel(), sparse_ids_out.size(0)}));
  const int32_t max_steps = static_cast<int32_t>(sparse_ids_out.size(1));
  TORCH_CHECK(sparse_ids_out.is_contiguous() && sparse_ids_out.dim() == 3 &&
                  sparse_ids_out.size(2) == 8 && sparse_ids_out.scalar_type() == at::kInt &&
                  sparse_probs_out.is_contiguous() && sparse_probs_out.sizes() == sparse_ids_out.sizes() &&
                  sparse_probs_out.scalar_type() == at::kFloat &&
                  sparse_chosen_prob_out.is_contiguous() && sparse_chosen_prob_out.dim() == 2 &&
                  sparse_chosen_prob_out.size(0) == sparse_ids_out.size(0) &&
                  sparse_chosen_prob_out.size(1) == max_steps &&
                  sparse_chosen_prob_out.scalar_type() == at::kFloat &&
                  sparse_chosen_id_out.is_contiguous() &&
                  sparse_chosen_id_out.sizes() == sparse_chosen_prob_out.sizes() &&
                  sparse_chosen_id_out.scalar_type() == at::kInt,
              "dfly_combine_top8_sample_pack invalid sparse output buffers");
  TORCH_CHECK(previous_out.is_contiguous() && previous_out.numel() == batch &&
                  previous_out.scalar_type() == at::kLong &&
                  draft_tokens_out.dim() == 2 && draft_tokens_out.stride(1) == 1 &&
                  draft_tokens_out.size(0) >= batch && step >= 0 &&
                  step < draft_tokens_out.size(1) &&
                  draft_tokens_out.scalar_type() == at::kLong,
              "dfly_combine_top8_sample_pack invalid draft_tokens_out / previous_out");

  int64_t* top2_id_ptr = nullptr;
  int64_t top2_stride0 = 0;
  if (top2_id_out.has_value() && top2_id_out->defined()) {
    TORCH_CHECK(top2_id_out->is_cuda() && top2_id_out->dim() == 2 &&
                    top2_id_out->stride(1) == 1 && top2_id_out->size(0) >= batch &&
                    step < top2_id_out->size(1) && top2_id_out->scalar_type() == at::kLong,
                "dfly_combine_top8_sample_pack invalid top2_id_out");
    top2_id_ptr = top2_id_out->data_ptr<int64_t>();
    top2_stride0 = top2_id_out->stride(0);
  }
  float* top2_margin_ptr = nullptr;
  if (top2_margin_out.has_value() && top2_margin_out->defined()) {
    TORCH_CHECK(top2_margin_out->is_cuda() && top2_margin_out->dim() == 2 &&
                    top2_margin_out->stride(1) == 1 && top2_margin_out->size(0) >= batch &&
                    step < top2_margin_out->size(1) &&
                    top2_margin_out->scalar_type() == at::kFloat,
                "dfly_combine_top8_sample_pack invalid top2_margin_out");
    top2_margin_ptr = top2_margin_out->data_ptr<float>();
    if (top2_stride0 == 0) {
      top2_stride0 = top2_margin_out->stride(0);
    } else {
      TORCH_CHECK(top2_margin_out->stride(0) == top2_stride0,
                  "dfly_combine_top8_sample_pack top2 stride mismatch");
    }
  }

  const c10::cuda::CUDAGuard guard(gathered_pack.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dfly_combine_top8_sample_pack_kernel<<<static_cast<unsigned int>(batch), 32, 0, stream>>>(
      gathered_pack.data_ptr<float>(),
      static_cast<const uint8_t*>(active.data_ptr()),
      idx_mapping.data_ptr(),
      temperature.data_ptr<float>(),
      seeds.data_ptr<int64_t>(),
      anchors.data_ptr<int64_t>(),
      previous_out.data_ptr<int64_t>(),
      draft_tokens_out.data_ptr<int64_t>(),
      top2_id_ptr,
      top2_margin_ptr,
      sparse_ids_out.data_ptr<int32_t>(),
      sparse_probs_out.data_ptr<float>(),
      sparse_chosen_prob_out.data_ptr<float>(),
      sparse_chosen_id_out.data_ptr<int32_t>(),
      gathered_pack.stride(0),
      draft_tokens_out.stride(0),
      top2_stride0,
      tp_size,
      static_cast<int32_t>(step),
      max_state_reqs,
      max_steps,
      static_cast<float>(temp_scale),
      idx_mapping.scalar_type() == at::kLong,
      prob_enable);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mla_uk_cat_w8a16_bf16(
    const at::Tensor& q,
    const at::Tensor& w_uk_fp8,
    const at::Tensor& w_uk_scale,
    at::Tensor& out_q_cat) {
  const int64_t M = q.size(0);
  if (M <= 0) {
    return;
  }
  const int64_t H = q.size(1);
  TORCH_CHECK(q.is_cuda() && w_uk_fp8.is_cuda() && w_uk_scale.is_cuda() && out_q_cat.is_cuda(),
              "mla_uk_cat_w8a16_bf16 requires CUDA tensors");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 256 && q.stride(2) == 1 &&
                  q.scalar_type() == at::kBFloat16 &&
                  (q.stride(0) & 7) == 0 && (q.stride(1) & 7) == 0,
              "mla_uk_cat_w8a16_bf16 expects BF16 q [M, H, 256]");
  TORCH_CHECK(w_uk_fp8.is_contiguous() && w_uk_fp8.dim() == 3 &&
                  w_uk_fp8.size(0) == H && w_uk_fp8.size(1) == 512 && w_uk_fp8.size(2) == 192 &&
                  w_uk_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "mla_uk_cat_w8a16_bf16 expects contiguous FP8 w_uk_fp8 [H, 512, 192]");
  TORCH_CHECK(w_uk_scale.is_contiguous() && w_uk_scale.dim() == 2 &&
                  w_uk_scale.size(0) == H && w_uk_scale.size(1) == 512 &&
                  w_uk_scale.scalar_type() == at::kFloat,
              "mla_uk_cat_w8a16_bf16 expects contiguous FP32 w_uk_scale [H, 512]");
  TORCH_CHECK(out_q_cat.is_contiguous() && out_q_cat.dim() == 3 &&
                  out_q_cat.size(0) == M && out_q_cat.size(1) == H && out_q_cat.size(2) == 576 &&
                  out_q_cat.scalar_type() == at::kBFloat16,
              "mla_uk_cat_w8a16_bf16 expects contiguous BF16 out_q_cat [M, H, 576]");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                reinterpret_cast<uintptr_t>(w_uk_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(out_q_cat.data_ptr())) & 15u) == 0u,
              "mla_uk_cat_w8a16_bf16 requires 16B-aligned pointers");

  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (M <= 16) {
    const dim3 grid(9u, static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>(H));
    mla_uk_cat_w8a16_bm16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        static_cast<const uint8_t*>(w_uk_fp8.data_ptr()),
        w_uk_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_q_cat.data_ptr()),
        static_cast<int32_t>(M),
        q.stride(0),
        q.stride(1));
  } else {
    const dim3 grid(9u, static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>(H));
    mla_uk_cat_w8a16_bm64_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        static_cast<const uint8_t*>(w_uk_fp8.data_ptr()),
        w_uk_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_q_cat.data_ptr()),
        static_cast<int32_t>(M),
        q.stride(0),
        q.stride(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mla_uv_w8a16_bf16(
    const at::Tensor& x,
    const at::Tensor& w_uv_fp8,
    const at::Tensor& w_uv_scale,
    at::Tensor& out) {
  const int64_t M = x.size(0);
  if (M <= 0) {
    return;
  }
  const int64_t H = x.size(1);
  TORCH_CHECK(x.is_cuda() && w_uv_fp8.is_cuda() && w_uv_scale.is_cuda() && out.is_cuda(),
              "mla_uv_w8a16_bf16 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 3 && x.size(2) == 512 && x.stride(2) == 1 &&
                  x.scalar_type() == at::kBFloat16 &&
                  (x.stride(0) & 7) == 0 && (x.stride(1) & 7) == 0,
              "mla_uv_w8a16_bf16 expects BF16 x [M, H, 512]");
  TORCH_CHECK(w_uv_fp8.is_contiguous() && w_uv_fp8.dim() == 3 &&
                  w_uv_fp8.size(0) == H && w_uv_fp8.size(1) == 256 && w_uv_fp8.size(2) == 512 &&
                  w_uv_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "mla_uv_w8a16_bf16 expects contiguous FP8 w_uv_fp8 [H, 256, 512]");
  TORCH_CHECK(w_uv_scale.is_contiguous() && w_uv_scale.dim() == 2 &&
                  w_uv_scale.size(0) == H && w_uv_scale.size(1) == 256 &&
                  w_uv_scale.scalar_type() == at::kFloat,
              "mla_uv_w8a16_bf16 expects contiguous FP32 w_uv_scale [H, 256]");
  TORCH_CHECK(out.dim() == 3 && out.size(0) == M && out.size(1) == H && out.size(2) == 256 &&
                  out.stride(2) == 1 && out.scalar_type() == at::kBFloat16 &&
                  (out.stride(0) & 7) == 0 && (out.stride(1) & 7) == 0,
              "mla_uv_w8a16_bf16 expects BF16 out [M, H, 256]");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(w_uv_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u,
              "mla_uv_w8a16_bf16 requires 16B-aligned pointers");

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (M <= 16) {
    const dim3 grid(4u, static_cast<unsigned int>((M + 15) / 16), static_cast<unsigned int>(H));
    mla_uv_w8a16_bm16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_uv_fp8.data_ptr()),
        w_uv_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<int32_t>(M),
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1));
  } else {
    const dim3 grid(4u, static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>(H));
    mla_uv_w8a16_bm64_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_uv_fp8.data_ptr()),
        w_uv_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<int32_t>(M),
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void linear_w8a16_ue8m0_bf16(
    const at::Tensor& x,
    const at::Tensor& weight_fp8,
    const at::Tensor& weight_scale_inv,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& residual,
    at::Tensor& out) {
  const int64_t M = x.size(0);
  if (M <= 0) {
    return;
  }
  const int64_t K = x.size(1);
  const int64_t N = weight_fp8.size(0);
  TORCH_CHECK(x.is_cuda() && weight_fp8.is_cuda() && weight_scale_inv.is_cuda() && out.is_cuda(),
              "linear_w8a16_ue8m0_bf16 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.scalar_type() == at::kBFloat16 &&
                  (K >= 64) && ((K & 63) == 0) && ((x.stride(0) & 7) == 0),
              "linear_w8a16_ue8m0_bf16 expects BF16 x [M, K] with K % 64 == 0");
  TORCH_CHECK(weight_fp8.is_contiguous() && weight_fp8.dim() == 2 &&
                  weight_fp8.size(1) == K && (N >= 8) && ((N & 7) == 0) &&
                  weight_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "linear_w8a16_ue8m0_bf16 expects contiguous FP8 weight [N, K] with N % 8 == 0");
  const int64_t k_blocks = (K + 127) / 128;
  const int64_t packed_cols = (k_blocks + 3) / 4;
  TORCH_CHECK(weight_scale_inv.dim() == 2 && weight_scale_inv.size(0) >= N &&
                  weight_scale_inv.size(1) >= packed_cols &&
                  weight_scale_inv.scalar_type() == at::kInt,
              "linear_w8a16_ue8m0_bf16 expects int32 packed UE8M0 weight_scale_inv [N, ceil(K/512)]");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N &&
                  out.stride(1) == 1 && ((out.stride(0) & 7) == 0) &&
                  out.scalar_type() == at::kBFloat16,
              "linear_w8a16_ue8m0_bf16 expects BF16 out [M, N]");

  const __nv_bfloat16* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == N && bias->scalar_type() == at::kBFloat16,
                "linear_w8a16_ue8m0_bf16 expects contiguous BF16 bias [N]");
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
  }

  const __nv_bfloat16* res_ptr = nullptr;
  int64_t res_stride_m = 0;
  if (residual.has_value() && residual->defined()) {
    TORCH_CHECK(residual->is_cuda() && residual->dim() == 2 &&
                    residual->size(0) == M && residual->size(1) == N &&
                    residual->stride(1) == 1 && ((residual->stride(0) & 7) == 0) &&
                    residual->scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(residual->data_ptr()) & 15u) == 0u,
                "linear_w8a16_ue8m0_bf16 expects 16B-aligned BF16 residual [M, N]");
    res_ptr = reinterpret_cast<const __nv_bfloat16*>(residual->data_ptr());
    res_stride_m = residual->stride(0);
  }

  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(weight_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u,
              "linear_w8a16_ue8m0_bf16 requires 16B-aligned pointers");

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int gx = static_cast<unsigned int>((N + 63) / 64);
  if (M <= 16) {
    const dim3 grid(gx, static_cast<unsigned int>((M + 15) / 16));
    linear_w8a16_ue8m0_bm16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(weight_fp8.data_ptr()),
        weight_scale_inv.data_ptr<int32_t>(),
        bias_ptr,
        res_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<int32_t>(M),
        static_cast<int32_t>(N),
        static_cast<int32_t>(K),
        x.stride(0),
        weight_scale_inv.stride(0),
        weight_scale_inv.stride(1),
        res_stride_m,
        out.stride(0));
  } else {
    const dim3 grid(gx, static_cast<unsigned int>((M + 63) / 64));
    linear_w8a16_ue8m0_bm64_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(weight_fp8.data_ptr()),
        weight_scale_inv.data_ptr<int32_t>(),
        bias_ptr,
        res_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<int32_t>(M),
        static_cast<int32_t>(N),
        static_cast<int32_t>(K),
        x.stride(0),
        weight_scale_inv.stride(0),
        weight_scale_inv.stride(1),
        res_stride_m,
        out.stride(0));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dequant_fp8_rowscale_bf16(
    const at::Tensor& w_fp8,
    const at::Tensor& scale_f32,
    at::Tensor& out_bf16) {
  const int64_t total_elems = w_fp8.numel();
  if (total_elems <= 0) {
    return;
  }
  TORCH_CHECK(w_fp8.is_cuda() && scale_f32.is_cuda() && out_bf16.is_cuda(),
              "dequant_fp8_rowscale_bf16 requires CUDA tensors");
  TORCH_CHECK(scale_f32.is_contiguous() && out_bf16.is_contiguous(),
              "dequant_fp8_rowscale_bf16 requires contiguous scale and output tensors");
  TORCH_CHECK(w_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  scale_f32.scalar_type() == at::kFloat &&
                  out_bf16.scalar_type() == at::kBFloat16 &&
                  out_bf16.sizes() == w_fp8.sizes(),
              "dequant_fp8_rowscale_bf16 dtype/shape mismatch");
  const int64_t total_rows = scale_f32.numel();
  TORCH_CHECK(total_rows > 0 && (total_elems % total_rows == 0),
              "dequant_fp8_rowscale_bf16 scale numel must divide weight numel");
  const int64_t cols = total_elems / total_rows;
  TORCH_CHECK((cols & 7) == 0 && (total_elems >> 3) <= 0x7fffffffLL,
              "dequant_fp8_rowscale_bf16 expects cols % 8 == 0");
  const bool w_contig = w_fp8.is_contiguous();
  const bool w_row_strided_2d =
      (!w_contig && w_fp8.dim() == 2 && w_fp8.size(0) == total_rows &&
       w_fp8.size(1) == cols && w_fp8.stride(1) == 1 &&
       w_fp8.stride(0) >= cols && ((w_fp8.stride(0) & 15) == 0));
  TORCH_CHECK(w_contig || w_row_strided_2d,
              "dequant_fp8_rowscale_bf16 requires contiguous or 16B row-strided 2D w_fp8");
  const int64_t w_row_stride_bytes = w_contig ? cols : w_fp8.stride(0);
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(w_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(out_bf16.data_ptr())) & 15u) == 0u,
              "dequant_fp8_rowscale_bf16 requires 16B-aligned tensors");

  const c10::cuda::CUDAGuard guard(w_fp8.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const uint32_t total_vec8 = static_cast<uint32_t>(total_elems >> 3);
  const uint32_t vec8_per_row = static_cast<uint32_t>(cols >> 3);
  const unsigned int blocks = (total_vec8 + 255u) / 256u;
  dequant_fp8_rowscale_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const uint8_t*>(w_fp8.data_ptr()),
      scale_f32.data_ptr<float>(),
      reinterpret_cast<uint4*>(out_bf16.data_ptr()),
      total_vec8,
      vec8_per_row,
      w_row_stride_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void local_argmax_bf16(
    const at::Tensor& logits,
    int64_t vocab_start,
    int64_t valid_vocab,
    at::Tensor& pack_out) {
  TORCH_CHECK(logits.is_cuda() && pack_out.is_cuda(),
              "local_argmax_bf16 requires CUDA tensors");
  TORCH_CHECK((logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat) &&
                  pack_out.scalar_type() == at::kFloat,
              "local_argmax_bf16 expects BF16/FP32 logits and FP32 pack_out");
  TORCH_CHECK(logits.dim() == 2 && logits.stride(1) == 1,
              "local_argmax_bf16 expects row-major [R, V_local] logits");
  const int64_t rows = logits.size(0);
  if (rows <= 0) {
    return;
  }
  TORCH_CHECK(pack_out.is_contiguous() && pack_out.dim() == 2 &&
                  pack_out.size(0) == rows && pack_out.size(1) == 4 &&
                  (reinterpret_cast<uintptr_t>(pack_out.data_ptr()) & 15u) == 0u,
              "local_argmax_bf16 expects 16B-aligned contiguous FP32 pack_out [R, 4]");
  const int32_t eff_valid =
      static_cast<int32_t>(std::max<int64_t>(0, std::min<int64_t>(logits.size(1), valid_vocab)));

  const c10::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (logits.scalar_type() == at::kFloat) {
    local_argmax_f32_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        logits.data_ptr<float>(),
        pack_out.data_ptr<float>(),
        logits.stride(0),
        static_cast<int32_t>(vocab_start),
        eff_valid);
  } else {
    local_argmax_bf16_kernel<<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        pack_out.data_ptr<float>(),
        logits.stride(0),
        static_cast<int32_t>(vocab_start),
        eff_valid);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void copy_match_hy41(
    const at::Tensor& idx_mapping,
    const at::Tensor& history,
    const at::Tensor& total_len,
    at::Tensor& sources,
    int64_t min_match,
    int64_t lookahead) {
  const int64_t num_reqs = idx_mapping.size(0);
  if (num_reqs <= 0) {
    return;
  }
  TORCH_CHECK(idx_mapping.is_cuda() && history.is_cuda() &&
                  total_len.is_cuda() && sources.is_cuda(),
              "copy_match_hy41 requires CUDA tensors");
  TORCH_CHECK(idx_mapping.is_contiguous() && total_len.is_contiguous() && sources.is_contiguous(),
              "copy_match_hy41 expects contiguous idx_mapping, total_len, sources");
  TORCH_CHECK(history.dim() == 2 && history.stride(1) == 1 && history.scalar_type() == at::kInt &&
                  total_len.scalar_type() == at::kInt && sources.scalar_type() == at::kInt,
              "copy_match_hy41 expects int32 history/total_len/sources");
  TORCH_CHECK(sources.dim() == 3 && sources.size(0) == num_reqs &&
                  sources.size(1) == kCopyChunks &&
                  sources.size(2) >= 1 && sources.size(2) <= kCopyMaxLevels,
              "copy_match_hy41 invalid sources shape");
  TORCH_CHECK(min_match >= 1 && lookahead >= 1 && lookahead <= kCopyMatchThreads,
              "copy_match_hy41 invalid min_match/lookahead");

  const c10::cuda::CUDAGuard guard(history.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(num_reqs), static_cast<unsigned int>(kCopyChunks));
  const int32_t num_levels = static_cast<int32_t>(sources.size(2));
  if (idx_mapping.scalar_type() == at::kLong) {
    copy_match_hy41_kernel<int64_t><<<grid, kCopyMatchThreads, 0, stream>>>(
        idx_mapping.data_ptr<int64_t>(),
        history.data_ptr<int32_t>(),
        total_len.data_ptr<int32_t>(),
        sources.data_ptr<int32_t>(),
        history.stride(0),
        static_cast<int32_t>(min_match),
        static_cast<int32_t>(lookahead),
        num_levels);
  } else {
    TORCH_CHECK(idx_mapping.scalar_type() == at::kInt,
                "copy_match_hy41 expects int32 or int64 idx_mapping");
    copy_match_hy41_kernel<int32_t><<<grid, kCopyMatchThreads, 0, stream>>>(
        idx_mapping.data_ptr<int32_t>(),
        history.data_ptr<int32_t>(),
        total_len.data_ptr<int32_t>(),
        sources.data_ptr<int32_t>(),
        history.stride(0),
        static_cast<int32_t>(min_match),
        static_cast<int32_t>(lookahead),
        num_levels);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void copy_alloc_hy41(
    const at::Tensor& idx_mapping,
    const at::Tensor& total_len,
    const at::Tensor& sources,
    const at::Tensor& num_sampled,
    const at::Tensor& verified,
    const at::Tensor& cut,
    at::Tensor& int_state,
    at::Tensor& float_state,
    at::Tensor& chosen,
    at::Tensor& estimates,
    at::Tensor& alloc,
    const c10::optional<at::Tensor>& all_use_copy_out,
    int64_t lookahead,
    int64_t block_steps,
    int64_t initial) {
  const int64_t num_reqs = idx_mapping.size(0);
  if (num_reqs <= 0) {
    return;
  }
  TORCH_CHECK(idx_mapping.is_cuda() && total_len.is_cuda() && sources.is_cuda() &&
                  num_sampled.is_cuda() && verified.is_cuda() && cut.is_cuda() &&
                  int_state.is_cuda() && float_state.is_cuda() &&
                  chosen.is_cuda() && estimates.is_cuda() && alloc.is_cuda(),
              "copy_alloc_hy41 requires CUDA tensors");
  TORCH_CHECK(sources.is_contiguous() && sources.dim() == 3 &&
                  sources.size(0) == num_reqs && sources.size(1) == kCopyChunks &&
                  sources.scalar_type() == at::kInt,
              "copy_alloc_hy41 invalid sources");
  TORCH_CHECK(int_state.is_contiguous() && int_state.dim() == 2 && int_state.size(1) == 2 &&
                  int_state.scalar_type() == at::kInt &&
                  float_state.is_contiguous() && float_state.dim() == 2 && float_state.size(1) == 2 &&
                  float_state.scalar_type() == at::kFloat,
              "copy_alloc_hy41 invalid state tensors");
  TORCH_CHECK(chosen.is_contiguous() && chosen.dim() == 2 &&
                  chosen.size(0) >= num_reqs && chosen.size(1) == 3 &&
                  chosen.scalar_type() == at::kInt &&
                  estimates.is_contiguous() && estimates.numel() >= num_reqs &&
                  estimates.scalar_type() == at::kFloat &&
                  alloc.is_contiguous() && alloc.numel() >= num_reqs &&
                  alloc.scalar_type() == at::kInt,
              "copy_alloc_hy41 invalid output tensors");

  const c10::cuda::CUDAGuard guard(sources.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int32_t num_levels = static_cast<int32_t>(sources.size(2));
  if (idx_mapping.scalar_type() == at::kLong) {
    copy_alloc_hy41_kernel<int64_t><<<static_cast<unsigned int>(num_reqs), 32, 0, stream>>>(
        idx_mapping.data_ptr<int64_t>(),
        total_len.data_ptr<int32_t>(),
        sources.data_ptr<int32_t>(),
        num_sampled.data_ptr<int32_t>(),
        verified.data_ptr<int32_t>(),
        cut.data_ptr<int32_t>(),
        int_state.data_ptr<int32_t>(),
        float_state.data_ptr<float>(),
        chosen.data_ptr<int32_t>(),
        estimates.data_ptr<float>(),
        alloc.data_ptr<int32_t>(),
        static_cast<int32_t>(lookahead),
        static_cast<int32_t>(block_steps),
        static_cast<int32_t>(initial),
        num_levels);
  } else {
    TORCH_CHECK(idx_mapping.scalar_type() == at::kInt,
                "copy_alloc_hy41 expects int32 or int64 idx_mapping");
    copy_alloc_hy41_kernel<int32_t><<<static_cast<unsigned int>(num_reqs), 32, 0, stream>>>(
        idx_mapping.data_ptr<int32_t>(),
        total_len.data_ptr<int32_t>(),
        sources.data_ptr<int32_t>(),
        num_sampled.data_ptr<int32_t>(),
        verified.data_ptr<int32_t>(),
        cut.data_ptr<int32_t>(),
        int_state.data_ptr<int32_t>(),
        float_state.data_ptr<float>(),
        chosen.data_ptr<int32_t>(),
        estimates.data_ptr<float>(),
        alloc.data_ptr<int32_t>(),
        static_cast<int32_t>(lookahead),
        static_cast<int32_t>(block_steps),
        static_cast<int32_t>(initial),
        num_levels);
  }
  if (all_use_copy_out.has_value() && all_use_copy_out->defined()) {
    TORCH_CHECK(all_use_copy_out->is_cuda() && all_use_copy_out->is_contiguous() &&
                    all_use_copy_out->scalar_type() == at::kInt &&
                    all_use_copy_out->numel() >= 1,
                "copy_alloc_hy41 expects CUDA/UVA int32 all_use_copy_out");
    copy_check_skip_dfly_kernel<<<1, 32, 0, stream>>>(
        chosen.data_ptr<int32_t>(),
        estimates.data_ptr<float>(),
        all_use_copy_out->data_ptr<int32_t>(),
        static_cast<int32_t>(num_reqs),
        static_cast<float>(block_steps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void copy_apply_hy41(
    const at::Tensor& idx_mapping,
    const at::Tensor& history,
    const at::Tensor& chosen,
    const at::Tensor& estimates,
    at::Tensor& int_state,
    const at::Tensor& dfly_drafts,
    const at::Tensor& dfly_confidences,
    at::Tensor& drafts_out,
    at::Tensor& confidences_out,
    at::Tensor& planned_out,
    bool force_copy) {
  const int64_t num_reqs = idx_mapping.size(0);
  if (num_reqs <= 0) {
    return;
  }
  TORCH_CHECK(idx_mapping.is_cuda() && history.is_cuda() && chosen.is_cuda() &&
                  estimates.is_cuda() && int_state.is_cuda() &&
                  dfly_drafts.is_cuda() && dfly_confidences.is_cuda() &&
                  drafts_out.is_cuda() && confidences_out.is_cuda() && planned_out.is_cuda(),
              "copy_apply_hy41 requires CUDA tensors");
  TORCH_CHECK(history.dim() == 2 && history.stride(1) == 1 && history.scalar_type() == at::kInt,
              "copy_apply_hy41 expects row-major int32 history");
  const int64_t lookahead = drafts_out.size(1);
  const int64_t block_steps = dfly_drafts.size(1);
  TORCH_CHECK(drafts_out.is_contiguous() && confidences_out.is_contiguous() &&
                  planned_out.is_contiguous() &&
                  drafts_out.size(0) >= num_reqs &&
                  confidences_out.sizes() == drafts_out.sizes() &&
                  planned_out.sizes() == drafts_out.sizes() &&
                  drafts_out.scalar_type() == at::kLong &&
                  confidences_out.scalar_type() == at::kFloat &&
                  planned_out.scalar_type() == at::kFloat,
              "copy_apply_hy41 invalid output tensors");
  TORCH_CHECK(dfly_drafts.dim() == 2 && dfly_drafts.stride(1) == 1 &&
                  dfly_drafts.scalar_type() == at::kLong &&
                  dfly_confidences.dim() == 2 && dfly_confidences.stride(1) == 1 &&
                  dfly_confidences.scalar_type() == at::kFloat,
              "copy_apply_hy41 invalid dfly tensors");

  const c10::cuda::CUDAGuard guard(history.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (idx_mapping.scalar_type() == at::kLong) {
    copy_apply_hy41_kernel<int64_t><<<static_cast<unsigned int>(num_reqs), 32, 0, stream>>>(
        idx_mapping.data_ptr<int64_t>(),
        history.data_ptr<int32_t>(),
        chosen.data_ptr<int32_t>(),
        estimates.data_ptr<float>(),
        int_state.data_ptr<int32_t>(),
        dfly_drafts.data_ptr<int64_t>(),
        dfly_confidences.data_ptr<float>(),
        drafts_out.data_ptr<int64_t>(),
        confidences_out.data_ptr<float>(),
        planned_out.data_ptr<float>(),
        history.stride(0),
        dfly_drafts.stride(0),
        dfly_confidences.stride(0),
        static_cast<int32_t>(lookahead),
        static_cast<int32_t>(block_steps),
        force_copy);
  } else {
    TORCH_CHECK(idx_mapping.scalar_type() == at::kInt,
                "copy_apply_hy41 expects int32 or int64 idx_mapping");
    copy_apply_hy41_kernel<int32_t><<<static_cast<unsigned int>(num_reqs), 32, 0, stream>>>(
        idx_mapping.data_ptr<int32_t>(),
        history.data_ptr<int32_t>(),
        chosen.data_ptr<int32_t>(),
        estimates.data_ptr<float>(),
        int_state.data_ptr<int32_t>(),
        dfly_drafts.data_ptr<int64_t>(),
        dfly_confidences.data_ptr<float>(),
        drafts_out.data_ptr<int64_t>(),
        confidences_out.data_ptr<float>(),
        planned_out.data_ptr<float>(),
        history.stride(0),
        dfly_drafts.stride(0),
        dfly_confidences.stride(0),
        static_cast<int32_t>(lookahead),
        static_cast<int32_t>(block_steps),
        force_copy);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =============================================================================
// 16. Zero-Spill SM121 `fused_mrope_norm_hy41_bf16`, `rope_into_hy41_bf16`,
//     and `moe_mul_sum_top16_k1536_bf16`
// =============================================================================

template <typename CacheT>
__device__ __forceinline__ float load_rope_cache_f32(const CacheT* ptr);

template <>
__device__ __forceinline__ float load_rope_cache_f32<float>(const float* ptr) {
  return *ptr;
}

template <>
__device__ __forceinline__ float load_rope_cache_f32<__nv_bfloat16>(const __nv_bfloat16* ptr) {
  return __bfloat162float(*ptr);
}

__device__ __forceinline__ void load_bf16x8_f32(
    const __nv_bfloat16* ptr,
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    const uint4 u = *reinterpret_cast<const uint4*>(ptr);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);
    v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
    v4 = f2.x; v5 = f2.y; v6 = f3.x; v7 = f3.y;
  } else {
    v0 = __bfloat162float(ptr[0]); v1 = __bfloat162float(ptr[1]);
    v2 = __bfloat162float(ptr[2]); v3 = __bfloat162float(ptr[3]);
    v4 = __bfloat162float(ptr[4]); v5 = __bfloat162float(ptr[5]);
    v6 = __bfloat162float(ptr[6]); v7 = __bfloat162float(ptr[7]);
  }
}

__device__ __forceinline__ void store_bf16x8_f32(
    __nv_bfloat16* ptr,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    uint4 u;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
    b2[0] = __floats2bfloat162_rn(v0, v1);
    b2[1] = __floats2bfloat162_rn(v2, v3);
    b2[2] = __floats2bfloat162_rn(v4, v5);
    b2[3] = __floats2bfloat162_rn(v6, v7);
    *reinterpret_cast<uint4*>(ptr) = u;
  } else {
    ptr[0] = __float2bfloat16_rn(v0); ptr[1] = __float2bfloat16_rn(v1);
    ptr[2] = __float2bfloat16_rn(v2); ptr[3] = __float2bfloat16_rn(v3);
    ptr[4] = __float2bfloat16_rn(v4); ptr[5] = __float2bfloat16_rn(v5);
    ptr[6] = __float2bfloat16_rn(v6); ptr[7] = __float2bfloat16_rn(v7);
  }
}

template <int kQDim, typename PosT, typename CacheT>
__global__ void __launch_bounds__((kQDim / 8) + 64, 4) fused_mrope_norm_hy41_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_c_ptr,       // [M, kQDim] strided (1024 or 1536)
    const __nv_bfloat16* __restrict__ kv_lora_ptr,   // [M, 576] strided
    const __nv_bfloat16* __restrict__ q_norm_w_ptr,  // [kQDim] contiguous
    const __nv_bfloat16* __restrict__ kv_norm_w_ptr, // [512] contiguous
    const PosT* __restrict__ pos_ptr,                // [M] contiguous
    const CacheT* __restrict__ cos_sin_ptr,          // [cache_rows, 64]
    __nv_bfloat16* __restrict__ q_out_ptr,           // [M, kQDim] contiguous
    __nv_bfloat16* __restrict__ kv_out_ptr,          // [M, 512] strided/contiguous
    __nv_bfloat16* __restrict__ k_pe_out_ptr,        // [M, 1, 64] strided/contiguous
    int64_t q_c_stride0,
    int64_t kv_lora_stride0,
    int64_t cos_sin_stride0,
    int64_t kv_out_stride0,
    int64_t kpe_out_stride0,
    int64_t cache_rows,
    float q_eps,
    float kv_eps) {
  static_assert(kQDim == 1024 || kQDim == 1536, "kQDim must be 1024 or 1536");
  constexpr int kQThreads = kQDim / 8;
  constexpr int kQWarps = kQThreads / 32;
  __shared__ float smQ[kQWarps];
  __shared__ float smKV[2];

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  float v0, v1, v2, v3, v4, v5, v6, v7;
  float w0, w1, w2, w3, w4, w5, w6, w7;

  if (tx < kQThreads) {
    load_bf16x8_f32(q_c_ptr + tok * q_c_stride0 + tx * 8, v0, v1, v2, v3, v4, v5, v6, v7);
    load_bf16x8_f32(q_norm_w_ptr + tx * 8, w0, w1, w2, w3, w4, w5, w6, w7);
    float sq = ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
               ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) {
      smQ[warp_id] = sq;
    }
  } else {
    const int sub = tx - kQThreads;  // 0..63 -> 512 dims of kv_c
    const __nv_bfloat16* kv_row = kv_lora_ptr + tok * kv_lora_stride0;
    load_bf16x8_f32(kv_row + sub * 8, v0, v1, v2, v3, v4, v5, v6, v7);
    load_bf16x8_f32(kv_norm_w_ptr + sub * 8, w0, w1, w2, w3, w4, w5, w6, w7);
    float sq = ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
               ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) {
      smKV[warp_id - kQWarps] = sq;
    }
    if (warp_id == kQWarps + 1) {
      int64_t pos = static_cast<int64_t>(pos_ptr[tok]);
      pos = (pos < 0) ? 0 : ((pos >= cache_rows) ? (cache_rows - 1) : pos);
      const CacheT* cs = cos_sin_ptr + pos * cos_sin_stride0;
      const float c = load_rope_cache_f32<CacheT>(cs + lane);
      const float s = load_rope_cache_f32<CacheT>(cs + 32 + lane);
      const __nv_bfloat16* kpe_src = kv_row + 512 + lane * 2;
      const float x1 = __bfloat162float(kpe_src[0]);
      const float x2 = __bfloat162float(kpe_src[1]);
      const float r1 = x1 * c - x2 * s;
      const float r2 = x2 * c + x1 * s;
      __nv_bfloat16* kpe_dst = k_pe_out_ptr + tok * kpe_out_stride0 + lane * 2;
      *reinterpret_cast<__nv_bfloat162*>(kpe_dst) = __floats2bfloat162_rn(r1, r2);
    }
  }
  __syncthreads();

  if (tx < kQThreads) {
    float sum_q = (smQ[0] + smQ[1]) + (smQ[2] + smQ[3]);
    if constexpr (kQWarps == 6) {
      sum_q += (smQ[4] + smQ[5]);
    }
    const float rstd_q = rsqrtf(sum_q * (1.0f / static_cast<float>(kQDim)) + q_eps);
    store_bf16x8_f32(
        q_out_ptr + tok * kQDim + tx * 8,
        (v0 * rstd_q) * w0, (v1 * rstd_q) * w1,
        (v2 * rstd_q) * w2, (v3 * rstd_q) * w3,
        (v4 * rstd_q) * w4, (v5 * rstd_q) * w5,
        (v6 * rstd_q) * w6, (v7 * rstd_q) * w7);
  } else {
    const int sub = tx - kQThreads;
    const float rstd_kv = rsqrtf((smKV[0] + smKV[1]) * (1.0f / 512.0f) + kv_eps);
    store_bf16x8_f32(
        kv_out_ptr + tok * kv_out_stride0 + sub * 8,
        (v0 * rstd_kv) * w0, (v1 * rstd_kv) * w1,
        (v2 * rstd_kv) * w2, (v3 * rstd_kv) * w3,
        (v4 * rstd_kv) * w4, (v5 * rstd_kv) * w5,
        (v6 * rstd_kv) * w6, (v7 * rstd_kv) * w7);
  }
}

template <typename PosT, typename CacheT>
__global__ void __launch_bounds__(64, 8) rope_into_dim64_bf16_kernel(
    const PosT* __restrict__ pos_ptr,
    const __nv_bfloat16* __restrict__ src_ptr,
    const CacheT* __restrict__ cos_sin_ptr,
    __nv_bfloat16* __restrict__ dst_ptr,
    int64_t src_stride0,
    int64_t src_stride1,
    int64_t cos_sin_stride0,
    int64_t dst_stride0,
    int64_t dst_stride1,
    int64_t cache_rows,
    int32_t num_heads) {
  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int sub = tx & 7;  // 0..7 -> 4 interleaved (x1, x2) pairs = 8 BF16
  const int h = static_cast<int>(blockIdx.y) * 8 + (tx >> 3);
  if (h >= num_heads) {
    return;
  }

  int64_t pos = static_cast<int64_t>(pos_ptr[tok]);
  pos = (pos < 0) ? 0 : ((pos >= cache_rows) ? (cache_rows - 1) : pos);
  const CacheT* cs = cos_sin_ptr + pos * cos_sin_stride0;
  const int p0 = sub * 4;
  const float c0 = load_rope_cache_f32<CacheT>(cs + p0 + 0);
  const float c1 = load_rope_cache_f32<CacheT>(cs + p0 + 1);
  const float c2 = load_rope_cache_f32<CacheT>(cs + p0 + 2);
  const float c3 = load_rope_cache_f32<CacheT>(cs + p0 + 3);
  const float s0 = load_rope_cache_f32<CacheT>(cs + 32 + p0 + 0);
  const float s1 = load_rope_cache_f32<CacheT>(cs + 32 + p0 + 1);
  const float s2 = load_rope_cache_f32<CacheT>(cs + 32 + p0 + 2);
  const float s3 = load_rope_cache_f32<CacheT>(cs + 32 + p0 + 3);

  float x0, y0, x1, y1, x2, y2, x3, y3;
  load_bf16x8_f32(
      src_ptr + tok * src_stride0 + static_cast<int64_t>(h) * src_stride1 + sub * 8,
      x0, y0, x1, y1, x2, y2, x3, y3);

  store_bf16x8_f32(
      dst_ptr + tok * dst_stride0 + static_cast<int64_t>(h) * dst_stride1 + sub * 8,
      x0 * c0 - y0 * s0, y0 * c0 + x0 * s0,
      x1 * c1 - y1 * s1, y1 * c1 + x1 * s1,
      x2 * c2 - y2 * s2, y2 * c2 + x2 * s2,
      x3 * c3 - y3 * s3, y3 * c3 + x3 * s3);
}

template <typename IdxT, int kThreads, int kMinBlocks, bool kStreamLoad>
__global__ void __launch_bounds__(kThreads, kMinBlocks) moe_mul_sum_top16_k1536_bf16_kernel(
    const uint4* __restrict__ inputs_vec,   // [M, 16, 192] uint4 (1536 BF16)
    const float* __restrict__ weights_ptr,  // [M, 16] FP32
    const IdxT* __restrict__ ids_ptr,       // optional [M, 16] int32/int64 or nullptr
    uint4* __restrict__ outputs_vec) {      // [M, 192] uint4
  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int lane = tx & 31;
  const int vcol = static_cast<int>(blockIdx.y) * kThreads + tx;  // exact 0..191

  float w_lane = (lane < 16) ? weights_ptr[tok * 16 + lane] : 0.0f;
  bool ok_lane = (lane < 16);
  if (ids_ptr != nullptr && lane < 16) {
    ok_lane = (ids_ptr[tok * 16 + lane] >= static_cast<IdxT>(0));
    if (!ok_lane) {
      w_lane = 0.0f;
    }
  }
  const uint32_t valid_mask = __ballot_sync(0xffffffffu, ok_lane);
  if (ids_ptr != nullptr && valid_mask == 0u) {
    return;  // Padded token with all topk_ids < 0: leave outputs[tok] untouched
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const uint4* tok_in = inputs_vec + tok * (16 * 192) + vcol;

#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float wk = __shfl_sync(0xffffffffu, w_lane, k);
    if (ids_ptr == nullptr || ((valid_mask >> k) & 1u) != 0u) {
      const uint4 iv = kStreamLoad ? __ldcs(tok_in + k * 192) : tok_in[k * 192];
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&iv);
      const float2 f0 = __bfloat1622float2(b2[0]);
      const float2 f1 = __bfloat1622float2(b2[1]);
      const float2 f2 = __bfloat1622float2(b2[2]);
      const float2 f3 = __bfloat1622float2(b2[3]);
      a0 = fmaf(f0.x, wk, a0);
      a1 = fmaf(f0.y, wk, a1);
      a2 = fmaf(f1.x, wk, a2);
      a3 = fmaf(f1.y, wk, a3);
      a4 = fmaf(f2.x, wk, a4);
      a5 = fmaf(f2.y, wk, a5);
      a6 = fmaf(f3.x, wk, a6);
      a7 = fmaf(f3.y, wk, a7);
    }
  }

  uint4 ov;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
  o2[0] = __floats2bfloat162_rn(a0, a1);
  o2[1] = __floats2bfloat162_rn(a2, a3);
  o2[2] = __floats2bfloat162_rn(a4, a5);
  o2[3] = __floats2bfloat162_rn(a6, a7);
  outputs_vec[tok * 192 + vcol] = ov;
}

void fused_mrope_norm_hy41_bf16(
    const at::Tensor& q_c,
    const at::Tensor& kv_lora,
    const at::Tensor& q_norm_w,
    const at::Tensor& kv_norm_w,
    const at::Tensor& rope_pos,
    const at::Tensor& cos_sin,
    double q_eps,
    double kv_eps,
    at::Tensor& q_out,
    at::Tensor& kv_out,
    at::Tensor& k_pe_out) {
  const int64_t M = q_c.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(q_c.is_cuda() && kv_lora.is_cuda() && q_norm_w.is_cuda() &&
                  kv_norm_w.is_cuda() && rope_pos.is_cuda() && cos_sin.is_cuda() &&
                  q_out.is_cuda() && kv_out.is_cuda() && k_pe_out.is_cuda(),
              "fused_mrope_norm_hy41_bf16 requires CUDA tensors");
  TORCH_CHECK(q_c.dim() == 2 && (q_c.size(1) == 1024 || q_c.size(1) == 1536) &&
                  q_c.stride(1) == 1 && q_c.scalar_type() == at::kBFloat16 &&
                  kv_lora.dim() == 2 && kv_lora.size(0) == M && kv_lora.size(1) == 576 &&
                  kv_lora.stride(1) == 1 && kv_lora.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_hy41_bf16 expects BF16 q_c [M, 1024|1536] and kv_lora [M, 576]");
  const int64_t q_dim = q_c.size(1);
  TORCH_CHECK(q_norm_w.is_contiguous() && q_norm_w.numel() == q_dim &&
                  q_norm_w.scalar_type() == at::kBFloat16 &&
                  kv_norm_w.is_contiguous() && kv_norm_w.numel() == 512 &&
                  kv_norm_w.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_hy41_bf16 expects BF16 q_norm_w [1024|1536] and kv_norm_w [512]");
  TORCH_CHECK(rope_pos.is_contiguous() && rope_pos.dim() == 1 && rope_pos.size(0) >= M &&
                  (rope_pos.scalar_type() == at::kLong || rope_pos.scalar_type() == at::kInt),
              "fused_mrope_norm_hy41_bf16 expects contiguous 1D int32/int64 rope_pos [>=M]");
  TORCH_CHECK(cos_sin.dim() == 2 && cos_sin.size(0) > 0 && cos_sin.size(1) == 64 &&
                  cos_sin.stride(1) == 1 &&
                  (cos_sin.scalar_type() == at::kBFloat16 || cos_sin.scalar_type() == at::kFloat),
              "fused_mrope_norm_hy41_bf16 expects BF16/FP32 cos_sin [N, 64]");
  TORCH_CHECK(q_out.is_contiguous() && q_out.dim() == 2 &&
                  q_out.size(0) == M && q_out.size(1) == q_dim &&
                  q_out.scalar_type() == at::kBFloat16 &&
                  kv_out.dim() == 2 && kv_out.size(0) == M && kv_out.size(1) == 512 &&
                  kv_out.stride(1) == 1 && (kv_out.stride(0) & 7) == 0 &&
                  kv_out.scalar_type() == at::kBFloat16 &&
                  k_pe_out.numel() == M * 64 && k_pe_out.size(0) == M &&
                  k_pe_out.stride(-1) == 1 && (k_pe_out.stride(0) & 7) == 0 &&
                  k_pe_out.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_hy41_bf16 output tensor shape/dtype mismatch");

  const c10::cuda::CUDAGuard guard(q_c.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int grid_m = static_cast<unsigned int>(M);
  const int64_t cache_rows = cos_sin.size(0);
  const float q_eps_f = static_cast<float>(q_eps);
  const float kv_eps_f = static_cast<float>(kv_eps);

  auto launch = [&](auto pos_tag, auto cache_tag) {
    using PosT = decltype(pos_tag);
    using CacheT = decltype(cache_tag);
    if (q_dim == 1024) {
      fused_mrope_norm_hy41_bf16_kernel<1024, PosT, CacheT><<<grid_m, 192, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(kv_lora.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
          rope_pos.data_ptr<PosT>(),
          reinterpret_cast<const CacheT*>(cos_sin.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(k_pe_out.data_ptr()),
          q_c.stride(0),
          kv_lora.stride(0),
          cos_sin.stride(0),
          kv_out.stride(0),
          k_pe_out.stride(0),
          cache_rows,
          q_eps_f,
          kv_eps_f);
    } else {
      fused_mrope_norm_hy41_bf16_kernel<1536, PosT, CacheT><<<grid_m, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(kv_lora.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
          rope_pos.data_ptr<PosT>(),
          reinterpret_cast<const CacheT*>(cos_sin.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(k_pe_out.data_ptr()),
          q_c.stride(0),
          kv_lora.stride(0),
          cos_sin.stride(0),
          kv_out.stride(0),
          k_pe_out.stride(0),
          cache_rows,
          q_eps_f,
          kv_eps_f);
    }
  };

  if (rope_pos.scalar_type() == at::kLong) {
    if (cos_sin.scalar_type() == at::kBFloat16) {
      launch(int64_t{0}, __nv_bfloat16{});
    } else {
      launch(int64_t{0}, float{0});
    }
  } else {
    if (cos_sin.scalar_type() == at::kBFloat16) {
      launch(int32_t{0}, __nv_bfloat16{});
    } else {
      launch(int32_t{0}, float{0});
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rope_into_hy41_bf16(
    const at::Tensor& rope_pos,
    const at::Tensor& src,
    const at::Tensor& cos_sin,
    at::Tensor& dst) {
  const int64_t M = src.size(0);
  if (M <= 0) {
    return;
  }
  const int64_t H = src.size(1);
  TORCH_CHECK(rope_pos.is_cuda() && src.is_cuda() && cos_sin.is_cuda() && dst.is_cuda(),
              "rope_into_hy41_bf16 requires CUDA tensors");
  TORCH_CHECK(src.dim() == 3 && src.size(2) == 64 && src.stride(2) == 1 &&
                  src.scalar_type() == at::kBFloat16 &&
                  dst.sizes() == src.sizes() && dst.stride(2) == 1 &&
                  dst.scalar_type() == at::kBFloat16 && H > 0,
              "rope_into_hy41_bf16 expects BF16 src/dst [M, H, 64]");
  TORCH_CHECK(rope_pos.is_contiguous() && rope_pos.dim() == 1 && rope_pos.size(0) >= M &&
                  (rope_pos.scalar_type() == at::kLong || rope_pos.scalar_type() == at::kInt),
              "rope_into_hy41_bf16 expects contiguous 1D int32/int64 rope_pos [>=M]");
  TORCH_CHECK(cos_sin.dim() == 2 && cos_sin.size(0) > 0 && cos_sin.size(1) == 64 &&
                  cos_sin.stride(1) == 1 &&
                  (cos_sin.scalar_type() == at::kBFloat16 || cos_sin.scalar_type() == at::kFloat),
              "rope_into_hy41_bf16 expects BF16/FP32 cos_sin [N, 64]");

  const c10::cuda::CUDAGuard guard(src.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>((H + 7) / 8));
  const int64_t cache_rows = cos_sin.size(0);
  const int32_t heads_i32 = static_cast<int32_t>(H);

  auto launch = [&](auto pos_tag, auto cache_tag) {
    using PosT = decltype(pos_tag);
    using CacheT = decltype(cache_tag);
    rope_into_dim64_bf16_kernel<PosT, CacheT><<<grid, 64, 0, stream>>>(
        rope_pos.data_ptr<PosT>(),
        reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()),
        reinterpret_cast<const CacheT*>(cos_sin.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
        src.stride(0),
        src.stride(1),
        cos_sin.stride(0),
        dst.stride(0),
        dst.stride(1),
        cache_rows,
        heads_i32);
  };

  if (rope_pos.scalar_type() == at::kLong) {
    if (cos_sin.scalar_type() == at::kBFloat16) {
      launch(int64_t{0}, __nv_bfloat16{});
    } else {
      launch(int64_t{0}, float{0});
    }
  } else {
    if (cos_sin.scalar_type() == at::kBFloat16) {
      launch(int32_t{0}, __nv_bfloat16{});
    } else {
      launch(int32_t{0}, float{0});
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_mul_sum_top16_k1536_bf16(
    const at::Tensor& inputs,
    const at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& topk_ids,
    at::Tensor& outputs) {
  const int64_t M = inputs.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(inputs.is_cuda() && topk_weights.is_cuda() && outputs.is_cuda(),
              "moe_mul_sum_top16_k1536_bf16 requires CUDA tensors");
  TORCH_CHECK(inputs.is_contiguous() && inputs.dim() == 3 &&
                  inputs.size(1) == 16 && inputs.size(2) == 1536 &&
                  inputs.scalar_type() == at::kBFloat16 &&
                  topk_weights.is_contiguous() && topk_weights.dim() == 2 &&
                  topk_weights.size(0) == M && topk_weights.size(1) == 16 &&
                  topk_weights.scalar_type() == at::kFloat &&
                  outputs.is_contiguous() && outputs.dim() == 2 &&
                  outputs.size(0) == M && outputs.size(1) == 1536 &&
                  outputs.scalar_type() == at::kBFloat16,
              "moe_mul_sum_top16_k1536_bf16 expects BF16 inputs [M, 16, 1536], FP32 weights [M, 16], BF16 outputs [M, 1536]");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(inputs.data_ptr()) |
                reinterpret_cast<uintptr_t>(outputs.data_ptr())) & 15u) == 0u,
              "moe_mul_sum_top16_k1536_bf16 requires 16B-aligned inputs/outputs");

  const int32_t* ids_i32 = nullptr;
  const int64_t* ids_i64 = nullptr;
  bool use_i64 = false;
  if (topk_ids.has_value() && topk_ids->defined()) {
    TORCH_CHECK(topk_ids->is_cuda() && topk_ids->is_contiguous() &&
                    topk_ids->dim() == 2 && topk_ids->size(0) == M && topk_ids->size(1) == 16 &&
                    (topk_ids->scalar_type() == at::kInt || topk_ids->scalar_type() == at::kLong),
                "moe_mul_sum_top16_k1536_bf16 expects int32/int64 topk_ids [M, 16]");
    if (topk_ids->scalar_type() == at::kLong) {
      ids_i64 = topk_ids->data_ptr<int64_t>();
      use_i64 = true;
    } else {
      ids_i32 = topk_ids->data_ptr<int32_t>();
    }
  }

  const c10::cuda::CUDAGuard guard(inputs.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const uint4* in_vec = reinterpret_cast<const uint4*>(inputs.data_ptr());
  const float* w_ptr = topk_weights.data_ptr<float>();
  uint4* out_vec = reinterpret_cast<uint4*>(outputs.data_ptr());

  if (M <= 96) {
    const dim3 grid(static_cast<unsigned int>(M), 6u);
    if (use_i64) {
      moe_mul_sum_top16_k1536_bf16_kernel<int64_t, 32, 16, false><<<grid, 32, 0, stream>>>(
          in_vec, w_ptr, ids_i64, out_vec);
    } else {
      moe_mul_sum_top16_k1536_bf16_kernel<int32_t, 32, 16, false><<<grid, 32, 0, stream>>>(
          in_vec, w_ptr, ids_i32, out_vec);
    }
  } else {
    const dim3 grid(static_cast<unsigned int>(M), 3u);
    if (use_i64) {
      moe_mul_sum_top16_k1536_bf16_kernel<int64_t, 64, 8, true><<<grid, 64, 0, stream>>>(
          in_vec, w_ptr, ids_i64, out_vec);
    } else {
      moe_mul_sum_top16_k1536_bf16_kernel<int32_t, 64, 8, true><<<grid, 64, 0, stream>>>(
          in_vec, w_ptr, ids_i32, out_vec);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =============================================================================
// 17. Wave 7 Prefill Ceiling Kernels:
//     - `per_token_fp8_quant_bf16` & `fused_sigmoid_gate_mul_fp8_quant_bf16`:
//       1-pass register-resident dynamic per-token FP8 activation quantization
//       for Rowwise W8A8 FP8 Tensor-Core GEMMs (0 second DRAM reads for K<=9216)
//     - `unpack_swa_prefix_fp8_ds_mla_bf16` & `swa_sink_mha_prefill_bf16`:
//       zero-spill SM121 Tensor-Core (`m16n8k16`, 2 CTAs/SM, 0-SMEM-P) sink-aware
//       contiguous sliding-window (`win=512`) 32-head MHA FlashAttention-2 prefill
//     - `roce_split_allgather_bf16` & `roce_split_reducescatter_rmsnorm_bf16`:
//       3-phase zero-C2C-contention SparkNet ABI v10 TP=2 Sequence-Parallel
//       AllGather and ReduceScatter (+ optional fused H=3072 Sandwich RMSNorm)
// =============================================================================

__device__ __forceinline__ float max_abs8_f32(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
  const float m01 = fmaxf(fabsf(v0), fabsf(v1));
  const float m23 = fmaxf(fabsf(v2), fabsf(v3));
  const float m45 = fmaxf(fabsf(v4), fabsf(v5));
  const float m67 = fmaxf(fabsf(v6), fabsf(v7));
  return fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));
}

__device__ __forceinline__ uint2 pack_f32x8_to_fp8_u2(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    float inv_scale) {
  uint2 out_u2;
  uint16_t* p16 = reinterpret_cast<uint16_t*>(&out_u2);
  p16[0] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v0 * inv_scale, v1 * inv_scale), __NV_SATFINITE, __NV_E4M3));
  p16[1] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v2 * inv_scale, v3 * inv_scale), __NV_SATFINITE, __NV_E4M3));
  p16[2] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v4 * inv_scale, v5 * inv_scale), __NV_SATFINITE, __NV_E4M3));
  p16[3] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
      make_float2(v6 * inv_scale, v7 * inv_scale), __NV_SATFINITE, __NV_E4M3));
  return out_u2;
}

__device__ __forceinline__ void apply_gate_mul8_f32(
    float& x0, float& x1, float& x2, float& x3,
    float& x4, float& x5, float& x6, float& x7,
    const __nv_bfloat16* g_ptr) {
  float g0, g1, g2, g3, g4, g5, g6, g7;
  load_bf16x8_f32(g_ptr, g0, g1, g2, g3, g4, g5, g6, g7);
  x0 = bf16_round_to_f32(x0 * exact_sigmoid(g0));
  x1 = bf16_round_to_f32(x1 * exact_sigmoid(g1));
  x2 = bf16_round_to_f32(x2 * exact_sigmoid(g2));
  x3 = bf16_round_to_f32(x3 * exact_sigmoid(g3));
  x4 = bf16_round_to_f32(x4 * exact_sigmoid(g4));
  x5 = bf16_round_to_f32(x5 * exact_sigmoid(g5));
  x6 = bf16_round_to_f32(x6 * exact_sigmoid(g6));
  x7 = bf16_round_to_f32(x7 * exact_sigmoid(g7));
}

template <int kThreads, bool kFourVecs, bool kFusedGate>
__global__ void __launch_bounds__(kThreads) per_token_fp8_quant_reg_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    uint2* __restrict__ out_fp8_vec8,
    float* __restrict__ scale_out_ptr,
    int64_t x_stride0,
    int64_t gate_stride0) {
  constexpr int kWarps = kThreads >> 5;
  __shared__ float smWarpMax[kWarps];
  __shared__ float smInvScale;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const __nv_bfloat16* x_row = x_ptr + row * x_stride0;
  const __nv_bfloat16* g_row = kFusedGate ? (gate_ptr + row * gate_stride0) : nullptr;

  float a0, a1, a2, a3, a4, a5, a6, a7;
  load_bf16x8_f32(x_row + tx * 8, a0, a1, a2, a3, a4, a5, a6, a7);
  if constexpr (kFusedGate) {
    apply_gate_mul8_f32(a0, a1, a2, a3, a4, a5, a6, a7, g_row + tx * 8);
  }
  float amax = max_abs8_f32(a0, a1, a2, a3, a4, a5, a6, a7);

  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
  if constexpr (kFourVecs) {
    load_bf16x8_f32(x_row + (kThreads + tx) * 8, b0, b1, b2, b3, b4, b5, b6, b7);
    load_bf16x8_f32(x_row + (2 * kThreads + tx) * 8, c0, c1, c2, c3, c4, c5, c6, c7);
    load_bf16x8_f32(x_row + (3 * kThreads + tx) * 8, d0, d1, d2, d3, d4, d5, d6, d7);
    if constexpr (kFusedGate) {
      apply_gate_mul8_f32(b0, b1, b2, b3, b4, b5, b6, b7, g_row + (kThreads + tx) * 8);
      apply_gate_mul8_f32(c0, c1, c2, c3, c4, c5, c6, c7, g_row + (2 * kThreads + tx) * 8);
      apply_gate_mul8_f32(d0, d1, d2, d3, d4, d5, d6, d7, g_row + (3 * kThreads + tx) * 8);
    }
    amax = fmaxf(amax, max_abs8_f32(b0, b1, b2, b3, b4, b5, b6, b7));
    amax = fmaxf(amax, max_abs8_f32(c0, c1, c2, c3, c4, c5, c6, c7));
    amax = fmaxf(amax, max_abs8_f32(d0, d1, d2, d3, d4, d5, d6, d7));
  }

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) {
    smWarpMax[warp_id] = amax;
  }
  __syncthreads();

  if (warp_id == 0) {
    float rmax = (lane < kWarps) ? smWarpMax[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, mask));
    }
    if (lane == 0) {
      const float scale = isfinite(rmax) ? fmaxf(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
      scale_out_ptr[row] = scale;
      smInvScale = 1.0f / scale;
    }
  }
  __syncthreads();

  const float inv_s = smInvScale;
  constexpr int kVecCols = kFourVecs ? (4 * kThreads) : kThreads;
  uint2* dst_row = out_fp8_vec8 + row * kVecCols;
  dst_row[tx] = pack_f32x8_to_fp8_u2(a0, a1, a2, a3, a4, a5, a6, a7, inv_s);
  if constexpr (kFourVecs) {
    dst_row[kThreads + tx] = pack_f32x8_to_fp8_u2(b0, b1, b2, b3, b4, b5, b6, b7, inv_s);
    dst_row[2 * kThreads + tx] = pack_f32x8_to_fp8_u2(c0, c1, c2, c3, c4, c5, c6, c7, inv_s);
    dst_row[3 * kThreads + tx] = pack_f32x8_to_fp8_u2(d0, d1, d2, d3, d4, d5, d6, d7, inv_s);
  }
}

template <bool kFusedGate>
__global__ void __launch_bounds__(256) per_token_fp8_quant_generic_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    uint2* __restrict__ out_fp8_vec8,
    float* __restrict__ scale_out_ptr,
    int64_t x_stride0,
    int64_t gate_stride0,
    int32_t vec_cols) {
  __shared__ float smWarpMax[8];
  __shared__ float smInvScale;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const __nv_bfloat16* x_row = x_ptr + row * x_stride0;
  const __nv_bfloat16* g_row = kFusedGate ? (gate_ptr + row * gate_stride0) : nullptr;

  float amax = 0.0f;
  for (int32_t vc = tx; vc < vec_cols; vc += 256) {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    load_bf16x8_f32(x_row + vc * 8, v0, v1, v2, v3, v4, v5, v6, v7);
    if constexpr (kFusedGate) {
      apply_gate_mul8_f32(v0, v1, v2, v3, v4, v5, v6, v7, g_row + vc * 8);
    }
    amax = fmaxf(amax, max_abs8_f32(v0, v1, v2, v3, v4, v5, v6, v7));
  }

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) {
    smWarpMax[warp_id] = amax;
  }
  __syncthreads();

  if (warp_id == 0) {
    float rmax = (lane < 8) ? smWarpMax[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, mask));
    }
    if (lane == 0) {
      const float scale = isfinite(rmax) ? fmaxf(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
      scale_out_ptr[row] = scale;
      smInvScale = 1.0f / scale;
    }
  }
  __syncthreads();

  const float inv_s = smInvScale;
  uint2* dst_row = out_fp8_vec8 + row * vec_cols;
  for (int32_t vc = tx; vc < vec_cols; vc += 256) {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    load_bf16x8_f32(x_row + vc * 8, v0, v1, v2, v3, v4, v5, v6, v7);
    if constexpr (kFusedGate) {
      apply_gate_mul8_f32(v0, v1, v2, v3, v4, v5, v6, v7, g_row + vc * 8);
    }
    dst_row[vc] = pack_f32x8_to_fp8_u2(v0, v1, v2, v3, v4, v5, v6, v7, inv_s);
  }
}

template <bool kFusedGate>
void launch_per_token_fp8_quant_impl(
    const at::Tensor& x,
    const at::Tensor& gate,
    at::Tensor& out_fp8,
    at::Tensor& scale_out) {
  const int64_t M = x.size(0);
  if (M <= 0) {
    return;
  }
  const int64_t K = x.size(1);
  TORCH_CHECK(x.is_cuda() && out_fp8.is_cuda() && scale_out.is_cuda(),
              "per_token_fp8_quant expects CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.scalar_type() == at::kBFloat16 &&
                  K >= 8 && (K & 7) == 0,
              "per_token_fp8_quant expects row-contiguous BF16 x [M, K] with K % 8 == 0");
  TORCH_CHECK(out_fp8.is_contiguous() && out_fp8.dim() == 2 &&
                  out_fp8.size(0) == M && out_fp8.size(1) == K &&
                  out_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) & 7u) == 0u,
              "per_token_fp8_quant expects 8B-aligned contiguous FP8 out_fp8 [M, K]");
  TORCH_CHECK(scale_out.is_contiguous() && scale_out.numel() == M &&
                  scale_out.scalar_type() == at::kFloat,
              "per_token_fp8_quant expects contiguous float32 scale_out [M] or [M, 1]");
  const __nv_bfloat16* g_ptr = nullptr;
  int64_t g_stride0 = 0;
  if constexpr (kFusedGate) {
    TORCH_CHECK(gate.is_cuda() && gate.dim() == 2 && gate.sizes() == x.sizes() &&
                    gate.stride(1) == 1 && gate.scalar_type() == at::kBFloat16,
                "fused_sigmoid_gate_mul_fp8_quant_bf16 expects matching BF16 gate [M, K]");
    g_ptr = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
    g_stride0 = gate.stride(0);
  }

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int grid_m = static_cast<unsigned int>(M);
  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  uint2* out_u2 = reinterpret_cast<uint2*>(out_fp8.data_ptr());
  float* sc_ptr = scale_out.data_ptr<float>();
  const int64_t x_stride0 = x.stride(0);

  if (K == 512) {
    per_token_fp8_quant_reg_bf16_kernel<64, false, kFusedGate><<<grid_m, 64, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 768) {
    per_token_fp8_quant_reg_bf16_kernel<96, false, kFusedGate><<<grid_m, 96, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 1024) {
    per_token_fp8_quant_reg_bf16_kernel<128, false, kFusedGate><<<grid_m, 128, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 1280) {
    per_token_fp8_quant_reg_bf16_kernel<160, false, kFusedGate><<<grid_m, 160, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 1536) {
    per_token_fp8_quant_reg_bf16_kernel<192, false, kFusedGate><<<grid_m, 192, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 3072) {
    per_token_fp8_quant_reg_bf16_kernel<384, false, kFusedGate><<<grid_m, 384, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 4096) {
    per_token_fp8_quant_reg_bf16_kernel<128, true, kFusedGate><<<grid_m, 128, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 4608) {
    per_token_fp8_quant_reg_bf16_kernel<576, false, kFusedGate><<<grid_m, 576, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 6144) {
    per_token_fp8_quant_reg_bf16_kernel<192, true, kFusedGate><<<grid_m, 192, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 6912) {
    per_token_fp8_quant_reg_bf16_kernel<864, false, kFusedGate><<<grid_m, 864, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 8192) {
    per_token_fp8_quant_reg_bf16_kernel<256, true, kFusedGate><<<grid_m, 256, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 9216) {
    per_token_fp8_quant_reg_bf16_kernel<288, true, kFusedGate><<<grid_m, 288, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else if (K == 16384) {
    per_token_fp8_quant_reg_bf16_kernel<512, true, kFusedGate><<<grid_m, 512, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0);
  } else {
    per_token_fp8_quant_generic_bf16_kernel<kFusedGate><<<grid_m, 256, 0, stream>>>(
        x_ptr, g_ptr, out_u2, sc_ptr, x_stride0, g_stride0, static_cast<int32_t>(K >> 3));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void per_token_fp8_quant_bf16(
    const at::Tensor& x,
    at::Tensor& out_fp8,
    at::Tensor& scale_out) {
  launch_per_token_fp8_quant_impl<false>(x, x, out_fp8, scale_out);
}

void fused_sigmoid_gate_mul_fp8_quant_bf16(
    const at::Tensor& x,
    const at::Tensor& gate,
    at::Tensor& out_fp8,
    at::Tensor& scale_out) {
  launch_per_token_fp8_quant_impl<true>(x, gate, out_fp8, scale_out);
}

template <bool kClamped>
__device__ __forceinline__ float swiglu_elem_bf16_round_f32_hy41(
    float g,
    float u,
    float limit) {
  if constexpr (kClamped) {
    g = (g > limit) ? limit : g;
    u = (u > limit) ? limit : ((u < -limit) ? -limit : u);
    const float silu_g = (g <= -88.0f) ? 0.0f : (g / (1.0f + expf(-g)));
    return bf16_round_to_f32(silu_g * u);
  } else {
    const float silu_g = g / (1.0f + expf(-g));
    return bf16_round_to_f32(silu_g * u);
  }
}

template <bool kClamped>
__device__ __forceinline__ void eval_swiglu8_bf16_round_f32_hy41(
    const __nv_bfloat16* __restrict__ g_ptr,
    const __nv_bfloat16* __restrict__ u_ptr,
    float limit,
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    float& v4,
    float& v5,
    float& v6,
    float& v7) {
  float g0, g1, g2, g3, g4, g5, g6, g7;
  float u0, u1, u2, u3, u4, u5, u6, u7;
  load_bf16x8_f32(g_ptr, g0, g1, g2, g3, g4, g5, g6, g7);
  load_bf16x8_f32(u_ptr, u0, u1, u2, u3, u4, u5, u6, u7);
  v0 = swiglu_elem_bf16_round_f32_hy41<kClamped>(g0, u0, limit);
  v1 = swiglu_elem_bf16_round_f32_hy41<kClamped>(g1, u1, limit);
  v2 = swiglu_elem_bf16_round_f32_hy41<kClamped>(g2, u2, limit);
  v3 = swiglu_elem_bf16_round_f32_hy41<kClamped>(g3, u3, limit);
  v4 = swiglu_elem_bf16_round_f32_hy41<kClamped>(g4, u4, limit);
  v5 = swiglu_elem_bf16_round_f32_hy41<kClamped>(g5, u5, limit);
  v6 = swiglu_elem_bf16_round_f32_hy41<kClamped>(g6, u6, limit);
  v7 = swiglu_elem_bf16_round_f32_hy41<kClamped>(g7, u7, limit);
}

template <int kThreads, bool kFourVecs, bool kClamped>
__global__ void __launch_bounds__(kThreads) swiglu_fp8_quant_reg_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    uint2* __restrict__ out_fp8_vec8,
    float* __restrict__ scale_out_ptr,
    int64_t gu_stride0,
    float limit) {
  constexpr int kWarps = kThreads / 32;
  constexpr int kVecCols = kFourVecs ? (4 * kThreads) : kThreads;
  constexpr int kInter = kVecCols * 8;
  __shared__ float smWarpMax[kWarps];
  __shared__ float smInvScale;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const __nv_bfloat16* g_row = gate_up_ptr + row * gu_stride0;
  const __nv_bfloat16* u_row = g_row + kInter;

  float a0, a1, a2, a3, a4, a5, a6, a7;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

  eval_swiglu8_bf16_round_f32_hy41<kClamped>(
      g_row + tx * 8, u_row + tx * 8, limit, a0, a1, a2, a3, a4, a5, a6, a7);
  float amax = max_abs8_f32(a0, a1, a2, a3, a4, a5, a6, a7);

  if constexpr (kFourVecs) {
    eval_swiglu8_bf16_round_f32_hy41<kClamped>(
        g_row + (kThreads + tx) * 8,
        u_row + (kThreads + tx) * 8,
        limit,
        b0, b1, b2, b3, b4, b5, b6, b7);
    amax = fmaxf(amax, max_abs8_f32(b0, b1, b2, b3, b4, b5, b6, b7));

    eval_swiglu8_bf16_round_f32_hy41<kClamped>(
        g_row + (2 * kThreads + tx) * 8,
        u_row + (2 * kThreads + tx) * 8,
        limit,
        c0, c1, c2, c3, c4, c5, c6, c7);
    amax = fmaxf(amax, max_abs8_f32(c0, c1, c2, c3, c4, c5, c6, c7));

    eval_swiglu8_bf16_round_f32_hy41<kClamped>(
        g_row + (3 * kThreads + tx) * 8,
        u_row + (3 * kThreads + tx) * 8,
        limit,
        d0, d1, d2, d3, d4, d5, d6, d7);
    amax = fmaxf(amax, max_abs8_f32(d0, d1, d2, d3, d4, d5, d6, d7));
  }

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) {
    smWarpMax[warp_id] = amax;
  }
  __syncthreads();

  if (warp_id == 0) {
    float rmax = (lane < kWarps) ? smWarpMax[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, mask));
    }
    if (lane == 0) {
      const float scale = isfinite(rmax) ? fmaxf(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
      scale_out_ptr[row] = scale;
      smInvScale = 1.0f / scale;
    }
  }
  __syncthreads();

  const float inv_s = smInvScale;
  uint2* dst_row = out_fp8_vec8 + row * kVecCols;
  dst_row[tx] = pack_f32x8_to_fp8_u2(a0, a1, a2, a3, a4, a5, a6, a7, inv_s);
  if constexpr (kFourVecs) {
    dst_row[kThreads + tx] = pack_f32x8_to_fp8_u2(b0, b1, b2, b3, b4, b5, b6, b7, inv_s);
    dst_row[2 * kThreads + tx] = pack_f32x8_to_fp8_u2(c0, c1, c2, c3, c4, c5, c6, c7, inv_s);
    dst_row[3 * kThreads + tx] = pack_f32x8_to_fp8_u2(d0, d1, d2, d3, d4, d5, d6, d7, inv_s);
  }
}

template <bool kClamped>
__global__ void __launch_bounds__(256) swiglu_fp8_quant_generic_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    uint2* __restrict__ out_fp8_vec8,
    float* __restrict__ scale_out_ptr,
    int64_t gu_stride0,
    int32_t vec_cols,
    float limit) {
  __shared__ float smWarpMax[8];
  __shared__ float smInvScale;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int64_t inter_dim = static_cast<int64_t>(vec_cols) * 8;

  const __nv_bfloat16* g_row = gate_up_ptr + row * gu_stride0;
  const __nv_bfloat16* u_row = g_row + inter_dim;

  float amax = 0.0f;
  for (int32_t vc = tx; vc < vec_cols; vc += 256) {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    eval_swiglu8_bf16_round_f32_hy41<kClamped>(
        g_row + vc * 8, u_row + vc * 8, limit, v0, v1, v2, v3, v4, v5, v6, v7);
    amax = fmaxf(amax, max_abs8_f32(v0, v1, v2, v3, v4, v5, v6, v7));
  }
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) {
    smWarpMax[warp_id] = amax;
  }
  __syncthreads();
  if (warp_id == 0) {
    float rmax = (lane < 8) ? smWarpMax[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, mask));
    }
    if (lane == 0) {
      const float scale = isfinite(rmax) ? fmaxf(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
      scale_out_ptr[row] = scale;
      smInvScale = 1.0f / scale;
    }
  }
  __syncthreads();

  const float inv_s = smInvScale;
  uint2* dst_row = out_fp8_vec8 + row * vec_cols;
  for (int32_t vc = tx; vc < vec_cols; vc += 256) {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    eval_swiglu8_bf16_round_f32_hy41<kClamped>(
        g_row + vc * 8, u_row + vc * 8, limit, v0, v1, v2, v3, v4, v5, v6, v7);
    dst_row[vc] = pack_f32x8_to_fp8_u2(v0, v1, v2, v3, v4, v5, v6, v7, inv_s);
  }
}

template <bool kClamped>
void launch_swiglu_fp8_quant_dispatch_hy41(
    const __nv_bfloat16* gu_ptr,
    uint2* out_u2,
    float* sc_ptr,
    int64_t M,
    int64_t I,
    int64_t gu_stride0,
    float lim,
    cudaStream_t stream) {
  const unsigned int grid_m = static_cast<unsigned int>(M);
  if (I == 768) {
    swiglu_fp8_quant_reg_bf16_kernel<96, false, kClamped><<<grid_m, 96, 0, stream>>>(
        gu_ptr, out_u2, sc_ptr, gu_stride0, lim);
  } else if (I == 1536) {
    swiglu_fp8_quant_reg_bf16_kernel<192, false, kClamped><<<grid_m, 192, 0, stream>>>(
        gu_ptr, out_u2, sc_ptr, gu_stride0, lim);
  } else if (I == 4608) {
    swiglu_fp8_quant_reg_bf16_kernel<576, false, kClamped><<<grid_m, 576, 0, stream>>>(
        gu_ptr, out_u2, sc_ptr, gu_stride0, lim);
  } else if (I == 9216) {
    swiglu_fp8_quant_reg_bf16_kernel<288, true, kClamped><<<grid_m, 288, 0, stream>>>(
        gu_ptr, out_u2, sc_ptr, gu_stride0, lim);
  } else {
    swiglu_fp8_quant_generic_bf16_kernel<kClamped><<<grid_m, 256, 0, stream>>>(
        gu_ptr, out_u2, sc_ptr, gu_stride0, static_cast<int32_t>(I >> 3), lim);
  }
}

void clamped_swiglu_fp8_quant_bf16(
    const at::Tensor& gate_up,
    at::Tensor& out_fp8,
    at::Tensor& scale_out,
    double limit) {
  const int64_t M = gate_up.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(gate_up.is_cuda() && out_fp8.is_cuda() && scale_out.is_cuda(),
              "clamped_swiglu_fp8_quant_bf16 requires CUDA tensors");
  TORCH_CHECK(gate_up.dim() == 2 && gate_up.stride(1) == 1 &&
                  gate_up.scalar_type() == at::kBFloat16 &&
                  (gate_up.size(1) & 15) == 0 && gate_up.size(1) >= 16,
              "clamped_swiglu_fp8_quant_bf16 expects row-contiguous BF16 gate_up [M, 2*I] with I % 8 == 0");
  const int64_t I = gate_up.size(1) >> 1;
  TORCH_CHECK(out_fp8.is_contiguous() && out_fp8.dim() == 2 &&
                  out_fp8.size(0) == M && out_fp8.size(1) == I &&
                  out_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) & 7u) == 0u,
              "clamped_swiglu_fp8_quant_bf16 expects 8B-aligned contiguous FP8 out_fp8 [M, I]");
  TORCH_CHECK(scale_out.is_contiguous() && scale_out.numel() == M &&
                  scale_out.scalar_type() == at::kFloat,
              "clamped_swiglu_fp8_quant_bf16 expects contiguous float32 scale_out [M] or [M, 1]");

  const c10::cuda::CUDAGuard guard(gate_up.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const __nv_bfloat16* gu_ptr = reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr());
  uint2* out_u2 = reinterpret_cast<uint2*>(out_fp8.data_ptr());
  float* sc_ptr = scale_out.data_ptr<float>();
  const float lim = static_cast<float>(limit);
  if (std::isfinite(lim) && lim > 0.0f) {
    launch_swiglu_fp8_quant_dispatch_hy41<true>(
        gu_ptr, out_u2, sc_ptr, M, I, gate_up.stride(0), lim, stream);
  } else {
    launch_swiglu_fp8_quant_dispatch_hy41<false>(
        gu_ptr, out_u2, sc_ptr, M, I, gate_up.stride(0), 0.0f, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(384, 2) add_rmsnorm_h3072_bf16_kernel(
    uint4* __restrict__ out_vec,               // [M, 384] uint4 (in/out)
    const uint4* __restrict__ add1_vec,        // [M, 384] uint4
    const uint4* __restrict__ add2_vec,        // optional [M, 384] uint4 or nullptr
    const uint4* __restrict__ norm_w_vec,      // optional [384] uint4 or nullptr
    int64_t out_stride_vec,
    int64_t add1_stride_vec,
    int64_t add2_stride_vec,
    float eps) {
  __shared__ float smWarpSq[12];
  __shared__ float smInvRms;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  uint4 s_u4 = add_bf16x8_u4(
      out_vec[row * out_stride_vec + tx],
      add1_vec[row * add1_stride_vec + tx]);
  if (add2_vec != nullptr) {
    s_u4 = add_bf16x8_u4(s_u4, add2_vec[row * add2_stride_vec + tx]);
  }
  if (norm_w_vec == nullptr) {
    out_vec[row * out_stride_vec + tx] = s_u4;
    return;
  }

  const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&s_u4);
  const float2 f01 = __bfloat1622float2(s2[0]);
  const float2 f23 = __bfloat1622float2(s2[1]);
  const float2 f45 = __bfloat1622float2(s2[2]);
  const float2 f67 = __bfloat1622float2(s2[3]);

  float sq = ((f01.x * f01.x + f01.y * f01.y) + (f23.x * f23.x + f23.y * f23.y)) +
             ((f45.x * f45.x + f45.y * f45.y) + (f67.x * f67.x + f67.y * f67.y));
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, mask);
  }
  if (lane == 0) {
    smWarpSq[warp_id] = sq;
  }
  __syncthreads();
  if (warp_id == 0) {
    float acc = (lane < 12) ? smWarpSq[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) {
      smInvRms = rsqrtf(acc * (1.0f / 3072.0f) + eps);
    }
  }
  __syncthreads();

  const float inv_rms = smInvRms;
  const uint4 nw_u4 = norm_w_vec[tx];
  const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u4);
  const float2 w01 = __bfloat1622float2(nw2[0]);
  const float2 w23 = __bfloat1622float2(nw2[1]);
  const float2 w45 = __bfloat1622float2(nw2[2]);
  const float2 w67 = __bfloat1622float2(nw2[3]);

  uint4 out_u4;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
  o2[0] = __floats2bfloat162_rn((f01.x * inv_rms) * w01.x, (f01.y * inv_rms) * w01.y);
  o2[1] = __floats2bfloat162_rn((f23.x * inv_rms) * w23.x, (f23.y * inv_rms) * w23.y);
  o2[2] = __floats2bfloat162_rn((f45.x * inv_rms) * w45.x, (f45.y * inv_rms) * w45.y);
  o2[3] = __floats2bfloat162_rn((f67.x * inv_rms) * w67.x, (f67.y * inv_rms) * w67.y);
  out_vec[row * out_stride_vec + tx] = out_u4;
}

void add_rmsnorm_h3072_bf16(
    at::Tensor& out,
    const at::Tensor& add1,
    const c10::optional<at::Tensor>& add2,
    const c10::optional<at::Tensor>& norm_weight,
    double eps) {
  const int64_t M = out.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(out.is_cuda() && add1.is_cuda(),
              "add_rmsnorm_h3072_bf16 requires CUDA tensors");
  TORCH_CHECK(out.dim() == 2 && out.size(1) == 3072 && out.stride(1) == 1 &&
                  (out.stride(0) & 7) == 0 && out.scalar_type() == at::kBFloat16 &&
                  add1.dim() == 2 && add1.size(0) == M && add1.size(1) == 3072 &&
                  add1.stride(1) == 1 && (add1.stride(0) & 7) == 0 &&
                  add1.scalar_type() == at::kBFloat16,
              "add_rmsnorm_h3072_bf16 expects 16B-row-aligned BF16 [M, 3072] out and add1");
  uintptr_t align_mask = reinterpret_cast<uintptr_t>(out.data_ptr()) |
                         reinterpret_cast<uintptr_t>(add1.data_ptr());
  const uint4* add2_ptr = nullptr;
  int64_t add2_s0 = 0;
  if (add2.has_value() && add2->defined()) {
    TORCH_CHECK(add2->is_cuda() && add2->dim() == 2 &&
                    add2->size(0) == M && add2->size(1) == 3072 &&
                    add2->stride(1) == 1 && (add2->stride(0) & 7) == 0 &&
                    add2->scalar_type() == at::kBFloat16,
                "add_rmsnorm_h3072_bf16 invalid optional add2 [M, 3072]");
    add2_ptr = reinterpret_cast<const uint4*>(add2->data_ptr());
    add2_s0 = add2->stride(0) >> 3;
    align_mask |= reinterpret_cast<uintptr_t>(add2_ptr);
  }
  const uint4* nw_ptr = nullptr;
  if (norm_weight.has_value() && norm_weight->defined()) {
    TORCH_CHECK(norm_weight->is_cuda() && norm_weight->is_contiguous() &&
                    norm_weight->numel() == 3072 &&
                    norm_weight->scalar_type() == at::kBFloat16,
                "add_rmsnorm_h3072_bf16 expects contiguous BF16 norm_weight [3072]");
    nw_ptr = reinterpret_cast<const uint4*>(norm_weight->data_ptr());
    align_mask |= reinterpret_cast<uintptr_t>(nw_ptr);
  }
  TORCH_CHECK((align_mask & 15u) == 0u,
              "add_rmsnorm_h3072_bf16 requires 16B-aligned pointers");

  const c10::cuda::CUDAGuard guard(out.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  add_rmsnorm_h3072_bf16_kernel<<<static_cast<unsigned int>(M), 384, 0, stream>>>(
      reinterpret_cast<uint4*>(out.data_ptr()),
      reinterpret_cast<const uint4*>(add1.data_ptr()),
      add2_ptr,
      nw_ptr,
      out.stride(0) >> 3,
      add1.stride(0) >> 3,
      add2_s0,
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// --- 30-Layer SWA (win=512, 32h) Prefix Unpacker & Contiguous MHA Prefill ---

__global__ void __launch_bounds__(64, 8) unpack_swa_prefix_fp8_ds_mla_bf16_kernel(
    const uint8_t* __restrict__ kv_rows_ptr,      // [total_phys_rows, 656] uint8
    const int32_t* __restrict__ block_table_ptr,  // [>=num_reqs, max_blocks] int32
    const int32_t* __restrict__ q_start_ptr,      // [num_reqs + 1] int32
    const int32_t* __restrict__ seq_lens_ptr,     // [>=num_reqs] int32
    uint4* __restrict__ out_kv_c_vec,             // [num_reqs * prefix_cap, 64] uint4 (512 BF16)
    uint4* __restrict__ out_k_pe_vec,             // [num_reqs * prefix_cap, 8] uint4 (64 BF16)
    int64_t total_phys_rows,
    int64_t kv_row_stride_bytes,
    int64_t bt_stride0,
    int32_t max_blocks,
    int32_t block_size,
    int32_t block_stride_rows,
    int32_t prefix_cap,
    int32_t window_minus_1) {
  const int r = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int tx = static_cast<int>(threadIdx.x);  // 0..63

  const int64_t dst_row = static_cast<int64_t>(r) * prefix_cap + s;
  const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

  const int32_t qs = q_start_ptr[r];
  const int32_t qe = q_start_ptr[r + 1];
  const int32_t ql = (qe > qs) ? (qe - qs) : 0;
  const int32_t sl = seq_lens_ptr[r];
  const int32_t ctx = (sl > ql) ? (sl - ql) : 0;
  const int32_t p_len = (ctx < window_minus_1) ? ctx : window_minus_1;

  if (ql <= 0 || s >= p_len) {
    out_kv_c_vec[dst_row * 64 + tx] = zero_u4;
    if (tx < 8) {
      out_k_pe_vec[dst_row * 8 + tx] = zero_u4;
    }
    return;
  }

  const int32_t logical_tok = (ctx - p_len) + s;
  const int32_t blk_id = logical_tok / block_size;
  const int32_t in_blk = logical_tok - blk_id * block_size;
  if (blk_id < 0 || blk_id >= max_blocks) {
    out_kv_c_vec[dst_row * 64 + tx] = zero_u4;
    if (tx < 8) {
      out_k_pe_vec[dst_row * 8 + tx] = zero_u4;
    }
    return;
  }

  const int32_t phys_blk = block_table_ptr[static_cast<int64_t>(r) * bt_stride0 + blk_id];
  const int64_t phys_row = static_cast<int64_t>(phys_blk) * block_stride_rows + in_blk;
  if (phys_blk < 0 || phys_row < 0 || phys_row >= total_phys_rows) {
    out_kv_c_vec[dst_row * 64 + tx] = zero_u4;
    if (tx < 8) {
      out_k_pe_vec[dst_row * 8 + tx] = zero_u4;
    }
    return;
  }

  const uint8_t* rec = kv_rows_ptr + phys_row * kv_row_stride_bytes;
  const float4 sc4 = *reinterpret_cast<const float4*>(rec + 512);
  const uint2 fp8_u2 = reinterpret_cast<const uint2*>(rec)[tx];
  const float sc = (tx < 32) ? ((tx < 16) ? sc4.x : sc4.y) : ((tx < 48) ? sc4.z : sc4.w);
  out_kv_c_vec[dst_row * 64 + tx] = dequant_fp8x8_to_bf16_u4(fp8_u2, sc);
  if (tx < 8) {
    out_k_pe_vec[dst_row * 8 + tx] = reinterpret_cast<const uint4*>(rec + 528)[tx];
  }
}

void unpack_swa_prefix_fp8_ds_mla_bf16(
    const at::Tensor& kv_rows,
    const at::Tensor& block_table,
    const at::Tensor& query_start_loc,
    const at::Tensor& seq_lens,
    at::Tensor& out_kv_c,
    at::Tensor& out_k_pe,
    int64_t block_size,
    int64_t block_stride_rows,
    int64_t prefix_cap,
    int64_t window_minus_1) {
  const int64_t num_reqs = query_start_loc.numel() - 1;
  if (num_reqs <= 0 || prefix_cap <= 0) {
    return;
  }
  TORCH_CHECK(kv_rows.is_cuda() && block_table.is_cuda() && query_start_loc.is_cuda() &&
                  seq_lens.is_cuda() && out_kv_c.is_cuda() && out_k_pe.is_cuda(),
              "unpack_swa_prefix_fp8_ds_mla_bf16 requires CUDA tensors");
  TORCH_CHECK(kv_rows.dim() == 2 && kv_rows.size(1) == 656 && kv_rows.stride(1) == 1 &&
                  kv_rows.scalar_type() == at::kByte &&
                  (reinterpret_cast<uintptr_t>(kv_rows.data_ptr()) & 15u) == 0u &&
                  (kv_rows.stride(0) & 15) == 0,
              "unpack_swa_prefix_fp8_ds_mla_bf16 expects 16B-aligned uint8 kv_rows [rows, 656]");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) >= num_reqs &&
                  block_table.stride(1) == 1 && block_table.scalar_type() == at::kInt,
              "unpack_swa_prefix_fp8_ds_mla_bf16 expects int32 block_table");
  TORCH_CHECK(query_start_loc.is_contiguous() && query_start_loc.scalar_type() == at::kInt &&
                  seq_lens.is_contiguous() && seq_lens.scalar_type() == at::kInt &&
                  seq_lens.numel() >= num_reqs,
              "unpack_swa_prefix_fp8_ds_mla_bf16 expects contiguous int32 query_start_loc/seq_lens");
  TORCH_CHECK(out_kv_c.is_contiguous() && out_kv_c.dim() == 2 &&
                  out_kv_c.size(0) == num_reqs * prefix_cap && out_kv_c.size(1) == 512 &&
                  out_kv_c.scalar_type() == at::kBFloat16 &&
                  out_k_pe.is_contiguous() && out_k_pe.dim() == 2 &&
                  out_k_pe.size(0) == num_reqs * prefix_cap && out_k_pe.size(1) == 64 &&
                  out_k_pe.scalar_type() == at::kBFloat16 &&
                  ((reinterpret_cast<uintptr_t>(out_kv_c.data_ptr()) |
                    reinterpret_cast<uintptr_t>(out_k_pe.data_ptr())) & 15u) == 0u,
              "unpack_swa_prefix_fp8_ds_mla_bf16 output tensor shape/alignment mismatch");
  TORCH_CHECK(block_size > 0 && window_minus_1 >= 0 && window_minus_1 < prefix_cap,
              "unpack_swa_prefix_fp8_ds_mla_bf16 invalid window_minus_1 / prefix_cap");

  const c10::cuda::CUDAGuard guard(kv_rows.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(num_reqs), static_cast<unsigned int>(prefix_cap));
  unpack_swa_prefix_fp8_ds_mla_bf16_kernel<<<grid, 64, 0, stream>>>(
      kv_rows.data_ptr<uint8_t>(),
      block_table.data_ptr<int32_t>(),
      query_start_loc.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(),
      reinterpret_cast<uint4*>(out_kv_c.data_ptr()),
      reinterpret_cast<uint4*>(out_k_pe.data_ptr()),
      kv_rows.size(0),
      kv_rows.stride(0),
      block_table.stride(0),
      static_cast<int32_t>(block_table.size(1)),
      static_cast<int32_t>(block_size),
      static_cast<int32_t>(block_stride_rows),
      static_cast<int32_t>(prefix_cap),
      static_cast<int32_t>(window_minus_1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ void dequant_fp8x8_bf16_round_f32_hy41(
    uint2 fp8_8,
    float scale,
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    float& v4,
    float& v5,
    float& v6,
    float& v7) {
  const uint16_t p0 = static_cast<uint16_t>(fp8_8.x & 0xFFFFu);
  const uint16_t p1 = static_cast<uint16_t>(fp8_8.x >> 16);
  const uint16_t p2 = static_cast<uint16_t>(fp8_8.y & 0xFFFFu);
  const uint16_t p3 = static_cast<uint16_t>(fp8_8.y >> 16);

  const __half2_raw hr0 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p0), __NV_E4M3);
  const __half2_raw hr1 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p1), __NV_E4M3);
  const __half2_raw hr2 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p2), __NV_E4M3);
  const __half2_raw hr3 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p3), __NV_E4M3);

  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hr0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hr1));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr2));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hr3));

  const float2 b0 = __bfloat1622float2(
      __floats2bfloat162_rn(__fmul_rn(f0.x, scale), __fmul_rn(f0.y, scale)));
  const float2 b1 = __bfloat1622float2(
      __floats2bfloat162_rn(__fmul_rn(f1.x, scale), __fmul_rn(f1.y, scale)));
  const float2 b2 = __bfloat1622float2(
      __floats2bfloat162_rn(__fmul_rn(f2.x, scale), __fmul_rn(f2.y, scale)));
  const float2 b3 = __bfloat1622float2(
      __floats2bfloat162_rn(__fmul_rn(f3.x, scale), __fmul_rn(f3.y, scale)));

  v0 = b0.x;
  v1 = b0.y;
  v2 = b1.x;
  v3 = b1.y;
  v4 = b2.x;
  v5 = b2.y;
  v6 = b3.x;
  v7 = b3.y;
}

__global__ void __launch_bounds__(64, 8) unpack_quant_swa_prefix_fp8_ds_mla_hy41_kernel(
    const uint8_t* __restrict__ kv_rows_ptr,      // [total_phys_rows, 656] uint8
    const int32_t* __restrict__ block_table_ptr,  // [>=num_reqs, max_blocks] int32
    const int32_t* __restrict__ q_start_ptr,      // [num_reqs + 1] int32
    const int32_t* __restrict__ seq_lens_ptr,     // [>=num_reqs] int32
    uint2* __restrict__ out_kv_c_fp8_vec8,        // [num_reqs * prefix_cap, 64] uint2 (512 FP8)
    float* __restrict__ out_kv_c_scale_ptr,       // [num_reqs * prefix_cap] float32
    uint4* __restrict__ out_k_pe_vec,             // [num_reqs * prefix_cap, 8] uint4 (64 BF16)
    int64_t total_phys_rows,
    int64_t kv_row_stride_bytes,
    int64_t bt_stride0,
    int32_t max_blocks,
    int32_t block_size,
    int32_t block_stride_rows,
    int32_t prefix_cap,
    int32_t window_minus_1) {
  __shared__ float smWarpMax[2];
  __shared__ float smInvScale;

  const int r = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int tx = static_cast<int>(threadIdx.x);  // 0..63
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const int64_t dst_row = static_cast<int64_t>(r) * prefix_cap + s;
  const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
  const uint2 zero_u2 = make_uint2(0u, 0u);

  const int32_t qs = q_start_ptr[r];
  const int32_t qe = q_start_ptr[r + 1];
  const int32_t ql = (qe > qs) ? (qe - qs) : 0;
  const int32_t sl = seq_lens_ptr[r];
  const int32_t ctx = (sl > ql) ? (sl - ql) : 0;
  const int32_t p_len = (ctx < window_minus_1) ? ctx : window_minus_1;

  if (ql <= 0 || s >= p_len) {
    out_kv_c_fp8_vec8[dst_row * 64 + tx] = zero_u2;
    if (tx == 0) {
      out_kv_c_scale_ptr[dst_row] = 1e-12f;
    }
    if (tx < 8) {
      out_k_pe_vec[dst_row * 8 + tx] = zero_u4;
    }
    return;
  }

  const int32_t logical_tok = (ctx - p_len) + s;
  const int32_t blk_id = logical_tok / block_size;
  const int32_t in_blk = logical_tok - blk_id * block_size;
  if (blk_id < 0 || blk_id >= max_blocks) {
    out_kv_c_fp8_vec8[dst_row * 64 + tx] = zero_u2;
    if (tx == 0) {
      out_kv_c_scale_ptr[dst_row] = 1e-12f;
    }
    if (tx < 8) {
      out_k_pe_vec[dst_row * 8 + tx] = zero_u4;
    }
    return;
  }

  const int32_t phys_blk = block_table_ptr[static_cast<int64_t>(r) * bt_stride0 + blk_id];
  const int64_t phys_row = static_cast<int64_t>(phys_blk) * block_stride_rows + in_blk;
  if (phys_blk < 0 || phys_row < 0 || phys_row >= total_phys_rows) {
    out_kv_c_fp8_vec8[dst_row * 64 + tx] = zero_u2;
    if (tx == 0) {
      out_kv_c_scale_ptr[dst_row] = 1e-12f;
    }
    if (tx < 8) {
      out_k_pe_vec[dst_row * 8 + tx] = zero_u4;
    }
    return;
  }

  const uint8_t* rec = kv_rows_ptr + phys_row * kv_row_stride_bytes;
  if (tx < 8) {
    out_k_pe_vec[dst_row * 8 + tx] = reinterpret_cast<const uint4*>(rec + 528)[tx];
  }
  const float4 sc4 = *reinterpret_cast<const float4*>(rec + 512);
  const uint2 fp8_u2 = reinterpret_cast<const uint2*>(rec)[tx];
  const float sc = (tx < 32) ? ((tx < 16) ? sc4.x : sc4.y) : ((tx < 48) ? sc4.z : sc4.w);

  float a0, a1, a2, a3, a4, a5, a6, a7;
  dequant_fp8x8_bf16_round_f32_hy41(fp8_u2, sc, a0, a1, a2, a3, a4, a5, a6, a7);
  float amax = max_abs8_f32(a0, a1, a2, a3, a4, a5, a6, a7);

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) {
    smWarpMax[warp_id] = amax;
  }
  __syncthreads();

  if (warp_id == 0) {
    float rmax = (lane < 2) ? smWarpMax[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, mask));
    }
    if (lane == 0) {
      const float scale = isfinite(rmax) ? fmaxf(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
      out_kv_c_scale_ptr[dst_row] = scale;
      smInvScale = 1.0f / scale;
    }
  }
  __syncthreads();

  out_kv_c_fp8_vec8[dst_row * 64 + tx] =
      pack_f32x8_to_fp8_u2(a0, a1, a2, a3, a4, a5, a6, a7, smInvScale);
}

void unpack_quant_swa_prefix_fp8_ds_mla_hy41(
    const at::Tensor& kv_rows,
    const at::Tensor& block_table,
    const at::Tensor& query_start_loc,
    const at::Tensor& seq_lens,
    at::Tensor& out_kv_c_fp8,
    at::Tensor& out_kv_c_scale,
    at::Tensor& out_k_pe,
    int64_t block_size,
    int64_t block_stride_rows,
    int64_t prefix_cap,
    int64_t window_minus_1) {
  TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.numel() >= 1,
              "unpack_quant_swa_prefix_fp8_ds_mla_hy41 expects 1D query_start_loc with numel >= 1");
  const int64_t num_reqs = query_start_loc.numel() - 1;
  if (num_reqs <= 0 || prefix_cap <= 0) {
    return;
  }
  TORCH_CHECK(num_reqs <= INT32_MAX && prefix_cap <= 65535,
              "unpack_quant_swa_prefix_fp8_ds_mla_hy41 grid bounds exceeded");
  TORCH_CHECK(kv_rows.is_cuda() && block_table.is_cuda() && query_start_loc.is_cuda() &&
                  seq_lens.is_cuda() && out_kv_c_fp8.is_cuda() &&
                  out_kv_c_scale.is_cuda() && out_k_pe.is_cuda(),
              "unpack_quant_swa_prefix_fp8_ds_mla_hy41 requires CUDA tensors");
  TORCH_CHECK(kv_rows.dim() == 2 && kv_rows.size(1) == 656 && kv_rows.stride(1) == 1 &&
                  kv_rows.stride(0) >= 656 &&
                  kv_rows.scalar_type() == at::kByte &&
                  (reinterpret_cast<uintptr_t>(kv_rows.data_ptr()) & 15u) == 0u &&
                  (kv_rows.stride(0) & 15) == 0,
              "unpack_quant_swa_prefix_fp8_ds_mla_hy41 expects 16B-aligned uint8 kv_rows [rows, 656]");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) >= num_reqs &&
                  block_table.size(1) <= INT32_MAX &&
                  block_table.stride(1) == 1 && block_table.scalar_type() == at::kInt,
              "unpack_quant_swa_prefix_fp8_ds_mla_hy41 expects int32 block_table");
  TORCH_CHECK(query_start_loc.is_contiguous() && query_start_loc.scalar_type() == at::kInt &&
                  seq_lens.is_contiguous() && seq_lens.scalar_type() == at::kInt &&
                  seq_lens.numel() >= num_reqs,
              "unpack_quant_swa_prefix_fp8_ds_mla_hy41 expects contiguous int32 query_start_loc/seq_lens");
  const int64_t total_p_rows = num_reqs * prefix_cap;
  TORCH_CHECK(out_kv_c_fp8.is_contiguous() && out_kv_c_fp8.dim() == 2 &&
                  out_kv_c_fp8.size(0) == total_p_rows && out_kv_c_fp8.size(1) == 512 &&
                  out_kv_c_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(out_kv_c_fp8.data_ptr()) & 7u) == 0u &&
                  out_kv_c_scale.is_contiguous() && out_kv_c_scale.numel() == total_p_rows &&
                  out_kv_c_scale.scalar_type() == at::kFloat &&
                  out_k_pe.is_contiguous() && out_k_pe.dim() == 2 &&
                  out_k_pe.size(0) == total_p_rows && out_k_pe.size(1) == 64 &&
                  out_k_pe.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(out_k_pe.data_ptr()) & 15u) == 0u,
              "unpack_quant_swa_prefix_fp8_ds_mla_hy41 output tensor shape/alignment mismatch");
  TORCH_CHECK(block_size > 0 && block_size <= INT32_MAX && block_stride_rows >= block_size && block_stride_rows <= INT32_MAX && window_minus_1 >= 0 && window_minus_1 < prefix_cap,
              "unpack_quant_swa_prefix_fp8_ds_mla_hy41 invalid block_stride_rows / window_minus_1 / prefix_cap");

  const c10::cuda::CUDAGuard guard(kv_rows.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(num_reqs), static_cast<unsigned int>(prefix_cap));
  unpack_quant_swa_prefix_fp8_ds_mla_hy41_kernel<<<grid, 64, 0, stream>>>(
      kv_rows.data_ptr<uint8_t>(),
      block_table.data_ptr<int32_t>(),
      query_start_loc.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(),
      reinterpret_cast<uint2*>(out_kv_c_fp8.data_ptr()),
      out_kv_c_scale.data_ptr<float>(),
      reinterpret_cast<uint4*>(out_k_pe.data_ptr()),
      kv_rows.size(0),
      kv_rows.stride(0),
      block_table.stride(0),
      static_cast<int32_t>(block_table.size(1)),
      static_cast<int32_t>(block_size),
      static_cast<int32_t>(block_stride_rows),
      static_cast<int32_t>(prefix_cap),
      static_cast<int32_t>(window_minus_1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#define HY41_SWA_32_TILES(OP) \
  OP(0); OP(1); OP(2); OP(3); OP(4); OP(5); OP(6); OP(7); \
  OP(8); OP(9); OP(10); OP(11); OP(12); OP(13); OP(14); OP(15); \
  OP(16); OP(17); OP(18); OP(19); OP(20); OP(21); OP(22); OP(23); \
  OP(24); OP(25); OP(26); OP(27); OP(28); OP(29); OP(30); OP(31)

struct SwaMha32hSmem {
  uint4 smQ[64][32];   // 32,768 B (64 query rows x 256 BF16)
  uint4 smKV[32][32];  // 16,384 B (32 key/val rows x 256 BF16)
  int4 smReqInfo;      //     16 B (req_id, q_start, q_len, q_tile_start)
  int2 smCtxInfo;      //      8 B (p_len, q_tile_end)
};  // Total = 49,176 B (48.02 KiB -> 2 CTAs/SM = 98,352 B <= 99.0 KiB SM121 SMEM!)

__global__ void __launch_bounds__(128, 2) swa_sink_mha_prefill_bf16_32h_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,          // [M_q, H, 256]
    const __nv_bfloat16* __restrict__ q_kv_ptr,       // [M_kv, H, 448] (K_nope[192] | V[256])
    const __nv_bfloat16* __restrict__ q_k_pe_ptr,     // [M_kv, 64]
    const __nv_bfloat16* __restrict__ prefix_kv_ptr,  // optional [num_reqs * prefix_cap, H, 448]
    const __nv_bfloat16* __restrict__ prefix_kpe_ptr, // optional [num_reqs * prefix_cap, 64]
    const int32_t* __restrict__ q_start_ptr,          // [num_reqs + 1]
    const int32_t* __restrict__ seq_lens_ptr,         // [>=num_reqs]
    const float* __restrict__ sinks_ptr,              // [H] or nullptr
    __nv_bfloat16* __restrict__ out_ptr,              // [M_q, H, 256] contiguous
    int64_t q_stride_row,
    int64_t q_stride_h,
    int64_t qkv_stride_row,
    int64_t qkv_stride_h,
    int64_t qkpe_stride_row,
    int64_t pkv_stride_row,
    int64_t pkv_stride_h,
    int64_t pkpe_stride_row,
    int32_t num_reqs,
    int32_t window_minus_1,
    int32_t prefix_cap,
    int32_t q_row_offset,
    int32_t q_rows_avail,
    int32_t kv_row_offset,
    int32_t kv_rows_avail,
    float scale_log2) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  SwaMha32hSmem& sm = *reinterpret_cast<SwaMha32hSmem*>(smem_raw);

  const int bx = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tx = static_cast<int>(threadIdx.x);  // 0..127
  const int warp_id = tx >> 5;                   // 0..3
  const int lane = tx & 31;
  const int grp = lane >> 2;                     // 0..7
  const int tig = lane & 3;                      // 0..3
  const int a_r = lane & 15;                     // 0..15
  const int a_c_lane = lane >> 4;                // 0..1
  const int b_c_lane = (lane >> 3) & 1;          // 0..1

  if (tx == 0) {
    int acc_tiles = 0;
    int req_id = -1;
    int q_start = 0, q_len = 0, q_tile_start = 0, q_tile_end = 0;
    const int q_global_lo = q_row_offset;
    const int q_global_hi = q_row_offset + q_rows_avail;
    for (int r = 0; r < num_reqs; ++r) {
      const int qs = q_start_ptr[r];
      const int qe = q_start_ptr[r + 1];
      const int ql = (qe > qs) ? (qe - qs) : 0;
      const int g_lo = (qs > q_global_lo) ? qs : q_global_lo;
      const int g_hi = (qe < q_global_hi) ? qe : q_global_hi;
      const int my_ql = (g_hi > g_lo) ? (g_hi - g_lo) : 0;
      const int rt = (my_ql + 63) >> 6;
      if (bx < acc_tiles + rt) {
        req_id = r;
        q_start = qs;
        q_len = ql;
        const int r_q_lo = g_lo - qs;
        const int r_q_hi = g_hi - qs;
        q_tile_start = r_q_lo + ((bx - acc_tiles) << 6);
        q_tile_end = (q_tile_start + 64 < r_q_hi) ? (q_tile_start + 64) : r_q_hi;
        break;
      }
      acc_tiles += rt;
    }
    int p_len = 0;
    if (req_id >= 0) {
      const int sl = seq_lens_ptr[req_id];
      const int ctx_len = (sl > q_len) ? (sl - q_len) : 0;
      if (prefix_kv_ptr != nullptr && prefix_kpe_ptr != nullptr && prefix_cap > 0) {
        const int eff_p_lim = (window_minus_1 < prefix_cap) ? window_minus_1 : prefix_cap;
        p_len = (ctx_len < eff_p_lim) ? ctx_len : eff_p_lim;
      }
    }
    sm.smReqInfo = make_int4(req_id, q_start, q_len, q_tile_start);
    sm.smCtxInfo = make_int2(p_len, q_tile_end);
  }
  __syncthreads();

  const int4 req_info = sm.smReqInfo;
  const int req_id = req_info.x;
  if (req_id < 0) {
    return;
  }
  const int q_start = req_info.y;
  const int q_tile_start = req_info.w;
  const int2 ctx_info = sm.smCtxInfo;
  const int p_len = ctx_info.x;
  const int q_tile_end = ctx_info.y;

  // Stage 64 query rows for head h into smQ[64][32] with bank-conflict-free XOR swizzle
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int idx = i * 128 + tx;  // 0..2047
    const int qr = idx >> 5;
    const int vc = idx & 31;
    const int q_local = q_tile_start + qr;
    const uint32_t dst_s = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.smQ[qr][vc ^ (qr & 7)]));
    if (q_local < q_tile_end) {
      const __nv_bfloat16* gsrc =
          q_ptr + static_cast<int64_t>((q_start + q_local) - q_row_offset) * q_stride_row +
          static_cast<int64_t>(h) * q_stride_h + vc * 8;
      cp_async_16b_pred(dst_s, gsrc, 16);
    } else {
      cp_async_16b_pred(dst_s, q_ptr, 0);
    }
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  const float sink_h = (sinks_ptr != nullptr) ? __ldg(sinks_ptr + h) : -INFINITY;
  const float m_init = isfinite(sink_h) ? (sink_h * kLog2e) : -INFINITY;
  const float l_init = isfinite(sink_h) ? 1.0f : 0.0f;
  float m_lo = m_init;
  float m_hi = m_init;
  float l_lo = l_init;
  float l_hi = l_init;

#define HY41_DECL_SWA_ACC(NI) \
  float o##NI##_0 = 0.0f, o##NI##_1 = 0.0f, o##NI##_2 = 0.0f, o##NI##_3 = 0.0f
  HY41_SWA_32_TILES(HY41_DECL_SWA_ACC);
#undef HY41_DECL_SWA_ACC

  const int q_lo_local = q_tile_start + warp_id * 16 + grp;
  const int q_hi_local = q_lo_local + 8;
  const bool q_lo_valid = (q_lo_local < q_tile_end);
  const bool q_hi_valid = (q_hi_local < q_tile_end);
  const int q_rel_lo = p_len + q_lo_local;
  const int q_rel_hi = p_len + q_hi_local;

  const int first_q_rel = p_len + q_tile_start;
  const int min_k = (first_q_rel > window_minus_1) ? (first_q_rel - window_minus_1) : 0;
  const int k_tile_begin = min_k & ~31;
  const int k_total = p_len + q_tile_end;
  const int qr_mma = warp_id * 16 + a_r;

#pragma unroll 1
  for (int k_base = k_tile_begin; k_base < k_total; k_base += 32) {
    // 1. Stage K [32, 256] = K_nope [32, 192] + shared K_pe [32, 64] into smKV
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 128 + tx;  // 0..1023
      const int kr = idx >> 5;
      const int vc = idx & 31;
      const int k_idx = k_base + kr;
      const uint32_t dst_s = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sm.smKV[kr][vc ^ (kr & 7)]));
      const int kv_local_row = (k_idx >= p_len) ? ((q_start + k_idx - p_len) - kv_row_offset) : 0;
      const bool kv_ok = (k_idx < k_total) && ((k_idx < p_len) || (kv_local_row >= 0 && kv_local_row < kv_rows_avail));
      if (kv_ok) {
        const __nv_bfloat16* gsrc;
        if (vc < 24) {
          if (k_idx < p_len) {
            gsrc = prefix_kv_ptr +
                   (static_cast<int64_t>(req_id) * prefix_cap + k_idx) * pkv_stride_row +
                   static_cast<int64_t>(h) * pkv_stride_h + vc * 8;
          } else {
            gsrc = q_kv_ptr +
                   static_cast<int64_t>(kv_local_row) * qkv_stride_row +
                   static_cast<int64_t>(h) * qkv_stride_h + vc * 8;
          }
        } else {
          const int pe_vc = vc - 24;
          if (k_idx < p_len) {
            gsrc = prefix_kpe_ptr +
                   (static_cast<int64_t>(req_id) * prefix_cap + k_idx) * pkpe_stride_row +
                   pe_vc * 8;
          } else {
            gsrc = q_k_pe_ptr +
                   static_cast<int64_t>(kv_local_row) * qkpe_stride_row +
                   pe_vc * 8;
          }
        }
        cp_async_16b_pred(dst_s, gsrc, 16);
      } else {
        cp_async_16b_pred(dst_s, q_ptr, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    // 2. Q_w [16, 256] @ K [32, 256]^T -> [16, 32] in registers (sc0..sc3)
    float sc0_0 = 0.0f, sc0_1 = 0.0f, sc0_2 = 0.0f, sc0_3 = 0.0f;
    float sc1_0 = 0.0f, sc1_1 = 0.0f, sc1_2 = 0.0f, sc1_3 = 0.0f;
    float sc2_0 = 0.0f, sc2_1 = 0.0f, sc2_2 = 0.0f, sc2_3 = 0.0f;
    float sc3_0 = 0.0f, sc3_1 = 0.0f, sc3_2 = 0.0f, sc3_3 = 0.0f;

    const int kr0 = 0 + (lane & 7);
    const int kr1 = 8 + (lane & 7);
    const int kr2 = 16 + (lane & 7);
    const int kr3 = 24 + (lane & 7);

#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      uint32_t qa0, qa1, qa2, qa3;
      ldmatrix_x4_b16(
          qa0, qa1, qa2, qa3,
          static_cast<uint32_t>(__cvta_generic_to_shared(
              &sm.smQ[qr_mma][(ks * 2 + a_c_lane) ^ (qr_mma & 7)])));
      uint32_t kb0, kb1;
      ldmatrix_x2_b16(
          kb0, kb1,
          static_cast<uint32_t>(__cvta_generic_to_shared(
              &sm.smKV[kr0][(ks * 2 + b_c_lane) ^ (kr0 & 7)])));
      mma_m16n8k16_bf16_f32(sc0_0, sc0_1, sc0_2, sc0_3, qa0, qa1, qa2, qa3, kb0, kb1);

      ldmatrix_x2_b16(
          kb0, kb1,
          static_cast<uint32_t>(__cvta_generic_to_shared(
              &sm.smKV[kr1][(ks * 2 + b_c_lane) ^ (kr1 & 7)])));
      mma_m16n8k16_bf16_f32(sc1_0, sc1_1, sc1_2, sc1_3, qa0, qa1, qa2, qa3, kb0, kb1);

      ldmatrix_x2_b16(
          kb0, kb1,
          static_cast<uint32_t>(__cvta_generic_to_shared(
              &sm.smKV[kr2][(ks * 2 + b_c_lane) ^ (kr2 & 7)])));
      mma_m16n8k16_bf16_f32(sc2_0, sc2_1, sc2_2, sc2_3, qa0, qa1, qa2, qa3, kb0, kb1);

      ldmatrix_x2_b16(
          kb0, kb1,
          static_cast<uint32_t>(__cvta_generic_to_shared(
              &sm.smKV[kr3][(ks * 2 + b_c_lane) ^ (kr3 & 7)])));
      mma_m16n8k16_bf16_f32(sc3_0, sc3_1, sc3_2, sc3_3, qa0, qa1, qa2, qa3, kb0, kb1);
    }

    // 3. Causal + sliding-window mask + in-warp online softmax + direct register P pack
    auto mask_score = [&](bool qv, int q_rel, int k_idx, float raw) -> float {
      const bool ok = qv && (k_idx < k_total) && (k_idx <= q_rel) && ((q_rel - k_idx) <= window_minus_1);
      return ok ? (raw * scale_log2) : -INFINITY;
    };

    const int k00 = k_base + 0 + tig * 2;
    const int k10 = k_base + 8 + tig * 2;
    const int k20 = k_base + 16 + tig * 2;
    const int k30 = k_base + 24 + tig * 2;

    sc0_0 = mask_score(q_lo_valid, q_rel_lo, k00, sc0_0);
    sc0_1 = mask_score(q_lo_valid, q_rel_lo, k00 + 1, sc0_1);
    sc0_2 = mask_score(q_hi_valid, q_rel_hi, k00, sc0_2);
    sc0_3 = mask_score(q_hi_valid, q_rel_hi, k00 + 1, sc0_3);

    sc1_0 = mask_score(q_lo_valid, q_rel_lo, k10, sc1_0);
    sc1_1 = mask_score(q_lo_valid, q_rel_lo, k10 + 1, sc1_1);
    sc1_2 = mask_score(q_hi_valid, q_rel_hi, k10, sc1_2);
    sc1_3 = mask_score(q_hi_valid, q_rel_hi, k10 + 1, sc1_3);

    sc2_0 = mask_score(q_lo_valid, q_rel_lo, k20, sc2_0);
    sc2_1 = mask_score(q_lo_valid, q_rel_lo, k20 + 1, sc2_1);
    sc2_2 = mask_score(q_hi_valid, q_rel_hi, k20, sc2_2);
    sc2_3 = mask_score(q_hi_valid, q_rel_hi, k20 + 1, sc2_3);

    sc3_0 = mask_score(q_lo_valid, q_rel_lo, k30, sc3_0);
    sc3_1 = mask_score(q_lo_valid, q_rel_lo, k30 + 1, sc3_1);
    sc3_2 = mask_score(q_hi_valid, q_rel_hi, k30, sc3_2);
    sc3_3 = mask_score(q_hi_valid, q_rel_hi, k30 + 1, sc3_3);

    float wmax_lo = fmaxf(
        fmaxf(fmaxf(sc0_0, sc0_1), fmaxf(sc1_0, sc1_1)),
        fmaxf(fmaxf(sc2_0, sc2_1), fmaxf(sc3_0, sc3_1)));
    float wmax_hi = fmaxf(
        fmaxf(fmaxf(sc0_2, sc0_3), fmaxf(sc1_2, sc1_3)),
        fmaxf(fmaxf(sc2_2, sc2_3), fmaxf(sc3_2, sc3_3)));
    wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 2));
    wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xffffffffu, wmax_lo, 1));
    wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 2));
    wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xffffffffu, wmax_hi, 1));

    const float m_new_lo = fmaxf(m_lo, wmax_lo);
    const float m_new_hi = fmaxf(m_hi, wmax_hi);
    const float alpha_lo = (m_new_lo == -INFINITY) ? 0.0f : exp2f(m_lo - m_new_lo);
    const float alpha_hi = (m_new_hi == -INFINITY) ? 0.0f : exp2f(m_hi - m_new_hi);
    m_lo = m_new_lo;
    m_hi = m_new_hi;

    auto prob_f = [](float s, float m) -> float {
      return (s == -INFINITY) ? 0.0f : exp2f(s - m);
    };
    const float p0_0 = prob_f(sc0_0, m_lo), p0_1 = prob_f(sc0_1, m_lo);
    const float p0_2 = prob_f(sc0_2, m_hi), p0_3 = prob_f(sc0_3, m_hi);
    const float p1_0 = prob_f(sc1_0, m_lo), p1_1 = prob_f(sc1_1, m_lo);
    const float p1_2 = prob_f(sc1_2, m_hi), p1_3 = prob_f(sc1_3, m_hi);
    const float p2_0 = prob_f(sc2_0, m_lo), p2_1 = prob_f(sc2_1, m_lo);
    const float p2_2 = prob_f(sc2_2, m_hi), p2_3 = prob_f(sc2_3, m_hi);
    const float p3_0 = prob_f(sc3_0, m_lo), p3_1 = prob_f(sc3_1, m_lo);
    const float p3_2 = prob_f(sc3_2, m_hi), p3_3 = prob_f(sc3_3, m_hi);

    float wsum_lo = ((p0_0 + p0_1) + (p1_0 + p1_1)) + ((p2_0 + p2_1) + (p3_0 + p3_1));
    float wsum_hi = ((p0_2 + p0_3) + (p1_2 + p1_3)) + ((p2_2 + p2_3) + (p3_2 + p3_3));
    wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 2);
    wsum_lo += __shfl_xor_sync(0xffffffffu, wsum_lo, 1);
    wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 2);
    wsum_hi += __shfl_xor_sync(0xffffffffu, wsum_hi, 1);
    l_lo = fmaf(l_lo, alpha_lo, wsum_lo);
    l_hi = fmaf(l_hi, alpha_hi, wsum_hi);

    const uint32_t pa0_0 = roce_pack_f32x2_to_bf16x2(p0_0, p0_1);
    const uint32_t pa0_1 = roce_pack_f32x2_to_bf16x2(p0_2, p0_3);
    const uint32_t pa0_2 = roce_pack_f32x2_to_bf16x2(p1_0, p1_1);
    const uint32_t pa0_3 = roce_pack_f32x2_to_bf16x2(p1_2, p1_3);
    const uint32_t pa1_0 = roce_pack_f32x2_to_bf16x2(p2_0, p2_1);
    const uint32_t pa1_1 = roce_pack_f32x2_to_bf16x2(p2_2, p2_3);
    const uint32_t pa1_2 = roce_pack_f32x2_to_bf16x2(p3_0, p3_1);
    const uint32_t pa1_3 = roce_pack_f32x2_to_bf16x2(p3_2, p3_3);

#define HY41_RESCALE_SWA_ACC(NI) \
  o##NI##_0 *= alpha_lo;         \
  o##NI##_1 *= alpha_lo;         \
  o##NI##_2 *= alpha_hi;         \
  o##NI##_3 *= alpha_hi
    HY41_SWA_32_TILES(HY41_RESCALE_SWA_ACC);
#undef HY41_RESCALE_SWA_ACC

    __syncthreads();

    // 4. Stage V [32, 256] (at +192 inside prefix_kv_ptr / q_kv_ptr) into smKV
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 128 + tx;
      const int vr = idx >> 5;
      const int vc = idx & 31;
      const int k_idx = k_base + vr;
      const uint32_t dst_s = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sm.smKV[vr][vc ^ (vr & 7)]));
      const int kv_local_row = (k_idx >= p_len) ? ((q_start + k_idx - p_len) - kv_row_offset) : 0;
      const bool kv_ok = (k_idx < k_total) && ((k_idx < p_len) || (kv_local_row >= 0 && kv_local_row < kv_rows_avail));
      if (kv_ok) {
        const __nv_bfloat16* gsrc =
            (k_idx < p_len)
                ? (prefix_kv_ptr +
                   (static_cast<int64_t>(req_id) * prefix_cap + k_idx) * pkv_stride_row +
                   static_cast<int64_t>(h) * pkv_stride_h + 192 + vc * 8)
                : (q_kv_ptr +
                   static_cast<int64_t>(kv_local_row) * qkv_stride_row +
                   static_cast<int64_t>(h) * qkv_stride_h + 192 + vc * 8);
        cp_async_16b_pred(dst_s, gsrc, 16);
      } else {
        cp_async_16b_pred(dst_s, q_ptr, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    // 5. P_w [16, 32] @ V [32, 256] -> O_w [16, 256]
    {
      const int vn0 = a_r;
#define HY41_PV_SWA_K0(NI)                                                                          \
  do {                                                                                              \
    uint32_t vb0, vb1;                                                                              \
    ldmatrix_x2_trans_b16(                                                                          \
        vb0, vb1,                                                                                   \
        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smKV[vn0][(NI) ^ (vn0 & 7)])));          \
    mma_m16n8k16_bf16_f32(o##NI##_0, o##NI##_1, o##NI##_2, o##NI##_3, pa0_0, pa0_1, pa0_2, pa0_3, vb0, vb1); \
  } while (0)
      HY41_SWA_32_TILES(HY41_PV_SWA_K0);
#undef HY41_PV_SWA_K0
    }
    if (k_base + 16 < k_total) {
      const int vn1 = 16 + a_r;
#define HY41_PV_SWA_K1(NI)                                                                          \
  do {                                                                                              \
    uint32_t vb0, vb1;                                                                              \
    ldmatrix_x2_trans_b16(                                                                          \
        vb0, vb1,                                                                                   \
        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smKV[vn1][(NI) ^ (vn1 & 7)])));          \
    mma_m16n8k16_bf16_f32(o##NI##_0, o##NI##_1, o##NI##_2, o##NI##_3, pa1_0, pa1_1, pa1_2, pa1_3, vb0, vb1); \
  } while (0)
      HY41_SWA_32_TILES(HY41_PV_SWA_K1);
#undef HY41_PV_SWA_K1
    }
    __syncthreads();
  }

  const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  const int w_row_lo = warp_id * 16 + grp;
  const int w_row_hi = w_row_lo + 8;
#define HY41_STAGE_SWA_OUT(NI)                                             \
  reinterpret_cast<__nv_bfloat162*>(&sm.smQ[w_row_lo][(NI)])[tig] =        \
      __floats2bfloat162_rn(o##NI##_0 * inv_l_lo, o##NI##_1 * inv_l_lo);   \
  reinterpret_cast<__nv_bfloat162*>(&sm.smQ[w_row_hi][(NI)])[tig] =        \
      __floats2bfloat162_rn(o##NI##_2 * inv_l_hi, o##NI##_3 * inv_l_hi)
  HY41_SWA_32_TILES(HY41_STAGE_SWA_OUT);
#undef HY41_STAGE_SWA_OUT
  __syncthreads();

#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int q_local = q_tile_start + warp_id * 16 + r;
    if (q_local < q_tile_end) {
      uint4* dst = reinterpret_cast<uint4*>(
          out_ptr + (static_cast<int64_t>((q_start + q_local) - q_row_offset) * static_cast<int64_t>(gridDim.y) + h) * 256);
      dst[lane] = sm.smQ[warp_id * 16 + r][lane];
    }
  }
}

#undef HY41_SWA_32_TILES

void swa_sink_mha_prefill_bf16_offset(
    const at::Tensor& q,
    const at::Tensor& q_kv_nope_v,
    const at::Tensor& q_k_pe,
    const c10::optional<at::Tensor>& prefix_kv_nope_v,
    const c10::optional<at::Tensor>& prefix_k_pe,
    const at::Tensor& query_start_loc,
    const at::Tensor& seq_lens,
    const c10::optional<at::Tensor>& sinks,
    at::Tensor& out,
    double sm_scale,
    int64_t window_size,
    int64_t prefix_cap,
    int64_t q_row_offset,
    int64_t kv_row_offset) {
  const int64_t M_q = q.size(0);
  const int64_t M_kv = q_kv_nope_v.size(0);
  const int64_t num_reqs = query_start_loc.numel() - 1;
  if (M_q <= 0 || M_kv <= 0 || num_reqs <= 0) {
    return;
  }
  const int64_t H = q.size(1);
  TORCH_CHECK(q.is_cuda() && q_kv_nope_v.is_cuda() && q_k_pe.is_cuda() &&
                  query_start_loc.is_cuda() && seq_lens.is_cuda() && out.is_cuda(),
              "swa_sink_mha_prefill_bf16 requires CUDA tensors");
  TORCH_CHECK(q.dim() == 3 && (H == 64 || H == 32 || H == 16) && q.size(2) == 256 &&
                  q.stride(2) == 1 && q.scalar_type() == at::kBFloat16 &&
                  (q.stride(0) & 7) == 0 && (q.stride(1) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u) == 0u,
              "swa_sink_mha_prefill_bf16 expects 16B-aligned BF16 q [M_q, 16|32|64, 256]");
  TORCH_CHECK(q_kv_nope_v.dim() == 3 &&
                  q_kv_nope_v.size(1) == H && q_kv_nope_v.size(2) == 448 &&
                  q_kv_nope_v.stride(2) == 1 && q_kv_nope_v.scalar_type() == at::kBFloat16 &&
                  (q_kv_nope_v.stride(0) & 7) == 0 && (q_kv_nope_v.stride(1) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(q_kv_nope_v.data_ptr()) & 15u) == 0u,
              "swa_sink_mha_prefill_bf16 expects 16B-aligned BF16 q_kv_nope_v [M_kv, H, 448]");
  TORCH_CHECK(q_k_pe.dim() == 2 && q_k_pe.size(0) == M_kv && q_k_pe.size(1) == 64 &&
                  q_k_pe.stride(1) == 1 && q_k_pe.scalar_type() == at::kBFloat16 &&
                  (q_k_pe.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(q_k_pe.data_ptr()) & 15u) == 0u,
              "swa_sink_mha_prefill_bf16 expects 16B-aligned BF16 q_k_pe [M_kv, 64]");
  TORCH_CHECK(query_start_loc.is_contiguous() && query_start_loc.scalar_type() == at::kInt &&
                  seq_lens.is_contiguous() && seq_lens.scalar_type() == at::kInt &&
                  seq_lens.numel() >= num_reqs,
              "swa_sink_mha_prefill_bf16 expects contiguous int32 query_start_loc/seq_lens");
  TORCH_CHECK(out.is_contiguous() && out.dim() == 3 &&
                  out.size(0) == M_q && out.size(1) == H && out.size(2) == 256 &&
                  out.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u,
              "swa_sink_mha_prefill_bf16 expects contiguous 16B-aligned BF16 out [M_q, H, 256]");
  TORCH_CHECK(window_size >= 1 && q_row_offset >= 0 && kv_row_offset >= 0,
              "swa_sink_mha_prefill_bf16 expects window_size >= 1 and non-negative row offsets");

  const __nv_bfloat16* pkv_ptr = nullptr;
  const __nv_bfloat16* pkpe_ptr = nullptr;
  int64_t pkv_s0 = 0, pkv_s1 = 0, pkpe_s0 = 0;
  if (prefix_kv_nope_v.has_value() && prefix_kv_nope_v->defined()) {
    TORCH_CHECK(prefix_k_pe.has_value() && prefix_k_pe->defined() && prefix_cap > 0,
                "swa_sink_mha_prefill_bf16 requires prefix_k_pe and prefix_cap > 0 with prefix_kv_nope_v");
    TORCH_CHECK(prefix_kv_nope_v->is_cuda() && prefix_kv_nope_v->dim() == 3 &&
                    prefix_kv_nope_v->size(0) == num_reqs * prefix_cap &&
                    prefix_kv_nope_v->size(1) == H && prefix_kv_nope_v->size(2) == 448 &&
                    prefix_kv_nope_v->stride(2) == 1 &&
                    prefix_kv_nope_v->scalar_type() == at::kBFloat16 &&
                    (prefix_kv_nope_v->stride(0) & 7) == 0 &&
                    (prefix_kv_nope_v->stride(1) & 7) == 0 &&
                    (reinterpret_cast<uintptr_t>(prefix_kv_nope_v->data_ptr()) & 15u) == 0u,
                "swa_sink_mha_prefill_bf16 invalid prefix_kv_nope_v");
    TORCH_CHECK(prefix_k_pe->is_cuda() && prefix_k_pe->dim() == 2 &&
                    prefix_k_pe->size(0) == num_reqs * prefix_cap &&
                    prefix_k_pe->size(1) == 64 && prefix_k_pe->stride(1) == 1 &&
                    prefix_k_pe->scalar_type() == at::kBFloat16 &&
                    (prefix_k_pe->stride(0) & 7) == 0 &&
                    (reinterpret_cast<uintptr_t>(prefix_k_pe->data_ptr()) & 15u) == 0u,
                "swa_sink_mha_prefill_bf16 invalid prefix_k_pe");
    pkv_ptr = reinterpret_cast<const __nv_bfloat16*>(prefix_kv_nope_v->data_ptr());
    pkpe_ptr = reinterpret_cast<const __nv_bfloat16*>(prefix_k_pe->data_ptr());
    pkv_s0 = prefix_kv_nope_v->stride(0);
    pkv_s1 = prefix_kv_nope_v->stride(1);
    pkpe_s0 = prefix_k_pe->stride(0);
  }

  const float* sinks_ptr = nullptr;
  if (sinks.has_value() && sinks->defined()) {
    TORCH_CHECK(sinks->is_cuda() && sinks->is_contiguous() &&
                    sinks->numel() == H && sinks->scalar_type() == at::kFloat,
                "swa_sink_mha_prefill_bf16 expects contiguous float32 sinks [H]");
    sinks_ptr = sinks->data_ptr<float>();
  }

  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int dev = q.get_device();
  constexpr int kDynSmem = static_cast<int>(sizeof(SwaMha32hSmem));
  static int attr_set_dev = -1;
  if (attr_set_dev != dev) {
    cudaError_t aerr = cudaFuncSetAttribute(
        swa_sink_mha_prefill_bf16_32h_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kDynSmem);
    TORCH_CHECK(aerr == cudaSuccess,
                "swa_sink_mha_prefill_bf16_32h_kernel smem attr error: ",
                cudaGetErrorString(aerr));
    attr_set_dev = dev;
  }

  const unsigned int max_tiles = static_cast<unsigned int>(((M_q + 63) >> 6) + num_reqs);
  const dim3 grid(max_tiles, static_cast<unsigned int>(H));
  const float scale_log2 = static_cast<float>(sm_scale * 1.4426950408889634);
  swa_sink_mha_prefill_bf16_32h_kernel<<<grid, 128, kDynSmem, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(q_kv_nope_v.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(q_k_pe.data_ptr()),
      pkv_ptr,
      pkpe_ptr,
      query_start_loc.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(),
      sinks_ptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      q.stride(0),
      q.stride(1),
      q_kv_nope_v.stride(0),
      q_kv_nope_v.stride(1),
      q_k_pe.stride(0),
      pkv_s0,
      pkv_s1,
      pkpe_s0,
      static_cast<int32_t>(num_reqs),
      static_cast<int32_t>(window_size - 1),
      static_cast<int32_t>(prefix_cap),
      static_cast<int32_t>(q_row_offset),
      static_cast<int32_t>(M_q),
      static_cast<int32_t>(kv_row_offset),
      static_cast<int32_t>(M_kv),
      scale_log2);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_sink_mha_prefill_bf16(
    const at::Tensor& q,
    const at::Tensor& q_kv_nope_v,
    const at::Tensor& q_k_pe,
    const c10::optional<at::Tensor>& prefix_kv_nope_v,
    const c10::optional<at::Tensor>& prefix_k_pe,
    const at::Tensor& query_start_loc,
    const at::Tensor& seq_lens,
    const c10::optional<at::Tensor>& sinks,
    at::Tensor& out,
    double sm_scale,
    int64_t window_size,
    int64_t prefix_cap) {
  TORCH_CHECK(q_kv_nope_v.size(0) == q.size(0),
              "swa_sink_mha_prefill_bf16 expects M_kv == M_q");
  swa_sink_mha_prefill_bf16_offset(
      q,
      q_kv_nope_v,
      q_k_pe,
      prefix_kv_nope_v,
      prefix_k_pe,
      query_start_loc,
      seq_lens,
      sinks,
      out,
      sm_scale,
      window_size,
      prefix_cap,
      0,
      0);
}

__global__ void __launch_bounds__(256, 4) pack_moe_sp_latent_route_hy41_kernel(
    const __nv_bfloat16* __restrict__ latent_ptr,  // [M, 1536] strided (16B aligned)
    const uint4* __restrict__ topk_w_vec,          // [M, 4] uint4 (16 FP32)
    const uint4* __restrict__ topk_id_vec,         // [M, 4] uint4 (16 int32)
    uint4* __restrict__ pack_out_vec,              // [M, 200] uint4 (1600 BF16 = 3200 B)
    int64_t latent_stride0) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  uint4* dst = pack_out_vec + row * 200;
  if (tx < 192) {
    const uint4* src_lat = reinterpret_cast<const uint4*>(latent_ptr + row * latent_stride0);
    dst[tx] = src_lat[tx];
  } else if (tx < 196) {
    dst[tx] = topk_w_vec[row * 4 + (tx - 192)];
  } else if (tx < 200) {
    dst[tx] = topk_id_vec[row * 4 + (tx - 196)];
  }
}

__global__ void __launch_bounds__(256, 4) unpack_moe_sp_latent_route_hy41_kernel(
    const uint4* __restrict__ pack_in_vec,  // [M, 200] uint4 (stride0 in uint4)
    uint4* __restrict__ latent_out_vec,     // [M, 192] uint4
    uint4* __restrict__ topk_w_out_vec,     // [M, 4] uint4
    uint4* __restrict__ topk_id_out_vec,    // [M, 4] uint4
    int64_t pack_stride0_vec) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const uint4* src = pack_in_vec + row * pack_stride0_vec;
  if (tx < 192) {
    latent_out_vec[row * 192 + tx] = src[tx];
  } else if (tx < 196) {
    topk_w_out_vec[row * 4 + (tx - 192)] = src[tx];
  } else if (tx < 200) {
    topk_id_out_vec[row * 4 + (tx - 196)] = src[tx];
  }
}

void pack_moe_sp_latent_route_hy41(
    const at::Tensor& latent_bf16,
    const at::Tensor& topk_weights_f32,
    const at::Tensor& topk_ids_i32,
    at::Tensor& pack_out_bf16) {
  const int64_t M = latent_bf16.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(latent_bf16.is_cuda() && topk_weights_f32.is_cuda() &&
                  topk_ids_i32.is_cuda() && pack_out_bf16.is_cuda(),
              "pack_moe_sp_latent_route_hy41 requires CUDA tensors");
  TORCH_CHECK(latent_bf16.dim() == 2 && latent_bf16.size(1) == 1536 &&
                  latent_bf16.stride(1) == 1 && (latent_bf16.stride(0) & 7) == 0 &&
                  latent_bf16.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(latent_bf16.data_ptr()) & 15u) == 0u,
              "pack_moe_sp_latent_route_hy41 expects 16B-aligned BF16 latent [M, 1536]");
  TORCH_CHECK(topk_weights_f32.is_contiguous() && topk_weights_f32.dim() == 2 &&
                  topk_weights_f32.size(0) == M && topk_weights_f32.size(1) == 16 &&
                  topk_weights_f32.scalar_type() == at::kFloat &&
                  topk_ids_i32.is_contiguous() && topk_ids_i32.dim() == 2 &&
                  topk_ids_i32.size(0) == M && topk_ids_i32.size(1) == 16 &&
                  topk_ids_i32.scalar_type() == at::kInt &&
                  pack_out_bf16.is_contiguous() && pack_out_bf16.dim() == 2 &&
                  pack_out_bf16.size(0) == M && pack_out_bf16.size(1) == 1600 &&
                  pack_out_bf16.scalar_type() == at::kBFloat16 &&
                  ((reinterpret_cast<uintptr_t>(topk_weights_f32.data_ptr()) |
                    reinterpret_cast<uintptr_t>(topk_ids_i32.data_ptr()) |
                    reinterpret_cast<uintptr_t>(pack_out_bf16.data_ptr())) & 15u) == 0u,
              "pack_moe_sp_latent_route_hy41 tensor shape/alignment mismatch");
  const c10::cuda::CUDAGuard guard(latent_bf16.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  pack_moe_sp_latent_route_hy41_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(latent_bf16.data_ptr()),
      reinterpret_cast<const uint4*>(topk_weights_f32.data_ptr()),
      reinterpret_cast<const uint4*>(topk_ids_i32.data_ptr()),
      reinterpret_cast<uint4*>(pack_out_bf16.data_ptr()),
      latent_bf16.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack_moe_sp_latent_route_hy41(
    const at::Tensor& pack_in_bf16,
    at::Tensor& latent_out_bf16,
    at::Tensor& topk_weights_out_f32,
    at::Tensor& topk_ids_out_i32) {
  const int64_t M = pack_in_bf16.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(pack_in_bf16.is_cuda() && latent_out_bf16.is_cuda() &&
                  topk_weights_out_f32.is_cuda() && topk_ids_out_i32.is_cuda(),
              "unpack_moe_sp_latent_route_hy41 requires CUDA tensors");
  TORCH_CHECK(pack_in_bf16.dim() == 2 && pack_in_bf16.size(1) == 1600 &&
                  pack_in_bf16.stride(1) == 1 && (pack_in_bf16.stride(0) & 7) == 0 &&
                  pack_in_bf16.scalar_type() == at::kBFloat16 &&
                  latent_out_bf16.is_contiguous() && latent_out_bf16.dim() == 2 &&
                  latent_out_bf16.size(0) == M && latent_out_bf16.size(1) == 1536 &&
                  latent_out_bf16.scalar_type() == at::kBFloat16 &&
                  topk_weights_out_f32.is_contiguous() && topk_weights_out_f32.dim() == 2 &&
                  topk_weights_out_f32.size(0) == M && topk_weights_out_f32.size(1) == 16 &&
                  topk_weights_out_f32.scalar_type() == at::kFloat &&
                  topk_ids_out_i32.is_contiguous() && topk_ids_out_i32.dim() == 2 &&
                  topk_ids_out_i32.size(0) == M && topk_ids_out_i32.size(1) == 16 &&
                  topk_ids_out_i32.scalar_type() == at::kInt &&
                  ((reinterpret_cast<uintptr_t>(pack_in_bf16.data_ptr()) |
                    reinterpret_cast<uintptr_t>(latent_out_bf16.data_ptr()) |
                    reinterpret_cast<uintptr_t>(topk_weights_out_f32.data_ptr()) |
                    reinterpret_cast<uintptr_t>(topk_ids_out_i32.data_ptr())) & 15u) == 0u,
              "unpack_moe_sp_latent_route_hy41 tensor shape/alignment mismatch");
  const c10::cuda::CUDAGuard guard(pack_in_bf16.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  unpack_moe_sp_latent_route_hy41_kernel<<<static_cast<unsigned int>(M), 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(pack_in_bf16.data_ptr()),
      reinterpret_cast<uint4*>(latent_out_bf16.data_ptr()),
      reinterpret_cast<uint4*>(topk_weights_out_f32.data_ptr()),
      reinterpret_cast<uint4*>(topk_ids_out_i32.data_ptr()),
      pack_in_bf16.stride(0) >> 3);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(256, 4) unpack_moe_sp_route_hy41_kernel(
    const uint4* __restrict__ pack_in_vec,  // [M, >=200] uint4 (stride0 in uint4)
    uint4* __restrict__ topk_w_out_vec,     // [M, 4] uint4 (16 FP32)
    uint4* __restrict__ topk_id_out_vec,    // [M, 4] uint4 (16 int32)
    int64_t M,
    int64_t pack_stride0_vec) {
  const int tx = static_cast<int>(threadIdx.x);
  const int64_t row = (static_cast<int64_t>(blockIdx.x) << 5) + (tx >> 3);
  if (row >= M) {
    return;
  }
  const int vec_idx = tx & 7;
  const uint4 val = pack_in_vec[row * pack_stride0_vec + 192 + vec_idx];
  if (vec_idx < 4) {
    topk_w_out_vec[row * 4 + vec_idx] = val;
  } else {
    topk_id_out_vec[row * 4 + (vec_idx - 4)] = val;
  }
}

void unpack_moe_sp_route_hy41(
    const at::Tensor& pack_in_bf16,
    at::Tensor& topk_weights_out_f32,
    at::Tensor& topk_ids_out_i32) {
  TORCH_CHECK(pack_in_bf16.dim() == 2,
              "unpack_moe_sp_route_hy41 expects 2D pack_in_bf16 [M, 1600]");
  const int64_t M = pack_in_bf16.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK((((M - 1) >> 5) + 1) <= INT32_MAX,
              "unpack_moe_sp_route_hy41 M exceeds 1D CUDA grid limit");
  TORCH_CHECK(pack_in_bf16.is_cuda() && topk_weights_out_f32.is_cuda() &&
                  topk_ids_out_i32.is_cuda(),
              "unpack_moe_sp_route_hy41 requires CUDA tensors");
  TORCH_CHECK(pack_in_bf16.dim() == 2 && pack_in_bf16.size(1) == 1600 &&
                  pack_in_bf16.stride(1) == 1 && (pack_in_bf16.stride(0) >= 1600) &&
                  (pack_in_bf16.stride(0) & 7) == 0 &&
                  pack_in_bf16.scalar_type() == at::kBFloat16 &&
                  topk_weights_out_f32.is_contiguous() && topk_weights_out_f32.dim() == 2 &&
                  topk_weights_out_f32.size(0) == M && topk_weights_out_f32.size(1) == 16 &&
                  topk_weights_out_f32.scalar_type() == at::kFloat &&
                  topk_ids_out_i32.is_contiguous() && topk_ids_out_i32.dim() == 2 &&
                  topk_ids_out_i32.size(0) == M && topk_ids_out_i32.size(1) == 16 &&
                  topk_ids_out_i32.scalar_type() == at::kInt &&
                  ((reinterpret_cast<uintptr_t>(pack_in_bf16.data_ptr()) |
                    reinterpret_cast<uintptr_t>(topk_weights_out_f32.data_ptr()) |
                    reinterpret_cast<uintptr_t>(topk_ids_out_i32.data_ptr())) & 15u) == 0u,
              "unpack_moe_sp_route_hy41 tensor shape/alignment mismatch");
  const c10::cuda::CUDAGuard guard(pack_in_bf16.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int grid_m = static_cast<unsigned int>((M + 31) >> 5);
  unpack_moe_sp_route_hy41_kernel<<<grid_m, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(pack_in_bf16.data_ptr()),
      reinterpret_cast<uint4*>(topk_weights_out_f32.data_ptr()),
      reinterpret_cast<uint4*>(topk_ids_out_i32.data_ptr()),
      M,
      pack_in_bf16.stride(0) >> 3);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// --- 3-Phase SparkNet ABI v10 TP=2 Sequence-Parallel AllGather & ReduceScatter ---

__global__ void __launch_bounds__(32, 1) roce_split_wait_bytes_kernel(
    int32_t* __restrict__ counters,
    int64_t region_base,
    uint32_t nbytes,
    int32_t flag_off,
    int32_t ctrl_off,
    int32_t rung_index,
    int32_t arrival_index,
    int32_t world_size,
    int32_t rank,
    int32_t slots,
    int32_t flag_stride,
    int32_t hca_count,
    int32_t neighbor_lanes,
    int32_t ring4,
    int32_t single_lane_max_bytes) {
  const int tx = static_cast<int>(threadIdx.x);
  const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
  const uint32_t seq = epoch + 1u;
  uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
  uint8_t* ctrl = region + ctrl_off;
  const uint8_t* flags = region + flag_off;

  hy41_roce_wait_peers(
      0,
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
      single_lane_max_bytes,
      /*exp_backoff=*/true);
  __syncwarp();
  if (tx == 0) {
    roce_st_release_gpu_u32(&counters[arrival_index], seq);
  }
}

__global__ void __launch_bounds__(256, 4) roce_split_ag_stage_kernel(
    const uint8_t* __restrict__ inp_bytes,
    uint8_t* __restrict__ out_local_bytes,
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t half_packs,
    int32_t send_off,
    int32_t ctrl_off,
    int32_t slot_bytes,
    int32_t stage_index,
    int32_t rung_index,
    int32_t grid_x,
    int32_t single_lane_max_bytes) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
  const uint32_t seq = epoch + 1u;
  const int64_t slot = static_cast<int64_t>(seq & 1u);
  uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
  uint8_t* send_slot = region + send_off + slot * static_cast<int64_t>(slot_bytes);
  const uint32_t nbytes = static_cast<uint32_t>(half_packs) * 16u;

  for (int32_t pack = bx * 256 + tx; pack < half_packs; pack += grid_x * 256) {
    const int64_t off = static_cast<int64_t>(pack) * 16;
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(inp_bytes + off));
    RocePack rp;
    rp.w[0] = v.x; rp.w[1] = v.y; rp.w[2] = v.z; rp.w[3] = v.w;
    roce_st_relaxed_sys_pack(send_slot + off, rp);
    if (out_local_bytes != inp_bytes) {
      roce_st_global_pack(out_local_bytes + off, rp);
    }
  }
  __syncthreads();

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
}

__global__ void __launch_bounds__(256, 4) roce_split_ag_unpack_kernel(
    uint8_t* __restrict__ out_peer_bytes,
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t half_packs,
    int32_t recv_off,
    int32_t slot_bytes,
    int32_t tail_index,
    int32_t grid_x,
    int32_t peer_rank,
    int32_t slots) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
  const uint32_t seq = epoch + 1u;
  const int64_t slot = static_cast<int64_t>(seq & 1u);
  const uint8_t* region = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(region_base));
  const uint8_t* peer_slot =
      region + recv_off +
      (static_cast<int64_t>(peer_rank) * slots + slot) * static_cast<int64_t>(slot_bytes);

  for (int32_t pack = bx * 256 + tx; pack < half_packs; pack += grid_x * 256) {
    const int64_t off = static_cast<int64_t>(pack) * 16;
    roce_st_global_pack(out_peer_bytes + off, roce_ld_relaxed_sys_pack(peer_slot + off));
  }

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

__global__ void __launch_bounds__(256, 4) roce_split_rs_stage_kernel(
    const uint8_t* __restrict__ peer_slice_bytes,
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t half_packs,
    int32_t send_off,
    int32_t ctrl_off,
    int32_t slot_bytes,
    int32_t stage_index,
    int32_t rung_index,
    int32_t grid_x,
    int32_t single_lane_max_bytes) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
  const uint32_t seq = epoch + 1u;
  const int64_t slot = static_cast<int64_t>(seq & 1u);
  uint8_t* region = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(region_base));
  uint8_t* send_slot = region + send_off + slot * static_cast<int64_t>(slot_bytes);
  const uint32_t nbytes = static_cast<uint32_t>(half_packs) * 16u;

  for (int32_t pack = bx * 256 + tx; pack < half_packs; pack += grid_x * 256) {
    const int64_t off = static_cast<int64_t>(pack) * 16;
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(peer_slice_bytes + off));
    RocePack rp;
    rp.w[0] = v.x; rp.w[1] = v.y; rp.w[2] = v.z; rp.w[3] = v.w;
    roce_st_relaxed_sys_pack(send_slot + off, rp);
  }
  __syncthreads();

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
}

__global__ void __launch_bounds__(256, 4) roce_split_rs_reduce_plain_bf16_kernel(
    const uint8_t* __restrict__ local_slice_bytes,
    uint8_t* __restrict__ out_bytes,
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t half_packs,
    int32_t recv_off,
    int32_t slot_bytes,
    int32_t tail_index,
    int32_t grid_x,
    int32_t rank,
    int32_t slots) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
  const uint32_t seq = epoch + 1u;
  const int64_t slot = static_cast<int64_t>(seq & 1u);
  const int peer_rank = 1 - rank;
  const uint8_t* region = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(region_base));
  const uint8_t* peer_slot =
      region + recv_off +
      (static_cast<int64_t>(peer_rank) * slots + slot) * static_cast<int64_t>(slot_bytes);

  for (int32_t pack = bx * 256 + tx; pack < half_packs; pack += grid_x * 256) {
    const int64_t off = static_cast<int64_t>(pack) * 16;
    const RocePack lp = roce_ld_global_pack(local_slice_bytes + off);
    const RocePack pp = roce_ld_relaxed_sys_pack(peer_slot + off);
    const RocePack& p0 = (rank == 0) ? lp : pp;
    const RocePack& p1 = (rank == 0) ? pp : lp;

    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;
    roce_unpack_bf16x2(p0.w[0], a0, a1);
    roce_unpack_bf16x2(p0.w[1], a2, a3);
    roce_unpack_bf16x2(p0.w[2], a4, a5);
    roce_unpack_bf16x2(p0.w[3], a6, a7);
    roce_unpack_bf16x2(p1.w[0], b0, b1);
    roce_unpack_bf16x2(p1.w[1], b2, b3);
    roce_unpack_bf16x2(p1.w[2], b4, b5);
    roce_unpack_bf16x2(p1.w[3], b6, b7);

    RocePack outp;
    outp.w[0] = roce_pack_f32x2_to_bf16x2(a0 + b0, a1 + b1);
    outp.w[1] = roce_pack_f32x2_to_bf16x2(a2 + b2, a3 + b3);
    outp.w[2] = roce_pack_f32x2_to_bf16x2(a4 + b4, a5 + b5);
    outp.w[3] = roce_pack_f32x2_to_bf16x2(a6 + b6, a7 + b7);
    roce_st_global_pack(out_bytes + off, outp);
  }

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

__global__ void __launch_bounds__(384, 3) roce_split_rs_reduce_rmsnorm_h3072_bf16_kernel(
    const uint8_t* __restrict__ local_slice_bytes,
    const uint8_t* __restrict__ weight_bytes,
    uint8_t* __restrict__ norm_out_bytes,
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t half_rows,
    int32_t recv_off,
    int32_t slot_bytes,
    int32_t tail_index,
    int32_t grid_x,
    int32_t rank,
    int32_t slots,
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
  const int peer_rank = 1 - rank;
  const uint8_t* region = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(region_base));
  const uint8_t* peer_slot =
      region + recv_off +
      (static_cast<int64_t>(peer_rank) * slots + slot) * static_cast<int64_t>(slot_bytes);

  const RocePack wp = roce_ld_global_pack(weight_bytes + tx * 16);
  float w0, w1, w2, w3, w4, w5, w6, w7;
  roce_unpack_bf16x2(wp.w[0], w0, w1);
  roce_unpack_bf16x2(wp.w[1], w2, w3);
  roce_unpack_bf16x2(wp.w[2], w4, w5);
  roce_unpack_bf16x2(wp.w[3], w6, w7);

  for (int32_t row = bx; row < half_rows; row += grid_x) {
    const int64_t off = (static_cast<int64_t>(row) * 384 + tx) * 16;
    const RocePack lp = roce_ld_global_pack(local_slice_bytes + off);
    const RocePack pp = roce_ld_relaxed_sys_pack(peer_slot + off);
    const RocePack& p0 = (rank == 0) ? lp : pp;
    const RocePack& p1 = (rank == 0) ? pp : lp;

    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;
    roce_unpack_bf16x2(p0.w[0], a0, a1);
    roce_unpack_bf16x2(p0.w[1], a2, a3);
    roce_unpack_bf16x2(p0.w[2], a4, a5);
    roce_unpack_bf16x2(p0.w[3], a6, a7);
    roce_unpack_bf16x2(p1.w[0], b0, b1);
    roce_unpack_bf16x2(p1.w[1], b2, b3);
    roce_unpack_bf16x2(p1.w[2], b4, b5);
    roce_unpack_bf16x2(p1.w[3], b6, b7);

    const float v0 = bf16_round_to_f32(a0 + b0);
    const float v1 = bf16_round_to_f32(a1 + b1);
    const float v2 = bf16_round_to_f32(a2 + b2);
    const float v3 = bf16_round_to_f32(a3 + b3);
    const float v4 = bf16_round_to_f32(a4 + b4);
    const float v5 = bf16_round_to_f32(a5 + b5);
    const float v6 = bf16_round_to_f32(a6 + b6);
    const float v7 = bf16_round_to_f32(a7 + b7);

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

    if (row + grid_x < half_rows) {
      __syncthreads();
    }
  }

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

void roce_split_allgather_bf16(
    const at::Tensor& inp,
    at::Tensor& out,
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
    int64_t single_lane_max_bytes) {
  const int64_t half_bytes = static_cast<int64_t>(inp.nbytes());
  if (half_bytes <= 0) {
    return;
  }
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && counters.is_cuda(),
              "roce_split_allgather_bf16 requires CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() &&
                  counters.is_contiguous() && counters.scalar_type() == at::kInt,
              "roce_split_allgather_bf16 expects contiguous tensors");
  TORCH_CHECK(world_size == 2 && (rank == 0 || rank == 1) && world_size * hca_count <= 32,
              "roce_split_allgather_bf16 expects TP=2 DirectMesh runtime");
  TORCH_CHECK((half_bytes & 15) == 0 && half_bytes <= slot_bytes &&
                  static_cast<int64_t>(out.nbytes()) == 2 * half_bytes &&
                  ((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
                    reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u,
              "roce_split_allgather_bf16 requires 16B-aligned [M/2, D] -> [M, D] buffers");
  TORCH_CHECK(grid_x >= 1 && (grid_x & (grid_x - 1)) == 0,
              "roce_split_allgather_bf16 requires power-of-two grid_x");

  const int32_t half_packs = static_cast<int32_t>(half_bytes >> 4);
  const uint32_t nbytes_u32 = static_cast<uint32_t>(half_bytes);
  const int32_t peer_rank = 1 - static_cast<int32_t>(rank);
  uint8_t* out_base = static_cast<uint8_t*>(out.data_ptr());
  uint8_t* out_local = out_base + rank * half_bytes;
  uint8_t* out_peer = out_base + peer_rank * half_bytes;

  const c10::cuda::CUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int gx = static_cast<unsigned int>(grid_x);

  roce_split_ag_stage_kernel<<<gx, 256, 0, stream>>>(
      static_cast<const uint8_t*>(inp.data_ptr()),
      out_local,
      counters.data_ptr<int32_t>(),
      region_base,
      half_packs,
      static_cast<int32_t>(send_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(stage_index),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(grid_x),
      static_cast<int32_t>(single_lane_max_bytes));

  roce_split_wait_bytes_kernel<<<1u, 32, 0, stream>>>(
      counters.data_ptr<int32_t>(),
      region_base,
      nbytes_u32,
      static_cast<int32_t>(flag_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(arrival_index),
      static_cast<int32_t>(world_size),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots),
      static_cast<int32_t>(flag_stride),
      static_cast<int32_t>(hca_count),
      static_cast<int32_t>(neighbor_lanes),
      ring4 ? 1 : 0,
      static_cast<int32_t>(single_lane_max_bytes));

  roce_split_ag_unpack_kernel<<<gx, 256, 0, stream>>>(
      out_peer,
      counters.data_ptr<int32_t>(),
      region_base,
      half_packs,
      static_cast<int32_t>(recv_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(tail_index),
      static_cast<int32_t>(grid_x),
      peer_rank,
      static_cast<int32_t>(slots));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void roce_split_ag_begin_bf16(
    const at::Tensor& inp,
    at::Tensor& out,
    at::Tensor& counters,
    int64_t region_base,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int64_t stage_index,
    int64_t rung_index,
    int64_t grid_x,
    int64_t rank,
    int64_t single_lane_max_bytes) {
  const int64_t half_bytes = static_cast<int64_t>(inp.nbytes());
  if (half_bytes <= 0) {
    return;
  }
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && counters.is_cuda(),
              "roce_split_ag_begin_bf16 requires CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() &&
                  inp.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
                  counters.is_contiguous() && counters.scalar_type() == at::kInt,
              "roce_split_ag_begin_bf16 expects contiguous BF16 tensors");
  TORCH_CHECK((rank == 0 || rank == 1) && grid_x >= 1 && grid_x <= 65536 &&
                  (grid_x & (grid_x - 1)) == 0,
              "roce_split_ag_begin_bf16 invalid rank or grid_x");
  TORCH_CHECK(stage_index > 0 && stage_index < counters.numel() &&
                  rung_index > 0 && rung_index < counters.numel(),
              "roce_split_ag_begin_bf16 counter index out of bounds");
  TORCH_CHECK((half_bytes & 15) == 0 && half_bytes <= slot_bytes &&
                  half_bytes < (1LL << 30) &&
                  static_cast<int64_t>(out.nbytes()) == 2 * half_bytes &&
                  ((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
                    reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u,
              "roce_split_ag_begin_bf16 alignment/slot_bytes mismatch");

  const int32_t half_packs = static_cast<int32_t>(half_bytes >> 4);
  const uint8_t* inp_ptr = static_cast<const uint8_t*>(inp.data_ptr());
  uint8_t* out_local = static_cast<uint8_t*>(out.data_ptr()) + rank * half_bytes;
  TORCH_CHECK(out_local == inp_ptr ||
                  out_local + half_bytes <= inp_ptr ||
                  inp_ptr + half_bytes <= out_local,
              "roce_split_ag_begin_bf16 partial overlap between inp and out_local");
  const c10::cuda::CUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  roce_split_ag_stage_kernel<<<static_cast<unsigned int>(grid_x), 256, 0, stream>>>(
      inp_ptr,
      out_local,
      counters.data_ptr<int32_t>(),
      region_base,
      half_packs,
      static_cast<int32_t>(send_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(stage_index),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(grid_x),
      static_cast<int32_t>(single_lane_max_bytes));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void roce_split_ag_finish_bf16(
    at::Tensor& out,
    at::Tensor& counters,
    int64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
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
    int64_t single_lane_max_bytes) {
  const int64_t total_bytes = static_cast<int64_t>(out.nbytes());
  if (total_bytes <= 0) {
    return;
  }
  TORCH_CHECK(out.is_cuda() && counters.is_cuda(),
              "roce_split_ag_finish_bf16 requires CUDA tensors");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  counters.is_contiguous() && counters.scalar_type() == at::kInt,
              "roce_split_ag_finish_bf16 expects contiguous BF16 out tensor");
  TORCH_CHECK(world_size == 2 && (rank == 0 || rank == 1) &&
                  hca_count >= 1 && world_size * hca_count <= 32 &&
                  slots >= 2 && grid_x >= 1 && grid_x <= 65536 &&
                  (grid_x & (grid_x - 1)) == 0,
              "roce_split_ag_finish_bf16 invalid world_size/rank/hca/slots/grid_x");
  TORCH_CHECK(tail_index > 0 && tail_index < counters.numel() &&
                  rung_index > 0 && rung_index < counters.numel() &&
                  arrival_index > 0 && arrival_index < counters.numel(),
              "roce_split_ag_finish_bf16 counter index out of bounds");
  TORCH_CHECK((total_bytes & 31) == 0 &&
                  (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u,
              "roce_split_ag_finish_bf16 alignment mismatch");
  const int64_t half_bytes = total_bytes >> 1;
  TORCH_CHECK((half_bytes & 15) == 0 && half_bytes <= slot_bytes &&
                  half_bytes < (1LL << 30),
              "roce_split_ag_finish_bf16 half_bytes exceeds slot_bytes");

  const int32_t half_packs = static_cast<int32_t>(half_bytes >> 4);
  const uint32_t nbytes_u32 = static_cast<uint32_t>(half_bytes);
  const int32_t peer_rank = 1 - static_cast<int32_t>(rank);
  uint8_t* out_peer = static_cast<uint8_t*>(out.data_ptr()) + peer_rank * half_bytes;

  const c10::cuda::CUDAGuard guard(out.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int gx = static_cast<unsigned int>(grid_x);

  roce_split_wait_bytes_kernel<<<1u, 32, 0, stream>>>(
      counters.data_ptr<int32_t>(),
      region_base,
      nbytes_u32,
      static_cast<int32_t>(flag_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(arrival_index),
      static_cast<int32_t>(world_size),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots),
      static_cast<int32_t>(flag_stride),
      static_cast<int32_t>(hca_count),
      static_cast<int32_t>(neighbor_lanes),
      ring4 ? 1 : 0,
      static_cast<int32_t>(single_lane_max_bytes));

  roce_split_ag_unpack_kernel<<<gx, 256, 0, stream>>>(
      out_peer,
      counters.data_ptr<int32_t>(),
      region_base,
      half_packs,
      static_cast<int32_t>(recv_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(tail_index),
      static_cast<int32_t>(grid_x),
      peer_rank,
      static_cast<int32_t>(slots));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void roce_split_reducescatter_rmsnorm_bf16(
    const at::Tensor& inp,
    const c10::optional<at::Tensor>& weight,
    at::Tensor& out,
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
  const int64_t full_rows = inp.size(0);
  if (full_rows <= 0) {
    return;
  }
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && counters.is_cuda(),
              "roce_split_reducescatter_rmsnorm_bf16 requires CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() &&
                  inp.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
                  counters.is_contiguous() && counters.scalar_type() == at::kInt,
              "roce_split_reducescatter_rmsnorm_bf16 expects contiguous BF16 tensors");
  TORCH_CHECK(world_size == 2 && (rank == 0 || rank == 1) && world_size * hca_count <= 32,
              "roce_split_reducescatter_rmsnorm_bf16 expects TP=2 DirectMesh runtime");
  TORCH_CHECK(inp.dim() == 2 && out.dim() == 2 &&
                  (full_rows & 1) == 0 && out.size(0) * 2 == full_rows &&
                  inp.size(1) == out.size(1) && (inp.size(1) & 7) == 0,
              "roce_split_reducescatter_rmsnorm_bf16 expects [2*M_half, D] -> [M_half, D] with D%8==0");
  const int64_t half_rows = out.size(0);
  const int64_t cols = inp.size(1);
  const int64_t half_bytes = half_rows * cols * 2;
  TORCH_CHECK((half_bytes & 15) == 0 && half_bytes <= slot_bytes &&
                  ((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
                    reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u,
              "roce_split_reducescatter_rmsnorm_bf16 alignment/slot_bytes mismatch");
  TORCH_CHECK(grid_x >= 1 && (grid_x & (grid_x - 1)) == 0,
              "roce_split_reducescatter_rmsnorm_bf16 requires power-of-two grid_x");

  const uint8_t* w_ptr = nullptr;
  if (weight.has_value() && weight->defined()) {
    TORCH_CHECK(cols == 3072 && weight->is_cuda() && weight->is_contiguous() &&
                    weight->scalar_type() == at::kBFloat16 && weight->numel() == 3072 &&
                    (reinterpret_cast<uintptr_t>(weight->data_ptr()) & 15u) == 0u,
                "roce_split_reducescatter_rmsnorm_bf16 fused RMSNorm requires H=3072 BF16 weight");
    w_ptr = static_cast<const uint8_t*>(weight->data_ptr());
  }

  const int32_t half_packs = static_cast<int32_t>(half_bytes >> 4);
  const uint32_t nbytes_u32 = static_cast<uint32_t>(half_bytes);
  const int32_t peer_rank = 1 - static_cast<int32_t>(rank);
  const uint8_t* inp_base = static_cast<const uint8_t*>(inp.data_ptr());
  const uint8_t* local_slice = inp_base + rank * half_bytes;
  const uint8_t* peer_slice = inp_base + peer_rank * half_bytes;

  const c10::cuda::CUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int gx = static_cast<unsigned int>(grid_x);

  roce_split_rs_stage_kernel<<<gx, 256, 0, stream>>>(
      peer_slice,
      counters.data_ptr<int32_t>(),
      region_base,
      half_packs,
      static_cast<int32_t>(send_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(stage_index),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(grid_x),
      static_cast<int32_t>(single_lane_max_bytes));

  roce_split_wait_bytes_kernel<<<1u, 32, 0, stream>>>(
      counters.data_ptr<int32_t>(),
      region_base,
      nbytes_u32,
      static_cast<int32_t>(flag_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(arrival_index),
      static_cast<int32_t>(world_size),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots),
      static_cast<int32_t>(flag_stride),
      static_cast<int32_t>(hca_count),
      static_cast<int32_t>(neighbor_lanes),
      ring4 ? 1 : 0,
      static_cast<int32_t>(single_lane_max_bytes));

  if (w_ptr != nullptr) {
    roce_split_rs_reduce_rmsnorm_h3072_bf16_kernel<<<gx, 384, 0, stream>>>(
        local_slice,
        w_ptr,
        static_cast<uint8_t*>(out.data_ptr()),
        counters.data_ptr<int32_t>(),
        region_base,
        static_cast<int32_t>(half_rows),
        static_cast<int32_t>(recv_off),
        static_cast<int32_t>(slot_bytes),
        static_cast<int32_t>(tail_index),
        static_cast<int32_t>(grid_x),
        static_cast<int32_t>(rank),
        static_cast<int32_t>(slots),
        static_cast<float>(eps));
  } else {
    roce_split_rs_reduce_plain_bf16_kernel<<<gx, 256, 0, stream>>>(
        local_slice,
        static_cast<uint8_t*>(out.data_ptr()),
        counters.data_ptr<int32_t>(),
        region_base,
        half_packs,
        static_cast<int32_t>(recv_off),
        static_cast<int32_t>(slot_bytes),
        static_cast<int32_t>(tail_index),
        static_cast<int32_t>(grid_x),
        static_cast<int32_t>(rank),
        static_cast<int32_t>(slots));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void roce_split_rs_begin_bf16(
    const at::Tensor& inp,
    at::Tensor& counters,
    int64_t region_base,
    int64_t send_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
    int64_t stage_index,
    int64_t rung_index,
    int64_t grid_x,
    int64_t rank,
    int64_t single_lane_max_bytes) {
  const int64_t full_rows = inp.size(0);
  if (full_rows <= 0) {
    return;
  }
  TORCH_CHECK(inp.is_cuda() && counters.is_cuda(),
              "roce_split_rs_begin_bf16 requires CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && inp.dim() == 2 && (full_rows & 1) == 0 &&
                  inp.scalar_type() == at::kBFloat16 && (inp.size(1) & 7) == 0 &&
                  counters.is_contiguous() && counters.scalar_type() == at::kInt,
              "roce_split_rs_begin_bf16 expects contiguous BF16 [2*M_half, D]");
  TORCH_CHECK((rank == 0 || rank == 1) && grid_x >= 1 && (grid_x & (grid_x - 1)) == 0,
              "roce_split_rs_begin_bf16 invalid rank or grid_x");
  const int64_t half_rows = full_rows >> 1;
  const int64_t half_bytes = half_rows * inp.size(1) * 2;
  TORCH_CHECK((half_bytes & 15) == 0 && half_bytes <= slot_bytes &&
                  (reinterpret_cast<uintptr_t>(inp.data_ptr()) & 15u) == 0u,
              "roce_split_rs_begin_bf16 alignment/slot_bytes mismatch");
  const int32_t half_packs = static_cast<int32_t>(half_bytes >> 4);
  const int32_t peer_rank = 1 - static_cast<int32_t>(rank);
  const uint8_t* peer_slice = static_cast<const uint8_t*>(inp.data_ptr()) + peer_rank * half_bytes;

  const c10::cuda::CUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  roce_split_rs_stage_kernel<<<static_cast<unsigned int>(grid_x), 256, 0, stream>>>(
      peer_slice,
      counters.data_ptr<int32_t>(),
      region_base,
      half_packs,
      static_cast<int32_t>(send_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(stage_index),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(grid_x),
      static_cast<int32_t>(single_lane_max_bytes));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void roce_split_rs_finish_plain_bf16(
    const at::Tensor& inp,
    at::Tensor& out,
    at::Tensor& counters,
    int64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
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
    int64_t single_lane_max_bytes) {
  const int64_t full_rows = inp.size(0);
  if (full_rows <= 0) {
    return;
  }
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && counters.is_cuda(),
              "roce_split_rs_finish_plain_bf16 requires CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() &&
                  inp.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
                  counters.is_contiguous() && counters.scalar_type() == at::kInt,
              "roce_split_rs_finish_plain_bf16 expects contiguous BF16 tensors");
  TORCH_CHECK(world_size == 2 && (rank == 0 || rank == 1) && world_size * hca_count <= 32,
              "roce_split_rs_finish_plain_bf16 expects TP=2 DirectMesh runtime");
  TORCH_CHECK(inp.dim() == 2 && out.dim() == 2 &&
                  (full_rows & 1) == 0 && out.size(0) * 2 == full_rows &&
                  inp.size(1) == out.size(1) && (inp.size(1) & 7) == 0,
              "roce_split_rs_finish_plain_bf16 shape mismatch");
  const int64_t half_rows = out.size(0);
  const int64_t half_bytes = half_rows * inp.size(1) * 2;
  TORCH_CHECK((half_bytes & 15) == 0 && half_bytes <= slot_bytes &&
                  ((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
                    reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u,
              "roce_split_rs_finish_plain_bf16 alignment/slot_bytes mismatch");

  const int32_t half_packs = static_cast<int32_t>(half_bytes >> 4);
  const uint32_t nbytes_u32 = static_cast<uint32_t>(half_bytes);
  const uint8_t* local_slice = static_cast<const uint8_t*>(inp.data_ptr()) + rank * half_bytes;

  const c10::cuda::CUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int gx = static_cast<unsigned int>(grid_x);

  roce_split_wait_bytes_kernel<<<1u, 32, 0, stream>>>(
      counters.data_ptr<int32_t>(),
      region_base,
      nbytes_u32,
      static_cast<int32_t>(flag_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(arrival_index),
      static_cast<int32_t>(world_size),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots),
      static_cast<int32_t>(flag_stride),
      static_cast<int32_t>(hca_count),
      static_cast<int32_t>(neighbor_lanes),
      ring4 ? 1 : 0,
      static_cast<int32_t>(single_lane_max_bytes));

  roce_split_rs_reduce_plain_bf16_kernel<<<gx, 256, 0, stream>>>(
      local_slice,
      static_cast<uint8_t*>(out.data_ptr()),
      counters.data_ptr<int32_t>(),
      region_base,
      half_packs,
      static_cast<int32_t>(recv_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(tail_index),
      static_cast<int32_t>(grid_x),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// --- Wave 9b: Zero-Spill L2-Windowed Packed-FP4 MoE Scheduling, Quant & Combine ---

__global__ void __launch_bounds__(256, 4) moe_win_hist_hy41_kernel(
    const int32_t* __restrict__ topk_ids_ptr,
    int32_t* __restrict__ counts_ptr,
    int32_t* __restrict__ pair_slots_ptr,
    int32_t total_pairs,
    int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (idx >= total_pairs) {
    return;
  }
  const int32_t eid = topk_ids_ptr[idx];
  if (eid >= 0 && eid < num_experts) {
    pair_slots_ptr[idx] = atomicAdd(&counts_ptr[eid], 1);
  } else {
    pair_slots_ptr[idx] = -1;
  }
}

__global__ void __launch_bounds__(512, 1) moe_win_scan_tiles_hy41_kernel(
    const int32_t* __restrict__ counts_ptr,
    int32_t* __restrict__ pad_starts_ptr,
    int32_t* __restrict__ tile_expert_ptr,
    int32_t* __restrict__ tile_moff_ptr,
    int32_t* __restrict__ meta_out_ptr,
    int32_t bm_shift,
    int32_t meta_len) {
  __shared__ int32_t smWarpTiles[16];
  __shared__ int32_t smWarpActive[16];

  const int tx = static_cast<int>(threadIdx.x);  // 0..511 (1 thread/expert)
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int32_t bm = 1 << bm_shift;
  const int32_t cnt = counts_ptr[tx];
  const int32_t tiles_e = (cnt > 0) ? ((cnt + bm - 1) >> bm_shift) : 0;
  const uint32_t act_mask = __ballot_sync(0xffffffffu, cnt > 0);

  int32_t scan_t = tiles_e;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t n = __shfl_up_sync(0xffffffffu, scan_t, off);
    if (lane >= off) {
      scan_t += n;
    }
  }
  if (lane == 31) {
    smWarpTiles[warp_id] = scan_t;
    smWarpActive[warp_id] = __popc(act_mask);
  }
  __syncthreads();

  if (warp_id == 0) {
    int32_t wt = (lane < 16) ? smWarpTiles[lane] : 0;
    int32_t wa = (lane < 16) ? smWarpActive[lane] : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int32_t n = __shfl_up_sync(0xffffffffu, wt, off);
      const int32_t na = __shfl_up_sync(0xffffffffu, wa, off);
      if (lane >= off) {
        wt += n;
        wa += na;
      }
    }
    if (lane < 16) {
      smWarpTiles[lane] = wt - smWarpTiles[lane];
    }
    if (lane == 15 && meta_len >= 3) {
      meta_out_ptr[2] = wa;
    }
  }
  __syncthreads();

  const int32_t tile_start_e = smWarpTiles[warp_id] + (scan_t - tiles_e);
  const int32_t pad_start_e = tile_start_e << bm_shift;
  pad_starts_ptr[tx] = pad_start_e;

  for (int32_t t = 0; t < tiles_e; ++t) {
    tile_expert_ptr[tile_start_e + t] = tx;
    tile_moff_ptr[tile_start_e + t] = pad_start_e + (t << bm_shift);
  }
  if (tx == 511) {
    const int32_t total_tiles = tile_start_e + tiles_e;
    meta_out_ptr[0] = total_tiles << bm_shift;
    meta_out_ptr[1] = total_tiles;
  }
}

__global__ void __launch_bounds__(64, 8) moe_win_clear_tail_pad_hy41_kernel(
    const int32_t* __restrict__ counts_ptr,
    const int32_t* __restrict__ pad_starts_ptr,
    int32_t* __restrict__ sorted_tok_ptr,
    float* __restrict__ sorted_w_ptr,
    int32_t bm_shift) {
  const int eid = (static_cast<int>(blockIdx.x) << 1) + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (eid >= 512) {
    return;
  }
  const int32_t cnt = counts_ptr[eid];
  if (cnt <= 0) {
    return;
  }
  const uint32_t bm_mask = (1u << static_cast<uint32_t>(bm_shift)) - 1u;
  const int32_t pad_rem =
      static_cast<int32_t>((0u - static_cast<uint32_t>(cnt)) & bm_mask);
  if (pad_rem == 0) {
    return;
  }
  const int32_t base = pad_starts_ptr[eid] + cnt;
  for (int32_t p = lane; p < pad_rem; p += 32) {
    sorted_tok_ptr[base + p] = -1;
    sorted_w_ptr[base + p] = 0.0f;
  }
}

__global__ void __launch_bounds__(256, 4) moe_win_scatter_hy41_kernel(
    const int32_t* __restrict__ topk_ids_ptr,
    const float* __restrict__ topk_w_ptr,
    const int32_t* __restrict__ pad_starts_ptr,
    int32_t* __restrict__ pair_slots_ptr,
    int32_t* __restrict__ sorted_tok_ptr,
    float* __restrict__ sorted_w_ptr,
    int32_t total_pairs,
    int32_t num_experts) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (idx >= total_pairs) {
    return;
  }
  const int32_t eid = topk_ids_ptr[idx];
  const int32_t slot = pair_slots_ptr[idx];
  if (eid >= 0 && eid < num_experts && slot >= 0) {
    const int32_t dst = pad_starts_ptr[eid] + slot;
    pair_slots_ptr[idx] = dst;
    sorted_tok_ptr[dst] = idx >> 4;
    sorted_w_ptr[dst] = topk_w_ptr[idx];
  } else {
    pair_slots_ptr[idx] = -1;
  }
}

void build_moe_window_tiles_hy41(
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    at::Tensor& counts,
    at::Tensor& pad_starts,
    at::Tensor& pair_slots,
    at::Tensor& sorted_token_ids,
    at::Tensor& sorted_weights,
    at::Tensor& tile_expert,
    at::Tensor& tile_m_offset,
    at::Tensor& meta_out,
    int64_t block_m) {
  const int64_t rows = topk_ids.size(0);
  if (rows <= 0) {
    meta_out.zero_();
    return;
  }
  TORCH_CHECK(topk_ids.is_cuda() && topk_weights.is_cuda() && counts.is_cuda() &&
                  pad_starts.is_cuda() && pair_slots.is_cuda() &&
                  sorted_token_ids.is_cuda() && sorted_weights.is_cuda() &&
                  tile_expert.is_cuda() && tile_m_offset.is_cuda() && meta_out.is_cuda(),
              "build_moe_window_tiles_hy41 requires CUDA tensors");
  TORCH_CHECK(topk_ids.is_contiguous() && topk_ids.dim() == 2 && topk_ids.size(1) == 16 &&
                  topk_ids.scalar_type() == at::kInt &&
                  topk_weights.is_contiguous() && topk_weights.sizes() == topk_ids.sizes() &&
                  topk_weights.scalar_type() == at::kFloat,
              "build_moe_window_tiles_hy41 expects contiguous topk_ids/topk_weights [W, 16]");
  TORCH_CHECK(counts.is_contiguous() && counts.numel() == 512 && counts.scalar_type() == at::kInt &&
                  pad_starts.is_contiguous() && pad_starts.numel() == 512 &&
                  pad_starts.scalar_type() == at::kInt &&
                  pair_slots.is_contiguous() && pair_slots.numel() >= rows * 16 &&
                  pair_slots.scalar_type() == at::kInt &&
                  meta_out.is_contiguous() && meta_out.numel() >= 2 &&
                  meta_out.scalar_type() == at::kInt,
              "build_moe_window_tiles_hy41 scratch tensor mismatch");
  int32_t bm_shift = 6;
  if (block_m == 16) bm_shift = 4;
  else if (block_m == 32) bm_shift = 5;
  else if (block_m == 64) bm_shift = 6;
  else if (block_m == 128) bm_shift = 7;
  else TORCH_CHECK(false, "build_moe_window_tiles_hy41 requires block_m in {16, 32, 64, 128}");

  TORCH_CHECK(rows * 16 <= INT32_MAX, "build_moe_window_tiles_hy41 rows*16 overflow");
  const int64_t min_tiles_req = ((rows * 16 + block_m - 1) >> bm_shift) + 512;
  const int64_t min_padded_req = min_tiles_req * block_m;
  TORCH_CHECK(sorted_token_ids.is_contiguous() && sorted_token_ids.scalar_type() == at::kInt &&
                  sorted_token_ids.numel() >= min_padded_req &&
                  sorted_token_ids.numel() <= INT32_MAX &&
                  sorted_weights.is_contiguous() && sorted_weights.scalar_type() == at::kFloat &&
                  sorted_weights.numel() >= sorted_token_ids.numel() &&
                  tile_expert.is_contiguous() && tile_expert.scalar_type() == at::kInt &&
                  tile_expert.numel() >= min_tiles_req &&
                  tile_m_offset.is_contiguous() && tile_m_offset.scalar_type() == at::kInt &&
                  tile_m_offset.numel() >= min_tiles_req,
              "build_moe_window_tiles_hy41 output scratch capacity/dtype mismatch");

  const int32_t total_pairs = static_cast<int32_t>(rows * 16);
  const c10::cuda::CUDAGuard guard(topk_ids.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  TORCH_CHECK(cudaMemsetAsync(counts.data_ptr(), 0, 512 * sizeof(int32_t), stream) == cudaSuccess,
              "build_moe_window_tiles_hy41 cudaMemsetAsync failed");

  const unsigned int pair_blocks = static_cast<unsigned int>((total_pairs + 255) >> 8);
  moe_win_hist_hy41_kernel<<<pair_blocks, 256, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      counts.data_ptr<int32_t>(),
      pair_slots.data_ptr<int32_t>(),
      total_pairs,
      512);

  moe_win_scan_tiles_hy41_kernel<<<1u, 512, 0, stream>>>(
      counts.data_ptr<int32_t>(),
      pad_starts.data_ptr<int32_t>(),
      tile_expert.data_ptr<int32_t>(),
      tile_m_offset.data_ptr<int32_t>(),
      meta_out.data_ptr<int32_t>(),
      bm_shift,
      static_cast<int32_t>(meta_out.numel()));

  moe_win_clear_tail_pad_hy41_kernel<<<256u, 64, 0, stream>>>(
      counts.data_ptr<int32_t>(),
      pad_starts.data_ptr<int32_t>(),
      sorted_token_ids.data_ptr<int32_t>(),
      sorted_weights.data_ptr<float>(),
      bm_shift);

  moe_win_scatter_hy41_kernel<<<pair_blocks, 256, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      topk_weights.data_ptr<float>(),
      pad_starts.data_ptr<int32_t>(),
      pair_slots.data_ptr<int32_t>(),
      sorted_token_ids.data_ptr<int32_t>(),
      sorted_weights.data_ptr<float>(),
      total_pairs,
      512);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ uint8_t cvt_pos_f32_to_ue4m3_rn(float x) {
  const float clamped = isfinite(x) ? fminf(fmaxf(x, 0.0f), 448.0f) : 0.0f;
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
}

__device__ __forceinline__ float decode_ue4m3_f32(uint8_t code) {
  __nv_fp8_e4m3 v;
  *reinterpret_cast<uint8_t*>(&v) = code & 0x7Fu;
  return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t cvt_f32_to_e2m1_rn(float x) {
  if (!isfinite(x)) {
    return 0u;
  }
  const uint8_t sign = (__float_as_uint(x) >> 28) & 0x8u;
  const float ax = fabsf(x);
  uint8_t mag = 0u;
  mag += (ax > 0.25f) ? 1u : 0u;
  mag += (ax >= 0.75f) ? 1u : 0u;
  mag += (ax > 1.25f) ? 1u : 0u;
  mag += (ax >= 1.75f) ? 1u : 0u;
  mag += (ax > 2.50f) ? 1u : 0u;
  mag += (ax >= 3.50f) ? 1u : 0u;
  mag += (ax > 5.00f) ? 1u : 0u;
  return (mag == 0u) ? 0u : (sign | mag);
}

__device__ __forceinline__ uint2 quant_16f32_to_nvfp4_block(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    float v8, float v9, float v10, float v11,
    float v12, float v13, float v14, float v15,
    float inv_gscale,
    uint8_t& sf_out) {
  const float bmax = fmaxf(
      max_abs8_f32(v0, v1, v2, v3, v4, v5, v6, v7),
      max_abs8_f32(v8, v9, v10, v11, v12, v13, v14, v15));
  const uint8_t sf_code = cvt_pos_f32_to_ue4m3_rn(bmax * inv_gscale * (1.0f / 6.0f));
  sf_out = sf_code;
  const float sf_val = decode_ue4m3_f32(sf_code);
  const float inv_tot = (sf_val > 0.0f) ? (inv_gscale / sf_val) : 0.0f;

  const uint32_t b0 = static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v0 * inv_tot)) |
                      (static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v1 * inv_tot)) << 4);
  const uint32_t b1 = static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v2 * inv_tot)) |
                      (static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v3 * inv_tot)) << 4);
  const uint32_t b2 = static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v4 * inv_tot)) |
                      (static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v5 * inv_tot)) << 4);
  const uint32_t b3 = static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v6 * inv_tot)) |
                      (static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v7 * inv_tot)) << 4);
  const uint32_t b4 = static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v8 * inv_tot)) |
                      (static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v9 * inv_tot)) << 4);
  const uint32_t b5 = static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v10 * inv_tot)) |
                      (static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v11 * inv_tot)) << 4);
  const uint32_t b6 = static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v12 * inv_tot)) |
                      (static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v13 * inv_tot)) << 4);
  const uint32_t b7 = static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v14 * inv_tot)) |
                      (static_cast<uint32_t>(cvt_f32_to_e2m1_rn(v15 * inv_tot)) << 4);

  const uint32_t w0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  const uint32_t w1 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
  return make_uint2(w0, w1);
}

__global__ void __launch_bounds__(256, 4) nvfp4_window_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint32_t* __restrict__ amax_u32_ptr,
    int64_t x_stride0,
    int32_t rows,
    int32_t vec8_cols) {
  __shared__ float smWarpMax[8];
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int64_t total_vec = static_cast<int64_t>(rows) * vec8_cols;
  float lmax = 0.0f;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + tx;
       idx < total_vec;
       idx += static_cast<int64_t>(gridDim.x) * 256) {
    const int64_t r = idx / vec8_cols;
    const int64_t vc = idx - r * vec8_cols;
    float a0, a1, a2, a3, a4, a5, a6, a7;
    load_bf16x8_f32(x_ptr + r * x_stride0 + vc * 8, a0, a1, a2, a3, a4, a5, a6, a7);
    lmax = fmaxf(lmax, max_abs8_f32(a0, a1, a2, a3, a4, a5, a6, a7));
  }
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, m));
  }
  if (lane == 0) {
    smWarpMax[warp_id] = lmax;
  }
  __syncthreads();
  if (warp_id == 0) {
    float bmax = (lane < 8) ? smWarpMax[lane] : 0.0f;
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, m));
    }
    if (lane == 0 && isfinite(bmax) && bmax > 0.0f) {
      atomicMax(amax_u32_ptr, __float_as_uint(bmax));
    }
  }
}

__global__ void __launch_bounds__(96, 8) nvfp4_quant_k1536_bf16_hy41_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint32_t* __restrict__ amax_u32_ptr,
    uint2* __restrict__ out_fp4_u2,
    uint8_t* __restrict__ out_sf_u8,
    float* __restrict__ out_gscale_ptr,
    int64_t x_stride0) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);  // 0..95 -> 96 blocks of 16 BF16 = 1536
  const float amax = __uint_as_float(amax_u32_ptr[0]);
  const float gscale = (amax > 0.0f) ? fmaxf(amax * (1.0f / (6.0f * 448.0f)), 1e-12f) : (1.0f / 16.0f);
  if (row == 0 && tx == 0) {
    out_gscale_ptr[0] = gscale;
  }
  const float inv_gs = 1.0f / gscale;

  const __nv_bfloat16* src = x_ptr + row * x_stride0 + tx * 16;
  float v0, v1, v2, v3, v4, v5, v6, v7;
  float v8, v9, v10, v11, v12, v13, v14, v15;
  load_bf16x8_f32(src, v0, v1, v2, v3, v4, v5, v6, v7);
  load_bf16x8_f32(src + 8, v8, v9, v10, v11, v12, v13, v14, v15);
  uint8_t sf = 0u;
  out_fp4_u2[row * 96 + tx] = quant_16f32_to_nvfp4_block(
      v0, v1, v2, v3, v4, v5, v6, v7,
      v8, v9, v10, v11, v12, v13, v14, v15,
      inv_gs,
      sf);
  out_sf_u8[row * 96 + tx] = sf;
}

void nvfp4_quant_bf16_hy41(
    const at::Tensor& x,
    at::Tensor& out_fp4_u8,
    at::Tensor& out_sf_u8,
    at::Tensor& out_gscale_f32) {
  const int64_t M = x.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(x.is_cuda() && out_fp4_u8.is_cuda() && out_sf_u8.is_cuda() && out_gscale_f32.is_cuda(),
              "nvfp4_quant_bf16_hy41 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 1536 && x.stride(1) == 1 &&
                  x.scalar_type() == at::kBFloat16 &&
                  out_fp4_u8.is_contiguous() && out_fp4_u8.dim() == 2 &&
                  out_fp4_u8.size(0) == M && out_fp4_u8.size(1) == 768 &&
                  out_fp4_u8.scalar_type() == at::kByte &&
                  out_sf_u8.is_contiguous() && out_sf_u8.dim() == 2 &&
                  out_sf_u8.size(0) == M && out_sf_u8.size(1) == 96 &&
                  out_sf_u8.scalar_type() == at::kByte &&
                  out_gscale_f32.is_contiguous() && out_gscale_f32.numel() >= 1 &&
                  out_gscale_f32.scalar_type() == at::kFloat &&
                  (reinterpret_cast<uintptr_t>(out_fp4_u8.data_ptr()) & 7u) == 0u,
              "nvfp4_quant_bf16_hy41 shape/alignment mismatch");
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  uint32_t* amax_u32 = reinterpret_cast<uint32_t*>(out_gscale_f32.data_ptr());
  TORCH_CHECK(cudaMemsetAsync(amax_u32, 0, sizeof(uint32_t), stream) == cudaSuccess,
              "nvfp4_quant_bf16_hy41 cudaMemsetAsync failed");
  const unsigned int amax_blocks = static_cast<unsigned int>(
      std::min<int64_t>(192, ((M * 192) + 255) >> 8));
  nvfp4_window_amax_bf16_kernel<<<amax_blocks, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      amax_u32,
      x.stride(0),
      static_cast<int32_t>(M),
      192);
  nvfp4_quant_k1536_bf16_hy41_kernel<<<static_cast<unsigned int>(M), 96, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      amax_u32,
      reinterpret_cast<uint2*>(out_fp4_u8.data_ptr()),
      out_sf_u8.data_ptr<uint8_t>(),
      out_gscale_f32.data_ptr<float>(),
      x.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ float clamped_swiglu_scalar_f32(float g, float u, float limit) {
  const float eg = fminf(g, limit);
  const float eu = fminf(fmaxf(u, -limit), limit);
  return ((eg <= -88.0f) ? 0.0f : (eg / (1.0f + expf(-eg)))) * eu;
}

__global__ void __launch_bounds__(96, 8) clamped_swiglu_nvfp4_quant_i768_bf16_hy41_kernel(
    const __nv_bfloat16* __restrict__ gate_up_ptr,  // [P, 1536] contiguous
    const int32_t* __restrict__ meta_ptr,           // meta[0] == active padded rows
    uint2* __restrict__ out_fp4_u2,                 // [P, 48] uint2 (384 B)
    uint8_t* __restrict__ out_sf_u8,                // [P, 48] uint8
    int32_t max_rows,
    float limit) {
  const int tx = static_cast<int>(threadIdx.x);   // 0..95 -> 2 rows x 48 blocks of 16
  const int sub_row = tx / 48;                    // 0..1
  const int blk = tx - sub_row * 48;              // 0..47
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 2 + sub_row;
  const int32_t active_rows = meta_ptr[0];
  if (row >= active_rows || row >= max_rows) {
    return;
  }

  const __nv_bfloat16* g_src = gate_up_ptr + static_cast<int64_t>(row) * 1536 + blk * 16;
  const __nv_bfloat16* u_src = g_src + 768;
  float g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15;
  float u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15;
  load_bf16x8_f32(g_src, g0, g1, g2, g3, g4, g5, g6, g7);
  load_bf16x8_f32(g_src + 8, g8, g9, g10, g11, g12, g13, g14, g15);
  load_bf16x8_f32(u_src, u0, u1, u2, u3, u4, u5, u6, u7);
  load_bf16x8_f32(u_src + 8, u8, u9, u10, u11, u12, u13, u14, u15);

  // With limit=10.0, |h| < 100.0; fixed gscale = 1/16 (inv_gscale = 16.0f) covers [1.22e-4, 168.0] in 1 pass!
  uint8_t sf = 0u;
  out_fp4_u2[static_cast<int64_t>(row) * 48 + blk] = quant_16f32_to_nvfp4_block(
      clamped_swiglu_scalar_f32(g0, u0, limit),
      clamped_swiglu_scalar_f32(g1, u1, limit),
      clamped_swiglu_scalar_f32(g2, u2, limit),
      clamped_swiglu_scalar_f32(g3, u3, limit),
      clamped_swiglu_scalar_f32(g4, u4, limit),
      clamped_swiglu_scalar_f32(g5, u5, limit),
      clamped_swiglu_scalar_f32(g6, u6, limit),
      clamped_swiglu_scalar_f32(g7, u7, limit),
      clamped_swiglu_scalar_f32(g8, u8, limit),
      clamped_swiglu_scalar_f32(g9, u9, limit),
      clamped_swiglu_scalar_f32(g10, u10, limit),
      clamped_swiglu_scalar_f32(g11, u11, limit),
      clamped_swiglu_scalar_f32(g12, u12, limit),
      clamped_swiglu_scalar_f32(g13, u13, limit),
      clamped_swiglu_scalar_f32(g14, u14, limit),
      clamped_swiglu_scalar_f32(g15, u15, limit),
      16.0f,
      sf);
  out_sf_u8[static_cast<int64_t>(row) * 48 + blk] = sf;
}

void clamped_swiglu_nvfp4_quant_bf16_hy41(
    const at::Tensor& gate_up,
    const at::Tensor& meta,
    at::Tensor& out_fp4_u8,
    at::Tensor& out_sf_u8,
    double limit) {
  const int64_t P = gate_up.size(0);
  if (P <= 0) {
    return;
  }
  TORCH_CHECK(gate_up.is_cuda() && meta.is_cuda() && out_fp4_u8.is_cuda() && out_sf_u8.is_cuda(),
              "clamped_swiglu_nvfp4_quant_bf16_hy41 requires CUDA tensors");
  TORCH_CHECK(gate_up.is_contiguous() && gate_up.dim() == 2 && gate_up.size(1) == 1536 &&
                  gate_up.scalar_type() == at::kBFloat16 &&
                  meta.is_contiguous() && meta.numel() >= 2 && meta.scalar_type() == at::kInt &&
                  out_fp4_u8.is_contiguous() && out_fp4_u8.dim() == 2 &&
                  out_fp4_u8.size(0) == P && out_fp4_u8.size(1) == 384 &&
                  out_fp4_u8.scalar_type() == at::kByte &&
                  out_sf_u8.is_contiguous() && out_sf_u8.dim() == 2 &&
                  out_sf_u8.size(0) == P && out_sf_u8.size(1) == 48 &&
                  out_sf_u8.scalar_type() == at::kByte &&
                  (reinterpret_cast<uintptr_t>(out_fp4_u8.data_ptr()) & 7u) == 0u,
              "clamped_swiglu_nvfp4_quant_bf16_hy41 shape/alignment mismatch");
  const c10::cuda::CUDAGuard guard(gate_up.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int grid_x = static_cast<unsigned int>((P + 1) >> 1);
  clamped_swiglu_nvfp4_quant_i768_bf16_hy41_kernel<<<grid_x, 96, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      meta.data_ptr<int32_t>(),
      reinterpret_cast<uint2*>(out_fp4_u8.data_ptr()),
      out_sf_u8.data_ptr<uint8_t>(),
      static_cast<int32_t>(P),
      static_cast<float>(limit));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(256, 4) unswizzle_humming_active_experts_fp4_hy41_kernel(
    const uint8_t* __restrict__ hum_w_ptr,
    const uint8_t* __restrict__ hum_sf_ptr,
    const int32_t* __restrict__ w_idx_ptr,
    const int32_t* __restrict__ sf_idx_ptr,
    const int32_t* __restrict__ counts_ptr,
    uint8_t* __restrict__ out_w_ptr,
    uint8_t* __restrict__ out_sf_ptr,
    int32_t hum_w_stride,
    int32_t hum_sf_stride,
    int32_t out_w_bytes_per_exp,
    int32_t out_sf_bytes_per_exp,
    bool nibble_mode,
    bool nib_swap) {
  const int exp_id = static_cast<int>(blockIdx.y);
  if (counts_ptr[exp_id] <= 0) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;
  const uint8_t* hw = hum_w_ptr + static_cast<int64_t>(exp_id) * hum_w_stride;
  uint8_t* ow = out_w_ptr + static_cast<int64_t>(exp_id) * out_w_bytes_per_exp;
  if (nibble_mode) {
    const int2* w_nib_pairs = reinterpret_cast<const int2*>(w_idx_ptr);
    for (int32_t i = tid; i < out_w_bytes_per_exp; i += stride) {
      const int2 np = w_nib_pairs[i];
      const uint8_t vlo = (hw[np.x >> 1] >> ((np.x & 1) << 2)) & 0x0Fu;
      const uint8_t vhi = (hw[np.y >> 1] >> ((np.y & 1) << 2)) & 0x0Fu;
      ow[i] = static_cast<uint8_t>(vlo | (vhi << 4));
    }
  } else {
    for (int32_t i = tid; i < out_w_bytes_per_exp; i += stride) {
      uint8_t b = hw[w_idx_ptr[i]];
      if (nib_swap) {
        b = static_cast<uint8_t>(((b & 0x0Fu) << 4) | ((b >> 4) & 0x0Fu));
      }
      ow[i] = b;
    }
  }
  const uint8_t* hs = hum_sf_ptr + static_cast<int64_t>(exp_id) * hum_sf_stride;
  uint8_t* os = out_sf_ptr + static_cast<int64_t>(exp_id) * out_sf_bytes_per_exp;
  for (int32_t i = tid; i < out_sf_bytes_per_exp; i += stride) {
    os[i] = hs[sf_idx_ptr[i]];
  }
}

void unswizzle_humming_active_experts_fp4_hy41(
    const at::Tensor& hum_w,
    const at::Tensor& hum_sf,
    const at::Tensor& w_byte_idx,
    const at::Tensor& sf_byte_idx,
    const at::Tensor& counts,
    at::Tensor& out_w,
    at::Tensor& out_sf,
    bool nib_swap) {
  const int64_t E = hum_w.size(0);
  if (E <= 0) {
    return;
  }
  const int64_t hum_wb = hum_w.size(1);
  const int64_t hum_sb = hum_sf.size(1);
  const int64_t out_wb = out_w.size(1);
  const int64_t out_sb = out_sf.size(1);
  TORCH_CHECK(hum_w.is_cuda() && hum_sf.is_cuda() && w_byte_idx.is_cuda() &&
                  sf_byte_idx.is_cuda() && counts.is_cuda() && out_w.is_cuda() && out_sf.is_cuda(),
              "unswizzle_humming_active_experts_fp4_hy41 requires CUDA tensors");
  const bool nibble_mode = (w_byte_idx.numel() == 2 * out_wb);
  TORCH_CHECK(hum_w.is_contiguous() && hum_sf.is_contiguous() &&
                  w_byte_idx.is_contiguous() && sf_byte_idx.is_contiguous() &&
                  counts.is_contiguous() && out_w.is_contiguous() && out_sf.is_contiguous() &&
                  (nibble_mode || w_byte_idx.numel() == out_wb) &&
                  sf_byte_idx.numel() == out_sb &&
                  counts.numel() >= E && out_w.size(0) == E && out_sf.size(0) == E &&
                  (!nibble_mode || (reinterpret_cast<uintptr_t>(w_byte_idx.data_ptr()) & 7u) == 0u),
              "unswizzle_humming_active_experts_fp4_hy41 tensor shape mismatch");
  const c10::cuda::CUDAGuard guard(hum_w.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int bx = static_cast<unsigned int>(std::min<int64_t>(32, (out_wb + 255) >> 8));
  const dim3 grid(bx, static_cast<unsigned int>(E));
  unswizzle_humming_active_experts_fp4_hy41_kernel<<<grid, 256, 0, stream>>>(
      hum_w.data_ptr<uint8_t>(),
      hum_sf.data_ptr<uint8_t>(),
      w_byte_idx.data_ptr<int32_t>(),
      sf_byte_idx.data_ptr<int32_t>(),
      counts.data_ptr<int32_t>(),
      out_w.data_ptr<uint8_t>(),
      out_sf.data_ptr<uint8_t>(),
      static_cast<int32_t>(hum_wb),
      static_cast<int32_t>(hum_sb),
      static_cast<int32_t>(out_wb),
      static_cast<int32_t>(out_sb),
      nibble_mode,
      nib_swap);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(192, 4) moe_l2_combine_cast_zero_f32_bf16_hy41_kernel(
    float4* __restrict__ acc_f4_ptr,   // [W, 384] float4 (1536 FP32)
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t out_stride0) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);  // 0..191 -> 8 BF16 each = 1536
  float4* row_f4 = acc_f4_ptr + row * 384 + tx * 2;
  const float4 f0 = row_f4[0];
  const float4 f1 = row_f4[1];
  const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  row_f4[0] = z4;
  row_f4[1] = z4;
  store_bf16x8_f32(
      out_ptr + row * out_stride0 + tx * 8,
      f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w);
}

void moe_l2_combine_cast_zero_f32_bf16_hy41(
    at::Tensor& acc_f32,
    at::Tensor& out_bf16) {
  const int64_t W = acc_f32.size(0);
  if (W <= 0) {
    return;
  }
  TORCH_CHECK(acc_f32.is_cuda() && out_bf16.is_cuda(),
              "moe_l2_combine_cast_zero_f32_bf16_hy41 requires CUDA tensors");
  TORCH_CHECK(acc_f32.is_contiguous() && acc_f32.dim() == 2 && acc_f32.size(1) == 1536 &&
                  acc_f32.scalar_type() == at::kFloat &&
                  out_bf16.dim() == 2 && out_bf16.size(0) == W && out_bf16.size(1) == 1536 &&
                  out_bf16.stride(1) == 1 && out_bf16.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(acc_f32.data_ptr()) & 15u) == 0u,
              "moe_l2_combine_cast_zero_f32_bf16_hy41 shape/alignment mismatch");
  const c10::cuda::CUDAGuard guard(acc_f32.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  moe_l2_combine_cast_zero_f32_bf16_hy41_kernel<<<static_cast<unsigned int>(W), 192, 0, stream>>>(
      reinterpret_cast<float4*>(acc_f32.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
      out_bf16.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// =============================================================================
// 18. Wave 8 Zero-Duplication Unified PTPC FP8 W8A16 + Engram iHC Carry Kernels:
//     - `linear_w8a16_ptpc_bf16`: unswizzled `[N, K]` FP8 + `[N]` FP32 channel
//       scale (`BM=16, BN=32`, `BM=16, BN=64`, `BM=64, BN=64`) sharing the
//       exact same single FP8 weight buffer as `M >= 129` W8A8 prefill
//       (eliminates +3.17 GiB/rank duplicate Humming swizzled weights).
//     - `engram_gated_update_carry_bf16`: fuses `hc_mlp_layer.post(*carry)` (or
//       `1 -> 4` stream broadcast at L1) directly into FlashEngram gated update
//       in-place on `carry.residual` (saves 6x `[T, 4, 3072]` DRAM passes).
// =============================================================================

template <bool kHasGate, bool kDualOut, bool kOutF32 = false>
__global__ void __launch_bounds__(128, 4) linear_w8a16_ptpc_bm16_bn32_4stage_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, K]
    const __nv_bfloat16* __restrict__ gate_ptr,  // optional [M, K] or nullptr
    const uint8_t* __restrict__ w1_fp8_ptr,      // [N1, K] contiguous
    const float* __restrict__ scale1_ptr,        // [N1] FP32 contiguous
    const __nv_bfloat16* __restrict__ bias_ptr,  // optional [N1] BF16 or nullptr (single-out)
    const __nv_bfloat16* __restrict__ res_ptr,   // optional [M, N1] BF16 or nullptr (single-out)
    void* __restrict__ out1_raw,                 // [M, N1] BF16 or FP32
    const uint8_t* __restrict__ w2_fp8_ptr,      // optional [N2, K] contiguous
    const float* __restrict__ scale2_ptr,        // optional [N2] FP32
    __nv_bfloat16* __restrict__ out2_ptr,        // optional [M, N2] BF16
    int32_t M,
    int32_t N1,
    int32_t N2,
    int32_t K,
    int32_t tiles_n1,
    int64_t x_stride_m,
    int64_t gate_stride_m,
    int64_t res_stride_m,
    int64_t out1_stride_m,
    int64_t out2_stride_m,
    int32_t w1_stride_n,
    int32_t w2_stride_n) {
  __shared__ __align__(16) W8A16Bm16Bn32Smem4Stage sm;
  const int bx = static_cast<int>(blockIdx.x);
  const bool use_second = kDualOut && (bx >= tiles_n1);
  const int n_base = (use_second ? (bx - tiles_n1) : bx) * 32;
  const int32_t N = use_second ? N2 : N1;
  const uint8_t* w_fp8_ptr = use_second ? w2_fp8_ptr : w1_fp8_ptr;
  const float* scale_ptr = use_second ? scale2_ptr : scale1_ptr;
  __nv_bfloat16* out_ptr = use_second ? out2_ptr : static_cast<__nv_bfloat16*>(out1_raw);
  const int64_t out_stride_m = use_second ? out2_stride_m : out1_stride_m;
  const int32_t w_stride_n = use_second ? w2_stride_n : w1_stride_n;

  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;

  auto stage_tile = [&](int st, int k0) {
    const int ar = tx >> 3;
    const int ac = tx & 7;
    if constexpr (kHasGate) {
      uint4 av = make_uint4(0u, 0u, 0u, 0u);
      if (m_base + ar < M) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8);
        const uint4 gv = *reinterpret_cast<const uint4*>(
            gate_ptr + static_cast<int64_t>(m_base + ar) * gate_stride_m + k0 + ac * 8);
        av = mul_sigmoid_bf16x8_u4(xv, gv);
      }
      sm.smA[st][ar][ac ^ (ar & 7)] = av;
    } else {
      const uint32_t dst_a =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
      if (m_base + ar < M) {
        const __nv_bfloat16* gsrc_a =
            x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8;
        cp_async_16b_pred(dst_a, gsrc_a, 16);
      } else {
        cp_async_16b_pred(dst_a, x_ptr, 0);
      }
    }
    const int wr = tx >> 2;
    const int wc = tx & 3;
    const uint32_t dst_w =
        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
    if (n_base + wr < N) {
      const uint8_t* gsrc_w =
          w_fp8_ptr + static_cast<int64_t>(n_base + wr) * w_stride_n + k0 + wc * 16;
      cp_async_16b_pred(dst_w, gsrc_w, 16);
    } else {
      cp_async_16b_pred(dst_w, w_fp8_ptr, 0);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;

  const int num_kt = K >> 6;
  if (num_kt > 0) stage_tile(0, 0);
  if (num_kt > 1) stage_tile(1, 64);
  if (num_kt > 2) stage_tile(2, 128);

  const int a_r = lane & 15;
  const int a_c = lane >> 4;
  const int wr0 = warp_id * 8 + grp;
  const int sw0 = w_swz4(wr0);

#pragma unroll 1
  for (int kt = 0; kt < num_kt; ++kt) {
    const int cur = kt & 3;
    if (kt + 2 < num_kt) {
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (kt + 1 < num_kt) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    if (kt + 3 < num_kt) {
      stage_tile((kt + 3) & 3, (kt + 3) * 64);
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4_b16(
          a0,
          a1,
          a2,
          a3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][a_r][(ks * 2 + a_c) ^ (a_r & 7)])));
      const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr0][ks ^ sw0]);
      const uint32_t b0_0 = cvt_fp8x2_to_bf16x2_u32(w16_0[tig]);
      const uint32_t b0_1 = cvt_fp8x2_to_bf16x2_u32(w16_0[4 + tig]);
      mma_m16n8k16_bf16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1);
    }
  }
  __syncthreads();

  uint4 (*smOut)[4] = reinterpret_cast<uint4 (*)[4]>(sm.smW);
  const int c0 = n_base + warp_id * 8 + tig * 2;
  float2 sc0 = make_float2(0.0f, 0.0f);
  float2 bias0 = make_float2(0.0f, 0.0f);
  if (c0 + 1 < N) {
    sc0 = make_float2(__ldg(scale_ptr + c0), __ldg(scale_ptr + c0 + 1));
    if (!kDualOut && bias_ptr != nullptr) {
      bias0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + c0));
    }
  }

  if constexpr (kOutF32) {
    float* out_f32 = static_cast<float*>(out1_raw);
    if (c0 + 1 < N) {
      if (m_base + grp < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + grp) * out_stride_m + c0) =
            make_float2(fmaf(d0_0, sc0.x, bias0.x), fmaf(d0_1, sc0.y, bias0.y));
      }
      if (m_base + grp + 8 < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + grp + 8) * out_stride_m + c0) =
            make_float2(fmaf(d0_2, sc0.x, bias0.x), fmaf(d0_3, sc0.y, bias0.y));
      }
    }
  } else {
    reinterpret_cast<__nv_bfloat162*>(&smOut[grp][warp_id])[tig] =
        __floats2bfloat162_rn(fmaf(d0_0, sc0.x, bias0.x), fmaf(d0_1, sc0.y, bias0.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[grp + 8][warp_id])[tig] =
        __floats2bfloat162_rn(fmaf(d0_2, sc0.x, bias0.x), fmaf(d0_3, sc0.y, bias0.y));
    __syncthreads();

    if (tx < 64) {
      const int mr = tx >> 2;
      const int vc = tx & 3;
      if (m_base + mr < M && n_base + vc * 8 < N) {
        uint4 out_v = smOut[mr][vc];
        if (!kDualOut && res_ptr != nullptr) {
          const uint4 rv = *reinterpret_cast<const uint4*>(
              res_ptr + static_cast<int64_t>(m_base + mr) * res_stride_m + n_base + vc * 8);
          out_v = add_bf16x8_u4(out_v, rv);
        }
        *reinterpret_cast<uint4*>(
            out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m + n_base + vc * 8) = out_v;
      }
    }
  }
}

template <bool kHasGate, bool kDualOut, bool kOutF32 = false>
__global__ void __launch_bounds__(128, 4) linear_w8a16_ptpc_bm16_bn64_4stage_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, K]
    const __nv_bfloat16* __restrict__ gate_ptr,  // optional [M, K] or nullptr
    const uint8_t* __restrict__ w1_fp8_ptr,      // [N1, K] contiguous
    const float* __restrict__ scale1_ptr,        // [N1] FP32 contiguous
    const __nv_bfloat16* __restrict__ bias_ptr,  // optional [N1] BF16 or nullptr
    const __nv_bfloat16* __restrict__ res_ptr,   // optional [M, N1] BF16 or nullptr
    void* __restrict__ out1_raw,                 // [M, N1] BF16 or FP32
    const uint8_t* __restrict__ w2_fp8_ptr,      // optional [N2, K] contiguous
    const float* __restrict__ scale2_ptr,        // optional [N2] FP32
    __nv_bfloat16* __restrict__ out2_ptr,        // optional [M, N2] BF16
    int32_t M,
    int32_t N1,
    int32_t N2,
    int32_t K,
    int32_t tiles_n1,
    int64_t x_stride_m,
    int64_t gate_stride_m,
    int64_t res_stride_m,
    int64_t out1_stride_m,
    int64_t out2_stride_m,
    int32_t w1_stride_n,
    int32_t w2_stride_n) {
  __shared__ __align__(16) W8A16Bm16Bn64Smem4Stage sm;
  const int bx = static_cast<int>(blockIdx.x);
  const bool use_second = kDualOut && (bx >= tiles_n1);
  const int n_base = (use_second ? (bx - tiles_n1) : bx) * 64;
  const int32_t N = use_second ? N2 : N1;
  const uint8_t* w_fp8_ptr = use_second ? w2_fp8_ptr : w1_fp8_ptr;
  const float* scale_ptr = use_second ? scale2_ptr : scale1_ptr;
  __nv_bfloat16* out_ptr = use_second ? out2_ptr : static_cast<__nv_bfloat16*>(out1_raw);
  const int64_t out_stride_m = use_second ? out2_stride_m : out1_stride_m;
  const int32_t w_stride_n = use_second ? w2_stride_n : w1_stride_n;

  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;

  auto stage_tile = [&](int st, int k0) {
    const int ar = tx >> 3;
    const int ac = tx & 7;
    if constexpr (kHasGate) {
      uint4 av = make_uint4(0u, 0u, 0u, 0u);
      if (m_base + ar < M) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8);
        const uint4 gv = *reinterpret_cast<const uint4*>(
            gate_ptr + static_cast<int64_t>(m_base + ar) * gate_stride_m + k0 + ac * 8);
        av = mul_sigmoid_bf16x8_u4(xv, gv);
      }
      sm.smA[st][ar][ac ^ (ar & 7)] = av;
    } else {
      const uint32_t dst_a =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
      if (m_base + ar < M) {
        const __nv_bfloat16* gsrc_a =
            x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8;
        cp_async_16b_pred(dst_a, gsrc_a, 16);
      } else {
        cp_async_16b_pred(dst_a, x_ptr, 0);
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int wr = idx >> 2;
      const int wc = idx & 3;
      const uint32_t dst_w =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
      if (n_base + wr < N) {
        const uint8_t* gsrc_w =
            w_fp8_ptr + static_cast<int64_t>(n_base + wr) * w_stride_n + k0 + wc * 16;
        cp_async_16b_pred(dst_w, gsrc_w, 16);
      } else {
        cp_async_16b_pred(dst_w, w_fp8_ptr, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
  float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

  const int num_kt = K >> 6;
  if (num_kt > 0) stage_tile(0, 0);
  if (num_kt > 1) stage_tile(1, 64);
  if (num_kt > 2) stage_tile(2, 128);

  const int a_r = lane & 15;
  const int a_c = lane >> 4;
  const int wr0 = warp_id * 16 + grp;
  const int wr1 = wr0 + 8;
  const int sw0 = w_swz4(wr0);
  const int sw1 = w_swz4(wr1);

#pragma unroll 1
  for (int kt = 0; kt < num_kt; ++kt) {
    const int cur = kt & 3;
    if (kt + 2 < num_kt) {
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (kt + 1 < num_kt) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    if (kt + 3 < num_kt) {
      stage_tile((kt + 3) & 3, (kt + 3) * 64);
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4_b16(
          a0,
          a1,
          a2,
          a3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][a_r][(ks * 2 + a_c) ^ (a_r & 7)])));
      const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr0][ks ^ sw0]);
      const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr1][ks ^ sw1]);
      const uint32_t b0_0 = cvt_fp8x2_to_bf16x2_u32(w16_0[tig]);
      const uint32_t b0_1 = cvt_fp8x2_to_bf16x2_u32(w16_0[4 + tig]);
      const uint32_t b1_0 = cvt_fp8x2_to_bf16x2_u32(w16_1[tig]);
      const uint32_t b1_1 = cvt_fp8x2_to_bf16x2_u32(w16_1[4 + tig]);
      mma_m16n8k16_bf16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1);
      mma_m16n8k16_bf16_f32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_0, b1_1);
    }
  }
  __syncthreads();

  uint4 (*smOut)[8] = reinterpret_cast<uint4 (*)[8]>(sm.smW);
  const int c0 = n_base + warp_id * 16 + tig * 2;
  const int c1 = c0 + 8;
  float2 sc0 = make_float2(0.0f, 0.0f);
  float2 sc1 = make_float2(0.0f, 0.0f);
  float2 bias0 = make_float2(0.0f, 0.0f);
  float2 bias1 = make_float2(0.0f, 0.0f);
  if (c0 + 1 < N) {
    sc0 = make_float2(__ldg(scale_ptr + c0), __ldg(scale_ptr + c0 + 1));
    if (!kDualOut && bias_ptr != nullptr) {
      bias0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + c0));
    }
  }
  if (c1 + 1 < N) {
    sc1 = make_float2(__ldg(scale_ptr + c1), __ldg(scale_ptr + c1 + 1));
    if (!kDualOut && bias_ptr != nullptr) {
      bias1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + c1));
    }
  }

  if constexpr (kOutF32) {
    float* out_f32 = static_cast<float*>(out1_raw);
    if (c0 + 1 < N) {
      if (m_base + grp < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + grp) * out_stride_m + c0) =
            make_float2(fmaf(d0_0, sc0.x, bias0.x), fmaf(d0_1, sc0.y, bias0.y));
      }
      if (m_base + grp + 8 < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + grp + 8) * out_stride_m + c0) =
            make_float2(fmaf(d0_2, sc0.x, bias0.x), fmaf(d0_3, sc0.y, bias0.y));
      }
    }
    if (c1 + 1 < N) {
      if (m_base + grp < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + grp) * out_stride_m + c1) =
            make_float2(fmaf(d1_0, sc1.x, bias1.x), fmaf(d1_1, sc1.y, bias1.y));
      }
      if (m_base + grp + 8 < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + grp + 8) * out_stride_m + c1) =
            make_float2(fmaf(d1_2, sc1.x, bias1.x), fmaf(d1_3, sc1.y, bias1.y));
      }
    }
  } else {
    reinterpret_cast<__nv_bfloat162*>(&smOut[grp][warp_id * 2 + 0])[tig] =
        __floats2bfloat162_rn(fmaf(d0_0, sc0.x, bias0.x), fmaf(d0_1, sc0.y, bias0.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[grp + 8][warp_id * 2 + 0])[tig] =
        __floats2bfloat162_rn(fmaf(d0_2, sc0.x, bias0.x), fmaf(d0_3, sc0.y, bias0.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[grp][warp_id * 2 + 1])[tig] =
        __floats2bfloat162_rn(fmaf(d1_0, sc1.x, bias1.x), fmaf(d1_1, sc1.y, bias1.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[grp + 8][warp_id * 2 + 1])[tig] =
        __floats2bfloat162_rn(fmaf(d1_2, sc1.x, bias1.x), fmaf(d1_3, sc1.y, bias1.y));
    __syncthreads();

    const int mr = tx >> 3;
    const int vc = tx & 7;
    if (m_base + mr < M && n_base + vc * 8 < N) {
      uint4 out_v = smOut[mr][vc];
      if (!kDualOut && res_ptr != nullptr) {
        const uint4 rv = *reinterpret_cast<const uint4*>(
            res_ptr + static_cast<int64_t>(m_base + mr) * res_stride_m + n_base + vc * 8);
        out_v = add_bf16x8_u4(out_v, rv);
      }
      *reinterpret_cast<uint4*>(
          out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m + n_base + vc * 8) = out_v;
    }
  }
}

template <bool kHasGate, bool kDualOut, bool kOutF32 = false>
__global__ void __launch_bounds__(128, 4) linear_w8a16_ptpc_bm32_bn32_4stage_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, K]
    const __nv_bfloat16* __restrict__ gate_ptr,  // optional [M, K] or nullptr
    const uint8_t* __restrict__ w1_fp8_ptr,      // [N1, K] contiguous
    const float* __restrict__ scale1_ptr,        // [N1] FP32 contiguous
    const __nv_bfloat16* __restrict__ bias_ptr,  // optional [N1] BF16 or nullptr
    const __nv_bfloat16* __restrict__ res_ptr,   // optional [M, N1] BF16 or nullptr
    void* __restrict__ out1_raw,                 // [M, N1] BF16 or FP32
    const uint8_t* __restrict__ w2_fp8_ptr,      // optional [N2, K] contiguous
    const float* __restrict__ scale2_ptr,        // optional [N2] FP32
    __nv_bfloat16* __restrict__ out2_ptr,        // optional [M, N2] BF16
    int32_t M,
    int32_t N1,
    int32_t N2,
    int32_t K,
    int32_t tiles_n1,
    int64_t x_stride_m,
    int64_t gate_stride_m,
    int64_t res_stride_m,
    int64_t out1_stride_m,
    int64_t out2_stride_m,
    int32_t w1_stride_n,
    int32_t w2_stride_n) {
  __shared__ __align__(16) W8A16Bm32Bn32Smem4Stage sm;
  const int bx = static_cast<int>(blockIdx.x);
  const bool use_second = kDualOut && (bx >= tiles_n1);
  const int n_base = (use_second ? (bx - tiles_n1) : bx) * 32;
  const int32_t N = use_second ? N2 : N1;
  const uint8_t* w_fp8_ptr = use_second ? w2_fp8_ptr : w1_fp8_ptr;
  const float* scale_ptr = use_second ? scale2_ptr : scale1_ptr;
  __nv_bfloat16* out_ptr = use_second ? out2_ptr : static_cast<__nv_bfloat16*>(out1_raw);
  const int64_t out_stride_m = use_second ? out2_stride_m : out1_stride_m;
  const int32_t w_stride_n = use_second ? w2_stride_n : w1_stride_n;

  const int m_base = static_cast<int>(blockIdx.y) * 32;
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int m_warp = warp_id >> 1;
  const int n_warp = warp_id & 1;

  auto stage_tile = [&](int st, int k0) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int ar = idx >> 3;
      const int ac = idx & 7;
      if constexpr (kHasGate) {
        uint4 av = make_uint4(0u, 0u, 0u, 0u);
        if (m_base + ar < M) {
          const uint4 xv = *reinterpret_cast<const uint4*>(
              x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8);
          const uint4 gv = *reinterpret_cast<const uint4*>(
              gate_ptr + static_cast<int64_t>(m_base + ar) * gate_stride_m + k0 + ac * 8);
          av = mul_sigmoid_bf16x8_u4(xv, gv);
        }
        sm.smA[st][ar][ac ^ (ar & 7)] = av;
      } else {
        const uint32_t dst_a =
            static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
        if (m_base + ar < M) {
          const __nv_bfloat16* gsrc_a =
              x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8;
          cp_async_16b_pred(dst_a, gsrc_a, 16);
        } else {
          cp_async_16b_pred(dst_a, x_ptr, 0);
        }
      }
    }
    const int wr = tx >> 2;
    const int wc = tx & 3;
    const uint32_t dst_w =
        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
    if (n_base + wr < N) {
      const uint8_t* gsrc_w =
          w_fp8_ptr + static_cast<int64_t>(n_base + wr) * w_stride_n + k0 + wc * 16;
      cp_async_16b_pred(dst_w, gsrc_w, 16);
    } else {
      cp_async_16b_pred(dst_w, w_fp8_ptr, 0);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
  float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

  const int num_kt = K >> 6;
  if (num_kt > 0) stage_tile(0, 0);
  if (num_kt > 1) stage_tile(1, 64);
  if (num_kt > 2) stage_tile(2, 128);

  const int a_r = m_warp * 16 + (lane & 15);
  const int a_c = lane >> 4;
  const int wr0 = n_warp * 16 + grp;
  const int wr1 = wr0 + 8;
  const int sw0 = w_swz4(wr0);
  const int sw1 = w_swz4(wr1);

#pragma unroll 1
  for (int kt = 0; kt < num_kt; ++kt) {
    const int cur = kt & 3;
    if (kt + 2 < num_kt) {
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (kt + 1 < num_kt) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    if (kt + 3 < num_kt) {
      stage_tile((kt + 3) & 3, (kt + 3) * 64);
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4_b16(
          a0,
          a1,
          a2,
          a3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][a_r][(ks * 2 + a_c) ^ (a_r & 7)])));
      const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr0][ks ^ sw0]);
      const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr1][ks ^ sw1]);
      const uint32_t b0_0 = cvt_fp8x2_to_bf16x2_u32(w16_0[tig]);
      const uint32_t b0_1 = cvt_fp8x2_to_bf16x2_u32(w16_0[4 + tig]);
      const uint32_t b1_0 = cvt_fp8x2_to_bf16x2_u32(w16_1[tig]);
      const uint32_t b1_1 = cvt_fp8x2_to_bf16x2_u32(w16_1[4 + tig]);
      mma_m16n8k16_bf16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b0_1);
      mma_m16n8k16_bf16_f32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_0, b1_1);
    }
  }
  __syncthreads();

  uint4 (*smOut)[4] = reinterpret_cast<uint4 (*)[4]>(sm.smW);
  const int r0 = m_warp * 16 + grp;
  const int c0 = n_base + n_warp * 16 + tig * 2;
  const int c1 = c0 + 8;
  float2 sc0 = make_float2(0.0f, 0.0f);
  float2 sc1 = make_float2(0.0f, 0.0f);
  float2 bias0 = make_float2(0.0f, 0.0f);
  float2 bias1 = make_float2(0.0f, 0.0f);
  if (c0 + 1 < N) {
    sc0 = make_float2(__ldg(scale_ptr + c0), __ldg(scale_ptr + c0 + 1));
    if (!kDualOut && bias_ptr != nullptr) {
      bias0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + c0));
    }
  }
  if (c1 + 1 < N) {
    sc1 = make_float2(__ldg(scale_ptr + c1), __ldg(scale_ptr + c1 + 1));
    if (!kDualOut && bias_ptr != nullptr) {
      bias1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + c1));
    }
  }

  if constexpr (kOutF32) {
    float* out_f32 = static_cast<float*>(out1_raw);
    if (c0 + 1 < N) {
      if (m_base + r0 < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + r0) * out_stride_m + c0) =
            make_float2(fmaf(d0_0, sc0.x, bias0.x), fmaf(d0_1, sc0.y, bias0.y));
      }
      if (m_base + r0 + 8 < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + r0 + 8) * out_stride_m + c0) =
            make_float2(fmaf(d0_2, sc0.x, bias0.x), fmaf(d0_3, sc0.y, bias0.y));
      }
    }
    if (c1 + 1 < N) {
      if (m_base + r0 < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + r0) * out_stride_m + c1) =
            make_float2(fmaf(d1_0, sc1.x, bias1.x), fmaf(d1_1, sc1.y, bias1.y));
      }
      if (m_base + r0 + 8 < M) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + r0 + 8) * out_stride_m + c1) =
            make_float2(fmaf(d1_2, sc1.x, bias1.x), fmaf(d1_3, sc1.y, bias1.y));
      }
    }
  } else {
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0][n_warp * 2 + 0])[tig] =
        __floats2bfloat162_rn(fmaf(d0_0, sc0.x, bias0.x), fmaf(d0_1, sc0.y, bias0.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 8][n_warp * 2 + 0])[tig] =
        __floats2bfloat162_rn(fmaf(d0_2, sc0.x, bias0.x), fmaf(d0_3, sc0.y, bias0.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0][n_warp * 2 + 1])[tig] =
        __floats2bfloat162_rn(fmaf(d1_0, sc1.x, bias1.x), fmaf(d1_1, sc1.y, bias1.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 8][n_warp * 2 + 1])[tig] =
        __floats2bfloat162_rn(fmaf(d1_2, sc1.x, bias1.x), fmaf(d1_3, sc1.y, bias1.y));
    __syncthreads();

    const int mr = tx >> 2;
    const int vc = tx & 3;
    if (m_base + mr < M && n_base + vc * 8 < N) {
      uint4 out_v = smOut[mr][vc];
      if (!kDualOut && res_ptr != nullptr) {
        const uint4 rv = *reinterpret_cast<const uint4*>(
            res_ptr + static_cast<int64_t>(m_base + mr) * res_stride_m + n_base + vc * 8);
        out_v = add_bf16x8_u4(out_v, rv);
      }
      *reinterpret_cast<uint4*>(
          out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m + n_base + vc * 8) = out_v;
    }
  }
}

template <bool kHasGate, bool kDualOut, bool kOutF32 = false>
__global__ void __launch_bounds__(128, 3) linear_w8a16_ptpc_bm64_bn32_3stage_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, K]
    const __nv_bfloat16* __restrict__ gate_ptr,  // optional [M, K] or nullptr
    const uint8_t* __restrict__ w1_fp8_ptr,      // [N1, K] contiguous
    const float* __restrict__ scale1_ptr,        // [N1] FP32 contiguous
    const __nv_bfloat16* __restrict__ bias_ptr,  // optional [N1] BF16 or nullptr
    const __nv_bfloat16* __restrict__ res_ptr,   // optional [M, N1] BF16 or nullptr
    void* __restrict__ out1_raw,                 // [M, N1] BF16 or FP32
    const uint8_t* __restrict__ w2_fp8_ptr,      // optional [N2, K] contiguous
    const float* __restrict__ scale2_ptr,        // optional [N2] FP32
    __nv_bfloat16* __restrict__ out2_ptr,        // optional [M, N2] BF16
    int32_t M,
    int32_t N1,
    int32_t N2,
    int32_t K,
    int32_t tiles_n1,
    int64_t x_stride_m,
    int64_t gate_stride_m,
    int64_t res_stride_m,
    int64_t out1_stride_m,
    int64_t out2_stride_m,
    int32_t w1_stride_n,
    int32_t w2_stride_n) {
  __shared__ __align__(16) W8A16Bm64Bn32Smem3Stage sm;
  const int bx = static_cast<int>(blockIdx.x);
  const bool use_second = kDualOut && (bx >= tiles_n1);
  const int n_base = (use_second ? (bx - tiles_n1) : bx) * 32;
  const int32_t N = use_second ? N2 : N1;
  const uint8_t* w_fp8_ptr = use_second ? w2_fp8_ptr : w1_fp8_ptr;
  const float* scale_ptr = use_second ? scale2_ptr : scale1_ptr;
  __nv_bfloat16* out_ptr = use_second ? out2_ptr : static_cast<__nv_bfloat16*>(out1_raw);
  const int64_t out_stride_m = use_second ? out2_stride_m : out1_stride_m;
  const int32_t w_stride_n = use_second ? w2_stride_n : w1_stride_n;

  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int m_warp = warp_id >> 1;
  const int n_warp = warp_id & 1;

  auto stage_tile = [&](int st, int k0) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tx;
      const int ar = idx >> 3;
      const int ac = idx & 7;
      if constexpr (kHasGate) {
        uint4 av = make_uint4(0u, 0u, 0u, 0u);
        if (m_base + ar < M) {
          const uint4 xv = *reinterpret_cast<const uint4*>(
              x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8);
          const uint4 gv = *reinterpret_cast<const uint4*>(
              gate_ptr + static_cast<int64_t>(m_base + ar) * gate_stride_m + k0 + ac * 8);
          av = mul_sigmoid_bf16x8_u4(xv, gv);
        }
        sm.smA[st][ar][ac ^ (ar & 7)] = av;
      } else {
        const uint32_t dst_a =
            static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
        if (m_base + ar < M) {
          const __nv_bfloat16* gsrc_a =
              x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8;
          cp_async_16b_pred(dst_a, gsrc_a, 16);
        } else {
          cp_async_16b_pred(dst_a, x_ptr, 0);
        }
      }
    }
    const int wr = tx >> 2;
    const int wc = tx & 3;
    const uint32_t dst_w =
        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
    if (n_base + wr < N) {
      const uint8_t* gsrc_w =
          w_fp8_ptr + static_cast<int64_t>(n_base + wr) * w_stride_n + k0 + wc * 16;
      cp_async_16b_pred(dst_w, gsrc_w, 16);
    } else {
      cp_async_16b_pred(dst_w, w_fp8_ptr, 0);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
  float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
  float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
  float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;

  const int num_kt = K >> 6;
  if (num_kt > 0) stage_tile(0, 0);
  if (num_kt > 1) stage_tile(1, 64);

  const int ar0 = m_warp * 32 + (lane & 15);
  const int ar1 = ar0 + 16;
  const int a_c = lane >> 4;
  const int wr0 = n_warp * 16 + grp;
  const int wr1 = wr0 + 8;
  const int sw0 = w_swz4(wr0);
  const int sw1 = w_swz4(wr1);

#pragma unroll 1
  for (int kt = 0; kt < num_kt; ++kt) {
    const int cur = kt % 3;
    if (kt + 1 < num_kt) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    if (kt + 2 < num_kt) {
      stage_tile((kt + 2) % 3, (kt + 2) * 64);
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
      ldmatrix_x4_b16(
          a0_0,
          a0_1,
          a0_2,
          a0_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar0][(ks * 2 + a_c) ^ (ar0 & 7)])));
      ldmatrix_x4_b16(
          a1_0,
          a1_1,
          a1_2,
          a1_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar1][(ks * 2 + a_c) ^ (ar1 & 7)])));
      const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr0][ks ^ sw0]);
      const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr1][ks ^ sw1]);
      const uint32_t b0_0 = cvt_fp8x2_to_bf16x2_u32(w16_0[tig]);
      const uint32_t b0_1 = cvt_fp8x2_to_bf16x2_u32(w16_0[4 + tig]);
      const uint32_t b1_0 = cvt_fp8x2_to_bf16x2_u32(w16_1[tig]);
      const uint32_t b1_1 = cvt_fp8x2_to_bf16x2_u32(w16_1[4 + tig]);
      mma_m16n8k16_bf16_f32(c00_0, c00_1, c00_2, c00_3, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
      mma_m16n8k16_bf16_f32(c10_0, c10_1, c10_2, c10_3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
      mma_m16n8k16_bf16_f32(c01_0, c01_1, c01_2, c01_3, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
      mma_m16n8k16_bf16_f32(c11_0, c11_1, c11_2, c11_3, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
    }
  }
  __syncthreads();

  uint4 (*smOut)[4] = reinterpret_cast<uint4 (*)[4]>(sm.smW);
  const int r0 = m_warp * 32 + grp;
  const int c0 = n_base + n_warp * 16 + tig * 2;
  const int c1 = c0 + 8;
  float2 sc0 = make_float2(0.0f, 0.0f);
  float2 sc1 = make_float2(0.0f, 0.0f);
  float2 b2f0 = make_float2(0.0f, 0.0f);
  float2 b2f1 = make_float2(0.0f, 0.0f);
  if (c0 + 1 < N) {
    sc0 = make_float2(__ldg(scale_ptr + c0), __ldg(scale_ptr + c0 + 1));
    if (!kDualOut && bias_ptr != nullptr) {
      b2f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + c0));
    }
  }
  if (c1 + 1 < N) {
    sc1 = make_float2(__ldg(scale_ptr + c1), __ldg(scale_ptr + c1 + 1));
    if (!kDualOut && bias_ptr != nullptr) {
      b2f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + c1));
    }
  }

  if constexpr (kOutF32) {
    float* out_f32 = static_cast<float*>(out1_raw);
    auto store_f2 = [&](int roff, int col, float v0, float v1) {
      if (m_base + r0 + roff < M && col + 1 < N) {
        *reinterpret_cast<float2*>(
            out_f32 + static_cast<int64_t>(m_base + r0 + roff) * out_stride_m + col) =
            make_float2(v0, v1);
      }
    };
    store_f2(0, c0, fmaf(c00_0, sc0.x, b2f0.x), fmaf(c00_1, sc0.y, b2f0.y));
    store_f2(8, c0, fmaf(c00_2, sc0.x, b2f0.x), fmaf(c00_3, sc0.y, b2f0.y));
    store_f2(16, c0, fmaf(c10_0, sc0.x, b2f0.x), fmaf(c10_1, sc0.y, b2f0.y));
    store_f2(24, c0, fmaf(c10_2, sc0.x, b2f0.x), fmaf(c10_3, sc0.y, b2f0.y));
    store_f2(0, c1, fmaf(c01_0, sc1.x, b2f1.x), fmaf(c01_1, sc1.y, b2f1.y));
    store_f2(8, c1, fmaf(c01_2, sc1.x, b2f1.x), fmaf(c01_3, sc1.y, b2f1.y));
    store_f2(16, c1, fmaf(c11_0, sc1.x, b2f1.x), fmaf(c11_1, sc1.y, b2f1.y));
    store_f2(24, c1, fmaf(c11_2, sc1.x, b2f1.x), fmaf(c11_3, sc1.y, b2f1.y));
  } else {
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0][n_warp * 2 + 0])[tig] =
        __floats2bfloat162_rn(fmaf(c00_0, sc0.x, b2f0.x), fmaf(c00_1, sc0.y, b2f0.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 8][n_warp * 2 + 0])[tig] =
        __floats2bfloat162_rn(fmaf(c00_2, sc0.x, b2f0.x), fmaf(c00_3, sc0.y, b2f0.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 16][n_warp * 2 + 0])[tig] =
        __floats2bfloat162_rn(fmaf(c10_0, sc0.x, b2f0.x), fmaf(c10_1, sc0.y, b2f0.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 24][n_warp * 2 + 0])[tig] =
        __floats2bfloat162_rn(fmaf(c10_2, sc0.x, b2f0.x), fmaf(c10_3, sc0.y, b2f0.y));

    reinterpret_cast<__nv_bfloat162*>(&smOut[r0][n_warp * 2 + 1])[tig] =
        __floats2bfloat162_rn(fmaf(c01_0, sc1.x, b2f1.x), fmaf(c01_1, sc1.y, b2f1.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 8][n_warp * 2 + 1])[tig] =
        __floats2bfloat162_rn(fmaf(c01_2, sc1.x, b2f1.x), fmaf(c01_3, sc1.y, b2f1.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 16][n_warp * 2 + 1])[tig] =
        __floats2bfloat162_rn(fmaf(c11_0, sc1.x, b2f1.x), fmaf(c11_1, sc1.y, b2f1.y));
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 24][n_warp * 2 + 1])[tig] =
        __floats2bfloat162_rn(fmaf(c11_2, sc1.x, b2f1.x), fmaf(c11_3, sc1.y, b2f1.y));
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int mr = idx >> 2;
      const int vc = idx & 3;
      if (m_base + mr < M && n_base + vc * 8 < N) {
        uint4 out_v = smOut[mr][vc];
        if (!kDualOut && res_ptr != nullptr) {
          const uint4 rv = *reinterpret_cast<const uint4*>(
              res_ptr + static_cast<int64_t>(m_base + mr) * res_stride_m + n_base + vc * 8);
          out_v = add_bf16x8_u4(out_v, rv);
        }
        *reinterpret_cast<uint4*>(
            out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m + n_base + vc * 8) = out_v;
      }
    }
  }
}

template <bool kHasGate, bool kDualOut, bool kOutF32 = false>
__global__ void __launch_bounds__(128, 2) linear_w8a16_ptpc_bm64_bn64_3stage_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, K]
    const __nv_bfloat16* __restrict__ gate_ptr,  // optional [M, K] or nullptr
    const uint8_t* __restrict__ w1_fp8_ptr,      // [N1, K] contiguous
    const float* __restrict__ scale1_ptr,        // [N1] FP32 contiguous
    const __nv_bfloat16* __restrict__ bias_ptr,  // optional [N1] BF16 or nullptr
    const __nv_bfloat16* __restrict__ res_ptr,   // optional [M, N1] BF16 or nullptr
    void* __restrict__ out1_raw,                 // [M, N1] BF16 or FP32
    const uint8_t* __restrict__ w2_fp8_ptr,      // optional [N2, K] contiguous
    const float* __restrict__ scale2_ptr,        // optional [N2] FP32
    __nv_bfloat16* __restrict__ out2_ptr,        // optional [M, N2] BF16
    int32_t M,
    int32_t N1,
    int32_t N2,
    int32_t K,
    int32_t tiles_n1,
    int64_t x_stride_m,
    int64_t gate_stride_m,
    int64_t res_stride_m,
    int64_t out1_stride_m,
    int64_t out2_stride_m,
    int32_t w1_stride_n,
    int32_t w2_stride_n) {
  __shared__ __align__(16) W8A16Bm64Bn64Smem3Stage sm;
  const int bx = static_cast<int>(blockIdx.x);
  const bool use_second = kDualOut && (bx >= tiles_n1);
  const int n_base = (use_second ? (bx - tiles_n1) : bx) * 64;
  const int32_t N = use_second ? N2 : N1;
  const uint8_t* w_fp8_ptr = use_second ? w2_fp8_ptr : w1_fp8_ptr;
  const float* scale_ptr = use_second ? scale2_ptr : scale1_ptr;
  __nv_bfloat16* out_ptr = use_second ? out2_ptr : static_cast<__nv_bfloat16*>(out1_raw);
  const int64_t out_stride_m = use_second ? out2_stride_m : out1_stride_m;
  const int32_t w_stride_n = use_second ? w2_stride_n : w1_stride_n;

  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int m_warp = warp_id >> 1;
  const int n_warp = warp_id & 1;

  auto stage_tile = [&](int st, int k0) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tx;
      const int ar = idx >> 3;
      const int ac = idx & 7;
      if constexpr (kHasGate) {
        uint4 av = make_uint4(0u, 0u, 0u, 0u);
        if (m_base + ar < M) {
          const uint4 xv = *reinterpret_cast<const uint4*>(
              x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8);
          const uint4 gv = *reinterpret_cast<const uint4*>(
              gate_ptr + static_cast<int64_t>(m_base + ar) * gate_stride_m + k0 + ac * 8);
          av = mul_sigmoid_bf16x8_u4(xv, gv);
        }
        sm.smA[st][ar][ac ^ (ar & 7)] = av;
      } else {
        const uint32_t dst_a =
            static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
        if (m_base + ar < M) {
          const __nv_bfloat16* gsrc_a =
              x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8;
          cp_async_16b_pred(dst_a, gsrc_a, 16);
        } else {
          cp_async_16b_pred(dst_a, x_ptr, 0);
        }
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int wr = idx >> 2;
      const int wc = idx & 3;
      const uint32_t dst_w =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
      if (n_base + wr < N) {
        const uint8_t* gsrc_w =
            w_fp8_ptr + static_cast<int64_t>(n_base + wr) * w_stride_n + k0 + wc * 16;
        cp_async_16b_pred(dst_w, gsrc_w, 16);
      } else {
        cp_async_16b_pred(dst_w, w_fp8_ptr, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
  float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
  float c02_0 = 0.0f, c02_1 = 0.0f, c02_2 = 0.0f, c02_3 = 0.0f;
  float c03_0 = 0.0f, c03_1 = 0.0f, c03_2 = 0.0f, c03_3 = 0.0f;
  float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
  float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;
  float c12_0 = 0.0f, c12_1 = 0.0f, c12_2 = 0.0f, c12_3 = 0.0f;
  float c13_0 = 0.0f, c13_1 = 0.0f, c13_2 = 0.0f, c13_3 = 0.0f;

  const int num_kt = K >> 6;
  if (num_kt > 0) stage_tile(0, 0);
  if (num_kt > 1) stage_tile(1, 64);
  const int ar0 = m_warp * 32 + (lane & 15);
  const int ar1 = ar0 + 16;
  const int a_c = lane >> 4;

#pragma unroll 1
  for (int kt = 0; kt < num_kt; ++kt) {
    const int cur = kt % 3;
    if (kt + 1 < num_kt) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    if (kt + 2 < num_kt) {
      stage_tile((kt + 2) % 3, (kt + 2) * 64);
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
      ldmatrix_x4_b16(
          a0_0,
          a0_1,
          a0_2,
          a0_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar0][(ks * 2 + a_c) ^ (ar0 & 7)])));
      ldmatrix_x4_b16(
          a1_0,
          a1_1,
          a1_2,
          a1_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar1][(ks * 2 + a_c) ^ (ar1 & 7)])));
#define HY41_BM64_STEP_PTPC(NI)                                                                  \
  do {                                                                                           \
    const int wr = n_warp * 32 + (NI) * 8 + grp;                                                 \
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr][ks ^ w_swz4(wr)]);  \
    const uint32_t b0 = cvt_fp8x2_to_bf16x2_u32(w16[tig]);                                       \
    const uint32_t b1 = cvt_fp8x2_to_bf16x2_u32(w16[4 + tig]);                                   \
    mma_m16n8k16_bf16_f32(c0##NI##_0, c0##NI##_1, c0##NI##_2, c0##NI##_3, a0_0, a0_1, a0_2, a0_3, b0, b1); \
    mma_m16n8k16_bf16_f32(c1##NI##_0, c1##NI##_1, c1##NI##_2, c1##NI##_3, a1_0, a1_1, a1_2, a1_3, b0, b1); \
  } while (0)
      HY41_BM64_STEP_PTPC(0);
      HY41_BM64_STEP_PTPC(1);
      HY41_BM64_STEP_PTPC(2);
      HY41_BM64_STEP_PTPC(3);
#undef HY41_BM64_STEP_PTPC
    }
  }
  __syncthreads();

  uint4 (*smOut)[8] = reinterpret_cast<uint4 (*)[8]>(sm.smW);
  const int r0 = m_warp * 32 + grp;
  if constexpr (kOutF32) {
    float* out_f32 = static_cast<float*>(out1_raw);
#define HY41_BM64_OUT_PTPC_F32(NI)                                                         \
    do {                                                                                   \
      const int col = n_base + n_warp * 32 + (NI) * 8 + tig * 2;                           \
      if (col + 1 < N) {                                                                   \
        const float2 scf = make_float2(__ldg(scale_ptr + col), __ldg(scale_ptr + col + 1));\
        float2 b2f = make_float2(0.0f, 0.0f);                                              \
        if (bias_ptr != nullptr) {                                                         \
          b2f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + col));\
        }                                                                                  \
        if (m_base + r0 < M) {                                                             \
          *reinterpret_cast<float2*>(out_f32 + static_cast<int64_t>(m_base + r0) * out_stride_m + col) = \
              make_float2(fmaf(c0##NI##_0, scf.x, b2f.x), fmaf(c0##NI##_1, scf.y, b2f.y)); \
        }                                                                                  \
        if (m_base + r0 + 8 < M) {                                                         \
          *reinterpret_cast<float2*>(out_f32 + static_cast<int64_t>(m_base + r0 + 8) * out_stride_m + col) = \
              make_float2(fmaf(c0##NI##_2, scf.x, b2f.x), fmaf(c0##NI##_3, scf.y, b2f.y)); \
        }                                                                                  \
        if (m_base + r0 + 16 < M) {                                                        \
          *reinterpret_cast<float2*>(out_f32 + static_cast<int64_t>(m_base + r0 + 16) * out_stride_m + col) = \
              make_float2(fmaf(c1##NI##_0, scf.x, b2f.x), fmaf(c1##NI##_1, scf.y, b2f.y)); \
        }                                                                                  \
        if (m_base + r0 + 24 < M) {                                                        \
          *reinterpret_cast<float2*>(out_f32 + static_cast<int64_t>(m_base + r0 + 24) * out_stride_m + col) = \
              make_float2(fmaf(c1##NI##_2, scf.x, b2f.x), fmaf(c1##NI##_3, scf.y, b2f.y)); \
        }                                                                                  \
      }                                                                                    \
    } while (0)
    HY41_BM64_OUT_PTPC_F32(0);
    HY41_BM64_OUT_PTPC_F32(1);
    HY41_BM64_OUT_PTPC_F32(2);
    HY41_BM64_OUT_PTPC_F32(3);
#undef HY41_BM64_OUT_PTPC_F32
  } else {
#define HY41_BM64_OUT_PTPC(NI)                                                             \
    do {                                                                                   \
      float2 scf = make_float2(0.0f, 0.0f);                                                \
      float2 b2f = make_float2(0.0f, 0.0f);                                                \
      const int col = n_base + n_warp * 32 + (NI) * 8 + tig * 2;                           \
      if (col + 1 < N) {                                                                   \
        scf = make_float2(__ldg(scale_ptr + col), __ldg(scale_ptr + col + 1));             \
        if (!kDualOut && bias_ptr != nullptr) {                                            \
          b2f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + col));\
        }                                                                                  \
      }                                                                                    \
      reinterpret_cast<__nv_bfloat162*>(&smOut[r0][n_warp * 4 + (NI)])[tig] =              \
          __floats2bfloat162_rn(fmaf(c0##NI##_0, scf.x, b2f.x), fmaf(c0##NI##_1, scf.y, b2f.y)); \
      reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 8][n_warp * 4 + (NI)])[tig] =          \
          __floats2bfloat162_rn(fmaf(c0##NI##_2, scf.x, b2f.x), fmaf(c0##NI##_3, scf.y, b2f.y)); \
      reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 16][n_warp * 4 + (NI)])[tig] =         \
          __floats2bfloat162_rn(fmaf(c1##NI##_0, scf.x, b2f.x), fmaf(c1##NI##_1, scf.y, b2f.y)); \
      reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 24][n_warp * 4 + (NI)])[tig] =         \
          __floats2bfloat162_rn(fmaf(c1##NI##_2, scf.x, b2f.x), fmaf(c1##NI##_3, scf.y, b2f.y)); \
    } while (0)
    HY41_BM64_OUT_PTPC(0);
    HY41_BM64_OUT_PTPC(1);
    HY41_BM64_OUT_PTPC(2);
    HY41_BM64_OUT_PTPC(3);
#undef HY41_BM64_OUT_PTPC
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tx;
      const int mr = idx >> 3;
      const int vc = idx & 7;
      if (m_base + mr < M && n_base + vc * 8 < N) {
        uint4 out_v = smOut[mr][vc];
        if (!kDualOut && res_ptr != nullptr) {
          const uint4 rv = *reinterpret_cast<const uint4*>(
              res_ptr + static_cast<int64_t>(m_base + mr) * res_stride_m + n_base + vc * 8);
          out_v = add_bf16x8_u4(out_v, rv);
        }
        *reinterpret_cast<uint4*>(
            out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m + n_base + vc * 8) = out_v;
      }
    }
  }
}

template <bool kHasGate, bool kOutF32 = false>
static void dispatch_linear_w8a16_ptpc_single(
    const at::Tensor& x,
    const __nv_bfloat16* gate_ptr,
    int64_t gate_stride_m,
    const at::Tensor& weight_fp8,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& residual,
    at::Tensor& out) {
  const int64_t M = x.size(0);
  if (M <= 0) {
    return;
  }
  const int64_t K = x.size(1);
  const int64_t N = weight_fp8.size(0);
  TORCH_CHECK(x.is_cuda() && weight_fp8.is_cuda() && weight_scale.is_cuda() && out.is_cuda(),
              "linear_w8a16_ptpc_bf16 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.scalar_type() == at::kBFloat16 &&
                  (K >= 64) && ((K & 63) == 0) && ((x.stride(0) & 7) == 0),
              "linear_w8a16_ptpc_bf16 expects BF16 x [M, K] with K % 64 == 0");
  TORCH_CHECK(weight_fp8.dim() == 2 && weight_fp8.stride(1) == 1 &&
                  weight_fp8.stride(0) >= K && weight_fp8.stride(0) <= INT32_MAX &&
                  ((weight_fp8.stride(0) & 15) == 0) &&
                  weight_fp8.size(1) == K && (N >= 8) && ((N & 7) == 0) &&
                  weight_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "linear_w8a16_ptpc_bf16 expects 16B row-strided FP8 weight [N, K] with N % 8 == 0");
  TORCH_CHECK(weight_scale.is_contiguous() && weight_scale.numel() == N &&
                  weight_scale.scalar_type() == at::kFloat,
              "linear_w8a16_ptpc_bf16 expects contiguous FP32 weight_scale [N]");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N &&
                  out.stride(1) == 1 && ((out.stride(0) & 7) == 0) &&
                  out.scalar_type() == (kOutF32 ? at::kFloat : at::kBFloat16),
              "linear_w8a16_ptpc expects matching BF16/FP32 out [M, N]");

  const __nv_bfloat16* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->numel() == N && bias->scalar_type() == at::kBFloat16,
                "linear_w8a16_ptpc_bf16 expects contiguous BF16 bias [N]");
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
  }

  const __nv_bfloat16* res_ptr = nullptr;
  int64_t res_stride_m = 0;
  if (residual.has_value() && residual->defined()) {
    TORCH_CHECK(residual->is_cuda() && residual->dim() == 2 &&
                    residual->size(0) == M && residual->size(1) == N &&
                    residual->stride(1) == 1 && ((residual->stride(0) & 7) == 0) &&
                    residual->scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(residual->data_ptr()) & 15u) == 0u,
                "linear_w8a16_ptpc_bf16 expects 16B-aligned BF16 residual [M, N]");
    res_ptr = reinterpret_cast<const __nv_bfloat16*>(residual->data_ptr());
    res_stride_m = residual->stride(0);
  }

  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(weight_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(out.data_ptr())) & 15u) == 0u,
              "linear_w8a16_ptpc_bf16 requires 16B-aligned pointers");

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int64_t tiles_n32 = (N + 31) / 32;
  const int64_t tiles_n64 = (N + 63) / 64;
  const int64_t tiles_m16 = (M + 15) / 16;
  const int64_t tiles_m32 = (M + 31) / 32;
  const int64_t tiles_m64 = (M + 63) / 64;
  // Keep >=2 concurrent CTAs/SM across all 48 GB10 SMs so multi-stage cp.async hides LPDDR5X latency.
  if (M <= 16 && tiles_n64 * tiles_m16 < 96) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n32),
        static_cast<unsigned int>(tiles_m16));
    linear_w8a16_ptpc_bm16_bn32_4stage_kernel<kHasGate, false, kOutF32><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        gate_ptr,
        static_cast<const uint8_t*>(weight_fp8.data_ptr()),
        weight_scale.data_ptr<float>(),
        bias_ptr,
        res_ptr,
        out.data_ptr(),
        nullptr,
        nullptr,
        nullptr,
        static_cast<int32_t>(M),
        static_cast<int32_t>(N),
        0,
        static_cast<int32_t>(K),
        static_cast<int32_t>(tiles_n32),
        x.stride(0),
        gate_stride_m,
        res_stride_m,
        out.stride(0),
        0,
        static_cast<int32_t>(weight_fp8.stride(0)),
        0);
  } else if (M <= 16) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n64),
        static_cast<unsigned int>(tiles_m16));
    linear_w8a16_ptpc_bm16_bn64_4stage_kernel<kHasGate, false, kOutF32><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        gate_ptr,
        static_cast<const uint8_t*>(weight_fp8.data_ptr()),
        weight_scale.data_ptr<float>(),
        bias_ptr,
        res_ptr,
        out.data_ptr(),
        nullptr,
        nullptr,
        nullptr,
        static_cast<int32_t>(M),
        static_cast<int32_t>(N),
        0,
        static_cast<int32_t>(K),
        static_cast<int32_t>(tiles_n64),
        x.stride(0),
        gate_stride_m,
        res_stride_m,
        out.stride(0),
        0,
        static_cast<int32_t>(weight_fp8.stride(0)),
        0);
  } else if (M <= 32) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n32),
        static_cast<unsigned int>(tiles_m32));
    linear_w8a16_ptpc_bm32_bn32_4stage_kernel<kHasGate, false, kOutF32><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        gate_ptr,
        static_cast<const uint8_t*>(weight_fp8.data_ptr()),
        weight_scale.data_ptr<float>(),
        bias_ptr,
        res_ptr,
        out.data_ptr(),
        nullptr,
        nullptr,
        nullptr,
        static_cast<int32_t>(M),
        static_cast<int32_t>(N),
        0,
        static_cast<int32_t>(K),
        static_cast<int32_t>(tiles_n32),
        x.stride(0),
        gate_stride_m,
        res_stride_m,
        out.stride(0),
        0,
        static_cast<int32_t>(weight_fp8.stride(0)),
        0);
  } else if (tiles_n64 * tiles_m64 < 144) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n32),
        static_cast<unsigned int>(tiles_m64));
    linear_w8a16_ptpc_bm64_bn32_3stage_kernel<kHasGate, false, kOutF32><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        gate_ptr,
        static_cast<const uint8_t*>(weight_fp8.data_ptr()),
        weight_scale.data_ptr<float>(),
        bias_ptr,
        res_ptr,
        out.data_ptr(),
        nullptr,
        nullptr,
        nullptr,
        static_cast<int32_t>(M),
        static_cast<int32_t>(N),
        0,
        static_cast<int32_t>(K),
        static_cast<int32_t>(tiles_n32),
        x.stride(0),
        gate_stride_m,
        res_stride_m,
        out.stride(0),
        0,
        static_cast<int32_t>(weight_fp8.stride(0)),
        0);
  } else {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n64),
        static_cast<unsigned int>(tiles_m64));
    linear_w8a16_ptpc_bm64_bn64_3stage_kernel<kHasGate, false, kOutF32><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        gate_ptr,
        static_cast<const uint8_t*>(weight_fp8.data_ptr()),
        weight_scale.data_ptr<float>(),
        bias_ptr,
        res_ptr,
        out.data_ptr(),
        nullptr,
        nullptr,
        nullptr,
        static_cast<int32_t>(M),
        static_cast<int32_t>(N),
        0,
        static_cast<int32_t>(K),
        static_cast<int32_t>(tiles_n64),
        x.stride(0),
        gate_stride_m,
        res_stride_m,
        out.stride(0),
        0,
        static_cast<int32_t>(weight_fp8.stride(0)),
        0);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void linear_w8a16_ptpc_bf16(
    const at::Tensor& x,
    const at::Tensor& weight_fp8,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& residual,
    at::Tensor& out) {
  dispatch_linear_w8a16_ptpc_single<false, false>(
      x, nullptr, 0, weight_fp8, weight_scale, bias, residual, out);
}

void linear_w8a16_ptpc_f32(
    const at::Tensor& x,
    const at::Tensor& weight_fp8,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& out) {
  c10::optional<at::Tensor> no_res = c10::nullopt;
  dispatch_linear_w8a16_ptpc_single<false, true>(
      x, nullptr, 0, weight_fp8, weight_scale, bias, no_res, out);
}

void linear_w8a16_ptpc_gated_bf16(
    const at::Tensor& x,
    const at::Tensor& gate,
    const at::Tensor& weight_fp8,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& residual,
    at::Tensor& out) {
  TORCH_CHECK(gate.is_cuda() && gate.dim() == 2 && gate.sizes() == x.sizes() &&
                  gate.stride(1) == 1 && ((gate.stride(0) & 7) == 0) &&
                  gate.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(gate.data_ptr()) & 15u) == 0u,
              "linear_w8a16_ptpc_gated_bf16 expects 16B-aligned BF16 gate matching x");
  dispatch_linear_w8a16_ptpc_single<true>(
      x,
      reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
      gate.stride(0),
      weight_fp8,
      weight_scale,
      bias,
      residual,
      out);
}

void linear_w8a16_ptpc_pair_bf16(
    const at::Tensor& x,
    const at::Tensor& w1_fp8,
    const at::Tensor& ws1,
    at::Tensor& out1,
    const at::Tensor& w2_fp8,
    const at::Tensor& ws2,
    at::Tensor& out2) {
  const int64_t M = x.size(0);
  if (M <= 0) {
    return;
  }
  const int64_t K = x.size(1);
  const int64_t N1 = w1_fp8.size(0);
  const int64_t N2 = w2_fp8.size(0);
  TORCH_CHECK(x.is_cuda() && w1_fp8.is_cuda() && ws1.is_cuda() && out1.is_cuda() &&
                  w2_fp8.is_cuda() && ws2.is_cuda() && out2.is_cuda(),
              "linear_w8a16_ptpc_pair_bf16 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.scalar_type() == at::kBFloat16 &&
                  (K >= 64) && ((K & 63) == 0) && ((x.stride(0) & 7) == 0),
              "linear_w8a16_ptpc_pair_bf16 expects BF16 x [M, K] with K % 64 == 0");
  TORCH_CHECK(w1_fp8.dim() == 2 && w2_fp8.dim() == 2 &&
                  w1_fp8.stride(1) == 1 && w2_fp8.stride(1) == 1 &&
                  w1_fp8.stride(0) >= K && w2_fp8.stride(0) >= K &&
                  w1_fp8.stride(0) <= INT32_MAX && w2_fp8.stride(0) <= INT32_MAX &&
                  ((w1_fp8.stride(0) & 15) == 0) && ((w2_fp8.stride(0) & 15) == 0) &&
                  w1_fp8.size(1) == K && w2_fp8.size(1) == K &&
                  (N1 >= 64) && ((N1 & 63) == 0) && (N2 >= 64) && ((N2 & 63) == 0) &&
                  w1_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  w2_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "linear_w8a16_ptpc_pair_bf16 expects 64-aligned 16B row-strided FP8 weights [N1, K] and [N2, K]");
  TORCH_CHECK(ws1.is_contiguous() && ws1.numel() == N1 && ws1.scalar_type() == at::kFloat &&
                  ws2.is_contiguous() && ws2.numel() == N2 && ws2.scalar_type() == at::kFloat,
              "linear_w8a16_ptpc_pair_bf16 expects contiguous FP32 scales");
  TORCH_CHECK(out1.dim() == 2 && out1.size(0) == M && out1.size(1) == N1 &&
                  out1.stride(1) == 1 && ((out1.stride(0) & 7) == 0) &&
                  out1.scalar_type() == at::kBFloat16 &&
                  out2.dim() == 2 && out2.size(0) == M && out2.size(1) == N2 &&
                  out2.stride(1) == 1 && ((out2.stride(0) & 7) == 0) &&
                  out2.scalar_type() == at::kBFloat16,
              "linear_w8a16_ptpc_pair_bf16 output shape/stride mismatch");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(w1_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(w2_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(out1.data_ptr()) |
                reinterpret_cast<uintptr_t>(out2.data_ptr())) & 15u) == 0u,
              "linear_w8a16_ptpc_pair_bf16 requires 16B-aligned pointers");

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int64_t N_tot = N1 + N2;
  const int64_t tiles_n32 = N_tot / 32;
  const int64_t tiles_n64 = N_tot / 64;
  const int64_t tiles_m16 = (M + 15) / 16;
  const int64_t tiles_m32 = (M + 31) / 32;
  const int64_t tiles_m64 = (M + 63) / 64;
  if (M <= 16 && tiles_n64 * tiles_m16 < 96) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n32),
        static_cast<unsigned int>(tiles_m16));
    linear_w8a16_ptpc_bm16_bn32_4stage_kernel<false, true><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        nullptr,
        static_cast<const uint8_t*>(w1_fp8.data_ptr()),
        ws1.data_ptr<float>(),
        nullptr,
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(out1.data_ptr()),
        static_cast<const uint8_t*>(w2_fp8.data_ptr()),
        ws2.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out2.data_ptr()),
        static_cast<int32_t>(M),
        static_cast<int32_t>(N1),
        static_cast<int32_t>(N2),
        static_cast<int32_t>(K),
        static_cast<int32_t>(N1 / 32),
        x.stride(0),
        0,
        0,
        out1.stride(0),
        out2.stride(0),
        static_cast<int32_t>(w1_fp8.stride(0)),
        static_cast<int32_t>(w2_fp8.stride(0)));
  } else if (M <= 16) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n64),
        static_cast<unsigned int>(tiles_m16));
    linear_w8a16_ptpc_bm16_bn64_4stage_kernel<false, true><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        nullptr,
        static_cast<const uint8_t*>(w1_fp8.data_ptr()),
        ws1.data_ptr<float>(),
        nullptr,
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(out1.data_ptr()),
        static_cast<const uint8_t*>(w2_fp8.data_ptr()),
        ws2.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out2.data_ptr()),
        static_cast<int32_t>(M),
        static_cast<int32_t>(N1),
        static_cast<int32_t>(N2),
        static_cast<int32_t>(K),
        static_cast<int32_t>(N1 / 64),
        x.stride(0),
        0,
        0,
        out1.stride(0),
        out2.stride(0),
        static_cast<int32_t>(w1_fp8.stride(0)),
        static_cast<int32_t>(w2_fp8.stride(0)));
  } else if (M <= 32) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n32),
        static_cast<unsigned int>(tiles_m32));
    linear_w8a16_ptpc_bm32_bn32_4stage_kernel<false, true><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        nullptr,
        static_cast<const uint8_t*>(w1_fp8.data_ptr()),
        ws1.data_ptr<float>(),
        nullptr,
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(out1.data_ptr()),
        static_cast<const uint8_t*>(w2_fp8.data_ptr()),
        ws2.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out2.data_ptr()),
        static_cast<int32_t>(M),
        static_cast<int32_t>(N1),
        static_cast<int32_t>(N2),
        static_cast<int32_t>(K),
        static_cast<int32_t>(N1 / 32),
        x.stride(0),
        0,
        0,
        out1.stride(0),
        out2.stride(0),
        static_cast<int32_t>(w1_fp8.stride(0)),
        static_cast<int32_t>(w2_fp8.stride(0)));
  } else if (tiles_n64 * tiles_m64 < 144) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n32),
        static_cast<unsigned int>(tiles_m64));
    linear_w8a16_ptpc_bm64_bn32_3stage_kernel<false, true><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        nullptr,
        static_cast<const uint8_t*>(w1_fp8.data_ptr()),
        ws1.data_ptr<float>(),
        nullptr,
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(out1.data_ptr()),
        static_cast<const uint8_t*>(w2_fp8.data_ptr()),
        ws2.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out2.data_ptr()),
        static_cast<int32_t>(M),
        static_cast<int32_t>(N1),
        static_cast<int32_t>(N2),
        static_cast<int32_t>(K),
        static_cast<int32_t>(N1 / 32),
        x.stride(0),
        0,
        0,
        out1.stride(0),
        out2.stride(0),
        static_cast<int32_t>(w1_fp8.stride(0)),
        static_cast<int32_t>(w2_fp8.stride(0)));
  } else {
    const dim3 grid(
        static_cast<unsigned int>(tiles_n64),
        static_cast<unsigned int>(tiles_m64));
    linear_w8a16_ptpc_bm64_bn64_3stage_kernel<false, true><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        nullptr,
        static_cast<const uint8_t*>(w1_fp8.data_ptr()),
        ws1.data_ptr<float>(),
        nullptr,
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(out1.data_ptr()),
        static_cast<const uint8_t*>(w2_fp8.data_ptr()),
        ws2.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out2.data_ptr()),
        static_cast<int32_t>(M),
        static_cast<int32_t>(N1),
        static_cast<int32_t>(N2),
        static_cast<int32_t>(K),
        static_cast<int32_t>(N1 / 64),
        x.stride(0),
        0,
        0,
        out1.stride(0),
        out2.stride(0),
        static_cast<int32_t>(w1_fp8.stride(0)),
        static_cast<int32_t>(w2_fp8.stride(0)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ __launch_bounds__(384, 2) void engram_gated_update_carry_h3072_hc4_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden_ptr,     // [T, 4, 3072] or [T, 1, 3072] (stride_h=0)
    const __nv_bfloat16* __restrict__ mlp_ptr,        // optional [T, 3072] or nullptr
    const float* __restrict__ post_ptr,               // optional [T, 4] FP32 or nullptr
    const __nv_bfloat16* __restrict__ proj_ptr,       // [T, 5 * 3072]
    const int32_t* __restrict__ hashes_ptr,           // [T, num_hash_cols]
    const __nv_bfloat16* __restrict__ key_norm_ptr,   // [4, 3072]
    const __nv_bfloat16* __restrict__ query_norm_ptr, // [4, 3072]
    const __nv_bfloat16* __restrict__ pre_gamma_ptr,  // [3072]
    const __nv_bfloat16* __restrict__ hc_scales_ptr,  // [4, 3072]
    __nv_bfloat16* __restrict__ out_ptr,              // [T, 4, 3072] (may alias hidden_ptr when stride_h > 0)
    int64_t hidden_stride_t,
    int64_t hidden_stride_h,
    int64_t mlp_stride_t,
    int64_t post_stride_t,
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

  float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
  float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
  if (mlp_ptr != nullptr) {
    load_bf16x8_f32(mlp_ptr + token * mlp_stride_t + col, m0, m1, m2, m3, m4, m5, m6, m7);
  }

  if (smLive == 0) {
    if (mlp_ptr == nullptr && out_ptr == hidden_ptr &&
        out_stride_t == hidden_stride_t && out_stride_h == hidden_stride_h) {
      return;
    }
    for (int ch = 0; ch < 4; ++ch) {
      const __nv_bfloat16* src = hidden_ptr + token * hidden_stride_t + ch * hidden_stride_h + col;
      __nv_bfloat16* dst = out_ptr + token * out_stride_t + ch * out_stride_h + col;
      if (mlp_ptr != nullptr) {
        const float pg = post_ptr[token * post_stride_t + ch];
        dst[0] = __float2bfloat16_rn(fmaf(pg, m0, __bfloat162float(src[0])));
        dst[1] = __float2bfloat16_rn(fmaf(pg, m1, __bfloat162float(src[1])));
        dst[2] = __float2bfloat16_rn(fmaf(pg, m2, __bfloat162float(src[2])));
        dst[3] = __float2bfloat16_rn(fmaf(pg, m3, __bfloat162float(src[3])));
        dst[4] = __float2bfloat16_rn(fmaf(pg, m4, __bfloat162float(src[4])));
        dst[5] = __float2bfloat16_rn(fmaf(pg, m5, __bfloat162float(src[5])));
        dst[6] = __float2bfloat16_rn(fmaf(pg, m6, __bfloat162float(src[6])));
        dst[7] = __float2bfloat16_rn(fmaf(pg, m7, __bfloat162float(src[7])));
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dst[i] = src[i];
        }
      }
    }
    return;
  }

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

    float q0 = __bfloat162float(q_src[0]);
    float q1 = __bfloat162float(q_src[1]);
    float q2 = __bfloat162float(q_src[2]);
    float q3 = __bfloat162float(q_src[3]);
    float q4 = __bfloat162float(q_src[4]);
    float q5 = __bfloat162float(q_src[5]);
    float q6 = __bfloat162float(q_src[6]);
    float q7 = __bfloat162float(q_src[7]);
    if (mlp_ptr != nullptr) {
      const float pg = post_ptr[token * post_stride_t + ch];
      q0 = bf16_round_to_f32(fmaf(pg, m0, q0));
      q1 = bf16_round_to_f32(fmaf(pg, m1, q1));
      q2 = bf16_round_to_f32(fmaf(pg, m2, q2));
      q3 = bf16_round_to_f32(fmaf(pg, m3, q3));
      q4 = bf16_round_to_f32(fmaf(pg, m4, q4));
      q5 = bf16_round_to_f32(fmaf(pg, m5, q5));
      q6 = bf16_round_to_f32(fmaf(pg, m6, q6));
      q7 = bf16_round_to_f32(fmaf(pg, m7, q7));
    }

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

void engram_gated_update_carry_bf16(
    const at::Tensor& hidden,
    const c10::optional<at::Tensor>& mlp_out,
    const c10::optional<at::Tensor>& post_gates,
    const at::Tensor& proj,
    const at::Tensor& hashes,
    const at::Tensor& key_norm,
    const at::Tensor& query_norm,
    const at::Tensor& pre_gamma,
    const at::Tensor& hc_scales,
    double eps,
    at::Tensor& out) {
  TORCH_CHECK(hidden.is_cuda() && proj.is_cuda() && hashes.is_cuda() &&
                  key_norm.is_cuda() && query_norm.is_cuda() &&
                  pre_gamma.is_cuda() && hc_scales.is_cuda() && out.is_cuda(),
              "engram_gated_update_carry_bf16 requires CUDA tensors");
  TORCH_CHECK(hidden.dim() == 3 && hidden.size(1) == 4 && hidden.size(2) == 3072 &&
                  hidden.stride(2) == 1 && hidden.scalar_type() == at::kBFloat16,
              "engram_gated_update_carry_bf16 expects BF16 hidden [T, 4, 3072] (stride_h may be 0)");
  const int64_t num_tokens = hidden.size(0);
  TORCH_CHECK(out.dim() == 3 && out.size(0) == num_tokens &&
                  out.size(1) == 4 && out.size(2) == 3072 &&
                  out.stride(2) == 1 && out.stride(1) >= 3072 &&
                  out.scalar_type() == at::kBFloat16,
              "engram_gated_update_carry_bf16 expects non-broadcast BF16 out [T, 4, 3072]");
  if (out.data_ptr() == hidden.data_ptr()) {
    TORCH_CHECK(hidden.stride(1) == out.stride(1) && hidden.stride(0) == out.stride(0),
                "engram_gated_update_carry_bf16 in-place alias requires matching strides");
  }
  if (num_tokens <= 0) {
    return;
  }

  const __nv_bfloat16* mlp_ptr = nullptr;
  const float* post_ptr = nullptr;
  int64_t mlp_s0 = 0, post_s0 = 0;
  if (mlp_out.has_value() && mlp_out->defined()) {
    TORCH_CHECK(post_gates.has_value() && post_gates->defined(),
                "engram_gated_update_carry_bf16 requires post_gates with mlp_out");
    TORCH_CHECK(mlp_out->is_cuda() && mlp_out->dim() == 2 &&
                    mlp_out->size(0) == num_tokens && mlp_out->size(1) == 3072 &&
                    mlp_out->stride(1) == 1 && mlp_out->scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(mlp_out->data_ptr()) & 15u) == 0u &&
                    (mlp_out->stride(0) & 7) == 0,
                "engram_gated_update_carry_bf16 expects 16B-aligned BF16 mlp_out [T, 3072]");
    TORCH_CHECK(post_gates->is_cuda() && post_gates->dim() == 2 &&
                    post_gates->size(0) == num_tokens && post_gates->size(1) == 4 &&
                    post_gates->stride(1) == 1 && post_gates->scalar_type() == at::kFloat,
                "engram_gated_update_carry_bf16 expects FP32 post_gates [T, 4]");
    mlp_ptr = reinterpret_cast<const __nv_bfloat16*>(mlp_out->data_ptr());
    post_ptr = post_gates->data_ptr<float>();
    mlp_s0 = mlp_out->stride(0);
    post_s0 = post_gates->stride(0);
  }

  TORCH_CHECK(proj.dim() == 2 && proj.size(0) == num_tokens && proj.size(1) == 5 * 3072 &&
                  proj.stride(1) == 1 && proj.scalar_type() == at::kBFloat16,
              "engram_gated_update_carry_bf16 expects BF16 proj [T, 15360]");
  TORCH_CHECK(hashes.dim() == 2 && hashes.size(0) == num_tokens &&
                  hashes.stride(1) == 1 && hashes.scalar_type() == at::kInt,
              "engram_gated_update_carry_bf16 expects int32 hashes [T, cols]");
  TORCH_CHECK(key_norm.is_contiguous() && query_norm.is_contiguous() &&
                  pre_gamma.is_contiguous() && hc_scales.is_contiguous() &&
                  key_norm.scalar_type() == at::kBFloat16 &&
                  query_norm.scalar_type() == at::kBFloat16 &&
                  pre_gamma.scalar_type() == at::kBFloat16 &&
                  hc_scales.scalar_type() == at::kBFloat16 &&
                  key_norm.numel() == 4 * 3072 && query_norm.numel() == 4 * 3072 &&
                  pre_gamma.numel() == 3072 && hc_scales.numel() == 4 * 3072,
              "engram_gated_update_carry_bf16 expects contiguous BF16 norm/scale weights");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(key_norm.data_ptr()) |
                reinterpret_cast<uintptr_t>(query_norm.data_ptr()) |
                reinterpret_cast<uintptr_t>(pre_gamma.data_ptr()) |
                reinterpret_cast<uintptr_t>(hc_scales.data_ptr())) & 15u) == 0u,
              "engram_gated_update_carry_bf16 requires 16-byte aligned weight tensors");

  const c10::cuda::CUDAGuard guard(hidden.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  engram_gated_update_carry_h3072_hc4_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
      mlp_ptr,
      post_ptr,
      reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr()),
      hashes.data_ptr<int32_t>(),
      reinterpret_cast<const __nv_bfloat16*>(key_norm.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(query_norm.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(pre_gamma.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(hc_scales.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      hidden.stride(0),
      hidden.stride(1),
      mlp_s0,
      post_s0,
      proj.stride(0),
      hashes.stride(0),
      out.stride(0),
      out.stride(1),
      static_cast<int32_t>(hashes.size(1)),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =============================================================================
// Wave 10 Track A (2/3):
//   A) 384-Thread Fused SparkNet One-Shot RoCE AllReduce + Sandwich RMSNorm +
//      4-Stream iHC Boundary (`H=3072, hc=4`, 0-ULP, skips intermediate DRAM)
//   B) Single-Launch 16-CTA BF16->FP32 Tensor-Core Router GEMM + Top-16 Sigmoid
// =============================================================================

__global__ void __launch_bounds__(384, 2)
roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16_kernel(
    const uint8_t* __restrict__ inp_bytes,          // [rows, 3072] BF16
    const uint8_t* __restrict__ ar_weight_bytes,    // [3072] BF16 (post_proj_norm / post_fc2_norm / combine_output_norm)
    const uint4* __restrict__ res_in_vec,           // [rows, 4 * 384] uint4
    const float* __restrict__ post_in_ptr,          // [rows, 4] float
    const float* __restrict__ ihc_weight_ptr,       // [8, 12288] float
    const float* __restrict__ hc_scale_ptr,         // [2] float
    const float* __restrict__ hc_base_ptr,          // [8] float
    const uint4* __restrict__ ihc_norm_w_vec,       // [384] uint4
    uint4* __restrict__ res_out_vec,                // optional [rows, 4 * 384] uint4 or nullptr
    uint4* __restrict__ hidden_out_vec,             // [rows, 384] uint4
    float* __restrict__ post_out_ptr,               // [rows, 4] float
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
    float ar_eps,
    float magnitude,
    float hc_eps,
    float post_eps,
    float rms_eps,
    float variance_eps,
    bool round_before_norm) {
  __shared__ __align__(16) uint4 smRu[4][384];
  __shared__ float smRed[12][10];
  __shared__ float smPre[4];
  __shared__ float smScalar;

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
    roce_st_relaxed_sys_pack(send_slot + off, roce_ld_global_pack(inp_bytes + off));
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
      single_lane_max_bytes,
      /*exp_backoff=*/true);
  __syncthreads();
  if (bx == 0 && tx == 0) {
    roce_st_release_gpu_u32(&counters[arrival_index], seq);
  }

  // 4. Per-row fixed-rank-order FP32 reduce -> BF16 round -> Sandwich RMSNorm ->
  //    in-register uint4 `xu` -> 4-stream iHC fold + pre/post gates + input RMSNorm
  const uint8_t* recv_base = region + recv_off;
  const int col = tx * 8;

  for (int32_t row = bx; row < num_rows; row += grid_x) {
    const int64_t off = (static_cast<int64_t>(row) * 384 + tx) * 16;
    uint4 xu;
    {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      for (int src = 0; src < world_size; ++src) {
        const RocePack p =
            (src == rank)
                ? roce_ld_global_pack(inp_bytes + off)
                : roce_ld_relaxed_sys_pack(
                      recv_base +
                      ((static_cast<int64_t>(src) * slots + slot) *
                       static_cast<int64_t>(slot_bytes)) +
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

      const float v0 = bf16_round_to_f32(a0);
      const float v1 = bf16_round_to_f32(a1);
      const float v2 = bf16_round_to_f32(a2);
      const float v3 = bf16_round_to_f32(a3);
      const float v4 = bf16_round_to_f32(a4);
      const float v5 = bf16_round_to_f32(a5);
      const float v6 = bf16_round_to_f32(a6);
      const float v7 = bf16_round_to_f32(a7);

      float ar_sq = ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
                    ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        ar_sq += __shfl_xor_sync(0xffffffffu, ar_sq, mask);
      }
      if (lane == 0) {
        smRed[warp_id][0] = ar_sq;
      }
      __syncthreads();
      if (warp_id == 0) {
        float wsq = (lane < 12) ? smRed[lane][0] : 0.0f;
#pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
          wsq += __shfl_xor_sync(0xffffffffu, wsq, mask);
        }
        if (lane == 0) {
          smScalar = rsqrtf(wsq * (1.0f / 3072.0f) + ar_eps);
        }
      }
      __syncthreads();

      const float inv_ar = smScalar;
      const RocePack wp = roce_ld_global_pack(ar_weight_bytes + tx * 16);
      float w0, w1, w2, w3, w4, w5, w6, w7;
      roce_unpack_bf16x2(wp.w[0], w0, w1);
      roce_unpack_bf16x2(wp.w[1], w2, w3);
      roce_unpack_bf16x2(wp.w[2], w4, w5);
      roce_unpack_bf16x2(wp.w[3], w6, w7);

      xu.x = roce_pack_f32x2_to_bf16x2((v0 * inv_ar) * w0, (v1 * inv_ar) * w1);
      xu.y = roce_pack_f32x2_to_bf16x2((v2 * inv_ar) * w2, (v3 * inv_ar) * w3);
      xu.z = roce_pack_f32x2_to_bf16x2((v4 * inv_ar) * w4, (v5 * inv_ar) * w5);
      xu.w = roce_pack_f32x2_to_bf16x2((v6 * inv_ar) * w6, (v7 * inv_ar) * w7);
    }

    const int64_t row64 = static_cast<int64_t>(row);
    const uint4* res_row = res_in_vec + row64 * (4 * 384);
    uint4* dst_res = (res_out_vec != nullptr) ? (res_out_vec + row64 * (4 * 384)) : nullptr;
    const float4 pg = *reinterpret_cast<const float4*>(post_in_ptr + row64 * 4);

    float sq = 0.0f;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      const float pg_s = (s == 0) ? pg.x : ((s == 1) ? pg.y : ((s == 2) ? pg.z : pg.w));
      const uint4 ru = ihc_fold_stream_u4(res_row[s * 384 + tx], xu, pg_s);
      smRu[s][tx] = ru;
      if (dst_res != nullptr) {
        dst_res[s * 384 + tx] = ru;
      }
      const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&ru);
      const float2 rf0 = __bfloat1622float2(r2[0]);
      const float2 rf1 = __bfloat1622float2(r2[1]);
      const float2 rf2 = __bfloat1622float2(r2[2]);
      const float2 rf3 = __bfloat1622float2(r2[3]);
      sq += ((rf0.x * rf0.x + rf0.y * rf0.y) + (rf1.x * rf1.x + rf1.y * rf1.y)) +
            ((rf2.x * rf2.x + rf2.y * rf2.y) + (rf3.x * rf3.x + rf3.y * rf3.y));
      const float* w_base = ihc_weight_ptr + s * 3072;
      auto dot_row = [&](int row_idx) -> float {
        const float* wp = w_base + row_idx * 12288 + col;
        const float4 wlo = *reinterpret_cast<const float4*>(wp);
        const float4 whi = *reinterpret_cast<const float4*>(wp + 4);
        return ((rf0.x * wlo.x + rf0.y * wlo.y) + (rf1.x * wlo.z + rf1.y * wlo.w)) +
               ((rf2.x * whi.x + rf2.y * whi.y) + (rf3.x * whi.z + rf3.y * whi.w));
      };
      m0 += dot_row(0);
      m1 += dot_row(1);
      asm volatile("" ::: "memory");
      m2 += dot_row(2);
      m3 += dot_row(3);
      asm volatile("" ::: "memory");
      m4 += dot_row(4);
      m5 += dot_row(5);
      asm volatile("" ::: "memory");
      m6 += dot_row(6);
      m7 += dot_row(7);
      asm volatile("" ::: "memory");
    }

#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, mask);
      m0 += __shfl_xor_sync(0xffffffffu, m0, mask);
      m1 += __shfl_xor_sync(0xffffffffu, m1, mask);
      m2 += __shfl_xor_sync(0xffffffffu, m2, mask);
      m3 += __shfl_xor_sync(0xffffffffu, m3, mask);
      m4 += __shfl_xor_sync(0xffffffffu, m4, mask);
      m5 += __shfl_xor_sync(0xffffffffu, m5, mask);
      m6 += __shfl_xor_sync(0xffffffffu, m6, mask);
      m7 += __shfl_xor_sync(0xffffffffu, m7, mask);
    }
    if (lane == 0) {
      smRed[warp_id][0] = sq;
      smRed[warp_id][1] = m0;
      smRed[warp_id][2] = m1;
      smRed[warp_id][3] = m2;
      smRed[warp_id][4] = m3;
      smRed[warp_id][5] = m4;
      smRed[warp_id][6] = m5;
      smRed[warp_id][7] = m6;
      smRed[warp_id][8] = m7;
    }
    __syncthreads();

    if (warp_id == 0) {
      float asq = (lane < 12) ? smRed[lane][0] : 0.0f;
      float am0 = (lane < 12) ? smRed[lane][1] : 0.0f;
      float am1 = (lane < 12) ? smRed[lane][2] : 0.0f;
      float am2 = (lane < 12) ? smRed[lane][3] : 0.0f;
      float am3 = (lane < 12) ? smRed[lane][4] : 0.0f;
      float am4 = (lane < 12) ? smRed[lane][5] : 0.0f;
      float am5 = (lane < 12) ? smRed[lane][6] : 0.0f;
      float am6 = (lane < 12) ? smRed[lane][7] : 0.0f;
      float am7 = (lane < 12) ? smRed[lane][8] : 0.0f;
#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        asq += __shfl_xor_sync(0xffffffffu, asq, mask);
        am0 += __shfl_xor_sync(0xffffffffu, am0, mask);
        am1 += __shfl_xor_sync(0xffffffffu, am1, mask);
        am2 += __shfl_xor_sync(0xffffffffu, am2, mask);
        am3 += __shfl_xor_sync(0xffffffffu, am3, mask);
        am4 += __shfl_xor_sync(0xffffffffu, am4, mask);
        am5 += __shfl_xor_sync(0xffffffffu, am5, mask);
        am6 += __shfl_xor_sync(0xffffffffu, am6, mask);
        am7 += __shfl_xor_sync(0xffffffffu, am7, mask);
      }
      if (lane == 0) {
        const float inv_rms = rsqrtf(asq * (1.0f / 12288.0f) + rms_eps);
        const float s_pre = hc_scale_ptr[0] * inv_rms;
        const float s_post = hc_scale_ptr[1] * inv_rms;
        const float4 b_pre = *reinterpret_cast<const float4*>(hc_base_ptr);
        const float4 b_post = *reinterpret_cast<const float4*>(hc_base_ptr + 4);
        smPre[0] = exact_sigmoid(fmaf(am0, s_pre, b_pre.x)) + hc_eps;
        smPre[1] = exact_sigmoid(fmaf(am1, s_pre, b_pre.y)) + hc_eps;
        smPre[2] = exact_sigmoid(fmaf(am2, s_pre, b_pre.z)) + hc_eps;
        smPre[3] = exact_sigmoid(fmaf(am3, s_pre, b_pre.w)) + hc_eps;
        const float4 po = make_float4(
            fmaf(magnitude, exact_sigmoid(fmaf(am4, s_post, b_post.x)), post_eps),
            fmaf(magnitude, exact_sigmoid(fmaf(am5, s_post, b_post.y)), post_eps),
            fmaf(magnitude, exact_sigmoid(fmaf(am6, s_post, b_post.z)), post_eps),
            fmaf(magnitude, exact_sigmoid(fmaf(am7, s_post, b_post.w)), post_eps));
        *reinterpret_cast<float4*>(post_out_ptr + row64 * 4) = po;
      }
    }
    __syncthreads();

    const float p0 = smPre[0];
    const float p1 = smPre[1];
    const float p2 = smPre[2];
    const float p3 = smPre[3];
    const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&smRu[0][tx]);
    const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&smRu[1][tx]);
    const __nv_bfloat162* r2_2 = reinterpret_cast<const __nv_bfloat162*>(&smRu[2][tx]);
    const __nv_bfloat162* r3_2 = reinterpret_cast<const __nv_bfloat162*>(&smRu[3][tx]);

    auto mix_pair = [&](int idx) -> float2 {
      const float2 a = __bfloat1622float2(r0_2[idx]);
      const float2 b = __bfloat1622float2(r1_2[idx]);
      const float2 c = __bfloat1622float2(r2_2[idx]);
      const float2 d = __bfloat1622float2(r3_2[idx]);
      float yx = (p0 * a.x + p1 * b.x) + (p2 * c.x + p3 * d.x);
      float yy = (p0 * a.y + p1 * b.y) + (p2 * c.y + p3 * d.y);
      if (round_before_norm) {
        yx = bf16_round_to_f32(yx);
        yy = bf16_round_to_f32(yy);
      }
      return make_float2(yx, yy);
    };

    const float2 y01 = mix_pair(0);
    const float2 y23 = mix_pair(1);
    const float2 y45 = mix_pair(2);
    const float2 y67 = mix_pair(3);

    float ysq = ((y01.x * y01.x + y01.y * y01.y) + (y23.x * y23.x + y23.y * y23.y)) +
                ((y45.x * y45.x + y45.y * y45.y) + (y67.x * y67.x + y67.y * y67.y));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      ysq += __shfl_xor_sync(0xffffffffu, ysq, mask);
    }
    if (lane == 0) {
      smRed[warp_id][0] = ysq;
    }
    __syncthreads();
    if (warp_id == 0) {
      float acc = (lane < 12) ? smRed[lane][0] : 0.0f;
#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
      }
      if (lane == 0) {
        smScalar = rsqrtf(acc * (1.0f / 3072.0f) + variance_eps);
      }
    }
    __syncthreads();

    const float inv_y = smScalar;
    const uint4 nw_u4 = ihc_norm_w_vec[tx];
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u4);
    const float2 nwf0 = __bfloat1622float2(nw2[0]);
    const float2 nwf1 = __bfloat1622float2(nw2[1]);
    const float2 nwf2 = __bfloat1622float2(nw2[2]);
    const float2 nwf3 = __bfloat1622float2(nw2[3]);

    uint4 out_u4;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    out2[0] = __floats2bfloat162_rn((y01.x * inv_y) * nwf0.x, (y01.y * inv_y) * nwf0.y);
    out2[1] = __floats2bfloat162_rn((y23.x * inv_y) * nwf1.x, (y23.y * inv_y) * nwf1.y);
    out2[2] = __floats2bfloat162_rn((y45.x * inv_y) * nwf2.x, (y45.y * inv_y) * nwf2.y);
    out2[3] = __floats2bfloat162_rn((y67.x * inv_y) * nwf3.x, (y67.y * inv_y) * nwf3.y);
    hidden_out_vec[row64 * 384 + tx] = out_u4;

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

void roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16(
    const at::Tensor& inp,
    const at::Tensor& ar_norm_weight,
    const at::Tensor& residual,
    const at::Tensor& post,
    const at::Tensor& ihc_weight,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& ihc_norm_weight,
    const c10::optional<at::Tensor>& residual_out,
    at::Tensor& hidden_out,
    at::Tensor& post_out,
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
    double ar_eps,
    double magnitude,
    double hc_eps,
    double post_eps,
    double rms_eps,
    double variance_eps,
    bool round_before_norm) {
  TORCH_CHECK(inp.is_cuda() && ar_norm_weight.is_cuda() && residual.is_cuda() &&
                  post.is_cuda() && ihc_weight.is_cuda() && hc_scale.is_cuda() &&
                  hc_base.is_cuda() && ihc_norm_weight.is_cuda() &&
                  hidden_out.is_cuda() && post_out.is_cuda() && counters.is_cuda(),
              "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 requires CUDA tensors");
  const int64_t num_rows = inp.size(0);
  if (num_rows <= 0) {
    return;
  }
  TORCH_CHECK(inp.is_contiguous() && inp.dim() == 2 && inp.size(1) == 3072 &&
                  inp.scalar_type() == at::kBFloat16 &&
                  ar_norm_weight.is_contiguous() && ar_norm_weight.numel() == 3072 &&
                  ar_norm_weight.scalar_type() == at::kBFloat16 &&
                  ihc_norm_weight.is_contiguous() && ihc_norm_weight.numel() == 3072 &&
                  ihc_norm_weight.scalar_type() == at::kBFloat16,
              "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 BF16 shape mismatch");
  TORCH_CHECK(residual.is_contiguous() && residual.dim() == 3 &&
                  residual.size(0) == num_rows && residual.size(1) == 4 &&
                  residual.size(2) == 3072 && residual.scalar_type() == at::kBFloat16 &&
                  post.is_contiguous() && post.dim() == 2 &&
                  post.size(0) == num_rows && post.size(1) == 4 &&
                  post.scalar_type() == at::kFloat,
              "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 residual/post mismatch");
  TORCH_CHECK(ihc_weight.is_contiguous() && ihc_weight.scalar_type() == at::kFloat &&
                  ihc_weight.dim() == 2 && ihc_weight.size(0) == 8 && ihc_weight.size(1) == 12288 &&
                  hc_scale.is_contiguous() && hc_scale.scalar_type() == at::kFloat &&
                  hc_scale.numel() == 2 &&
                  hc_base.is_contiguous() && hc_base.scalar_type() == at::kFloat &&
                  hc_base.numel() == 8,
              "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 iHC weight mismatch");
  TORCH_CHECK(hidden_out.is_contiguous() && hidden_out.scalar_type() == at::kBFloat16 &&
                  hidden_out.sizes() == inp.sizes() &&
                  post_out.is_contiguous() && post_out.scalar_type() == at::kFloat &&
                  post_out.sizes() == post.sizes() &&
                  counters.is_contiguous() && counters.scalar_type() == at::kInt,
              "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 output/counters mismatch");

  uint4* res_out_ptr = nullptr;
  if (residual_out.has_value() && residual_out->defined()) {
    TORCH_CHECK(residual_out->is_cuda() && residual_out->is_contiguous() &&
                    residual_out->scalar_type() == at::kBFloat16 &&
                    residual_out->sizes() == residual.sizes(),
                "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 invalid residual_out");
    res_out_ptr = reinterpret_cast<uint4*>(residual_out->data_ptr());
  }

  uintptr_t align_mask = reinterpret_cast<uintptr_t>(inp.data_ptr()) |
                         reinterpret_cast<uintptr_t>(ar_norm_weight.data_ptr()) |
                         reinterpret_cast<uintptr_t>(residual.data_ptr()) |
                         reinterpret_cast<uintptr_t>(post.data_ptr()) |
                         reinterpret_cast<uintptr_t>(ihc_weight.data_ptr()) |
                         reinterpret_cast<uintptr_t>(hc_base.data_ptr()) |
                         reinterpret_cast<uintptr_t>(ihc_norm_weight.data_ptr()) |
                         reinterpret_cast<uintptr_t>(hidden_out.data_ptr()) |
                         reinterpret_cast<uintptr_t>(post_out.data_ptr());
  if (res_out_ptr != nullptr) {
    align_mask |= reinterpret_cast<uintptr_t>(res_out_ptr);
  }
  TORCH_CHECK((align_mask & 15u) == 0u,
              "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 requires 16B alignment");
  TORCH_CHECK(grid_x >= 1 && (grid_x & (grid_x - 1)) == 0,
              "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 requires power-of-two grid_x");
  TORCH_CHECK(world_size >= 2 && world_size * hca_count <= 384,
              "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 invalid world_size/hca_count");
  TORCH_CHECK(num_rows <= INT32_MAX && slot_bytes > 0 && slot_bytes <= INT32_MAX &&
                  num_rows * 6144LL <= slot_bytes,
              "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16 payload exceeds slot_bytes");

  const c10::cuda::CUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16_kernel<<<
      static_cast<unsigned int>(grid_x),
      384,
      0,
      stream>>>(
      static_cast<const uint8_t*>(inp.data_ptr()),
      static_cast<const uint8_t*>(ar_norm_weight.data_ptr()),
      reinterpret_cast<const uint4*>(residual.data_ptr()),
      post.data_ptr<float>(),
      ihc_weight.data_ptr<float>(),
      hc_scale.data_ptr<float>(),
      hc_base.data_ptr<float>(),
      reinterpret_cast<const uint4*>(ihc_norm_weight.data_ptr()),
      res_out_ptr,
      reinterpret_cast<uint4*>(hidden_out.data_ptr()),
      post_out.data_ptr<float>(),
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
      static_cast<float>(ar_eps),
      static_cast<float>(magnitude),
      static_cast<float>(hc_eps),
      static_cast<float>(post_eps),
      static_cast<float>(rms_eps),
      static_cast<float>(variance_eps),
      round_before_norm);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct __align__(16) RouterGemmBm16Bn8Smem4Stage {
  uint4 smA[4][16][8];   // 8 KiB
  uint4 smB[4][8][8];    // 4 KiB
  int32_t is_last;
};

template <typename IdxT>
__global__ void __launch_bounds__(64, 6) router_gemm_topk16_512_bm16_bn8_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,      // [M, 3072] BF16 (1 <= M <= 64)
    const __nv_bfloat16* __restrict__ w_ptr,      // [512, 3072] BF16
    const float* __restrict__ bias_ptr,           // [512] FP32
    const uint8_t* __restrict__ pad_ptr,          // optional [M] uint8
    float* __restrict__ logits_scratch,           // [>=M, 512] FP32
    uint32_t* __restrict__ done_cnt,              // [>=tiles_m16] or [1] uint32
    float* __restrict__ weights_out,              // [M, 16] FP32
    IdxT* __restrict__ ids_out,                   // [M, 16] int32/int64
    int32_t M,
    int32_t tiles_m16,
    int32_t per_tile_cnt,
    int64_t x_stride_m,
    bool renormalize,
    float routed_scaling_factor) {
  __shared__ __align__(16) RouterGemmBm16Bn8Smem4Stage sm;
  const int bx = static_cast<int>(blockIdx.x);  // 0..63 (BN=8 -> 64 CTAs/M-tile across all 48 SMs)
  const int my = static_cast<int>(blockIdx.y);  // 0..tiles_m16-1
  const int m_base = my * 16;
  const int n_cta = bx * 8;
  const int tx = static_cast<int>(threadIdx.x);  // 0..63 (2 warps)
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;

  auto stage_tile = [&](int st, int k0) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 64 + tx;
      const int ar = idx >> 3;
      const int ac = idx & 7;
      const uint32_t dst_a =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
      if (m_base + ar < M) {
        cp_async_16b_pred(
            dst_a,
            x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8,
            16);
      } else {
        cp_async_16b_pred(dst_a, x_ptr, 0);
      }
    }
    const int br = tx >> 3;
    const int bc = tx & 7;
    const uint32_t dst_b =
        static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smB[st][br][bc ^ (br & 7)]));
    cp_async_16b_pred(
        dst_b,
        w_ptr + static_cast<int64_t>(n_cta + br) * 3072 + k0 + bc * 8,
        16);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  stage_tile(0, 0);
  stage_tile(1, 64);
  stage_tile(2, 128);

  const int a_r = lane & 15;
  const int a_c = lane >> 4;
  const int b_r = lane & 7;
  const int b_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int kt = 0; kt < 48; ++kt) {
    const int cur = kt & 3;
    if (kt + 2 < 48) {
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (kt + 1 < 48) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    if (kt + 3 < 48) {
      stage_tile((kt + 3) & 3, (kt + 3) * 64);
    }

    if (warp_id == 0) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ldmatrix_x4_b16(
            a0,
            a1,
            a2,
            a3,
            static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm.smA[cur][a_r][(ks * 2 + a_c) ^ (a_r & 7)])));
        ldmatrix_x2_b16(
            b0,
            b1,
            static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm.smB[cur][b_r][(ks * 2 + b_c) ^ (b_r & 7)])));
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }
  }

  if (warp_id == 0) {
    const int col2 = n_cta + tig * 2;
    if (m_base + grp < M) {
      *reinterpret_cast<float2*>(
          logits_scratch + static_cast<int64_t>(m_base + grp) * 512 + col2) =
          make_float2(d0, d1);
    }
    if (m_base + grp + 8 < M) {
      *reinterpret_cast<float2*>(
          logits_scratch + static_cast<int64_t>(m_base + grp + 8) * 512 + col2) =
          make_float2(d2, d3);
    }
  }
  __syncthreads();

  if (tx == 0) {
    __threadfence();
    uint32_t* cnt_p = (per_tile_cnt != 0) ? (done_cnt + my) : done_cnt;
    const uint32_t target_last =
        (per_tile_cnt != 0) ? 63u : static_cast<uint32_t>(64 * tiles_m16 - 1);
    const uint32_t prev = atomicAdd(cnt_p, 1u);
    if (prev == target_last) {
      *reinterpret_cast<volatile uint32_t*>(cnt_p) = 0u;
      __threadfence();
      sm.is_last = 1;
    } else {
      sm.is_last = 0;
    }
  }
  __syncthreads();
  if (sm.is_last == 0) {
    return;
  }

  const int row_begin = (per_tile_cnt != 0) ? m_base : 0;
  const int row_end =
      (per_tile_cnt != 0) ? (((m_base + 16) < M) ? (m_base + 16) : M) : M;
  for (int row = row_begin + warp_id; row < row_end; row += 2) {
    topk16_sigmoid_bias_512_row_device<float, IdxT, true>(
        logits_scratch,
        bias_ptr,
        pad_ptr,
        weights_out,
        ids_out,
        row,
        /*logits_row_stride=*/512,
        renormalize,
        routed_scaling_factor,
        lane);
  }
}

void router_gemm_topk16_512_bf16(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    const c10::optional<at::Tensor>& is_padding,
    bool renormalize,
    double routed_scaling_factor,
    at::Tensor& logits_scratch,
    at::Tensor& done_cnt,
    at::Tensor& weights_out,
    at::Tensor& ids_out) {
  const int64_t M = x.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(M <= 64, "router_gemm_topk16_512_bf16 supports decode M <= 64");
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda() &&
                  logits_scratch.is_cuda() && done_cnt.is_cuda() &&
                  weights_out.is_cuda() && ids_out.is_cuda(),
              "router_gemm_topk16_512_bf16 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 3072 && x.stride(1) == 1 &&
                  (x.stride(0) & 7) == 0 && x.scalar_type() == at::kBFloat16,
              "router_gemm_topk16_512_bf16 expects BF16 x [M, 3072]");
  TORCH_CHECK(weight.is_contiguous() && weight.dim() == 2 &&
                  weight.size(0) == 512 && weight.size(1) == 3072 &&
                  weight.scalar_type() == at::kBFloat16,
              "router_gemm_topk16_512_bf16 expects contiguous BF16 weight [512, 3072]");
  TORCH_CHECK(bias.is_contiguous() && bias.numel() == 512 &&
                  bias.scalar_type() == at::kFloat,
              "router_gemm_topk16_512_bf16 expects contiguous FP32 bias [512]");
  TORCH_CHECK(logits_scratch.is_contiguous() && logits_scratch.dim() == 2 &&
                  logits_scratch.size(0) >= M && logits_scratch.size(1) == 512 &&
                  logits_scratch.scalar_type() == at::kFloat,
              "router_gemm_topk16_512_bf16 expects contiguous FP32 logits_scratch [>=M, 512]");
  TORCH_CHECK(done_cnt.is_contiguous() && done_cnt.numel() >= 1 &&
                  done_cnt.scalar_type() == at::kInt,
              "router_gemm_topk16_512_bf16 expects int32 done_cnt [>=1]");
  TORCH_CHECK(weights_out.is_contiguous() && weights_out.dim() == 2 &&
                  weights_out.size(0) == M && weights_out.size(1) == 16 &&
                  weights_out.scalar_type() == at::kFloat &&
                  ids_out.is_contiguous() && ids_out.dim() == 2 &&
                  ids_out.size(0) == M && ids_out.size(1) == 16 &&
                  (ids_out.scalar_type() == at::kInt || ids_out.scalar_type() == at::kLong),
              "router_gemm_topk16_512_bf16 output tensor mismatch");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(weight.data_ptr()) |
                reinterpret_cast<uintptr_t>(bias.data_ptr()) |
                reinterpret_cast<uintptr_t>(logits_scratch.data_ptr())) & 15u) == 0u,
              "router_gemm_topk16_512_bf16 requires 16B-aligned x/weight/bias/logits_scratch");

  const uint8_t* pad_ptr = nullptr;
  if (is_padding.has_value() && is_padding->defined()) {
    TORCH_CHECK(is_padding->is_cuda() && is_padding->is_contiguous() &&
                    is_padding->numel() >= M && is_padding->element_size() == 1,
                "router_gemm_topk16_512_bf16 expects contiguous bool/uint8 is_padding");
    pad_ptr = static_cast<const uint8_t*>(is_padding->data_ptr());
  }

  const int32_t tiles_m16 = static_cast<int32_t>((M + 15) / 16);
  const int32_t per_tile_cnt = (done_cnt.numel() >= tiles_m16) ? 1 : 0;
  const dim3 grid(64u, static_cast<unsigned int>(tiles_m16));
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const float scale_f = static_cast<float>(routed_scaling_factor);
  if (ids_out.scalar_type() == at::kInt) {
    router_gemm_topk16_512_bm16_bn8_kernel<int32_t><<<grid, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        bias.data_ptr<float>(),
        pad_ptr,
        logits_scratch.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(done_cnt.data_ptr<int32_t>()),
        weights_out.data_ptr<float>(),
        ids_out.data_ptr<int32_t>(),
        static_cast<int32_t>(M),
        tiles_m16,
        per_tile_cnt,
        x.stride(0),
        renormalize,
        scale_f);
  } else {
    router_gemm_topk16_512_bm16_bn8_kernel<int64_t><<<grid, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        bias.data_ptr<float>(),
        pad_ptr,
        logits_scratch.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(done_cnt.data_ptr<int32_t>()),
        weights_out.data_ptr<float>(),
        ids_out.data_ptr<int64_t>(),
        static_cast<int32_t>(M),
        tiles_m16,
        per_tile_cnt,
        x.stride(0),
        renormalize,
        scale_f);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =============================================================================
// Wave 10 Track A (3/3): In-Graph DFly2.1 LogitCorrection & Survival-Gated Top-2
//   A) `dfly_lc_dual_rmsnorm_cat_bf16`: 1-launch `[hidden_norm ; embed_norm]` -> `[B, 6144]`
//   B) `dfly_conf_survival_gate_f32`: TP=2 rank-identical in-graph cumulative survival gate
//   C) `dfly_out_proj_add_top2_ptpc_bf16`: 64-CTA 8-lane sub-warp fused `slot_scale` +
//      `out_proj` (`[B, 128] x [60416, 128]^T` FP8) + `local_base` add + shard Top-2
//   D) `set_stream_l2_persisting_hy41`: 8 MiB L2 persisting window for `out_proj`
// =============================================================================

__global__ void __launch_bounds__(384, 3) dfly_lc_dual_rmsnorm_cat_h3072_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden_ptr,      // [B, 3072] BF16
    const __nv_bfloat16* __restrict__ prev_embed_ptr,  // [B, 3072] BF16
    const uint4* __restrict__ h_weight_vec,            // [384] uint4 (3072 BF16)
    const uint4* __restrict__ e_weight_vec,            // [384] uint4 (3072 BF16)
    uint4* __restrict__ out_cat_vec,                   // [B, 768] uint4 (6144 BF16)
    int64_t hidden_stride0,
    int64_t embed_stride0,
    float h_eps,
    float e_eps) {
  __shared__ float smWarpSq[12];
  __shared__ float smInvRms;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int part = static_cast<int>(blockIdx.y);  // 0 = hidden_norm, 1 = embed_norm
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const __nv_bfloat16* src_row =
      (part == 0) ? (hidden_ptr + row * hidden_stride0) : (prev_embed_ptr + row * embed_stride0);
  const uint4* w_vec = (part == 0) ? h_weight_vec : e_weight_vec;
  const float eps = (part == 0) ? h_eps : e_eps;

  uint4 xv;
  const __nv_bfloat16* src_elem = src_row + tx * 8;
  if ((reinterpret_cast<uintptr_t>(src_elem) & 15u) == 0u) {
    xv = *reinterpret_cast<const uint4*>(src_elem);
  } else {
    const uint2 lo = *reinterpret_cast<const uint2*>(src_elem);
    const uint2 hi = *reinterpret_cast<const uint2*>(src_elem + 4);
    xv = make_uint4(lo.x, lo.y, hi.x, hi.y);
  }

  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const float2 xf0 = __bfloat1622float2(x2[0]);
  const float2 xf1 = __bfloat1622float2(x2[1]);
  const float2 xf2 = __bfloat1622float2(x2[2]);
  const float2 xf3 = __bfloat1622float2(x2[3]);

  float sq = ((xf0.x * xf0.x + xf0.y * xf0.y) + (xf1.x * xf1.x + xf1.y * xf1.y)) +
             ((xf2.x * xf2.x + xf2.y * xf2.y) + (xf3.x * xf3.x + xf3.y * xf3.y));
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, mask);
  }
  if (lane == 0) {
    smWarpSq[warp_id] = sq;
  }
  __syncthreads();
  if (warp_id == 0) {
    float acc = (lane < 12) ? smWarpSq[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) {
      smInvRms = rsqrtf(acc * (1.0f / 3072.0f) + eps);
    }
  }
  __syncthreads();

  const float inv = smInvRms;
  const uint4 wv = w_vec[tx];
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
  const float2 wf0 = __bfloat1622float2(w2[0]);
  const float2 wf1 = __bfloat1622float2(w2[1]);
  const float2 wf2 = __bfloat1622float2(w2[2]);
  const float2 wf3 = __bfloat1622float2(w2[3]);

  uint4 ov;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
  o2[0] = __floats2bfloat162_rn((xf0.x * inv) * wf0.x, (xf0.y * inv) * wf0.y);
  o2[1] = __floats2bfloat162_rn((xf1.x * inv) * wf1.x, (xf1.y * inv) * wf1.y);
  o2[2] = __floats2bfloat162_rn((xf2.x * inv) * wf2.x, (xf2.y * inv) * wf2.y);
  o2[3] = __floats2bfloat162_rn((xf3.x * inv) * wf3.x, (xf3.y * inv) * wf3.y);
  out_cat_vec[row * 768 + part * 384 + tx] = ov;
}

void dfly_lc_dual_rmsnorm_cat_bf16(
    const at::Tensor& hidden,
    const at::Tensor& prev_embed,
    const at::Tensor& h_weight,
    const at::Tensor& e_weight,
    double h_eps,
    double e_eps,
    at::Tensor& out_cat) {
  const int64_t batch = hidden.size(0);
  if (batch <= 0) {
    return;
  }
  TORCH_CHECK(hidden.is_cuda() && prev_embed.is_cuda() &&
                  h_weight.is_cuda() && e_weight.is_cuda() && out_cat.is_cuda(),
              "dfly_lc_dual_rmsnorm_cat_bf16 requires CUDA tensors");
  TORCH_CHECK(hidden.dim() == 2 && hidden.size(1) == 3072 && hidden.stride(1) == 1 &&
                  prev_embed.dim() == 2 && prev_embed.size(0) == batch &&
                  prev_embed.size(1) == 3072 && prev_embed.stride(1) == 1 &&
                  hidden.scalar_type() == at::kBFloat16 &&
                  prev_embed.scalar_type() == at::kBFloat16,
              "dfly_lc_dual_rmsnorm_cat_bf16 expects BF16 [B, 3072] hidden & prev_embed");
  TORCH_CHECK(h_weight.is_contiguous() && h_weight.numel() == 3072 &&
                  h_weight.scalar_type() == at::kBFloat16 &&
                  e_weight.is_contiguous() && e_weight.numel() == 3072 &&
                  e_weight.scalar_type() == at::kBFloat16,
              "dfly_lc_dual_rmsnorm_cat_bf16 expects contiguous BF16 [3072] weights");
  TORCH_CHECK(out_cat.is_contiguous() && out_cat.dim() == 2 &&
                  out_cat.size(0) == batch && out_cat.size(1) == 6144 &&
                  out_cat.scalar_type() == at::kBFloat16,
              "dfly_lc_dual_rmsnorm_cat_bf16 expects contiguous BF16 out_cat [B, 6144]");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(h_weight.data_ptr()) |
                reinterpret_cast<uintptr_t>(e_weight.data_ptr()) |
                reinterpret_cast<uintptr_t>(out_cat.data_ptr())) & 15u) == 0u,
              "dfly_lc_dual_rmsnorm_cat_bf16 requires 16B-aligned weights & out_cat");

  const c10::cuda::CUDAGuard guard(hidden.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>(batch), 2u);
  dfly_lc_dual_rmsnorm_cat_h3072_bf16_kernel<<<grid, 384, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(prev_embed.data_ptr()),
      reinterpret_cast<const uint4*>(h_weight.data_ptr()),
      reinterpret_cast<const uint4*>(e_weight.data_ptr()),
      reinterpret_cast<uint4*>(out_cat.data_ptr()),
      hidden.stride(0),
      prev_embed.stride(0),
      static_cast<float>(h_eps),
      static_cast<float>(e_eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(64) dfly_conf_survival_gate_f32_kernel(
    const float* __restrict__ conf_probs_ptr,  // [>=B, num_steps] FP32
    const uint8_t* __restrict__ active_ptr,    // [B] bool/uint8
    float* __restrict__ cum_surv_ptr,          // [B] FP32
    int32_t* __restrict__ alive_flag_out,      // [1] int32
    int64_t conf_stride0,
    int32_t batch,
    int32_t step,
    int32_t min_keep_steps,
    float min_survival) {
  const int tid = static_cast<int>(threadIdx.x);
  bool row_alive = false;
  if (tid < batch) {
    const bool act = (active_ptr[tid] != 0);
    const float p = fminf(fmaxf(conf_probs_ptr[tid * conf_stride0 + step], 0.0f), 1.0f);
    const float prev = (step == 0) ? 1.0f : cum_surv_ptr[tid];
    const float cur = act ? (prev * p) : 0.0f;
    cum_surv_ptr[tid] = cur;
    if (act && cur >= min_survival) {
      row_alive = true;
    }
  }
  const uint32_t mask0 = __ballot_sync(0xffffffffu, (tid < 32) && row_alive);
  __shared__ uint32_t smAnyHi;
  if (tid >= 32) {
    const uint32_t mask1 = __ballot_sync(0xffffffffu, row_alive);
    if (tid == 32) {
      smAnyHi = mask1;
    }
  }
  __syncthreads();
  if (tid == 0) {
    const bool any_alive = (step < min_keep_steps) || (mask0 != 0u) || ((batch > 32) && (smAnyHi != 0u));
    alive_flag_out[0] = any_alive ? 1 : 0;
  }
}

void dfly_conf_survival_gate_f32(
    const at::Tensor& conf_probs,
    const at::Tensor& active,
    at::Tensor& cum_surv_buf,
    at::Tensor& alive_flag_out,
    int64_t step,
    int64_t min_keep_steps,
    double min_survival) {
  TORCH_CHECK(conf_probs.is_cuda() && active.is_cuda() &&
                  cum_surv_buf.is_cuda() && alive_flag_out.is_cuda(),
              "dfly_conf_survival_gate_f32 requires CUDA tensors");
  const auto dev = conf_probs.device();
  TORCH_CHECK(active.device() == dev && cum_surv_buf.device() == dev &&
                  alive_flag_out.device() == dev,
              "dfly_conf_survival_gate_f32 requires all tensors on the same CUDA device");
  TORCH_CHECK(active.dim() >= 1 && active.is_contiguous() && active.element_size() == 1,
              "dfly_conf_survival_gate_f32 invalid active");
  const int64_t batch = active.size(0);
  if (batch <= 0) {
    return;
  }
  TORCH_CHECK(batch <= 64, "dfly_conf_survival_gate_f32 supports decode batch <= 64");
  TORCH_CHECK(conf_probs.dim() == 2 && conf_probs.size(0) >= batch &&
                  step >= 0 && step < conf_probs.size(1) &&
                  conf_probs.stride(1) == 1 && conf_probs.scalar_type() == at::kFloat,
              "dfly_conf_survival_gate_f32 expects FP32 conf_probs [>=B, num_steps]");
  TORCH_CHECK(cum_surv_buf.is_contiguous() && cum_surv_buf.numel() >= batch &&
                  cum_surv_buf.scalar_type() == at::kFloat &&
                  alive_flag_out.is_contiguous() && alive_flag_out.numel() >= 1 &&
                  alive_flag_out.scalar_type() == at::kInt,
              "dfly_conf_survival_gate_f32 buffer mismatch");

  const c10::cuda::CUDAGuard guard(conf_probs.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dfly_conf_survival_gate_f32_kernel<<<1u, 64, 0, stream>>>(
      conf_probs.data_ptr<float>(),
      static_cast<const uint8_t*>(active.data_ptr()),
      cum_surv_buf.data_ptr<float>(),
      alive_flag_out.data_ptr<int32_t>(),
      conf_probs.stride(0),
      static_cast<int32_t>(batch),
      static_cast<int32_t>(step),
      static_cast<int32_t>(min_keep_steps),
      static_cast<float>(min_survival));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

constexpr int kDflyOutProjGridV = 64;

__global__ void __launch_bounds__(256, 3) dfly_out_proj_add_top2_ptpc_k128_bf16_kernel(
    const __nv_bfloat16* __restrict__ low_ptr,          // [B, 128] BF16
    const void* __restrict__ slot_scale_ptr,            // optional [num_slots] BF16 or FP32
    const uint8_t* __restrict__ w_fp8_ptr,              // [V_local, 128] FP8 E4M3
    const float* __restrict__ w_scale_ptr,              // [V_local] FP32
    const __nv_bfloat16* __restrict__ bias_ptr,         // optional [V_local] BF16
    const __nv_bfloat16* __restrict__ base_ptr,         // [B, V_local] BF16
    const int32_t* __restrict__ alive_flag_ptr,         // optional [1] int32
    float4* __restrict__ cta_scratch_ptr,               // [>=B, 64] float4
    uint32_t* __restrict__ done_cnt_ptr,                // [>=B] uint32 (self-resetting 0..63 -> 0)
    float* __restrict__ pack_out_ptr,                   // [B, 4] FP32
    int64_t low_stride0,
    int64_t base_stride0,
    int32_t step,
    int32_t slot_scale_mode,  // 0 = none, 1 = BF16, 2 = FP32
    int32_t vocab_start,
    int32_t valid_vocab) {
  const int bx = static_cast<int>(blockIdx.x);  // 0..63
  const int b = static_cast<int>(blockIdx.y);   // 0..B-1
  const int tx = static_cast<int>(threadIdx.x);

  if (alive_flag_ptr != nullptr &&
      *reinterpret_cast<const volatile int32_t*>(alive_flag_ptr) == 0) {
    if (bx == 0 && tx == 0) {
      const float id_f = __int_as_float(0x7fffffff);
      *reinterpret_cast<float4*>(pack_out_ptr + static_cast<int64_t>(b) * 4) =
          make_float4(-INFINITY, id_f, -INFINITY, id_f);
    }
    return;
  }

  __shared__ float smLow[128];
  __shared__ float smVal[8][2];
  __shared__ int32_t smIdx[8][2];
  __shared__ int32_t smIsLast;

  if (tx < 128) {
    float lv = __bfloat162float(low_ptr[static_cast<int64_t>(b) * low_stride0 + tx]);
    if (slot_scale_mode == 1) {
      const float sc =
          __bfloat162float(static_cast<const __nv_bfloat16*>(slot_scale_ptr)[step]);
      lv = bf16_round_to_f32(lv * sc);
    } else if (slot_scale_mode == 2) {
      const float sc = bf16_round_to_f32(static_cast<const float*>(slot_scale_ptr)[step]);
      lv = bf16_round_to_f32(lv * sc);
    }
    smLow[tx] = lv;
  }
  __syncthreads();

  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int sub_id = tx >> 3;     // 0..31 (32 x 8-lane sub-warps per CTA)
  const int sub_lane = tx & 7;    // 0..7
  const int k_off = sub_lane * 16;

  // Preload this sub-lane's 16 latent activations into registers once!
  const float4 l0 = *reinterpret_cast<const float4*>(smLow + k_off + 0);
  const float4 l1 = *reinterpret_cast<const float4*>(smLow + k_off + 4);
  const float4 l2 = *reinterpret_cast<const float4*>(smLow + k_off + 8);
  const float4 l3 = *reinterpret_cast<const float4*>(smLow + k_off + 12);

  const __nv_bfloat16* base_row = base_ptr + static_cast<int64_t>(b) * base_stride0;
  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;

  for (int32_t v = bx * 32 + sub_id; v < valid_vocab; v += kDflyOutProjGridV * 32) {
    const uint4 w16 =
        *reinterpret_cast<const uint4*>(w_fp8_ptr + static_cast<int64_t>(v) * 128 + k_off);
    const uint16_t* w2p = reinterpret_cast<const uint16_t*>(&w16);
    float acc = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const uint32_t bf2_u = cvt_fp8x2_to_bf16x2_u32(w2p[p]);
      const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2_u));
      float lx, ly;
      if (p == 0) { lx = l0.x; ly = l0.y; }
      else if (p == 1) { lx = l0.z; ly = l0.w; }
      else if (p == 2) { lx = l1.x; ly = l1.y; }
      else if (p == 3) { lx = l1.z; ly = l1.w; }
      else if (p == 4) { lx = l2.x; ly = l2.y; }
      else if (p == 5) { lx = l2.z; ly = l2.w; }
      else if (p == 6) { lx = l3.x; ly = l3.y; }
      else { lx = l3.z; ly = l3.w; }
      acc = fmaf(lx, wf.x, acc);
      acc = fmaf(ly, wf.y, acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (sub_lane == 0) {
      float delta = acc * w_scale_ptr[v];
      if (bias_ptr != nullptr) {
        delta += __bfloat162float(bias_ptr[v]);
      }
      const float delta_bf16 = bf16_round_to_f32(delta);
      const float score = bf16_round_to_f32(__bfloat162float(base_row[v]) + delta_bf16);
      top2_insert(v1, i1, v2, i2, score, vocab_start + v);
    }
  }

  // Reduce 4 sub-warps per 32-lane warp (active values live on sub_lane == 0 -> lanes 0, 8, 16, 24)
#pragma unroll
  for (int mask = 16; mask >= 8; mask >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, v1, mask);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, mask);
    const float ov2 = __shfl_xor_sync(0xffffffffu, v2, mask);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, mask);
    if (oi1 < 0x7fffffff) {
      top2_insert(v1, i1, v2, i2, ov1, oi1);
    }
    if (oi2 < 0x7fffffff) {
      top2_insert(v1, i1, v2, i2, ov2, oi2);
    }
  }

  if (lane == 0) {
    smVal[warp_id][0] = v1;
    smVal[warp_id][1] = v2;
    smIdx[warp_id][0] = i1;
    smIdx[warp_id][1] = i2;
  }
  __syncthreads();

  if (tx == 0) {
    float cv1 = -INFINITY, cv2 = -INFINITY;
    int32_t ci1 = 0x7fffffff, ci2 = 0x7fffffff;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (smIdx[w][0] < 0x7fffffff) {
        top2_insert(cv1, ci1, cv2, ci2, smVal[w][0], smIdx[w][0]);
      }
      if (smIdx[w][1] < 0x7fffffff) {
        top2_insert(cv1, ci1, cv2, ci2, smVal[w][1], smIdx[w][1]);
      }
    }
    cta_scratch_ptr[b * kDflyOutProjGridV + bx] =
        make_float4(cv1, __int_as_float(ci1), cv2, __int_as_float(ci2));
    __threadfence();
    const uint32_t prev = atomicAdd(&done_cnt_ptr[b], 1u);
    if (prev == static_cast<uint32_t>(kDflyOutProjGridV - 1)) {
      *reinterpret_cast<volatile uint32_t*>(&done_cnt_ptr[b]) = 0u;
      __threadfence();
      smIsLast = 1;
    } else {
      smIsLast = 0;
    }
  }
  __syncthreads();

  if (smIsLast == 0 || warp_id != 0) {
    return;
  }

  float gv1 = -INFINITY, gv2 = -INFINITY;
  int32_t gi1 = 0x7fffffff, gi2 = 0x7fffffff;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int c_idx = it * 32 + lane;
    const float4 p4 = __ldcg(&cta_scratch_ptr[b * kDflyOutProjGridV + c_idx]);
    const int32_t pi1 = __float_as_int(p4.y);
    const int32_t pi2 = __float_as_int(p4.w);
    if (pi1 < 0x7fffffff) {
      top2_insert(gv1, gi1, gv2, gi2, p4.x, pi1);
    }
    if (pi2 < 0x7fffffff) {
      top2_insert(gv1, gi1, gv2, gi2, p4.z, pi2);
    }
  }
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, gv1, mask);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, gi1, mask);
    const float ov2 = __shfl_xor_sync(0xffffffffu, gv2, mask);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, gi2, mask);
    if (oi1 < 0x7fffffff) {
      top2_insert(gv1, gi1, gv2, gi2, ov1, oi1);
    }
    if (oi2 < 0x7fffffff) {
      top2_insert(gv1, gi1, gv2, gi2, ov2, oi2);
    }
  }
  if (lane == 0) {
    *reinterpret_cast<float4*>(pack_out_ptr + static_cast<int64_t>(b) * 4) =
        make_float4(gv1, __int_as_float(gi1), gv2, __int_as_float(gi2));
  }
}

struct DflyOutProjTcBm16Bn64Smem {
  uint4 smA[2][16][8];  //  4,096 B: [16, 128] BF16 split into 2 x K=64 swizzled tiles
  uint4 smW[2][64][8];  // 16,384 B: double-buffered [64, 128] FP8 E4M3 (reused for Top-2 merge)
  int32_t smIsLast;     //      4 B
};

__global__ void __launch_bounds__(256, 2) dfly_out_proj_add_top2_tc_ptpc_k128_bf16_kernel(
    const __nv_bfloat16* __restrict__ low_ptr,          // [B, 128] BF16
    const void* __restrict__ slot_scale_ptr,            // optional [num_slots] BF16 or FP32
    const uint8_t* __restrict__ w_fp8_ptr,              // [V_local, 128] FP8 E4M3 (read 1x per 16-row tile!)
    const float* __restrict__ w_scale_ptr,              // [V_local] FP32
    const __nv_bfloat16* __restrict__ bias_ptr,         // optional [V_local] BF16
    const __nv_bfloat16* __restrict__ base_ptr,         // [B, V_local] BF16
    const int32_t* __restrict__ alive_flag_ptr,         // optional [1] int32
    float4* __restrict__ cta_scratch_ptr,               // [>=B, 64] float4
    uint32_t* __restrict__ done_cnt_ptr,                // [>=ceil(B/16)] uint32 (self-resetting 0..63 -> 0)
    float* __restrict__ pack_out_ptr,                   // [B, 4] FP32
    int64_t low_stride0,
    int64_t base_stride0,
    int32_t batch,
    int32_t base_rows,
    int32_t step,
    int32_t slot_scale_mode,  // 0 = none, 1 = BF16, 2 = FP32
    int32_t vocab_start,
    int32_t valid_vocab) {
  const int bx = static_cast<int>(blockIdx.x);   // 0..63
  const int by = static_cast<int>(blockIdx.y);   // 0..ceil(B/16)-1
  const int b_base = by * 16;
  const int b_rem = batch - b_base;
  const int b_cnt = (b_rem < 16) ? b_rem : 16;
  const int tx = static_cast<int>(threadIdx.x);
  if (b_cnt <= 0) {
    return;
  }

  const int32_t alive_val = (alive_flag_ptr != nullptr)
      ? *reinterpret_cast<const volatile int32_t*>(alive_flag_ptr)
      : 1;
  const int32_t eff_batch =
      (alive_val == 2 && base_rows > 0 && 2 * base_rows == batch) ? base_rows : batch;
  if (alive_val == 0 || b_base >= eff_batch) {
    if (bx == 0 && tx < b_cnt) {
      const float id_f = __int_as_float(0x7fffffff);
      *reinterpret_cast<float4*>(pack_out_ptr + static_cast<int64_t>(b_base + tx) * 4) =
          make_float4(-INFINITY, id_f, -INFINITY, id_f);
    }
    return;
  }
  const int eff_rem = eff_batch - b_base;
  const int active_cnt = (eff_rem < b_cnt) ? eff_rem : b_cnt;

  __shared__ __align__(16) DflyOutProjTcBm16Bn64Smem sm;

  float slot_sc_val = 1.0f;
  if (slot_scale_mode == 1) {
    slot_sc_val = __bfloat162float(static_cast<const __nv_bfloat16*>(slot_scale_ptr)[step]);
  } else if (slot_scale_mode == 2) {
    slot_sc_val = bf16_round_to_f32(static_cast<const float*>(slot_scale_ptr)[step]);
  }

  // Stage [16, 128] BF16 low (scaled & BF16-rounded) into smA[2][16][8] once per CTA (256 threads x 8 BF16 = 2048 BF16).
  {
    const int kh_ld = tx >> 7;          // 0..1 (K=0..63 vs K=64..127)
    const int ar_ld = (tx >> 3) & 15;   // 0..15
    const int ac_ld = tx & 7;           // 0..7 (8 BF16 = 1 uint4)
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if (ar_ld < active_cnt) {
      const __nv_bfloat16* src =
          low_ptr + static_cast<int64_t>(b_base + ar_ld) * low_stride0 + kh_ld * 64 + ac_ld * 8;
      if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        av = *reinterpret_cast<const uint4*>(src);
      } else {
        __nv_bfloat16* av_bf = reinterpret_cast<__nv_bfloat16*>(&av);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          av_bf[j] = src[j];
        }
      }
      if (slot_scale_mode != 0) {
        __nv_bfloat162* av2 = reinterpret_cast<__nv_bfloat162*>(&av);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f2 = __bfloat1622float2(av2[j]);
          av2[j] = __floats2bfloat162_rn(f2.x * slot_sc_val, f2.y * slot_sc_val);
        }
      }
    }
    sm.smA[kh_ld][ar_ld][ac_ld ^ (ar_ld & 7)] = av;
  }

  auto stage_w_tile = [&](int st, int v_base) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tx;  // 0..511 (64 rows x 8 uint4/row)
      const int wr = idx >> 3;        // 0..63
      const int wc = idx & 7;         // 0..7
      const uint32_t dst_s =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ (wr & 7)]));
      if (v_base + wr < valid_vocab) {
        const uint8_t* gsrc =
            w_fp8_ptr + static_cast<int64_t>(v_base + wr) * 128 + wc * 16;
        cp_async_16b_pred(dst_s, gsrc, 16);
      } else {
        cp_async_16b_pred(dst_s, w_fp8_ptr, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  const int warp_id = tx >> 5;   // 0..7
  const int lane = tx & 31;      // 0..31
  const int grp = lane >> 2;     // 0..7 (mma row r_lo = grp, r_hi = grp + 8)
  const int tig = lane & 3;      // 0..3 (mma cols tig*2, tig*2 + 1)
  const int a_r = lane & 15;
  const int a_c = lane >> 4;
  const int wr_mma = warp_id * 8 + grp;

  const bool lo_valid = (grp < active_cnt);
  const bool hi_valid = (grp + 8 < active_cnt);
  const int lo_row = b_base + grp;
  const int hi_row = b_base + grp + 8;
  const int lo_base_idx = (lo_row < base_rows) ? lo_row : (lo_row - base_rows);
  const int hi_base_idx = (hi_row < base_rows) ? hi_row : (hi_row - base_rows);
  const __nv_bfloat16* base_lo_row =
      lo_valid ? (base_ptr + static_cast<int64_t>(lo_base_idx) * base_stride0) : base_ptr;
  const __nv_bfloat16* base_hi_row =
      hi_valid ? (base_ptr + static_cast<int64_t>(hi_base_idx) * base_stride0) : base_ptr;

  float v1_lo = -INFINITY, v2_lo = -INFINITY;
  int32_t i1_lo = 0x7fffffff, i2_lo = 0x7fffffff;
  float v1_hi = -INFINITY, v2_hi = -INFINITY;
  int32_t i1_hi = 0x7fffffff, i2_hi = 0x7fffffff;

  constexpr int kVocabStep = kDflyOutProjGridV * 64;  // 4,096 vocab rows per outer step
  const int num_tiles =
      (valid_vocab > bx * 64) ? ((valid_vocab - bx * 64 + kVocabStep - 1) / kVocabStep) : 0;

  if (num_tiles > 0) {
    stage_w_tile(0, bx * 64);
  }

#pragma unroll 1
  for (int ti = 0; ti < num_tiles; ++ti) {
    const int cur = ti & 1;
    const int v_base = bx * 64 + ti * kVocabStep;
    if (ti + 1 < num_tiles) {
      stage_w_tile(cur ^ 1, v_base + kVocabStep);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4_b16(
            a0,
            a1,
            a2,
            a3,
            static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm.smA[kh][a_r][(ks * 2 + a_c) ^ (a_r & 7)])));
        const int k_chunk = kh * 4 + ks;
        const uint16_t* w16 =
            reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr_mma][k_chunk ^ (wr_mma & 7)]);
        const uint32_t b0 = cvt_fp8x2_to_bf16x2_u32(w16[tig]);
        const uint32_t b1 = cvt_fp8x2_to_bf16x2_u32(w16[4 + tig]);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }

    const int v0 = v_base + warp_id * 8 + tig * 2;
    const int v1 = v0 + 1;
    if (v0 < valid_vocab) {
      const float sc0 = w_scale_ptr[v0];
      const float bi0 = (bias_ptr != nullptr) ? __bfloat162float(bias_ptr[v0]) : 0.0f;
      if (lo_valid) {
        const float dl0 = bf16_round_to_f32(d0 * sc0 + bi0);
        const float s0 = bf16_round_to_f32(__bfloat162float(base_lo_row[v0]) + dl0);
        top2_insert(v1_lo, i1_lo, v2_lo, i2_lo, s0, vocab_start + v0);
      }
      if (hi_valid) {
        const float dh0 = bf16_round_to_f32(d2 * sc0 + bi0);
        const float sh0 = bf16_round_to_f32(__bfloat162float(base_hi_row[v0]) + dh0);
        top2_insert(v1_hi, i1_hi, v2_hi, i2_hi, sh0, vocab_start + v0);
      }
    }
    if (v1 < valid_vocab) {
      const float sc1 = w_scale_ptr[v1];
      const float bi1 = (bias_ptr != nullptr) ? __bfloat162float(bias_ptr[v1]) : 0.0f;
      if (lo_valid) {
        const float dl1 = bf16_round_to_f32(d1 * sc1 + bi1);
        const float s1 = bf16_round_to_f32(__bfloat162float(base_lo_row[v1]) + dl1);
        top2_insert(v1_lo, i1_lo, v2_lo, i2_lo, s1, vocab_start + v1);
      }
      if (hi_valid) {
        const float dh1 = bf16_round_to_f32(d3 * sc1 + bi1);
        const float sh1 = bf16_round_to_f32(__bfloat162float(base_hi_row[v1]) + dh1);
        top2_insert(v1_hi, i1_hi, v2_hi, i2_hi, sh1, vocab_start + v1);
      }
    }
    if (ti + 1 < num_tiles) {
      __syncthreads();
    }
  }
  __syncthreads();

  // Reduce the 4 tig lanes sharing the same grp inside each warp
#pragma unroll
  for (int mask = 2; mask >= 1; mask >>= 1) {
    const float ov1_l = __shfl_xor_sync(0xffffffffu, v1_lo, mask);
    const int32_t oi1_l = __shfl_xor_sync(0xffffffffu, i1_lo, mask);
    const float ov2_l = __shfl_xor_sync(0xffffffffu, v2_lo, mask);
    const int32_t oi2_l = __shfl_xor_sync(0xffffffffu, i2_lo, mask);
    if (oi1_l < 0x7fffffff) {
      top2_insert(v1_lo, i1_lo, v2_lo, i2_lo, ov1_l, oi1_l);
    }
    if (oi2_l < 0x7fffffff) {
      top2_insert(v1_lo, i1_lo, v2_lo, i2_lo, ov2_l, oi2_l);
    }
    const float ov1_h = __shfl_xor_sync(0xffffffffu, v1_hi, mask);
    const int32_t oi1_h = __shfl_xor_sync(0xffffffffu, i1_hi, mask);
    const float ov2_h = __shfl_xor_sync(0xffffffffu, v2_hi, mask);
    const int32_t oi2_h = __shfl_xor_sync(0xffffffffu, i2_hi, mask);
    if (oi1_h < 0x7fffffff) {
      top2_insert(v1_hi, i1_hi, v2_hi, i2_hi, ov1_h, oi1_h);
    }
    if (oi2_h < 0x7fffffff) {
      top2_insert(v1_hi, i1_hi, v2_hi, i2_hi, ov2_h, oi2_h);
    }
  }

  float (*smVal)[8][2] = reinterpret_cast<float (*)[8][2]>(&sm.smW[0][0][0]);
  int32_t (*smIdx)[8][2] = reinterpret_cast<int32_t (*)[8][2]>(&sm.smW[0][16][0]);
  if (tig == 0) {
    smVal[grp][warp_id][0] = v1_lo;
    smVal[grp][warp_id][1] = v2_lo;
    smIdx[grp][warp_id][0] = i1_lo;
    smIdx[grp][warp_id][1] = i2_lo;
    smVal[grp + 8][warp_id][0] = v1_hi;
    smVal[grp + 8][warp_id][1] = v2_hi;
    smIdx[grp + 8][warp_id][0] = i1_hi;
    smIdx[grp + 8][warp_id][1] = i2_hi;
  }
  __syncthreads();

  if (tx < b_cnt) {
    float cv1 = -INFINITY, cv2 = -INFINITY;
    int32_t ci1 = 0x7fffffff, ci2 = 0x7fffffff;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (smIdx[tx][w][0] < 0x7fffffff) {
        top2_insert(cv1, ci1, cv2, ci2, smVal[tx][w][0], smIdx[tx][w][0]);
      }
      if (smIdx[tx][w][1] < 0x7fffffff) {
        top2_insert(cv1, ci1, cv2, ci2, smVal[tx][w][1], smIdx[tx][w][1]);
      }
    }
    cta_scratch_ptr[(b_base + tx) * kDflyOutProjGridV + bx] =
        make_float4(cv1, __int_as_float(ci1), cv2, __int_as_float(ci2));
    __threadfence();
  }
  __syncthreads();

  if (tx == 0) {
    const uint32_t prev = atomicAdd(&done_cnt_ptr[by], 1u);
    if (prev == static_cast<uint32_t>(kDflyOutProjGridV - 1)) {
      *reinterpret_cast<volatile uint32_t*>(&done_cnt_ptr[by]) = 0u;
      __threadfence();
      sm.smIsLast = 1;
    } else {
      sm.smIsLast = 0;
    }
  }
  __syncthreads();

  if (sm.smIsLast == 0) {
    return;
  }

  for (int r = warp_id; r < b_cnt; r += 8) {
    const int b_row = b_base + r;
    if (r >= active_cnt) {
      if (lane == 0) {
        const float id_f = __int_as_float(0x7fffffff);
        *reinterpret_cast<float4*>(pack_out_ptr + static_cast<int64_t>(b_row) * 4) =
            make_float4(-INFINITY, id_f, -INFINITY, id_f);
      }
      continue;
    }
    float gv1 = -INFINITY, gv2 = -INFINITY;
    int32_t gi1 = 0x7fffffff, gi2 = 0x7fffffff;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int c_idx = it * 32 + lane;
      const float4 p4 = __ldcg(&cta_scratch_ptr[b_row * kDflyOutProjGridV + c_idx]);
      const int32_t pi1 = __float_as_int(p4.y);
      const int32_t pi2 = __float_as_int(p4.w);
      if (pi1 < 0x7fffffff) {
        top2_insert(gv1, gi1, gv2, gi2, p4.x, pi1);
      }
      if (pi2 < 0x7fffffff) {
        top2_insert(gv1, gi1, gv2, gi2, p4.z, pi2);
      }
    }
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      const float ov1 = __shfl_xor_sync(0xffffffffu, gv1, mask);
      const int32_t oi1 = __shfl_xor_sync(0xffffffffu, gi1, mask);
      const float ov2 = __shfl_xor_sync(0xffffffffu, gv2, mask);
      const int32_t oi2 = __shfl_xor_sync(0xffffffffu, gi2, mask);
      if (oi1 < 0x7fffffff) {
        top2_insert(gv1, gi1, gv2, gi2, ov1, oi1);
      }
      if (oi2 < 0x7fffffff) {
        top2_insert(gv1, gi1, gv2, gi2, ov2, oi2);
      }
    }
    if (lane == 0) {
      *reinterpret_cast<float4*>(pack_out_ptr + static_cast<int64_t>(b_row) * 4) =
          make_float4(gv1, __int_as_float(gi1), gv2, __int_as_float(gi2));
    }
  }
}

void dfly_out_proj_add_top2_ptpc_bf16(
    const at::Tensor& low,
    const c10::optional<at::Tensor>& slot_scale,
    int64_t step,
    const at::Tensor& w_fp8,
    const at::Tensor& w_scale,
    const c10::optional<at::Tensor>& bias,
    const at::Tensor& local_base,
    const c10::optional<at::Tensor>& alive_flag,
    at::Tensor& cta_scratch,
    at::Tensor& done_cnt,
    int64_t vocab_start,
    int64_t valid_vocab,
    at::Tensor& pack_out) {
  TORCH_CHECK(low.is_cuda() && w_fp8.is_cuda() && w_scale.is_cuda() &&
                  local_base.is_cuda() && cta_scratch.is_cuda() &&
                  done_cnt.is_cuda() && pack_out.is_cuda(),
              "dfly_out_proj_add_top2_ptpc_bf16 requires CUDA tensors");
  const auto dev = low.device();
  TORCH_CHECK(w_fp8.device() == dev && w_scale.device() == dev &&
                  local_base.device() == dev && cta_scratch.device() == dev &&
                  done_cnt.device() == dev && pack_out.device() == dev,
              "dfly_out_proj_add_top2_ptpc_bf16 requires all tensors on the same CUDA device");
  TORCH_CHECK(low.dim() == 2 && low.size(1) == 128 && low.stride(1) == 1 &&
                  low.scalar_type() == at::kBFloat16,
              "dfly_out_proj_add_top2_ptpc_bf16 expects BF16 low [B, 128]");
  TORCH_CHECK(w_fp8.is_contiguous() && w_fp8.dim() == 2 && w_fp8.size(1) == 128 &&
                  w_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(w_fp8.data_ptr()) & 15u) == 0u,
              "dfly_out_proj_add_top2_ptpc_bf16 expects 16B-aligned FP8 w_fp8 [V_local, 128]");
  const int64_t batch = low.size(0);
  if (batch <= 0) {
    return;
  }
  TORCH_CHECK(batch <= 64, "dfly_out_proj_add_top2_ptpc_bf16 supports decode batch <= 64");
  const int64_t local_vocab = w_fp8.size(0);
  TORCH_CHECK(w_scale.is_contiguous() && w_scale.numel() == local_vocab &&
                  w_scale.scalar_type() == at::kFloat,
              "dfly_out_proj_add_top2_ptpc_bf16 expects contiguous FP32 w_scale [V_local]");
  TORCH_CHECK(local_base.dim() == 2 &&
                  (local_base.size(0) == batch ||
                   (local_base.size(0) > 0 && 2 * local_base.size(0) == batch)) &&
                  local_base.size(1) >= valid_vocab && local_base.stride(1) == 1 &&
                  local_base.scalar_type() == at::kBFloat16,
              "dfly_out_proj_add_top2_ptpc_bf16 expects BF16 local_base [B or B/2, V_local]");
  const int64_t base_rows = local_base.size(0);
  const int64_t tiles_b16 = (batch + 15) / 16;
  const int64_t req_cnt = (batch == 1) ? 1 : tiles_b16;
  TORCH_CHECK(cta_scratch.is_contiguous() && cta_scratch.scalar_type() == at::kFloat &&
                  cta_scratch.numel() >= batch * kDflyOutProjGridV * 4 &&
                  (reinterpret_cast<uintptr_t>(cta_scratch.data_ptr()) & 15u) == 0u &&
                  done_cnt.is_contiguous() && done_cnt.scalar_type() == at::kInt &&
                  done_cnt.numel() >= req_cnt,
              "dfly_out_proj_add_top2_ptpc_bf16 invalid cta_scratch/done_cnt");
  TORCH_CHECK(pack_out.is_contiguous() && pack_out.dim() == 2 &&
                  pack_out.size(0) == batch && pack_out.size(1) == 4 &&
                  pack_out.scalar_type() == at::kFloat &&
                  (reinterpret_cast<uintptr_t>(pack_out.data_ptr()) & 15u) == 0u,
              "dfly_out_proj_add_top2_ptpc_bf16 expects 16B-aligned FP32 pack_out [B, 4]");

  const void* slot_sc_ptr = nullptr;
  int32_t slot_sc_mode = 0;
  if (slot_scale.has_value() && slot_scale->defined()) {
    TORCH_CHECK(slot_scale->is_cuda() && slot_scale->device() == dev &&
                    slot_scale->is_contiguous() &&
                    step >= 0 && step < slot_scale->numel(),
                "dfly_out_proj_add_top2_ptpc_bf16 invalid slot_scale/step");
    if (slot_scale->scalar_type() == at::kBFloat16) {
      slot_sc_mode = 1;
    } else if (slot_scale->scalar_type() == at::kFloat) {
      slot_sc_mode = 2;
    } else {
      TORCH_CHECK(false, "dfly_out_proj_add_top2_ptpc_bf16 expects BF16 or FP32 slot_scale");
    }
    slot_sc_ptr = slot_scale->data_ptr();
  }

  const __nv_bfloat16* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->device() == dev && bias->is_contiguous() &&
                    bias->numel() == local_vocab && bias->scalar_type() == at::kBFloat16,
                "dfly_out_proj_add_top2_ptpc_bf16 expects contiguous BF16 bias [V_local]");
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
  }

  const int32_t* alive_ptr = nullptr;
  if (alive_flag.has_value() && alive_flag->defined()) {
    TORCH_CHECK(alive_flag->is_cuda() && alive_flag->device() == dev &&
                    alive_flag->is_contiguous() &&
                    alive_flag->numel() >= 1 && alive_flag->scalar_type() == at::kInt,
                "dfly_out_proj_add_top2_ptpc_bf16 expects int32 alive_flag [>=1]");
    alive_ptr = alive_flag->data_ptr<int32_t>();
  }

  const int32_t eff_valid =
      static_cast<int32_t>(std::max<int64_t>(0, std::min<int64_t>(local_vocab, valid_vocab)));
  TORCH_CHECK(vocab_start >= 0 && vocab_start + static_cast<int64_t>(eff_valid) < 0x7fffffffLL,
              "dfly_out_proj_add_top2_ptpc_bf16 vocab_start + valid_vocab overflow");
  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (batch == 1) {
    const dim3 grid(static_cast<unsigned int>(kDflyOutProjGridV), 1u);
    dfly_out_proj_add_top2_ptpc_k128_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(low.data_ptr()),
        slot_sc_ptr,
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        w_scale.data_ptr<float>(),
        bias_ptr,
        reinterpret_cast<const __nv_bfloat16*>(local_base.data_ptr()),
        alive_ptr,
        reinterpret_cast<float4*>(cta_scratch.data_ptr<float>()),
        reinterpret_cast<uint32_t*>(done_cnt.data_ptr<int32_t>()),
        pack_out.data_ptr<float>(),
        low.stride(0),
        local_base.stride(0),
        static_cast<int32_t>(step),
        slot_sc_mode,
        static_cast<int32_t>(vocab_start),
        eff_valid);
  } else {
    const dim3 grid(
        static_cast<unsigned int>(kDflyOutProjGridV),
        static_cast<unsigned int>(tiles_b16));
    dfly_out_proj_add_top2_tc_ptpc_k128_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(low.data_ptr()),
        slot_sc_ptr,
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        w_scale.data_ptr<float>(),
        bias_ptr,
        reinterpret_cast<const __nv_bfloat16*>(local_base.data_ptr()),
        alive_ptr,
        reinterpret_cast<float4*>(cta_scratch.data_ptr<float>()),
        reinterpret_cast<uint32_t*>(done_cnt.data_ptr<int32_t>()),
        pack_out.data_ptr<float>(),
        low.stride(0),
        local_base.stride(0),
        static_cast<int32_t>(batch),
        static_cast<int32_t>(base_rows),
        static_cast<int32_t>(step),
        slot_sc_mode,
        static_cast<int32_t>(vocab_start),
        eff_valid);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(256, 2) dfly_out_proj_add_top8_ptpc_k128_bf16_kernel(
    const __nv_bfloat16* __restrict__ low_ptr,          // [B, 128] BF16
    const void* __restrict__ slot_scale_ptr,            // optional [num_slots] BF16 or FP32
    const uint8_t* __restrict__ w_fp8_ptr,              // [V_local, 128] FP8 E4M3
    const float* __restrict__ w_scale_ptr,              // [V_local] FP32
    const __nv_bfloat16* __restrict__ bias_ptr,         // optional [V_local] BF16
    const __nv_bfloat16* __restrict__ base_ptr,         // [B, V_local] BF16
    const int32_t* __restrict__ alive_flag_ptr,         // optional [1] int32
    float4* __restrict__ cta_scratch_ptr,               // [>=B, 64, 4] float4 (16 floats/CTA)
    uint32_t* __restrict__ done_cnt_ptr,                // [>=B] uint32 (self-resetting 0..63 -> 0)
    float* __restrict__ pack_out_ptr,                   // [B, 16] FP32
    int64_t low_stride0,
    int64_t base_stride0,
    int32_t step,
    int32_t slot_scale_mode,  // 0 = none, 1 = BF16, 2 = FP32
    int32_t vocab_start,
    int32_t valid_vocab) {
  const int bx = static_cast<int>(blockIdx.x);  // 0..63
  const int b = static_cast<int>(blockIdx.y);   // 0..B-1
  const int tx = static_cast<int>(threadIdx.x);

  if (alive_flag_ptr != nullptr &&
      *reinterpret_cast<const volatile int32_t*>(alive_flag_ptr) == 0) {
    if (bx == 0 && tx < 8) {
      pack_out_ptr[static_cast<int64_t>(b) * 16 + 2 * tx + 0] = -INFINITY;
      pack_out_ptr[static_cast<int64_t>(b) * 16 + 2 * tx + 1] = __int_as_float(0x7fffffff);
    }
    return;
  }

  __shared__ float smLow[128];
  __shared__ float smVal[64][8];
  __shared__ int32_t smIdx[64][8];
  __shared__ int32_t smIsLast;

  if (tx < 128) {
    float lv = __bfloat162float(low_ptr[static_cast<int64_t>(b) * low_stride0 + tx]);
    if (slot_scale_mode == 1) {
      const float sc =
          __bfloat162float(static_cast<const __nv_bfloat16*>(slot_scale_ptr)[step]);
      lv = bf16_round_to_f32(lv * sc);
    } else if (slot_scale_mode == 2) {
      const float sc = bf16_round_to_f32(static_cast<const float*>(slot_scale_ptr)[step]);
      lv = bf16_round_to_f32(lv * sc);
    }
    smLow[tx] = lv;
  }
  __syncthreads();

  const int sub_id = tx >> 3;     // 0..31
  const int sub_lane = tx & 7;    // 0..7
  const int k_off = sub_lane * 16;

  const float4 l0 = *reinterpret_cast<const float4*>(smLow + k_off + 0);
  const float4 l1 = *reinterpret_cast<const float4*>(smLow + k_off + 4);
  const float4 l2 = *reinterpret_cast<const float4*>(smLow + k_off + 8);
  const float4 l3 = *reinterpret_cast<const float4*>(smLow + k_off + 12);

  const __nv_bfloat16* base_row = base_ptr + static_cast<int64_t>(b) * base_stride0;
  float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
  float v4 = -INFINITY, v5 = -INFINITY, v6 = -INFINITY, v7 = -INFINITY;
  int32_t i0 = 0x7fffffff, i1 = 0x7fffffff, i2 = 0x7fffffff, i3 = 0x7fffffff;
  int32_t i4 = 0x7fffffff, i5 = 0x7fffffff, i6 = 0x7fffffff, i7 = 0x7fffffff;

  for (int32_t v = bx * 32 + sub_id; v < valid_vocab; v += kDflyOutProjGridV * 32) {
    const uint4 w16 =
        *reinterpret_cast<const uint4*>(w_fp8_ptr + static_cast<int64_t>(v) * 128 + k_off);
    const uint16_t* w2p = reinterpret_cast<const uint16_t*>(&w16);
    float acc = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const uint32_t bf2_u = cvt_fp8x2_to_bf16x2_u32(w2p[p]);
      const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2_u));
      float lx, ly;
      if (p == 0) { lx = l0.x; ly = l0.y; }
      else if (p == 1) { lx = l0.z; ly = l0.w; }
      else if (p == 2) { lx = l1.x; ly = l1.y; }
      else if (p == 3) { lx = l1.z; ly = l1.w; }
      else if (p == 4) { lx = l2.x; ly = l2.y; }
      else if (p == 5) { lx = l2.z; ly = l2.w; }
      else if (p == 6) { lx = l3.x; ly = l3.y; }
      else { lx = l3.z; ly = l3.w; }
      acc = fmaf(lx, wf.x, acc);
      acc = fmaf(ly, wf.y, acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (sub_lane == 0) {
      float delta = acc * w_scale_ptr[v];
      if (bias_ptr != nullptr) {
        delta += __bfloat162float(bias_ptr[v]);
      }
      const float delta_bf16 = bf16_round_to_f32(delta);
      const float score = bf16_round_to_f32(__bfloat162float(base_row[v]) + delta_bf16);
      top8_insert_hy41(v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5, v6, i6, v7, i7,
                       score, vocab_start + v);
    }
  }

  if (sub_lane == 0) {
    smVal[sub_id][0] = v0; smVal[sub_id][1] = v1; smVal[sub_id][2] = v2; smVal[sub_id][3] = v3;
    smVal[sub_id][4] = v4; smVal[sub_id][5] = v5; smVal[sub_id][6] = v6; smVal[sub_id][7] = v7;
    smIdx[sub_id][0] = i0; smIdx[sub_id][1] = i1; smIdx[sub_id][2] = i2; smIdx[sub_id][3] = i3;
    smIdx[sub_id][4] = i4; smIdx[sub_id][5] = i5; smIdx[sub_id][6] = i6; smIdx[sub_id][7] = i7;
  }
  __syncthreads();

  if (tx < 32) {
    for (int stride = 16; stride >= 1; stride >>= 1) {
      if (tx < stride) {
        int pa = 0, pb = 0;
        float mv0, mv1, mv2, mv3, mv4, mv5, mv6, mv7;
        int32_t mi0, mi1, mi2, mi3, mi4, mi5, mi6, mi7;
#define MERGE_CTA8_STEP(MV, MI)                                              \
  do {                                                                       \
    const float va = smVal[tx][pa];                                          \
    const int32_t ia = smIdx[tx][pa];                                        \
    const float vb = smVal[tx + stride][pb];                                 \
    const int32_t ib = smIdx[tx + stride][pb];                               \
    if (top_better_hy41(va, ia, vb, ib)) {                                   \
      MV = va; MI = ia; ++pa;                                                \
    } else {                                                                 \
      MV = vb; MI = ib; ++pb;                                                \
    }                                                                        \
  } while (0)
        MERGE_CTA8_STEP(mv0, mi0);
        MERGE_CTA8_STEP(mv1, mi1);
        MERGE_CTA8_STEP(mv2, mi2);
        MERGE_CTA8_STEP(mv3, mi3);
        MERGE_CTA8_STEP(mv4, mi4);
        MERGE_CTA8_STEP(mv5, mi5);
        MERGE_CTA8_STEP(mv6, mi6);
        MERGE_CTA8_STEP(mv7, mi7);
#undef MERGE_CTA8_STEP
        smVal[tx][0] = mv0; smVal[tx][1] = mv1; smVal[tx][2] = mv2; smVal[tx][3] = mv3;
        smVal[tx][4] = mv4; smVal[tx][5] = mv5; smVal[tx][6] = mv6; smVal[tx][7] = mv7;
        smIdx[tx][0] = mi0; smIdx[tx][1] = mi1; smIdx[tx][2] = mi2; smIdx[tx][3] = mi3;
        smIdx[tx][4] = mi4; smIdx[tx][5] = mi5; smIdx[tx][6] = mi6; smIdx[tx][7] = mi7;
      }
      __syncwarp();
    }
    if (tx < 4) {
      const int k0 = 2 * tx;
      cta_scratch_ptr[(b * kDflyOutProjGridV + bx) * 4 + tx] = make_float4(
          smVal[0][k0],
          __int_as_float(smIdx[0][k0]),
          smVal[0][k0 + 1],
          __int_as_float(smIdx[0][k0 + 1]));
      __threadfence();
    }
    __syncwarp();
    if (tx == 0) {
      const uint32_t prev = atomicAdd(&done_cnt_ptr[b], 1u);
      if (prev == static_cast<uint32_t>(kDflyOutProjGridV - 1)) {
        *reinterpret_cast<volatile uint32_t*>(&done_cnt_ptr[b]) = 0u;
        __threadfence();
        smIsLast = 1;
      } else {
        smIsLast = 0;
      }
    }
  }
  __syncthreads();

  if (smIsLast == 0) {
    return;
  }

  {
    const int c_idx = tx >> 2;
    const int q_idx = tx & 3;
    const float4 p4 = __ldcg(&cta_scratch_ptr[(b * kDflyOutProjGridV + c_idx) * 4 + q_idx]);
    smVal[c_idx][2 * q_idx + 0] = p4.x;
    smIdx[c_idx][2 * q_idx + 0] = __float_as_int(p4.y);
    smVal[c_idx][2 * q_idx + 1] = p4.z;
    smIdx[c_idx][2 * q_idx + 1] = __float_as_int(p4.w);
  }
  __syncthreads();

  if (tx < 32) {
    for (int stride = 32; stride >= 1; stride >>= 1) {
      if (tx < stride) {
        int pa = 0, pb = 0;
        float mv0, mv1, mv2, mv3, mv4, mv5, mv6, mv7;
        int32_t mi0, mi1, mi2, mi3, mi4, mi5, mi6, mi7;
#define MERGE_GLOB8_STEP(MV, MI)                                             \
  do {                                                                       \
    const float va = smVal[tx][pa];                                          \
    const int32_t ia = smIdx[tx][pa];                                        \
    const float vb = smVal[tx + stride][pb];                                 \
    const int32_t ib = smIdx[tx + stride][pb];                               \
    if (top_better_hy41(va, ia, vb, ib)) {                                   \
      MV = va; MI = ia; ++pa;                                                \
    } else {                                                                 \
      MV = vb; MI = ib; ++pb;                                                \
    }                                                                        \
  } while (0)
        MERGE_GLOB8_STEP(mv0, mi0);
        MERGE_GLOB8_STEP(mv1, mi1);
        MERGE_GLOB8_STEP(mv2, mi2);
        MERGE_GLOB8_STEP(mv3, mi3);
        MERGE_GLOB8_STEP(mv4, mi4);
        MERGE_GLOB8_STEP(mv5, mi5);
        MERGE_GLOB8_STEP(mv6, mi6);
        MERGE_GLOB8_STEP(mv7, mi7);
#undef MERGE_GLOB8_STEP
        smVal[tx][0] = mv0; smVal[tx][1] = mv1; smVal[tx][2] = mv2; smVal[tx][3] = mv3;
        smVal[tx][4] = mv4; smVal[tx][5] = mv5; smVal[tx][6] = mv6; smVal[tx][7] = mv7;
        smIdx[tx][0] = mi0; smIdx[tx][1] = mi1; smIdx[tx][2] = mi2; smIdx[tx][3] = mi3;
        smIdx[tx][4] = mi4; smIdx[tx][5] = mi5; smIdx[tx][6] = mi6; smIdx[tx][7] = mi7;
      }
      __syncwarp();
    }
    if (tx < 8) {
      pack_out_ptr[static_cast<int64_t>(b) * 16 + 2 * tx + 0] = smVal[0][tx];
      pack_out_ptr[static_cast<int64_t>(b) * 16 + 2 * tx + 1] = __int_as_float(smIdx[0][tx]);
    }
  }
}

__global__ void __launch_bounds__(256) dfly_out_proj_add_top8_tc_ptpc_k128_bf16_kernel(
    const __nv_bfloat16* __restrict__ low_ptr,       // [B, 128]
    const void* __restrict__ slot_scale_ptr,         // optional BF16 or FP32 [>= step + 1]
    const uint8_t* __restrict__ w_fp8_ptr,           // [V_local, 128] E4M3
    const float* __restrict__ w_scale_ptr,           // [V_local] FP32
    const __nv_bfloat16* __restrict__ bias_ptr,      // optional [V_local] BF16
    const __nv_bfloat16* __restrict__ base_ptr,      // [B, V_local] BF16
    const int32_t* __restrict__ alive_flag_ptr,      // optional [>=1] int32
    float4* __restrict__ cta_scratch_ptr,            // [B, 64, 4] float4 (= [B, 64, 16] float32)
    uint32_t* __restrict__ done_cnt_ptr,             // [ceil(B/16)] uint32 (zero-initialized)
    float* __restrict__ pack_out_ptr,                // [B, 16] float32
    int64_t low_stride0,
    int64_t base_stride0,
    int32_t batch,
    int32_t step,
    int32_t slot_scale_mode,                         // 0 = none, 1 = BF16, 2 = FP32
    int32_t vocab_start,
    int32_t valid_vocab) {
  const int bx = static_cast<int>(blockIdx.x);   // 0..63
  const int by = static_cast<int>(blockIdx.y);   // 0..ceil(B/16)-1
  const int b_base = by * 16;
  const int b_rem = batch - b_base;
  const int b_cnt = (b_rem < 16) ? b_rem : 16;
  const int tx = static_cast<int>(threadIdx.x);
  if (b_cnt <= 0) {
    return;
  }

  if (alive_flag_ptr != nullptr &&
      *reinterpret_cast<const volatile int32_t*>(alive_flag_ptr) == 0) {
    if (bx == 0) {
      const float id_f = __int_as_float(0x7fffffff);
      for (int idx = tx; idx < b_cnt * 8; idx += 256) {
        const int r = idx >> 3;
        const int k = idx & 7;
        float* dst = pack_out_ptr + static_cast<int64_t>(b_base + r) * 16 + 2 * k;
        dst[0] = -INFINITY;
        dst[1] = id_f;
      }
    }
    return;
  }

  __shared__ __align__(16) DflyOutProjTcBm16Bn64Smem sm;

  float slot_sc_val = 1.0f;
  if (slot_scale_mode == 1) {
    slot_sc_val = __bfloat162float(static_cast<const __nv_bfloat16*>(slot_scale_ptr)[step]);
  } else if (slot_scale_mode == 2) {
    slot_sc_val = bf16_round_to_f32(static_cast<const float*>(slot_scale_ptr)[step]);
  }

  // Stage [16, 128] BF16 low into smA[2][16][8] once per CTA (20,484 B total SMEM -> up to 4 CTAs/SM).
  {
    const int kh_ld = tx >> 7;          // 0..1
    const int ar_ld = (tx >> 3) & 15;   // 0..15
    const int ac_ld = tx & 7;           // 0..7
    uint4 av = make_uint4(0u, 0u, 0u, 0u);
    if (ar_ld < b_cnt) {
      const __nv_bfloat16* src =
          low_ptr + static_cast<int64_t>(b_base + ar_ld) * low_stride0 + kh_ld * 64 + ac_ld * 8;
      if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        av = *reinterpret_cast<const uint4*>(src);
      } else {
        __nv_bfloat16* av_bf = reinterpret_cast<__nv_bfloat16*>(&av);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          av_bf[j] = src[j];
        }
      }
      if (slot_scale_mode != 0) {
        __nv_bfloat162* av2 = reinterpret_cast<__nv_bfloat162*>(&av);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f2 = __bfloat1622float2(av2[j]);
          av2[j] = __floats2bfloat162_rn(f2.x * slot_sc_val, f2.y * slot_sc_val);
        }
      }
    }
    sm.smA[kh_ld][ar_ld][ac_ld ^ (ar_ld & 7)] = av;
  }

  auto stage_w_tile = [&](int st, int v_base) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tx;
      const int wr = idx >> 3;
      const int wc = idx & 7;
      const uint32_t dst_s =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ (wr & 7)]));
      if (v_base + wr < valid_vocab) {
        const uint8_t* gsrc =
            w_fp8_ptr + static_cast<int64_t>(v_base + wr) * 128 + wc * 16;
        cp_async_16b_pred(dst_s, gsrc, 16);
      } else {
        cp_async_16b_pred(dst_s, w_fp8_ptr, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int a_r = lane & 15;
  const int a_c = lane >> 4;
  const int wr_mma = warp_id * 8 + grp;

  const bool lo_valid = (grp < b_cnt);
  const bool hi_valid = (grp + 8 < b_cnt);
  const __nv_bfloat16* base_lo_row =
      lo_valid ? (base_ptr + static_cast<int64_t>(b_base + grp) * base_stride0) : base_ptr;
  const __nv_bfloat16* base_hi_row =
      hi_valid ? (base_ptr + static_cast<int64_t>(b_base + grp + 8) * base_stride0) : base_ptr;

  float lv0 = -INFINITY, lv1 = -INFINITY, lv2 = -INFINITY, lv3 = -INFINITY;
  float lv4 = -INFINITY, lv5 = -INFINITY, lv6 = -INFINITY, lv7 = -INFINITY;
  int32_t li0 = 0x7fffffff, li1 = 0x7fffffff, li2 = 0x7fffffff, li3 = 0x7fffffff;
  int32_t li4 = 0x7fffffff, li5 = 0x7fffffff, li6 = 0x7fffffff, li7 = 0x7fffffff;

  float hv0 = -INFINITY, hv1 = -INFINITY, hv2 = -INFINITY, hv3 = -INFINITY;
  float hv4 = -INFINITY, hv5 = -INFINITY, hv6 = -INFINITY, hv7 = -INFINITY;
  int32_t hi0 = 0x7fffffff, hi1 = 0x7fffffff, hi2 = 0x7fffffff, hi3 = 0x7fffffff;
  int32_t hi4 = 0x7fffffff, hi5 = 0x7fffffff, hi6 = 0x7fffffff, hi7 = 0x7fffffff;

  constexpr int kVocabStep = kDflyOutProjGridV * 64;
  const int num_tiles =
      (valid_vocab > bx * 64) ? ((valid_vocab - bx * 64 + kVocabStep - 1) / kVocabStep) : 0;

  if (num_tiles > 0) {
    stage_w_tile(0, bx * 64);
  }

#pragma unroll 1
  for (int ti = 0; ti < num_tiles; ++ti) {
    const int cur = ti & 1;
    const int v_base = bx * 64 + ti * kVocabStep;
    if (ti + 1 < num_tiles) {
      stage_w_tile(cur ^ 1, v_base + kVocabStep);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4_b16(
            a0,
            a1,
            a2,
            a3,
            static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm.smA[kh][a_r][(ks * 2 + a_c) ^ (a_r & 7)])));
        const int k_chunk = kh * 4 + ks;
        const uint16_t* w16 =
            reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr_mma][k_chunk ^ (wr_mma & 7)]);
        const uint32_t b0 = cvt_fp8x2_to_bf16x2_u32(w16[tig]);
        const uint32_t b1 = cvt_fp8x2_to_bf16x2_u32(w16[4 + tig]);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }

    const int v0 = v_base + warp_id * 8 + tig * 2;
    const int v1 = v0 + 1;
    if (v0 < valid_vocab) {
      const float sc0 = w_scale_ptr[v0];
      const float bi0 = (bias_ptr != nullptr) ? __bfloat162float(bias_ptr[v0]) : 0.0f;
      if (lo_valid) {
        const float dl0 = bf16_round_to_f32(d0 * sc0 + bi0);
        const float s0 = bf16_round_to_f32(__bfloat162float(base_lo_row[v0]) + dl0);
        top8_insert_hy41(lv0, li0, lv1, li1, lv2, li2, lv3, li3, lv4, li4, lv5, li5, lv6, li6, lv7, li7,
                         s0, vocab_start + v0);
      }
      if (hi_valid) {
        const float dh0 = bf16_round_to_f32(d2 * sc0 + bi0);
        const float sh0 = bf16_round_to_f32(__bfloat162float(base_hi_row[v0]) + dh0);
        top8_insert_hy41(hv0, hi0, hv1, hi1, hv2, hi2, hv3, hi3, hv4, hi4, hv5, hi5, hv6, hi6, hv7, hi7,
                         sh0, vocab_start + v0);
      }
    }
    if (v1 < valid_vocab) {
      const float sc1 = w_scale_ptr[v1];
      const float bi1 = (bias_ptr != nullptr) ? __bfloat162float(bias_ptr[v1]) : 0.0f;
      if (lo_valid) {
        const float dl1 = bf16_round_to_f32(d1 * sc1 + bi1);
        const float s1 = bf16_round_to_f32(__bfloat162float(base_lo_row[v1]) + dl1);
        top8_insert_hy41(lv0, li0, lv1, li1, lv2, li2, lv3, li3, lv4, li4, lv5, li5, lv6, li6, lv7, li7,
                         s1, vocab_start + v1);
      }
      if (hi_valid) {
        const float dh1 = bf16_round_to_f32(d3 * sc1 + bi1);
        const float sh1 = bf16_round_to_f32(__bfloat162float(base_hi_row[v1]) + dh1);
        top8_insert_hy41(hv0, hi0, hv1, hi1, hv2, hi2, hv3, hi3, hv4, hi4, hv5, hi5, hv6, hi6, hv7, hi7,
                         sh1, vocab_start + v1);
      }
    }
    if (ti + 1 < num_tiles) {
      __syncthreads();
    }
  }
  __syncthreads();

  // Reuse sm.smW (2 x 8,192 B = 16,384 B) to reduce 32 (warp_id, tig) producers per row in 2 passes (0 B extra SMEM).
  float (*smVal)[32][8] = reinterpret_cast<float (*)[32][8]>(&sm.smW[0][0][0]);
  int32_t (*smIdx)[32][8] = reinterpret_cast<int32_t (*)[32][8]>(&sm.smW[1][0][0]);
  const int p_idx = warp_id * 4 + tig;

  for (int half = 0; half < 2; ++half) {
    if (half == 1 && b_cnt <= 8) {
      break;
    }
    if (half == 0) {
      smVal[grp][p_idx][0] = lv0; smVal[grp][p_idx][1] = lv1;
      smVal[grp][p_idx][2] = lv2; smVal[grp][p_idx][3] = lv3;
      smVal[grp][p_idx][4] = lv4; smVal[grp][p_idx][5] = lv5;
      smVal[grp][p_idx][6] = lv6; smVal[grp][p_idx][7] = lv7;
      smIdx[grp][p_idx][0] = li0; smIdx[grp][p_idx][1] = li1;
      smIdx[grp][p_idx][2] = li2; smIdx[grp][p_idx][3] = li3;
      smIdx[grp][p_idx][4] = li4; smIdx[grp][p_idx][5] = li5;
      smIdx[grp][p_idx][6] = li6; smIdx[grp][p_idx][7] = li7;
    } else {
      smVal[grp][p_idx][0] = hv0; smVal[grp][p_idx][1] = hv1;
      smVal[grp][p_idx][2] = hv2; smVal[grp][p_idx][3] = hv3;
      smVal[grp][p_idx][4] = hv4; smVal[grp][p_idx][5] = hv5;
      smVal[grp][p_idx][6] = hv6; smVal[grp][p_idx][7] = hv7;
      smIdx[grp][p_idx][0] = hi0; smIdx[grp][p_idx][1] = hi1;
      smIdx[grp][p_idx][2] = hi2; smIdx[grp][p_idx][3] = hi3;
      smIdx[grp][p_idx][4] = hi4; smIdx[grp][p_idx][5] = hi5;
      smIdx[grp][p_idx][6] = hi6; smIdx[grp][p_idx][7] = hi7;
    }
    __syncthreads();

    const int r_local = half * 8 + warp_id;
    if (r_local < b_cnt) {
      for (int stride = 16; stride >= 1; stride >>= 1) {
        if (lane < stride) {
          int pa = 0, pb = 0;
          float mv0, mv1, mv2, mv3, mv4, mv5, mv6, mv7;
          int32_t mi0, mi1, mi2, mi3, mi4, mi5, mi6, mi7;
#define MERGE_TC8_CTA_STEP(MV, MI)                                           \
  do {                                                                       \
    const float va = smVal[warp_id][lane][pa];                               \
    const int32_t ia = smIdx[warp_id][lane][pa];                             \
    const float vb = smVal[warp_id][lane + stride][pb];                      \
    const int32_t ib = smIdx[warp_id][lane + stride][pb];                    \
    if (top_better_hy41(va, ia, vb, ib)) {                                   \
      MV = va; MI = ia; ++pa;                                                \
    } else {                                                                 \
      MV = vb; MI = ib; ++pb;                                                \
    }                                                                        \
  } while (0)
          MERGE_TC8_CTA_STEP(mv0, mi0);
          MERGE_TC8_CTA_STEP(mv1, mi1);
          MERGE_TC8_CTA_STEP(mv2, mi2);
          MERGE_TC8_CTA_STEP(mv3, mi3);
          MERGE_TC8_CTA_STEP(mv4, mi4);
          MERGE_TC8_CTA_STEP(mv5, mi5);
          MERGE_TC8_CTA_STEP(mv6, mi6);
          MERGE_TC8_CTA_STEP(mv7, mi7);
#undef MERGE_TC8_CTA_STEP
          smVal[warp_id][lane][0] = mv0; smVal[warp_id][lane][1] = mv1;
          smVal[warp_id][lane][2] = mv2; smVal[warp_id][lane][3] = mv3;
          smVal[warp_id][lane][4] = mv4; smVal[warp_id][lane][5] = mv5;
          smVal[warp_id][lane][6] = mv6; smVal[warp_id][lane][7] = mv7;
          smIdx[warp_id][lane][0] = mi0; smIdx[warp_id][lane][1] = mi1;
          smIdx[warp_id][lane][2] = mi2; smIdx[warp_id][lane][3] = mi3;
          smIdx[warp_id][lane][4] = mi4; smIdx[warp_id][lane][5] = mi5;
          smIdx[warp_id][lane][6] = mi6; smIdx[warp_id][lane][7] = mi7;
        }
        __syncwarp();
      }
      if (lane < 4) {
        const int k0 = 2 * lane;
        cta_scratch_ptr[((b_base + r_local) * kDflyOutProjGridV + bx) * 4 + lane] =
            make_float4(
                smVal[warp_id][0][k0],
                __int_as_float(smIdx[warp_id][0][k0]),
                smVal[warp_id][0][k0 + 1],
                __int_as_float(smIdx[warp_id][0][k0 + 1]));
        __threadfence();
      }
    }
    __syncthreads();
  }

  if (tx == 0) {
    const uint32_t prev = atomicAdd(&done_cnt_ptr[by], 1u);
    if (prev == static_cast<uint32_t>(kDflyOutProjGridV - 1)) {
      *reinterpret_cast<volatile uint32_t*>(&done_cnt_ptr[by]) = 0u;
      __threadfence();
      sm.smIsLast = 1;
    } else {
      sm.smIsLast = 0;
    }
  }
  __syncthreads();

  if (sm.smIsLast == 0) {
    return;
  }

  // Global 64-CTA merge: 4 warps at a time reuse sm.smW (4 * 64 * 8 * 4 = 8,192 B each for val & idx).
  float (*smGVal)[64][8] = reinterpret_cast<float (*)[64][8]>(&sm.smW[0][0][0]);
  int32_t (*smGIdx)[64][8] = reinterpret_cast<int32_t (*)[64][8]>(&sm.smW[1][0][0]);

  for (int r_chunk = 0; r_chunk < b_cnt; r_chunk += 4) {
    const int r_local = r_chunk + warp_id;
    if (warp_id < 4 && r_local < b_cnt) {
      const int b_row = b_base + r_local;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int c_idx = it * 32 + lane;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 p4 = __ldcg(&cta_scratch_ptr[(b_row * kDflyOutProjGridV + c_idx) * 4 + q]);
          smGVal[warp_id][c_idx][2 * q + 0] = p4.x;
          smGIdx[warp_id][c_idx][2 * q + 0] = __float_as_int(p4.y);
          smGVal[warp_id][c_idx][2 * q + 1] = p4.z;
          smGIdx[warp_id][c_idx][2 * q + 1] = __float_as_int(p4.w);
        }
      }
      __syncwarp();

      for (int stride = 32; stride >= 1; stride >>= 1) {
        if (lane < stride) {
          int pa = 0, pb = 0;
          float mv0, mv1, mv2, mv3, mv4, mv5, mv6, mv7;
          int32_t mi0, mi1, mi2, mi3, mi4, mi5, mi6, mi7;
#define MERGE_TC8_GLOB_STEP(MV, MI)                                          \
  do {                                                                       \
    const float va = smGVal[warp_id][lane][pa];                              \
    const int32_t ia = smGIdx[warp_id][lane][pa];                            \
    const float vb = smGVal[warp_id][lane + stride][pb];                     \
    const int32_t ib = smGIdx[warp_id][lane + stride][pb];                   \
    if (top_better_hy41(va, ia, vb, ib)) {                                   \
      MV = va; MI = ia; ++pa;                                                \
    } else {                                                                 \
      MV = vb; MI = ib; ++pb;                                                \
    }                                                                        \
  } while (0)
          MERGE_TC8_GLOB_STEP(mv0, mi0);
          MERGE_TC8_GLOB_STEP(mv1, mi1);
          MERGE_TC8_GLOB_STEP(mv2, mi2);
          MERGE_TC8_GLOB_STEP(mv3, mi3);
          MERGE_TC8_GLOB_STEP(mv4, mi4);
          MERGE_TC8_GLOB_STEP(mv5, mi5);
          MERGE_TC8_GLOB_STEP(mv6, mi6);
          MERGE_TC8_GLOB_STEP(mv7, mi7);
#undef MERGE_TC8_GLOB_STEP
          smGVal[warp_id][lane][0] = mv0; smGVal[warp_id][lane][1] = mv1;
          smGVal[warp_id][lane][2] = mv2; smGVal[warp_id][lane][3] = mv3;
          smGVal[warp_id][lane][4] = mv4; smGVal[warp_id][lane][5] = mv5;
          smGVal[warp_id][lane][6] = mv6; smGVal[warp_id][lane][7] = mv7;
          smGIdx[warp_id][lane][0] = mi0; smGIdx[warp_id][lane][1] = mi1;
          smGIdx[warp_id][lane][2] = mi2; smGIdx[warp_id][lane][3] = mi3;
          smGIdx[warp_id][lane][4] = mi4; smGIdx[warp_id][lane][5] = mi5;
          smGIdx[warp_id][lane][6] = mi6; smGIdx[warp_id][lane][7] = mi7;
        }
        __syncwarp();
      }
      if (lane < 8) {
        pack_out_ptr[static_cast<int64_t>(b_row) * 16 + 2 * lane + 0] = smGVal[warp_id][0][lane];
        pack_out_ptr[static_cast<int64_t>(b_row) * 16 + 2 * lane + 1] =
            __int_as_float(smGIdx[warp_id][0][lane]);
      }
    }
    __syncthreads();
  }
}

void dfly_out_proj_add_top8_ptpc_bf16(
    const at::Tensor& low,
    const c10::optional<at::Tensor>& slot_scale,
    int64_t step,
    const at::Tensor& w_fp8,
    const at::Tensor& w_scale,
    const c10::optional<at::Tensor>& bias,
    const at::Tensor& local_base,
    const c10::optional<at::Tensor>& alive_flag,
    at::Tensor& cta_scratch,
    at::Tensor& done_cnt,
    int64_t vocab_start,
    int64_t valid_vocab,
    at::Tensor& pack_out) {
  TORCH_CHECK(low.is_cuda() && w_fp8.is_cuda() && w_scale.is_cuda() &&
                  local_base.is_cuda() && cta_scratch.is_cuda() &&
                  done_cnt.is_cuda() && pack_out.is_cuda(),
              "dfly_out_proj_add_top8_ptpc_bf16 requires CUDA tensors");
  const auto dev = low.device();
  TORCH_CHECK(w_fp8.device() == dev && w_scale.device() == dev &&
                  local_base.device() == dev && cta_scratch.device() == dev &&
                  done_cnt.device() == dev && pack_out.device() == dev,
              "dfly_out_proj_add_top8_ptpc_bf16 requires all tensors on the same CUDA device");
  TORCH_CHECK(low.dim() == 2 && low.size(1) == 128 && low.stride(1) == 1 &&
                  low.scalar_type() == at::kBFloat16,
              "dfly_out_proj_add_top8_ptpc_bf16 expects BF16 low [B, 128]");
  TORCH_CHECK(w_fp8.is_contiguous() && w_fp8.dim() == 2 && w_fp8.size(1) == 128 &&
                  w_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(w_fp8.data_ptr()) & 15u) == 0u,
              "dfly_out_proj_add_top8_ptpc_bf16 expects 16B-aligned FP8 w_fp8 [V_local, 128]");
  const int64_t batch = low.size(0);
  if (batch <= 0) {
    return;
  }
  TORCH_CHECK(batch <= 64, "dfly_out_proj_add_top8_ptpc_bf16 supports decode batch <= 64");
  const int64_t local_vocab = w_fp8.size(0);
  TORCH_CHECK(w_scale.is_contiguous() && w_scale.numel() == local_vocab &&
                  w_scale.scalar_type() == at::kFloat,
              "dfly_out_proj_add_top8_ptpc_bf16 expects contiguous FP32 w_scale [V_local]");
  TORCH_CHECK(local_base.dim() == 2 && local_base.size(0) == batch &&
                  local_base.size(1) >= valid_vocab && local_base.stride(1) == 1 &&
                  local_base.scalar_type() == at::kBFloat16,
              "dfly_out_proj_add_top8_ptpc_bf16 expects BF16 local_base [B, V_local]");
  const int64_t tiles_b16 = (batch + 15) / 16;
  const int64_t req_cnt = (batch == 1) ? 1 : tiles_b16;
  TORCH_CHECK(cta_scratch.is_contiguous() && cta_scratch.scalar_type() == at::kFloat &&
                  cta_scratch.numel() >= batch * kDflyOutProjGridV * 16 &&
                  (reinterpret_cast<uintptr_t>(cta_scratch.data_ptr()) & 15u) == 0u &&
                  done_cnt.is_contiguous() && done_cnt.scalar_type() == at::kInt &&
                  done_cnt.numel() >= req_cnt,
              "dfly_out_proj_add_top8_ptpc_bf16 invalid cta_scratch/done_cnt");
  TORCH_CHECK(pack_out.is_contiguous() && pack_out.dim() == 2 &&
                  pack_out.size(0) == batch && pack_out.size(1) == 16 &&
                  pack_out.scalar_type() == at::kFloat &&
                  (reinterpret_cast<uintptr_t>(pack_out.data_ptr()) & 15u) == 0u,
              "dfly_out_proj_add_top8_ptpc_bf16 expects 16B-aligned FP32 pack_out [B, 16]");

  const void* slot_sc_ptr = nullptr;
  int32_t slot_sc_mode = 0;
  if (slot_scale.has_value() && slot_scale->defined()) {
    TORCH_CHECK(slot_scale->is_cuda() && slot_scale->device() == dev &&
                    slot_scale->is_contiguous() &&
                    step >= 0 && step < slot_scale->numel(),
                "dfly_out_proj_add_top8_ptpc_bf16 invalid slot_scale/step");
    if (slot_scale->scalar_type() == at::kBFloat16) {
      slot_sc_mode = 1;
    } else if (slot_scale->scalar_type() == at::kFloat) {
      slot_sc_mode = 2;
    } else {
      TORCH_CHECK(false, "dfly_out_proj_add_top8_ptpc_bf16 expects BF16 or FP32 slot_scale");
    }
    slot_sc_ptr = slot_scale->data_ptr();
  }

  const __nv_bfloat16* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->device() == dev && bias->is_contiguous() &&
                    bias->numel() == local_vocab && bias->scalar_type() == at::kBFloat16,
                "dfly_out_proj_add_top8_ptpc_bf16 expects contiguous BF16 bias [V_local]");
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
  }

  const int32_t* alive_ptr = nullptr;
  if (alive_flag.has_value() && alive_flag->defined()) {
    TORCH_CHECK(alive_flag->is_cuda() && alive_flag->device() == dev &&
                    alive_flag->is_contiguous() &&
                    alive_flag->numel() >= 1 && alive_flag->scalar_type() == at::kInt,
                "dfly_out_proj_add_top8_ptpc_bf16 expects int32 alive_flag [>=1]");
    alive_ptr = alive_flag->data_ptr<int32_t>();
  }

  const int32_t eff_valid =
      static_cast<int32_t>(std::max<int64_t>(0, std::min<int64_t>(local_vocab, valid_vocab)));
  TORCH_CHECK(vocab_start >= 0 && vocab_start + static_cast<int64_t>(eff_valid) < 0x7fffffffLL,
              "dfly_out_proj_add_top8_ptpc_bf16 vocab_start + valid_vocab overflow");
  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (batch == 1) {
    const dim3 grid(static_cast<unsigned int>(kDflyOutProjGridV), 1u);
    dfly_out_proj_add_top8_ptpc_k128_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(low.data_ptr()),
        slot_sc_ptr,
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        w_scale.data_ptr<float>(),
        bias_ptr,
        reinterpret_cast<const __nv_bfloat16*>(local_base.data_ptr()),
        alive_ptr,
        reinterpret_cast<float4*>(cta_scratch.data_ptr<float>()),
        reinterpret_cast<uint32_t*>(done_cnt.data_ptr<int32_t>()),
        pack_out.data_ptr<float>(),
        low.stride(0),
        local_base.stride(0),
        static_cast<int32_t>(step),
        slot_sc_mode,
        static_cast<int32_t>(vocab_start),
        eff_valid);
  } else {
    const dim3 grid(
        static_cast<unsigned int>(kDflyOutProjGridV),
        static_cast<unsigned int>(tiles_b16));
    dfly_out_proj_add_top8_tc_ptpc_k128_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(low.data_ptr()),
        slot_sc_ptr,
        static_cast<const uint8_t*>(w_fp8.data_ptr()),
        w_scale.data_ptr<float>(),
        bias_ptr,
        reinterpret_cast<const __nv_bfloat16*>(local_base.data_ptr()),
        alive_ptr,
        reinterpret_cast<float4*>(cta_scratch.data_ptr<float>()),
        reinterpret_cast<uint32_t*>(done_cnt.data_ptr<int32_t>()),
        pack_out.data_ptr<float>(),
        low.stride(0),
        local_base.stride(0),
        static_cast<int32_t>(batch),
        static_cast<int32_t>(step),
        slot_sc_mode,
        static_cast<int32_t>(vocab_start),
        eff_valid);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void set_stream_l2_persisting_hy41(int64_t base_ptr, int64_t num_bytes) {
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
      cap_status != cudaStreamCaptureStatusNone) {
    return;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    return;
  }
  int max_persist = 0;
  if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess ||
      max_persist <= 0) {
    return;
  }
  constexpr size_t kCapBytes = 8ULL * 1024ULL * 1024ULL;  // 8 MiB <= 12 MiB GB10 safe slice
  const size_t reserve_bytes =
      std::min<size_t>(kCapBytes, static_cast<size_t>(max_persist));
  if (num_bytes <= 0 || base_ptr == 0) {
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.num_bytes = 0;
    (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    (void)cudaGetLastError();
    return;
  }
  size_t cur_limit = 0;
  if (cudaDeviceGetLimit(&cur_limit, cudaLimitPersistingL2CacheSize) == cudaSuccess &&
      cur_limit < reserve_bytes) {
    (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, reserve_bytes);
  }
  const size_t win_bytes =
      std::min<size_t>(reserve_bytes, static_cast<size_t>(num_bytes));
  cudaStreamAttrValue attr = {};
  attr.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(base_ptr));
  attr.accessPolicyWindow.num_bytes = win_bytes;
  attr.accessPolicyWindow.hitRatio = 1.0f;
  attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
  (void)cudaGetLastError();
}

// =============================================================================
// Wave 13: Zero-Duplication Direct-Humming SM121 BN=128 W4A4 & W4A8 Prefill MoE
//   - Consumes Humming W4A16 transformed weights in place (`0 B` duplication)
//   - `moe_prefill_w4a4_hy41` (`PROFILE=fast`): `m16n8k64.kind::mxf4nvf4.scale_vec::4X`
//     (391.1 TFLOP/s @ 1,989 MHz) + fused Gate/Up `clamped_swiglu` + NVFP4 epilogue
//   - `moe_prefill_w4a8_hy41` (`PROFILE=reference`): cooperative 8-warp FP4->FP8
//     unpack + `m16n8k32.kind::mxf8f6f4.scale_vec::1X` (195.5 TFLOP/s @ 1,989 MHz)
//     + fused Gate/Up `clamped_swiglu` + 32-elem MXFP8 epilogue
// =============================================================================

__device__ __forceinline__ void moe_pf_cp_async16_zfill(
    void* smem_ptr, const void* gmem_ptr, bool pred) {
  const uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_u32), "l"(gmem_ptr), "r"(src_bytes)
               : "memory");
}

__device__ __forceinline__ void moe_pf_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void moe_pf_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void moe_pf_st_global_cs_u4(uint4* ptr, uint4 val) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
               : "memory");
}

__device__ __forceinline__ uint2 moe_pf_ld_global_cs_u2(const uint2* ptr) {
  uint2 val;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
               : "=r"(val.x), "=r"(val.y)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ uint8_t moe_pf_encode_ue4m3(float x) {
  const uint16_t packed = static_cast<uint16_t>(
      __nv_cvt_float2_to_fp8x2(make_float2(fmaxf(x, 0.0f), 0.0f), __NV_SATFINITE, __NV_E4M3));
  return static_cast<uint8_t>(packed & 0x7Fu);
}

__device__ __forceinline__ uint32_t moe_pf_pack_f32x4_to_e4m3x4_hw(
    float x0, float x1, float x2, float x3) {
  const uint16_t lo = static_cast<uint16_t>(
      __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3));
  const uint16_t hi = static_cast<uint16_t>(
      __nv_cvt_float2_to_fp8x2(make_float2(x2, x3), __NV_SATFINITE, __NV_E4M3));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t moe_pf_unpack_e2m1x4_to_e4m3x4_hw(
    uint32_t nib4, __half2 rel_h2) {
  const __half2_raw hr01 = __nv_cvt_fp4x2_to_halfraw2(
      static_cast<__nv_fp4x2_storage_t>(nib4 & 0xFFu), __NV_E2M1);
  const __half2_raw hr23 = __nv_cvt_fp4x2_to_halfraw2(
      static_cast<__nv_fp4x2_storage_t>((nib4 >> 8) & 0xFFu), __NV_E2M1);
  const __half2 p01 = __hmul2(*reinterpret_cast<const __half2*>(&hr01), rel_h2);
  const __half2 p23 = __hmul2(*reinterpret_cast<const __half2*>(&hr23), rel_h2);
  const uint16_t fp8_lo = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(
      *reinterpret_cast<const __half2_raw*>(&p01), __NV_SATFINITE, __NV_E4M3));
  const uint16_t fp8_hi = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(
      *reinterpret_cast<const __half2_raw*>(&p23), __NV_SATFINITE, __NV_E4M3));
  return static_cast<uint32_t>(fp8_lo) | (static_cast<uint32_t>(fp8_hi) << 16);
}

__device__ __forceinline__ uint8_t moe_pf_encode_e2m1x2_hw(float x_lo, float x_hi) {
  return static_cast<uint8_t>(
      __nv_cvt_float2_to_fp4x2(make_float2(x_lo, x_hi), __NV_E2M1, cudaRoundNearest));
}

__device__ __forceinline__ float moe_pf_clamped_swiglu_f32(float g, float u, float limit) {
  const float eg = fminf(g, limit);
  const float eu = fminf(fmaxf(u, -limit), limit);
  return ((eg <= -88.0f) ? 0.0f : (eg / (1.0f + expf(-eg)))) * eu;
}

__device__ __forceinline__ uint8_t moe_pf_f32_max_to_ue8m0(float bmax) {
  if (!(bmax > 0.f)) {
    return 1u;
  }
  const uint32_t bits = __float_as_uint(bmax);
  const uint32_t exp_u = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  int32_t ue = static_cast<int32_t>(exp_u) - ((mant > 0x600000u) ? 7 : 8);
  if (ue < 1) ue = 1;
  if (ue > 254) ue = 254;
  return static_cast<uint8_t>(ue);
}

__device__ __forceinline__ uint2 moe_pf_pack_perm_nvfp4_hw(
    const float v[16], float inv_gs, uint8_t& sf_out) {
  float bmax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    bmax = fmaxf(bmax, fabsf(v[i]));
  }
  const uint8_t sfc = moe_pf_encode_ue4m3(bmax * inv_gs * (1.0f / 6.0f));
  sf_out = sfc;
  const float sfv = decode_ue4m3_f32(sfc);
  const float inv = (sfv > 0.f) ? (inv_gs / sfv) : 0.f;
  auto p8 = [&](int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7) -> uint32_t {
    const uint32_t b0 = moe_pf_encode_e2m1x2_hw(v[i0] * inv, v[i1] * inv);
    const uint32_t b1 = moe_pf_encode_e2m1x2_hw(v[i2] * inv, v[i3] * inv);
    const uint32_t b2 = moe_pf_encode_e2m1x2_hw(v[i4] * inv, v[i5] * inv);
    const uint32_t b3 = moe_pf_encode_e2m1x2_hw(v[i6] * inv, v[i7] * inv);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  };
  return make_uint2(p8(0, 1, 8, 9, 2, 3, 10, 11), p8(4, 5, 12, 13, 6, 7, 14, 15));
}

__global__ void __launch_bounds__(96, 8) nvfp4_perm_quant_k1536_hw_hy41_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint2* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    float* __restrict__ out_gs,
    int64_t x_s0) {
  __shared__ float smMax[3];
  const int64_t row = blockIdx.x;
  const int tx = threadIdx.x;
  const __nv_bfloat162* src2 =
      reinterpret_cast<const __nv_bfloat162*>(x + row * x_s0 + tx * 16);
  float v[16], lmax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 f2 = __bfloat1622float2(src2[i]);
    v[2 * i] = f2.x;
    v[2 * i + 1] = f2.y;
    lmax = fmaxf(lmax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
  }
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, m));
  }
  if ((tx & 31) == 0) {
    smMax[tx >> 5] = lmax;
  }
  __syncthreads();
  const float rmax = fmaxf(smMax[0], fmaxf(smMax[1], smMax[2]));
  const float gs = fmaxf(rmax * (1.0f / (6.0f * 448.0f)), 1e-12f);
  if (tx == 0) {
    out_gs[row] = gs;
  }
  uint8_t sf = 0u;
  out_fp4[row * 96 + tx] = moe_pf_pack_perm_nvfp4_hw(v, 1.0f / gs, sf);
  out_sf[row * 96 + tx] = sf;
}

__global__ void __launch_bounds__(96, 8) mxfp8_32_perm_quant_k1536_hw_hy41_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint4* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sfa32,
    int64_t x_s0) {
  const int64_t row = blockIdx.x;
  const int tx = threadIdx.x;
  const __nv_bfloat162* src2 =
      reinterpret_cast<const __nv_bfloat162*>(x + row * x_s0 + tx * 16);
  float v[16], bmax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 f2 = __bfloat1622float2(src2[i]);
    v[2 * i] = f2.x;
    v[2 * i + 1] = f2.y;
    bmax = fmaxf(bmax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
  }
  bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
  const uint8_t ue = moe_pf_f32_max_to_ue8m0(bmax);
  if ((tx & 1) == 0) {
    out_sfa32[row * 48 + (tx >> 1)] = ue;
  }
  const float inv = __uint_as_float((254u - static_cast<uint32_t>(ue)) << 23);
  out_fp8[row * 96 + tx] = make_uint4(
      moe_pf_pack_f32x4_to_e4m3x4_hw(v[0] * inv, v[1] * inv, v[8] * inv, v[9] * inv),
      moe_pf_pack_f32x4_to_e4m3x4_hw(v[2] * inv, v[3] * inv, v[10] * inv, v[11] * inv),
      moe_pf_pack_f32x4_to_e4m3x4_hw(v[4] * inv, v[5] * inv, v[12] * inv, v[13] * inv),
      moe_pf_pack_f32x4_to_e4m3x4_hw(v[6] * inv, v[7] * inv, v[14] * inv, v[15] * inv));
}

__device__ __forceinline__ void moe_pf_st_global_cs_bf162(
    __nv_bfloat16* addr,
    __nv_bfloat162 val) {
  const uint32_t bits = static_cast<uint32_t>(__bfloat16_as_ushort(val.x)) |
                        (static_cast<uint32_t>(__bfloat16_as_ushort(val.y)) << 16);
  asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(addr), "r"(bits) : "memory");
}

__device__ __forceinline__ uint4 moe_pf_ld_global_cs_u4(const uint4* addr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(addr)
               : "memory");
  return v;
}

template <int K_DIM, bool FUSED_W13_SWIGLU>
__global__ void __launch_bounds__(256, 2) moe_w4a4_bn128_hy41_kernel(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ A_sf,
    const float* __restrict__ A_gs,
    const uint4* __restrict__ B_hum,
    const uint8_t* __restrict__ B_sf_hum,
    const float* __restrict__ B_gs,
    int32_t b_gs_stride,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ meta,
    __nv_bfloat16* __restrict__ Out_bf16,
    uint64_t* __restrict__ Out_a2_fp4,
    uint8_t* __restrict__ Out_a2_sf,
    float* __restrict__ Out_a2_gs,
    float swiglu_limit,
    uint4* __restrict__ Out_w2_fp8_u4 = nullptr,
    __nv_bfloat16* __restrict__ Out_w2_scale_bf16 = nullptr) {
  static_assert((K_DIM % 256) == 0, "moe_w4a4_bn128_hy41_kernel requires K_DIM % 256 == 0");
  const uint32_t linear_bid = blockIdx.x;
  const int bt = static_cast<int>(linear_bid / 12u);
  if (bt >= meta[1]) return;
  const int bx = static_cast<int>(linear_bid - static_cast<uint32_t>(bt) * 12u);
  const int nb0 = FUSED_W13_SWIGLU ? bx : (2 * bx);
  const int nb1 = FUSED_W13_SWIGLU ? (bx + 12) : (2 * bx + 1);
  const int exp_id = tile_exp[bt];
  const int m_off = tile_moff[bt];

  const int tx = threadIdx.x;
  const int wid = tx >> 5;
  const int lane = tx & 31;
  const int wm = wid >> 2;
  const int wn = wid & 3;
  const int gid = lane >> 2;
  const int tid = lane & 3;

  constexpr int G_TOT = K_DIM / 16;
  constexpr int K_STEPS = K_DIM / 64;
  constexpr int A_ROW_BYTES = K_DIM / 2;
  constexpr int A_SF_COLS = K_DIM / 16;
  constexpr bool IS_W2 = !FUSED_W13_SWIGLU;

  __shared__ __align__(16) uint8_t smA[3][64][32];
  __shared__ __align__(16) uint32_t smSFA_all[64][K_STEPS];
  __shared__ __align__(16) uint4 smB[3][2][4][32];
  __shared__ __align__(16) uint64_t smSFB[3][2][4][8];
  __shared__ int32_t smTok[64];
  __shared__ float smRowScale[64];

  const float lim = (swiglu_limit > 0.f) ? swiglu_limit : 10.0f;
  if (tx < 64) {
    const int32_t tok = sorted_tok[m_off + tx];
    smTok[tx] = tok;
    float rsc = 0.f;
    if (IS_W2) {
      rsc = (tok >= 0) ? (A_gs[m_off + tx] * sorted_w[m_off + tx]) : 0.f;
    } else {
      rsc = (tok >= 0) ? A_gs[tok] : 0.f;
    }
    smRowScale[tx] = rsc;
    if (FUSED_W13_SWIGLU && bx == 0) {
      Out_a2_gs[m_off + tx] = (lim * lim) * (1.0f / (6.0f * 448.0f));
    }
  }
  __syncthreads();

  const float b_gs0 = B_gs[exp_id * b_gs_stride];
  const float b_gs1 =
      (FUSED_W13_SWIGLU && b_gs_stride > 1) ? B_gs[exp_id * b_gs_stride + (b_gs_stride >> 1)] : b_gs0;
  const uint4* B_exp = B_hum + static_cast<int64_t>(exp_id) * (G_TOT * 24 * 32);
  const uint8_t* Bs_exp = B_sf_hum + static_cast<int64_t>(exp_id) * (G_TOT * 24 * 64);

  auto issue_stage = [&](int stg, int ko) {
    if (tx < 128) {
      const int a_r = tx >> 1;
      const int a_half = tx & 1;
      const int32_t tok = smTok[a_r];
      const int64_t a_row_idx = IS_W2 ? static_cast<int64_t>(m_off + a_r) : static_cast<int64_t>(tok);
      const bool a_pred = (tok >= 0);
      moe_pf_cp_async16_zfill(
          &smA[stg][a_r][a_half * 16],
          A_fp4 + (a_pred ? a_row_idx : 0) * A_ROW_BYTES + ko * 32 + a_half * 16,
          a_pred);
    }
    const int half_b = wid >> 2;
    const int grp_b = wid & 3;
    const int nb_cur = half_b ? nb1 : nb0;
    moe_pf_cp_async16_zfill(
        &smB[stg][half_b][grp_b][lane],
        B_exp + static_cast<int64_t>(4 * ko + grp_b) * (24 * 32) + nb_cur * 32 + lane,
        true);

    if (tx >= 128 && tx < 160) {
      const int t32 = tx - 128;
      const int hb = t32 >> 4;
      const int sg = (t32 >> 2) & 3;
      const int sp = t32 & 3;
      const int nbc = hb ? nb1 : nb0;
      moe_pf_cp_async16_zfill(
          reinterpret_cast<uint8_t*>(&smSFB[stg][hb][sg][0]) + sp * 16,
          Bs_exp + static_cast<int64_t>(4 * ko + sg) * (24 * 64) + nbc * 64 + sp * 16,
          true);
    }
    moe_pf_cp_async_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.f;

  // Coalesced 16B cp.async preload of all K_STEPS activation scales once per tile
  // (folded into stage-0 cp.async commit group: 0 inner-loop synchronous global loads).
  {
    constexpr int SFA_VECS_PER_ROW = K_STEPS / 4;
#pragma unroll
    for (int idx = tx; idx < 64 * SFA_VECS_PER_ROW; idx += 256) {
      const int sr = idx / SFA_VECS_PER_ROW;
      const int sv = idx % SFA_VECS_PER_ROW;
      const int32_t stok = smTok[sr];
      const bool s_pred = (stok >= 0);
      const int64_t s_row_idx =
          IS_W2 ? static_cast<int64_t>(m_off + sr) : static_cast<int64_t>(s_pred ? stok : 0);
      moe_pf_cp_async16_zfill(
          reinterpret_cast<uint8_t*>(&smSFA_all[sr][0]) + sv * 16,
          A_sf + s_row_idx * A_SF_COLS + sv * 16,
          s_pred);
    }
  }
  issue_stage(0, 0);
  if (K_STEPS > 1) issue_stage(1, 1);

  auto shfl_pack_b = [&](uint32_t uA, uint32_t uB) -> uint32_t {
    const uint32_t packed_ab = (uA & 0xFFFFu) | ((uB & 0xFFFFu) << 16);
    const int src_t0 = (tid & 1) << 1;
    const uint32_t p0 = __shfl_sync(0xffffffffu, packed_ab, (gid << 2) | src_t0);
    const uint32_t p1 = __shfl_sync(0xffffffffu, packed_ab, (gid << 2) | (src_t0 + 1));
    const uint32_t lo = (tid < 2) ? (p0 & 0xFFFFu) : (p0 >> 16);
    const uint32_t hi = (tid < 2) ? (p1 & 0xFFFFu) : (p1 >> 16);
    return lo | (hi << 16);
  };

  for (int ko = 0; ko < K_STEPS; ++ko) {
    const int cur = ko % 3;
    // Z5 1-barrier 3-stage pipeline: wait for stage `cur` -> single CTA barrier
    // (fences both stage `cur` arrival and prior iteration's reads of `(ko + 2) % 3`) -> prefetch `ko + 2`.
    if (ko + 1 < K_STEPS) moe_pf_cp_async_wait<1>();
    else moe_pf_cp_async_wait<0>();
    __syncthreads();
    if (ko + 2 < K_STEPS) issue_stage((ko + 2) % 3, ko + 2);

    uint32_t a_frag[2][4], sfa_frag[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 32 * wm + 16 * mi + gid;
      const int r1 = r0 + 8;
      a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][tid * 4]);
      a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][tid * 4]);
      a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][16 + tid * 4]);
      a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][16 + tid * 4]);
      sfa_frag[mi] = smSFA_all[(tid == 1) ? r1 : r0][ko];
    }

    if constexpr (FUSED_W13_SWIGLU) {
#pragma unroll
      for (int gu = 0; gu < 2; ++gu) {
        const uint32_t wg0 = reinterpret_cast<const uint32_t*>(&smB[cur][gu][0][lane])[wn];
        const uint32_t wg1 = reinterpret_cast<const uint32_t*>(&smB[cur][gu][1][lane])[wn];
        const uint32_t wg2 = reinterpret_cast<const uint32_t*>(&smB[cur][gu][2][lane])[wn];
        const uint32_t wg3 = reinterpret_cast<const uint32_t*>(&smB[cur][gu][3][lane])[wn];
        const uint16_t sb0 = reinterpret_cast<const uint16_t*>(&smSFB[cur][gu][0][gid])[wn];
        const uint16_t sb1 = reinterpret_cast<const uint16_t*>(&smSFB[cur][gu][1][gid])[wn];
        const uint16_t sb2 = reinterpret_cast<const uint16_t*>(&smSFB[cur][gu][2][gid])[wn];
        const uint16_t sb3 = reinterpret_cast<const uint16_t*>(&smSFB[cur][gu][3][gid])[wn];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int ni = 2 * gu + h;
          const int shift = h * 16;
          const uint32_t b0 = shfl_pack_b(wg0 >> shift, wg1 >> shift);
          const uint32_t b1 = shfl_pack_b(wg2 >> shift, wg3 >> shift);
          const int sb_sh = h * 8;
          const uint32_t sfb = ((sb0 >> sb_sh) & 0xFFu) |
                               (((sb1 >> sb_sh) & 0xFFu) << 8) |
                               (((sb2 >> sb_sh) & 0xFFu) << 16) |
                               (((sb3 >> sb_sh) & 0xFFu) << 24);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                  "r"(b0), "r"(b1), "r"(sfa_frag[mi]), "r"(sfb));
          }
        }
      }
    } else {
      const int hb = wn >> 1;
      const int wloc = wn & 1;
      const uint2 w_g0 = reinterpret_cast<const uint2*>(&smB[cur][hb][0][lane])[wloc];
      const uint2 w_g1 = reinterpret_cast<const uint2*>(&smB[cur][hb][1][lane])[wloc];
      const uint2 w_g2 = reinterpret_cast<const uint2*>(&smB[cur][hb][2][lane])[wloc];
      const uint2 w_g3 = reinterpret_cast<const uint2*>(&smB[cur][hb][3][lane])[wloc];
      const uint32_t sb_g0 = reinterpret_cast<const uint32_t*>(&smSFB[cur][hb][0][gid])[wloc];
      const uint32_t sb_g1 = reinterpret_cast<const uint32_t*>(&smSFB[cur][hb][1][gid])[wloc];
      const uint32_t sb_g2 = reinterpret_cast<const uint32_t*>(&smSFB[cur][hb][2][gid])[wloc];
      const uint32_t sb_g3 = reinterpret_cast<const uint32_t*>(&smSFB[cur][hb][3][gid])[wloc];
#pragma unroll
      for (int j_loc = 0; j_loc < 2; ++j_loc) {
        const uint32_t wg0 = (j_loc == 0) ? w_g0.x : w_g0.y;
        const uint32_t wg1 = (j_loc == 0) ? w_g1.x : w_g1.y;
        const uint32_t wg2 = (j_loc == 0) ? w_g2.x : w_g2.y;
        const uint32_t wg3 = (j_loc == 0) ? w_g3.x : w_g3.y;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int ni = 2 * j_loc + h;
          const int shift = h * 16;
          const uint32_t b0 = shfl_pack_b(wg0 >> shift, wg1 >> shift);
          const uint32_t b1 = shfl_pack_b(wg2 >> shift, wg3 >> shift);
          const int sb_byte = ni * 8;
          const uint32_t sfb = ((sb_g0 >> sb_byte) & 0xFFu) |
                               (((sb_g1 >> sb_byte) & 0xFFu) << 8) |
                               (((sb_g2 >> sb_byte) & 0xFFu) << 16) |
                               (((sb_g3 >> sb_byte) & 0xFFu) << 24);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                  "r"(b0), "r"(b1), "r"(sfa_frag[mi]), "r"(sfb));
          }
        }
      }
    }
  }

  if constexpr (FUSED_W13_SWIGLU) {
    const float inv_gs_a2 = (6.0f * 448.0f) / (lim * lim);
    const int g16_idx = bx * 4 + wn;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 32 * wm + 16 * mi + gid;
      const int r1 = r0 + 8;
      const float sc0_g = smRowScale[r0] * b_gs0, sc0_u = smRowScale[r0] * b_gs1;
      const float sc1_g = smRowScale[r1] * b_gs0, sc1_u = smRowScale[r1] * b_gs1;
      const float s0_0 = moe_pf_clamped_swiglu_f32(acc[mi][0][0] * sc0_g, acc[mi][2][0] * sc0_u, lim);
      const float s0_1 = moe_pf_clamped_swiglu_f32(acc[mi][0][1] * sc0_g, acc[mi][2][1] * sc0_u, lim);
      const float s0_8 = moe_pf_clamped_swiglu_f32(acc[mi][1][0] * sc0_g, acc[mi][3][0] * sc0_u, lim);
      const float s0_9 = moe_pf_clamped_swiglu_f32(acc[mi][1][1] * sc0_g, acc[mi][3][1] * sc0_u, lim);

      const float s1_0 = moe_pf_clamped_swiglu_f32(acc[mi][0][2] * sc1_g, acc[mi][2][2] * sc1_u, lim);
      const float s1_1 = moe_pf_clamped_swiglu_f32(acc[mi][0][3] * sc1_g, acc[mi][2][3] * sc1_u, lim);
      const float s1_8 = moe_pf_clamped_swiglu_f32(acc[mi][1][2] * sc1_g, acc[mi][3][2] * sc1_u, lim);
      const float s1_9 = moe_pf_clamped_swiglu_f32(acc[mi][1][3] * sc1_g, acc[mi][3][3] * sc1_u, lim);

      auto emit_row = [&](int r_row, float v0, float v1, float v8, float v9) {
        float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v8), fabsf(v9)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        const uint8_t sfc = moe_pf_encode_ue4m3(bmax * (inv_gs_a2 * (1.0f / 6.0f)));
        const float sfv = decode_ue4m3_f32(sfc);
        const float inv = (sfv > 0.f) ? (inv_gs_a2 / sfv) : 0.f;
        const uint16_t my16 = static_cast<uint16_t>(moe_pf_encode_e2m1x2_hw(v0 * inv, v1 * inv)) |
                              (static_cast<uint16_t>(moe_pf_encode_e2m1x2_hw(v8 * inv, v9 * inv)) << 8);
        const uint32_t p01 = static_cast<uint32_t>(my16) |
                             (static_cast<uint32_t>(__shfl_down_sync(0xffffffffu, my16, 1)) << 16);
        const uint32_t p23 = __shfl_down_sync(0xffffffffu, p01, 2);
        if (tid == 0) {
          const int64_t idx = static_cast<int64_t>(m_off + r_row) * 48 + g16_idx;
          Out_a2_fp4[idx] = static_cast<uint64_t>(p01) | (static_cast<uint64_t>(p23) << 32);
          Out_a2_sf[idx] = sfc;
        }
      };
      emit_row(r0, s0_0, s0_1, s0_8, s0_9);
      emit_row(r1, s1_0, s1_1, s1_8, s1_9);
    }
  } else if (Out_w2_fp8_u4 != nullptr) {
    const int blk32 = 4 * bx + wn;
    const int base_lane = gid << 2;
    auto emit_fp8_row32 = [&](int r_row,
                              float sc,
                              float c00,
                              float c01,
                              float c10,
                              float c11,
                              float c20,
                              float c21,
                              float c30,
                              float c31) {
      const float v00 = c00 * sc, v01 = c01 * sc;
      const float v10 = c10 * sc, v11 = c11 * sc;
      const float v20 = c20 * sc, v21 = c21 * sc;
      const float v30 = c30 * sc, v31 = c31 * sc;
      float bmax = max_abs8_f32(v00, v01, v10, v11, v20, v21, v30, v31);
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
      const __nv_bfloat16 sc_bf16 =
          __float2bfloat16_rn(isfinite(bmax) ? fmaxf(bmax * (1.0f / 448.0f), 1e-12f) : 1.0f);
      const float inv_s = 1.0f / __bfloat162float(sc_bf16);
      auto pack2 = [&](float x, float y) -> uint16_t {
        return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
            make_float2(x * inv_s, y * inv_s), __NV_SATFINITE, __NV_E4M3));
      };
      const uint32_t n02 =
          static_cast<uint32_t>(pack2(v00, v01)) | (static_cast<uint32_t>(pack2(v20, v21)) << 16);
      const uint32_t a0 = __shfl_sync(0xffffffffu, n02, base_lane + 0);
      const uint32_t a1 = __shfl_sync(0xffffffffu, n02, base_lane + 1);
      const uint32_t a2 = __shfl_sync(0xffffffffu, n02, base_lane + 2);
      const uint32_t a3 = __shfl_sync(0xffffffffu, n02, base_lane + 3);
      const uint32_t w0 = (tid == 0) ? ((a0 & 0xFFFFu) | ((a1 & 0xFFFFu) << 16))
                                     : ((a0 >> 16) | (a1 & 0xFFFF0000u));
      const uint32_t w1 = (tid == 0) ? ((a2 & 0xFFFFu) | ((a3 & 0xFFFFu) << 16))
                                     : ((a2 >> 16) | (a3 & 0xFFFF0000u));
      const uint32_t n13 =
          static_cast<uint32_t>(pack2(v10, v11)) | (static_cast<uint32_t>(pack2(v30, v31)) << 16);
      const uint32_t b0 = __shfl_sync(0xffffffffu, n13, base_lane + 0);
      const uint32_t b1 = __shfl_sync(0xffffffffu, n13, base_lane + 1);
      const uint32_t b2 = __shfl_sync(0xffffffffu, n13, base_lane + 2);
      const uint32_t b3 = __shfl_sync(0xffffffffu, n13, base_lane + 3);
      const uint32_t w2 = (tid == 0) ? ((b0 & 0xFFFFu) | ((b1 & 0xFFFFu) << 16))
                                     : ((b0 >> 16) | (b1 & 0xFFFF0000u));
      const uint32_t w3 = (tid == 0) ? ((b2 & 0xFFFFu) | ((b3 & 0xFFFFu) << 16))
                                     : ((b2 >> 16) | (b3 & 0xFFFF0000u));
      const int64_t row_idx = static_cast<int64_t>(m_off + r_row);
      if (tid == 0) {
        moe_pf_st_global_cs_u4(&Out_w2_fp8_u4[row_idx * 96 + 2 * blk32], make_uint4(w0, w1, w2, w3));
        Out_w2_scale_bf16[row_idx * 48 + blk32] = sc_bf16;
      } else if (tid == 1) {
        moe_pf_st_global_cs_u4(
            &Out_w2_fp8_u4[row_idx * 96 + 2 * blk32 + 1], make_uint4(w0, w1, w2, w3));
      }
    };
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 32 * wm + 16 * mi + gid;
      const int r1 = r0 + 8;
      const float sc0 = smRowScale[r0] * b_gs0;
      const float sc1 = smRowScale[r1] * b_gs0;
      emit_fp8_row32(
          r0, sc0,
          acc[mi][0][0], acc[mi][0][1], acc[mi][1][0], acc[mi][1][1],
          acc[mi][2][0], acc[mi][2][1], acc[mi][3][0], acc[mi][3][1]);
      emit_fp8_row32(
          r1, sc1,
          acc[mi][0][2], acc[mi][0][3], acc[mi][1][2], acc[mi][1][3],
          acc[mi][2][2], acc[mi][2][3], acc[mi][3][2], acc[mi][3][3]);
    }
  } else {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 32 * wm + 16 * mi + gid;
      const int r1 = r0 + 8;
      const float sc0 = smRowScale[r0] * b_gs0;
      const float sc1 = smRowScale[r1] * b_gs0;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col = 128 * bx + 32 * wn + 8 * ni + 2 * tid;
        moe_pf_st_global_cs_bf162(
            Out_bf16 + static_cast<int64_t>(m_off + r0) * 1536 + col,
            __floats2bfloat162_rn(acc[mi][ni][0] * sc0, acc[mi][ni][1] * sc0));
        moe_pf_st_global_cs_bf162(
            Out_bf16 + static_cast<int64_t>(m_off + r1) * 1536 + col,
            __floats2bfloat162_rn(acc[mi][ni][2] * sc1, acc[mi][ni][3] * sc1));
      }
    }
  }
}

template <int K_DIM, bool FUSED_W13_SWIGLU>
__global__ void __launch_bounds__(256, 2) moe_w4a8_mxf8_1x_bn128_hy41_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_sfa32,
    const uint4* __restrict__ B_hum,
    const uint8_t* __restrict__ B_sf_hum,
    const float* __restrict__ B_gs,
    int32_t b_gs_stride,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ meta,
    __nv_bfloat16* __restrict__ Out_bf16,
    uint4* __restrict__ Out_a2_fp8,
    uint8_t* __restrict__ Out_a2_sfa32,
    float swiglu_limit,
    uint4* __restrict__ Out_w2_fp8_u4 = nullptr,
    __nv_bfloat16* __restrict__ Out_w2_scale_bf16 = nullptr) {
  static_assert(K_DIM == 768 || K_DIM == 1536,
                "moe_w4a8_mxf8_1x_bn128_hy41_kernel requires K_DIM in {768, 1536}");
  const uint32_t linear_bid = blockIdx.x;
  const int bt = static_cast<int>(linear_bid / 12u);
  if (bt >= meta[1]) return;
  const int bx = static_cast<int>(linear_bid - static_cast<uint32_t>(bt) * 12u);
  const int nb0 = FUSED_W13_SWIGLU ? bx : (2 * bx);
  const int nb1 = FUSED_W13_SWIGLU ? (bx + 12) : (2 * bx + 1);
  const int exp_id = tile_exp[bt];
  const int m_off = tile_moff[bt];

  const int tx = threadIdx.x, wid = tx >> 5, lane = tx & 31;
  const int wm = wid >> 2, wn = wid & 3, gid = lane >> 2, tid = lane & 3;

  constexpr int G_TOT = K_DIM / 16;
  constexpr int SFA32_COLS = K_DIM / 32;
  constexpr int K_OUTER = K_DIM / 64;
  constexpr bool IS_W2 = !FUSED_W13_SWIGLU;

  __shared__ __align__(16) uint8_t smA[3][64][64];
  __shared__ __align__(16) uint16_t smSFA_all[64][K_OUTER];
  __shared__ __align__(16) uint4 smB[3][2][4][32];
  __shared__ __align__(16) uint64_t smSFB[3][2][4][8];
  __shared__ int32_t smTok[64];
  __shared__ float smW[64];

  const float lim = (swiglu_limit > 0.f) ? swiglu_limit : 10.0f;
  if (tx < 64) {
    const int32_t tok = sorted_tok[m_off + tx];
    smTok[tx] = tok;
    smW[tx] = (tok >= 0) ? (IS_W2 ? sorted_w[m_off + tx] : 1.0f) : 0.0f;
  }
  __syncthreads();

  const float b_gs0 = B_gs[exp_id * b_gs_stride];
  const float b_gs1 =
      (FUSED_W13_SWIGLU && b_gs_stride > 1) ? B_gs[exp_id * b_gs_stride + (b_gs_stride >> 1)] : b_gs0;
  const uint4* B_exp = B_hum + static_cast<int64_t>(exp_id) * (G_TOT * 24 * 32);
  const uint8_t* Bs_exp = B_sf_hum + static_cast<int64_t>(exp_id) * (G_TOT * 24 * 64);

  auto issue_stage = [&](int stg, int ko) {
    const int a_r = tx >> 2, a_q = tx & 3;
    const int32_t tok = smTok[a_r];
    const int64_t a_row_idx = IS_W2 ? static_cast<int64_t>(m_off + a_r) : static_cast<int64_t>(tok);
    const bool a_pred = (tok >= 0);
    moe_pf_cp_async16_zfill(
        &smA[stg][a_r][a_q * 16],
        A_fp8 + (a_pred ? a_row_idx : 0) * K_DIM + ko * 64 + a_q * 16,
        a_pred);

    const int half_b = wid >> 2, grp_b = wid & 3;
    const int nb_cur = half_b ? nb1 : nb0;
    moe_pf_cp_async16_zfill(
        &smB[stg][half_b][grp_b][lane],
        B_exp + static_cast<int64_t>(4 * ko + grp_b) * (24 * 32) + nb_cur * 32 + lane,
        true);

    if (tx < 32) {
      const int hb = tx >> 4, sg = (tx >> 2) & 3, sp = tx & 3;
      const int nbc = hb ? nb1 : nb0;
      moe_pf_cp_async16_zfill(
          reinterpret_cast<uint8_t*>(&smSFB[stg][hb][sg][0]) + sp * 16,
          Bs_exp + static_cast<int64_t>(4 * ko + sg) * (24 * 64) + nbc * 64 + sp * 16,
          true);
    }
    moe_pf_cp_async_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.f;

  // Coalesced 16B cp.async preload of all K_OUTER MXFP8 UE8M0 scale pairs once per tile.
  if constexpr (IS_W2) {
    // SFA32_COLS == 24 (not 16B-aligned per odd row), while m_off is 64-aligned
    // (m_off * 24 is 1536B-aligned) and rows [m_off .. m_off + 63] occupy 96 x 16B contiguously.
    if (tx < 96) {
      moe_pf_cp_async16_zfill(
          reinterpret_cast<uint8_t*>(&smSFA_all[0][0]) + tx * 16,
          A_sfa32 + static_cast<int64_t>(m_off) * 24 + tx * 16,
          true);
    }
  } else {
    // SFA32_COLS == 48 (3 x 16B per row, 16B-aligned for every row).
    if (tx < 192) {
      const int sr = tx / 3;
      const int sv = tx % 3;
      const int32_t stok = smTok[sr];
      const bool s_pred = (stok >= 0);
      moe_pf_cp_async16_zfill(
          reinterpret_cast<uint8_t*>(&smSFA_all[sr][0]) + sv * 16,
          A_sfa32 + static_cast<int64_t>(s_pred ? stok : 0) * 48 + sv * 16,
          s_pred);
    }
  }
  issue_stage(0, 0);
  if (K_OUTER > 1) issue_stage(1, 1);

  auto unpack_pair_1x = [&](uint32_t wg0_16,
                            uint32_t wg1_16,
                            uint8_t sb0_u8,
                            uint8_t sb1_u8,
                            uint2& b_out,
                            uint32_t& ue_out) {
    const uint32_t e0 = max(static_cast<uint32_t>((sb0_u8 & 0x7Fu) >> 3), 1u);
    const uint32_t e1 = max(static_cast<uint32_t>((sb1_u8 & 0x7Fu) >> 3), 1u);
    const uint32_t emax = (e0 > e1) ? e0 : e1;
    const float norm_inv = __uint_as_float((139u - emax) << 23);
    ue_out = 115u + emax;
    const float rel0 = decode_ue4m3_f32(sb0_u8) * norm_inv;
    const float rel1 = decode_ue4m3_f32(sb1_u8) * norm_inv;
    b_out = make_uint2(moe_pf_unpack_e2m1x4_to_e4m3x4_hw(wg0_16, __float2half2_rn(rel0)),
                       moe_pf_unpack_e2m1x4_to_e4m3x4_hw(wg1_16, __float2half2_rn(rel1)));
  };

  for (int ko = 0; ko < K_OUTER; ++ko) {
    const int cur = ko % 3;
    // Z5 1-barrier register-unpack pipeline: 3 -> 1 __syncthreads() per ko, -4.5 KiB SMEM/CTA, 0-ULP.
    if (ko + 1 < K_OUTER) moe_pf_cp_async_wait<1>();
    else moe_pf_cp_async_wait<0>();
    __syncthreads();
    if (ko + 2 < K_OUTER) issue_stage((ko + 2) % 3, ko + 2);

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int a_off = ks * 32;
      uint32_t a_frag[2][4], sfa_frag[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = 32 * wm + 16 * mi + gid;
        const int r1 = r0 + 8;
        a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][a_off + tid * 4]);
        a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][a_off + tid * 4]);
        a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][a_off + 16 + tid * 4]);
        a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][a_off + 16 + tid * 4]);
        const uint16_t sfa2 = smSFA_all[(tid & 1) ? r1 : r0][ko];
        const uint32_t sb8 = (ks == 0) ? (sfa2 & 0xFFu) : (sfa2 >> 8);
        sfa_frag[mi] = sb8 * 0x01010101u;
      }

      auto mma_1x = [&](int ni, uint2 bp, uint32_t sfb8) {
        const uint32_t sfb_rep = sfb8 * 0x01010101u;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
              "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
              : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
              : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                "r"(bp.x), "r"(bp.y), "r"(sfa_frag[mi]), "r"(sfb_rep));
        }
      };

      const int g0 = 2 * ks, g1 = 2 * ks + 1;
      uint2 bp;
      uint32_t u;
      if constexpr (FUSED_W13_SWIGLU) {
        const uint32_t wg0_a = reinterpret_cast<const uint32_t*>(&smB[cur][0][g0][lane])[wn];
        const uint32_t wg1_a = reinterpret_cast<const uint32_t*>(&smB[cur][0][g1][lane])[wn];
        const uint16_t sb0_a = reinterpret_cast<const uint16_t*>(&smSFB[cur][0][g0][gid])[wn];
        const uint16_t sb1_a = reinterpret_cast<const uint16_t*>(&smSFB[cur][0][g1][gid])[wn];
        unpack_pair_1x(wg0_a & 0xFFFFu, wg1_a & 0xFFFFu, static_cast<uint8_t>(sb0_a & 0xFFu), static_cast<uint8_t>(sb1_a & 0xFFu), bp, u);
        mma_1x(0, bp, u);
        unpack_pair_1x(wg0_a >> 16,     wg1_a >> 16,     static_cast<uint8_t>(sb0_a >> 8),    static_cast<uint8_t>(sb1_a >> 8),    bp, u);
        mma_1x(1, bp, u);

        const uint32_t wg0_b = reinterpret_cast<const uint32_t*>(&smB[cur][1][g0][lane])[wn];
        const uint32_t wg1_b = reinterpret_cast<const uint32_t*>(&smB[cur][1][g1][lane])[wn];
        const uint16_t sb0_b = reinterpret_cast<const uint16_t*>(&smSFB[cur][1][g0][gid])[wn];
        const uint16_t sb1_b = reinterpret_cast<const uint16_t*>(&smSFB[cur][1][g1][gid])[wn];
        unpack_pair_1x(wg0_b & 0xFFFFu, wg1_b & 0xFFFFu, static_cast<uint8_t>(sb0_b & 0xFFu), static_cast<uint8_t>(sb1_b & 0xFFu), bp, u);
        mma_1x(2, bp, u);
        unpack_pair_1x(wg0_b >> 16,     wg1_b >> 16,     static_cast<uint8_t>(sb0_b >> 8),    static_cast<uint8_t>(sb1_b >> 8),    bp, u);
        mma_1x(3, bp, u);
      } else {
        const int hb = wn >> 1, wloc = wn & 1;
        const uint2 w_g0 = reinterpret_cast<const uint2*>(&smB[cur][hb][g0][lane])[wloc];
        const uint2 w_g1 = reinterpret_cast<const uint2*>(&smB[cur][hb][g1][lane])[wloc];
        const uint32_t sb_g0 = reinterpret_cast<const uint32_t*>(&smSFB[cur][hb][g0][gid])[wloc];
        const uint32_t sb_g1 = reinterpret_cast<const uint32_t*>(&smSFB[cur][hb][g1][gid])[wloc];
        unpack_pair_1x(w_g0.x & 0xFFFFu, w_g1.x & 0xFFFFu, static_cast<uint8_t>(sb_g0 & 0xFFu),         static_cast<uint8_t>(sb_g1 & 0xFFu),         bp, u);
        mma_1x(0, bp, u);
        unpack_pair_1x(w_g0.x >> 16,     w_g1.x >> 16,     static_cast<uint8_t>((sb_g0 >> 8) & 0xFFu),  static_cast<uint8_t>((sb_g1 >> 8) & 0xFFu),  bp, u);
        mma_1x(1, bp, u);
        unpack_pair_1x(w_g0.y & 0xFFFFu, w_g1.y & 0xFFFFu, static_cast<uint8_t>((sb_g0 >> 16) & 0xFFu), static_cast<uint8_t>((sb_g1 >> 16) & 0xFFu), bp, u);
        mma_1x(2, bp, u);
        unpack_pair_1x(w_g0.y >> 16,     w_g1.y >> 16,     static_cast<uint8_t>(sb_g0 >> 24),           static_cast<uint8_t>(sb_g1 >> 24),           bp, u);
        mma_1x(3, bp, u);
      }
    }
  }

  if constexpr (FUSED_W13_SWIGLU) {
    __shared__ float smSubMax[64][4];
    const int g16_idx = bx * 4 + wn;
    float s_vals[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 32 * wm + 16 * mi + gid;
      const int r1 = r0 + 8;
      const float m0 = smW[r0], m1 = smW[r1];
      s_vals[mi][0][0] = m0 * moe_pf_clamped_swiglu_f32(acc[mi][0][0] * b_gs0, acc[mi][2][0] * b_gs1, lim);
      s_vals[mi][0][1] = m0 * moe_pf_clamped_swiglu_f32(acc[mi][0][1] * b_gs0, acc[mi][2][1] * b_gs1, lim);
      s_vals[mi][0][2] = m0 * moe_pf_clamped_swiglu_f32(acc[mi][1][0] * b_gs0, acc[mi][3][0] * b_gs1, lim);
      s_vals[mi][0][3] = m0 * moe_pf_clamped_swiglu_f32(acc[mi][1][1] * b_gs0, acc[mi][3][1] * b_gs1, lim);

      s_vals[mi][1][0] = m1 * moe_pf_clamped_swiglu_f32(acc[mi][0][2] * b_gs0, acc[mi][2][2] * b_gs1, lim);
      s_vals[mi][1][1] = m1 * moe_pf_clamped_swiglu_f32(acc[mi][0][3] * b_gs0, acc[mi][2][3] * b_gs1, lim);
      s_vals[mi][1][2] = m1 * moe_pf_clamped_swiglu_f32(acc[mi][1][2] * b_gs0, acc[mi][3][2] * b_gs1, lim);
      s_vals[mi][1][3] = m1 * moe_pf_clamped_swiglu_f32(acc[mi][1][3] * b_gs0, acc[mi][3][3] * b_gs1, lim);

#pragma unroll
      for (int ri = 0; ri < 2; ++ri) {
        const int r_row = ri ? r1 : r0;
        float bmax = fmaxf(fmaxf(fabsf(s_vals[mi][ri][0]), fabsf(s_vals[mi][ri][1])),
                           fmaxf(fabsf(s_vals[mi][ri][2]), fabsf(s_vals[mi][ri][3])));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        if (tid == 0) smSubMax[r_row][wn] = bmax;
      }
    }
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 32 * wm + 16 * mi + gid;
      const int r1 = r0 + 8;
#pragma unroll
      for (int ri = 0; ri < 2; ++ri) {
        const int r_row = ri ? r1 : r0;
        const float bmax32 = fmaxf(smSubMax[r_row][wn & ~1], smSubMax[r_row][(wn & ~1) | 1]);
        const uint8_t ue = moe_pf_f32_max_to_ue8m0(bmax32);
        const float inv = __uint_as_float((254u - static_cast<uint32_t>(ue)) << 23);
        const uint32_t my32 = moe_pf_pack_f32x4_to_e4m3x4_hw(
            s_vals[mi][ri][0] * inv, s_vals[mi][ri][1] * inv, s_vals[mi][ri][2] * inv, s_vals[mi][ri][3] * inv);
        const uint32_t p1 = __shfl_down_sync(0xffffffffu, my32, 1);
        const uint32_t p2 = __shfl_down_sync(0xffffffffu, my32, 2);
        const uint32_t p3 = __shfl_down_sync(0xffffffffu, my32, 3);
        if (tid == 0) {
          Out_a2_fp8[static_cast<int64_t>(m_off + r_row) * 48 + g16_idx] = make_uint4(my32, p1, p2, p3);
          if ((wn & 1) == 0) {
            Out_a2_sfa32[static_cast<int64_t>(m_off + r_row) * 24 + (g16_idx >> 1)] = ue;
          }
        }
      }
    }
  } else if (Out_w2_fp8_u4 != nullptr) {
    const int blk32 = 4 * bx + wn;
    const int base_lane = gid << 2;
    auto emit_fp8_row32 = [&](int r_row,
                              float sc,
                              float c00,
                              float c01,
                              float c10,
                              float c11,
                              float c20,
                              float c21,
                              float c30,
                              float c31) {
      const float v00 = c00 * sc, v01 = c01 * sc;
      const float v10 = c10 * sc, v11 = c11 * sc;
      const float v20 = c20 * sc, v21 = c21 * sc;
      const float v30 = c30 * sc, v31 = c31 * sc;
      float bmax = max_abs8_f32(v00, v01, v10, v11, v20, v21, v30, v31);
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
      const __nv_bfloat16 sc_bf16 =
          __float2bfloat16_rn(isfinite(bmax) ? fmaxf(bmax * (1.0f / 448.0f), 1e-12f) : 1.0f);
      const float inv_s = 1.0f / __bfloat162float(sc_bf16);
      auto pack2 = [&](float x, float y) -> uint16_t {
        return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
            make_float2(x * inv_s, y * inv_s), __NV_SATFINITE, __NV_E4M3));
      };
      const uint32_t n02 =
          static_cast<uint32_t>(pack2(v00, v01)) | (static_cast<uint32_t>(pack2(v20, v21)) << 16);
      const uint32_t a0 = __shfl_sync(0xffffffffu, n02, base_lane + 0);
      const uint32_t a1 = __shfl_sync(0xffffffffu, n02, base_lane + 1);
      const uint32_t a2 = __shfl_sync(0xffffffffu, n02, base_lane + 2);
      const uint32_t a3 = __shfl_sync(0xffffffffu, n02, base_lane + 3);
      const uint32_t w0 = (tid == 0) ? ((a0 & 0xFFFFu) | ((a1 & 0xFFFFu) << 16))
                                     : ((a0 >> 16) | (a1 & 0xFFFF0000u));
      const uint32_t w1 = (tid == 0) ? ((a2 & 0xFFFFu) | ((a3 & 0xFFFFu) << 16))
                                     : ((a2 >> 16) | (a3 & 0xFFFF0000u));
      const uint32_t n13 =
          static_cast<uint32_t>(pack2(v10, v11)) | (static_cast<uint32_t>(pack2(v30, v31)) << 16);
      const uint32_t b0 = __shfl_sync(0xffffffffu, n13, base_lane + 0);
      const uint32_t b1 = __shfl_sync(0xffffffffu, n13, base_lane + 1);
      const uint32_t b2 = __shfl_sync(0xffffffffu, n13, base_lane + 2);
      const uint32_t b3 = __shfl_sync(0xffffffffu, n13, base_lane + 3);
      const uint32_t w2 = (tid == 0) ? ((b0 & 0xFFFFu) | ((b1 & 0xFFFFu) << 16))
                                     : ((b0 >> 16) | (b1 & 0xFFFF0000u));
      const uint32_t w3 = (tid == 0) ? ((b2 & 0xFFFFu) | ((b3 & 0xFFFFu) << 16))
                                     : ((b2 >> 16) | (b3 & 0xFFFF0000u));
      const int64_t row_idx = static_cast<int64_t>(m_off + r_row);
      if (tid == 0) {
        moe_pf_st_global_cs_u4(&Out_w2_fp8_u4[row_idx * 96 + 2 * blk32], make_uint4(w0, w1, w2, w3));
        Out_w2_scale_bf16[row_idx * 48 + blk32] = sc_bf16;
      } else if (tid == 1) {
        moe_pf_st_global_cs_u4(
            &Out_w2_fp8_u4[row_idx * 96 + 2 * blk32 + 1], make_uint4(w0, w1, w2, w3));
      }
    };
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 32 * wm + 16 * mi + gid;
      const int r1 = r0 + 8;
      const float sc0 = smW[r0] * b_gs0;
      const float sc1 = smW[r1] * b_gs0;
      emit_fp8_row32(
          r0, sc0,
          acc[mi][0][0], acc[mi][0][1], acc[mi][1][0], acc[mi][1][1],
          acc[mi][2][0], acc[mi][2][1], acc[mi][3][0], acc[mi][3][1]);
      emit_fp8_row32(
          r1, sc1,
          acc[mi][0][2], acc[mi][0][3], acc[mi][1][2], acc[mi][1][3],
          acc[mi][2][2], acc[mi][2][3], acc[mi][3][2], acc[mi][3][3]);
    }
  } else {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 32 * wm + 16 * mi + gid;
      const int r1 = r0 + 8;
      const float sc0 = smW[r0] * b_gs0;
      const float sc1 = smW[r1] * b_gs0;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col = 128 * bx + 32 * wn + 8 * ni + 2 * tid;
        moe_pf_st_global_cs_bf162(
            Out_bf16 + static_cast<int64_t>(m_off + r0) * 1536 + col,
            __floats2bfloat162_rn(acc[mi][ni][0] * sc0, acc[mi][ni][1] * sc0));
        moe_pf_st_global_cs_bf162(
            Out_bf16 + static_cast<int64_t>(m_off + r1) * 1536 + col,
            __floats2bfloat162_rn(acc[mi][ni][2] * sc1, acc[mi][ni][3] * sc1));
      }
    }
  }
}

__global__ void __launch_bounds__(192, 4) moe_gather_sum16_k1536_bf16_hy41_kernel(
    const uint4* __restrict__ w2_u4,
    const int32_t* __restrict__ tok_pair_dst,
    uint4* __restrict__ out_u4,
    int64_t out_stride_u4) {
  __shared__ int32_t smDst[16];
  const int64_t m = blockIdx.x;
  const int tx = threadIdx.x;
  if (tx < 16) smDst[tx] = tok_pair_dst[m * 16 + tx];
  __syncthreads();

  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
  auto acc_vec = [&](uint4 v) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);
    s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
  };
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int32_t dst0 = smDst[2 * p];
    const int32_t dst1 = smDst[2 * p + 1];
    const uint4 v0 =
        (dst0 >= 0) ? moe_pf_ld_global_cs_u4(w2_u4 + static_cast<int64_t>(dst0) * 192 + tx)
                    : make_uint4(0u, 0u, 0u, 0u);
    const uint4 v1 =
        (dst1 >= 0) ? moe_pf_ld_global_cs_u4(w2_u4 + static_cast<int64_t>(dst1) * 192 + tx)
                    : make_uint4(0u, 0u, 0u, 0u);
    if (dst0 >= 0) {
      acc_vec(v0);
    }
    if (dst1 >= 0) {
      acc_vec(v1);
    }
  }
  uint4 ov;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
  ob[0] = __floats2bfloat162_rn(s0, s1);
  ob[1] = __floats2bfloat162_rn(s2, s3);
  ob[2] = __floats2bfloat162_rn(s4, s5);
  ob[3] = __floats2bfloat162_rn(s6, s7);
  out_u4[m * out_stride_u4 + tx] = ov;
}

void moe_prefill_w4a4_hy41(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w13_hum,
    const at::Tensor& s13_hum,
    const at::Tensor& gs13,
    const at::Tensor& w2_hum,
    const at::Tensor& s2_hum,
    const at::Tensor& gs2,
    at::Tensor& counts,
    at::Tensor& pad_starts,
    at::Tensor& pair_slots,
    at::Tensor& sorted_tok,
    at::Tensor& sorted_w,
    at::Tensor& tile_exp,
    at::Tensor& tile_moff,
    at::Tensor& meta,
    at::Tensor& a1_fp4,
    at::Tensor& a1_sf,
    at::Tensor& a1_gs,
    at::Tensor& a2_fp4,
    at::Tensor& a2_sf,
    at::Tensor& a2_gs,
    at::Tensor& buf1536,
    at::Tensor& out,
    double swiglu_limit) {
  const int64_t M = x.size(0);
  if (M <= 0) return;
  TORCH_CHECK(x.is_cuda() && out.is_cuda() && w13_hum.is_cuda() && w2_hum.is_cuda(),
              "moe_prefill_w4a4_hy41 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 1536 && x.stride(1) == 1 &&
                  x.stride(0) >= 1536 && (x.stride(0) & 7) == 0 &&
                  x.scalar_type() == at::kBFloat16 &&
                  out.dim() == 2 && out.size(0) == M && out.size(1) == 1536 &&
                  out.stride(1) == 1 && out.stride(0) >= 1536 && (out.stride(0) & 7) == 0 &&
                  out.scalar_type() == at::kBFloat16,
              "moe_prefill_w4a4_hy41 requires 16B-row-aligned [M, 1536] BF16 x & out");
  TORCH_CHECK(w13_hum.is_contiguous() && s13_hum.is_contiguous() && gs13.is_contiguous() &&
                  gs13.scalar_type() == at::kFloat && gs13.numel() >= 512 &&
                  w2_hum.is_contiguous() && s2_hum.is_contiguous() && gs2.is_contiguous() &&
                  gs2.scalar_type() == at::kFloat && gs2.numel() >= 512,
              "moe_prefill_w4a4_hy41 requires contiguous 512-expert Humming W4A16 weight tensors");
  const int32_t min_tiles = static_cast<int32_t>((M * 16 + 63) / 64 + 512);
  const int32_t max_tiles = static_cast<int32_t>(tile_exp.numel());
  const int32_t max_padded = static_cast<int32_t>(sorted_tok.numel());
  TORCH_CHECK(max_tiles >= min_tiles && tile_moff.numel() >= max_tiles &&
                  max_padded >= max_tiles * 64 && sorted_w.numel() >= max_padded &&
                  a1_fp4.is_contiguous() && a1_fp4.nbytes() >= static_cast<size_t>(M * 768) &&
                  a1_sf.is_contiguous() && a1_sf.nbytes() >= static_cast<size_t>(M * 96) &&
                  a1_gs.is_contiguous() && a1_gs.numel() >= M && a1_gs.scalar_type() == at::kFloat &&
                  a2_fp4.is_contiguous() && a2_fp4.nbytes() >= static_cast<size_t>(max_padded) * 384 &&
                  a2_sf.is_contiguous() && a2_sf.nbytes() >= static_cast<size_t>(max_padded) * 48 &&
                  a2_gs.is_contiguous() && a2_gs.numel() >= max_padded &&
                  a2_gs.scalar_type() == at::kFloat &&
                  buf1536.is_contiguous() && buf1536.scalar_type() == at::kBFloat16 &&
                  buf1536.numel() >= static_cast<int64_t>(max_padded) * 1536,
              "moe_prefill_w4a4_hy41 scratch capacity mismatch");

  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(out.data_ptr()) |
                reinterpret_cast<uintptr_t>(w13_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(s13_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(w2_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(s2_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(a1_fp4.data_ptr()) |
                reinterpret_cast<uintptr_t>(a1_sf.data_ptr()) |
                reinterpret_cast<uintptr_t>(a2_fp4.data_ptr()) |
                reinterpret_cast<uintptr_t>(a2_sf.data_ptr()) |
                reinterpret_cast<uintptr_t>(buf1536.data_ptr())) & 15u) == 0u,
              "moe_prefill_w4a4_hy41 requires 16B-aligned tensor pointers");

  build_moe_window_tiles_hy41(
      topk_ids, topk_weights, counts, pad_starts, pair_slots,
      sorted_tok, sorted_w, tile_exp, tile_moff, meta, 64);

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const float lim = static_cast<float>(swiglu_limit);

  nvfp4_perm_quant_k1536_hw_hy41_kernel<<<static_cast<unsigned int>(M), 96, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<uint2*>(a1_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(a1_sf.data_ptr()),
      a1_gs.data_ptr<float>(),
      x.stride(0));

  TORCH_CHECK(static_cast<int64_t>(max_tiles) * 12LL <= INT32_MAX,
              "moe_prefill_w4a4_hy41 gridDim.x overflow");
  const dim3 moe_grid(static_cast<unsigned int>(max_tiles) * 12u);

  moe_w4a4_bn128_hy41_kernel<1536, true><<<moe_grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(a1_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(a1_sf.data_ptr()),
      a1_gs.data_ptr<float>(),
      reinterpret_cast<const uint4*>(w13_hum.data_ptr()),
      reinterpret_cast<const uint8_t*>(s13_hum.data_ptr()),
      gs13.data_ptr<float>(),
      static_cast<int32_t>(gs13.numel() / 512),
      sorted_tok.data_ptr<int32_t>(),
      sorted_w.data_ptr<float>(),
      tile_exp.data_ptr<int32_t>(),
      tile_moff.data_ptr<int32_t>(),
      meta.data_ptr<int32_t>(),
      nullptr,
      reinterpret_cast<uint64_t*>(a2_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(a2_sf.data_ptr()),
      a2_gs.data_ptr<float>(),
      lim);

  moe_w4a4_bn128_hy41_kernel<768, false><<<moe_grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(a2_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(a2_sf.data_ptr()),
      a2_gs.data_ptr<float>(),
      reinterpret_cast<const uint4*>(w2_hum.data_ptr()),
      reinterpret_cast<const uint8_t*>(s2_hum.data_ptr()),
      gs2.data_ptr<float>(),
      static_cast<int32_t>(gs2.numel() / 512),
      sorted_tok.data_ptr<int32_t>(),
      sorted_w.data_ptr<float>(),
      tile_exp.data_ptr<int32_t>(),
      tile_moff.data_ptr<int32_t>(),
      meta.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(buf1536.data_ptr()),
      nullptr,
      nullptr,
      nullptr,
      lim);

  moe_gather_sum16_k1536_bf16_hy41_kernel<<<static_cast<unsigned int>(M), 192, 0, stream>>>(
      reinterpret_cast<const uint4*>(buf1536.data_ptr()),
      pair_slots.data_ptr<int32_t>(),
      reinterpret_cast<uint4*>(out.data_ptr()),
      out.stride(0) >> 3);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_prefill_w4a8_hy41(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w13_hum,
    const at::Tensor& s13_hum,
    const at::Tensor& gs13,
    const at::Tensor& w2_hum,
    const at::Tensor& s2_hum,
    const at::Tensor& gs2,
    at::Tensor& counts,
    at::Tensor& pad_starts,
    at::Tensor& pair_slots,
    at::Tensor& sorted_tok,
    at::Tensor& sorted_w,
    at::Tensor& tile_exp,
    at::Tensor& tile_moff,
    at::Tensor& meta,
    at::Tensor& a1_fp8,
    at::Tensor& a1_sfa32,
    at::Tensor& a2_fp8,
    at::Tensor& a2_sfa32,
    at::Tensor& buf1536,
    at::Tensor& out,
    double swiglu_limit) {
  const int64_t M = x.size(0);
  if (M <= 0) return;
  TORCH_CHECK(x.is_cuda() && out.is_cuda() && w13_hum.is_cuda() && w2_hum.is_cuda(),
              "moe_prefill_w4a8_hy41 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 1536 && x.stride(1) == 1 &&
                  x.stride(0) >= 1536 && (x.stride(0) & 7) == 0 &&
                  x.scalar_type() == at::kBFloat16 &&
                  out.dim() == 2 && out.size(0) == M && out.size(1) == 1536 &&
                  out.stride(1) == 1 && out.stride(0) >= 1536 && (out.stride(0) & 7) == 0 &&
                  out.scalar_type() == at::kBFloat16,
              "moe_prefill_w4a8_hy41 requires 16B-row-aligned [M, 1536] BF16 x & out");
  TORCH_CHECK(w13_hum.is_contiguous() && s13_hum.is_contiguous() && gs13.is_contiguous() &&
                  gs13.scalar_type() == at::kFloat && gs13.numel() >= 512 &&
                  w2_hum.is_contiguous() && s2_hum.is_contiguous() && gs2.is_contiguous() &&
                  gs2.scalar_type() == at::kFloat && gs2.numel() >= 512,
              "moe_prefill_w4a8_hy41 requires contiguous 512-expert Humming W4A16 weight tensors");
  const int32_t min_tiles = static_cast<int32_t>((M * 16 + 63) / 64 + 512);
  const int32_t max_tiles = static_cast<int32_t>(tile_exp.numel());
  const int32_t max_padded = static_cast<int32_t>(sorted_tok.numel());
  TORCH_CHECK(max_tiles >= min_tiles && tile_moff.numel() >= max_tiles &&
                  max_padded >= max_tiles * 64 && sorted_w.numel() >= max_padded &&
                  a1_fp8.is_contiguous() && a1_fp8.nbytes() >= static_cast<size_t>(M * 1536) &&
                  a1_sfa32.is_contiguous() && a1_sfa32.nbytes() >= static_cast<size_t>(M * 48) &&
                  a2_fp8.is_contiguous() && a2_fp8.nbytes() >= static_cast<size_t>(max_padded) * 768 &&
                  a2_sfa32.is_contiguous() && a2_sfa32.nbytes() >= static_cast<size_t>(max_padded) * 24 &&
                  buf1536.is_contiguous() && buf1536.scalar_type() == at::kBFloat16 &&
                  buf1536.numel() >= static_cast<int64_t>(max_padded) * 1536,
              "moe_prefill_w4a8_hy41 scratch capacity mismatch");

  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(out.data_ptr()) |
                reinterpret_cast<uintptr_t>(w13_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(s13_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(w2_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(s2_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(a1_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(a1_sfa32.data_ptr()) |
                reinterpret_cast<uintptr_t>(a2_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(a2_sfa32.data_ptr()) |
                reinterpret_cast<uintptr_t>(buf1536.data_ptr())) & 15u) == 0u,
              "moe_prefill_w4a8_hy41 requires 16B-aligned tensor pointers");

  build_moe_window_tiles_hy41(
      topk_ids, topk_weights, counts, pad_starts, pair_slots,
      sorted_tok, sorted_w, tile_exp, tile_moff, meta, 64);

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const float lim = static_cast<float>(swiglu_limit);

  mxfp8_32_perm_quant_k1536_hw_hy41_kernel<<<static_cast<unsigned int>(M), 96, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<uint4*>(a1_fp8.data_ptr()),
      reinterpret_cast<uint8_t*>(a1_sfa32.data_ptr()),
      x.stride(0));

  TORCH_CHECK(static_cast<int64_t>(max_tiles) * 12LL <= INT32_MAX,
              "moe_prefill_w4a8_hy41 gridDim.x overflow");
  const dim3 moe_grid(static_cast<unsigned int>(max_tiles) * 12u);

  moe_w4a8_mxf8_1x_bn128_hy41_kernel<1536, true><<<moe_grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(a1_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(a1_sfa32.data_ptr()),
      reinterpret_cast<const uint4*>(w13_hum.data_ptr()),
      reinterpret_cast<const uint8_t*>(s13_hum.data_ptr()),
      gs13.data_ptr<float>(),
      static_cast<int32_t>(gs13.numel() / 512),
      sorted_tok.data_ptr<int32_t>(),
      sorted_w.data_ptr<float>(),
      tile_exp.data_ptr<int32_t>(),
      tile_moff.data_ptr<int32_t>(),
      meta.data_ptr<int32_t>(),
      nullptr,
      reinterpret_cast<uint4*>(a2_fp8.data_ptr()),
      reinterpret_cast<uint8_t*>(a2_sfa32.data_ptr()),
      lim);

  moe_w4a8_mxf8_1x_bn128_hy41_kernel<768, false><<<moe_grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(a2_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(a2_sfa32.data_ptr()),
      reinterpret_cast<const uint4*>(w2_hum.data_ptr()),
      reinterpret_cast<const uint8_t*>(s2_hum.data_ptr()),
      gs2.data_ptr<float>(),
      static_cast<int32_t>(gs2.numel() / 512),
      sorted_tok.data_ptr<int32_t>(),
      sorted_w.data_ptr<float>(),
      tile_exp.data_ptr<int32_t>(),
      tile_moff.data_ptr<int32_t>(),
      meta.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(buf1536.data_ptr()),
      nullptr,
      nullptr,
      lim);

  moe_gather_sum16_k1536_bf16_hy41_kernel<<<static_cast<unsigned int>(M), 192, 0, stream>>>(
      reinterpret_cast<const uint4*>(buf1536.data_ptr()),
      pair_slots.data_ptr<int32_t>(),
      reinterpret_cast<uint4*>(out.data_ptr()),
      out.stride(0) >> 3);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =============================================================================
// Wave 18 Phase 2 Zero-Spill SM121 Kernels:
//   1. W18-P1 / Z2a: `fused_mrope_norm_kv_fp8_ds_mla_hy41` + `scatter_fp8_ds_mla_2half_slots_hy41`
//      (single-pass q_norm + kv_norm + k_pe RoPE + direct 656 B fp8_ds_mla pack & 2-half paged scatter)
//   2. W18-P4 / Z4: `per_token_fp8_quant_cat2_bf16_hy41` (0-`torch.cat` 2-pointer per-token FP8 quant)
//   3. Z3: `linear_w8a16_bf16round_res_hy41` (0-ULP pre-MMA rn_bf16(fp8*ws) Tensor-Core W8A16 + residual)
//   4. W18-Track B: `moe_gather_sum16_k1536_fp8_bf16_hy41` + `moe_prefill_w4a4/w4a8_fp8buf_hy41`
// =============================================================================

template <int kQDim, typename PosT, typename CacheT, bool kPow2Scale>
__global__ void __launch_bounds__((kQDim / 8) + 64, 4) fused_mrope_norm_kv_fp8_ds_mla_hy41_kernel(
    const __nv_bfloat16* __restrict__ q_c_ptr,       // [M, kQDim] strided (1024 or 1536)
    const __nv_bfloat16* __restrict__ kv_lora_ptr,   // [M, 576] strided
    const __nv_bfloat16* __restrict__ q_norm_w_ptr,  // [kQDim] contiguous
    const __nv_bfloat16* __restrict__ kv_norm_w_ptr, // [512] contiguous
    const PosT* __restrict__ pos_ptr,                // [>=M] contiguous
    const CacheT* __restrict__ cos_sin_ptr,          // [cache_rows, 64]
    __nv_bfloat16* __restrict__ q_out_ptr,           // [M, kQDim] contiguous
    __nv_bfloat16* __restrict__ kv_out_ptr,          // optional [M, 512] BF16 or nullptr
    uint8_t* __restrict__ fp8_pack_ptr,              // [M, >=656] uint8 (16B-aligned rows)
    int64_t q_c_stride0,
    int64_t kv_lora_stride0,
    int64_t cos_sin_stride0,
    int64_t kv_out_stride0,
    int64_t fp8_pack_stride_bytes,
    int64_t cache_rows,
    float q_eps,
    float kv_eps) {
  static_assert(kQDim == 1024 || kQDim == 1536, "kQDim must be 1024 or 1536");
  constexpr int kQThreads = kQDim / 8;
  constexpr int kQWarps = kQThreads / 32;
  __shared__ float smQ[kQWarps];
  __shared__ float smKV[2];

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  float v0, v1, v2, v3, v4, v5, v6, v7;
  float w0, w1, w2, w3, w4, w5, w6, w7;

  if (tx < kQThreads) {
    load_bf16x8_f32(q_c_ptr + tok * q_c_stride0 + tx * 8, v0, v1, v2, v3, v4, v5, v6, v7);
    load_bf16x8_f32(q_norm_w_ptr + tx * 8, w0, w1, w2, w3, w4, w5, w6, w7);
    float sq = ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
               ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) {
      smQ[warp_id] = sq;
    }
  } else {
    const int sub = tx - kQThreads;  // 0..63 -> 512 dims of kv_c
    const __nv_bfloat16* kv_row = kv_lora_ptr + tok * kv_lora_stride0;
    load_bf16x8_f32(kv_row + sub * 8, v0, v1, v2, v3, v4, v5, v6, v7);
    load_bf16x8_f32(kv_norm_w_ptr + sub * 8, w0, w1, w2, w3, w4, w5, w6, w7);
    float sq = ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
               ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) {
      smKV[warp_id - kQWarps] = sq;
    }
    if (warp_id == kQWarps + 1) {
      int64_t pos = static_cast<int64_t>(pos_ptr[tok]);
      pos = (pos < 0) ? 0 : ((pos >= cache_rows) ? (cache_rows - 1) : pos);
      const CacheT* cs = cos_sin_ptr + pos * cos_sin_stride0;
      const float c = load_rope_cache_f32<CacheT>(cs + lane);
      const float s = load_rope_cache_f32<CacheT>(cs + 32 + lane);
      const __nv_bfloat16* kpe_src = kv_row + 512 + lane * 2;
      const float x1 = __bfloat162float(kpe_src[0]);
      const float x2 = __bfloat162float(kpe_src[1]);
      const float r1 = x1 * c - x2 * s;
      const float r2 = x2 * c + x1 * s;
      uint8_t* rec = fp8_pack_ptr + tok * fp8_pack_stride_bytes;
      reinterpret_cast<__nv_bfloat162*>(rec + 528)[lane] = __floats2bfloat162_rn(r1, r2);
    }
  }
  __syncthreads();

  if (tx < kQThreads) {
    float sum_q = (smQ[0] + smQ[1]) + (smQ[2] + smQ[3]);
    if constexpr (kQWarps == 6) {
      sum_q += (smQ[4] + smQ[5]);
    }
    const float rstd_q = rsqrtf(sum_q * (1.0f / static_cast<float>(kQDim)) + q_eps);
    store_bf16x8_f32(
        q_out_ptr + tok * kQDim + tx * 8,
        (v0 * rstd_q) * w0, (v1 * rstd_q) * w1,
        (v2 * rstd_q) * w2, (v3 * rstd_q) * w3,
        (v4 * rstd_q) * w4, (v5 * rstd_q) * w5,
        (v6 * rstd_q) * w6, (v7 * rstd_q) * w7);
  } else {
    const int sub = tx - kQThreads;  // 0..63 (4 tiles of 16 threads x 8 elems = 128 elems/tile)
    const float rstd_kv = rsqrtf((smKV[0] + smKV[1]) * (1.0f / 512.0f) + kv_eps);
    const __nv_bfloat162 b01 = __floats2bfloat162_rn((v0 * rstd_kv) * w0, (v1 * rstd_kv) * w1);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn((v2 * rstd_kv) * w2, (v3 * rstd_kv) * w3);
    const __nv_bfloat162 b45 = __floats2bfloat162_rn((v4 * rstd_kv) * w4, (v5 * rstd_kv) * w5);
    const __nv_bfloat162 b67 = __floats2bfloat162_rn((v6 * rstd_kv) * w6, (v7 * rstd_kv) * w7);

    if (kv_out_ptr != nullptr) {
      uint4 kv_u4;
      __nv_bfloat162* dst_b2 = reinterpret_cast<__nv_bfloat162*>(&kv_u4);
      dst_b2[0] = b01;
      dst_b2[1] = b23;
      dst_b2[2] = b45;
      dst_b2[3] = b67;
      *reinterpret_cast<uint4*>(kv_out_ptr + tok * kv_out_stride0 + sub * 8) = kv_u4;
    }

    const float2 f01 = __bfloat1622float2(b01);
    const float2 f23 = __bfloat1622float2(b23);
    const float2 f45 = __bfloat1622float2(b45);
    const float2 f67 = __bfloat1622float2(b67);

    float max_abs = max_abs8_f32(f01.x, f01.y, f23.x, f23.y, f45.x, f45.y, f67.x, f67.y);
#pragma unroll
    for (int offset = 8; offset >= 1; offset >>= 1) {
      max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, offset));
    }

    float tile_scale;
    if constexpr (kPow2Scale) {
      tile_scale = exp2f(ceilf(log2f(fmaxf(max_abs / 448.0f, 1e-4f))));
    } else {
      tile_scale = fmaxf(max_abs / 448.0f, 1.17549435e-38f);
    }

    auto q_e4m3_div = [&](float x) -> uint32_t {
      return static_cast<uint32_t>(static_cast<uint8_t>(
          __nv_cvt_float_to_fp8(__fdiv_rn(x, tile_scale), __NV_SATFINITE, __NV_E4M3)));
    };
    const uint32_t lo32 = q_e4m3_div(f01.x) | (q_e4m3_div(f01.y) << 8) |
                          (q_e4m3_div(f23.x) << 16) | (q_e4m3_div(f23.y) << 24);
    const uint32_t hi32 = q_e4m3_div(f45.x) | (q_e4m3_div(f45.y) << 8) |
                          (q_e4m3_div(f67.x) << 16) | (q_e4m3_div(f67.y) << 24);

    uint8_t* rec = fp8_pack_ptr + tok * fp8_pack_stride_bytes;
    reinterpret_cast<uint2*>(rec)[sub] = make_uint2(lo32, hi32);
    if ((sub & 15) == 0) {
      reinterpret_cast<float*>(rec + 512)[sub >> 4] = tile_scale;
    }
  }
}

void fused_mrope_norm_kv_fp8_ds_mla_hy41(
    const at::Tensor& q_c,
    const at::Tensor& kv_lora,
    const at::Tensor& q_norm_w,
    const at::Tensor& kv_norm_w,
    const at::Tensor& rope_pos,
    const at::Tensor& cos_sin,
    double q_eps,
    double kv_eps,
    bool pow2_scale,
    at::Tensor& q_out,
    const c10::optional<at::Tensor>& kv_bf16_out,
    at::Tensor& fp8_pack_out) {
  const int64_t M = q_c.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(M <= INT32_MAX, "fused_mrope_norm_kv_fp8_ds_mla_hy41 gridDim.x overflow");
  TORCH_CHECK(q_c.is_cuda() && kv_lora.is_cuda() && q_norm_w.is_cuda() &&
                  kv_norm_w.is_cuda() && rope_pos.is_cuda() && cos_sin.is_cuda() &&
                  q_out.is_cuda() && fp8_pack_out.is_cuda(),
              "fused_mrope_norm_kv_fp8_ds_mla_hy41 requires CUDA tensors");
  TORCH_CHECK(q_c.dim() == 2 && (q_c.size(1) == 1024 || q_c.size(1) == 1536) &&
                  q_c.stride(1) == 1 && q_c.scalar_type() == at::kBFloat16 &&
                  kv_lora.dim() == 2 && kv_lora.size(0) == M && kv_lora.size(1) == 576 &&
                  kv_lora.stride(1) == 1 && kv_lora.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_kv_fp8_ds_mla_hy41 expects BF16 q_c [M, 1024|1536] & kv_lora [M, 576]");
  const int64_t q_dim = q_c.size(1);
  TORCH_CHECK(q_norm_w.is_contiguous() && q_norm_w.numel() == q_dim &&
                  q_norm_w.scalar_type() == at::kBFloat16 &&
                  kv_norm_w.is_contiguous() && kv_norm_w.numel() == 512 &&
                  kv_norm_w.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_kv_fp8_ds_mla_hy41 expects BF16 q_norm_w & kv_norm_w [512]");
  TORCH_CHECK(rope_pos.is_contiguous() && rope_pos.dim() == 1 && rope_pos.size(0) >= M &&
                  (rope_pos.scalar_type() == at::kLong || rope_pos.scalar_type() == at::kInt),
              "fused_mrope_norm_kv_fp8_ds_mla_hy41 expects contiguous 1D int32/int64 rope_pos [>=M]");
  TORCH_CHECK(cos_sin.dim() == 2 && cos_sin.size(0) > 0 && cos_sin.size(1) == 64 &&
                  cos_sin.stride(1) == 1 &&
                  (cos_sin.scalar_type() == at::kBFloat16 || cos_sin.scalar_type() == at::kFloat),
              "fused_mrope_norm_kv_fp8_ds_mla_hy41 expects BF16/FP32 cos_sin [N, 64]");
  TORCH_CHECK(q_out.is_contiguous() && q_out.dim() == 2 &&
                  q_out.size(0) == M && q_out.size(1) == q_dim &&
                  q_out.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_kv_fp8_ds_mla_hy41 expects contiguous BF16 q_out [M, q_dim]");

  __nv_bfloat16* kv_out_ptr = nullptr;
  int64_t kv_out_stride0 = 0;
  if (kv_bf16_out.has_value() && kv_bf16_out->defined()) {
    const at::Tensor& kvo = *kv_bf16_out;
    TORCH_CHECK(kvo.is_cuda() && kvo.dim() == 2 && kvo.size(0) == M && kvo.size(1) == 512 &&
                    kvo.stride(1) == 1 && kvo.stride(0) >= 512 && (kvo.stride(0) & 7) == 0 &&
                    kvo.scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(kvo.data_ptr()) & 15u) == 0u,
                "fused_mrope_norm_kv_fp8_ds_mla_hy41 expects 16B-aligned BF16 kv_bf16_out [M, 512]");
    kv_out_ptr = reinterpret_cast<__nv_bfloat16*>(kvo.data_ptr());
    kv_out_stride0 = kvo.stride(0);
  }

  TORCH_CHECK(fp8_pack_out.dim() == 2 && fp8_pack_out.size(0) == M && fp8_pack_out.stride(1) == 1 &&
                  ((fp8_pack_out.scalar_type() == at::kByte && fp8_pack_out.size(1) == 656) ||
                   (fp8_pack_out.scalar_type() == at::kBFloat16 && fp8_pack_out.size(1) == 328)),
              "fused_mrope_norm_kv_fp8_ds_mla_hy41 expects uint8 [M, 656] or bf16 [M, 328] fp8_pack_out");
  const int64_t fp8_pack_stride_bytes =
      fp8_pack_out.stride(0) * static_cast<int64_t>(fp8_pack_out.element_size());
  TORCH_CHECK(fp8_pack_stride_bytes >= 656 && (fp8_pack_stride_bytes & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(fp8_pack_out.data_ptr()) & 15u) == 0u,
              "fused_mrope_norm_kv_fp8_ds_mla_hy41 requires 16B-row-aligned fp8_pack_out");

  const c10::cuda::CUDAGuard guard(q_c.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int grid_m = static_cast<unsigned int>(M);
  const int64_t cache_rows = cos_sin.size(0);
  const float q_eps_f = static_cast<float>(q_eps);
  const float kv_eps_f = static_cast<float>(kv_eps);

  auto launch = [&](auto pos_tag, auto cache_tag, auto pow2_tag) {
    using PosT = decltype(pos_tag);
    using CacheT = decltype(cache_tag);
    constexpr bool kPow2 = decltype(pow2_tag)::value;
    if (q_dim == 1024) {
      fused_mrope_norm_kv_fp8_ds_mla_hy41_kernel<1024, PosT, CacheT, kPow2><<<grid_m, 192, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(kv_lora.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
          rope_pos.data_ptr<PosT>(),
          reinterpret_cast<const CacheT*>(cos_sin.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
          kv_out_ptr,
          reinterpret_cast<uint8_t*>(fp8_pack_out.data_ptr()),
          q_c.stride(0),
          kv_lora.stride(0),
          cos_sin.stride(0),
          kv_out_stride0,
          fp8_pack_stride_bytes,
          cache_rows,
          q_eps_f,
          kv_eps_f);
    } else {
      fused_mrope_norm_kv_fp8_ds_mla_hy41_kernel<1536, PosT, CacheT, kPow2><<<grid_m, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(kv_lora.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
          rope_pos.data_ptr<PosT>(),
          reinterpret_cast<const CacheT*>(cos_sin.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
          kv_out_ptr,
          reinterpret_cast<uint8_t*>(fp8_pack_out.data_ptr()),
          q_c.stride(0),
          kv_lora.stride(0),
          cos_sin.stride(0),
          kv_out_stride0,
          fp8_pack_stride_bytes,
          cache_rows,
          q_eps_f,
          kv_eps_f);
    }
  };

  auto dispatch_pow2 = [&](auto pos_tag, auto cache_tag) {
    if (pow2_scale) {
      launch(pos_tag, cache_tag, std::true_type{});
    } else {
      launch(pos_tag, cache_tag, std::false_type{});
    }
  };

  if (rope_pos.scalar_type() == at::kLong) {
    if (cos_sin.scalar_type() == at::kBFloat16) {
      dispatch_pow2(int64_t{0}, __nv_bfloat16{});
    } else {
      dispatch_pow2(int64_t{0}, float{0.0f});
    }
  } else {
    if (cos_sin.scalar_type() == at::kBFloat16) {
      dispatch_pow2(int32_t{0}, __nv_bfloat16{});
    } else {
      dispatch_pow2(int32_t{0}, float{0.0f});
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename SlotT>
__global__ void __launch_bounds__(64, 8) scatter_fp8_ds_mla_2half_slots_hy41_kernel(
    const uint8_t* __restrict__ r0_ptr,
    const uint8_t* __restrict__ r1_ptr,
    uint8_t* __restrict__ kv_rows_ptr,
    const SlotT* __restrict__ slot_ptr,
    int64_t m_half,
    int64_t r0_stride_bytes,
    int64_t r1_stride_bytes,
    int64_t kv_stride_bytes,
    int64_t total_phys_rows,
    int32_t block_size,
    int32_t block_stride_rows) {
  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int64_t slot = static_cast<int64_t>(slot_ptr[tok]);
  if (slot < 0) {
    return;
  }
  const int64_t blk = slot / block_size;
  const int64_t off = slot - blk * block_size;
  if (off >= total_phys_rows || blk > (total_phys_rows - 1 - off) / block_stride_rows) {
    return;
  }
  const int64_t phys_row = blk * block_stride_rows + off;
  if (tx < 41) {
    const uint8_t* src_row =
        (tok < m_half) ? (r0_ptr + tok * r0_stride_bytes)
                       : (r1_ptr + (tok - m_half) * r1_stride_bytes);
    uint4* dst_u4 = reinterpret_cast<uint4*>(kv_rows_ptr + phys_row * kv_stride_bytes);
    dst_u4[tx] = reinterpret_cast<const uint4*>(src_row)[tx];
  }
}

void scatter_fp8_ds_mla_2half_slots_hy41(
    const at::Tensor& r0_fp8,
    const at::Tensor& r1_fp8,
    at::Tensor& kv_rows_u8,
    const at::Tensor& slot_mapping,
    int64_t num_tokens,
    int64_t block_size,
    int64_t block_stride_rows) {
  if (num_tokens <= 0) {
    return;
  }
  TORCH_CHECK(num_tokens <= INT32_MAX, "scatter_fp8_ds_mla_2half_slots_hy41 gridDim.x overflow");
  TORCH_CHECK(r0_fp8.is_cuda() && r1_fp8.is_cuda() && kv_rows_u8.is_cuda() && slot_mapping.is_cuda(),
              "scatter_fp8_ds_mla_2half_slots_hy41 requires CUDA tensors");
  auto check_half = [](const at::Tensor& t, const char* name) -> int64_t {
    TORCH_CHECK(t.dim() == 2 && t.stride(1) == 1 &&
                    ((t.scalar_type() == at::kByte && t.size(1) == 656) ||
                     (t.scalar_type() == at::kBFloat16 && t.size(1) == 328)),
                name);
    const int64_t sb = t.stride(0) * static_cast<int64_t>(t.element_size());
    TORCH_CHECK(sb >= 656 && (sb & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
                name);
    return sb;
  };
  const int64_t r0_sb = check_half(r0_fp8, "scatter_fp8_ds_mla_2half_slots_hy41 invalid r0_fp8");
  const int64_t r1_sb = check_half(r1_fp8, "scatter_fp8_ds_mla_2half_slots_hy41 invalid r1_fp8");
  const int64_t m_half = r0_fp8.size(0);
  TORCH_CHECK(m_half >= 0 && m_half + r1_fp8.size(0) >= num_tokens,
              "scatter_fp8_ds_mla_2half_slots_hy41 half row counts < num_tokens");

  TORCH_CHECK(kv_rows_u8.dim() == 2 && kv_rows_u8.size(1) == 656 && kv_rows_u8.stride(1) == 1 &&
                  kv_rows_u8.scalar_type() == at::kByte &&
                  kv_rows_u8.stride(0) >= 656 && (kv_rows_u8.stride(0) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(kv_rows_u8.data_ptr()) & 15u) == 0u,
              "scatter_fp8_ds_mla_2half_slots_hy41 expects 16B-aligned uint8 kv_rows_u8 [N, 656]");
  TORCH_CHECK(slot_mapping.is_contiguous() && slot_mapping.dim() == 1 &&
                  slot_mapping.size(0) >= num_tokens &&
                  (slot_mapping.scalar_type() == at::kLong || slot_mapping.scalar_type() == at::kInt),
              "scatter_fp8_ds_mla_2half_slots_hy41 expects contiguous 1D int32/int64 slot_mapping");
  TORCH_CHECK(block_size > 0 && block_size <= INT32_MAX &&
                  block_stride_rows >= block_size && block_stride_rows <= INT32_MAX,
              "scatter_fp8_ds_mla_2half_slots_hy41 invalid block_size / block_stride_rows");

  const c10::cuda::CUDAGuard guard(kv_rows_u8.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int grid_m = static_cast<unsigned int>(num_tokens);
  if (slot_mapping.scalar_type() == at::kLong) {
    scatter_fp8_ds_mla_2half_slots_hy41_kernel<int64_t><<<grid_m, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(r0_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(r1_fp8.data_ptr()),
        reinterpret_cast<uint8_t*>(kv_rows_u8.data_ptr()),
        slot_mapping.data_ptr<int64_t>(),
        m_half,
        r0_sb,
        r1_sb,
        kv_rows_u8.stride(0),
        kv_rows_u8.size(0),
        static_cast<int32_t>(block_size),
        static_cast<int32_t>(block_stride_rows));
  } else {
    scatter_fp8_ds_mla_2half_slots_hy41_kernel<int32_t><<<grid_m, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(r0_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(r1_fp8.data_ptr()),
        reinterpret_cast<uint8_t*>(kv_rows_u8.data_ptr()),
        slot_mapping.data_ptr<int32_t>(),
        m_half,
        r0_sb,
        r1_sb,
        kv_rows_u8.stride(0),
        kv_rows_u8.size(0),
        static_cast<int32_t>(block_size),
        static_cast<int32_t>(block_stride_rows));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int kHalfThreads>
__global__ void __launch_bounds__(2 * kHalfThreads) per_token_fp8_quant_cat2_reg_bf16_hy41_kernel(
    const __nv_bfloat16* __restrict__ x_left_ptr,
    const __nv_bfloat16* __restrict__ x_right_ptr,
    uint2* __restrict__ out_fp8_vec8,
    float* __restrict__ scale_out_ptr,
    int64_t left_stride0,
    int64_t right_stride0) {
  constexpr int kThreads = 2 * kHalfThreads;
  constexpr int kWarps = kThreads / 32;
  static_assert((kThreads % 32) == 0 && kWarps <= 32, "kThreads must be a multiple of 32");
  __shared__ float smWarpMax[kWarps];
  __shared__ float smInvScale;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  const __nv_bfloat16* src_vec =
      (tx < kHalfThreads) ? (x_left_ptr + row * left_stride0 + tx * 8)
                          : (x_right_ptr + row * right_stride0 + (tx - kHalfThreads) * 8);

  float a0, a1, a2, a3, a4, a5, a6, a7;
  load_bf16x8_f32(src_vec, a0, a1, a2, a3, a4, a5, a6, a7);
  float amax = max_abs8_f32(a0, a1, a2, a3, a4, a5, a6, a7);

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) {
    smWarpMax[warp_id] = amax;
  }
  __syncthreads();

  if (warp_id == 0) {
    float rmax = (lane < kWarps) ? smWarpMax[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, mask));
    }
    if (lane == 0) {
      const float scale = isfinite(rmax) ? fmaxf(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
      scale_out_ptr[row] = scale;
      smInvScale = 1.0f / scale;
    }
  }
  __syncthreads();

  out_fp8_vec8[row * kThreads + tx] =
      pack_f32x8_to_fp8_u2(a0, a1, a2, a3, a4, a5, a6, a7, smInvScale);
}

__global__ void __launch_bounds__(256) per_token_fp8_quant_cat2_generic_bf16_hy41_kernel(
    const __nv_bfloat16* __restrict__ x_left_ptr,
    const __nv_bfloat16* __restrict__ x_right_ptr,
    uint2* __restrict__ out_fp8_vec8,
    float* __restrict__ scale_out_ptr,
    int64_t left_stride0,
    int64_t right_stride0,
    int32_t half_vec_cols) {
  __shared__ float smWarpMax[8];
  __shared__ float smInvScale;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int32_t vec_cols = 2 * half_vec_cols;

  const __nv_bfloat16* left_row = x_left_ptr + row * left_stride0;
  const __nv_bfloat16* right_row = x_right_ptr + row * right_stride0;

  float amax = 0.0f;
  for (int32_t vc = tx; vc < vec_cols; vc += 256) {
    const __nv_bfloat16* src =
        (vc < half_vec_cols) ? (left_row + vc * 8) : (right_row + (vc - half_vec_cols) * 8);
    float v0, v1, v2, v3, v4, v5, v6, v7;
    load_bf16x8_f32(src, v0, v1, v2, v3, v4, v5, v6, v7);
    amax = fmaxf(amax, max_abs8_f32(v0, v1, v2, v3, v4, v5, v6, v7));
  }

#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) {
    smWarpMax[warp_id] = amax;
  }
  __syncthreads();

  if (warp_id == 0) {
    float rmax = (lane < 8) ? smWarpMax[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, mask));
    }
    if (lane == 0) {
      const float scale = isfinite(rmax) ? fmaxf(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
      scale_out_ptr[row] = scale;
      smInvScale = 1.0f / scale;
    }
  }
  __syncthreads();

  const float inv_s = smInvScale;
  uint2* dst_row = out_fp8_vec8 + row * vec_cols;
  for (int32_t vc = tx; vc < vec_cols; vc += 256) {
    const __nv_bfloat16* src =
        (vc < half_vec_cols) ? (left_row + vc * 8) : (right_row + (vc - half_vec_cols) * 8);
    float v0, v1, v2, v3, v4, v5, v6, v7;
    load_bf16x8_f32(src, v0, v1, v2, v3, v4, v5, v6, v7);
    dst_row[vc] = pack_f32x8_to_fp8_u2(v0, v1, v2, v3, v4, v5, v6, v7, inv_s);
  }
}

void per_token_fp8_quant_cat2_bf16_hy41(
    const at::Tensor& x_left,
    const at::Tensor& x_right,
    at::Tensor& out_fp8,
    at::Tensor& scale_out) {
  const int64_t M = x_left.size(0);
  if (M <= 0) {
    return;
  }
  TORCH_CHECK(M <= INT32_MAX, "per_token_fp8_quant_cat2_bf16_hy41 gridDim.x overflow");
  const int64_t K_half = x_left.size(1);
  const int64_t K = 2 * K_half;
  TORCH_CHECK(x_left.is_cuda() && x_right.is_cuda() && out_fp8.is_cuda() && scale_out.is_cuda(),
              "per_token_fp8_quant_cat2_bf16_hy41 expects CUDA tensors");
  TORCH_CHECK(x_left.dim() == 2 && x_right.dim() == 2 &&
                  x_right.size(0) == M && x_right.size(1) == K_half &&
                  x_left.stride(1) == 1 && x_right.stride(1) == 1 &&
                  x_left.scalar_type() == at::kBFloat16 && x_right.scalar_type() == at::kBFloat16 &&
                  K_half >= 8 && (K_half & 7) == 0,
              "per_token_fp8_quant_cat2_bf16_hy41 expects row-contiguous BF16 [M, K_half] with K_half % 8 == 0");
  TORCH_CHECK(out_fp8.is_contiguous() && out_fp8.dim() == 2 &&
                  out_fp8.size(0) == M && out_fp8.size(1) == K &&
                  out_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) & 7u) == 0u,
              "per_token_fp8_quant_cat2_bf16_hy41 expects 8B-aligned contiguous FP8 [M, 2*K_half]");
  TORCH_CHECK(scale_out.is_contiguous() && scale_out.numel() == M &&
                  scale_out.scalar_type() == at::kFloat,
              "per_token_fp8_quant_cat2_bf16_hy41 expects contiguous float32 scale_out [M] or [M, 1]");

  const c10::cuda::CUDAGuard guard(x_left.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int grid_m = static_cast<unsigned int>(M);
  const __nv_bfloat16* l_ptr = reinterpret_cast<const __nv_bfloat16*>(x_left.data_ptr());
  const __nv_bfloat16* r_ptr = reinterpret_cast<const __nv_bfloat16*>(x_right.data_ptr());
  uint2* out_u2 = reinterpret_cast<uint2*>(out_fp8.data_ptr());
  float* sc_ptr = scale_out.data_ptr<float>();
  const int64_t l_stride0 = x_left.stride(0);
  const int64_t r_stride0 = x_right.stride(0);

  if (K_half == 256) {
    per_token_fp8_quant_cat2_reg_bf16_hy41_kernel<32><<<grid_m, 64, 0, stream>>>(
        l_ptr, r_ptr, out_u2, sc_ptr, l_stride0, r_stride0);
  } else if (K_half == 512) {
    per_token_fp8_quant_cat2_reg_bf16_hy41_kernel<64><<<grid_m, 128, 0, stream>>>(
        l_ptr, r_ptr, out_u2, sc_ptr, l_stride0, r_stride0);
  } else if (K_half == 768) {
    per_token_fp8_quant_cat2_reg_bf16_hy41_kernel<96><<<grid_m, 192, 0, stream>>>(
        l_ptr, r_ptr, out_u2, sc_ptr, l_stride0, r_stride0);
  } else if (K_half == 1536) {
    per_token_fp8_quant_cat2_reg_bf16_hy41_kernel<192><<<grid_m, 384, 0, stream>>>(
        l_ptr, r_ptr, out_u2, sc_ptr, l_stride0, r_stride0);
  } else {
    per_token_fp8_quant_cat2_generic_bf16_hy41_kernel<<<grid_m, 256, 0, stream>>>(
        l_ptr, r_ptr, out_u2, sc_ptr, l_stride0, r_stride0, static_cast<int32_t>(K_half >> 3));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ uint32_t cvt_fp8x2_scaled_bf16x2_rn_u32_hy41(uint16_t fp8x2, float ws) {
  const __half2_raw hr =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp8x2), __NV_E4M3);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
  const __nv_bfloat162 b = __floats2bfloat162_rn(__fmul_rn(f.x, ws), __fmul_rn(f.y, ws));
  return *reinterpret_cast<const uint32_t*>(&b);
}

__global__ void __launch_bounds__(128, 2) linear_w8a16_bf16round_res_bm64_bn64_3stage_hy41_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, K]
    const uint8_t* __restrict__ w_fp8_ptr,       // [N, K]
    const float* __restrict__ scale_ptr,         // [N] FP32
    const __nv_bfloat16* __restrict__ bias_ptr,  // optional [N] BF16 or nullptr
    const __nv_bfloat16* __restrict__ res_ptr,   // optional [M, N] BF16 or nullptr
    __nv_bfloat16* __restrict__ out_ptr,         // [M, N] BF16
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t x_stride_m,
    int64_t res_stride_m,
    int64_t out_stride_m,
    int32_t w_stride_n) {
  __shared__ __align__(16) W8A16Bm64Bn64Smem3Stage sm;
  __shared__ float smScale[64];

  const int n_base = static_cast<int>(blockIdx.x) * 64;
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;
  const int grp = lane >> 2;
  const int tig = lane & 3;
  const int m_warp = warp_id >> 1;
  const int n_warp = warp_id & 1;

  if (tx < 64) {
    smScale[tx] = (n_base + tx < N) ? __ldg(scale_ptr + n_base + tx) : 0.0f;
  }

  auto stage_tile = [&](int st, int k0) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 128 + tx;
      const int ar = idx >> 3;
      const int ac = idx & 7;
      const uint32_t dst_a =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smA[st][ar][ac ^ (ar & 7)]));
      if (m_base + ar < M) {
        cp_async_16b_pred(
            dst_a, x_ptr + static_cast<int64_t>(m_base + ar) * x_stride_m + k0 + ac * 8, 16);
      } else {
        cp_async_16b_pred(dst_a, x_ptr, 0);
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 128 + tx;
      const int wr = idx >> 2;
      const int wc = idx & 3;
      const uint32_t dst_w =
          static_cast<uint32_t>(__cvta_generic_to_shared(&sm.smW[st][wr][wc ^ w_swz4(wr)]));
      if (n_base + wr < N) {
        cp_async_16b_pred(
            dst_w, w_fp8_ptr + static_cast<int64_t>(n_base + wr) * w_stride_n + k0 + wc * 16, 16);
      } else {
        cp_async_16b_pred(dst_w, w_fp8_ptr, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
  float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
  float c02_0 = 0.0f, c02_1 = 0.0f, c02_2 = 0.0f, c02_3 = 0.0f;
  float c03_0 = 0.0f, c03_1 = 0.0f, c03_2 = 0.0f, c03_3 = 0.0f;
  float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
  float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;
  float c12_0 = 0.0f, c12_1 = 0.0f, c12_2 = 0.0f, c12_3 = 0.0f;
  float c13_0 = 0.0f, c13_1 = 0.0f, c13_2 = 0.0f, c13_3 = 0.0f;

  const int num_kt = K >> 6;
  if (num_kt > 0) stage_tile(0, 0);
  if (num_kt > 1) stage_tile(1, 64);
  const int ar0 = m_warp * 32 + (lane & 15);
  const int ar1 = ar0 + 16;
  const int a_c = lane >> 4;

#pragma unroll 1
  for (int kt = 0; kt < num_kt; ++kt) {
    const int cur = kt % 3;
    if (kt + 1 < num_kt) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();
    if (kt + 2 < num_kt) {
      stage_tile((kt + 2) % 3, (kt + 2) * 64);
    }

    const float ws0 = smScale[n_warp * 32 + 0 + grp];
    const float ws1 = smScale[n_warp * 32 + 8 + grp];
    const float ws2 = smScale[n_warp * 32 + 16 + grp];
    const float ws3 = smScale[n_warp * 32 + 24 + grp];

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
      ldmatrix_x4_b16(
          a0_0, a0_1, a0_2, a0_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar0][(ks * 2 + a_c) ^ (ar0 & 7)])));
      ldmatrix_x4_b16(
          a1_0, a1_1, a1_2, a1_3,
          static_cast<uint32_t>(
              __cvta_generic_to_shared(&sm.smA[cur][ar1][(ks * 2 + a_c) ^ (ar1 & 7)])));
#define HY41_BM64_STEP_BF16ROUND(NI)                                                             \
  do {                                                                                           \
    const int wr = n_warp * 32 + (NI) * 8 + grp;                                                 \
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&sm.smW[cur][wr][ks ^ w_swz4(wr)]);  \
    const uint32_t b0 = cvt_fp8x2_scaled_bf16x2_rn_u32_hy41(w16[tig], ws##NI);                   \
    const uint32_t b1 = cvt_fp8x2_scaled_bf16x2_rn_u32_hy41(w16[4 + tig], ws##NI);               \
    mma_m16n8k16_bf16_f32(c0##NI##_0, c0##NI##_1, c0##NI##_2, c0##NI##_3, a0_0, a0_1, a0_2, a0_3, b0, b1); \
    mma_m16n8k16_bf16_f32(c1##NI##_0, c1##NI##_1, c1##NI##_2, c1##NI##_3, a1_0, a1_1, a1_2, a1_3, b0, b1); \
  } while (0)
      HY41_BM64_STEP_BF16ROUND(0);
      HY41_BM64_STEP_BF16ROUND(1);
      HY41_BM64_STEP_BF16ROUND(2);
      HY41_BM64_STEP_BF16ROUND(3);
#undef HY41_BM64_STEP_BF16ROUND
    }
  }
  __syncthreads();

  uint4 (*smOut)[8] = reinterpret_cast<uint4 (*)[8]>(sm.smW);
  const int r0 = m_warp * 32 + grp;
#define HY41_BM64_OUT_BF16ROUND(NI)                                                              \
  do {                                                                                           \
    float2 b2f = make_float2(0.0f, 0.0f);                                                        \
    const int col = n_base + n_warp * 32 + (NI) * 8 + tig * 2;                                   \
    if (col + 1 < N && bias_ptr != nullptr) {                                                    \
      b2f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_ptr + col));        \
    }                                                                                            \
    auto add_res_pair = [&](int roff, float v0, float v1) -> __nv_bfloat162 {                    \
      float rx = 0.0f, ry = 0.0f;                                                                \
      if (res_ptr != nullptr && m_base + r0 + roff < M && col + 1 < N) {                         \
        const float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(           \
            res_ptr + static_cast<int64_t>(m_base + r0 + roff) * res_stride_m + col));           \
        rx = rf.x;                                                                               \
        ry = rf.y;                                                                               \
      }                                                                                          \
      return __floats2bfloat162_rn((v0 + b2f.x) + rx, (v1 + b2f.y) + ry);                        \
    };                                                                                           \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0][n_warp * 4 + (NI)])[tig] =                      \
        add_res_pair(0, c0##NI##_0, c0##NI##_1);                                                 \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 8][n_warp * 4 + (NI)])[tig] =                  \
        add_res_pair(8, c0##NI##_2, c0##NI##_3);                                                 \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 16][n_warp * 4 + (NI)])[tig] =                 \
        add_res_pair(16, c1##NI##_0, c1##NI##_1);                                                \
    reinterpret_cast<__nv_bfloat162*>(&smOut[r0 + 24][n_warp * 4 + (NI)])[tig] =                 \
        add_res_pair(24, c1##NI##_2, c1##NI##_3);                                                \
  } while (0)
  HY41_BM64_OUT_BF16ROUND(0);
  HY41_BM64_OUT_BF16ROUND(1);
  HY41_BM64_OUT_BF16ROUND(2);
  HY41_BM64_OUT_BF16ROUND(3);
#undef HY41_BM64_OUT_BF16ROUND
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 128 + tx;
    const int mr = idx >> 3;
    const int vc = idx & 7;
    if (m_base + mr < M && n_base + vc * 8 < N) {
      *reinterpret_cast<uint4*>(
          out_ptr + static_cast<int64_t>(m_base + mr) * out_stride_m + n_base + vc * 8) =
          smOut[mr][vc];
    }
  }
}

void linear_w8a16_bf16round_res_hy41(
    const at::Tensor& x,
    const at::Tensor& weight_fp8,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& residual,
    at::Tensor& out) {
  const int64_t M = x.size(0);
  if (M <= 0) {
    return;
  }
  const int64_t K = x.size(1);
  const int64_t N = weight_fp8.size(0);
  TORCH_CHECK(x.is_cuda() && weight_fp8.is_cuda() && weight_scale.is_cuda() && out.is_cuda(),
              "linear_w8a16_bf16round_res_hy41 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.scalar_type() == at::kBFloat16 &&
                  (x.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u,
              "linear_w8a16_bf16round_res_hy41 expects 16B-aligned BF16 x [M, K]");
  TORCH_CHECK(K >= 64 && (K & 63) == 0 && N >= 8 && (N & 7) == 0 &&
                  M <= INT32_MAX && ((M + 63) / 64) <= 65535 &&
                  N <= INT32_MAX && K <= INT32_MAX,
              "linear_w8a16_bf16round_res_hy41 requires K % 64 == 0, N % 8 == 0, and gridDim.y <= 65535");
  TORCH_CHECK(weight_fp8.dim() == 2 && weight_fp8.size(1) == K && weight_fp8.stride(1) == 1 &&
                  weight_fp8.stride(0) >= K && (weight_fp8.stride(0) & 15) == 0 &&
                  weight_fp8.stride(0) <= INT32_MAX &&
                  weight_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(weight_fp8.data_ptr()) & 15u) == 0u,
              "linear_w8a16_bf16round_res_hy41 expects 16B-aligned FP8 weight [N, K]");
  TORCH_CHECK(weight_scale.is_contiguous() && weight_scale.numel() == N &&
                  weight_scale.scalar_type() == at::kFloat,
              "linear_w8a16_bf16round_res_hy41 expects contiguous float32 weight_scale [N]");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N && out.stride(1) == 1 &&
                  (M == 1 || out.stride(0) >= N) &&
                  (out.stride(0) & 7) == 0 && out.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u,
              "linear_w8a16_bf16round_res_hy41 expects 16B-aligned non-overlapping BF16 out [M, N]");

  const __nv_bfloat16* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() && bias->numel() == N &&
                    bias->scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(bias->data_ptr()) & 3u) == 0u,
                "linear_w8a16_bf16round_res_hy41 expects BF16 bias [N]");
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
  }

  const __nv_bfloat16* res_ptr = nullptr;
  int64_t res_stride_m = 0;
  if (residual.has_value() && residual->defined()) {
    TORCH_CHECK(residual->is_cuda() && residual->dim() == 2 &&
                    residual->size(0) == M && residual->size(1) == N &&
                    residual->stride(1) == 1 && (residual->stride(0) & 7) == 0 &&
                    residual->scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(residual->data_ptr()) & 3u) == 0u,
                "linear_w8a16_bf16round_res_hy41 expects BF16 residual [M, N]");
    res_ptr = reinterpret_cast<const __nv_bfloat16*>(residual->data_ptr());
    res_stride_m = residual->stride(0);
  }

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned int>((N + 63) / 64),
                  static_cast<unsigned int>((M + 63) / 64));
  linear_w8a16_bf16round_res_bm64_bn64_3stage_hy41_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const uint8_t*>(weight_fp8.data_ptr()),
      weight_scale.data_ptr<float>(),
      bias_ptr,
      res_ptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int32_t>(M),
      static_cast<int32_t>(N),
      static_cast<int32_t>(K),
      x.stride(0),
      res_stride_m,
      out.stride(0),
      static_cast<int32_t>(weight_fp8.stride(0)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(192, 4) moe_gather_sum16_k1536_fp8_bf16_hy41_kernel(
    const uint2* __restrict__ w2_fp8_u2,
    const __nv_bfloat16* __restrict__ w2_scale_bf16,
    const int32_t* __restrict__ tok_pair_dst,
    uint4* __restrict__ out_u4,
    int64_t out_stride_u4) {
  __shared__ int32_t smDst[16];
  const int64_t m = blockIdx.x;
  const int tx = threadIdx.x;
  const int blk32 = tx >> 2;
  if (tx < 16) smDst[tx] = tok_pair_dst[m * 16 + tx];
  __syncthreads();

  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
  auto acc_fp8x8 = [&](uint2 v, float sc) {
    const __half2_raw hr0 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v.x & 0xFFFFu), __NV_E4M3);
    const __half2_raw hr1 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v.x >> 16), __NV_E4M3);
    const __half2_raw hr2 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v.y & 0xFFFFu), __NV_E4M3);
    const __half2_raw hr3 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v.y >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hr0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hr1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hr3));
    s0 = fmaf(f0.x, sc, s0); s1 = fmaf(f0.y, sc, s1);
    s2 = fmaf(f1.x, sc, s2); s3 = fmaf(f1.y, sc, s3);
    s4 = fmaf(f2.x, sc, s4); s5 = fmaf(f2.y, sc, s5);
    s6 = fmaf(f3.x, sc, s6); s7 = fmaf(f3.y, sc, s7);
  };

#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int32_t dst0 = smDst[2 * p];
    const int32_t dst1 = smDst[2 * p + 1];
    if (dst0 >= 0) {
      const uint2 v0 = moe_pf_ld_global_cs_u2(&w2_fp8_u2[static_cast<int64_t>(dst0) * 192 + tx]);
      const float sc0 = __bfloat162float(w2_scale_bf16[static_cast<int64_t>(dst0) * 48 + blk32]);
      acc_fp8x8(v0, sc0);
    }
    if (dst1 >= 0) {
      const uint2 v1 = moe_pf_ld_global_cs_u2(&w2_fp8_u2[static_cast<int64_t>(dst1) * 192 + tx]);
      const float sc1 = __bfloat162float(w2_scale_bf16[static_cast<int64_t>(dst1) * 48 + blk32]);
      acc_fp8x8(v1, sc1);
    }
  }
  uint4 ov;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
  ob[0] = __floats2bfloat162_rn(s0, s1);
  ob[1] = __floats2bfloat162_rn(s2, s3);
  ob[2] = __floats2bfloat162_rn(s4, s5);
  ob[3] = __floats2bfloat162_rn(s6, s7);
  out_u4[m * out_stride_u4 + tx] = ov;
}

void moe_prefill_w4a4_fp8buf_hy41(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w13_hum,
    const at::Tensor& s13_hum,
    const at::Tensor& gs13,
    const at::Tensor& w2_hum,
    const at::Tensor& s2_hum,
    const at::Tensor& gs2,
    at::Tensor& counts,
    at::Tensor& pad_starts,
    at::Tensor& pair_slots,
    at::Tensor& sorted_tok,
    at::Tensor& sorted_w,
    at::Tensor& tile_exp,
    at::Tensor& tile_moff,
    at::Tensor& meta,
    at::Tensor& a1_fp4,
    at::Tensor& a1_sf,
    at::Tensor& a1_gs,
    at::Tensor& a2_fp4,
    at::Tensor& a2_sf,
    at::Tensor& a2_gs,
    at::Tensor& buf_fp8,
    at::Tensor& buf_scale,
    at::Tensor& out,
    double swiglu_limit) {
  const int64_t M = x.size(0);
  if (M <= 0) return;
  TORCH_CHECK(x.is_cuda() && out.is_cuda() && w13_hum.is_cuda() && w2_hum.is_cuda() &&
                  buf_fp8.is_cuda() && buf_scale.is_cuda(),
              "moe_prefill_w4a4_fp8buf_hy41 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 1536 && x.stride(1) == 1 &&
                  x.stride(0) >= 1536 && (x.stride(0) & 7) == 0 &&
                  x.scalar_type() == at::kBFloat16 &&
                  out.dim() == 2 && out.size(0) == M && out.size(1) == 1536 &&
                  out.stride(1) == 1 && out.stride(0) >= 1536 && (out.stride(0) & 7) == 0 &&
                  out.scalar_type() == at::kBFloat16,
              "moe_prefill_w4a4_fp8buf_hy41 requires 16B-row-aligned [M, 1536] BF16 x & out");
  TORCH_CHECK(w13_hum.is_contiguous() && s13_hum.is_contiguous() && gs13.is_contiguous() &&
                  gs13.scalar_type() == at::kFloat && gs13.numel() >= 512 &&
                  w2_hum.is_contiguous() && s2_hum.is_contiguous() && gs2.is_contiguous() &&
                  gs2.scalar_type() == at::kFloat && gs2.numel() >= 512,
              "moe_prefill_w4a4_fp8buf_hy41 requires contiguous 512-expert Humming W4A16 weight tensors");
  const int32_t min_tiles = static_cast<int32_t>((M * 16 + 63) / 64 + 512);
  const int32_t max_tiles = static_cast<int32_t>(tile_exp.numel());
  const int32_t max_padded = static_cast<int32_t>(sorted_tok.numel());
  TORCH_CHECK(max_tiles >= min_tiles && tile_moff.numel() >= max_tiles &&
                  max_padded >= max_tiles * 64 && sorted_w.numel() >= max_padded &&
                  a1_fp4.is_contiguous() && a1_fp4.nbytes() >= static_cast<size_t>(M * 768) &&
                  a1_sf.is_contiguous() && a1_sf.nbytes() >= static_cast<size_t>(M * 96) &&
                  a1_gs.is_contiguous() && a1_gs.numel() >= M && a1_gs.scalar_type() == at::kFloat &&
                  a2_fp4.is_contiguous() && a2_fp4.nbytes() >= static_cast<size_t>(max_padded) * 384 &&
                  a2_sf.is_contiguous() && a2_sf.nbytes() >= static_cast<size_t>(max_padded) * 48 &&
                  a2_gs.is_contiguous() && a2_gs.numel() >= max_padded &&
                  a2_gs.scalar_type() == at::kFloat &&
                  buf_fp8.is_contiguous() && buf_fp8.nbytes() >= static_cast<size_t>(max_padded) * 1536 &&
                  buf_scale.is_contiguous() && buf_scale.scalar_type() == at::kBFloat16 &&
                  buf_scale.numel() >= static_cast<int64_t>(max_padded) * 48,
              "moe_prefill_w4a4_fp8buf_hy41 scratch capacity mismatch");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(out.data_ptr()) |
                reinterpret_cast<uintptr_t>(w13_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(s13_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(w2_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(s2_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(a1_fp4.data_ptr()) |
                reinterpret_cast<uintptr_t>(a1_sf.data_ptr()) |
                reinterpret_cast<uintptr_t>(a2_fp4.data_ptr()) |
                reinterpret_cast<uintptr_t>(a2_sf.data_ptr()) |
                reinterpret_cast<uintptr_t>(buf_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(buf_scale.data_ptr())) & 15u) == 0u,
              "moe_prefill_w4a4_fp8buf_hy41 requires 16B-aligned tensor pointers");

  build_moe_window_tiles_hy41(
      topk_ids, topk_weights, counts, pad_starts, pair_slots,
      sorted_tok, sorted_w, tile_exp, tile_moff, meta, 64);

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const float lim = static_cast<float>(swiglu_limit);

  nvfp4_perm_quant_k1536_hw_hy41_kernel<<<static_cast<unsigned int>(M), 96, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<uint2*>(a1_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(a1_sf.data_ptr()),
      a1_gs.data_ptr<float>(),
      x.stride(0));

  TORCH_CHECK(static_cast<int64_t>(max_tiles) * 12LL <= INT32_MAX,
              "moe_prefill_w4a4_fp8buf_hy41 gridDim.x overflow");
  const dim3 moe_fp8_grid(static_cast<unsigned int>(max_tiles) * 12u);

  moe_w4a4_bn128_hy41_kernel<1536, true><<<moe_fp8_grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(a1_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(a1_sf.data_ptr()),
      a1_gs.data_ptr<float>(),
      reinterpret_cast<const uint4*>(w13_hum.data_ptr()),
      reinterpret_cast<const uint8_t*>(s13_hum.data_ptr()),
      gs13.data_ptr<float>(),
      static_cast<int32_t>(gs13.numel() / 512),
      sorted_tok.data_ptr<int32_t>(),
      sorted_w.data_ptr<float>(),
      tile_exp.data_ptr<int32_t>(),
      tile_moff.data_ptr<int32_t>(),
      meta.data_ptr<int32_t>(),
      nullptr,
      reinterpret_cast<uint64_t*>(a2_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(a2_sf.data_ptr()),
      a2_gs.data_ptr<float>(),
      lim,
      nullptr,
      nullptr);

  moe_w4a4_bn128_hy41_kernel<768, false><<<moe_fp8_grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(a2_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(a2_sf.data_ptr()),
      a2_gs.data_ptr<float>(),
      reinterpret_cast<const uint4*>(w2_hum.data_ptr()),
      reinterpret_cast<const uint8_t*>(s2_hum.data_ptr()),
      gs2.data_ptr<float>(),
      static_cast<int32_t>(gs2.numel() / 512),
      sorted_tok.data_ptr<int32_t>(),
      sorted_w.data_ptr<float>(),
      tile_exp.data_ptr<int32_t>(),
      tile_moff.data_ptr<int32_t>(),
      meta.data_ptr<int32_t>(),
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      lim,
      reinterpret_cast<uint4*>(buf_fp8.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(buf_scale.data_ptr()));

  moe_gather_sum16_k1536_fp8_bf16_hy41_kernel<<<static_cast<unsigned int>(M), 192, 0, stream>>>(
      reinterpret_cast<const uint2*>(buf_fp8.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(buf_scale.data_ptr()),
      pair_slots.data_ptr<int32_t>(),
      reinterpret_cast<uint4*>(out.data_ptr()),
      out.stride(0) >> 3);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_prefill_w4a8_fp8buf_hy41(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w13_hum,
    const at::Tensor& s13_hum,
    const at::Tensor& gs13,
    const at::Tensor& w2_hum,
    const at::Tensor& s2_hum,
    const at::Tensor& gs2,
    at::Tensor& counts,
    at::Tensor& pad_starts,
    at::Tensor& pair_slots,
    at::Tensor& sorted_tok,
    at::Tensor& sorted_w,
    at::Tensor& tile_exp,
    at::Tensor& tile_moff,
    at::Tensor& meta,
    at::Tensor& a1_fp8,
    at::Tensor& a1_sfa32,
    at::Tensor& a2_fp8,
    at::Tensor& a2_sfa32,
    at::Tensor& buf_fp8,
    at::Tensor& buf_scale,
    at::Tensor& out,
    double swiglu_limit) {
  const int64_t M = x.size(0);
  if (M <= 0) return;
  TORCH_CHECK(x.is_cuda() && out.is_cuda() && w13_hum.is_cuda() && w2_hum.is_cuda() &&
                  buf_fp8.is_cuda() && buf_scale.is_cuda(),
              "moe_prefill_w4a8_fp8buf_hy41 requires CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 1536 && x.stride(1) == 1 &&
                  x.stride(0) >= 1536 && (x.stride(0) & 7) == 0 &&
                  x.scalar_type() == at::kBFloat16 &&
                  out.dim() == 2 && out.size(0) == M && out.size(1) == 1536 &&
                  out.stride(1) == 1 && out.stride(0) >= 1536 && (out.stride(0) & 7) == 0 &&
                  out.scalar_type() == at::kBFloat16,
              "moe_prefill_w4a8_fp8buf_hy41 requires 16B-row-aligned [M, 1536] BF16 x & out");
  TORCH_CHECK(w13_hum.is_contiguous() && s13_hum.is_contiguous() && gs13.is_contiguous() &&
                  gs13.scalar_type() == at::kFloat && gs13.numel() >= 512 &&
                  w2_hum.is_contiguous() && s2_hum.is_contiguous() && gs2.is_contiguous() &&
                  gs2.scalar_type() == at::kFloat && gs2.numel() >= 512,
              "moe_prefill_w4a8_fp8buf_hy41 requires contiguous 512-expert Humming W4A16 weight tensors");
  const int32_t min_tiles = static_cast<int32_t>((M * 16 + 63) / 64 + 512);
  const int32_t max_tiles = static_cast<int32_t>(tile_exp.numel());
  const int32_t max_padded = static_cast<int32_t>(sorted_tok.numel());
  TORCH_CHECK(max_tiles >= min_tiles && tile_moff.numel() >= max_tiles &&
                  max_padded >= max_tiles * 64 && sorted_w.numel() >= max_padded &&
                  a1_fp8.is_contiguous() && a1_fp8.nbytes() >= static_cast<size_t>(M * 1536) &&
                  a1_sfa32.is_contiguous() && a1_sfa32.nbytes() >= static_cast<size_t>(M * 48) &&
                  a2_fp8.is_contiguous() && a2_fp8.nbytes() >= static_cast<size_t>(max_padded) * 768 &&
                  a2_sfa32.is_contiguous() && a2_sfa32.nbytes() >= static_cast<size_t>(max_padded) * 24 &&
                  buf_fp8.is_contiguous() && buf_fp8.nbytes() >= static_cast<size_t>(max_padded) * 1536 &&
                  buf_scale.is_contiguous() && buf_scale.scalar_type() == at::kBFloat16 &&
                  buf_scale.numel() >= static_cast<int64_t>(max_padded) * 48,
              "moe_prefill_w4a8_fp8buf_hy41 scratch capacity mismatch");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(out.data_ptr()) |
                reinterpret_cast<uintptr_t>(w13_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(s13_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(w2_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(s2_hum.data_ptr()) |
                reinterpret_cast<uintptr_t>(a1_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(a1_sfa32.data_ptr()) |
                reinterpret_cast<uintptr_t>(a2_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(a2_sfa32.data_ptr()) |
                reinterpret_cast<uintptr_t>(buf_fp8.data_ptr()) |
                reinterpret_cast<uintptr_t>(buf_scale.data_ptr())) & 15u) == 0u,
              "moe_prefill_w4a8_fp8buf_hy41 requires 16B-aligned tensor pointers");

  build_moe_window_tiles_hy41(
      topk_ids, topk_weights, counts, pad_starts, pair_slots,
      sorted_tok, sorted_w, tile_exp, tile_moff, meta, 64);

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const float lim = static_cast<float>(swiglu_limit);

  mxfp8_32_perm_quant_k1536_hw_hy41_kernel<<<static_cast<unsigned int>(M), 96, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<uint4*>(a1_fp8.data_ptr()),
      reinterpret_cast<uint8_t*>(a1_sfa32.data_ptr()),
      x.stride(0));

  TORCH_CHECK(static_cast<int64_t>(max_tiles) * 12LL <= INT32_MAX,
              "moe_prefill_w4a8_fp8buf_hy41 gridDim.x overflow");
  const dim3 moe_fp8_grid(static_cast<unsigned int>(max_tiles) * 12u);

  moe_w4a8_mxf8_1x_bn128_hy41_kernel<1536, true><<<moe_fp8_grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(a1_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(a1_sfa32.data_ptr()),
      reinterpret_cast<const uint4*>(w13_hum.data_ptr()),
      reinterpret_cast<const uint8_t*>(s13_hum.data_ptr()),
      gs13.data_ptr<float>(),
      static_cast<int32_t>(gs13.numel() / 512),
      sorted_tok.data_ptr<int32_t>(),
      sorted_w.data_ptr<float>(),
      tile_exp.data_ptr<int32_t>(),
      tile_moff.data_ptr<int32_t>(),
      meta.data_ptr<int32_t>(),
      nullptr,
      reinterpret_cast<uint4*>(a2_fp8.data_ptr()),
      reinterpret_cast<uint8_t*>(a2_sfa32.data_ptr()),
      lim,
      nullptr,
      nullptr);

  moe_w4a8_mxf8_1x_bn128_hy41_kernel<768, false><<<moe_fp8_grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(a2_fp8.data_ptr()),
      reinterpret_cast<const uint8_t*>(a2_sfa32.data_ptr()),
      reinterpret_cast<const uint4*>(w2_hum.data_ptr()),
      reinterpret_cast<const uint8_t*>(s2_hum.data_ptr()),
      gs2.data_ptr<float>(),
      static_cast<int32_t>(gs2.numel() / 512),
      sorted_tok.data_ptr<int32_t>(),
      sorted_w.data_ptr<float>(),
      tile_exp.data_ptr<int32_t>(),
      tile_moff.data_ptr<int32_t>(),
      meta.data_ptr<int32_t>(),
      nullptr,
      nullptr,
      nullptr,
      lim,
      reinterpret_cast<uint4*>(buf_fp8.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(buf_scale.data_ptr()));

  moe_gather_sum16_k1536_fp8_bf16_hy41_kernel<<<static_cast<unsigned int>(M), 192, 0, stream>>>(
      reinterpret_cast<const uint2*>(buf_fp8.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(buf_scale.data_ptr()),
      pair_slots.data_ptr<int32_t>(),
      reinterpret_cast<uint4*>(out.data_ptr()),
      out.stride(0) >> 3);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =============================================================================
// Wave 18 Phase 3: Official INT4+FP8 Reference-Aligned SM121 m16n8k32 W8A8 Ops
//   1. linear_w8a8_ptpc_res_bf16_hy41: Fused beta=1 BF16 residual W8A8 GEMM
//      (eliminates 9.0 MiB LatentUp BF16 dequant + 0 B temp residual scratch)
//   2. mla_uk_cat_w8a8_bf16_hy41: 12L Sparse MLA W_UK [H,512,192] W8A8 + q_pe cat
//   3. mla_uv_w8a8_bf16_hy41:     12L Sparse MLA W_UV [H,256,512] W8A8
// =============================================================================

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32_hy41(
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
  constexpr uint32_t kUe8m0One4 = 0x7F7F7F7Fu;  // UE8M0 127 => 2^(127-127) = 1.0f
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(kUe8m0One4), "r"(kUe8m0One4));
}

__global__ void __launch_bounds__(256, 2) linear_w8a8_ptpc_res_bf16_hy41_kernel(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias_ptr,
    const __nv_bfloat16* res_ptr,
    __nv_bfloat16* out_ptr,
    int32_t M,
    int32_t N,
    int32_t K,
    uint32_t n_tiles,
    int64_t x_s0,
    int64_t w_s0,
    int64_t res_s0,
    int64_t out_s0) {
  __shared__ __align__(16) uint4 smA[3][64][4];
  __shared__ __align__(16) uint4 smW[3][128][4];
  __shared__ float smScaleA[64];
  __shared__ float smScaleW[128];
  __shared__ float smBias[128];

  const uint32_t bid = blockIdx.x;
  const uint32_t m_tile = bid / n_tiles;
  const uint32_t n_tile = bid - m_tile * n_tiles;
  const int32_t m_base = static_cast<int32_t>(m_tile) * 64;
  const int32_t n_base = static_cast<int32_t>(n_tile) * 128;

  const int tx = static_cast<int>(threadIdx.x);
  const int wid = tx >> 5;
  const int lane = tx & 31;
  const int wm = wid >> 2;
  const int wn = wid & 3;
  const int gid = lane >> 2;
  const int tid = lane & 3;

  if (tx < 64) {
    const int32_t gm = m_base + tx;
    smScaleA[tx] = (gm < M) ? x_scale[gm] : 0.0f;
  }
  if (tx < 128) {
    const int32_t gn = n_base + tx;
    smScaleW[tx] = (gn < N) ? w_scale[gn] : 0.0f;
    smBias[tx] = (bias_ptr != nullptr && gn < N) ? __bfloat162float(bias_ptr[gn]) : 0.0f;
  }

  const int k_steps = K >> 6;
  auto issue_stage = [&](int stg, int ko) {
    const int ar = tx >> 2;
    const int aq = tx & 3;
    const int32_t gm_a = m_base + ar;
    const bool pred_a = (gm_a < M);
    moe_pf_cp_async16_zfill(
        &smA[stg][ar][aq ^ ((ar >> 1) & 3)],
        x_fp8 + (pred_a ? static_cast<int64_t>(gm_a) * x_s0 : 0) + ko * 64 + aq * 16,
        pred_a);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tx;
      const int wr = idx >> 2;
      const int wq = idx & 3;
      const int32_t gn_w = n_base + wr;
      const bool pred_w = (gn_w < N);
      moe_pf_cp_async16_zfill(
          &smW[stg][wr][wq ^ ((wr >> 1) & 3)],
          w_fp8 + (pred_w ? static_cast<int64_t>(gn_w) * w_s0 : 0) + ko * 64 + wq * 16,
          pred_w);
    }
    moe_pf_cp_async_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  issue_stage(0, 0);
  if (k_steps > 1) issue_stage(1, 1);

#pragma unroll 1
  for (int ko = 0; ko < k_steps; ++ko) {
    const int cur = ko % 3;
    if (ko + 1 < k_steps) moe_pf_cp_async_wait<1>();
    else moe_pf_cp_async_wait<0>();
    __syncthreads();
    if (ko + 2 < k_steps) issue_stage((ko + 2) % 3, ko + 2);

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int q0 = 2 * ks;
      const int q1 = 2 * ks + 1;
      uint32_t a_frag[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = 32 * wm + 16 * mi + gid;
        const int r1 = r0 + 8;
        a_frag[mi][0] = reinterpret_cast<const uint32_t*>(&smA[cur][r0][q0 ^ ((r0 >> 1) & 3)])[tid];
        a_frag[mi][1] = reinterpret_cast<const uint32_t*>(&smA[cur][r1][q0 ^ ((r1 >> 1) & 3)])[tid];
        a_frag[mi][2] = reinterpret_cast<const uint32_t*>(&smA[cur][r0][q1 ^ ((r0 >> 1) & 3)])[tid];
        a_frag[mi][3] = reinterpret_cast<const uint32_t*>(&smA[cur][r1][q1 ^ ((r1 >> 1) & 3)])[tid];
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int wr = 32 * wn + 8 * ni + gid;
        const uint32_t b0 =
            reinterpret_cast<const uint32_t*>(&smW[cur][wr][q0 ^ ((wr >> 1) & 3)])[tid];
        const uint32_t b1 =
            reinterpret_cast<const uint32_t*>(&smW[cur][wr][q1 ^ ((wr >> 1) & 3)])[tid];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_m16n8k32_e4m3_f32_hy41(
              acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
              b0, b1);
        }
      }
    }
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = 32 * wm + 16 * mi + gid;
    const int r1 = r0 + 8;
    const int32_t gm0 = m_base + r0;
    const int32_t gm1 = m_base + r1;
    const float sa0 = smScaleA[r0];
    const float sa1 = smScaleA[r1];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int col = 32 * wn + 8 * ni + 2 * tid;
      const int32_t gn = n_base + col;
      if (gn + 1 < N) {
        const float sw0 = smScaleW[col];
        const float sw1 = smScaleW[col + 1];
        const float b0 = smBias[col];
        const float b1 = smBias[col + 1];
        if (gm0 < M) {
          const float2 rf0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(res_ptr + static_cast<int64_t>(gm0) * res_s0 + gn));
          const float v0 = fmaf(acc[mi][ni][0], sa0 * sw0, b0 + rf0.x);
          const float v1 = fmaf(acc[mi][ni][1], sa0 * sw1, b1 + rf0.y);
          *reinterpret_cast<__nv_bfloat162*>(out_ptr + static_cast<int64_t>(gm0) * out_s0 + gn) =
              __floats2bfloat162_rn(v0, v1);
        }
        if (gm1 < M) {
          const float2 rf1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(res_ptr + static_cast<int64_t>(gm1) * res_s0 + gn));
          const float v0 = fmaf(acc[mi][ni][2], sa1 * sw0, b0 + rf1.x);
          const float v1 = fmaf(acc[mi][ni][3], sa1 * sw1, b1 + rf1.y);
          *reinterpret_cast<__nv_bfloat162*>(out_ptr + static_cast<int64_t>(gm1) * out_s0 + gn) =
              __floats2bfloat162_rn(v0, v1);
        }
      }
    }
  }
}

__device__ __forceinline__ bool all_finite8_f32_hy41(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
  return isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3) &&
         isfinite(v4) && isfinite(v5) && isfinite(v6) && isfinite(v7);
}

static inline bool ranges_disjoint_hy41(
    uintptr_t a_beg, uintptr_t a_end, uintptr_t b_beg, uintptr_t b_end) {
  return a_end <= b_beg || b_end <= a_beg;
}

void linear_w8a8_ptpc_res_bf16_hy41(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& weight_fp8,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& residual,
    at::Tensor& out) {
  TORCH_CHECK(x_fp8.dim() == 2 && weight_fp8.dim() == 2,
              "linear_w8a8_ptpc_res_bf16_hy41 requires 2D x_fp8 and weight_fp8");
  const int64_t M = x_fp8.size(0);
  if (M <= 0) return;
  TORCH_CHECK(x_fp8.is_cuda() && x_scale.is_cuda() && weight_fp8.is_cuda() &&
                  weight_scale.is_cuda() && out.is_cuda(),
              "linear_w8a8_ptpc_res_bf16_hy41 requires CUDA tensors");
  const auto dev = x_fp8.device();
  TORCH_CHECK(x_scale.device() == dev && weight_fp8.device() == dev &&
                  weight_scale.device() == dev && out.device() == dev,
              "linear_w8a8_ptpc_res_bf16_hy41 requires all tensors on the same CUDA device");
  const int64_t K = x_fp8.size(1);
  const int64_t N = weight_fp8.size(0);
  TORCH_CHECK(K >= 64 && (K & 63) == 0 && N >= 16 && (N & 15) == 0 &&
                  M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX,
              "linear_w8a8_ptpc_res_bf16_hy41 requires K % 64 == 0 and N % 16 == 0");
  TORCH_CHECK(x_fp8.dim() == 2 && x_fp8.stride(1) == 1 && x_fp8.stride(0) >= 0 &&
                  (M == 1 || x_fp8.stride(0) >= K) && (x_fp8.stride(0) & 15) == 0 &&
                  x_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(x_fp8.data_ptr()) & 15u) == 0u,
              "linear_w8a8_ptpc_res_bf16_hy41 expects 16B-aligned FP8 x_fp8 [M, K]");
  TORCH_CHECK(x_scale.is_contiguous() && x_scale.numel() == M &&
                  x_scale.scalar_type() == at::kFloat &&
                  (reinterpret_cast<uintptr_t>(x_scale.data_ptr()) & 3u) == 0u,
              "linear_w8a8_ptpc_res_bf16_hy41 expects 4B-aligned contiguous float32 x_scale [M]");
  TORCH_CHECK(weight_fp8.dim() == 2 && weight_fp8.size(1) == K && weight_fp8.stride(1) == 1 &&
                  weight_fp8.stride(0) >= K && (weight_fp8.stride(0) & 15) == 0 &&
                  weight_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(weight_fp8.data_ptr()) & 15u) == 0u,
              "linear_w8a8_ptpc_res_bf16_hy41 expects 16B-aligned FP8 weight_fp8 [N, K]");
  TORCH_CHECK(weight_scale.is_contiguous() && weight_scale.numel() == N &&
                  weight_scale.scalar_type() == at::kFloat &&
                  (reinterpret_cast<uintptr_t>(weight_scale.data_ptr()) & 3u) == 0u,
              "linear_w8a8_ptpc_res_bf16_hy41 expects 4B-aligned contiguous float32 weight_scale [N]");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N &&
                  out.stride(1) == 1 && out.stride(0) >= 0 &&
                  (M == 1 || out.stride(0) >= N) &&
                  (out.stride(0) & 7) == 0 && out.scalar_type() == at::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u,
              "linear_w8a8_ptpc_res_bf16_hy41 expects 16B-aligned non-overlapping BF16 out [M, N]");

  const at::Tensor& res_t =
      (residual.has_value() && residual->defined()) ? *residual : out;
  if (&res_t != &out) {
    TORCH_CHECK(res_t.is_cuda() && res_t.device() == dev &&
                    res_t.dim() == 2 && res_t.size(0) == M && res_t.size(1) == N &&
                    res_t.stride(1) == 1 && res_t.stride(0) >= 0 &&
                    (M == 1 || res_t.stride(0) >= N) &&
                    (res_t.stride(0) & 7) == 0 && res_t.scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(res_t.data_ptr()) & 15u) == 0u,
                "linear_w8a8_ptpc_res_bf16_hy41 expects 16B-aligned BF16 residual [M, N]");
  }

  const uintptr_t out_beg = reinterpret_cast<uintptr_t>(out.data_ptr());
  const uintptr_t out_end =
      out_beg + ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(out.stride(0)) : 0u) +
                 static_cast<size_t>(N)) *
                    sizeof(__nv_bfloat16);
  if (&res_t != &out) {
    const uintptr_t res_beg = reinterpret_cast<uintptr_t>(res_t.data_ptr());
    const uintptr_t res_end =
        res_beg + ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(res_t.stride(0)) : 0u) +
                   static_cast<size_t>(N)) *
                      sizeof(__nv_bfloat16);
    TORCH_CHECK(ranges_disjoint_hy41(res_beg, res_end, out_beg, out_end),
                "linear_w8a8_ptpc_res_bf16_hy41 explicit residual must be disjoint from out (pass residual=None for in-place)");
  }

  const uintptr_t x_beg = reinterpret_cast<uintptr_t>(x_fp8.data_ptr());
  const uintptr_t x_end =
      x_beg + ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(x_fp8.stride(0)) : 0u) +
               static_cast<size_t>(K));
  const uintptr_t xs_beg = reinterpret_cast<uintptr_t>(x_scale.data_ptr());
  const uintptr_t xs_end = xs_beg + static_cast<size_t>(M) * sizeof(float);
  const uintptr_t w_beg = reinterpret_cast<uintptr_t>(weight_fp8.data_ptr());
  const uintptr_t w_end =
      w_beg + ((N > 1 ? static_cast<size_t>(N - 1) * static_cast<size_t>(weight_fp8.stride(0)) : 0u) +
               static_cast<size_t>(K));
  const uintptr_t ws_beg = reinterpret_cast<uintptr_t>(weight_scale.data_ptr());
  const uintptr_t ws_end = ws_beg + static_cast<size_t>(N) * sizeof(float);
  TORCH_CHECK(ranges_disjoint_hy41(out_beg, out_end, x_beg, x_end) &&
                  ranges_disjoint_hy41(out_beg, out_end, xs_beg, xs_end) &&
                  ranges_disjoint_hy41(out_beg, out_end, w_beg, w_end) &&
                  ranges_disjoint_hy41(out_beg, out_end, ws_beg, ws_end),
              "linear_w8a8_ptpc_res_bf16_hy41 out must not alias read-only inputs or weights");

  const __nv_bfloat16* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->device() == dev &&
                    bias->is_contiguous() && bias->numel() == N &&
                    bias->scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(bias->data_ptr()) & 1u) == 0u,
                "linear_w8a8_ptpc_res_bf16_hy41 expects contiguous BF16 bias [N]");
    const uintptr_t b_beg = reinterpret_cast<uintptr_t>(bias->data_ptr());
    const uintptr_t b_end = b_beg + static_cast<size_t>(N) * sizeof(__nv_bfloat16);
    TORCH_CHECK(ranges_disjoint_hy41(out_beg, out_end, b_beg, b_end),
                "linear_w8a8_ptpc_res_bf16_hy41 out must not alias bias");
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
  }

  const int64_t m_tiles = (M + 63) / 64;
  const int64_t n_tiles = (N + 127) / 128;
  TORCH_CHECK(m_tiles * n_tiles <= INT32_MAX,
              "linear_w8a8_ptpc_res_bf16_hy41 1D grid exceeds INT32_MAX");

  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  linear_w8a8_ptpc_res_bf16_hy41_kernel<<<
      static_cast<unsigned int>(m_tiles * n_tiles), 256, 0, stream>>>(
      static_cast<const uint8_t*>(x_fp8.data_ptr()),
      x_scale.data_ptr<float>(),
      static_cast<const uint8_t*>(weight_fp8.data_ptr()),
      weight_scale.data_ptr<float>(),
      bias_ptr,
      reinterpret_cast<const __nv_bfloat16*>(res_t.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int32_t>(M),
      static_cast<int32_t>(N),
      static_cast<int32_t>(K),
      static_cast<uint32_t>(n_tiles),
      x_fp8.stride(0),
      weight_fp8.stride(0),
      res_t.stride(0),
      out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(128, 8) mla_q_nope_fp8_cat_pe_hy41_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,  // [M, H, 256]
    uint2* __restrict__ q_nope_fp8_u2,        // [M * H, 24] (192 E4M3 bytes/row)
    float* __restrict__ q_scale_out,          // [M * H]
    __nv_bfloat16* __restrict__ out_q_cat,    // [M * H, 576]
    int64_t total_mh,
    int32_t H,
    int64_t q_s_m,
    int64_t q_s_h) {
  const int tx = static_cast<int>(threadIdx.x);
  const int wid = tx >> 5;
  const int lane = tx & 31;
  const int64_t mh = static_cast<int64_t>(blockIdx.x) * 4 + wid;
  if (mh >= total_mh) return;

  const int64_t m = mh / H;
  const int64_t h = mh - m * H;
  const __nv_bfloat16* src = q_ptr + m * q_s_m + h * q_s_h + lane * 8;

  float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f, v4 = 0.f, v5 = 0.f, v6 = 0.f, v7 = 0.f;
  float amax = 0.0f;
  bool lane_finite = true;
  if (lane < 24) {
    load_bf16x8_f32(src, v0, v1, v2, v3, v4, v5, v6, v7);
    lane_finite = all_finite8_f32_hy41(v0, v1, v2, v3, v4, v5, v6, v7);
    amax = max_abs8_f32(v0, v1, v2, v3, v4, v5, v6, v7);
  } else {
    *reinterpret_cast<uint4*>(out_q_cat + mh * 576 + 512 + (lane - 24) * 8) =
        *reinterpret_cast<const uint4*>(src);
  }

  const bool row_finite = __all_sync(0xffffffffu, lane_finite);
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  const float scale = (row_finite && isfinite(amax)) ? fmaxf(amax * (1.0f / 448.0f), 1e-12f) : 1.0f;
  if (lane == 0) {
    q_scale_out[mh] = scale;
  }
  if (lane < 24) {
    q_nope_fp8_u2[mh * 24 + lane] =
        pack_f32x8_to_fp8_u2(v0, v1, v2, v3, v4, v5, v6, v7, 1.0f / scale);
  }
}

__global__ void __launch_bounds__(256, 2) mla_uk_w8a8_bm64_bn128_hy41_kernel(
    const uint8_t* __restrict__ q_nope_fp8,  // [M, H, 192] contiguous
    const float* __restrict__ q_scale,       // [M, H] contiguous
    const uint8_t* __restrict__ w_uk_fp8,    // [H, 512, 192] contiguous
    const float* __restrict__ w_uk_scale,    // [H, 512] contiguous
    __nv_bfloat16* __restrict__ out_q_cat,   // [M, H, 576] contiguous
    int32_t M,
    int32_t H) {
  __shared__ __align__(16) uint4 smA[3][64][4];
  __shared__ __align__(16) uint4 smW[3][128][4];
  __shared__ float smScaleA[64];
  __shared__ float smScaleW[128];

  const uint32_t bid = blockIdx.x;
  const int32_t m_base = static_cast<int32_t>(bid >> 2) * 64;
  const int32_t n_base = static_cast<int32_t>(bid & 3u) * 128;
  const int32_t h = static_cast<int32_t>(blockIdx.y);

  const int tx = static_cast<int>(threadIdx.x);
  const int wid = tx >> 5;
  const int lane = tx & 31;
  const int wm = wid >> 2;
  const int wn = wid & 3;
  const int gid = lane >> 2;
  const int tid = lane & 3;

  if (tx < 64) {
    const int32_t gm = m_base + tx;
    smScaleA[tx] = (gm < M) ? q_scale[static_cast<int64_t>(gm) * H + h] : 0.0f;
  }
  if (tx < 128) {
    smScaleW[tx] = w_uk_scale[static_cast<int64_t>(h) * 512 + n_base + tx];
  }

  const uint8_t* w_head = w_uk_fp8 + static_cast<int64_t>(h) * (512 * 192);
  auto issue_stage = [&](int stg, int ko) {
    const int ar = tx >> 2;
    const int aq = tx & 3;
    const int32_t gm_a = m_base + ar;
    const bool pred_a = (gm_a < M);
    moe_pf_cp_async16_zfill(
        &smA[stg][ar][aq ^ ((ar >> 1) & 3)],
        q_nope_fp8 + (pred_a ? (static_cast<int64_t>(gm_a) * H + h) * 192 : 0) + ko * 64 + aq * 16,
        pred_a);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tx;
      const int wr = idx >> 2;
      const int wq = idx & 3;
      moe_pf_cp_async16_zfill(
          &smW[stg][wr][wq ^ ((wr >> 1) & 3)],
          w_head + static_cast<int64_t>(n_base + wr) * 192 + ko * 64 + wq * 16,
          true);
    }
    moe_pf_cp_async_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  issue_stage(0, 0);
  issue_stage(1, 1);

#pragma unroll 1
  for (int ko = 0; ko < 3; ++ko) {
    const int cur = ko;
    if (ko + 1 < 3) moe_pf_cp_async_wait<1>();
    else moe_pf_cp_async_wait<0>();
    __syncthreads();
    if (ko + 2 < 3) issue_stage(2, 2);

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int q0 = 2 * ks;
      const int q1 = 2 * ks + 1;
      uint32_t a_frag[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = 32 * wm + 16 * mi + gid;
        const int r1 = r0 + 8;
        a_frag[mi][0] = reinterpret_cast<const uint32_t*>(&smA[cur][r0][q0 ^ ((r0 >> 1) & 3)])[tid];
        a_frag[mi][1] = reinterpret_cast<const uint32_t*>(&smA[cur][r1][q0 ^ ((r1 >> 1) & 3)])[tid];
        a_frag[mi][2] = reinterpret_cast<const uint32_t*>(&smA[cur][r0][q1 ^ ((r0 >> 1) & 3)])[tid];
        a_frag[mi][3] = reinterpret_cast<const uint32_t*>(&smA[cur][r1][q1 ^ ((r1 >> 1) & 3)])[tid];
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int wr = 32 * wn + 8 * ni + gid;
        const uint32_t b0 =
            reinterpret_cast<const uint32_t*>(&smW[cur][wr][q0 ^ ((wr >> 1) & 3)])[tid];
        const uint32_t b1 =
            reinterpret_cast<const uint32_t*>(&smW[cur][wr][q1 ^ ((wr >> 1) & 3)])[tid];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_m16n8k32_e4m3_f32_hy41(
              acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
              b0, b1);
        }
      }
    }
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = 32 * wm + 16 * mi + gid;
    const int r1 = r0 + 8;
    const int32_t gm0 = m_base + r0;
    const int32_t gm1 = m_base + r1;
    const float sa0 = smScaleA[r0];
    const float sa1 = smScaleA[r1];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int col = 32 * wn + 8 * ni + 2 * tid;
      const int32_t gn = n_base + col;
      const float sw0 = smScaleW[col];
      const float sw1 = smScaleW[col + 1];
      if (gm0 < M) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_q_cat + (static_cast<int64_t>(gm0) * H + h) * 576 + gn) =
            __floats2bfloat162_rn(acc[mi][ni][0] * (sa0 * sw0), acc[mi][ni][1] * (sa0 * sw1));
      }
      if (gm1 < M) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_q_cat + (static_cast<int64_t>(gm1) * H + h) * 576 + gn) =
            __floats2bfloat162_rn(acc[mi][ni][2] * (sa1 * sw0), acc[mi][ni][3] * (sa1 * sw1));
      }
    }
  }
}

void mla_uk_cat_w8a8_bf16_hy41(
    const at::Tensor& q,
    const at::Tensor& w_uk_fp8,
    const at::Tensor& w_uk_scale,
    at::Tensor& scratch_u8,
    at::Tensor& out_q_cat) {
  TORCH_CHECK(q.dim() == 3, "mla_uk_cat_w8a8_bf16_hy41 requires 3D q [M, H, 256]");
  const int64_t M = q.size(0);
  if (M <= 0) return;
  const int64_t H = q.size(1);
  TORCH_CHECK(q.is_cuda() && w_uk_fp8.is_cuda() && w_uk_scale.is_cuda() &&
                  scratch_u8.is_cuda() && out_q_cat.is_cuda(),
              "mla_uk_cat_w8a8_bf16_hy41 requires CUDA tensors");
  const auto dev = q.device();
  TORCH_CHECK(w_uk_fp8.device() == dev && w_uk_scale.device() == dev &&
                  scratch_u8.device() == dev && out_q_cat.device() == dev,
              "mla_uk_cat_w8a8_bf16_hy41 requires all tensors on the same CUDA device");
  TORCH_CHECK(M <= INT32_MAX && H > 0 && H <= 65535,
              "mla_uk_cat_w8a8_bf16_hy41 M/H out of bounds");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 256 && q.stride(2) == 1 &&
                  q.stride(0) >= 0 && q.stride(1) >= 0 &&
                  q.scalar_type() == at::kBFloat16 &&
                  (q.stride(0) & 7) == 0 && (q.stride(1) & 7) == 0,
              "mla_uk_cat_w8a8_bf16_hy41 expects 16B-aligned BF16 q [M, H, 256]");
  TORCH_CHECK(w_uk_fp8.is_contiguous() && w_uk_fp8.dim() == 3 &&
                  w_uk_fp8.size(0) == H && w_uk_fp8.size(1) == 512 && w_uk_fp8.size(2) == 192 &&
                  w_uk_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "mla_uk_cat_w8a8_bf16_hy41 expects contiguous FP8 w_uk_fp8 [H, 512, 192]");
  TORCH_CHECK(w_uk_scale.is_contiguous() && w_uk_scale.dim() == 2 &&
                  w_uk_scale.size(0) == H && w_uk_scale.size(1) == 512 &&
                  w_uk_scale.scalar_type() == at::kFloat,
              "mla_uk_cat_w8a8_bf16_hy41 expects contiguous FP32 w_uk_scale [H, 512]");
  const size_t mh_sz = static_cast<size_t>(M) * static_cast<size_t>(H);
  const size_t fp8_bytes = mh_sz * 192u;
  const size_t fp8_off = (fp8_bytes + 15u) & ~size_t{15u};
  const size_t sc_bytes = mh_sz * sizeof(float);
  const size_t need_scr_bytes = fp8_off + sc_bytes;
  TORCH_CHECK(scratch_u8.is_contiguous() && scratch_u8.nbytes() >= need_scr_bytes,
              "mla_uk_cat_w8a8_bf16_hy41 scratch_u8 capacity mismatch");
  TORCH_CHECK(out_q_cat.is_contiguous() && out_q_cat.dim() == 3 &&
                  out_q_cat.size(0) == M && out_q_cat.size(1) == H && out_q_cat.size(2) == 576 &&
                  out_q_cat.scalar_type() == at::kBFloat16,
              "mla_uk_cat_w8a8_bf16_hy41 expects contiguous BF16 out_q_cat [M, H, 576]");

  const uintptr_t q_beg = reinterpret_cast<uintptr_t>(q.data_ptr());
  const uintptr_t q_end =
      q_beg + ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(q.stride(0)) : 0u) +
               (H > 1 ? static_cast<size_t>(H - 1) * static_cast<size_t>(q.stride(1)) : 0u) + 256u) *
                  sizeof(__nv_bfloat16);
  const uintptr_t w_beg = reinterpret_cast<uintptr_t>(w_uk_fp8.data_ptr());
  const uintptr_t w_end = w_beg + static_cast<size_t>(H) * 512u * 192u;
  const uintptr_t ws_beg = reinterpret_cast<uintptr_t>(w_uk_scale.data_ptr());
  const uintptr_t ws_end = ws_beg + static_cast<size_t>(H) * 512u * sizeof(float);
  const uintptr_t scr_beg = reinterpret_cast<uintptr_t>(scratch_u8.data_ptr());
  const uintptr_t scr_end = scr_beg + need_scr_bytes;
  const uintptr_t uk_out_beg = reinterpret_cast<uintptr_t>(out_q_cat.data_ptr());
  const uintptr_t uk_out_end = uk_out_beg + mh_sz * 1152u;
  TORCH_CHECK(ranges_disjoint_hy41(scr_beg, scr_end, uk_out_beg, uk_out_end) &&
                  ranges_disjoint_hy41(scr_beg, scr_end, q_beg, q_end) &&
                  ranges_disjoint_hy41(scr_beg, scr_end, w_beg, w_end) &&
                  ranges_disjoint_hy41(scr_beg, scr_end, ws_beg, ws_end) &&
                  ranges_disjoint_hy41(uk_out_beg, uk_out_end, q_beg, q_end) &&
                  ranges_disjoint_hy41(uk_out_beg, uk_out_end, w_beg, w_end) &&
                  ranges_disjoint_hy41(uk_out_beg, uk_out_end, ws_beg, ws_end),
              "mla_uk_cat_w8a8_bf16_hy41 scratch_u8 and out_q_cat must be disjoint from all inputs");
  TORCH_CHECK((((q_beg | w_beg | scr_beg | uk_out_beg) & 15u) == 0u) &&
                  ((ws_beg & 3u) == 0u),
              "mla_uk_cat_w8a8_bf16_hy41 requires 16B-aligned tensor pointers and 4B-aligned scale");

  const int64_t total_mh = M * H;
  const int64_t q_grid = (total_mh + 3) / 4;
  const int64_t m_tiles = (M + 63) / 64;
  TORCH_CHECK(q_grid <= INT32_MAX && m_tiles * 4 <= INT32_MAX,
              "mla_uk_cat_w8a8_bf16_hy41 grid exceeds INT32_MAX");

  uint8_t* scr_base = static_cast<uint8_t*>(scratch_u8.data_ptr());
  uint8_t* q_fp8_ptr = scr_base;
  float* q_sc_ptr = reinterpret_cast<float*>(scr_base + fp8_off);

  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  mla_q_nope_fp8_cat_pe_hy41_kernel<<<static_cast<unsigned int>(q_grid), 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      reinterpret_cast<uint2*>(q_fp8_ptr),
      q_sc_ptr,
      reinterpret_cast<__nv_bfloat16*>(out_q_cat.data_ptr()),
      total_mh,
      static_cast<int32_t>(H),
      q.stride(0),
      q.stride(1));

  const dim3 gemm_grid(static_cast<unsigned int>(m_tiles * 4), static_cast<unsigned int>(H));
  mla_uk_w8a8_bm64_bn128_hy41_kernel<<<gemm_grid, 256, 0, stream>>>(
      q_fp8_ptr,
      q_sc_ptr,
      static_cast<const uint8_t*>(w_uk_fp8.data_ptr()),
      w_uk_scale.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out_q_cat.data_ptr()),
      static_cast<int32_t>(M),
      static_cast<int32_t>(H));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(128, 8) mla_uv_act_fp8_quant_k512_hy41_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,  // [M, H, 512] strided
    uint2* __restrict__ x_fp8_u2,             // [M * H, 64] (512 E4M3 bytes/row)
    float* __restrict__ x_scale_out,          // [M * H]
    int64_t total_mh,
    int32_t H,
    int64_t x_s_m,
    int64_t x_s_h) {
  __shared__ float smWarpMax[2][2];
  __shared__ uint32_t smWarpFinite[2][2];
  __shared__ float smInvScale[2];

  const int tx = static_cast<int>(threadIdx.x);
  const int row_in_cta = tx >> 6;       // 0..1 (64 threads = 2 warps per row)
  const int tid_in_row = tx & 63;       // 0..63 (64 * 8 = 512 BF16s)
  const int warp_in_row = tid_in_row >> 5;
  const int lane = tx & 31;
  const int64_t mh = static_cast<int64_t>(blockIdx.x) * 2 + row_in_cta;

  float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f, v4 = 0.f, v5 = 0.f, v6 = 0.f, v7 = 0.f;
  float amax = 0.0f;
  bool lane_finite = true;
  if (mh < total_mh) {
    const int64_t m = mh / H;
    const int64_t h = mh - m * H;
    load_bf16x8_f32(x_ptr + m * x_s_m + h * x_s_h + tid_in_row * 8,
                    v0, v1, v2, v3, v4, v5, v6, v7);
    lane_finite = all_finite8_f32_hy41(v0, v1, v2, v3, v4, v5, v6, v7);
    amax = max_abs8_f32(v0, v1, v2, v3, v4, v5, v6, v7);
  }

  const bool warp_finite = __all_sync(0xffffffffu, lane_finite);
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) {
    smWarpMax[row_in_cta][warp_in_row] = amax;
    smWarpFinite[row_in_cta][warp_in_row] = warp_finite ? 1u : 0u;
  }
  __syncthreads();

  if (tid_in_row == 0 && mh < total_mh) {
    const bool row_finite =
        ((smWarpFinite[row_in_cta][0] & smWarpFinite[row_in_cta][1]) != 0u);
    const float rmax = fmaxf(smWarpMax[row_in_cta][0], smWarpMax[row_in_cta][1]);
    const float scale = (row_finite && isfinite(rmax)) ? fmaxf(rmax * (1.0f / 448.0f), 1e-12f) : 1.0f;
    x_scale_out[mh] = scale;
    smInvScale[row_in_cta] = 1.0f / scale;
  }
  __syncthreads();

  if (mh < total_mh) {
    x_fp8_u2[mh * 64 + tid_in_row] =
        pack_f32x8_to_fp8_u2(v0, v1, v2, v3, v4, v5, v6, v7, smInvScale[row_in_cta]);
  }
}

__global__ void __launch_bounds__(256, 2) mla_uv_w8a8_bm64_bn128_hy41_kernel(
    const uint8_t* __restrict__ x_fp8,      // [M, H, 512] contiguous
    const float* __restrict__ x_scale,      // [M, H] contiguous
    const uint8_t* __restrict__ w_uv_fp8,   // [H, 256, 512] contiguous
    const float* __restrict__ w_uv_scale,   // [H, 256] contiguous
    __nv_bfloat16* __restrict__ out_ptr,    // [M, H, 256] strided
    int32_t M,
    int32_t H,
    int64_t out_s_m,
    int64_t out_s_h) {
  __shared__ __align__(16) uint4 smA[3][64][4];
  __shared__ __align__(16) uint4 smW[3][128][4];
  __shared__ float smScaleA[64];
  __shared__ float smScaleW[128];

  const uint32_t bid = blockIdx.x;
  const int32_t m_base = static_cast<int32_t>(bid >> 1) * 64;
  const int32_t n_base = static_cast<int32_t>(bid & 1u) * 128;
  const int32_t h = static_cast<int32_t>(blockIdx.y);

  const int tx = static_cast<int>(threadIdx.x);
  const int wid = tx >> 5;
  const int lane = tx & 31;
  const int wm = wid >> 2;
  const int wn = wid & 3;
  const int gid = lane >> 2;
  const int tid = lane & 3;

  if (tx < 64) {
    const int32_t gm = m_base + tx;
    smScaleA[tx] = (gm < M) ? x_scale[static_cast<int64_t>(gm) * H + h] : 0.0f;
  }
  if (tx < 128) {
    smScaleW[tx] = w_uv_scale[static_cast<int64_t>(h) * 256 + n_base + tx];
  }

  const uint8_t* w_head = w_uv_fp8 + static_cast<int64_t>(h) * (256 * 512);
  auto issue_stage = [&](int stg, int ko) {
    const int ar = tx >> 2;
    const int aq = tx & 3;
    const int32_t gm_a = m_base + ar;
    const bool pred_a = (gm_a < M);
    moe_pf_cp_async16_zfill(
        &smA[stg][ar][aq ^ ((ar >> 1) & 3)],
        x_fp8 + (pred_a ? (static_cast<int64_t>(gm_a) * H + h) * 512 : 0) + ko * 64 + aq * 16,
        pred_a);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tx;
      const int wr = idx >> 2;
      const int wq = idx & 3;
      moe_pf_cp_async16_zfill(
          &smW[stg][wr][wq ^ ((wr >> 1) & 3)],
          w_head + static_cast<int64_t>(n_base + wr) * 512 + ko * 64 + wq * 16,
          true);
    }
    moe_pf_cp_async_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  issue_stage(0, 0);
  issue_stage(1, 1);

#pragma unroll 1
  for (int ko = 0; ko < 8; ++ko) {
    const int cur = ko % 3;
    if (ko + 1 < 8) moe_pf_cp_async_wait<1>();
    else moe_pf_cp_async_wait<0>();
    __syncthreads();
    if (ko + 2 < 8) issue_stage((ko + 2) % 3, ko + 2);

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int q0 = 2 * ks;
      const int q1 = 2 * ks + 1;
      uint32_t a_frag[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = 32 * wm + 16 * mi + gid;
        const int r1 = r0 + 8;
        a_frag[mi][0] = reinterpret_cast<const uint32_t*>(&smA[cur][r0][q0 ^ ((r0 >> 1) & 3)])[tid];
        a_frag[mi][1] = reinterpret_cast<const uint32_t*>(&smA[cur][r1][q0 ^ ((r1 >> 1) & 3)])[tid];
        a_frag[mi][2] = reinterpret_cast<const uint32_t*>(&smA[cur][r0][q1 ^ ((r0 >> 1) & 3)])[tid];
        a_frag[mi][3] = reinterpret_cast<const uint32_t*>(&smA[cur][r1][q1 ^ ((r1 >> 1) & 3)])[tid];
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int wr = 32 * wn + 8 * ni + gid;
        const uint32_t b0 =
            reinterpret_cast<const uint32_t*>(&smW[cur][wr][q0 ^ ((wr >> 1) & 3)])[tid];
        const uint32_t b1 =
            reinterpret_cast<const uint32_t*>(&smW[cur][wr][q1 ^ ((wr >> 1) & 3)])[tid];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_m16n8k32_e4m3_f32_hy41(
              acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
              b0, b1);
        }
      }
    }
  }

  const int64_t h_off = static_cast<int64_t>(h) * out_s_h;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = 32 * wm + 16 * mi + gid;
    const int r1 = r0 + 8;
    const int32_t gm0 = m_base + r0;
    const int32_t gm1 = m_base + r1;
    const float sa0 = smScaleA[r0];
    const float sa1 = smScaleA[r1];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int col = 32 * wn + 8 * ni + 2 * tid;
      const int32_t gn = n_base + col;
      const float sw0 = smScaleW[col];
      const float sw1 = smScaleW[col + 1];
      if (gm0 < M) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_ptr + static_cast<int64_t>(gm0) * out_s_m + h_off + gn) =
            __floats2bfloat162_rn(acc[mi][ni][0] * (sa0 * sw0), acc[mi][ni][1] * (sa0 * sw1));
      }
      if (gm1 < M) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_ptr + static_cast<int64_t>(gm1) * out_s_m + h_off + gn) =
            __floats2bfloat162_rn(acc[mi][ni][2] * (sa1 * sw0), acc[mi][ni][3] * (sa1 * sw1));
      }
    }
  }
}

void mla_uv_w8a8_bf16_hy41(
    const at::Tensor& x,
    const at::Tensor& w_uv_fp8,
    const at::Tensor& w_uv_scale,
    at::Tensor& scratch_u8,
    at::Tensor& out) {
  TORCH_CHECK(x.dim() == 3, "mla_uv_w8a8_bf16_hy41 requires 3D x [M, H, 512]");
  const int64_t M = x.size(0);
  if (M <= 0) return;
  const int64_t H = x.size(1);
  TORCH_CHECK(x.is_cuda() && w_uv_fp8.is_cuda() && w_uv_scale.is_cuda() &&
                  scratch_u8.is_cuda() && out.is_cuda(),
              "mla_uv_w8a8_bf16_hy41 requires CUDA tensors");
  const auto dev = x.device();
  TORCH_CHECK(w_uv_fp8.device() == dev && w_uv_scale.device() == dev &&
                  scratch_u8.device() == dev && out.device() == dev,
              "mla_uv_w8a8_bf16_hy41 requires all tensors on the same CUDA device");
  TORCH_CHECK(M <= INT32_MAX && H > 0 && H <= 65535,
              "mla_uv_w8a8_bf16_hy41 M/H out of bounds");
  TORCH_CHECK(x.dim() == 3 && x.size(2) == 512 && x.stride(2) == 1 &&
                  x.stride(0) >= 0 && x.stride(1) >= 0 &&
                  x.scalar_type() == at::kBFloat16 &&
                  (x.stride(0) & 7) == 0 && (x.stride(1) & 7) == 0,
              "mla_uv_w8a8_bf16_hy41 expects 16B-aligned BF16 x [M, H, 512]");
  TORCH_CHECK(w_uv_fp8.is_contiguous() && w_uv_fp8.dim() == 3 &&
                  w_uv_fp8.size(0) == H && w_uv_fp8.size(1) == 256 && w_uv_fp8.size(2) == 512 &&
                  w_uv_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "mla_uv_w8a8_bf16_hy41 expects contiguous FP8 w_uv_fp8 [H, 256, 512]");
  TORCH_CHECK(w_uv_scale.is_contiguous() && w_uv_scale.dim() == 2 &&
                  w_uv_scale.size(0) == H && w_uv_scale.size(1) == 256 &&
                  w_uv_scale.scalar_type() == at::kFloat,
              "mla_uv_w8a8_bf16_hy41 expects contiguous FP32 w_uv_scale [H, 256]");
  const size_t mh_sz = static_cast<size_t>(M) * static_cast<size_t>(H);
  const size_t fp8_bytes = mh_sz * 512u;
  const size_t fp8_off = (fp8_bytes + 15u) & ~size_t{15u};
  const size_t sc_bytes = mh_sz * sizeof(float);
  const size_t need_scr_bytes = fp8_off + sc_bytes;
  TORCH_CHECK(scratch_u8.is_contiguous() && scratch_u8.nbytes() >= need_scr_bytes,
              "mla_uv_w8a8_bf16_hy41 scratch_u8 capacity mismatch");
  TORCH_CHECK(out.dim() == 3 && out.size(0) == M && out.size(1) == H && out.size(2) == 256 &&
                  out.stride(2) == 1 && out.stride(0) >= 0 && out.stride(1) >= 0 &&
                  out.scalar_type() == at::kBFloat16 &&
                  (H == 1 || out.stride(1) >= 256) &&
                  (out.stride(0) & 7) == 0 && (out.stride(1) & 7) == 0,
              "mla_uv_w8a8_bf16_hy41 expects non-overlapping 16B-aligned BF16 out [M, H, 256]");
  const int64_t min_out_s0 = (H == 1) ? int64_t{256} : (H * out.stride(1));
  TORCH_CHECK(M == 1 || out.stride(0) >= min_out_s0,
              "mla_uv_w8a8_bf16_hy41 expects non-overlapping out row stride >= H * stride(1)");

  const uintptr_t x_beg = reinterpret_cast<uintptr_t>(x.data_ptr());
  const uintptr_t x_end =
      x_beg + ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(x.stride(0)) : 0u) +
               (H > 1 ? static_cast<size_t>(H - 1) * static_cast<size_t>(x.stride(1)) : 0u) + 512u) *
                  sizeof(__nv_bfloat16);
  const uintptr_t w_beg = reinterpret_cast<uintptr_t>(w_uv_fp8.data_ptr());
  const uintptr_t w_end = w_beg + static_cast<size_t>(H) * 256u * 512u;
  const uintptr_t ws_beg = reinterpret_cast<uintptr_t>(w_uv_scale.data_ptr());
  const uintptr_t ws_end = ws_beg + static_cast<size_t>(H) * 256u * sizeof(float);
  const uintptr_t scr_beg = reinterpret_cast<uintptr_t>(scratch_u8.data_ptr());
  const uintptr_t scr_end = scr_beg + need_scr_bytes;
  const uintptr_t uv_out_beg = reinterpret_cast<uintptr_t>(out.data_ptr());
  const uintptr_t uv_out_end =
      uv_out_beg + ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(out.stride(0)) : 0u) +
                    (H > 1 ? static_cast<size_t>(H - 1) * static_cast<size_t>(out.stride(1)) : 0u) + 256u) *
                       sizeof(__nv_bfloat16);
  TORCH_CHECK(ranges_disjoint_hy41(scr_beg, scr_end, uv_out_beg, uv_out_end) &&
                  ranges_disjoint_hy41(scr_beg, scr_end, x_beg, x_end) &&
                  ranges_disjoint_hy41(scr_beg, scr_end, w_beg, w_end) &&
                  ranges_disjoint_hy41(scr_beg, scr_end, ws_beg, ws_end) &&
                  ranges_disjoint_hy41(uv_out_beg, uv_out_end, x_beg, x_end) &&
                  ranges_disjoint_hy41(uv_out_beg, uv_out_end, w_beg, w_end) &&
                  ranges_disjoint_hy41(uv_out_beg, uv_out_end, ws_beg, ws_end),
              "mla_uv_w8a8_bf16_hy41 scratch_u8 and out must be disjoint from all inputs");
  TORCH_CHECK((((x_beg | w_beg | scr_beg | uv_out_beg) & 15u) == 0u) &&
                  ((ws_beg & 3u) == 0u),
              "mla_uv_w8a8_bf16_hy41 requires 16B-aligned tensor pointers and 4B-aligned scale");

  const int64_t total_mh = M * H;
  const int64_t q_grid = (total_mh + 1) / 2;
  const int64_t m_tiles = (M + 63) / 64;
  TORCH_CHECK(q_grid <= INT32_MAX && m_tiles * 2 <= INT32_MAX,
              "mla_uv_w8a8_bf16_hy41 grid exceeds INT32_MAX");

  uint8_t* scr_base = static_cast<uint8_t*>(scratch_u8.data_ptr());
  uint8_t* x_fp8_ptr = scr_base;
  float* x_sc_ptr = reinterpret_cast<float*>(scr_base + fp8_off);

  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  mla_uv_act_fp8_quant_k512_hy41_kernel<<<static_cast<unsigned int>(q_grid), 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<uint2*>(x_fp8_ptr),
      x_sc_ptr,
      total_mh,
      static_cast<int32_t>(H),
      x.stride(0),
      x.stride(1));

  const dim3 gemm_grid(static_cast<unsigned int>(m_tiles * 2), static_cast<unsigned int>(H));
  mla_uv_w8a8_bm64_bn128_hy41_kernel<<<gemm_grid, 256, 0, stream>>>(
      x_fp8_ptr,
      x_sc_ptr,
      static_cast<const uint8_t*>(w_uv_fp8.data_ptr()),
      w_uv_scale.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int32_t>(M),
      static_cast<int32_t>(H),
      out.stride(0),
      out.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// =============================================================================
// Wave 18 Phase 4: Zero-Quant-Launch SM121 Prefill Rearchitecture
//   1. mla_uv_w8a8_smem_bm32_bn256_hy41: In-CTA SMEM single-pass W_UV W8A8
//      (BM=32, BN=256, K=512 = 16 x BK=32, 41.125 KiB static SMEM)
//   2. mla_uk_w8a8_smem_bm32_bn256_hy41: In-CTA SMEM single-pass W_UK W8A8
//      + fused q_pe copy (BM=32, BN=256, K=192 = 6 x BK=32, 31.125 KiB)
//   3. fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41: register-direct PTPC FP8
//      q_c / SWA kv_c outputs + optional BF16 outputs + fp8_ds_mla cache pack
//   4. roce_add_sys_fp8_quant_bf16_hy41: DirectMesh RS finish fused with
//      (local + peer) * eff_routed_scale -> PTPC FP8 (192 threads, 1 CTA/row)
//   5. roce_split_rs_finish_fp8_quant_hy41: One-Shot RS finish fused with
//      (local + peer) * eff_routed_scale -> PTPC FP8
// =============================================================================

__device__ __forceinline__ RocePack roce_ld_global_cv_pack(const void* src) {
  RocePack p;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(p.w[0]), "=r"(p.w[1]), "=r"(p.w[2]), "=r"(p.w[3])
               : "l"(src)
               : "memory");
  return p;
}

__global__ void __launch_bounds__(256, 2) mla_uv_w8a8_smem_bm32_bn256_hy41_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,   // [M, H, 512] BF16 strided
    const uint8_t* __restrict__ w_fp8_ptr,     // [H, 256, 512] E4M3 contiguous
    const float* __restrict__ ws_ptr,          // [H, 256] FP32 contiguous
    __nv_bfloat16* __restrict__ out_ptr,       // [M, H, 256] BF16 strided
    int32_t M,
    int32_t H,
    int64_t x_s0,
    int64_t x_s1,
    int64_t out_s0,
    int64_t out_s1) {
  static_assert(((16 * 32 * 2) + (3 * 256 * 2)) * 16 + (32 + 256) * 4 == 42112,
                "mla_uv_w8a8_smem_bm32_bn256_hy41_kernel SMEM budget changed");
  __shared__ __align__(16) uint4 smA[16][32][2];
  __shared__ __align__(16) uint4 smW[3][256][2];
  __shared__ float smScaleA[32];
  __shared__ float smScaleW[256];

  const int tx = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int h = bid % H;
  const int m_tile = bid / H;
  const int m_base = m_tile * 32;
  const int r = tx >> 3;      // 0..31
  const int sub = tx & 7;     // 0..7
  const int wid = tx >> 5;    // 0..7
  const int lane = tx & 31;
  const int gid = lane >> 2;
  const int tid = lane & 3;

  smScaleW[tx] = ws_ptr[static_cast<int64_t>(h) * 256 + tx];

  const uint8_t* w_head = w_fp8_ptr + static_cast<int64_t>(h) * (256 * 512);
  auto issue_w_stage = [&](int stg, int ko) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tx;
      const int wr = idx >> 1;
      const int wq = idx & 1;
      moe_pf_cp_async16_zfill(
          &smW[stg][wr][wq ^ ((wr >> 2) & 1)],
          w_head + static_cast<int64_t>(wr) * 512 + ko * 32 + wq * 16,
          true);
    }
    moe_pf_cp_async_commit();
  };

  issue_w_stage(0, 0);
  issue_w_stage(1, 1);

  const int gm = m_base + r;
  const bool valid = gm < M;
  uint4 x_reg[8];
  if (valid) {
    const __nv_bfloat16* x_row =
        x_ptr + static_cast<int64_t>(gm) * x_s0 + static_cast<int64_t>(h) * x_s1 + sub * 64;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x_reg[i] = *reinterpret_cast<const uint4*>(x_row + i * 8);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x_reg[i] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  float amax = 0.0f;
  uint32_t finite_ok = 1u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a0, a1, a2, a3, a4, a5, a6, a7;
    roce_unpack_bf16x2(x_reg[i].x, a0, a1);
    roce_unpack_bf16x2(x_reg[i].y, a2, a3);
    roce_unpack_bf16x2(x_reg[i].z, a4, a5);
    roce_unpack_bf16x2(x_reg[i].w, a6, a7);
    amax = fmaxf(amax, max_abs8_f32(a0, a1, a2, a3, a4, a5, a6, a7));
    if (!all_finite8_f32_hy41(a0, a1, a2, a3, a4, a5, a6, a7)) finite_ok = 0u;
  }
#pragma unroll
  for (int mask = 4; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    finite_ok &= __shfl_xor_sync(0xffffffffu, finite_ok, mask);
  }
  float row_scale = 1.0f;
  float inv_scale = 1.0f;
  if (finite_ok) {
    row_scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    inv_scale = 1.0f / row_scale;
  }
  if (sub == 0) {
    smScaleA[r] = valid ? row_scale : 0.0f;
  }

  const int a_swz = (r >> 2) & 1;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;
    const uint4 u0 = x_reg[2 * c];
    const uint4 u1 = x_reg[2 * c + 1];
    roce_unpack_bf16x2(u0.x, a0, a1);
    roce_unpack_bf16x2(u0.y, a2, a3);
    roce_unpack_bf16x2(u0.z, a4, a5);
    roce_unpack_bf16x2(u0.w, a6, a7);
    roce_unpack_bf16x2(u1.x, b0, b1);
    roce_unpack_bf16x2(u1.y, b2, b3);
    roce_unpack_bf16x2(u1.z, b4, b5);
    roce_unpack_bf16x2(u1.w, b6, b7);
    const uint2 lo = pack_f32x8_to_fp8_u2(a0, a1, a2, a3, a4, a5, a6, a7, inv_scale);
    const uint2 hi = pack_f32x8_to_fp8_u2(b0, b1, b2, b3, b4, b5, b6, b7, inv_scale);
    smA[sub * 2 + (c >> 1)][r][(c & 1) ^ a_swz] = make_uint4(lo.x, lo.y, hi.x, hi.y);
  }

  moe_pf_cp_async_wait<1>();
  __syncthreads();

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;
    }
  }

#pragma unroll 1
  for (int ko = 0; ko < 16; ++ko) {
    const int stage = ko % 3;
    if (ko + 2 < 16) {
      issue_w_stage((ko + 2) % 3, ko + 2);
    }
    uint32_t a_frag[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 16 * mi + gid;
      const int r1 = r0 + 8;
      a_frag[mi][0] = reinterpret_cast<const uint32_t*>(
          &smA[ko][r0][0 ^ ((r0 >> 2) & 1)])[tid];
      a_frag[mi][1] = reinterpret_cast<const uint32_t*>(
          &smA[ko][r1][0 ^ ((r1 >> 2) & 1)])[tid];
      a_frag[mi][2] = reinterpret_cast<const uint32_t*>(
          &smA[ko][r0][1 ^ ((r0 >> 2) & 1)])[tid];
      a_frag[mi][3] = reinterpret_cast<const uint32_t*>(
          &smA[ko][r1][1 ^ ((r1 >> 2) & 1)])[tid];
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int wr = wid * 32 + 8 * ni + gid;
      const int w_swz = (wr >> 2) & 1;
      const uint32_t b0 = reinterpret_cast<const uint32_t*>(
          &smW[stage][wr][0 ^ w_swz])[tid];
      const uint32_t b1 = reinterpret_cast<const uint32_t*>(
          &smW[stage][wr][1 ^ w_swz])[tid];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma_m16n8k32_e4m3_f32_hy41(
            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            b0, b1);
      }
    }
    if (ko + 2 < 16) {
      moe_pf_cp_async_wait<1>();
    } else if (ko + 1 < 16) {
      moe_pf_cp_async_wait<0>();
    }
    __syncthreads();
  }

  const int64_t h_out = static_cast<int64_t>(h) * out_s1;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = 16 * mi + gid;
    const int r1 = r0 + 8;
    const int gm0 = m_base + r0;
    const int gm1 = m_base + r1;
    const float sa0 = smScaleA[r0];
    const float sa1 = smScaleA[r1];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int col = wid * 32 + 8 * ni + 2 * tid;
      const float sw0 = smScaleW[col];
      const float sw1 = smScaleW[col + 1];
      if (gm0 < M) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_ptr + static_cast<int64_t>(gm0) * out_s0 + h_out + col) =
            __floats2bfloat162_rn(
                acc[mi][ni][0] * (sa0 * sw0), acc[mi][ni][1] * (sa0 * sw1));
      }
      if (gm1 < M) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_ptr + static_cast<int64_t>(gm1) * out_s0 + h_out + col) =
            __floats2bfloat162_rn(
                acc[mi][ni][2] * (sa1 * sw0), acc[mi][ni][3] * (sa1 * sw1));
      }
    }
  }
}

void mla_uv_w8a8_smem_bm32_bn256_hy41(
    const at::Tensor& x,
    const at::Tensor& w_uv_fp8,
    const at::Tensor& w_uv_scale,
    at::Tensor& out) {
  TORCH_CHECK(x.dim() == 3 && x.size(2) == 512 && x.stride(2) == 1 &&
                  x.stride(0) >= 0 && x.stride(1) >= 0 &&
                  x.scalar_type() == at::kBFloat16 &&
                  (x.stride(0) & 7) == 0 && (x.stride(1) & 7) == 0,
              "mla_uv_w8a8_smem_bm32_bn256_hy41 expects 16B-aligned BF16 x [M, H, 512]");
  TORCH_CHECK(x.is_cuda() && w_uv_fp8.is_cuda() && w_uv_scale.is_cuda() && out.is_cuda(),
              "mla_uv_w8a8_smem_bm32_bn256_hy41 requires CUDA tensors");
  const auto dev = x.device();
  TORCH_CHECK(w_uv_fp8.device() == dev && w_uv_scale.device() == dev &&
                  out.device() == dev,
              "mla_uv_w8a8_smem_bm32_bn256_hy41 requires all tensors on the same CUDA device");
  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  TORCH_CHECK(M >= 0 && M <= INT32_MAX && H > 0 && H <= 65535,
              "mla_uv_w8a8_smem_bm32_bn256_hy41 M/H out of bounds");
  TORCH_CHECK(w_uv_fp8.is_contiguous() && w_uv_fp8.dim() == 3 &&
                  w_uv_fp8.size(0) == H && w_uv_fp8.size(1) == 256 &&
                  w_uv_fp8.size(2) == 512 &&
                  w_uv_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "mla_uv_w8a8_smem_bm32_bn256_hy41 expects contiguous FP8 w [H, 256, 512]");
  TORCH_CHECK(w_uv_scale.is_contiguous() && w_uv_scale.dim() == 2 &&
                  w_uv_scale.size(0) == H && w_uv_scale.size(1) == 256 &&
                  w_uv_scale.scalar_type() == at::kFloat,
              "mla_uv_w8a8_smem_bm32_bn256_hy41 expects contiguous FP32 ws [H, 256]");
  TORCH_CHECK(out.dim() == 3 && out.stride(2) == 1 &&
                  out.stride(0) >= 0 && out.stride(1) >= 0 &&
                  out.size(0) == M && out.size(1) == H && out.size(2) == 256 &&
                  out.scalar_type() == at::kBFloat16 &&
                  (out.stride(0) & 7) == 0 && (out.stride(1) & 7) == 0 &&
                  (H == 1 || out.stride(1) >= 256),
              "mla_uv_w8a8_smem_bm32_bn256_hy41 expects aligned BF16 out [M, H, 256]");
  const int64_t min_out_s0 = (H == 1) ? int64_t{256} : (H * out.stride(1));
  TORCH_CHECK(M <= 1 || out.stride(0) >= min_out_s0,
              "mla_uv_w8a8_smem_bm32_bn256_hy41 expects non-overlapping out row stride");
  const uintptr_t x_beg = reinterpret_cast<uintptr_t>(x.data_ptr());
  const uintptr_t out_beg = reinterpret_cast<uintptr_t>(out.data_ptr());
  const uintptr_t w_beg = reinterpret_cast<uintptr_t>(w_uv_fp8.data_ptr());
  const uintptr_t ws_beg = reinterpret_cast<uintptr_t>(w_uv_scale.data_ptr());
  TORCH_CHECK((((x_beg | out_beg | w_beg) & 15u) == 0u) && ((ws_beg & 3u) == 0u),
              "mla_uv_w8a8_smem_bm32_bn256_hy41 requires 16B-aligned pointers");
  if (M <= 0) return;
  const size_t x_span =
      ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(x.stride(0)) : 0u) +
       (H > 1 ? static_cast<size_t>(H - 1) * static_cast<size_t>(x.stride(1)) : 0u) + 512u) *
      sizeof(__nv_bfloat16);
  const size_t out_span =
      ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(out.stride(0)) : 0u) +
       (H > 1 ? static_cast<size_t>(H - 1) * static_cast<size_t>(out.stride(1)) : 0u) + 256u) *
      sizeof(__nv_bfloat16);
  const size_t w_span = static_cast<size_t>(H) * 256u * 512u;
  const size_t ws_span = static_cast<size_t>(H) * 256u * sizeof(float);
  TORCH_CHECK(ranges_disjoint_hy41(out_beg, out_beg + out_span, x_beg, x_beg + x_span) &&
                  ranges_disjoint_hy41(out_beg, out_beg + out_span, w_beg, w_beg + w_span) &&
                  ranges_disjoint_hy41(out_beg, out_beg + out_span, ws_beg, ws_beg + ws_span),
              "mla_uv_w8a8_smem_bm32_bn256_hy41 out must be disjoint from all inputs");

  const int64_t m_tiles = (M + 31) / 32;
  const int64_t grid = m_tiles * H;
  TORCH_CHECK(grid <= INT32_MAX, "mla_uv_w8a8_smem_bm32_bn256_hy41 grid exceeds INT32_MAX");
  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  mla_uv_w8a8_smem_bm32_bn256_hy41_kernel<<<static_cast<unsigned int>(grid), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const uint8_t*>(w_uv_fp8.data_ptr()),
      w_uv_scale.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int32_t>(M),
      static_cast<int32_t>(H),
      x.stride(0),
      x.stride(1),
      out.stride(0),
      out.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(256, 2) mla_uk_w8a8_smem_bm32_bn256_hy41_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,   // [M, H, 256] BF16 strided
    const uint8_t* __restrict__ w_fp8_ptr,     // [H, 512, 192] E4M3 contiguous
    const float* __restrict__ ws_ptr,          // [H, 512] FP32 contiguous
    __nv_bfloat16* __restrict__ out_ptr,       // [M, H, 576] BF16 strided
    int32_t M,
    int32_t H,
    int64_t q_s0,
    int64_t q_s1,
    int64_t out_s0,
    int64_t out_s1) {
  static_assert(((6 * 32 * 2) + (3 * 256 * 2)) * 16 + (32 + 256) * 4 == 31872,
                "mla_uk_w8a8_smem_bm32_bn256_hy41_kernel SMEM budget changed");
  __shared__ __align__(16) uint4 smA[6][32][2];
  __shared__ __align__(16) uint4 smW[3][256][2];
  __shared__ float smScaleA[32];
  __shared__ float smScaleW[256];

  const int tx = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int n_tile = bid & 1;
  const int t = bid >> 1;
  const int h = t % H;
  const int m_tile = t / H;
  const int m_base = m_tile * 32;
  const int n_base = n_tile * 256;
  const int r = tx >> 3;
  const int sub = tx & 7;
  const int wid = tx >> 5;
  const int lane = tx & 31;
  const int gid = lane >> 2;
  const int tid = lane & 3;

  smScaleW[tx] = ws_ptr[static_cast<int64_t>(h) * 512 + n_base + tx];

  const uint8_t* w_head = w_fp8_ptr + static_cast<int64_t>(h) * (512 * 192);
  auto issue_w_stage = [&](int stg, int ko) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tx;
      const int wr = idx >> 1;
      const int wq = idx & 1;
      moe_pf_cp_async16_zfill(
          &smW[stg][wr][wq ^ ((wr >> 2) & 1)],
          w_head + static_cast<int64_t>(n_base + wr) * 192 + ko * 32 + wq * 16,
          true);
    }
    moe_pf_cp_async_commit();
  };

  issue_w_stage(0, 0);
  issue_w_stage(1, 1);

  const int gm = m_base + r;
  const bool valid = gm < M;
  float amax = 0.0f;
  uint32_t finite_ok = 1u;
  uint4 xr[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) xr[i] = make_uint4(0u, 0u, 0u, 0u);
  if (sub < 6 && valid) {
    const __nv_bfloat16* q_row =
        q_ptr + static_cast<int64_t>(gm) * q_s0 + static_cast<int64_t>(h) * q_s1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xr[i] = *reinterpret_cast<const uint4*>(q_row + sub * 32 + i * 8);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      roce_unpack_bf16x2(xr[i].x, a0, a1);
      roce_unpack_bf16x2(xr[i].y, a2, a3);
      roce_unpack_bf16x2(xr[i].z, a4, a5);
      roce_unpack_bf16x2(xr[i].w, a6, a7);
      amax = fmaxf(amax, max_abs8_f32(a0, a1, a2, a3, a4, a5, a6, a7));
      if (!all_finite8_f32_hy41(a0, a1, a2, a3, a4, a5, a6, a7)) finite_ok = 0u;
    }
  }
#pragma unroll
  for (int mask = 4; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    finite_ok &= __shfl_xor_sync(0xffffffffu, finite_ok, mask);
  }
  float row_scale = 1.0f;
  float inv_scale = 1.0f;
  if (finite_ok) {
    row_scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    inv_scale = 1.0f / row_scale;
  }
  if (sub < 6) {
    if (sub == 0) {
      smScaleA[r] = valid ? row_scale : 0.0f;
    }
    const int a_swz = (r >> 2) & 1;
#pragma unroll
    for (int aq = 0; aq < 2; ++aq) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      float b0, b1, b2, b3, b4, b5, b6, b7;
      const uint4 u0 = xr[aq * 2];
      const uint4 u1 = xr[aq * 2 + 1];
      roce_unpack_bf16x2(u0.x, a0, a1);
      roce_unpack_bf16x2(u0.y, a2, a3);
      roce_unpack_bf16x2(u0.z, a4, a5);
      roce_unpack_bf16x2(u0.w, a6, a7);
      roce_unpack_bf16x2(u1.x, b0, b1);
      roce_unpack_bf16x2(u1.y, b2, b3);
      roce_unpack_bf16x2(u1.z, b4, b5);
      roce_unpack_bf16x2(u1.w, b6, b7);
      const uint2 lo = pack_f32x8_to_fp8_u2(a0, a1, a2, a3, a4, a5, a6, a7, inv_scale);
      const uint2 hi = pack_f32x8_to_fp8_u2(b0, b1, b2, b3, b4, b5, b6, b7, inv_scale);
      smA[sub][r][aq ^ a_swz] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
  }

  if (n_tile == 0 && valid) {
    const __nv_bfloat16* q_pe =
        q_ptr + static_cast<int64_t>(gm) * q_s0 + static_cast<int64_t>(h) * q_s1 + 192 + sub * 8;
    __nv_bfloat16* out_pe =
        out_ptr + static_cast<int64_t>(gm) * out_s0 + static_cast<int64_t>(h) * out_s1 + 512 + sub * 8;
    *reinterpret_cast<uint4*>(out_pe) = *reinterpret_cast<const uint4*>(q_pe);
  }

  moe_pf_cp_async_wait<1>();
  __syncthreads();

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;
    }
  }

#pragma unroll 1
  for (int ko = 0; ko < 6; ++ko) {
    const int stage = ko % 3;
    if (ko + 2 < 6) {
      issue_w_stage((ko + 2) % 3, ko + 2);
    }
    uint32_t a_frag[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = 16 * mi + gid;
      const int r1 = r0 + 8;
      a_frag[mi][0] = reinterpret_cast<const uint32_t*>(
          &smA[ko][r0][0 ^ ((r0 >> 2) & 1)])[tid];
      a_frag[mi][1] = reinterpret_cast<const uint32_t*>(
          &smA[ko][r1][0 ^ ((r1 >> 2) & 1)])[tid];
      a_frag[mi][2] = reinterpret_cast<const uint32_t*>(
          &smA[ko][r0][1 ^ ((r0 >> 2) & 1)])[tid];
      a_frag[mi][3] = reinterpret_cast<const uint32_t*>(
          &smA[ko][r1][1 ^ ((r1 >> 2) & 1)])[tid];
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int wr = wid * 32 + 8 * ni + gid;
      const int w_swz = (wr >> 2) & 1;
      const uint32_t b0 = reinterpret_cast<const uint32_t*>(
          &smW[stage][wr][0 ^ w_swz])[tid];
      const uint32_t b1 = reinterpret_cast<const uint32_t*>(
          &smW[stage][wr][1 ^ w_swz])[tid];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma_m16n8k32_e4m3_f32_hy41(
            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
            b0, b1);
      }
    }
    if (ko + 2 < 6) {
      moe_pf_cp_async_wait<1>();
    } else if (ko + 1 < 6) {
      moe_pf_cp_async_wait<0>();
    }
    __syncthreads();
  }

  const int64_t h_out = static_cast<int64_t>(h) * out_s1;
  const int col_base = n_tile * 256;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = 16 * mi + gid;
    const int r1 = r0 + 8;
    const int gm0 = m_base + r0;
    const int gm1 = m_base + r1;
    const float sa0 = smScaleA[r0];
    const float sa1 = smScaleA[r1];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int col = wid * 32 + 8 * ni + 2 * tid;
      const float sw0 = smScaleW[col];
      const float sw1 = smScaleW[col + 1];
      if (gm0 < M) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_ptr + static_cast<int64_t>(gm0) * out_s0 + h_out + col_base + col) =
            __floats2bfloat162_rn(
                acc[mi][ni][0] * (sa0 * sw0), acc[mi][ni][1] * (sa0 * sw1));
      }
      if (gm1 < M) {
        *reinterpret_cast<__nv_bfloat162*>(
            out_ptr + static_cast<int64_t>(gm1) * out_s0 + h_out + col_base + col) =
            __floats2bfloat162_rn(
                acc[mi][ni][2] * (sa1 * sw0), acc[mi][ni][3] * (sa1 * sw1));
      }
    }
  }
}

void mla_uk_w8a8_smem_bm32_bn256_hy41(
    const at::Tensor& q,
    const at::Tensor& w_uk_fp8,
    const at::Tensor& w_uk_scale,
    at::Tensor& out_q_cat) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 256 && q.stride(2) == 1 &&
                  q.stride(0) >= 0 && q.stride(1) >= 0 &&
                  q.scalar_type() == at::kBFloat16 &&
                  (q.stride(0) & 7) == 0 && (q.stride(1) & 7) == 0,
              "mla_uk_w8a8_smem_bm32_bn256_hy41 expects 16B-aligned BF16 q [M, H, 256]");
  TORCH_CHECK(q.is_cuda() && w_uk_fp8.is_cuda() && w_uk_scale.is_cuda() && out_q_cat.is_cuda(),
              "mla_uk_w8a8_smem_bm32_bn256_hy41 requires CUDA tensors");
  const auto dev = q.device();
  TORCH_CHECK(w_uk_fp8.device() == dev && w_uk_scale.device() == dev &&
                  out_q_cat.device() == dev,
              "mla_uk_w8a8_smem_bm32_bn256_hy41 requires all tensors on the same CUDA device");
  const int64_t M = q.size(0);
  const int64_t H = q.size(1);
  TORCH_CHECK(M >= 0 && M <= INT32_MAX && H > 0 && H <= 65535,
              "mla_uk_w8a8_smem_bm32_bn256_hy41 M/H out of bounds");
  TORCH_CHECK(w_uk_fp8.is_contiguous() && w_uk_fp8.dim() == 3 &&
                  w_uk_fp8.size(0) == H && w_uk_fp8.size(1) == 512 &&
                  w_uk_fp8.size(2) == 192 &&
                  w_uk_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "mla_uk_w8a8_smem_bm32_bn256_hy41 expects contiguous FP8 w [H, 512, 192]");
  TORCH_CHECK(w_uk_scale.is_contiguous() && w_uk_scale.dim() == 2 &&
                  w_uk_scale.size(0) == H && w_uk_scale.size(1) == 512 &&
                  w_uk_scale.scalar_type() == at::kFloat,
              "mla_uk_w8a8_smem_bm32_bn256_hy41 expects contiguous FP32 ws [H, 512]");
  TORCH_CHECK(out_q_cat.dim() == 3 && out_q_cat.stride(2) == 1 &&
                  out_q_cat.stride(0) >= 0 && out_q_cat.stride(1) >= 0 &&
                  out_q_cat.size(0) == M && out_q_cat.size(1) == H &&
                  out_q_cat.size(2) == 576 &&
                  out_q_cat.scalar_type() == at::kBFloat16 &&
                  (out_q_cat.stride(0) & 7) == 0 && (out_q_cat.stride(1) & 7) == 0 &&
                  (H == 1 || out_q_cat.stride(1) >= 576),
              "mla_uk_w8a8_smem_bm32_bn256_hy41 expects aligned BF16 out [M, H, 576]");
  const int64_t min_out_s0 = (H == 1) ? int64_t{576} : (H * out_q_cat.stride(1));
  TORCH_CHECK(M <= 1 || out_q_cat.stride(0) >= min_out_s0,
              "mla_uk_w8a8_smem_bm32_bn256_hy41 expects non-overlapping out row stride");
  const uintptr_t q_beg = reinterpret_cast<uintptr_t>(q.data_ptr());
  const uintptr_t out_beg = reinterpret_cast<uintptr_t>(out_q_cat.data_ptr());
  const uintptr_t w_beg = reinterpret_cast<uintptr_t>(w_uk_fp8.data_ptr());
  const uintptr_t ws_beg = reinterpret_cast<uintptr_t>(w_uk_scale.data_ptr());
  TORCH_CHECK((((q_beg | out_beg | w_beg) & 15u) == 0u) && ((ws_beg & 3u) == 0u),
              "mla_uk_w8a8_smem_bm32_bn256_hy41 requires 16B-aligned pointers");
  if (M <= 0) return;
  const size_t q_span =
      ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(q.stride(0)) : 0u) +
       (H > 1 ? static_cast<size_t>(H - 1) * static_cast<size_t>(q.stride(1)) : 0u) + 256u) *
      sizeof(__nv_bfloat16);
  const size_t out_span =
      ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(out_q_cat.stride(0)) : 0u) +
       (H > 1 ? static_cast<size_t>(H - 1) * static_cast<size_t>(out_q_cat.stride(1)) : 0u) +
       576u) *
      sizeof(__nv_bfloat16);
  const size_t w_span = static_cast<size_t>(H) * 512u * 192u;
  const size_t ws_span = static_cast<size_t>(H) * 512u * sizeof(float);
  TORCH_CHECK(ranges_disjoint_hy41(out_beg, out_beg + out_span, q_beg, q_beg + q_span) &&
                  ranges_disjoint_hy41(out_beg, out_beg + out_span, w_beg, w_beg + w_span) &&
                  ranges_disjoint_hy41(out_beg, out_beg + out_span, ws_beg, ws_beg + ws_span),
              "mla_uk_w8a8_smem_bm32_bn256_hy41 out must be disjoint from all inputs");

  const int64_t m_tiles = (M + 31) / 32;
  const int64_t grid = m_tiles * H * 2;
  TORCH_CHECK(grid <= INT32_MAX, "mla_uk_w8a8_smem_bm32_bn256_hy41 grid exceeds INT32_MAX");
  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  mla_uk_w8a8_smem_bm32_bn256_hy41_kernel<<<static_cast<unsigned int>(grid), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      static_cast<const uint8_t*>(w_uk_fp8.data_ptr()),
      w_uk_scale.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out_q_cat.data_ptr()),
      static_cast<int32_t>(M),
      static_cast<int32_t>(H),
      q.stride(0),
      q.stride(1),
      out_q_cat.stride(0),
      out_q_cat.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int kQDim, typename PosT, typename CacheT, bool kPow2Scale>
__global__ void __launch_bounds__((kQDim / 8) + 64, 4)
    fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41_kernel(
        const __nv_bfloat16* __restrict__ q_c_ptr,        // [M, kQDim] strided
        const __nv_bfloat16* __restrict__ kv_c_ptr,       // [M, 512] strided
        const __nv_bfloat16* __restrict__ q_norm_w_ptr,   // [kQDim] contiguous
        const __nv_bfloat16* __restrict__ kv_norm_w_ptr,  // [512] contiguous
        const __nv_bfloat16* __restrict__ k_pe_ptr,       // [M, 64] strided
        const CacheT* __restrict__ cos_sin_ptr,           // [cache_rows, 64]
        const PosT* __restrict__ pos_ptr,                 // [>=M] contiguous
        __nv_bfloat16* __restrict__ q_bf16_out,           // optional [M, kQDim]
        uint8_t* __restrict__ qc_fp8_out,                 // [M, kQDim] E4M3
        float* __restrict__ qc_scale_out,                 // [M]
        __nv_bfloat16* __restrict__ kv_bf16_out,          // optional [M, 512] strided
        uint8_t* __restrict__ kv_ptpc_fp8_out,            // optional [M, 512] E4M3 strided
        float* __restrict__ kv_ptpc_scale_out,            // optional [M]
        uint8_t* __restrict__ fp8_pack_ptr,               // [M, >=656] uint8
        int64_t q_c_stride0,
        int64_t kv_c_stride0,
        int64_t k_pe_stride0,
        int64_t cos_sin_stride0,
        int64_t kv_bf16_stride0,
        int64_t kv_ptpc_fp8_stride0,
        int64_t fp8_pack_stride_bytes,
        int64_t cache_rows,
        float q_eps,
        float kv_eps) {
  static_assert(kQDim == 1024 || kQDim == 1536, "kQDim must be 1024 or 1536");
  constexpr int kQThreads = kQDim / 8;
  constexpr int kQWarps = kQThreads / 32;
  __shared__ float smQ[kQWarps];
  __shared__ float smQMax[kQWarps];
  __shared__ uint32_t smQFinite[kQWarps];
  __shared__ float smKV[2];
  __shared__ float smKVMax[2];
  __shared__ uint32_t smKVFinite[2];

  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int warp_id = tx >> 5;
  const int lane = tx & 31;

  float v0, v1, v2, v3, v4, v5, v6, v7;
  float w0, w1, w2, w3, w4, w5, w6, w7;

  if (tx < kQThreads) {
    load_bf16x8_f32(q_c_ptr + tok * q_c_stride0 + tx * 8, v0, v1, v2, v3, v4, v5, v6, v7);
    load_bf16x8_f32(q_norm_w_ptr + tx * 8, w0, w1, w2, w3, w4, w5, w6, w7);
    float sq = ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
               ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) {
      smQ[warp_id] = sq;
    }
  } else {
    const int sub = tx - kQThreads;
    const __nv_bfloat16* kv_row = kv_c_ptr + tok * kv_c_stride0;
    load_bf16x8_f32(kv_row + sub * 8, v0, v1, v2, v3, v4, v5, v6, v7);
    load_bf16x8_f32(kv_norm_w_ptr + sub * 8, w0, w1, w2, w3, w4, w5, w6, w7);
    float sq = ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
               ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    if (lane == 0) {
      smKV[warp_id - kQWarps] = sq;
    }
    if (warp_id == kQWarps + 1) {
      int64_t pos = static_cast<int64_t>(pos_ptr[tok]);
      pos = (pos < 0) ? 0 : ((pos >= cache_rows) ? (cache_rows - 1) : pos);
      const CacheT* cs = cos_sin_ptr + pos * cos_sin_stride0;
      const float c = load_rope_cache_f32<CacheT>(cs + lane);
      const float s = load_rope_cache_f32<CacheT>(cs + 32 + lane);
      const __nv_bfloat16* kpe_src = k_pe_ptr + tok * k_pe_stride0 + lane * 2;
      const float x1 = __bfloat162float(kpe_src[0]);
      const float x2 = __bfloat162float(kpe_src[1]);
      const float r1 = x1 * c - x2 * s;
      const float r2 = x2 * c + x1 * s;
      uint8_t* rec = fp8_pack_ptr + tok * fp8_pack_stride_bytes;
      reinterpret_cast<__nv_bfloat162*>(rec + 528)[lane] = __floats2bfloat162_rn(r1, r2);
    }
  }
  __syncthreads();

  float local_amax = 0.0f;
  uint32_t local_finite = 1u;
  if (tx < kQThreads) {
    float sum_q = (smQ[0] + smQ[1]) + (smQ[2] + smQ[3]);
    if constexpr (kQWarps == 6) {
      sum_q += (smQ[4] + smQ[5]);
    }
    const float rstd_q = rsqrtf(sum_q * (1.0f / static_cast<float>(kQDim)) + q_eps);
    v0 = bf16_round_to_f32((v0 * rstd_q) * w0);
    v1 = bf16_round_to_f32((v1 * rstd_q) * w1);
    v2 = bf16_round_to_f32((v2 * rstd_q) * w2);
    v3 = bf16_round_to_f32((v3 * rstd_q) * w3);
    v4 = bf16_round_to_f32((v4 * rstd_q) * w4);
    v5 = bf16_round_to_f32((v5 * rstd_q) * w5);
    v6 = bf16_round_to_f32((v6 * rstd_q) * w6);
    v7 = bf16_round_to_f32((v7 * rstd_q) * w7);
    if (q_bf16_out != nullptr) {
      store_bf16x8_f32(
          q_bf16_out + tok * kQDim + tx * 8, v0, v1, v2, v3, v4, v5, v6, v7);
    }
    local_amax = max_abs8_f32(v0, v1, v2, v3, v4, v5, v6, v7);
    local_finite = all_finite8_f32_hy41(v0, v1, v2, v3, v4, v5, v6, v7) ? 1u : 0u;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, mask));
      local_finite &= __shfl_xor_sync(0xffffffffu, local_finite, mask);
    }
    if (lane == 0) {
      smQMax[warp_id] = local_amax;
      smQFinite[warp_id] = local_finite;
    }
  } else {
    const int sub = tx - kQThreads;
    const float rstd_kv = rsqrtf((smKV[0] + smKV[1]) * (1.0f / 512.0f) + kv_eps);
    v0 = bf16_round_to_f32((v0 * rstd_kv) * w0);
    v1 = bf16_round_to_f32((v1 * rstd_kv) * w1);
    v2 = bf16_round_to_f32((v2 * rstd_kv) * w2);
    v3 = bf16_round_to_f32((v3 * rstd_kv) * w3);
    v4 = bf16_round_to_f32((v4 * rstd_kv) * w4);
    v5 = bf16_round_to_f32((v5 * rstd_kv) * w5);
    v6 = bf16_round_to_f32((v6 * rstd_kv) * w6);
    v7 = bf16_round_to_f32((v7 * rstd_kv) * w7);
    if (kv_bf16_out != nullptr) {
      uint4 kv_u4;
      __nv_bfloat162* dst_b2 = reinterpret_cast<__nv_bfloat162*>(&kv_u4);
      dst_b2[0] = __floats2bfloat162_rn(v0, v1);
      dst_b2[1] = __floats2bfloat162_rn(v2, v3);
      dst_b2[2] = __floats2bfloat162_rn(v4, v5);
      dst_b2[3] = __floats2bfloat162_rn(v6, v7);
      *reinterpret_cast<uint4*>(kv_bf16_out + tok * kv_bf16_stride0 + sub * 8) = kv_u4;
    }
    float tile_amax = max_abs8_f32(v0, v1, v2, v3, v4, v5, v6, v7);
    uint32_t tile_finite =
        all_finite8_f32_hy41(v0, v1, v2, v3, v4, v5, v6, v7) ? 1u : 0u;
#pragma unroll
    for (int offset = 8; offset >= 1; offset >>= 1) {
      tile_amax = fmaxf(tile_amax, __shfl_xor_sync(0xffffffffu, tile_amax, offset));
      tile_finite &= __shfl_xor_sync(0xffffffffu, tile_finite, offset);
    }

    float tile_scale;
    if (!tile_finite) {
      tile_scale = 1.0f;
    } else if constexpr (kPow2Scale) {
      tile_scale = exp2f(ceilf(log2f(fmaxf(tile_amax / 448.0f, 1e-4f))));
    } else {
      tile_scale = fmaxf(tile_amax / 448.0f, 1.17549435e-38f);
    }
    auto q_e4m3_div = [&](float x) -> uint32_t {
      return static_cast<uint32_t>(static_cast<uint8_t>(
          __nv_cvt_float_to_fp8(__fdiv_rn(x, tile_scale), __NV_SATFINITE, __NV_E4M3)));
    };
    const uint32_t lo32 = q_e4m3_div(v0) | (q_e4m3_div(v1) << 8) |
                          (q_e4m3_div(v2) << 16) | (q_e4m3_div(v3) << 24);
    const uint32_t hi32 = q_e4m3_div(v4) | (q_e4m3_div(v5) << 8) |
                          (q_e4m3_div(v6) << 16) | (q_e4m3_div(v7) << 24);
    uint8_t* rec = fp8_pack_ptr + tok * fp8_pack_stride_bytes;
    reinterpret_cast<uint2*>(rec)[sub] = make_uint2(lo32, hi32);
    if ((sub & 15) == 0) {
      reinterpret_cast<float*>(rec + 512)[sub >> 4] = tile_scale;
    }

    const float warp_amax =
        fmaxf(tile_amax, __shfl_xor_sync(0xffffffffu, tile_amax, 16));
    const uint32_t warp_finite =
        tile_finite & __shfl_xor_sync(0xffffffffu, tile_finite, 16);
    if (lane == 0) {
      smKVMax[warp_id - kQWarps] = warp_amax;
      smKVFinite[warp_id - kQWarps] = warp_finite;
    }
  }
  __syncthreads();

  if (tx < kQThreads) {
    float q_amax = smQMax[0];
    uint32_t q_finite = smQFinite[0];
#pragma unroll
    for (int w = 1; w < kQWarps; ++w) {
      q_amax = fmaxf(q_amax, smQMax[w]);
      q_finite &= smQFinite[w];
    }
    const float q_scale =
        q_finite ? fmaxf(q_amax * (1.0f / 448.0f), 1e-12f) : 1.0f;
    const float inv_q = 1.0f / q_scale;
    if (tx == 0) {
      qc_scale_out[tok] = q_scale;
    }
    const uint2 pack = pack_f32x8_to_fp8_u2(v0, v1, v2, v3, v4, v5, v6, v7, inv_q);
    *reinterpret_cast<uint2*>(qc_fp8_out + tok * kQDim + tx * 8) = pack;
  } else if (kv_ptpc_fp8_out != nullptr) {
    const int sub = tx - kQThreads;
    const float kv_amax = fmaxf(smKVMax[0], smKVMax[1]);
    const uint32_t kv_finite = smKVFinite[0] & smKVFinite[1];
    const float kv_scale =
        kv_finite ? fmaxf(kv_amax * (1.0f / 448.0f), 1e-12f) : 1.0f;
    const float inv_kv = 1.0f / kv_scale;
    if (sub == 0) {
      kv_ptpc_scale_out[tok] = kv_scale;
    }
    const uint2 pack = pack_f32x8_to_fp8_u2(v0, v1, v2, v3, v4, v5, v6, v7, inv_kv);
    *reinterpret_cast<uint2*>(
        kv_ptpc_fp8_out + tok * kv_ptpc_fp8_stride0 + sub * 8) = pack;
  }
}

void fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41(
    const at::Tensor& q_c,
    const at::Tensor& q_norm_w,
    const at::Tensor& kv_lora,
    const at::Tensor& kv_norm_w,
    const at::Tensor& k_pe,
    const at::Tensor& cos_sin,
    const at::Tensor& positions,
    const c10::optional<at::Tensor>& q_bf16_out,
    at::Tensor& qc_fp8_out,
    at::Tensor& qc_scale_out,
    const c10::optional<at::Tensor>& kv_bf16_out,
    const c10::optional<at::Tensor>& kv_ptpc_fp8_out,
    const c10::optional<at::Tensor>& kv_ptpc_scale_out,
    at::Tensor& kv_cache_fp8_out,
    double eps_q,
    double eps_kv,
    int64_t rotary_dim,
    bool pow2_scale) {
  TORCH_CHECK(rotary_dim == 64,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 requires rotary_dim == 64");
  TORCH_CHECK(q_c.is_cuda() && kv_lora.is_cuda() && k_pe.is_cuda() && q_norm_w.is_cuda() &&
                  kv_norm_w.is_cuda() && positions.is_cuda() && cos_sin.is_cuda() &&
                  qc_fp8_out.is_cuda() && qc_scale_out.is_cuda() && kv_cache_fp8_out.is_cuda(),
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 requires CUDA tensors");
  const auto dev = q_c.device();
  TORCH_CHECK(kv_lora.device() == dev && k_pe.device() == dev &&
                  q_norm_w.device() == dev && kv_norm_w.device() == dev &&
                  positions.device() == dev && cos_sin.device() == dev &&
                  qc_fp8_out.device() == dev && qc_scale_out.device() == dev &&
                  kv_cache_fp8_out.device() == dev,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 requires all tensors on the same CUDA device");
  TORCH_CHECK(q_c.dim() == 2 && (q_c.size(1) == 1024 || q_c.size(1) == 1536) &&
                  q_c.stride(1) == 1 && q_c.stride(0) >= q_c.size(1) &&
                  (q_c.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(q_c.data_ptr()) & 15u) == 0u &&
                  q_c.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects 16B-aligned BF16 q_c [M, 1024|1536]");
  TORCH_CHECK(kv_lora.dim() == 2 && kv_lora.size(1) == 512 &&
                  kv_lora.stride(1) == 1 && kv_lora.stride(0) >= 512 &&
                  (kv_lora.stride(0) & 7) == 0 &&
                  kv_lora.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects BF16 kv_lora_in [M, 512]");
  TORCH_CHECK(k_pe.dim() == 2 && k_pe.size(1) == 64 &&
                  k_pe.stride(1) == 1 && k_pe.stride(0) >= 64 &&
                  (k_pe.stride(0) & 7) == 0 &&
                  k_pe.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects BF16 k_pe_in [M, 64]");
  const int64_t M = q_c.size(0);
  const int64_t q_dim = q_c.size(1);
  TORCH_CHECK(kv_lora.size(0) == M && k_pe.size(0) == M &&
                  ((reinterpret_cast<uintptr_t>(kv_lora.data_ptr()) |
                    reinterpret_cast<uintptr_t>(k_pe.data_ptr())) & 15u) == 0u,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 kv_lora/k_pe shape or alignment mismatch");
  TORCH_CHECK(q_norm_w.is_contiguous() && q_norm_w.numel() == q_dim &&
                  q_norm_w.scalar_type() == at::kBFloat16 &&
                  kv_norm_w.is_contiguous() && kv_norm_w.numel() == 512 &&
                  kv_norm_w.scalar_type() == at::kBFloat16,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects BF16 q_norm_w & kv_norm_w");
  TORCH_CHECK(positions.is_contiguous() && positions.dim() == 1 && positions.size(0) >= M &&
                  (positions.scalar_type() == at::kLong || positions.scalar_type() == at::kInt),
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects contiguous 1D int32/int64 positions");
  TORCH_CHECK(cos_sin.dim() == 2 && cos_sin.size(0) > 0 && cos_sin.size(1) == 64 &&
                  cos_sin.stride(1) == 1 &&
                  (cos_sin.scalar_type() == at::kBFloat16 ||
                   cos_sin.scalar_type() == at::kFloat),
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects BF16/FP32 cos_sin [N, 64]");
  TORCH_CHECK(M >= 0 && M <= INT32_MAX,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 gridDim.x overflow");

  TORCH_CHECK(qc_fp8_out.is_contiguous() && qc_fp8_out.dim() == 2 &&
                  qc_fp8_out.size(0) == M && qc_fp8_out.size(1) == q_dim &&
                  qc_fp8_out.scalar_type() == at::kFloat8_e4m3fn &&
                  (reinterpret_cast<uintptr_t>(qc_fp8_out.data_ptr()) & 15u) == 0u,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects 16B-aligned FP8 qc_fp8_out [M, q_dim]");
  TORCH_CHECK(qc_scale_out.is_contiguous() && qc_scale_out.numel() == M &&
                  qc_scale_out.scalar_type() == at::kFloat &&
                  (reinterpret_cast<uintptr_t>(qc_scale_out.data_ptr()) & 3u) == 0u,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects 4B-aligned FP32 qc_scale_out [M]");

  __nv_bfloat16* q_bf16_ptr = nullptr;
  if (q_bf16_out.has_value() && q_bf16_out->defined()) {
    const at::Tensor& t = *q_bf16_out;
    TORCH_CHECK(t.is_cuda() && t.device() == dev && t.is_contiguous() && t.dim() == 2 &&
                    t.size(0) == M && t.size(1) == q_dim &&
                    t.scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
                "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects 16B-aligned contiguous BF16 q_bf16_out [M, q_dim]");
    q_bf16_ptr = reinterpret_cast<__nv_bfloat16*>(t.data_ptr());
  }
  __nv_bfloat16* kv_bf16_ptr = nullptr;
  int64_t kv_bf16_stride0 = 0;
  if (kv_bf16_out.has_value() && kv_bf16_out->defined()) {
    const at::Tensor& t = *kv_bf16_out;
    TORCH_CHECK(t.is_cuda() && t.device() == dev && t.dim() == 2 && t.size(0) == M &&
                    t.size(1) == 512 && t.stride(1) == 1 && t.stride(0) >= 512 &&
                    (t.stride(0) & 7) == 0 && t.scalar_type() == at::kBFloat16 &&
                    (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
                "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects 16B-aligned BF16 kv_bf16_out [M, 512]");
    kv_bf16_ptr = reinterpret_cast<__nv_bfloat16*>(t.data_ptr());
    kv_bf16_stride0 = t.stride(0);
  }
  const bool has_kv_ptpc_fp8 = kv_ptpc_fp8_out.has_value() && kv_ptpc_fp8_out->defined();
  const bool has_kv_ptpc_scale = kv_ptpc_scale_out.has_value() && kv_ptpc_scale_out->defined();
  TORCH_CHECK(has_kv_ptpc_fp8 == has_kv_ptpc_scale,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 requires kv_ptpc_fp8_out and kv_ptpc_scale_out together");
  uint8_t* kv_ptpc_fp8_ptr = nullptr;
  float* kv_ptpc_scale_ptr = nullptr;
  int64_t kv_ptpc_fp8_stride0 = 0;
  if (has_kv_ptpc_fp8) {
    const at::Tensor& t = *kv_ptpc_fp8_out;
    TORCH_CHECK(t.is_cuda() && t.device() == dev && t.dim() == 2 && t.size(0) == M &&
                    t.size(1) == 512 && t.stride(1) == 1 && t.stride(0) >= 512 &&
                    (t.stride(0) & 15) == 0 &&
                    (t.scalar_type() == at::kFloat8_e4m3fn || t.scalar_type() == at::kByte) &&
                    (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
                "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects aligned FP8 kv_ptpc_fp8_out [M, 512]");
    const at::Tensor& ts = *kv_ptpc_scale_out;
    TORCH_CHECK(ts.is_cuda() && ts.device() == dev && ts.is_contiguous() &&
                    ts.numel() == M && ts.scalar_type() == at::kFloat &&
                    (reinterpret_cast<uintptr_t>(ts.data_ptr()) & 3u) == 0u,
                "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects contiguous FP32 kv_ptpc_scale_out [M]");
    kv_ptpc_fp8_ptr = static_cast<uint8_t*>(t.data_ptr());
    kv_ptpc_scale_ptr = ts.data_ptr<float>();
    kv_ptpc_fp8_stride0 = t.stride(0);
  }

  TORCH_CHECK(kv_cache_fp8_out.dim() == 2 && kv_cache_fp8_out.size(0) == M &&
                  kv_cache_fp8_out.stride(1) == 1 &&
                  ((kv_cache_fp8_out.scalar_type() == at::kByte &&
                    kv_cache_fp8_out.size(1) == 656) ||
                   (kv_cache_fp8_out.scalar_type() == at::kBFloat16 &&
                    kv_cache_fp8_out.size(1) == 328)),
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 expects uint8 [M, 656] or bf16 [M, 328] kv_cache_fp8_out");
  const int64_t fp8_pack_stride_bytes =
      kv_cache_fp8_out.stride(0) * static_cast<int64_t>(kv_cache_fp8_out.element_size());
  TORCH_CHECK(fp8_pack_stride_bytes >= 656 && (fp8_pack_stride_bytes & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(kv_cache_fp8_out.data_ptr()) & 15u) == 0u,
              "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 requires 16B-row-aligned kv_cache_fp8_out");
  if (M <= 0) return;

  uintptr_t out_begs[7];
  uintptr_t out_ends[7];
  int n_outs = 0;
  auto add_out = [&](uintptr_t b, size_t sz) {
    out_begs[n_outs] = b;
    out_ends[n_outs] = b + sz;
    ++n_outs;
  };
  add_out(reinterpret_cast<uintptr_t>(qc_fp8_out.data_ptr()),
          static_cast<size_t>(M) * static_cast<size_t>(q_dim));
  add_out(reinterpret_cast<uintptr_t>(qc_scale_out.data_ptr()),
          static_cast<size_t>(M) * sizeof(float));
  add_out(reinterpret_cast<uintptr_t>(kv_cache_fp8_out.data_ptr()),
          static_cast<size_t>(M - 1) * static_cast<size_t>(fp8_pack_stride_bytes) + 656u);
  if (q_bf16_ptr != nullptr) {
    add_out(reinterpret_cast<uintptr_t>(q_bf16_ptr),
            static_cast<size_t>(M) * static_cast<size_t>(q_dim) * sizeof(__nv_bfloat16));
  }
  if (kv_bf16_ptr != nullptr) {
    add_out(reinterpret_cast<uintptr_t>(kv_bf16_ptr),
            ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(kv_bf16_stride0) : 0u) +
             512u) *
                sizeof(__nv_bfloat16));
  }
  if (kv_ptpc_fp8_ptr != nullptr) {
    add_out(reinterpret_cast<uintptr_t>(kv_ptpc_fp8_ptr),
            (M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(kv_ptpc_fp8_stride0) : 0u) +
                512u);
    add_out(reinterpret_cast<uintptr_t>(kv_ptpc_scale_ptr),
            static_cast<size_t>(M) * sizeof(float));
  }
  for (int i = 0; i < n_outs; ++i) {
    for (int j = i + 1; j < n_outs; ++j) {
      TORCH_CHECK(ranges_disjoint_hy41(out_begs[i], out_ends[i], out_begs[j], out_ends[j]),
                  "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 outputs must be mutually disjoint");
    }
  }
  uintptr_t in_begs[7];
  uintptr_t in_ends[7];
  int n_ins = 0;
  auto add_in = [&](uintptr_t b, size_t sz) {
    in_begs[n_ins] = b;
    in_ends[n_ins] = b + sz;
    ++n_ins;
  };
  add_in(reinterpret_cast<uintptr_t>(q_c.data_ptr()),
         ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(q_c.stride(0)) : 0u) +
          static_cast<size_t>(q_dim)) *
             sizeof(__nv_bfloat16));
  add_in(reinterpret_cast<uintptr_t>(q_norm_w.data_ptr()),
         static_cast<size_t>(q_dim) * sizeof(__nv_bfloat16));
  add_in(reinterpret_cast<uintptr_t>(kv_lora.data_ptr()),
         ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(kv_lora.stride(0)) : 0u) +
          512u) *
             sizeof(__nv_bfloat16));
  add_in(reinterpret_cast<uintptr_t>(kv_norm_w.data_ptr()), 512u * sizeof(__nv_bfloat16));
  add_in(reinterpret_cast<uintptr_t>(k_pe.data_ptr()),
         ((M > 1 ? static_cast<size_t>(M - 1) * static_cast<size_t>(k_pe.stride(0)) : 0u) +
          64u) *
             sizeof(__nv_bfloat16));
  add_in(reinterpret_cast<uintptr_t>(cos_sin.data_ptr()),
         ((cos_sin.size(0) > 1
               ? static_cast<size_t>(cos_sin.size(0) - 1) * static_cast<size_t>(cos_sin.stride(0))
               : 0u) +
          64u) *
             static_cast<size_t>(cos_sin.element_size()));
  add_in(reinterpret_cast<uintptr_t>(positions.data_ptr()),
         static_cast<size_t>(M) * static_cast<size_t>(positions.element_size()));
  for (int i = 0; i < n_outs; ++i) {
    for (int j = 0; j < n_ins; ++j) {
      TORCH_CHECK(ranges_disjoint_hy41(out_begs[i], out_ends[i], in_begs[j], in_ends[j]),
                  "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 outputs must be disjoint from inputs");
    }
  }

  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int grid_m = static_cast<unsigned int>(M);
  const int64_t cache_rows = cos_sin.size(0);
  const float q_eps_f = static_cast<float>(eps_q);
  const float kv_eps_f = static_cast<float>(eps_kv);

  auto launch = [&](auto pos_tag, auto cache_tag, auto pow2_tag) {
    using PosT = decltype(pos_tag);
    using CacheT = decltype(cache_tag);
    constexpr bool kPow2 = decltype(pow2_tag)::value;
    if (q_dim == 1024) {
      fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41_kernel<1024, PosT, CacheT, kPow2>
          <<<grid_m, 192, 0, stream>>>(
              reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(kv_lora.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(k_pe.data_ptr()),
              reinterpret_cast<const CacheT*>(cos_sin.data_ptr()),
              positions.data_ptr<PosT>(),
              q_bf16_ptr,
              static_cast<uint8_t*>(qc_fp8_out.data_ptr()),
              qc_scale_out.data_ptr<float>(),
              kv_bf16_ptr,
              kv_ptpc_fp8_ptr,
              kv_ptpc_scale_ptr,
              static_cast<uint8_t*>(kv_cache_fp8_out.data_ptr()),
              q_c.stride(0),
              kv_lora.stride(0),
              k_pe.stride(0),
              cos_sin.stride(0),
              kv_bf16_stride0,
              kv_ptpc_fp8_stride0,
              fp8_pack_stride_bytes,
              cache_rows,
              q_eps_f,
              kv_eps_f);
    } else {
      fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41_kernel<1536, PosT, CacheT, kPow2>
          <<<grid_m, 256, 0, stream>>>(
              reinterpret_cast<const __nv_bfloat16*>(q_c.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(kv_lora.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(k_pe.data_ptr()),
              reinterpret_cast<const CacheT*>(cos_sin.data_ptr()),
              positions.data_ptr<PosT>(),
              q_bf16_ptr,
              static_cast<uint8_t*>(qc_fp8_out.data_ptr()),
              qc_scale_out.data_ptr<float>(),
              kv_bf16_ptr,
              kv_ptpc_fp8_ptr,
              kv_ptpc_scale_ptr,
              static_cast<uint8_t*>(kv_cache_fp8_out.data_ptr()),
              q_c.stride(0),
              kv_lora.stride(0),
              k_pe.stride(0),
              cos_sin.stride(0),
              kv_bf16_stride0,
              kv_ptpc_fp8_stride0,
              fp8_pack_stride_bytes,
              cache_rows,
              q_eps_f,
              kv_eps_f);
    }
  };
  auto dispatch_pow2 = [&](auto pos_tag, auto cache_tag) {
    if (pow2_scale) {
      launch(pos_tag, cache_tag, std::true_type{});
    } else {
      launch(pos_tag, cache_tag, std::false_type{});
    }
  };
  if (positions.scalar_type() == at::kLong) {
    if (cos_sin.scalar_type() == at::kBFloat16) {
      dispatch_pow2(int64_t{0}, __nv_bfloat16{});
    } else {
      dispatch_pow2(int64_t{0}, float{0.0f});
    }
  } else {
    if (cos_sin.scalar_type() == at::kBFloat16) {
      dispatch_pow2(int32_t{0}, __nv_bfloat16{});
    } else {
      dispatch_pow2(int32_t{0}, float{0.0f});
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(192, 4) roce_add_sys_fp8_quant_bf16_hy41_kernel(
    const __nv_bfloat16* __restrict__ local_ptr,
    const __nv_bfloat16* __restrict__ peer_sys_ptr,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ scale_out,
    float eff_routed_scale) {
  __shared__ float sm_warp_amax[6];
  __shared__ uint32_t sm_warp_finite[6];
  const int row = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int wid = tx >> 5;
  const int lane = tx & 31;

  const int64_t off = static_cast<int64_t>(row) * 1536 + tx * 8;
  const RocePack lp = roce_ld_global_pack(local_ptr + off);
  const RocePack pp = roce_ld_global_cv_pack(peer_sys_ptr + off);
  float a0, a1, a2, a3, a4, a5, a6, a7;
  float b0, b1, b2, b3, b4, b5, b6, b7;
  roce_unpack_bf16x2(lp.w[0], a0, a1);
  roce_unpack_bf16x2(lp.w[1], a2, a3);
  roce_unpack_bf16x2(lp.w[2], a4, a5);
  roce_unpack_bf16x2(lp.w[3], a6, a7);
  roce_unpack_bf16x2(pp.w[0], b0, b1);
  roce_unpack_bf16x2(pp.w[1], b2, b3);
  roce_unpack_bf16x2(pp.w[2], b4, b5);
  roce_unpack_bf16x2(pp.w[3], b6, b7);
  const float y0 = (a0 + b0) * eff_routed_scale;
  const float y1 = (a1 + b1) * eff_routed_scale;
  const float y2 = (a2 + b2) * eff_routed_scale;
  const float y3 = (a3 + b3) * eff_routed_scale;
  const float y4 = (a4 + b4) * eff_routed_scale;
  const float y5 = (a5 + b5) * eff_routed_scale;
  const float y6 = (a6 + b6) * eff_routed_scale;
  const float y7 = (a7 + b7) * eff_routed_scale;

  float amax = max_abs8_f32(y0, y1, y2, y3, y4, y5, y6, y7);
  uint32_t fin = all_finite8_f32_hy41(y0, y1, y2, y3, y4, y5, y6, y7) ? 1u : 0u;
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    fin &= __shfl_xor_sync(0xffffffffu, fin, mask);
  }
  if (lane == 0) {
    sm_warp_amax[wid] = amax;
    sm_warp_finite[wid] = fin;
  }
  __syncthreads();

  if (wid == 0) {
    float am = (lane < 6) ? sm_warp_amax[lane] : 0.0f;
    uint32_t fi = (lane < 6) ? sm_warp_finite[lane] : 1u;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, mask));
      fi &= __shfl_xor_sync(0xffffffffu, fi, mask);
    }
    if (lane == 0) {
      const float row_scale =
          fi ? fmaxf(am * (1.0f / 448.0f), 1e-12f) : 1.0f;
      sm_warp_amax[1] = 1.0f / row_scale;
      scale_out[row] = row_scale;
    }
  }
  __syncthreads();
  const float inv_scale = sm_warp_amax[1];
  const uint2 pack = pack_f32x8_to_fp8_u2(y0, y1, y2, y3, y4, y5, y6, y7, inv_scale);
  *reinterpret_cast<uint2*>(out_fp8 + static_cast<int64_t>(row) * 1536 + tx * 8) = pack;
}

void roce_add_sys_fp8_quant_bf16_hy41(
    const at::Tensor& local_bf16,
    const at::Tensor& peer_sys_bf16,
    at::Tensor& out_fp8,
    at::Tensor& scale_out,
    double eff_routed_scale) {
  TORCH_CHECK(local_bf16.is_cuda() && peer_sys_bf16.is_cuda() &&
                  out_fp8.is_cuda() && scale_out.is_cuda(),
              "roce_add_sys_fp8_quant_bf16_hy41 requires CUDA tensors");
  const auto dev = local_bf16.device();
  TORCH_CHECK(peer_sys_bf16.device() == dev && out_fp8.device() == dev &&
                  scale_out.device() == dev,
              "roce_add_sys_fp8_quant_bf16_hy41 requires all tensors on the same CUDA device");
  TORCH_CHECK(local_bf16.dim() == 2 && local_bf16.size(1) == 1536 &&
                  local_bf16.stride(1) == 1 && local_bf16.stride(0) >= 1536 &&
                  (local_bf16.stride(0) & 7) == 0 &&
                  local_bf16.scalar_type() == at::kBFloat16,
              "roce_add_sys_fp8_quant_bf16_hy41 expects BF16 local [M, 1536]");
  const int64_t M = local_bf16.size(0);
  TORCH_CHECK(M >= 0 && M <= INT32_MAX,
              "roce_add_sys_fp8_quant_bf16_hy41 M out of bounds");
  TORCH_CHECK(peer_sys_bf16.dim() == 2 && peer_sys_bf16.size(0) == M &&
                  peer_sys_bf16.size(1) == 1536 && peer_sys_bf16.stride(1) == 1 &&
                  peer_sys_bf16.stride(0) >= 1536 && (peer_sys_bf16.stride(0) & 7) == 0 &&
                  peer_sys_bf16.scalar_type() == at::kBFloat16,
              "roce_add_sys_fp8_quant_bf16_hy41 expects BF16 peer [M, 1536]");
  TORCH_CHECK(out_fp8.dim() == 2 && out_fp8.size(0) == M && out_fp8.size(1) == 1536 &&
                  out_fp8.stride(1) == 1 && out_fp8.stride(0) >= 1536 &&
                  (out_fp8.stride(0) & 15) == 0 &&
                  out_fp8.scalar_type() == at::kFloat8_e4m3fn,
              "roce_add_sys_fp8_quant_bf16_hy41 expects FP8 out [M, 1536]");
  TORCH_CHECK(scale_out.is_contiguous() && scale_out.numel() == M &&
                  scale_out.scalar_type() == at::kFloat,
              "roce_add_sys_fp8_quant_bf16_hy41 expects contiguous FP32 scale_out [M]");
  TORCH_CHECK(local_bf16.is_contiguous() && peer_sys_bf16.is_contiguous() &&
                  out_fp8.is_contiguous(),
              "roce_add_sys_fp8_quant_bf16_hy41 requires contiguous [M, 1536] tensors");
  const uintptr_t l_beg = reinterpret_cast<uintptr_t>(local_bf16.data_ptr());
  const uintptr_t p_beg = reinterpret_cast<uintptr_t>(peer_sys_bf16.data_ptr());
  const uintptr_t o_beg = reinterpret_cast<uintptr_t>(out_fp8.data_ptr());
  const uintptr_t s_beg = reinterpret_cast<uintptr_t>(scale_out.data_ptr());
  TORCH_CHECK((((l_beg | p_beg | o_beg) & 15u) == 0u) && ((s_beg & 3u) == 0u),
              "roce_add_sys_fp8_quant_bf16_hy41 requires 16B-aligned data pointers");
  if (M <= 0) return;
  const size_t l_sz =
      ((static_cast<size_t>(M - 1) * static_cast<size_t>(local_bf16.stride(0))) + 1536u) *
      sizeof(__nv_bfloat16);
  const size_t p_sz =
      ((static_cast<size_t>(M - 1) * static_cast<size_t>(peer_sys_bf16.stride(0))) + 1536u) *
      sizeof(__nv_bfloat16);
  const size_t o_sz =
      ((static_cast<size_t>(M - 1) * static_cast<size_t>(out_fp8.stride(0))) + 1536u);
  const size_t s_sz = static_cast<size_t>(M) * sizeof(float);
  TORCH_CHECK(ranges_disjoint_hy41(o_beg, o_beg + o_sz, l_beg, l_beg + l_sz) &&
                  ranges_disjoint_hy41(o_beg, o_beg + o_sz, p_beg, p_beg + p_sz) &&
                  ranges_disjoint_hy41(o_beg, o_beg + o_sz, s_beg, s_beg + s_sz) &&
                  ranges_disjoint_hy41(s_beg, s_beg + s_sz, l_beg, l_beg + l_sz) &&
                  ranges_disjoint_hy41(s_beg, s_beg + s_sz, p_beg, p_beg + p_sz),
              "roce_add_sys_fp8_quant_bf16_hy41 outputs must be disjoint from inputs");

  const c10::cuda::CUDAGuard guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  roce_add_sys_fp8_quant_bf16_hy41_kernel<<<static_cast<unsigned int>(M), 192, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(local_bf16.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(peer_sys_bf16.data_ptr()),
      static_cast<uint8_t*>(out_fp8.data_ptr()),
      scale_out.data_ptr<float>(),
      static_cast<float>(eff_routed_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(192, 4) roce_split_rs_finish_fp8_quant_hy41_kernel(
    const uint8_t* __restrict__ local_slice_bytes,
    uint8_t* __restrict__ out_fp8_bytes,
    float* __restrict__ scale_out,
    int32_t* __restrict__ counters,
    int64_t region_base,
    int32_t half_rows,
    int32_t recv_off,
    int32_t slot_bytes,
    int32_t tail_index,
    int32_t grid_x,
    int32_t rank,
    int32_t slots,
    float eff_routed_scale) {
  __shared__ float sm_warp_amax[6];
  __shared__ uint32_t sm_warp_finite[6];
  const int bx = static_cast<int>(blockIdx.x);
  const int tx = static_cast<int>(threadIdx.x);
  const int wid = tx >> 5;
  const int lane = tx & 31;
  const uint32_t epoch = roce_ld_relaxed_gpu_u32(&counters[0]);
  const uint32_t seq = epoch + 1u;
  const int64_t slot = static_cast<int64_t>(seq & 1u);
  const int peer_rank = 1 - rank;
  const uint8_t* region =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(region_base));
  const uint8_t* peer_slot =
      region + recv_off +
      (static_cast<int64_t>(peer_rank) * slots + slot) * static_cast<int64_t>(slot_bytes);

  for (int32_t row = bx; row < half_rows; row += grid_x) {
    const int64_t off = static_cast<int64_t>(row) * 3072 + tx * 16;
    const RocePack lp = roce_ld_global_pack(local_slice_bytes + off);
    const RocePack pp = roce_ld_relaxed_sys_pack(peer_slot + off);
    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;
    roce_unpack_bf16x2(lp.w[0], a0, a1);
    roce_unpack_bf16x2(lp.w[1], a2, a3);
    roce_unpack_bf16x2(lp.w[2], a4, a5);
    roce_unpack_bf16x2(lp.w[3], a6, a7);
    roce_unpack_bf16x2(pp.w[0], b0, b1);
    roce_unpack_bf16x2(pp.w[1], b2, b3);
    roce_unpack_bf16x2(pp.w[2], b4, b5);
    roce_unpack_bf16x2(pp.w[3], b6, b7);
    const float y0 = (a0 + b0) * eff_routed_scale;
    const float y1 = (a1 + b1) * eff_routed_scale;
    const float y2 = (a2 + b2) * eff_routed_scale;
    const float y3 = (a3 + b3) * eff_routed_scale;
    const float y4 = (a4 + b4) * eff_routed_scale;
    const float y5 = (a5 + b5) * eff_routed_scale;
    const float y6 = (a6 + b6) * eff_routed_scale;
    const float y7 = (a7 + b7) * eff_routed_scale;
    float amax = max_abs8_f32(y0, y1, y2, y3, y4, y5, y6, y7);
    uint32_t fin = all_finite8_f32_hy41(y0, y1, y2, y3, y4, y5, y6, y7) ? 1u : 0u;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
      fin &= __shfl_xor_sync(0xffffffffu, fin, mask);
    }
    if (lane == 0) {
      sm_warp_amax[wid] = amax;
      sm_warp_finite[wid] = fin;
    }
    __syncthreads();
    if (wid == 0) {
      float am = (lane < 6) ? sm_warp_amax[lane] : 0.0f;
      uint32_t fi = (lane < 6) ? sm_warp_finite[lane] : 1u;
#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, mask));
        fi &= __shfl_xor_sync(0xffffffffu, fi, mask);
      }
      if (lane == 0) {
        const float row_scale =
            fi ? fmaxf(am * (1.0f / 448.0f), 1e-12f) : 1.0f;
        sm_warp_amax[1] = 1.0f / row_scale;
        scale_out[row] = row_scale;
      }
    }
    __syncthreads();
    const float inv_scale = sm_warp_amax[1];
    const uint2 pack = pack_f32x8_to_fp8_u2(y0, y1, y2, y3, y4, y5, y6, y7, inv_scale);
    *reinterpret_cast<uint2*>(out_fp8_bytes + static_cast<int64_t>(row) * 1536 + tx * 8) = pack;
    if (row + grid_x < half_rows) {
      __syncthreads();
    }
  }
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

void roce_split_rs_finish_fp8_quant_hy41(
    const at::Tensor& inp,
    at::Tensor& out_fp8,
    at::Tensor& scale_out,
    at::Tensor& counters,
    int64_t region_base,
    int64_t recv_off,
    int64_t flag_off,
    int64_t ctrl_off,
    int64_t slot_bytes,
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
    double eff_routed_scale) {
  TORCH_CHECK(inp.is_cuda() && out_fp8.is_cuda() && scale_out.is_cuda() && counters.is_cuda(),
              "roce_split_rs_finish_fp8_quant_hy41 requires CUDA tensors");
  const auto dev = inp.device();
  TORCH_CHECK(out_fp8.device() == dev && scale_out.device() == dev && counters.device() == dev,
              "roce_split_rs_finish_fp8_quant_hy41 requires all tensors on the same CUDA device");
  TORCH_CHECK(inp.is_contiguous() && out_fp8.is_contiguous() && scale_out.is_contiguous() &&
                  counters.is_contiguous() &&
                  inp.scalar_type() == at::kBFloat16 &&
                  out_fp8.scalar_type() == at::kFloat8_e4m3fn &&
                  scale_out.scalar_type() == at::kFloat &&
                  counters.scalar_type() == at::kInt,
              "roce_split_rs_finish_fp8_quant_hy41 expects contiguous tensors");
  TORCH_CHECK(world_size == 2 && (rank == 0 || rank == 1) && hca_count >= 1 &&
                  world_size * hca_count <= 32 && slots >= 2,
              "roce_split_rs_finish_fp8_quant_hy41 expects TP=2 DirectMesh runtime");
  TORCH_CHECK(inp.dim() == 2 && out_fp8.dim() == 2,
              "roce_split_rs_finish_fp8_quant_hy41 expects 2D inp/out_fp8");
  const int64_t full_rows = inp.size(0);
  TORCH_CHECK((full_rows & 1) == 0 && out_fp8.size(0) * 2 == full_rows &&
                  inp.size(1) == 1536 && out_fp8.size(1) == 1536 &&
                  scale_out.numel() == out_fp8.size(0),
              "roce_split_rs_finish_fp8_quant_hy41 shape mismatch");
  TORCH_CHECK(tail_index > 0 && tail_index < counters.numel() &&
                  rung_index > 0 && rung_index < counters.numel() &&
                  arrival_index > 0 && arrival_index < counters.numel(),
              "roce_split_rs_finish_fp8_quant_hy41 counter index out of bounds");
  const int64_t half_rows = out_fp8.size(0);
  const int64_t half_bytes = half_rows * 1536 * 2;
  TORCH_CHECK((half_bytes & 15) == 0 && half_bytes <= slot_bytes &&
                  half_bytes < (1LL << 30) && slot_bytes <= INT32_MAX &&
                  recv_off >= 0 && recv_off <= INT32_MAX &&
                  half_rows <= INT32_MAX && grid_x >= 1 && grid_x <= 65536 &&
                  (grid_x & (grid_x - 1)) == 0 &&
                  (((reinterpret_cast<uintptr_t>(inp.data_ptr()) |
                     reinterpret_cast<uintptr_t>(out_fp8.data_ptr())) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(scale_out.data_ptr()) & 3u) == 0u),
              "roce_split_rs_finish_fp8_quant_hy41 alignment/slot_bytes mismatch");
  if (full_rows <= 0) {
    return;
  }
  const uintptr_t in_beg = reinterpret_cast<uintptr_t>(inp.data_ptr());
  const size_t in_sz = static_cast<size_t>(full_rows) * 1536u * sizeof(__nv_bfloat16);
  const uintptr_t out_beg = reinterpret_cast<uintptr_t>(out_fp8.data_ptr());
  const size_t out_sz = static_cast<size_t>(half_rows) * 1536u;
  const uintptr_t sc_beg = reinterpret_cast<uintptr_t>(scale_out.data_ptr());
  const size_t sc_sz = static_cast<size_t>(half_rows) * sizeof(float);
  const uintptr_t cnt_beg = reinterpret_cast<uintptr_t>(counters.data_ptr());
  const size_t cnt_sz = static_cast<size_t>(counters.numel()) * sizeof(int32_t);
  TORCH_CHECK(ranges_disjoint_hy41(out_beg, out_beg + out_sz, sc_beg, sc_beg + sc_sz) &&
                  ranges_disjoint_hy41(out_beg, out_beg + out_sz, cnt_beg, cnt_beg + cnt_sz) &&
                  ranges_disjoint_hy41(sc_beg, sc_beg + sc_sz, cnt_beg, cnt_beg + cnt_sz) &&
                  ranges_disjoint_hy41(out_beg, out_beg + out_sz, in_beg, in_beg + in_sz) &&
                  ranges_disjoint_hy41(sc_beg, sc_beg + sc_sz, in_beg, in_beg + in_sz) &&
                  ranges_disjoint_hy41(cnt_beg, cnt_beg + cnt_sz, in_beg, in_beg + in_sz),
              "roce_split_rs_finish_fp8_quant_hy41 buffers must be mutually disjoint");

  const uint32_t nbytes_u32 = static_cast<uint32_t>(half_bytes);
  const uint8_t* local_slice =
      static_cast<const uint8_t*>(inp.data_ptr()) + rank * half_bytes;
  const c10::cuda::CUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned int gx = static_cast<unsigned int>(grid_x);

  roce_split_wait_bytes_kernel<<<1u, 32, 0, stream>>>(
      counters.data_ptr<int32_t>(),
      region_base,
      nbytes_u32,
      static_cast<int32_t>(flag_off),
      static_cast<int32_t>(ctrl_off),
      static_cast<int32_t>(rung_index),
      static_cast<int32_t>(arrival_index),
      static_cast<int32_t>(world_size),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots),
      static_cast<int32_t>(flag_stride),
      static_cast<int32_t>(hca_count),
      static_cast<int32_t>(neighbor_lanes),
      ring4 ? 1 : 0,
      static_cast<int32_t>(single_lane_max_bytes));

  roce_split_rs_finish_fp8_quant_hy41_kernel<<<gx, 192, 0, stream>>>(
      local_slice,
      static_cast<uint8_t*>(out_fp8.data_ptr()),
      scale_out.data_ptr<float>(),
      counters.data_ptr<int32_t>(),
      region_base,
      static_cast<int32_t>(half_rows),
      static_cast<int32_t>(recv_off),
      static_cast<int32_t>(slot_bytes),
      static_cast<int32_t>(tail_index),
      static_cast<int32_t>(grid_x),
      static_cast<int32_t>(rank),
      static_cast<int32_t>(slots),
      static_cast<float>(eff_routed_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY(hy41_sm121, m) {
  m.def("ihc_fold_mean_f32(Tensor x, Tensor residual, Tensor post_gates, int row_idx) -> Tensor");
  m.def("clamped_swiglu_bf16(Tensor gate_up, float limit) -> Tensor");
  m.def("clamped_swiglu_bf16_out(Tensor gate_up, Tensor(a!) out, float limit) -> ()");
  m.def("roce_stage_v4(Tensor(a!) dst_sys, Tensor src_gpu) -> ()");
  m.def("roce_add_sys_bf16_v4(Tensor local_bf16, Tensor peer_sys_bf16) -> Tensor");
  m.def("sink_mla_extend_bf16(Tensor q, Tensor kv_flat, Tensor indices, Tensor? sinks, Tensor(a!) out, float sm_scale) -> ()");
  m.def("roce_oneshot_allreduce_rmsnorm_bf16(Tensor inp, Tensor? residual, Tensor weight, Tensor(a!) norm_out, Tensor(b!)? residual_out, Tensor(c!) counters, int region_base, int recv_off, int flag_off, int send_off, int ctrl_off, int slot_bytes, int stage_index, int tail_index, int rung_index, int arrival_index, int grid_x, int world_size, int rank, int slots, int flag_stride, int hca_count, int neighbor_lanes, bool ring4, int single_lane_max_bytes, float eps) -> ()");
  m.def("roce_split_allreduce_rmsnorm_bf16(Tensor inp, Tensor? residual, Tensor weight, Tensor(a!) norm_out, Tensor(b!)? residual_out, Tensor(c!) counters, int region_base, int recv_off, int flag_off, int send_off, int ctrl_off, int slot_bytes, int stage_index, int tail_index, int rung_index, int arrival_index, int grid_x, int world_size, int rank, int slots, int flag_stride, int hca_count, int neighbor_lanes, bool ring4, int single_lane_max_bytes, float eps) -> ()");
  m.def("topk16_sigmoid_bias_512(Tensor logits, Tensor bias, Tensor? is_padding, bool renormalize, float routed_scaling_factor, Tensor(a!) weights_out, Tensor(b!) ids_out) -> ()");
  m.def("fused_sigmoid_gate_mul_bf16(Tensor x, Tensor gate) -> Tensor");
  m.def("engram_lookup_norm_bf16(Tensor table, Tensor? scales, Tensor hashes, int vocab_start, int vocab_end, Tensor gamma, float eps, Tensor(a!) out) -> ()");
  m.def("engram_gated_update_bf16(Tensor hidden, Tensor proj, Tensor hashes, Tensor key_norm, Tensor query_norm, Tensor pre_gamma, Tensor hc_scales, float eps) -> Tensor");
  m.def("engram_gated_update_carry_bf16(Tensor hidden, Tensor? mlp_out, Tensor? post_gates, Tensor proj, Tensor hashes, Tensor key_norm, Tensor query_norm, Tensor pre_gamma, Tensor hc_scales, float eps, Tensor(a!) out) -> ()");
  m.def("ihc_boundary_h3072_hc4_bf16(Tensor residual, Tensor? x, Tensor? post, Tensor weight, Tensor hc_scale, Tensor hc_base, Tensor? norm_weight, float magnitude, float hc_eps, float post_eps, float rms_eps, float variance_eps, bool round_before_norm, Tensor(a!)? residual_out, Tensor(b!) hidden_out, Tensor(c!) post_out) -> ()");
  m.def("dfly_local_add_top2_bf16(Tensor base_logits, Tensor delta_logits, float scale, int vocab_start, int valid_vocab, Tensor(a!) pack_out) -> ()");
  m.def("dfly_combine_top2_pack(Tensor gathered_pack, Tensor active, int step, Tensor(a!) previous_out, Tensor(b!) draft_tokens_out, Tensor(c!)? top2_id_out, Tensor(d!)? top2_margin_out) -> ()");
  m.def("dfly_local_add_top8_bf16(Tensor base_logits, Tensor delta_logits, float scale, int vocab_start, int valid_vocab, Tensor(a!) pack_out) -> ()");
  m.def("dfly_combine_top8_sample_pack(Tensor gathered_pack, Tensor active, Tensor idx_mapping, Tensor temperature, Tensor seeds, Tensor anchors, int step, float temp_scale, bool prob_enable, Tensor(a!) previous_out, Tensor(b!) draft_tokens_out, Tensor(c!)? top2_id_out, Tensor(d!)? top2_margin_out, Tensor(e!) sparse_ids_out, Tensor(f!) sparse_probs_out, Tensor(g!) sparse_chosen_prob_out, Tensor(h!) sparse_chosen_id_out) -> ()");
  m.def("mla_uk_cat_w8a16_bf16(Tensor q, Tensor w_uk_fp8, Tensor w_uk_scale, Tensor(a!) out_q_cat) -> ()");
  m.def("mla_uv_w8a16_bf16(Tensor x, Tensor w_uv_fp8, Tensor w_uv_scale, Tensor(a!) out) -> ()");
  m.def("linear_w8a16_ue8m0_bf16(Tensor x, Tensor weight_fp8, Tensor weight_scale_inv, Tensor? bias, Tensor? residual, Tensor(a!) out) -> ()");
  m.def("linear_w8a16_ptpc_bf16(Tensor x, Tensor weight_fp8, Tensor weight_scale, Tensor? bias, Tensor? residual, Tensor(a!) out) -> ()");
  m.def("linear_w8a16_ptpc_f32(Tensor x, Tensor weight_fp8, Tensor weight_scale, Tensor? bias, Tensor(a!) out) -> ()");
  m.def("linear_w8a16_ptpc_gated_bf16(Tensor x, Tensor gate, Tensor weight_fp8, Tensor weight_scale, Tensor? bias, Tensor? residual, Tensor(a!) out) -> ()");
  m.def("linear_w8a16_ptpc_pair_bf16(Tensor x, Tensor w1_fp8, Tensor ws1, Tensor(a!) out1, Tensor w2_fp8, Tensor ws2, Tensor(b!) out2) -> ()");
  m.def("dequant_fp8_rowscale_bf16(Tensor w_fp8, Tensor scale_f32, Tensor(a!) out_bf16) -> ()");
  m.def("local_argmax_bf16(Tensor logits, int vocab_start, int valid_vocab, Tensor(a!) pack_out) -> ()");
  m.def("copy_match_hy41(Tensor idx_mapping, Tensor history, Tensor total_len, Tensor(a!) sources, int min_match, int lookahead) -> ()");
  m.def("copy_alloc_hy41(Tensor idx_mapping, Tensor total_len, Tensor sources, Tensor num_sampled, Tensor verified, Tensor cut, Tensor(a!) int_state, Tensor(b!) float_state, Tensor(c!) chosen, Tensor(d!) estimates, Tensor(e!) alloc, Tensor(f!)? all_use_copy_out, int lookahead, int block_steps, int initial) -> ()");
  m.def("copy_apply_hy41(Tensor idx_mapping, Tensor history, Tensor chosen, Tensor estimates, Tensor(a!) int_state, Tensor dfly_drafts, Tensor dfly_confidences, Tensor(b!) drafts_out, Tensor(c!) confidences_out, Tensor(d!) planned_out, bool force_copy) -> ()");
  m.def("fused_mrope_norm_hy41_bf16(Tensor q_c, Tensor kv_lora, Tensor q_norm_w, Tensor kv_norm_w, Tensor rope_pos, Tensor cos_sin, float q_eps, float kv_eps, Tensor(a!) q_out, Tensor(b!) kv_out, Tensor(c!) k_pe_out) -> ()");
  m.def("rope_into_hy41_bf16(Tensor rope_pos, Tensor src, Tensor cos_sin, Tensor(a!) dst) -> ()");
  m.def("moe_mul_sum_top16_k1536_bf16(Tensor inputs, Tensor topk_weights, Tensor? topk_ids, Tensor(a!) outputs) -> ()");
  m.def("per_token_fp8_quant_bf16(Tensor x, Tensor(a!) out_fp8, Tensor(b!) scale_out) -> ()");
  m.def("fused_sigmoid_gate_mul_fp8_quant_bf16(Tensor x, Tensor gate, Tensor(a!) out_fp8, Tensor(b!) scale_out) -> ()");
  m.def("unpack_swa_prefix_fp8_ds_mla_bf16(Tensor kv_rows, Tensor block_table, Tensor query_start_loc, Tensor seq_lens, Tensor(a!) out_kv_c, Tensor(b!) out_k_pe, int block_size, int block_stride_rows, int prefix_cap, int window_minus_1) -> ()");
  m.def("swa_sink_mha_prefill_bf16(Tensor q, Tensor q_kv_nope_v, Tensor q_k_pe, Tensor? prefix_kv_nope_v, Tensor? prefix_k_pe, Tensor query_start_loc, Tensor seq_lens, Tensor? sinks, Tensor(a!) out, float sm_scale, int window_size, int prefix_cap) -> ()");
  m.def("swa_sink_mha_prefill_bf16_offset(Tensor q, Tensor q_kv_nope_v, Tensor q_k_pe, Tensor? prefix_kv_nope_v, Tensor? prefix_k_pe, Tensor query_start_loc, Tensor seq_lens, Tensor? sinks, Tensor(a!) out, float sm_scale, int window_size, int prefix_cap, int q_row_offset, int kv_row_offset) -> ()");
  m.def("pack_moe_sp_latent_route_hy41(Tensor latent_bf16, Tensor topk_weights_f32, Tensor topk_ids_i32, Tensor(a!) pack_out_bf16) -> ()");
  m.def("unpack_moe_sp_latent_route_hy41(Tensor pack_in_bf16, Tensor(a!) latent_out_bf16, Tensor(b!) topk_weights_out_f32, Tensor(c!) topk_ids_out_i32) -> ()");
  m.def("roce_split_allgather_bf16(Tensor inp, Tensor(a!) out, Tensor(b!) counters, int region_base, int recv_off, int flag_off, int send_off, int ctrl_off, int slot_bytes, int stage_index, int tail_index, int rung_index, int arrival_index, int grid_x, int world_size, int rank, int slots, int flag_stride, int hca_count, int neighbor_lanes, bool ring4, int single_lane_max_bytes) -> ()");
  m.def("roce_split_ag_begin_bf16(Tensor inp, Tensor(a!) out, Tensor(b!) counters, int region_base, int send_off, int ctrl_off, int slot_bytes, int stage_index, int rung_index, int grid_x, int rank, int single_lane_max_bytes) -> ()");
  m.def("roce_split_ag_finish_bf16(Tensor(a!) out, Tensor(b!) counters, int region_base, int recv_off, int flag_off, int ctrl_off, int slot_bytes, int tail_index, int rung_index, int arrival_index, int grid_x, int world_size, int rank, int slots, int flag_stride, int hca_count, int neighbor_lanes, bool ring4, int single_lane_max_bytes) -> ()");
  m.def("roce_split_reducescatter_rmsnorm_bf16(Tensor inp, Tensor? weight, Tensor(a!) out, Tensor(b!) counters, int region_base, int recv_off, int flag_off, int send_off, int ctrl_off, int slot_bytes, int stage_index, int tail_index, int rung_index, int arrival_index, int grid_x, int world_size, int rank, int slots, int flag_stride, int hca_count, int neighbor_lanes, bool ring4, int single_lane_max_bytes, float eps) -> ()");
  m.def("roce_split_rs_begin_bf16(Tensor inp, Tensor(a!) counters, int region_base, int send_off, int ctrl_off, int slot_bytes, int stage_index, int rung_index, int grid_x, int rank, int single_lane_max_bytes) -> ()");
  m.def("roce_split_rs_finish_plain_bf16(Tensor inp, Tensor(a!) out, Tensor(b!) counters, int region_base, int recv_off, int flag_off, int ctrl_off, int slot_bytes, int tail_index, int rung_index, int arrival_index, int grid_x, int world_size, int rank, int slots, int flag_stride, int hca_count, int neighbor_lanes, bool ring4, int single_lane_max_bytes) -> ()");
  m.def("build_moe_window_tiles_hy41(Tensor topk_ids, Tensor topk_weights, Tensor(a!) counts, Tensor(b!) pad_starts, Tensor(c!) pair_slots, Tensor(d!) sorted_token_ids, Tensor(e!) sorted_weights, Tensor(f!) tile_expert, Tensor(g!) tile_m_offset, Tensor(h!) meta_out, int block_m) -> ()");
  m.def("nvfp4_quant_bf16_hy41(Tensor x, Tensor(a!) out_fp4_u8, Tensor(b!) out_sf_u8, Tensor(c!) out_gscale_f32) -> ()");
  m.def("clamped_swiglu_nvfp4_quant_bf16_hy41(Tensor gate_up, Tensor meta, Tensor(a!) out_fp4_u8, Tensor(b!) out_sf_u8, float limit) -> ()");
  m.def("unswizzle_humming_active_experts_fp4_hy41(Tensor hum_w, Tensor hum_sf, Tensor w_byte_idx, Tensor sf_byte_idx, Tensor counts, Tensor(a!) out_w, Tensor(b!) out_sf, bool nib_swap) -> ()");
  m.def("moe_l2_combine_cast_zero_f32_bf16_hy41(Tensor(a!) acc_f32, Tensor(b!) out_bf16) -> ()");
  m.def("roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16(Tensor inp, Tensor ar_norm_weight, Tensor residual, Tensor post, Tensor ihc_weight, Tensor hc_scale, Tensor hc_base, Tensor ihc_norm_weight, Tensor(a!)? residual_out, Tensor(b!) hidden_out, Tensor(c!) post_out, Tensor(d!) counters, int region_base, int recv_off, int flag_off, int send_off, int ctrl_off, int slot_bytes, int stage_index, int tail_index, int rung_index, int arrival_index, int grid_x, int world_size, int rank, int slots, int flag_stride, int hca_count, int neighbor_lanes, bool ring4, int single_lane_max_bytes, float ar_eps, float magnitude, float hc_eps, float post_eps, float rms_eps, float variance_eps, bool round_before_norm) -> ()");
  m.def("router_gemm_topk16_512_bf16(Tensor x, Tensor weight, Tensor bias, Tensor? is_padding, bool renormalize, float routed_scaling_factor, Tensor(a!) logits_scratch, Tensor(b!) done_cnt, Tensor(c!) weights_out, Tensor(d!) ids_out) -> ()");
  m.def("dfly_lc_dual_rmsnorm_cat_bf16(Tensor hidden, Tensor prev_embed, Tensor h_weight, Tensor e_weight, float h_eps, float e_eps, Tensor(a!) out_cat) -> ()");
  m.def("dfly_conf_survival_gate_f32(Tensor conf_probs, Tensor active, Tensor(a!) cum_surv_buf, Tensor(b!) alive_flag_out, int step, int min_keep_steps, float min_survival) -> ()");
  m.def("dfly_out_proj_add_top2_ptpc_bf16(Tensor low, Tensor? slot_scale, int step, Tensor w_fp8, Tensor w_scale, Tensor? bias, Tensor local_base, Tensor? alive_flag, Tensor(a!) cta_scratch, Tensor(b!) done_cnt, int vocab_start, int valid_vocab, Tensor(c!) pack_out) -> ()");
  m.def("dfly_out_proj_add_top8_ptpc_bf16(Tensor low, Tensor? slot_scale, int step, Tensor w_fp8, Tensor w_scale, Tensor? bias, Tensor local_base, Tensor? alive_flag, Tensor(a!) cta_scratch, Tensor(b!) done_cnt, int vocab_start, int valid_vocab, Tensor(c!) pack_out) -> ()");
  m.def("dfly_combine_top8_bush_step0_pack(Tensor gathered_pack, Tensor active, int step, Tensor(a!) previous_out, Tensor(b!) draft_tokens_out, Tensor(c!)? top2_id_out, Tensor(d!)? top2_margin_out, Tensor(e!) top3_id_out, Tensor(f!) top3_margin_out) -> ()");
  m.def("dfly_extract_alt1_top2_pack(Tensor gathered_pack, Tensor active, Tensor(a!) alt1_id_out, Tensor(b!) alt1_margin_out, Tensor(c!)? alt1_top2_id_out=None) -> ()");
  m.def("dfly_update_step1_phase_gate(Tensor active, Tensor idx_mapping, Tensor next_prefill_lens, Tensor? alive_in, bool gate_enable, Tensor(a!) flag_out) -> ()");
  m.def("dfly_combine_top8_prob_bush_pack(Tensor gathered_pack, Tensor active, Tensor idx_mapping, Tensor temperatures, Tensor seeds, Tensor anchors, int step, float temp_scale, bool prob_enable, Tensor(a!) previous_out, Tensor(b!) draft_tokens_out, Tensor(c!)? top2_id_out, Tensor(d!)? top2_margin_out, Tensor(e!)? top3_id_out, Tensor(f!)? top3_margin_out, Tensor(g!) sparse_ids_out, Tensor(h!) sparse_probs_out, Tensor(i!) sparse_chosen_prob_out, Tensor(j!) sparse_chosen_id_out) -> ()");
  m.def("moe_prefill_w4a4_hy41(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor w13_hum, Tensor s13_hum, Tensor gs13, Tensor w2_hum, Tensor s2_hum, Tensor gs2, Tensor(a!) counts, Tensor(b!) pad_starts, Tensor(c!) pair_slots, Tensor(d!) sorted_tok, Tensor(e!) sorted_w, Tensor(f!) tile_exp, Tensor(g!) tile_moff, Tensor(h!) meta, Tensor(i!) a1_fp4, Tensor(j!) a1_sf, Tensor(k!) a1_gs, Tensor(l!) a2_fp4, Tensor(m!) a2_sf, Tensor(n!) a2_gs, Tensor(o!) buf1536, Tensor(p!) out, float swiglu_limit) -> ()");
  m.def("moe_prefill_w4a8_hy41(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor w13_hum, Tensor s13_hum, Tensor gs13, Tensor w2_hum, Tensor s2_hum, Tensor gs2, Tensor(a!) counts, Tensor(b!) pad_starts, Tensor(c!) pair_slots, Tensor(d!) sorted_tok, Tensor(e!) sorted_w, Tensor(f!) tile_exp, Tensor(g!) tile_moff, Tensor(h!) meta, Tensor(i!) a1_fp8, Tensor(j!) a1_sfa32, Tensor(k!) a2_fp8, Tensor(l!) a2_sfa32, Tensor(m!) buf1536, Tensor(n!) out, float swiglu_limit) -> ()");
  m.def("sink_mla_extend_logical_bf16(Tensor q, Tensor kv_rows, Tensor logical_indices, Tensor req_ids, Tensor block_table, Tensor? sinks, Tensor(a!) out, float sm_scale, int block_size, int block_stride_rows) -> ()");
  m.def("ihc_boundary_h3072_hc4_fp8_bf16(Tensor residual, Tensor? x, Tensor? post, Tensor weight, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, float magnitude, float hc_eps, float post_eps, float rms_eps, float variance_eps, bool round_before_norm, Tensor(a!)? residual_out, Tensor(b!)? hidden_out, Tensor(c!) post_out, Tensor(d!) out_fp8, Tensor(e!) scale_out) -> ()");
  m.def("clamped_swiglu_fp8_quant_bf16(Tensor gate_up, Tensor(a!) out_fp8, Tensor(b!) scale_out, float limit) -> ()");
  m.def("add_rmsnorm_h3072_bf16(Tensor(a!) out, Tensor add1, Tensor? add2, Tensor? norm_weight, float eps) -> ()");
  m.def("unpack_quant_swa_prefix_fp8_ds_mla_hy41(Tensor kv_rows, Tensor block_table, Tensor query_start_loc, Tensor seq_lens, Tensor(a!) out_kv_c_fp8, Tensor(b!) out_kv_c_scale, Tensor(c!) out_k_pe, int block_size, int block_stride_rows, int prefix_cap, int window_minus_1) -> ()");
  m.def("unpack_moe_sp_route_hy41(Tensor pack_in_bf16, Tensor(a!) topk_weights_out_f32, Tensor(b!) topk_ids_out_i32) -> ()");
  m.def("fused_mrope_norm_kv_fp8_ds_mla_hy41(Tensor q_c, Tensor kv_lora, Tensor q_norm_w, Tensor kv_norm_w, Tensor rope_pos, Tensor cos_sin, float q_eps, float kv_eps, bool pow2_scale, Tensor(a!) q_out, Tensor(b!)? kv_bf16_out, Tensor(c!) fp8_pack_out) -> ()");
  m.def("scatter_fp8_ds_mla_2half_slots_hy41(Tensor r0_fp8, Tensor r1_fp8, Tensor(a!) kv_rows_u8, Tensor slot_mapping, int num_tokens, int block_size, int block_stride_rows) -> ()");
  m.def("per_token_fp8_quant_cat2_bf16_hy41(Tensor x_left, Tensor x_right, Tensor(a!) out_fp8, Tensor(b!) scale_out) -> ()");
  m.def("linear_w8a16_bf16round_res_hy41(Tensor x, Tensor weight_fp8, Tensor weight_scale, Tensor? bias, Tensor? residual, Tensor(a!) out) -> ()");
  m.def("moe_prefill_w4a4_fp8buf_hy41(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor w13_hum, Tensor s13_hum, Tensor gs13, Tensor w2_hum, Tensor s2_hum, Tensor gs2, Tensor(a!) counts, Tensor(b!) pad_starts, Tensor(c!) pair_slots, Tensor(d!) sorted_tok, Tensor(e!) sorted_w, Tensor(f!) tile_exp, Tensor(g!) tile_moff, Tensor(h!) meta, Tensor(i!) a1_fp4, Tensor(j!) a1_sf, Tensor(k!) a1_gs, Tensor(l!) a2_fp4, Tensor(m!) a2_sf, Tensor(n!) a2_gs, Tensor(o!) buf_fp8, Tensor(p!) buf_scale, Tensor(q!) out, float swiglu_limit) -> ()");
  m.def("moe_prefill_w4a8_fp8buf_hy41(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor w13_hum, Tensor s13_hum, Tensor gs13, Tensor w2_hum, Tensor s2_hum, Tensor gs2, Tensor(a!) counts, Tensor(b!) pad_starts, Tensor(c!) pair_slots, Tensor(d!) sorted_tok, Tensor(e!) sorted_w, Tensor(f!) tile_exp, Tensor(g!) tile_moff, Tensor(h!) meta, Tensor(i!) a1_fp8, Tensor(j!) a1_sfa32, Tensor(k!) a2_fp8, Tensor(l!) a2_sfa32, Tensor(m!) buf_fp8, Tensor(n!) buf_scale, Tensor(o!) out, float swiglu_limit) -> ()");
  m.def("linear_w8a8_ptpc_res_bf16_hy41(Tensor x_fp8, Tensor x_scale, Tensor weight_fp8, Tensor weight_scale, Tensor? bias, Tensor? residual, Tensor(a!) out) -> ()");
  m.def("mla_uk_cat_w8a8_bf16_hy41(Tensor q, Tensor w_uk_fp8, Tensor w_uk_scale, Tensor(a!) scratch_u8, Tensor(b!) out_q_cat) -> ()");
  m.def("mla_uv_w8a8_bf16_hy41(Tensor x, Tensor w_uv_fp8, Tensor w_uv_scale, Tensor(a!) scratch_u8, Tensor(b!) out) -> ()");
  m.def("mla_uv_w8a8_smem_bm32_bn256_hy41(Tensor x, Tensor w_uv_fp8, Tensor w_uv_scale, Tensor(a!) out) -> ()");
  m.def("mla_uk_w8a8_smem_bm32_bn256_hy41(Tensor q, Tensor w_uk_fp8, Tensor w_uk_scale, Tensor(a!) out_q_cat) -> ()");
  m.def("fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41(Tensor q_c_in, Tensor q_norm_w, Tensor kv_lora_in, Tensor kv_norm_w, Tensor k_pe_in, Tensor cos_sin_cache, Tensor positions, Tensor(a!)? q_bf16_out, Tensor(b!) qc_fp8_out, Tensor(c!) qc_scale_out, Tensor(d!)? kv_bf16_out, Tensor(e!)? kv_ptpc_fp8_out, Tensor(f!)? kv_ptpc_scale_out, Tensor(g!) kv_cache_fp8_out, float eps_q, float eps_kv, int rotary_dim, bool pow2_scale) -> ()");
  m.def("roce_add_sys_fp8_quant_bf16_hy41(Tensor local_bf16, Tensor peer_sys_bf16, Tensor(a!) out_fp8, Tensor(b!) scale_out, float eff_routed_scale) -> ()");
  m.def("roce_split_rs_finish_fp8_quant_hy41(Tensor inp, Tensor(a!) out_fp8, Tensor(b!) scale_out, Tensor(c!) counters, int region_base, int recv_off, int flag_off, int ctrl_off, int slot_bytes, int tail_index, int rung_index, int arrival_index, int grid_x, int world_size, int rank, int slots, int flag_stride, int hca_count, int neighbor_lanes, bool ring4, int single_lane_max_bytes, float eff_routed_scale) -> ()");
  m.def("set_stream_l2_persisting_hy41(int base_ptr, int num_bytes) -> ()", &set_stream_l2_persisting_hy41);
}

TORCH_LIBRARY_IMPL(hy41_sm121, CUDA, m) {
  m.impl("ihc_fold_mean_f32", &ihc_fold_mean_f32);
  m.impl("clamped_swiglu_bf16", &clamped_swiglu_bf16);
  m.impl("clamped_swiglu_bf16_out", &clamped_swiglu_bf16_out);
  m.impl("roce_stage_v4", &roce_stage_v4);
  m.impl("roce_add_sys_bf16_v4", &roce_add_sys_bf16_v4);
  m.impl("sink_mla_extend_bf16", &sink_mla_extend_bf16);
  m.impl("roce_oneshot_allreduce_rmsnorm_bf16", &roce_oneshot_allreduce_rmsnorm_bf16);
  m.impl("roce_split_allreduce_rmsnorm_bf16", &roce_split_allreduce_rmsnorm_bf16);
  m.impl("topk16_sigmoid_bias_512", &topk16_sigmoid_bias_512);
  m.impl("fused_sigmoid_gate_mul_bf16", &fused_sigmoid_gate_mul_bf16);
  m.impl("engram_lookup_norm_bf16", &engram_lookup_norm_bf16);
  m.impl("engram_gated_update_bf16", &engram_gated_update_bf16);
  m.impl("engram_gated_update_carry_bf16", &engram_gated_update_carry_bf16);
  m.impl("ihc_boundary_h3072_hc4_bf16", &ihc_boundary_h3072_hc4_bf16);
  m.impl("dfly_local_add_top2_bf16", &dfly_local_add_top2_bf16);
  m.impl("dfly_combine_top2_pack", &dfly_combine_top2_pack);
  m.impl("dfly_local_add_top8_bf16", &dfly_local_add_top8_bf16);
  m.impl("dfly_combine_top8_sample_pack", &dfly_combine_top8_sample_pack);
  m.impl("mla_uk_cat_w8a16_bf16", &mla_uk_cat_w8a16_bf16);
  m.impl("mla_uv_w8a16_bf16", &mla_uv_w8a16_bf16);
  m.impl("linear_w8a16_ue8m0_bf16", &linear_w8a16_ue8m0_bf16);
  m.impl("linear_w8a16_ptpc_bf16", &linear_w8a16_ptpc_bf16);
  m.impl("linear_w8a16_ptpc_f32", &linear_w8a16_ptpc_f32);
  m.impl("linear_w8a16_ptpc_gated_bf16", &linear_w8a16_ptpc_gated_bf16);
  m.impl("linear_w8a16_ptpc_pair_bf16", &linear_w8a16_ptpc_pair_bf16);
  m.impl("dequant_fp8_rowscale_bf16", &dequant_fp8_rowscale_bf16);
  m.impl("local_argmax_bf16", &local_argmax_bf16);
  m.impl("copy_match_hy41", &copy_match_hy41);
  m.impl("copy_alloc_hy41", &copy_alloc_hy41);
  m.impl("copy_apply_hy41", &copy_apply_hy41);
  m.impl("fused_mrope_norm_hy41_bf16", &fused_mrope_norm_hy41_bf16);
  m.impl("rope_into_hy41_bf16", &rope_into_hy41_bf16);
  m.impl("moe_mul_sum_top16_k1536_bf16", &moe_mul_sum_top16_k1536_bf16);
  m.impl("per_token_fp8_quant_bf16", &per_token_fp8_quant_bf16);
  m.impl("fused_sigmoid_gate_mul_fp8_quant_bf16", &fused_sigmoid_gate_mul_fp8_quant_bf16);
  m.impl("unpack_swa_prefix_fp8_ds_mla_bf16", &unpack_swa_prefix_fp8_ds_mla_bf16);
  m.impl("swa_sink_mha_prefill_bf16", &swa_sink_mha_prefill_bf16);
  m.impl("swa_sink_mha_prefill_bf16_offset", &swa_sink_mha_prefill_bf16_offset);
  m.impl("pack_moe_sp_latent_route_hy41", &pack_moe_sp_latent_route_hy41);
  m.impl("unpack_moe_sp_latent_route_hy41", &unpack_moe_sp_latent_route_hy41);
  m.impl("roce_split_allgather_bf16", &roce_split_allgather_bf16);
  m.impl("roce_split_ag_begin_bf16", &roce_split_ag_begin_bf16);
  m.impl("roce_split_ag_finish_bf16", &roce_split_ag_finish_bf16);
  m.impl("roce_split_reducescatter_rmsnorm_bf16", &roce_split_reducescatter_rmsnorm_bf16);
  m.impl("roce_split_rs_begin_bf16", &roce_split_rs_begin_bf16);
  m.impl("roce_split_rs_finish_plain_bf16", &roce_split_rs_finish_plain_bf16);
  m.impl("build_moe_window_tiles_hy41", &build_moe_window_tiles_hy41);
  m.impl("nvfp4_quant_bf16_hy41", &nvfp4_quant_bf16_hy41);
  m.impl("clamped_swiglu_nvfp4_quant_bf16_hy41", &clamped_swiglu_nvfp4_quant_bf16_hy41);
  m.impl("unswizzle_humming_active_experts_fp4_hy41", &unswizzle_humming_active_experts_fp4_hy41);
  m.impl("moe_l2_combine_cast_zero_f32_bf16_hy41", &moe_l2_combine_cast_zero_f32_bf16_hy41);
  m.impl("roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16", &roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16);
  m.impl("router_gemm_topk16_512_bf16", &router_gemm_topk16_512_bf16);
  m.impl("dfly_lc_dual_rmsnorm_cat_bf16", &dfly_lc_dual_rmsnorm_cat_bf16);
  m.impl("dfly_conf_survival_gate_f32", &dfly_conf_survival_gate_f32);
  m.impl("dfly_out_proj_add_top2_ptpc_bf16", &dfly_out_proj_add_top2_ptpc_bf16);
  m.impl("dfly_out_proj_add_top8_ptpc_bf16", &dfly_out_proj_add_top8_ptpc_bf16);
  m.impl("dfly_combine_top8_bush_step0_pack", &dfly_combine_top8_bush_step0_pack);
  m.impl("dfly_extract_alt1_top2_pack", &dfly_extract_alt1_top2_pack);
  m.impl("dfly_update_step1_phase_gate", &dfly_update_step1_phase_gate);
  m.impl("dfly_combine_top8_prob_bush_pack", &dfly_combine_top8_prob_bush_pack);
  m.impl("moe_prefill_w4a4_hy41", &moe_prefill_w4a4_hy41);
  m.impl("moe_prefill_w4a8_hy41", &moe_prefill_w4a8_hy41);
  m.impl("sink_mla_extend_logical_bf16", &sink_mla_extend_logical_bf16);
  m.impl("ihc_boundary_h3072_hc4_fp8_bf16", &ihc_boundary_h3072_hc4_fp8_bf16);
  m.impl("clamped_swiglu_fp8_quant_bf16", &clamped_swiglu_fp8_quant_bf16);
  m.impl("add_rmsnorm_h3072_bf16", &add_rmsnorm_h3072_bf16);
  m.impl("unpack_quant_swa_prefix_fp8_ds_mla_hy41", &unpack_quant_swa_prefix_fp8_ds_mla_hy41);
  m.impl("unpack_moe_sp_route_hy41", &unpack_moe_sp_route_hy41);
  m.impl("fused_mrope_norm_kv_fp8_ds_mla_hy41", &fused_mrope_norm_kv_fp8_ds_mla_hy41);
  m.impl("scatter_fp8_ds_mla_2half_slots_hy41", &scatter_fp8_ds_mla_2half_slots_hy41);
  m.impl("per_token_fp8_quant_cat2_bf16_hy41", &per_token_fp8_quant_cat2_bf16_hy41);
  m.impl("linear_w8a16_bf16round_res_hy41", &linear_w8a16_bf16round_res_hy41);
  m.impl("moe_prefill_w4a4_fp8buf_hy41", &moe_prefill_w4a4_fp8buf_hy41);
  m.impl("moe_prefill_w4a8_fp8buf_hy41", &moe_prefill_w4a8_fp8buf_hy41);
  m.impl("linear_w8a8_ptpc_res_bf16_hy41", &linear_w8a8_ptpc_res_bf16_hy41);
  m.impl("mla_uk_cat_w8a8_bf16_hy41", &mla_uk_cat_w8a8_bf16_hy41);
  m.impl("mla_uv_w8a8_bf16_hy41", &mla_uv_w8a8_bf16_hy41);
  m.impl("mla_uv_w8a8_smem_bm32_bn256_hy41", &mla_uv_w8a8_smem_bm32_bn256_hy41);
  m.impl("mla_uk_w8a8_smem_bm32_bn256_hy41", &mla_uk_w8a8_smem_bm32_bn256_hy41);
  m.impl("fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41", &fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41);
  m.impl("roce_add_sys_fp8_quant_bf16_hy41", &roce_add_sys_fp8_quant_bf16_hy41);
  m.impl("roce_split_rs_finish_fp8_quant_hy41", &roce_split_rs_finish_fp8_quant_hy41);
}
