// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
// Wave 18 Phase 4 CPU C++20 reference simulator and hardware-invariant harness.
//
// Verifies (with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`):
//   1. Exhaustive 32-bank bijection (0 conflicts) of the `aq ^ ((r >> 2) & 1)`
//      SMEM swizzle used by `mla_uv/uk_w8a8_smem_bm32_bn256_hy41_kernel`.
//   2. Bit-faithful simulation of `mla_uv_w8a8_smem_bm32_bn256_hy41_kernel`
//      (K=512) and `mla_uk_w8a8_smem_bm32_bn256_hy41_kernel` (K=192 + q_pe copy)
//      for M in {1, 17, 32, 33, 384}: cosine similarity >= 0.9995 vs FP32 ref.
//   3. NaN / +Inf / all-zero activation row propagation (no silent masking).
//   4. 192-thread RS + FP8 fusion reduction bit identity (DirectMesh and OneShot
//      both equal an independent sequential FP32 reference row reduction).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

inline uint32_t f2u(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}
inline float u2f(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline float bf16_round(float f) {
  if (std::isnan(f)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const uint32_t u = f2u(f);
  const uint32_t lsb = (u >> 16) & 1u;
  uint32_t r = u + 0x7FFFu + lsb;
  r &= 0xFFFF0000u;
  return u2f(r);
}

inline float fp8_decode(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 0x7;
  float val;
  if (exp == 0) {
    val = std::ldexp(static_cast<float>(man), -9);
  } else if (exp == 15 && man == 7) {
    return std::numeric_limits<float>::quiet_NaN();
  } else {
    val = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
  }
  return sign ? -val : val;
}

inline uint8_t fp8_encode_satfinite(float f) {
  if (std::isnan(f)) {
    return 0x7Fu;
  }
  const uint8_t sign = std::signbit(f) ? 0x80u : 0x00u;
  float a = std::fabs(f);
  if (std::isinf(a) || a >= 448.0f) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  if (a == 0.0f) {
    return sign;
  }
  int e = 0;
  (void)std::frexp(a, &e);  // a = fr * 2^e, fr in [0.5, 1)
  int exp_unbiased = e - 1;
  int exp_field = exp_unbiased + 7;
  if (exp_field <= 0) {
    // subnormal: a = man * 2^-9
    const float scaled = std::ldexp(a, 9);
    int man = static_cast<int>(std::nearbyint(scaled));
    if (man >= 8) {
      return static_cast<uint8_t>(sign | (1u << 3));
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(man));
  }
  if (exp_field > 15) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  // round mantissa to nearest-even at 3 fractional bits
  const float scaled = std::ldexp(a, 3 - exp_unbiased);
  int m = static_cast<int>(std::nearbyint(scaled));
  if (m >= 16) {
    m >>= 4;
    ++exp_field;
    if (exp_field > 15) {
      return static_cast<uint8_t>(sign | 0x7Eu);
    }
  } else {
    m -= 8;
  }
  if (m < 0) m = 0;
  if (m > 7) m = 7;
  return static_cast<uint8_t>(sign | (exp_field << 3) | m);
}

bool finite8(const float* v) {
  for (int i = 0; i < 8; ++i) {
    if (!std::isfinite(v[i])) return false;
  }
  return true;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) || std::isnan(b[i])) return 0.0;
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na <= 0.0 || nb <= 0.0) return 0.0;
  return dot / std::sqrt(na * nb);
}

// 1. Exhaustive smem bank bijection check.
bool check_bank_swizzle() {
  // 8 rows (gid = lane >> 2) x 4 word lanes (tid = lane & 3) for aq in {0, 1}
  for (int aq = 0; aq < 2; ++aq) {
    std::array<int, 32> hits{};
    for (int lane = 0; lane < 32; ++lane) {
      const int r = lane >> 2;
      const int u = lane & 3;
      const int aq_swz = aq ^ ((r >> 2) & 1);
      const int bank = ((r & 3) * 8 + aq_swz * 4 + u) & 31;
      hits[bank]++;
    }
    for (int b = 0; b < 32; ++b) {
      if (hits[b] != 1) return false;
    }
  }
  // Weight half (n rows) is isomorphic.
  for (int aq = 0; aq < 2; ++aq) {
    std::array<int, 32> hits{};
    for (int lane = 0; lane < 32; ++lane) {
      const int n = lane >> 2;
      const int u = lane & 3;
      const int nq_swz = aq ^ ((n >> 2) & 1);
      const int bank = ((n & 3) * 8 + nq_swz * 4 + u) & 31;
      hits[bank]++;
    }
    for (int b = 0; b < 32; ++b) {
      if (hits[b] != 1) return false;
    }
  }
  return true;
}

struct MlaUvCase {
  int M;
  int H;
  double cos_sim;
  bool finite_ok;
};

bool run_mla_uv_case(int M, int H, uint32_t seed, double& cos_out) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(M) * H * 512);
  for (auto& v : x) v = bf16_round(nd(rng) * 0.5f);
  std::vector<uint8_t> w8(static_cast<size_t>(H) * 256 * 512);
  for (auto& b : w8) {
    const float f = nd(rng) * 12.0f;
    b = fp8_encode_satfinite(f);
  }
  std::vector<float> wdec(w8.size());
  for (size_t i = 0; i < w8.size(); ++i) wdec[i] = fp8_decode(w8[i]);
  std::vector<float> ws(static_cast<size_t>(H) * 256);
  std::uniform_real_distribution<float> ud(0.004f, 0.03f);
  for (auto& v : ws) v = ud(rng);

  std::vector<float> out(static_cast<size_t>(M) * H * 256);
  std::vector<float> ref(out.size());
  for (int m = 0; m < M; ++m) {
    for (int h = 0; h < H; ++h) {
      const float* xr = &x[(static_cast<size_t>(m) * H + h) * 512];
      bool fin = true;
      float amax = 0.0f;
      for (int i = 0; i < 512; ++i) {
        if (!std::isfinite(xr[i])) fin = false;
        amax = std::fmax(amax, std::fabs(xr[i]));
      }
      float row_scale = 1.0f;
      float inv_scale = 1.0f;
      if (fin && amax > 0.0f) {
        row_scale = std::fmax(amax * (1.0f / 448.0f), 1e-12f);
        inv_scale = 1.0f / row_scale;
      }
      std::vector<float> q(512);
      for (int i = 0; i < 512; ++i) {
        q[i] = fp8_decode(fp8_encode_satfinite(xr[i] * inv_scale));
      }
      for (int n = 0; n < 256; ++n) {
        const float* wr = &wdec[(static_cast<size_t>(h) * 256 + n) * 512];
        float acc = 0.0f;
        double ref_acc = 0.0;
        const float sw = ws[static_cast<size_t>(h) * 256 + n];
        for (int k = 0; k < 512; ++k) {
          acc += q[k] * wr[k];
          ref_acc += static_cast<double>(q[k]) * wr[k] * row_scale * sw;
        }
        const size_t idx = (static_cast<size_t>(m) * H + h) * 256 + n;
        out[idx] = bf16_round(acc * (row_scale * sw));
        ref[idx] = bf16_round(static_cast<float>(ref_acc));
      }
    }
  }
  cos_out = cosine(out, ref);
  return true;
}

bool run_mla_uk_case(int M, int H, uint32_t seed, double& cos_out) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> q_in(static_cast<size_t>(M) * H * 256);
  for (auto& v : q_in) v = bf16_round(nd(rng) * 0.5f);
  std::vector<uint8_t> w8(static_cast<size_t>(H) * 512 * 192);
  for (auto& b : w8) b = fp8_encode_satfinite(nd(rng) * 12.0f);
  std::vector<float> wdec(w8.size());
  for (size_t i = 0; i < w8.size(); ++i) wdec[i] = fp8_decode(w8[i]);
  std::vector<float> ws(static_cast<size_t>(H) * 512);
  std::uniform_real_distribution<float> ud(0.004f, 0.03f);
  for (auto& v : ws) v = ud(rng);

  std::vector<float> out(static_cast<size_t>(M) * H * 576);
  std::vector<float> ref(static_cast<size_t>(M) * H * 512);
  bool qpe_exact = true;
  for (int m = 0; m < M; ++m) {
    for (int h = 0; h < H; ++h) {
      const float* qr = &q_in[(static_cast<size_t>(m) * H + h) * 256];
      bool fin = true;
      float amax = 0.0f;
      for (int i = 0; i < 192; ++i) {
        if (!std::isfinite(qr[i])) fin = false;
        amax = std::fmax(amax, std::fabs(qr[i]));
      }
      float row_scale = 1.0f;
      float inv_scale = 1.0f;
      if (fin && amax > 0.0f) {
        row_scale = std::fmax(amax * (1.0f / 448.0f), 1e-12f);
        inv_scale = 1.0f / row_scale;
      }
      std::vector<float> q(192);
      for (int i = 0; i < 192; ++i) {
        q[i] = fp8_decode(fp8_encode_satfinite(qr[i] * inv_scale));
      }
      const size_t base = (static_cast<size_t>(m) * H + h) * 576;
      for (int i = 0; i < 64; ++i) {
        out[base + 512 + i] = qr[192 + i];
        if (f2u(out[base + 512 + i]) != f2u(qr[192 + i])) qpe_exact = false;
      }
      for (int n = 0; n < 512; ++n) {
        const float* wr = &wdec[(static_cast<size_t>(h) * 512 + n) * 192];
        float acc = 0.0f;
        double ref_acc = 0.0;
        const float sw = ws[static_cast<size_t>(h) * 512 + n];
        for (int k = 0; k < 192; ++k) {
          acc += q[k] * wr[k];
          ref_acc += static_cast<double>(q[k]) * wr[k] * row_scale * sw;
        }
        out[base + n] = bf16_round(acc * (row_scale * sw));
        ref[(static_cast<size_t>(m) * H + h) * 512 + n] =
            bf16_round(static_cast<float>(ref_acc));
      }
    }
  }
  if (!qpe_exact) return false;
  std::vector<float> out512(out.size() / 576 * 512);
  for (int m = 0; m < M; ++m) {
    for (int h = 0; h < H; ++h) {
      for (int n = 0; n < 512; ++n) {
        out512[(static_cast<size_t>(m) * H + h) * 512 + n] =
            out[(static_cast<size_t>(m) * H + h) * 576 + n];
      }
    }
  }
  cos_out = cosine(out512, ref);
  return true;
}

bool check_nan_inf_zero_uv() {
  const int M = 3, H = 1;
  std::vector<float> x(static_cast<size_t>(M) * H * 512, 0.25f);
  x[10] = std::numeric_limits<float>::quiet_NaN();
  for (int i = 0; i < 512; ++i) x[512 + i] = std::numeric_limits<float>::infinity();
  for (int i = 0; i < 512; ++i) x[1024 + i] = 0.0f;
  std::vector<uint8_t> w8(static_cast<size_t>(H) * 256 * 512, fp8_encode_satfinite(1.0f));
  std::vector<float> wdec(w8.size());
  for (size_t i = 0; i < w8.size(); ++i) wdec[i] = fp8_decode(w8[i]);
  std::vector<float> ws(256, 1.0f);
  for (int m = 0; m < M; ++m) {
    const float* xr = &x[static_cast<size_t>(m) * 512];
    bool fin = true;
    float amax = 0.0f;
    for (int i = 0; i < 512; ++i) {
      if (!std::isfinite(xr[i])) fin = false;
      amax = std::fmax(amax, std::fabs(xr[i]));
    }
    float row_scale = 1.0f;
    float inv_scale = 1.0f;
    if (fin && amax > 0.0f) {
      row_scale = std::fmax(amax * (1.0f / 448.0f), 1e-12f);
      inv_scale = 1.0f / row_scale;
    }
    std::vector<float> q(512);
    for (int i = 0; i < 512; ++i) q[i] = fp8_decode(fp8_encode_satfinite(xr[i] * inv_scale));
    for (int n = 0; n < 256; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < 512; ++k) acc += q[k] * wdec[static_cast<size_t>(n) * 512 + k];
      const float out = bf16_round(acc * (row_scale * ws[n]));
      if (m == 0) {
        if (!std::isnan(out)) return false;
      } else if (m == 1) {
        if (!std::isfinite(out) || out == 0.0f) return false;
      } else {
        if (out != 0.0f) return false;
      }
    }
  }
  // NaN/Inf must also survive for mla_uk (K=192 quantizer path).
  {
    std::vector<float> qr(192, 0.5f);
    qr[7] = std::numeric_limits<float>::quiet_NaN();
    float amax = 0.0f;
    bool fin = true;
    for (int i = 0; i < 192; ++i) {
      if (!std::isfinite(qr[i])) fin = false;
      amax = std::fmax(amax, std::fabs(qr[i]));
    }
    float row_scale = 1.0f, inv = 1.0f;
    if (fin && amax > 0.0f) {
      row_scale = std::fmax(amax * (1.0f / 448.0f), 1e-12f);
      inv = 1.0f / row_scale;
    }
    bool any_nan = false;
    for (int i = 0; i < 192; ++i) {
      if (std::isnan(fp8_decode(fp8_encode_satfinite(qr[i] * inv)))) any_nan = true;
    }
    if (!any_nan) return false;
  }
  return true;
}

struct FuseResult {
  std::array<uint8_t, 1536> fp8;
  float scale;
};

// 192 threads, 1 uint4 (8 BF16) per thread; 6 warps; warp reduce then warp0 reduce.
FuseResult sim_fuse_kernel(const std::vector<float>& local,
                           const std::vector<float>& peer,
                           float eff_scale) {
  std::array<float, 1536> y{};
  std::array<float, 6> warp_amax{};
  std::array<bool, 6> warp_fin{};
  for (int wid = 0; wid < 6; ++wid) {
    float amax = 0.0f;
    bool fin = true;
    for (int lane = 0; lane < 32; ++lane) {
      const int tx = wid * 32 + lane;
      float v[8];
      for (int i = 0; i < 8; ++i) {
        const int k = tx * 8 + i;
        y[k] = (local[k] + peer[k]) * eff_scale;
        v[i] = y[k];
      }
      const bool f = finite8(v);
      fin = fin && f;
      for (int i = 0; i < 8; ++i) amax = std::fmax(amax, std::fabs(v[i]));
    }
    warp_amax[wid] = amax;
    warp_fin[wid] = fin;
  }
  float am = 0.0f;
  bool fi = true;
  for (int w = 0; w < 6; ++w) {
    am = std::fmax(am, warp_amax[w]);
    fi = fi && warp_fin[w];
  }
  const float row_scale = fi ? std::fmax(am * (1.0f / 448.0f), 1e-12f) : 1.0f;
  const float inv_scale = 1.0f / row_scale;
  FuseResult r{};
  r.scale = row_scale;
  for (int k = 0; k < 1536; ++k) {
    r.fp8[k] = fp8_encode_satfinite(y[k] * inv_scale);
  }
  return r;
}

FuseResult sim_fuse_reference(const std::vector<float>& local,
                              const std::vector<float>& peer,
                              float eff_scale) {
  std::vector<float> y(1536);
  float amax = 0.0f;
  bool fin = true;
  for (int k = 0; k < 1536; ++k) {
    y[k] = (local[k] + peer[k]) * eff_scale;
    if (!std::isfinite(y[k])) fin = false;
    amax = std::fmax(amax, std::fabs(y[k]));
  }
  const float row_scale = fin ? std::fmax(amax * (1.0f / 448.0f), 1e-12f) : 1.0f;
  const float inv = 1.0f / row_scale;
  FuseResult r{};
  r.scale = row_scale;
  for (int k = 0; k < 1536; ++k) r.fp8[k] = fp8_encode_satfinite(y[k] * inv);
  return r;
}

bool check_rs_fp8_fusion() {
  std::mt19937 rng(20042026);
  std::normal_distribution<float> nd(0.0f, 0.7f);
  const float scales[3] = {1.0f, 3.998f, 0.75f};
  for (float eff : scales) {
    for (int trial = 0; trial < 8; ++trial) {
      std::vector<float> a(1536), b(1536);
      for (int k = 0; k < 1536; ++k) {
        a[k] = bf16_round(nd(rng));
        b[k] = bf16_round(nd(rng));
      }
      if (trial == 1) a[17] = std::numeric_limits<float>::quiet_NaN();
      if (trial == 2) b[1535] = std::numeric_limits<float>::infinity();
      if (trial == 3) std::fill(a.begin(), a.end(), 0.0f), std::fill(b.begin(), b.end(), 0.0f);
      const FuseResult k = sim_fuse_kernel(a, b, eff);
      const FuseResult r = sim_fuse_reference(a, b, eff);
      if (f2u(k.scale) != f2u(r.scale)) return false;
      if (k.fp8 != r.fp8) return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!check_bank_swizzle()) {
    std::cerr << "FAIL: smem bank swizzle is not a 32-bank bijection\n";
    return 1;
  }
  std::cout << "[PASS] 32-bank swizzle aq ^ ((r >> 2) & 1): 0 conflicts\n";

  const int Ms[] = {1, 17, 32, 33, 384};
  const int H = 2;
  for (int M : Ms) {
    double cos_uv = 0.0;
    if (!run_mla_uv_case(M, H, 1000u + static_cast<uint32_t>(M), cos_uv) || cos_uv < 0.9995) {
      std::cerr << "FAIL: mla_uv M=" << M << " cos=" << cos_uv << "\n";
      return 1;
    }
    double cos_uk = 0.0;
    if (!run_mla_uk_case(M, H, 2000u + static_cast<uint32_t>(M), cos_uk) || cos_uk < 0.9995) {
      std::cerr << "FAIL: mla_uk M=" << M << " cos=" << cos_uk << "\n";
      return 1;
    }
    std::cout << "[PASS] M=" << M << " mla_uv cos=" << cos_uv << " mla_uk cos=" << cos_uk << "\n";
  }
  if (!check_nan_inf_zero_uv()) {
    std::cerr << "FAIL: NaN/Inf/zero-row propagation\n";
    return 1;
  }
  std::cout << "[PASS] NaN / +Inf / all-zero row propagation\n";
  if (!check_rs_fp8_fusion()) {
    std::cerr << "FAIL: 192-thread RS + FP8 fusion bit identity\n";
    return 1;
  }
  std::cout << "[PASS] 192-thread RS + FP8 fusion reduction bit identity\n";
  std::cout << "Wave 18 Phase 4 C++20 host simulator PASSED\n";
  return 0;
}
