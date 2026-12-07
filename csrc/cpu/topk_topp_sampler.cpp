// Copyright 2026 The Spyre-Inference Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Portions adapted from vLLM (https://github.com/vllm-project/vllm),
// Copyright contributors to the vLLM project, Apache-2.0.

// Top-k / top-p logit filters, ported from vLLM's CPU backend: the AVX512 and
// AVX2 paths from vllm#43452, the VSX and VXE paths from vllm#62440.
//
// Spyre departs from upstream so top-k matches apply_top_k_top_p_pytorch,
// the filter the host sampler used before these kernels:
//  * top-k keeps every token tied with the k-th value (upstream keeps exactly
//    k, which drops ties that fp16 logits hit often), and selects the k-th
//    value exactly when the pivot search does not land on it;
//  * top-k + top-p runs top-p exactly on the top-k survivors, instead of
//    upstream's full-vocab top-p pass.
// Top-p alone is upstream's kernel, including a row whose k is outside (0, V)
// in a batch that also has top-k rows. Its cut can differ from a full sort by
// a few boundary tokens. It does not drop below the requested probability mass.

#include "cpu_fast_exp.hpp"
#include "cpu_types.hpp"

#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace {
constexpr float kPadSentinel = -1e30f;      // logits below this are PAD
constexpr float kBoundaryTol = 1e-5f;       // near-max tolerance for p <= 0
constexpr int kMeanStdSampleN = 8192;       // mean/std sample cap
constexpr int kBsearchMaxIters = 32;        // binary-search iteration cap
constexpr int kTernarySearchMaxIters = 18;  // matches Triton
constexpr float kKDuplicateTol = 1e-9f;     // tie tolerance for top-k (Triton)
#if defined(__powerpc__) || defined(__s390x__)
constexpr bool kTrimIdleWork = true;  // skip unused duplicate counts
#else
constexpr bool kTrimIdleWork = false;
#endif
}  // namespace

// Matches _NORMAL_CDF_TO_SIGMA_TABLE in topk_topp_triton.py (200 entries).
static const float NORMAL_CDF_TO_SIGMA_TABLE[200] = {
    3.656f,  3.650f,  3.650f, 3.650f, 3.626f, 3.626f, 3.626f, 3.514f, 3.514f,
    3.503f,  3.503f,  3.434f, 3.434f, 3.428f, 3.428f, 3.387f, 3.380f, 3.380f,
    3.376f,  3.373f,  3.373f, 3.356f, 3.354f, 3.354f, 3.291f, 3.249f, 3.234f,
    3.214f,  3.198f,  3.198f, 3.185f, 3.177f, 3.177f, 3.165f, 3.164f, 3.161f,
    3.138f,  3.120f,  3.115f, 3.113f, 3.093f, 3.066f, 3.054f, 3.043f, 3.037f,
    3.023f,  2.993f,  2.991f, 2.976f, 2.970f, 2.952f, 2.946f, 2.932f, 2.908f,
    2.902f,  2.895f,  2.886f, 2.874f, 2.861f, 2.844f, 2.836f, 2.810f, 2.801f,
    2.790f,  2.784f,  2.779f, 2.767f, 2.757f, 2.745f, 2.733f, 2.723f, 2.716f,
    2.693f,  2.678f,  2.671f, 2.656f, 2.649f, 2.629f, 2.611f, 2.595f, 2.592f,
    2.585f,  2.574f,  2.550f, 2.543f, 2.534f, 2.521f, 2.518f, 2.497f, 2.485f,
    2.468f,  2.450f,  2.441f, 2.430f, 2.412f, 2.402f, 2.389f, 2.383f, 2.377f,
    2.364f,  2.349f,  2.338f, 2.332f, 2.319f, 2.310f, 2.301f, 2.282f, 2.274f,
    2.266f,  2.250f,  2.242f, 2.236f, 2.226f, 2.215f, 2.207f, 2.196f, 2.179f,
    2.171f,  2.162f,  2.147f, 2.135f, 2.121f, 2.109f, 2.095f, 2.085f, 2.073f,
    2.063f,  2.045f,  2.030f, 2.016f, 2.003f, 1.992f, 1.983f, 1.972f, 1.960f,
    1.949f,  1.940f,  1.928f, 1.912f, 1.897f, 1.881f, 1.869f, 1.854f, 1.838f,
    1.824f,  1.807f,  1.792f, 1.779f, 1.764f, 1.751f, 1.739f, 1.726f, 1.711f,
    1.697f,  1.685f,  1.668f, 1.652f, 1.636f, 1.622f, 1.603f, 1.585f, 1.568f,
    1.551f,  1.534f,  1.513f, 1.499f, 1.480f, 1.464f, 1.441f, 1.422f, 1.394f,
    1.373f,  1.347f,  1.320f, 1.296f, 1.270f, 1.246f, 1.219f, 1.190f, 1.163f,
    1.135f,  1.104f,  1.073f, 1.041f, 1.006f, 0.969f, 0.931f, 0.894f, 0.851f,
    0.806f,  0.757f,  0.702f, 0.643f, 0.574f, 0.498f, 0.405f, 0.288f, 0.134f,
    -0.110f, -3.813f,
};

// Matches _PERCENTILE_TO_STD_TABLE in topk_topp_triton.py (200 entries).
static const float PERCENTILE_TO_STD_TABLE[200] = {
    2.576f,  2.319f,  2.178f,  2.064f,  1.968f,  1.892f,  1.819f,  1.757f,
    1.708f,  1.659f,  1.616f,  1.568f,  1.526f,  1.492f,  1.456f,  1.420f,
    1.382f,  1.342f,  1.309f,  1.280f,  1.249f,  1.221f,  1.193f,  1.169f,
    1.145f,  1.121f,  1.095f,  1.073f,  1.050f,  1.030f,  1.008f,  0.987f,
    0.966f,  0.945f,  0.926f,  0.910f,  0.891f,  0.871f,  0.854f,  0.837f,
    0.819f,  0.803f,  0.784f,  0.767f,  0.753f,  0.734f,  0.719f,  0.702f,
    0.690f,  0.675f,  0.658f,  0.640f,  0.625f,  0.609f,  0.595f,  0.578f,
    0.564f,  0.550f,  0.537f,  0.521f,  0.509f,  0.495f,  0.481f,  0.466f,
    0.453f,  0.439f,  0.424f,  0.410f,  0.397f,  0.383f,  0.370f,  0.356f,
    0.343f,  0.330f,  0.316f,  0.302f,  0.289f,  0.274f,  0.261f,  0.247f,
    0.235f,  0.223f,  0.209f,  0.196f,  0.184f,  0.172f,  0.159f,  0.149f,
    0.137f,  0.124f,  0.112f,  0.100f,  0.086f,  0.074f,  0.062f,  0.050f,
    0.035f,  0.023f,  0.009f,  -0.003f, -0.015f, -0.027f, -0.039f, -0.052f,
    -0.063f, -0.074f, -0.085f, -0.097f, -0.109f, -0.122f, -0.134f, -0.147f,
    -0.158f, -0.171f, -0.184f, -0.196f, -0.210f, -0.223f, -0.235f, -0.248f,
    -0.261f, -0.275f, -0.289f, -0.302f, -0.317f, -0.328f, -0.341f, -0.353f,
    -0.368f, -0.382f, -0.396f, -0.410f, -0.426f, -0.439f, -0.452f, -0.465f,
    -0.480f, -0.493f, -0.507f, -0.521f, -0.537f, -0.551f, -0.568f, -0.582f,
    -0.597f, -0.614f, -0.628f, -0.643f, -0.658f, -0.673f, -0.691f, -0.706f,
    -0.721f, -0.738f, -0.754f, -0.769f, -0.789f, -0.808f, -0.824f, -0.838f,
    -0.857f, -0.877f, -0.893f, -0.912f, -0.929f, -0.947f, -0.965f, -0.983f,
    -1.003f, -1.027f, -1.050f, -1.070f, -1.092f, -1.117f, -1.139f, -1.162f,
    -1.189f, -1.216f, -1.241f, -1.272f, -1.300f, -1.330f, -1.367f, -1.404f,
    -1.441f, -1.485f, -1.523f, -1.564f, -1.607f, -1.658f, -1.710f, -1.778f,
    -1.832f, -1.901f, -1.978f, -2.068f, -2.174f, -2.325f, -2.577f, -3.813f,
};

namespace {

// FP64 accumulator for softmax sum over FP32Vec16 chunks.
// FP32 accumulation over 128K elements loses ~3 ULP; FP64 avoids this.
#if defined(__AVX512F__)
struct Fp64Acc16 {
  __m512d acc0 = _mm512_setzero_pd();
  __m512d acc1 = _mm512_setzero_pd();
  inline void add(const vec_op::FP32Vec16& v) {
    __m256 lo8 = _mm512_castps512_ps256(v.reg);
    __m256 hi8 = _mm512_extractf32x8_ps(v.reg, 1);
    acc0 = _mm512_add_pd(acc0, _mm512_cvtps_pd(lo8));
    acc1 = _mm512_add_pd(acc1, _mm512_cvtps_pd(hi8));
  }
  inline double reduce() const {
    return _mm512_reduce_add_pd(acc0) + _mm512_reduce_add_pd(acc1);
  }
};
#elif defined(__AVX2__)
struct Fp64Acc16 {
  __m256d acc0 = _mm256_setzero_pd();
  __m256d acc1 = _mm256_setzero_pd();
  __m256d acc2 = _mm256_setzero_pd();
  __m256d acc3 = _mm256_setzero_pd();
  inline void add(const vec_op::FP32Vec16& v) {
    __m128 e_ll = _mm256_extractf128_ps(v.reg_low, 0);
    __m128 e_lh = _mm256_extractf128_ps(v.reg_low, 1);
    __m128 e_hl = _mm256_extractf128_ps(v.reg_high, 0);
    __m128 e_hh = _mm256_extractf128_ps(v.reg_high, 1);
    acc0 = _mm256_add_pd(acc0, _mm256_cvtps_pd(e_ll));
    acc1 = _mm256_add_pd(acc1, _mm256_cvtps_pd(e_lh));
    acc2 = _mm256_add_pd(acc2, _mm256_cvtps_pd(e_hl));
    acc3 = _mm256_add_pd(acc3, _mm256_cvtps_pd(e_hh));
  }
  inline double reduce() const {
    __m256d sum_a =
        _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    __m128d hi128 = _mm256_extractf128_pd(sum_a, 1);
    __m128d lo128 = _mm256_castpd256_pd128(sum_a);
    __m128d s2 = _mm_add_pd(lo128, hi128);
    return _mm_cvtsd_f64(_mm_hadd_pd(s2, s2));
  }
};
#elif defined(__powerpc__) || defined(__s390x__)
using vf32 = __vector float;
using vi32 = __vector signed int;

static inline int hsum_i32(vi32 v) { return v[0] + v[1] + v[2] + v[3]; }

static inline float hmin_f32(vf32 v) {
  return std::min(std::min(v[0], v[1]), std::min(v[2], v[3]));
}

struct Fp64Acc16 {
  __vector double acc[8] = {};
  inline void add(const vec_op::FP32Vec16& v) {
    for (int i = 0; i < 4; ++i) {
      const vf32 x = v.reg.val[i];
      // vec_doublee widens lanes 0 and 2; rotate by one lane for 1 and 3.
      acc[2 * i] += vec_doublee(x);
      acc[2 * i + 1] += vec_doublee(vec_sld(x, x, 4));
    }
  }
  inline double reduce() const {
    __vector double sum = acc[0];
    for (int i = 1; i < 8; ++i) sum += acc[i];
    return sum[0] + sum[1];
  }
};

// VSX exp() clamps its input, so exp(-inf) yields ~1e-38 instead of 0.
// Zero PAD lanes to match the scalar path. VXE fast_exp already flushes
// inputs below ln(FLT_MIN) to 0, and the PAD sentinel is far below that.
// VSX exp() also maps NaN to a finite value, so lanes whose exp input d is NaN
// (a NaN logit, or +inf - max_l) are set to NaN, as exp(NaN) on x86.
#if defined(__powerpc__)
static inline vec_op::FP32Vec16 zero_pad_lanes(const vec_op::FP32Vec16& v,
                                               const vec_op::FP32Vec16& d,
                                               const vec_op::FP32Vec16& e) {
  const vf32 pad = vec_splats(kPadSentinel);
  const vf32 zero = vec_splats(0.0f);
  const vf32 qnan = vec_splats(std::numeric_limits<float>::quiet_NaN());
  vec_op::f32x4x4_t out;
  for (int r = 0; r < 4; ++r) {
    const vf32 kept =
        vec_sel(zero, e.reg.val[r], vec_cmpgt(v.reg.val[r], pad));
    out.val[r] = vec_sel(qnan, kept, vec_cmpeq(d.reg.val[r], d.reg.val[r]));
  }
  return vec_op::FP32Vec16(out);
}
#endif  // __powerpc__
#endif

__attribute__((always_inline)) static inline double sum_gt_to_double(
    const float* buf, int n, float threshold) {
  double s = 0.0;
  int j = 0;
#if defined(__AVX512F__)
  __m512d acc0 = _mm512_setzero_pd(), acc1 = _mm512_setzero_pd();
  const __m512 cutoff16 = _mm512_set1_ps(threshold);
  for (; j + 16 <= n; j += 16) {
    __m512 b16 = _mm512_loadu_ps(buf + j);
    __mmask16 mask = _mm512_cmp_ps_mask(b16, cutoff16, _CMP_GT_OQ);
    __m256 lo8 = _mm512_castps512_ps256(b16);
    __m256 hi8 = _mm512_extractf32x8_ps(b16, 1);
    acc0 = _mm512_add_pd(acc0,
                         _mm512_maskz_cvtps_pd((__mmask8)(mask & 0xFF), lo8));
    acc1 =
        _mm512_add_pd(acc1, _mm512_maskz_cvtps_pd((__mmask8)(mask >> 8), hi8));
  }
  s = _mm512_reduce_add_pd(acc0) + _mm512_reduce_add_pd(acc1);
#elif defined(__AVX2__)
  // and_ps zeros excluded lanes; blendv with -inf would corrupt the sum.
  const __m256 cutoff = _mm256_set1_ps(threshold);
  __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
  __m256d acc2 = _mm256_setzero_pd(), acc3 = _mm256_setzero_pd();
  for (; j + 16 <= n; j += 16) {
    __m256 b_lo = _mm256_loadu_ps(buf + j);
    __m256 b_hi = _mm256_loadu_ps(buf + j + 8);
    __m256 masked_lo =
        _mm256_and_ps(b_lo, _mm256_cmp_ps(b_lo, cutoff, _CMP_GT_OQ));
    __m256 masked_hi =
        _mm256_and_ps(b_hi, _mm256_cmp_ps(b_hi, cutoff, _CMP_GT_OQ));
    acc0 = _mm256_add_pd(acc0,
                         _mm256_cvtps_pd(_mm256_extractf128_ps(masked_lo, 0)));
    acc1 = _mm256_add_pd(acc1,
                         _mm256_cvtps_pd(_mm256_extractf128_ps(masked_lo, 1)));
    acc2 = _mm256_add_pd(acc2,
                         _mm256_cvtps_pd(_mm256_extractf128_ps(masked_hi, 0)));
    acc3 = _mm256_add_pd(acc3,
                         _mm256_cvtps_pd(_mm256_extractf128_ps(masked_hi, 1)));
  }
  __m256d sum_a =
      _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
  __m128d hi128 = _mm256_extractf128_pd(sum_a, 1);
  __m128d lo128 = _mm256_castpd256_pd128(sum_a);
  __m128d s2 = _mm_add_pd(lo128, hi128);
  s = _mm_cvtsd_f64(_mm_hadd_pd(s2, s2));
#elif defined(__powerpc__) || defined(__s390x__)
  Fp64Acc16 acc;
  const vf32 cutoff = vec_splats(threshold);
  const vf32 zero = vec_splats(0.0f);
  for (; j + 16 <= n; j += 16) {
    vec_op::f32x4x4_t masked;
    for (int r = 0; r < 4; ++r) {
      const vf32 v = vec_xl(0, buf + j + 4 * r);
      masked.val[r] = vec_sel(zero, v, vec_cmpgt(v, cutoff));
    }
    acc.add(vec_op::FP32Vec16(masked));
  }
  s = acc.reduce();
#endif
  for (; j < n; ++j)
    if (buf[j] > threshold) s += (double)buf[j];
  return s;
}

__attribute__((always_inline)) static inline int count_within_tol(
    const float* row, int V, float center, float tol) {
  int n = 0;
  int i = 0;
#if defined(__AVX512F__)
  const vec_op::FP32Vec16 c16(center);
  const vec_op::FP32Vec16 t16(tol);
  for (; i + 16 <= V; i += 16) {
    vec_op::FP32Vec16 absdiff = (vec_op::FP32Vec16(row + i) - c16).abs();
    __mmask16 mask = _mm512_cmp_ps_mask(absdiff.reg, t16.reg, _CMP_LT_OQ);
    n += __builtin_popcount((unsigned)mask);
  }
#elif defined(__AVX2__)
  const vec_op::FP32Vec16 c16(center);
  const vec_op::FP32Vec16 t16(tol);
  for (; i + 16 <= V; i += 16) {
    vec_op::FP32Vec16 absdiff = (vec_op::FP32Vec16(row + i) - c16).abs();
    __m256 clo = _mm256_cmp_ps(absdiff.reg_low, t16.reg_low, _CMP_LT_OQ);
    __m256 chi = _mm256_cmp_ps(absdiff.reg_high, t16.reg_high, _CMP_LT_OQ);
    n += __builtin_popcount((unsigned)_mm256_movemask_ps(clo));
    n += __builtin_popcount((unsigned)_mm256_movemask_ps(chi));
  }
#elif defined(__powerpc__) || defined(__s390x__)
  const vf32 c = vec_splats(center);
  const vf32 t = vec_splats(tol);
  // Mask lanes are all-ones (-1), so subtracting counts matches.
  vi32 cnt = vec_splats(0);
  for (; i + 16 <= V; i += 16) {
    for (int r = 0; r < 4; ++r) {
      const vf32 v = vec_xl(0, row + i + 4 * r);
      cnt -= (vi32)vec_cmplt(vec_abs(v - c), t);
    }
  }
  n += hsum_i32(cnt);
#endif
  for (; i < V; ++i)
    if (fabsf(row[i] - center) < tol) ++n;
  return n;
}

// kInclusive keeps threshold itself. Top-k needs that: nextafter(kth, -inf) is
// a denormal when kth is 0, and a DAZ compare then treats it as zero and drops
// the tie. The other callers want a strict cut.
// Writes fill to row[i] where key[i] is below threshold; key may be row.
template <bool kInclusive = false>
__attribute__((always_inline)) static inline void mask_write_below(
    float* row, const float* key, int V, float threshold, float fill) {
  int i = 0;
#if defined(__AVX512F__)
  constexpr int kCmp = kInclusive ? _CMP_GE_OQ : _CMP_GT_OQ;
  const vec_op::FP32Vec16 cutoff16(threshold);
  const vec_op::FP32Vec16 f16(fill);
  for (; i + 16 <= V; i += 16) {
    vec_op::FP32Vec16 v16(row + i);
    vec_op::FP32Vec16 k16(key + i);
    __mmask16 keep = _mm512_cmp_ps_mask(k16.reg, cutoff16.reg, kCmp);
    vec_op::FP32Vec16(_mm512_mask_blend_ps(keep, f16.reg, v16.reg))
        .save(row + i);
  }
#elif defined(__AVX2__)
  constexpr int kCmp = kInclusive ? _CMP_GE_OQ : _CMP_GT_OQ;
  const vec_op::FP32Vec16 cutoff16(threshold);
  const vec_op::FP32Vec16 f16(fill);
  for (; i + 16 <= V; i += 16) {
    vec_op::FP32Vec16 v16(row + i);
    vec_op::FP32Vec16 k16(key + i);
    __m256 klo = _mm256_cmp_ps(k16.reg_low, cutoff16.reg_low, kCmp);
    __m256 khi = _mm256_cmp_ps(k16.reg_high, cutoff16.reg_high, kCmp);
    vec_op::FP32Vec16(_mm256_blendv_ps(f16.reg_low, v16.reg_low, klo),
                      _mm256_blendv_ps(f16.reg_high, v16.reg_high, khi))
        .save(row + i);
  }
#elif defined(__powerpc__) || defined(__s390x__)
  const vf32 cutoff = vec_splats(threshold);
  const vf32 fv = vec_splats(fill);
  for (; i + 16 <= V; i += 16) {
    for (int r = 0; r < 4; ++r) {
      const vf32 v = vec_xl(0, row + i + 4 * r);
      const vf32 k = vec_xl(0, key + i + 4 * r);
      const auto keep =
          kInclusive ? vec_cmpge(k, cutoff) : vec_cmpgt(k, cutoff);
      vec_xst(vec_sel(fv, v, keep), 0, row + i + 4 * r);
    }
  }
#endif
  for (; i < V; ++i) {
    const bool drop =
        kInclusive ? !(key[i] >= threshold) : !(key[i] > threshold);
    if (drop) row[i] = fill;
  }
}

template <bool kInclusive = false>
__attribute__((always_inline)) static inline void mask_write_below(
    float* row, int V, float threshold, float fill) {
  mask_write_below<kInclusive>(row, row, V, threshold, fill);
}

// Vectorised max/min/finite-count over row[0..V). PAD lanes (<= pad_sentinel)
// are blended to +inf so they don't corrupt reduce_min. Returns SIMD tail
// start in *tail_i_out; caller handles remaining elements and clamps min<=max.
__attribute__((always_inline)) static inline void vec_max_min_with_pad_blend(
    const float* row, int V, float pad_sentinel, float* max_out, float* min_out,
    int* n_finite_out, int* tail_i_out) {
  int i = 0;
  float max_l = -1e38f, min_l = 1e38f;
  int n_finite = 0;
#if defined(__AVX512F__) || defined(__AVX2__)
  {
    const float pos_inf_val = std::numeric_limits<float>::infinity();
    vec_op::FP32Vec16 maxv(row[0]);
    vec_op::FP32Vec16 minv(pos_inf_val);
    const vec_op::FP32Vec16 sentinel16(pad_sentinel);
    const vec_op::FP32Vec16 pos_inf16(pos_inf_val);
    for (; i + 16 <= V; i += 16) {
      vec_op::FP32Vec16 v16(row + i);
      maxv = maxv.max(v16);
  #if defined(__AVX512F__)
      __mmask16 is_pad =
          _mm512_cmp_ps_mask(v16.reg, sentinel16.reg, _CMP_LE_OS);
      vec_op::FP32Vec16 safe(
          _mm512_mask_blend_ps(is_pad, v16.reg, pos_inf16.reg));
      __mmask16 fin = _mm512_cmp_ps_mask(v16.reg, sentinel16.reg, _CMP_GT_OQ);
      n_finite += __builtin_popcount((unsigned)fin);
  #else
      __m256 lt_lo = _mm256_cmp_ps(v16.reg_low, sentinel16.reg_low, _CMP_LE_OS);
      __m256 lt_hi =
          _mm256_cmp_ps(v16.reg_high, sentinel16.reg_high, _CMP_LE_OS);
      vec_op::FP32Vec16 safe(
          _mm256_blendv_ps(v16.reg_low, pos_inf16.reg_low, lt_lo),
          _mm256_blendv_ps(v16.reg_high, pos_inf16.reg_high, lt_hi));
      __m256 fin_lo =
          _mm256_cmp_ps(v16.reg_low, sentinel16.reg_low, _CMP_GT_OQ);
      __m256 fin_hi =
          _mm256_cmp_ps(v16.reg_high, sentinel16.reg_high, _CMP_GT_OQ);
      n_finite += __builtin_popcount((unsigned)_mm256_movemask_ps(fin_lo));
      n_finite += __builtin_popcount((unsigned)_mm256_movemask_ps(fin_hi));
  #endif
      minv = minv.min(safe);
    }
    max_l = maxv.reduce_max();
    min_l = minv.reduce_min();
  }
#elif defined(__powerpc__) || defined(__s390x__)
  {
    const float pos_inf_val = std::numeric_limits<float>::infinity();
    const vf32 pad = vec_splats(pad_sentinel);
    const vf32 pos_inf = vec_splats(pos_inf_val);
    vec_op::FP32Vec16 maxv(row[0]);
    vec_op::FP32Vec16 minv(pos_inf_val);
    vi32 cnt = vec_splats(0);
    for (; i + 16 <= V; i += 16) {
      vec_op::FP32Vec16 v16(row + i);
      maxv = maxv.max(v16);
      vec_op::f32x4x4_t safe_raw;
      for (int r = 0; r < 4; ++r) {
        const vf32 x = v16.reg.val[r];
        const auto fin = vec_cmpgt(x, pad);
        cnt -= (vi32)fin;
        safe_raw.val[r] = vec_sel(pos_inf, x, fin);
      }
      minv = minv.min(vec_op::FP32Vec16(safe_raw));
    }
    n_finite = hsum_i32(cnt);
    max_l = maxv.reduce_max();
    min_l = minv.reduce_min();
  }
#endif
  *max_out = max_l;
  *min_out = min_l;
  *n_finite_out = n_finite;
  *tail_i_out = i;
}

// Whether any of buf[0..16) exceeds threshold.
template <bool kInclusive = false>
__attribute__((always_inline)) static inline bool any_above16(const float* buf,
                                                              float threshold) {
#if defined(__AVX512F__)
  constexpr int kCmp = kInclusive ? _CMP_GE_OQ : _CMP_GT_OQ;
  return _mm512_cmp_ps_mask(_mm512_loadu_ps(buf), _mm512_set1_ps(threshold),
                            kCmp) != 0;
#elif defined(__AVX2__)
  constexpr int kCmp = kInclusive ? _CMP_GE_OQ : _CMP_GT_OQ;
  const __m256 cutoff = _mm256_set1_ps(threshold);
  const __m256 lo = _mm256_cmp_ps(_mm256_loadu_ps(buf), cutoff, kCmp);
  const __m256 hi = _mm256_cmp_ps(_mm256_loadu_ps(buf + 8), cutoff, kCmp);
  return _mm256_movemask_ps(_mm256_or_ps(lo, hi)) != 0;
#elif defined(__powerpc__) || defined(__s390x__)
  const vf32 cutoff = vec_splats(threshold);
  if constexpr (kInclusive) {
    return vec_any_ge(vec_xl(0, buf), cutoff) ||
           vec_any_ge(vec_xl(16, buf), cutoff) ||
           vec_any_ge(vec_xl(32, buf), cutoff) ||
           vec_any_ge(vec_xl(48, buf), cutoff);
  } else {
    return vec_any_gt(vec_xl(0, buf), cutoff) ||
           vec_any_gt(vec_xl(16, buf), cutoff) ||
           vec_any_gt(vec_xl(32, buf), cutoff) ||
           vec_any_gt(vec_xl(48, buf), cutoff);
  }
#else
  for (int r = 0; r < 16; ++r)
    if (kInclusive ? buf[r] >= threshold : buf[r] > threshold) return true;
  return false;
#endif
}

// Whether any of buf[0..16) equals value.
__attribute__((always_inline)) static inline bool any_equal16(const float* buf,
                                                              float value) {
#if defined(__AVX512F__)
  return _mm512_cmp_ps_mask(_mm512_loadu_ps(buf), _mm512_set1_ps(value),
                            _CMP_EQ_OQ) != 0;
#elif defined(__AVX2__)
  const __m256 v = _mm256_set1_ps(value);
  const __m256 lo = _mm256_cmp_ps(_mm256_loadu_ps(buf), v, _CMP_EQ_OQ);
  const __m256 hi = _mm256_cmp_ps(_mm256_loadu_ps(buf + 8), v, _CMP_EQ_OQ);
  return _mm256_movemask_ps(_mm256_or_ps(lo, hi)) != 0;
#elif defined(__powerpc__) || defined(__s390x__)
  const vf32 v = vec_splats(value);
  return vec_any_eq(vec_xl(0, buf), v) || vec_any_eq(vec_xl(16, buf), v) ||
         vec_any_eq(vec_xl(32, buf), v) || vec_any_eq(vec_xl(48, buf), v);
#else
  for (int r = 0; r < 16; ++r)
    if (buf[r] == value) return true;
  return false;
#endif
}

// Calls f(i, buf[i]) for each buf[i] > threshold, in order. Spyre: skips
// 16-wide chunks with none, since the callers keep a small fraction.
template <bool kInclusive = false, typename F>
__attribute__((always_inline)) static inline void for_each_above(
    const float* buf, int n, float threshold, F&& f) {
  int j = 0;
  for (; j + 16 <= n; j += 16) {
    if (!any_above16<kInclusive>(buf + j, threshold)) continue;
    for (int r = j; r < j + 16; ++r)
      if (kInclusive ? buf[r] >= threshold : buf[r] > threshold) f(r, buf[r]);
  }
  for (; j < n; ++j)
    if (kInclusive ? buf[j] >= threshold : buf[j] > threshold) f(j, buf[j]);
}

__attribute__((always_inline)) static inline int gather_outliers(
    const float* buf, int n, float threshold, float* out, double* sum_out) {
  int m = 0;
  double s = 0.0;
  for_each_above(buf, n, threshold, [&](int, float v) {
    out[m++] = v;
    if (sum_out) s += (double)v;
  });
  if (sum_out) *sum_out = s;
  return m;
}

static inline void compute_mean_std(const float* row, int V, float* avg_out,
                                    float* std_out) {
  float sum_s = 0.f, sum_sq = 0.f;
  int nf = 0;
  for (int i = 0; i < V && nf < kMeanStdSampleN; ++i) {
    float v = row[i];
    if (v > kPadSentinel) {
      sum_s += v;
      sum_sq += v * v;
      ++nf;
    }
  }
  float avg = nf > 0 ? sum_s / nf : 0.f;
  // E[X²] - (E[X])² is numerically unstable for large logit magnitudes, but
  // this is only a heuristic pivot initializer; the ternary/binary search
  // converges correctly regardless of pivot quality.
  float var = nf > 0 ? sum_sq / nf - avg * avg : 1.f;
  *avg_out = avg;
  *std_out = sqrtf(var > 0.f ? var : 0.f);
}

// Use the same probabilities as the search: converting the boundary back to
// a logit can round to either side of a tie and bypass its quota.
// Only 16-wide chunks holding a tie while the quota lasts take the scalar loop.
static inline void apply_boundary_tie_loop(float* row, const float* probs,
                                           int V, float boundary_prob,
                                           int n_keep_at_boundary) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  int kept_boundary = 0;
  auto scalar = [&](int lo, int hi) {
    for (int i = lo; i < hi; ++i) {
      float prob = probs[i];
      bool keep = prob > boundary_prob;
      if (prob == boundary_prob && kept_boundary < n_keep_at_boundary) {
        keep = true;
        ++kept_boundary;
      }
      if (!keep) row[i] = neg_inf;
    }
  };
  int j = 0;
  for (; j + 16 <= V; j += 16) {
    if (kept_boundary < n_keep_at_boundary &&
        any_equal16(probs + j, boundary_prob))
      scalar(j, j + 16);
    else
      mask_write_below(row + j, probs + j, 16, boundary_prob, neg_inf);
  }
  scalar(j, V);
}

}  // namespace

// Pre-computed per-row statistics shared between top-k and top-p passes.
struct RowStats {
  float avg, std_v, max_l, min_l;
  int n_finite;
};

// Compute RowStats for row[0..V). min_l is clamped to max_l if no finite min
// was found (degenerate all-PAD row).
static inline void compute_row_stats(const float* row, int V, RowStats* st) {
  compute_mean_std(row, V, &st->avg, &st->std_v);
  int tail_i;
  vec_max_min_with_pad_blend(row, V, kPadSentinel, &st->max_l, &st->min_l,
                             &st->n_finite, &tail_i);
  for (int i = tail_i; i < V; ++i) {
    float v = row[i];
    if (v > st->max_l) st->max_l = v;
    if (v > kPadSentinel) {
      ++st->n_finite;
      if (v < st->min_l) st->min_l = v;
    }
  }
  if (st->min_l > st->max_l) st->min_l = st->max_l;
}

// Entry-point validation helpers shared by all three public functions.
static void check_logits(const torch::Tensor& logits) {
  TORCH_CHECK(logits.dim() == 2, "logits must be 2D");
  TORCH_CHECK(logits.is_cpu(), "logits must be CPU");
  TORCH_CHECK(logits.dtype() == torch::kFloat32, "logits must be float32");
  TORCH_CHECK(logits.is_contiguous(), "logits must be contiguous");
}

static void check_batch_float(const torch::Tensor& t,
                              const torch::Tensor& logits, const char* name) {
  TORCH_CHECK(t.is_cpu(), name, " must be CPU");
  TORCH_CHECK(t.dtype() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == 1 && t.size(0) == logits.size(0), name,
              " must be 1D with size == batch size");
}

static void check_batch_int(const torch::Tensor& t, const torch::Tensor& logits,
                            const char* name) {
  TORCH_CHECK(t.is_cpu(), name, " must be CPU");
  // vLLM's InputBatch.top_k is int32. int64 stays accepted so a caller that
  // widened it does not have to copy.
  TORCH_CHECK(t.dtype() == torch::kInt32 || t.dtype() == torch::kInt64, name,
              " must be int32 or int64");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == 1 && t.size(0) == logits.size(0), name,
              " must be 1D with size == batch size");
}

// Row k, clamped into int. A value that does not fit still fails or passes
// the `0 < k < V` test the same way an in-range value would.
static int k_at(const torch::Tensor& k, int64_t b) {
  const int64_t v = k.dtype() == torch::kInt64
                        ? k.data_ptr<int64_t>()[b]
                        : static_cast<int64_t>(k.data_ptr<int32_t>()[b]);
  if (v >= static_cast<int64_t>(std::numeric_limits<int>::max()))
    return std::numeric_limits<int>::max();
  if (v <= static_cast<int64_t>(std::numeric_limits<int>::min()))
    return std::numeric_limits<int>::min();
  return static_cast<int>(v);
}

static float binary_search_buffer(const float* buf, int n, float p_val,
                                  float lo, float hi, double* sum_above_out) {
  double s_hi = 0.0;
  for (int iter = 0; iter < kBsearchMaxIters; ++iter) {
    float mid = lo + (hi - lo) * 0.5f;
    if (mid == lo || mid == hi) break;
    double s = sum_gt_to_double(buf, n, mid);
    if (s >= (double)p_val) {
      lo = mid;
    } else {
      hi = mid;
      s_hi = s;
    }
  }
  // At the iteration cap, hi can still lie between stored probabilities.
  // The least value above lo keeps at least p mass, with a disjoint tie group.
  float boundary = hi;
  for_each_above(buf, n, lo,
                 [&](int, float v) { boundary = std::min(boundary, v); });
  if (boundary != hi) s_hi = sum_gt_to_double(buf, n, boundary);
  *sum_above_out = s_hi;
  return boundary;
}

static void scan_pivot_stats(const float* buf, int n, float pivot, float tol,
                             int min_above_for_dups, int* num_above,
                             float* min_above, int* num_at_min,
                             bool count_dups = true) {
  float ma = std::numeric_limits<float>::infinity();
  int na = 0;
  int i = 0;
#if defined(__AVX512F__) || defined(__AVX2__)
  {
    const float pos_inf_val = std::numeric_limits<float>::infinity();
    const vec_op::FP32Vec16 vpivot16(pivot);
    const vec_op::FP32Vec16 pos_inf16(pos_inf_val);
    vec_op::FP32Vec16 vmin16(pos_inf_val);
    for (; i + 16 <= n; i += 16) {
      vec_op::FP32Vec16 b16(buf + i);
  #if defined(__AVX512F__)
      __mmask16 above = _mm512_cmp_ps_mask(b16.reg, vpivot16.reg, _CMP_GT_OQ);
      na += __builtin_popcount((unsigned)above);
      vmin16 = vmin16.min(vec_op::FP32Vec16(
          _mm512_mask_blend_ps(above, pos_inf16.reg, b16.reg)));
  #else
      __m256 above_lo =
          _mm256_cmp_ps(b16.reg_low, vpivot16.reg_low, _CMP_GT_OQ);
      __m256 above_hi =
          _mm256_cmp_ps(b16.reg_high, vpivot16.reg_high, _CMP_GT_OQ);
      na += __builtin_popcount((unsigned)_mm256_movemask_ps(above_lo));
      na += __builtin_popcount((unsigned)_mm256_movemask_ps(above_hi));
      vmin16 = vmin16.min(vec_op::FP32Vec16(
          _mm256_blendv_ps(pos_inf16.reg_low, b16.reg_low, above_lo),
          _mm256_blendv_ps(pos_inf16.reg_high, b16.reg_high, above_hi)));
  #endif
    }
    ma = vmin16.reduce_min();
  }
#elif defined(__powerpc__) || defined(__s390x__)
  {
    const vf32 vpivot = vec_splats(pivot);
    const vf32 pos_inf = vec_splats(std::numeric_limits<float>::infinity());
    vf32 vmin = pos_inf;
    vi32 cnt = vec_splats(0);
    for (; i + 16 <= n; i += 16) {
      for (int r = 0; r < 4; ++r) {
        const vf32 values = vec_xl(0, buf + i + 4 * r);
        const auto above = vec_cmpgt(values, vpivot);
        cnt -= (vi32)above;
        vmin = vec_min(vmin, vec_sel(pos_inf, values, above));
      }
    }
    na = hsum_i32(cnt);
    ma = hmin_f32(vmin);
  }
#endif
  for (; i < n; ++i) {
    if (buf[i] > pivot) {
      ++na;
      if (buf[i] < ma) ma = buf[i];
    }
  }
  *num_above = na;
  *min_above = ma;
  // The k-th check only needs num_above. count_within_tol is a second pass
  // over buf, so skip it when the caller discards the duplicate count.
  if (!count_dups || (kTrimIdleWork && na < min_above_for_dups)) {
    *num_at_min = 0;
    return;
  }
  // Elements below pivot are all < min_above, so only ULP-equal values fall
  // within kKDuplicateTol and are legitimately counted as boundary duplicates.
  *num_at_min = count_within_tol(buf, n, ma, tol);
}

static float ternary_search_topk(const float* buf, int n, int k, float lo,
                                 float hi, float* dup_value_out,
                                 int* num_dup_out, int* num_above_out) {
  float final_pivot = (lo + hi) * 0.5f;
  float dup_value = std::numeric_limits<float>::infinity();
  int num_dup = 0, num_above = 0;
  for (int iter = 0; iter < kTernarySearchMaxIters; ++iter) {
    float p0 = lo + (hi - lo) * (1.0f / 3.0f);
    float p1 = lo + (hi - lo) * (2.0f / 3.0f);
    int na0, na1, and0, and1;
    float mn0, mn1;
    scan_pivot_stats(buf, n, p0, kKDuplicateTol, k, &na0, &mn0, &and0);
    scan_pivot_stats(buf, n, p1, kKDuplicateTol, k, &na1, &mn1, &and1);

    bool found0 = (na0 >= k) && (na0 - and0 < k);
    bool found1 = (na1 >= k) && (na1 - and1 < k);
    if (found1) {
      final_pivot = p1;
      dup_value = mn1;
      num_dup = and1;
      num_above = na1;
      break;
    }
    if (found0) {
      final_pivot = p0;
      dup_value = mn0;
      num_dup = and0;
      num_above = na0;
      break;
    }
    if (na1 > k)
      lo = p1;
    else if (na0 > k)
      lo = p0;
    if (na0 < k)
      hi = p0;
    else if (na1 < k)
      hi = p1;

    if (hi - lo < kKDuplicateTol) {
      final_pivot = (lo + hi) * 0.5f;
      scan_pivot_stats(buf, n, final_pivot, kKDuplicateTol, 0, &num_above,
                       &dup_value, &num_dup);
      break;
    }
  }
  *dup_value_out = dup_value;
  *num_dup_out = num_dup;
  *num_above_out = num_above;
  return final_pivot;
}

// The k-th largest value in buf[0..n), exactly (buf holds more than k finite
// values). The pivot search usually lands on it; otherwise, or when its tie
// tolerance blurs the count, select it directly.
static float kth_largest(const float* buf, int n, int k, float lo, float hi,
                         float* scratch) {
  float dup_value;
  int n_dup, n_above;
  ternary_search_topk(buf, n, k, lo, hi, &dup_value, &n_dup, &n_above);
  // dup_value is the least of the n_above values above the pivot, so it is the
  // k-th largest iff fewer than k values exceed it.
  if (n_above >= k) {
    int n_gt, unused_dup;
    float unused_min;
    scan_pivot_stats(buf, n, dup_value, kKDuplicateTol,
                     std::numeric_limits<int>::max(), &n_gt, &unused_min,
                     &unused_dup, false);
    if (n_gt < k) return dup_value;
  }
  int m = 0;
  for (int i = 0; i < n; ++i)
    if (buf[i] > kPadSentinel) scratch[m++] = buf[i];
  if (m < k) return -std::numeric_limits<float>::infinity();
  std::nth_element(scratch, scratch + (k - 1), scratch + m,
                   std::greater<float>());
  return scratch[k - 1];
}

// The top-k cut: every logit >= the returned value survives (-inf: no cut).
static float top_k_threshold(const float* __restrict__ row, int V, int k_val,
                             const RowStats& st,
                             float* __restrict__ outlier_buf,
                             float* __restrict__ scratch) {
  if (st.n_finite <= k_val) return -std::numeric_limits<float>::infinity();
  // All finite logits tie: every one ties the k-th.
  if (st.max_l == st.min_l) return st.min_l;

  int tidx = (int)((double)k_val / V * 200);
  if (tidx < 0) tidx = 0;
  if (tidx > 199) tidx = 199;
  float sigma = PERCENTILE_TO_STD_TABLE[tidx];
  sigma = sigma + fabsf(sigma) * -0.15f;
  float outlier_logit = st.avg + st.std_v * sigma;

  // More than k outliers hold the k largest, so the search can skip the rest.
  int n_outliers = gather_outliers(row, V, outlier_logit, outlier_buf, nullptr);
  if (n_outliers > k_val)
    return kth_largest(outlier_buf, n_outliers, k_val, outlier_logit, st.max_l,
                       scratch);
  return kth_largest(row, V, k_val, st.min_l, st.max_l, scratch);
}

// On the AVX2 build these two carry the FMA target so fast_exp can inline into
// the V-length loops. The file is compiled with -mno-fma; a bare -mavx2 does
// not clear FMA when GCC defaults to x86-64-v3.
#if defined(__x86_64__) && defined(__AVX2__) && !defined(__AVX512F__)
#define SPYRE_AVX2_FMA __attribute__((target("avx2,f16c,fma")))
#else
#define SPYRE_AVX2_FMA
#endif

// Split kept so a resync with vllm#43452 can drop in upstream's body, which
// its top-k+top-p reuses. This port's top_k_p_row does its own exact cut and
// does not call this. Both functions keep the FMA target so fast_exp inlines.
SPYRE_AVX2_FMA
static void _top_p_row_core(float* __restrict__ row, int V, float p_val,
                            const RowStats& st, float* __restrict__ scratch,
                            float* __restrict__ outlier_buf) {
  if (p_val >= 1.0f) return;

  const float neg_inf = -std::numeric_limits<float>::infinity();
  if (p_val <= 0.0f) {
    mask_write_below(row, V, st.max_l - kBoundaryTol, neg_inf);
    return;
  }

  int tidx = (int)(p_val * 200);
  if (tidx < 0) tidx = 0;
  if (tidx > 199) tidx = 199;
  float sigma = NORMAL_CDF_TO_SIGMA_TABLE[tidx];
  sigma = sigma + fabsf(sigma) * -0.25f;
  float outlier_logit = st.avg + st.std_v * sigma;

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__powerpc__) || \
    defined(__s390x__)
  using spyre_cpu::fast_exp;
  vec_op::FP32Vec16 base16(st.max_l);
#endif
  double sum_exp_d = 0.0;
  {
    int i = 0;
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__powerpc__) || \
    defined(__s390x__)
    Fp64Acc16 acc;
    for (; i + 16 <= V; i += 16) {
      vec_op::FP32Vec16 v16(row + i);
      const vec_op::FP32Vec16 d16 = v16 - base16;
      vec_op::FP32Vec16 e16 = fast_exp(d16);
  #if defined(__powerpc__)
      e16 = zero_pad_lanes(v16, d16, e16);
  #endif
      acc.add(e16);
    }
    // A padded step gives the tail the body's exp, so equal logits get equal
    // probabilities on every V.
    if (i < V) {
      float tail[16];
      std::fill(tail, tail + 16, kPadSentinel);
      std::copy(row + i, row + V, tail);
      vec_op::FP32Vec16 v16(tail);
      const vec_op::FP32Vec16 d16 = v16 - base16;
      vec_op::FP32Vec16 e16 = fast_exp(d16);
  #if defined(__powerpc__)
      e16 = zero_pad_lanes(v16, d16, e16);
  #endif
      acc.add(e16);
      i = V;
    }
    sum_exp_d += acc.reduce();
#endif
    for (; i < V; ++i) sum_exp_d += (double)expf(row[i] - st.max_l);
  }
  float sum_exp = (float)sum_exp_d;

  float outlier_prob = expf(outlier_logit - st.max_l) / sum_exp;
  float max_prob = 1.0f / sum_exp;

  double sum_out_d = 0.0;
  {
    const float inv_sum = 1.0f / sum_exp;
    int i = 0;
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__powerpc__) || \
    defined(__s390x__)
    vec_op::FP32Vec16 isum16(inv_sum);
    for (; i + 16 <= V; i += 16) {
      vec_op::FP32Vec16 v16(row + i);
      const vec_op::FP32Vec16 d16 = v16 - base16;
      vec_op::FP32Vec16 p16 = fast_exp(d16) * isum16;
  #if defined(__powerpc__)
      p16 = zero_pad_lanes(v16, d16, p16);
  #endif
      p16.save(scratch + i);
    }
    if (i < V) {
      float tail[16];
      std::fill(tail, tail + 16, kPadSentinel);
      std::copy(row + i, row + V, tail);
      vec_op::FP32Vec16 v16(tail);
      const vec_op::FP32Vec16 d16 = v16 - base16;
      vec_op::FP32Vec16 p16 = fast_exp(d16) * isum16;
  #if defined(__powerpc__)
      p16 = zero_pad_lanes(v16, d16, p16);
  #endif
      p16.save(tail);
      std::copy(tail, tail + (V - i), scratch + i);
      i = V;
    }
#endif
    for (; i < V; ++i) scratch[i] = expf(row[i] - st.max_l) * inv_sum;
  }
  int n_out =
      gather_outliers(scratch, V, outlier_prob, outlier_buf, &sum_out_d);

  float* sbuf;
  int sn;
  float buf_lo, buf_hi;
  if (sum_out_d >= (double)p_val) {
    sbuf = outlier_buf;
    sn = n_out;
    buf_hi = max_prob;
    buf_lo = outlier_prob;
  } else {
    sbuf = scratch;
    sn = V;
    buf_hi = max_prob;
    // A near-one p may need the minimum group, so lo must be below it.
    buf_lo = 0.0f;
  }

  double sum_above;
  float boundary_prob =
      binary_search_buffer(sbuf, sn, p_val, buf_lo, buf_hi, &sum_above);

  // Degenerate softmax (e.g. an all-masked row): leave the logits untouched.
  if (!(boundary_prob > 0.0f) || !std::isfinite(boundary_prob)) {
    return;
  }

  int n_keep_at_boundary = 0;
  double remaining = (double)p_val - sum_above;
  if (remaining > 0.0) {
    double needed_d = ceil(remaining / (double)boundary_prob);
    n_keep_at_boundary = (int)std::min(needed_d, (double)V);
  }

  apply_boundary_tie_loop(row, scratch, V, boundary_prob, n_keep_at_boundary);
}

static void top_k_row(float* __restrict__ row, int V, int k_val,
                      float* __restrict__ scratch,
                      float* __restrict__ outlier_buf) {
  RowStats st;
  compute_row_stats(row, V, &st);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float kth = top_k_threshold(row, V, k_val, st, outlier_buf, scratch);
  if (kth == neg_inf) return;
  // Keep the tie at kth. A predecessor compare is a denormal when kth is 0.
  mask_write_below<true>(row, V, kth, neg_inf);
}

SPYRE_AVX2_FMA
static void top_p_row(float* __restrict__ row, int V, float p_val,
                      float* __restrict__ scratch,
                      float* __restrict__ outlier_buf) {
  // Callers skip p >= 1 before allocating scratch, so this row is a real cut.
  RowStats st;
  compute_row_stats(row, V, &st);
  _top_p_row_core(row, V, p_val, st, scratch, outlier_buf);
}

// Top-k, then top-p on its survivors as apply_top_k_top_p_pytorch does: sort
// ascending, cut while the cumulative softmax is at most 1 - p, keep the top.
// Ties sort the lower token id last, so a cut through a tie keeps it.
static void top_k_p_row(float* __restrict__ row, int V, int k_val, float p_val,
                        float* __restrict__ scratch,
                        float* __restrict__ outlier_buf,
                        std::vector<std::pair<float, int>>& survivors) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  RowStats st;
  compute_row_stats(row, V, &st);
  const float kth =
      top_k_threshold(row, V, k_val, st, outlier_buf, scratch);
  // Keep v >= kth. nextafter(kth, -inf) is a denormal at 0, and DAZ drops it.
  if (kth != neg_inf) mask_write_below<true>(row, V, kth, neg_inf);
  // Mixed batches pass p = 1 for a top-k-only row. Collecting survivors first
  // is a second pass over V.
  if (p_val >= 1.0f) return;
  survivors.clear();
  if (kth == neg_inf) {
    for_each_above(row, V, neg_inf,
                   [&](int i, float v) { survivors.emplace_back(v, i); });
  } else {
    for_each_above<true>(row, V, kth,
                         [&](int i, float v) { survivors.emplace_back(v, i); });
  }
  const int m = static_cast<int>(survivors.size());
  if (m <= 1) return;

  std::sort(survivors.begin(), survivors.end(),
            [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
              return a.first < b.first ||
                     (a.first == b.first && a.second > b.second);
            });
  const double max_l = survivors[m - 1].first;
  double sum_exp = 0.0;
  for (const auto& s : survivors) sum_exp += std::exp(s.first - max_l);
  const double cut = 1.0f - p_val;
  double cum = 0.0;
  for (int j = 0; j < m - 1; ++j) {
    cum += std::exp(survivors[j].first - max_l) / sum_exp;
    if (cum > cut) break;
    row[survivors[j].second] = neg_inf;
  }
}

namespace {

// One scratch set per worker thread, shared by all three ops. Resized only
// when that thread takes a row, so idle OpenMP threads do not each hold a
// vocabulary-sized buffer.
struct RowScratch {
  std::vector<float> scratch;
  std::vector<float> outliers;
  std::vector<std::pair<float, int>> survivors;

  void ensure(int64_t n) {
    if (static_cast<int64_t>(scratch.size()) < n) scratch.resize(n);
    if (static_cast<int64_t>(outliers.size()) < n) outliers.resize(n);
  }
};

RowScratch& row_scratch() {
  thread_local RowScratch tls;
  return tls;
}

}  // namespace

void cpu_topp_sampling(torch::Tensor& logits, const torch::Tensor& p) {
  check_logits(logits);
  check_batch_float(p, logits, "p");

  const int64_t B = logits.size(0);
  const int64_t V = logits.size(1);
  const int V_int = static_cast<int>(V);
  if (V == 0) return;
  float* lp = logits.data_ptr<float>();
  const float* pp = p.data_ptr<float>();

  // One row stays on this thread on every arch. Forking the team first-touches
  // a V-sized scratch on whichever worker takes the row, and that spike keeps
  // showing up long after warmup.
#pragma omp parallel if (B > 1)
  {
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < B; ++b) {
      // p >= 1 keeps the row. Don't grow this thread's scratch to V for it.
      if (pp[b] >= 1.0f) continue;
      RowScratch& buf = row_scratch();
      buf.ensure(V);
      top_p_row(lp + b * V, V_int, pp[b], buf.scratch.data(),
                buf.outliers.data());
    }
  }
}

void cpu_topk_sampling(torch::Tensor& logits, const torch::Tensor& k) {
  check_logits(logits);
  check_batch_int(k, logits, "k");

  const int64_t B = logits.size(0);
  const int64_t V = logits.size(1);
  const int V_int = static_cast<int>(V);
  if (V == 0) return;
  float* lp = logits.data_ptr<float>();

#pragma omp parallel if (B > 1)
  {
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < B; ++b) {
      int kv = k_at(k, b);
      if (kv > 0 && kv < V_int) {
        RowScratch& buf = row_scratch();
        buf.ensure(V);
        top_k_row(lp + b * V, V_int, kv, buf.scratch.data(),
                  buf.outliers.data());
      }
    }
  }
}

void cpu_topk_topp_sampling(torch::Tensor& logits, const torch::Tensor& k,
                            const torch::Tensor& p) {
  check_logits(logits);
  check_batch_int(k, logits, "k");
  check_batch_float(p, logits, "p");

  const int64_t B = logits.size(0);
  const int64_t V = logits.size(1);
  const int V_int = static_cast<int>(V);
  if (V == 0) return;
  float* lp = logits.data_ptr<float>();
  const float* pp = p.data_ptr<float>();

#pragma omp parallel if (B > 1)
  {
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < B; ++b) {
      float* row = lp + b * V;
      int kv = k_at(k, b);
      float pv = pp[b];
      const bool topk = kv > 0 && kv < V_int;
      // No top-k and p >= 1 is a no-op. A top-k row with p >= 1 still needs
      // the scratch for the k-th value.
      if (!topk && pv >= 1.0f) continue;
      RowScratch& buf = row_scratch();
      buf.ensure(V);
      // k outside (0, V) is top-p alone, same approximate kernel as a batch
      // that has no top-k at all.
      if (topk) {
        top_k_p_row(row, V_int, kv, pv, buf.scratch.data(), buf.outliers.data(),
                    buf.survivors);
      } else {
        top_p_row(row, V_int, pv, buf.scratch.data(), buf.outliers.data());
      }
    }
  }
}
