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

// Reduced-input rejection for speculative decoding: the accept/reject decision from
// the on-card verify reductions (per logits row the top-K values, global ids and the
// log-sum-exp, ~130 KB across TP4 instead of the full logits) rather than the
// [rows, vocab] target. Semantics mirror mrv2_spec_decode_kernels.cpp's
// mrv2_rejection: per draft token, a greedy target (temperature 0) accepts iff
// target_argmax == token and replaces a rejection with the argmax; a sampled target
// accepts iff target_logprob > log(u) + draft_logprob, u from the same seeded tl.rand
// stream (tl_rand32 below, copied verbatim from mrv2_spec_decode_kernels.cpp --
// bit-identical draws are the product). The drafter only picks q: draft_logprobs
// given, or a one-hot q (draft_logprob 0) when not, as vLLM treats greedy drafting.
// The draws are bit-identical; the decisions they feed are exact for greedy rows
// (ids[:, 0] is the full path's first-index argmax) and match the full path on
// sampled in-topk rows except within the ~1e-6 fp32 window where unit 1's
// max-shifted LSE (and a caller-supplied log-softmax q) associates differently
// than the full path's per-block partials. For a sampled target with greedy
// drafting, a drafted token outside the row top-K is rejected without the full
// row when the logprob upper bound (the K-th value minus the LSE) is at or below
// log(u); only an open bound sets needs_full_row.
//
// Caller concerns, not outputs of this op: a row a sampled target REJECTS still needs
// the full logits for the residual resample (the existing full-input kernel's
// mrv2_resample), which first_reject plus the request's temperature tell the caller;
// greedy-target rows never do (the replacement is ids[:, 0], exact). needs_full_row
// flags the rows this op cannot decide from the reductions at all, and the caller
// re-runs those through the full-input kernel too. That fail-closed is not
// greedy-scoped: the combine zeroes a NaN-marked row's ids, so ids[:, 0] is not
// the NaN-skipping argmax a greedy compare needs either.

#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace {

constexpr float kTlRandMin = 4.6566127342e-10f;

template <typename T>
T* ptr(const torch::Tensor& t) {
  TORCH_CHECK(t.device().is_cpu(), "MRV2 host kernels need host tensors, got ", t.device());
  return static_cast<T*>(t.data_ptr());
}

// int32/int64 (and bool/uint8 widened) read and written as int64.
class Ints {
 public:
  explicit Ints(const torch::Tensor& t) : data_(ptr<void>(t)), type_(t.scalar_type()) {
    TORCH_CHECK(type_ == at::kLong || type_ == at::kInt || type_ == at::kBool ||
                    type_ == at::kByte,
                "expected an integer tensor, got ", type_);
  }
  int64_t operator[](int64_t i) const {
    switch (type_) {
      case at::kLong: return static_cast<const int64_t*>(data_)[i];
      case at::kInt: return static_cast<const int32_t*>(data_)[i];
      default: return static_cast<const uint8_t*>(data_)[i];
    }
  }
  void set(int64_t i, int64_t v) const {
    switch (type_) {
      case at::kLong: static_cast<int64_t*>(data_)[i] = v; break;
      case at::kInt: static_cast<int32_t*>(data_)[i] = static_cast<int32_t>(v); break;
      default: static_cast<uint8_t*>(data_)[i] = static_cast<uint8_t>(v); break;
    }
  }

 private:
  void* data_;
  at::ScalarType type_;
};

// ------------------------------------------------------------- tl.rand (Philox)
// Copied verbatim from mrv2_spec_decode_kernels.cpp: the draws must match
// mrv2_rejection's bit for bit.

void philox(uint32_t c[4], uint32_t k0, uint32_t k1) {
  for (int round = 0; round < 10; ++round) {
    const uint64_t p0 = uint64_t(0xD2511F53u) * c[0];
    const uint64_t p1 = uint64_t(0xCD9E8D57u) * c[2];
    const uint32_t n0 = uint32_t(p1 >> 32) ^ c[1] ^ k0;
    const uint32_t n2 = uint32_t(p0 >> 32) ^ c[3] ^ k1;
    c[0] = n0;
    c[1] = uint32_t(p1);
    c[2] = n2;
    c[3] = uint32_t(p0);
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
}

// tl_rand32(seed, offset, includes_zero=False) for an int64 offset.
float tl_rand32(int64_t seed, int64_t offset) {
  const uint64_t s = static_cast<uint64_t>(seed), o = static_cast<uint64_t>(offset);
  uint32_t c[4] = {uint32_t(o), uint32_t(o >> 32), 0, 0};
  philox(c, uint32_t(s), uint32_t(s >> 32));
  int32_t x;
  std::memcpy(&x, &c[0], sizeof(x));
  if (x < 0) x = ~x;
  return std::max(static_cast<float>(x) * 4.6566127342e-10f, kTlRandMin);
}

}  // namespace

// K is the reduction width, device_reductions.TOPK (64): torch-spyre's topk crashes
// at k=128 on the pinned dev963 (fix #7346 is past our pin) and is silently wrong
// above 128 on every build (torch-spyre#7315). After the torch-spyre pin bumps past
// #7346, K rises to 128 with it. Never above 128.
//
// Layout, as mrv2_rejection lays out its own inputs: grid[0] requests; the reductions
// are per logits row, request-major in cu_num_logits order, so row cu[r] + s holds
// the decision for request r's draft token s and row cu[r] + num_drafts is its bonus
// row (the only row of a zero-draft request), never a draft decision but still
// NaN-checked; draft_tokens, accept_mask and draft_logprobs are [requests, S];
// temperature, seed, first_reject and needs_full_row are per request; pos is per
// logits row.
void mrv2_reduced_rejection(
    std::vector<int64_t> grid, const torch::Tensor& accept_mask_ptr,
    int64_t accept_mask_stride, const torch::Tensor& first_reject_ptr,
    const torch::Tensor& needs_full_row_ptr, const torch::Tensor& topk_values_ptr,
    int64_t topk_values_stride, const torch::Tensor& topk_ids_ptr,
    int64_t topk_ids_stride, const torch::Tensor& lse_ptr,
    const torch::Tensor& draft_tokens_ptr, int64_t draft_tokens_stride,
    const torch::Tensor& cu_num_logits_ptr,
    const std::optional<torch::Tensor>& draft_logprobs_ptr, int64_t draft_logprobs_stride,
    const torch::Tensor& temp_ptr, const torch::Tensor& seed_ptr, const torch::Tensor& pos_ptr,
    int64_t K, bool HAS_DRAFT_LOGPROBS) {
  TORCH_CHECK(topk_values_ptr.scalar_type() == at::kFloat && lse_ptr.scalar_type() == at::kFloat,
              "mrv2_reduced_rejection: topk_values and lse must be fp32");
  TORCH_CHECK(!HAS_DRAFT_LOGPROBS ||
                  (draft_logprobs_ptr.has_value() &&
                   draft_logprobs_ptr->scalar_type() == at::kFloat),
              "mrv2_reduced_rejection: draft_logprobs must be fp32 when present");
  TORCH_CHECK(topk_values_ptr.size(1) == K && topk_ids_ptr.size(1) == K,
              "mrv2_reduced_rejection: reductions must be [rows, K], got ",
              topk_values_ptr.size(1), " and ", topk_ids_ptr.size(1));
  const Ints accept(accept_mask_ptr), first(first_reject_ptr), needs(needs_full_row_ptr),
      ids(topk_ids_ptr), drafts(draft_tokens_ptr), cu(cu_num_logits_ptr), seeds(seed_ptr),
      positions(pos_ptr);
  const float* values = ptr<float>(topk_values_ptr);
  const float* lse = ptr<float>(lse_ptr);
  const float* temps = ptr<float>(temp_ptr);
  const float* dlogp = HAS_DRAFT_LOGPROBS ? ptr<float>(*draft_logprobs_ptr) : nullptr;
  const int64_t num_logits = cu[grid[0]];
  TORCH_CHECK(num_logits == topk_values_ptr.size(0) && num_logits == lse_ptr.numel() &&
                  num_logits == pos_ptr.numel(),
              "mrv2_reduced_rejection: cu_num_logits ends at ", num_logits,
              " but the reductions hold ", topk_values_ptr.size(0), " rows");
  const int64_t width = accept_mask_ptr.size(1);
  for (int64_t r = 0; r < grid[0]; ++r) {
    const int64_t start = cu[r];
    const int64_t num_drafts = cu[r + 1] - start - 1;
    TORCH_CHECK(num_drafts >= 0, "mrv2_reduced_rejection: request ", r,
                " has an empty row span (cu_num_logits must grow by at least 1)");
    TORCH_CHECK(num_drafts <= width && num_drafts <= draft_tokens_ptr.size(1),
                "mrv2_reduced_rejection: request ", r, " has ", num_drafts,
                " drafts but the [requests, S] tensors hold only ", width);
    const int64_t seed = seeds[r];
    const bool greedy = temps[r] == 0.0f;
    int64_t accepted_length = 0;
    bool full_row = false;
    for (int64_t s = 0; s < width; ++s) accept.set(r * accept_mask_stride + s, 0);
    for (int64_t s = 0; s < num_drafts; ++s) {
      const int64_t row = start + s;
      int64_t token = drafts[r * draft_tokens_stride + s];
      const bool valid = token >= 0;
      // mrv2_rejection stops verifying a sampled request at an invalid draft.
      if (!greedy && !valid) break;
      token = std::max<int64_t>(0, token);
      const float* row_values = values + row * topk_values_stride;
      // Fail closed: a NaN row (unit 1's combine NaN-marks it, zeroing its ids) or
      // an all-masked -inf row holds no decision -- ids[:, 0] is not the argmax the
      // full path's NaN-skipping scan produces, greedy or sampled, and value - lse
      // is not a logprob. A -inf tail under finite values[0]/lse is decided, not
      // bad: the drafted token's logprob is -inf and it rejects, as in the full
      // path.
      bool bad = !std::isfinite(lse[row]) || !std::isfinite(row_values[0]);
      for (int64_t k = 1; k < K && !bad; ++k) bad = std::isnan(row_values[k]);
      if (bad) {
        full_row = true;
        break;
      }
      bool accepted;
      if (greedy) {
        accepted = ids[row * topk_ids_stride] == token && valid;
      } else {
        // A token outside the row top-K has an unknown logprob, so the row is
        // undecidable from the reductions. A torch-spyre gather fix (#4327) that let
        // the caller pass exact per-token logprobs directly would remove this case:
        // every token decided, no full row ever needed.
        int64_t j = -1;
        for (int64_t k = 0; k < K; ++k)
          if (ids[row * topk_ids_stride + k] == token) {
            j = k;
            break;
          }
        if (j < 0) {
          // Every token outside the top-K has logprob <= the K-th value minus the
          // LSE. With greedy drafting (draft_logprob 0), a bound at or below log(u)
          // rejects without the full row; only a bound above it leaves the ratio
          // test open.
          if (!HAS_DRAFT_LOGPROBS &&
              row_values[K - 1] - lse[row] <= std::log(tl_rand32(seed, positions[row]))) {
            break;
          }
          full_row = true;
          break;
        }
        const float target_logprob = row_values[j] - lse[row];
        const float draft_logprob =
            HAS_DRAFT_LOGPROBS ? dlogp[r * draft_logprobs_stride + s] : 0.0f;
        // tl_rand32 is counter-based, so greedy rows skipping the draw cannot
        // shift any sampled row's uniform.
        const float u = tl_rand32(seed, positions[row]);
        accepted = target_logprob > std::log(u) + draft_logprob;
      }
      accept.set(r * accept_mask_stride + s, accepted);
      if (!accepted) break;
      ++accepted_length;
    }
    // The stop row -- the bonus row, or a zero-draft request's only row -- is
    // read as ids[:, 0] by the caller: fail it closed on the same bad-row test as
    // a draft row, so a NaN or all-masked stop row runs the full path instead of
    // emitting a zeroed (TP > 1 combine) or card-topk (TP1) id.
    {
      const int64_t row = start + num_drafts;
      const float* row_values = values + row * topk_values_stride;
      bool bad = !std::isfinite(lse[row]) || !std::isfinite(row_values[0]);
      for (int64_t k = 1; k < K && !bad; ++k) bad = std::isnan(row_values[k]);
      if (bad) full_row = true;
    }
    first.set(r, accepted_length);
    needs.set(r, full_row);
  }
}

TORCH_LIBRARY_FRAGMENT(_spyre_C, ops) {
  ops.def("mrv2_reduced_rejection(int[] grid, Tensor accept_mask_ptr, int accept_mask_stride, Tensor first_reject_ptr, Tensor needs_full_row_ptr, Tensor topk_values_ptr, int topk_values_stride, Tensor topk_ids_ptr, int topk_ids_stride, Tensor lse_ptr, Tensor draft_tokens_ptr, int draft_tokens_stride, Tensor cu_num_logits_ptr, Tensor? draft_logprobs_ptr, int draft_logprobs_stride, Tensor temp_ptr, Tensor seed_ptr, Tensor pos_ptr, int K, bool HAS_DRAFT_LOGPROBS) -> ()");
  ops.impl("mrv2_reduced_rejection", torch::kCPU, &mrv2_reduced_rejection);
}
