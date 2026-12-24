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
// Translated from vLLM's MRV2 N-gram kernels
// (vllm/v1/worker/gpu/spec_decode/ngram/speculator.py), Copyright contributors
// to the vLLM project, Apache-2.0. The scan and finalize semantics, including
// the (n, pos) scoring and the -1 suffix fill, follow the Triton source.

#include <torch/all.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

constexpr int64_t kMaxN = 64;
constexpr int64_t kMaxBlockL = 1024;

int64_t int_at(const torch::Tensor& t, int64_t i) {
  switch (t.scalar_type()) {
    case at::kLong:
      return static_cast<const int64_t*>(t.data_ptr())[i];
    case at::kInt:
      return static_cast<const int32_t*>(t.data_ptr())[i];
    case at::kBool:
    case at::kByte:
      return static_cast<const uint8_t*>(t.data_ptr())[i];
    default:
      TORCH_CHECK(false, "expected an integer tensor, got ", t.scalar_type());
  }
  return 0;
}

void int_set(const torch::Tensor& t, int64_t i, int64_t v) {
  switch (t.scalar_type()) {
    case at::kLong:
      static_cast<int64_t*>(t.data_ptr())[i] = v;
      break;
    case at::kInt:
      static_cast<int32_t*>(t.data_ptr())[i] = static_cast<int32_t>(v);
      break;
    case at::kBool:
    case at::kByte:
      static_cast<uint8_t*>(t.data_ptr())[i] = static_cast<uint8_t>(v);
      break;
    default:
      TORCH_CHECK(false, "expected an integer tensor, got ", t.scalar_type());
  }
}

void check_int(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.device().is_cpu(), "MRV2 host kernels need host tensors, got ", t.device());
  TORCH_CHECK(t.scalar_type() == at::kLong || t.scalar_type() == at::kInt ||
                  t.scalar_type() == at::kBool || t.scalar_type() == at::kByte,
              name, " must be an integer tensor, got ", t.scalar_type());
}

void mrv2_ngram_scan(std::vector<int64_t> grid, const torch::Tensor& token_ids_ptr,
                     int64_t token_ids_stride, const torch::Tensor& idx_mapping_ptr,
                     const torch::Tensor& total_len_ptr, const torch::Tensor& num_sampled_ptr,
                     const torch::Tensor& scratch_ptr, int64_t scratch_stride, int64_t L,
                     int64_t MIN_N, int64_t MAX_N, int64_t MAX_N_PO2, int64_t BLOCK_L) {
  TORCH_CHECK(grid.size() == 2, "mrv2_ngram_scan expects a 2-D grid");
  TORCH_CHECK(MIN_N >= 1 && MIN_N <= MAX_N && MAX_N <= kMaxN,
              "mrv2_ngram_scan needs 1 <= MIN_N <= MAX_N <= ", kMaxN);
  TORCH_CHECK(BLOCK_L >= 1 && BLOCK_L <= kMaxBlockL,
              "mrv2_ngram_scan needs 1 <= BLOCK_L <= ", kMaxBlockL);
  check_int(token_ids_ptr, "token_ids_ptr");
  TORCH_CHECK(token_ids_ptr.scalar_type() == at::kInt ||
                  token_ids_ptr.scalar_type() == at::kLong,
              "token_ids_ptr must be int32 or int64, got ", token_ids_ptr.scalar_type());
  check_int(idx_mapping_ptr, "idx_mapping_ptr");
  check_int(total_len_ptr, "total_len_ptr");
  check_int(num_sampled_ptr, "num_sampled_ptr");
  check_int(scratch_ptr, "scratch_ptr");
  (void)MAX_N_PO2;

  const int64_t num_reqs = grid[0];
  const int64_t n_blocks = grid[1];
  const int64_t Lp1 = L + 1;
  const bool tokens_i64 = token_ids_ptr.scalar_type() == at::kLong;
  const int64_t* tokens_64 =
      tokens_i64 ? static_cast<const int64_t*>(token_ids_ptr.data_ptr()) : nullptr;
  const int32_t* tokens_32 =
      tokens_i64 ? nullptr : static_cast<const int32_t*>(token_ids_ptr.data_ptr());

  auto token_at = [&](int64_t i) -> int64_t {
    return tokens_i64 ? tokens_64[i] : static_cast<int64_t>(tokens_32[i]);
  };

#pragma omp parallel for collapse(2) schedule(static) if (num_reqs * n_blocks > 1)
  for (int64_t b = 0; b < num_reqs; ++b) {
    for (int64_t blk = 0; blk < n_blocks; ++blk) {
      const int64_t req = int_at(idx_mapping_ptr, b);
      const int64_t seq_len = int_at(total_len_ptr, req);
      const int64_t num_sampled = int_at(num_sampled_ptr, b);
      const int64_t scratch_off = b * scratch_stride + blk;
      int64_t block_best = 0;
      if (num_sampled > 0 && seq_len >= MIN_N &&
          blk * BLOCK_L <= seq_len - MIN_N - 1) {
        const int64_t row_off = req * token_ids_stride;
        int64_t suffix[kMaxN];
        for (int64_t j = 0; j < MAX_N; ++j) {
          const int64_t pos = seq_len - MAX_N + j;
          suffix[j] = (pos >= 0 && pos < seq_len) ? token_at(row_off + pos) : -1;
        }

        int64_t best[kMaxBlockL];
        for (int64_t i = 0; i < BLOCK_L; ++i) best[i] = 0;

        for (int64_t n_iter = MIN_N; n_iter <= MAX_N; ++n_iter) {
          const int64_t max_pos = seq_len - n_iter - 1;
          const int64_t suf_base = MAX_N - n_iter;
          for (int64_t i = 0; i < BLOCK_L; ++i) {
            const int64_t pos = blk * BLOCK_L + i;
            if (pos < 0 || pos > max_pos) continue;
            bool match = true;
            for (int64_t j = 0; j < n_iter; ++j) {
              if (token_at(row_off + pos + j) != suffix[suf_base + j]) {
                match = false;
                break;
              }
            }
            // n_iter ascends, so the longest matching window wins.
            if (match) best[i] = n_iter * Lp1 + pos + 1;
          }
        }

        for (int64_t i = 0; i < BLOCK_L; ++i) block_best = std::max(block_best, best[i]);
      }
      int_set(scratch_ptr, scratch_off, block_best);
    }
  }
}

void mrv2_ngram_finalize(std::vector<int64_t> grid, const torch::Tensor& token_ids_ptr,
                         int64_t token_ids_stride, const torch::Tensor& idx_mapping_ptr,
                         const torch::Tensor& total_len_ptr, const torch::Tensor& num_sampled_ptr,
                         const torch::Tensor& last_sampled_ptr, const torch::Tensor& scratch_ptr,
                         int64_t scratch_stride, const torch::Tensor& drafts_ptr, int64_t L,
                         int64_t N_BLOCKS, int64_t K, int64_t K_PO2, int64_t N_BLOCKS_PO2) {
  TORCH_CHECK(grid.size() == 1, "mrv2_ngram_finalize expects a 1-D grid");
  TORCH_CHECK(K >= 0, "mrv2_ngram_finalize needs K >= 0");
  TORCH_CHECK(N_BLOCKS >= 0, "mrv2_ngram_finalize needs N_BLOCKS >= 0");
  check_int(token_ids_ptr, "token_ids_ptr");
  TORCH_CHECK(token_ids_ptr.scalar_type() == at::kInt ||
                  token_ids_ptr.scalar_type() == at::kLong,
              "token_ids_ptr must be int32 or int64, got ", token_ids_ptr.scalar_type());
  check_int(idx_mapping_ptr, "idx_mapping_ptr");
  check_int(total_len_ptr, "total_len_ptr");
  check_int(num_sampled_ptr, "num_sampled_ptr");
  check_int(last_sampled_ptr, "last_sampled_ptr");
  check_int(scratch_ptr, "scratch_ptr");
  check_int(drafts_ptr, "drafts_ptr");
  (void)K_PO2;
  (void)N_BLOCKS_PO2;

  const int64_t num_reqs = grid[0];
  const int64_t Lp1 = L + 1;
  const bool tokens_i64 = token_ids_ptr.scalar_type() == at::kLong;
  const int64_t* tokens_64 =
      tokens_i64 ? static_cast<const int64_t*>(token_ids_ptr.data_ptr()) : nullptr;
  const int32_t* tokens_32 =
      tokens_i64 ? nullptr : static_cast<const int32_t*>(token_ids_ptr.data_ptr());

  auto token_at = [&](int64_t i) -> int64_t {
    return tokens_i64 ? tokens_64[i] : static_cast<int64_t>(tokens_32[i]);
  };

  for (int64_t b = 0; b < num_reqs; ++b) {
    const int64_t req = int_at(idx_mapping_ptr, b);
    int64_t score = 0;
    for (int64_t nb = 0; nb < N_BLOCKS; ++nb) {
      score = std::max(score, int_at(scratch_ptr, b * scratch_stride + nb));
    }

    const int64_t seq_len = int_at(total_len_ptr, req);
    const int64_t num_sampled = int_at(num_sampled_ptr, b);
    const int64_t last_tok = int_at(last_sampled_ptr, req);

    const bool has_match = score > 0;
    const int64_t s1 = score - 1;
    const int64_t best_n = has_match ? s1 / Lp1 : 0;
    const int64_t best_pos = has_match ? s1 - best_n * Lp1 : 0;
    const int64_t draft_start = best_pos + best_n;
    const int64_t tokens_avail = std::max<int64_t>(seq_len - draft_start, 0);
    const bool write_ok = num_sampled > 0 && has_match;
    const int64_t row_off = req * token_ids_stride;

    for (int64_t k = 0; k < K; ++k) {
      const int64_t gather_idx = std::min(draft_start + k, L - 1);
      const bool slot_valid = k < tokens_avail && write_ok;
      const int64_t gathered = slot_valid ? token_at(row_off + gather_idx) : 0;
      int_set(drafts_ptr, b * K + k, slot_valid ? gathered : last_tok);
    }
  }
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_spyre_C, ops) {
  ops.def(
      "mrv2_ngram_scan(int[] grid, Tensor token_ids_ptr, int token_ids_stride, "
      "Tensor idx_mapping_ptr, Tensor total_len_ptr, Tensor num_sampled_ptr, "
      "Tensor scratch_ptr, int scratch_stride, int L, int MIN_N, int MAX_N, "
      "int MAX_N_PO2, int BLOCK_L) -> ()");
  ops.impl("mrv2_ngram_scan", torch::kCPU, &mrv2_ngram_scan);
  ops.def(
      "mrv2_ngram_finalize(int[] grid, Tensor token_ids_ptr, int token_ids_stride, "
      "Tensor idx_mapping_ptr, Tensor total_len_ptr, Tensor num_sampled_ptr, "
      "Tensor last_sampled_ptr, Tensor scratch_ptr, int scratch_stride, Tensor drafts_ptr, "
      "int L, int N_BLOCKS, int K, int K_PO2, int N_BLOCKS_PO2) -> ()");
  ops.impl("mrv2_ngram_finalize", torch::kCPU, &mrv2_ngram_finalize);
}
