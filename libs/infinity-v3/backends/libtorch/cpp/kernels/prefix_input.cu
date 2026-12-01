// SPDX-License-Identifier: Apache-2.0
/// \file
/// CUDA copies that pack uncached token suffixes into independently owned inputs.

#include "kernels/prefix_input.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>

namespace infinity {
namespace {
constexpr int batch_limit = 64, threads = 256;

/// Batched ID/position/type pointers and validated sequence-copy spans.
struct InputCopies {
  const int64_t* source[3]{};
  int64_t* target[3]{};
  TokenCopySpan rows[batch_limit]{};
};

static_assert(sizeof(InputCopies) <= 4096);

__global__ void gather_prefix_inputs(InputCopies copies) {
  const auto row = copies.rows[blockIdx.x];
  for (int64_t cell = int64_t(blockIdx.y) * blockDim.x + threadIdx.x; cell < 3 * row.count;
       cell += int64_t(gridDim.y) * blockDim.x) {
    const auto field = cell / row.count, index = cell % row.count;
    copies.target[field][row.output + index] = copies.source[field][row.input + index];
  }
}

template <typename SpanAt>
void gather_input_spans(InputCopies copies, size_t total, cudaStream_t stream, SpanAt span_at) {
  for (size_t first = 0; first < total; first += batch_limit) {
    const auto count = std::min<size_t>(batch_limit, total - first);
    int64_t maximum = 0;
    for (size_t row = 0; row < count; ++row) {
      copies.rows[row] = span_at(first + row);
      maximum = std::max(maximum, copies.rows[row].count);
    }
    const auto blocks = std::min<int64_t>((3 * maximum + threads - 1) / threads, 65535);
    gather_prefix_inputs<<<dim3(count, blocks), threads, 0, stream>>>(copies);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

}

bool prefix_inputs_supported(const at::Tensor& ids,
                             const at::Tensor& positions,
                             const at::Tensor& types) {
  if (!ids.defined() || !ids.is_cuda())
    return false;
  for (const auto& tensor : {ids, positions, types})
    if (!tensor.defined() || tensor.device() != ids.device() || tensor.scalar_type() != at::kLong ||
        tensor.dim() != 1 || !tensor.is_contiguous() || tensor.numel() != ids.numel() ||
        tensor.is_neg() || tensor.is_conj())
      return false;
  return true;
}

/// Validate host full/suffix boundaries, then gather three token vectors into one owned allocation.
/// Returned vectors are disjoint views of that allocation and do not retain full-input storage.
PrefixInputs pack_prefix_inputs(const at::Tensor& ids,
                                const at::Tensor& positions,
                                const at::Tensor& types,
                                std::span<const int32_t> full,
                                std::span<const int32_t> suffix,
                                std::span<const int64_t> hits) {
  TORCH_CHECK(prefix_inputs_supported(ids, positions, types), "Unsupported prefix input layout");
  TORCH_CHECK(!hits.empty() && full.size() == hits.size() + 1 && suffix.size() == full.size() &&
                  full.front() == 0 && suffix.front() == 0 && full.back() == ids.numel() &&
                  suffix.back() > 0,
              "Invalid prefix input boundaries");
  for (size_t row = 0; row < hits.size(); ++row) {
    const auto count = int64_t(full[row + 1]) - full[row];
    TORCH_CHECK(count > 0 && hits[row] >= 0 && hits[row] < count &&
                    int64_t(suffix[row + 1]) - suffix[row] == count - hits[row],
                "Invalid prefix input suffix");
  }
  c10::cuda::CUDAGuard guard(ids.device());
  auto owned = at::empty({3, suffix.back()}, ids.options());
  PrefixInputs result{owned.select(0, 0), owned.select(0, 1), owned.select(0, 2)};
  InputCopies copies;
  copies.source[0] = ids.const_data_ptr<int64_t>();
  copies.source[1] = positions.const_data_ptr<int64_t>();
  copies.source[2] = types.const_data_ptr<int64_t>();
  copies.target[0] = result.ids.mutable_data_ptr<int64_t>();
  copies.target[1] = result.positions.mutable_data_ptr<int64_t>();
  copies.target[2] = result.types.mutable_data_ptr<int64_t>();
  const auto stream = at::cuda::getCurrentCUDAStream(ids.get_device());
  gather_input_spans(copies, hits.size(), stream, [&](size_t row) {
    return TokenCopySpan{
        int64_t(full[row]) + hits[row], suffix[row], int64_t(suffix[row + 1]) - suffix[row]};
  });
  return result;
}

PrefixInputs expand_block_inputs(const at::Tensor& compact,
                                 int64_t tokens,
                                 std::span<const TokenCopySpan> spans) {
  TORCH_CHECK(compact.is_cuda() && compact.scalar_type() == at::kLong && compact.dim() == 2 &&
                  compact.size(0) == 3 && compact.is_contiguous() && !spans.empty(),
              "Invalid compact block token upload");
  const auto width = compact.size(1);
  int64_t written = 0;
  for (const auto& span : spans) {
    TORCH_CHECK(span.count > 0 && span.output == written && span.count <= tokens - written &&
                    span.input >= 0 && span.count <= width - span.input,
                "Invalid block token expansion span");
    written += span.count;
  }
  TORCH_CHECK(written == tokens, "Incomplete block token expansion");
  c10::cuda::CUDAGuard guard(compact.device());
  auto owned = at::empty({3, tokens}, compact.options());
  InputCopies copies;
  for (int32_t field = 0; field < 3; ++field) {
    copies.source[field] = compact.const_data_ptr<int64_t>() + field * width;
    copies.target[field] = owned.mutable_data_ptr<int64_t>() + field * tokens;
  }
  gather_input_spans(copies,
                     spans.size(),
                     at::cuda::getCurrentCUDAStream(compact.get_device()),
                     [&](size_t row) { return spans[row]; });
  return {owned.select(0, 0), owned.select(0, 1), owned.select(0, 2)};
}

}
