// Copyright Infinity Core Contributors. Licensed under the repository LICENSE.
#pragma once

#include <ATen/ATen.h>

namespace infinity {
struct BlockPages;
enum class WideGqaProvider { Standard, Packed, Paged };
bool wide_gqa_enabled();
bool wide_gqa_packed_enabled();
WideGqaProvider select_wide_gqa_provider(
    const at::Tensor& query, const at::Tensor& key, bool enabled, bool has_pages, bool fp8);
// The optional SM100 bundle accepts packed, noncausal 512-wide GQA.
bool wide_gqa_available(const at::Tensor& query, const at::Tensor& key);
bool wide_gqa_fp8_enabled(c10::Device device);
bool wide_gqa_paged_available(c10::Device device, int64_t heads, int64_t kv_heads);
at::Tensor wide_gqa_paged(const at::Tensor& query,
                          const at::Tensor& key,
                          const at::Tensor& value,
                          const at::Tensor& query_offsets,
                          const at::Tensor& key_lengths,
                          const BlockPages& pages,
                          const at::Tensor& page_table,
                          double scale);
at::Tensor wide_gqa_quantize(const at::Tensor& input, float inverse_scale);

at::Tensor wide_gqa(const at::Tensor& query,
                    const at::Tensor& key,
                    const at::Tensor& value,
                    const at::Tensor& query_offsets,
                    const at::Tensor& key_offsets,
                    double scale,
                    const at::Tensor& descales = {});
}
