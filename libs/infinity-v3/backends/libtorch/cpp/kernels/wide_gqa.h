// Copyright Infinity Core Contributors. Licensed under the repository LICENSE.
#pragma once

#include <ATen/ATen.h>

namespace infinity {
struct BlockPages;
bool wide_gqa_paged_available(c10::Device device, int64_t heads, int64_t kv_heads);
at::Tensor wide_gqa_paged(const at::Tensor& query,
                          const at::Tensor& key,
                          const at::Tensor& value,
                          const at::Tensor& query_offsets,
                          const at::Tensor& key_lengths,
                          const BlockPages& pages,
                          const at::Tensor& page_table,
                          double scale);
}
