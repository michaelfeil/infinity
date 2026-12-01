// Copyright Infinity Core Contributors. Licensed under the repository LICENSE.
#pragma once

#include <ATen/ATen.h>

namespace infinity {
// The optional SM100 bundle accepts packed, noncausal 512-wide GQA.
bool wide_gqa_available(const at::Tensor& query, const at::Tensor& key);
bool wide_gqa_fp8_enabled(c10::Device device);
at::Tensor wide_gqa_quantize(const at::Tensor& input, float inverse_scale);

at::Tensor wide_gqa(const at::Tensor& query,
                    const at::Tensor& key,
                    const at::Tensor& value,
                    const at::Tensor& query_offsets,
                    const at::Tensor& key_offsets,
                    double scale,
                    const at::Tensor& descales = {});
}
