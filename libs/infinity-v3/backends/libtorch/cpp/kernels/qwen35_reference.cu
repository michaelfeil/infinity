#include "helpers/token_dtype.h"
#include "batching/prefix_cache.h"
// SPDX-License-Identifier: MIT
// Adapted from original Candle qwen35_gdn.cu and Candle fast_sum at
// 036f39e44015e78ba18d716d73dfdc2e78730c44. Original licenses retained.
// This translation unit alone uses the original --fmad=false contract.
/*
Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
*/
#include "kernels/qwen35_reference.h"
#include "kernels/qwen35_recurrent.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "kernels/fp8_quant_pair.cuh"
#define gdn_sum infinity_reference_gdn_sum
#define qwen35_conv_bf16 infinity_reference_qwen35_conv_bf16
#define qwen35_gdn_prepare infinity_reference_qwen35_gdn_prepare
#define qwen35_gdn_recurrent infinity_reference_qwen35_gdn_recurrent
#define qwen35_gdn_norm infinity_reference_qwen35_gdn_norm
#include "vendor/candle_kernels/kernels/qwen35_gdn.cu"
#undef gdn_sum
#undef qwen35_conv_bf16
#undef qwen35_gdn_prepare
#undef qwen35_gdn_recurrent
#undef qwen35_gdn_norm

namespace infinity {
namespace {
// Each thread owns V adjacent logical lanes; preserve the original reduction tree.
template <int V> struct alignas(V * 2) NormValues {
  __nv_bfloat16 values[V];
};

template <typename Token> struct NormRotary {
  const __nv_bfloat16* cos;
  const __nv_bfloat16* sin;
  const Token* positions;
  int rotary;
  int table_rows;
};

template <int V,
          bool Residual = false,
          bool Quantize = false,
          bool Rotary = false,
          typename Token = int32_t>
__global__ void norm_tree(const __nv_bfloat16* x,
                          const __nv_bfloat16* gamma,
                          __nv_bfloat16* out,
                          int rows,
                          int width,
                          int heads,
                          long stride0,
                          long stride1,
                          float eps,
                          const __nv_bfloat16* addition,
                          __nv_bfloat16* updated,
                          __nv_fp8_e4m3* quantized,
                          float* scales,
                          NormRotary<Token> rope) {
  __shared__ float sums[1024];
  // Quantized launches stage the rounded source row in dynamic shared memory, then overwrite it
  // with the rounded norm row. Each element stays with the thread that produced it, so one
  // width-sized buffer covers both phases; later passes reuse exact BF16 values without global
  // reads.
  extern __shared__ __align__(16) unsigned char norm_staging[];
  [[maybe_unused]] auto staged = reinterpret_cast<__nv_bfloat16*>(norm_staging);
  int row = blockIdx.x, tid = threadIdx.x * V, threads = blockDim.x * V;
  long base = int64_t(row / heads) * stride0 + (row % heads) * stride1;
  float sum[V] = {};
  for (int d = tid; d < width; d += threads) {
    auto values = *reinterpret_cast<const NormValues<V>*>(x + base + d);
    if constexpr (Residual) {
      auto delta = *reinterpret_cast<const NormValues<V>*>(addition + base + d);
#pragma unroll
      for (int j = 0; j < V; ++j)
        values.values[j] = __float2bfloat16_rn(
            __fadd_rn(__bfloat162float(values.values[j]), __bfloat162float(delta.values[j])));
      *reinterpret_cast<NormValues<V>*>(updated + base + d) = values;
    }
    if constexpr (Quantize)
      *reinterpret_cast<NormValues<V>*>(staged + d) = values;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      float z = __bfloat162float(values.values[j]);
      sum[j] = __fadd_rn(sum[j], __fmul_rn(z, z));
    }
  }
#pragma unroll
  for (int j = 0; j < V; ++j)
    sums[tid + j] = sum[j];
  for (int s = threads / 2; s >= 32 * V; s >>= 1) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < V; ++j)
      if (tid + j < s)
        sums[tid + j] = __fadd_rn(sums[tid + j], sums[tid + j + s]);
  }
  // Once the remaining logical lanes fit in one warp, keep the same tree in registers.
  if (tid < 32 * V) {
    float value[V];
#pragma unroll
    for (int j = 0; j < V; ++j)
      value[j] = sums[tid + j];
    const unsigned mask = __activemask();
    for (int s = min(threads / 2, 16 * V); s >= V; s >>= 1)
#pragma unroll
      for (int j = 0; j < V; ++j)
        value[j] = __fadd_rn(value[j], __shfl_down_sync(mask, value[j], s / V));
#pragma unroll
    for (int s = V / 2; s; s >>= 1)
#pragma unroll
      for (int j = 0; j < s; ++j)
        value[j] = __fadd_rn(value[j], value[j + s]);
    if (!tid) {
      float mean = __fmul_rn(value[0], 1.f / width);
      sums[0] = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(mean, eps)));
    }
  }
  __syncthreads();
  float inv = sums[0], amax = 0.f;
  int half = rope.rotary / 2;
  int64_t position = 0;
  if constexpr (Rotary) {
    position = rope.positions[row / heads];
    CUDA_KERNEL_ASSERT(position >= 0 && position < rope.table_rows);
  }
  for (int d = tid; d < width; d += threads) {
    NormValues<V> values;
    if constexpr (Quantize)
      values = *reinterpret_cast<const NormValues<V>*>(staged + d);
    else
      values = *reinterpret_cast<const NormValues<V>*>((Residual ? updated : x) + base + d);
    auto weights = *reinterpret_cast<const NormValues<V>*>(gamma + d);
    NormValues<V> result;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      float z = __bfloat162float(values.values[j]),
            weight = __fadd_rn(__bfloat162float(weights.values[j]), 1.f);
      auto normalized = __float2bfloat16_rn(__fmul_rn(__fmul_rn(z, inv), weight));
      result.values[j] = normalized;
      if constexpr (Rotary) {
        const int column = d + j;
        if (column < rope.rotary) {
          const int partner = column < half ? column + half : column - half;
          const float partner_z = __bfloat162float(x[base + partner]);
          const float partner_weight = __fadd_rn(__bfloat162float(gamma[partner]), 1.f);
          const auto partner_normalized =
              __float2bfloat16_rn(__fmul_rn(__fmul_rn(partner_z, inv), partner_weight));
          const int64_t frequency = position * half + (column < half ? column : column - half);
          const float c = __bfloat162float(rope.cos[frequency]),
                      s = __bfloat162float(rope.sin[frequency]);
          // Lower lane: rounded(a*c) - rounded(b*s). Upper: rounded(b*c) + rounded(a*s).
          const float own_c =
              __bfloat162float(__nv_bfloat16(__fmul_rn(__bfloat162float(normalized), c)));
          const float partner_s =
              __bfloat162float(__nv_bfloat16(__fmul_rn(__bfloat162float(partner_normalized), s)));
          result.values[j] = column < half ? __nv_bfloat16(__fsub_rn(own_c, partner_s))
                                           : __nv_bfloat16(__fadd_rn(own_c, partner_s));
        }
      }
      if constexpr (Quantize)
        amax = fmaxf(amax, fabsf(__bfloat162float(result.values[j])));
    }
    if constexpr (Quantize) {
      if (out)
        *reinterpret_cast<NormValues<V>*>(out + int64_t(row) * width + d) = result;
      *reinterpret_cast<NormValues<V>*>(staged + d) = result;
    } else {
      *reinterpret_cast<NormValues<V>*>(out + int64_t(row) * width + d) = result;
    }
  }
  if constexpr (Quantize) {
    // Quantize the rounded BF16 norm staged in shared memory, using the existing
    // row-scale contract.
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int active = min(int(blockDim.x), 32);
    const unsigned mask = __activemask();
    for (int d = 16; d; d >>= 1) {
      const float other = __shfl_down_sync(mask, amax, d);
      if (lane + d < active)
        amax = fmaxf(amax, other);
    }
    if (!lane)
      sums[warp] = amax;
    __syncthreads();
    if (!warp) {
      amax = lane < (blockDim.x + 31) / 32 ? sums[lane] : 0.f;
      for (int d = 16; d; d >>= 1) {
        const float other = __shfl_down_sync(mask, amax, d);
        if (lane + d < active)
          amax = fmaxf(amax, other);
      }
      if (!lane)
        sums[0] = __fmul_rn(fmaxf(amax, 1e-12f), 1.f / 448.f);
    }
    __syncthreads();
    const float scale = sums[0];

    if (!threadIdx.x)
      scales[row] = scale;
    for (int d = tid; d < width; d += threads) {
      const auto values = *reinterpret_cast<const NormValues<V>*>(staged + d);
      if constexpr (V == 4) {
#pragma unroll
        for (int j = 0; j < V / 2; ++j)
          reinterpret_cast<__nv_fp8x2_e4m3*>(quantized + int64_t(row) * width + d)[j] =
              fp8_quantize_pair(__bfloat162float(values.values[2 * j]),
                                __bfloat162float(values.values[2 * j + 1]),
                                scale);
      } else {
        quantized[int64_t(row) * width + d] =
            __nv_fp8_e4m3(__fdiv_rn(__bfloat162float(values.values[0]), scale));
      }
    }
  }
}
}

at::Tensor qwen35_reference_norm_cuda(const at::Tensor& x, const at::Tensor& gamma, double eps) {
  TORCH_CHECK(x.is_cuda() && gamma.device() == x.device() && x.scalar_type() == at::kBFloat16 &&
              gamma.scalar_type() == at::kBFloat16 && gamma.dim() == 1 && gamma.is_contiguous());
  TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && x.stride(-1) == 1);
  long width = x.size(-1);
  TORCH_CHECK(width > 0 && width <= 8192 && gamma.numel() == width);
  long heads = x.dim() == 3 ? x.size(1) : 1, rows = x.numel() / width;
  TORCH_CHECK(rows > 0 && rows <= INT32_MAX);
  int threads = 1;
  while (threads < width && threads < 1024)
    threads *= 2;
  c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty(x.sizes(), x.options());
  bool vector = width % 4 == 0 && x.stride(0) % 4 == 0 && (x.dim() == 2 || x.stride(1) % 4 == 0) &&
                (reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 8 == 0) &&
                (reinterpret_cast<uintptr_t>(gamma.const_data_ptr()) % 8 == 0);
  if (vector)
    norm_tree<4><<<rows, threads / 4, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gamma.const_data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
        rows,
        width,
        heads,
        x.stride(0),
        x.dim() == 3 ? x.stride(1) : 0,
        static_cast<float>(eps),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        NormRotary<int32_t>{});
  else
    norm_tree<1><<<rows, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gamma.const_data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
        rows,
        width,
        heads,
        x.stride(0),
        x.dim() == 3 ? x.stride(1) : 0,
        static_cast<float>(eps),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        NormRotary<int32_t>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor qwen35_reference_norm_rope_cuda(const at::Tensor& x,
                                           const at::Tensor& gamma,
                                           const at::Tensor& cos,
                                           const at::Tensor& sin,
                                           const at::Tensor& positions,
                                           int64_t rotary,
                                           double eps) {
  TORCH_CHECK(x.is_cuda() && gamma.device() == x.device() && x.scalar_type() == at::kBFloat16 &&
                  gamma.scalar_type() == at::kBFloat16 && gamma.dim() == 1 && gamma.is_contiguous(),
              "Invalid Qwen3.5 norm+rope operands");
  TORCH_CHECK(x.dim() == 3 && x.stride(-1) == 1,
              "Qwen3.5 norm+rope requires packed token/head rows");
  const auto width = x.size(-1), heads = x.size(1), tokens = x.size(0), rows = tokens * heads;
  TORCH_CHECK(width > 0 && width <= 8192 && gamma.numel() == width && heads > 0 && tokens > 0 &&
                  rows <= INT32_MAX,
              "Invalid Qwen3.5 norm+rope geometry");
  TORCH_CHECK(rotary > 0 && rotary <= width && rotary % 2 == 0,
              "Invalid Qwen3.5 norm+rope rotary width");
  const auto half = rotary / 2;
  TORCH_CHECK(cos.is_cuda() && sin.is_cuda() && positions.is_cuda() && cos.device() == x.device() &&
                  sin.device() == x.device() && positions.device() == x.device() &&
                  cos.scalar_type() == at::kBFloat16 && sin.scalar_type() == at::kBFloat16 &&
                  (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong) &&
                  cos.dim() == 2 && cos.size(1) == half && cos.sizes() == sin.sizes() &&
                  cos.is_contiguous() && sin.is_contiguous() && positions.is_contiguous() &&
                  positions.dim() == 1 && positions.numel() == tokens && cos.size(0) > 0,
              "Invalid Qwen3.5 norm+rope tables/positions");
  int threads = 1;
  while (threads < width && threads < 1024)
    threads *= 2;
  c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty(x.sizes(), x.options());
  const bool vector = width % 4 == 0 && x.stride(0) % 4 == 0 && x.stride(1) % 4 == 0 &&
                      reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(gamma.const_data_ptr()) % 8 == 0;
  dispatch_token_dtype(positions.scalar_type(), [&]<typename Token>() {
    auto launch = [&]<int V>() {
      norm_tree<V, false, false, true, Token>
          <<<rows, threads / V, 0, at::cuda::getCurrentCUDAStream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(gamma.const_data_ptr()),
              reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
              rows,
              width,
              heads,
              x.stride(0),
              x.stride(1),
              static_cast<float>(eps),
              nullptr,
              nullptr,
              nullptr,
              nullptr,
              NormRotary<Token>{reinterpret_cast<const __nv_bfloat16*>(cos.const_data_ptr()),
                                reinterpret_cast<const __nv_bfloat16*>(sin.const_data_ptr()),
                                positions.const_data_ptr<Token>(),
                                int(rotary),
                                int(cos.size(0))});
    };
    if (vector)
      launch.template operator()<4>();
    else
      launch.template operator()<1>();
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::pair<at::Tensor, at::Tensor>
qwen35_reference_residual_norm_cuda(const at::Tensor& x,
                                    const at::Tensor& addition,
                                    const at::Tensor& gamma,
                                    double eps,
                                    std::pair<at::Tensor, at::Tensor>* quantized,
                                    bool materialize_norm) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 &&
                  x.is_contiguous() && addition.device() == x.device() &&
                  addition.scalar_type() == x.scalar_type() && addition.sizes() == x.sizes() &&
                  addition.is_contiguous() && gamma.device() == x.device() &&
                  gamma.scalar_type() == x.scalar_type() && gamma.dim() == 1 &&
                  gamma.is_contiguous(),
              "Invalid Qwen3.5 residual norm operands");
  const auto rows = x.size(0), width = x.size(1);
  TORCH_CHECK(rows > 0 && rows <= INT32_MAX && width > 0 && width <= 8192 && gamma.numel() == width,
              "Invalid Qwen3.5 residual norm geometry");
  TORCH_CHECK(materialize_norm || quantized,
              "Omitting normalized Qwen norm output requires FP8 quantized storage");
  c10::cuda::CUDAGuard guard(x.device());
  auto updated = at::empty_like(x);
  auto normalized = materialize_norm ? at::empty_like(x) : at::Tensor();
  if (quantized)
    *quantized = {at::empty_like(x, x.options().dtype(at::kFloat8_e4m3fn)),
                  at::empty({rows, 1}, x.options().dtype(at::kFloat))};
  int threads = 1;
  while (threads < width && threads < 1024)
    threads *= 2;
  auto launch = [&]<int V, bool Quantize>() {
    const size_t staging = Quantize ? width * sizeof(__nv_bfloat16) : 0;
    auto* norm_out = materialize_norm
                         ? reinterpret_cast<__nv_bfloat16*>(normalized.mutable_data_ptr())
                         : nullptr;
    norm_tree<V, true, Quantize><<<rows, threads / V, staging, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gamma.const_data_ptr()),
        norm_out,
        rows,
        width,
        1,
        width,
        0,
        static_cast<float>(eps),
        reinterpret_cast<const __nv_bfloat16*>(addition.const_data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(updated.mutable_data_ptr()),
        quantized ? reinterpret_cast<__nv_fp8_e4m3*>(quantized->first.mutable_data_ptr()) : nullptr,
        quantized ? quantized->second.mutable_data_ptr<float>() : nullptr,
        NormRotary<int32_t>{});
  };
  const bool vector = width % 4 == 0 && reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(addition.const_data_ptr()) % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(gamma.const_data_ptr()) % 8 == 0;
  if (quantized) {
    if (vector)
      launch.template operator()<4, true>();
    else
      launch.template operator()<1, true>();
  } else if (vector)
    launch.template operator()<4, false>();
  else
    launch.template operator()<1, false>();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {updated, normalized};
}

/// Keep convolution and recurrence arithmetic in the reference order,
/// including prefix checkpoint publication.
at::Tensor qwen35_reference_delta_cuda(const at::Tensor& qkv,
                                       const at::Tensor& z,
                                       const at::Tensor& ab,
                                       const at::Tensor& conv,
                                       const at::Tensor& a_log,
                                       const at::Tensor& dt_bias,
                                       const at::Tensor& norm,
                                       const PackedInput& input,
                                       int64_t key_heads,
                                       int64_t value_heads,
                                       double epsilon,
                                       int64_t cache_layer) {
  c10::cuda::CUDAGuard guard(qkv.device());
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && z.scalar_type() == at::kBFloat16 &&
                  ab.scalar_type() == at::kBFloat16 && conv.scalar_type() == at::kBFloat16 &&
                  norm.scalar_type() == at::kBFloat16,
              "Packed DeltaNet CUDA kernels require BF16");
  TORCH_CHECK(key_heads > 0 && value_heads > 0 && value_heads <= 128 &&
                  value_heads % key_heads == 0,
              "Unsupported packed DeltaNet head geometry");
  auto channels = (2 * key_heads + value_heads) * 128, tokens = qkv.size(0);
  TORCH_CHECK(qkv.sizes() == at::IntArrayRef({tokens, channels}) &&
                  z.sizes() == at::IntArrayRef({tokens, value_heads * 128}) &&
                  ab.sizes() == at::IntArrayRef({tokens, 2 * value_heads}) &&
                  conv.size(0) == channels && conv.size(-1) > 0 && conv.size(-1) <= 16,
              "Invalid packed DeltaNet tensors");
  TORCH_CHECK(tokens <= INT32_MAX && tokens * channels <= UINT32_MAX,
              "DeltaNet token buffer exceeds kernel range");
  auto stream = at::cuda::getCurrentCUDAStream(qkv.device().index());
  auto convolution = at::empty_like(qkv),
       qk = at::empty({tokens * key_heads, 256}, qkv.options().dtype(at::kFloat));
  auto decay = at::empty({tokens, 2 * value_heads}, qkv.options().dtype(at::kFloat));
  auto recurrence = at::empty({tokens, value_heads, 128}, qkv.options()),
       output = at::empty_like(recurrence);
  auto bf = [](const at::Tensor& t) {
    return reinterpret_cast<const __nv_bfloat16*>(t.const_data_ptr());
  };
  auto mut = [](at::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.mutable_data_ptr()); };
  auto cu = reinterpret_cast<const uint32_t*>(input.cumulative.const_data_ptr<int32_t>());
  auto cached = prefix_recurrent(input, qkv, cache_layer, value_heads, conv.size(-1));
  if (input.prefix)
    qwen35_cached_conv_cuda(
        qkv, conv, input, cached.history, cached.history_lengths, convolution, false);
  else
    infinity_reference_qwen35_conv_bf16<<<(tokens * channels + 255) / 256, 256, 0, stream>>>(
        bf(qkv), bf(conv), cu, mut(convolution), tokens, channels, conv.size(-1), input.batch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  infinity_reference_qwen35_gdn_prepare<<<tokens * key_heads, 128, 0, stream>>>(
      bf(convolution),
      bf(ab),
      a_log.const_data_ptr<float>(),
      dt_bias.const_data_ptr<float>(),
      qk.mutable_data_ptr<float>(),
      decay.mutable_data_ptr<float>(),
      tokens,
      key_heads,
      value_heads);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (input.prefix)
    qwen35_cached_recurrent_cuda(convolution,
                                 qk,
                                 decay,
                                 input,
                                 recurrence,
                                 key_heads,
                                 value_heads,
                                 false,
                                 cached.initial_sources,
                                 cached.checkpoint_positions,
                                 cached.checkpoint_rows,
                                 cached.checkpoints);
  else if (qwen35_recurrent_supported(qkv.device(), key_heads, value_heads))
    qwen35_recurrent_cuda(convolution, qk, decay, input, recurrence, key_heads, value_heads, false);
  else {
    infinity_reference_qwen35_gdn_recurrent<<<dim3(input.batch, value_heads, 16), 256, 0, stream>>>(
        bf(convolution),
        qk.const_data_ptr<float>(),
        decay.const_data_ptr<float>(),
        cu,
        mut(recurrence),
        key_heads,
        value_heads);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  infinity_reference_qwen35_gdn_norm<<<tokens * value_heads, 128, 0, stream>>>(
      bf(recurrence), bf(z), bf(norm), mut(output), epsilon);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (input.prefix)
    prefix_recurrent_commit(input, qkv, cache_layer, conv.size(-1), cached);
  return output.view({tokens, value_heads * 128});
}
}
