// SPDX-License-Identifier: MIT
// The included Candle kernels retain their MIT notices. This wrapper dispatches
// those native packed kernels on LibTorch's current stream, without Python.
#include "kernels/flashinfer_gdn.h"
#include "kernels/fp8_quant_pair.cuh"
#include "kernels/qwen35_kernels.h"
#include "kernels/gemma2_norm.h"
#include "kernels/qwen35_recurrent.h"
#include "batching/prefix_cache.h"
#include "kernels/qwen35_chunk.h"
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "vendor/candle_kernels/kernels/qwen35_gdn.cu"
#include "vendor/candle_kernels/kernels/gemma_rms_norm.cu"

namespace infinity {
namespace {
/// Aligned four-value BF16 pack used by the native convolution path.
struct alignas(8) ConvValues {
  __nv_bfloat16 values[4];
};

// Keep the convolution accumulation and SiLU cast order identical on both routes.
__device__ __forceinline__ void
conv_accumulate(float& sum, __nv_bfloat16 value, __nv_bfloat16 weight) {
  sum += __bfloat162float(value) * __bfloat162float(weight);
}

__device__ __forceinline__ __nv_bfloat16 conv_silu(float sum) {
  const float rounded = __bfloat162float(__float2bfloat16_rn(sum));
  return __float2bfloat16_rn(rounded / (1.f + expf(-rounded)));
}

template <bool Cached = false>
__device__ __forceinline__ ConvValues conv_vector(const __nv_bfloat16* x,
                                                  const __nv_bfloat16* weight,
                                                  int column,
                                                  int token,
                                                  int kernel,
                                                  uint32_t begin,
                                                  int64_t row_stride,
                                                  int history_end = 0,
                                                  int previous = 0,
                                                  const __nv_bfloat16* history = nullptr,
                                                  int64_t history_stride = 0) {
  float sums[4] = {};
  for (int j = 0; j < kernel; ++j) {
    const int source = token + j - kernel + 1;
    const __nv_bfloat16* row = nullptr;
    if (source >= int(begin))
      row = x + int64_t(source) * row_stride;
    else if constexpr (Cached) {
      if (source >= int(begin) - previous)
        row = history + int64_t(history_end + source - int(begin)) * history_stride;
    }
    if (row) {
      const auto values = *reinterpret_cast<const ConvValues*>(row + column);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        conv_accumulate(sums[i], values.values[i], weight[(column + i) * kernel + j]);
    }
  }
  ConvValues result;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    result.values[i] = conv_silu(sums[i]);
  return result;
}

// Cached suffixes read their immutable prefix tail; short prefixes need no padding.
template <bool Cached = false>
__global__ void packed_conv_vector(const __nv_bfloat16* x,
                                   const __nv_bfloat16* weight,
                                   const uint32_t* cumulative,
                                   __nv_bfloat16* output,
                                   int channels,
                                   int kernel,
                                   int sequences,
                                   int64_t row_stride,
                                   const int64_t* sources = nullptr,
                                   const __nv_bfloat16* history = nullptr,
                                   const int32_t* history_cu = nullptr) {
  const int token = blockIdx.x, column = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
  if (column >= channels)
    return;
  int lo = 0, hi = sequences;
  while (lo + 1 < hi) {
    const int middle = (lo + hi) / 2;
    if (cumulative[middle] <= token)
      lo = middle;
    else
      hi = middle;
  }
  int history_end = 0, previous = 0;
  if constexpr (Cached) {
    history_end = history_cu[sources[lo] + 1];
    previous = history_end - history_cu[sources[lo]];
  }
  *reinterpret_cast<ConvValues*>(output + int64_t(token) * channels + column) =
      conv_vector<Cached>(x,
                          weight,
                          column,
                          token,
                          kernel,
                          cumulative[lo],
                          row_stride,
                          history_end,
                          previous,
                          history,
                          channels);
}
}

// SPDX-License-Identifier: MIT
// Adapted from Candle gemma_rope_reference_bf16 (included above with its full
// MIT notices). Preserve BF16 rounding after each product. Read original
// packed strides and per-token positions directly; no synthetic rows or heads.
namespace {
// Compose one split-half rotary pair while preserving each rounded product before
// the final add/sub. Shared by the packed rotary and the fused Gemma4 transform.
template <typename T>
__device__ __forceinline__ void staged_rotary_pair(
    const T* a_source, const T* b_source, const T* cos, const T* sin, T* first, T* second) {
  const auto a = float(*a_source), b = float(*b_source);
  const auto c = float(*cos), s = float(*sin);
  const auto ac = float(T(__fmul_rn(a, c)));
  const auto bs = float(T(__fmul_rn(b, s)));
  const auto bc = float(T(__fmul_rn(b, c)));
  const auto as = float(T(__fmul_rn(a, s)));
  *first = T(__fsub_rn(ac, bs));
  *second = T(__fadd_rn(bc, as));
}

template <typename T>
__global__ void staged_rotary(const T* x,
                              const T* cos,
                              const T* sin,
                              const int64_t* positions,
                              T* out,
                              int64_t pairs,
                              int64_t heads,
                              int64_t half,
                              int64_t token_stride,
                              int64_t head_stride,
                              int64_t table_rows) {
  const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= pairs)
    return;
  const auto column = i % half, head = (i / half) % heads, token = i / (half * heads);
  const auto source = token * token_stride + head * head_stride + column;
  CUDA_KERNEL_ASSERT(positions[token] >= 0 && positions[token] < table_rows);
  const auto frequency = positions[token] * half + column;
  const auto destination = (token * heads + head) * half * 2 + column;
  staged_rotary_pair(x + source,
                     x + source + half,
                     cos + frequency,
                     sin + frequency,
                     out + destination,
                     out + destination + half);
}
}

at::Tensor gemma_rotary_cuda(const at::Tensor& x,
                             const at::Tensor& cos,
                             const at::Tensor& sin,
                             const at::Tensor& positions) {
  TORCH_CHECK(x.is_cuda() && (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf) &&
                  x.dim() == 3 && x.stride(2) == 1,
              "Gemma rotary requires FP16/BF16 packed T/H/D rows");
  TORCH_CHECK(x.size(2) > 0 && x.numel() / 2 <= int64_t(INT32_MAX) * 256,
              "Gemma rotary launch exceeds kernel range");
  const auto half = x.size(2) / 2;
  TORCH_CHECK(x.size(2) == 2 * half && cos.dim() == 2 && cos.size(1) == half &&
                  cos.sizes() == sin.sizes(),
              "Invalid rotary dimensions");
  TORCH_CHECK(cos.device() == x.device() && sin.device() == x.device() &&
                  positions.device() == x.device() && cos.scalar_type() == x.scalar_type() &&
                  sin.scalar_type() == x.scalar_type() && positions.scalar_type() == at::kLong &&
                  cos.is_contiguous() && sin.is_contiguous() && positions.is_contiguous() &&
                  positions.numel() == x.size(0),
              "Invalid rotary tables/positions");
  c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty(x.sizes(), x.options());
  const auto pairs = x.numel() / 2;
  if (pairs) {
    AT_DISPATCH_REDUCED_FLOATING_TYPES(x.scalar_type(), "gemma_rotary", [&] {
      staged_rotary<scalar_t><<<(pairs + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const scalar_t*>(x.const_data_ptr()),
          reinterpret_cast<const scalar_t*>(cos.const_data_ptr()),
          reinterpret_cast<const scalar_t*>(sin.const_data_ptr()),
          positions.const_data_ptr<int64_t>(),
          reinterpret_cast<scalar_t*>(out.mutable_data_ptr()),
          pairs,
          x.size(1),
          half,
          x.stride(0),
          x.stride(1),
          cos.size(0));
    });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// SPDX-License-Identifier: MIT
// Adapted from backends/candle/src/kernels/gemma_rms_norm.cu.
// Candle compiles this reference with --fmad=false. Keep the mean and epsilon
// as separate FP32 rounds without changing other native kernel flags.
template <bool VIRTUAL_LANES, bool PAIRED = false, bool RESIDUAL = false>
__device__ __forceinline__ void
infinity_gemma_rms_norm_reference_impl(const __nv_bfloat16* x,
                                       const float* scale,
                                       __nv_bfloat16* out,
                                       unsigned int width,
                                       unsigned int heads,
                                       unsigned long long token_stride,
                                       float eps,
                                       const __nv_bfloat16* router_scale = nullptr,
                                       __nv_bfloat16 root = {},
                                       const __nv_bfloat16* residual = nullptr) {
  const size_t base = static_cast<size_t>(blockIdx.x / heads) * token_stride +
                      static_cast<size_t>(blockIdx.x % heads) * width;
  const size_t out_base = static_cast<size_t>(blockIdx.x) * width;
  __shared__ float sums[1024];
  float sum = 0.f;
  if constexpr (VIRTUAL_LANES) {
    // Emulate the original logical lanes with four compile-time accumulators.
    // The reference block has at most 256 threads and logical lanes are capped
    // at 1024, so lanes is always 1, 2, or 4. Scalar accumulators remove the
    // runtime local-array index while preserving lane assignment and fold order.
    unsigned int logical_threads = 1;
    while (logical_threads < width && logical_threads < 1024)
      logical_threads <<= 1;
    const unsigned int lanes = logical_threads / blockDim.x;
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
    for (unsigned int col = threadIdx.x; col < width; col += logical_threads) {
      float v = __bfloat162float(x[base + col]);
      p0 += v * v;
    }
    if (lanes > 1) {
      for (unsigned int col = threadIdx.x + blockDim.x; col < width; col += logical_threads) {
        float v = __bfloat162float(x[base + col]);
        p1 += v * v;
      }
    }
    if (lanes > 2) {
      for (unsigned int col = threadIdx.x + 2 * blockDim.x; col < width; col += logical_threads) {
        float v = __bfloat162float(x[base + col]);
        p2 += v * v;
      }
      for (unsigned int col = threadIdx.x + 3 * blockDim.x; col < width; col += logical_threads) {
        float v = __bfloat162float(x[base + col]);
        p3 += v * v;
      }
    }
    if (lanes == 4) {
      p0 += p2;
      p1 += p3;
      p0 += p1;
    } else if (lanes == 2) {
      p0 += p1;
    }
    sum = p0;
  } else {
    for (unsigned int col = threadIdx.x; col < width; col += blockDim.x) {
      float v = __bfloat162float(x[base + col]);
      sum += v * v;
    }
  }
  sums[threadIdx.x] = sum;
  for (unsigned int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
    __syncthreads();
    if (threadIdx.x < stride)
      sums[threadIdx.x] += sums[threadIdx.x + stride];
  }
  // Finish the same reduction tree within the first warp.
  if (threadIdx.x < 32) {
    sum = sums[threadIdx.x];
    const unsigned int mask = __activemask();
    for (unsigned int stride = blockDim.x < 32 ? blockDim.x / 2 : 16; stride; stride >>= 1) {
      float other = __shfl_down_sync(mask, sum, stride);
      if (threadIdx.x < stride)
        sum += other;
    }
    if (threadIdx.x == 0) {
      float mean = __fmul_rn(sum, static_cast<float>(1.0 / static_cast<double>(width)));
      sums[0] = sqrtf(__fadd_rn(mean, eps));
    }
  }
  __syncthreads();
  for (unsigned int col = threadIdx.x; col < width; col += blockDim.x) {
    float normalized = __bfloat162float(x[base + col]) / sums[0];
    if constexpr (RESIDUAL) {
      const auto rounded = __float2bfloat16_rn(normalized * scale[col]);
      out[out_base + col] = __hadd(residual[out_base + col], rounded);
    } else
      out[out_base + col] = __float2bfloat16_rn(normalized * scale[col]);
    if constexpr (PAIRED) {
      __nv_bfloat16 router = __float2bfloat16_rn(normalized * 1.f);
      router = router * root + __float2bfloat16_rn(0.f);
      out[static_cast<size_t>(gridDim.x) * width + out_base + col] = router * router_scale[col];
    }
  }
}

// SPDX-License-Identifier: MIT
// Adapted from the Candle-derived Gemma reference norm above.
// Vectorize the row loads and stores while retaining the reference's 1024
// logical accumulators and FP32 reduction order for wide contiguous rows.
struct alignas(16) GemmaNormVector {
  __nv_bfloat16 values[8];
};

constexpr unsigned int gemma_norm_vector_threads = 128;

static __device__ __forceinline__ void gemma_rms_norm_reference_wide(const __nv_bfloat16* x,
                                                                     const float* scale,
                                                                     __nv_bfloat16* output,
                                                                     unsigned int width,
                                                                     float eps) {
  constexpr unsigned int lanes = 1024;
  const bool vectorized = width % 8 == 0 &&
                          reinterpret_cast<uintptr_t>(x) % alignof(GemmaNormVector) == 0 &&
                          reinterpret_cast<uintptr_t>(output) % alignof(GemmaNormVector) == 0;
  __shared__ float sums[lanes];
  float partial[8]{};
  for (unsigned int col = threadIdx.x * 8; col < width; col += lanes) {
    if (vectorized) {
      const auto vec = reinterpret_cast<const GemmaNormVector*>(x)[col / 8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = __bfloat162float(vec.values[i]);
        partial[i] += v * v;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (col + i < width) {
          const float v = __bfloat162float(x[col + i]);
          partial[i] += v * v;
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i)
    sums[threadIdx.x * 8 + i] = partial[i];
  for (unsigned int stride = lanes / 2; stride >= 32; stride >>= 1) {
    __syncthreads();
    for (unsigned int col = threadIdx.x; col < stride; col += blockDim.x)
      sums[col] += sums[col + stride];
  }
  if (threadIdx.x < 32) {
    float sum = sums[threadIdx.x];
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (threadIdx.x == 0) {
      const float mean = __fmul_rn(sum, static_cast<float>(1.0 / static_cast<double>(width)));
      sums[0] = sqrtf(__fadd_rn(mean, eps));
    }
  }
  __syncthreads();
  const float denom = sums[0];
  for (unsigned int col = threadIdx.x * 8; col < width; col += lanes) {
    if (vectorized) {
      auto vec = reinterpret_cast<const GemmaNormVector*>(x)[col / 8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        vec.values[i] =
            __float2bfloat16_rn((__bfloat162float(vec.values[i]) / denom) * scale[col + i]);
      reinterpret_cast<GemmaNormVector*>(output)[col / 8] = vec;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (col + i < width)
          output[col + i] =
              __float2bfloat16_rn((__bfloat162float(x[col + i]) / denom) * scale[col + i]);
      }
    }
  }
}

// Wide rows use eight consecutive logical lanes per thread. Narrow rows fold
// virtual lanes into at most 256 physical threads before the shared reduction.
static __global__ void infinity_gemma_rms_norm_reference_bf16(const __nv_bfloat16* x,
                                                              const float* scale,
                                                              __nv_bfloat16* out,
                                                              unsigned int width,
                                                              unsigned int heads,
                                                              unsigned long long token_stride,
                                                              float eps) {
  if (width >= 1024) {
    const size_t base = static_cast<size_t>(blockIdx.x / heads) * token_stride +
                        static_cast<size_t>(blockIdx.x % heads) * width;
    const size_t out_base = static_cast<size_t>(blockIdx.x) * width;
    gemma_rms_norm_reference_wide(x + base, scale, out + out_base, width, eps);
  } else
    infinity_gemma_rms_norm_reference_impl<true>(x, scale, out, width, heads, token_stride, eps);
}

// SPDX-License-Identifier: MIT
// Adapted from backends/candle/src/kernels/gemma_rms_norm.cu.
// Candle compiles this reference with --fmad=false. Keep the mean and epsilon
// as separate FP32 rounds without changing other native kernel flags.
template <bool VIRTUAL_LANES, bool PAIRED = false, bool RESIDUAL = false>
__device__ __forceinline__ void
g2_candidate_reference_impl(const __nv_bfloat16* x,
                            const float* scale,
                            __nv_bfloat16* out,
                            unsigned int width,
                            unsigned int heads,
                            unsigned long long token_stride,
                            float eps,
                            const __nv_bfloat16* router_scale = nullptr,
                            __nv_bfloat16 root = {},
                            const __nv_bfloat16* residual = nullptr) {
  const size_t base = static_cast<size_t>(blockIdx.x / heads) * token_stride +
                      static_cast<size_t>(blockIdx.x % heads) * width;
  const size_t out_base = static_cast<size_t>(blockIdx.x) * width;
  __shared__ float sums[1024];
  float sum = 0.f;
  if constexpr (VIRTUAL_LANES) {
    // Emulate the original logical lanes with four compile-time accumulators.
    // The reference block has at most 256 threads and logical lanes are capped
    // at 1024, so lanes is always 1, 2, or 4. Scalar accumulators remove the
    // runtime local-array index while preserving lane assignment and fold order.
    unsigned int logical_threads = 1;
    while (logical_threads < width && logical_threads < 1024)
      logical_threads <<= 1;
    const unsigned int lanes = logical_threads / blockDim.x;
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
    for (unsigned int col = threadIdx.x; col < width; col += logical_threads) {
      float v = __bfloat162float(x[base + col]);
      p0 = __fadd_rn(p0, __fmul_rn(v, v));
    }
    if (lanes > 1) {
      for (unsigned int col = threadIdx.x + blockDim.x; col < width; col += logical_threads) {
        float v = __bfloat162float(x[base + col]);
        p1 = __fadd_rn(p1, __fmul_rn(v, v));
      }
    }
    if (lanes > 2) {
      for (unsigned int col = threadIdx.x + 2 * blockDim.x; col < width; col += logical_threads) {
        float v = __bfloat162float(x[base + col]);
        p2 = __fadd_rn(p2, __fmul_rn(v, v));
      }
      for (unsigned int col = threadIdx.x + 3 * blockDim.x; col < width; col += logical_threads) {
        float v = __bfloat162float(x[base + col]);
        p3 = __fadd_rn(p3, __fmul_rn(v, v));
      }
    }
    if (lanes == 4) {
      p0 = __fadd_rn(p0, p2);
      p1 = __fadd_rn(p1, p3);
      p0 = __fadd_rn(p0, p1);
    } else if (lanes == 2) {
      p0 = __fadd_rn(p0, p1);
    }
    sum = p0;
  } else {
    for (unsigned int col = threadIdx.x; col < width; col += blockDim.x) {
      float v = __bfloat162float(x[base + col]);
      sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
  }
  sums[threadIdx.x] = sum;
  for (unsigned int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
    __syncthreads();
    if (threadIdx.x < stride)
      sums[threadIdx.x] = __fadd_rn(sums[threadIdx.x], sums[threadIdx.x + stride]);
  }
  // Finish the same reduction tree within the first warp.
  if (threadIdx.x < 32) {
    sum = sums[threadIdx.x];
    const unsigned int mask = __activemask();
    for (unsigned int stride = blockDim.x < 32 ? blockDim.x / 2 : 16; stride; stride >>= 1) {
      float other = __shfl_down_sync(mask, sum, stride);
      if (threadIdx.x < stride)
        sum = __fadd_rn(sum, other);
    }
    if (threadIdx.x == 0) {
      float mean = __fmul_rn(sum, static_cast<float>(1.0 / static_cast<double>(width)));
      sums[0] = sqrtf(__fadd_rn(mean, eps));
    }
  }
  __syncthreads();
  for (unsigned int col = threadIdx.x; col < width; col += blockDim.x) {
    float normalized = __fdiv_rn(__bfloat162float(x[base + col]), sums[0]);
    if constexpr (RESIDUAL) {
      const auto rounded = __float2bfloat16_rn(__fmul_rn(normalized, scale[col]));
      out[out_base + col] = __hadd(residual[out_base + col], rounded);
    } else
      out[out_base + col] = __float2bfloat16_rn(__fmul_rn(normalized, scale[col]));
    if constexpr (PAIRED) {
      __nv_bfloat16 router = __float2bfloat16_rn(normalized * 1.f);
      router = router * root + __float2bfloat16_rn(0.f);
      out[static_cast<size_t>(gridDim.x) * width + out_base + col] = router * router_scale[col];
    }
  }
}

static __global__ void g2_candidate_reference_bf16(const __nv_bfloat16* x,
                                                   const float* scale,
                                                   __nv_bfloat16* out,
                                                   unsigned int width,
                                                   unsigned int heads,
                                                   unsigned long long token_stride,
                                                   float eps) {
  g2_candidate_reference_impl<false>(x, scale, out, width, heads, token_stride, eps);
}

// Adapted from MIT Candle warp_reference<256>, explicit RN staging for native TU.
static __global__ void g2_candidate_warp(const __nv_bfloat16* x,
                                         const float* scale,
                                         __nv_bfloat16* out,
                                         unsigned width,
                                         unsigned heads,
                                         unsigned long long stride,
                                         float eps,
                                         unsigned rows) {
  unsigned lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows)
    return;
  size_t base = size_t(row / heads) * stride + size_t(row % heads) * width;
  float partial[8] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i)
    for (unsigned col = lane + i * 32; col < width; col += 256) {
      float v = __bfloat162float(x[base + col]);
      partial[i] = __fadd_rn(partial[i], __fmul_rn(v, v));
    }
#pragma unroll
  for (int step = 4; step; step >>= 1) {
#pragma unroll
    for (int i = 0; i < step; ++i)
      partial[i] = __fadd_rn(partial[i], partial[i + step]);
  }
  float sum = partial[0];
#pragma unroll
  for (int step = 16; step; step >>= 1) {
    float other = __shfl_down_sync(0xffffffff, sum, step);
    if (lane < step)
      sum = __fadd_rn(sum, other);
  }
  float den = 0;
  if (!lane)
    den = sqrtf(__fadd_rn(__fmul_rn(sum, float(1. / double(width))), eps));
  den = __shfl_sync(0xffffffff, den, 0);
  for (unsigned col = lane; col < width; col += 32)
    out[size_t(row) * width + col] =
        __float2bfloat16_rn(__fmul_rn(__fdiv_rn(__bfloat162float(x[base + col]), den), scale[col]));
}

static __global__ void g2_candidate_compact(const __nv_bfloat16* x,
                                            const float* scale,
                                            __nv_bfloat16* out,
                                            unsigned w,
                                            unsigned h,
                                            unsigned long long s,
                                            float e) {
  g2_candidate_reference_impl<true>(x, scale, out, w, h, s, e);
}

at::Tensor gemma2_norm_cuda(const at::Tensor& x, const at::Tensor& scale, double eps) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 &&
                  scale.scalar_type() == at::kFloat && (x.dim() == 2 || x.dim() == 3) &&
                  x.stride(-1) == 1 && scale.device() == x.device(),
              "Gemma2 compact RMS requires original packed BF16/F32 operands");
  const auto width = x.size(-1);
  TORCH_CHECK(width > 0, "Gemma2 norm width must be positive");
  const auto rows = x.numel() / width;
  TORCH_CHECK(rows > 0 && rows <= INT32_MAX, "Gemma2 norm row bounds");
  if (!((width == 256 && rows >= 4096) || (width == 512 && rows >= 2048)))
    return gemma_norm_cuda(x, scale, eps, true);
  TORCH_CHECK(scale.numel() == width && scale.is_contiguous() &&
                  (x.dim() != 3 || x.stride(1) == width),
              "Gemma2 compact RMS scale/layout mismatch");
  c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty(x.sizes(), x.options());
  unsigned w = x.size(-1), h = x.dim() == 3 ? x.size(1) : 1, r = x.numel() / w;
  auto stream = at::cuda::getCurrentCUDAStream();
  int threads = 1;
  while (threads < w && threads < 1024)
    threads *= 2;
  auto a = reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr());
  auto b = reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr());
  if (w == 256 && r >= 4096)
    g2_candidate_warp<<<(r + 7) / 8, 256, 0, stream>>>(
        a, scale.const_data_ptr<float>(), b, w, h, x.stride(0), eps, r);
  else if (w > 256 && r >= 2048)
    g2_candidate_compact<<<r, 256, 0, stream>>>(
        a, scale.const_data_ptr<float>(), b, w, h, x.stride(0), eps);
  else
    g2_candidate_reference_bf16<<<r, threads, 0, stream>>>(
        a, scale.const_data_ptr<float>(), b, w, h, x.stride(0), eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// SPDX-License-Identifier: MIT
// Same original sqrt/div norm tree and BF16 norm cast; retain residual-first
// BF16 addition while removing the standalone add launch. No rsqrt substitution.
static __global__ void g2_residual_reference(const __nv_bfloat16* x,
                                             const float* scale,
                                             const __nv_bfloat16* residual,
                                             __nv_bfloat16* out,
                                             unsigned width,
                                             float eps) {
  infinity_gemma_rms_norm_reference_impl<false, false, true>(
      x, scale, out, width, 1, width, eps, nullptr, {}, residual);
}

static __global__ void g2_residual_compact(const __nv_bfloat16* x,
                                           const float* scale,
                                           const __nv_bfloat16* residual,
                                           __nv_bfloat16* out,
                                           unsigned width,
                                           float eps) {
  g2_candidate_reference_impl<true, false, true>(
      x, scale, out, width, 1, width, eps, nullptr, {}, residual);
}

at::Tensor gemma2_residual_norm_cuda(const at::Tensor& residual,
                                     const at::Tensor& x,
                                     const at::Tensor& scale,
                                     double eps) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == 512 &&
                  x.is_contiguous(),
              "Gemma2 residual norm requires original contiguous BF16 hidden width512");
  TORCH_CHECK(residual.device() == x.device() && residual.scalar_type() == x.scalar_type() &&
                  residual.sizes() == x.sizes() && residual.is_contiguous() &&
                  scale.device() == x.device() && scale.scalar_type() == at::kFloat &&
                  scale.is_contiguous() && scale.numel() == 512,
              "Gemma2 residual norm operand mismatch");
  TORCH_CHECK(x.size(0) > 0 && x.size(0) <= INT32_MAX, "Gemma2 residual norm row bounds");
  c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty(x.sizes(), x.options());
  const auto* src = reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr());
  const auto* res = reinterpret_cast<const __nv_bfloat16*>(residual.const_data_ptr());
  auto* dst = reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (x.size(0) >= 2048)
    g2_residual_compact<<<x.size(0), 256, 0, stream>>>(
        src, scale.const_data_ptr<float>(), res, dst, 512, eps);
  else
    g2_residual_reference<<<x.size(0), 512, 0, stream>>>(
        src, scale.const_data_ptr<float>(), res, dst, 512, eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Adapted from the MIT precise_activation in Candle's gated_activation.cu.
// The original source and its complete notices remain in the repository.
template <bool Gelu, typename T> __device__ __forceinline__ T gemma_precise_activation(T x) {
  if constexpr (Gelu) {
    T square = x * x, cube = square * x;
    T alpha = x + T(.044715) * cube;
    T tanh_input = T(M_2_SQRTPI * M_SQRT1_2) * alpha;
    T tanh_value = T(tanhf(float(tanh_input)));
    return T(.5) * x * (T(1.) + tanh_value);
  } else {
    using Native = std::conditional_t<std::is_same_v<T, at::BFloat16>, __nv_bfloat16, __half>;
    T exponential = T(float(hexp(Native(-float(x))))), denominator = T(1.) + exponential;
    return x / denominator;
  }
}

template <typename T, int Lanes> struct alignas(sizeof(T) * Lanes) GemmaGateValues {
  T values[Lanes];
};

// Aligned rows use packed accesses in the same gate implementation. Each lane
// retains the scalar activation and multiply rounding, including BF16 subnormals.
template <bool Gelu, typename T, int Lanes = 1>
__global__ void gemma_precise_gate(const T* x, T* out, int64_t width, unsigned int tiles) {
  const int64_t row = blockIdx.x / tiles;
  const int64_t column = (int64_t(blockIdx.x % tiles) * blockDim.x + threadIdx.x) * Lanes;
  if (column >= width)
    return;
  const int64_t base = row * 2 * width;
  using Values = GemmaGateValues<T, Lanes>;
  const auto gate = *reinterpret_cast<const Values*>(x + base + column);
  const auto up = *reinterpret_cast<const Values*>(x + base + width + column);
  Values result;
#pragma unroll
  for (int i = 0; i < Lanes; ++i)
    result.values[i] = gemma_precise_activation<Gelu, T>(gate.values[i]) * up.values[i];
  *reinterpret_cast<Values*>(out + row * width + column) = result;
}

template <bool Gelu, typename T>
__global__ void gemma_precise_unary(const T* x, T* out, int64_t count) {
  auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = gemma_precise_activation<Gelu, T>(x[i]);
}

at::Tensor gemma_activation_cuda(const at::Tensor& value, bool gelu) {
  c10::cuda::CUDAGuard guard(value.device());
  TORCH_CHECK((value.scalar_type() == at::kBFloat16 || value.scalar_type() == at::kHalf),
              "Gemma precise activation requires FP16/BF16");
  auto x = value.contiguous(), out = at::empty_like(x);
  if (out.numel() == 0)
    return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_REDUCED_FLOATING_TYPES(x.scalar_type(), "gemma_activation", [&] {
    auto input = reinterpret_cast<const scalar_t*>(x.data_ptr());
    auto output = reinterpret_cast<scalar_t*>(out.data_ptr());
    if (gelu)
      gemma_precise_unary<true, scalar_t>
          <<<(out.numel() + 255) / 256, 256, 0, stream>>>(input, output, out.numel());
    else
      gemma_precise_unary<false, scalar_t>
          <<<(out.numel() + 255) / 256, 256, 0, stream>>>(input, output, out.numel());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Native half2 arithmetic keeps the same FP16 rounding stages while processing adjacent columns.
__global__ void
gemma_half2_gelu_gate(const __half2* x, __half2* out, int64_t count, int64_t width) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto row = i / width, column = i % width;
  const auto gate = x[row * 2 * width + column];
  const auto one = __float2half2_rn(1.f);
  const auto cube = __hmul2_rn(__hmul2_rn(gate, gate), gate);
  const auto alpha = __hadd2_rn(gate, __hmul2_rn(__float2half2_rn(.044715f), cube));
  const auto angle = __half22float2(__hmul2_rn(__float2half2_rn(M_2_SQRTPI * M_SQRT1_2), alpha));
  const auto tangent = __floats2half2_rn(tanhf(angle.x), tanhf(angle.y));
  const auto value = __hmul2_rn(__hmul2_rn(__float2half2_rn(.5f), gate), __hadd2_rn(one, tangent));
  out[i] = __hmul2_rn(value, x[row * 2 * width + width + column]);
}

at::Tensor gemma_gated_cuda(const at::Tensor& x, bool gelu) {
  c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK((x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf) &&
                  x.is_contiguous() && x.dim() == 2 && x.size(1) % 2 == 0,
              "Gemma precise GLU requires contiguous packed FP16/BF16 projection");
  auto width = x.size(1) / 2;
  auto out = at::empty({x.size(0), width}, x.options());
  if (out.numel() == 0)
    return out;
  auto stream = at::cuda::getCurrentCUDAStream(x.device().index());
  if (gelu && x.scalar_type() == at::kHalf && width % 2 == 0 &&
      reinterpret_cast<uintptr_t>(x.const_data_ptr()) % alignof(__half2) == 0) {
    const auto* input = reinterpret_cast<const __half2*>(x.const_data_ptr());
    auto* output = reinterpret_cast<__half2*>(out.mutable_data_ptr());
    const auto count = out.numel() / 2;
    gemma_half2_gelu_gate<<<(count + 255) / 256, 256, 0, stream>>>(input, output, count, width / 2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
  const bool packed = gelu && width % 4 == 0 &&
                      reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(out.mutable_data_ptr()) % 8 == 0;
  const auto tile_width = packed ? 1024 : 256;
  const auto tiles = static_cast<unsigned int>((width + tile_width - 1) / tile_width);
  const auto blocks = static_cast<unsigned int>(out.size(0)) * tiles;
  AT_DISPATCH_REDUCED_FLOATING_TYPES(x.scalar_type(), "gemma_activation", [&] {
    auto input = reinterpret_cast<const scalar_t*>(x.const_data_ptr());
    auto output = reinterpret_cast<scalar_t*>(out.mutable_data_ptr());
    if (packed)
      gemma_precise_gate<true, scalar_t, 4>
          <<<blocks, 256, 0, stream>>>(input, output, width, tiles);
    else if (gelu)
      gemma_precise_gate<true, scalar_t><<<blocks, 256, 0, stream>>>(input, output, width, tiles);
    else
      gemma_precise_gate<false, scalar_t><<<blocks, 256, 0, stream>>>(input, output, width, tiles);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

namespace {
template <bool Reference, bool WarpRows>
__global__ void gemma_half_norm(const at::Half* x,
                                const float* scale,
                                at::Half* out,
                                int64_t width,
                                int64_t heads,
                                int64_t stride,
                                int64_t rows,
                                float epsilon,
                                const at::Half* residual) {
  const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
  if (row >= rows)
    return;
  const int64_t base = (row / heads) * stride + (row % heads) * width;
  float sum = 0.f;
  for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
    float value = float(x[base + col]);
    sum = __fadd_rn(sum, __fmul_rn(value, value));
  }
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  float denominator;
  if constexpr (WarpRows) {
    sum = __shfl_sync(0xffffffff, sum, 0);
    const float variance = __fadd_rn(__fmul_rn(sum, 1.f / width), epsilon);
    denominator = Reference ? sqrtf(variance) : rsqrtf(variance);
  } else {
    __shared__ float partial[8];
    if ((threadIdx.x & 31) == 0)
      partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
      sum = threadIdx.x < blockDim.x / 32 ? partial[threadIdx.x] : 0.f;
      for (int offset = 16; offset; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
      if (threadIdx.x == 0) {
        const float variance = __fadd_rn(__fmul_rn(sum, 1.f / width), epsilon);
        partial[0] = Reference ? sqrtf(variance) : rsqrtf(variance);
      }
    }
    __syncthreads();
    denominator = partial[0];
  }
  for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
    const float value = float(x[base + col]);
    const float normalized = Reference ? value / denominator : __fmul_rn(value, denominator);
    auto result = at::Half(__fmul_rn(normalized, scale[col]));
    if (residual)
      result = at::Half(__fadd_rn(float(residual[row * width + col]), float(result)));
    out[row * width + col] = result;
  }
}
}

static at::Tensor gemma_norm_impl(const at::Tensor& x,
                                  const at::Tensor& scale,
                                  double epsilon,
                                  bool reference,
                                  const at::Tensor& residual) {
  c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK((x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf) &&
                  scale.scalar_type() == at::kFloat && x.dim() >= 2 && x.dim() <= 3 &&
                  x.stride(-1) == 1,
              "Gemma CUDA norm requires packed FP16/BF16 rows and FP32 scales");
  auto width = x.size(-1), heads = x.dim() == 3 ? x.size(1) : 1, rows = x.numel() / width;
  TORCH_CHECK(width > 0 && width <= 8192 && scale.numel() == width,
              "Invalid Gemma CUDA norm width");
  auto output = at::empty(x.sizes(), x.options());
  int threads = 1;
  // Limit the scalar launches to 256 threads. The reference kernels preserve
  // the original logical reduction tree when using fewer threads.
  while (threads < width && threads < 256)
    threads *= 2;
  // The optimized legacy reduction uses a full-warp shuffle mask.
  // Widths below32 still need32 participating lanes (extra lanes sum zero).
  if (!reference && threads < 32)
    threads = 32;
  auto stream = at::cuda::getCurrentCUDAStream(x.device().index());
  if (x.scalar_type() == at::kHalf) {
    auto launch = [&](auto recipe) {
      constexpr bool ref = decltype(recipe)::value;
      // Small batches spread rows across SMs; bulk work shares a CTA across four warps.
      if (rows < 1024)
        gemma_half_norm<ref, false><<<rows, 256, 0, stream>>>(
            x.const_data_ptr<at::Half>(),
            scale.const_data_ptr<float>(),
            output.mutable_data_ptr<at::Half>(),
            width,
            heads,
            x.stride(0),
            rows,
            epsilon,
            residual.defined() ? residual.const_data_ptr<at::Half>() : nullptr);
      else
        gemma_half_norm<ref, true><<<(rows + 3) / 4, dim3(32, 4), 0, stream>>>(
            x.const_data_ptr<at::Half>(),
            scale.const_data_ptr<float>(),
            output.mutable_data_ptr<at::Half>(),
            width,
            heads,
            x.stride(0),
            rows,
            epsilon,
            residual.defined() ? residual.const_data_ptr<at::Half>() : nullptr);
    };
    if (reference)
      launch(std::true_type{});
    else
      launch(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
  }
  auto source = reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr());
  auto destination = reinterpret_cast<__nv_bfloat16*>(output.mutable_data_ptr());
  if (reference)
    infinity_gemma_rms_norm_reference_bf16<<<rows,
                                             width >= 1024 ? gemma_norm_vector_threads : threads,
                                             0,
                                             stream>>>(
        source, scale.const_data_ptr<float>(), destination, width, heads, x.stride(0), epsilon);
  else
    gemma_rms_norm_bf16<<<rows, threads, 0, stream>>>(
        source, scale.const_data_ptr<float>(), destination, width, heads, x.stride(0), epsilon);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

at::Tensor
gemma_norm_cuda(const at::Tensor& x, const at::Tensor& scale, double epsilon, bool reference) {
  return gemma_norm_impl(x, scale, epsilon, reference, {});
}

at::Tensor gemma_half_residual_norm_cuda(const at::Tensor& residual,
                                         const at::Tensor& x,
                                         const at::Tensor& scale,
                                         double epsilon,
                                         bool reference) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.is_contiguous() &&
                  residual.device() == x.device() && residual.scalar_type() == x.scalar_type() &&
                  residual.sizes() == x.sizes() && residual.is_contiguous(),
              "Gemma fused residual requires matching packed FP16 rows");
  return gemma_norm_impl(x, scale, epsilon, reference, residual);
}

// SPDX-License-Identifier: MIT
// Adapted from the included Candle gemma_rms_norm_bf16, retaining its
// complete notices and exact reduction tree. BF16 scratch preserves the
// original norm output cast before Candle's contracted BF16 rotary.
namespace {
__global__ void gemma3_qk_norm_rotary(const __nv_bfloat16* q,
                                      const __nv_bfloat16* k,
                                      const float* qs,
                                      const float* ks,
                                      const __nv_bfloat16* cosine,
                                      const __nv_bfloat16* sine,
                                      const int64_t* positions,
                                      __nv_bfloat16* qo,
                                      __nv_bfloat16* ko,
                                      unsigned width,
                                      unsigned qheads,
                                      unsigned kheads,
                                      unsigned long long qstride,
                                      unsigned long long kstride,
                                      unsigned long long qrows,
                                      float eps,
                                      int64_t table_rows) {
  const bool query = blockIdx.x < qrows;
  const auto row = query ? static_cast<unsigned long long>(blockIdx.x) : blockIdx.x - qrows;
  const auto heads = query ? qheads : kheads;
  const auto token = row / heads;
  const auto base = token * (query ? qstride : kstride) + (row % heads) * width;
  const auto* x = query ? q : k;
  const auto* scale = query ? qs : ks;
  auto* out = query ? qo : ko;
  float sum = 0.f;
  for (unsigned col = threadIdx.x; col < width; col += blockDim.x) {
    float v = __bfloat162float(x[base + col]);
    sum += v * v;
  }
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[8];
  if ((threadIdx.x & 31) == 0)
    partial[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = threadIdx.x < blockDim.x / 32 ? partial[threadIdx.x] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (threadIdx.x == 0)
      partial[0] = rsqrtf(sum / width + eps);
  }
  __syncthreads();
  extern __shared__ __nv_bfloat16 normalized[];
  const float inv = partial[0];
  for (unsigned col = threadIdx.x; col < width; col += blockDim.x) {
    float value = __bfloat162float(x[base + col]) * inv;
    normalized[col] = __float2bfloat16_rn(value * scale[col]);
  }
  __syncthreads();
  const auto position = positions[token];
  CUDA_KERNEL_ASSERT(position >= 0 && position < table_rows);
  const unsigned half = width / 2;
  for (unsigned col = threadIdx.x; col < half; col += blockDim.x) {
    const auto a = normalized[col], b = normalized[col + half];
    const auto c = cosine[position * half + col], s = sine[position * half + col];
    out[row * width + col] = __hfma(a, c, __nv_bfloat16(-float(__nv_bfloat16(b * s))));
    out[row * width + col + half] = __hfma(b, c, __nv_bfloat16(a * s));
  }
}
}

std::pair<at::Tensor, at::Tensor> gemma3_qk_norm_rotary_cuda(const at::Tensor& q,
                                                             const at::Tensor& k,
                                                             const at::Tensor& qs,
                                                             const at::Tensor& ks,
                                                             const at::Tensor& cosine,
                                                             const at::Tensor& sine,
                                                             const at::Tensor& positions,
                                                             double eps) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && k.dim() == 3 &&
                  k.device() == q.device() && k.scalar_type() == q.scalar_type() &&
                  k.size(0) == q.size(0) && q.size(2) == k.size(2) && q.size(2) > 0 &&
                  q.size(2) <= 8192 && q.size(2) % 2 == 0 && q.size(1) > 0 && k.size(1) > 0 &&
                  q.stride(2) == 1 && k.stride(2) == 1 && q.stride(1) == q.size(2) &&
                  k.stride(1) == k.size(2),
              "Invalid Gemma3 packed Q/K norm layout");
  const auto width = q.size(2), rows = q.size(0) * (q.size(1) + k.size(1));
  TORCH_CHECK(q.size(0) > 0 && rows <= INT32_MAX, "Gemma3 Q/K norm row bounds");
  for (const auto& scale : {qs, ks})
    TORCH_CHECK(scale.device() == q.device() && scale.scalar_type() == at::kFloat &&
                    scale.is_contiguous() && scale.numel() == width,
                "Gemma3 Q/K norm requires contiguous FP32 scales");
  TORCH_CHECK(cosine.dim() == 2 && cosine.size(1) == width / 2 && cosine.sizes() == sine.sizes() &&
                  cosine.device() == q.device() && sine.device() == q.device() &&
                  cosine.scalar_type() == q.scalar_type() &&
                  sine.scalar_type() == q.scalar_type() && cosine.is_contiguous() &&
                  sine.is_contiguous() && positions.device() == q.device() &&
                  positions.scalar_type() == at::kLong && positions.is_contiguous() &&
                  positions.numel() == q.size(0),
              "Invalid Gemma3 rotary tables/positions");
  c10::cuda::CUDAGuard guard(q.device());
  auto qo = at::empty(q.sizes(), q.options()), ko = at::empty(k.sizes(), k.options());
  int threads = 32;
  while (threads < width && threads < 256)
    threads *= 2;
  gemma3_qk_norm_rotary<<<rows,
                          threads,
                          width * sizeof(__nv_bfloat16),
                          at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.const_data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k.const_data_ptr()),
      qs.const_data_ptr<float>(),
      ks.const_data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(cosine.const_data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(sine.const_data_ptr()),
      positions.const_data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16*>(qo.mutable_data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(ko.mutable_data_ptr()),
      width,
      q.size(1),
      k.size(1),
      q.stride(0),
      k.stride(0),
      q.size(0) * q.size(1),
      eps,
      cosine.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {qo, ko};
}

// SPDX-License-Identifier: MIT
// Gemma4 fuses the reference RMS normalization, its BF16-rounded result and
// the separately staged BF16 rotary products into one launch. Shared-KV layers
// run only the query range and keep their producer K/V unchanged.
namespace {
template <unsigned int GROUPS>
__device__ __forceinline__ float
gemma4_warp_norm_denominator_impl(const __nv_bfloat16* row, unsigned int width, float eps) {
  const auto lane = threadIdx.x & 31u;
  float local[GROUPS];
#pragma unroll
  for (unsigned int group = 0; group < GROUPS; ++group) {
    const auto col = lane + 32u * group;
    const auto v = col < width ? __bfloat162float(row[col]) : 0.f;
    local[group] = v * v;
  }
  if constexpr (GROUPS > 16) {
#pragma unroll
    for (unsigned int group = 0; group < 16; ++group)
      local[group] += local[group + 16];
  }
  if constexpr (GROUPS > 8) {
#pragma unroll
    for (unsigned int group = 0; group < 8; ++group)
      local[group] += local[group + 8];
  }
  if constexpr (GROUPS > 4) {
#pragma unroll
    for (unsigned int group = 0; group < 4; ++group)
      local[group] += local[group + 4];
  }
  if constexpr (GROUPS > 2) {
#pragma unroll
    for (unsigned int group = 0; group < 2; ++group)
      local[group] += local[group + 2];
  }
  if constexpr (GROUPS > 1)
    local[0] += local[1];
  float sum = local[0];
  for (unsigned int stride = 16; stride; stride >>= 1) {
    const auto other = __shfl_down_sync(0xffffffffu, sum, stride);
    if (lane < stride)
      sum += other;
  }
  float denominator = 0.f;
  if (lane == 0) {
    const auto mean = __fmul_rn(sum, static_cast<float>(1.0 / static_cast<double>(width)));
    denominator = sqrtf(__fadd_rn(mean, eps));
  }
  return __shfl_sync(0xffffffffu, denominator, 0);
}

__device__ __forceinline__ float
gemma4_warp_norm_denominator(const __nv_bfloat16* row, unsigned int width, float eps) {
  unsigned int logical = 32;
  while (logical < width)
    logical <<= 1;
  switch (logical >> 5) {
  case 1:
    return gemma4_warp_norm_denominator_impl<1>(row, width, eps);
  case 2:
    return gemma4_warp_norm_denominator_impl<2>(row, width, eps);
  case 4:
    return gemma4_warp_norm_denominator_impl<4>(row, width, eps);
  case 8:
    return gemma4_warp_norm_denominator_impl<8>(row, width, eps);
  case 16:
    return gemma4_warp_norm_denominator_impl<16>(row, width, eps);
  default:
    return gemma4_warp_norm_denominator_impl<32>(row, width, eps);
  }
}

__device__ __forceinline__ void gemma4_warp_norm_write(const __nv_bfloat16* x,
                                                       const float* scale,
                                                       __nv_bfloat16* out,
                                                       unsigned int width,
                                                       float denominator) {
  const auto lane = threadIdx.x & 31u;
  for (unsigned int col = lane; col < width; col += 32) {
    const auto normalized = __bfloat162float(x[col]) / denominator;
    out[col] = __float2bfloat16_rn(normalized * scale[col]);
  }
}

__device__ __forceinline__ void gemma4_warp_norm_rotary_row(const __nv_bfloat16* x,
                                                            const float* scale,
                                                            __nv_bfloat16* staged,
                                                            __nv_bfloat16* out,
                                                            unsigned int width,
                                                            unsigned int heads,
                                                            unsigned long long token_stride,
                                                            unsigned long long row,
                                                            float eps,
                                                            const __nv_bfloat16* cosine,
                                                            const __nv_bfloat16* sine,
                                                            const int64_t* positions,
                                                            int64_t table_rows) {
  // Eligibility guarantees the natural packed head stride (width); token_stride may retain
  // projection row padding.
  const auto base =
      static_cast<size_t>(row / heads) * token_stride + static_cast<size_t>(row % heads) * width;
  const auto denominator = gemma4_warp_norm_denominator(x + base, width, eps);
  gemma4_warp_norm_write(x + base, scale, staged, width, denominator);
  __syncwarp();
  const auto token = row / heads;
  CUDA_KERNEL_ASSERT(positions[token] >= 0 && positions[token] < table_rows);
  const auto half = width / 2;
  const auto frequency = positions[token] * half;
  const auto out_base = static_cast<size_t>(row) * width;
  const auto lane = threadIdx.x & 31u;
  for (unsigned int col = lane; col < half; col += 32)
    staged_rotary_pair(staged + col,
                       staged + col + half,
                       cosine + frequency + col,
                       sine + frequency + col,
                       out + out_base + col,
                       out + out_base + col + half);
}

__device__ __forceinline__ void gemma4_warp_norm_row(const __nv_bfloat16* x,
                                                     const float* scale,
                                                     __nv_bfloat16* out,
                                                     unsigned int width,
                                                     unsigned int heads,
                                                     unsigned long long token_stride,
                                                     unsigned long long row,
                                                     float eps) {
  const auto base =
      static_cast<size_t>(row / heads) * token_stride + static_cast<size_t>(row % heads) * width;
  const auto denominator = gemma4_warp_norm_denominator(x + base, width, eps);
  gemma4_warp_norm_write(
      x + base, scale, out + static_cast<size_t>(row) * width, width, denominator);
}

__global__ void gemma4_qkv_warp_norm_rotary(const __nv_bfloat16* q,
                                            const __nv_bfloat16* k,
                                            const __nv_bfloat16* v,
                                            const float* qs,
                                            const float* ks,
                                            const float* vs,
                                            const __nv_bfloat16* cosine,
                                            const __nv_bfloat16* sine,
                                            const int64_t* positions,
                                            __nv_bfloat16* qo,
                                            __nv_bfloat16* ko,
                                            __nv_bfloat16* vo,
                                            unsigned int width,
                                            unsigned int qheads,
                                            unsigned int kheads,
                                            unsigned int vheads,
                                            unsigned long long qstride,
                                            unsigned long long kstride,
                                            unsigned long long vstride,
                                            unsigned long long qrows,
                                            unsigned long long qkrows,
                                            unsigned long long rows,
                                            float eps,
                                            int64_t table_rows) {
  extern __shared__ __nv_bfloat16 staged[];
  const auto warp = threadIdx.x >> 5;
  const auto row = static_cast<unsigned long long>(blockIdx.x) * 4 + warp;
  if (row >= rows)
    return;
  auto* warp_staged = staged + static_cast<size_t>(warp) * width;
  if (row < qrows) {
    gemma4_warp_norm_rotary_row(q,
                                qs,
                                warp_staged,
                                qo,
                                width,
                                qheads,
                                qstride,
                                row,
                                eps,
                                cosine,
                                sine,
                                positions,
                                table_rows);
  } else if (row < qkrows) {
    gemma4_warp_norm_rotary_row(k,
                                ks,
                                warp_staged,
                                ko,
                                width,
                                kheads,
                                kstride,
                                row - qrows,
                                eps,
                                cosine,
                                sine,
                                positions,
                                table_rows);
  } else {
    gemma4_warp_norm_row(v, vs, vo, width, vheads, vstride, row - qkrows, eps);
  }
}

bool gemma4_scale_supported(const at::Tensor& x, const at::Tensor& scale) {
  return scale.defined() && scale.device() == x.device() && scale.scalar_type() == at::kFloat &&
         scale.is_contiguous() && scale.numel() == x.size(-1);
}

std::array<at::Tensor, 3> gemma4_norm_rotary_launch(const at::Tensor& q,
                                                    const at::Tensor& k,
                                                    const at::Tensor& v,
                                                    const at::Tensor& q_scale,
                                                    const at::Tensor& k_scale,
                                                    const at::Tensor& v_scale,
                                                    const at::Tensor& cosine,
                                                    const at::Tensor& sine,
                                                    const at::Tensor& positions,
                                                    double eps) {
  // The exported entry point validates the common operand/scale/table contract before calling
  // this private launcher. Only fused-kernel eligibility and the launch row bound remain here.
  if (q.scalar_type() != at::kBFloat16 || q.size(2) < 32 || q.size(2) > 1024)
    return {};
  const auto width = q.size(2);
  if (q.stride(1) != width || (k.defined() && (k.stride(1) != width || v.stride(1) != width)))
    return {};
  const bool has_kv = k.defined();
  const auto qrows = q.size(0) * q.size(1);
  const auto krows = has_kv ? k.size(0) * k.size(1) : 0;
  const auto vrows = has_kv ? v.size(0) * v.size(1) : 0;
  const auto qkrows = qrows + krows;
  const auto rows = qkrows + vrows;
  if (rows <= 0 || rows > INT32_MAX)
    return {};
  c10::cuda::CUDAGuard guard(q.device());
  auto qo = at::empty(q.sizes(), q.options());
  at::Tensor ko, vo;
  if (has_kv) {
    ko = at::empty(k.sizes(), k.options());
    vo = at::empty(v.sizes(), v.options());
  }
  const auto blocks = (rows + 3) / 4;
  const auto staged_bytes = static_cast<size_t>(4 * width) * sizeof(__nv_bfloat16);
  gemma4_qkv_warp_norm_rotary<<<blocks, 128, staged_bytes, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.const_data_ptr()),
      has_kv ? reinterpret_cast<const __nv_bfloat16*>(k.const_data_ptr()) : nullptr,
      has_kv ? reinterpret_cast<const __nv_bfloat16*>(v.const_data_ptr()) : nullptr,
      q_scale.const_data_ptr<float>(),
      has_kv ? k_scale.const_data_ptr<float>() : nullptr,
      has_kv ? v_scale.const_data_ptr<float>() : nullptr,
      reinterpret_cast<const __nv_bfloat16*>(cosine.const_data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(sine.const_data_ptr()),
      positions.const_data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16*>(qo.mutable_data_ptr()),
      has_kv ? reinterpret_cast<__nv_bfloat16*>(ko.mutable_data_ptr()) : nullptr,
      has_kv ? reinterpret_cast<__nv_bfloat16*>(vo.mutable_data_ptr()) : nullptr,
      width,
      q.size(1),
      has_kv ? k.size(1) : 0,
      has_kv ? v.size(1) : 0,
      q.stride(0),
      has_kv ? k.stride(0) : 0,
      has_kv ? v.stride(0) : 0,
      qrows,
      qkrows,
      rows,
      eps,
      cosine.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {qo, ko, vo};
}

// Validate the common Gemma4 attention-transform contract. The warp kernel only
// handles packed BF16 widths up to 1024; every other valid dtype/layout falls
// back to the established norm and rotary operators below.
bool gemma4_transform_supported(const at::Tensor& q,
                                const at::Tensor& k,
                                const at::Tensor& v,
                                const at::Tensor& q_scale,
                                const at::Tensor& k_scale,
                                const at::Tensor& v_scale,
                                const at::Tensor& cosine,
                                const at::Tensor& sine,
                                const at::Tensor& positions) {
  if (!q.defined() || !q.is_cuda() ||
      (q.scalar_type() != at::kBFloat16 && q.scalar_type() != at::kHalf) || q.dim() != 3 ||
      q.stride(2) != 1 || q.size(0) <= 0 || q.size(1) <= 0 || q.size(2) <= 0 ||
      q.size(2) % 2 != 0 || k.defined() != v.defined())
    return false;
  const auto width = q.size(2);
  const bool has_kv = k.defined();
  if (!gemma4_scale_supported(q, q_scale) || !cosine.defined() || !sine.defined() ||
      !positions.defined())
    return false;
  if (has_kv &&
      (!k.is_cuda() || !v.is_cuda() || k.device() != q.device() || v.device() != q.device() ||
       k.scalar_type() != q.scalar_type() || v.scalar_type() != q.scalar_type() || k.dim() != 3 ||
       v.dim() != 3 || k.size(0) != q.size(0) || v.size(0) != q.size(0) || k.size(1) <= 0 ||
       v.size(1) <= 0 || k.size(2) != width || v.size(2) != width || k.stride(2) != 1 ||
       v.stride(2) != 1 || !gemma4_scale_supported(k, k_scale) ||
       !gemma4_scale_supported(v, v_scale)))
    return false;
  return cosine.dim() == 2 && sine.dim() == 2 && cosine.size(1) == width / 2 &&
         cosine.sizes() == sine.sizes() && cosine.device() == q.device() &&
         sine.device() == q.device() && cosine.scalar_type() == q.scalar_type() &&
         sine.scalar_type() == q.scalar_type() && cosine.is_contiguous() && sine.is_contiguous() &&
         positions.dim() == 1 && positions.device() == q.device() &&
         positions.scalar_type() == at::kLong && positions.is_contiguous() &&
         positions.numel() == q.size(0) && cosine.size(0) > 0;
}

// Reproduce the established Gemma4 reference norm. Widths above 8192 use the
// original Model.norm ATen Float32 square/mean, sqrt/divide and learned-scale
// stages before rounding back to the activation dtype. Head strides other than
// the natural width are materialized for the norm kernel's row layout.
at::Tensor gemma4_composed_norm(const at::Tensor& x, const at::Tensor& scale, double eps) {
  if (x.size(-1) <= 8192) {
    const auto source = x.stride(1) == x.size(-1) ? x : x.contiguous();
    return gemma_norm_cuda(source, scale, eps, true);
  }
  auto f = x.to(at::kFloat);
  const auto variance = f.square().mean(-1, true) + eps;
  f = f / at::sqrt(variance);
  return (f * scale).to(x.scalar_type());
}

std::array<at::Tensor, 3> gemma4_composed_norm_rotary(const at::Tensor& q,
                                                      const at::Tensor& k,
                                                      const at::Tensor& v,
                                                      const at::Tensor& q_scale,
                                                      const at::Tensor& k_scale,
                                                      const at::Tensor& v_scale,
                                                      const at::Tensor& cosine,
                                                      const at::Tensor& sine,
                                                      const at::Tensor& positions,
                                                      double eps) {
  auto qo = gemma_rotary_cuda(gemma4_composed_norm(q, q_scale, eps), cosine, sine, positions);
  if (!k.defined())
    return {std::move(qo), at::Tensor(), at::Tensor()};
  // Normalize both branches before any consumer can observe a shared K/V input.
  auto kn = gemma4_composed_norm(k, k_scale, eps);
  auto vn = gemma4_composed_norm(v, v_scale, eps);
  auto ko = gemma_rotary_cuda(kn, cosine, sine, positions);
  return {std::move(qo), std::move(ko), std::move(vn)};
}
}

std::array<at::Tensor, 3> gemma4_qkv_norm_rotary_cuda(const at::Tensor& q,
                                                      const at::Tensor& k,
                                                      const at::Tensor& v,
                                                      const at::Tensor& q_scale,
                                                      const at::Tensor& k_scale,
                                                      const at::Tensor& v_scale,
                                                      const at::Tensor& cosine,
                                                      const at::Tensor& sine,
                                                      const at::Tensor& positions,
                                                      double eps) {
  if (!gemma4_transform_supported(q, k, v, q_scale, k_scale, v_scale, cosine, sine, positions))
    return {};
  auto fused =
      gemma4_norm_rotary_launch(q, k, v, q_scale, k_scale, v_scale, cosine, sine, positions, eps);
  if (fused[0].defined())
    return fused;
  return gemma4_composed_norm_rotary(
      q, k, v, q_scale, k_scale, v_scale, cosine, sine, positions, eps);
}

at::Tensor gemma4_q_norm_rotary_cuda(const at::Tensor& q,
                                     const at::Tensor& q_scale,
                                     const at::Tensor& cosine,
                                     const at::Tensor& sine,
                                     const at::Tensor& positions,
                                     double eps) {
  const at::Tensor none;
  return gemma4_qkv_norm_rotary_cuda(
      q, none, none, q_scale, none, none, cosine, sine, positions, eps)[0];
}

// SPDX-License-Identifier: MIT
// Adapted from the unchanged included Candle gemma_rms_norm_bf16 kernel.
// Preserve its legacy Float reduction/rsqrt and BF16-rounded norm result,
// then perform the original BF16 residual addition in this same launch.
namespace {
extern "C" __global__ void gemma3_legacy_residual_norm_bf16(const __nv_bfloat16* x,
                                                            const float* scale,
                                                            const __nv_bfloat16* residual,
                                                            __nv_bfloat16* out,
                                                            unsigned int width,
                                                            unsigned int heads,
                                                            unsigned long long token_stride,
                                                            float eps) {
  const size_t base = static_cast<size_t>(blockIdx.x / heads) * token_stride +
                      static_cast<size_t>(blockIdx.x % heads) * width;
  const size_t out_base = static_cast<size_t>(blockIdx.x) * width;
  float sum = 0.f;
  for (unsigned int col = threadIdx.x; col < width; col += blockDim.x) {
    float v = __bfloat162float(x[base + col]);
    sum += v * v;
  }
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ float partial[8];
  if ((threadIdx.x & 31) == 0)
    partial[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = threadIdx.x < blockDim.x / 32 ? partial[threadIdx.x] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (threadIdx.x == 0)
      partial[0] = rsqrtf(sum / width + eps);
  }
  __syncthreads();
  float inv = partial[0];
  for (unsigned int col = threadIdx.x; col < width; col += blockDim.x) {
    float normalized = __bfloat162float(x[base + col]) * inv;
    const auto rounded = __float2bfloat16_rn(normalized * scale[col]);
    out[out_base + col] = __hadd(residual[out_base + col], rounded);
  }
}

}

at::Tensor gemma3_legacy_residual_norm_cuda(const at::Tensor& residual,
                                            const at::Tensor& x,
                                            const at::Tensor& scale,
                                            double epsilon) {
  if (!x.is_cuda() || residual.device() != x.device() || scale.device() != x.device() ||
      x.scalar_type() != at::kBFloat16 || residual.scalar_type() != at::kBFloat16 ||
      scale.scalar_type() != at::kFloat || x.dim() != 2 || x.size(1) != 768 ||
      residual.sizes() != x.sizes() || !x.is_contiguous() || !residual.is_contiguous() ||
      !scale.is_contiguous() || scale.numel() != 768 || x.size(0) <= 0 || x.size(0) > INT32_MAX)
    return {};
  c10::cuda::CUDAGuard guard(x.device());
  auto output = at::empty(x.sizes(), x.options());
  gemma3_legacy_residual_norm_bf16<<<x.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
      scale.const_data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(residual.const_data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.mutable_data_ptr()),
      768,
      1,
      x.stride(0),
      epsilon);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

// SPDX-License-Identifier: MIT
// Adapted from the included Candle gemma_rms_norm_bf16 reduction and the
// legacy residual wrapper above. Retain both BF16 intermediate casts and
// the BF16 residual sum before reducing the following normalization.
namespace {
__device__ __forceinline__ float
gemma3_legacy_inverse(float sum, unsigned width, float epsilon, float* partial) {
  for (int offset = 16; offset; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  if ((threadIdx.x & 31) == 0)
    partial[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = threadIdx.x < blockDim.x / 32 ? partial[threadIdx.x] : 0.f;
    for (int offset = 16; offset; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (threadIdx.x == 0)
      partial[0] = rsqrtf(sum / width + epsilon);
  }
  __syncthreads();
  return partial[0];
}

__global__ void gemma3_residual_prenorm(const __nv_bfloat16* x,
                                        const __nv_bfloat16* residual,
                                        const float* post_scale,
                                        const float* pre_scale,
                                        __nv_bfloat16* states,
                                        __nv_bfloat16* normalized,
                                        unsigned width,
                                        unsigned long long xstride,
                                        unsigned long long rstride,
                                        float epsilon) {
  const auto base = static_cast<unsigned long long>(blockIdx.x) * xstride;
  const auto residual_base = static_cast<unsigned long long>(blockIdx.x) * rstride;
  const auto out_base = static_cast<unsigned long long>(blockIdx.x) * width;
  __shared__ float partial[8];
  __shared__ __nv_bfloat16 rounded_states[768];
  float sum = 0.f;
  for (unsigned col = threadIdx.x; col < width; col += blockDim.x) {
    float v = __bfloat162float(x[base + col]);
    sum += v * v;
  }
  const float inverse = gemma3_legacy_inverse(sum, width, epsilon, partial);
  for (unsigned col = threadIdx.x; col < width; col += blockDim.x) {
    float value = __bfloat162float(x[base + col]) * inverse;
    const auto rounded = __float2bfloat16_rn(value * post_scale[col]);
    const auto state = __hadd(residual[residual_base + col], rounded);
    rounded_states[col] = state;
    states[out_base + col] = state;
  }
  __syncthreads();
  sum = 0.f;
  for (unsigned col = threadIdx.x; col < width; col += blockDim.x) {
    float v = __bfloat162float(rounded_states[col]);
    sum += v * v;
  }
  const float next_inverse = gemma3_legacy_inverse(sum, width, epsilon, partial);
  for (unsigned col = threadIdx.x; col < width; col += blockDim.x) {
    float value = __bfloat162float(rounded_states[col]) * next_inverse;
    normalized[out_base + col] = __float2bfloat16_rn(value * pre_scale[col]);
  }
}
}

std::pair<at::Tensor, at::Tensor> gemma3_residual_prenorm_cuda(const at::Tensor& residual,
                                                               const at::Tensor& x,
                                                               const at::Tensor& post_scale,
                                                               const at::Tensor& pre_scale,
                                                               double epsilon) {
  if (!x.is_cuda() || residual.device() != x.device() || x.scalar_type() != at::kBFloat16 ||
      residual.scalar_type() != at::kBFloat16 || x.dim() != 2 || x.size(1) != 768 ||
      residual.sizes() != x.sizes() || x.stride(1) != 1 || residual.stride(1) != 1 ||
      x.stride(0) < 768 || residual.stride(0) < 768 || x.size(0) <= 0 || x.size(0) > INT32_MAX)
    return {};
  for (const auto& scale : {post_scale, pre_scale})
    if (scale.device() != x.device() || scale.scalar_type() != at::kFloat ||
        !scale.is_contiguous() || scale.numel() != 768)
      return {};
  c10::cuda::CUDAGuard guard(x.device());
  auto states = at::empty(x.sizes(), x.options()), normalized = at::empty(x.sizes(), x.options());
  gemma3_residual_prenorm<<<x.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(residual.const_data_ptr()),
      post_scale.const_data_ptr<float>(),
      pre_scale.const_data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(states.mutable_data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(normalized.mutable_data_ptr()),
      768,
      x.stride(0),
      residual.stride(0),
      epsilon);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {states, normalized};
}

// Adapted from Candle rmsnorm_f32_math, fast_sum, upowf and scatter_add at revision
// 036f39e44015e78ba18d716d73dfdc2e78730c44. Their complete MIT notice:
// Permission is hereby granted, free of charge, to any
// person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the
// Software without restriction, including without
// limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of
// the Software, and to permit persons to whom the Software
// is furnished to do so, subject to the following
// conditions:
//
// The above copyright notice and this permission notice
// shall be included in all copies or substantial portions
// of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
// ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
// TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
// PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
// SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
// OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
// IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.
// The spatial gather visits each real pooling bin in the original sequential
// row-major scatter order, without synthetic image patches or token padding.
__global__ void exact_vision_norm(
    const __nv_bfloat16* x, const float* alpha, __nv_bfloat16* out, int width, float eps) {
  int row = blockIdx.x, tid = threadIdx.x;
  __shared__ float sums[1024];
  float sum = 0;
  for (int col = tid; col < width; col += blockDim.x) {
    float v = float(x[row * width + col]);
    sum = __fadd_rn(sum, __fmul_rn(v, v));
  }
  sums[tid] = sum;
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride)
      sums[tid] = __fadd_rn(sums[tid], sums[tid + stride]);
  }
  __syncthreads();
  float variance = __fadd_rn(__fmul_rn(sums[0], float(1. / double(width))), eps);
  float denominator = __fsqrt_rn(variance);
  for (int col = tid; col < width; col += blockDim.x) {
    float normalized = __fdiv_rn(float(x[row * width + col]), denominator);
    out[row * width + col] = __float2bfloat16_rn(__fmul_rn(normalized, alpha[col]));
  }
}

at::Tensor gemma_vision_norm_cuda(const at::Tensor& x, const at::Tensor& scale, double eps) {
  c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && scale.scalar_type() == at::kFloat &&
                  x.is_contiguous() && scale.is_contiguous() && scale.device() == x.device() &&
                  x.dim() >= 2 && x.dim() <= 3 && x.size(-1) > 0 && x.size(-1) <= 8192 &&
                  scale.numel() == x.size(-1) && x.numel() > 0 && x.numel() <= INT32_MAX,
              "Invalid packed Gemma vision FP32 norm geometry");
  auto out = at::empty_like(x);
  int w = x.size(-1), threads = 1;
  while (threads < w && threads < 1024)
    threads *= 2;
  exact_vision_norm<<<x.numel() / w, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
      scale.const_data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
      w,
      eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Audio uses runtime powf(-.5), unlike the vision sqrt/divide normalization.
// Keep the exponent a launch argument to preserve the unfused powf contract.
__global__ void exact_audio_norm(const __nv_bfloat16* x,
                                 const float* alpha,
                                 __nv_bfloat16* out,
                                 int width,
                                 float eps,
                                 float exponent) {
  int row = blockIdx.x, tid = threadIdx.x;
  __shared__ float sums[1024];
  float sum = 0;
  for (int col = tid; col < width; col += blockDim.x) {
    float v = float(x[row * width + col]);
    sum = __fadd_rn(sum, __fmul_rn(v, v));
  }
  sums[tid] = sum;
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride)
      sums[tid] = __fadd_rn(sums[tid], sums[tid + stride]);
  }
  __syncthreads();
  float variance = __fadd_rn(__fmul_rn(sums[0], float(1. / double(width))), eps);
  float inverse = powf(variance, exponent);
  for (int col = tid; col < width; col += blockDim.x) {
    float normalized = __fmul_rn(float(x[row * width + col]), inverse);
    out[row * width + col] = __float2bfloat16_rn(__fmul_rn(normalized, alpha[col]));
  }
}

at::Tensor gemma_audio_norm_cuda(const at::Tensor& x, const at::Tensor& scale, double eps) {
  c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && scale.scalar_type() == at::kFloat &&
                  x.is_contiguous() && scale.is_contiguous() && scale.device() == x.device() &&
                  x.dim() >= 2 && x.dim() <= 3 && x.size(-1) > 0 && x.size(-1) <= 8192 &&
                  scale.numel() == x.size(-1) && x.numel() > 0 && x.numel() <= INT32_MAX,
              "Invalid packed Gemma audio FP32 norm geometry");
  auto out = at::empty_like(x);
  int w = x.size(-1), threads = 1;
  while (threads < w && threads < 1024)
    threads *= 2;
  exact_audio_norm<<<x.numel() / w, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
      scale.const_data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
      w,
      eps,
      -.5f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

__global__ void exact_vision_pool(const __nv_bfloat16* x,
                                  float* out,
                                  int height,
                                  int width,
                                  int hidden,
                                  int kernel,
                                  float inv,
                                  float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int bins = (height / kernel) * (width / kernel);
  if (i >= bins * hidden)
    return;
  int bin = i / hidden, column = i % hidden, by = bin / (width / kernel),
      bx = bin % (width / kernel);
  float sum = 0;
  for (int y = 0; y < kernel; ++y)
    for (int xcol = 0; xcol < kernel; ++xcol) {
      int patch = (by * kernel + y) * width + bx * kernel + xcol;
      sum = __fadd_rn(sum, __fmul_rn(float(x[patch * hidden + column]), inv));
    }
  float rounded = float(__float2bfloat16_rn(sum));
  out[i] = __fmul_rn(rounded, scale);
}

at::Tensor
gemma_vision_pool_cuda(const at::Tensor& x, int64_t height, int64_t width, int64_t kernel) {
  c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2 && height > 0 &&
                  width > 0 && kernel > 0 && height <= INT32_MAX / width &&
                  height * width == x.size(0) && height % kernel == 0 && width % kernel == 0 &&
                  x.size(1) > 0 && x.numel() <= INT32_MAX,
              "Invalid packed Gemma vision spatial pool geometry");
  auto out =
      at::empty({height * width / (kernel * kernel), x.size(1)}, x.options().dtype(at::kFloat));
  exact_vision_pool<<<(out.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()),
      out.mutable_data_ptr<float>(),
      height,
      width,
      x.size(1),
      kernel,
      float(1. / double(kernel * kernel)),
      float(sqrt(double(x.size(1)))));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// SPDX-License-Identifier: MIT
// Adapted from Candle qwen35_gdn_recurrent above; snapshot the complete prefix state.
template <int Lanes> __device__ float gdn_sum(float (&partial)[32 / Lanes]) {
  // Reconstruct the original 32-lane reduction before subgroup shuffles.
#pragma unroll
  for (int d = 16 / Lanes; d; d >>= 1) {
#pragma unroll
    for (int j = 0; j < d; ++j)
      partial[j] += partial[j + d];
  }
  float sum = partial[0];
  for (int d = Lanes / 2; d; d >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, d, Lanes);
  return __shfl_sync(0xffffffff, sum, 0, Lanes);
}

template <int Lanes>
__global__ void qwen35_gdn_cached(const __nv_bfloat16* qkv,
                                  const float* qk,
                                  const float* decay_beta,
                                  const uint32_t* cu,
                                  __nv_bfloat16* out,
                                  int kh,
                                  int vh,
                                  const float* initial,
                                  float* final_state,
                                  const int64_t* sources) {
  constexpr int columns = 512 / Lanes, entries = 128 / Lanes, partials = 32 / Lanes;
  const int seq = blockIdx.x, head = blockIdx.y, col = blockIdx.z * columns + threadIdx.x / Lanes,
            lane = threadIdx.x % Lanes;
  const int qhead = head / (vh / kh), channels = (2 * kh + vh) * 128;
  // Split accumulators preserve the original 32-lane tree.
  float state[entries] = {};
  const auto source = initial ? sources[seq] : seq;
  if (initial)
    for (int i = 0; i < entries; ++i)
      state[i] = initial[((source * vh + head) * 128 + lane + i * Lanes) * 128 + col];
  constexpr int tile = 32;
  __shared__ __align__(16) float queries_keys[tile][256];
  __shared__ float gates[tile][2];
  __shared__ __align__(8) __nv_bfloat16 values[tile][columns], outputs[tile][columns];
  const uint32_t begin = cu[seq], end = cu[seq + 1];
  for (uint32_t start = begin; start < end; start += tile) {
    const int count = min(uint32_t(tile), end - start);
    __syncthreads();
    // Cooperatively stage each head once for all state columns.
    for (int i = threadIdx.x; i < count * 64; i += blockDim.x)
      reinterpret_cast<float4*>(queries_keys[i / 64])[i % 64] = reinterpret_cast<const float4*>(
          qk + (uint64_t(start + i / 64) * kh + qhead) * 256)[i % 64];
    for (int i = threadIdx.x; i < count * 2; i += blockDim.x)
      gates[i / 2][i % 2] = decay_beta[uint64_t(start + i / 2) * 2 * vh + head + (i % 2) * vh];
    for (int i = threadIdx.x; i < count * (columns / 4); i += blockDim.x) {
      const int row = i / (columns / 4), pack = i % (columns / 4);
      reinterpret_cast<ConvValues*>(values[row])[pack] = reinterpret_cast<const ConvValues*>(
          qkv + uint64_t(start + row) * channels + 2 * kh * 128 + head * 128 +
          blockIdx.z * columns)[pack];
    }
    __syncthreads();
#pragma unroll 2
    for (int row = 0; row < count; ++row) {
      float decay = gates[row][0], beta = gates[row][1];
      float q[entries], k[entries], memory[partials] = {};
#pragma unroll
      for (int i = 0; i < entries; ++i) {
        q[i] = queries_keys[row][lane + i * Lanes];
        k[i] = queries_keys[row][128 + lane + i * Lanes];
        state[i] *= decay;
        memory[i % partials] += state[i] * k[i];
      }
      const float remembered = gdn_sum<Lanes>(memory);
      float delta = (__bfloat162float(values[row][threadIdx.x / Lanes]) - remembered) * beta,
            sum[partials] = {};
#pragma unroll
      for (int i = 0; i < entries; ++i) {
        state[i] += k[i] * delta;
        sum[i % partials] += state[i] * q[i];
      }
      const float value = gdn_sum<Lanes>(sum);
      if (lane == 0)
        outputs[row][threadIdx.x / Lanes] = __float2bfloat16_rn(value);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < count * (columns / 4); i += blockDim.x) {
      const int row = i / (columns / 4), pack = i % (columns / 4);
      reinterpret_cast<ConvValues*>(out + (uint64_t(start + row) * vh + head) * 128 +
                                    blockIdx.z * columns)[pack] =
          reinterpret_cast<const ConvValues*>(outputs[row])[pack];
    }
  }
  if (final_state)
    for (int i = 0; i < entries; ++i)
      final_state[((int64_t(seq) * vh + head) * 128 + lane + i * Lanes) * 128 + col] = state[i];
}

namespace {
template <class T>
__global__ void pack_gdn_inputs(const T* values,
                                const float* qk,
                                const float* gates,
                                T* q,
                                T* k,
                                T* v,
                                float* alpha,
                                float* beta,
                                int kh,
                                int vh,
                                int64_t value_stride,
                                int64_t qk_stride,
                                int64_t gate_stride) {
  const int64_t row = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col < kh * 128) {
    const auto source = (row * kh + col / 128) * qk_stride + col % 128;
    q[row * kh * 128 + col] = T(qk[source]);
    k[row * kh * 128 + col] = T(qk[source + 128]);
  }
  if (col < vh * 128)
    v[row * vh * 128 + col] = values[row * value_stride + 2 * kh * 128 + col];
  if (col < vh) {
    alpha[row * vh + col] = gates[row * gate_stride + col];
    beta[row * vh + col] = gates[row * gate_stride + vh + col];
  }
}

// SPDX-License-Identifier: MIT
// Adapted from the included Candle qwen35_gdn_prepare/native pack and the
// existing packed convolution; their notices are retained above. Fresh provider
// prefixes compute the same four-value convolution vectors as the native route,
// then the prepare reduction and provider packing in one launch.
//
// Reduction mapping: lane L owns dimensions 4L..4L+3. Width-8 shuffles at
// offsets 4,2,1 are the original 32-lane offsets 16,8,4; combining components
// (0+2)+(1+3) is the original offset 2 then 1. Lanes 0/8/16/24 hold the four
// original warp partials and are added left to right. Cached suffixes read the
// same immutable history rows as packed_conv_vector<true>.
template <bool Cached = false>
__global__ void prepare_pack_gdn_inputs(const __nv_bfloat16* qkv,
                                        const __nv_bfloat16* conv,
                                        const uint32_t* cumulative,
                                        const __nv_bfloat16* ab,
                                        const float* alog,
                                        const float* dt,
                                        __nv_bfloat16* q,
                                        __nv_bfloat16* k,
                                        __nv_bfloat16* v,
                                        float* alpha,
                                        float* beta,
                                        int kh,
                                        int vh,
                                        int kernel,
                                        int sequences,
                                        int tokens,
                                        int64_t qkv_stride,
                                        int64_t ab_stride,
                                        const int64_t* sources = nullptr,
                                        const __nv_bfloat16* history = nullptr,
                                        const int32_t* history_cu = nullptr) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= tokens * kh)
    return;
  const int head = row % kh, t = row / kh, lane = threadIdx.x % 32;
  const int column = lane * 4, ratio = vh / kh;
  int lo = 0, hi = sequences;
  while (lo + 1 < hi) {
    const int middle = (lo + hi) / 2;
    if (cumulative[middle] <= uint32_t(t))
      lo = middle;
    else
      hi = middle;
  }
  const uint32_t begin = cumulative[lo];
  int history_end = 0, previous = 0;
  if constexpr (Cached) {
    history_end = history_cu[sources[lo] + 1];
    previous = history_end - history_cu[sources[lo]];
  }
  const auto qv = conv_vector<Cached>(qkv,
                                      conv,
                                      head * 128 + column,
                                      t,
                                      kernel,
                                      begin,
                                      qkv_stride,
                                      history_end,
                                      previous,
                                      history,
                                      (2 * kh + vh) * 128);
  const auto kv = conv_vector<Cached>(qkv,
                                      conv,
                                      kh * 128 + head * 128 + column,
                                      t,
                                      kernel,
                                      begin,
                                      qkv_stride,
                                      history_end,
                                      previous,
                                      history,
                                      (2 * kh + vh) * 128);
  float qf[4], kf[4], qsum[4], ksum[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qf[i] = __bfloat162float(qv.values[i]);
    kf[i] = __bfloat162float(kv.values[i]);
    qsum[i] = qf[i] * qf[i];
    ksum[i] = kf[i] * kf[i];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qsum[i] += __shfl_down_sync(0xffffffff, qsum[i], 4, 8);
    qsum[i] += __shfl_down_sync(0xffffffff, qsum[i], 2, 8);
    qsum[i] += __shfl_down_sync(0xffffffff, qsum[i], 1, 8);
    ksum[i] += __shfl_down_sync(0xffffffff, ksum[i], 4, 8);
    ksum[i] += __shfl_down_sync(0xffffffff, ksum[i], 2, 8);
    ksum[i] += __shfl_down_sync(0xffffffff, ksum[i], 1, 8);
  }
  const float qpart = (qsum[0] + qsum[2]) + (qsum[1] + qsum[3]);
  const float kpart = (ksum[0] + ksum[2]) + (ksum[1] + ksum[3]);
  const float qtotal = ((__shfl_sync(0xffffffff, qpart, 0) + __shfl_sync(0xffffffff, qpart, 8)) +
                        __shfl_sync(0xffffffff, qpart, 16)) +
                       __shfl_sync(0xffffffff, qpart, 24);
  const float ktotal = ((__shfl_sync(0xffffffff, kpart, 0) + __shfl_sync(0xffffffff, kpart, 8)) +
                        __shfl_sync(0xffffffff, kpart, 16)) +
                       __shfl_sync(0xffffffff, kpart, 24);
  ConvValues qout, kout;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qout.values[i] = __nv_bfloat16(qf[i] * rsqrtf(qtotal + 1e-6f) * rsqrtf(128.f));
    kout.values[i] = __nv_bfloat16(kf[i] * rsqrtf(ktotal + 1e-6f));
  }
  *reinterpret_cast<ConvValues*>(q + int64_t(row) * 128 + column) = qout;
  *reinterpret_cast<ConvValues*>(k + int64_t(row) * 128 + column) = kout;
  if (head == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int gate = column + i;
      if (gate < vh) {
        const float a = __bfloat162float(ab[uint64_t(t) * ab_stride + gate]) + dt[gate];
        const float softplus = a > 20.f ? a : log1pf(expf(a));
        const float b = __bfloat162float(ab[uint64_t(t) * ab_stride + vh + gate]);
        alpha[uint64_t(t) * vh + gate] = expf(-expf(alog[gate]) * softplus);
        beta[uint64_t(t) * vh + gate] =
            __bfloat162float(__float2bfloat16_rn(1.f / (1.f + expf(-b))));
      }
    }
  }
  for (int r = 0; r < ratio; ++r) {
    const int value_head = head * ratio + r;
    *reinterpret_cast<ConvValues*>(v + int64_t(t) * vh * 128 + value_head * 128 + column) =
        conv_vector<Cached>(qkv,
                            conv,
                            2 * kh * 128 + value_head * 128 + column,
                            t,
                            kernel,
                            begin,
                            qkv_stride,
                            history_end,
                            previous,
                            history,
                            (2 * kh + vh) * 128);
  }
}
}

at::Tensor qwen35_conv_cuda(const at::Tensor& qkv,
                            const at::Tensor& conv,
                            const at::Tensor& cumulative,
                            int64_t sequences,
                            const at::Tensor& sources,
                            const at::Tensor& history,
                            const at::Tensor& history_cumulative) {
  TORCH_CHECK(qkv.is_cuda() && qkv.dim() == 2 && qkv.stride(1) == 1 &&
                  qkv.scalar_type() == at::kBFloat16 &&
                  (qkv.size(0) <= 1 || qkv.stride(0) >= qkv.size(1)) && qkv.stride(0) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(qkv.const_data_ptr()) % 8 == 0,
              "Invalid GDN convolution geometry");
  const auto tokens = qkv.size(0), channels = qkv.size(1);
  TORCH_CHECK(tokens <= INT32_MAX && channels > 0 && channels % 4 == 0 && conv.is_cuda() &&
                  conv.device() == qkv.device() && conv.scalar_type() == at::kBFloat16 &&
                  conv.is_contiguous() && conv.dim() == 2 && conv.size(0) == channels &&
                  conv.size(1) > 0 && conv.size(1) <= 16 && cumulative.is_cuda() &&
                  cumulative.device() == qkv.device() && cumulative.scalar_type() == at::kInt &&
                  cumulative.is_contiguous() && cumulative.dim() == 1 && cumulative.numel() > 1 &&
                  sequences == cumulative.numel() - 1,
              "Invalid GDN convolution operands");
  const bool cached = history.defined();
  TORCH_CHECK(!cached ||
                  (sources.defined() && history_cumulative.defined() &&
                   history.device() == qkv.device() && history.scalar_type() == at::kBFloat16 &&
                   history.is_contiguous() && history.dim() == 2 && history.size(1) == channels &&
                   history_cumulative.device() == qkv.device() &&
                   history_cumulative.scalar_type() == at::kInt &&
                   history_cumulative.is_contiguous() && history_cumulative.dim() == 1 &&
                   history_cumulative.numel() > 1 && sources.device() == qkv.device() &&
                   sources.scalar_type() == at::kLong && sources.is_contiguous() &&
                   sources.dim() == 1 && sources.numel() == sequences),
              "Invalid cached GDN convolution history");
  c10::cuda::CUDAGuard guard(qkv.device());
  auto output = at::empty({tokens, channels}, qkv.options());
  if (tokens) {
    if (cached)
      packed_conv_vector<true>
          <<<dim3(tokens, (channels / 4 + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(qkv.const_data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(conv.const_data_ptr()),
              reinterpret_cast<const uint32_t*>(cumulative.const_data_ptr<int32_t>()),
              reinterpret_cast<__nv_bfloat16*>(output.mutable_data_ptr()),
              channels,
              int(conv.size(1)),
              int(sequences),
              qkv.stride(0),
              sources.const_data_ptr<int64_t>(),
              reinterpret_cast<const __nv_bfloat16*>(history.const_data_ptr()),
              history_cumulative.const_data_ptr<int32_t>());
    else
      packed_conv_vector<<<dim3(tokens, (channels / 4 + 255) / 256),
                           256,
                           0,
                           at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(qkv.const_data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(conv.const_data_ptr()),
          reinterpret_cast<const uint32_t*>(cumulative.const_data_ptr<int32_t>()),
          reinterpret_cast<__nv_bfloat16*>(output.mutable_data_ptr()),
          channels,
          int(conv.size(1)),
          int(sequences),
          qkv.stride(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return output;
}

std::pair<at::Tensor, at::Tensor> qwen35_gdn_prepare_cuda(const at::Tensor& qkv,
                                                          const at::Tensor& ab,
                                                          const at::Tensor& a_log,
                                                          const at::Tensor& dt_bias,
                                                          int64_t kh,
                                                          int64_t vh) {
  TORCH_CHECK(qkv.is_cuda() && qkv.dim() == 2 && qkv.stride(1) == 1 &&
                  qkv.scalar_type() == at::kBFloat16 && kh > 0 && vh > 0 && vh <= 128 &&
                  vh % kh == 0,
              "Invalid GDN preparation geometry");
  const auto tokens = qkv.size(0);
  TORCH_CHECK(tokens <= INT32_MAX && qkv.size(1) == (2 * kh + vh) * 128 && qkv.is_contiguous() &&
                  ab.device() == qkv.device() && ab.scalar_type() == at::kBFloat16 &&
                  ab.sizes() == at::IntArrayRef({tokens, 2 * vh}) && ab.stride(1) == 1 &&
                  ab.is_contiguous() && a_log.device() == qkv.device() &&
                  a_log.scalar_type() == at::kFloat && a_log.numel() == vh &&
                  a_log.is_contiguous() && dt_bias.device() == qkv.device() &&
                  dt_bias.scalar_type() == at::kFloat && dt_bias.numel() == vh &&
                  dt_bias.is_contiguous(),
              "Invalid GDN preparation operands");
  c10::cuda::CUDAGuard guard(qkv.device());
  auto qk = at::empty({tokens * kh, 256}, qkv.options().dtype(at::kFloat));
  auto decay = at::empty({tokens, 2 * vh}, qkv.options().dtype(at::kFloat));
  if (tokens)
    qwen35_gdn_prepare<<<tokens * kh, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.const_data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(ab.const_data_ptr()),
        a_log.const_data_ptr<float>(),
        dt_bias.const_data_ptr<float>(),
        qk.mutable_data_ptr<float>(),
        decay.mutable_data_ptr<float>(),
        tokens,
        kh,
        vh);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {qk, decay};
}

std::array<at::Tensor, 5> qwen35_gdn_prepare_pack_cuda(const at::Tensor& qkv,
                                                       const at::Tensor& conv,
                                                       const at::Tensor& cumulative,
                                                       const at::Tensor& ab,
                                                       const at::Tensor& a_log,
                                                       const at::Tensor& dt_bias,
                                                       int64_t kh,
                                                       int64_t vh,
                                                       const at::Tensor& sources,
                                                       const at::Tensor& history,
                                                       const at::Tensor& history_cumulative) {
  TORCH_CHECK(qkv.is_cuda() && qkv.dim() == 2 && qkv.stride(1) == 1 &&
                  qkv.scalar_type() == at::kBFloat16 && kh > 0 && vh > 0 && vh <= 128 &&
                  vh % kh == 0,
              "Invalid fused GDN provider geometry");
  const auto tokens = qkv.size(0), channels = (2 * kh + vh) * 128, rows = tokens * kh;
  TORCH_CHECK(
      tokens <= INT32_MAX && rows <= INT32_MAX && qkv.size(1) == channels &&
          (tokens <= 1 || qkv.stride(0) >= channels) && qkv.stride(0) % 4 == 0 &&
          reinterpret_cast<uintptr_t>(qkv.const_data_ptr()) % 8 == 0 && conv.is_cuda() &&
          conv.device() == qkv.device() && conv.scalar_type() == at::kBFloat16 &&
          conv.is_contiguous() && conv.dim() == 2 && conv.size(0) == channels && conv.size(1) > 0 &&
          conv.size(1) <= 16 && cumulative.is_cuda() && cumulative.device() == qkv.device() &&
          cumulative.scalar_type() == at::kInt && cumulative.is_contiguous() &&
          cumulative.dim() == 1 && cumulative.numel() > 1 && cumulative.numel() - 1 <= INT32_MAX &&
          ab.device() == qkv.device() && ab.scalar_type() == at::kBFloat16 &&
          ab.sizes() == at::IntArrayRef({tokens, 2 * vh}) && ab.stride(1) == 1 &&
          a_log.device() == qkv.device() && a_log.scalar_type() == at::kFloat &&
          a_log.numel() == vh && a_log.is_contiguous() && dt_bias.device() == qkv.device() &&
          dt_bias.scalar_type() == at::kFloat && dt_bias.numel() == vh && dt_bias.is_contiguous(),
      "Invalid fused GDN provider operands");
  const auto kernel = conv.size(1), sequences = cumulative.numel() - 1;
  const bool cached = history.defined();
  TORCH_CHECK(!cached ||
                  (sources.defined() && history_cumulative.defined() &&
                   history.device() == qkv.device() && history.scalar_type() == at::kBFloat16 &&
                   history.is_contiguous() && history.dim() == 2 && history.size(1) == channels &&
                   history_cumulative.device() == qkv.device() &&
                   history_cumulative.scalar_type() == at::kInt &&
                   history_cumulative.is_contiguous() && history_cumulative.dim() == 1 &&
                   history_cumulative.numel() > 1 && sources.device() == qkv.device() &&
                   sources.scalar_type() == at::kLong && sources.is_contiguous() &&
                   sources.dim() == 1 && sources.numel() == sequences),
              "Invalid cached GDN provider history");
  c10::cuda::CUDAGuard guard(qkv.device());
  auto q = at::empty({tokens, kh, 128}, qkv.options()), k = at::empty_like(q),
       v = at::empty({tokens, vh * 128}, qkv.options());
  // Fresh allocations retain the provider's alignment even for a single gate.
  auto alpha = at::empty({tokens, vh}, qkv.options().dtype(at::kFloat)),
       beta = at::empty_like(alpha);
  if (tokens) {
    if (cached)
      prepare_pack_gdn_inputs<true>
          <<<int((rows + 3) / 4), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(qkv.const_data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(conv.const_data_ptr()),
              reinterpret_cast<const uint32_t*>(cumulative.const_data_ptr<int32_t>()),
              reinterpret_cast<const __nv_bfloat16*>(ab.const_data_ptr()),
              a_log.const_data_ptr<float>(),
              dt_bias.const_data_ptr<float>(),
              reinterpret_cast<__nv_bfloat16*>(q.mutable_data_ptr()),
              reinterpret_cast<__nv_bfloat16*>(k.mutable_data_ptr()),
              reinterpret_cast<__nv_bfloat16*>(v.mutable_data_ptr()),
              alpha.mutable_data_ptr<float>(),
              beta.mutable_data_ptr<float>(),
              kh,
              vh,
              int(kernel),
              int(sequences),
              int(tokens),
              qkv.stride(0),
              ab.stride(0),
              sources.const_data_ptr<int64_t>(),
              reinterpret_cast<const __nv_bfloat16*>(history.const_data_ptr()),
              history_cumulative.const_data_ptr<int32_t>());
    else
      prepare_pack_gdn_inputs<<<int((rows + 3) / 4), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(qkv.const_data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(conv.const_data_ptr()),
          reinterpret_cast<const uint32_t*>(cumulative.const_data_ptr<int32_t>()),
          reinterpret_cast<const __nv_bfloat16*>(ab.const_data_ptr()),
          a_log.const_data_ptr<float>(),
          dt_bias.const_data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(q.mutable_data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(k.mutable_data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(v.mutable_data_ptr()),
          alpha.mutable_data_ptr<float>(),
          beta.mutable_data_ptr<float>(),
          kh,
          vh,
          int(kernel),
          int(sequences),
          int(tokens),
          qkv.stride(0),
          ab.stride(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {q, k, v, alpha, beta};
}

std::array<at::Tensor, 5> flashinfer_gdn_pack_cuda(const at::Tensor& values,
                                                   const at::Tensor& qk,
                                                   const at::Tensor& gates,
                                                   int64_t kh,
                                                   int64_t vh) {
  TORCH_CHECK(values.is_cuda() && values.dim() == 2 && values.stride(1) == 1 &&
                  (values.scalar_type() == at::kHalf || values.scalar_type() == at::kBFloat16) &&
                  kh > 0 && vh > 0 && vh <= 128 && vh % kh == 0,
              "Invalid GDN provider packing geometry");
  const auto tokens = values.size(0);
  TORCH_CHECK(tokens <= INT32_MAX && values.size(1) == (2 * kh + vh) * 128 &&
                  qk.device() == values.device() && qk.scalar_type() == at::kFloat &&
                  qk.sizes() == at::IntArrayRef({tokens * kh, 256}) && qk.stride(1) == 1 &&
                  gates.device() == values.device() && gates.scalar_type() == at::kFloat &&
                  gates.sizes() == at::IntArrayRef({tokens, 2 * vh}) && gates.stride(1) == 1,
              "Invalid GDN provider packing operands");
  c10::cuda::CUDAGuard guard(values.device());
  auto q = at::empty({tokens, kh, 128}, values.options()), k = at::empty_like(q),
       v = at::empty({tokens, vh * 128}, values.options());
  // Fresh allocations retain the provider's alignment even for a single gate.
  auto alpha = at::empty({tokens, vh}, gates.options()), beta = at::empty_like(alpha);
  auto launch = [&]<class T>() {
    pack_gdn_inputs<<<dim3(tokens, (vh * 128 + 255) / 256),
                      256,
                      0,
                      at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const T*>(values.const_data_ptr()),
        qk.const_data_ptr<float>(),
        gates.const_data_ptr<float>(),
        reinterpret_cast<T*>(q.mutable_data_ptr()),
        reinterpret_cast<T*>(k.mutable_data_ptr()),
        reinterpret_cast<T*>(v.mutable_data_ptr()),
        alpha.mutable_data_ptr<float>(),
        beta.mutable_data_ptr<float>(),
        kh,
        vh,
        values.stride(0),
        qk.stride(0),
        gates.stride(0));
  };
  if (tokens) {
    if (values.scalar_type() == at::kBFloat16)
      launch.template operator()<__nv_bfloat16>();
    else
      launch.template operator()<__half>();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {q, k, v, alpha, beta};
}

namespace {
// Adapted from the included Candle GDN norm. One warp handles each head's
// four original 32-lane reductions, preserving every intermediate BF16 round.
__global__ void gdn_norm_quant(const __nv_bfloat16* x,
                               const __nv_bfloat16* z,
                               const __nv_bfloat16* weight,
                               __nv_fp8_e4m3* output,
                               float* scales,
                               int heads,
                               float epsilon,
                               int64_t gate_stride) {
  extern __shared__ __align__(16) unsigned char storage[];
  auto normalized = reinterpret_cast<__nv_bfloat16*>(storage);
  auto maxima = reinterpret_cast<float*>(normalized + heads * 128);
  const int row = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int width = heads * 128, warps = blockDim.x / 32;
  float amax = 0.f;
  for (int head = warp; head < heads; head += warps) {
    float values[4], sums[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      values[j] = __bfloat162float(x[int64_t(row) * width + head * 128 + lane + j * 32]);
      sums[j] = ::gdn_sum(values[j] * values[j]);
    }
    const float variance = (sums[0] + sums[1] + sums[2] + sums[3]) / 128.f;
    const float inverse = rsqrtf(variance + epsilon);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int column = head * 128 + lane + j * 32;
      float value = __bfloat162float(__float2bfloat16_rn(values[j] * inverse));
      value =
          __bfloat162float(__float2bfloat16_rn(value * __bfloat162float(weight[lane + j * 32])));
      const float gate = __bfloat162float(z[int64_t(row) * gate_stride + column]);
      auto rounded = __float2bfloat16_rn(value * (gate / (1.f + expf(-gate))));
      normalized[column] = rounded;
      amax = fmaxf(amax, fabsf(__bfloat162float(rounded)));
    }
  }
  for (int step = 16; step; step >>= 1)
    amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, step));
  if (!lane)
    maxima[warp] = amax;
  __syncthreads();
  if (!warp) {
    amax = lane < warps ? maxima[lane] : 0.f;
    for (int step = 16; step; step >>= 1)
      amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, step));
    if (!lane)
      maxima[0] = __fmul_rn(fmaxf(amax, 1e-12f), 1.f / 448.f);
  }
  __syncthreads();
  const float scale = maxima[0];
  if (!threadIdx.x)
    scales[row] = scale;
  for (int col = 2 * threadIdx.x; col < width; col += 2 * blockDim.x)
    reinterpret_cast<__nv_fp8x2_e4m3*>(output + int64_t(row) * width)[col / 2] = fp8_quantize_pair(
        __bfloat162float(normalized[col]), __bfloat162float(normalized[col + 1]), scale);
}
}

/// Build normalized Q/K and decay buffers, then select cached, chunked, or recurrent execution.
/// Convolution history is sequence-local; prefix snapshots retain FP32 recurrent state.
at::Tensor qwen35_delta_cuda(const at::Tensor& qkv,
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
                             const at::Tensor& initial,
                             at::Tensor* final_state,
                             const at::Tensor& history,
                             const at::Tensor& history_cumulative,
                             bool chunk_prefill,
                             int64_t cache_layer,
                             bool allow_prefill,
                             const std::pair<at::Tensor, at::Tensor>* quantized_output) {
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
  TORCH_CHECK(qkv.stride(1) == 1 && qkv.stride(0) >= channels && qkv.stride(0) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(qkv.const_data_ptr()) % 8 == 0 && z.stride(1) == 1 &&
                  z.stride(0) >= value_heads * 128,
              "Invalid packed DeltaNet row strides");
  TORCH_CHECK(tokens <= INT32_MAX && tokens * channels <= UINT32_MAX,
              "DeltaNet token buffer exceeds kernel range");
  if (quantized_output) {
    const auto& [rows, scales] = *quantized_output;
    TORCH_CHECK(rows.device() == qkv.device() && rows.scalar_type() == at::kFloat8_e4m3fn &&
                    rows.sizes() == at::IntArrayRef({tokens, value_heads * 128}) &&
                    rows.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(rows.const_data_ptr()) % 2 == 0 &&
                    scales.device() == qkv.device() && scales.scalar_type() == at::kFloat &&
                    scales.is_contiguous() && scales.sizes() == at::IntArrayRef({tokens, 1}),
                "Invalid quantized GDN output buffers");
  }
  auto stream = at::cuda::getCurrentCUDAStream(qkv.device().index());
  const bool provider_available = flashinfer_gdn_available(qkv.device());
  const bool provider_prefix = (final_state || allow_prefill) && !initial.defined() &&
                               !input.prefix && !history.defined() && provider_available;
  const bool provider_suffix = initial.defined() && !input.prefix && input.batch > 0 &&
                               tokens > 0 && history.defined() && provider_available;
  auto convolution = (provider_prefix || provider_suffix)
                         ? at::Tensor()
                         : at::empty({tokens, channels}, qkv.options());
  auto qk = at::Tensor(), decay = at::Tensor();
  auto recurrence = at::empty({tokens, value_heads, 128}, qkv.options());
  auto output = quantized_output ? at::Tensor() : at::empty_like(recurrence);
  auto bf = [](const at::Tensor& t) {
    return reinterpret_cast<const __nv_bfloat16*>(t.const_data_ptr());
  };
  auto mut = [](at::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.mutable_data_ptr()); };
  auto cu = reinterpret_cast<const uint32_t*>(input.cumulative.const_data_ptr<int32_t>());
  auto cached = prefix_recurrent(input, qkv, cache_layer, value_heads, conv.size(-1));
  if (!input.prefix && history.defined()) {
    TORCH_CHECK(history.device() == qkv.device() && history.scalar_type() == qkv.scalar_type() &&
                    history.is_contiguous() && history.dim() == 2 && history.size(1) == channels &&
                    history_cumulative.device() == qkv.device() &&
                    history_cumulative.scalar_type() == at::kInt &&
                    history_cumulative.is_contiguous() && history_cumulative.dim() == 1 &&
                    history_cumulative.numel() > 1 &&
                    input.block_prefix_sources.size() == size_t(input.batch) &&
                    input.block_cache_sources.device() == qkv.device() &&
                    input.block_cache_sources.scalar_type() == at::kLong &&
                    input.block_cache_sources.is_contiguous() &&
                    input.block_cache_sources.numel() == input.batch,
                "Invalid packed GDN convolution history");
    for (const auto source : input.block_prefix_sources)
      TORCH_CHECK(source >= 0 && source < history_cumulative.numel() - 1,
                  "Invalid packed GDN prefix source");
  }
  if (!provider_prefix && !provider_suffix && input.prefix)
    qwen35_cached_conv_cuda(
        qkv.contiguous(), conv, input, cached.history, cached.history_lengths, convolution, true);
  else if (!provider_prefix && !provider_suffix && history.defined())
    packed_conv_vector<true><<<dim3(tokens, (channels / 4 + 255) / 256), 256, 0, stream>>>(
        bf(qkv),
        bf(conv),
        cu,
        mut(convolution),
        channels,
        conv.size(-1),
        input.batch,
        qkv.stride(0),
        input.block_cache_sources.const_data_ptr<int64_t>(),
        bf(history),
        history_cumulative.const_data_ptr<int32_t>());
  else if (!provider_prefix && !provider_suffix)
    packed_conv_vector<<<dim3(tokens, (channels / 4 + 255) / 256), 256, 0, stream>>>(
        bf(qkv),
        bf(conv),
        cu,
        mut(convolution),
        channels,
        conv.size(-1),
        input.batch,
        qkv.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (!provider_prefix && !provider_suffix) {
    auto prepared =
        qwen35_gdn_prepare_cuda(convolution, ab, a_log, dt_bias, key_heads, value_heads);
    qk = prepared.first;
    decay = prepared.second;
  }
  if (initial.defined()) {
    // Provider captures expose native-logical [B,H,K,V] as a transpose view of provider
    // [B,H,V,K] storage; native fallbacks below materialize their own contiguous copy.
    const bool provider_view =
        initial.dim() == 4 && initial.stride(2) == 1 && initial.stride(3) == 128;
    TORCH_CHECK(
        history.defined() && initial.device() == qkv.device() &&
            initial.scalar_type() == at::kFloat && (initial.is_contiguous() || provider_view) &&
            initial.dim() == 4 && initial.size(0) == history_cumulative.numel() - 1 &&
            initial.size(1) == value_heads && initial.size(2) == 128 && initial.size(3) == 128,
        "Invalid packed cached GDN state");
  }
  auto native_state = [&] {
    return initial.defined() && !initial.is_contiguous() ? initial.contiguous() : initial;
  };
  // Availability selects one producer; the packed provider call uses the same
  // device and BF16 buffers, so a false return would violate that contract.
  if (provider_prefix) {
    TORCH_CHECK(flashinfer_gdn_prefill_packed(
                    qwen35_gdn_prepare_pack_cuda(
                        qkv, conv, input.cumulative, ab, a_log, dt_bias, key_heads, value_heads),
                    input,
                    recurrence,
                    key_heads,
                    value_heads,
                    final_state),
                "Selected GDN provider is unavailable");
  } else if (provider_suffix) {
    TORCH_CHECK(flashinfer_gdn_resume_packed(qwen35_gdn_prepare_pack_cuda(qkv,
                                                                          conv,
                                                                          input.cumulative,
                                                                          ab,
                                                                          a_log,
                                                                          dt_bias,
                                                                          key_heads,
                                                                          value_heads,
                                                                          input.block_cache_sources,
                                                                          history,
                                                                          history_cumulative),
                                             input,
                                             recurrence,
                                             key_heads,
                                             value_heads,
                                             final_state,
                                             initial),
                "Selected GDN provider is unavailable");
  } else if (initial.defined() && !input.prefix && input.batch > 0 && tokens > 0 &&
             flashinfer_gdn_resume(convolution,
                                   qk,
                                   decay,
                                   input,
                                   recurrence,
                                   key_heads,
                                   value_heads,
                                   final_state,
                                   initial)) {
    // The shared provider resumes each suffix from its immutable FP32 prefix state.
  } else
#ifdef INFINITY_TORCH_GDN_HOPPER
      if ((final_state || allow_prefill) && !initial.defined() && !input.prefix &&
          at::cuda::getDeviceProperties(qkv.get_device())->major == 9) {
    qwen35_prefill_cuda(
        convolution, qk, decay, input, recurrence, key_heads, value_heads, final_state);
  } else
#endif
      if (input.prefix)
    qwen35_cached_recurrent_cuda(convolution,
                                 qk,
                                 decay,
                                 input,
                                 recurrence,
                                 key_heads,
                                 value_heads,
                                 true,
                                 cached.initial_sources,
                                 cached.checkpoint_positions,
                                 cached.checkpoint_rows,
                                 cached.checkpoints);
  else if (chunk_prefill && input.max_sequence >= 256) {
    qwen35_chunk_delta_cuda(convolution,
                            qk,
                            decay,
                            input,
                            recurrence,
                            key_heads,
                            value_heads,
                            native_state(),
                            final_state);
  } else if (initial.defined() || final_state) {
    const auto native_initial = native_state();
    if (final_state)
      *final_state =
          at::empty({input.batch, value_heads, 128, 128}, qkv.options().dtype(at::kFloat));
    // Preserve the original geometry policy and FP32 reduction order.
#define CACHED(L)                                                                                  \
  qwen35_gdn_cached<L><<<dim3(input.batch, value_heads, L / 4), 512, 0, stream>>>(                 \
      bf(convolution),                                                                             \
      qk.const_data_ptr<float>(),                                                                  \
      decay.const_data_ptr<float>(),                                                               \
      cu,                                                                                          \
      mut(recurrence),                                                                             \
      key_heads,                                                                                   \
      value_heads,                                                                                 \
      native_initial.defined() ? native_initial.const_data_ptr<float>() : nullptr,                 \
      final_state ? final_state->mutable_data_ptr<float>() : nullptr,                              \
      native_initial.defined() ? input.block_cache_sources.const_data_ptr<int64_t>() : nullptr);
    if (input.batch * value_heads >= 256) {
      CACHED(8);
    } else {
      CACHED(16);
    }
#undef CACHED
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (qwen35_recurrent_supported(qkv.device(), key_heads, value_heads))
    qwen35_recurrent_cuda(convolution, qk, decay, input, recurrence, key_heads, value_heads, true);
  else {
    qwen35_gdn_recurrent<<<dim3(input.batch, value_heads, 16), 256, 0, stream>>>(
        bf(convolution),
        qk.const_data_ptr<float>(),
        decay.const_data_ptr<float>(),
        cu,
        mut(recurrence),
        key_heads,
        value_heads);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (quantized_output) {
    const auto& [rows, scales] = *quantized_output;
    constexpr int threads = 512;
    const auto shared = value_heads * 128 * sizeof(__nv_bfloat16) + threads / 32 * sizeof(float);
    gdn_norm_quant<<<tokens, threads, shared, stream>>>(
        bf(recurrence),
        bf(z),
        bf(norm),
        reinterpret_cast<__nv_fp8_e4m3*>(rows.mutable_data_ptr()),
        scales.mutable_data_ptr<float>(),
        value_heads,
        epsilon,
        z.stride(0));
  } else {
    auto gate = z.contiguous();
    qwen35_gdn_norm<<<tokens * value_heads, 128, 0, stream>>>(
        bf(recurrence), bf(gate), bf(norm), mut(output), epsilon);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (input.prefix)
    prefix_recurrent_commit(input, qkv, cache_layer, conv.size(-1), cached);
  return quantized_output ? at::Tensor() : output.view({tokens, value_heads * 128});
}
}

// SPDX-License-Identifier: MIT
// Adapted from Candle036f39e candle-kernels/src/reduce.cu gemma4_rope2d.
// Preserve original MIT terms and explicit BF16 product rounding on Torch stream.
namespace infinity {
namespace {
__global__ void rope2d(const __nv_bfloat16* x,
                       const __nv_bfloat16* c,
                       const __nv_bfloat16* s,
                       __nv_bfloat16* out,
                       int64_t count,
                       int64_t heads,
                       int64_t dim,
                       int64_t token_stride,
                       int64_t head_stride) {
  auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  auto d = i % dim, head = (i / dim) % heads, token = i / (dim * heads);
  auto part = d % (dim / 2), quarter = dim / 4,
       partner = part < quarter ? d + quarter : d - quarter;
  auto base = token * token_stride + head * head_stride;
  auto a = __bfloat162float(x[base + d]), b = __bfloat162float(x[base + partner]);
  if (part < quarter)
    b = -b;
  auto frequency = token * (dim / 2) + (d / (dim / 2)) * quarter + part % quarter;
  auto p = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a, __bfloat162float(c[frequency]))));
  auto q = __bfloat162float(__float2bfloat16_rn(__fmul_rn(b, __bfloat162float(s[frequency]))));
  out[i] = __float2bfloat16_rn(__fadd_rn(p, q));
}
}

at::Tensor
gemma_vision_rotary_cuda(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 3 && x.stride(2) == 1 &&
                  x.size(2) > 0 && x.size(2) % 4 == 0,
              "Invalid packed vision rotary rows");
  TORCH_CHECK(x.numel() <= int64_t(INT32_MAX) * 256, "Vision rotary launch exceeds kernel range");
  auto dim = x.size(2);
  TORCH_CHECK(cos.numel() == x.size(0) * dim / 2 && sin.sizes() == cos.sizes() &&
                  cos.is_contiguous() && sin.is_contiguous() &&
                  cos.scalar_type() == x.scalar_type() && sin.scalar_type() == x.scalar_type() &&
                  cos.device() == x.device() && sin.device() == x.device(),
              "Invalid packed vision rotary frequencies");
  c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty(x.sizes(), x.options());
  if (x.numel())
    rope2d<<<(x.numel() + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.const_data_ptr(),
        (const __nv_bfloat16*)cos.const_data_ptr(),
        (const __nv_bfloat16*)sin.const_data_ptr(),
        (__nv_bfloat16*)out.mutable_data_ptr(),
        x.numel(),
        x.size(1),
        dim,
        x.stride(0),
        x.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
}
