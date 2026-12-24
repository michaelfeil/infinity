// SPDX-License-Identifier: MIT
// Adapted from the Candle-derived native Gemma reference RMS reduction.
// The component LICENSE and NOTICE are retained under vendor/candle_kernels.
#pragma once

#include <cuda_runtime.h>

namespace infinity {

// Call after publishing the reference accumulation leaves to shared memory.
// An epilogue may publish both branch norms and reduce the two trees together.
template <bool Pair = false>
__device__ __forceinline__ void gemma_rms_reference_reduce(float* sums,
                                                           unsigned int lanes,
                                                           unsigned int width,
                                                           float epsilon,
                                                           float* second_sums = nullptr) {
  for (unsigned int step = lanes / 2; step >= 32; step >>= 1) {
    __syncthreads();
    for (auto lane = threadIdx.x; lane < step; lane += blockDim.x) {
      sums[lane] += sums[lane + step];
      if constexpr (Pair)
        second_sums[lane] += second_sums[lane + step];
    }
  }
  if (threadIdx.x < 32) {
    float sum = sums[threadIdx.x];
    float second = Pair ? second_sums[threadIdx.x] : 0.f;
    const unsigned int mask = __activemask();
    for (unsigned int step = lanes < 32 ? lanes / 2 : 16; step; step >>= 1) {
      const float other = __shfl_down_sync(mask, sum, step);
      if (threadIdx.x < step)
        sum += other;
      if constexpr (Pair) {
        const float other_second = __shfl_down_sync(mask, second, step);
        if (threadIdx.x < step)
          second += other_second;
      }
    }
    if (threadIdx.x == 0) {
      const float reciprocal = static_cast<float>(1.0 / static_cast<double>(width));
      sums[0] = sqrtf(__fadd_rn(__fmul_rn(sum, reciprocal), epsilon));
      if constexpr (Pair)
        second_sums[0] = sqrtf(__fadd_rn(__fmul_rn(second, reciprocal), epsilon));
    }
  }
  __syncthreads();
}
}
