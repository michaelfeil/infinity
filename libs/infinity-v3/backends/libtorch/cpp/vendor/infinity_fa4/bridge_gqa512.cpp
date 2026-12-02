// SPDX-License-Identifier: MIT
// Wide exports adapted from Baseten BEIv3 #43.
#include <tvm/ffi/function.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>

extern "C" {
int __tvm_ffi_gqa512_h32_kv4_sepv_paged_bf16(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
int __tvm_ffi_gqa512_h16_kv2_sepv_paged_bf16(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
}

namespace {
thread_local std::string last_error;

struct StreamScope {
  int device;
  void* previous;
  StreamScope(int d, void* stream) : device(d), previous(nullptr) {
    if (TVMFFIEnvSetStream(kDLCUDA, d, stream, &previous))
      throw std::runtime_error("Unable to set TVM stream");
  }
  ~StreamScope() {
    TVMFFIEnvSetStream(kDLCUDA, device, previous, nullptr);
  }
};

std::mutex init_mutex;
std::atomic<bool> initialized[2][16]{};
std::exception_ptr init_failure;

template <typename F>
void invoke_export(unsigned slot, int device, F&& fn) {
  const unsigned dev_idx = (device >= 0 && device < 16) ? static_cast<unsigned>(device) : 0u;
  if (!initialized[slot][dev_idx].load(std::memory_order_acquire)) {
    std::unique_lock<std::mutex> lock(init_mutex);
    if (!initialized[slot][dev_idx].load(std::memory_order_relaxed)) {
      if (init_failure)
        std::rethrow_exception(init_failure);
      try {
        fn();
        initialized[slot][dev_idx].store(true, std::memory_order_release);
      } catch (...) {
        init_failure = std::current_exception();
        throw;
      }
      return;
    }
  }
  fn();
}
} // namespace

extern "C" int infinity_gqa512_compute_capability_v1() {
  return 100;
}

extern "C" const char* infinity_gqa512_error_v1() {
  return last_error.c_str();
}

extern "C" int infinity_gqa512_paged_forward_v1(int device,
                                                void* stream,
                                                DLTensor* q,
                                                DLTensor* k,
                                                DLTensor* v,
                                                DLTensor* out,
                                                DLTensor* cu_q,
                                                DLTensor* seq_q,
                                                DLTensor* seq_k,
                                                DLTensor* pages,
                                                double scale) {
  try {
    static const tvm::ffi::Function functions[] = {
        tvm::ffi::Function::FromExternC(nullptr, __tvm_ffi_gqa512_h32_kv4_sepv_paged_bf16, nullptr),
        tvm::ffi::Function::FromExternC(nullptr, __tvm_ffi_gqa512_h16_kv2_sepv_paged_bf16, nullptr),
    };
    const unsigned profile = q->shape[1] == 32 ? 0 : 1;
    StreamScope scope(device, stream);
    invoke_export(profile, device, [&] {
      functions[profile](q, k, v, out, float(scale), cu_q, seq_q, seq_k, pages);
    });
    last_error.clear();
    return 0;
  } catch (const std::exception& e) {
    last_error = e.what();
    return -1;
  }
}
