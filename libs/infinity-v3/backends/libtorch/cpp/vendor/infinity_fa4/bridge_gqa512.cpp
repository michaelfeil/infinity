// SPDX-License-Identifier: MIT
// Wide exports adapted from Baseten BEIv3 #43.
#include <tvm/ffi/function.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>

extern "C" {
int __tvm_ffi_gqa512_h32_kv4_sepv_bf16(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
int __tvm_ffi_gqa512_h16_kv2_sepv_bf16(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
int __tvm_ffi_gqa512_h32_kv4_keqv_bf16(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
int __tvm_ffi_gqa512_h16_kv2_keqv_bf16(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
int __tvm_ffi_gqa512_h32_kv4_sepv_fp8(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
int __tvm_ffi_gqa512_h16_kv2_sepv_fp8(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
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
std::atomic<bool> initialized[8][16]{};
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
    invoke_export(6 + profile, device, [&] {
      functions[profile](q, k, v, out, float(scale), cu_q, seq_q, seq_k, pages);
    });
    last_error.clear();
    return 0;
  } catch (const std::exception& e) {
    last_error = e.what();
    return -1;
  }
}

extern "C" int infinity_gqa512_forward_v1(int device,
                                          void* stream,
                                          void* q,
                                          void* k,
                                          void* v,
                                          void* o,
                                          void* cu_q,
                                          void* cu_k,
                                          void* seq_q,
                                          void* seq_k,
                                          int64_t total_q,
                                          int64_t total_k,
                                          int64_t batch,
                                          int64_t h,
                                          int64_t hk,
                                          double scale,
                                          const int64_t* strides) {
  try {
    if (total_q <= 0 || total_k <= 0 || batch <= 0 || !std::isfinite(scale) || scale <= 0)
      throw std::runtime_error("unsupported gqa512 geometry");
    const bool keqv = (v == nullptr || v == k);
    int shape_idx = -1;
    if (h == 32 && hk == 4)
      shape_idx = 0;
    else if (h == 16 && hk == 2)
      shape_idx = 1;
    else
      throw std::runtime_error("unsupported gqa512 head configuration");

    static tvm::ffi::Function sepv_fns[2] = {
        tvm::ffi::Function::FromExternC(nullptr, __tvm_ffi_gqa512_h32_kv4_sepv_bf16, nullptr),
        tvm::ffi::Function::FromExternC(nullptr, __tvm_ffi_gqa512_h16_kv2_sepv_bf16, nullptr),
    };
    static tvm::ffi::Function keqv_fns[2] = {
        tvm::ffi::Function::FromExternC(nullptr, __tvm_ffi_gqa512_h32_kv4_keqv_bf16, nullptr),
        tvm::ffi::Function::FromExternC(nullptr, __tvm_ffi_gqa512_h16_kv2_keqv_bf16, nullptr),
    };

    DLDataType bf16{static_cast<uint8_t>(kDLBfloat), 16, 1};
    DLDataType i32{static_cast<uint8_t>(kDLInt), 32, 1};
    int64_t qs[] = {total_q, h, 512};
    int64_t ks[] = {total_k, hk, 512};
    int64_t cs[] = {batch + 1};
    int64_t ss[] = {batch};
    int64_t st[12];
    for (int j = 0; j < 12; ++j)
      st[j] = strides[j];
    int64_t c1[] = {1};
    auto mk = [&](void* p, int ndim, int64_t* shape, int64_t* stride, DLDataType dt) {
      return DLTensor{p, {kDLCUDA, device}, ndim, dt, shape, stride, 0};
    };
    DLTensor qt = mk(q, 3, qs, st, bf16);
    DLTensor kt = mk(k, 3, ks, st + 3, bf16);
    DLTensor vt = mk(v ? v : k, 3, ks, st + 6, bf16);
    DLTensor ot = mk(o, 3, qs, st + 9, bf16);
    DLTensor cuqt = mk(cu_q, 1, cs, c1, i32);
    DLTensor cukt = mk(cu_k, 1, cs, c1, i32);
    DLTensor seqqt = mk(seq_q, 1, ss, c1, i32);
    DLTensor seqkt = mk(seq_k, 1, ss, c1, i32);

    StreamScope scope(device, stream);
    const unsigned slot = static_cast<unsigned>(shape_idx + (keqv ? 2 : 0));
    invoke_export(slot, device, [&] {
      if (keqv)
        keqv_fns[shape_idx](&qt, &kt, &ot, float(scale), &cuqt, &cukt, &seqqt, &seqkt);
      else
        sepv_fns[shape_idx](&qt, &kt, &vt, &ot, float(scale), &cuqt, &cukt, &seqqt, &seqkt);
    });
    last_error.clear();
    return 0;
  } catch (const std::exception& e) {
    last_error = e.what();
    return -1;
  }
}

extern "C" int infinity_gqa512_fp8_forward_v1(int device,
                                              void* stream,
                                              void* q,
                                              void* k,
                                              void* v,
                                              void* o,
                                              void* cu_q,
                                              void* cu_k,
                                              void* seq_q,
                                              void* seq_k,
                                              void* descale3,
                                              int64_t total_q,
                                              int64_t total_k,
                                              int64_t batch,
                                              int64_t h,
                                              int64_t hk,
                                              double scale,
                                              const int64_t* strides) {
  try {
    if (total_q <= 0 || total_k <= 0 || batch <= 0 || !std::isfinite(scale) || scale <= 0 || !descale3)
      throw std::runtime_error("unsupported gqa512 fp8 geometry");
    int shape_idx = -1;
    if (h == 32 && hk == 4)
      shape_idx = 0;
    else if (h == 16 && hk == 2)
      shape_idx = 1;
    else
      throw std::runtime_error("unsupported gqa512 fp8 head configuration");

    static tvm::ffi::Function fp8_fns[2] = {
        tvm::ffi::Function::FromExternC(nullptr, __tvm_ffi_gqa512_h32_kv4_sepv_fp8, nullptr),
        tvm::ffi::Function::FromExternC(nullptr, __tvm_ffi_gqa512_h16_kv2_sepv_fp8, nullptr),
    };

    DLDataType u8{static_cast<uint8_t>(kDLUInt), 8, 1};
    DLDataType bf16{static_cast<uint8_t>(kDLBfloat), 16, 1};
    DLDataType i32{static_cast<uint8_t>(kDLInt), 32, 1};
    DLDataType f32{static_cast<uint8_t>(kDLFloat), 32, 1};
    int64_t qs[] = {total_q, h, 512};
    int64_t ks[] = {total_k, hk, 512};
    int64_t cs[] = {batch + 1};
    int64_t ss[] = {batch};
    int64_t ds[] = {3};
    int64_t st[12];
    for (int j = 0; j < 12; ++j)
      st[j] = strides[j];
    int64_t c1[] = {1};
    auto mk = [&](void* p, int ndim, int64_t* shape, int64_t* stride, DLDataType dt) {
      return DLTensor{p, {kDLCUDA, device}, ndim, dt, shape, stride, 0};
    };
    DLTensor qt = mk(q, 3, qs, st, u8);
    DLTensor kt = mk(k, 3, ks, st + 3, u8);
    DLTensor vt = mk(v, 3, ks, st + 6, u8);
    DLTensor ot = mk(o, 3, qs, st + 9, bf16);
    DLTensor cuqt = mk(cu_q, 1, cs, c1, i32);
    DLTensor cukt = mk(cu_k, 1, cs, c1, i32);
    DLTensor seqqt = mk(seq_q, 1, ss, c1, i32);
    DLTensor seqkt = mk(seq_k, 1, ss, c1, i32);
    DLTensor desct = mk(descale3, 1, ds, c1, f32);

    StreamScope scope(device, stream);
    invoke_export(static_cast<unsigned>(4 + shape_idx), device, [&] {
      fp8_fns[shape_idx](&qt, &kt, &vt, &ot, float(scale), &cuqt, &cukt, &seqqt, &seqkt, &desct);
    });
    last_error.clear();
    return 0;
  } catch (const std::exception& e) {
    last_error = e.what();
    return -1;
  }
}
