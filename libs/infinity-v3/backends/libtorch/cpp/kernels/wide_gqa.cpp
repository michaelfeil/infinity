// Copyright Infinity Core Contributors. Licensed under the repository LICENSE.
#include "kernels/wide_gqa.h"

#ifdef INFINITY_TORCH_CUDA_KERNELS
#include "env_config.h"
#include "kernels/block_paged.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/dlpack.h>
#include <c10/cuda/CUDAGuard.h>
#include <array>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <string_view>

namespace infinity {
namespace {
using Forward = int (*)(int,
                        void*,
                        void*,
                        void*,
                        void*,
                        void*,
                        void*,
                        void*,
                        void*,
                        void*,
                        int64_t,
                        int64_t,
                        int64_t,
                        int64_t,
                        int64_t,
                        double,
                        const int64_t*);

using ForwardFp8 = int (*)(int,
                           void*,
                           void*,
                           void*,
                           void*,
                           void*,
                           void*,
                           void*,
                           void*,
                           void*,
                           void*,
                           int64_t,
                           int64_t,
                           int64_t,
                           int64_t,
                           int64_t,
                           double,
                           const int64_t*);

using ForwardPaged = int (*)(int,
                             void*,
                             DLTensor*,
                             DLTensor*,
                             DLTensor*,
                             DLTensor*,
                             DLTensor*,
                             DLTensor*,
                             DLTensor*,
                             DLTensor*,
                             double);

struct WideBundle {
  Forward forward = nullptr;
  ForwardFp8 fp8 = nullptr;
  const char* (*error)() = nullptr;
  ForwardPaged paged = nullptr;
};

bool is_sm100(c10::Device device) {
  if (!device.is_cuda())
    return false;
  const auto* properties = at::cuda::getDeviceProperties(device.index());
  return properties->major == 10 && properties->minor == 0;
}

void wide_bundle_anchor() {}

const WideBundle& wide_bundle() {
  static const WideBundle bundle = [] {
    if (const auto* setting = std::getenv(INFINITY_ENV("TORCH_WIDE_GQA512"))) {
      const std::string_view value(setting);
      TORCH_CHECK(value == "0" || value == "1", "TORCH_WIDE_GQA512 must be 0 or 1");
      if (value == "0")
        return WideBundle{};
    }
    std::filesystem::path path;
    if (const auto* explicit_path = std::getenv(INFINITY_ENV("GQA512_LIB"));
        explicit_path && *explicit_path) {
      path = explicit_path;
    } else {
      Dl_info info{};
      if (!dladdr(reinterpret_cast<void*>(&wide_bundle_anchor), &info) || !info.dli_fname)
        return WideBundle{};
      path = std::filesystem::path(info.dli_fname).parent_path() / "gqa512/libgqa512_sm100.so";
      if (!std::filesystem::is_regular_file(path))
        return WideBundle{};
    }
    // Kernels and captured graphs may keep using the bundle for the lifetime
    // of the process, so a successfully loaded handle stays resident.
    auto* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(handle, "Cannot load SM100 GQA512 bundle ", path.string(), ": ", dlerror());
    auto capability =
        reinterpret_cast<int (*)()>(dlsym(handle, "infinity_gqa512_compute_capability_v1"));
    auto forward = reinterpret_cast<Forward>(dlsym(handle, "infinity_gqa512_forward_v1"));
    auto error = reinterpret_cast<const char* (*)()>(dlsym(handle, "infinity_gqa512_error_v1"));
    if (!capability || capability() != 100 || !forward || !error) {
      dlclose(handle);
      TORCH_CHECK(false, "Incompatible SM100 GQA512 bundle ", path.string());
    }
    auto fp8 = reinterpret_cast<ForwardFp8>(dlsym(handle, "infinity_gqa512_fp8_forward_v1"));
    auto paged = reinterpret_cast<ForwardPaged>(dlsym(handle, "infinity_gqa512_paged_forward_v1"));
    return WideBundle{forward, fp8, error, paged};
  }();
  return bundle;
}
}

namespace {
enum class WideGqaMode { Disabled, Paged, Wide };

WideGqaMode wide_gqa_mode() {
  static const auto mode = [] {
    const auto* setting = std::getenv(INFINITY_ENV("TORCH_WIDE_GEMM_ATTENTION"));
    if (!setting)
      return WideGqaMode::Paged;
    const std::string_view value(setting);
    TORCH_CHECK(value == "0" || value == "1", "TORCH_WIDE_GEMM_ATTENTION must be 0 or 1");
    return value == "1" ? WideGqaMode::Wide : WideGqaMode::Disabled;
  }();
  return mode;
}
}

bool wide_gqa_enabled() {
  return wide_gqa_mode() != WideGqaMode::Disabled;
}

bool wide_gqa_packed_enabled() {
  return wide_gqa_mode() == WideGqaMode::Wide;
}

WideGqaProvider select_wide_gqa_provider(
    const at::Tensor& q, const at::Tensor& k, bool enabled, bool has_pages, bool fp8) {
  if (!enabled)
    return WideGqaProvider::Standard;
  const bool paged = has_pages && !fp8;
  const bool packed = wide_gqa_packed_enabled();
  if ((!paged && !packed) || !wide_gqa_available(q, k))
    return WideGqaProvider::Standard;
  if (paged && wide_bundle().paged)
    return WideGqaProvider::Paged;
  return packed ? WideGqaProvider::Packed : WideGqaProvider::Standard;
}

bool wide_gqa_available(const at::Tensor& q, const at::Tensor& k) {
  if (!q.is_cuda() || q.scalar_type() != at::kBFloat16 || q.dim() != 3 || k.dim() != 3 ||
      q.size(2) != 512 ||
      !((q.size(1) == 16 && k.size(1) == 2) || (q.size(1) == 32 && k.size(1) == 4)))
    return false;
  return is_sm100(q.device()) && wide_bundle().forward;
}

bool wide_gqa_paged_available(c10::Device device, int64_t heads, int64_t kv_heads) {
  return ((heads == 16 && kv_heads == 2) || (heads == 32 && kv_heads == 4)) && is_sm100(device) &&
         wide_bundle().paged;
}

at::Tensor wide_gqa_paged(const at::Tensor& q,
                          const at::Tensor& k,
                          const at::Tensor& v,
                          const at::Tensor& cu_q,
                          const at::Tensor& seq_k,
                          const BlockPages& pages,
                          const at::Tensor& table,
                          double scale) {
  auto valid_index = [&](const at::Tensor& tensor, int64_t dim) {
    return tensor.dim() == dim && tensor.scalar_type() == at::kInt &&
           tensor.device() == q.device() && tensor.is_contiguous();
  };
  TORCH_CHECK(wide_gqa_available(q, k) && wide_bundle().paged && k.sizes() == v.sizes() &&
                  k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16 &&
                  k.device() == q.device() && v.device() == q.device() && valid_index(table, 2) &&
                  valid_index(cu_q, 1) && valid_index(seq_k, 1) && pages.gather.defined() &&
                  pages.max_k <= table.size(1) * BlockPages::fa4_page_size && table.size(0) > 0 &&
                  table.size(0) + 1 == cu_q.numel() && table.size(0) == seq_k.numel(),
              "Invalid paged SM100 GQA512 layout");
  c10::cuda::CUDAGuard guard(q.device());
  auto pack = [&](const at::Tensor& tensor) {
    return tensor.index_select(0, pages.gather)
        .view({-1, BlockPages::fa4_page_size, k.size(1), 512});
  };
  auto kp = pack(k);
  auto vp = k.is_same(v) ? kp : pack(v);
  auto qp = q.contiguous();
  const auto batch = table.size(0);
  auto seq_q = cu_q.narrow(0, 1, batch) - cu_q.narrow(0, 0, batch);
  auto out = at::empty(q.sizes(), q.options());
  auto describe = [](const at::Tensor& tensor) {
    return DLTensor{const_cast<void*>(tensor.const_data_ptr()),
                    {kDLCUDA, tensor.get_device()},
                    static_cast<int32_t>(tensor.dim()),
                    tensor.scalar_type() == at::kInt ? DLDataType{kDLInt, 32, 1}
                                                     : DLDataType{kDLBfloat, 16, 1},
                    const_cast<int64_t*>(tensor.sizes().data()),
                    const_cast<int64_t*>(tensor.strides().data()),
                    0};
  };
  auto qt = describe(qp), kt = describe(kp), vt = describe(vp), ot = describe(out);
  auto cqt = describe(cu_q), sqt = describe(seq_q), skt = describe(seq_k), pt = describe(table);
  const auto& bundle = wide_bundle();
  auto stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
  const auto status =
      bundle.paged(q.get_device(), stream, &qt, &kt, &vt, &ot, &cqt, &sqt, &skt, &pt, scale);
  TORCH_CHECK(status == 0, "SM100 paged GQA512 attention failed: ", bundle.error());
  return out;
}

bool wide_gqa_fp8_enabled(c10::Device device) {
  if (!is_sm100(device))
    return false;
  static const bool enabled = [] {
    const auto* value = std::getenv(INFINITY_ENV("TORCH_WIDE_GQA512_FP8"));
    if (!value)
      return false;
    const std::string_view setting(value);
    TORCH_CHECK(setting == "0" || setting == "1", "TORCH_WIDE_GQA512_FP8 must be 0 or 1");
    if (setting == "0")
      return false;
    const auto& bundle = wide_bundle();
    TORCH_CHECK(!bundle.forward || bundle.fp8, "SM100 GQA512 bundle has no FP8 export");
    return bundle.fp8 != nullptr;
  }();
  return enabled;
}

at::Tensor wide_gqa_quantize(const at::Tensor& input, float inverse_scale) {
  // Store the FP8 bits as bytes so the producer can use ATen packed row gathers.
  return (input.to(at::kFloat) * inverse_scale)
      .clamp(-448., 448.)
      .to(at::kFloat8_e4m3fn)
      .view(at::kByte);
}

at::Tensor wide_gqa(const at::Tensor& q,
                    const at::Tensor& k,
                    const at::Tensor& v,
                    const at::Tensor& cu_q,
                    const at::Tensor& cu_k,
                    double scale,
                    const at::Tensor& descales) {
  TORCH_CHECK(q.dim() == 3 && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                  k.sizes() == v.sizes() && k.dim() == 3 && k.size(2) == 512 &&
                  k.device() == q.device() && v.device() == q.device() &&
                  cu_q.device() == q.device() && cu_k.device() == q.device() && cu_q.dim() == 1 &&
                  cu_k.dim() == 1 && cu_q.is_contiguous() && cu_k.is_contiguous() &&
                  cu_q.scalar_type() == at::kInt && cu_k.scalar_type() == at::kInt &&
                  cu_q.numel() == cu_k.numel() && cu_q.numel() > 1,
              "Invalid packed SM100 GQA512 layout");
  c10::cuda::CUDAGuard guard(q.device());
  const auto& bundle = wide_bundle();
  const auto batch = cu_q.numel() - 1;
  auto seq_q = cu_q.narrow(0, 1, batch) - cu_q.narrow(0, 0, batch);
  auto seq_k = cu_k.narrow(0, 1, batch) - cu_k.narrow(0, 0, batch);
  auto output = at::empty(q.sizes(), q.options().dtype(at::kBFloat16));
  std::array<int64_t, 12> strides{};
  size_t stride_index = 0;
  for (const auto& tensor : {q, k, v, output})
    for (auto stride : tensor.strides())
      strides[stride_index++] = stride;
  auto ptr = [](const at::Tensor& tensor) { return const_cast<void*>(tensor.const_data_ptr()); };
  auto stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
  int status;
  if (descales.defined()) {
    TORCH_CHECK(bundle.fp8 && q.scalar_type() == at::kByte && k.scalar_type() == at::kByte &&
                    v.scalar_type() == at::kByte && descales.device() == q.device() &&
                    descales.scalar_type() == at::kFloat && descales.is_contiguous() &&
                    descales.numel() == 3,
                "Invalid SM100 FP8 GQA512 operands");
    status = bundle.fp8(q.get_device(),
                        stream,
                        ptr(q),
                        ptr(k),
                        ptr(v),
                        ptr(output),
                        ptr(cu_q),
                        ptr(cu_k),
                        ptr(seq_q),
                        ptr(seq_k),
                        ptr(descales),
                        q.size(0),
                        k.size(0),
                        batch,
                        q.size(1),
                        k.size(1),
                        scale,
                        strides.data());
  } else {
    TORCH_CHECK(bundle.forward && q.scalar_type() == at::kBFloat16 &&
                    k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16,
                "Invalid SM100 BF16 GQA512 operands");
    status = bundle.forward(q.get_device(),
                            stream,
                            ptr(q),
                            ptr(k),
                            ptr(v),
                            ptr(output),
                            ptr(cu_q),
                            ptr(cu_k),
                            ptr(seq_q),
                            ptr(seq_k),
                            q.size(0),
                            k.size(0),
                            batch,
                            q.size(1),
                            k.size(1),
                            scale,
                            strides.data());
  }
  TORCH_CHECK(status == 0, "SM100 GQA512 attention failed: ", bundle.error());
  return output;
}
}
#else
namespace infinity {
bool wide_gqa_enabled() {
  return false;
}

bool wide_gqa_packed_enabled() {
  return false;
}

WideGqaProvider select_wide_gqa_provider(const at::Tensor&, const at::Tensor&, bool, bool, bool) {
  return WideGqaProvider::Standard;
}

bool wide_gqa_paged_available(c10::Device, int64_t, int64_t) {
  return false;
}

at::Tensor wide_gqa_paged(const at::Tensor&,
                          const at::Tensor&,
                          const at::Tensor&,
                          const at::Tensor&,
                          const at::Tensor&,
                          const BlockPages&,
                          const at::Tensor&,
                          double) {
  TORCH_CHECK(false, "SM100 paged GQA512 requires a CUDA build");
}

bool wide_gqa_available(const at::Tensor&, const at::Tensor&) {
  return false;
}

bool wide_gqa_fp8_enabled(c10::Device) {
  return false;
}

at::Tensor wide_gqa_quantize(const at::Tensor&, float) {
  TORCH_CHECK(false, "SM100 GQA512 requires a CUDA build");
}

at::Tensor wide_gqa(const at::Tensor&,
                    const at::Tensor&,
                    const at::Tensor&,
                    const at::Tensor&,
                    const at::Tensor&,
                    double,
                    const at::Tensor&) {
  TORCH_CHECK(false, "SM100 GQA512 requires a CUDA build");
}
}
#endif
