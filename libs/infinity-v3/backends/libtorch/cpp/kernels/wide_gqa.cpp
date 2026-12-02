// Copyright Infinity Core Contributors. Licensed under the repository LICENSE.
#include "kernels/wide_gqa.h"

#ifdef INFINITY_TORCH_CUDA_KERNELS
#include "env_config.h"
#include "kernels/block_paged.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/dlpack.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <string_view>

namespace infinity {
namespace {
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
  ForwardPaged paged = nullptr;
  const char* (*error)() = nullptr;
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
    auto error = reinterpret_cast<const char* (*)()>(dlsym(handle, "infinity_gqa512_error_v1"));
    if (!capability || capability() != 100 || !error) {
      dlclose(handle);
      TORCH_CHECK(false, "Incompatible SM100 GQA512 bundle ", path.string());
    }
    auto paged = reinterpret_cast<ForwardPaged>(dlsym(handle, "infinity_gqa512_paged_forward_v1"));
    if (!paged) {
      dlclose(handle);
      return WideBundle{};
    }
    return WideBundle{paged, error};
  }();
  return bundle;
}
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
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && q.size(2) == 512 && k.size(2) == 512 &&
                  q.scalar_type() == at::kBFloat16 &&
                  wide_gqa_paged_available(q.device(), q.size(1), k.size(1)) &&
                  k.sizes() == v.sizes() && k.scalar_type() == at::kBFloat16 &&
                  v.scalar_type() == at::kBFloat16 && k.device() == q.device() &&
                  v.device() == q.device() && valid_index(table, 2) && valid_index(cu_q, 1) &&
                  valid_index(seq_k, 1) && pages.gather.defined() &&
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

}
#else
namespace infinity {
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

}
#endif
