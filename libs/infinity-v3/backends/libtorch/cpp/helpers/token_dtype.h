#pragma once
#include <c10/core/ScalarType.h>
#include <c10/util/Exception.h>

namespace infinity {
/// Select the token representation before entering a typed loop.
template <typename F> decltype(auto) dispatch_token_dtype(c10::ScalarType dtype, F&& run) {
  if (dtype == c10::ScalarType::Int)
    return run.template operator()<int32_t>();
  TORCH_CHECK(dtype == c10::ScalarType::Long, "Invalid native token dtype");
  return run.template operator()<int64_t>();
}

}
