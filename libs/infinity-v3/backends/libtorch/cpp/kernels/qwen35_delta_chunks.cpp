/// \file
/// Chunked Qwen3.5 gated-delta recurrence and shared batch prefix planning.

#include "kernels/qwen35_delta_chunks.h"
#include <ATen/ops/linalg_solve_triangular.h>
#include <algorithm>

namespace infinity {
std::pair<at::Tensor, at::Tensor> qwen35_delta_chunks(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor g, at::Tensor beta, at::Tensor state) {
  constexpr int64_t C = 64;
  const auto length = q.size(0), heads = q.size(1);
  const auto pad = (C - length % C) % C, chunks = (length + pad) / C;
  // [length, heads, d] -> [heads, chunks, C, d]; padded tokens have zero keys, values and decay.
  auto to_chunks = [&](const at::Tensor& x) {
    auto y = x.permute({1, 0, 2});
    if (pad)
      y = at::constant_pad_nd(y, {0, 0, 0, pad});
    return y.reshape({heads, chunks, C, y.size(-1)}).contiguous();
  };
  // [length, heads] -> [heads, chunks, C]
  auto to_chunks2 = [&](const at::Tensor& x) {
    auto y = x.t();
    if (pad)
      y = at::constant_pad_nd(y, {0, pad});
    return y.reshape({heads, chunks, C}).contiguous();
  };
  auto qc = to_chunks(q), kc = to_chunks(k), vc = to_chunks(v);
  auto bc = to_chunks2(beta), gc = to_chunks2(g).cumsum(-1);
  auto kb = kc * bc.unsqueeze(-1), vb = vc * bc.unsqueeze(-1);
  auto opts = q.options();
  auto lower = at::ones({C, C}, opts.dtype(at::kBool)).tril();    // j <= i
  auto strict = at::ones({C, C}, opts.dtype(at::kBool)).tril(-1); // j < i
  // decay[i, j] = exp(g_i - g_j) for j <= i, else 0. Mask before exp so it cannot overflow.
  auto diff = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).masked_fill(lower.logical_not(), 0);
  auto decay = diff.exp().masked_fill(lower.logical_not(), 0);
  // A = -(beta k k^T * decay), strictly lower triangular; T = (I - A)^-1 by a unit-triangular
  // solve. A truncated Neumann series (repeated squaring) loses all precision to cancellation in
  // FP32 when keys are correlated.
  auto a = (-(at::matmul(kb, kc.transpose(-1, -2)) * decay)).masked_fill(strict.logical_not(), 0);
  auto eye = at::eye(C, opts).expand({heads, chunks, C, C});
  auto t = at::linalg_solve_triangular(
      eye - a, eye, /*upper=*/false, /*left=*/true, /*unitriangular=*/true);
  auto values = at::matmul(t, vb);
  auto kdecay = at::matmul(t, kb * gc.exp().unsqueeze(-1));
  auto inner = (at::matmul(qc, kc.transpose(-1, -2)) * decay).masked_fill(lower.logical_not(), 0);
  auto qdecay = qc * gc.exp().unsqueeze(-1);
  auto tail = (gc.narrow(-1, C - 1, 1) - gc).exp().unsqueeze(-1); // exp(g_last - g_j)
  auto last = gc.narrow(-1, C - 1, 1).exp().unsqueeze(-1);        // [heads, chunks, 1, 1]
  std::vector<at::Tensor> outputs;
  outputs.reserve(chunks);
  for (int64_t c = 0; c < chunks; ++c) {
    auto fresh = values.select(1, c) - at::matmul(kdecay.select(1, c), state);
    outputs.push_back(at::matmul(qdecay.select(1, c), state) +
                      at::matmul(inner.select(1, c), fresh));
    state = state * last.select(1, c) +
            at::matmul((kc.select(1, c) * tail.select(1, c)).transpose(-1, -2), fresh);
  }
  auto out = at::stack(outputs, 1).reshape({heads, chunks * C, -1}).narrow(1, 0, length);
  return {out.permute({1, 0, 2}).contiguous(), state};
}

Qwen35SharedPrefixes
qwen35_shared_prefixes(const PackedInput& input, bool enabled, int64_t minimum) {
  Qwen35SharedPrefixes plan{std::vector<int64_t>(input.batch, -1),
                            std::vector<int64_t>(input.batch, 0),
                            std::vector<std::set<int64_t>>(input.batch)};
  if (!enabled || input.prefix || input.batch < 2 || !input.images.empty() ||
      !input.audios.empty() || !input.host_ids.defined())
    return plan;
  auto ids = input.host_ids.to(at::kLong).contiguous();
  auto positions = input.host_positions.defined() ? input.host_positions.to(at::kLong).contiguous()
                                                  : at::Tensor();
  const auto* id = ids.data_ptr<int64_t>();
  const auto* position = positions.defined() ? positions.data_ptr<int64_t>() : nullptr;
  for (int64_t row = 1; row < input.batch; ++row) {
    const int64_t start = input.offsets[row], length = input.offsets[row + 1] - start;
    int64_t best = 0, best_source = -1;
    for (int64_t other = 0; other < row; ++other) {
      if (plan.source[other] >= 0)
        continue;
      const int64_t other_start = input.offsets[other];
      const int64_t limit = std::min<int64_t>(length - 1, input.offsets[other + 1] - other_start);
      int64_t common = 0;
      while (common < limit && id[start + common] == id[other_start + common] &&
             (!position || position[start + common] == position[other_start + common]))
        ++common;
      if (common > best) {
        best = common;
        best_source = other;
      }
    }
    if (best >= minimum) {
      plan.source[row] = best_source;
      plan.length[row] = best;
      plan.forks[best_source].insert(best);
    }
  }
  return plan;
}
}
