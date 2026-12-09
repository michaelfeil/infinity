/// \file
/// Chunked Qwen3.5 gated-delta recurrence from generic ATen operations, for devices without
/// native DeltaNet kernels (MPS), and planning of shared batch prefixes for it.

#pragma once
#include "batching/packed_input.h"
#include <set>
#include <utility>
#include <vector>

namespace infinity {
/// Evaluate the gated-delta rule for one sequence segment, all heads at once, in FP32 chunks of
/// 64 tokens (WY form). q, k, v: [length, heads, 128], q and k already normalized and q scaled;
/// g: log decay [length, heads]; beta: [length, heads]; state: [heads, 128, 128] (key x value).
/// Returns the outputs [length, heads, 128] and the state after the last token. Matches the
/// per-token recurrence of the CPU reference with a few dozen large operations per chunk instead
/// of ~20 small ones per token.
std::pair<at::Tensor, at::Tensor> qwen35_delta_chunks(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor g, at::Tensor beta, at::Tensor state);

/// Rows of one packed batch that begin with the same tokens, such as one document asked several
/// questions. source[row] is an earlier row whose recurrence row reuses for its first length[row]
/// tokens (-1: none); forks[source] lists the token counts after which the source keeps its
/// state for such rows.
struct Qwen35SharedPrefixes {
  std::vector<int64_t> source, length;
  std::vector<std::set<int64_t>> forks;
};

/// Pair rows that share at least `minimum` leading tokens (ids and positions) with an earlier
/// source row; every row keeps at least one token of its own. Disabled planning and batches with
/// prefix-cache context, media or without host token ids return a plan without sources.
Qwen35SharedPrefixes
qwen35_shared_prefixes(const PackedInput& input, bool enabled = true, int64_t minimum = 64);
}
