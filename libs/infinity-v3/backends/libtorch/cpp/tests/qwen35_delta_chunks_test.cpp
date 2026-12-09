#include "helpers/prefix_linear.h"
#include "kernels/qwen35_delta_chunks.h"
#include "models/qwen35_models.h"
#include "prefix_cache_test.h"
#include <ATen/ATen.h>
#include <set>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {
/// Reference token-by-token gated-delta recurrence in FP64.
std::pair<at::Tensor, at::Tensor> sequential(const at::Tensor& q,
                                             const at::Tensor& k,
                                             const at::Tensor& v,
                                             const at::Tensor& g,
                                             const at::Tensor& beta,
                                             at::Tensor state) {
  auto qd = q.to(at::kDouble), kd = k.to(at::kDouble), vd = v.to(at::kDouble);
  auto decay = g.to(at::kDouble).exp(), bd = beta.to(at::kDouble);
  state = state.to(at::kDouble);
  std::vector<at::Tensor> outputs;
  for (int64_t t = 0; t < q.size(0); ++t) {
    auto kt = kd.select(0, t);
    state = state * decay.select(0, t).view({-1, 1, 1});
    auto memory = (state * kt.unsqueeze(-1)).sum(1);
    auto delta = (vd.select(0, t) - memory) * bd.select(0, t).unsqueeze(-1);
    state = state + kt.unsqueeze(-1) * delta.unsqueeze(1);
    outputs.push_back((state * qd.select(0, t).unsqueeze(-1)).sum(1));
  }
  return {at::stack(outputs, 0), state};
}

double relative(const at::Tensor& actual, const at::Tensor& expected) {
  auto a = actual.to(at::kCPU).to(at::kDouble), e = expected.to(at::kDouble);
  TORCH_CHECK(at::isfinite(a).all().item<bool>(), "Chunked gated delta returned nonfinite values");
  return ((a - e).abs().max() / e.abs().max().clamp_min(1e-12)).item<double>();
}

void recurrence_matches_sequential(const c10::Device& device, bool correlated) {
  constexpr int64_t heads = 4, d = 128;
  for (int64_t length : {1, 5, 63, 64, 65, 150, 300}) {
    at::Tensor keys;
    if (correlated) {
      // Nearly parallel keys make I - A ill-conditioned for series inversion.
      auto base = at::randn({1, heads, d}).expand({length, heads, d});
      keys = base + at::randn({length, heads, d}) * .02;
    } else {
      keys = at::randn({length, heads, d});
    }
    keys = keys * at::rsqrt(keys.square().sum(-1, true) + 1e-6);
    auto queries = at::randn({length, heads, d});
    queries = queries * at::rsqrt(queries.square().sum(-1, true) + 1e-6) / std::sqrt(double(d));
    auto values = at::randn({length, heads, d});
    auto g = -at::exp(at::randn({heads}) * .5) * at::softplus(at::randn({length, heads}));
    // Strong gates near 1 keep decayed state alive across chunk boundaries.
    auto beta = at::sigmoid(at::randn({length, heads}) + (correlated ? 2. : 0.));
    auto initial = at::randn({heads, d, d}) * .05;
    auto [expected, expected_state] = sequential(queries, keys, values, g, beta, initial);
    auto to = [&](const at::Tensor& x) { return x.to(device, at::kFloat); };
    auto [actual, state] = infinity::qwen35_delta_chunks(
        to(queries), to(keys), to(values), to(g), to(beta), to(initial));
    TORCH_CHECK(actual.sizes() == expected.sizes(), "Chunked gated delta output shape");
    TORCH_CHECK(state.sizes() == expected_state.sizes(), "Chunked gated delta state shape");
    const auto output_error = relative(actual, expected),
               state_error = relative(state, expected_state);
    TORCH_CHECK(output_error < 1e-4 && state_error < 1e-4,
                "Chunked gated delta differs from the sequential recurrence: length=",
                length,
                " correlated=",
                correlated,
                " output=",
                output_error,
                " state=",
                state_error);

    // Splitting a sequence into segments that carry the state must not change the result.
    if (length > 2) {
      const auto split = length / 3 + 1;
      auto head = infinity::qwen35_delta_chunks(to(queries.narrow(0, 0, split)),
                                                to(keys.narrow(0, 0, split)),
                                                to(values.narrow(0, 0, split)),
                                                to(g.narrow(0, 0, split)),
                                                to(beta.narrow(0, 0, split)),
                                                to(initial));
      auto rest = length - split;
      auto tail = infinity::qwen35_delta_chunks(to(queries.narrow(0, split, rest)),
                                                to(keys.narrow(0, split, rest)),
                                                to(values.narrow(0, split, rest)),
                                                to(g.narrow(0, split, rest)),
                                                to(beta.narrow(0, split, rest)),
                                                head.second);
      const auto split_error = relative(at::cat({head.first, tail.first}, 0), expected);
      TORCH_CHECK(split_error < 1e-4 && relative(tail.second, expected_state) < 1e-4,
                  "Segmented gated delta differs: length=",
                  length,
                  " split=",
                  split,
                  " output=",
                  split_error);
    }
  }
}

void shared_prefix_plan() {
  // Five rows: 0 is the source; 1 shares 80 tokens and 2 shares 70 with it; 3 shares only 50; 4
  // repeats row 0 and keeps its last token; 5 shares 90 tokens with row 0 at other positions.
  std::vector<std::vector<int64_t>> rows(6);
  for (int64_t t = 0; t < 100; ++t)
    rows[0].push_back(1000 + t);
  rows[1].assign(rows[0].begin(), rows[0].begin() + 80);
  for (int64_t t = 0; t < 30; ++t)
    rows[1].push_back(5000 + t);
  rows[2].assign(rows[0].begin(), rows[0].begin() + 70);
  rows[2].push_back(7);
  rows[3].assign(rows[0].begin(), rows[0].begin() + 50);
  rows[3].push_back(8);
  rows[4] = rows[0];
  rows[5].assign(rows[0].begin(), rows[0].begin() + 90);
  rows[5].push_back(9);
  std::vector<int32_t> offsets{0};
  std::vector<int64_t> ids, positions;
  for (size_t row = 0; row < rows.size(); ++row) {
    for (size_t t = 0; t < rows[row].size(); ++t) {
      ids.push_back(rows[row][t]);
      positions.push_back(int64_t(t) + (row == 5 ? 1 : 0));
    }
    offsets.push_back(int32_t(ids.size()));
  }
  infinity::PackedInput input;
  input.offsets = offsets.data();
  input.batch = int64_t(rows.size());
  input.max_sequence = 110;
  input.host_ids = at::tensor(ids, at::TensorOptions().dtype(at::kLong));
  input.host_positions = at::tensor(positions, at::TensorOptions().dtype(at::kLong));
  auto plan = infinity::qwen35_shared_prefixes(input);
  const std::vector<int64_t> source{-1, 0, 0, -1, 0, -1}, length{0, 80, 70, 0, 99, 0};
  TORCH_CHECK(plan.source == source && plan.length == length, "Unexpected shared-prefix plan");
  TORCH_CHECK(plan.forks[0] == std::set<int64_t>({70, 80, 99}), "Unexpected source fork points");
  for (size_t row = 1; row < rows.size(); ++row)
    TORCH_CHECK(plan.forks[row].empty(), "Only source rows keep fork states");

  // Without position ids the shifted row shares its tokens too.
  auto unpositioned = input;
  unpositioned.host_positions = at::Tensor();
  TORCH_CHECK(infinity::qwen35_shared_prefixes(unpositioned).source[5] == 0,
              "Shared prefixes without positions compare token ids only");

  // A lower threshold admits the 50-token prefix.
  TORCH_CHECK(infinity::qwen35_shared_prefixes(input, true, 50).source[3] == 0,
              "Shared-prefix threshold is inclusive");

  auto none = [](const infinity::Qwen35SharedPrefixes& p) {
    for (auto source : p.source)
      if (source >= 0)
        return false;
    return true;
  };
  TORCH_CHECK(none(infinity::qwen35_shared_prefixes(input, false)), "Disabled plan shared rows");
  auto media = input;
  media.audios.emplace_back();
  TORCH_CHECK(none(infinity::qwen35_shared_prefixes(media)), "Media rows must not share");
  auto device_only = input;
  device_only.host_ids = at::Tensor();
  TORCH_CHECK(none(infinity::qwen35_shared_prefixes(device_only)),
              "Rows without host ids must not share");
}

/// Off CUDA the suffix linear plans fall back to ATen linear, which must not see an undefined bias.
void plan_fallback_without_bias(const c10::Device& device) {
  infinity::PrefixLinearPlans plans;
  auto x = at::randn({5, 16}), weight = at::randn({8, 16});
  auto actual = plans.forward(x.to(device), weight.to(device), at::Tensor(), 37);
  TORCH_CHECK(relative(actual, at::linear(x, weight)) < 1e-5,
              "Prefix linear fallback without bias differs from linear");
}

/// Batched rows with a 70-token common prefix must match the rows run alone, for causal and
/// noncausal full attention ahead of the gated-delta layer. Noncausal document states depend on
/// each row's own later tokens, so those rows must not share their recurrence. Prefix-cache
/// checkpoints and hits must reproduce uncached outputs.
void batched_rows_match_single_rows(const c10::Device& device) {
  using namespace infinity;
  Options cfg;
  cfg.values = {{"model_type", "qwen3_5"},
                {"hidden_size", "16"},
                {"num_attention_heads", "2"},
                {"num_key_value_heads", "1"},
                {"head_dim", "8"},
                {"num_hidden_layers", "2"},
                {"max_position_embeddings", "128"},
                {"rope_parameters.partial_rotary_factor", ".5"},
                {"linear_num_key_heads", "1"},
                {"linear_num_value_heads", "1"},
                {"layer_types.0", "full_attention"},
                {"layer_types.1", "linear_attention"}};
  Weights weights;
  auto put = [&](const std::string& name, std::initializer_list<int64_t> shape, bool zero = false) {
    weights[name] = zero ? at::zeros(shape) : at::randn(shape) * .2;
  };
  put("model.embed_tokens.weight", {32, 16});
  put("model.norm.weight", {16}, true);
  for (int i = 0; i < 2; ++i) {
    auto p = "model.layers." + std::to_string(i) + ".";
    put(p + "input_layernorm.weight", {16}, true);
    put(p + "post_attention_layernorm.weight", {16}, true);
    put(p + "mlp.gate_proj.weight", {24, 16});
    put(p + "mlp.up_proj.weight", {24, 16});
    put(p + "mlp.down_proj.weight", {16, 24});
    if (i == 0) {
      p += "self_attn.";
      put(p + "q_proj.weight", {32, 16});
      put(p + "k_proj.weight", {8, 16});
      put(p + "v_proj.weight", {8, 16});
      put(p + "o_proj.weight", {16, 16});
      put(p + "q_norm.weight", {8}, true);
      put(p + "k_norm.weight", {8}, true);
    } else {
      p += "linear_attn.";
      put(p + "in_proj_qkv.weight", {384, 16});
      put(p + "in_proj_z.weight", {128, 16});
      put(p + "in_proj_a.weight", {1, 16});
      put(p + "in_proj_b.weight", {1, 16});
      put(p + "conv1d.weight", {384, 1, 4});
      put(p + "A_log", {1});
      put(p + "dt_bias", {1});
      weights[p + "norm.weight"] = at::ones({128});
      put(p + "out_proj.weight", {16, 128});
    }
  }
  std::vector<int64_t> common;
  for (int64_t t = 0; t < 70; ++t)
    common.push_back(1 + t % 29);
  std::vector<std::vector<int64_t>> rows{common, common};
  rows[0].push_back(30);
  rows[1].push_back(31);
  rows[1].push_back(5);
  auto pack = [](const std::vector<std::vector<int64_t>>& sequences, std::vector<int32_t>& ends) {
    std::vector<int64_t> ids, positions;
    ends = {0};
    for (const auto& sequence : sequences) {
      for (size_t t = 0; t < sequence.size(); ++t) {
        ids.push_back(sequence[t]);
        positions.push_back(int64_t(t));
      }
      ends.push_back(int32_t(ids.size()));
    }
    auto host_ids = at::tensor(ids, at::TensorOptions().dtype(at::kLong));
    auto host_positions = at::tensor(positions, at::TensorOptions().dtype(at::kLong));
    return std::pair{host_ids, host_positions};
  };
  for (bool causal : {true, false}) {
    auto options = cfg;
    if (!causal)
      options.values["_decision_attention_mode"] = "noncausal_full_attention";
    Weights loader;
    for (const auto& [name, value] : weights)
      loader[name] = value.to(device);
    auto model = create_qwen35(options, loader, device, at::kFloat);
    model->ready();
    auto packed = [&](const std::vector<std::vector<int64_t>>& sequences,
                      std::vector<int32_t>& ends) {
      auto [ids, positions] = pack(sequences, ends);
      PackedInput input{ids.to(device),
                        at::zeros_like(ids).to(device),
                        positions.to(device),
                        at::tensor(ends, at::TensorOptions().dtype(at::kInt)).to(device),
                        ends.data(),
                        int64_t(sequences.size()),
                        int64_t(sequences.back().size())};
      input.host_ids = ids;
      input.host_positions = positions;
      return input;
    };
    auto run = [&](const std::vector<std::vector<int64_t>>& sequences) {
      std::vector<int32_t> ends;
      return model->forward(packed(sequences, ends)).to(at::kCPU);
    };
    auto batched = run(rows);
    auto single = at::cat({run({rows[0]}), run({rows[1]})}, 0);
    const auto error = relative(batched, single);
    TORCH_CHECK(error < 1e-4,
                "Batched Qwen3.5 rows differ from single rows: causal=",
                causal,
                " error=",
                error);
    std::vector<int32_t> ends;
    check_prefix_cache(*model, packed(rows, ends));
  }
}
}

int main(int argc, char** argv) {
  const c10::Device device(argc > 1 ? argv[1] : "cpu");
  if (device.is_mps() && !at::hasMPS()) {
    std::cout << "Qwen3.5 chunked gated delta MPS test skipped: no MPS device" << std::endl;
    return 77;
  }
  at::manual_seed(20261208);
  for (bool correlated : {false, true})
    recurrence_matches_sequential(device, correlated);
  shared_prefix_plan();
  plan_fallback_without_bias(device);
  batched_rows_match_single_rows(device);
  std::cout << "Qwen3.5 chunked gated delta matches the sequential recurrence on " << device
            << '\n';
}
