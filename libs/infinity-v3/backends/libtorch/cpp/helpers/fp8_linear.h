/// \file
/// FP8 row quantization, linear operators, and ordinary-GEMM execution sessions.
/// Public wrappers expose eligibility and preserve their documented fallback paths.

#pragma once
#include "helpers/fp8_activation.h"
#include <ATen/ATen.h>
#include <utility>
#include <memory>
#include <optional>

namespace infinity {
/// Whether this native build and GPU support FP8 projections.
bool fp8_device_supported(const c10::Device& device);

// Real rows only: the first dimension is never aligned or padded.
/// Return dynamically quantized activation rows and their per-row scale tensor. The non-CUDA
/// implementation throws; callers must select an eligible execution path first.
std::pair<at::Tensor, at::Tensor> fp8_quantize_rows(const at::Tensor& input);

// Undefined output preserves the original ordinary ATen linear path.
// Bounded model-owned ordinary plans; graph capture never admits a new plan.
class OrdinaryLinearExecutor {
  struct Impl;
  std::shared_ptr<Impl> impl_;

public:
  /// Retains the execution state shared by ordinary linear calls in one session.
  class Session {
    struct State;
    std::shared_ptr<State> state_;
    friend class OrdinaryLinearExecutor;

  public:
    Session() = default;
  };

  OrdinaryLinearExecutor();
  // Request-local snapshot: retains its executor and captures policy, context,
  // stream and handle once. It stores no thread-local guard. Callers must keep
  // the same device, stream and policy while dispatching with it.
  Session prepare(const at::Tensor& input) const;
  /// Attempt a bias-free matrix projection using this session's captured execution context. An
  /// undefined tensor asks the caller to retain its ordinary ATen linear fallback.
  at::Tensor
  forward(const at::Tensor& input, const at::Tensor& weight, const Session& session) const;
  /// Prepare a one-call session and attempt the same qualified ordinary projection.
  at::Tensor forward(const at::Tensor& input, const at::Tensor& weight) const;
};

// Reproduce a column-first scaling epilogue for the selected output columns.
struct Fp8ScaleOrder {
  int64_t column_first_begin = 0, column_first_end = 0;
};

// Checkpoint weights are quantized once, activations once per invocation.
// Attention, normalization, bias and output heads retain their model dtype.
class Fp8Linear {
  at::Tensor matrix_, scales_, unit_;
  at::ScalarType dtype_;
  bool rowwise_;
  bool fast_accum_;
  at::Tensor unscaled_product(const at::Tensor& input) const;
  std::pair<at::Tensor, at::Tensor> forward_gated_quantized_impl(const at::Tensor& input,
                                                                 const at::Tensor& row_scales,
                                                                 Fp8GatedActivation kind,
                                                                 bool gate_first,
                                                                 bool preserve_legacy_scalar) const;

public:
  /// Quantize checkpoint weights once and retain scales for subsequent activation projections.
  explicit Fp8Linear(const at::Tensor& weight);
  /// Quantize activation rows and project them, returning model-dtype rows with optional bias.
  at::Tensor forward(const at::Tensor& input, const at::Tensor& bias = {}) const;
  // Accept the identical rowwise recipe from a fused activation producer.
  at::Tensor forward_quantized(const at::Tensor& input,
                               const at::Tensor& scales,
                               const at::Tensor& bias = {},
                               std::optional<Fp8ScaleOrder> scale_order = std::nullopt) const;
  /// Fuse the projection's FP8 output scaling, one rounded gated activation, and row FP8
  /// quantization without materializing the model-dtype gate/up intermediate. `input` is either
  /// model-dtype rows (quantized once here, matching forward) or prequantized E4M3 rows with
  /// `row_scales`. gate_first selects the original packed gate/up orientation. The projection must
  /// be bias-free; bias, clipping and casts stay outside this boundary.
  std::pair<at::Tensor, at::Tensor> forward_gated_quantized(const at::Tensor& input,
                                                            const at::Tensor& row_scales,
                                                            Fp8GatedActivation kind,
                                                            bool gate_first = true) const;

  /// Legacy gate-first rounded SwiGLU wrapper over forward_gated_quantized, retaining the original
  /// projection boundary and bytes.
  std::pair<at::Tensor, at::Tensor>
  forward_swiglu_quantized(const at::Tensor& input, const at::Tensor& row_scales = {}) const;

  /// Fuse the projection, a unary rounded activation, an optional bias, and row FP8 quantization.
  /// `input` is either model-dtype rows (quantized once here) or prequantized E4M3 rows with
  /// `row_scales`. Bias is added once after the projection's model-dtype rounding.
  std::pair<at::Tensor, at::Tensor> forward_activation_quantized(const at::Tensor& input,
                                                                 const at::Tensor& row_scales,
                                                                 const at::Tensor& bias,
                                                                 Fp8Activation kind) const;

  int64_t input_width() const {
    return matrix_.size(1);
  }

  int64_t output_width() const {
    return matrix_.size(0);
  }

  const at::Tensor& matrix() const {
    return matrix_;
  }

  const at::Tensor& scales() const {
    return scales_;
  }
};
}
