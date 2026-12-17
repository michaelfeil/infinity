"""Fused MLP + residual + post-LayerNorm for BERT-family encoders (BertLayer and its RoBERTa / XLM-RoBERTa copies):
``layer_output = BertOutput(BertIntermediate(attention_output), attention_output)`` =
``LayerNorm(x + Wo(gelu(Wi x + bi)) + bo)`` runs as one NKI kernel (``kernels/mlp_ln.py``: resident or streamed
weights, bias + GELU fused into the up-projection PSUM eviction, fp32 residual and LayerNorm statistics).

    from infinity_v3_neuron.fused_mlp import patch_mlp
    patch_mlp(model)            # before torch.compile(..., backend="neuron"); returns the number of layers patched

The layer's ``feed_forward_chunk`` is replaced; the original runs (and with it a res_ln-patched BertOutput, see
fused_layernorm) when the kernel cannot take the call: training, non-bfloat16, a CPU tensor, rows (B * L) not a
multiple of 128 * LNC, or an input that is not [B, L, H]. When the kernel runs it supersedes the res_ln patch of that
layer's BertOutput (BertSelfOutput keeps res_ln). Only layers with hidden and intermediate sizes that are multiples of
128, an exact-erf GELU (``hidden_act`` "gelu" / "gelu_python") or a tanh GELU ("gelu_new" / "gelu_pytorch_tanh"),
bfloat16 weights and an affine LayerNorm are patched.

Weights are packed once at patch time (Wi^T [H, I], Wo^T [I, H] in the model dtype; biases / LayerNorm parameters in
fp32 pre-broadcast) as buffers of the layer's ``output`` module, so ``model.to(device)`` moves them.

``reference=True`` patches with a pure-torch implementation of the kernel's math on the packed buffers (any shape,
dtype and device), used to test the integration on CPU.
"""
import os
import types
from typing import Any

P = 128
PATCHED_ATTR = "_infinity_fused_mlp"
_OPS: dict = {}
# activation class name -> kernel act code (0 exact erf GELU, 1 tanh GELU)
_ACT_CODES = {"GELUActivation": 0, "NewGELUActivation": 1, "GELUTanh": 1, "PytorchGELUTanh": 1}


def _lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1") or "1")


def register_ops() -> dict:
    """Register ``infinity_neuron::mlp_ln`` (exact GELU) and ``mlp_ln_tanh`` (needs nki and torch-neuronx);
    idempotent."""
    if _OPS:
        return _OPS
    import torch
    from torch_neuronx import nki_op

    from .kernels.mlp_ln import mlp_ln_kernel, mlp_ln_stream_kernel, mlp_weights_fit

    def run(x, wiT, bi, woT, bo, g, b, eps, act):
        K, I = wiT.shape
        kernel = mlp_ln_kernel if mlp_weights_fit(K, I, wiT.element_size()) else mlp_ln_stream_kernel
        lnc = _lnc()
        return (kernel[lnc] if lnc > 1 else kernel)(x, wiT, bi, woT, bo, g, b, eps, act)

    # real annotations: nki_op infers the schema from them (no `from __future__ import annotations` here)
    @nki_op("infinity_neuron::mlp_ln", mutates_args={})
    def mlp_ln(x: torch.Tensor, wiT: torch.Tensor, bi: torch.Tensor, woT: torch.Tensor, bo: torch.Tensor,
               g: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        """LayerNorm(x + gelu(x Wi^T + bi) Wo^T + bo) * g + b, exact GELU. x [R, H]; R % (128 * LNC) == 0."""
        return run(x, wiT, bi, woT, bo, g, b, eps, 0)

    @nki_op("infinity_neuron::mlp_ln_tanh", mutates_args={})
    def mlp_ln_tanh(x: torch.Tensor, wiT: torch.Tensor, bi: torch.Tensor, woT: torch.Tensor, bo: torch.Tensor,
                    g: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        """As mlp_ln with the tanh GELU approximation."""
        return run(x, wiT, bi, woT, bo, g, b, eps, 1)

    _OPS[0] = mlp_ln
    _OPS[1] = mlp_ln_tanh
    return _OPS


def _layer_classes() -> tuple:
    classes = []
    for module, name in (("transformers.models.bert.modeling_bert", "BertLayer"),
                         ("transformers.models.roberta.modeling_roberta", "RobertaLayer"),
                         ("transformers.models.xlm_roberta.modeling_xlm_roberta", "XLMRobertaLayer")):
        try:
            mod = __import__(module, fromlist=[name])
        except ImportError:  # pragma: no cover - a transformers build without the model
            continue
        if hasattr(mod, name):
            classes.append(getattr(mod, name))
    return tuple(classes)


def act_code(intermediate: Any) -> int | None:
    """Kernel activation code of a BertIntermediate (0 exact GELU, 1 tanh GELU), None if unsupported."""
    fn = getattr(intermediate, "intermediate_act_fn", None)
    return _ACT_CODES.get(type(fn).__name__)


def _supported(layer: Any, reference: bool) -> bool:
    inter, out = getattr(layer, "intermediate", None), getattr(layer, "output", None)
    if inter is None or out is None or not hasattr(inter, "dense") or not hasattr(out, "LayerNorm"):
        return False
    if act_code(inter) is None or out.LayerNorm.weight is None or out.LayerNorm.bias is None:
        return False
    if inter.dense.bias is None or out.dense.bias is None:
        return False
    if reference:
        return True
    import torch
    I, H = inter.dense.weight.shape
    return H % P == 0 and I % P == 0 and inter.dense.weight.dtype == torch.bfloat16


def pack_up_bias(bias: Any) -> Any:
    """Up-projection bias [I] -> [128, I/128] fp32 with out[p, t] = bias[128 t + p] (one column per I tile; the
    kernel layout). For I not a multiple of 128 (reference mode only) -> [1, I]."""
    bias = bias.detach().cpu().float()
    I = bias.shape[0]
    if I % P:
        return bias.reshape(1, I).contiguous()
    return bias.reshape(I // P, P).t().contiguous()


def unpack_up_bias(bi: Any) -> Any:
    """Inverse of pack_up_bias -> [I]."""
    return bi.reshape(-1) if bi.shape[0] == 1 else bi.t().reshape(-1)


def pack_mlp(layer: Any) -> dict:
    """Kernel inputs from a BertLayer's intermediate / output modules (CPU tensors): wiT [H, I], woT [I, H] (weight
    dtype), bi [128, I/128] fp32 (pack_up_bias), bo / g / b [128, H] fp32."""
    inter, out = layer.intermediate, layer.output
    f = lambda t: t.detach().cpu()  # noqa: E731
    wi, wo = f(inter.dense.weight), f(out.dense.weight)
    H = wi.shape[1]
    bc = lambda v: f(v).float().reshape(1, H).expand(P, H).contiguous()  # noqa: E731
    return {"wiT": wi.t().contiguous(), "woT": wo.t().contiguous(), "bi": pack_up_bias(inter.dense.bias),
            "bo": bc(out.dense.bias), "g": bc(out.LayerNorm.weight), "b": bc(out.LayerNorm.bias)}


def _buffers(layer):
    out = layer.output
    return (out._fm_wiT, out._fm_bi, out._fm_woT, out._fm_bo, out._fm_g, out._fm_b)


def mlp_ref(x, wiT, bi, woT, bo, g, b, eps, act):
    """Torch reference of the kernel on the packed inputs: x [R, H] -> [R, H] in x's dtype (fp32 math; the GELU
    output is rounded to x's dtype like the kernel's bf16 intermediate)."""
    import torch
    F = torch.nn.functional
    z = x.float() @ wiT.float() + unpack_up_bias(bi).float()
    h = F.gelu(z, approximate="tanh" if act == 1 else "none").to(x.dtype)
    s = x.float() + h.float() @ woT.float() + bo[0].float()
    return F.layer_norm(s, (s.shape[-1],), g[0].float(), b[0].float(), eps).to(x.dtype)


def _feed_forward(self, attention_output):
    import torch
    mode = getattr(self, PATCHED_ATTR)
    x = attention_output
    H = x.shape[-1]
    rows = x.numel() // H
    if self.training or x.dim() != 3 or (mode == "kernel" and (
            x.dtype != torch.bfloat16 or x.device.type == "cpu" or rows % (P * _lnc()))):
        return self._infinity_original_ffn(attention_output)
    eps = float(self.output.LayerNorm.eps)
    act = self._infinity_mlp_act          # fixed at patch time (a plain int under torch.compile)
    args = (x.reshape(rows, H),) + _buffers(self) + (eps,)
    if mode == "reference":
        y = mlp_ref(*args, act)
    else:
        y = _OPS[act](*args)
    return y.view(x.shape)


def patch_mlp(model: Any, reference: bool = False) -> int:
    """Patch the MLP half of every supported BERT / RoBERTa / XLM-RoBERTa layer of ``model`` in place; returns the
    number of layers patched. Idempotent."""
    classes = _layer_classes()
    if not classes:
        return 0
    if not reference:
        register_ops()
    n = 0
    for layer in model.modules():
        if not isinstance(layer, classes):
            continue
        if hasattr(layer, PATCHED_ATTR):
            n += 1
            continue
        if not _supported(layer, reference):
            continue
        pk = pack_mlp(layer)
        dev = layer.output.dense.weight.device
        for key, value in pk.items():
            layer.output.register_buffer("_fm_" + key, value.to(dev), persistent=False)
        layer._infinity_original_ffn = layer.feed_forward_chunk
        layer._infinity_mlp_act = act_code(layer.intermediate)
        setattr(layer, PATCHED_ATTR, "reference" if reference else "kernel")
        layer.feed_forward_chunk = types.MethodType(_feed_forward, layer)
        n += 1
    return n


def unpatch_mlp(model: Any) -> None:
    """Restore the original feed-forward and drop the packed buffers."""
    for layer in model.modules():
        if hasattr(layer, PATCHED_ATTR):
            del layer.feed_forward_chunk          # instance attribute -> the class method again
            del layer._infinity_original_ffn
            del layer._infinity_mlp_act
            delattr(layer, PATCHED_ATTR)
            for key in ("wiT", "bi", "woT", "bo", "g", "b"):
                delattr(layer.output, "_fm_" + key)
