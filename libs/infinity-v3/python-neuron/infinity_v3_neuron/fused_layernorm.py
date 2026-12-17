"""Fused residual + post-LayerNorm for BERT-family encoders (BertSelfOutput / BertOutput and their RoBERTa /
XLM-RoBERTa copies): ``LayerNorm(dense(h) + input)`` runs the dense projection in the compiler's graph and the residual
add + LayerNorm in one NKI kernel (``kernels/res_ln.py``: DMA-engine add, bn_stats / bn_aggr statistics in fp32).

``patch_layernorm(model)`` patches every supported module in place and returns the number patched. Shapes the kernel
does not take (rows not a multiple of 128 * LNC, non-bfloat16, training) use the original forward.
"""
import os
import types
from typing import Any

P = 128
_OPS: dict = {}
PATCHED_ATTR = "_infinity_res_ln"


def _lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1") or "1")


def register_ops() -> dict:
    """Register ``infinity_neuron::res_ln`` (needs nki and torch-neuronx); idempotent."""
    if _OPS:
        return _OPS
    import torch
    from torch_neuronx import nki_op

    from .kernels.res_ln import res_ln_kernel

    # real annotations: nki_op infers the schema from them (no `from __future__ import annotations` here)
    @nki_op("infinity_neuron::res_ln", mutates_args={})
    def res_ln(x: torch.Tensor, r: torch.Tensor, g: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        lnc = _lnc()
        return (res_ln_kernel[lnc] if lnc > 1 else res_ln_kernel)(x, r, g, b, eps, True)

    _OPS["res_ln"] = res_ln
    return _OPS


def _output_classes() -> tuple:
    classes = []
    for module, names in (("transformers.models.bert.modeling_bert", ("BertSelfOutput", "BertOutput")),
                          ("transformers.models.roberta.modeling_roberta", ("RobertaSelfOutput", "RobertaOutput")),
                          ("transformers.models.xlm_roberta.modeling_xlm_roberta",
                           ("XLMRobertaSelfOutput", "XLMRobertaOutput"))):
        try:
            mod = __import__(module, fromlist=list(names))
        except ImportError:
            continue
        classes += [getattr(mod, n) for n in names if hasattr(mod, n)]
    return tuple(classes)


def _forward(self, hidden_states, input_tensor):
    import torch
    x = self.dropout(self.dense(hidden_states))
    rows = x.numel() // x.shape[-1]
    if (self.training or x.dtype != torch.bfloat16 or x.device.type == "cpu" or rows % (P * _lnc())
            or self.LayerNorm.weight is None or self.LayerNorm.bias is None):
        return self.LayerNorm(x + input_tensor)
    H = x.shape[-1]
    g = self.LayerNorm.weight.to(x.dtype).expand(P, H).contiguous()
    b = self.LayerNorm.bias.to(x.dtype).expand(P, H).contiguous()
    y = _OPS["res_ln"](x.reshape(rows, H), input_tensor.reshape(rows, H).to(x.dtype), g, b,
                       float(self.LayerNorm.eps))
    return y.view(x.shape)


def patch_layernorm(model: Any) -> int:
    classes = _output_classes()
    if not classes:
        return 0
    register_ops()
    n = 0
    for module in model.modules():
        if isinstance(module, classes) and not getattr(module, PATCHED_ATTR, False):
            module.forward = types.MethodType(_forward, module)
            setattr(module, PATCHED_ATTR, True)
            n += 1
    return n
