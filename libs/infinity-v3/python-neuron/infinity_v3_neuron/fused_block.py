"""Fused attention block for BERT-family encoders (BertAttention = BertSelfAttention + BertSelfOutput, and the RoBERTa /
XLM-RoBERTa copies): ``LayerNorm(x + Wo(attention(Wq x + bq, Wk x + bk, Wv x + bv)) + bo)`` runs as one NKI kernel
(``kernels/attn_block.py``: q / k / v projections, key-padding masked softmax attention, output projection, residual
and post-LayerNorm; no RoPE, absolute position embeddings are added in the embeddings).

    from infinity_v3_neuron.fused_block import patch_block
    patch_block(model)          # before torch.compile(..., backend="neuron"); returns the number of modules patched

The attention module's ``forward`` is replaced; the original forward runs (and with it the fused_attention /
fused_layernorm patches of its children, if any) when the kernel cannot take the call: training, cache /
cross-attention inputs, attention probabilities requested, a non-tensor mask, non-bfloat16, a CPU tensor, a
sequence length outside BLOCK_LENGTHS (the 64-token bucket falls back) or a batch not divisible by LNC. When the
kernel runs it supersedes fused_attention on ``self.self`` and res_ln on ``self.output`` of that layer.

The mask is the model's 4-D attention mask (or None); its key-padding vector (fused_attention.key_valid) becomes the
additive key bias kb [B, L] = 0 / -32768 (fused_attention.key_bias, exact in bf16), with tensor ops only
(fullgraph-compilable). Head dim 64: the 1/sqrt(64) = 1/8 score scale is folded into Wq / bq at pack time (exact: a
power of two). Head dim 32 (bge-small, all-MiniLM-L6, ms-marco-MiniLM; ``infinity_neuron::attn_block_d32``): 1/sqrt(32)
is not exact in bf16, so Wq / bq are packed unscaled and the kernel applies the scale to the fp32 scores inside the
softmax exp.

Weights are packed once at patch time (kernels/attn_block_pack.pack_block) as buffers of the attention module, so
``model.to(device)`` moves them. Only modules with head dim 64 or 32, hidden size a multiple of 128 and bfloat16
weights are patched for the kernel.

``reference=True`` patches with a pure-torch implementation of the kernel's math on the packed buffers (any head count
and hidden size, any dtype and device), used to test the integration on CPU.
"""
import os
import types
from typing import Any

P = 128
D = 64
D32 = 32
HEAD_DIMS = (D32, D)
BLOCK_LENGTHS = (128, 256, 384, 512)
PATCHED_ATTR = "_infinity_fused_block"
_OPS: dict = {}
_BUF = ("wqk", "bqk", "wv", "bv", "wo", "bo", "g", "b")


def _lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1") or "1")


def register_ops() -> dict:
    """Register ``infinity_neuron::attn_block`` (head dim 64) and ``attn_block_d32`` (head dim 32) (needs nki and
    torch-neuronx); idempotent."""
    if _OPS:
        return _OPS
    import torch
    from torch_neuronx import nki_op

    from .kernels.attn_block import attn_block_d32_kernel, attn_block_kernel

    # real annotations: nki_op infers the schema from them (no `from __future__ import annotations` here)
    @nki_op("infinity_neuron::attn_block", mutates_args={})
    def attn_block(x: torch.Tensor, wqk: torch.Tensor, bqk: torch.Tensor, wv: torch.Tensor, bv: torch.Tensor,
                   wo: torch.Tensor, bo: torch.Tensor, g: torch.Tensor, b: torch.Tensor, kb: torch.Tensor,
                   eps: float) -> torch.Tensor:
        """LayerNorm(x + Wo attention(q, k, v; kb) + bo) * g + b. x [B*L, H] bf16, kb [B, L] bf16 -> [B*L, H]."""
        lnc = _lnc()
        kernel = attn_block_kernel[lnc] if lnc > 1 else attn_block_kernel   # callers ensure B % LNC == 0
        return kernel(x, wqk, bqk, wv, bv, wo, bo, g, b, kb, eps)

    @nki_op("infinity_neuron::attn_block_d32", mutates_args={})
    def attn_block_d32(x: torch.Tensor, wqk: torch.Tensor, bqk: torch.Tensor, wv: torch.Tensor, bv: torch.Tensor,
                       wo: torch.Tensor, bo: torch.Tensor, g: torch.Tensor, b: torch.Tensor, kb: torch.Tensor,
                       eps: float) -> torch.Tensor:
        """attn_block for head dim 32 (wqk / bqk packed with q unscaled; the kernel applies 32 ** -0.5)."""
        lnc = _lnc()
        kernel = attn_block_d32_kernel[lnc] if lnc > 1 else attn_block_d32_kernel
        return kernel(x, wqk, bqk, wv, bv, wo, bo, g, b, kb, eps)

    _OPS["attn_block"] = attn_block
    _OPS["attn_block_d32"] = attn_block_d32
    return _OPS


def op_name(head_dim: int) -> str:
    """Kernel op key for a head dim (64 -> "attn_block", 32 -> "attn_block_d32")."""
    return "attn_block" if head_dim == D else "attn_block_d32"


def pack_scale(head_dim: int) -> float:
    """Scale folded into Wq / bq at pack time: head_dim ** -0.5 at 64 (exact in bf16), 1.0 at 32 (the d32 kernel
    scales the fp32 scores itself)."""
    return 1.0 if head_dim == D32 else float(head_dim) ** -0.5


def score_scale(head_dim: int) -> float:
    """Scale the kernel (and block_ref) applies to the scores: 1.0 at 64 (folded into Wq), 32 ** -0.5 at 32."""
    return float(head_dim) ** -0.5 if head_dim == D32 else 1.0


def _attention_classes() -> tuple:
    classes = []
    for module, name in (("transformers.models.bert.modeling_bert", "BertAttention"),
                         ("transformers.models.roberta.modeling_roberta", "RobertaAttention"),
                         ("transformers.models.xlm_roberta.modeling_xlm_roberta", "XLMRobertaAttention")):
        try:
            mod = __import__(module, fromlist=[name])
        except ImportError:  # pragma: no cover - a transformers build without the model
            continue
        if hasattr(mod, name):
            classes.append(getattr(mod, name))
    return tuple(classes)


def _supported(module: Any, reference: bool) -> bool:
    if getattr(module, "is_cross_attention", False):
        return False
    sa, so = getattr(module, "self", None), getattr(module, "output", None)
    if sa is None or so is None or not all(hasattr(sa, n) for n in ("query", "key", "value")):
        return False
    if getattr(sa, "is_causal", False) or getattr(sa, "is_decoder", False):
        return False
    if getattr(sa, "position_embedding_type", "absolute") != "absolute":
        return False
    if sa.all_head_size != sa.num_attention_heads * sa.attention_head_size:
        return False
    if so.LayerNorm.weight is None or so.LayerNorm.bias is None:
        return False
    if any(m.bias is None for m in (sa.query, sa.key, sa.value, so.dense)):
        return False
    if reference:
        return True
    import torch
    H = sa.query.weight.shape[1]
    return (sa.attention_head_size in HEAD_DIMS and sa.all_head_size == H and H % P == 0
            and sa.query.weight.dtype == torch.bfloat16)


def pack_module(module: Any) -> dict:
    """Kernel inputs (torch CPU tensors) from a BertAttention: wqk [H, 2H], wv / wo [H, H] in the weight dtype; bqk
    [128, 2H/128], bv / bo / g / b [128, H] fp32 (attn_block_pack.pack_block; q weight / bias scaled by
    pack_scale(head_dim): head_dim ** -0.5, or 1.0 at head dim 32). For a hidden size that is not a multiple of
    64 * 2 (reference mode only) bqk is [1, 2H]."""
    import torch

    from .kernels.attn_block_pack import pack_block
    sa, so = module.self, module.output
    f = lambda t: t.detach().float().cpu().numpy()  # noqa: E731
    scale = pack_scale(sa.attention_head_size)
    H = sa.query.weight.shape[1]
    if (2 * H) % P:
        import numpy as np
        wq, bq = f(sa.query.weight), f(sa.query.bias)
        pk = {"wqk": np.concatenate([wq * np.float32(scale), f(sa.key.weight)], 0).T.copy(),
              "bqk": np.concatenate([bq * np.float32(scale), f(sa.key.bias)])[None, :].copy(),
              "wv": f(sa.value.weight).T.copy(), "wo": f(so.dense.weight).T.copy()}
        for k, v in (("bv", sa.value.bias), ("bo", so.dense.bias), ("g", so.LayerNorm.weight),
                     ("b", so.LayerNorm.bias)):
            pk[k] = np.tile(f(v)[None, :], (P, 1))
    else:
        pk = pack_block(f(sa.query.weight), f(sa.query.bias), f(sa.key.weight), f(sa.key.bias), f(sa.value.weight),
                        f(sa.value.bias), f(so.dense.weight), f(so.dense.bias), f(so.LayerNorm.weight),
                        f(so.LayerNorm.bias), scale)
    dt = sa.query.weight.dtype
    return {k: torch.from_numpy(pk[k]).to(dt if k in ("wqk", "wv", "wo") else torch.float32).contiguous()
            for k in _BUF}


def unpack_cols(t: Any) -> Any:
    """[128, n/128] column-packed vector (t[p, c] = v[128 c + p]) or [1, n] -> [n]."""
    return t.reshape(-1) if t.shape[0] == 1 else t.t().reshape(-1)


def block_ref(x, wqk, bqk, wv, bv, wo, bo, g, b, kb, eps, n_heads, scale=1.0):
    """Torch reference of the kernel on the packed inputs. x [B, L, H]; kb [B, L] -> [B, L, H] in x's dtype.
    ``scale`` multiplies the scores (score_scale(head_dim): 1.0 when it is folded into the packed Wq)."""
    import torch
    from .kernels.attn_short import attn_ref_kb
    H = x.shape[-1]
    dt = x.dtype
    bias = unpack_cols(bqk).float()
    qk = x.float() @ wqk.float() + bias
    q, k = qk[..., :H].to(dt), qk[..., H:].to(dt)
    v = (x.float() @ wv.float() + bv[0].float()).to(dt)
    a = attn_ref_kb(q, k, v, kb, n_heads, scale)
    s = x.float() + a.float() @ wo.float() + bo[0].float()
    return torch.nn.functional.layer_norm(s, (H,), g[0].float(), b[0].float(), eps).to(dt)


def _forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
             cache=None, past_key_values=None, **kwargs):
    import torch

    from . import fused_attention as fa
    mode = getattr(self, PATCHED_ATTR)
    x = hidden_states
    fallback = (self.training or cache is not None or past_key_values is not None or encoder_hidden_states is not None
                or x.dim() != 3 or fa._recording_attentions()
                or (attention_mask is not None and not isinstance(attention_mask, torch.Tensor)))
    if not fallback and mode == "kernel":
        B, L = x.shape[:2]
        fallback = (x.dtype != torch.bfloat16 or x.device.type == "cpu" or L not in BLOCK_LENGTHS
                    or B % _lnc())   # sequences are split across the LNC launch grid
    if fallback:
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        return self._infinity_original_forward(hidden_states, attention_mask=attention_mask,
                                               encoder_hidden_states=encoder_hidden_states,
                                               encoder_attention_mask=encoder_attention_mask, cache=cache, **kwargs)
    B, L, H = x.shape
    kb = fa.key_bias(fa.key_valid(attention_mask, B, L, x.device), x.dtype)
    bufs = tuple(getattr(self, "_fb_" + k) for k in _BUF)
    eps = float(self.output.LayerNorm.eps)
    head_dim = self.self.attention_head_size
    if mode == "reference":
        return block_ref(x, *bufs, kb, eps, self.self.num_attention_heads, score_scale(head_dim)), None
    y = _OPS[op_name(head_dim)](x.reshape(B * L, H), *bufs, kb.contiguous(), eps)
    return y.view(B, L, H), None


def patch_block(model: Any, reference: bool = False) -> int:
    """Patch every supported BERT / RoBERTa / XLM-RoBERTa self-attention block (BertAttention) of ``model`` in place;
    returns the number patched. Idempotent."""
    classes = _attention_classes()
    if not classes:
        return 0
    if not reference:
        register_ops()
    n = 0
    for module in model.modules():
        if not isinstance(module, classes):
            continue
        if hasattr(module, PATCHED_ATTR):
            n += 1
            continue
        if not _supported(module, reference):
            continue
        dev = module.self.query.weight.device
        for key, value in pack_module(module).items():
            module.register_buffer("_fb_" + key, value.to(dev), persistent=False)
        module._infinity_original_forward = module.forward
        setattr(module, PATCHED_ATTR, "reference" if reference else "kernel")
        module.forward = types.MethodType(_forward, module)
        n += 1
    return n


def unpatch_block(model: Any) -> None:
    """Restore the original forwards and drop the packed buffers."""
    for module in model.modules():
        if hasattr(module, PATCHED_ATTR):
            module.forward = module._infinity_original_forward
            del module._infinity_original_forward
            delattr(module, PATCHED_ATTR)
            for key in _BUF:
                delattr(module, "_fb_" + key)
