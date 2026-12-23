"""Fused short-row attention for Hugging Face encoders on Neuron (BERT, RoBERTa, XLM-RoBERTa, ModernBERT).

:func:`patch_model` replaces the ``forward`` of every self-attention module of a loaded transformers model with a
token-major version that calls the NKI kernel of :mod:`infinity_v3_neuron.kernels.attn_short` when the shape is
supported, and the module's original ``forward`` otherwise. The kernel takes the projections in the layout the
Linear layers produce ([B, L, H*D]) and returns the input layout of the output projection, so the compiled graph has
no head transposes around the custom call.

    from infinity_v3_neuron.fused_attention import patch_model
    patch_model(model, "bert")          # before torch.compile(..., backend="neuron")

Kernel path (else the original forward runs): bfloat16 activations on a Neuron device, head dim 64 (or 32 for
BERT-style modules), 12 or 16 heads, sequence length 128 / 256 / 384 / 512, eval mode, no cache, attention
probabilities not requested, and a tensor mask (or none).

* BERT / RoBERTa / XLM-RoBERTa (``*SelfAttention``): q, k, v from the separate ``query`` / ``key`` / ``value``
  Linear layers. Head dim 64: q is scaled by ``head_dim ** -0.5`` (0.125: exact in bfloat16) before the kernel.
  Head dim 32 (bge-small, all-MiniLM-L6, ms-marco-MiniLM): 32 ** -0.5 is not exact in bfloat16, so q goes to the
  kernel unscaled and the kernel applies the scale to the fp32 scores (inside the softmax exp). Returns
  ``(attn_output [B, L, H*D], None)`` like the original.
* ModernBERT (``ModernBertAttention``): the fused ``Wqkv`` projection goes to the kernel unchanged; the rotary
  embedding (``position_embeddings`` = (cos, sin), [B or 1, L, D]) is applied inside it. Head dim 64 only. Returns
  ``(out_drop(Wo(attn_output)), None)``.

Masks. The model passes its 4-D mask ([B, 1, L, L]: additive float with 0 = attend, or boolean with True = attend)
or ``None`` (no padding). Key j is a real token iff query j may attend to it, so the key-padding vector is the mask
diagonal; this holds for the full mask and for ModernBERT's sliding-window mask alike. Query bounds are then
``[first real key, last real key + 1)`` for global layers and the window ``|i - j| <= config.sliding_window``
clipped to the same range for ModernBERT local layers (``create_bidirectional_sliding_window_mask`` keeps
``abs(q_idx - kv_idx) <= sliding_window`` with ``sliding_window = local_attention // 2``). Real tokens must be
contiguous within a row (right or left padding, as tokenizers produce). Padding queries get an arbitrary range;
their outputs differ from the original but no real token reads them.

Mask variants (``INFINITY_NEURON_ATTN_MASK``, read by :func:`patch_model`, or its ``mask_mode`` argument):
``kb_accum`` (default) / ``kb_pertile`` (additive key bias kb [B, L] = 0 / -32768 from the key-padding vector, added
inside the QK^T matmul), ``bounds`` (per-query bounds, range_select in the kernel). The key-bias variants serve global
attention (every BERT / RoBERTa / XLM-RoBERTa layer and ModernBERT global layers); ModernBERT sliding-window layers
always use ``bounds``. The key-bias path does not need contiguous real tokens.

``reference=True`` patches with a pure-torch implementation of the same token-major math (any head count, head
dim, dtype and device), used to test the integration on CPU.
"""
from __future__ import annotations

import types
from typing import Any

import torch

try:  # transformers records attention probabilities through module hooks; the kernel does not produce them
    from transformers.utils.output_capturing import _active_collector
except ImportError:  # pragma: no cover - other transformers versions
    _active_collector = None

PATCHED_ATTR = "_infinity_fused_attention"
MASK_ATTR = "_infinity_attn_mask"


def _attention_classes() -> tuple[tuple[type, ...], tuple[type, ...]]:
    bert_style, modern = [], []
    for module_name, names, out in (("transformers.models.bert.modeling_bert", ("BertSelfAttention",), bert_style),
                                    ("transformers.models.roberta.modeling_roberta", ("RobertaSelfAttention",),
                                     bert_style),
                                    ("transformers.models.xlm_roberta.modeling_xlm_roberta",
                                     ("XLMRobertaSelfAttention",), bert_style),
                                    ("transformers.models.modernbert.modeling_modernbert", ("ModernBertAttention",),
                                     modern)):
        try:
            module = __import__(module_name, fromlist=list(names))
        except ImportError:  # pragma: no cover - a transformers build without the model
            continue
        out.extend(getattr(module, n) for n in names if hasattr(module, n))
    return tuple(bert_style), tuple(modern)


def _kernels() -> Any:
    """The kernel module (imports nki when available; the host helpers and references need only torch)."""
    from .kernels import attn_short
    return attn_short


def _recording_attentions() -> bool:
    if _active_collector is None:
        return False
    collected = _active_collector.get()
    return bool(collected) and "attentions" in collected


# ------------------------------------------------------------------------------------------------ masks
def key_valid(attention_mask: Any, batch: int, length: int, device: Any, banded: bool = False) -> torch.Tensor:
    """[B, L] bool, True for real keys, from the mask an attention module receives (see the module docstring).
    A full (non-banded) mask allows the same keys for every query, so query row 0 is the key vector; a banded
    (sliding-window) mask needs its diagonal."""
    if attention_mask is None:
        return torch.ones((batch, length), dtype=torch.bool, device=device)
    mask = attention_mask
    if mask.dim() == 4:
        mask = mask[:, 0]
    if mask.dim() == 3:
        # [B, Lq, L]; a broadcast query dim ([B, 1, L]) is the key vector itself. The diagonal of a banded mask is
        # taken as a masked reduction: torch.diagonal on it hits neuronx-cc 2.29 NCC_IDLO901 (DataLocalityOpt).
        if banded and mask.shape[1] > 1:
            eye = torch.eye(mask.shape[-1], dtype=torch.bool, device=mask.device)
            if mask.dtype == torch.bool:
                mask = (mask & eye).any(-1)
            else:
                mask = torch.where(eye, mask, torch.zeros((), dtype=mask.dtype, device=mask.device)).sum(-1)
        else:
            mask = mask[:, 0, :]
    if mask.dtype == torch.bool:
        return mask.expand(batch, length)
    if not mask.is_floating_point():  # 0 / 1 padding mask
        return (mask != 0).expand(batch, length)
    return (mask > torch.finfo(mask.dtype).min / 2).expand(batch, length)


def query_bounds(valid: torch.Tensor, radius: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-query key bounds (lo, hi) [B, L] fp32 from the key-padding vector ``valid`` [B, L]: the real-token span
    for global attention, intersected with ``[i - radius, i + radius + 1)`` for a sliding window. Empty ranges become
    [0, 1). Tensor ops only (fullgraph-compilable)."""
    return _kernels().row_bounds(valid, radius)


def key_bias(valid: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Additive key bias kb [B, L] (0 real key, -32768 padding; a row without real keys keeps key 0) from the
    key-padding vector ``valid`` [B, L]. Tensor ops only (fullgraph-compilable)."""
    return _kernels().key_bias(valid, dtype)


# ------------------------------------------------------------------------------------------------ forwards
def _kernel_ok(module: Any, hidden_states: torch.Tensor, n_heads: int, head_dim: int, attention_mask: Any,
               reference: bool) -> bool:
    if module.training or _recording_attentions():
        return False
    if attention_mask is not None and not isinstance(attention_mask, torch.Tensor):  # e.g. a flex BlockMask
        return False
    if reference:
        return True
    rope = hasattr(module, "Wqkv")      # ModernBERT: fused rotary embedding (head dim 64 only)
    return (_kernels().supported(n_heads, head_dim, hidden_states.shape[1], rope)
            and hidden_states.dtype == torch.bfloat16 and hidden_states.device.type != "cpu")


def _bert_forward(self, hidden_states, attention_mask=None, cache=None, past_key_values=None, **kwargs):
    """Token-major BertSelfAttention.forward (also RoBERTa / XLM-RoBERTa)."""
    n_heads, head_dim = self.num_attention_heads, self.attention_head_size
    reference = getattr(self, PATCHED_ATTR) == "reference"
    if (cache is not None or past_key_values is not None or kwargs.get("encoder_hidden_states") is not None
            or hidden_states.dim() != 3
            or not _kernel_ok(self, hidden_states, n_heads, head_dim, attention_mask, reference)):
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        return self._infinity_original_forward(hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)
    K = _kernels()
    batch, length = hidden_states.shape[:2]
    if head_dim == K.D32:
        # 32 ** -0.5 is not exact in bfloat16: q stays unscaled, the kernel scales the fp32 scores
        q, scale = self.query(hidden_states), float(self.scaling)
    else:
        q, scale = self.query(hidden_states) * self.scaling, 1.0   # 0.125 for head dim 64: exact in bfloat16
    k = self.key(hidden_states)
    v = self.value(hidden_states)
    valid = key_valid(attention_mask, batch, length, hidden_states.device)
    mode = getattr(self, MASK_ATTR, "bounds")
    if mode != "bounds":
        kb = key_bias(valid, v.dtype)
        if reference:
            return K.attn_ref_kb(q, k, v, kb, n_heads, scale), None
        return K.attn_tt_kb(q, k, v, kb, n_heads, mode), None
    lo, hi = query_bounds(valid)
    if reference:
        out = K.attn_ref(q, k, v, lo, hi, n_heads, scale)
    else:
        out = K.attn_tt(q, k, v, lo, hi, n_heads)
    return out, None


def _modernbert_forward(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
    """Token-major ModernBertAttention.forward with the rotary embedding fused into the kernel."""
    n_heads, head_dim = self.config.num_attention_heads, self.head_dim
    reference = getattr(self, PATCHED_ATTR) == "reference"
    if (position_embeddings is None or hidden_states.dim() != 3
            or not _kernel_ok(self, hidden_states, n_heads, head_dim, attention_mask, reference)):
        return self._infinity_original_forward(hidden_states, position_embeddings=position_embeddings,
                                               attention_mask=attention_mask, **kwargs)
    K = _kernels()
    batch, length = hidden_states.shape[:2]
    qkv = self.Wqkv(hidden_states)                    # [B, L, 3*H*D]
    cos, sin = position_embeddings                    # [B or 1, L, D]
    # local layers: eager / sdpa masks keep |i - j| <= config.sliding_window (self.sliding_window is that + 1, the
    # flash-attention convention)
    radius = None if self.sliding_window is None else int(self.config.sliding_window)
    mode = getattr(self, MASK_ATTR, "bounds")
    if radius is None and mode != "bounds":   # global layer: key-bias masking (sliding layers keep the bounds)
        kb = key_bias(key_valid(attention_mask, batch, length, hidden_states.device), qkv.dtype)
        if reference:
            q, k = K.rope_ref(qkv, cos, sin, n_heads, scale=head_dim ** -0.5)
            out = K.attn_ref_kb(q, k, qkv[..., 2 * n_heads * head_dim:], kb, n_heads)
        else:
            out = K.attn_ttr_kb(qkv, cos, sin, kb, n_heads, mode)
        return self.out_drop(self.Wo(out)), None
    lo, hi = query_bounds(key_valid(attention_mask, batch, length, hidden_states.device, banded=radius is not None),
                          radius)
    if reference:
        q, k = K.rope_ref(qkv, cos, sin, n_heads, scale=head_dim ** -0.5)
        out = K.attn_ref(q, k, qkv[..., 2 * n_heads * head_dim:], lo, hi, n_heads)
    else:
        out = K.attn_ttr(qkv, cos, sin, lo, hi, n_heads)
    return self.out_drop(self.Wo(out)), None


# ------------------------------------------------------------------------------------------------ patching
def _module_supported(module: Any, n_heads: int, head_dim: int, reference: bool, rope: bool = False) -> bool:
    if reference:
        return True
    K = _kernels()
    weight = next(module.parameters(), None)
    head_ok = head_dim == K.D or (head_dim == K.D32 and not rope)
    return head_ok and n_heads in K.HEAD_COUNTS and weight is not None and weight.dtype == torch.bfloat16


def patch_model(model: Any, model_type: str | None = None, reference: bool = False,
                mask_mode: str | None = None) -> bool:
    """Patch the self-attention modules of ``model`` in place; returns whether any module was patched.

    ``mask_mode`` selects the kernel masking variant ("bounds", "kb_pertile", "kb_accum"); default: the
    INFINITY_NEURON_ATTN_MASK environment variable, else "kb_accum" (see the module docstring). It is fixed per module
    at patch time, so set the variable before patching (and before compiling).

    ``model_type`` is the checkpoint's ``config.model_type`` (informational; modules are matched by class).
    Without ``reference`` only modules the kernel can serve (head dim 64, or 32 for BERT-style modules; 12 or 16
    heads; bfloat16 weights) are
    patched and the kernels are registered as torch custom ops (needs nki and torch-neuronx). Patched module names
    are listed in ``patched_modules(model)``. Idempotent."""
    del model_type
    K = _kernels()   # import before any trace
    if mask_mode is None:
        mask_mode = K.mask_mode()
    if mask_mode not in K.MASK_MODES:
        raise ValueError("mask_mode must be one of %s, got %r" % (K.MASK_MODES, mask_mode))
    bert_style, modern = _attention_classes()
    names = []
    for name, module in model.named_modules():
        if hasattr(module, PATCHED_ATTR):
            setattr(module, MASK_ATTR, mask_mode)
            names.append(name)
            continue
        if bert_style and isinstance(module, bert_style):
            if getattr(module, "is_causal", False) or getattr(module, "is_decoder", False):
                continue
            n_heads, head_dim = module.num_attention_heads, module.attention_head_size
            if module.all_head_size != n_heads * head_dim:
                continue
            forward = _bert_forward
        elif modern and isinstance(module, modern):
            n_heads, head_dim = module.config.num_attention_heads, module.head_dim
            forward = _modernbert_forward
        else:
            continue
        if not _module_supported(module, n_heads, head_dim, reference, rope=forward is _modernbert_forward):
            continue
        module._infinity_original_forward = module.forward
        setattr(module, PATCHED_ATTR, "reference" if reference else "kernel")
        setattr(module, MASK_ATTR, mask_mode)
        module.forward = types.MethodType(forward, module)
        names.append(name)
    if names and not reference:
        _kernels().register_ops()
    model.__dict__["_infinity_fused_attention_modules"] = names
    return bool(names)


def patched_modules(model: Any) -> list[str]:
    """Names of the modules :func:`patch_model` patched."""
    return list(model.__dict__.get("_infinity_fused_attention_modules", []))


def unpatch_model(model: Any) -> None:
    """Restore the original forwards."""
    for module in model.modules():
        if hasattr(module, PATCHED_ATTR):
            module.forward = module._infinity_original_forward
            del module._infinity_original_forward
            delattr(module, PATCHED_ATTR)
            if hasattr(module, MASK_ATTR):
                delattr(module, MASK_ATTR)
    model.__dict__.pop("_infinity_fused_attention_modules", None)
