"""Fused ModernBERT encoder layers on Neuron (ModernBertEncoderLayer of transformers ``modeling_modernbert``).

ModernBERT is pre-LN without biases (gte-modernbert-base: ``norm_bias`` / ``attention_bias`` / ``mlp_bias`` False):

    h = x + Wo(attn(rope(Wqkv(attn_norm(x)))))        attn_norm = Identity on layer 0, else LayerNorm (weight only)
    y = h + Wo_mlp(gelu(a) * b),  a, b = Wi(mlp_norm(h)).chunk(2)

:func:`patch_modernbert` replaces ``ModernBertEncoderLayer.forward`` with a token-major version running

* ``block`` (attention half) as one NKI kernel (``kernels/mb_block_ms.py``: 512-token steps of one or more sequences,
  when all rows share one position table; otherwise ``kernels/mb_block.py``): pre-LN + fused Wqkv + RoPE + masked softmax
  attention + Wo + residual. Global layers use the additive key bias (fused_attention.key_bias, rank-1 matmul in the
  kernel); sliding layers the per-query bounds ``|i - j| <= config.sliding_window`` clipped to the real tokens
  (fused_attention.query_bounds, range_select in the kernel). cos / sin come from the layer's ``position_embeddings``
  argument; masks from the layer's ``attention_mask`` (the model's per-layer-type mapping entry) via
  fused_attention.key_valid (eye-masked reduction for banded masks, never torch.diagonal).
* ``mlp`` (MLP half) as one NKI kernel (``kernels/mb_mlp.py``): pre-LN + gated Wi + exact GELU + Wo + residual.

    from infinity_v3_neuron.fused_modernbert import patch_modernbert
    patch_modernbert(model, block=True, mlp=True)     # before torch.compile(..., backend="neuron")

Where the block kernel runs it supersedes fused_attention on that layer's ``attn`` (the module is not called). Each half
falls back to the original computation (``self.attn`` -- itself possibly fused_attention-patched -- and
``self.mlp(self.mlp_norm(h))``) when the kernel cannot take the call: training, attention probabilities requested, a
non-tensor mask, missing position embeddings, non-bfloat16, a CPU tensor; block: sequence length not in
128 / 256 / 384 / 512 or batch not divisible by LNC; mlp: rows (B * L) not a multiple of 128 * LNC (the MLP kernel
has no sequence-length constraint). Only layers with head dim 64, an even head count (even head group), hidden and
intermediate sizes multiples of 128, LayerNorms without bias, Linear layers without bias, exact GELU and bfloat16
weights are patched for the kernels.

Weights are packed once at patch time as non-persistent buffers of the layer (``model.to(device)`` moves them):
Wqkv^T [H, 3H], Wo^T [H, H], Wi^T [H, 2I], Wo_mlp^T [I, H] in the weight dtype; LayerNorm weights fp32 [128, H]
broadcast (layer 0: ones, unused).

``reference=True`` patches with a pure-torch implementation of the kernels' math on the packed buffers (any shape,
dtype and device), used to test the integration on CPU.
"""
import os
import types
from typing import Any

P = 128
D = 64
PATCHED_ATTR = "_infinity_fused_modernbert"
_OPS: dict = {}
_BUF = ("wqkv", "wo", "ga", "wi", "wm", "gm", "rot")
# multi-sequence block kernel (kernels/mb_block_ms.py) for every supported length when all rows share one position
# table: per forward on gte-modernbert-base 22 % / 16 % / 15 % / 12 % faster than mb_block at 128 / 256 / 384 / 512
# tokens; INFINITY_NEURON_MB_MULTISEQ=0 keeps mb_block
_MULTISEQ = os.environ.get("INFINITY_NEURON_MB_MULTISEQ", "1") == "1"


def _ms_lens() -> tuple:
    from .kernels.mb_block_ms import SEQ_LENS
    return SEQ_LENS


def torch_mod():
    import torch
    return torch


def _lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1") or "1")


def register_ops() -> dict:
    """Register ``infinity_neuron::mb_block_global`` / ``mb_block_sliding`` (pre-LN layers), ``mb_block_global_noln`` /
    ``mb_block_sliding_noln`` (layer 0: Identity attn_norm) and ``mb_mlp`` (needs nki and torch-neuronx); idempotent.
    Keys "global", "sliding", "global_noln", "sliding_noln", "mlp". The LN flag is a trace-time constant of the
    kernel, so it is fixed per op rather than passed through the op schema."""
    if _OPS:
        return _OPS
    import torch
    from torch_neuronx import nki_op

    from .kernels.mb_block import mb_block_global_kernel, mb_block_sliding_kernel
    from .kernels.mb_mlp import mb_mlp_kernel

    def grid(kernel):
        lnc = _lnc()
        return kernel[lnc] if lnc > 1 else kernel      # callers ensure B % LNC == 0 / rows % (128 * LNC) == 0

    # real annotations: nki_op infers the schema from them (no `from __future__ import annotations` here)
    def make_block(kernel, name, ln):
        @nki_op("infinity_neuron::" + name, mutates_args={})
        def mb_block(x: torch.Tensor, g: torch.Tensor, wqkv: torch.Tensor, wo: torch.Tensor, cos: torch.Tensor,
                     sin: torch.Tensor, mask: torch.Tensor, eps: float) -> torch.Tensor:
            """x + Wo attn(rope(LN(x) Wqkv^T); mask). x [B*L, H] bf16, cos / sin [B or 1, L, 64] fp32; mask: kb [B, L]
            bf16 (global) or bnd [128, B*nt*2] fp32 (sliding, mb_block.pack_seq_bounds). -> [B*L, H]."""
            return grid(kernel)(x, g, wqkv, wo, cos, sin, mask, eps, ln)
        return mb_block

    for key, kernel in (("global", mb_block_global_kernel), ("sliding", mb_block_sliding_kernel)):
        _OPS[key] = make_block(kernel, "mb_block_" + key, 1)
        _OPS[key + "_noln"] = make_block(kernel, "mb_block_" + key + "_noln", 0)

    from .kernels.mb_block_ms import mb_block_ms_global_kernel, mb_block_ms_sliding_kernel

    def make_block_ms(kernel, name, ln):
        @nki_op("infinity_neuron::" + name, mutates_args={})
        def mb_block_ms(x: torch.Tensor, g: torch.Tensor, wqkv: torch.Tensor, wo: torch.Tensor, cs: torch.Tensor,
                        rot: torch.Tensor, mask: torch.Tensor, eps: float) -> torch.Tensor:
            """Multi-sequence variant of mb_block for L = 128 / 256 (kernels/mb_block_ms.py). cs [2, 128, L] fp32,
            rot [128, 128] bf16 (mb_block_ms.rope_cs / rot_matrix). -> [B*L, H]."""
            return grid(kernel)(x, g, wqkv, wo, cs, rot, mask, eps, ln)
        return mb_block_ms

    for key, kernel in (("global", mb_block_ms_global_kernel), ("sliding", mb_block_ms_sliding_kernel)):
        _OPS["ms_" + key] = make_block_ms(kernel, "mb_block_ms_" + key, 1)
        _OPS["ms_" + key + "_noln"] = make_block_ms(kernel, "mb_block_ms_" + key + "_noln", 0)

    @nki_op("infinity_neuron::mb_mlp", mutates_args={})
    def mb_mlp(x: torch.Tensor, g: torch.Tensor, wi: torch.Tensor, wo: torch.Tensor, eps: float) -> torch.Tensor:
        """x + (gelu(a) * b) Wo^T with a, b = LN(x) Wi^T halves. x [R, H] bf16 -> [R, H]."""
        return grid(mb_mlp_kernel)(x, g, wi, wo, eps)

    _OPS["mlp"] = mb_mlp
    return _OPS


def _layer_class():
    try:
        from transformers.models.modernbert.modeling_modernbert import ModernBertEncoderLayer
    except ImportError:  # pragma: no cover - a transformers build without the model
        return None
    return ModernBertEncoderLayer


# ------------------------------------------------------------------------------------------------ support checks
def _ln_ok(norm: Any) -> bool:
    import torch
    if isinstance(norm, torch.nn.Identity):
        return True
    return isinstance(norm, torch.nn.LayerNorm) and norm.weight is not None and norm.bias is None


def _weights_ok(layer: Any) -> bool:
    """Kernel-mode weight constraints (bfloat16); separate so CPU tests can relax it."""
    import torch
    return layer.attn.Wqkv.weight.dtype == torch.bfloat16


def _device_ok(x: Any) -> bool:
    """Kernel-mode activation constraints (bfloat16 on a Neuron device); separate so CPU tests can relax it."""
    import torch
    return x.dtype == torch.bfloat16 and x.device.type != "cpu"


def block_supported(layer: Any, reference: bool) -> bool:
    attn = getattr(layer, "attn", None)
    if attn is None or not hasattr(attn, "Wqkv") or not hasattr(attn, "Wo"):
        return False
    if attn.Wqkv.bias is not None or attn.Wo.bias is not None or not _ln_ok(layer.attn_norm):
        return False
    if reference:
        return True
    from .kernels import mb_block
    H = attn.Wqkv.weight.shape[1]
    n_heads = layer.config.num_attention_heads
    return (attn.head_dim == D and n_heads * D == H and H % P == 0 and mb_block.head_group(n_heads, P) > 0
            and _weights_ok(layer))


def mlp_supported(layer: Any, reference: bool) -> bool:
    mlp = getattr(layer, "mlp", None)
    if mlp is None or not hasattr(mlp, "Wi") or not hasattr(mlp, "Wo"):
        return False
    if mlp.Wi.bias is not None or mlp.Wo.bias is not None or not _ln_ok(layer.mlp_norm):
        return False
    if type(mlp.act).__name__ != "GELUActivation":   # ACT2FN["gelu"]: exact erf GELU
        return False
    if reference:
        return True
    I2, H = mlp.Wi.weight.shape
    return H % P == 0 and I2 % (2 * P) == 0 and _weights_ok(layer)


# ------------------------------------------------------------------------------------------------ packing
def pack_layer(layer: Any) -> dict:
    """Kernel inputs (torch CPU tensors) of one ModernBertEncoderLayer: wqkv [H, 3H], wo [H, H], wi [H, 2I], wm [I, H]
    (weight dtype, transposed nn.Linear weights); ga / gm [128, H] fp32 (attn_norm / mlp_norm weight broadcast; ones
    for an Identity attn_norm)."""
    import torch
    f = lambda t: t.detach().cpu()  # noqa: E731
    H = layer.attn.Wqkv.weight.shape[1]

    def bc(norm):
        w = getattr(norm, "weight", None)
        v = torch.ones(H) if w is None else f(w).float()
        return v.reshape(1, H).expand(P, H).contiguous()

    return {"wqkv": f(layer.attn.Wqkv.weight).t().contiguous(), "wo": f(layer.attn.Wo.weight).t().contiguous(),
            "ga": bc(layer.attn_norm), "wi": f(layer.mlp.Wi.weight).t().contiguous(),
            "wm": f(layer.mlp.Wo.weight).t().contiguous(), "gm": bc(layer.mlp_norm)}


# ------------------------------------------------------------------------------------------------ torch references
def _ln(x, g, eps):
    import torch
    return torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), g[0].float(), None, eps)


def block_ref(x, g, wqkv, wo, cos, sin, eps, ln, n_heads, kb=None, lo=None, hi=None):
    """Torch reference of mb_block on the packed inputs. x [B, L, H]; cos / sin [B or 1, L, Dh]; kb [B, L] (global) or
    lo / hi [B, L] (sliding). Returns [B, L, H] in x's dtype (fp32 math; bf16 roundings at u, qkv, q' / k', o)."""
    from .kernels import attn_short as K
    dt = x.dtype
    H = x.shape[-1]
    hd = H // n_heads
    u = _ln(x, g, eps).to(dt) if ln else x
    qkv = (u.float() @ wqkv.float()).to(dt)
    q, k = K.rope_ref(qkv, cos, sin, n_heads, scale=hd ** -0.5)
    v = qkv[..., 2 * H:]
    a = K.attn_ref_kb(q, k, v, kb, n_heads) if kb is not None else K.attn_ref(q, k, v, lo, hi, n_heads)
    return (x.float() + a.float() @ wo.float()).to(dt)


def mlp_ref(x, g, wi, wm, eps):
    """Torch reference of mb_mlp on the packed inputs: x [..., H] -> x + (gelu(a) * b) Wo^T in x's dtype."""
    import torch
    dt = x.dtype
    z = _ln(x, g, eps).to(dt).float() @ wi.float()
    a, b = z.chunk(2, dim=-1)
    m = (torch.nn.functional.gelu(a) * b).to(dt)
    return (x.float() + m.float() @ wm.float()).to(dt)


# ------------------------------------------------------------------------------------------------ forward
def _attn_fallback_needed(self, x, attention_mask, position_embeddings) -> bool:
    import torch

    from . import fused_attention as fa
    return (self.training or x.dim() != 3 or position_embeddings is None or fa._recording_attentions()
            or (attention_mask is not None and not isinstance(attention_mask, torch.Tensor)))


def _block(self, x, attention_mask, position_embeddings):
    """The fused attention half, or None when the kernel cannot take the call."""
    from . import fused_attention as fa
    from .kernels import mb_block
    mode = getattr(self, PATCHED_ATTR)
    B, L, H = x.shape
    if mode == "kernel" and (not _device_ok(x) or L not in mb_block.SEQ_LENS or B % _lnc()
                             or mb_block.head_group(self.config.num_attention_heads, L) == 0):
        return None
    cos, sin = position_embeddings
    radius = None if self.attn.sliding_window is None else int(self.config.sliding_window)
    valid = fa.key_valid(attention_mask, B, L, x.device, banded=radius is not None)
    ln = self._infinity_mb_ln
    eps = self._infinity_mb_eps_attn
    g, wqkv, wo = self._mb_ga, self._mb_wqkv, self._mb_wo
    n_heads = self.config.num_attention_heads
    suffix = "" if ln else "_noln"
    # multi-sequence kernel: short rows with one position table for every row (the model's usual case)
    ms = (mode == "kernel" and _MULTISEQ and L in _ms_lens() and cos.shape[0] == 1 and "ms_global" in _OPS)
    if ms:
        from .kernels import mb_block_ms
        cs = mb_block_ms.rope_cs(cos, sin)
        rot = self._mb_rot
    if radius is None:
        kb = fa.key_bias(valid, x.dtype)
        if mode == "reference":
            return block_ref(x, g, wqkv, wo, cos, sin, eps, ln, n_heads, kb=kb)
        if ms:
            y = _OPS["ms_global" + suffix](x.reshape(B * L, H), g, wqkv, wo, cs, rot, kb.contiguous(), eps)
            return y.view(B, L, H)
        y = _OPS["global" + suffix](x.reshape(B * L, H), g, wqkv, wo, cos.float().contiguous(),
                                    sin.float().contiguous(), kb.contiguous(), eps)
        return y.view(B, L, H)
    lo, hi = fa.query_bounds(valid, radius)
    if mode == "reference":
        return block_ref(x, g, wqkv, wo, cos, sin, eps, ln, n_heads, lo=lo, hi=hi)
    if ms:
        y = _OPS["ms_sliding" + suffix](x.reshape(B * L, H), g, wqkv, wo, cs, rot, mb_block.pack_seq_bounds(lo, hi),
                                        eps)
        return y.view(B, L, H)
    y = _OPS["sliding" + suffix](x.reshape(B * L, H), g, wqkv, wo, cos.float().contiguous(), sin.float().contiguous(),
                                 mb_block.pack_seq_bounds(lo, hi), eps)
    return y.view(B, L, H)


def _mlp(self, h):
    """The fused MLP half, or None when the kernel cannot take the call."""
    mode = getattr(self, PATCHED_ATTR)
    H = h.shape[-1]
    rows = h.numel() // H
    if self.training or h.dim() != 3:
        return None
    if mode == "kernel" and (not _device_ok(h) or rows % (P * _lnc())):
        return None
    eps = self._infinity_mb_eps_mlp
    if mode == "reference":
        return mlp_ref(h, self._mb_gm, self._mb_wi, self._mb_wm, eps)
    return _OPS["mlp"](h.reshape(rows, H), self._mb_gm, self._mb_wi, self._mb_wm, eps).view(h.shape)


def _layer_forward(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
    """Token-major ModernBertEncoderLayer.forward with the fused halves (module docstring)."""
    x = hidden_states
    h = None
    if self._infinity_mb_block and not _attn_fallback_needed(self, x, attention_mask, position_embeddings):
        y = _block(self, x, attention_mask, position_embeddings)
        if y is not None:
            h = y
    if h is None:
        attn_output, _ = self.attn(self.attn_norm(x), position_embeddings=position_embeddings,
                                   attention_mask=attention_mask, **kwargs)
        h = x + attn_output
    if self._infinity_mb_mlp:
        y = _mlp(self, h)
        if y is not None:
            return y
    return h + self.mlp(self.mlp_norm(h))


# ------------------------------------------------------------------------------------------------ patching
def patch_modernbert(model: Any, reference: bool = False, block: bool = True, mlp: bool = True,
                     ops: dict | None = None) -> tuple:
    """Patch every supported ModernBertEncoderLayer of ``model`` in place; returns (layers with the fused block,
    layers with the fused MLP). ``ops`` replaces the registered kernel ops (tests); without it and without
    ``reference`` the kernels are registered as torch custom ops (needs nki and torch-neuronx). Idempotent: a patched
    layer keeps its first configuration."""
    cls = _layer_class()
    if cls is None or not (block or mlp):
        return 0, 0
    if ops is not None:
        _OPS.update(ops)
    n_block = n_mlp = 0
    registered = False
    for layer in model.modules():
        if not isinstance(layer, cls):
            continue
        if hasattr(layer, PATCHED_ATTR):
            n_block += int(layer._infinity_mb_block)
            n_mlp += int(layer._infinity_mb_mlp)
            continue
        use_block = bool(block) and block_supported(layer, reference)
        use_mlp = bool(mlp) and mlp_supported(layer, reference)
        if not (use_block or use_mlp):
            continue
        if not reference and ops is None and not registered:
            register_ops()
            registered = True
        dev = layer.attn.Wqkv.weight.device
        for key, value in pack_layer(layer).items():
            layer.register_buffer("_mb_" + key, value.to(dev), persistent=False)
        from .kernels.mb_block_ms import rot_matrix
        layer.register_buffer("_mb_rot", torch_mod().from_numpy(rot_matrix()).to(layer.attn.Wqkv.weight.dtype).to(dev),
                              persistent=False)
        import torch
        layer._infinity_mb_ln = 0 if isinstance(layer.attn_norm, torch.nn.Identity) else 1
        layer._infinity_mb_eps_attn = float(getattr(layer.attn_norm, "eps", 1e-5))
        layer._infinity_mb_eps_mlp = float(layer.mlp_norm.eps)
        layer._infinity_mb_block = use_block
        layer._infinity_mb_mlp = use_mlp
        layer._infinity_original_forward = layer.forward
        setattr(layer, PATCHED_ATTR, "reference" if reference else "kernel")
        layer.forward = types.MethodType(_layer_forward, layer)
        n_block += int(use_block)
        n_mlp += int(use_mlp)
    return n_block, n_mlp


def unpatch_modernbert(model: Any) -> None:
    """Restore the original forwards and drop the packed buffers."""
    for layer in model.modules():
        if hasattr(layer, PATCHED_ATTR):
            del layer.forward                      # instance attribute -> the class method again
            for name in ("_infinity_original_forward", "_infinity_mb_ln", "_infinity_mb_eps_attn",
                         "_infinity_mb_eps_mlp", "_infinity_mb_block", "_infinity_mb_mlp"):
                delattr(layer, name)
            delattr(layer, PATCHED_ATTR)
            for key in _BUF:
                delattr(layer, "_mb_" + key)
