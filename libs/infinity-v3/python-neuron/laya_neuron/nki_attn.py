"""nkilib attention_cte with per-query KV bounds, for ModernBERT encoder attention (inference only).

Each query i attends to keys j with bound_min[i] <= j < bound_max[i]:
  global layers : [0, n_valid)
  sliding layers: [max(0, i - r), min(n_valid, i + r + 1))   (r = 64; HF band |i - j| <= r)
That expresses key padding and the symmetric band exactly, so no attn_mask is needed.
The bounds path requires scale == 1.0, so the softmax scale is folded into q.
Padded query rows (i >= n_valid) get [0, n_valid) so they stay finite; their outputs are never read.
"""
import os

import torch
from nkilib.core.attention.attention_cte import attention_cte
from torch_neuronx import nki_op
from torch_neuronx.nki_hop import wrap_nki

_LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
_fwd = wrap_nki(attention_cte)


@nki_op("laya_attn::cte_bounds", mutates_args={})
def cte_bounds(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bmin: torch.Tensor,
               bmax: torch.Tensor) -> torch.Tensor:
    """q, k, v [BH, L, d] (q pre-scaled); bmin/bmax [BH, L, 1] fp32. Returns o [BH, L, d]."""
    BH = q.shape[0]
    grid = (_LNC,) if BH % _LNC == 0 else ()
    return _fwd[grid](q, k, v, tp_q=True, tp_k=True, scale=1.0, causal_mask=False,
                      bound_min=bmin, bound_max=bmax)


def bounds(attention_mask, radius, n_heads):
    """attention_mask [n, L] (1 = valid, left-aligned). Returns {'full': (bmin, bmax), 'sliding': ...} [n*H, L, 1]."""
    n, L = attention_mask.shape
    nv = attention_mask.sum(-1, keepdim=True).float()  # [n,1]
    pos = torch.arange(L, device=attention_mask.device, dtype=torch.float32)[None, :]  # [1,L]
    zero = torch.zeros_like(pos).expand(n, L)
    full_max = nv.expand(n, L)
    slo = torch.clamp(pos - radius, min=0.0).expand(n, L)
    shi = torch.minimum(pos + radius + 1, nv)
    pad_q = pos >= nv
    slo = torch.where(pad_q, zero, slo)
    shi = torch.where(pad_q, full_max, shi)

    def rep(t):
        return t[:, None, :, None].expand(n, n_heads, L, 1).reshape(n * n_heads, L, 1).contiguous()
    return {"full_attention": (rep(zero), rep(full_max)), "sliding_attention": (rep(slo), rep(shi))}


def bounds_packed(seg, pos_ids, radius, n_heads):
    """Packed rows: seg [n,L] segment ids (0 = pad, contiguous segments), pos_ids [n,L] position in segment.
    Per-query KV range [start_of_segment, end_of_segment) for global layers, and the band clipped to the segment
    for sliding layers. Padding queries get [0, 1) (finite, never read)."""
    n, L = seg.shape
    idx = torch.arange(L, device=seg.device, dtype=torch.float32)[None, :].expand(n, L)
    start = idx - pos_ids.float()                         # first index of this token's segment
    # segment length: count tokens with the same id (segments are contiguous)
    # segment length without an [n,L,L] tensor: per-segment token counts via scatter_add, gathered back
    nseg = L + 1
    counts = torch.zeros((n, nseg), device=seg.device, dtype=torch.float32).scatter_add_(
        1, seg, torch.ones_like(seg, dtype=torch.float32))
    end = start + torch.gather(counts, 1, seg)
    pad = seg == 0
    start = torch.where(pad, torch.zeros_like(start), start)
    end = torch.where(pad, torch.ones_like(end), end)
    slo = torch.maximum(idx - radius, start)
    shi = torch.minimum(idx + radius + 1, end)
    slo = torch.where(pad, torch.zeros_like(slo), slo)
    shi = torch.where(pad, torch.ones_like(shi), shi)

    def rep(t):
        return t[:, None, :, None].expand(n, n_heads, L, 1).reshape(n * n_heads, L, 1).contiguous()
    return {"full_attention": (rep(start), rep(end)), "sliding_attention": (rep(slo), rep(shi))}


MAX_BH = 512  # attention_cte validates batch (B*H) <= 512 (NCC_INKI016)
MAX_BH_TOKENS = 1 << 21  # B*H*L per call; above this BIR emission fails ("body blob exceeds uint32 offset range")


def attention_bounds(q, k, v, b, scale):
    """q,k,v [n,H,L,D]; b = (bmin, bmax) from `bounds`. Returns [n,H,L,D]. Chunks B*H to <= 512 per call."""
    n, H, L, D = q.shape
    Lk = k.shape[2]
    BH = n * H
    qf, kf, vf = (q * scale).reshape(BH, L, D), k.reshape(BH, Lk, D), v.reshape(BH, Lk, D)
    step = max(1, min(MAX_BH, MAX_BH_TOKENS // max(L, Lk)))
    if BH <= step:
        o = cte_bounds(qf, kf, vf, b[0], b[1])
    else:
        o = torch.cat([cte_bounds(qf[s:s + step], kf[s:s + step], vf[s:s + step],
                                  b[0][s:s + step], b[1][s:s + step]) for s in range(0, BH, step)], 0)
    return o.reshape(n, H, L, D)
