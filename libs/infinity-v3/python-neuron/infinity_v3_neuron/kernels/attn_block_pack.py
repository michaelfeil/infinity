# source: build/torch-neuron/attn_block_pack.py (https://huggingface.co/kernels/jburtoft/gte-encoder-neuron-kernels,
#   Apache-2.0, same author); modified: separate q / k / v weights (BERT layout), RoPE optional (natural feature order
#   without it).
"""Host-side weight packing for attn_block (pure NumPy; no torch or NKI import).

pack_block(wq, bq, wk, bk, wv, bv, wo, bo, g, b, scale) takes nn.Linear weights [out, in] / biases [out] of the
query / key / value / attention output dense layers and the post-LayerNorm weight / bias, and returns the kernel inputs
as fp32 NumPy arrays (cast wqk / wv / wo to the model dtype):
  wqk [H, 2H] = [Wq^T * scale | Wk^T],  bqk [128, 2H/128] (bqk[p, c] = [bq * scale | bk][128 c + p]),
  wv / wo [H, H] (transposed), bv / bo / g / b [128, H] broadcast.
``scale`` = 1/sqrt(head_dim) (0.125 for 64: a power of two, so the fold is exact in bf16). For head dim 32 pass
``scale=1.0``: 1/sqrt(32) is not exact in bf16, so attn_block_d32_kernel applies it to the fp32 scores instead; the
natural feature order then puts heads 4c .. 4c + 3 in feature group c (the four-head row tiling).
With ``cos`` / ``sin`` ([L, 64] RoPE tables) the q / k features are lane-permuted for attn_block_rope_kernel and
``cs`` [2, 128, L] is returned too; without them the natural order is kept (feature group c = heads 2c, 2c + 1).
"""
import numpy as np

P = 128
D = 64
HALF = 32
QUAD = P // HALF


def lane_perm(NH):
    """perm[g*128 + l] = feature index (within one projection) for lane group g = j*2 + par (RoPE kernel only)."""
    NQ = NH // QUAD
    perm = np.zeros(NH * D, np.int64)
    for j in range(NQ):
        for par in range(2):
            g = j * 2 + par
            for bq in range(QUAD):
                h = j * QUAD + bq
                for i in range(HALF):
                    perm[g * P + bq * HALF + i] = h * D + par * HALF + i
    return perm


def pack_block(wq, bq, wk, bk, wv, bv, wo, bo, g, b, scale, cos=None, sin=None):
    f = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    wq, bq, wk, bk, wv, bv, wo, bo, g, b = (f(a) for a in (wq, bq, wk, bk, wv, bv, wo, bo, g, b))
    H = wq.shape[1]
    out = {}
    if cos is not None:
        perm = lane_perm(H // D)
        wq, bq, wk, bk = wq[perm], bq[perm], wk[perm], bk[perm]
        lane_freq = np.arange(P) % HALF
        out["cs"] = np.stack([f(cos)[:, lane_freq].T, f(sin)[:, lane_freq].T]).astype(np.float32)
    wqk = np.concatenate([wq * np.float32(scale), wk], 0).T.copy()                       # [H, 2H]
    bqk = np.concatenate([bq * np.float32(scale), bk]).reshape(-1, P).T.copy()            # [128, 2H/128]
    bc = lambda v: np.ascontiguousarray(np.tile(v[None, :], (P, 1)))  # noqa: E731
    out.update(wqk=wqk, bqk=bqk.astype(np.float32), wv=wv.T.copy(), bv=bc(bv), wo=wo.T.copy(), bo=bc(bo),
               g=bc(g), b=bc(b))
    return out
