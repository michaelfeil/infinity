"""NKI CPU-simulator correctness of infinity_v3_neuron.kernels.attn_block (nki.simulate, trn2 target).

Skipped unless ``nki`` and ``ml_dtypes`` are importable. The simulator approximates the hardware (it does not check
SBUF / PSUM capacity); hardware runs are the final check.

attn_block_kernel (BERT: no RoPE, key-bias masking, q scale folded into the packed weights) vs a numpy fp32
reference of LayerNorm(x + Wo softmax(q k^T / 8 + mask) v + bo), with the kernel's bf16 roundings of q / k / v,
P and the attention output. Weights are packed with fused_block.pack_block (the same host packing the torch module
uses). Small shapes: H = 256 (4 heads of 64), L in {128, 256, 384, 512}, B in {1, 2, 4}, rows with right padding
(incl. a 1-token row), non-zero biases and LayerNorm affine. BLOCK_FULL=1 adds H = 768 (12 heads) at L = 128 and
512, B = 2.
attn_block_d32_kernel (head dim 32, q packed UNSCALED with pack_block(..., scale=1.0), 32 ** -0.5 applied in the
kernel's exp; four-head row-tiled QK^T): H = 128 (4 heads) at L in {128, 256, 384, 512} and H = 384 (12 heads x 32,
bge-small / MiniLM) at L = 128 / 512, with padding, a launch grid of 2 and a no-scale negative control.
Errors are measured on real (non-padding) query rows.

    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 python -m unittest tests.test_attn_block_sim -v
"""
import math
import os
import unittest

import numpy as np

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")

try:
    import ml_dtypes
    import nki
except ImportError:  # pragma: no cover - environments without the NKI simulator
    nki = ml_dtypes = None

from infinity_v3_neuron.kernels import attn_block as A
from infinity_v3_neuron.kernels.attn_block_pack import pack_block

D = 64
RTOL = 1e-2
ATOL = 2e-2


def make(H, B, L, seed):
    rng = np.random.default_rng(seed)
    f = np.float32
    sc = 1.0 / math.sqrt(H)
    w = {n: (rng.standard_normal((H, H)) * sc * (1.6 if n in ("q", "k") else 1.0)).astype(f) for n in "qkvo"}
    bias = {n: (rng.standard_normal(H) * 0.3).astype(f) for n in "qkvo"}
    g = (1.0 + rng.standard_normal(H) * 0.2).astype(f)
    b = (rng.standard_normal(H) * 0.2).astype(f)
    x = (rng.standard_normal((B * L, H)) * 0.8 + 0.1).astype(ml_dtypes.bfloat16)
    return x, w, bias, g, b


def bf_round(a):
    return a.astype(np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def kb_np(lengths, L):
    kb = np.full((len(lengths), L), A.KB_NEG, np.float32)
    for r, n in enumerate(lengths):
        kb[r, :max(n, 1)] = 0.0
    return kb


def reference(x, w, bias, g, b, lengths, L, eps, rope=None, d=D):
    """Kernel math in numpy fp32 with its bf16 roundings: weights bf16 (q weight / bias pre-scaled by 1/8: exact),
    q / k / v bf16, P = exp(S - max) bf16 (unnormalised), row sum of the bf16 P, o bf16. ``rope`` = (cos, sin)
    [L, 64] applies rotate-half RoPE to q / k (per sequence position). ``d`` = 32: q unscaled, S = (q k^T + kb) *
    32 ** -0.5 in fp32 (the d32 kernel's order)."""
    H = x.shape[1]
    NH = H // d
    B = len(lengths)
    xf = x.astype(np.float32)
    wk, wv, wo = (bf_round(w[n]) for n in ("k", "v", "o"))
    qs = 0.125 if d == D else 1.0
    q = bf_round(xf @ bf_round(w["q"] * qs).T + bias["q"] * qs)
    k = bf_round(xf @ wk.T + bias["k"])
    v = bf_round(xf @ wv.T + bias["v"])
    hm = lambda t: t.reshape(B, L, NH, d).transpose(0, 2, 1, 3)  # noqa: E731
    if rope is not None:
        c, sn = rope[0][None, None], rope[1][None, None]
        rot = lambda t: np.concatenate((-t[..., D // 2:], t[..., :D // 2]), -1)  # noqa: E731
        qh, kh = hm(q), hm(k)
        qh, kh = qh * c + rot(qh) * sn, kh * c + rot(kh) * sn
        q = bf_round(qh.transpose(0, 2, 1, 3).reshape(B * L, H))
        k = bf_round(kh.transpose(0, 2, 1, 3).reshape(B * L, H))
    s = np.einsum("bhid,bhjd->bhij", hm(q), hm(k)) + kb_np(lengths, L)[:, None, None, :]
    if d != D:
        s = s * np.float32(d ** -0.5)
    p = bf_round(np.exp(s - s.max(-1, keepdims=True)))
    o = np.einsum("bhij,bhjd->bhid", p, hm(v)) / p.sum(-1, keepdims=True)
    o = bf_round(o.transpose(0, 2, 1, 3).reshape(B * L, H))
    sres = xf + o @ wo.T + bias["o"]
    mu = sres.mean(-1, keepdims=True)
    var = sres.var(-1, keepdims=True)
    return ((sres - mu) / np.sqrt(var + eps) * g + b).astype(np.float32)


def kernel_args(x, w, bias, g, b, lengths, L, scale=0.125):
    bf = ml_dtypes.bfloat16
    pk = pack_block(w["q"], bias["q"], w["k"], bias["k"], w["v"], bias["v"], w["o"], bias["o"], g, b, scale=scale)
    return (x, pk["wqk"].astype(bf), pk["bqk"], pk["wv"].astype(bf), pk["bv"], pk["wo"].astype(bf), pk["bo"],
            pk["g"], pk["b"], kb_np(lengths, L).astype(bf))


# (H, L, per-row lengths)
CASES = [
    (256, 128, [128, 70, 1, 128]),   # 4 sequences per projection pass
    (256, 256, [256, 100]),          # 2 per pass
    (256, 384, [384]),               # padded S stride (512 per head)
    (256, 512, [300]),
    (256, 128, [90]),                # B = 1 at L = 128 (1 sequence per pass)
]


@unittest.skipIf(nki is None, "nki simulator (nki, ml_dtypes) is not installed")
class AttnBlockSimTest(unittest.TestCase):
    def check(self, name, out, ref, lengths, L):
        out = np.asarray(out).astype(np.float32)
        self.assertEqual(out.shape, ref.shape, name)
        real = np.concatenate([np.arange(L) < max(n, 1) for n in lengths])
        d = np.abs(out - ref)[real]
        err = float(d.max())
        excess = float((d - RTOL * np.abs(ref[real])).max())
        print("%-44s max|err| %.3e excess %.3e" % (name, err, excess), flush=True)
        self.assertTrue(bool(np.isfinite(out).all()), name)
        self.assertLess(excess, ATOL, name)

    def test_groups(self):
        self.assertEqual([A.head_group(12, L) for L in (128, 256, 384, 512)], [6, 4, 2, 2])
        self.assertEqual([A.head_group(4, L) for L in (128, 256, 384, 512)], [4, 4, 2, 2])
        self.assertEqual([A.s_width(L) for L in (128, 256, 384, 512)], [128, 256, 512, 512])
        self.assertEqual([A.passes(L, 4) for L in (128, 256, 384, 512)], [4, 2, 1, 1])
        self.assertEqual(A.passes(128, 6), 3)

    def test_block(self):
        eps = 1e-12
        for i, (H, L, lengths) in enumerate(CASES):
            x, w, bias, g, b = make(H, len(lengths), L, seed=i)
            ref = reference(x, w, bias, g, b, lengths, L, eps)
            out = nki.simulate(A.attn_block_kernel)(*kernel_args(x, w, bias, g, b, lengths, L), eps)
            self.check("block H=%d L=%d len=%s" % (H, L, lengths), out, ref, lengths, L)

    def test_mask_is_applied(self):
        """Negative control: dropping the key bias must break the comparison on padded rows."""
        H, L, lengths = 256, 128, [128, 40]
        x, w, bias, g, b = make(H, 2, L, seed=3)
        ref = reference(x, w, bias, g, b, lengths, L, 1e-12)
        args = list(kernel_args(x, w, bias, g, b, lengths, L))
        args[-1] = np.zeros_like(args[-1])
        out = np.asarray(nki.simulate(A.attn_block_kernel)(*args, 1e-12)).astype(np.float32)
        self.assertGreater(float(np.abs(out - ref)[L:L + 40].max()), 0.2)

    def test_launch_grid_2(self):
        H, L, lengths = 256, 128, [128, 40]
        x, w, bias, g, b = make(H, 2, L, seed=4)
        ref = reference(x, w, bias, g, b, lengths, L, 1e-12)
        out = nki.simulate(A.attn_block_kernel[2])(*kernel_args(x, w, bias, g, b, lengths, L), 1e-12)
        self.check("block grid=2 H=%d L=%d len=%s" % (H, L, lengths), out, ref, lengths, L)

    def test_rope_variant(self):
        """attn_block_rope_kernel (kept from the gte source: lane-permuted packing) vs the reference with
        rotate-half RoPE applied to q / k after the bias."""
        H, L, lengths = 256, 256, [256, 77]
        x, w, bias, g, b = make(H, 2, L, seed=5)
        inv = 1.0 / (10000.0 ** (np.arange(0, D, 2, dtype=np.float32) / D))
        fr = np.arange(L, dtype=np.float32)[:, None] * inv[None, :]
        emb = np.concatenate((fr, fr), -1)
        cos, sin = np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)
        bf = ml_dtypes.bfloat16
        pk = pack_block(w["q"], bias["q"], w["k"], bias["k"], w["v"], bias["v"], w["o"], bias["o"], g, b,
                        scale=0.125, cos=cos, sin=sin)
        args = (x, pk["wqk"].astype(bf), pk["bqk"], pk["wv"].astype(bf), pk["bv"], pk["wo"].astype(bf), pk["bo"],
                pk["g"], pk["b"], kb_np(lengths, L).astype(bf), pk["cs"])
        out = nki.simulate(A.attn_block_rope_kernel)(*args, 1e-12)
        ref = reference(x, w, bias, g, b, lengths, L, 1e-12, rope=(cos, sin))
        self.check("rope block H=%d L=%d len=%s" % (H, L, lengths), out, ref, lengths, L)

    # ---------------------------------------------------------------- head dim 32
    def test_groups_d32(self):
        self.assertEqual([A.head_group(12, L, 32) for L in (128, 256, 384, 512)], [12, 4, 4, 4])
        self.assertEqual([A.head_group(4, L, 32) for L in (128, 256, 384, 512)], [4, 4, 4, 4])
        self.assertEqual([A.head_group(8, L, 32) for L in (128, 256, 384, 512)], [8, 8, 4, 4])

    def test_block_d32(self):
        eps = 1e-12
        for i, (H, L, lengths) in enumerate(D32_CASES):
            x, w, bias, g, b = make(H, len(lengths), L, seed=20 + i)
            ref = reference(x, w, bias, g, b, lengths, L, eps, d=32)
            out = nki.simulate(A.attn_block_d32_kernel)(*kernel_args(x, w, bias, g, b, lengths, L, scale=1.0), eps)
            self.check("block d32 H=%d L=%d len=%s" % (H, L, lengths), out, ref, lengths, L)

    def test_d32_scale_and_mask_applied(self):
        """Negative controls: the unscaled-softmax reference and a dropped key bias must both mismatch."""
        H, L, lengths = 128, 128, [128, 40]
        x, w, bias, g, b = make(H, 2, L, seed=30)
        args = kernel_args(x, w, bias, g, b, lengths, L, scale=1.0)
        out = np.asarray(nki.simulate(A.attn_block_d32_kernel)(*args, 1e-12)).astype(np.float32)
        ref = reference(x, w, bias, g, b, lengths, L, 1e-12, d=32)
        self.check("block d32 control H=128 L=128", out, ref, lengths, L)
        wrong = _reference_unscaled(x, w, bias, g, b, lengths, L, 1e-12)
        self.assertGreater(float(np.abs(out - wrong)[:L].max()), 0.05)
        args = list(args)
        args[-1] = np.zeros_like(args[-1])
        nomask = np.asarray(nki.simulate(A.attn_block_d32_kernel)(*args, 1e-12)).astype(np.float32)
        self.assertGreater(float(np.abs(nomask - ref)[L:L + 40].max()), 0.2)

    def test_launch_grid_2_d32(self):
        H, L, lengths = 384, 128, [128, 40]
        x, w, bias, g, b = make(H, 2, L, seed=31)
        ref = reference(x, w, bias, g, b, lengths, L, 1e-12, d=32)
        out = nki.simulate(A.attn_block_d32_kernel[2])(*kernel_args(x, w, bias, g, b, lengths, L, scale=1.0), 1e-12)
        self.check("block d32 grid=2 H=%d L=%d len=%s" % (H, L, lengths), out, ref, lengths, L)

    @unittest.skipUnless(os.environ.get("BLOCK_FULL") == "1", "BLOCK_FULL=1 runs H = 768")
    def test_full_size(self):
        for H, L, lengths in ((768, 128, [128, 57]), (768, 512, [512, 200])):
            x, w, bias, g, b = make(H, len(lengths), L, seed=9)
            ref = reference(x, w, bias, g, b, lengths, L, 1e-12)
            out = nki.simulate(A.attn_block_kernel)(*kernel_args(x, w, bias, g, b, lengths, L), 1e-12)
            self.check("block H=%d L=%d len=%s" % (H, L, lengths), out, ref, lengths, L)


def _reference_unscaled(x, w, bias, g, b, lengths, L, eps):
    """reference(d=32) without the 32 ** -0.5 score scale (negative control)."""
    H = x.shape[1]
    NH = H // 32
    B = len(lengths)
    xf = x.astype(np.float32)
    q = bf_round(xf @ bf_round(w["q"]).T + bias["q"])
    k = bf_round(xf @ bf_round(w["k"]).T + bias["k"])
    v = bf_round(xf @ bf_round(w["v"]).T + bias["v"])
    hm = lambda t: t.reshape(B, L, NH, 32).transpose(0, 2, 1, 3)  # noqa: E731
    s = np.einsum("bhid,bhjd->bhij", hm(q), hm(k)) + kb_np(lengths, L)[:, None, None, :]
    p = bf_round(np.exp(s - s.max(-1, keepdims=True)))
    o = np.einsum("bhij,bhjd->bhid", p, hm(v)) / p.sum(-1, keepdims=True)
    o = bf_round(o.transpose(0, 2, 1, 3).reshape(B * L, H))
    sres = xf + o @ bf_round(w["o"]).T + bias["o"]
    mu = sres.mean(-1, keepdims=True)
    var = sres.var(-1, keepdims=True)
    return ((sres - mu) / np.sqrt(var + eps) * g + b).astype(np.float32)


# head dim 32 cases (H, L, per-row lengths): H = 128 (4 heads x 32), H = 384 (12 x 32: bge-small / MiniLM)
D32_CASES = [
    (128, 128, [128, 70, 1, 128]),   # G = 4, 4 sequences per pass
    (128, 256, [256, 100]),
    (128, 384, [384]),               # padded S stride
    (128, 512, [300]),
    (384, 128, [128, 57]),           # G = 12: 3 head blocks per group (one kb matmul over 384 columns)
    (384, 512, [512, 200]),
]


if __name__ == "__main__":
    unittest.main(verbosity=2)
