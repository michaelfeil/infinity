"""NKI CPU-simulator correctness of infinity_v3_neuron.kernels.attn_short (nki.simulate, trn2 target).

Skipped unless ``nki`` and ``ml_dtypes`` are importable. The simulator approximates the hardware (it does not check
SBUF / PSUM capacity); hardware runs are the final check.

Cases: H in {12, 16} heads x L in {128, 512} tokens, rows with different amounts of right padding.
  * attn_tt_kernel with key-padding bounds, v as a separate [n, L, H*64] tensor and read in place from a fused
    [n, L, 3*H*64] projection, vs a numpy fp32 reference (fp32 scores and softmax, P rounded to bf16, fp32 PV).
  * attn_ttr_kernel (fused rotary embedding) with sliding-window bounds (radius 64) and global bounds, per-row
    [n, L, 64] and shared [1, L, 64] tables; also checks the output is bitwise equal to attn_tt_kernel fed the
    reference-rotated q / k (the in-kernel rotary embedding is exact).
  * key-bias masking (attn_tt_kbp / attn_tt_kba / attn_ttr_kbp / attn_ttr_kba: kb [n, L] in the QK^T contraction)
    vs the reference and bitwise vs the bounds kernels, H in {12, 16} x L in {128, 384, 512}, varied padding, and a
    row with no real key.
  * head dim 32 (attn_tt_d32 / attn_tt_kbp_d32 / attn_tt_kba_d32: q UNSCALED, 32 ** -0.5 applied in the exp;
    four-head row-tiled QK^T) vs the reference (fp32 scores times 32 ** -0.5), H in {12, 16}, L in {128, 256, 384,
    512}, padding, an empty row and a 2-program launch grid (per-head path); key-bias variants bitwise vs bounds.
Errors are measured on real (non-padding) query rows.

    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 python -m unittest tests.test_attn_short_sim -v
"""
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

from infinity_v3_neuron.kernels import attn_short as A

D = 64
TOL = 2e-2


def bounds(lengths, L, radius=None):
    """Per-query [lo, hi) for right-padded rows (numpy mirror of attn_short.row_bounds): global [0, len) or the
    window [max(0, i - r), min(len, i + r + 1)); queries with an empty range get [0, 1)."""
    n = len(lengths)
    lo = np.zeros((n, L), np.float32)
    hi = np.zeros((n, L), np.float32)
    i = np.arange(L, dtype=np.float32)
    for r, length in enumerate(lengths):
        a = np.zeros(L, np.float32)
        b = np.full(L, float(length), np.float32)
        if radius is not None:
            a = np.maximum(a, i - radius)
            b = np.minimum(b, i + radius + 1)
        empty = b <= a
        a[empty], b[empty] = 0.0, 1.0
        lo[r], hi[r] = a, b
    return lo, hi


def kernel_bounds(lo, hi, H):
    """[n, L] row bounds -> the kernel layout via pack_bounds on [n*H, L, 1] (bh = r*H + h)."""
    n, L = lo.shape
    rep = lambda x: np.repeat(x[:, None, :], H, 1).reshape(n * H, L, 1)  # noqa: E731
    return A.pack_bounds(rep(lo), rep(hi))


def head_major(x, H, d=D):
    n, L = x.shape[:2]
    return x.reshape(n, L, H, d).transpose(0, 2, 1, 3).astype(np.float32)


def reference(q, k, v, lo, hi, H, d=D, scale=1.0):
    """q (pre-scaled, or unscaled with ``scale``), k, v [n, L, H*d] -> [n*L, H*d] fp32."""
    bf = ml_dtypes.bfloat16
    n, L = q.shape[:2]
    s = np.einsum("nhid,nhjd->nhij", head_major(q, H, d), head_major(k, H, d)) * np.float32(scale)
    j = np.arange(L)[None, None, None, :]
    allowed = (j >= lo[:, None, :, None]) & (j < hi[:, None, :, None])
    s = np.where(allowed, s, -np.inf)
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    o = np.einsum("nhij,nhjd->nhid", p.astype(bf).astype(np.float32), head_major(v, H, d))
    return o.transpose(0, 2, 1, 3).reshape(n * L, H * d)


def rope_tables(n, L, theta, shared):
    bf = ml_dtypes.bfloat16
    inv = 1.0 / (theta ** (np.arange(0, D, 2, dtype=np.float32) / D))
    pos = np.arange(L, dtype=np.float32)[None, :].repeat(1 if shared else n, 0)
    fr = pos[:, :, None] * inv[None, None, :].astype(np.float32)
    emb = np.concatenate((fr, fr), -1)
    # bf16-valued fp32 tables, as a bf16 model produces them
    return (np.cos(emb).astype(bf).astype(np.float32), np.sin(emb).astype(bf).astype(np.float32))


def rope_np(qkv, c, s, H):
    """numpy mirror of the torch fp32 rotary formula with one bf16 rounding; qkv [n, L, 3*H*64] bf16."""
    bf = ml_dtypes.bfloat16
    n, L = qkv.shape[:2]
    x = qkv.reshape(n, L, 3, H, D).astype(np.float32)
    cc, ss = c[:, :, None, :], s[:, :, None, :]
    rot = lambda t: np.concatenate((-t[..., D // 2:], t[..., :D // 2]), -1)  # noqa: E731
    qf, kf = x[:, :, 0], x[:, :, 1]
    q = (((qf * cc).astype(np.float32) + (rot(qf) * ss).astype(np.float32)) * np.float32(A.QSCALE)).astype(bf)
    k = ((kf * cc).astype(np.float32) + (rot(kf) * ss).astype(np.float32)).astype(bf)
    return q.reshape(n, L, H * D), k.reshape(n, L, H * D)


# (H, L, per-row lengths)
CASES = [
    (12, 128, [128, 70]),
    (16, 128, [100, 128]),
    (12, 512, [512, 300]),
    (16, 512, [450]),
]


@unittest.skipIf(nki is None, "nki simulator (nki, ml_dtypes) is not installed")
class AttnShortSimTest(unittest.TestCase):
    def check(self, name, out, ref, lengths, L):
        out = np.asarray(out).astype(np.float32)
        self.assertEqual(out.shape, ref.shape, name)
        real = np.concatenate([np.arange(L) < n for n in lengths])
        err = float(np.abs(out - ref)[real].max())
        finite = bool(np.isfinite(out).all())
        print("%-52s max|err| %.3e finite=%s" % (name, err, finite), flush=True)
        self.assertTrue(finite, name)
        self.assertLess(err, TOL, name)
        return out

    def test_groups(self):
        self.assertEqual([A.head_group(16 * 4, L, 16) for L in A.SEQ_LENS], [8, 4, 2, 2])
        self.assertEqual([A.head_group(12 * 4, L, 12) for L in A.SEQ_LENS], [6, 4, 2, 2])
        self.assertEqual(A.head_group(6, 256, 12), 2)  # half a row per program (launch grid 2, one row)
        # head dim 32: multiples of 4 (four-head row tiling); per-head fallback when none divides
        self.assertEqual([A.head_group(12 * 4, L, 12, d=32) for L in A.SEQ_LENS], [12, 4, 4, 4])
        self.assertEqual([A.head_group(16 * 4, L, 16, d=32) for L in A.SEQ_LENS], [16, 8, 4, 4])
        self.assertEqual(A.head_group(6, 128, 12, d=32), 6)       # 6 heads per program: per-head path
        self.assertEqual(A.head_group(12 * 4, 128, 12, rowtile=False, d=32), 6)   # kb_pertile
        self.assertEqual(A.score_scale(64), 1.0)
        self.assertAlmostEqual(A.score_scale(32), 32 ** -0.5)

    def test_tt_padding(self):
        bf = ml_dtypes.bfloat16
        rng = np.random.default_rng(0)
        for H, L, lengths in CASES:
            n, HD = len(lengths), H * D
            q = (rng.standard_normal((n, L, HD)) * 1.5 * A.QSCALE).astype(bf)   # pre-scaled
            k = (rng.standard_normal((n, L, HD)) * 1.5).astype(bf)
            v = rng.standard_normal((n, L, HD)).astype(bf)
            lo, hi = bounds(lengths, L)
            bnd = kernel_bounds(lo, hi, H)
            ref = reference(q, k, v, lo, hi, H)
            junk = (rng.standard_normal((n, L, 2 * HD)) * 100).astype(bf)
            qkv = np.ascontiguousarray(np.concatenate([junk, v], -1))
            for vname, vsrc in (("v", v), ("qkv", qkv)):
                out = nki.simulate(A.attn_tt_kernel)(q, k, vsrc, bnd)
                self.check("tt H=%d L=%d len=%s %s" % (H, L, lengths, vname), out, ref, lengths, L)

    def test_ttr_sliding_and_global(self):
        bf = ml_dtypes.bfloat16
        rng = np.random.default_rng(1)
        for H, L, lengths in CASES:
            n, HD = len(lengths), H * D
            qkv = rng.standard_normal((n, L, 3 * HD)).astype(np.float32)
            qkv[:, :, :2 * HD] *= 1.5
            qkv = qkv.astype(bf)
            v = qkv[:, :, 2 * HD:]
            for kind, radius, theta in (("sliding", 64, 10000.0), ("global", None, 160000.0)):
                lo, hi = bounds(lengths, L, radius)
                bnd = kernel_bounds(lo, hi, H)
                for shared in (False, True):
                    c, s = rope_tables(n, L, theta, shared)
                    cn = np.broadcast_to(c, (n, L, D)) if shared else c
                    sn = np.broadcast_to(s, (n, L, D)) if shared else s
                    q, k = rope_np(qkv, cn, sn, H)
                    ref = reference(q, k, v, lo, hi, H)
                    name = "ttr H=%d L=%d len=%s %s %s" % (H, L, lengths, kind, "shared" if shared else "rows")
                    out = self.check(name, nki.simulate(A.attn_ttr_kernel)(c, s, qkv, bnd), ref, lengths, L)
                    via_tt = np.asarray(nki.simulate(A.attn_tt_kernel)(q, k, qkv, bnd)).astype(np.float32)
                    self.assertTrue(np.array_equal(out, via_tt), name + ": in-kernel rotary is not exact")

    # ---------------------------------------------------------------- key-bias masking (kb_pertile / kb_accum)
    def test_tt_key_bias(self):
        """attn_tt_kbp / attn_tt_kba (mask in the QK^T contraction) vs the fp32 reference, and bitwise equal to the
        bounds kernel on real query rows (the bias lands before the fp32 max / exp, so S is identical)."""
        bf = ml_dtypes.bfloat16
        rng = np.random.default_rng(2)
        for H, L, lengths in KB_CASES:
            n, HD = len(lengths), H * D
            q = (rng.standard_normal((n, L, HD)) * 1.5 * A.QSCALE).astype(bf)
            k = (rng.standard_normal((n, L, HD)) * 1.5).astype(bf)
            v = rng.standard_normal((n, L, HD)).astype(bf)
            lo, hi = bounds(lengths, L)
            ref = reference(q, k, v, lo, hi, H)
            kb = key_bias_np(lengths, L)
            base = np.asarray(nki.simulate(A.attn_tt_kernel)(q, k, v, kernel_bounds(lo, hi, H))).astype(np.float32)
            real = np.concatenate([np.arange(L) < m for m in lengths])
            for mode, kern in (("kb_pertile", A.attn_tt_kbp_kernel), ("kb_accum", A.attn_tt_kba_kernel)):
                name = "tt %s H=%d L=%d len=%s" % (mode, H, L, lengths)
                out = self.check(name, nki.simulate(kern)(q, k, v, kb), ref, lengths, L)
                self.assertTrue(np.array_equal(out[real], base[real]), name + ": differs from the bounds kernel")

    def test_ttr_key_bias_global(self):
        """attn_ttr_kbp / attn_ttr_kba (ModernBERT global layers) vs the reference and the bounds kernel."""
        bf = ml_dtypes.bfloat16
        rng = np.random.default_rng(3)
        for H, L, lengths in KB_CASES:
            n, HD = len(lengths), H * D
            qkv = rng.standard_normal((n, L, 3 * HD)).astype(np.float32)
            qkv[:, :, :2 * HD] *= 1.5
            qkv = qkv.astype(bf)
            lo, hi = bounds(lengths, L)
            kb = key_bias_np(lengths, L)
            c, s = rope_tables(n, L, 160000.0, shared=True)
            q, k = rope_np(qkv, np.broadcast_to(c, (n, L, D)), np.broadcast_to(s, (n, L, D)), H)
            ref = reference(q, k, qkv[:, :, 2 * HD:], lo, hi, H)
            base = np.asarray(nki.simulate(A.attn_ttr_kernel)(c, s, qkv, kernel_bounds(lo, hi, H))).astype(np.float32)
            real = np.concatenate([np.arange(L) < m for m in lengths])
            for mode, kern in (("kb_pertile", A.attn_ttr_kbp_kernel), ("kb_accum", A.attn_ttr_kba_kernel)):
                name = "ttr %s H=%d L=%d len=%s" % (mode, H, L, lengths)
                out = self.check(name, nki.simulate(kern)(c, s, qkv, kb), ref, lengths, L)
                self.assertTrue(np.array_equal(out[real], base[real]), name + ": differs from the bounds kernel")

    def test_key_bias_empty_row(self):
        """A row with no real key (key_bias keeps key 0) gives finite output equal to attending to key 0 only."""
        bf = ml_dtypes.bfloat16
        rng = np.random.default_rng(4)
        H, L = 12, 128
        q = (rng.standard_normal((2, L, H * D)) * A.QSCALE).astype(bf)
        k = rng.standard_normal((2, L, H * D)).astype(bf)
        v = rng.standard_normal((2, L, H * D)).astype(bf)
        kb = key_bias_np([0, 50], L)
        self.assertEqual(float(kb[0, 0]), 0.0)
        ref = reference(q, k, v, *bounds([1, 50], L), H)
        for mode, kern in (("kb_pertile", A.attn_tt_kbp_kernel), ("kb_accum", A.attn_tt_kba_kernel)):
            self.check("tt %s empty row" % mode, nki.simulate(kern)(q, k, v, kb), ref, [L, 50], L)


class AttnShortD32SimTest(unittest.TestCase):
    """Head dim 32 (bge-small / MiniLM: 12 heads x 32): unscaled q, four-head row tiling."""
    D32 = 32

    def setUp(self):
        if nki is None:
            self.skipTest("nki simulator (nki, ml_dtypes) is not installed")

    check = AttnShortSimTest.check

    def data(self, rng, H, L, n):
        bf = ml_dtypes.bfloat16
        HD = H * self.D32
        q = (rng.standard_normal((n, L, HD)) * 1.5).astype(bf)    # unscaled: the kernel applies 32 ** -0.5
        k = (rng.standard_normal((n, L, HD)) * 1.5).astype(bf)
        v = rng.standard_normal((n, L, HD)).astype(bf)
        return q, k, v

    def ref(self, q, k, v, lo, hi, H):
        return reference(q, k, v, lo, hi, H, d=self.D32, scale=self.D32 ** -0.5)

    def test_tt_padding(self):
        bf = ml_dtypes.bfloat16
        rng = np.random.default_rng(10)
        for H, L, lengths in D32_CASES:
            n = len(lengths)
            q, k, v = self.data(rng, H, L, n)
            lo, hi = bounds(lengths, L)
            ref = self.ref(q, k, v, lo, hi, H)
            bnd = kernel_bounds(lo, hi, H)
            junk = (rng.standard_normal((n, L, 2 * H * self.D32)) * 100).astype(bf)
            qkv = np.ascontiguousarray(np.concatenate([junk, v], -1))
            for vname, vsrc in (("v", v), ("qkv", qkv)):
                out = nki.simulate(A.attn_tt_d32_kernel)(q, k, vsrc, bnd)
                self.check("tt d32 H=%d L=%d len=%s %s" % (H, L, lengths, vname), out, ref, lengths, L)

    def test_tt_key_bias(self):
        rng = np.random.default_rng(11)
        for H, L, lengths in D32_KB_CASES:
            n = len(lengths)
            q, k, v = self.data(rng, H, L, n)
            lo, hi = bounds(lengths, L)
            ref = self.ref(q, k, v, lo, hi, H)
            kb = key_bias_np(lengths, L)
            base = np.asarray(nki.simulate(A.attn_tt_d32_kernel)(q, k, v, kernel_bounds(lo, hi, H))).astype(np.float32)
            real = np.concatenate([np.arange(L) < m for m in lengths])
            for mode, kern in (("kb_pertile", A.attn_tt_kbp_d32_kernel), ("kb_accum", A.attn_tt_kba_d32_kernel)):
                name = "tt d32 %s H=%d L=%d len=%s" % (mode, H, L, lengths)
                out = self.check(name, nki.simulate(kern)(q, k, v, kb), ref, lengths, L)
                self.assertTrue(np.array_equal(out[real], base[real]), name + ": differs from the bounds kernel")

    def test_scale_is_applied(self):
        """Negative control: the d32 kernel must not match the unscaled-softmax reference."""
        rng = np.random.default_rng(12)
        H, L, lengths = 12, 128, [128]
        q, k, v = self.data(rng, H, L, 1)
        lo, hi = bounds(lengths, L)
        out = np.asarray(nki.simulate(A.attn_tt_kba_d32_kernel)(q, k, v, key_bias_np(lengths, L))).astype(np.float32)
        wrong = reference(q, k, v, lo, hi, H, d=self.D32, scale=1.0)
        self.assertGreater(float(np.abs(out - wrong).max()), 0.1)

    def test_empty_row_and_launch_grid_2(self):
        """A row with no real key (kb keeps key 0); and a 2-program grid with one row (6 heads per program: no
        multiple of 4 divides, so the per-head K = 32 QK^T path runs)."""
        rng = np.random.default_rng(13)
        H, L = 12, 128
        q, k, v = self.data(rng, H, L, 2)
        kb = key_bias_np([0, 50], L)
        ref = self.ref(q, k, v, *bounds([1, 50], L), H)
        for mode, kern in (("kb_pertile", A.attn_tt_kbp_d32_kernel), ("kb_accum", A.attn_tt_kba_d32_kernel)):
            self.check("tt d32 %s empty row" % mode, nki.simulate(kern)(q, k, v, kb), ref, [L, 50], L)
        q1, k1, v1 = q[:1], k[:1], v[:1]
        lo, hi = bounds([90], L)
        ref1 = self.ref(q1, k1, v1, lo, hi, H)
        out = nki.simulate(A.attn_tt_d32_kernel[2])(q1, k1, v1, kernel_bounds(lo, hi, H))
        self.check("tt d32 grid=2 H=12 L=128 len=[90]", out, ref1, [90], L)
        out = nki.simulate(A.attn_tt_kba_d32_kernel[2])(q1, k1, v1, key_bias_np([90], L))
        self.check("tt d32 kb_accum grid=2 H=12 L=128 len=[90]", out, ref1, [90], L)


# head dim 32 cases (H, L, per-row lengths): H = 12 (bge-small / MiniLM) at every bucket, H = 16 for G = 16 / 8
D32_CASES = [
    (12, 128, [128, 70]),     # G = 12: 3 head blocks, GT = 12 (P^T in two bank-sized chunks)
    (12, 512, [512, 300]),    # G = 4, GT = 16
]
D32_KB_CASES = [
    (12, 128, [128, 70, 1]),
    (12, 256, [256, 100]),
    (12, 384, [384, 200]),    # padded S stride (512 per head)
    (12, 512, [300]),
    (16, 128, [100]),         # G = 16: 4 head blocks, one kb matmul over 512 moving columns
]


def key_bias_np(lengths, L):
    """numpy mirror of attn_short.key_bias for right-padded rows: kb [n, L] bf16, 0 for keys < len, KB_NEG after;
    a length-0 row keeps key 0."""
    kb = np.full((len(lengths), L), A.KB_NEG, np.float32)
    for r, length in enumerate(lengths):
        kb[r, :max(length, 1)] = 0.0
    return kb.astype(ml_dtypes.bfloat16)


# key-bias cases: H = 12 and 16, L = 128 / 384 / 512, rows with varied right padding (incl. a 1-token row)
KB_CASES = [
    (12, 128, [128, 70, 1]),
    (16, 128, [100, 128]),
    (12, 384, [384, 200]),
    (12, 512, [512, 300, 37]),
    (16, 512, [450]),
]


if __name__ == "__main__":
    unittest.main(verbosity=2)
