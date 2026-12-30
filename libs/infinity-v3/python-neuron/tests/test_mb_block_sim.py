"""NKI CPU-simulator correctness of infinity_v3_neuron.kernels.mb_block (nki.simulate, trn2 target).

Skipped unless ``nki`` and ``ml_dtypes`` are importable. The simulator approximates the hardware (it does not check
SBUF / PSUM capacity); hardware runs are the final check.

mb_block_global_kernel / mb_block_sliding_kernel (ModernBERT pre-LN attention half: LN (weight only) -> fused Wqkv ->
rotate-half RoPE -> masked softmax attention -> Wo -> + x) vs a numpy fp32 reference with the kernel's bf16 roundings
(u, qkv, rotated q / k, P, o, y). Small shapes: H = 256 (4 heads of 64), L in {128, 256, 384, 512}, right padding (incl.
a 1-token row), global (key bias) and sliding (window radius 64 and 16, padding), layer-0 no-LN flag, per-row and
shared cos / sin tables, launch grid 2, the sequence software pipeline (depth 1 / 2), negative controls (mask / window dropped). MB_FULL=1 adds H = 768 (12 heads)
at L = 512 for both layer types.
Errors are measured on real (non-padding) query rows.

    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 python -m unittest tests.test_mb_block_sim -v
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

from infinity_v3_neuron.kernels import mb_block as A

D = 64
RTOL = 1e-2
ATOL = 2e-2
EPS = 1e-5


def bf_round(a):
    return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def rope_tables(L, theta, n_rows=1, offset=0):
    inv = 1.0 / (theta ** (np.arange(0, D, 2, dtype=np.float32) / D))
    pos = np.arange(L, dtype=np.float32)[None, :] + np.arange(n_rows, dtype=np.float32)[:, None] * offset
    fr = pos[..., None] * inv[None, None, :]
    emb = np.concatenate((fr, fr), -1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def make(H, B, L, seed):
    rng = np.random.default_rng(seed)
    f = np.float32
    sc = 1.0 / math.sqrt(H)
    wqkv = bf_round(rng.standard_normal((3 * H, H)) * sc * 1.5)
    wo = bf_round(rng.standard_normal((H, H)) * sc)
    g = (1.0 + rng.standard_normal(H) * 0.2).astype(f)
    x = (rng.standard_normal((B * L, H)) * 1.2 + 0.2).astype(ml_dtypes.bfloat16)
    return x, wqkv, wo, g


def allowed(lengths, L, radius):
    """[B, L, L] bool: key j allowed for query i (real key; |i - j| <= radius for sliding)."""
    j = np.arange(L)
    m = np.stack([np.broadcast_to(j[None, :] < max(n, 1), (L, L)) for n in lengths])
    if radius is not None:
        i = np.arange(L)[:, None]
        m = m & (np.abs(i - j[None, :]) <= radius)[None]
    return m


def reference(x, wqkv, wo, g, cos, sin, lengths, L, ln, radius):
    H = x.shape[1]
    NH = H // D
    B = len(lengths)
    xf = x.astype(np.float32)
    if ln:
        mu = xf.mean(-1, keepdims=True)
        var = xf.var(-1, keepdims=True)
        u = bf_round((xf - mu) * g / np.sqrt(var + EPS))
    else:
        u = xf
    qkv = bf_round(u @ wqkv.T)
    hm = lambda t: t.reshape(B, L, NH, D).transpose(0, 2, 1, 3)  # noqa: E731
    c = np.broadcast_to(cos, (B, L, D))[:, None]
    s = np.broadcast_to(sin, (B, L, D))[:, None]
    rot = lambda t: np.concatenate((-t[..., D // 2:], t[..., :D // 2]), -1)  # noqa: E731
    q, k, v = hm(qkv[:, :H]), hm(qkv[:, H:2 * H]), hm(qkv[:, 2 * H:])
    q = bf_round((q * c + rot(q) * s) * 0.125)
    k = bf_round(k * c + rot(k) * s)
    sc = np.einsum("bhid,bhjd->bhij", q, k)
    sc = np.where(allowed(lengths, L, radius)[:, None], sc, -np.inf)
    with np.errstate(invalid="ignore"):   # padding queries without an allowed key: NaN rows, never compared
        e = np.exp(sc - sc.max(-1, keepdims=True))
    p = bf_round(e)
    o = np.einsum("bhij,bhjd->bhid", p, v) / e.sum(-1, keepdims=True)
    o = bf_round(o.transpose(0, 2, 1, 3).reshape(B * L, H))
    return xf + o @ wo.T


def kb_np(lengths, L):
    kb = np.full((len(lengths), L), A.KB_NEG, np.float32)
    for r, n in enumerate(lengths):
        kb[r, :max(n, 1)] = 0.0
    return kb.astype(ml_dtypes.bfloat16)


def bounds_np(lengths, L, radius):
    """fused_attention.query_bounds in numpy (right padding): [max(0, i - w), min(n, i + w + 1)), empty -> [0, 1)."""
    i = np.arange(L, dtype=np.float32)[None, :]
    n = np.maximum(np.asarray(lengths, np.float32), 1.0)[:, None]
    lo = np.maximum(0.0, i - radius) * np.ones_like(n)
    hi = np.minimum(n, i + radius + 1)
    empty = hi <= lo
    lo = np.where(empty, 0.0, lo)
    hi = np.where(empty, 1.0, hi)
    return A.pack_seq_bounds(lo.astype(np.float32), hi.astype(np.float32))


def run(x, wqkv, wo, g, cos, sin, lengths, L, ln, radius, grid=None):
    bf = ml_dtypes.bfloat16
    gb = np.ascontiguousarray(np.tile(g[None, :], (128, 1)).astype(np.float32))
    args = (x, gb, np.ascontiguousarray(wqkv.T).astype(bf), np.ascontiguousarray(wo.T).astype(bf),
            np.ascontiguousarray(cos), np.ascontiguousarray(sin))
    if radius is None:
        kern, msk = A.mb_block_global_kernel, kb_np(lengths, L)
    else:
        kern, msk = A.mb_block_sliding_kernel, bounds_np(lengths, L, radius)
    if grid:
        kern = kern[grid]
    return np.asarray(nki.simulate(kern)(*args, msk, EPS, ln)).astype(np.float32)


# (H, L, lengths, radius (None = global), ln, per-row tables)
CASES = [
    (256, 128, [128, 70, 1], None, 1, False),
    (256, 128, [128, 70, 1], 64, 1, False),
    (256, 256, [256, 100], None, 0, True),        # layer 0: no LN
    (256, 256, [256, 100], 64, 1, True),
    (256, 384, [384], 64, 1, False),              # padded S stride (512 per head)
    (256, 384, [384, 200], None, 1, False),       # global at L = 384: per-pair key-bias matmuls
    (256, 512, [300], None, 1, False),
    (256, 512, [512], 16, 0, False),
]


@unittest.skipIf(nki is None, "nki simulator (nki, ml_dtypes) is not installed")
class MbBlockSimTest(unittest.TestCase):
    def check(self, name, out, ref, lengths, L):
        self.assertEqual(out.shape, ref.shape, name)
        real = np.concatenate([np.arange(L) < max(n, 1) for n in lengths])
        d = np.abs(out - ref)[real]
        excess = float((d - RTOL * np.abs(ref[real])).max())
        rel = float(np.linalg.norm((out - ref)[real]) / np.linalg.norm(ref[real]))
        print("%-56s max|err| %.3e excess %.3e rel-l2 %.2e" % (name, float(d.max()), excess, rel), flush=True)
        self.assertTrue(bool(np.isfinite(out[real]).all()), name)
        self.assertLess(excess, ATOL, name)

    def test_groups(self):
        self.assertEqual([A.head_group(12, L) for L in A.SEQ_LENS], [6, 4, 2, 2])
        self.assertEqual([A.head_group(4, L) for L in A.SEQ_LENS], [4, 4, 2, 2])
        self.assertEqual(A.head_group(3, 128), 0)
        self.assertTrue(A.supported(768, 12, 64, 512) and not A.supported(768, 12, 64, 64))
        self.assertFalse(A.supported(192, 3, 64, 128))

    def test_block(self):
        for i, (H, L, lengths, radius, ln, per_row) in enumerate(CASES):
            B = len(lengths)
            x, wqkv, wo, g = make(H, B, L, seed=i)
            theta = 160000.0 if radius is None else 10000.0
            cos, sin = rope_tables(L, theta, B if per_row else 1, offset=3 if per_row else 0)
            ref = reference(x, wqkv, wo, g, cos, sin, lengths, L, ln, radius)
            out = run(x, wqkv, wo, g, cos, sin, lengths, L, ln, radius)
            self.check("%s H=%d L=%d len=%s ln=%d rows=%s" % ("global" if radius is None else "slide%d" % radius,
                                                             H, L, lengths, ln, per_row), out, ref, lengths, L)

    def test_launch_grid_2(self):
        H, L, lengths = 256, 128, [128, 40]
        x, wqkv, wo, g = make(H, 2, L, seed=21)
        cos, sin = rope_tables(L, 10000.0)
        for radius in (None, 64):
            ref = reference(x, wqkv, wo, g, cos, sin, lengths, L, 1, radius)
            out = run(x, wqkv, wo, g, cos, sin, lengths, L, 1, radius, grid=2)
            self.check("grid=2 radius=%s" % radius, out, ref, lengths, L)

    def test_pipelined_sequences(self):
        """The default software pipeline (front of sequence i + 1 before back of i) on several sequences per program,
        including a ragged last sequence and a 2-program grid with 2 sequences each; depth 2 too."""
        H, L = 256, 128
        cases = ((None, [128, 90, 128, 33], 1), (64, [128, 90, 128, 33], 2), (None, [128, 7, 64], 1))
        for radius, lengths, grid in cases:
            x, wqkv, wo, g = make(H, len(lengths), L, seed=51 + len(lengths) + (radius or 0))
            cos, sin = rope_tables(L, 10000.0 if radius else 160000.0)
            ref = reference(x, wqkv, wo, g, cos, sin, lengths, L, 1, radius)
            for depth in (1, 2):
                old = A._PIPE
                A._PIPE = depth
                try:
                    out = run(x, wqkv, wo, g, cos, sin, lengths, L, 1, radius, grid=grid if grid > 1 else None)
                finally:
                    A._PIPE = old
                self.check("pipe=%d grid=%d radius=%s len=%s" % (depth, grid, radius, lengths), out, ref, lengths, L)

    def test_masks_are_applied(self):
        """Negative controls: the global result must differ from an unmasked one on a padded row, and the sliding
        result from the global one when the row is longer than the window."""
        H, L = 256, 256
        lengths = [256, 60]
        x, wqkv, wo, g = make(H, 2, L, seed=31)
        cos, sin = rope_tables(L, 10000.0)
        out_g = run(x, wqkv, wo, g, cos, sin, lengths, L, 1, None)
        ref_nomask = reference(x, wqkv, wo, g, cos, sin, [L, L], L, 1, None)
        self.assertGreater(float(np.abs(out_g - ref_nomask)[L:L + 60].max()), 0.05)
        out_s = run(x, wqkv, wo, g, cos, sin, lengths, L, 1, 16)
        self.assertGreater(float(np.abs(out_s - out_g)[:L].max()), 0.05)
        # RoPE is applied: identity tables (cos 1, sin 0) give a different result than the real ones
        out_id = run(x, wqkv, wo, g, np.ones_like(cos), np.zeros_like(sin), lengths, L, 1, None)
        self.assertGreater(float(np.abs(out_id - out_g)[:L].max()), 0.05)

    @unittest.skipUnless(os.environ.get("MB_FULL") == "1", "MB_FULL=1 runs H = 768 at L = 512 and 128")
    def test_full_size(self):
        for L, lengths, B_ln in ((512, [512, 230], 1), (128, [128, 57], 0)):
            H = 768
            x, wqkv, wo, g = make(H, len(lengths), L, seed=41 + L)
            for radius, theta in ((None, 160000.0), (64, 10000.0)):
                cos, sin = rope_tables(L, theta)
                ref = reference(x, wqkv, wo, g, cos, sin, lengths, L, B_ln, radius)
                out = run(x, wqkv, wo, g, cos, sin, lengths, L, B_ln, radius)
                self.check("full H=768 L=%d ln=%d radius=%s" % (L, B_ln, radius), out, ref, lengths, L)


if __name__ == "__main__":
    unittest.main(verbosity=2)
