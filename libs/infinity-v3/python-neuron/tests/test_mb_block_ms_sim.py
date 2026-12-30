"""NKI CPU-simulator correctness of infinity_v3_neuron.kernels.mb_block_ms (multi-sequence ModernBERT attention half).

Same numpy fp32 reference (with the kernel's bf16 roundings) as test_mb_block_sim. Small shapes: H = 256 (4 heads),
L = 128 / 256 / 384 / 512, several sequences per step (one at 384 / 512) (and a batch that is not a multiple of the step), ragged right padding incl.
1-token rows, global (key bias) and sliding (radius 64 / 16), layer-0 no-LN flag, launch grid 2, pipeline depth 0 / 1,
negative controls. MB_FULL=1 adds H = 768 (12 heads). Skipped unless ``nki`` and ``ml_dtypes`` are importable.

    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 python -m unittest tests.test_mb_block_ms_sim -v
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

from infinity_v3_neuron.kernels import mb_block_ms as M

if nki is not None:
    from tests.test_mb_block_sim import ATOL, EPS, RTOL, bounds_np, kb_np, make, reference, rope_tables


def run(x, wqkv, wo, g, cos, sin, lengths, L, ln, radius, grid=None):
    bf = ml_dtypes.bfloat16
    gb = np.ascontiguousarray(np.tile(g[None, :], (128, 1)).astype(np.float32))
    args = (x, gb, np.ascontiguousarray(wqkv.T).astype(bf), np.ascontiguousarray(wo.T).astype(bf),
            M.rope_cs(cos, sin), M.rot_matrix(bf))
    if radius is None:
        kern, msk = M.mb_block_ms_global_kernel, kb_np(lengths, L)
    else:
        kern, msk = M.mb_block_ms_sliding_kernel, bounds_np(lengths, L, radius)
    if grid:
        kern = kern[grid]
    return np.asarray(nki.simulate(kern)(*args, msk, EPS, ln)).astype(np.float32)


# (H, L, lengths, radius (None = global), ln, grid)
CASES = [
    (256, 128, [128, 70, 1, 128], None, 1, None),                 # one step of 4
    (256, 128, [128, 70, 1, 128, 33, 128, 90, 5], 64, 1, None),   # two steps (pipeline)
    (256, 128, [128, 7, 64], None, 0, None),                      # 3 = not a multiple of 4: steps of 3; layer 0
    (256, 128, [128, 90, 128, 33, 12, 128], None, 1, 2),          # grid 2: 3 per program
    (256, 256, [256, 100], 64, 1, None),                          # one step of 2
    (256, 256, [256, 100, 17, 256], None, 1, None),               # two steps
    (256, 256, [256, 40, 256, 1], 16, 0, 2),                      # grid 2, narrow window, layer 0
    (256, 384, [384, 200], 64, 1, None),                          # one sequence per step, padded S stride
    (256, 384, [384, 1, 300], None, 0, None),                     # 3 steps, layer 0, 1-token row
    (256, 512, [512, 300], None, 1, None),                        # one sequence per step at 512
    (256, 512, [512, 77, 512, 260], 16, 1, 2),                    # grid 2, 2 steps per program, narrow window
]


@unittest.skipIf(nki is None, "nki simulator (nki, ml_dtypes) is not installed")
class MbBlockMsSimTest(unittest.TestCase):
    def check(self, name, out, ref, lengths, L):
        self.assertEqual(out.shape, ref.shape, name)
        real = np.concatenate([np.arange(L) < max(n, 1) for n in lengths])
        d = np.abs(out - ref)[real]
        excess = float((d - RTOL * np.abs(ref[real])).max())
        rel = float(np.linalg.norm((out - ref)[real]) / np.linalg.norm(ref[real]))
        print("%-60s max|err| %.3e excess %.3e rel-l2 %.2e" % (name, float(d.max()), excess, rel), flush=True)
        self.assertTrue(bool(np.isfinite(out[real]).all()), name)
        self.assertLess(excess, ATOL, name)

    def test_helpers(self):
        x = np.arange(128, dtype=np.float32)
        r = M.rot_matrix()
        y = r.T @ x
        for h in range(2):
            xh = x[h * 64:(h + 1) * 64]
            np.testing.assert_array_equal(y[h * 64:(h + 1) * 64], np.concatenate((-xh[32:], xh[:32])))
        cos, sin = rope_tables(128, 10000.0)
        cs = M.rope_cs(cos, sin)
        self.assertEqual(cs.shape, (2, 128, 128))
        np.testing.assert_array_equal(cs[0, 70, 5], cos[0, 5, 70 % 64])
        self.assertEqual([M.step_seqs(128, b) for b in (8, 6, 3, 1)], [4, 3, 3, 1])
        self.assertEqual([M.step_seqs(256, b) for b in (4, 3)], [2, 1])
        self.assertEqual([M.step_seqs(L, 8) for L in (384, 512)], [1, 1])

    def test_block(self):
        for i, (H, L, lengths, radius, ln, grid) in enumerate(CASES):
            B = len(lengths)
            x, wqkv, wo, g = make(H, B, L, seed=70 + i)
            theta = 160000.0 if radius is None else 10000.0
            cos, sin = rope_tables(L, theta)
            ref = reference(x, wqkv, wo, g, cos, sin, lengths, L, ln, radius)
            for depth in (1, 0):
                old = M._PIPE
                M._PIPE = depth
                try:
                    out = run(x, wqkv, wo, g, cos, sin, lengths, L, ln, radius, grid=grid)
                finally:
                    M._PIPE = old
                self.check("%s L=%d len=%s ln=%d grid=%s pipe=%d" % (
                    "global" if radius is None else "slide%d" % radius, L, lengths, ln, grid, depth),
                    out, ref, lengths, L)

    def test_masks_and_rope_are_applied(self):
        H, L = 256, 128
        lengths = [128, 60, 128, 20]
        x, wqkv, wo, g = make(H, 4, L, seed=91)
        cos, sin = rope_tables(L, 10000.0)
        out_g = run(x, wqkv, wo, g, cos, sin, lengths, L, 1, None)
        ref_nomask = reference(x, wqkv, wo, g, cos, sin, [L] * 4, L, 1, None)
        self.assertGreater(float(np.abs(out_g - ref_nomask)[L:L + 60].max()), 0.05)
        out_s = run(x, wqkv, wo, g, cos, sin, lengths, L, 1, 16)
        self.assertGreater(float(np.abs(out_s - out_g)[:L].max()), 0.05)
        out_id = run(x, wqkv, wo, g, np.ones_like(cos), np.zeros_like(sin), lengths, L, 1, None)
        self.assertGreater(float(np.abs(out_id - out_g)[:L].max()), 0.05)

    @unittest.skipUnless(os.environ.get("MB_FULL") == "1", "MB_FULL=1 runs H = 768")
    def test_full_size(self):
        for L, lengths, ln in ((128, [128, 57, 128, 128, 3, 128, 99, 128], 1), (256, [256, 31, 256, 200], 0),
                               (384, [384, 150], 1), (512, [512, 230], 1)):
            H = 768
            x, wqkv, wo, g = make(H, len(lengths), L, seed=101 + L)
            for radius, theta in ((None, 160000.0), (64, 10000.0)):
                cos, sin = rope_tables(L, theta)
                ref = reference(x, wqkv, wo, g, cos, sin, lengths, L, ln, radius)
                out = run(x, wqkv, wo, g, cos, sin, lengths, L, ln, radius)
                self.check("full H=768 L=%d ln=%d radius=%s" % (L, ln, radius), out, ref, lengths, L)


if __name__ == "__main__":
    unittest.main(verbosity=2)
