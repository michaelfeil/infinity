"""NKI CPU-simulator correctness of infinity_v3_neuron.kernels.mb_mlp (nki.simulate, trn2 target).

Skipped unless ``nki`` and ``ml_dtypes`` are importable. The simulator approximates the hardware (it does not check
SBUF / PSUM capacity); hardware runs are the final check.

mb_mlp_kernel (ModernBERT pre-LN gated MLP + residual) vs a numpy fp32 reference with the kernel's bf16 roundings
(LN output u, gelu(a) * b, the output). Small shapes: K = 256, I = 384 (R = 256 one block; R = 640 a 512-row block
plus a 128-row block), launch grid 2. MB_FULL=1 adds gte-modernbert-base K = 768, I = 1152, R = 512.

    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 python -m unittest tests.test_mb_mlp_sim -v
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

from infinity_v3_neuron.kernels import mb_mlp as M

RTOL = 1e-2
ATOL = 2e-2


def _erf(x):
    return np.vectorize(math.erf, otypes=[np.float64])(x)


def bf_round(a):
    return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def make(K, I, R, seed):
    bf = ml_dtypes.bfloat16
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((R, K)) * 1.5 + 0.3).astype(bf)
    wi = (rng.standard_normal((2 * I, K)) / math.sqrt(K)).astype(bf).astype(np.float32)
    wo = (rng.standard_normal((K, I)) / math.sqrt(I)).astype(bf).astype(np.float32)
    g = (1.0 + rng.standard_normal(K) * 0.2).astype(np.float32)
    return x, wi, wo, g


def kernel_inputs(x, wi, wo, g):
    bf = ml_dtypes.bfloat16
    pk = M.pack_mlp(wi, wo, g)
    return (x, pk["g"], pk["wi"].astype(bf), pk["wo"].astype(bf))


def reference(x, wi, wo, g, eps):
    xf = x.astype(np.float32)
    I = wi.shape[0] // 2
    mu = xf.mean(-1, keepdims=True)
    var = xf.var(-1, keepdims=True)
    u = bf_round((xf - mu) * g / np.sqrt(var + eps))
    z = u @ wi.T
    a, b = z[:, :I], z[:, I:]
    h = bf_round((0.5 * a * (1.0 + _erf(a / math.sqrt(2.0)))) * b)
    return (xf + h @ wo.T).astype(np.float32)


@unittest.skipIf(nki is None, "nki simulator (nki, ml_dtypes) is not installed")
class MbMlpSimTest(unittest.TestCase):
    def check(self, name, out, ref):
        out = np.asarray(out).astype(np.float32)
        self.assertEqual(out.shape, ref.shape, name)
        err = float(np.abs(out - ref).max())
        excess = float((np.abs(out - ref) - RTOL * np.abs(ref)).max())
        d = (out - ref)
        x = ref
        cos = float((out * ref).sum() / (np.linalg.norm(out) * np.linalg.norm(ref)))
        print("%-40s max|err| %.3e excess %.3e cos %.6f rel-l2 %.2e" % (
            name, err, excess, cos, np.linalg.norm(d) / np.linalg.norm(x)), flush=True)
        self.assertTrue(bool(np.isfinite(out).all()), name)
        self.assertLess(excess, ATOL, name)

    def test_small(self):
        eps = 1e-5
        for K, I, R in ((256, 384, 256), (256, 384, 640)):
            args = make(K, I, R, seed=R)
            out = nki.simulate(M.mb_mlp_kernel)(*kernel_inputs(*args), eps)
            self.check("mb_mlp K=%d I=%d R=%d" % (K, I, R), out, reference(*args, eps))

    def test_launch_grid_2(self):
        K, I, R = 256, 384, 512
        args = make(K, I, R, seed=3)
        out = nki.simulate(M.mb_mlp_kernel[2])(*kernel_inputs(*args), 1e-5)
        self.check("mb_mlp grid=2 K=%d I=%d R=%d" % (K, I, R), out, reference(*args, 1e-5))

    def test_gate_is_applied(self):
        """Negative control: swapping the input / gate halves must break the comparison."""
        K, I, R = 256, 384, 256
        x, wi, wo, g = make(K, I, R, seed=5)
        swapped = np.concatenate([wi[I:], wi[:I]], 0)
        out = np.asarray(nki.simulate(M.mb_mlp_kernel)(*kernel_inputs(x, swapped, wo, g), 1e-5)).astype(np.float32)
        self.assertGreater(float(np.abs(out - reference(x, wi, wo, g, 1e-5)).max()), 0.1)

    @unittest.skipUnless(os.environ.get("MB_FULL") == "1", "MB_FULL=1 runs K=768 I=1152 R=512")
    def test_full_size(self):
        args = make(768, 1152, 512, seed=11)
        out = nki.simulate(M.mb_mlp_kernel)(*kernel_inputs(*args), 1e-5)
        self.check("mb_mlp K=768 I=1152 R=512", out, reference(*args, 1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
