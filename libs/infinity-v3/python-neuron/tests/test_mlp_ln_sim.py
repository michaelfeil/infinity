"""NKI CPU-simulator correctness of infinity_v3_neuron.kernels.mlp_ln (nki.simulate, trn2 target).

Skipped unless ``nki`` and ``ml_dtypes`` are importable. The simulator approximates the hardware (it does not check
SBUF / PSUM capacity); hardware runs are the final check.

Cases (small shapes; K = hidden, I = intermediate, R = rows):
  * mlp_ln_kernel (resident weights) with exact-erf GELU and tanh GELU, R = 256 (one block) and R = 640 (a full
    512-row block + a 128-row block), up bias, down bias, LayerNorm affine, a non-zero-mean residual.
  * mlp_ln_stream_kernel (streamed weights) on the same inputs: I = 512 (streamed in 128-column chunks) and
    I = 2048 (1024-column chunks).
  * MLP_FULL=1 adds the bge-base shape K = 768, I = 3072, R = 256 (slow on the simulator).
vs a numpy fp32 reference of the BERT MLP with the kernel's bf16 roundings (x, weights, GELU output, LN output).

    NEURON_PLATFORM_TARGET_OVERRIDE=trn2 python -m unittest tests.test_mlp_ln_sim -v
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

from infinity_v3_neuron.kernels import mlp_ln as M

RTOL = 1e-2     # bf16 output: half an ulp is 2 ** -9 = 2e-3 relative, two roundings (v, then + b on the DMA engine)
ATOL = 1e-2


def _erf(x):
    return np.vectorize(math.erf, otypes=[np.float64])(x)


def make(K, I, R, seed):
    bf = ml_dtypes.bfloat16
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((R, K)) * 0.8 + 0.3).astype(bf)
    wi = (rng.standard_normal((I, K)) / math.sqrt(K)).astype(bf)
    wo = (rng.standard_normal((K, I)) / math.sqrt(I)).astype(bf)
    bi = (rng.standard_normal(I) * 0.5).astype(np.float32)
    bo = (rng.standard_normal(K) * 0.5).astype(np.float32)
    g = (1.0 + rng.standard_normal(K) * 0.2).astype(np.float32)
    b = (rng.standard_normal(K) * 0.2).astype(np.float32)
    return x, wi, bi, wo, bo, g, b


def kernel_inputs(x, wi, bi, wo, bo, g, b):
    I, K = wi.shape
    bc = lambda v: np.ascontiguousarray(np.tile(v[None, :], (128, 1)).astype(np.float32))  # noqa: E731
    c = np.ascontiguousarray
    return (x, c(wi.T), c(bi.reshape(I // 128, 128).T), c(wo.T), bc(bo), bc(g), bc(b))


def reference(x, wi, bi, wo, bo, g, b, eps, act):
    bf = ml_dtypes.bfloat16
    xf = x.astype(np.float32)
    z = xf @ wi.astype(np.float32).T + bi
    if act == M.ACT_GELU:
        h = 0.5 * z * (1.0 + _erf(z / math.sqrt(2.0)))
    else:
        h = 0.5 * z * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z ** 3)))
    h = h.astype(np.float32).astype(bf).astype(np.float32)          # the kernel keeps h in bf16
    s = xf + h @ wo.astype(np.float32).T + bo
    mu = s.mean(-1, keepdims=True)
    var = s.var(-1, keepdims=True)
    return ((s - mu) / np.sqrt(var + eps) * g + b).astype(np.float32)


@unittest.skipIf(nki is None, "nki simulator (nki, ml_dtypes) is not installed")
class MlpLnSimTest(unittest.TestCase):
    def check(self, name, out, ref):
        out = np.asarray(out).astype(np.float32)
        self.assertEqual(out.shape, ref.shape, name)
        err = float(np.abs(out - ref).max())
        excess = float((np.abs(out - ref) - RTOL * np.abs(ref)).max())
        cos = float((out * ref).sum() / (np.linalg.norm(out) * np.linalg.norm(ref)))
        print("%-48s max|err| %.3e cos %.6f" % (name, err, cos), flush=True)
        self.assertTrue(bool(np.isfinite(out).all()), name)
        self.assertLess(excess, ATOL, name)
        return out

    def test_fit(self):
        self.assertTrue(M.mlp_weights_fit(768, 3072))
        self.assertFalse(M.mlp_weights_fit(1024, 4096))

    def test_resident(self):
        eps = 1e-12
        for K, I, R in ((256, 512, 256), (256, 512, 640)):
            args = make(K, I, R, seed=R)
            kin = kernel_inputs(*args)
            for act in (M.ACT_GELU, M.ACT_GELU_TANH):
                ref = reference(*args, eps, act)
                out = nki.simulate(M.mlp_ln_kernel)(*kin, eps, act)
                self.check("resident K=%d I=%d R=%d act=%d" % (K, I, R, act), out, ref)

    def test_exact_gelu_differs_from_tanh(self):
        """The exact kernel is closer to the erf reference than to the tanh one (the activation is selected)."""
        K, I, R = 256, 512, 256
        args = make(K, I, R, seed=7)
        out = np.asarray(nki.simulate(M.mlp_ln_kernel)(*kernel_inputs(*args), 1e-12, M.ACT_GELU)).astype(np.float32)
        e_erf = np.abs(out - reference(*args, 1e-12, M.ACT_GELU)).mean()
        e_tanh = np.abs(out - reference(*args, 1e-12, M.ACT_GELU_TANH)).mean()
        print("mean|err| vs erf %.3e vs tanh %.3e" % (e_erf, e_tanh), flush=True)
        self.assertLess(e_erf, e_tanh)

    def test_stream(self):
        eps = 1e-5
        for K, I, R in ((256, 512, 384), (256, 2048, 256)):
            args = make(K, I, R, seed=I)
            ref = reference(*args, eps, M.ACT_GELU)
            out = nki.simulate(M.mlp_ln_stream_kernel)(*kernel_inputs(*args), eps, M.ACT_GELU)
            self.check("stream K=%d I=%d R=%d" % (K, I, R), out, ref)

    @unittest.skipUnless(os.environ.get("MLP_FULL") == "1", "MLP_FULL=1 runs the K=768 I=3072 shape")
    def test_full_size(self):
        args = make(768, 3072, 256, seed=11)
        ref = reference(*args, 1e-12, M.ACT_GELU)
        out = nki.simulate(M.mlp_ln_kernel)(*kernel_inputs(*args), 1e-12, M.ACT_GELU)
        self.check("resident K=768 I=3072 R=256", out, ref)


if __name__ == "__main__":
    unittest.main(verbosity=2)
