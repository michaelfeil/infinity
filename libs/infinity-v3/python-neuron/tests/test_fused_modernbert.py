"""CPU tests for infinity_v3_neuron.fused_modernbert: patched tiny random ModernBERT models must match the unpatched
ones.

``reference=True`` runs a pure-torch implementation of the kernels' math on the packed buffers, so these tests cover
the layer patching, the weight packing, the per-layer-type masks (global key bias / sliding-window bounds from the
model's 4-D masks), the rotary tables from ``position_embeddings``, layer 0's Identity attn_norm and the fallbacks
without a Neuron device. ``KernelPathCpuTest`` drives the kernel-mode forwards (op signatures, bounds packing, the
[B*L, H] views) with torch stub ops of the same signatures, eager and under torch.compile(fullgraph=True). The kernels
themselves are covered by test_mb_block_sim.py / test_mb_mlp_sim.py (NKI simulator) and by hardware runs.
"""
import unittest

try:
    import torch
    import transformers
except ImportError:  # pragma: no cover - environment without torch / transformers
    torch = transformers = None

needs_torch = unittest.skipIf(torch is None, "torch and transformers are required")

if torch is not None:
    from infinity_v3_neuron import fused_attention as fa
    from infinity_v3_neuron import fused_modernbert as fm
    from infinity_v3_neuron.kernels import attn_short as K
    from infinity_v3_neuron.kernels import mb_block as MB

RTOL = ATOL = 1e-4


def tiny(hidden=192, heads=3, inter=256, layers=4, local=32, attn="eager"):
    """Tiny random ModernBERT in fp32 eval mode: layers 0 and 3 global (global_attn_every_n_layers 3), 1 and 2 sliding
    (local_attention 32 -> radius 16)."""
    torch.manual_seed(0)
    config = transformers.ModernBertConfig(hidden_size=hidden, num_attention_heads=heads, intermediate_size=inter,
                                           vocab_size=120, num_hidden_layers=layers, global_attn_every_n_layers=3,
                                           local_attention=local, max_position_embeddings=512, pad_token_id=0,
                                           attn_implementation=attn)
    model = transformers.ModernBertModel(config).eval()
    with torch.no_grad():   # non-trivial LayerNorm weights (default init is ones)
        for m in model.modules():
            if isinstance(m, torch.nn.LayerNorm):
                m.weight.normal_(1.0, 0.2)
    return model


def batch(lengths, L, vocab=120, left=False):
    gen = torch.Generator().manual_seed(1)
    ids = torch.zeros((len(lengths), L), dtype=torch.long)
    mask = torch.zeros((len(lengths), L), dtype=torch.long)
    for r, n in enumerate(lengths):
        span = slice(L - n, L) if left else slice(0, n)
        ids[r, span] = torch.randint(3, vocab, (n,), generator=gen)
        mask[r, span] = 1
    return ids, mask


def output(model, ids, mask, **kw):
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask, **kw).last_hidden_state


@needs_torch
class FusedModernBertCpuTest(unittest.TestCase):
    def compare(self, model, lengths, L, left=False, block=True, mlp=True):
        ids, mask = batch(lengths, L, left=left)
        ref = output(model, ids, mask)
        n = fm.patch_modernbert(model, reference=True, block=block, mlp=mlp)
        try:
            got = output(model, ids, mask)
        finally:
            fm.unpatch_modernbert(model)
        real = mask.bool()
        torch.testing.assert_close(got[real], ref[real], rtol=RTOL, atol=ATOL)
        return n

    def test_config_assumptions(self):
        model = tiny()
        c = model.config
        self.assertFalse(c.norm_bias or c.attention_bias or c.mlp_bias)
        self.assertEqual(c.hidden_activation, "gelu")
        self.assertEqual(c.sliding_window, 16)
        self.assertEqual(c.layer_types, ["full_attention", "sliding_attention", "sliding_attention", "full_attention"])
        self.assertIsInstance(model.layers[0].attn_norm, torch.nn.Identity)
        self.assertIsNone(model.layers[1].attn_norm.bias)

    def test_both_halves_match_with_padding(self):
        model = tiny()
        # rows longer than the window (radius 16), both layer types, right padding incl. a 1-token row
        self.assertEqual(self.compare(model, [100, 37, 128, 1], 128), (4, 4))
        self.compare(model, [64, 64], 64)                  # no padding
        self.compare(model, [80, 20], 96, left=True)       # left padding: real tokens still contiguous

    def test_each_half_alone(self):
        model = tiny()
        self.assertEqual(self.compare(model, [100, 37], 128, mlp=False), (4, 0))
        self.assertEqual(self.compare(model, [100, 37], 128, block=False), (0, 4))
        self.assertEqual(fm.patch_modernbert(model, reference=True, block=False, mlp=False), (0, 0))

    def test_sdpa_boolean_masks(self):
        self.compare(tiny(attn="sdpa"), [90, 33], 112)

    def test_per_row_positions(self):
        model = tiny()
        ids, mask = batch([70, 30], 80)
        pos = torch.arange(80)[None].expand(2, 80).contiguous()  # cos / sin [B, L, D]
        ref = output(model, ids, mask, position_ids=pos)
        fm.patch_modernbert(model, reference=True)
        got = output(model, ids, mask, position_ids=pos)
        fm.unpatch_modernbert(model)
        torch.testing.assert_close(got[mask.bool()], ref[mask.bool()], rtol=RTOL, atol=ATOL)

    def test_block_reference_is_exercised(self):
        model = tiny()
        calls = []
        orig_b, orig_m = fm.block_ref, fm.mlp_ref
        fm.block_ref = lambda *a, **k: calls.append(("block", k.get("kb") is not None, a[7])) or orig_b(*a, **k)
        fm.mlp_ref = lambda *a, **k: calls.append(("mlp",)) or orig_m(*a, **k)
        try:
            fm.patch_modernbert(model, reference=True)
            output(model, *batch([10, 20], 20))
        finally:
            fm.block_ref, fm.mlp_ref = orig_b, orig_m
            fm.unpatch_modernbert(model)
        # per layer: block (global?, ln) then mlp; layer 0 skips the LN, layers 1 / 2 are sliding
        self.assertEqual(calls, [("block", True, 0), ("mlp",), ("block", False, 1), ("mlp",),
                                 ("block", False, 1), ("mlp",), ("block", True, 1), ("mlp",)])

    def test_supersedes_fused_attention(self):
        model = tiny()
        ids, mask = batch([100, 37], 128)
        ref = output(model, ids, mask)
        fa.patch_model(model, "modernbert", reference=True)
        fm.patch_modernbert(model, reference=True, mlp=False)
        calls = []
        attn_fwd = fa._modernbert_forward
        for layer in model.layers:
            layer.attn.forward = (lambda m: lambda *a, **k: calls.append(1) or attn_fwd(m, *a, **k))(layer.attn)
        try:
            got = output(model, ids, mask)
        finally:
            fm.unpatch_modernbert(model)
            fa.unpatch_model(model)
        self.assertEqual(calls, [])
        torch.testing.assert_close(got[mask.bool()], ref[mask.bool()], rtol=RTOL, atol=ATOL)

    def test_fallbacks(self):
        model = tiny()
        ids, mask = batch([10, 20], 20)
        with torch.no_grad():
            ref = model(input_ids=ids, attention_mask=mask, output_attentions=True)
        fm.patch_modernbert(model, reference=True)
        calls = []
        orig_b, orig_m = fm.block_ref, fm.mlp_ref
        fm.block_ref = lambda *a, **k: calls.append("block") or orig_b(*a, **k)
        fm.mlp_ref = lambda *a, **k: calls.append("mlp") or orig_m(*a, **k)
        try:
            # attention probabilities requested: the attention modules run (and record them), the MLP stays fused
            with torch.no_grad():
                got = model(input_ids=ids, attention_mask=mask, output_attentions=True)
            self.assertEqual(len(got.attentions), 4)
            torch.testing.assert_close(got.attentions[0], ref.attentions[0])          # same layer-0 input
            torch.testing.assert_close(got.attentions[1], ref.attentions[1], rtol=RTOL, atol=ATOL)
            torch.testing.assert_close(got.last_hidden_state, ref.last_hidden_state, rtol=RTOL, atol=ATOL)
            self.assertEqual(calls, ["mlp"] * 4)
            # training: both halves fall back
            calls.clear()
            model.train()
            model(input_ids=ids, attention_mask=mask)
            self.assertEqual(calls, [])
        finally:
            fm.block_ref, fm.mlp_ref = orig_b, orig_m
            model.eval()
            fm.unpatch_modernbert(model)
        self.assertFalse(any(hasattr(m, fm.PATCHED_ATTR) or hasattr(m, "_mb_wqkv") for m in model.modules()))

    def test_kernel_mode_patch_rejects(self):
        # fp32 weights / 3 heads: nothing qualifies for the kernels (and no op registration is attempted)
        self.assertEqual(fm.patch_modernbert(tiny()), (0, 0))
        model = tiny(hidden=768, heads=12, inter=128, layers=2).to(torch.bfloat16)
        self.assertTrue(fm.block_supported(model.layers[0], reference=False))
        self.assertTrue(fm.mlp_supported(model.layers[0], reference=False))
        self.assertFalse(fm.block_supported(tiny(heads=3).layers[0], reference=False))
        with_bias = tiny(hidden=768, heads=12, inter=128, layers=2)
        with_bias.layers[1].mlp_norm = torch.nn.LayerNorm(768)
        self.assertFalse(fm.mlp_supported(with_bias.layers[1], reference=True))
        self.assertTrue(MB.supported(768, 12, 64, 512) and not MB.supported(768, 12, 64, 64))

    def test_pack_seq_bounds_layout(self):
        torch.manual_seed(0)
        B, L = 3, 256
        lo, hi = torch.randint(0, 100, (B, L)).float(), torch.randint(100, 256, (B, L)).float()
        bnd = MB.pack_seq_bounds(lo, hi)
        self.assertEqual(tuple(bnd.shape), (128, B * 2 * 2))
        lo2, hi2 = _unpack_seq_bounds(bnd, B, L)
        self.assertTrue(torch.equal(lo2, lo) and torch.equal(hi2, hi))
        self.assertTrue(torch.equal(torch.from_numpy(MB.pack_seq_bounds(lo.numpy(), hi.numpy())), bnd))
        # == the attn_short per-head layout with one head
        self.assertTrue(torch.equal(bnd, K.pack_row_bounds(lo, hi, 1)))


def _unpack_seq_bounds(bnd, B, L):
    nt = L // 128
    b = bnd.reshape(128, B, nt, 2).permute(1, 2, 0, 3).reshape(B, L, 2)
    return b[..., 0], b[..., 1]


_STUBS = {}


def _stub_ops():
    """Torch custom ops with the kernel ops' signatures and layouts, running the references on the packed inputs
    (the bounds are decoded from the packed layout, so a layout error shows up as a mismatch)."""
    if _STUBS:
        return _STUBS

    def heads(x, cos, sin):
        return x.shape[0] // cos.shape[1], cos.shape[1], x.shape[1]

    def make(name, ln):
        @torch.library.custom_op("infinity_test::mb_block_global" + name, mutates_args=())
        def mb_global(x: torch.Tensor, g: torch.Tensor, wqkv: torch.Tensor, wo: torch.Tensor, cos: torch.Tensor,
                      sin: torch.Tensor, kb: torch.Tensor, eps: float) -> torch.Tensor:
            B, L, H = heads(x, cos, sin)
            assert tuple(kb.shape) == (B, L) and kb.dtype == x.dtype and cos.dtype == torch.float32
            return fm.block_ref(x.view(B, L, H), g, wqkv, wo, cos, sin, eps, ln, H // 64, kb=kb).reshape(B * L, H)

        @mb_global.register_fake
        def _(x, g, wqkv, wo, cos, sin, kb, eps):
            return torch.empty_like(x)

        @torch.library.custom_op("infinity_test::mb_block_sliding" + name, mutates_args=())
        def mb_sliding(x: torch.Tensor, g: torch.Tensor, wqkv: torch.Tensor, wo: torch.Tensor, cos: torch.Tensor,
                       sin: torch.Tensor, bnd: torch.Tensor, eps: float) -> torch.Tensor:
            B, L, H = heads(x, cos, sin)
            assert tuple(bnd.shape) == (128, B * (L // 128) * 2) and bnd.dtype == torch.float32
            lo, hi = _unpack_seq_bounds(bnd, B, L)
            return fm.block_ref(x.view(B, L, H), g, wqkv, wo, cos, sin, eps, ln, H // 64, lo=lo,
                                hi=hi).reshape(B * L, H)

        @mb_sliding.register_fake
        def _(x, g, wqkv, wo, cos, sin, bnd, eps):
            return torch.empty_like(x)

        _STUBS["global" + name] = mb_global
        _STUBS["sliding" + name] = mb_sliding

    make("", 1)
    make("_noln", 0)

    @torch.library.custom_op("infinity_test::mb_mlp", mutates_args=())
    def mb_mlp(x: torch.Tensor, g: torch.Tensor, wi: torch.Tensor, wo: torch.Tensor, eps: float) -> torch.Tensor:
        assert x.dim() == 2 and x.shape[0] % 128 == 0
        return fm.mlp_ref(x, g, wi, wo, eps)

    @mb_mlp.register_fake
    def _(x, g, wi, wo, eps):
        return torch.empty_like(x)

    _STUBS["mlp"] = mb_mlp
    return _STUBS


@needs_torch
class KernelPathCpuTest(unittest.TestCase):
    """Kernel-mode forwards with the NKI ops replaced by torch stubs (fp32 on CPU allowed by relaxing the device /
    weight checks), eager and under torch.compile(fullgraph=True)."""

    def setUp(self):
        self.saved = (dict(fm._OPS), fm._device_ok, fm._weights_ok, fm._lnc)
        fm._device_ok = lambda x: True
        fm._weights_ok = lambda layer: True
        fm._lnc = lambda: 1

    def tearDown(self):
        ops, device_ok, weights_ok, lnc = self.saved
        fm._OPS.clear()
        fm._OPS.update(ops)
        fm._device_ok, fm._weights_ok, fm._lnc = device_ok, weights_ok, lnc

    def _check(self, model, lengths, L, expect_block=True, expect_mlp=True):
        ids, mask = batch(lengths, L, vocab=50)
        ref = output(model, ids, mask)
        self.assertEqual(fm.patch_modernbert(model, ops=_stub_ops()), (3, 3))
        calls = []
        stubs = dict(fm._OPS)
        for key in stubs:
            fm._OPS[key] = (lambda k, f: lambda *a: calls.append(k) or f(*a))(key, stubs[key])
        try:
            got = output(model, ids, mask)
            fm._OPS.update(stubs)
            compiled = torch.compile(lambda i, m: output(model, i, m), backend="eager", fullgraph=True)(ids, mask)
        finally:
            fm.unpatch_modernbert(model)
        real = mask.bool()
        torch.testing.assert_close(got[real], ref[real], rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(compiled[real], ref[real], rtol=RTOL, atol=ATOL)
        want = []
        # layer 0 global with Identity attn_norm, layer 1 sliding, layer 2 global with LN
        for kind in ("global_noln", "sliding", "global"):
            want += ([kind] if expect_block else []) + (["mlp"] if expect_mlp else [])
        self.assertEqual(calls, want)

    def test_kernel_path(self):
        # layers 0 / 2 global (layer 0 without attn_norm), layer 1 sliding (local_attention 128 -> radius 64); rows
        # longer than the window
        self._check(_modernbert_12x64(), [256, 200, 90], 256)

    def test_unsupported_length_falls_back(self):
        # L = 192: no block kernel (falls back to the transformers attention); rows 2 * 192 = 384 -> MLP kernel
        self._check(_modernbert_12x64(), [192, 100], 192, expect_block=False)
        # L = 100, B = 1: neither kernel (rows not a multiple of 128)
        self._check(_modernbert_12x64(), [100], 100, expect_block=False, expect_mlp=False)


def _modernbert_12x64():
    torch.manual_seed(0)
    config = transformers.ModernBertConfig(hidden_size=768, num_attention_heads=12, intermediate_size=128,
                                           vocab_size=50, num_hidden_layers=3, global_attn_every_n_layers=2,
                                           local_attention=128, max_position_embeddings=512, pad_token_id=0,
                                           attn_implementation="eager")
    return transformers.ModernBertModel(config).eval()


if __name__ == "__main__":
    unittest.main()
