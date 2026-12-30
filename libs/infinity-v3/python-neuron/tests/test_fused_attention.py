"""CPU tests for infinity_v3_neuron.fused_attention: patched tiny random encoders must match the unpatched ones.

The patch runs in ``reference`` mode (a pure-torch implementation of the kernel's token-major math, any head count),
so these tests exercise the module patching, the 4-D mask -> query bounds conversion, the ModernBERT rotary and
sliding-window handling and the fallbacks without a Neuron device. The kernel itself is covered by
test_attn_short_sim.py (NKI simulator) and by hardware runs.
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
    from infinity_v3_neuron.kernels import attn_short as K

RTOL = ATOL = 1e-4


def tiny(kind, hidden=192, heads=3, **extra):
    """Tiny random model with 3 heads x 64 (hidden 192; ``hidden`` / ``heads`` override, e.g. 128 / 4 for head dim
    32) in fp32 eval mode (eager attention unless overridden: additive float masks; "sdpa" passes boolean masks)."""
    extra.setdefault("attn_implementation", "eager")
    common = dict(hidden_size=hidden, num_attention_heads=heads, intermediate_size=256, vocab_size=120,
                  attention_probs_dropout_prob=0.0, hidden_dropout_prob=0.0)
    torch.manual_seed(0)
    if kind == "bert":
        config = transformers.BertConfig(num_hidden_layers=2, max_position_embeddings=256, **common, **extra)
        model = transformers.BertModel(config, add_pooling_layer=False)
    elif kind == "xlm-roberta":
        config = transformers.XLMRobertaConfig(num_hidden_layers=2, max_position_embeddings=260, pad_token_id=1,
                                               num_labels=1, **common, **extra)
        model = transformers.XLMRobertaForSequenceClassification(config)
    elif kind == "roberta":
        config = transformers.RobertaConfig(num_hidden_layers=2, max_position_embeddings=260, pad_token_id=1,
                                            **common, **extra)
        model = transformers.RobertaModel(config, add_pooling_layer=False)
    else:
        config = transformers.ModernBertConfig(hidden_size=192, num_attention_heads=3, intermediate_size=256,
                                               vocab_size=120, num_hidden_layers=4, global_attn_every_n_layers=3,
                                               local_attention=32, max_position_embeddings=512, pad_token_id=0,
                                               **extra)
        model = transformers.ModernBertModel(config)
    return model.eval()


def batch(lengths, L, pad_id=0, vocab=120, left=False):
    gen = torch.Generator().manual_seed(1)
    ids = torch.full((len(lengths), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(lengths), L), dtype=torch.long)
    for r, n in enumerate(lengths):
        span = slice(L - n, L) if left else slice(0, n)
        ids[r, span] = torch.randint(3, vocab, (n,), generator=gen)
        mask[r, span] = 1
    return ids, mask


def output(model, ids, mask):
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask)
    return out.logits if hasattr(out, "logits") else out.last_hidden_state


@needs_torch
class FusedAttentionCpuTest(unittest.TestCase):
    def compare(self, model, lengths, L, left=False, pad_id=0, mask_mode="bounds"):
        ids, mask = batch(lengths, L, pad_id=pad_id, left=left)
        ref = output(model, ids, mask)
        self.assertTrue(fa.patch_model(model, model.config.model_type, reference=True, mask_mode=mask_mode))
        try:
            got = output(model, ids, mask)
        finally:
            fa.unpatch_model(model)
        real = mask.bool()
        if got.dim() == 3:  # token outputs: padding positions are not defined by the kernel path
            ref, got = ref[real], got[real]
        torch.testing.assert_close(got, ref, rtol=RTOL, atol=ATOL)
        return got

    def test_bert_matches_with_padding(self):
        model = tiny("bert")
        self.compare(model, [40, 17, 64], 64)
        self.compare(model, [64, 64], 64)                  # no padding: transformers passes mask None

    def test_roberta_family_matches(self):
        self.compare(tiny("xlm-roberta"), [50, 9, 33], 50, pad_id=1)
        self.compare(tiny("roberta"), [31, 12], 40, pad_id=1)

    def test_sdpa_boolean_mask(self):
        model = tiny("bert", attn_implementation="sdpa")
        self.compare(model, [40, 17], 48)

    def test_modernbert_global_and_local_layers(self):
        model = tiny("modernbert")
        types = model.config.layer_types
        self.assertIn("sliding_attention", types)
        self.assertIn("full_attention", types)
        self.assertEqual(model.config.sliding_window, 16)
        # rows longer than the window (local_attention 32 -> radius 16), padding in the batch
        self.compare(model, [100, 37, 128], 128)
        self.compare(model, [80, 20], 96, left=True)       # left padding: real tokens are still contiguous

    def test_modernbert_per_row_positions(self):
        model = tiny("modernbert")
        ids, mask = batch([70, 30], 80)
        pos = torch.arange(80)[None].expand(2, 80).contiguous()  # cos / sin [B, L, D]
        with torch.no_grad():
            ref = model(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state
            fa.patch_model(model, "modernbert", reference=True)
            got = model(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state
        fa.unpatch_model(model)
        torch.testing.assert_close(got[mask.bool()], ref[mask.bool()], rtol=RTOL, atol=ATOL)

    def test_head_dim_32_matches(self):
        # 4 heads x 32 (bge-small / MiniLM style): q goes unscaled, the reference scales the fp32 scores
        for mode in ("bounds", "kb_pertile", "kb_accum"):
            self.compare(tiny("bert", hidden=128, heads=4), [40, 17, 64, 1], 64, mask_mode=mode)
            self.compare(tiny("bert", hidden=128, heads=4, attn_implementation="sdpa"), [40, 17], 48, mask_mode=mode)
            self.compare(tiny("xlm-roberta", hidden=128, heads=4), [50, 9, 33], 50, pad_id=1, mask_mode=mode)

    def test_head_dim_32_scale_not_doubled(self):
        """The head-dim-32 forward hands q to the kernel unscaled: the reference receives the raw projection and
        applies 32 ** -0.5 once."""
        model = tiny("bert", hidden=128, heads=4)
        fa.patch_model(model, "bert", reference=True, mask_mode="kb_accum")
        seen = []
        original = K.attn_ref_kb

        def spy(q, k, v, kb, n_heads, scale=1.0):
            seen.append((q.detach().clone(), scale))
            return original(q, k, v, kb, n_heads, scale)

        K.attn_ref_kb = spy
        try:
            output(model, *batch([10, 20], 20))
        finally:
            K.attn_ref_kb = original
            fa.unpatch_model(model)
        self.assertEqual(len(seen), 2)
        self.assertAlmostEqual(seen[0][1], 32 ** -0.5)
        attn = model.encoder.layer[0].attention.self
        emb = model.embeddings(input_ids=batch([10, 20], 20)[0])
        with torch.no_grad():
            torch.testing.assert_close(seen[0][0], attn.query(emb), rtol=0, atol=0)

    def test_key_bias_modes_match(self):
        # the kb reference path (global layers) and bounds (ModernBERT sliding layers) in the same model
        for mode in ("kb_pertile", "kb_accum"):
            self.compare(tiny("bert"), [40, 17, 64], 64, mask_mode=mode)
            self.compare(tiny("xlm-roberta"), [50, 9, 33], 50, pad_id=1, mask_mode=mode)
            self.compare(tiny("bert", attn_implementation="sdpa"), [40, 17], 48, mask_mode=mode)
            self.compare(tiny("modernbert"), [100, 37, 128], 128, mask_mode=mode)
            self.compare(tiny("modernbert"), [80, 20], 96, left=True, mask_mode=mode)

    def test_mask_mode_env(self):
        import os
        model = tiny("bert")
        saved = os.environ.get("INFINITY_NEURON_ATTN_MASK")
        try:
            os.environ["INFINITY_NEURON_ATTN_MASK"] = "kb_accum"
            fa.patch_model(model, "bert", reference=True)
            self.assertEqual({getattr(m, fa.MASK_ATTR) for m in model.modules() if hasattr(m, fa.PATCHED_ATTR)},
                             {"kb_accum"})
            fa.unpatch_model(model)
            self.assertFalse(any(hasattr(m, fa.MASK_ATTR) for m in model.modules()))
            os.environ["INFINITY_NEURON_ATTN_MASK"] = "nope"
            with self.assertRaises(ValueError):
                fa.patch_model(model, "bert", reference=True)
        finally:
            fa.unpatch_model(model)
            if saved is None:
                os.environ.pop("INFINITY_NEURON_ATTN_MASK", None)
            else:
                os.environ["INFINITY_NEURON_ATTN_MASK"] = saved

    def test_key_bias_conversion(self):
        valid = torch.tensor([[1, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], [1, 0, 1, 0, 1, 1]],
                             dtype=torch.bool)
        kb = fa.key_bias(valid)
        self.assertEqual(kb.dtype, torch.bfloat16)
        n = K.KB_NEG
        self.assertEqual(kb.float().tolist(), [[0, 0, 0, n, n, n], [n, n, 0, 0, 0, 0], [0, n, n, n, n, n],
                                               [0, n, 0, n, 0, 0]])
        self.assertEqual(float(torch.tensor(K.KB_NEG).to(torch.bfloat16)), K.KB_NEG)   # exact in bf16
        self.assertTrue(torch.equal(fa.key_bias(valid, torch.float32), kb.float()))
        # same attention as the bounds reference on real queries of contiguous rows
        torch.manual_seed(0)
        q, k, v = (torch.randn(2, 6, 128) for _ in range(3))
        lo, hi = K.row_bounds(valid[:2])
        torch.testing.assert_close(K.attn_ref_kb(q, k, v, kb[:2], 2), K.attn_ref(q, k, v, lo, hi, 2))

    def test_reference_path_is_exercised(self):
        model = tiny("bert")
        fa.patch_model(model, "bert", reference=True, mask_mode="bounds")  # the bounds reference goes through attn_ref
        calls = []
        original = K.attn_ref

        def spy(*args, **kwargs):
            calls.append(args[0].shape)
            return original(*args, **kwargs)

        K.attn_ref = spy
        try:
            output(model, *batch([10, 20], 20))
        finally:
            K.attn_ref = original
            fa.unpatch_model(model)
        self.assertEqual(len(calls), 2)                     # one per layer
        self.assertEqual(tuple(calls[0]), (2, 20, 192))     # token-major [B, L, H*D]
        self.assertEqual(len(fa.patched_modules(model)), 0)

    def test_patched_module_names(self):
        model = tiny("modernbert")
        fa.patch_model(model, "modernbert", reference=True)
        self.assertEqual(fa.patched_modules(model), ["layers.%d.attn" % i for i in range(4)])
        self.assertTrue(fa.patch_model(model, "modernbert", reference=True))  # idempotent
        fa.unpatch_model(model)
        self.assertFalse(any(hasattr(m, fa.PATCHED_ATTR) for m in model.modules()))

    def test_kernel_path_rejects_unsupported_shapes(self):
        # 3 heads: never patched for the kernel
        self.assertFalse(fa.patch_model(tiny("bert"), "bert"))
        self.assertFalse(K.supported(3, 64, 128))
        self.assertTrue(K.supported(12, 32, 128))           # MiniLM-L6 / bge-small: head dim 32 (BERT-style)
        self.assertTrue(all(K.supported(12, 32, L) for L in (128, 256, 384, 512)))
        self.assertFalse(K.supported(12, 32, 128, rope=True))   # no fused-rotary head-dim-32 kernel
        self.assertFalse(K.supported(12, 32, 64))
        self.assertFalse(K.supported(12, 16, 128))
        self.assertFalse(K.supported(12, 64, 64))
        self.assertTrue(K.supported(12, 64, 384) and K.supported(16, 64, 512))
        # 12 x 64: only bfloat16 weights qualify for the kernel
        self.assertFalse(fa.patch_model(_bert_12x64(torch.float32), "bert"))
        attn = _bert_12x64(torch.bfloat16).encoder.layer[0].attention.self
        self.assertTrue(fa._module_supported(attn, 12, 64, reference=False))
        attn = _bert_12x32(torch.bfloat16).encoder.layer[0].attention.self
        self.assertTrue(fa._module_supported(attn, 12, 32, reference=False))
        self.assertFalse(fa._module_supported(attn, 12, 32, reference=False, rope=True))
        self.assertFalse(fa.patch_model(_bert_12x32(torch.float32), "bert"))

    def test_fallback_runs_original_forward(self):
        # reference-patched but asking for attention probabilities: the original forward runs and returns them
        model = tiny("bert")
        ids, mask = batch([10, 20], 20)
        with torch.no_grad():
            ref = model(input_ids=ids, attention_mask=mask, output_attentions=True)
            fa.patch_model(model, "bert", reference=True)
            got = model(input_ids=ids, attention_mask=mask, output_attentions=True)
        fa.unpatch_model(model)
        self.assertEqual(len(got.attentions), 2)
        torch.testing.assert_close(got.attentions[0], ref.attentions[0])
        torch.testing.assert_close(got.last_hidden_state, ref.last_hidden_state)
        # training mode falls back too
        model.train()
        fa.patch_model(model, "bert", reference=True)
        calls = []
        original = K.attn_ref
        K.attn_ref = lambda *a, **k: calls.append(1) or original(*a, **k)
        try:
            model(input_ids=ids, attention_mask=mask)
        finally:
            K.attn_ref = original
            fa.unpatch_model(model)
        self.assertEqual(calls, [])

    def test_mask_conversion(self):
        L = 6
        valid = torch.tensor([[1, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 1]], dtype=torch.bool)
        additive = torch.where(valid, 0.0, torch.finfo(torch.float32).min)[:, None, None, :].expand(2, 1, L, L)
        self.assertTrue(torch.equal(fa.key_valid(additive, 2, L, "cpu"), valid))
        self.assertTrue(torch.equal(fa.key_valid(additive.to(torch.bfloat16), 2, L, "cpu"), valid))
        self.assertTrue(torch.equal(fa.key_valid(valid[:, None, None, :].expand(2, 1, L, L), 2, L, "cpu"), valid))
        self.assertTrue(fa.key_valid(None, 2, L, "cpu").all())
        lo, hi = fa.query_bounds(valid)
        self.assertEqual(lo.tolist(), [[0.0] * L, [2.0] * L])
        self.assertEqual(hi.tolist(), [[3.0] * L, [6.0] * L])
        # sliding window radius 1: |i - j| <= 1 within the real tokens; far padding queries get [0, 1)
        lo, hi = fa.query_bounds(valid, 1)
        self.assertEqual(lo.tolist(), [[0, 0, 1, 2, 0, 0], [0, 2, 2, 2, 3, 4]])
        self.assertEqual(hi.tolist(), [[2, 3, 3, 3, 1, 1], [1, 3, 4, 5, 6, 6]])

    def test_sliding_bounds_match_transformers_mask(self):
        from transformers.masking_utils import sliding_window_bidirectional_overlay
        L, radius = 300, 64
        mask = torch.zeros((2, L), dtype=torch.long)
        mask[0, :L] = 1
        mask[1, :170] = 1
        lo, hi = K.row_bounds(mask, radius)
        i = torch.arange(L)[:, None]
        j = torch.arange(L)[None, :]
        band = sliding_window_bidirectional_overlay(radius)(0, 0, i, j)
        for r in range(2):
            allowed = band & mask[r].bool()[None, :]
            mine = (j >= lo[r][:, None]) & (j < hi[r][:, None])
            real = mask[r].bool()
            self.assertTrue(torch.equal(mine[real], allowed[real]))
        bnd = K.sliding_bounds(mask[:, :256], 12, radius)
        self.assertEqual(tuple(bnd.shape), (128, 2 * 12 * 2 * 2))
        # pack_row_bounds == pack_bounds of the per-head repeat (bh = r*H + h)
        lo, hi = K.row_bounds(mask[:, :256], radius)
        rep = lambda x: x[:, None, :].expand(2, 12, 256).reshape(24, 256, 1)  # noqa: E731
        self.assertTrue(torch.equal(bnd, K.pack_bounds(rep(lo), rep(hi))))
        self.assertTrue(torch.equal(K.padding_bounds(mask[:, :256], 12),
                                    K.pack_row_bounds(*K.row_bounds(mask[:, :256]), 12)))

    def test_head_groups(self):
        self.assertEqual([K.head_group(16, L, 16) for L in K.SEQ_LENS], [8, 4, 2, 2])
        self.assertEqual([K.head_group(12, L, 12) for L in K.SEQ_LENS], [6, 4, 2, 2])
        self.assertEqual(K.head_group(3, 128, 12), 3)       # odd only: per-head QK^T path
        self.assertEqual([K.head_group(12, L, 12, d=32) for L in K.SEQ_LENS], [12, 4, 4, 4])

    def test_plugin_import_does_not_import_nki(self):
        import subprocess
        import sys
        code = ("import sys, infinity_v3_neuron, infinity_v3_neuron.encoder; "
                "print(any(m == 'nki' or m.startswith('nki.') or m == 'torch' for m in sys.modules))")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "False")


def _unpack_bounds(bnd, n, L, H):
    """Inverse of pack_bounds: bnd [128, n*H*nt*2] -> (lo, hi) [n*H, L]."""
    nt = L // 128
    b = bnd.reshape(128, n * H, nt, 2).permute(1, 2, 0, 3).reshape(n * H, L, 2)
    return b[..., 0], b[..., 1]


_STUBS = {}


def _stub_ops():
    """Torch custom ops with the kernel ops' signatures and layouts; they decode the packed bounds and run the
    reference (per head, so a bounds layout error shows up as a mismatch)."""
    if _STUBS:
        return _STUBS

    def heads_kb(q, k, v, kb, d=64):
        n, L, HD = q.shape
        assert tuple(kb.shape) == (n, L) and kb.dtype == v.dtype, (kb.shape, kb.dtype)
        return K.attn_ref_kb(q, k, v, kb, HD // d, K.score_scale(d)).reshape(n * L, HD)

    def heads(q, k, v, bnd, d=64):
        n, L, HD = q.shape
        H = HD // d
        lo, hi = _unpack_bounds(bnd, n, L, H)
        out = [K.attn_ref(q[..., h * d:(h + 1) * d], k[..., h * d:(h + 1) * d], v[..., h * d:(h + 1) * d],
                          lo.reshape(n, H, L)[:, h], hi.reshape(n, H, L)[:, h], 1, K.score_scale(d))
               for h in range(H)]
        return torch.cat(out, -1).reshape(n * L, HD)

    @torch.library.custom_op("infinity_test::attn_tt", mutates_args=())
    def attn_tt(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
        return heads(q, k, v[..., v.shape[-1] - q.shape[-1]:], bnd)

    @attn_tt.register_fake
    def _(q, k, v, bnd):
        return q.new_empty((q.shape[0] * q.shape[1], q.shape[2]))

    @torch.library.custom_op("infinity_test::attn_ttr", mutates_args=())
    def attn_ttr(cos: torch.Tensor, sin: torch.Tensor, qkv: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
        n, L, W = qkv.shape
        H = W // 192
        q, k = K.rope_ref(qkv, cos.expand(n, L, 64), sin.expand(n, L, 64), H)
        return heads(q, k, qkv[..., 2 * H * 64:], bnd)

    @attn_ttr.register_fake
    def _(cos, sin, qkv, bnd):
        return qkv.new_empty((qkv.shape[0] * qkv.shape[1], qkv.shape[2] // 3))

    _STUBS.update(tt=attn_tt, ttr=attn_ttr)

    # head dim 32: q arrives unscaled, the stub (like the kernel) applies 32 ** -0.5
    @torch.library.custom_op("infinity_test::attn_tt32", mutates_args=())
    def attn_tt32(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
        return heads(q, k, v[..., v.shape[-1] - q.shape[-1]:], bnd, 32)

    @attn_tt32.register_fake
    def _(q, k, v, bnd):
        return q.new_empty((q.shape[0] * q.shape[1], q.shape[2]))

    _STUBS["tt32"] = attn_tt32

    for suffix in ("_kbp", "_kba"):
        def make(suffix):
            @torch.library.custom_op("infinity_test::attn_tt" + suffix, mutates_args=())
            def tt_kb(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kb: torch.Tensor) -> torch.Tensor:
                return heads_kb(q, k, v[..., v.shape[-1] - q.shape[-1]:], kb)

            @tt_kb.register_fake
            def _(q, k, v, kb):
                return q.new_empty((q.shape[0] * q.shape[1], q.shape[2]))

            @torch.library.custom_op("infinity_test::attn_ttr" + suffix, mutates_args=())
            def ttr_kb(cos: torch.Tensor, sin: torch.Tensor, qkv: torch.Tensor, kb: torch.Tensor) -> torch.Tensor:
                n, L, W = qkv.shape
                H = W // 192
                q, k = K.rope_ref(qkv, cos.expand(n, L, 64), sin.expand(n, L, 64), H)
                return heads_kb(q, k, qkv[..., 2 * H * 64:], kb)

            @ttr_kb.register_fake
            def _(cos, sin, qkv, kb):
                return qkv.new_empty((qkv.shape[0] * qkv.shape[1], qkv.shape[2] // 3))

            @torch.library.custom_op("infinity_test::attn_tt32" + suffix, mutates_args=())
            def tt32_kb(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kb: torch.Tensor) -> torch.Tensor:
                return heads_kb(q, k, v[..., v.shape[-1] - q.shape[-1]:], kb, 32)

            @tt32_kb.register_fake
            def _(q, k, v, kb):
                return q.new_empty((q.shape[0] * q.shape[1], q.shape[2]))

            _STUBS["tt" + suffix] = tt_kb
            _STUBS["ttr" + suffix] = ttr_kb
            _STUBS["tt32" + suffix] = tt32_kb
        make(suffix)
    return _STUBS


@needs_torch
class KernelPathCpuTest(unittest.TestCase):
    """The kernel-path forwards (attn_tt / attn_ttr wrappers, bounds packing, row chunking, output layout) with the
    NKI ops replaced by torch stubs of the same signature, eager and under torch.compile(fullgraph=True)."""

    def setUp(self):
        self.saved = (dict(K._OPS), fa._kernel_ok, K.MAX_TILES)
        K._OPS.clear()
        K._OPS.update(_stub_ops())

    def tearDown(self):
        ops, kernel_ok, max_tiles = self.saved
        K._OPS.clear()
        K._OPS.update(ops)
        fa._kernel_ok = kernel_ok
        K.MAX_TILES = max_tiles

    def test_wrappers_match_reference(self):
        torch.manual_seed(0)
        H, L, n = 12, 256, 3
        mask = torch.zeros((n, L), dtype=torch.long)
        for r, length in enumerate((256, 100, 7)):
            mask[r, :length] = 1
        q = torch.randn(n, L, H * 64) * 0.125
        k, v = torch.randn(n, L, H * 64), torch.randn(n, L, H * 64)
        lo, hi = K.row_bounds(mask)
        K.MAX_TILES = 2 * H * (L // 128)   # force 2 rows per call: exercises the row chunking
        torch.testing.assert_close(K.attn_tt(q, k, v, lo, hi, H), K.attn_ref(q, k, v, lo, hi, H))
        qkv = torch.randn(n, L, 3 * H * 64)
        cos, sin = torch.randn(1, L, 64), torch.randn(1, L, 64)
        lo, hi = K.row_bounds(mask, 64)
        q, k = K.rope_ref(qkv, cos, sin, H)
        want = K.attn_ref(q, k, qkv[..., 2 * H * 64:], lo, hi, H)
        torch.testing.assert_close(K.attn_ttr(qkv, cos, sin, lo, hi, H), want)
        torch.testing.assert_close(K.attn_ttr(qkv, cos.expand(n, L, 64), sin.expand(n, L, 64), lo, hi, H), want)

    def test_kb_wrappers_match_reference(self):
        torch.manual_seed(0)
        H, L, n = 12, 256, 3
        mask = torch.zeros((n, L), dtype=torch.long)
        for r, length in enumerate((256, 100, 7)):
            mask[r, :length] = 1
        q = torch.randn(n, L, H * 64) * 0.125
        k, v = torch.randn(n, L, H * 64), torch.randn(n, L, H * 64)
        lo, hi = K.row_bounds(mask)
        kb = K.key_bias(mask, torch.float32)
        K.MAX_TILES = 2 * H * (L // 128)
        for mode in ("kb_pertile", "kb_accum"):
            torch.testing.assert_close(K.attn_tt_kb(q, k, v, kb, H, mode), K.attn_ref(q, k, v, lo, hi, H))
            qkv = torch.randn(n, L, 3 * H * 64)
            cos, sin = torch.randn(1, L, 64), torch.randn(1, L, 64)
            qr, kr = K.rope_ref(qkv, cos, sin, H)
            want = K.attn_ref(qr, kr, qkv[..., 2 * H * 64:], lo, hi, H)
            torch.testing.assert_close(K.attn_ttr_kb(qkv, cos, sin, kb, H, mode), want)

    def _patched(self, model, mode="bounds"):
        fa._kernel_ok = lambda module, hidden, n_heads, head_dim, mask, reference: (
            not module.training and K.supported(n_heads, head_dim, hidden.shape[1]))
        attn_types = (transformers.models.bert.modeling_bert.BertSelfAttention,
                      transformers.models.modernbert.modeling_modernbert.ModernBertAttention)
        for m in model.modules():   # kernel-mode patch without torch-neuronx (the ops are the stubs above)
            if isinstance(m, attn_types):
                m._infinity_original_forward = m.forward
                setattr(m, fa.PATCHED_ATTR, "kernel")
                setattr(m, fa.MASK_ATTR, mode)
                fwd = fa._modernbert_forward if hasattr(m, "Wqkv") else fa._bert_forward
                m.forward = fwd.__get__(m)
        return model

    def _check(self, model, lengths, L, mode="bounds"):
        ids, mask = batch(lengths, L, vocab=50)
        ref = output(model, ids, mask)
        self._patched(model, mode)
        got = output(model, ids, mask)
        torch._dynamo.reset()  # many tests compile in one process; keep under dynamo's recompile limit
        compiled = torch.compile(lambda i, m: output(model, i, m), backend="eager", fullgraph=True)(ids, mask)
        fa.unpatch_model(model)
        real = mask.bool()
        torch.testing.assert_close(got[real], ref[real], rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(compiled[real], ref[real], rtol=RTOL, atol=ATOL)

    def test_bert_kernel_path(self):
        self._check(_bert_12x64(torch.float32), [128, 60], 128)

    def test_kb_kernel_paths(self):
        for mode in ("kb_pertile", "kb_accum"):
            self._check(_bert_12x64(torch.float32), [128, 60], 128, mode)
            self._check(_modernbert_12x64(), [256, 200, 90], 256, mode)

    def test_modernbert_kernel_path(self):
        self._check(_modernbert_12x64(), [256, 200, 90], 256)

    def test_bert_head_dim_32_kernel_path(self):
        # 12 heads x 32 (hidden 384, bge-small / MiniLM): attn_tt32 ops, q unscaled
        for mode in ("bounds", "kb_pertile", "kb_accum"):
            self._check(_bert_12x32(torch.float32), [128, 60, 1], 128, mode)

    def test_head_dim_32_wrappers(self):
        torch.manual_seed(0)
        H, L, n = 12, 128, 2
        mask = torch.zeros((n, L), dtype=torch.long)
        mask[0, :128] = 1
        mask[1, :33] = 1
        q, k, v = (torch.randn(n, L, H * 32) for _ in range(3))
        lo, hi = K.row_bounds(mask)
        want = K.attn_ref(q * 32 ** -0.5, k, v, lo, hi, H)      # scaling q first == scaling the scores
        torch.testing.assert_close(K.attn_tt(q, k, v, lo, hi, H), want, rtol=1e-5, atol=1e-5)
        kb = K.key_bias(mask, torch.float32)
        for mode in ("kb_pertile", "kb_accum"):
            torch.testing.assert_close(K.attn_tt_kb(q, k, v, kb, H, mode), want, rtol=1e-5, atol=1e-5)
        with self.assertRaises(ValueError):
            K.attn_tt(q[..., :H * 16], k[..., :H * 16], v[..., :H * 16], lo, hi, H)   # head dim 16


def _modernbert_12x64():
    torch.manual_seed(0)
    config = transformers.ModernBertConfig(hidden_size=768, num_attention_heads=12, intermediate_size=64,
                                           vocab_size=50, num_hidden_layers=2, global_attn_every_n_layers=2,
                                           local_attention=128, max_position_embeddings=512, pad_token_id=0,
                                           attn_implementation="eager")
    return transformers.ModernBertModel(config).eval()


def _bert_12x32(dtype):
    torch.manual_seed(0)
    config = transformers.BertConfig(hidden_size=384, num_attention_heads=12, num_hidden_layers=1,
                                     intermediate_size=64, vocab_size=50, max_position_embeddings=128,
                                     attn_implementation="eager")
    return transformers.BertModel(config, add_pooling_layer=False).to(dtype).eval()


def _bert_12x64(dtype):
    torch.manual_seed(0)
    config = transformers.BertConfig(hidden_size=768, num_attention_heads=12, num_hidden_layers=1,
                                     intermediate_size=64, vocab_size=50, max_position_embeddings=128,
                                     attn_implementation="eager")
    return transformers.BertModel(config, add_pooling_layer=False).to(dtype).eval()


if __name__ == "__main__":
    unittest.main()
