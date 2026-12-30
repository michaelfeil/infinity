"""CPU tests for infinity_v3_neuron.fused_mlp and fused_block: patched tiny random encoders must match the unpatched
ones.

The patches run in ``reference`` mode (pure-torch implementations of the kernels' math on the packed buffers, any
hidden size and head count), so these tests exercise the weight packing (q scale fold, column-packed biases, transposes),
the module patching, the 4-D mask -> key bias conversion, the precedence over fused_attention / fused_layernorm
and the fallbacks, without a Neuron device. The kernels are covered by test_mlp_ln_sim.py / test_attn_block_sim.py (NKI
simulator) and by hardware runs.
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
    from infinity_v3_neuron import fused_block as fb
    from infinity_v3_neuron import fused_layernorm as fl
    from infinity_v3_neuron import fused_mlp as fm

RTOL = ATOL = 1e-4


def tiny(kind, hidden=256, heads=4, inter=512, act="gelu", **extra):
    """Tiny random model in fp32 eval mode, eager attention unless overridden; biases and LayerNorm affine randomised
    so every packed term matters."""
    extra.setdefault("attn_implementation", "eager")
    common = dict(hidden_size=hidden, num_attention_heads=heads, intermediate_size=inter, vocab_size=120,
                  attention_probs_dropout_prob=0.0, hidden_dropout_prob=0.0, hidden_act=act)
    torch.manual_seed(0)
    if kind == "bert":
        config = transformers.BertConfig(num_hidden_layers=2, max_position_embeddings=256, **common, **extra)
        model = transformers.BertModel(config, add_pooling_layer=False)
    elif kind == "xlm-roberta":
        config = transformers.XLMRobertaConfig(num_hidden_layers=2, max_position_embeddings=260, pad_token_id=1,
                                               num_labels=1, **common, **extra)
        model = transformers.XLMRobertaForSequenceClassification(config)
    else:
        config = transformers.RobertaConfig(num_hidden_layers=2, max_position_embeddings=260, pad_token_id=1,
                                            **common, **extra)
        model = transformers.RobertaModel(config, add_pooling_layer=False)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.normal_(0.0, 0.2)
            elif "LayerNorm.weight" in name:
                p.normal_(1.0, 0.2)
    return model.eval()


def batch(lengths, L, pad_id=0, vocab=120):
    gen = torch.Generator().manual_seed(1)
    ids = torch.full((len(lengths), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(lengths), L), dtype=torch.long)
    for r, n in enumerate(lengths):
        ids[r, :n] = torch.randint(3, vocab, (n,), generator=gen)
        mask[r, :n] = 1
    return ids, mask


def output(model, ids, mask):
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask)
    return out.logits if hasattr(out, "logits") else out.last_hidden_state


def compare(test, model, lengths, L, patch, pad_id=0):
    """Unpatched vs patched output on one padded batch; the model is unpatched again afterwards."""
    ids, mask = batch(lengths, L, pad_id=pad_id)
    ref = output(model, ids, mask)
    try:
        test.assertGreater(patch(model), 0)
        got = output(model, ids, mask)
    finally:
        fb.unpatch_block(model)
        fm.unpatch_mlp(model)
    if got.dim() == 3:  # token outputs: padding queries are not defined by the kernel path (the block path)
        real = mask.bool()
        ref, got = ref[real], got[real]
    torch.testing.assert_close(got, ref, rtol=RTOL, atol=ATOL)


@needs_torch
class FusedMlpCpuTest(unittest.TestCase):
    def tearDown(self):
        for m in getattr(self, "_models", []):
            fm.unpatch_mlp(m)
            fb.unpatch_block(m)

    def track(self, m):
        self.__dict__.setdefault("_models", []).append(m)
        return m

    def test_bert_mlp_matches(self):
        model = self.track(tiny("bert"))
        compare(self, model, [40, 17, 64], 64, lambda m: fm.patch_mlp(m, reference=True))
        self.assertEqual(fm.patch_mlp(model, reference=True), 2)
        self.assertEqual(fm.patch_mlp(model, reference=True), 2)            # idempotent
        fm.unpatch_mlp(model)
        self.assertFalse(any(hasattr(m, fm.PATCHED_ATTR) or hasattr(m, "_fm_wiT") for m in model.modules()))

    def test_roberta_family_mlp_matches(self):
        compare(self, self.track(tiny("xlm-roberta")), [50, 9, 33], 50, lambda m: fm.patch_mlp(m, reference=True),
                pad_id=1)
        compare(self, self.track(tiny("roberta")), [31, 12], 40, lambda m: fm.patch_mlp(m, reference=True), pad_id=1)

    def test_tanh_gelu_and_odd_sizes(self):
        # gelu_new -> tanh code; hidden 192 / intermediate 200 (not multiples of 128: reference mode only)
        model = self.track(tiny("bert", hidden=192, heads=3, inter=200, act="gelu_new"))
        self.assertEqual(fm.act_code(model.encoder.layer[0].intermediate), 1)
        compare(self, model, [20, 7], 24, lambda m: fm.patch_mlp(m, reference=True))

    def test_unsupported_activation_not_patched(self):
        model = self.track(tiny("bert", act="relu"))
        self.assertEqual(fm.patch_mlp(model, reference=True), 0)

    def test_pack_up_bias_roundtrip(self):
        v = torch.arange(512, dtype=torch.float32)
        bi = fm.pack_up_bias(v)
        self.assertEqual(tuple(bi.shape), (128, 4))
        self.assertEqual(float(bi[5, 2]), 2 * 128 + 5)
        self.assertTrue(torch.equal(fm.unpack_up_bias(bi), v))

    def test_kernel_mode_falls_back_on_cpu(self):
        """Kernel-mode patch on fp32 / CPU: the original feed-forward runs (bit-identical), the op is never called."""
        model = self.track(tiny("bert"))
        ids, mask = batch([30, 64], 64)
        ref = output(model, ids, mask)
        saved = dict(fm._OPS)
        fm._OPS.update({0: None, 1: None})          # calling them would raise
        try:
            for layer in model.encoder.layer:      # bypass the bf16 check of _supported
                for k, v in fm.pack_mlp(layer).items():
                    layer.output.register_buffer("_fm_" + k, v, persistent=False)
                layer._infinity_original_ffn = layer.feed_forward_chunk
                layer._infinity_mlp_act = fm.act_code(layer.intermediate)
                setattr(layer, fm.PATCHED_ATTR, "kernel")
                layer.feed_forward_chunk = fm._feed_forward.__get__(layer)
            got = output(model, ids, mask)
        finally:
            fm._OPS.clear()
            fm._OPS.update(saved)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_training_falls_back(self):
        model = self.track(tiny("bert"))
        fm.patch_mlp(model, reference=True)
        calls = []
        original = fm.mlp_ref
        fm.mlp_ref = lambda *a, **k: calls.append(1) or original(*a, **k)
        try:
            model.train()
            model(input_ids=batch([10], 16)[0])
            model.eval()
            output(model, *batch([10], 16))
        finally:
            fm.mlp_ref = original
        self.assertEqual(len(calls), 2)            # eval forward only, one per layer

    def test_kernel_patch_rejects_fp32(self):
        model = tiny("bert")
        fm._OPS.setdefault(0, None)                 # skip torch-neuronx registration
        fm._OPS.setdefault(1, None)
        try:
            self.assertEqual(fm.patch_mlp(model), 0)            # fp32 weights: not patched for the kernel
        finally:
            fm._OPS.clear()


@needs_torch
class FusedBlockCpuTest(unittest.TestCase):
    def tearDown(self):
        for m in getattr(self, "_models", []):
            fb.unpatch_block(m)
            fm.unpatch_mlp(m)
            fa.unpatch_model(m)

    def track(self, m):
        self.__dict__.setdefault("_models", []).append(m)
        return m

    def test_bert_block_matches(self):
        model = self.track(tiny("bert"))
        compare(self, model, [40, 17, 64, 1], 64, lambda m: fb.patch_block(m, reference=True))
        compare(self, model, [64, 64], 64, lambda m: fb.patch_block(m, reference=True))    # no padding: mask None

    def test_roberta_family_block_matches(self):
        compare(self, self.track(tiny("xlm-roberta")), [50, 9, 33], 50, lambda m: fb.patch_block(m, reference=True),
                pad_id=1)
        compare(self, self.track(tiny("roberta")), [31, 12], 40, lambda m: fb.patch_block(m, reference=True),
                pad_id=1)

    def test_sdpa_boolean_mask(self):
        compare(self, self.track(tiny("bert", attn_implementation="sdpa")), [40, 17], 48,
                lambda m: fb.patch_block(m, reference=True))

    def test_head_dim_32_block_matches(self):
        # 4 heads x 32 (hidden 128): Wq packed unscaled, the reference scales the fp32 scores by 32 ** -0.5
        compare(self, self.track(tiny("bert", hidden=128, heads=4, inter=256)), [40, 17, 64, 1], 64,
                lambda m: fb.patch_block(m, reference=True))
        compare(self, self.track(tiny("xlm-roberta", hidden=128, heads=4, inter=256)), [50, 9, 33], 50,
                lambda m: fb.patch_block(m, reference=True), pad_id=1)

        def both(m):
            return fb.patch_block(m, reference=True) + fm.patch_mlp(m, reference=True)
        # bge-small shape family: hidden 384 = 12 x 32, intermediate 1536
        compare(self, self.track(tiny("bert", hidden=384, heads=12, inter=1536)), [40, 17, 64], 64, both)

    def test_pack_head_dim_32_unscaled(self):
        """Head dim 32: pack_module keeps Wq / bq unscaled (1/sqrt(32) is not exact in bf16); the d32 op is
        selected and the kernel-side score scale is 32 ** -0.5."""
        model = tiny("bert", hidden=128, heads=4)
        attn = model.encoder.layer[0].attention
        for p in model.parameters():
            p.requires_grad_(False)
        pk = fb.pack_module(attn)
        H = 128
        torch.testing.assert_close(pk["wqk"][:, :H], attn.self.query.weight.t(), rtol=0, atol=0)
        torch.testing.assert_close(fb.unpack_cols(pk["bqk"]), torch.cat([attn.self.query.bias, attn.self.key.bias]),
                                   rtol=0, atol=0)
        self.assertEqual((fb.op_name(32), fb.op_name(64)), ("attn_block_d32", "attn_block"))
        self.assertEqual((fb.pack_scale(64), fb.pack_scale(32)), (0.125, 1.0))
        self.assertEqual(fb.score_scale(64), 1.0)
        self.assertAlmostEqual(fb.score_scale(32), 32 ** -0.5)

    def test_mlp_gate_bge_small(self):
        """fused_mlp admits hidden 384 / intermediate 1536 (bge-small) in bf16; the resident kernel is chosen."""
        from infinity_v3_neuron.kernels.mlp_ln import mlp_weights_fit
        layer = tiny("bert", hidden=384, heads=12, inter=1536).to(torch.bfloat16).encoder.layer[0]
        self.assertTrue(fm._supported(layer, reference=False))
        self.assertTrue(mlp_weights_fit(384, 1536, 2))

    def test_odd_head_count(self):
        # 3 heads x 64 (hidden 192 is not a multiple of 128: reference mode only)
        compare(self, self.track(tiny("bert", hidden=192, heads=3, inter=256)), [20, 9], 24,
                lambda m: fb.patch_block(m, reference=True))

    def test_block_and_mlp_together(self):
        def both(m):
            return fb.patch_block(m, reference=True) + fm.patch_mlp(m, reference=True)
        compare(self, self.track(tiny("bert")), [40, 17, 64], 64, both)
        compare(self, self.track(tiny("xlm-roberta")), [50, 9, 33], 50, both, pad_id=1)

    def test_on_top_of_fused_attention_and_layernorm(self):
        """Executor order: fused_attention + res_ln first, then block / mlp. The block supersedes both on the
        attention half (its children are not called), the mlp supersedes res_ln on BertOutput."""
        model = self.track(tiny("bert"))
        ids, mask = batch([40, 17, 64], 64)
        ref = output(model, ids, mask)
        fa.patch_model(model, "bert", reference=True, mask_mode="kb_accum")
        saved = dict(fl._OPS)
        fl._OPS["res_ln"] = None
        try:
            for module in model.modules():   # res_ln patch (falls back on CPU fp32: the original LayerNorm)
                if type(module).__name__ in ("BertSelfOutput", "BertOutput"):
                    module.forward = fl._forward.__get__(module)
            self.assertEqual(fb.patch_block(model, reference=True), 2)
            self.assertEqual(fm.patch_mlp(model, reference=True), 2)
            seen = []
            hooks = [m.register_forward_hook(lambda mod, i, o: seen.append(type(mod).__name__))
                     for m in model.modules()
                     if type(m).__name__ in ("BertSelfAttention", "BertSelfOutput", "BertIntermediate", "BertOutput")]
            got = output(model, ids, mask)
            for h in hooks:
                h.remove()
        finally:
            fl._OPS.clear()
            fl._OPS.update(saved)
        self.assertEqual(seen, [])           # every child superseded
        real = mask.bool()
        torch.testing.assert_close(got[real], ref[real], rtol=RTOL, atol=ATOL)

    def test_kernel_mode_falls_back_on_cpu(self):
        """Kernel-mode patch on fp32 / CPU: the original forward runs (bit-identical)."""
        model = self.track(tiny("bert"))
        ids, mask = batch([30, 64], 64)
        ref = output(model, ids, mask)
        saved = dict(fb._OPS)
        fb._OPS["attn_block"] = None
        try:
            for module in model.modules():
                if type(module).__name__ == "BertAttention":
                    for k, v in fb.pack_module(module).items():
                        module.register_buffer("_fb_" + k, v, persistent=False)
                    module._infinity_original_forward = module.forward
                    setattr(module, fb.PATCHED_ATTR, "kernel")
                    module.forward = fb._forward.__get__(module)
            got = output(model, ids, mask)
        finally:
            fb._OPS.clear()
            fb._OPS.update(saved)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_attentions_requested_fall_back(self):
        model = self.track(tiny("bert"))
        ids, mask = batch([10, 20], 20)
        with torch.no_grad():
            ref = model(input_ids=ids, attention_mask=mask, output_attentions=True)
            fb.patch_block(model, reference=True)
            got = model(input_ids=ids, attention_mask=mask, output_attentions=True)
        self.assertEqual(len(got.attentions), 2)
        torch.testing.assert_close(got.attentions[0], ref.attentions[0])
        torch.testing.assert_close(got.last_hidden_state, ref.last_hidden_state)

    def test_pack_scale_fold(self):
        """pack_module folds 1/8 into the q weight / bias exactly and keeps k unscaled; bias columns are packed
        bqk[p, c] = [bq / 8 | bk][128 c + p]."""
        model = tiny("bert")
        attn = model.encoder.layer[0].attention
        for p in model.parameters():
            p.requires_grad_(False)
        pk = fb.pack_module(attn)
        H = 256
        self.assertEqual(tuple(pk["wqk"].shape), (H, 2 * H))
        self.assertEqual(tuple(pk["bqk"].shape), (128, 2 * H // 128))
        torch.testing.assert_close(pk["wqk"][:, :H], attn.self.query.weight.t() * 0.125, rtol=0, atol=0)
        torch.testing.assert_close(pk["wqk"][:, H:], attn.self.key.weight.t(), rtol=0, atol=0)
        torch.testing.assert_close(fb.unpack_cols(pk["bqk"]),
                                   torch.cat([attn.self.query.bias * 0.125, attn.self.key.bias]), rtol=0, atol=0)
        bf = attn.self.query.weight.to(torch.bfloat16)
        self.assertTrue(torch.equal((bf * 0.125).float(), bf.float() * 0.125))   # exact in bf16

    def test_kernel_patch_rejects_unsupported(self):
        fb._OPS.setdefault("attn_block", None)
        try:
            self.assertEqual(fb.patch_block(tiny("bert")), 0)                      # fp32 weights
            self.assertEqual(fb.patch_block(tiny("bert", hidden=192, heads=3).to(torch.bfloat16)), 0)  # H % 128
            self.assertEqual(fb.patch_block(tiny("bert", hidden=256, heads=16).to(torch.bfloat16)), 0)  # head dim 16
            self.assertEqual(fb.patch_block(tiny("bert", hidden=256, heads=8).to(torch.bfloat16)), 2)  # head dim 32
            self.assertEqual(fb.patch_block(tiny("bert").to(torch.bfloat16)), 2)
        finally:
            fb._OPS.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
