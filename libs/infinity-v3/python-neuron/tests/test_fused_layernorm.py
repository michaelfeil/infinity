"""fused_layernorm: patching selects the right modules and falls back on CPU (the kernel path needs a Neuron device)."""
import unittest

try:
    import torch
    from transformers import BertConfig, BertModel, XLMRobertaConfig, XLMRobertaModel
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch / transformers not installed")
class FusedLayerNormTest(unittest.TestCase):
    def _check(self, model, inputs):
        import infinity_v3_neuron.fused_layernorm as FL
        FL._OPS["res_ln"] = None  # registration needs torch-neuronx; the CPU path must not call it
        FL.register_ops = lambda: FL._OPS
        model.eval()
        with torch.no_grad():
            ref = model(**inputs).last_hidden_state
            n = FL.patch_layernorm(model)
            got = model(**inputs).last_hidden_state
        self.assertEqual(n, 2 * model.config.num_hidden_layers)
        torch.testing.assert_close(got, ref)  # CPU fp32: falls back to the original LayerNorm, bit-identical

    def test_bert(self):
        cfg = BertConfig(vocab_size=100, hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128)
        ids = torch.randint(5, 100, (2, 16)); mask = torch.ones_like(ids); mask[1, 10:] = 0
        self._check(BertModel(cfg), {"input_ids": ids, "attention_mask": mask})

    def test_xlm_roberta(self):
        cfg = XLMRobertaConfig(vocab_size=100, hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                               intermediate_size=128, max_position_embeddings=40, pad_token_id=1)
        ids = torch.randint(5, 100, (2, 16)); mask = torch.ones_like(ids)
        self._check(XLMRobertaModel(cfg), {"input_ids": ids, "attention_mask": mask})


if __name__ == "__main__":
    unittest.main()
