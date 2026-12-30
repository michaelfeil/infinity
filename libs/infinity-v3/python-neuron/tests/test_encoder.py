"""CPU tests for the encoder executor: buckets, chunking, row assembly, pooling, detection. No Neuron device needed.

The executor runs eagerly on CPU (``"compile": false``) against tiny random checkpoints saved with transformers; the
reference is the same checkpoint run directly through transformers, one unpadded sequence at a time.
"""
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from infinity_v3_neuron import encoder as enc
import infinity_v3_neuron as plugin

try:
    import torch
    import transformers
except ImportError:  # pragma: no cover - environment without torch / transformers
    torch = transformers = None

needs_torch = unittest.skipIf(torch is None, "torch and transformers are required")


class Response:
    def __init__(self):
        self.result = self.error = None

    def set_result(self, value):
        self.result = value

    def set_exception(self, error):
        self.error = error


def payload(sequences, pooled=(), raw=(), type_ids=None):
    """Infinity's padded payload for ``sequences`` (lists of token ids), padded with 0 as the router does."""
    n, t = len(sequences), max(len(s) for s in sequences)
    ids = np.zeros((n, t), dtype=np.int64)
    mask = np.zeros((n, t), dtype=np.int64)
    types = np.zeros((n, t), dtype=np.int64)
    for i, s in enumerate(sequences):
        ids[i, :len(s)] = s
        mask[i, :len(s)] = 1
        if type_ids is not None:
            types[i, :len(s)] = type_ids[i]
    return {"batch_size": n, "seq_len": t, "input_ids": ids.reshape(-1), "attention_mask": mask.reshape(-1),
            "token_type_ids": types.reshape(-1), "position_ids": np.tile(np.arange(t), n),
            "lengths": np.array([len(s) for s in sequences], dtype=np.int64),
            "pooled_indices": np.array(pooled, dtype=np.int64), "raw_indices": np.array(raw, dtype=np.int64)}


def write_config(path, **config):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)


# ------------------------------------------------------------------------------------------------ pure python
class BucketTest(unittest.TestCase):
    def test_default_buckets_clip_to_the_input_cap(self):
        self.assertEqual(enc.seq_buckets(512, 512), [64, 128, 256, 512])
        self.assertEqual(enc.seq_buckets(300, 512), [64, 128, 256, 320])
        self.assertEqual(enc.seq_buckets(256, 512), [64, 128, 256])
        self.assertEqual(enc.seq_buckets(40, 512), [64])

    def test_long_inputs_double_up_to_a_rounded_top_bucket(self):
        self.assertEqual(enc.seq_buckets(1000, 8192), [64, 128, 256, 512, 1024])
        self.assertEqual(enc.seq_buckets(8192, 8192), [64, 128, 256, 512, 1024, 2048, 4096, 8192])
        self.assertEqual(enc.seq_buckets(8192, 8192, [128, 256]), [128, 256, 8192])  # configured grid: no doubling

    def test_position_offset_bounds_the_top_bucket(self):
        usable = enc.usable_length({"model_type": "xlm-roberta", "max_position_embeddings": 514, "pad_token_id": 1})
        self.assertEqual(usable, 512)
        self.assertEqual(enc.usable_length({"model_type": "roberta", "max_position_embeddings": 512,
                                            "pad_token_id": 1}), 510)
        self.assertEqual(enc.usable_length({"model_type": "bert", "max_position_embeddings": 512}), 512)
        self.assertEqual(enc.seq_buckets(510, 510), [64, 128, 256, 510])
        self.assertEqual(enc.seq_buckets(None, 510), [64, 128, 256, 510])

    def test_configured_buckets(self):
        self.assertEqual(enc.seq_buckets(512, 512, [32, 512, 96]), [32, 96, 512])

    def test_batch_grid_respects_max_tokens(self):
        grid = enc.batch_grid([64, 512, 1024, 8192])
        self.assertEqual(grid[64], [1, 2, 4, 8, 16, 32])
        self.assertEqual(grid[512], [1, 2, 4, 8, 16, 32])
        self.assertEqual(grid[1024], [1, 2, 4, 8, 16])
        self.assertEqual(grid[8192], [1, 2])
        self.assertEqual(enc.batch_grid([32768])[32768], [1])  # always at least the smallest bucket
        self.assertEqual(enc.batch_grid([64], max_batch_requests=5)[64], [1, 2, 4, 8])

    def test_plan_chunks(self):
        seqs = [64, 128, 256]
        grid = enc.batch_grid(seqs, [1, 2, 4], max_tokens=512)  # 64: 1..4, 128: 1..4, 256: 1, 2
        self.assertEqual(enc.plan_chunks([10, 20, 30], seqs, grid), [([2, 1, 0], 64, 4)])
        # longest 200 -> 256 bucket -> chunks of 2; rows are taken longest first
        plan = enc.plan_chunks([10, 200, 70, 5, 30], seqs, grid)
        self.assertEqual(plan, [([1, 2], 256, 2), ([4, 0], 64, 2), ([3], 64, 1)])
        self.assertEqual(sorted(r for rows, _, _ in plan for r in rows), [0, 1, 2, 3, 4])
        with self.assertRaises(ValueError):
            enc.plan_chunks([300], seqs, grid)
        self.assertEqual(enc.plan_chunks([], seqs, grid), [])


class DetectionTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)

    def test_allowlist_laya_and_remote_code(self):
        for model_type in sorted(enc.ENCODER_MODEL_TYPES):
            write_config(os.path.join(self.root, model_type), model_type=model_type)
            self.assertTrue(enc.detect(os.path.join(self.root, model_type)), model_type)
        write_config(os.path.join(self.root, "llama"), model_type="llama")
        self.assertFalse(enc.detect(os.path.join(self.root, "llama")))
        remote = os.path.join(self.root, "remote")
        write_config(remote, model_type="bert", auto_map={"AutoModel": "modeling.NewModel"})
        self.assertFalse(enc.detect(remote))
        laya = os.path.join(self.root, "laya")
        write_config(laya, model_type="bert")
        with open(os.path.join(laya, "rl_agent_config.json"), "w") as f:
            f.write("{}")
        self.assertFalse(enc.detect(laya))
        self.assertFalse(enc.detect(os.path.join(self.root, "missing")))

    def test_registry_selects_encoder(self):
        path = os.path.join(self.root, "bge")
        write_config(path, model_type="bert")
        self.assertEqual(plugin.select_executor({}, path), "encoder")
        self.assertIn("encoder", plugin.executors())

    def test_check_architecture(self):
        self.assertEqual(enc.check_architecture({"model_type": "bert"}), "bert")
        with self.assertRaisesRegex(ValueError, "remote-code"):
            enc.check_architecture({"model_type": "new", "auto_map": {"AutoModel": "x.Y"}}, allow_any_arch=True)
        with self.assertRaisesRegex(ValueError, "allow_any_arch"):
            enc.check_architecture({"model_type": "mpnet"})

    @needs_torch
    def test_allow_any_arch(self):
        self.assertEqual(enc.check_architecture({"model_type": "mpnet"}, allow_any_arch=True), "mpnet")
        with self.assertRaises(ValueError):
            enc.check_architecture({"model_type": "not-a-model"}, allow_any_arch=True)


@needs_torch
class PoolingTest(unittest.TestCase):
    def test_device_and_host_pooling_match_a_reference(self):
        rng = np.random.default_rng(0)
        hidden = rng.standard_normal((3, 8, 4)).astype(np.float32)
        lengths = [8, 3, 1]
        mask = np.zeros((3, 8), dtype=np.int64)
        for i, n in enumerate(lengths):
            mask[i, :n] = 1
        reference = {
            "cls": hidden[:, 0],
            "mean": np.stack([hidden[i, :n].mean(0) for i, n in enumerate(lengths)]),
            "last_token": np.stack([hidden[i, n - 1] for i, n in enumerate(lengths)]),
        }
        for pooling, expected in reference.items():
            device = enc.device_pool(torch, torch.from_numpy(hidden), torch.from_numpy(mask), pooling).numpy()
            np.testing.assert_allclose(device, expected, rtol=1e-6, atol=1e-6, err_msg=pooling)
            host = np.stack([enc.host_pool(hidden[i], n, pooling) for i, n in enumerate(lengths)])
            np.testing.assert_allclose(host, expected, rtol=1e-6, atol=1e-6, err_msg=pooling)
        with self.assertRaises(ValueError):
            enc.host_pool(hidden[0], 8, "splade")


# ------------------------------------------------------------------------------------------------ executor
TINY = dict(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)


@needs_torch
class ExecutorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.root = tempfile.mkdtemp()
        cls.bert = os.path.join(cls.root, "bert")
        transformers.BertModel(transformers.BertConfig(**TINY)).save_pretrained(cls.bert)
        cls.reranker = os.path.join(cls.root, "xlmr")
        xlmr = transformers.XLMRobertaConfig(**TINY, type_vocab_size=1, pad_token_id=1, max_position_embeddings=130,
                                             num_labels=1)
        transformers.XLMRobertaForSequenceClassification(xlmr).save_pretrained(cls.reranker)
        cls.reference = {
            cls.bert: transformers.BertModel.from_pretrained(cls.bert, attn_implementation="eager").eval(),
            cls.reranker: transformers.XLMRobertaForSequenceClassification.from_pretrained(
                cls.reranker, attn_implementation="eager").eval(),
        }

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root)

    def executor(self, path, model_type="embedding", pooling="cls", limits=None, **config):
        config = {"compile": False, "batch_buckets": [1, 2, 4], **config}
        return plugin.create_executor(model_path=path, model_type=model_type, pooling=pooling, dtype="float32",
                                      device_id=0, process_group_index=0, process_group_count=1,
                                      config_json=json.dumps({"backend": "neuron", **config}),
                                      serving_limits=limits or {"max_input_length": 128, "max_batch_tokens": 16384,
                                                                "max_batch_requests": None})

    def hidden(self, sequence, types=None):
        with torch.no_grad():
            ids = torch.tensor([sequence])
            kwargs = {"token_type_ids": torch.tensor([types])} if types is not None else {}
            return self.reference[self.bert](input_ids=ids, **kwargs).last_hidden_state[0].numpy()

    def sequences(self, lengths, seed=1):
        rng = np.random.default_rng(seed)
        return [[2] + rng.integers(3, 100, n - 1).tolist() for n in lengths]

    def test_pooled_embeddings_match_transformers(self):
        sequences = self.sequences([5, 70, 12, 1, 33, 9])  # 70 tokens -> 128 bucket; 6 rows -> chunks of 4
        for pooling in enc.POOLINGS:
            executor = self.executor(self.bert, pooling=pooling)
            self.assertEqual(executor.seqs, [64, 128])
            response = Response()
            order = [3, 0, 5, 1, 4, 2]
            executor.submit("embed", response, payload(sequences, pooled=order))
            self.assertIsNone(response.error, response.error)
            self.assertEqual(response.result.dtype, np.float32)
            self.assertTrue(response.result.flags.c_contiguous)
            expected = np.stack([enc.host_pool(self.hidden(sequences[i]), len(sequences[i]), pooling)
                                 for i in order])
            np.testing.assert_allclose(response.result, expected, rtol=1e-4, atol=1e-5, err_msg=pooling)

    def test_token_types_are_forwarded(self):
        sequences = self.sequences([6, 6])
        types = [[0, 0, 0, 1, 1, 1], [0] * 6]
        response = Response()
        self.executor(self.bert, warmup=False).submit("embed", response,
                                                      payload(sequences, pooled=[0, 1], type_ids=types))
        self.assertIsNone(response.error, response.error)
        np.testing.assert_allclose(response.result[0], self.hidden(sequences[0], types[0])[0], rtol=1e-4, atol=1e-5)
        self.assertGreater(np.abs(response.result[0] - self.hidden(sequences[0])[0]).max(), 1e-4)

    def test_raw_and_pooled_rows_are_assembled_in_order(self):
        sequences = self.sequences([4, 9, 3, 7])
        executor = self.executor(self.bert, pooling="mean", warmup=False)
        response = Response()
        executor.submit("embed", response, payload(sequences, pooled=[2, 0], raw=[3, 1]))
        self.assertIsNone(response.error, response.error)
        expected = [self.hidden(sequences[2]).mean(0)[None], self.hidden(sequences[0]).mean(0)[None],
                    self.hidden(sequences[3]), self.hidden(sequences[1])]
        expected = np.concatenate(expected)
        self.assertEqual(response.result.shape, (2 + 7 + 9, 32))
        np.testing.assert_allclose(response.result, expected, rtol=1e-4, atol=1e-5)
        self.assertEqual(set(executor._fns), {"tokens"})

    def test_classifier_logits_match_transformers(self):
        sequences = self.sequences([5, 90, 17, 2, 40], seed=2)  # XLM-R: positions limit the top bucket to 128
        executor = self.executor(self.reranker, model_type="classifier", batch_buckets=[1, 2])
        self.assertFalse(executor.use_types)
        self.assertEqual(executor.seqs, [64, 128])
        response = Response()
        executor.submit("predict", response, payload(sequences))
        self.assertIsNone(response.error, response.error)
        with torch.no_grad():
            expected = np.concatenate([self.reference[self.reranker](input_ids=torch.tensor([s])).logits.numpy()
                                       for s in sequences])
        self.assertEqual(response.result.shape, (5, 1))
        np.testing.assert_allclose(response.result, expected, rtol=1e-4, atol=1e-5)

    def test_errors_are_delivered_not_raised(self):
        executor = self.executor(self.bert, warmup=False)
        for route, data in (("predict", payload([[2, 3]])), ("decide", payload([[2, 3]])),
                            ("embed", payload(self.sequences([129]), pooled=[0]))):
            response = Response()
            executor.submit(route, response, data)
            self.assertIsInstance(response.error, ValueError, route)
            self.assertIsNone(response.result)
        executor.close()
        response = Response()
        executor.submit("embed", response, payload([[2, 3]], pooled=[0]))
        self.assertIsInstance(response.error, RuntimeError)
        self.assertFalse(executor.healthy())

    def test_rejected_configurations(self):
        with self.assertRaisesRegex(ValueError, "SPLADE"):
            self.executor(self.bert, pooling="splade")
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            self.executor(self.bert, dtype="float16")
        with self.assertRaisesRegex(ValueError, "decision"):
            self.executor(self.bert, model_type="decision")

    def test_sentence_transformers_dense_chain_is_applied(self):
        from safetensors.torch import save_file
        path = os.path.join(self.root, "bert_dense")
        shutil.copytree(self.bert, path)
        torch.manual_seed(3)
        heads = [("2_Dense", 32, 24, True, "torch.nn.modules.activation.Tanh"),
                 ("3_Dense", 24, 16, False, "torch.nn.modules.linear.Identity")]
        modules = [{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                   {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}]
        weights = []
        for i, (name, n_in, n_out, bias, act) in enumerate(heads):
            os.makedirs(os.path.join(path, name))
            w = torch.randn(n_out, n_in) * 0.3
            b = torch.randn(n_out) * 0.1 if bias else None
            save_file({"linear.weight": w, **({"linear.bias": b} if bias else {})},
                      os.path.join(path, name, "model.safetensors"))
            with open(os.path.join(path, name, "config.json"), "w") as f:
                json.dump({"in_features": n_in, "out_features": n_out, "bias": bias, "activation_function": act}, f)
            modules.append({"idx": 2 + i, "name": str(2 + i), "path": name,
                            "type": "sentence_transformers.models.Dense"})
            weights.append((w, b, act.endswith("Tanh")))
        modules.append({"idx": 4, "name": "4", "path": "4_Normalize", "type": "sentence_transformers.models.Normalize"})
        with open(os.path.join(path, "modules.json"), "w") as f:
            json.dump(modules, f)
        sequences = self.sequences([5, 70, 12])
        executor = self.executor(path, pooling="mean", warmup=False)
        self.assertEqual(executor.width, 16)
        response = Response()
        executor.submit("embed", response, payload(sequences, pooled=[2, 0, 1]))
        self.assertIsNone(response.error, response.error)
        expected = []
        for i in (2, 0, 1):
            v = torch.from_numpy(self.hidden(sequences[i]).mean(0))
            for w, b, tanh in weights:
                v = v @ w.T + (b if b is not None else 0)
                v = torch.tanh(v) if tanh else v
            expected.append(v.numpy())
        self.assertEqual(response.result.shape, (3, 16))
        np.testing.assert_allclose(response.result, np.stack(expected), rtol=1e-4, atol=1e-5)
        # token rows have the backbone width, not the projected one: rejected rather than mixed
        response = Response()
        executor.submit("embed", response, payload(sequences, pooled=[0], raw=[1]))
        self.assertIsInstance(response.error, ValueError)
        # classifier and unsupported Sentence Transformers modules are rejected at startup
        with self.assertRaisesRegex(ValueError, "embedding model"):
            self.executor(path, model_type="classifier", warmup=False)
        modules.append({"idx": 5, "name": "5", "path": "5_Quant", "type": "sentence_transformers.models.Quantizer"})
        with open(os.path.join(path, "modules.json"), "w") as f:
            json.dump(modules, f)
        with self.assertRaisesRegex(ValueError, "Quantizer"):
            self.executor(path, warmup=False)
        modules[-1] = {"idx": 5, "name": "5", "path": "../outside", "type": "sentence_transformers.models.Dense"}
        with open(os.path.join(path, "modules.json"), "w") as f:
            json.dump(modules, f)
        with self.assertRaisesRegex(ValueError, "inside the model directory"):
            self.executor(path, warmup=False)

    def test_bfloat16_runs(self):
        response = Response()
        self.executor(self.bert, dtype="bfloat16", warmup=False).submit(
            "embed", response, payload(self.sequences([5]), pooled=[0]))
        self.assertIsNone(response.error, response.error)
        self.assertEqual(response.result.dtype, np.float32)
        np.testing.assert_allclose(response.result[0], self.hidden(self.sequences([5])[0])[0], atol=0.1)


if __name__ == "__main__":
    unittest.main()
