"""CPU tests for the Laya executor's selection and packing (no Neuron device, no Laya checkpoint needed)."""
import json
import os
import shutil
import tempfile
import unittest

import infinity_v3_neuron as plugin

try:
    import torch  # noqa: F401
    from laya_neuron.runtime import pack_sequences
except ImportError:  # pragma: no cover - torch is optional for the plugin's pure-Python tests
    pack_sequences = None


class LayaSelectionTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)

    def checkpoint(self, name, laya):
        path = os.path.join(self.root, name)
        os.makedirs(path)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump({"model_type": "modernbert"}, f)
        if laya:
            with open(os.path.join(path, "rl_agent_config.json"), "w") as f:
                f.write("{}")
        return path

    def test_laya_checkpoint_selects_laya_before_encoder(self):
        # a Laya checkpoint also has a ModernBERT config.json, which the encoder executor would accept
        self.assertEqual(plugin.select_executor({}, self.checkpoint("laya", laya=True)), "laya")
        self.assertEqual(plugin.select_executor({}, self.checkpoint("encoder", laya=False)), "encoder")
        self.assertIn("laya", plugin.executors())

    def test_non_decision_model_type_is_rejected(self):
        from infinity_v3_neuron.laya import NeuronLayaExecutor
        with self.assertRaisesRegex(ValueError, "decision"):
            NeuronLayaExecutor(self.checkpoint("laya", laya=True), {}, None, "embedding")


@unittest.skipIf(pack_sequences is None, "torch is not installed")
class PackingTest(unittest.TestCase):
    def test_first_fit_packs_without_splitting_and_keeps_segments_apart(self):
        seqs = [{"ids": list(range(10, 10 + n)), "markers": [1, 2], "qtype": t} for n, t in ((60, 0), (50, 1), (40, 2),
                                                                                             (30, 0))]
        (ids, seg, pos, qt, slot, q_cls, q_mk, mm), _ = pack_sequences(seqs, 128, R=4, K=4, pad_id=0)
        self.assertEqual(tuple(ids.shape), (4, 128))
        for row in range(4):
            used = int((seg[row] > 0).sum())
            self.assertLessEqual(used, 128)
            for sid in set(seg[row].tolist()) - {0}:
                span = (seg[row] == sid).nonzero().flatten()
                n = len(span)
                # each sequence is contiguous, restarts its positions at 0 and is one of the inputs, unsplit
                self.assertEqual(int(span[-1] - span[0]) + 1, n)
                self.assertEqual(pos[row, span].tolist(), list(range(n)))
                self.assertIn(n, (60, 50, 40, 30))
        self.assertEqual(int((seg > 0).sum()), 60 + 50 + 40 + 30)
        # every question's CLS slot and marker slots point at its own tokens
        S = slot.shape[1]
        for i, sq in enumerate(seqs):
            r, s = divmod(int(q_cls[i]), S)
            start = int(slot[r, s])
            self.assertEqual(ids[r, start].item(), sq["ids"][0])
            for j, m in enumerate(sq["markers"]):
                rr, ss = divmod(int(q_mk[i, j]), S)
                self.assertEqual((rr, int(slot[rr, ss])), (r, start + m))
                self.assertTrue(bool(mm[i, j]))
            self.assertFalse(bool(mm[i, len(sq["markers"]):].any()))
            self.assertEqual(int(qt[r, start]), sq["qtype"])


if __name__ == "__main__":
    unittest.main()
