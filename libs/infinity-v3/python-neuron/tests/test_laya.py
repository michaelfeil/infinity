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


@unittest.skipIf(pack_sequences is None, "torch is not installed")
class StaticCapacityTest(unittest.TestCase):
    """Every planned forward must fit its static question / slot capacity, also for short questions (an empty state
    gives ~20-token questions: more per row than the static grid assumes)."""

    def executor(self):
        import torch
        from infinity_v3_neuron import laya as LY
        ex = object.__new__(LY.NeuronLayaExecutor)
        ex.torch, ex.device, ex.pad_id, ex.kmax_bucket, ex.planner, ex.cost, ex.closed = torch, "cpu", 0, 16, "cost", {}, False
        ex.buckets = [128, 192, 256]
        ex.rows = {128: 64, 192: 40, 256: 32}
        ex.r_buckets = {L: sorted({1, 2, 3, 4, 6, 8, 12, 16} | set(range(8, ex.rows[L] + 1, 8))) for L in ex.buckets}
        seen = []

        class Forward:
            def forward_packed(self, ids, seg, pos, qt, slot, qc, qm, mm):
                seen.append((tuple(ids.shape), tuple(slot.shape), tuple(qc.shape)))
                return torch.zeros(qm.shape, dtype=torch.float32), torch.zeros((qc.shape[0], 3))
        ex.forward = Forward()
        return ex, seen

    def payload(self, lengths, markers):
        import numpy as np
        n, T = len(lengths), max(lengths)
        ids = np.zeros((n, T), np.int64)
        for i, m in enumerate(lengths):
            ids[i, :m] = 5
        marks = [list(range(1, 1 + k)) for k in markers]
        offs = np.cumsum([0] + [len(m) for m in marks])
        return {"batch_size": n, "seq_len": T, "input_ids": ids.ravel(), "lengths": np.array(lengths),
                "kinds": np.zeros(n, np.int64), "question_types": np.zeros(n, np.int64), "marker_offsets": offs,
                "markers": np.array([x for m in marks for x in m], np.int64),
                "output_counts": np.array(markers, np.int64)}

    def test_short_questions_fit_the_static_capacity(self):
        ex, seen = self.executor()
        for lengths, markers in (([21] * 37, [3] * 37),            # empty-state questions: 6 fit 128 tokens by length
                                 ([12] * 100, [2] * 100),          # very short
                                 ([21] * 10 + [150] * 3, [3] * 10 + [16] * 3),
                                 ([40] * 5 + [20] * 9, [16] * 5 + [1] * 9)):
            out = ex._decide(self.payload(lengths, markers))
            self.assertEqual(out.shape[0], len(lengths))
        self.assertTrue(seen)

    def test_rows_respect_the_question_cap(self):
        seqs = [{"ids": [5] * 21, "markers": [1, 2], "qtype": 0} for _ in range(12)]
        (_, seg, *_), rows = pack_sequences(seqs, 128, K=4, max_q_per_row=4)
        self.assertTrue(all(len(r) <= 4 for r in rows))
        self.assertEqual(len(rows), 3)
        (_, _, *_), rows = pack_sequences(seqs, 128, K=4)   # no cap: 6 per row by length
        self.assertEqual(max(len(r) for r in rows), 6)


if __name__ == "__main__":
    unittest.main()
