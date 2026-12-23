"""CPU tests for the strands executor with a fake strands-decider backend: replica environment, NUMA split,
row grouping by shared state and images, the readout arithmetic and the decide payload. Needs strands_decider
(its core is torch-free) only for the readout comparison; skipped without it."""
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import infinity_v3_neuron as plugin
from infinity_v3_neuron import strands

H = 16
NEURON_LS = """
| NEURON | NEURON |  NEURON  | NEURON |   CONNECTED   |     PCI      |      CPU      | NUMA |
| DEVICE | CORES  | CORE IDS | MEMORY |    DEVICES    |     BDF      |   AFFINITY    | NODE |
| 0      | 4      | 0-3      | 96 GB  | 12, 3, 4, 1   | 0000:cc:00.0 | 48-71         | 1    |
| 1      | 4      | 4-7      | 96 GB  | 13, 0, 5, 2   | 0000:b5:00.0 | 48-71         | 1    |
| 2      | 4      | 8-11     | 96 GB  | 14, 1, 6, 3   | 0000:b6:00.0 | 72-95         | 1    |
"""


class Placement:
    def __init__(self, first, count, lnc):
        self.first, self.count, self.lnc = first, count, lnc


class FakeBackend:
    tp = 4
    takes_images = False

    def __init__(self):
        self.calls = []
        self.warm_s = {}
        self.applies_readout = True

    def forward(self, state, questions):
        self.calls.append(("text", list(state), [list(q) for q in questions], None))
        rng = np.random.default_rng(len(state) * 1000 + sum(len(q) for q in questions))
        return rng.standard_normal((len(questions), H)).astype(np.float32)

    def forward_patches(self, state, questions, images):
        hidden = self.forward(state, questions)
        self.calls[-1] = ("images", list(state), [list(q) for q in questions], images)
        return hidden


def payload(rows, prefixes, ks, kinds=None):
    kinds = kinds or [4] * len(rows)
    return {
        "batch_size": len(rows),
        "kinds": np.asarray(kinds),
        "output_counts": np.asarray(ks),
        "packed_input_ids": np.concatenate([np.asarray(r, dtype=np.int64) for r in rows]),
        "cumulative_seq_lengths": np.cumsum([0] + [len(r) for r in rows]),
        "prefix_lengths": np.asarray(prefixes),
        "image_refs": np.zeros(0, dtype=np.int64),
    }


class ReplicaEnvironmentTest(unittest.TestCase):
    def test_env_follows_the_placement(self):
        env = strands._replica_env({"env": {"STRANDS_NEURON_MOE_ROUTED": 2048}, "vision": True}, Placement(8, 4, 2))
        self.assertEqual(env["STRANDS_NEURON_TP"], "4")
        self.assertEqual(env["STRANDS_NEURON_CORES"], "8-11")
        self.assertEqual(env["STRANDS_NEURON_PORT"], "29602")
        self.assertEqual(env["NEURON_RT_ROOT_COMM_ID"], "127.0.0.1:62202")
        self.assertEqual(env["NEURON_LOGICAL_NC_CONFIG"], "2")
        self.assertEqual(env["STRANDS_NEURON_MOE_ROUTED"], "2048")
        self.assertEqual(env["STRANDS_NEURON_VISION"], "1")
        self.assertTrue(all(env[k] == "1" for k in strands._ONE_THREAD))
        self.assertEqual(env["STRANDS_NEURON_HOST_BLAS_THREADS"], "1")

    def test_numa_share_per_replica(self):
        # two devices (8 logical cores at LNC=2) on vCPUs 48-71: two 4-core replicas, 12 vCPUs each
        self.assertEqual(strands.numa_cpus(0, 4, 2, NEURON_LS), set(range(48, 60)))
        self.assertEqual(strands.numa_cpus(4, 4, 2, NEURON_LS), set(range(60, 72)))
        # LNC=1 doubles the logical cores: an 8-core replica on cores 8-15 takes the node's second half
        self.assertEqual(strands.numa_cpus(8, 8, 1, NEURON_LS), set(range(60, 72)))
        self.assertEqual(strands._parse_cpus("0-2,5"), {0, 1, 2, 5})

    def test_registered_and_detected(self):
        self.assertIn("strands", plugin.executors())
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "decision_config.json"), "w") as f:
                json.dump({"interface": "strands-decider"}, f)
            self.assertEqual(plugin.select_executor({}, d), "strands")


@unittest.skipUnless(__import__("importlib").util.find_spec("strands_decider"), "needs strands_decider")
class DecideTest(unittest.TestCase):
    def setUp(self):
        from strands_decider.core.readout import readout_logits

        self.readout_logits = readout_logits
        self.weight = np.random.default_rng(1).standard_normal((255, H)).astype(np.float32)
        self.fake = FakeBackend()
        neuron = types.ModuleType("strands_decider.backends.neuron")
        neuron.load_backend = lambda path, max_length: self.fake
        for target in (mock.patch.dict(sys.modules, {"strands_decider.backends.neuron": neuron}),
                       mock.patch("strands_decider.core.load_readout", lambda path: self.weight),
                       mock.patch.dict(os.environ, {}),
                       mock.patch("multiprocessing.set_executable")):
            target.start()
            self.addCleanup(target.stop)
        self.ex = strands.StrandsExecutor(model_path="/x", model_type="decision", config={"cpusets": "none"},
                                          placement=Placement(0, 4, 2), serving_limits={"max_input_length": 8192})

    def test_groups_by_state_and_applies_the_core_readout(self):
        s1, s2 = [2, 105, 7, 8], [2, 105, 9]
        rows = [s1 + [11, 12], s1 + [13], s2 + [14, 15, 16], s1 + [17]]
        out = self.ex.decide(payload(rows, [4, 4, 3, 4], [2, 5, 3, 255]))
        self.assertEqual([c[1:3] for c in self.fake.calls],
                         [(s1, [[11, 12], [13]]), (s2, [[14, 15, 16]]), (s1, [[17]])])
        self.assertEqual(out.shape, (4, 256))
        self.assertTrue((out[:, -1] == 1).all())
        z = self.readout_logits(self.weight, FakeBackend().forward(s1, [[11, 12], [13]]))
        np.testing.assert_array_equal(out[0, :2], z[0, :2])
        np.testing.assert_array_equal(out[1, :5], z[1, :5])
        self.assertFalse(self.fake.applies_readout)

    def test_packing_sends_the_text_groups_in_one_forward_many(self):
        """With cross-request packing on, every text group of the batch goes to one forward_many call (which
        packs them into shared device passes); the answers are those of one forward per group."""
        s1, s2 = [2, 105, 7, 8], [2, 105, 9]
        rows = [s1 + [11, 12], s1 + [13], s2 + [14, 15, 16], s1 + [17]]
        want = self.ex.decide(payload(rows, [4, 4, 3, 4], [2, 5, 3, 255]))
        seen = []
        self.fake.max_requests_per_pass = 4
        self.fake.forward_many = lambda reqs: seen.append(reqs) or [self.fake.forward(s, q) for s, q in reqs]
        got = self.ex.decide(payload(rows, [4, 4, 3, 4], [2, 5, 3, 255]))
        self.assertEqual(seen, [[(s1, [[11, 12], [13]]), (s2, [[14, 15, 16]]), (s1, [[17]])]])
        np.testing.assert_array_equal(got, want)
        self.assertEqual(self.ex._stats, {"batches": 2, "requests": 6, "max_requests": 3})

    def test_warmup_rows_and_other_kinds(self):
        out = self.ex.decide(payload([[1], [2]], [0, 0], [1, 1], kinds=[3, 3]))
        self.assertEqual(out.shape, (2, 2))
        self.assertEqual(self.fake.calls, [])
        with self.assertRaisesRegex(ValueError, "BlockOptionTokens"):
            self.ex.decide(payload([[1, 2]], [0], [1], kinds=[1]))

    def test_images_go_to_forward_patches(self):
        p = payload([[2, 9, 9, 7, 11], [2, 9, 9, 7, 12], [2, 9, 9, 7, 13]], [4, 4, 4], [2, 2, 2])
        with self.assertRaisesRegex(ValueError, "vision"):
            self.ex.decide({**p, "image_refs": np.asarray([0, 1, 0]), "image_grids": np.asarray([1, 3, 3]),
                            "image_patch_dims": np.asarray([768]), "image_pixel_offsets": np.asarray([0, 9 * 768]),
                            "image_pixels": np.zeros(9 * 768, dtype=np.float32)})
        self.fake.takes_images = True
        a = np.arange(9 * 768, dtype=np.float32) / 1e4
        b = a[::-1].copy()
        p.update(image_refs=np.asarray([0, 1, 0, 1, 1, 0, 2, 1, 1]), image_grids=np.asarray([1, 3, 3, 1, 3, 3]),
                 image_patch_dims=np.asarray([768, 768]), image_pixel_offsets=np.asarray([0, len(a), 2 * len(a)]),
                 image_pixels=np.concatenate([a, b]))
        self.ex.decide(p)
        self.assertEqual([c[2] for c in self.fake.calls], [[[11], [12]], [[13]]])
        start, rows, cols, patches = self.fake.calls[0][3][0]
        self.assertEqual((start, rows, cols, patches.shape), (1, 3, 3, (9, 768)))
        np.testing.assert_array_equal(patches.reshape(-1), a)
        np.testing.assert_array_equal(self.fake.calls[1][3][0][3].reshape(-1), b)

    def test_health_follows_the_rank_processes(self):
        class Proc:
            def __init__(self):
                self.alive = True

            def is_alive(self):
                return self.alive

        ranks = [Proc() for _ in range(4)]
        self.fake._procs = ranks
        self.assertTrue(self.ex.healthy())
        ranks[2].alive = False  # one tensor-parallel rank exited: the replica cannot serve
        self.assertFalse(self.ex.healthy())
        ranks[2].alive = True
        self.fake._closed = True  # the backend closed under the executor
        self.assertFalse(self.ex.healthy())
        self.fake._closed = False
        self.assertTrue(self.ex.healthy())
        self.ex.closed = True
        self.assertFalse(self.ex.healthy())


class BackendApiTest(unittest.TestCase):
    """The pinned strands-decider backend has the methods and signatures the executor calls."""

    def test_the_backend_takes_the_executors_calls(self):
        import inspect

        try:
            from strands_decider.backends.neuron import NeuronBackend
        except ImportError as e:  # torch-free installs: the core only
            self.skipTest("strands_decider.backends.neuron needs torch: %s" % e)
        many = inspect.signature(NeuronBackend.forward_many)
        patches = inspect.signature(NeuronBackend.forward_patches)
        forward = inspect.signature(NeuronBackend.forward)
        many.bind(None, [([1], [[2]])])
        patches.bind(None, [1], [[2]], [(0, 3, 3, np.zeros((9, 768), np.float32))])
        forward.bind(None, [1], [[2]])
        for attr in ("max_requests_per_pass", "takes_images", "applies_readout", "warm_s", "_procs"):
            self.assertIn(attr, inspect.getsource(NeuronBackend), attr)


if __name__ == "__main__":
    unittest.main()
