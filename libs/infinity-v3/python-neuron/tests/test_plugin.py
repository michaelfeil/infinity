"""CPU tests for the Neuron plugin: placement, executor selection, decide contract. No Neuron device needed."""
import json
import os
import unittest
from unittest import mock

import numpy as np

import infinity_v3_neuron as plugin

DEVICES = [{"nc_count": 8, "logical_neuroncore_config": 1}]  # one trn2 device reported at LNC=1


class Response:
    def __init__(self):
        self.result = self.error = None

    def set_result(self, value):
        self.result = value

    def set_exception(self, error):
        self.error = error


class PlacementTest(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ)  # run as the router: no pinned cores from the test environment
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("NEURON_RT_VISIBLE_CORES", None)
        patcher = mock.patch.object(plugin, "_neuron_ls", return_value=DEVICES)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_one_replica_per_core_by_default(self):
        groups = plugin.process_groups(json.dumps({"lnc": 1}))
        self.assertEqual(len(groups), 8)
        self.assertEqual(groups[3]["env"], {"NEURON_RT_VISIBLE_CORES": "3", "NEURON_LOGICAL_NC_CONFIG": "1",
                                            "INFINITY_NEURON_REPLICA": "1",
                                            "NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION": "0"})
        self.assertEqual(groups[3]["devices"], [0])

    def test_lnc2_halves_the_logical_cores(self):
        self.assertEqual(len(plugin.process_groups(json.dumps({"lnc": 2}))), 4)

    def test_multi_core_replicas_are_aligned_ranges(self):
        groups = plugin.process_groups(json.dumps({"lnc": 1, "cores_per_replica": 4}))
        self.assertEqual([g["env"]["NEURON_RT_VISIBLE_CORES"] for g in groups], ["0-3", "4-7"])

    def test_cores_and_offset(self):
        groups = plugin.process_groups(json.dumps({"lnc": 1, "cores": 4, "core_offset": 4, "cores_per_replica": 2}))
        self.assertEqual([g["env"]["NEURON_RT_VISIBLE_CORES"] for g in groups], ["4-5", "6-7"])

    def test_invalid_layouts_are_rejected(self):
        for bad in ({"cores_per_replica": 3}, {"cores_per_replica": 4, "core_offset": 2}, {"cores": 16, "lnc": 1}):
            with self.assertRaises(ValueError):
                plugin.process_groups(json.dumps(bad))

    def test_capabilities_router_and_child(self):
        self.assertEqual(plugin.capabilities(json.dumps({"lnc": 1})),
                         {"visible_device_count": 8, "supports_replication": True})
        child = {"NEURON_RT_VISIBLE_CORES": "4-7", "NEURON_LOGICAL_NC_CONFIG": "1", "INFINITY_NEURON_REPLICA": "1"}
        with mock.patch.dict(os.environ, child):
            self.assertEqual(plugin.capabilities("{}"), {"visible_device_count": 1, "supports_replication": False})
            self.assertEqual(plugin.Placement.current(), plugin.Placement(4, 4, 1))

    def test_router_reservation_bounds_placement(self):
        # a router started inside a reservation places replicas only on the reserved cores
        with mock.patch.dict(os.environ, {"NEURON_RT_VISIBLE_CORES": "4-7", "NEURON_LOGICAL_NC_CONFIG": "1"}):
            self.assertIsNone(plugin.Placement.current())
            cores = lambda cfg: [g["env"]["NEURON_RT_VISIBLE_CORES"] for g in plugin.process_groups(json.dumps(cfg))]
            self.assertEqual(cores({"lnc": 1}), ["4", "5", "6", "7"])
            self.assertEqual(cores({"lnc": 1, "cores_per_replica": 2}), ["4-5", "6-7"])
            self.assertEqual(cores({"lnc": 1, "core_offset": 2}), ["6", "7"])
            self.assertEqual(plugin.capabilities(json.dumps({"lnc": 1})),
                             {"visible_device_count": 4, "supports_replication": True})
            for bad in ({"lnc": 1, "cores": 8}, {"lnc": 2}):
                with self.assertRaises(ValueError):
                    plugin.process_groups(json.dumps(bad))
        with mock.patch.dict(os.environ, {"NEURON_RT_VISIBLE_CORES": "2-5"}):
            with self.assertRaisesRegex(ValueError, "align"):
                plugin.process_groups(json.dumps({"lnc": 1, "cores_per_replica": 4}))
        with mock.patch.dict(os.environ, {"NEURON_RT_VISIBLE_CORES": "0,2"}):
            with self.assertRaisesRegex(ValueError, "contiguous"):
                plugin.process_groups(json.dumps({"lnc": 1}))


class SelectionTest(unittest.TestCase):
    def test_configured_model_wins(self):
        self.assertEqual(plugin.select_executor({"model": "echo"}, "/nonexistent"), "echo")

    def test_detection_and_unknown(self):
        plugin.register_executor("probe-test", lambda **kw: None, detect=lambda path: path.endswith("probe"))
        self.assertEqual(plugin.select_executor({}, "/models/probe"), "probe-test")
        with self.assertRaises(ValueError):
            plugin.select_executor({}, "/models/other")
        with self.assertRaises(ValueError):
            plugin.create_executor(config_json=json.dumps({"model": "missing"}), model_path="/x")


class EchoDecideTest(unittest.TestCase):
    def test_decide_rows_follow_output_counts(self):
        executor = plugin.create_executor(config_json=json.dumps({"model": "echo"}), model_path="/x",
                                          model_type="decision")
        response = Response()
        executor.submit("decide", response, {"output_counts": np.array([2, 0, 3], dtype=np.int64)})
        self.assertIsNone(response.error)
        np.testing.assert_array_equal(response.result, np.array(
            [[0, 1, 0, 1], [0, 0, 0, 1], [0, 1, 2, 1]], dtype=np.float32))
        response = Response()
        executor.submit("embed", response, {})
        self.assertIsInstance(response.error, ValueError)


if __name__ == "__main__":
    unittest.main()
