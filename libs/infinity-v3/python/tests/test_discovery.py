import json
import sys
import types
import unittest
from importlib.metadata import EntryPoint
from unittest.mock import patch

from infinity_v3_python.discovery import load_capabilities, load_factory, load_factory_for_group


class DiscoveryTests(unittest.TestCase):
    def test_group_keywords_follow_factory_signature(self):
        def strict(*, device_id):
            return device_id

        def catch_all(**kwargs):
            return kwargs["device_id"], kwargs["process_group_index"], kwargs["process_group_count"]

        def count_only(*, device_id, process_group_count):
            return device_id, process_group_count

        for factory, expected in [(strict, 0), (catch_all, (0, 2, 3)), (count_only, (0, 3))]:
            with self.subTest(factory=factory.__name__):
                with patch("infinity_v3_python.discovery.load_factory", return_value=factory):
                    configured = load_factory_for_group(None, 2, 3)
                    self.assertEqual(configured(device_id=0), expected)

    def test_reexported_factory_uses_selected_plugin_hooks(self):
        implementation = types.ModuleType("_discovery_implementation")
        exec(
            "PROTOCOL_VERSION = 1\ndef create_executor(**kwargs): pass",
            implementation.__dict__,
        )
        plugin = types.ModuleType("_discovery_plugin")
        plugin.PROTOCOL_VERSION = 1
        plugin.create_executor = implementation.create_executor
        plugin.capabilities = json.loads
        entry = EntryPoint(
            "example", "_discovery_plugin:create_executor", "infinity_v3.backends"
        )
        config = json.dumps({"visible_device_count": 2, "supports_replication": True})
        modules = {plugin.__name__: plugin, implementation.__name__: implementation}
        with patch.dict(sys.modules, modules):
            with patch("infinity_v3_python.discovery.entry_points", return_value=[entry]):
                for selector in ["_discovery_plugin:create_executor", "example", None]:
                    with self.subTest(selector=selector):
                        self.assertIs(load_factory(selector), implementation.create_executor)
                        self.assertEqual(load_capabilities(selector, config), (2, True))
                del plugin.capabilities
                self.assertIsNone(load_capabilities("example", config))
