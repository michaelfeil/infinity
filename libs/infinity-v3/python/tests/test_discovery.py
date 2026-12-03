import json
import sys
import types
import unittest
from importlib.metadata import EntryPoint
from unittest.mock import patch

from infinity_v3_python.api import PROTOCOL_VERSION
from infinity_v3_python.discovery import PluginError, load_capabilities, load_factory


class DiscoveryTests(unittest.TestCase):
    def test_old_factory_protocol_is_rejected(self):
        plugin = types.ModuleType("_legacy_backend")
        plugin.PROTOCOL_VERSION = 1
        plugin.create_executor = lambda **kwargs: None
        with patch.dict(sys.modules, {plugin.__name__: plugin}):
            with self.assertRaisesRegex(PluginError, "protocol 1, expected 2"):
                load_factory("_legacy_backend:create_executor")

    def test_reexported_factory_uses_selected_plugin_hooks(self):
        implementation = types.ModuleType("_discovery_implementation")
        exec(
            "from infinity_v3_python.api import PROTOCOL_VERSION\ndef create_executor(**kwargs): pass",
            implementation.__dict__,
        )
        plugin = types.ModuleType("_discovery_plugin")
        plugin.PROTOCOL_VERSION = PROTOCOL_VERSION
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
