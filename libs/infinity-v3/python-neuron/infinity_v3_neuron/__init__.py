"""AWS Neuron (Trainium2) Python backend plugin for Infinity v3.

The plugin handles Neuron placement and dispatch; model executors are registered separately, so each model
family adds one module without touching the runtime plumbing.

* ``process_groups`` starts one child process per model replica. A replica owns ``cores_per_replica``
  consecutive logical NeuronCores (default 1), pinned with ``NEURON_RT_VISIBLE_CORES`` before the child starts.
  The router never initializes the Neuron runtime.
* ``capabilities`` reports the number of replicas from ``neuron-ls`` (no runtime initialization).
* ``create_executor`` picks the model executor from ``--python-config`` ``"model"`` or by detecting the
  checkpoint, and forwards Infinity's factory arguments to it.

    infinity_v3 --model-id /models/<model> --backend python-backend \\
        --python-config '{"backend":"neuron","lnc":1}'

Config keys (all optional):
    model              executor name (default: detected from the checkpoint)
    lnc                logical NeuronCore size, 1 or 2 (default: the runtime default of the host)
    cores              logical cores to use (default: all visible)
    cores_per_replica  logical cores owned by one replica (default: the executor's default, usually 1)
    core_offset        first logical core to use (default 0)

If the router itself runs with ``NEURON_RT_VISIBLE_CORES`` (a reservation such as ``4-7``), replicas are placed inside
that range only: ``core_offset`` and ``cores`` count from its first core.

Executors are registered with :func:`register_executor` (built-ins are listed in ``_BUILTIN``) and receive the
factory keywords plus ``config`` (the parsed ``--python-config``) and ``placement`` (this child's cores).
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Callable

PROTOCOL_VERSION = 1
# set in every replica child's environment; distinguishes a pinned child from a router with a core reservation
_CHILD_MARKER = "INFINITY_NEURON_REPLICA"

# name -> "module:attribute" of an executor class or factory (imported lazily, inside the child only)
_BUILTIN: dict[str, str] = {}
_REGISTRY: dict[str, Callable[..., Any]] = {}
# name -> detector(model_path) -> bool, tried in registration order when "model" is not configured
_DETECTORS: list[tuple[str, Callable[[str], bool]]] = []
# name -> default cores per replica (TP models own several cores per replica)
_CORES_PER_REPLICA: dict[str, int] = {}


def register_executor(name: str, target: str | Callable[..., Any], detect: Callable[[str], bool] | None = None,
                      cores_per_replica: int = 1) -> None:
    """Register a model executor. ``target`` is a callable or a lazy ``"module:attribute"`` string; ``detect``
    returns True for checkpoints this executor serves."""
    if isinstance(target, str):
        _BUILTIN[name] = target
    else:
        _REGISTRY[name] = target
    if detect is not None:
        _DETECTORS.append((name, detect))
    _CORES_PER_REPLICA[name] = int(cores_per_replica)


def executors() -> list[str]:
    return sorted(set(_BUILTIN) | set(_REGISTRY))


def _resolve(name: str) -> Callable[..., Any]:
    if name in _REGISTRY:
        return _REGISTRY[name]
    if name in _BUILTIN:
        module, attr = _BUILTIN[name].split(":")
        target = getattr(importlib.import_module(module), attr)
        _REGISTRY[name] = target
        return target
    raise ValueError("unknown Neuron executor %r; registered: %s" % (name, ", ".join(executors()) or "none"))


def select_executor(config: dict, model_path: str | None) -> str:
    name = config.get("model")
    if name:
        return str(name)
    if model_path:
        for candidate, detect in _DETECTORS:
            try:
                if detect(model_path):
                    return candidate
            except OSError:
                continue
    raise ValueError("no Neuron executor matches %r; set --python-config '{\"model\": ...}' (registered: %s)"
                     % (model_path, ", ".join(executors()) or "none"))


# ------------------------------------------------------------------------------------------------ placement
@dataclass(frozen=True)
class Placement:
    """Logical NeuronCores owned by one child: ``first`` .. ``first + count - 1`` at ``lnc``."""
    first: int
    count: int
    lnc: int | None

    @property
    def visible_cores(self) -> str:
        return str(self.first) if self.count == 1 else "%d-%d" % (self.first, self.first + self.count - 1)

    def env(self) -> dict[str, str]:
        # NEURON_RT_VISIBLE_CORES indexes logical cores at the process's LNC
        env = {"NEURON_RT_VISIBLE_CORES": self.visible_cores, _CHILD_MARKER: "1"}
        if self.lnc is not None:
            env["NEURON_LOGICAL_NC_CONFIG"] = str(self.lnc)
        # The runtime's low-latency completion thread spins about one host core per replica; with one replica per
        # NeuronCore that starves the router's tokenizer / HTTP threads. Off by default (an explicit setting in the
        # router's environment wins).
        env.setdefault("NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION",
                       os.environ.get("NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION", "0"))
        return env

    @staticmethod
    def current() -> "Placement | None":
        """This replica child's placement; ``None`` in the router (no child marker)."""
        if os.environ.get(_CHILD_MARKER) != "1":
            return None
        cores = _visible_range(os.environ.get("NEURON_RT_VISIBLE_CORES"))
        if cores is None:
            return None
        lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
        return Placement(cores[0], cores[1], int(lnc) if lnc else None)


def _visible_range(value: str | None) -> tuple[int, int] | None:
    """``(first, count)`` of a contiguous ``NEURON_RT_VISIBLE_CORES`` value ("5", "4-7"); ``None`` when unset."""
    if not value or not value.strip():
        return None
    text = value.strip()
    lo, sep, hi = text.partition("-")
    try:
        first = int(lo)
        last = int(hi) if sep else first
    except ValueError:
        raise ValueError("NEURON_RT_VISIBLE_CORES=%r: only a single core or one contiguous range (e.g. 4-7) is "
                         "supported for replica placement" % value) from None
    if first < 0 or last < first:
        raise ValueError("NEURON_RT_VISIBLE_CORES=%r is not a valid core range" % value)
    return first, last - first + 1


def _neuron_ls() -> list[dict]:
    out = subprocess.run(["neuron-ls", "--json-output"], capture_output=True, text=True, timeout=30, check=False)
    text = out.stdout
    return json.loads(text[text.index("["):]) if "[" in text else []


def logical_core_count(lnc: int | None, devices: list[dict] | None = None) -> int:
    """Logical NeuronCores on this host at ``lnc`` (``None``: as reported). Does not initialize the runtime."""
    devices = _neuron_ls() if devices is None else devices
    if not devices:
        return 0
    reported = sum(int(d.get("nc_count", 0)) for d in devices)
    if lnc is None:
        return reported
    # neuron-ls reports logical cores at the host default LNC; convert through physical cores
    physical = sum(int(d.get("nc_count", 0)) * int(d.get("logical_neuroncore_config", 1)) for d in devices)
    return physical // lnc


def _config(config_json: str | None) -> dict:
    config = json.loads(config_json or "{}")
    if not isinstance(config, dict):
        raise ValueError("--python-config must be a JSON object")
    return config


def _cores_per_replica(config: dict) -> int:
    if "cores_per_replica" in config:
        return int(config["cores_per_replica"])
    name = config.get("model")
    return _CORES_PER_REPLICA.get(str(name), 1) if name else 1


def placements(config: dict, total: int | None = None) -> list[Placement]:
    """Replica placements for this host: consecutive, aligned groups of ``cores_per_replica`` cores."""
    lnc = int(config["lnc"]) if "lnc" in config else None
    per = _cores_per_replica(config)
    if per < 1 or per & (per - 1):
        raise ValueError("cores_per_replica must be a power of two, got %d" % per)
    offset = int(config.get("core_offset", 0))
    if offset % per:
        raise ValueError("core_offset %d must be a multiple of cores_per_replica %d" % (offset, per))
    reserved = _visible_range(os.environ.get("NEURON_RT_VISIBLE_CORES"))
    if reserved is not None:
        inherited_lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
        if lnc is not None and inherited_lnc and int(inherited_lnc) != lnc:
            raise ValueError("lnc %d differs from the inherited NEURON_LOGICAL_NC_CONFIG=%s that indexes "
                             "NEURON_RT_VISIBLE_CORES" % (lnc, inherited_lnc))
        base, available = reserved
        if (base + offset) % per:
            raise ValueError("reserved cores start at %d; core_offset %d does not align replicas of %d cores"
                             % (base, offset, per))
    else:
        base = 0
        available = logical_core_count(lnc) if total is None else total
    cores = int(config.get("cores", available - offset))
    if cores < per:
        raise ValueError("%d cores cannot hold a replica of %d cores" % (cores, per))
    if available and offset + cores > available:
        raise ValueError("cores %d..%d exceed the %d visible logical cores" % (base + offset, base + offset + cores - 1,
                                                                            available))
    return [Placement(base + offset + i * per, per, lnc) for i in range(cores // per)]


# ------------------------------------------------------------------------------------------------ plugin hooks
def process_groups(config_json: str):
    """One child per replica, pinned to its cores before exec. Never initializes the Neuron runtime."""
    config = _config(config_json)
    return [{"env": p.env(), "devices": [0]} for p in placements(config)]


def capabilities(config_json: str) -> dict:
    """In a pinned child, one device (the replica). In the router, the number of replicas."""
    if Placement.current() is not None:
        return {"visible_device_count": 1, "supports_replication": False}
    config = _config(config_json)
    try:
        count = len(placements(config))
    except (OSError, ValueError, subprocess.SubprocessError):
        count = 1
    return {"visible_device_count": max(1, count), "supports_replication": True}


def create_executor(**kwargs) -> Any:
    """Infinity factory: select the model executor and construct it in this (pinned) child."""
    config = _config(kwargs.get("config_json"))
    name = select_executor(config, kwargs.get("model_path"))
    kwargs = dict(kwargs)
    kwargs["config"] = config
    kwargs["placement"] = Placement.current()
    return _resolve(name)(**kwargs)


def _detect_encoder(model_path: str) -> bool:
    from .encoder import detect  # numpy + stdlib only; torch is imported by the executor
    return detect(model_path)


register_executor("echo", "infinity_v3_neuron.echo:EchoExecutor")


def _laya_detect(model_path: str) -> bool:
    return os.path.exists(os.path.join(model_path, "rl_agent_config.json"))


# Detection order matters: a Laya checkpoint also has an encoder config.json.
register_executor("laya", "infinity_v3_neuron.laya:create_executor", detect=_laya_detect)
register_executor("encoder", "infinity_v3_neuron.encoder:EncoderExecutor", detect=_detect_encoder)
