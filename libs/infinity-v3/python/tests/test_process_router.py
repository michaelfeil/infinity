"""CPU-only integration for the Linux Python-backend router binary."""

import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import unittest
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from time import monotonic, sleep
import urllib.error
import urllib.request


BINARY = os.environ.get("INFINITY_PYTHON_PROCESS_TEST_BINARY")

PLUGIN = """
import json
import os
from pathlib import Path
from time import sleep

import numpy as np

from infinity_v3_python.testing import FakeExecutor, PROTOCOL_VERSION

def process_groups(config_json):
    layout = json.loads(config_json).get("grouped")
    if layout == "invalid":
        return [{"env": {"FIXTURE_DEVICES": "1"}, "devices": [1]}]
    if layout:
        return [
            {"env": {"FIXTURE_DEVICES": "2"}, "devices": [1, 0]},
            {"env": {"FIXTURE_DEVICES": "1"}},
        ]
    return None

def capabilities(config_json):
    count = int(os.environ.get("FIXTURE_DEVICES", "2"))
    return {"visible_device_count": count, "supports_replication": count > 1}

class Executor(FakeExecutor):
    def __init__(self, device_id, test_root):
        super().__init__(hidden_size=2)
        self.device_id = device_id
        self.test_root = Path(test_root)
        self.warmed = False

    def submit(self, route, response, payload):
        if not self.warmed:
            if self.device_id == 1:
                while (self.test_root / "pause-warmup").exists():
                    sleep(.01)
            self.warmed = True
            (self.test_root / f"warm-{os.getpid()}-{self.device_id}").touch()

        ids = np.asarray(payload["input_ids"]).reshape(payload["batch_size"], -1)
        if (self.test_root / "pause-inference").exists():
            (self.test_root / f"busy-{os.getpid()}").touch()
            while (self.test_root / "pause-inference").exists():
                sleep(.01)
        if route == "embed":
            result = np.array([[float(ids[i, 0]), 1.0] for i in payload["pooled_indices"]],
                              dtype=np.float32)
            response.set_result(result)
        else:
            logits = np.zeros((len(ids), 2), dtype=np.float32)
            for i, row in enumerate(ids):
                logits[i, int(row[0] == 2)] = 1.0
            response.set_result(logits)

def create_executor(device_id, config_json, **kwargs):
    return Executor(device_id, json.loads(config_json)["test_root"])
"""


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def _wait(condition, timeout=15):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        result = condition()
        if result:
            return result
        sleep(0.02)
    raise AssertionError("condition did not complete")


def _request(port, route, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            value = response.read()
            return response.status, json.loads(value) if value else None
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()
    except urllib.error.URLError:
        return 0, None


def _checkpoint(tmp_path):
    (tmp_path / "cpu_process_fixture.py").write_text(PLUGIN)
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "hello": 1, "world": 2},
                  "unk_token": "[UNK]"},
    }))
    (tmp_path / "tokenizer_config.json").write_text('{"model_max_length":8}')
    return tmp_path


@contextlib.contextmanager
def _router(checkpoint, *, grouped=False, classifier=False, device_ids=None, max_batch_requests=2):
    arch = "BertForSequenceClassification" if classifier else "BertModel"
    (checkpoint / "config.json").write_text(json.dumps({
        "architectures": [arch], "model_type": "bert", "max_position_embeddings": 8,
        "hidden_size": 2, "num_labels": 2,
        "id2label": {"0": "first", "1": "second"}, "label2id": {"first": 0, "second": 1},
    }))
    port = _port()
    metric_port = _port()
    config = json.dumps({
        "backend": "cpu_process_fixture:create_executor",
        "grouped": grouped,
        "test_root": str(checkpoint),
    })
    args = [
        BINARY, "--model-id", str(checkpoint), "--backend", "python-backend",
        "--python-config", config, "--hostname", "127.0.0.1", "--port", port,
        "--prometheus-port", metric_port, "--max-batch-tokens", "8",
        "--max-batch-requests", str(max_batch_requests), "--tokenization-workers", "1",
    ]
    if not classifier:
        args += ["--pooling", "mean"]
    if device_ids is not None:
        args += ["--backend-device-ids", device_ids]
    environment = dict(os.environ, HF_HUB_OFFLINE="1")
    environment["INFINITY_PYTHONPATH"] = str(checkpoint)
    with (checkpoint / "router.log").open("w+") as log:
        with subprocess.Popen(args, env=environment, stdout=log, stderr=log) as server:
            try:
                yield server, port
            except BaseException:
                log.seek(0)
                print(log.read())
                raise
            finally:
                if server.poll() is None:
                    server.terminate()
                try:
                    server.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def _warmed(checkpoint):
    return {
        tuple(map(int, marker.name.split("-")[1:]))
        for marker in checkpoint.glob("warm-*")
    }


@unittest.skipUnless(BINARY, "set INFINITY_PYTHON_PROCESS_TEST_BINARY")
class ProcessRouterTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoint = _checkpoint(Path(directory.name))

    def test_default_child_serves_all_replicas_and_waits_for_warmup(self):
        checkpoint = self.checkpoint
        pause = checkpoint / "pause-warmup"
        pause.touch()
        with _router(checkpoint) as (server, port):
            _wait(lambda: _warmed(checkpoint))
            assert _request(port, "health")[0] == 0
            pause.unlink()
            _wait(lambda: _request(port, "health")[0] == 200)
            warmed = _warmed(checkpoint)
            pids = {pid for pid, _ in warmed}
            assert len(pids) == 1 and server.pid not in pids
            assert {device for _, device in warmed} == {0, 1}
            status, payload = _request(port, "embed", {"inputs": ["world", "hello"], "normalize": False})
            assert (status, payload) == (200, [[2.0, 1.0], [1.0, 1.0]])
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)


    def test_plugin_groups_bind_local_ordinals_and_survive_child_exit(self):
        checkpoint = self.checkpoint
        with _router(checkpoint, grouped=True, device_ids="0,2", max_batch_requests=1) as (server, port):
            _wait(lambda: _request(port, "health")[0] == 200)
            warmed = _warmed(checkpoint)
            assert len(warmed) == 2
            pids = {pid for pid, _ in warmed}
            assert len(pids) == 2 and server.pid not in pids
            assert {device for _, device in warmed} == {0, 1}
            doomed = next(pid for pid, device in warmed if device == 1)
            pause = checkpoint / "pause-inference"
            pause.touch()
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(_request, port, "embed", {"inputs": "hello", "normalize": False})
                    for _ in range(2)
                ]
                try:
                    _wait(lambda: all((checkpoint / f"busy-{pid}").exists() for pid in pids))
                    os.kill(doomed, signal.SIGKILL)
                    completed, _ = wait(futures, timeout=3, return_when=FIRST_COMPLETED)
                    assert [future.result()[0] for future in completed] == [503]
                finally:
                    pause.unlink()
                statuses = [future.result(timeout=3)[0] for future in futures]
                assert sorted(statuses) == [200, 503]
            assert _request(port, "health")[0] == 200
            assert _request(port, "embed", {"inputs": "world", "normalize": False}) == (
                200, [[2.0, 1.0]],
            )
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)


    def test_classifier_batches_cross_the_process_boundary(self):
        checkpoint = self.checkpoint
        with _router(checkpoint, classifier=True) as (_, port):
            _wait(lambda: _request(port, "health")[0] == 200)
            status, payload = _request(port, "predict", {"inputs": ["hello", "world"]})
            assert status == 200
            assert [row["label"] for row in payload] == ["first", "second"]

    def test_groups_with_two_and_one_workers(self):
        with _router(self.checkpoint, grouped=True) as (_, port):
            _wait(lambda: _request(port, "health")[0] == 200)
            warmed = _warmed(self.checkpoint)
            devices = {
                frozenset(device for pid, device in warmed if pid == child)
                for child, _ in warmed
            }
            assert len(warmed) == 3
            assert devices == {frozenset({0, 1}), frozenset({0})}

    def test_invalid_child_ordinal_fails_startup(self):
        with _router(self.checkpoint, grouped="invalid") as (server, port):
            assert server.wait(timeout=5) != 0
            assert _request(port, "health")[0] == 0
            assert not _warmed(self.checkpoint)
            assert "plugin selected a local device outside" in (
                self.checkpoint / "router.log"
            ).read_text()
