"""CPU-only integration for the Linux Python-backend router binary."""

import contextlib
from contextvars import ContextVar
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from time import monotonic, sleep
import urllib.error
import urllib.request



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

class Executor:
    def __init__(self, device_id, test_root):
        self.device_id = device_id
        self.test_root = Path(test_root)
        self.warmed = False
        self.thread_id = threading.get_ident()
        self.context = ContextVar("device")
        self.context.set(device_id)

    def _check_context(self):
        assert threading.get_ident() == self.thread_id
        assert self.context.get() == self.device_id

    def healthy(self):
        self._check_context()
        return True

    def close(self):
        self._check_context()

    def submit(self, route, response, payload):
        import numpy as np

        self._check_context()
        if not self.warmed:
            if self.device_id == 1:
                while (self.test_root / "pause-warmup").exists():
                    sleep(.01)
            self.warmed = True
            (self.test_root / f"warm-{os.getpid()}-{self.device_id}").touch()

        ids = np.asarray(payload["input_ids"]).reshape(payload["batch_size"], -1)
        if (self.test_root / "drop-callback").exists() and ids[0, 0] == 2:
            self.pending_response = response
            (self.test_root / f"busy-{os.getpid()}").touch()
            return
        if (self.test_root / "pause-inference").exists():
            (self.test_root / f"busy-{os.getpid()}").touch()
            while (self.test_root / "pause-inference").exists():
                sleep(.01)
        if route == "embed":
            if (self.test_root / "oversized-result").exists() and ids[0, 0] == 2:
                response.set_result(np.zeros((1, 256 * 1024 * 1024 // 4 + 1), dtype=np.float32))
                return
            rows = [[ids[i, 0], 1.0] for i in payload["pooled_indices"]]
            for i in payload["raw_indices"]:
                rows.extend([token, 1.0] for token in ids[i, :payload["lengths"][i]])
            response.set_result(np.asarray(rows, dtype=np.float32))
        else:
            logits = np.zeros((len(ids), 2), dtype=np.float32)
            for i, row in enumerate(ids):
                logits[i, int(row[0] == 2)] = 1.0
            threading.Thread(target=response.set_result, args=(logits,)).start()

def create_executor(device_id, config_json, *, process_group_index, process_group_count, **kwargs):
    config = json.loads(config_json)
    expected = (0, 1)
    if config.get("grouped"):
        expected = (0 if os.environ["FIXTURE_DEVICES"] == "2" else 1, 2)
    assert (process_group_index, process_group_count) == expected
    return Executor(device_id, config["test_root"])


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


def _embed(port, inputs):
    return _request(port, "embed", {"inputs": inputs, "normalize": False})


def _ready(port):
    _wait(lambda: _request(port, "health")[0] == 200)


def _checkpoint(tmp_path):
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
        "backend": "python_process:create_executor",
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
    environment = dict(
        os.environ, HF_HUB_OFFLINE="1", INFINITY_PYTHONPATH=str(Path(__file__).parent)
    )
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
            _ready(port)
            warmed = _warmed(checkpoint)
            pids = {pid for pid, _ in warmed}
            assert len(pids) == 1 and server.pid not in pids
            assert {device for _, device in warmed} == {0, 1}
            status, payload = _embed(port, ["world", "hello"])
            assert (status, payload) == (200, [[2.0, 1.0], [1.0, 1.0]])
            assert _request(port, "embed_all", {"inputs": ["world hello", "hello"]}) == (
                200, [[[2.0, 1.0], [1.0, 1.0]], [[1.0, 1.0]]],
            )
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_plugin_groups_bind_local_ordinals_and_survive_child_exit(self):
        checkpoint = self.checkpoint
        with _router(checkpoint, grouped=True, device_ids="0,2", max_batch_requests=1) as (server, port):
            _ready(port)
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
                    executor.submit(_embed, port, "hello")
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
            assert _embed(port, "world") == (
                200, [[2.0, 1.0]],
            )
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_oversized_response_keeps_replica_available(self):
        checkpoint = self.checkpoint
        with _router(checkpoint, device_ids="0") as (_, port):
            _ready(port)
            (checkpoint / "oversized-result").touch()
            status, error = _embed(port, "world")
            assert status == 429
            assert "Python process IPC frame exceeds 256 MiB" in error
            assert _embed(port, "hello") == (200, [[1.0, 1.0]])

    def test_shutdown_interrupts_stuck_inference(self):
        checkpoint = self.checkpoint
        with _router(checkpoint, device_ids="0") as (server, port):
            _ready(port)
            (pid, _), = _warmed(checkpoint)
            (checkpoint / "drop-callback").touch()
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = executor.submit(_embed, port, "world")
                _wait(lambda: (checkpoint / f"busy-{pid}").exists())
                server.terminate()
                assert pending.result(timeout=4)[0] == 503
                assert server.wait(timeout=4) == 0
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_classifier_batches_cross_the_process_boundary(self):
        checkpoint = self.checkpoint
        with _router(checkpoint, classifier=True) as (_, port):
            _ready(port)
            status, payload = _request(port, "predict", {"inputs": ["hello", "world"]})
            assert status == 200
            assert [row["label"] for row in payload] == ["first", "second"]

    def test_groups_with_two_and_one_workers(self):
        with _router(self.checkpoint, grouped=True) as (_, port):
            _ready(port)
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


if __name__ == "__main__":
    BINARY = sys.argv.pop(1)
    unittest.main(verbosity=2)
else:
    from infinity_v3_python.api import PROTOCOL_VERSION
