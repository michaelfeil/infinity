"""Strands Decider on AWS Trainium2: one Infinity replica is one tensor-parallel copy of the
strands-decider Neuron backend (`strands_decider.backends.neuron`).

The router renders the strands-chat prompts (`--decision-protocol strands`), sends each request's
questions as one group of BlockOptionTokens sequences sharing the state prefix, and computes the
answers. This executor groups each batch's rows by shared state (and images), runs the backend's
forward for the final-norm hidden state at each question's last token, and applies the checkpoint
readout `z = bf16(W bf16(h))` (strands-decider's arithmetic). Row `i` holds `z[:output_counts[i]]`.

Selected for checkpoints whose `decision_config.json` declares `interface: strands-decider`, or
with `"model": "strands"`. A replica owns `cores_per_replica` logical cores (its tensor-parallel
degree; set it explicitly, the plugin's placement does not read the executor default before
detection):

    infinity_v3 --model-id /models/<strands checkpoint> --decision-protocol strands \\
        --backend python-backend \\
        --python-config '{"backend":"neuron","model":"strands","lnc":2,"cores_per_replica":4,"vision":true}'

Executor keys in --python-config:
    python          interpreter for the backend's rank worker processes (default <sys.prefix>/bin/python3;
                    the replica process embeds Python, so sys.executable is not an interpreter)
    port_base       torch.distributed port of replica 0 (default 29600; replica i uses port_base + i)
    comm_base       collectives root port of replica 0 (default 62182; replica i uses comm_base + 10 * i)
    warm            the backend's built-in warm grid: "default", "none" or "state:question tokens:questions,..."
    warm_bodies     a jsonl file of /v1/systemone request bodies; at startup each replica runs the full forward
                    of every distinct rendered shape, so no graph compiles or loads inside Infinity's per-batch
                    inference deadline
    warm_questions  also warm each warm_bodies request with its first question repeated N times, for each N
                    listed (default [1])
    env             extra environment for the backend (STRANDS_NEURON_* tuning variables;
                    STRANDS_NEURON_MAX_REQUESTS_PER_PASS / _PACK_MAX_TOKENS / _PACK_WAIT_MS: the requests of
                    a batch, and of concurrent batches, share device passes)
    cpusets         "numa" (default): pin each replica and its rank workers to an equal share of the vCPUs of the
                    NUMA node its NeuronCores attach to (from neuron-ls); "none"; or a list of "a-b,c" sets
    vision          true when images are served (the router reads it too); the backend must have a vision tower
    log_every       log requests per batch and per device pass to stderr every N batches (default 0: off)

Cross-request packing (strands-decider's STRANDS_NEURON_MAX_REQUESTS_PER_PASS, default 8): Infinity calls an executor
from one thread per replica, so the backend's own packer queue would only ever hold one request. The router's batch is
the unit of packing instead: every text group (request) of a batch goes to one forward_many call, which packs up to K
requests (STRANDS_NEURON_PACK_MAX_TOKENS tokens together) per device pass. While a replica runs a batch the router
queues the next requests, so under load each batch carries several requests; `--max-batch-requests` bounds a batch.

Host BLAS and OpenMP pools are limited to one thread per replica: the readout is the only host BLAS work, and a
default pool per replica spins on every request and takes the other replicas' vCPUs.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np

KIND_WARMUP = 3
KIND_BLOCK_OPTION_TOKENS = 4
_ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS")


def detect(model_path: str) -> bool:
    try:
        with open(os.path.join(model_path, "decision_config.json"), encoding="utf-8") as f:
            return json.load(f).get("interface") == "strands-decider"
    except (OSError, ValueError):
        return False


def _replica_env(config: dict, placement: Any) -> dict[str, str]:
    """Environment the strands-decider backend reads, for the replica at `placement`."""
    first, count = (placement.first, placement.count) if placement is not None else (0, 1)
    index = first // count
    env = {k: "1" for k in _ONE_THREAD}
    env.update({
        "STRANDS_NEURON_TP": str(count),
        # Rank r of the copy takes the r-th of these cores.
        "STRANDS_NEURON_CORES": "%d-%d" % (first, first + count - 1) if count > 1 else str(first),
        "STRANDS_NEURON_PORT": str(int(config.get("port_base", 29600)) + index),
        "STRANDS_NEURON_HOST_BLAS_THREADS": "1",
        "STRANDS_NEURON_WARM": str(config.get("warm", "default")),
        "NEURON_RT_ROOT_COMM_ID": "127.0.0.1:%d" % (int(config.get("comm_base", 62182)) + 10 * index),
    })
    if placement is not None and placement.lnc is not None:
        env["NEURON_LOGICAL_NC_CONFIG"] = str(placement.lnc)
    if "vision" in config:
        env["STRANDS_NEURON_VISION"] = "1" if config["vision"] else "0"
    env.update({str(k): str(v) for k, v in (config.get("env") or {}).items()})
    return env


def numa_cpus(first: int, count: int, lnc: int | None, listing: str | None = None) -> set[int]:
    """The vCPUs of the replica owning logical cores `first .. first + count - 1`: an equal share of the
    vCPUs of the NUMA node those cores attach to (neuron-ls's CPU affinity column), one share per replica
    on the node."""
    if listing is None:
        try:
            listing = subprocess.run(["neuron-ls"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            return set()
    node_cores: dict[tuple[int, ...], list[int]] = {}
    for line in listing.splitlines():
        m = re.match(r"\|\s*\d+\s*\|\s*\d+\s*\|\s*(\d+)-(\d+)\s*\|.*?\|\s*([\d,\-]+)\s*\|\s*\d+\s*\|", line)
        if not m:
            continue
        cpus: list[int] = []
        for part in m.group(3).split(","):
            a, _, b = part.partition("-")
            cpus += range(int(a), int(b or a) + 1)
        # neuron-ls lists logical cores at the host default LNC (2 on Trainium2)
        scale = 2 // lnc if lnc in (1, 2) else 1
        lo, hi = int(m.group(1)) * scale, (int(m.group(2)) + 1) * scale
        node_cores.setdefault(tuple(cpus), []).extend(range(lo, hi))
    for cpus, cores in node_cores.items():
        if first in cores:
            cores = sorted(cores)
            share_of = max(1, len(cores) // count)
            slot = cores.index(first) // count
            share = len(cpus) // share_of
            return set(cpus[slot * share:(slot + 1) * share])
    return set()


def _parse_cpus(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out


def _same_images(a: list | None, b: list | None) -> bool:
    """Two rows have the same images (placeholders and patches), so their state is one pass."""
    if not a or not b:
        return not a and not b
    return len(a) == len(b) and all(
        x[:3] == y[:3] and (x[3] is y[3] or np.array_equal(x[3], y[3])) for x, y in zip(a, b))


def row_images(payload: dict) -> dict[int, list[tuple[int, int, int, np.ndarray]]]:
    """Per sequence: (first placeholder, patch rows, patch columns, patches [rows * cols, patch_dim])."""
    refs = np.asarray(payload.get("image_refs", ())).reshape(-1, 3)
    if not len(refs):
        return {}
    grids = np.asarray(payload["image_grids"]).reshape(-1, 3)
    dims = np.asarray(payload["image_patch_dims"]).reshape(-1)
    offsets = np.asarray(payload["image_pixel_offsets"]).reshape(-1)
    pixels = np.asarray(payload["image_pixels"])
    out: dict[int, list] = {}
    for seq, start, image in refs.tolist():
        t, h, w = (int(v) for v in grids[image])
        patches = pixels[offsets[image]:offsets[image + 1]].reshape(t * h * w, int(dims[image]))
        out.setdefault(int(seq), []).append((int(start), t * h, w, patches))
    return out


class StrandsExecutor:
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("model_type") != "decision":
            raise ValueError("the strands executor serves decision checkpoints; got %r" % kwargs.get("model_type"))
        config: dict = kwargs.get("config") or {}
        placement = kwargs.get("placement")
        model_path = kwargs["model_path"]
        os.environ.update(_replica_env(config, placement))
        pin = config.get("cpusets", "numa")
        if placement is not None and pin != "none":
            cpus = (_parse_cpus(pin[placement.first // placement.count]) if isinstance(pin, list)
                    else numa_cpus(placement.first, placement.count, placement.lnc))
            if cpus:
                os.sched_setaffinity(0, cpus)  # the rank workers inherit it
        import multiprocessing

        multiprocessing.set_executable(config.get("python") or os.path.join(sys.prefix, "bin", "python3"))
        try:
            from threadpoolctl import threadpool_limits

            threadpool_limits(limits=1, user_api="blas")
        except ImportError:
            pass
        from strands_decider.backends.neuron import load_backend
        from strands_decider.core import load_readout
        from strands_decider.core.readout import round_to_bf16

        limit = int((kwargs.get("serving_limits") or {}).get("max_input_length") or 32768)
        started = time.time()
        self.backend = load_backend(model_path, max_length=min(limit, 32768))
        if config.get("vision") and not getattr(self.backend, "takes_images", False):
            self.backend.close()
            raise ValueError("\"vision\": true, but the strands-decider backend has no vision tower for %r"
                             % model_path)
        self.backend.applies_readout = False  # hidden states out; the readout runs in _readout
        self._w64 = round_to_bf16(load_readout(model_path)).astype(np.float64).T.copy()
        if config.get("warm_bodies"):
            self.backend.warm_s.update(self._warm_bodies(model_path, config, limit))
        self.closed = False
        self._log_every = int(config.get("log_every", 0))
        self._stats = {"batches": 0, "requests": 0, "max_requests": 0}
        print("strands replica on cores %s ready in %.0f s (tp %d)" % (
            os.environ["STRANDS_NEURON_CORES"], time.time() - started, self.backend.tp), file=sys.stderr, flush=True)

    def _warm_bodies(self, model_path: str, config: dict, limit: int) -> dict:
        """One forward (all of its passes) per distinct rendered shape of the warm_bodies requests."""
        from strands_decider.core import Request, load_tokenizer, render

        tok = load_tokenizer(model_path)
        seen, out = set(), {}
        with open(config["warm_bodies"], encoding="utf-8") as f:
            bodies = [json.loads(line) for line in f if line.strip()]
        for body in bodies:
            for n in config.get("warm_questions", [1]):
                request = dict(body)
                request.pop("images", None)
                if n > 1:
                    first = next(iter(body["questions"].values()))
                    request["questions"] = {"q%03d" % i: first for i in range(n)}
                try:
                    rendered = render(Request.model_validate(request), tok, max_length=limit)
                except ValueError:
                    continue
                state = list(rendered.state_ids)
                questions = [list(q.question_ids) for q in rendered.questions.values()]
                key = (len(state), tuple(len(q) for q in questions))
                if key in seen:
                    continue
                seen.add(key)
                t = time.time()
                self.backend.forward(state, questions)
                out["%d/%d/%d" % (len(state), sum(map(len, questions)), len(questions))] = time.time() - t
        return out

    def _readout(self, hidden: np.ndarray) -> np.ndarray:
        """z = bf16(W bf16(h)), products summed in float64 (strands_decider.core.readout_logits)."""
        from strands_decider.core.readout import round_to_bf16

        h = round_to_bf16(hidden).astype(np.float64)
        return round_to_bf16((h @ self._w64).astype(np.float32))

    def decide(self, payload: dict) -> np.ndarray:
        kinds = np.asarray(payload["kinds"]).reshape(-1)
        counts = np.asarray(payload["output_counts"]).reshape(-1)
        n = len(kinds)
        width = int(counts.max(initial=0)) + 1
        out = np.zeros((n, width), dtype=np.float32)
        out[:, width - 1] = 1.0
        bad = set(kinds.tolist()) - {KIND_WARMUP, KIND_BLOCK_OPTION_TOKENS}
        if bad:
            raise ValueError("the strands executor serves BlockOptionTokens decisions; got kinds %s" % sorted(bad))
        if not (kinds == KIND_BLOCK_OPTION_TOKENS).any():
            return out  # startup and health probes
        images = row_images(payload)
        if images and not getattr(self.backend, "takes_images", False):
            from strands_decider.core import NO_VISION

            raise ValueError(NO_VISION)
        ids = np.asarray(payload["packed_input_ids"]).reshape(-1)
        cu = np.asarray(payload["cumulative_seq_lengths"]).reshape(-1)
        prefix = np.asarray(payload["prefix_lengths"]).reshape(-1)
        groups: list[tuple[list[int], list[int]]] = []
        for i in range(n):
            if kinds[i] != KIND_BLOCK_OPTION_TOKENS:
                continue
            p = int(prefix[i])
            row = ids[cu[i]:cu[i + 1]]
            if p <= 0 or p >= len(row):
                raise ValueError("row %d: prefix of %d tokens in a %d-token sequence" % (i, p, len(row)))
            # Consecutive rows with the same state (one request's questions) are one backend call.
            if groups:
                head = groups[-1][1][0]
                if (len(groups[-1][0]) == p and np.array_equal(ids[cu[head]:cu[head] + p], row[:p])
                        and _same_images(images.get(head), images.get(i))):
                    groups[-1][1].append(i)
                    continue
            groups.append((row[:p].tolist(), [i]))
        # With cross-request packing on (STRANDS_NEURON_MAX_REQUESTS_PER_PASS > 1) the text groups of
        # the batch go to forward_many together, which runs several requests per device pass.
        self._count(len(groups))
        many = getattr(self.backend, "forward_many", None)
        if many is not None and getattr(self.backend, "max_requests_per_pass", 1) > 1:
            text = [(state, rows) for state, rows in groups if not images.get(rows[0])]
            if text:
                hs = many([(state, [ids[cu[i] + int(prefix[i]):cu[i + 1]].tolist() for i in rows])
                           for state, rows in text])
                for (_, rows), hidden in zip(text, hs):
                    z = self._readout(np.asarray(hidden, dtype=np.float32))
                    for j, i in enumerate(rows):
                        out[i, :counts[i]] = z[j, :counts[i]]
                groups = [g for g in groups if images.get(g[1][0])]
        for state, rows in groups:
            questions = [ids[cu[i] + int(prefix[i]):cu[i + 1]].tolist() for i in rows]
            placed = images.get(rows[0])
            hidden = (self.backend.forward_patches(state, questions, placed) if placed
                      else self.backend.forward(state, questions))
            z = self._readout(np.asarray(hidden, dtype=np.float32))
            for j, i in enumerate(rows):
                out[i, :counts[i]] = z[j, :counts[i]]
        return out

    def _count(self, requests: int) -> None:
        """Requests per batch (the router's) and, from the backend, requests per device pass."""
        st = self._stats
        st["batches"] += 1
        st["requests"] += requests
        st["max_requests"] = max(st["max_requests"], requests)
        if self._log_every and st["batches"] % self._log_every == 0:
            packs = dict(getattr(self.backend, "pack_stats", {}) or {})
            per_pass = packs.get("requests", 0) / packs["passes"] if packs.get("passes") else 0.0
            print("strands replica %s: %d batches, %.2f requests/batch (max %d); packed passes %d, "
                  "%.2f requests/pass (max %d)" % (
                      os.environ.get("STRANDS_NEURON_CORES"), st["batches"], st["requests"] / st["batches"],
                      st["max_requests"], packs.get("passes", 0), per_pass, packs.get("max_requests", 0)),
                  file=sys.stderr, flush=True)

    def submit(self, route: str, response: Any, payload: dict) -> None:
        if self.closed:
            response.set_exception(RuntimeError("executor is closed"))
            return
        try:
            if route != "decide":
                raise ValueError("the strands executor serves route 'decide' only; got %r" % route)
            result = self.decide(payload)
        except BaseException as error:  # noqa: BLE001 - delivered to the router
            response.set_exception(error)
        else:
            response.set_result(result)

    def healthy(self) -> bool:
        """False once the executor or its backend is closed, or any tensor-parallel rank process has exited:
        a forward needs every rank, so a replica with a dead rank cannot serve."""
        if self.closed:
            return False
        backend = self.backend
        if getattr(backend, "_closed", False):
            return False
        procs = getattr(backend, "_procs", None) or ()
        try:
            return all(proc.is_alive() for proc in procs)
        except (AttributeError, ValueError, OSError):  # a closed or foreign process handle
            return False

    def close(self) -> None:
        """Stop every rank within the router's shutdown grace period: stop to all, then a bounded join."""
        if self.closed:
            return
        self.closed = True
        backend = self.backend
        backend._closed = True  # noqa: SLF001 - its own close joins ranks one at a time
        try:
            backend._send(("stop",))  # noqa: SLF001
        except (OSError, ValueError):
            pass
        deadline = time.time() + 10
        for proc in backend._procs:  # noqa: SLF001
            proc.join(timeout=max(0.1, deadline - time.time()))
        for proc in backend._procs:  # noqa: SLF001
            if proc.is_alive():
                proc.terminate()



def main(argv: list[str] | None = None) -> int:
    """Fill the Neuron compile cache for a strands checkpoint outside Infinity, with the same executor and
    --python-config, so the router's startup (bounded at one hour per replica) and inference (60 s) deadlines only
    ever load cached graphs:

        python -m infinity_v3_neuron.strands --model-id /models/<checkpoint> --python-config '{...}'
    """
    import argparse

    from . import Placement

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--python-config", default="{}")
    parser.add_argument("--max-input-length", type=int, default=32768)
    args = parser.parse_args(argv)
    config = json.loads(args.python_config)
    lnc = int(config["lnc"]) if "lnc" in config else None
    if lnc is not None:
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)
    count = int(config.get("cores_per_replica", 4))
    config.setdefault("python", sys.executable)
    config.setdefault("cpusets", "none")
    started = time.time()
    executor = StrandsExecutor(model_path=args.model_id, model_type="decision", config=config,
                               placement=Placement(int(config.get("core_offset", 0)), count, lnc),
                               serving_limits={"max_input_length": args.max_input_length})
    print("compiled %d warm shapes in %.0f s" % (len(executor.backend.warm_s), time.time() - started))
    executor.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
