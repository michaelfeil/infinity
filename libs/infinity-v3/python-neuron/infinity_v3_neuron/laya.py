"""Laya typed-decision executor for the Infinity v3 Neuron plugin (Trainium2).

Infinity's router builds the Laya sequences, schedules batches and post-processes the answers. This plugin
runs the ModernBERT encoder and the Laya decision head on one NeuronCore with PyTorch Native
(`torch.compile(backend="neuron")`). It uses:

* static shape buckets, so a batch never triggers a recompile after warmup;
* sequence packing: questions are packed first-fit into rows of a bucket length with block-diagonal attention,
  so padding to the batch's longest sequence is not computed;
* bf16 weights with an fp32 residual stream, which matches the CPU FP32 reference within the bf16 floor;
* above 1024 tokens, nkilib `attention_cte` with per-segment bounds for global layers and a fused banded
  sliding-window kernel for the 128-token local layers.

One replica per NeuronCore (the plugin's default placement). Selected automatically for checkpoints with
`rl_agent_config.json`, or with `"model": "laya"`:

    infinity_v3 --model-id /models/laya --backend python-backend \
        --python-config '{"backend":"neuron","lnc":1}'

Config keys (all optional):
    buckets          row lengths to pack into (default 128, 256, then 1024 and powers of two up to
                     max_input_length). Rows of 1024+ use bounds-based attention kernels whose cost per token does not
                     depend on how the row is split, so sequences of 257-1024 tokens share 1024-token rows.
    rows             packed rows per forward, per bucket length, e.g. {"128": 64, "512": 16}
    r_step           packed-row bucket step above 12 rows (default 8); below that 1,2,3,4,6,8,12
    planner          "cost" (default): per batch, pick the row lengths with the lowest device cost measured at
                     warmup (short sequences may share longer rows); "bucket": each sequence in its smallest bucket
    warmup           compile every static shape before serving (default true). Warmup takes about 11 min
                     cold for the default buckets with one replica; replicas share the compile cache.

Set INFINITY_NEURON_TIMING=1 to print per-replica device / host timing every 100 batches.
"""
from __future__ import annotations

import bisect
import json
import os
import time
from typing import Any

import numpy as np

_DEFAULT_ROWS = {128: 64, 192: 40, 256: 32, 384: 8, 512: 4, 1024: 16, 2048: 8, 4096: 4, 8192: 2,
                 1152: 2, 2176: 1, 4224: 1, 8320: 1}
# Static shape grid. For a bucket length L and packed rows R, the slot / question capacities are fixed functions of
# (R, L) so every reachable forward is one of a handful of shapes that warmup compiles ahead of serving: a cold
# neuronx-cc compile inside Infinity's 60 s inference deadline would fail the replica pool.
_LAYA, _WARMUP = 0, 3  # decision kind codes (docs/python-backend.md, "Typed decisions")
_MIN_TOKENS_PER_Q = 32  # a Laya sequence is >= ~40 tokens ([CLS] head [SEP] markers [SEP] state [SEP])
_TIMING = os.environ.get("INFINITY_NEURON_TIMING", "0") == "1"
_TIMES = {"batches": 0, "calls": 0, "rows": 0, "q": 0, "submit_s": 0.0, "device_s": 0.0, "host_pack_s": 0.0}


class NeuronLayaExecutor:
    def __init__(self, model_path: str, config: dict, serving_limits: dict | None, model_type: str):
        if model_type != "decision":
            raise ValueError("the Neuron backend serves Laya decision checkpoints (model_type=decision); got %r"
                             % model_type)
        os.environ.setdefault("USE_TF", "0")
        import torch
        import torch._dynamo as dyn
        import torch_neuronx  # noqa: F401
        from laya.common import build_model  # noqa: F401  (ensures laya is importable)
        import laya
        from laya_neuron.model import LayerwiseForward, NeuronDecisionForward

        self.torch = torch
        self.device = "neuron"
        for k, v in (("cache_size_limit", 256), ("recompile_limit", 256), ("accumulated_cache_size_limit", 4096)):
            if hasattr(dyn.config, k):
                setattr(dyn.config, k, max(getattr(dyn.config, k), v))
        max_len = int((serving_limits or {}).get("max_input_length") or 512)
        agent = laya.load(model_path, device="cpu", vegaml=False)
        self.pad_id = agent.tok.pad_token_id
        # Row lengths: short rows (128 ... 512, fused short-row attention kernel; 192 dense), then 1,024 and up on the
        # bounds kernels, whose cost per token does not depend on how a row is split into sequences.
        long_top = 1024
        while long_top < max_len:
            long_top *= 2
        # 192 stays: sequences a few tokens over 128 would otherwise pay for a whole 256-token row.
        # Long rows also get a "+128" length (1,152 / 2,176 / 4,224 / 8,320): a sequence a few tokens over a power of two
        # (e.g. 1,027 tokens) otherwise takes a 2x row alone. Long-row cost is ~linear in tokens, so +128 costs ~+6-12 %.
        plus = config.get("plus_rows", True)
        # 384 / 512: the fused short-row attention kernel covers L <= 512, so these rows cost about as much per token as 256
        # and keep 257-512-token sequences out of 1,024-token rows.
        # (384 / 512 only when the grid stops at 1,024: with 2,048+ rows also loaded, the extra NEFFs no longer fit
        # per-core HBM at LNC=1, and those deployments serve long inputs anyway.)
        mid = [384, 512] if long_top <= 1024 else []
        buckets = config.get("buckets") or [128, 192, 256] + mid + [x for b in (1024, 2048, 4096, 8192) if b <= long_top
                                                               for x in ((b, b + 128) if plus and b < max_len else (b,))]
        self.buckets = sorted({int(b) for b in buckets})
        rows = {int(k): int(v) for k, v in (config.get("rows") or {}).items()}
        self.rows = {L: rows.get(L, _DEFAULT_ROWS.get(L, 2)) for L in self.buckets}
        long_l = max(self.buckets) >= 1024
        model = agent.model.eval().to(torch.bfloat16)
        fwd = NeuronDecisionForward(model, attn="nki" if long_l else "explicit", gelu_impl="erf_fp32",
                                    nki_min_len=1024).eval().to("neuron")
        compile_fn = lambda f: torch.compile(f, backend="neuron", dynamic=False, fullgraph=True)  # noqa: E731
        swa = bool(config.get("swa_kernel", True)) and long_l
        self.forward = LayerwiseForward(fwd, compile_fn, window_min_len=1024, head_select=True,
                                        softmax=config.get("softmax", "explicit"),
                                        short_kernel=bool(config.get("short_attn", True)),
                                        **({"swa_kernel": True} if swa else {}))
        self.forward.resid_fp32 = True
        self.kmax_bucket = int(config.get("kmax", 16))
        # Packed-row buckets: powers of two up to 8, then steps of `r_step` (padding a 33-row batch to 64 doubles
        # device work; device time is ~95% of a replica's busy time).
        r_step = int(config.get("r_step", 8))
        self.planner = config.get("planner", "cost")  # "cost": measured-cost row plan; "bucket": smallest bucket
        # Short rows: a fine row-count grid (padding 33 rows to 64 doubles device work). Rows of 1,024+ tokens: powers
        # of two only -- each row is large, and every loaded NEFF reserves device memory for its spill/DMA rings, so
        # a fine grid at long lengths does not fit in HBM at LNC=1 (two cores per HBM bank).
        # With long rows the per-core HBM budget at LNC=1 (two cores share a bank) is the limit on loaded NEFFs, so the
        # short-row grid gets coarser steps (r_step 16) when the grid also holds 1,024+ rows.
        r_short = r_step if not long_l else int(config.get("r_step_long", 32))
        # rows of 384 / 512 tokens: powers of two only when long rows share the HBM budget (see below)
        sparse_mid = False
        self.r_buckets = {L: (sorted({r for r in (1, 2, 4, 8) if r <= self.rows[L]} | {self.rows[L]})
                              if (sparse_mid and L in (384, 512)) else
                              sorted({r for r in (1, 2, 3, 4, 6, 8, 12) if r <= self.rows[L]} |
                                     set(range(r_short, self.rows[L] + 1, r_short)) | {16, self.rows[L]} & set(range(1, self.rows[L] + 1))) if L < 1024 else
                              sorted({r for r in (1, 2, 4, 8, 16, 32) if r <= self.rows[L]} | {self.rows[L]}))
                          for L in self.buckets}
        self.cost = {}  # (L, R) -> measured device ms (warmup); falls back to a linear model
        self.closed = False
        if config.get("warmup", True):
            self.warmup()
        for k in _TIMES:
            _TIMES[k] = 0 if isinstance(_TIMES[k], int) else 0.0
        if _TIMING:  # the planner's measured cost table (ms per forward, by row length and row count)
            import sys as _sys
            print("NEURON_COST " + json.dumps({"%d,%d" % k: round(1e3 * v, 2) for k, v in sorted(self.cost.items())}),
                  file=_sys.stderr, flush=True)

    # --------------------------------------------------------------- packing
    def _pack(self, seqs, L, R):
        from laya_neuron.runtime import pack_sequences
        kneed = max((len(s["markers"]) for s in seqs), default=1)
        K = self.kmax_bucket if kneed <= self.kmax_bucket else 128
        t, rows = pack_sequences(seqs, L, R=R, K=K, pad_id=self.pad_id, max_q_per_row=self._q_per_row(L))
        return t, rows, K

    @staticmethod
    def _q_per_row(L):
        """Questions per packed row that the static shapes hold. Packing enforces it, so short questions (an empty
        state gives ~20 tokens) take more rows instead of overflowing the question / slot capacity."""
        return max(1, L // _MIN_TOKENS_PER_Q)

    def _caps(self, L, Rp, K):
        """Static slot / question capacity for (L, R, K)."""
        q_per_row = self._q_per_row(L)
        Qp = Rp * q_per_row
        Sp = min(q_per_row * (1 + K), L)  # every slot is a distinct token of the row
        return Sp, Qp

    def _run_packed(self, seqs, L):
        """Run one packed forward for `seqs` (all fit in one call). Returns (logits [Q,K], act [Q,3])."""
        torch = self.torch
        import time as _time
        _tp0 = _time.perf_counter()
        t, rows, K = self._pack(seqs, L, R=None)
        ids, seg, pos, qt, slot, qc, qm, mm = t
        R, S, Q = ids.shape[0], slot.shape[1], qc.shape[0]
        Rp = _bucket(self.r_buckets[L], R)
        Sp, Qp = self._caps(L, Rp, K)
        assert S <= Sp and Q <= Qp, (S, Sp, Q, Qp)

        def pad(x, shape, val=0):
            out = torch.full(shape, val, dtype=x.dtype)
            out[tuple(slice(0, n) for n in x.shape)] = x
            return out
        ids2 = pad(ids, (Rp, L), self.pad_id)
        seg2, pos2, qt2 = pad(seg, (Rp, L)), pad(pos, (Rp, L)), pad(qt, (Rp, L))
        slot2 = pad(slot, (Rp, Sp))
        qc2 = pad((qc // S) * Sp + qc % S, (Qp,))
        qm2 = pad((qm // S) * Sp + qm % S, (Qp, K))
        mm2 = pad(mm, (Qp, K)); mm2[Q:, 0] = True
        import time as _time
        t1 = _time.perf_counter()
        if _TIMING:
            _TIMES["host_pack_s"] += t1 - _tp0
        with torch.no_grad():
            lo, act = self.forward.forward_packed(*[x.to(self.device) for x in (ids2, seg2, pos2, qt2, slot2, qc2,
                                                                                   qm2, mm2)])
            lo_c, act_c = lo[:Q].float().cpu().numpy(), torch.softmax(act[:Q].float(), -1).cpu().numpy()
        t2 = _time.perf_counter()
        if _TIMING:
            _TIMES["device_s"] += t2 - t1
            _TIMES["calls"] += 1
            _TIMES["rows"] += Rp
            _TIMES["q"] += Q
            _TIMES["L%d_rows" % L] = _TIMES.get("L%d_rows" % L, 0) + Rp
            _TIMES["L%d_calls" % L] = _TIMES.get("L%d_calls" % L, 0) + 1
            _TIMES["L%d_dev_s" % L] = _TIMES.get("L%d_dev_s" % L, 0.0) + (t2 - t1)
            _TIMES["L%d_q" % L] = _TIMES.get("L%d_q" % L, 0) + Q
        return lo_c, act_c

    def warmup(self):
        """Compile every (L, R, K) shape the packer can produce (K = 16 and 128 option slots)."""
        for L in self.buckets:
            for Rp in self.r_buckets[L]:
                for K in sorted({self.kmax_bucket, 128}):
                    n = Rp  # Rp full-length sequences -> exactly Rp rows
                    mk = list(range(1, 1 + (2 if K == self.kmax_bucket else self.kmax_bucket + 1)))
                    seqs = [{"ids": [self.pad_id + 1] * L, "markers": mk, "qtype": 0} for _ in range(n)]
                    self._run_packed(seqs, L)
                    if K == self.kmax_bucket:  # time the loaded graph: the planner's cost table
                        ts = []
                        for _ in range(3):
                            t0 = time.perf_counter()
                            self._run_packed(seqs, L)
                            ts.append(time.perf_counter() - t0)
                        self.cost[(L, Rp)] = sorted(ts)[1]

    # --------------------------------------------------------------- protocol
    def _decide(self, payload) -> np.ndarray:
        n = int(payload["batch_size"])
        T = int(payload["seq_len"])
        ids = np.asarray(payload["input_ids"]).reshape(n, T)
        lengths = np.asarray(payload["lengths"]).reshape(n)
        kinds = np.asarray(payload["kinds"]).reshape(n)
        if np.any((kinds != _LAYA) & (kinds != _WARMUP)):
            raise ValueError("the Laya executor serves Laya decisions only; got kinds %s"
                             % sorted(set(int(k) for k in kinds)))
        qtypes = np.asarray(payload["question_types"]).reshape(n)
        offs = np.asarray(payload["marker_offsets"]).reshape(n + 1)
        marks = np.asarray(payload["markers"]).reshape(-1)
        # Laya rows: one value per marker; warmup rows: one placeholder (output_counts is authoritative)
        counts = [int(c) for c in np.asarray(payload["output_counts"]).reshape(n)]
        width = max(counts + [1]) + 1
        out = np.zeros((n, width), dtype=np.float32)
        seqs, idx = [], []
        for i in range(n):
            mk = [int(x) for x in marks[offs[i]:offs[i + 1]]] if kinds[i] == _LAYA else [1]  # warmup: dummy marker
            seqs.append({"ids": ids[i, :int(lengths[i])].tolist(), "markers": mk, "qtype": int(qtypes[i])})
            idx.append(i)
        for L, chunk in self._plan(list(zip(idx, seqs))):
            self._emit(chunk, L, out, counts, width)
        return np.ascontiguousarray(out)

    def _shape_cost(self, L, R):
        c = self.cost.get((L, R))
        return c if c is not None else R * L * (1.0 + L / 1024.0)  # untimed shapes: relative linear model

    def _chunks(self, items, L):
        """First-fit-decreasing rows of L, cut into forwards of at most rows[L] rows (and the question cap).
        Returns ([(L, chunk)], estimated cost)."""
        qcap = self._caps(L, self.rows[L], 16)[1]
        qrow = self._q_per_row(L)
        rows, fill = [], []
        for it in sorted(items, key=lambda x: -len(x[1]["ids"])):
            n = len(it[1]["ids"])
            for r in range(len(rows)):
                if fill[r] + n <= L and len(rows[r]) < qrow:
                    rows[r].append(it); fill[r] += n
                    break
            else:
                rows.append([it]); fill.append(n)
        plan, cost, cur, nq = [], 0.0, [], 0
        for r in rows:
            if cur and (len(cur) >= self.rows[L] or nq + len(r) > qcap):
                plan.append((L, [it for row in cur for it in row]))
                cost += self._shape_cost(L, _bucket(self.r_buckets[L], len(cur)))
                cur, nq = [], 0
            cur.append(r); nq += len(r)
        if cur:
            plan.append((L, [it for row in cur for it in row]))
            cost += self._shape_cost(L, _bucket(self.r_buckets[L], len(cur)))
        return plan, cost

    def _plan(self, items):
        """Choose row lengths for a batch with the device costs measured at warmup.

        Each sequence has a length class (its smallest bucket). Every class may run in rows of its own length or of
        any longer bucket (up to 1,024 tokens, where the bounds kernels make longer rows cost the same per token);
        all class -> row-length maps that never send two classes "past" each other are tried and the cheapest
        plan wins. "bucket" planner: each class in its own rows only."""
        if not items:
            return []
        import itertools
        by_class = {}
        for it in items:
            by_class.setdefault(_bucket(self.buckets, len(it[1]["ids"])), []).append(it)
        classes = sorted(by_class)
        if self.planner != "cost":
            options = [[c] for c in classes]
        else:
            top = max([b for b in self.buckets if b <= 1024] or self.buckets[:1])
            options = [[b for b in self.buckets if c <= b <= max(c, top)] for c in classes]
        best = None
        for targets in itertools.product(*options):
            if any(t2 < t1 for t1, t2 in zip(targets, targets[1:])):
                continue  # monotone maps only: a longer class never runs in shorter rows than a shorter class
            groups = {}
            for c, t in zip(classes, targets):
                groups.setdefault(t, []).extend(by_class[c])
            plan, cost = [], 0.0
            for L, g in groups.items():
                p, c_ = self._chunks(g, L)
                plan += p; cost += c_
                if best is not None and cost >= best[0]:
                    break
            if best is None or cost < best[0]:
                best = (cost, plan)
        return best[1]

    def _emit(self, chunk, L, out, counts, width):
        from laya_neuron.runtime import pack_sequences
        _, rows = pack_sequences([s for _, s in chunk], L, K=128, max_q_per_row=self._q_per_row(L))
        if len(rows) > self.rows[L] and len(chunk) > 1:  # did not fit the largest compiled R: split
            half = len(chunk) // 2
            self._emit(chunk[:half], L, out, counts, width)
            self._emit(chunk[half:], L, out, counts, width)
            return
        lo, act = self._run_packed([s for _, s in chunk], L)
        for j, (i, _) in enumerate(chunk):
            k = counts[i]
            if k:
                out[i, :k] = lo[j, :k]
            out[i, width - 1] = act[j, 0]  # probability of acting (laya act head class 0)

    def submit(self, route: str, response: Any, payload: dict) -> None:
        import time as _time
        t0 = _time.perf_counter()
        if self.closed:
            response.set_exception(RuntimeError("executor is closed"))
            return
        try:
            if route != "decide":
                raise ValueError("the Neuron Laya backend serves route 'decide' only; got %r" % route)
            result = self._decide(payload)
        except BaseException as error:  # noqa: BLE001 - delivered to the Rust side
            response.set_exception(error)
        else:
            response.set_result(result)
        if _TIMING:
            _TIMES["submit_s"] += _time.perf_counter() - t0
            _TIMES.setdefault("first_t", t0)
            _TIMES["wall_s"] = _time.perf_counter() - _TIMES["first_t"]
            _TIMES["batches"] += 1
            if _TIMES["batches"] % 100 == 0:
                import sys as _sys
                print("NEURON_TIMING " + json.dumps({k: round(v, 3) for k, v in _TIMES.items() if k != "first_t"}), file=_sys.stderr,
                      flush=True)

    def healthy(self) -> bool:
        return not self.closed

    def close(self) -> None:
        self.closed = True


def _bucket(buckets, x):
    i = bisect.bisect_left(buckets, x)
    if i == len(buckets):
        raise ValueError("size %d exceeds the largest bucket %d" % (x, buckets[-1]))
    return buckets[i]


def create_executor(**kwargs) -> NeuronLayaExecutor:
    return NeuronLayaExecutor(kwargs["model_path"], kwargs.get("config") or {}, kwargs.get("serving_limits"),
                              kwargs.get("model_type", ""))
