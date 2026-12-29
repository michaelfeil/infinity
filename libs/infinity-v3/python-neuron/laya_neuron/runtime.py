"""Host side: tokenization via laya, static-shape bucketing, decode via laya's own `_decode_answers`.

    rt = BucketedRunner(agent, fwd_callable, l_buckets=(128, 256, 512), n_buckets=(1,2,4,...,64), k_buckets=(16, 128))
    rt.predict(state, questions)            # same dict shape as agent.predict
    rt.forward_batch(b)                     # collated laya batch -> (logits [N,kmax0], act [N,3]) numpy

The padded batch follows laya's `backends.base.pad_batch` rules: padding rows carry pad tokens, token 0 valid (no
all-masked softmax row), one live marker at position 0, qtype 0. Outputs are sliced back to the request.
"""
import bisect
import time

import numpy as np
import torch

import os
DEFAULT_L = tuple(int(x) for x in os.environ.get("LAYA_L_BUCKETS", "128,256,512").split(","))
DEFAULT_N = (1, 2, 4, 8, 16, 32, 64)
DEFAULT_K = (16, 128)


def pick(buckets, x):
    i = bisect.bisect_left(buckets, x)
    if i == len(buckets):
        raise ValueError("size %d exceeds the largest bucket %d" % (x, buckets[-1]))
    return buckets[i]


def pad_to_bucket(b, pad_id, L, n, K, dtype_ids=torch.int64):
    N, L0 = b["input_ids"].shape
    k0 = b["marker_pos"].shape[1]
    ids = torch.full((n, L), pad_id, dtype=dtype_ids)
    ids[:N, :L0] = b["input_ids"]
    att = torch.zeros((n, L), dtype=torch.int64)
    att[:N, :L0] = b["attention_mask"]
    att[N:, 0] = 1
    mpos = torch.zeros((n, K), dtype=torch.int64)
    mpos[:N, :k0] = b["marker_pos"]
    mmask = torch.zeros((n, K), dtype=torch.bool)
    mmask[:N, :k0] = b["marker_mask"]
    mmask[N:, 0] = True
    qt = torch.zeros((n,), dtype=torch.int64)
    qt[:N] = b["qtype"]
    return (ids, att, mpos, mmask, qt), N, k0


class BucketedRunner:
    def __init__(self, agent, fwd, device="cpu", l_buckets=DEFAULT_L, n_buckets=DEFAULT_N, k_buckets=DEFAULT_K,
                 row_cap=None):
        self.agent, self.fwd, self.device = agent, fwd, torch.device(device)
        self.row_cap = dict(row_cap or {})  # {L bucket: max rows per forward}
        self.Lb, self.Nb, self.Kb = tuple(l_buckets), tuple(n_buckets), tuple(k_buckets)
        self.pad_id = agent.tok.pad_token_id
        self.last_timing = {}

    def shape_for(self, b):
        N, L0 = b["input_ids"].shape
        return pick(self.Lb, L0), pick(self.Nb, N), pick(self.Kb, b["marker_pos"].shape[1])

    @torch.no_grad()
    def forward_batch(self, b):
        """b: laya collated batch (CPU). Splits rows into chunks of the largest n bucket."""
        N = b["input_ids"].shape[0]
        L_all = pick(self.Lb, int(b["attention_mask"].sum(-1).max()))
        nmax = min(self.Nb[-1], self.row_cap.get(L_all, self.Nb[-1]))
        outs_l, outs_a = [], []
        t_dev = 0.0
        for s in range(0, N, nmax):
            sub = {k: b[k][s:s + nmax] for k in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")}
            # trim trailing all-pad columns of this chunk
            L0 = int(sub["attention_mask"].sum(-1).max())
            k0 = int(sub["marker_mask"].sum(-1).max())
            sub["input_ids"], sub["attention_mask"] = sub["input_ids"][:, :L0], sub["attention_mask"][:, :L0]
            sub["marker_pos"], sub["marker_mask"] = sub["marker_pos"][:, :k0], sub["marker_mask"][:, :k0]
            L, n, K = self.shape_for(sub)
            args, Nr, k0 = pad_to_bucket(sub, self.pad_id, L, n, K)
            t0 = time.perf_counter()
            args = [a.to(self.device) for a in args]
            logits, act = self.fwd(*args)
            logits, act = logits.cpu(), act.cpu()
            t_dev += time.perf_counter() - t0
            outs_l.append(logits[:Nr, :k0].float().numpy())
            outs_a.append(torch.softmax(act[:Nr].float(), -1).numpy())
        kmax = max(o.shape[1] for o in outs_l)
        logits = np.concatenate([np.pad(o, ((0, 0), (0, kmax - o.shape[1])), constant_values=-1e4) for o in outs_l])
        self.last_timing["device_s"] = t_dev
        return logits, np.concatenate(outs_a)

    def predict(self, state, questions):
        """Mirror of laya Agent.predict for the plain single-state path (no hooks, no lang temps)."""
        from laya.common import collate_items
        a = self.agent
        t0 = time.perf_counter()
        ids = list(questions.keys())
        for qid in ids:
            a._check_question(qid, questions[qid])
        internal = {qid: a._to_internal(questions[qid]) for qid in ids}
        items = a._encode_state(state, ids, internal)
        b = collate_items([items], self.pad_id)
        t1 = time.perf_counter()
        logits, act = self.forward_batch(b)
        t2 = time.perf_counter()
        answers = a._decode_answers(logits, act, items, ids, internal, 0)
        t3 = time.perf_counter()
        self.last_timing.update(host_pre_s=t1 - t0, fwd_s=t2 - t1, host_post_s=t3 - t2)
        return {"answers": answers}


def pack_sequences(seqs, L, R=None, S=None, K=16, pad_id=0, max_q_per_row=None):
    """Pack question sequences into rows of length L (first-fit decreasing; no sequence is split).

    seqs: list of dicts {"ids": [int], "markers": [int] (relative to the sequence start), "qtype": int}.
    Returns (tensors, order): tensors = (input_ids [R,L], seg [R,L], pos_ids [R,L], qtype_tok [R,L],
    slot_pos [R,S], q_cls_slot [Q], q_mk_slot [Q,K], marker_mask [Q,K]) with Q = len(seqs) (+ padding questions
    if R/S/K buckets require none -- Q is exact); order[i] = index of seqs[i] in the outputs (identity).
    R / S default to what is needed; pass bucket sizes to get static shapes (extra rows are pure padding).
    max_q_per_row caps the sequences per row (static question / slot capacities assume it); None: no cap.
    """
    idx = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]["ids"]))
    rows, fill = [], []
    for i in idx:
        n = len(seqs[i]["ids"])
        assert n <= L, (n, L)
        for r in range(len(rows)):
            if fill[r] + n <= L and (max_q_per_row is None or len(rows[r]) < max_q_per_row):
                rows[r].append(i); fill[r] += n
                break
        else:
            rows.append([i]); fill.append(n)
    R = R or len(rows)
    assert len(rows) <= R, (len(rows), R)
    slots_needed = max(sum(1 + len(seqs[i]["markers"]) for i in r) for r in rows)
    S = S or slots_needed
    assert slots_needed <= S, (slots_needed, S)
    Q = len(seqs)
    ids = torch.full((R, L), pad_id, dtype=torch.int64)
    seg = torch.zeros((R, L), dtype=torch.int64)
    pos = torch.zeros((R, L), dtype=torch.int64)
    qt = torch.zeros((R, L), dtype=torch.int64)
    slot = torch.zeros((R, S), dtype=torch.int64)
    q_cls = torch.zeros((Q,), dtype=torch.int64)
    q_mk = torch.zeros((Q, K), dtype=torch.int64)
    mm = torch.zeros((Q, K), dtype=torch.bool)
    for r, members in enumerate(rows):
        off, si = 0, 0
        for sid, i in enumerate(members, start=1):
            sq = seqs[i]; n = len(sq["ids"])
            ids[r, off:off + n] = torch.tensor(sq["ids"])
            seg[r, off:off + n] = sid
            pos[r, off:off + n] = torch.arange(n)
            qt[r, off:off + n] = int(sq["qtype"])
            slot[r, si] = off; q_cls[i] = r * S + si; si += 1
            assert len(sq["markers"]) <= K, (len(sq["markers"]), K)
            for j, mpos in enumerate(sq["markers"]):
                slot[r, si] = off + int(mpos); q_mk[i, j] = r * S + si; mm[i, j] = True; si += 1
            off += n
    return (ids, seg, pos, qt, slot, q_cls, q_mk, mm), rows
