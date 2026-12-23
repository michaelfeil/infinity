"""Reference readout logits for backends/libtorch/tests/strands_block_parity.rs.

strands-decider's transformers backend (prefix_bidir on every layer) computes, for each golden
text question up to --max-prompt tokens, z = bf16(W bf16(h_last))[:k]; writes JSON
{"model", "cases": [{state_ids, question_ids, k, z}]}.

    python scripts/strands-block-reference.py --checkpoint /models/sd26b --out ref.json --device cuda
"""
import argparse
import json
from pathlib import Path

import numpy as np
from strands_decider.backends.transformers import load_backend
from strands_decider.core import load_readout
from strands_decider.core.readout import readout_logits

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--max-prompt", type=int, default=8192)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
backend = load_backend(args.checkpoint, device=args.device, dtype="bfloat16")
backend.applies_readout = False
weight = load_readout(args.checkpoint)
cases = []
for line in open(Path(args.checkpoint) / "golden_vectors.jsonl"):
    row = json.loads(line)
    if row["images"]:
        continue
    qs = list(row["questions"].values())
    if len(row["state_ids"]) + max(len(q["question_ids"]) for q in qs) > args.max_prompt:
        continue
    hidden = np.asarray(backend.forward(row["state_ids"], [q["question_ids"] for q in qs]))
    z = readout_logits(weight, hidden)
    for q, zi in zip(qs, z):
        k = len(q["codes"])
        cases.append({"state_ids": row["state_ids"], "question_ids": q["question_ids"], "k": k,
                      "z": [float(v) for v in zi[:k]]})
    if args.limit and len(cases) >= args.limit:
        break
Path(args.out).write_text(json.dumps({"model": args.checkpoint, "cases": cases}))
print(len(cases), "cases")
