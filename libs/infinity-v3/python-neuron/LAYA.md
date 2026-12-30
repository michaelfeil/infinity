# Laya typed decisions on AWS Trainium2 (`infinity-v3-neuron` executor `laya`)

The `laya` executor of the [Neuron plugin](README.md) serves
[Laya](https://huggingface.co/convaiinnovations/laya) typed decisions (`/v1/systemone`) on AWS Trainium2
NeuronCores. Infinity keeps the HTTP API, tokenization, Laya prompt building, batching and answer decoding; the
executor runs the ModernBERT encoder and the Laya decision head with PyTorch Native
(`torch.compile(backend="neuron")`), one replica per NeuronCore. It is selected automatically for checkpoints with
`rl_agent_config.json` (or with `"model": "laya"`).

## What the executor does

- **Sequence packing.** Questions are packed first-fit into rows of a bucket length with block-diagonal attention,
  so no compute is spent on padding to the batch's longest sequence.
- **Static shapes.** Row lengths (128, 192, 256, 1,024, then powers of two up to `max_input_length`), packed-row
  counts and slot capacities are fixed grids. Warmup compiles every reachable shape, so serving never compiles
  (a compile inside the router's inference deadline would fail the replica pool).
- **Cost planner.** Warmup also times every compiled shape. For each batch the plugin assigns each length class
  (128 / 192 / 256 / 1,024) to its own row length or a longer one, tries every such assignment, and keeps the one
  with the lowest measured device time. Short sequences pad up into longer shared rows when that is cheaper.
- **Numerics.** bf16 weights with an fp32 residual stream (LayerNorm, residual adds, GeGLU product). It passes the
  same three-way accuracy gate (against CPU FP32 and CPU bf16 autocast) as the in-process port.
- **Short rows.** 128, 256, 384 and 512-token rows use a fused NKI attention kernel (`laya_neuron/kernels/attn_short.py`):
  RoPE, per-query segment / band bounds via `range_select`, fp32 softmax and PV in SBUF/PSUM, reading q / k / v
  straight from the QKV projection and writing the o_proj input layout.
- **Long context.** At 1,024 tokens and above: NKI Library `attention_cte` with per-segment bounds for the global
  layers, and a fused banded-attention NKI kernel for the sliding-window layers.

## Requirements

- A Trainium2 instance (`trn2.3xlarge`: 8 physical NeuronCores) on the AWS Neuron SDK 2.34 DLAMI. Use its
  torch-neuronx venv: `/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1`.
- `laya==0.5.10` and `transformers==5.24.1` (for the checkpoint loader), installed next to the venv.
- The router built with the Python backend.

## Build and install

```bash
# router (Rust toolchain from rust-toolchain.toml)
cd libs/infinity-v3
cargo build --release --locked -p infinity_v3-router --no-default-features --features python-backend,http

# plugin + the Python backend package, into a side directory so the DLAMI venv is unchanged
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
pip install --target ~/xpkgs_inf --no-deps ./python ./python-neuron
pip install --target ~/xpkgs --no-deps "laya==0.5.10" "transformers==5.24.1" "tokenizers>=0.23.1,<0.24" regex
```

## Serve

```bash
export PYTHONPATH=~/xpkgs_inf:~/xpkgs INFINITY_PYTHONPATH=~/xpkgs_inf:~/xpkgs USE_TF=0
export TORCH_NEURONX_NEFF_CACHE_DIR=~/neff_cache     # compiled graphs persist across restarts
./target/release/infinity_v3 --model-id /models/laya --served-model-name laya \
  --backend python-backend --python-config '{"backend":"neuron","lnc":1}' \
  --dtype bfloat16 --max-batch-tokens 32768 --max-concurrent-requests 4096 --port 8000
```

```bash
curl -s localhost:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "laya",
  "state": "Hi, we were billed twice for March. Please refund the duplicate today or we will cancel our plan.",
  "questions": {
    "department": {"type": "choice", "instructions": "Which department should handle this?",
                   "criteria": {"billing": "invoices, payments, refunds", "technical": "bugs, outages, system errors",
                                "other": "everything else"}},
    "churn": {"type": "noul", "instructions": "Does the user threaten to cancel or leave?"}}}'
```

The first start compiles every shape on one replica at a time and stores them in the NEFF cache. Later starts, and
the other replicas, load them from the cache.

## Configuration (`--python-config` keys)

Placement keys (`lnc`, `cores`, `core_offset`) are the plugin's; see [README.md](README.md). The executor's own keys:

| Key | Default | Meaning |
|---|---|---|
| `buckets` | 128, 192, 256, 384, 512, 1024 at `max_input_length` <= 1024; with longer inputs 128, 192, 256, 1024, 1152, then powers of two each with a +128 row (2176, 4224, ...) | Packed row lengths. Rows of 1,024+ use bounds-based NKI attention (cost per token independent of how the row is split), so 257-1,024-token sequences share 1,024-token rows |
| `rows` | 64 / 40 / 32 / 16 at 128 / 192 / 256 / 1,024 (8 / 4 / 2 at 2,048 / 4,096 / 8,192) | Maximum packed rows per forward, per row length |
| `plus_rows` | `true` | Add a +128-token row next to each long power of two, so a sequence a few tokens over (e.g. 1,027) does not take a 2x row alone |
| `r_step_long` | `32` | Short-row count step when the grid also has 1,024+ rows (keeps the loaded NEFF set inside per-core HBM at LNC=1) |
| `r_step` | `8` | Packed-row bucket step above 12 rows (1, 2, 3, 4, 6, 8, 12 below) |
| `planner` | `"cost"` | `"cost"`: measured-cost row plan; `"bucket"`: each sequence in its smallest row length |
| `softmax` | `"explicit"` | `"explicit_addbias"`: mask applied as an additive fp32 bias built once per forward (same numerics; -8 % at 192-token rows, +1-2 % at 128 / 256) |
| `kmax` | `16` | Option slots per question in the small graph (questions with more options use the 128-slot graph) |
| `short_attn` | `true` | Fused NKI attention kernel for 128 / 256 / 384 / 512-token rows (RoPE + segment / band masking + softmax + PV in one kernel, token-major in and out) |
| `swa_kernel` | `true` | Fused sliding-window NKI kernel at row lengths >= 1,024 |
| `warmup` | `true` | Compile and time every shape before serving |

Set `INFINITY_NEURON_TIMING=1` to log per-replica device and host time every 100 batches.

## Limits

- Laya typed decisions only (the `decide` route). Embeddings and other model types are rejected.
- Text checkpoints (`convaiinnovations/laya` and its `multilingual/` sub-checkpoint). Image, audio and video
  inputs are not supported.
