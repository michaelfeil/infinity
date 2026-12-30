# infinity-v3-neuron: AWS Neuron backend for Infinity v3

A [Python backend](../docs/python-backend.md) plugin that runs Infinity v3 models on AWS Trainium2
NeuronCores. Infinity keeps the HTTP API, tokenization, batching and post-processing; this plugin
places one model replica per NeuronCore (or per group of cores) and dispatches batches to a model executor.

The package is the runtime layer only. Model families add an executor module and register it; this keeps
placement, process layout and the backend contract in one place.

## What the plugin provides

- **Placement.** `process_groups` starts one child process per replica and pins it to its logical NeuronCores
  with `NEURON_RT_VISIBLE_CORES` (and `NEURON_LOGICAL_NC_CONFIG` when `lnc` is set) before the child starts. The
  router process never initializes the Neuron runtime. Replicas own `cores_per_replica` consecutive cores, so
  tensor-parallel models can take 2, 4, 8 or more cores per replica. If the router itself runs with
  `NEURON_RT_VISIBLE_CORES` set (a reservation such as `4-7`), replicas are placed inside that range only, and
  `core_offset` / `cores` count from its first core.
- **Host CPU.** Replica children run with `NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION=0` (unless the router's
  environment sets it): the runtime's spinning completion thread otherwise takes about one host core per replica,
  which at one replica per NeuronCore starves tokenization and HTTP.
- **Discovery.** `capabilities` counts logical cores with `neuron-ls`, which does not initialize the runtime.
- **Executor selection.** `create_executor` picks the executor from `--python-config` `"model"` or by asking each
  registered executor whether it recognizes the checkpoint, then constructs it inside the pinned child with
  Infinity's factory arguments plus `config` (the parsed `--python-config`) and `placement` (this child's cores).
- **Typed decisions.** Executors can serve Infinity's `decide` route for every typed-decision protocol; see
  "Typed decisions" in [`docs/python-backend.md`](../docs/python-backend.md) for the payload and the expected
  output rows.

## Requirements

- An AWS Trainium2 instance with the Neuron driver and runtime (tested on the Neuron Deep Learning AMI, SDK 2.34,
  with its torch-neuronx virtual environment). Other Neuron instance types are untested.
- The router built with the Python backend.

## Build and install

```bash
cd libs/infinity-v3
cargo build --release --locked -p infinity_v3-router --no-default-features --features python-backend,http
pip install --target ~/infinity-plugins --no-deps ./python ./python-neuron
```

## Serve

```bash
export INFINITY_PYTHONPATH=~/infinity-plugins
./target/release/infinity_v3 --model-id /models/<model> --backend python-backend \
  --python-config '{"backend":"neuron","lnc":1}' --port 8000
```

## Configuration (`--python-config` keys)

| Key | Default | Meaning |
|---|---|---|
| `model` | detected | Executor name |
| `lnc` | host default | Logical NeuronCore size (`1` or `2` on Trainium2) |
| `cores` | all visible | Logical cores to use |
| `cores_per_replica` | executor default (usually 1) | Consecutive logical cores owned by one replica; a power of two |
| `core_offset` | `0` | First logical core; a multiple of `cores_per_replica` |

Executors add their own keys.

## Executors

Registration order is detection order; `"model"` in `--python-config` overrides detection.

| Name | Serves | Detected when |
|---|---|---|
| `echo` | `decide` (CPU test executor, no model) | never (select with `"model": "echo"`) |
| `laya` | `decide` (Laya typed decisions; [LAYA.md](LAYA.md)) | `rl_agent_config.json` is present |
| `encoder` | `embed` (embedding models), `predict` (sequence classifiers / rerankers) | `config.json` `model_type` is in the encoder allowlist, the checkpoint has no remote code (`auto_map`) and no `rl_agent_config.json` |

### Encoder executor (`infinity_v3_neuron.encoder`)

Runs Hugging Face encoder checkpoints with their native transformers implementation (`AutoModel` for embeddings,
`AutoModelForSequenceClassification` for classifiers), compiled with `torch.compile(backend="neuron")`.
The allowlist is `ENCODER_MODEL_TYPES`: `bert`, `roberta`, `xlm-roberta`, `distilbert`, `electra`, `modernbert`.
Other native transformers architectures may work with `"model": "encoder", "allow_any_arch": true`.

```bash
./target/release/infinity_v3 --model-id BAAI/bge-small-en-v1.5 --backend python-backend \
  --python-config '{"backend":"neuron","lnc":1}' --port 8000
```

Every batch runs on a static `[batch bucket, sequence bucket]` rectangle, because Neuron compiles one graph per
input shape. A batch takes the smallest sequence bucket that holds its longest sequence and is split into chunks of
the largest batch bucket compiled for that length; each chunk is padded to the next batch bucket. Pooling (`cls`,
`mean`, `last_token`) and the float32 cast run inside the compiled graph. Sentence Transformers `Dense` heads listed
in `modules.json` (Identity or Tanh activation) are applied after pooling inside the same graph, as in the LibTorch
backend; other Sentence Transformers module types are rejected at startup. The router normalizes the vectors.

| Key | Default | Meaning |
|---|---|---|
| `seq_buckets` | `[64, 128, 256, 512]` | Sequence buckets, clipped to the input cap. The grid always ends at the input cap rounded up to a multiple of 64, bounded by the position table (`max_position_embeddings`, minus `pad_token_id + 1` for RoBERTa / XLM-R) |
| `batch_buckets` | `[1, 2, 4, 8, 16, 32]` | Batch buckets |
| `max_tokens` | `16384` | Largest `batch * seq` shape compiled; larger batches are split into more forwards |
| `dtype` | Infinity's `--dtype` | `float32` or `bfloat16`. `float16` is rejected; use `bfloat16` |
| `warmup` | `true` | Compile every pooled (or classifier) shape at startup |
| `cc_flags` | `-O1` for ModernBERT, else none | Extra `neuronx-cc` flags for this replica's graphs (appended to `NEURON_CC_FLAGS`) |
| `warmup_tokens` | `false` | Also compile the token-embedding variant at startup |
| `allow_any_arch` | `false` | Accept a native transformers `model_type` outside the allowlist |
| `fused_attention` | `true` | Run self-attention through the fused NKI kernel (`infinity_v3_neuron.fused_attention`): BERT / RoBERTa / XLM-RoBERTa / ModernBERT with 12 or 16 heads of 64 (BERT-family also 12 or 16 heads of 32), `bfloat16`, sequence buckets 128 / 256 / 384 / 512 (other shapes keep the transformers attention) |
| `fused_layernorm` | `true` | BERT / RoBERTa / XLM-RoBERTa: the two post-LayerNorms per layer (`LayerNorm(dense(h) + input)`) run the residual add and LayerNorm as one NKI kernel with fp32 statistics |
| `fused_block` | `true` | BERT / RoBERTa / XLM-RoBERTa: the whole attention block (q / k / v projections, key-padding masked attention, output projection, residual, LayerNorm) as one NKI kernel (`infinity_v3_neuron.fused_block`): head dim 64, hidden % 128 == 0, `bfloat16`, sequence buckets 128 / 256 / 384 / 512. Supersedes `fused_attention` and the attention-output `res_ln` where it runs |
| `fused_mlp` | `true` | BERT / RoBERTa / XLM-RoBERTa: the MLP (intermediate dense + exact or tanh GELU + output dense + residual + LayerNorm) as one NKI kernel (`infinity_v3_neuron.fused_mlp`), rows % 128 == 0, `bfloat16`. Supersedes the MLP-output `res_ln` where it runs |
| `fused_mb_block` | `true` | ModernBERT: the attention half of each encoder layer (pre-LayerNorm without bias, fused `Wqkv`, RoPE, global key-padding or sliding-window attention, `Wo`, residual) as one NKI kernel (`infinity_v3_neuron.fused_modernbert`, `kernels/mb_block.py`): head dim 64, even head count, `bfloat16`, sequence buckets 128 / 256 / 384 / 512, batch % LNC == 0 (other shapes keep the per-op path). Supersedes `fused_attention` on the layers it runs. It runs as `kernels/mb_block_ms.py` (512-token steps: four, two or one sequences; feature-major q / k, no q / k transposes) when all rows share one position table; `INFINITY_NEURON_MB_MULTISEQ=0` keeps `mb_block` |
| `fused_mb_mlp` | `true` | ModernBERT: the MLP half (pre-LayerNorm without bias, gated `Wi`, exact GELU, `Wo`, residual) as one NKI kernel (`kernels/mb_mlp.py`), rows % (128 * LNC) == 0, `bfloat16` |
| `compile` | `true` | `false` runs eagerly on CPU (tests only) |

Limits:

- **Static shapes.** Warmup compiles every bucket shape (24 with the defaults and a 512-token input cap). Each one is a
  separate neuronx-cc compile, so warmup takes a while on first start. Shrink the grid with
  `seq_buckets` / `batch_buckets` when warmup is too slow. Compiled graphs are cached across restarts by the
  Neuron compile cache.
- **Token embeddings** (raw / multi-vector outputs) use a separate token-level graph. It is not compiled at warmup
  unless `warmup_tokens` is set, so the first request at each shape compiles inside the inference deadline and can
  fail. Set `warmup_tokens` when serving token embeddings.
- **SPLADE pooling is not supported.**
- **Token embeddings are not served for checkpoints with `Dense` heads** (the projection applies to pooled rows only).
- **Remote-code checkpoints** (`trust_remote_code`, e.g. GTE `"new"`) are not loaded.

Validated on a trn2.3xlarge (Neuron SDK 2.34 DLAMI, torch-neuronx 2.14.3.1, transformers 5.24.1, LNC=1, 8 replicas)
through the router (`/embeddings`, `/rerank`), against CPU fp32 transformers on 64 texts of 3-120 words:

| Checkpoint | Architecture | Route | dtype | Agreement with CPU fp32 |
|---|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | BERT, CLS pooling | embed | float32 | cosine 1.0000000 (min), max abs 2e-7 |
| `BAAI/bge-small-en-v1.5` | BERT, CLS pooling | embed | bfloat16 | cosine >= 0.99995 |
| `sentence-transformers/all-MiniLM-L6-v2` | BERT, mean pooling | embed | bfloat16 | cosine >= 0.99994 |
| `intfloat/multilingual-e5-small` | BERT (multilingual), mean pooling | embed | bfloat16 | cosine >= 0.99998 |
| `BAAI/bge-reranker-base` | XLM-RoBERTa, sequence classification | rerank | bfloat16 | raw score max abs 0.064 (scores ~ -10..10), top-10 order identical, Spearman 0.9994 |
| `sentence-transformers/msmarco-distilbert-base-v4` | DistilBERT, mean pooling | embed | bfloat16 | cosine >= 0.99989 |
| `sentence-transformers/all-distilroberta-v1` | RoBERTa, mean pooling | embed | bfloat16 | cosine >= 0.99992 |
| `Alibaba-NLP/gte-modernbert-base` | ModernBERT, CLS pooling (compiled at `-O1`, the default for ModernBERT) | embed | bfloat16 | cosine >= 0.99977 |
| `cross-encoder/ms-marco-electra-base` | ELECTRA, sequence classification | rerank | bfloat16 | top-10 order identical, Spearman 0.9998 |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | BERT, sequence classification | rerank | bfloat16 | top-10 order identical, Spearman 0.9998 |

Later starts load the compiled graphs from the cache (`TORCH_NEURONX_NEFF_CACHE_DIR`) instead of compiling.
ModernBERT is compiled with `-O1` by default: at the compiler's default `-O2` some batch x sequence shapes returned
wrong values (CLS cosine 0.996-0.998 vs CPU fp32 at e.g. [16, 128], also in fp32); `-O1` is exact on the same shapes
with a small throughput cost. Override with `"cc_flags"`. Checkpoints without a `tokenizer.json` (e.g. the original
`distilbert-base-uncased-finetuned-sst-2-english`) are rejected by the router itself, on any backend.

## Adding a model executor

```python
# my_models/plugin.py
import os

from infinity_v3_neuron import register_executor

def detect(model_path):
    return os.path.exists(os.path.join(model_path, "my_model_config.json"))

register_executor("my-model", "my_models.executor:MyExecutor", detect=detect, cores_per_replica=1)
```

The executor class follows the Python backend executor protocol (`submit(route, response, payload)`,
`healthy()`, `close()`). It receives the factory keywords documented in `docs/python-backend.md`, plus `config`
and `placement`. Executors should compile every shape they can be asked for during construction or warmup:
a cold Neuron compile inside Infinity's per-batch inference deadline fails the replica pool.

## Licenses

The package ships the V3 `LICENSE` and `NOTICE`, the applicable license texts under `LICENSES/`, and
`THIRD_PARTY_NOTICES.md` for the Apache-2.0 kernel sources. These are copies of the files in `libs/infinity-v3`;
`tests/test_packaging.py` checks that they stay identical.

## Tests

```bash
cd libs/infinity-v3
PYTHONPATH=python-neuron:python python -m unittest discover -s python-neuron/tests  # encoder tests need torch + transformers (skipped otherwise)
INFINITY_PYTHONPATH=<site-packages with both packages> INFINITY_PYTHON_DECISION_MODEL=/tmp \
INFINITY_PYTHON_CONFIG='{"backend":"neuron","model":"echo"}' \
  cargo test --locked -p infinity-v3-backend-python --test python_smoke
```
