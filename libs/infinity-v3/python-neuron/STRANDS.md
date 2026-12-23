# Strands Decider on AWS Trainium2

The `strands` executor serves [Strands Decider](https://github.com/strands-labs/strands-decider) checkpoints
(`decision_config.json` `interface: strands-decider`) on Trainium2 through `/v1/systemone`. It wraps the
strands-decider Neuron backend (`strands_decider.backends.neuron`): Gemma 4's decoder split tensor-parallel over a
replica's NeuronCores, with the vision tower for image requests.

Infinity's router owns the protocol (`--decision-protocol strands`): it renders the strands-chat prompts token for
token, sends a request's questions as one group of BlockOptionTokens sequences that share the state prefix, and
computes the answers (soft-cap, temperature, softmax, strands-decider's confidence formulas, 4-place rounding). The
executor returns the readout logits `z = bf16(W bf16(h))` of each question's last token for its codes.

## Placement

One replica is one tensor-parallel copy and owns `cores_per_replica` logical cores: 4 at LNC=2 or 8 at LNC=1 is one
Trainium2 device. Each replica gets its own torch.distributed port and collectives root, one host BLAS/OpenMP
thread, and (by default) an equal share of the vCPUs of its NUMA node. Set `cores_per_replica` explicitly: the base
placement does not read the executor's default for a detected checkpoint.

| Host | Layout | `--python-config` |
|---|---|---|
| trn2.3xlarge | 1 x TP4 (LNC=2) | `{"backend":"neuron","model":"strands","lnc":2,"cores_per_replica":4}` |
| trn2.3xlarge | 1 x TP8 (LNC=1) | `{"backend":"neuron","model":"strands","lnc":1,"cores_per_replica":8}` |
| trn2.48xlarge | 16 x TP4 (LNC=2) | `{"backend":"neuron","model":"strands","lnc":2,"cores_per_replica":4}` |
| trn2.48xlarge | 8 x TP8 (LNC=2) | `{"backend":"neuron","model":"strands","lnc":2,"cores_per_replica":8}` |
| trn2.48xlarge | 16 x TP8 (LNC=1) | `{"backend":"neuron","model":"strands","lnc":1,"cores_per_replica":8}` |

A TP4 shard does not fit one LNC=1 core pair, so a trn2.3xlarge holds one replica.

## Cross-request packing

With strands-decider's packing on (the default: `STRANDS_NEURON_MAX_REQUESTS_PER_PASS=8`, `STRANDS_NEURON_PACK_MAX_TOKENS=4096`),
the requests of one router batch share device passes: the executor hands every request of the batch to the backend's
`forward_many`, which packs up to 8 requests, 4,096 tokens together, into each pass. A pass costs about the same whatever
its bucket holds, so short requests under load gain most. Set `"env": {"STRANDS_NEURON_MAX_REQUESTS_PER_PASS": "1"}` to
turn it off. Infinity calls each replica's executor from one thread, so the router's batch, not the backend's own request
queue, is what gets packed; `--max-batch-requests` bounds a batch (a batch longer than one pass runs several passes and
answers when all of them are done). `"log_every": N` logs requests per batch and per pass.

Packing pays off when requests queue: with closed-loop clients, one trn2 device gains from about 4 concurrent requests on.
For many replicas behind one router, raise the number of requests it admits at once: the HTTP layer reserves
`--payload-limit` bytes (default 8 MB) per in-flight request from `INFINITY_HTTP_INPUT_MAX_BYTES` (1 GiB), about 128
requests in flight, and answers 429 past that. `--payload-limit 1000000` (strands requests are a few KB) admits about 1,000.
`--max-batch-requests 8` (one packed pass's worth per batch) keeps batches short.

## Install

On the Neuron DLAMI (SDK 2.34) torch-neuronx virtual environment:

```bash
pip install "strands-decider @ git+https://github.com/jimburtoft/strands-decider@3197e67" "threadpoolctl>=3.6"
pip install --target ~/infinity-plugins --no-deps ./python ./python-neuron
export INFINITY_PYTHONPATH=~/infinity-plugins:$(python -c 'import site; print(site.getsitepackages()[0])')
```

## Serve

```bash
./target/release/infinity_v3 --model-id /models/<strands checkpoint> --decision-protocol strands \
  --backend python-backend --dtype bfloat16 \
  --python-config '{"backend":"neuron","model":"strands","lnc":2,"cores_per_replica":4,"vision":true,
                    "python":"'"$(which python)"'","warm_bodies":"/data/sample_requests.jsonl","warm_questions":[1,30],
                    "env":{"STRANDS_NEURON_MOE_ROUTED":"768","STRANDS_NEURON_BUCKETS":"fine"}}' \
  --max-batch-tokens 40960 --max-batch-expanded-tokens 2000000 --max-sequence-length 32768 \
  --max-decision-questions 256 --max-batch-requests 8 --payload-limit 1000000
```

Keep `TORCH_NEURONX_NEFF_CACHE_DIR` on persistent disk. The strands-decider backend compiles one graph per shape
bucket; a graph compiled (or first loaded) inside Infinity's per-batch inference deadline (60 s) retires the replica.
`warm_bodies` runs, at startup, every distinct shape of a sample of request bodies (use ones representative of
production, at the question counts you serve) so serving never compiles. Compile the grid once, before the
first start, with the same `--python-config` (the router bounds each replica's startup at one hour, and a large
`warm_bodies` set on an empty cache can take longer):

```bash
python -m infinity_v3_neuron.strands --model-id /models/<strands checkpoint> --python-config '<same JSON>'
```

Later starts, of any number of replicas, load from the cache.

Executor keys: see the module docstring of `infinity_v3_neuron/strands.py` (`python`, `port_base`, `comm_base`,
`warm`, `warm_bodies`, `warm_questions`, `env`, `cpusets`, `vision`). `vision: true` also tells the router to accept
image requests; without it the router answers 422 to requests with images.

## Tests

`python-neuron/tests/test_strands.py` (CPU, fake backend) and the router's ignored token-parity test:

```bash
STRANDS_CHECKPOINT_DIR=<dir with tokenizer.json, decision_config.json, readout.safetensors,
                        processor_config.json, golden_vectors.jsonl> \
  cargo test -p infinity_v3-router --no-default-features --features http --lib strands -- --include-ignored
```
