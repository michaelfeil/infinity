# Python backend

The `python-backend` backend lets an external Python package supply model execution
while Infinity continues to own the HTTP API, tokenization, batching, queues,
metrics, and result encoding. The backend is selected at runtime; no Rust code
changes are needed to add a new Python plugin.

## Build and selection

Build the router with the `python-backend` feature:

```bash
cargo build --release -p infinity_v3-router --no-default-features --features python-backend,http
```

Run with:

```bash
infinity_v3 \
  --model-id /models/all-MiniLM-L6-v2 \
  --backend python-backend \
  --python-config '{"backend":"my-backend","device":"auto"}'
```

`--python-config` is a JSON object. Repeat it per model when serving multiple
models:

```bash
--python-config '{"device":"cpu"}' \
--python-config '{"device":"gpu","backend":"other-backend"}'
```

Reserved keys:

- `backend`: entry-point name in `infinity_v3.backends` or a
  `module:attribute` factory. If omitted, the sole installed entry point is
  used.

All other keys are passed to the plugin as opaque configuration. `device` is a
common convention but is not interpreted by the frontend.

`INFINITY_PYTHON_CONFIG` is the environment equivalent of `--python-config`.
`INFINITY_PYTHONPATH` can add import paths for source checkouts.

The frontend pads each batch to its longest sequence. `input_ids`,
`attention_mask`, `token_type_ids`, and `position_ids` are flattened row-major
arrays that reshape to `[batch_size, seq_len]`. The mask is 1 for real tokens
and 0 for padding; `lengths` contains the unpadded length of each sequence.
Input arrays are numpy views over Rust-owned buffers; the payload keeps those
buffers alive while the request is queued. Treat the arrays as read-only.
The plugin owns model loading, device placement, and model-specific preprocessing.
The response is one contiguous `float32` numpy array.

## Python worker processes on Linux

The Linux router starts one fresh child per Python-backed model by default.
Each dedicated replica thread in the child receives batches over iceoryx2
and calls the Python executor on that same thread. The factory, health checks,
and close run with the same thread state. Infinity retains admission and
batching in the router.

A plugin can export a module-level `process_groups(config_json)` hook when it
needs a different process layout. Return `None` for the default or a nonempty
list with one entry per child. Each entry can supply an `env` mapping of string
environment overrides and an ordered `devices` list of local device IDs.
Omit `devices` to discover the group's devices using the existing
`capabilities` hook in the child. An explicit list is checked against the
child's reported device count, which defaults to one for plugins without a
`capabilities` hook. Put devices that share a runtime or physical
accelerator in the same group.

```python
def process_groups(config_json):
    return [
        {"env": {"MY_BACKEND_VISIBLE_DEVICES": "0"}, "devices": [0, 1]},
        {"env": {"MY_BACKEND_VISIBLE_DEVICES": "1"}, "devices": [0]},
    ]
```

The router imports the plugin to look up this hook. Keep the module import and
the hook free of accelerator initialization, and initialize the runtime in
`capabilities` or the factory inside the child. Environment overrides are applied
before exec. The existing router device selection indexes the concatenated
groups in order. The example maps global replicas 0 and 1 to child 0 and
global replica 2 to child 1.

Every executor factory receives `process_group_index` and `process_group_count`. The index is the zero-based
position in the model's ordered group list and the count is the full list
length, even when only selected devices are served. Every executor in a child
receives the same pair. The default single group receives `(0, 1)`.
The plugin protocol version remains 1. Factories with fixed signatures must add
both parameters or accept `**kwargs` to work with the updated router.
If a factory forwards its keywords to a fixed-signature constructor, consume the
placement fields before forwarding.

The router and worker block on iceoryx2 event notifications. Inference
uses bounded binary frames with contiguous token and float arrays written
directly into shared-memory loans. The child reads aligned input arrays
from the loan and widens or pads directly into the executor's owned buffers.
The router reserves host result memory before copying response rows out of the
loan. Startup metadata and typed errors use MessagePack. Request frames are
limited to 64 MiB and response frames to 256 MiB. The response cap accommodates
16,384 tokens at width 3,072 in float32 plus framing. An over-limit batch
returns HTTP 429 and the replica remains available.

iceoryx2 grows each replica's shared-memory segments on demand. The single
response buffer can round up to 512 MiB with headers and power-of-two sizing.
For deployments where both request and response frames can approach their
limits, budget 2 GiB of `/dev/shm` per active replica to cover concurrent
request storage, segment growth, and IPC metadata. Add space for other
shared-memory users in the same container.

Inference RPCs have a one-minute deadline. Startup and warmup RPCs keep their
one-hour deadline. If a child exits or times out during inference, the router
reaps it and retires its replicas. Surviving children continue serving.
Shutdown wakes pending IPC calls. Other operating systems use the in-process
Python backend.

## Plugin contract

Install the `infinity-v3-python` package. It provides the protocol constants and
the discovery helpers:

```bash
pip install libs/infinity-v3/python
```

For source checkouts, `INFINITY_PYTHONPATH=libs/infinity-v3/python` is enough
while developing the plugin.

An entry point points at a factory:

```toml
[project.entry-points."infinity_v3.backends"]
my-backend = "my_backend.plugin:create_executor"
```

The module must export `PROTOCOL_VERSION` matching `infinity_v3_python`:

```python
from infinity_v3_python.api import PROTOCOL_VERSION

def create_executor(**config):
    return MyExecutor(config)
```

The factory receives:

- `model_path`: local model directory
- `dtype`: selected dtype string
- `model_type`: `embedding`, `classifier`, or `decision`
- `pooling`: `cls`, `mean`, `last_token`, or `splade`
- `device_id`: replica/device ordinal
- `process_group_index`: zero-based process group position for this model
- `process_group_count`: total number of process groups for this model
- `config_json`: the `--python-config` JSON string
- `serving_limits`: resolved `max_input_length` (effective sequence length),
  `max_batch_tokens`, and `max_batch_requests` (`None` when uncapped)

`serving_limits` is always supplied as a mapping before warmup. Factories must accept
that keyword or `**config`. The same shared limits are available to native
backends; they describe existing frontend bounds.

The returned executor must implement:

```python
class MyExecutor:
    def submit(self, route, response, payload): ...
    def healthy(self) -> bool: ...
    def close(self) -> None: ...
```

`route` is `embed`, `predict`, or `decide` (decision models only; see
[Typed decisions](#typed-decisions)). `payload` is a dictionary of numpy arrays and
integers:

```text
batch_size, seq_len, input_ids, attention_mask,
token_type_ids, position_ids, lengths,
pooled_indices, raw_indices
```

`response.set_result(array)` completes the Rust future. The array must be
`float32`, C-contiguous, and shaped `[rows, width]` with `width > 0`:

- `embed`: one row per pooled index, followed by the real token rows for each
  raw index in request order.
- `predict`: one row per sequence.
- `decide`: one row per sequence; see below.

`set_result` snapshots the values into Rust-owned memory before returning, so
plugins can then reuse their output buffers. The snapshot is admitted against
the host result memory budget before allocation. Invalid or over-budget outputs
raise an exception without completing the response; the executor must deliver
that error with `set_exception`.

`response.set_exception(error)` completes the request with an error. Both
completion methods release the in-flight permit even if the plugin retains the
response object. Core wraps the plugin in `ThreadedExecutor`, so `submit`
runs on its persistent Python pool thread; plugins may execute synchronously
there or retain the envelope for deferred completion. Plugins that manage their
own asynchronous work must drain it in `close` and release model resources.

### Typed decisions

With `model_type == "decision"`, the router prepares the protocol-specific
`DecisionInput` of each sequence and the backend calls route `decide`. The
plugin owns the model and its decision head. The payload has every key above
(`pooled_indices` and `raw_indices` are empty) plus the keys below. All arrays
are one-dimensional `int64`.

The encoding is flat and tagged by kind, so one batch may mix kinds. A plugin
should reject kinds it does not serve with `set_exception`. `rows` is
`batch_size`. Offset arrays use CSR layout: row `i` owns
`values[offsets[i]:offsets[i + 1]]`.

| Key | Shape | Meaning |
|---|---|---|
| `kinds` | `[rows]` | Kind code per sequence (table below) |
| `question_types` | `[rows]` | Laya question type; 0 for other kinds |
| `prefix_lengths` | `[rows]` | BlockOptionTokens prefix length in tokens; 0 for other kinds |
| `groups` | `[rows]` | BlockOptionTokens prefix-sharing group; -1 when absent |
| `marker_offsets`, `markers` | `[rows + 1]`, ragged | Sequence-relative marker positions (Laya, InlineOptions) |
| `token_offsets`, `token_ids` | `[rows + 1]`, ragged | Option token or readout-row IDs (OptionTokens, BlockOptionTokens); per-marker option counts (InlineOptions) |
| `field_offsets` | `[rows + 1]` | Clef: row `i` owns fields `field_offsets[i]..field_offsets[i + 1]` |
| `field_kinds` | `[fields]` | Clef field kind |
| `field_question_spans` | `[2 * fields]` | Clef question span `[start, end)` per field |
| `option_offsets` | `[fields + 1]` | Clef: field `f` owns options `option_offsets[f]..option_offsets[f + 1]` |
| `option_spans` | `[2 * options]` | Clef option span `[start, end)` per option |
| `output_counts` | `[rows]` | Number of values row `i` must return (rule below) |
| `packed_input_ids`, `packed_token_type_ids`, `packed_position_ids` | `[total_tokens]` | Unpadded tokens of all sequences, concatenated |
| `cumulative_seq_lengths` | `[rows + 1]` | Sequence `i` is `packed_*[cumulative_seq_lengths[i]:cumulative_seq_lengths[i + 1]]` |

Images prepared by the router (for example a decision protocol's image
processor) are sent with every kind. The keys are empty for text-only batches;
audio is refused.

| Key | Shape | Meaning |
|---|---|---|
| `image_refs` | `[3 * refs]` | `(sequence, first placeholder token, image)` per image use, in sequence order |
| `image_grids` | `[3 * images]` | `grid_thw` of each distinct image |
| `image_merge_sizes`, `image_patch_dims` | `[images]` | Patch merge size and values per patch |
| `image_pixel_offsets` | `[images + 1]` | Image `j` owns `image_pixels[image_pixel_offsets[j]:image_pixel_offsets[j + 1]]` |
| `image_pixels` | `[values]`, float32 | The router's prepared patches of each distinct image, once per batch |

Group IDs are renumbered per batch from 0 in order of first appearance.
Rows with the same group may share a prefix; rows without a group may share
a prefix whenever the prefix tokens are equal. Marker and span positions are
token offsets within the sequence. The packed arrays let plugins with long
shared prefixes avoid the padded `[batch_size, seq_len]` rectangle.

| Code | Kind | Values per row (`output_counts`) |
|---|---|---|
| 0 | Laya | one per marker |
| 1 | OptionTokens | one per token ID |
| 2 | Clef | one per option, all fields in field order then option order |
| 3 | Warmup | 1 (placeholder; ignored) |
| 4 | BlockOptionTokens | one per token ID |
| 5 | InlineOptions | sum of the option counts, in marker order |

Kind codes and counts match the LibTorch decision heads. Warmup rows come from
startup and health probes, carry no metadata, and need only be cheap. Any
value is accepted for their placeholder.

The result is `float32` `[rows, width]` with `width > max(output_counts)`. Row
`i` holds its `output_counts[i]` values in columns `0..output_counts[i]`, then
any padding, then the action probability in the last column. Heads without an
action classifier return 1. Values are what the router's decision protocol
expects, usually unnormalized option logits. A row count or width that does
not fit fails that batch with an inference error; the replica stays available.

### Optional replica capability discovery

The selected plugin module may export a `capabilities(config_json)` hook returning
exactly `visible_device_count` and `supports_replication`:

```python
def capabilities(config_json):
    return {"visible_device_count": 4, "supports_replication": True}
```

The hook receives the same `config_json` as the factory and runs synchronously
before replica placement and model startup. It may run more than once, so keep
it cheap and side-effect free. The count must be a positive integer and the
flag must be a boolean; invalid values fail startup clearly.

Protocol-1 plugins without the hook keep the single-device defaults
(`1`, `False`). Existing `--device-id` and `--backend-device-ids` selection
then applies per replica: `auto` expands only when replication is supported,
explicit ordinals must be visible, and each replica receives its own
`device_id`. `BackendPool` schedules batches across replicas.

## Lifecycle and threading

- Capability discovery is synchronous. Each factory runs on its replica's
  persistent Python executor thread, also used for inference, health, and cleanup.
  Rust waits on a startup envelope with the GIL released; startup errors surface
  directly. Replicas can initialize concurrently, and the server waits for all
  factories and warmups before serving. Factory arguments, including
  `serving_limits`, are unchanged. Factories remain synchronous Python functions;
  pure Python initialization still shares the GIL.
- `infinity_v3_python.threaded.ThreadedExecutor` wraps the plugin with one
  persistent `ThreadPoolExecutor(max_workers=1)` per backend replica. It owns
  the plugin's single execution thread.
- `submit` schedules plugin work on that pool and returns immediately, so the
  Rust backend worker does not block on a forward pass. Plugin exceptions are
  caught on the pool thread and complete the Rust response envelope through
  `set_exception`. Legacy plugins that internally defer completion remain valid.
- `ThreadedExecutor` uses one state lock and a busy flag to enforce single-flight:
  a second submission raises a clear busy/overload error instead of waiting.
  The busy flag spans the whole response envelope, including legacy plugins that
  complete later, and is released once after successful completion, exception
  delivery, or scheduling failure. The Rust bridge also admits one in-flight
  envelope per replica, while deferred responses retain the replica lease until
  completion. This is invariant defense, not a second pending queue.
  `healthy` is serialized through the same pool. `close` is the final pool task,
  after accepted work, so cleanup uses the execution thread. Cleanup failures
  are reported; repeated calls to `close` are safe.
- One shared frontend queue and scheduler per model hands batches to exclusive
  `BackendPool` replica leases; there is no separate frontend per device.
  Distinct replicas have distinct Python pool threads. Python bytecode still
  serializes under one interpreter GIL, while waits and native operations may
  release it.

## Buffer ownership

- **Rust to Python:** input arrays are borrowed numpy views over the Rust
  `PaddedInputs` buffers. A Python owner object keeps the `Arc` alive while the
  executor queue holds the payload.
- **Python to Rust:** `set_result` validates the array and copies its values into
  one Rust-owned snapshot. Making a numpy view read-only cannot prevent writes
  through its base array, so Python-owned output memory is never shared with
  Rust readers after completion.
- Embedding rows share the immutable Rust snapshot through `SharedF32` and
  `bytes::Bytes`; packing and response encoding do not copy individual rows.
- Classifier predictions own `Vec<f32>` values. Their row copies reserve space
  before allocation, including the overlap with the snapshot.
- Post-processing that mutates shared embeddings, such as normalization,
  reserves and retains the additional memory before copying. Dimension
  truncation only narrows the view.
- Zero-copy inputs apply only in-process. A separate Python worker process needs
  shared memory or another IPC mechanism.

## Testing

The OSS package includes a deterministic CPU executor:

```bash
--backend python-backend \
--python-config '{"backend":"infinity_v3_python.testing:create_executor"}'
```

Use it for HTTP, batching, envelope, and lifecycle tests. For `decide` it
returns value `j` for option `j` and action probability 1. Set
`INFINITY_PYTHONPATH` when running from a source checkout; installed packages
need no path override.
