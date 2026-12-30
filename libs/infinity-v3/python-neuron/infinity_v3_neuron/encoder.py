"""Generic Hugging Face encoder executor for the Neuron plugin (embeddings and sequence classifiers).

Serves ``model_type`` ``embedding`` (route ``embed``) and ``classifier`` (route ``predict``) for encoder checkpoints
with a native transformers architecture (``AutoModel`` / ``AutoModelForSequenceClassification``). Registered as
``"encoder"`` and detected from ``config.json`` (``model_type`` in :data:`ENCODER_MODEL_TYPES`, no remote code, not a
Laya checkpoint).

    infinity_v3 --model-id BAAI/bge-small-en-v1.5 --backend python-backend \\
        --python-config '{"backend":"neuron","lnc":1}'

Sentence Transformers ``Dense`` heads listed in ``modules.json`` (Identity or Tanh activation) are applied after
pooling inside the compiled graph, as the LibTorch backend does; other module types are rejected at startup.

Neuron compiles one graph per input shape, so every batch runs on a static ``[batch bucket, sequence bucket]``
rectangle. Warmup compiles every bucket shape before serving: a cold neuronx-cc compile inside Infinity's 60 s
inference deadline would fail the replica pool.

Config keys (``--python-config``, all optional):
    seq_buckets      sequence-length buckets (default [64, 128, 256, 512], clipped to the input cap; the grid always
                     ends at the input cap rounded up to a multiple of 64, bounded by the position table)
    batch_buckets    batch-size buckets (default [1, 2, 4, 8, 16, 32])
    max_tokens       largest batch * sequence bucket compiled (default 16384)
    dtype            "float32" or "bfloat16" (default: Infinity's --dtype); float16 is rejected
    warmup           compile every shape at startup (default true)
    warmup_tokens    also compile the token-embedding variant (default false; it otherwise compiles on first use)
    allow_any_arch   accept a native transformers model_type outside the allowlist (default false)
    fused_attention  run self-attention through the fused NKI kernel (BERT / RoBERTa / XLM-RoBERTa / ModernBERT,
                     12 or 16 heads of 64 (or of 32 without RoPE), bfloat16, sequence buckets 128 / 256 / 384 / 512; other shapes keep the
                     transformers attention). Default true
    fused_layernorm  BERT / RoBERTa / XLM-RoBERTa post-LayerNorms (attention and MLP output) as one fused residual +
                     LayerNorm NKI kernel (fp32 statistics). Default true
    fused_block      BERT / RoBERTa / XLM-RoBERTa attention block (q / k / v projections + attention + output projection
                     + residual + LayerNorm) as one NKI kernel (head dim 64, hidden % 128 == 0, bfloat16, sequence
                     buckets 128 / 256 / 384 / 512; other shapes keep the per-op path). Where it runs it supersedes
                     fused_attention and the attention-output res_ln of that layer. Default true
    fused_mlp        BERT / RoBERTa / XLM-RoBERTa MLP (intermediate dense + GELU + output dense + residual + LayerNorm)
                     as one NKI kernel (exact or tanh GELU, hidden / intermediate % 128 == 0, bfloat16). Supersedes the
                     MLP-output res_ln of that layer. Default true
    fused_mb_block   ModernBERT attention half (pre-LayerNorm + Wqkv + RoPE + global / sliding-window attention + Wo +
                     residual) as one NKI kernel (fused_modernbert; head dim 64, bfloat16, sequence buckets 128 / 256 /
                     384 / 512). Supersedes fused_attention on the layers it runs. Default true
    fused_mb_mlp     ModernBERT MLP half (pre-LayerNorm + gated Wi + exact GELU + Wo + residual) as one NKI kernel
                     (bfloat16, rows % (128 * LNC) == 0). Default true
    compile          false: run eagerly on ``device`` (default "cpu"), for tests without a Neuron device

Set INFINITY_NEURON_TIMING=1 to print host / device time every 100 batches.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np

# Encoder model types served without extra configuration. Others with a native transformers implementation may
# work with "model": "encoder" and "allow_any_arch": true. Remote-code checkpoints (auto_map) are never loaded.
ENCODER_MODEL_TYPES = frozenset({"bert", "roberta", "xlm-roberta", "distilbert", "electra", "modernbert"})
# RoBERTa-family position ids start at pad_token_id + 1, which shortens the usable sequence length.
_POSITION_OFFSET_TYPES = frozenset({"roberta", "xlm-roberta", "camembert"})
DEFAULT_SEQ_BUCKETS = (64, 128, 256, 512)
DEFAULT_BATCH_BUCKETS = (1, 2, 4, 8, 16, 32)
DEFAULT_MAX_TOKENS = 16384
POOLINGS = ("cls", "mean", "last_token")
_TIMING = os.environ.get("INFINITY_NEURON_TIMING", "0") == "1"
# Per-architecture compiler flags (see EncoderExecutor.__init__).
_DEFAULT_CC_FLAGS = {"modernbert": "-O1"}


# ------------------------------------------------------------------------------------------------ detection
def read_config(model_path: str) -> dict:
    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError("config.json is not a JSON object")
    return config


def is_laya(model_path: str) -> bool:
    return os.path.exists(os.path.join(model_path, "rl_agent_config.json"))


def detect(model_path: str) -> bool:
    """True for a native-architecture encoder checkpoint in the allowlist (registry detection hook)."""
    try:
        config = read_config(model_path)
    except (OSError, ValueError):
        return False
    return (not is_laya(model_path) and config.get("model_type") in ENCODER_MODEL_TYPES
            and not config.get("auto_map"))


def check_architecture(config: dict, allow_any_arch: bool = False) -> str:
    """Validate that ``config`` describes a supported native encoder; returns its model_type."""
    model_type = config.get("model_type")
    if config.get("auto_map"):
        raise ValueError("the encoder executor does not load remote-code checkpoints (config.json has auto_map); "
                         "only native transformers architectures are supported")
    if model_type in ENCODER_MODEL_TYPES:
        return model_type
    if not allow_any_arch:
        raise ValueError("model_type %r is not in the encoder allowlist (%s); set --python-config "
                         "'{\"model\": \"encoder\", \"allow_any_arch\": true}' to try another native architecture"
                         % (model_type, ", ".join(sorted(ENCODER_MODEL_TYPES))))
    from transformers import CONFIG_MAPPING
    if model_type not in CONFIG_MAPPING:
        raise ValueError("model_type %r has no native transformers implementation" % model_type)
    return model_type


def usable_length(config: dict) -> int | None:
    """Longest sequence the position table supports (RoBERTa-family tables reserve pad_token_id + 1 slots)."""
    max_positions = config.get("max_position_embeddings")
    if not max_positions:
        return None
    offset = 0
    if config.get("model_type") in _POSITION_OFFSET_TYPES:
        pad = config.get("pad_token_id")
        offset = (1 if pad is None else int(pad)) + 1
    return int(max_positions) - offset


# ------------------------------------------------------------------------------------------------ buckets
def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def seq_buckets(max_input_length: int | None, usable: int | None,
                configured: Iterable[int] | None = None) -> list[int]:
    """Sequence buckets: ``configured`` (or the defaults) clipped to the input cap, then the cap itself rounded up to
    a multiple of 64 (bounded by ``usable``) when it exceeds the last bucket."""
    limits = [int(v) for v in (max_input_length, usable) if v]
    cap = min(limits) if limits else max(DEFAULT_SEQ_BUCKETS)
    chosen = {int(b) for b in (configured or DEFAULT_SEQ_BUCKETS) if 0 < int(b) <= cap}
    if not configured:  # long-context checkpoints: keep doubling past the defaults instead of one jump to the cap
        b = max(DEFAULT_SEQ_BUCKETS) * 2
        while b < cap:
            chosen.add(b)
            b *= 2
    buckets = sorted(chosen)
    top = _round_up(int(max_input_length), 64) if max_input_length else cap
    if usable:
        top = min(top, int(usable))
    if not buckets or top > buckets[-1]:
        buckets.append(top)
    return buckets


def batch_grid(seqs: Sequence[int], batch_buckets: Iterable[int] | None = None, max_tokens: int = DEFAULT_MAX_TOKENS,
               max_batch_requests: int | None = None) -> dict[int, list[int]]:
    """Batch buckets per sequence bucket: those with ``batch * seq <= max_tokens`` (at least the smallest one).
    Buckets above the first one that holds ``max_batch_requests`` are unreachable and dropped."""
    base = sorted({int(b) for b in (batch_buckets or DEFAULT_BATCH_BUCKETS) if int(b) > 0})
    if not base:
        raise ValueError("batch_buckets must contain a positive size")
    if max_batch_requests:
        cover = next((b for b in base if b >= int(max_batch_requests)), base[-1])
        base = [b for b in base if b <= cover]
    return {s: [b for b in base if b * s <= max_tokens] or base[:1] for s in seqs}


def smallest_at_least(buckets: Sequence[int], value: int) -> int | None:
    return next((b for b in buckets if b >= value), None)


def plan_chunks(lengths: Sequence[int], seqs: Sequence[int],
                grid: dict[int, list[int]]) -> list[tuple[list[int], int, int]]:
    """Split rows (``lengths`` in order) into static forwards. Returns ``[(row positions, seq bucket, batch bucket)]``.

    The batch takes the smallest sequence bucket that holds its longest row and is cut into chunks of the largest
    batch bucket compiled for it (rows ordered longest first, so short rows share chunks); each chunk then uses the
    smallest sequence bucket that holds its own rows and the smallest batch bucket that holds the chunk (the
    remainder is padded)."""
    if not lengths:
        return []
    longest = max(lengths)
    top = smallest_at_least(seqs, longest)
    if top is None:
        raise ValueError("sequence of %d tokens exceeds the largest sequence bucket %d" % (longest, seqs[-1]))
    step = grid[top][-1]
    order = sorted(range(len(lengths)), key=lambda r: (-lengths[r], r))
    chunks = []
    for start in range(0, len(order), step):
        rows = order[start:start + step]
        seq = smallest_at_least(seqs, max(lengths[r] for r in rows))
        batch = smallest_at_least(grid[seq], len(rows)) or grid[seq][-1]
        chunks.append((rows, seq, batch))
    return chunks


# ------------------------------------------------------------------------------------------------ pooling
def device_pool(torch: Any, hidden: Any, mask: Any, pooling: str) -> Any:
    """Pool float32 ``hidden`` [B, L, H] with ``mask`` [B, L] (runs inside the compiled graph)."""
    if pooling == "cls":
        return hidden[:, 0]
    weights = mask.to(hidden.dtype)
    if pooling == "mean":
        return (hidden * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp(min=1.0)
    if pooling == "last_token":
        # one-hot of the last real position instead of a gather: static and matmul-friendly on Neuron
        last = weights.sum(1, keepdim=True) - 1
        positions = torch.arange(hidden.shape[1], device=hidden.device, dtype=hidden.dtype).unsqueeze(0)
        return (hidden * (positions == last).to(hidden.dtype).unsqueeze(-1)).sum(1)
    raise ValueError("unsupported pooling %r" % pooling)


def host_pool(tokens: np.ndarray, length: int, pooling: str) -> np.ndarray:
    """Pool one sequence's float32 token rows [L, H] on the host; matches :func:`device_pool`."""
    if pooling == "cls":
        return tokens[0]
    if pooling == "mean":
        return tokens[:length].sum(0, dtype=np.float32) / np.float32(max(length, 1))
    if pooling == "last_token":
        return tokens[max(length, 1) - 1]
    raise ValueError("unsupported pooling %r" % pooling)


# ------------------------------------------------------------------------------------------------ Dense heads
_ST_MODULES = ("Transformer", "Pooling", "Normalize", "Dense")
_DENSE_ACTIVATIONS = ("torch.nn.modules.linear.Identity", "torch.nn.modules.activation.Tanh")


def dense_modules(model_path: str) -> list[dict]:
    """Sentence Transformers Dense modules of ``model_path`` in ``modules.json`` order: ``[{"path", "config"}]``.

    Mirrors the LibTorch backend: only Transformer / Pooling / Normalize / Dense modules are accepted, Dense paths
    must stay inside the model directory, and activations are Identity or Tanh."""
    modules_file = os.path.join(model_path, "modules.json")
    if not os.path.exists(modules_file):
        return []
    with open(modules_file, encoding="utf-8") as handle:
        modules = json.load(handle)
    if not isinstance(modules, list):
        raise ValueError("modules.json must contain an array")
    dense = []
    for module in modules:
        kind = str(module.get("type", "")) if isinstance(module, dict) else ""
        if not kind.startswith("sentence_transformers.") or kind.rsplit(".", 1)[-1] not in _ST_MODULES:
            raise ValueError("the Neuron encoder executor does not support Sentence Transformers module %r" % kind)
        if kind.rsplit(".", 1)[-1] != "Dense":
            continue
        rel = str(module.get("path") or "")
        parts = rel.replace("\\", "/").split("/")
        if not rel or os.path.isabs(rel) or any(part in ("", ".", "..") for part in parts):
            raise ValueError("Dense module path %r must stay inside the model directory" % rel)
        with open(os.path.join(model_path, rel, "config.json"), encoding="utf-8") as handle:
            config = json.load(handle)
        if not isinstance(config, dict) or not isinstance(config.get("bias", True), bool):
            raise ValueError("Dense module %s has an invalid config.json" % rel)
        activation = str(config.get("activation_function", _DENSE_ACTIVATIONS[0]))
        if activation not in _DENSE_ACTIVATIONS:
            raise ValueError("unsupported Sentence Transformers Dense activation %r in %s" % (activation, rel))
        dense.append({"path": rel, "config": config})
    return dense


def load_dense_chain(torch: Any, model_path: str, modules: list[dict], width: int, dtype: Any) -> list[tuple]:
    """``[(weight [out, in], bias or None, tanh)]`` for ``modules``, checking shapes against the pooled ``width``."""
    chain = []
    for module in modules:
        rel, config = module["path"], module["config"]
        directory = os.path.join(model_path, rel)
        if os.path.exists(os.path.join(directory, "model.safetensors")):
            from safetensors.torch import load_file
            state = load_file(os.path.join(directory, "model.safetensors"))
        else:
            state = torch.load(os.path.join(directory, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        n_in, n_out = int(config["in_features"]), int(config["out_features"])
        weight = state.get("linear.weight")
        if weight is None or tuple(weight.shape) != (n_out, n_in):
            raise ValueError("Dense module %s: linear.weight shape does not match its config" % rel)
        if n_in != width:
            raise ValueError("Dense module %s expects width %d, got %d" % (rel, n_in, width))
        bias = None
        if config.get("bias", True):
            bias = state.get("linear.bias")
            if bias is None or tuple(bias.shape) != (n_out,):
                raise ValueError("Dense module %s: linear.bias shape does not match its config" % rel)
            bias = bias.to(dtype)
        tanh = config.get("activation_function") == _DENSE_ACTIVATIONS[1]
        chain.append((weight.to(dtype), bias, tanh))
        width = n_out
    return chain


def apply_dense(torch: Any, pooled: Any, chain: Sequence[tuple]) -> Any:
    """Apply a Dense chain to float32 pooled rows [B, H]: round to the weight dtype, linear, optional tanh."""
    out = pooled
    for weight, bias, tanh in chain:
        out = torch.nn.functional.linear(out.to(weight.dtype), weight, bias)
        if tanh:
            out = torch.tanh(out)
    return out.float()


# ------------------------------------------------------------------------------------------------ executor
class EncoderExecutor:
    """Executor protocol (``submit`` / ``healthy`` / ``close``) for a Hugging Face encoder on one replica."""

    def __init__(self, model_path: str, model_type: str = "embedding", pooling: str = "cls", dtype: str = "float32",
                 serving_limits: dict | None = None, config: dict | None = None, placement: Any = None,
                 **_: Any) -> None:
        config = dict(config or {})
        self.closed = False
        self.placement = placement
        if model_type not in ("embedding", "classifier"):
            raise ValueError("the encoder executor serves model_type embedding or classifier; got %r" % model_type)
        self.model_type = model_type
        self.pooling = pooling if model_type == "embedding" else "cls"
        if model_type == "embedding" and pooling not in POOLINGS:
            raise ValueError("the encoder executor supports pooling %s; got %r (SPLADE is not supported)"
                             % ("/".join(POOLINGS), pooling))
        if is_laya(model_path):
            raise ValueError("%s is a Laya checkpoint; it needs the Laya executor" % model_path)
        hf_config = read_config(model_path)
        check_architecture(hf_config, bool(config.get("allow_any_arch", False)))
        dtype_name = str(config.get("dtype") or dtype or "float32")
        if dtype_name == "float16":
            raise ValueError("float16 is not supported by the Neuron encoder executor; use bfloat16 "
                             "(--dtype bfloat16 or --python-config '{\"dtype\": \"bfloat16\"}') or float32")
        if dtype_name not in ("float32", "bfloat16"):
            raise ValueError("unsupported dtype %r; use float32 or bfloat16" % dtype_name)

        os.environ.setdefault("USE_TF", "0")
        # Compiler flags for this replica's graphs. ModernBERT at the compiler's default -O2 returns wrong values for
        # some batch x sequence shapes (e.g. [16, 128], [32, 64]: CLS cosine 0.996-0.998 vs CPU fp32, also in fp32);
        # -O1 is exact on the same shapes, so it is the default for that architecture. Set "cc_flags" to override.
        cc_flags = config.get("cc_flags", _DEFAULT_CC_FLAGS.get(str(hf_config.get("model_type")), ""))
        if cc_flags:
            os.environ["NEURON_CC_FLAGS"] = (os.environ.get("NEURON_CC_FLAGS", "") + " " + str(cc_flags)).strip()
        import torch
        self.torch = torch
        self.compile = bool(config.get("compile", True))
        if self.compile:
            try:
                import torch_neuronx  # noqa: F401  (registers the "neuron" device and compile backend)
            except ImportError as error:
                raise RuntimeError("torch-neuronx is required for the Neuron encoder executor "
                                   "(set \"compile\": false to run eagerly on CPU)") from error
            self.device = "neuron"
        else:
            self.device = str(config.get("device", "cpu"))
        from transformers import AutoModel, AutoModelForSequenceClassification
        loader = AutoModelForSequenceClassification if model_type == "classifier" else AutoModel
        model = loader.from_pretrained(model_path, dtype=getattr(torch, dtype_name), attn_implementation="eager",
                                       trust_remote_code=False)
        self.model = model.eval().to(self.device)
        dense = dense_modules(model_path)
        if dense and model_type != "embedding":
            raise ValueError("Sentence Transformers Dense modules require an embedding model")
        hidden = int(model.config.hidden_size)
        self.dense = [(w.to(self.device), None if bias is None else bias.to(self.device), tanh) for w, bias, tanh in
                      load_dense_chain(torch, model_path, dense, hidden, getattr(torch, dtype_name))]
        if self.dense:
            print("infinity-v3-neuron encoder: Sentence Transformers Dense chain %s (%d -> %d)"
                  % ([m["path"] for m in dense], hidden, int(self.dense[-1][0].shape[0])), file=sys.stderr, flush=True)
        self.fused_attention: list[str] = []
        if self.compile and config.get("fused_attention", True):
            from .fused_attention import patch_model, patched_modules
            if patch_model(self.model, str(hf_config.get("model_type"))):
                self.fused_attention = patched_modules(self.model)
            print("infinity-v3-neuron encoder: fused attention on %d modules%s"
                  % (len(self.fused_attention), (" (%s ... %s)" % (self.fused_attention[0], self.fused_attention[-1]))
                     if self.fused_attention else " (no supported attention module; using transformers attention)"),
                  file=sys.stderr, flush=True)
        self.fused_layernorm = 0
        if self.compile and config.get("fused_layernorm", True):
            from .fused_layernorm import patch_layernorm
            self.fused_layernorm = patch_layernorm(self.model)
            print("infinity-v3-neuron encoder: fused residual + LayerNorm on %d modules" % self.fused_layernorm,
                  file=sys.stderr, flush=True)
        # applied after fused_attention / fused_layernorm: the block replaces the attention half (self-attention +
        # its output LayerNorm), the MLP patch replaces intermediate + output of each layer it supports
        self.fused_block = 0
        if self.compile and config.get("fused_block", True):
            from .fused_block import patch_block
            self.fused_block = patch_block(self.model)
            print("infinity-v3-neuron encoder: fused attention block on %d modules" % self.fused_block,
                  file=sys.stderr, flush=True)
        self.fused_mlp = 0
        if self.compile and config.get("fused_mlp", True):
            from .fused_mlp import patch_mlp
            self.fused_mlp = patch_mlp(self.model)
            print("infinity-v3-neuron encoder: fused MLP + residual + LayerNorm on %d layers" % self.fused_mlp,
                  file=sys.stderr, flush=True)
        # ModernBERT (pre-LN, no bias): attention half / MLP half of each encoder layer as one NKI kernel each;
        # where the block runs it supersedes fused_attention on that layer (its attn module is not called)
        self.fused_mb = (0, 0)
        if self.compile and (config.get("fused_mb_block", True) or config.get("fused_mb_mlp", True)):
            from .fused_modernbert import patch_modernbert
            self.fused_mb = patch_modernbert(self.model, block=bool(config.get("fused_mb_block", True)),
                                             mlp=bool(config.get("fused_mb_mlp", True)))
            print("infinity-v3-neuron encoder: fused ModernBERT block on %d layers, MLP on %d layers" % self.fused_mb,
                  file=sys.stderr, flush=True)
        mc = self.model.config
        self.width = int(mc.num_labels) if model_type == "classifier" else (
            int(self.dense[-1][0].shape[0]) if self.dense else int(mc.hidden_size))
        self.pad_id = int(mc.pad_token_id) if getattr(mc, "pad_token_id", None) is not None else 0
        self.warm_id = (self.pad_id + 1) % max(int(getattr(mc, "vocab_size", 0) or 0), self.pad_id + 2)
        # BERT-style token types only when the checkpoint has more than one (XLM-R has a single type)
        self.use_types = (int(getattr(mc, "type_vocab_size", 0) or 0) > 1
                          and "token_type_ids" in inspect.signature(self.model.forward).parameters)

        limits = serving_limits or {}
        self.seqs = seq_buckets(limits.get("max_input_length"), usable_length(hf_config), config.get("seq_buckets"))
        self.max_tokens = int(config.get("max_tokens", DEFAULT_MAX_TOKENS))
        self.grid = batch_grid(self.seqs, config.get("batch_buckets"), self.max_tokens,
                               limits.get("max_batch_requests"))
        self.shapes = [(s, b) for s in self.seqs for b in self.grid[s]]
        if self.compile:
            import torch._dynamo as dynamo
            # every shape of every variant is a separate entry of one compiled code object
            needed = 2 * len(self.shapes) + 16
            for key in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit",
                        "accumulated_recompile_limit"):
                if hasattr(dynamo.config, key):
                    setattr(dynamo.config, key, max(getattr(dynamo.config, key), needed))
        self._fns: dict[str, Any] = {}
        self._times = {"batches": 0, "forwards": 0, "host_s": 0.0, "device_s": 0.0}
        if config.get("warmup", True):
            variants = ["logits"] if model_type == "classifier" else (
                ["pooled", "tokens"] if config.get("warmup_tokens", False) else ["pooled"])
            self.warmup(variants)

    # --------------------------------------------------------------- forwards
    def _fn(self, variant: str) -> Any:
        fn = self._fns.get(variant)
        if fn is not None:
            return fn
        torch, model, pooling, dense = self.torch, self.model, self.pooling, self.dense

        def forward(input_ids, attention_mask, token_type_ids):
            kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids
            out = model(**kwargs)
            # casts and pooling stay inside the graph: one shape is one NEFF
            if variant == "logits":
                return out.logits.float()
            hidden = out.last_hidden_state.float()
            if variant == "tokens":
                return hidden
            pooled = device_pool(torch, hidden, attention_mask, pooling)
            return apply_dense(torch, pooled, dense) if dense else pooled

        fn = torch.compile(forward, backend="neuron", dynamic=False, fullgraph=True) if self.compile else forward
        self._fns[variant] = fn
        return fn

    def _forward(self, variant: str, ids: np.ndarray, mask: np.ndarray, types: np.ndarray) -> np.ndarray:
        torch, device = self.torch, self.device
        start = time.perf_counter()
        with torch.no_grad():
            out = self._fn(variant)(torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device),
                                    torch.from_numpy(types).to(device) if self.use_types else None)
            result = out.cpu().numpy()
        if _TIMING:
            self._times["device_s"] += time.perf_counter() - start
            self._times["forwards"] += 1
        return result

    def _rectangle(self, ids: np.ndarray, types: np.ndarray, lengths: np.ndarray, rows: Sequence[int], seq: int,
                   batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Static [batch, seq] inputs for ``rows``. Re-pads with the model's pad id (Infinity pads with 0, which is a
        real token for RoBERTa-family vocabularies). Padding rows attend to position 0 only (no empty softmax row)."""
        out_ids = np.full((batch, seq), self.pad_id, dtype=np.int64)
        out_mask = np.zeros((batch, seq), dtype=np.int64)
        out_types = np.zeros((batch, seq), dtype=np.int64)
        for j, r in enumerate(rows):
            n = int(lengths[r])
            out_ids[j, :n] = ids[r, :n]
            out_types[j, :n] = types[r, :n]
            out_mask[j, :n] = 1
        out_mask[len(rows):, 0] = 1
        return out_ids, out_mask, out_types

    def _run_rows(self, variant: str, payload: dict, rows: list[int]) -> dict[int, np.ndarray]:
        """Run ``rows`` of the payload through static-shape forwards; returns row -> output."""
        n, t = int(payload["batch_size"]), int(payload["seq_len"])
        ids = np.asarray(payload["input_ids"], dtype=np.int64).reshape(n, t)
        types = np.asarray(payload["token_type_ids"], dtype=np.int64).reshape(n, t)
        lengths = np.asarray(payload["lengths"], dtype=np.int64).reshape(n)
        results: dict[int, np.ndarray] = {}
        for positions, seq, batch in plan_chunks([int(lengths[r]) for r in rows], self.seqs, self.grid):
            chunk = [rows[p] for p in positions]
            out = self._forward(variant, *self._rectangle(ids, types, lengths, chunk, seq, batch))
            for j, r in enumerate(chunk):
                results[r] = out[j]
        return results

    def warmup(self, variants: Sequence[str]) -> None:
        """Compile and load every (batch, seq) shape of ``variants``."""
        begin = time.perf_counter()
        for variant in variants:
            for seq, batch in self.shapes:
                start = time.perf_counter()
                # a padded rectangle like a served one (values do not affect the compiled graph)
                ids = np.full((batch, seq), self.pad_id, dtype=np.int64)
                mask = np.ones((batch, seq), dtype=np.int64)
                mask[1:, seq // 2:] = 0
                ids[mask == 1] = self.warm_id
                self._forward(variant, ids, mask, np.zeros_like(ids))
                print("infinity-v3-neuron encoder: warmed %s [%d, %d] in %.1f s"
                      % (variant, batch, seq, time.perf_counter() - start), file=sys.stderr, flush=True)
        print("infinity-v3-neuron encoder: warmed %d shapes (%s) in %.1f s"
              % (len(self.shapes) * len(variants), ", ".join(variants), time.perf_counter() - begin),
              file=sys.stderr, flush=True)

    # --------------------------------------------------------------- routes
    def _embed(self, payload: dict) -> np.ndarray:
        lengths = np.asarray(payload["lengths"], dtype=np.int64).reshape(-1)
        pooled = [int(i) for i in np.asarray(payload["pooled_indices"]).reshape(-1)]
        raw = [int(i) for i in np.asarray(payload["raw_indices"]).reshape(-1)]
        if not pooled and not raw:
            return np.zeros((0, self.width), dtype=np.float32)
        rows = sorted(set(pooled) | set(raw))
        if raw and self.dense:
            raise ValueError("token embeddings are not available for a checkpoint with Sentence Transformers Dense "
                             "modules (pooled rows are projected to a different width)")
        if raw:  # token rows are needed: run the token variant and pool the pooled rows on the host
            tokens = self._run_rows("tokens", payload, rows)
            parts = [host_pool(tokens[i], int(lengths[i]), self.pooling)[None] for i in pooled]
            parts += [tokens[i][:int(lengths[i])] for i in raw]
        else:
            vectors = self._run_rows("pooled", payload, rows)
            parts = [vectors[i][None] for i in pooled]
        return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)

    def _predict(self, payload: dict) -> np.ndarray:
        n = int(payload["batch_size"])
        logits = self._run_rows("logits", payload, list(range(n)))
        if n == 0:
            return np.zeros((0, self.width), dtype=np.float32)
        return np.ascontiguousarray(np.stack([logits[i] for i in range(n)]), dtype=np.float32)

    def submit(self, route: str, response: Any, payload: dict) -> None:
        start = time.perf_counter()
        try:
            if self.closed:
                raise RuntimeError("executor is closed")
            if route == "embed" and self.model_type == "embedding":
                result = self._embed(payload)
            elif route == "predict" and self.model_type == "classifier":
                result = self._predict(payload)
            else:
                raise ValueError("the encoder executor (%s) does not serve route %r" % (self.model_type, route))
            response.set_result(result)
        except BaseException as error:  # noqa: BLE001 - delivered to the router
            response.set_exception(error)
        if _TIMING:
            self._report(time.perf_counter() - start)

    def _report(self, elapsed: float) -> None:
        times = self._times
        times["batches"] += 1
        times["host_s"] += elapsed
        if times["batches"] % 100 == 0:
            print("infinity-v3-neuron encoder timing: %d batches, %d forwards, submit %.3f s, device %.3f s"
                  % (times["batches"], times["forwards"], times["host_s"], times["device_s"]),
                  file=sys.stderr, flush=True)

    def healthy(self) -> bool:
        return not self.closed

    def close(self) -> None:
        self.closed = True
        self._fns.clear()
        self.model = None
