"""laya on AWS Trainium2 (PyTorch Native, torch.compile(backend="neuron")).

    from laya_neuron import NeuronAgent
    agent = NeuronAgent("path/to/laya")             # root (English) checkpoint dir, or .../multilingual
    agent.warmup()                                  # compile + load every bucket (first call per bucket compiles)
    result = agent.predict(state, questions)        # same answer dict as laya.Agent.predict

Runs on one NeuronCore (LNC=2 by default). For full-device throughput run one process per core
(`NEURON_RT_VISIBLE_CORES`).
Config: static buckets, fp32-erf GELU, per-layer compile, head row selection.
Attention: compiled explicit fp32 softmax for L < 1024; nkilib attention_cte (bounds) for global + head layers and
a fused NKI banded-attention kernel for the sliding layers at L >= 1024 (swa_kernel=False: 128-tile band in PyTorch).
precision="bf16_resid32" (default): bf16 weights and matmul inputs, fp32 residual stream / LayerNorm / GeGLU product.
It passes the accuracy gate at every length 128-8192 in both LNC modes, at 0-3.5 % below plain bf16.
"bf16" and "fp32_matmult" remain available.
max_len: override the checkpoint's max_len (the encoder supports up to 8192).
"""
import os

import torch

from .model import LayerwiseForward, NeuronDecisionForward
from .runtime import BucketedRunner

__all__ = ["NeuronAgent"]

_ROW_CAP = {"2": {128: 64, 256: 32, 512: 16, 1024: 8, 2048: 4, 4096: 4, 8192: 4},
            "1": {128: 64, 256: 32, 512: 8, 1024: 8, 2048: 4, 4096: 1, 8192: 1}}  # measured throughput peaks


class NeuronAgent:
    def __init__(self, path, l_buckets=None, n_buckets=(1, 2, 4, 8, 16, 32, 64), k_buckets=(16, 128),
                 window_min_len=1024, nki_min_len=1024, device="neuron", precision="bf16_resid32", max_len=None,
                 swa_kernel=True):
        os.environ.setdefault("USE_TF", "0")
        lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")
        if precision == "auto":
            precision = "bf16_resid32"
        if precision == "fp32_matmult":
            flags = os.environ.get("NEURON_CC_FLAGS", "")
            if "--auto-cast" not in flags:  # must be set before the first compile
                os.environ["NEURON_CC_FLAGS"] = (flags + " --auto-cast=matmult").strip()
        elif precision not in ("bf16", "bf16_resid32"):
            raise ValueError("precision must be bf16_resid32, bf16 or fp32_matmult")
        self.precision = precision
        import laya
        import torch._dynamo as dyn
        import torch_neuronx  # noqa: F401  registers the neuron device / backend
        dyn.config.cache_size_limit = max(dyn.config.cache_size_limit, 256)
        if hasattr(dyn.config, "recompile_limit"):
            dyn.config.recompile_limit = max(dyn.config.recompile_limit, 256)
        if hasattr(dyn.config, "accumulated_cache_size_limit"):
            dyn.config.accumulated_cache_size_limit = max(dyn.config.accumulated_cache_size_limit, 4096)
        self.agent = laya.load(path, device="cpu", vegaml=False)
        if max_len:
            self.agent.cfg["max_len"] = int(max_len)
        max_len = int(self.agent.cfg.get("max_len", 512))
        if l_buckets is None:
            l_buckets = tuple(b for b in (128, 256, 512, 1024, 2048, 4096, 8192) if b <= max(max_len, 128))
        model = self.agent.model.eval()
        if precision in ("bf16", "bf16_resid32"):
            model = model.to(torch.bfloat16)
        attn = "nki" if max(l_buckets) >= nki_min_len else "explicit"
        fwd = NeuronDecisionForward(model, attn=attn, gelu_impl="erf_fp32", nki_min_len=nki_min_len).eval().to(device)
        compile_fn = lambda f: torch.compile(f, backend="neuron", dynamic=False, fullgraph=True)  # noqa: E731
        self.forward = LayerwiseForward(fwd, compile_fn, window_min_len=window_min_len, head_select=True,
                                        swa_kernel=swa_kernel and max(l_buckets) >= window_min_len)
        self.forward.resid_fp32 = precision == "bf16_resid32"
        self.runner = BucketedRunner(self.agent, self.forward, device=device, l_buckets=l_buckets,
                                     n_buckets=n_buckets, k_buckets=k_buckets, row_cap=_ROW_CAP.get(lnc, _ROW_CAP["2"]))

    @torch.no_grad()
    def predict(self, state, questions):
        return self.runner.predict(state, questions)

    def system_one(self, state, questions):
        return self.predict(state, questions)

    @torch.no_grad()
    def warmup(self, l_buckets=None, n_buckets=None, k_buckets=None):
        """Run one synthetic forward per bucket so every NEFF is compiled / loaded before serving."""
        from .runtime import pad_to_bucket
        r = self.runner
        for L in l_buckets or r.Lb:
            for n in n_buckets or r.Nb:
                if n > r.row_cap.get(L, n):
                    continue
                for K in k_buckets or r.Kb:
                    b = {"input_ids": torch.full((1, L), r.pad_id, dtype=torch.long),
                         "attention_mask": torch.ones((1, L), dtype=torch.long),
                         "marker_pos": torch.arange(1, 3)[None], "marker_mask": torch.ones((1, 2), dtype=torch.bool),
                         "qtype": torch.zeros((1,), dtype=torch.long)}
                    args, _, _ = pad_to_bucket(b, r.pad_id, L, n, K)
                    self.forward(*[a.to(r.device) for a in args])[0].cpu()
