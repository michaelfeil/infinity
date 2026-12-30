"""Static-shape forward for a laya DecisionModel (ModernBERT encoder + typed decision head).

Re-expresses `laya.common.DecisionModel.forward` with explicit attention so it compiles under
`torch.compile(backend="neuron")`: no HF mask factories, no MHA fast path, no data-dependent
control flow. Uses the loaded laya modules' parameters by reference (no state-dict remap).

Implementation switches (Native lever checklist):
  attn: "sdpa"      F.scaled_dot_product_attention with a bool mask (HF sdpa path equivalent)
        "explicit"  fp32 scores + additive mask + fp32 softmax (compiler-lowered)
  gelu: "stock"     F.gelu (exact erf)
        "erf_fp32"  x*0.5*(1+erf(x/sqrt(2))) evaluated in fp32 (one Scalar GELU instruction on 2.14.3)
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -30000.0  # additive mask value; finite so a fully masked row cannot become NaN


def gelu(x, impl):
    if impl == "stock":
        return F.gelu(x)
    if impl == "erf_fp32":
        xf = x.float()
        return (xf * 0.5 * (1.0 + torch.erf(xf * 0.7071067811865476))).to(x.dtype)
    raise ValueError(impl)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def attention(q, k, v, keep, impl, scale):
    """q,k,v [n,H,L,D]; keep: bool, broadcastable to [n,H,L,L] (True = attend)."""
    if impl == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=0.0, scale=scale)
    if impl == "explicit":
        s = torch.matmul(q, k.transpose(-1, -2)).float() * scale
        s = s.masked_fill(~keep, NEG)
        p = torch.softmax(s, dim=-1).to(v.dtype)
        return torch.matmul(p, v)
    if impl == "explicit_addbias":
        # same numerics as "explicit" (scale applied in fp32 after QK^T); keep is an additive fp32 bias (0 / NEG),
        # built once per forward in _pre instead of a select over [n,H,L,L] in every layer
        s = torch.matmul(q, k.transpose(-1, -2)).float() * scale + keep
        return torch.matmul(torch.softmax(s, dim=-1).to(v.dtype), v)
    if impl == "explicit_bias":
        # scale folded into q; keep given as an additive bias (0 / NEG) in fp32; one fused softmax pass
        s = torch.matmul(q * scale, k.transpose(-1, -2)).float() + keep
        return torch.matmul(torch.softmax(s, dim=-1).to(v.dtype), v)
    raise ValueError(impl)


TILE_BLOCK = int(os.environ.get("LAYA_TILE_BLOCK", "128"))


def window_attention_tiles(q, k, v, valid, radius, impl, scale, block=None):
    """Band attention via 128-row query tiles x 3 key tiles (prev, self, next) built with reshape/cat only (no
    gather): each query tile sees keys [t*128-128, t*128+256), which covers |i-j| <= radius for radius <= 128.
    Exact: the band mask is applied inside the 384-wide window. block=64 (needs radius <= 64) halves the window
    (64 + 2*64 = 192 keys) using 3 neighbour tiles of 64."""
    block = block or TILE_BLOCK
    assert radius <= block, (radius, block)
    n, H, L, D = q.shape
    nb = L // block
    z = torch.zeros_like(k[:, :, :block])
    kt = torch.cat([z, k, z], 2).view(n, H, nb + 2, block, D)
    vt = torch.cat([z, v, z], 2).view(n, H, nb + 2, block, D)
    kw = torch.cat([kt[:, :, :-2], kt[:, :, 1:-1], kt[:, :, 2:]], 3)  # [n,H,nb,3*block,D]
    vw = torch.cat([vt[:, :, :-2], vt[:, :, 1:-1], vt[:, :, 2:]], 3)
    zv = torch.zeros_like(valid[:, :block])
    vv = torch.cat([zv, valid, zv], 1).view(n, nb + 2, block)
    vwm = torch.cat([vv[:, :-2], vv[:, 1:-1], vv[:, 2:]], 2)  # [n,nb,3*block]
    off = torch.arange(3 * block, device=q.device)[None, :] - (torch.arange(block, device=q.device)[:, None] + block)
    if valid.dtype == torch.bool:  # padded rows: key validity only
        keep = (off.abs() <= radius)[None, None, None] & vwm[:, None, :, None, :]
    else:  # packed rows: valid is the segment id (0 = pad); keys must be in the query's segment
        segq = valid.view(n, nb, block)
        keep = ((off.abs() <= radius)[None, None, None]
                & (vwm[:, None, :, None, :] == segq[:, None, :, :, None]) & (vwm[:, None, :, None, :] > 0))
    qb = q.view(n, H, nb, block, D)
    s = torch.matmul(qb, kw.transpose(-1, -2)).float() * scale
    s = s.masked_fill(~keep, NEG)
    p = torch.softmax(s, dim=-1).to(v.dtype)
    return torch.matmul(p, vw).view(n, H, L, D)


def window_attention(q, k, v, valid, radius, impl, scale, block=64):
    """Exact |i-j| <= radius band attention with key padding, computed per query block against only the keys that
    block can see (block + 2*radius columns). q,k,v [n,H,L,D]; valid [n,L] bool. Same math as the dense band mask."""
    n, H, L, D = q.shape
    nb = L // block
    W = block + 2 * radius
    kp = F.pad(k, (0, 0, radius, radius))
    vp = F.pad(v, (0, 0, radius, radius))
    vm = F.pad(valid, (radius, radius), value=False)
    idx = (torch.arange(nb, device=q.device)[:, None] * block + torch.arange(W, device=q.device)[None, :])  # [nb,W]
    kb = kp[:, :, idx]  # [n,H,nb,W,D]
    vb = vp[:, :, idx]
    qb = q.view(n, H, nb, block, D)
    off = torch.arange(W, device=q.device)[None, :] - (torch.arange(block, device=q.device)[:, None] + radius)
    keep = (off.abs() <= radius)[None, None, None] & vm[:, idx][:, None, :, None, :]  # [n,1,nb,block,W]
    if impl == "explicit_bias":
        s = torch.matmul(qb * scale, kb.transpose(-1, -2)).float()
        s = s + torch.where(keep, 0.0, NEG)
    else:
        s = torch.matmul(qb, kb.transpose(-1, -2)).float() * scale
        s = s.masked_fill(~keep, NEG)
    p = torch.softmax(s, dim=-1).to(v.dtype)
    return torch.matmul(p, vb).view(n, H, L, D)


class NeuronDecisionForward(nn.Module):
    def __init__(self, model, attn="explicit", head_attn=None, gelu_impl="stock", nki_min_len=0):
        super().__init__()
        self.m = model
        enc = model.encoder
        cfg = enc.config
        self.attn_impl = attn
        self.head_attn_impl = head_attn or attn
        self.gelu_impl = gelu_impl
        self.nki_min_len = nki_min_len  # attn="nki" falls back to "explicit" for buckets with L < nki_min_len
        self.H = cfg.num_attention_heads
        self.D = cfg.hidden_size // cfg.num_attention_heads
        self.radius = int(cfg.sliding_window)  # = local_attention // 2; HF band is |i-j| <= radius
        self.layer_types = list(cfg.layer_types)
        self.types = sorted(set(self.layer_types))
        # load-time config assert (silent-config-drops.md)
        assert cfg._attn_implementation == "sdpa", cfg._attn_implementation
        assert cfg.hidden_activation == "gelu", cfg.hidden_activation
        assert len(enc.layers) == cfg.num_hidden_layers == len(self.layer_types)
        assert cfg.local_attention == 2 * self.radius
        # RoPE frequencies are kept in fp32 here: model.to(bf16) also casts HF's inv_freq buffers to bf16,
        # which would silently coarsen the rotary angles. Check the buffer at its own precision.
        self.inv_freq = {}
        for t in self.types:
            assert cfg.rope_parameters[t]["rope_type"] == "default", cfg.rope_parameters[t]
            theta = float(cfg.rope_parameters[t]["rope_theta"])
            inv = getattr(enc.rotary_emb, f"{t}_inv_freq")
            ref = 1.0 / (theta ** (torch.arange(0, self.D, 2, dtype=torch.float) / self.D))
            tol = 1e-6 if inv.dtype == torch.float32 else 1e-2
            assert torch.allclose(inv.float().cpu(), ref, rtol=tol), (t, theta)
            self.register_buffer(f"rope_inv_{t}", ref, persistent=False)
        for layer, t in zip(enc.layers, self.layer_types):
            assert layer.attention_type == t
        for layer in model.head.layers:
            assert layer.norm_first and layer.activation is F.relu, "head layer must be pre-LN ReLU"
            assert layer.self_attn.batch_first and layer.self_attn.in_proj_weight is not None
        assert isinstance(model.scorer[2], nn.GELU) and model.scorer[2].approximate == "none"
        assert isinstance(model.act_head[1], nn.GELU) and model.act_head[1].approximate == "none"
        self.head_H = model.head.layers[0].self_attn.num_heads

    # ------------------------------------------------------------------ encoder
    rope_fp32 = os.environ.get("LAYA_ROPE_FP32", "0") == "1"  # diagnostic: fp32 RoPE tables

    def _rope(self, L, device, dtype):
        pos = torch.arange(L, device=device, dtype=torch.float32)
        out = {}
        for t in self.types:
            inv = getattr(self, f"rope_inv_{t}").to(device=device, dtype=torch.float32)
            f = pos[:, None] * inv[None, :]
            emb = torch.cat((f, f), dim=-1)
            if self.rope_fp32:
                out[t] = (emb.cos(), emb.sin())
            else:
                # HF casts cos/sin to the activation dtype, then rotates in fp32
                out[t] = (emb.cos().to(dtype).float(), emb.sin().to(dtype).float())
        return out

    def _rope_pos(self, pos_ids, dtype):
        """RoPE tables for arbitrary per-token positions pos_ids [n,L] -> {type: (cos, sin)} each [n,1,L,D]."""
        out = {}
        for t in self.types:
            inv = getattr(self, f"rope_inv_{t}").to(device=pos_ids.device, dtype=torch.float32)
            fr = pos_ids.float()[:, :, None] * inv[None, None, :]
            emb = torch.cat((fr, fr), dim=-1)[:, None]
            if self.rope_fp32:
                out[t] = (emb.cos(), emb.sin())
            else:
                out[t] = (emb.cos().to(dtype).float(), emb.sin().to(dtype).float())
        return out

    def encoder(self, input_ids, attention_mask):
        enc = self.m.encoder
        n, L = input_ids.shape
        h = enc.embeddings.norm(enc.embeddings.tok_embeddings(input_ids))
        dtype = h.dtype
        valid = attention_mask.bool()
        key_keep = valid[:, None, None, :]  # [n,1,1,L]
        pos = torch.arange(L, device=input_ids.device)
        band = (pos[:, None] - pos[None, :]).abs() <= self.radius  # [L,L]
        keep = {"full_attention": key_keep, "sliding_attention": key_keep & band[None, None]}
        use_nki = self.attn_impl == "nki" and L >= self.nki_min_len
        impl = self.attn_impl if self.attn_impl != "nki" or use_nki else "explicit"
        if use_nki:
            from .nki_attn import bounds
            self._bounds = bounds(attention_mask, self.radius, self.H)
        rope = self._rope(L, input_ids.device, dtype)
        scale = self.D ** -0.5
        for layer, t in zip(enc.layers, self.layer_types):
            a = layer.attn
            x = layer.attn_norm(h)
            qkv = a.Wqkv(x).view(n, L, 3, self.H, self.D)
            q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
            cos, sin = rope[t]
            qf, kf = q.float(), k.float()
            q = (qf * cos + rotate_half(qf) * sin).to(dtype)
            k = (kf * cos + rotate_half(kf) * sin).to(dtype)
            if use_nki:
                from .nki_attn import attention_bounds
                o = attention_bounds(q, k, v, self._bounds[t], scale)
            else:
                o = attention(q, k, v, keep[t], impl, scale)
            h = h + a.Wo(o.transpose(1, 2).reshape(n, L, -1))
            mlp = layer.mlp
            y = mlp.Wi(layer.mlp_norm(h))
            inp, gate = y.chunk(2, dim=-1)
            h = h + mlp.Wo(gelu(inp, self.gelu_impl) * gate)
        return enc.final_norm(h)

    # ------------------------------------------------------------------ head
    def head(self, h, attention_mask):
        n, L, d = h.shape
        Hh = self.head_H
        Dh = d // Hh
        keep = attention_mask.bool()[:, None, None, :]
        for layer in self.m.head.layers:
            sa = layer.self_attn
            x = layer.norm1(h)
            qkv = F.linear(x, sa.in_proj_weight, sa.in_proj_bias).view(n, L, 3, Hh, Dh)
            q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
            if self.head_attn_impl == "nki" and L >= self.nki_min_len:
                from .nki_attn import attention_bounds, bounds
                b = bounds(attention_mask, 0, Hh)["full_attention"]
                o = attention_bounds(q, k, v, b, Dh ** -0.5)
            else:
                o = attention(q, k, v, keep, "explicit" if self.head_attn_impl == "nki" else self.head_attn_impl,
                              Dh ** -0.5)
            h = h + sa.out_proj(o.transpose(1, 2).reshape(n, L, d))
            h = h + layer.linear2(F.relu(layer.linear1(layer.norm2(h))))
        return h

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
        m = self.m
        h = self.encoder(input_ids, attention_mask)
        h = h + m.type_emb(qtype)[:, None, :]
        h = self.head(h, attention_mask)
        idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
        sel = torch.gather(h, 1, idx)
        s = m.scorer
        z = s[3](gelu(s[1](s[0](sel)), self.gelu_impl))
        logits = z.squeeze(-1).float().masked_fill(~marker_mask, -1e4)
        p = torch.softmax(logits, -1)
        k = marker_mask.sum(-1).clamp(min=2).float()
        ent = -(p * torch.log(p.clamp_min(1e-9))).sum(-1) / torch.log(k)
        top2 = p.topk(2, -1).values
        feats = torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], ent, k / 255.0], -1)
        pooled = h[:, 0].float()
        act_in = torch.cat([pooled, feats], -1).to(m.act_head[0].weight.dtype)
        a = m.act_head
        act = a[2](gelu(a[0](act_in), self.gelu_impl))
        return logits, act.float()


# ---------------------------------------------------------------------------------------- per-layer compile
def _ln(x, w, eps):
    return F.layer_norm(x, (x.shape[-1],), w, None, eps)


def encoder_layer_fn(h, keep, cos, sin, ln1, wqkv, wo, ln2, wi, wo2, H: int, D: int, eps: float, gelu_impl: str,
                     norm1: bool = True, bmin=None, bmax=None, valid=None, radius: int = 0, attn_impl: str = "explicit"):
    """One ModernBERT layer with weights as inputs (one NEFF serves every layer of a bucket).
    norm1=False is layer 0 (attn_norm is Identity). bmin/bmax given -> NKI bounds attention.
    If h is fp32 and the weights are bf16 ("fp32 residual" mode), LayerNorm, residual adds and the GeGLU product run
    in fp32 and only the matmul inputs are cast to bf16."""
    n, L, d = h.shape
    wdt = wqkv.dtype
    x = _ln(h, ln1.to(h.dtype), eps) if norm1 else h
    qkv = F.linear(x.to(wdt), wqkv).view(n, L, 3, H, D)
    o_tok = None  # token-major [n, L, d] attention output (the o_proj input)
    if bmin is not None and attn_impl == "nki_short":
        # token-major in AND out with RoPE + the 0.125 q scale fused into the kernel: it reads q / k / v in place from
        # the contiguous qkv tensor and the per-token tables cos[:, 0] / sin[:, 0] ([n,1,L,D] -> [n,L,D], all heads).
        from .kernels.attn_short import attn_short_core_ttr  # fused RoPE + short-row attention core (L 128 / 256)
        o_tok = attn_short_core_ttr(qkv, cos[:, 0], sin[:, 0], (bmin, bmax))
    else:
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        qf, kf = q.float(), k.float()
        q = (qf * cos + rotate_half(qf) * sin).to(wdt)
        k = (kf * cos + rotate_half(kf) * sin).to(wdt)
        if bmin is not None and attn_impl == "nki_swa":
            from .nki_swa import swa_band  # fused band kernel (sliding layers; bounds inside |i-j| <= 64)
            o = swa_band(q, k, v, (bmin, bmax), D ** -0.5)
        elif bmin is not None:
            from .nki_attn import attention_bounds
            o = attention_bounds(q, k, v, (bmin, bmax), D ** -0.5)
        elif valid is not None:
            if attn_impl.endswith("_tiles"):
                o = window_attention_tiles(q, k, v, valid, radius, attn_impl, D ** -0.5)
            else:
                o = window_attention(q, k, v, valid, radius, attn_impl, D ** -0.5)
        else:
            o = attention(q, k, v, keep, attn_impl, D ** -0.5)
        o_tok = o.transpose(1, 2).reshape(n, L, d)
    h = h + F.linear(o_tok.to(wdt), wo).to(h.dtype)
    y = F.linear(_ln(h, ln2.to(h.dtype), eps).to(wdt), wi)
    inp, gate = y.chunk(2, dim=-1)
    if h.dtype != wdt:
        act = gelu(inp.float(), gelu_impl) * gate.float()
    else:
        act = gelu(inp, gelu_impl) * gate
    return h + F.linear(act.to(wdt), wo2).to(h.dtype)


class LayerwiseForward(nn.Module):
    """Embeddings, each encoder layer and the decision head as separately compiled callables (one graph per
    layer type and bucket instead of one whole-model graph)."""

    def __init__(self, inner: NeuronDecisionForward, compile_fn, window_min_len=10 ** 9, softmax="explicit",
                 head_select=False, softmax_min_len=0, swa_kernel=False, short_kernel=False):
        super().__init__()
        self.softmax_min_len = softmax_min_len  # use `softmax` only for L >= this, else plain "explicit"
        self.f = inner
        self.window_min_len = window_min_len  # sliding layers use blocked window attention for L >= this
        self.softmax = softmax                # "explicit" | "explicit_bias"
        self.head_select = head_select        # last head layer computes only token 0 + marker rows
        self.window_tiles = True              # window via 128-tile reshape (no gather)
        self.head32 = None                    # optional fp32 copy of (final_norm, type_emb, head, scorer, act_head)
        self.resid_fp32 = False               # bf16 weights, fp32 residual stream / LayerNorm / GeGLU product
        self.swa_kernel = swa_kernel          # sliding layers with L >= window_min_len use the fused NKI band kernel
        self.short_kernel = short_kernel      # L 128 / 256 packed rows: fused RoPE + short-row attention kernel
        enc = inner.m.encoder
        self.eps = enc.config.norm_eps
        d = enc.config.hidden_size
        self.w = []
        for layer in enc.layers:
            ln1 = layer.attn_norm.weight if isinstance(layer.attn_norm, nn.LayerNorm) else None
            self.w.append((ln1, layer.attn.Wqkv.weight, layer.attn.Wo.weight, layer.mlp_norm.weight,
                           layer.mlp.Wi.weight, layer.mlp.Wo.weight))
        self.ones = None
        self._compile_fn = compile_fn
        self.layer_c = compile_fn(encoder_layer_fn)
        self.pre_c = compile_fn(self._pre)
        self.post_c = compile_fn(self._post)

    def _sm(self, L):
        return self.softmax if L >= self.softmax_min_len else "explicit"

    def _pre(self, input_ids, attention_mask, seg=None, pos_ids=None):
        f = self.f
        enc = f.m.encoder
        n, L = input_ids.shape
        h = enc.embeddings.norm(enc.embeddings.tok_embeddings(input_ids))
        rope_dtype = h.dtype
        if self.resid_fp32:
            h = h.float()
        if seg is not None and (self.use_nki(L) or self.use_short(L)):
            # packed + NKI: attention masks come from per-query bounds; no [n,L,L] tensors
            kf = ks = attention_mask.bool()[:, None, None, :1]
            rope = f._rope_pos(pos_ids, rope_dtype)
        elif seg is not None:
            # packed rows: several sequences per row; attention only within a segment (block-diagonal),
            # positions restart per segment. seg 0 = padding (never attended to).
            same = (seg[:, :, None] == seg[:, None, :]) & (seg[:, None, :] > 0)  # [n,L,L]
            dpos = pos_ids[:, :, None] - pos_ids[:, None, :]
            kf = same[:, None]
            ks = (same & (dpos.abs() <= f.radius))[:, None]
            rope = f._rope_pos(pos_ids, rope_dtype)
        else:
            key_keep = attention_mask.bool()[:, None, None, :]
            pos = torch.arange(L, device=input_ids.device)
            band = (pos[:, None] - pos[None, :]).abs() <= f.radius
            rope = f._rope(L, input_ids.device, rope_dtype)
            kf, ks = key_keep, key_keep & band[None, None]
        if self._sm(L) in ("explicit_bias", "explicit_addbias"):
            kf = torch.where(kf, 0.0, NEG)
            ks = torch.where(ks, 0.0, NEG)
        out = (h, kf, ks, rope["full_attention"][0], rope["full_attention"][1],
               rope["sliding_attention"][0], rope["sliding_attention"][1])
        if self.use_nki(L) or self.use_swa(L) or (seg is not None and self.use_short(L)):
            from .nki_attn import bounds, bounds_packed
            b = bounds(attention_mask, f.radius, f.H) if seg is None else bounds_packed(seg, pos_ids, f.radius, f.H)
            out = out + b["full_attention"] + b["sliding_attention"]
        return out

    def use_nki(self, L):
        return self.f.attn_impl == "nki" and L >= self.f.nki_min_len

    def use_swa(self, L):
        return self.swa_kernel and L >= self.window_min_len

    def use_short(self, L):
        return self.short_kernel and L in (128, 256, 384, 512) and not self.use_nki(L) and not self.use_swa(L)

    def _layer_attn(self, nb, g, win, L):
        """(bmin, bmax, impl override) for one layer. Global layers use NKI bounds only when attn == nki; sliding
        layers use the fused band kernel when swa_kernel and L >= window_min_len, else tiles / NKI bounds."""
        if nb and self.use_short(L):
            return (nb[0], nb[1], "nki_short") if g else (nb[2], nb[3], "nki_short")
        if g:
            return (nb[0], nb[1], None) if (nb and self.use_nki(L)) else (None, None, None)
        if self.use_swa(L):
            return nb[2], nb[3], "nki_swa"
        if nb and not win and self.use_nki(L):
            return nb[2], nb[3], None
        return None, None, None

    def set_head_fp32(self, modules):
        """modules: nn.ModuleDict(final_norm, type_emb, head, scorer, act_head) in fp32, on the device."""
        self.head32 = modules

    def _head(self, h, attention_mask, marker_pos, seg=None, cls_pos=None):
        """Explicit head; with head_select the last layer's queries/FFN run only on [token 0, markers].
        Returns (h0 [n,d], sel [n,K,d]). Packed mode: seg [n,L] block-diagonal mask; cls_pos [n] index of each
        question's [CLS] token (its token 0); marker_pos are absolute positions in the packed row."""
        f = self.f
        head_layers = self.head32["head"].layers if self.head32 is not None else f.m.head.layers
        n, L, d = h.shape
        Hh = f.head_H
        Dh = d // Hh
        if seg is not None:
            keep = ((seg[:, :, None] == seg[:, None, :]) & (seg[:, None, :] > 0))[:, None]
        else:
            keep = attention_mask.bool()[:, None, None, :]
        sm = self._sm(L)
        bias = torch.where(keep, 0.0, NEG) if sm in ("explicit_bias", "explicit_addbias") else keep
        layers = list(head_layers)
        for li, layer in enumerate(layers):
            sa = layer.self_attn
            last = self.head_select and li == len(layers) - 1
            x = layer.norm1(h)
            qkv = F.linear(x, sa.in_proj_weight, sa.in_proj_bias).view(n, L, 3, Hh, Dh)
            q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
            if last:
                c0 = torch.zeros_like(marker_pos[:, :1]) if cls_pos is None else cls_pos[:, None]
                pos = torch.cat([c0, marker_pos.clamp(min=0)], 1)  # [n,K+1]
                hq = torch.gather(h, 1, pos[:, :, None].expand(-1, -1, d))
                q = torch.gather(q, 2, pos[:, None, :, None].expand(-1, Hh, -1, Dh))
                qbias = bias
                if seg is not None:  # rows of the mask for the selected query positions only
                    qbias = torch.gather(bias, 2, pos[:, None, :, None].expand(-1, 1, -1, L))
                o = self._head_attn(q, k, v, qbias, sm, Dh, attention_mask, Hh, L)
                hq = hq + sa.out_proj(o.transpose(1, 2).reshape(n, -1, d))
                hq = hq + layer.linear2(F.relu(layer.linear1(layer.norm2(hq))))
                return hq[:, 0], hq[:, 1:]
            o = self._head_attn(q, k, v, bias, sm, Dh, attention_mask, Hh, L)
            h = h + sa.out_proj(o.transpose(1, 2).reshape(n, L, d))
            h = h + layer.linear2(F.relu(layer.linear1(layer.norm2(h))))
        idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, d)
        h0 = h[:, 0] if cls_pos is None else torch.gather(h, 1, cls_pos[:, None, None].expand(-1, 1, d))[:, 0]
        return h0, torch.gather(h, 1, idx)

    def _head_attn(self, q, k, v, bias, sm, Dh, attention_mask, Hh, L):
        # NKI attention_cte needs query length % 128 == 0: the head_select query rows (1 + K) stay explicit
        if self.use_nki(L) and q.shape[2] == L:
            from .nki_attn import attention_bounds, bounds
            n, _, Lq, _ = q.shape
            bmin, bmax = bounds(attention_mask, 0, Hh)["full_attention"]
            if Lq != L:  # head_select: queries are [token 0, markers]; bounds only depend on the key length
                bmin = bmin.view(n, Hh, L, 1)[:, :, :1].expand(n, Hh, Lq, 1).reshape(n * Hh, Lq, 1).contiguous()
                bmax = bmax.view(n, Hh, L, 1)[:, :, :1].expand(n, Hh, Lq, 1).reshape(n * Hh, Lq, 1).contiguous()
            return attention_bounds(q, k, v, (bmin, bmax), Dh ** -0.5)
        return attention(q, k, v, bias, sm, Dh ** -0.5)

    def _post(self, h, attention_mask, marker_pos, marker_mask, qtype):
        f = self.f
        m = f.m
        if self.head32 is not None:
            hm = self.head32
            h = hm["final_norm"](h.float())
            h = h + hm["type_emb"](qtype)[:, None, :]
            scorer, act_head = hm["scorer"], hm["act_head"]
        else:
            fn = m.encoder.final_norm
            if h.dtype != fn.weight.dtype:  # fp32 residual: final LN in fp32, then back to the head's dtype
                h = F.layer_norm(h, (h.shape[-1],), fn.weight.float(), None, fn.eps).to(fn.weight.dtype)
            else:
                h = fn(h)
            h = h + m.type_emb(qtype)[:, None, :]
            scorer, act_head = m.scorer, m.act_head
        h0, sel = self._head(h, attention_mask, marker_pos)
        s = scorer
        z = s[3](gelu(s[1](s[0](sel)), f.gelu_impl))
        logits = z.squeeze(-1).float().masked_fill(~marker_mask, -1e4)
        p = torch.softmax(logits, -1)
        k = marker_mask.sum(-1).clamp(min=2).float()
        ent = -(p * torch.log(p.clamp_min(1e-9))).sum(-1) / torch.log(k)
        top2 = p.topk(2, -1).values
        feats = torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], ent, k / 255.0], -1)
        act_in = torch.cat([h0.float(), feats], -1).to(act_head[0].weight.dtype)
        a = act_head
        return logits, a[2](gelu(a[0](act_in), f.gelu_impl)).float()

    def _post_packed(self, h, seg, qtype_tok, slot_pos, q_cls_slot, q_mk_slot, marker_mask, hb_min=None, hb_max=None):
        """Head + scorer for packed rows. h [R,L,d]; seg [R,L] segment ids (0 = pad); qtype_tok [R,L];
        slot_pos [R,S] absolute positions of every [CLS]/marker query slot in the row (pad slots -> 0);
        q_cls_slot [Q], q_mk_slot [Q,K] flat indices into R*S; marker_mask [Q,K]. Returns per-question outputs."""
        f = self.f
        m = f.m
        fn = m.encoder.final_norm
        if h.dtype != fn.weight.dtype:
            h = F.layer_norm(h, (h.shape[-1],), fn.weight.float(), None, fn.eps).to(fn.weight.dtype)
        else:
            h = fn(h)
        h = h + m.type_emb(qtype_tok)
        R, L, d = h.shape
        Hh = f.head_H
        Dh = d // Hh
        long_nki = self.use_nki(L)
        self._head_bounds = (hb_min, hb_max)
        if not long_nki:
            same = (seg[:, :, None] == seg[:, None, :]) & (seg[:, None, :] > 0)  # [R,L,L]
        else:
            from .nki_attn import attention_bounds
        layers = list(m.head.layers)
        S = slot_pos.shape[1]
        seg_slot = torch.gather(seg, 1, slot_pos)  # [R,S]
        keep_slot = ((seg[:, None, :] == seg_slot[:, :, None]) & (seg[:, None, :] > 0))[:, None]  # [R,1,S,L]
        for li, layer in enumerate(layers):
            sa = layer.self_attn
            x = layer.norm1(h)
            qkv = F.linear(x, sa.in_proj_weight, sa.in_proj_bias).view(R, L, 3, Hh, Dh)
            q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
            if li == len(layers) - 1:  # last layer: only the query slots
                hq = torch.gather(h, 1, slot_pos[:, :, None].expand(-1, -1, d))
                q = torch.gather(q, 2, slot_pos[:, None, :, None].expand(-1, Hh, -1, Dh))
                o = attention(q, k, v, keep_slot, "explicit", Dh ** -0.5)
                hq = hq + sa.out_proj(o.transpose(1, 2).reshape(R, S, d))
                hq = hq + layer.linear2(F.relu(layer.linear1(layer.norm2(hq))))
                break
            if long_nki:
                o = attention_bounds(q, k, v, self._head_bounds, Dh ** -0.5)
            else:
                o = attention(q, k, v, same[:, None], "explicit", Dh ** -0.5)
            h = h + sa.out_proj(o.transpose(1, 2).reshape(R, L, d))
            h = h + layer.linear2(F.relu(layer.linear1(layer.norm2(h))))
        flat = hq.reshape(R * S, d)
        h0 = flat[q_cls_slot]
        sel = flat[q_mk_slot]
        s_ = m.scorer
        z = s_[3](gelu(s_[1](s_[0](sel)), f.gelu_impl))
        logits = z.squeeze(-1).float().masked_fill(~marker_mask, -1e4)
        p = torch.softmax(logits, -1)
        kk = marker_mask.sum(-1).clamp(min=2).float()
        ent = -(p * torch.log(p.clamp_min(1e-9))).sum(-1) / torch.log(kk)
        top2 = p.topk(2, -1).values
        feats = torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], ent, kk / 255.0], -1)
        act_in = torch.cat([h0.float(), feats], -1).to(m.act_head[0].weight.dtype)
        a = m.act_head
        return logits, a[2](gelu(a[0](act_in), f.gelu_impl)).float()

    def forward_packed(self, input_ids, seg, pos_ids, qtype_tok, slot_pos, q_cls_slot, q_mk_slot, marker_mask):
        """Packed forward (dense masks; L <= 512 path). All index tensors as built by runtime.pack_sequences."""
        f = self.f
        if not hasattr(self, "post_packed_c"):
            self.post_packed_c = self._compile_fn(self._post_packed)
        pre = self.pre_c(input_ids, seg > 0, seg, pos_ids)
        h, kf, ks, cf, sf, cs, ss = pre[:7]
        nb = pre[7:] if len(pre) > 7 else None  # NKI bounds (global, sliding) for long rows
        if self.ones is None or self.ones.device != h.device or self.ones.dtype != h.dtype:
            self.ones = torch.ones(h.shape[-1], device=h.device, dtype=h.dtype)
        L = h.shape[1]
        win = L >= self.window_min_len  # sliding layers: segment-aware band tiles (packed long rows)
        for (ln1, wqkv, wo, ln2, wi, wo2), t in zip(self.w, f.layer_types):
            g = t == "full_attention"
            b0, b1, ov = self._layer_attn(nb, g, win, L)
            h = self.layer_c(h, kf if g else ks, cf if g else cs, sf if g else ss,
                             self.ones if ln1 is None else ln1, wqkv, wo, ln2, wi, wo2,
                             f.H, f.D, self.eps, f.gelu_impl, ln1 is not None, b0, b1,
                             seg if (win and not g and ov is None) else None, f.radius,
                             ov or ("explicit_tiles" if (win and not g) else self._sm(L)))
        if nb and self.use_nki(L):
            from .nki_attn import bounds_packed
            hb = bounds_packed(seg, pos_ids, 0, f.head_H)["full_attention"]
            return self.post_packed_c(h, seg, qtype_tok, slot_pos, q_cls_slot, q_mk_slot, marker_mask, hb[0], hb[1])
        return self.post_packed_c(h, seg, qtype_tok, slot_pos, q_cls_slot, q_mk_slot, marker_mask)

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
        f = self.f
        pre = self.pre_c(input_ids, attention_mask)
        h, kf, ks, cf, sf, cs, ss = pre[:7]
        nb = pre[7:] if len(pre) > 7 else None
        L = h.shape[1]
        win = L >= self.window_min_len  # sliding layers: band tiles (takes precedence over NKI bounds)
        valid = attention_mask.bool() if win else None
        if self.ones is None or self.ones.device != h.device or self.ones.dtype != h.dtype:
            self.ones = torch.ones(h.shape[-1], device=h.device, dtype=h.dtype)
        # (ln1 is None only for layer 0, where norm1=False and ones is unused)
        for (ln1, wqkv, wo, ln2, wi, wo2), t in zip(self.w, f.layer_types):
            g = t == "full_attention"
            b0, b1, ov = self._layer_attn(nb, g, win, L)
            h = self.layer_c(h, kf if g else ks, cf if g else cs, sf if g else ss,
                             self.ones if ln1 is None else ln1, wqkv, wo, ln2, wi, wo2,
                             f.H, f.D, self.eps, f.gelu_impl, ln1 is not None, b0, b1,
                             None if (g or not win or ov is not None) else valid, f.radius,
                             ov or (self._sm(L) + ("_tiles" if (win and not g and self.window_tiles) else "")))
        return self.post_c(h, attention_mask, marker_pos, marker_mask, qtype)
