# source: infinity_v3_neuron/kernels/attn_short.py (this package; _body "ttr" path: token-major RoPE (_rope_tile, copied
#   below), row-tiled head-pair QK^T, kb_accum rank-1 key bias, range_select bounds, PE transposes of P, PV matmul);
#   modified: projections in-kernel (fused Wqkv, no bias, token-major from a DMA-transposed pre-LayerNorm input), output
#   projection + residual in-kernel, per-row (not per-head) bounds layout, one sequence per step, even head groups only.
# source: infinity_v3_neuron/kernels/attn_block.py (this package); modified: pre-LN (weight only) instead of post-LN,
#   residual add as the epilogue, no biases, o^T / o_proj structure kept.
"""Fused ModernBERT attention half of an encoder layer (ModernBertEncoderLayer: ``x + attn(attn_norm(x))``):

    u        = LayerNorm(x) * g                 (ln = 1; layer 0 has attn_norm = Identity: ln = 0, u = x)
    q, k, v  = u Wqkv^T  split in 3 blocks      Wqkv [3H, H], no bias; head h at columns h*64 of each block
    q', k'   = rotate-half RoPE with per-token cos / sin [L, 64] (q' also scaled by 1/8, exact)
    a        = softmax(q' k'^T + mask) v        global layers: key-padding bias kb [B, L] (0 / -32768, rank 1)
                                                sliding layers: per-query key bounds [lo, hi) (window + padding)
    y        = x + a Wo^T                       Wo [H, H], no bias; fp32 add, one bf16 rounding

Kernels (same inputs except the mask):
  mb_block_global_kernel(x, g, wqkv, wo, cos, sin, kb, eps, ln)
  mb_block_sliding_kernel(x, g, wqkv, wo, cos, sin, bnd, eps, ln)
  x     [B*L, H] bf16 token-major (the residual stream)
  g     [128, H] fp32 attn_norm weight broadcast (read only when ln = 1)
  wqkv  [H, 3H] bf16 (= Wqkv^T), wo [H, H] bf16 (= Wo^T)
  cos / sin [B or 1, L, 64] fp32 (the layer's position_embeddings; a leading 1 shares one table)
  kb    [B, L] bf16 key bias (fused_attention.key_bias)
  bnd   [128, B*nt*2] fp32, bnd[p, (r*nt + t)*2 + {0, 1}] = {lo, hi}[r, 128 t + p] (pack_seq_bounds; shared by all
        heads of a row, unlike attn_short's per-head layout)
  ln    trace-time 0 / 1
Output y [B*L, H] bf16.

RoPE choice: the projection is token-major (stationary = u^T token tile, moving = 512-column Wqkv chunks), so the
rotary embedding is attn_short's token-major ttr RoPE (4 tensor_tensor per tensor, tables broadcast over heads, fp32
math, one bf16 rounding: the numerics of the deployed ttr path), followed by the PE transposes ttr already pays to
build the head-pair layout of the row-tiled QK^T. The gte lane permutation (attn_block_rope_kernel) was not taken:
its feature-major RoPE is cheap, but it needs 4 per-head copies per head into a K = 65 per-head layout (48 copies per
pass at 12 heads) and gives up the head-pair row tiling and kb_accum; it also needs one table for all rows.

Per launch-grid program (B / programs sequences), per sequence (nt = L / 128 token tiles). The sequences are
software-pipelined: the front half (load, LN, projection, RoPE) of sequence i + 1 is issued before the back half
(attention, o_proj, residual) of sequence i, so TensorE has projection work while RoPE / softmax run:
  x rows [128, nt, H] (kept for the residual); LN: bn_stats / bn_aggr per tile, one rsqrt per sequence,
  u = (x - mean) * g (fp32, Vector) * rstd -> bf16 (ScalarE); u^T [128, H/128, L] by DMA transpose.
  qkv [128, nt, 3H] bf16 = per token tile, per 512-column chunk, sum over H/128 tiles (PSUM eviction alternates
  Scalar / Vector).
  RoPE per token tile on q (GpSimd) and k (Vector); q tables pre-scaled by 1/8.
  Per head group G (attn_short.head_group rule, even G: H = 12: L 128 G = 6, 256 G = 4, 384 / 512 G = 2):
    head-pair transposes (PE) of q' / k' -> qt2 / kt2 [128, G/2 * L]; per 128-query tile: S halves s_ev / s_od
    (row tiles (0, 0) / (64, 0)); global: S = kb (rank-1, accumulate=False) + q k^T, negated max by tensor_reduce from
    PSUM; sliding: range_select with the tile's bounds (fused max); P = exp(S - max) bf16 with fp32 row sums (ScalarE);
    P^T by PE transposes; O = P^T' v (accumulated over key tiles) * (1 / rowsum) -> o [128, nt, H] bf16.
  Per token tile: o^T (H/128 PE transposes), o_proj PSUM [128, <= 512] x 2, y = psum + x -> bf16 -> HBM.

Budgets at gte-modernbert-base (H = 768, 12 heads, L = 512, one sequence per step), per partition:
  resident  Wqkv^T 6 x 2304 x 2 B = 27 KiB, Wo^T 6 x 768 x 2 B = 9 KiB, g 3 KiB, ones 256 B
  sequence  x 6 KiB, u bf16 6 KiB, u^T 6 KiB, qkv 18 KiB, q' / k' 12 KiB, o 6 KiB, RoPE tables 5 KiB, kb rows 1 KiB
  tile      RoPE fp32 temporaries 2 x 3 KiB, LN fp32 3 KiB, masked S (sliding) 4 KiB, P / P^T 2 KiB each, qt2 / kt2
            1 KiB each, o^T / y 1.5 KiB each
  -> ~ 125 KiB before compiler double buffering (of ~192 KiB).
  PSUM (2 KiB banks): projection phase 1; attention phase qt2 / kt2 1 each, S halves 2, P^T 1, O 1 (6 of 8);
  output phase o^T 1, o_proj 1.
  B = 32 at L = 512: 32 sequential sequence steps per program (16 per core at LNC = 2).
Limits: D = 64, even head count with an even head group, H % 128 == 0, L % 128 == 0, L <= 512, B % programs == 0.
Sliding layers compute all L keys per query (no key-tile skipping outside the window). Inference only.
"""

import numpy as np

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
    _jit = nki.jit
except ImportError:  # torch-only environment: only the host helpers are usable
    nki = nisa = nl = None

    def _jit(f):
        return f

P = 128
D = 64
LMAX = 512
FMAX = 512
SEQ_LENS = (128, 256, 384, 512)
S_COLS = 1024
PSUM_BANK = 2048
GMAX = 8
ROPE_HALF = D // 2
QSCALE = 0.125
KB_NEG = -32768.0
_FP32_MIN = float(np.finfo(np.float32).min)
# Software-pipeline lookahead in sequences (INFINITY_NEURON_MB_PIPE, trace-time): the front half of the next N
# sequences is issued before sequence i's back half. 1 (default) is 7 % faster at 128 tokens and 3 % at 256 / 512;
# 2 gains 1.4 % more at 128 but loses at 512 (more live SBUF); 0 restores the sequential order. The NKI trace cache
# (NKI_ENABLE_TRACE_CACHE, on by default under torch-neuronx) does not key on this setting: set
# NKI_ENABLE_TRACE_CACHE=0 or clear /var/tmp/nki-trace-cache-uid* when changing it.
_PIPE = int(__import__("os").environ.get("INFINITY_NEURON_MB_PIPE", "1"))


def kernel_assert(condition, error_text):
    """Assert with an NKI-formatted error message."""
    assert condition, "[NCC_INKI016] Kernel validation exception: %s" % error_text


def div_ceil(a, b):
    return (a + b - 1) // b


def head_group(n_heads, L):
    """Heads per group: the largest even G <= 8 dividing n_heads with G*L <= 1024 (S fits 2 PSUM banks) and
    G*64*4 <= 2048 (PV output in one bank); 0 if none (odd head count)."""
    fits = [g for g in range(2, GMAX + 1, 2) if n_heads % g == 0 and g * L <= S_COLS and g * D * 4 <= PSUM_BANK]
    return max(fits) if fits else 0


def _s_width(L):
    return L if L <= 256 else PSUM_BANK // 4


def _rope_qkv(qkv, t, col0, c, sw, dst, NH, eng):
    """attn_short._rope_tile for token tile t, reading in place from the fused projection: x = qkv[:, t, col0:col0 +
    NH*64] (qkv [P, nt, 3H] bf16, heads adjacent); c / sw [P, nt, 64] fp32 tables (cos, half-swapped sin, optionally
    pre-scaled). Writes dst[:, t, :] (dst [P, nt, NH*64] bf16) = x*cos + rotate_half(x)*sin, fp32 math, one rounding;
    4 tensor_tensor on eng, tables read with stride 0 over heads."""
    HD = NH * D
    nt, W = qkv.shape[1], qkv.shape[2]
    hf = ROPE_HALF
    xc = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.sbuf)
    xs = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.sbuf)

    def hv(tile, w, off):     # head view [P, NH, w] of a [P, HD] tile
        return tile.ap(pattern=[[HD, P], [D, NH], [1, w]], offset=off)

    def ov(w, off):           # head view of dst[:, t, :]
        return dst.ap(pattern=[[nt * HD, P], [D, NH], [1, w]], offset=t * HD + off)

    xin = qkv.ap(pattern=[[nt * W, P], [D, NH], [1, D]], offset=t * W + col0)

    def tv(tab):              # table row t broadcast over heads
        return tab.ap(pattern=[[nt * D, P], [0, NH], [1, D]], offset=t * D)

    nisa.tensor_tensor(dst=hv(xc, D, 0), data1=xin, data2=tv(c), op=nl.multiply, engine=eng)
    nisa.tensor_tensor(dst=hv(xs, D, 0), data1=xin, data2=tv(sw), op=nl.multiply, engine=eng)
    nisa.tensor_tensor(dst=ov(hf, 0), data1=hv(xc, hf, 0), data2=hv(xs, hf, hf), op=nl.subtract, engine=eng)
    nisa.tensor_tensor(dst=ov(hf, hf), data1=hv(xc, hf, hf), data2=hv(xs, hf, 0), op=nl.add, engine=eng)


def _body(x_hbm, g_hbm, wqkv_hbm, wo_hbm, cos_hbm, sin_hbm, msk_hbm, eps, ln, sliding):
    R, H = x_hbm.shape
    NH = H // D
    kernel_assert(NH * D == H and H % P == 0, "H must be a multiple of 128 (heads of 64)")
    kernel_assert(tuple(wqkv_hbm.shape) == (H, 3 * H), "wqkv must be [H, 3H]")
    kernel_assert(tuple(wo_hbm.shape) == (H, H), "wo must be [H, H]")
    kernel_assert(tuple(g_hbm.shape) == (P, H), "g must be [128, H]")
    n_tab, L, dc = cos_hbm.shape
    kernel_assert(dc == D and tuple(sin_hbm.shape) == (n_tab, L, D), "cos / sin must be [B or 1, L, 64]")
    kernel_assert(L % P == 0 and L <= LMAX, "needs L % 128 == 0 and L <= 512")
    kernel_assert(R % L == 0, "x must be [B*L, H]")
    B = R // L
    kernel_assert(n_tab in (1, B), "cos / sin must have B or 1 rows")
    nt = L // P
    if sliding:
        kernel_assert(tuple(msk_hbm.shape) == (P, B * nt * 2), "bnd must be [128, B*nt*2]")
    else:
        kernel_assert(tuple(msk_hbm.shape) == (B, L), "kb must be [B, L]")
        kernel_assert(msk_hbm.dtype == x_hbm.dtype, "kb must have the activation dtype")
    G = head_group(NH, L)
    kernel_assert(G > 0, "needs an even head group (even head count)")
    if nl.program_ndim() > 0:
        n_prog = nl.num_programs(0)
        pid = nl.program_id(0)
    else:
        n_prog = 1
        pid = 0
    kernel_assert(B % n_prog == 0, "batch must divide the launch grid")
    Bp = B // n_prog
    n_k = H // P
    W3 = 3 * H
    n_c = div_ceil(W3, FMAX)
    n_ko = div_ceil(H, FMAX)
    NG = NH // G
    NP = G // 2
    NB = NP * nt
    GT = G * nt
    half = GT // 2
    SW = _s_width(L)
    fmax = nl.tile_size.bn_stats_fmax
    n_ch = div_ceil(H, fmax)
    kernel_assert(H % n_ch == 0, "H must split into equal bn_stats chunks")
    csz = H // n_ch
    dt = x_hbm.dtype
    hf = ROPE_HALF

    y_hbm = nl.ndarray((R, H), dtype=dt, buffer=nl.shared_hbm)

    # ---------------- resident weights / constants ----------------
    wqkv = nl.ndarray((P, n_k, W3), dtype=wqkv_hbm.dtype, buffer=nl.sbuf)
    wo = nl.ndarray((P, n_k, H), dtype=wo_hbm.dtype, buffer=nl.sbuf)
    for kt in range(n_k):
        nisa.dma_copy(dst=wqkv[:, kt, :], src=wqkv_hbm[kt * P:(kt + 1) * P, 0:W3])
        nisa.dma_copy(dst=wo[:, kt, :], src=wo_hbm[kt * P:(kt + 1) * P, 0:H])
    if ln:
        ga = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ga, src=g_hbm[0:P, 0:H])
        eps_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=eps)
    if not sliding:
        # rows 0 and 64: stationary operands of the rank-1 key-bias matmuls of the two row tiles
        ones = nl.ndarray((P, P), dtype=dt, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)

    tabs = {}

    def front(bi):
        """Per-sequence load, pre-LN, u^T, fused projection and RoPE; returns what the back half reads."""
        r = pid * Bp + bi
        row0 = r * L
        ck = tabs.get('ck')
        swk = tabs.get('swk')
        cq = tabs.get('cq')
        swq = tabs.get('swq')
        bt = None
        kbt = None
        # ---------------- RoPE tables: ck = cos, swk = half-swapped sin, cq / swq = * 1/8 ----------------
        if bi == 0 or n_tab == B:
            t0 = r * L * D if n_tab == B else 0
            ck = nl.ndarray((P, nt, D), dtype=nl.float32, buffer=nl.sbuf)
            sn = nl.ndarray((P, nt, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ck[...], src=cos_hbm.ap([[D, P], [D * P, nt], [1, D]], offset=t0))
            nisa.dma_copy(dst=sn[...], src=sin_hbm.ap([[D, P], [D * P, nt], [1, D]], offset=t0))
            swk = nl.ndarray((P, nt, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=swk[:, :, 0:hf], src=sn[:, :, hf:D], engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=swk[:, :, hf:D], src=sn[:, :, 0:hf], engine=nisa.engine.scalar)
            cq = nl.ndarray((P, nt, D), dtype=nl.float32, buffer=nl.sbuf)
            swq = nl.ndarray((P, nt, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cq[...], data=ck[...], op0=nl.multiply, operand0=QSCALE, engine=nisa.engine.scalar)
            nisa.tensor_scalar(dst=swq[...], data=swk[...], op0=nl.multiply, operand0=QSCALE,
                               engine=nisa.engine.scalar)

        # ---------------- mask for this sequence ----------------
        if sliding:
            bt = nl.ndarray((P, nt * 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=bt[...], src=msk_hbm.ap([[B * nt * 2, P], [1, nt * 2]], offset=r * nt * 2))
        else:
            kbt = nl.ndarray((P, NP, L), dtype=dt, buffer=nl.sbuf)
            for e in range(2):
                nisa.dma_copy(dst=kbt[e * D:e * D + 1, :, :], src=msk_hbm.ap([[L, 1], [0, NP], [1, L]], offset=r * L))

        # ---------------- x rows, pre-LayerNorm, u^T ----------------
        xr = nl.ndarray((P, nt, H), dtype=dt, buffer=nl.sbuf)
        for t in range(nt):
            nisa.dma_copy(dst=xr[:, t, :], src=x_hbm[nl.ds(row0 + t * P, P), 0:H])
        if ln:
            mv = nl.ndarray((P, nt, 2), dtype=nl.float32, buffer=nl.sbuf)
            for t in range(nt):
                stats = nl.ndarray((P, 6 * n_ch), dtype=nl.float32, buffer=nl.sbuf)
                for c in range(n_ch):
                    nisa.bn_stats(dst=stats[:, c * 6:(c + 1) * 6], data=xr[:, t, c * csz:(c + 1) * csz])
                nisa.bn_aggr(dst=mv[:, t, :], data=stats)
            rstd = nl.ndarray((P, nt, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=rstd, op=nl.rsqrt, data=mv[:, :, 1:2], bias=eps_sb)
            xn = nl.ndarray((P, nt, H), dtype=dt, buffer=nl.sbuf)
            for t in range(nt):
                u = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=u, data=xr[:, t, :], op0=nl.subtract, operand0=mv[:, t, 0:1],
                                          op1=nl.multiply, operand1=ga)
                nisa.activation(dst=xn[:, t, :], op=nl.copy, data=u, scale=rstd[:, t, :])
        else:
            xn = xr
        uT = nl.ndarray((P, n_k, L), dtype=dt, buffer=nl.sbuf)
        for t in range(nt):
            for kt in range(n_k):
                nisa.dma_transpose(dst=uT[:, kt, t * P:(t + 1) * P], src=xn[:, t, kt * P:(kt + 1) * P])

        # ---------------- token-major fused qkv projection -> qkv [128, nt, 3H] bf16 ----------------
        qkv = nl.ndarray((P, nt, W3), dtype=dt, buffer=nl.sbuf)
        for t in range(nt):
            for cc in range(n_c):
                c0 = cc * FMAX
                ncol = min(FMAX, W3 - c0)
                pj = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                for kt in range(n_k):
                    nisa.nc_matmul(dst=pj[:, 0:ncol], stationary=uT[:, kt, t * P:(t + 1) * P],
                                   moving=wqkv[:, kt, c0:c0 + ncol], accumulate=(kt > 0))
                if cc % 2 == 0:
                    nisa.activation(dst=qkv[:, t, c0:c0 + ncol], op=nl.copy, data=pj[:, 0:ncol])
                else:
                    nisa.tensor_copy(dst=qkv[:, t, c0:c0 + ncol], src=pj[:, 0:ncol], engine=nisa.engine.vector)

        # ---------------- RoPE per token tile: q on GpSimd (tables * 1/8), k on Vector ----------------
        qr = nl.ndarray((P, nt, H), dtype=dt, buffer=nl.sbuf)
        kr = nl.ndarray((P, nt, H), dtype=dt, buffer=nl.sbuf)
        for t in range(nt):
            _rope_qkv(qkv, t, 0, cq, swq, qr, NH, nisa.engine.gpsimd)
            _rope_qkv(qkv, t, H, ck, swk, kr, NH, nisa.engine.vector)
        tabs['ck'] = ck
        tabs['swk'] = swk
        tabs['cq'] = cq
        tabs['swq'] = swq
        return (xr, qkv, qr, kr, bt, kbt)

    def back(bi, st):
        """Per-sequence attention, o_proj and residual for the tensors front(bi) produced."""
        r = pid * Bp + bi
        row0 = r * L
        xr, qkv, qr, kr, bt, kbt = st
        # ---------------- attention per head group -> o [128, nt*H] bf16 ----------------
        o_sb = nl.ndarray((P, nt * H), dtype=dt, buffer=nl.sbuf)
        for gi in range(NG):
            h0 = gi * G
            qt2_ps = nl.ndarray((P, NB, P), dtype=dt, buffer=nl.psum)
            kt2_ps = nl.ndarray((P, NB, P), dtype=dt, buffer=nl.psum)
            for pp in range(NP):
                cpair = (h0 + 2 * pp) * D
                for kb in range(nt):
                    j = pp * nt + kb
                    nisa.nc_transpose(dst=qt2_ps[:, j, :], data=qr[:, kb, cpair:cpair + 2 * D],
                                      engine=nisa.engine.tensor)
                    nisa.nc_transpose(dst=kt2_ps[:, j, :], data=kr[:, kb, cpair:cpair + 2 * D],
                                      engine=nisa.engine.tensor)
            qt2 = nl.ndarray((P, NP * L), dtype=dt, buffer=nl.sbuf)
            kt2 = nl.ndarray((P, NP * L), dtype=dt, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qt2[...], src=qt2_ps[...], engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=kt2[...], src=kt2_ps[...], engine=nisa.engine.vector)

            for t in range(nt):
                q0 = t * P
                s_ev = nl.ndarray((P, NP, SW), dtype=nl.float32, buffer=nl.psum)
                s_od = nl.ndarray((P, NP, SW), dtype=nl.float32, buffer=nl.psum)
                if not sliding:
                    for e in range(2):
                        s_h = s_ev
                        if e == 1:
                            s_h = s_od
                        if SW == L and NP * L <= FMAX:
                            nisa.nc_matmul(dst=s_h[:, :, 0:L].flatten_dims(1, 2), stationary=ones[e * D:e * D + 1, 0:P],
                                           moving=kbt[e * D:e * D + 1, :, :].flatten_dims(1, 2),
                                           tile_position=(e * D, 0), tile_size=(32, P), accumulate=False)
                        else:
                            for pp in range(NP):
                                nisa.nc_matmul(dst=s_h[:, pp, 0:L], stationary=ones[e * D:e * D + 1, 0:P],
                                               moving=kbt[e * D:e * D + 1, pp, :],
                                               tile_position=(e * D, 0), tile_size=(32, P), accumulate=False)
                for pp in range(NP):
                    c0 = pp * L
                    nisa.nc_matmul(dst=s_ev[:, pp, 0:L], stationary=qt2[0:D, c0 + q0:c0 + q0 + P],
                                   moving=kt2[0:D, c0:c0 + L], tile_position=(0, 0), tile_size=(D, P),
                                   accumulate=not sliding)
                    nisa.nc_matmul(dst=s_od[:, pp, 0:L], stationary=qt2[D:P, c0 + q0:c0 + q0 + P],
                                   moving=kt2[D:P, c0:c0 + L], tile_position=(D, 0), tile_size=(D, P),
                                   accumulate=not sliding)

                s_views = []
                for hl in range(G):
                    if hl % 2 == 0:
                        s_views.append(s_ev[:, hl // 2, 0:L])
                    else:
                        s_views.append(s_od[:, hl // 2, 0:L])

                if sliding:
                    sc = nl.ndarray((P, G, L), dtype=nl.float32, buffer=nl.sbuf)
                    rmax = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                    for hl in range(G):
                        nisa.range_select(
                            dst=sc[:, hl, :], on_true_tile=s_views[hl],
                            comp_op0=nl.greater_equal, comp_op1=nl.less,
                            bound0=bt[:, 2 * t:2 * t + 1], bound1=bt[:, 2 * t + 1:2 * t + 2],
                            reduce_op=nl.maximum, reduce_res=rmax[:, hl:hl + 1],
                            reduce_cmd=nisa.reduce_cmd.reset_reduce, range_start=0, on_false_value=_FP32_MIN,
                        )
                    nmax = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=nmax[...], data=rmax[...], op0=nl.multiply, operand0=-1.0)
                    x_views = [sc[:, hl, :] for hl in range(G)]
                    nb_views = [nmax[:, hl:hl + 1] for hl in range(G)]
                else:
                    nm2 = nl.ndarray((P, 2, NP), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=nm2[:, 0, :], op=nl.maximum, data=s_ev[:, :, 0:L], axis=2, negate=True)
                    nisa.tensor_reduce(dst=nm2[:, 1, :], op=nl.maximum, data=s_od[:, :, 0:L], axis=2, negate=True)
                    x_views = s_views
                    nb_views = [nm2[:, hl % 2, hl // 2:hl // 2 + 1] for hl in range(G)]

                p_sb = nl.ndarray((P, G, L), dtype=dt, buffer=nl.sbuf)
                rsum = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                for hl in range(G):
                    nisa.activation(dst=p_sb[:, hl, :], op=nl.exp, data=x_views[hl], bias=nb_views[hl],
                                    reduce_op=nl.add, reduce_res=rsum[:, hl:hl + 1],
                                    reduce_cmd=nisa.reduce_cmd.reset_reduce)

                pt_ps = nl.ndarray((P, GT, P), dtype=dt, buffer=nl.psum)
                for hl in range(G):
                    for kb in range(nt):
                        nisa.nc_transpose(dst=pt_ps[:, hl * nt + kb, :], data=p_sb[:, hl, kb * P:(kb + 1) * P],
                                          engine=nisa.engine.tensor)
                pt = nl.ndarray((P, GT, P), dtype=dt, buffer=nl.sbuf)
                nisa.tensor_copy(dst=pt[:, 0:half, :], src=pt_ps[:, 0:half, :], engine=nisa.engine.scalar)
                nisa.tensor_copy(dst=pt[:, half:GT, :], src=pt_ps[:, half:GT, :], engine=nisa.engine.vector)

                o_ps = nl.ndarray((P, G, D), dtype=nl.float32, buffer=nl.psum)
                for hl in range(G):
                    vc = 2 * H + (h0 + hl) * D
                    for kb in range(nt):
                        nisa.nc_matmul(dst=o_ps[:, hl, :], stationary=pt[:, hl * nt + kb, :],
                                       moving=qkv[:, kb, vc:vc + D], accumulate=(kb > 0))
                rinv = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rinv[...], data=rsum[...])
                o3 = o_sb[:, t * H + h0 * D:t * H + (h0 + G) * D].reshape((P, G, D))
                nisa.tensor_tensor(dst=o3, data1=o_ps[...], data2=rinv.ap(pattern=[[G, P], [1, G], [0, D]], offset=0),
                                   op=nl.multiply)

        # ---------------- o_proj + residual, per token tile ----------------
        for t in range(nt):
            oTp = nl.ndarray((P, n_k, P), dtype=dt, buffer=nl.psum)
            for kt in range(n_k):
                nisa.nc_transpose(dst=oTp[:, kt, :], data=o_sb[:, t * H + kt * P:t * H + (kt + 1) * P],
                                  engine=nisa.engine.tensor)
            oT = nl.ndarray((P, n_k, P), dtype=dt, buffer=nl.sbuf)
            nisa.tensor_copy(dst=oT, src=oTp, engine=nisa.engine.scalar)
            y_sb = nl.ndarray((P, H), dtype=dt, buffer=nl.sbuf)
            for ko in range(n_ko):
                k0 = ko * FMAX
                nk = min(FMAX, H - k0)
                po = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                for kt in range(n_k):
                    nisa.nc_matmul(dst=po[:, 0:nk], stationary=oT[:, kt, :], moving=wo[:, kt, k0:k0 + nk],
                                   accumulate=(kt > 0))
                nisa.tensor_tensor(dst=y_sb[:, k0:k0 + nk], data1=po[:, 0:nk], data2=xr[:, t, k0:k0 + nk], op=nl.add)
            nisa.dma_copy(dst=y_hbm[nl.ds(row0 + t * P, P), 0:H], src=y_sb)

    if _PIPE and Bp > 1:
        # software pipeline over this program's sequences: the front half (load / LN / projection / RoPE) of the next
        # _PIPE sequences is traced before sequence i's back half (attention / o_proj / residual), so the engines
        # have independent work while RoPE or the softmax runs (same instructions and numerics, different order)
        depth = min(_PIPE, Bp - 1)
        ready = [front(j) for j in range(depth)]
        for bi in range(Bp):
            if bi + depth < Bp:
                ready.append(front(bi + depth))
            back(bi, ready[0])
            ready = ready[1:]
    else:
        for bi in range(Bp):
            back(bi, front(bi))

    return y_hbm


@_jit
def mb_block_global_kernel(x, g, wqkv, wo, cos, sin, kb, eps=1e-5, ln=1):
    """ModernBERT global-attention block (key-bias masking). Returns y [B*L, H] (module docstring)."""
    return _body(x, g, wqkv, wo, cos, sin, kb, eps, ln, False)


@_jit
def mb_block_sliding_kernel(x, g, wqkv, wo, cos, sin, bnd, eps=1e-5, ln=1):
    """ModernBERT sliding-window block (per-query bounds, pack_seq_bounds). Returns y [B*L, H]."""
    return _body(x, g, wqkv, wo, cos, sin, bnd, eps, ln, True)


# ------------------------------------------------------------------------------------------------ host helpers
def pack_seq_bounds(lo, hi):
    """Per-query bounds lo / hi [B, L] (shared by all heads; fused_attention.query_bounds) -> bnd [128, B*nt*2] fp32,
    bnd[p, (r*nt + t)*2 + c] = (lo, hi)[c][r, 128 t + p]. torch tensors or numpy arrays."""
    B, L = lo.shape
    nt = L // P
    if hasattr(lo, "permute"):
        import torch
        b = torch.stack((lo, hi), -1).float().reshape(B, nt, P, 2)
        return b.permute(2, 0, 1, 3).contiguous().reshape(P, B * nt * 2)
    b = np.stack((lo, hi), -1).astype(np.float32).reshape(B, nt, P, 2)
    return np.ascontiguousarray(np.transpose(b, (2, 0, 1, 3))).reshape(P, B * nt * 2)


def supported(hidden, n_heads, head_dim, seq_len):
    """Whether the kernel handles this layer shape."""
    return (head_dim == D and n_heads * D == hidden and hidden % P == 0 and seq_len in SEQ_LENS
            and head_group(n_heads, seq_len) > 0)
