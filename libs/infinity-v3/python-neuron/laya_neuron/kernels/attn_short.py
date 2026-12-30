# Patterns from the nkilib attention_cte kernel (range_select bounds masking, PE transposes of P) and from our fused
# sliding-window kernel (laya_neuron/nki_swa.py).
"""Packed short-row attention core (ModernBERT encoder, inference, d = 64, L in {128, 256, 384, 512}).

    s[i, j] = (q[i] . k[j]) * scale          fp32 accumulate
    s[i, j] = -inf  unless  bmin[i] <= j < bmax[i]   (per-query bounds; block-diagonal packed segments, and for
                                                      sliding layers also clipped to [i-64, i+65))
    p       = softmax_j(s)  (fp32)
    o       = p @ v                           bf16 out

Scale handling: the wrapper multiplies the bf16 q by `scale` before the kernel. For scale = 0.125 = 2**-3 (D = 64)
this is EXACT in bf16 (power-of-two scaling only changes the exponent), so the fp32 scores equal (q @ k^T) * 0.125
up to accumulation order. A non power-of-two scale is accepted but then rounds q once to bf16.

Kernel layouts (one call, BH = flattened (row, head) count of the call, nt = L / 128):
  "host" kernel attn_short_core_kernel (default):
    qT, kT  [64, BH*L] bf16   d-major: qT[d, bh*L + i] = q[bh, i, d] * scale   (made by a torch permute in the wrapper)
  "bdl" kernel attn_short_core_bdl_kernel (LAYA_ASC_QK=bdl):
    qT, kT  [BH, 64, L] bf16  per-head d-major (torch q.transpose(-1, -2).contiguous())
  "pe" kernel attn_short_core_pe_kernel (LAYA_ASC_QK=pe):
    q, k    [BH, L, 64] bf16  token-major (q pre-scaled); Q^T / K^T built in-kernel with TensorE transposes
  "tt" kernel attn_short_core_tt_kernel (token-major in AND out; wrapper attn_short_core_tt; BH = 16 n):
    q, k    [n, L, 1024] bf16 token rows straight from the RoPE elementwise ops (no head transpose in torch)
    v       [n, L, 1024] or the raw QKV projection [n, L, 3072] (v = columns 2048..3071, read in place)
    out     [n*L, 1024] token-major; Q^T / K^T PE-transposed in-kernel as in "pe"
  all others:
    v       [BH, L, 64] bf16
    bnd     [128, BH*nt*2] fp32  bnd[p, (bh*nt + t)*2 + {0,1}] = {bmin, bmax}[bh, 128 t + p]
            (partition-major, lb/ub interleaved; made by a torch stack+permute from nki_attn.bounds_packed output)
    out     [BH, L, 64] bf16                       (head-major, *_kernel)
            [BH/16*L, 16*64] bf16 token-major   (*_tm_kernel): out[r*L + i, h*64 + c] = o[r*16 + h, i, c], i.e. the
            [n*L, H*D] input of the o_proj F.linear, no transpose needed (H = 16 heads per row, bh = r*16 + h)
Every query must have bmax > bmin, 0 <= bmin, bmax <= L (padding queries: [0, 1); finite garbage, never read).

Per launch-grid program (BH/n_prog heads), per group of G heads (G = 8 at L = 128, 4 at L = 256, 2 at L = 384 / 512;
G*L <= 1024, GT = G*nt = 8 (head, 128-token tile) pairs, 6 at L = 384):
  DMA (all innermost-contiguous, no DMA transposes):
    qT, kT  [64, G*L]          host: 64 descriptors of G*L*2 = 2 KiB each (per tensor)
                               (bdl: 64*G descriptors of L*2 = 256 / 512 B)
            (pe: [128, GT, 64] token-major, 128*GT descriptors of 128 B each, like V)
    V       [128, GT, 64]      128*GT descriptors of 128 B
    bounds  [128, CG*GT*2]     once per CG = 512 // GT groups: 128 descriptors of <= 4 KiB
    out     [128, G, nt, 64]   128*GT descriptors of 128 B (store, head-major)
            tm: [128, nt, G*64] 128*nt descriptors of G*64*2 B = 1 KiB (G = 8) / 512 B (G = 4): the G heads of a group
                belong to one row (G | 16) and are adjacent in the token-major row, so each (query, tile) is one run
  pe mode only: 2*GT TensorE transposes [128 tok, 64] -> PSUM [64, 128] bf16, 2 PSUM->SBUF copies [64, G*L]
  tt mode: q, k, v each [128, nt, G*64] in ONE dma_copy per tensor: 128*nt descriptors of G*64*2 B = 1 KiB (G = 8,
           L = 128) / 512 B (G = 4, L = 256) -- the G heads are adjacent columns of a token row (G | 16); v source row
           stride 1024 or 3072 elements. Then the same 2*GT PE transposes (free-dim slices [128, hl*64:(hl+1)*64] of
           the token tile) + 2 PSUM->SBUF copies as pe; V needs no transpose (keys on partitions = PV moving).
  per 128-query tile t:
    G  x QK^T matmul        -> S PSUM [128, G, SW] fp32 (2 banks; SW = L at L <= 256, SW = 512 = one bank per head
                               at L = 384 / 512, only [.., 0:L] used -- a head's slice never crosses a bank)
    G  x range_select       S (PSUM) -> masked fp32 SBUF, fused row max (Vector)
    1  x tensor_scalar      -max
    G  x activation exp     bias -max, bf16 P, fused fp32 row sum (Scalar)
    GT x nc_transpose       P[:, h, 128-key block] [128q, 128k] -> PSUM P^T [128k, GT, 128q] bf16 (1 bank)
    2  x tensor_copy        P^T PSUM -> SBUF (half Scalar, half Vector)
    GT x PV matmul          -> O PSUM [128, G, 64] fp32 (1 bank), accumulate over key tiles
    1  x reciprocal, 1 x tensor_tensor   O * (1/rowsum) -> bf16 o tile
All loops are compile-time (Python) loops.

ROW TILING (tt variant only; kernel attn_short_core_tt_rt_kernel / op laya_k::attn_short_core_tt_rt, selected by
LAYA_ASC_ROWTILE=1, the default; =0 selects the per-head attn_short_core_tt path above, unchanged). NP = G/2 head
pairs (2pp, 2pp+1) per group, NB = NP*nt:
  Q/K transposes: NB x nc_transpose each for q and k of the token slice [128 tok, 128 cols = heads 2pp, 2pp+1]
                  -> PSUM [128, NB, 128] bf16 (1 bank each): partitions 0-63 = head 2pp's Q^T/K^T, 64-127 = head
                  2pp+1's. (per-head path: GT = 2*NB transposes of [128, 64] per tensor.) 2 PSUM->SBUF copies
                  -> qt2 / kt2 [128, NP*L] bf16.
  per query tile, QK^T: NP pairs of nc_matmul, tile_size=(64, 128):
      head 2pp  : tile_position=(0, 0),  stationary qt2[0:64, pp*L + q0 : +128],  moving kt2[0:64, pp*L : +L]
                  -> s_ev[:, pp, :]  (PSUM [128, NP, L] fp32, own allocation, 1 bank)
      head 2pp+1: tile_position=(64, 0), stationary qt2[64:128, ...],             moving kt2[64:128, ...]
                  -> s_od[:, pp, :]  (PSUM [128, NP, L] fp32, separate allocation, 1 bank)
      (row-tile outputs land at PSUM partitions 0-127 of their own tile; never partitions 64-127 of a shared tile,
      which is NCC_IGCA078 -- same form as nkilib attention_tkg qk_psum_even / qk_psum_odd.)
  range_select reads s_ev / s_od directly; softmax, P^T transposes and PV are identical to the per-head path
  (PV already contracts over 128 keys = full PE rows; its stationary P^T differs per head, so no pairing there).

FUSED RoPE ("ttr" = tt + rope; kernels attn_short_core_ttr_rt_kernel / attn_short_core_ttr_kernel, ops
laya_k::attn_short_core_ttr_rt / laya_k::attn_short_core_ttr, wrapper attn_short_core_ttr; LAYA_ASC_ROWTILE selects
rt (default 1) exactly as for tt). Inputs: the raw QKV projection qkv [n, L, 3072] bf16 (q = cols 0-1023, k = 1024-2047,
v = 2048-3071, head h at h*64 of each block) and per-token tables cos, sin [n, L, 64] fp32 (identical for all heads).
  per row (first group of a row in the program; groups of one row share its L tokens):
    2 x dma_copy cos / sin [128, nt, 64] fp32       128*nt descriptors of 256 B each
    4 x small Scalar-engine ops [128, nt*64]:        swk = sin with halves swapped (2 tensor_copy of 32 wide)
                                                     cq  = cos * 0.125, swq = swk * 0.125 (2 tensor_scalar)
  per group, for x in {q, k} (q with cq / swq, k with cos / swk); all [128, nt, G, .] views, stride 0 over G for the
  tables, so each instruction covers all G heads of the token tile:
    xc = x * c        (64 wide)  fp32   xc[lo] = x_lo*c_lo,          xc[hi] = x_hi*c_hi
    xs = x * sw       (64 wide)  fp32   xs[lo] = x_lo*sin_hi,        xs[hi] = x_hi*sin_lo
    xr[lo] = xc[lo] - xs[hi]  -> bf16   = x_lo*cos_lo - x_hi*sin_lo   (HF x*cos + rotate_half(x)*sin)
    xr[hi] = xc[hi] + xs[lo]  -> bf16   = x_hi*cos_hi + x_lo*sin_hi
  = 8 tensor_tensor per group (engines: LAYA_ASC_ROPE_ENG, 2 chars q/k from {g = GpSimd, v = Vector}, default "gv").
  Bit-exact vs the torch fp32 formula then .to(bf16): each product is one fp32 rounding, a - b == a + (-b) exactly,
  the add is one fp32 rounding, then one bf16 rounding; the 0.125 q scale is folded into the tables (power of two:
  round(q*(c/8)) = round(q*c)/8 exactly while no subnormals occur -- |q*c| >= 2**-120 or 0 at these magnitudes).
  xr replaces the token tile of the tt path; transposes / QK / softmax / PV / store are unchanged.

Budgets per partition (G*L = 1024):
  PSUM per query tile: S 4 KiB (2 banks) + P^T GT*128*2 = 2 KiB (1 bank) + O G*64*4 = 2 KiB at G = 8 / 1 KiB at
        G = 4 (1 bank) = 4 of 8 banks -> two tiles in flight fill PSUM. pe / tt modes add Q^T, K^T [64, G*L] bf16 = 2 KiB
        each (1 bank each) once per group.
  SBUF per group: qT + kT 2 x 2 KiB (64 partitions), V GT*64*2 = 1 KiB, out 1 KiB, bounds chunk <= 4 KiB;
        per tile: masked S fp32 4 KiB, P bf16 2 KiB, P^T bf16 2 KiB, small vectors < 0.2 KiB -> ~17 KiB per step
        (+2 KiB token-major Q/K in pe mode; +3 KiB token-major Q/K/V, -1 KiB V in tt mode) of ~192 KiB.
        ttr adds per group 4 fp32 RoPE temporaries (xc, xs for q and k) of nt*G*64*4 = 2 KiB each = 8 KiB, plus 2 bf16
        rotated tiles 1 KiB each (the raw q/k tiles are the tt token tiles), plus per row 5 fp32 tables of nt*256 B
        (<= 2.5 KiB). PSUM unchanged.
LONG ROWS (L = 384 / 512; added 2026-12-08, L = 128 / 256 code paths unchanged): G = 2 heads per group (G*L <= 1024,
G | 16, even -> one row-tile pair, NP = 1), nt = 3 / 4 query tiles. One QK^T matmul per head per query tile moves L
<= 512 keys (the nc_matmul moving-free limit) into ONE fp32 PSUM bank: S is laid out with a per-head stride of
SW = 512 fp32 (2 KiB, a full bank) -- at L = 384 the row is [.., 0:384] of a padded bank (unpadded, head 1's slice
would straddle bytes 1536-3071 across the 2048 bank boundary; rt's s_ev / s_od are padded the same way). Per head
and query tile: nt P^T transposes (GT = 2 nt <= 8 blocks, P^T PSUM <= 1 bank) and nt accumulating PV matmuls. The
softmax stays single-pass: one tile holds the whole L-wide key row of every query.
  PSUM per query tile (L = 384 / 512): S 2 banks (rt: s_ev + s_od, 1 each), P^T 1.5 / 2 KiB (1 bank), O 0.5 KiB
        (1 bank) = 4 banks; per group Q^T/K^T transposes [128, NB = nt, 128] bf16 0.75 / 1 KiB (1 bank each).
  SBUF per group: q/k/v token tiles nt*128*2 = 0.75 / 1 KiB each, RoPE temporaries 4 x nt*512 = 6 / 8 KiB, rotated
        q/k 2 x 0.75 / 1 KiB, qt2 / kt2 0.75 / 1 KiB each, out 0.75 / 1 KiB; per tile masked S 3 / 4 KiB, P 1.5 / 2 KiB,
        P^T 1.5 / 2 KiB; per row tables 5 x nt*256 = 3.75 / 5 KiB; bounds chunk 4 KiB (GT = 6 / 8 -> CG = 85 / 64) --
        ~30 KiB per step at L = 512 of ~192 KiB. DMA runs per (partition, tile) shrink to G*64*2 = 256 B (q/k/v/out).
Limits: d == 64, L % 128 == 0, L <= 512, BH divisible by the launch grid. Inference only.
"""
import os

import numpy as np

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
    _jit = nki.jit
except ImportError:  # CPU-only torch env: only the reference path is usable
    nki = nisa = nl = None

    def _jit(f):
        return f

D = 64
P = 128
LMAX = 512
S_COLS = 1024          # fp32 score columns per head group: 2 PSUM banks (2 KiB each)
PSUM_BANK = 2048       # bytes per partition per PSUM bank
GMAX = 8
BND_COLS = 512         # (head, tile) pairs per bounds load: 512 * 2 * 4 B = 4 KiB per partition
_FP32_MIN = float(np.finfo(np.float32).min)


H_ROW = 16             # heads per packed row (ModernBERT-base); token-major output assumes bh = r*H_ROW + h


def _group(n_heads, L, row_aligned=False):
    """Heads per group: largest divisor of n_heads with G*L <= 1024 (S fits 2 banks; at L <= 256 each head's L-wide
    slice stays inside one bank because L*4 divides 2048, at L = 384 / 512 G = 2 and S uses a per-head bank stride,
    see _s_width) and G*64*4 <= 2048 (PV output in one bank; a matmul cannot write across
    banks). Then GT = G*L/128 <= 8, so P^T [128, GT, 128] bf16 is <= 1 bank.
    row_aligned (token-major output): G must also divide H_ROW so a group never straddles two rows."""
    best = 1
    for g in range(1, GMAX + 1):
        if row_aligned and H_ROW % g != 0:
            continue
        if n_heads % g == 0 and g * L <= S_COLS and g * D * 4 <= PSUM_BANK:
            best = g
    return best


def _s_width(L):
    """Per-head column stride of the fp32 S PSUM tiles: L at L <= 256 (unchanged layout), else 512 = one 2 KiB bank
    per head (L = 384 is padded so no head's slice crosses a bank boundary)."""
    return L if L <= 256 else PSUM_BANK // 4


ROPE_HALF = D // 2
QSCALE = 0.125         # D ** -0.5 = 2**-3: folded into the q RoPE tables (exact)


def rope_engines():
    """LAYA_ASC_ROPE_ENG (read at trace time, default "gv"): engine of the 4 RoPE tensor_tensor ops of q (1st char)
    and of k (2nd char); g = GpSimd, v = Vector. (Scalar has no tensor_tensor.) Changing it changes the kernel but NOT
    the traced torch graph: clear the vLLM / neuron compile caches when A/B-ing it on hardware."""
    val = os.environ.get("LAYA_ASC_ROPE_ENG", "gv")
    assert len(val) == 2 and all(c in "gv" for c in val), "LAYA_ASC_ROPE_ENG must be 2 chars from {g, v}"
    m = {"g": nisa.engine.gpsimd, "v": nisa.engine.vector}
    return m[val[0]], m[val[1]]


def _rope_tile(x, c, sw, nt, G, eng):
    """Fused RoPE of one token tile, all G heads at once. x [P, nt, G*64] bf16 (heads adjacent); c / sw [P, nt, 64]
    fp32 per-token tables (c = cos, sw = sin with its halves swapped: sw[:, :, 0:32] = sin[32:64], sw[32:64] =
    sin[0:32]; both optionally pre-scaled by 2**-k). Returns xr [P, nt, G*64] bf16 with
        xr[.., h, 0:32]  = x_lo*c_lo - x_hi*sw_hi   (= x_lo*cos_lo - x_hi*sin_lo)
        xr[.., h, 32:64] = x_hi*c_hi + x_lo*sw_lo   (= x_hi*cos_hi + x_lo*sin_hi)
    i.e. HF x*cos + rotate_half(x)*sin, one fp32 rounding per product and per add, one bf16 rounding at the end.
    4 tensor_tensor instructions on `eng`; tables are read with stride 0 over the head dim."""
    GD = G * D
    hf = ROPE_HALF
    xc = nl.ndarray((P, nt, GD), dtype=nl.float32, buffer=nl.sbuf)
    xs = nl.ndarray((P, nt, GD), dtype=nl.float32, buffer=nl.sbuf)
    xr = nl.ndarray((P, nt, GD), dtype=x.dtype, buffer=nl.sbuf)

    def hv(t, w, off):        # head view [P, nt, G, w] of a [P, nt, G*64] tile at column offset off within each head
        return t.ap(pattern=[[nt * GD, P], [GD, nt], [D, G], [1, w]], offset=off)

    def tv(t):                # table broadcast over heads: [P, nt, G, 64], stride 0 over G
        return t.ap(pattern=[[nt * D, P], [D, nt], [0, G], [1, D]], offset=0)

    nisa.tensor_tensor(dst=hv(xc, D, 0), data1=hv(x, D, 0), data2=tv(c), op=nl.multiply, engine=eng)
    nisa.tensor_tensor(dst=hv(xs, D, 0), data1=hv(x, D, 0), data2=tv(sw), op=nl.multiply, engine=eng)
    nisa.tensor_tensor(dst=hv(xr, hf, 0), data1=hv(xc, hf, 0), data2=hv(xs, hf, hf), op=nl.subtract, engine=eng)
    nisa.tensor_tensor(dst=hv(xr, hf, hf), data1=hv(xc, hf, hf), data2=hv(xs, hf, 0), op=nl.add, engine=eng)
    return xr


def _body(qa, ka, v, bnd, qk, tm=False, rowtile=False, rope=False):
    """Shared kernel body. qk: "dm" qa/ka [64, BH*L]; "bdl" qa/ka [BH, 64, L]; "tok" qa/ka [BH, L, 64];
    "tt" (token-major in AND out): qa/ka [n, L, 1024], v [n, L, 1024] or the full QKV projection [n, L, 3072]
    (v read at column offset 2048 in-kernel), BH = 16 n, implies tm=True.
    tm=False: out [BH, L, 64] (head-major); tm=True: out [BH/16*L, 16*64] token-major (o_proj input layout).
    rowtile (qk == "tt" only, needs even G): QK^T as TensorE 64x128 row-tile pairs (see the ROW TILING note at the
    top of the file); otherwise the original one-matmul-per-head QK^T.
    rope (qk == "tt" only): qa / ka are the per-token cos / sin tables [n, L, 64] fp32, v is the raw qkv
    [n, L, 3072] bf16 (q / k / v read at column 0 / 1024 / 2048); RoPE + the 0.125 q scale are applied in-kernel
    (see the FUSED RoPE note at the top of the file)."""
    HD = H_ROW * D    # token-major row width (1024)
    if qk == "tt":
        n_rows, L, VW = v.shape
        d = D
        BH = n_rows * H_ROW
        tm = True
        if rope:
            assert tuple(qa.shape) == (n_rows, L, D) and tuple(ka.shape) == (n_rows, L, D), \
                "attn_short_core_ttr_kernel: cos/sin must be [n, L, 64]"
            assert VW == 3 * HD, "attn_short_core_ttr_kernel: qkv must be [n, L, 3072]"
            eng_q, eng_k = rope_engines()
        else:
            assert tuple(qa.shape) == (n_rows, L, HD) and tuple(ka.shape) == (n_rows, L, HD), \
                "attn_short_core_tt_kernel: q/k must be [n, L, 1024]"
            assert VW in (HD, 3 * HD), "attn_short_core_tt_kernel: v must be [n, L, 1024] or qkv [n, L, 3072]"
        voff = 0 if VW == HD else 2 * HD
    else:
        assert not rope, "rope needs qk == tt"
        BH, L, d = v.shape
    assert d == D, "attn_short_core_kernel: head dim must be 64"
    assert L % P == 0 and L <= LMAX, "attn_short_core_kernel: needs L % 128 == 0 and L <= 512"
    if tm:
        assert BH % H_ROW == 0, "attn_short_core_tm_kernel: BH must be a multiple of 16 (whole rows)"
        out = nl.ndarray((BH // H_ROW * L, HD), dtype=v.dtype, buffer=nl.shared_hbm)
    else:
        out = nl.ndarray((BH, L, d), dtype=v.dtype, buffer=nl.shared_hbm)
    nt = L // P
    if qk == "dm":
        assert tuple(qa.shape) == (D, BH * L) and tuple(ka.shape) == (D, BH * L), "qT/kT must be [64, BH*L]"
    elif qk == "bdl":
        assert tuple(qa.shape) == (BH, D, L) and tuple(ka.shape) == (BH, D, L), "qT/kT must be [BH, 64, L]"
    elif qk == "tok":
        assert tuple(qa.shape) == (BH, L, D) and tuple(ka.shape) == (BH, L, D), "q/k must be [BH, L, 64]"
    assert tuple(bnd.shape) == (P, BH * nt * 2), "bnd must be [128, BH*nt*2]"
    BHL = BH * L
    BCOLS = BH * nt * 2

    if nl.program_ndim() > 0:
        n_prg = nl.num_programs(0)
        prg = nl.program_id(0)
    else:
        n_prg = 1
        prg = 0
    assert BH % n_prg == 0, "attn_short_core_kernel: BH must divide the launch grid"
    bh_per = BH // n_prg
    G = _group(bh_per, L, row_aligned=tm)
    if tm:
        assert H_ROW % G == 0 and bh_per % G == 0, "attn_short_core_tm_kernel: head groups must not straddle rows"
    NG = bh_per // G
    GL = G * L        # columns of QT / KT / P per group
    GT = G * nt       # (head, 128-row tile) pairs per group
    CG = max(1, BND_COLS // GT)   # groups per bounds load
    half = GT // 2
    # row tiling (tt only): head pairs (2pp, 2pp + 1) of the group; G is even for every tt grid (G in {8, 4} at
    # L in {128, 256}; G | 16), otherwise fall back to the per-head path
    rt = bool(rowtile) and qk == "tt" and G % 2 == 0
    NP = G // 2       # head pairs per group
    NB = NP * nt      # (pair, 128-token block) column blocks of qt2 / kt2
    SW = _s_width(L)  # per-head column stride of the S PSUM tiles (== L at L <= 256)
    assert SW == L or (L <= SW and SW * 4 == PSUM_BANK), "S: each head's row must stay inside one PSUM bank"

    bt = None
    gi0 = 0
    for gi in range(NG):
        bh0 = prg * bh_per + gi * G
        base = bh0 * L * d

        # ---- bounds [128, ng*GT*2] once per CG groups: one contiguous run per partition ----
        if gi % CG == 0:
            gi0 = gi
            ng = min(CG, NG - gi)
            bt = nl.ndarray((P, ng * GT * 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=bt[...], src=bnd.ap([[BCOLS, P], [1, ng * GT * 2]], offset=bh0 * nt * 2))
        bc0 = (gi - gi0) * GT * 2

        # ---- Q^T, K^T [64, G*L]: column h*L + i holds token i of head bh0 + h ----
        # (row-tiled tt: head-PAIR layout qt2/kt2 [128, NP*L] instead, see below)
        if not rt:
            qt = nl.ndarray((d, GL), dtype=v.dtype, buffer=nl.sbuf)
            kt = nl.ndarray((d, GL), dtype=v.dtype, buffer=nl.sbuf)
        if qk == "dm":
            nisa.dma_copy(dst=qt[...], src=qa.ap([[BHL, d], [1, GL]], offset=bh0 * L))
            nisa.dma_copy(dst=kt[...], src=ka.ap([[BHL, d], [1, GL]], offset=bh0 * L))
        elif qk == "bdl":
            # qt[dd, h*L + i] = qa[bh0 + h, dd, i]: G runs of L*2 bytes per partition
            nisa.dma_copy(dst=qt[...], src=qa.ap([[L, d], [d * L, G], [1, L]], offset=base))
            nisa.dma_copy(dst=kt[...], src=ka.ap([[L, d], [d * L, G], [1, L]], offset=base))
        elif qk == "tt":
            # token-major rows: qtok[p, t, hl*64 + c] = qa[r, 128 t + p, (h0 + hl)*64 + c]. One contiguous run of
            # G*64 bf16 (1 KiB at G = 8) per (partition, tile) -- the G heads are adjacent columns of one token row.
            r, h0 = bh0 // H_ROW, bh0 % H_ROW
            GD = G * d
            qtok = nl.ndarray((P, nt, GD), dtype=v.dtype, buffer=nl.sbuf)
            ktok = nl.ndarray((P, nt, GD), dtype=v.dtype, buffer=nl.sbuf)
            if rope:
                # raw projection rows straight from qkv (row stride 3072): q at column 0, k at 1024
                nisa.dma_copy(dst=qtok[...], src=v.ap([[VW, P], [VW * P, nt], [1, GD]], offset=r * L * VW + h0 * d))
                nisa.dma_copy(dst=ktok[...], src=v.ap([[VW, P], [VW * P, nt], [1, GD]],
                                                      offset=r * L * VW + HD + h0 * d))
                # per-row tables: loaded by the first group of each row in this program and reused by the row's other
                # groups (bh_per % 16 == 0: every program starts on a row boundary). If the program's head range is not
                # row-aligned, reload per group (trace-time Python condition, independent of the program id).
                if (gi * G) % H_ROW == 0 or bh_per % H_ROW != 0:
                    # ck = cos, swk = sin with halves swapped, cq / swq = the same * 0.125 (exact, folds the q scale)
                    ck = nl.ndarray((P, nt, d), dtype=nl.float32, buffer=nl.sbuf)
                    sn = nl.ndarray((P, nt, d), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(dst=ck[...], src=qa.ap([[d, P], [d * P, nt], [1, d]], offset=r * L * d))
                    nisa.dma_copy(dst=sn[...], src=ka.ap([[d, P], [d * P, nt], [1, d]], offset=r * L * d))
                    hf = ROPE_HALF
                    swk = nl.ndarray((P, nt, d), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=swk[:, :, 0:hf], src=sn[:, :, hf:d], engine=nisa.engine.scalar)
                    nisa.tensor_copy(dst=swk[:, :, hf:d], src=sn[:, :, 0:hf], engine=nisa.engine.scalar)
                    cq = nl.ndarray((P, nt, d), dtype=nl.float32, buffer=nl.sbuf)
                    swq = nl.ndarray((P, nt, d), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=cq[...], data=ck[...], op0=nl.multiply, operand0=QSCALE,
                                       engine=nisa.engine.scalar)
                    nisa.tensor_scalar(dst=swq[...], data=swk[...], op0=nl.multiply, operand0=QSCALE,
                                       engine=nisa.engine.scalar)
                qtok = _rope_tile(qtok, cq, swq, nt, G, eng_q)
                ktok = _rope_tile(ktok, ck, swk, nt, G, eng_k)
            else:
                nisa.dma_copy(dst=qtok[...], src=qa.ap([[HD, P], [HD * P, nt], [1, GD]],
                                                       offset=r * L * HD + h0 * d))
                nisa.dma_copy(dst=ktok[...], src=ka.ap([[HD, P], [HD * P, nt], [1, GD]],
                                                       offset=r * L * HD + h0 * d))
            if rt:
                # head-PAIR layout: ONE [128 tok, 128 cols] -> [128, 128 tok] transpose per (pair, token block).
                # qt2[e*64 + c, pp*L + i] = q[head 2pp + e, token i, dim c]  (e = 0: partitions 0-63, e = 1: 64-127)
                qt2_ps = nl.ndarray((P, NB, P), dtype=v.dtype, buffer=nl.psum)
                kt2_ps = nl.ndarray((P, NB, P), dtype=v.dtype, buffer=nl.psum)
                for pp in range(NP):
                    for kb in range(nt):
                        j = pp * nt + kb  # column block j*128 of qt2 = token block kb of head pair pp
                        nisa.nc_transpose(dst=qt2_ps[:, j, :], data=qtok[:, kb, pp * 2 * d:(pp + 1) * 2 * d],
                                          engine=nisa.engine.tensor)
                        nisa.nc_transpose(dst=kt2_ps[:, j, :], data=ktok[:, kb, pp * 2 * d:(pp + 1) * 2 * d],
                                          engine=nisa.engine.tensor)
                qt2 = nl.ndarray((P, NP * L), dtype=v.dtype, buffer=nl.sbuf)
                kt2 = nl.ndarray((P, NP * L), dtype=v.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qt2[...], src=qt2_ps[...], engine=nisa.engine.scalar)
                nisa.tensor_copy(dst=kt2[...], src=kt2_ps[...], engine=nisa.engine.vector)
            else:
                qt_ps = nl.ndarray((d, GT, P), dtype=v.dtype, buffer=nl.psum)
                kt_ps = nl.ndarray((d, GT, P), dtype=v.dtype, buffer=nl.psum)
                for hl in range(G):
                    for kb in range(nt):
                        j = hl * nt + kb      # column block j*128 of qt = token block kb of head hl
                        nisa.nc_transpose(dst=qt_ps[:, j, :], data=qtok[:, kb, hl * d:(hl + 1) * d],
                                          engine=nisa.engine.tensor)
                        nisa.nc_transpose(dst=kt_ps[:, j, :], data=ktok[:, kb, hl * d:(hl + 1) * d],
                                          engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=qt[...], src=qt_ps[...], engine=nisa.engine.scalar)
                nisa.tensor_copy(dst=kt[...], src=kt_ps[...], engine=nisa.engine.vector)
        else:
            qtok = nl.ndarray((P, GT, d), dtype=v.dtype, buffer=nl.sbuf)
            ktok = nl.ndarray((P, GT, d), dtype=v.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=qtok[...], src=qa.ap([[d, P], [P * d, GT], [1, d]], offset=base))
            nisa.dma_copy(dst=ktok[...], src=ka.ap([[d, P], [P * d, GT], [1, d]], offset=base))
            qt_ps = nl.ndarray((d, GT, P), dtype=v.dtype, buffer=nl.psum)
            kt_ps = nl.ndarray((d, GT, P), dtype=v.dtype, buffer=nl.psum)
            for j in range(GT):
                nisa.nc_transpose(dst=qt_ps[:, j, :], data=qtok[:, j, :], engine=nisa.engine.tensor)
                nisa.nc_transpose(dst=kt_ps[:, j, :], data=ktok[:, j, :], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=qt[...], src=qt_ps[...], engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=kt[...], src=kt_ps[...], engine=nisa.engine.vector)

        # ---- V [128, G*nt, 64]: vs[p, h*nt + b] = v[bh0 + h, 128 b + p] (heads are contiguous in HBM) ----
        if qk == "tt":
            # token-major: vtok[p, b, hl*64 + c] = v[r, 128 b + p, voff + (h0 + hl)*64 + c] (row stride VW = 1024 or
            # 3072): one G*64-wide run per (partition, key tile); keys already on partitions for the PV matmul
            vtok = nl.ndarray((P, nt, G * d), dtype=v.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=vtok[...], src=v.ap([[VW, P], [VW * P, nt], [1, G * d]],
                                                  offset=r * L * VW + voff + h0 * d))
        else:
            vs = nl.ndarray((P, GT, d), dtype=v.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=vs[...], src=v.ap([[d, P], [P * d, GT], [1, d]], offset=base))

        # head-major: o_sb[p, h, t, :]; token-major: o_sb[p, t, h, :] (free dims (t, h, c): one G*64 run per (p, t))
        if tm:
            o_sb = nl.ndarray((P, nt, G, d), dtype=v.dtype, buffer=nl.sbuf)
        else:
            o_sb = nl.ndarray((P, G, nt, d), dtype=v.dtype, buffer=nl.sbuf)
        for t in range(nt):
            q0 = t * P
            if rt:
                # S for head pair pp: head 2pp on PE rows 0-63 (tile_position (0, 0)), head 2pp + 1 on PE rows
                # 64-127 (tile_position (64, 0)); both tiles 64x128, running concurrently. Each row tile writes PSUM
                # partitions 0-127 of its OWN allocation (s_ev = even heads, s_od = odd heads; NP*L*4 = 2 KiB =
                # one bank each, two separate allocations -> two banks), never partitions 64-127 of a shared tile
                # (NCC_IGCA078). Same pattern as nkilib attention_tkg qk_psum_even / qk_psum_odd.
                # (L = 384: [P, 1, 512] padded to a full bank, columns 0:384 used)
                s_ev = nl.ndarray((P, NP, SW), dtype=nl.float32, buffer=nl.psum)
                s_od = nl.ndarray((P, NP, SW), dtype=nl.float32, buffer=nl.psum)
                for pp in range(NP):
                    c0 = pp * L
                    nisa.nc_matmul(dst=s_ev[:, pp, 0:L], stationary=qt2[0:d, c0 + q0:c0 + q0 + P],
                                   moving=kt2[0:d, c0:c0 + L], tile_position=(0, 0), tile_size=(d, P))
                    nisa.nc_matmul(dst=s_od[:, pp, 0:L], stationary=qt2[d:P, c0 + q0:c0 + q0 + P],
                                   moving=kt2[d:P, c0:c0 + L], tile_position=(d, 0), tile_size=(d, P))

                def s_of(hl):
                    return (s_ev if hl % 2 == 0 else s_od)[:, hl // 2, 0:L]
            else:
                # S = Q K^T for the G heads of this query tile: PSUM [128, G, SW] fp32 (2 banks; SW = L at L <= 256,
                # 512 = one bank per head at L = 384 / 512, columns 0:L used)
                s_ps = nl.ndarray((P, G, SW), dtype=nl.float32, buffer=nl.psum)
                for hl in range(G):
                    c0 = hl * L
                    nisa.nc_matmul(dst=s_ps[:, hl, 0:L], stationary=qt[:, c0 + q0:c0 + q0 + P],
                                   moving=kt[:, c0:c0 + L])

                def s_of(hl):
                    return s_ps[:, hl, 0:L]

            # mask with per-query bounds (PSUM read fused) + row max
            sc = nl.ndarray((P, G, L), dtype=nl.float32, buffer=nl.sbuf)
            rmax = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
            for hl in range(G):
                c = bc0 + (hl * nt + t) * 2
                nisa.range_select(
                    dst=sc[:, hl, :], on_true_tile=s_of(hl),
                    comp_op0=nl.greater_equal, comp_op1=nl.less,
                    bound0=bt[:, c:c + 1], bound1=bt[:, c + 1:c + 2],
                    reduce_op=nl.maximum, reduce_res=rmax[:, hl:hl + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce,
                    range_start=0, on_false_value=_FP32_MIN,
                )
            nmax = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nmax[...], data=rmax[...], op0=nl.multiply, operand0=-1.0)

            # P = exp(S - max) in bf16, fp32 row sums fused
            p_sb = nl.ndarray((P, G, L), dtype=v.dtype, buffer=nl.sbuf)
            rsum = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
            for hl in range(G):
                nisa.activation(dst=p_sb[:, hl, :], op=nl.exp, data=sc[:, hl, :], bias=nmax[:, hl:hl + 1],
                                reduce_op=nl.add, reduce_res=rsum[:, hl:hl + 1],
                                reduce_cmd=nisa.reduce_cmd.reset_reduce)

            # P^T on the PE: pt[j, h*nt + b, i] = P[i, h, 128 b + j]; one bf16 PSUM bank for all GT blocks
            pt_ps = nl.ndarray((P, GT, P), dtype=v.dtype, buffer=nl.psum)
            for hl in range(G):
                for kb in range(nt):
                    nisa.nc_transpose(dst=pt_ps[:, hl * nt + kb, :], data=p_sb[:, hl, kb * P:(kb + 1) * P],
                                      engine=nisa.engine.tensor)
            pt = nl.ndarray((P, GT, P), dtype=v.dtype, buffer=nl.sbuf)
            if half > 0:
                nisa.tensor_copy(dst=pt[:, 0:half, :], src=pt_ps[:, 0:half, :], engine=nisa.engine.scalar)
                nisa.tensor_copy(dst=pt[:, half:GT, :], src=pt_ps[:, half:GT, :], engine=nisa.engine.vector)
            else:
                nisa.tensor_copy(dst=pt[...], src=pt_ps[...], engine=nisa.engine.vector)

            # O = P V, accumulated over key tiles: PSUM [128, G, 64] fp32 (1 bank)
            o_ps = nl.ndarray((P, G, d), dtype=nl.float32, buffer=nl.psum)
            for hl in range(G):
                for kb in range(nt):
                    j = hl * nt + kb
                    vb = vtok[:, kb, hl * d:(hl + 1) * d] if qk == "tt" else vs[:, j, :]
                    nisa.nc_matmul(dst=o_ps[:, hl, :], stationary=pt[:, j, :], moving=vb,
                                   accumulate=(kb > 0))

            # normalise by the fp32 row sum, cast to bf16
            rinv = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv[...], data=rsum[...])
            nisa.tensor_tensor(dst=(o_sb[:, t, :, :] if tm else o_sb[:, :, t, :]), data1=o_ps[...],
                               data2=rinv.ap(pattern=[[G, P], [1, G], [0, d]], offset=0), op=nl.multiply)

        if tm:
            # store: out[r*L + 128 t + p, (h0 + h)*64 + c] = o_sb[p, t, h, c], r = bh0 // 16, h0 = bh0 % 16.
            # per (p, t) one contiguous run of G*64 bf16 (1 KiB at G = 8, 512 B at G = 4) on both sides
            r, h0 = bh0 // H_ROW, bh0 % H_ROW
            GD = G * d
            nisa.dma_copy(dst=out.ap([[HD, P], [HD * P, nt], [1, GD]], offset=r * L * HD + h0 * d),
                          src=o_sb.ap(pattern=[[nt * GD, P], [GD, nt], [1, GD]], offset=0))
        else:
            # store: out[bh0 + h, 128 t + p, :] = o_sb[p, h, t, :]
            nisa.dma_copy(dst=out.ap([[d, P], [L * d, G], [P * d, nt], [1, d]], offset=base), src=o_sb[...])
    return out


@_jit
def attn_short_core_kernel(qT, kT, v, bnd):
    """qT, kT [64, BH*L] bf16 d-major (q pre-scaled); v [BH, L, 64] bf16; bnd [128, BH*nt*2] fp32.
    Returns o [BH, L, 64] bf16."""
    return _body(qT, kT, v, bnd, "dm")


@_jit
def attn_short_core_bdl_kernel(qT, kT, v, bnd):
    """qT, kT [BH, 64, L] bf16 per-head d-major (q pre-scaled); v [BH, L, 64] bf16; bnd [128, BH*nt*2] fp32.
    Returns o [BH, L, 64] bf16."""
    return _body(qT, kT, v, bnd, "bdl")


@_jit
def attn_short_core_pe_kernel(q, k, v, bnd):
    """q, k, v [BH, L, 64] bf16 token-major (q pre-scaled); bnd [128, BH*nt*2] fp32. Returns o [BH, L, 64] bf16."""
    return _body(q, k, v, bnd, "tok")


@_jit
def attn_short_core_tm_kernel(qT, kT, v, bnd):
    """As attn_short_core_kernel ("host" Q/K); returns o token-major [BH/16*L, 1024] bf16."""
    return _body(qT, kT, v, bnd, "dm", tm=True)


@_jit
def attn_short_core_bdl_tm_kernel(qT, kT, v, bnd):
    """As attn_short_core_bdl_kernel ("bdl" Q/K); returns o token-major [BH/16*L, 1024] bf16."""
    return _body(qT, kT, v, bnd, "bdl", tm=True)


@_jit
def attn_short_core_pe_tm_kernel(q, k, v, bnd):
    """As attn_short_core_pe_kernel ("pe" Q/K); returns o token-major [BH/16*L, 1024] bf16."""
    return _body(q, k, v, bnd, "tok", tm=True)


@_jit
def attn_short_core_tt_kernel(q, k, v, bnd):
    """Token-major in AND out ("tt"): q, k [n, L, 1024] bf16 (q pre-scaled, column h*64 + c = head h dim c);
    v [n, L, 1024] or the raw QKV projection [n, L, 3072] (v = columns 2048..3071, read in place, no copy);
    bnd [128, 16 n * nt * 2] fp32 (pack_bounds layout, bh = 16 r + h). Returns o [n*L, 1024] bf16 token-major."""
    return _body(q, k, v, bnd, "tt", tm=True)


@_jit
def attn_short_core_tt_rt_kernel(q, k, v, bnd):
    """As attn_short_core_tt_kernel, with the QK^T matmuls as TensorE 64x128 row-tile pairs (heads 2pp / 2pp + 1 on
    PE rows 0-63 / 64-127, separate PSUM tiles) and one [128, 128] Q/K transpose per head pair."""
    return _body(q, k, v, bnd, "tt", tm=True, rowtile=True)


@_jit
def attn_short_core_ttr_kernel(cos, sin, qkv, bnd):
    """Token-major tt with FUSED RoPE: cos / sin [n, L, 64] fp32 per-token tables (same for all 16 heads);
    qkv [n, L, 3072] bf16 raw projection (q / k / v = columns 0 / 1024 / 2048, NOT RoPE'd, NOT scaled); bnd as tt.
    q' = (q*cos + rotate_half(q)*sin) * 0.125, k' = k*cos + rotate_half(k)*sin in fp32, rounded once to bf16.
    Per-head QK^T. Returns o [n*L, 1024] bf16 token-major."""
    return _body(cos, sin, qkv, bnd, "tt", tm=True, rope=True)


@_jit
def attn_short_core_ttr_rt_kernel(cos, sin, qkv, bnd):
    """As attn_short_core_ttr_kernel with row-tiled QK^T (as attn_short_core_tt_rt_kernel)."""
    return _body(cos, sin, qkv, bnd, "tt", tm=True, rowtile=True, rope=True)


# ------------------------------------------------------------------------------------------------ layout prep
def _is_torch(x):
    return hasattr(x, "permute")


def _perm(x, axes):
    return x.permute(*axes) if _is_torch(x) else np.transpose(x, axes)


def _contig(x):
    return x.contiguous() if _is_torch(x) else np.ascontiguousarray(x)


def pack_bounds(bmin, bmax):
    """bmin/bmax [BH, L, 1] fp32 -> bnd [128, BH*nt*2] fp32, bnd[p, (bh*nt + t)*2 + c] = (bmin, bmax)[c][bh, 128t+p].
    Works on torch tensors and numpy arrays."""
    BH, L = bmin.shape[0], bmin.shape[1]
    nt = L // P
    if _is_torch(bmin):
        import torch
        b = torch.stack((bmin.reshape(BH, L), bmax.reshape(BH, L)), -1)
    else:
        b = np.stack((bmin.reshape(BH, L), bmax.reshape(BH, L)), -1)
    return _contig(_perm(b.reshape(BH, nt, P, 2), (2, 0, 1, 3))).reshape(P, BH * nt * 2)


def to_dmajor(x):
    """[BH, L, 64] -> [64, BH*L] (d-major). torch or numpy."""
    BH, L, d = x.shape
    return _contig(_perm(x, (2, 0, 1))).reshape(d, BH * L)


def prep_inputs(q, k, v, bmin, bmax, mode="host"):
    """q (pre-scaled), k, v [BH, L, 64]; bmin/bmax [BH, L, 1] -> kernel argument tuple for `mode`."""
    bnd = pack_bounds(bmin, bmax)
    if mode == "host":
        return to_dmajor(q), to_dmajor(k), _contig(v), bnd
    if mode == "bdl":
        return _contig(_perm(q, (0, 2, 1))), _contig(_perm(k, (0, 2, 1))), _contig(v), bnd
    return _contig(q), _contig(k), _contig(v), bnd


# ------------------------------------------------------------------------------------------------ torch side
def attn_short_core_ref(q, k, v, bmin, bmax):
    """Pure-torch reference. q,k,v [BH, L, d] (q pre-scaled); bmin/bmax [BH, L, 1] fp32."""
    import torch
    s = torch.matmul(q.float(), k.float().transpose(-1, -2))
    j = torch.arange(k.shape[1], device=q.device)[None, None, :]
    m = (j >= bmin) & (j < bmax)
    s = s.masked_fill(~m, -30000.0)
    return torch.matmul(torch.softmax(s, -1).to(v.dtype), v)


_LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
# one call = BH * L / 128 query tiles, all unrolled (~4 instructions per head per tile); cap the tiles per call
MAX_TILES = int(os.environ.get("LAYA_ASC_MAX_TILES", str(1 << 12)))
# Q^T / K^T source (read at call time, so a bench can switch it before tracing):
#   "host": torch permute to [64, BH*L] in the graph (default; 1 descriptor of 2 KiB per partition per group)
#   "bdl" : torch transpose(-1, -2) to [BH, 64, L] (G descriptors of L*2 B per partition per group)
#   "pe"  : token-major [BH, L, 64]; in-kernel TensorE transposes
QK_MODES = ("host", "bdl", "pe")
QK_MODE = os.environ.get("LAYA_ASC_QK", "host")
assert QK_MODE in QK_MODES, "LAYA_ASC_QK must be one of host / bdl / pe"


def rowtile_enabled():
    """LAYA_ASC_ROWTILE (read at call / trace time, default "1"): 1 -> the tt wrapper uses the row-tiled kernel
    (op laya_k::attn_short_core_tt_rt), 0 -> the original per-head QK^T kernel (op laya_k::attn_short_core_tt).
    The two paths are distinct custom ops, so the traced graphs (and the graph-keyed compile cache) differ."""
    val = os.environ.get("LAYA_ASC_ROWTILE", "1")
    assert val in ("0", "1"), "LAYA_ASC_ROWTILE must be 0 or 1"
    return val == "1"

try:
    import torch
    from torch_neuronx import nki_op
    from torch_neuronx.nki_hop import wrap_nki

    _fwd = wrap_nki(attn_short_core_kernel)
    _fwd_bdl = wrap_nki(attn_short_core_bdl_kernel)
    _fwd_pe = wrap_nki(attn_short_core_pe_kernel)
    _fwd_tm = wrap_nki(attn_short_core_tm_kernel)
    _fwd_bdl_tm = wrap_nki(attn_short_core_bdl_tm_kernel)
    _fwd_pe_tm = wrap_nki(attn_short_core_pe_tm_kernel)
    _fwd_tt = wrap_nki(attn_short_core_tt_kernel)
    _fwd_tt_rt = wrap_nki(attn_short_core_tt_rt_kernel)
    _fwd_ttr = wrap_nki(attn_short_core_ttr_kernel)
    _fwd_ttr_rt = wrap_nki(attn_short_core_ttr_rt_kernel)
    if any(f is None for f in (_fwd, _fwd_bdl, _fwd_pe, _fwd_tm, _fwd_bdl_tm, _fwd_pe_tm, _fwd_tt, _fwd_tt_rt,
                               _fwd_ttr, _fwd_ttr_rt)):
        raise ImportError("stubbed torch_neuronx")

    def _grid(BH):
        return (_LNC,) if (_LNC > 1 and BH % _LNC == 0) else ()

    @nki_op("laya_k::attn_short_core", mutates_args={})
    def attn_short_core_op(qT: torch.Tensor, kT: torch.Tensor, v: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
        """qT, kT [64, BH*L] bf16 (q pre-scaled); v [BH, L, 64]; bnd [128, BH*nt*2] fp32. Returns o [BH, L, 64]."""
        return _fwd[_grid(v.shape[0])](qT, kT, v, bnd)

    @nki_op("laya_k::attn_short_core_bdl", mutates_args={})
    def attn_short_core_bdl_op(qT: torch.Tensor, kT: torch.Tensor, v: torch.Tensor,
                               bnd: torch.Tensor) -> torch.Tensor:
        """qT, kT [BH, 64, L] bf16 (q pre-scaled); v [BH, L, 64]; bnd [128, BH*nt*2] fp32. Returns o [BH, L, 64]."""
        return _fwd_bdl[_grid(v.shape[0])](qT, kT, v, bnd)

    @nki_op("laya_k::attn_short_core_pe", mutates_args={})
    def attn_short_core_pe_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
        """q, k, v [BH, L, 64] bf16 (q pre-scaled); bnd [128, BH*nt*2] fp32. Returns o [BH, L, 64]."""
        return _fwd_pe[_grid(v.shape[0])](q, k, v, bnd)

    # token-major output variants: o [BH/16*L, 1024] (= [n*L, H*D], the o_proj input), same inputs as above
    @nki_op("laya_k::attn_short_core_tm", mutates_args={})
    def attn_short_core_tm_op(qT: torch.Tensor, kT: torch.Tensor, v: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
        """qT, kT [64, BH*L] bf16 (q pre-scaled); v [BH, L, 64]; bnd fp32. Returns o [BH/16*L, 1024] token-major."""
        return _fwd_tm[_grid(v.shape[0])](qT, kT, v, bnd)

    @nki_op("laya_k::attn_short_core_bdl_tm", mutates_args={})
    def attn_short_core_bdl_tm_op(qT: torch.Tensor, kT: torch.Tensor, v: torch.Tensor,
                                  bnd: torch.Tensor) -> torch.Tensor:
        """qT, kT [BH, 64, L] bf16 (q pre-scaled); v [BH, L, 64]; bnd fp32. Returns o [BH/16*L, 1024] token-major."""
        return _fwd_bdl_tm[_grid(v.shape[0])](qT, kT, v, bnd)

    @nki_op("laya_k::attn_short_core_pe_tm", mutates_args={})
    def attn_short_core_pe_tm_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 bnd: torch.Tensor) -> torch.Tensor:
        """q, k, v [BH, L, 64] bf16 (q pre-scaled); bnd fp32. Returns o [BH/16*L, 1024] token-major."""
        return _fwd_pe_tm[_grid(v.shape[0])](q, k, v, bnd)

    @nki_op("laya_k::attn_short_core_tt", mutates_args={})
    def attn_short_core_tt_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
        """q, k [n, L, 1024] bf16 token-major (q pre-scaled); v [n, L, 1024] or qkv [n, L, 3072] (v at column 2048);
        bnd fp32 [128, 16 n nt 2]. Returns o [n*L, 1024] token-major. Launch grid over heads (BH = 16 n)."""
        return _fwd_tt[_grid(v.shape[0] * H_ROW)](q, k, v, bnd)

    @nki_op("laya_k::attn_short_core_tt_rt", mutates_args={})
    def attn_short_core_tt_rt_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 bnd: torch.Tensor) -> torch.Tensor:
        """As attn_short_core_tt_op, QK^T row-tiled (LAYA_ASC_ROWTILE=1). Same inputs / output."""
        return _fwd_tt_rt[_grid(v.shape[0] * H_ROW)](q, k, v, bnd)

    @nki_op("laya_k::attn_short_core_ttr", mutates_args={})
    def attn_short_core_ttr_op(cos: torch.Tensor, sin: torch.Tensor, qkv: torch.Tensor,
                               bnd: torch.Tensor) -> torch.Tensor:
        """Fused RoPE + tt: cos / sin [n, L, 64] fp32; qkv [n, L, 3072] bf16 raw projection; bnd fp32
        [128, 16 n nt 2]. Returns o [n*L, 1024] token-major. Per-head QK^T (LAYA_ASC_ROWTILE=0)."""
        return _fwd_ttr[_grid(qkv.shape[0] * H_ROW)](cos, sin, qkv, bnd)

    @nki_op("laya_k::attn_short_core_ttr_rt", mutates_args={})
    def attn_short_core_ttr_rt_op(cos: torch.Tensor, sin: torch.Tensor, qkv: torch.Tensor,
                                  bnd: torch.Tensor) -> torch.Tensor:
        """As attn_short_core_ttr_op, QK^T row-tiled (LAYA_ASC_ROWTILE=1, default)."""
        return _fwd_ttr_rt[_grid(qkv.shape[0] * H_ROW)](cos, sin, qkv, bnd)
except (ImportError, AttributeError):  # CPU / simulator environments
    attn_short_core_op = None
    attn_short_core_bdl_op = None
    attn_short_core_pe_op = None
    attn_short_core_tm_op = None
    attn_short_core_bdl_tm_op = None
    attn_short_core_pe_tm_op = None
    attn_short_core_tt_op = None
    attn_short_core_tt_rt_op = None
    attn_short_core_ttr_op = None
    attn_short_core_ttr_rt_op = None


def attn_short_core(q, k, v, b, scale, qk_mode=None):
    """Same interface as nki_swa.swa_band / nki_attn.attention_bounds: q,k,v [n,H,L,D] bf16 (q RoPE'd, not scaled);
    b = (bmin, bmax) [n*H, L, 1] fp32 (nki_attn.bounds_packed output); scale applied to q in bf16 (exact for 2**-3).
    qk_mode: None -> LAYA_ASC_QK (default "host"), or one of QK_MODES.
    Returns [n,H,L,D]. All layout prep (scale, d-major Q/K, partition-major bounds) is torch ops here, so it
    composes under torch.compile. Chunks n*H so one call holds <= MAX_TILES query tiles."""
    import torch
    n, H, L, Dh = q.shape
    assert Dh == D and L % P == 0 and L <= LMAX, "attn_short_core: needs D == 64, L % 128 == 0, L <= 512"
    BH = n * H
    qf, kf, vf = (q * scale).reshape(BH, L, Dh), k.reshape(BH, L, Dh), v.reshape(BH, L, Dh)
    bmin, bmax = b
    mode = QK_MODE if qk_mode is None else qk_mode
    assert mode in QK_MODES, "attn_short_core: qk_mode must be one of host / bdl / pe"
    op = {"host": attn_short_core_op, "bdl": attn_short_core_bdl_op, "pe": attn_short_core_pe_op}[mode]

    def call(s, e):
        if op is None:
            return attn_short_core_ref(qf[s:e], kf[s:e], vf[s:e], bmin[s:e], bmax[s:e])
        return op(*prep_inputs(qf[s:e], kf[s:e], vf[s:e], bmin[s:e], bmax[s:e], mode))

    step = max(1, MAX_TILES // (L // P))
    if _LNC > 1 and step >= _LNC:
        step -= step % _LNC
    if BH <= step:
        o = call(0, BH)
    else:
        o = torch.cat([call(s, min(s + step, BH)) for s in range(0, BH, step)], 0)
    return o.reshape(n, H, L, Dh)


QK_MODE_TM = os.environ.get("LAYA_ASC_QK_TM", "bdl")
assert QK_MODE_TM in QK_MODES, "LAYA_ASC_QK_TM must be one of host / bdl / pe"


def attn_short_core_tm(q, k, v, b, scale, qk_mode=None):
    """As attn_short_core, but returns the output TOKEN-MAJOR [n, L, H*D] (out[r, i, h*D + c] = o[r, h, i, c]),
    written directly by the kernel so F.linear(o, wo) consumes it without a transpose (the head-major output forces
    the compiler to reload the opaque custom-call output element-wise to transpose it). Needs H == 16.
    qk_mode: None -> LAYA_ASC_QK_TM (default "bdl"), or one of QK_MODES.
    Note: the "bdl"/"host" Q/K prep (q.transpose(-1, -2).contiguous() / permute) is still a torch transpose of a
    view of the QKV projection on the input side (measured cheap so far: transpose ~0.19 ms in the R=8 layer)."""
    import torch
    n, H, L, Dh = q.shape
    assert Dh == D and L % P == 0 and L <= LMAX, "attn_short_core_tm: needs D == 64, L % 128 == 0, L <= 512"
    assert H == H_ROW, "attn_short_core_tm: token-major output layout assumes 16 heads"
    BH = n * H
    qf, kf, vf = (q * scale).reshape(BH, L, Dh), k.reshape(BH, L, Dh), v.reshape(BH, L, Dh)
    bmin, bmax = b
    mode = QK_MODE_TM if qk_mode is None else qk_mode
    assert mode in QK_MODES, "attn_short_core_tm: qk_mode must be one of host / bdl / pe"
    op = {"host": attn_short_core_tm_op, "bdl": attn_short_core_bdl_tm_op, "pe": attn_short_core_pe_tm_op}[mode]

    def call(s, e):   # s, e multiples of 16 (whole rows) -> [(e - s)/16 * L, H*D]
        if op is None:
            o = attn_short_core_ref(qf[s:e], kf[s:e], vf[s:e], bmin[s:e], bmax[s:e])
            return o.reshape((e - s) // H, H, L, Dh).transpose(1, 2).reshape((e - s) // H * L, H * Dh)
        return op(*prep_inputs(qf[s:e], kf[s:e], vf[s:e], bmin[s:e], bmax[s:e], mode))

    step = max(H, MAX_TILES // (L // P))
    step -= step % (H * max(1, _LNC))   # whole rows per call (and LNC-divisible)
    step = max(step, H)
    if BH <= step:
        o = call(0, BH)
    else:
        o = torch.cat([call(s, min(s + step, BH)) for s in range(0, BH, step)], 0)
    return o.reshape(n, L, H * Dh)


def attn_short_core_tt(q_t, k_t, v_src, b, rowtile=None):
    """Token-major in / token-major out: no head-major transpose anywhere in the torch graph.
    q_t, k_t: [n, L, H, D] (or [n, L, H*D]) bf16 contiguous, RoPE'd; q_t ALREADY SCALED (0.125 = 2**-3 is exact in bf16).
    v_src:    either the raw QKV projection output [n, L, 3, H, D] / [n, L, 3*H*D] (contiguous; the kernel reads the
              v columns 2048..3071 in place -- zero copy, preferred), or v itself [n, L, H, D] / [n, L, H*D]
              (made contiguous here if it is a strided view).
    b = (bmin, bmax) [n*H, L, 1] fp32 (nki_attn.bounds_packed output, bh = r*H + h).
    rowtile: None -> LAYA_ASC_ROWTILE (default 1); True/False forces the row-tiled / per-head QK^T kernel.
    Returns o [n, L, H*D] bf16 (the o_proj F.linear input). Needs H == 16, D == 64, L in {128, 256, 384, 512}."""
    import torch
    n, L = q_t.shape[0], q_t.shape[1]
    HD = H_ROW * D
    assert q_t.numel() == n * L * HD and k_t.numel() == n * L * HD, "attn_short_core_tt: q/k must be [n, L, 16*64]"
    assert L % P == 0 and L <= LMAX, "attn_short_core_tt: needs L % 128 == 0 and L <= 512"
    qf, kf = q_t.reshape(n, L, HD), k_t.reshape(n, L, HD)
    if v_src.numel() == n * L * 3 * HD:
        vf = v_src.reshape(n, L, 3 * HD)           # full qkv: v read in-kernel at column offset 2048
    else:
        assert v_src.numel() == n * L * HD, "attn_short_core_tt: v must be [n, L, 1024] or qkv [n, L, 3072]"
        vf = v_src.reshape(n, L, HD) if v_src.is_contiguous() else v_src.contiguous().reshape(n, L, HD)
    if not qf.is_contiguous():
        qf = qf.contiguous()
    if not kf.is_contiguous():
        kf = kf.contiguous()
    bmin, bmax = b
    use_rt = rowtile_enabled() if rowtile is None else bool(rowtile)
    op = attn_short_core_tt_rt_op if use_rt else attn_short_core_tt_op

    def call(s, e):   # rows [s, e) -> [(e - s) * L, HD]
        if op is None:
            m = e - s
            vv = vf[s:e, :, -HD:]                              # v columns (last 1024 of either layout)
            hm = lambda x: x.reshape(m, L, H_ROW, D).transpose(1, 2).reshape(m * H_ROW, L, D)  # noqa: E731
            o = attn_short_core_ref(hm(qf[s:e]), hm(kf[s:e]), hm(vv), bmin[s * H_ROW:e * H_ROW],
                                    bmax[s * H_ROW:e * H_ROW])
            return o.reshape(m, H_ROW, L, D).transpose(1, 2).reshape(m * L, HD)
        return op(qf[s:e], kf[s:e], vf[s:e],
                  pack_bounds(bmin[s * H_ROW:e * H_ROW], bmax[s * H_ROW:e * H_ROW]))

    rows = max(1, MAX_TILES // (L // P) // H_ROW)   # whole rows per call, <= MAX_TILES query tiles
    if _LNC > 1 and rows >= _LNC:
        rows -= rows % _LNC
    if n <= rows:
        o = call(0, n)
    else:
        o = torch.cat([call(s, min(s + rows, n)) for s in range(0, n, rows)], 0)
    return o.reshape(n, L, HD)


def rope_tok_ref(qkv, cos_tok, sin_tok, scale=QSCALE):
    """Torch reference of the fused RoPE (same ops as the pre-ttr model.py nki_short branch).
    qkv [n, L, 3, H, D] / [n, L, 3*H*D] bf16; cos_tok / sin_tok [n, L, D] fp32. Returns q_t (scaled), k_t
    [n, L, H, D] bf16."""
    import torch
    n, L = qkv.shape[0], qkv.shape[1]
    x = qkv.reshape(n, L, 3, H_ROW, D)
    c, s = cos_tok[:, :, None, :], sin_tok[:, :, None, :]

    def rot(t):
        return torch.cat((-t[..., D // 2:], t[..., :D // 2]), -1)

    qf, kf = x[:, :, 0].float(), x[:, :, 1].float()
    q_t = ((qf * c + rot(qf) * s) * scale).to(qkv.dtype)
    k_t = (kf * c + rot(kf) * s).to(qkv.dtype)
    return q_t, k_t


def attn_short_core_ttr(qkv, cos_tok, sin_tok, b, rowtile=None):
    """tt with RoPE (+ the 0.125 = D**-0.5 q scale) fused into the kernel: no fp32 q/k elementwise chain in torch.
    qkv:              raw QKV projection [n, L, 3, H, D] or [n, L, 3*H*D] bf16 (contiguous; q / k / v blocks of 1024).
    cos_tok, sin_tok: per-token RoPE tables [n, L, D] fp32 (= model cos[:, 0] of the [n, 1, L, D] _rope_pos tables),
                      identical for every head. bf16-valued fp32 (HF rope dtype) is fine; values are used as given.
    b = (bmin, bmax) [n*H, L, 1] fp32 (nki_attn.bounds_packed output, bh = r*H + h).
    rowtile: None -> LAYA_ASC_ROWTILE (default 1); True/False forces the row-tiled / per-head QK^T kernel.
    Returns o [n, L, H*D] bf16 token-major (the o_proj F.linear input). Needs H == 16, D == 64,
    L in {128, 256, 384, 512}."""
    import torch
    n, L = qkv.shape[0], qkv.shape[1]
    HD = H_ROW * D
    assert qkv.numel() == n * L * 3 * HD, "attn_short_core_ttr: qkv must be [n, L, 3*16*64]"
    assert L % P == 0 and L <= LMAX, "attn_short_core_ttr: needs L % 128 == 0 and L <= 512"
    assert tuple(cos_tok.shape) == (n, L, D) and tuple(sin_tok.shape) == (n, L, D), \
        "attn_short_core_ttr: cos/sin must be [n, L, 64]"
    xf = qkv.reshape(n, L, 3 * HD) if qkv.is_contiguous() else qkv.contiguous().reshape(n, L, 3 * HD)
    cf = cos_tok.float()
    sf = sin_tok.float()
    if not cf.is_contiguous():
        cf = cf.contiguous()
    if not sf.is_contiguous():
        sf = sf.contiguous()
    bmin, bmax = b
    use_rt = rowtile_enabled() if rowtile is None else bool(rowtile)
    op = attn_short_core_ttr_rt_op if use_rt else attn_short_core_ttr_op

    def call(s, e):   # rows [s, e) -> [(e - s) * L, HD]
        if op is None:
            q_t, k_t = rope_tok_ref(xf[s:e], cf[s:e], sf[s:e])
            return attn_short_core_tt(q_t, k_t, xf[s:e], (bmin[s * H_ROW:e * H_ROW], bmax[s * H_ROW:e * H_ROW]),
                                      rowtile=use_rt).reshape((e - s) * L, HD)
        return op(cf[s:e], sf[s:e], xf[s:e], pack_bounds(bmin[s * H_ROW:e * H_ROW], bmax[s * H_ROW:e * H_ROW]))

    rows = max(1, MAX_TILES // (L // P) // H_ROW)   # whole rows per call, <= MAX_TILES query tiles
    if _LNC > 1 and rows >= _LNC:
        rows -= rows % _LNC
    if n <= rows:
        o = call(0, n)
    else:
        o = torch.cat([call(s, min(s + rows, n)) for s in range(0, n, rows)], 0)
    return o.reshape(n, L, HD)
