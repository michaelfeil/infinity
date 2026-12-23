# Uses patterns from the NKI Library (nkilib, Apache-2.0) attention_cte kernel: range_select bounds masking and
# TensorEngine transposes of the probabilities before the PV matmul.
"""Fused short-row encoder attention (inference, head dim 64, rows of L in {128, 256, 384, 512} tokens).

    s[i, j] = q[i] . k[j] * 0.125              fp32 accumulate (0.125 = 64 ** -0.5)
    s[i, j] = -inf  unless  bmin[i] <= j < bmax[i]   (per-query key bounds: key padding, sliding windows)
    p       = softmax_j(s)                       fp32
    o       = p @ v                              bf16 out

Every tensor the kernel reads or writes is TOKEN-MAJOR, the layout of the neighbouring projections: q / k / v are
the [n, L, H*D] outputs of the q / k / v Linear layers (or one fused qkv projection) and the output is the
[n*L, H*D] input of the output projection. No head-major transpose is needed around the custom call (a transpose of
an opaque custom-call operand becomes an element-granular HBM reload that costs more than the attention itself).

Kernels (n rows, H heads per row, D = 64, nt = L / 128, BH = n*H, bh = r*H + h):
  attn_tt_kernel(q, k, v, bnd)        q, k [n, L, H*D] bf16 (q pre-scaled by 0.125: exact in bf16, a power of two);
                                      v [n, L, H*D], or the fused projection [n, L, 3*H*D] (v = its last H*D columns,
                                      read in place).
  attn_ttr_kernel(cos, sin, qkv, bnd) rotary embedding fused: qkv [n, L, 3*H*D] bf16 raw projection (q / k / v
                                      blocks of H*D columns, head h at column h*D of each block, not rotated, not
                                      scaled); cos / sin [n, L, D] or [1, L, D] fp32 per-token tables (shared by all
                                      heads; a leading 1 shares one table across rows).
                                      q' = (q*cos + rotate_half(q)*sin) * 0.125, k' = k*cos + rotate_half(k)*sin,
                                      fp32 math rounded once to bf16 (bit-identical to the torch fp32 formula).
  bnd     [128, BH*nt*2] fp32  bnd[p, (bh*nt + t)*2 + {0, 1}] = {bmin, bmax}[bh, 128 t + p]   (pack_bounds)
  out     [n*L, H*D] bf16      out[r*L + i, h*D + c] = o[r, h, i, c]
Every query needs 0 <= bmin < bmax <= L (padding queries: any non-empty range; their output is finite garbage).

Per launch-grid program (BH / n_programs heads) and per group of G heads (G | H, so a group never straddles two
rows and its heads are G*D adjacent columns of every token row):
  DMA   q / k / v token tiles [128, nt, G*D]: one dma_copy per tensor, one G*D*2-byte run per (partition, tile);
        bounds [128, CG*GT*2] once per CG = 512 // GT groups (GT = G*nt (head, 128-token tile) pairs).
  ROW-TILED QK^T (G even): NP = G/2 head pairs (2pp, 2pp+1), NB = NP*nt. One TensorE transpose per (pair, token
        block) of the [128 tok, 128 cols] slice -> PSUM [128, NB, 128] bf16: partitions 0-63 hold head 2pp's Q^T / K^T,
        64-127 head 2pp+1's. Per query tile, per pair, two 64x128 row-tile matmuls run concurrently:
          head 2pp:   tile_position (0, 0),  stationary qt2[0:64, ...],   moving kt2[0:64, pp*L : +L]  -> s_ev[:, pp]
          head 2pp+1: tile_position (64, 0), stationary qt2[64:128, ...], moving kt2[64:128, ...]      -> s_od[:, pp]
        (two separate PSUM allocations: a row tile writes partitions 0-127 of its own tile, never partitions 64-127 of
        a shared one.) With odd G the per-head path runs instead: GT [128, 64] transposes per tensor, one K = 64
        matmul per head.
  per 128-query tile t:
    G  x range_select   S (PSUM) -> masked fp32 SBUF with the fused row max          (Vector)
    G  x activation     exp(S - max) -> bf16 P with the fused fp32 row sum            (Scalar)
    GT x nc_transpose   P [128q, 128k] blocks -> PSUM P^T [128k, GT, 128q] bf16 (one bank)
    GT x nc_matmul      O [128, G, 64] fp32 (one bank), accumulated over key tiles
    1  x reciprocal, 1 x tensor_tensor  O * (1 / rowsum) -> bf16
  RoPE (ttr): per row, the cos / sin tables [128, nt, 64] fp32 plus a half-swapped sin and 0.125-scaled copies for q
        (4 small Scalar ops); per group 4 tensor_tensor ops per tensor over [128, nt, G, 64] views (tables broadcast
        with stride 0 over heads): xc = x*c, xs = x*sw, x'[lo] = xc[lo] - xs[hi], x'[hi] = xc[hi] + xs[lo].

Head groups (largest G with G | H, G*L <= 1024 and G*64*4 <= 2048; even G preferred for row tiling):
    H = 16: L 128 G = 8, L 256 G = 4, L 384 / 512 G = 2
    H = 12: L 128 G = 6, L 256 G = 4, L 384 / 512 G = 2
  PSUM per query tile (bytes per partition; bank = 2 KiB, 8 banks):
    S: L <= 256: [128, NP, L] fp32 per row-tile half = NP*L*4 <= 2 KiB (H = 12, L = 128: 1.5 KiB) -> 1 bank each;
       per-head path [128, G, L] fp32 = G*L*4 <= 4 KiB -> 2 banks (L*4 divides 2048, so no head crosses a bank).
       L = 384 / 512: per-head stride SW = 512 fp32 = one bank per head (L = 384 padded so no head's slice crosses a
       bank boundary) -> 2 banks.
    P^T [128, GT, 128] bf16 = GT*256 <= 2 KiB (H = 12, L = 128: GT = 6, 1.5 KiB) -> 1 bank.
    O   [128, G, 64] fp32 = G*256 <= 2 KiB (H = 12, L = 128: 1.5 KiB) -> 1 bank.
    per group: Q^T / K^T transposes [128, NB, 128] bf16 = NB*256 <= 1 KiB each -> 1 bank each.
    Total 4 banks per query tile + 2 per group: two query tiles in flight fit.
  SBUF per step (per partition, of ~192 KiB): q / k / v tiles nt*G*64*2 B each (H = 12, L = 128: 768 B), RoPE
    temporaries 4 x nt*G*64*4 (6 KiB), rotated q / k, qt2 / kt2 (768 B each), output tile (768 B), per query tile
    masked S G*L*4 (3 KiB), P and P^T G*L*2 (1.5 KiB each), bounds chunk <= 4 KiB, per-row tables 5 x nt*256 B:
    ~22 KiB at H = 12, L = 128 and ~30 KiB at L = 512.
Limits: D == 64, L % 128 == 0, L <= 512, inference only. All loops are compile-time loops.

Key-bias masking (``mask`` != "bounds"; global / key-padding attention only, sliding windows keep the bounds path).
The mask is rank 1: s[i, j] += kb[r, j] with kb = 0 for real keys and KB_NEG = -32768 (exact in bf16) for padding
keys, added on the TensorEngine so S comes back masked from PSUM and no range_select pass is needed:
  attn_tt_kbp_kernel / attn_ttr_kbp_kernel   "kb_pertile": per-head QK^T with K = 65 contraction rows. Q^T row 64
        is 1.0, K^T row 64 is kb (replicated over the G heads); one full-array matmul per head per query tile (the
        K = 64 head-pair row tiling is not used; per-head [128, 64] transposes).
  attn_tt_kba_kernel / attn_ttr_kba_kernel   "kb_accum": the row-tiled head-pair QK^T is kept. Per query tile, per
        PSUM half (s_ev / s_od), first one rank-1 matmul writes the bias (stationary = a 1.0 row, moving = kb
        replicated over the NP pairs, accumulate=False; row tile at partition 0 for s_ev, 64 for s_od), then the K = 64
        data matmuls accumulate onto it (accumulate=True). 2 extra matmuls per query tile (2*NP at L = 384).
  kb [n, L] bf16 (key_bias). The softmax max is one tensor_reduce(max, negate) per PSUM tile read from PSUM (2 per
  query tile row-tiled, 1 per-head) instead of G range_select + 1 negate; exp reads S straight from PSUM.
  Real scores are |s| << 2^14, so a padding key's exp(s + KB_NEG - max) is exactly 0.0 in fp32. A row with no real
  key must keep key 0 (key_bias does).

Head dim 32 (attn_tt_d32_kernel / attn_tt_kbp_d32_kernel / attn_tt_kba_d32_kernel; no RoPE variant): d is a trace-time
constant of _body (d in {32, 64}; R = 128 // d heads per 128-column block). Everything above holds with
"head pair" -> "head block of R = 4 heads":
  * ROW-TILED QK^T: one TensorE transpose per (block, token tile) of the [128 tok, 128 cols] slice (4 adjacent heads)
    puts head 4pp + e on partitions 32e..32e+31 of qt2 / kt2. Per query tile, per block, FOUR 32x128 row-tile matmuls
    (tile_position (32e, 0), tile_size (32, 128), stationary qt2[32e:32e+32, ...], moving kt2[32e:32e+32, pp*L : +L])
    write s_t[e][:, pp]: four separately allocated PSUM tiles (NCC_IGCA078: a row tile never writes partitions
    32-127 of a shared 128-partition PSUM tile). kb_accum: one rank-1 bias matmul per tile (ones / kb rows at
    partitions 0 / 32 / 64 / 96, tile_size (32, 128)) before the data matmuls accumulate.
  * Score scale 32 ** -0.5 is not a power of two, so q is NOT pre-scaled (q, k are the raw projections). S stays
    unscaled in PSUM; the scale is applied in fp32 by the exp itself: P = exp(scale*S - scale*max) (activation scale
    = 32 ** -0.5, bias = -scale*max: the bounds path negates with -scale instead of -1, the key-bias path multiplies
    the negated max by scale, one [128, R*NP] op). Padding keys: scale*(s + KB_NEG) ~ -5792 -> exp is 0.0.
  * Head groups (multiple of 4, G | H, G | heads per program; each S row-tile tile (G/4)*SW*4 <= one bank, O G*32*4
    <= one bank, GT <= 16): H = 12: L 128 G = 12, L 256 / 384 / 512 G = 4; H = 16: L 128 G = 16, L 256 G = 8,
    L 384 / 512 G = 4. (No multiple of 4 divides the heads per program, e.g. 6 per LNC program of one row: the per-head
    QK^T path, K = 32, G per the original rule.)
  * PSUM per query tile: 4 S tiles (1 bank each) + P^T (GT > 8: split into ceil(GT / 8) bank-sized tiles, evicted
    alternately by Scalar / Vector) + O (1 bank): 6-7 banks; Q^T / K^T transposes per group 1 bank each.
  * PV is unchanged (contracts over 128 keys; V / O tiles are [128, 32] per head).
The D = 64 kernels trace the same instruction sequence as before the head-dim generalisation (R = 2: the head-pair
path, G per the original rule, no extra scale ops).
"""

import os

import numpy as np

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
    _jit = nki.jit
except ImportError:  # torch-only environment: only the host helpers and the torch reference are usable
    nki = nisa = nl = None

    def _jit(f):
        return f

D = 64
D32 = 32
HEAD_DIMS = (D32, D)
P = 128
LMAX = 512
SEQ_LENS = (128, 256, 384, 512)
HEAD_COUNTS = (12, 16)
S_COLS = 1024          # fp32 score columns per head group: 2 PSUM banks (2 KiB each)
PSUM_BANK = 2048       # bytes per partition per PSUM bank
GMAX = 8
BND_COLS = 512         # (head, tile) pairs per bounds load: 512 * 2 * 4 B = 4 KiB per partition
ROPE_HALF = D // 2
QSCALE = 0.125         # D ** -0.5 = 2 ** -3: exact in bf16, folded into the q rotary tables
_FP32_MIN = float(np.finfo(np.float32).min)
MAX_TILES = 1 << 12    # query tiles (BH * nt) per kernel call; larger batches are split into whole-row calls
MASK_MODES = ("bounds", "kb_pertile", "kb_accum")
KB_FMAX = 512         # moving free size limit of one matmul
KB_NEG = -32768.0      # padding-key bias in score units: -2 ** 15, exact in bf16 (-30000 is not: it rounds to -29952)
PT_BLOCKS = PSUM_BANK // (P * 2)   # bf16 [128, 128] P^T blocks per PSUM bank (8)


def kernel_assert(condition, error_text):
    """Assert with an NKI-formatted error message."""
    assert condition, "[NCC_INKI016] Kernel validation exception: %s" % error_text


def div_ceil(a, b):
    return (a + b - 1) // b


def score_scale(d):
    """Scale the kernel applies to the scores itself: 1.0 at d = 64 (q arrives pre-scaled by the exact 0.125), else
    d ** -0.5 applied in fp32 inside the exp (q unscaled)."""
    return 1.0 if d == D else float(d) ** -0.5


def head_group(bh_per, L, n_heads, rowtile=True, d=D):
    """Heads per group: the largest G dividing both ``bh_per`` (heads per program) and ``n_heads`` (so no group
    straddles two rows) with G*L <= 1024 (S fits 2 PSUM banks) and G*64*4 <= 2048 (PV output in one bank; a matmul
    cannot write across banks). Then GT = G*L/128 <= 8 and P^T [128, GT, 128] bf16 fits one bank. With ``rowtile``
    an even G is preferred (the row-tiled QK^T pairs heads); an odd G selects the per-head QK^T path.
    ``d`` = 32: with ``rowtile`` the largest multiple of R = 4 (the four-head row tiling) with each of the 4 S
    row-tile tiles in one bank ((G/4)*SW*4 <= 2 KiB), O in one bank (G*32*4 <= 2 KiB) and GT <= 16 (P^T in <= 2
    bank-sized tiles); if none divides, the per-head rule above (with G*32*4 for O)."""
    if d == D:
        fits = [g for g in range(1, GMAX + 1)
                if bh_per % g == 0 and n_heads % g == 0 and g * L <= S_COLS and g * D * 4 <= PSUM_BANK]
        even = [g for g in fits if g % 2 == 0]
        return max(even) if (rowtile and even) else max(fits)
    R = P // d
    nt = L // P
    if rowtile:
        blocks = [g for g in range(R, PSUM_BANK // (d * 4) + 1, R)
                  if bh_per % g == 0 and n_heads % g == 0 and (g // R) * _s_width(L) * 4 <= PSUM_BANK
                  and g * nt <= 2 * PT_BLOCKS]
        if blocks:
            return max(blocks)
    fits = [g for g in range(1, GMAX + 1)
            if bh_per % g == 0 and n_heads % g == 0 and g * L <= S_COLS and g * d * 4 <= PSUM_BANK]
    return max(fits)


def _s_width(L):
    """Per-head column stride of the fp32 S PSUM tiles: L at L <= 256, else 512 = one 2 KiB bank per head (L = 384 is
    padded so no head's slice crosses a bank boundary)."""
    return L if L <= 256 else PSUM_BANK // 4


def _rope_tile(x, c, sw, nt, G, eng):
    """Rotary embedding of one token tile, all G heads at once. x [P, nt, G*64] bf16 (heads adjacent); c / sw
    [P, nt, 64] fp32 per-token tables (c = cos, sw = sin with its halves swapped; both optionally pre-scaled by a
    power of two). Returns xr [P, nt, G*64] bf16 with
        xr[.., h, 0:32]  = x_lo*c_lo - x_hi*sw_hi   (= x_lo*cos_lo - x_hi*sin_lo)
        xr[.., h, 32:64] = x_hi*c_hi + x_lo*sw_lo   (= x_hi*cos_hi + x_lo*sin_hi)
    i.e. x*cos + rotate_half(x)*sin with one fp32 rounding per product and per add and one bf16 rounding at the end.
    4 tensor_tensor instructions on ``eng``; the tables are read with stride 0 over the head dim."""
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


def _body(qa, ka, v, bnd, rowtile=True, rope=False, mask="bounds", d=D):
    """Shared kernel body (see the module docstring). Without ``rope``: qa / ka are q / k [n, L, H*D] and v is
    [n, L, H*D] or the fused projection [n, L, 3*H*D]. With ``rope``: qa / ka are the cos / sin tables [n or 1, L, D]
    fp32 and v is the raw fused projection [n, L, 3*H*D] (q / k / v at column 0 / H*D / 2*H*D).
    ``mask`` "bounds": bnd is the packed per-query bounds [128, n*H*nt*2] fp32 (range_select); "kb_pertile" /
    "kb_accum": bnd is the key bias kb [n, L] in v's dtype, added on the TensorEngine (module docstring).
    ``d`` is the head dim (trace-time: 64, or 32 without rope; at 32 q is unscaled and the kernel applies 32 ** -0.5
    inside the exp). The head count H follows from the tensor widths."""
    kernel_assert(mask in MASK_MODES, "mask must be one of %s" % (MASK_MODES,))
    kbm = mask != "bounds"
    if mask == "kb_pertile":
        rowtile = False
    kernel_assert(d in HEAD_DIMS, "head dim must be 32 or 64")
    kernel_assert(d == D or not rope, "the fused rotary embedding needs head dim 64")
    n_rows, L, VW = v.shape
    HD = VW // 3 if rope else qa.shape[-1]
    kernel_assert(HD % d == 0, "row width must be a multiple of the head dim")
    H = HD // d
    kernel_assert(H in HEAD_COUNTS, "heads per row must be 12 or 16")
    kernel_assert(L % P == 0 and L <= LMAX, "needs L % 128 == 0 and L <= 512")
    if rope:
        n_tab = qa.shape[0]
        kernel_assert(n_tab in (1, n_rows), "cos / sin must have n or 1 rows")
        kernel_assert(tuple(qa.shape) == (n_tab, L, D) and tuple(ka.shape) == (n_tab, L, D),
                      "cos / sin must be [n, L, 64] or [1, L, 64]")
        kernel_assert(VW == 3 * HD, "qkv must be [n, L, 3*H*64]")
        eng_q, eng_k = nisa.engine.gpsimd, nisa.engine.vector   # spread the two RoPE chains over two engines
    else:
        n_tab = 0
        kernel_assert(tuple(qa.shape) == (n_rows, L, HD) and tuple(ka.shape) == (n_rows, L, HD),
                      "q / k must be [n, L, H*64]")
        kernel_assert(VW in (HD, 3 * HD), "v must be [n, L, H*64] or qkv [n, L, 3*H*64]")
    voff = VW - HD    # v is the last H*D columns of either layout
    R = P // d        # heads per 128-column block of the row-tiled QK^T (2 at d = 64, 4 at d = 32)
    qks = score_scale(d)
    BH = n_rows * H
    nt = L // P
    if kbm:
        kernel_assert(tuple(bnd.shape) == (n_rows, L), "kb must be [n, L]")
        kernel_assert(bnd.dtype == v.dtype, "kb must have the activation dtype")
    else:
        kernel_assert(tuple(bnd.shape) == (P, BH * nt * 2), "bnd must be [128, n*H*nt*2]")
    out = nl.ndarray((n_rows * L, HD), dtype=v.dtype, buffer=nl.shared_hbm)
    BCOLS = BH * nt * 2

    if nl.program_ndim() > 0:
        n_prg = nl.num_programs(0)
        prg = nl.program_id(0)
    else:
        n_prg = 1
        prg = 0
    kernel_assert(BH % n_prg == 0, "n*H must divide the launch grid")
    bh_per = BH // n_prg
    G = head_group(bh_per, L, H, rowtile, d)
    NG = bh_per // G
    GL = G * L        # columns of Q^T / K^T / P per group
    GT = G * nt       # (head, 128-token tile) pairs per group
    GD = G * d
    CG = max(1, BND_COLS // GT)   # groups per bounds load
    half = GT // 2
    rt = bool(rowtile) and G % R == 0
    NP = G // R       # head blocks per group (pairs at d = 64, quads at d = 32)
    NB = NP * nt      # (block, 128-token tile) column blocks of qt2 / kt2
    SW = _s_width(L)
    kernel_assert(SW == L or (L <= SW and SW * 4 == PSUM_BANK), "each head's S row must stay inside one PSUM bank")
    # rotary tables: shared tables load once per program; per-row tables by the first group of each row (programs
    # start on a row boundary when bh_per % H == 0, otherwise reload per group; a trace-time condition)
    tab_rows = n_tab == n_rows
    kacc = kbm and rt  # kb_accum: rank-1 bias matmuls into the row-tiled S halves

    if kacc:
        # rows e*d (0 / 64, or 0 / 32 / 64 / 96) of `ones` / `kbt` are the stationary / moving operands of the bias
        # matmuls of the R row tiles (a row-tiled matmul reads its operands at SBUF partition tile_position[0])
        ones = nl.ndarray((P, P), dtype=v.dtype, buffer=nl.sbuf)
        nisa.memset(dst=ones[...], value=1.0)
    kbt = None

    bt = None
    ck = swk = cq = swq = None
    gi0 = 0
    for gi in range(NG):
        bh0 = prg * bh_per + gi * G
        r, h0 = bh0 // H, bh0 % H
        new_row = gi == 0 or (gi * G) % H == 0 or bh_per % H != 0   # trace-time: first group of a row

        # kb_accum: key bias of row r, replicated over the NP head blocks (stride-0 read), at partitions e*d
        if kacc and new_row:
            kbt = nl.ndarray((P, NP, L), dtype=v.dtype, buffer=nl.sbuf)   # fresh per row: no WAR on the old row
            for e in range(R):
                nisa.dma_copy(dst=kbt[e * d:e * d + 1, :, :], src=bnd.ap([[L, 1], [0, NP], [1, L]], offset=r * L))

        # ---- bounds [128, ng*GT*2] once per CG groups: one contiguous run per partition ----
        if not kbm and gi % CG == 0:
            gi0 = gi
            ng = min(CG, NG - gi)
            bt = nl.ndarray((P, ng * GT * 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=bt[...], src=bnd.ap([[BCOLS, P], [1, ng * GT * 2]], offset=bh0 * nt * 2))
        bc0 = (gi - gi0) * GT * 2

        # ---- token tiles qtok / ktok [128, nt, G*64]: qtok[p, t, hl*64 + c] = q[r, 128 t + p, (h0 + hl)*64 + c] ----
        qtok = nl.ndarray((P, nt, GD), dtype=v.dtype, buffer=nl.sbuf)
        ktok = nl.ndarray((P, nt, GD), dtype=v.dtype, buffer=nl.sbuf)
        if rope:
            nisa.dma_copy(dst=qtok[...], src=v.ap([[VW, P], [VW * P, nt], [1, GD]], offset=r * L * VW + h0 * d))
            nisa.dma_copy(dst=ktok[...], src=v.ap([[VW, P], [VW * P, nt], [1, GD]],
                                                  offset=r * L * VW + HD + h0 * d))
            if gi == 0 or (tab_rows and ((gi * G) % H == 0 or bh_per % H != 0)):
                # ck = cos, swk = sin with halves swapped, cq / swq = the same * 0.125 (exact, folds the q scale)
                t0 = r * L * d if tab_rows else 0
                ck = nl.ndarray((P, nt, d), dtype=nl.float32, buffer=nl.sbuf)
                sn = nl.ndarray((P, nt, d), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=ck[...], src=qa.ap([[d, P], [d * P, nt], [1, d]], offset=t0))
                nisa.dma_copy(dst=sn[...], src=ka.ap([[d, P], [d * P, nt], [1, d]], offset=t0))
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
            nisa.dma_copy(dst=qtok[...], src=qa.ap([[HD, P], [HD * P, nt], [1, GD]], offset=r * L * HD + h0 * d))
            nisa.dma_copy(dst=ktok[...], src=ka.ap([[HD, P], [HD * P, nt], [1, GD]], offset=r * L * HD + h0 * d))

        # ---- Q^T / K^T ----
        if rt:
            # head-block layout: qt2[e*d + c, pp*L + i] = q[head R*pp + e, token i, dim c]
            qt2_ps = nl.ndarray((P, NB, P), dtype=v.dtype, buffer=nl.psum)
            kt2_ps = nl.ndarray((P, NB, P), dtype=v.dtype, buffer=nl.psum)
            for pp in range(NP):
                for kb in range(nt):
                    j = pp * nt + kb  # column block j*128 of qt2 = token block kb of head block pp
                    nisa.nc_transpose(dst=qt2_ps[:, j, :], data=qtok[:, kb, pp * P:(pp + 1) * P],
                                      engine=nisa.engine.tensor)
                    nisa.nc_transpose(dst=kt2_ps[:, j, :], data=ktok[:, kb, pp * P:(pp + 1) * P],
                                      engine=nisa.engine.tensor)
            qt2 = nl.ndarray((P, NP * L), dtype=v.dtype, buffer=nl.sbuf)
            kt2 = nl.ndarray((P, NP * L), dtype=v.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qt2[...], src=qt2_ps[...], engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=kt2[...], src=kt2_ps[...], engine=nisa.engine.vector)
        else:
            # per-head layout: qt[c, hl*L + i] = q[head hl, token i, dim c]. kb_pertile adds contraction row d:
            # qt[d, :] = 1.0, kt[d, hl*L + j] = kb[r, j] (K = d + 1)
            KA = d + 1 if kbm else d
            qt_ps = nl.ndarray((d, GT, P), dtype=v.dtype, buffer=nl.psum)
            kt_ps = nl.ndarray((d, GT, P), dtype=v.dtype, buffer=nl.psum)
            qt = nl.ndarray((KA, GL), dtype=v.dtype, buffer=nl.sbuf)
            kt = nl.ndarray((KA, GL), dtype=v.dtype, buffer=nl.sbuf)
            if kbm:
                nisa.memset(dst=qt[d:KA, :], value=1.0, engine=nisa.engine.gpsimd)
                nisa.dma_copy(dst=kt.ap([[GL, 1], [L, G], [1, L]], offset=d * GL),
                              src=bnd.ap([[L, 1], [0, G], [1, L]], offset=r * L))
            for hl in range(G):
                for kb in range(nt):
                    j = hl * nt + kb
                    nisa.nc_transpose(dst=qt_ps[:, j, :], data=qtok[:, kb, hl * d:(hl + 1) * d],
                                      engine=nisa.engine.tensor)
                    nisa.nc_transpose(dst=kt_ps[:, j, :], data=ktok[:, kb, hl * d:(hl + 1) * d],
                                      engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=qt[0:d, :], src=qt_ps[...], engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=kt[0:d, :], src=kt_ps[...], engine=nisa.engine.vector)

        # ---- V [128, nt, G*64]: keys on partitions (the PV moving operand), no transpose ----
        vtok = nl.ndarray((P, nt, GD), dtype=v.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=vtok[...], src=v.ap([[VW, P], [VW * P, nt], [1, GD]], offset=r * L * VW + voff + h0 * d))

        o_sb = nl.ndarray((P, nt, G, d), dtype=v.dtype, buffer=nl.sbuf)
        for t in range(nt):
            q0 = t * P
            if rt:
                # one separately allocated PSUM tile per row tile e (head R*pp + e of every block pp)
                s_t = [nl.ndarray((P, NP, SW), dtype=nl.float32, buffer=nl.psum) for _ in range(R)]
                if kacc:
                    # S = kb (rank-1, overwrite) then += Q K^T (row tiles accumulate). One bias matmul covers all NP
                    # blocks of a tile when they are contiguous (SW == L, NP*L <= 512 moving columns), else per block.
                    for e in range(R):
                        s_h = s_t[e]
                        if SW == L and NP * L <= KB_FMAX:
                            dsts = [(s_h[:, :, 0:L].flatten_dims(1, 2), kbt[e * d:e * d + 1, :, :].flatten_dims(1, 2))]
                        else:
                            dsts = [(s_h[:, pp, 0:L], kbt[e * d:e * d + 1, pp, :]) for pp in range(NP)]
                        for s_dst, kb_mv in dsts:
                            nisa.nc_matmul(dst=s_dst, stationary=ones[e * d:e * d + 1, 0:P], moving=kb_mv,
                                           tile_position=(e * d, 0), tile_size=(32, P), accumulate=False)
                for pp in range(NP):
                    c0 = pp * L
                    for e in range(R):
                        nisa.nc_matmul(dst=s_t[e][:, pp, 0:L], stationary=qt2[e * d:(e + 1) * d, c0 + q0:c0 + q0 + P],
                                       moving=kt2[e * d:(e + 1) * d, c0:c0 + L], tile_position=(e * d, 0),
                                       tile_size=(d, P), accumulate=kacc)

                def s_of(hl):
                    return s_t[hl % R][:, hl // R, 0:L]
            else:
                s_ps = nl.ndarray((P, G, SW), dtype=nl.float32, buffer=nl.psum)
                for hl in range(G):
                    c0 = hl * L
                    nisa.nc_matmul(dst=s_ps[:, hl, 0:L], stationary=qt[:, c0 + q0:c0 + q0 + P],
                                   moving=kt[:, c0:c0 + L])

                def s_of(hl):
                    return s_ps[:, hl, 0:L]

            if kbm:
                # S is already masked: negated row max straight from PSUM, one tensor_reduce per S tile
                nmax = nl.ndarray((P, R, NP), dtype=nl.float32, buffer=nl.sbuf) if rt else \
                    nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                if rt:
                    for e in range(R):
                        nisa.tensor_reduce(dst=nmax[:, e, :], op=nl.maximum, data=s_t[e][:, :, 0:L], axis=2,
                                           negate=True)
                else:
                    nisa.tensor_reduce(dst=nmax[...], op=nl.maximum, data=s_ps[:, :, 0:L], axis=2, negate=True)
                if qks != 1.0:
                    # exp(qks*S - qks*max): bias = qks * (-max), fp32
                    nmx = nmax
                    nmax = nl.ndarray(nmx.shape, dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=nmax[...], data=nmx[...], op0=nl.multiply, operand0=qks)

                def nb_of(hl):
                    return nmax[:, hl % R, hl // R:hl // R + 1] if rt else nmax[:, hl:hl + 1]

                def sx_of(hl):
                    return s_of(hl)
            else:
                # mask with the per-query bounds (PSUM read fused) + row max
                sc = nl.ndarray((P, G, L), dtype=nl.float32, buffer=nl.sbuf)
                rmax = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                for hl in range(G):
                    c = bc0 + (hl * nt + t) * 2
                    nisa.range_select(
                        dst=sc[:, hl, :], on_true_tile=s_of(hl),
                        comp_op0=nl.greater_equal, comp_op1=nl.less,
                        bound0=bt[:, c:c + 1], bound1=bt[:, c + 1:c + 2],
                        reduce_op=nl.maximum, reduce_res=rmax[:, hl:hl + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce, range_start=0, on_false_value=_FP32_MIN,
                    )
                nmax = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=nmax[...], data=rmax[...], op0=nl.multiply, operand0=-qks)   # -qks * max

                def nb_of(hl):
                    return nmax[:, hl:hl + 1]

                def sx_of(hl):
                    return sc[:, hl, :]

            # P = exp(qks*S - qks*max) in bf16, fp32 row sums fused (qks = 1 at d = 64: no scale operand)
            p_sb = nl.ndarray((P, G, L), dtype=v.dtype, buffer=nl.sbuf)
            rsum = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
            for hl in range(G):
                if qks != 1.0:
                    nisa.activation(dst=p_sb[:, hl, :], op=nl.exp, data=sx_of(hl), bias=nb_of(hl), scale=qks,
                                    reduce_op=nl.add, reduce_res=rsum[:, hl:hl + 1],
                                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
                else:
                    nisa.activation(dst=p_sb[:, hl, :], op=nl.exp, data=sx_of(hl), bias=nb_of(hl),
                                    reduce_op=nl.add, reduce_res=rsum[:, hl:hl + 1],
                                    reduce_cmd=nisa.reduce_cmd.reset_reduce)

            pt = nl.ndarray((P, GT, P), dtype=v.dtype, buffer=nl.sbuf)
            if GT <= PT_BLOCKS:
                # P^T on the PE: pt[j, hl*nt + b, i] = P[i, hl, 128 b + j]; one bf16 PSUM bank for all GT blocks
                pt_ps = nl.ndarray((P, GT, P), dtype=v.dtype, buffer=nl.psum)
                for hl in range(G):
                    for kb in range(nt):
                        nisa.nc_transpose(dst=pt_ps[:, hl * nt + kb, :], data=p_sb[:, hl, kb * P:(kb + 1) * P],
                                          engine=nisa.engine.tensor)
                if half > 0:
                    nisa.tensor_copy(dst=pt[:, 0:half, :], src=pt_ps[:, 0:half, :], engine=nisa.engine.scalar)
                    nisa.tensor_copy(dst=pt[:, half:GT, :], src=pt_ps[:, half:GT, :], engine=nisa.engine.vector)
                else:
                    nisa.tensor_copy(dst=pt[...], src=pt_ps[...], engine=nisa.engine.vector)
            else:
                # d = 32 with GT > 8: one bank-sized P^T PSUM tile reused for each chunk of 8 blocks (chunk c + 1's
                # transposes wait for chunk c's eviction; keeps the query tile at 4 S + 1 P^T + 1 O = 6 banks),
                # evictions alternate Scalar / Vector
                pt_ps = nl.ndarray((P, PT_BLOCKS, P), dtype=v.dtype, buffer=nl.psum)
                for pc in range(div_ceil(GT, PT_BLOCKS)):
                    b0 = pc * PT_BLOCKS
                    nbk = min(PT_BLOCKS, GT - b0)
                    for j in range(nbk):
                        hl, kb = (b0 + j) // nt, (b0 + j) % nt
                        nisa.nc_transpose(dst=pt_ps[:, j, :], data=p_sb[:, hl, kb * P:(kb + 1) * P],
                                          engine=nisa.engine.tensor)
                    eng = nisa.engine.scalar if pc % 2 == 0 else nisa.engine.vector
                    nisa.tensor_copy(dst=pt[:, b0:b0 + nbk, :], src=pt_ps[:, 0:nbk, :], engine=eng)

            # O = P V, accumulated over key tiles: PSUM [128, G, d] fp32 (1 bank)
            o_ps = nl.ndarray((P, G, d), dtype=nl.float32, buffer=nl.psum)
            for hl in range(G):
                for kb in range(nt):
                    nisa.nc_matmul(dst=o_ps[:, hl, :], stationary=pt[:, hl * nt + kb, :],
                                   moving=vtok[:, kb, hl * d:(hl + 1) * d], accumulate=(kb > 0))

            # normalise by the fp32 row sum, cast to bf16
            rinv = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv[...], data=rsum[...])
            nisa.tensor_tensor(dst=o_sb[:, t, :, :], data1=o_ps[...],
                               data2=rinv.ap(pattern=[[G, P], [1, G], [0, d]], offset=0), op=nl.multiply)

        # store: out[r*L + 128 t + p, (h0 + hl)*64 + c] = o_sb[p, t, hl, c]; one G*64 run per (p, t) on both sides
        nisa.dma_copy(dst=out.ap([[HD, P], [HD * P, nt], [1, GD]], offset=r * L * HD + h0 * d),
                      src=o_sb.ap(pattern=[[nt * GD, P], [GD, nt], [1, GD]], offset=0))
    return out


@_jit
def attn_tt_kernel(q, k, v, bnd):
    """q, k [n, L, H*64] bf16 token-major (q pre-scaled by 0.125); v [n, L, H*64] or the fused projection
    [n, L, 3*H*64] (v read in place from its last H*64 columns); bnd [128, n*H*nt*2] fp32 (pack_bounds layout).
    Returns o [n*L, H*64] bf16 token-major."""
    return _body(q, k, v, bnd)


@_jit
def attn_ttr_kernel(cos, sin, qkv, bnd):
    """Rotary embedding fused: cos / sin [n or 1, L, 64] fp32; qkv [n, L, 3*H*64] bf16 raw projection (not rotated,
    not scaled); bnd as attn_tt_kernel. Returns o [n*L, H*64] bf16 token-major."""
    return _body(cos, sin, qkv, bnd, rope=True)


@_jit
def attn_tt_kbp_kernel(q, k, v, kb):
    """attn_tt_kernel with key-bias masking, per-head K = 65 QK^T ("kb_pertile"); kb [n, L] bf16 (key_bias)."""
    return _body(q, k, v, kb, mask="kb_pertile")


@_jit
def attn_tt_kba_kernel(q, k, v, kb):
    """attn_tt_kernel with key-bias masking, row-tiled QK^T + rank-1 bias accumulate ("kb_accum"); kb [n, L] bf16."""
    return _body(q, k, v, kb, mask="kb_accum")


@_jit
def attn_ttr_kbp_kernel(cos, sin, qkv, kb):
    """attn_ttr_kernel (global layers) with key-bias masking, "kb_pertile"; kb [n, L] bf16."""
    return _body(cos, sin, qkv, kb, rope=True, mask="kb_pertile")


@_jit
def attn_ttr_kba_kernel(cos, sin, qkv, kb):
    """attn_ttr_kernel (global layers) with key-bias masking, "kb_accum"; kb [n, L] bf16."""
    return _body(cos, sin, qkv, kb, rope=True, mask="kb_accum")


@_jit
def attn_tt_d32_kernel(q, k, v, bnd):
    """attn_tt_kernel for head dim 32: q, k [n, L, H*32] bf16 UNSCALED (the kernel applies 32 ** -0.5 in fp32 inside
    the exp); v [n, L, H*32] or qkv [n, L, 3*H*32]; bnd as attn_tt_kernel. Four-head row-tiled QK^T. Returns
    o [n*L, H*32] bf16."""
    return _body(q, k, v, bnd, d=D32)


@_jit
def attn_tt_kbp_d32_kernel(q, k, v, kb):
    """attn_tt_d32_kernel with key-bias masking, per-head K = 33 QK^T ("kb_pertile"); kb [n, L] bf16."""
    return _body(q, k, v, kb, mask="kb_pertile", d=D32)


@_jit
def attn_tt_kba_d32_kernel(q, k, v, kb):
    """attn_tt_d32_kernel with key-bias masking, four-head row-tiled QK^T + rank-1 bias accumulate ("kb_accum")."""
    return _body(q, k, v, kb, mask="kb_accum", d=D32)


KERNELS = {("tt", "bounds"): attn_tt_kernel, ("ttr", "bounds"): attn_ttr_kernel,
           ("tt", "kb_pertile"): attn_tt_kbp_kernel, ("tt", "kb_accum"): attn_tt_kba_kernel,
           ("ttr", "kb_pertile"): attn_ttr_kbp_kernel, ("ttr", "kb_accum"): attn_ttr_kba_kernel,
           ("tt32", "bounds"): attn_tt_d32_kernel, ("tt32", "kb_pertile"): attn_tt_kbp_d32_kernel,
           ("tt32", "kb_accum"): attn_tt_kba_d32_kernel}


# ------------------------------------------------------------------------------------------------ host helpers
def pack_bounds(bmin, bmax):
    """Per-(row, head) bounds bmin / bmax [BH, L, 1] (or [BH, L]) -> the kernel layout bnd [128, BH*nt*2],
    bnd[p, (bh*nt + t)*2 + c] = (bmin, bmax)[c][bh, 128 t + p]. Works on torch tensors and numpy arrays."""
    BH, L = bmin.shape[0], bmin.shape[1]
    nt = L // P
    if hasattr(bmin, "permute"):
        import torch
        b = torch.stack((bmin.reshape(BH, L), bmax.reshape(BH, L)), -1).float()
        return b.reshape(BH, nt, P, 2).permute(2, 0, 1, 3).contiguous().reshape(P, BH * nt * 2)
    b = np.stack((bmin.reshape(BH, L), bmax.reshape(BH, L)), -1).astype(np.float32)
    return np.ascontiguousarray(np.transpose(b.reshape(BH, nt, P, 2), (2, 0, 1, 3))).reshape(P, BH * nt * 2)


def pack_row_bounds(lo, hi, n_heads):
    """Per-query bounds shared by every head of a row, lo / hi [B, L] -> bnd [128, B*H*nt*2] fp32 (the pack_bounds
    layout with bh = r*H + h), built with one broadcast copy (no [B*H, L] intermediate)."""
    import torch
    B, L = lo.shape
    nt = L // P
    b = torch.stack((lo, hi), -1).float().reshape(B, 1, nt, P, 2)
    return b.permute(3, 0, 1, 2, 4).expand(P, B, n_heads, nt, 2).contiguous().reshape(P, B * n_heads * nt * 2)


def key_interval(key_valid):
    """key_valid [B, L] bool (True = real key) -> (lo, hi) fp32 [B]: the first real key and one past the last. Exact for masks whose real keys are contiguous (right or left padding). A row without any real key gets
    [0, 1). Tensor ops only (compiles inside a fullgraph torch.compile)."""
    import torch
    L = key_valid.shape[-1]
    j = torch.arange(L, device=key_valid.device, dtype=torch.float32)
    lo = torch.where(key_valid, j, torch.full_like(j, float(L))).amin(-1)
    hi = torch.where(key_valid, j + 1.0, torch.zeros_like(j)).amax(-1)
    empty = hi <= lo
    return torch.where(empty, torch.zeros_like(lo), lo), torch.where(empty, torch.ones_like(hi), hi)


def row_bounds(key_valid, radius=None):
    """Per-query bounds (lo, hi) [B, L] fp32 from a key-padding mask key_valid [B, L] (bool or 0/1).
    radius None (global attention): every query of row r gets [first real key, last real key + 1).
    radius w (bidirectional sliding window |i - j| <= w): [max(first, i - w), min(last + 1, i + w + 1)); queries whose
    window holds no real key (padding positions far from the text) get [0, 1)."""
    import torch
    kv = key_valid.bool()
    B, L = kv.shape
    first, end = key_interval(kv)
    lo = first[:, None].expand(B, L)
    hi = end[:, None].expand(B, L)
    if radius is None:
        return lo, hi
    i = torch.arange(L, device=kv.device, dtype=torch.float32)[None, :]
    lo = torch.maximum(lo, i - float(radius))
    hi = torch.minimum(hi, i + float(radius + 1))
    empty = hi <= lo
    return torch.where(empty, torch.zeros_like(lo), lo), torch.where(empty, torch.ones_like(hi), hi)


def padding_bounds(attention_mask, n_heads):
    """Key-padding mask attention_mask [B, L] (1 = token, 0 = padding) -> kernel bounds bnd [128, B*H*nt*2] fp32:
    every query of row r attends to [first token, last token + 1) (= [0, len_r) for right padding)."""
    return pack_row_bounds(*row_bounds(attention_mask), n_heads)


def sliding_bounds(attention_mask, n_heads, radius):
    """As padding_bounds for a bidirectional sliding window: query i attends to keys j with |i - j| <= radius inside
    the row's tokens, i.e. [max(0, i - radius), min(len_r, i + radius + 1)) for right padding."""
    return pack_row_bounds(*row_bounds(attention_mask, radius), n_heads)


def key_bias(key_valid, dtype=None):
    """Key-padding mask key_valid [B, L] (bool or 0/1) -> additive key bias kb [B, L]: 0.0 for real keys, KB_NEG for
    padding keys (exact in bf16). A row without any real key keeps key 0 (the [0, 1) rule of row_bounds). Any key
    pattern is exact (no contiguity needed). Tensor ops only (fullgraph-compilable); dtype default bfloat16."""
    import torch
    kv = key_valid.bool()
    first = torch.arange(kv.shape[-1], device=kv.device)[None, :] == 0
    kv = kv | (first & ~kv.any(-1, keepdim=True))
    kb = torch.where(kv, torch.zeros((), dtype=torch.float32, device=kv.device),
                     torch.full((), KB_NEG, dtype=torch.float32, device=kv.device))
    return kb.to(torch.bfloat16 if dtype is None else dtype)


def supported(n_heads, head_dim, seq_len, rope=False):
    """Whether the kernel handles this attention shape (head dim 64, or 32 without the fused rotary embedding)."""
    return (head_dim == D or (head_dim == D32 and not rope)) and n_heads in HEAD_COUNTS and seq_len in SEQ_LENS


# ------------------------------------------------------------------------------------------------ torch reference
def rope_ref(qkv, cos, sin, n_heads, scale=QSCALE):
    """Torch reference of the fused rotary embedding: qkv [n, L, 3*H*D]; cos / sin [n or 1, L, D] fp32.
    Returns q (rotated, scaled), k (rotated) [n, L, H*D] in qkv's dtype; fp32 math, one rounding."""
    import torch
    n, L = qkv.shape[0], qkv.shape[1]
    hd = qkv.shape[-1] // (3 * n_heads)
    x = qkv.reshape(n, L, 3, n_heads, hd)
    c, s = cos.float()[:, :, None, :], sin.float()[:, :, None, :]

    def rot(t):
        return torch.cat((-t[..., hd // 2:], t[..., :hd // 2]), -1)

    qf, kf = x[:, :, 0].float(), x[:, :, 1].float()
    q = ((qf * c + rot(qf) * s) * scale).to(qkv.dtype)
    k = (kf * c + rot(kf) * s).to(qkv.dtype)
    return q.reshape(n, L, -1), k.reshape(n, L, -1)


def attn_ref(q, k, v, lo, hi, n_heads, scale=1.0):
    """Torch reference of attn_tt on token-major tensors, any head count and head dim. q (pre-scaled, or unscaled with
    ``scale`` = the score scale, as the head-dim-32 kernel takes it), k, v [n, L, H*Dh]; lo / hi [n, L] per-query key
    bounds shared by every head. fp32 scores (times ``scale``) and softmax; returns [n, L, H*Dh] in v's dtype."""
    import torch
    n, L = q.shape[0], q.shape[1]
    hd = q.shape[-1] // n_heads

    def hm(x):
        return x.reshape(n, L, n_heads, hd).transpose(1, 2).float()

    s = torch.matmul(hm(q), hm(k).transpose(-1, -2))
    if scale != 1.0:
        s = s * scale
    j = torch.arange(L, device=q.device, dtype=torch.float32)[None, None, None, :]
    allowed = (j >= lo[:, None, :, None]) & (j < hi[:, None, :, None])
    s = s.masked_fill(~allowed, float("-inf"))
    o = torch.matmul(torch.softmax(s, -1), hm(v))
    return o.transpose(1, 2).reshape(n, L, n_heads * hd).to(v.dtype)


def attn_ref_kb(q, k, v, kb, n_heads, scale=1.0):
    """Torch reference of the key-bias variants: as attn_ref with s += kb[r, j] ([n, L], key_bias) instead of bounds
    (scale multiplies q k^T + kb: the kernel's order; padding keys stay at ~scale*KB_NEG -> exp = 0)."""
    import torch
    n, L = q.shape[0], q.shape[1]
    hd = q.shape[-1] // n_heads

    def hm(x):
        return x.reshape(n, L, n_heads, hd).transpose(1, 2).float()

    s = torch.matmul(hm(q), hm(k).transpose(-1, -2)) + kb.float()[:, None, None, :]
    if scale != 1.0:
        s = s * scale
    o = torch.matmul(torch.softmax(s, -1), hm(v))
    return o.transpose(1, 2).reshape(n, L, n_heads * hd).to(v.dtype)


# ------------------------------------------------------------------------------------------------ torch ops
_OPS = {}


def mask_mode():
    """The masking variant selected by INFINITY_NEURON_ATTN_MASK: "kb_accum" (default), "bounds" or "kb_pertile".
    kb_accum (the default) was never slower than bounds on Trainium2 in our measurements."""
    mode = os.environ.get("INFINITY_NEURON_ATTN_MASK", "kb_accum").strip() or "kb_accum"
    if mode not in MASK_MODES:
        raise ValueError("INFINITY_NEURON_ATTN_MASK must be one of %s, got %r" % (MASK_MODES, mode))
    return mode


_OP_SUFFIX = {"bounds": "", "kb_pertile": "_kbp", "kb_accum": "_kba"}


def register_ops():
    """Register the kernels as torch custom ops: ``infinity_neuron::attn_tt`` / ``attn_ttr`` (bounds) and
    ``attn_tt_kbp`` / ``attn_ttr_kbp`` / ``attn_tt_kba`` / ``attn_ttr_kba`` (key-bias variants), and the head-dim-32
    ``attn_tt32`` / ``attn_tt32_kbp`` / ``attn_tt32_kba``; keys of the returned dict are "tt", "ttr", "tt_kbp", ...,
    "tt32", "tt32_kbp", "tt32_kba". Needs nki and torch-neuronx; idempotent. Call it before tracing (not inside a
    compiled region)."""
    if _OPS:
        return _OPS
    import torch
    from torch_neuronx import nki_op
    from torch_neuronx.nki_hop import wrap_nki

    wrapped = {key: wrap_nki(kernel) for key, kernel in KERNELS.items()}
    if any(w is None for w in wrapped.values()):
        raise ImportError("torch_neuronx.nki_hop.wrap_nki is unavailable")

    def grid(bh):
        lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1") or "1")
        return (lnc,) if (lnc > 1 and bh % lnc == 0) else ()

    # nki_op infers the op schema from real annotations: this module must not use `from __future__ import annotations`
    def make_tt(fwd, name, d=D):
        @nki_op("infinity_neuron::" + name, mutates_args={})
        def attn_tt_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
            """q, k [n, L, H*d] bf16 (q pre-scaled at d = 64, unscaled at d = 32); v [n, L, H*d] or qkv
            [n, L, 3*H*d]; bnd fp32 bounds or kb [n, L] bf16. -> [n*L, H*d]."""
            return fwd[grid(q.shape[0] * (q.shape[-1] // d))](q, k, v, bnd)
        return attn_tt_op

    def make_ttr(fwd, name):
        @nki_op("infinity_neuron::" + name, mutates_args={})
        def attn_ttr_op(cos: torch.Tensor, sin: torch.Tensor, qkv: torch.Tensor, bnd: torch.Tensor) -> torch.Tensor:
            """cos / sin [n or 1, L, 64] fp32; qkv [n, L, 3*H*64] bf16 raw projection; bnd fp32 bounds or kb
            [n, L] bf16. -> [n*L, H*64]."""
            return fwd[grid(qkv.shape[0] * (qkv.shape[-1] // (3 * D)))](cos, sin, qkv, bnd)
        return attn_ttr_op

    for (kind, mode), fwd in wrapped.items():
        name = "attn_" + kind + _OP_SUFFIX[mode]
        if kind == "ttr":
            _OPS[kind + _OP_SUFFIX[mode]] = make_ttr(fwd, name)
        else:
            _OPS[kind + _OP_SUFFIX[mode]] = make_tt(fwd, name, D32 if kind == "tt32" else D)
    return _OPS


def _row_chunks(n, L, n_heads):
    """Whole-row call boundaries with <= MAX_TILES query tiles per call."""
    rows = max(1, MAX_TILES // (L // P) // n_heads)
    return [(s, min(s + rows, n)) for s in range(0, n, rows)]


def _tt_kind(q, n_heads):
    """"tt" (head dim 64) or "tt32" (head dim 32) from q's width."""
    hd = q.shape[-1] // n_heads
    if hd not in HEAD_DIMS:
        raise ValueError("attn_tt supports head dim 32 or 64, got %d" % hd)
    return "tt" if hd == D else "tt32"


def attn_tt(q, k, v, lo, hi, n_heads):
    """Token-major attention through the kernel. q, k [n, L, H*d] bf16 (d = 64: q pre-scaled by 0.125; d = 32: q
    unscaled, the kernel applies 32 ** -0.5); v [n, L, H*d] or the fused projection [n, L, 3*H*d]; lo / hi [n, L]
    per-query bounds (row_bounds). Returns [n, L, H*d] bf16."""
    import torch
    op = register_ops()[_tt_kind(q, n_heads)]
    n, L = q.shape[0], q.shape[1]
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    parts = [op(q[s:e], k[s:e], v[s:e], pack_row_bounds(lo[s:e], hi[s:e], n_heads))
             for s, e in _row_chunks(n, L, n_heads)]
    o = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
    return o.reshape(n, L, -1)


def attn_ttr(qkv, cos, sin, lo, hi, n_heads):
    """Rotary embedding + attention through the kernel. qkv [n, L, 3*H*64] bf16 raw projection; cos / sin
    [n or 1, L, 64] (any float dtype; used as fp32 values); lo / hi [n, L]. Returns [n, L, H*64] bf16."""
    import torch
    op = register_ops()["ttr"]
    n, L = qkv.shape[0], qkv.shape[1]
    qkv = qkv.contiguous()
    cos, sin = cos.float().contiguous(), sin.float().contiguous()
    shared = cos.shape[0] == 1
    parts = [op(cos if shared else cos[s:e], sin if shared else sin[s:e], qkv[s:e],
                pack_row_bounds(lo[s:e], hi[s:e], n_heads))
             for s, e in _row_chunks(n, L, n_heads)]
    o = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
    return o.reshape(n, L, -1)


def attn_tt_kb(q, k, v, kb, n_heads, mode="kb_accum"):
    """attn_tt with key-bias masking (global / key-padding attention). kb [n, L] (key_bias; cast to v's dtype);
    mode "kb_pertile" or "kb_accum"; head dim 64 (q pre-scaled) or 32 (q unscaled). Returns [n, L, H*d] bf16."""
    import torch
    op = register_ops()[_tt_kind(q, n_heads) + _OP_SUFFIX[mode]]
    n, L = q.shape[0], q.shape[1]
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    kb = kb.to(v.dtype).contiguous()
    parts = [op(q[s:e], k[s:e], v[s:e], kb[s:e]) for s, e in _row_chunks(n, L, n_heads)]
    o = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
    return o.reshape(n, L, -1)


def attn_ttr_kb(qkv, cos, sin, kb, n_heads, mode="kb_accum"):
    """attn_ttr with key-bias masking (ModernBERT global layers). kb [n, L] (key_bias). Returns [n, L, H*64] bf16."""
    import torch
    op = register_ops()["ttr" + _OP_SUFFIX[mode]]
    n, L = qkv.shape[0], qkv.shape[1]
    qkv = qkv.contiguous()
    cos, sin = cos.float().contiguous(), sin.float().contiguous()
    kb = kb.to(qkv.dtype).contiguous()
    shared = cos.shape[0] == 1
    parts = [op(cos if shared else cos[s:e], sin if shared else sin[s:e], qkv[s:e], kb[s:e])
             for s, e in _row_chunks(n, L, n_heads)]
    o = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
    return o.reshape(n, L, -1)
