# source: build/torch-neuron/attn_block_kernel.py (https://huggingface.co/kernels/jburtoft/gte-encoder-neuron-kernels,
#   Apache-2.0, same author); modified: RoPE optional (rope=False: natural head layout, no lane permutation, no rotary
#   work); key-padding bias for rope=False via the row-tiled head-pair QK^T + rank-1 bias matmul of attn_short.py
#   ("kb_accum", same author); L <= 512 only; no LNC query split; per-head S stride padded to a PSUM bank at L = 384;
#   explicit PSUM accumulate flags.
"""Fused BERT-style attention block (BertAttention = BertSelfAttention + BertSelfOutput, also RoBERTa / XLM-R):

    q = (x Wq^T + bq) / 8,  k = x Wk^T + bk,  v = x Wv^T + bv      12 (any even count) heads of D = 64
    a = softmax(q k^T + kb) v                                       kb [B, L]: 0 real key, KB_NEG padding key
    y = LayerNorm(x + a Wo^T + bo) * g + b

Inputs (bf16 unless noted; weights packed once on the host, see fused_block.pack_block):
  x     [B*L, H]          layer input, token-major
  wqk   [H, 2*H]          [Wq^T / 8 | Wk^T]  (rope kernel: lane-permuted, see below)
  bqk   [128, 2*H/128]    [bq / 8 | bk] fp32, one column per 128-feature group (bqk[p, c] = bias[128 c + p])
  wv    [H, H] = Wv^T;  bv [128, H] fp32 broadcast
  wo    [H, H] = Wo^T;  bo [128, H] fp32 broadcast
  g, b  [128, H]          LayerNorm weight / bias, fp32 broadcast
  kb    [B, L]            additive key bias in bf16 (0 / KB_NEG = -32768, exact in bf16)
  cs    [2, 128, L]       (attn_block_rope_kernel only) cos / sin per permuted lane, fp32
Output y [B*L, H] bf16.  1/8 = 1/sqrt(64) is a power of two: folding it into Wq / bq is exact.

Per projection pass of SP sequences (SP = 512 // L: 4 at L = 128, 2 at 256, 1 at 384 / 512; LW = SP*L <= 512 is the
projection moving width; sequences are split across launch-grid programs):
  x rows -> xr [128, ntw, H] (kept for the residual), xb = x + bo (fp32), x^T [128, H/128, LW] (DMA transpose).
  Q / K projection, feature-major: per 128-feature group c, PSUM [128, LW] = sum_kt wqk[kt, c]^T x^T[kt]; ONE ScalarE
  eviction adds the bias -> bf16.
  V projection, token-major: va [128, ntw, NH, 65] = x Wv^T + bv with a ones column (the PV matmul then also gives
  the softmax row sums).
  Per 128-query tile, per group of G heads:
    rope=False (BERT): natural layout. Feature group c holds heads 2c (partitions 0-63) and 2c+1 (64-127), which is
      exactly the head-pair layout of the row-tiled QK^T: per head pair, two concurrent K = 64 row-tile matmuls
      (tile_position (0, 0) / (64, 0)) into s_ev / s_od, each preceded (accumulate=False) by one rank-1 matmul that
      writes kb (ones row x kb row, at partitions 0 / 64), so S = kb + q k^T comes masked out of PSUM. No RoPE, no
      lane permutation, no head copies.
    rope=True (NewBERT / gte, kept from the source): lane-permuted groups, RoPE on Vector / GpSimd, per-head copies
      into qa / ka [65, NH, LW] (row 64: ones / kb), one K = 65 matmul per head.
    then: negated row max (tensor_reduce from PSUM), P = exp(S - max) bf16 (ScalarE, PSUM read), P^T by one DMA
    transpose per head group, O = P^T' va (accumulated over key tiles, column 64 = row sum), o = O[:, :64] / O[:, 64].
  o^T (PE transposes), o_proj (2 PSUM chunks of <= 512 columns), s = o_proj + xb (fp32), bn_stats / bn_aggr.
  Deferred LayerNorm epilogue once per pass (one rsqrt for the pass: the ScalarE switches exp <-> rsqrt tables once):
  u = (s - mean) * g (fp32), v = u * rstd (bf16), y = v + b (DMA-engine add while writing HBM).

Head groups G (even, NH % G == 0, (G/2) * SW <= 512 fp32 so each S half is one PSUM bank, G*65*4 <= 2 KiB for O):
  NH = 12: L = 128 G = 6, L = 256 G = 4, L = 384 / 512 G = 2.  SW = per-head S stride (L, or 512 at L = 384 so no
  head's slice crosses a bank boundary).
Limits: D = 64, H % 128 == 0 (even head count), L % 128 == 0, L <= 512, B % programs == 0, right or arbitrary
key padding (key bias), inference only.

Head dim 32 (attn_block_d32_kernel, rope=False only; bge-small / MiniLM: 12 heads x 32, H = 384): d is a trace-time
constant of _body (d in {32, 64}, R = 128 // d heads per 128-feature group).
  * Feature group c of the natural-order Q / K projections holds FOUR heads 4c + e at partitions 32e..32e+31, which is
    the four-head row-tiled QK^T layout: per head block, four K = 32 row-tile matmuls (tile_position (32e, 0),
    tile_size (32, 128)) into four separately allocated PSUM tiles s_t[e] (NCC_IGCA078: a row tile never writes
    partitions 32-127 of a shared 128-partition tile), each preceded by one rank-1 kb matmul (ones / kb rows at
    partition 32e).
  * 32 ** -0.5 is not a power of two: pack_block(..., scale=1.0) keeps Wq / bq unscaled and the kernel applies the
    scale in fp32 inside the exp: P = exp(scale*S - scale*max) (negated max from PSUM times scale, activation
    scale=32 ** -0.5). Padding keys: scale*(s + KB_NEG) ~ -5792 -> exp = 0.0.
  * Head groups G (multiple of 4, NH % G == 0, (G/4) * SW <= 512, G * 33 * 4 <= 2 KiB): NH = 12: L = 128 G = 12,
    L = 256 / 384 / 512 G = 4. PSUM per query tile: 4 S tiles (1 bank each) + O [128, G, 33] fp32 (1 bank).
  * V / O tiles are [128, 32] per head (va [128, ntw, NH, 33]); PV contracts over the 128 keys, unchanged.
The D = 64 kernels trace the same instruction sequence as before the head-dim generalisation.
"""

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
D32 = 32
FMAX = 512
LMAX = 512
PSUM_BANK = 2048        # bytes per partition per PSUM bank
KB_NEG = -32768.0       # padding-key bias (score units): -2 ** 15, exact in bf16


def kernel_assert(condition, error_text):
    """Assert with an NKI-formatted error message."""
    assert condition, "[NCC_INKI016] Kernel validation exception: %s" % error_text


def div_ceil(a, b):
    return (a + b - 1) // b


def s_width(L):
    """Per-head column stride of the fp32 S PSUM tiles: L when it divides a bank (128 / 256 / 512 columns), else 512
    (L = 384: padded so no head's slice crosses a bank boundary)."""
    return L if (PSUM_BANK // 4) % L == 0 else PSUM_BANK // 4


def head_group(NH, L, d=D):
    """Heads per softmax group: the largest even G with NH % G == 0, (G/2) * s_width(L) <= 512 (each S half of the
    head-pair layout, or half of the per-head S tile, is <= one bank) and G * 65 * 4 <= 2 KiB (PV output in one
    bank: a matmul cannot write across banks). ``d`` = 32: multiples of R = 4 (one head block per row-tile tile
    column block), (G/4) * s_width(L) <= 512 and G * 33 * 4 <= 2 KiB."""
    sw = s_width(L)
    R = P // d
    best = R
    for g in range(R, NH + 1, R):
        if NH % g == 0 and (g // R) * sw <= PSUM_BANK // 4 and g * (d + 1) * 4 <= PSUM_BANK:
            best = g
    return best


def passes(L, Bp):
    """Sequences per projection pass: SP * L <= 512 (the moving width), at most 4, dividing Bp."""
    sp = max(1, min(4, FMAX // L))
    while Bp % sp != 0:
        sp -= 1
    return sp


def _ln_finish(s_sb, mean, rstd, ga, be, y_hbm, row0, H, dt):
    u_sb = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=u_sb, data=s_sb, op0=nl.subtract, operand0=mean, op1=nl.multiply, operand1=ga)
    v_sb = nl.ndarray((P, H), dtype=dt, buffer=nl.sbuf)
    nisa.activation(dst=v_sb, op=nl.copy, data=u_sb, scale=rstd)
    nisa.dma_compute(dst=y_hbm[nl.ds(row0, P), 0:H], srcs=[v_sb, be], reduce_op=nl.add)


def _body(x_hbm, wqk_hbm, bqk_hbm, wv_hbm, bv_hbm, wo_hbm, bo_hbm, g_hbm, b_hbm, kb_hbm, cs_hbm, eps, rope, d=D):
    kernel_assert(d == D or (d == D32 and not rope), "head dim must be 64, or 32 without RoPE")
    NR, H = x_hbm.shape
    B, L = kb_hbm.shape
    NH = H // d
    half = D // 2
    quad = P // half                       # rope: heads per 128-lane group (4)
    NQ = NH // quad                        # rope: lane groups per parity
    RT = P // d                            # heads per 128-feature group (row tiles of the QK^T): 2, or 4 at d = 32
    qks = 1.0 if d == D else float(d) ** -0.5   # score scale applied in the exp (d = 64: folded into Wq / bq)
    kernel_assert(NH * d == H and H % P == 0, "H must be a multiple of 128 (whole heads)")
    kernel_assert(NR == B * L, "x must be [B*L, H] with kb [B, L]")
    kernel_assert(L % P == 0 and L <= LMAX, "needs L % 128 == 0 and L <= 512")
    kernel_assert(tuple(wqk_hbm.shape) == (H, 2 * H), "wqk must be [H, 2H]")
    kernel_assert(tuple(bqk_hbm.shape) == (P, 2 * H // P), "bqk must be [128, 2H/128]")
    kernel_assert(tuple(wv_hbm.shape) == (H, H) and tuple(wo_hbm.shape) == (H, H), "wv / wo must be [H, H]")
    kernel_assert(kb_hbm.dtype == x_hbm.dtype, "kb must have the activation dtype")
    if rope:
        kernel_assert(NH % quad == 0, "rope needs a head count divisible by 4")
        kernel_assert(tuple(cs_hbm.shape) == (2, P, L), "cs must be [2, 128, L]")
    if nl.program_ndim() > 0:
        n_prog = nl.num_programs(0)
        pid = nl.program_id(0)
    else:
        n_prog = 1
        pid = 0
    kernel_assert(B % n_prog == 0, "batch must divide the launch grid")
    Bp = B // n_prog
    n_k = H // P                           # contraction tiles over H (= feature groups of one projection)
    nt = L // P                            # token tiles per sequence
    G = head_group(NH, L, d)
    NG = NH // G
    NPg = G // RT                          # head blocks (pairs, or quads at d = 32) per group (rope=False)
    SW = s_width(L)
    n_ko = div_ceil(H, FMAX)
    fmax = nl.tile_size.bn_stats_fmax
    n_ch = div_ceil(H, fmax)
    kernel_assert(H % n_ch == 0, "H must split into equal bn_stats chunks")
    csz = H // n_ch
    dt = x_hbm.dtype
    SP = passes(L, Bp)
    LW = L * SP                            # projection moving width (<= 512)
    ntw = nt * SP                          # token tiles per pass

    y_hbm = nl.ndarray((NR, H), dtype=dt, buffer=nl.shared_hbm)

    # ---------------- resident weights / constants ----------------
    wqk = nl.ndarray((P, n_k, 2 * H), dtype=wqk_hbm.dtype, buffer=nl.sbuf)
    wv = nl.ndarray((P, n_k, H), dtype=wv_hbm.dtype, buffer=nl.sbuf)
    wo = nl.ndarray((P, n_k, H), dtype=wo_hbm.dtype, buffer=nl.sbuf)
    for kt in range(n_k):
        nisa.dma_copy(dst=wqk[:, kt, :], src=wqk_hbm[kt * P:(kt + 1) * P, 0:2 * H])
        nisa.dma_copy(dst=wv[:, kt, :], src=wv_hbm[kt * P:(kt + 1) * P, 0:H])
        nisa.dma_copy(dst=wo[:, kt, :], src=wo_hbm[kt * P:(kt + 1) * P, 0:H])
    bqk = nl.ndarray((P, 2 * n_k), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bqk, src=bqk_hbm[0:P, 0:2 * n_k])
    bv = nl.ndarray((P, H), dtype=bv_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=bv, src=bv_hbm[0:P, 0:H])
    bo = nl.ndarray((P, H), dtype=bo_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=bo, src=bo_hbm[0:P, 0:H])
    ga = nl.ndarray((P, H), dtype=g_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=ga, src=g_hbm[0:P, 0:H])
    be = nl.ndarray((P, H), dtype=b_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=be, src=b_hbm[0:P, 0:H])
    eps_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_sb, value=eps)
    if rope:
        cos_t = nl.ndarray((P, L), dtype=nl.float32, buffer=nl.sbuf)
        sin_t = nl.ndarray((P, L), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cos_t, src=cs_hbm[0, 0:P, 0:L])
        nisa.dma_copy(dst=sin_t, src=cs_hbm[1, 0:P, 0:L])
        cosw = nl.ndarray((P, LW), dtype=dt, buffer=nl.sbuf)
        sinw = nl.ndarray((P, LW), dtype=dt, buffer=nl.sbuf)
        for sp in range(SP):
            nisa.tensor_copy(dst=cosw[:, sp * L:(sp + 1) * L], src=cos_t)
            nisa.tensor_copy(dst=sinw[:, sp * L:(sp + 1) * L], src=sin_t)
    else:
        # rows e*d (0 / 64, or 0 / 32 / 64 / 96) are the stationary operands of the rank-1 key-bias matmuls of the
        # row tiles (a row-tiled matmul reads its operands at SBUF partition tile_position[0])
        ones = nl.ndarray((P, P), dtype=dt, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)

    for bi in range(Bp // SP):
        bseq = pid * Bp + bi * SP
        r0 = bseq * L

        # ---------------- x rows, x + bo, x^T ----------------
        xr = nl.ndarray((P, ntw, H), dtype=dt, buffer=nl.sbuf)
        xb = nl.ndarray((P, ntw, H), dtype=nl.float32, buffer=nl.sbuf)
        xT = nl.ndarray((P, n_k, LW), dtype=dt, buffer=nl.sbuf)
        for t in range(ntw):
            nisa.dma_copy(dst=xr[:, t, :], src=x_hbm[nl.ds(r0 + t * P, P), 0:H])
            nisa.tensor_tensor(dst=xb[:, t, :], data1=xr[:, t, :], data2=bo, op=nl.add, engine=nisa.engine.gpsimd)
            for kt in range(n_k):
                nisa.dma_transpose(dst=xT[:, kt, t * P:(t + 1) * P], src=xr[:, t, kt * P:(kt + 1) * P])

        if rope:
            # ---------------- Q/K projection + bias + RoPE -> qa / ka [65, NH, LW] (source kernel) ----------------
            qa = nl.ndarray((D + 1, NH, LW), dtype=dt, buffer=nl.sbuf)
            ka = nl.ndarray((D + 1, NH, LW), dtype=dt, buffer=nl.sbuf)
            nisa.memset(dst=qa[D:D + 1, :, :], value=1.0, engine=nisa.engine.gpsimd)
            for sp in range(SP):
                nisa.dma_copy(dst=ka[D:D + 1, :, sp * L:(sp + 1) * L],
                              src=kb_hbm.ap(pattern=[[L, 1], [0, NH], [1, L]], offset=(bseq + sp) * L))
            for qk in range(2):
                dst_t = qa
                if qk == 1:
                    dst_t = ka
                for j in range(NQ):
                    pr = []
                    for par in range(2):
                        gi = (qk * NQ + j) * 2 + par
                        ps = nl.ndarray((P, LW), dtype=nl.float32, buffer=nl.psum)
                        for kt in range(n_k):
                            nisa.nc_matmul(dst=ps, stationary=wqk[:, kt, gi * P:(gi + 1) * P], moving=xT[:, kt, :],
                                           accumulate=(kt > 0))
                        pt = nl.ndarray((P, LW), dtype=dt, buffer=nl.sbuf)
                        nisa.activation(dst=pt, op=nl.copy, data=ps, bias=bqk[:, gi:gi + 1])
                        pr.append(pt)
                    lo = pr[0]
                    hi = pr[1]
                    a0 = nl.ndarray((P, LW), dtype=dt, buffer=nl.sbuf)
                    t0 = nl.ndarray((P, LW), dtype=dt, buffer=nl.sbuf)
                    a1 = nl.ndarray((P, LW), dtype=dt, buffer=nl.sbuf)
                    t1 = nl.ndarray((P, LW), dtype=dt, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=a0, data1=lo, data2=cosw, op=nl.multiply)
                    nisa.tensor_tensor(dst=t0, data1=hi, data2=sinw, op=nl.multiply, engine=nisa.engine.vector)
                    nisa.tensor_tensor(dst=a1, data1=hi, data2=cosw, op=nl.multiply)
                    nisa.tensor_tensor(dst=t1, data1=lo, data2=sinw, op=nl.multiply, engine=nisa.engine.vector)
                    r_lo = nl.ndarray((P, LW), dtype=dt, buffer=nl.sbuf)
                    r_hi = nl.ndarray((P, LW), dtype=dt, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=r_lo, data1=a0, data2=t0, op=nl.subtract)
                    nisa.tensor_tensor(dst=r_hi, data1=a1, data2=t1, op=nl.add)
                    # per-head engine copies into the head-major layout (a single strided DMA spanning several
                    # 32-partition blocks matches in nki.simulate but copies only the first block on trn2)
                    for bq in range(quad):
                        h = j * quad + bq
                        rr = bq * half
                        nisa.tensor_copy(dst=dst_t[0:half, h, :], src=r_lo[rr:rr + half, :],
                                         engine=nisa.engine.scalar)
                        nisa.tensor_copy(dst=dst_t[half:D, h, :], src=r_hi[rr:rr + half, :],
                                         engine=nisa.engine.unknown)
        else:
            # ---------------- Q/K projection + bias, natural layout -> qT / kT [128, H/128, LW] ----------------
            # qT[e*d + c, gp, i] = q[token i, head RT gp + e, dim c]: the head-block layout of the row-tiled QK^T
            qT = nl.ndarray((P, n_k, LW), dtype=dt, buffer=nl.sbuf)
            kT = nl.ndarray((P, n_k, LW), dtype=dt, buffer=nl.sbuf)
            for qk in range(2):
                dst_t = qT
                if qk == 1:
                    dst_t = kT
                for c in range(n_k):
                    gi = qk * n_k + c
                    ps = nl.ndarray((P, LW), dtype=nl.float32, buffer=nl.psum)
                    for kt in range(n_k):
                        nisa.nc_matmul(dst=ps, stationary=wqk[:, kt, gi * P:(gi + 1) * P], moving=xT[:, kt, :],
                                       accumulate=(kt > 0))
                    nisa.activation(dst=dst_t[:, c, :], op=nl.copy, data=ps, bias=bqk[:, gi:gi + 1])
            # key bias rows (partitions e*d) per sequence, replicated over the NPg head blocks of a group
            kbts = []
            for sp in range(SP):
                kbt = nl.ndarray((P, NPg, L), dtype=dt, buffer=nl.sbuf)
                for e in range(RT):
                    nisa.dma_copy(dst=kbt[e * d:e * d + 1, :, :],
                                  src=kb_hbm.ap(pattern=[[L, 1], [0, NPg], [1, L]], offset=(bseq + sp) * L))
                kbts.append(kbt)

        # ---------------- V projection (token-major) + bias -> va [128, ntw, NH, d + 1] ----------------
        va = nl.ndarray((P, ntw, NH, d + 1), dtype=dt, buffer=nl.sbuf)
        nisa.memset(dst=va[:, :, :, d:d + 1], value=1.0, engine=nisa.engine.gpsimd)
        for t in range(ntw):
            for ko in range(n_ko):
                k0 = ko * FMAX
                nk = min(FMAX, H - k0)
                hv = nk // d
                pv = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                for kt in range(n_k):
                    nisa.nc_matmul(dst=pv[:, 0:nk], stationary=xT[:, kt, t * P:(t + 1) * P],
                                   moving=wv[:, kt, k0:k0 + nk], accumulate=(kt > 0))
                h0 = k0 // d
                nisa.tensor_tensor(dst=va[:, t, h0:h0 + hv, 0:d], data1=pv[:, 0:nk], data2=bv[:, k0:k0 + nk],
                                   op=nl.add)

        # ---------------- attention + o_proj + residual + LN stats, per query tile ----------------
        s_all = nl.ndarray((P, ntw, H), dtype=nl.float32, buffer=nl.sbuf)
        mv_all = nl.ndarray((P, ntw, 2), dtype=nl.float32, buffer=nl.sbuf)
        for qi in range(ntw):
            sp = qi // nt
            qt = qi % nt
            c0 = sp * L                            # column offset of this sequence in the projections
            t_off = sp * nt                        # token-tile offset of this sequence in va
            qcol = c0 + qt * P                     # query column start
            o_sb = nl.ndarray((P, H), dtype=dt, buffer=nl.sbuf)
            for gg in range(NG):
                if rope:
                    S = nl.ndarray((P, G, SW), dtype=nl.float32, buffer=nl.psum)
                    for hl in range(G):
                        h = gg * G + hl
                        nisa.nc_matmul(dst=S[:, hl, 0:L], stationary=qa[0:D + 1, h, nl.ds(qcol, P)],
                                       moving=ka[0:D + 1, h, c0:c0 + L])
                    negmax = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=negmax, op=nl.maximum, data=S[:, :, 0:L], axis=2, negate=True)

                    s_views = [S[:, hl, 0:L] for hl in range(G)]
                    nb_views = [negmax[:, hl:hl + 1] for hl in range(G)]
                else:
                    # one separately allocated PSUM tile per row tile e (head RT*pp + e of every block pp)
                    s_t = []
                    for e in range(RT):
                        s_t.append(nl.ndarray((P, NPg, SW), dtype=nl.float32, buffer=nl.psum))
                    kbt = kbts[sp]
                    # S = kb (rank-1, overwrite), then += q k^T (row tiles accumulate). One bias matmul covers all
                    # NPg blocks of a tile when they are contiguous (SW == L, NPg*L <= 512 moving columns).
                    for e in range(RT):
                        s_h = s_t[e]
                        if SW == L and NPg * L <= FMAX:
                            nisa.nc_matmul(dst=s_h[:, :, 0:L].flatten_dims(1, 2), stationary=ones[e * d:e * d + 1, 0:P],
                                           moving=kbt[e * d:e * d + 1, :, :].flatten_dims(1, 2),
                                           tile_position=(e * d, 0), tile_size=(32, P), accumulate=False)
                        else:
                            for pp in range(NPg):
                                nisa.nc_matmul(dst=s_h[:, pp, 0:L], stationary=ones[e * d:e * d + 1, 0:P],
                                               moving=kbt[e * d:e * d + 1, pp, :],
                                               tile_position=(e * d, 0), tile_size=(32, P), accumulate=False)
                    for pp in range(NPg):
                        gp = gg * NPg + pp             # head block = 128-feature group of the projections
                        for e in range(RT):
                            nisa.nc_matmul(dst=s_t[e][:, pp, 0:L], stationary=qT[e * d:(e + 1) * d, gp, nl.ds(qcol, P)],
                                           moving=kT[e * d:(e + 1) * d, gp, c0:c0 + L], tile_position=(e * d, 0),
                                           tile_size=(d, P), accumulate=True)
                    nmax = nl.ndarray((P, RT, NPg), dtype=nl.float32, buffer=nl.sbuf)
                    for e in range(RT):
                        nisa.tensor_reduce(dst=nmax[:, e, :], op=nl.maximum, data=s_t[e][:, :, 0:L], axis=2,
                                           negate=True)
                    if qks != 1.0:
                        # exp(qks*S - qks*max): bias = qks * (-max), fp32
                        nmx = nmax
                        nmax = nl.ndarray((P, RT, NPg), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=nmax, data=nmx, op0=nl.multiply, operand0=qks)

                    s_views = []
                    nb_views = []
                    for hl in range(G):
                        s_views.append(s_t[hl % RT][:, hl // RT, 0:L])
                        nb_views.append(nmax[:, hl % RT, hl // RT:hl // RT + 1])

                Pm = nl.ndarray((P, G, L), dtype=dt, buffer=nl.sbuf)
                for hl in range(G):
                    if qks != 1.0:
                        nisa.activation(dst=Pm[:, hl, :], op=nl.exp, data=s_views[hl], bias=nb_views[hl], scale=qks)
                    else:
                        nisa.activation(dst=Pm[:, hl, :], op=nl.exp, data=s_views[hl], bias=nb_views[hl])
                PT = nl.ndarray((P, G, nt, P), dtype=dt, buffer=nl.sbuf)
                nisa.dma_transpose(dst=PT.ap(pattern=[[G * L, P], [1, 1], [P, G * nt], [1, P]], offset=0),
                                   src=Pm.ap(pattern=[[G * L, P], [1, 1], [P, G * nt], [1, P]], offset=0))
                O = nl.ndarray((P, G, d + 1), dtype=nl.float32, buffer=nl.psum)
                for hl in range(G):
                    h = gg * G + hl
                    for kt in range(nt):
                        nisa.nc_matmul(dst=O[:, hl, :], stationary=PT[:, hl, kt, :], moving=va[:, t_off + kt, h, :],
                                       accumulate=(kt > 0))
                rs = nl.ndarray((P, G, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rs, data=O[:, :, d:d + 1])
                o3 = o_sb[:, gg * G * d:(gg + 1) * G * d].reshape((P, G, d))
                nisa.tensor_tensor(dst=o3, data1=O[:, :, 0:d], data2=rs.ap(pattern=[[G, P], [1, G], [0, d]], offset=0),
                                   op=nl.multiply)

            # o^T for the output projection
            oTp = nl.ndarray((P, n_k, P), dtype=dt, buffer=nl.psum)
            for kt in range(n_k):
                nisa.nc_transpose(dst=oTp[:, kt, :], data=o_sb[:, kt * P:(kt + 1) * P], engine=nisa.engine.tensor)
            oT = nl.ndarray((P, n_k, P), dtype=dt, buffer=nl.sbuf)
            nisa.tensor_copy(dst=oT, src=oTp, engine=nisa.engine.scalar)

            for ko in range(n_ko):
                k0 = ko * FMAX
                nk = min(FMAX, H - k0)
                po = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                for kt in range(n_k):
                    nisa.nc_matmul(dst=po[:, 0:nk], stationary=oT[:, kt, :], moving=wo[:, kt, k0:k0 + nk],
                                   accumulate=(kt > 0))
                nisa.tensor_tensor(dst=s_all[:, qi, k0:k0 + nk], data1=po[:, 0:nk], data2=xb[:, qi, k0:k0 + nk],
                                   op=nl.add)
            stats = nl.ndarray((P, 6 * n_ch), dtype=nl.float32, buffer=nl.sbuf)
            for c in range(n_ch):
                nisa.bn_stats(dst=stats[:, c * 6:(c + 1) * 6], data=s_all[:, qi, c * csz:(c + 1) * csz])
            nisa.bn_aggr(dst=mv_all[:, qi, :], data=stats)

        # ---------------- deferred LayerNorm epilogue (once per pass) ----------------
        rstd_all = nl.ndarray((P, ntw, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rstd_all, op=nl.rsqrt, data=mv_all[:, :, 1:2], bias=eps_sb)
        for qi in range(ntw):
            _ln_finish(s_all[:, qi, :], mv_all[:, qi, 0:1], rstd_all[:, qi, :], ga, be, y_hbm, r0 + qi * P, H, dt)

    return y_hbm


@_jit
def attn_block_kernel(x_hbm, wqk_hbm, bqk_hbm, wv_hbm, bv_hbm, wo_hbm, bo_hbm, g_hbm, b_hbm, kb_hbm, eps=1e-12):
    """BERT attention block (no RoPE, natural head layout). Returns y [B*L, H] (module docstring)."""
    return _body(x_hbm, wqk_hbm, bqk_hbm, wv_hbm, bv_hbm, wo_hbm, bo_hbm, g_hbm, b_hbm, kb_hbm, None, eps, False)


@_jit
def attn_block_rope_kernel(x_hbm, wqk_hbm, bqk_hbm, wv_hbm, bv_hbm, wo_hbm, bo_hbm, g_hbm, b_hbm, kb_hbm, cs_hbm,
                           eps=1e-12):
    """NewBERT attention block with RoPE (lane-permuted wqk / bqk and cs from pack_block(..., rope tables))."""
    return _body(x_hbm, wqk_hbm, bqk_hbm, wv_hbm, bv_hbm, wo_hbm, bo_hbm, g_hbm, b_hbm, kb_hbm, cs_hbm, eps, True)


@_jit
def attn_block_d32_kernel(x_hbm, wqk_hbm, bqk_hbm, wv_hbm, bv_hbm, wo_hbm, bo_hbm, g_hbm, b_hbm, kb_hbm, eps=1e-12):
    """BERT attention block with head dim 32 (bge-small / MiniLM). wqk / bqk packed with pack_block(..., scale=1.0):
    q UNSCALED; the kernel applies 32 ** -0.5 in fp32 inside the exp. Four-head row-tiled QK^T (module docstring)."""
    return _body(x_hbm, wqk_hbm, bqk_hbm, wv_hbm, bv_hbm, wo_hbm, bo_hbm, g_hbm, b_hbm, kb_hbm, None, eps, False, D32)
