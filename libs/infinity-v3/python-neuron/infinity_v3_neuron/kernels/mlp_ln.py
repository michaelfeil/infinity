# source: build/torch-neuron/gated_mlp_kernel.py (https://huggingface.co/kernels/jburtoft/gte-encoder-neuron-kernels,
#   Apache-2.0, same author); modified: non-gated (BERT) MLP with up-projection bias, exact-erf GELU (or tanh GELU),
#   fp32 LayerNorm affine intermediate (as res_ln), launch grid optional, explicit PSUM accumulate flags.
"""Fused BERT MLP + residual + post-LayerNorm (BertIntermediate + BertOutput, also RoBERTa / XLM-RoBERTa):

    h = act(x @ Wi^T + bi)                      Wi [I, K], bi [I]; act = exact (erf) GELU ("gelu") or tanh GELU
    y = LayerNorm(x + h @ Wo^T + bo) * g + b     Wo [K, I], bo [K]; residual = the MLP input x

Inputs: x [R, K] bf16 (K = hidden), wiT [K, I] bf16 (= Wi^T), bi [128, I/128] fp32 (bi[p, t] = bias[128 t + p],
pack_up_bias), woT [I, K] bf16 (= Wo^T), bo / g / b [128, K] fp32 pre-broadcast. Returns y [R, K] bf16.
``act`` (trace time): 0 = exact GELU (nl.gelu: ScalarE erf GELU, == F.gelu(approximate="none")), 1 = tanh GELU
(nl.gelu_apprx_tanh, == F.gelu(approximate="tanh") / gelu_new).

Two kernels, same inputs; pick with mlp_weights_fit(K, I):
  mlp_ln_kernel         weights resident in SBUF: (K/128 * I + I/128 * K) * 2 B per partition = 72 KiB at
                        K = 768, I = 3072 (bge-base / bert-base / xlm-r-base)
  mlp_ln_stream_kernel  weights streamed in STREAM_IC intermediate columns per super-block of STREAM_SB rows
                        (K = 1024, I = 4096: 128 KiB of weights, does not fit next to the working set)

Resident kernel, per block of up to 512 rows (the matmul moving free size):
  * x rows [128, n_rs, K] loaded once (kept for the residual); x^T [128, K/128, 512] by DMA transpose.
  * up: per 128-wide I tile, PSUM [128 (I), rows] fp32 = sum over K tiles (stationary Wi^T tile, moving x^T);
    ONE ScalarE activation evicts PSUM with the bias and the GELU fused: hT = act(psum + bi[:, tile]) -> bf16,
    already in the layout the down projection needs (I on partitions).
  * down: per 128-row subtile, PSUM [128 rows, <= 512 cols of K] fp32 accumulated over the I tiles.
  * epilogue (fp32): s = psum + (x + bo) (x + bo on GpSimd), bn_stats / bn_aggr, rstd = rsqrt(var + eps),
    u = (s - mean) * g (fp32), v = u * rstd (bf16), y = v + b (DMA-engine add while writing HBM).
Rows are split across launch-grid programs (R % (128 * programs) == 0). Inference only.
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
FMAX = 512                      # matmul moving free size / one fp32 PSUM bank
RESIDENT_BUDGET = 136 * 1024    # bytes per partition for resident weights + the bf16 intermediate block
STREAM_IC = 1024                # intermediate columns per streamed weight chunk
STREAM_SB = 1024                # rows per super-block (rows sharing one pass over the streamed weights)
ACT_GELU = 0
ACT_GELU_TANH = 1


def kernel_assert(condition, error_text):
    """Assert with an NKI-formatted error message."""
    assert condition, "[NCC_INKI016] Kernel validation exception: %s" % error_text


def div_ceil(a, b):
    return (a + b - 1) // b


def mlp_weights_fit(K, I, itemsize=2):
    """True if mlp_ln_kernel can keep both weight matrices resident: weights (K/128*I + I/128*K) plus the bf16
    intermediate block hT [128, I/128, 512] within RESIDENT_BUDGET per partition (the resident gated kernel ran on
    trn2 with 108 + 24 = 132 KiB at K = 768, I = 3072). K = 768 / I = 3072: 72 + 24 = 96 KiB -> resident;
    K = 1024 / I = 4096: 128 + 32 = 160 KiB -> streamed."""
    return ((K // P) * I + (I // P) * K + (I // P) * FMAX) * itemsize <= RESIDENT_BUDGET


def _grid():
    if nl.program_ndim() > 0:
        return nl.num_programs(0), nl.program_id(0)
    return 1, 0


def _act_op(act):
    kernel_assert(act == ACT_GELU or act == ACT_GELU_TANH, "act must be 0 (gelu) or 1 (gelu_tanh)")
    if act == ACT_GELU_TANH:
        return nl.gelu_apprx_tanh
    return nl.gelu


def _check(x_hbm, wiT_hbm, bi_hbm, woT_hbm, bo_hbm, g_hbm, b_hbm):
    R, K = x_hbm.shape
    K1, I = wiT_hbm.shape
    kernel_assert(K1 == K, "wiT must be [K, I]")
    kernel_assert(tuple(woT_hbm.shape) == (I, K), "woT must be [I, K]")
    kernel_assert(K % P == 0 and I % P == 0, "K and I must be multiples of 128")
    kernel_assert(tuple(bi_hbm.shape) == (P, I // P), "bi must be [128, I/128] (pack_up_bias)")
    for t in (bo_hbm, g_hbm, b_hbm):
        kernel_assert(tuple(t.shape) == (P, K), "bo / g / b must be [128, K] (pre-broadcast)")
    return R, K, I


def _ln_stats(s_sb, mv_dst, n_ch, csz):
    """mean / var of one [128, K] fp32 row tile into mv_dst [128, 2] (bn_stats per chunk, bn_aggr)."""
    stats = nl.ndarray((P, 6 * n_ch), dtype=nl.float32, buffer=nl.sbuf)
    for c in range(n_ch):
        nisa.bn_stats(dst=stats[:, c * 6:(c + 1) * 6], data=s_sb[:, c * csz:(c + 1) * csz])
    nisa.bn_aggr(dst=mv_dst, data=stats)


def _ln_finish(s_sb, mean, rstd, ga_sb, be_sb, y_hbm, r0, K, dt):
    """y[r0:r0+128] = (s - mean) * g * rstd + b; (s - mean) * g in fp32 (as res_ln), one bf16 rounding before + b."""
    u_sb = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=u_sb, data=s_sb, op0=nl.subtract, operand0=mean, op1=nl.multiply, operand1=ga_sb)
    v_sb = nl.ndarray((P, K), dtype=dt, buffer=nl.sbuf)
    nisa.activation(dst=v_sb, op=nl.copy, data=u_sb, scale=rstd)
    nisa.dma_compute(dst=y_hbm[nl.ds(r0, P), 0:K], srcs=[v_sb, be_sb], reduce_op=nl.add)


def _load_consts(bo_hbm, g_hbm, b_hbm, K, eps):
    bo_sb = nl.ndarray((P, K), dtype=bo_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=bo_sb, src=bo_hbm[0:P, 0:K])
    ga_sb = nl.ndarray((P, K), dtype=g_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=ga_sb, src=g_hbm[0:P, 0:K])
    be_sb = nl.ndarray((P, K), dtype=b_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=be_sb, src=b_hbm[0:P, 0:K])
    eps_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_sb, value=eps)
    return bo_sb, ga_sb, be_sb, eps_sb


@_jit
def mlp_ln_kernel(x_hbm, wiT_hbm, bi_hbm, woT_hbm, bo_hbm, g_hbm, b_hbm, eps=1e-12, act=0):
    """Resident-weight fused BERT MLP + residual + LayerNorm (module docstring). Returns y [R, K]."""
    R, K, I = _check(x_hbm, wiT_hbm, bi_hbm, woT_hbm, bo_hbm, g_hbm, b_hbm)
    act_op = _act_op(act)
    n_prog, pid = _grid()
    kernel_assert(R % (P * n_prog) == 0, "rows must be a multiple of 128 * programs")
    rows_per = R // n_prog
    r_base = pid * rows_per
    n_k = K // P
    n_i = I // P
    n_ko = div_ceil(K, FMAX)
    n_blk = div_ceil(rows_per, FMAX)
    fmax = nl.tile_size.bn_stats_fmax
    n_ch = div_ceil(K, fmax)
    kernel_assert(K % n_ch == 0, "K must split into equal bn_stats chunks")
    csz = K // n_ch
    dt = x_hbm.dtype

    y_hbm = nl.ndarray((R, K), dtype=dt, buffer=nl.shared_hbm)

    # ---- resident weights: Wi^T as K tiles x I, Wo^T as I tiles x K ----
    wi = nl.ndarray((P, n_k, I), dtype=wiT_hbm.dtype, buffer=nl.sbuf)
    for kt in range(n_k):
        nisa.dma_copy(dst=wi[:, kt, :], src=wiT_hbm[kt * P:(kt + 1) * P, 0:I])
    wo = nl.ndarray((P, n_i, K), dtype=woT_hbm.dtype, buffer=nl.sbuf)
    for it in range(n_i):
        nisa.dma_copy(dst=wo[:, it, :], src=woT_hbm[it * P:(it + 1) * P, 0:K])
    bi_sb = nl.ndarray((P, n_i), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bi_sb, src=bi_hbm[0:P, 0:n_i])
    bo_sb, ga_sb, be_sb, eps_sb = _load_consts(bo_hbm, g_hbm, b_hbm, K, eps)

    for blk in range(n_blk):
        q0 = blk * FMAX
        rw = min(FMAX, rows_per - q0)
        n_rs = rw // P
        rb = r_base + q0

        # ---- x rows (kept for the residual) and x^T ----
        xr = nl.ndarray((P, FMAX // P, K), dtype=dt, buffer=nl.sbuf)
        xt = nl.ndarray((P, n_k, FMAX), dtype=dt, buffer=nl.sbuf)
        for rs in range(n_rs):
            nisa.dma_copy(dst=xr[:, rs, :], src=x_hbm[nl.ds(rb + rs * P, P), 0:K])
            for kt in range(n_k):
                nisa.dma_transpose(dst=xt[:, kt, rs * P:(rs + 1) * P], src=xr[:, rs, kt * P:(kt + 1) * P])

        # ---- up projection; bias + GELU fused into the PSUM eviction -> hT [I tile, rows] bf16 ----
        hT = nl.ndarray((P, n_i, FMAX), dtype=dt, buffer=nl.sbuf)
        for it in range(n_i):
            pu = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
            for kt in range(n_k):
                nisa.nc_matmul(dst=pu[:, 0:rw], stationary=wi[:, kt, it * P:(it + 1) * P], moving=xt[:, kt, 0:rw],
                               accumulate=(kt > 0))
            nisa.activation(dst=hT[:, it, 0:rw], op=act_op, data=pu[:, 0:rw], bias=bi_sb[:, it:it + 1])

        # ---- down projection + bias + residual (fp32) + LN statistics, per 128-row subtile ----
        s_all = nl.ndarray((P, FMAX // P, K), dtype=nl.float32, buffer=nl.sbuf)
        mv_all = nl.ndarray((P, FMAX // P, 2), dtype=nl.float32, buffer=nl.sbuf)
        for rs in range(n_rs):
            xb = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=xb, data1=xr[:, rs, :], data2=bo_sb, op=nl.add, engine=nisa.engine.gpsimd)
            for ko in range(n_ko):
                k0 = ko * FMAX
                nk = min(FMAX, K - k0)
                pd = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                for it in range(n_i):
                    nisa.nc_matmul(dst=pd[:, 0:nk], stationary=hT[:, it, rs * P:(rs + 1) * P],
                                   moving=wo[:, it, k0:k0 + nk], accumulate=(it > 0))
                nisa.tensor_tensor(dst=s_all[:, rs, k0:k0 + nk], data1=pd[:, 0:nk], data2=xb[:, k0:k0 + nk],
                                   op=nl.add)
            _ln_stats(s_all[:, rs, :], mv_all[:, rs, :], n_ch, csz)
        # ---- LayerNorm epilogue, deferred: one rsqrt per block, so the Scalar engine switches activation tables
        # (GELU <-> rsqrt) once per block instead of once per subtile ----
        rstd_all = nl.ndarray((P, FMAX // P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rstd_all[:, 0:n_rs, :], op=nl.rsqrt, data=mv_all[:, 0:n_rs, 1:2], bias=eps_sb)
        for rs in range(n_rs):
            _ln_finish(s_all[:, rs, :], mv_all[:, rs, 0:1], rstd_all[:, rs, :], ga_sb, be_sb, y_hbm, rb + rs * P,
                       K, dt)

    return y_hbm


@_jit
def mlp_ln_stream_kernel(x_hbm, wiT_hbm, bi_hbm, woT_hbm, bo_hbm, g_hbm, b_hbm, eps=1e-12, act=0):
    """Same math and inputs as mlp_ln_kernel for weights too large to keep resident (e.g. K = 1024, I = 4096).
    Weights stream in chunks of STREAM_IC intermediate columns, once per super-block of up to STREAM_SB rows; the
    down-projection partials accumulate in an fp32 SBUF accumulator seeded with x + bo."""
    R, K, I = _check(x_hbm, wiT_hbm, bi_hbm, woT_hbm, bo_hbm, g_hbm, b_hbm)
    act_op = _act_op(act)
    n_prog, pid = _grid()
    kernel_assert(R % (P * n_prog) == 0, "rows must be a multiple of 128 * programs")
    rows_per = R // n_prog
    r_base = pid * rows_per
    IC = STREAM_IC
    if I % IC != 0:
        IC = P
    n_c = I // IC
    n_ic = IC // P
    n_k = K // P
    n_i = I // P
    n_ko = div_ceil(K, FMAX)
    n_sb = div_ceil(rows_per, STREAM_SB)
    fmax = nl.tile_size.bn_stats_fmax
    n_ch = div_ceil(K, fmax)
    kernel_assert(K % n_ch == 0, "K must split into equal bn_stats chunks")
    csz = K // n_ch
    dt = x_hbm.dtype

    y_hbm = nl.ndarray((R, K), dtype=dt, buffer=nl.shared_hbm)
    bi_sb = nl.ndarray((P, n_i), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bi_sb, src=bi_hbm[0:P, 0:n_i])
    bo_sb, ga_sb, be_sb, eps_sb = _load_consts(bo_hbm, g_hbm, b_hbm, K, eps)

    for sb in range(n_sb):
        s0 = sb * STREAM_SB
        sw = min(STREAM_SB, rows_per - s0)
        n_sub = sw // P
        rb = r_base + s0

        # ---- x^T for the super-block; accumulator seeded with x + bo ----
        xT = nl.ndarray((P, n_k, STREAM_SB), dtype=dt, buffer=nl.sbuf)
        acc = nl.ndarray((P, STREAM_SB // P, K), dtype=nl.float32, buffer=nl.sbuf)
        for rs in range(n_sub):
            t = nl.ndarray((P, K), dtype=dt, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=x_hbm[nl.ds(rb + rs * P, P), 0:K])
            nisa.tensor_tensor(dst=acc[:, rs, :], data1=t, data2=bo_sb, op=nl.add, engine=nisa.engine.gpsimd)
            for kt in range(n_k):
                nisa.dma_transpose(dst=xT[:, kt, rs * P:(rs + 1) * P], src=t[:, kt * P:(kt + 1) * P])

        for c in range(n_c):
            c0 = c * IC
            wi = nl.ndarray((P, n_k, IC), dtype=wiT_hbm.dtype, buffer=nl.sbuf)
            wo = nl.ndarray((P, n_ic, K), dtype=woT_hbm.dtype, buffer=nl.sbuf)
            for kt in range(n_k):
                nisa.dma_copy(dst=wi[:, kt, :], src=wiT_hbm[kt * P:(kt + 1) * P, c0:c0 + IC])
            for it in range(n_ic):
                nisa.dma_copy(dst=wo[:, it, :], src=woT_hbm[c0 + it * P:c0 + (it + 1) * P, 0:K])

            for blk in range(div_ceil(sw, FMAX)):
                q0 = blk * FMAX
                rw = min(FMAX, sw - q0)
                kernel_assert(rw % P == 0, "row block must be a multiple of 128")
                # up projection for this chunk, bias + GELU fused into the eviction -> hT [I tile, rows]
                hT = nl.ndarray((P, n_ic, FMAX), dtype=dt, buffer=nl.sbuf)
                for it in range(n_ic):
                    pu = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                    for kt in range(n_k):
                        nisa.nc_matmul(dst=pu[:, 0:rw], stationary=wi[:, kt, it * P:(it + 1) * P],
                                       moving=xT[:, kt, q0:q0 + rw], accumulate=(kt > 0))
                    gt = c0 // P + it
                    nisa.activation(dst=hT[:, it, 0:rw], op=act_op, data=pu[:, 0:rw], bias=bi_sb[:, gt:gt + 1])
                # down-projection partial for this chunk, accumulated into acc (fp32)
                for rs2 in range(rw // P):
                    rs = q0 // P + rs2
                    for ko in range(n_ko):
                        k0 = ko * FMAX
                        nk = min(FMAX, K - k0)
                        pd = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                        for it in range(n_ic):
                            nisa.nc_matmul(dst=pd[:, 0:nk], stationary=hT[:, it, rs2 * P:(rs2 + 1) * P],
                                           moving=wo[:, it, k0:k0 + nk], accumulate=(it > 0))
                        nisa.tensor_tensor(dst=acc[:, rs, k0:k0 + nk], data1=pd[:, 0:nk],
                                           data2=acc[:, rs, k0:k0 + nk], op=nl.add)

        nsb = STREAM_SB // P
        mv_all = nl.ndarray((P, nsb, 2), dtype=nl.float32, buffer=nl.sbuf)
        for rs in range(n_sub):
            _ln_stats(acc[:, rs, :], mv_all[:, rs, :], n_ch, csz)
        rstd_all = nl.ndarray((P, nsb, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rstd_all[:, 0:n_sub, :], op=nl.rsqrt, data=mv_all[:, 0:n_sub, 1:2], bias=eps_sb)
        for rs in range(n_sub):
            _ln_finish(acc[:, rs, :], mv_all[:, rs, 0:1], rstd_all[:, rs, :], ga_sb, be_sb, y_hbm, rb + rs * P, K,
                       dt)

    return y_hbm
