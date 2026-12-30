# source: infinity_v3_neuron/kernels/mlp_ln.py (this package, mlp_ln_kernel); modified: pre-LayerNorm (weight only,
#   no bias) before the up projection instead of post-LN, gated up projection (two halves: exact GELU on the input half
#   times the gate half), no linear biases, residual add at the end with a single bf16 rounding, no LN epilogue.
"""Fused ModernBERT MLP half of an encoder layer (ModernBertEncoderLayer: ``h + mlp(mlp_norm(h))``):

    u      = LayerNorm(h) * g                      no bias (config.norm_bias False); fp32 statistics, u rounded to bf16
    a, b   = u @ Wi^T  split in two halves         Wi [2I, K]: rows 0..I-1 the "input" half, I..2I-1 the gate
    y      = h + (gelu(a) * b) @ Wo^T              exact (erf) GELU (config.hidden_activation "gelu"), no biases

Inputs: h [R, K] bf16 (the residual stream, token-major), g [128, K] fp32 (mlp_norm weight broadcast), wi [K, 2I] bf16
(= Wi^T, input half in columns 0..I-1), wo [I, K] bf16 (= Wo^T). Returns y [R, K] bf16.

Per block of up to 512 rows (the matmul moving free size), rows split across launch-grid programs
(R % (128 * programs) == 0):
  * h rows [128, n_rs, K] loaded once (kept for the residual).
  * LayerNorm: bn_stats / bn_aggr per 128-row subtile; one rsqrt for the block (ScalarE: rsqrt <-> GELU tables switch
    twice per block, not per subtile); u = (h - mean) * g (fp32, Vector), u * rstd -> bf16 (ScalarE);
    u^T [128, K/128, 512] by DMA transpose.
  * up: per 128-wide I tile, two PSUM tiles [128 (I), rows] fp32 (input / gate half) = sum over K tiles (stationary
    Wi^T tile, moving u^T); ScalarE GELU evicts the input half (fp32 SBUF), Vector multiplies by the gate PSUM ->
    hT [I tile, rows] bf16, already in the layout of the down projection (I on partitions).
  * down: per 128-row subtile, PSUM [128 rows, <= 512 cols of K] fp32 accumulated over I tiles; y = psum + h in fp32
    rounded once to bf16 (Vector), one DMA per subtile.

Budgets at gte-modernbert-base (K = 768, I = 1152, 2I = 2304), per partition:
  resident weights  Wi^T 6 x 2304 x 2 B = 27 KiB, Wo^T 9 x 768 x 2 B = 13.5 KiB, g 3 KiB
  per block         h rows 6 KiB, u bf16 6 KiB, u^T 6 KiB, hT 9 x 512 x 2 B = 9 KiB, GELU tile 2 KiB, u fp32 3 KiB,
                    y tile 1.5 KiB  -> ~ 75 KiB total with double-buffered block tensors (of ~192 KiB)
  PSUM              input + gate tiles 2 banks, down projection 1 bank (of 8)
  per block of 512 rows: 2 x 9 x 6 = 108 up matmuls (N = 512), 4 x 2 x 9 = 72 down matmuls (N = 512 / 256).
Limits: K % 128 == 0, I % 128 == 0, K <= 4096 (bn_stats chunks), R % (128 * programs) == 0. Inference only.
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


def kernel_assert(condition, error_text):
    """Assert with an NKI-formatted error message."""
    assert condition, "[NCC_INKI016] Kernel validation exception: %s" % error_text


def div_ceil(a, b):
    return (a + b - 1) // b


def weights_bytes(K, I, itemsize=2):
    """Per-partition bytes of the resident weights (Wi^T + Wo^T)."""
    return ((K // P) * 2 * I + (I // P) * K) * itemsize


def _grid():
    if nl.program_ndim() > 0:
        return nl.num_programs(0), nl.program_id(0)
    return 1, 0


@_jit
def mb_mlp_kernel(x_hbm, g_hbm, wi_hbm, wo_hbm, eps=1e-5):
    """ModernBERT pre-LN gated MLP + residual (module docstring). Returns y [R, K] bf16."""
    R, K = x_hbm.shape
    K1, I2 = wi_hbm.shape
    I = I2 // 2
    kernel_assert(K1 == K and I2 == 2 * I, "wi must be [K, 2I]")
    kernel_assert(tuple(wo_hbm.shape) == (I, K), "wo must be [I, K]")
    kernel_assert(K % P == 0 and I % P == 0, "K and I must be multiples of 128")
    kernel_assert(tuple(g_hbm.shape) == (P, K), "g must be [128, K] (pre-broadcast)")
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
    NRS = FMAX // P

    y_hbm = nl.ndarray((R, K), dtype=dt, buffer=nl.shared_hbm)

    # ---- resident weights: Wi^T as K tiles x 2I, Wo^T as I tiles x K; LN weight ----
    wi = nl.ndarray((P, n_k, I2), dtype=wi_hbm.dtype, buffer=nl.sbuf)
    for kt in range(n_k):
        nisa.dma_copy(dst=wi[:, kt, :], src=wi_hbm[kt * P:(kt + 1) * P, 0:I2])
    wo = nl.ndarray((P, n_i, K), dtype=wo_hbm.dtype, buffer=nl.sbuf)
    for it in range(n_i):
        nisa.dma_copy(dst=wo[:, it, :], src=wo_hbm[it * P:(it + 1) * P, 0:K])
    ga = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ga, src=g_hbm[0:P, 0:K])
    eps_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_sb, value=eps)

    for blk in range(n_blk):
        q0 = blk * FMAX
        rw = min(FMAX, rows_per - q0)
        n_rs = rw // P
        rb = r_base + q0

        # ---- h rows (kept for the residual) + LayerNorm statistics ----
        xr = nl.ndarray((P, NRS, K), dtype=dt, buffer=nl.sbuf)
        mv = nl.ndarray((P, NRS, 2), dtype=nl.float32, buffer=nl.sbuf)
        for rs in range(n_rs):
            nisa.dma_copy(dst=xr[:, rs, :], src=x_hbm[nl.ds(rb + rs * P, P), 0:K])
            stats = nl.ndarray((P, 6 * n_ch), dtype=nl.float32, buffer=nl.sbuf)
            for c in range(n_ch):
                nisa.bn_stats(dst=stats[:, c * 6:(c + 1) * 6], data=xr[:, rs, c * csz:(c + 1) * csz])
            nisa.bn_aggr(dst=mv[:, rs, :], data=stats)
        rstd = nl.ndarray((P, NRS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rstd[:, 0:n_rs, :], op=nl.rsqrt, data=mv[:, 0:n_rs, 1:2], bias=eps_sb)

        # ---- u = (h - mean) * g * rstd -> bf16, u^T ----
        xn = nl.ndarray((P, NRS, K), dtype=dt, buffer=nl.sbuf)
        xt = nl.ndarray((P, n_k, FMAX), dtype=dt, buffer=nl.sbuf)
        for rs in range(n_rs):
            u = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=u, data=xr[:, rs, :], op0=nl.subtract, operand0=mv[:, rs, 0:1],
                                      op1=nl.multiply, operand1=ga)
            nisa.activation(dst=xn[:, rs, :], op=nl.copy, data=u, scale=rstd[:, rs, :])
            for kt in range(n_k):
                nisa.dma_transpose(dst=xt[:, kt, rs * P:(rs + 1) * P], src=xn[:, rs, kt * P:(kt + 1) * P])

        # ---- gated up projection -> hT [I tile, rows] bf16 = gelu(a) * b ----
        hT = nl.ndarray((P, n_i, FMAX), dtype=dt, buffer=nl.sbuf)
        for it in range(n_i):
            pa = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
            pg = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
            for kt in range(n_k):
                nisa.nc_matmul(dst=pa[:, 0:rw], stationary=wi[:, kt, it * P:(it + 1) * P], moving=xt[:, kt, 0:rw],
                               accumulate=(kt > 0))
            for kt in range(n_k):
                nisa.nc_matmul(dst=pg[:, 0:rw], stationary=wi[:, kt, I + it * P:I + (it + 1) * P],
                               moving=xt[:, kt, 0:rw], accumulate=(kt > 0))
            ge = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ge[:, 0:rw], op=nl.gelu, data=pa[:, 0:rw])
            nisa.tensor_tensor(dst=hT[:, it, 0:rw], data1=ge[:, 0:rw], data2=pg[:, 0:rw], op=nl.multiply)

        # ---- down projection + residual (fp32, one bf16 rounding), per 128-row subtile ----
        for rs in range(n_rs):
            y_sb = nl.ndarray((P, K), dtype=dt, buffer=nl.sbuf)
            for ko in range(n_ko):
                k0 = ko * FMAX
                nk = min(FMAX, K - k0)
                pd = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                for it in range(n_i):
                    nisa.nc_matmul(dst=pd[:, 0:nk], stationary=hT[:, it, rs * P:(rs + 1) * P],
                                   moving=wo[:, it, k0:k0 + nk], accumulate=(it > 0))
                nisa.tensor_tensor(dst=y_sb[:, k0:k0 + nk], data1=pd[:, 0:nk], data2=xr[:, rs, k0:k0 + nk],
                                   op=nl.add)
            nisa.dma_copy(dst=y_hbm[nl.ds(rb + rs * P, P), 0:K], src=y_sb)

    return y_hbm


# ------------------------------------------------------------------------------------------------ host helpers
def pack_mlp(wi, wo, g):
    """nn.Linear weights Wi [2I, K], Wo [K, I] and the mlp_norm weight g [K] (numpy) -> kernel inputs as numpy
    (cast wi / wo to the model dtype): wi [K, 2I] = Wi^T, wo [I, K] = Wo^T, g [128, K] fp32 broadcast."""
    import numpy as np
    f = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    wi, wo, g = f(wi), f(wo), f(g)
    return {"wi": np.ascontiguousarray(wi.T), "wo": np.ascontiguousarray(wo.T),
            "g": np.ascontiguousarray(np.tile(g[None, :], (P, 1)))}
