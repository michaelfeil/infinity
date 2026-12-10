# Borrows the range_select bounds idiom of
#         nkilib.core.attention.attention_cte (nki 0.8.0) and the P^T-transpose PV pattern of
#         nkilib.experimental.attention.swa_fused_cte
"""Fused bidirectional sliding-window (banded) attention for the ModernBERT encoder (inference, d = 64).

Each query i attends to keys j with bmin[i] <= j < bmax[i]. The caller guarantees the bounds lie inside the band
[i - 64, i + 65) for real tokens (radius 64: sliding layers, padding and packed segments all clip it), and that
bmax - bmin >= 1 (padding queries get [0, 1); their rows are finite but meaningless).

Kernel layout per (bh) head:
  QT  [64, L]           Q^T (dma_transpose); 128-query tile t is QT[:, 128t : 128t+128]
  KTp [64, L + 128]     K^T with 64 zero columns on each side: column c holds key c - 64
  Vp  [128, nt + 1, 64] V shifted by 64 rows: Vp[p, b] holds key 128b + p - 64 (zero outside [0, L))
Query tile t (queries [128t, 128t+128)) needs keys [128t - 64, 128t + 192): that is KTp columns [128t, 128t+256)
and Vp blocks t, t+1. So every tile is one [128 x 256] score block with no clamping; out-of-range keys are zeros
and are masked by the bounds anyway.
Per tile: QK^T -> PSUM [128, 256] fp32; range_select with window-relative bounds (fused row max); exp with fused
row sum (bf16 P); 2 PE transposes of P; 2 PV matmuls accumulating in PSUM; divide by the row sum; store.

Limits: L % 128 == 0 and L >= 256; d == 64; bf16 q/k/v; BH split over the launch grid (LNC=2: BH even).
"""
import math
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
W = 256  # keys per query tile
R = 64   # band radius (window offset)
_FP32_MIN = float(np.finfo(np.float32).min)


@_jit
def swa_band_kernel(q, k, v, bmin, bmax):
    """q, k, v [BH, L, 64] bf16 (q pre-scaled); bmin/bmax [BH, L, 1] fp32. Returns o [BH, L, 64] (q dtype)."""
    BH, L, d = q.shape
    out = nl.ndarray((BH, L, d), dtype=q.dtype, buffer=nl.shared_hbm)
    nt = L // P

    if nl.program_ndim() > 0:
        n_prg = nl.num_programs(0)
        prg = nl.program_id(0)
    else:
        n_prg = 1
        prg = 0
    bh_per = BH // n_prg
    bh0 = prg * bh_per

    # window offset per tile: off[p, t] = 128 t - 64 (key index of window column 0)
    off = nl.ndarray((P, nt), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(off[...], pattern=[[P, nt]], offset=-R, channel_multiplier=0)

    assert d == D and L % P == 0 and L >= 2 * P, "swa_band_kernel: needs d == 64, L % 128 == 0, L >= 256"
    assert BH % n_prg == 0, "swa_band_kernel: BH must divide the launch grid"
    TCH = math.gcd(L, 1024)  # rows per dma_transpose (must divide L)
    for hh in range(bh_per):
        bh = bh0 + hh
        base = bh * L * d
        # ---- Q^T, K^T (zero padded), V (shifted) ----
        qt = nl.ndarray((d, L), dtype=q.dtype, buffer=nl.sbuf)
        ktp = nl.ndarray((d, L + 2 * R), dtype=k.dtype, buffer=nl.sbuf)
        for c in range(L // TCH):
            c0 = c * TCH
            nisa.dma_transpose(
                dst=qt.ap([[L, d], [1, 1], [1, 1], [1, TCH]], offset=c0),
                src=q.ap([[d, TCH], [1, 1], [1, 1], [1, d]], offset=base + c0 * d),
            )
            nisa.dma_transpose(
                dst=ktp.ap([[L + 2 * R, d], [1, 1], [1, 1], [1, TCH]], offset=R + c0),
                src=k.ap([[d, TCH], [1, 1], [1, 1], [1, d]], offset=base + c0 * d),
            )
        nisa.memset(dst=ktp[:, 0:R], value=0.0)
        nisa.memset(dst=ktp[:, L + R:L + 2 * R], value=0.0)

        vp = nl.ndarray((P, nt + 1, d), dtype=v.dtype, buffer=nl.sbuf)
        # partitions [64, 128) of block b <- keys 128 b + (p - 64), b in [0, nt)
        nisa.dma_copy(dst=vp[R:P, 0:nt, :],
                      src=v.ap([[d, R], [P * d, nt], [1, d]], offset=base))
        # partitions [0, 64) of block b <- keys 128 (b - 1) + 64 + p, b in [1, nt]
        nisa.dma_copy(dst=vp[0:R, 1:nt + 1, :],
                      src=v.ap([[d, R], [P * d, nt], [1, d]], offset=base + R * d))
        nisa.memset(dst=vp[0:R, 0, :], value=0.0)
        nisa.memset(dst=vp[R:P, nt, :], value=0.0)

        # ---- window-relative bounds: lb[p, t] = bmin[128 t + p] - (128 t - 64) ----
        lb = nl.ndarray((P, nt), dtype=nl.float32, buffer=nl.sbuf)
        ub = nl.ndarray((P, nt), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lb[...], src=bmin.ap([[1, P], [P, nt]], offset=bh * L))
        nisa.dma_copy(dst=ub[...], src=bmax.ap([[1, P], [P, nt]], offset=bh * L))
        nisa.tensor_tensor(dst=lb[...], data1=lb[...], data2=off[...], op=nl.subtract)
        nisa.tensor_tensor(dst=ub[...], data1=ub[...], data2=off[...], op=nl.subtract)

        o_sb = nl.ndarray((P, nt, d), dtype=q.dtype, buffer=nl.sbuf)
        for t in range(nt):
            s0 = t * P
            sc_ps = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=sc_ps[...], stationary=qt[:, s0:s0 + P], moving=ktp[:, s0:s0 + W])

            sc = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf)
            rmax = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.range_select(
                dst=sc[...], on_true_tile=sc_ps[...],
                comp_op0=nl.greater_equal, comp_op1=nl.less,
                bound0=lb[:, t:t + 1], bound1=ub[:, t:t + 1],
                reduce_op=nl.maximum, reduce_res=rmax[...], reduce_cmd=nisa.reduce_cmd.reset_reduce,
                range_start=0, on_false_value=_FP32_MIN,
            )
            nmax = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nmax[...], data=rmax[...], op0=nl.multiply, operand0=-1.0)
            p_sb = nl.ndarray((P, W), dtype=v.dtype, buffer=nl.sbuf)
            rsum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=p_sb[...], op=nl.exp, data=sc[...], bias=nmax[...],
                            reduce_op=nl.add, reduce_res=rsum[...], reduce_cmd=nisa.reduce_cmd.reset_reduce)

            pt_ps = nl.ndarray((P, W), dtype=v.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=pt_ps[:, 0:P], data=p_sb[:, 0:P])
            nisa.nc_transpose(dst=pt_ps[:, P:W], data=p_sb[:, P:W])
            pt_sb = nl.ndarray((P, W), dtype=v.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pt_sb[...], src=pt_ps[...])

            o_ps = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=o_ps[...], stationary=pt_sb[:, 0:P], moving=vp[:, t, :], accumulate=False)
            nisa.nc_matmul(dst=o_ps[...], stationary=pt_sb[:, P:W], moving=vp[:, t + 1, :], accumulate=True)
            rinv = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv[...], data=rsum[...])
            nisa.tensor_scalar(dst=o_sb[:, t, :], data=o_ps[...], op0=nl.multiply, operand0=rinv[...])

        nisa.dma_copy(dst=out.ap([[d, P], [P * d, nt], [1, d]], offset=base), src=o_sb[...])
    return out


# ------------------------------------------------------------------------------------------------ torch side
def swa_band_ref(q, k, v, bmin, bmax):
    """Pure-torch reference. q,k,v [BH, L, d] (q pre-scaled); bmin/bmax [BH, L, 1] fp32."""
    import torch
    s = torch.matmul(q.float(), k.float().transpose(-1, -2))
    j = torch.arange(k.shape[1], device=q.device)[None, None, :]
    m = (j >= bmin) & (j < bmax)
    s = s.masked_fill(~m, -30000.0)
    return torch.matmul(torch.softmax(s, -1).to(v.dtype), v)


_LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
# one call = BH * L / 128 query tiles, all unrolled (~10 instructions each); cap the tiles per call
MAX_TILES = int(os.environ.get("LAYA_SWA_MAX_TILES", str(1 << 13)))

try:
    import torch
    from torch_neuronx import nki_op
    from torch_neuronx.nki_hop import wrap_nki

    _fwd = wrap_nki(swa_band_kernel)
    if _fwd is None:
        raise ImportError("stubbed torch_neuronx")

    @nki_op("laya_attn::swa_band", mutates_args={})
    def swa_band_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bmin: torch.Tensor,
                    bmax: torch.Tensor) -> torch.Tensor:
        """q, k, v [BH, L, 64] (q pre-scaled); bmin/bmax [BH, L, 1] fp32. Returns o [BH, L, 64]."""
        BH = q.shape[0]
        grid = (_LNC,) if (_LNC > 1 and BH % _LNC == 0) else ()
        return _fwd[grid](q, k, v, bmin, bmax)
except (ImportError, AttributeError):  # CPU / simulator environments
    swa_band_op = None


def swa_band(q, k, v, b, scale):
    """Same interface as nki_attn.attention_bounds: q,k,v [n,H,L,D]; b = (bmin, bmax) [n*H, L, 1]. Returns
    [n,H,L,D]. Chunks B*H so one call holds <= MAX_TILES query tiles."""
    import torch
    n, H, L, Dh = q.shape
    BH = n * H
    qf, kf, vf = (q * scale).reshape(BH, L, Dh), k.reshape(BH, L, Dh), v.reshape(BH, L, Dh)
    op = swa_band_op if swa_band_op is not None else swa_band_ref
    step = max(1, MAX_TILES // (L // P))
    if _LNC > 1 and step >= _LNC:
        step -= step % _LNC
    if BH <= step:
        o = op(qf, kf, vf, b[0], b[1])
    else:
        o = torch.cat([op(qf[s:s + step], kf[s:s + step], vf[s:s + step], b[0][s:s + step], b[1][s:s + step])
                       for s in range(0, BH, step)], 0)
    return o.reshape(n, H, L, Dh)
