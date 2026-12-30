# source: infinity_v3_neuron/kernels/mb_block.py (this package; LN, kb_accum / range_select masking, softmax, P^T, PV,
#   o_proj and residual code); modified: several sequences per step (T = 512 tokens), weights-stationary feature-major
#   q / k projection, rotate-half as a +/-1 permutation matmul, contiguous [128, T] RoPE ops, no q / k PE transposes.
"""Multi-sequence ModernBERT attention half (``x + attn(attn_norm(x))``), L = 128 / 256 / 384 / 512.

Same math and roundings as ``mb_block`` (u bf16, qkv bf16, rotary in fp32 with one bf16 rounding of q' / k', q' scaled
by 1/8 exactly, P bf16, o bf16, fp32 residual add), different schedule:

  step     SP = 512 // L sequences (fewer when B is not a multiple; 1 at 384 / 512), T = SP * L tokens
  LN       per token tile (bn_stats / bn_aggr, one rsqrt per step), u^T [128, H/128, T] by DMA transpose
  q / k    feature-major: per 128-feature tile c (heads 2c / 2c + 1 on partitions 0-63 / 64-127), PSUM [128, T] =
           sum_kt stationary Wqkv^T[kt, c] (128 x 128) * moving u^T[kt] (128 x T). That is the head-pair layout the
           row-tiled QK^T reads, so q / k need no PE transposes.
  RoPE     raw = bf16(PSUM); rot = R^T raw (one matmul with the +/-1 rotate-half permutation R, exact);
           q' = bf16(raw * cos + rot * sin) with tables [128, T] (lane p: dim p % 64; column: position in its row),
           q tables pre-scaled by 1/8.
  v        token-major per token tile (as mb_block)
  attention, o_proj, residual: mb_block's code per (sequence, head group, query tile)

Kernels:
  mb_block_ms_global_kernel(x, g, wqkv, wo, cs, rot, kb, eps, ln)
  mb_block_ms_sliding_kernel(x, g, wqkv, wo, cs, rot, bnd, eps, ln)
  x [B*L, H] bf16; g [128, H] fp32; wqkv [H, 3H] bf16 (Wqkv^T); wo [H, H] bf16 (Wo^T)
  cs  [2, 128, L] fp32: cs[0, p, j] = cos[j, p % 64], cs[1] = sin (rope_cs); one table for all rows
  rot [128, 128] bf16: rot_matrix() (stationary operand of the rotate-half matmul)
  kb  [B, L] bf16 key bias (global) / bnd [128, B*nt*2] fp32 (sliding, mb_block.pack_seq_bounds)
Output y [B*L, H] bf16. Limits: as mb_block, plus shared position tables.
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

from .mb_block import (D, FMAX, KB_NEG, P, QSCALE, _FP32_MIN, _s_width, div_ceil, head_group,  # noqa: F401
                       kernel_assert, pack_seq_bounds)

SEQ_LENS = (128, 256, 384, 512)
STEP_TOKENS = 512
# software-pipeline lookahead in steps (INFINITY_NEURON_MBMS_PIPE, trace-time; 0 = sequential)
_PIPE = int(__import__("os").environ.get("INFINITY_NEURON_MBMS_PIPE", "1"))


def step_seqs(L, Bp):
    """Sequences per step: the largest SP <= 512 // L dividing Bp."""
    sp = max(1, STEP_TOKENS // L)
    while Bp % sp:
        sp -= 1
    return sp


def _body(x_hbm, g_hbm, wqkv_hbm, wo_hbm, cs_hbm, rot_hbm, msk_hbm, eps, ln, sliding):
    R, H = x_hbm.shape
    NH = H // D
    kernel_assert(NH * D == H and H % P == 0, "H must be a multiple of 128 (heads of 64)")
    kernel_assert(tuple(wqkv_hbm.shape) == (H, 3 * H), "wqkv must be [H, 3H]")
    kernel_assert(tuple(wo_hbm.shape) == (H, H), "wo must be [H, H]")
    kernel_assert(tuple(g_hbm.shape) == (P, H), "g must be [128, H]")
    kernel_assert(tuple(rot_hbm.shape) == (P, P), "rot must be [128, 128]")
    two, pc, L = cs_hbm.shape
    kernel_assert(two == 2 and pc == P, "cs must be [2, 128, L]")
    kernel_assert(L in SEQ_LENS, "mb_block_ms needs L in (128, 256, 384, 512)")
    kernel_assert(R % L == 0, "x must be [B*L, H]")
    B = R // L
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
    SP = step_seqs(L, Bp)
    T = SP * L
    ntw = SP * nt
    n_steps = Bp // SP
    n_k = H // P
    n_ko = div_ceil(H, FMAX)
    NG = NH // G
    NP = G // 2
    GT = G * nt
    half = GT // 2
    SW = _s_width(L)
    fmax = nl.tile_size.bn_stats_fmax
    n_ch = div_ceil(H, fmax)
    kernel_assert(H % n_ch == 0, "H must split into equal bn_stats chunks")
    csz = H // n_ch
    dt = x_hbm.dtype

    y_hbm = nl.ndarray((R, H), dtype=dt, buffer=nl.shared_hbm)

    # ---------------- resident weights / constants ----------------
    wqkv = nl.ndarray((P, n_k, 3 * H), dtype=wqkv_hbm.dtype, buffer=nl.sbuf)
    wo = nl.ndarray((P, n_k, H), dtype=wo_hbm.dtype, buffer=nl.sbuf)
    for kt in range(n_k):
        nisa.dma_copy(dst=wqkv[:, kt, :], src=wqkv_hbm[kt * P:(kt + 1) * P, 0:3 * H])
        nisa.dma_copy(dst=wo[:, kt, :], src=wo_hbm[kt * P:(kt + 1) * P, 0:H])
    rotm = nl.ndarray((P, P), dtype=rot_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=rotm, src=rot_hbm[0:P, 0:P])
    if ln:
        ga = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ga, src=g_hbm[0:P, 0:H])
        eps_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=eps)
    if not sliding:
        ones = nl.ndarray((P, P), dtype=dt, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
    # RoPE tables over a whole step: [128, T], the row's table repeated SP times; q tables * 1/8 (exact)
    ck = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    sk = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    for sp in range(SP):
        nisa.dma_copy(dst=ck[:, sp * L:(sp + 1) * L], src=cs_hbm[0, 0:P, 0:L])
        nisa.dma_copy(dst=sk[:, sp * L:(sp + 1) * L], src=cs_hbm[1, 0:P, 0:L])
    cq = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    sq = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=cq, data=ck, op0=nl.multiply, operand0=QSCALE, engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=sq, data=sk, op0=nl.multiply, operand0=QSCALE, engine=nisa.engine.scalar)

    def front(si):
        """Step si: x rows, LN, u^T, feature-major q' / k' [128, n_k, T], token-major v [128, ntw, H], masks."""
        r0 = pid * Bp + si * SP                     # first sequence (row of B) of the step
        row0 = r0 * L
        xr = nl.ndarray((P, ntw, H), dtype=dt, buffer=nl.sbuf)
        for t in range(ntw):
            nisa.dma_copy(dst=xr[:, t, :], src=x_hbm[nl.ds(row0 + t * P, P), 0:H])
        if ln:
            mv = nl.ndarray((P, ntw, 2), dtype=nl.float32, buffer=nl.sbuf)
            for t in range(ntw):
                stats = nl.ndarray((P, 6 * n_ch), dtype=nl.float32, buffer=nl.sbuf)
                for c in range(n_ch):
                    nisa.bn_stats(dst=stats[:, c * 6:(c + 1) * 6], data=xr[:, t, c * csz:(c + 1) * csz])
                nisa.bn_aggr(dst=mv[:, t, :], data=stats)
            rstd = nl.ndarray((P, ntw, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=rstd, op=nl.rsqrt, data=mv[:, :, 1:2], bias=eps_sb)
            xn = nl.ndarray((P, ntw, H), dtype=dt, buffer=nl.sbuf)
            for t in range(ntw):
                u = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=u, data=xr[:, t, :], op0=nl.subtract, operand0=mv[:, t, 0:1],
                                          op1=nl.multiply, operand1=ga)
                nisa.activation(dst=xn[:, t, :], op=nl.copy, data=u, scale=rstd[:, t, :])
        else:
            xn = xr
        uT = nl.ndarray((P, n_k, T), dtype=dt, buffer=nl.sbuf)
        for t in range(ntw):
            for kt in range(n_k):
                nisa.dma_transpose(dst=uT[:, kt, t * P:(t + 1) * P], src=xn[:, t, kt * P:(kt + 1) * P])

        # ---------------- q / k: feature-major projection + rotate-half matmul + RoPE ----------------
        qf = nl.ndarray((P, n_k, T), dtype=dt, buffer=nl.sbuf)
        kf = nl.ndarray((P, n_k, T), dtype=dt, buffer=nl.sbuf)
        for qk in range(2):
            dst_t = qf
            ctab = cq
            stab = sq
            if qk == 1:
                dst_t = kf
                ctab = ck
                stab = sk
            for c in range(n_k):
                col = qk * H + c * P
                pj = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                for kt in range(n_k):
                    nisa.nc_matmul(dst=pj[:, 0:T], stationary=wqkv[:, kt, col:col + P], moving=uT[:, kt, :],
                                   accumulate=(kt > 0))
                raw = nl.ndarray((P, T), dtype=dt, buffer=nl.sbuf)
                nisa.activation(dst=raw, op=nl.copy, data=pj[:, 0:T])
                pr = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pr[:, 0:T], stationary=rotm, moving=raw, accumulate=False)
                xc = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
                xs = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=xc, data1=raw, data2=ctab, op=nl.multiply, engine=nisa.engine.gpsimd)
                nisa.tensor_tensor(dst=xs, data1=pr[:, 0:T], data2=stab, op=nl.multiply, engine=nisa.engine.vector)
                if (qk * n_k + c) % 2 == 0:
                    nisa.tensor_tensor(dst=dst_t[:, c, :], data1=xc, data2=xs, op=nl.add, engine=nisa.engine.gpsimd)
                else:
                    nisa.tensor_tensor(dst=dst_t[:, c, :], data1=xc, data2=xs, op=nl.add, engine=nisa.engine.vector)

        # ---------------- v: token-major per token tile ----------------
        vt = nl.ndarray((P, ntw, H), dtype=dt, buffer=nl.sbuf)
        for t in range(ntw):
            for ko in range(n_ko):
                k0 = ko * FMAX
                nk = min(FMAX, H - k0)
                pv = nl.ndarray((P, FMAX), dtype=nl.float32, buffer=nl.psum)
                for kt in range(n_k):
                    nisa.nc_matmul(dst=pv[:, 0:nk], stationary=uT[:, kt, t * P:(t + 1) * P],
                                   moving=wqkv[:, kt, 2 * H + k0:2 * H + k0 + nk], accumulate=(kt > 0))
                if (t * n_ko + ko) % 2 == 0:
                    nisa.activation(dst=vt[:, t, k0:k0 + nk], op=nl.copy, data=pv[:, 0:nk])
                else:
                    nisa.tensor_copy(dst=vt[:, t, k0:k0 + nk], src=pv[:, 0:nk], engine=nisa.engine.vector)

        # ---------------- masks of the step's sequences ----------------
        masks = []
        for sp in range(SP):
            r = r0 + sp
            if sliding:
                bt = nl.ndarray((P, nt * 2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=bt[...], src=msk_hbm.ap([[B * nt * 2, P], [1, nt * 2]], offset=r * nt * 2))
                masks.append(bt)
            else:
                kbt = nl.ndarray((P, NP, L), dtype=dt, buffer=nl.sbuf)
                for e in range(2):
                    nisa.dma_copy(dst=kbt[e * D:e * D + 1, :, :],
                                  src=msk_hbm.ap([[L, 1], [0, NP], [1, L]], offset=r * L))
                masks.append(kbt)
        return (xr, qf, kf, vt, masks)

    def back(si, st):
        """Step si: attention per (sequence, head group, query tile), o_proj and residual per token tile."""
        xr, qf, kf, vt, masks = st
        r0 = pid * Bp + si * SP
        row0 = r0 * L
        o_sb = nl.ndarray((P, ntw, H), dtype=dt, buffer=nl.sbuf)
        for sp in range(SP):
            c0 = sp * L
            msk = masks[sp]
            for gi in range(NG):
                h0 = gi * G
                for t in range(nt):
                    q0 = c0 + t * P
                    s_ev = nl.ndarray((P, NP, SW), dtype=nl.float32, buffer=nl.psum)
                    s_od = nl.ndarray((P, NP, SW), dtype=nl.float32, buffer=nl.psum)
                    if not sliding:
                        for e in range(2):
                            s_h = s_ev
                            if e == 1:
                                s_h = s_od
                            if SW == L and NP * L <= FMAX:
                                nisa.nc_matmul(dst=s_h[:, :, 0:L].flatten_dims(1, 2),
                                               stationary=ones[e * D:e * D + 1, 0:P],
                                               moving=msk[e * D:e * D + 1, :, :].flatten_dims(1, 2),
                                               tile_position=(e * D, 0), tile_size=(32, P), accumulate=False)
                            else:
                                for pp in range(NP):
                                    nisa.nc_matmul(dst=s_h[:, pp, 0:L], stationary=ones[e * D:e * D + 1, 0:P],
                                                   moving=msk[e * D:e * D + 1, pp, :],
                                                   tile_position=(e * D, 0), tile_size=(32, P), accumulate=False)
                    for pp in range(NP):
                        c = (h0 + 2 * pp) // 2               # feature tile of head pair (h0 + 2pp, h0 + 2pp + 1)
                        nisa.nc_matmul(dst=s_ev[:, pp, 0:L], stationary=qf[0:D, c, q0:q0 + P],
                                       moving=kf[0:D, c, c0:c0 + L], tile_position=(0, 0), tile_size=(D, P),
                                       accumulate=not sliding)
                        nisa.nc_matmul(dst=s_od[:, pp, 0:L], stationary=qf[D:P, c, q0:q0 + P],
                                       moving=kf[D:P, c, c0:c0 + L], tile_position=(D, 0), tile_size=(D, P),
                                       accumulate=not sliding)

                    s_views = []
                    for hl in range(G):
                        if hl % 2 == 0:
                            s_views.append(s_ev[:, hl // 2, 0:L])
                        else:
                            s_views.append(s_od[:, hl // 2, 0:L])

                    x_views = []
                    nb_views = []
                    if sliding:
                        sc = nl.ndarray((P, G, L), dtype=nl.float32, buffer=nl.sbuf)
                        rmax = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                        for hl in range(G):
                            nisa.range_select(
                                dst=sc[:, hl, :], on_true_tile=s_views[hl],
                                comp_op0=nl.greater_equal, comp_op1=nl.less,
                                bound0=msk[:, 2 * t:2 * t + 1], bound1=msk[:, 2 * t + 1:2 * t + 2],
                                reduce_op=nl.maximum, reduce_res=rmax[:, hl:hl + 1],
                                reduce_cmd=nisa.reduce_cmd.reset_reduce, range_start=0, on_false_value=_FP32_MIN,
                            )
                        nmax = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=nmax[...], data=rmax[...], op0=nl.multiply, operand0=-1.0)
                        for hl in range(G):
                            x_views.append(sc[:, hl, :])
                            nb_views.append(nmax[:, hl:hl + 1])
                    else:
                        nm2 = nl.ndarray((P, 2, NP), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=nm2[:, 0, :], op=nl.maximum, data=s_ev[:, :, 0:L], axis=2, negate=True)
                        nisa.tensor_reduce(dst=nm2[:, 1, :], op=nl.maximum, data=s_od[:, :, 0:L], axis=2, negate=True)
                        for hl in range(G):
                            x_views.append(s_views[hl])
                            nb_views.append(nm2[:, hl % 2, hl // 2:hl // 2 + 1])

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
                        vc = (h0 + hl) * D
                        for kb in range(nt):
                            nisa.nc_matmul(dst=o_ps[:, hl, :], stationary=pt[:, hl * nt + kb, :],
                                           moving=vt[:, sp * nt + kb, vc:vc + D], accumulate=(kb > 0))
                    rinv = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=rinv[...], data=rsum[...])
                    o3 = o_sb[:, sp * nt + t, h0 * D:(h0 + G) * D].reshape((P, G, D))
                    nisa.tensor_tensor(dst=o3, data1=o_ps[...],
                                       data2=rinv.ap(pattern=[[G, P], [1, G], [0, D]], offset=0), op=nl.multiply)

        # ---------------- o_proj + residual, per token tile ----------------
        for t in range(ntw):
            oTp = nl.ndarray((P, n_k, P), dtype=dt, buffer=nl.psum)
            for kt in range(n_k):
                nisa.nc_transpose(dst=oTp[:, kt, :], data=o_sb[:, t, kt * P:(kt + 1) * P], engine=nisa.engine.tensor)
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

    if _PIPE and n_steps > 1:
        depth = min(_PIPE, n_steps - 1)
        ready = []
        for j in range(depth):
            ready.append(front(j))
        for si in range(n_steps):
            if si + depth < n_steps:
                ready.append(front(si + depth))
            back(si, ready[0])
            ready = ready[1:]
    else:
        for si in range(n_steps):
            back(si, front(si))

    return y_hbm


@_jit
def mb_block_ms_global_kernel(x, g, wqkv, wo, cs, rot, kb, eps=1e-5, ln=1):
    """Multi-sequence ModernBERT global-attention block (key-bias masking). Returns y [B*L, H]."""
    return _body(x, g, wqkv, wo, cs, rot, kb, eps, ln, False)


@_jit
def mb_block_ms_sliding_kernel(x, g, wqkv, wo, cs, rot, bnd, eps=1e-5, ln=1):
    """Multi-sequence ModernBERT sliding-window block (per-query bounds, pack_seq_bounds). Returns y [B*L, H]."""
    return _body(x, g, wqkv, wo, cs, rot, bnd, eps, ln, True)


# ------------------------------------------------------------------------------------------------ host helpers
def rot_matrix(dtype=np.float32):
    """[128, 128] stationary operand of the rotate-half matmul: out[m] = sum_k rot[k, m] * in[k] gives, per 64-lane
    head half, rotate_half(x) = cat(-x[32:64], x[0:32]) (exact: one +/-1 term per output)."""
    r = np.zeros((P, P), dtype=np.float32)
    for m in range(P):
        d = m % D
        if d < D // 2:
            r[m + D // 2, m] = -1.0
        else:
            r[m - D // 2, m] = 1.0
    return r.astype(dtype)


def rope_cs(cos, sin):
    """[L, 64] (or [1, L, 64]) cos / sin -> cs [2, 128, L] fp32, cs[i, p, j] = table_i[j, p % 64]. torch or numpy."""
    if hasattr(cos, "permute"):
        import torch
        c = cos.reshape(-1, cos.shape[-1]).float().t()
        s = sin.reshape(-1, sin.shape[-1]).float().t()
        return torch.stack((torch.cat((c, c), 0), torch.cat((s, s), 0))).contiguous()
    c = np.asarray(cos, np.float32).reshape(-1, cos.shape[-1]).T
    s = np.asarray(sin, np.float32).reshape(-1, sin.shape[-1]).T
    return np.ascontiguousarray(np.stack((np.concatenate((c, c), 0), np.concatenate((s, s), 0))))


def supported(hidden, n_heads, head_dim, seq_len):
    """Whether the multi-sequence kernel handles this layer shape."""
    return (head_dim == D and n_heads * D == hidden and hidden % P == 0 and seq_len in SEQ_LENS
            and head_group(n_heads, seq_len) > 0)
