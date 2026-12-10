# pyright: reportMissingParameterType=false
"""Gather the worker dimension in each tile for exact moment and projection controls."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .kernels import jit


@jit
def _oracle_step(
    P,
    G,
    M,
    V,
    MIX,
    DESC,
    SCALE,
    FINITE,
    COEF,
    LR,
    STEP,
    PREV,
    SV,
    TEACHER,
    TM,
    Q,
    U,
    DIAG,
    SHRINK,
    IDS,
    STRIDE: tl.constexpr,
    N: tl.constexpr,
    W: tl.constexpr,
    TILE: tl.constexpr,
    MODE: tl.constexpr,
    FLOOR: tl.constexpr,
    UNIT_CAP: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    EPS: tl.constexpr,
    STRENGTH: tl.constexpr,
    WARMUP: tl.constexpr,
    B3: tl.constexpr,
    C: tl.constexpr,
    GUARD: tl.constexpr,
    GROUPS: tl.constexpr,
    WARM_END: tl.constexpr,
    LATE: tl.constexpr,
):
    block = tl.program_id(0)
    offset = tl.program_id(1) * TILE
    size = tl.load(DESC + block * 6 + 3)
    if (offset < size) & (tl.load(FINITE) != 0):
        i = offset + tl.arange(0, TILE)
        k = tl.load(DESC + block * 6 + 2) + i
        w = tl.arange(0, W)
        addr = w[:, None] * STRIDE + k[None, :]
        mask = (w[:, None] < N) & (i[None, :] < size)
        g = tl.load(G + addr, mask, 0.0) * tl.load(SCALE + w, w < N, 0.0)[:, None]
        gbar = tl.sum(g, 0) / N
        if MODE == "sync":
            g = tl.broadcast_to(gbar[None, :], (W, TILE))
        m = tl.load(M + addr, mask, 0.0)
        vold = tl.load(V + addr, mask, 0.0)
        m = tl.fma(g - m, 1.0 - B1, m)
        v = vold * B2 + (g * g) * (1.0 - B2)
        corr1 = tl.load(COEF + 3)
        corr2 = tl.load(COEF + 2)
        denominator = tl.sqrt(v) / corr2 + EPS
        d = tl.where(w[:, None] < N, m * corr1 / denominator, 0.0)
        step = tl.load(STEP)
        lr = tl.load(LR).to(tl.float32)
        prev = tl.load(PREV).to(tl.float32)
        active = (step >= WARMUP) & (prev > 0.0) & (STRENGTH > 0.0)
        cap = tl.where(active, 1.0 if UNIT_CAP else N ** (STRENGTH / 2.0), 1.0)
        if FLOOR == "zero":
            floor = tl.where(active, 0.0, 1.0)
        elif FLOOR == "reciprocal":
            floor = 1.0 / cap
        else:
            floor = 1.0
        old = tl.load(SV + k, i < size, 0.0)
        if MODE == "projection":
            gbar = tl.load(TEACHER + k, i < size, 0.0)
        shared = old * B2 + (gbar * gbar) * (1.0 - B2)
        tl.store(SV + k, shared, i < size)
        denominator_mean = tl.sqrt(shared) / corr2 + EPS
        mixed = tl.load(MIX + addr, mask, 0.0)
        if MODE == "projection":
            tm = tl.load(TM + k, i < size, 0.0)
            tm = tl.fma(gbar - tm, 1.0 - B1, tm)
            tl.store(TM + k, tm, i < size)
            target = tm * corr1 / denominator_mean
            lower = tl.minimum(floor * d, cap * d)
            upper = tl.maximum(floor * d, cap * d)
            low_mean = tl.sum(lower, 0) / N
            high_mean = tl.sum(upper, 0) / N
            # Triton types min/max reductions as a tensor-or-index-tuple union. These calls return values.
            left = tl.min(tl.where(w[:, None] < N, lower, float("inf")), 0)
            right = tl.max(tl.where(w[:, None] < N, upper, -float("inf")), 0)
            nearest = tl.minimum(high_mean, tl.maximum(low_mean, target))
            for _ in range(32):
                mid = (left + right) * 0.5  # pyright: ignore[reportOperatorIssue]
                bounded = tl.minimum(upper, tl.maximum(lower, mid[None, :]))  # pyright: ignore[reportArgumentType]
                increase = tl.sum(bounded, 0) / N < nearest
                left = tl.where(increase, mid, left)
                right = tl.where(increase, right, mid)
            z = tl.minimum(upper, tl.maximum(lower, ((left + right) * 0.5)[None, :]))  # pyright: ignore[reportArgumentType, reportOperatorIssue]
            z = tl.where(
                target[None, :] <= low_mean[None, :], lower, tl.where(target[None, :] >= high_mean[None, :], upper, z)
            )
            x = tl.load(P + addr, mask, 0.0)
            q = tl.load(Q + addr, mask, 0.0)
            u = tl.load(U + addr, mask, 0.0)
            residual = (x - mixed) / tl.where(prev > 0.0, prev, 1.0)
            q = tl.where(prev > 0.0, q + (1.0 - B3) * (residual * residual - q), q)
            ratio = tl.minimum(1.0, tl.maximum(0.0, q / (C * u + GUARD)))
            mom = (1.0 - B1) / (1.0 + B1)
            factor = (mom + (1.0 - mom) * ratio) / (mom + (1.0 / N - mom) * ratio)
            est = d * tl.where(active, libdevice.pow(factor, STRENGTH / 2.0), 1.0)
            tl.store(Q + addr, q, mask)
            tl.store(U + addr, tl.where(lr > 0.0, u + (1.0 - B3) * (z * z - u), u), mask)
            ca_err = tl.sum(est, 0) / N - target
            proj_err = tl.sum(z, 0) / N - target
            outside = (target < low_mean) | (target > high_mean)
            xc = x - tl.sum(x, 0)[None, :] / N  # pyright: ignore[reportArgumentType]
            dis = tl.sum(tl.where(w[:, None] < N, xc * xc, 0.0), 0) / N
            phase = tl.where(step < WARM_END, 0, tl.where(step >= LATE, 2, 1))
            dst = DIAG + (phase * GROUPS + tl.load(IDS + block)) * 6
            tl.atomic_add(dst, tl.sum(tl.where(i < size, ca_err * ca_err, 0.0), 0).to(tl.float64))
            tl.atomic_add(dst + 1, tl.sum(tl.where(i < size, proj_err * proj_err, 0.0), 0).to(tl.float64))
            tl.atomic_add(dst + 2, tl.sum(tl.where(i < size, target * target, 0.0), 0).to(tl.float64))
            tl.atomic_add(dst + 3, tl.sum(((i < size) & outside).to(tl.int32), 0).to(tl.float64))
            tl.atomic_add(dst + 4, tl.sum((i < size).to(tl.int32), 0).to(tl.float64))
            tl.atomic_add(dst + 5, tl.sum(tl.where(i < size, dis, 0.0), 0).to(tl.float64))
            if FLOOR != "one":
                if active & (lr > 0.0):
                    dst_shrink = SHRINK + (phase * GROUPS + tl.load(IDS + block)) * 7
                    lo1 = tl.sum(tl.minimum(d, cap * d), 0) / N
                    hi1 = tl.sum(tl.maximum(d, cap * d), 0) / N
                    err1 = tl.minimum(hi1, tl.maximum(target, lo1)) - target
                    tl.atomic_add(dst_shrink + 5, tl.sum(tl.where(i < size, err1 * err1, 0.0), 0).to(tl.float64))
                    tl.atomic_add(
                        dst_shrink + 6, tl.sum(tl.where(i < size, proj_err * proj_err, 0.0), 0).to(tl.float64)
                    )
        elif MODE == "sync":
            z = d
            mixed = tl.load(P + addr, mask, 0.0)
        else:
            if MODE == "pooled_lag":
                old_corr = libdevice.sqrt(
                    1.0 - libdevice.pow(tl.full((), B2, tl.float64), tl.maximum(1, step).to(tl.float64))
                ).to(tl.float32)
                ratio = ((tl.sqrt(tl.sum(vold, 0) / N) / old_corr + EPS) / (tl.sqrt(old) / old_corr + EPS))[None, :]
            elif MODE == "pooled":
                ratio = ((tl.sqrt(tl.sum(v, 0) / N) / corr2 + EPS) / denominator_mean)[None, :]
            else:
                ratio = denominator / denominator_mean[None, :]
            if FLOOR == "one":
                if MODE != "unrestricted":
                    ratio = tl.minimum(N**0.5, tl.maximum(1.0, ratio))
                z = d * tl.where(active, libdevice.pow(ratio, STRENGTH), 1.0)
            else:
                z = d * tl.maximum(floor, tl.minimum(cap, libdevice.pow(ratio, STRENGTH)))
        if FLOOR != "one":
            if active & (lr > 0.0):
                mag = tl.abs(d)
                applied = tl.abs(z)
                phase = tl.where(step < WARM_END, 0, tl.where(step >= LATE, 2, 1))
                dst = SHRINK + (phase * GROUPS + tl.load(IDS + block)) * 7
                tl.atomic_add(dst, tl.sum(tl.sum((mask & (mag > 0)).to(tl.int32), 0), 0).to(tl.float64))
                tl.atomic_add(dst + 1, tl.sum(tl.sum((mask & (applied < mag)).to(tl.int32), 0), 0).to(tl.float64))
                tl.atomic_add(
                    dst + 2, tl.sum(tl.sum((mask & (mag > 0) & (applied == 0)).to(tl.int32), 0), 0).to(tl.float64)
                )
                tl.atomic_add(dst + 3, tl.sum(tl.sum(tl.where(mask, mag, 0.0), 0), 0).to(tl.float64))
                tl.atomic_add(
                    dst + 4, tl.sum(tl.sum(tl.where(mask, tl.maximum(0.0, mag - applied), 0.0), 0), 0).to(tl.float64)
                )
        decay = tl.where(tl.load(DESC + block * 6 + 5) != 0, tl.load(COEF), 1.0)
        tl.store(P + addr, mixed * decay - lr * z, mask)
        tl.store(M + addr, m, mask)
        tl.store(V + addr, v, mask)


def oracle_step(opt, teacher):
    ca = opt.ca
    state = ca.oracle
    cfg = ca.cfg
    if state.sign_stats is not None or state.accuracy_stats is not None or state.momentum is not None:
        from .ca_teacher_sign import sign_step

        sign_step(opt, teacher)
        return
    tile = 128
    fallback = state.shared_v
    _oracle_step[(len(opt.descriptors), triton.cdiv(opt.block, tile))](
        opt.arena,
        opt.gradients,
        opt.first_moment_storage,
        opt.second_moment_storage,
        opt.scratch if opt.workers > 1 else opt.arena,
        opt.descriptors,
        opt.scales,
        opt.finite,
        opt.coefficients,
        opt.lr,
        opt.completed,
        ca.previous_lr,
        state.shared_v,
        teacher if teacher is not None else fallback,
        state.teacher_m if state.teacher_m is not None else fallback,
        ca.q,
        ca.u,
        state.diagnostics if state.diagnostics is not None else fallback,
        state.shrinkage if state.shrinkage is not None else fallback,
        opt.oracle_layer_ids,
        opt.stride,
        opt.workers,
        triton.next_power_of_2(opt.workers),
        tile,
        state.mode,
        cfg.ca_oracle_floor,
        cfg.ca_projection_unit_cap,
        cfg.beta1,
        cfg.beta2,
        cfg.eps,
        cfg.ca_gamma,
        cfg.ca_warmup_steps,
        cfg.ca_beta3,
        ca.coefficient,
        cfg.ca_eps,
        len(state.layers),
        state.warm_end,
        state.late_start,
        enable_fp_fusion=False,
    )
