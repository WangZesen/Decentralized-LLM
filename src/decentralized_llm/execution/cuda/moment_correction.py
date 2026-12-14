# pyright: reportMissingParameterType=false
"""One tensor-local block across packed workers. Exchange is emulated in registers."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from decentralized_llm.algorithms.momentum_vote import BLOCK

from .ca_momentum_vote import _pool
from .kernels import jit


@jit
def _decoded(x, BITS: tl.constexpr, SIGNED: tl.constexpr):
    if BITS == 32:
        return x
    limit: tl.constexpr = (1 << (BITS - SIGNED)) - 1  # pyright: ignore[reportOperatorIssue]
    scale = tl.div_rn(tl.max(tl.abs(x), 1), float(limit))
    code = libdevice.rint(tl.div_rn(x, tl.where(scale > 0, scale, 1.0)[:, None]))
    return tl.maximum(-limit if SIGNED else 0, tl.minimum(limit, code)) * scale[:, None]


@jit
def _update(
    P,
    G,
    M,
    V,
    DESC,
    SCALE,
    FINITE,
    COEF,
    STEP,
    STRIDE: tl.constexpr,
    N: tl.constexpr,
    W: tl.constexpr,
    TILE: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    EPS: tl.constexpr,
    FIRST: tl.constexpr,
    SECOND: tl.constexpr,
    FEEDBACK: tl.constexpr,
    SECOND_FEEDBACK: tl.constexpr,
    FIRST_AFTER: tl.constexpr,
    SECOND_AFTER: tl.constexpr,
    CONSERVE_SECOND: tl.constexpr,
    BITS: tl.constexpr,
    PAIR: tl.constexpr,
):
    block = tl.program_id(0)
    offset = tl.program_id(1) * TILE
    size = tl.load(DESC + block * 6 + 3)
    if (offset < size) & (tl.load(FINITE) != 0):
        i = offset + tl.arange(0, TILE)
        w = tl.arange(0, W)
        mask = (w[:, None] < N) & (i[None, :] < size)
        addr = w[:, None] * STRIDE + tl.load(DESC + block * 6 + 2) + i[None, :]
        m = tl.load(M + addr, mask, 0.0)
        v = tl.load(V + addr, mask, 0.0)
        g = tl.load(G + addr, mask, 0.0) * tl.load(SCALE + w, w < N, 0.0)[:, None]
        if B1 > 0.5:
            m = tl.fma(g - m, 1.0 - B1, m)
        else:
            m = tl.fma(m - g, B1, g)
        v = v * B2 + (g * g) * (1.0 - B2)
        step = tl.load(STEP).to(tl.int32)
        partner = tl.where(((w + step) & 1) == 0, (w + 1) % N, (w + N - 1) % N)
        partner = tl.where(w < N, partner, 0)
        count: tl.constexpr = 2 if PAIR else N  # pyright: ignore[reportAssignmentType]
        corrected_m, corrected_v = m, v
        if FIRST > 0:
            q = _decoded(m, BITS, True)
            corrected_m = m + FIRST * (_pool(q, partner, PAIR) / count - q)
        if SECOND > 0:
            qv = v
            if BITS != 32:
                # A one-ULP difference at a half-level can change the transmitted code.
                qr = _decoded(tl.sqrt_rn(v), BITS, False)
                qv = qr * qr
            if CONSERVE_SECOND:
                if PAIR:
                    other = tl.gather(qv, tl.broadcast_to(partner[:, None], qv.shape), axis=0)
                    delta = (other - qv) / 2
                else:
                    delta = _pool(qv, partner, PAIR) / N - qv
                corrected_v = tl.maximum(0.0, v + SECOND * delta)
            else:
                target = (v + tl.maximum(0.0, _pool(qv, partner, PAIR) - qv)) / count
                corrected_v = v + SECOND * (target - v)
        numerator = m if FIRST_AFTER else corrected_m
        variance = v if SECOND_AFTER else corrected_v
        denom = tl.sqrt(variance) / tl.load(COEF + 2) + EPS
        p = tl.load(P + addr, mask, 0.0)
        decay = tl.load(DESC + block * 6 + 5)
        p = p * tl.where(decay != 0, tl.load(COEF), 1.0) - tl.load(COEF + 1) * numerator / denom
        tl.store(P + addr, p, mask)
        tl.store(M + addr, corrected_m if FEEDBACK else m, mask)
        tl.store(V + addr, corrected_v if SECOND_FEEDBACK else v, mask)


def correct_step(opt, cfg, descriptors):
    _update[(len(descriptors), opt.block // BLOCK)](
        opt.arena,
        opt.gradients,
        opt.first_moment_storage,
        opt.second_moment_storage,
        descriptors,
        opt.scales,
        opt.finite,
        opt.coefficients,
        opt.completed,
        opt.stride,
        opt.workers,
        triton.next_power_of_2(opt.workers),
        BLOCK,
        cfg.beta1,
        cfg.beta2,
        cfg.eps,
        cfg.moment_first_weight,
        cfg.moment_second_weight,
        cfg.moment_feedback,
        cfg.moment_second_feedback,
        cfg.moment_first_after_update,
        cfg.moment_second_after_update,
        cfg.moment_conserve_second,
        cfg.moment_bits,
        cfg.moment_scope == "pair",
        enable_fp_fusion=False,
    )
