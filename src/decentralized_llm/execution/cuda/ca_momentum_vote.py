# pyright: reportMissingParameterType=false
"""One Triton tile per 256-coordinate tensor block across all packed workers."""

import triton.language as tl
from triton.language.extra.cuda import libdevice

from .ca_sign_accuracy import _add, _uniform
from .kernels import jit


@jit
def _pool(x, partner, PAIR: tl.constexpr):
    if PAIR:
        return x + tl.gather(x, tl.broadcast_to(partner[:, None], x.shape), axis=0)
    return tl.broadcast_to(tl.sum(x, 0)[None, :], x.shape)  # pyright: ignore[reportArgumentType]


@jit
def _observe(dst, field: tl.constexpr, value):
    _add(dst, field, tl.sum(value.to(tl.float32), 0))


@jit
def momentum_gate(
    m,
    d,
    g,
    h,
    k,
    w,
    i,
    valid,
    mask,
    step,
    seed,
    count,
    STATS,
    CODES,
    SCALES,
    block,
    blocks,
    SOURCE: tl.constexpr,
    BITS: tl.constexpr,
    PAIR: tl.constexpr,
    N: tl.constexpr,
    W: tl.constexpr,
    T: tl.constexpr,
    B1: tl.constexpr,
):
    # The descriptor starts on a multiple of 256 within the current tensor.
    coord = tl.arange(0, T)
    partner = tl.where(((w + step.to(tl.int32)) & 1) == 0, (w + 1) % N, (w + N - 1) % N)
    partner = tl.where(w < N, partner, 0)
    mm = tl.where(mask, m, 0.0)
    values = mm
    if SOURCE == "message" or SOURCE == "recurrent":
        scale_ptr = SCALES + w * blocks + block
        K: tl.constexpr = 8 // BITS
        if SOURCE == "recurrent":
            addr = (w[:, None] * blocks + block) * (T // K) + coord[None, :] // K
            packed = tl.load(CODES + addr, mask, 0).to(tl.uint32)
            code = (packed >> ((coord[None, :] % K) * BITS)) & ((1 << BITS) - 1)  # pyright: ignore[reportOperatorIssue]
            if BITS == 1:
                oldlevel = code.to(tl.float32) * 2.0 - 1.0
            else:
                oldlevel = code.to(tl.float32) - ((1 << (BITS - 1)) - 1)  # pyright: ignore[reportOperatorIssue]
            prior = oldlevel * tl.load(scale_ptr, w < N, 0.0)[:, None]
            if B1 > 0.5:
                values = tl.fma(g - prior, 1.0 - B1, prior)
            else:
                values = tl.fma(prior - g, B1, g)
            values = tl.where(mask, values, 0.0)
        if BITS == 1:
            scale = tl.div_rn(tl.sum(tl.abs(values), 1), tl.sum(valid.to(tl.float32), 0))
            coin = _uniform(seed, step, k[None, :], w[:, None] + 17) < 0.5
            newcode = ((values > 0) | ((values == 0) & coin)).to(tl.uint32)
            level = newcode.to(tl.float32) * 2.0 - 1.0
        else:
            LIM: tl.constexpr = (1 << (BITS - 1)) - 1  # pyright: ignore[reportOperatorIssue]
            scale = tl.div_rn(tl.max(tl.abs(values), 1), float(LIM))
            level = tl.maximum(
                -LIM, tl.minimum(LIM, libdevice.rint(tl.div_rn(values, tl.where(scale > 0, scale, 1.0)[:, None])))
            )
            newcode = (level + LIM).to(tl.uint32)
        values = tl.where(mask, level * scale[:, None], 0.0)
        if SOURCE == "recurrent":
            shifted = tl.where(mask, newcode, 0) << ((coord[None, :] % K) * BITS)
            byte = tl.sum(tl.reshape(shifted, (W, T // K, K)), 2).to(tl.uint8)
            out = (w[:, None] * blocks + block) * (T // K) + tl.arange(0, T // K)[None, :]
            tl.store(CODES + out, byte, w[:, None] < N)
            tl.store(scale_ptr, scale, w < N)
    elif SOURCE == "count":
        values = (mm > 0).to(tl.float32) - (mm < 0).to(tl.float32)
    elif SOURCE == "direction":
        values = tl.where(mask, d, 0.0)
    total = _pool(values, partner, PAIR)
    exact = _pool(mm, partner, PAIR)
    if PAIR:
        coin = _uniform(seed, step, k[None, :], 1 + tl.minimum(w, partner)[:, None]) < 0.5
    else:
        coin = _uniform(seed, step, k, tl.full((), 1, tl.uint32))[None, :] < 0.5
    positive = (total > 0) | ((total == 0) & coin)
    fp = (exact > 0) | ((exact == 0) & coin)
    keep = ((d > 0) & positive) | ((d < 0) & ~positive)
    if count:
        ok = mask & (h[None, :] != 0)
        right = ok & (positive == (h[None, :] > 0))
        fp_right = ok & (fp == (h[None, :] > 0))
        mag = tl.where(mask, tl.abs(h[None, :]), 0.0)
        _observe(STATS, 0, mask)
        _observe(STATS, 1, ok)
        _observe(STATS, 2, right)
        _observe(STATS, 3, mag)
        _observe(STATS, 4, tl.where(right, mag, 0.0))
        _observe(STATS, 5, mask & (total == 0))
        _observe(STATS, 6, mask & (exact == 0))
        _observe(STATS, 7, mask & (positive == fp))
        _observe(STATS, 8, fp_right)
        _observe(STATS, 9, tl.where(fp_right, mag, 0.0))
        _observe(STATS, 10, mask & (d != 0))
        _observe(STATS, 11, mask & keep)
        denom = _pool(tl.abs(mm), partner, PAIR)
        margin = tl.div_rn(tl.abs(exact), tl.where(denom > 0, denom, 1.0))
        b = (
            (margin > 0).to(tl.int32)
            + (margin > 0.05).to(tl.int32)
            + (margin > 0.20).to(tl.int32)
            + (margin > 0.50).to(tl.int32)
        )
        for j in tl.static_range(5):  # pyright: ignore[reportGeneralTypeIssues]
            bucket = mask & (b == j)
            _observe(STATS, 12 + j, bucket)
            _observe(STATS, 17 + j, bucket & (positive != fp))
        _observe(STATS, 22, tl.where(positive == fp, mag, 0.0))
    return keep
