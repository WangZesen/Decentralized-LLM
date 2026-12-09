# pyright: reportMissingParameterType=false
"""Stateless sign corruption, vote calibration and phase-wise geometry on packed workers."""

import triton
import triton.language as tl

from .kernels import jit


@jit
def _uniform(seed, step, k, stream):
    key = (seed.to(tl.uint32) + step.to(tl.uint32) * 0x9E3779B9) ^ (stream.to(tl.uint32) * 0x85EBCA6B)
    x = k.to(tl.uint32) ^ key
    x = (x ^ (x >> 16)) * 0x7FEB352D
    x = (x ^ (x >> 15)) * 0x846CA68B
    return ((x ^ (x >> 16)) >> 8).to(tl.float32) * (2.0**-24)


@jit
def _add(ptr, field: tl.constexpr, value):
    tl.atomic_add(ptr + field, tl.sum(value.to(tl.float32), 0).to(tl.float64), sem="relaxed")


@jit
def accuracy_gate(
    d,
    h,
    k,
    w,
    valid,
    mask,
    step,
    seed,
    calibr,
    stats,
    count,
    SOURCE: tl.constexpr,
    PROB: tl.constexpr,
    FIRST_CALIBRATION: tl.constexpr,
    N: tl.constexpr,
):
    target = (h > 0).to(tl.int32) - (h < 0).to(tl.int32)
    local = (d > 0).to(tl.int32) - (d < 0).to(tl.int32)
    tally = tl.sum(tl.where(mask, local, 0), 0)
    tie = _uniform(seed, step, k, tl.full((), 1, tl.uint32)) < 0.5
    vote = tl.where(tally == 0, tl.where(tie, 1, -1), tl.where(tally > 0, 1, -1))  # pyright: ignore[reportOperatorIssue]
    if FIRST_CALIBRATION:
        _add(calibr, 0, valid & (target < 0))
        _add(calibr, 1, valid & (target < 0) & (vote < 0))
        _add(calibr, 2, valid & (target > 0))
        _add(calibr, 3, valid & (target > 0) & (vote > 0))
        return tl.full(d.shape, 1, tl.int1)
    else:
        if SOURCE == "independent":
            u = _uniform(seed, step, k[None, :], w[:, None] + 2)
        else:
            u = _uniform(seed, step, k, tl.full((), 2, tl.uint32))[None, :]
        if SOURCE == "vote":
            chosen = vote[None, :]
        elif SOURCE == "matched_vote":
            neg = tl.load(calibr + 1) / tl.maximum(1.0, tl.load(calibr))
            pos = tl.load(calibr + 3) / tl.maximum(1.0, tl.load(calibr + 2))
            correct = u.to(tl.float64) < tl.where(target > 0, pos, neg)[None, :]
            chosen = tl.where(target[None, :] == 0, vote[None, :], tl.where(correct, target[None, :], -target[None, :]))
        else:
            chosen = tl.where(u < PROB, target[None, :], -target[None, :])
        if SOURCE == "identity":
            keep = mask
        else:
            keep = mask & (local == chosen)
        if count:
            right = tl.sum((mask & (target[None, :] != 0) & (chosen == target[None, :])).to(tl.float32), 0) / N
            z = tl.where(keep, d, 0.0)
            avg = tl.sum(z, 0) / N
            ref = tl.where(valid, h, 0.0)
            _add(stats, 0, valid)
            _add(stats, 1, valid & (target != 0))
            _add(stats, 2, right)
            _add(stats, 3, tl.abs(ref))
            _add(stats, 4, tl.abs(ref) * right)
            _add(stats, 5, valid & (tally == 0))
            _add(stats, 6, valid & (target != 0) & (vote == target))
            _add(stats, 7, valid & (tl.sum((z != 0).to(tl.int32), 0) == 0))
            _add(stats, 8, tl.sum((mask & (d != 0)).to(tl.int32), 0))
            _add(stats, 9, tl.sum((z != 0).to(tl.int32), 0))
            _add(stats, 10, tl.sum(tl.where(mask, tl.abs(d), 0.0), 0) / N)
            _add(stats, 11, tl.sum(tl.abs(z), 0) / N)
            _add(stats, 12, tl.abs(avg))
            _add(stats, 13, avg * ref)
            _add(stats, 14, avg * avg)
            _add(stats, 15, ref * ref)
        return keep


@jit
def _summarize(
    RAW,
    STATS,
    STEP,
    PREV,
    LR,
    FINITE,
    G: tl.constexpr,
    B: tl.constexpr,
    ONSET: tl.constexpr,
    ENABLED: tl.constexpr,
    WARM: tl.constexpr,
    LATE: tl.constexpr,
):
    group = tl.program_id(0)
    step = tl.load(STEP)
    if (tl.load(FINITE) != 0) & (step >= ONSET) & (tl.load(PREV) > 0) & (tl.load(LR) > 0) & ENABLED:
        gs = tl.arange(0, B)
        fields = tl.arange(0, 16)
        raw = tl.load(RAW + gs[:, None] * 16 + fields[None, :], gs[:, None] < G, 0.0)
        obs = tl.sum(tl.where(((gs == group) | (group == G))[:, None], raw, 0.0), 0)
        dot = tl.sum(tl.where(fields == 13, obs, 0.0), 0)
        sq = tl.sum(tl.where(fields == 14, obs, 0.0), 0)
        hsq = tl.sum(tl.where(fields == 15, obs, 0.0), 0)
        valid = (sq > 0) & (hsq > 0)  # pyright: ignore[reportOperatorIssue]
        phase = tl.where(step < WARM, 0, tl.where(step >= LATE, 2, 1))
        dest = STATS + (phase * (G + 1) + group) * 20
        tl.store(dest + fields, tl.load(dest + fields) + obs)
        tl.store(dest + 16, tl.load(dest + 16) + tl.where(valid, dot / tl.sqrt(tl.where(valid, sq * hsq, 1.0)), 0.0))
        tl.store(dest + 17, tl.load(dest + 17) + valid)
        tl.store(dest + 18, tl.load(dest + 18) + tl.sqrt(sq))
        tl.store(dest + 19, tl.load(dest + 19) + 1)


def summarize(opt):
    state = opt.ca.oracle
    cfg = opt.config.optimizer
    groups = len(state.layers)
    _summarize[(groups + 1,)](
        opt.accuracy_raw,
        state.accuracy_stats,
        opt.completed,
        opt.ca.previous_lr,
        opt.lr,
        opt.finite,
        groups,
        triton.next_power_of_2(groups),
        cfg.ca_warmup_steps,
        cfg.ca_gamma > 0,
        state.warm_end,
        state.late_start,
    )
