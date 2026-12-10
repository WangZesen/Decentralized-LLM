# pyright: reportMissingParameterType=false
"""Sign-selective AdamW and its per-worker, per-layer norm-matched control."""

import triton
import triton.language as tl

from .ca_momentum_vote import momentum_gate
from .ca_sign_accuracy import accuracy_gate, summarize
from .kernels import jit


@jit
def _sign_update(
    P,
    G,
    M,
    V,
    MIX,
    DESC,
    IDS,
    SCALE,
    FINITE,
    COEF,
    LR,
    STEP,
    PREV,
    H,
    TM,
    SV,
    STATS,
    ENERGY,
    RAW,
    SEED,
    BLOCK_IDS,
    CODES,
    SCALES,
    BLOCKS: tl.constexpr,
    VOTE: tl.constexpr,
    BITS: tl.constexpr,
    PAIR: tl.constexpr,
    STRIDE: tl.constexpr,
    N: tl.constexpr,
    W: tl.constexpr,
    TILE: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    EPS: tl.constexpr,
    MISMATCH: tl.constexpr,
    WARMUP: tl.constexpr,
    ENABLED: tl.constexpr,
    NORM: tl.constexpr,
    SECOND: tl.constexpr,
    SOURCE: tl.constexpr,
    PROB: tl.constexpr,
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
        mask = (w[:, None] < N) & (i[None, :] < size)
        addr = w[:, None] * STRIDE + k[None, :]
        group = tl.load(IDS + block)
        energy = ENERGY + (group * N + w) * 2
        step = tl.load(STEP)
        active = (step >= WARMUP) & (tl.load(PREV) > 0) & ENABLED
        count = active & (tl.load(LR) > 0)
        phase = tl.where(step < WARM_END, 0, tl.where(step >= LATE, 2, 1))
        dst = STATS + (phase * GROUPS + group) * 4
        m = tl.load(M + addr, mask, 0.0)
        v = tl.load(V + addr, mask, 0.0)
        g = tl.full((W, TILE), 0.0, tl.float32)
        if not SECOND:
            g = tl.load(G + addr, mask, 0.0) * tl.load(SCALE + w, w < N, 0.0)[:, None]
            if B1 > 0.5:
                m = tl.fma(g - m, 1.0 - B1, m)
            else:
                m = tl.fma(m - g, B1, g)
            v = v * B2 + (g * g) * (1.0 - B2)
            tl.store(M + addr, m, mask)
            tl.store(V + addr, v, mask)
        denom = tl.sqrt(v) / tl.load(COEF + 2) + EPS
        d = (tl.load(COEF + 3) * m) / denom
        target = tl.full((TILE,), 0.0, tl.float32)
        if not SECOND or SOURCE != "":
            h = tl.load(H + k, i < size, 0.0)
            tm = tl.load(TM + k, i < size, 0.0)
            sv = tl.load(SV + k, i < size, 0.0)
            if not SECOND:
                tm = tl.fma(h - tm, 1.0 - B1, tm)
                sv = sv * B2 + (h * h) * (1.0 - B2)
                tl.store(TM + k, tm, i < size)
                tl.store(SV + k, sv, i < size)
            target = (tl.load(COEF + 3) * tm) / (tl.sqrt(sv) / tl.load(COEF + 2) + EPS)
        if VOTE != "":
            quant_block = tl.load(BLOCK_IDS + block) + tl.program_id(1)
            keep = momentum_gate(
                m,
                d,
                g,
                target,
                k,
                w,
                i,
                i < size,
                mask,
                step,
                tl.load(SEED),
                count,
                STATS + (phase * GROUPS + group) * 23,
                CODES,
                SCALES,
                quant_block,
                BLOCKS,
                VOTE,
                BITS,
                PAIR,
                N,
                W,
                TILE,
                B1,
            )
            a = tl.where(active & ~keep, 0.0, 1.0)
        elif SOURCE != "":
            keep = accuracy_gate(
                d,
                target,
                k,
                w,
                i < size,
                mask,
                step,
                tl.load(SEED),
                ENERGY + group * 4,
                RAW + group * 16,
                count,
                SOURCE,
                PROB,
                SOURCE == "matched_vote" and not SECOND,
                N,
            )
            a = tl.where(active & ~keep, 0.0, 1.0)
        elif not SECOND:
            agree = ((d > 0) & (target[None, :] > 0)) | ((d < 0) & (target[None, :] < 0))
            a = tl.where(active & ~agree, MISMATCH, 1.0)
            if count:
                nonzero = mask & (d != 0)
                tl.atomic_add(dst, tl.sum(tl.sum(nonzero.to(tl.int32), 0), 0).to(tl.float64))
                tl.atomic_add(dst + 1, tl.sum(tl.sum((nonzero & ~agree).to(tl.int32), 0), 0).to(tl.float64))
                tl.atomic_add(dst + 2, tl.sum(tl.sum(tl.where(mask, tl.abs(d), 0.0), 0), 0).to(tl.float64))
            if NORM:
                base = tl.where(mask, d, 0.0).to(tl.float64)
                gated = tl.where(mask, a * d, 0.0).to(tl.float64)
                tl.atomic_add(energy, tl.sum(base * base, 1), w < N)
                tl.atomic_add(energy + 1, tl.sum(gated * gated, 1), w < N)
        else:
            base = tl.load(energy, w < N, 0.0)
            kept = tl.load(energy + 1, w < N, 0.0)
            a = tl.where(base > 0, tl.sqrt(kept / tl.where(base > 0, base, 1.0)), 1.0).to(tl.float32)[:, None]
        if (not NORM and SOURCE != "matched_vote") or SECOND:
            if count and SOURCE == "" and VOTE == "":
                removed = tl.maximum(0.0, tl.abs(d) - tl.abs(a * d))
                tl.atomic_add(dst + 3, tl.sum(tl.sum(tl.where(mask, removed, 0.0), 0), 0).to(tl.float64))
            mixed = tl.load(MIX + addr, mask, 0.0)
            decay = tl.where(tl.load(DESC + block * 6 + 5) != 0, tl.load(COEF), 1.0)
            delta = tl.load(COEF + 1) * m / denom
            tl.store(P + addr, mixed * decay - delta * a, mask)


def sign_step(opt, teacher):
    state = opt.ca.oracle
    cfg = opt.config.optimizer
    norm = state.mode == "teacher_sign_norm"
    accuracy = state.accuracy_stats is not None
    source = cfg.ca_sign_source if accuracy else ""
    mv = state.momentum
    energy = opt.sign_energy if norm else opt.accuracy_calibration if accuracy else state.sign_stats
    if accuracy:
        opt.accuracy_raw.zero_()
        if source == "matched_vote":
            energy.zero_()
    if norm:
        energy.zero_()
    if mv is not None:
        energy = mv.stats
    tile = 256 if accuracy or mv is not None else 128
    launch = _sign_update[(len(opt.descriptors), triton.cdiv(opt.block, tile))]
    for second in (False, True) if norm or source == "matched_vote" else (False,):
        launch(
            opt.arena,
            opt.gradients,
            opt.first_moment_storage,
            opt.second_moment_storage,
            opt.scratch if opt.workers > 1 else opt.arena,
            opt.descriptors,
            opt.oracle_layer_ids,
            opt.scales,
            opt.finite,
            opt.coefficients,
            opt.lr,
            opt.completed,
            opt.ca.previous_lr,
            teacher,
            state.teacher_m,
            state.shared_v,
            mv.stats if mv is not None else state.accuracy_stats if accuracy else state.sign_stats,
            energy,
            opt.accuracy_raw if accuracy else energy,
            opt.accuracy_seed if accuracy or mv is not None else energy,
            opt.vote_block_ids if mv is not None else opt.oracle_layer_ids,
            mv.codes if mv is not None and mv.codes is not None else energy,
            mv.scales if mv is not None and mv.scales is not None else energy,
            mv.blocks if mv is not None else 0,
            cfg.ca_vote_source if mv is not None else "",
            cfg.ca_vote_bits,
            cfg.ca_vote_scope == "pair",
            opt.stride,
            opt.workers,
            triton.next_power_of_2(opt.workers),
            tile,
            cfg.beta1,
            cfg.beta2,
            cfg.eps,
            cfg.ca_sign_mismatch,
            cfg.ca_warmup_steps,
            cfg.ca_gamma > 0,
            norm,
            second,
            source,
            cfg.ca_sign_accuracy,
            len(state.layers),
            state.warm_end,
            state.late_start,
            enable_fp_fusion=False,
        )
    if accuracy:
        summarize(opt)
