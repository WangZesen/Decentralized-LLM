"""Hard sign gates and sufficient statistics for the sign-accuracy experiment."""

import torch

RAW = (
    "coordinates",
    "reference_nonzero",
    "correct",
    "reference_abs",
    "correct_abs",
    "vote_ties",
    "vote_correct",
    "all_suppressed",
    "local_nonzero",
    "kept",
    "local_abs",
    "applied_abs",
    "mean_abs",
    "dot",
    "mean_sq",
    "reference_sq",
)
METRICS = (*RAW, "cos_sum", "cos_steps", "norm_sum", "steps")


def uniform(seed: int, step: int, coordinate: torch.Tensor, stream: int | torch.Tensor):
    """Top 24 bits of a keyed 32-bit permutation, identical in eager and Triton."""
    mask = 0xFFFFFFFF
    key = ((seed + step * 0x9E3779B9) ^ (stream * 0x85EBCA6B)) & mask
    x = (coordinate ^ key) & mask
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask
    x = ((x ^ (x >> 15)) * 0x846CA68B) & mask
    return ((x ^ (x >> 16)) >> 8).float() * (2**-24)


def gate(d: torch.Tensor, h: torch.Tensor, coords: torch.Tensor, seed: int, step: int, source: str, p: float):
    """Evaluate one whole layer. Matched-vote probabilities condition on reference polarity."""
    target = h.sign()
    tally = d.sign().sum(0)
    vote = torch.where(tally == 0, torch.where(uniform(seed, step, coords, 1) < 0.5, 1, -1), tally.sign())
    if source == "vote":
        chosen = vote
    else:
        stream = torch.arange(len(d), device=d.device)[:, None] + 2 if source == "independent" else 2
        u = uniform(seed, step, coords, stream)
        prob = torch.full_like(h, p)
        if source == "matched_vote":
            for polarity in (-1, 1):
                mask = target == polarity
                prob = torch.where(mask, ((vote == target) & mask).sum().double() / mask.sum().clamp_min(1), prob)
        chosen = torch.where(u < prob, target, -target)
        if source == "matched_vote":
            chosen = torch.where(h == 0, vote, chosen)
    z = d if source == "identity" else torch.where(d.sign() == chosen, d, 0)
    right = ((chosen == target) & (h != 0)).expand_as(d).double().mean(0)
    avg = z.double().mean(0)
    h64 = h.double()
    fields = (
        torch.ones_like(h),
        h != 0,
        right,
        h64.abs(),
        right * h64.abs(),
        tally == 0,
        (vote == target) & (h != 0),
        (z == 0).all(0),
        (d != 0).sum(0),
        (z != 0).sum(0),
        d.double().abs().mean(0),
        z.double().abs().mean(0),
        avg.abs(),
        avg * h64,
        avg.square(),
        h64.square(),
    )
    return z, torch.stack([x.sum(dtype=torch.float64) for x in fields])


def step_summary(raw: torch.Tensor):
    by_layer = torch.cat((raw, raw.sum(0, keepdim=True)))
    dot, sq, hsq = by_layer[:, 13:16].unbind(1)
    valid = (sq > 0) & (hsq > 0)
    denom = torch.where(valid, (sq * hsq).sqrt(), 1)
    extra = torch.stack((torch.where(valid, dot / denom, 0), valid, sq.sqrt(), torch.ones_like(sq)), 1)
    return torch.cat((by_layer, extra), 1)
