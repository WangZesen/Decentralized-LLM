"""Per-tensor block message reference for packed AWC AdamW."""

import torch
from torch.nn.functional import pad

from decentralized_llm.algorithms.momentum_vote import BLOCK
from decentralized_llm.algorithms.topology import peer_for
from decentralized_llm.config import OptimizerConfig


def corrected_moments(m: torch.Tensor, v: torch.Tensor, cfg: OptimizerConfig, step: int):
    workers = m.shape[0]
    pair = cfg.moment_scope == "pair"
    peers = [peer_for(i, workers, "one_peer_ring", step) for i in range(workers)] if pair else []
    count = 2 if pair else workers

    def pool(x: torch.Tensor):
        return x + x[peers] if pair else x.sum(dim=0, keepdim=True)

    def message(x: torch.Tensor, signed: bool):
        if cfg.moment_bits == 32:
            return x
        flat = x.reshape(workers, -1)
        tile = pad(flat, (0, -flat.shape[1] % BLOCK)).reshape(workers, -1, BLOCK)
        levels = (1 << (cfg.moment_bits - int(signed))) - 1
        scale = tile.abs().amax(dim=-1, keepdim=True) / levels
        decoded = (tile / torch.where(scale > 0, scale, 1)).round().clamp(-levels if signed else 0, levels) * scale
        return decoded.flatten(1)[:, : flat.shape[1]].reshape_as(x)

    numerator, variance = m, v
    if cfg.moment_first_weight:
        q = message(m, True)
        numerator = m + cfg.moment_first_weight * (pool(q) / count - q)
    if cfg.moment_second_weight:
        qv = v if cfg.moment_bits == 32 else message(v.sqrt(), False).square()
        if cfg.moment_conserve_second:
            delta = (qv[peers] - qv) / 2 if pair else qv.mean(0) - qv
            variance = (v + cfg.moment_second_weight * delta).clamp_min(0)
        else:
            # The receiver knows its exact local v. Roundoff in the sum can hide very small peers.
            target = (v + (pool(qv) - qv).clamp_min(0)) / count
            variance = v.lerp(target, cfg.moment_second_weight)
    return numerator, variance
