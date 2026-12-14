"""Per-tensor block message reference for packed AWC AdamW."""

import torch
from torch.nn.functional import pad

from decentralized_llm.algorithms.momentum_vote import BLOCK
from decentralized_llm.algorithms.topology import peer_for
from decentralized_llm.config import Config, OptimizerConfig
from decentralized_llm.models.packed import ParameterLayout


def selected(entry: ParameterLayout, target: str) -> bool:
    """One named entry per unique parameter, including a single tied embedding."""
    if target == "all":
        return True
    if entry.name == "embedding.weight":
        return target in ("embedding", "embedding_norm")
    if entry.name == "norm.weight" or entry.name.endswith((".attention_norm.weight", ".ffn_norm.weight")):
        return target in ("norm", "embedding_norm")
    return target == "transformer_matrices" and entry.name.startswith("blocks.") and len(entry.shape) == 2


def moment_exchange(layout: tuple[ParameterLayout, ...], config: Config) -> dict:
    """Ideal payload sent by all workers, counting a transfer once at its sender."""
    opt = config.optimizer
    n = config.distributed.world_size
    entries = [e for e in layout if selected(e, opt.moment_targets)]
    targets = opt.moment_targets
    if opt.moment_embedding is not None and opt.moment_embedding.first_weight:
        entries.extend(e for e in layout if selected(e, "embedding"))
        targets = "transformer_matrices+embedding"
    count = sum(e.numel for e in entries)
    blocks = sum((e.numel + BLOCK - 1) // BLOCK for e in entries)
    streams = int(opt.moment_first_weight > 0) + int(opt.moment_second_weight > 0)
    bits = opt.moment_bits
    per_stream = sum((e.numel * bits + 7) // 8 for e in entries) + (4 * blocks if bits < 32 else 0)
    # FP32 group sums use ring all-reduce. Quantized global messages use all-gather.
    # A reciprocal pair sends one vector in each direction per update.
    global_sum = 2 * (n - 1)
    pair = n if n > 1 else 0
    mixing = global_sum if config.distributed.topology == "complete" else pair
    messages = pair if opt.moment_scope == "pair" else (global_sum if bits == 32 else n * (n - 1))
    model_bytes = mixing * sum(e.numel for e in layout) * 4
    moment_bytes = messages * streams * per_stream
    return dict(
        targets=targets,
        bits=bits,
        scope=opt.moment_scope,
        tensors=len(entries),
        parameters=count,
        blocks=blocks,
        streams=streams,
        bytes_per_stream=per_stream,
        model_bytes_sent=model_bytes,
        moment_bytes_sent=moment_bytes,
        total_bytes_sent=model_bytes + moment_bytes,
    )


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
        # A Python divisor can become reciprocal multiplication on CUDA, moving exact
        # half-levels across a rounding boundary. Match the fused kernel's div_rn.
        scale = tile.abs().amax(dim=-1, keepdim=True) / tile.new_full((), levels)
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
