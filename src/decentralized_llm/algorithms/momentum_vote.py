"""Blockwise momentum votes. The recursive estimator stores only packed codes and FP32 scales."""

import torch

from decentralized_llm.algorithms.sign_accuracy import uniform
from decentralized_llm.algorithms.topology import peer_for
from decentralized_llm.config import Config
from decentralized_llm.models.packed import ParameterLayout

BLOCK = 256
BINS = ("zero", "to_05", "to_20", "to_50", "above_50")
METRICS = (
    "votes",
    "teacher_nonzero",
    "teacher_correct",
    "teacher_abs",
    "correct_abs",
    "ties",
    "fp32_ties",
    "fp32_agree",
    "fp32_teacher_correct",
    "fp32_correct_abs",
    "nonzero_local",
    "kept",
    *(f"margin_{b}" for b in BINS),
    *(f"flips_{b}" for b in BINS),
    "fp32_agree_abs",
)


def quantize(x: torch.Tensor, bits: int, coin: torch.Tensor):
    if bits == 1:
        scale = x.abs().mean(-1, keepdim=True)
        codes = ((x > 0) | ((x == 0) & coin)).to(torch.uint8)
        return codes, scale
    limit = 2 ** (bits - 1) - 1
    scale = x.abs().amax(-1, keepdim=True) / limit
    value = torch.round(x / torch.where(scale > 0, scale, 1.0)).clamp(-limit, limit)
    return (value + limit).to(torch.uint8), scale


def decode(codes: torch.Tensor, scale: torch.Tensor, bits: int):
    value = codes.float() * 2 - 1 if bits == 1 else codes.float() - (2 ** (bits - 1) - 1)
    return value * scale


def pack(codes: torch.Tensor, bits: int):
    width = 8 // bits
    shifts = torch.arange(width, device=codes.device) * bits
    return (codes.reshape(*codes.shape[:-1], -1, width).long() << shifts).sum(-1).byte()


def unpack(data: torch.Tensor, bits: int):
    shifts = torch.arange(8 // bits, device=data.device) * bits
    return ((data.long().unsqueeze(-1) >> shifts) & (2**bits - 1)).flatten(-2).byte()


class MomentumVote:
    def __init__(self, arena: torch.Tensor, cfg: Config, layout: tuple[ParameterLayout, ...], groups: int):
        self.cfg = cfg.optimizer
        self.seed = cfg.runtime.seed
        self.starts = []
        self.blocks = 0
        for e in layout:
            self.starts.append(self.blocks)
            self.blocks += (e.numel + BLOCK - 1) // BLOCK
        self.stats = arena.new_zeros((3, groups, len(METRICS)), dtype=torch.float64)
        self.codes = self.scales = None
        if self.cfg.ca_vote_source == "recurrent":
            self.codes = torch.zeros(
                (len(arena), self.blocks, BLOCK * self.cfg.ca_vote_bits // 8), dtype=torch.uint8, device=arena.device
            )
            self.scales = arena.new_zeros((len(arena), self.blocks), dtype=torch.float32)

    def tensors(self):
        state = {"momentum_vote_stats": self.stats}
        if self.codes is not None and self.scales is not None:
            state.update(momentum_vote_codes=self.codes, momentum_vote_scales=self.scales)
        return state

    def apply(
        self,
        layout: tuple[ParameterLayout, ...],
        groups: list[int],
        m: torch.Tensor,
        d: torch.Tensor,
        g: torch.Tensor,
        h: torch.Tensor,
        step: int,
        active: bool,
        phase: int,
        count: bool,
    ):
        z = d.clone()
        cfg = self.cfg
        w = torch.arange(len(m), device=m.device)[:, None]
        peer = None
        if cfg.ca_vote_scope == "pair":
            peer = torch.tensor([peer_for(j, len(m), "one_peer_ring", step) for j in range(len(m))], device=m.device)

        def pool(x: torch.Tensor):
            return x + x[peer] if peer is not None else x.sum(0, keepdim=True).expand_as(x)

        for e, first, group in zip(layout, self.starts, groups, strict=True):
            for start in range(0, e.numel, BLOCK):
                size = min(BLOCK, e.numel - start)
                idx = torch.arange(e.start + start, e.start + start + size, device=m.device)
                mom, direct = m[:, idx], d[:, idx]
                source = cfg.ca_vote_source
                values = mom
                if source in ("message", "recurrent"):
                    bits = cfg.ca_vote_bits
                    block = first + start // BLOCK
                    if source == "recurrent":
                        assert self.codes is not None and self.scales is not None
                        prior = decode(unpack(self.codes[:, block], bits)[:, :size], self.scales[:, block, None], bits)
                        values = prior.lerp(g[:, idx], 1 - cfg.beta1)
                    code, scale = quantize(values, bits, uniform(self.seed, step, idx, w + 17) < 0.5)
                    values = decode(code, scale, bits)
                    if source == "recurrent":
                        assert self.codes is not None and self.scales is not None
                        self.codes[:, block].copy_(pack(torch.nn.functional.pad(code, (0, BLOCK - size)), bits))
                        self.scales[:, block].copy_(scale[:, 0])
                elif source == "direction":
                    values = direct
                elif source == "count":
                    values = mom.sign()
                if not active:
                    continue
                total, exact = pool(values), pool(mom)
                stream = 1 if peer is None else 1 + torch.minimum(w, peer[:, None])
                tie = torch.where(uniform(self.seed, step, idx, stream) < 0.5, 1, -1)
                s = torch.where(total == 0, tie, total.sign())
                ref = torch.where(exact == 0, tie, exact.sign())
                keep = direct.sign() == s
                z[:, idx] = torch.where(keep, direct, 0.0)
                if count:
                    truth = h[idx].sign().expand_as(mom)
                    mag = h[idx].abs().expand_as(mom)
                    correct = (s == truth) & (truth != 0)
                    fp = (ref == truth) & (truth != 0)
                    denom = pool(mom.abs())
                    margin = exact.abs() / torch.where(denom > 0, denom, 1.0)
                    bins = [
                        margin == 0,
                        (margin > 0) & (margin <= 0.05),
                        (margin > 0.05) & (margin <= 0.2),
                        (margin > 0.2) & (margin <= 0.5),
                        margin > 0.5,
                    ]
                    measures = [
                        torch.ones_like(mom),
                        truth != 0,
                        correct,
                        mag,
                        mag * correct,
                        total == 0,
                        exact == 0,
                        s == ref,
                        fp,
                        mag * fp,
                        direct != 0,
                        keep & (direct != 0),
                        *bins,
                        *[b & (s != ref) for b in bins],
                        mag * (s == ref),
                    ]
                    self.stats[phase, group] += torch.stack([x.sum(dtype=torch.float64) for x in measures])
        return z
