"""Numerical, checkpoint and packing checks for the momentum voting experiment."""

import copy
import itertools
from typing import Literal

import pytest
import torch
from test_ca_oracles import recipe

from decentralized_llm.algorithms.momentum_vote import METRICS, MomentumVote, decode, pack, quantize, unpack
from decentralized_llm.algorithms.packed_adamw import PackedAdamW
from decentralized_llm.config import Config
from decentralized_llm.models.initialization import initialize_model
from decentralized_llm.models.packed import PackedLlama


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_codec(bits: int):
    n = 2**bits
    x = torch.arange(256).remainder(n).byte().reshape(2, 128)
    assert torch.equal(unpack(pack(x, bits), bits), x)
    limit = 2 ** (bits - 1) - 1
    v = torch.tensor([[0.0, 0.5, 1.5, 2.5, -2.5, -1.5, -0.5, float(limit)]])
    if bits == 2:
        v = torch.tensor([[0.0, 0.5, 1.0, -0.5, -1.0, 0.0, 0.5, -0.5]])
    q, scale = quantize(v, bits, torch.zeros_like(v, dtype=torch.bool))
    if bits > 1:
        assert scale.item() == 1.0
        assert torch.equal(decode(q, scale, bits), v.round())
    else:
        assert scale.item() == v.abs().mean().item() and q[0, 0] == 0
    q, s = quantize(torch.zeros_like(v), bits, torch.ones_like(v, dtype=torch.bool))
    assert not decode(q, s, bits).any()


def test_large_momentum_overturns_majority(tiny_config: Config):
    cfg = recipe(tiny_config, "momentum_vote")
    model = PackedLlama(cfg.model, 4, canonical=initialize_model(cfg))
    e = model.layout[0]
    m = torch.tensor([1.0, 1.0, 1.0, -5.0])[:, None].expand(4, e.numel)
    d = m.sign()
    sources: tuple[tuple[Literal["count", "direction", "momentum"], int], ...] = (
        ("count", 1),
        ("direction", 1),
        ("momentum", -1),
    )
    for source, chosen in sources:
        cfg.optimizer.ca_vote_source = source
        vote = MomentumVote(m, cfg, (e,), 1)
        z = vote.apply((e,), [0], m, d, m, torch.ones_like(m[0]), 0, True, 0, True)
        assert torch.equal(z, torch.where(d == chosen, d, 0))
        assert vote.stats[0, 0, METRICS.index("fp32_agree")] == (m.numel() if chosen == -1 else 0)


@pytest.mark.cuda
@pytest.mark.parametrize("scope", ["global", "pair"])
@pytest.mark.parametrize(
    "source,bits",
    [("count", 32), ("direction", 32), ("momentum", 32), *itertools.product(("message", "recurrent"), (1, 2, 4, 8))],
)
def test_gpu_matches_reference_and_resume(tiny_config: Config, scope: str, source: str, bits: int):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW

    raw = recipe(tiny_config, "momentum_vote").model_dump()
    raw["optimizer"].update(ca_vote_source=source, ca_vote_scope=scope, ca_vote_bits=bits)
    cfg = Config.model_validate(raw)
    canonical = initialize_model(cfg)
    cpu = PackedLlama(cfg.model, 4, canonical=canonical)
    gpu = PackedLlama(cfg.model, 4, canonical=canonical).cuda()
    ref = PackedAdamW(cpu, cfg)
    opt = ArenaAdamW(gpu, cfg)
    rng = torch.Generator().manual_seed(9387)
    for step in range(6):
        if step == 3:
            saved = copy.deepcopy(opt.state_dict())
            opt = ArenaAdamW(gpu, cfg)
            opt.load_state_dict(saved)
        for cp, gp in zip(cpu.parameters(), gpu.parameters(), strict=True):
            grad = torch.randn(cp.shape, generator=rng)
            cp.grad = grad
            gp.grad = grad.cuda()
        h = torch.randn(cpu.parameter_storage.shape[1], generator=rng) * 0.002
        h[::9] = 0
        assert cfg.optimizer.grad_clip is not None
        ref.clip_grad_norm_(cfg.optimizer.grad_clip)
        ref.step_awc("one_peer_ring", step, h)
        opt.step(torch.ones(4, device="cuda"), h.cuda())
        opt.inspect(step + 1)
        assert ref.ca and ref.ca.oracle and ref.ca.oracle.momentum
        assert opt.ca and opt.ca.oracle and opt.ca.oracle.momentum
        a, b = ref.ca.oracle.momentum, opt.ca.oracle.momentum
        torch.testing.assert_close(a.stats, b.stats.cpu(), rtol=3e-5, atol=2e-4)
        torch.testing.assert_close(cpu.parameter_storage, gpu.parameter_storage.cpu(), rtol=2e-4, atol=2e-6)
        if a.codes is not None:
            assert b.codes is not None and b.scales is not None and a.scales is not None
            assert torch.equal(a.codes, b.codes.cpu())
            torch.testing.assert_close(a.scales, b.scales.cpu(), rtol=3e-5, atol=1e-8)
