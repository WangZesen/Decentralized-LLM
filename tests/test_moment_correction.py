"""Mean conservation, exact-message limit and independent GH200 parity."""

import copy
from typing import Literal

import pytest
import torch

from decentralized_llm.algorithms.moment_correction import corrected_moments
from decentralized_llm.algorithms.packed_adamw import PackedAdamW
from decentralized_llm.config import Config, OptimizerConfig
from decentralized_llm.models.initialization import initialize_model
from decentralized_llm.models.packed import PackedLlama


@pytest.mark.parametrize("bits", [4, 8, 32])
def test_message_transfer(bits: Literal[4, 8, 32]):
    rng = torch.Generator().manual_seed(151)
    m = torch.randn(4, 515, generator=rng)
    v = torch.rand(4, 515, generator=rng)
    m[:, 256:512] = v[:, 256:512] = 0
    cfg = OptimizerConfig(moment_first_weight=0.25, moment_second_weight=0.75, moment_bits=bits)
    n, d = corrected_moments(m, v, cfg, 0)
    torch.testing.assert_close(n.sum(0), m.sum(0))
    assert (d >= (0.25 + 0.75 / 4) * v - 1e-7).all()
    assert not d[:, 256:512].any() and not n[:, 256:512].any()
    if bits == 32:
        torch.testing.assert_close(n, m.lerp(m.mean(0), 0.25))
        torch.testing.assert_close(d, v.lerp(v.mean(0), 0.75))


@pytest.mark.cuda
@pytest.mark.parametrize(
    "bits,first,second,feedback",
    [(4, 0.25, 0.0, True), (4, 0.0, 0.25, False), (8, 0.25, 0.75, False), (32, 0.25, 0.75, True)],
)
@pytest.mark.parametrize("scope", ["global", "pair"])
def test_corrected_gpu(tiny_config: Config, scope: str, bits: int, first: float, second: float, feedback: bool):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW

    raw = tiny_config.model_dump()
    raw["runtime"]["training_backend"] = "packed"
    raw["distributed"].update(mode="decentralized", scheme="awc", topology="one_peer_ring", gpus_per_node=4)
    raw["training"].update(batch_tokens=32, num_accumulation=1)
    raw["optimizer"].update(
        moment_first_weight=first,
        moment_second_weight=second,
        moment_feedback=feedback,
        moment_bits=bits,
        moment_scope=scope,
    )
    cfg = Config.model_validate(raw)
    canonical = initialize_model(cfg)
    cpu = PackedLlama(cfg.model, 4, canonical=canonical)
    gpu = PackedLlama(cfg.model, 4, canonical=canonical).cuda()
    ref = PackedAdamW(cpu, cfg)
    opt = ArenaAdamW(gpu, cfg)
    rng = torch.Generator().manual_seed(9181)
    for step in range(4):
        if step == 2:
            state = copy.deepcopy(opt.state_dict())
            opt = ArenaAdamW(gpu, cfg)
            opt.load_state_dict(state)
        for cp, gp in zip(cpu.parameters(), gpu.parameters(), strict=True):
            grad = torch.randn(cp.shape, generator=rng)
            cp.grad, gp.grad = grad, grad.cuda()
        ref.clip_grad_norm_(cfg.optimizer.grad_clip)
        cpu.mix_(cfg.distributed.topology, step)
        ref.step_corrected(cfg.optimizer, step)
        opt.step(torch.ones(4, device="cuda"))
        opt.inspect(step + 1)
        for a, b in (
            (cpu.parameter_storage, gpu.parameter_storage),
            (ref.first_moment_storage, opt.first_moment_storage),
            (ref.second_moment_storage, opt.second_moment_storage),
        ):
            torch.testing.assert_close(a, b.cpu(), atol=2e-6, rtol=2e-4)
