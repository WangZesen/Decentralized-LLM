"""Equation-level and captured-optimizer checks for communication-aware AdamW."""

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from decentralized_llm.algorithms.ca_adamw import calibration, layer_name
from decentralized_llm.algorithms.packed_adamw import PackedAdamW
from decentralized_llm.algorithms.topology import peer_for
from decentralized_llm.config import Config
from decentralized_llm.data.cache import TokenCache
from decentralized_llm.models.initialization import initialize_model
from decentralized_llm.models.packed import PackedLlama


@pytest.mark.parametrize("beta", [0.0, 0.9, 0.974003746425297])
def test_ring_calibration(beta: float):
    rng = np.random.default_rng(1285)
    z = rng.normal(size=(8, 512))
    x = np.zeros_like(z)
    energy = np.zeros((2, 8))
    for step in range(1200):
        peers = [peer_for(i, 8, "one_peer_ring", step) for i in range(8)]
        mixed = (x + x[peers]) / 2
        if step >= 200:
            energy[step % 2] += ((x - mixed) ** 2).mean(axis=1) / 500
        x = mixed - z
        z = beta * z + (1 - beta**2) ** 0.5 * rng.normal(size=z.shape)
    np.testing.assert_allclose(energy, calibration(8, "one_peer_ring", beta), rtol=0.035)


def configuration(tiny_config: Config, workers: int, topology: str, gamma: float, granularity: str):
    raw = tiny_config.model_dump(mode="json")
    raw["runtime"]["training_backend"] = "packed"
    raw["distributed"].update(mode="decentralized", topology=topology, gpus_per_node=workers)
    raw["training"].update(batch_tokens=32, num_accumulation=1)
    raw["optimizer"].update(
        name="ca_adamw",
        ca_gamma=gamma,
        ca_granularity=granularity,
        ca_warmup_steps=2,
        ca_beta3=0.7,
        grad_clip=0.5,
        weight_decay=0.2,
        lr=0.01,
    )
    return Config.model_validate(raw)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize(
    "workers,topology,gamma,granularity",
    [
        (1, "complete", 1.0, "coordinate"),
        (4, "complete", 0.0, "coordinate"),
        (4, "complete", 0.5, "coordinate"),
        (4, "one_peer_ring", 1.0, "coordinate"),
        (4, "one_peer_ring", 0.5, "layer"),
    ],
)
def test_ca_equations_resume_and_nonfinite(
    tiny_config: Config, workers: int, topology: str, gamma: float, granularity: str, device: str
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    cfg = configuration(tiny_config, workers, topology, gamma, granularity)
    torch.manual_seed(426)
    model = PackedLlama(cfg.model, workers, canonical=initialize_model(cfg)).to(device)
    opt: Any
    if device == "cuda":
        from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW

        opt = ArenaAdamW(model, cfg)
    else:
        opt = PackedAdamW(model, cfg)
    c = cfg.optimizer
    assert c.grad_clip is not None
    x = model.parameter_storage.double().clone()
    m, v, q, u = [torch.zeros_like(x) for _ in range(4)]
    decay = torch.zeros_like(x)
    layers = {}
    for entry in model.layout:
        idx = slice(entry.start, entry.start + entry.numel)
        decay[:, idx] = c.weight_decay if len(entry.shape) >= 2 else 0
        layers.setdefault(layer_name(entry.name), []).append(idx)
    prev_lr = 0.0
    previous_z = x.clone().zero_()
    for t, lr in enumerate([0.01, 0.009, 0.012, 0.0, 0.016, 0.007, 0.01]):
        if t == 5:
            state = copy.deepcopy(opt.state_dict())
            opt = type(opt)(model, cfg)
            opt.load_state_dict(state)
        g = torch.zeros_like(x)
        for p, entry in zip(model.parameters(), model.layout, strict=True):
            p.grad = torch.randn_like(p)
            model.parameter_view(g, entry).copy_(p.grad)
        g *= (c.grad_clip / (g.norm(dim=1, keepdim=True) + 1e-6)).clamp(max=1)
        if topology == "complete":
            y = x.mean(dim=0).expand_as(x)
        else:
            y = (x + x[[peer_for(w, workers, topology, t) for w in range(workers)]]) / 2
        if prev_lr > 0 and workers > 1:
            e = (x - y) / prev_lr
            if topology == "complete":
                torch.testing.assert_close(e, previous_z.mean(0) - previous_z, atol=1e-12, rtol=1e-12)
            q = c.ca_beta3 * q + (1 - c.ca_beta3) * e.square()
        k = (1 - c.beta1) / (1 + c.beta1)
        r = (q / (calibration(workers, topology, c.beta1) * u + c.ca_eps)).clamp(0, 1)
        nu = r / (k + (1 - k) * r)
        a = (1 - (1 - 1 / workers) * nu).pow(-gamma / 2) if prev_lr > 0 and t >= 2 else torch.ones_like(x)
        assert a.min() >= 1 and a.max() <= workers ** (gamma / 2) + 1e-12
        m = c.beta1 * m + (1 - c.beta1) * g
        v = c.beta2 * v + (1 - c.beta2) * g.square()
        d = (m / (1 - c.beta1 ** (t + 1))) / ((v / (1 - c.beta2 ** (t + 1))).sqrt() + c.eps)
        if granularity == "layer":
            for spans in layers.values():
                raw = torch.stack([d[:, s].square().sum(1) for s in spans]).sum(0)
                corrected = torch.stack([(d[:, s] * a[:, s]).square().sum(1) for s in spans]).sum(0)
                scale = (corrected / raw).sqrt()
                for s in spans:
                    a[:, s] = scale[:, None]
        previous_z = a * d
        x = (1 - lr * decay) * y - lr * previous_z
        if lr > 0:
            u = c.ca_beta3 * u + (1 - c.ca_beta3) * previous_z.square()
        prev_lr = lr
        if device == "cuda":
            opt.lr.fill_(lr)
            opt.step(torch.ones(workers, device=device))
        else:
            for group in opt.param_groups:
                group["lr"] = lr
            opt.clip_grad_norm_(c.grad_clip)
            opt.step_awc(topology, t)
        for actual, expected in (
            (model.parameter_storage, x),
            (opt.ca.q, q),
            (opt.ca.u, u),
            (opt.first_moment_storage, m),
            (opt.second_moment_storage, v),
        ):
            torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=1e-4)
    if device == "cuda":
        before = [t.clone() for t in (model.parameter_storage, *opt.ca.tensors().values(), opt.completed)]
        opt.step(torch.full((workers,), float("nan"), device=device))
        for old, new in zip(before, (model.parameter_storage, *opt.ca.tensors().values(), opt.completed), strict=True):
            assert torch.equal(old, new)
        assert not opt.finite.item()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "topology,gamma,granularity",
    [("complete", 0.0, "coordinate"), ("one_peer_ring", 1.0, "coordinate"), ("complete", 0.5, "layer")],
)
def test_ca_capture_replays_resumed_history(tiny_config: Config, topology: str, gamma: float, granularity: str):
    from decentralized_llm.data.sampling import BatchSpec
    from decentralized_llm.execution.cuda.capture import CapturedUpdate
    from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW
    from decentralized_llm.execution.native import TrainingExecution

    cfg = configuration(tiny_config, 4, topology, gamma, granularity)
    cfg.runtime.device = "cuda"
    cfg.runtime.amp = True
    cfg.runtime.deterministic = False
    device = torch.device("cuda")
    model = PackedLlama(cfg.model, 4, canonical=initialize_model(cfg)).to(device)
    reference = PackedLlama(cfg.model, 4, canonical=initialize_model(cfg)).to(device)
    opt = ArenaAdamW(model, cfg)
    # gamma=0 is checked against the ordinary fused path, including exact parameter parity.
    raw = cfg.model_dump()
    if gamma == 0:
        raw["optimizer"]["name"] = "adamw"
    control = ArenaAdamW(reference, Config.model_validate(raw))
    ordinary_execution = TrainingExecution(reference, cfg, device)
    capture = CapturedUpdate(model, opt, TrainingExecution(model, cfg, device), cfg, device)
    capture.prepare()
    for step, lr in enumerate([0.01, 0.005, 0.012, 0.01, 0.0, 0.015]):
        if step == 3:
            snapshot = copy.deepcopy(opt.state_dict())
            opt = ArenaAdamW(model, cfg)
            opt.load_state_dict(snapshot)
            capture = CapturedUpdate(model, opt, TrainingExecution(model, cfg, device), cfg, device)
            capture.prepare()
            assert opt.ca is not None
            for key, tensor in opt.ca.tensors().items():
                assert torch.equal(tensor, snapshot["ca"][key])
        x = torch.randint(0, cfg.model.vocab_size, (8, 4), device=device)
        y = torch.randint_like(x, high=cfg.model.vocab_size)
        control.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = (
                ordinary_execution(
                    x.view(2, 4, 4).transpose(0, 1).contiguous(), y.view(2, 4, 4).transpose(0, 1).contiguous()
                )
                / 8
            )
        losses.sum().backward()
        control.lr.fill_(lr)
        control.step(losses.detach())
        spec = BatchSpec(step * 8, step * 8 + 8, np.zeros(0, dtype=np.int64))
        capture.execute(iter([((x, y), spec)]).__next__, lambda: None, spec.start, spec.stop, lr)
        opt.inspect(step + 1)
        assert torch.equal(model.parameter_storage, reference.parameter_storage)
        if control.ca is not None:
            assert opt.ca is not None
            for key, value in control.ca.tensors().items():
                assert torch.equal(value, opt.ca.tensors()[key])


def test_reference_training_resume(tiny_config: Config, cache: TokenCache, tmp_path: Path):
    from decentralized_llm.training.checkpoints import validate_checkpoint
    from decentralized_llm.training.loop import train

    cfg = configuration(tiny_config, 2, "one_peer_ring", 0.5, "coordinate")
    cfg.training.tokens_per_parameters = 0.5
    cfg.training.epoch_tokens_per_parameters = 0.25
    full = train(cfg)
    original = torch.load(cfg.runtime.output_dir / "final/packed.pt", weights_only=False)
    assert original["optimizer"]["ca"]["q"].count_nonzero() and original["optimizer"]["ca"]["u"].count_nonzero()
    cfg.runtime.output_dir = tmp_path / "interrupted"
    train(cfg, stop_after_steps=3)
    checkpoint = cfg.runtime.output_dir / "step-00000003"
    cfg.runtime.output_dir = tmp_path / "resumed"
    resumed = train(cfg, checkpoint)
    saved = torch.load(cfg.runtime.output_dir / "final/packed.pt", weights_only=False)
    assert resumed["validation"]["loss"] == full["validation"]["loss"]
    assert torch.equal(original["model"]["parameter_storage"], saved["model"]["parameter_storage"])
    for key in ("q", "u", "previous_lr"):
        assert torch.equal(original["optimizer"]["ca"][key], saved["optimizer"]["ca"][key])
    cfg.optimizer.ca_gamma = 0.125
    with pytest.raises(ValueError, match="recipe"):
        validate_checkpoint(checkpoint, cfg, cache)
