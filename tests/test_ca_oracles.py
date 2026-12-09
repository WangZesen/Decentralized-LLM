"""Independent finite checks for the packed CA research oracles."""

import copy
import itertools

import numpy as np
import pytest
import torch

from decentralized_llm.algorithms.ca_oracles import project
from decentralized_llm.algorithms.packed_adamw import PackedAdamW
from decentralized_llm.config import Config
from decentralized_llm.models.initialization import initialize_model
from decentralized_llm.models.packed import PackedLlama

MODES = ("pooled_lag", "pooled", "worker", "unrestricted", "projection", "sync")


def recipe(base, mode):
    raw = base.model_dump(mode="json")
    raw["runtime"]["training_backend"] = "packed"
    raw["distributed"].update(mode="decentralized", scheme="awc", topology="one_peer_ring", gpus_per_node=4)
    raw["training"].update(batch_tokens=32, num_accumulation=1)
    raw["optimizer"].update(
        name="ca_adamw", ca_oracle=mode, ca_gamma=1.0, ca_warmup_steps=2, grad_clip=0.5, weight_decay=0.2, lr=0.01
    )
    return Config.model_validate(raw)


def test_projection_against_box_faces():
    rng = np.random.default_rng(4307)
    for cap in (1.0, 8**0.25, 8**0.5):
        d = rng.normal(size=(4, 64))
        d[:, 0] = 0
        d[0, 1::3] = 0
        target = rng.uniform(-3, 3, 64)
        actual, _ = project(torch.tensor(d), torch.tensor(target), cap)
        lo, hi = np.minimum(d, cap * d), np.maximum(d, cap * d)
        best = np.full(64, np.inf)
        required = np.clip(target, lo.mean(0), hi.mean(0)) * 4
        for face in itertools.product((-1, 0, 1), repeat=4):
            face = np.array(face)[:, None]
            fixed = np.where(face < 0, lo, np.where(face > 0, hi, 0.0))
            free = face == 0
            x = fixed + free * (required - fixed.sum(0)) / max(1, int(free.sum()))
            valid = (x >= lo - 1e-12).all(0) & (x <= hi + 1e-12).all(0) & (abs(x.sum(0) - required) < 1e-10)
            best = np.minimum(best, np.where(valid, np.square(x).sum(0), np.inf))
        np.testing.assert_allclose(actual.sum(0).numpy(), required, atol=5e-8)
        np.testing.assert_allclose(actual.square().sum(0).numpy(), best, atol=2e-7)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_oracle_equations_and_resume(tiny_config, mode, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    cfg = recipe(tiny_config, mode)
    c = cfg.optimizer
    model = PackedLlama(cfg.model, 4, canonical=initialize_model(cfg)).to(device)
    if device == "cuda":
        from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW

        opt = ArenaAdamW(model, cfg)
    else:
        opt = PackedAdamW(model, cfg)
    x = model.parameter_storage.cpu().double().clone()
    decay = torch.zeros_like(x)
    for e in model.layout:
        if len(e.shape) >= 2:
            decay[:, e.start : e.start + e.numel] = c.weight_decay
    m, v = torch.zeros_like(x), torch.zeros_like(x)
    s, tm = torch.zeros_like(x[0]), torch.zeros_like(x[0])
    generator = torch.Generator().manual_seed(8873)
    prev = 0.0
    for t, lr in enumerate([0.01, 0.01, 0.015, 0.0, 0.012, 0.01, 0.016]):
        if t == 5:
            state = copy.deepcopy(opt.state_dict())
            opt = type(opt)(model, cfg)
            opt.load_state_dict(state)
        g = torch.zeros_like(x)
        for e, p in zip(model.layout, model.parameters(), strict=True):
            grad = torch.randn(p.shape, generator=generator)
            p.grad = grad.to(device)
            model.parameter_view(g, e).copy_(grad)
        g *= (0.5 / (g.norm(dim=1, keepdim=True) + 1e-6)).clamp(max=1)
        teacher = torch.randn(x.shape[1], generator=generator).double() * 0.005
        shared = teacher if mode == "projection" else g.mean(0)
        if mode == "sync":
            g = g.mean(0).expand_as(g)
        active = t >= 2 and prev > 0
        if mode == "pooled_lag" and active:
            ratio = ((v.mean(0) / (1 - c.beta2**t)).sqrt() + c.eps) / ((s / (1 - c.beta2**t)).sqrt() + c.eps)
        m = c.beta1 * m + (1 - c.beta1) * g
        v = c.beta2 * v + (1 - c.beta2) * g.square()
        s = c.beta2 * s + (1 - c.beta2) * shared.square()
        tm = c.beta1 * tm + (1 - c.beta1) * teacher
        b1, b2 = 1 - c.beta1 ** (t + 1), 1 - c.beta2 ** (t + 1)
        denom = (v / b2).sqrt() + c.eps
        ds = (s / b2).sqrt() + c.eps
        d = m / b1 / denom
        if mode == "projection":
            z = project(d, tm / b1 / ds, 2.0 if active else 1.0)[0]
        elif not active or mode == "sync":
            z = d
        elif mode == "unrestricted":
            z = m / b1 / ds
        else:
            if mode == "pooled":
                ratio = ((v.mean(0) / b2).sqrt() + c.eps) / ds
            if mode == "worker":
                ratio = denom / ds
            z = d * ratio.clamp(1, 2.0)
        peers = [(j + (1 if (j + t) % 2 == 0 else -1)) % 4 for j in range(4)]
        x = (x + x[peers]) * 0.5 * (1 - lr * decay) - lr * z
        if device == "cuda":
            opt.lr.fill_(lr)
            opt.step(torch.ones(4, device=device), teacher.float().to(device) if mode == "projection" else None)
            opt.inspect(t + 1)
        else:
            for group in opt.param_groups:
                group["lr"] = lr
            opt.clip_grad_norm_(0.5)
            opt.step_awc("one_peer_ring", t, teacher.float() if mode == "projection" else None)
        for e in model.layout:
            idx = slice(e.start, e.start + e.numel)
            torch.testing.assert_close(model.parameter_storage[:, idx].cpu().double(), x[:, idx], atol=5e-6, rtol=1e-4)
            torch.testing.assert_close(opt.ca.oracle.shared_v[idx].cpu().double(), s[idx], atol=1e-9, rtol=1e-4)
        prev = lr
    if mode == "projection":
        counts = opt.ca.oracle.diagnostics[:, :, 4].sum().item()
        assert counts == 7 * model.local_parameter_count
