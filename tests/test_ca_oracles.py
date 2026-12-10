"""Independent finite checks for the packed CA research oracles."""

import copy
import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from decentralized_llm.algorithms.ca_oracles import project
from decentralized_llm.algorithms.packed_adamw import PackedAdamW
from decentralized_llm.config import Config
from decentralized_llm.data.cache import TokenCache
from decentralized_llm.models.initialization import initialize_model
from decentralized_llm.models.packed import PackedLlama

MODES = ("pooled_lag", "pooled", "worker", "unrestricted", "projection", "sync")


def recipe(base: Config, mode: str):
    raw = base.model_dump(mode="json")
    raw["runtime"]["training_backend"] = "packed"
    raw["distributed"].update(mode="decentralized", scheme="awc", topology="one_peer_ring", gpus_per_node=4)
    raw["training"].update(batch_tokens=32, num_accumulation=1)
    raw["optimizer"].update(
        name="ca_adamw", ca_oracle=mode, ca_gamma=1.0, ca_warmup_steps=2, grad_clip=0.5, weight_decay=0.2, lr=0.01
    )
    return Config.model_validate(raw)


@pytest.mark.parametrize("policy", ["one", "reciprocal", "zero"])
def test_projection_against_box_faces(policy: str):
    rng = np.random.default_rng(4307)
    for cap in (1.0, 8**0.25, 8**0.5):
        d = rng.normal(size=(4, 64))
        d[:, 0] = 0
        d[0, 1::3] = 0
        target = rng.uniform(-3, 3, 64)
        floor = {"one": 1.0, "reciprocal": 1 / cap, "zero": 0.0}[policy]
        actual, _ = project(torch.tensor(d), torch.tensor(target), cap, floor)
        lo, hi = np.minimum(floor * d, cap * d), np.maximum(floor * d, cap * d)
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


@pytest.mark.parametrize(
    "mode,floor,strength",
    [(m, "one", 1.0) for m in MODES]
    + [(mode, "one", value) for mode in ("teacher_sign", "teacher_sign_norm") for value in (0.0, 0.25, 1.0)]
    + [
        (f"accuracy_{s}", "one", p)
        for s, p in (
            ("shared", 0.0),
            ("shared", 0.5),
            ("shared", 1.0),
            ("independent", 0.75),
            ("vote", 1.0),
            ("matched_vote", 1.0),
            ("identity", 1.0),
        )
    ]
    + [("projection_unit", "zero", 0.5)]
    + list(itertools.product(("worker", "projection"), ("zero", "reciprocal"), (0.0, 0.5, 1.0))),
)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_oracle_equations_and_resume(tiny_config: Config, mode: str, floor: str, strength: float, device: str):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    unit = mode == "projection_unit"
    if unit:
        mode = "projection"
    sign = mode in ("teacher_sign", "teacher_sign_norm")
    accuracy = mode.startswith("accuracy_")
    raw = recipe(tiny_config, "sign_accuracy" if accuracy else mode).model_dump()
    if accuracy:
        raw["optimizer"].update(ca_sign_source=mode.removeprefix("accuracy_"), ca_sign_accuracy=strength)
    if sign:
        raw["optimizer"]["ca_sign_mismatch"] = strength
    raw["optimizer"].update(
        ca_oracle_floor=floor, ca_gamma=0.5 if sign or accuracy else strength, ca_projection_unit_cap=unit
    )
    cfg = Config.model_validate(raw)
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
    totals = torch.zeros(7, dtype=torch.float64)
    sign_sums = torch.zeros(4, dtype=torch.float64)
    geometry = torch.zeros(20, dtype=torch.float64)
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
        if accuracy:
            teacher[::13] = 0
        shared = teacher if cfg.optimizer.uses_teacher else g.mean(0)
        if mode == "sync":
            g = g.mean(0).expand_as(g)
        active = t >= 2 and prev > 0 and cfg.optimizer.ca_gamma > 0
        high = 2**strength if active and not unit else 1.0
        low = {"zero": 0.0, "reciprocal": 1 / high, "one": 1.0}[floor] if active else 1.0
        ratio = None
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
            z = project(d, tm / b1 / ds, high, low)[0]
        elif not active or mode == "sync":
            z = d
        elif accuracy:
            from decentralized_llm.algorithms.ca_adamw import layer_name
            from decentralized_llm.algorithms.sign_accuracy import gate, step_summary

            z = d.clone()
            raw_geometry = []
            for group in dict.fromkeys(layer_name(e.name) for e in model.layout):
                idx = torch.cat(
                    [torch.arange(e.start, e.start + e.numel) for e in model.layout if layer_name(e.name) == group]
                )
                z[:, idx], stats = gate(
                    d[:, idx], (tm / b1 / ds)[idx], idx, cfg.runtime.seed, t, c.ca_sign_source, strength
                )
                raw_geometry.append(stats)
            if lr > 0:
                geometry += step_summary(torch.stack(raw_geometry))[-1]
        elif sign:
            aligned = (torch.sign(d) == torch.sign(tm)) & (tm != 0)
            z = torch.where(aligned, d, d * strength)
            if mode == "teacher_sign_norm":
                from decentralized_llm.algorithms.ca_adamw import layer_name

                for group in {layer_name(e.name) for e in model.layout}:
                    indices = torch.cat(
                        [torch.arange(e.start, e.start + e.numel) for e in model.layout if layer_name(e.name) == group]
                    )
                    raw_norm = d[:, indices].norm(dim=1)
                    kept_norm = z[:, indices].norm(dim=1)
                    z[:, indices] = d[:, indices] * torch.where(raw_norm > 0, kept_norm / raw_norm, 1)[:, None]
        elif mode == "unrestricted":
            z = m / b1 / ds
        else:
            if mode == "pooled":
                ratio = ((v.mean(0) / b2).sqrt() + c.eps) / ds
            if mode == "worker":
                ratio = denom / ds
            assert ratio is not None
            z = d * ratio.pow(strength).clamp(low, high)
        if sign and active and lr > 0:
            for entry in model.layout:
                idx = slice(entry.start, entry.start + entry.numel)
                mag = d[:, idx].abs()
                bad = (torch.sign(d[:, idx]) != torch.sign(tm[idx])) & (mag != 0)
                sign_sums += torch.stack(
                    [(mag != 0).sum(), bad.sum(), mag.sum(), (mag - z[:, idx].abs()).clamp_min(0).sum()]
                )
        if active and lr > 0 and floor != "one":
            for entry in model.layout:
                idx = slice(entry.start, entry.start + entry.numel)
                raw_mag, mag = d[:, idx].abs(), z[:, idx].abs()
                totals[:5] += torch.stack(
                    [
                        (raw_mag > 0).sum(),
                        (mag < raw_mag).sum(),
                        ((raw_mag > 0) & (mag == 0)).sum(),
                        raw_mag.sum(),
                        (raw_mag - mag).clamp_min(0).sum(),
                    ]
                )
                if mode == "projection":
                    target = (tm / b1 / ds)[idx]
                    control = project(d[:, idx], target, high)[0]
                    totals[5] += (control.mean(0) - target).square().sum()
                    totals[6] += (z[:, idx].mean(0) - target).square().sum()
        peers = [(j + (1 if (j + t) % 2 == 0 else -1)) % 4 for j in range(4)]
        x = (x + x[peers]) * 0.5 * (1 - lr * decay) - lr * z
        if not isinstance(opt, PackedAdamW):
            opt.lr.fill_(lr)
            opt.step(torch.ones(4, device=device), teacher.float().to(device) if cfg.optimizer.uses_teacher else None)
            opt.inspect(t + 1)
        else:
            for group in opt.param_groups:
                group["lr"] = lr
            opt.clip_grad_norm_(0.5)
            opt.step_awc("one_peer_ring", t, teacher.float() if cfg.optimizer.uses_teacher else None)
        assert opt.ca is not None and opt.ca.oracle is not None
        for e in model.layout:
            idx = slice(e.start, e.start + e.numel)
            torch.testing.assert_close(model.parameter_storage[:, idx].cpu().double(), x[:, idx], atol=5e-6, rtol=1e-4)
            torch.testing.assert_close(opt.ca.oracle.shared_v[idx].cpu().double(), s[idx], atol=1e-9, rtol=1e-4)
        if accuracy:
            assert opt.ca.oracle.accuracy_stats is not None
            torch.testing.assert_close(opt.ca.oracle.accuracy_stats.cpu()[:, -1].sum(0), geometry, atol=1e-4, rtol=2e-5)
        if sign:
            assert opt.ca.oracle.sign_stats is not None
            torch.testing.assert_close(opt.ca.oracle.sign_stats.cpu().sum((0, 1)), sign_sums, atol=1e-4, rtol=2e-5)
        if floor != "one":
            stats = opt.ca.oracle.shrinkage
            assert stats is not None
            torch.testing.assert_close(stats.cpu().sum((0, 1)), totals, atol=1e-4, rtol=2e-5)
        prev = lr
    if mode == "projection":
        assert opt.ca is not None and opt.ca.oracle is not None and opt.ca.oracle.diagnostics is not None
        counts = opt.ca.oracle.diagnostics[:, :, 4].sum().item()
        assert counts == 7 * model.local_parameter_count


def test_teacher_against_separate_single_model_backwards(tiny_config: Config):
    from decentralized_llm.execution.oracle_teacher import OracleTeacher
    from decentralized_llm.models.llama import token_losses

    cfg = recipe(tiny_config, "projection")
    canonical = initialize_model(cfg)
    student = PackedLlama(cfg.model, 4, canonical=canonical)
    rng = torch.Generator().manual_seed(307)
    student.parameter_storage.add_(torch.randn(student.parameter_storage.shape, generator=rng) * 0.02)
    student.copy_average_to(canonical)
    teacher = OracleTeacher(student, cfg, torch.device("cpu"))
    teacher.begin()
    x, y = [torch.randint(cfg.model.vocab_size, (4, 3, 4), generator=rng) for _ in range(2)]
    for micro in (slice(0, 1), slice(1, 3)):
        teacher.backward(x[:, micro], y[:, micro], 12)
    actual, valid = teacher.finish()
    expected = torch.zeros_like(student.parameter_storage)
    for i in range(4):
        canonical.zero_grad(set_to_none=True)
        token_losses(canonical(x[i]), y[i]).mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(canonical.parameters(), 0.5)
        assert norm > 0.5
        for e in student.layout:
            grad = canonical.get_parameter(e.name).grad
            assert grad is not None
            expected[i, e.start : e.start + e.numel].copy_(grad.flatten())
    assert valid
    torch.testing.assert_close(actual, expected.mean(0), atol=2e-7, rtol=2e-5)
    teacher.losses[0] = float("nan")
    assert not teacher.finish()[1]


@pytest.mark.parametrize("floor", ["one", "zero", "reciprocal"])
def test_projection_training_resume(tiny_config: Config, cache: TokenCache, tmp_path: Path, floor: str):
    import json

    from decentralized_llm.training.loop import train

    cfg = recipe(tiny_config, "projection")
    cfg = Config.model_validate(
        cfg.model_dump() | {"optimizer": cfg.optimizer.model_dump() | {"ca_oracle_floor": floor}}
    )
    cfg.training.tokens_per_parameters = 0.5
    cfg.training.epoch_tokens_per_parameters = 0.25
    full = train(cfg)
    initial = cfg.runtime.output_dir
    cfg.runtime.output_dir = tmp_path / "interrupted"
    train(cfg, stop_after_steps=3)
    checkpoint = cfg.runtime.output_dir / "step-00000003"
    cfg.runtime.output_dir = tmp_path / "resumed"
    resumed = train(cfg, checkpoint)
    assert resumed["validation"]["loss"] == full["validation"]["loss"]
    states = [torch.load(p / "final/packed.pt", weights_only=False) for p in (initial, cfg.runtime.output_dir)]
    assert torch.equal(states[0]["model"]["parameter_storage"], states[1]["model"]["parameter_storage"])
    assert "oracle_teacher_m" in states[0]["optimizer"]["ca"]
    for key, tensor in states[0]["optimizer"]["ca"].items():
        if isinstance(tensor, torch.Tensor):
            assert torch.equal(tensor, states[1]["optimizer"]["ca"][key])
    if floor != "one":
        assert (initial / "shrinkage.json").read_bytes() == (cfg.runtime.output_dir / "shrinkage.json").read_bytes()
    diag = [json.loads((p / "oracle-diagnostics.json").read_text()) for p in (initial, cfg.runtime.output_dir)]
    assert diag[0] == diag[1]
    assert np.asarray(diag[0]["sums"])[:, :, 4].sum() == full["step"] * cfg.model.parameter_count


@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode,floor",
    [("projection", f) for f in ("one", "reciprocal", "zero")]
    + [(m, "one") for m in ("teacher_sign", "teacher_sign_norm", "sign_accuracy", "momentum_vote")],
)
def test_projection_capture_resumes_teacher_and_uses_same_batches(tiny_config: Config, mode: str, floor: str):
    from decentralized_llm.data.sampling import BatchSpec
    from decentralized_llm.execution.cuda.capture import CapturedUpdate
    from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW
    from decentralized_llm.execution.native import TrainingExecution
    from decentralized_llm.execution.oracle_teacher import OracleTeacher

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    cfg = recipe(tiny_config, mode)
    raw = cfg.model_dump()
    if mode == "momentum_vote":
        raw["optimizer"].update(ca_vote_source="recurrent", ca_vote_scope="pair", ca_vote_bits=4)
    if mode == "sign_accuracy":
        raw["optimizer"]["ca_sign_source"] = "matched_vote"
    if mode.startswith("teacher_sign"):
        raw["optimizer"]["ca_sign_mismatch"] = 0.25
    raw["optimizer"]["ca_oracle_floor"] = floor
    cfg = Config.model_validate(raw)
    cfg.runtime.device, cfg.runtime.amp, cfg.runtime.deterministic = "cuda", True, False
    device = torch.device("cuda")
    student = PackedLlama(cfg.model, 4, canonical=initialize_model(cfg)).to(device)
    teacher = OracleTeacher(student, cfg, device)
    opt = ArenaAdamW(student, cfg)
    execution = TrainingExecution(student, cfg, device)
    capture = CapturedUpdate(student, opt, execution, cfg, device, teacher)
    capture.prepare()
    reference = OracleTeacher(student, cfg, device)
    moment = torch.zeros_like(student.parameter_storage[0])
    rng = torch.Generator(device=device).manual_seed(307)
    for step in range(5):
        if step == 3:
            saved = copy.deepcopy(opt.state_dict())
            opt = ArenaAdamW(student, cfg)
            opt.load_state_dict(saved)
            capture = CapturedUpdate(student, opt, execution, cfg, device, teacher)
            capture.prepare()
            assert opt.ca is not None
            for key, tensor in opt.ca.tensors().items():
                assert torch.equal(tensor, saved["ca"][key])
        x, y = [torch.randint(cfg.model.vocab_size, (8, 4), generator=rng, device=device) for _ in range(2)]
        reference.begin()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            local_x, local_y = [v.reshape(2, 4, 4).transpose(0, 1).contiguous() for v in (x, y)]
            reference.backward(local_x, local_y, 8)
        gradient, valid = reference.finish()
        assert valid
        moment.lerp_(gradient, 1 - cfg.optimizer.beta1)
        spec = BatchSpec(step * 8, (step + 1) * 8, np.empty(0, dtype=np.int64))
        capture.execute(iter([((x, y), spec)]).__next__, lambda: None, spec.start, spec.stop, 0.01)
        opt.inspect(step + 1)
        assert opt.ca is not None and opt.ca.oracle is not None and opt.ca.oracle.teacher_m is not None
        torch.testing.assert_close(opt.ca.oracle.teacher_m, moment, atol=2e-6, rtol=2e-4)


def test_floor_config_and_checkpoint_identity(tiny_config: Config):
    from decentralized_llm.algorithms.ca_adamw import CommunicationState

    cfg = recipe(tiny_config, "worker")
    assert "ca_oracle_floor" not in cfg.optimizer.recipe()
    model = PackedLlama(cfg.model, 4, canonical=initialize_model(cfg))
    saved = CommunicationState(model.parameter_storage, cfg, model.layout).state_dict()
    raw = cfg.model_dump()
    raw["optimizer"]["ca_oracle_floor"] = "zero"
    shrink = Config.model_validate(raw)
    with pytest.raises(ValueError, match="settings"):
        CommunicationState.restore(CommunicationState(model.parameter_storage, shrink, model.layout), saved)
    raw["optimizer"]["ca_oracle"] = "pooled"
    with pytest.raises(ValueError, match="shrinkage floors"):
        Config.model_validate(raw)


def test_sign_rule_zero_and_alignment():
    from decentralized_llm.algorithms.ca_oracles import sign_rule

    local = torch.tensor([[2.0, -3.0, 0.0, 5.0, -7.0, 2e-30, -2e-30]])
    target = torch.tensor([-1.0, -1.0, 2.0, 0.0, 0.0, 1e-30, 1e-30])
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        applied, disagree = sign_rule(local, target, q)
        torch.testing.assert_close(
            applied, torch.tensor([[2 * q, -3.0, 0.0, 5 * q, -7 * q, 2e-30, -2e-30 * q]]), atol=0, rtol=1e-6
        )
        assert disagree.tolist() == [[True, False, False, True, True, False, True]]


@pytest.mark.cuda
@pytest.mark.parametrize("topology", ["complete", "one_peer_ring"])
@pytest.mark.parametrize("mode", ["teacher_sign", "teacher_sign_norm"])
def test_identity_sign_replays_ordinary_awc_exactly(tiny_config: Config, topology: str, mode: str):
    from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    sign_cfg = recipe(tiny_config, mode)
    sign_cfg = Config.model_validate(
        sign_cfg.model_dump() | {"distributed": sign_cfg.distributed.model_dump() | {"topology": topology}}
    )
    raw = sign_cfg.model_dump()
    raw["optimizer"].update(name="adamw", ca_oracle="none")
    ordinary = Config.model_validate(raw)
    canonical = initialize_model(sign_cfg)
    models = [PackedLlama(sign_cfg.model, 4, canonical=canonical).cuda() for _ in range(2)]
    opts = [ArenaAdamW(m, c) for m, c in zip(models, (sign_cfg, ordinary), strict=True)]
    generator = torch.Generator(device="cuda").manual_seed(519)
    for step in range(6):
        for p, q in zip(models[0].parameters(), models[1].parameters(), strict=True):
            grad = torch.randn(p.shape, device="cuda", generator=generator)
            p.grad, q.grad = grad, grad.clone()
        h = torch.randn(opts[0].stride, device="cuda", generator=generator)
        for o, teacher in zip(opts, (h, None), strict=True):
            o.step(torch.ones(4, device="cuda"), teacher)
            o.inspect(step + 1)
        for e in models[0].layout:
            sl = slice(e.start, e.start + e.numel)
            for attr in ("arena", "first_moment_storage", "second_moment_storage"):
                torch.testing.assert_close(getattr(opts[0], attr)[:, sl], getattr(opts[1], attr)[:, sl], atol=0, rtol=0)


def test_shared_and_independent_accuracy_controls():
    from decentralized_llm.algorithms.sign_accuracy import gate, uniform

    idx = torch.arange(16_384)
    d = torch.ones((8, len(idx)))
    d[4:] = -1
    h = torch.where(idx % 2 == 0, 1.0, -1.0)
    z, obs = gate(d, h, idx, 53, 12, "shared", 0.5)
    assert (z.abs().sum(0) == 4).all()
    assert obs[11] == obs[12]
    zi, oi = gate(d, h, idx, 53, 12, "independent", 0.5)
    assert oi[11] > oi[12] and (zi.abs().sum(0) != 4).any()
    assert abs(float(obs[2] / len(idx)) - 0.5) < 0.02 and abs(float(oi[2] / len(idx)) - 0.5) < 0.02
    assert (gate(d, h, idx, 53, 12, "shared", 0.0)[0] + gate(d, h, idx, 53, 12, "shared", 1.0)[0] == d).all()
    vote, _ = gate(d, h, idx, 53, 12, "vote", 1.0)
    assert torch.equal(vote, gate(d, -h, idx, 53, 12, "vote", 1.0)[0])
    zeros = torch.zeros_like(h)
    assert torch.equal(vote, gate(d, zeros, idx, 53, 12, "matched_vote", 1.0)[0])
    assert not gate(d, zeros, idx, 53, 12, "shared", 0.5)[0].any()
    for j in (0, 1, 2001):
        x = (j ^ ((53 + 12 * 0x9E3779B9) ^ (2 * 0x85EBCA6B))) % 2**32
        for shift, multiply in ((16, 0x7FEB352D), (15, 0x846CA68B)):
            x = ((x ^ (x >> shift)) * multiply) % 2**32
        assert uniform(53, 12, idx[j], 2).item() == ((x ^ (x >> 16)) >> 8) / 2**24
