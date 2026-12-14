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


@pytest.mark.parametrize("first", ["off", "current", "before", "after"])
@pytest.mark.parametrize("second", ["off", "current", "before", "after"])
@pytest.mark.parametrize("scope", ["pair", "global"])
def test_update_and_state(tiny_config: Config, first: str, second: str, scope: str):
    """Check all treatment cells against hand-computed moment and parameter trajectories."""
    raw = tiny_config.model_dump()
    raw["runtime"]["training_backend"] = "packed"
    topology = "one_peer_ring" if scope == "pair" else "complete"
    raw["distributed"].update(mode="decentralized", scheme="awc", topology=topology, gpus_per_node=4)
    raw["training"].update(batch_tokens=32, num_accumulation=1)
    raw["optimizer"].update(
        weight_decay=0.0,
        moment_first_weight=0.5 if first != "off" else 0.0,
        moment_second_weight=1.0 if second != "off" else 0.0,
        moment_scope=scope,
        moment_feedback=first in ("before", "after"),
        moment_second_feedback=second in ("before", "after"),
        moment_first_after_update=first == "after",
        moment_second_after_update=second == "after",
    )
    cfg = Config.model_validate(raw)
    opt = cfg.optimizer
    model = PackedLlama(cfg.model, 4, canonical=initialize_model(cfg))
    backend = PackedAdamW(model, cfg)
    x = model.parameter_storage[:, 0].clone()
    m, v = torch.zeros_like(x), torch.zeros_like(x)
    for step, peer in enumerate(([1, 0, 3, 2], [3, 2, 1, 0])):
        # A constant block per worker is exactly representable in either codec.
        g = torch.tensor([1.0, -2.0, 3.0, 4.0]).roll(step)
        for p in model.parameters():
            p.grad = g.view(4, *([1] * (p.ndim - 1))).expand_as(p).contiguous()
        model.mix_(topology, step)
        backend.step_corrected(opt, step)
        m = opt.beta1 * m + (1 - opt.beta1) * g
        v = opt.beta2 * v + (1 - opt.beta2) * g.square()
        if scope == "pair":
            mc = 0.75 * m + 0.25 * m[peer]
            vc = 0.5 * (v + v[peer])
            base = (x + x[peer]) / 2
        else:
            mc = (m + m.mean()) / 2
            vc = v.mean().expand_as(v)
            base = x.mean()
        num = mc if first in ("current", "before") else m
        var = vc if second in ("current", "before") else v
        direction = (num / (1 - opt.beta1 ** (step + 1))) / ((var / (1 - opt.beta2 ** (step + 1))).sqrt() + opt.eps)
        x = base - opt.lr * direction
        if first in ("before", "after"):
            m = mc
        if second in ("before", "after"):
            v = vc
        torch.testing.assert_close(model.parameter_storage[:, 0], x)
        torch.testing.assert_close(backend.first_moment_storage[:, 0], m)
        torch.testing.assert_close(backend.second_moment_storage[:, 0], v)


def test_second_pair_conservation():
    cfg = OptimizerConfig(moment_scope="pair", moment_second_weight=0.25, moment_conserve_second=True)
    v = torch.tensor([[225.0, 0.0625, 0.26], [225.0, 0.0625, 0.0]])
    _, corrected = corrected_moments(torch.zeros_like(v), v, cfg, 0)
    torch.testing.assert_close(corrected.sum(0), v.sum(0))
    torch.testing.assert_close(corrected[:, 1], v[:, 1])
    torch.testing.assert_close(corrected[:, 2], torch.tensor([0.135, 0.125]))
    cfg.moment_conserve_second = False
    _, standard = corrected_moments(torch.zeros_like(v), v, cfg, 0)
    torch.testing.assert_close(standard[:, 1], 0.875 * v[:, 1])


def test_global_second_conservation():
    cfg = OptimizerConfig(moment_second_weight=0.25, moment_conserve_second=True)
    v = torch.zeros(8, 257)
    v[:, 0] = 225.0  # RMS scale 1, just above the first rounding boundary.
    v[0, 1] = 0.25001
    v[:, 256] = torch.arange(8).square()
    _, corrected = corrected_moments(torch.zeros_like(v), v, cfg, 0)
    assert (corrected >= 0).all()
    torch.testing.assert_close(corrected.sum(0), v.sum(0))
    torch.testing.assert_close(corrected[:, 1], torch.tensor([0.03126] + [0.03125] * 7))
    torch.testing.assert_close(corrected[:, 256], v[:, 256].lerp(v[:, 256].mean(), 0.25))


@pytest.mark.cuda
@pytest.mark.parametrize("first", [0.0, 0.5])
@pytest.mark.parametrize("scope", ["pair", "global"])
def test_conserved_gpu(tiny_config: Config, first: float, scope: str):
    check_gpu(tiny_config, scope, 4, first, 0.25, first > 0, first > 0, True, True, conserve=True)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "bits,first,second,feedback,after_m,after_v,store_v",
    [
        (4, 0.25, 0.0, True, False, False, False),
        (4, 0.0, 0.25, False, False, False, False),
        (8, 0.25, 0.75, False, False, False, False),
        (32, 0.25, 0.75, True, False, False, False),
        (4, 0.5, 0.0, True, True, False, False),
        (4, 0.0, 1.0, False, False, True, True),
        (4, 0.5, 1.0, True, False, False, True),
        (4, 0.5, 1.0, True, True, False, False),
        (4, 0.5, 1.0, True, False, True, True),
        (4, 0.5, 1.0, True, True, True, True),
        (32, 0.5, 1.0, True, True, True, True),
    ],
)
@pytest.mark.parametrize("scope", ["global", "pair"])
def test_corrected_gpu(
    tiny_config: Config,
    scope: str,
    bits: int,
    first: float,
    second: float,
    feedback: bool,
    after_m: bool,
    after_v: bool,
    store_v: bool,
):
    check_gpu(tiny_config, scope, bits, first, second, feedback, after_m, after_v, store_v, conserve=False)


def check_gpu(
    tiny_config: Config,
    scope: str,
    bits: int,
    first: float,
    second: float,
    feedback: bool,
    after_m: bool,
    after_v: bool,
    store_v: bool,
    *,
    conserve: bool,
    target: str = "all",
    embedding: dict | None = None,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW

    raw = tiny_config.model_dump()
    raw["runtime"]["training_backend"] = "packed"
    topology = "complete" if (conserve or target != "all") and scope == "global" else "one_peer_ring"
    workers = 8 if topology == "complete" or target != "all" else 4
    if target != "all":
        raw["model"]["vocab_size"] = 553  # cross descriptor and quantization block boundaries
    raw["distributed"].update(mode="decentralized", scheme="awc", topology=topology, gpus_per_node=workers)
    raw["training"].update(batch_tokens=32, num_accumulation=1)
    raw["optimizer"].update(
        moment_first_weight=first,
        moment_second_weight=second,
        moment_feedback=feedback,
        moment_second_feedback=store_v,
        moment_first_after_update=after_m,
        moment_second_after_update=after_v,
        moment_conserve_second=conserve,
        moment_bits=bits,
        moment_targets=target,
        moment_scope=scope,
        moment_embedding=embedding,
    )
    if embedding:
        raw["optimizer"].update(beta1=0.948683298050514, beta2=0.999897114164539)
    cfg = Config.model_validate(raw)
    canonical = initialize_model(cfg)
    cpu = PackedLlama(cfg.model, workers, canonical=canonical)
    gpu = PackedLlama(cfg.model, workers, canonical=canonical).cuda()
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
        opt.step(torch.ones(workers, device="cuda"))
        opt.inspect(step + 1)
        for a, b in (
            (cpu.parameter_storage, gpu.parameter_storage),
            (ref.first_moment_storage, opt.first_moment_storage),
            (ref.second_moment_storage, opt.second_moment_storage),
        ):
            torch.testing.assert_close(a, b.cpu(), atol=2e-6, rtol=2e-4)


TARGETS = ("embedding", "norm", "embedding_norm", "transformer_matrices")


@pytest.mark.cuda
@pytest.mark.parametrize("scope", ["global", "pair"])
@pytest.mark.parametrize("bits", [4, 32])
@pytest.mark.parametrize("target", TARGETS)
def test_selected_gpu(tiny_config: Config, scope: str, bits: int, target: str):
    check_gpu(
        tiny_config,
        scope,
        bits,
        0.5,
        1.0 if scope == "pair" else 0.25,
        True,
        False,
        False,
        False,
        conserve=False,
        target=target,
    )


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("bits", [4, 32])
@pytest.mark.parametrize("scope", ["global", "pair"])
def test_selected_updates(tiny_config: Config, scope: str, bits: int, target: str):
    """Given identical inputs, every entry matches either the full correction or local AdamW."""
    raw = tiny_config.model_dump()
    raw["runtime"]["training_backend"] = "packed"
    top = "complete" if scope == "global" else "one_peer_ring"
    raw["distributed"].update(mode="decentralized", scheme="awc", topology=top, gpus_per_node=4)
    raw["training"].update(batch_tokens=32, num_accumulation=1)
    raw["optimizer"].update(
        moment_targets=target,
        moment_bits=bits,
        moment_scope=scope,
        moment_feedback=True,
        moment_first_weight=0.5,
        moment_second_weight=1.0 if scope == "pair" else 0.25,
    )
    cfg = Config.model_validate(raw)
    full = cfg.model_copy(deep=True)
    full.optimizer.moment_targets = "all"
    local = full.model_copy(deep=True)
    local.optimizer.moment_first_weight = local.optimizer.moment_second_weight = 0
    local.optimizer.moment_feedback = False
    assert "moment_targets" not in full.optimizer.recipe()
    assert cfg.optimizer.recipe()["moment_targets"] == target
    assert "moment_targets" not in local.optimizer.recipe()
    raw["optimizer"].update(moment_first_weight=0, moment_second_weight=0, moment_feedback=False)
    with pytest.raises(ValueError, match="moment_targets"):
        Config.model_validate(raw)
    model = initialize_model(cfg)
    sims = [PackedAdamW(PackedLlama(cfg.model, 4, canonical=model), c) for c in (cfg, full, local)]
    gen = torch.Generator().manual_seed(971)
    for step in range(3):
        for params in zip(*(s.model.parameters() for s in sims), strict=True):
            grad = torch.randn(params[0].shape, generator=gen)
            for p in params:
                p.grad = grad.clone()
        for sim, c in zip(sims, (cfg, full, local), strict=True):
            sim.clip_grad_norm_(cfg.optimizer.grad_clip)
            sim.model.mix_(top, step)
            if c.optimizer.correct_moments:
                sim.step_corrected(c.optimizer, step)
            else:
                sim.step()
        for e in sims[0].layout:
            group = (
                "embedding"
                if e.name == "embedding.weight"
                else ("norm" if len(e.shape) == 1 else "transformer_matrices")
            )
            shared = group == target or (target == "embedding_norm" and group in ("embedding", "norm"))
            ref = sims[1] if shared else sims[2]
            for a, b in [
                (sims[0].model.parameter_storage, ref.model.parameter_storage),
                (sims[0].first_moment_storage, ref.first_moment_storage),
                (sims[0].second_moment_storage, ref.second_moment_storage),
            ]:
                torch.testing.assert_close(
                    sims[0].model.parameter_view(a, e), ref.model.parameter_view(b, e), rtol=1e-5, atol=2e-7
                )


@pytest.mark.parametrize("target", [*TARGETS, "all"])
@pytest.mark.parametrize("bits", [4, 32])
@pytest.mark.parametrize("top", ["complete", "one_peer_ring"])
def test_layer_payload(tiny_config: Config, top: str, bits: int, target: str):
    from decentralized_llm.algorithms.moment_correction import moment_exchange
    from decentralized_llm.models.packed import ParameterLayout

    raw = tiny_config.model_dump()
    raw["runtime"]["training_backend"] = "packed"
    raw["training"].update(batch_tokens=32, num_accumulation=1)
    raw["distributed"].update(mode="decentralized", scheme="awc", topology=top, gpus_per_node=8)
    raw["optimizer"].update(
        moment_targets=target,
        moment_bits=bits,
        moment_scope="global" if top == "complete" else "pair",
        moment_feedback=True,
        moment_first_weight=0.5,
        moment_second_weight=1,
    )
    cfg = Config.model_validate(raw)
    # Construct the real parameter layout on the meta device, without allocating a 20M replica.
    from decentralized_llm.models.llama import Llama

    cfg.model.vocab_size = 32000
    cfg.model.width = 320
    cfg.model.layers = 8
    cfg.model.heads = 5
    cfg.model.ffn_width = 896
    with torch.device("meta"):
        model = Llama(cfg.model)
    layout = tuple(ParameterLayout(k, tuple(p.shape), 0, p.numel(), p.numel()) for k, p in model.named_parameters())
    policy = moment_exchange(layout, cfg)
    tensors, params, blocks = {
        "embedding": (1, 10240000, 40000),
        "norm": (17, 5440, 34),
        "embedding_norm": (18, 10245440, 40034),
        "transformer_matrices": (56, 10158080, 39680),
        "all": (74, 20403520, 79714),
    }[target]
    assert (policy["tensors"], policy["parameters"], policy["blocks"]) == (tensors, params, blocks)
    message = 2 * (params // 2 + 4 * blocks if bits == 4 else 4 * params)
    total = 14 * 81614080 + (56 if bits == 4 else 14) * message if top == "complete" else 8 * (81614080 + message)
    assert policy["total_bytes_sent"] == total


@pytest.mark.cuda
@pytest.mark.parametrize("local,split", [(False, False), (False, True), (True, True)])
def test_two_group_gpu(tiny_config: Config, local: bool, split: bool):
    check_gpu(
        tiny_config,
        "pair",
        4,
        1,
        1,
        True,
        False,
        False,
        False,
        conserve=False,
        target="transformer_matrices",
        embedding=dict(
            beta1=0.974003746425297 if split else 0.948683298050514,
            beta2=0.999177209649191 if split else 0.999897114164539,
            first_weight=0 if local else 1 / 32,
            second_weight=0 if local else 1 / 16,
        ),
    )


@pytest.mark.parametrize("local", [False, True])
def test_mixed_strengths_reproduce_independent_optimizers(tiny_config: Config, local: bool):
    from decentralized_llm.algorithms.moment_correction import moment_exchange

    raw = tiny_config.model_dump()
    raw["runtime"]["training_backend"] = "packed"
    raw["distributed"].update(mode="decentralized", scheme="awc", topology="one_peer_ring", gpus_per_node=4)
    raw["training"].update(batch_tokens=32, num_accumulation=1)
    raw["optimizer"].update(
        moment_targets="transformer_matrices",
        moment_scope="pair",
        moment_feedback=True,
        moment_first_weight=1,
        moment_second_weight=1,
        beta1=0.94868,
        beta2=0.999897,
    )
    strong = Config.model_validate(raw)
    assert "moment_embedding" not in strong.optimizer.recipe()
    group = dict(beta1=0.974, beta2=0.999177, first_weight=0 if local else 1 / 32, second_weight=0 if local else 1 / 16)
    raw["optimizer"]["moment_embedding"] = group
    combined = Config.model_validate(raw)
    assert combined.optimizer.recipe()["moment_embedding"] == group
    raw["optimizer"].update(moment_targets="all")
    with pytest.raises(ValueError, match="moment_embedding"):
        Config.model_validate(raw)
    raw["optimizer"].update(
        moment_targets="transformer_matrices", moment_embedding=dict(group, first_weight=0, second_weight=1)
    )
    with pytest.raises(ValueError, match="moment_embedding"):
        Config.model_validate(raw)
    raw["optimizer"].update(
        moment_targets="all" if local else "embedding",
        moment_embedding=None,
        beta1=group["beta1"],
        beta2=group["beta2"],
        moment_feedback=not local,
        moment_first_weight=group["first_weight"],
        moment_second_weight=group["second_weight"],
    )
    weak = Config.model_validate(raw)
    configs = (combined, strong, weak)
    initial = initialize_model(combined)
    sims = [PackedAdamW(PackedLlama(c.model, 4, canonical=initial), c) for c in configs]
    both, matrices, emb = (moment_exchange(sims[0].layout, c) for c in configs)
    assert both["moment_bytes_sent"] == matrices["moment_bytes_sent"] + emb["moment_bytes_sent"]
    assert both["tensors"] == matrices["tensors"] + int(not local)
    gen = torch.Generator().manual_seed(806)
    for step in range(4):
        for params in zip(*(s.model.parameters() for s in sims), strict=True):
            grad = torch.randn(params[0].shape, generator=gen)
            for param in params:
                param.grad = grad.clone()
        for sim, cfg in zip(sims, configs, strict=True):
            sim.clip_grad_norm_(cfg.optimizer.grad_clip)
            sim.model.mix_("one_peer_ring", step)
            if cfg.optimizer.correct_moments:
                sim.step_corrected(cfg.optimizer, step)
            else:
                sim.step()
        for entry in sims[0].layout:
            ref = sims[2] if entry.name == "embedding.weight" else sims[1]
            for a, b in [
                (sims[0].model.parameter_storage, ref.model.parameter_storage),
                (sims[0].first_moment_storage, ref.first_moment_storage),
                (sims[0].second_moment_storage, ref.second_moment_storage),
            ]:
                torch.testing.assert_close(
                    sims[0].model.parameter_view(a, entry), ref.model.parameter_view(b, entry), rtol=1e-5, atol=2e-7
                )
