"""Independent AdamW optimizers with shared, inspectable moment arenas."""

import torch
from torch import nn

from decentralized_llm.algorithms.ca_adamw import CommunicationState, layer_name
from decentralized_llm.config import Config, OptimizerConfig
from decentralized_llm.models.packed import PackedLlama
from decentralized_llm.runtime import clip_grad_norm_
from decentralized_llm.state import TorchState


class PackedAdamW:
    ca: CommunicationState | None = None

    def __init__(self, model: PackedLlama, config: Config):
        self.model = model
        self.layout = model.layout
        self._parameters = tuple(model.parameters())
        self._arena = model.parameter_storage
        self.ca = CommunicationState(self._arena, config, model.layout) if config.optimizer.name == "ca_adamw" else None
        self.feedback_gamma = config.distributed.error_feedback_gamma
        self.previous_update = torch.zeros_like(self._arena) if self.feedback_gamma != 0 else None
        self.scratch = torch.empty_like(self._arena) if self.previous_update is not None else None
        self.first_moment_storage = torch.zeros_like(self._arena)
        self.second_moment_storage = torch.zeros_like(self._arena)
        self.optimizers: list[torch.optim.Optimizer] = []
        self.local_parameters: list[list[nn.Parameter]] = []
        fused = (
            config.runtime.fused_optimizer and self._arena.device.type == "cuda" and not config.runtime.deterministic
        )
        cfg = config.optimizer
        for worker in range(model.num_models):
            parameters = [nn.Parameter(p[worker].detach()) for p in self._parameters]
            decay = [p for p in parameters if p.ndim >= 2]
            no_decay = [p for p in parameters if p.ndim < 2]
            optimizer = torch.optim.AdamW(
                [
                    {"params": decay, "weight_decay": cfg.weight_decay},
                    {"params": no_decay, "weight_decay": 0.0},
                ],
                lr=cfg.lr,
                betas=(cfg.beta1, cfg.beta2),
                eps=cfg.eps,
                fused=fused,
                foreach=False if config.runtime.deterministic else None,
            )
            for entry, parameter in zip(self.layout, parameters, strict=True):
                optimizer.state[parameter] = {
                    "step": torch.zeros(
                        (),
                        dtype=torch.float64
                        if not fused and torch.get_default_dtype() == torch.float64
                        else torch.float32,
                        device=self._arena.device if fused else "cpu",
                    ),
                    "exp_avg": model.parameter_view(self.first_moment_storage, entry)[worker],
                    "exp_avg_sq": model.parameter_view(self.second_moment_storage, entry)[worker],
                }
            self.optimizers.append(optimizer)
            self.local_parameters.append(parameters)

    @property
    def param_groups(self):
        return [group for optimizer in self.optimizers for group in optimizer.param_groups]

    def _check_storage(self):
        if self.model.parameter_storage is not self._arena:
            raise RuntimeError("model storage changed; construct PackedAdamW after model placement")

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._check_storage()
        self.model.zero_grad(set_to_none=set_to_none)
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)

    def bind_gradients(self):
        self._check_storage()
        for worker, parameters in enumerate(self.local_parameters):
            for local, packed in zip(parameters, self._parameters, strict=True):
                local.grad = None if packed.grad is None else packed.grad[worker]

    def clip_grad_norm_(self, maximum: float | None):
        self.bind_gradients()
        return torch.stack([clip_grad_norm_(parameters, maximum) for parameters in self.local_parameters])

    @torch.no_grad()
    def step(self):
        self.bind_gradients()
        if self.scratch is not None:
            self.scratch.copy_(self._arena)
        for optimizer in self.optimizers:
            optimizer.step()
        if self.scratch is not None and self.previous_update is not None:
            self.scratch.neg_().add_(self._arena)
            self._arena.add_(self.scratch, alpha=self.feedback_gamma).sub_(
                self.previous_update, alpha=self.feedback_gamma
            )
            self.previous_update.copy_(self.scratch)
        torch.autograd.graph.increment_version(self._parameters)

    @torch.no_grad()
    def step_corrected(self, cfg: OptimizerConfig, step: int):
        from decentralized_llm.algorithms.moment_correction import corrected_moments, selected

        lr = self.param_groups[0]["lr"]
        embedding = cfg.embedding_optimizer()
        for entry, parameter in zip(self.layout, self._parameters, strict=True):
            opt = embedding if embedding is not None and entry.name == "embedding.weight" else cfg
            grad = parameter.grad
            assert grad is not None
            m = self.model.parameter_view(self.first_moment_storage, entry)
            v = self.model.parameter_view(self.second_moment_storage, entry)
            m.lerp_(grad, 1 - opt.beta1)
            v.mul_(opt.beta2).addcmul_(grad, grad, value=1 - opt.beta2)
            share = opt.correct_moments and selected(entry, opt.moment_targets)
            corrected_m, corrected_v = corrected_moments(m, v, opt, step) if share else (m, v)
            numerator = m if opt.moment_first_after_update else corrected_m
            variance = v if opt.moment_second_after_update else corrected_v
            if len(entry.shape) >= 2:
                parameter.mul_(1 - lr * opt.weight_decay)
            denominator = variance.sqrt().div_((1 - opt.beta2 ** (step + 1)) ** 0.5).add_(opt.eps)
            parameter.addcdiv_(numerator, denominator, value=-lr / (1 - opt.beta1 ** (step + 1)))
            if share and opt.moment_feedback:
                m.copy_(corrected_m)
            if share and opt.moment_second_feedback:
                v.copy_(corrected_v)
        for optimizer, parameters in zip(self.optimizers, self.local_parameters, strict=True):
            for parameter in parameters:
                optimizer.state[parameter]["step"].add_(1)

    @torch.no_grad()
    def step_awc(self, topology: str, step: int, teacher: torch.Tensor | None = None) -> None:
        """Observe the unmixed parameters and use the exact direction, excluding decay."""
        ca = self.ca
        assert ca is not None
        mixed = self.model.mixed_parameters(topology, step)
        if ca.oracle is not None:
            gradients = torch.zeros_like(self._arena)
            for entry, p in zip(self.layout, self._parameters, strict=True):
                assert p.grad is not None
                self.model.parameter_view(gradients, entry).copy_(p.grad)
            ca.oracle.step(
                ca,
                self._arena,
                mixed,
                gradients,
                self.first_moment_storage,
                self.second_moment_storage,
                self.param_groups[0]["lr"],
                step,
                teacher,
            )
            for optimizer, parameters in zip(self.optimizers, self.local_parameters, strict=True):
                for parameter in parameters:
                    optimizer.state[parameter]["step"].add_(1)
            torch.autograd.graph.increment_version(self._parameters)
            return
        multiplier = ca.observe(self._arena, mixed, step)
        self._arena.copy_(mixed)
        self.step()
        cfg = ca.cfg
        lr = self.param_groups[0]["lr"]
        if lr > 0:
            direction = self.first_moment_storage / (1 - cfg.beta1 ** (step + 1))
            direction.div_((self.second_moment_storage / (1 - cfg.beta2 ** (step + 1))).sqrt_().add_(cfg.eps))
            if cfg.ca_granularity == "layer":
                groups: dict[str, list[slice]] = {}
                for entry in self.layout:
                    groups.setdefault(layer_name(entry.name), []).append(slice(entry.start, entry.start + entry.numel))
                for indices in groups.values():
                    raw = sum((direction[:, idx].square().sum(1) for idx in indices), self._arena.new_zeros(len(mixed)))
                    corrected = sum(
                        ((direction[:, idx] * multiplier[:, idx]).square().sum(1) for idx in indices),
                        self._arena.new_zeros(len(mixed)),
                    )
                    scale = torch.where(raw > 0, (corrected / raw).sqrt(), 1)
                    for idx in indices:
                        multiplier[:, idx] = scale[:, None]
            ca.u.lerp_((direction * multiplier).square(), 1 - cfg.ca_beta3)
            if cfg.ca_gamma > 0:
                self._arena.addcmul_(direction, multiplier.sub_(1), value=-lr)
        ca.previous_lr.fill_(lr)

    def state_dict(self) -> TorchState:
        return {
            "version": 1,
            **({"ca": self.ca.state_dict()} if self.ca is not None else {}),
            "previous_update": self.previous_update,
            "layout": self.model.layout_metadata(),
            "first_moment_storage": self.first_moment_storage,
            "second_moment_storage": self.second_moment_storage,
            "workers": [
                {
                    "steps": [optimizer.state[p]["step"].clone() for p in parameters],
                    "groups": [
                        {key: value for key, value in group.items() if key != "params"}
                        for group in optimizer.param_groups
                    ],
                }
                for optimizer, parameters in zip(self.optimizers, self.local_parameters, strict=True)
            ],
        }

    def local_state_dict(self, worker: int) -> TorchState:
        """Canonical named moments for an independently inspectable worker file."""
        optimizer, parameters = self.optimizers[worker], self.local_parameters[worker]
        names = [entry.name for entry in self.layout]
        name_by_id = {id(p): name for name, p in zip(names, parameters, strict=True)}
        return dict(
            **({"ca": {**self.ca.state_dict(), "q": self.ca.q[worker], "u": self.ca.u[worker]}} if self.ca else {}),
            state={name: optimizer.state[p] for name, p in zip(names, parameters, strict=True)},
            param_groups=[
                {**group, "params": [name_by_id[id(p)] for p in group["params"]]} for group in optimizer.param_groups
            ],
        )

    @torch.no_grad()
    def load_state_dict(self, state: TorchState) -> None:
        self._check_storage()
        if state.get("version") != 1 or state["layout"] != self.model.layout_metadata():
            raise ValueError("incompatible packed optimizer layout")
        previous = state.get("previous_update")
        if self.previous_update is not None:
            if not isinstance(previous, torch.Tensor) or previous.shape != self._arena.shape:
                raise ValueError("missing or incompatible error_feedback previous_update")
        elif previous is not None:
            raise ValueError("unexpected error_feedback previous_update")
        for name in ("first_moment_storage", "second_moment_storage"):
            if state[name].shape != self._arena.shape:
                raise ValueError("incompatible optimizer arena shape")
        if len(state["workers"]) != len(self.optimizers):
            raise ValueError("incompatible optimizer worker count")
        for optimizer, parameters, worker in zip(self.optimizers, self.local_parameters, state["workers"], strict=True):
            if len(worker["steps"]) != len(parameters) or len(worker["groups"]) != len(optimizer.param_groups):
                raise ValueError("incompatible optimizer parameter groups")
        CommunicationState.restore(self.ca, state.get("ca"))
        if self.previous_update is not None:
            assert isinstance(previous, torch.Tensor)
            self.previous_update.copy_(previous)
        for name in ("first_moment_storage", "second_moment_storage"):
            getattr(self, name).copy_(state[name])
        for optimizer, parameters, worker in zip(self.optimizers, self.local_parameters, state["workers"], strict=True):
            for parameter, step in zip(parameters, worker["steps"], strict=True):
                optimizer.state[parameter]["step"].copy_(step)
            for group, saved in zip(optimizer.param_groups, worker["groups"], strict=True):
                # Execution flags follow the current device; mathematical settings resume.
                for key in ("lr", "betas", "eps", "weight_decay", "amsgrad", "maximize"):
                    group[key] = saved[key]
