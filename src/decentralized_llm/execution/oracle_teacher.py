"""Common-weight gradient on the same tokens, with independent local clipping."""

import torch

from decentralized_llm.config import Config
from decentralized_llm.execution.native import build_execution
from decentralized_llm.models.initialization import initialize_model
from decentralized_llm.models.packed import PackedLlama
from decentralized_llm.runtime import preserve_rng


class OracleTeacher:
    def __init__(self, student: PackedLlama, config: Config, device: torch.device):
        with preserve_rng():
            self.model = PackedLlama(
                config.model, student.num_models, config.runtime.attention_backend, canonical=initialize_model(config)
            ).to(device)
            self.execution = build_execution(self.model, config, device)
        self.student = student
        self.maximum = config.optimizer.grad_clip
        self.gradients = torch.zeros_like(student.parameter_storage)
        self.losses = self.gradients.new_zeros(student.num_models)

    @torch.no_grad()
    def begin(self):
        self.model.parameter_storage.copy_(self.student.parameter_storage.mean(0))
        self.model.zero_grad(set_to_none=True)
        self.losses.zero_()

    def backward(self, x: torch.Tensor, y: torch.Tensor, denominator: float):
        losses = self.execution(x, y) / denominator
        losses.sum().backward()
        self.losses.add_(losses.detach())

    @torch.no_grad()
    def finish(self):
        for entry, p in zip(self.model.layout, self.model.parameters(), strict=True):
            assert p.grad is not None
            self.model.parameter_view(self.gradients, entry).copy_(p.grad)
        norms = self.gradients.norm(dim=1)
        valid = norms.isfinite().all() & self.losses.isfinite().all()
        scales = (self.maximum / (norms + 1.0e-6)).clamp(max=1) if self.maximum is not None else torch.ones_like(norms)
        return (self.gradients * scales[:, None]).mean(0), valid
