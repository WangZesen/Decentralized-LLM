"""Communication observations for packed adapt-while-combine AdamW."""

from functools import cache

import numpy as np
import torch

from decentralized_llm.algorithms.ca_oracles import OracleState
from decentralized_llm.algorithms.topology import peer_for
from decentralized_llm.config import Config
from decentralized_llm.models.packed import ParameterLayout
from decentralized_llm.state import TorchState


@cache
def calibration(workers: int, topology: str, beta1: float) -> float:
    """Residual variance per unit worker AR(1) update variance at unit LR.

    Propagate covariances around the actual two-match ring schedule. Center x
    to remove its unconstrained consensus random walk. The translation and
    reflection symmetries make all worker/phase coefficients equal.
    """
    if workers == 1 or topology == "complete":
        return 1 - 1 / workers
    if topology != "one_peer_ring":
        raise ValueError(f"unsupported CA topology {topology}")
    eye = np.eye(workers)
    center = eye - 1 / workers
    mixes = [(eye + eye[[peer_for(w, workers, topology, phase) for w in range(workers)]]) / 2 for phase in range(2)]
    xx, xz = np.zeros_like(eye), np.zeros_like(eye)
    # x' = W x - H z, z' = beta1 z + innovation, Cov(z) = I.
    for _ in range(100_000):
        old = xx
        coefficients = []
        for mix in mixes:
            residual = eye - mix
            coefficients.extend(np.diag(residual @ xx @ residual.T))
            propagated = mix @ xz @ center
            xx = center @ (mix @ xx @ mix.T - propagated - propagated.T + center) @ center
            xz = beta1 * (mix @ xz - center)
        if np.max(np.abs(xx - old)) < 1e-12 and min(coefficients) > 0:
            if np.ptp(coefficients) < 1e-9:
                return float(np.mean(coefficients))
    raise RuntimeError("ring calibration did not converge")


def layer_name(parameter: str) -> str:
    """Treat each transformer block, the tied embedding, and final norm as layers."""
    return ".".join(parameter.split(".")[:2]) if parameter.startswith("blocks.") else parameter.split(".")[0]


class CommunicationState:
    def __init__(self, arena: torch.Tensor, config: Config, layout: tuple[ParameterLayout, ...] = ()):
        self.oracle = OracleState(arena, config, layout) if config.optimizer.ca_oracle != "none" else None
        self.q = torch.zeros_like(arena)
        self.u = torch.zeros_like(arena)
        self.previous_lr = arena.new_zeros((), dtype=torch.float64)
        self.cfg = config.optimizer
        self.topology = config.distributed.topology
        self.coefficient = calibration(arena.shape[0], self.topology, self.cfg.beta1)

    def tensors(self) -> dict[str, torch.Tensor]:
        return {
            "q": self.q,
            "u": self.u,
            "previous_lr": self.previous_lr,
            **(self.oracle.tensors() if self.oracle else {}),
        }

    def state_dict(self) -> TorchState:
        state = {"settings": self.cfg.recipe(), "topology": self.topology, **self.tensors()}
        if self.oracle is not None and (self.oracle.accuracy_stats is not None or self.oracle.momentum is not None):
            state["sign_rng_seed"] = self.oracle.seed
        return state

    @staticmethod
    def restore(current: CommunicationState | None, saved: TorchState | None) -> None:
        if current is None and saved is None:
            return
        if current is None or saved is None or current.topology != saved.get("topology"):
            raise ValueError("incompatible CA optimizer checkpoint")
        if current.cfg.recipe() != saved.get("settings"):
            raise ValueError("incompatible CA optimizer settings")
        if current.oracle is not None and (
            current.oracle.accuracy_stats is not None or current.oracle.momentum is not None
        ):
            if saved.get("sign_rng_seed") != current.oracle.seed:
                raise ValueError("incompatible sign oracle random seed")
        tensors = current.tensors()
        for name, tensor in tensors.items():
            value = saved.get(name)
            if not isinstance(value, torch.Tensor) or value.shape != tensor.shape or value.dtype != tensor.dtype:
                raise ValueError(f"incompatible CA optimizer tensor {name}")
        for name, tensor in tensors.items():
            tensor.copy_(saved[name])

    def observe(self, local: torch.Tensor, mixed: torch.Tensor, step: int) -> torch.Tensor:
        cfg = self.cfg
        previous = float(self.previous_lr)
        if previous <= 0 or local.shape[0] == 1:
            return torch.ones_like(local)
        residual = (local - mixed) / previous
        self.q.lerp_(residual.square(), 1 - cfg.ca_beta3)
        if cfg.ca_gamma == 0 or step < cfg.ca_warmup_steps:
            return torch.ones_like(local)
        ratio = (self.q / (self.coefficient * self.u + cfg.ca_eps)).clamp_(0, 1)
        k = (1 - cfg.beta1) / (1 + cfg.beta1)
        return ((k + (1 - k) * ratio) / (k + (1 / local.shape[0] - k) * ratio)).pow_(cfg.ca_gamma / 2)
