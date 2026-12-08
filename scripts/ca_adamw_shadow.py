"""Read-only, layer-stratified gradient oracle for the CA-AdamW study."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from decentralized_llm.algorithms.ca_adamw import layer_name
from decentralized_llm.backends.packed.engine import PackedBackend
from decentralized_llm.data.sampling import NextBatch


class ShadowBackend(PackedBackend):
    def prepare(self):
        super().prepare()
        if self.capture is None or self.config.optimizer.ca_gamma != 0:
            raise ValueError("the shadow experiment requires a captured, uncorrected CA trajectory")
        rng = np.random.default_rng(20261208)
        indices, labels, names = [], [], []
        for entry in self.model.layout:
            selected = rng.choice(entry.numel, size=min(64, entry.numel), replace=False)
            indices.extend(entry.start + selected)
            labels.extend([layer_name(entry.name)] * len(selected))
            names.extend([entry.name] * len(selected))
        self.indices = torch.tensor(indices, device=self.device)
        self.names, self.labels = names, labels
        self.mm = torch.zeros(len(indices), device=self.device)
        self.sync = torch.zeros_like(self.mm)
        self.mean_d = torch.zeros((self.workers, len(indices)), device=self.device)
        self.prev_d = torch.zeros_like(self.mean_d)
        self.ema_weight = 0.0
        self.last_lr = 0.0
        self.records = []

    @torch.no_grad()
    def sample(self, arena: torch.Tensor):
        return arena.index_select(1, self.indices)

    def update(
        self,
        next_batch: NextBatch,
        preload: Callable[[], None],
        start: int,
        stop: int,
        step: int,
        total: int,
        *,
        collect_metrics: bool = True,
    ):
        cfg, opt = self.config.optimizer, self.optimizer
        previous_u = self.sample(opt.ca.u)
        # Compare observation at the model communicated on this update with the preceding applied direction.
        record = step > 0 and (step in (1, 2, 9) or (step + 1) % 50 == 0 or stop == total)
        local = self.sample(opt.arena) if record else None
        metrics = super().update(next_batch, preload, start, stop, step, total, collect_metrics=collect_metrics)
        g = self.sample(opt.gradients) * opt.scales[:, None]
        self.mm.lerp_(g.square().mean(0), 1 - cfg.beta2)
        self.sync.lerp_(g.mean(0).square(), 1 - cfg.beta2)
        t = step + 1
        if local is not None:
            residual2 = ((local - self.sample(opt.scratch)) / self.last_lr).square().mean(0)
            spatial_var = self.prev_d.var(dim=0, unbiased=True)
            ratio = self.sample(opt.ca.q) / (opt.ca.coefficient * previous_u + cfg.ca_eps)
            k = (1 - cfg.beta1) / (1 + cfg.beta1)

            def multiplier(r: torch.Tensor):
                r = r.clamp(0, 1)
                return ((k + (1 - k) * r) / (k + (1 / self.workers - k) * r)).sqrt()

            # Per-worker temporal variance / energy over the same preceding update window.
            temporal = 1 - self.mean_d.square() / (self.ema_weight * previous_u + cfg.ca_eps)
            bias = 1 - cfg.beta2**t
            oracle = ((self.mm / bias).sqrt() + cfg.eps) / ((self.sync / bias).sqrt() + cfg.eps)
            values = dict(
                ratio=ratio,
                multiplier=multiplier(ratio),
                temporal=multiplier(temporal),
                oracle=oracle,
                residual2=residual2,
                spatial_var=spatial_var,
            )
            self.records.append(dict(step=t, **{key: value.cpu().numpy() for key, value in values.items()}))
        self.prev_d = (self.sample(opt.first_moment_storage) / (1 - cfg.beta1**t)) / (
            (self.sample(opt.second_moment_storage) / (1 - cfg.beta2**t)).sqrt() + cfg.eps
        )
        self.last_lr = float(opt.lr)
        if self.last_lr > 0:
            self.mean_d.lerp_(self.prev_d, 1 - cfg.ca_beta3)
            self.ema_weight = cfg.ca_beta3 * self.ema_weight + 1 - cfg.ca_beta3
        if stop == total:
            self.save(self.config.runtime.output_dir / "shadow.npz")
        return metrics

    def save(self, path: Path):
        np.savez_compressed(
            path,
            allow_pickle=False,
            indices=self.indices.cpu().numpy(),
            parameter=self.names,
            layer=self.labels,
            calibration=self.optimizer.ca.coefficient,
            **{key: np.stack([r[key] for r in self.records]) for key in self.records[0]},
        )
