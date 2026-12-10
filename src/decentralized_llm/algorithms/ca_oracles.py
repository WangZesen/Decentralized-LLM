"""Full-coordinate, closed-loop research controls for communication-aware AdamW."""

import math
from typing import TYPE_CHECKING

import torch

from decentralized_llm.algorithms import sign_accuracy
from decentralized_llm.algorithms.momentum_vote import MomentumVote
from decentralized_llm.algorithms.schedules import warmup_updates
from decentralized_llm.config import Config
from decentralized_llm.models.packed import ParameterLayout

if TYPE_CHECKING:
    from decentralized_llm.algorithms.ca_adamw import CommunicationState

METRICS = ("ca_error_sq", "projection_error_sq", "target_sq", "outside", "coordinates", "worker_disagreement_sq")
PHASES = ("lr_warmup", "middle_decay", "final_tenth")


SIGN_METRICS = ("nonzero", "disagree", "base_abs", "removed_abs")


def sign_rule(direction: torch.Tensor, target: torch.Tensor, mismatch: float):
    agrees = ((direction > 0) & (target > 0)) | ((direction < 0) & (target < 0))
    return torch.where(agrees, direction, mismatch * direction), (~agrees) & (direction != 0)


SHRINK_METRICS = ("nonzero", "shrunk", "zeroed", "base_abs", "removed_abs", "floor_one_error_sq", "applied_error_sq")


def project(direction: torch.Tensor, target: torch.Tensor, cap: float, floor: float = 1.0):
    """Minimum-variance worker directions at the nearest reachable mean."""
    lower = torch.minimum(floor * direction, cap * direction)
    upper = torch.maximum(floor * direction, cap * direction)
    left, right = lower.amin(0), upper.amax(0)
    low_mean, high_mean = lower.mean(0), upper.mean(0)
    nearest = target.clamp(low_mean, high_mean)
    # The KKT solution is clip(c, lower_i, upper_i) with a common water level.
    for _ in range(32):
        level = (left + right) * 0.5
        increase = level.clamp(lower, upper).mean(0) < nearest
        left, right = torch.where(increase, level, left), torch.where(increase, right, level)
    interior = ((left + right) * 0.5).clamp(lower, upper)
    applied = torch.where(target <= low_mean, lower, torch.where(target >= high_mean, upper, interior))
    return applied, (target < low_mean) | (target > high_mean)


class OracleState:
    def __init__(self, arena: torch.Tensor, config: Config, layout: tuple[ParameterLayout, ...]):
        from decentralized_llm.algorithms.ca_adamw import layer_name

        self.mode = config.optimizer.ca_oracle
        self.layout = layout
        self.layers = list(dict.fromkeys(layer_name(e.name) for e in layout))
        self.layer_index = [self.layers.index(layer_name(e.name)) for e in layout]
        self.shared_v = torch.zeros_like(arena[0])
        self.teacher_m = torch.zeros_like(arena[0]) if config.optimizer.uses_teacher else None
        self.diagnostics = (
            arena.new_zeros((3, len(self.layers), len(METRICS)), dtype=torch.float64)
            if self.mode == "projection"
            else None
        )
        self.sign_stats = (
            arena.new_zeros((3, len(self.layers), len(SIGN_METRICS)), dtype=torch.float64)
            if self.mode in ("teacher_sign", "teacher_sign_norm")
            else None
        )
        self.seed = config.runtime.seed
        self.accuracy_stats = (
            arena.new_zeros((3, len(self.layers) + 1, len(sign_accuracy.METRICS)), dtype=torch.float64)
            if self.mode == "sign_accuracy"
            else None
        )
        self.momentum = MomentumVote(arena, config, layout, len(self.layers)) if self.mode == "momentum_vote" else None
        self.shrinkage = (
            arena.new_zeros((3, len(self.layers), len(SHRINK_METRICS)), dtype=torch.float64)
            if config.optimizer.ca_oracle_floor != "one"
            else None
        )
        self.warm_end = warmup_updates(config)
        updates = math.floor(
            config.model.parameter_count * config.training.tokens_per_parameters / config.training.batch_tokens + 0.5
        )
        self.late_start = math.floor(0.9 * updates)

    def tensors(self):
        out = {"oracle_shared_v": self.shared_v}
        if self.teacher_m is not None:
            out["oracle_teacher_m"] = self.teacher_m
        if self.diagnostics is not None:
            out["oracle_diagnostics"] = self.diagnostics
        if self.sign_stats is not None:
            out["oracle_sign_stats"] = self.sign_stats
        if self.accuracy_stats is not None:
            out["oracle_accuracy_stats"] = self.accuracy_stats
        if self.momentum is not None:
            out.update(self.momentum.tensors())
        if self.shrinkage is not None:
            out["oracle_shrinkage"] = self.shrinkage
        return out

    @torch.no_grad()
    def step(
        self,
        ca: CommunicationState,
        x: torch.Tensor,
        mixed: torch.Tensor,
        g: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        lr: float,
        step: int,
        teacher: torch.Tensor | None,
    ):
        cfg = ca.cfg
        active = step >= cfg.ca_warmup_steps and float(ca.previous_lr) > 0 and cfg.ca_gamma > 0
        cap = len(x) ** (cfg.ca_gamma / 2) if active and not cfg.ca_projection_unit_cap else 1.0
        floor = 1.0
        if active and cfg.ca_oracle_floor != "one":
            floor = 1 / cap if cfg.ca_oracle_floor == "reciprocal" else 0.0
        if cfg.uses_teacher and (teacher is None or not torch.isfinite(teacher).all()):
            raise ValueError("teacher oracle requires a finite common-weight gradient")
        old_scale = None
        if self.mode == "pooled_lag" and active:
            bias = 1 - cfg.beta2**step
            old_scale = ((v.mean(0) / bias).sqrt() + cfg.eps) / ((self.shared_v / bias).sqrt() + cfg.eps)
        gbar = g.mean(0)
        if self.mode == "sync":
            g = gbar.expand_as(g)
        m.lerp_(g, 1 - cfg.beta1)
        v.mul_(cfg.beta2).addcmul_(g, g, value=1 - cfg.beta2)
        b1, b2 = 1 - cfg.beta1 ** (step + 1), 1 - cfg.beta2 ** (step + 1)
        denom = (v / b2).sqrt() + cfg.eps
        d = (m / b1) / denom
        source = teacher if cfg.uses_teacher else gbar
        assert source is not None
        self.shared_v.mul_(cfg.beta2).addcmul_(source, source, value=1 - cfg.beta2)
        shared = (self.shared_v / b2).sqrt() + cfg.eps
        z = d
        target = None
        phase = 0 if step < self.warm_end else 2 if step >= self.late_start else 1
        if self.teacher_m is not None:
            assert teacher is not None
            self.teacher_m.lerp_(teacher, 1 - cfg.beta1)
            target = self.teacher_m / b1 / shared
        if self.mode == "projection":
            assert target is not None and self.diagnostics is not None
            estimate = ca.observe(x, mixed, step) * d
            z, outside = project(d, target, cap, floor)
            by_coordinate = [
                (estimate.mean(0) - target).square(),
                (z.mean(0) - target).square(),
                target.square(),
                outside,
                torch.ones_like(target),
                (x - x.mean(0)).square().mean(0),
            ]
            for entry, group in zip(self.layout, self.layer_index, strict=True):
                sl = slice(entry.start, entry.start + entry.numel)
                self.diagnostics[phase, group].add_(
                    torch.stack([a[sl].sum(dtype=torch.float64) for a in by_coordinate])
                )
            if lr > 0:
                ca.u.lerp_(z.square(), 1 - cfg.ca_beta3)
        elif self.momentum is not None:
            assert target is not None
            z = self.momentum.apply(self.layout, self.layer_index, m, d, g, target, step, active, phase, lr > 0)
        elif self.accuracy_stats is not None:
            assert target is not None
            if active:
                z = d.clone()
                totals = []
                for group in range(len(self.layers)):
                    coords = torch.cat(
                        [
                            torch.arange(e.start, e.start + e.numel, device=d.device)
                            for e, j in zip(self.layout, self.layer_index, strict=True)
                            if j == group
                        ]
                    )
                    z[:, coords], obs = sign_accuracy.gate(
                        d[:, coords], target[coords], coords, self.seed, step, cfg.ca_sign_source, cfg.ca_sign_accuracy
                    )
                    totals.append(obs)
                if lr > 0:
                    self.accuracy_stats[phase].add_(sign_accuracy.step_summary(torch.stack(totals)))
        elif self.sign_stats is not None:
            assert target is not None
            if active:
                gated, disagree = sign_rule(d, target, cfg.ca_sign_mismatch)
                z = gated
                if self.mode == "teacher_sign_norm":
                    z = torch.empty_like(d)
                    for group in range(len(self.layers)):
                        slices = [
                            slice(e.start, e.start + e.numel)
                            for e, j in zip(self.layout, self.layer_index, strict=True)
                            if j == group
                        ]
                        base = torch.stack([d[:, sl].double().square().sum(1) for sl in slices]).sum(0)
                        kept = torch.stack([gated[:, sl].double().square().sum(1) for sl in slices]).sum(0)
                        scale = torch.where(base > 0, (kept / base).sqrt(), 1).to(d.dtype)
                        for sl in slices:
                            z[:, sl] = d[:, sl] * scale[:, None]
                if lr > 0:
                    for e, group in zip(self.layout, self.layer_index, strict=True):
                        sl = slice(e.start, e.start + e.numel)
                        base_mag = d[:, sl].abs()
                        removed = (base_mag - z[:, sl].abs()).clamp_min(0)
                        self.sign_stats[phase, group].add_(
                            torch.stack(
                                [
                                    (base_mag != 0).sum(),
                                    disagree[:, sl].sum(),
                                    base_mag.sum(dtype=torch.float64),
                                    removed.sum(dtype=torch.float64),
                                ]
                            )
                        )
        elif active and self.mode != "sync":
            if old_scale is not None:
                ratio = old_scale
            elif self.mode == "pooled":
                ratio = ((v.mean(0) / b2).sqrt() + cfg.eps) / shared
            else:
                ratio = denom / shared
            if cfg.ca_oracle_floor != "one":
                z = d * ratio.pow(cfg.ca_gamma).clamp(floor, cap)
            else:
                if self.mode != "unrestricted":
                    ratio = ratio.clamp(1, math.sqrt(len(x)))
                z = d * ratio.pow(cfg.ca_gamma)
        if self.shrinkage is not None and active and lr > 0:
            mag, applied = d.abs(), z.abs()
            base_err = applied_err = torch.zeros_like(d[0])
            if target is not None:
                low = torch.minimum(d, cap * d).mean(0)
                high = torch.maximum(d, cap * d).mean(0)
                base_err = (target.clamp(low, high) - target).square()
                applied_err = (z.mean(0) - target).square()
            observations = [
                (mag > 0).sum(0),
                (applied < mag).sum(0),
                ((mag > 0) & (applied == 0)).sum(0),
                mag.sum(0),
                (mag - applied).clamp_min(0).sum(0),
                base_err,
                applied_err,
            ]
            for entry, group in zip(self.layout, self.layer_index, strict=True):
                sl = slice(entry.start, entry.start + entry.numel)
                self.shrinkage[phase, group].add_(torch.stack([a[sl].sum(dtype=torch.float64) for a in observations]))
        for e in self.layout:
            sl = slice(e.start, e.start + e.numel)
            decay = 1 - lr * cfg.weight_decay if len(e.shape) >= 2 else 1
            x[:, sl].copy_(mixed[:, sl] * decay - lr * z[:, sl])
        ca.previous_lr.fill_(lr)
