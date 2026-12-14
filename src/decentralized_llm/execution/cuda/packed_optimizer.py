# pyright: reportMissingParameterType=false
"""Gathered AdamW and consensus over canonical, independently owned worker arenas.

All committed writes follow one global, sticky finite latch. A failed worker
therefore prevents partial optimizer/consensus updates in every other worker.
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from decentralized_llm.algorithms.ca_adamw import CommunicationState, layer_name
from decentralized_llm.config import Config
from decentralized_llm.models.packed import PackedLlama
from decentralized_llm.runtime import NonfiniteUpdateError

from .kernels import jit


@jit
def _gather(POINTERS, DESC, GRAD, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    block, worker = tl.program_id(0), tl.program_id(1)
    parameter = tl.load(DESC + block * 6)
    offset = tl.load(DESC + block * 6 + 1)
    destination = tl.load(DESC + block * 6 + 2)
    size = tl.load(DESC + block * 6 + 3)
    local_size = tl.load(DESC + block * 6 + 4)
    pointer = tl.load(POINTERS + parameter).to(tl.pointer_type(tl.float32))
    i = tl.arange(0, BLOCK)
    g = tl.load(pointer + worker * local_size + offset + i, i < size, other=0.0)
    tl.store(GRAD + worker * STRIDE + destination + i, g, i < size)


@jit
def _statistics(G, PARTIAL, STRIDE: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    block, worker = tl.program_id(0), tl.program_id(1)
    i = block * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + worker * STRIDE + i, i < STRIDE, other=0.0)
    tl.store(PARTIAL + worker * PARTS + block, tl.sum(g * g, 0))


@jit
def _finish_statistics(
    PARTIAL,
    LOSS,
    FINITE,
    SCALE,
    NORMS,
    PARTS: tl.constexpr,
    N: tl.constexpr,
    MAX_NORM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    valid = tl.load(FINITE) != 0
    for worker in range(N):
        norm = tl.sqrt(tl.sum(tl.load(PARTIAL + worker * PARTS + i, i < PARTS, other=0.0), 0))
        loss = tl.load(LOSS + worker)
        valid = valid & (norm == norm) & (norm != float("inf"))
        valid = valid & (loss == loss) & (tl.abs(loss) != float("inf"))
    tl.store(FINITE, valid.to(tl.int32))
    if valid:
        for worker in range(N):
            norm = tl.sqrt(tl.sum(tl.load(PARTIAL + worker * PARTS + i, i < PARTS, other=0.0), 0))
            scale = 1.0 if MAX_NORM == 0.0 else tl.minimum(1.0, MAX_NORM / (norm + 1.0e-6))
            tl.store(SCALE + worker, scale)
            tl.store(NORMS + worker, norm)


@jit
def _coefficients(LR, STEP, FINITE, COEF, B1: tl.constexpr, B2: tl.constexpr, WD: tl.constexpr):
    if tl.load(FINITE) != 0:
        step = (tl.load(STEP) + 1).to(tl.float64)
        lr = tl.load(LR).to(tl.float64)
        c1 = 1.0 - libdevice.pow(tl.full((), B1, tl.float64), step) if B1 != 0.0 else 1.0
        c2 = 1.0 - libdevice.pow(tl.full((), B2, tl.float64), step) if B2 != 0.0 else 1.0
        tl.store(COEF, 1.0 - lr * WD)
        tl.store(COEF + 1, lr / c1)
        tl.store(COEF + 2, libdevice.sqrt(c2))
        tl.store(COEF + 3, 1.0 / c1)


@jit
def _adam(
    P,
    G,
    M,
    V,
    HISTORY,
    DESC,
    SCALE,
    FINITE,
    COEF,
    STRIDE: tl.constexpr,
    FEEDBACK_GAMMA: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    CA: tl.constexpr,
    N: tl.constexpr,
    CALIBRATION: tl.constexpr,
    B3: tl.constexpr,
    STRENGTH: tl.constexpr,
    WARMUP: tl.constexpr,
    GUARD: tl.constexpr,
    LAYER: tl.constexpr,
    PREVIEW: tl.constexpr,
    N_LAYERS: tl.constexpr,
    MIXED=None,
    Q=None,
    U=None,
    PREV_LR=None,
    LR=None,
    STEP=None,
    ENERGIES=None,
    LAYER_SCALE=None,
    LAYER_IDS=None,
):
    if tl.load(FINITE) != 0:
        block, worker = tl.program_id(0), tl.program_id(1)
        start = tl.load(DESC + block * 6 + 2)
        size = tl.load(DESC + block * 6 + 3)
        decay = tl.load(DESC + block * 6 + 5)
        i = tl.arange(0, BLOCK)
        address = worker * STRIDE + start + i
        p = tl.load(P + address, i < size, other=0.0)
        g = tl.load(G + address, i < size, other=0.0) * tl.load(SCALE + worker)
        m = tl.load(M + address, i < size, other=0.0)
        v = tl.load(V + address, i < size, other=0.0)
        if B1 > 0.5:
            m = tl.fma(g - m, 1.0 - B1, m)
        else:
            m = tl.fma(m - g, B1, g)
        v = v * B2 + (g * g) * (1.0 - B2)
        denominator = tl.sqrt(v) / tl.load(COEF + 2) + EPS
        a = tl.full((BLOCK,), 1.0, tl.float32)
        if CA:
            mixed = tl.load(MIXED + address, i < size, other=0.0)
            q = tl.load(Q + address, i < size, other=0.0)
            u = tl.load(U + address, i < size, other=0.0)
            prev_lr = tl.load(PREV_LR).to(tl.float32)
            sample = (p - mixed) / tl.where(prev_lr > 0, prev_lr, 1.0)
            q = tl.where((prev_lr > 0) & (N > 1), q + (1.0 - B3) * (sample * sample - q), q)
            if STRENGTH > 0 and N > 1:
                if LAYER and not PREVIEW:
                    group = tl.load(LAYER_IDS + block)
                    a = tl.load(LAYER_SCALE + worker * N_LAYERS + group)
                else:
                    ratio = tl.minimum(1.0, tl.maximum(0.0, q / (CALIBRATION * u + GUARD)))
                    k = (1.0 - B1) / (1.0 + B1)
                    factor = (k + (1.0 - k) * ratio) / (k + (1.0 / N - k) * ratio)
                    active = (prev_lr > 0) & (tl.load(STEP) >= WARMUP)
                    a = tl.where(active, libdevice.pow(factor, STRENGTH / 2.0), 1.0)
            direction = (tl.load(COEF + 3) * m) / denominator
            applied = a * direction
            if PREVIEW:
                pos = (worker * tl.num_programs(0) + block) * 2
                tl.store(ENERGIES + pos, tl.sum(tl.where(i < size, direction * direction, 0.0), 0))
                tl.store(ENERGIES + pos + 1, tl.sum(tl.where(i < size, applied * applied, 0.0), 0))
            else:
                tl.store(Q + address, q, i < size)
                new_u = tl.where(tl.load(LR) > 0, u + (1.0 - B3) * (applied * applied - u), u)
                tl.store(U + address, new_u, i < size)
            p = mixed
        if not PREVIEW:
            base = p
            p = p * tl.where(decay != 0, tl.load(COEF), 1.0)
            delta = tl.load(COEF + 1) * m / denominator
            if CA:
                delta = delta * a
            p = p - delta
            if FEEDBACK_GAMMA != 0:
                delta = p - base
                previous = tl.load(HISTORY + address, i < size, other=0.0)
                p = (p + FEEDBACK_GAMMA * delta) - FEEDBACK_GAMMA * previous
                tl.store(HISTORY + address, delta, i < size)
            tl.store(P + address, p, i < size)
            tl.store(M + address, m, i < size)
            tl.store(V + address, v, i < size)


@jit
def _mix(
    P,
    SCRATCH,
    PEERS,
    STEP,
    GAMMA,
    FINITE,
    STRIDE: tl.constexpr,
    N: tl.constexpr,
    PHASES: tl.constexpr,
    COMPLETE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.load(FINITE) != 0:
        worker = tl.program_id(1)
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        own = tl.load(P + worker * STRIDE + i, i < STRIDE, other=0.0)
        if COMPLETE:
            mixed = tl.full((BLOCK,), 0.0, tl.float32)
            for peer in range(N):
                mixed += tl.load(P + peer * STRIDE + i, i < STRIDE, other=0.0)
            mixed /= N
        else:
            phase = tl.load(STEP) % PHASES
            peer = tl.load(PEERS + phase * N + worker)
            mixed = (own + tl.load(P + peer * STRIDE + i, i < STRIDE, other=0.0)) * 0.5
        gamma = tl.load(GAMMA)
        mixed = tl.where(gamma == 1.0, mixed, mixed * gamma + own * (1.0 - gamma))
        tl.store(SCRATCH + worker * STRIDE + i, mixed, i < STRIDE)


@jit
def _commit_mix(P, SCRATCH, FINITE, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    if tl.load(FINITE) != 0:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(P + i, tl.load(SCRATCH + i, i < SIZE, other=0.0), i < SIZE)


@jit
def _commit_metrics(
    FINITE,
    STEP,
    LOSS,
    LAST_LOSS,
    LOSS_SUM,
    NORMS,
    CLIPS,
    N: tl.constexpr,
    MAX_NORM: tl.constexpr,
    LOCAL_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if tl.load(FINITE) != 0:
        i = tl.arange(0, BLOCK)
        loss = tl.load(LOSS + i, i < N, other=0.0)
        tl.store(LAST_LOSS + i, loss, i < N)
        tl.store(LOSS_SUM, tl.load(LOSS_SUM) + tl.sum(loss, 0) * LOCAL_TOKENS)
        if MAX_NORM > 0.0:
            norm = tl.load(NORMS + i, i < N, other=0.0)
            clips = tl.load(CLIPS + i, i < N, other=0)
            tl.store(CLIPS + i, clips + (norm > MAX_NORM).to(tl.int64), i < N)
        tl.store(STEP, tl.load(STEP) + 1)


class ArenaAdamW:
    """Complete independent updates, including consensus and device counters."""

    def __init__(self, model: PackedLlama, config: Config):
        self.model, self.config = model, config
        self.parameters = tuple(model.parameters())
        self.arena = model.parameter_storage
        if not self.arena.is_cuda or self.arena.dtype != torch.float32:
            raise ValueError("GH200 AdamW requires FP32 CUDA arenas")
        self.ca = CommunicationState(self.arena, config, model.layout) if config.optimizer.name == "ca_adamw" else None
        self.feedback_gamma = config.distributed.error_feedback_gamma
        self.previous_update = torch.zeros_like(self.arena) if self.feedback_gamma != 0 else None
        self.first_moment_storage = torch.zeros_like(self.arena)
        self.second_moment_storage = torch.zeros_like(self.arena)
        self.gradients = torch.zeros_like(self.arena)
        self.scratch = torch.empty_like(self.arena) if config.distributed.mode == "decentralized" else None
        self.workers, self.stride = self.arena.shape
        self.block = 4096
        desc = [
            (
                index,
                offset,
                entry.start + offset,
                min(self.block, entry.numel - offset),
                entry.numel,
                int(len(entry.shape) >= 2),
            )
            for index, entry in enumerate(model.layout)
            for offset in range(0, entry.numel, self.block)
        ]
        self.descriptors = torch.tensor(desc, dtype=torch.int64, device=self.arena.device)
        self.moment_descriptors = self.descriptors
        self.local_descriptors = None
        self.embedding_config = config.optimizer.embedding_optimizer()
        self.embedding_descriptors = None
        if config.optimizer.moment_targets != "all":
            from decentralized_llm.algorithms.moment_correction import selected

            # Gather every gradient. Partition only the Adam update, once before CUDA capture.
            share = [selected(e, config.optimizer.moment_targets) for e in model.layout]
            shared = [row for row in desc if share[row[0]]]
            local = [row for row in desc if not share[row[0]]]
            if self.embedding_config is not None:
                embedding = [row for row in local if selected(model.layout[row[0]], "embedding")]
                local = [row for row in local if not selected(model.layout[row[0]], "embedding")]
                if not embedding:
                    raise ValueError("missing embedding descriptors")
                self.embedding_descriptors = torch.tensor(embedding, dtype=torch.int64, device=self.arena.device)
            if not shared or not local:
                raise ValueError("selective moment correction requires shared and local tensors")
            self.moment_descriptors = torch.tensor(shared, dtype=torch.int64, device=self.arena.device)
            self.local_descriptors = torch.tensor(local, dtype=torch.int64, device=self.arena.device)
        self.layer_ranges = []
        self.layer_energies = self.layer_scales = self.layer_ids = None
        if self.ca and config.optimizer.ca_granularity == "layer":
            groups: dict[str, int] = {}
            ids = [groups.setdefault(layer_name(model.layout[row[0]].name), len(groups)) for row in desc]
            for group in range(len(groups)):
                first = ids.index(group)
                end = first + ids.count(group)
                assert all(value == group for value in ids[first:end])
                self.layer_ranges.append((first, end))
            self.layer_ids = torch.tensor(ids, device=self.arena.device)
            self.layer_energies = self.arena.new_zeros((self.workers, len(desc), 2))
            self.layer_scales = self.arena.new_ones((self.workers, len(groups)))
        if self.ca is not None and self.ca.oracle is not None:
            if self.ca.oracle.accuracy_stats is not None or self.ca.oracle.momentum is not None:
                self.accuracy_seed = self.arena.new_tensor(config.runtime.seed, dtype=torch.int64)
            if self.ca.oracle.momentum is not None:
                from decentralized_llm.algorithms.momentum_vote import BLOCK

                self.vote_block_ids = torch.tensor(
                    [self.ca.oracle.momentum.starts[row[0]] + row[1] // BLOCK for row in desc], device=self.arena.device
                )
            if self.ca.oracle.accuracy_stats is not None:
                from decentralized_llm.algorithms.sign_accuracy import RAW

                self.accuracy_raw = self.arena.new_zeros((len(self.ca.oracle.layers), len(RAW)), dtype=torch.float64)
                self.accuracy_calibration = self.arena.new_zeros((len(self.ca.oracle.layers), 4), dtype=torch.float64)
            if config.optimizer.ca_oracle == "teacher_sign_norm":
                self.sign_energy = self.arena.new_zeros(
                    (len(self.ca.oracle.layers), self.workers, 2), dtype=torch.float64
                )
            self.oracle_layer_ids = torch.tensor(
                [self.ca.oracle.layer_index[row[0]] for row in desc], device=self.arena.device
            )
        self.pointers = torch.empty(len(self.parameters), dtype=torch.int64, device=self.arena.device)
        self.parts = triton.cdiv(self.stride, self.block)
        self.partial = self.arena.new_empty((self.workers, self.parts))
        self.scales = self.arena.new_ones(self.workers)
        self.norms = self.arena.new_zeros(self.workers)
        self.losses = self.arena.new_zeros(self.workers)
        self.coefficients = self.arena.new_empty(4)
        self.lr = torch.tensor(config.optimizer.lr, dtype=torch.float64, device=self.arena.device)
        self.gamma = self.arena.new_tensor(1.0)
        self.finite = torch.ones((), dtype=torch.int32, device=self.arena.device)
        self.completed = torch.zeros((), dtype=torch.int64, device=self.arena.device)
        self.clip_counts = torch.zeros(self.workers, dtype=torch.int64, device=self.arena.device)
        self.loss_sum = self.arena.new_zeros(())
        topology = config.distributed.topology if config.distributed.mode == "decentralized" else "complete"
        self.complete = topology == "complete"
        self.phases = (
            (self.workers - 1).bit_length()
            if topology == "one_peer_exponential"
            else 2
            if topology == "one_peer_ring"
            else 1
        )
        self.phases = max(1, self.phases)
        peers = [
            [
                (
                    (worker ^ (1 << phase))
                    if topology == "one_peer_exponential"
                    else (worker + (1 if (worker + phase) % 2 == 0 else -1)) % self.workers
                )
                for worker in range(self.workers)
            ]
            for phase in range(self.phases)
        ]
        self.peers = torch.tensor(peers, dtype=torch.int64, device=self.arena.device)
        self._gradient_owners = []
        self._capturing = False
        self._finalized = False

    def zero_grad(self):
        if self._finalized:
            raise RuntimeError("captured gradients are owned by the graph; replay the complete update")
        for parameter in self.parameters:
            parameter.grad = None

    def bind_gradients(self):
        gradients = [p.grad for p in self.parameters]
        if any(g is None or not g.is_contiguous() or g.dtype != torch.float32 for g in gradients):
            raise ValueError("every fused leaf requires a contiguous FP32 gradient")
        gradients = cast(list[torch.Tensor], gradients)
        self.pointers.copy_(torch.tensor([g.data_ptr() for g in gradients], dtype=torch.int64))
        self._gradient_owners = gradients

    def finalize_capture(self):
        if not self._capturing or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("finalize_capture must follow capture, outside its context")
        self.bind_gradients()
        self._capturing, self._finalized = False, True

    def mix(self, *, commit: bool = True):
        if self.scratch is None or self.workers == 1:
            return
        _mix[(self.parts, self.workers)](
            self.arena,
            self.scratch,
            self.peers,
            self.completed,
            self.gamma,
            self.finite,
            self.stride,
            self.workers,
            self.phases,
            self.complete,
            self.block,
            enable_fp_fusion=False,
        )
        if not commit:
            return
        _commit_mix[(triton.cdiv(self.arena.numel(), self.block),)](
            self.arena, self.scratch, self.finite, self.arena.numel(), self.block
        )

    def step(self, means, teacher=None, *, teacher_finite=None):
        if self.config.optimizer.uses_teacher:
            if teacher is None or teacher.shape != (self.stride,) or teacher.device != self.arena.device:
                raise ValueError("projection requires a common-weight gradient matching the parameter arena")
            valid = teacher.isfinite().all() if teacher_finite is None else teacher_finite
            self.finite.mul_(valid.to(torch.int32))
        if torch.cuda.is_current_stream_capturing():
            self._capturing = True
        else:
            self.bind_gradients()
        cfg = self.config.optimizer
        maximum = cfg.grad_clip or 0.0
        _gather[(len(self.descriptors), self.workers)](
            self.pointers, self.descriptors, self.gradients, self.stride, self.block
        )
        _statistics[(self.parts, self.workers)](self.gradients, self.partial, self.stride, self.parts, self.block)
        _finish_statistics[(1,)](
            self.partial,
            means,
            self.finite,
            self.scales,
            self.norms,
            self.parts,
            self.workers,
            maximum,
            triton.next_power_of_2(self.parts),
        )
        self._set_coefficients(cfg)
        decentralized = self.config.distributed if self.config.distributed.mode == "decentralized" else None
        if decentralized and decentralized.scheme == "awc":
            self.mix(commit=self.ca is None)
        if self.ca is not None and self.ca.oracle is not None:
            from .ca_oracles import oracle_step

            oracle_step(self, teacher)
        elif cfg.correct_moments:
            from .moment_correction import correct_step

            correct_step(self, cfg, self.moment_descriptors)
            if self.local_descriptors is not None:
                self._apply_adam(cfg, self.local_descriptors)
            if self.embedding_config is not None:
                # Clipping and model mixing happen once. Only the embedding may need new bias factors.
                emb = self.embedding_config
                if (emb.beta1, emb.beta2) != (cfg.beta1, cfg.beta2):
                    self._set_coefficients(emb)
                if emb.correct_moments:
                    correct_step(self, emb, self.embedding_descriptors)
                else:
                    self._apply_adam(emb, self.embedding_descriptors)
        else:
            self._apply_adam(cfg, self.descriptors)
        if self.ca is not None:
            self.ca.previous_lr.copy_(torch.where(self.finite != 0, self.lr, self.ca.previous_lr))
        if decentralized and decentralized.scheme == "atc":
            self.mix()
        _commit_metrics[(1,)](
            self.finite,
            self.completed,
            means,
            self.losses,
            self.loss_sum,
            self.norms,
            self.clip_counts,
            self.workers,
            maximum,
            self.config.training.batch_tokens // self.workers,
            triton.next_power_of_2(self.workers),
        )

    def _set_coefficients(self, cfg):
        _coefficients[(1,)](
            self.lr,
            self.completed,
            self.finite,
            self.coefficients,
            cfg.beta1,
            cfg.beta2,
            cfg.weight_decay,
            enable_fp_fusion=False,
        )

    def _apply_adam(self, cfg, descriptors):
        adam_args = (
            self.arena,
            self.gradients,
            self.first_moment_storage,
            self.second_moment_storage,
            self.previous_update if self.previous_update is not None else self.arena,
            descriptors,
            self.scales,
            self.finite,
            self.coefficients,
            self.stride,
            self.feedback_gamma,
            cfg.beta1,
            cfg.beta2,
            cfg.eps,
            self.block,
        )
        launch = _adam[(len(descriptors), self.workers)]
        ca_args: dict[str, Any] = dict(
            CA=self.ca is not None,
            N=self.workers,
            CALIBRATION=self.ca.coefficient if self.ca else 1.0,
            B3=cfg.ca_beta3,
            STRENGTH=cfg.ca_gamma,
            WARMUP=cfg.ca_warmup_steps,
            GUARD=cfg.ca_eps,
            LAYER=False,
            N_LAYERS=1,
        )
        if self.ca is not None:
            ca_args.update(
                MIXED=self.scratch if self.workers > 1 else self.arena,
                Q=self.ca.q,
                U=self.ca.u,
                PREV_LR=self.ca.previous_lr,
                LR=self.lr,
                STEP=self.completed,
            )
            if self.layer_energies is not None and self.layer_scales is not None:
                ca_args.update(
                    LAYER=True,
                    ENERGIES=self.layer_energies,
                    LAYER_SCALE=self.layer_scales,
                    LAYER_IDS=self.layer_ids,
                    N_LAYERS=len(self.layer_ranges),
                )
                launch(*adam_args, **ca_args, PREVIEW=True, enable_fp_fusion=False)
                for index, (first, end) in enumerate(self.layer_ranges):
                    raw, scaled = self.layer_energies[:, first:end].sum(dim=1).unbind(1)
                    self.layer_scales[:, index].copy_(torch.where(raw > 0, (scaled / raw).sqrt(), 1))
        launch(*adam_args, **ca_args, PREVIEW=False, enable_fp_fusion=False)

    def inspect(self, expected_step=None):
        finite, completed = int(self.finite.item()), int(self.completed.item())
        if not finite:
            raise NonfiniteUpdateError(f"nonfinite GH200 update after {completed} successful updates")
        if expected_step is not None and completed != expected_step:
            raise RuntimeError(f"GH200 counter mismatch: device={completed}, expected={expected_step}")
        return completed

    def _groups(self):
        cfg = self.config.optimizer
        return [
            dict(
                lr=float(self.lr.item()),
                betas=(cfg.beta1, cfg.beta2),
                eps=cfg.eps,
                weight_decay=decay,
                amsgrad=False,
                maximize=False,
                foreach=None,
                capturable=False,
                differentiable=False,
                fused=True,
            )
            for decay in (cfg.weight_decay, 0.0)
        ]

    def local_state_dict(self, worker) -> dict[str, Any]:
        step = self.completed.detach().float().cpu()
        state = {
            entry.name: dict(
                step=step.clone(),
                exp_avg=self.model.parameter_view(self.first_moment_storage, entry)[worker],
                exp_avg_sq=self.model.parameter_view(self.second_moment_storage, entry)[worker],
            )
            for entry in self.model.layout
        }
        groups = [
            dict(group, params=[entry.name for entry in self.model.layout if (len(entry.shape) >= 2) == (index == 0)])
            for index, group in enumerate(self._groups())
        ]
        local: dict[str, Any] = dict(state=state, param_groups=groups)
        if self.ca is not None:
            local["ca"] = {**self.ca.state_dict(), "q": self.ca.q[worker], "u": self.ca.u[worker]}
        return local

    def state_dict(self) -> dict[str, Any]:
        self.inspect()
        return dict(
            version=1,
            **({"ca": self.ca.state_dict()} if self.ca is not None else {}),
            previous_update=self.previous_update,
            layout=self.model.layout_metadata(),
            first_moment_storage=self.first_moment_storage,
            second_moment_storage=self.second_moment_storage,
            workers=[
                dict(steps=[self.completed.detach().float().clone() for _ in self.model.layout], groups=self._groups())
                for _ in range(self.workers)
            ],
        )

    @torch.no_grad()
    def load_state_dict(self, state):
        steps = []
        groups = []
        if (
            state.get("version") != 1
            or state["layout"] != self.model.layout_metadata()
            or len(state["workers"]) != self.workers
        ):
            raise ValueError("incompatible canonical GH200 optimizer layout")
        for name in ("first_moment_storage", "second_moment_storage"):
            if state[name].shape != self.arena.shape:
                raise ValueError("incompatible canonical moment arena shape")
        for worker in state["workers"]:
            if len(worker["steps"]) != len(self.model.layout):
                raise ValueError("incompatible canonical optimizer steps")
            steps.extend(float(value) for value in worker["steps"])
            groups.append(worker["groups"])
        if not steps or any(
            not math.isfinite(step) or step != steps[0] or step < 0 or step != int(step) for step in steps
        ):
            raise ValueError("GH200 requires equal nonnegative integral Adam steps on all parameters")
        cfg = self.config.optimizer
        for worker_groups in groups:
            for group, decay in zip(worker_groups, (cfg.weight_decay, 0.0), strict=True):
                if (
                    tuple(group["betas"]) != (cfg.beta1, cfg.beta2)
                    or group["eps"] != cfg.eps
                    or group["weight_decay"] != decay
                    or group["amsgrad"]
                    or group["maximize"]
                ):
                    raise ValueError("checkpoint optimizer settings disagree with GH200 configuration")
        previous = state.get("previous_update")
        if self.previous_update is not None:
            if not isinstance(previous, torch.Tensor) or previous.shape != self.arena.shape:
                raise ValueError("missing or incompatible error_feedback previous_update")
        elif previous is not None:
            raise ValueError("unexpected error_feedback previous_update")
        CommunicationState.restore(self.ca, state.get("ca"))
        if self.previous_update is not None:
            self.previous_update.copy_(cast(torch.Tensor, previous))
        # Validation precedes every mutation; captured tensors retain their storage.
        for name in ("first_moment_storage", "second_moment_storage"):
            getattr(self, name).copy_(state[name])
        self.completed.fill_(int(steps[0]))
        self.lr.fill_(groups[0][0]["lr"])
        self.finite.fill_(1)
