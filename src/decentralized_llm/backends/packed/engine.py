"""Batched independent workers, or one shared synchronous model."""

from collections.abc import Callable
from typing import Any

import torch

from decentralized_llm.algorithms.packed_adamw import PackedAdamW
from decentralized_llm.algorithms.packed_muon import PackedMuonAdamW
from decentralized_llm.algorithms.schedules import learning_rates, set_learning_rates
from decentralized_llm.backends.api import Runtime
from decentralized_llm.config import Config
from decentralized_llm.data.sampling import NextBatch
from decentralized_llm.execution.native import TrainingExecution, build_execution
from decentralized_llm.execution.oracle_teacher import OracleTeacher
from decentralized_llm.models.initialization import initialize_model
from decentralized_llm.models.llama import Llama
from decentralized_llm.models.packed import PackedLlama
from decentralized_llm.runtime import NonfiniteUpdateError, atomic_json


class PackedBackend:
    def __init__(self, config: Config, device: torch.device, runtime: Runtime):
        self.config, self.device, self.runtime = config, device, runtime
        self.workers = config.distributed.world_size if config.distributed.mode == "decentralized" else 1
        self.model = PackedLlama(
            config.model, self.workers, config.runtime.attention_backend, canonical=initialize_model(config)
        ).to(device)
        self.optimizer: Any = (
            PackedMuonAdamW(self.model, config)
            if config.optimizer.name == "muon_adamw"
            else PackedAdamW(self.model, config)
        )
        self.execution: TrainingExecution
        self.capture: Any = None
        self.teacher: OracleTeacher | None = None

    def prepare(self) -> None:
        self.execution = build_execution(self.model, self.config, self.device)
        if self.config.optimizer.uses_teacher:
            self.teacher = OracleTeacher(self.model, self.config, self.device)
        if (
            self.execution.policy["backend"] in ("gh200", "a100")
            and self.config.runtime.fused_optimizer
            and self.config.runtime.decentralized_optimizer != "reference"
            and self.config.optimizer.name in ("adamw", "ca_adamw")
        ):
            from decentralized_llm.execution.cuda.capture import CapturedUpdate
            from decentralized_llm.execution.cuda.packed_optimizer import ArenaAdamW

            state = self.optimizer.state_dict()
            self.optimizer = ArenaAdamW(self.model, self.config)
            self.optimizer.load_state_dict(state)
            self.capture = CapturedUpdate(
                self.model, self.optimizer, self.execution, self.config, self.device, self.teacher
            )
            self.capture.prepare()
        self.execution.policy["update_capture"] = self.capture is not None
        if self.config.optimizer.correct_moments:
            from decentralized_llm.algorithms.moment_correction import moment_exchange

            self.execution.policy["moment_exchange"] = moment_exchange(self.model.layout, self.config)

    def arrange(self, tensor: torch.Tensor) -> torch.Tensor:
        # The global sampler orders position r, r+N, ... onto worker r.
        return tensor.view(-1, self.workers, tensor.shape[-1]).transpose(0, 1).contiguous()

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
    ) -> dict[str, Any]:
        cfg = self.config
        length = cfg.model.context_length
        rates = learning_rates(cfg, stop * length, total * length)
        if self.capture is not None:
            self.capture.execute(next_batch, preload, start, stop, rates["lr"])
            # Do not commit host progress or loader cursors for a rejected update.
            self.inspect(step + 1)
            norms, means = self.optimizer.norms, self.optimizer.losses
        else:
            set_learning_rates(self.optimizer.param_groups, rates)
            self.optimizer.zero_grad()
            if self.teacher is not None:
                self.teacher.begin()
            cursor = start
            loss_sum = torch.zeros(self.workers, device=self.device)
            denominator = (stop - start) * length / self.workers
            while cursor < stop:
                (x, y), spec = next_batch()
                if spec.start != cursor or spec.stop > stop:
                    raise ValueError("loader/optimizer global cursor mismatch")
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cfg.runtime.amp):
                    x, y = self.arrange(x), self.arrange(y)
                    losses = self.execution(x, y)
                    loss = losses.sum() / denominator
                loss.backward()
                if self.teacher is not None:
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cfg.runtime.amp):
                        self.teacher.backward(x, y, denominator)
                loss_sum += losses.detach()
                cursor = spec.stop
                preload()
            norms = self.optimizer.clip_grad_norm_(cfg.optimizer.grad_clip)
            if not torch.isfinite(loss_sum).all():
                raise NonfiniteUpdateError("nonfinite packed loss")
            if cfg.optimizer.name == "ca_adamw":
                target = None
                if self.teacher is not None:
                    target, valid = self.teacher.finish()
                    if not valid:
                        raise NonfiniteUpdateError("nonfinite common-weight gradient")
                self.optimizer.step_awc(cfg.distributed.topology, step, target)
            else:
                if cfg.distributed.mode == "decentralized" and cfg.distributed.scheme == "awc":
                    self.model.mix_(cfg.distributed.topology, step)
                if cfg.optimizer.correct_moments:
                    self.optimizer.step_corrected(cfg.optimizer, step)
                else:
                    self.optimizer.step()
            if cfg.distributed.mode == "decentralized" and cfg.distributed.scheme == "atc":
                self.model.mix_(cfg.distributed.topology, step)
            means = loss_sum / denominator
        if stop == total and cfg.optimizer.ca_oracle == "projection":
            from decentralized_llm.algorithms.ca_oracles import METRICS, PHASES

            oracle = self.optimizer.ca.oracle
            atomic_json(
                cfg.runtime.output_dir / "oracle-diagnostics.json",
                dict(
                    steps=step + 1,
                    layers=oracle.layers,
                    phases=PHASES,
                    metrics=METRICS,
                    phase_ends=[oracle.warm_end, oracle.late_start, step + 1],
                    sums=oracle.diagnostics.cpu().tolist(),
                ),
            )
        if stop == total and cfg.optimizer.ca_oracle in ("teacher_sign", "teacher_sign_norm"):
            from decentralized_llm.algorithms.ca_oracles import PHASES, SIGN_METRICS

            oracle = self.optimizer.ca.oracle
            atomic_json(
                cfg.runtime.output_dir / "sign-diagnostics.json",
                dict(
                    layers=oracle.layers,
                    phases=PHASES,
                    metrics=SIGN_METRICS,
                    steps=step + 1,
                    sums=oracle.sign_stats.cpu().tolist(),
                ),
            )
        if stop == total and cfg.optimizer.ca_oracle == "sign_accuracy":
            from decentralized_llm.algorithms.ca_oracles import PHASES
            from decentralized_llm.algorithms.sign_accuracy import METRICS as ACCURACY_METRICS

            oracle = self.optimizer.ca.oracle
            atomic_json(
                cfg.runtime.output_dir / "accuracy-diagnostics.json",
                dict(
                    layers=[*oracle.layers, "all"],
                    phases=PHASES,
                    metrics=ACCURACY_METRICS,
                    steps=step + 1,
                    sums=oracle.accuracy_stats.cpu().tolist(),
                ),
            )
        if stop == total and cfg.optimizer.ca_oracle == "momentum_vote":
            from decentralized_llm.algorithms.ca_oracles import PHASES
            from decentralized_llm.algorithms.momentum_vote import METRICS as VOTE_METRICS

            oracle = self.optimizer.ca.oracle
            atomic_json(
                cfg.runtime.output_dir / "momentum-diagnostics.json",
                dict(
                    layers=oracle.layers,
                    phases=PHASES,
                    metrics=VOTE_METRICS,
                    steps=step + 1,
                    blocks=oracle.momentum.blocks,
                    sums=oracle.momentum.stats.cpu().tolist(),
                ),
            )
        if stop == total and cfg.optimizer.ca_oracle_floor != "one":
            from decentralized_llm.algorithms.ca_oracles import PHASES, SHRINK_METRICS

            oracle = self.optimizer.ca.oracle
            atomic_json(
                cfg.runtime.output_dir / "shrinkage.json",
                dict(
                    layers=oracle.layers,
                    phases=PHASES,
                    metrics=SHRINK_METRICS,
                    steps=step + 1,
                    sums=oracle.shrinkage.cpu().tolist(),
                ),
            )
        if not collect_metrics:
            return {}
        return {
            **rates,
            "gradient_norm": float(norms.mean()),
            "local_loss": float(means.mean()),
            "local_gradient_norms": norms.tolist(),
            "local_losses": means.tolist(),
        }

    def inspect(self, expected_step: int | None = None) -> None:
        if self.capture is not None:
            self.optimizer.inspect(expected_step)

    @torch.no_grad()
    def evaluation_model(self, average: bool = True) -> tuple[Llama, torch.Tensor]:
        if not average and self.workers > 1:
            raise ValueError("packed decentralized evaluation requires averaged parameters")
        model = initialize_model(self.config).to(self.device)
        model.execution_policy = self.model.execution_policy.copy()
        self.model.copy_average_to(model)
        squared = torch.zeros(self.workers, device=self.device, dtype=torch.float64)
        for entry in self.model.layout:
            local = self.model.get_parameter(entry.name).double()
            squared += (local - model.get_parameter(entry.name).double()).flatten(1).square().sum(1)
        return model, squared.sqrt().mean()

    def state_dict(self, training_state: bool) -> dict[str, Any]:
        self.inspect()
        state = {"model": self.model.packed_state_dict()}
        if training_state:
            state["optimizer"] = self.optimizer.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any], training_state: bool) -> None:
        self.model.load_packed_state_dict(state["model"])
        if training_state:
            self.optimizer.load_state_dict(state["optimizer"])

    def memory_report(self) -> dict[str, Any]:
        previous = self.optimizer.previous_update
        mixing = self.optimizer.scratch if self.capture is not None else self.model.mixing_scratch_bytes
        mixing_bytes = mixing.nbytes if isinstance(mixing, torch.Tensor) else mixing or 0
        return {
            "parameter_bytes": self.model.parameter_count * self.model.parameter_storage.element_size(),
            "parameter_storage_bytes": self.model.parameter_storage.nbytes,
            "optimizer": {
                "implementation": (
                    "triton" if self.capture is not None else getattr(self.optimizer, "implementation", "reference")
                ),
                "history_bytes": previous.nbytes if previous is not None else 0,
                **(
                    {"communication_state_bytes": sum(t.nbytes for t in self.optimizer.ca.tensors().values())}
                    if getattr(self.optimizer, "ca", None) is not None
                    else {}
                ),
                "scratch_bytes": (
                    self.optimizer.scratch.nbytes if self.capture is None and self.optimizer.scratch is not None else 0
                ),
            },
            "parameter_mixing": {"snapshot_bytes": mixing_bytes, "retained_snapshot_bytes": mixing_bytes},
        }
