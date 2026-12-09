"""Measure the applied coordinate multipliers at the original seed-45 winning recipes."""

import argparse
import json
from pathlib import Path

import yaml

from decentralized_llm.backends.packed.engine import PackedBackend
from decentralized_llm.config import Config
from decentralized_llm.training.loop import train


class CountBounds(PackedBackend):
    def prepare(self):
        super().prepare()
        assert self.capture is not None
        self.optimizer.bound_counts.zero_()

    def update(self, next_batch, preload, start, stop, step, total, *, collect_metrics=True):
        metrics = super().update(next_batch, preload, start, stop, step, total, collect_metrics=collect_metrics)
        if stop == total:
            sums = self.optimizer.bound_counts.sum((0, 1)).tolist()
            names = ("active", "applied_lower", "applied_upper", "ratio_lower", "ratio_upper", "forced_lower")
            record = dict(zip(names, sums, strict=True))
            record.update(steps=step + 1, parameters=self.config.model.parameter_count, workers=self.workers)
            (self.config.runtime.output_dir / "bounds.json").write_text(json.dumps(record, indent=2) + "\n")
        return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = yaml.safe_load(args.config.read_text())
    raw["runtime"]["output_dir"] = str(args.output.resolve())
    config = Config.model_validate(raw)
    assert config.runtime.seed == 45 and config.optimizer.ca_gamma == 0.5
    final = train(config, backend_factory=CountBounds)
    assert final["validation"]["validation_complete"] and final["validation"]["split"] == "full"
