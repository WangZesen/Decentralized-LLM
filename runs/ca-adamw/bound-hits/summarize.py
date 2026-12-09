"""Verify the replay coverage and summarize exact multiplier-bound hits and archived shadow estimates."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

REPORT = Path(__file__).resolve().parent
STUDY = REPORT.parent
TRIALS = STUDY.parent / "ca-bound-hits/trials"


def save_csv(name: str, rows: list[dict]):
    with (REPORT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path: Path):
    return json.loads(path.read_bytes())


def run_event(path: Path):
    with path.open() as stream:
        return next(event for line in stream if (event := json.loads(line))["event"] == "run")


def shadow():
    original = STUDY / "campaign"
    with (STUDY / "results/trials.csv").open() as stream:
        refs = {r["id"]: r for r in csv.DictReader(stream)}
    rows = []
    for trial in read(original / "manifests/shadow.json"):
        ref = refs[trial["id"]]
        path = original / "trials" / trial["id"] / ref["attempt"] / "shadow.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["shadow_sha256"]
        with np.load(path) as arrays:
            times = arrays["step"] > 100
            ratio = arrays["ratio"][times]
            multiplier = arrays["multiplier"][times]
            assert np.isfinite(ratio).all() and ratio.shape[1:] == (8, 4736)
            rows.append(
                dict(
                    vocab=trial["vocab"],
                    topology=trial["topology"],
                    seed=trial["seed"],
                    recorded_steps=int(times.sum()),
                    observations=ratio.size,
                    ratio_lower=int((ratio <= 0).sum()),
                    ratio_upper=int((ratio >= 1).sum()),
                    multiplier_lower=int((multiplier == 1).sum()),
                    multiplier_upper=int((multiplier == np.float32(np.sqrt(8))).sum()),
                    shadow_sha256=ref["shadow_sha256"],
                )
            )
    save_csv("shadow.csv", rows)


def replays():
    rows = []
    with (STUDY / "results/trials.csv").open() as stream:
        original = list(csv.DictReader(stream))
    winners = {
        (r["vocab"], r["topology"]): r["recipe"]
        for r in read(STUDY / "results/selected-recipes.json")
        if r["arm"] == "CA"
    }
    for vocab in (8192, 32000):
        for topo in ("cmp", "ring"):
            cell = f"{vocab}-{topo}"
            path = TRIALS / cell
            cfg = yaml.safe_load((path / "config.yaml").read_text())
            expected = yaml.safe_load((STUDY / f"results/configs/{cell}-ca_adamw.yaml").read_text())
            assert (
                cfg["optimizer"] == expected["optimizer"]
                and cfg["runtime"]["seed"] == expected["runtime"]["seed"] == 45
            )
            assert cfg["model"] == expected["model"] and cfg["distributed"] == expected["distributed"]
            (ref,) = (
                r
                for r in original
                if (int(r["vocab"]), r["topology"], int(r["seed"])) == (vocab, topo, 45)
                and json.loads(r["settings"]) == winners[vocab, topo]
            )
            old_path = STUDY / "campaign/trials" / ref["id"] / ref["attempt"] / "events.jsonl"
            assert hashlib.sha256(old_path.read_bytes()).hexdigest() == ref["events_sha256"]
            old, new = run_event(old_path), run_event(path / "events.jsonl")
            for key in ("cache", "sampling", "world_size", "physical_gpu_count", "initialization"):
                assert old[key] == new[key]
            counts = read(path / "bounds.json")
            result = read(path / "result.json")
            steps = {8192: 1606, 32000: 3001}[vocab]
            assert result["step"] == counts["steps"] == steps and result["validation"]["validation_complete"]
            assert (
                result["validation"]["split"] == "full"
                and result["validation"]["tokens"] == {8192: 205067297, 32000: 197411295}[vocab]
            )
            assert counts["workers"] == 8 and counts["parameters"] == {8192: 5262528, 32000: 9833664}[vocab]
            active = counts["active"]
            total = counts["workers"] * counts["parameters"] * (steps - 1)
            assert counts["forced_lower"] == counts["workers"] * counts["parameters"] * max(
                1, cfg["optimizer"]["ca_warmup_steps"]
            )
            assert active + counts["forced_lower"] == total
            assert (
                0 <= counts["ratio_lower"] <= counts["applied_lower"]
                and 0 <= counts["ratio_upper"] <= counts["applied_upper"]
            )
            assert counts["applied_lower"] + counts["applied_upper"] <= active
            rows.append(
                dict(
                    vocab=vocab,
                    topology=topo,
                    seed=45,
                    warmup_steps=cfg["optimizer"]["ca_warmup_steps"],
                    archived_trial=ref["id"],
                    source_sha256=new["environment"]["source_sha256"],
                    counts_sha256=hashlib.sha256((path / "bounds.json").read_bytes()).hexdigest(),
                    **counts,
                    active_lower_pct=100 * counts["applied_lower"] / active,
                    active_upper_pct=100 * counts["applied_upper"] / active,
                    all_lower_pct=100 * (counts["applied_lower"] + counts["forced_lower"]) / total,
                    all_upper_pct=100 * counts["applied_upper"] / total,
                    validation_loss=result["validation"]["loss"],
                )
            )
    save_csv("applied.csv", rows)


if __name__ == "__main__":
    shadow()
    replays()
