"""Reconcile the ring timing factorial with raw training outputs and archived baselines."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import yaml
from ca_adamw_study import read, write
from ca_message4_20m import ACCOUNT
from ca_message4_tuning import source_rows
from ca_oracle_study import file_hash
from ca_ring_feedback_20m import rows_for as feedback_rows
from ca_ring_timing_20m import BASELINE, CONTROL_SEEDS, PREVIOUS, SEEDS, design, rows_for
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_momentum_tuning import accounting, stats
from report_style import METHOD_COLORS

from decentralized_llm.runtime import source_digest


def verify_assignments(
    root: Path, assigned: list[tuple[str, str, int, dict, str | None, float, float]], *, extra: Path | None = None
):
    """Reconcile both topology studies with the same archived ledger and training checks."""
    inputs = read(root / "inputs.json")
    (expected,) = inputs["baselines"]
    assert inputs["account"] == ACCOUNT and inputs["preset"] == "20m"
    scope = {"ring": "pair", "cmp": "global"}[expected["topology"]]
    previous = root.parents[1] / "ca-adamw" / PREVIOUS
    archive = {r["trial"]: r for r in source_rows(previous, "trials.csv")}
    archive.update(
        {
            r["trial"]: r
            for r in source_rows(previous, "paired-seeds.csv")
            if r["topology"] == expected["topology"] and r["arm"] == "tuned"
        }
    )
    sources = {}
    for folder in (root, root.parent / PREVIOUS, root.parent / BASELINE, extra):
        if folder is None:
            continue
        info = read(folder / "inputs.json")
        assert expected in info["baselines"] and info["account"] == ACCOUNT
        commit = info["source_commit"]
        digest = source_digest(folder / "source" / commit / "src/decentralized_llm")
        sources[folder.name] = dict(commit=commit, source_sha256=digest)
    records = []
    for m, v, bits, row, origin, alpha, weight in assigned:
        assert row["topology"] == expected["topology"]
        camp = root.parent / origin if origin else root
        trial = camp / "trials" / row["id"]
        assert read(trial / "trial.json") == row
        receipt = read(trial / "outcome.json")
        assert receipt["status"] in ("complete", "diverged")
        assert receipt["account"] == ACCOUNT and receipt["source"] == sources[camp.name]["commit"]
        digest = verify_endpoint(camp, row, receipt, expected, expected_steps=6227)
        assert digest == sources[camp.name]["source_sha256"]
        path = trial / receipt["attempt"]
        opt = yaml.safe_load((path / "config.yaml").read_text())["optimizer"]
        assert opt.get("moment_first_weight", 0) == alpha
        assert opt.get("moment_second_weight", 0) == weight
        assert opt.get("moment_conserve_second", False) == row["values"].get("moment_conserve_second", False)
        assert opt.get("moment_feedback", False) == (m in ("before", "after"))
        assert opt.get("moment_second_feedback", False) == (v in ("before", "after"))
        assert opt.get("moment_first_after_update", False) == (m == "after")
        assert opt.get("moment_second_after_update", False) == (v == "after")
        for key, x in expected["winner"]["values"].items():
            assert opt[key.removeprefix("optimizer.")] == x
        if m != "off" or v != "off":
            assert opt["moment_scope"] == scope and opt["moment_bits"] == bits
        checks = {"receipt_sha256": file_hash(trial / "outcome.json")}
        for name in ("config.yaml", "events.jsonl", "metrics.jsonl", "result.json"):
            checks[name + "_sha256"] = file_hash(path / name) if (path / name).is_file() else ""
        consensus = None
        if receipt["status"] == "complete":
            points = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
            assert [x["epoch"] for x in points] == list(range(1, 41))
            consensus = mean(x["consensus_error"] for x in points)
        if origin and camp != extra:
            old = archive[row["id"]]
            assert old["status"] == "complete" and float(old["loss"]) == receipt["loss"]
            assert all(old[k] == x for k, x in checks.items() if k in old)
            assert consensus is not None and abs(float(old["consensus"]) - consensus) < 1e-10
        records.append(
            dict(
                m=m,
                v=v,
                bits=bits,
                seed=row["seed"],
                trial=row["id"],
                status=receipt["status"],
                loss=receipt.get("loss"),
                consensus=consensus,
                origin=origin if origin and camp != extra else "new",
                campaign=camp.name,
                second_weight=weight,
                conserve=opt.get("moment_conserve_second", False),
                attempt=receipt["attempt"],
                job=f"{receipt['job']}_{receipt['task']}",
                source=receipt["source"],
                **checks,
            )
        )
    return records, sources


def audit(root: Path, data: Path):
    manifest = root / "manifests/timing.json"
    assert read(manifest) == rows_for(root, "timing")
    previous = root.parents[1] / "ca-adamw" / PREVIOUS
    inputs = read(root / "inputs.json")
    extra = root.parent / "ring-feedback-20m"
    extra_manifest = extra / "manifests/feedback.json"
    assert read(extra_manifest) == feedback_rows(extra, "feedback")
    replication = extra / "manifests/replication.json"
    assert read(replication) == feedback_rows(extra, "replication")
    assigned = [
        (m, v, bits, row, origin, 0.5 if m != "off" else 0, float(v != "off"))
        for m, v, bits, row, origin in design(root)
    ]
    for row in read(extra_manifest) + read(replication):
        m = "after" if row["values"]["moment_first_weight"] else "off"
        assigned.append((m, "after", 4, row, extra.name, 0.5 if m == "after" else 0, 0.25))
    records, sources = verify_assignments(root, assigned, extra=extra)
    assert len(records) == len({r["trial"] for r in records}) == 320
    csv_file(data / "trials.csv", records)
    accounting(root, [r for r in records if r["campaign"] == root.name], data, account=ACCOUNT)
    with TemporaryDirectory(dir=data) as tmp:
        accounting(extra, [r for r in records if r["campaign"] == extra.name], Path(tmp), account=ACCOUNT)
        (Path(tmp) / "slurm-jobs.csv").replace(data / "feedback-jobs.csv")
    write(
        data / "inputs.json",
        dict(
            training=inputs,
            sources=sources,
            manifest_sha256=file_hash(manifest),
            feedback_sha256=file_hash(extra_manifest),
            replication_sha256=file_hash(replication),
            prior_hashes=read(previous / "data/sha256.json"),
        ),
    )
    return records


def comparisons():
    awc = ("off", "off")
    original = ("before", "current")
    delayed = ("after", "after")
    for first, second in (original, delayed):
        arms = [(first, "off"), ("off", second), (first, second)]
        for arm in arms:
            yield "messages", awc, arm
        for arm in arms[:2]:
            yield "messages", arm, (first, second)
    yield "timing", ("before", "off"), ("after", "off")
    yield "timing", ("off", "before"), ("off", "after")
    yield "timing", ("before", "before"), delayed
    yield "timing", original, ("after", "current")
    yield "persistence", ("current", "off"), ("before", "off")
    yield "persistence", ("off", "current"), ("off", "before")
    yield "persistence", original, ("before", "before")
    yield "replacement", original, delayed


def holm(rows: list[dict]):
    ordered = sorted(rows, key=lambda r: r["p"])
    adjusted = 0.0
    for i, r in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(ordered) - i) * r["p"]))
        r["p_holm"] = adjusted


def summarize(records: list[dict], data: Path):
    cells = defaultdict(list)
    probes = defaultdict(list)
    for r in records:
        if r["second_weight"] == 0.25:
            probes[r["m"], r["conserve"]].append(r)
        else:
            cells[r["m"], r["v"], r["bits"]].append(r)
    arrays = {}
    means = []
    for (m, v, bits), rows in cells.items():
        rows.sort(key=lambda r: r["seed"])
        assert [r["seed"] for r in rows] == list(SEEDS if bits == 4 else CONTROL_SEEDS)
        finite = [r for r in rows if r["status"] == "complete"]
        losses = [r["loss"] for r in finite]
        arrays[m, v, bits] = np.array([r["loss"] for r in rows], dtype=float)
        streams = int(m != "off") + int(v != "off")
        means.append(
            dict(
                m=m,
                v=v,
                bits=bits,
                streams=streams,
                assigned=len(rows),
                finite=len(finite),
                loss=mean(losses) if losses else None,
                median=median(losses) if losses else None,
                minimum=min(losses, default=None),
                maximum=max(losses, default=None),
                consensus=mean(r["consensus"] for r in finite) if finite else None,
            )
        )
    assert len(cells) == 18
    csv_file(data / "means.csv", means)
    effects = []
    split = []
    for family, base, method in comparisons():
        a, b = arrays[*base, 4], arrays[*method, 4]
        keys = dict(family=family, base_m=base[0], base_v=base[1], treatment_m=method[0], treatment_v=method[1])
        effects.append(dict(**keys, **stats(a, b)))
        for start in (0, 8):
            split.append(
                dict(
                    **keys,
                    first_seed=SEEDS[start],
                    last_seed=SEEDS[start + 7],
                    **stats(a[start : start + 8], b[start : start + 8]),
                )
            )
    for fam in {r["family"] for r in effects}:
        holm([r for r in effects if r["family"] == fam])
    csv_file(data / "comparisons.csv", effects)
    csv_file(data / "split-seeds.csv", split)
    controls = []
    for m in ("off", "after"):
        a, b = arrays[m, "after", 4][: len(CONTROL_SEEDS)], arrays[m, "after", 32]
        controls.append(dict(m=m, v="after", four_bit=float(a.mean()), fp32=float(b.mean()), **stats(a, b)))
    csv_file(data / "precision.csv", controls)
    extra = []
    reference = {
        "AWC": arrays["off", "off", 4],
        "previous": arrays["before", "current", 4],
        "m": arrays["after", "off", 4],
    }
    for m in ("off", "after"):
        vals = {
            "full": arrays[m, "after", 4][: len(CONTROL_SEEDS)],
            "AWC": arrays["off", "off", 4][: len(CONTROL_SEEDS)],
        }
        for conserve, rule in ((False, "weak"), (True, "conserving")):
            group = sorted(probes[m, conserve], key=lambda r: r["seed"])
            assert [r["seed"] for r in group] == list(SEEDS if conserve else CONTROL_SEEDS)
            losses = np.array([r["loss"] for r in group], dtype=float)
            vals[rule] = losses[: len(CONTROL_SEEDS)]
            if conserve:
                reference["v" if m == "off" else "joint"] = losses
        for old, new in (("full", "weak"), ("weak", "conserving"), ("AWC", "conserving")):
            a, b = vals[old], vals[new]
            extra.append(
                dict(
                    m=m,
                    v="after",
                    baseline=old,
                    treatment=new,
                    base_loss=float(a.mean()),
                    treatment_loss=float(b.mean()),
                    **stats(a, b),
                )
            )
    csv_file(data / "feedback.csv", extra)
    replications = []
    for start in (8, 0):
        batch = []
        for old, new in (("AWC", "v"), ("AWC", "joint"), ("m", "joint"), ("v", "joint"), ("previous", "joint")):
            a, b = reference[old][start:], reference[new][start:]
            batch.append(
                dict(
                    first_seed=SEEDS[start],
                    last_seed=SEEDS[-1],
                    baseline=old,
                    treatment=new,
                    base_loss=float(a.mean()),
                    treatment_loss=float(b.mean()),
                    **stats(a, b),
                )
            )
        holm(batch)
        replications.extend(batch)
    csv_file(data / "replication.csv", replications)
    return effects


def plot(effects: list[dict], out: Path):
    focus = [r for r in effects if r["family"] == "messages" and r["base_m"] == r["base_v"] == "off"]
    labels = ["m only", "v only", "m and v"] * 2
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.7), layout="constrained")
    for ax, title, offset in zip(axes, ("Previous policy", "After the update"), (0, 3), strict=True):
        ax.axvline(0, color="0.5", lw=1)
        for i, r in enumerate(focus[offset : offset + 3]):
            if r["lo"] is None:
                continue
            gain = r["mean_gain"]
            ax.errorbar(
                gain, i, xerr=[[gain - r["lo"]], [r["hi"] - gain]], fmt="o", capsize=4, color=METHOD_COLORS["ring"]
            )
        ax.set_yticks(range(3), labels[offset : offset + 3])
        ax.set_ylim(2.5, -0.5)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=9)
    fig.supxlabel("AWC loss minus correction loss (nats/token), paired 95% intervals", fontsize=10)
    path = out / "figures/gains.svg"
    path.parent.mkdir(exist_ok=True)
    save_figure(fig, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    data = args.report.resolve() / "data"
    data.mkdir(parents=True, exist_ok=True)
    records = audit(root, data)
    effects = summarize(records, data)
    plot(effects, args.report)
    print("Verified", len(records), "assignments and", len(effects), "paired contrasts")
