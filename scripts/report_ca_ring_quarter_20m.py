"""Reconcile the ring transfer with synchronous and archived matched-seed endpoints."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import yaml
from ca_adamw_study import read, write
from ca_message4_tuning import source_rows
from ca_oracle_study import file_hash
from ca_ring_quarter_20m import ACCOUNT, SEEDS, design, rows_for
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_momentum_tuning import accounting, stats
from report_ca_ring_timing_20m import holm
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER

from decentralized_llm.runtime import source_digest

HISTORY = ("complete-timing-20m", "ring-timing-20m")
SYNC = ("sync", "sync")
LABELS = {"awc": "AWC", "full": "η = 1", "quarter": "η = ¼"}


def audit(root: Path, data: Path):
    inputs = read(root / "inputs.json")
    expected = {b["topology"]: b for b in inputs["baselines"]}
    for b in expected.values():
        for name, signature in b["sha256"].items():
            assert file_hash(root.parents[1] / "r-tuning" / b["study"] / name) == signature
    manifest = root / "manifests/transfer.json"
    assert read(manifest) == rows_for(root, "transfer")
    new = {r["id"] for r in read(manifest)}
    reports = root.parents[1] / "ca-adamw"
    prior = {r["trial"]: r for name in HISTORY for r in source_rows(reports / name, "trials.csv")}
    sources = {}
    records = []
    common = None
    for arm, row in design(root):
        top, uid = row["topology"], row["id"]
        old = None if uid in new else prior[uid]
        campaign = root if old is None else root.parent / old["campaign"]
        if campaign.name not in sources:
            info = read(campaign / "inputs.json")
            assert info["account"] == ACCOUNT and info["preset"] == "20m"
            commit = info["source_commit"]
            digest = source_digest(campaign / "source" / commit / "src/decentralized_llm")
            sources[campaign.name] = dict(commit=commit, source_sha256=digest)
        trial = campaign / "trials" / uid
        assert read(trial / "trial.json") == row
        receipt = read(trial / "outcome.json")
        assert receipt["account"] == ACCOUNT and receipt["source"] == sources[campaign.name]["commit"]
        assert receipt["status"] in ("complete", "diverged")
        digest = verify_endpoint(campaign, row, receipt, expected[top], expected_steps=6227)
        assert digest == sources[campaign.name]["source_sha256"]
        path = trial / receipt["attempt"]
        cfg = yaml.safe_load((path / "config.yaml").read_text())
        shared = [cfg[k] for k in ("model", "lr_schedule", "training", "evaluation")]
        if common is None:
            common = shared
        assert shared == common
        assert cfg["distributed"]["mode"] == ("ddp" if top == "sync" else "decentralized")
        opt = cfg["optimizer"]
        assert opt.get("moment_feedback", False) == (arm in ("full", "quarter"))
        assert not any(
            opt.get(k)
            for k in (
                "moment_second_feedback",
                "moment_first_after_update",
                "moment_second_after_update",
                "moment_conserve_second",
            )
        )
        if arm in ("sync", "awc"):
            assert not opt.get("moment_first_weight") and not opt.get("moment_second_weight")
        assert opt.get("ca_oracle", "none") == "none"
        hashes = {"receipt_sha256": file_hash(trial / "outcome.json")}
        for name in ("config.yaml", "events.jsonl", "metrics.jsonl", "result.json"):
            hashes[name + "_sha256"] = file_hash(path / name) if (path / name).is_file() else ""
        if old is not None:
            assert old["status"] == receipt["status"] == "complete" and float(old["loss"]) == receipt["loss"]
            assert all(old[k] == v for k, v in hashes.items())
        consensus = None
        if receipt["status"] == "complete":
            points = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
            assert [p["epoch"] for p in points] == list(range(1, 41))
            if top != "sync":
                consensus = mean(p["consensus_error"] for p in points)
        records.append(
            dict(
                topology=top,
                arm=arm,
                seed=row["seed"],
                trial=uid,
                status=receipt["status"],
                loss=receipt.get("loss"),
                consensus=consensus,
                alpha=opt.get("moment_first_weight", 0),
                eta=opt.get("moment_second_weight", 0),
                origin="new" if old is None else campaign.name,
                campaign=campaign.name,
                attempt=receipt["attempt"],
                job=f"{receipt['job']}_{receipt['task']}",
                source=receipt["source"],
                **hashes,
            )
        )
    assert len(records) == len({r["trial"] for r in records}) == 7 * len(SEEDS)
    assert {r["trial"] for r in records if r["origin"] == "new"} == new
    csv_file(data / "trials.csv", records)
    accounting(root, records, data, account=ACCOUNT)
    write(
        data / "inputs.json",
        dict(
            training=inputs,
            sources=sources,
            manifest_sha256=file_hash(manifest),
            archived_trials_sha256={name: file_hash(reports / name / "data/trials.csv") for name in HISTORY},
        ),
    )
    return records


def summarize(records: list[dict], data: Path):
    arrays = {}
    means = []
    for top in METHOD_ORDER:
        for arm in ("sync",) if top == "sync" else tuple(LABELS):
            rows = sorted((r for r in records if r["topology"] == top and r["arm"] == arm), key=lambda r: r["seed"])
            if not rows:
                continue
            assert [r["seed"] for r in rows] == list(SEEDS)
            x = np.array([r["loss"] for r in rows], dtype=float)
            arrays[top, arm] = x
            finite = x[np.isfinite(x)]
            means.append(
                dict(
                    topology=top,
                    arm=arm,
                    assigned=len(rows),
                    finite=len(finite),
                    loss=float(finite.mean()) if finite.size else None,
                    median=float(np.median(finite)) if finite.size else None,
                    std=float(finite.std(ddof=1)) if finite.size > 1 else None,
                )
            )
    assert len(arrays) == 7
    csv_file(data / "means.csv", means)
    pairs = [("ring_gain", ("ring", arm), ("ring", "quarter")) for arm in ("full", "awc")]
    pairs += [("sync_gap", key, SYNC) for key in arrays if key != SYNC]
    effects, splits = [], []
    for family, left, right in pairs:
        keys = dict(family=family, left_topology=left[0], left_arm=left[1], right_topology=right[0], right_arm=right[1])
        a, b = arrays[left], arrays[right]
        effects.append(dict(**keys, **stats(a, b)))
        for start in (0, 8):
            splits.append(
                dict(
                    **keys,
                    first_seed=SEEDS[start],
                    last_seed=SEEDS[start + 7],
                    **stats(a[start : start + 8], b[start : start + 8]),
                )
            )
    for family in ("ring_gain", "sync_gap"):
        holm([r for r in effects if r["family"] == family])
    for r in effects:
        r["supported"] = r["pairs"] == r["assigned"] and r["p_holm"] <= 0.05
    csv_file(data / "comparisons.csv", effects)
    csv_file(data / "split-seeds.csv", splits)
    return arrays, effects


def plot(arrays: dict, effects: list[dict], out: Path):
    gaps = {(r["left_topology"], r["left_arm"]): r for r in effects if r["family"] == "sync_gap"}
    fig, (loss, delta) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", sharey=True)
    labels = []
    delta.axvline(0, color="0.5", lw=1)
    for i, ((top, arm), x) in enumerate(arrays.items()):
        c = METHOD_COLORS[top]
        labels.append(METHOD_LABELS[top] + ("" if top == "sync" else "  ·  " + LABELS[arm]))
        loss.scatter(x, np.full_like(x, i), color=c, s=22, alpha=0.35, edgecolors="none")
        loss.scatter(np.nanmean(x), i, color=c, marker="D", s=50, edgecolors="white", linewidths=0.8, zorder=3)
        if top == "sync":
            delta.scatter(0, i, color=c, marker="D", s=42, zorder=3)
        else:
            r = gaps[top, arm]
            if r["lo"] is not None:
                m = r["mean_gain"]
                delta.errorbar(m, i, xerr=[[m - r["lo"]], [r["hi"] - m]], fmt="o", capsize=4, color=c)
    loss.set_yticks(range(len(labels)), labels)
    loss.set_ylim(len(labels) - 0.5, -0.5)
    loss.set_title("Validation loss", fontsize=12, weight="bold")
    loss.set_xlabel("Each seed and its group mean (diamond)")
    delta.set_title("Excess loss over synchronous AdamW", fontsize=12, weight="bold")
    delta.set_xlabel("Paired mean and 95% interval")
    for ax in (loss, delta):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.08)
    (out / "figures").mkdir(exist_ok=True)
    save_figure(fig, out / "figures/sync-comparison.svg")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    data = args.report.resolve() / "data"
    data.mkdir(parents=True, exist_ok=True)
    records = audit(args.root.resolve(), data)
    arrays, effects = summarize(records, data)
    plot(arrays, effects, args.report)
    print("Verified", len(records), "assignments and", len(effects), "paired contrasts")
