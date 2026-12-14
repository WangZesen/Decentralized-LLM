"""Verify ring layer tuning and compare frozen choices on fresh and historical pairs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import yaml
from ca_adamw_study import candidate, read, write
from ca_layer_moments_20m import design
from ca_message4_tuning import source_rows
from ca_oracle_study import file_hash
from ca_ring_layer_tuning_20m import (
    ACCOUNT,
    FRESH,
    HISTORICAL,
    KEYS,
    SELECTION,
    STAGES,
    TARGETS,
    controls,
    ranking,
    rows_for,
)
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_layer_moments_20m import LABEL, communication, hashes, payload, sync_controls
from report_ca_momentum_tuning import accounting, stats
from report_ca_ring_timing_20m import holm
from report_style import METHOD_COLORS, METHOD_ORDER

from decentralized_llm.runtime import source_digest

HISTORY = "layer-moments-20m"


def check_trial(root: Path, row: dict, base: dict, digest: str, *, stage: str, prior: dict | None = None):
    uid, values = row["id"], row["values"]
    trial = root / "trials" / uid
    assert row == candidate(32000, "ring", values, row["seed"]) == read(trial / "trial.json")
    rec = read(trial / "outcome.json")
    info = read(root / "inputs.json")
    assert rec["status"] in ("complete", "diverged") and rec["account"] == info["account"] == ACCOUNT
    assert rec["source"] == info["source_commit"]
    assert verify_endpoint(root, row, rec, base, expected_steps=6227) == digest
    path = trial / rec["attempt"]
    sums = hashes(trial, path)
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    opt = cfg["optimizer"]
    assert cfg["runtime"]["amp"] and cfg["distributed"]["mode"] == "decentralized"
    assert opt.get("ca_oracle", "none") == "none"
    assert not any(
        opt.get(k)
        for k in (
            "moment_second_feedback",
            "moment_second_after_update",
            "moment_first_after_update",
            "moment_conserve_second",
        )
    )
    corrected = "moment_bits" in values
    target = values.get("moment_targets", "all" if corrected else "awc")
    assert bool(opt.get("moment_feedback")) == corrected
    assert bool(opt.get("moment_first_weight")) == bool(opt.get("moment_second_weight")) == corrected
    if corrected:
        assert values["moment_bits"] == 4 and values["moment_scope"] == "pair"
        assert opt.get("moment_targets", "all") == target
    if prior is not None:
        assert all(prior[k] == v for k, v in sums.items())
        assert prior["status"] == rec["status"] == "complete" and float(prior["loss"]) == rec["loss"]
        assert prior["target"] == target and prior["source"] == rec["source"]
    else:
        events = (json.loads(line) for line in (path / "events.jsonl").read_text().splitlines())
        policy = next(e["policy"] for e in events if e["event"] == "execution")
        assert policy.get("moment_exchange") == (payload("ring", target, 4) if corrected else None)
    consensus = None
    if rec["status"] == "complete":
        points = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        assert [p["epoch"] for p in points] == list(range(1, 41)) and np.isfinite(rec["loss"])
        consensus = mean(p["consensus_error"] for p in points)
    return dict(
        stage=stage,
        target=target,
        seed=row["seed"],
        trial=uid,
        status=rec["status"],
        loss=rec.get("loss"),
        **{k: values[k] for k in KEYS},
        alpha=opt.get("moment_first_weight", 0),
        eta=opt.get("moment_second_weight", 0),
        consensus=consensus,
        origin=root.name if prior else "new",
        attempt=rec["attempt"],
        job=f"{rec['job']}_{rec['task']}",
        source=rec["source"],
        **sums,
    )


def history(root: Path, sync: Path, base: dict):
    archived = root.parent / HISTORY
    old_report = root.parents[1] / "ca-adamw" / HISTORY
    old = {r["trial"]: r for r in source_rows(old_report, "trials.csv")}
    meta = source_rows(old_report, "inputs.json")
    assert isinstance(meta, dict)
    assert meta["training"]["baselines"][1] == base
    digests = {}
    records = []
    for target, bits, source, row in design(archived):
        if row["topology"] != "ring" or target not in ("awc", "all", *TARGETS) or bits not in (0, 4):
            continue
        folder = root.parent / (source or HISTORY)
        if folder.name not in digests:
            src = meta["sources"][folder.name]
            digest = source_digest(folder / "source" / src["commit"] / "src/decentralized_llm")
            assert digest == src["source_sha256"]
            digests[folder.name] = digest
        records.append(check_trial(folder, row, base, digests[folder.name], stage="historical", prior=old[row["id"]]))
    assert len(records) == 64
    refs, sync_hash = sync_controls(sync, base["cache"])
    assert sync_hash == meta["sync_trials_sha256"]
    return (
        records,
        refs,
        dict(
            layer_ledger=file_hash(old_report / "data/trials.csv"),
            sync_ledger=sync_hash,
            sources=digests,
        ),
    )


def audit(root: Path, sync: Path, data: Path):
    info = read(root / "inputs.json")
    (base,) = info["baselines"]
    for name, signature in base["sha256"].items():
        assert file_hash(root.parents[1] / "r-tuning" / base["study"] / name) == signature
    digest = source_digest(root / "source" / info["source_commit"] / "src/decentralized_llm")
    manifests = {}
    trials = []
    for stage in STAGES:
        file = root / "manifests" / f"{stage}.json"
        rows = read(file)
        assert rows == rows_for(root, stage)
        manifests[stage] = file_hash(file)
        trials.extend(check_trial(root, row, base, digest, stage=stage) for row in rows)
    prior, refs, fingerprints = history(root, sync, base)
    trials.extend(prior)
    ledger = {r["trial"]: r for r in trials}
    assert len(ledger) == len(trials)
    accounting(root, trials, data, account=ACCOUNT)
    with (data / "slurm-jobs.csv").open() as f:
        jobs = {r["job"]: r for r in csv.DictReader(f)}
    for r in trials:
        if r["origin"] == "new":
            job = jobs[r["job"]]
            assert job["state"] == "COMPLETED" and job["exit_code"] == "0:0"
    csv_file(data / "trials.csv", trials)
    csv_file(data / "sync.csv", refs)
    recipes = {t: controls(root, t) for t in TARGETS}
    write(
        data / "inputs.json",
        dict(training=info, source_sha256=digest, manifests=manifests, archived_sha256=fingerprints, recipes=recipes),
    )
    finalists = []
    for target in TARGETS:
        order = ranking(root, target, ("finalists",), list(SELECTION))
        assert order[0] == recipes[target]["tuned"]
        for rank, recipe in enumerate(order, 1):
            values = [ledger[candidate(32000, "ring", recipe, s)["id"]]["loss"] for s in [42, *SELECTION]]
            finalists.append(
                dict(
                    target=target,
                    rank=rank,
                    original=recipe == recipes[target]["initial"],
                    **{k: recipe[k] for k in KEYS},
                    alpha=recipe["moment_first_weight"],
                    eta=recipe["moment_second_weight"],
                    **{f"seed_{s}": v for s, v in zip([42, *SELECTION], values, strict=True)},
                    selection_mean=mean(values[1:]),
                )
            )
    csv_file(data / "finalists.csv", finalists)
    return ledger, refs, recipes


def cohort_results(ledger: dict, refs: list[dict], recipes: dict, cohort: str, seeds: range):
    pairs, means, effects = [], [], []
    matrix, embed = TARGETS
    losses = {}

    def add(group: str, target: str, bits: int, observations: list[dict]):
        top = "sync" if target in ("fp32", "int4_ef") else "ring"
        rows = sorted(observations, key=lambda x: int(x["seed"]))
        assert [int(r["seed"]) for r in rows] == list(seeds) and group not in losses
        losses[group] = np.array([r["loss"] if r["loss"] not in (None, "") else np.nan for r in rows], dtype=float)
        consensus = [float(r["consensus"]) for r in rows if r.get("consensus") not in (None, "")]
        valid = np.isfinite(losses[group])
        means.append(
            dict(
                cohort=cohort,
                group=group,
                topology=top,
                target=target,
                bits=bits,
                complete=int(sum(valid)),
                loss=float(np.mean(losses[group])) if valid.all() else None,
                consensus=mean(consensus) if len(consensus) == len(seeds) else None,
                **communication(top, target, bits),
            )
        )
        pairs.extend(dict(cohort=cohort, group=group, seed=r["seed"], trial=r["trial"], loss=r["loss"]) for r in rows)

    def fetch(recipe: dict):
        return [ledger[candidate(32000, "ring", recipe, s)["id"]] for s in seeds]

    if cohort == "historical":
        for arm, bits in (("fp32", 32), ("int4_ef", 4)):
            add(arm, arm, bits, [r for r in refs if r["target"] == arm])
    add("awc", "awc", 0, fetch(recipes[matrix]["awc"]))
    if cohort == "historical":
        add("all", "all", 4, [r for r in ledger.values() if r["target"] == "all"])
    for t in TARGETS:
        for role, recipe in recipes[t].items():
            if role == "awc" or (cohort == "historical" and role not in ("initial", "tuned")):
                continue
            is_awc = role == "matched_awc"
            add(f"{t}.{role}", "awc" if is_awc else t, 0 if is_awc else 4, fetch(recipe))

    families = {
        "tuning": ("{t}.initial", "{t}.tuned"),
        "vs_awc": ("awc", "{t}.tuned"),
    }
    if cohort == "fresh":
        families.update(
            vs_matched=("{t}.matched_awc", "{t}.tuned"),
            optimizer_change=("{t}.initial", "{t}.optimizer_only"),
            strength_change=("{t}.optimizer_only", "{t}.tuned"),
        )
    else:
        for name in ("fp32", "int4_ef", "all"):
            families["vs_" + name] = (name, "{t}.tuned")
    families["head_to_head"] = (embed + ".tuned", matrix + ".tuned")
    for family, (left, right) in families.items():
        batch = []
        for t in TARGETS[:1] if family == "head_to_head" else TARGETS:
            a, b = left.format(t=t), right.format(t=t)
            diff = losses[a] - losses[b]
            batch.append(
                dict(
                    cohort=cohort,
                    family=family,
                    target=t,
                    reference=a,
                    selected=b,
                    **stats(losses[a], losses[b]),
                    first_eight=float(diff[:8].mean()),
                    last_eight=float(diff[8:].mean()),
                )
            )
        holm(batch)
        effects.extend(batch)
    return pairs, means, effects


def summarize(ledger: dict, refs: list[dict], recipes: dict, data: Path):
    pairs, means, effects = [], [], []
    for name, seeds in (("fresh", FRESH), ("historical", HISTORICAL)):
        cohort_pairs, cohort_means, cohort_effects = cohort_results(ledger, refs, recipes, name, seeds)
        pairs.extend(cohort_pairs)
        means.extend(cohort_means)
        effects.extend(cohort_effects)
    assert [r["topology"] for r in means if r["cohort"] == "historical"] == sorted(
        [r["topology"] for r in means if r["cohort"] == "historical"], key=METHOD_ORDER.index
    )
    csv_file(data / "paired-seeds.csv", pairs)
    csv_file(data / "means.csv", means)
    csv_file(data / "comparisons.csv", effects)
    return pairs, effects


def plot(pairs: list[dict], effects: list[dict], figures: Path):
    figures.mkdir(exist_ok=True, parents=True)
    by_seed = {
        (r["group"], int(r["seed"])): float(r["loss"] if r["loss"] not in (None, "") else np.nan)
        for r in pairs
        if r["cohort"] == "fresh"
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    labels = {
        "tuning": "Total tuning gain",
        "optimizer_change": "Optimizer change",
        "strength_change": "Strength change",
        "vs_awc": "vs. tuned AWC",
        "vs_matched": "vs. matched AWC",
    }
    for ax, target in zip(axes, TARGETS, strict=True):
        ax.axvline(0, color="#637383", lw=1.1)
        ax.axhline(1.5, color="#dce1e6", lw=1)
        for y, family in enumerate(reversed(labels)):
            (row,) = (r for r in effects if r["cohort"] == "fresh" and r["target"] == target and r["family"] == family)
            diffs = np.array([by_seed[row["reference"], s] - by_seed[row["selected"], s] for s in FRESH])
            ax.scatter(diffs * 1000, y + np.linspace(-0.15, 0.15, len(diffs)), s=12, color="#667a91", alpha=0.46)
            if row["lo"] is not None:
                ax.plot([row["lo"] * 1000, row["hi"] * 1000], [y, y], lw=3, color=METHOD_COLORS["ring"])
                ax.scatter(
                    row["mean_gain"] * 1000,
                    y,
                    marker="D",
                    s=38,
                    color=METHOD_COLORS["ring"],
                    edgecolor="#732639",
                    linewidth=0.8,
                    zorder=4,
                )
        ax.set_title(LABEL[target], fontsize=12, weight="bold", loc="left")
        ax.set_yticks(range(len(labels)), list(reversed(list(labels.values()))))
        ax.set_ylim(-0.48, len(labels) - 0.52)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#aab4bf", lw=0.5, alpha=0.35)
    fig.supxlabel("Loss reduction on seeds 69–84  (10⁻³ nats/token)     •     Positive favors the change", fontsize=10)
    fig.tight_layout(pad=1.2)
    save_figure(fig, figures / "paired-gains.svg")


def replay(data: Path):
    with (data / "trials.csv").open() as f:
        ledger = {r["trial"]: r for r in csv.DictReader(f)}
    with (data / "sync.csv").open() as f:
        refs = list(csv.DictReader(f))
    return ledger, refs, read(data / "inputs.json")["recipes"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--sync", type=Path, default=Path("../Decentralized-LLM-sync-quantized/runs"))
    args = cli.parse_args()
    data = args.report / "data"
    data.mkdir(exist_ok=True, parents=True)
    audited = audit(args.root.resolve(), args.sync.resolve(), data) if args.root else replay(data)
    pairs, effects = summarize(*audited, data)
    plot(pairs, effects, args.report / "figures")
