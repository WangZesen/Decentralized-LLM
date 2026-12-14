"""Audit the two-by-two ring experiment and estimate the incremental effect of embedding exchange."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import read, write
from ca_message4_tuning import source_rows
from ca_oracle_study import file_hash
from ca_ring_combined_20m import ACCOUNT, ARMS, FRESH, PRIOR, REPLICATION, design, recipes, rows_for
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_layer_moments_20m import hashes, payload
from report_ca_momentum_tuning import accounting, stats
from report_ca_ring_timing_20m import holm
from report_style import METHOD_COLORS

from decentralized_llm.runtime import source_digest


def expected_payload(arm: str):
    if arm == "awc":
        return payload("ring", "awc", 0)
    if arm == "embedding":
        return payload("ring", "embedding", 4)
    info = payload("ring", "transformer_matrices", 4)
    if arm in ("combined", "split_combined"):
        extra = payload("ring", "embedding", 4)
        for key in ("tensors", "parameters", "blocks", "bytes_per_stream", "moment_bytes_sent"):
            info[key] += extra[key]
        info["total_bytes_sent"] += extra["moment_bytes_sent"]
        info["targets"] += "+embedding"
    return info


def audit(root: Path, data: Path):
    info = read(root / "inputs.json")
    (base,) = info["baselines"]
    for name, signature in base["sha256"].items():
        assert file_hash(root.parents[1] / "r-tuning" / base["study"] / name) == signature
    manifest = root / "manifests/combined.json"
    assert read(manifest) == rows_for(root, "combined")
    prior = root.parents[1] / "ca-adamw" / PRIOR
    ledger = {r["trial"]: r for r in source_rows(prior, "trials.csv")}
    digests = {}
    records = []
    for cohort, arm, origin, row in design(root):
        folder = root.parent / origin if origin else root
        src = read(folder / "inputs.json")["source_commit"]
        if src not in digests:
            digests[src] = source_digest(folder / "source" / src / "src/decentralized_llm")
        trial = folder / "trials" / row["id"]
        assert read(trial / "trial.json") == row
        rec = read(trial / "outcome.json")
        assert rec["status"] in ("complete", "diverged") and rec["account"] == ACCOUNT and rec["source"] == src
        assert verify_endpoint(folder, row, rec, base, expected_steps=6227) == digests[src]
        path = trial / rec["attempt"]
        sums = hashes(trial, path)
        traffic = expected_payload(arm)
        events = (json.loads(line) for line in (path / "events.jsonl").read_text().splitlines())
        policy = next(e["policy"] for e in events if e["event"] == "execution")
        assert policy.get("moment_exchange") == (None if arm == "awc" else traffic)
        if origin:
            old = ledger[row["id"]]
            assert old["origin"] == "new" and all(old[k] == v for k, v in sums.items())
            assert old["status"] == rec["status"] == "complete" and float(old["loss"]) == rec["loss"]
        consensus = None
        if rec["status"] == "complete":
            points = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
            assert np.isfinite(rec["loss"]) and [p["epoch"] for p in points] == list(range(1, 41))
            consensus = mean(p["consensus_error"] for p in points)
        records.append(
            dict(
                cohort=cohort,
                arm=arm,
                seed=row["seed"],
                trial=row["id"],
                origin=origin or "new",
                status=rec["status"],
                loss=rec.get("loss"),
                consensus=consensus,
                bytes_per_update=traffic["total_bytes_sent"],
                job=f"{rec['job']}_{rec['task']}",
                source=src,
                attempt=rec["attempt"],
                **sums,
            )
        )
    assert len(records) == len({(r["origin"], r["trial"]) for r in records}) == 224
    accounting(root, records, data, account=ACCOUNT)
    with (data / "slurm-jobs.csv").open() as stream:
        jobs = {r["job"]: r for r in csv.DictReader(stream)}
    for record in records:
        if record["origin"] == "new":
            job = jobs[record["job"]]
            assert job["state"] == "COMPLETED" and job["exit_code"] == "0:0"
    csv_file(data / "trials.csv", records)
    write(
        data / "inputs.json",
        dict(
            training=info,
            recipes=recipes(root),
            sources=digests,
            manifest_sha256=file_hash(manifest),
            prior_sha256=file_hash(prior / "data/trials.csv"),
        ),
    )
    return records


def analyze(records: list[dict], data: Path):
    summaries, contrasts, deltas = [], [], []
    for cohort, seeds in (("fresh", FRESH), ("replication", REPLICATION)):
        values = {}
        arms = (
            ARMS
            if cohort == "fresh"
            else ("awc", "embedding", "archived_strong", "strong", "combined", "split_combined")
        )
        for arm in arms:
            rows = sorted(
                (r for r in records if r["cohort"] == cohort and r["arm"] == arm), key=lambda r: int(r["seed"])
            )
            assert [int(r["seed"]) for r in rows] == list(seeds)
            losses = np.array([r["loss"] if r["loss"] not in (None, "") else np.nan for r in rows], dtype=float)
            values[arm] = losses
            valid = np.isfinite(losses)
            sent = expected_payload(arm)["total_bytes_sent"]
            assert all(int(r["bytes_per_update"]) == sent for r in rows)
            summaries.append(
                dict(
                    cohort=cohort,
                    arm=arm,
                    pairs=len(seeds),
                    complete=int(valid.sum()),
                    loss=float(losses.mean()) if valid.all() else None,
                    consensus=mean(float(r["consensus"]) for r in rows) if valid.all() else None,
                    bytes_per_update=sent,
                    terabytes_per_run=sent * 6227 / 1e12,
                )
            )
        effects = {
            "shared_vs_strong": ("strong", "combined"),
            "split_vs_strong": ("strong", "split_combined"),
        }
        if cohort == "fresh":
            values["split_effect"] = values["split_local"] - values["split_combined"]
            values["shared_effect"] = values["strong"] - values["combined"]
            effects.update(
                add_weak_at_split=("split_local", "split_combined"),
                change_betas_local=("strong", "split_local"),
                change_betas_combined=("combined", "split_combined"),
                interaction=("split_effect", "shared_effect"),
            )
        else:
            effects.update(
                rerun=("archived_strong", "strong"),
                shared_vs_awc=("awc", "combined"),
                split_vs_awc=("awc", "split_combined"),
                shared_vs_embedding=("embedding", "combined"),
                split_vs_embedding=("embedding", "split_combined"),
            )
        batches = {"primary": [], "diagnostic": []}
        for label, (left, right) in effects.items():
            family = "primary" if right in ("combined", "split_combined") and left == "strong" else "diagnostic"
            delta = values[left] - values[right]
            half = len(seeds) // 2
            row = dict(
                cohort=cohort,
                family=family if cohort == "fresh" else "descriptive",
                contrast=label,
                reference=left,
                selected=right,
                **stats(values[left], values[right]),
                first_half=float(delta[:half].mean()),
                second_half=float(delta[half:].mean()),
                p_holm=None,
            )
            deltas.extend(
                dict(cohort=cohort, contrast=label, seed=seed, gain=float(x))
                for seed, x in zip(seeds, delta, strict=True)
            )
            contrasts.append(row)
            batches[family].append(row)
        if cohort == "fresh":
            for batch in batches.values():
                holm(batch)
    csv_file(data / "means.csv", summaries)
    csv_file(data / "comparisons.csv", contrasts)
    csv_file(data / "paired-gains.csv", deltas)
    return contrasts, deltas


def plot(contrasts: list[dict], deltas: list[dict], figures: Path):
    labels = {
        "shared_vs_strong": "Combined, shared betas",
        "split_vs_strong": "Combined, split betas",
        "add_weak_at_split": "Add weak correction at split betas",
        "change_betas_local": "Change betas, local embedding",
        "change_betas_combined": "Change betas, combined",
        "interaction": "Extra benefit of correction at split betas",
    }
    fig, ax = plt.subplots(figsize=(10.2, 4.7))
    ax.axvline(0, color="#637383", lw=1.1)
    ax.axhline(3.5, color="#cdd7de", lw=1)
    for y, key in enumerate(reversed(labels)):
        (row,) = (r for r in contrasts if r["cohort"] == "fresh" and r["contrast"] == key)
        diffs = np.array([r["gain"] for r in deltas if r["cohort"] == "fresh" and r["contrast"] == key])
        ax.scatter(diffs * 1000, y + np.linspace(-0.15, 0.15, len(diffs)), s=14, alpha=0.46, color="#647990")
        if row["lo"] is not None:
            ax.plot([row["lo"] * 1000, row["hi"] * 1000], [y, y], lw=3.5, color=METHOD_COLORS["ring"])
            ax.scatter(
                row["mean_gain"] * 1000, y, marker="D", s=50, color=METHOD_COLORS["ring"], edgecolor="#732639", zorder=4
            )
    ax.set_yticks(range(len(labels)), list(reversed(list(labels.values()))))
    for tick in ax.get_yticklabels()[-2:]:
        tick.set_fontweight("bold")
    ax.set_ylim(-0.55, len(labels) - 0.45)
    ax.set_xlabel("Paired loss reduction  (10⁻³ nats/token)     •     Positive favors the change", labelpad=10)
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#aab4bf", lw=0.5, alpha=0.35)
    fig.tight_layout(pad=1)
    figures.mkdir(exist_ok=True, parents=True)
    save_figure(fig, figures / "paired-gains.svg")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--root", type=Path)
    args = cli.parse_args()
    data = args.report / "data"
    data.mkdir(exist_ok=True, parents=True)
    if args.root:
        records = audit(args.root.resolve(), data)
    else:
        with (data / "trials.csv").open() as stream:
            records = list(csv.DictReader(stream))
    contrasts, deltas = analyze(records, data)
    plot(contrasts, deltas, args.report / "figures")
