"""Audit selected moment exchange and rebuild the paired analysis from checked artifacts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import yaml
from ca_adamw_study import read, write
from ca_layer_moments_20m import ACCOUNT, BITS, SEEDS, TARGETS, TOPOLOGIES, design, rows_for
from ca_message4_tuning import source_rows
from ca_oracle_study import file_hash
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_momentum_tuning import accounting, stats
from report_ca_ring_timing_20m import holm
from report_ca_sign import fieller
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER

from decentralized_llm.runtime import source_digest

LABEL = {
    "awc": "AWC",
    "norm": "RMSNorm",
    "embedding": "Embedding",
    "embedding_norm": "Embedding + norms",
    "transformer_matrices": "Attention + FFN",
    "all": "Full model",
    "fp32": "FP32",
    "int4_ef": "4-bit + EF",
}
SIZES = {
    # tensor count, unique weights, tensor-local 256-element blocks
    "awc": (0, 0, 0),
    "norm": (17, 5440, 34),
    "embedding": (1, 10240000, 40000),
    "embedding_norm": (18, 10245440, 40034),
    "transformer_matrices": (56, 10158080, 39680),
    "all": (74, 20403520, 79714),
}
MODEL = 20403520 * 4
HISTORY = ("moment-correction-20m", "ring-quarter-20m")
FILE_NAMES = ("config.yaml", "events.jsonl", "metrics.jsonl", "result.json")


def payload(top: str, target: str, bits: int) -> dict:
    """Independent 20M size calculation, checked against each live policy."""
    n, size, blocks = SIZES[target]
    message = size * 4 if bits == 32 else size // 2 + 4 * blocks
    model = (8 if top == "ring" else 14) * MODEL
    moments = (8 if top == "ring" else (14 if bits == 32 else 56)) * message * 2
    return dict(
        targets=target,
        bits=bits,
        scope="pair" if top == "ring" else "global",
        tensors=n,
        parameters=size,
        blocks=blocks,
        streams=2 if bits else 0,
        bytes_per_stream=message,
        model_bytes_sent=model,
        moment_bytes_sent=moments,
        total_bytes_sent=model + moments,
    )


def hashes(trial: Path, path: Path):
    return {
        "receipt_sha256": file_hash(trial / "outcome.json"),
        **{name + "_sha256": file_hash(path / name) if (path / name).is_file() else "" for name in FILE_NAMES},
    }


def validated(root: Path, *, history_only: bool = False):
    inputs = read(root / "inputs.json")
    expected = {b["topology"]: b for b in inputs["baselines"]}
    for b in expected.values():
        for name, signature in b["sha256"].items():
            assert file_hash(root.parents[1] / "r-tuning" / b["study"] / name) == signature
    manifest = root / "manifests/layers.json"
    assert read(manifest) == rows_for(root, "layers")
    new = {r["id"] for r in read(manifest)}
    reports = root.parents[1] / "ca-adamw"
    prior = {r["trial"]: r for name in HISTORY for r in source_rows(reports / name, "trials.csv")}
    sources = {}
    records = []
    common = None
    for target, bits, source, row in design(root):
        top, uid = row["topology"], row["id"]
        assert (uid in new) == (source is None)
        if history_only and not source:
            continue
        folder = root.parent / source if source else root
        if folder.name not in sources:
            info = read(folder / "inputs.json")
            assert info["account"] == ACCOUNT and info["preset"] == "20m"
            commit = info["source_commit"]
            digest = source_digest(folder / "source" / commit / "src/decentralized_llm")
            sources[folder.name] = dict(commit=commit, source_sha256=digest)
        trial = folder / "trials" / uid
        assert read(trial / "trial.json") == row
        rec = read(trial / "outcome.json")
        assert rec["status"] in ("complete", "diverged") and rec["account"] == ACCOUNT
        assert rec["source"] == sources[folder.name]["commit"]
        assert (
            verify_endpoint(folder, row, rec, expected[top], expected_steps=6227)
            == sources[folder.name]["source_sha256"]
        )
        path = trial / rec["attempt"]
        cfg = yaml.safe_load((path / "config.yaml").read_text())
        common_cfg = [cfg[k] for k in ("model", "lr_schedule", "training", "evaluation")]
        if common is None:
            common = common_cfg
        assert common == common_cfg
        assert cfg["runtime"]["amp"] and cfg["distributed"]["mode"] == "decentralized"
        opt = cfg["optimizer"]
        assert opt.get("moment_feedback", False) == bool(bits)
        assert not any(
            opt.get(k)
            for k in (
                "moment_second_feedback",
                "moment_second_after_update",
                "moment_first_after_update",
                "moment_conserve_second",
            )
        )
        assert opt.get("ca_oracle", "none") == "none"
        if target == "awc":
            assert not opt.get("moment_first_weight") and not opt.get("moment_second_weight")
        else:
            assert opt.get("moment_targets", "all") == target
        traffic = payload(top, target, bits)
        sums = hashes(trial, path)
        if source:
            old = prior[uid]
            assert old["status"] == rec["status"] == "complete" and float(old["loss"]) == rec["loss"]
            assert all(old[k] == v for k, v in sums.items())
        else:
            events = (json.loads(line) for line in (path / "events.jsonl").read_text().splitlines())
            policy = next(e["policy"] for e in events if e["event"] == "execution")
            assert policy["moment_exchange"] == traffic, (uid, policy, traffic)
        consensus = None
        if rec["status"] == "complete":
            points = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
            assert [p["epoch"] for p in points] == list(range(1, 41))
            consensus = mean(p["consensus_error"] for p in points)
            assert np.isfinite(rec["loss"])
        records.append(
            dict(
                topology=top,
                target=target,
                bits=bits,
                seed=row["seed"],
                trial=uid,
                status=rec["status"],
                loss=rec.get("loss"),
                consensus=consensus,
                alpha=opt.get("moment_first_weight", 0),
                eta=opt.get("moment_second_weight", 0),
                origin=source or "new",
                attempt=rec["attempt"],
                job=f"{rec['job']}_{rec['task']}",
                source=rec["source"],
                **sums,
            )
        )
    assert len(records) == len({r["trial"] for r in records}) == (80 if history_only else 352)
    if not history_only:
        assert {r["trial"] for r in records if r["origin"] == "new"} == new
    return records, dict(
        training=inputs,
        sources=sources,
        manifest_sha256=file_hash(manifest),
        archived_trials_sha256={k: file_hash(reports / k / "data/trials.csv") for k in HISTORY},
    )


def sync_controls(sync: Path, cache: str):
    report = sync / "ca-adamw/quantized-sync-20m"
    meta = source_rows(report, "inputs.json")
    assert isinstance(meta, dict)
    assert meta["cache"] == cache and meta["account"] == ACCOUNT
    records = []
    for row in source_rows(report, "trials.csv"):
        if row["arm"] not in ("fp32", "int4_ef"):
            continue
        trial = sync / "quantized-sync-20m/trials" / row["trial"]
        path = trial / row["attempt"]
        assert all(row[k] == v for k, v in hashes(trial, path).items())
        rec = read(trial / "outcome.json")
        assert rec["status"] == "complete" and rec["commit"] == meta["commit"] and rec["account"] == ACCOUNT
        assert rec["loss"] == float(row["loss"]) == read(path / "result.json")["validation"]["loss"]
        assert rec["seed"] == int(row["seed"]) and rec["arm"] == row["arm"]
        assert (rec["bits"], rec["feedback"]) == ((32, False) if rec["arm"] == "fp32" else (4, True))
        records.append(
            dict(
                topology="sync",
                target=rec["arm"],
                bits=rec["bits"],
                seed=rec["seed"],
                trial=row["trial"],
                status=rec["status"],
                loss=rec["loss"],
                job=row["job"],
                source=rec["commit"],
                receipt_sha256=row["receipt_sha256"],
            )
        )
    assert len(records) == 32
    return records, file_hash(report / "data/trials.csv")


def audit(root: Path, sync: Path, data: Path):
    records, meta = validated(root)
    controls, sync_digest = sync_controls(sync, meta["training"]["baselines"][0]["cache"])
    accounting(root, records, data, account=ACCOUNT)
    with (data / "slurm-jobs.csv").open() as f:
        jobs = {r["job"]: r for r in csv.DictReader(f)}
    for r in records:
        if r["origin"] == "new":
            job = jobs[r["job"]]
            assert job["state"] == "COMPLETED" and job["exit_code"] == "0:0"
    csv_file(data / "trials.csv", records)
    csv_file(data / "sync.csv", controls)
    write(data / "inputs.json", dict(**meta, sync_trials_sha256=sync_digest))
    return controls + records


def communication(top: str, target: str, bits: int):
    if top == "sync":
        total = 14 * MODEL if bits == 32 else 56 * (MODEL // 8 + 79714 * 4)
        weight = moment = params = 0
        gradient = total
    else:
        info = payload(top, target, bits)
        gradient = 0
        weight, moment, total, params = (
            info[k] for k in ("model_bytes_sent", "moment_bytes_sent", "total_bytes_sent", "parameters")
        )
    return dict(
        shared_moment_parameters=params,
        weight_bytes=weight,
        moment_bytes=moment,
        gradient_bytes=gradient,
        bytes_per_update=total,
        terabytes_per_run=total * 6227 / 1e12,
    )


def contrasts():
    for top in TOPOLOGIES:
        for b in BITS:
            for target in TARGETS:
                family = "primary" if target == "embedding_norm" else "other_vs_awc"
                yield family, top, "awc", 0, target, b
                yield "full_vs_subset", top, target, b, "all", b
            yield "add_norms", top, "embedding", b, "embedding_norm", b
            yield "matched_size", top, "transformer_matrices", b, "embedding_norm", b
        for target in (*TARGETS, "all"):
            yield "precision", top, target, 4, target, 32


def summarize(records: list[dict], data: Path):
    arrays = {}
    means = []
    for top in METHOD_ORDER:
        if top == "sync":
            selections = [("fp32", 32), ("int4_ef", 4)]
        elif top in TOPOLOGIES:
            selections = [("awc", 0)] + [(s, b) for b in BITS for s in (*TARGETS, "all")]
        else:
            continue
        for target, bits in selections:
            rows = sorted(
                (r for r in records if (r["topology"], r["target"], r["bits"]) == (top, target, bits)),
                key=lambda r: r["seed"],
            )
            assert [r["seed"] for r in rows] == list(SEEDS)
            x = np.array([r["loss"] for r in rows], dtype=float)
            arrays[top, target, bits] = x
            finite = x[np.isfinite(x)]
            con = [r["consensus"] for r in rows if r.get("consensus") is not None]
            means.append(
                dict(
                    topology=top,
                    target=target,
                    bits=bits,
                    assigned=len(rows),
                    finite=len(finite),
                    loss=float(finite.mean()) if finite.size else None,
                    median=float(np.median(finite)) if finite.size else None,
                    std=float(finite.std(ddof=1)) if finite.size > 1 else None,
                    consensus=mean(con) if con else None,
                    **communication(top, target, bits),
                )
            )
    assert len(arrays) == 24 and sum(len(x) for x in arrays.values()) == len(records)
    csv_file(data / "means.csv", means)
    effects = []
    splits = []
    for family, top, left, lb, right, rb in contrasts():
        dims = dict(family=family, topology=top, left=left, left_bits=lb, right=right, right_bits=rb)
        a, b = arrays[top, left, lb], arrays[top, right, rb]
        effects.append(dict(**dims, **stats(a, b)))
        for start in (0, 8):
            splits.append(
                dict(
                    **dims,
                    first_seed=SEEDS[start],
                    last_seed=SEEDS[start + 7],
                    **stats(a[start : start + 8], b[start : start + 8]),
                )
            )
    for family, n in (
        ("primary", 4),
        ("other_vs_awc", 12),
        ("add_norms", 4),
        ("matched_size", 4),
        ("full_vs_subset", 16),
        ("precision", 10),
    ):
        group = [r for r in effects if r["family"] == family]
        assert len(group) == n
        for r in group:
            if r["pairs"] != r["assigned"]:
                r["p"] = 1.0
        holm(group)
    for r in effects:
        r["supported"] = r["pairs"] == r["assigned"] and r["p_holm"] <= 0.05
    csv_file(data / "comparisons.csv", effects)
    csv_file(data / "split-seeds.csv", splits)
    recovery = []
    for top in TOPOLOGIES:
        awc = arrays[top, "awc", 0]
        for bits in BITS:
            full = arrays[top, "all", bits]
            ref = stats(awc, full)
            lower = ref["lo"]
            for target in TARGETS:
                x = arrays[top, target, bits]
                ratio = fieller(awc - x, awc - full)
                gain = ratio.pop("sign_gain")
                stable = (
                    ratio["confidence_set"] == "bounded"
                    and ratio["pairs"] == len(SEEDS)
                    and lower is not None
                    and lower > 0
                )
                gap = stats(x, full)
                benefit = stats(awc, x)
                recovery.append(
                    dict(
                        topology=top,
                        target=target,
                        bits=bits,
                        stable=stable,
                        subset_gain=gain,
                        subset_gain_lo=benefit["lo"],
                        subset_gain_hi=benefit["hi"],
                        **ratio,
                        full_gain_lo=ref["lo"],
                        full_gain_hi=ref["hi"],
                        gap=gap["mean_gain"],
                        gap_lo=gap["lo"],
                        gap_hi=gap["hi"],
                    )
                )
    csv_file(data / "recovery.csv", recovery)
    return means, recovery


def plot(means: list[dict], recovery: list[dict], figures: Path):
    figures.mkdir(exist_ok=True, parents=True)
    for relative in (False, True):
        plot_gains(recovery, figures, relative)
    plot_traffic(means, figures)


def plot_gains(recovery: list[dict], figures: Path, relative: bool):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    targets = TARGETS if relative else (*TARGETS, "all")
    fig, axes = plt.subplots(
        1, 2, figsize=(11.6, 4.4 if relative else 5.2), sharey=True, sharex=not relative, layout="constrained"
    )
    for top, ax in zip(TOPOLOGIES, axes, strict=True):
        color = METHOD_COLORS[top]
        ax.axvline(0, color="0.5", lw=1, ls="--")
        if relative:
            ax.axvline(100, color="0.5", lw=1, ls="--")
        for i, key in enumerate(targets):
            for bits, dy in ((4, -0.14), (32, 0.14)):
                # Each selection carries the same matched full-model reference.
                idx = key if key != "all" else TARGETS[0]
                row = next(r for r in recovery if (r["topology"], r["target"], r["bits"]) == (top, idx, bits))
                prefix = "full_gain" if key == "all" else "subset_gain"
                if (relative and not row["stable"]) or (not relative and row[prefix + "_lo"] is None):
                    ax.text(
                        0.5,
                        i + dy,
                        "Uncertain denominator" if relative else "Insufficient pairs",
                        ha="center",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                    )
                    continue
                if relative:
                    m = row["retained_pct"]
                    bounds = [[m - row["lo_pct"]], [row["hi_pct"] - m]]
                else:
                    m = 1000 * row[prefix]
                    bounds = [[m - 1000 * row[prefix + "_lo"]], [1000 * row[prefix + "_hi"] - m]]
                ax.errorbar(
                    m,
                    i + dy,
                    xerr=bounds,
                    fmt="o" if bits == 4 else "s",
                    color=color,
                    markerfacecolor=color if bits == 4 else "white",
                    ms=6,
                    lw=1.5,
                    capsize=3,
                    mew=1.4,
                )
        ax.set_yticks(range(len(targets)), [LABEL[k] for k in targets])
        ax.set_ylim(len(targets) - 0.45, -0.55)
        if relative:
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.locator_params(axis="x", nbins=6)
        ax.tick_params(axis="y", length=0)
        ax.set_title(METHOD_LABELS[top], fontweight="bold", color=color)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.legend(
            handles=[
                Line2D([], [], marker=m, markerfacecolor=f, ls="none", color=color, label=s)
                for m, f, s in (("o", color, "4-bit"), ("s", "white", "FP32"))
            ],
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=2,
        )
    if relative:
        fig.supxlabel(
            "Share of the full-model gain over AWC at the same precision  ·  95% Fieller intervals", fontsize=10
        )
    else:
        fig.supxlabel("Loss reduction from AWC in thousandths of a nat per token  ·  95% paired intervals", fontsize=10)
    save_figure(fig, figures / ("recovery.svg" if relative else "gains.svg"))


def plot_traffic(means: list[dict], figures: Path):
    from matplotlib.lines import Line2D

    colors = METHOD_COLORS
    shapes = {"awc": "X", "norm": "v", "embedding": "o", "embedding_norm": "D", "transformer_matrices": "^", "all": "s"}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.4), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, wspace=0.1, bottom=0.205, top=0.84)
    for bits, ax in zip(BITS, axes, strict=True):
        for row in means:
            top = row["topology"]
            key = row["target"]
            if row["loss"] is None or (top != "sync" and row["bits"] not in (0, bits)):
                continue
            x, y = row["bytes_per_update"] / 1e9, row["loss"]
            color = colors[top]
            marker = shapes[key] if top != "sync" else "*"
            # Outlined symbols keep the nearly coincident embedding and RMSNorm ablations visible.
            hollow = key in ("norm", "embedding_norm")
            ax.scatter(
                x,
                y,
                marker=marker,
                s=165 if hollow else (150 if top == "sync" else 50),
                facecolors="none" if hollow else color,
                edgecolors=color if hollow else "white",
                lw=1.5 if hollow else 0.6,
                zorder=4 if hollow else 3,
            )
            if top == "sync":
                ax.annotate(
                    LABEL[key],
                    (x, y),
                    xytext=(0, -16),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    fontsize=9,
                )
        ax.set_title(("4-bit" if bits == 4 else "FP32") + " moment messages", fontweight="bold", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.11, y=0.16)
        ax.grid(axis="y", color="0.92")
        ax.set_xlabel("GB sent by all eight workers per update")
    axes[0].set_ylabel("Full-validation loss (nats per token)")
    fig.legend(
        handles=[
            Line2D([], [], color=colors[t], lw=3, label=METHOD_LABELS[t])
            for t in METHOD_ORDER
            if t == "sync" or t in TOPOLOGIES
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=m,
                ls="none",
                color="0.3",
                label=LABEL[t],
                markerfacecolor="none" if t in ("norm", "embedding_norm") else "0.3",
            )
            for t, m in shapes.items()
        ],
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=9,
    )
    save_figure(fig, figures / "traffic.svg")


def replay(report: Path):
    records = []
    for f in ("sync.csv", "trials.csv"):
        for r in source_rows(report, f):
            r["seed"], r["bits"] = int(r["seed"]), int(r["bits"])
            for k in ("loss", "consensus"):
                r[k] = float(r[k]) if r.get(k) else None
            records.append(r)
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--campaign", type=Path)
    source.add_argument("--replay", type=Path, help="report with frozen, checksummed seed tables")
    cli.add_argument("--sync-runs", type=Path, help="runs directory in the quantized sync worktree")
    args = cli.parse_args()
    data = args.output / "data"
    data.mkdir(exist_ok=True, parents=True)
    if args.replay:
        records = replay(args.replay)
    else:
        if not args.sync_runs:
            cli.error("--campaign requires --sync-runs")
        records = audit(args.campaign.resolve(), args.sync_runs.resolve(), data)
    means, recovery = summarize(records, data)
    plot(means, recovery, args.output / "figures")
    print("Verified", len(records), "assignments,", len(means), "means and", len(recovery), "recovery estimates")
