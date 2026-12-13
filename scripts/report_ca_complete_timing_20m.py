"""Audit and summarize the complete-graph 20M moment ablation and its paired controls."""

import argparse
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import read, write
from ca_complete_timing_20m import design, rows_for
from ca_message4_20m import ACCOUNT
from ca_oracle_study import file_hash
from ca_ring_timing_20m import CONTROL_SEEDS, PREVIOUS, SEEDS
from report_ca_adamw import csv_file, save_figure
from report_ca_momentum_tuning import accounting, stats
from report_ca_ring_timing_20m import comparisons as main_comparisons
from report_ca_ring_timing_20m import holm, verify_assignments
from report_style import METHOD_COLORS


def audit(root: Path, data: Path):
    manifest = root / "manifests/timing.json"
    assert read(manifest) == rows_for(root, "timing")
    assignments = []
    groups = {}
    for group, m, v, row, origin in design(root):
        bits = 32 if group == "fp32" else 4
        alpha = (1 / 16 if group == "weak-m" else 0.5) if m != "off" else 0
        eta = (0.25 if group in ("quarter", "conserving") else 1) if v != "off" else 0
        assignments.append((m, v, bits, row, origin, alpha, eta))
        groups[row["id"]] = group, alpha
    records, sources = verify_assignments(root, assignments)
    assert len(records) == len(groups) == 416
    assert sum(r["origin"] == "new" for r in records) == 384
    for r in records:
        r["group"], r["first_weight"] = groups[r["trial"]]
        assert r["conserve"] == (r["group"] == "conserving")
        r["failure"] = ""
        if r["status"] == "diverged":
            r["failure"] = read(root / "trials" / r["trial"] / "outcome.json")["reason"]
    csv_file(data / "trials.csv", records)
    accounting(root, records, data, account=ACCOUNT)
    write(
        data / "inputs.json",
        dict(
            training=read(root / "inputs.json"),
            sources=sources,
            manifest_sha256=file_hash(manifest),
            prior_hashes=read(root.parents[1] / "ca-adamw" / PREVIOUS / "data/sha256.json"),
        ),
    )
    return records


def comparisons():
    for family, base, method in main_comparisons():
        yield family, ("main", *base), ("main", *method)
    awc = ("main", "off", "off")
    previous = ("quarter", "off", "current")
    for base in (awc, ("main", "off", "current"), ("main", "before", "current")):
        yield "complete-settings", base, previous
    for m, v in (("before", "current"), ("off", "before"), ("off", "after")):
        yield "complete-settings", previous, ("quarter", m, v)
    for m in ("before", "after"):
        for base in (awc, ("main", m, "off")):
            yield "complete-settings", base, ("weak-m", m, "off")
    for m in ("off", "after"):
        for base in (("quarter", m, "after"), awc, previous):
            yield "conservation", base, ("conserving", m, "after")
    for base in (("main", "after", "off"), ("conserving", "off", "after")):
        yield "conservation", base, ("conserving", "after", "after")
    for m in ("off", "after"):
        yield "precision", ("main", m, "after"), ("fp32", m, "after")


def summarize(records: list[dict], data: Path):
    cells = defaultdict(list)
    for row in records:
        cells[row["group"], row["m"], row["v"]].append(row)
    arrays = {}
    means = []
    for (group, m, v), rows in cells.items():
        rows.sort(key=lambda r: r["seed"])
        assert [r["seed"] for r in rows] == list(CONTROL_SEEDS if group == "fp32" else SEEDS)
        finite = [r for r in rows if r["status"] == "complete"]
        losses = [r["loss"] for r in finite]
        values = np.array([r["loss"] for r in rows], dtype=float)
        assert np.isfinite(values).sum() == len(finite)
        arrays[group, m, v] = values
        recipe = {k: rows[0][k] for k in ("bits", "first_weight", "second_weight", "conserve")}
        means.append(
            dict(
                group=group,
                m=m,
                v=v,
                **recipe,
                streams=int(m != "off") + int(v != "off"),
                assigned=len(rows),
                finite=len(finite),
                loss=mean(losses) if losses else None,
                median=median(losses) if losses else None,
                minimum=min(losses, default=None),
                maximum=max(losses, default=None),
                consensus=mean(r["consensus"] for r in finite) if finite else None,
            )
        )
    assert len(cells) == 27
    csv_file(data / "means.csv", means)
    effects, split = paired_effects(arrays, comparisons())
    assert len(effects) == 38
    csv_file(data / "comparisons.csv", effects)
    csv_file(data / "split-seeds.csv", split)

    # Additional comparisons requested by the pattern in the interim results.
    # Treat both references as one exploratory family, with no duplicate pair.
    awc, prior = ("main", "off", "off"), ("quarter", "off", "current")
    contrasts = [
        ("exploratory", base, method)
        for base in (awc, prior)
        for method in arrays
        if method[0] != "fp32" and method != base and method != awc
    ]
    exploratory, extra_split = paired_effects(arrays, contrasts)
    assert len(exploratory) == 47
    csv_file(data / "exploratory.csv", exploratory)
    csv_file(data / "exploratory-splits.csv", extra_split)
    return exploratory


def paired_effects(arrays: dict, contrasts: Iterable[tuple[str, tuple, tuple]]):
    effects = []
    split = []
    for family, base, method in contrasts:
        seeds = CONTROL_SEEDS if family == "precision" else SEEDS
        a, b = arrays[base][: len(seeds)], arrays[method][: len(seeds)]
        keys = dict(
            family=family,
            base_group=base[0],
            base_m=base[1],
            base_v=base[2],
            treatment_group=method[0],
            treatment_m=method[1],
            treatment_v=method[2],
        )
        effects.append(dict(**keys, **stats(a, b)))
        for start in range(0, len(seeds), 8):
            split.append(
                dict(
                    **keys,
                    first_seed=seeds[start],
                    last_seed=seeds[start + 7],
                    **stats(a[start : start + 8], b[start : start + 8]),
                )
            )
    # Keep every planned test in its family. An incomplete contrast cannot
    # count as a rejection and relax the threshold for subsequent tests.
    for r in effects:
        r["finite_pair_p"] = r["p"]
        if r["pairs"] < r["assigned"]:
            r["p"] = 1.0
    for family in {r["family"] for r in effects}:
        holm([r for r in effects if r["family"] == family])
    for r in effects:
        r["supported"] = r["pairs"] == r["assigned"] and r["p_holm"] <= 0.05
    return effects, split


def plot(effects: list[dict], out: Path):
    """Show comparable effects together and give large m-only losses their own scale."""
    by_method = {
        (r["treatment_group"], r["treatment_m"], r["treatment_v"]): r
        for r in effects
        if r["base_m"] == r["base_v"] == "off"
    }
    groups = [
        (
            "Momentum alone, α = ½",
            [
                ("Current", ("main", "current", "off")),
                ("Before", ("main", "before", "off")),
                ("After", ("main", "after", "off")),
            ],
        ),
        (
            "Temporary v, η = 1",
            [
                ("v only", ("main", "off", "current")),
                ("m Current", ("main", "current", "current")),
                ("m Before", ("main", "before", "current")),
                ("m After", ("main", "after", "current")),
            ],
        ),
        (
            "Quarter strength, η = ¼",
            [
                ("v Current", ("quarter", "off", "current")),
                ("+ m Before", ("quarter", "before", "current")),
                ("v After*", ("conserving", "off", "after")),
                ("Both After*", ("conserving", "after", "after")),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.1), layout="constrained")
    axes[2].sharex(axes[1])
    for ax, (title, items) in zip(axes, groups, strict=True):
        ax.axvline(0, color="0.5", lw=1)
        for i, (_, key) in enumerate(items):
            r = by_method[key]
            if r["pairs"] != r["assigned"]:
                ax.text(
                    0.03,
                    i,
                    f"{r['pairs']}/{r['assigned']} finite pairs",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                )
                continue
            gain = r["mean_gain"]
            ax.errorbar(
                gain,
                i,
                xerr=[[gain - r["lo"]], [r["hi"] - gain]],
                fmt="o",
                capsize=4,
                color=METHOD_COLORS["cmp"],
            )
        ax.set_yticks(range(len(items)), [label for label, _ in items])
        ax.set_ylim(len(items) - 0.5, -0.5)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.locator_params(axis="x", nbins=4)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.supxlabel("AWC loss minus correction loss (nats/token), paired 95% intervals", fontsize=10)
    path = out / "figures/gains.svg"
    path.parent.mkdir(exist_ok=True)
    save_figure(fig, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    data = args.report.resolve() / "data"
    data.mkdir(parents=True, exist_ok=True)
    records = audit(args.root.resolve(), data)
    exploratory = summarize(records, data)
    plot(exploratory, args.report)
    print("Verified", len(records), "assignments, 38 planned and", len(exploratory), "exploratory contrasts")
