"""Audit closed-loop C4 outcomes, compute paired effects, and render equal-token figures."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import ACCOUNT, CELLS, candidate, read, result, write
from ca_oracle_study import ARMS, STAGES, file_hash, rows_for, seeds, selected
from report_ca_adamw import csv_file, save_figure, slurm_audit, verify_endpoint
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER
from scipy.stats import t as student

from decentralized_llm.algorithms.ca_oracles import METRICS, PHASES
from decentralized_llm.runtime import source_digest

LABEL = {
    "sync": "Synchronous AdamW",
    "awc": "Tuned AWC",
    "off": "Correction off",
    "estimated": "Estimated CA",
    "pooled_lag": "Lagged pooled",
    "pooled": "Current pooled",
    "worker": "Worker bounded",
    "unrestricted": "Worker unrestricted",
    "projection": "Teacher projection",
}
PARAMETERS = {8192: 5262528, 32000: 9833664}
STEPS = {8192: 1606, 32000: 3001}
TOPOS = [t for t in METHOD_ORDER if t in {"cmp", "ring"}]


def read_diagnostics(path: Path, vocab: int, *, ca_feasible: bool = True):
    doc = read(path)
    assert tuple(doc["metrics"]) == METRICS and tuple(doc["phases"]) == PHASES
    assert doc["steps"] == STEPS[vocab]
    data = np.asarray(doc["sums"], dtype=np.float64)
    assert np.isfinite(data).all() and (data >= 0).all()
    assert data.shape == (len(PHASES), len(doc["layers"]), len(METRICS))
    assert doc["layers"] == ["embedding", *(f"blocks.{i}" for i in range(8)), "norm"]
    counts = data[:, :, 4].sum(axis=1)
    np.testing.assert_array_equal(counts, np.diff([0, *doc["phase_ends"]]) * PARAMETERS[vocab])
    assert (data[:, :, 3] <= data[:, :, 4]).all()
    if ca_feasible:
        assert (data[:, :, 1] <= data[:, :, 0] * (1 + 1e-5) + 1e-6).all(), "projection exceeds feasible CA error"
    return data, doc["layers"]


def audit(root: Path, out: Path, stages: list[str]):
    inputs = read(root / "inputs.json")
    expected = {(b["vocab"], b["topology"]): b for b in inputs["baselines"]}
    src = inputs["source_commit"]
    digest = source_digest(root / "source" / src / "src/decentralized_llm")
    manifests = {s: read(root / "manifests" / f"{s}.json") for s in stages}
    membership = defaultdict(list)
    unique = {}
    for stage, rows in manifests.items():
        assert rows == rows_for(root, stage), f"{stage} manifest disagrees with selection protocol"
        for row in rows:
            membership[row["id"]].append(stage)
            unique[row["id"]] = row
    records = []
    for row in unique.values():
        o = result(root, row)
        assert o and o["status"] in ("complete", "diverged")
        assert o["source"] == src and o["account"] == ACCOUNT
        assert verify_endpoint(root, row, o, expected[row["vocab"], row["topology"]]) == digest
        trial = root / "trials" / row["id"]
        path = trial / o["attempt"]
        if row["values"].get("ca_oracle") == "projection" and o["status"] == "complete":
            read_diagnostics(path / "oracle-diagnostics.json", row["vocab"])
        if row["values"].get("ca_oracle") == "sync" and o["status"] == "complete":
            epochs = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
            assert [e["epoch"] for e in epochs] == list(range(1, 41))
            assert all(e["consensus_error"] == 0 for e in epochs)
        files = [
            trial / "outcome.json",
            path / "config.yaml",
            path / "events.jsonl",
            path / "metrics.jsonl",
            path / "result.json",
            path / "oracle-diagnostics.json",
        ]
        records.append(
            dict(
                trial=row["id"],
                vocab=row["vocab"],
                topology=row["topology"],
                seed=row["seed"],
                mode=row["values"].get("ca_oracle", row["values"]["name"]),
                stages=",".join(membership[row["id"]]),
                values=json.dumps(row["values"], sort_keys=True),
                source=src,
                source_sha256=digest,
                account=o["account"],
                job=o["job"],
                task=o["task"],
                attempt=o["attempt"],
                status=o["status"],
                loss=o.get("loss"),
                **{p.name + "_sha256": file_hash(p) if p.is_file() else "" for p in files},
            )
        )
    csv_file(out / "trial-ledger.csv", records)
    for path, want in read(root / "oracle-inputs.json")["sources"].items():
        assert file_hash(root.parents[1] / path) == want
    write(
        out / "inputs.json",
        dict(
            training=inputs,
            oracle=read(root / "oracle-inputs.json"),
            stages={s: len(r) for s, r in manifests.items()},
            manifest_sha256={s: file_hash(root / "manifests" / f"{s}.json") for s in manifests},
            distinct_trials=len(unique),
        ),
    )
    return manifests


def effect(comparator: np.ndarray, candidate_losses: np.ndarray, primary: bool, *, family_size: int = 8):
    mask = np.isfinite(comparator) & np.isfinite(candidate_losses)
    d = (comparator - candidate_losses)[mask]
    n = len(d)
    row: dict[str, int | float | None] = dict(
        pairs=n,
        scheduled=len(mask),
        wins=int((d > 0).sum()),
        mean_gain=None,
        lo=None,
        hi=None,
        simultaneous_lo=None,
        simultaneous_hi=None,
        ppl_gain_pct=None,
    )
    if n == 0:
        return row
    mean = float(d.mean())
    row.update(mean_gain=mean, ppl_gain_pct=float(-100 * np.expm1(-mean)))
    if n > 1:
        se = float(d.std(ddof=1) / np.sqrt(n))
        half = se * float(student.ppf(0.975, n - 1))
        row.update(lo=mean - half, hi=mean + half)
        if primary:
            half = se * float(student.ppf(1 - 0.05 / (2 * family_size), n - 1))
            row.update(simultaneous_lo=mean - half, simultaneous_hi=mean + half)
    return row


def diag_fields(sums: np.ndarray):
    ca, proj, teacher, outside, count, dis = sums
    assert min(ca, teacher, count) > 0
    return dict(
        observations=int(count),
        outside_fraction=outside / count,
        ca_relative_rms=np.sqrt(ca / teacher),
        projection_relative_rms=np.sqrt(proj / teacher),
        sq_error_removed=1 - proj / ca,
        weight_disagreement_rms=np.sqrt(dis / count),
    )


def summarize(root: Path, out: Path, manifests: dict):
    fixed = read(root / "oracle-inputs.json")["recipes"]
    ids = {x["id"] for x in manifests["holdout"]}
    effects, final_losses, settings, per_seed, diagnostics, finalist_rows = [], [], [], [], [], []
    for vocab, topo in CELLS:
        base = fixed[f"{vocab}-{topo}"]
        tuned = dict(base, **{a: selected(root, vocab, topo, a) for a in ARMS})
        for row in manifests["finalists"]:
            if (row["vocab"], row["topology"]) != (vocab, topo):
                continue
            arm = row["values"].get("ca_oracle", "estimated")
            rec = result(root, row)
            assert rec is not None
            finalist_rows.append(
                dict(
                    vocab=vocab,
                    topology=topo,
                    arm=arm,
                    seed=row["seed"],
                    lr=row["values"]["lr"],
                    gamma=row["values"]["ca_gamma"],
                    status=rec["status"],
                    loss=rec.get("loss"),
                    selected=row["values"] == tuned[arm],
                )
            )
        for regimen, recipes in (("fixed", base), ("tuned", tuned)):
            losses = {}
            diag_data = []
            layers = []
            for arm in LABEL:
                config = recipes[arm]
                settings.append(dict(vocab=vocab, topology=topo, regimen=regimen, arm=arm, recipe=config))
                values = []
                for seed in seeds(vocab, topo):
                    row = candidate(vocab, "cmp" if arm == "sync" else topo, config, seed)
                    assert row["id"] in ids
                    rec = result(root, row)
                    assert rec is not None
                    values.append(rec.get("loss", np.nan))
                    per_seed.append(
                        dict(
                            vocab=vocab,
                            topology=topo,
                            regimen=regimen,
                            arm=arm,
                            seed=seed,
                            status=rec["status"],
                            loss=rec.get("loss"),
                            trial=row["id"],
                        )
                    )
                    if arm == "projection" and rec["status"] == "complete":
                        d, layers = read_diagnostics(
                            root / "trials" / row["id"] / rec["attempt"] / "oracle-diagnostics.json", vocab
                        )
                        diag_data.append(d)
                losses[arm] = np.array(values)
                good = losses[arm][np.isfinite(losses[arm])]
                final_losses.append(
                    dict(
                        vocab=vocab,
                        topology=topo,
                        regimen=regimen,
                        arm=arm,
                        completed=len(good),
                        scheduled=len(values),
                        mean_loss=good.mean() if len(good) else None,
                    )
                )
            if diag_data:
                d = np.asarray(diag_data).sum(axis=0)
                for j, phase in enumerate((*PHASES, "all")):
                    s = d[j] if j < len(PHASES) else d.sum(axis=0)
                    for k, layer in enumerate((*layers, "all")):
                        vals = s[k] if k < len(layers) else s.sum(axis=0)
                        diagnostics.append(
                            dict(
                                vocab=vocab,
                                topology=topo,
                                regimen=regimen,
                                phase=phase,
                                layer=layer,
                                seeds=len(diag_data),
                                **diag_fields(vals),
                            )
                        )
            for cmp, arm in itertools.combinations(LABEL, 2):
                primary = regimen == "fixed" and cmp == "estimated" and arm in ("pooled_lag", "projection")
                effects.append(
                    dict(
                        vocab=vocab,
                        topology=topo,
                        regimen=regimen,
                        comparator=cmp,
                        arm=arm,
                        primary=primary,
                        **effect(losses[cmp], losses[arm], primary),
                    )
                )
    assert sum(r["primary"] for r in effects) == 8
    for name, rows in (
        ("paired-seeds", per_seed),
        ("paired-effects", effects),
        ("validation-losses", final_losses),
        ("projection-diagnostics", diagnostics),
        ("finalists", finalist_rows),
    ):
        csv_file(out / f"{name}.csv", rows)
    write(out / "selected-recipes.json", settings)
    return effects, diagnostics


def figures(out: Path, effects: list[dict], diagnostics: list[dict]):
    directory = out / "figures"
    directory.mkdir(exist_ok=True)
    for regimen in ("fixed", "tuned"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), layout="constrained", sharey=True, sharex=True)
        for ax, vocab in zip(axes, (8192, 32000), strict=True):
            for topo, offset in zip(TOPOS, (-0.13, 0.13), strict=True):
                rows = [
                    next(
                        r
                        for r in effects
                        if (r["vocab"], r["topology"], r["regimen"], r["comparator"], r["arm"])
                        == (vocab, topo, regimen, "estimated", a)
                    )
                    for a in ARMS[1:]
                ]
                y = np.arange(len(rows)) + offset
                means = np.array([r["mean_gain"] for r in rows])
                bounds = np.array([[r["lo"], r["hi"]] for r in rows])
                ax.errorbar(
                    means,
                    y,
                    xerr=np.abs(bounds.T - means),
                    fmt="o",
                    capsize=3,
                    color=METHOD_COLORS[topo],
                    label=METHOD_LABELS[topo],
                )
            ax.axvline(0, color="0.35", lw=1)
            ax.grid(axis="x", alpha=0.2)
            ax.set_title(f"{vocab:,} vocabulary")
            ax.set_xlabel("Loss gain over estimated CA (nats/token)")
            ax.tick_params(left=False)
        axes[0].set_yticks(range(len(ARMS) - 1), [LABEL[a] for a in ARMS[1:]])
        axes[0].invert_yaxis()
        axes[1].legend(frameon=False)
        fig.suptitle("Original CA recipe" if regimen == "fixed" else "Independently selected recipes")
        save_figure(fig, directory / f"{regimen}-effects.svg")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True)
    for ax, vocab in zip(axes, (8192, 32000), strict=True):
        for topo, offset in zip(TOPOS, (-0.16, 0.16), strict=True):
            rows = [
                next(
                    r
                    for r in diagnostics
                    if (r["vocab"], r["topology"], r["regimen"], r["phase"], r["layer"])
                    == (vocab, topo, "fixed", phase, "all")
                )
                for phase in PHASES
            ]
            ax.bar(
                np.arange(3) + offset,
                100 * np.array([r["sq_error_removed"] for r in rows]),
                width=0.3,
                color=METHOD_COLORS[topo],
                label=METHOD_LABELS[topo],
            )
        ax.set_title(f"{vocab:,} vocabulary")
        ax.set_xticks(range(3), ["LR warmup", "Middle decay", "Final tenth"])
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Teacher squared error removed (%)")
    axes[1].legend(frameon=False)
    save_figure(fig, directory / "projection-fit.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--slurm", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    data = args.out / "data"
    data.mkdir(exist_ok=True, parents=True)
    manifests = audit(root, data, ["pilot"] if args.pilot_only else list(STAGES))
    if not args.pilot_only:
        effects, diag = summarize(root, data, manifests)
        figures(args.out, effects, diag)
    if args.slurm:
        slurm_audit(root, data)
        accounting = data / "slurm-jobs.csv"
        with accounting.open() as stream:
            jobs = [{k: v for k, v in r.items() if k != "elapsed_seconds"} for r in csv.DictReader(stream)]
        csv_file(accounting, jobs)
    paths = sorted(
        p
        for p in args.out.rglob("*")
        if p.is_file() and p.suffix in (".csv", ".json", ".svg") and p.name != "sha256.json"
    )
    write(
        data / "sha256.json", {str(p.relative_to(args.out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    )


if __name__ == "__main__":
    main()
