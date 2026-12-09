"""Audit matched C4 shrinkage runs and report equal-token effects and active-update diagnostics."""

import argparse
import csv
import itertools
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import ACCOUNT, CELLS, candidate, read, result, write
from ca_oracle_study import file_hash, seeds
from ca_shrinkage_study import ANCHORS, FLOORS, METHODS, STAGES, rank_arm, rows_for, with_floor
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_oracles import PARAMETERS, STEPS, effect, read_diagnostics
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER

from decentralized_llm.algorithms.ca_oracles import PHASES, SHRINK_METRICS
from decentralized_llm.runtime import source_digest

LABEL = {
    "projection": "Teacher projection",
    "worker": "Worker denominator",
    "one": "1",
    "reciprocal": "1/A",
    "zero": "0",
}
REGIMES = (*ANCHORS, "tuned")
TOPOS = [t for t in METHOD_ORDER if t in {"cmp", "ring"}]


def selections(root: Path):
    frozen = read(root / "shrink-inputs.json")["anchors"]
    return [
        dict(
            vocab=v,
            topology=t,
            method=m,
            floor=f,
            regimen=g,
            recipe=rank_arm(root, "finalists", v, t, m, f)[0]
            if g == "tuned"
            else with_floor(frozen[f"{v}-{t}"][g], m, f),
        )
        for (v, t), m, f, g in itertools.product(CELLS, METHODS, FLOORS, REGIMES)
    ]


def shrink_stats(path: Path, row: dict):
    doc = read(path)
    assert (
        doc["steps"] == STEPS[row["vocab"]]
        and tuple(doc["metrics"]) == SHRINK_METRICS
        and tuple(doc["phases"]) == PHASES
    )
    layers = ["embedding", *(f"blocks.{i}" for i in range(8)), "norm"]
    a = np.asarray(doc["sums"], dtype=float)
    assert doc["layers"] == layers and a.shape == (3, len(layers), len(SHRINK_METRICS))
    assert np.isfinite(a).all() and (a >= 0).all()
    nonzero, shrunk, zero, mag, removed, control, applied = a.transpose(2, 0, 1)
    assert (zero <= shrunk).all() and (shrunk <= nonzero).all() and (removed <= mag * (1 + 1e-6)).all()
    assert nonzero.sum() > 0 and nonzero.sum() <= 8 * doc["steps"] * PARAMETERS[row["vocab"]]
    np.testing.assert_array_equal(a[:, :, :3], np.floor(a[:, :, :3]))
    assert (applied <= control * (1 + 1e-5) + 1e-6).all()
    if row["values"]["ca_oracle"] == "worker":
        assert not control.any() and not applied.any()
    if row["values"]["ca_oracle_floor"] == "reciprocal":
        assert not zero.any()
    return a


def audit(root: Path, out: Path):
    prior = root.parents[1] / "ca-oracles/campaign"
    history = root.parents[1] / "ca-adamw/oracles/data"
    locked = read(root / "shrink-inputs.json")
    for f, h in locked["historical_sha256"].items():
        assert file_hash(history / f) == h
    with (history / "trial-ledger.csv").open() as stream:
        old = {r["trial"]: r for r in csv.DictReader(stream)}
    inputs = read(root / "inputs.json")
    expected = {(x["vocab"], x["topology"]): x for x in inputs["baselines"]}
    commits = {root: inputs["source_commit"], prior: locked["historical_commit"]}
    digests = {p: source_digest(p / "source" / c / "src/decentralized_llm") for p, c in commits.items()}
    stages = defaultdict(list)
    unique = {}
    stage_counts = {}
    for s in STAGES:
        rows = read(root / "manifests" / f"{s}.json")
        assert rows == rows_for(root, s)
        stage_counts[s] = len(rows)
        for row in rows:
            stages[row["id"]].append(s)
            unique[row["id"]] = row
    records = []
    for trial, row in unique.items():
        dest = root / "trials" / trial
        src = prior if dest.is_symlink() else root
        receipt = result(root, row)
        assert receipt and receipt["account"] == ACCOUNT and receipt["source"] == commits[src]
        assert receipt["status"] in ("complete", "diverged") and read(dest / "trial.json") == row
        digest = verify_endpoint(root, row, receipt, expected[row["vocab"], row["topology"]])
        assert digest == digests[src]
        path = dest / receipt["attempt"]
        if receipt["status"] == "complete":
            if row["values"]["ca_oracle"] == "projection":
                read_diagnostics(path / "oracle-diagnostics.json", row["vocab"])
            if row["values"].get("ca_oracle_floor", "one") != "one":
                shrink_stats(path / "shrinkage.json", row)
        files = [
            dest / "outcome.json",
            path / "result.json",
            path / "config.yaml",
            path / "events.jsonl",
            path / "metrics.jsonl",
            path / "shrinkage.json",
            path / "oracle-diagnostics.json",
        ]
        hashes = {p.name + "_sha256": file_hash(p) if p.is_file() else "" for p in files}
        if src == prior:
            assert dest.resolve() == prior / "trials" / trial and trial in old
            assert all(old[trial][k] == h for k, h in hashes.items() if k in old[trial])
        records.append(
            dict(
                trial=trial,
                stages=",".join(stages[trial]),
                vocab=row["vocab"],
                topology=row["topology"],
                seed=row["seed"],
                method=row["values"]["ca_oracle"],
                floor=row["values"].get("ca_oracle_floor", "one"),
                recipe=json.dumps(row["values"], sort_keys=True),
                origin="historical" if src == prior else "new",
                source=commits[src],
                source_sha256=digest,
                account=ACCOUNT,
                job=receipt["job"],
                task=receipt["task"],
                attempt=receipt["attempt"],
                status=receipt["status"],
                loss=receipt.get("loss"),
                **hashes,
            )
        )
    csv_file(out / "trial-ledger.csv", records)
    write(
        out / "inputs.json",
        dict(
            training=inputs,
            controls=locked,
            stage_counts=stage_counts,
            manifests={s: file_hash(root / "manifests" / f"{s}.json") for s in STAGES},
            unique_trials=len(records),
        ),
    )
    return records


def accounting(root: Path, out: Path, records: list[dict]):
    check = set(read(root / "check-jobs.json")["jobs"])
    tasks = {f"{r['job']}_{r['task']}" for r in records}
    for path in (root / "slurm").glob("*.json"):
        receipt = read(path)
        tasks.update(f"{receipt['job']}_{index}" for index in range(receipt["tasks"]))
    ids = check | {task.partition("_")[0] for task in tasks}
    cmd = ["sacct", "-nXP", "-j", ",".join(sorted(ids)), "-o", "JobID%55,Account%55,State%30,AllocTRES%180,ExitCode"]
    jobs = []
    for line in subprocess.check_output(cmd, text=True).splitlines():
        job, acct, state, resources, code = line.split("|")
        if job in check | tasks:
            assert acct == ACCOUNT and "gres/gpu=1" in resources
            jobs.append(dict(job=job, account=acct, state=state, resources=resources, exit_code=code))
    assert {j["job"] for j in jobs} == tasks | check
    csv_file(out / "slurm-jobs.csv", jobs)


def compare_to_baselines(root: Path, out: Path, losses: dict):
    history = root.parents[1] / "ca-adamw/oracles/data"
    endpoints = history / "paired-seeds.csv"
    assert file_hash(endpoints) == read(history / "sha256.json")["data/paired-seeds.csv"]
    with endpoints.open() as stream:
        controls = {
            (int(r["vocab"]), r["topology"], r["arm"], int(r["seed"])): float(r["loss"])
            for r in csv.DictReader(stream)
            if r["regimen"] == "tuned" and r["arm"] in ("sync", "estimated") and r["status"] == "complete"
        }
    rows = []
    for (v, t), base, floor in itertools.product(CELLS, ("sync", "estimated"), FLOORS[1:]):
        baseline = np.array([controls[v, t, base, s] for s in seeds(v, t)])
        rows.append(
            dict(
                vocab=v,
                topology=t,
                comparator=base,
                method="projection",
                floor=floor,
                regimen="tuned",
                **effect(baseline, losses[v, t, "projection", floor, "tuned"], False),
            )
        )
    csv_file(out / "baseline-context.csv", rows)


def summarize(root: Path, out: Path, recipes: list[dict]):
    losses = {}
    diag = []
    means = []
    observations = []
    layers = ["embedding", *(f"blocks.{i}" for i in range(8)), "norm"]
    ids = {r["id"] for r in read(root / "manifests/holdout.json")}
    for recipe in recipes:
        dims = {k: v for k, v in recipe.items() if k != "recipe"}
        vocab, topo, method, floor, regimen = (dims[k] for k in ("vocab", "topology", "method", "floor", "regimen"))
        values = []
        samples = []
        for seed in seeds(vocab, topo):
            row = candidate(vocab, topo, recipe["recipe"], seed)
            receipt = result(root, row)
            assert receipt and row["id"] in ids
            observations.append(
                dict(**dims, seed=seed, trial=row["id"], status=receipt["status"], loss=receipt.get("loss"))
            )
            values.append(receipt.get("loss", np.nan))
            if floor != "one" and receipt["status"] == "complete":
                path = root / "trials" / row["id"] / receipt["attempt"] / "shrinkage.json"
                samples.append(shrink_stats(path, row))
        a = np.array(values)
        losses[vocab, topo, method, floor, regimen] = a
        good = a[np.isfinite(a)]
        means.append(dict(**dims, completed=len(good), scheduled=len(a), mean_loss=good.mean() if len(good) else None))
        if samples:
            total = np.sum(samples, axis=0)
            for i, phase in enumerate((*PHASES, "all")):
                layer_sums = total[i] if phase != "all" else total.sum(0)
                for j, layer in enumerate((*layers, "all")):
                    s = layer_sums[j] if layer != "all" else layer_sums.sum(0)
                    n, shrunk, zero, mag, removed, control, applied = s
                    diag.append(
                        dict(
                            **dims,
                            phase=phase,
                            layer=layer,
                            seeds=len(samples),
                            **dict(zip(SHRINK_METRICS, s, strict=True)),
                            shrunk_fraction=shrunk / n if n else None,
                            zero_fraction=zero / n if n else None,
                            removed_fraction=removed / mag if mag else None,
                            teacher_error_removed=1 - applied / control if control else None,
                        )
                    )
    effects = []
    for (v, t), m, g, (base, f) in itertools.product(CELLS, METHODS, REGIMES, itertools.combinations(FLOORS, 2)):
        primary = g in ANCHORS and base == "one"
        effects.append(
            dict(
                vocab=v,
                topology=t,
                method=m,
                regimen=g,
                comparator=base,
                floor=f,
                primary=primary,
                **effect(losses[v, t, m, base, g], losses[v, t, m, f, g], primary, family_size=32),
            )
        )
    assert sum(r["primary"] for r in effects) == 32
    for name, rows in [
        ("paired-seeds", observations),
        ("validation-losses", means),
        ("paired-effects", effects),
        ("shrinkage-diagnostics", diag),
    ]:
        csv_file(out / (name + ".csv"), rows)
    compare_to_baselines(root, out, losses)
    return effects, diag


def figures(directory: Path, effects: list[dict], stats: list[dict]):
    directory.mkdir(exist_ok=True)
    for regimen, title in zip(
        REGIMES,
        ("Original CA recipe", "Previously tuned projection recipe", "Independently tuned recipes"),
        strict=True,
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", sharex=True, sharey=True)
        for ax, v in zip(axes, (8192, 32000), strict=True):
            for topo, offset in zip(TOPOS, (-0.12, 0.12), strict=True):
                selections = [
                    next(
                        r
                        for r in effects
                        if (r["vocab"], r["topology"], r["method"], r["regimen"], r["comparator"], r["floor"])
                        == (v, topo, m, regimen, "one", f)
                    )
                    for m, f in itertools.product(METHODS, FLOORS[1:])
                ]
                y = np.arange(4) + offset
                means = np.array([r["mean_gain"] for r in selections], dtype=float)
                lo, hi = ("simultaneous_lo", "simultaneous_hi") if regimen in ANCHORS else ("lo", "hi")
                bounds = np.array([[r[lo], r[hi]] for r in selections], dtype=float)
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
            ax.set_xlabel("Loss gain over floor 1 (nats/token)")
            ax.set_title(f"{v:,} vocabulary")
        axes[0].set_yticks(
            range(4), [f"{LABEL[m]}, floor {LABEL[f]}" for m, f in itertools.product(METHODS, FLOORS[1:])]
        )
        axes[0].invert_yaxis()
        axes[1].legend(frameon=False, loc="best")
        coverage = "simultaneous" if regimen in ANCHORS else "individual"
        fig.suptitle(f"{title} · {coverage} 95% intervals")
        save_figure(fig, directory / f"{regimen}-effects.svg")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
    for ax, v in zip(axes, (8192, 32000), strict=True):
        for topo, offset in zip(TOPOS, (-0.17, 0.17), strict=True):
            rows = [
                next(
                    r
                    for r in stats
                    if (r["vocab"], r["topology"], r["method"], r["floor"], r["regimen"], r["phase"], r["layer"])
                    == (v, topo, m, f, "original", "all", "all")
                )
                for m, f in itertools.product(METHODS, FLOORS[1:])
            ]
            ax.bar(
                np.arange(4) + offset,
                [100 * r["removed_fraction"] for r in rows],
                width=0.33,
                color=METHOD_COLORS[topo],
                label=METHOD_LABELS[topo],
            )
        ax.set_title(f"{v:,} vocabulary")
        ax.set_xticks(range(4), ["Teacher\n1/A", "Teacher\n0", "Worker\n1/A", "Worker\n0"])
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Local direction magnitude removed (%)")
    axes[1].legend(frameon=False)
    save_figure(fig, directory / "removed-magnitude.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    recipes = selections(root)
    locked = data / "selected-recipes.json"
    if locked.exists() and read(locked) != recipes:
        raise ValueError("Selected recipes changed")
    write(locked, recipes)
    if args.freeze_only:
        return
    records = audit(root, data)
    accounting(root, data, records)
    effects, diag = summarize(root, data, recipes)
    figures(args.out / "figures", effects, diag)
    paths = sorted(
        p
        for p in args.out.rglob("*")
        if p.is_file()
        and p.stat().st_size
        and p.suffix in (".csv", ".json", ".py", ".svg", ".txt")
        and p.name != "sha256.json"
    )
    write(data / "sha256.json", {str(p.relative_to(args.out)): file_hash(p) for p in paths})


if __name__ == "__main__":
    main()
