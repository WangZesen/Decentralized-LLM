"""Rebuild paired 20M precision and oracle comparisons from full-budget endpoints."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import candidate, read, write
from ca_message4_20m import ACCOUNT
from ca_message4_tuning import source_rows
from ca_momentum_tuning import KEYS
from ca_oracle_study import file_hash
from ca_precision_oracles_20m import PRIOR, SCOPES, SEEDS, rows_for
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_momentum import diagnostics
from report_ca_momentum_tuning import accounting, stats
from report_style import METHOD_COLORS, METHOD_ORDER

from decentralized_llm.algorithms.momentum_vote import METRICS
from decentralized_llm.runtime import source_digest

PARAMETERS, STEPS = 20_403_520, 6_227
ORACLES = ("teacher-sign", "teacher-projection")
PRECISIONS = ("8bit", "fp32")
TOPOLOGIES = [t for t in METHOD_ORDER if t in ("cmp", "ring")]
LABEL = {
    "cmp": "Complete",
    "ring": "Ring",
    "global": "all eight",
    "pair": "current pair",
    "teacher-sign": "Teacher sign",
    "teacher-projection": "Teacher projection",
}
DIAGNOSTICS = {
    "momentum_vote": "momentum-diagnostics.json",
    "teacher_sign": "sign-diagnostics.json",
    "projection": "oracle-diagnostics.json",
}


def assemble(root, report):
    relative = root.parent / PRIOR
    prior = report.parent / PRIOR
    old_ledger = {r["trial"]: r for r in source_rows(prior, "trials.csv")}
    trial_by_arm = {}
    archived = {}
    for pair in source_rows(prior, "paired-seeds.csv"):
        for field, role in (("tuned", "awc-tuned"), ("matched", "awc-matched"), ("vote", pair["scope"] + "-4bit")):
            uid = pair[field + "_trial"]
            key = pair["topology"], role, int(pair["seed"])
            assert trial_by_arm.setdefault(key, uid) == uid
            if uid not in archived:
                archived[uid] = read(relative / "trials" / uid / "trial.json")
            assert float(pair[field]) == float(old_ledger[uid]["loss"])
    current = read(root / "manifests/confirmation.json")
    assert current == rows_for(root, "confirmation")
    for topo, arms in read(root / "design.json").items():
        for arm, recipe in arms.items():
            for seed in SEEDS:
                trial_by_arm[topo, arm, seed] = candidate(32000, topo, recipe, seed)["id"]
    inputs = read(root / "inputs.json")
    assert inputs == source_rows(prior, "inputs.json")["training"]
    digest = source_digest(root / "source" / inputs["source_commit"] / "src/decentralized_llm")
    expected = {b["topology"]: b for b in inputs["baselines"]}
    by_id = {uid: key for key, uid in trial_by_arm.items()}
    assert len(trial_by_arm) == len(by_id) == len(archived) + len(current) == 272
    ledger = []
    for is_new, rows, camp in [(False, archived.values(), relative), (True, current, root)]:
        for row in rows:
            uid = row["id"]
            topo, arm, seed = by_id[uid]
            assert row["topology"] == topo and row["seed"] == seed
            trial = camp / "trials" / uid
            assert read(trial / "trial.json") == row
            rec = read(trial / "outcome.json")
            path = trial / rec["attempt"]
            assert rec["account"] == ACCOUNT and rec["source"] == inputs["source_commit"]
            assert rec["status"] in ("complete", "diverged")
            assert verify_endpoint(camp, row, rec, expected[topo], expected_steps=STEPS) == digest
            events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
            cfg = next(e["config"] for e in events if e["event"] == "session_start")
            assert tuple(cfg["model"][k] for k in ("layers", "width", "heads", "ffn_width")) == (8, 320, 5, 896)
            ok = rec["status"] == "complete"
            rates = dict(
                fp32_agreement=None,
                teacher_agreement=None,
                fp32_teacher_agreement=None,
                teacher_weighted_agreement=None,
                tie_rate=None,
            )
            diag_name = DIAGNOSTICS.get(row["values"].get("ca_oracle"))
            diag_sha = None
            if ok and diag_name:
                p = path / diag_name
                diag_sha = file_hash(p)
                if diag_name == "momentum-diagnostics.json":
                    values, blocks = diagnostics(p, row, steps=STEPS, parameters=PARAMETERS)
                    assert blocks == 79714
                    d = dict(zip(METRICS, values.sum(axis=(0, 1)), strict=True))
                    rates.update(
                        fp32_agreement=d["fp32_agree"] / d["votes"],
                        teacher_agreement=d["teacher_correct"] / d["teacher_nonzero"],
                        fp32_teacher_agreement=d["fp32_teacher_correct"] / d["teacher_nonzero"],
                        teacher_weighted_agreement=d["correct_abs"] / d["teacher_abs"],
                        tie_rate=d["ties"] / d["votes"],
                    )
                else:
                    diag = read(p)
                    sums = np.array(diag["sums"])
                    assert diag["steps"] == STEPS and np.isfinite(sums).all() and (sums >= 0).all()
            error = None
            if ok:
                ms = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
                assert [m["epoch"] for m in ms] == list(range(1, 41))
                error = mean(m["consensus_error"] for m in ms)
            hashes = {"receipt_sha256": file_hash(trial / "outcome.json")}
            for name in ("config.yaml", "events.jsonl", "metrics.jsonl", "result.json"):
                hashes[name + "_sha256"] = file_hash(path / name) if (path / name).is_file() else ""
            if not is_new:
                old = old_ledger[uid]
                assert all(old[k] == v for k, v in hashes.items()) and rec["loss"] == float(old["loss"])
            ledger.append(
                dict(
                    topology=topo,
                    arm=arm,
                    seed=seed,
                    trial=uid,
                    status=rec["status"],
                    loss=rec.get("loss"),
                    consensus=error,
                    **rates,
                    **{k: cfg["optimizer"][k] for k in KEYS},
                    origin="new" if is_new else "archived",
                    job=f"{rec['job']}_{rec['task']}",
                    attempt=rec["attempt"],
                    source=rec["source"],
                    diagnostics_sha256=diag_sha,
                    **hashes,
                )
            )
    data = report / "data"
    csv_file(data / "trials.csv", ledger)
    accounting(root, ledger, data, account=ACCOUNT)
    write(
        data / "inputs.json",
        dict(
            training=inputs,
            design=read(root / "design.json"),
            source_sha256=digest,
            manifest_sha256=file_hash(root / "manifests/confirmation.json"),
            baseline_hashes=read(prior / "data/sha256.json"),
        ),
    )
    return ledger


def contrasts():
    for t, s in SCOPES:
        for p in PRECISIONS:
            yield "precision", t, s + "-4bit", s + "-" + p
            yield "precision-vs-tuned", t, "awc-tuned", s + "-" + p
        yield "teacher-headroom", t, s + "-fp32", "teacher-sign"
    for t in TOPOLOGIES:
        for arm in ORACLES:
            yield "teacher-vs-matched", t, "awc-matched", arm
            yield "teacher-vs-tuned", t, "awc-tuned", arm
        yield "teacher-headroom", t, "teacher-sign", "teacher-projection"


def summarize(ledger, report):
    groups = defaultdict(list)
    for r in ledger:
        groups[r["topology"], r["arm"]].append(r)
    for g in groups.values():
        g.sort(key=lambda r: r["seed"])
        assert [r["seed"] for r in g] == list(SEEDS)
    effects = []
    for family, t, base, method in contrasts():
        a, b = groups[t, base], groups[t, method]
        if base != "awc-tuned":
            assert all(all(x[k] == y[k] for k in KEYS) for x, y in zip(a, b, strict=True))
        test = stats(np.array([r["loss"] for r in a], dtype=float), np.array([r["loss"] for r in b], dtype=float))
        effects.append(dict(family=family, topology=t, baseline=base, method=method, **test))
    for f in {r["family"] for r in effects}:
        family = sorted((r for r in effects if r["family"] == f), key=lambda r: r["p"])
        adjusted = 0.0
        for i, r in enumerate(family):
            adjusted = max(adjusted, min(1.0, (len(family) - i) * r["p"]))
            r.update(
                p_holm=adjusted, supported=bool(r["pairs"] == 16 and (r["mean_gain"] or 0) > 0 and adjusted <= 0.05)
            )
    csv_file(report / "data/comparisons.csv", effects)
    summaries = []
    for (t, a), group in groups.items():
        finite = [r for r in group if r["status"] == "complete"]
        r = dict(topology=t, arm=a, assigned=len(group), finite=len(finite))
        for key in (
            "loss",
            "consensus",
            "fp32_agreement",
            "teacher_agreement",
            "fp32_teacher_agreement",
            "teacher_weighted_agreement",
            "tie_rate",
        ):
            vals = [x[key] for x in finite if x[key] is not None]
            r[key] = mean(vals) if vals else None
        summaries.append(r)
    csv_file(report / "data/means.csv", summaries)
    return summaries, effects


def figure(report, effects):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, f, title in zip(
        axes,
        ("precision", "teacher-vs-matched"),
        ("Higher precision versus 4-bit", "Teacher versus recipe-matched AWC"),
        strict=True,
    ):
        tests = [r for r in effects if r["family"] == f]
        labels = []
        for i, r in enumerate(tests):
            t = r["topology"]
            method = r["method"]
            if f == "precision":
                scope, prec = method.split("-")
                labels.append(f"{LABEL[t]}, {LABEL[scope]} · {prec.upper().replace('8BIT', '8-bit')}")
            else:
                labels.append(f"{LABEL[t]} · {LABEL[method].lower()}")
            if r["lo"] is not None:
                ax.plot([r["lo"], r["hi"]], [i, i], lw=2, color=METHOD_COLORS[t])
                ax.scatter(r["mean_gain"], i, color=METHOD_COLORS[t], s=22)
        ax.axvline(0, color="0.5", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.22)
        ax.set_xlabel("Paired loss gain (nats/token)")
    save_figure(fig, report / "figures/paired-gains.svg")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    root = args.campaign.resolve()
    report = args.report.resolve()
    for folder in ("data", "figures"):
        (report / folder).mkdir(exist_ok=True, parents=True)
    records = assemble(root, report)
    means, effects = summarize(records, report)
    figure(report, effects)
