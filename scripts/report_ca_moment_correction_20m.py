"""Audit and summarize the direct moment-correction campaign."""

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
from ca_moment_ablation_20m import SEEDS as ABLATION_SEEDS
from ca_moment_ablation_20m import alternatives
from ca_moment_ablation_20m import rows_for as ablation_rows
from ca_moment_correction_20m import SCOPES, SEEDS, STAGES, ordinary, rows_for
from ca_momentum_tuning import KEYS
from ca_oracle_study import file_hash
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_momentum_tuning import accounting, stats
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER

from decentralized_llm.runtime import source_digest

PARAMS = ("moment_scope", "moment_bits", "moment_first_weight", "moment_second_weight", "moment_feedback")


def audit(root: Path, data: Path):
    inputs = read(root / "inputs.json")
    assert inputs["account"] == ACCOUNT and inputs["preset"] == "20m"
    digest = source_digest(root / "source" / inputs["source_commit"] / "src/decentralized_llm")
    expected = {b["topology"]: b for b in inputs["baselines"]}
    ledger = []
    for stage in (*STAGES, "ablation"):
        rows = read(root / "manifests" / f"{stage}.json")
        assert rows == (ablation_rows if stage == "ablation" else rows_for)(root, stage)
        for row in rows:
            tid = row["id"]
            trial = root / "trials" / tid
            assert read(trial / "trial.json") == row
            rec = read(trial / "outcome.json")
            assert rec["source"] == inputs["source_commit"] and rec["account"] == ACCOUNT
            assert verify_endpoint(root, row, rec, expected[row["topology"]], expected_steps=6227) == digest
            attempt = trial / rec["attempt"]
            consensus = None
            if rec["status"] == "complete":
                epochs = [json.loads(line) for line in (attempt / "metrics.jsonl").read_text().splitlines()]
                assert [e["epoch"] for e in epochs] == list(range(1, 41))
                consensus = mean(e["consensus_error"] for e in epochs)
            recipe = row["values"]
            ledger.append(
                dict(
                    stage=stage,
                    topology=row["topology"],
                    seed=row["seed"],
                    trial=tid,
                    origin="new",
                    job=f"{rec['job']}_{rec['task']}",
                    status=rec["status"],
                    loss=rec.get("loss"),
                    consensus=consensus,
                    **{k: recipe.get(k) for k in (*PARAMS, *KEYS)},
                    attempt=rec["attempt"],
                    source=rec["source"],
                    receipt_sha256=file_hash(trial / "outcome.json"),
                    **{
                        p + "_sha256": file_hash(attempt / p) if (attempt / p).is_file() else ""
                        for p in ("config.yaml", "events.jsonl", "metrics.jsonl", "result.json")
                    },
                )
            )
    assert len({r["trial"] for r in ledger}) == len(ledger)
    csv_file(data / "trials.csv", ledger)
    accounting(root, ledger, data, account=ACCOUNT)
    write(
        data / "inputs.json",
        dict(
            training=inputs,
            source_sha256=digest,
            manifests={stage: file_hash(root / "manifests" / f"{stage}.json") for stage in (*STAGES, "ablation")},
        ),
    )
    return ledger


def report(root: Path, out: Path):
    data = out / "data"
    data.mkdir(exist_ok=True, parents=True)
    records = audit(root, data)
    tuning = defaultdict(list)
    for r in records:
        if r["stage"] in ("screen", "refine"):
            key = tuple(r[k] for k in ("stage", "topology", *PARAMS, *KEYS))
            tuning[key].append(r)
    ranking = []
    for group in tuning.values():
        vals = [r["loss"] for r in group if r["status"] == "complete"]
        ranking.append(
            dict(
                **{k: group[0][k] for k in ("stage", "topology", *PARAMS, *KEYS)},
                assigned=len(group),
                finite=len(vals),
                mean_loss=mean(vals) if vals else None,
                seeds=",".join(str(r["seed"]) for r in sorted(group, key=lambda r: r["seed"])),
            )
        )
    ranking.sort(
        key=lambda r: (
            STAGES.index(r["stage"]),
            METHOD_ORDER.index(r["topology"]),
            r["moment_scope"] or "",
            float("inf") if r["mean_loss"] is None else r["mean_loss"],
        )
    )
    csv_file(data / "tuning.csv", ranking)
    by_id = {r["trial"]: r for r in records}
    previous = out.parent / "oracles/momentum-vote/precision-oracles-20m"
    history = {(r["topology"], r["arm"], int(r["seed"])): r for r in source_rows(previous, "trials.csv")}
    groups, effects, selected, pairs = [], [], [], []
    components = []
    names = {
        ("cmp", "global"): "Complete, all eight",
        ("ring", "global"): "Ring, all eight",
        ("ring", "pair"): "Ring, current pair",
    }
    for topo, scope in SCOPES:
        treatments = [
            r
            for r in read(root / "manifests/confirmation.json")
            if r["values"].get("moment_bits") == 4 and r["topology"] == topo and r["values"]["moment_scope"] == scope
        ]
        assert sorted(r["seed"] for r in treatments) == list(SEEDS)
        configs = {json.dumps(r["values"], sort_keys=True) for r in treatments}
        assert len(configs) == 1
        recipe = json.loads(configs.pop())
        selected.append(dict(topology=topo, **{k: recipe[k] for k in (*PARAMS, *KEYS)}))
        rows = {}
        for seed in SEEDS:

            def current(settings: dict, seed: int = seed, topo: str = topo):
                return by_id[candidate(32000, topo, settings, seed)["id"]]

            rows[seed] = {str(b): current(dict(recipe, moment_bits=b)) for b in (4, 8, 32)}
            rows[seed].update(
                tuned=history[topo, "awc-tuned", seed],
                vote=history[topo, scope + "-4bit", seed],
                projection=history[topo, "teacher-projection", seed],
                teacher_sign=history[topo, "teacher-sign", seed],
            )
            uid = candidate(32000, topo, ordinary(recipe), seed)["id"]
            rows[seed]["matched"] = by_id.get(uid, rows[seed]["tuned"])
            assert rows[seed]["matched"]["trial"] == uid
            for key, r in rows[seed].items():
                pairs.append(
                    dict(
                        topology=topo,
                        scope=scope,
                        arm=key,
                        seed=seed,
                        trial=r["trial"],
                        status=r["status"],
                        loss=r["loss"],
                        consensus=r["consensus"],
                        receipt_sha256=r["receipt_sha256"],
                    )
                )
        arrays = {}
        for key in rows[SEEDS[0]]:
            arm = [rows[s][key] for s in SEEDS]
            arrays[key] = np.array([r["loss"] if r["status"] == "complete" else np.nan for r in arm], dtype=float)
            finite = [r for r in arm if r["status"] == "complete"]
            groups.append(
                dict(
                    topology=topo,
                    scope=scope,
                    arm=key,
                    assigned=len(arm),
                    finite=len(finite),
                    loss=mean(float(r["loss"]) for r in finite) if finite else None,
                    consensus=mean(float(r["consensus"]) for r in finite) if finite else None,
                )
            )
        for label, other in alternatives(recipe):
            ablated = [by_id[candidate(32000, topo, other, seed)["id"]] for seed in ABLATION_SEEDS]
            base = np.array([r["loss"] if r["status"] == "complete" else np.nan for r in ablated], dtype=float)
            intact = np.array([rows[s]["4"]["loss"] for s in ABLATION_SEEDS], dtype=float)
            components.append(dict(topology=topo, scope=scope, alternative=label, **stats(base, intact)))
        for base, method, family in (
            ("tuned", "4", "primary"),
            ("matched", "4", "matched"),
            ("vote", "4", "vs-vote"),
            ("4", "8", "precision"),
            ("4", "32", "precision"),
            ("projection", "4", "vs-projection"),
        ):
            effects.append(
                dict(
                    topology=topo,
                    scope=scope,
                    baseline=base,
                    method=method,
                    family=family,
                    **stats(arrays[base], arrays[method]),
                )
            )
    for fam in {r["family"] for r in effects}:
        ordered = sorted((r for r in effects if r["family"] == fam), key=lambda r: r["p"])
        adjusted = 0.0
        for i, r in enumerate(ordered):
            adjusted = max(adjusted, min(1.0, (len(ordered) - i) * r["p"]))
            r["p_holm"] = adjusted
    for name, rows in (("means", groups), ("comparisons", effects), ("selections", selected), ("paired-seeds", pairs)):
        csv_file(data / (name + ".csv"), rows)
    if components:
        csv_file(data / "component-checks.csv", components)
    # Some component checks also isolate the choice of message peers.
    matched_scopes = []
    for r in read(root / "manifests/confirmation.json"):
        wide = r["values"]
        if (
            r["topology"] != "ring"
            or r["seed"] != 53
            or wide.get("moment_bits") != 4
            or wide["moment_scope"] != "global"
        ):
            continue
        neighbor = dict(wide, moment_scope="pair")
        ids = [[candidate(32000, "ring", settings, s)["id"] for s in ABLATION_SEEDS] for settings in (neighbor, wide)]
        if all(uid in by_id for arm in ids for uid in arm):
            paired = [np.array([by_id[uid]["loss"] for uid in arm], dtype=float) for arm in ids]
            matched_scopes.append(
                dict(**{k: wide[k] for k in (*PARAMS, *KEYS)}, baseline="pair", method="global", **stats(*paired))
            )
    if matched_scopes:
        csv_file(data / "matched-scopes.csv", matched_scopes)

    fig, ax = plt.subplots(figsize=(7, 2.7), layout="constrained")
    ordered = sorted((r for r in effects if r["family"] == "primary"), key=lambda r: METHOD_ORDER.index(r["topology"]))
    for y, r in enumerate(ordered):
        if r["lo"] is not None:
            ax.errorbar(
                r["mean_gain"],
                y,
                xerr=[[r["mean_gain"] - r["lo"]], [r["hi"] - r["mean_gain"]]],
                color=METHOD_COLORS[r["topology"]],
                fmt="o",
                capsize=4,
            )
    ax.set_yticks(range(len(ordered)), [names[(r["topology"], r["scope"])] for r in ordered])
    ax.invert_yaxis()
    ax.axvline(0, color="gray", linewidth=1)
    ax.set_xlabel("Tuned AWC loss minus four-bit correction loss (nats/token)")
    (out / "figures").mkdir(exist_ok=True)
    save_figure(fig, out / "figures/paired-gains.svg")
    print("Verified assignments:", len(records), "Held-out comparisons:", len(effects))
    for r in ordered:
        print(METHOD_LABELS[r["topology"]], r["scope"], r["mean_gain"], r["lo"], r["hi"], r["p_holm"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    report(args.root.resolve(), args.report.resolve())
