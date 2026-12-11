"""Rebuild 32K four-bit message selections and matched-seed comparisons from full validation records."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import ACCOUNT, candidate, read, result, write
from ca_message4_tuning import VOCAB, rows_for, source_rows
from ca_momentum_tuning import KEYS, STAGES, TOPOS, arm_name
from ca_oracle_study import file_hash, seeds
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_momentum_tuning import accounting, stats
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER

from decentralized_llm.runtime import source_digest

COMPARATORS = ("inherited", "awc", "sync")


def audit_trials(root, data):
    inputs = read(root / "inputs.json")
    caches = {b["topology"]: b for b in inputs["baselines"] if b["vocab"] == VOCAB}
    digest = source_digest(root / "source" / inputs["source_commit"] / "src/decentralized_llm")
    manifests, ledger, stages = {}, {}, defaultdict(list)
    for stage in STAGES:
        file = root / "manifests" / f"{stage}.json"
        rows = read(file)
        assert rows == rows_for(root, stage)
        manifests[stage] = file_hash(file)
        for row in rows:
            uid, topo = row["id"], row["topology"]
            stages[uid].append(stage)
            if uid in ledger:
                continue
            assert (
                row["vocab"] == VOCAB
                and row["values"]["ca_vote_source"] == "message"
                and row["values"]["ca_vote_bits"] == 4
            )
            path = root / "trials" / uid
            o = result(root, row)
            assert (
                read(path / "trial.json") == row and o["source"] == inputs["source_commit"] and o["account"] == ACCOUNT
            )
            assert o["status"] in ("complete", "diverged") and verify_endpoint(root, row, o, caches[topo]) == digest
            directory = path / o["attempt"]
            ledger[uid] = dict(
                trial=uid,
                topology=topo,
                arm=arm_name(row),
                seed=row["seed"],
                origin="archived" if path.is_symlink() else "new",
                status=o["status"],
                loss=o.get("loss"),
                job=f"{o['job']}_{o['task']}",
                attempt=o["attempt"],
                **{k: row["values"][k] for k in KEYS},
                receipt_sha256=file_hash(path / "outcome.json"),
                config_sha256=file_hash(directory / "config.yaml"),
                events_sha256=file_hash(directory / "events.jsonl"),
                result_sha256=file_hash(directory / "result.json") if (directory / "result.json").exists() else "",
            )
    for uid, r in ledger.items():
        r["stages"] = ",".join(stages[uid])
    csv_file(data / "trials.csv", list(ledger.values()))
    accounting(root, list(ledger.values()), data)
    write(
        data / "inputs.json",
        dict(training=inputs, source_sha256=digest, stage_sha256=manifests, design=read(root / "design.json")),
    )
    return ledger


def archived_baselines(root):
    reports = root.parents[1] / "ca-adamw/oracles"
    pools = {}
    for folder, campaign in ((reports, "ca-oracles"), (reports / "momentum-vote", "ca-momentum")):
        ledger = {r["trial"]: r for r in source_rows(folder, "trial-ledger.csv")}
        for r in source_rows(folder, "paired-seeds.csv"):
            topo, arm = r["topology"], r["arm"]
            if int(r["vocab"]) != VOCAB:
                continue
            if folder == reports and (r["regimen"] != "tuned" or arm not in ("sync", "awc")):
                continue
            if folder != reports and arm not in ("global-message-4", "pair-message-4", "global-fp32", "pair-fp32"):
                continue
            uid = r["trial"]
            directory = root.parents[1] / campaign / "campaign/trials" / uid
            record = ledger[uid]
            file = directory / record["attempt"] / "result.json"
            assert record["account"] == ACCOUNT and r["status"] == record["status"] == "complete"
            assert (
                file_hash(file) == record["result.json_sha256"]
                and file_hash(directory / "outcome.json") == record["outcome.json_sha256"]
            )
            end = read(file)
            v = end["validation"]
            assert (
                v["split"] == "full"
                and v["validation_complete"]
                and v["tokens"] == 197411295
                and v["loss"] == float(r["loss"])
            )
            assert end["step"] == 3001 and end["cursor"] * 512 == 196673536
            key = topo, arm, int(r["seed"])
            assert key not in pools
            pools[key] = uid, v["loss"]
    return pools


def analyze(root, data, ledger):
    pools = archived_baselines(root)
    pairs, selected, effects = [], [], []
    design = read(root / "design.json")
    for topo, arms in design.items():
        for arm, options in arms.items():
            runs = [r for r in ledger.values() if r["topology"] == topo and r["arm"] == arm]
            hold = {r["seed"]: r for r in runs if "confirmation" in r["stages"].split(",")}
            ids = list(seeds(VOCAB, topo))
            assert set(hold) == set(ids)
            config = {k: hold[ids[0]][k] for k in KEYS}
            assert all(all(r[k] == v for k, v in config.items()) for r in hold.values())
            rows = []
            for s in ids:
                rec = dict(
                    topology=topo,
                    arm=arm,
                    seed=s,
                    trial=hold[s]["trial"],
                    status=hold[s]["status"],
                    selected=hold[s]["loss"],
                )
                for key, name in (
                    ("inherited", arm),
                    ("awc", "awc"),
                    ("sync", "sync"),
                    ("fp32", arm.replace("message-4", "fp32")),
                ):
                    rec[key + "_trial"], rec[key] = pools[topo, name, s]
                rows.append(rec)
            pairs.extend(rows)
            y = np.array([np.nan if r["selected"] is None else r["selected"] for r in rows])
            winner = dict(options["base"], **config)
            selection = dict(
                topology=topo,
                arm=arm,
                **config,
                changed=any(options["base"][k] != v for k, v in config.items()),
                recipes_seed42=sum(r["seed"] == 42 for r in runs),
                finalists=sum(r["seed"] == 43 for r in runs),
                selection_mean=mean(ledger[candidate(VOCAB, topo, winner, s)["id"]]["loss"] for s in (42, 43, 44)),
                assigned=len(y),
                finite=int(np.isfinite(y).sum()),
                selected=float(np.nanmean(y)) if np.isfinite(y).any() else None,
                **{k: mean(r[k] for r in rows) for k in (*COMPARATORS, "fp32")},
            )
            selected.append(selection)
            for key in COMPARATORS:
                effects.append(dict(topology=topo, arm=arm, baseline=key, **stats(np.array([r[key] for r in rows]), y)))
    assert (len(selected), len(pairs), len(effects)) == (3, 48, 9)
    adjusted = 0.0
    for i, rec in enumerate(sorted(effects, key=lambda x: x["p"])):
        adjusted = max(adjusted, min(1.0, (len(effects) - i) * rec["p"]))
        rec.update(
            p_holm=adjusted,
            supported_gain=adjusted <= 0.05 and rec["pairs"] == rec["assigned"] and rec["mean_gain"] > 0,
        )
    for name, rows in (("comparisons", effects), ("selections", selected), ("paired-seeds", pairs)):
        csv_file(data / f"{name}.csv", rows)
    return pairs, effects


def figure(dest, pairs, effects):
    cells = [
        (t, a)
        for t in METHOD_ORDER
        if t in TOPOS
        for a in (("global-message-4", "pair-message-4") if t == "ring" else ("global-message-4",))
    ]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.4, 2.7), layout="constrained")
    for ax, base, title in zip(
        axes, ("inherited", "awc"), ("Gain over inherited 4-bit vote", "Gain over tuned AWC"), strict=True
    ):
        ax.axvline(0, color="0.35", lw=1, ls="--")
        for i, (topo, arm) in enumerate(cells):
            d = [
                r[base] - r["selected"]
                for r in pairs
                if r["topology"] == topo and r["arm"] == arm and r["selected"] is not None
            ]
            e = next(r for r in effects if (r["topology"], r["arm"], r["baseline"]) == (topo, arm, base))
            offset = np.linspace(-0.15, 0.15, len(d))
            ax.scatter(d, i + offset, s=13, color=METHOD_COLORS[topo], alpha=0.38, edgecolors="none")
            if e["lo"] is not None:
                ax.plot((e["lo"], e["hi"]), (i, i), lw=2.2, color=METHOD_COLORS[topo])
                ax.scatter(e["mean_gain"], i, color=METHOD_COLORS[topo], s=28)
        ax.set_title(title)
        ax.set_xlabel("Paired loss gain (nats/token)")
        ax.grid(axis="x", alpha=0.12)
    axes[0].set_yticks(
        range(len(cells)),
        [f"{METHOD_LABELS[t]} · {'neighbors' if a.startswith('pair') else 'all eight'}" for t, a in cells],
    )
    axes[0].invert_yaxis()
    save_figure(fig, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    pairs, effects = analyze(root, data, audit_trials(root, data))
    plots = args.out / "figures"
    plots.mkdir(exist_ok=True)
    figure(plots / "paired-gains.svg", pairs, effects)
