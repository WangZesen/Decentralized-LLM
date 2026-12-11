"""Audit the 8K momentum hyperparameter search and rebuild paired confirmation effects."""

import argparse
import csv
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import ACCOUNT, candidate, read, result, write
from ca_momentum_tuning import KEYS, STAGES, TOPOS, VOCAB, arm_name, rows_for, treatments
from ca_oracle_study import file_hash, seeds
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER
from scipy.stats import t as student

from decentralized_llm.runtime import source_digest


def records(p: Path):
    with p.open() as f:
        return list(csv.DictReader(f))


def archived(folder: Path, name: str):
    p = folder / "data" / name
    assert file_hash(p) == read(folder / "data/sha256.json")["data/" + name]
    return records(p)


def stats(base: np.ndarray, selected: np.ndarray):
    valid = np.isfinite(base) & np.isfinite(selected)
    diff = (base - selected)[valid]
    n = len(diff)
    m = float(diff.mean()) if n else None
    lo = hi = None
    p = 1.0
    if n >= 2 and m is not None:
        se = float(diff.std(ddof=1) / np.sqrt(n))
        half = float(student.ppf(0.975, n - 1)) * se
        lo, hi = m - half, m + half
        p = float(2 * student.sf(abs(m) / se, n - 1)) if se else float(m == 0)
    return dict(
        assigned=len(base),
        pairs=n,
        mean_gain=m,
        lo=lo,
        hi=hi,
        p=p,
        wins=int(np.sum(diff > 0)),
        ties=int(np.sum(diff == 0)),
    )


def accounting(root: Path, validated: list[dict], dest: Path, *, account: str = ACCOUNT):
    ids = set()
    expected = set()
    for path in (root / "slurm").glob("*.json"):
        receipt = read(path)
        ids.add(receipt["job"])
        expected.update(f"{receipt['job']}_{i}" for i in range(receipt["tasks"]))
    fields = ("job", "account", "state", "resources", "exit_code")
    command = [
        "sacct",
        "-nXP",
        "-j",
        ",".join(sorted(ids)),
        "-o",
        "JobID%55,Account%40,State%30,AllocTRES%180,ExitCode",
    ]
    # A worker writes its final outcome before SLURM finishes recording the array task.
    for _ in range(30):
        response = subprocess.check_output(command, text=True)
        jobs = (dict(zip(fields, line.split("|"), strict=True)) for line in response.splitlines() if line.strip())
        states = {r["job"]: r for r in jobs if r["job"] in expected}
        if set(states) == expected and all(
            r["state"] not in ("PENDING", "RUNNING", "COMPLETING") for r in states.values()
        ):
            break
        time.sleep(4)
    else:
        raise RuntimeError("SLURM accounting has not finalized every submitted array task")
    assert all(r["account"] == account and "gres/gpu=1" in r["resources"] for r in states.values())
    assert all(r["job"] in states for r in validated if r["origin"] == "new")
    csv_file(dest / "slurm-jobs.csv", list(states.values()))


def audit(root: Path, data: Path):
    inputs = read(root / "inputs.json")
    cache = {r["topology"]: r for r in inputs["baselines"] if r["vocab"] == VOCAB}
    digest = source_digest(root / "source" / inputs["source_commit"] / "src/decentralized_llm")
    lookup = {}
    stages = defaultdict(list)
    manifests = {}
    for stage in STAGES:
        path = root / "manifests" / f"{stage}.json"
        rows = read(path)
        assert rows == rows_for(root, stage)
        manifests[stage] = file_hash(path)
        for row in rows:
            uid = row["id"]
            assert row["vocab"] == VOCAB and row["topology"] in TOPOS
            lookup[uid] = row
            stages[uid].append(stage)
    ledger = []
    for uid, row in lookup.items():
        dest = root / "trials" / uid
        rec = result(root, row)
        assert (
            rec
            and rec["account"] == ACCOUNT
            and rec["source"] == inputs["source_commit"]
            and read(dest / "trial.json") == row
        )
        assert (
            rec["status"] in ("complete", "diverged")
            and verify_endpoint(root, row, rec, cache[row["topology"]]) == digest
        )
        a = dest / rec["attempt"]
        ledger.append(
            dict(
                trial=uid,
                topology=row["topology"],
                arm=arm_name(row),
                seed=row["seed"],
                stages=",".join(stages[uid]),
                origin="archived" if dest.is_symlink() else "new",
                attempt=rec["attempt"],
                status=rec["status"],
                loss=rec.get("loss"),
                job=f"{rec['job']}_{rec['task']}",
                **{k: row["values"][k] for k in KEYS},
                receipt_sha256=file_hash(dest / "outcome.json"),
                config_sha256=file_hash(a / "config.yaml"),
                events_sha256=file_hash(a / "events.jsonl"),
                result_sha256=file_hash(a / "result.json") if (a / "result.json").exists() else "",
            )
        )
    csv_file(data / "trials.csv", ledger)
    accounting(root, ledger, data)
    write(
        data / "inputs.json",
        dict(
            source_commit=inputs["source_commit"],
            source_sha256=digest,
            stage_sha256=manifests,
            study=read(root / "design.json"),
            training=inputs,
        ),
    )
    return {r["trial"]: r for r in ledger}


def historical(root: Path):
    prior = root.parents[1] / "ca-adamw/oracles"
    pools = {}
    for report, campaign in ((prior, "ca-oracles"), (prior / "momentum-vote", "ca-momentum")):
        ledger = {r["trial"]: r for r in archived(report, "trial-ledger.csv")}
        for r in archived(report, "paired-seeds.csv"):
            topo, arm = r["topology"], r["arm"]
            if int(r["vocab"]) != VOCAB:
                continue
            if (report == prior and (r["regimen"] != "tuned" or arm not in ("sync", "awc"))) or (
                report != prior and arm not in treatments(topo)
            ):
                continue
            uid = r["trial"]
            rec = ledger[uid]
            assert rec["account"] == ACCOUNT and r["status"] == rec["status"] == "complete"
            f = root.parents[1] / campaign / "campaign/trials" / uid / rec["attempt"] / "result.json"
            assert file_hash(f) == rec["result.json_sha256"]
            val = read(f)["validation"]
            assert (
                val["validation_complete"]
                and val["split"] == "full"
                and val["tokens"] == 205067297
                and val["loss"] == float(r["loss"])
            )
            key = topo, arm, int(r["seed"])
            assert key not in pools
            pools[key] = (uid, val["loss"])
    return pools


def screening_table(root: Path, data: Path):
    design = read(root / "design.json")
    baselines = read(root.parents[1] / "ca-adamw/oracles/data/selected-recipes.json")
    selected = []
    for topo in TOPOS:
        for arm in ("sync", "awc"):
            rec = next(
                b["recipe"]
                for b in baselines
                if (b["vocab"], b["topology"], b["arm"], b["regimen"]) == (VOCAB, topo, arm, "tuned")
            )
            group = "ca-oracles" if arm == "sync" else "ca-adamw"
            row = candidate(VOCAB, "cmp" if arm == "sync" else topo, rec, 42)
            selected.append((topo, arm, "baseline", group, root.parents[1] / group / "campaign", row))
    screened = defaultdict(list)
    for row in read(root / "manifests/screen.json"):
        outcome = result(root, row)
        if outcome["status"] == "complete":
            screened[row["topology"], arm_name(row)].append((outcome["loss"], row["id"], row))
    for (topo, arm), eligible in screened.items():
        base = design["arms"][topo][arm]
        selected.extend(
            (topo, arm, label, "ca-momentum/tuning-8192", root, row)
            for label, row in (("inherited", candidate(VOCAB, topo, base, 42)), ("screen_winner", min(eligible)[2]))
        )
    table = []
    for topo, arm, label, group, campaign, row in selected:
        receipt = result(campaign, row)
        path = campaign / "trials" / row["id"] / receipt["attempt"] / "result.json"
        val = read(path)["validation"]
        assert val["validation_complete"] and val["split"] == "full" and val["loss"] == receipt["loss"]
        table.append(
            dict(
                topology=topo,
                arm=arm,
                recipe=label,
                campaign=group,
                loss=val["loss"],
                trial=row["id"],
                result_sha256=file_hash(path),
                **{k: row["values"][k] for k in KEYS},
            )
        )
    csv_file(data / "screen-context.csv", table)


def analyze(root: Path, data: Path, ledger: dict):
    pools = historical(root)
    base_rec = read(root / "design.json")["arms"]
    selections = []
    pairs = []
    effects = []
    for topo in TOPOS:
        ids = list(seeds(VOCAB, topo))
        for arm in treatments(topo):
            rows = [r for r in ledger.values() if r["topology"] == topo and r["arm"] == arm]
            hold = {r["seed"]: r for r in rows if "confirmation" in r["stages"].split(",")}
            assert set(hold) == set(ids)
            config = {k: hold[ids[0]][k] for k in KEYS}
            assert all(all(r[k] == x for k, x in config.items()) for r in hold.values())
            vals = []
            for s in ids:
                uid = hold[s]["trial"]
                b_ids, b_vals = zip(*(pools[topo, a, s] for a in (arm, "awc", "sync")), strict=True)
                pp = dict(
                    topology=topo,
                    arm=arm,
                    seed=s,
                    trial=uid,
                    status=hold[s]["status"],
                    selected=hold[s]["loss"],
                    **dict(zip(("inherited_trial", "awc_trial", "sync_trial"), b_ids, strict=True)),
                    **dict(zip(("inherited", "awc", "sync"), b_vals, strict=True)),
                )
                pairs.append(pp)
                vals.append(pp)
            y = np.array([p["selected"] if p["selected"] is not None else np.nan for p in vals])
            sel_candidate = dict(base_rec[topo][arm], **config)
            finale = [ledger[candidate(VOCAB, topo, sel_candidate, s)["id"]]["loss"] for s in (42, 43, 44)]
            selections.append(
                dict(
                    topology=topo,
                    arm=arm,
                    **config,
                    changed=any(base_rec[topo][arm][k] != v for k, v in config.items()),
                    recipes_seed42=sum(r["seed"] == 42 for r in rows),
                    finalist_recipes=sum(r["seed"] == 43 for r in rows),
                    tuning_mean=float(np.mean(finale)),
                    confirmed=int(np.isfinite(y).sum()),
                    assigned=len(y),
                    selected_mean=float(np.nanmean(y)) if np.isfinite(y).any() else None,
                    **{b + "_mean": float(np.mean([p[b] for p in vals])) for b in ("inherited", "awc", "sync")},
                )
            )
            for b in ("inherited", "awc", "sync"):
                effects.append(dict(topology=topo, arm=arm, baseline=b, **stats(np.array([p[b] for p in vals]), y)))
    assert len(effects) == 81 and len(pairs) == 720 and len(selections) == 27
    previous = 0.0
    for i, r in enumerate(sorted(effects, key=lambda x: x["p"])):
        previous = max(previous, min(1, r["p"] * (len(effects) - i)))
        r.update(
            p_holm=previous, supported_gain=previous <= 0.05 and r["pairs"] == r["assigned"] and r["mean_gain"] > 0
        )
    for name, rows in (("comparisons", effects), ("selections", selections), ("paired-seeds", pairs)):
        csv_file(data / f"{name}.csv", rows)
    return selections


def figure(out: Path, selection: list[dict], *, zoom: bool):
    groups = [
        (t, scope) for t in METHOD_ORDER if t in TOPOS for scope in (("global", "pair") if t == "ring" else ("global",))
    ]
    fig, axes = plt.subplots(1, len(groups), figsize=(11.2, 4.0), sharey=True, layout="constrained")
    for ax, (topo, scope) in zip(axes, groups, strict=True):
        by_arm = {r["arm"]: r for r in selection if r["topology"] == topo}
        fp = by_arm[f"{scope}-fp32"]
        for key, label, style, color in (
            ("sync_mean", "Synchronous AdamW", ":", METHOD_COLORS["sync"]),
            ("awc_mean", "Tuned AWC", "--", ".35"),
            ("selected_mean", "Tuned FP32 vote", "-", ".5"),
        ):
            if fp[key] is not None:
                ax.axhline(fp[key], label=label, linestyle=style, color=color, lw=1.4)
        for site, label, style, marker in (
            ("message", "Tuned message", "-", "o"),
            ("recurrent", "Tuned recurrence", "--", "s"),
        ):
            y = [by_arm[f"{scope}-{site}-{b}"]["selected_mean"] for b in (1, 2, 4, 8)]
            ax.plot(range(4), y, linestyle=style, marker=marker, color=METHOD_COLORS[topo], label=label)
        ax.set_title(f"{METHOD_LABELS[topo]} · " + ("all workers" if scope == "global" else "neighbors"))
        ax.set_xticks(range(4), [1, 2, 4, 8])
        ax.set_xlabel("Bits per momentum value")
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Full-validation loss (nats/token)")
    if zoom:
        references = [
            row[key]
            for row in selection
            if row["arm"].endswith("-fp32")
            for key in ("sync_mean", "awc_mean", "selected_mean")
            if row[key] is not None
        ]
        axes[0].set_ylim(min(references) - 0.008, max(references) + 0.008)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="outside lower center", frameon=False)
    out.mkdir(exist_ok=True)
    save_figure(fig, out / ("tuned-loss-detail.svg" if zoom else "tuned-loss.svg"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    screening_table(root, data)
    selection = analyze(root, data, audit(root, data))
    for zoom in (False, True):
        figure(args.out / "figures", selection, zoom=zoom)
