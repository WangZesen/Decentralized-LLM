"""Reconstruct the 20M search, validate trial provenance and report paired AWC comparisons."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import candidate, read, result, write
from ca_message4_20m import ACCOUNT, rows_for
from ca_message4_tuning import source_rows
from ca_momentum_tuning import KEYS, STAGES
from ca_oracle_study import file_hash
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_momentum_tuning import accounting, stats
from report_style import METHOD_COLORS, METHOD_ORDER

from decentralized_llm.runtime import source_digest

SCOPES = [
    (t, s) for t in METHOD_ORDER if t in ("cmp", "ring") for s in (("global", "pair") if t == "ring" else ("global",))
]
LABELS = {
    ("cmp", "global"): "Complete, all eight",
    ("ring", "global"): "Ring, all eight",
    ("ring", "pair"): "Ring, current pair",
}
COMPARATORS = ("tuned", "matched")
STEPS = 6227


def audit_trials(root, out):
    inputs = read(root / "inputs.json")
    assert inputs["account"] == ACCOUNT and inputs["preset"] == "20m"
    digest = source_digest(root / "source" / inputs["source_commit"] / "src/decentralized_llm")
    expected = {b["topology"]: b for b in inputs["baselines"]}
    for b in expected.values():
        for name, signature in b["sha256"].items():
            assert file_hash(root.parents[1] / "r-tuning" / b["study"] / name) == signature
    stages = {}
    membership = defaultdict(list)
    candidates = {}
    for stage in STAGES:
        rows = read(root / "manifests" / (stage + ".json"))
        assert rows == rows_for(root, stage)
        stages[stage] = rows
        for row in rows:
            uid = row["id"]
            candidates[uid] = row
            membership[uid].append(stage)
    ledger = {}
    for uid, row in candidates.items():
        trial = root / "trials" / uid
        o = result(root, row)
        assert o["account"] == ACCOUNT and o["source"] == inputs["source_commit"]
        assert o["status"] in ("complete", "diverged") and read(trial / "trial.json") == row
        assert verify_endpoint(root, row, o, expected[row["topology"]], expected_steps=STEPS) == digest
        folder = trial / o["attempt"]
        config = next(
            e["config"]
            for line in (folder / "events.jsonl").open()
            if (e := json.loads(line))["event"] == "session_start"
        )
        assert tuple(config["model"][k] for k in ("layers", "width", "heads", "ffn_width")) == (8, 320, 5, 896)
        if o["status"] == "complete":
            epochs = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
            assert [e["epoch"] for e in epochs] == list(range(1, 41))
            error = [e["consensus_error"] for e in epochs]
            assert all(np.isfinite(v) and v >= 0 for v in error)
            assert error[-1] == read(folder / "result.json")["validation"]["consensus_error"]
        settings = row["values"]
        ledger[uid] = dict(
            trial=uid,
            topology=row["topology"],
            scope=settings.get("ca_vote_scope", "awc"),
            seed=row["seed"],
            stages=",".join(membership[uid]),
            **{k: settings[k] for k in KEYS},
            status=o["status"],
            loss=o.get("loss"),
            mean_consensus=mean(error) if o["status"] == "complete" else None,
            epoch20_consensus=error[19] if o["status"] == "complete" else None,
            job=f"{o['job']}_{o['task']}",
            origin="new",
            attempt=o["attempt"],
            source=o["source"],
            receipt_sha256=file_hash(trial / "outcome.json"),
            **{
                name + "_sha256": file_hash(folder / name) if (folder / name).is_file() else ""
                for name in ("config.yaml", "events.jsonl", "metrics.jsonl", "result.json")
            },
        )
    data = out / "data"
    csv_file(data / "trials.csv", list(ledger.values()))
    accounting(root, list(ledger.values()), data, account=ACCOUNT)
    write(
        data / "inputs.json",
        dict(
            training=inputs,
            design=read(root / "design.json"),
            source_sha256=digest,
            manifests={s: file_hash(root / "manifests" / (s + ".json")) for s in STAGES},
        ),
    )
    return ledger, stages


def confirmation(root, out, ledger, stages):
    comparisons, pairs, selected = [], [], []
    design = read(root / "design.json")
    for topo, scope in SCOPES:
        votes = [
            r for r in stages["confirmation"] if r["topology"] == topo and r["values"].get("ca_vote_scope") == scope
        ]
        assert sorted(r["seed"] for r in votes) == list(range(53, 69))
        common = votes[0]["values"]
        assert all(r["values"] == common for r in votes)
        base = design[topo][scope + "-message-4"]
        screen_ids = [
            r["id"] for r in stages["screen"] if r["topology"] == topo and r["values"]["ca_vote_scope"] == scope
        ]
        selected.append(
            dict(
                topology=topo,
                scope=scope,
                **{k: common[k] for k in KEYS},
                screen_best=min(ledger[uid]["loss"] for uid in screen_ids if ledger[uid]["loss"] is not None),
                selection_mean=mean(ledger[candidate(32000, topo, common, s)["id"]]["loss"] for s in (42, 43, 44)),
            )
        )
        group = []
        for r in sorted(votes, key=lambda x: x["seed"]):
            s = r["seed"]
            record = dict(topology=topo, scope=scope, seed=s)
            for k, rec in (
                ("vote", common),
                ("tuned", base["awc"]),
                ("matched", dict(name="adamw", **{k: common[k] for k in KEYS})),
            ):
                v = ledger[candidate(32000, topo, rec, s)["id"]]
                record.update({k + "_trial": v["trial"], k: v["loss"], k + "_consensus": v["mean_consensus"]})
            group.append(record)
        pairs.extend(group)
        for label in COMPARATORS:
            vals = np.array([[r[k] for k in (label, "vote")] for r in group], dtype=float)
            comparisons.append(dict(topology=topo, scope=scope, comparator=label, **stats(vals[:, 0], vals[:, 1])))
    for label in COMPARATORS:
        family = sorted((r for r in comparisons if r["comparator"] == label), key=lambda r: r["p"])
        adjusted = 0.0
        for i, r in enumerate(family):
            adjusted = max(adjusted, min(1.0, (len(family) - i) * r["p"]))
            r.update(
                p_holm=adjusted, supported=bool(r["pairs"] == 16 and (r["mean_gain"] or 0) > 0 and adjusted <= 0.05)
            )
    data = out / "data"
    for name, rows in (("comparisons", comparisons), ("paired-seeds", pairs), ("selections", selected)):
        csv_file(data / (name + ".csv"), rows)
    return comparisons, pairs, selected


def fmt(x, digits=5):
    return "—" if x is None else f"{x:.{digits}f}"


def avg(rows, key):
    used = [r[key] for r in rows if r[key] is not None]
    return mean(used) if used else None


def render(root, out, ledger, stages, effects, pairs, selection):
    def group(t, s):
        return [r for r in pairs if (r["topology"], r["scope"]) == (t, s)]

    inputs = read(root / "inputs.json")
    supported = [LABELS[r["topology"], r["scope"]] for r in effects if r["comparator"] == "tuned" and r["supported"]]
    intro = (
        (
            "The tuned four-bit vote improved mean full C4 validation loss over independently tuned AWC AdamW on "
            + ", ".join(supported)
            + "."
        )
        if supported
        else "No scope established a positive held-out loss gain over tuned AWC after Holm adjustment."
    )
    lines = [
        "# Four-bit momentum voting on 20M C4",
        "",
        intro,
        "",
        "## Held-out validation loss",
        "",
        "Eight logical workers trained the 20,403,520-parameter model on 408,092,672 tokens. "
        "Each cell below uses seeds 53–68. Cross-entropy is in nats/token. "
        "AWC at the vote’s settings uses the same LR, WD and both betas as the voter. "
        "[Per-seed comparisons](data/paired-seeds.csv)",
        "",
        "| Topology and voters | Independently tuned AWC | AWC at vote settings | Tuned 4-bit vote |",
        "| --- | ---: | ---: | ---: |",
    ]
    for t, s in SCOPES:
        g = group(t, s)
        lines.append(f"| {LABELS[t, s]} | {fmt(avg(g, 'tuned'))} | {fmt(avg(g, 'matched'))} | {fmt(avg(g, 'vote'))} |")
    syncpath = root.parents[1] / "r-tuning/20m-sync-1w-512c-128bs-20tpp-lr-wd-betas-warmup4/report.json"
    sync = read(syncpath)["winner"]
    assert sorted(r["seed"] for r in sync["seeds"]) == [42, 43, 44]
    prior = root.parents[1] / "ca-adamw/oracles/momentum-vote/tuning-32000-message4"
    small = {(r["topology"], r["arm"]): r for r in source_rows(prior, "comparisons.csv") if r["baseline"] == "awc"}
    lines += [
        "",
        f"The archived single-worker synchronous AdamW winner averaged {sync['mean_loss']:.5f} "
        "on selection seeds 42–44. Its seed set differs from the held-out table.",
        "",
        "## Does the gain persist at 20M?",
        "",
        "Mean reduction in full-validation loss relative to independently tuned AWC, in nats/token. "
        "Each model used its own optimizer search, 20 TPP and the same 16 seed numbers.",
        "",
        "| Scope | 10M gain | 20M gain | 20M gain supported after Holm adjustment |",
        "| --- | ---: | ---: | --- |",
    ]
    for r in effects:
        if r["comparator"] == "tuned":
            t, scope = r["topology"], r["scope"]
            small_gain = float(small[t, scope + "-message-4"]["mean_gain"])
            lines.append(
                f"| {LABELS[t, scope]} | {small_gain:.5f} | {fmt(r['mean_gain'])} | "
                f"{'Yes' if r['supported'] else 'No'} |"
            )
    lines += [
        "",
        "## Paired effects",
        "",
        "Positive gain means lower loss with the vote. Each interval is a paired two-sided 95% Student interval. "
        "Holm correction covers three scopes within each comparator family.",
        "",
        "| Voting scope | AWC comparator | Gain | Individual 95% CI | Vote wins / finite pairs | Holm p |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for r in effects:
        lines.append(
            f"| {LABELS[r['topology'], r['scope']]} | {r['comparator']} | {fmt(r['mean_gain'])} | "
            f"[{fmt(r['lo'])}, {fmt(r['hi'])}] | {r['wins']}/{r['pairs']} | {r['p_holm']:.3g} |"
        )
    lines += [
        "",
        "![Paired validation gains for the independently tuned and matched AWC controls](figures/paired-gains.svg)",
        "",
        "## Selection and worker agreement",
        "",
        "| Scope | Peak LR | WD | β₁ | β₂ | Three-seed selection loss | Tuned AWC error | "
        "Matched AWC error | Vote error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in selection:
        t, s = r["topology"], r["scope"]
        g = group(t, s)
        lines.append(
            f"| {LABELS[t, s]} | {r['lr']:g} | {r['weight_decay']:g} | {r['beta1']:.7f} | {r['beta2']:.7f} | "
            f"{r['selection_mean']:.5f} | {fmt(avg(g, 'tuned_consensus'), 3)} | "
            f"{fmt(avg(g, 'matched_consensus'), 3)} | {fmt(avg(g, 'vote_consensus'), 3)} |"
        )
    lines += [
        "",
        "Error is the mean worker-to-average model L2 distance over 40 epoch-end checkpoints, then over seeds. "
        "The matched AWC comparison holds optimizer settings fixed and changes whether the four-bit vote is enabled.",
        "",
        "## Search coverage",
        "",
        "| Stage | Assignments | Distinct new runs | Finite | Diverged |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    seen = set()
    for stage, rows in stages.items():
        ids = {r["id"] for r in rows}
        counts = Counter(ledger[uid]["status"] for uid in ids)
        lines.append(f"| {stage} | {len(rows)} | {len(ids - seen)} | {counts['complete']} | {counts['diverged']} |")
        seen.update(ids)
    lines += [
        "",
        f"Each finite endpoint completed 6,227 updates and scored 197,411,295 validation tokens. "
        f"Source revision `{inputs['source_commit'][:12]}`, SLURM account `{ACCOUNT}`. "
        "[Study protocol](plan.md) · [Trial ledger](data/trials.csv) · "
        "[Scheduler receipts](data/slurm-jobs.csv) · [Selected recipes](data/selections.csv) · "
        "[Paired effects](data/comparisons.csv)",
    ]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for ax, label, title in zip(axes, COMPARATORS, ("Independently tuned AWC", "AWC at vote settings"), strict=True):
        ax.axvline(0, color="0.45", lw=1, ls="--")
        for i, (t, s) in enumerate(SCOPES):
            row = next(r for r in effects if (r["topology"], r["scope"], r["comparator"]) == (t, s, label))
            vals = [r[label] - r["vote"] for r in group(t, s) if r[label] is not None and r["vote"] is not None]
            ax.scatter(vals, i + np.linspace(-0.14, 0.14, len(vals)), s=10, color=METHOD_COLORS[t], alpha=0.45)
            if row["lo"] is not None:
                ax.plot([row["lo"], row["hi"]], [i, i], color=METHOD_COLORS[t], lw=3)
                ax.scatter(row["mean_gain"], i, color=METHOD_COLORS[t], s=28)
        ax.set_title(title)
        ax.set_xlabel("AWC loss minus vote loss (nats/token)")
        ax.grid(axis="x", alpha=0.22)
    axes[0].set_yticks(range(3), [LABELS[t, s] for t, s in SCOPES])
    axes[0].invert_yaxis()
    save_figure(fig, out / "figures/paired-gains.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.campaign.resolve()
    out = args.output.resolve()
    for folder in ("data", "figures"):
        (out / folder).mkdir(exist_ok=True, parents=True)
    ledger, stages = audit_trials(root, out)
    render(root, out, ledger, stages, *confirmation(root, out, ledger, stages))
