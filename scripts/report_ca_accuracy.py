"""Audit the fixed hard-gate campaign and estimate paired accuracy effects."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ca_accuracy_study import FRACTIONS, GRID, PRIMARY, arms, curve_arm, rows_for
from ca_adamw_study import ACCOUNT, CELLS, candidate, read, result, write
from ca_oracle_study import file_hash, seeds
from ca_sign_study import reports
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_oracles import PARAMETERS, STEPS, effect
from report_ca_shrinkage import accounting
from report_ca_sign import fieller
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER
from scipy.stats import t as student

from decentralized_llm.algorithms.ca_oracles import PHASES
from decentralized_llm.algorithms.sign_accuracy import METRICS
from decentralized_llm.runtime import source_digest

LAYERS = ("embedding", *(f"blocks.{i}" for i in range(8)), "norm", "all")
THRESHOLD_TESTS = len(CELLS) * len(GRID) * len(FRACTIONS)


def diagnostic(path: Path, row: dict):
    doc = read(path)
    v = row["vocab"]
    assert doc["steps"] == STEPS[v] and tuple(doc["layers"]) == LAYERS
    assert tuple(doc["phases"]) == PHASES and tuple(doc["metrics"]) == METRICS
    a = np.array(doc["sums"], dtype=np.float64)
    assert a.shape == (3, len(LAYERS), len(METRICS)) and np.isfinite(a).all()
    np.testing.assert_allclose(a[:, :-1, :16].sum(1), a[:, -1, :16], rtol=2e-7, atol=1e-4)
    d = dict(zip(METRICS, a[:, -1].sum(0), strict=True))
    assert 0 < d["coordinates"] == PARAMETERS[v] * d["steps"] <= PARAMETERS[v] * STEPS[v]
    assert 0 <= d["correct"] <= d["reference_nonzero"] <= d["coordinates"]
    assert 0 <= d["kept"] <= d["local_nonzero"] <= 8 * d["coordinates"]
    assert 0 <= d["all_suppressed"] <= d["coordinates"] and 0 <= d["vote_ties"] <= d["coordinates"]
    assert d["mean_abs"] <= d["applied_abs"] * (1 + 1e-6) and d["applied_abs"] <= d["local_abs"] * (1 + 1e-6)
    assert abs(d["cos_sum"]) <= d["cos_steps"] * (1 + 1e-5) <= d["steps"] * (1 + 1e-5)
    source = row["values"]["ca_sign_source"]
    if source not in ("independent", "identity"):
        np.testing.assert_allclose(d["applied_abs"], d["mean_abs"], rtol=1e-6)
    if source == "identity":
        assert d["kept"] == d["local_nonzero"]
    if source in ("shared", "independent"):
        p = row["values"]["ca_sign_accuracy"]
        if p in (0, 1):
            assert d["correct"] == p * d["reference_nonzero"]
        elif d["reference_nonzero"]:
            assert abs(d["correct"] / d["reference_nonzero"] - p) < 0.002
    if source == "vote":
        assert d["correct"] == d["vote_correct"]
    return a


def audit(root: Path, data: Path):
    locked = read(root / "accuracy-inputs.json")
    history = reports(root) / "sign-only/data"
    for name, sha in locked["historical_sha256"].items():
        assert file_hash(history / name) == sha
    with (history / "trial-ledger.csv").open() as f:
        previous = {r["trial"]: r for r in csv.DictReader(f)}
    manifest = root / "manifests/confirmation.json"
    assert read(manifest) == rows_for(root, "confirmation")
    inputs = read(root / "inputs.json")
    caches = {(s["vocab"], s["topology"]): s for s in inputs["baselines"]}
    digests = {}
    records = []
    geometry = {}
    for row in read(manifest):
        uid = row["id"]
        dest = root / "trials" / uid
        real = dest.resolve().parents[1]
        rec = result(root, row)
        assert rec and rec["account"] == ACCOUNT and rec["status"] in ("complete", "diverged")
        assert read(dest / "trial.json") == row and rec["source"] == read(real / "inputs.json")["source_commit"]
        digest = verify_endpoint(root, row, rec, caches[row["vocab"], row["topology"]])
        if real not in digests:
            digests[real] = source_digest(real / "source" / rec["source"] / "src/decentralized_llm")
        assert digest == digests[real]
        path = dest / rec["attempt"]
        artifacts = [
            dest / "outcome.json",
            *(
                path / n
                for n in (
                    "config.yaml",
                    "metrics.jsonl",
                    "events.jsonl",
                    "result.json",
                    "accuracy-diagnostics.json",
                    "sign-diagnostics.json",
                )
            ),
        ]
        hashes = {f.name + "_sha256": file_hash(f) if f.is_file() else "" for f in artifacts}
        if dest.is_symlink():
            old = previous[uid]
            assert old["source_sha256"] == digest and all(old[key] == h for key, h in hashes.items() if key in old)
        else:
            assert rec["source"] == inputs["source_commit"]
            if rec["status"] == "complete":
                geometry[uid] = diagnostic(path / "accuracy-diagnostics.json", row)
        records.append(
            dict(
                trial=uid,
                vocab=row["vocab"],
                topology=row["topology"],
                seed=row["seed"],
                recipe=json.dumps(row["values"], sort_keys=True),
                origin="historical" if dest.is_symlink() else "new",
                account=ACCOUNT,
                source=rec["source"],
                source_sha256=digest,
                job=rec["job"],
                task=rec["task"],
                attempt=rec["attempt"],
                status=rec["status"],
                loss=rec.get("loss"),
                **hashes,
            )
        )
    assert len(records) == 1384 and sum(r["origin"] == "historical" for r in records) == 160
    csv_file(data / "trial-ledger.csv", records)
    write(data / "inputs.json", dict(training=inputs, design=locked, manifest_sha256=file_hash(manifest)))
    accounting(root, data, records)
    return {r["trial"]: r for r in records}, geometry


def geometry_rates(sums: np.ndarray):
    d: dict[str, float] = dict(zip(METRICS, sums, strict=True))

    def ratio(a: str, b: str):
        return d[a] / d[b] if d[b] else None

    return dict(
        accuracy=ratio("correct", "reference_nonzero"),
        weighted_accuracy=ratio("correct_abs", "reference_abs"),
        vote_accuracy=ratio("vote_correct", "reference_nonzero"),
        ties=ratio("vote_ties", "coordinates"),
        all_suppressed_fraction=ratio("all_suppressed", "coordinates"),
        surviving_fraction=ratio("kept", "local_nonzero"),
        cancellation=1 - d["mean_abs"] / d["applied_abs"] if d["applied_abs"] else None,
        mean_norm=ratio("norm_sum", "steps"),
        mean_cosine=ratio("cos_sum", "cos_steps"),
        **d,
    )


def lower_bound(x: np.ndarray):
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None
    return float(x.mean() - student.ppf(1 - 0.05 / THRESHOLD_TESTS, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def analyze(root: Path, data: Path, ledger: dict, geom: dict):
    controls = read(root / "accuracy-inputs.json")["anchors"]
    pairs, primary, curves, bounds, thresholds, rates, votes, decomposition = [], [], [], [], [], [], [], []
    for v, t in CELLS:
        dims = dict(vocab=v, topology=t)
        seed_ids = list(seeds(v, t))
        all_losses = defaultdict(dict)
        totals = {}
        for seed in seed_ids:
            for arm, recipe in arms(controls[f"{v}-{t}"], seed).items():
                uid = candidate(v, t, recipe, seed)["id"]
                rec = ledger[uid]
                all_losses[arm][seed] = rec["loss"] if rec["status"] == "complete" else np.nan
                pairs.append(dict(**dims, arm=arm, seed=seed, trial=uid, status=rec["status"], loss=rec["loss"]))
                if uid in geom:
                    for cohort in ("all", "53-55") if seed <= 55 else ("all",):
                        if (arm, cohort) not in totals:
                            totals[arm, cohort] = [np.zeros_like(geom[uid]), 0]
                        totals[arm, cohort][0] += geom[uid]
                        totals[arm, cohort][1] += 1
        for (arm, cohort), (a, n) in totals.items():
            for i, phase in enumerate((*PHASES, "all")):
                mat = a.sum(0) if phase == "all" else a[i]
                for j, layer in enumerate(LAYERS):
                    rates.append(
                        dict(
                            **dims, arm=arm, cohort=cohort, seeds=n, phase=phase, layer=layer, **geometry_rates(mat[j])
                        )
                    )
        loss = {
            m: np.array([by_seed[s] for s in seed_ids])
            for m, by_seed in all_losses.items()
            if len(by_seed) == len(seed_ids)
        }
        off, perfect = loss["off"], loss["perfect"]
        target = off - perfect
        for b, c in PRIMARY:
            primary.append(
                dict(
                    **dims,
                    comparator=b,
                    candidate=c,
                    **effect(loss[b], loss[c], True, family_size=len(CELLS) * len(PRIMARY)),
                )
            )
        sequence = [loss[m] for m in ("off", "independent-0.5", "shared-0.5", "perfect")]
        mask = np.isfinite(sequence).all(axis=0)
        components = [
            float((b[mask] - c[mask]).mean()) if mask.any() else None
            for b, c in zip(sequence[:-1], sequence[1:], strict=True)
        ]
        full = float(target[mask].mean()) if mask.any() else None
        if full is not None:
            np.testing.assert_allclose(sum(x for x in components if x is not None), full, atol=1e-12)
        decomposition.append(
            dict(
                **dims,
                pairs=int(mask.sum()),
                thinning=components[0],
                coordination=components[1],
                reference=components[2],
                perfect_gain=full,
            )
        )
        cell_bounds = []
        for source in ("shared", "independent"):
            for p in GRID:
                arm = curve_arm(source, p)
                actual = loss[arm]
                stats = effect(off, actual, False)
                ratio = fieller(off - actual, target)
                finite = actual[np.isfinite(actual)]
                curves.append(
                    dict(
                        **dims,
                        source=source,
                        p=p,
                        arm=arm,
                        completed=len(finite),
                        mean_loss=finite.mean() if len(finite) else None,
                        **stats,
                        retention_pairs=ratio.pop("pairs"),
                        **ratio,
                    )
                )
                if source == "shared":
                    for f in FRACTIONS:
                        x = off - actual - f * target
                        lower = lower_bound(x)
                        n = int(np.isfinite(x).sum())
                        cell_bounds.append(
                            dict(
                                **dims,
                                p=p,
                                fraction=f,
                                pairs=n,
                                mean=float(np.nanmean(x)) if n else None,
                                simultaneous_lower=lower,
                                clears=n == len(seed_ids) and lower is not None and lower > 0,
                            )
                        )
        bounds.extend(cell_bounds)
        for f in FRACTIONS:
            cleared = [b["p"] for b in cell_bounds if b["fraction"] == f and b["clears"]]
            thresholds.append(
                dict(
                    **dims,
                    fraction=f,
                    lowest_supported=min(cleared) if cleared else None,
                    qualifying_grid=json.dumps(cleared),
                )
            )
        for arm in ("vote", "matched_vote"):
            actual = loss[arm]
            ratio = fieller(off - actual, target)
            votes.append(
                dict(**dims, arm=arm, **effect(off, actual, False), retention_pairs=ratio.pop("pairs"), **ratio)
            )
    for name, rows in (
        ("paired-seeds", pairs),
        ("primary", primary),
        ("decomposition", decomposition),
        ("curves", curves),
        ("threshold-bounds", bounds),
        ("thresholds", thresholds),
        ("geometry", rates),
        ("votes", votes),
    ):
        csv_file(data / f"{name}.csv", rows)
    return curves


def plot(folder: Path, curves: list[dict], *, zoom: bool):
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), layout="constrained", sharex=True, sharey="row")
    for row, v in enumerate((8192, 32000)):
        for col, t in enumerate(m for m in METHOD_ORDER if m in ("cmp", "ring")):
            ax = axes[row, col]
            for source, style in (("shared", "-"), ("independent", "--")):
                sample = [
                    r
                    for r in curves
                    if (r["vocab"], r["topology"], r["source"]) == (v, t, source)
                    and r["mean_gain"] is not None
                    and (not zoom or r["p"] >= 0.5)
                ]
                x = [r["p"] for r in sample]
                ax.plot(
                    x,
                    [r["mean_gain"] for r in sample],
                    style,
                    marker="o" if source == "shared" else "s",
                    color=METHOD_COLORS[t],
                    label=source.capitalize(),
                    ms=4,
                )
                good = [r for r in sample if r["lo"] is not None]
                ax.fill_between(
                    [r["p"] for r in good],
                    [r["lo"] for r in good],
                    [r["hi"] for r in good],
                    color=METHOD_COLORS[t],
                    alpha=0.10,
                )
            if zoom:
                ax.set_xticks([0.5, 0.625, 0.75, 0.875, 0.95, 1.0], ["50", "62.5", "75", "87.5", "95", "100"])
            else:
                ax.set_yscale("symlog", linthresh=0.025, linscale=1.2)
                ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
            ax.axhline(0, color="0.35", lw=0.8)
            ax.set_title(f"{v:,} · {METHOD_LABELS[t]}")
            ax.grid(axis="y", alpha=0.22)
            if col == 0:
                ax.set_ylabel("Gain over ordinary AdamW\n(nats/token)")
            if row == 1:
                ax.set_xlabel("Teacher-sign accuracy (%)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(
        ("Teacher-sign accuracy of 50–100%" if zoom else "Full sign-accuracy sweep") + " · paired 95% intervals"
    )
    save_figure(fig, folder / ("loss-curves-detail.svg" if zoom else "loss-curves.svg"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    data = args.out / "data"
    data.mkdir(exist_ok=True, parents=True)
    records, geo = audit(root, data)
    curves = analyze(root, data, records, geo)
    for zoom in (False, True):
        plot(args.out / "figures", curves, zoom=zoom)
    write(
        data / "sha256.json",
        {
            str(p.relative_to(args.out)): file_hash(p)
            for p in sorted(args.out.rglob("*"))
            if p.is_file() and p.suffix in (".csv", ".svg", ".json", ".py") and p.name != "sha256.json"
        },
    )


if __name__ == "__main__":
    main()
