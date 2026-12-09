"""Audit the sign-only teacher study and compute paired effects, Fieller sets and update diagnostics."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import ACCOUNT, CELLS, candidate, read, result, write
from ca_oracle_study import file_hash, seeds
from ca_sign_study import FIXED, MULT, reports, rows_for, selections, settings
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_oracles import PARAMETERS, STEPS, effect, read_diagnostics
from report_ca_shrinkage import accounting, shrink_stats
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER
from scipy.stats import t as student

from decentralized_llm.algorithms.ca_oracles import PHASES, SIGN_METRICS
from decentralized_llm.runtime import source_digest


def fieller(numerator: np.ndarray, denominator: np.ndarray):
    mask = np.isfinite(numerator) & np.isfinite(denominator)
    x, y = numerator[mask], denominator[mask]
    out: dict[str, int | str | float | None] = dict(
        pairs=len(x),
        sign_gain=None,
        full_gain=None,
        retained_pct=None,
        confidence_set="insufficient",
        lo_pct=None,
        hi_pct=None,
    )
    if not len(x):
        return out
    mx, my = float(x.mean()), float(y.mean())
    out.update(sign_gain=mx, full_gain=my, retained_pct=100 * mx / my if my else None)
    if len(x) < 2:
        return out
    vx, cov, vy = np.cov(x, y, ddof=1).ravel()[[0, 1, 3]] / len(x)
    critical = student.ppf(0.975, len(x) - 1) ** 2
    a = my * my - critical * vy
    b = -2 * (mx * my - critical * cov)
    c = mx * mx - critical * vx
    if a == 0:
        if b:
            bound = -100 * c / b
            out.update(
                confidence_set="left ray" if b > 0 else "right ray",
                lo_pct=None if b > 0 else bound,
                hi_pct=bound if b > 0 else None,
            )
        else:
            out["confidence_set"] = "all real" if c <= 0 else "empty"
        return out
    disc = b * b - 4 * a * c
    # A perfect correlation can round a repeated root a few ULPs below zero.
    tol = 32 * np.finfo(float).eps * (b * b + abs(4 * a * c))
    if disc < -tol:
        out["confidence_set"] = "all real" if a < 0 else "empty"
        return out
    rad = math.sqrt(max(disc, 0.0))
    lo, hi = sorted((100 * (-b - rad) / (2 * a), 100 * (-b + rad) / (2 * a)))
    if a < 0 and rad == 0:
        out["confidence_set"] = "all real"
    else:
        out.update(confidence_set="bounded" if a > 0 else "exterior", lo_pct=lo, hi_pct=hi)
    return out


def sign_counts(path: Path, v: int, q: float):
    doc = read(path)
    layers = ["embedding", *(f"blocks.{i}" for i in range(8)), "norm"]
    assert (
        doc["layers"] == layers
        and tuple(doc["metrics"]) == SIGN_METRICS
        and tuple(doc["phases"]) == PHASES
        and doc["steps"] == STEPS[v]
    )
    a = np.asarray(doc["sums"], dtype=float)
    assert a.shape == (3, 10, 4) and np.isfinite(a).all() and (a >= 0).all()
    nonzero, bad, mag, removed = a.transpose(2, 0, 1)
    assert (bad <= nonzero).all() and (removed <= mag * (1 + 1e-6)).all()
    assert 0 < nonzero.sum() <= 8 * STEPS[v] * PARAMETERS[v]
    np.testing.assert_array_equal(a[:, :, :2], np.floor(a[:, :, :2]))
    if q == 1:
        assert not removed.any()
    return a


def audit(root: Path, out: Path):
    locked = read(root / "sign-inputs.json")
    history = reports(root)
    for name, digest in locked["historical_sha256"].items():
        assert file_hash(history / name) == digest
    with (history / "data/trial-ledger.csv").open() as stream:
        old = {r["trial"]: r for r in csv.DictReader(stream)}
    with (history / "shrinkage/data/trial-ledger.csv").open() as stream:
        old.update({r["trial"]: r for r in csv.DictReader(stream) if r["origin"] == "new"})
    inputs = read(root / "inputs.json")
    caches = {(s["vocab"], s["topology"]): s for s in inputs["baselines"]}
    manifests = {s: read(root / "manifests" / f"{s}.json") for s in ("tuning", "holdout")}
    records = []
    digests = {}
    for s, rows in manifests.items():
        assert rows == rows_for(root, s)
        for row in rows:
            trial = row["id"]
            dest = root / "trials" / trial
            real = dest.resolve()
            runroot = real.parents[1]
            rec = result(root, row)
            assert rec and rec["account"] == ACCOUNT and read(dest / "trial.json") == row
            pinned = read(runroot / "inputs.json")["source_commit"]
            assert rec["source"] == pinned
            if (runroot, pinned) not in digests:
                digests[runroot, pinned] = source_digest(runroot / "source" / pinned / "src/decentralized_llm")
            digest = verify_endpoint(root, row, rec, caches[row["vocab"], row["topology"]])
            assert digest == digests[runroot, pinned]
            attempt = dest / rec["attempt"]
            files = [
                dest / "outcome.json",
                *(
                    attempt / n
                    for n in (
                        "config.yaml",
                        "events.jsonl",
                        "metrics.jsonl",
                        "result.json",
                        "sign-diagnostics.json",
                        "oracle-diagnostics.json",
                        "shrinkage.json",
                    )
                ),
            ]
            hashes = {f.name + "_sha256": file_hash(f) if f.is_file() else "" for f in files}
            if dest.is_symlink():
                archived = old[trial]
                assert archived["source"] == pinned and archived["source_sha256"] == digest
                assert all(archived[k] == h for k, h in hashes.items() if k in archived)
            else:
                assert pinned == inputs["source_commit"]
            v = row["vocab"]
            recp = row["values"]
            if rec["status"] == "complete":
                if recp.get("ca_oracle") in ("teacher_sign", "teacher_sign_norm"):
                    sign_counts(attempt / "sign-diagnostics.json", v, recp["ca_sign_mismatch"])
                if recp.get("ca_oracle") == "projection":
                    # The communication multiplier can exceed the unit interval.
                    read_diagnostics(
                        attempt / "oracle-diagnostics.json",
                        v,
                        ca_feasible=not recp.get("ca_projection_unit_cap", False),
                    )
                    shrink_stats(attempt / "shrinkage.json", row)
            records.append(
                dict(
                    trial=trial,
                    stage=s,
                    vocab=v,
                    topology=row["topology"],
                    seed=row["seed"],
                    recipe=json.dumps(recp, sort_keys=True),
                    origin="historical" if dest.is_symlink() else "new",
                    account=ACCOUNT,
                    source=pinned,
                    source_sha256=digest,
                    job=rec["job"],
                    task=rec["task"],
                    attempt=rec["attempt"],
                    status=rec["status"],
                    loss=rec.get("loss"),
                    **hashes,
                )
            )
    assert len({r["trial"] for r in records}) == len(records)
    csv_file(out / "trial-ledger.csv", records)
    write(
        out / "inputs.json",
        dict(
            training=inputs,
            controls=locked,
            manifest_sha256={s: file_hash(root / "manifests" / f"{s}.json") for s in manifests},
            stage_counts={s: len(rows) for s, rows in manifests.items()},
        ),
    )
    return records


def arms(a: dict, best: dict, regimen: str):
    sign = best["sign"]
    return dict(
        off=settings(a, "off", best["off"]["lr"]),
        sign=settings(a, "sign", sign["lr"], sign["q"]),
        norm=settings(a, "norm", sign["lr"], sign["q"]),
        unit=settings(a, "unit", best["unit"]["lr"]),
        zero=a["zero" if regimen == "fixed" else "zero_tuned"],
        estimated=a["ca"],
    )


def summarize(root: Path, out: Path):
    chosen = selections(root)
    frozen = out / "selected-recipes.json"
    if frozen.exists():
        assert read(frozen) == chosen
    write(frozen, chosen)
    anchors = read(root / "sign-inputs.json")["anchors"]
    ids = {row["id"] for row in read(root / "manifests/holdout.json")}
    obs, means, effects, ratios, curves, diagnostics = [], [], [], [], [], []
    for v, topo in CELLS:
        dims = dict(vocab=v, topology=topo)
        key = f"{v}-{topo}"
        a = anchors[key]
        for reg in ("fixed", "tuned"):
            recipes = arms(a, chosen[key][reg], reg)
            if reg == "fixed":
                recipes.update({f"q={q:g}": settings(a, "sign", FIXED, q) for q in MULT})
                recipes["identity_diagnostic"] = settings(a, "sign_diagnostic", FIXED, 1.0)
            losses = {}
            for arm, recipe in recipes.items():
                sample = []
                counts = []
                for seed in seeds(v, topo):
                    row = candidate(v, topo, recipe, seed)
                    assert row["id"] in ids
                    receipt = result(root, row)
                    assert receipt
                    sample.append(receipt.get("loss", np.nan))
                    obs.append(
                        dict(
                            **dims,
                            regimen=reg,
                            arm=arm,
                            seed=seed,
                            trial=row["id"],
                            status=receipt["status"],
                            loss=receipt.get("loss"),
                        )
                    )
                    if receipt["status"] == "complete" and recipe.get("ca_oracle") in (
                        "teacher_sign",
                        "teacher_sign_norm",
                    ):
                        counts.append(
                            sign_counts(
                                root / "trials" / row["id"] / receipt["attempt"] / "sign-diagnostics.json",
                                v,
                                float(recipe["ca_sign_mismatch"]),
                            )
                        )
                y = np.array(sample)
                losses[arm] = y
                finite = y[np.isfinite(y)]
                means.append(
                    dict(
                        **dims,
                        regimen=reg,
                        arm=arm,
                        completed=len(finite),
                        scheduled=len(y),
                        mean_loss=finite.mean() if len(finite) else None,
                    )
                )
                if counts:
                    total = np.sum(counts, 0)
                    for i, phase in enumerate((*PHASES, "all")):
                        mat = total.sum(0) if phase == "all" else total[i]
                        for j, layer in enumerate(("embedding", *(f"blocks.{k}" for k in range(8)), "norm", "all")):
                            sums = mat.sum(0) if layer == "all" else mat[j]
                            n, bad, mag, removed = sums
                            diagnostics.append(
                                dict(
                                    **dims,
                                    regimen=reg,
                                    arm=arm,
                                    lr=recipe["lr"],
                                    q=recipe["ca_sign_mismatch"],
                                    phase=phase,
                                    layer=layer,
                                    seeds=len(counts),
                                    **dict(zip(SIGN_METRICS, sums, strict=True)),
                                    disagree_fraction=bad / n if n else None,
                                    removed_fraction=removed / mag if mag else None,
                                )
                            )
            for base, cand in (
                ("off", "sign"),
                ("norm", "sign"),
                ("sign", "unit"),
                ("sign", "zero"),
                ("off", "zero"),
                ("unit", "zero"),
                ("estimated", "sign"),
            ):
                primary = reg == "fixed" and (base, cand) in (
                    ("off", "sign"),
                    ("norm", "sign"),
                    ("sign", "unit"),
                    ("sign", "zero"),
                )
                effects.append(
                    dict(
                        **dims,
                        regimen=reg,
                        comparator=base,
                        candidate=cand,
                        primary=primary,
                        **effect(losses[base], losses[cand], primary, family_size=16),
                    )
                )
            ratios.append(
                dict(**dims, regimen=reg, **fieller(losses["off"] - losses["sign"], losses["off"] - losses["zero"]))
            )
            if reg == "fixed":
                for q in MULT:
                    curves.append(dict(**dims, q=q, **effect(losses["off"], losses[f"q={q:g}"], False)))
    assert sum(e["primary"] for e in effects) == 16
    for name, rows in (
        ("paired-seeds", obs),
        ("validation-losses", means),
        ("paired-effects", effects),
        ("retention", ratios),
        ("fixed-curve", curves),
        ("sign-diagnostics", diagnostics),
    ):
        csv_file(out / f"{name}.csv", rows)
    return curves


def plot(path: Path, curves: list[dict]):
    path.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained", sharey=True)
    for ax, v in zip(axes, (8192, 32000), strict=True):
        for topo in METHOD_ORDER:
            rows = sorted((r for r in curves if (r["vocab"], r["topology"]) == (v, topo)), key=lambda r: r["q"])
            if not rows:
                continue
            x = [r["q"] for r in rows]
            y = [r["mean_gain"] for r in rows]
            ax.plot(x, y, marker="o", color=METHOD_COLORS[topo], label=METHOD_LABELS[topo])
            ax.fill_between(x, [r["lo"] for r in rows], [r["hi"] for r in rows], color=METHOD_COLORS[topo], alpha=0.14)
        ax.axhline(0, color="0.35", lw=0.8)
        ax.set(title=f"{v:,} vocabulary", xlabel="Multiplier on disagreement", xticks=MULT)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Gain over correction-off (nats/token)")
    axes[1].legend(frameon=False)
    fig.suptitle("Sign-only teacher at fixed learning rate · paired 95% intervals")
    save_figure(fig, path / "fixed-curve.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    data = args.out / "data"
    data.mkdir(exist_ok=True, parents=True)
    rows = audit(root, data)
    accounting(root, data, rows)
    curves = summarize(root, data)
    plot(args.out / "figures", curves)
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
