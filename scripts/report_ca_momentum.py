"""Rebuild paired momentum-vote inference and direction diagnostics from full-validation runs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import ACCOUNT, CELLS, candidate, read, result, write
from ca_momentum_study import BITS, SITES, arms, rows_for, scopes
from ca_oracle_study import file_hash, seeds
from ca_sign_study import reports
from report_ca_adamw import csv_file, save_figure, verify_endpoint
from report_ca_oracles import PARAMETERS, STEPS
from report_ca_shrinkage import accounting
from report_ca_sign import fieller
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER
from scipy.stats import t as student

from decentralized_llm.algorithms.ca_oracles import PHASES
from decentralized_llm.algorithms.momentum_vote import BINS, BLOCK, METRICS
from decentralized_llm.runtime import source_digest

LAYERS = ("embedding", *(f"blocks.{i}" for i in range(8)), "norm")


def diagnostics(path: Path, row: dict, *, steps: int | None = None, parameters: int | None = None):
    doc = read(path)
    v = row["vocab"]
    steps = STEPS[v] if steps is None else steps
    parameters = PARAMETERS[v] if parameters is None else parameters
    assert doc["steps"] == steps and tuple(doc["layers"]) == LAYERS
    assert tuple(doc["phases"]) == PHASES and tuple(doc["metrics"]) == METRICS
    a = np.asarray(doc["sums"], dtype=np.float64)
    assert a.shape == (3, len(LAYERS), len(METRICS)) and np.isfinite(a).all() and (a >= 0).all()
    d = {k: a[:, :, i] for i, k in enumerate(METRICS)}
    assert (d["votes"] >= d["teacher_nonzero"]).all() and (d["teacher_nonzero"] >= d["teacher_correct"]).all()
    assert (d["votes"] >= d["nonzero_local"]).all() and (d["nonzero_local"] >= d["kept"]).all()
    assert all((d["votes"] >= d[k]).all() for k in ("ties", "fp32_ties", "fp32_agree"))
    assert all(
        (d["teacher_abs"] * (1 + 1e-6) >= d[k]).all() for k in ("correct_abs", "fp32_correct_abs", "fp32_agree_abs")
    )
    assert np.array_equal(sum(d[f"margin_{b}"] for b in BINS), d["votes"])
    assert np.array_equal(sum(d[f"flips_{b}"] for b in BINS), d["votes"] - d["fp32_agree"])
    assert all((d[f"margin_{b}"] >= d[f"flips_{b}"]).all() for b in BINS)
    # The first update has no preceding positive LR. The final cosine update has zero LR.
    step = np.arange(max(1, row["values"].get("ca_warmup_steps", 100)), steps - 1)
    warm_end = round(4 * parameters / 65536)
    phase = np.where(step < warm_end, 0, np.where(step >= int(0.9 * steps), 2, 1))
    np.testing.assert_array_equal(d["votes"].sum(1), np.bincount(phase, minlength=3) * (8 * parameters))
    if row["values"]["ca_vote_source"] == "momentum":
        assert np.array_equal(d["votes"], d["fp32_agree"]) and np.array_equal(d["ties"], d["fp32_ties"])
        assert np.array_equal(d["teacher_correct"], d["fp32_teacher_correct"])
        np.testing.assert_allclose(d["fp32_agree_abs"], d["teacher_abs"], rtol=1e-7)
    return a, doc["blocks"]


def audit(root: Path, data: Path):
    locked = read(root / "momentum-inputs.json")
    history = reports(root) / "sign-accuracy/data"
    assert all(file_hash(history / name) == sha for name, sha in locked["historical_sha256"].items())
    with (history / "trial-ledger.csv").open() as f:
        previous = {r["trial"]: r for r in csv.DictReader(f)}
    manifest = root / "manifests/confirmation.json"
    assert read(manifest) == rows_for(root, "confirmation")
    inputs = read(root / "inputs.json")
    caches = {(s["vocab"], s["topology"]): s for s in inputs["baselines"]}
    digests, records, geometry, blocks = {}, [], {}, {}
    for row in read(manifest):
        uid, v = row["id"], row["vocab"]
        dest = root / "trials" / uid
        real = dest.resolve().parents[1]
        rec = result(root, row)
        assert rec and rec["account"] == ACCOUNT and rec["status"] in ("complete", "diverged")
        assert read(dest / "trial.json") == row and rec["source"] == read(real / "inputs.json")["source_commit"]
        digest = verify_endpoint(root, row, rec, caches[v, row["topology"]])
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
                    "momentum-diagnostics.json",
                    "sign-diagnostics.json",
                    "accuracy-diagnostics.json",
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
                geo, n = diagnostics(path / "momentum-diagnostics.json", row)
                geometry[uid] = geo
                assert blocks.setdefault(v, n) == n
        records.append(
            dict(
                trial=uid,
                vocab=v,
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
    assert len(records) == 1568 and sum(r["origin"] == "historical" for r in records) == 240
    csv_file(data / "trial-ledger.csv", records)
    write(data / "inputs.json", dict(training=inputs, design=locked, manifest_sha256=file_hash(manifest)))
    accounting(root, data, records)
    payload = []
    for v, n in sorted(blocks.items()):
        p = PARAMETERS[v]
        assert p <= n * BLOCK < p + 256 * 100
        for b in BITS:
            code_bytes = n * BLOCK * b // 8
            payload.append(
                dict(
                    vocab=v,
                    bits=b,
                    parameters=p,
                    blocks=n,
                    padded_coordinates=n * BLOCK - p,
                    code_bytes=code_bytes,
                    scale_bytes=n * 4,
                    bytes_per_worker=code_bytes + n * 4,
                    effective_bits_per_coordinate=8 * (code_bytes + n * 4) / p,
                )
            )
    csv_file(data / "payload.csv", payload)
    return {r["trial"]: r for r in records}, geometry


def rates(a: np.ndarray):
    d = dict(zip(METRICS, a, strict=True))

    def ratio(x: str, y: str):
        return d[x] / d[y] if d[y] else None

    return dict(
        teacher_accuracy=ratio("teacher_correct", "teacher_nonzero"),
        weighted_teacher_accuracy=ratio("correct_abs", "teacher_abs"),
        fp32_agreement=ratio("fp32_agree", "votes"),
        weighted_fp32_agreement=ratio("fp32_agree_abs", "teacher_abs"),
        fp32_teacher_accuracy=ratio("fp32_teacher_correct", "teacher_nonzero"),
        weighted_fp32_teacher_accuracy=ratio("fp32_correct_abs", "teacher_abs"),
        tie_rate=ratio("ties", "votes"),
        fp32_tie_rate=ratio("fp32_ties", "votes"),
        kept_fraction=ratio("kept", "nonzero_local"),
        **{f"flip_rate_{b}": ratio(f"flips_{b}", f"margin_{b}") for b in BINS},
        **d,
    )


def estimate(x: np.ndarray):
    d = x[np.isfinite(x)]
    mean = float(d.mean()) if len(d) else None
    lo = hi = p = None
    if len(d) > 1 and mean is not None:
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        half = se * student.ppf(0.975, len(d) - 1)
        lo, hi = mean - half, mean + half
        p = float(student.sf(mean / se, len(d) - 1)) if se else float(mean <= 0)
    return dict(pairs=len(d), assigned=len(x), mean=mean, lo=lo, hi=hi, p=p)


def holm(rows: list[dict]):
    n = len(rows)
    limit = 0.0
    for i, rec in enumerate(sorted(rows, key=lambda x: 1.0 if x["p"] is None else x["p"])):
        p = 1.0 if rec["p"] is None else rec["p"]
        limit = min(1.0, max(limit, p * (n - i)))
        rec.update(p_holm=limit, supported=rec["pairs"] == rec["assigned"] and limit <= 0.05)


def analyze(root: Path, data: Path, ledger: dict, geom: dict):
    anchors = read(root / "momentum-inputs.json")["anchors"]
    pairs, effects, retention, descriptive, geometry, endpoints = [], [], [], [], [], []
    ceiling = []
    for v, topo in CELLS:
        dims = dict(vocab=v, topology=topo)
        loss = {}
        sums = {}
        for seed in seeds(v, topo):
            for name, rec in arms(anchors[f"{v}-{topo}"], topo, seed).items():
                uid = candidate(v, topo, rec, seed)["id"]
                record = ledger[uid]
                loss.setdefault(name, []).append(record["loss"] if record["status"] == "complete" else np.nan)
                pairs.append(dict(**dims, seed=seed, arm=name, trial=uid, status=record["status"], loss=record["loss"]))
                if uid in geom:
                    if name not in sums:
                        sums[name] = np.zeros_like(geom[uid])
                    sums[name] += geom[uid]
        loss = {k: np.array(x) for k, x in loss.items()}
        for name, x in loss.items():
            endpoints.append(dict(**dims, arm=name, **estimate(x)))
        for name, matrix in sums.items():
            for i, phase in enumerate((*PHASES, "all")):
                layer = matrix[i] if phase != "all" else matrix.sum(0)
                for j, label in enumerate((*LAYERS, "all")):
                    s = layer[j] if label != "all" else layer.sum(0)
                    geometry.append(
                        dict(
                            **dims,
                            arm=name,
                            phase=phase,
                            layer=label,
                            seeds=int(np.isfinite(loss[name]).sum()),
                            **rates(s),
                        )
                    )
        off = loss["off"]
        for scope in scopes(topo):
            cell = dict(**dims, scope=scope)
            fp = loss[f"{scope}-fp32"]
            count = loss[f"{scope}-count"]
            for label, x, y in (
                ("teacher_gain_retained", off - fp, off - loss["perfect"]),
                ("count_to_teacher_gap_closed", count - fp, count - loss["perfect"]),
            ):
                ceiling.append(dict(**cell, measure=label, **fieller(x, y)))
            sources = ["fp32", *(f"{site}-{b}" for site in SITES for b in BITS)]
            for src in sources:
                x = loss[f"{scope}-{src}"]
                for control, delta in (("ordinary", off - x), ("count", count - x)):
                    effects.append(dict(**cell, candidate=src, contrast=control, **estimate(delta)))
                if src != "fp32":
                    effects.append(
                        dict(**cell, candidate=src, contrast="retention90", **estimate((off - x) - 0.90 * (off - fp)))
                    )
                    retention.append(dict(**cell, candidate=src, **fieller(off - x, off - fp)))
            for name in ("count", "direction", *sources):
                arm = f"{scope}-{name}"
                for control in ("off", "perfect", f"{scope}-direction", f"{scope}-fp32"):
                    descriptive.append(
                        dict(**cell, candidate=arm, control=control, **estimate(loss[control] - loss[arm]))
                    )
                if scope == "pair":
                    descriptive.append(
                        dict(
                            **cell,
                            candidate=arm,
                            control=f"global-{name}",
                            **estimate(loss[f"global-{name}"] - loss[arm]),
                        )
                    )
    assert len(effects) == 156 and len(retention) == 48
    holm(effects)
    thresholds = []
    for v, t in CELLS:
        for scope in scopes(t):
            rows = {
                (r["candidate"], r["contrast"]): r["supported"]
                for r in effects
                if (r["vocab"], r["topology"], r["scope"]) == (v, t, scope)
            }
            for site in SITES:
                qualifying = [
                    b
                    for b in BITS
                    if rows["fp32", "ordinary"]
                    and all(rows[f"{site}-{b}", k] for k in ("ordinary", "count", "retention90"))
                ]
                thresholds.append(
                    dict(
                        vocab=v,
                        topology=t,
                        scope=scope,
                        site=site,
                        fp32_improves_ordinary=rows["fp32", "ordinary"],
                        supported_bits=json.dumps(qualifying),
                        lowest_supported=min(qualifying, default=None),
                    )
                )
    for name, table in (
        ("paired-seeds", pairs),
        ("teacher-gap", ceiling),
        ("endpoints", endpoints),
        ("effects", effects),
        ("retention", retention),
        ("thresholds", thresholds),
        ("descriptive", descriptive),
        ("geometry", geometry),
    ):
        csv_file(data / f"{name}.csv", table)
    return effects, descriptive, geometry


def plot(out: Path, effects: list[dict], descriptive: list[dict], geometry: list[dict]):
    out.mkdir(exist_ok=True)
    order = [(topo, scope) for topo in METHOD_ORDER if topo in ("cmp", "ring") for scope in scopes(topo)]
    for kind in ("loss", "loss-detail", "accuracy"):
        fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.6), layout="constrained", sharex=True, sharey="row")
        for i, v in enumerate((8192, 32000)):
            for j, (topo, scope) in enumerate(order):
                ax = axes[i, j]
                color = METHOD_COLORS[topo]
                es = {
                    (r["candidate"], r["contrast"]): r
                    for r in effects
                    if (r["vocab"], r["topology"], r["scope"]) == (v, topo, scope)
                }
                ds = {
                    (r["candidate"], r["control"]): r
                    for r in descriptive
                    if (r["vocab"], r["topology"], r["scope"]) == (v, topo, scope)
                }
                gs = {
                    r["arm"]: r
                    for r in geometry
                    if (r["vocab"], r["topology"], r["phase"], r["layer"]) == (v, topo, "all", "all")
                }
                for site, marker, style, label in (
                    ("message", "o", "-", "Quantized message"),
                    ("recurrent", "s", "--", "Quantized recurrence"),
                ):
                    if kind != "accuracy":
                        rr = [es[f"{site}-{b}", "ordinary"] for b in BITS]
                        y = np.array([r["mean"] if r["mean"] is not None else np.nan for r in rr])
                        lo = np.array([r["lo"] if r["lo"] is not None else np.nan for r in rr])
                        hi = np.array([r["hi"] if r["hi"] is not None else np.nan for r in rr])
                        ax.errorbar(
                            range(4),
                            y,
                            yerr=[y - lo, hi - y],
                            color=color,
                            marker=marker,
                            linestyle=style,
                            capsize=2,
                            label=label,
                        )
                    else:
                        rr = [gs.get(f"{scope}-{site}-{b}", {}) for b in BITS]
                        ax.plot(
                            range(4),
                            [100 * r.get("fp32_agreement", np.nan) for r in rr],
                            color=color,
                            marker=marker,
                            linestyle=style,
                            label=label,
                        )
                if kind != "accuracy":
                    ax.axhline(0, color="0.75", lw=0.8)
                    for name, sty, label in (
                        ("fp32", "-", "Pooled FP32 momentum"),
                        ("count", ":", "Scoped sign count"),
                    ):
                        mu = ds[f"{scope}-{name}", "off"]["mean"]
                        if mu is not None:
                            ax.axhline(mu, color="0.25", linestyle=sty, lw=1.2, label=label)
                if kind == "loss-detail":
                    ax.set_ylim(-0.025, 0.06)
                if i == 0:
                    ax.set_title(f"{METHOD_LABELS[topo]} · {'all workers' if scope == 'global' else 'neighbors'}")
                ax.set_xticks(range(4), list(BITS))
                ax.grid(axis="y", alpha=0.15)
                if j == 0:
                    ax.set_ylabel(
                        f"{v:,} vocabulary\n"
                        + ("Loss gain (nats/token)" if kind != "accuracy" else "FP32 sign agreement (%)")
                    )
                if i == 1:
                    ax.set_xlabel("Bits per momentum value")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
        save_figure(fig, out / f"{kind}-by-precision.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    ledger, geom = audit(root, data)
    effects, desc, geometry = analyze(root, data, ledger, geom)
    plot(args.out / "figures", effects, desc, geometry)
    write(
        data / "sha256.json",
        {
            str(f.relative_to(args.out)): file_hash(f)
            for f in sorted(args.out.rglob("*"))
            if f.is_file()
            and f.suffix in (".csv", ".svg", ".json", ".py")
            and f.name != "sha256.json"
            and "endpoint-audit" not in f.parts
        },
    )


if __name__ == "__main__":
    main()
