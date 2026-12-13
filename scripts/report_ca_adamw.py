"""Rebuild CA-AdamW diagnostics and paired estimates from full-validation artifacts."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ca_adamw_study import ACCOUNT, CELLS, STAGES, candidate, ranked, read, result, write
from matplotlib.figure import Figure
from report_style import METHOD_COLORS, METHOD_LABELS, METHOD_ORDER


def save_figure(figure: Figure, path: Path):
    with matplotlib.rc_context({"svg.hashsalt": "ca-adamw-study"}):
        figure.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(figure)


def csv_file(path: Path, rows: list[dict]):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_dir(root: Path, row: dict):
    receipt = result(root, row)
    if receipt is None or receipt["status"] != "complete":
        raise ValueError(f"missing successful run {row['id']}")
    return root / "trials" / row["id"] / receipt["attempt"]


def rank_correlations(left: np.ndarray, right: np.ndarray):
    def midranks(values: np.ndarray):
        _, positions, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (counts.cumsum() - (counts - 1) / 2)[positions]

    a, b = (np.apply_along_axis(midranks, -1, x) for x in (left, right))
    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean(axis=-1, keepdims=True)
    divisor = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    return np.divide((a * b).sum(-1), divisor, out=np.full_like(divisor, np.nan), where=divisor > 0)


def diagnostics(root: Path, out: Path):
    summaries, layers = [], []
    for row in read(root / "manifests/shadow.json"):
        with np.load(run_dir(root, row) / "shadow.npz", allow_pickle=False) as data:
            steps, labels = data["step"], data["layer"]
            warm = round(({8192: 5262528, 32000: 9833664}[row["vocab"]]) * 4 / 65536)
            total = {8192: 1606, 32000: 3001}[row["vocab"]]
            windows = {
                "warmup": (0, warm),
                "cosine": (warm, 0.9 * total),
                "last 10%": (0.9 * total, total),
                "after correction warmup": (100, total),
            }
            for window, (start, end) in windows.items():
                sample = (steps > start) & (steps <= end)
                ratio = data["ratio"][sample]
                oracle = data["oracle"][sample, None, :]
                ca = data["multiplier"][sample]
                temporal = data["temporal"][sample]
                ids = dict(vocab=row["vocab"], topology=row["topology"], window=window)
                correlations, temporal_correlations = [], []
                for layer in dict.fromkeys(labels):
                    idx = labels == layer
                    target = oracle[:, :, idx]
                    r = rank_correlations(ca[:, :, idx], target)
                    rt = rank_correlations(temporal[:, :, idx], target)
                    correlations.extend(r[np.isfinite(r)].tolist())
                    temporal_correlations.extend(rt[np.isfinite(rt)].tolist())
                    layers.append(
                        dict(
                            **ids,
                            layer=layer,
                            coordinates=int(idx.sum()),
                            spearman=float(np.nanmedian(r)),
                            temporal_spearman=float(np.nanmedian(rt)),
                            mae_log=float(np.abs(np.log(ca[:, :, idx]) - np.log(target)).mean()),
                            saturated=float((ratio[:, :, idx] >= 1).mean()),
                            ca_p10=float(np.quantile(ca[:, :, idx], 0.1)),
                            ca_p50=float(np.median(ca[:, :, idx])),
                            ca_p90=float(np.quantile(ca[:, :, idx], 0.9)),
                            oracle_p10=float(np.quantile(target, 0.1)),
                            oracle_p50=float(np.median(target)),
                            oracle_p90=float(np.quantile(target, 0.9)),
                        )
                    )
                summaries.append(
                    dict(
                        **ids,
                        coordinates=len(labels),
                        observations=int(sample.sum()),
                        modeled_C=float(data["calibration"]),
                        empirical_C=float(data["residual2"][sample].sum() / data["spatial_var"][sample].sum()),
                        spearman=float(np.median(correlations)),
                        temporal_spearman=float(np.median(temporal_correlations)),
                        mae_log=float(np.abs(np.log(ca) - np.log(oracle)).mean()),
                        temporal_mae_log=float(np.abs(np.log(temporal) - np.log(oracle)).mean()),
                        sqrt_workers_mae_log=float(np.abs(math.log(8**0.5) - np.log(oracle)).mean()),
                        empirical_C_before_final=float(
                            data["residual2"][sample & (steps < total)].sum()
                            / data["spatial_var"][sample & (steps < total)].sum()
                        ),
                        unit_mae_log=float(np.abs(np.log(oracle)).mean()),
                        saturated=float((ratio >= 1).mean()),
                        oracle_above_bound=float((oracle > 8**0.5).mean()),
                        ca_median=float(np.median(ca)),
                        oracle_median=float(np.median(oracle)),
                    )
                )
    csv_file(out / "shadow-summary.csv", summaries)
    csv_file(out / "shadow-layers.csv", layers)
    return summaries


def archived_references(root: Path, out: Path):
    references = []
    inputs = root.parents[1] / "r-tuning"
    summary = inputs / "_launch" / "extended-search-report-20261207" / "extended-search-winners.csv"
    with summary.open() as stream:
        for record in csv.DictReader(stream):
            report = read(inputs / record["study"] / "report.json")
            winner = report["winner"]
            row = dict(
                vocab=int(record["vocabulary"]),
                topology={"Synchronous": "sync", "Complete": "cmp", "Ring": "ring"}[record["training"]],
                method=record["policy"],
                study=record["study"],
                mean=winner["mean_loss"],
                **{f"seed{s['seed']}": s["loss"] for s in winner["seeds"]},
            )
            assert abs(float(record["mean"]) - winner["mean_loss"]) < 1e-10
            references.append(row)
    cross = root.parents[1] / "r-analysis" / "1207_local-clip" / "cross-confirmation" / "summary.json"
    for vocab, analysis in read(cross).items():
        for key in ("local-winner-in-global", "local-winner-in-local"):
            cell = analysis["cells"][key]
            references.append(
                dict(
                    vocab=int(vocab),
                    topology="sync",
                    method="Packed " + key,
                    study=str(cross.relative_to(root.parents[1])),
                    mean=cell["mean"],
                    **{f"seed{s}": v for s, v in zip(range(42, 45), cell["seeds_42_43_44"], strict=True)},
                )
            )
    references.sort(key=lambda r: (r["vocab"], METHOD_ORDER.index(r["topology"])))
    csv_file(out / "archived-references.csv", references)
    return references


def verify_endpoint(root: Path, row: dict, receipt: dict, expected: dict, *, expected_steps: int | None = None):
    """Match the logged execution, data and final evaluation to the frozen candidate."""
    path = root / "trials" / row["id"] / receipt["attempt"]
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    sync = row["topology"] == "sync"
    assert cfg["runtime"]["seed"] == row["seed"]
    assert cfg["runtime"]["training_backend"] == ("distributed" if sync else "packed")
    assert cfg["runtime"]["execution_backend"] == "gh200"
    assert all(cfg["optimizer"][k] == v for k, v in row["values"].items())
    assert cfg["optimizer"]["grad_clip"] == 1 and cfg["training"]["tokens_per_parameters"] == 20
    if sync:
        assert cfg["distributed"]["mode"] == "ddp" and cfg["optimizer"]["name"] == "adamw"
    else:
        assert cfg["distributed"]["scheme"] == "awc" and cfg["distributed"]["error_feedback_gamma"] == 0
        assert cfg["distributed"]["topology"] == {"cmp": "complete", "ring": "one_peer_ring"}[row["topology"]]
    assert cfg["model"]["vocab_size"] == row["vocab"] and cfg["model"]["context_length"] == 512
    assert cfg["training"]["batch_tokens"] == 65536 and cfg["lr_schedule"]["warmup_tokens_per_parameters"] == 4
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    run = next(e for e in events if e["event"] == "run")
    assert (
        run["cache"] == expected["cache"] and run["world_size"] == (1 if sync else 8) and run["physical_gpu_count"] == 1
    )
    assert run["initialization"] == "shared_seed_v1" and run["sampling"]["data_reuse_factor"] == 1
    steps = expected_steps if expected_steps is not None else {8192: 1606, 32000: 3001}[row["vocab"]]
    assert run["sampling"]["unique_training_tokens"] == steps * cfg["training"]["batch_tokens"]
    if not sync:
        assert next(e for e in events if e["event"] == "execution")["policy"]["update_capture"]
    if receipt["status"] == "complete":
        result_record = read(path / "result.json")
        val = result_record["validation"]
        assert val["split"] == "full" and val["validation_complete"] and val["loss"] == receipt["loss"]
        assert val["tokens"] == {8192: 205067297, 32000: 197411295}[row["vocab"]]
        assert result_record["step"] == steps
        assert 512 * result_record["cursor"] == run["sampling"]["unique_training_tokens"]
    else:
        assert any(e.get("event") == "failure" and e.get("kind") == "nonfinite_update" for e in events)
    return run["environment"]["source_sha256"]


def repeatability(root: Path, out: Path):
    rows = []
    for vocab, topo in CELLS:
        shadow = next(r for r in read(root / "manifests/shadow.json") if (r["vocab"], r["topology"]) == (vocab, topo))
        plain = {k: v for k, v in shadow["values"].items() if not k.startswith("ca_")} | {"name": "adamw"}
        configurations = {
            "AWC screen": candidate(vocab, topo, plain),
            "AWC repeat": candidate(vocab, topo, plain, repeat=True),
            "CA strength zero": candidate(vocab, topo, shadow["values"], repeat=True),
            "CA shadow": shadow,
        }
        for mode, trial in configurations.items():
            detail = detailed(root, trial)
            rows.append(dict(vocab=vocab, topology=topo, mode=mode, seed=42, **detail))
    csv_file(out / "repeatability.csv", rows)
    return rows


def slurm_audit(root: Path, out: Path):
    ids = {read(p)["job"] for p in (root / "slurm").glob("*.json")}
    checks = root / "check-jobs.json"
    if checks.exists():
        ids.update(read(checks)["jobs"])
    fields = ["job", "name", "account", "state", "resources", "elapsed_seconds", "exit_code"]
    command = [
        "sacct",
        "-nXP",
        "-j",
        ",".join(sorted(ids)),
        "-o",
        "JobID%55,JobName%55,Account%55,State%25,AllocTRES%180,ElapsedRaw,ExitCode",
    ]
    rows = [
        dict(zip(fields, line.split("|"), strict=True))
        for line in subprocess.check_output(command, text=True).splitlines()
        if line.strip()
    ]
    assert all(r["account"] == ACCOUNT and "gres/gpu=1" in r["resources"] for r in rows)
    assert ids == {r["job"].split("_")[0] for r in rows}
    states = {r["job"]: r["state"] for r in rows}
    for path in (root / "trials").glob("*/outcome.json"):
        rec = read(path)
        key = f"{rec['job']}_{rec['task']}"
        assert key in states, f"missing Slurm task {key}"
    csv_file(out / "slurm-jobs.csv", rows)


def check_calibration(root: Path, out: Path):
    from ca_adamw_study import archive

    from decentralized_llm.algorithms.ca_adamw import calibration
    from decentralized_llm.algorithms.topology import peer_for
    from decentralized_llm.tuning.spec import Phase, grid

    betas = set()
    for vocab, topo in CELLS:
        report = read(archive(root, vocab, topo) / "report.json")
        phase = Phase.model_validate(report["phases"][1]["definition"])
        betas.update(p["value"] for p in grid(phase.search["optimizer.beta1"]))
        betas.add(report["winner"]["values"]["optimizer.beta1"])
    peers = [[peer_for(w, 8, "one_peer_ring", phase) for w in range(8)] for phase in range(2)]
    rows = []
    for j, beta in enumerate(sorted(betas)):
        rng = np.random.default_rng(413254 + j)
        z = rng.normal(size=(8, 1024))
        x = np.zeros_like(z)
        energy = np.zeros((2, 8))
        for step in range(3600):
            mixed = (x + x[peers[step % 2]]) * 0.5
            if step >= 600:
                energy[step % 2] += ((x - mixed) ** 2).mean(axis=1) / 1500
            x = mixed - z
            z = beta * z + math.sqrt(1 - beta**2) * rng.normal(size=z.shape)
        target = calibration(8, "one_peer_ring", beta)
        for phase in range(2):
            for worker, empirical in enumerate(energy[phase]):
                rows.append(
                    dict(
                        beta1=beta,
                        phase=phase,
                        worker=worker,
                        modeled_C=target,
                        empirical_C=float(empirical),
                        relative_error=float(empirical / target - 1),
                    )
                )
        assert np.allclose(energy, target, rtol=0.04)
    csv_file(out / "ring-calibration.csv", rows)


def detailed(root: Path, row: dict):
    path = run_dir(root, row)
    receipt = read(path.parent / "outcome.json")
    r = read(path / "result.json")
    assert r["validation"]["loss"] == receipt["loss"] and r["validation"]["validation_complete"]
    epochs = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    assert len(epochs) == 40 and epochs[19]["epoch"] == 20
    return dict(
        loss=receipt["loss"],
        tokens_s=r["cursor"] * 512 / r["training_seconds"],
        peak_gib=receipt["peak_bytes"] / 2**30,
        consensus_mid=epochs[19]["consensus_error"],
        consensus_final=r["validation"]["consensus_error"],
        trial=row["id"],
    )


def paired(gain: np.ndarray):
    n = len(gain)
    estimate = float(gain.mean())
    if n != 8:
        raise ValueError("the paired comparison requires all eight frozen holdout seeds")
    # Two-sided 95% Student interval for the eight independent paired differences (7 df).
    radius = 2.3646242515927844 * float(gain.std(ddof=1)) / math.sqrt(n)
    return dict(
        gain=estimate,
        low=estimate - radius,
        high=estimate + radius,
        wins=int((gain > 0).sum()),
        perplexity_reduction_pct=100 * (1 - math.exp(-estimate)),
    )


def finalist_table(root: Path, out: Path, manifests: dict):
    table = []
    for vocab, topo in CELLS:
        arm = [r for r in manifests["finalists"] if r["vocab"] == vocab and r["topology"] == topo and r["seed"] == 42]
        for name in ("adamw", "ca_adamw"):
            candidates = [r for r in arm if r["values"]["name"] == name]
            for rank, recipe in enumerate(ranked(root, candidates, [42, 43, 44]), 1):
                losses = {
                    f"seed{s}": read(run_dir(root, candidate(vocab, topo, recipe, s)) / "result.json")["validation"][
                        "loss"
                    ]
                    for s in (42, 43, 44)
                }
                table.append(
                    dict(
                        vocab=vocab,
                        topology=topo,
                        method=name,
                        rank=rank,
                        mean=mean(losses.values()),
                        **losses,
                        recipe=json.dumps(recipe, sort_keys=True),
                    )
                )
    csv_file(out / "finalist-rankings.csv", table)


def equal_training_time(root: Path, ordinary: dict, ca: dict):
    curves = []
    for row in (ordinary, ca):
        path = run_dir(root, row)
        epochs = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        times = np.cumsum([e["train_seconds"] for e in epochs])
        losses = [e["loss"] for e in epochs]
        assert len(losses) == 40 and np.all(np.diff(times) > 0)
        curves.append((times, losses))
    common_time = min(times[-1] for times, _ in curves)
    a, c = (np.interp(common_time, times, losses) for times, losses in curves)
    return dict(
        vocab=ca["vocab"],
        topology=ca["topology"],
        seed=ca["seed"],
        training_seconds=float(common_time),
        awc_subset_loss=float(a),
        ca_subset_loss=float(c),
        gain=float(a - c),
        same_tokens_subset_gain=float(curves[0][1][-1] - curves[1][1][-1]),
        awc_epochs=float(np.interp(common_time, curves[0][0], np.arange(1, 41))),
        ca_epochs=float(np.interp(common_time, curves[1][0], np.arange(1, 41))),
    )


def analyze(root: Path, out: Path):
    from decentralized_llm.runtime import source_digest

    manifests = {s: read(root / "manifests" / f"{s}.json") for s in STAGES}
    finalist_table(root, out, manifests)
    winners, individual, effects, performance = [], [], [], []
    equal_time, equal_summary = [], []
    for vocab, topo in CELLS:
        finalists = [r for r in manifests["finalists"] if r["vocab"] == vocab and r["topology"] == topo]
        best = {
            n: ranked(root, [r for r in finalists if r["values"]["name"] == n], [42, 43, 44])[0]
            for n in ("adamw", "ca_adamw")
        }
        config_dir = out / "configs"
        config_dir.mkdir(exist_ok=True)
        for name, recipe in best.items():
            first = candidate(vocab, topo, recipe, 45)
            cfg = yaml.safe_load((run_dir(root, first) / "config.yaml").read_text())
            filename = f"{vocab}-{topo}-{name}"
            cfg["runtime"]["output_dir"] = str(root.parent / "replays" / filename)
            cfg["launcher"]["environment_script"] = str(root.parents[2] / "scripts/environment.sh")
            (config_dir / f"{filename}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        recipes = {
            "Tuned AWC": best["adamw"],
            "CA": best["ca_adamw"],
            "CA recipe, correction off": {
                k: v for k, v in dict(best["ca_adamw"], name="adamw").items() if not k.startswith("ca_")
            },
            "Layer CA": dict(best["ca_adamw"], ca_granularity="layer"),
        }
        losses = {}
        for arm, recipe in recipes.items():
            observations = []
            for seed in range(45, 53):
                row = candidate(vocab, topo, recipe, seed)
                assert row in manifests["holdout"]
                obs = detailed(root, row)
                individual.append(dict(vocab=vocab, topology=topo, arm=arm, seed=seed, **obs))
                observations.append(obs)
            losses[arm] = np.array([r["loss"] for r in observations])
            performance.append(
                dict(
                    vocab=vocab,
                    topology=topo,
                    arm=arm,
                    **{k: mean(r[k] for r in observations) for k in observations[0] if k != "trial"},
                )
            )
            winners.append(dict(vocab=vocab, topology=topo, arm=arm, recipe=recipe))
        matched_times = [
            equal_training_time(
                root, candidate(vocab, topo, best["adamw"], seed), candidate(vocab, topo, best["ca_adamw"], seed)
            )
            for seed in range(45, 53)
        ]
        equal_time.extend(matched_times)
        endpoint = paired(np.array([r["same_tokens_subset_gain"] for r in matched_times]))
        equal_summary.append(
            dict(
                vocab=vocab,
                topology=topo,
                **paired(np.array([r["gain"] for r in matched_times])),
                same_tokens_subset_gain=endpoint["gain"],
                same_tokens_subset_low=endpoint["low"],
                same_tokens_subset_high=endpoint["high"],
                awc_epochs=mean(r["awc_epochs"] for r in matched_times),
                ca_epochs=mean(r["ca_epochs"] for r in matched_times),
            )
        )
        for arm in recipes:
            if arm != "CA":
                effects.append(
                    dict(
                        vocab=vocab,
                        topology=topo,
                        comparison=arm,
                        ca_loss=float(losses["CA"].mean()),
                        comparator_loss=float(losses[arm].mean()),
                        **paired(losses[arm] - losses["CA"]),
                    )
                )
    csv_file(out / "equal-training-time.csv", equal_time)
    csv_file(out / "equal-training-time-summary.csv", equal_summary)
    csv_file(out / "paired-seeds.csv", individual)
    csv_file(out / "paired-effects.csv", effects)
    csv_file(out / "performance.csv", performance)
    write(out / "selected-recipes.json", winners)
    stage_membership = defaultdict(list)
    unique = {}
    for s, rows in manifests.items():
        for r in rows:
            stage_membership[r["id"]].append(s)
            unique[r["id"]] = r
    inputs = read(root / "inputs.json")
    pinned_digest = source_digest(root / "source" / inputs["source_commit"] / "src/decentralized_llm")
    expected = {(b["vocab"], b["topology"]): b for b in inputs["baselines"]}
    trials = []
    for r in unique.values():
        o = result(root, r)
        assert o and o["account"] == ACCOUNT and o["status"] in ("complete", "diverged")
        assert o["source"] == inputs["source_commit"]
        digest = verify_endpoint(root, r, o, expected[r["vocab"], r["topology"]])
        assert digest == pinned_digest, f"source mismatch for trial {r['id']}"
        trial_dir = root / "trials" / r["id"]
        attempt_dir = trial_dir / o["attempt"]
        artifacts = {
            "outcome": trial_dir / "outcome.json",
            "config": attempt_dir / "config.yaml",
            "metrics": attempt_dir / "metrics.jsonl",
            "events": attempt_dir / "events.jsonl",
            "result": attempt_dir / "result.json",
            "shadow": attempt_dir / "shadow.npz",
        }
        hashes = {}
        for label, path in artifacts.items():
            hashes[f"{label}_sha256"] = ""
            if path.exists():
                with path.open("rb") as stream:
                    hashes[f"{label}_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        trials.append(
            dict(
                id=r["id"],
                vocab=r["vocab"],
                topology=r["topology"],
                seed=r["seed"],
                stages=",".join(stage_membership[r["id"]]),
                settings=json.dumps(r["values"], sort_keys=True),
                status=o["status"],
                loss=o.get("loss"),
                source=o["source"],
                source_sha256=digest,
                **hashes,
                job=o["job"],
                task=o["task"],
                attempt=o["attempt"],
            )
        )
    csv_file(out / "trials.csv", trials)
    return effects, performance, winners, trials


def plot_effects(out: Path, effects: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True, sharey=True, layout="constrained")
    variants = ["Tuned AWC", "CA recipe, correction off", "Layer CA"]
    for ax, vocab in zip(axes, (8192, 32000), strict=True):
        ax.axvline(0, color="0.5", lw=1)
        for topo, offset in zip([m for m in METHOD_ORDER if m in ("cmp", "ring")], (-0.1, 0.1), strict=True):
            rows = [
                next(r for r in effects if r["vocab"] == vocab and r["topology"] == topo and r["comparison"] == v)
                for v in variants
            ]
            mid = np.array([r["gain"] for r in rows])
            ax.errorbar(
                mid,
                np.arange(len(rows)) + offset,
                xerr=[mid - [r["low"] for r in rows], [r["high"] for r in rows] - mid],
                fmt="o",
                capsize=3,
                color=METHOD_COLORS[topo],
                label=METHOD_LABELS[topo],
            )
        ax.set_title(f"{vocab:,} vocabulary")
        ax.set_yticks(range(3), variants)
        ax.set_xlabel("Comparator loss − CA loss (nats/token)")
        ax.locator_params(axis="x", nbins=5)
        ax.grid(axis="x", alpha=0.22)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    save_figure(fig, out / "paired-effects.svg")


def plot_shadow(out: Path, summary: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    windows = ["warmup", "cosine", "last 10%"]
    for ax, vocab in zip(axes, (8192, 32000), strict=True):
        ax.axhline(0, color="0.5", lw=1)
        for topo in (m for m in METHOD_ORDER if m in ("cmp", "ring")):
            rows = [
                next(r for r in summary if r["vocab"] == vocab and r["topology"] == topo and r["window"] == w)
                for w in windows
            ]
            for metric, label, style in (("spearman", "Spatial", "-o"), ("temporal_spearman", "Temporal", "--^")):
                ax.plot(
                    range(3),
                    [r[metric] for r in rows],
                    style,
                    color=METHOD_COLORS[topo],
                    ms=5,
                    label=f"{METHOD_LABELS[topo]} · {label.lower()}",
                )
        ax.set_title(f"{vocab:,} vocabulary")
        ax.set_xticks(range(3), ["LR warmup", "Middle decay", "Final 10%"])
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Median within-layer Spearman correlation")
    axes[1].legend(frameon=False, fontsize=8)
    save_figure(fig, out / "shadow-correlations.svg")


def plot_screen(root: Path, out: Path):
    screen = read(root / "manifests/screen.json")
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    summary = []
    for ax, (vocab, topo) in zip(axes.flat, CELLS, strict=True):
        cells = [r for r in screen if r["vocab"] == vocab and r["topology"] == topo]
        rates = sorted({r["values"]["lr"] for r in cells})
        strengths = sorted({r["values"].get("ca_gamma", 0) for r in cells})
        matrix = np.full((len(rates), len(strengths)), np.nan)
        for i, lr in enumerate(rates):
            for j, gamma in enumerate(strengths):
                options = [
                    (result(root, r), r)
                    for r in cells
                    if r["values"]["lr"] == lr and r["values"].get("ca_gamma", 0) == gamma
                ]
                completed = [(o["loss"], r) for o, r in options if o and o["status"] == "complete"]
                if completed:
                    loss, winner = min(completed, key=lambda item: item[0])
                    matrix[i, j] = loss
                    summary.append(
                        dict(
                            vocab=vocab,
                            topology=topo,
                            lr=lr,
                            gamma=gamma,
                            loss=loss,
                            decay=winner["values"]["weight_decay"],
                            trial=winner["id"],
                        )
                    )
        excess = matrix - np.nanmin(matrix)
        ax.imshow(excess, vmin=0, vmax=0.08, cmap="Blues", aspect="auto")
        for (i, j), val in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{val:.3f}" if np.isfinite(val) else "diverged",
                ha="center",
                va="center",
                color="white" if excess[i, j] > 0.045 else "black",
                fontsize=9,
            )
        ax.set_title(f"{vocab:,} · {METHOD_LABELS[topo]}", color=METHOD_COLORS[topo])
        ax.set_yticks(range(len(rates)), [f"1/{round(1 / lr)}" for lr in rates])
        ax.set_xticks(range(len(strengths)), [f"{g:g}" for g in strengths])
        ax.set_xlabel("Correction strength")
        ax.set_ylabel("Peak LR")
    save_figure(fig, out / "lr-strength-screen.svg")
    csv_file(out / "lr-strength-screen.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--shadow-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--slurm-audit", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output or root.parent / "results"
    out.mkdir(exist_ok=True)
    if args.calibration_only:
        check_calibration(root, out)
        return
    if args.slurm_audit:
        slurm_audit(root, out)
    archived_references(root, out)
    plot_shadow(out, diagnostics(root, out))
    if not args.shadow_only:
        effects, _, _, _ = analyze(root, out)
        plot_effects(out, effects)
        plot_screen(root, out)
        repeatability(root, out)


if __name__ == "__main__":
    main()
