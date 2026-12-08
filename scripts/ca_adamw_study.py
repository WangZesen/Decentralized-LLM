"""Generate and execute the paired C4 CA-AdamW studies from archived winning recipes."""

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

import yaml

ACCOUNT = "naiss2026-4-1026-gpu"
CELLS = [(v, t) for v in (8192, 32000) for t in ("cmp", "ring")]
STAGES = ("shadow", "screen", "boundary", "betas", "memory", "finalists", "holdout")
type Row = dict


def write(path: Path, obj: object):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path: Path):
    return json.loads(path.read_text())


def archive(root: Path, vocab: int, topology: str):
    name = f"10m-awc-8w-{topology}-512c-128bs-20tpp-lr-wd-betas-warmup4"
    if vocab == 8192:
        name += "-bpe8192-extended"
    return root.parents[1] / "r-tuning" / name


def candidate(vocab: int, topology: str, values: Row, seed: int = 42, *, shadow: bool = False):
    rec = dict(vocab=vocab, topology=topology, values=values, seed=seed, shadow=shadow)
    rec["id"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:20]
    return rec


def method(row: Row):
    return row["values"]["name"]


def result(root: Path, row: Row):
    receipt = root / "trials" / row["id"] / "outcome.json"
    return read(receipt) if receipt.exists() else None


def ranked(root: Path, rows: list[Row], seeds: list[int]):
    by_recipe = {}
    for row in rows:
        rec = row["values"]
        key = json.dumps(rec, sort_keys=True)
        if key in by_recipe:
            continue
        outcomes = [result(root, candidate(row["vocab"], row["topology"], rec, s)) for s in seeds]
        if all(o and o["status"] == "complete" for o in outcomes):
            by_recipe[key] = (mean(o["loss"] for o in outcomes), key, rec)
    return [rec for _, _, rec in sorted(by_recipe.values())]


def study_rows(root: Path, stage: str):
    rows = []
    for vocab, topo in CELLS:
        base_path = archive(root, vocab, topo)
        winner = read(base_path / "report.json")["winner"]["values"]
        base = {k.split(".")[1]: v for k, v in winner.items()}
        ordinary = dict(base, name="adamw")

        def add(values, seeds=(42,), shadow=False):
            rows.extend(candidate(vocab, topo, values, seed, shadow=shadow) for seed in seeds)

        def prior(*stages):
            return [
                r
                for s in stages
                for r in read(root / "manifests" / f"{s}.json")
                if r["vocab"] == vocab and r["topology"] == topo
            ]

        if stage == "shadow":
            add(dict(base, name="ca_adamw", ca_gamma=0.0), shadow=True)
        elif stage == "screen":
            for lr, wd, gamma in itertools.product((0.25, 0.5, 1, 2), (0.5, 1, 2), (0.0, 0.25, 0.5, 1.0)):
                recipe = dict(ordinary, lr=lr * base["lr"], weight_decay=wd * base["weight_decay"])
                if gamma:
                    recipe.update(name="ca_adamw", ca_gamma=gamma)
                add(recipe)
        elif stage == "boundary":
            for name in ("adamw", "ca_adamw"):
                arm = [r for r in prior("screen") if method(r) == name]
                best = ranked(root, arm, [42])[0]
                axes = {}
                for key in ("lr", "weight_decay"):
                    values = sorted({r["values"][key] for r in arm})
                    axes[key] = [best[key]]
                    if best[key] == values[0]:
                        axes[key].append(best[key] / 2)
                    elif best[key] == values[-1]:
                        axes[key].append(2 * best[key])
                for lr, wd in itertools.product(*axes.values()):
                    add(dict(best, lr=lr, weight_decay=wd))
        elif stage == "betas":
            from decentralized_llm.tuning.spec import TuningSpec, grid

            phase = TuningSpec.model_validate(yaml.safe_load((base_path / "spec.yaml").read_text())).phases[1]
            beta1, beta2 = ([v["value"] for v in grid(phase.search["optimizer." + b])] for b in ("beta1", "beta2"))
            for name in ("adamw", "ca_adamw"):
                arm = [r for r in prior("screen", "boundary") if method(r) == name]
                for best in ranked(root, arm, [42])[:2]:
                    for b1, b2 in itertools.product(beta1, beta2):
                        add(dict(best, beta1=b1, beta2=b2))
        elif stage == "memory":
            arm = [r for r in prior("screen", "boundary", "betas") if method(r) == "ca_adamw"]
            for best in ranked(root, arm, [42])[:2]:
                for b3, warmup in itertools.product((0.9, 0.99, 0.999), (0, 100, 300, 500)):
                    recipe = dict(best)
                    if b3 != 0.99:
                        recipe["ca_beta3"] = b3
                    if warmup != 100:
                        recipe["ca_warmup_steps"] = warmup
                    add(recipe)
        elif stage == "finalists":
            for name in ("adamw", "ca_adamw"):
                arm = [r for r in prior("screen", "boundary", "betas", "memory") if method(r) == name]
                for best in ranked(root, arm, [42])[:3]:
                    add(best, range(42, 45))
            add(ordinary, range(42, 45))
        elif stage == "holdout":
            arms = prior("finalists")
            for name in ("adamw", "ca_adamw"):
                best = ranked(root, [r for r in arms if method(r) == name], [42, 43, 44])[0]
                add(best, range(45, 53))
                if name == "ca_adamw":
                    add({k: v for k, v in dict(best, name="adamw").items() if not k.startswith("ca_")}, range(45, 53))
                    add(dict(best, ca_granularity="layer"), range(45, 53))
    return list({r["id"]: r for r in rows}.values())


def submit(root: Path, stage: str, count: int, cap: int):
    manifests = root / "manifests"
    path = manifests / f"{stage}.json"
    rows = study_rows(root, stage)
    if path.exists() and read(path) != rows:
        raise ValueError(f"{path} differs from regenerated study")
    write(path, rows)
    pending = [row for row in rows if result(root, row) is None]
    if not pending:
        return
    groups = [pending[i : i + count] for i in range(0, len(pending), count)]
    batch = manifests / f"{stage}-{time.time_ns()}.json"
    write(batch, groups)
    repository = root.parents[2]
    script = Path(__file__).resolve().with_name("ca_adamw_job.sh")
    args = [
        "sbatch",
        "--parsable",
        f"--account={ACCOUNT}",
        "--partition=gpu",
        "--nodes=1",
        "--ntasks=1",
        "--gpus-per-node=nvidia_gh200_120gb:1",
        "--cpus-per-task=16",
        "--time=00:20:00",
        f"--array=0-{len(groups) - 1}%{cap}",
        f"--job-name=ca-{stage}",
        f"--output={root}/slurm/{stage}-%A_%a.log",
        f"--chdir={repository}",
        str(script),
        str(root),
        str(batch),
    ]
    job = subprocess.check_output(args, text=True).strip().split(";")[0]
    write(
        root / "slurm" / f"{job}.json",
        dict(job=job, command=args, batch=str(batch), stage=stage, trials=len(pending), tasks=len(groups)),
    )
    print(stage, job, len(pending), "trials", len(groups), "array tasks", flush=True)


def train_trial(root: Path, row: Row):
    import torch

    from decentralized_llm.config import Config
    from decentralized_llm.runtime import NonfiniteUpdateError
    from decentralized_llm.training.loop import train

    dest = root / "trials" / row["id"]
    if result(root, row):
        return
    dest.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if result(root, row):
            return
        trial = dest / f"attempt-{len(list(dest.glob('attempt-*'))) + 1:02d}"
        raw = yaml.safe_load((archive(root, row["vocab"], row["topology"]) / "winner.yaml").read_text())
        raw["optimizer"].update(row["values"])
        raw["runtime"].update(output_dir=str(trial), seed=row["seed"])
        raw["launcher"]["environment_script"] = str(Path(__file__).resolve().with_name("ca_adamw_job.sh"))
        cfg = Config.model_validate(raw)
        write(dest / "trial.json", row)
        factory = None
        if row["shadow"]:
            from ca_adamw_shadow import ShadowBackend

            factory = ShadowBackend
        torch.cuda.reset_peak_memory_stats()
        receipt = dict(
            attempt=trial.name,
            job=os.environ["SLURM_ARRAY_JOB_ID"],
            task=os.environ["SLURM_ARRAY_TASK_ID"],
            account=os.environ.get("SLURM_JOB_ACCOUNT", ACCOUNT),
            source=Path(__file__).resolve().parents[1].name,
        )
        try:
            progress = train(cfg, backend_factory=factory)
        except NonfiniteUpdateError as exc:
            write(dest / "outcome.json", dict(receipt, status="diverged", reason=str(exc)))
            return
        validation = progress["validation"]
        assert validation["split"] == "full" and validation["validation_complete"] and math.isfinite(validation["loss"])
        assert progress["step"] == {8192: 1606, 32000: 3001}[row["vocab"]]
        assert validation["tokens"] == {8192: 205067297, 32000: 197411295}[row["vocab"]]
        if row["shadow"]:
            assert (trial / "shadow.npz").is_file()
        write(
            dest / "outcome.json",
            dict(
                receipt,
                status="complete",
                loss=validation["loss"],
                peak_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved(),
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["submit", "worker", "trial"])
    parser.add_argument("root", type=Path)
    parser.add_argument("argument")
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--cap", type=int, default=32)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "submit":
        if args.argument not in STAGES:
            raise ValueError("unknown stage")
        submit(root, args.argument, args.group, args.cap)
    elif args.action == "worker":
        failures = []
        for row in read(Path(args.argument))[int(os.environ["SLURM_ARRAY_TASK_ID"])]:
            proc = subprocess.run([sys.executable, __file__, "trial", str(root), json.dumps(row)])
            if proc.returncode:
                failures.append(row["id"])
        if failures:
            raise RuntimeError(f"failed trials {failures}")
    else:
        train_trial(root, json.loads(args.argument))


if __name__ == "__main__":
    main()
