"""Post hoc fixed-LR sensitivity using the teacher-enabled identity as the baseline."""

import argparse
from pathlib import Path

import numpy as np
from ca_adamw_study import CELLS, candidate, read, result
from ca_oracle_study import seeds
from ca_sign_study import FIXED, settings
from report_ca_adamw import csv_file
from report_ca_oracles import effect
from report_ca_sign import fieller


def compare(root: Path, dest: Path):
    frozen = read(root / "selected-recipes.json")
    anchors = read(root / "sign-inputs.json")["anchors"]
    rows = []
    for vocab, topo in CELLS:
        key = f"{vocab}-{topo}"
        a = anchors[key]
        q = frozen[key]["fixed"]["sign"]["q"]
        recipes = {
            "off": a["off"],
            "identity": settings(a, "sign_diagnostic", FIXED, 1.0),
            "sign": settings(a, "sign", FIXED, q),
            "zero": a["zero"],
        }
        values = {}
        for name, recipe in recipes.items():
            loss = []
            for seed in seeds(vocab, topo):
                row = candidate(vocab, topo, recipe, seed)
                receipt = result(root, row)
                if receipt is None:
                    raise ValueError(f"Missing endpoint for {row['id']}")
                loss.append(receipt.get("loss", np.nan))
            values[name] = np.asarray(loss)
        off, identity, sign, zero = (values[key] for key in ("off", "identity", "sign", "zero"))
        dx = identity - off
        finite = dx[np.isfinite(dx)]
        row = dict(
            vocab=vocab, topology=topo, q=q, max_abs_replay_difference=np.max(np.abs(finite)) if finite.size else None
        )
        for label, base, test in (("identity_minus_off", identity, off), ("identity_minus_sign", identity, sign)):
            stats = effect(base, test, False)
            row.update({f"{label}_{k}": stats[k] for k in ("pairs", "mean_gain", "lo", "hi")})
        row.update(fieller(identity - sign, identity - zero))
        rows.append(row)
    csv_file(dest, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    compare(args.root, args.csv)
