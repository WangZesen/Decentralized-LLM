"""Selection must stay within a tensor group and never depend on confirmation outcomes."""

from pathlib import Path

import pytest

from scripts.ca_adamw_study import write


def test_independent_selection_and_matched_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import ca_ring_layer_tuning_20m as tune

    base = dict(lr=1 / 64, weight_decay=0.05, beta1=tune.BETAS[0][2], beta2=tune.BETAS[1][2])
    matrix, embed = tune.TARGETS
    info = dict(vocab=32000, topology="ring", winner={"values": {"optimizer." + k: v for k, v in base.items()}})
    write(tmp_path / "inputs.json", dict(account=tune.ACCOUNT, preset="20m", baselines=[info]))
    seen = set()
    for stage in tune.STAGES:
        rows = tune.rows_for(tmp_path, stage)
        ids = {row["id"] for row in rows}
        assert len(rows) == len(ids) and ids.isdisjoint(seen)
        seen.update(ids)
        write(tmp_path / "manifests" / f"{stage}.json", rows)
        if stage == "screen":
            assert len(rows) == 108
        if stage == "confirmation":
            assert {r["seed"] for r in rows} == set(range(53, 85))
            assert sum(r["seed"] == 69 and r["values"] == dict(name="adamw", **base) for r in rows) == 1
            assert all(r["values"]["moment_targets"] == embed for r in rows if r["seed"] < 69)
            break
        for row in rows:
            params = row["values"]
            target = params["moment_targets"]
            assert params["moment_bits"] == 4 and params["moment_feedback"] and params["moment_scope"] == "pair"
            assert params["moment_first_weight"] > 0 and params["moment_second_weight"] > 0
            assert row["seed"] in (tune.SELECTION if stage == "finalists" else [42])
            initial = tune.original(tune.awc(tmp_path), target)
            if stage == "finalists" and target == matrix:
                score = float(params != initial)  # Keep the original despite poor seed 42 performance.
            else:
                score = float(params["lr"] != (1 / 32 if target == matrix else 1 / 128))
                score += float(params["beta2"] != tune.BETAS[1][1])
            write(tmp_path / "trials" / row["id"] / "outcome.json", {"status": "complete", "loss": score})

    first, second = (tune.controls(tmp_path, t) for t in tune.TARGETS)
    assert first["tuned"] == first["initial"] == first["optimizer_only"]
    assert second["tuned"]["lr"] == 1 / 128 and second["tuned"]["beta2"] == tune.BETAS[1][1]
    assert second["matched_awc"] == dict(name="adamw", **{k: second["tuned"][k] for k in base})
    assert second["optimizer_only"] == tune.original(second["matched_awc"], embed)
    for row in tune.rows_for(tmp_path, "confirmation"):
        write(tmp_path / "trials" / row["id"] / "outcome.json", {"status": "complete", "loss": -100})
    assert tune.controls(tmp_path, embed) == second
    assert tune.controls(tmp_path, matrix) == first


def test_gain_decomposition_and_cohort_separation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_ca_ring_layer_tuning_20m as report

    ledger = {}
    recipes = {}
    # Reuse the same AWC optimizer in both comparisons but change strengths only for embeddings.
    for target in report.TARGETS:
        start = dict(moment_targets=target, moment_first_weight=0.5)
        selected = dict(start, moment_first_weight=0.25) if target == "embedding" else start
        recipes[target] = dict(awc={}, initial=start, matched_awc={}, optimizer_only=start, tuned=selected)
        for role, recipe in recipes[target].items():
            for seed in report.FRESH:
                uid = report.candidate(32000, "ring", recipe, seed)["id"]
                loss = 3.6 if not recipe else 3.5
                if target == "embedding" and role == "tuned":
                    loss -= 0.02
                ledger[uid] = dict(loss=loss, trial=uid, seed=seed, target=target)
    pairs, means, effects = report.cohort_results(ledger, [], recipes, "fresh", report.FRESH)
    assert len(pairs) == 9 * 16 and len(means) == 9
    assert {row["seed"] for row in pairs}.isdisjoint(report.HISTORICAL)
    by_name = {(row["family"], row["target"]): row for row in effects}
    first = by_name["tuning", "transformer_matrices"]
    assert first["ties"] == 16 and first["p_holm"] == 1
    second = by_name["tuning", "embedding"]
    assert second["wins"] == 16 and second["mean_gain"] == pytest.approx(0.02)
    assert by_name["vs_matched", "embedding"]["mean_gain"] == pytest.approx(0.12)
    assert by_name["head_to_head", "transformer_matrices"]["mean_gain"] == pytest.approx(-0.02)
    assert by_name["optimizer_change", "embedding"]["mean_gain"] == 0
    assert by_name["strength_change", "embedding"]["mean_gain"] == second["mean_gain"]
