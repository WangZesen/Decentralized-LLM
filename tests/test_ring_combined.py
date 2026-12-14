"""Regression checks for the matched two-group ring comparison."""

from pathlib import Path

import pytest


def test_paired_arms_and_contrasts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import ca_ring_combined_20m as study
    import report_ca_ring_combined_20m as report

    root = tmp_path / "runs" / "ca-momentum" / "combined"
    root.mkdir(parents=True)
    metadata = dict(account=study.ACCOUNT, preset="20m", baselines=[dict(vocab=32000, topology="ring")])
    common = dict(name="adamw", lr=1 / 64, weight_decay=0.05, beta1=0.95, beta2=0.9999)
    strong = dict(
        common,
        moment_scope="pair",
        moment_feedback=True,
        moment_bits=4,
        moment_targets="transformer_matrices",
        moment_first_weight=1,
        moment_second_weight=1,
    )
    weak = dict(
        strong,
        beta1=0.97,
        beta2=0.999,
        moment_targets="embedding",
        moment_first_weight=1 / 32,
        moment_second_weight=1 / 16,
    )
    prior = dict(
        training=metadata, recipes=dict(transformer_matrices=dict(tuned=strong, awc=common), embedding=dict(tuned=weak))
    )
    monkeypatch.setattr(study, "source_rows", lambda *_: prior)
    monkeypatch.setattr(study, "read", lambda _: metadata)
    recipes = study.recipes(root)
    assert recipes["strong"] == strong
    for name in ("combined", "split_local", "split_combined"):
        settings = recipes[name].copy()
        override = settings.pop("moment_embedding")
        assert settings == strong
        betas = strong if name == "combined" else weak
        assert (override["beta1"], override["beta2"]) == (betas["beta1"], betas["beta2"])
        assert (override["first_weight"], override["second_weight"]) == (
            (0, 0) if name == "split_local" else (1 / 32, 1 / 16)
        )

    offset = {"strong": 0, "combined": -1, "split_local": 1, "split_combined": -3}
    records = []
    for cohort, arm, origin, row in study.design(root):
        records.append(
            dict(
                cohort=cohort,
                arm=arm,
                seed=row["seed"],
                origin=origin,
                bytes_per_update=report.expected_payload(arm)["total_bytes_sent"],
                consensus=4,
                loss=row["seed"] + offset.get(arm, 0),
            )
        )
    assert len(records) == 224 and sum(r["origin"] is None for r in records) == 176
    assert report.expected_payload("combined")["total_bytes_sent"] == 821196800
    assert report.expected_payload("split_local")["total_bytes_sent"] == 736716800
    rows, _ = report.analyze(records[::-1], tmp_path)
    effects = {r["contrast"]: r for r in rows if r["cohort"] == "fresh"}
    assert effects["shared_vs_strong"]["wins"] == 32
    assert effects["split_vs_strong"]["mean_gain"] == 3
    assert effects["add_weak_at_split"]["mean_gain"] == 4
    assert effects["interaction"]["mean_gain"] == 3
    assert effects["change_betas_local"]["mean_gain"] == -1
    assert effects["change_betas_combined"]["mean_gain"] == 2
    with pytest.raises(AssertionError):
        report.analyze(records[1:], tmp_path)
