"""Tests de l'évaluation finale (make evaluate)."""

import json
from pathlib import Path

from transmobil.metrics.evaluate import collect_quantile_models, parse_junit, update_metrics


def write_scores(directory: Path, model: str, **scores: float) -> None:
    (directory / f"{model}_scores.json").write_text(json.dumps(scores))


def test_collect_quantile_models(tmp_path: Path) -> None:
    write_scores(tmp_path, "quantreg", pinball_mean=2.3, crossing_rate_before=0.0)
    write_scores(
        tmp_path,
        "lgbm",
        pinball_mean=2.2,
        crossing_rate_before=0.01,
        crossing_rate_after=0.0,
        pinball_mean_after_fix=2.1,
    )
    write_scores(tmp_path, "qrf", pinball_mean=2.4, crossing_rate_before=0.0, crossing_rate_after=0.0)
    out = collect_quantile_models(tmp_path)
    # quantreg sans correction enregistrée : taux après = taux avant
    assert out["quantreg"] == {"pinball_mean": 2.3, "crossing_rate_before": 0.0, "crossing_rate_after": 0.0}
    # lgbm : on garde la pinball après correction
    assert out["lgbm"]["pinball_mean"] == 2.1
    assert out["third"]["name"] == "qrf"


def test_collect_modele_absent(tmp_path: Path) -> None:
    write_scores(tmp_path, "lgbm", pinball_mean=2.2, crossing_rate_before=0.0)
    assert set(collect_quantile_models(tmp_path)) == {"lgbm"}


def test_parse_junit(tmp_path: Path) -> None:
    report = tmp_path / "junit.xml"
    report.write_text(
        '<testsuites><testsuite name="pytest" tests="10" failures="1" errors="1" skipped="1">'
        "</testsuite></testsuites>"
    )
    assert parse_junit(report) == {"passed": 7, "total": 10}


def test_update_metrics_garde_le_reste(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"alpha": 0.1, "quantile_models": {"lgbm": {}, "third": {}}, "tests": {}}))
    update_metrics(
        {"quantile_models": {"lgbm": {"pinball_mean": 2.1}}, "tests": {"passed": 5, "total": 5}}, path
    )
    data = json.loads(path.read_text())
    assert data["alpha"] == 0.1
    assert data["quantile_models"] == {"lgbm": {"pinball_mean": 2.1}, "third": {}}
    assert data["tests"] == {"passed": 5, "total": 5}
