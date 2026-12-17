"""Évaluation finale (cible `make evaluate`) : complète metrics.json.

- quantile_models : pinball moyenne et taux de croisement avant / après correction,
  relus dans les data/predictions/*_scores.json écrits par T10-T13 ;
- tests : nombre de tests réussis / total, en relançant pytest.

Les blocs intervals.* sont écrits par `make train` (baseline) et `make calibrate`.

Utilisation (après `make train calibrate`) :
    python -m transmobil.metrics
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

PREDICTIONS_DIR = Path("data/predictions")
METRICS_PATH = Path("metrics.json")
THIRD_MODEL = "qrf"  # EF1.4 : troisième modèle retenu en T12


def model_scores(scores: dict[str, Any]) -> dict[str, float]:
    """Pinball après correction du croisement (les prédictions finales sont corrigées)."""
    return {
        "pinball_mean": scores.get("pinball_mean_after_fix", scores["pinball_mean"]),
        "crossing_rate_before": scores["crossing_rate_before"],
        "crossing_rate_after": scores.get("crossing_rate_after", scores["crossing_rate_before"]),
    }


def collect_quantile_models(predictions_dir: Path = PREDICTIONS_DIR) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model in ("quantreg", "lgbm", THIRD_MODEL):
        path = predictions_dir / f"{model}_scores.json"
        if not path.exists():
            print(f"{path} absent : lancez python -m transmobil.quantile.{model}")
            continue
        scores = model_scores(json.loads(path.read_text(encoding="utf-8")))
        if model == THIRD_MODEL:
            out["third"] = {"name": model, **scores}
        else:
            out[model] = scores
    return out


def parse_junit(path: Path) -> dict[str, int]:
    """Compte les tests d'un rapport JUnit XML de pytest."""
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is None:
        raise ValueError(f"rapport JUnit illisible : {path}")
    total = int(suite.get("tests", 0))
    failed = sum(int(suite.get(k, 0)) for k in ("failures", "errors", "skipped"))
    return {"passed": total - failed, "total": total}


def run_tests() -> dict[str, int]:
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--no-cov", f"--junitxml={report}"],
            check=False,
        )
        return parse_junit(report)


def update_metrics(updates: dict[str, Any], path: Path = METRICS_PATH) -> None:
    """Remplace les blocs de premier niveau donnés, garde le reste de metrics.json."""
    metrics = json.loads(path.read_text(encoding="utf-8"))
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(metrics.get(key), dict):
            metrics[key].update(value)
        else:
            metrics[key] = value
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    quantile_models = collect_quantile_models()
    tests = run_tests()
    update_metrics({"quantile_models": quantile_models, "tests": tests})
    print(json.dumps({"quantile_models": quantile_models, "tests": tests}, indent=2))


if __name__ == "__main__":
    main()
