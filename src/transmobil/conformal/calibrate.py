"""Calibration conforme des 3 modèles quantiles sur août, évaluation sur septembre (T14).

Utilisation (après les modèles de T10-T13) :
    python -m transmobil.conformal
-> remplit intervals.split et intervals.cqr dans metrics.json (meilleur modèle au sens
   du score de Winkler, détail par modèle dans by_model) et écrit
   data/predictions/cqr_valid.parquet (trip_id, q05, q50, q95, lower, upper).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from transmobil.conformal.split_cqr import CQR, SplitConformal
from transmobil.metrics.intervals import coverage, coverage_by_segment, mean_width, winkler_score
from transmobil.quantile.baseline import update_metrics

PROCESSED_DIR = Path("data/processed")
PREDICTIONS_DIR = Path("data/predictions")
MODELS = ["quantreg", "lgbm", "qrf"]
ALPHA = 0.10


def interval_scores(
    y: np.ndarray, lower: np.ndarray, upper: np.ndarray, segments: pd.Series, q_hat: float
) -> dict[str, Any]:
    return {
        "coverage": round(coverage(y, lower, upper), 4),
        "mean_width": round(mean_width(lower, upper), 4),
        "winkler": round(winkler_score(y, lower, upper, ALPHA), 4),
        "q_hat": round(q_hat, 4),
        "coverage_by_mode": {
            k: round(v, 4) for k, v in coverage_by_segment(y, lower, upper, segments).items()
        },
    }


def calibrate_model(
    calib: pd.DataFrame, valid: pd.DataFrame, segments: pd.Series
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Split et CQR calibrés sur `calib`, évalués sur `valid`. Bornes basses ramenées à 0."""
    y_cal = calib["duration_min"].to_numpy(dtype=float)
    y = valid["duration_min"].to_numpy(dtype=float)
    scores: dict[str, dict[str, Any]] = {}

    split = SplitConformal(ALPHA).fit(y_cal, calib["q50"])
    lo, hi = split.predict(valid["q50"])
    scores["split"] = interval_scores(y, np.maximum(lo, 0), hi, segments, split.q_hat_)

    raw = interval_scores(y, valid["q05"].to_numpy(), valid["q95"].to_numpy(), segments, 0.0)
    scores["q05_q95_brut"] = {k: raw[k] for k in ("coverage", "mean_width", "winkler")}

    cqr = CQR(ALPHA).fit(y_cal, calib["q05"], calib["q95"])
    lo, hi = cqr.predict(valid["q05"], valid["q95"])
    lo = np.maximum(lo, 0)
    scores["cqr"] = interval_scores(y, lo, hi, segments, cqr.q_hat_)

    out = valid[["trip_id", "q05", "q50", "q95"]].assign(lower=lo, upper=hi)
    return scores, out


def main() -> None:
    modes = pd.read_parquet(PROCESSED_DIR / "valid.parquet", columns=["trip_id", "mode"])
    results: dict[str, dict[str, dict[str, Any]]] = {}
    outputs: dict[str, pd.DataFrame] = {}
    for model in MODELS:
        if not (PREDICTIONS_DIR / f"{model}_calib.parquet").exists():
            print(f"{model} : pas de prédictions (lancez python -m transmobil.quantile.{model})")
            continue
        calib = pd.read_parquet(PREDICTIONS_DIR / f"{model}_calib.parquet")
        valid = pd.read_parquet(PREDICTIONS_DIR / f"{model}_valid.parquet").merge(modes, on="trip_id")
        results[model], outputs[model] = calibrate_model(calib, valid, valid["mode"])

    if not results:
        raise SystemExit("aucun modèle quantile disponible")

    print("Validation (septembre), alpha = 0,10")
    for model, res in results.items():
        for method in ("split", "q05_q95_brut", "cqr"):
            r = res[method]
            print(
                f"  {model:8s} {method:13s} couverture {r['coverage']:.3f}  "
                f"largeur {r['mean_width']:6.2f}  Winkler {r['winkler']:7.2f}"
            )

    best = min(results, key=lambda m: results[m]["cqr"]["winkler"])
    print(f"Meilleur modèle (Winkler CQR) : {best}")
    by_model = {m: {"split": r["split"], "cqr": r["cqr"]} for m, r in results.items()}
    update_metrics("intervals", "split", {"model": best, **results[best]["split"]})
    update_metrics("intervals", "cqr", {"model": best, **results[best]["cqr"], "by_model": by_model})
    outputs[best].to_parquet(PREDICTIONS_DIR / "cqr_valid.parquet", index=False)
    print(json.dumps(results[best]["cqr"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
