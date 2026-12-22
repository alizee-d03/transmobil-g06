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

from transmobil.conformal.aci import DRIFT, DRIFT_LINES, choose_gamma, evaluate_gammas, simulate_drift
from transmobil.conformal.mondrian import MIN_SIZE, MondrianCQR, segment_frame, segment_labels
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


def segment_coverages(
    y: np.ndarray, lower: np.ndarray, upper: np.ndarray, labels: pd.Series, min_valid: int
) -> dict[str, Any]:
    """Couverture par segment fin ; écart max - min sur les segments d'au moins `min_valid` trajets."""
    by_seg = coverage_by_segment(y, lower, upper, labels)
    counts = labels.value_counts()
    big = {k: v for k, v in by_seg.items() if counts[k] >= min_valid}
    return {
        "worst_segment_coverage": round(min(by_seg.values()), 4),
        "segment_gap": round(max(big.values()) - min(big.values()), 4),
        "coverage_by_segment": {k: round(v, 4) for k, v in by_seg.items()},
    }


def calibrate_mondrian(calib: pd.DataFrame, valid: pd.DataFrame) -> dict[str, Any]:
    """CQR simple et CQR Mondrian, comparées segment par segment sur `valid` (T16)."""
    seg_cal, seg_val = segment_frame(calib), segment_frame(valid)
    labels = segment_labels(seg_val)
    y = valid["duration_min"].to_numpy(dtype=float)
    out: dict[str, Any] = {}

    cqr = CQR(ALPHA).fit(calib["duration_min"], calib["q05"], calib["q95"])
    lo, hi = cqr.predict(valid["q05"], valid["q95"])
    out["cqr"] = segment_coverages(y, np.maximum(lo, 0), hi, labels, MIN_SIZE)

    mondrian = MondrianCQR(ALPHA).fit(calib["duration_min"], calib["q05"], calib["q95"], seg_cal)
    lo, hi = mondrian.predict(valid["q05"], valid["q95"], seg_val)
    lo = np.maximum(lo, 0)
    q, _ = mondrian.q_hat_for(seg_val)
    out["mondrian"] = {
        "coverage": round(coverage(y, lo, hi), 4),
        "mean_width": round(mean_width(lo, hi), 4),
        "winkler": round(winkler_score(y, lo, hi, ALPHA), 4),
        **segment_coverages(y, lo, hi, labels, MIN_SIZE),
        "q_hat_by_segment": {
            k: round(float(v), 4) for k, v in pd.Series(q).groupby(labels.to_numpy()).first().items()
        },
    }
    return out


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

    # T16 : Mondrian sur le meilleur modèle
    cols = ["trip_id", "mode", "is_peak", "weather"]
    calib = pd.read_parquet(PREDICTIONS_DIR / f"{best}_calib.parquet").merge(
        pd.read_parquet(PROCESSED_DIR / "calib.parquet", columns=cols), on="trip_id"
    )
    valid = pd.read_parquet(PREDICTIONS_DIR / f"{best}_valid.parquet").merge(
        pd.read_parquet(PROCESSED_DIR / "valid.parquet", columns=cols), on="trip_id"
    )
    res = calibrate_mondrian(calib, valid)
    print(
        f"\nSegments mode × pointe × météo (écart sur les segments >= {MIN_SIZE} trajets) :\n"
        f"  CQR      : pire segment {res['cqr']['worst_segment_coverage']:.3f}, "
        f"écart {res['cqr']['segment_gap']:.3f}\n"
        f"  Mondrian : pire segment {res['mondrian']['worst_segment_coverage']:.3f}, "
        f"écart {res['mondrian']['segment_gap']:.3f}, couverture {res['mondrian']['coverage']:.3f}, "
        f"largeur {res['mondrian']['mean_width']:.2f}, Winkler {res['mondrian']['winkler']:.2f}"
    )
    update_metrics(
        "intervals",
        "mondrian",
        {"model": best, **res["mondrian"], "cqr_segment_gap": res["cqr"]["segment_gap"]},
    )

    # T17 : ACI en flux sur septembre, puis sur la dérive simulée
    stream = pd.read_parquet(PREDICTIONS_DIR / f"{best}_valid.parquet").merge(
        pd.read_parquet(PROCESSED_DIR / "valid.parquet", columns=["trip_id", "departure_ts", "line_id"]),
        on="trip_id",
    )
    by_scenario = {
        "septembre": evaluate_gammas(calib, stream, ALPHA),
        "derive_simulee": evaluate_gammas(calib, simulate_drift(stream), ALPHA),
    }
    print("\nACI (couverture / largeur / pire couverture glissante 7 jours) :")
    for scenario, aci_res in by_scenario.items():
        for g, r in aci_res.items():
            print(
                f"  {scenario:15s} gamma={g:<6} {r['coverage']:.3f} / {r['mean_width']:6.2f} / "
                f"{r['rolling_7d_min_coverage']:.3f}"
            )
    gamma = choose_gamma(by_scenario["derive_simulee"])
    print(f"gamma retenu : {gamma}")
    update_metrics(
        "intervals",
        "aci",
        {
            "model": best,
            **by_scenario["derive_simulee"][gamma],
            "gamma": gamma,
            "scenario": f"dérive simulée : {', '.join(DRIFT_LINES)} x{DRIFT['factor']} "
            f"et plus variables dès le {DRIFT['start_day']} septembre",
            "by_gamma": {s: {str(g): r for g, r in res.items()} for s, res in by_scenario.items()},
        },
    )


if __name__ == "__main__":
    main()
