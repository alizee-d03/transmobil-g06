"""Baselines (EF1.1, tâche T08) : le point de comparaison de tous les autres modèles.

- Prédiction ponctuelle : moyenne historique de la durée par ligne × tranche horaire,
  calculée sur l'entraînement (mois 1-7).
- Intervalle naïf : prédiction ± 1,645 σ, avec σ l'écart-type global des résidus
  d'entraînement. Pour des résidus gaussiens, il contiendrait 90 % des trajets ; nos
  durées ont une queue droite épaisse et un bruit qui dépend de l'heure et du mode,
  donc cette largeur constante est attendue trop étroite le soir et trop large la nuit.

Utilisation (après `python -m transmobil.data.split`) :
    python -m transmobil.quantile.baseline
-> écrit data/predictions/baseline_valid.parquet et remplit intervals.naive dans metrics.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from transmobil.data.features import EVENING_PEAK, MORNING_PEAK, TARGET
from transmobil.metrics.intervals import coverage, coverage_by_segment, mean_width, winkler_score

PROCESSED_DIR = Path("data/processed")
PREDICTIONS_DIR = Path("data/predictions")
METRICS_PATH = Path("metrics.json")

ALPHA = 0.10
Z_90 = 1.645  # quantile 0,95 de la loi normale : ± 1,645 σ couvre 90 %

# Tranches horaires alignées sur les heures de pointe de features.py (7-9 h et 17-20 h).
HOUR_BINS = [5, MORNING_PEAK[0], MORNING_PEAK[1], EVENING_PEAK[0], EVENING_PEAK[1], 23]
HOUR_LABELS = ["tot", "pointe_matin", "journee", "pointe_soir", "soiree"]


def hour_band(hour: pd.Series) -> pd.Series:
    return pd.cut(hour, bins=HOUR_BINS, labels=HOUR_LABELS, right=False).astype(str)


class MeanBaseline:
    """Moyenne par ligne × tranche horaire, avec repli sur la moyenne de la ligne puis globale."""

    def fit(self, train: pd.DataFrame) -> MeanBaseline:
        y = train[TARGET]
        band = hour_band(train["hour"])
        self.cell_mean_ = y.groupby([train["line_id"], band]).mean()
        self.line_mean_ = y.groupby(train["line_id"]).mean()
        self.global_mean_ = float(y.mean())
        self.sigma_ = float(np.std(y - self._point(train), ddof=1))
        return self

    def _point(self, df: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([df["line_id"], hour_band(df["hour"])])
        point = self.cell_mean_.reindex(keys).to_numpy()
        point = np.where(np.isnan(point), df["line_id"].map(self.line_mean_).to_numpy(dtype=float), point)
        return np.where(np.isnan(point), self.global_mean_, point)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        point = self._point(df)
        half = Z_90 * self.sigma_
        return pd.DataFrame(
            {
                "trip_id": df["trip_id"].to_numpy(),
                "point": point,
                "lower": np.maximum(point - half, 0.0),  # une durée n'est jamais négative
                "upper": point + half,
            }
        )


def evaluate(y: pd.Series, preds: pd.DataFrame, segments: pd.Series) -> dict[str, Any]:
    lo, hi = preds["lower"], preds["upper"]
    return {
        "coverage": round(coverage(y, lo, hi), 4),
        "mean_width": round(mean_width(lo, hi), 4),
        "winkler": round(winkler_score(y, lo, hi, ALPHA), 4),
        "mae_point": round(float(np.mean(np.abs(y - preds["point"]))), 4),
        "coverage_by_mode": {k: round(v, 4) for k, v in coverage_by_segment(y, lo, hi, segments).items()},
    }


def update_metrics(section: str, key: str, values: dict[str, Any], path: Path = METRICS_PATH) -> None:
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metrics.setdefault(section, {})[key] = values
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    valid = pd.read_parquet(PROCESSED_DIR / "valid.parquet")
    model = MeanBaseline().fit(train)
    preds = model.predict(valid)
    scores = evaluate(valid[TARGET], preds, valid["mode"])

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    preds.assign(duration_min=valid[TARGET].to_numpy()).to_parquet(
        PREDICTIONS_DIR / "baseline_valid.parquet", index=False
    )
    update_metrics("intervals", "naive", scores)
    print(f"σ global des résidus (train) : {model.sigma_:.2f} min")
    print(json.dumps(scores, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
