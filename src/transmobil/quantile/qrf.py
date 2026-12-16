"""Forêt aléatoire quantile (Quantile Regression Forest, EF1.4, tâche T12).

Principe (Meinshausen, 2006) : une forêt aléatoire classique range les trajets
d'entraînement dans des « feuilles » de trajets semblables. Pour un nouveau trajet,
on regarde dans quelles feuilles il tombe, on rassemble les durées des trajets
d'entraînement de ces feuilles, et on lit directement leurs quantiles.
Avantage : un seul modèle donne les 7 quantiles, et ils ne se croisent jamais.

Mêmes variables que LightGBM (T11), mêmes données, modèle sur log(durée).
Bibliothèque : quantile-forest (autorisée par le cahier des charges).

Utilisation (après `python -m transmobil.data.split`) :
    python -m transmobil.quantile.qrf
-> écrit data/predictions/qrf_{calib,valid}.parquet et affiche la pinball par quantile.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from transmobil.quantile.common import QUANTILE_COLUMNS, QUANTILES, crossing_rate, pinball_table
from transmobil.quantile.lgbm import prepare

PROCESSED_DIR = Path("data/processed")
PREDICTIONS_DIR = Path("data/predictions")
DEFAULT_SEED = 42

# Réglages choisis sur la validation de juillet (mois 1-6 -> 7) : des feuilles d'au moins
# 20 trajets et 70 % des variables par séparation donnaient la meilleure pinball.
DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "min_samples_leaf": 20,
    "max_features": 0.7,
}


class QRFModel:
    """Forêt aléatoire quantile sur log(durée) : les 7 quantiles en un seul modèle."""

    def __init__(self, params: dict[str, Any] | None = None, seed: int = DEFAULT_SEED) -> None:
        self.params = params or DEFAULT_PARAMS
        self.seed = seed
        self.traffic_median = 0.5
        self.forest: Any = None

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Catégories -> codes entiers fixes ; trafic manquant -> médiane d'entraînement
        (l'indicateur traffic_missing garde l'information « capteur en panne »)."""
        x = prepare(df)
        for col in x.select_dtypes("category").columns:
            x[col] = x[col].cat.codes
        x["traffic_index"] = x["traffic_index"].fillna(self.traffic_median)
        matrix: np.ndarray = x.to_numpy(dtype=float)
        return matrix

    def fit(self, train: pd.DataFrame) -> QRFModel:
        from quantile_forest import RandomForestQuantileRegressor

        self.traffic_median = float(train["traffic_index"].median())
        y = np.log(train["duration_min"].to_numpy(dtype=float))
        self.forest = RandomForestQuantileRegressor(**self.params, n_jobs=-1, random_state=self.seed)
        self.forest.fit(self._matrix(train), y)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        log_q = np.asarray(self.forest.predict(self._matrix(df), quantiles=QUANTILES))
        return pd.DataFrame(np.exp(log_q), columns=QUANTILE_COLUMNS, index=df.index)


def main(seed: int = DEFAULT_SEED) -> None:
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    print(f"Entraînement de la forêt quantile sur {len(train):,} trajets (mois 1 à 7)...")
    model = QRFModel(seed=seed).fit(train)

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("calib", "valid"):
        df = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
        preds = model.predict(df)
        out = pd.concat([df[["trip_id", "duration_min"]], preds[QUANTILE_COLUMNS]], axis=1)
        out.to_parquet(PREDICTIONS_DIR / f"qrf_{split}.parquet", index=False)

        if split == "valid":
            table = pinball_table(df["duration_min"], preds)
            print("\nValidation (septembre) - pinball par quantile :")
            print(table.round(3).to_string(index=False))
            scores = {
                "pinball_mean": round(float(table["pinball"].mean()), 4),
                "pinball_by_quantile": dict(zip(table["quantile"], table["pinball"].round(4), strict=True)),
                "crossing_rate_before": round(crossing_rate(preds), 4),
            }
            (PREDICTIONS_DIR / "qrf_scores.json").write_text(json.dumps(scores, indent=2))
            print(f"\npinball moyenne : {scores['pinball_mean']}")
            print(f"taux de croisement : {scores['crossing_rate_before']:.2%}")


if __name__ == "__main__":
    main()
