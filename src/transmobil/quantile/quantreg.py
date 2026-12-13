"""Régression quantile linéaire (EF1.2, tâche T10) avec statsmodels.QuantReg.

Un modèle linéaire par quantile (7 au total). Variables :
- distance (en log), nombre d'arrêts, week-end, trafic (+ indicateur « capteur en panne ») ;
- mode, ligne, météo, événement (variables indicatrices) ;
- **splines sur l'heure** (courbe lisse, capte les deux pics de pointe) ;
- **interactions heure × mode** (le BRT ne subit pas les pointes comme le bus).

Choix important : on modélise log(durée), puis on revient en minutes avec exp().
C'est permis car les quantiles se transportent par toute fonction croissante :
quantile_tau(exp(Z)) = exp(quantile_tau(Z)). Les effets deviennent multiplicatifs
(« +30 % sous la pluie ») et les intervalles s'élargissent naturellement avec la
distance. Sur nos données, la pinball baisse d'environ 20 % par rapport à la durée brute.

Utilisation (après `python -m transmobil.data.split`) :
    python -m transmobil.quantile.quantreg
-> écrit data/predictions/quantreg_{calib,valid}.parquet (trip_id, q05..q95, duration_min)
   et affiche la pinball par quantile sur la validation (septembre).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

from transmobil.quantile.common import (
    QUANTILE_COLUMNS,
    QUANTILES,
    crossing_rate,
    pinball_table,
)

PROCESSED_DIR = Path("data/processed")
PREDICTIONS_DIR = Path("data/predictions")
DEFAULT_SAMPLE = 60_000  # lignes d'entraînement tirées au hasard (rapide, largement suffisant)
DEFAULT_SEED = 42

# Modalités codées en indicatrices (la première de chaque liste sert de référence).
CATEGORIES = {
    "mode": ["bus", "brt", "minibus"],
    "weather": ["sec", "pluie_legere", "forte_pluie"],
    "event": ["aucun", "marche", "match", "fete_religieuse"],
    "line_id": [f"L{i:02d}" for i in range(1, 16)],
}


class DesignMatrix:
    """Transforme les features de T07 en matrice numérique pour QuantReg.

    Ce qui est appris sur l'entraînement (médiane du trafic, nœuds des splines)
    est réutilisé tel quel sur calibration, validation et test : pas de fuite.
    """

    def __init__(self, n_knots: int = 7) -> None:
        self.splines = SplineTransformer(n_knots=n_knots, degree=3)
        self.traffic_median = 0.5

    def fit(self, df: pd.DataFrame) -> DesignMatrix:
        self.traffic_median = float(df["traffic_index"].median())
        self.splines.fit(self._hour(df))
        return self

    @staticmethod
    def _hour(df: pd.DataFrame) -> pd.DataFrame:
        return (df["minute_of_day"] / 60).to_frame("heure")  # 7h30 -> 7.5

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = [
            np.ones(len(df)),                                   # constante
            np.log(df["distance_km"].to_numpy(dtype=float)),
            df["n_stops"].to_numpy(dtype=float),
            df["is_weekend"].to_numpy(dtype=float),
            df["traffic_index"].fillna(self.traffic_median).to_numpy(dtype=float),
            df["traffic_missing"].to_numpy(dtype=float),
        ]
        for col, levels in CATEGORIES.items():
            values = df[col].astype(str).to_numpy()
            cols += [(values == level).astype(float) for level in levels[1:]]

        hour_splines = self.splines.transform(self._hour(df))
        mode = df["mode"].astype(str).to_numpy()
        interactions = [hour_splines * (mode == m)[:, None] for m in ("brt", "minibus")]
        # Les splines somment à 1 : on retire la dernière colonne (déjà portée par la constante).
        return np.column_stack([np.column_stack(cols), hour_splines[:, :-1], *interactions])


class QuantRegModel:
    """Sept régressions quantiles linéaires (une par niveau) sur log(durée)."""

    def __init__(self, quantiles: list[float] | None = None, max_iter: int = 5000) -> None:
        self.quantiles = quantiles or QUANTILES
        self.max_iter = max_iter
        self.design = DesignMatrix()
        self.params: dict[float, np.ndarray] = {}

    def fit(self, train: pd.DataFrame) -> QuantRegModel:
        import statsmodels.api as sm

        x = self.design.fit(train).transform(train)
        y = np.log(train["duration_min"].to_numpy(dtype=float))
        for tau in self.quantiles:
            result = sm.QuantReg(y, x).fit(q=tau, max_iter=self.max_iter)
            self.params[tau] = np.asarray(result.params)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        x = self.design.transform(df)
        columns = [f"q{round(t * 100):02d}" for t in self.quantiles]
        preds = {col: np.exp(x @ self.params[t]) for t, col in zip(self.quantiles, columns, strict=True)}
        return pd.DataFrame(preds, index=df.index)


def main(sample: int | None = DEFAULT_SAMPLE, seed: int = DEFAULT_SEED) -> None:
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    if sample and len(train) > sample:
        train = train.sample(sample, random_state=seed)
    print(f"Entraînement sur {len(train):,} trajets (mois 1 à 7)...")
    model = QuantRegModel().fit(train)

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("calib", "valid"):
        df = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
        preds = model.predict(df)
        out = pd.concat([df[["trip_id", "duration_min"]], preds[QUANTILE_COLUMNS]], axis=1)
        out.to_parquet(PREDICTIONS_DIR / f"quantreg_{split}.parquet", index=False)

        if split == "valid":
            table = pinball_table(df["duration_min"], preds)
            print("\nValidation (septembre) - pinball par quantile :")
            print(table.round(3).to_string(index=False))
            scores = {
                "pinball_mean": round(float(table["pinball"].mean()), 4),
                "pinball_by_quantile": dict(zip(table["quantile"], table["pinball"].round(4), strict=True)),
                "crossing_rate_before": round(crossing_rate(preds), 4),
            }
            (PREDICTIONS_DIR / "quantreg_scores.json").write_text(json.dumps(scores, indent=2))
            print(f"\npinball moyenne : {scores['pinball_mean']}")
            print(f"taux de croisement : {scores['crossing_rate_before']:.2%}")


if __name__ == "__main__":
    main()
