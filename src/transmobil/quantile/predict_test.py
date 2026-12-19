"""Prédictions sur le jeu de test caché (tâche T22) -> predictions.csv.

Format imposé : trip_id, q05, q50, q95, lower, upper.

Chaîne complète :
1. test_cache.csv (variables sans la cible) -> validation du schéma (T05) -> features (T07) ;
2. LightGBM quantile (T11), réentraîné sur les mois 1-7 avec les paramètres journalisés
   dans config/lgbm_best_params.json -> q05 ... q95 ;
3. correction du croisement par tri (T13) ;
4. CQR d'Alizée (T14), calibrée sur août avec data/predictions/lgbm_calib.parquet
   -> lower = q05 - Q, upper = q95 + Q (lower ramené à 0 au minimum).

Utilisation (après split, lgbm et crossing) :
    python -m transmobil.quantile.predict_test --rehearsal   # répétition sur septembre
    python -m transmobil.quantile.predict_test               # le 18/12, avec data/raw/test_cache.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from transmobil.conformal.split_cqr import CQR
from transmobil.data.features import build_features
from transmobil.data.ingestion import load_trips, validate_trips
from transmobil.quantile.crossing import fix_crossing
from transmobil.quantile.lgbm import BEST_PARAMS_PATH, LGBMQuantileModel

PROCESSED_DIR = Path("data/processed")
PREDICTIONS_DIR = Path("data/predictions")
DEFAULT_INPUT = Path("data/raw/test_cache.csv")
DEFAULT_OUTPUT = Path("predictions.csv")
ALPHA = 0.10
OUTPUT_COLUMNS = ["trip_id", "q05", "q50", "q95", "lower", "upper"]


def make_predictions(test: pd.DataFrame, model: LGBMQuantileModel, cqr: CQR) -> pd.DataFrame:
    """Applique features -> quantiles -> tri -> CQR. Garde l'ordre des trajets du fichier."""
    features = build_features(test)
    quantiles = fix_crossing(model.predict(features))
    lower, upper = cqr.predict(quantiles["q05"].to_numpy(), quantiles["q95"].to_numpy())
    return pd.DataFrame(
        {
            "trip_id": features["trip_id"].to_numpy(),
            "q05": quantiles["q05"].to_numpy(),
            "q50": quantiles["q50"].to_numpy(),
            "q95": quantiles["q95"].to_numpy(),
            "lower": np.maximum(lower, 0.0),  # une durée n'est jamais négative
            "upper": upper,
        }
    )


def check_predictions(preds: pd.DataFrame, expected_ids: pd.Series) -> None:
    """Contrôles avant envoi : format exact, un trajet par ligne, valeurs cohérentes."""
    problems = []
    if list(preds.columns) != OUTPUT_COLUMNS:
        raise ValueError(
            f"predictions.csv invalide : colonnes {list(preds.columns)} au lieu de {OUTPUT_COLUMNS}"
        )
    if len(preds) != len(expected_ids) or set(preds["trip_id"]) != set(expected_ids):
        problems.append("les trip_id ne correspondent pas à ceux du fichier de test")
    if preds["trip_id"].duplicated().any():
        problems.append("trip_id en double")
    if preds[OUTPUT_COLUMNS[1:]].isna().any().any():
        problems.append("valeurs manquantes")
    if (preds["lower"] > preds["upper"]).any():
        problems.append("lower > upper")
    if (preds["lower"] < 0).any():
        problems.append("lower négatif")
    if problems:
        raise ValueError("predictions.csv invalide : " + " ; ".join(problems))


def fit_pipeline() -> tuple[LGBMQuantileModel, CQR]:
    """Réentraîne LightGBM (mois 1-7, paramètres journalisés) et calibre la CQR sur août."""
    params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))["best_params"]
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    print(f"Entraînement LightGBM sur {len(train):,} trajets (mois 1 à 7)...")
    model = LGBMQuantileModel(params).fit(train)

    calib = pd.read_parquet(PREDICTIONS_DIR / "lgbm_calib.parquet")
    cqr = CQR(alpha=ALPHA).fit(
        calib["duration_min"].to_numpy(), calib["q05"].to_numpy(), calib["q95"].to_numpy()
    )
    print(f"CQR calibrée sur {len(calib):,} trajets d'août : Q = {cqr.q_hat_:.3f} min")
    return model, cqr


def main(
    input_path: Path = DEFAULT_INPUT, output_path: Path = DEFAULT_OUTPUT, rehearsal: bool = False
) -> None:
    if rehearsal:
        trips = load_trips()
        september = trips[trips["departure_ts"].dt.month == 9]
        truth = september[["trip_id", "duration_min"]]
        test = september.drop(columns=["duration_min", "arrival_ts"])
        output_path = PREDICTIONS_DIR / "rehearsal_predictions.csv"
        print(f"Répétition : septembre comme faux jeu de test ({len(test):,} trajets)")
    else:
        test = pd.read_csv(input_path, parse_dates=["departure_ts"])
        print(f"Jeu de test : {input_path} ({len(test):,} trajets)")

    test = validate_trips(test)
    model, cqr = fit_pipeline()
    preds = make_predictions(test, model, cqr)
    check_predictions(preds, test["trip_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(output_path, index=False)
    print(f"\n{output_path} écrit : {len(preds):,} lignes, colonnes {OUTPUT_COLUMNS}")
    print(f"Largeur moyenne de [lower, upper] : {(preds['upper'] - preds['lower']).mean():.1f} min")

    if rehearsal:
        merged = preds.merge(truth, on="trip_id")
        y = merged["duration_min"]
        coverage = ((y >= merged["lower"]) & (y <= merged["upper"])).mean()
        print(f"Couverture sur septembre : {coverage:.1%} (objectif 90 %)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prédictions sur le jeu de test caché (T22)")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="fichier test_cache.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="fichier de sortie")
    parser.add_argument("--rehearsal", action="store_true", help="répétition sur septembre")
    args = parser.parse_args()
    main(args.input, args.output, args.rehearsal)
