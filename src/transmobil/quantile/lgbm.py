"""Boosting quantile LightGBM + Optuna (EF1.3, tâche T11).

- Un modèle LightGBM par quantile (objective="quantile", alpha=tau), 7 au total.
- Hyperparamètres choisis par Optuna (>= 30 essais) avec une validation TEMPORELLE :
  on entraîne sur les mois 1 à 6 et on note sur juillet (mois 7). Août et septembre
  restent intacts pour la CQR et l'évaluation finale.
- Les meilleurs paramètres sont journalisés dans config/lgbm_best_params.json.

Choix des variables (appuyé par T06) : on retire les arrêts, le chauffeur et l'âge du
véhicule (H7 et H15 rejetées : aucun effet propre). Sur nos données, les garder
dégradait la pinball (les arbres apprennent du bruit).

Comme pour QuantReg, on modélise log(durée) puis on revient en minutes avec exp().

Utilisation (après `python -m transmobil.data.split`) :
    python -m transmobil.quantile.lgbm                  # optimisation (30 essais) + entraînement
    python -m transmobil.quantile.lgbm --skip-tuning    # réutilise les paramètres journalisés
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from transmobil.quantile.common import QUANTILE_COLUMNS, QUANTILES, crossing_rate, pinball_loss, pinball_table
from transmobil.quantile.quantreg import CATEGORIES

PROCESSED_DIR = Path("data/processed")
PREDICTIONS_DIR = Path("data/predictions")
BEST_PARAMS_PATH = Path("config/lgbm_best_params.json")
DEFAULT_TRIALS = 30
DEFAULT_SEED = 42
TUNING_QUANTILES = [0.05, 0.50, 0.95]  # quantiles utilisés pour noter chaque essai Optuna
TUNING_SAMPLE = 60_000  # lignes des mois 1-6 utilisées pendant l'optimisation (vitesse)

FEATURES = [
    "line_id",
    "mode",
    "weather",
    "event",
    "n_stops",
    "distance_km",
    "traffic_index",  # LightGBM gère lui-même les valeurs manquantes
    "traffic_missing",
    "minute_of_day",
    "day_of_week",
    "is_weekend",
]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Sélectionne les variables et fixe les modalités des catégories.

    Les modalités sont imposées (et non déduites des données) pour que le code
    d'une ligne soit le même en entraînement, calibration, validation et test.
    """
    x = df[FEATURES].copy()
    for col, levels in CATEGORIES.items():
        x[col] = pd.Categorical(x[col].astype(str), categories=levels)
    return x


def make_model(tau: float, params: dict[str, Any], seed: int = DEFAULT_SEED) -> Any:
    import lightgbm as lgb

    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=tau,
        subsample_freq=1,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
        **params,
    )


def suggest_params(trial: Any) -> dict[str, Any]:
    """Espace de recherche d'Optuna."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 63),
        "min_child_samples": trial.suggest_int("min_child_samples", 50, 2000, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def tune(
    train: pd.DataFrame,
    n_trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
    sample: int | None = TUNING_SAMPLE,
) -> dict[str, Any]:
    """Optimisation Optuna par validation temporelle : mois 1-6 -> juillet."""
    import optuna

    month = pd.to_datetime(train["departure_ts"]).dt.month
    fit_part, eval_part = train[month < month.max()], train[month == month.max()]
    if sample and len(fit_part) > sample:
        fit_part = fit_part.sample(sample, random_state=seed)
    x_fit, x_eval = prepare(fit_part), prepare(eval_part)
    y_fit = np.log(fit_part["duration_min"].to_numpy(dtype=float))
    y_eval = eval_part["duration_min"].to_numpy(dtype=float)

    def objective(trial: Any) -> float:
        params = suggest_params(trial)
        losses = []
        for tau in TUNING_QUANTILES:
            model = make_model(tau, params, seed).fit(x_fit, y_fit)
            losses.append(pinball_loss(y_eval, np.exp(model.predict(x_eval)), tau))
        return float(np.mean(losses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)

    journal = {
        "best_value_pinball_juillet": round(study.best_value, 4),
        "best_params": study.best_params,
        "n_trials": len(study.trials),
        "validation": "entraînement mois 1-6, évaluation juillet, quantiles 0.05/0.50/0.95",
        "trials": [
            {"number": t.number, "pinball": round(t.value, 4), "params": t.params}
            for t in study.trials
            if t.value is not None
        ],
    }
    BEST_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BEST_PARAMS_PATH.write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")
    return dict(study.best_params)


class LGBMQuantileModel:
    """Sept modèles LightGBM quantiles (un par niveau) sur log(durée)."""

    def __init__(self, params: dict[str, Any], seed: int = DEFAULT_SEED) -> None:
        self.params = params
        self.seed = seed
        self.models: dict[float, Any] = {}

    def fit(self, train: pd.DataFrame) -> LGBMQuantileModel:
        x = prepare(train)
        y = np.log(train["duration_min"].to_numpy(dtype=float))
        for tau in QUANTILES:
            self.models[tau] = make_model(tau, self.params, self.seed).fit(x, y)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        x = prepare(df)
        preds = {
            col: np.exp(self.models[tau].predict(x))
            for tau, col in zip(QUANTILES, QUANTILE_COLUMNS, strict=True)
        }
        return pd.DataFrame(preds, index=df.index)


def main(n_trials: int = DEFAULT_TRIALS, skip_tuning: bool = False) -> None:
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")

    if skip_tuning and BEST_PARAMS_PATH.exists():
        params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))["best_params"]
        print(f"Paramètres relus dans {BEST_PARAMS_PATH}")
    else:
        print(f"Optimisation Optuna : {n_trials} essais (mois 1-6 -> juillet)...")
        params = tune(train, n_trials=n_trials)
    print("Meilleurs paramètres :", params)

    print(f"Entraînement des 7 modèles sur {len(train):,} trajets (mois 1 à 7)...")
    model = LGBMQuantileModel(params).fit(train)

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("calib", "valid"):
        df = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
        preds = model.predict(df)
        out = pd.concat([df[["trip_id", "duration_min"]], preds[QUANTILE_COLUMNS]], axis=1)
        out.to_parquet(PREDICTIONS_DIR / f"lgbm_{split}.parquet", index=False)

        if split == "valid":
            table = pinball_table(df["duration_min"], preds)
            print("\nValidation (septembre) - pinball par quantile :")
            print(table.round(3).to_string(index=False))
            scores = {
                "pinball_mean": round(float(table["pinball"].mean()), 4),
                "pinball_by_quantile": dict(zip(table["quantile"], table["pinball"].round(4), strict=True)),
                "crossing_rate_before": round(crossing_rate(preds), 4),
            }
            (PREDICTIONS_DIR / "lgbm_scores.json").write_text(json.dumps(scores, indent=2))
            print(f"\npinball moyenne : {scores['pinball_mean']}")
            print(f"taux de croisement : {scores['crossing_rate_before']:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Boosting quantile LightGBM + Optuna (T11)")
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS, help="nombre d'essais Optuna (>= 30)")
    parser.add_argument("--skip-tuning", action="store_true", help="réutiliser config/lgbm_best_params.json")
    args = parser.parse_args()
    main(n_trials=args.trials, skip_tuning=args.skip_tuning)
