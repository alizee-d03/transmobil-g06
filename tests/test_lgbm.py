"""Tests T11 : boosting quantile LightGBM et optimisation Optuna."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from transmobil.data.features import build_features
from transmobil.quantile import lgbm
from transmobil.quantile.common import QUANTILE_COLUMNS
from transmobil.quantile.lgbm import FEATURES, LGBMQuantileModel, prepare

SMALL_PARAMS: dict[str, Any] = {
    "n_estimators": 50,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_child_samples": 20,
}


def make_trips(n: int = 900, seed: int = 0) -> pd.DataFrame:
    """Trajets factices de janvier à juillet, durée liée à la distance, l'heure et la pluie."""
    rng = np.random.default_rng(seed)
    lines = rng.choice(["L01", "L05", "L13"], n)
    mode = np.select([lines == "L01", lines == "L13"], ["brt", "minibus"], "bus")
    minutes = np.sort(rng.integers(0, 200 * 24 * 60, n))
    dep = pd.to_datetime("2025-01-01 05:00") + pd.to_timedelta(minutes, unit="min")
    dist = rng.uniform(1, 15, n)
    weather = rng.choice(["sec", "pluie_legere", "forte_pluie"], n, p=[0.7, 0.2, 0.1])
    speed = np.where(mode == "brt", 3.0, 6.0) * np.where(weather == "sec", 1.0, 1.3)
    duration = dist * speed * rng.lognormal(0, 0.25, n)
    return pd.DataFrame(
        {
            "trip_id": [f"T{i:06d}" for i in range(n)],
            "line_id": lines,
            "mode": mode,
            "origin_stop": "S001",
            "dest_stop": "S047",
            "n_stops": (dist * 1.2).astype(int) + 1,
            "distance_km": dist,
            "departure_ts": dep,
            "weather": weather,
            "event": "aucun",
            "traffic_index": np.where(rng.random(n) < 0.1, np.nan, rng.random(n)),
            "driver_experience_y": 5.0,
            "vehicle_age_y": 5.0,
            "duration_min": duration,
        }
    )


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return build_features(make_trips())


def test_prepare_variables_et_modalites_fixes(data: pd.DataFrame) -> None:
    x = prepare(data)
    assert list(x.columns) == FEATURES
    assert "arrival_ts" not in x.columns and "duration_min" not in x.columns
    # Toutes les lignes L01-L15 sont connues, même absentes des données.
    assert len(x["line_id"].cat.categories) == 15


def test_sept_quantiles_positifs_et_ordonnes(data: pd.DataFrame) -> None:
    train, test = data.iloc[:700], data.iloc[700:]
    preds = LGBMQuantileModel(SMALL_PARAMS).fit(train).predict(test)
    assert list(preds.columns) == QUANTILE_COLUMNS
    assert (preds.to_numpy() > 0).all()
    assert preds.mean().is_monotonic_increasing


def test_reproductible(data: pd.DataFrame) -> None:
    train, test = data.iloc[:700], data.iloc[700:]
    a = LGBMQuantileModel(SMALL_PARAMS, seed=1).fit(train).predict(test)
    b = LGBMQuantileModel(SMALL_PARAMS, seed=1).fit(train).predict(test)
    pd.testing.assert_frame_equal(a, b)


def test_tune_journalise_les_essais(
    data: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lgbm, "BEST_PARAMS_PATH", tmp_path / "best.json")
    monkeypatch.setattr(
        lgbm,
        "suggest_params",
        lambda trial: {**SMALL_PARAMS, "num_leaves": trial.suggest_int("num_leaves", 3, 7)},
    )
    best = lgbm.tune(data, n_trials=3, sample=None)
    assert "num_leaves" in best
    journal = json.loads((tmp_path / "best.json").read_text())
    assert journal["n_trials"] == 3
    assert len(journal["trials"]) == 3
