"""Tests T22 : construction et contrôle de predictions.csv."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from transmobil.conformal.split_cqr import CQR
from transmobil.quantile.lgbm import LGBMQuantileModel
from transmobil.quantile.predict_test import OUTPUT_COLUMNS, check_predictions, make_predictions

SMALL_PARAMS: dict[str, Any] = {
    "n_estimators": 50,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_child_samples": 20,
}


def make_trips(n: int = 700, seed: int = 0, with_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lines = rng.choice(["L01", "L05", "L13"], n)
    mode = np.select([lines == "L01", lines == "L13"], ["brt", "minibus"], "bus")
    dep = pd.to_datetime("2025-03-01 05:00") + pd.to_timedelta(rng.integers(0, 60 * 24 * 60, n), unit="min")
    dist = rng.uniform(1, 15, n)
    df = pd.DataFrame(
        {
            "trip_id": [f"T{seed:02d}{i:04d}" for i in range(n)],
            "line_id": lines,
            "mode": mode,
            "origin_stop": "S001",
            "dest_stop": "S047",
            "n_stops": (dist * 1.2).astype(int) + 1,
            "distance_km": dist,
            "departure_ts": dep,
            "weather": "sec",
            "event": "aucun",
            "traffic_index": rng.random(n),
            "driver_experience_y": 5.0,
            "vehicle_age_y": 5.0,
        }
    )
    if with_target:
        df["duration_min"] = dist * np.where(mode == "brt", 3.0, 6.0) * rng.lognormal(0, 0.25, n)
    return df


@pytest.fixture(scope="module")
def preds_and_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    from transmobil.data.features import build_features

    model = LGBMQuantileModel(SMALL_PARAMS).fit(build_features(make_trips(seed=1)))
    calib = model.predict(build_features(make_trips(seed=2)))
    y_cal = make_trips(seed=2)["duration_min"].to_numpy()
    cqr = CQR(alpha=0.10).fit(y_cal, calib["q05"].to_numpy(), calib["q95"].to_numpy())
    test = make_trips(n=200, seed=3, with_target=False)
    return make_predictions(test, model, cqr), test


def test_format_impose(preds_and_test: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    preds, test = preds_and_test
    assert list(preds.columns) == OUTPUT_COLUMNS
    assert list(preds["trip_id"]) == list(test["trip_id"])  # même ordre que le fichier de test
    check_predictions(preds, test["trip_id"])  # ne lève pas d'erreur


def test_valeurs_coherentes(preds_and_test: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    preds, _ = preds_and_test
    assert (preds["q05"] <= preds["q50"]).all() and (preds["q50"] <= preds["q95"]).all()
    assert (preds["lower"] >= 0).all()
    assert (preds["lower"] <= preds["upper"]).all()


@pytest.mark.parametrize(
    "casse",
    [
        lambda p: p.drop(columns=["upper"]),
        lambda p: p.iloc[1:],
        lambda p: p.assign(q50=np.nan),
        lambda p: p.assign(lower=p["upper"] + 1),
        lambda p: p.assign(lower=-1.0),
    ],
)
def test_controles_detectent_les_erreurs(
    preds_and_test: tuple[pd.DataFrame, pd.DataFrame], casse: Any
) -> None:
    preds, test = preds_and_test
    with pytest.raises(ValueError):
        check_predictions(casse(preds), test["trip_id"])
