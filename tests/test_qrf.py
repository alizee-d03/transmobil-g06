"""Tests T12 : forêt aléatoire quantile."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from transmobil.data.features import build_features
from transmobil.quantile.common import QUANTILE_COLUMNS, crossing_rate
from transmobil.quantile.qrf import QRFModel

SMALL_PARAMS: dict[str, Any] = {"n_estimators": 30, "min_samples_leaf": 10, "max_features": 0.7}


def make_trips(n: int = 800, seed: int = 0) -> pd.DataFrame:
    """Trajets factices dont la durée dépend de la distance, du mode et de la pluie."""
    rng = np.random.default_rng(seed)
    lines = rng.choice(["L01", "L05", "L13"], n)
    mode = np.select([lines == "L01", lines == "L13"], ["brt", "minibus"], "bus")
    dep = pd.to_datetime("2025-03-01 05:00") + pd.to_timedelta(rng.integers(0, 60 * 24 * 60, n), unit="min")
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
def fitted() -> tuple[QRFModel, pd.DataFrame]:
    data = build_features(make_trips())
    train, test = data.iloc[:600], data.iloc[600:]
    return QRFModel(SMALL_PARAMS, seed=1).fit(train), test


def test_sept_quantiles_positifs(fitted: tuple[QRFModel, pd.DataFrame]) -> None:
    model, test = fitted
    preds = model.predict(test)
    assert list(preds.columns) == QUANTILE_COLUMNS
    assert len(preds) == len(test)
    assert (preds.to_numpy() > 0).all()


def test_jamais_de_croisement(fitted: tuple[QRFModel, pd.DataFrame]) -> None:
    """Les 7 quantiles sont lus dans la même distribution : ils ne peuvent pas se croiser."""
    model, test = fitted
    assert crossing_rate(model.predict(test)) == 0.0


def test_couverture_raisonnable(fitted: tuple[QRFModel, pd.DataFrame]) -> None:
    model, test = fitted
    preds = model.predict(test)
    y = test["duration_min"].to_numpy()
    inside = (y >= preds["q05"]) & (y <= preds["q95"])
    assert 0.75 < inside.mean() <= 1.0


def test_marche_sans_cible_et_trafic_manquant(fitted: tuple[QRFModel, pd.DataFrame]) -> None:
    model, test = fitted
    sans_cible = test.drop(columns=["duration_min"]).assign(traffic_index=np.nan, traffic_missing=1)
    preds = model.predict(sans_cible)
    assert not preds.isna().any().any()
