"""Tests T10 : perte pinball et régression quantile linéaire."""

import numpy as np
import pandas as pd
import pytest

from transmobil.data.features import build_features
from transmobil.quantile.common import QUANTILE_COLUMNS, crossing_rate, pinball_loss
from transmobil.quantile.quantreg import QuantRegModel


def make_trips(n: int = 800, seed: int = 0) -> pd.DataFrame:
    """Trajets factices dont la durée dépend de la distance, de l'heure et de la pluie."""
    rng = np.random.default_rng(seed)
    lines = rng.choice(["L01", "L05", "L13"], n)
    mode = np.select([lines == "L01", lines == "L13"], ["brt", "minibus"], "bus")
    dep = pd.to_datetime("2025-03-01 05:00") + pd.to_timedelta(rng.integers(0, 18 * 60, n), unit="min")
    dist = rng.uniform(1, 15, n)
    weather = rng.choice(["sec", "pluie_legere", "forte_pluie"], n, p=[0.7, 0.2, 0.1])
    peak = dep.hour.isin([7, 8, 17, 18, 19])
    speed = np.where(mode == "brt", 3.0, 6.0) * np.where(peak, 1.3, 1.0)
    speed = speed * np.where(weather == "sec", 1.0, 1.3)
    duration = dist * speed * rng.lognormal(0, np.where(peak, 0.35, 0.2))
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


def test_pinball_valeurs_connues() -> None:
    # y = 10, prédiction 8 (sous-estimation de 2) : coût 2 * tau
    assert pinball_loss(np.array([10.0]), np.array([8.0]), 0.9) == pytest.approx(1.8)
    # prédiction 12 (surestimation de 2) : coût 2 * (1 - tau)
    assert pinball_loss(np.array([10.0]), np.array([12.0]), 0.9) == pytest.approx(0.2)


def test_crossing_rate() -> None:
    ok = pd.DataFrame([[1, 2, 3, 4, 5, 6, 7]], columns=QUANTILE_COLUMNS)
    croise = pd.DataFrame([[1, 2, 3, 5, 4, 6, 7]], columns=QUANTILE_COLUMNS)
    assert crossing_rate(ok) == 0.0
    assert crossing_rate(croise) == 1.0


@pytest.fixture(scope="module")
def fitted() -> tuple[QuantRegModel, pd.DataFrame]:
    data = build_features(make_trips())
    train, test = data.iloc[:600], data.iloc[600:]
    return QuantRegModel().fit(train), test


def test_sept_quantiles_positifs(fitted: tuple[QuantRegModel, pd.DataFrame]) -> None:
    model, test = fitted
    preds = model.predict(test)
    assert list(preds.columns) == QUANTILE_COLUMNS
    assert len(preds) == len(test)
    assert (preds.to_numpy() > 0).all()  # une durée est toujours positive


def test_quantiles_ordonnes_en_moyenne(fitted: tuple[QuantRegModel, pd.DataFrame]) -> None:
    model, test = fitted
    means = model.predict(test).mean()
    assert means.is_monotonic_increasing  # q05 < q10 < ... < q95 en moyenne


def test_couverture_raisonnable(fitted: tuple[QuantRegModel, pd.DataFrame]) -> None:
    model, test = fitted
    preds = model.predict(test)
    y = test["duration_min"].to_numpy()
    inside = (y >= preds["q05"]) & (y <= preds["q95"])
    assert 0.75 < inside.mean() <= 1.0  # ~90 % visé, tolérance (petit échantillon)


def test_marche_sans_cible(fitted: tuple[QuantRegModel, pd.DataFrame]) -> None:
    """Le jeu de test caché n'a pas de duration_min."""
    model, test = fitted
    preds = model.predict(test.drop(columns=["duration_min"]))
    assert len(preds) == len(test)
