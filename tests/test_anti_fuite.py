"""Tests anti-fuite (T07) : ils échouent si `arrival_ts` est utilisée
ou si le découpage n'est pas temporel."""

import numpy as np
import pandas as pd

from transmobil.data.features import FEATURE_COLUMNS, TARGET, build_features
from transmobil.data.split import temporal_split


def make_trips(n: int = 300) -> pd.DataFrame:
    """Petit jeu de trajets factices couvrant les mois 1 à 9."""
    rng = np.random.default_rng(0)
    dep = pd.to_datetime("2025-01-01 05:00") + pd.to_timedelta(
        np.sort(rng.integers(0, 270 * 24 * 60, n)), unit="min"
    )
    duration = rng.uniform(5, 60, n).round(1)
    return pd.DataFrame(
        {
            "trip_id": [f"T{i:06d}" for i in range(n)],
            "line_id": rng.choice(["L01", "L05", "L13"], n),
            "mode": rng.choice(["brt", "bus", "minibus"], n),
            "origin_stop": rng.choice(["S001", "S002"], n),
            "dest_stop": rng.choice(["S032", "S047"], n),
            "n_stops": rng.integers(1, 15, n),
            "distance_km": rng.uniform(1, 15, n).round(2),
            "departure_ts": dep,
            "weather": rng.choice(["sec", "pluie_legere", "forte_pluie"], n),
            "event": rng.choice(["aucun", "marche"], n),
            "traffic_index": np.where(rng.random(n) < 0.1, np.nan, rng.random(n)),
            "driver_experience_y": rng.uniform(0, 20, n),
            "vehicle_age_y": rng.uniform(0, 20, n),
            TARGET: duration,
            "arrival_ts": dep + pd.to_timedelta(duration, unit="min"),
        }
    )


def test_arrival_ts_absente_des_features() -> None:
    out = build_features(make_trips())
    assert "arrival_ts" not in out.columns
    assert "arrival_ts" not in FEATURE_COLUMNS


def test_cible_absente_des_features() -> None:
    assert TARGET not in FEATURE_COLUMNS


def test_features_independantes_de_arrival_ts() -> None:
    """Si on modifie arrival_ts, les features ne doivent pas bouger d'un iota."""
    trips = make_trips()
    trafique = trips.copy()
    trafique["arrival_ts"] = trafique["arrival_ts"] + pd.Timedelta(hours=5)
    pd.testing.assert_frame_equal(
        build_features(trips)[FEATURE_COLUMNS],
        build_features(trafique)[FEATURE_COLUMNS],
    )


def test_marche_sans_cible_ni_arrival_ts() -> None:
    """Le jeu de test caché n'a ni la cible ni arrival_ts."""
    out = build_features(make_trips().drop(columns=[TARGET, "arrival_ts"]))
    assert set(FEATURE_COLUMNS) <= set(out.columns)


def test_decoupage_temporel() -> None:
    parts = temporal_split(build_features(make_trips()))
    months = {k: set(v["departure_ts"].dt.month) for k, v in parts.items()}
    assert months["train"] <= set(range(1, 8))
    assert months["calib"] == {8}
    assert months["valid"] == {9}
    # Tout l'entraînement est strictement avant la calibration, elle-même avant la validation.
    assert parts["train"]["departure_ts"].max() < parts["calib"]["departure_ts"].min()
    assert parts["calib"]["departure_ts"].max() < parts["valid"]["departure_ts"].min()
