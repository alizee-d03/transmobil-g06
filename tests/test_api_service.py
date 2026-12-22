"""Tests T20 : service de prédiction (lignes, distance, conditions, CQR) et base SQLite."""

import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from transmobil.api.db import Database
from transmobil.api.service import (
    PredictionService,
    UnknownRouteError,
    _display,
    api_calibration_set,
    base_pair,
    load_service,
)
from transmobil.data.features import build_features
from transmobil.quantile.crossing import fix_crossing
from transmobil.quantile.lgbm import LGBMQuantileModel

SMALL_PARAMS: dict[str, Any] = {
    "n_estimators": 40,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_child_samples": 20,
}
LINES = pd.DataFrame(
    {
        "line_id": ["L01", "L05"],
        "mode": ["brt", "bus"],
        "n_stops": [5, 4],
        "length_km": [8.0, 6.0],
        "stop_sequence": ["S001 > S002 > S003 > S004 > S005", "S001 > S010 > S011 > S005"],
    }
)


def make_trips(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lines = rng.choice(["L01", "L05"], n)
    mode = np.where(lines == "L01", "brt", "bus")
    dep = pd.to_datetime("2025-03-01 05:00") + pd.to_timedelta(rng.integers(0, 60 * 24 * 60, n), unit="min")
    dist = rng.uniform(1, 8, n)
    return pd.DataFrame(
        {
            "trip_id": [f"T{seed:02d}{i:04d}" for i in range(n)],
            "line_id": lines,
            "mode": mode,
            "origin_stop": "S001",
            "dest_stop": "S005",
            "n_stops": 4,
            "distance_km": dist,
            "departure_ts": dep,
            "weather": "sec",
            "event": "aucun",
            "traffic_index": rng.random(n),
            "driver_experience_y": 5.0,
            "vehicle_age_y": 5.0,
            "duration_min": dist * np.where(mode == "brt", 3.0, 6.0) * rng.lognormal(0, 0.25, n),
        }
    )


@pytest.fixture(scope="module")
def service() -> PredictionService:
    model = LGBMQuantileModel(SMALL_PARAMS).fit(build_features(make_trips(600, 1)))
    calib_trips = make_trips(400, 2)
    calib = fix_crossing(model.predict(build_features(calib_trips)))
    calib["duration_min"] = calib_trips["duration_min"].to_numpy()
    return PredictionService(
        model,
        calib,
        LINES,
        distances={("L01", "S001", "S005"): 7.5},
        traffic={("L01", 7): 0.8},
        calendar={date(2025, 9, 4): ("forte_pluie", "fete_religieuse")},
    )


def test_base_pair() -> None:
    assert base_pair(0.5) == ("q25", "q75")
    assert base_pair(0.8) == ("q10", "q90")
    assert base_pair(0.9) == ("q05", "q95")
    assert base_pair(0.95) == ("q05", "q95")


def test_lignes_trouvees_dans_les_deux_sens(service: PredictionService) -> None:
    aller = {c.line_id: c for c in service.candidates("S001", "S005")}
    retour = {c.line_id: c for c in service.candidates("S005", "S001")}
    assert set(aller) == set(retour) == {"L01", "L05"}
    assert aller["L01"].n_stops == 4 and aller["L05"].n_stops == 3
    assert aller["L01"].distance_km == 7.5  # distance connue (historique)
    assert retour["L01"].distance_km == pytest.approx(8.0)  # sinon : part de la longueur de ligne


def test_trajet_inconnu(service: PredictionService) -> None:
    with pytest.raises(UnknownRouteError):
        service.candidates("S002", "S011")


def test_conditions(service: PredictionService) -> None:
    assert service.conditions(datetime(2025, 9, 4, 8)) == ("forte_pluie", "fete_religieuse")
    assert service.conditions(datetime(2025, 12, 21, 8)) == ("sec", "marche")  # dimanche
    assert service.conditions(datetime(2025, 12, 22, 8)) == ("sec", "aucun")


def test_prediction_coherente(service: PredictionService) -> None:
    pred = service.predict("S001", "S005", datetime(2025, 9, 15, 7, 30), 0.9)
    assert pred.line_id in {"L01", "L05"}
    assert 0 <= pred.lower <= pred.q50 <= pred.upper
    assert pred.q05 <= pred.q50 <= pred.q95


def test_plus_de_confiance_plus_large(service: PredictionService) -> None:
    widths = [
        service.predict("S001", "S005", datetime(2025, 9, 15, 12), c).upper
        - service.predict("S001", "S005", datetime(2025, 9, 15, 12), c).lower
        for c in (0.5, 0.8, 0.95)
    ]
    assert widths[0] < widths[1] < widths[2]


def test_sauvegarde_et_rechargement(service: PredictionService, tmp_path: Path) -> None:
    path = tmp_path / "service.pkl"
    service.save(path)
    loaded = load_service(path)
    assert loaded is not None
    assert loaded.predict("S001", "S005", datetime(2025, 9, 15, 9)).q50 == pytest.approx(
        service.predict("S001", "S005", datetime(2025, 9, 15, 9)).q50
    )
    assert load_service(tmp_path / "absent.pkl") is None


def test_base_sqlite(tmp_path: Path) -> None:
    db = Database(tmp_path / "t.db")
    row = {
        "origin_stop": "S001",
        "dest_stop": "S005",
        "line_id": "L01",
        "mode": "brt",
        "departure": datetime(2025, 10, 1, 8),
        "weather": "sec",
        "event": "aucun",
        "confidence": 0.9,
        "q05": 10.0,
        "q50": 15.0,
        "q95": 22.0,
        "lower": 9.5,
        "upper": 22.5,
        "method": "cqr",
        "model_version": "test",
    }
    first, second = db.insert_prediction(row), db.insert_prediction(row)
    assert (first, second) == ("P000001", "P000002")
    assert db.count_predictions() == 2
    stored = db.get_prediction(first)
    assert stored is not None and stored.lower == 9.5 and stored.departure == datetime(2025, 10, 1, 8)
    assert (stored.origin_stop, stored.dest_stop, stored.q50) == ("S001", "S005", 15.0)
    assert db.get_prediction("P999999") is None
    assert db.recent_feedbacks(7) == []
    db.insert_feedback(first, 12.0, True, 0.1)
    rows = db.recent_feedbacks(7)
    assert len(rows) == 1 and rows[0]["covered"] == 1 and rows[0]["mode"] == "brt"


def test_explication_cinq_facteurs_en_moins_de_300_ms(service: PredictionService) -> None:
    """Critère de fin de T21 : 5 facteurs renvoyés en moins de 300 ms."""
    departure = datetime(2025, 9, 15, 7, 30)
    service.explain("S001", "S005", "L01", departure)  # premier appel (chauffe)
    start = time.perf_counter()
    factors = service.explain("S001", "S005", "L01", departure)
    assert time.perf_counter() - start < 0.3
    assert len(factors) == 5
    assert all(set(f) == {"feature", "value", "contribution_min"} for f in factors)
    contributions = [abs(f["contribution_min"]) for f in factors]
    assert contributions == sorted(contributions, reverse=True)  # du plus au moins important


def test_valeurs_lisibles() -> None:
    assert _display("minute_of_day", 450) == "07:30"
    assert _display("day_of_week", 6) == "dimanche"
    assert _display("traffic_index", float("nan")) is None
    assert _display("weather", "forte_pluie") == "forte_pluie"
    assert _display("distance_km", 7.4567) == 7.457


def test_calibration_dans_les_conditions_de_l_api(service: PredictionService) -> None:
    """Le trafic réel est remplacé par le trafic habituel, comme dans l'API."""
    trips = make_trips(300, 4)
    minutes = np.random.default_rng(4).integers(0, 30 * 24 * 60, len(trips))
    trips["departure_ts"] = pd.Timestamp("2025-08-01 05:00") + pd.to_timedelta(minutes, unit="min")  # août
    calib = api_calibration_set(service.model, trips, traffic={("L01", h): 0.5 for h in range(24)})
    assert len(calib) == len(trips)
    assert {"q05", "q50", "q95", "duration_min"} <= set(calib.columns)
    np.testing.assert_allclose(calib["duration_min"], trips["duration_min"])
