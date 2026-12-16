"""Tests de la baseline EF1.1 (T08), sur un petit jeu calculé à la main."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transmobil.quantile.baseline import Z_90, MeanBaseline, evaluate, hour_band, update_metrics


def make_train() -> pd.DataFrame:
    # L01 en pointe du matin (8 h) : 10 et 20 -> moyenne 15 ; L01 en journée (12 h) : 30
    # L02 en soirée (21 h) : 40
    return pd.DataFrame(
        {
            "trip_id": ["T000001", "T000002", "T000003", "T000004"],
            "line_id": ["L01", "L01", "L01", "L02"],
            "hour": [8, 8, 12, 21],
            "duration_min": [10.0, 20.0, 30.0, 40.0],
        }
    )


def test_tranches_horaires() -> None:
    bands = hour_band(pd.Series([5, 7, 8, 9, 16, 17, 19, 20, 22]))
    assert bands.tolist() == [
        "tot",
        "pointe_matin",
        "pointe_matin",
        "journee",
        "journee",
        "pointe_soir",
        "pointe_soir",
        "soiree",
        "soiree",
    ]


def test_moyenne_par_ligne_et_tranche() -> None:
    model = MeanBaseline().fit(make_train())
    preds = model.predict(make_train())
    assert preds["point"].tolist() == pytest.approx([15, 15, 30, 40])


def test_sigma_des_residus() -> None:
    # résidus : -5, +5, 0, 0 -> écart-type (ddof=1) = sqrt(50 / 3)
    model = MeanBaseline().fit(make_train())
    assert model.sigma_ == pytest.approx(np.sqrt(50 / 3))


def test_repli_ligne_puis_global() -> None:
    model = MeanBaseline().fit(make_train())
    new = pd.DataFrame({"trip_id": ["T1", "T2"], "line_id": ["L01", "L09"], "hour": [21, 8]})
    # L01 jamais vue en soirée -> moyenne de L01 = 20 ; L09 inconnue -> moyenne globale = 25
    assert model.predict(new)["point"].tolist() == pytest.approx([20, 25])


def test_intervalle_symetrique_et_positif() -> None:
    model = MeanBaseline().fit(make_train())
    preds = model.predict(make_train())
    half = Z_90 * model.sigma_
    assert (preds["upper"] - preds["point"]).to_numpy() == pytest.approx(np.full(4, half))
    assert (preds["lower"] >= 0).all()


def test_evaluate() -> None:
    preds = pd.DataFrame({"point": [10.0, 10.0], "lower": [5.0, 5.0], "upper": [15.0, 15.0]})
    scores = evaluate(pd.Series([12.0, 20.0]), preds, pd.Series(["bus", "brt"]))
    assert scores["coverage"] == 0.5
    assert scores["mean_width"] == 10.0
    assert scores["coverage_by_mode"] == {"brt": 0.0, "bus": 1.0}


def test_update_metrics(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"alpha": 0.1, "intervals": {"split": {"coverage": 0.0}}}))
    update_metrics("intervals", "naive", {"coverage": 0.93}, path)
    data = json.loads(path.read_text())
    assert data["intervals"] == {"split": {"coverage": 0.0}, "naive": {"coverage": 0.93}}
    assert data["alpha"] == 0.1
