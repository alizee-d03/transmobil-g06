"""Tests du split conformal et de la CQR maison (T14)."""

import math

import numpy as np
import pandas as pd
import pytest

from transmobil.conformal.calibrate import calibrate_model
from transmobil.conformal.split_cqr import CQR, SplitConformal, conformal_quantile
from transmobil.metrics.intervals import coverage


def test_quantile_conforme_cas_simple() -> None:
    # n = 9, alpha = 0.1 -> k = ceil(10 * 0.9) = 9 -> 9e plus petit score
    assert conformal_quantile([5, 1, 9, 3, 7, 2, 8, 4, 6], 0.1) == 9.0


def test_quantile_conforme_alpha_02() -> None:
    # n = 9, alpha = 0.2 -> k = ceil(10 * 0.8) = 8
    assert conformal_quantile(range(1, 10), 0.2) == 8.0


def test_quantile_conforme_trop_peu_de_points() -> None:
    # n = 5, alpha = 0.1 -> k = ceil(6 * 0.9) = 6 > 5 -> intervalle infini
    assert conformal_quantile([1, 2, 3, 4, 5], 0.1) == math.inf


def test_quantile_conforme_erreurs() -> None:
    with pytest.raises(ValueError):
        conformal_quantile([], 0.1)
    with pytest.raises(ValueError):
        conformal_quantile([1, 2], 1.0)


def test_split_conformal() -> None:
    # résidus |y - q50| : 1, 2, ..., 9 -> Q = 9 (alpha = 0.1)
    y = np.arange(1, 10, dtype=float) + 10
    model = SplitConformal(0.1).fit(y, np.full(9, 10.0))
    assert model.q_hat_ == 9.0
    lo, hi = model.predict([20.0])
    assert (lo[0], hi[0]) == (11.0, 29.0)


def test_cqr_scores() -> None:
    # [10, 20] : y = 25 -> 5 (dehors) ; y = 15 -> -5 (dedans) ; y = 8 -> 2 (dehors)
    assert CQR.scores([25, 15, 8], [10, 10, 10], [20, 20, 20]).tolist() == [5, -5, 2]


def test_cqr_elargit() -> None:
    model = CQR(0.2).fit([25, 15, 8, 12], [10] * 4, [20] * 4)
    # scores 5, -5, 2, -2 ; n = 4, k = ceil(5 * 0.8) = 4 -> Q = 5
    assert model.q_hat_ == 5.0
    lo, hi = model.predict([20.0], [40.0])
    assert (lo[0], hi[0]) == (15.0, 45.0)


def test_cqr_retrecit_si_modele_trop_prudent() -> None:
    # tous les y bien à l'intérieur de [0, 100] -> Q négatif
    model = CQR(0.2).fit([50, 45, 55, 52], [0] * 4, [100] * 4)
    assert model.q_hat_ < 0


def test_cqr_couverture_garantie_simulation() -> None:
    """Modèle volontairement mauvais (intervalle trop étroit) : la CQR ramène ~90 %."""
    rng = np.random.default_rng(0)
    y_cal, y_test = rng.lognormal(3, 0.5, 2000), rng.lognormal(3, 0.5, 20000)
    model = CQR(0.1).fit(y_cal, np.full(2000, 18.0), np.full(2000, 22.0))
    lo, hi = model.predict(np.full(20000, 18.0), np.full(20000, 22.0))
    assert 0.88 <= coverage(y_test, lo, hi) <= 0.92


def test_calibrate_model_bornes_positives() -> None:
    rng = np.random.default_rng(1)

    def frame(n: int) -> pd.DataFrame:
        y = rng.lognormal(3, 0.4, n)
        return pd.DataFrame(
            {
                "trip_id": [f"T{i:06d}" for i in range(n)],
                "duration_min": y,
                "q05": 8.0,
                "q50": 20.0,
                "q95": 40.0,
            }
        )

    valid = frame(500)
    scores, out = calibrate_model(frame(500), valid, pd.Series(["bus"] * 500))
    assert set(scores) == {"split", "q05_q95_brut", "cqr"}
    assert (out["lower"] >= 0).all()
    assert list(out.columns) == ["trip_id", "q05", "q50", "q95", "lower", "upper"]
