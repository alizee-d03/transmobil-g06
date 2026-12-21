"""Tests de l'ACI (T17)."""

import numpy as np
import pandas as pd
import pytest

from transmobil.conformal.aci import (
    ACI,
    DRIFT_LINES,
    aci_updater,
    choose_gamma,
    evaluate_gammas,
    rolling_coverage,
    simulate_drift,
)
from transmobil.conformal.split_cqr import CQR


def fitted(gamma: float, n: int = 9) -> ACI:
    # scores de calibration 1, 2, ..., n (intervalle [0, 0], y = 1..n)
    y = np.arange(1, n + 1, dtype=float)
    return ACI(0.1, gamma).fit(y, np.zeros(n), np.zeros(n))


def test_q_hat_comme_la_cqr() -> None:
    # n = 9, alpha = 0.1 -> k = 9 -> Q = 9 ; alpha = 0.2 -> k = 8 -> Q = 8
    model = fitted(0.0)
    assert model.q_hat(0.1) == 9.0
    assert model.q_hat(0.2) == 8.0


def test_q_hat_borne() -> None:
    model = fitted(0.0)
    assert model.q_hat(-0.5) == 9.0  # alpha_t <= 0 : borné au plus grand score
    assert model.q_hat(1.5) == 1.0  # alpha_t >= 1 : plus petit score


def test_mise_a_jour_alpha() -> None:
    # gamma = 0.1 : après une erreur alpha baisse de 0.1 * 0.9, après un succès monte de 0.1 * 0.1
    model = fitted(0.1)
    _, _, alphas = model.run([100.0, 0.0], [0.0, 0.0], [0.0, 0.0])  # 100 hors de [-9, 9]
    assert alphas[0] == pytest.approx(0.1)
    assert alphas[1] == pytest.approx(0.1 - 0.1 * 0.9)


def test_gamma_nul_egal_cqr() -> None:
    rng = np.random.default_rng(0)
    y_cal, y = rng.lognormal(3, 0.5, 500), rng.lognormal(3, 0.5, 300)
    lo_c, hi_c, lo, hi = np.full(500, 15.0), np.full(500, 25.0), np.full(300, 15.0), np.full(300, 25.0)
    a_lo, a_hi, _ = ACI(0.1, 0.0).fit(y_cal, lo_c, hi_c).run(y, lo, hi)
    c_lo, c_hi = CQR(0.1).fit(y_cal, lo_c, hi_c).predict(lo, hi)
    np.testing.assert_allclose(a_lo, c_lo)
    np.testing.assert_allclose(a_hi, c_hi)


def test_aci_retrouve_la_couverture_apres_derive() -> None:
    """Le bruit double à mi-parcours : la CQR fixe décroche, l'ACI revient à ~90 %."""
    rng = np.random.default_rng(1)
    y_cal = 20 + 3 * rng.standard_normal(2000)
    y = 20 + np.r_[3 * rng.standard_normal(5000), 6 * rng.standard_normal(5000)]
    lo_c, hi_c, lo, hi = np.full(2000, 20.0), np.full(2000, 20.0), np.full(10000, 20.0), np.full(10000, 20.0)
    second = slice(5000, None)
    c_lo, c_hi = CQR(0.1).fit(y_cal, lo_c, hi_c).predict(lo, hi)
    a_lo, a_hi, _ = ACI(0.1, 0.01).fit(y_cal, lo_c, hi_c).run(y, lo, hi)
    assert np.mean((c_lo <= y) & (y <= c_hi))  # sanity
    assert np.mean(((c_lo <= y) & (y <= c_hi))[second]) < 0.7
    assert np.mean(((a_lo <= y) & (y <= a_hi))[second]) == pytest.approx(0.9, abs=0.02)


def test_aci_updater_pour_l_api() -> None:
    update = aci_updater(gamma=0.01, target_alpha=0.1)
    assert update(True, 0.1) == pytest.approx(0.101)
    assert update(False, 0.1) == pytest.approx(0.091)


def test_rolling_coverage() -> None:
    dep = pd.Series(pd.date_range("2025-09-01", periods=10, freq="D"))
    roll = rolling_coverage(dep, [1, 1, 1, 1, 1, 1, 1, 0, 0, 0], days=7)
    # fenêtre pleine dès le 8 sept. ; le 10 : jours 4 à 10 -> 4 couverts sur 7
    assert len(roll) == 3
    assert roll.iloc[-1] == pytest.approx(4 / 7)


def test_simulate_drift() -> None:
    stream = pd.DataFrame(
        {
            "line_id": [DRIFT_LINES[0], DRIFT_LINES[0], "L01"],
            "departure_ts": pd.to_datetime(["2025-09-02", "2025-09-20", "2025-09-20"]),
            "duration_min": [30.0, 30.0, 30.0],
        }
    )
    out = simulate_drift(stream)
    assert out["duration_min"].iloc[0] == 30.0  # avant le 15
    assert out["duration_min"].iloc[1] != 30.0  # ligne concurrente, après le 15
    assert out["duration_min"].iloc[2] == 30.0  # BRT non touché


def test_evaluate_et_choix_de_gamma() -> None:
    rng = np.random.default_rng(2)
    n = 3000
    calib = pd.DataFrame({"duration_min": rng.lognormal(3, 0.3, n), "q05": 12.0, "q95": 30.0})
    stream = pd.DataFrame(
        {
            "departure_ts": pd.date_range("2025-09-01", periods=n, freq="15min"),
            "duration_min": rng.lognormal(3, 0.3, n),
            "q05": 12.0,
            "q95": 30.0,
        }
    )
    res = evaluate_gammas(calib, stream, gammas=[0.0, 0.005])
    assert set(res) == {0.0, 0.005}
    assert {"coverage", "mean_width", "winkler", "rolling_7d_min_coverage"} <= set(res[0.005])
    assert choose_gamma(res) in res


def test_choose_gamma_regle() -> None:
    res = {
        0.0: {"rolling_7d_min_coverage": 0.82, "winkler": 50.0},
        0.001: {"rolling_7d_min_coverage": 0.89, "winkler": 51.0},
        0.01: {"rolling_7d_min_coverage": 0.90, "winkler": 52.0},
    }
    assert choose_gamma(res) == 0.001  # tient 0,88 et meilleur Winkler ; gamma = 0 exclu
    res[0.001]["rolling_7d_min_coverage"] = 0.80
    res[0.01]["rolling_7d_min_coverage"] = 0.85
    assert choose_gamma(res) == 0.01  # personne ne tient : meilleure couverture glissante
