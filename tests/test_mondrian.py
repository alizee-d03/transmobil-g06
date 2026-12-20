"""Tests de la CQR Mondrian (T16)."""

import numpy as np
import pandas as pd
import pytest

from transmobil.conformal.calibrate import calibrate_mondrian
from transmobil.conformal.mondrian import MondrianCQR, segment_frame, segment_labels
from transmobil.conformal.split_cqr import CQR
from transmobil.metrics.intervals import coverage


def raw(mode: list[str], peak: list[int], weather: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"mode": mode, "is_peak": peak, "weather": weather})


def test_segment_frame_pluie() -> None:
    seg = segment_frame(raw(["bus"] * 3, [0, 1, 0], ["sec", "pluie_legere", "forte_pluie"]))
    assert seg["rain"].tolist() == [0, 1, 1]
    assert segment_labels(seg).tolist() == [
        "bus|creuse|sec",
        "bus|pointe|pluie_legere",
        "bus|creuse|forte_pluie",
    ]


def test_un_q_par_segment() -> None:
    # bus : scores 1..300 ; brt : scores 101..400 (même taille, >= 200) -> deux Q différents
    n = 300
    seg = segment_frame(raw(["bus"] * n + ["brt"] * n, [0] * 2 * n, ["sec"] * 2 * n))
    y = np.concatenate([np.arange(1, n + 1), np.arange(101, n + 101)]).astype(float)
    model = MondrianCQR(0.1).fit(y, np.zeros(2 * n), np.zeros(2 * n), seg)
    q, depth = model.q_hat_for(seg)
    # k = ceil(301 * 0.9) = 271 -> Q = 271 pour bus, 371 pour brt, au niveau le plus fin
    assert q[0] == 271 and q[-1] == 371
    assert (depth == 4).all()


def test_petit_segment_regroupe_avec_la_pluie() -> None:
    # forte pluie : 50 points (< 200) -> regroupée avec la pluie légère (250 points)
    seg = segment_frame(raw(["bus"] * 300, [1] * 300, ["forte_pluie"] * 50 + ["pluie_legere"] * 250))
    y = np.arange(300, dtype=float)
    model = MondrianCQR(0.1).fit(y, np.zeros(300), np.zeros(300), seg)
    q, depth = model.q_hat_for(seg)
    # forte pluie : cellule « bus | pointe | pluie » (300 points), k = ceil(301 * 0.9) = 271 -> Q = 270
    assert (depth[0], q[0]) == (3, 270.0)
    # pluie légère (250 points >= 200) garde sa propre cellule
    assert depth[-1] == 4


def test_segment_inconnu_niveau_global() -> None:
    seg = segment_frame(raw(["bus"] * 250, [0] * 250, ["sec"] * 250))
    model = MondrianCQR(0.1).fit(np.arange(250.0), np.zeros(250), np.zeros(250), seg)
    _, depth = model.q_hat_for(segment_frame(raw(["minibus"], [1], ["sec"])))
    assert depth[0] == 0


def test_mondrian_egalise_la_couverture() -> None:
    """Deux segments de bruit très différent : la CQR globale couvre mal le plus bruité."""
    rng = np.random.default_rng(0)

    def draw(n: int) -> tuple[np.ndarray, pd.DataFrame]:
        mode = np.array(["brt"] * n + ["minibus"] * n)
        y = 20 + np.where(mode == "brt", 1.0, 8.0) * rng.standard_normal(2 * n)
        return y, segment_frame(raw(list(mode), [0] * 2 * n, ["sec"] * 2 * n))

    (y_cal, seg_cal), (y_test, seg_test) = draw(2000), draw(20000)
    lo, hi = np.full(len(y_cal), 15.0), np.full(len(y_cal), 25.0)
    lo_t, hi_t = np.full(len(y_test), 15.0), np.full(len(y_test), 25.0)
    is_mini = seg_test["mode"].to_numpy() == "minibus"

    g_lo, g_hi = CQR(0.1).fit(y_cal, lo, hi).predict(lo_t, hi_t)
    m_lo, m_hi = MondrianCQR(0.1).fit(y_cal, lo, hi, seg_cal).predict(lo_t, hi_t, seg_test)
    assert coverage(y_test[is_mini], g_lo[is_mini], g_hi[is_mini]) < 0.85
    for mask in (is_mini, ~is_mini):
        assert coverage(y_test[mask], m_lo[mask], m_hi[mask]) == pytest.approx(0.9, abs=0.02)


def test_calibrate_mondrian() -> None:
    rng = np.random.default_rng(1)

    def frame(n: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "trip_id": [f"T{i:06d}" for i in range(n)],
                "duration_min": rng.lognormal(3, 0.4, n),
                "q05": 8.0,
                "q50": 20.0,
                "q95": 40.0,
                "mode": rng.choice(["bus", "brt"], n),
                "is_peak": rng.integers(0, 2, n),
                "weather": "sec",
            }
        )

    res = calibrate_mondrian(frame(2000), frame(2000))
    assert set(res) == {"cqr", "mondrian"}
    assert {"coverage", "worst_segment_coverage", "segment_gap"} <= set(res["mondrian"])
    assert len(res["mondrian"]["coverage_by_segment"]) == 4
