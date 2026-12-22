"""Tests T18 : expérience des 100 tirages et comparaison avec MAPIE, sur données simulées."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from transmobil.conformal.experiment import beta_params, draw_coverages, mapie_cqr, run
from transmobil.conformal.split_cqr import CQR


def simulated(n: int, seed: int) -> pd.DataFrame:
    """Durées log-normales et quantiles un peu trop étroits (la CQR doit les élargir)."""
    rng = np.random.default_rng(seed)
    mu = rng.uniform(2.5, 3.5, n)
    y = np.exp(mu + 0.3 * rng.standard_normal(n))
    return pd.DataFrame(
        {
            "duration_min": y,
            "q05": np.exp(mu - 0.4),
            "q50": np.exp(mu),
            "q95": np.exp(mu + 0.4),
        }
    )


def test_beta_params() -> None:
    assert beta_params(1000, 0.10) == (901, 100)
    assert beta_params(99, 0.10) == (90, 10)


def test_couverture_des_tirages_proche_de_la_loi_beta() -> None:
    df = simulated(6000, seed=0)
    cov = draw_coverages(
        df["duration_min"].to_numpy(), df["q05"].to_numpy(), df["q95"].to_numpy(), n_cal=1000, n_draws=30
    )
    a, b = beta_params(1000, 0.10)
    assert cov.shape == (30,)
    assert abs(cov.mean() - a / (a + b)) < 0.01


def test_mapie_donne_les_memes_intervalles() -> None:
    calib, valid = simulated(2000, seed=1), simulated(1000, seed=2)
    lo, hi = (
        CQR(0.10).fit(calib["duration_min"], calib["q05"], calib["q95"]).predict(valid["q05"], valid["q95"])
    )
    m_lo, m_hi = mapie_cqr(calib, valid)
    np.testing.assert_allclose(m_lo, lo, atol=0.1)
    np.testing.assert_allclose(m_hi, hi, atol=0.1)


def test_run_ecrit_la_figure(tmp_path: Path) -> None:
    result = run(simulated(2000, seed=3), simulated(2000, seed=4), n_draws=10, figure=tmp_path / "fig.png")
    assert (tmp_path / "fig.png").exists()
    assert result["draws"]["n_draws"] == 10
    assert result["mapie"]["gap_points"] < 0.5
