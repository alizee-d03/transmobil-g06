"""Tests de la figure ACI du rapport (section 4.6), sur un flux simulé."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from transmobil.conformal.aci_figure import plot, rolling_curves


def stream(n: int, seed: int, days: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mu = rng.uniform(2.5, 3.5, n)
    return pd.DataFrame(
        {
            "duration_min": np.exp(mu + 0.3 * rng.standard_normal(n)),
            "q05": np.exp(mu - 0.4),
            "q95": np.exp(mu + 0.4),
            "departure_ts": pd.date_range("2025-09-01", periods=n, freq=f"{days * 24 * 60 // n}min"),
        }
    )


def test_courbes_et_figure(tmp_path: Path) -> None:
    calib, flux = stream(2000, 0), stream(3000, 1)
    curves = rolling_curves(calib, flux, [0.0, 0.01])
    assert set(curves) == {0.0, 0.01}
    for curve in curves.values():
        assert not curve.empty
        assert curve.between(0, 1).all()
        assert abs(curve.mean() - 0.90) < 0.03  # flux échangeable : proche de 90 %

    path = tmp_path / "aci.png"
    plot({"A": curves, "B": curves}, pd.Timestamp("2025-09-15"), path)
    assert path.stat().st_size > 0
