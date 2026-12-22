"""Tests T24 : script de rejeu jour par jour (sans réseau : API simulée)."""

from typing import Any

import numpy as np
import pandas as pd

from transmobil.api.replay import daily_sample, replay


def make_flux(days: int = 3, per_day: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = days * per_day
    dep = pd.Timestamp("2025-09-01 06:00") + pd.to_timedelta(np.repeat(np.arange(days), per_day), unit="D")
    dep = dep + pd.to_timedelta(rng.integers(0, 15 * 60, n), unit="min")
    return pd.DataFrame(
        {
            "origin_stop": "S032",
            "dest_stop": "S001",
            "departure_ts": dep,
            "duration_min": rng.uniform(10, 50, n),
        }
    )


class FakeApi:
    """Imite l'API : intervalle fixe [20 ; 40], couverture cumulée sur tous les retours."""

    def __init__(self) -> None:
        self.n = 0
        self.covered: list[bool] = []
        self.calls: list[str] = []

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(path)
        if path == "/predict":
            self.n += 1
            return {"trip_id": f"P{self.n:06d}"}
        ok = 20.0 <= body["actual_duration_min"] <= 40.0
        self.covered.append(ok)
        return {"trip_id": body["trip_id"], "covered": ok, "alpha_t": 0.1}

    def get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        cov = sum(self.covered) / len(self.covered)
        return {
            "coverage": cov,
            "alert": cov < 0.85,
            "by_segment": {"bus": cov},
            "n_feedbacks": len(self.covered),
        }


def test_echantillon_par_jour() -> None:
    sample = daily_sample(make_flux(days=3, per_day=20), per_day=5)
    assert len(sample) == 15
    assert sample["departure_ts"].is_monotonic_increasing


def test_rejeu_un_bilan_par_jour() -> None:
    api = FakeApi()
    flux = make_flux(days=3, per_day=10)
    result = replay(flux, api.post, api.get)
    assert len(result) == 3
    assert list(result["n_trajets"]) == [10, 10, 10]
    assert api.calls.count("/predict") == api.calls.count("/feedback") == 30
    expected = ((flux["duration_min"] >= 20) & (flux["duration_min"] <= 40)).mean()
    assert result.iloc[-1]["couverture_7j"] == expected
    assert {"couverture_jour", "alerte", "alpha_t", "couverture_bus"} <= set(result.columns)
