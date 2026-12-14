"""Tests T05 : validation du schéma et scénarios de stress reproductibles."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from transmobil.data.ingestion import LINE_MODE, validate_trips
from transmobil.data.stress import greve_minibus, pannes_massives, pluie_extreme


def make_trips(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Petit jeu de trajets factices mais valides."""
    rng = np.random.default_rng(seed)
    lines = rng.choice(list(LINE_MODE), n)
    dep = pd.to_datetime("2025-09-01 06:00") + pd.to_timedelta(rng.integers(0, 15 * 60, n), unit="min")
    duration = rng.uniform(5, 60, n).round(1)
    return pd.DataFrame(
        {
            "trip_id": [f"T{i:06d}" for i in range(n)],
            "line_id": lines,
            "mode": [LINE_MODE[line] for line in lines],
            "origin_stop": "S001",
            "dest_stop": "S047",
            "n_stops": rng.integers(1, 15, n),
            "distance_km": rng.uniform(1, 15, n).round(2),
            "departure_ts": dep,
            "weather": "sec",
            "event": "aucun",
            "traffic_index": np.where(rng.random(n) < 0.1, np.nan, rng.random(n)),
            "driver_experience_y": rng.uniform(0, 20, n),
            "vehicle_age_y": rng.uniform(0, 15, n),
            "duration_min": duration,
            "arrival_ts": dep + pd.to_timedelta(duration, unit="min"),
        }
    )


# ---------------------------------------------------------------- validation
def test_donnees_valides_acceptees() -> None:
    validate_trips(make_trips())


def test_sans_cible_accepte() -> None:
    """Le jeu de test caché n'a ni duration_min ni arrival_ts."""
    validate_trips(make_trips().drop(columns=["duration_min", "arrival_ts"]))


@pytest.mark.parametrize(
    "colonne, valeur",
    [
        ("traffic_index", 1.5),  # hors [0, 1]
        ("weather", "neige"),  # météo inconnue
        ("duration_min", -3.0),  # durée négative
        ("line_id", "L99"),  # ligne inexistante
    ],
)
def test_valeur_interdite_rejetee(colonne: str, valeur: object) -> None:
    df = make_trips()
    df.loc[0, colonne] = valeur
    with pytest.raises(SchemaErrors):
        validate_trips(df)


def test_mode_incoherent_rejete() -> None:
    df = make_trips()
    df.loc[0, ["line_id", "mode"]] = ["L01", "bus"]  # L01 est un BRT, pas un bus
    with pytest.raises(SchemaErrors):
        validate_trips(df)


def test_trip_id_en_double_rejete() -> None:
    df = make_trips()
    df.loc[1, "trip_id"] = df.loc[0, "trip_id"]
    with pytest.raises(SchemaErrors):
        validate_trips(df)


# ---------------------------------------------------------------- stress
@pytest.mark.parametrize("generate", [pluie_extreme, greve_minibus, pannes_massives])
def test_scenario_reproductible_et_valide(generate: Callable[..., pd.DataFrame]) -> None:
    base = make_trips()
    a, b = generate(base, seed=1), generate(base, seed=1)
    pd.testing.assert_frame_equal(a, b)  # même graine => mêmes données
    validate_trips(a)  # toujours conforme au schéma
    pd.testing.assert_frame_equal(base, make_trips())  # la base n'est pas modifiée


def test_pluie_extreme() -> None:
    out = pluie_extreme(make_trips())
    assert (out["weather"] == "forte_pluie").all()
    assert out["traffic_index"].isna().mean() > 0.25
    assert out["duration_min"].mean() > make_trips()["duration_min"].mean()


def test_greve_minibus() -> None:
    out = greve_minibus(make_trips())
    assert "minibus" not in set(out["mode"])
    assert len(out) < len(make_trips())


def test_pannes_massives() -> None:
    base = make_trips()
    out = pannes_massives(base)
    ratio = out["duration_min"] / base["duration_min"]
    assert (ratio >= 0.99).all()  # aucune durée ne baisse
    assert (ratio > 1.9).mean() > 0.03  # une partie des trajets explose
