"""Générateur de scénarios de stress (tâche T05).

On part de trajets réels (par défaut : septembre, le mois de validation) et on les
pousse dans des conditions extrêmes, pour vérifier plus tard que nos intervalles
tiennent encore. Les coefficients ci-dessous sont des HYPOTHÈSES de travail
(nous ne connaissons pas le vrai simulateur) : ils sont regroupés dans SCENARIOS
pour être faciles à expliquer et à modifier.

Reproductible : même graine (seed) => exactement les mêmes données.

Utilisation :
    python -m transmobil.data.stress
-> écrit data/stress/{pluie_extreme,greve_minibus,pannes_massives}.parquet
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from transmobil.data.ingestion import load_trips, validate_trips

STRESS_DIR = Path("data/stress")
DEFAULT_SEED = 42

SCENARIOS = {
    # Toute la journée sous forte pluie : trafic plus dense, capteurs souvent en panne,
    # trajets en moyenne 35 % plus longs et plus variables.
    "pluie_extreme": {"traffic_add": 0.25, "missing_rate": 0.40, "factor": 1.35, "spread": 0.25},
    # Grève des minibus « Tata » : plus aucun minibus, les bus et BRT sont plus chargés.
    "greve_minibus": {"traffic_add": 0.15, "factor_bus": 1.20, "factor_brt": 1.05, "spread": 0.20},
    # Pannes et déviations en masse : 10 % des trajets durent 2 à 4 fois plus longtemps.
    "pannes_massives": {"rate": 0.10, "min_mult": 2.0, "max_mult": 4.0},
}


def _lognormal_factor(rng: np.random.Generator, n: int, mean: float, spread: float) -> np.ndarray:
    """Facteurs multiplicatifs > 0, de moyenne ~`mean` (queue à droite)."""
    return rng.lognormal(mean=np.log(mean) - spread**2 / 2, sigma=spread, size=n)


def _set_duration(df: pd.DataFrame, factor: np.ndarray) -> None:
    """Multiplie la durée (si présente) et recalcule arrival_ts pour rester cohérent."""
    if "duration_min" not in df:
        return
    df["duration_min"] = (df["duration_min"] * factor).round(1)
    if "arrival_ts" in df:
        df["arrival_ts"] = df["departure_ts"] + pd.to_timedelta(df["duration_min"], unit="min")


def pluie_extreme(trips: pd.DataFrame, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    p = SCENARIOS["pluie_extreme"]
    rng = np.random.default_rng(seed)
    df = trips.copy()
    n = len(df)
    df["weather"] = "forte_pluie"
    df["traffic_index"] = (df["traffic_index"] + p["traffic_add"]).clip(0, 1)
    df.loc[rng.random(n) < p["missing_rate"], "traffic_index"] = np.nan
    _set_duration(df, _lognormal_factor(rng, n, p["factor"], p["spread"]))
    return df.reset_index(drop=True)


def greve_minibus(trips: pd.DataFrame, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    p = SCENARIOS["greve_minibus"]
    rng = np.random.default_rng(seed)
    df = trips[trips["mode"] != "minibus"].copy()
    n = len(df)
    df["traffic_index"] = (df["traffic_index"] + p["traffic_add"]).clip(0, 1)
    mean = np.where(df["mode"] == "brt", p["factor_brt"], p["factor_bus"])
    _set_duration(df, _lognormal_factor(rng, n, 1.0, p["spread"]) * mean)
    return df.reset_index(drop=True)


def pannes_massives(trips: pd.DataFrame, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    p = SCENARIOS["pannes_massives"]
    rng = np.random.default_rng(seed)
    df = trips.copy()
    n = len(df)
    broken = rng.random(n) < p["rate"]
    factor = np.where(broken, rng.uniform(p["min_mult"], p["max_mult"], n), 1.0)
    _set_duration(df, factor)
    return df.reset_index(drop=True)


GENERATORS = {
    "pluie_extreme": pluie_extreme,
    "greve_minibus": greve_minibus,
    "pannes_massives": pannes_massives,
}


def main(seed: int = DEFAULT_SEED) -> None:
    trips = load_trips()
    base = trips[trips["departure_ts"].dt.month == 9]  # mois de validation
    STRESS_DIR.mkdir(parents=True, exist_ok=True)
    base_mean = base["duration_min"].mean()
    print(f"base (septembre) : {len(base):,} trajets, durée moyenne {base_mean:.1f} min")
    for name, generate in GENERATORS.items():
        scenario = validate_trips(generate(base, seed))
        scenario.to_parquet(STRESS_DIR / f"{name}.parquet", index=False)
        mean = scenario["duration_min"].mean()
        print(f"{name:16s}: {len(scenario):,} trajets, durée moyenne {mean:.1f} min")


if __name__ == "__main__":
    main()
