"""Découpage temporel imposé (tâche T07). Le chargement vient de ingestion.py (T05).

Mois 1-7 : entraînement | mois 8 : calibration conforme | mois 9 : validation.
Jamais de découpage aléatoire (pénalité : couverture du test caché notée 0).

Utilisation :
    python -m transmobil.data.split
-> écrit data/processed/{train,calib,valid}.parquet
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from transmobil.data.features import build_features
from transmobil.data.ingestion import load_trips, validate_trips

PROCESSED_DIR = Path("data/processed")

SPLITS = {
    "train": range(1, 8),   # janvier -> juillet
    "calib": [8],           # août
    "valid": [9],           # septembre
}


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    month = pd.to_datetime(df["departure_ts"]).dt.month
    return {name: df[month.isin(months)].reset_index(drop=True) for name, months in SPLITS.items()}


def main() -> None:
    features = build_features(validate_trips(load_trips()))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in temporal_split(features).items():
        part.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
        print(f"{name:5s} : {len(part):>7,d} trajets")


if __name__ == "__main__":
    main()
