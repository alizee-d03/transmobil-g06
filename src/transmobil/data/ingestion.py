"""Ingestion et validation des données TransMobil SA (tâche T05).

- `load_*` : chargent les fichiers bruts de data/raw/.
- `TRIPS_SCHEMA` : règles que chaque trajet doit respecter (pandera).
- `validate_trips` : vérifie un DataFrame et lève une erreur claire s'il est incorrect.

Utilisation :
    python -m transmobil.data.ingestion
-> charge et valide les trajets, affiche un résumé.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

try:  # pandera >= 0.24
    import pandera.pandas as pa
except ImportError:  # versions plus anciennes
    import pandera as pa  # type: ignore[no-redef]

RAW_DIR = Path("data/raw")
TRIPS_FILE = "transmobil_trips_2025_01_09.parquet"

# Valeurs autorisées (dictionnaire de données).
MODES = ["bus", "brt", "minibus"]
WEATHERS = ["sec", "pluie_legere", "forte_pluie"]
EVENTS = ["aucun", "marche", "match", "fete_religieuse"]

# Mode de chaque ligne : L01-L02 BRT, L13-L15 minibus, les autres bus.
LINE_MODE = {f"L{i:02d}": "bus" for i in range(1, 16)}
LINE_MODE.update({"L01": "brt", "L02": "brt", "L13": "minibus", "L14": "minibus", "L15": "minibus"})


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def load_trips(path: Path | None = None) -> pd.DataFrame:
    """Charge les trajets (parquet ou csv), triés par heure de départ."""
    path = path or RAW_DIR / TRIPS_FILE
    if Path(path).suffix == ".csv":
        trips = pd.read_csv(path, parse_dates=["departure_ts", "arrival_ts"])
    else:
        trips = pd.read_parquet(path)
    trips["departure_ts"] = pd.to_datetime(trips["departure_ts"])
    return trips.sort_values("departure_ts").reset_index(drop=True)


def load_stops() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "stops.csv")


def load_lines() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "lines.csv")


def load_calendar() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "calendar_2025_01_09.csv", parse_dates=["date"])


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _mode_matches_line(df: pd.DataFrame) -> pd.Series:
    return df["mode"] == df["line_id"].map(LINE_MODE)


TRIPS_SCHEMA = pa.DataFrameSchema(
    {
        "trip_id": pa.Column(str, pa.Check.str_matches(r"^T\d{6}$"), unique=True),
        "line_id": pa.Column(str, pa.Check.isin(list(LINE_MODE))),
        "mode": pa.Column(str, pa.Check.isin(MODES)),
        "origin_stop": pa.Column(str, pa.Check.str_matches(r"^S\d{3}$")),
        "dest_stop": pa.Column(str, pa.Check.str_matches(r"^S\d{3}$")),
        "n_stops": pa.Column(int, pa.Check.ge(1)),
        "distance_km": pa.Column(float, pa.Check.gt(0)),
        "departure_ts": pa.Column(
            "datetime64[ns]",
            pa.Check(lambda s: s.dt.hour.between(5, 22), error="service de 5 h à 23 h"),
        ),
        "weather": pa.Column(str, pa.Check.isin(WEATHERS)),
        "event": pa.Column(str, pa.Check.isin(EVENTS)),
        "traffic_index": pa.Column(float, pa.Check.in_range(0, 1), nullable=True),
        "driver_experience_y": pa.Column(float, pa.Check.ge(0)),
        "vehicle_age_y": pa.Column(float, pa.Check.ge(0)),
        # Absentes du jeu de test caché : facultatives.
        "duration_min": pa.Column(float, pa.Check.gt(0), required=False),
        "arrival_ts": pa.Column("datetime64[ns]", required=False),
    },
    checks=[pa.Check(_mode_matches_line, error="le mode ne correspond pas à la ligne")],
    coerce=True,
)


def validate_trips(df: pd.DataFrame) -> pd.DataFrame:
    """Renvoie le DataFrame validé, ou lève une erreur listant les lignes fautives."""
    return TRIPS_SCHEMA.validate(df, lazy=True)


def main() -> None:
    trips = validate_trips(load_trips())
    print(f"{len(trips):,} trajets valides")
    print(f"du {trips['departure_ts'].min()} au {trips['departure_ts'].max()}")
    print(f"traffic_index manquant : {trips['traffic_index'].isna().mean():.1%}")


if __name__ == "__main__":
    main()
