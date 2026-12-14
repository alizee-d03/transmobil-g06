"""Construction des variables explicatives (features) pour TransMobil SA.

Règle d'or : on n'utilise QUE des informations connues au moment du départ.
`arrival_ts` est calculée à partir de la cible (`duration_min`) : c'est une
fuite de données, elle est supprimée dès l'entrée de `build_features`.
"""

from __future__ import annotations

import pandas as pd

TARGET = "duration_min"

# Colonnes interdites comme variables explicatives.
LEAKY_COLUMNS = ["arrival_ts"]

# Heures de pointe observées dans les données (min/km nettement plus élevé) :
# matin 7h-9h, soir 17h-20h.
MORNING_PEAK = (7, 9)
EVENING_PEAK = (17, 20)

CATEGORICAL_FEATURES = [
    "line_id",
    "mode",
    "origin_stop",
    "dest_stop",
    "weather",
    "event",
]

NUMERIC_FEATURES = [
    "n_stops",
    "distance_km",
    "traffic_index",          # laissé avec ses NaN (LightGBM les gère)
    "traffic_missing",        # 1 si le capteur est en panne (lié à la pluie)
    "driver_experience_y",
    "vehicle_age_y",
    "hour",
    "minute_of_day",
    "day_of_week",
    "is_weekend",
    "is_peak",
    "is_morning_peak",
    "is_evening_peak",
    "month",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_features(trips: pd.DataFrame) -> pd.DataFrame:
    """Renvoie un DataFrame avec `trip_id`, les features et la cible si présente.

    La cible est absente du jeu de test caché : la fonction marche dans les deux cas.
    """
    df = trips.drop(columns=LEAKY_COLUMNS, errors="ignore").copy()

    ts = pd.to_datetime(df["departure_ts"])
    hour = ts.dt.hour

    df["hour"] = hour
    df["minute_of_day"] = hour * 60 + ts.dt.minute
    df["day_of_week"] = ts.dt.dayofweek          # 0 = lundi, 6 = dimanche
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_morning_peak"] = hour.between(MORNING_PEAK[0], MORNING_PEAK[1] - 1).astype(int)
    df["is_evening_peak"] = hour.between(EVENING_PEAK[0], EVENING_PEAK[1] - 1).astype(int)
    df["is_peak"] = (df["is_morning_peak"] | df["is_evening_peak"]).astype(int)
    df["month"] = ts.dt.month
    df["traffic_missing"] = df["traffic_index"].isna().astype(int)

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("category")

    keep = ["trip_id", "departure_ts", *FEATURE_COLUMNS]
    if TARGET in df.columns:
        keep.append(TARGET)
    return df[keep]
