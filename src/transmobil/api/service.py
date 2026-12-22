"""Service de prédiction utilisé par l'API (tâche T20).

L'usager ne donne que : arrêt de départ, arrêt d'arrivée, heure, niveau de confiance.
Le service retrouve le reste :
- la ou les lignes qui relient les deux arrêts (lines.csv) et le nombre d'inter-arrêts ;
- la distance (table des trajets passés ; sinon part de la longueur de la ligne) ;
- la météo et l'événement du jour (calendrier ; sinon « sec », marché le dimanche) ;
- l'indice de trafic habituel de la ligne à cette heure (moyenne historique).
Puis : LightGBM quantile (T11) -> tri (T13) -> CQR (T14) au niveau de confiance demandé.
Si plusieurs lignes relient les arrêts, on renvoie la plus rapide (q50 le plus bas).

Le service entraîné est sauvegardé dans models/service.pkl pour que l'API démarre vite :
    python -m transmobil.api.service
"""

from __future__ import annotations

import importlib
import json
import pickle
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from transmobil.conformal.split_cqr import CQR
from transmobil.data.features import build_features
from transmobil.data.ingestion import RAW_DIR, load_calendar, load_lines, load_trips
from transmobil.quantile.crossing import fix_crossing
from transmobil.quantile.lgbm import BEST_PARAMS_PATH, LGBMQuantileModel, prepare

SERVICE_PATH = Path("models/service.pkl")
MODEL_VERSION = "lgbm-cqr-0.1.0"
METHOD = "cqr"

# Intervalle de base selon la confiance demandée : la paire de quantiles la plus étroite
# dont le niveau nominal couvre la demande ; la CQR ajuste ensuite au niveau exact.
BASE_PAIRS = [(0.50, "q25", "q75"), (0.80, "q10", "q90"), (0.90, "q05", "q95")]


# Noms lisibles des variables, pour les réponses de l'agent (explain_prediction).
FEATURE_LABELS = {
    "line_id": "ligne",
    "mode": "mode",
    "weather": "météo",
    "event": "événement",
    "n_stops": "nombre d'arrêts",
    "distance_km": "distance (km)",
    "traffic_index": "indice de trafic",
    "traffic_missing": "capteur de trafic en panne",
    "minute_of_day": "heure de départ",
    "day_of_week": "jour de la semaine",
    "is_weekend": "week-end",
}
DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


class UnknownRouteError(ValueError):
    """Aucune ligne TransMobil ne relie ces deux arrêts."""


@dataclass(frozen=True)
class TripContext:
    line_id: str
    mode: str
    n_stops: int
    distance_km: float


@dataclass(frozen=True)
class TripPrediction:
    line_id: str
    mode: str
    weather: str
    event: str
    q05: float
    q50: float
    q95: float
    lower: float
    upper: float
    confidence: float


def base_pair(confidence: float) -> tuple[str, str]:
    for level, low, high in BASE_PAIRS:
        if confidence <= level:
            return low, high
    return "q05", "q95"


class PredictionService:
    def __init__(
        self,
        model: LGBMQuantileModel,
        calib: pd.DataFrame,
        lines: pd.DataFrame,
        distances: dict[tuple[str, str, str], float],
        traffic: dict[tuple[str, int], float],
        calendar: dict[date, tuple[str, str]],
    ) -> None:
        self.model = model
        self.calib = calib  # duration_min + q05..q95 (août, croisement corrigé)
        self.lines = lines
        self.distances = distances
        self.traffic = traffic
        self.calendar = calendar
        self.version = MODEL_VERSION
        self._cqr: dict[float, CQR] = {}

    # ------------------------------------------------------------------ trajet
    def candidates(self, origin: str, dest: str) -> list[TripContext]:
        """Lignes qui desservent les deux arrêts (dans un sens ou dans l'autre)."""
        found = []
        for row in self.lines.itertuples():
            stops = str(row.stop_sequence).split(" > ")
            if origin in stops and dest in stops and origin != dest:
                gap = abs(stops.index(dest) - stops.index(origin))
                key = (str(row.line_id), origin, dest)
                distance = self.distances.get(key, float(row.length_km) * gap / (int(row.n_stops) - 1))
                found.append(TripContext(str(row.line_id), str(row.mode), gap, round(distance, 2)))
        if not found:
            raise UnknownRouteError(f"aucune ligne ne relie {origin} et {dest}")
        return found

    def conditions(self, departure: datetime) -> tuple[str, str]:
        """Météo et événement du jour : calendrier connu, sinon temps sec (marché le dimanche)."""
        if departure.date() in self.calendar:
            return self.calendar[departure.date()]
        return "sec", "marche" if departure.weekday() == 6 else "aucun"

    def _trip_rows(self, origin: str, dest: str, departure: datetime) -> pd.DataFrame:
        weather, event = self.conditions(departure)
        rows = []
        for i, ctx in enumerate(self.candidates(origin, dest)):
            rows.append(
                {
                    "trip_id": f"Q{i:06d}",
                    "line_id": ctx.line_id,
                    "mode": ctx.mode,
                    "origin_stop": origin,
                    "dest_stop": dest,
                    "n_stops": ctx.n_stops,
                    "distance_km": ctx.distance_km,
                    "departure_ts": pd.Timestamp(departure),
                    "weather": weather,
                    "event": event,
                    "traffic_index": self.traffic.get((ctx.line_id, departure.hour), np.nan),
                    "driver_experience_y": 5.0,
                    "vehicle_age_y": 5.0,
                }
            )
        return pd.DataFrame(rows)

    # --------------------------------------------------------------- intervalle
    def cqr(self, confidence: float) -> CQR:
        """CQR calibrée sur août pour ce niveau de confiance (mise en cache)."""
        key = round(confidence, 4)
        if key not in self._cqr:
            low, high = base_pair(confidence)
            self._cqr[key] = CQR(alpha=1 - confidence).fit(
                self.calib["duration_min"].to_numpy(), self.calib[low].to_numpy(), self.calib[high].to_numpy()
            )
        return self._cqr[key]

    def predict_all(
        self, origin: str, dest: str, departure: datetime, confidence: float = 0.9
    ) -> list[TripPrediction]:
        """Une prédiction par ligne qui relie les deux arrêts (pour compare_routes)."""
        trips = self._trip_rows(origin, dest, departure)
        quantiles = fix_crossing(self.model.predict(build_features(trips)))
        low, high = base_pair(confidence)
        lower, upper = self.cqr(confidence).predict(quantiles[low].to_numpy(), quantiles[high].to_numpy())
        return [
            TripPrediction(
                line_id=str(trips.loc[i, "line_id"]),
                mode=str(trips.loc[i, "mode"]),
                weather=str(trips.loc[i, "weather"]),
                event=str(trips.loc[i, "event"]),
                q05=float(quantiles.iloc[i]["q05"]),
                q50=float(quantiles.iloc[i]["q50"]),
                q95=float(quantiles.iloc[i]["q95"]),
                lower=max(float(lower[i]), 0.0),
                upper=float(upper[i]),
                confidence=confidence,
            )
            for i in range(len(trips))
        ]

    def predict(self, origin: str, dest: str, departure: datetime, confidence: float = 0.9) -> TripPrediction:
        """Prédiction de la ligne la plus rapide (q50 le plus bas)."""
        return min(self.predict_all(origin, dest, departure, confidence), key=lambda p: p.q50)

    def traffic_at(self, when: datetime) -> float | None:
        """Indice de trafic habituel à cette heure, moyenne de toutes les lignes."""
        values = [v for (_, hour), v in self.traffic.items() if hour == when.hour and not np.isnan(v)]
        return round(float(np.mean(values)), 3) if values else None

    def latest_departure(
        self, origin: str, dest: str, arrival_by: datetime, risk: float
    ) -> tuple[datetime, TripPrediction, float]:
        """Départ le plus tardif pour arriver avant `arrival_by` avec un risque de retard `risk`.

        Durée retenue : borne haute de la CQR au niveau 1 - 2 x risk (la borne haute d'un
        intervalle bilatéral à 1 - 2r estime le quantile 1 - r), ou q50 si risk = 0,5.
        La durée dépend de l'heure de départ : on alterne trois fois départ -> durée.
        """
        departure = arrival_by
        for _ in range(3):
            if risk < 0.5:
                preds = self.predict_all(origin, dest, departure, confidence=1 - 2 * risk)
                best = min(preds, key=lambda p: p.upper)
                duration = best.upper
            else:
                best = self.predict(origin, dest, departure, confidence=0.5)
                duration = best.q50
            departure = arrival_by - timedelta(minutes=duration)
        return departure.replace(second=0, microsecond=0), best, duration

    # ------------------------------------------------------------ explication
    def explain(
        self, origin: str, dest: str, line_id: str, departure: datetime, n_factors: int = 5
    ) -> list[dict[str, Any]]:
        """Les n facteurs qui pèsent le plus sur q50 (valeurs SHAP, en minutes).

        LightGBM calcule les valeurs SHAP exactes de ses arbres (TreeSHAP, même algorithme
        que shap.TreeExplainer) avec pred_contrib=True. Elles s'additionnent en log(durée) ;
        on les répartit en minutes au prorata, pour que leur somme fasse exactement
        q50 - (durée de référence du modèle).
        """
        trips = self._trip_rows(origin, dest, departure)
        trips = trips[trips["line_id"] == line_id] if (trips["line_id"] == line_id).any() else trips.iloc[:1]
        features = build_features(trips)
        x = prepare(features)
        contrib = np.asarray(self.model.models[0.5].predict(x, pred_contrib=True))[0]
        phi, base = contrib[:-1], float(contrib[-1])
        q50, base_min = float(np.exp(base + phi.sum())), float(np.exp(base))
        total = float(phi.sum())
        minutes = phi / total * (q50 - base_min) if abs(total) > 1e-9 else phi * q50
        order = np.argsort(-np.abs(minutes))[:n_factors]
        row = features.iloc[0]
        return [
            {
                "feature": FEATURE_LABELS.get(str(x.columns[i]), str(x.columns[i])),
                "value": _display(str(x.columns[i]), row[x.columns[i]]),
                "contribution_min": round(float(minutes[i]), 2),
            }
            for i in order
        ]

    # ------------------------------------------------------------- sauvegarde
    def save(self, path: Path = SERVICE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)


def _display(feature: str, value: Any) -> str | float | None:
    """Valeur lisible : 450 -> « 07:30 », 0 -> « lundi », NaN -> None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if feature == "minute_of_day":
        return f"{int(value) // 60:02d}:{int(value) % 60:02d}"
    if feature == "day_of_week":
        return DAYS[int(value)]
    if isinstance(value, (int, float, np.integer, np.floating)):
        return round(float(value), 3)
    return str(value)


def load_service(path: Path = SERVICE_PATH) -> PredictionService | None:
    """Recharge le service sauvegardé (fichier produit par nous-mêmes), ou None s'il manque."""
    if not path.exists():
        return None
    with path.open("rb") as f:
        service: Any = pickle.load(f)  # noqa: S301 - fichier local généré par build_service
    return service if isinstance(service, PredictionService) else None


@lru_cache(maxsize=1)
def _calendar_lookup() -> dict[date, tuple[str, str]]:
    cal = load_calendar()
    return {
        d.date(): (str(w), str(e)) for d, w, e in zip(cal["date"], cal["weather"], cal["event"], strict=True)
    }


def build_service() -> PredictionService:
    """Entraîne LightGBM (mois 1-7, paramètres Optuna) et prépare les tables de recherche."""
    params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))["best_params"]
    trips = load_trips(RAW_DIR / "transmobil_trips_2025_01_09.parquet")
    train = pd.read_parquet("data/processed/train.parquet")
    model = LGBMQuantileModel(params).fit(train)

    distances = {
        (str(line), str(o), str(d)): float(km)
        for (line, o, d), km in trips.groupby(["line_id", "origin_stop", "dest_stop"])["distance_km"]
        .median()
        .items()
    }
    hour = trips["departure_ts"].dt.hour
    traffic = {
        (str(line), int(h)): float(v)
        for (line, h), v in trips.groupby([trips["line_id"], hour])["traffic_index"].mean().items()
    }
    calib = api_calibration_set(model, trips, traffic)
    return PredictionService(model, calib, load_lines(), distances, traffic, _calendar_lookup())


def api_calibration_set(
    model: LGBMQuantileModel, trips: pd.DataFrame, traffic: dict[tuple[str, int], float]
) -> pd.DataFrame:
    """Quantiles d'août calculés DANS LES CONDITIONS DE L'API, pour calibrer la CQR.

    L'API ne connaît pas le trafic réel du moment : elle utilise le trafic habituel de la
    ligne à cette heure. Ses prédictions sont donc moins précises que celles du modèle
    évalué avec le vrai trafic. La CQR doit être calibrée dans les mêmes conditions que
    l'utilisation (échangeabilité), sinon l'intervalle est trop étroit (~80 % au rejeu).
    """
    august = trips[trips["departure_ts"].dt.month == 8].copy()
    hours = august["departure_ts"].dt.hour
    august["traffic_index"] = [
        traffic.get((str(line), int(h)), np.nan) for line, h in zip(august["line_id"], hours, strict=True)
    ]
    calib = fix_crossing(model.predict(build_features(august)))
    calib["duration_min"] = august["duration_min"].to_numpy()
    return calib.reset_index(drop=True)


def main() -> None:
    # Lancé avec « python -m », ce fichier s'appelle __main__ : on passe par le vrai nom du
    # module pour que le fichier sauvegardé référence transmobil.api.service.PredictionService
    # (sinon l'API, qui importe le module sous son vrai nom, ne peut pas le relire).
    module = importlib.import_module("transmobil.api.service")
    service = module.build_service()
    service.save()
    print(f"Service sauvegardé dans {SERVICE_PATH} ({MODEL_VERSION})")
    example = service.predict("S032", "S001", datetime(2025, 9, 15, 7, 30))
    print("Exemple Parcelles U17 -> Place de l'Indépendance, lundi 7h30 :", example)


if __name__ == "__main__":
    main()
