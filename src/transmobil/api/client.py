"""Petit client HTTP de l'API, utilisé par le tableau de bord (T25).

Bibliothèque standard uniquement. Chaque fonction renvoie (code HTTP, réponse JSON) :
le tableau de bord affiche ainsi un message clair au lieu de planter si l'API répond
404 (trajet inconnu), 422 (saisie invalide) ou 503 (modèle ou agent non branché).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import time
from pathlib import Path
from typing import Any

import pandas as pd

# Même variable que les pages d'Alizée (API_URL) ; TRANSMOBIL_API reste acceptée.
API_URL = os.environ.get("TRANSMOBIL_API") or os.environ.get("API_URL", "http://localhost:8000")
REPLAY_PATH = Path("data/replay/replay.csv")
STOPS_PATH = Path("data/raw/stops.csv")
TARGET = 0.90
ALERT = 0.85

Response = tuple[int, dict[str, Any]]


def _call(
    method: str, path: str, body: dict[str, Any] | None = None, params: dict[str, Any] | None = None
) -> Response:
    url = API_URL + path + (f"?{urllib.parse.urlencode(params)}" if params else "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        try:
            detail: dict[str, Any] = json.loads(err.read())
        except json.JSONDecodeError:
            detail = {"detail": str(err)}
        return err.code, detail
    except urllib.error.URLError as err:
        return 0, {"detail": f"API injoignable ({API_URL}) : {err.reason}"}


def health() -> Response:
    return _call("GET", "/health")


def predict(origin: str, dest: str, departure: str, confidence: float) -> Response:
    body = {"origin_stop": origin, "dest_stop": dest, "departure": departure, "confidence": confidence}
    return _call("POST", "/predict", body)


def explain(trip_id: str) -> Response:
    return _call("GET", f"/explain/{trip_id}")


def coverage(window_days: int = 7, segment: str | None = None) -> Response:
    params: dict[str, Any] = {"window_days": window_days}
    if segment:
        params["segment"] = segment
    return _call("GET", "/coverage", params=params)


def chat(message: str, session_id: str | None = None) -> Response:
    body: dict[str, Any] = {"message": message}
    if session_id:
        body["session_id"] = session_id
    return _call("POST", "/chat", body)


def stop_names(path: Path = STOPS_PATH) -> dict[str, tuple[str, str]]:
    """« S001 » -> (« Place de l'Indépendance », « Plateau »)."""
    stops = pd.read_csv(path)
    return {str(r.stop_id): (str(r.stop_name), str(r.commune)) for r in stops.itertuples()}


def stop_options(path: Path = STOPS_PATH) -> dict[str, str]:
    """« Nom (commune) — S001 » -> « S001 », trié par nom, pour les listes déroulantes."""
    stops = pd.read_csv(path)
    labels = {f"{r.stop_name} ({r.commune}) — {r.stop_id}": str(r.stop_id) for r in stops.itertuples()}
    return dict(sorted(labels.items()))


LINES_PATH = Path("data/raw/lines.csv")


def load_lines(path: Path = LINES_PATH) -> dict[str, list[str]]:
    """{« L08 » : [« S025 », « S018 », …]} : les arrêts de chaque ligne, dans l'ordre."""
    lines = pd.read_csv(path)
    return {str(r.line_id): str(r.stop_sequence).split(" > ") for r in lines.itertuples()}


def reachable_stops(origin: str, lines: dict[str, list[str]]) -> set[str]:
    """Arrêts qu'on peut atteindre depuis `origin` sans changer de bus."""
    found: set[str] = set()
    for stops in lines.values():
        if origin in stops:
            found.update(stops)
    found.discard(origin)
    return found


def stops_between_text(path: list[str]) -> str:
    """« aucun arrêt », « 1 arrêt », « 5 arrêts » entre le départ et l'arrivée."""
    n = max(len(path) - 2, 0)
    count = "aucun arrêt" if n == 0 else f"{n} arrêt" + ("s" if n > 1 else "")
    return f"{count} entre le départ et l'arrivée"


def trip_stops(line: list[str], origin: str, dest: str) -> list[str]:
    """Arrêts parcourus de `origin` à `dest` sur une ligne, dans le sens du trajet."""
    i, j = line.index(origin), line.index(dest)
    return line[i : j + 1] if i <= j else line[j : i + 1][::-1]


def replay_history(path: Path = REPLAY_PATH) -> pd.DataFrame | None:
    """Bilan jour par jour du script de rejeu (T24), au format long pour les graphiques."""
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in df.columns if c.startswith("couverture_") and c != "couverture_jour"]
    long = df.melt(id_vars="date", value_vars=cols, var_name="serie", value_name="couverture").dropna()
    long["serie"] = (
        long["serie"].str.replace("couverture_", "", regex=False).replace({"7j": "toutes lignes (7 j)"})
    )
    return long


SEGMENT_NAMES = {
    "tous": "Tous les modes",
    "brt": "BRT",
    "bus": "Bus",
    "minibus": "Minibus",
    "sec": "Temps sec",
    "pluie_legere": "Pluie légère",
    "forte_pluie": "Forte pluie",
}
LEVELS = {"ok": "✓ conforme", "warn": "⚠ à surveiller", "alert": "● alerte"}


def fr_number(value: float, digits: int = 1) -> str:
    """6.7 -> « 6,7 » (virgule décimale à la française)."""
    return f"{value:.{digits}f}".replace(".", ",")


def fr_percent(value: float) -> str:
    """0.858 -> « 85,8 % »."""
    return f"{fr_number(100 * value)} %"


def coverage_level(value: float) -> str:
    """État d'une couverture : « ok » (≥ 90 %), « warn » (85-90 %) ou « alert » (< 85 %)."""
    if value >= TARGET:
        return "ok"
    return "warn" if value >= ALERT else "alert"


def worst_segment(by_segment: dict[str, float]) -> tuple[str, float] | None:
    """Segment le plus bas, pour nommer la cause d'une alerte."""
    if not by_segment:
        return None
    name = min(by_segment, key=lambda k: by_segment[k])
    return name, by_segment[name]


def factor_label(factor: dict[str, Any]) -> str:
    """{« distance (km) », 1.02} -> « Distance (km) : 1,02 »."""
    name = str(factor["feature"])
    name = name[:1].upper() + name[1:]
    value = factor.get("value")
    if value is None:
        return name
    shown = fr_number(value, 2).rstrip("0").rstrip(",") if isinstance(value, float) else str(value)
    return f"{name} : {shown}"


WEATHER_WORDS = {"sec": "Temps sec", "pluie_legere": "Pluie légère", "forte_pluie": "Forte pluie"}
EVENT_WORDS = {
    "aucun": "Pas d'événement",
    "marche": "Jour de marché",
    "match": "Jour de match",
    "fete_religieuse": "Fête religieuse",
}


def plain_label(factor: dict[str, Any]) -> str:
    """Libellé en mots de tous les jours, le même dans le graphique et dans le résumé."""
    feature, value = str(factor["feature"]), factor.get("value")
    longer = float(factor["contribution_min"]) > 0
    if value is None:
        return factor_label(factor)
    if feature == "distance (km)":
        return f"{'Trajet long' if longer else 'Trajet court'} ({fr_number(float(value), 0)} km)"
    if feature == "nombre d'arrêts":
        return f"{'Beaucoup' if longer else 'Peu'} d'arrêts ({int(float(value))})"
    if feature == "indice de trafic":
        return "Beaucoup de circulation" if longer else "Peu de circulation"
    if feature == "mode":
        speed = "plus lent" if longer else "plus rapide"
        return f"Trajet en {'BRT' if value == 'brt' else value} ({speed} en moyenne)"
    if feature == "ligne":
        return f"Ligne {value} {'plus lente' if longer else 'plus rapide'} que la moyenne"
    if feature == "météo":
        return WEATHER_WORDS.get(str(value), str(value))
    if feature == "événement":
        return EVENT_WORDS.get(str(value), str(value))
    if feature == "heure de départ":
        return f"Départ à {str(value).replace(':', 'h')}"
    if feature == "jour de la semaine":
        return f"Départ un {value}"
    if feature == "week-end":
        return "Week-end" if float(value) else "Jour de semaine"
    return factor_label(factor)


def minutes_text(value: float) -> str:
    """34.1 -> « +34,1 min », -5.0 -> « −5,0 min »."""
    return ("+" if value > 0 else "−") + fr_number(abs(value)) + " min"


def factor_summary(factors: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    """Deux phrases simples : les 2 plus fortes raisons qui rallongent, la plus forte qui raccourcit.

    Ainsi le résumé donne toujours au moins une raison de chaque couleur quand il y en a.
    """
    ranked = sorted(factors, key=lambda f: abs(float(f["contribution_min"])), reverse=True)
    plus = [f for f in ranked if float(f["contribution_min"]) > 0]
    minus = [f for f in ranked if float(f["contribution_min"]) <= 0]

    def phrase(items: list[dict[str, Any]]) -> str:
        labels = [plain_label(f) for f in items]
        parts = [
            f"{lab[:1].lower()}{lab[1:]} → {minutes_text(f['contribution_min'])}"
            for lab, f in zip(labels, items, strict=True)
        ]
        return " ; ".join(parts)

    longer, shorter = (plus[:2], minus[:1]) if plus else ([], minus[:2])
    return (
        f"Ce qui rallonge le trajet : {phrase(longer)}." if longer else None,
        f"Ce qui le raccourcit : {phrase(shorter)}." if shorter else None,
    )


CONFIDENCE = 0.90  # promesse officielle de TransMobil, fixe dans le tableau de bord


def alert_message(segment: str, value: float) -> str:
    """« Alerte bus : cette semaine, seuls 78 trajets sur 100 … (objectif : 90). »"""
    who = "" if segment == "Global" else " " + (segment if segment.isupper() else segment.lower())
    return (
        f"Alerte{who} : cette semaine, seuls {round(100 * value)} trajets sur 100 "
        "sont arrivés dans l'intervalle annoncé (objectif : 90)."
    )


def mode_warning(mode: str, by_segment: dict[str, float]) -> str | None:
    """Avertissement simple si le mode du trajet est sous 85 % de couverture en ce moment."""
    value = by_segment.get(mode)
    if value is None or value >= ALERT:
        return None
    name = "BRT" if mode == "brt" else mode  # « du BRT », « du bus », « du minibus »
    return (
        f"Attention : en ce moment, les durées du {name} sont moins sûres que d'habitude. "
        "Partez un peu plus tôt."
    )


SERVICE_HOURS = list(range(5, 23))  # 05 h à 22 h : les heures proposées à l'usager
MINUTES = list(range(0, 60, 5))
FIRST_DEPARTURE = time(5, 0)
LAST_DEPARTURE = time(23, 0)  # service de 5h à 23h (README des données)
MSG_SAME_STOP = "Choisissez deux arrêts différents."
MSG_NIGHT = "Pas de bus à cette heure. Le service fonctionne de 5h à 23h."
MSG_DOWN = "Le service est indisponible pour le moment. Réessayez plus tard."


def stop_name(label: str) -> str:
    """« Golf Sud (Golf Sud) — S036 » -> « Golf Sud »."""
    return label.split(" — ")[0].split(" (")[0]


def check_trip(origin: str, dest: str, departure: time) -> str | None:
    """Message simple si la demande ne peut pas aboutir, None si elle est valable."""
    if origin == dest:
        return MSG_SAME_STOP
    if not FIRST_DEPARTURE <= departure < LAST_DEPARTURE:
        return MSG_NIGHT
    return None


def error_message(code: int, detail: Any, origin_label: str, dest_label: str) -> str:
    """Traduit une erreur de l'API en une phrase simple pour l'usager."""
    if code == 0 or code >= 500:
        return MSG_DOWN
    if code == 404 and "aucune ligne" in str(detail):
        return f"Aucun bus ne va directement de {stop_name(origin_label)} à {stop_name(dest_label)}."
    return f"La demande n'a pas pu aboutir ({detail})."


MONTHS = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]  # fmt: skip


def week_label(history: pd.DataFrame | None, days: int = 7) -> str | None:
    """« Semaine du 24 au 30 septembre 2025 » : les 7 jours finissant au dernier jour rejoué."""
    if history is None or history.empty:
        return None
    end = pd.Timestamp(history["date"].max())
    start = end - pd.Timedelta(days=days - 1)
    first = f"{start.day}" if start.month == end.month else f"{start.day} {MONTHS[start.month - 1]}"
    if start.year != end.year:
        first += f" {start.year}"
    return f"Semaine du {first} au {end.day} {MONTHS[end.month - 1]} {end.year}"


def interval_sentence(pred: dict[str, Any]) -> str:
    """Phrase affichée sous la prédiction."""
    return (
        f"Ligne {pred['line_id']} ({pred['mode']}) : environ {pred['q50']:.0f} min, "
        f"entre {pred['lower']:.0f} et {pred['upper']:.0f} min dans {pred['confidence']:.0%} des cas."
    )
