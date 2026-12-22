"""Exécution des 7 outils de l'agent (T15 : resolve_stop et predict_trip ; T19 : les 5 autres).

Règle du cahier des charges : l'agent n'accède aux modèles QUE par l'API
(voir API_ROUTES). resolve_stop lit seulement la liste des arrêts.
Toute erreur est renvoyée au LLM sous la forme {"error": "..."} pour qu'il se corrige.
"""

from __future__ import annotations

import csv
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from transmobil.agent.schemas import (
    TOOLS,
    ResolveStopInput,
    ToolArgumentError,
    validate_arguments,
)

# Outil -> (méthode HTTP, route de l'API). « {trip_id} » est remplacé par l'argument.
API_ROUTES = {
    "get_conditions": ("GET", "/conditions"),
    "predict_trip": ("POST", "/predict"),
    "compare_routes": ("POST", "/compare"),
    "latest_departure": ("POST", "/latest-departure"),
    "explain_prediction": ("GET", "/explain/{trip_id}"),
    "report_feedback": ("POST", "/feedback"),
}
NOT_FOUND = {
    "explain_prediction": "trip_id inconnu : utilise le trip_id renvoyé par predict_trip",
    "report_feedback": "trip_id inconnu : utilise le trip_id renvoyé par predict_trip",
}
NO_ROUTE = "aucune ligne TransMobil ne relie ces deux arrêts"
STOPS_PATH = Path("data/raw/stops.csv")
MIN_SCORE = 0.6  # en dessous, l'arrêt n'est pas proposé
CONTAINS_SCORE = 0.9  # score donné quand le nom de l'arrêt contient la requête
MAX_CANDIDATES = 5


def normalize(text: str) -> str:
    """Minuscules, sans accents ni tirets : « Gare-Petersen » -> « gare petersen »."""
    no_accents = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(no_accents.lower().replace("-", " ").split())


@lru_cache(maxsize=1)
def load_stops(path: Path = STOPS_PATH) -> tuple[dict[str, str], ...]:
    """Lit stops.csv une seule fois (mis en cache)."""
    with path.open(encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


def resolve_stop(query: str, stops: tuple[dict[str, str], ...]) -> dict[str, Any]:
    """Arrêts dont le nom ressemble à `query`, du plus au moins similaire.

    - nom exact : un seul candidat (pas d'ambiguïté) ;
    - sinon, si des noms contiennent la requête, on ne garde qu'eux ;
    - sinon, recherche floue (score >= MIN_SCORE).
    """
    q = normalize(query)
    scored: list[tuple[float, dict[str, str]]] = []
    for stop in stops:
        name = normalize(stop["stop_name"])
        score = SequenceMatcher(None, q, name).ratio()
        if q in name:  # « petersen » est contenu dans « gare petersen »
            score = max(score, CONTAINS_SCORE)
        scored.append((score, stop))

    ranked = sorted(scored, key=lambda pair: pair[0], reverse=True)
    if ranked and ranked[0][0] == 1.0:  # nom exact : pas d'ambiguïté
        best = ranked[:1]
    else:
        contains = [(score, stop) for score, stop in ranked if score >= CONTAINS_SCORE]
        pool = contains or ranked  # si des noms contiennent la requête, on ne garde qu'eux
        best = [(score, stop) for score, stop in pool if score >= MIN_SCORE][:MAX_CANDIDATES]

    candidates = [
        {
            "stop_id": stop["stop_id"],
            "stop_name": stop["stop_name"],
            "commune": stop["commune"],
            "score": round(score, 3),
        }
        for score, stop in best
    ]
    return {"candidates": candidates}


def unknown_stops(*stop_ids: str) -> list[str]:
    """Identifiants qui n'existent pas dans stops.csv (ex. inventés par le LLM)."""
    known = {stop["stop_id"] for stop in load_stops()}
    return [stop_id for stop_id in stop_ids if stop_id not in known]


def execute_tool(name: str, arguments: dict[str, Any], api: httpx.Client) -> dict[str, Any]:
    """Valide les arguments, exécute l'outil, valide la sortie. Ne lève jamais d'exception."""
    try:
        args = validate_arguments(name, arguments)
    except ToolArgumentError as exc:
        return {"error": str(exc)}

    try:
        if isinstance(args, ResolveStopInput):
            result: dict[str, Any] = resolve_stop(args.query, load_stops())
        else:
            # Valeurs par défaut non envoyées : sans niveau demandé, l'API applique celui de l'ACI.
            payload = args.model_dump(mode="json", exclude_unset=True)
            stop_ids = [payload[key] for key in ("origin_stop", "dest_stop") if key in payload]
            unknown = unknown_stops(*stop_ids)
            if unknown:
                return {
                    "error": f"arrêt(s) inconnu(s) : {', '.join(unknown)}. "
                    "Utilise exactement le stop_id renvoyé par resolve_stop."
                }
            method, route = API_ROUTES[name]
            url = route.format(**payload)
            if method == "GET":
                params = {k: v for k, v in payload.items() if f"{{{k}}}" not in route}
                response = api.get(url, params=params)
            else:
                response = api.post(url, json=payload)
            if response.status_code == 404:
                return {"error": NOT_FOUND.get(name, NO_ROUTE)}
            if response.status_code == 422:
                return {"error": f"requête refusée par l'API : {response.json().get('detail')}"}
            response.raise_for_status()
            result = response.json()
    except httpx.HTTPError as exc:
        return {"error": f"service de prédiction indisponible ({exc.__class__.__name__})"}

    output: dict[str, Any] = TOOLS[name].output_model.model_validate(result).model_dump(mode="json")
    return output
