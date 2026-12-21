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
from pathlib import Path
from typing import Any

import pandas as pd

API_URL = os.environ.get("TRANSMOBIL_API", "http://localhost:8000")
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


def stop_options(path: Path = STOPS_PATH) -> dict[str, str]:
    """« Nom (commune) — S001 » -> « S001 », trié par nom, pour les listes déroulantes."""
    stops = pd.read_csv(path)
    labels = {f"{r.stop_name} ({r.commune}) — {r.stop_id}": str(r.stop_id) for r in stops.itertuples()}
    return dict(sorted(labels.items()))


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


def interval_sentence(pred: dict[str, Any]) -> str:
    """Phrase affichée sous la prédiction."""
    return (
        f"Ligne {pred['line_id']} ({pred['mode']}) : environ {pred['q50']:.0f} min, "
        f"entre {pred['lower']:.0f} et {pred['upper']:.0f} min dans {pred['confidence']:.0%} des cas."
    )
