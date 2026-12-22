"""Script de rejeu (EF4.4, tâche T24).

Injecte un flux de trajets jour par jour dans l'API : pour chaque trajet, POST /predict
(arrêts + heure de départ) puis POST /feedback (durée réelle). Après chaque jour, lit
GET /coverage (fenêtre glissante de 7 jours) et note la couverture, l'alerte et alpha.
On voit ainsi l'intervalle tenir (ou non) ses 90 % au fil des jours, et l'effet de l'ACI
dès qu'elle est branchée sur /feedback (partie B, T17).

Le flux doit contenir la durée réelle. Par défaut : septembre (mois de validation).
Pour les mois 10-12, il faudra les durées réelles du jeu de test (--input).

Utilisation (API lancée sur le port 8000) :
    python -m transmobil.api.replay                       # septembre, 100 trajets par jour
    python -m transmobil.api.replay --per-day 300 --input data/raw/mon_flux.csv
-> écrit data/replay/replay.csv (une ligne par jour)
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from transmobil.data.ingestion import load_trips

DEFAULT_API = "http://localhost:8000"
OUTPUT = Path("data/replay/replay.csv")
CONFIDENCE = 0.9

Post = Callable[[str, dict[str, Any]], dict[str, Any]]
Get = Callable[[str, dict[str, Any]], dict[str, Any]]


def http_client(base_url: str) -> tuple[Post, Get]:
    """Petits appels HTTP avec la bibliothèque standard (aucune dépendance en plus)."""

    def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            base_url + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result: dict[str, Any] = json.loads(resp.read())
            return result

    def get(path: str, params: dict[str, Any]) -> dict[str, Any]:
        with urllib.request.urlopen(f"{base_url}{path}?{urllib.parse.urlencode(params)}", timeout=30) as resp:
            result: dict[str, Any] = json.loads(resp.read())
            return result

    return post, get


def daily_sample(trips: pd.DataFrame, per_day: int, seed: int = 42) -> pd.DataFrame:
    """Jusqu'à `per_day` trajets tirés au hasard par jour, remis dans l'ordre chronologique."""
    day = pd.to_datetime(trips["departure_ts"]).dt.date
    parts = [g.sample(min(per_day, len(g)), random_state=seed) for _, g in trips.groupby(day)]
    return pd.concat(parts).sort_values("departure_ts").reset_index(drop=True)


def replay(trips: pd.DataFrame, post: Post, get: Get, window_days: int = 7) -> pd.DataFrame:
    """Rejoue le flux jour par jour et renvoie une ligne de bilan par jour."""
    rows = []
    for day, group in trips.groupby(pd.to_datetime(trips["departure_ts"]).dt.date):
        covered, alpha = [], None
        for trip in group.itertuples():
            pred = post(
                "/predict",
                {
                    "origin_stop": trip.origin_stop,
                    "dest_stop": trip.dest_stop,
                    "departure": pd.Timestamp(trip.departure_ts).isoformat(),
                    "confidence": CONFIDENCE,
                },
            )
            fb = post(
                "/feedback", {"trip_id": pred["trip_id"], "actual_duration_min": float(trip.duration_min)}
            )
            covered.append(bool(fb["covered"]))
            alpha = float(fb["alpha_t"])
        cov = get("/coverage", {"window_days": window_days})
        rows.append(
            {
                "date": day,
                "n_trajets": len(group),
                "couverture_jour": round(sum(covered) / len(covered), 4),
                f"couverture_{window_days}j": cov["coverage"],
                "alerte": cov["alert"],
                "alpha_t": alpha,
                **{f"couverture_{k}": v for k, v in cov["by_segment"].items()},
            }
        )
        print(
            f"{day} : {len(group):>4} trajets, couverture du jour {rows[-1]['couverture_jour']:.1%}, "
            f"sur {window_days} j {cov['coverage']:.1%}{'  ⚠ ALERTE' if cov['alert'] else ''}"
        )
    return pd.DataFrame(rows)


def main(api: str = DEFAULT_API, input_path: Path | None = None, per_day: int = 100) -> None:
    if input_path is None:
        trips = load_trips()
        trips = trips[trips["departure_ts"].dt.month == 9]
        print("Flux : septembre 2025 (validation)")
    else:
        trips = pd.read_csv(input_path, parse_dates=["departure_ts"])
        print(f"Flux : {input_path}")
    if "duration_min" not in trips:
        raise SystemExit("Le flux doit contenir la durée réelle (colonne duration_min).")

    post, get = http_client(api)
    result = replay(daily_sample(trips, per_day), post, get)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(
        f"\n{OUTPUT} écrit ({len(result)} jours). Couverture moyenne : {result['couverture_jour'].mean():.1%}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rejeu jour par jour dans l'API (T24)")
    parser.add_argument("--api", default=DEFAULT_API, help="adresse de l'API")
    parser.add_argument("--input", type=Path, default=None, help="flux CSV avec duration_min")
    parser.add_argument("--per-day", type=int, default=100, help="trajets rejoués par jour")
    args = parser.parse_args()
    main(args.api, args.input, args.per_day)
