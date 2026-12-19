"""Stockage des prédictions et des retours réels dans SQLite (EF4.2, tâche T20).

Deux tables (schéma reproduit dans le rapport) :
- predictions : une ligne par appel à POST /predict ;
- feedbacks   : une ligne par durée réelle reçue sur POST /feedback.

On utilise le module sqlite3 de Python et du SQL simple : pas de serveur à installer,
la base est un fichier (data/transmobil.db par défaut, ou TRANSMOBIL_DB).
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(os.environ.get("TRANSMOBIL_DB", "data/transmobil.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id       TEXT    NOT NULL UNIQUE,
    created_at    TEXT    NOT NULL,
    origin_stop   TEXT    NOT NULL,
    dest_stop     TEXT    NOT NULL,
    line_id       TEXT    NOT NULL,
    mode          TEXT    NOT NULL,
    departure     TEXT    NOT NULL,
    weather       TEXT    NOT NULL,
    event         TEXT    NOT NULL,
    confidence    REAL    NOT NULL,
    q05           REAL    NOT NULL,
    q50           REAL    NOT NULL,
    q95           REAL    NOT NULL,
    lower         REAL    NOT NULL,
    upper         REAL    NOT NULL,
    method        TEXT    NOT NULL,
    model_version TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS feedbacks (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id             TEXT    NOT NULL REFERENCES predictions(trip_id),
    created_at          TEXT    NOT NULL,
    actual_duration_min REAL    NOT NULL,
    covered             INTEGER NOT NULL,
    alpha_t             REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedbacks_trip ON feedbacks(trip_id);
"""


@dataclass(frozen=True)
class StoredPrediction:
    trip_id: str
    origin_stop: str
    dest_stop: str
    line_id: str
    mode: str
    weather: str
    departure: datetime
    q50: float
    confidence: float
    lower: float
    upper: float


class Database:
    """Petite couche d'accès : ouvre une connexion par opération (sûr avec FastAPI)."""

    def __init__(self, path: Path | str = DEFAULT_DB_PATH) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Ouvre une connexion, enregistre (commit) si tout va bien, et la ferme toujours."""
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:  # commit, ou rollback en cas d'erreur
                yield conn
        finally:
            conn.close()

    def insert_prediction(self, row: dict[str, Any]) -> str:
        """Enregistre une prédiction et renvoie son trip_id (P000001, P000002, ...)."""
        columns = [c for c in row if c != "trip_id"]
        with self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO predictions (trip_id, created_at, {', '.join(columns)}) "
                f"VALUES ('pending', ?, {', '.join('?' for _ in columns)})",
                [datetime.now().isoformat(timespec="seconds"), *(_to_sql(row[c]) for c in columns)],
            )
            trip_id = f"P{cur.lastrowid:06d}"
            conn.execute("UPDATE predictions SET trip_id = ? WHERE id = ?", (trip_id, cur.lastrowid))
        return trip_id

    def get_prediction(self, trip_id: str) -> StoredPrediction | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT trip_id, origin_stop, dest_stop, line_id, mode, weather, departure, q50, "
                "confidence, lower, upper "
                "FROM predictions WHERE trip_id = ?",
                (trip_id,),
            ).fetchone()
        if r is None:
            return None
        return StoredPrediction(
            trip_id=r["trip_id"],
            origin_stop=r["origin_stop"],
            dest_stop=r["dest_stop"],
            line_id=r["line_id"],
            mode=r["mode"],
            weather=r["weather"],
            departure=datetime.fromisoformat(r["departure"]),
            q50=r["q50"],
            confidence=r["confidence"],
            lower=r["lower"],
            upper=r["upper"],
        )

    def insert_feedback(self, trip_id: str, actual: float, covered: bool, alpha_t: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO feedbacks (trip_id, created_at, actual_duration_min, covered, alpha_t) "
                "VALUES (?, ?, ?, ?, ?)",
                (trip_id, datetime.now().isoformat(timespec="seconds"), actual, int(covered), alpha_t),
            )

    def count_predictions(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])

    def recent_feedbacks(self, window_days: int) -> list[sqlite3.Row]:
        """Retours dont le départ tombe dans les `window_days` derniers jours de données.

        La fenêtre se cale sur le départ le plus récent ayant un retour (et non sur
        l'horloge), pour que le rejeu des mois 10-12 donne une couverture glissante.
        """
        with self._connect() as conn:
            last = conn.execute(
                "SELECT MAX(p.departure) FROM feedbacks f JOIN predictions p USING (trip_id)"
            ).fetchone()[0]
            if last is None:
                return []
            start = (datetime.fromisoformat(last) - timedelta(days=window_days)).isoformat()
            return list(
                conn.execute(
                    "SELECT p.mode, p.line_id, p.weather, f.covered "
                    "FROM feedbacks f JOIN predictions p USING (trip_id) WHERE p.departure > ?",
                    (start,),
                ).fetchall()
            )


def _to_sql(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value
