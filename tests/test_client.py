"""Tests T25 : client HTTP du tableau de bord (API simulée, sans réseau)."""

import io
import json
import urllib.error
from datetime import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from transmobil.api import client


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_appel_reussi(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_urlopen(req: Any, timeout: float) -> FakeResponse:
        seen["url"], seen["method"], seen["body"] = req.full_url, req.get_method(), req.data
        return FakeResponse(json.dumps({"trip_id": "P000001"}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    code, body = client.predict("S032", "S001", "2025-10-06T07:30:00", 0.9)
    assert code == 200 and body == {"trip_id": "P000001"}
    assert seen["url"].endswith("/predict") and seen["method"] == "POST"
    assert json.loads(seen["body"])["origin_stop"] == "S032"


def test_erreur_http_renvoyee_proprement(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(req: Any, timeout: float) -> FakeResponse:
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b'{"detail": "inconnu"}'))  # type: ignore[arg-type]

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert client.explain("P999999") == (404, {"detail": "inconnu"})


def test_api_injoignable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(req: Any, timeout: float) -> FakeResponse:
        raise urllib.error.URLError("refusé")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    code, body = client.health()
    assert code == 0 and "injoignable" in body["detail"]


def test_parametres_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    def fake_urlopen(req: Any, timeout: float) -> FakeResponse:
        urls.append(req.full_url)
        return FakeResponse(b"{}")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client.coverage(7)
    client.coverage(7, "brt")
    client.chat("bonjour", "s1")
    assert urls[0].endswith("/coverage?window_days=7")
    assert urls[1].endswith("/coverage?window_days=7&segment=brt")
    assert urls[2].endswith("/chat")


def test_arrets_et_historique(tmp_path: Path) -> None:
    stops = tmp_path / "stops.csv"
    pd.DataFrame(
        {"stop_id": ["S002", "S001"], "stop_name": ["Gare", "Place"], "commune": ["Plateau", "Plateau"]}
    ).to_csv(stops, index=False)
    assert list(client.stop_options(stops).values()) == ["S002", "S001"]  # trié par nom

    assert client.replay_history(tmp_path / "absent.csv") is None
    replay = tmp_path / "replay.csv"
    pd.DataFrame(
        {
            "date": ["2025-09-01", "2025-09-02"],
            "couverture_jour": [0.8, 0.9],
            "couverture_7j": [0.8, 0.85],
            "couverture_bus": [0.7, 0.8],
            "alerte": [True, False],
        }
    ).to_csv(replay, index=False)
    history = client.replay_history(replay)
    assert history is not None
    assert set(history["serie"]) == {"toutes lignes (7 j)", "bus"}
    assert len(history) == 4


def test_format_francais() -> None:
    assert client.fr_number(6.7) == "6,7"
    assert client.fr_percent(0.858) == "85,8 %"


def test_niveaux_de_couverture() -> None:
    assert client.coverage_level(0.91) == "ok"
    assert client.coverage_level(0.867) == "warn"
    assert client.coverage_level(0.818) == "alert"
    assert client.worst_segment({"BRT": 0.818, "Bus": 0.867}) == ("BRT", 0.818)
    assert client.worst_segment({}) is None


def test_libelle_des_facteurs() -> None:
    assert client.factor_label({"feature": "distance (km)", "value": 1.02}) == "Distance (km) : 1,02"
    assert client.factor_label({"feature": "ligne", "value": "L08"}) == "Ligne : L08"
    assert client.factor_label({"feature": "indice de trafic", "value": 3.0}) == "Indice de trafic : 3"
    assert client.factor_label({"feature": "météo", "value": None}) == "Météo"


def test_controles_avant_appel() -> None:
    assert client.check_trip("S001", "S001", time(8, 0)) == client.MSG_SAME_STOP
    assert client.check_trip("S032", "S001", time(4, 30)) == client.MSG_NIGHT
    assert client.check_trip("S032", "S001", time(23, 0)) == client.MSG_NIGHT
    assert client.check_trip("S032", "S001", time(5, 0)) is None
    assert client.check_trip("S032", "S001", time(22, 55)) is None


def test_heures_proposees_toutes_valables() -> None:
    assert client.SERVICE_HOURS[0] == 5 and client.SERVICE_HOURS[-1] == 22
    for h in client.SERVICE_HOURS:
        for m in client.MINUTES:
            assert client.check_trip("S032", "S001", time(h, m)) is None


def test_messages_d_erreur_simples() -> None:
    golf, place = "Golf Sud (Golf Sud) — S036", "Place de l'Indépendance (Plateau) — S001"
    assert client.stop_name(golf) == "Golf Sud"
    assert (
        client.error_message(404, "aucune ligne ne relie S036 et S001", golf, place)
        == "Aucun bus ne va directement de Golf Sud à Place de l'Indépendance."
    )
    assert client.error_message(0, "injoignable", golf, place) == client.MSG_DOWN
    assert client.error_message(503, "modèle non chargé", golf, place) == client.MSG_DOWN
    assert "n'a pas pu aboutir" in client.error_message(422, "saisie invalide", golf, place)


def test_avertissement_par_mode() -> None:
    cov = {"brt": 0.818, "bus": 0.867}
    assert client.mode_warning("brt", cov) == (
        "Attention : en ce moment, les durées du BRT sont moins sûres que d'habitude. Partez un peu plus tôt."
    )
    assert client.mode_warning("bus", cov) is None
    assert client.mode_warning("minibus", cov) is None


FACTORS = [
    {"feature": "distance (km)", "value": 13.28, "contribution_min": 34.1},
    {"feature": "nombre d'arrêts", "value": 13.0, "contribution_min": 13.0},
    {"feature": "indice de trafic", "value": 0.2, "contribution_min": -5.0},
    {"feature": "mode", "value": "bus", "contribution_min": 2.4},
    {"feature": "ligne", "value": "L08", "contribution_min": 0.5},
]


def test_libelles_simples() -> None:
    assert [client.plain_label(f) for f in FACTORS] == [
        "Trajet long (13 km)",
        "Beaucoup d'arrêts (13)",
        "Peu de circulation",
        "Trajet en bus (plus lent en moyenne)",
        "Ligne L08 plus lente que la moyenne",
    ]
    assert (
        client.plain_label({"feature": "météo", "value": "forte_pluie", "contribution_min": 3})
        == "Forte pluie"
    )
    assert client.minutes_text(-5.0) == "−5,0 min"


def test_resume_des_facteurs() -> None:
    longer, shorter = client.factor_summary(FACTORS)
    assert (
        longer
        == "Ce qui rallonge le trajet : trajet long (13 km) → +34,1 min ; beaucoup d'arrêts (13) → +13,0 min."
    )
    assert shorter == "Ce qui le raccourcit : peu de circulation → −5,0 min."
    assert client.factor_summary(FACTORS[:1]) == (
        "Ce qui rallonge le trajet : trajet long (13 km) → +34,1 min.",
        None,
    )


def test_phrase_intervalle() -> None:
    pred = {"line_id": "L08", "mode": "bus", "q50": 6.7, "lower": 3.5, "upper": 11.8, "confidence": 0.9}
    assert (
        client.interval_sentence(pred)
        == "Ligne L08 (bus) : environ 7 min, entre 4 et 12 min dans 90% des cas."
    )


def test_filtre_et_plan_de_ligne(tmp_path: Path) -> None:
    lines_csv = tmp_path / "lines.csv"
    pd.DataFrame(
        {
            "line_id": ["L01", "L02"],
            "stop_sequence": ["S001 > S002 > S003 > S004", "S005 > S003 > S006"],
        }
    ).to_csv(lines_csv, index=False)
    lines = client.load_lines(lines_csv)
    assert client.reachable_stops("S003", lines) == {"S001", "S002", "S004", "S005", "S006"}
    assert client.reachable_stops("S001", lines) == {"S002", "S003", "S004"}
    assert client.trip_stops(lines["L01"], "S001", "S003") == ["S001", "S002", "S003"]
    assert client.trip_stops(lines["L01"], "S004", "S002") == ["S004", "S003", "S002"]  # sens inverse


def test_noms_des_arrets(tmp_path: Path) -> None:
    stops = tmp_path / "stops.csv"
    pd.DataFrame({"stop_id": ["S001"], "stop_name": ["Place"], "commune": ["Plateau"]}).to_csv(
        stops, index=False
    )
    assert client.stop_names(stops) == {"S001": ("Place", "Plateau")}


def test_resume_garde_une_raison_de_chaque_couleur() -> None:
    factors = [
        {"feature": "ligne", "value": "L09", "contribution_min": 2.8},
        {"feature": "indice de trafic", "value": 0.7, "contribution_min": 2.8},
        {"feature": "mode", "value": "bus", "contribution_min": 2.0},
        {"feature": "nombre d'arrêts", "value": 3.0, "contribution_min": -1.8},
        {"feature": "distance (km)", "value": 3.1, "contribution_min": -1.0},
    ]
    longer, shorter = client.factor_summary(factors)
    assert longer == (
        "Ce qui rallonge le trajet : ligne L09 plus lente que la moyenne → +2,8 min ; "
        "beaucoup de circulation → +2,8 min."
    )
    assert shorter == "Ce qui le raccourcit : peu d'arrêts (3) → −1,8 min."


def test_phrase_d_alerte() -> None:
    assert client.alert_message("Bus", 0.78) == (
        "Alerte bus : cette semaine, seuls 78 trajets sur 100 "
        "sont arrivés dans l'intervalle annoncé (objectif : 90)."
    )
    assert client.alert_message("BRT", 0.821).startswith("Alerte BRT : cette semaine, seuls 82 trajets")
    assert client.alert_message("Global", 0.814).startswith("Alerte : cette semaine, seuls 81 trajets")


def test_dates_de_la_semaine() -> None:
    sept = pd.DataFrame({"date": pd.to_datetime(["2025-09-01", "2025-09-30"])})
    assert client.week_label(sept) == "Semaine du 24 au 30 septembre 2025"
    sept_start = pd.DataFrame({"date": pd.to_datetime(["2025-09-03"])})
    assert client.week_label(sept_start) == "Semaine du 28 août au 3 septembre 2025"
    new_year = pd.DataFrame({"date": pd.to_datetime(["2026-01-02"])})
    assert client.week_label(new_year) == "Semaine du 27 décembre 2025 au 2 janvier 2026"
    assert client.week_label(None) is None


def test_nombre_d_arrets_intermediaires() -> None:
    assert client.stops_between_text(["S1", "S2"]) == "aucun arrêt entre le départ et l'arrivée"
    assert client.stops_between_text(["S1", "S2", "S3"]) == "1 arrêt entre le départ et l'arrivée"
    assert client.stops_between_text(["S1", "S2", "S3", "S4"]) == "2 arrêts entre le départ et l'arrivée"
