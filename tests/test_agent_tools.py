"""Tests T19 : chacun des 7 outils de l'agent, avec une fausse API (httpx.MockTransport)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from transmobil.agent import tools
from transmobil.agent.tools import execute_tool

STOPS = (
    {"stop_id": "S002", "stop_name": "Gare Petersen", "commune": "Plateau"},
    {"stop_id": "S032", "stop_name": "Parcelles U17", "commune": "Parcelles Assainies"},
    {"stop_id": "S033", "stop_name": "Parcelles U26", "commune": "Parcelles Assainies"},
)
RESPONSES: dict[str, Any] = {
    "/conditions": {
        "when": "2025-10-06T07:30:00",
        "weather": "sec",
        "event": "aucun",
        "traffic_index": None,
    },
    "/predict": {
        "trip_id": "P000001",
        "line_id": "L02",
        "mode": "bus",
        "q50": 31.2,
        "lower": 24.0,
        "upper": 42.5,
        "confidence": 0.9,
        "method": "cqr",
    },
    "/compare": {
        "routes": [
            {"rank": 1, "line_id": "L02", "mode": "bus", "q50": 31.2, "lower": 24.0, "upper": 42.5},
            {"rank": 2, "line_id": "L01", "mode": "brt", "q50": 28.0, "lower": 20.0, "upper": 47.0},
        ]
    },
    "/latest-departure": {
        "latest_departure": "2025-10-06T08:17:00",
        "line_id": "L02",
        "quantile_used": "q95",
        "duration_min": 42.5,
    },
    "/explain/P000001": {
        "trip_id": "P000001",
        "q50": 31.2,
        "factors": [
            {"feature": f, "value": None, "contribution_min": 3.0 - i}
            for i, f in enumerate(["heure de départ", "distance (km)", "météo", "ligne", "mode"])
        ],
    },
    "/feedback": {"trip_id": "P000001", "covered": True, "alpha_t": 0.1, "message": "ok"},
}
TRIP = {"origin_stop": "S032", "dest_stop": "S002"}


class FakeAPI:
    """Répond selon la route ; garde les requêtes reçues."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, json={"detail": "refusé"})
        if request.url.path not in RESPONSES:
            return httpx.Response(404, json={"detail": "inconnu"})
        return httpx.Response(200, json=RESPONSES[request.url.path])


@pytest.fixture(autouse=True)
def fake_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "load_stops", lambda: STOPS)


def client(fake: FakeAPI) -> httpx.Client:
    return httpx.Client(base_url="http://test", transport=httpx.MockTransport(fake))


@pytest.mark.parametrize(
    ("name", "arguments", "path"),
    [
        ("get_conditions", {"when": "2025-10-06T07:30:00"}, "/conditions"),
        ("predict_trip", {**TRIP, "departure": "2025-10-06T07:30:00"}, "/predict"),
        ("compare_routes", {**TRIP, "departure": "2025-10-06T07:30:00"}, "/compare"),
        ("latest_departure", {**TRIP, "arrival_by": "2025-10-06T09:00:00"}, "/latest-departure"),
        ("explain_prediction", {"trip_id": "P000001"}, "/explain/P000001"),
        ("report_feedback", {"trip_id": "P000001", "actual_duration_min": 35.0}, "/feedback"),
    ],
)
def test_chaque_outil_appelle_sa_route(name: str, arguments: dict[str, Any], path: str) -> None:
    fake = FakeAPI()
    result = execute_tool(name, arguments, client(fake))
    assert "error" not in result, result
    assert fake.requests[0].url.path == path


def test_get_conditions_passe_la_date_en_parametre() -> None:
    fake = FakeAPI()
    execute_tool("get_conditions", {"when": "2025-10-06T07:30:00"}, client(fake))
    assert fake.requests[0].url.params["when"] == "2025-10-06T07:30:00"


def test_resolve_stop_sans_api() -> None:
    fake = FakeAPI()
    result = execute_tool("resolve_stop", {"query": "parcelles"}, client(fake))
    assert [c["stop_id"] for c in result["candidates"]] == ["S032", "S033"]  # ambigu : 2 candidats
    assert fake.requests == []


def test_arguments_invalides_et_outil_inconnu() -> None:
    fake = FakeAPI()
    bad = execute_tool(
        "latest_departure", {**TRIP, "arrival_by": "2025-10-06T09:00:00", "risk": 0.2}, client(fake)
    )
    assert "risk" in bad["error"]
    assert "outil inconnu" in execute_tool("book_taxi", {}, client(fake))["error"]
    assert fake.requests == []


def test_arret_invente_refuse_avant_l_api() -> None:
    fake = FakeAPI()
    result = execute_tool(
        "compare_routes", {**TRIP, "dest_stop": "S175", "departure": "2025-10-06T07:30:00"}, client(fake)
    )
    assert "S175" in result["error"]
    assert fake.requests == []


def test_erreurs_de_l_api_lisibles() -> None:
    args = {"trip_id": "P000009"}
    assert "trip_id inconnu" in execute_tool("explain_prediction", args, client(FakeAPI(404)))["error"]
    trip = {**TRIP, "departure": "2025-10-06T07:30:00"}
    assert "aucune ligne" in execute_tool("compare_routes", trip, client(FakeAPI(404)))["error"]
    late = {**TRIP, "arrival_by": "2025-10-06T05:20:00"}
    assert "refusé" in execute_tool("latest_departure", late, client(FakeAPI(422)))["error"]
    assert "indisponible" in execute_tool("predict_trip", trip, client(FakeAPI(500)))["error"]
