"""Tests T20 : les 5 routes de l'API avec httpx (TestClient de FastAPI)."""

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from transmobil.api.app import aci_confidence, create_app
from transmobil.api.db import Database
from transmobil.api.schemas import ChatRequest, ChatResponse
from transmobil.api.service import PredictionService, TripPrediction, UnknownRouteError
from transmobil.conformal.aci import aci_updater


class FakeService(PredictionService):
    """Service factice : intervalle fixe [20 ; 40], sans modèle à entraîner."""

    def __init__(self) -> None:
        self.version = "test-0.1"

    def predict(self, origin: str, dest: str, departure: datetime, confidence: float = 0.9) -> TripPrediction:
        if origin == "S099":
            raise UnknownRouteError("aucune ligne")
        return TripPrediction("L05", "bus", "sec", "aucun", 18.0, 30.0, 42.0, 20.0, 40.0, confidence)

    def predict_all(
        self, origin: str, dest: str, departure: datetime, confidence: float = 0.9
    ) -> list[TripPrediction]:
        brt = TripPrediction("L01", "brt", "sec", "aucun", 15.0, 25.0, 50.0, 18.0, 45.0, confidence)
        return [self.predict(origin, dest, departure, confidence), brt]

    def conditions(self, departure: datetime) -> tuple[str, str]:
        return "forte_pluie", "match"

    def traffic_at(self, when: datetime) -> float | None:
        return 0.42

    def explain(
        self, origin: str, dest: str, line_id: str, departure: datetime, n_factors: int = 5
    ) -> list[dict[str, Any]]:
        names = ["heure de départ", "distance (km)", "météo", "ligne", "indice de trafic"]
        return [{"feature": n, "value": None, "contribution_min": 5.0 - i} for i, n in enumerate(names)]


def fake_chat(body: ChatRequest) -> ChatResponse:
    return ChatResponse(session_id=body.session_id or "s1", answer="Entre 20 et 40 minutes.", tool_calls=[])


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    app = create_app(service=FakeService(), database=Database(tmp_path / "t.db"), chat_handler=fake_chat)
    with TestClient(app) as c:
        yield c


PAYLOAD = {"origin_stop": "S032", "dest_stop": "S001", "departure": "2025-10-06T07:30:00", "confidence": 0.9}


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "test-0.1", "n_predictions": 0}


def test_predict_enregistre_en_base(client: TestClient) -> None:
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["trip_id"] == "P000001"
    assert body["lower"] == 20.0 and body["upper"] == 40.0 and body["method"] == "cqr"
    assert client.get("/health").json()["n_predictions"] == 1


def test_predict_erreurs(client: TestClient) -> None:
    assert client.post("/predict", json={**PAYLOAD, "origin_stop": "Parcelles"}).status_code == 422
    assert client.post("/predict", json={**PAYLOAD, "departure": "2025-10-06T03:00:00"}).status_code == 422
    assert client.post("/predict", json={**PAYLOAD, "origin_stop": "S099"}).status_code == 404


def test_feedback_et_coverage(client: TestClient) -> None:
    assert client.get("/coverage").json()["coverage"] is None
    ids = [client.post("/predict", json=PAYLOAD).json()["trip_id"] for _ in range(4)]
    for trip_id, actual in zip(ids, [25.0, 30.0, 35.0, 55.0], strict=True):
        r = client.post("/feedback", json={"trip_id": trip_id, "actual_duration_min": actual})
        assert r.status_code == 200
        assert r.json()["covered"] is (actual <= 40.0)
    cov = client.get("/coverage", params={"window_days": 7}).json()
    assert cov["n_feedbacks"] == 4
    assert cov["coverage"] == 0.75
    assert cov["by_segment"] == {"bus": 0.75}
    assert cov["alert"] is True  # 75 % < 85 %
    assert client.get("/coverage", params={"segment": "brt"}).json()["n_feedbacks"] == 0
    assert client.get("/coverage", params={"segment": "L05"}).json()["n_feedbacks"] == 4


def test_aci_branchee_sur_feedback(tmp_path: Path) -> None:
    app = create_app(
        service=FakeService(), database=Database(tmp_path / "t.db"), alpha_updater=aci_updater(0.01)
    )
    sans_niveau = {k: v for k, v in PAYLOAD.items() if k != "confidence"}
    with TestClient(app) as c:
        assert c.post("/predict", json=sans_niveau).json()["confidence"] == 0.9  # alpha_0 = 0,10
        trip_id = c.post("/predict", json=PAYLOAD).json()["trip_id"]
        alpha = c.post("/feedback", json={"trip_id": trip_id, "actual_duration_min": 55.0}).json()["alpha_t"]
        assert alpha == pytest.approx(0.10 + 0.01 * (0.10 - 1))  # raté : alpha baisse
        assert c.post("/predict", json=sans_niveau).json()["confidence"] == aci_confidence(alpha) == 0.909
        assert c.post("/predict", json=PAYLOAD).json()["confidence"] == 0.9  # niveau demandé : respecté


def test_aci_confidence_bornee() -> None:
    assert aci_confidence(0.10) == 0.9
    assert aci_confidence(-0.2) == 0.99
    assert aci_confidence(0.7) == 0.5


def test_feedback_trajet_inconnu(client: TestClient) -> None:
    r = client.post("/feedback", json={"trip_id": "P999999", "actual_duration_min": 30.0})
    assert r.status_code == 404


def test_chat(client: TestClient) -> None:
    r = client.post("/chat", json={"message": "Parcelles -> Plateau à 7h30 ?"})
    assert r.status_code == 200
    assert r.json()["answer"].startswith("Entre")


def test_sans_modele_ni_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("transmobil.api.app.load_service", lambda: None)
    app = create_app(database=Database(tmp_path / "t.db"))
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json=PAYLOAD).status_code == 503
        assert c.post("/chat", json={"message": "bonjour"}).status_code == 503


def test_explain(client: TestClient) -> None:
    trip_id = client.post("/predict", json=PAYLOAD).json()["trip_id"]
    r = client.get(f"/explain/{trip_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["trip_id"] == trip_id and body["q50"] == 30.0
    assert len(body["factors"]) == 5
    assert body["factors"][0] == {"feature": "heure de départ", "value": None, "contribution_min": 5.0}
    assert client.get("/explain/P999999").status_code == 404


def test_conditions(client: TestClient) -> None:
    r = client.get("/conditions", params={"when": "2025-10-06T07:30:00"})
    assert r.status_code == 200
    assert r.json() == {
        "when": "2025-10-06T07:30:00",
        "weather": "forte_pluie",
        "event": "match",
        "traffic_index": 0.42,
    }


def test_compare_classe_par_borne_haute(client: TestClient) -> None:
    body = {k: PAYLOAD[k] for k in ("origin_stop", "dest_stop", "departure")}
    routes = client.post("/compare", json=body).json()["routes"]
    assert [(r["rank"], r["line_id"]) for r in routes] == [(1, "L05"), (2, "L01")]
    assert client.post("/compare", json={**body, "origin_stop": "S099"}).status_code == 404


def test_latest_departure(client: TestClient) -> None:
    body = {"origin_stop": "S032", "dest_stop": "S001", "arrival_by": "2025-10-06T09:00:00"}
    sure = client.post("/latest-departure", json=body).json()
    assert sure == {
        "latest_departure": "2025-10-06T08:20:00",  # 9 h - borne haute 40 min (ligne L05)
        "line_id": "L05",
        "quantile_used": "q95",
        "duration_min": 40.0,
    }
    median = client.post("/latest-departure", json={**body, "risk": 0.5}).json()
    assert median["quantile_used"] == "q50" and median["latest_departure"] == "2025-10-06T08:30:00"
    trop_tot = client.post("/latest-departure", json={**body, "arrival_by": "2025-10-06T05:20:00"})
    assert trop_tot.status_code == 422
    assert client.post("/latest-departure", json={**body, "risk": 0.2}).status_code == 422
