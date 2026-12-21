"""Tests T25 : client HTTP du tableau de bord (API simulée, sans réseau)."""

import io
import json
import urllib.error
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


def test_phrase_intervalle() -> None:
    pred = {"line_id": "L08", "mode": "bus", "q50": 6.7, "lower": 3.5, "upper": 11.8, "confidence": 0.9}
    assert (
        client.interval_sentence(pred)
        == "Ligne L08 (bus) : environ 7 min, entre 4 et 12 min dans 90% des cas."
    )
