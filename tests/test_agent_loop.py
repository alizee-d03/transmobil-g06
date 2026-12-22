"""Tests de la boucle de l'agent : faux LLM scripté et fausse API (ni Ollama ni données)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx
import pytest

from transmobil.agent import tools
from transmobil.agent.llm import AssistantTurn, ToolCall
from transmobil.agent.loop import FALLBACK, Agent, StopMemory, invented_numbers

STOPS = (
    {"stop_id": "S002", "stop_name": "Gare Petersen", "commune": "Plateau"},
    {"stop_id": "S032", "stop_name": "Parcelles U17", "commune": "Parcelles Assainies"},
    {"stop_id": "S033", "stop_name": "Parcelles U26", "commune": "Parcelles Assainies"},
)
PREDICTION = {
    "trip_id": "P000001",
    "line_id": "L02",
    "mode": "bus",
    "q50": 31.2,
    "lower": 24.0,
    "upper": 42.5,
    "confidence": 0.9,
    "method": "cqr",
}
QUESTION = "Je pars de Parcelles U17 à 7h30, j'arrive à Gare Petersen quand ?"


class ScriptedLLM:
    """Renvoie les tours prévus, dans l'ordre, et garde les conversations reçues."""

    def __init__(self, turns: list[AssistantTurn]) -> None:
        self.turns = turns
        self.seen: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        self.seen.append(list(messages))
        return self.turns.pop(0)


def call(name: str, **arguments: Any) -> AssistantTurn:
    return AssistantTurn(text="", tool_calls=[ToolCall(name, arguments)])


def resolve_both() -> AssistantTurn:
    return AssistantTurn(
        text="",
        tool_calls=[
            ToolCall("resolve_stop", {"query": "Parcelles U17"}),
            ToolCall("resolve_stop", {"query": "Gare Petersen"}),
        ],
    )


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> httpx.Client:
    monkeypatch.setattr(tools, "load_stops", lambda: STOPS)
    return httpx.Client(
        base_url="http://test", transport=httpx.MockTransport(lambda r: httpx.Response(200, json=PREDICTION))
    )


def run(llm: ScriptedLLM, api: httpx.Client, question: str = QUESTION) -> Any:
    return Agent(llm, api, now=lambda: datetime(2026, 12, 19, 6, 0)).run(question)


def test_dialogue_complet(api: httpx.Client) -> None:
    llm = ScriptedLLM(
        [
            resolve_both(),
            call("predict_trip", origin_stop="S032", dest_stop="S002", departure="2026-12-19T07:30:00"),
            AssistantTurn(text="Entre 24 et 42 minutes, confiance 90 %."),
        ]
    )
    result = run(llm, api)
    assert result.answer.startswith("Entre 24")
    assert [t.name for t in result.traces] == ["resolve_stop", "resolve_stop", "predict_trip"]
    assert all(t.ok for t in result.traces)


def test_stop_id_mal_recopies_corriges(api: httpx.Client) -> None:
    llm = ScriptedLLM(
        [
            resolve_both(),
            call("predict_trip", origin_stop="S017", dest_stop="S175", departure="2026-12-19T07:30:00"),
            AssistantTurn(text="Entre 24 et 42 minutes."),
        ]
    )
    trace = run(llm, api).traces[-1]
    assert trace.ok
    assert (trace.arguments["origin_stop"], trace.arguments["dest_stop"]) == ("S032", "S002")


def test_arret_non_resolu_refuse(api: httpx.Client) -> None:
    llm = ScriptedLLM(
        [
            call("predict_trip", origin_stop="S032", dest_stop="S002", departure="2026-12-19T07:30:00"),
            AssistantTurn(text="Pouvez-vous préciser vos arrêts ?"),
        ]
    )
    result = run(llm, api)
    assert not result.traces[0].ok
    assert "resolve_stop" in llm.seen[1][-1]["content"]


def test_arret_ambigu_pas_de_correction() -> None:
    memory = StopMemory()
    memory.remember(
        {"candidates": [{"stop_id": "S032", "stop_name": "a"}, {"stop_id": "S033", "stop_name": "b"}]}
    )
    memory.remember({"candidates": [{"stop_id": "S002", "stop_name": "c"}]})
    assert memory.fix({"origin_stop": "S032", "dest_stop": "S002"}) is None
    assert "plusieurs arrêts" in (memory.check({"origin_stop": "S032", "dest_stop": "S002"}) or "")


def test_chiffre_invente_refuse(api: httpx.Client) -> None:
    llm = ScriptedLLM(
        [
            AssistantTurn(text="Vous arriverez vers 8h00."),
            AssistantTurn(text="Je dois d'abord trouver vos arrêts. Pouvez-vous les préciser ?"),
        ]
    )
    result = run(llm, api)
    assert result.answer.startswith("Je dois")
    assert "chiffre" in llm.seen[1][-1]["content"]


def test_chiffres_de_la_question_acceptes() -> None:
    assert not invented_numbers("Départ à 7h30 depuis Parcelles U17 : précisez l'arrivée.", QUESTION)
    assert invented_numbers("Arrivée vers 8h00.", QUESTION)


def test_arret_ambigu_question_a_l_usager(api: httpx.Client) -> None:
    # Les numéros des arrêts candidats viennent de resolve_stop : ce ne sont pas des chiffres inventés.
    llm = ScriptedLLM(
        [
            call("resolve_stop", query="Parcelles"),
            AssistantTurn(text="Parlez-vous de Parcelles U17 ou de Parcelles U26 ?"),
        ]
    )
    result = run(llm, api, "Je pars de Parcelles à 8h pour Gare Petersen, combien de temps ?")
    assert result.answer.startswith("Parlez-vous")


def test_reponse_vide_puis_abandon(api: httpx.Client) -> None:
    llm = ScriptedLLM([AssistantTurn(text="") for _ in range(3)])
    result = Agent(llm, api, max_steps=3).run("bonjour")
    assert result.answer == FALLBACK


def test_garde_fou_arrets_pour_compare_routes(api: httpx.Client) -> None:
    llm = ScriptedLLM(
        [
            call("compare_routes", origin_stop="S032", dest_stop="S002", departure="2026-12-19T07:30:00"),
            AssistantTurn(text="Pouvez-vous préciser vos arrêts ?"),
        ]
    )
    result = run(llm, api)
    assert not result.traces[0].ok
    assert "resolve_stop" in llm.seen[1][-1]["content"]


def test_date_passee_refusee(api: httpx.Client) -> None:
    llm = ScriptedLLM(
        [
            resolve_both(),
            call("predict_trip", origin_stop="S032", dest_stop="S002", departure="2026-03-03T08:00:00"),
            AssistantTurn(text="Cette date est passée, donnez-moi une date future."),
        ]
    )
    result = run(llm, api)
    assert not result.traces[-1].ok
    assert "déjà passé" in llm.seen[2][-1]["content"]
