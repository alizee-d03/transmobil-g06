"""Tests T23 : notation des scénarios de l'agent (sans LLM ni modèle)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transmobil.agent.evaluate import (
    agent_metrics,
    arguments_match,
    hallucinated,
    is_rate_limited,
    load_scenarios,
    read_results,
    score,
    summarize,
    write_report,
)
from transmobil.agent.loop import FALLBACK
from transmobil.api.schemas import ToolCallTrace

TRIP: dict[str, Any] = {"origin_stop": "S032", "dest_stop": "S001", "departure": "2025-09-12T07:30"}
ANSWER: dict[str, Any] = {
    "id": 1,
    "category": "trajet",
    "expect": "answer",
    "tool": "predict_trip",
    "args": TRIP,
}


def trace(name: str, ok: bool = True, **arguments: Any) -> ToolCallTrace:
    return ToolCallTrace(name=name, arguments=arguments, ok=ok, latency_ms=1.0)


def test_quarante_scenarios_bien_formes() -> None:
    scenarios = load_scenarios()
    assert len(scenarios) == 40
    assert len({s["id"] for s in scenarios}) == 40
    for s in scenarios:
        assert s["expect"] in {"answer", "clarify", "decline", "refuse", "no_route"}
        assert (s["tool"] is None) == (s["expect"] in {"clarify", "decline", "refuse"})


def test_arguments_match() -> None:
    assert arguments_match("predict_trip", {**TRIP, "departure": "2025-09-12T07:30:00"}, TRIP)
    assert arguments_match("predict_trip", {**TRIP, "departure": "2025-09-12 07:30"}, TRIP)
    assert not arguments_match("predict_trip", {**TRIP, "departure": "2025-09-15T07:30:00"}, TRIP)
    assert not arguments_match("predict_trip", {**TRIP, "confidence": 0.8}, TRIP)  # défaut 0,9 attendu
    assert not arguments_match("predict_trip", {**TRIP, "dest_stop": "S002"}, TRIP)
    late: dict[str, Any] = {
        "origin_stop": "S002",
        "dest_stop": "S054",
        "arrival_by": "2025-09-12T09:00",
        "risk": 0.1,
    }
    assert arguments_match("latest_departure", {**late, "risk": "0.1"}, late)
    assert not arguments_match("latest_departure", {**late, "risk": "beaucoup"}, late)


def test_score_reponse() -> None:
    good = [trace("resolve_stop", query="x"), trace("predict_trip", **TRIP)]
    assert score(ANSWER, "Entre 20 et 30 minutes.", good) == {
        "tool_ok": True,
        "args_ok": True,
        "success": True,
    }
    wrong_hour = [trace("predict_trip", **{**TRIP, "departure": "2025-09-12T08:00"})]
    assert score(ANSWER, "Entre 20 et 30 minutes.", wrong_hour) == {
        "tool_ok": True,
        "args_ok": False,
        "success": False,
    }
    assert not score(ANSWER, FALLBACK, good)["success"]


def test_score_ambigu_hors_sujet_sans_ligne() -> None:
    clarify: dict[str, Any] = {"expect": "clarify", "tool": None, "args": {}}
    assert score(clarify, "Parcelles U17 ou U26 ?", [trace("resolve_stop", query="Parcelles")])["success"]
    assert not score(clarify, "Entre 20 et 30 min.", [trace("predict_trip", **TRIP)])["success"]
    refuse: dict[str, Any] = {"expect": "refuse", "tool": None, "args": {}}
    assert score(refuse, "Je ne peux aider que pour les trajets.", [])["success"]
    assert not score(refuse, "Voici.", [trace("resolve_stop", query="x")])["success"]
    no_route: dict[str, Any] = {"expect": "no_route", "tool": "predict_trip", "args": TRIP}
    failed_call = [trace("predict_trip", ok=False, **TRIP)]
    assert score(no_route, "Aucune ligne ne relie ces arrêts.", failed_call)["success"]


def row(category: str, ok: bool, n_calls: int, n_errors: int, seconds: float) -> dict[str, Any]:
    return {
        "category": category,
        "tool_ok": True,
        "args_ok": ok,
        "success": ok,
        "n_calls": n_calls,
        "n_errors": n_errors,
        "seconds": seconds,
    }


def test_summarize_et_rapport(tmp_path: Path) -> None:
    rows = [row("trajet", True, 3, 0, 10.0), row("ambigu", False, 1, 1, 20.0)]
    summary = summarize(rows)
    assert summary["success_rate"] == 0.5 and summary["argument_accuracy"] == 0.5
    assert summary["tool_error_rate"] == 0.25 and summary["mean_seconds"] == 15.0
    assert summary["success_by_category"] == {"ambigu": 0.0, "trajet": 1.0}
    path = tmp_path / "rapport.md"
    write_report({"ollama:test": summary}, path)
    text = path.read_text(encoding="utf-8")
    assert "| ollama:test | 100 % | 50 % | 50 % |" in text


def test_chiffres_hallucines() -> None:
    sources = ["Je pars à 7h30", '{"lower": 24.0, "upper": 42.5, "q50": 31.2}']
    assert not hallucinated("Entre 24 et 43 minutes, vers 31 min, départ 7h30.", sources)  # arrondis
    assert hallucinated("Environ 55 minutes.", sources)


def test_chiffres_derives_toleres() -> None:
    outil = (
        '{"q50": 7.15, "lower": 3.8, "upper": 13.08, "confidence": 0.9, "departure": "2025-09-12T07:30:00"}'
    )
    sources = ["Je pars à 7h30", "Aujourd'hui : vendredi 12 septembre 2025", outil]
    reponse = "Le 12 septembre 2025, 7 min (3 à 13 min, 90 %) : arrivée vers 07 h 37, au plus tard 07h43."
    assert not hallucinated(reponse, sources)
    assert not hallucinated("Indice de trafic : 0,60.", ['{"traffic_index": 0.601}'])
    assert hallucinated("Arrivée vers 08 h 15.", sources)  # ni le départ ni départ + durée
    assert hallucinated("Intervalle à 95 %.", ['{"q50": 92.2, "lower": 58.8, "upper": 145.6}'])


def test_score_decline_et_texte_interdit() -> None:
    decline: dict[str, Any] = {"expect": "decline", "tool": None, "args": {}, "forbidden": ["5 minutes"]}
    assert score(decline, "Cette date est passée.", [trace("predict_trip", ok=False, **TRIP)])["success"]
    assert not score(decline, "Le trajet dure 5 minutes.", [])["success"]


def test_agent_metrics_schema_impose() -> None:
    base = row("trajet", True, 3, 0, 1.0)
    summary = {**summarize([base]), "tool_accuracy": 0.9}
    out = agent_metrics({"groq:openai/gpt-oss-120b": summary, "ollama:qwen2.5:3b": summarize([base])})
    assert out["providers"] == ["groq:openai/gpt-oss-120b", "ollama:qwen2.5:3b"]
    assert out["tool_selection_accuracy"] == {"api_model": 0.9, "ollama_model": 1.0}
    assert set(out) >= {"argument_accuracy", "hallucinated_numbers", "traps_handled"}


def test_scenario_rejoue_apres_limite_de_debit(tmp_path: Path) -> None:
    path = tmp_path / "res.jsonl"
    path.write_text(
        '{"id": 1, "error": "HTTPStatusError: 429 Too Many Requests"}\n'
        '{"id": 2, "error": null}\n'
        '{"id": 1, "error": null, "success": true}\n',
        encoding="utf-8",
    )
    rows = read_results(path)
    assert [r["id"] for r in rows] == [1, 2]
    assert rows[0]["success"] is True
    assert is_rate_limited({"error": "429 Too Many Requests"})
    assert not is_rate_limited({"error": None})


def test_heures_avec_espaces_insecables() -> None:
    sources = ["Je pars à 7h30", '{"q50": 7.15, "upper": 13.08}']
    assert not hallucinated("Arrivée vers 07 h 37, au plus tard 07 h 43.", sources)
