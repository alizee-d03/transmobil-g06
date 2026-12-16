"""Tests des schémas d'outils et du contrat OpenAPI (T04)."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from transmobil.agent.schemas import (
    TOOLS,
    PredictTripInput,
    PredictTripOutput,
    ToolArgumentError,
    tool_definitions,
    validate_arguments,
)
from transmobil.api.contract import build_contract_app

EXPECTED_TOOLS = {
    "resolve_stop",
    "get_conditions",
    "predict_trip",
    "compare_routes",
    "latest_departure",
    "explain_prediction",
    "report_feedback",
}

VALID_ARGS: dict[str, dict[str, Any]] = {
    "resolve_stop": {"query": "gare Petersen"},
    "get_conditions": {"when": "2025-10-03T08:15:00"},
    "predict_trip": {"origin_stop": "S002", "dest_stop": "S047", "departure": "2025-10-03T08:15:00"},
    "compare_routes": {"origin_stop": "S002", "dest_stop": "S047", "departure": "2025-10-03T17:30:00"},
    "latest_departure": {
        "origin_stop": "S002",
        "dest_stop": "S047",
        "arrival_by": "2025-10-03T09:00:00",
        "risk": 0.10,
    },
    "explain_prediction": {"trip_id": "P000001"},
    "report_feedback": {"trip_id": "P000001", "actual_duration_min": 34.5},
}


def test_sept_outils() -> None:
    assert set(TOOLS) == EXPECTED_TOOLS
    assert {d["name"] for d in tool_definitions()} == EXPECTED_TOOLS


@pytest.mark.parametrize("definition", tool_definitions(), ids=lambda d: d["name"])
def test_schema_strict(definition: dict[str, Any]) -> None:
    params = definition["parameters"]
    assert params["type"] == "object"
    assert params["additionalProperties"] is False
    assert params["required"]
    assert definition["description"]


@pytest.mark.parametrize("tool", sorted(EXPECTED_TOOLS))
def test_arguments_valides(tool: str) -> None:
    assert isinstance(validate_arguments(tool, VALID_ARGS[tool]), TOOLS[tool].input_model)


def test_confidence_par_defaut() -> None:
    args = validate_arguments("predict_trip", VALID_ARGS["predict_trip"])
    assert isinstance(args, PredictTripInput)
    assert args.confidence == 0.9


def test_enum_meteo_dans_schema() -> None:
    schema = TOOLS["get_conditions"].output_model.model_json_schema()
    assert schema["$defs"]["Weather"]["enum"] == ["sec", "pluie_legere", "forte_pluie"]


@pytest.mark.parametrize(
    ("tool", "args", "field"),
    [
        ("predict_trip", {**VALID_ARGS["predict_trip"], "origin_stop": "Petersen"}, "origin_stop"),
        ("predict_trip", {"origin_stop": "S002", "departure": "2025-10-03T08:15:00"}, "dest_stop"),
        ("predict_trip", {**VALID_ARGS["predict_trip"], "departure": "2025-10-03T02:00:00"}, "departure"),
        ("predict_trip", {**VALID_ARGS["predict_trip"], "vitesse": 30}, "vitesse"),
        ("latest_departure", {**VALID_ARGS["latest_departure"], "risk": 0.2}, "risk"),
        ("report_feedback", {"trip_id": "P000001", "actual_duration_min": -3}, "actual_duration_min"),
        ("explain_prediction", {"trip_id": "abc"}, "trip_id"),
        ("resolve_stop", {"query": ""}, "query"),
    ],
)
def test_arguments_invalides_message_pour_le_llm(tool: str, args: dict[str, Any], field: str) -> None:
    with pytest.raises(ToolArgumentError, match=field):
        validate_arguments(tool, args)


def test_outil_inconnu() -> None:
    with pytest.raises(ToolArgumentError, match="outil inconnu"):
        validate_arguments("book_taxi", {})


def test_sortie_predict_trip() -> None:
    out = PredictTripOutput.model_validate(
        {
            "trip_id": "P000001",
            "line_id": "L02",
            "mode": "brt",
            "q50": 31.2,
            "lower": 24.0,
            "upper": 42.5,
            "confidence": 0.9,
            "method": "cqr",
        }
    )
    assert out.method == "cqr"


def test_contrat_openapi_cinq_routes() -> None:
    paths = build_contract_app().openapi()["paths"]
    assert {(p, m) for p, ops in paths.items() for m in ops} == {
        ("/predict", "post"),
        ("/chat", "post"),
        ("/feedback", "post"),
        ("/health", "get"),
        ("/coverage", "get"),
    }


def test_contrat_routes_non_implementees() -> None:
    client = TestClient(build_contract_app())
    assert client.get("/health").status_code == 501
    assert client.post("/predict", json=VALID_ARGS["predict_trip"]).status_code == 501
    assert client.post("/predict", json={"origin_stop": "S002"}).status_code == 422
