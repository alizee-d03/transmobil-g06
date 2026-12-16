"""Schémas des 7 outils de l'agent (EF3.1, tâche T04).

Chaque outil a un modèle Pydantic d'entrée (les arguments que le LLM doit fournir)
et un modèle de sortie (ce que l'outil renvoie). Les entrées sont strictes :
types, enum, champs requis, et aucun champ inconnu (`extra="forbid"`).

`tool_definitions()` produit les schémas JSON à donner au fournisseur LLM ;
`validate_arguments()` valide les arguments d'un appel et, en cas d'erreur, lève
`ToolArgumentError` avec un message en français renvoyé au LLM pour qu'il se corrige.

Utilisation :
    python -m transmobil.agent.schemas
-> écrit docs/schemas_outils.json
"""

from __future__ import annotations

import json
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

STOP_ID = r"^S\d{3}$"  # S001 ... S120
LINE_ID = r"^L\d{2}$"  # L01 ... L15
TRIP_ID = r"^[TP]\d{6,}$"  # T = trajet du jeu de données, P = prédiction faite par l'API
SERVICE_HOURS = (5, 22)  # service de 5 h à 23 h (dernier départ avant 23 h)
# latest_departure : risque de retard accepté -> quantile utilisé
RISK_TO_QUANTILE = {0.05: "q95", 0.10: "q90", 0.25: "q75", 0.50: "q50"}


class Weather(StrEnum):
    SEC = "sec"
    PLUIE_LEGERE = "pluie_legere"
    FORTE_PLUIE = "forte_pluie"


class Event(StrEnum):
    AUCUN = "aucun"
    MARCHE = "marche"
    MATCH = "match"
    FETE_RELIGIEUSE = "fete_religieuse"


class Mode(StrEnum):
    BUS = "bus"
    BRT = "brt"
    MINIBUS = "minibus"


class Method(StrEnum):
    """Méthode conforme qui a produit l'intervalle."""

    SPLIT = "split"
    CQR = "cqr"
    MONDRIAN = "mondrian"
    ACI = "aci"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_service_hours(value: datetime) -> datetime:
    if not SERVICE_HOURS[0] <= value.hour <= SERVICE_HOURS[1]:
        raise ValueError("le réseau circule de 5 h à 23 h : choisir une heure dans cette plage")
    return value


# --- 1. resolve_stop -------------------------------------------------------------


class ResolveStopInput(_Strict):
    query: str = Field(
        min_length=2,
        max_length=100,
        description="Nom d'arrêt tel que dit par l'usager, ex. « Parcelles », « gare Petersen ».",
    )


class StopCandidate(_Strict):
    stop_id: str = Field(pattern=STOP_ID)
    stop_name: str
    commune: str
    score: float = Field(ge=0, le=1, description="Similarité entre la requête et le nom de l'arrêt.")


class ResolveStopOutput(_Strict):
    candidates: list[StopCandidate] = Field(
        description="Arrêts candidats, du plus au moins similaire. Plusieurs candidats : demander à l'usager."
    )


# --- 2. get_conditions -----------------------------------------------------------


class GetConditionsInput(_Strict):
    when: datetime = Field(description="Date et heure du trajet (ISO 8601, ex. 2025-10-03T08:15:00).")


class GetConditionsOutput(_Strict):
    when: datetime
    weather: Weather
    event: Event
    traffic_index: float | None = Field(
        ge=0, le=1, description="Congestion simulée ; null si capteur en panne."
    )


# --- 3. predict_trip -------------------------------------------------------------


class PredictTripInput(_Strict):
    origin_stop: str = Field(
        pattern=STOP_ID, description="Identifiant de l'arrêt de départ (via resolve_stop)."
    )
    dest_stop: str = Field(
        pattern=STOP_ID, description="Identifiant de l'arrêt d'arrivée (via resolve_stop)."
    )
    departure: datetime = Field(description="Heure de départ prévue (ISO 8601).")
    confidence: float = Field(
        default=0.9, ge=0.5, le=0.99, description="Niveau de confiance de l'intervalle (1 - alpha)."
    )

    _service_hours = field_validator("departure")(_check_service_hours)


class PredictTripOutput(_Strict):
    trip_id: str = Field(
        pattern=TRIP_ID, description="Identifiant de la prédiction (pour explain_prediction)."
    )
    line_id: str = Field(pattern=LINE_ID)
    mode: Mode
    q50: float = Field(gt=0, description="Durée médiane prédite, en minutes.")
    lower: float = Field(ge=0, description="Borne basse de l'intervalle conforme, en minutes.")
    upper: float = Field(gt=0, description="Borne haute de l'intervalle conforme, en minutes.")
    confidence: float = Field(ge=0.5, le=0.99)
    method: Method


# --- 4. compare_routes -----------------------------------------------------------


class CompareRoutesInput(_Strict):
    origin_stop: str = Field(pattern=STOP_ID)
    dest_stop: str = Field(pattern=STOP_ID)
    departure: datetime

    _service_hours = field_validator("departure")(_check_service_hours)


class RouteOption(_Strict):
    rank: int = Field(ge=1, le=3)
    line_id: str = Field(pattern=LINE_ID)
    mode: Mode
    q50: float = Field(gt=0)
    lower: float = Field(ge=0)
    upper: float = Field(gt=0)


class CompareRoutesOutput(_Strict):
    routes: list[RouteOption] = Field(
        min_length=1, max_length=3, description="Itinéraires classés par borne haute croissante."
    )


# --- 5. latest_departure ---------------------------------------------------------


class LatestDepartureInput(_Strict):
    # Le cahier des charges cite destination, heure d'arrivée et risque ; l'origine est
    # aussi nécessaire pour prédire une durée.
    origin_stop: str = Field(pattern=STOP_ID)
    dest_stop: str = Field(pattern=STOP_ID)
    arrival_by: datetime = Field(description="Heure à laquelle l'usager doit être arrivé (ISO 8601).")
    risk: float = Field(
        default=0.05,
        json_schema_extra={"enum": list(RISK_TO_QUANTILE)},
        description="Risque de retard accepté : 0.05 utilise le quantile q95, 0.10 q90, 0.25 q75, 0.50 q50.",
    )

    @field_validator("risk")
    @classmethod
    def _risk_allowed(cls, value: float) -> float:
        if value not in RISK_TO_QUANTILE:
            raise ValueError(f"risk doit valoir {', '.join(map(str, RISK_TO_QUANTILE))}")
        return value


class LatestDepartureOutput(_Strict):
    latest_departure: datetime
    line_id: str = Field(pattern=LINE_ID)
    quantile_used: Literal["q50", "q75", "q90", "q95"]
    duration_min: float = Field(gt=0, description="Durée au quantile utilisé, en minutes.")


# --- 6. explain_prediction -------------------------------------------------------


class ExplainPredictionInput(_Strict):
    trip_id: str = Field(pattern=TRIP_ID, description="trip_id renvoyé par predict_trip.")


class Factor(_Strict):
    feature: str
    value: str | float | None
    contribution_min: float = Field(description="Effet SHAP sur q50, en minutes (positif = allonge).")


class ExplainPredictionOutput(_Strict):
    trip_id: str = Field(pattern=TRIP_ID)
    q50: float = Field(gt=0)
    factors: list[Factor] = Field(min_length=5, max_length=5)


# --- 7. report_feedback ----------------------------------------------------------


class ReportFeedbackInput(_Strict):
    trip_id: str = Field(pattern=TRIP_ID)
    actual_duration_min: float = Field(gt=0, le=600, description="Durée réellement observée, en minutes.")


class ReportFeedbackOutput(_Strict):
    trip_id: str = Field(pattern=TRIP_ID)
    covered: bool = Field(description="La durée réelle était-elle dans l'intervalle ?")
    alpha_t: float = Field(ge=0, le=1, description="Niveau alpha de l'ACI après la mise à jour.")
    message: str


# --- Registre des outils ---------------------------------------------------------


class ToolSpec(BaseModel):
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]


TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in [
        ToolSpec(
            name="resolve_stop",
            description="Trouve le ou les arrêts correspondant à un nom donné en texte libre.",
            input_model=ResolveStopInput,
            output_model=ResolveStopOutput,
        ),
        ToolSpec(
            name="get_conditions",
            description="Donne la météo, l'événement et l'indice de trafic simulés à une date et heure.",
            input_model=GetConditionsInput,
            output_model=GetConditionsOutput,
        ),
        ToolSpec(
            name="predict_trip",
            description="Prédit la durée d'un trajet : médiane et intervalle conforme au niveau demandé.",
            input_model=PredictTripInput,
            output_model=PredictTripOutput,
        ),
        ToolSpec(
            name="compare_routes",
            description="Compare 2 à 3 itinéraires entre deux arrêts, classés par borne haute.",
            input_model=CompareRoutesInput,
            output_model=CompareRoutesOutput,
        ),
        ToolSpec(
            name="latest_departure",
            description="Heure de départ la plus tardive pour arriver à temps avec le risque accepté.",
            input_model=LatestDepartureInput,
            output_model=LatestDepartureOutput,
        ),
        ToolSpec(
            name="explain_prediction",
            description="Les 5 facteurs qui pèsent le plus sur une prédiction (SHAP sur q50).",
            input_model=ExplainPredictionInput,
            output_model=ExplainPredictionOutput,
        ),
        ToolSpec(
            name="report_feedback",
            description="Enregistre la durée réelle d'un trajet prédit et met à jour l'ACI.",
            input_model=ReportFeedbackInput,
            output_model=ReportFeedbackOutput,
        ),
    ]
}


class ToolArgumentError(ValueError):
    """Arguments invalides : le message est renvoyé tel quel au LLM pour auto-correction."""


def tool_definitions() -> list[dict[str, Any]]:
    """Schémas JSON des 7 outils, au format neutre {name, description, parameters}."""
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.input_model.model_json_schema(),
        }
        for spec in TOOLS.values()
    ]


def validate_arguments(tool_name: str, arguments: dict[str, Any]) -> BaseModel:
    """Valide les arguments d'un appel d'outil ; lève ToolArgumentError sinon."""
    if tool_name not in TOOLS:
        raise ToolArgumentError(f"outil inconnu « {tool_name} ». Outils disponibles : {', '.join(TOOLS)}.")
    try:
        return TOOLS[tool_name].input_model.model_validate(arguments)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'arguments'} : {err['msg']}" for err in exc.errors()
        )
        raise ToolArgumentError(f"arguments invalides pour {tool_name} -> {problems}") from exc


def main() -> None:
    out = Path("docs/schemas_outils.json")
    out.write_text(json.dumps(tool_definitions(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(TOOLS)} schémas d'outils écrits dans {out}")


if __name__ == "__main__":
    main()
