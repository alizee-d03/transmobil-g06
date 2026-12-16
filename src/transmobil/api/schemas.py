"""Corps des requêtes et réponses des 5 routes de l'API (EF4.1, contrat de la tâche T04).

/predict et /feedback reprennent les schémas des outils predict_trip et report_feedback :
l'agent n'accède aux modèles qu'à travers l'API, avec les mêmes types.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from transmobil.agent.schemas import (
    PredictTripInput,
    PredictTripOutput,
    ReportFeedbackInput,
    ReportFeedbackOutput,
)

PredictRequest = PredictTripInput
PredictResponse = PredictTripOutput
FeedbackRequest = ReportFeedbackInput
FeedbackResponse = ReportFeedbackOutput

COVERAGE_ALERT = 0.85  # EF4.3 : alerte si la couverture glissante passe sous 85 %


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, description="Absent au premier message ; renvoyé ensuite.")


class ToolCallTrace(BaseModel):
    name: str
    arguments: dict[str, Any]
    ok: bool
    latency_ms: float = Field(ge=0)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tool_calls: list[ToolCallTrace]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str
    n_predictions: int = Field(ge=0)


class CoverageResponse(BaseModel):
    window_days: int = Field(ge=1)
    coverage: float | None = Field(ge=0, le=1, description="Couverture glissante ; null sans retour.")
    by_segment: dict[str, float]
    n_feedbacks: int = Field(ge=0)
    alert: bool = Field(description=f"Vrai si une couverture est sous {COVERAGE_ALERT:.0%}.")
