"""Contrat OpenAPI des 5 routes (tâche T04).

Les routes sont déclarées avec leurs schémas mais pas implémentées (réponse 501) :
l'implémentation est la tâche T20. Ce fichier sert à figer le contrat entre l'API
et l'agent avant d'écrire le code.

Utilisation :
    python -m transmobil.api.contract
-> écrit docs/openapi.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NoReturn

from fastapi import FastAPI, HTTPException, Query

from transmobil.api.schemas import (
    ChatRequest,
    ChatResponse,
    CoverageResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)


def _todo() -> NoReturn:
    raise HTTPException(status_code=501, detail="route déclarée dans le contrat, implémentée en T20")


def build_contract_app() -> FastAPI:
    app = FastAPI(title="TransMobil SA — API de prédiction", version="0.1.0")

    @app.post("/predict", response_model=PredictResponse, summary="Prédire la durée d'un trajet")
    def predict(body: PredictRequest) -> PredictResponse:
        _todo()

    @app.post("/chat", response_model=ChatResponse, summary="Dialoguer avec l'agent")
    def chat(body: ChatRequest) -> ChatResponse:
        _todo()

    @app.post("/feedback", response_model=FeedbackResponse, summary="Envoyer une durée réelle (ACI)")
    def feedback(body: FeedbackRequest) -> FeedbackResponse:
        _todo()

    @app.get("/health", response_model=HealthResponse, summary="État du service")
    def health() -> HealthResponse:
        _todo()

    @app.get("/coverage", response_model=CoverageResponse, summary="Couverture glissante par segment")
    def coverage(
        window_days: int = Query(default=7, ge=1, le=92),
        segment: str | None = Query(default=None, description="mode, ligne ou météo ; tous si absent"),
    ) -> CoverageResponse:
        _todo()

    return app


def main() -> None:
    out = Path("docs/openapi.json")
    spec = build_contract_app().openapi()
    out.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"contrat OpenAPI ({len(spec['paths'])} routes) écrit dans {out}")


if __name__ == "__main__":
    main()
