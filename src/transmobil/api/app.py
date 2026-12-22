"""API FastAPI de TransMobil SA (EF4.1, tâche T20).

Cinq routes, conformes au contrat d'Alizée (api/schemas.py, T04) :
- POST /predict  : fourchette conforme pour un trajet, enregistrée en base ;
- POST /chat     : un tour de dialogue avec l'agent (agent/chat.py, une session par session_id) ;
- POST /feedback : durée réelle d'un trajet prédit -> couvert ou non, mise à jour d'alpha ;
- GET  /health   : état du service ;
- GET  /coverage : couverture glissante (fenêtre en jours, par mode), alerte sous 85 %.
Route en plus (T21) : GET /explain/{trip_id} pour l'outil explain_prediction de l'agent.
Routes en plus (T19) pour les autres outils de l'agent : GET /conditions, POST /compare,
POST /latest-departure.

Lancement :
    python -m transmobil.api.service              # une fois : entraîne et sauvegarde le modèle
    uvicorn transmobil.api.app:app --reload
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query

from transmobil.agent.chat import lazy_chat_handler
from transmobil.agent.schemas import (
    RISK_TO_QUANTILE,
    SERVICE_HOURS,
    CompareRoutesInput,
    CompareRoutesOutput,
    Event,
    ExplainPredictionOutput,
    Factor,
    GetConditionsOutput,
    LatestDepartureInput,
    LatestDepartureOutput,
    Method,
    Mode,
    RouteOption,
    Weather,
)
from transmobil.api.db import Database
from transmobil.api.schemas import (
    COVERAGE_ALERT,
    ChatRequest,
    ChatResponse,
    CoverageResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from transmobil.api.service import METHOD, PredictionService, UnknownRouteError, load_service
from transmobil.conformal.aci import aci_updater

ChatHandler = Callable[[ChatRequest], ChatResponse]
# Mise à jour d'alpha après chaque retour (covered, alpha courant) -> nouvel alpha.
# Par défaut alpha reste fixe ; l'application servie branche l'ACI de T17 (voir en bas).
AlphaUpdater = Callable[[bool, float], float]
ACI_GAMMA = 0.001  # gamma retenu en T17 (metrics.json, intervals.aci.gamma)


def _keep_alpha(covered: bool, alpha: float) -> float:
    return alpha


def aci_confidence(alpha: float) -> float:
    """Niveau 1 - alpha_t de l'ACI, borné aux niveaux acceptés par /predict (0,5 à 0,99)."""
    return round(min(max(1 - alpha, 0.5), 0.99), 3)


def create_app(
    service: PredictionService | None = None,
    database: Database | None = None,
    chat_handler: ChatHandler | None = None,
    alpha_updater: AlphaUpdater = _keep_alpha,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.service is None:
            app.state.service = load_service()
        yield

    app = FastAPI(title="TransMobil SA — API de prédiction", version="0.1.0", lifespan=lifespan)
    app.state.service = service
    app.state.db = database or Database()
    app.state.chat_handler = chat_handler
    app.state.alpha = 0.10

    def get_service() -> PredictionService:
        svc: PredictionService | None = app.state.service
        if svc is None:
            raise HTTPException(503, "modèle non chargé : lancer python -m transmobil.api.service")
        return svc

    @app.post("/predict", response_model=PredictResponse, summary="Prédire la durée d'un trajet")
    def predict(body: PredictRequest) -> PredictResponse:
        svc = get_service()
        # Niveau non précisé : celui de l'ACI (1 - alpha_t), qui suit les retours de /feedback.
        explicit = "confidence" in body.model_fields_set
        confidence = body.confidence if explicit else aci_confidence(app.state.alpha)
        try:
            pred = svc.predict(body.origin_stop, body.dest_stop, body.departure, confidence)
        except UnknownRouteError as exc:
            raise HTTPException(404, str(exc)) from exc
        db: Database = app.state.db
        trip_id = db.insert_prediction(
            {
                "origin_stop": body.origin_stop,
                "dest_stop": body.dest_stop,
                "line_id": pred.line_id,
                "mode": pred.mode,
                "departure": body.departure,
                "weather": pred.weather,
                "event": pred.event,
                "confidence": pred.confidence,
                "q05": pred.q05,
                "q50": pred.q50,
                "q95": pred.q95,
                "lower": pred.lower,
                "upper": pred.upper,
                "method": METHOD,
                "model_version": svc.version,
            }
        )
        return PredictResponse(
            trip_id=trip_id,
            line_id=pred.line_id,
            mode=Mode(pred.mode),
            q50=pred.q50,
            lower=pred.lower,
            upper=pred.upper,
            confidence=pred.confidence,
            method=Method(METHOD),
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest) -> ChatResponse:
        handler: ChatHandler | None = app.state.chat_handler
        if handler is None:
            raise HTTPException(503, "agent non branché (partie B)")
        return handler(body)

    @app.post("/feedback", response_model=FeedbackResponse, summary="Envoyer une durée réelle (ACI)")
    def feedback(body: FeedbackRequest) -> FeedbackResponse:
        db: Database = app.state.db
        stored = db.get_prediction(body.trip_id)
        if stored is None:
            raise HTTPException(404, f"trajet {body.trip_id} inconnu")
        covered = stored.lower <= body.actual_duration_min <= stored.upper
        app.state.alpha = alpha_updater(covered, app.state.alpha)
        db.insert_feedback(body.trip_id, body.actual_duration_min, covered, app.state.alpha)
        verdict = "dans" if covered else "hors de"
        return FeedbackResponse(
            trip_id=body.trip_id,
            covered=covered,
            alpha_t=app.state.alpha,
            message=f"Durée réelle {body.actual_duration_min:.1f} min {verdict} l'intervalle "
            f"[{stored.lower:.1f} ; {stored.upper:.1f}].",
        )

    @app.get("/explain/{trip_id}", response_model=ExplainPredictionOutput, summary="Expliquer une prédiction")
    def explain(trip_id: str) -> ExplainPredictionOutput:
        db: Database = app.state.db
        stored = db.get_prediction(trip_id)
        if stored is None:
            raise HTTPException(404, f"trajet {trip_id} inconnu")
        factors = get_service().explain(
            stored.origin_stop, stored.dest_stop, stored.line_id, stored.departure
        )
        return ExplainPredictionOutput(
            trip_id=trip_id, q50=stored.q50, factors=[Factor(**f) for f in factors]
        )

    @app.get("/conditions", response_model=GetConditionsOutput, summary="Météo, événement et trafic")
    def conditions(when: datetime) -> GetConditionsOutput:
        svc = get_service()
        weather, event = svc.conditions(when)
        return GetConditionsOutput(
            when=when, weather=Weather(weather), event=Event(event), traffic_index=svc.traffic_at(when)
        )

    @app.post("/compare", response_model=CompareRoutesOutput, summary="Comparer les lignes possibles")
    def compare(body: CompareRoutesInput) -> CompareRoutesOutput:
        try:
            preds = get_service().predict_all(body.origin_stop, body.dest_stop, body.departure)
        except UnknownRouteError as exc:
            raise HTTPException(404, str(exc)) from exc
        ranked = sorted(preds, key=lambda p: p.upper)[:3]
        return CompareRoutesOutput(
            routes=[
                RouteOption(
                    rank=i + 1,
                    line_id=p.line_id,
                    mode=Mode(p.mode),
                    q50=round(p.q50, 1),
                    lower=round(p.lower, 1),
                    upper=round(p.upper, 1),
                )
                for i, p in enumerate(ranked)
            ]
        )

    @app.post("/latest-departure", response_model=LatestDepartureOutput, summary="Départ au plus tard")
    def latest_departure(body: LatestDepartureInput) -> LatestDepartureOutput:
        try:
            latest, pred, duration = get_service().latest_departure(
                body.origin_stop, body.dest_stop, body.arrival_by, body.risk
            )
        except UnknownRouteError as exc:
            raise HTTPException(404, str(exc)) from exc
        if latest.hour < SERVICE_HOURS[0]:
            raise HTTPException(422, f"il faudrait partir à {latest:%H:%M}, avant le premier départ (5 h)")
        return LatestDepartureOutput(
            latest_departure=latest,
            line_id=pred.line_id,
            quantile_used=RISK_TO_QUANTILE[body.risk],  # type: ignore[arg-type]
            duration_min=round(duration, 1),
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        svc: PredictionService | None = app.state.service
        db: Database = app.state.db
        return HealthResponse(
            status="ok" if svc is not None else "degraded",
            model_version=svc.version if svc is not None else "aucun",
            n_predictions=db.count_predictions(),
        )

    @app.get("/coverage", response_model=CoverageResponse)
    def coverage(
        window_days: int = Query(7, ge=1, le=92),
        segment: str | None = Query(None, description="mode, ligne ou météo ; tous si absent"),
    ) -> CoverageResponse:
        db: Database = app.state.db
        rows = db.recent_feedbacks(window_days)
        if segment is not None:
            rows = [r for r in rows if segment in (r["mode"], r["line_id"], r["weather"])]
        if not rows:
            return CoverageResponse(
                window_days=window_days, coverage=None, by_segment={}, n_feedbacks=0, alert=False
            )
        total = sum(r["covered"] for r in rows) / len(rows)
        by_mode: dict[str, list[int]] = {}
        for r in rows:
            by_mode.setdefault(r["mode"], []).append(r["covered"])
        by_segment = {mode: round(sum(v) / len(v), 4) for mode, v in sorted(by_mode.items())}
        alert = total < COVERAGE_ALERT or any(v < COVERAGE_ALERT for v in by_segment.values())
        return CoverageResponse(
            window_days=window_days,
            coverage=round(total, 4),
            by_segment=by_segment,
            n_feedbacks=len(rows),
            alert=alert,
        )

    return app


app = create_app(chat_handler=lazy_chat_handler(), alpha_updater=aci_updater(ACI_GAMMA))
