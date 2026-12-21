"""Branchement de l'agent sur la route POST /chat de l'API (T25, partie B).

Chaque session garde l'historique de la conversation : l'usager peut répondre à une
question de l'agent (« Parcelles U17 ou U26 ? ») au message suivant.
L'agent appelle l'API par HTTP (API_URL), comme le veut le cahier des charges.
"""

from __future__ import annotations

import os
import uuid
from collections import OrderedDict
from collections.abc import Callable
from threading import Lock
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import HTTPException

from transmobil.agent.llm import LLMClient, make_llm
from transmobil.agent.loop import Agent
from transmobil.api.schemas import ChatRequest, ChatResponse

MAX_SESSIONS = 200  # au-delà, on oublie les sessions les plus anciennes


class ChatSessions:
    """Gestionnaire de /chat : un historique par session_id."""

    def __init__(self, llm: LLMClient, api: httpx.Client, max_sessions: int = MAX_SESSIONS) -> None:
        self.agent = Agent(llm, api)
        self.max_sessions = max_sessions
        self.histories: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self.lock = Lock()

    def __call__(self, body: ChatRequest) -> ChatResponse:
        session_id = body.session_id or uuid.uuid4().hex[:12]
        with self.lock:
            history = self.histories.get(session_id, [])
        result = self.agent.run(body.message, history)
        with self.lock:
            self.histories[session_id] = result.history
            self.histories.move_to_end(session_id)
            while len(self.histories) > self.max_sessions:
                self.histories.popitem(last=False)
        return ChatResponse(session_id=session_id, answer=result.answer, tool_calls=result.traces)


def lazy_chat_handler() -> Callable[[ChatRequest], ChatResponse]:
    """Crée l'agent au premier message (le LLM n'est pas nécessaire pour démarrer l'API)."""
    sessions: list[ChatSessions] = []

    def handle(body: ChatRequest) -> ChatResponse:
        if not sessions:
            load_dotenv()  # uvicorn ne lit pas .env : LLM_PROVIDER, LLM_API_KEY, OLLAMA_MODEL...
            try:
                llm = make_llm()
            except (RuntimeError, ValueError) as exc:
                raise HTTPException(503, f"agent indisponible : {exc}") from exc
            api = httpx.Client(base_url=os.environ.get("API_URL", "http://localhost:8000"), timeout=60)
            sessions.append(ChatSessions(llm, api))
        try:
            return sessions[0](body)
        except (RuntimeError, httpx.HTTPError) as exc:
            raise HTTPException(503, f"LLM indisponible : {exc}") from exc

    return handle
