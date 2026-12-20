"""Tests T25 : sessions de /chat (historique gardé entre deux messages)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi import HTTPException

from transmobil.agent import chat
from transmobil.agent.chat import ChatSessions, lazy_chat_handler
from transmobil.agent.llm import AssistantTurn
from transmobil.api.schemas import ChatRequest


class EchoLLM:
    """Répond sans chiffre (sinon le garde-fou anti-chiffres inventés relance le LLM) et garde
    le nombre de messages reçus à chaque appel."""

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        self.sizes.append(len(messages))
        return AssistantTurn(text="Bonjour, où allez-vous ?")


def api() -> httpx.Client:
    return httpx.Client(base_url="http://test", transport=httpx.MockTransport(lambda r: httpx.Response(500)))


def test_historique_garde_par_session() -> None:
    llm = EchoLLM()
    sessions = ChatSessions(llm, api())
    first = sessions(ChatRequest(message="bonjour"))
    second = sessions(ChatRequest(message="et ensuite ?", session_id=first.session_id))
    other = sessions(ChatRequest(message="bonjour"))
    assert second.session_id == first.session_id != other.session_id
    # système + question ; puis système + (question, réponse) + question ; nouvelle session
    assert llm.sizes == [2, 4, 2]


def test_sessions_les_plus_anciennes_oubliees() -> None:
    sessions = ChatSessions(EchoLLM(), api(), max_sessions=2)
    ids = [sessions(ChatRequest(message="bonjour")).session_id for _ in range(3)]
    assert list(sessions.histories) == ids[1:]


def test_agent_indisponible_sans_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_key() -> None:
        raise RuntimeError("LLM_API_KEY manquante")

    monkeypatch.setattr(chat, "make_llm", no_key)
    with pytest.raises(HTTPException) as exc:
        lazy_chat_handler()(ChatRequest(message="bonjour"))
    assert exc.value.status_code == 503
