"""Connexion au LLM (T15) : une interface commune + le client Ollama.

T23 ajoutera un deuxième client (modèle API) qui respecte la même interface.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass
class ToolCall:
    """Un appel d'outil demandé par le LLM."""

    name: str
    arguments: dict[str, Any]


@dataclass
class AssistantTurn:
    """Une réponse du LLM : soit du texte (fin), soit des appels d'outils."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn: ...


def _parse_arguments(raw: Any) -> dict[str, Any]:
    """Ollama renvoie un dict ; certains modèles renvoient une chaîne JSON."""
    if isinstance(raw, str):
        return dict(json.loads(raw)) if raw.strip() else {}
    return dict(raw or {})


class OllamaClient:
    """Modèle local via l'API HTTP d'Ollama (/api/chat)."""

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 120) -> None:
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.timeout = timeout

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": [{"type": "function", "function": t} for t in tools],
            "stream": False,
            "options": {"temperature": 0},
        }
        response = httpx.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        response.raise_for_status()
        msg = response.json()["message"]

        # Le LLM demande des outils (liste non vide) ou répond en texte (liste vide).
        calls = [
            ToolCall(name=call["function"]["name"], arguments=_parse_arguments(call["function"]["arguments"]))
            for call in msg.get("tool_calls") or []
        ]
        return AssistantTurn(text=msg.get("content") or "", tool_calls=calls)
