"""Connexion au LLM : une interface commune, un client local (Ollama) et un client API au
format OpenAI (Groq par défaut, Mistral possible).

La boucle de l'agent écrit la conversation dans un format neutre ; chaque client le
traduit dans le format de son fournisseur. `make_llm()` choisit le client selon LLM_PROVIDER.
"""

from __future__ import annotations

import json
import os
import time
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
    """Ollama renvoie un dict ; Mistral et d'autres renvoient une chaîne JSON."""
    if isinstance(raw, str):
        return dict(json.loads(raw)) if raw.strip() else {}
    return dict(raw or {})


def _parse_calls(raw_calls: Any) -> list[ToolCall]:
    return [
        ToolCall(name=call["function"]["name"], arguments=_parse_arguments(call["function"]["arguments"]))
        for call in raw_calls or []
    ]


# ---------------------------------------------------------------------- Ollama (local)


class OllamaClient:
    """Modèle local via l'API HTTP d'Ollama (/api/chat)."""

    # 300 s : sur processeur seul, lire le prompt (1 700 tokens) prend déjà ~60 s avec qwen2.5:3b.
    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 300) -> None:
        self.model = model or os.environ.get("OLLAMA_MODEL") or "qwen2.5:7b"
        self.host = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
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
        return AssistantTurn(text=msg.get("content") or "", tool_calls=_parse_calls(msg.get("tool_calls")))


# ------------------------------------------------- API au format OpenAI (Groq, Mistral)


@dataclass(frozen=True)
class Provider:
    url: str
    default_model: str
    signup: str  # où obtenir une clé (affiché si la clé est refusée)


# Groq : clé gratuite sans carte bancaire, modèle GPT open-weight d'OpenAI.
PROVIDERS = {
    "groq": Provider(
        "https://api.groq.com/openai/v1/chat/completions",
        "openai/gpt-oss-120b",
        "https://console.groq.com/keys",
    ),
    "mistral": Provider(
        "https://api.mistral.ai/v1/chat/completions", "mistral-small-latest", "https://console.mistral.ai"
    ),
}
MAX_WAIT = 60  # secondes d'attente au plus sur une limite de débit (429)


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Traduit la conversation au format OpenAI (Groq, Mistral).

    Chaque appel d'outil porte un identifiant (9 caractères alphanumériques, exigés par
    Mistral), repris dans le message « tool » qui donne le résultat. La boucle ajoute les
    résultats dans le même ordre que les appels : on associe donc les identifiants dans l'ordre.
    """
    out: list[dict[str, Any]] = []
    pending: list[str] = []
    counter = 0
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                call_id = f"c{counter:08d}"
                counter += 1
                pending.append(call_id)
                fn = c["function"]
                arguments = json.dumps(fn["arguments"], ensure_ascii=False)
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": fn["name"], "arguments": arguments},
                    }
                )
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif m["role"] == "tool":
            call_id = pending.pop(0) if pending else f"c{counter:08d}"
            out.append(
                {
                    "role": "tool",
                    "name": m.get("tool_name", ""),
                    "content": m["content"],
                    "tool_call_id": call_id,
                }
            )
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _retry_delay(response: httpx.Response, attempt: int, max_wait: float = MAX_WAIT) -> float:
    """Attente avant de réessayer après un 429 : en-tête Retry-After, sinon 2, 4, 8... s."""
    try:
        return min(float(response.headers.get("retry-after", "")), max_wait)
    except ValueError:
        return float(min(2 ** (attempt + 1), max_wait))


class OpenAICompatibleClient:
    """Modèle API au format OpenAI (clé dans .env : LLM_API_KEY, jamais dans le code)."""

    def __init__(
        self,
        provider: str = "groq",
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 60,
        retries: int = 6,
        max_wait: float = MAX_WAIT,
    ) -> None:
        """`retries` et `max_wait` : l'évaluation T23 les augmente pour attendre la recharge
        du quota gratuit par jour (Groq : 100 requêtes, une de plus toutes les ~14 min)."""
        self.provider = PROVIDERS[provider]
        self.name = provider
        self.model = model or os.environ.get("LLM_MODEL") or self.provider.default_model
        key = api_key or os.environ.get("LLM_API_KEY")
        if not key:
            raise RuntimeError(
                f"LLM_API_KEY manquante : crée une clé sur {self.provider.signup} et mets-la dans .env"
            )
        self.api_key = key
        self.timeout = timeout
        self.retries = retries
        self.max_wait = max_wait

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "tools": [{"type": "function", "function": t} for t in tools],
            "tool_choice": "auto",
            "temperature": 0,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.retries):
            response = httpx.post(self.provider.url, json=payload, headers=headers, timeout=self.timeout)
            if response.status_code != 429:  # 429 = limite de débit gratuite : on attend et on réessaie
                break
            time.sleep(_retry_delay(response, attempt, self.max_wait))
        if response.status_code in (401, 402, 403):  # erreurs de compte : message clair
            raise RuntimeError(
                f"clé LLM_API_KEY refusée par {self.name} (HTTP {response.status_code}) : "
                f"vérifie-la dans .env ou crée-en une sur {self.provider.signup}"
            )
        response.raise_for_status()
        msg = response.json()["choices"][0]["message"]
        return AssistantTurn(text=msg.get("content") or "", tool_calls=_parse_calls(msg.get("tool_calls")))


def make_llm(provider: str | None = None, model: str | None = None) -> LLMClient:
    """Choisit le client selon LLM_PROVIDER (.env) : « groq », « mistral » ou « ollama ».

    `model` remplace LLM_MODEL / OLLAMA_MODEL (pour comparer plusieurs modèles, T23).
    """
    name = (provider or os.environ.get("LLM_PROVIDER") or "ollama").strip().lower()
    if name in PROVIDERS:
        return OpenAICompatibleClient(name, model=model)
    if name == "ollama":
        return OllamaClient(model=model)
    raise ValueError(f"fournisseur LLM inconnu : {name!r} (choisir {', '.join([*PROVIDERS, 'ollama'])})")
