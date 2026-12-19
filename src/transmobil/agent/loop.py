"""Boucle de l'agent à function calling (T15, EF3).

À chaque tour : on envoie la conversation au LLM ; s'il demande des outils, on les
exécute et on lui renvoie les résultats ; on recommence jusqu'à ce qu'il réponde en
texte (au plus `max_steps` fois, pour éviter une boucle infinie).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

from transmobil.agent.llm import LLMClient
from transmobil.agent.schemas import tool_definitions
from transmobil.agent.tools import execute_tool
from transmobil.api.schemas import ToolCallTrace

SYSTEM_PROMPT = """Tu es l'assistant de TransMobil SA, le réseau de bus, BRT et minibus de Dakar.
Nous sommes le {now:%A %d %B %Y}, il est {now:%H:%M}.

Règles :
1. Réponds toujours en français, en phrases courtes.
2. N'invente JAMAIS un chiffre : toute durée, heure ou probabilité doit venir d'un outil.
3. Pour chaque arrêt cité par l'usager, appelle d'abord resolve_stop pour obtenir son identifiant (S001...).
4. Si resolve_stop renvoie plusieurs arrêts, NE CHOISIS PAS : demande à l'usager lequel il veut.
5. Si resolve_stop ne renvoie aucun arrêt, dis-le et demande de reformuler.
6. Pour une durée, donne la fourchette (lower à upper) et le niveau de confiance, pas seulement la médiane.
7. Si un outil renvoie "error", corrige tes arguments ou explique le problème à l'usager.
8. Si la question n'a rien à voir avec les trajets TransMobil, dis poliment que tu ne peux pas aider.
"""

FALLBACK = "Désolé, je n'ai pas réussi à répondre. Pouvez-vous reformuler votre question ?"


@dataclass
class AgentResult:
    answer: str
    history: list[dict[str, Any]]  # conversation sans le message système (pour le tour suivant)
    traces: list[ToolCallTrace]


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        api: httpx.Client,
        max_steps: int = 6,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.llm = llm
        self.api = api
        self.max_steps = max_steps
        self.now = now

    def run(self, message: str, history: list[dict[str, Any]] | None = None) -> AgentResult:
        system = {"role": "system", "content": SYSTEM_PROMPT.format(now=self.now())}
        messages: list[dict[str, Any]] = [system, *(history or []), {"role": "user", "content": message}]
        traces: list[ToolCallTrace] = []
        tools = tool_definitions()

        for _ in range(self.max_steps):
            turn = self.llm.chat(messages, tools)

            if not turn.tool_calls:  # réponse finale en texte
                messages.append({"role": "assistant", "content": turn.text})
                return AgentResult(turn.text, messages[1:], traces)

            # Le LLM demande des outils : on garde sa demande dans la conversation...
            messages.append(
                {
                    "role": "assistant",
                    "content": turn.text,
                    "tool_calls": [
                        {"function": {"name": c.name, "arguments": c.arguments}} for c in turn.tool_calls
                    ],
                }
            )
            # ... puis on exécute chaque outil et on lui renvoie le résultat.
            for call in turn.tool_calls:
                start = time.perf_counter()
                result = execute_tool(call.name, call.arguments, self.api)
                latency_ms = (time.perf_counter() - start) * 1000
                traces.append(
                    ToolCallTrace(
                        name=call.name,
                        arguments=call.arguments,
                        ok="error" not in result,
                        latency_ms=round(latency_ms, 1),
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": call.name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        return AgentResult(FALLBACK, messages[1:], traces)
