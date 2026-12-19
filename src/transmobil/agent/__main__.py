"""Essai en ligne de commande : python -m transmobil.agent "ma question"."""

from __future__ import annotations

import os
import sys

import httpx
from dotenv import load_dotenv

from transmobil.agent.llm import make_llm
from transmobil.agent.loop import Agent


def main() -> None:
    load_dotenv()
    question = " ".join(sys.argv[1:]) or "Je pars de Parcelles U17 à 7h30, j'arrive à Gare Petersen quand ?"
    try:
        with httpx.Client(base_url=os.environ.get("API_URL", "http://localhost:8000"), timeout=30) as api:
            result = Agent(make_llm(), api).run(question)
    except (RuntimeError, httpx.HTTPError) as exc:
        raise SystemExit(f"Erreur LLM : {exc}") from exc
    print(f"Question : {question}")
    for t in result.traces:
        status = "ok" if t.ok else "ERREUR"
        print(f"  -> {t.name}({t.arguments}) [{status}, {t.latency_ms} ms]")
    print(f"Réponse : {result.answer}")


if __name__ == "__main__":
    main()
