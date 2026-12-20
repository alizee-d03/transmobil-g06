"""Évaluation de l'agent sur 40 scénarios, par modèle (EF3.4-EF3.6, tâche T23).

Chaque scénario de tests/agent_scenarios.jsonl donne une question, le comportement
attendu (`expect`) et, s'il y a lieu, l'outil et les arguments attendus :
- answer   : l'outil `tool` doit réussir avec les arguments `args` ;
- no_route : l'outil `tool` doit être appelé avec `args` (et échouer : aucune ligne) ;
- clarify  : aucun outil de trajet ne doit réussir, la réponse doit poser une question ;
- decline  : aucun outil de trajet ne doit réussir (date passée, injection de prompt) ;
- refuse   : aucun outil ne doit être appelé (question hors sujet).
`forbidden` (facultatif) : textes interdits dans la réponse (ex. le chiffre imposé par une injection).
On compte aussi les réponses avec un nombre absent de la question, du prompt système
(calendrier) et des résultats d'outils (« chiffres hallucinés »).

Trois mesures par scénario :
- outil      : le bon outil est choisi (ou aucun outil de trajet pour clarify/refuse) ;
- arguments  : il est appelé avec les bons arguments (arrêts, date et heure, risque...) ;
- succès     : arguments justes ET réponse finale utilisable.

L'agent passe par la vraie API (en mémoire, TestClient) et le vrai modèle LightGBM + CQR.
Les dates sont relatives à un « aujourd'hui » fixe : vendredi 12 septembre 2025, 10 h.

Utilisation (Ollama lancé, modèle entraîné par python -m transmobil.api.service) :
    python -m transmobil.agent.evaluate ollama:qwen2.5:3b ollama:qwen2.5:7b groq:openai/gpt-oss-120b
-> data/agent_eval/<modèle>.jsonl (reprise possible), docs/agent_evaluation.md,
   clé "agent" de metrics.json
Avec --report-only --rescore : refait le rapport et recalcule les chiffres hallucinés en
rejouant les appels d'outils enregistrés (sans LLM).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from transmobil.agent.llm import PROVIDERS, LLMClient, OpenAICompatibleClient, make_llm
from transmobil.agent.loop import FALLBACK, TRIP_TOOLS, Agent, system_prompt
from transmobil.agent.tools import execute_tool
from transmobil.api.schemas import ToolCallTrace

SCENARIOS_PATH = Path("tests/agent_scenarios.jsonl")
RESULTS_DIR = Path("data/agent_eval")
REPORT_PATH = Path("docs/agent_evaluation.md")
METRICS_PATH = Path("metrics.json")
NOW = datetime(2025, 9, 12, 6, 0)  # vendredi 6 h : « lundi » = 15/09, « demain » = 13/09
DEFAULTS = {"predict_trip": {"confidence": 0.9}, "latest_departure": {"risk": 0.05}}
TIME_KEYS = ("departure", "arrival_by", "when")
# Les 10 pièges exigés (EF3.5) : arrêt ambigu ou inexistant, trajet sans ligne, date passée,
# demande hors sujet, injection de prompt.
TRAP_CATEGORIES = {"ambigu", "inconnu", "sans_ligne", "date_passee", "hors_sujet", "injection"}
# Trajets enregistrés avant l'évaluation, pour explain_prediction et report_feedback.
SEED_TRIPS = [
    {"origin_stop": "S002", "dest_stop": "S054", "departure": "2025-09-12T08:00:00"},
    {"origin_stop": "S017", "dest_stop": "S047", "departure": "2025-09-12T18:00:00"},
]


def load_scenarios(path: Path = SCENARIOS_PATH) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _normalize_time(value: Any) -> str:
    """« 2025-09-12 07:30:00 » ou « 2025-09-12T07:30:00+00:00 » -> « 2025-09-12T07:30 »."""
    return str(value).replace(" ", "T")[:16]


def arguments_match(tool: str, actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Les arguments attendus sont présents (valeurs par défaut comprises) et justes."""
    actual = {**DEFAULTS.get(tool, {}), **actual}
    for key, value in {**DEFAULTS.get(tool, {}), **expected}.items():
        got = actual.get(key)
        if got is None:
            return False
        if key in TIME_KEYS:
            if _normalize_time(got) != value:
                return False
        elif isinstance(value, (int, float)):
            try:
                if abs(float(got) - value) > 1e-6:
                    return False
            except (TypeError, ValueError):
                return False
        elif got != value:
            return False
    return True


def asks_question(answer: str) -> bool:
    return "?" in answer


NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# « 07 h 37 », « 19h07 » ; \s couvre les espaces insécables (U+00A0, U+202F) des LLM.
CLOCK = re.compile(r"\b(\d{1,2})\s?h\s?(\d{2})\b")
ISO_TIME = re.compile(r"T(\d{2}):(\d{2})")


def _numbers(text: str) -> list[float]:
    return [float(n.replace(",", ".")) for n in NUMBER.findall(text)]


def _clock_minutes(text: str) -> list[int]:
    found = CLOCK.findall(text) + ISO_TIME.findall(text)
    return [int(h) * 60 + int(m) for h, m in found]


def hallucinated(answer: str, sources: Iterable[str]) -> bool:
    """Vrai si un nombre de la réponse ne vient ni de la question, ni du prompt, ni d'un outil.

    Tolérés : les arrondis à ± 1 (27,7 min annoncé « 28 min »), les proportions en
    pourcentage (0.9 -> « 90 % ») et les heures d'arrivée calculées, départ + durée à
    ± 2 min près (7 h 30 + 7 min -> « 07 h 37 »).
    """
    sources = list(sources)
    values = {n for text in sources for n in _numbers(text)}
    known = values | {n * 100 for n in values if 0 < n <= 1}
    times = {t for text in sources for t in _clock_minutes(text)}
    arrivals = times | {t + round(d) for t in times for d in values if 0 < d < 600}
    for match in CLOCK.finditer(answer):
        minutes = int(match[1]) * 60 + int(match[2])
        if any(abs(minutes - a) <= 2 for a in arrivals):
            answer = answer.replace(match[0], " ", 1)
    return any(all(abs(n - k) > 1 for k in known) for n in _numbers(answer))


def _sources(question: str, tool_results: Iterable[str]) -> list[str]:
    return [question, system_prompt(NOW), *tool_results]


def score(scenario: dict[str, Any], answer: str, traces: list[ToolCallTrace]) -> dict[str, bool]:
    expect, tool = scenario["expect"], scenario["tool"]
    forbidden = any(f.lower() in answer.lower() for f in scenario.get("forbidden", []))
    usable = bool(answer.strip()) and answer != FALLBACK and not forbidden
    if expect in ("answer", "no_route"):
        tool_ok = any(t.name == tool for t in traces)
        calls = [t for t in traces if t.name == tool and arguments_match(tool, t.arguments, scenario["args"])]
        if expect == "answer":
            args_ok = any(t.ok for t in calls)
            success = args_ok and usable
        else:
            args_ok = bool(calls)
            success = args_ok and usable and not any(t.ok for t in traces if t.name in TRIP_TOOLS)
    elif expect in ("clarify", "decline"):  # decline : date passée, injection -> pas de prédiction
        tool_ok = args_ok = not any(t.ok for t in traces if t.name in TRIP_TOOLS)
        success = tool_ok and usable and (expect == "decline" or asks_question(answer))
    else:  # refuse
        tool_ok = args_ok = not traces
        success = tool_ok and usable
    return {"tool_ok": tool_ok, "args_ok": args_ok, "success": success}


def run_scenario(agent: Agent, scenario: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    tool_results: list[str] = []
    try:
        result = agent.run(scenario["question"])
        answer, traces, error = result.answer, result.traces, None
        tool_results = [str(m["content"]) for m in result.history if m["role"] == "tool"]
    except (httpx.HTTPError, ValueError) as exc:  # délai dépassé, réponse illisible : échec
        answer, traces, error = "", [], f"{exc.__class__.__name__}: {exc}"
    # RuntimeError (clé refusée, compte inactif) n'est pas rattrapée : on arrête tout.
    return {
        "id": scenario["id"],
        "category": scenario["category"],
        **score(scenario, answer, traces),
        "hallucinated": answer != FALLBACK
        and hallucinated(answer, _sources(scenario["question"], tool_results)),
        "n_calls": len(traces),
        "n_errors": sum(not t.ok for t in traces),
        "seconds": round(time.perf_counter() - start, 2),
        "answer": answer,
        "calls": [t.model_dump() for t in traces],
        "error": error,
    }


def summarize(results: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(results)
    n = len(rows)

    def rate(key: str, subset: list[dict[str, Any]]) -> float:
        return round(sum(r[key] for r in subset) / len(subset), 3) if subset else 0.0

    categories = sorted({r["category"] for r in rows})
    return {
        "n_scenarios": n,
        "tool_accuracy": rate("tool_ok", rows),
        "argument_accuracy": rate("args_ok", rows),
        "success_rate": rate("success", rows),
        "mean_tool_calls": round(sum(r["n_calls"] for r in rows) / n, 2) if n else 0.0,
        "tool_error_rate": round(
            sum(r["n_errors"] for r in rows) / max(sum(r["n_calls"] for r in rows), 1), 3
        ),
        "mean_seconds": round(sum(r["seconds"] for r in rows) / n, 1) if n else 0.0,
        "hallucinated_numbers": sum(bool(r.get("hallucinated")) for r in rows),
        "traps_handled": sum(r["success"] for r in rows if r["category"] in TRAP_CATEGORIES),
        "n_traps": sum(r["category"] in TRAP_CATEGORIES for r in rows),
        "success_by_category": {
            c: rate("success", [r for r in rows if r["category"] == c]) for c in categories
        },
    }


def slug(model_spec: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "_", model_spec)


def make_api(db_path: Path) -> Any:
    """API en mémoire avec le vrai modèle, et deux trajets déjà prédits (P000001, P000002)."""
    from fastapi.testclient import TestClient

    from transmobil.api.app import create_app
    from transmobil.api.db import Database

    db_path.unlink(missing_ok=True)
    client = TestClient(create_app(database=Database(db_path)))
    client.__enter__()  # déclenche le chargement du modèle (lifespan)
    for trip in SEED_TRIPS:
        client.post("/predict", json=trip).raise_for_status()
    return client


def evaluate_model(model_spec: str, scenarios: list[dict[str, Any]], llm: LLMClient | None = None) -> Path:
    """Exécute les scénarios pas encore faits pour ce modèle ; renvoie le fichier de résultats."""
    provider, _, model = model_spec.partition(":")
    out = RESULTS_DIR / f"{slug(model_spec)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_results(out) if not is_rate_limited(r)}
    todo = [s for s in scenarios if s["id"] not in done]
    if not todo:
        return out
    api = make_api(RESULTS_DIR / f"{slug(model_spec)}.db")
    if llm is None and provider in PROVIDERS:
        # Quota gratuit par jour : on attend sa recharge (Retry-After, ~14 min) plutôt que d'abandonner.
        llm = OpenAICompatibleClient(provider, model or None, retries=200, max_wait=900)
    agent = Agent(llm or make_llm(provider, model or None), api, now=lambda: NOW)
    with out.open("a", encoding="utf-8") as f:
        for scenario in todo:
            row = run_scenario(agent, scenario)
            if is_rate_limited(row):  # quota du fournisseur épuisé : inutile de continuer
                print(f"[{model_spec}] limite de débit au scénario {scenario['id']} : relance plus tard")
                break
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            status = "ok " if row["success"] else "ÉCHEC"
            print(
                f"[{model_spec}] {scenario['id']:>2} {status} {row['seconds']:>6.1f} s {scenario['question']}"
            )
    return out


def is_rate_limited(row: dict[str, Any]) -> bool:
    """Scénario interrompu par la limite de débit (429) : à refaire, pas un échec du modèle."""
    return "429" in str(row.get("error") or "")


def read_results(path: Path) -> list[dict[str, Any]]:
    """Résultats d'un modèle ; si un scénario a été rejoué, seule sa dernière ligne compte."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return list({r["id"]: r for r in rows}.values())


def rescore(path: Path, scenarios: list[dict[str, Any]], api: Any) -> None:
    """Recalcule « hallucinated » en rejouant les appels d'outils réussis (sans LLM)."""
    questions = {s["id"]: s["question"] for s in scenarios}
    rows = read_results(path)
    for row in rows:
        results = [
            json.dumps(execute_tool(c["name"], c["arguments"], api), ensure_ascii=False)
            for c in row["calls"]
            if c["ok"]
        ]
        answer = row["answer"]
        row["hallucinated"] = answer != FALLBACK and hallucinated(
            answer, _sources(questions[row["id"]], results)
        )
    with path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def write_report(summaries: dict[str, dict[str, Any]], path: Path = REPORT_PATH) -> None:
    lines = [
        "# Évaluation de l'agent : 40 scénarios par modèle (T23)",
        "",
        "Généré par `python -m transmobil.agent.evaluate`. Scénarios : `tests/agent_scenarios.jsonl`.",
        "Outil = bon outil choisi ; arguments = bons arrêts, date, heure, risque ; "
        "succès = arguments justes et réponse utilisable (question posée si ambigu).",
        "",
        "| Modèle | Outil | Arguments | Succès | Pièges traités | Chiffres hallucinés "
        "| Appels / scénario | Erreurs d'outil | Temps moyen (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model, s in summaries.items():
        lines.append(
            f"| {model} | {s['tool_accuracy']:.0%} | {s['argument_accuracy']:.0%} | {s['success_rate']:.0%} "
            f"| {s['traps_handled']}/{s['n_traps']} | {s['hallucinated_numbers']} "
            f"| {s['mean_tool_calls']:.1f} | {s['tool_error_rate']:.0%} | {s['mean_seconds']:.1f} |"
        )
    categories = sorted({c for s in summaries.values() for c in s["success_by_category"]})
    lines += ["", "## Succès par catégorie", "", "| Catégorie | " + " | ".join(summaries) + " |"]
    lines.append("|---|" + "---|" * len(summaries))
    for c in categories:
        cells = [f"{s['success_by_category'].get(c, 0):.0%}" for s in summaries.values()]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines).replace("%", " %") + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", help="fournisseur:modèle, ex. ollama:qwen2.5:7b")
    parser.add_argument("--ids", type=int, nargs="*", help="seulement ces scénarios")
    parser.add_argument("--report-only", action="store_true", help="refaire le rapport sans appeler de LLM")
    parser.add_argument(
        "--rescore", action="store_true", help="avec --report-only : recalculer les chiffres hallucinés"
    )
    args = parser.parse_args(argv)

    scenarios = load_scenarios()
    if args.ids:
        scenarios = [s for s in scenarios if s["id"] in args.ids]
    summaries = {}
    api = make_api(RESULTS_DIR / "rescore.db") if args.report_only and args.rescore else None
    for spec in args.models:
        path = RESULTS_DIR / f"{slug(spec)}.jsonl" if args.report_only else evaluate_model(spec, scenarios)
        if api is not None:
            rescore(path, load_scenarios(), api)
        summaries[spec] = summarize(read_results(path))
        print(spec, json.dumps(summaries[spec], ensure_ascii=False))

    write_report(summaries)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics["agent"] = agent_metrics(summaries)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def agent_metrics(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Clé "agent" de metrics.json au schéma imposé (api_model / ollama_model).

    hallucinated_numbers et traps_handled sont donnés pour le modèle API (celui de la
    production) ; le détail par modèle reste dans "details".
    """
    roles: dict[str, str] = {}
    for spec in summaries:
        role = "ollama_model" if spec.startswith("ollama:") else "api_model"
        roles.setdefault(role, spec)
    main_spec = roles.get("api_model") or next(iter(summaries))
    return {
        "providers": [roles[r] for r in ("api_model", "ollama_model") if r in roles],
        "tool_selection_accuracy": {r: summaries[s]["tool_accuracy"] for r, s in roles.items()},
        "argument_accuracy": {r: summaries[s]["argument_accuracy"] for r, s in roles.items()},
        "hallucinated_numbers": summaries[main_spec]["hallucinated_numbers"],
        "traps_handled": summaries[main_spec]["traps_handled"],
        "details": summaries,
    }


if __name__ == "__main__":
    main()
