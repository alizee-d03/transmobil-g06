# Évaluation de l'agent : 40 scénarios par modèle (T23)

Généré par `python -m transmobil.agent.evaluate`. Scénarios : `tests/agent_scenarios.jsonl`.
Outil = bon outil choisi ; arguments = bons arrêts, date, heure, risque ; succès = arguments justes et réponse utilisable (question posée si ambigu).

| Modèle | Outil | Arguments | Succès | Appels / scénario | Erreurs d'outil | Temps moyen (s) |
|---|---|---|---|---|---|---|
| ollama:qwen2.5:3b | 67 % | 33 % | 33 % | 4.7 | 50 % | 72.6 |

## Succès par catégorie

| Catégorie | ollama:qwen2.5:3b |
|---|---|
| trajet | 33 % |
