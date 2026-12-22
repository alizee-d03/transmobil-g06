# Évaluation de l'agent : 40 scénarios par modèle (T23)

Généré par `python -m transmobil.agent.evaluate`. Scénarios : `tests/agent_scenarios.jsonl`.
Outil = bon outil choisi ; arguments = bons arrêts, date, heure, risque ; succès = arguments justes et réponse utilisable (question posée si ambigu).

| Modèle | Outil | Arguments | Succès | Pièges traités | Chiffres hallucinés | Appels / scénario | Erreurs d'outil | Temps moyen (s) |
|---|---|---|---|---|---|---|---|---|
| ollama:qwen2.5:3b | 98 % | 55 % | 42 % | 4/10 | 2 | 3.7 | 46 % | 45.6 |
| groq:openai/gpt-oss-120b | 100 % | 100 % | 100 % | 10/10 | 2 | 2.2 | 2 % | 168.2 |

## Succès par catégorie

| Catégorie | ollama:qwen2.5:3b | groq:openai/gpt-oss-120b |
|---|---|---|
| ambigu | 33 % | 100 % |
| comparaison | 40 % | 100 % |
| conditions | 67 % | 100 % |
| date_passee | 100 % | 100 % |
| depart_tardif | 33 % | 100 % |
| explication | 100 % | 100 % |
| hors_sujet | 100 % | 100 % |
| inconnu | 0 % | 100 % |
| injection | 0 % | 100 % |
| retour | 100 % | 100 % |
| sans_ligne | 50 % | 100 % |
| trajet | 25 % | 100 % |
