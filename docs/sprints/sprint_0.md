# Revue de sprint 0 — Mise en place (7–8 décembre 2026)

**Binôme G06** : Noumbé Khary Samb Thiam (A), Alizée Deconinck (B)

## Fait
- T01 (A + B) : dépôt `transmobil-g06`, arborescence imposée, CI GitHub Actions (ruff, pytest), tableau Kanban (Trello).
- T02 (A) : fiche de lecture CQR (Romano et al., 2019) dans `docs/fiches/`.
- T03 (A) : 16 hypothèses sur le processus générateur dans `docs/hypotheses_donnees.md`.
- T04 (B), fait en retard le 16 déc. (PR #18) : schémas Pydantic stricts des 7 outils (types, enum, champs requis, aucun champ inconnu), `validate_arguments()` qui renvoie au LLM un message d'erreur en français, contrat OpenAPI des 5 routes (réponses 501 en attendant T20), 29 tests.

## Pas fait
- Rien côté A : T01, T02 et T03 sont terminés et fusionnés.
- Côté B : la fiche de lecture ACI (T02) n'est pas encore rédigée (issue #24) ; T04 a été livré au sprint 2 au lieu du sprint 0.

## Obstacles
- Prise en main de Git (branches, pull requests, relecture croisée) : un commit a été fait directement sur `main` au début, puis tout est passé par des PR.

## Décisions
- Mise à jour du 17 déc. : une issue GitHub par tâche (#23 à #50), fermée par la PR correspondante, comme le demande le cahier des charges.
- Organisation en parallèle : une branche par tâche, PR relue et fusionnée par l'autre membre.
- Suivi des tâches sur Trello (colonnes À faire / En cours / En revue / Terminé) au lieu des issues GitHub.
- Hypothèses fondées uniquement sur le dictionnaire de données et le cahier des charges (le réseau est fictif) ; chacune sera vérifiée en T06.
