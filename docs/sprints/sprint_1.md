# Revue de sprint 1 — Données et métriques (9–11 décembre 2026)

**Binôme G06** : Noumbé Khary Samb Thiam (A), Alizée Deconinck (B)

## Fait
- T05 (A) : ingestion, schéma pandera (223 871 trajets valides), 3 scénarios de stress reproductibles (pluie extrême, grève des minibus, pannes massives).
- T06 (A) : notebook d'analyse exploratoire, 6 graphiques commentés. 10 hypothèses confirmées, 3 partielles, 2 rejetées (H7 chauffeur/véhicule, H15 banlieue lointaine).
- T07 (A) : features, découpage temporel (174 492 / 25 040 / 24 339), test anti-fuite sur `arrival_ts`.
- T08 (B) : baselines — *[à compléter par Alizée]*
- T09 (B) : module de métriques — *[à compléter par Alizée]*

## Pas fait
- Rien côté A : T05, T06 et T07 sont terminés et fusionnés.
- Dépendance à noter : les baselines (T08) ont besoin du découpage de T07.

## Obstacles
- CI rouge après la fusion de T05 (erreurs ruff E501 et B017) : corrigée par la PR #4.
- CI rouge après la fusion de T06 (notebook non formaté avec `ruff format`) : corrigée par une PR de formatage.
- Fichiers téléchargés renommés « (1) » par Windows : modules introuvables pour pytest.

## Décisions
- `traffic_index` manquant non imputé par la moyenne : variable `traffic_missing` ajoutée (36 % de manquants sous forte pluie, T06).
- Données jamais versionnées (`data/` dans `.gitignore`) ; chacun les régénère avec `python -m transmobil.data.split`.
- La CI vérifie désormais aussi `ruff format` et `mypy` strict (y compris `tests/`) ; chacun lance ces vérifications avant chaque `git push`.
