# Revue de sprint 1 — Données et métriques (9–11 décembre 2026)

**Binôme G06** : Noumbé Khary Samb Thiam (A), Alizée Deconinck (B)

## Fait
- T05 (A) : ingestion, schéma pandera (223 871 trajets valides), 3 scénarios de stress reproductibles (pluie extrême, grève des minibus, pannes massives).
- T06 (A) : notebook d'analyse exploratoire, 6 graphiques commentés. 10 hypothèses confirmées, 3 partielles, 2 rejetées (H7 chauffeur/véhicule, H15 banlieue lointaine).
- T07 (A) : features, découpage temporel (174 492 / 25 040 / 24 339), test anti-fuite sur `arrival_ts`.
- T08 (B), fait en retard le 16 déc. (PR #19 et #22) : moyenne historique par ligne × tranche horaire et intervalle naïf ± 1,645 σ. Sur septembre : couverture 0,936, largeur moyenne 67,8 min, Winkler 108,5 (BRT couvert à 99 %, bus à 92 %).
- T09 (B), fait en retard le 16 déc. (PR #17) : couverture, largeur, Winkler, couverture par segment, et la pinball de `quantile/common.py` réutilisée ; 14 tests calculés à la main.

## Pas fait
- Rien côté A : T05, T06 et T07 sont terminés et fusionnés.
- Dépendance à noter : les baselines (T08) ont besoin du découpage de T07.
- Côté B : T08 et T09 n'ont pas été livrés le 11 déc. mais le 16 déc.

## Obstacles
- CI rouge après la fusion de T05 (erreurs ruff E501 et B017) : corrigée par la PR #4.
- CI rouge après la fusion de T06 (notebook non formaté avec `ruff format`) : corrigée par une PR de formatage.
- Fichiers téléchargés renommés « (1) » par Windows : modules introuvables pour pytest.

## Décisions
- Côté B : le dépôt de travail est dans WSL (Ubuntu), pour avoir le même environnement que la CI.
- `traffic_index` manquant non imputé par la moyenne : variable `traffic_missing` ajoutée (36 % de manquants sous forte pluie, T06).
- Données jamais versionnées (`data/` dans `.gitignore`) ; chacun les régénère avec `python -m transmobil.data.split`.
- La CI vérifie désormais aussi `ruff format` et `mypy` strict (y compris `tests/`) ; chacun lance ces vérifications avant chaque `git push`.
