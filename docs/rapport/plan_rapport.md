# Plan du rapport technique — TransMobil G06 (T27)

Rendu : `docs/rapport.pdf`, **20 à 30 pages**, avant le lundi 21 décembre 2026 à 23h59 (tag `v1.0`).
Contenu imposé par le cahier des charges : problème, données, méthodes **avec les formules**,
résultats, **analyse honnête des échecs de l'agent**, limites, journal des sprints.
Grille : « formules justes, échecs analysés honnêtement » (1 point), et l'oral interroge chacune
sur la partie de l'autre : chaque section doit être compréhensible par les deux.

Légende : **A** = Noumbé (modélisation et service), **B** = Alizée (calibration et agent).
Les chiffres viennent de `metrics.json` ; « ⚠️ » = à compléter ou à vérifier avant le rendu.

| # | Section | Rédige | Pages |
|---|---|---|---|
| 0 | Page de titre, résumé, sommaire | A + B | 2 |
| 1 | Problème et objectifs | A | 1,5 |
| 2 | Données et analyse exploratoire | A | 3 |
| 3 | Régression quantile | A | 3,5 |
| 4 | Prédiction conforme | B | 5 |
| 5 | Agent LLM à function calling | B | 4 |
| 6 | Service, API et supervision | A (+ B pour /chat) | 2,5 |
| 7 | Limites et pistes | A + B | 1 |
| 8 | Gestion de projet et journal des sprints | A + B | 2 |
| 9 | Déclaration des assistants IA, références | A + B | 0,5 |
| — | Annexes (schémas d'outils, base SQL, commandes) | A + B | 2 à 4 |
| | **Total** | | **≈ 27 à 29** |

---

## 0. Page de titre, résumé, sommaire (A + B)

- Titre, binôme, rôles, lien du dépôt, tag `v1.0`, date.
- Résumé en 10 lignes avec les 4 chiffres clés :
  - couverture CQR LightGBM en validation (septembre) : **0,896** pour une cible de 0,90, largeur **27,7 min** ;
  - même couverture avec un intervalle **2,4 fois plus étroit** que la baseline naïve (67,8 min) ;
  - pire segment Mondrian : **0,874** ; ACI sous dérive simulée : couverture glissante 7 j au pire **0,888** ;
  - agent : ⚠️ taux de succès sur 40 scénarios (T23, en cours).

## 1. Problème et objectifs (A)

- Aujourd'hui, une durée moyenne affichée, fausse de 15 à 40 min en pointe. Objectif : « entre 28 et 52 min,
  avec 90 % de confiance », et cette promesse doit être **tenue** (≥ 90 trajets réels sur 100).
- Les trois difficultés : hétéroscédasticité, garantie statistique, dérive temporelle.
- Architecture cible : reprendre le schéma du cahier des charges (pipeline hors ligne → API → agent → tableau de bord).
- Tableau des exigences EF1 à EF4 → où elles sont traitées dans le rapport et dans le code.

## 2. Données et analyse exploratoire (A)

Sources : `docs/hypotheses_donnees.md` (T03), `notebooks/T06_analyse_exploratoire.ipynb` (6 graphiques).

- 2.1 Jeu de données : 223 871 trajets (janvier à septembre 2025), 15 lignes, 120 arrêts, calendrier.
- 2.2 Les propriétés découvertes, **chiffrées** : variance par heure et par mode (minibus 2 à 3 fois plus variable que
  le BRT), queue droite (1 à 2 % de pannes, durée × 2 à × 4), 5 à 10 % de `traffic_index` manquant **non aléatoire**
  (pluie). 3 ou 4 graphiques du notebook avec une phrase de conclusion chacun.
- 2.3 Validation pandera et scénarios de stress (T05).
- 2.4 Découpage temporel imposé (mois 1–7 / 8 / 9 / 10–12) et **test anti-fuite** sur `arrival_ts` (T07).
- 2.5 Features (T07) : liste courte, traitement de `traffic_index` manquant (indicateur `traffic_missing`).

## 3. Régression quantile (A)

- 3.1 Perte pinball, **formule** (annexe A du cahier des charges) et pourquoi elle donne un quantile.
- 3.2 Baseline EF1.1 : moyenne par ligne × tranche horaire ± 1,645 σ → couverture 0,936 mais largeur **67,8 min**
  (Winkler 108,5) : couvre en élargissant partout.
- 3.3 Les trois modèles, avec les 7 quantiles (0,05 à 0,95) :

  | Modèle | Pinball moyenne | Croisement avant | Après tri |
  |---|---|---|---|
  | QuantReg (splines heure, heure × mode) | 2,187 | 0 % | 0 % |
  | LightGBM + Optuna (30 essais) | **2,176** | 0,64 % | 0 % |
  | Forêt quantile (QRF) | 2,259 | 0 % | 0 % |

- 3.4 Croisement des quantiles (EF1.5) : définition, correction par tri (réarrangement de Chernozhukov), taux avant/après.
- 3.5 Choix de LightGBM pour la suite (meilleure pinball, et meilleur Winkler après CQR, voir 4.3).
- ⚠️ Graphique : pinball par quantile pour les 3 modèles (données dans `data/predictions/*_scores.json`).

## 4. Prédiction conforme (B)

Sources : `docs/fiches/fiche_lecture_CQR.md`, `docs/fiches/fiche_lecture_ACI.md`, `src/transmobil/conformal/`.

- 4.1 Principe et garantie : échangeabilité ⇒ P(Y ∈ C(X)) ≥ 1 − α. Quantile conforme
  Q = k-ième score, k = ⌈(n + 1)(1 − α)⌉, et pourquoi le « + 1 ».
- 4.2 Split conformal (EF2.1) : score |y − q50|, intervalle [q50 − Q ; q50 + Q], largeur **constante**.
- 4.3 CQR (EF2.2), **formules** de l'annexe B : E = max(q05 − y, y − q95), C(x) = [q05 − Q ; q95 + Q].
  Tableau validation (septembre), calibration sur août :

  | Méthode (LightGBM) | Couverture | Largeur (min) | Winkler |
  |---|---|---|---|
  | Naïve ± 1,645 σ | 0,936 | 67,8 | 108,5 |
  | Split conformal | 0,898 | 29,9 | 69,2 |
  | **CQR** | **0,896** | **27,7** | **47,0** |
  | Mondrian | 0,897 | 27,8 | 47,0 |
  | ACI (γ = 0,001) | 0,898 | 30,0 | 51,1 |

  Message clé : même couverture, mais la CQR adapte la largeur au contexte ; le split conformal sur-couvre le BRT
  (0,99) et sous-couvre les minibus (0,83), la CQR les ramène tous près de 0,90 (0,906 / 0,894 / 0,896).
  Mentionner aussi les 3 modèles (couverture CQR ∈ [0,895 ; 0,897], critère [0,88 ; 0,92] atteint).
- 4.4 Interval score (Winkler), **formule** (annexe C), et arbitrage couverture/largeur.
- 4.5 CQR Mondrian (EF2.3) : segments mode × pointe × météo, regroupement des segments < 200 points.
  Écart de couverture entre segments **2,7 points** (CQR globale : 4,7), pire segment **0,874**
  (minibus, heure creuse, forte pluie). Tableau ou carte de chaleur des 18 segments.
- 4.6 ACI (EF2.4), **formule** (annexe D) : α_{t+1} = α_t + γ(α − err_t).
  5 valeurs de γ testées (0 à 0,05) ; dérive simulée (L04, L07, L11 20 % plus rapides et plus variables dès le 15 septembre) :
  CQR fixe → couverture glissante 7 j au pire **0,821**, ACI γ = 0,001 → **0,888**. Critère de choix de γ :
  meilleur Winkler parmi ceux qui tiennent 0,88. ⚠️ Figure : couverture glissante CQR fixe contre ACI dans le temps.
  ⚠️ Expliquer pourquoi la dérive est **simulée** (pas de cible sur octobre à décembre).
- 4.7 Expérience de validité (EF2.6), **formule** (annexe E) : 100 calibrations de 1 000 trajets.
  Couverture moyenne **0,899** (théorie 0,900), écart-type **0,0091** (théorie 0,0095), test KS p = 0,34.
  Figure `docs/figures/t18_couverture_100_tirages.png`.
- 4.8 Comparaison MAPIE (EF2.5) : mêmes bornes, écart de couverture **0,0 point** (< 0,5 exigé).
  Piège à raconter : MAPIE corrige par défaut chaque borne séparément ; il faut `symmetric_correction=True` pour
  retrouver la CQR de Romano.

## 5. Agent LLM à function calling (B)

Sources : `src/transmobil/agent/`, `docs/schemas_outils.json`, `docs/agent_evaluation.md` (T23), `docs/agent_echecs_qwen3b.md`.

- 5.1 Les 7 outils : tableau (entrée → sortie → route de l'API). Règle : l'agent n'accède aux modèles que par l'API.
- 5.2 Schémas stricts (EF3.1) : Pydantic, `extra="forbid"`, enum, heures de service ; erreurs renvoyées en français au
  LLM pour qu'il se corrige.
- 5.3 Boucle multi-tours : schéma de la boucle (LLM → appels d'outils → résultats → LLM), `max_steps`.
- 5.4 **Garde-fous côté code** (le cœur de « aucun chiffre inventé ») :
  arrêts obligatoirement issus de `resolve_stop` ; arrêt ambigu ⇒ question à l'usager (EF3.2) ; correction des
  `stop_id` mal recopiés ; refus d'une réponse contenant un chiffre absent de la question sans outil chiffré réussi.
- 5.5 Abstraction fournisseur (EF3.4) : interface `LLMClient`, `OllamaClient`, `MistralClient`, `make_llm()`.
- 5.6 Évaluation sur 40 scénarios (EF3.5) : ⚠️ tableau de `docs/agent_evaluation.md` (outil, arguments, succès,
  par catégorie et par modèle).
- 5.7 **Analyse des échecs** (section notée) : partir des traces JSONL (`data/agent_eval/`) :
  - qwen2.5:3b n'appelait jamais `resolve_stop` et inventait des `stop_id` (S17, S123) ; le message d'erreur
    « Arrêts disponibles : aucun » lui faisait croire que l'arrêt n'existait pas → message corrigé, le modèle se
    corrige alors seul (exemple de trace avant/après) ;
  - confusion « heure de départ » / « heure d'arrivée » (predict_trip contre latest_departure) ;
  - la question par défaut « Parcelles U17 → Gare Petersen » n'est desservie par aucune ligne (scénario « sans ligne ») ;
  - le 7B est trop lent sur processeur seul (plus de 120 s par appel) : non évalué, à dire honnêtement ;
  - ⚠️ compléter avec les échecs du tableau final.
- 5.8 Latence : ⚠️ p95 de `/chat` (objectif < 6 s avec un modèle API) ; sur CPU, le modèle local est bien au-dessus.

## 6. Service, API et supervision (A, + B pour /chat)

- 6.1 API FastAPI : les 5 routes imposées + `/explain`, `/conditions`, `/compare`, `/latest-departure`
  (contrat `docs/openapi.json`). ⚠️ Latence p95 de `/predict` (objectif < 200 ms).
- 6.2 Base SQLite (EF4.2) : **schéma à fournir** (tables prédictions et retours, colonnes, clés).
- 6.3 Explications SHAP (T21) : TreeSHAP de LightGBM sur q50, conversion en minutes.
- 6.4 Tableau de bord (EF4.3) : capture de l'onglet chat (B) et des graphiques de couverture avec alerte < 85 % (A).
- 6.5 ⚠️ Docker Compose et script de rejeu (EF4.4, T24) : effet de l'ACI sur la couverture pendant le rejeu.
- 6.6 Qualité : CI (ruff, mypy, pytest), ⚠️ nombre de tests et couverture de code finale (≥ 70 %).
- 6.7 ⚠️ `predictions.csv` sur le test caché (T22) : format, nombre de lignes.

## 7. Limites et pistes (A + B)

- Garantie **marginale** seulement ; la couverture conditionnelle par segment n'est qu'approchée par Mondrian.
- Dérive simulée faute de cible sur octobre à décembre ; γ choisi sur cette simulation.
- Agent : dépend fortement du modèle ; le petit modèle local a besoin des garde-fous ; latence CPU.
- Trajets avec correspondance non gérés (pas d'intervalle multi-segments).
- Pistes : conformal conditionnel local, EnbPI, modèle API pour la production.

## 8. Gestion de projet et journal des sprints (A + B)

- Organisation : issues T01–T28, une branche et une PR approuvée par l'autre par tâche, CI obligatoire.
- Résumé des revues `docs/sprints/sprint_0.md` à `sprint_2.md` ⚠️ + sprints 3 et 4 à rédiger
  (fait / pas fait / obstacles / décisions).
- Incidents à raconter : encodage cp1252 (PR #20) ; PR #59 (ACI) fusionnée par erreur dans la branche T16 au lieu de
  `main`, corrigée par une nouvelle PR ; durcissement de la CI en cours de route.
- ⚠️ Répartition des contributions (commits, PR, revues croisées T26).

## 9. Déclaration des assistants IA et références (A + B)

- **Obligatoire** : déclarer l'usage d'assistants IA de code (lesquels, pour quoi faire) ; rappeler que chaque ligne
  est comprise et expliquée à l'oral.
- Bibliothèques hors liste autorisée à justifier : `quantile-forest` (autorisée), `pandera`, `httpx`, `matplotlib`,
  `python-dotenv` ⚠️ (une phrase chacune).
- Références : Romano et al. (2019) ; Gibbs et Candès (2021) ; Angelopoulos et Bates (2021) ; Koenker et Bassett (1978).

## Annexes

- A. Schémas JSON des 7 outils (extrait de `docs/schemas_outils.json`).
- B. Schéma de la base SQL.
- C. Commandes de reproduction : `make data train calibrate evaluate`, `make experiment`, `make serve`,
  `make dashboard`, `python -m transmobil.agent.evaluate ...`.
- D. Les 40 scénarios (tableau compact : catégorie, question, outil attendu).

---

## Répartition et calendrier proposés

| Quand | A (Noumbé) | B (Alizée) |
|---|---|---|
| Dimanche 20 soir | Sections 1, 2, 3 | Sections 4, 5 (sauf 5.6–5.7) |
| Lundi 21 matin | Section 6, captures du tableau de bord | 5.6–5.7 avec le tableau T23, section 0 |
| Lundi 21 après-midi | Relecture de 4 et 5 | Relecture de 2, 3 et 6 |
| Lundi 21, 18 h au plus tard | Sections 7, 8, 9 à deux, PDF, tag `v1.0` | |

Format conseillé : un seul document partagé (Google Docs ou Overleaf), exporté en `docs/rapport.pdf`.
