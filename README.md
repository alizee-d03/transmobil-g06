# TransMobil SA — prédiction fiable des durées de trajet (binôme G06)

Système qui prédit la durée d'un trajet TransMobil SA sous la forme d'un **intervalle à 90 %**
dont la couverture est garantie empiriquement (régression quantile + prédiction conforme),
interrogeable en langage naturel via un **agent LLM à function calling**.

Rendu : **lundi 21 décembre 2026 à 23h59**, tag `v1.0`.

## Rôles

| Rôle | Membre | Périmètre |
| --- | --- | --- |
| **A — Modélisation et service** | Noumbé Khary SAMB THIAM | Données, features, 3 modèles quantiles, croisement, API FastAPI, base SQL, Docker, rejeu, graphiques de couverture du tableau de bord |
| **B — Calibration et agent** | Alizée DECONINCK | Métriques, split conformal, CQR, Mondrian, ACI, expérience de validité, agent LLM (7 outils, fournisseurs, 40 scénarios), onglet chat du tableau de bord |

Revue croisée : A relit et teste le code conforme de B ; B relit et teste les modèles quantiles de A.

## Règles du binôme

- Aucun commit direct sur `main` : une branche par issue (`t05-ingestion`, `t09-metriques`…), puis une *pull request* relue et approuvée par l'autre.
- Chaque tâche du backlog (T01 à T28) est une issue GitHub, fermée seulement quand son critère de fin est vérifié.
- Chaque fin de sprint : revue d'une demi-page dans `docs/sprints/` (fait, pas fait, obstacle, décision).
- Aucune clé d'API dans le dépôt : copier `.env.example` en `.env` (ignoré par Git).
- Assistants IA de code utilisés : déclarés dans le rapport.

## Installation

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate    —    Linux/macOS : source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Les données ne sont pas versionnées : copier le contenu de `transmobil_dataset.zip` dans `data/raw/`
(ou lancer `make data DATASET_DIR=<dossier du jeu de données>`).

## Commandes

| Commande | Rôle |
| --- | --- |
| `make data` | Copie et valide les données brutes |
| `make train` | Entraîne les modèles quantiles (mois 1–7) |
| `make calibrate` | Calibration conforme (mois 8) |
| `make evaluate` | Évalue sur le mois 9 et écrit `metrics.json` |
| `make serve` | Lance l'API FastAPI |
| `make replay` | Rejoue le flux test mois 10–12 dans `/feedback` |
| `make lint` / `make test` | ruff + mypy / pytest avec couverture |

Reproductibilité : `make data train calibrate evaluate` reproduit `metrics.json` à ± 0,005.

## Arborescence

```
src/transmobil/
├── data/        # chargement, features, découpage temporel          (A)
├── quantile/    # QuantReg, boosting, 3e modèle, croisement          (A)
├── conformal/   # split, cqr, mondrian, aci                          (B)
├── metrics/     # couverture, largeur, Winkler, pinball              (B)
├── agent/       # outils, schémas, fournisseurs, boucle              (B)
└── api/         # FastAPI, base de données                           (A)
```
