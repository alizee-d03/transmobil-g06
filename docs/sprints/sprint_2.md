# Revue de sprint 2 — Modèles quantiles et CQR (12–15 décembre 2026)

**Binôme G06** : Noumbé Khary Samb Thiam (A), Alizée Deconinck (B)

## Fait
- T10 (A) : régression quantile linéaire (statsmodels, splines sur l'heure, interactions heure × mode), pinball moyenne 2,187.
- T11 (A) : LightGBM quantile + Optuna (30 essais, validation temporelle mois 1–6 → juillet, paramètres dans `config/lgbm_best_params.json`), pinball moyenne 2,176.
- T12 (A) : forêt aléatoire quantile (quantile-forest), pinball moyenne 2,259.
- T13 (A) : correction du croisement par tri (réarrangement), taux de croisement 0 % pour les 3 modèles (LightGBM : 0,64 % avant).
- T14 (B, PR #21) : split conformal et CQR maison, calibrés sur août et évalués sur septembre. Retenu : LightGBM + CQR, couverture 0,896, largeur 27,7 min, Winkler 47,0 (split conformal : 0,898 / 29,9 min / 69,2). Critère [0,88 ; 0,92] atteint pour les 3 modèles.

## Pas fait
- Rien côté A : T10 à T13 sont terminés (PR ouvertes ou fusionnées).
- Côté B : T15 (squelette d'agent) n'est pas commencé, il est reporté au sprint 3 (issue #37).

## Obstacles
- `config/lgbm_best_params.json` écrit en cp1252 sous Windows : `--skip-tuning` plantait sous Linux, corrigé par la PR #20 (UTF-8 imposé).
- Mémoire insuffisante pour entraîner les 3 modèles d'affilée : lancés un par un.
- Règles de la CI renforcées pendant le sprint (format, mypy strict sur les tests) : T10 a dû être reformaté et annoté avant sa PR.
- Les trois modèles atteignent une couverture brute de 89,1 à 89,7 % pour q05–q95 : légèrement sous les 90 % visés.

## Décisions
- CQR retenue plutôt que le split conformal : même couverture, mais Winkler 47 contre 69 car la largeur s'adapte au trajet. La correction Q est faible (0,06 min) : la CQR apporte surtout la garantie de couverture. Les bornes basses négatives sont ramenées à 0.
- Les trois modèles prédisent log(durée) puis reviennent en minutes : effets multiplicatifs, pinball environ 20 % plus basse pour QuantReg.
- Arrêts, chauffeur et âge du véhicule retirés de LightGBM et de la QRF (H7 et H15 rejetées en T06 ; les garder dégradait la pinball).
- LightGBM retenu comme modèle de base pour la CQR et `predictions.csv` : pinball la plus basse et intervalle le plus étroit (27,6 min).
- Le gain des modèles complexes sur QuantReg est faible (0,5 %) : à analyser dans le rapport.
