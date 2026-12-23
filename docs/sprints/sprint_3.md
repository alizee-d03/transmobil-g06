# Revue de sprint 3 — API, explications et prédictions de test (16–18 décembre 2026)

**Binôme G06** : Noumbé Khary Samb Thiam (A), Alizée Deconinck (B)

## Fait
- T20 (A) : API FastAPI (`api/app.py`) sur le contrat d'Alizée (`api/schemas.py`, T04) : POST /predict, /chat, /feedback, GET /health, /coverage. Base SQLite (`api/db.py`) : tables `predictions` et `feedbacks`, identifiants `P000001`… Le service de prédiction (`api/service.py`) choisit la ligne la plus rapide entre les deux arrêts et renvoie l'intervalle CQR au niveau demandé. Tests httpx sur toutes les routes.
- T21 (A) : GET /explain/{trip_id} : 5 facteurs TreeSHAP calculés par LightGBM (`pred_contrib=True`), convertis du log en minutes, renvoyés en moins de 300 ms (vérifié par un test). Exemple Parcelles U17 → Place de l'Indépendance, lundi 7h30 : médiane 6,7 min ; distance −11,0 min, nombre d'arrêts −5,3 min, trafic +1,8 min.
- T22 (A) : `predictions.csv` sur `test_cache.csv` (76 129 trajets d'octobre à décembre), au format imposé, avec LightGBM + CQR calibrée sur août. Répétition sur septembre : correction Q = 0,057 min, couverture 89,6 %, largeur moyenne 27,7 min. Sur le test : largeur moyenne 26,2 min.
- T16 (B) : CQR Mondrian par segment mode × pointe × météo (18 segments, regroupement hiérarchique sous 200 points). Écart de couverture entre segments : 4,7 points avec la CQR globale, 2,7 points avec Mondrian (critère < 3), largeur quasi identique (27,8 contre 27,7 min).
- T17 (B) : ACI, γ = 0,001 retenu sur une dérive simulée à partir du 15 septembre (lignes L04, L07, L11 20 % plus rapides). Pire couverture glissante sur 7 jours : 0,821 pour la CQR fixe, 0,888 avec l'ACI.
- T18 (B) : 100 tirages de 1 000 trajets de calibration : couverture moyenne 0,899 (écart-type 0,0091), contre 0,900 (0,0095) pour la loi théorique Beta(901, 100), test de Kolmogorov-Smirnov p = 0,34 ; même couverture que MAPIE (écart de 0,0 point, avec `symmetric_correction=True`).
- T15, T19 (B) : boucle de l'agent et 7 outils, livrés en fin de sprint.

## Pas fait
- Rien côté A : T20, T21 et T22 sont terminés et fusionnés.
- Côté B : l'agent (T15) et les outils (T19) ont été terminés en fin de sprint.

## Obstacles
- Le service enregistré avec pickle ne se rechargeait pas dans uvicorn (`module '__main__' has no attribute 'PredictionService'`) : le script importe désormais la classe depuis son module avant d'enregistrer.
- Connexions SQLite laissées ouvertes (ResourceWarning dans les tests) : chaque accès passe par un gestionnaire de contexte qui valide puis ferme.
- Couverture de tests à 69 % après T20, sous le seuil de la CI (70 %) : deux tests ajoutés sur la correction du croisement.
- Une ancienne instance de l'API occupait encore le port 8000 (`Errno 10048`) : tous les terminaux fermés puis l'API relancée.
- La PR de l'ACI (#59) avait été ouverte vers la branche de T16 au lieu de `main` : le code de l'ACI n'est arrivé dans `main` qu'avec une nouvelle PR (#64), le 20 décembre.

## Décisions
- SQLite avec le module standard `sqlite3` : une seule table par type d'objet, suffisant pour la démonstration et le rejeu.
- Les explications SHAP sont calculées en log puis réparties en minutes au prorata, pour que la somme des facteurs corresponde à l'écart de la médiane.
- Arrêts, chauffeur et âge du véhicule restent hors du modèle (décision du sprint 2) : les explications parlent de distance, d'arrêts, de trafic, de mode et de ligne.
- `predictions.csv` est produit par LightGBM + CQR, le couple retenu au sprint 2.
- γ = 0,001 pour l'ACI : meilleur Winkler parmi les valeurs qui gardent la pire couverture sur 7 jours au-dessus de 0,88.
- Toute PR part de `main`, même quand les branches s'empilent.
