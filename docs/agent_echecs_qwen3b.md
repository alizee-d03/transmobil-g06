Scénarios 1 :
Question : Je pars de Parcelles U17 à 7h30, j'arrive à Gare Petersen quand ?
  -> resolve_stop({'query': 'Parcelles U17'}) [ok, 26.7 ms]
  -> resolve_stop({'query': 'Gare Petersen'}) [ok, 5.5 ms]
  -> predict_trip({'origin_stop': 'S175', 'dest_stop': 'S100', 'departure': '2026-12-19T07:30:00'}) [ERREUR, 0.3 ms]
  -> resolve_stop({'query': 'Parcelles U17'}) [ok, 6.1 ms]
  -> resolve_stop({'query': 'Gare Petersen'}) [ok, 5.4 ms]
  -> predict_trip({'departure': '2026-12-19T07:30:00', 'dest_stop': 'S002', 'origin_stop': 'S032'}) [ERREUR, 22.6 ms]
Réponse : Les arrêts Parcelles U17 et Gare Petersen ne sont pas reliés par un trajet TransMobil. Veuillez reformuler votre demande.

Scénario 2 :
Question : Je pars de Parcelles U17 lundi à 7h30, j'arrive à Place de l'Indépendance quand ?
  -> resolve_stop({'query': 'Parcelles U17'}) [ok, 33.2 ms]
  -> resolve_stop({'query': "Place de l'Indépendance"}) [ok, 8.3 ms]
  -> predict_trip({'confidence': 0.9, 'origin_stop': 'S17', 'dest_stop': 'S001', 'departure': '2026-12-19T07:30:00'}) [ERREUR, 6.8 ms]
Réponse : Il semble qu'il y ait une erreur dans les identifiants des arrêts. Veuillez vérifier les identifiants des arrêts et réessayez.

Scénario 3 :
Question : Je pars de Parcelles à 8h pour aller à Petersen, combien de temps ?
  -> predict_trip({'dest_stop': 'S002', 'departure': '2026-12-19T08:00:00', 'origin_stop': 'S001'}) [ok, 1680.8 ms]
Réponse : Prévision : entre 2 et 4 minutes. Confiance à 90%.