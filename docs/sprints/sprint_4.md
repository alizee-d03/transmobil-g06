# Revue de sprint 4 — Docker, rejeu, tableau de bord et rapport (19–23 décembre 2026)

**Binôme G06** : Noumbé Khary Samb Thiam (A), Alizée Deconinck (B)

## Fait
- T24 (A, PR #67, correctif `fix/T24-docker`) : `docker compose up` démarre l'API et le tableau de bord, sans GPU. Au premier démarrage, l'API prépare le modèle (découpage, LightGBM avec les paramètres Optuna enregistrés, correction du croisement, service). Script de rejeu (`api/replay.py`) : chaque jour de septembre, des trajets sont prédits via POST /predict puis leur durée réelle est renvoyée via POST /feedback. Historique jour par jour dans `data/replay/replay.csv`.
- Rejeu de septembre sans ACI (semaine du 24 au 30 septembre 2025) : couverture glissante globale 81,4 %, BRT 82,1 %, bus 78,0 %, minibus 91,7 % ; l'alerte sous 85 % se déclenche.
- ACI branchée dans l'API (B, PR #71) : `/feedback` met à jour α_t (γ = 0,001). Sur le même rejeu, la couverture glissante remonte de 0,81 à 0,89 en deux semaines ; le BRT reste sous 85 % (l'ACI corrige le niveau global, pas un segment).
- T25 (A + B, PR #68) : tableau de bord Streamlit unique (`dashboard/streamlit_app.py`), trois onglets.
  - Trajet (A) : arrêts par leur nom, liste d'arrivée filtrée sur les arrêts reliés directement, jour limité à 2025 et heures de service (5h–23h), intervalle visualisé et « garanti à 90 % », avertissement si le mode du trajet est sous 85 % de couverture, plan de la ligne arrêt par arrêt, explication SHAP en mots simples avec un résumé.
  - Couverture (A) : semaine affichée, couverture glissante sur 7 jours par mode ou par météo, alerte sous 85 % en phrase simple, historique du rejeu avec les repères 90 % et 85 %.
  - Assistant trajets (B) : dialogue avec l'agent, exemples de questions, détail des outils appelés sous chaque réponse.
  - Style commun : thème émeraude, fond clair (`.streamlit/config.toml`, `dashboard/ui.py`).
- T26 (A + B) : chaque PR relue et fusionnée par l'autre membre. Côté A, relecture et fusion de T18 (PR #65) après résolution d'un conflit dans le `Makefile` (cibles `experiment` et `dashboard` gardées toutes les deux).
- T23 (B, PR #70) : 40 scénarios annotés dont 10 pièges. gpt-oss-120b (Groq, API) : bon outil 100 %, arguments 100 %, succès 100 %, pièges 10/10. qwen2.5:3b (Ollama, local) : bon outil 98 %, arguments 55 %, succès 42 %, pièges 4/10. Deux chiffres hallucinés pour chaque modèle (dont un « 95 % » au lieu de 90 % chez gpt-oss-120b).
- Correctif de l'onglet Couverture (B, PR #69) : message clair quand un segment n'a aucun trajet sur 7 jours (pas de forte pluie du 24 au 30 septembre), au lieu de « Lancez le script de rejeu ».
- T27 (A + B, PR #72) : rapport technique de 26 pages (`docs/rapport.pdf`).
- T28 (A + B) : script de la vidéo de 5 minutes et questions croisées pour l'oral (`docs/soutenance/script_video.md`).

## Pas fait
- T28 : enregistrement de la vidéo et répétition de la soutenance.
- Tag `v1.0` sur `main`, à poser une fois toutes les PR fusionnées.

## Obstacles
- Deux tableaux de bord avaient été développés en parallèle (celui de A avec Trajet et Couverture, celui de B avec le chat) : réunis en un seul, avec les onglets de A et la page de chat de B sans modification.
- La PR T24 a été fusionnée avant sa mise à jour : Docker lançait l'ancien tableau de bord et n'installait pas les bibliothèques de l'agent (`httpx`). Corrigé par la branche `fix/T24-docker`.
- Premier rejeu à environ 80 % de couverture : la CQR de l'API était calibrée avec le trafic réel, alors que l'API utilise un trafic habituel (moyenne ligne × heure). Recalibrée dans les conditions de l'API, la couverture de septembre passe de 87,2 % à 89,8 % hors ligne. L'écart restant du rejeu vient surtout du choix de la ligne la plus rapide et de la variabilité sur 7 jours.
- Streamlit garde en mémoire les modules déjà importés : après une modification de `client.py`, il faut redémarrer Streamlit.
- L'agent avec le modèle local `qwen2.5:3b` (Ollama) met environ une minute par réponse sur un ordinateur sans GPU.
- Quota gratuit de Groq : évaluation de l'agent très lente ; une évaluation arrêtée faute de mémoire au scénario 31.
- Clé Mistral refusée (compte sans formule active, HTTP 402) : passage à Groq, clé gratuite sans carte bancaire, avec le modèle `openai/gpt-oss-120b`.
- Assistant en erreur 503 (« fournisseur LLM inconnu : groq ») : la branche du tableau de bord n'avait pas encore le code de T23 ; T23 fusionnée dans la branche T25.
- Le garde-fou des chiffres inventés ne comparait la réponse qu'à la question : une bonne réponse (« Parcelles U17 ou Parcelles U26 ? », « aucune ligne entre S024 et S055 ») était refusée jusqu'à la réponse de secours. Il accepte maintenant les nombres venus des outils : 5 scénarios (arrêt ambigu, trajet sans ligne) passent d'échec à réussite.

## Décisions
- Le tableau de bord affiche seulement le niveau 90 %, la promesse de TransMobil ; le niveau reste un paramètre de l'API, utilisé par l'agent.
- Pas de trajets avec correspondance : seuls les arrêts reliés directement sont proposés, et l'API refuse un trajet sans ligne commune plutôt que d'inventer une durée.
- Rejeu sur septembre : c'est le dernier mois dont on connaît les vraies durées (`test_cache.csv` ne les contient pas). Le dernier jour rejoué sert de « jour courant » pour la fenêtre glissante.
- Messages d'erreur et alertes écrits pour l'usager, sans codes techniques.
- Démonstration avec le modèle API (Groq), rapide ; le modèle local sert à la comparaison.
- Groq comme fournisseur API : gratuit et sans abonnement ; le client attend la recharge du quota (en-tête Retry-After) au lieu d'échouer.
- À trancher : la date du « jour courant » (l'onglet Trajet propose des dates de 2025, l'agent refuse les dates passées).
- Rendu repoussé au mercredi 23 décembre.
