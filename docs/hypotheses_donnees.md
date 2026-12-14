# Hypothèses sur le processus générateur des données

**Rédigé par** : Noumbé Khary Samb Thiam (étudiant A) — tâche T03
**Relu par** : Alizée Deconinck (étudiant B)

Le jeu de données est **synthétique** : un simulateur a fabriqué chaque durée de trajet sur les
15 lignes de TransMobil SA (Dakar et sa banlieue). Ce document liste ce que nous **supposons** sur la
façon dont il a été fabriqué, à partir du dictionnaire de données (`data/raw/README.md`) et du cahier
des charges.
Chaque hypothèse sera **vérifiée en T06** (analyse exploratoire) : ✅ confirmée / ❌ rejetée.

## 1. La durée « de base » (conditions normales)

C'est la durée d'un trajet sans bouchon, sans pluie et sans événement.

| # | Hypothèse | Pourquoi on le pense | Vérification T06 |
|---|---|---|---|
| H1 | La durée augmente avec la **distance** (`distance_km`) et le **nombre d'arrêts** (`n_stops`). | Plus de route et plus d'arrêts = plus de temps. | Nuage de points durée / distance |
| H2 | Le **BRT** est le plus rapide, le **minibus** le plus lent. | Le BRT roule sur une voie réservée ; les minibus s'arrêtent souvent. | Minutes par km selon le mode |

## 2. Ce qui rallonge les trajets

| # | Hypothèse | Pourquoi on le pense | Vérification T06 |
|---|---|---|---|
| H3 | Les trajets sont plus longs aux **heures de pointe** (matin et soir). | **Embouteillages** des trajets domicile-travail. | Minutes par km selon l'heure |
| H4 | La **pluie** rallonge les trajets, la **forte pluie** encore plus. | Routes inondées, circulation ralentie. | Durée selon la météo |
| H5 | Les **événements** (marché le dimanche, match, fête religieuse) rallongent les trajets, mais **pas forcément tous de la même façon**. | Foule et routes encombrées autour des marchés, des stades et des lieux de fête. | Durée selon le type d'événement |
| H6 | Plus l'**indice de trafic** (`traffic_index`) est haut, plus le trajet est long. | C'est la mesure directe des **embouteillages** par les capteurs. | Durée / traffic_index |
| H7 | Un chauffeur **expérimenté** est un peu plus rapide ; un **vieux véhicule** est un peu plus lent. | Connaissance du trajet ; pannes et lenteur. | Effet faible attendu |

## 3. Ce qui rend les trajets imprévisibles (variance)

| # | Hypothèse | Pourquoi on le pense | Vérification T06 |
|---|---|---|---|
| H8 | L'**incertitude** n'est pas la même partout : elle explose aux heures de pointe, sous la pluie et les jours d'événement (**hétéroscédasticité**). | Indiqué dans le cahier des charges. | Écart-type par heure / météo |
| H9 | Les **minibus** sont 2 à 3 fois plus variables que le **BRT**. | Indiqué dans le cahier des charges. | Écart-type par mode |
| H10 | Environ **1 à 2 %** des trajets sont anormalement longs (×2 à ×4) : **pannes ou déviations**. La distribution a une **queue à droite** (pas une courbe en cloche). | Indiqué dans le cahier des charges et le README. | Histogramme, trajets extrêmes |
| H15 | Les trajets qui vont vers la **banlieue lointaine** (Rufisque, Bargny, Diamniadio, Sébikotane : arrêts S051–S055) sont plus longs et plus imprévisibles. | Ce sont les trajets les plus longs du réseau : plus de route, donc plus de risques de ralentissement. | Durée et écart-type selon l'arrêt d'arrivée |
| H16 | Le BRT est beaucoup plus régulier que le bus par temps sec, mais cet **avantage diminue sous forte pluie**. | La voie réservée protège des bouchons, mais pas des inondations. | Écart-type par mode × météo |

## 4. Valeurs manquantes

| # | Hypothèse | Pourquoi on le pense | Vérification T06 |
|---|---|---|---|
| H11 | `traffic_index` manque dans **5 à 10 %** des cas, et **surtout quand il pleut** (capteurs en panne). Ce n'est **pas** du hasard : on ne peut pas simplement remplacer par la moyenne. | README : « manquants non aléatoires ». | Taux de manquants selon la météo |

## 5. Le temps et les changements

| # | Hypothèse | Pourquoi on le pense | Vérification T06 |
|---|---|---|---|
| H12 | La pluie n'arrive presque que pendant l'**hivernage** (juillet à octobre). | Dictionnaire de données. | Météo par mois |
| H13 | Le service fonctionne de **5 h à 23 h** et `trip_id` augmente avec le temps. | Dictionnaire de données. | Heures min/max |
| H14 | À partir d'**octobre**, une **nouvelle ligne BRT** rend 3 lignes concurrentes ~20 % plus rapides mais plus variables. Ce changement n'est **pas visible** dans nos données (janvier à septembre). | Cahier des charges. | Non vérifiable avant le test → géré par l'ACI |

## 6. Pièges à éviter

- `arrival_ts` = heure de départ + durée : c'est **la réponse cachée**. Elle ne doit **jamais** servir
  à prédire (fuite de données). → test anti-fuite en T07.
- Le découpage doit être **par mois** (jamais au hasard), sinon le modèle « voit le futur ».

## 7. Conséquences pour nos modèles

- Il faut des modèles dont la **largeur de fourchette varie** selon la situation (H8, H9, H16) :
  c'est exactement ce que fait la régression quantile.
- Il faut ajouter des variables **heure de pointe**, **jour de la semaine** et **capteur en panne** (H3, H11).
- Le modèle doit supporter les valeurs extrêmes (H10) : une perte classique (moyenne des carrés)
  serait trop sensible aux pannes.
