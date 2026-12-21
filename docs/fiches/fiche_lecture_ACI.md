# Fiche de lecture — ACI (Adaptive Conformal Inference)

**Article** : Gibbs, Candès (2021), *Adaptive Conformal Inference Under Distribution Shift*, NeurIPS
**Rédigée par** : Alizée DECONINCK (étudiante B) — tâche T02

## 1. Le problème

La CQR garantit une fourchette juste **9 fois sur 10**, mais **seulement si le futur ressemble au passé**
(les trajets doivent être « échangeables »).

Or le réseau change : en octobre, une **nouvelle ligne BRT** rend 3 lignes de bus plus rapides
et plus irrégulières, et des événements (Magal, Tabaski, matchs) bouleversent le trafic.
La correction Q calculée sur août n'est alors plus la bonne.

**Chez nous** : sur septembre avec une dérive simulée, la CQR fixe ne couvre plus que **85,8 %**
des trajets, et seulement **82,1 %** sur la pire semaine.

## 2. L'idée de l'article

Au lieu de corriger la fourchette **une seule fois** (sur août), on la **réajuste en continu** :
après chaque trajet dont on connaît la vraie durée, on regarde si la fourchette était juste,
et on corrige le niveau de confiance pour la suite.

C'est comme un **thermostat** : trop d'erreurs → on élargit ; pas assez → on resserre.

## 3. La méthode

On part du niveau d'erreur visé **α = 0,10** (10 % de fourchettes fausses).
À chaque trajet *t*, on utilise un niveau **α_t** qui évolue :

`α_{t+1} = α_t + γ (α − err_t)`

- **err_t** = 1 si la vraie durée est **sortie** de la fourchette, 0 sinon ;
- **α_t** = le niveau d'erreur utilisé en ce moment (la fourchette est calculée par la CQR au niveau 1 − α_t) ;
- **γ** = la **vitesse de réaction** (petit = réagit lentement, grand = réagit vite).

Les deux cas :

- **Raté** (err = 1) : α_t **baisse** de γ × 0,9 → on vise plus de 90 % → fourchette **plus large**.
- **Réussi** (err = 0) : α_t **monte** de γ × 0,1 → fourchette **un peu plus étroite**.

Comme un raté pèse 9 fois plus qu'un succès, l'équilibre est atteint quand on rate exactement
**1 trajet sur 10**.

**Exemple** (α = 0,10, γ = 0,01) :
- la fourchette rate → α = 0,10 + 0,01 × (0,10 − 1) = **0,091** → on vise 90,9 % ;
- le trajet suivant est réussi → α = 0,091 + 0,01 × 0,10 = **0,092**.

## 4. Ce que ça garantit

Sur une longue période, la proportion de fourchettes fausses se rapproche de **α = 10 %**,
**même si les données changent**, et **sans aucune hypothèse** sur la façon dont elles changent.
L'écart diminue avec le nombre de trajets observés.

Différence avec la CQR :
- **CQR** : 90 % garantis **si rien ne change** ;
- **ACI** : 90 % **en moyenne dans le temps**, même si tout change.

## 5. Les limites

- **Le choix de γ** : trop petit, l'ACI réagit trop lentement ; trop grand, la fourchette « tremble »
  et s'élargit. Chez nous, γ = 0,05 donne des fourchettes de **42,8 min** contre **30,1 min** pour γ = 0,001.
- **Il faut connaître la vraie durée** après chaque trajet, sinon on ne sait pas si on a raté
  → dans le projet, c'est le rôle de la route `/feedback`.
- **C'est une moyenne dans le temps** : une mauvaise journée reste possible juste après un changement.
- Si α_t devient négatif, la fourchette théorique devient infinie → dans notre code, la correction
  est bornée par les erreurs observées en calibration.
- **Limite de notre évaluation** : les vraies durées d'octobre à décembre sont cachées, donc nous avons
  **simulé la dérive** sur septembre (à partir du 15 septembre, lignes L04, L07, L11 20 % plus rapides
  et plus variables).

## 6. Dans notre projet

- **Moi (B)** : j'ai codé l'ACI (`conformal/aci.py`) par-dessus la CQR, testé 5 valeurs de γ
  (0 ; 0,001 ; 0,005 ; 0,01 ; 0,05) et retenu **γ = 0,001** : c'est le meilleur score de Winkler
  parmi celles qui gardent au moins 88 % sur chaque semaine. Sur la dérive simulée, la couverture
  remonte à **89,8 %** (pire semaine : **88,8 %**) au lieu de 85,8 % sans ACI.
- **Noumbé (A)** : son API met à jour α_t à chaque `/feedback`, et son script de rejeu (T24)
  montrera dans la vidéo l'ACI qui rattrape la dérive.
- Avec γ = 0, l'ACI redonne exactement la CQR fixe : les deux méthodes sont cohérentes.