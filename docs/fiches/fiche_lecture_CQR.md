# Fiche de lecture — CQR (Conformalized Quantile Regression)

**Article** : Romano, Patterson, Candès (2019), NeurIPS
**Rédigée par** : Noumbé Khary Samb Thiam (étudiant A) — tâche T02

## 1. Le problème

On veut annoncer une **fourchette** (ex. « entre 28 et 52 min ») qui soit juste **9 fois sur 10**.

Deux méthodes existaient :

- **Régression quantile** : le modèle prédit un minimum (q05) et un maximum (q95).
  La fourchette s'adapte (large à 18 h, étroite la nuit), **mais rien ne garantit les 90 %**.
- **Prédiction conforme classique** : on prédit une moyenne, puis on ajoute ± une marge fixe.
  Les 90 % sont **garantis**, **mais la marge est la même partout** (trop large la nuit, trop étroite à 18 h).

## 2. L'idée de l'article

**Combiner les deux** : garder la fourchette adaptative de la régression quantile, et la
corriger pour obtenir la garantie des 90 %.

## 3. La méthode en 4 étapes

1. **Entraîner** un modèle qui prédit q05 et q95 (chez nous : mois 1 à 7).
2. **Tester** ce modèle sur des données qu'il n'a jamais vues (chez nous : mois 8).
3. **Mesurer de combien il se trompe** sur chaque trajet :
   `E = max(q05 − vraie durée, vraie durée − q95)`
   → E positif : la vraie durée est sortie de la fourchette. E négatif : elle est dedans.
4. **Corriger** : on prend la valeur **Q** en dessous de laquelle se trouvent 90 % des erreurs,
   puis on élargit chaque fourchette de Q des deux côtés :
   `fourchette finale = [q05 − Q ; q95 + Q]`

**Exemple** : le modèle prédit 20 – 40 min et Q = 4 min → on annonce **16 – 44 min**.
(Si le modèle était trop prudent, Q est négatif et la fourchette rétrécit.)

## 4. Ce que ça garantit

Si le futur ressemble au passé, la fourchette contient la vraie durée **au moins 90 % du temps**.
C'est prouvé mathématiquement, **quel que soit le modèle utilisé**.
Un bon modèle donne simplement des fourchettes plus étroites, donc plus utiles.

## 5. Les limites

- **90 % en moyenne seulement** : on peut avoir 95 % la nuit et 80 % sous la pluie à 18 h.
  → solution dans le projet : **CQR Mondrian** (une correction par situation).
- **Le futur doit ressembler au passé** : si le réseau change (nouvelle ligne BRT en octobre),
  la garantie ne tient plus. → solution dans le projet : **ACI** (correction qui s'ajuste en continu).
- Le mois d'août sert à corriger, donc il ne sert pas à entraîner le modèle.

## 6. Dans notre projet

- **Moi (A)** : je construis les modèles qui prédisent q05 et q95.
- **Alizée (B)** : elle applique la CQR sur le mois d'août pour garantir les 90 %.
- Nos données varient beaucoup selon l'heure (bouchons à 18 h) : c'est exactement le cas où la CQR
  est meilleure qu'une marge fixe.
