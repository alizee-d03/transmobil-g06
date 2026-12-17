"""Split conformal et CQR maison (EF2.1, EF2.2, tâche T14).

Les deux méthodes suivent le même schéma (voir docs/fiches/fiche_lecture_CQR.md) :
1. calculer un score d'erreur E_i sur chaque trajet de calibration (août) ;
2. prendre Q, le quantile d'ordre ceil((n + 1)(1 - alpha)) / n des scores ;
3. élargir (ou rétrécir si Q < 0) chaque intervalle de Q.

- Split conformal : E = |y - q50|, intervalle [q50 - Q ; q50 + Q] (largeur constante).
- CQR (Romano et al., 2019) : E = max(q05 - y, y - q95), intervalle [q05 - Q ; q95 + Q].

Garantie : si les trajets sont échangeables, P(y dans l'intervalle) >= 1 - alpha.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


def conformal_quantile(scores: ArrayLike, alpha: float) -> float:
    """Q = k-ième plus petit score, avec k = ceil((n + 1)(1 - alpha)).

    Le « + 1 » compte le futur trajet : c'est lui qui donne la garantie en échantillon fini.
    Si k > n (trop peu de points pour ce alpha), Q = +inf : intervalle infini.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha doit être strictement entre 0 et 1")
    s = np.sort(np.asarray(scores, dtype=float))
    if s.size == 0:
        raise ValueError("aucun score de calibration")
    k = math.ceil((s.size + 1) * (1 - alpha))
    return math.inf if k > s.size else float(s[k - 1])


class SplitConformal:
    """Intervalle de largeur constante autour de la médiane prédite (référence EF2.1)."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha

    def fit(self, y_cal: ArrayLike, q50_cal: ArrayLike) -> SplitConformal:
        scores = np.abs(np.asarray(y_cal, dtype=float) - np.asarray(q50_cal, dtype=float))
        self.q_hat_ = conformal_quantile(scores, self.alpha)
        return self

    def predict(self, q50: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        center = np.asarray(q50, dtype=float)
        return center - self.q_hat_, center + self.q_hat_


class CQR:
    """Conformalized Quantile Regression sur une paire de quantiles (q05, q95)."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha

    @staticmethod
    def scores(y: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> NDArray[np.float64]:
        """E > 0 : y est sorti de l'intervalle (de E minutes) ; E <= 0 : y est dedans."""
        y_arr = np.asarray(y, dtype=float)
        scores: NDArray[np.float64] = np.maximum(
            np.asarray(lower, dtype=float) - y_arr, y_arr - np.asarray(upper, dtype=float)
        )
        return scores

    def fit(self, y_cal: ArrayLike, lower_cal: ArrayLike, upper_cal: ArrayLike) -> CQR:
        self.q_hat_ = conformal_quantile(self.scores(y_cal, lower_cal, upper_cal), self.alpha)
        return self

    def predict(self, lower: ArrayLike, upper: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return np.asarray(lower, dtype=float) - self.q_hat_, np.asarray(upper, dtype=float) + self.q_hat_
