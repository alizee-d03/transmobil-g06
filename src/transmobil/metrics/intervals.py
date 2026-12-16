"""Métriques d'intervalles de prédiction : couverture, largeur, Winkler, pinball (T09).

La perte pinball est celle de `transmobil.quantile.common` (T10), réexportée ici
pour avoir toutes les métriques au même endroit.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from transmobil.quantile.common import pinball_loss

__all__ = ["coverage", "coverage_by_segment", "mean_width", "pinball_loss", "winkler_score"]


def _as_arrays(*arrays: ArrayLike) -> list[NDArray[np.float64]]:
    """Convertit en tableaux de float et vérifie qu'ils sont non vides et de même taille."""
    out = [np.asarray(a, dtype=float) for a in arrays]
    if any(a.shape != out[0].shape for a in out):
        raise ValueError("les tableaux doivent avoir la même taille")
    if out[0].size == 0:
        raise ValueError("les tableaux ne doivent pas être vides")
    return out


def coverage(y: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Proportion des y qui tombent dans [lower, upper], bornes incluses."""
    y_arr, lo, hi = _as_arrays(y, lower, upper)
    return float(np.mean((lo <= y_arr) & (y_arr <= hi)))


def mean_width(lower: ArrayLike, upper: ArrayLike) -> float:
    """Largeur moyenne des intervalles [lower, upper]."""
    lo, hi = _as_arrays(lower, upper)
    return float(np.mean(hi - lo))


def winkler_score(y: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float) -> float:
    """Score de Winkler moyen (plus petit = meilleur).

    W = (u - l) + (2 / alpha) * (l - y)  si y < l
                + (2 / alpha) * (y - u)  si y > u
    La largeur est pénalisée par la distance à la borne quand y sort de l'intervalle.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha doit être strictement entre 0 et 1")
    y_arr, lo, hi = _as_arrays(y, lower, upper)
    penalty = (2 / alpha) * (np.maximum(lo - y_arr, 0) + np.maximum(y_arr - hi, 0))
    return float(np.mean(hi - lo + penalty))


def coverage_by_segment(
    y: ArrayLike, lower: ArrayLike, upper: ArrayLike, segments: ArrayLike
) -> dict[str, float]:
    """Couverture calculée séparément pour chaque segment (mode, tranche horaire, météo...)."""
    y_arr, lo, hi = _as_arrays(y, lower, upper)
    seg = np.asarray(segments).astype(str)
    if seg.shape != y_arr.shape:
        raise ValueError("segments doit avoir la même taille que y")
    inside = (lo <= y_arr) & (y_arr <= hi)
    return {str(s): float(np.mean(inside[seg == s])) for s in np.unique(seg)}
