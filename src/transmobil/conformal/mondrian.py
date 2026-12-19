"""CQR Mondrian (EF2.3, tâche T16) : une correction Q par segment.

La CQR simple garantit 90 % en moyenne, mais pas dans chaque situation (ex. minibus
sous la pluie à 18 h). Mondrian calibre séparément chaque segment mode × heure de
pointe × météo : la garantie devient P(y dans l'intervalle | segment) >= 1 - alpha.

Segments trop petits (< 200 points de calibration) : on remonte la hiérarchie
    mode × pointe × météo  ->  mode × pointe × pluie (oui/non)  ->  mode × pointe  ->  mode  ->  global
et on prend le premier niveau dont la cellule a assez de points. Sur nos données, les
segments « forte pluie » (51 à 165 points) sont ainsi regroupés avec la pluie légère.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from transmobil.conformal.split_cqr import CQR, conformal_quantile

MIN_SIZE = 200
# Du plus grossier au plus fin : les niveaux de regroupement sont les préfixes de cette liste.
HIERARCHY = ["mode", "is_peak", "rain", "weather"]


def segment_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Colonnes de segmentation, avec `rain` = 1 sous pluie légère ou forte."""
    return pd.DataFrame(
        {
            "mode": df["mode"].astype(str).to_numpy(),
            "is_peak": df["is_peak"].astype(int).to_numpy(),
            "rain": (df["weather"].astype(str) != "sec").astype(int).to_numpy(),
            "weather": df["weather"].astype(str).to_numpy(),
        }
    )


def segment_labels(segments: pd.DataFrame) -> pd.Series:
    """Libellé lisible du segment le plus fin, ex. « bus|pointe|sec »."""
    peak = np.where(segments["is_peak"] == 1, "pointe", "creuse")
    return segments["mode"] + "|" + peak + "|" + segments["weather"]


def _keys(segments: pd.DataFrame, depth: int) -> pd.Series:
    if depth == 0:
        return pd.Series("global", index=segments.index)
    cols = HIERARCHY[:depth]
    return segments[cols].astype(str).agg("|".join, axis=1)


class MondrianCQR:
    """CQR calibrée par segment, avec regroupement des segments de moins de `min_size` points."""

    def __init__(self, alpha: float = 0.10, min_size: int = MIN_SIZE) -> None:
        self.alpha = alpha
        self.min_size = min_size

    def fit(
        self, y_cal: ArrayLike, lower_cal: ArrayLike, upper_cal: ArrayLike, segments: pd.DataFrame
    ) -> MondrianCQR:
        scores = pd.Series(CQR.scores(y_cal, lower_cal, upper_cal), index=segments.index)
        # q_hat_[depth][clé de cellule] pour toutes les cellules assez grandes, à chaque niveau
        self.q_hat_: dict[int, dict[str, float]] = {}
        for depth in range(len(HIERARCHY) + 1):
            groups = scores.groupby(_keys(segments, depth))
            self.q_hat_[depth] = {
                key: conformal_quantile(s, self.alpha)
                for key, s in groups
                if len(s) >= self.min_size or depth == 0
            }
        return self

    def q_hat_for(self, segments: pd.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Q et niveau utilisé pour chaque ligne : la cellule la plus fine assez grande."""
        q = np.full(len(segments), np.nan)
        depth_used = np.full(len(segments), -1)
        for depth in range(len(HIERARCHY), -1, -1):
            todo = np.isnan(q)
            if not todo.any():
                break
            found = _keys(segments, depth).map(self.q_hat_[depth]).to_numpy(dtype=float)
            take = todo & ~np.isnan(found)
            q[take] = found[take]
            depth_used[take] = depth
        return q, depth_used

    def predict(
        self, lower: ArrayLike, upper: ArrayLike, segments: pd.DataFrame
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        q, _ = self.q_hat_for(segments)
        return np.asarray(lower, dtype=float) - q, np.asarray(upper, dtype=float) + q
