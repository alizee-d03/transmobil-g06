"""Outils communs aux modèles quantiles (EF1.6) : niveaux, perte pinball, croisement."""

from __future__ import annotations

import numpy as np
import pandas as pd

# EF1.6 : les 7 quantiles imposés.
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
QUANTILE_COLUMNS = [f"q{round(q * 100):02d}" for q in QUANTILES]  # q05, q10, ..., q95


def pinball_loss(y: np.ndarray, q_hat: np.ndarray, tau: float) -> float:
    """Perte pinball moyenne au niveau tau (annexe A du cahier des charges).

    L = max(tau * (y - q), (tau - 1) * (y - q)) : sous-estimer coûte tau,
    surestimer coûte (1 - tau), par minute d'erreur.
    """
    diff = np.asarray(y, dtype=float) - np.asarray(q_hat, dtype=float)
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff)))


def pinball_table(y: np.ndarray, preds: pd.DataFrame) -> pd.DataFrame:
    """Pinball et couverture empirique (part de y <= q) pour chacun des 7 quantiles."""
    y = np.asarray(y, dtype=float)
    rows = []
    for tau, col in zip(QUANTILES, QUANTILE_COLUMNS, strict=True):
        q_hat = preds[col].to_numpy()
        rows.append(
            {
                "quantile": col,
                "tau": tau,
                "pinball": pinball_loss(y, q_hat, tau),
                "part_sous_q": float(np.mean(y <= q_hat)),
            }
        )
    return pd.DataFrame(rows)


def crossing_rate(preds: pd.DataFrame) -> float:
    """Part des trajets où au moins deux quantiles se croisent (ex. q50 > q75)."""
    values = preds[QUANTILE_COLUMNS].to_numpy()
    return float(np.mean(np.any(np.diff(values, axis=1) < 0, axis=1)))
