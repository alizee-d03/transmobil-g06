"""ACI, Adaptive Conformal Inference (Gibbs et Candès, 2021) (EF2.4, tâche T17).

La CQR suppose que le futur ressemble à août. Avec la dérive d'octobre (nouvelle ligne
BRT), ce n'est plus vrai. L'ACI ajuste le niveau alpha_t trajet après trajet :

    err_t = 1 si y_t est hors de l'intervalle, 0 sinon
    alpha_{t+1} = alpha_t + gamma * (alpha - err_t)

Trop d'erreurs -> alpha_t baisse -> intervalles plus larges, et inversement. La garantie
devient une garantie de long terme, sans hypothèse d'échangeabilité :
    |moyenne des err_t - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T).
gamma règle le compromis réactivité / stabilité.

L'intervalle au niveau alpha_t est celui de la CQR : [q05 - Q(alpha_t) ; q95 + Q(alpha_t)],
avec Q(alpha_t) le quantile conforme des scores de calibration (août).

Le test caché n'a pas de durées réelles : on évalue sur septembre en flux, puis sur une
dérive simulée comme celle du cahier des charges (3 lignes de bus concurrentes du BRT
20 % plus rapides et plus variables à partir du 15 septembre).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from transmobil.conformal.split_cqr import CQR
from transmobil.metrics.intervals import winkler_score

GAMMAS = [0.0, 0.001, 0.005, 0.01, 0.05]  # 0 = CQR fixe (référence)
TARGET_ROLLING = 0.88  # critère T17 : couverture glissante sur 7 jours >= 0,88

# Dérive simulée : lignes de bus qui partagent le plus d'arrêts avec les BRT L01 et L02.
DRIFT_LINES = ["L04", "L07", "L11"]
DRIFT = {"start_day": 15, "factor": 0.8, "spread": 0.35}


class ACI:
    """CQR à niveau adaptatif, appliquée en flux dans l'ordre chronologique."""

    def __init__(self, alpha: float = 0.10, gamma: float = 0.005) -> None:
        self.alpha = alpha
        self.gamma = gamma

    def fit(self, y_cal: ArrayLike, lower_cal: ArrayLike, upper_cal: ArrayLike) -> ACI:
        self.scores_ = np.sort(CQR.scores(y_cal, lower_cal, upper_cal))
        return self

    def q_hat(self, alpha_t: float) -> float:
        """Q au niveau alpha_t : k-ième score, k = ceil((n + 1)(1 - alpha_t)), borné à [1, n].

        alpha_t <= 0 demanderait un intervalle infini : on le borne au plus grand score.
        """
        n = self.scores_.size
        k = math.ceil((n + 1) * (1 - alpha_t))
        return float(self.scores_[min(max(k, 1), n) - 1])

    def run(
        self, y: ArrayLike, lower: ArrayLike, upper: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Bornes et alpha_t pour chaque trajet du flux (supposé trié par heure de départ)."""
        y_arr = np.asarray(y, dtype=float)
        lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        out_lo, out_hi, alphas = np.empty_like(y_arr), np.empty_like(y_arr), np.empty_like(y_arr)
        alpha_t = self.alpha
        for t in range(y_arr.size):
            q = self.q_hat(alpha_t)
            out_lo[t], out_hi[t], alphas[t] = lo[t] - q, hi[t] + q, alpha_t
            err = float(not out_lo[t] <= y_arr[t] <= out_hi[t])
            alpha_t = alpha_t + self.gamma * (self.alpha - err)
        return out_lo, out_hi, alphas


def aci_updater(gamma: float, target_alpha: float = 0.10) -> Callable[[bool, float], float]:
    """Mise à jour d'alpha pour l'API (prise `alpha_updater` de create_app, route /feedback)."""

    def update(covered: bool, alpha: float) -> float:
        return alpha + gamma * (target_alpha - (0.0 if covered else 1.0))

    return update


def simulate_drift(stream: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Copie du flux où les lignes DRIFT_LINES deviennent 20 % plus rapides et plus variables."""
    rng = np.random.default_rng(seed)
    out = stream.copy()
    hit = out["line_id"].astype(str).isin(DRIFT_LINES) & (
        pd.to_datetime(out["departure_ts"]).dt.day >= DRIFT["start_day"]
    )
    spread = DRIFT["spread"]
    noise = rng.lognormal(-(spread**2) / 2, spread, int(hit.sum()))  # moyenne 1
    out.loc[hit, "duration_min"] = out.loc[hit, "duration_min"] * DRIFT["factor"] * noise
    return out


def rolling_coverage(departure: pd.Series, covered: ArrayLike, days: int = 7) -> pd.Series:
    """Couverture glissante sur `days` jours, à partir du moment où la fenêtre est pleine."""
    s = pd.Series(np.asarray(covered, dtype=float), index=pd.to_datetime(departure).to_numpy())
    roll = s.rolling(f"{days}D").mean()
    return roll[roll.index >= roll.index[0] + pd.Timedelta(days=days)]


def evaluate_gammas(
    calib: pd.DataFrame, stream: pd.DataFrame, alpha: float = 0.10, gammas: list[float] = GAMMAS
) -> dict[float, dict[str, Any]]:
    """Couverture, largeur et pire couverture glissante 7 jours pour chaque gamma."""
    stream = stream.sort_values("departure_ts", kind="stable")
    y = stream["duration_min"].to_numpy(dtype=float)
    res: dict[float, dict[str, Any]] = {}
    for gamma in gammas:
        aci = ACI(alpha, gamma).fit(calib["duration_min"], calib["q05"], calib["q95"])
        lo, hi, alphas = aci.run(y, stream["q05"], stream["q95"])
        lo = np.maximum(lo, 0)
        covered = (lo <= y) & (y <= hi)
        roll = rolling_coverage(stream["departure_ts"], covered)
        res[gamma] = {
            "coverage": round(float(covered.mean()), 4),
            "mean_width": round(float(np.mean(hi - lo)), 4),
            "winkler": round(winkler_score(y, lo, hi, alpha), 4),
            "rolling_7d_min_coverage": round(float(roll.min()), 4),
            "alpha_t_final": round(float(alphas[-1]), 4),
        }
    return res


def choose_gamma(results: dict[float, dict[str, Any]]) -> float:
    """Parmi les gamma > 0 qui tiennent la couverture glissante, celui de meilleur Winkler
    (compromis couverture / largeur) ; si aucun ne tient, celui de meilleure couverture glissante."""
    ok = [g for g, r in results.items() if r["rolling_7d_min_coverage"] >= TARGET_ROLLING and g > 0]
    if ok:
        return min(ok, key=lambda g: results[g]["winkler"])
    return max(results, key=lambda g: results[g]["rolling_7d_min_coverage"])
