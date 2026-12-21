"""Expérience des 100 tirages et comparaison avec MAPIE (EF2.5, EF2.6, tâche T18).

1. 100 tirages : on mélange les trajets d'août et de septembre (prédictions LightGBM
   déjà faites, modèle fixe), on en prend `N_CAL` pour calibrer la CQR et le reste pour
   mesurer la couverture. Si les trajets sont échangeables, la couverture d'un tirage
   suit une loi Beta(n + 1 - l, l) avec l = floor((n + 1) * alpha) (Vovk 2012 ;
   Angelopoulos & Bates 2021, section 3.2). On compare l'histogramme à cette densité.
2. MAPIE : même CQR (calibrée sur août, évaluée sur septembre) avec
   mapie.regression.ConformalizedQuantileRegressor ; l'écart de couverture doit rester
   sous 0,5 point.

Utilisation :
    python -m transmobil.conformal.experiment
-> ajoute la clé "experiment_100_draws" dans metrics.json et écrit
   docs/figures/t18_couverture_100_tirages.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin

from transmobil.conformal.split_cqr import CQR
from transmobil.metrics.intervals import coverage

PREDICTIONS_DIR = Path("data/predictions")
FIGURE_PATH = Path("docs/figures/t18_couverture_100_tirages.png")
METRICS_PATH = Path("metrics.json")
ALPHA = 0.10
N_DRAWS = 100
N_CAL = 1000  # assez petit pour que la dispersion de la couverture se voie
SEED = 42


def beta_params(n: int, alpha: float) -> tuple[int, int]:
    """Paramètres (a, b) de la loi de la couverture conditionnelle à la calibration."""
    l = math.floor((n + 1) * alpha)  # noqa: E741 - notation de l'article
    return n + 1 - l, l


def draw_coverages(
    y: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    n_cal: int = N_CAL,
    n_draws: int = N_DRAWS,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> NDArray[np.float64]:
    """Couverture de la CQR sur le reste des données, pour `n_draws` calibrations tirées au hasard."""
    rng = np.random.default_rng(seed)
    results = np.empty(n_draws)
    for d in range(n_draws):
        perm = rng.permutation(len(y))
        cal, test = perm[:n_cal], perm[n_cal:]
        cqr = CQR(alpha).fit(y[cal], lower[cal], upper[cal])
        lo, hi = cqr.predict(lower[test], upper[test])
        results[d] = coverage(y[test], lo, hi)
    return results


class FixedColumn(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """« Modèle » déjà entraîné qui renvoie une colonne de X : sert à donner à MAPIE
    les quantiles prédits par LightGBM sans réentraîner (prefit=True)."""

    def __init__(self, column: int = 0) -> None:
        self.column = column

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64] | None = None) -> FixedColumn:
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(X, dtype=float)[:, self.column]


def mapie_cqr(
    calib: pd.DataFrame, valid: pd.DataFrame, alpha: float = ALPHA
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Intervalles CQR calculés par MAPIE à partir des colonnes q05, q95, q50."""
    from mapie.regression import ConformalizedQuantileRegressor

    columns = ["q05", "q95", "q50"]  # ordre attendu par MAPIE : bas, haut, médiane
    x_cal = calib[columns].to_numpy(dtype=float)
    x_val = valid[columns].to_numpy(dtype=float)
    estimators = [FixedColumn(i).fit(x_cal) for i in range(3)]
    mapie = ConformalizedQuantileRegressor(estimators, confidence_level=1 - alpha, prefit=True)
    mapie.conformalize(x_cal, calib["duration_min"].to_numpy(dtype=float))
    # symmetric_correction=True : une seule correction Q pour les deux bornes, comme Romano
    # et notre CQR (par défaut MAPIE corrige chaque borne séparément, au niveau alpha / 2).
    _, intervals = mapie.predict_interval(x_val, symmetric_correction=True)
    return intervals[:, 0, 0], intervals[:, 1, 0]


def plot(coverages: NDArray[np.float64], a: int, b: int, path: Path = FIGURE_PATH) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(coverages, bins=20, density=True, alpha=0.6, label=f"{len(coverages)} tirages (CQR)")
    grid = np.linspace(np.min(coverages) - 0.02, np.max(coverages) + 0.02, 300)
    ax.plot(grid, stats.beta.pdf(grid, a, b), lw=2, label=f"Beta({a}, {b}) théorique")
    ax.axvline(1 - ALPHA, color="k", ls="--", lw=1, label=f"niveau visé {1 - ALPHA:.0%}")
    ax.set_xlabel("couverture sur les trajets de test")
    ax.set_ylabel("densité")
    ax.set_title(f"Couverture de la CQR sur {len(coverages)} calibrations de {N_CAL} trajets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(
    calib: pd.DataFrame, valid: pd.DataFrame, n_draws: int = N_DRAWS, figure: Path = FIGURE_PATH
) -> dict[str, Any]:
    pool = pd.concat([calib, valid], ignore_index=True)
    coverages = draw_coverages(
        pool["duration_min"].to_numpy(dtype=float),
        pool["q05"].to_numpy(dtype=float),
        pool["q95"].to_numpy(dtype=float),
        n_draws=n_draws,
    )
    a, b = beta_params(N_CAL, ALPHA)
    ks = stats.kstest(coverages, stats.beta(a, b).cdf)

    y = valid["duration_min"].to_numpy(dtype=float)
    ours = CQR(ALPHA).fit(calib["duration_min"], calib["q05"], calib["q95"])
    lo, hi = ours.predict(valid["q05"], valid["q95"])
    m_lo, m_hi = mapie_cqr(calib, valid)
    cov_ours, cov_mapie = coverage(y, lo, hi), coverage(y, m_lo, m_hi)

    plot(coverages, a, b, figure)
    return {
        "draws": {
            "n_draws": n_draws,
            "n_cal": N_CAL,
            "mean_coverage": round(float(coverages.mean()), 4),
            "std_coverage": round(float(coverages.std(ddof=1)), 4),
            "min_coverage": round(float(np.min(coverages)), 4),
            "max_coverage": round(float(np.max(coverages)), 4),
            "beta_a": a,
            "beta_b": b,
            "beta_mean": round(a / (a + b), 4),
            "beta_std": round(float(stats.beta(a, b).std()), 4),
            "ks_pvalue": round(float(ks.pvalue), 4),
            "figure": figure.as_posix(),
        },
        "mapie": {
            "coverage_ours": round(cov_ours, 4),
            "coverage_mapie": round(cov_mapie, 4),
            "gap_points": round(abs(cov_ours - cov_mapie) * 100, 3),
            "max_bound_diff_min": round(float(np.max(np.abs(np.concatenate([lo - m_lo, hi - m_hi])))), 4),
        },
    }


def main() -> None:
    calib = pd.read_parquet(PREDICTIONS_DIR / "lgbm_calib.parquet")
    valid = pd.read_parquet(PREDICTIONS_DIR / "lgbm_valid.parquet")
    result = run(calib, valid)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics["experiment_100_draws"] = result
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
