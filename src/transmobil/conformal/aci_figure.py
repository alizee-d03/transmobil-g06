"""Figure du rapport (section 4.6) : couverture glissante sur 7 jours, CQR fixe contre ACI.

Deux panneaux : septembre tel quel, puis la dérive simulée de T17 (lignes L04, L07, L11
20 % plus rapides et plus variables à partir du 15 septembre). Mêmes données et même
gamma que `make calibrate` (LightGBM, calibration sur août, gamma retenu dans metrics.json).

Utilisation (après make calibrate) :
    python -m transmobil.conformal.aci_figure
-> docs/figures/t17_aci_couverture_glissante.png
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from transmobil.conformal.aci import ACI, DRIFT, TARGET_ROLLING, rolling_coverage, simulate_drift

PROCESSED_DIR = Path("data/processed")
PREDICTIONS_DIR = Path("data/predictions")
FIGURE_PATH = Path("docs/figures/t17_aci_couverture_glissante.png")
METRICS_PATH = Path("metrics.json")
ALPHA = 0.10


def rolling_curves(calib: pd.DataFrame, stream: pd.DataFrame, gammas: list[float]) -> dict[float, pd.Series]:
    """Couverture glissante 7 jours pour chaque gamma (0 = CQR fixe), flux trié par départ."""
    stream = stream.sort_values("departure_ts", kind="stable")
    y = stream["duration_min"].to_numpy(dtype=float)
    curves = {}
    for gamma in gammas:
        aci = ACI(ALPHA, gamma).fit(calib["duration_min"], calib["q05"], calib["q95"])
        lo, hi, _ = aci.run(y, stream["q05"], stream["q95"])
        covered = (np.maximum(lo, 0) <= y) & (y <= hi)
        curves[gamma] = rolling_coverage(stream["departure_ts"], covered)
    return curves


def plot(
    panels: dict[str, dict[float, pd.Series]], drift_start: pd.Timestamp, path: Path = FIGURE_PATH
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 4), sharey=True)
    for ax, (title, curves) in zip(np.atleast_1d(axes), panels.items(), strict=True):
        for gamma, curve in curves.items():
            label = "CQR fixe (γ = 0)" if gamma == 0 else f"ACI (γ = {gamma:g})"
            ax.plot(curve.index, curve.to_numpy(), lw=1.5, label=label)
        ax.axhline(1 - ALPHA, color="k", ls="--", lw=1, label=f"niveau visé {1 - ALPHA:.0%}")
        ax.axhline(TARGET_ROLLING, color="tab:red", ls=":", lw=1, label=f"seuil {TARGET_ROLLING:.2f}")
        ax.axvline(drift_start, color="grey", lw=1)
        ax.set_title(title)
        ax.set_xlabel("date (fenêtre glissante de 7 jours)")
        ax.tick_params(axis="x", rotation=30)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("couverture glissante sur 7 jours")
    first.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(figure: Path = FIGURE_PATH) -> None:
    calib = pd.read_parquet(PREDICTIONS_DIR / "lgbm_calib.parquet")
    stream = pd.read_parquet(PREDICTIONS_DIR / "lgbm_valid.parquet").merge(
        pd.read_parquet(PROCESSED_DIR / "valid.parquet", columns=["trip_id", "departure_ts", "line_id"]),
        on="trip_id",
    )
    gamma = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["intervals"]["aci"]["gamma"]
    gammas = [0.0, float(gamma)]
    panels = {
        "Septembre (sans dérive)": rolling_curves(calib, stream, gammas),
        "Dérive simulée (L04, L07, L11 dès le 15/09)": rolling_curves(calib, simulate_drift(stream), gammas),
    }
    start = pd.to_datetime(stream["departure_ts"]).min().normalize()
    plot(panels, start + pd.Timedelta(days=DRIFT["start_day"] - 1), figure)
    for title, curves in panels.items():
        print(title, {g: round(float(c.min()), 3) for g, c in curves.items()})
    print(f"-> {figure}")


if __name__ == "__main__":
    main()
