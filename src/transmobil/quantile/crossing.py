"""Détection et correction du croisement des quantiles (EF1.5, tâche T13).

Un « croisement », c'est un trajet pour lequel un quantile plus haut est prédit plus
petit qu'un quantile plus bas (ex. q50 = 32 min mais q75 = 30 min). C'est absurde :
il ne peut pas y avoir 75 % des trajets sous 30 min et seulement 50 % sous 32 min.
Ça arrive parce que T10 et T11 entraînent un modèle séparé par quantile.

Correction : on trie les 7 valeurs de chaque trajet. Sur une grille finie de niveaux,
c'est exactement le réarrangement de Chernozhukov, Fernández-Val et Galichon (2010),
qui ne peut que rapprocher les quantiles prédits des vrais (la pinball ne peut pas
augmenter en moyenne). Les trajets sans croisement ne changent pas.

Le script compare aussi les quantiles 5 %, 50 % et 95 % des trois modèles.

Utilisation (après avoir lancé les trois modèles) :
    python -m transmobil.quantile.crossing
-> corrige data/predictions/{quantreg,lgbm,qrf}_{calib,valid}.parquet (en place),
   ajoute crossing_rate_after aux fichiers *_scores.json,
   écrit data/predictions/quantile_comparison.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from transmobil.quantile.common import QUANTILE_COLUMNS, QUANTILES, crossing_rate, pinball_loss

PREDICTIONS_DIR = Path("data/predictions")
MODELS = ["quantreg", "lgbm", "qrf"]


def crossing_pairs(preds: pd.DataFrame) -> pd.Series:
    """Pour chaque paire de quantiles voisins, part des trajets où ils se croisent."""
    values = preds[QUANTILE_COLUMNS].to_numpy()
    rates = np.mean(np.diff(values, axis=1) < 0, axis=0)
    labels = [f"{a}>{b}" for a, b in zip(QUANTILE_COLUMNS[:-1], QUANTILE_COLUMNS[1:], strict=True)]
    return pd.Series(rates, index=labels)


def fix_crossing(preds: pd.DataFrame) -> pd.DataFrame:
    """Trie les 7 quantiles de chaque trajet (réarrangement). Les autres colonnes sont gardées."""
    fixed = preds.copy()
    fixed[QUANTILE_COLUMNS] = np.sort(preds[QUANTILE_COLUMNS].to_numpy(), axis=1)
    return fixed


def mean_pinball(y: np.ndarray, preds: pd.DataFrame) -> float:
    return float(
        np.mean(
            [
                pinball_loss(y, preds[col].to_numpy(), tau)
                for tau, col in zip(QUANTILES, QUANTILE_COLUMNS, strict=True)
            ]
        )
    )


def compare_models(valid_preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare les quantiles 5 %, 50 % et 95 % des modèles sur la validation."""
    rows = []
    for name, preds in valid_preds.items():
        y = preds["duration_min"].to_numpy(dtype=float)
        for tau, col in [(0.05, "q05"), (0.50, "q50"), (0.95, "q95")]:
            rows.append(
                {
                    "modele": name,
                    "quantile": col,
                    "pinball": round(pinball_loss(y, preds[col].to_numpy(), tau), 4),
                    "part_sous_q": round(float(np.mean(y <= preds[col].to_numpy())), 4),
                    "valeur_moyenne_min": round(float(preds[col].mean()), 2),
                }
            )
        inside = (y >= preds["q05"]) & (y <= preds["q95"])
        rows.append(
            {
                "modele": name,
                "quantile": "q05-q95",
                "pinball": None,
                "part_sous_q": round(float(np.mean(inside)), 4),  # couverture de l'intervalle à 90 %
                "valeur_moyenne_min": round(float((preds["q95"] - preds["q05"]).mean()), 2),  # largeur
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    valid_preds: dict[str, pd.DataFrame] = {}
    for model in MODELS:
        if not (PREDICTIONS_DIR / f"{model}_valid.parquet").exists():
            print(
                f"{model} : pas de prédictions, modèle ignoré "
                f"(lancez d'abord python -m transmobil.quantile.{model})"
            )
            continue
        for split in ("calib", "valid"):
            path = PREDICTIONS_DIR / f"{model}_{split}.parquet"
            preds = pd.read_parquet(path)
            before = crossing_rate(preds)
            fixed = fix_crossing(preds)
            after = crossing_rate(fixed)
            fixed.to_parquet(path, index=False)

            if split == "valid":
                y = preds["duration_min"].to_numpy(dtype=float)
                print(f"\n{model} (septembre) : croisement {before:.2%} -> {after:.2%}")
                print(f"  pinball moyenne : {mean_pinball(y, preds):.4f} -> {mean_pinball(y, fixed):.4f}")
                if before > 0:
                    print(
                        "  paires qui se croisaient :",
                        crossing_pairs(preds)[lambda s: s > 0].round(4).to_dict(),
                    )
                scores_path = PREDICTIONS_DIR / f"{model}_scores.json"
                scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
                scores.update(
                    {
                        "crossing_rate_before": round(before, 4),
                        "crossing_rate_after": round(after, 4),
                        "pinball_mean_after_fix": round(mean_pinball(y, fixed), 4),
                    }
                )
                scores_path.write_text(json.dumps(scores, indent=2))
                valid_preds[model] = fixed

    if valid_preds:
        table = compare_models(valid_preds)
        print("\nComparaison des quantiles 5 %, 50 %, 95 % (septembre) :")
        print(table.to_string(index=False))
        (PREDICTIONS_DIR / "quantile_comparison.json").write_text(
            table.to_json(orient="records", force_ascii=False, indent=2)
        )


if __name__ == "__main__":
    main()
