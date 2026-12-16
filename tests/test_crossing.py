"""Tests T13 : détection et correction du croisement des quantiles."""

import numpy as np
import pandas as pd

from transmobil.quantile.common import QUANTILE_COLUMNS, crossing_rate
from transmobil.quantile.crossing import compare_models, crossing_pairs, fix_crossing, mean_pinball


def make_preds(n: int = 500, seed: int = 0, noise: float = 3.0) -> pd.DataFrame:
    """Prédictions factices : quantiles croissants + bruit qui crée des croisements."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(10, 40, n)[:, None] + np.array([-8, -6, -3, 0, 3, 6, 9])[None, :]
    values = base + rng.normal(0, noise, base.shape)
    preds = pd.DataFrame(values, columns=QUANTILE_COLUMNS)
    preds.insert(0, "trip_id", [f"T{i:06d}" for i in range(n)])
    preds.insert(1, "duration_min", rng.uniform(10, 40, n) + rng.normal(0, 5, n))
    return preds


def test_croisements_detectes() -> None:
    preds = make_preds()
    assert crossing_rate(preds) > 0.1
    assert crossing_pairs(preds).max() > 0


def test_taux_nul_apres_correction() -> None:
    fixed = fix_crossing(make_preds())
    assert crossing_rate(fixed) == 0.0  # critère de fin de T13


def test_lignes_sans_croisement_inchangees() -> None:
    preds = make_preds(noise=0.0)  # aucun croisement
    pd.testing.assert_frame_equal(fix_crossing(preds), preds)


def test_memes_valeurs_juste_reordonnees() -> None:
    preds = make_preds()
    fixed = fix_crossing(preds)
    np.testing.assert_allclose(
        np.sort(preds[QUANTILE_COLUMNS].to_numpy(), axis=1), fixed[QUANTILE_COLUMNS].to_numpy()
    )
    assert list(fixed["trip_id"]) == list(preds["trip_id"])  # autres colonnes intactes


def test_pinball_ne_se_degrade_pas() -> None:
    preds = make_preds()
    y = preds["duration_min"].to_numpy()
    assert mean_pinball(y, fix_crossing(preds)) <= mean_pinball(y, preds) + 1e-12


def test_comparaison_trois_modeles() -> None:
    table = compare_models({"a": fix_crossing(make_preds(seed=1)), "b": fix_crossing(make_preds(seed=2))})
    assert set(table["modele"]) == {"a", "b"}
    assert set(table["quantile"]) == {"q05", "q50", "q95", "q05-q95"}
