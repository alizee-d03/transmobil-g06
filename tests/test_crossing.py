"""Tests T13 : détection et correction du croisement des quantiles."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transmobil.quantile import crossing
from transmobil.quantile.common import QUANTILE_COLUMNS, crossing_rate, pinball_table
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


def test_pinball_table_sept_quantiles() -> None:
    preds = fix_crossing(make_preds())
    table = pinball_table(preds["duration_min"].to_numpy(), preds)
    assert list(table["quantile"]) == QUANTILE_COLUMNS
    assert (table["pinball"] >= 0).all()
    assert table["part_sous_q"].between(0, 1).all()


def test_main_corrige_les_fichiers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lance le script complet sur de faux fichiers de prédictions, dans un dossier temporaire."""
    monkeypatch.setattr(crossing, "PREDICTIONS_DIR", tmp_path)
    for split in ("calib", "valid"):
        make_preds(seed=3).to_parquet(tmp_path / f"lgbm_{split}.parquet", index=False)
    (tmp_path / "lgbm_scores.json").write_text(json.dumps({"pinball_mean": 1.0}))

    crossing.main()  # quantreg et qrf absents : ignorés sans erreur

    for split in ("calib", "valid"):
        assert crossing_rate(pd.read_parquet(tmp_path / f"lgbm_{split}.parquet")) == 0.0
    scores = json.loads((tmp_path / "lgbm_scores.json").read_text())
    assert scores["crossing_rate_before"] > 0
    assert scores["crossing_rate_after"] == 0.0
    assert scores["pinball_mean"] == 1.0  # les anciens scores sont conservés
    assert (tmp_path / "quantile_comparison.json").exists()
