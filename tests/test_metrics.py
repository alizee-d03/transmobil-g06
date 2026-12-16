"""Tests du module de métriques (T09), sur des cas calculés à la main."""

import numpy as np
import pytest

from transmobil.metrics.intervals import (
    coverage,
    coverage_by_segment,
    mean_width,
    pinball_loss,
    winkler_score,
)

Y = [1, 5, 10]
LO = [0, 0, 0]
HI = [2, 2, 12]


def test_coverage_cas_simple() -> None:
    # 1 dans [0, 2] oui, 5 dans [0, 2] non, 10 dans [0, 12] oui -> 2/3
    assert coverage(Y, LO, HI) == pytest.approx(2 / 3)


def test_coverage_borne_incluse() -> None:
    assert coverage([0, 2], [0, 0], [2, 2]) == 1.0


def test_coverage_tailles_differentes() -> None:
    with pytest.raises(ValueError):
        coverage([1, 2], [0], [3])


def test_coverage_vide() -> None:
    with pytest.raises(ValueError):
        coverage([], [], [])


def test_mean_width_cas_simple() -> None:
    # largeurs 2, 2, 12 -> 16/3
    assert mean_width(LO, HI) == pytest.approx(16 / 3)


def test_winkler_tous_dedans_egal_largeur() -> None:
    # largeurs 2 et 4, aucune pénalité -> 3
    assert winkler_score([1, 3], [0, 2], [2, 6], alpha=0.1) == pytest.approx(3.0)


def test_winkler_au_dessus() -> None:
    # alpha = 0.1 -> 2/alpha = 20
    # y=1 : 2 ; y=5 (3 au-dessus de 2) : 2 + 20*3 = 62 ; y=10 : 12 -> moyenne 76/3
    assert winkler_score(Y, LO, HI, alpha=0.1) == pytest.approx(76 / 3)


def test_winkler_en_dessous() -> None:
    # [4, 6], y = 3, alpha = 0.5 -> 2 + (2/0.5)*1 = 6
    assert winkler_score([3], [4], [6], alpha=0.5) == pytest.approx(6.0)


def test_winkler_alpha_invalide() -> None:
    with pytest.raises(ValueError):
        winkler_score(Y, LO, HI, alpha=0)


def test_pinball_mediane_egal_demi_erreur_absolue() -> None:
    # tau = 0.5 : 0.5 * |y - q| -> (0.5*2 + 0.5*1) / 2 = 0.75
    assert pinball_loss(np.array([10, 4]), np.array([8, 5]), tau=0.5) == pytest.approx(0.75)


def test_pinball_asymetrie() -> None:
    # tau = 0.9 : sous-estimer de 2 coûte 0.9*2 = 1.8, surestimer de 2 coûte 0.1*2 = 0.2
    assert pinball_loss(np.array([10]), np.array([8]), tau=0.9) == pytest.approx(1.8)
    assert pinball_loss(np.array([10]), np.array([12]), tau=0.9) == pytest.approx(0.2)


def test_pinball_prediction_parfaite() -> None:
    assert pinball_loss(np.array([3, 7]), np.array([3, 7]), tau=0.05) == 0.0


def test_coverage_by_segment() -> None:
    res = coverage_by_segment(Y + [4], LO + [3], HI + [5], ["bus", "bus", "brt", "brt"])
    # bus : 1 dedans, 5 dehors -> 0.5 ; brt : 10 dedans, 4 dedans -> 1.0
    assert res == {"brt": pytest.approx(1.0), "bus": pytest.approx(0.5)}


def test_coverage_by_segment_taille() -> None:
    with pytest.raises(ValueError):
        coverage_by_segment(Y, LO, HI, ["bus"])
