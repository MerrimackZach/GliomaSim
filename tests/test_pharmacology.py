import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from gliomasim.compounds import SEED, by_name
from gliomasim.pharmacology import (
    Descriptors,
    cns_mpo_score,
    delivery_field,
    spatial_survival,
    unbound_brain_fraction,
)


def test_score_is_within_range():
    for d in SEED:
        assert 0.0 <= cns_mpo_score(d) <= 6.0


def test_small_polar_molecule_scores_above_large_lipophilic_one():
    assert cns_mpo_score(by_name("temozolomide")) > cns_mpo_score(
        by_name("everolimus")
    )


def test_penetration_increases_with_score():
    assert unbound_brain_fraction(5.0) > unbound_brain_fraction(2.0)


def test_core_delivery_exceeds_margin_for_poor_penetrant():
    c = np.array([[0.9, 0.1], [0.1, 0.0]])
    f = delivery_field(c, cns_mpo_score(by_name("everolimus")))
    assert f[0, 0] > f[1, 1] * 5          # core much better supplied


def test_good_penetrant_narrows_the_core_margin_gap():
    c = np.array([[0.9, 0.1], [0.1, 0.0]])
    good = delivery_field(c, cns_mpo_score(by_name("temozolomide")))
    poor = delivery_field(c, cns_mpo_score(by_name("everolimus")))
    assert good[1, 1] > poor[1, 1]


def test_spatial_survival_is_a_valid_fraction():
    c = np.linspace(0, 1, 25).reshape(5, 5)
    s = spatial_survival(c, k=0.1, score=4.0)
    assert (s > 0).all() and (s <= 1).all()
