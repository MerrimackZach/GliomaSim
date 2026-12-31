import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from gliomasim.compounds import SEED
from gliomasim.pharmacology import (
    Descriptors,
    cns_mpo_score,
    delivery_field,
    spatial_survival,
    unbound_brain_fraction,
)

# Pick the extremes by score rather than by name, so these tests survive
# changes to the compound set.
RANKED = sorted(SEED, key=cns_mpo_score)
WORST, BEST = RANKED[0], RANKED[-1]


def test_score_is_within_range():
    for d in SEED:
        assert 0.0 <= cns_mpo_score(d) <= 6.0


def test_every_compound_carries_its_structure():
    for d in SEED:
        assert d.smiles, f"{d.name} has no SMILES"


def test_small_polar_molecules_outscore_large_lipophilic_ones():
    """The best penetrant should be the smaller, less lipophilic one."""
    assert cns_mpo_score(BEST) > cns_mpo_score(WORST)
    assert BEST.mw < WORST.mw
    assert BEST.clogp < WORST.clogp


def test_penetration_increases_with_score():
    assert unbound_brain_fraction(5.0) > unbound_brain_fraction(2.0)


def test_core_delivery_exceeds_margin_for_poor_penetrant():
    c = np.array([[0.9, 0.1], [0.1, 0.0]])
    f = delivery_field(c, cns_mpo_score(WORST))
    assert f[0, 0] > f[1, 1] * 5          # core much better supplied


def test_good_penetrant_narrows_the_core_margin_gap():
    c = np.array([[0.9, 0.1], [0.1, 0.0]])
    good = delivery_field(c, cns_mpo_score(BEST))
    poor = delivery_field(c, cns_mpo_score(WORST))
    assert good[1, 1] > poor[1, 1]


def test_spatial_survival_is_a_valid_fraction():
    c = np.linspace(0, 1, 25).reshape(5, 5)
    s = spatial_survival(c, k=0.1, score=4.0)
    assert (s > 0).all() and (s <= 1).all()


def test_hand_built_descriptors_still_score():
    """The scorer must work on descriptors supplied directly, not only
    on entries generated from SMILES."""
    d = Descriptors("test compound", mw=300.0, clogp=2.0, clogd=2.0,
                    tpsa=60.0, hbd=1)
    assert 0.0 <= cns_mpo_score(d) <= 6.0
