import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from gliomasim.grid import Grid
from gliomasim.metrics import equivalent_radius
from gliomasim.simulation import Patient, simulate_treatment
from gliomasim.treatment import (
    RadiationParams,
    TMZParams,
    lq_survival,
    planning_target_mask,
    stupp_schedule,
    tmz_survival,
)


def test_zero_dose_kills_nothing():
    assert lq_survival(0.0, RadiationParams()) == 1.0


def test_larger_fractions_kill_more():
    p = RadiationParams()
    assert lq_survival(4.0, p) < lq_survival(2.0, p) < lq_survival(1.0, p)


def test_methylated_tumours_are_more_chemosensitive():
    assert tmz_survival(TMZParams(True)) < tmz_survival(TMZParams(False))


def test_target_mask_covers_tumour_plus_margin():
    g = Grid(nx=100, ny=100, dx=0.5)
    c = g.seed_tumour(25, 25, 5.0)
    mask = planning_target_mask(c, g.dx, margin_mm=10.0)
    assert mask[c >= 0.5].all()                 # visible tumour included
    assert mask.sum() > (c >= 0.5).sum()        # margin adds area


def test_stupp_delivers_sixty_gray():
    events = stupp_schedule()
    total = sum(e.dose_gy for e in events if e.kind == "rt")
    assert np.isclose(total, 60.0)


def test_treatment_slows_growth():
    g = Grid(nx=120, ny=120, dx=0.8)
    c0 = g.seed_tumour(48, 48, 8.0)
    untreated = simulate_treatment(c0, Patient(), g.dx, days=300)
    treated = simulate_treatment(
        c0, Patient(), g.dx, days=300, events=stupp_schedule()
    )
    assert treated.radius[-1] < untreated.radius[-1]


def test_methylated_patients_progress_later():
    g = Grid(nx=120, ny=120, dx=0.8)
    c0 = g.seed_tumour(48, 48, 8.0)
    base = equivalent_radius(c0, g.dx)
    sched = stupp_schedule()
    meth = simulate_treatment(
        c0, Patient(tmz=TMZParams(True)), g.dx, days=400, events=sched
    )
    unmeth = simulate_treatment(
        c0, Patient(tmz=TMZParams(False)), g.dx, days=400, events=sched
    )
    assert meth.radius[-1] < unmeth.radius[-1]
    assert meth.time_to_progression(base) > unmeth.time_to_progression(base)
