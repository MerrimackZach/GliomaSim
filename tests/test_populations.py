import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from gliomasim.grid import Grid
from gliomasim.populations import (
    PopulationParams,
    adaptive_controller,
    apply_kill,
    continuous_controller,
    initial_state,
    max_stable_dt,
    simulate_populations,
    step,
)
from gliomasim.simulation import Patient
from gliomasim.treatment import stupp_schedule


def test_initial_split_matches_requested_fraction():
    g = Grid(nx=40, ny=40, dx=1.0)
    p = PopulationParams(resistant_fraction=0.05)
    st = initial_state(g.seed_tumour(20, 20, 5.0), p)
    assert np.isclose(st.resistant_fraction, 0.05)


def test_kill_enriches_the_resistant_population():
    g = Grid(nx=40, ny=40, dx=1.0)
    p = PopulationParams()
    st = initial_state(g.seed_tumour(20, 20, 5.0), p)
    after = apply_kill(st, 0.5, p.tmz_sensitivity)
    assert after.resistant_fraction > st.resistant_fraction


def test_populations_stay_bounded():
    g = Grid(nx=40, ny=40, dx=1.0)
    p = PopulationParams()
    st = initial_state(g.seed_tumour(20, 20, 5.0), p)
    dt = max_stable_dt(p, g.dx)
    for _ in range(300):
        st = step(st, p, dt, g.dx)
    assert st.S.min() >= 0 and st.R.min() >= 0
    assert st.total.max() <= 1.0 + 1e-9


def test_treatment_no_longer_eradicates():
    """The defect the two-population model exists to fix."""
    g = Grid(nx=60, ny=60, dx=1.3)
    p = PopulationParams(tmz_sensitivity=0.02)
    st = initial_state(g.seed_tumour(39, 39, 8.0), p)
    res = simulate_populations(
        st, p, Patient(), g.dx, days=700,
        controller=continuous_controller(), record_every_days=350,
    )
    assert res.burden[-1] > 0.0          # tumour survives maximal therapy
    assert res.resistant_fraction[-1] > 0.5   # and is now resistant


def test_adaptive_uses_less_drug_than_continuous():
    g = Grid(nx=60, ny=60, dx=1.3)
    p = PopulationParams(tmz_sensitivity=0.02)
    base = initial_state(g.seed_tumour(39, 39, 8.0), p)
    cont = simulate_populations(
        base.copy(), p, Patient(), g.dx, days=700,
        controller=continuous_controller(), record_every_days=350,
    )
    adap = simulate_populations(
        base.copy(), p, Patient(), g.dx, days=700,
        controller=adaptive_controller(), record_every_days=350,
    )
    assert len(adap.tmz_days) < len(cont.tmz_days)
