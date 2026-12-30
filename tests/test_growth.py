import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from gliomasim.grid import Grid
from gliomasim.growth import GrowthParams, laplacian, simulate, step


def test_laplacian_of_constant_is_zero():
    c = np.full((10, 10), 0.3)
    assert np.allclose(laplacian(c, dx=0.5), 0.0)


def test_density_stays_bounded():
    g = Grid(nx=60, ny=60, dx=0.5)
    c = g.seed_tumour(15, 15, 2.0)
    _, frames = simulate(c, GrowthParams(), g.dx, days=100)
    assert frames[-1].min() >= 0.0
    assert frames[-1].max() <= 1.0


def test_no_tumour_stays_no_tumour():
    g = Grid(nx=20, ny=20, dx=0.5)
    c = g.zeros()
    out = step(c, GrowthParams(), dt=0.1, dx=g.dx)
    assert np.allclose(out, 0.0)


def test_tumour_burden_increases():
    g = Grid(nx=80, ny=80, dx=0.5)
    c = g.seed_tumour(20, 20, 2.0)
    _, frames = simulate(c, GrowthParams(), g.dx, days=150)
    assert frames[-1].sum() > frames[0].sum()
