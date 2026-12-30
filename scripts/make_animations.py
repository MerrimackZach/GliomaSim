"""Render growth animations.

Usage:  python scripts/make_animations.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gliomasim.grid import Grid
from gliomasim.growth import GrowthParams, simulate
from gliomasim.viz import animate_heatmap, animate_surface

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")


def main():
    grid = Grid(nx=240, ny=240, dx=0.6)
    params = GrowthParams(D=0.15, rho=0.03)

    c0 = grid.seed_tumour(x_mm=72, y_mm=72, radius_mm=2.5)
    times, frames = simulate(
        c0, params, grid.dx, days=360, record_every_days=15
    )
    print(f"{len(frames)} frames simulated")

    p1 = animate_heatmap(frames, times, grid, os.path.join(OUT, "growth.gif"))
    print("wrote", os.path.abspath(p1))

    p2 = animate_surface(
        frames, times, grid, os.path.join(OUT, "growth_3d.gif"),
        downsample=4, figsize=(5.2, 4.4), dpi=80,
    )
    print("wrote", os.path.abspath(p2))


if __name__ == "__main__":
    main()
