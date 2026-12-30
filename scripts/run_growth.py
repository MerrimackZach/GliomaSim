"""Simulate untreated glioma growth and plot the result.

Usage:  python scripts/run_growth.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")          # render to file, no interactive window needed
import matplotlib.pyplot as plt
import numpy as np

from gliomasim.grid import Grid
from gliomasim.growth import GrowthParams, simulate
from gliomasim.metrics import equivalent_radius

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def main():
    grid = Grid(nx=300, ny=300, dx=0.5)      # 150 mm x 150 mm field
    params = GrowthParams(D=0.15, rho=0.03)

    c0 = grid.seed_tumour(x_mm=75, y_mm=75, radius_mm=2.5)
    times, frames = simulate(
        c0, params, grid.dx, days=300, record_every_days=5
    )

    radii = np.array([equivalent_radius(c, grid.dx) for c in frames])

    os.makedirs(OUT_DIR, exist_ok=True)
    width_mm, height_mm = grid.extent_mm
    extent = [0, width_mm, 0, height_mm]

    # --- panel figure: snapshots through time -------------------------
    show_days = [0, 100, 200, 300]
    fig, axes = plt.subplots(1, len(show_days), figsize=(14, 3.6))
    for ax, day in zip(axes, show_days):
        idx = int(np.argmin(np.abs(times - day)))
        im = ax.imshow(
            frames[idx], origin="lower", extent=extent,
            vmin=0, vmax=1, cmap="magma",
        )
        ax.contour(
            frames[idx], levels=[0.5], colors="cyan",
            linewidths=1.0, origin="lower", extent=extent,
        )
        ax.set_title(f"day {times[idx]:.0f}")
        ax.set_xlabel("mm")
    axes[0].set_ylabel("mm")
    fig.colorbar(im, ax=axes, label="cell density", fraction=0.02)
    fig.suptitle("Untreated glioma invasion (cyan = imaging threshold)")
    fig.savefig(os.path.join(OUT_DIR, "growth_snapshots.png"), dpi=130,
                bbox_inches="tight")

    # --- validation: measured vs theoretical wave speed ---------------
    fig2, ax = plt.subplots(figsize=(6, 4))
    ax.plot(times, radii, lw=2, label="simulated radius")

    late = times > 150
    slope = np.polyfit(times[late], radii[late], 1)[0]
    ax.plot(
        times[late], np.polyval(np.polyfit(times[late], radii[late], 1), times[late]),
        "--", color="grey",
        label=f"fitted speed {slope:.3f} mm/day",
    )
    ax.set_xlabel("days")
    ax.set_ylabel("equivalent radius (mm)")
    ax.set_title(
        f"Theoretical wave speed 2*sqrt(D*rho) = {params.wave_speed:.3f} mm/day"
    )
    ax.legend()
    fig2.savefig(os.path.join(OUT_DIR, "wave_speed.png"), dpi=130,
                 bbox_inches="tight")

    print(f"theoretical wave speed : {params.wave_speed:.4f} mm/day")
    print(f"fitted late-time speed : {slope:.4f} mm/day")
    print(f"final visible radius   : {radii[-1]:.2f} mm at day {times[-1]:.0f}")
    print(f"figures written to     : {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
