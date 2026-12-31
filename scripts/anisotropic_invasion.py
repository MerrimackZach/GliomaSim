"""Tract-following invasion, and what it does to the radiation margin.

Usage:  python scripts/anisotropic_invasion.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gliomasim.grid import Grid
from gliomasim.growth import GrowthParams, simulate, simulate_anisotropic
from gliomasim.metrics import equivalent_radius
from gliomasim.simulation import Patient, simulate_treatment
from gliomasim.tissue import build_tensor, synthetic_tracts
from gliomasim.treatment import planning_target_mask, stupp_schedule

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
SEED = (75.9, 62.7)      # inside a white-matter band
DAYS = 600


def elongation(c, grid, threshold=0.3):
    """Principal-axis angle and axis ratio of the visible tumour."""
    X, Y = grid.coords_mm()
    m = c >= threshold
    if m.sum() < 10:
        return np.nan, np.nan
    x, y = X[m] - X[m].mean(), Y[m] - Y[m].mean()
    ev, evec = np.linalg.eigh(np.cov(np.vstack([x, y])))
    major = evec[:, np.argmax(ev)]
    angle = np.degrees(np.arctan2(major[1], major[0])) % 180
    return angle, float(np.sqrt(ev.max() / ev.min()))


def main():
    grid = Grid(nx=240, ny=240, dx=0.6)
    white, theta = synthetic_tracts(grid, tilt_deg=20.0)
    tensor = build_tensor(white, theta)
    params = GrowthParams(D=0.15, rho=0.03)
    c0 = grid.seed_tumour(*SEED, radius_mm=4.0)

    # --- untreated growth, both models ------------------------------
    _, iso = simulate(c0, params, grid.dx, days=400, record_every_days=400)
    _, ani = simulate_anisotropic(
        c0, tensor, params.rho, grid.dx, days=400, record_every_days=400
    )
    a_iso, r_iso = elongation(iso[-1], grid)
    a_ani, r_ani = elongation(ani[-1], grid)
    print("UNTREATED GROWTH AT DAY 400")
    print(f"  isotropic    axis ratio {r_iso:.2f}")
    print(f"  anisotropic  axis ratio {r_ani:.2f}  at {a_ani:.0f} deg "
          f"(tracts at 20 deg)")

    # --- how well does a uniform margin cover each tumour? ----------
    print("\nUNIFORM MARGIN COVERAGE AT PLANNING TIME (day 28)")
    _, iso28 = simulate(c0, params, grid.dx, days=28, record_every_days=28)
    _, ani28 = simulate_anisotropic(
        c0, tensor, params.rho, grid.dx, days=28, record_every_days=28
    )
    for m in (10.0, 20.0, 30.0):
        ci, ca = iso28[-1], ani28[-1]
        pi = 100 * ci[planning_target_mask(ci, grid.dx, m)].sum() / ci.sum()
        pa = 100 * ca[planning_target_mask(ca, grid.dx, m)].sum() / ca.sum()
        print(f"  {m:4.0f} mm   isotropic {pi:7.3f}%   anisotropic {pa:7.3f}%")

    # --- margin sweep under treatment -------------------------------
    print("\nMARGIN SWEEP UNDER STANDARD STUPP")
    schedule = stupp_schedule()
    baseline = equivalent_radius(c0, grid.dx)
    margins = (0.0, 5.0, 10.0, 20.0, 30.0)
    sweeps = {}
    for label, tens in (("isotropic", None), ("anisotropic", tensor)):
        ttps = []
        for m in margins:
            res = simulate_treatment(
                c0, Patient(margin_mm=m), grid.dx, days=DAYS,
                events=schedule, tensor=tens,
            )
            ttp = res.time_to_progression(baseline) or DAYS
            ttps.append(ttp)
        sweeps[label] = ttps
        pretty = "  ".join(f"{m:.0f}mm:{t:.0f}d" for m, t in zip(margins, ttps))
        print(f"  {label:12s} {pretty}")

    # --- figure ------------------------------------------------------
    os.makedirs(OUT, exist_ok=True)
    w_mm, h_mm = grid.extent_mm
    extent = [0, w_mm, 0, h_mm]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))

    axes[0].imshow(tensor.Dxx, origin="lower", extent=extent, cmap="bone")
    axes[0].set_title("White-matter bands (Dxx)")

    for ax, field, name, ratio in (
        (axes[1], iso[-1], "Isotropic, day 400", r_iso),
        (axes[2], ani[-1], "Anisotropic, day 400", r_ani),
    ):
        ax.imshow(white, origin="lower", extent=extent, cmap="bone", alpha=0.35)
        ax.imshow(
            np.ma.masked_less(field, 0.02), origin="lower", extent=extent,
            cmap="magma", vmin=0, vmax=1, alpha=0.85,
        )
        ax.contour(field, levels=[0.5], colors="cyan", linewidths=1.2,
                   origin="lower", extent=extent)
        ax.set_title(f"{name}\naxis ratio {ratio:.2f}")

    for label, ttps in sweeps.items():
        axes[3].plot(margins, ttps, "o-", lw=2, label=label)
    axes[3].set_xlabel("radiation margin (mm)")
    axes[3].set_ylabel("time to progression (days)")
    axes[3].set_title("Margin sweep")
    axes[3].legend()

    for ax in axes[:3]:
        ax.set_xlabel("mm")
    axes[0].set_ylabel("mm")

    fig.tight_layout()
    path = os.path.join(OUT, "anisotropic_invasion.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"\nfigure written to {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
