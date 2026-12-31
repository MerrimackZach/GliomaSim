"""Compare treatment scenarios for one virtual patient.

Usage:  python scripts/compare_treatments.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gliomasim.grid import Grid
from gliomasim.metrics import equivalent_radius
from gliomasim.simulation import Patient, simulate_treatment
from gliomasim.treatment import TMZParams, stupp_schedule

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
DAYS = 540


def main():
    grid = Grid(nx=240, ny=240, dx=0.6)
    c0 = grid.seed_tumour(x_mm=72, y_mm=72, radius_mm=10.0)
    baseline = equivalent_radius(c0, grid.dx)
    schedule = stupp_schedule()

    scenarios = {
        "no treatment": (Patient(), []),
        "radiotherapy only": (
            Patient(),
            [e for e in schedule if e.kind == "rt"],
        ),
        "Stupp, MGMT unmethylated": (
            Patient(tmz=TMZParams(mgmt_methylated=False)), schedule,
        ),
        "Stupp, MGMT methylated": (
            Patient(tmz=TMZParams(mgmt_methylated=True)), schedule,
        ),
    }

    os.makedirs(OUT, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

    print(f"baseline visible radius: {baseline:.2f} mm\n")
    for label, (patient, events) in scenarios.items():
        res = simulate_treatment(
            c0, patient, grid.dx, days=DAYS, events=events
        )
        ttp = res.time_to_progression(baseline, growth_mm=5.0)
        ttp_text = f"{ttp:.0f} d" if ttp else f">{DAYS} d"
        print(f"{label:26s} radius {res.radius[-1]:6.2f} mm   TTP {ttp_text}")

        ax1.plot(res.times, res.radius, lw=2, label=label)
        ax2.semilogy(res.times, res.burden, lw=2, label=label)

    ax1.axhline(baseline + 5.0, ls=":", c="grey", lw=1)
    ax1.set_xlabel("days")
    ax1.set_ylabel("visible radius (mm)")
    ax1.set_title("Visible tumour (what imaging sees)")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("days")
    ax2.set_ylabel("total cell burden (log scale)")
    ax2.set_title("Total burden (including invisible cells)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    path = os.path.join(OUT, "treatment_comparison.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"\nfigure written to {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
