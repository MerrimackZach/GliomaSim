"""Adaptive therapy versus maximum-tolerated dose, with a resistant
subpopulation.

Usage:  python scripts/adaptive_therapy.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gliomasim.grid import Grid
from gliomasim.metrics import equivalent_radius
from gliomasim.populations import (
    PopulationParams,
    adaptive_controller,
    continuous_controller,
    initial_state,
    simulate_populations,
)
from gliomasim.simulation import Patient
from gliomasim.treatment import TMZParams

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
DAYS = 1800


def main():
    grid = Grid(nx=110, ny=110, dx=1.3)
    patient = Patient(tmz=TMZParams(mgmt_methylated=True))
    params = PopulationParams(tmz_sensitivity=0.02)

    c0 = grid.seed_tumour(x_mm=71, y_mm=71, radius_mm=10.0)
    baseline = equivalent_radius(c0, grid.dx)

    strategies = {
        "continuous (MTD)": continuous_controller(),
        "adaptive, hold at 0.5": adaptive_controller(lower=0.5),
        "adaptive, hold at 0.7": adaptive_controller(lower=0.7),
        "adaptive, hold at 0.85": adaptive_controller(lower=0.85),
    }

    print(f"baseline radius {baseline:.1f} mm, horizon {DAYS} days")
    print(f"resistant cells at diagnosis: "
          f"{100 * params.resistant_fraction:.0f}%")
    print(f"resistant kill under TMZ "
          f"{patient.tmz.k * params.tmz_sensitivity:.4f}/day "
          f"vs growth {params.rho_r}/day\n")

    results = {}
    for name, ctl in strategies.items():
        res = simulate_populations(
            initial_state(c0, params), params, patient, grid.dx,
            days=DAYS, controller=ctl, record_every_days=300,
        )
        results[name] = res
        ttp = res.time_to_progression(baseline)
        print(f"{name:24s} TTP {ttp:6.0f} d   "
              f"TMZ days {len(res.tmz_days):4d}   "
              f"final resistant fraction {res.resistant_fraction[-1]:.3f}")

    mtd = results["continuous (MTD)"]
    best = results["adaptive, hold at 0.85"]
    print(f"\nadaptive vs continuous: "
          f"{len(best.tmz_days) / len(mtd.tmz_days) - 1:+.0%} drug, "
          f"{best.time_to_progression(baseline) - mtd.time_to_progression(baseline):+.0f} days")

    os.makedirs(OUT, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.4))

    for name, res in results.items():
        ax1.plot(res.times, res.burden, lw=1.8, label=name)
        ax2.plot(res.times, res.resistant_fraction, lw=1.8, label=name)
    ax1.set_xlabel("days")
    ax1.set_ylabel("total cell burden")
    ax1.set_title("Tumour burden")
    ax1.legend(fontsize=7)

    ax2.set_xlabel("days")
    ax2.set_ylabel("resistant fraction")
    ax2.set_title("Selection for resistance")
    ax2.legend(fontsize=7)

    names = list(results)
    drug = [len(results[n].tmz_days) for n in names]
    ttps = [results[n].time_to_progression(baseline) for n in names]
    ax3.scatter(drug, ttps, s=60)
    for n, d, t in zip(names, drug, ttps):
        ax3.annotate(n, (d, t), fontsize=7,
                     textcoords="offset points", xytext=(5, 4))
    ax3.set_xlabel("temozolomide days given")
    ax3.set_ylabel("time to progression (days)")
    ax3.set_title("Drug burden vs benefit")

    fig.tight_layout()
    path = os.path.join(OUT, "adaptive_therapy.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"\nfigure written to {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
