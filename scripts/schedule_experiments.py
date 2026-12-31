"""In-silico comparison of treatment schedules.

Usage:  python scripts/schedule_experiments.py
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
from gliomasim.protocols import biologically_effective_dose, protocols
from gliomasim.simulation import Patient, simulate_treatment
from gliomasim.treatment import TMZParams, stupp_schedule

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
DAYS = 600


def run_all(grid, c0, baseline, methylated=True):
    patient = Patient(tmz=TMZParams(mgmt_methylated=methylated))
    results = {}
    for name, events in protocols().items():
        res = simulate_treatment(c0, patient, grid.dx, days=DAYS, events=events)
        results[name] = (res, res.time_to_progression(baseline))
    return results


def margin_sweep(grid, c0, baseline, margins=(0.0, 2.0, 5.0, 10.0, 20.0, 30.0)):
    out = {}
    sched = stupp_schedule()
    for m in margins:
        p = Patient(margin_mm=m)
        res = simulate_treatment(c0, p, grid.dx, days=DAYS, events=sched)
        out[m] = (res, res.time_to_progression(baseline))
    return out


def main():
    grid = Grid(nx=240, ny=240, dx=0.6)
    c0 = grid.seed_tumour(x_mm=72, y_mm=72, radius_mm=10.0)
    baseline = equivalent_radius(c0, grid.dx)

    print(f"baseline radius {baseline:.1f} mm, horizon {DAYS} days\n")
    print("RADIOTHERAPY DOSE EQUIVALENCE")
    print(f"  60 Gy / 30 fx  ->  BED {biologically_effective_dose(2.0, 30):.1f} Gy10")
    print(f"  40 Gy / 15 fx  ->  BED {biologically_effective_dose(2.67, 15):.1f} Gy10")

    for meth in (True, False):
        tag = "MGMT methylated" if meth else "MGMT unmethylated"
        print(f"\nPROTOCOL COMPARISON  ({tag})")
        results = run_all(grid, c0, baseline, methylated=meth)
        for name, (res, ttp) in sorted(
            results.items(), key=lambda kv: -(kv[1][1] or DAYS)
        ):
            t = f"{ttp:.0f} d" if ttp else f">{DAYS} d"
            print(f"  {name:22s} TTP {t:>8s}   final radius {res.radius[-1]:5.1f} mm")
        if meth:
            methylated_results = results

    print("\nRADIATION MARGIN SWEEP  (standard Stupp, methylated)")
    sweep = margin_sweep(grid, c0, baseline)
    for m, (res, ttp) in sweep.items():
        t = f"{ttp:.0f} d" if ttp else f">{DAYS} d"
        print(f"  margin {m:4.0f} mm        TTP {t:>8s}   final radius {res.radius[-1]:5.1f} mm")

    # ---- figure -----------------------------------------------------
    os.makedirs(OUT, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.4))

    for name, (res, _) in methylated_results.items():
        ax1.semilogy(res.times, res.burden, lw=1.8, label=name)
    ax1.set_xlabel("days")
    ax1.set_ylabel("total cell burden")
    ax1.set_title("Protocol comparison (MGMT methylated)")
    ax1.legend(fontsize=7)

    names = list(methylated_results)
    ttps = [methylated_results[n][1] or DAYS for n in names]
    order = np.argsort(ttps)
    ax2.barh([names[i] for i in order], [ttps[i] for i in order], color="steelblue")
    ax2.set_xlabel("time to progression (days)")
    ax2.set_title("Time to progression")
    ax2.tick_params(labelsize=8)

    ms = list(sweep)
    ax3.plot(ms, [sweep[m][1] or DAYS for m in ms], "o-", lw=2)
    ax3.set_xlabel("radiation margin (mm)")
    ax3.set_ylabel("time to progression (days)")
    ax3.set_ylim(0, DAYS)
    ax3.set_title("Margin sweep (isotropic invasion)")

    fig.tight_layout()
    path = os.path.join(OUT, "schedule_experiments.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"\nfigure written to {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
