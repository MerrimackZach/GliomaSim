"""Does the compound reach the cells that matter?

Scores compounds for CNS penetration, then runs each through the tissue
model to see whether penetration changes the outcome.

Usage:  python scripts/drug_screening.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gliomasim.compounds import SEED
from gliomasim.grid import Grid
from gliomasim.metrics import equivalent_radius
from gliomasim.pharmacology import (
    cns_mpo_score,
    delivery_field,
    unbound_brain_fraction,
)
from gliomasim.populations import (
    PopulationParams,
    initial_state,
    simulate_populations,
)
from gliomasim.simulation import Patient
from gliomasim.treatment import TMZParams, stupp_schedule

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
DAYS = 700


def main():
    grid = Grid(nx=110, ny=110, dx=1.3)
    patient = Patient(tmz=TMZParams(mgmt_methylated=True))
    params = PopulationParams(tmz_sensitivity=0.05)
    c0 = grid.seed_tumour(x_mm=71, y_mm=71, radius_mm=10.0)
    baseline = equivalent_radius(c0, grid.dx)
    schedule = stupp_schedule()

    print("CNS PENETRATION SCREEN")
    print(f"{'compound':16s} {'MW':>7s} {'cLogP':>7s} {'TPSA':>7s} "
          f"{'HBD':>4s} {'MPO':>5s} {'brain frac':>11s}")
    scored = []
    for d in sorted(SEED, key=lambda x: -cns_mpo_score(x)):
        s = cns_mpo_score(d)
        scored.append((d, s))
        print(f"{d.name:16s} {d.mw:7.1f} {d.clogp:7.2f} {d.tpsa:7.1f} "
              f"{d.hbd:4d} {s:5.2f} {unbound_brain_fraction(s):11.3f}")

    print(f"\nOUTCOME WITH BARRIER-LIMITED DELIVERY ({DAYS} days)")
    res_uniform = simulate_populations(
        initial_state(c0, params), params, patient, grid.dx,
        days=DAYS, events=schedule, record_every_days=350,
    )
    print(f"  {'uniform delivery (no BBB)':30s} "
          f"TTP {res_uniform.time_to_progression(baseline):6.0f} d")

    outcomes = {}
    for d, s in scored:
        res = simulate_populations(
            initial_state(c0, params), params, patient, grid.dx,
            days=DAYS, events=schedule, drug_score=s, record_every_days=350,
        )
        ttp = res.time_to_progression(baseline) or DAYS
        outcomes[d.name] = (s, ttp)
        print(f"  {d.name + ' (MPO ' + format(s, '.1f') + ')':30s} "
              f"TTP {ttp:6.0f} d")

    # ---- figure -----------------------------------------------------
    os.makedirs(OUT, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.4))

    names = [d.name for d, _ in scored]
    scores = [s for _, s in scored]
    ax1.barh(names[::-1], scores[::-1], color="steelblue")
    ax1.axvline(4.0, ls="--", c="crimson", lw=1)
    ax1.set_xlabel("CNS MPO score")
    ax1.set_title("Predicted CNS penetration\n(dashed line: usual threshold)")
    ax1.tick_params(labelsize=8)

    w, h = grid.extent_mm
    extent = [0, w, 0, h]
    grown = res_uniform.frames[1]
    best, worst = scored[0], scored[-1]
    f_best = delivery_field(grown, best[1])
    f_worst = delivery_field(grown, worst[1])
    im = ax2.imshow(
        np.concatenate([f_best, f_worst], axis=1), origin="lower",
        extent=[0, 2 * w, 0, h], cmap="viridis", vmin=0, vmax=1,
    )
    ax2.axvline(w, c="white", lw=1)
    ax2.set_title(f"Delivery field: {best[0].name} | {worst[0].name}")
    ax2.set_xticks([])
    fig.colorbar(im, ax=ax2, label="fraction of effect delivered",
                 fraction=0.03)

    xs = [outcomes[n][0] for n in names]
    ys = [outcomes[n][1] for n in names]
    ax3.scatter(xs, ys, s=60)
    for n, x, y in zip(names, xs, ys):
        ax3.annotate(n, (x, y), fontsize=7,
                     textcoords="offset points", xytext=(5, 4))
    ax3.axhline(
        res_uniform.time_to_progression(baseline), ls=":", c="grey", lw=1,
    )
    ax3.set_xlabel("CNS MPO score")
    ax3.set_ylabel("time to progression (days)")
    ax3.set_title("Penetration vs outcome\n(dotted: ignoring the barrier)")

    fig.tight_layout()
    path = os.path.join(OUT, "drug_screening.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"\nfigure written to {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
