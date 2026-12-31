"""Treatment models: radiotherapy and temozolomide.

Both act as instantaneous kills applied between growth steps. A kill is a
multiplicative surviving fraction S in [0, 1]:  c -> c * S.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


# --------------------------------------------------------------------
# Radiotherapy: the linear-quadratic model
# --------------------------------------------------------------------

@dataclass
class RadiationParams:
    """Linear-quadratic radiosensitivity.

    alpha      : single-hit kill coefficient, 1/Gy
    alpha_beta : alpha/beta ratio in Gy (about 10 for fast-growing tumours)
    """

    alpha: float = 0.027
    alpha_beta: float = 10.0

    @property
    def beta(self) -> float:
        return self.alpha / self.alpha_beta


def lq_survival(dose_gy: float, p: RadiationParams) -> float:
    """Surviving fraction after one fraction of `dose_gy`.

        S = exp(-(alpha*d + beta*d^2))

    The linear term is damage from a single ionising track; the quadratic
    term is damage needing two tracks, which is why large fractions kill
    disproportionately more than small ones.
    """
    return float(np.exp(-(p.alpha * dose_gy + p.beta * dose_gy**2)))


def planning_target_mask(c, dx, margin_mm, threshold=0.5):
    """Boolean mask of the irradiated volume.

    Clinically the target is the visible tumour grown outward by a fixed
    margin. `distance_transform_edt` gives, for every background cell, the
    distance to the nearest visible tumour cell; cells within `margin_mm`
    are inside the target.
    """
    visible = c >= threshold
    if not visible.any():
        return np.zeros_like(c, dtype=bool)
    dist_mm = ndimage.distance_transform_edt(~visible, sampling=dx)
    return visible | (dist_mm <= margin_mm)


# --------------------------------------------------------------------
# Temozolomide
# --------------------------------------------------------------------

@dataclass
class TMZParams:
    """Chemotherapy kill, as log-kill per dosing day.

    MGMT is a DNA-repair gene. When its promoter is methylated the gene is
    silenced, the tumour cannot undo temozolomide's damage, and kill is
    much higher. This single flag is what makes the model patient-specific.
    """

    mgmt_methylated: bool = True
    k_methylated: float = 0.10
    k_unmethylated: float = 0.03

    @property
    def k(self) -> float:
        return self.k_methylated if self.mgmt_methylated else self.k_unmethylated


def tmz_survival(p: TMZParams) -> float:
    """Surviving fraction after one day of temozolomide."""
    return float(np.exp(-p.k))


# --------------------------------------------------------------------
# Schedules
# --------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    day: float
    kind: str          # "rt" or "tmz"
    dose_gy: float = 0.0


def stupp_schedule(
    start_day: float = 28.0,
    rt_dose_gy: float = 2.0,
    rt_fractions: int = 30,
    concurrent_tmz: bool = True,
    adjuvant_cycles: int = 6,
    gap_days: float = 28.0,
    adjuvant_days_on: int = 5,
    cycle_days: float = 28.0,
) -> list[Event]:
    """The standard-of-care protocol.

    Defaults are standard of care: 30 fractions of 2 Gy, weekdays only,
    so 60 Gy over about six weeks, with temozolomide daily alongside, then
    six adjuvant cycles of five days on, 28 days apart.

    The arguments let you build variants: hypofractionated radiotherapy
    (fewer, larger fractions), dose-dense temozolomide (more days on per
    cycle), or extended adjuvant treatment (more cycles).
    """
    events: list[Event] = []

    rt_days: list[float] = []
    day = start_day
    while len(rt_days) < rt_fractions:
        if day % 7 < 5:                      # weekdays only
            rt_days.append(day)
            events.append(Event(day, "rt", rt_dose_gy))
        day += 1

    if concurrent_tmz:
        for d in range(int(rt_days[0]), int(rt_days[-1]) + 1):
            events.append(Event(float(d), "tmz"))

    cycle_start = rt_days[-1] + gap_days
    for cycle in range(adjuvant_cycles):
        base = cycle_start + cycle * cycle_days
        for offset in range(adjuvant_days_on):
            events.append(Event(base + offset, "tmz"))

    return sorted(events, key=lambda e: (e.day, e.kind))
