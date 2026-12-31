"""Run growth and treatment together."""

from dataclasses import dataclass, field

import numpy as np

from .growth import (
    GrowthParams,
    max_stable_dt,
    max_stable_dt_tensor,
    step,
    step_anisotropic,
)
from .metrics import burden, equivalent_radius
from .treatment import (
    Event,
    RadiationParams,
    TMZParams,
    lq_survival,
    planning_target_mask,
    tmz_survival,
)


@dataclass
class Patient:
    """Everything that varies between virtual patients."""

    growth: GrowthParams = field(default_factory=GrowthParams)
    radiation: RadiationParams = field(default_factory=RadiationParams)
    tmz: TMZParams = field(default_factory=TMZParams)
    margin_mm: float = 20.0          # standard uniform expansion


@dataclass
class Result:
    times: np.ndarray
    burden: np.ndarray
    radius: np.ndarray
    frames: list
    frame_times: np.ndarray

    def time_to_progression(self, baseline_radius, growth_mm=5.0):
        """First day the visible radius exceeds baseline by `growth_mm`.

        Returns None if that never happens within the simulated period.
        """
        over = np.where(self.radius >= baseline_radius + growth_mm)[0]
        if len(over) == 0:
            return None
        return float(self.times[over[0]])


def simulate_treatment(c0, patient, dx, days, events=None, dt=None,
                       record_every_days=10.0, replan_each_fraction=False,
                       tensor=None):
    """Advance growth, applying treatment events on their scheduled days.

    Treatment is applied by operator splitting: grow for a time step, then
    if a scheduled event falls in that step, multiply the density field by
    the surviving fraction.

    Pass `tensor` (a DiffusionTensor) to use anisotropic, tract-following
    invasion instead of the isotropic default.
    """
    events = events or []
    if dt is None:
        dt = (
            max_stable_dt_tensor(tensor, dx)
            if tensor is not None
            else max_stable_dt(patient.growth.D, dx)
        )

    pending = sorted(events, key=lambda e: e.day)
    ei = 0

    n_steps = int(np.ceil(days / dt))
    record_every = max(1, int(round(record_every_days / dt)))

    c = c0.copy()
    target = None

    times, burdens, radii = [0.0], [burden(c, dx)], [equivalent_radius(c, dx)]
    frames, frame_times = [c.copy()], [0.0]

    for i in range(1, n_steps + 1):
        t = i * dt
        if tensor is not None:
            c = step_anisotropic(c, tensor, patient.growth.rho, dt, dx)
        else:
            c = step(c, patient.growth, dt, dx)

        while ei < len(pending) and pending[ei].day <= t:
            ev = pending[ei]
            if ev.kind == "rt":
                if target is None or replan_each_fraction:
                    target = planning_target_mask(c, dx, patient.margin_mm)
                sf = lq_survival(ev.dose_gy, patient.radiation)
                c = np.where(target, c * sf, c)
            elif ev.kind == "tmz":
                c = c * tmz_survival(patient.tmz)   # systemic: everywhere
            ei += 1

        times.append(t)
        burdens.append(burden(c, dx))
        radii.append(equivalent_radius(c, dx))
        if i % record_every == 0 or i == n_steps:
            frames.append(c.copy())
            frame_times.append(t)

    return Result(
        times=np.array(times),
        burden=np.array(burdens),
        radius=np.array(radii),
        frames=frames,
        frame_times=np.array(frame_times),
    )
