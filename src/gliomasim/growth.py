"""Reaction-diffusion model of glioma invasion (Fisher-KPP form).

    dc/dt = D * laplacian(c) + rho * c * (1 - c)

c    : tumour cell density, normalised so 1.0 is carrying capacity
D    : diffusion (migration) coefficient, mm^2/day
rho  : net proliferation rate, 1/day
"""

from dataclasses import dataclass
import numpy as np


def laplacian(c: np.ndarray, dx: float) -> np.ndarray:
    """Five-point Laplacian with zero-flux (Neumann) boundaries.

    Padding with mode='edge' copies the border values outward, which
    makes the gradient zero at the boundary: no cells leave the domain.
    """
    p = np.pad(c, 1, mode="edge")
    return (
        p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * c
    ) / dx**2


def max_stable_dt(D: float, dx: float, safety: float = 0.4) -> float:
    """Largest time step this explicit scheme can take without blowing up.

    The stability limit for 2-D explicit diffusion is dt <= dx^2 / (4D).
    We multiply by a safety factor below 1.
    """
    return safety * dx**2 / (4.0 * D)


@dataclass
class GrowthParams:
    D: float = 0.15     # mm^2/day
    rho: float = 0.03   # 1/day

    @property
    def wave_speed(self) -> float:
        """Asymptotic radial expansion speed, mm/day: v = 2*sqrt(D*rho)."""
        return 2.0 * np.sqrt(self.D * self.rho)


def step(c: np.ndarray, p: GrowthParams, dt: float, dx: float) -> np.ndarray:
    """Advance the density field by one time step (forward Euler)."""
    dcdt = p.D * laplacian(c, dx) + p.rho * c * (1.0 - c)
    return np.clip(c + dt * dcdt, 0.0, 1.0)


def simulate(c0, p, dx, days, dt=None, record_every_days=None):
    """Run the model forward.

    Returns (times_in_days, list_of_density_fields).
    """
    if dt is None:
        dt = max_stable_dt(p.D, dx)
    n_steps = int(np.ceil(days / dt))
    record_every = (
        max(1, int(round(record_every_days / dt))) if record_every_days else n_steps
    )

    c = c0.copy()
    times, frames = [0.0], [c.copy()]
    for i in range(1, n_steps + 1):
        c = step(c, p, dt, dx)
        if i % record_every == 0 or i == n_steps:
            times.append(i * dt)
            frames.append(c.copy())
    return np.array(times), frames
