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


# --------------------------------------------------------------------
# Anisotropic invasion: D becomes a tensor field
# --------------------------------------------------------------------

def tensor_divergence(c, T, dx):
    """Discretise div(D grad c) for a spatially varying tensor D.

    Diagonal terms use a conservative face-centred scheme: the coefficient
    on each face is the average of the two cells it separates, which keeps
    cells from being created or destroyed at tissue boundaries.

    Off-diagonal (cross) terms use central differences. They are what makes
    diffusion follow a direction that is not aligned with the grid axes.
    """
    p = np.pad(c, 1, mode="edge")
    Dxx = np.pad(T.Dxx, 1, mode="edge")
    Dyy = np.pad(T.Dyy, 1, mode="edge")

    # --- x direction (axis 1 = columns) ---
    east = 0.5 * (Dxx[1:-1, 1:-1] + Dxx[1:-1, 2:])
    west = 0.5 * (Dxx[1:-1, 1:-1] + Dxx[1:-1, :-2])
    fx = (
        east * (p[1:-1, 2:] - p[1:-1, 1:-1])
        - west * (p[1:-1, 1:-1] - p[1:-1, :-2])
    ) / dx**2

    # --- y direction (axis 0 = rows) ---
    north = 0.5 * (Dyy[1:-1, 1:-1] + Dyy[2:, 1:-1])
    south = 0.5 * (Dyy[1:-1, 1:-1] + Dyy[:-2, 1:-1])
    fy = (
        north * (p[2:, 1:-1] - p[1:-1, 1:-1])
        - south * (p[1:-1, 1:-1] - p[:-2, 1:-1])
    ) / dx**2

    # --- cross terms ---
    cx = (p[1:-1, 2:] - p[1:-1, :-2]) / (2 * dx)
    cy = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * dx)
    gx = np.pad(T.Dxy * cy, 1, mode="edge")
    gy = np.pad(T.Dxy * cx, 1, mode="edge")
    cross = (gx[1:-1, 2:] - gx[1:-1, :-2]) / (2 * dx) + (
        gy[2:, 1:-1] - gy[:-2, 1:-1]
    ) / (2 * dx)

    return fx + fy + cross


def max_stable_dt_tensor(T, dx, safety: float = 0.2) -> float:
    """Stability limit using the largest eigenvalue of D anywhere.

    The safety factor is lower than the isotropic case because the cross
    terms are not covered by the simple diagonal bound.
    """
    return safety * dx**2 / (4.0 * T.max_eigenvalue)


def step_anisotropic(c, T, rho, dt, dx):
    """One forward-Euler step with tensor diffusion."""
    dcdt = tensor_divergence(c, T, dx) + rho * c * (1.0 - c)
    return np.clip(c + dt * dcdt, 0.0, 1.0)


def simulate_anisotropic(c0, T, rho, dx, days, dt=None,
                         record_every_days=None):
    """Run anisotropic growth forward. Mirrors `simulate`."""
    if dt is None:
        dt = max_stable_dt_tensor(T, dx)
    n_steps = int(np.ceil(days / dt))
    record_every = (
        max(1, int(round(record_every_days / dt))) if record_every_days else n_steps
    )

    c = c0.copy()
    times, frames = [0.0], [c.copy()]
    for i in range(1, n_steps + 1):
        c = step_anisotropic(c, T, rho, dt, dx)
        if i % record_every == 0 or i == n_steps:
            times.append(i * dt)
            frames.append(c.copy())
    return np.array(times), frames
