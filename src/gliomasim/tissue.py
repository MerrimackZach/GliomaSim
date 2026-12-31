"""Tissue maps and white-matter tract direction fields.

Real work would load a diffusion-tensor MRI scan here. For development we
generate synthetic tracts with the same structure: a white-matter mask and
a unit direction field saying which way fibres run at each point.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class DiffusionTensor:
    """Per-cell 2x2 symmetric diffusion tensor, stored component-wise."""

    Dxx: np.ndarray
    Dyy: np.ndarray
    Dxy: np.ndarray

    @property
    def max_eigenvalue(self) -> float:
        """Largest eigenvalue anywhere, used for the stability limit.

        For a symmetric 2x2 matrix the eigenvalues are
        (tr/2) +/- sqrt((tr/2)^2 - det).
        """
        tr_half = 0.5 * (self.Dxx + self.Dyy)
        det = self.Dxx * self.Dyy - self.Dxy**2
        disc = np.sqrt(np.maximum(tr_half**2 - det, 0.0))
        return float((tr_half + disc).max())


def build_tensor(white_mask, theta, D_grey=0.05, D_parallel=0.5,
                 D_perp=0.05, smooth_sigma=1.5):
    """Assemble a diffusion tensor field.

    white_mask : bool array, True where white matter
    theta      : fibre direction at each cell, radians from the x axis
    D_grey     : isotropic diffusion in grey matter, mm^2/day
    D_parallel : diffusion along fibres in white matter
    D_perp     : diffusion across fibres in white matter

    In white matter the tensor is built as

        D = D_perp * I + (D_parallel - D_perp) * (v outer v)

    where v = (cos theta, sin theta). That gives D_parallel along the
    fibre and D_perp in every perpendicular direction. Grey matter is
    isotropic, so its tensor is just D_grey * I.
    """
    vx, vy = np.cos(theta), np.sin(theta)
    aniso = D_parallel - D_perp

    Dxx = np.where(white_mask, D_perp + aniso * vx * vx, D_grey)
    Dyy = np.where(white_mask, D_perp + aniso * vy * vy, D_grey)
    Dxy = np.where(white_mask, aniso * vx * vy, 0.0)

    if smooth_sigma:
        # Smooth the tissue boundary. Sharp jumps in D create numerical
        # artefacts, and real tissue boundaries are not knife-edged.
        Dxx = ndimage.gaussian_filter(Dxx, smooth_sigma)
        Dyy = ndimage.gaussian_filter(Dyy, smooth_sigma)
        Dxy = ndimage.gaussian_filter(Dxy, smooth_sigma)

    return DiffusionTensor(Dxx, Dyy, Dxy)


def synthetic_tracts(grid, n_bands=3, band_width_mm=18.0, tilt_deg=20.0):
    """A stand-in for real DTI: parallel tilted white-matter bands.

    Returns (white_mask, theta). Replace this function with a DTI loader
    and nothing else in the model needs to change.
    """
    X, Y = grid.coords_mm()
    w, h = grid.extent_mm
    tilt = np.deg2rad(tilt_deg)

    # Distance along the direction perpendicular to the bands
    perp = -np.sin(tilt) * X + np.cos(tilt) * Y
    spacing = h / n_bands
    phase = np.mod(perp, spacing)
    white = np.abs(phase - spacing / 2) < band_width_mm / 2

    theta = np.full(grid.shape, tilt)
    return white, theta


def radial_tracts(grid, centre_mm=None):
    """Fibres running radially outward from a point, as a second test case."""
    X, Y = grid.coords_mm()
    if centre_mm is None:
        w, h = grid.extent_mm
        centre_mm = (w / 2, h / 2)
    theta = np.arctan2(Y - centre_mm[1], X - centre_mm[0])
    return np.ones(grid.shape, dtype=bool), theta
