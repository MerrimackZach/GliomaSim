"""Spatial domain for the tumour model."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Grid:
    """A uniform 2-D grid representing a slice of brain tissue.

    nx, ny : number of cells across and down
    dx     : physical size of one cell, in millimetres
    """

    nx: int = 200
    ny: int = 200
    dx: float = 0.5

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def extent_mm(self) -> tuple[float, float]:
        return (self.nx * self.dx, self.ny * self.dx)

    def zeros(self) -> np.ndarray:
        return np.zeros(self.shape, dtype=float)

    def coords_mm(self) -> tuple[np.ndarray, np.ndarray]:
        """Physical x and y coordinate of every cell centre, in mm."""
        x = (np.arange(self.nx) + 0.5) * self.dx
        y = (np.arange(self.ny) + 0.5) * self.dx
        return np.meshgrid(x, y)

    def seed_tumour(self, x_mm, y_mm, radius_mm, density=1.0) -> np.ndarray:
        """Return a density field with a solid disc of tumour cells."""
        X, Y = self.coords_mm()
        dist = np.sqrt((X - x_mm) ** 2 + (Y - y_mm) ** 2)
        c = self.zeros()
        c[dist <= radius_mm] = density
        return c
