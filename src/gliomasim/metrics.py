"""Summary measures taken from a tumour density field."""

import numpy as np

DETECTION_THRESHOLD = 0.5  # density visible as tumour on imaging


def burden(c: np.ndarray, dx: float) -> float:
    """Total tumour cell content, in cell-equivalent mm^2."""
    return float(c.sum() * dx * dx)


def visible_area(c: np.ndarray, dx: float, threshold=DETECTION_THRESHOLD) -> float:
    """Area above the imaging threshold, mm^2."""
    return float((c >= threshold).sum() * dx * dx)


def equivalent_radius(c: np.ndarray, dx: float, threshold=DETECTION_THRESHOLD) -> float:
    """Radius of a circle with the same visible area, mm."""
    return float(np.sqrt(visible_area(c, dx, threshold) / np.pi))
