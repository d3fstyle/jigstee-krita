"""Classic AM halftone with multiple spot shapes (scalar + batched)."""

from __future__ import annotations

import math

import numpy as np

from .types import HalftoneShape

# Ellipse major/minor axis ratio (fixed).
_ELLIPSE_ASPECT = 2.0


def _shape_hit(dx: float, dy: float, coverage: float, cell: float, shape: HalftoneShape) -> bool:
    """Return True if (dx, dy) from cell center is inside the spot for ``coverage``."""
    half = cell / 2.0
    if shape == "circle":
        dist = math.sqrt(dx * dx + dy * dy)
        max_r = half * math.sqrt(2.0)
        return dist <= math.sqrt(coverage) * max_r

    if shape == "ellipse":
        # Stretch X by aspect so spots are 2:1 ellipses aligned to rotated axes.
        dist = math.sqrt((dx / _ELLIPSE_ASPECT) ** 2 + dy * dy)
        max_r = math.sqrt((half / _ELLIPSE_ASPECT) ** 2 + half * half)
        return dist <= math.sqrt(coverage) * max_r

    if shape == "square":
        dist = max(abs(dx), abs(dy))
        max_r = half
        return dist <= math.sqrt(coverage) * max_r

    if shape == "diamond":
        dist = abs(dx) + abs(dy)
        max_r = cell  # corners of the cell
        return dist <= math.sqrt(coverage) * max_r

    # line — stripes; linear coverage (area ∝ width)
    dist = abs(dy)
    max_r = half
    return dist <= coverage * max_r


def _shape_hit_batch(
    dx: np.ndarray,
    dy: np.ndarray,
    coverage: np.ndarray,
    cell: float,
    shape: HalftoneShape,
) -> np.ndarray:
    half = cell / 2.0
    if shape == "circle":
        dist = np.sqrt(dx * dx + dy * dy)
        max_r = half * math.sqrt(2.0)
        return dist <= np.sqrt(coverage) * max_r

    if shape == "ellipse":
        dist = np.sqrt((dx / _ELLIPSE_ASPECT) ** 2 + dy * dy)
        max_r = math.sqrt((half / _ELLIPSE_ASPECT) ** 2 + half * half)
        return dist <= np.sqrt(coverage) * max_r

    if shape == "square":
        dist = np.maximum(np.abs(dx), np.abs(dy))
        max_r = half
        return dist <= np.sqrt(coverage) * max_r

    if shape == "diamond":
        dist = np.abs(dx) + np.abs(dy)
        max_r = cell
        return dist <= np.sqrt(coverage) * max_r

    dist = np.abs(dy)
    max_r = half
    return dist <= coverage * max_r


def should_halftone_ink(
    x: float,
    y: float,
    coverage: float,
    cell_px: float,
    angle_deg: float,
    shape: HalftoneShape = "circle",
) -> bool:
    if coverage <= 0:
        return False
    if coverage >= 1:
        return True

    cell = max(2.0, float(cell_px))
    angle = (angle_deg * math.pi) / 180.0
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    rx = x * cos_a + y * sin_a
    ry = -x * sin_a + y * cos_a

    cx = ((rx % cell) + cell) % cell
    cy = ((ry % cell) + cell) % cell
    dx = cx - cell / 2.0
    dy = cy - cell / 2.0
    return _shape_hit(dx, dy, float(coverage), cell, shape)


def should_halftone_ink_batch(
    xs: np.ndarray,
    ys: np.ndarray,
    coverage: np.ndarray,
    cell_px: float,
    angle_deg: float,
    shape: HalftoneShape = "circle",
) -> np.ndarray:
    """Vectorized AM; returns bool array aligned with inputs."""
    cov = np.asarray(coverage, dtype=np.float64)
    out = np.zeros(cov.shape, dtype=bool)
    out[cov >= 1.0] = True
    mid = (cov > 0.0) & (cov < 1.0)
    if not np.any(mid):
        return out

    cell = max(2.0, float(cell_px))
    angle = (angle_deg * math.pi) / 180.0
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    x = np.asarray(xs, dtype=np.float64)[mid]
    y = np.asarray(ys, dtype=np.float64)[mid]
    c = cov[mid]

    rx = x * cos_a + y * sin_a
    ry = -x * sin_a + y * cos_a
    cx = np.mod(rx, cell)
    cy = np.mod(ry, cell)
    # match JS ((rx % cell) + cell) % cell for negatives
    cx = np.mod(cx + cell, cell)
    cy = np.mod(cy + cell, cell)
    dx = cx - cell / 2.0
    dy = cy - cell / 2.0
    out[mid] = _shape_hit_batch(dx, dy, c, cell, shape)
    return out
