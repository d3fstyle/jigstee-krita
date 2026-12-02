"""Classic AM circular halftone (scalar + batched)."""

from __future__ import annotations

import math

import numpy as np


def should_halftone_ink(
    x: float,
    y: float,
    coverage: float,
    frequency: float,
    angle_deg: float,
) -> bool:
    if coverage <= 0:
        return False
    if coverage >= 1:
        return True

    cell = max(2.0, float(frequency))
    angle = (angle_deg * math.pi) / 180.0
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    rx = x * cos_a + y * sin_a
    ry = -x * sin_a + y * cos_a

    cx = ((rx % cell) + cell) % cell
    cy = ((ry % cell) + cell) % cell
    dx = cx - cell / 2.0
    dy = cy - cell / 2.0
    dist = math.sqrt(dx * dx + dy * dy)

    max_r = (cell / 2.0) * math.sqrt(2.0)
    radius = math.sqrt(coverage) * max_r
    return dist <= radius


def should_halftone_ink_batch(
    xs: np.ndarray,
    ys: np.ndarray,
    coverage: np.ndarray,
    frequency: float,
    angle_deg: float,
) -> np.ndarray:
    """Vectorized AM; returns bool array aligned with inputs."""
    cov = np.asarray(coverage, dtype=np.float64)
    out = np.zeros(cov.shape, dtype=bool)
    out[cov >= 1.0] = True
    mid = (cov > 0.0) & (cov < 1.0)
    if not np.any(mid):
        return out

    cell = max(2.0, float(frequency))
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
    dist = np.sqrt(dx * dx + dy * dy)
    max_r = (cell / 2.0) * math.sqrt(2.0)
    radius = np.sqrt(c) * max_r
    out[mid] = dist <= radius
    return out
