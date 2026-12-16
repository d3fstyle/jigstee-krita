"""Classic AM halftone with multiple spot shapes (scalar + batched)."""

from __future__ import annotations

import math

import numpy as np

from .types import HalftoneShape

# Ellipse major/minor axis ratio (fixed).
_ELLIPSE_ASPECT = 2.0


def cell_jitter_angle_deg(cell_ix: int, cell_iy: int, jitter_deg: float) -> float:
    """Deterministic per-cell rotation in ``[-jitter_deg, +jitter_deg]``."""
    if jitter_deg <= 0:
        return 0.0
    # Integer mix → stable across runs / platforms for int32 indices.
    n = (np.int64(cell_ix) * np.int64(374761393) + np.int64(cell_iy) * np.int64(668265263)) & np.int64(
        0xFFFFFFFF
    )
    n = int(n)
    n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
    u = (n & 0xFFFFFF) / float(0xFFFFFF)
    return (u * 2.0 - 1.0) * float(jitter_deg)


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


def _sample_stamp(stamp: np.ndarray, dx: float, dy: float, coverage: float, cell: float) -> bool:
    """Map cell-local (dx,dy) into normalized stamp; nearest sample."""
    half = cell / 2.0
    scale = math.sqrt(coverage) * half
    if scale <= 1e-12:
        return False
    u = dx / scale
    v = dy / scale
    if abs(u) > 1.0 or abs(v) > 1.0:
        return False
    n = stamp.shape[0]
    # u,v in [-1,1] → [0, n-1]
    sx = int(round((u + 1.0) * 0.5 * (n - 1)))
    sy = int(round((v + 1.0) * 0.5 * (n - 1)))
    if sx < 0 or sy < 0 or sx >= n or sy >= n:
        return False
    return bool(stamp[sy, sx])


def _sample_stamp_batch(
    stamp: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    coverage: np.ndarray,
    cell: float,
) -> np.ndarray:
    half = cell / 2.0
    scale = np.sqrt(coverage) * half
    out = np.zeros(dx.shape, dtype=bool)
    valid = scale > 1e-12
    if not np.any(valid):
        return out
    u = np.zeros_like(dx)
    v = np.zeros_like(dy)
    u[valid] = dx[valid] / scale[valid]
    v[valid] = dy[valid] / scale[valid]
    inside = valid & (np.abs(u) <= 1.0) & (np.abs(v) <= 1.0)
    if not np.any(inside):
        return out
    n = stamp.shape[0]
    sx = np.rint((u[inside] + 1.0) * 0.5 * (n - 1)).astype(np.int32)
    sy = np.rint((v[inside] + 1.0) * 0.5 * (n - 1)).astype(np.int32)
    ok = (sx >= 0) & (sy >= 0) & (sx < n) & (sy < n)
    hits = np.zeros(np.count_nonzero(inside), dtype=bool)
    if np.any(ok):
        hits[ok] = stamp[sy[ok], sx[ok]]
    out[inside] = hits
    return out


def _apply_cell_jitter(
    dx: float,
    dy: float,
    cell_ix: int,
    cell_iy: int,
    jitter_deg: float,
) -> tuple[float, float]:
    ang = cell_jitter_angle_deg(cell_ix, cell_iy, jitter_deg)
    if ang == 0.0:
        return dx, dy
    rad = math.radians(ang)
    cos_j = math.cos(rad)
    sin_j = math.sin(rad)
    # Inverse rotate sample into stamp space.
    rx = dx * cos_j + dy * sin_j
    ry = -dx * sin_j + dy * cos_j
    return rx, ry


def _apply_cell_jitter_batch(
    dx: np.ndarray,
    dy: np.ndarray,
    cell_ix: np.ndarray,
    cell_iy: np.ndarray,
    jitter_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    if jitter_deg <= 0:
        return dx, dy
    # Vectorized deterministic angles.
    n = (cell_ix.astype(np.int64) * np.int64(374761393) + cell_iy.astype(np.int64) * np.int64(668265263)) & np.int64(
        0xFFFFFFFF
    )
    n = (n ^ (n >> 13)) * np.int64(1274126177) & np.int64(0xFFFFFFFF)
    u = (n & np.int64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)
    ang = (u * 2.0 - 1.0) * float(jitter_deg)
    rad = np.deg2rad(ang)
    cos_j = np.cos(rad)
    sin_j = np.sin(rad)
    rx = dx * cos_j + dy * sin_j
    ry = -dx * sin_j + dy * cos_j
    return rx, ry


def should_halftone_ink(
    x: float,
    y: float,
    coverage: float,
    cell_px: float,
    angle_deg: float,
    shape: HalftoneShape = "circle",
    stamp: np.ndarray | None = None,
    rotation_jitter_deg: float = 0.0,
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

    cell_ix = math.floor(rx / cell)
    cell_iy = math.floor(ry / cell)
    cx = ((rx % cell) + cell) % cell
    cy = ((ry % cell) + cell) % cell
    dx = cx - cell / 2.0
    dy = cy - cell / 2.0

    if shape == "custom":
        if stamp is None:
            return False
        jdx, jdy = _apply_cell_jitter(dx, dy, int(cell_ix), int(cell_iy), rotation_jitter_deg)
        return _sample_stamp(stamp, jdx, jdy, float(coverage), cell)

    return _shape_hit(dx, dy, float(coverage), cell, shape)


def should_halftone_ink_batch(
    xs: np.ndarray,
    ys: np.ndarray,
    coverage: np.ndarray,
    cell_px: float,
    angle_deg: float,
    shape: HalftoneShape = "circle",
    stamp: np.ndarray | None = None,
    rotation_jitter_deg: float = 0.0,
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
    cell_ix = np.floor(rx / cell).astype(np.int64)
    cell_iy = np.floor(ry / cell).astype(np.int64)
    cx = np.mod(rx, cell)
    cy = np.mod(ry, cell)
    # match JS ((rx % cell) + cell) % cell for negatives
    cx = np.mod(cx + cell, cell)
    cy = np.mod(cy + cell, cell)
    dx = cx - cell / 2.0
    dy = cy - cell / 2.0

    if shape == "custom":
        if stamp is None:
            out[mid] = False
            return out
        jdx, jdy = _apply_cell_jitter_batch(dx, dy, cell_ix, cell_iy, rotation_jitter_deg)
        out[mid] = _sample_stamp_batch(stamp, jdx, jdy, c, cell)
        return out

    out[mid] = _shape_hit_batch(dx, dy, c, cell, shape)
    return out
