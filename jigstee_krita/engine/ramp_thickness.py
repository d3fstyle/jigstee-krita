"""Chamfer distance transform for soft-ramp thickness / edge snap."""

from __future__ import annotations

import numpy as np

INF = 1e9
ORTH = 3
DIAG = 4

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def wrap(fn):
            return fn

        if args and callable(args[0]) and not kwargs:
            return args[0]
        return wrap


@njit(cache=True)
def _chamfer_numba(flat: np.ndarray, width: int, height: int) -> np.ndarray:
    n = width * height
    dt = np.empty(n, dtype=np.float32)
    for p in range(n):
        dt[p] = 0.0 if flat[p] == 0 else INF

    for y in range(height):
        for x in range(width):
            p = y * width + x
            if flat[p] == 0:
                continue
            best = dt[p]
            if x > 0:
                best = min(best, dt[p - 1] + ORTH)
            else:
                best = min(best, float(ORTH))
            if y > 0:
                best = min(best, dt[p - width] + ORTH)
            else:
                best = min(best, float(ORTH))
            if x > 0 and y > 0:
                best = min(best, dt[p - width - 1] + DIAG)
            if x + 1 < width and y > 0:
                best = min(best, dt[p - width + 1] + DIAG)
            dt[p] = best

    for y in range(height - 1, -1, -1):
        for x in range(width - 1, -1, -1):
            p = y * width + x
            if flat[p] == 0:
                continue
            best = dt[p]
            if x + 1 < width:
                best = min(best, dt[p + 1] + ORTH)
            else:
                best = min(best, float(ORTH))
            if y + 1 < height:
                best = min(best, dt[p + width] + ORTH)
            else:
                best = min(best, float(ORTH))
            if x + 1 < width and y + 1 < height:
                best = min(best, dt[p + width + 1] + DIAG)
            if x > 0 and y + 1 < height:
                best = min(best, dt[p + width - 1] + DIAG)
            dt[p] = best
    return dt


def chamfer_distance_transform(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Two-pass chamfer DT; foreground → distance to nearest background."""
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1)
    if _HAS_NUMBA:
        return _chamfer_numba(flat, width, height)

    n = width * height
    dt = np.empty(n, dtype=np.float32)
    dt[:] = np.where(flat == 0, 0.0, INF)

    for y in range(height):
        for x in range(width):
            p = y * width + x
            if flat[p] == 0:
                continue
            best = float(dt[p])
            best = min(best, (float(dt[p - 1]) if x > 0 else 0.0) + ORTH)
            best = min(best, (float(dt[p - width]) if y > 0 else 0.0) + ORTH)
            best = min(best, (float(dt[p - width - 1]) if x > 0 and y > 0 else 0.0) + DIAG)
            best = min(best, (float(dt[p - width + 1]) if x + 1 < width and y > 0 else 0.0) + DIAG)
            if x == 0:
                best = min(best, float(ORTH))
            if y == 0:
                best = min(best, float(ORTH))
            dt[p] = best

    for y in range(height - 1, -1, -1):
        for x in range(width - 1, -1, -1):
            p = y * width + x
            if flat[p] == 0:
                continue
            best = float(dt[p])
            best = min(best, (float(dt[p + 1]) if x + 1 < width else 0.0) + ORTH)
            best = min(best, (float(dt[p + width]) if y + 1 < height else 0.0) + ORTH)
            best = min(
                best,
                (float(dt[p + width + 1]) if x + 1 < width and y + 1 < height else 0.0) + DIAG,
            )
            best = min(
                best,
                (float(dt[p + width - 1]) if x > 0 and y + 1 < height else 0.0) + DIAG,
            )
            if x == width - 1:
                best = min(best, float(ORTH))
            if y == height - 1:
                best = min(best, float(ORTH))
            dt[p] = best

    return dt


def chamfer_to_pixel_dist(chamfer: float) -> float:
    return chamfer / ORTH


def local_thickness_px(chamfer_dt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    flat = mask.reshape(-1)
    out = np.zeros(chamfer_dt.shape[0], dtype=np.float32)
    fg = flat != 0
    out[fg] = 2.0 * (chamfer_dt[fg] / ORTH)
    return out


@njit(cache=True)
def _edge_mask_numba(
    flat: np.ndarray,
    thickness: np.ndarray,
    width: int,
    height: int,
    edge_max_width_px: float,
) -> np.ndarray:
    n = width * height
    edge = np.zeros(n, dtype=np.uint8)
    visited = np.zeros(n, dtype=np.uint8)
    max_finite = 1e8
    stack = np.empty(n, dtype=np.int32)
    component = np.empty(n, dtype=np.int32)

    for start in range(n):
        if flat[start] == 0 or visited[start] != 0:
            continue
        sp = 0
        stack[sp] = start
        sp += 1
        visited[start] = 1
        comp_len = 0
        max_thickness = 0.0

        while sp > 0:
            sp -= 1
            p = stack[sp]
            component[comp_len] = p
            comp_len += 1
            t = thickness[p]
            if t == t and t < max_finite and t > max_thickness:
                max_thickness = t

            x = p % width
            y = (p - x) // width
            if x > 0:
                npix = p - 1
                if flat[npix] != 0 and visited[npix] == 0:
                    visited[npix] = 1
                    stack[sp] = npix
                    sp += 1
            if x + 1 < width:
                npix = p + 1
                if flat[npix] != 0 and visited[npix] == 0:
                    visited[npix] = 1
                    stack[sp] = npix
                    sp += 1
            if y > 0:
                npix = p - width
                if flat[npix] != 0 and visited[npix] == 0:
                    visited[npix] = 1
                    stack[sp] = npix
                    sp += 1
            if y + 1 < height:
                npix = p + width
                if flat[npix] != 0 and visited[npix] == 0:
                    visited[npix] = 1
                    stack[sp] = npix
                    sp += 1

        if max_thickness <= 0 or max_thickness > max_finite / 2:
            continue
        if max_thickness > edge_max_width_px:
            continue
        for i in range(comp_len):
            edge[component[i]] = 1

    return edge


def edge_mask_from_thickness(
    mask: np.ndarray,
    width: int,
    height: int,
    edge_max_width_px: float,
) -> np.ndarray:
    n = width * height
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1)
    dt = chamfer_distance_transform(flat, width, height)
    thickness = local_thickness_px(dt, flat)

    if _HAS_NUMBA:
        return _edge_mask_numba(flat, thickness, width, height, float(edge_max_width_px))

    edge = np.zeros(n, dtype=np.uint8)
    visited = np.zeros(n, dtype=np.uint8)
    max_finite = 1e8

    for start in range(n):
        if flat[start] == 0 or visited[start] != 0:
            continue

        stack = [start]
        visited[start] = 1
        component: list[int] = []
        max_thickness = 0.0

        while stack:
            p = stack.pop()
            component.append(p)
            t = float(thickness[p])
            if math_isfinite(t) and t < max_finite and t > max_thickness:
                max_thickness = t

            x = p % width
            y = (p - x) // width
            neighbors = (
                p - 1 if x > 0 else -1,
                p + 1 if x + 1 < width else -1,
                p - width if y > 0 else -1,
                p + width if y + 1 < height else -1,
            )
            for npix in neighbors:
                if npix < 0 or flat[npix] == 0 or visited[npix] != 0:
                    continue
                visited[npix] = 1
                stack.append(npix)

        if max_thickness <= 0 or max_thickness > max_finite / 2:
            continue
        if max_thickness > edge_max_width_px:
            continue
        for p in component:
            edge[p] = 1

    return edge


def math_isfinite(v: float) -> bool:
    return v == v and abs(v) != float("inf")


def is_thin_ramp_pixel(edge_mask: np.ndarray, p: int) -> bool:
    return int(edge_mask[p]) == 1
