"""Stack choke + trap dilation."""

from __future__ import annotations

import math

import numpy as np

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
def _dilate_numba(
    data: np.ndarray,
    src: np.ndarray,
    width: int,
    height: int,
    r: int,
    printable: np.ndarray,
    has_printable: bool,
) -> None:
    for y in range(height):
        for x in range(width):
            p = y * width + x
            if src[p] > 0:
                continue
            if has_printable and printable[p] == 0:
                continue
            found = False
            for dy in range(-r, r + 1):
                if found:
                    break
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy > r * r:
                        continue
                    nx = x + dx
                    ny = y + dy
                    if nx < 0 or ny < 0 or nx >= width or ny >= height:
                        continue
                    if src[ny * width + nx] > 0:
                        found = True
                        break
            if found:
                data[p] = 255


def dilate_ink_mask(
    data: np.ndarray,
    width: int,
    height: int,
    radius: float,
    printable_mask: np.ndarray | None = None,
    scratch: np.ndarray | None = None,
) -> None:
    if radius <= 0:
        return

    src = scratch if scratch is not None and scratch.shape == data.shape else np.empty_like(data)
    src[:] = data
    r = int(math.ceil(radius))

    if _HAS_NUMBA:
        printable = (
            np.asarray(printable_mask, dtype=np.uint8).reshape(-1)
            if printable_mask is not None
            else np.zeros(0, dtype=np.uint8)
        )
        _dilate_numba(data, src, width, height, r, printable, printable_mask is not None)
        return

    for y in range(height):
        for x in range(width):
            p = y * width + x
            if src[p] > 0:
                continue
            if printable_mask is not None and printable_mask[p] == 0:
                continue

            found = False
            for dy in range(-r, r + 1):
                if found:
                    break
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy > r * r:
                        continue
                    nx, ny = x + dx, y + dy
                    if nx < 0 or ny < 0 or nx >= width or ny >= height:
                        continue
                    if src[ny * width + nx] > 0:
                        found = True
                        break
            if found:
                data[p] = 255


def erode_mask(
    data: np.ndarray,
    width: int,
    height: int,
    radius: float,
) -> None:
    """Morphological erode via padded invert→dilate→invert (in-place).

    Padding treats out-of-bounds as empty so solid full-frame masks still shrink
    at the canvas border (needed for white-base choke).
    """
    if radius <= 0:
        return
    r = int(math.ceil(radius))
    pw, ph = width + 2 * r, height + 2 * r
    padded = np.zeros((ph, pw), dtype=np.uint8)
    padded[r : r + height, r : r + width] = np.asarray(data, dtype=np.uint8).reshape(height, width)
    inv = np.where(padded > 0, np.uint8(0), np.uint8(255)).reshape(-1)
    dilate_ink_mask(inv, pw, ph, radius)
    eroded = np.where(inv.reshape(ph, pw) > 0, np.uint8(0), np.uint8(255))
    data[:] = eroded[r : r + height, r : r + width].reshape(-1)


def _or_into(dst: np.ndarray, src: np.ndarray) -> None:
    dst[src > 0] = 255


def apply_stack_trapping(
    layers_bottom_to_top: list[np.ndarray],
    width: int,
    height: int,
    trap_px: float,
    printable_mask: np.ndarray | None = None,
) -> None:
    n = len(layers_bottom_to_top)
    if n == 0:
        return

    top = layers_bottom_to_top[n - 1]
    above_union = top.copy()
    scratch = np.empty_like(top)
    halo = np.empty_like(top)

    for i in range(n - 2, -1, -1):
        color = layers_bottom_to_top[i]
        color[(above_union > 0) & (color > 0)] = 0

        if trap_px > 0:
            halo[:] = above_union
            dilate_ink_mask(halo, width, height, trap_px, printable_mask, scratch)

            original = color.copy()
            dilate_ink_mask(color, width, height, trap_px, printable_mask, scratch)
            newly = (original == 0) & (color > 0) & (halo == 0)
            color[newly] = 0

        _or_into(above_union, color)
