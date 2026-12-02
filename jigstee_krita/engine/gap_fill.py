"""Seal uncovered printable pixels after trap."""

from __future__ import annotations

import numpy as np

from .color_math import nearest_palette_indices_batch, palette_to_array
from .types import Rgb


def fill_uncovered_printable(
    pixels: np.ndarray,
    ink_masks: list[np.ndarray],
    rgbs: list[Rgb],
    alpha_threshold: int,
    labels: np.ndarray | None = None,
) -> None:
    if not ink_masks or not rgbs:
        return

    flat = np.asarray(pixels, dtype=np.uint8).reshape(-1)
    n = ink_masks[0].shape[0]
    rgba = flat.reshape(n, 4)
    alpha = rgba[:, 3]

    covered = np.zeros(n, dtype=bool)
    for m in ink_masks:
        covered |= np.asarray(m).reshape(-1) > 0

    need = (alpha > alpha_threshold) & (~covered)
    if labels is not None:
        need &= np.asarray(labels).reshape(-1) >= 0
    if not np.any(need):
        return

    idx = np.flatnonzero(need)
    rgb = rgba[idx, :3].astype(np.float32)
    palette = palette_to_array(rgbs).astype(np.float32)
    nearest, _ = nearest_palette_indices_batch(rgb, palette)
    for ink_i in range(len(ink_masks)):
        hit = nearest == ink_i
        if np.any(hit):
            ink_masks[ink_i][idx[hit]] = 255
