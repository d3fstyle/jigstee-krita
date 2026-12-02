"""Soft density → hard key-plate mask."""

from __future__ import annotations

import numpy as np

from .color_math import color_distance, luminance
from .types import Rgb

INK_DENSITY_THRESHOLD = 0.5
INK_AFFINITY_RADIUS = 90.0


def ink_affinity(sample: Rgb, target: Rgb) -> float:
    d = color_distance(sample, target)
    return max(0.0, 1.0 - d / INK_AFFINITY_RADIUS)


def pixel_ink_density(sample: Rgb, alpha: int, target: Rgb, alpha_threshold: int) -> float:
    if alpha <= alpha_threshold:
        return 0.0
    darkness = 1.0 - luminance(sample)
    affinity = ink_affinity(sample, target)
    return darkness * affinity * (alpha / 255.0)


def build_ink_mask_from_density(
    pixels: np.ndarray,
    width: int,
    height: int,
    target: Rgb,
    alpha_threshold: int,
    threshold: float = INK_DENSITY_THRESHOLD,
) -> np.ndarray:
    flat = np.asarray(pixels, dtype=np.uint8).reshape(-1)
    rgba = flat.reshape(width * height, 4).astype(np.float32)
    rgb = rgba[:, :3]
    alpha = rgba[:, 3]
    mask = np.zeros(width * height, dtype=np.uint8)

    alive = alpha > alpha_threshold
    if not np.any(alive):
        return mask

    sub = rgb[alive]
    # darkness = 1 - luma
    luma = (0.2126 * sub[:, 0] + 0.7152 * sub[:, 1] + 0.0722 * sub[:, 2]) / 255.0
    darkness = 1.0 - luma
    target_arr = np.array([[target.r, target.g, target.b]], dtype=np.float32)
    delta = sub - target_arr
    dist = np.sqrt(np.sum(delta * delta, axis=1))
    affinity = np.maximum(0.0, 1.0 - dist / INK_AFFINITY_RADIUS)
    density = darkness * affinity * (alpha[alive] / 255.0)
    hit = density >= threshold
    alive_idx = np.flatnonzero(alive)
    mask[alive_idx[hit]] = 255
    return mask


def build_key_mask(
    pixels: np.ndarray,
    width: int,
    height: int,
    key_rgb: Rgb,
    alpha_threshold: int,
    threshold: float = INK_DENSITY_THRESHOLD,
) -> np.ndarray:
    return build_ink_mask_from_density(pixels, width, height, key_rgb, alpha_threshold, threshold)
