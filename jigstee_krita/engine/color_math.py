"""Color distance, luminance, and two-color mix helpers."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from .types import Rgb


def rgb_key(r: int, g: int, b: int) -> str:
    return f"{r},{g},{b}"


def parse_rgb_key(key: str) -> Rgb:
    r, g, b = (int(p) for p in key.split(","))
    return Rgb(r=r, g=g, b=b)


def color_distance(a: Rgb, b: Rgb) -> float:
    dr = a.r - b.r
    dg = a.g - b.g
    db = a.b - b.b
    return math.sqrt(dr * dr + dg * dg + db * db)


def luminance(c: Rgb) -> float:
    return (0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b) / 255.0


def is_near_black(c: Rgb, threshold: int = 40) -> bool:
    return c.r <= threshold and c.g <= threshold and c.b <= threshold


def is_near_white(c: Rgb, threshold: int = 240) -> bool:
    return c.r >= threshold and c.g >= threshold and c.b >= threshold


def rgb_to_hex(c: Rgb) -> str:
    return f"#{c.r:02x}{c.g:02x}{c.b:02x}"


def clamp_byte(n: float) -> int:
    return max(0, min(255, int(round(n))))


def rgb_to_hsl(c: Rgb) -> tuple[float, float, float]:
    r, g, b = c.r / 255.0, c.g / 255.0, c.b / 255.0
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    l = (max_c + min_c) / 2.0
    if max_c == min_c:
        return 0.0, 0.0, l
    d = max_c - min_c
    s = d / (2.0 - max_c - min_c) if l > 0.5 else d / (max_c + min_c)
    if max_c == r:
        h = ((g - b) / d + (6.0 if g < b else 0.0)) / 6.0
    elif max_c == g:
        h = ((b - r) / d + 2.0) / 6.0
    else:
        h = ((r - g) / d + 4.0) / 6.0
    return h * 360.0, s, l


class TwoColorMix(NamedTuple):
    a: int
    b: int
    t: float
    error: float


def best_two_color_mix(sample: Rgb, palette: list[Rgb], solid_max_dist: float) -> TwoColorMix | None:
    best: TwoColorMix | None = None
    for i in range(len(palette)):
        for j in range(i + 1, len(palette)):
            ca, cb = palette[i], palette[j]
            abx = cb.r - ca.r
            aby = cb.g - ca.g
            abz = cb.b - ca.b
            ab_len2 = abx * abx + aby * aby + abz * abz
            if ab_len2 < 1:
                continue
            apx = sample.r - ca.r
            apy = sample.g - ca.g
            apz = sample.b - ca.b
            t = (apx * abx + apy * aby + apz * abz) / ab_len2
            t = max(0.0, min(1.0, t))
            mix = Rgb(
                r=int(ca.r + abx * t),
                g=int(ca.g + aby * t),
                b=int(ca.b + abz * t),
            )
            error = color_distance(sample, mix)
            if best is None or error < best.error:
                best = TwoColorMix(a=i, b=j, t=t, error=error)
    if best is None or best.error > solid_max_dist * 2.5:
        return None
    return best


def palette_to_array(palette: list[Rgb]) -> np.ndarray:
    return np.array([[c.r, c.g, c.b] for c in palette], dtype=np.float64)


def nearest_palette_indices_batch(rgb: np.ndarray, palette: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """rgb (N,3), palette (K,3) → nearest index (N,), distance (N,)."""
    # (N,1,3) - (1,K,3) → (N,K)
    delta = rgb[:, None, :] - palette[None, :, :]
    dist = np.sqrt(np.sum(delta * delta, axis=2))
    idx = np.argmin(dist, axis=1).astype(np.int16)
    return idx, dist[np.arange(rgb.shape[0]), idx]


def best_two_color_mix_batch(
    rgb: np.ndarray,
    palette: np.ndarray,
    solid_max_dist: float,
    chunk_size: int = 65536,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Batch two-color mix for rgb (N,3), processed in chunks to limit peak memory.

    Returns (valid, a, b, t) arrays length N. valid=False when no pair within budget.
    """
    n = rgb.shape[0]
    k = palette.shape[0]
    valid = np.zeros(n, dtype=bool)
    out_a = np.zeros(n, dtype=np.int16)
    out_b = np.zeros(n, dtype=np.int16)
    out_t = np.zeros(n, dtype=np.float32)
    if n == 0 or k < 2:
        return valid, out_a, out_b, out_t

    pairs: list[tuple[int, int]] = []
    ab = []
    ab_len2 = []
    for i in range(k):
        for j in range(i + 1, k):
            vec = palette[j] - palette[i]
            length = float(np.dot(vec, vec))
            if length < 1.0:
                continue
            pairs.append((i, j))
            ab.append(vec)
            ab_len2.append(length)

    if not pairs:
        return valid, out_a, out_b, out_t

    ab_arr = np.asarray(ab, dtype=np.float32)  # (P,3)
    len2 = np.asarray(ab_len2, dtype=np.float32)  # (P,)
    ca = palette[[p[0] for p in pairs]].astype(np.float32)  # (P,3)
    pair_a = np.array([p[0] for p in pairs], dtype=np.int16)
    pair_b = np.array([p[1] for p in pairs], dtype=np.int16)
    budget = float(solid_max_dist * 2.5)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        chunk = rgb[start:end].astype(np.float32, copy=False)
        ap = chunk[:, None, :] - ca[None, :, :]
        t = np.sum(ap * ab_arr[None, :, :], axis=2) / len2[None, :]
        np.clip(t, 0.0, 1.0, out=t)
        mix = ca[None, :, :] + ab_arr[None, :, :] * t[:, :, None]
        err = np.sqrt(np.sum((chunk[:, None, :] - mix) ** 2, axis=2))
        best = np.argmin(err, axis=1)
        rows = np.arange(end - start)
        best_err = err[rows, best]
        ok = best_err <= budget
        abs_idx = np.flatnonzero(ok) + start
        valid[abs_idx] = True
        out_a[abs_idx] = pair_a[best[ok]]
        out_b[abs_idx] = pair_b[best[ok]]
        out_t[abs_idx] = t[rows, best][ok]

    return valid, out_a, out_b, out_t

