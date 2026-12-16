"""Auto palette extraction and merge helpers."""

from __future__ import annotations

import math
import uuid

import numpy as np

from .color_math import (
    color_distance,
    is_near_black,
    is_near_white,
    luminance,
    parse_rgb_key,
    rgb_key,
    rgb_to_hex,
    rgb_to_hsl,
)
from .types import DEFAULT_LPI, PaletteColor, Rgb, default_angle_for_index

MAX_PALETTE_COLORS = 10
PALETTE_SOLID_MIN_ALPHA = 250
PALETTE_FALLBACK_MIN_ALPHA = 16


def _make_id() -> str:
    return str(uuid.uuid4())


def _sample_rgb(flat: np.ndarray, i: int, a: int) -> Rgb:
    if a >= 255:
        return Rgb(r=int(flat[i]), g=int(flat[i + 1]), b=int(flat[i + 2]))
    if a <= 0:
        return Rgb(r=0, g=0, b=0)
    return Rgb(
        r=min(255, int(round((int(flat[i]) * 255) / a))),
        g=min(255, int(round((int(flat[i + 1]) * 255) / a))),
        b=min(255, int(round((int(flat[i + 2]) * 255) / a))),
    )


def _count_colors(pixels: np.ndarray, min_alpha: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    flat = pixels.reshape(-1)
    for i in range(0, flat.shape[0], 4):
        a = int(flat[i + 3])
        if a < min_alpha:
            continue
        rgb = _sample_rgb(flat, i, a)
        key = rgb_key(rgb.r, rgb.g, rgb.b)
        counts[key] = counts.get(key, 0) + 1
    return counts


def extract_palette(
    pixels: np.ndarray,
    merge_threshold: float,
    max_colors: int = MAX_PALETTE_COLORS,
    min_alpha: int = PALETTE_SOLID_MIN_ALPHA,
) -> list[PaletteColor]:
    target = max(1, min(MAX_PALETTE_COLORS, int(round(max_colors))))

    counts = _count_colors(pixels, min_alpha)
    if not counts and min_alpha > PALETTE_FALLBACK_MIN_ALPHA:
        counts = _count_colors(pixels, PALETTE_FALLBACK_MIN_ALPHA)

    entries = sorted(
        ({"rgb": parse_rgb_key(key), "count": count} for key, count in counts.items()),
        key=lambda e: e["count"],
        reverse=True,
    )

    clusters: list[dict] = []
    for entry in entries:
        best_idx = -1
        best_dist = float("inf")
        for i, cluster in enumerate(clusters):
            d = color_distance(entry["rgb"], cluster["center"])
            if d < best_dist:
                best_dist = d
                best_idx = i
        if best_idx >= 0 and best_dist <= merge_threshold:
            clusters[best_idx]["count"] += entry["count"]
        else:
            clusters.append({"center": entry["rgb"], "count": entry["count"]})

    while len(clusters) > target:
        small_idx = min(range(len(clusters)), key=lambda i: clusters[i]["count"])
        small = clusters[small_idx]
        best_idx = -1
        best_score = float("inf")
        for i, cluster in enumerate(clusters):
            if i == small_idx:
                continue
            d = color_distance(small["center"], cluster["center"])
            score = d / (1.0 + math.log10(1.0 + cluster["count"]))
            if score < best_score:
                best_score = score
                best_idx = i
        if best_idx < 0:
            break
        clusters[best_idx]["count"] += small["count"]
        del clusters[small_idx]

    clusters.sort(key=lambda c: c["count"], reverse=True)
    kept = clusters[:target]

    palette: list[PaletteColor] = []
    for index, cluster in enumerate(kept):
        rgb: Rgb = cluster["center"]
        palette.append(
            PaletteColor(
                id=_make_id(),
                rgb=rgb,
                label="Black" if is_near_black(rgb) else f"Color {index + 1} ({rgb_to_hex(rgb)})",
                lpi=DEFAULT_LPI,
                angle_deg=default_angle_for_index(index),
                shape="circle",
                am_enabled=True,
            )
        )
    return apply_staggered_screen_angles(sort_palette_by_hue(palette))


def apply_staggered_screen_angles(palette: list[PaletteColor]) -> list[PaletteColor]:
    """Re-assign default staggered angles by palette index (preserves LPI/shape/AM)."""
    for index, color in enumerate(palette):
        color.angle_deg = default_angle_for_index(index)
    return palette


def sort_palette_by_hue(palette: list[PaletteColor]) -> list[PaletteColor]:
    whites: list[PaletteColor] = []
    blacks: list[PaletteColor] = []
    rest: list[PaletteColor] = []
    for color in palette:
        if is_near_black(color.rgb):
            blacks.append(color)
        elif is_near_white(color.rgb):
            whites.append(color)
        else:
            rest.append(color)

    def hue_key(c: PaletteColor) -> tuple[float, float, float]:
        h, s, l = rgb_to_hsl(c.rgb)
        return (h, -s, l)

    rest.sort(key=hue_key)
    return [*whites, *rest, *blacks]


def sort_ink_order_by_luminance(palette: list[PaletteColor]) -> list[str]:
    ordered = sorted(
        palette,
        key=lambda c: (1 if is_near_black(c.rgb) else 0, -luminance(c.rgb)),
    )
    return [c.id for c in ordered]


def merge_palette_colors(palette: list[PaletteColor], ids_to_merge: list[str]) -> list[PaletteColor]:
    if len(ids_to_merge) < 2:
        return palette
    id_set = set(ids_to_merge)
    to_merge = [c for c in palette if c.id in id_set]
    rest = [c for c in palette if c.id not in id_set]
    if len(to_merge) < 2:
        return palette

    n = len(to_merge)
    rgb = Rgb(
        r=round(sum(c.rgb.r for c in to_merge) / n),
        g=round(sum(c.rgb.g for c in to_merge) / n),
        b=round(sum(c.rgb.b for c in to_merge) / n),
    )
    donor = to_merge[0]
    merged = PaletteColor(
        id=_make_id(),
        rgb=rgb,
        label="Black" if is_near_black(rgb) else f"Merged ({rgb_to_hex(rgb)})",
        lpi=donor.lpi,
        angle_deg=donor.angle_deg,
        shape=donor.shape,
        am_enabled=donor.am_enabled,
        custom_shape_path=donor.custom_shape_path,
        rotation_jitter_deg=donor.rotation_jitter_deg,
    )
    return sort_palette_by_hue([*rest, merged])


def merge_palette_colors_keeping(
    palette: list[PaletteColor],
    ids_to_merge: list[str],
    keeper_id: str,
) -> tuple[list[PaletteColor], PaletteColor] | None:
    if len(ids_to_merge) < 2 or keeper_id not in ids_to_merge:
        return None
    id_set = set(ids_to_merge)
    to_merge = [c for c in palette if c.id in id_set]
    rest = [c for c in palette if c.id not in id_set]
    if len(to_merge) < 2:
        return None
    keeper = next((c for c in to_merge if c.id == keeper_id), None)
    if keeper is None:
        return None
    merged = PaletteColor(
        id=_make_id(),
        rgb=Rgb(r=keeper.rgb.r, g=keeper.rgb.g, b=keeper.rgb.b),
        label=keeper.label,
        lpi=keeper.lpi,
        angle_deg=keeper.angle_deg,
        shape=keeper.shape,
        am_enabled=keeper.am_enabled,
        custom_shape_path=keeper.custom_shape_path,
        rotation_jitter_deg=keeper.rotation_jitter_deg,
    )
    return sort_palette_by_hue([*rest, merged]), merged
