"""Two-phase pixel classification into ink labels (NumPy-vectorized)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .color_math import (
    best_two_color_mix,
    best_two_color_mix_batch,
    color_distance,
    nearest_palette_indices_batch,
    palette_to_array,
)
from .halftone import should_halftone_ink, should_halftone_ink_batch
from .ramp_thickness import edge_mask_from_thickness
from .types import HalftoneShape, Rgb

SOLID_DIST = 18.0
BLEND_SOLID_EPS = 0.04

KIND_EMPTY = 0
KIND_SOLID = 1
KIND_UNCERTAIN = 2
KIND_SOFT = 3
KIND_BLEND = 4


def nearest_palette_index(sample: Rgb, palette: list[Rgb]) -> tuple[int, float]:
    best_index = 0
    best_dist = float("inf")
    for i, color in enumerate(palette):
        d = color_distance(sample, color)
        if d < best_dist:
            best_dist = d
            best_index = i
    return best_index, best_dist


@dataclass
class AssignParams:
    alpha_threshold: int
    soft_alpha_cutoff: int
    solid_dist: float
    edge_max_width_px: float
    cell_px: list[float]
    angle_deg: list[float]
    shape: list[HalftoneShape]
    am_enabled: list[bool] | None = None
    custom_stamp: list[np.ndarray | None] | None = None
    rotation_jitter_deg: list[float] | None = None


ProgressCb = Callable[[str, int], None]


def _ink_allows_am(am_enabled: list[bool] | None, index: int) -> bool:
    if am_enabled is None or index < 0 or index >= len(am_enabled):
        return True
    return am_enabled[index]


def _am_enabled_array(am_enabled: list[bool] | None, k: int) -> np.ndarray:
    if am_enabled is None:
        return np.ones(k, dtype=bool)
    arr = np.ones(k, dtype=bool)
    for i in range(min(k, len(am_enabled))):
        arr[i] = bool(am_enabled[i])
    return arr


def _screen_for(
    params: AssignParams, ink: int
) -> tuple[float, float, HalftoneShape, np.ndarray | None, float]:
    cell = params.cell_px[ink] if 0 <= ink < len(params.cell_px) else 12.0
    angle = params.angle_deg[ink] if 0 <= ink < len(params.angle_deg) else 45.0
    shape: HalftoneShape = params.shape[ink] if 0 <= ink < len(params.shape) else "circle"
    stamp: np.ndarray | None = None
    if params.custom_stamp is not None and 0 <= ink < len(params.custom_stamp):
        stamp = params.custom_stamp[ink]
    jitter = 0.0
    if params.rotation_jitter_deg is not None and 0 <= ink < len(params.rotation_jitter_deg):
        jitter = float(params.rotation_jitter_deg[ink])
    return float(cell), float(angle), shape, stamp, jitter


def _halftone_batch_by_ink(
    xs: np.ndarray,
    ys: np.ndarray,
    coverage: np.ndarray,
    ink_indices: np.ndarray,
    params: AssignParams,
) -> np.ndarray:
    """AM hit per pixel using that pixel's ink screen params."""
    out = np.zeros(coverage.shape[0], dtype=bool)
    if coverage.size == 0:
        return out
    for ink in np.unique(ink_indices):
        ink_i = int(ink)
        sel = ink_indices == ink_i
        cell, angle, shape, stamp, jitter = _screen_for(params, ink_i)
        out[sel] = should_halftone_ink_batch(
            xs[sel],
            ys[sel],
            coverage[sel],
            cell,
            angle,
            shape,
            stamp=stamp,
            rotation_jitter_deg=jitter,
        )
    return out


def classify_into_maps_two_phase(
    pixels: np.ndarray,
    width: int,
    height: int,
    rgbs: list[Rgb],
    labels: np.ndarray,
    uncertain: np.ndarray,
    params: AssignParams,
    progress: ProgressCb | None = None,
) -> None:
    pixel_count = width * height
    flat = np.asarray(pixels, dtype=np.uint8).reshape(-1)
    rgba = flat.reshape(pixel_count, 4)
    rgb = rgba[:, :3].astype(np.float64)
    alpha = rgba[:, 3]

    if progress is not None:
        progress("classify", 10)

    palette = palette_to_array(rgbs).astype(np.float32)
    k = palette.shape[0]
    kinds = np.zeros(pixel_count, dtype=np.int8)
    idx_a = np.full(pixel_count, -1, dtype=np.int16)
    idx_b = np.full(pixel_count, -1, dtype=np.int16)
    coverage_or_t = np.zeros(pixel_count, dtype=np.float32)

    empty = alpha <= params.alpha_threshold
    soft = (~empty) & (alpha < params.soft_alpha_cutoff)
    opaque = (~empty) & (~soft)

    kinds[empty] = KIND_EMPTY
    rgb32 = rgb.astype(np.float32, copy=False)

    if np.any(soft):
        soft_idx = np.flatnonzero(soft)
        nearest, _ = nearest_palette_indices_batch(rgb32[soft_idx], palette)
        kinds[soft_idx] = KIND_SOFT
        idx_a[soft_idx] = nearest
        coverage_or_t[soft_idx] = (alpha[soft_idx] / 255.0).astype(np.float32)

    if progress is not None:
        progress("classify", 35)

    if np.any(opaque):
        op_idx = np.flatnonzero(opaque)
        op_rgb = rgb32[op_idx]
        # Exact / near-exact palette hits skip expensive pair search.
        nearest_all, dist_all = nearest_palette_indices_batch(op_rgb, palette)
        exact = dist_all <= 0.5
        if np.any(exact):
            ex_i = op_idx[exact]
            kinds[ex_i] = KIND_SOLID
            idx_a[ex_i] = nearest_all[exact]

        need_mix = ~exact
        if np.any(need_mix):
            mix_idx = op_idx[need_mix]
            mix_rgb = op_rgb[need_mix]
            mix_ok, mix_a, mix_b, mix_t = best_two_color_mix_batch(
                mix_rgb, palette, params.solid_dist
            )

            mid = mix_ok & (mix_t > BLEND_SOLID_EPS) & (mix_t < 1.0 - BLEND_SOLID_EPS)
            solid_a = mix_ok & (mix_t <= BLEND_SOLID_EPS)
            solid_b = mix_ok & ~mid & ~solid_a

            mid_i = mix_idx[mid]
            kinds[mid_i] = KIND_BLEND
            idx_a[mid_i] = mix_a[mid]
            idx_b[mid_i] = mix_b[mid]
            coverage_or_t[mid_i] = mix_t[mid]

            sa_i = mix_idx[solid_a]
            kinds[sa_i] = KIND_SOLID
            idx_a[sa_i] = mix_a[solid_a]

            sb_i = mix_idx[solid_b]
            kinds[sb_i] = KIND_SOLID
            idx_a[sb_i] = mix_b[solid_b]

            rest = ~mix_ok
            if np.any(rest):
                rest_i = mix_idx[rest]
                nearest = nearest_all[need_mix][rest]
                dist = dist_all[need_mix][rest]
                solid = dist <= params.solid_dist
                kinds[rest_i[solid]] = KIND_SOLID
                idx_a[rest_i[solid]] = nearest[solid]
                kinds[rest_i[~solid]] = KIND_UNCERTAIN
                idx_a[rest_i[~solid]] = nearest[~solid]

    soft_mask = (kinds == KIND_SOFT).astype(np.uint8)
    blend_mask = (kinds == KIND_BLEND).astype(np.uint8)

    if progress is not None:
        progress("edges", 50)

    soft_edge = edge_mask_from_thickness(soft_mask, width, height, params.edge_max_width_px)
    blend_edge = edge_mask_from_thickness(blend_mask, width, height, params.edge_max_width_px)

    if progress is not None:
        progress("resolve", 70)

    labels.fill(-1)
    uncertain.fill(0)

    solid_u = kinds == KIND_SOLID
    labels[solid_u] = idx_a[solid_u]

    unc = kinds == KIND_UNCERTAIN
    labels[unc] = idx_a[unc]
    uncertain[unc] = 1

    am_arr = _am_enabled_array(params.am_enabled, k)
    ys = np.arange(height, dtype=np.int32)
    xs = np.arange(width, dtype=np.int32)
    grid_x = np.tile(xs, height)
    grid_y = np.repeat(ys, width)

    soft_i = np.flatnonzero(kinds == KIND_SOFT)
    if soft_i.size:
        ink = idx_a[soft_i].astype(np.int32)
        cov = coverage_or_t[soft_i].astype(np.float64)
        thin = soft_edge[soft_i] == 1
        allow = am_arr[np.clip(ink, 0, k - 1)]
        snap = thin | ~allow
        keep = np.zeros(soft_i.shape[0], dtype=bool)
        keep[snap] = cov[snap] >= 0.5
        am_pixels = ~snap
        if np.any(am_pixels):
            hit = _halftone_batch_by_ink(
                grid_x[soft_i[am_pixels]],
                grid_y[soft_i[am_pixels]],
                cov[am_pixels],
                ink[am_pixels],
                params,
            )
            keep[am_pixels] = hit
        labels[soft_i[keep]] = ink[keep]

    blend_i = np.flatnonzero(kinds == KIND_BLEND)
    if blend_i.size:
        a_i = idx_a[blend_i].astype(np.int32)
        b_i = idx_b[blend_i].astype(np.int32)
        t = coverage_or_t[blend_i].astype(np.float64)
        thin = blend_edge[blend_i] == 1
        allow = am_arr[np.clip(a_i, 0, k - 1)] & am_arr[np.clip(b_i, 0, k - 1)]
        snap = thin | ~allow
        chosen = np.empty(blend_i.shape[0], dtype=np.int16)
        chosen[snap] = np.where(t[snap] < 0.5, a_i[snap], b_i[snap])
        am_pixels = ~snap
        if np.any(am_pixels):
            # Screen of deposited ink (b_i) decides the blend threshold.
            use_b = _halftone_batch_by_ink(
                grid_x[blend_i[am_pixels]],
                grid_y[blend_i[am_pixels]],
                t[am_pixels],
                b_i[am_pixels],
                params,
            )
            sub = np.where(use_b, b_i[am_pixels], a_i[am_pixels])
            chosen[am_pixels] = sub
        labels[blend_i] = chosen

    if progress is not None:
        progress("resolve", 80)


def classify_into_maps_two_phase_ref(
    pixels: np.ndarray,
    width: int,
    height: int,
    rgbs: list[Rgb],
    labels: np.ndarray,
    uncertain: np.ndarray,
    params: AssignParams,
) -> None:
    """Scalar reference path for parity tests (slow)."""
    pixel_count = width * height
    flat = np.asarray(pixels, dtype=np.uint8).reshape(-1)
    kinds = np.zeros(pixel_count, dtype=np.int8)
    idx_a = np.full(pixel_count, -1, dtype=np.int16)
    idx_b = np.full(pixel_count, -1, dtype=np.int16)
    coverage_or_t = np.zeros(pixel_count, dtype=np.float32)
    soft_mask = np.zeros(pixel_count, dtype=np.uint8)
    blend_mask = np.zeros(pixel_count, dtype=np.uint8)

    for p in range(pixel_count):
        i = p * 4
        a = int(flat[i + 3])
        if a <= params.alpha_threshold:
            kinds[p] = KIND_EMPTY
            continue
        sample = Rgb(r=int(flat[i]), g=int(flat[i + 1]), b=int(flat[i + 2]))
        if a < params.soft_alpha_cutoff:
            nearest, _ = nearest_palette_index(sample, rgbs)
            kinds[p] = KIND_SOFT
            idx_a[p] = nearest
            coverage_or_t[p] = a / 255.0
            soft_mask[p] = 1
            continue
        mix = best_two_color_mix(sample, rgbs, params.solid_dist)
        if mix is not None:
            if BLEND_SOLID_EPS < mix.t < 1.0 - BLEND_SOLID_EPS:
                kinds[p] = KIND_BLEND
                idx_a[p] = mix.a
                idx_b[p] = mix.b
                coverage_or_t[p] = mix.t
                blend_mask[p] = 1
            elif mix.t <= BLEND_SOLID_EPS:
                kinds[p] = KIND_SOLID
                idx_a[p] = mix.a
            else:
                kinds[p] = KIND_SOLID
                idx_a[p] = mix.b
            continue
        nearest, dist = nearest_palette_index(sample, rgbs)
        if dist <= params.solid_dist:
            kinds[p] = KIND_SOLID
            idx_a[p] = nearest
        else:
            kinds[p] = KIND_UNCERTAIN
            idx_a[p] = nearest

    soft_edge = edge_mask_from_thickness(soft_mask, width, height, params.edge_max_width_px)
    blend_edge = edge_mask_from_thickness(blend_mask, width, height, params.edge_max_width_px)

    for y in range(height):
        for x in range(width):
            p = y * width + x
            kind = int(kinds[p])
            if kind == KIND_EMPTY:
                labels[p] = -1
                continue
            if kind == KIND_SOLID:
                labels[p] = int(idx_a[p])
                continue
            if kind == KIND_UNCERTAIN:
                labels[p] = int(idx_a[p])
                uncertain[p] = 1
                continue
            if kind == KIND_SOFT:
                thin = soft_edge[p] == 1
                allow = _ink_allows_am(params.am_enabled, int(idx_a[p]))
                cov = float(coverage_or_t[p])
                ink = int(idx_a[p])
                if thin or not allow:
                    labels[p] = ink if cov >= 0.5 else -1
                else:
                    cell, angle, shape, stamp, jitter = _screen_for(params, ink)
                    hit = should_halftone_ink(
                        x, y, cov, cell, angle, shape, stamp=stamp, rotation_jitter_deg=jitter
                    )
                    labels[p] = ink if hit else -1
                continue
            thin = blend_edge[p] == 1
            a_i = int(idx_a[p])
            b_i = int(idx_b[p])
            t = float(coverage_or_t[p])
            allow = _ink_allows_am(params.am_enabled, a_i) and _ink_allows_am(params.am_enabled, b_i)
            if thin or not allow:
                labels[p] = a_i if t < 0.5 else b_i
            else:
                cell, angle, shape, stamp, jitter = _screen_for(params, b_i)
                hit = should_halftone_ink(
                    x, y, t, cell, angle, shape, stamp=stamp, rotation_jitter_deg=jitter
                )
                labels[p] = b_i if hit else a_i
