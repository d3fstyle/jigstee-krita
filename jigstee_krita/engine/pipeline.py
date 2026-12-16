"""Full separation pipeline entry points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .assign import AssignParams, classify_into_maps_two_phase
from .cleanup import labels_to_ink_masks, majority_clean_uncertain
from .color_math import color_distance
from .custom_shape import try_load_svg_stamp
from .density_mask import build_key_mask
from .gap_fill import fill_uncovered_printable
from .palette import extract_palette, sort_ink_order_by_luminance, sort_palette_by_hue
from .trap import apply_stack_trapping, erode_mask
from .types import InkLayer, PaletteColor, Rgb, SeparationResult, SeparationSettings, lpi_to_cell_px

ProgressCb = Callable[[str, int], None]


@dataclass
class PreTrapState:
    """Masks after classify/key and before stack trap — reusable when only trap_px changes."""

    width: int
    height: int
    pixels: np.ndarray
    white: np.ndarray
    labels: np.ndarray
    ink_masks: list[np.ndarray]  # post key-density, pre trap
    ordered_palette: list[PaletteColor]
    rgbs: list[Rgb]
    alpha_threshold: int


def run_extract_palette(
    pixels: np.ndarray,
    merge_threshold: float,
    max_colors: int,
    progress: ProgressCb | None = None,
) -> list[PaletteColor]:
    if progress is not None:
        progress("palette", 5)
    palette = extract_palette(pixels, merge_threshold, max_colors)
    if progress is not None:
        progress("palette", 100)
    return palette


def _build_layers(
    width: int,
    height: int,
    white: np.ndarray,
    ink_masks: list[np.ndarray],
    ordered_palette: list[PaletteColor],
) -> SeparationResult:
    layers: list[InkLayer] = [
        InkLayer(
            id="white-base",
            kind="white-base",
            name="White base",
            rgba=Rgb(r=255, g=255, b=255),
            order=0,
            data=white,
        ),
        *[
            InkLayer(
                id=f"ink-{color.id}",
                kind="ink",
                color_id=color.id,
                name=color.label,
                rgba=Rgb(r=color.rgb.r, g=color.rgb.g, b=color.rgb.b),
                order=idx + 1,
                data=ink_masks[idx],
            )
            for idx, color in enumerate(ordered_palette)
        ],
    ]
    return SeparationResult(width=width, height=height, layers=layers)


def finish_from_pre_trap(
    pre_trap: PreTrapState,
    trap_px: float,
    progress: ProgressCb | None = None,
) -> SeparationResult:
    """Re-run trap + gap fill from a cached pre-trap state (fast path)."""

    def report(stage: str, pct: int) -> None:
        if progress is not None:
            progress(stage, max(0, min(100, pct)))

    report("trap", 40)
    ink_masks = [m.copy() for m in pre_trap.ink_masks]
    apply_stack_trapping(ink_masks, pre_trap.width, pre_trap.height, trap_px, pre_trap.white)
    report("gapfill", 80)
    fill_uncovered_printable(
        pre_trap.pixels,
        ink_masks,
        pre_trap.rgbs,
        pre_trap.alpha_threshold,
        pre_trap.labels,
    )
    report("done", 100)
    return _build_layers(
        pre_trap.width,
        pre_trap.height,
        pre_trap.white,
        ink_masks,
        pre_trap.ordered_palette,
    )


def run_separation(
    pixels: np.ndarray,
    width: int,
    height: int,
    palette: list[PaletteColor],
    ink_order: list[str],
    settings: SeparationSettings,
    progress: ProgressCb | None = None,
) -> SeparationResult:
    result, _pre = run_separation_with_cache(
        pixels, width, height, palette, ink_order, settings, progress=progress
    )
    return result


def run_separation_with_cache(
    pixels: np.ndarray,
    width: int,
    height: int,
    palette: list[PaletteColor],
    ink_order: list[str],
    settings: SeparationSettings,
    progress: ProgressCb | None = None,
) -> tuple[SeparationResult, PreTrapState | None]:
    """Full separation; also returns PreTrapState for trap-only reuse."""

    def report(stage: str, pct: int) -> None:
        if progress is not None:
            progress(stage, max(0, min(100, pct)))

    by_id = {p.id: p for p in palette}
    ordered_palette = [by_id[ink_id] for ink_id in ink_order if ink_id in by_id]

    if not ordered_palette:
        return SeparationResult(width=width, height=height, layers=[]), None

    pixel_count = width * height
    flat = pixels.reshape(-1)
    rgbs = [c.rgb for c in ordered_palette]
    white = np.zeros(pixel_count, dtype=np.uint8)
    labels = np.full(pixel_count, -1, dtype=np.int16)
    uncertain = np.zeros(pixel_count, dtype=np.uint8)

    alpha_threshold = settings.alpha_threshold
    soft_alpha_cutoff = settings.soft_alpha_cutoff
    solid_dist = settings.solid_dist

    report("underbase", 2)
    alpha = flat[3::4]
    white[alpha > alpha_threshold] = 255
    if settings.white_choke_px > 0:
        erode_mask(white, width, height, settings.white_choke_px)

    dpi = settings.document_dpi
    cell_px = [lpi_to_cell_px(c.lpi, dpi) for c in ordered_palette]
    angles = [c.angle_deg for c in ordered_palette]
    shapes = [c.shape for c in ordered_palette]
    am_enabled = [c.am_enabled for c in ordered_palette]
    custom_stamp: list[np.ndarray | None] = []
    rotation_jitter: list[float] = []
    for color in ordered_palette:
        stamp = None
        if color.shape == "custom":
            stamp = try_load_svg_stamp(color.custom_shape_path)
        custom_stamp.append(stamp)
        jitter = float(color.rotation_jitter_deg) if color.shape == "custom" else 0.0
        rotation_jitter.append(max(0.0, min(180.0, jitter)))

    classify_into_maps_two_phase(
        pixels,
        width,
        height,
        rgbs,
        labels,
        uncertain,
        AssignParams(
            alpha_threshold=alpha_threshold,
            soft_alpha_cutoff=soft_alpha_cutoff,
            solid_dist=solid_dist,
            edge_max_width_px=settings.edge_max_width_px,
            cell_px=cell_px,
            angle_deg=angles,
            shape=shapes,
            am_enabled=am_enabled,
            custom_stamp=custom_stamp,
            rotation_jitter_deg=rotation_jitter,
        ),
        progress=progress,
    )

    report("cleanup", 82)
    majority_clean_uncertain(labels, uncertain, width, height)
    ink_masks = labels_to_ink_masks(labels, len(ordered_palette), pixel_count)

    key_index = len(ordered_palette) - 1
    if len(ordered_palette) > 1:
        report("key", 88)
        density_key = build_key_mask(
            pixels,
            width,
            height,
            rgbs[key_index],
            alpha_threshold,
            settings.ink_density_threshold,
        )
        key_mask = ink_masks[key_index]
        key_rgb = rgbs[key_index]
        key_from_label = labels == key_index
        key_mask[:] = 0
        key_mask[key_from_label] = 255
        soft = flat[3::4] >= soft_alpha_cutoff
        density_hit = (density_key > 0) & soft & ~key_from_label
        dens_idx = np.flatnonzero(density_hit)
        for p in dens_idx:
            i = int(p) * 4
            sample = Rgb(r=int(flat[i]), g=int(flat[i + 1]), b=int(flat[i + 2]))
            if color_distance(sample, key_rgb) <= solid_dist:
                key_mask[p] = 255

    pre_trap = PreTrapState(
        width=width,
        height=height,
        pixels=pixels,
        white=white,
        labels=labels,
        ink_masks=[m.copy() for m in ink_masks],
        ordered_palette=list(ordered_palette),
        rgbs=list(rgbs),
        alpha_threshold=alpha_threshold,
    )

    report("trap", 92)
    apply_stack_trapping(ink_masks, width, height, settings.trap_px, white)
    report("gapfill", 96)
    fill_uncovered_printable(pixels, ink_masks, rgbs, alpha_threshold, labels)

    result = _build_layers(width, height, white, ink_masks, ordered_palette)
    report("done", 100)
    return result, pre_trap


__all__ = [
    "PreTrapState",
    "finish_from_pre_trap",
    "run_extract_palette",
    "run_separation",
    "run_separation_with_cache",
    "sort_ink_order_by_luminance",
    "sort_palette_by_hue",
]
