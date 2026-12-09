#!/usr/bin/env python3
"""Benchmark separation stages. Run from repo root with venv active."""

from __future__ import annotations

import time

import numpy as np

from jigstee_krita.engine import assign, ramp_thickness, trap
from jigstee_krita.engine.pipeline import run_separation_with_cache
from jigstee_krita.engine.types import DEFAULT_SETTINGS, PaletteColor, Rgb, SeparationSettings, lpi_to_cell_px


def make_image(w: int, h: int, k: int = 4) -> tuple[np.ndarray, list[PaletteColor], list[str]]:
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    palette: list[PaletteColor] = []
    for i in range(k):
        x0, x1 = i * w // k, (i + 1) * w // k
        rgb = (40 + i * 40, 20, 200 - i * 30)
        pixels[:, x0:x1, 0] = rgb[0]
        pixels[:, x0:x1, 1] = rgb[1]
        pixels[:, x0:x1, 2] = rgb[2]
        pixels[:, x0:x1, 3] = 255
        palette.append(PaletteColor(id=str(i), rgb=Rgb(*rgb), label=f"c{i}"))
    return pixels.reshape(-1), palette, [str(i) for i in range(k)]


def main() -> None:
    try:
        import numba  # noqa: F401

        print("numba: available")
    except ImportError:
        print("numba: MISSING (chamfer/dilate will be slow)")

    settings = SeparationSettings(
        **{**DEFAULT_SETTINGS.__dict__, "trap_px": 1, "white_choke_px": 1, "document_dpi": 300}
    )

    for w, h in ((512, 512), (1024, 1024), (2048, 2048)):
        flat, palette, order = make_image(w, h)
        rgbs = [c.rgb for c in palette]
        # warmup
        run_separation_with_cache(flat, w, h, palette, order, settings)

        labels = np.full(w * h, -1, dtype=np.int16)
        uncertain = np.zeros(w * h, dtype=np.uint8)
        cells = [lpi_to_cell_px(c.lpi, settings.document_dpi) for c in palette]
        t0 = time.perf_counter()
        assign.classify_into_maps_two_phase(
            flat,
            w,
            h,
            rgbs,
            labels,
            uncertain,
            assign.AssignParams(
                alpha_threshold=settings.alpha_threshold,
                soft_alpha_cutoff=settings.soft_alpha_cutoff,
                solid_dist=settings.solid_dist,
                edge_max_width_px=settings.edge_max_width_px,
                cell_px=cells,
                angle_deg=[c.angle_deg for c in palette],
                shape=[c.shape for c in palette],
                am_enabled=[True] * len(rgbs),
            ),
        )
        t_class = time.perf_counter() - t0

        mask = (labels >= 0).astype(np.uint8)
        t0 = time.perf_counter()
        ramp_thickness.edge_mask_from_thickness(mask, w, h, 2)
        t_edge = time.perf_counter() - t0

        data = ((labels == 0).astype(np.uint8) * 255).copy()
        t0 = time.perf_counter()
        trap.dilate_ink_mask(data, w, h, 1)
        t_dilate = time.perf_counter() - t0

        t0 = time.perf_counter()
        run_separation_with_cache(flat, w, h, palette, order, settings)
        t_full = time.perf_counter() - t0

        print(
            f"{w}x{h}: classify={t_class:.2f}s edges={t_edge:.2f}s "
            f"dilate={t_dilate:.2f}s full={t_full:.2f}s"
        )


if __name__ == "__main__":
    main()
