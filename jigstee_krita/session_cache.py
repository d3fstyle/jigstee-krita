"""Session fingerprints and dirty detection for separation cache reuse."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .engine.pipeline import PreTrapState
from .engine.types import PaletteColor, SeparationResult, SeparationSettings

DirtyKind = Literal["none", "trap_only", "classify"]


def _custom_shape_fp(color: PaletteColor) -> str:
    """Path + file identity so edits on disk invalidate classify cache."""
    path = color.custom_shape_path or ""
    jitter = float(color.rotation_jitter_deg)
    if not path:
        return f"svg=|jit={jitter}"
    try:
        st = Path(path).stat()
        ident = f"{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        ident = "missing"
    return f"svg={path}:{ident}|jit={jitter}"


def _ink_screen_fp(color: PaletteColor) -> str:
    rgb = color.rgb
    return (
        f"{rgb.r},{rgb.g},{rgb.b}"
        f"|lpi={color.lpi}|ang={color.angle_deg}|sh={color.shape}|am={int(color.am_enabled)}"
        f"|{_custom_shape_fp(color)}"
    )


def palette_fingerprint(palette: list[PaletteColor], ink_order: list[str]) -> str:
    by_id = {c.id: c for c in palette}
    parts: list[str] = []
    for ink_id in ink_order:
        color = by_id.get(ink_id)
        if color is None:
            parts.append(f"{ink_id}:missing")
            continue
        parts.append(f"{ink_id}:{_ink_screen_fp(color)}")
    # Include any palette members not in ink_order so merges/removes invalidate.
    extras = sorted(c.id for c in palette if c.id not in set(ink_order))
    for ink_id in extras:
        color = by_id[ink_id]
        parts.append(f"extra:{ink_id}:{_ink_screen_fp(color)}")
    return "|".join(parts)


def classify_fingerprint(
    settings: SeparationSettings,
    palette: list[PaletteColor],
    ink_order: list[str],
) -> str:
    return (
        f"e={settings.edge_max_width_px}|s={settings.solid_dist}|"
        f"soft={settings.soft_alpha_cutoff}|alpha={settings.alpha_threshold}|"
        f"dens={settings.ink_density_threshold}|choke={settings.white_choke_px}|"
        f"dpi={settings.document_dpi}|pal={palette_fingerprint(palette, ink_order)}"
    )


def trap_fingerprint(settings: SeparationSettings) -> str:
    return f"trap={settings.trap_px}"


def settings_fingerprint(
    settings: SeparationSettings,
    palette: list[PaletteColor],
    ink_order: list[str],
) -> str:
    return f"{classify_fingerprint(settings, palette, ink_order)}|{trap_fingerprint(settings)}"


def diff_settings(
    applied: SeparationSettings | None,
    applied_palette_fp: str | None,
    current: SeparationSettings,
    palette: list[PaletteColor],
    ink_order: list[str],
) -> DirtyKind:
    """Return how much work is needed to sync cache to current UI settings."""
    if applied is None or applied_palette_fp is None:
        return "classify"

    cur_pal = palette_fingerprint(palette, ink_order)
    if cur_pal != applied_palette_fp:
        return "classify"

    cur_classify = classify_fingerprint(current, palette, ink_order)
    app_classify = classify_fingerprint(applied, palette, ink_order)
    if cur_classify != app_classify:
        return "classify"

    if trap_fingerprint(current) != trap_fingerprint(applied):
        return "trap_only"

    return "none"


@dataclass
class SessionCache:
    result: SeparationResult | None = None
    pre_trap: PreTrapState | None = None
    settings: SeparationSettings | None = None
    palette_fp: str | None = None

    def clear(self) -> None:
        self.result = None
        self.pre_trap = None
        self.settings = None
        self.palette_fp = None

    def store(
        self,
        result: SeparationResult,
        pre_trap: PreTrapState | None,
        settings: SeparationSettings,
        palette: list[PaletteColor],
        ink_order: list[str],
    ) -> None:
        self.result = result
        self.pre_trap = pre_trap
        self.settings = settings
        self.palette_fp = palette_fingerprint(palette, ink_order)

    def dirty(
        self,
        current: SeparationSettings,
        palette: list[PaletteColor],
        ink_order: list[str],
    ) -> DirtyKind:
        return diff_settings(self.settings, self.palette_fp, current, palette, ink_order)
