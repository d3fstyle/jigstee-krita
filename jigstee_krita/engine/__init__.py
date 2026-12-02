"""NumPy port of the Jigstee separation engine."""

from .pipeline import (
    PreTrapState,
    finish_from_pre_trap,
    run_extract_palette,
    run_separation,
    run_separation_with_cache,
    sort_ink_order_by_luminance,
    sort_palette_by_hue,
)
from .types import DEFAULT_SETTINGS, PaletteColor, SeparationResult, SeparationSettings

__all__ = [
    "DEFAULT_SETTINGS",
    "PaletteColor",
    "PreTrapState",
    "SeparationResult",
    "SeparationSettings",
    "finish_from_pre_trap",
    "run_extract_palette",
    "run_separation",
    "run_separation_with_cache",
    "sort_ink_order_by_luminance",
    "sort_palette_by_hue",
]
