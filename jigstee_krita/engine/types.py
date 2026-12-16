"""Shared types and default separation settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Rgb:
    r: int
    g: int
    b: int


HalftoneShape = Literal["circle", "ellipse", "square", "line", "diamond", "custom"]

DEFAULT_SCREEN_ANGLES: tuple[float, ...] = (15.0, 45.0, 75.0, 0.0, 30.0, 60.0)
DEFAULT_LPI = 45.0


def default_angle_for_index(index: int) -> float:
    """Staggered screen angle for a new ink at ``index`` (anti-moiré defaults)."""
    return DEFAULT_SCREEN_ANGLES[index % len(DEFAULT_SCREEN_ANGLES)]


def lpi_to_cell_px(lpi: float, dpi: float) -> float:
    """Convert lines-per-inch to AM cell size in pixels."""
    safe_lpi = max(1e-6, float(lpi))
    safe_dpi = max(1.0, float(dpi))
    return max(2.0, safe_dpi / safe_lpi)


@dataclass
class PaletteColor:
    id: str
    rgb: Rgb
    label: str
    locked: bool = False
    lpi: float = DEFAULT_LPI
    angle_deg: float = 45.0
    shape: HalftoneShape = "circle"
    am_enabled: bool = True
    custom_shape_path: str | None = None
    rotation_jitter_deg: float = 0.0


PaletteMode = Literal["auto", "manual"]


@dataclass
class SeparationSettings:
    """Trap / classification knobs; per-ink screen lives on ``PaletteColor``."""

    trap_px: float = 1.0
    white_choke_px: float = 1.0
    document_dpi: float = 300.0
    alpha_threshold: int = 8
    merge_threshold: float = 28.0
    max_colors: int = 6
    edge_max_width_px: float = 2.0
    solid_dist: float = 18.0
    soft_alpha_cutoff: int = 250
    ink_density_threshold: float = 0.5


DEFAULT_SETTINGS = SeparationSettings()

LayerKind = Literal["white-base", "ink"]


@dataclass
class InkLayer:
    id: str
    kind: LayerKind
    name: str
    rgba: Rgb
    order: int
    data: object  # np.ndarray uint8 length w*h
    visible: bool = True
    color_id: str | None = None


@dataclass
class SeparationResult:
    width: int
    height: int
    layers: list[InkLayer]
