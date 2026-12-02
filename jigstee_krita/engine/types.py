"""Shared types and default separation settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Rgb:
    r: int
    g: int
    b: int


@dataclass
class PaletteColor:
    id: str
    rgb: Rgb
    label: str
    locked: bool = False


PaletteMode = Literal["auto", "manual"]


@dataclass
class SeparationSettings:
    """Halftone / trap / classification knobs (mirrors web defaults)."""

    frequency: float = 12.0
    angle_deg: float = 45.0
    trap_px: float = 1.0
    alpha_threshold: int = 8
    merge_threshold: float = 28.0
    max_colors: int = 6
    edge_max_width_px: float = 2.0
    solid_dist: float = 18.0
    soft_alpha_cutoff: int = 250
    ink_density_threshold: float = 0.5
    am_disabled_color_ids: list[str] = field(default_factory=list)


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
