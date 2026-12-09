"""Read/write active Krita paint layers for separation plates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine.color_math import rgb_to_hex
from .engine.types import InkLayer, Rgb, SeparationResult

try:
    from krita import Krita  # type: ignore
except ImportError:  # pragma: no cover - outside Krita
    Krita = None  # type: ignore


@dataclass
class TargetLayerInfo:
    width: int
    height: int
    pixels_rgba: np.ndarray  # uint8 flat length w*h*4
    node_name: str
    dpi: float = 300.0


def _require_krita():
    if Krita is None:
        raise RuntimeError("Krita Python API is not available outside Krita.")
    return Krita.instance()


def read_active_paint_layer() -> TargetLayerInfo:
    """Read projection pixels of the active paint layer as RGBA uint8."""
    app = _require_krita()
    doc = app.activeDocument()
    if doc is None:
        raise RuntimeError("No active document.")

    node = doc.activeNode()
    if node is None:
        raise RuntimeError("No active layer.")

    node_type = node.type()
    if node_type != "paintlayer":
        raise RuntimeError(f"Active layer type '{node_type}' is not supported. Select a paint layer.")

    width = doc.width()
    height = doc.height()
    raw = node.projectionPixelData(0, 0, width, height)
    if raw is None:
        raise RuntimeError("Could not read layer pixel data.")

    bgra = np.frombuffer(bytes(raw), dtype=np.uint8)
    if bgra.size != width * height * 4:
        raise RuntimeError(
            f"Unexpected pixel buffer size {bgra.size}; expected {width * height * 4} (U8 RGBA)."
        )

    bgra = bgra.reshape(height, width, 4)
    rgba = np.empty_like(bgra)
    rgba[..., 0] = bgra[..., 2]
    rgba[..., 1] = bgra[..., 1]
    rgba[..., 2] = bgra[..., 0]
    rgba[..., 3] = bgra[..., 3]

    dpi = 300.0
    try:
        resolution = float(doc.resolution())
        if resolution > 0:
            dpi = resolution
    except Exception:  # noqa: BLE001
        dpi = 300.0

    return TargetLayerInfo(
        width=width,
        height=height,
        pixels_rgba=rgba.reshape(-1),
        node_name=node.name(),
        dpi=dpi,
    )


def coverage_sorted_plates(result: SeparationResult) -> list[tuple[str, Rgb, np.ndarray]]:
    """
    Return plates sorted for Krita stack write (bottom → top).

    Index 00 is top of stack = least coverage. White base included.
    """
    plates: list[tuple[Rgb, np.ndarray, int]] = []
    for layer in result.layers:
        mask = np.asarray(layer.data, dtype=np.uint8).reshape(-1)
        cov = int(np.count_nonzero(mask))
        plates.append((layer.rgba, mask, cov))

    # ascending coverage → index 00 at top; reverse for bottom→top creation order
    plates.sort(key=lambda item: (item[2], rgb_to_hex(item[0])))
    named: list[tuple[str, Rgb, np.ndarray]] = []
    for top_index, (rgb, mask, _cov) in enumerate(plates):
        name = f"{top_index:02d}_{rgb_to_hex(rgb)}"
        named.append((name, rgb, mask))

    # Bottom = most coverage (last in ascending list).
    return list(reversed(named))


def _mask_to_bgra_bytes(mask: np.ndarray, rgb: Rgb, width: int, height: int) -> bytes:
    flat = mask.reshape(-1)
    out = np.zeros((height, width, 4), dtype=np.uint8)
    on = flat.reshape(height, width) > 0
    out[on, 0] = rgb.b
    out[on, 1] = rgb.g
    out[on, 2] = rgb.r
    out[on, 3] = 255
    return out.tobytes()


def write_separation_group(result: SeparationResult, group_name: str = "Jigstee Separation") -> None:
    """Create a group above the active node with coverage-sorted named plates."""
    from PyQt6.QtCore import QByteArray

    app = _require_krita()
    doc = app.activeDocument()
    if doc is None:
        raise RuntimeError("No active document.")

    target = doc.activeNode()
    if target is None:
        raise RuntimeError("No active layer.")

    parent = target.parentNode()
    if parent is None:
        parent = doc.rootNode()

    group = doc.createGroupLayer(group_name)
    # Insert above target: after target in sibling list when possible.
    try:
        parent.addChildNode(group, target)
    except Exception:
        parent.addChildNode(group, None)

    plates = coverage_sorted_plates(result)
    # Add bottom → top so least-coverage (00) ends visually on top if Krita stacks
    # last-added above previous children. LibKis typically places new child above `aboveNode`.
    above = None
    for name, rgb, mask in plates:
        layer = doc.createNode(name, "paintlayer")
        payload = _mask_to_bgra_bytes(mask, rgb, result.width, result.height)
        layer.setPixelData(QByteArray(payload), 0, 0, result.width, result.height)
        group.addChildNode(layer, above)
        above = layer

    doc.refreshProjection()


def layer_name_for_plate(index_from_top: int, rgb: Rgb) -> str:
    return f"{index_from_top:02d}_{rgb_to_hex(rgb)}"
