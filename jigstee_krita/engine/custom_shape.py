"""Load and normalize custom SVG stamps for AM halftone spots."""

from __future__ import annotations

from pathlib import Path

import numpy as np

STAMP_SIZE = 1024
# Keep a thin empty margin so rotated spots don't clip stamp edges harshly.
_FIT_MARGIN = 0.04

_stamp_cache: dict[tuple[str, int, int], np.ndarray] = {}


class CustomShapeError(ValueError):
    """Raised when an SVG cannot be turned into a usable stamp."""


def clear_stamp_cache() -> None:
    _stamp_cache.clear()


def normalize_stamp(mask: np.ndarray, size: int = STAMP_SIZE) -> np.ndarray:
    """Fit non-empty silhouette into a square boolean stamp of ``size``."""
    src = np.asarray(mask, dtype=bool)
    if src.ndim != 2:
        raise CustomShapeError("Stamp mask must be 2D")
    if not np.any(src):
        raise CustomShapeError("Custom shape is empty (no filled pixels)")

    ys, xs = np.nonzero(src)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = src[y0:y1, x0:x1]
    ch, cw = crop.shape
    inner = max(1, int(round(size * (1.0 - 2.0 * _FIT_MARGIN))))
    scale = min(inner / max(1, ch), inner / max(1, cw))
    nh = max(1, int(round(ch * scale)))
    nw = max(1, int(round(cw * scale)))

    # Nearest resize without extra deps.
    yy = (np.arange(nh) * ch / nh).astype(np.int32)
    xx = (np.arange(nw) * cw / nw).astype(np.int32)
    resized = crop[yy[:, None], xx[None, :]]

    out = np.zeros((size, size), dtype=bool)
    y_off = (size - nh) // 2
    x_off = (size - nw) // 2
    out[y_off : y_off + nh, x_off : x_off + nw] = resized
    if not np.any(out):
        raise CustomShapeError("Custom shape is empty after normalization")
    return out


def stamp_from_alpha(alpha: np.ndarray, threshold: int = 128, size: int = STAMP_SIZE) -> np.ndarray:
    """Build a normalized stamp from an 8-bit alpha (or luma) image."""
    arr = np.asarray(alpha)
    if arr.ndim == 3:
        # Prefer alpha channel if present; else max RGB.
        if arr.shape[2] >= 4:
            arr = arr[:, :, 3]
        else:
            arr = arr.max(axis=2)
    mask = np.asarray(arr) >= threshold
    return normalize_stamp(mask, size=size)


def _rasterize_svg_qt(path: Path, size: int) -> np.ndarray:
    try:
        from PyQt6.QtCore import QByteArray, Qt
        from PyQt6.QtGui import QImage, QPainter
        from PyQt6.QtSvg import QSvgRenderer
    except ImportError as exc:  # pragma: no cover - environment without Qt
        raise CustomShapeError("PyQt6 QtSvg is required to load SVG stamps") from exc

    data = path.read_bytes()
    renderer = QSvgRenderer(QByteArray(data))
    if not renderer.isValid():
        raise CustomShapeError(f"Invalid SVG: {path}")

    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        renderer.render(painter)
    finally:
        painter.end()

    # Copy to numpy: ARGB32 premultiplied as bytes BGRA on little-endian.
    ptr = image.bits()
    if ptr is None:
        raise CustomShapeError(f"Failed to rasterize SVG: {path}")
    ptr.setsize(image.sizeInBytes())
    buf = np.frombuffer(ptr, dtype=np.uint8).reshape(size, size, 4).copy()
    alpha = buf[:, :, 3]
    return stamp_from_alpha(alpha, size=size)


def load_svg_stamp(path: str | Path, size: int = STAMP_SIZE, *, use_cache: bool = True) -> np.ndarray:
    """Rasterize ``path`` to a normalized boolean stamp of ``size``×``size``."""
    p = Path(path)
    if not p.is_file():
        raise CustomShapeError(f"SVG not found: {p}")

    try:
        st = p.stat()
        key = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
    except OSError as exc:
        raise CustomShapeError(f"Cannot read SVG: {p}") from exc

    if use_cache and key in _stamp_cache:
        return _stamp_cache[key]

    stamp = _rasterize_svg_qt(p, size)
    if use_cache:
        _stamp_cache[key] = stamp
    return stamp


def try_load_svg_stamp(path: str | Path | None, size: int = STAMP_SIZE) -> np.ndarray | None:
    """Return stamp or ``None`` if path missing / unloadable."""
    if not path:
        return None
    try:
        return load_svg_stamp(path, size=size)
    except CustomShapeError:
        return None
