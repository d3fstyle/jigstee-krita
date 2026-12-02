"""Mask composite helpers for preview."""

from __future__ import annotations

import numpy as np

from .types import InkLayer, Rgb


def downsample_rgba(
    pixels: np.ndarray,
    width: int,
    height: int,
    max_edge: int = 2048,
) -> tuple[np.ndarray, int, int, float]:
    """Nearest-neighbor downsample of flat RGBA uint8. Returns (flat, w, h, scale)."""
    dw, dh, scale = display_size(width, height, max_edge)
    if dw == width and dh == height:
        return np.asarray(pixels, dtype=np.uint8).reshape(-1).copy(), width, height, 1.0
    src = np.asarray(pixels, dtype=np.uint8).reshape(height, width, 4)
    ys = (np.linspace(0, height - 1, dh)).astype(np.int32)
    xs = (np.linspace(0, width - 1, dw)).astype(np.int32)
    small = src[ys][:, xs]
    return small.reshape(-1).copy(), dw, dh, scale


def rgba_to_qimage_bgra(pixels: np.ndarray, width: int, height: int):
    """Build a contiguous BGRA buffer suitable for QImage ARGB32 (caller wraps)."""
    src = np.asarray(pixels, dtype=np.uint8).reshape(height, width, 4)
    bgra = np.empty_like(src)
    bgra[..., 0] = src[..., 2]
    bgra[..., 1] = src[..., 1]
    bgra[..., 2] = src[..., 0]
    bgra[..., 3] = src[..., 3]
    return np.ascontiguousarray(bgra)


def mask_to_rgba(mask: np.ndarray, rgba: Rgb, out: np.ndarray) -> None:
    n = mask.shape[0]
    for p in range(n):
        i = p * 4
        if mask[p] > 0:
            out[i] = rgba.r
            out[i + 1] = rgba.g
            out[i + 2] = rgba.b
            out[i + 3] = 255
        else:
            out[i : i + 4] = 0


def downsample_mask(src: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    dst = np.zeros(dst_w * dst_h, dtype=np.uint8)
    for y in range(dst_h):
        sy = min(src_h - 1, (y * src_h) // dst_h)
        for x in range(dst_w):
            sx = min(src_w - 1, (x * src_w) // dst_w)
            dst[y * dst_w + x] = src[sy * src_w + sx]
    return dst


def display_size(width: int, height: int, max_edge: int = 2048) -> tuple[int, int, float]:
    edge = max(width, height)
    if edge <= max_edge:
        return width, height, 1.0
    scale = max_edge / edge
    return max(1, int(round(width * scale))), max(1, int(round(height * scale))), scale


def composite_masks_to_rgba(layers: list[InkLayer], out: np.ndarray) -> None:
    out.fill(0)
    sorted_layers = sorted(layers, key=lambda layer: layer.order)
    for layer in sorted_layers:
        if not layer.visible:
            continue
        r, g, b = layer.rgba.r, layer.rgba.g, layer.rgba.b
        mask = np.asarray(layer.data).reshape(-1)
        for p in range(mask.shape[0]):
            if mask[p] == 0:
                continue
            i = p * 4
            out[i] = r
            out[i + 1] = g
            out[i + 2] = b
            out[i + 3] = 255


def composite_masks_region_to_rgba(
    layers: list[InkLayer],
    img_w: int,
    img_h: int,
    src_x: float,
    src_y: float,
    out_w: int,
    out_h: int,
    out: np.ndarray,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> None:
    out.fill(0)
    sorted_layers = [layer for layer in sorted(layers, key=lambda layer: layer.order) if layer.visible]
    if not sorted_layers:
        return

    for y in range(out_h):
        for x in range(out_w):
            sx = int(src_x + x * scale_x)
            sy = int(src_y + y * scale_y)
            if sx < 0 or sy < 0 or sx >= img_w or sy >= img_h:
                continue
            sp = sy * img_w + sx
            oi = (y * out_w + x) * 4
            for layer in sorted_layers:
                mask = np.asarray(layer.data).reshape(-1)
                if mask[sp] == 0:
                    continue
                out[oi] = layer.rgba.r
                out[oi + 1] = layer.rgba.g
                out[oi + 2] = layer.rgba.b
                out[oi + 3] = 255
