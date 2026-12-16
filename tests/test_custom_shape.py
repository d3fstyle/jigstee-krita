"""Custom SVG stamp normalize + AM hit-test (synthetic stamps, no Qt required)."""

from __future__ import annotations

import numpy as np
import pytest

from jigstee_krita.engine.custom_shape import CustomShapeError, normalize_stamp, stamp_from_alpha
from jigstee_krita.engine.halftone import (
    cell_jitter_angle_deg,
    should_halftone_ink,
    should_halftone_ink_batch,
)


def _diamond_stamp(size: int = 64) -> np.ndarray:
    """Synthetic diamond (Manhattan disk) fitted into a stamp."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = (size - 1) / 2.0
    mask = (np.abs(xx - cx) + np.abs(yy - cy)) <= size * 0.35
    return normalize_stamp(mask, size=size)


def test_normalize_stamp_centers_and_nonempty():
    raw = np.zeros((40, 80), dtype=bool)
    raw[10:30, 20:60] = True
    stamp = normalize_stamp(raw, size=128)
    assert stamp.shape == (128, 128)
    assert stamp.dtype == bool
    assert np.any(stamp)
    # Roughly centered.
    ys, xs = np.nonzero(stamp)
    assert abs(ys.mean() - 63.5) < 8
    assert abs(xs.mean() - 63.5) < 8


def test_normalize_empty_raises():
    with pytest.raises(CustomShapeError):
        normalize_stamp(np.zeros((16, 16), dtype=bool))


def test_stamp_from_alpha():
    alpha = np.zeros((32, 32), dtype=np.uint8)
    alpha[8:24, 8:24] = 255
    stamp = stamp_from_alpha(alpha, size=64)
    assert stamp.shape == (64, 64)
    assert np.any(stamp)


def test_custom_center_hits_more_than_corner():
    stamp = _diamond_stamp(64)
    cell = 20.0
    center = should_halftone_ink(cell / 2, cell / 2, 0.35, cell, 0, "custom", stamp=stamp)
    corner = should_halftone_ink(0.0, 0.0, 0.35, cell, 0, "custom", stamp=stamp)
    assert center is True
    assert corner is False


def test_custom_sqrt_coverage_grows():
    stamp = _diamond_stamp(64)
    cell = 24.0
    x = cell / 2 + 4.0
    y = cell / 2
    low = should_halftone_ink(x, y, 0.05, cell, 0, "custom", stamp=stamp)
    high = should_halftone_ink(x, y, 0.9, cell, 0, "custom", stamp=stamp)
    assert low is False
    assert high is True


def test_jitter_zero_stable_nonzero_varies():
    assert cell_jitter_angle_deg(0, 0, 0) == 0.0
    a = cell_jitter_angle_deg(0, 0, 90)
    b = cell_jitter_angle_deg(1, 0, 90)
    c = cell_jitter_angle_deg(0, 0, 90)
    assert a == c
    assert a != b
    assert -90 <= a <= 90
    assert -90 <= b <= 90


def test_custom_jitter_is_deterministic_and_varies_by_cell():
    # L-shape stays asymmetric after bbox normalize/center.
    raw = np.zeros((80, 80), dtype=bool)
    raw[15:65, 15:32] = True
    raw[48:65, 15:65] = True
    stamp = normalize_stamp(raw, size=128)
    cell = 40.0
    cov = 0.55
    # Sample along +X from cell center — hits the foot when unrotated.
    dx = 8.0

    def hit(i: int, jitter: float) -> bool:
        return should_halftone_ink(
            cell / 2 + dx,
            cell / 2 + i * cell,
            cov,
            cell,
            0,
            "custom",
            stamp=stamp,
            rotation_jitter_deg=jitter,
        )

    assert hit(3, 180) == hit(3, 180)

    hits_zero = [hit(i, 0) for i in range(32)]
    hits_jit = [hit(i, 180) for i in range(32)]
    assert len(set(hits_zero)) == 1
    assert hits_jit != hits_zero
    assert len(set(hits_jit)) > 1


def test_custom_batch_matches_scalar():
    stamp = _diamond_stamp(64)
    xs = np.array([0.0, 10.0, 15.0, 5.0, 22.0])
    ys = np.array([0.0, 10.0, 5.0, 15.0, 8.0])
    cov = np.array([0.1, 0.5, 0.9, 0.3, 0.7])
    cell, angle = 20.0, 15.0
    batch = should_halftone_ink_batch(
        xs, ys, cov, cell, angle, "custom", stamp=stamp, rotation_jitter_deg=45.0
    )
    for i in range(len(xs)):
        scalar = should_halftone_ink(
            float(xs[i]),
            float(ys[i]),
            float(cov[i]),
            cell,
            angle,
            "custom",
            stamp=stamp,
            rotation_jitter_deg=45.0,
        )
        assert bool(batch[i]) == bool(scalar), f"mismatch i={i}"


def test_custom_without_stamp_is_miss_for_mid_coverage():
    assert should_halftone_ink(5, 5, 0.5, 10, 0, "custom", stamp=None) is False
    assert should_halftone_ink(5, 5, 1.0, 10, 0, "custom", stamp=None) is True
