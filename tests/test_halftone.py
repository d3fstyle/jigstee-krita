import numpy as np

from jigstee_krita.engine.halftone import should_halftone_ink, should_halftone_ink_batch
from jigstee_krita.engine.types import HalftoneShape


def test_zero_coverage():
    assert should_halftone_ink(0, 0, 0, 10, 45) is False


def test_full_coverage():
    assert should_halftone_ink(3, 3, 1, 10, 45) is True
    assert should_halftone_ink(3, 3, 1, 10, 45, "square") is True
    assert should_halftone_ink(3, 3, 1, 10, 45, "line") is True


def test_centers_hit_more_than_corners():
    cell = 10
    center_hits = sum(
        1 for i in range(20) if should_halftone_ink(cell / 2 + i * cell, cell / 2, 0.5, cell, 0)
    )
    corner_hits = sum(1 for i in range(20) if should_halftone_ink(i * cell, 0, 0.5, cell, 0))
    assert center_hits > corner_hits


def test_square_fills_axis_before_diagonal():
    cell = 10
    # Mid-edge of cell is closer in Chebyshev than corner at same euclidean-ish offset.
    assert should_halftone_ink(cell / 2, cell / 2 + 2, 0.2, cell, 0, "square") is True
    assert should_halftone_ink(cell / 2 + 3, cell / 2 + 3, 0.2, cell, 0, "square") is False


def test_diamond_differs_from_square():
    cell = 10
    # Point near mid-edge: Chebyshev small, Manhattan larger.
    x, y = cell / 2, cell / 2 + 3.5
    sq = should_halftone_ink(x, y, 0.35, cell, 0, "square")
    dia = should_halftone_ink(x, y, 0.35, cell, 0, "diamond")
    assert sq != dia


def test_line_stripes_along_angle():
    cell = 10
    # At angle 0, stripes vary with y; same y → same hit regardless of x.
    hits = [should_halftone_ink(x, cell / 2, 0.4, cell, 0, "line") for x in range(0, 50, 5)]
    assert all(hits) or not any(hits)
    assert should_halftone_ink(0, cell / 2, 0.4, cell, 0, "line") is True
    assert should_halftone_ink(0, 0, 0.4, cell, 0, "line") is False


def test_ellipse_is_anisotropic():
    cell = 12.0
    # Same offset: elongated along X (major) after rot=0, so X offset hits first.
    along_major = should_halftone_ink(cell / 2 + 3.5, cell / 2, 0.25, cell, 0, "ellipse")
    along_minor = should_halftone_ink(cell / 2, cell / 2 + 3.5, 0.25, cell, 0, "ellipse")
    assert along_major is True
    assert along_minor is False


def test_batch_matches_scalar_all_shapes():
    shapes: list[HalftoneShape] = ["circle", "ellipse", "square", "line", "diamond"]
    xs = np.array([0.0, 5.0, 10.0, 2.5, 7.5])
    ys = np.array([0.0, 5.0, 0.0, 2.5, 7.5])
    cov = np.array([0.1, 0.5, 0.9, 0.3, 0.7])
    cell, angle = 10.0, 22.5
    for shape in shapes:
        batch = should_halftone_ink_batch(xs, ys, cov, cell, angle, shape)
        for i in range(len(xs)):
            scalar = should_halftone_ink(float(xs[i]), float(ys[i]), float(cov[i]), cell, angle, shape)
            assert bool(batch[i]) == bool(scalar), f"mismatch shape={shape} i={i}"
