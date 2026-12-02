from jigstee_krita.engine.halftone import should_halftone_ink


def test_zero_coverage():
    assert should_halftone_ink(0, 0, 0, 10, 45) is False


def test_full_coverage():
    assert should_halftone_ink(3, 3, 1, 10, 45) is True


def test_centers_hit_more_than_corners():
    cell = 10
    center_hits = sum(
        1 for i in range(20) if should_halftone_ink(cell / 2 + i * cell, cell / 2, 0.5, cell, 0)
    )
    corner_hits = sum(1 for i in range(20) if should_halftone_ink(i * cell, 0, 0.5, cell, 0))
    assert center_hits > corner_hits
