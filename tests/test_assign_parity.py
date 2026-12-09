import numpy as np

from jigstee_krita.engine.assign import AssignParams, classify_into_maps_two_phase, classify_into_maps_two_phase_ref
from jigstee_krita.engine.types import Rgb


def test_vectorized_classify_matches_ref_on_mixed_image():
    w, h = 48, 32
    pixels = np.zeros(w * h * 4, dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 4
            if x < 16:
                pixels[i : i + 3] = (220, 30, 30)
                pixels[i + 3] = 255
            elif x < 32:
                # soft alpha red
                pixels[i : i + 3] = (220, 30, 30)
                pixels[i + 3] = 120
            else:
                # mid blend toward black
                t = (x - 32) / 15
                pixels[i] = int(220 * (1 - t) + 30 * t)
                pixels[i + 1] = int(30 * (1 - t) + 30 * t)
                pixels[i + 2] = int(30 * (1 - t) + 30 * t)
                pixels[i + 3] = 255

    rgbs = [Rgb(220, 30, 30), Rgb(30, 30, 30)]
    params = AssignParams(
        alpha_threshold=8,
        soft_alpha_cutoff=250,
        solid_dist=18,
        edge_max_width_px=2,
        cell_px=[8.0, 8.0],
        angle_deg=[0.0, 45.0],
        shape=["circle", "square"],
        am_enabled=[True, True],
    )

    labels_a = np.full(w * h, -1, dtype=np.int16)
    unc_a = np.zeros(w * h, dtype=np.uint8)
    labels_b = np.full(w * h, -1, dtype=np.int16)
    unc_b = np.zeros(w * h, dtype=np.uint8)

    classify_into_maps_two_phase(pixels, w, h, rgbs, labels_a, unc_a, params)
    classify_into_maps_two_phase_ref(pixels, w, h, rgbs, labels_b, unc_b, params)

    assert np.array_equal(labels_a, labels_b)
    assert np.array_equal(unc_a, unc_b)
