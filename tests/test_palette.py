import numpy as np

from jigstee_krita.engine.palette import extract_palette


def test_extract_two_solids():
    w, h = 10, 10
    pixels = np.zeros(w * h * 4, dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 4
            if x < 5:
                pixels[i : i + 3] = (200, 40, 40)
            else:
                pixels[i : i + 3] = (40, 40, 200)
            pixels[i + 3] = 255
    palette = extract_palette(pixels, merge_threshold=28, max_colors=4)
    assert 1 <= len(palette) <= 4
