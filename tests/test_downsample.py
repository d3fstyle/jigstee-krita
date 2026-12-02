import numpy as np

from jigstee_krita.engine.mask_utils import downsample_rgba


def test_downsample_rgba_reduces_edge():
    w, h = 4000, 3000
    pixels = np.zeros(w * h * 4, dtype=np.uint8)
    pixels[3::4] = 255
    flat, dw, dh, scale = downsample_rgba(pixels, w, h, max_edge=2048)
    assert max(dw, dh) == 2048
    assert flat.shape[0] == dw * dh * 4
    assert scale < 1.0


def test_downsample_rgba_noop_when_small():
    w, h = 100, 80
    pixels = np.arange(w * h * 4, dtype=np.uint8)
    flat, dw, dh, scale = downsample_rgba(pixels, w, h, max_edge=2048)
    assert (dw, dh, scale) == (w, h, 1.0)
    assert flat.shape[0] == w * h * 4
