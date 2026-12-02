import numpy as np

from jigstee_krita.engine.pipeline import finish_from_pre_trap, run_separation_with_cache
from jigstee_krita.engine.types import DEFAULT_SETTINGS, PaletteColor, Rgb, SeparationSettings


def _settings(**kwargs) -> SeparationSettings:
    data = {**DEFAULT_SETTINGS.__dict__}
    data["am_disabled_color_ids"] = list(DEFAULT_SETTINGS.am_disabled_color_ids)
    data.update(kwargs)
    return SeparationSettings(**data)


def test_finish_from_pre_trap_matches_full_run_with_new_trap():
    w, h = 12, 8
    pixels = np.zeros(w * h * 4, dtype=np.uint8)
    for x in range(w):
        for y in range(h):
            i = (y * w + x) * 4
            if x < 6:
                pixels[i : i + 3] = (220, 30, 30)
            else:
                pixels[i : i + 3] = (30, 30, 30)
            pixels[i + 3] = 255

    palette = [
        PaletteColor(id="red", rgb=Rgb(220, 30, 30), label="Red"),
        PaletteColor(id="black", rgb=Rgb(30, 30, 30), label="Black"),
    ]
    base = _settings(trap_px=0, frequency=8)
    result0, pre = run_separation_with_cache(pixels, w, h, palette, ["red", "black"], base)
    assert pre is not None
    assert len(result0.layers) == 3

    trapped = _settings(trap_px=2, frequency=8)
    from_cache = finish_from_pre_trap(pre, trapped.trap_px)
    full, _ = run_separation_with_cache(pixels, w, h, palette, ["red", "black"], trapped)

    assert from_cache.width == full.width
    assert len(from_cache.layers) == len(full.layers)
    for a, b in zip(from_cache.layers, full.layers):
        assert np.array_equal(np.asarray(a.data), np.asarray(b.data))
