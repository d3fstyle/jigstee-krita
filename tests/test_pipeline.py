import numpy as np

from jigstee_krita.engine.types import DEFAULT_SETTINGS, PaletteColor, Rgb, SeparationSettings
from jigstee_krita.engine.pipeline import run_separation
from jigstee_krita.krita_io import coverage_sorted_plates, layer_name_for_plate


def _settings(**kwargs) -> SeparationSettings:
    data = {**DEFAULT_SETTINGS.__dict__}
    data.update(kwargs)
    return SeparationSettings(**data)


def test_solid_masks_and_white_base():
    w, h = 8, 4
    pixels = np.zeros(w * h * 4, dtype=np.uint8)
    for x in range(w):
        for y in range(h):
            i = (y * w + x) * 4
            if x < 4:
                pixels[i : i + 3] = (220, 30, 30)
            else:
                pixels[i : i + 3] = (30, 30, 30)
            pixels[i + 3] = 255

    palette = [
        PaletteColor(id="red", rgb=Rgb(220, 30, 30), label="Red", lpi=45),
        PaletteColor(id="black", rgb=Rgb(30, 30, 30), label="Black", lpi=45),
    ]
    result = run_separation(
        pixels,
        w,
        h,
        palette,
        ["red", "black"],
        _settings(trap_px=1, white_choke_px=0, document_dpi=300),
    )
    assert result.layers[0].kind == "white-base"
    assert len(result.layers) == 3
    assert result.layers[0].data.shape[0] == w * h
    assert int(np.min(result.layers[0].data)) == 255
    assert int(result.layers[1].data[0]) == 255
    assert int(result.layers[2].data[4]) == 255


def test_white_choke_shrinks_underbase():
    w = h = 16
    pixels = np.zeros(w * h * 4, dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 4
            pixels[i : i + 3] = (220, 30, 30)
            pixels[i + 3] = 255
    palette = [PaletteColor(id="red", rgb=Rgb(220, 30, 30), label="Red")]
    no_choke = run_separation(
        pixels, w, h, palette, ["red"], _settings(trap_px=0, white_choke_px=0)
    )
    choked = run_separation(
        pixels, w, h, palette, ["red"], _settings(trap_px=0, white_choke_px=2)
    )
    white0 = int(np.count_nonzero(no_choke.layers[0].data))
    white1 = int(np.count_nonzero(choked.layers[0].data))
    assert white0 == w * h
    assert white1 < white0
    assert white1 > 0


def test_soft_alpha_halftone_binary():
    w = h = 40
    pixels = np.zeros(w * h * 4, dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 4
            pixels[i : i + 3] = (220, 30, 30)
            pixels[i + 3] = int(round((x / (w - 1)) * 255))
    palette = [PaletteColor(id="red", rgb=Rgb(220, 30, 30), label="Red", lpi=37.5)]
    result = run_separation(
        pixels,
        w,
        h,
        palette,
        ["red"],
        _settings(trap_px=0, white_choke_px=0, document_dpi=300),
    )
    ink = result.layers[1].data
    opaque = int(np.count_nonzero(ink == 255))
    transparent = int(np.count_nonzero(ink == 0))
    assert opaque > 0
    assert transparent > 0
    assert opaque + transparent == w * h


def test_coverage_naming_puts_least_on_top_index():
    w = h = 4
    white = np.full(w * h, 255, dtype=np.uint8)
    small = np.zeros(w * h, dtype=np.uint8)
    small[0] = 255
    large = np.full(w * h, 255, dtype=np.uint8)
    from jigstee_krita.engine.types import InkLayer, SeparationResult

    result = SeparationResult(
        width=w,
        height=h,
        layers=[
            InkLayer(id="w", kind="white-base", name="White", rgba=Rgb(255, 255, 255), order=0, data=white),
            InkLayer(id="a", kind="ink", name="A", rgba=Rgb(255, 0, 0), order=1, data=small),
            InkLayer(id="b", kind="ink", name="B", rgba=Rgb(0, 0, 0), order=2, data=large),
        ],
    )
    plates = coverage_sorted_plates(result)
    # write order is bottom → top (most coverage first)
    assert plates[0][0].startswith("02_")  # white / large plate at bottom index
    names_top_to_bottom = [p[0] for p in reversed(plates)]
    assert names_top_to_bottom[0] == "00_#ff0000"  # least coverage on top
    assert layer_name_for_plate(0, Rgb(255, 170, 190)) == "00_#ffaabe"
