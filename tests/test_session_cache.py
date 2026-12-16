from jigstee_krita.engine.types import DEFAULT_SETTINGS, PaletteColor, Rgb, SeparationSettings
from jigstee_krita.session_cache import diff_settings, palette_fingerprint, trap_fingerprint


def _palette() -> list[PaletteColor]:
    return [
        PaletteColor(id="a", rgb=Rgb(200, 30, 30), label="Red", lpi=45, angle_deg=15),
        PaletteColor(id="b", rgb=Rgb(30, 30, 30), label="Black", lpi=45, angle_deg=45),
    ]


def _settings(**kwargs) -> SeparationSettings:
    data = {**DEFAULT_SETTINGS.__dict__}
    data.update(kwargs)
    return SeparationSettings(**data)


def test_diff_none_when_identical():
    settings = _settings()
    pal = _palette()
    order = ["a", "b"]
    assert diff_settings(settings, palette_fingerprint(pal, order), settings, pal, order) == "none"


def test_diff_trap_only():
    pal = _palette()
    order = ["a", "b"]
    applied = _settings(trap_px=1)
    current = _settings(trap_px=3)
    assert diff_settings(applied, palette_fingerprint(pal, order), current, pal, order) == "trap_only"


def test_diff_classify_when_lpi_changes():
    pal = _palette()
    order = ["a", "b"]
    applied = _settings()
    other = [
        PaletteColor(id="a", rgb=Rgb(200, 30, 30), label="Red", lpi=60, angle_deg=15),
        PaletteColor(id="b", rgb=Rgb(30, 30, 30), label="Black", lpi=45, angle_deg=45),
    ]
    assert diff_settings(applied, palette_fingerprint(pal, order), applied, other, order) == "classify"


def test_diff_classify_when_shape_changes():
    pal = _palette()
    order = ["a", "b"]
    applied = _settings()
    other = [
        PaletteColor(id="a", rgb=Rgb(200, 30, 30), label="Red", lpi=45, angle_deg=15, shape="square"),
        PaletteColor(id="b", rgb=Rgb(30, 30, 30), label="Black", lpi=45, angle_deg=45),
    ]
    assert diff_settings(applied, palette_fingerprint(pal, order), applied, other, order) == "classify"


def test_diff_classify_when_custom_jitter_changes():
    pal = [
        PaletteColor(
            id="a",
            rgb=Rgb(200, 30, 30),
            label="Red",
            shape="custom",
            custom_shape_path="/tmp/heart.svg",
            rotation_jitter_deg=0,
        ),
        PaletteColor(id="b", rgb=Rgb(30, 30, 30), label="Black"),
    ]
    order = ["a", "b"]
    applied = _settings()
    other = [
        PaletteColor(
            id="a",
            rgb=Rgb(200, 30, 30),
            label="Red",
            shape="custom",
            custom_shape_path="/tmp/heart.svg",
            rotation_jitter_deg=45,
        ),
        PaletteColor(id="b", rgb=Rgb(30, 30, 30), label="Black"),
    ]
    assert diff_settings(applied, palette_fingerprint(pal, order), applied, other, order) == "classify"


def test_diff_classify_when_choke_changes():
    pal = _palette()
    order = ["a", "b"]
    applied = _settings(white_choke_px=1)
    current = _settings(white_choke_px=2)
    assert diff_settings(applied, palette_fingerprint(pal, order), current, pal, order) == "classify"


def test_diff_classify_when_palette_rgb_changes():
    pal = _palette()
    order = ["a", "b"]
    applied = _settings()
    other = [
        PaletteColor(id="a", rgb=Rgb(10, 10, 10), label="Red"),
        PaletteColor(id="b", rgb=Rgb(30, 30, 30), label="Black"),
    ]
    assert diff_settings(applied, palette_fingerprint(pal, order), applied, other, order) == "classify"


def test_trap_fingerprint_ignores_choke():
    a = _settings(white_choke_px=1, trap_px=2)
    b = _settings(white_choke_px=5, trap_px=2)
    assert trap_fingerprint(a) == trap_fingerprint(b)
