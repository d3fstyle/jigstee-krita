from jigstee_krita.engine.types import DEFAULT_SETTINGS, PaletteColor, Rgb, SeparationSettings
from jigstee_krita.session_cache import diff_settings, palette_fingerprint, trap_fingerprint


def _palette() -> list[PaletteColor]:
    return [
        PaletteColor(id="a", rgb=Rgb(200, 30, 30), label="Red"),
        PaletteColor(id="b", rgb=Rgb(30, 30, 30), label="Black"),
    ]


def _settings(**kwargs) -> SeparationSettings:
    data = {**DEFAULT_SETTINGS.__dict__}
    data["am_disabled_color_ids"] = list(DEFAULT_SETTINGS.am_disabled_color_ids)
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


def test_diff_classify_when_frequency_changes():
    pal = _palette()
    order = ["a", "b"]
    applied = _settings(frequency=8)
    current = _settings(frequency=16)
    assert diff_settings(applied, palette_fingerprint(pal, order), current, pal, order) == "classify"


def test_diff_classify_when_palette_changes():
    pal = _palette()
    order = ["a", "b"]
    applied = _settings()
    other = [
        PaletteColor(id="a", rgb=Rgb(10, 10, 10), label="Red"),
        PaletteColor(id="b", rgb=Rgb(30, 30, 30), label="Black"),
    ]
    assert diff_settings(applied, palette_fingerprint(pal, order), applied, other, order) == "classify"


def test_trap_fingerprint_ignores_frequency():
    a = _settings(frequency=8)
    b = _settings(frequency=20)
    assert trap_fingerprint(a) == trap_fingerprint(b)
