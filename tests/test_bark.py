"""Bark settings that can be checked without Blender."""

import pytest

from geosky.trees import bark


def luminance(rgb) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


@pytest.mark.parametrize("name", sorted(bark.PRESETS))
def test_every_preset_resolves(name):
    params = bark.resolve(name)
    assert params.crust in ("none", "furrowed", "netted", "plated", "fibrous")
    if params.crust != "none":
        assert luminance(params.furrow_color) < 0.6 * luminance(params.crust_color), "furrows are darker than ridges"


def test_overrides_win_over_the_preset():
    params = bark.resolve({"preset": "oak", "open_furrows": 0.9, "lichen_coat": 0.0})
    assert params.crust == "netted" and params.open_furrows == 0.9 and params.lichen_coat == 0.0


def test_an_unknown_bark_is_refused():
    with pytest.raises(ValueError, match="Unknown bark preset"):
        bark.resolve("tin")
