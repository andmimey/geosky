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


def test_age_moves_the_bark_without_a_step():
    """An old bark gets smoother step by step as it is shown younger, and at 140 years or without an age it is the bark of its numbers."""
    old = bark.resolve({"preset": "oak", "moss": 0.4})
    assert old.age is None and bark.aged(old) is old
    grown = bark.aged(bark.resolve({"preset": "oak", "moss": 0.4, "age": 140})).to_dict()
    assert all(grown[k] == pytest.approx(v) for k, v in old.to_dict().items() if isinstance(v, float))
    moving = ("crust_start", "crust_full", "open_furrows", "cross_cracks", "flakes", "irregular", "lichen", "lichen_coat", "moss")
    before = None
    for age in range(10, 141, 2):
        now = bark.aged(bark.resolve({"preset": "oak", "moss": 0.4, "age": age}))
        assert now.crust_start < now.crust_full and min(getattr(now, k) for k in moving) > 0.0
        if before is not None:
            assert now.crust_full < before.crust_full and now.open_furrows > before.open_furrows and now.moss >= before.moss
            assert abs(now.crust_full - before.crust_full) < 0.21 * before.crust_full
        before = now
