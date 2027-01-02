"""Air as a medium: its presets and the slabs it is cut into. Needs no Blender."""

import math

import pytest

from geosky import catalog, spec as specs
from geosky.sky import air


def test_every_preset_resolves_and_describes_itself():
    for name, preset in air.PRESETS.items():
        p = air.resolve(name)
        assert preset["description"] and preset["environments"]
        assert 0.05 <= p.visibility <= 300 and p.notes == []
    assert "air" in catalog.PARTS


def test_the_ground_density_is_three_over_the_visibility():
    p = air.resolve({"visibility": 10.0, "scale_height": 1000.0})
    lowest = air.slabs(p, 0.0)[0]
    assert lowest["low"] == -30.0
    assert 0.8 * 3e-4 < lowest["density"] < 3e-4          # the mean of the lowest slab, a little under the ground value


def test_the_slabs_hold_equal_shares_and_all_of_the_haze():
    p = air.resolve({"visibility": 10.0, "scale_height": 500.0, "layers": 5})
    made = air.slabs(p, 200.0)
    shares = [s["density"] * (s["high"] - max(s["low"], 200.0)) for s in made]
    assert max(shares) / min(shares) == pytest.approx(1.0, rel=1e-6)
    whole = 3e-4 * 500.0 * (1.0 - math.exp(-3.0))
    assert sum(shares) == pytest.approx(whole, rel=1e-6)
    assert [s["low"] for s in made[1:]] == [s["high"] for s in made[:-1]]


def test_fine_haze_scatters_blue_most_and_fog_is_white():
    color, densest = air.tint(20.0, None)
    assert color[2] == 1.0 and color[0] < color[1] < 1.0 and densest > 1.0
    assert air.tint(0.3, None) == ((1.0, 1.0, 1.0), 1.0)
    assert air.tint(20.0, 0.0)[0] == (1.0, 1.0, 1.0)


def test_a_spec_may_name_its_air_or_leave_it_out():
    assert specs.normalize({})["air"] is None
    assert specs.normalize({"air": "mist"})["air"] == {"preset": "mist"}
    assert specs.normalize({"air": {"visibility": 9}})["air"] == {"visibility": 9}
    with pytest.raises(ValueError):
        specs.normalize({"air": "soup"})
