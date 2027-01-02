"""An overcast and a dusk as states of the sky: what they look like in numbers, and what is refused. Needs no Blender."""

import numpy as np
import pytest

from geosky import catalog, environments
from geosky import spec as specs
from geosky.sky import states

LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


def sun(elevation, azimuth=0.0):
    e, a = np.radians((elevation, azimuth))
    return (np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e))


def look(state, azimuth, elevation):
    return states.color_toward(state, azimuth, elevation) @ LUMINANCE


def test_presets_name_what_exists():
    for kind, (cls, presets, usual) in states.KINDS.items():
        assert usual in presets and f"sky.{kind}" in catalog.PARTS
        for name, preset in presets.items():
            assert preset["description"] and set(preset["environments"]) <= set(environments.ENVIRONMENTS), name
            assert not states.resolve(kind, name).notes, name


def test_what_is_asked_for():
    assert states.state_of(sun(40)) is None and states.state_of(sun(40), False, None) is None
    assert states.state_of(sun(40), True)["kind"] == "overcast" and states.state_of(sun(-3), None, "clear")["cloud"] == 0.0
    assert states.resolve("overcast", {"preset": "thick", "glow": 0.2}).glow == 0.2
    for overcast, dusk, words in ((True, True, "two states of one sky"), ("gloomy", None, "Unknown overcast sky 'gloomy'"), (None, {"clouds": 1}, "Unknown DuskParams")):
        with pytest.raises(ValueError, match=words):
            states.state_of(sun(40), overcast, dusk)
    with pytest.raises(ValueError, match="Unknown dusk sky"):
        specs.normalize({"sky": {"dusk": "noon"}})
    notes = specs.normalize({"sky": {"overcast": {"glow": 9}}})["notes"]
    assert any(n.startswith("sky.overcast: glow lowered") for n in notes)


def test_an_overcast_is_darker_toward_the_horizon_and_brighter_at_the_sun():
    thick = states.state_of(sun(48), "thick")
    ratio = look(thick, 90, 90) / look(thick, 90, 0)
    assert 2.5 < ratio < 3.1, "a thick even layer is about three times as bright overhead"
    assert np.allclose(look(thick, np.array([0, 120, 240]), 20), look(thick, 0, 20)), "and the same all around"
    thin = states.state_of(sun(40, 200), "thin")
    assert look(thin, 200, 40) > 1.2 * look(thin, 20, 40)
    assert np.all(states.color_toward(thin, np.arange(0, 360, 30)[:, None], np.arange(-10, 91, 10)) > 0)


def test_an_overcast_follows_the_height_of_the_sun():
    high, usual, low = (look(states.state_of(sun(e), {"glow": 0.0}), 90, 60) for e in (70, 48, 10))
    assert high > usual > 3 * low > 0


def test_a_dusk_glows_over_the_place_of_the_sunset():
    dusk = states.state_of(sun(-3, 280), None, True)
    toward, aside, away = (states.color_toward(dusk, a, 2.0) for a in (280, 340, 100))
    assert toward @ LUMINANCE > aside @ LUMINANCE > away @ LUMINANCE
    assert toward[0] > 2.5 * toward[1] > 5 * toward[2] and away[2] >= away[1], "red and orange there, gray-violet behind"
    assert look(dusk, 280, 2) > 3 * look(dusk, 280, 20) and look(dusk, 280, -5) == pytest.approx(look(dusk, 280, 0), rel=0.05), "no dark line under the horizon"
    brighter = states.state_of(sun(-3, 280), None, {"glow": 2.0})
    assert look(brighter, 280, 2) > 1.8 * look(dusk, 280, 2) and look(brighter, 100, 2) < 1.2 * look(dusk, 100, 2)


@pytest.mark.parametrize("name", ["streaks", "heavy_cloud"])
def test_the_clouds_of_a_dusk_close_behind_the_viewer(name):
    """Straight away from the sunset the angle jumps from 180 to -180 degrees. Nothing in the sky may jump with it."""
    wavy = lambda at: 0.5 + 0.25 * np.sin(2.1 * at[..., 0] + 0.7) * np.cos(1.7 * at[..., 1]) + 0.2 * np.sin(1.3 * at[..., 2])
    dusk = states.state_of(sun(-3, 0), None, {"preset": name, "cloud_rise": 6.0, "cloud_low": 8.0})
    a, e = np.radians(np.meshgrid([178.0, 179.999, 180.001, 182.0], np.linspace(1, 40, 60), indexing="ij"))
    sky = states.light(states.Plain(wavy), np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], axis=-1), dusk)
    assert np.ptp(sky) > 0.1 and np.abs(sky[1] - sky[2]).max() < 1e-3 * sky.max()
    assert np.abs(sky[0] - sky[3]).max() > 1e-2 * sky.max(), "the sky does change along the horizon"


def test_haze_takes_the_sky_without_its_clouds():
    heavy = states.state_of(sun(-3), None, "heavy_cloud")
    assert states.plain(heavy)["cloud"] == 0.0 and heavy["cloud"] == 0.9
    assert states.fades(None) == states.fades(heavy) == states.CLEAR_FADES != states.fades(states.state_of(sun(30), True))


def test_air_of_a_whole_day_hides_a_dusk_and_ground_mist_does_not():
    from geosky.sky import air
    through = lambda spec: air.let_through(air.resolve(spec), 4.0)
    assert air.height(air.resolve("ground_mist")) < 50 < air.height(air.resolve("mist"))
    assert through("haze") < 0.05 < through({"visibility": 40.0}) < 0.5 < 0.7 < through("ground_mist")


def test_the_numbers_can_be_kept_in_a_file():
    import json
    for state in (states.state_of(sun(30), "thin"), states.state_of(sun(-2), None, "streaks")):
        assert json.loads(json.dumps(state)) == state
