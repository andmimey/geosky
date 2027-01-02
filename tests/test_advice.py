"""Advice read off a spec: what a picture is likely to give away. Needs no Blender."""

from geosky import advice, spec as specs

GOOD = {
    "sky": {"sun_elevation": 28, "sun_azimuth": 250, "high_clouds": 0.2},
    "terrain": {"preset": "meadow"}, "air": "haze",
    "trees": [{"species": "english_oak", "age": 170, "position": [0, 0]},
              {"species": "ash", "count": 5, "age_range": [15, 70], "area": {"center": [30, 10], "size": [30, 12]}},
              {"species": "hornbeam", "count": 4, "age_range": [10, 50], "area": {"center": [44, 14], "size": [30, 12]}}],
    "grass": {"preset": "meadow"},
    "clouds": [{"preset": "cumulus_field"}],
    "cameras": [{"name": "main", "azimuth": 170, "lens": 40}],
}


def told(spec: dict) -> str:
    return "\n".join(advice.advise(specs.normalize(spec)))


def test_a_careful_spec_is_left_alone():
    assert advice.advise(specs.normalize(GOOD)) == []


def test_a_stand_of_one_age_and_one_kind_is_named():
    said = told({**GOOD, "trees": [{"species": "beech", "count": 8, "age": 60, "area": {"center": [0, 0], "size": [40, 40]}}]})
    assert "8 beech of one age" in said and "age_range" in said
    assert "all 8 are beech" in said


def test_the_sun_behind_the_camera_and_a_high_sun():
    said = told({**GOOD, "sky": {"sun_elevation": 72, "sun_azimuth": 160, "high_clouds": 0.2}})
    assert "behind the camera" in said and "72 degrees" in said
    side = told({**GOOD, "sky": {"sun_elevation": 30, "sun_azimuth": 250, "high_clouds": 0.2}})
    assert "behind the camera" not in side


def test_a_camera_given_by_its_place_is_read_too():
    spec = {**GOOD, "air": None, "sky": {"sun_elevation": 20, "sun_azimuth": 0, "high_clouds": 0.2},
            "cameras": [{"name": "main", "location": [0, -60], "look_at": [0, 0, 5], "lens": 40}]}
    assert "looks toward the light" in told(spec)                   # the camera stands to the south and looks north into the sun
    assert "looks toward the light" not in told({**spec, "air": "haze"})


def test_an_empty_sky_a_high_camera_and_a_picture_left_undeveloped():
    said = told({**GOOD, "clouds": [], "sky": {"sun_elevation": 28, "sun_azimuth": 250}, "look": False,
                 "cameras": [{"name": "main", "azimuth": 170, "lens": 200, "eye_height": 6}]})
    for part in ("sky: empty", "6.0 m above the ground", "200 mm", "not developed"):
        assert part in said


def test_what_is_meant_is_not_nagged_about():
    plate = {"trees": [{"species": "beech", "lineup": {"ages": [5, 15, 30, 60], "spacing": 12}, "position": [0, 0]}],
             "sky": {"sun_elevation": 35, "sun_azimuth": 250, "high_clouds": 0.1}, "cameras": [{"name": "main", "azimuth": 160, "elevation": 12}]}
    assert advice.advise(specs.normalize(plate)) == []


def test_the_wisps_of_an_environment_still_leave_the_sky_thin():
    plain = specs.normalize({"environment": "meadow", "cameras": [{"name": "main"}]})
    assert any("only the thin high cloud" in line for line in advice.advise(plain))
    own = specs.normalize({"environment": "meadow", "sky": {"high_clouds": 0.25}, "cameras": [{"name": "main"}]})
    assert not any(line.startswith("sky:") for line in advice.advise(own))
