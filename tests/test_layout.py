"""Land laid out by hand: that it lies where it was put, and that land without a layout is untouched. Needs no Blender."""

import math

import numpy as np
import pytest

from geosky import cache, catalog, spec as specs
from geosky.ground import terrain, terrain_layout as layout
from geosky.ground.terrain_shape import sample_points
from geosky.ground.terrain_view import sample_nested
from geosky.sight import View

CRESTS = [{"line": [[-2200, 2200, 700], [-1100, 2900, 800], [-300, 3600, 450]]},
          {"line": [[500, 3300, 500], [1300, 2300, 750], [2300, 1700, 700]], "foot": [900, 1100], "points": 40.0}]
LAKE = {"around": [[-250, 120], [420, 120], [350, 2400], [-150, 2400]], "depth": 25}
SMALL = {"preset": "mountains", "size": 4000.0, "resolution": 257, "micro_relief": 0.0}


@pytest.fixture(autouse=True)
def own_cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("GEOSKY_CACHE", str(tmp_path_factory.getbasetemp() / "land"))


def land(seed=3, **more):
    return terrain.generate(terrain.resolve({**SMALL, **more}), seed)


def test_wrong_layouts_say_what_is_wrong():
    for wrong in ({}, {"crests": [{"foot": 3}]}, {"crests": [{"line": [[0, 0, 1]]}]}, {"crests": [{"line": [[0, 0], [1, 1]]}]}, {"hills": []},
                  {"crests": CRESTS, "lakes": [{"level": 2}]}, {"crests": CRESTS, "islands": [{"wide": 3}]}, {"crests": CRESTS, "towers": [{"at": [0, 0]}]}, "alps"):
        with pytest.raises(ValueError):
            layout.resolve(wrong)
    assert layout.resolve({"crests": [[[0, 0, 100], [500, 0, 100]]]}).crests[0].line[0] == [0, 0, 100]
    assert {"layout", "crests"} <= set(catalog.PARTS)


def test_crests_stand_where_they_were_put():
    made = land(layout={"crests": CRESTS})
    for crest in CRESTS:
        for x, y, height in crest["line"]:
            turn = np.linspace(0, 2 * np.pi, 24)
            around = max(float(made.sampler.height_at(x + r * np.sin(turn), y + r * np.cos(turn)).max()) for r in (0.0, 40.0, 90.0))
            assert around == pytest.approx(height, abs=0.13 * height)


def test_a_point_that_was_seen_may_bring_its_foot():
    view = View.looking((0.0, 0.0, 30.0), (0.0, 1000.0, 30.0), (0.7, 0.4))
    spec = layout.place({"crests": [{"seen": [[0.2, 0.4, 3000.0, 700.0], [0.8, 0.4, 3000.0, 500.0, 900.0]]}]}, view)
    assert [q[3:] for q in layout.lines(layout.resolve(spec))[0]] == [[700.0, 700.0], [500.0, 900.0]]


def test_the_slope_ends_at_its_foot():
    p = layout.resolve({"crests": [{"line": [[-3000, 0, 600], [3000, 0, 600]], "foot": [500, 1500], "spurs": 0.0, "notches": 0.0}], "wander": 0.0, "scale": 1.0})
    x, y = np.zeros(4), np.array([700.0, -700.0, -1700.0, 0.0])
    left, right, beyond, top = layout.outline(x, y, p, 1)
    assert left < 0.0 and right > 150.0 and beyond < 0.0 and top == pytest.approx(600.0, abs=30.0)


def test_the_skyline_is_the_one_that_was_seen():
    view = View.looking((0.0, 0.0, 30.0), (0.0, 1000.0, 80.0), (0.7, 0.4))
    asked = [[0.15, 0.30, 4200.0], [0.35, 0.22, 4000.0], [0.5, 0.33, 3800.0], [0.7, 0.25, 3600.0], [0.85, 0.30, 3500.0]]
    spec = layout.place({"crests": [{"seen": asked}], "floor": -40.0}, view)
    assert not layout.points_at_picture(spec)
    made = land(layout=spec)
    error = []
    for across, down, _ in asked[1:-1]:
        d = view.ray(across, 0.5)
        far = np.geomspace(300.0, 9000.0, 900)
        z = made.sampler.height_at(d[0] * far, d[1] * far)
        k = int(np.argmax((z - 30.0) / (far * math.hypot(d[0], d[1]))))
        seen = view.at(d[0] * far[k], d[1] * far[k], float(z[k]))
        error.append(seen[1] - down)
    assert np.abs(error).max() < 0.035                       # shares of the height of the picture


def test_a_lake_has_its_shore_and_the_rest_is_dry():
    made = land(layout={"crests": CRESTS, "lakes": [LAKE], "floor": -30.0}, water_level=0.0)
    x, y = np.meshgrid(np.linspace(-1800, 1800, 91), np.linspace(-300, 3200, 91))
    inside = layout.within(x, y, LAKE["around"])
    z = made.sampler.height_at(x, y)
    assert (z[inside > 60.0] < 0.0).all() and z[inside > 60.0].min() < -15.0
    assert (z[inside < -60.0] > 0.0).mean() > 0.995
    assert made.water_level == 0.0


def test_an_island_stands_in_the_lake():
    view = View.looking((0.0, 0.0, 12.0), (0.0, 400.0, 0.0), (0.7, 0.4))
    spec = layout.place({"crests": CRESTS, "lakes": [LAKE], "islands": [{"seen": [0.5, 0.52], "wide": 60.0, "deep": 40.0, "high": 6.0}]}, view)
    x, y = spec["islands"][0]["at"]
    assert abs(x) < 0.5 and 200.0 < y < 600.0
    made = land(layout=spec, water_level=0.0)
    near = made.sampler.height_at(x + np.linspace(-12, 12, 9), np.full(9, y))
    assert 2.0 < near.max() < 9.0
    gx, gy = np.meshgrid(np.linspace(-700, 700, 141), np.linspace(-100, 1500, 161))
    open_water = (layout.within(gx, gy, LAKE["around"]) > 60.0) & (np.hypot(gx - x, gy - y) > 75.0)
    assert made.sampler.height_at(gx, gy)[open_water].max() < -1.0       # nothing else breaks the surface
    with pytest.raises(ValueError):
        layout.place({"crests": CRESTS, "islands": [{"seen": [0.5, 0.1]}]}, view)


def test_a_shelf_is_even_and_falls_away_at_its_edge():
    shelf = {"edge": [[-300, 200, -10], [300, 200, -10]], "drop": 0.7, "bottom": -200.0}
    made = land(layout={"crests": [{"line": [[-1500, 2500, 400], [1500, 2500, 400]]}], "floor": -250.0, "shelves": [shelf]})
    z = made.sampler.height_at(np.zeros(3), np.array([80.0, 185.0, 420.0]))
    assert -12.0 < z[0] < 8.0 and z[1] == pytest.approx(-14.0, abs=12.0) and z[2] < -100.0


def test_heights_are_not_moved_to_the_stage():
    made = land(layout={"crests": [{"line": [[-800, 0, 500], [800, 0, 500]]}]}, micro_relief=0.1)
    assert float(made.sampler.height_at(0.0, 0.0)) == pytest.approx(500.0, abs=70.0)


def test_land_fitted_to_a_view_has_the_same_heights_as_its_mesh():
    made = land(layout={"crests": CRESTS}, view_width=60.0)
    points = made.surface["points"][20000:20050]
    assert made.sampler.height_at(points[:, 0], points[:, 1]) == pytest.approx(points[:, 2], abs=0.05)


@pytest.mark.parametrize("view_width", [0.0, 60.0])
def test_land_is_kept_and_read_again(view_width, monkeypatch):
    more = {"layout": {"crests": CRESTS, "lakes": [LAKE]}, "view_width": view_width, "water_level": 0.0}
    first = land(**more)
    monkeypatch.setenv("GEOSKY_CACHE_ONLY", "1")
    again = land(**more)
    assert (first.surface["points"] == again.surface["points"]).all() and (first.surface["corners"] == again.surface["corners"]).all()
    assert set(first.surface["layers"]) == set(again.surface["layers"])
    for name, values in first.surface["layers"].items():
        assert again.surface["layers"][name] == pytest.approx(values, abs=2e-3), name
    x, y = np.linspace(-900, 900, 50), np.linspace(100, 3000, 50)
    assert (first.sampler.height_at(x, y) == again.sampler.height_at(x, y)).all()
    land(**more, dryness=0.9, visibility=20.0)                # colors and air do not change the shape
    with pytest.raises(cache.Missing, match="land"):
        land(seed=4, **more)


def test_a_spec_points_at_its_skyline_through_its_first_camera():
    spec = {"terrain": {**SMALL, "layout": {"crests": [{"seen": [[0.2, 0.3, 3000], [0.8, 0.3, 3000]]}], "lakes": [LAKE]}},
            "cameras": [{"name": "main", "location": [0, 0, 20], "look_at": [0, 1000, 20], "lens": 36}], "render": {"resolution": [1000, 500]}}
    done = specs.normalize(spec)
    line = done["terrain"]["layout"]["crests"][0]["line"]
    assert line[0][0] == pytest.approx(-line[1][0]) and line[0][2] == pytest.approx(20.0 + 3000.0 * 0.1 / math.hypot(0.3, 1.0), rel=0.01)
    assert done["terrain"]["water_level"] == 0.0              # a lake has water
    assert specs.normalize(done)["terrain"] == done["terrain"]
    with pytest.raises(ValueError, match="camera"):
        specs.normalize({**spec, "cameras": [{"name": "main", "location": [0, 0], "look_at": [0, 1000, 20]}]})
    with_water = specs.normalize({**spec, "water": {"preset": "stony_lake"}})
    assert with_water["terrain"].get("water_level") is None and with_water["water"]["body"][0]["level"] == 0.0


#: What the presets gave before there were layouts: heights in meters at five places, for a mesh in squares (0) and one fitted to a view.
BEFORE = {
    ("coast", 0): [4.34, 2.56, -0.21, -1.96, -3.19],
    ("coast", 60): [4.27, 2.61, -0.21, -1.91, -3.21],
    ("desert_range", 0): [-3.1, -1.41, 0.14, 1.73, 3.45],
    ("desert_range", 60): [-3.08, -1.42, 0.14, 1.73, 3.46],
    ("dunes", 0): [0.49, 7.17, 4.47, 7.81, 1.47],
    ("dunes", 60): [0.48, 7.25, 4.47, 7.85, 1.5],
    ("flat", 0): [-0.48, -0.07, -0.09, -1.38, -1.26],
    ("flat", 60): [-0.49, 0.02, -0.16, -1.37, -1.24],
    ("hills", 0): [25.37, 5.13, -1.25, 0.65, 2.28],
    ("hills", 60): [25.08, 5.04, -1.42, 0.54, 2.02],
    ("lakeside", 0): [18.23, 7.38, 0.06, -6.03, -8.82],
    ("lakeside", 60): [18.11, 7.42, 0.02, -6.05, -8.9],
    ("meadow", 0): [2.8, 2.43, 0.09, -0.06, 2.2],
    ("meadow", 60): [2.68, 2.3, -0.06, -0.09, 2.0],
    ("mountains", 0): [14.88, 0.42, -1.71, 7.99, 3.13],
    ("mountains", 60): [14.63, 0.41, -1.77, 8.01, 2.64],
    ("river_valley", 0): [-163.94, -106.16, 4.42, 84.43, 91.5],
    ("river_valley", 60): [-150.49, -92.57, 17.81, 98.21, 104.72],
    ("sand_sea", 0): [-20.87, -22.08, -7.83, -13.31, -11.95],
    ("sand_sea", 60): [-20.87, -22.06, -7.83, -13.35, -11.99],
    ("stony_desert", 0): [-3.1, -1.41, 0.14, 1.73, 3.45],
    ("stony_desert", 60): [-3.08, -1.42, 0.14, 1.73, 3.46],
    ("tundra", 0): [-0.36, 0.48, 0.2, -1.15, -0.78],
    ("tundra", 60): [-0.41, 0.48, 0.2, -1.16, -0.83],
}


@pytest.mark.parametrize("name, width", sorted(BEFORE))
def test_presets_give_the_land_they_always_gave(name, width):
    more = {"range_cell": 30.0} if name == "desert_range" else {}
    made = terrain.generate(terrain.resolve({"preset": name, "resolution": 129, "view_width": float(width), **more}), 7)
    at = made.sampler.height_at(np.linspace(-180, 180, 5), np.linspace(-150, 190, 5))
    assert at == pytest.approx(BEFORE[name, width], abs=0.02 if name != "river_valley" else 0.2)


def test_kept_land_goes_by_the_code_that_makes_it(monkeypatch):
    """Land and the mist on it are kept in files. A new version of the code must not meet the old ones."""
    p = terrain.resolve({"layout": {"crests": [{"line": [[-500, 900, 200], [500, 900, 200]], "foot": 300}]}})
    before = terrain._layout_file(p, 1)
    assert b"def cut(" in terrain.land_code() and before == terrain._layout_file(p, 1)
    monkeypatch.setattr(terrain, "land_code", lambda: b"another version")
    assert terrain._layout_file(p, 1) != before
