"""Where the sun gets into a wood, and what a spec needs for it. No Blender."""

import json

import numpy as np
import pytest

from geosky import advice, cli, spec as specs
from geosky.trees import sunlight
from geosky.trees.sunlight import Grid, toward_sun


class Ball:
    """A crown that lets nothing through, ``up`` meters above the ground."""

    def __init__(self, up=20.0, radius=5.0):
        p = np.random.default_rng(1).uniform(-radius, radius, (20000, 3))
        self.leaves = p[np.linalg.norm(p, axis=1) < radius] + [0.0, 0.0, up]
        self.area = np.full(len(self.leaves), 0.5)
        self.wood = np.zeros((0, 3))
        self.height = up + radius


def _shadow(grid):
    i, j = np.nonzero(grid.lit[:, :, 0] < 0.3)
    return grid.low[0] + (i.mean() + 0.5) * grid.cell, grid.low[1] + (j.mean() + 0.5) * grid.cell


@pytest.mark.parametrize("elevation, azimuth", [(45.0, 90.0), (30.0, 200.0), (80.0, 0.0)])
def test_a_shadow_falls_away_from_the_sun(elevation, azimuth):
    grid = Grid((0.0, 0.0), 60.0, 30.0)
    grid.add(Ball(), 3.0, -4.0)
    sun = toward_sun(elevation, azimuth)
    grid.shine(sun)
    x, y = _shadow(grid)
    along = 20.0 / sun[2]
    assert (x, y) == (pytest.approx(3.0 - along * sun[0], abs=1.5), pytest.approx(-4.0 - along * sun[1], abs=1.5))
    assert grid.lit[:, :, 0].max() == 1.0 and grid.lit[:, :, -1].min() == 1.0


def test_twice_the_size_has_four_times_the_shadow():
    wide = []
    for size in (1.0, 2.0):
        grid = Grid((0.0, 0.0), 60.0, 55.0)
        grid.add(Ball(), 0.0, 0.0, 0.3, size)
        wide.append((grid.shine(toward_sun(89.0, 0.0))[:, :, 0] < 0.3).sum())
    assert wide[1] == pytest.approx(4 * wide[0], rel=0.15)


def test_a_camera_sees_lit_air_before_dark_trunks():
    grid = Grid((0.0, 0.0), 40.0, 20.0)
    grid.solid[int(40 / grid.cell) - 1:int(40 / grid.cell) + 2, int(50 / grid.cell), :20] = True
    sun = toward_sun(40.0, 180.0)
    grid.shine(sun)
    seen = sunlight.view(grid, np.array([0.0, -20.0, 1.6]), (0.0, 0.0, 1.6), 36.0, (60, 40), sun, reach=70.0)
    assert seen["trunk"][15, 30] and not seen["trunk"][15, 5]
    assert seen["open"][2, 5] > 0.9 and seen["open"][-1].max() == 0.0, "sky above, ground below"
    assert seen["glow"][15, 5] > seen["glow"][15, 30] > 0.0
    assert 0.9 < seen["lit_air"] <= 1.0


SMALL = {"name": "w", "season": "summer", "sky": {"sun_elevation": 30.0, "sun_azimuth": 10.0},
         "wood": {"species": "beech", "age": 20, "sources": 2, "reach": 60.0, "spacing": 5.0, "understory": 0.0, "sun_lanes": 1},
         "cameras": [{"location": [0, 0], "look_at": [0, 30, 4], "lens": 28}], "render": {"resolution": [320, 200]}}


def test_the_command_draws_a_picture_and_keeps_the_trees(tmp_path, capsys):
    from geosky.develop.finish import load_png
    (tmp_path / "s.json").write_text(json.dumps(SMALL))
    args = ["light", str(tmp_path / "s.json"), str(tmp_path / "l.png"), "--keep-trees", str(tmp_path / "grown")]
    assert cli.main(args) == 0
    facts = json.loads(capsys.readouterr().out)
    assert 0.0 <= facts["lit_air"] <= 1.0 and facts["trees"] > 100
    image = load_png(tmp_path / "l.png")
    assert image.shape[1] == 720 and image.shape[0] == 450 + 6 + 720
    kept = sorted(p.name for p in (tmp_path / "grown").iterdir())
    assert len(kept) == 2
    (tmp_path / "s.json").write_text(json.dumps({**SMALL, "wood": {**SMALL["wood"], "sun_lanes": 0, "glades": [{"at": [0, 20], "radius": 9}]}}))
    assert cli.main(args) == 0
    assert sorted(p.name for p in (tmp_path / "grown").iterdir()) == kept, "another layout is the same wood"
    (tmp_path / "s.json").write_text("{}")
    assert cli.main(args) == 2


def test_a_wood_brings_its_floor_and_a_camera_that_stands_in_it():
    out = specs.normalize({"wood": "beech"})
    assert out["wood"] == {"preset": "beech"} and out["floor"] == {"preset": "beech_wood"} and out["grass"] is None
    cam = out["cameras"][0]
    assert cam["location"] == [0.0, 0.0] and np.hypot(*cam["look_at"][:2]) == pytest.approx(30.0, abs=0.1)
    assert specs.normalize({"wood": "beech", "floor": False})["floor"] is None
    assert specs.normalize({"wood": "beech", "floor": "mossy"})["floor"] == {"preset": "mossy"}
    assert specs.normalize({"wood": "beech", "environment": "forest"})["floor"] == {"preset": "beech_wood"}
    assert specs.normalize({"wood": "beech", "environment": "forest"})["grass"] == {"preset": "woodland"}
    assert "location" not in specs.normalize({"wood": "beech", "trees": ["beech"]})["cameras"][0], "a tree asks to be framed"
    assert specs.normalize({})["wood"] is None
    with pytest.raises(ValueError, match="unknown wood preset"):
        specs.normalize({"wood": "jungle"})


def _advice(spec):
    return [line for line in advice.advise(specs.normalize(spec)) if line.startswith("wood")]


def test_advice_on_a_wood():
    level = {**SMALL, "air": "mist"}
    assert any("rim" in line for line in _advice(level)), "the sky shows under the crowns"
    assert not any("rim" in line for line in _advice({**level, "terrain": {"preset": "flat", "rim": 50}}))
    assert not any("rim" in line for line in _advice({**level, "cameras": [{"location": [0, 0], "look_at": [0, 1, 30]}]})), "not for a view up"
    dark = {**level, "wood": {"species": "beech"}}
    assert any("sun_lanes" in line for line in _advice(dark))
    assert not any("sun_lanes" in line for line in _advice(level))
