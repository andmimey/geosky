"""Beds of rock: one pile for the whole range, cliffs and ledges from it, and what lies where. Needs no Blender."""

import numpy as np
import pytest

from geosky import catalog
from geosky.ground import geology, terrain
from geosky.ground.terrain_shape import Grid

EVEN = {"preset": "limestone", "dip": 0.0, "fold": 0.0, "faults": 0.0}


def slope(degrees=45.0, cell=4.0, n=257):
    """An even slope that rises to the north."""
    grid = Grid(0.0, 0.0, cell, np.zeros((n, n), np.float32))
    _, y = grid.mesh_axes()
    grid.z = (np.tan(np.radians(degrees)) * y).astype(np.float32)
    return grid


def test_every_preset_resolves_and_describes_itself():
    for name, preset in geology.PRESETS.items():
        p = geology.resolve(name)
        assert preset["description"] and preset["environments"] and p.notes == []
        assert 0.04 < np.mean(geology.mean_color(p)) < 0.30              # rock is darker than one thinks
    assert "geology" in catalog.PARTS


def test_wrong_geology_says_what_is_wrong():
    for wrong in ("cheese", {"thickness": [50, 10]}, {"colors": []}, {"colors": [[1, 2]]}, {"strata": 3}):
        with pytest.raises(ValueError):
            geology.resolve(wrong)
    with pytest.raises(ValueError):
        terrain.resolve({"preset": "mountains", "geology": "cheese"})
    assert terrain.resolve({"preset": "mountains", "geology": "granite"}).geology == {"preset": "granite"}


def test_beds_are_as_thick_as_asked_and_belong_to_the_whole_range():
    beds = geology.Beds(geology.resolve({**EVEN, "thickness": [20.0, 60.0]}), 4)
    thick = np.diff(beds.edges)
    assert thick.min() >= 20.0 and thick.max() <= 60.0 * 1.3
    here, there = beds.level(0.0, 0.0, 500.0), beds.level(9000.0, -4000.0, 500.0)
    assert here == there and (beds.color(here) == beds.color(there)).all()


def test_beds_dip_toward_their_bearing():
    beds = geology.Beds(geology.resolve({**EVEN, "dip": 10.0, "dip_toward": 90.0}), 4)
    east = beds.level(np.array([0.0, 1000.0]), np.zeros(2), np.full(2, 300.0))
    north = beds.level(np.zeros(2), np.array([0.0, 1000.0]), np.full(2, 300.0))
    assert east[1] - east[0] == pytest.approx(1000.0 * np.tan(np.radians(10.0)), rel=1e-5) and north[1] == north[0]


def test_hard_beds_stand_steeper_than_soft_ones():
    beds = geology.Beds(geology.resolve({**EVEN, "joints": 0.0, "thickness": [40.0, 80.0]}), 2)
    grid = slope()
    geology.cut(beds, grid, 0.0, np.random.default_rng(1), slides=5)
    x, y = grid.mesh_axes()
    inner = (slice(30, -30),) * 2
    hard = beds.hardness(beds.level(x, y, grid.z))[inner]
    steep = grid.layers["steep"][inner]
    assert steep[hard > 0.7].mean() > steep[hard < 0.3].mean() + 12.0
    assert abs(float((grid.z - np.tan(np.radians(45.0)) * y)[inner].mean())) < 15.0          # nothing is gained or lost on the whole


def test_gentle_ground_is_left_alone():
    beds = geology.Beds(geology.resolve(EVEN), 2)
    grid = slope(10.0)
    before = grid.z.copy()
    geology.cut(beds, grid, 0.0, np.random.default_rng(1))
    assert np.abs(grid.z - before).max() < 0.5 and grid.layers["rock"].max() == 0.0


def test_soil_lies_on_gentle_ground_and_stone_shows_on_steep():
    beds = geology.Beds(geology.resolve(EVEN), 2)
    x, y = np.meshgrid(np.linspace(0, 900, 60), np.linspace(0, 900, 60))
    flat = np.zeros_like(x)
    meadow = geology.cover(beds, x, y, flat + 100.0, flat + 8.0, flat, flat, flat)
    wall = geology.cover(beds, x, y, flat + 100.0, flat + 65.0, flat + 1.0, flat, flat)
    scree = geology.cover(beds, x, y, flat + 100.0, flat + 36.0, flat + 0.1, flat + 1.0, flat)
    assert meadow["stone"].mean() < 0.05 and wall["stone"].mean() > 0.95 and wall["face"].mean() > 0.9
    assert scree["face"].mean() < 0.25


@pytest.mark.parametrize("more", [{"landform": "mountains"}, {"layout": {"crests": [{"line": [[-1500, 1800, 700], [1500, 1800, 700]], "foot": 900}]}}])
@pytest.mark.parametrize("view_width", [0.0, 60.0])
def test_land_carries_its_beds(more, view_width, monkeypatch, tmp_path):
    monkeypatch.setenv("GEOSKY_CACHE", str(tmp_path))
    spec = {"preset": "mountains", "size": 3000.0, "resolution": 193, "view_width": view_width, **more}
    made = terrain.generate(terrain.resolve({**spec, "geology": "limestone"}), 5)
    layers = made.surface["layers"]
    assert {"stone", "face", "level", "bed_r", "bed_g", "bed_b"} <= set(layers)
    assert layers["stone"].max() > 0.9 and layers["stone"].min() < 0.1 and np.isfinite(made.surface["points"]).all()
    plain = terrain.generate(terrain.resolve(spec), 5)
    assert "stone" not in plain.surface["layers"]
    points = made.surface["points"]
    some = np.nonzero(np.hypot(points[:, 0], points[:, 1]) < 1200.0)[0][::997]
    assert made.sampler.height_at(points[some, 0], points[some, 1]) == pytest.approx(points[some, 2], abs=0.6)


def test_a_grid_too_coarse_for_the_beds_keeps_its_shape():
    """Cutting beds into cells wider than they are blurs the mountains and gives nothing for it."""
    beds = geology.Beds(geology.resolve(EVEN), 2)
    grid = slope(45.0, cell=78.0, n=65)
    x, y = grid.mesh_axes()
    grid.z = (grid.z + 60.0 * np.sin(x / 120.0) * np.cos(y / 90.0)).astype(np.float32)
    before = grid.z.copy()
    geology.cut(beds, grid, 0.0, np.random.default_rng(1))
    assert np.array_equal(grid.z, before) and grid.layers["rock"].max() > 0.5


@pytest.mark.parametrize("seed", [1, 7])
def test_beds_do_not_smooth_the_mountains(seed):
    """Walls with beds are at least as rough as the same walls without them, on the mesh without view_width too."""
    def relief(more):
        land = terrain.generate(terrain.resolve({"preset": "mountains", "resolution": 257, **more}), seed)
        x, y = (v.ravel() for v in np.meshgrid(np.arange(-1900, 1900, 16.0), np.arange(-1900, 1900, 16.0)))
        z = land.sampler.height_at(x, y).reshape(238, 238)
        steep = np.hypot(*np.gradient(z, 16.0))
        return np.diff(z, 2, axis=0)[steep[1:-1] > 0.9].std()
    assert relief({"geology": "limestone"}) > 0.95 * relief({})


def test_the_shader_takes_over_where_the_mesh_is_coarse():
    assert geology.carried(1.0) == 1.0 and geology.carried(20.0) == 0.0
    beds, at = geology.Beds(geology.resolve(EVEN), 2), np.zeros(4)
    assert (geology.cover(beds, at, at, at, at + 60, at + 1, at, at, 20.0)["coarse"] == 1.0).all()


def test_blocks_step_over_more_than_one_cell():
    """A step within one cell makes a comb of teeth on a close wall."""
    at = np.linspace(0.0, 12.0, 12001)                                    # a block is 1 wide
    for side in (0.06, 0.3):
        value = geology._blocks(at, 0.37 * at, 0.2 * at, side, side, 3)
        assert value.min() >= 0.0 and value.max() <= 1.0 and value.std() > 0.1
        assert np.abs(np.diff(value)).max() < 2.2 * 0.001 / side * 1.5
    far = geology._blocks(np.array([0.5, 1.5, 2.5]), np.full(3, 0.5), np.full(3, 0.5), 0.1, 0.1, 3)
    assert len(set(far.tolist())) == 3


def test_drawn_land_says_that_it_takes_no_beds():
    p = terrain.resolve({"preset": "dunes", "geology": "sandstone"})
    assert terrain._beds_of(p, 1) is None
