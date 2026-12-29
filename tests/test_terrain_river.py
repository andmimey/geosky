"""Checks on rivers and the history of a valley that run without Blender."""

import numpy as np
import pytest

from geosky.ground import terrain
from geosky.ground import terrain_erosion as erosion
from geosky.ground import terrain_river as rivers

SMALL = {"preset": "river_valley", "resolution": 129}


@pytest.fixture(scope="module")
def history():
    return terrain.History(SMALL, seed=7)


def test_trace_follows_the_valley_and_gains_water_downstream():
    n, cell = 121, 25.0
    x, y = np.meshgrid(np.arange(n) * cell, np.arange(n) * cell)
    middle = 1500.0 + 300.0 * np.sin(y / 700.0)
    z = (0.02 * y + 0.0004 * (x - middle) ** 2).astype(np.float32)
    course = rivers.trace(z, 0.0, 0.0, cell, (1500.0, 1500.0), 400.0, 120.0)
    assert course.y[0] < 200.0 and course.y[-1] > 2200.0, "the course runs from the lower edge far up the valley"
    away = np.abs(course.x - (1500.0 + 300.0 * np.sin(course.y / 700.0)))
    assert np.median(away) < 40.0
    assert np.all(np.diff(course.area) <= 1e-6), "the drained area only grows downstream"


def test_river_coordinates():
    course = rivers.Course(np.zeros(101), np.arange(101) * 10.0, np.linspace(2e6, 1e6, 101), 10.0)
    s, n = course.locate(np.array([30.0, -40.0, 500.0]), np.array([505.0, 200.0, 300.0]), 100.0)
    assert np.allclose(s[:2], [505.0, 200.0], atol=1.0) and np.allclose(n[:2], [30.0, -40.0], atol=0.5)
    assert np.isinf(n[2])


def test_water_runs_downhill_and_the_channel_grows(history):
    river = history._river(1.0)
    assert np.all(np.diff(river.water) >= 0.0), "s counts up the valley, so the water rises with it"
    low, high = river.width[: len(river.width) // 4].mean(), river.width[-len(river.width) // 4:].mean()
    assert low > high
    assert river.facts()["width_here_m"] == pytest.approx(history.params.river_width, rel=0.05)


def test_river_lies_in_its_bed(history):
    river = history._river(1.0)
    s = river.s[len(river.s) // 3: len(river.s) // 2]
    offset = np.interp(s, river.s, river.offset)
    bed = river.shape(np.full(s.size, 1e3), s, offset)
    assert np.all(bed["water"] > bed["z"]), "the middle of the channel is under water"
    side = np.interp(s, river.s, river.floor[1])
    bank = river.shape(np.full(s.size, 1e3), s, np.maximum(0.97 * side, offset + 3.0 * river.width.max()))
    assert np.mean(bank["water"] > bank["z"]) < 0.1, "the edge of the valley floor is dry"


def test_valley_deepens_in_place(history):
    first, middle, last = (history.run.land(age) for age in (0.0, 0.5, 1.0))
    course, p = history.run.course, history.params
    here = np.argmin(np.hypot(course.x - p.stage_x, course.y - p.stage_y))
    depth = [np.percentile(grids[-1].z, 98) - level[here] for grids, level, _ in (first, middle, last)]
    assert depth[0] < depth[1] < depth[2]
    # Neighboring moments differ a little everywhere and nowhere by a jump.
    a, b = (history.run.stage(age).heights[1] for age in (0.50, 0.52))
    assert np.abs(b - a).max() < 0.12 * history.params.relief


def test_relief_is_what_was_asked_for():
    for seed in (3, 7):
        run = terrain.History({**SMALL, "resolution": 257}, seed=seed).run
        assert run.measured_relief() == pytest.approx(run.p.relief, rel=0.2)


def test_run_is_kept_and_read_back(tmp_path):
    made = terrain.History(SMALL, seed=2, cache=str(tmp_path))
    again = terrain.History(SMALL, seed=2, cache=str(tmp_path))
    assert len(list(tmp_path.iterdir())) == 1
    a, b = made.run.stage(0.37), again.run.stage(0.37)
    assert np.allclose(a.heights[1], b.heights[1]) and np.allclose(a.level, b.level)


def test_dam_makes_a_lake():
    land = terrain.generate(terrain.resolve({**SMALL, "lake_dam": 60.0, "lake_distance": 900.0}), 7)
    river = land.river
    behind = (river.s > river.dam["at"]) & (river.level == river.dam["brink"])
    assert behind.sum() * river.course.step > 300.0, "level water reaches some way up the valley"
    assert np.all(river.water[river.s < river.dam["foot"]] < river.dam["brink"])


def test_river_on_ordinary_hills():
    land = terrain.generate(terrain.resolve({"preset": "hills", "resolution": 129, "river_width": 12.0, "river_floor": 80.0}), 1)
    assert land.river is not None and np.isfinite(land.surface["water"]).any()
    here = land.river.course
    i = len(here.x) // 2
    assert land.sampler.water_at(here.x[i], here.y[i]) > -1e6 or land.river.p.river_level < 0.3


def test_the_ground_answers_for_no_points():
    # litter asks where its falling leaves are, and on most days there are none in the air
    land = terrain.generate(terrain.resolve({"preset": "meadow", "resolution": 129}), 1)
    none = np.zeros(0)
    assert land.sampler.height_at(none, none).shape == (0,)
    assert land.sampler.normal_at(none, none).shape == (0, 3)


def test_settling_does_not_depend_on_the_grid():
    steep = []
    for n in (65, 257):
        x = np.linspace(-800.0, 800.0, n)
        z = np.maximum(900.0 - 1.5 * np.hypot(*np.meshgrid(x, x)), 0.0).astype(np.float32)
        cell = x[1] - x[0]
        for _ in range(30):
            z = erosion.settle(z, cell, np.full(z.shape, 0.8, np.float32), 6, 600.0)
        steep.append(z.max())
    assert steep[0] == pytest.approx(steep[1], rel=0.15)


def test_height_above_the_river_has_no_step(history):
    """Mist follows this layer, so an edge in it would show as an edge in the picture."""
    river = history.terrain(1.0).river
    across = np.arange(-0.9 * river.reach(), 0.9 * river.reach(), 2.0)
    for share in (0.3, 0.5, 0.7):
        along = np.full_like(across, share * river.s[-1])
        water = np.interp(along, river.s, river.water)
        made = river.shape(water + 3.0 + 0.5 * np.abs(across), along, across)
        # It rises and falls with the ground, plus a slow climb away from the floor, and nothing else.
        assert np.abs(np.diff(made["above"]) - np.diff(made["z"])).max() < 0.5
        assert made["above"][[0, -1]].min() > 60.0 and made["above"].min() < 0.0
