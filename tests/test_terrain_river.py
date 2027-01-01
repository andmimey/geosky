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


def test_gravel_bars_lay_the_river_out_in_pools_and_runs(history):
    usual = history._river(1.0)
    asked = terrain.History({**SMALL, "gravel_bars": True}, seed=7)
    river = asked._river(1.0)
    assert np.all(np.diff(river.water) >= 0.0), "the water still runs downhill"
    assert np.std(river.main / river.width) > 1.3 * np.std(usual.main / usual.width), "wide pools and narrow runs"
    assert len(river.threads) == 1, "one side arm around the islands"
    assert np.all(np.abs(river.offset) <= river.floor.min(axis=0)), "the channel stays on the valley floor"
    # Plants have taken a good part of the gravel, and the bed under the water has kept its own.
    s = np.repeat(river.s[len(river.s) // 3: len(river.s) // 2], 41)
    across = np.tile(np.linspace(-3.0, 3.0, 41), len(s) // 41) * np.interp(s, river.s, river.width)
    dry = []
    for one in (usual, river):
        bed = one.shape(np.full(s.size, 1e3), s, np.interp(s, one.s, one.offset) + across)
        above = bed["z"] > bed["water"]
        dry.append(bed["gravel"][above].mean())
        assert bed["gravel"][bed["water"] - bed["z"] > 1.0].mean() > 0.9
    assert dry[1] < 0.8 * dry[0]


SEEN = {**SMALL, "resolution": 257, "view_width": 60.0}


def test_cliff_bands_leave_the_river_alone():
    usual = terrain.generate(terrain.resolve(SEEN), 7)
    rocky = terrain.generate(terrain.resolve({**SEEN, "cliff_bands": True}), 7)
    a, b = usual.surface["points"], rocky.surface["points"]
    assert a.shape == b.shape and np.array_equal(a[:, :2], b[:, :2])
    change, above = np.abs(a[:, 2] - b[:, 2]), usual.surface["layers"]["above"]
    assert change.max() > 15.0, "cliffs and ledges on the steep faces"
    assert change[above < 5.0].max() < 1e-3, "the river and its banks stay"
    layers = rocky.surface["layers"]
    assert layers["talus"].max() > 0.5 and 0.0 <= layers["talus"].min() and layers["talus"].max() <= 1.0
    assert {"talus", "bedding"}.isdisjoint(usual.surface["layers"])
    # Plants and cameras are placed with the sampler. It has to know about the ledges.
    near = np.flatnonzero((np.hypot(*(b[:, :2].T - [[rocky.params.stage_x], [rocky.params.stage_y]])) < 2500.0) & (change > 1.0))[::50]
    assert near.size > 20
    assert np.median(np.abs(rocky.sampler.height_at(b[near, 0], b[near, 1]) - b[near, 2])) < 2.0


def test_ledges_meet_between_two_beds():
    """The step of one bed and that of the next come to the same height halfway between them: no crack runs along the face."""
    x, y = np.zeros(20001), np.zeros(20001)
    z = np.linspace(200.0, 1200.0, 20001)
    add, bed = terrain.peak_ledge(x, y, z, np.full_like(z, 2.0), 7, np.zeros_like(z), 5000.0)
    assert np.abs(np.diff(add)).max() < 1.0 and np.ptp(add) > 20.0
    assert np.all((bed >= 0.0) & (bed <= 1.0))
    lost, _ = terrain.peak_ledge(x, y, z, np.full_like(z, 2.0), 7, np.ones_like(z), 5000.0)
    assert np.ptp(lost) < 0.5 * np.ptp(add), "a chute cuts through the beds"


def test_nothing_new_unless_it_is_asked_for():
    p = terrain.resolve({"preset": "river_valley"})
    assert not any((p.cliff_bands, p.gravel_bars, p.slope_belts, p.floodplain, p.drifting_mist, p.clear_slopes, p.snowfields, p.rockfalls))
    assert p.split_rock == "none" and p.near_trees is None


PEAKS = {**SEEN, "relief": 2000.0, "peaks": 0.55, "snow_line": 650.0, "cliff_bands": True}


@pytest.fixture(scope="module")
def peaks():
    return terrain.History(PEAKS, seed=7)


def changed(history, **options):
    """The land of ``history`` at its full age with other options that leave its erosion as it is."""
    usual = history.params
    history.params = terrain.resolve({**PEAKS, **options})
    try:
        return history.terrain(1.0)
    finally:
        history.params = usual


def places(land):
    """Meters to the right and ahead of the stage, heights and layers of every point of the land."""
    from geosky.ground.terrain_shape import from_stage
    points = land.surface["points"]
    return *from_stage(points[:, 0], points[:, 1], land.params), points[:, 2], land.surface["layers"]


def test_snow_gathers_in_gullies_and_changes_the_peaks_only(peaks):
    usual, snowy = peaks.terrain(1.0), changed(peaks, snowfields=True)
    _, ahead, before, _ = places(usual)
    _, _, after, layers = places(snowy)
    change = np.abs(after - before)
    assert change.max() > 10.0
    assert change[ahead < 0.5 * snowy.params.peaks_distance].max() < 1e-3, "the gorge stays as it was"
    assert {"catch", "peaks"} <= set(layers) and {"catch", "peaks"}.isdisjoint(usual.surface["layers"])
    high = (layers["peaks"] > 0.9) & (after > 500.0)
    flow = layers["flow"]
    assert layers["catch"][high & (flow > 0.6)].mean() > layers["catch"][high & (flow < 0.2)].mean() + 50.0, "more snow in the gullies"


def test_rock_falls_where_it_is_told_to(peaks):
    place = (500.0, 1700.0, 150.0, 200.0)
    usual, fallen = peaks.terrain(1.0), changed(peaks, rockfalls=[place])
    right, ahead, before, _ = places(usual)
    _, _, after, layers = places(fallen)
    scar, away = layers["scar"] > 0.3, np.hypot(right - place[0], ahead - place[1])
    assert scar.any() and away[scar].max() < 400.0, "the scar lies at the place"
    assert np.median((after - before)[layers["scar"] > 0.8]) < -5.0, "rock is missing there"
    more = layers["talus"] - usual.surface["layers"]["talus"]
    blocks = more > 0.3
    assert blocks.any() and before[blocks].mean() < before[scar].mean(), "and lies below it"
    assert np.abs(after - before)[away > 1100.0].max() < 1e-3, "nothing changes farther off"
    with pytest.raises(ValueError, match="rockfalls"):
        terrain.resolve({**PEAKS, "rockfalls": [[500.0, 1700.0]]})


def test_one_side_of_the_rock_is_split(peaks):
    usual = places(peaks.terrain(1.0))[2]
    for side, sign in (("right", 1.0), ("left", -1.0)):
        right, _, after, layers = places(changed(peaks, split_rock=side))
        change = np.abs(after - usual)
        assert change[sign * right > 300.0].max() > 5.0 and change[sign * right < 40.0].max() < 1e-3
        assert layers["split"].max() > 0.9
    both = places(changed(peaks, split_rock="both"))[3]["split"]
    assert both[right > 300.0].max() > 0.9 and both[right < -300.0].max() > 0.9


def test_single_trees_stand_where_the_camera_sees_groves(peaks):
    from geosky.ground import terrain_trees
    camera = {"height": 190.0, "pitch": -2.2, "lens": 33.0}
    land = changed(peaks, tree_line=445.0, slope_belts=True, near_trees=camera)
    ground, scale, above = terrain_trees.sites(land, 7)
    assert len(scale) > 500 and np.array_equal(ground, terrain_trees.sites(land, 7)[0])
    off = np.abs(land.sampler.height_at(ground[:, 0], ground[:, 1]) - ground[:, 2])
    assert np.median(off) < 1.5, "they stand on the ground"
    assert above.min() > 0.5 and ground[:, 2].max() < 445.0 + 200.0, "out of the water and below the tree line"
    x, y = ground[:, 0] - land.params.stage_x, ground[:, 1] - land.params.stage_y
    near, far = terrain_trees.reach(land.params)
    assert np.hypot(x, y).max() <= far * 1.01 and near < far
    assert np.all(np.abs(x) < y * (18.0 / 33.0 + 0.03) + 30.0), "only in the picture"
    small = terrain.resolve({**PEAKS, "near_trees": {**camera, "pixels": 600}})
    assert terrain_trees.reach(small)[1] == pytest.approx(far / 4.0), "a smaller picture needs them less far out"
    with pytest.raises(ValueError, match="near_trees"):
        terrain.resolve({**PEAKS, "near_trees": {"height": 190.0}})


def test_a_near_tree_is_a_small_mesh_of_its_own():
    from geosky.ground import terrain_trees
    one, other = terrain_trees.conifer(3), terrain_trees.conifer(4)
    assert one.loops.max() == len(one.verts) - 1 and one.loop_start[-1] + one.loop_total[-1] == len(one.loops)
    assert 15.0 < one.verts[:, 2].max() < 21.0 and np.hypot(*one.verts[:, :2].T).max() < 5.0
    assert len(one.attributes["gs_needles"]) == len(one.verts)
    assert one.verts.shape != other.verts.shape or not np.array_equal(one.verts, other.verts)
