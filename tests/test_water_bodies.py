"""Ponds, lakes and the sea: what the land holds, how the surface moves, and the light in it. NumPy only."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from geosky import spec
from geosky.water import basin, body, optics, sheet
from geosky.water.surf import Beach, Surf, arrival, wave_number
from geosky.water.waves import PATCHES, Sea, Waves, pace, steepness

GROUPS = {"forest", "meadow", "mountain", "desert", "tundra", "wetland", "coast", "ocean", "city"}


def bowl(x, y):
    """A round hollow 3 m deep in a plain that falls gently to the east, where it runs over first."""
    r = np.hypot(x, y)
    return np.where(r < 40.0, 3.0 * (r / 40.0) ** 2 - 3.0, 0.0) - 0.01 * np.asarray(x, np.float64)


def hill(x, y):
    return -0.05 * np.hypot(x, y)


def shore(x, y):
    """A beach along y = 45, with the sea to the north."""
    return -0.04 * (np.asarray(y, np.float64) - 45.0) + 0.0 * np.asarray(x)


# -------------------------------------------------------------------------------- outline and depth

def test_water_fills_the_hollow_it_is_given():
    pool, notes = basin.fill(bowl, (5, 5), depth=1.5)
    assert not notes and pool.deepest == pytest.approx(1.5, abs=0.03)
    x, y = np.meshgrid(np.linspace(-60, 60, 241), np.linspace(-60, 60, 241))
    wet = bowl(x, y) < pool.water_at(x, y)
    assert np.array_equal(wet, (bowl(x, y) < pool.level) & (np.hypot(x, y) < 40.0))      # the low plain in the east stays dry
    assert pool.area == pytest.approx(wet.sum() * 0.25, rel=0.03)


def test_water_never_stands_higher_than_the_rim():
    pool, notes = basin.fill(bowl, (0, 0), depth=9.0)
    assert pool.level == pytest.approx(-0.4, abs=0.05)                                    # the east side of the rim
    assert "runs over" in notes[0]


def test_a_level_floods_what_is_joined_to_the_place():
    twins = lambda x, y: np.minimum(bowl(x + 60.0, y), bowl(x - 60.0, y))
    pool, _ = basin.fill(twins, (-60, 0), level=-1.6)
    assert pool.water_at(-60.0, 0.0) == pytest.approx(-1.6) and pool.water_at(60.0, 0.0) == -np.inf
    with pytest.raises(ValueError, match="above the level"):
        basin.fill(lambda x, y: 0.0 * x + 5.0, (0, 0), level=1.0)


def test_a_hill_holds_no_water_until_a_basin_is_dug():
    with pytest.raises(ValueError, match="radius"):
        basin.fill(hill, (30, 0), depth=1.0)
    pool, _ = basin.fill(hill, (30, 0), depth=1.4, radius=9.0, seed=2)
    assert 1.1 < pool.deepest <= 1.401
    assert 0.4 < pool.area / (np.pi * 81.0) < 1.8
    x, y = np.meshgrid(np.linspace(0, 60, 301), np.linspace(-30, 30, 301))
    dug = pool.basin.ground(x, y, hill(x, y))
    far = np.hypot(x - 30, y) > 28
    assert np.array_equal(dug[far], hill(x, y)[far])
    # held on every side: no way out of the basin lies below the water
    z = basin.Window(0.0, -30.0, 0.2, dug)
    assert basin.brim(z.values, z.nearest(*pool.lowest)) >= pool.level - 0.01


def test_the_ground_does_not_jump_at_the_edge_of_a_basin():
    pool, _ = basin.fill(hill, (30, 0), depth=1.4, radius=9.0, seed=5)
    x = np.linspace(0, 60, 6001)
    z = pool.basin.ground(x, 0.0 * x + 1.0, hill(x, 1.0))
    assert np.abs(np.diff(z)).max() < 0.012                                                # over one centimeter of way


def test_the_same_seed_digs_the_same_basin():
    one, two, other = (basin.Basin.dig(hill, 0, 0, 10.0, 1.0, seed=s) for s in (4, 4, 5))
    assert np.array_equal(one.rise.values, two.rise.values) and not np.array_equal(one.rise.values, other.rise.values)


def test_flood_follows_only_open_cells():
    rng = np.random.default_rng(1)
    open_ = rng.random((60, 70)) < 0.62
    open_[30, 30] = True
    got = basin.flood(open_, (30, 30))
    want, todo = np.zeros_like(open_), [(30, 30)]
    while todo:
        j, i = todo.pop()
        if 0 <= j < 60 and 0 <= i < 70 and open_[j, i] and not want[j, i]:
            want[j, i] = True
            todo += [(j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)]
    assert np.array_equal(got, want)


# -------------------------------------------------------------------------------------- open water

def test_waves_have_the_height_the_spectrum_gives():
    sea = Sea(wind=8.0, wind_toward=60.0, fetch=150000.0, swell=1.0, swell_toward=150.0, swell_period=9.0)
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-2000, 2000, (2, 40000))
    heights = np.concatenate([Waves(sea, seed, 3.0).heights(x, y) for seed in range(3)])
    assert 4.0 * heights.std() == pytest.approx(sea.height, rel=0.12)
    assert abs(heights.mean()) < 0.05 * sea.height


def test_water_is_a_mirror_without_wind_and_rougher_with_more():
    slopes = [Waves(Sea(wind=w, fetch=2000.0), 1, 0.0, PATCHES[1]) for w in (0.5, 3.0, 8.0)]
    whole = [sum(p.slope for p in s.patches) + s.sea.slope_beyond(s.finest) for s in slopes]
    assert whole[0] < 1e-4 and whole[0] < whole[1] < whole[2]
    assert whole[2] == pytest.approx(steepness(8.0), rel=0.25)


def test_the_surface_moves_on_smoothly():
    sea = Sea(wind=9.0, wind_toward=90.0, fetch=150000.0, swell=1.5)
    x, y = np.random.default_rng(3).uniform(-300, 300, (2, 5000))
    now, soon, later = (Waves(sea, 1, t).heights(x, y) for t in (10.0, 10.04, 10.08))
    first, second = soon - now, later - soon
    assert np.abs(first).max() < 0.04 * 3.0 * sea.height                                   # no point rises faster than a few meters a second
    assert np.abs(second - first).max() < 0.3 * np.abs(first).max()                        # and it keeps on the way it was going
    slopes = [Waves(sea, 1, t).patch_images()[1] for t in (10.0, 10.04)]
    assert np.abs(slopes[1][..., :2] - slopes[0][..., :2]).std() < 0.25 * slopes[0][..., :2].std()
    assert np.abs(slopes[1][..., 3] - slopes[0][..., 3]).max() < 0.25                      # foam comes and goes slowly


def test_more_wind_changes_the_surface_a_little_at_a_time():
    x, y = np.random.default_rng(4).uniform(-300, 300, (2, 5000))
    one, two = (Waves(Sea(wind=w, fetch=150000.0), 1, 5.0).heights(x, y) for w in (8.0, 8.1))
    assert np.abs(two - one).max() < 0.12 * np.abs(one).max()


def test_the_same_seed_gives_the_same_water():
    x, y = np.random.default_rng(5).uniform(-50, 50, (2, 100))
    a, b, c = (Waves(Sea(wind=6.0), s, 2.0).heights(x, y) for s in (7, 7, 8))
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_long_waves_run_faster_and_slow_down_in_shallow_water():
    k = 2.0 * np.pi / np.array([100.0, 10.0])
    speed = pace(k) / k
    assert speed == pytest.approx([12.5, 3.95], rel=0.01)
    assert (pace(k, 2.0) / k)[0] == pytest.approx(np.sqrt(9.81 * 2.0), rel=0.02)
    assert pace(np.zeros(3)).tolist() == [0.0, 0.0, 0.0]


# -------------------------------------------------------------------------------------------- surf

@pytest.fixture(scope="module")
def beach():
    return Beach.around(shore, 0.0, (0.0, 45.0), 8.0, 160.0, reach=300.0, cells=201)


def test_a_crest_turns_toward_the_beach(beach):
    t = beach.when
    gy, gx = np.gradient(t.values, t.cell)
    bearing = lambda y: np.degrees(np.arctan2(gx[t.nearest(0, y)], gy[t.nearest(0, y)])) % 360.0
    assert abs(bearing(250.0) - 160.0) < 8.0                                               # far out as it came
    assert abs(bearing(52.0) - 180.0) < abs(bearing(250.0) - 180.0) - 5.0                  # near the shore more nearly straight at it


def test_arrival_is_distance_over_speed():
    deep = np.full((41, 41), 1.0)
    deep[:, 30:] = 50.0
    when = arrival(deep, 10.0, 12.0, 270.0)
    speed = 2.0 * np.pi / 12.0 / wave_number(12.0, 1.0)
    assert (when[20, 5] - when[20, 25]) == pytest.approx(200.0 / speed, rel=0.02)


def test_breakers_fit_the_depth_and_move_smoothly(beach):
    x, y = np.meshgrid(np.linspace(-40, 40, 81), np.linspace(20, 160, 281))
    depth = -shore(x, y)
    frames = [Surf(beach, 1.0, 8.0, 160.0, 3, t).at(x, y, depth) for t in np.arange(20.0, 21.0, 0.04)]
    for one in frames:
        assert np.isfinite(one["rise"]).all() and 0.0 <= one["foam"].min() and one["foam"].max() <= 1.0
        swim = depth > 0.7
        assert (one["rise"][swim] / depth[swim]).max() < 1.0
    # A crest is a few meters thick and runs a few meters a second, so foam may turn up at a point within a few pictures, but not in one.
    # On the sand the edge of the water itself moves, and with it its foam.
    jump = [np.abs(b["foam"] - a["foam"])[swim].max() for a, b in zip(frames, frames[1:])]
    lift = [np.abs(b["rise"] - a["rise"]).max() for a, b in zip(frames, frames[1:])]
    assert max(jump) < 0.45 and max(lift) < 0.35
    assert np.mean([np.abs(b["foam"] - a["foam"]).mean() for a, b in zip(frames, frames[1:])]) < 0.02


def test_waves_run_up_the_sand_and_no_farther(beach):
    y = np.linspace(20, 60, 401)
    x, highest = np.zeros_like(y), 0.0
    for t in np.arange(0.0, 40.0, 0.5):
        one = Surf(beach, 1.0, 8.0, 160.0, 3, t).at(x, y, -shore(x, y))
        wet = one["rise"] - shore(x, y) > 0.0
        highest = max(highest, float(shore(x, y)[wet].max()))
    run = beach.runup(1.0, 8.0)
    assert 0.3 < run < 1.5 and 0.5 * run < highest < 2.0 * run


def test_the_edge_of_the_water_moves_no_faster_than_water_runs(beach):
    x, y = np.meshgrid(np.linspace(-40, 40, 41), np.arange(20.0, 56.0, 0.05))
    edges, foam = [], []
    for t in np.arange(0.0, 24.0, 0.1):
        now = Surf(beach, 1.0, 8.0, 160.0, 3, t).at(x, y, -shore(x, y))
        wet = now["rise"] - shore(x, y) > 0.0
        foam.append(np.where(wet, now["foam"], 0.0)[y[:, 0] < 46.0])
        edges.append(np.where(wet.any(axis=0), y[np.argmax(wet, axis=0), 0], np.nan))       # the place highest up the beach that is wet
    speed = np.abs(np.diff(edges, axis=0)) / 0.1
    assert np.nanmax(speed) < 9.0 and np.nanpercentile(speed, 99.0) < 5.0
    assert np.nanmin(np.ptp(edges, axis=0)) > 2.0                                            # and it does move
    # Foam comes up the beach with the front of the water, not everywhere at once.
    assert max(np.mean(b - a > 0.25) for a, b in zip(foam, foam[2:])) < 0.03


# ------------------------------------------------------------------------------------------- light

def test_clear_water_is_blue_and_what_is_in_it_shows():
    clear, peaty, muddy = optics.water(0.02, 0.1, 0.05, 0.5), optics.water(14.0, 1.0, 0.5, 0.5), optics.water(0.5, 2.0, 200.0, 0.9)
    assert clear.deep[2] > clear.deep[1] > clear.deep[0]
    assert peaty.deep[0] >= peaty.deep[2] and max(peaty.deep) < 0.02
    assert muddy.deep[0] > muddy.deep[2] and max(muddy.deep) > 0.05
    assert clear.sight > 15.0 > 3.0 > peaty.sight > muddy.sight


def test_color_is_lost_with_depth_red_first():
    lake = optics.water(0.1, 0.5, 0.4, 0.2)
    shallow, deep = lake.seen_through(0.3, 2.0), lake.seen_through(6.0, 2.0)
    assert np.all(np.asarray(deep) < np.asarray(shallow)) and deep[0] < 0.3 * deep[1]


# ---------------------------------------------------------------------------------- the whole thing

def test_every_preset_is_described_and_placed():
    for name, preset in body.PRESETS.items():
        assert preset["description"].endswith(".") and preset["environments"] and set(preset["environments"]) <= GROUPS, name
        assert not body.resolve({"preset": name}).notes, name
    assert {e for p in body.PRESETS.values() for e in p["environments"]} == GROUPS
    assert body.ENVIRONMENTS == tuple(e for e in body.ENVIRONMENTS if e in GROUPS)
    with pytest.raises(ValueError, match="Unknown water preset"):
        body.resolve({"preset": "ocean_of_storms"})


def flat_land(height_at):
    """Just enough of a Terrain to lay water into."""
    from geosky.ground.terrain import TerrainParams
    from geosky.ground.terrain_mesh import PointSampler

    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-50, 50, 101), np.linspace(-50, 50, 101)))
    points = np.stack([x, y, height_at(x, y)], axis=1).astype(np.float32)
    return SimpleNamespace(params=TerrainParams(size=100.0), surface={"points": points, "layers": {"slope": np.zeros(x.size, np.float32)}, "water": None},
                           sampler=PointSampler(lambda px, py: (np.asarray(height_at(px, py), np.float64), None)), water_level=None, river=None, shore={})


def test_a_pond_is_laid_into_the_land():
    land = flat_land(hill)
    before = land.surface["points"].copy()
    pond, = body.plan([{"preset": "pond", "at": [20, 0]}], land, seed=3)
    s, points = land.sampler, land.surface["points"]
    x, y = pond.pool.lowest
    assert s.under_water(x, y) and not s.under_water(-20.0, 0.0)
    assert s.water_at(x, y) - s.height_at(x, y) == pytest.approx(pond.pool.deepest, abs=0.02)
    assert np.allclose(points[:, 2], s.height_at(points[:, 0], points[:, 1]), atol=1e-3) and not np.array_equal(points, before)
    above, dry = land.surface["layers"]["shore"], land.surface["layers"]["dry"]
    wet = s.under_water(points[:, 0], points[:, 1])
    assert np.all(above[wet] < 0.0) and np.all(dry[wet] == 0.0) and dry[np.hypot(points[:, 0] - 20, points[:, 1]) > 35].min() == 1.0
    assert land.shore["mud"] == pond.params.mud


def test_the_surface_covers_the_water_and_carries_its_depth():
    land = flat_land(hill)
    pond, = body.plan([{"preset": "pond", "at": [20, 0]}], land, seed=3)
    eye = sheet.Eye(20.0, -22.0, 1.6, 0.0, 50.0, 0.08)
    made = body.surface(pond, eye, body.state(pond))
    at, depth = made.layers["rest"], made.layers["depth"]
    want = np.maximum(pond.pool.level - land.sampler.height_at(at[:, 0], at[:, 1]), 0.0)
    assert np.allclose(depth, want, atol=0.02) and depth.max() == pytest.approx(pond.pool.deepest, abs=0.05)
    assert np.allclose(made.points[:, 2], pond.pool.level, atol=0.02)
    starts = np.concatenate([[0], np.cumsum(made.sizes)[:-1]])
    a, b, c = (made.points[made.corners[starts + i]] for i in range(3))
    assert np.all(np.cross(b - a, c - a)[:, 2] > -1e-9)                                    # every cell faces up
    # all of the pond is there: the cells together are as large as the water, and a little more at the edge
    sides = [made.points[made.corners[starts + i]] for i in range(3)] + [made.points[made.corners[starts + made.sizes - 1]]]
    area = 0.5 * np.abs((sides[2] - sides[0])[:, 0] * (sides[3] - sides[1])[:, 1] - (sides[2] - sides[0])[:, 1] * (sides[3] - sides[1])[:, 0]).sum()
    assert pond.pool.area * 0.97 < area < pond.pool.area * 1.5


def test_a_sea_needs_no_land_and_a_pond_does():
    sea, = body.plan([{"preset": "sea"}], None, seed=1)
    made = body.surface(sea, sheet.Eye(0, 0, 4.0, 0.0, 40.0, 0.2), body.state(sea))
    assert 0.5 < np.ptp(made.points[np.hypot(*made.points[:, :2].T) < 300.0, 2]) < 6.0
    with pytest.raises(ValueError, match="terrain"):
        body.plan([{"preset": "pond"}], None)


def test_a_beach_gets_surf_that_comes_in_from_the_sea():
    land = flat_land(lambda x, y: -0.04 * (np.asarray(y, np.float64) - 20.0))
    sea, = body.plan([{"preset": "sea", "level": 0.0}], land, seed=1)
    assert sea.surf_at[1] == pytest.approx(20.0, abs=30.0) and 150.0 < sea.params.swell_direction < 230.0
    assert land.surface["layers"]["shore"].min() < -1.0


# ---------------------------------------------------------------------------------------- the spec

def test_a_spec_writes_water_like_every_other_part():
    read = lambda w: spec.normalize({"water": w})
    assert read("sea")["water"] == {"drop": [], "body": [{"preset": "sea"}]}
    assert read({"preset": "pond", "at": [1, 2]})["water"]["body"] == [{"preset": "pond", "at": [1, 2]}]
    both = read([{"preset": "lake", "level": 2}, {"drop": {"on": "trees.0"}}])
    assert both["water"] == {"drop": [{"on": "trees.0"}], "body": [{"preset": "lake", "level": 2}]} and not both["notes"]
    assert spec.normalize({k: v for k, v in both.items() if k != "notes"})["water"] == both["water"]
    assert any("water.level" in n for n in read({"level": 2})["notes"])
    for water, path in (("sea", "water.time"), ([{"preset": "lake"}, "sea"], "water.1.time")):
        film = {"water": water, "sequence": {"frames": 3, "vary": {path: [0, 1]}}}
        assert spec.normalize(spec.at_frame(film, 1))["water"]["body"][-1] == {"preset": "sea", "time": 0.5}
        assert spec.at_frame({**spec.normalize(film), "sequence": film["sequence"]}, 1)["water"]["body"][-1]["time"] == 0.5


def test_nothing_here_needs_blender():
    code = "import sys, geosky.water.body, geosky.water.look; assert 'bpy' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
