"""Waves that break: their cross-section, how they come in over bars, the foam they leave, and what they do around rocks. NumPy only."""

import numpy as np
import pytest

from geosky.water import body, profile, sheet, spray, things
from geosky.water.breakers import SIZES, Bars, Breakers, Coast
from tests.test_water_bodies import flat_land


def shore(x, y):
    """A beach along y = 45, with the sea to the north."""
    return -0.045 * (np.asarray(y, np.float64) - 45.0) + 0.0 * np.asarray(x)


@pytest.fixture(scope="module")
def coast():
    return Coast.made(shore, 0.0, (0.0, 45.0), 1.2, 9.0, 165.0, reach=260.0, cells=201)


def breakers(coast, time, **more):
    return Breakers(coast, 1.2, 9.0, 165.0, 3, time, **more)


# --------------------------------------------------------------------------------- the cross-section

def test_a_wave_stands_up_throws_its_lip_and_ends_as_a_step():
    u = np.linspace(0.0, profile.AHEAD, 400)
    for thrown in (0.0, 1.0):
        for stage in (-1.0, -0.4, 0.0, 0.5, 1.0, 2.5):
            dx, z, white = profile.front(u, np.full_like(u, stage), np.full_like(u, thrown))
            assert np.isfinite([dx, z, white]).all() and -0.35 < z.min() and z.max() < 1.25 and 0.0 <= white.min() <= white.max() <= 1.0
    place = lambda stage, thrown: u + profile.front(u, np.full_like(u, stage), np.full_like(u, thrown))[0]
    assert np.all(np.diff(place(-1.0, 1.0)) > 0.0)                       # a round wave has no overhang
    assert np.diff(place(0.5, 1.0)).min() < 0.0                          # a plunging one has


def test_the_slope_of_the_bed_decides_how_a_wave_breaks():
    assert profile.similarity(0.02, 1.2, 9.0) < 0.4 < 0.8 < profile.similarity(0.11, 1.2, 12.0)


# --------------------------------------------------------------------------------------- coming ashore

def test_high_waves_break_farther_out(coast):
    first = coast.ways[..., 1]
    j = np.arange(first.shape[1])
    y = coast.when.y0 + j * coast.when.cell
    middle = first.shape[2] // 2
    breaks = [y[(first[k, :, middle] > 0.0) & (y > 47.0)].max() for k in range(SIZES.size)]
    assert np.all(np.diff(breaks) >= 0.0) and breaks[-1] > breaks[0] + 15.0


def test_a_wave_is_never_much_higher_than_the_water_is_deep(coast):
    depth = np.maximum(coast.depth.values, 0.05)
    swim = depth > 0.4
    swim[:30] = swim[-30:] = swim[:, :30] = swim[:, -30:] = False        # the surf fades out toward the rim of its area
    assert (coast.ways[..., 0][:, swim] / depth[swim]).max() < 1.35


def test_the_surf_is_whole_and_moves_on_smoothly(coast):
    x, y = np.meshgrid(np.linspace(-40, 40, 81), np.linspace(20, 150, 261))
    depth = -shore(x, y)
    frames = [breakers(coast, t).at(x, y, depth, 0.5) for t in np.arange(20.0, 20.5, 0.04)]
    for one in frames:
        for name in ("east", "north", "rise", "foam", "milk", "formed"):
            assert np.isfinite(one[name]).all(), name
        assert 0.0 <= one["foam"].min() and one["foam"].max() <= 1.0 and np.abs(one["rise"]).max() < 3.5
    assert np.mean([np.abs(b["foam"] - a["foam"]).mean() for a, b in zip(frames, frames[1:])]) < 0.03
    assert np.mean([np.abs(b["rise"] - a["rise"]).mean() for a, b in zip(frames, frames[1:])]) < 0.03
    again = breakers(coast, 20.0).at(x, y, depth, 0.5)
    assert np.array_equal(again["rise"], frames[0]["rise"])


def test_waves_come_in_sets_and_no_crest_is_even(coast):
    along = np.linspace(-120.0, 120.0, 200)
    tops = np.array([breakers(coast, 0.0).crest(np.full(along.size, float(n)), along)[1] for n in range(40)])
    assert tops.mean(axis=1).std() > 0.12 and tops.std(axis=1).mean() > 0.12
    even = np.array([breakers(coast, 0.0, sets=0.0).crest(np.full(along.size, float(n)), along)[1].mean() for n in range(40)])
    assert even.std() < tops.mean(axis=1).std()


def test_tongues_run_up_the_sand_unequally(coast):
    x, y = np.meshgrid(np.linspace(-60, 60, 121), np.arange(20.0, 50.0, 0.1))
    highest = np.full(121, 99.0)
    for t in np.arange(0.0, 18.0, 0.5):
        wet = (breakers(coast, t).at(x, y, -shore(x, y), 0.3)["rise"].reshape(x.shape) - shore(x, y)) > 0.0
        highest = np.minimum(highest, np.where(wet.any(axis=0), y[np.argmax(wet, axis=0), 0], 99.0))
    assert 1.0 < np.std(highest) < 12.0 and highest.max() < 46.0


def test_bars_are_laid_under_the_surf_only():
    y = np.linspace(-20.0, 250.0, 400)
    for x in (0.0, 37.0):
        change = Bars(None, 0.0, 1.2, 0.8, 5).ground(np.full_like(y, x), y, shore(x, y)) - shore(x, y)
        assert np.all(np.abs(change[y < 45.0]) < 1e-6) and np.abs(change).max() > 0.1 and np.abs(change[-20:]).max() < 0.05


def test_spray_flies_where_waves_break(coast):
    eye = sheet.Eye(0.0, 30.0, 2.0, 0.0, 60.0, 0.06)
    drops = spray.off_breakers(breakers(coast, 20.0), 0.0, eye, 1.0)
    assert len(drops.radii) > 50 and drops.radii.max() < 0.2 and np.isfinite(drops.points).all()
    assert drops.points[:, 1].min() > 40.0 and len(spray.off_breakers(breakers(coast, 20.0), 0.0, eye, 0.0).radii) == 0


# ------------------------------------------------------------------------------------- around things

def block(size=1.0, cells=12):
    """The skin of a cube of side 2 ``size`` around the origin, as points and edges."""
    a = np.linspace(-size, size, cells)
    points = np.stack(np.meshgrid(a, a, a, indexing="ij"), axis=-1).reshape(-1, 3)
    n = np.arange(points.shape[0]).reshape(cells, cells, cells)
    edges = [np.stack([np.moveaxis(n, k, 0)[:-1].ravel(), np.moveaxis(n, k, 0)[1:].ravel()], axis=1) for k in range(3)]
    edges, outer = np.concatenate(edges), np.abs(points).max(axis=1) > size - 1e-9
    same = (np.abs(points[edges[:, 0]]) > size - 1e-9) & (np.abs(points[edges[:, 1]]) > size - 1e-9)
    return points, edges[outer[edges].all(axis=1) & same.any(axis=1)]


def steep_shore(x, y):
    return -0.07 * (np.asarray(y, np.float64) - 45.0) + 0.0 * np.asarray(x)


@pytest.fixture(scope="module")
def steep_coast():
    return Coast.made(steep_shore, 0.0, (0.0, 45.0), 1.5, 11.0, 165.0, reach=200.0, cells=201, plunges=1.0)


def test_foam_is_not_drawn_out_into_stripes_on_a_steep_beach(steep_coast):
    h, drawn = 0.1, []
    x, y = np.meshgrid(np.arange(-15.0, 15.0, h), np.arange(40.0, 75.0, h))
    for time in (24.0, 27.0, 30.0, 33.0):
        here = Breakers(steep_coast, 1.5, 11.0, 165.0, 3, time).at(x, y, -steep_shore(x, y))
        place = here["froth"].reshape(*x.shape, 2)
        turn = np.linalg.svd(np.stack([np.gradient(place, h, axis=1), np.gradient(place, h, axis=0)], -1), compute_uv=False)
        drawn.append((1.0 / np.maximum(turn[..., 1], 1e-3))[here["foam"].reshape(x.shape) > 0.15])
    assert np.mean(np.concatenate(drawn) > 4.0) < 0.015


def test_drops_leave_the_edge_of_a_sheet_that_is_thrown(steep_coast):
    surf = Breakers(steep_coast, 1.5, 11.0, 165.0, 3, 27.0)
    eye = sheet.Eye(0.0, 30.0, 2.0, 0.0, 70.0, 0.04)
    rolled = Coast.made(steep_shore, 0.0, (0.0, 45.0), 1.5, 11.0, 165.0, reach=200.0, cells=201, plunges=0.0)
    assert spray.off_breakers(surf, 0.0, eye).points.shape[0] > 1.5 * spray.off_breakers(Breakers(rolled, 1.5, 11.0, 165.0, 3, 27.0), 0.0, eye).points.shape[0]


def test_the_outline_of_a_rock_is_taken_at_the_waterline():
    points, edges = block()
    one = things.section(points, edges, 0.2)
    assert one.radii.min() == pytest.approx(1.0, abs=0.08) and one.radii.max() == pytest.approx(2.0 ** 0.5, abs=0.08) and one.tall == pytest.approx(0.8)
    assert things.section(points, edges, 1.5) is None and things.section(points, edges, -1.5) is None
    assert one.outside(3.0, 0.0) == pytest.approx(2.0, abs=0.05) and one.outside(0.0, 0.0) < -0.8


def test_the_sea_surges_around_a_rock_and_leaves_foam(coast):
    rock = things.Thing.round(0.0, 62.0, 1.5)
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-20, 20, 81), np.linspace(50, 80, 61)))
    near = np.abs(rock.outside(x, y)) < 0.8
    rises, foams = [], []
    for t in np.arange(0.0, 18.0, 1.0):
        wash = things.surge([rock], breakers(coast, t), x, y)
        assert np.isfinite(wash.rise).all() and 0.0 <= wash.foam.min() and wash.foam.max() <= 1.0 and 0.0 <= wash.shade.min()
        assert np.all(wash.foam[rock.outside(x, y) > 14.0] == 0.0)
        rises.append(wash.rise[near].mean())
        foams.append(wash.foam[near].mean())
    assert np.ptp(rises) > 0.05 and max(foams) > 0.25


def test_a_wave_throws_water_up_the_front_of_a_rock(coast):
    rock, eye = things.Thing.round(0.0, 62.0, 1.5, tall=2.0), sheet.Eye(0.0, 30.0, 2.0, 0.0, 60.0, 0.06)
    thrown = [spray.off_things([rock], breakers(coast, t), 0.0, eye) for t in np.arange(0.0, 18.0, 0.5)]
    counts = np.array([len(d.radii) for d in thrown])
    assert counts.max() > 100 and (counts == 0).mean() > 0.3                                 # when a wave comes, and not between two
    fullest = thrown[int(counts.argmax())].points
    assert fullest[:, 1].mean() > 62.0 and 0.0 < fullest[:, 2].max() < 8.0


def test_wind_does_not_reach_behind_a_rock():
    rock = things.Thing.round(0.0, 0.0, 1.0, tall=1.0)
    left = things.lee([rock], np.array([3.0, -3.0, 0.0, 60.0]), np.array([0.0, 0.0, 5.0, 0.0]), 90.0)
    assert left[0] < 0.6 and np.allclose(left[1:3], 1.0) and left[3] > 0.95


# -------------------------------------------------------------------------------------- from the spec

def test_a_surf_beach_is_asked_for_by_name():
    land = flat_land(lambda x, y: -0.04 * (np.asarray(y, np.float64) - 20.0))
    sea, = body.plan([{"preset": "surf_beach", "level": 0.0}], land, seed=1)
    assert isinstance(sea.beach, Coast)
    made = body.surface(sea, sheet.Eye(0.0, 5.0, 2.0, 0.0, 50.0, 0.25), body.state(sea))
    assert np.isfinite(made.points).all() and {"formed", "milk", "froth"} <= set(made.layers) and made.layers["foam"].max() > 0.5


def test_old_seas_keep_their_even_surf():
    for name in ("sea", "calm_sea", "rough_sea", "lagoon"):
        p = body.resolve({"preset": name})
        assert p.surf == "even" and p.wakes == 0.0 and p.margin == 0.0
