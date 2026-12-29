"""The way of a drop: on wood, on heights, on bark, on a mesh, and the trail it leaves. Runs without Blender."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from geosky.water import AFLOAT, FALLING, INSIDE, ON, Path, drop_on_bark, drop_on_land, drop_on_rock, drop_on_tree, float_down
from geosky.water import heights, land, mesh, speed, trail, tree, trunk
from geosky.water.path import along, even, smooth
from geosky.water.view import View


def wood(points, parent, radius):
    """A skeleton with only the fields the tracer reads."""
    pos = np.array(points, np.float64)
    return SimpleNamespace(pos=pos, parent=np.array(parent), radius=np.array(radius, np.float64), origin=pos[0].copy())


def limb(rise):
    """A trunk 3 m high, with a branch from its top that is 2 m long and ends ``rise`` meters higher."""
    up = [(0, 0, z) for z in np.linspace(0, 3, 7)]
    out = [(x, 0, 3 + rise * x / 2) for x in np.linspace(0.4, 2.0, 5)]
    return wood(up + out, [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0.15] * 7 + [0.03] * 5)


# ------------------------------------------------------------------------------ speeds

def test_speeds_are_ordered_and_of_the_right_size():
    steep, gentle = speed.sliding(np.array([1.0, 0.3]), "bark")
    assert 0.01 < steep < 0.1 and gentle < steep                      # centimeters per second on bark
    assert 6.0 < speed.terminal(0.002) < 7.0                          # 6.5 m/s measured for a 2 mm drop
    assert speed.falling_time(20.0) > speed.falling_time(10.0) > np.sqrt(2 * 10 / 9.81)
    assert speed.flowing(1.0, 0.02, 0.04) > speed.flowing(0.5, 0.02, 0.04)


# ------------------------------------------------------------------------------- lines

def test_paths_join_and_keep_time():
    a = Path(np.array([[0, 0, 2.0], [0, 0, 1.0]]), np.array([0.0, 4.0]), np.array([ON]))
    b = Path(np.array([[0, 0, 1.0], [0, 0, 0.0]]), np.array([0.0, 1.0]), np.array([FALLING]), "ground")
    way = a.then(b)
    assert len(way) == 3 and way.time.tolist() == [0.0, 4.0, 5.0] and way.end == "ground"
    assert way.at(1.5)[2] == pytest.approx(0.5) and way.when(2.0)[2] == pytest.approx(1.5)
    assert way.as_dict()["state"] == ["on", "falling"]


def test_smoothing_keeps_the_ends():
    line = np.column_stack([np.arange(50.0), np.random.default_rng(1).normal(size=50)])
    soft = smooth(line, 5.0)
    assert np.allclose(soft[[0, -1]], line[[0, -1]]) and np.abs(np.diff(soft[:, 1])).mean() < np.abs(np.diff(line[:, 1])).mean()
    assert np.allclose(even(line, 0.5)[[0, -1]], line[[0, -1]])


# ------------------------------------------------------------------------------ a tree

def test_a_rising_branch_leads_to_the_trunk():
    way = drop_on_tree(limb(+1.0))
    assert way.end == "ground" and (way.state == ON).all() and not way.notes["drips"]
    assert np.all(np.diff(way.points[:, 2]) < 0.05) and way.points[-1, 2] < 0.6
    assert np.hypot(*way.points[-1, :2]) == pytest.approx(0.15, abs=0.02)            # on the bark, not in the wood


def test_a_drooping_branch_drips_off_its_lowest_point():
    way = drop_on_tree(limb(-1.0), start=8)
    assert len(way.notes["drips"]) == 1 and way.notes["drips"][0][0] == pytest.approx(2.0, abs=0.05)
    assert way.state[-1] == FALLING and way.end == "ground" and way.points[-1, 2] == pytest.approx(0.0)
    assert way.time[-1] > speed.falling_time(1.9)


def test_a_falling_drop_lands_on_the_wood_below():
    sk = limb(-1.0)
    under = wood([(2.0, -1, 0), (2.0, 0, 1.0), (2.0, 1, 0.2)], [-1, 0, 1], [0.05] * 3)
    both = wood(np.concatenate([sk.pos, under.pos]), np.concatenate([sk.parent, [-1, 12, 13]]), np.concatenate([sk.radius, under.radius]))
    way = drop_on_tree(both, start=8)
    landed = np.nonzero(way.state == FALLING)[0][0] + 1
    assert way.points[landed, 2] == pytest.approx(1.05, abs=0.03) and ON in way.state[landed:]


def test_water_goes_to_the_underside_of_a_limb_and_stays_put_on_a_plumb_one():
    line = np.column_stack([np.linspace(0, 2, 60), np.zeros(60), np.linspace(2, 1, 60)])
    skin = tree.around_limb(line, np.full(60, 0.03), np.array([0.0, 0.2, 1.0]))
    assert skin[0, 2] > line[0, 2] and skin[-1, 2] < line[-1, 2] - 0.02
    assert np.allclose(np.linalg.norm(skin - line, axis=1), 0.03, atol=1e-6)
    plumb = np.column_stack([np.zeros(20), np.zeros(20), np.linspace(2, 1, 20)])
    assert np.allclose(tree.around_limb(plumb, np.full(20, 0.1), np.array([1.0, 0.0, 0.0]))[:, 0], 0.1)


def test_a_grown_tree_sends_water_down():
    from geosky.trees import tree as trees
    from geosky.trees.sim import Stand, Tree
    params = trees.resolve({"species": "english_oak", "age": 9, "seed": 2})["params"]
    oak = Tree(params, seed=2, origin=np.zeros(3), env=None, name="oak")
    Stand([oak], env=None).grow(9)
    sk = oak.skeleton()
    way = drop_on_tree(sk)
    assert way.end == "ground" and way.points[0, 2] == pytest.approx(sk.pos[:, 2].max(), abs=0.02)
    assert np.all(np.diff(way.time) >= 0.0) and way.points[-1, 2] < 0.1
    # every point on wood lies on some piece of wood
    a, b = sk.pos, sk.pos[np.maximum(sk.parent, 0)]
    on = way.points[:-1][way.state == ON]
    for p in on[::7]:
        t = np.clip(((p - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-12), 0, 1)
        gap = np.linalg.norm(a + t[:, None] * (b - a) - p, axis=1) - np.maximum(sk.radius, sk.radius[np.maximum(sk.parent, 0)])
        assert gap.min() < 0.01


# ------------------------------------------------------------------------------ heights

def valley(size=81):
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    return 0.05 * np.abs(x - 40) + 0.02 * y


def test_a_drop_runs_to_the_valley_and_out():
    way, end = heights.run_down(valley(), (10.0, 70.0))
    assert end == heights.EDGE and abs(way[-1, 0] - 40) < 1.5 and way[-1, 1] < 2.0


def test_a_drop_stops_at_water_and_in_a_hollow():
    z = valley()
    wet = np.zeros(z.shape, bool)
    wet[:, 39:42] = True
    way, end = heights.run_down(z, (10.0, 70.0), stop=wet)
    assert end == heights.WATER and abs(way[-1, 0] - 40) < 2.0
    y, x = np.mgrid[0:81, 0:81]
    bowl = np.hypot(x - 30.0, y - 50.0)
    way, end = heights.run_down(bowl, (60.0, 20.0))
    assert end == heights.HOLLOW and np.hypot(way[-1, 0] - 30, way[-1, 1] - 50) < 1.0


def test_a_hollow_spills_over_its_lowest_rim():
    z = valley()
    y, x = np.mgrid[0:81, 0:81]
    z = z - 0.6 * np.exp(-((x - 40.0) ** 2 + (y - 40.0) ** 2) / 20.0)
    assert heights.run_down(z, (12.0, 70.0))[1] == heights.HOLLOW
    way, end = heights.run_down(z, (12.0, 70.0), receiver=heights.overflow(z, 1e-6))
    assert end == heights.EDGE and way[-1, 1] < 2.0


# --------------------------------------------------------------------------------- bark

def furrowed(rows=400, columns=200, cell=0.001):
    """Bark with one furrow that swings from side to side."""
    y, x = np.mgrid[0:rows, 0:columns] * cell
    middle = 0.1 + 0.02 * np.sin(y * 25.0)
    return -0.01 * np.exp(-((x - middle) / 0.008) ** 2), cell


def test_a_drop_finds_the_furrow_and_stays_in_it():
    relief, cell = furrowed()
    way, end = trunk.down_bark(relief, cell, (0.092, 0.39))
    assert end == heights.EDGE and way[-1, 1] < 0.005
    late = way[way[:, 1] < 0.3]
    assert np.abs(late[:, 0] - (0.1 + 0.02 * np.sin(late[:, 1] * 25.0))).max() < 0.005
    smooth_wall, _ = trunk.down_bark(np.zeros_like(relief), cell, (0.092, 0.39))
    assert np.allclose(smooth_wall[:, 0], 0.092, atol=1e-6)                           # no relief, no wandering


def test_a_drop_on_a_trunk_in_the_world():
    relief, cell = furrowed()
    y, x = np.mgrid[0:relief.shape[0], 0:relief.shape[1]] * cell
    bark = SimpleNamespace(height=relief, cell=cell)
    bark.surface = lambda a, b: np.column_stack([a, np.zeros(len(a)), b])
    way, flat = drop_on_bark(bark, 0.0)
    assert len(way) == len(flat) and way.points[0, 2] > 0.39 and way.points[-1, 2] < 0.005 and way.time[-1] > 5.0


# --------------------------------------------------------------------------------- land

def test_a_drop_on_land_rides_the_river_down():
    from geosky.ground import terrain
    made = terrain.generate(terrain.resolve({"preset": "river_valley", "resolution": 129, "view_width": 60}), seed=3)
    river = made.river
    middle = land.on_river(river, [0.5 * river.s[-1]])[0]
    assert abs(float(made.sampler.water_at(middle[0], middle[1])) - middle[2]) < 2.0 or not np.isfinite(made.sampler.water_at(middle[0], middle[1]))
    down = float_down(river, 0.5 * river.s[-1], distance=800.0)
    assert (down.state == AFLOAT).all() and down.points[-1, 2] < down.points[0, 2] and np.all(np.diff(down.points[:, 2]) <= 1e-9)
    assert 0.3 < down.along[-1] / down.time[-1] < 8.0                                 # meters per second
    way = drop_on_land(made.sampler, (middle[0] + 120.0, middle[1]), river=river, reach=300.0, cells=201, ride=200.0)
    assert way.points[-1, 2] < way.points[0, 2]


# --------------------------------------------------------------------------------- mesh

def ball(rings=40, turns=80, radius=0.5):
    """A closed ball of quads that stands on the ground."""
    a, b = np.meshgrid(np.linspace(0.02, np.pi - 0.02, rings), np.arange(turns) * 2 * np.pi / turns, indexing="ij")
    points = radius * np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3) + [0, 0, radius]
    i, j = np.meshgrid(np.arange(rings - 1), np.arange(turns), indexing="ij")
    k = (j + 1) % turns
    quads = np.stack([i * turns + j, (i + 1) * turns + j, (i + 1) * turns + k, i * turns + k], -1).reshape(-1, 4)
    return SimpleNamespace(points=points, quads=quads, cavity=np.zeros(len(points)))


def test_a_drop_runs_over_a_ball_and_lets_go_below():
    stone = ball()
    assert (mesh.vertex_normals(stone.points, stone.quads) * (stone.points - [0, 0, 0.5])).sum(1).min() > 0.0
    way = drop_on_rock(stone, (0.1, 0.0), reach=0.04)
    on = way.points[:-1]
    assert way.end == mesh.OVERHANG and way.state[-1] == FALLING and way.points[-1, 2] == 0.0
    assert np.abs(np.linalg.norm(on - [0, 0, 0.5], axis=1) - 0.5).max() < 0.02        # it stays on the surface
    assert on[-1, 0] > 0.3 and np.abs(on[:, 1]).max() < 0.02 and 0.1 < on[-1, 2] < 0.5


def test_a_drop_stops_at_a_crack():
    stone = ball()
    stone.cavity[np.abs(stone.points[:, 2] - 0.7) < 0.03] = 1.0
    way = drop_on_rock(stone, (0.1, 0.0), crack=0.5, reach=0.04)
    assert way.end == mesh.CRACK and way.points[-1, 2] == pytest.approx(0.7, abs=0.06)
    through = mesh.through_crack(drop_on_rock(stone, (0.1, 0.0), reach=0.04), stone.cavity, stone.points, 0.5)
    assert INSIDE in through.state and through.state[0] == ON


def test_water_leaves_a_hollow_on_a_mesh():
    z = valley(41)
    y, x = np.mgrid[0:41, 0:41]
    z = z - 0.8 * np.exp(-((x - 20.0) ** 2 + (y - 20.0) ** 2) / 12.0)
    points = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(float)
    a = (y[:-1, :-1] * 41 + x[:-1, :-1]).ravel()
    quads = np.stack([a, a + 1, a + 42, a + 41], 1)
    low = int(np.argmin(np.where(np.hypot(points[:, 0] - 20, points[:, 1] - 20) < 6, points[:, 2], np.inf)))
    out = mesh.spill(points, mesh.neighbors(quads, len(points)), low, 0.001)
    assert out[0] == low and points[out[-1], 2] < points[low, 2] and out[-1] != low


# -------------------------------------------------------------------------------- trail

def test_the_trail_is_wet_on_the_way_and_dry_beside_it():
    line = np.column_stack([np.full(200, 0.05), np.linspace(0.19, 0.01, 200)])
    maps = trail.trail_map(line, (201, 101), 0.001, width=0.02)
    cover, reached = maps["cover"], maps["reached"]
    assert cover[20:180, 50].min() > 0.95 and cover[:, :20].max() == 0.0 and cover[:, 85:].max() == 0.0
    assert ((cover > 0.1) & (cover < 0.9)).any()                                      # a soft edge
    assert np.all(np.diff(reached[20:180, 50]) <= 0.0) and np.ptp(reached[20:180, 50]) > 0.14 and maps["length"] == pytest.approx(0.18)
    plain = trail.trail_map(line, (201, 101), 0.001, width=0.02, uneven=0.0)
    longer = trail.trail_map(line, (201, 101), 0.001, width=0.02, uneven=0.0, run=2.0 * along(line))
    assert longer["length"] == pytest.approx(0.36) and np.allclose(longer["cover"], plain["cover"])


def test_the_trail_is_wider_where_the_drop_was_slow():
    line = np.column_stack([np.full(400, 0.05), np.linspace(0.39, 0.01, 400)])
    pace = np.where(np.arange(399) < 200, 1.0, 6.0)
    maps = trail.trail_map(line, (401, 101), 0.001, width=0.02, seconds=np.concatenate([[0.0], np.cumsum(pace)]), uneven=0.0)
    assert maps["cover"][40:160].sum() > 1.3 * maps["cover"][240:360].sum()


def test_the_trail_narrows_toward_the_drop_when_it_creeps_sideways_slowly():
    line = np.column_stack([np.full(200, 0.05), np.linspace(0.19, 0.01, 200)])
    plain = trail.trail_map(line, (201, 101), 0.001, width=0.02, uneven=0.0)
    late = trail.trail_map(line, (201, 101), 0.001, width=0.02, uneven=0.0, lag=2.0)
    wide = lambda maps, row: ((maps["cover"][row] > 0.5) & (maps["reached"][row] < 0.1)).sum()
    assert np.array_equal(plain["cover"], late["cover"]) and wide(plain, 95) == wide(plain, 150) == wide(late, 150)
    assert 0 < wide(late, 95) < 0.6 * wide(late, 150)


def test_the_trail_does_not_climb_a_wall():
    relief = np.zeros((101, 101))
    relief[:, 56:] = 0.05
    line = np.column_stack([np.full(90, 0.05), np.linspace(0.095, 0.005, 90)])
    cover = trail.trail_map(line, (101, 101), 0.001, width=0.02, relief=relief, uneven=0.0)["cover"]
    assert cover[50, 58] == 0.0 and cover[50, 42] > 0.5


def test_the_skin_of_water_levels_the_grain_and_keeps_the_slope():
    from geosky.wet import Unrolled
    x, z = np.meshgrid(np.arange(121) * 0.0005, np.arange(141) * 0.0005)
    place, normal = np.stack([x, 0.0 * x, z], axis=-1), np.zeros((141, 121, 3)) + [0.0, -1.0, 0.0]
    grain = 0.0003 * np.random.default_rng(1).normal(size=x.shape)
    bark = Unrolled(0.5 * z + grain, place, normal, (0, 1, 0, 1), 0.0005)           # stands out more the higher it is
    rough, smooth = bark.skin(0.0), bark.skin(0.002)
    want = np.array([0.0, -1.0, -0.5]) / np.hypot(1.0, 0.5)
    off = lambda skin: np.degrees(np.arccos(np.clip(skin @ want, -1, 1)))[15:-15, 15:-15].mean()
    assert np.allclose(np.linalg.norm(smooth, axis=-1), 1.0) and off(smooth) < 3.0 < 15.0 < off(rough)


def test_a_trail_on_mesh_points():
    stone = ball()
    way = drop_on_rock(stone, (0.1, 0.0), reach=0.04)
    cover, reached = trail.trail_on_points(stone.points, way.points[:-1], width=0.1)
    assert cover.max() > 0.9 and (cover > 0).mean() < 0.3 and reached.max() <= way.along[-2] + 1e-6


# --------------------------------------------------------------------------------- view

def test_the_view_puts_points_where_a_camera_does():
    cam = View.toward((0, -10, 2), (0, 0, 2), lens=50.0)
    u, v, depth = cam.picture([[0, 0, 2]])[0]
    assert (u, v, depth) == pytest.approx((0.5, 0.5, 10.0))
    u, v, _ = cam.picture([[1.0, 0, 3.0]])[0]
    assert u == pytest.approx(0.5 + 50 / 36 / 10) and v == pytest.approx(0.5 - 50 / 36 / 10)
    seen = cam.location + 10.2 * cam.ray(u, v)
    assert np.linalg.norm(np.cross(seen - cam.location, np.array([1.0, 0, 3.0]) - cam.location)) < 1e-9
    wide = View.toward((0, -10, 2), (0, 0, 2), lens=50.0, shift=(0.1, 0.05), size=(1920, 1080))
    assert wide.picture([[0, 0, 2]])[0, :2] == pytest.approx((0.4, 0.5 + 0.05 * 1920 / 1080))


# ------------------------------------------------------------------------------ the spec

def test_a_spec_can_ask_for_a_drop():
    from geosky import spec
    from geosky.water import asked
    made = spec.normalize({"trees": ["english_oak"], "water": {"drop": {"on": "trees.0", "time": 5}, "puddle": 1}})
    assert made["water"]["drop"] == [{"on": "trees.0", "time": 5}] and any("water.puddle" in n for n in made["notes"])
    assert spec.normalize({"trees": ["english_oak"]})["water"] == {"drop": []}
    ask = made["water"]["drop"][0]
    way = asked.trace(ask, [limb(1.0)], [])
    said = asked.describe(ask, way, {"main": View.toward((0, -10, 2), (0, 0, 2))})
    assert len(said["points"]) == len(said["seconds"]) == len(said["cameras"]["main"]) == len(said["state"]) + 1
    assert said["end"] == "ground" and said["now"]["state"] == "on" and len(said["now"]["cameras"]["main"]) == 2
    with pytest.raises(ValueError):
        asked.trace({"on": "trees.3"}, [limb(1.0)], [])
    with pytest.raises(ValueError):
        asked.trace({"on": "terrain"}, [], [])
    varied = {"water": {"drop": {"on": "trees.0", "time": 0}}, "sequence": {"frames": 3, "vary": {"water.drop.time": [0, 10]}}}
    assert spec.at_frame(varied, 1)["water"]["drop"]["time"] == 5


def test_a_drop_on_an_island_ends_at_its_edge():
    dome = SimpleNamespace(height_at=lambda x, y: 1.0 - 0.02 * (np.asarray(x) ** 2 + np.asarray(y) ** 2),
                           on_turf=lambda x, y: np.hypot(x, y) < 5.0)
    way = drop_on_land(dome, (1.0, 0.5), reach=8.0, cells=161)
    assert way.end == heights.EDGE and np.hypot(*way.points[-1, :2]) == pytest.approx(5.0, abs=0.2)


def test_nothing_here_needs_blender():
    code = "import sys, geosky.water, geosky.wet, geosky.water.trail; assert 'bpy' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
