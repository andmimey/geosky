"""Water plants, ferns, desert shrubs and where a scatter puts its plants. Needs no Blender."""

from types import SimpleNamespace

import numpy as np
import pytest

from geosky import spec as specs
from geosky.ground.terrain import TerrainParams
from geosky.ground.terrain_mesh import PointSampler
from geosky.plants import breeze, scatter, species, stand
from geosky.plants.forms import Moment, Place
from geosky.plants.parts import Eyes, Scatter, Surface
from geosky.plants.waterside import Waters
from geosky.water import body

WET = ("common_reed", "bulrush", "white_water_lily")


@pytest.fixture(scope="module")
def pond():
    """A dug pond of nine meters in gently rolling land, and what the plants learn of it."""
    grid = np.linspace(-60.0, 60.0, 241)
    x, y = (v.ravel() for v in np.meshgrid(grid, grid))
    hills = lambda px, py: 0.25 * np.sin(np.asarray(px) / 17.0) + 0.2 * np.cos(np.asarray(py) / 23.0)
    land = SimpleNamespace(params=TerrainParams(size=120.0), surface={"points": np.stack([x, y, hills(x, y)], 1).astype(np.float32), "layers": {"slope": np.zeros(x.size, np.float32)}, "water": None}, sampler=PointSampler(lambda px, py: (np.asarray(hills(px, py), np.float64), None)), water_level=None, river=None, shore={})
    made, = body.plan([{"preset": "pond", "at": [3, 2], "radius": 9, "depth": 1.8}], land, seed=3)
    return SimpleNamespace(waters=Waters(land.sampler), ground=land.sampler.height_at, sampler=land.sampler, pool=made.pool)


def in_pond(pond, name, season=0.55, seed=3, entry=None, **params):
    kind = species.resolve({"species": name, "params": params})
    entry = {"name": name, "species": name, "in": "water.0", **(entry or {})}
    west, south, east, north = within = scatter.room(entry, pond.waters)
    spot = np.array([0.5 * (west + east), 0.5 * (south + north)])
    place = Place(np.array([*spot, float(np.ravel(pond.ground(*spot))[0])]), pond.ground, waters=pond.waters, within=within, open=scatter.Open(entry))
    return kind["module"].grow(kind["params"], Moment(kind["age"], season), seed, place), place


# ------------------------------------------------------------------------------ water plants

def test_depth_is_that_of_the_pond(pond):
    x, y = np.array([3.0, 3.0, 50.0]), np.array([2.0, 30.0, -50.0])
    depth = pond.waters.depth(x, y)
    assert 1.0 < depth[0] < 2.2 and (depth[1:] < -100).all()
    assert depth[0] == pytest.approx(pond.pool.level - float(np.ravel(pond.ground(3.0, 2.0))[0]), abs=1e-6)
    west, south, east, north = pond.waters.box(0)
    gx, gy = np.meshgrid(np.linspace(west, east, 90), np.linspace(south, north, 90))
    depth = pond.waters.depth(gx, gy)
    bank = (depth < 0.0) & (depth > -100.0)
    assert bank.any() and (pond.ground(gx[bank], gy[bank]) >= pond.pool.level - 0.3).all()


@pytest.mark.parametrize("name", WET)
def test_each_keeps_to_the_water_it_lives_in(pond, name):
    plant, place = in_pond(pond, name)
    at = plant.at if name == "white_water_lily" else plant.sets[1]["at"]
    p = plant.p
    assert len(at) > 30
    depth = place.depth(at.x, at.y)
    assert np.allclose(depth, at.depth)
    assert depth.min() > p.shallowest - 0.15 and depth.max() < p.deepest + 0.15
    assert plant.facts()["water_m"][1] <= p.deepest + 0.15


def test_reeds_stand_at_the_bank_and_lilies_farther_out(pond):
    reed, lily = in_pond(pond, "common_reed")[0], in_pond(pond, "white_water_lily")[0]
    assert np.median(reed.sets[1]["at"].depth) < 0.75 < np.median(lily.at.depth)
    assert (reed.sets[1]["at"].depth < 0.0).any(), "some stand on the wet bank"


def test_lily_leaves_lie_on_the_water_and_over_each_other(pond):
    lily, place = in_pond(pond, "white_water_lily")
    view = Eyes(np.array([[0.0, -4.0, 1.5]]), np.array([0.7 / 1600]))
    leaves = next(s for s in lily.parts(view) if s.name == "leaves")
    height = leaves.points[:, 2] + place.origin[2] - pond.pool.level
    assert -0.2 < height.min() and height.max() < 0.16
    assert np.quantile(height, 0.1) > 0.0 and np.quantile(height, 0.9) < 0.04
    i, j = lily._piles()
    assert len(i) > 10 and (lily.rank[i] > lily.rank[j]).all()


def test_the_year_of_a_pond(pond):
    leaves = {s: in_pond(pond, "white_water_lily", s)[0].facts() for s in (0.05, 0.35, 0.55, 0.95)}
    assert leaves[0.05]["leaves"] == leaves[0.95]["leaves"] == 0 and leaves[0.55]["leaves"] > leaves[0.35]["leaves"] > 0
    assert leaves[0.55]["flowers"] > 5 and leaves[0.35]["flowers"] == 0
    view = Eyes(np.array([[0.0, -12.0, 1.5]]), np.array([0.7 / 1600]))

    def look(season):
        return next(s for s in in_pond(pond, "common_reed", season)[0].parts(view) if s.name == "stand")

    summer, winter = look(0.5), look(0.06)
    green = lambda s: np.median(s.attributes["gs_color"][:, 1] / s.attributes["gs_color"][:, 0])
    assert green(summer) > 1.3 > 1.0 > green(winter)
    assert winter.attributes["gs_dead"].mean() > 0.9 > 0.5 > summer.attributes["gs_dead"].mean()
    broken = in_pond(pond, "common_reed", 0.10)[0].sets[0]
    assert (broken["fold"] > 0.3).mean() > 0.2 and broken["time"] == pytest.approx(1.10)


def test_a_second_stand_takes_the_ground_that_is_left(pond):
    first, place = in_pond(pond, "bulrush", cover=0.5)
    kind = species.resolve({"species": "common_reed"})
    crowd = stand.Crowd()
    x, y, dense = first.claims()
    crowd.add(x + place.origin[0], y + place.origin[1], dense)
    alone = kind["module"].grow(kind["params"], Moment(9, 0.5), 3, place)
    place.crowd = crowd
    beside = kind["module"].grow(kind["params"], Moment(9, 0.5), 3, place)
    inside = lambda plant: (crowd(plant.sets[1]["at"].x + place.origin[0], plant.sets[1]["at"].y + place.origin[1]) > 0.3).sum()
    assert inside(alone) > 20 and inside(beside) < 0.1 * inside(alone)


def test_places_to_keep_open_stay_open(pond):
    spot = {"x": float(pond.waters.box(0)[0]) + 3.5, "y": 2.0, "radius": 3.0}
    plant, place = in_pond(pond, "common_reed", entry={"exclude": [spot]}, cover=1.0)
    for at in (s["at"] for s in plant.sets):
        if len(at):
            assert np.hypot(at.x + place.origin[0] - spot["x"], at.y + place.origin[1] - spot["y"]).min() > spot["radius"]


def test_reeds_bend_with_the_wind_of_the_grass():
    kind = species.resolve({"species": "common_reed"})
    breeze.take_wind(kind["params"], {}, {"wind_direction": 90.0, "wind_lean": 0.3, "gust_strength": 0.0})
    still = species.resolve({"species": "common_reed", "params": {"wind_lean": 0.0}})
    view = Eyes(np.array([[0.0, -9.0, 1.5]]), np.array([0.7 / 1600]))
    east = [next(s for s in k["module"].grow(k["params"], Moment(8, 0.5), 3, Place()).parts(view) if s.name == "stand").points for k in (kind, still)]
    top = [p[p[:, 2] > 1.5][:, 0].mean() for p in east]
    assert top[0] > top[1] + 0.25
    own = species.resolve({"species": "common_reed", "params": {"wind_lean": 0.2}})["params"]
    breeze.take_wind(own, {"wind_lean": 0.2}, {"wind_direction": 200.0, "wind_lean": 0.9})
    assert own.wind_lean == 0.2 and own.wind_direction == 90.0


def test_a_gust_runs_through_a_stand():
    kind = species.resolve({"species": "common_reed", "params": {"gust_strength": 0.6, "gust_turbulence": 0.0, "wind_lean": 0.0}})
    p, n = kind["params"], 400
    x = np.linspace(-20.0, 20.0, n)
    where = []
    for time in (0.0, 1.5, 3.0):
        p.wind_time = time
        bend = breeze.bends(p, x, np.zeros(n), np.arange(n), 0.8, 3)
        where.append(float((x * bend.clip(0)).sum() / bend.clip(0).sum()))
    assert where[0] < where[1] < where[2]


# ------------------------------------------------------------------------------------- ferns

def test_ferns_unroll_in_spring():
    grow = lambda name, season: (lambda k: k["module"].grow(k["params"], Moment(k["age"], season), 3, Place()))(species.resolve({"species": name}))
    for name in ("male_fern", "bracken"):
        spring, summer = grow(name, species.resolve({"species": name})["params"].unroll_until), grow(name, 0.58)
        new = spring.sets[1]
        line = spring._stalks(new, np.arange(len(new["ids"])), 40, np.zeros(len(new["ids"])))
        way = np.diff(line, axis=1)
        turn = np.arccos(np.clip((way[:, 1:] * way[:, :-1]).sum(-1) / np.linalg.norm(way[:, 1:], axis=-1) / np.linalg.norm(way[:, :-1], axis=-1), -1, 1)).sum(1)
        assert turn.max() > 2.0 * np.pi, "a coil goes around more than once"
        old = summer._stalks(summer.sets[1], np.arange(len(summer.sets[1]["ids"])), 40, np.zeros(len(summer.sets[1]["ids"])))
        assert old[:, -1, 2].mean() > 0.3


def test_bracken_is_rust_in_october_and_flat_in_winter():
    kind = species.resolve({"species": "bracken"})
    grow = lambda season: kind["module"].grow(kind["params"], Moment(10, season), 3, Place())
    assert grow(0.55).facts()["height_m"] > 1.0
    autumn, winter = grow(0.82).sets[1], grow(0.06).sets[0]
    assert autumn["turned"].mean() > 0.8 and autumn["down"].mean() < 0.2
    assert winter["down"].min() > 0.9 and grow(0.06).facts()["height_m"] < 0.5
    male = species.resolve({"species": "male_fern"})
    assert 0.6 < male["module"].grow(male["params"], Moment(12, 0.55), 3, Place()).facts()["height_m"] < 1.3


# ------------------------------------------------------------------------------------ shrubs

def test_shrubs_fill_their_outline_and_no_more():
    for name, high, wide in (("creosote_bush", (1.3, 2.4), (1.6, 3.2)), ("big_sagebrush", (0.8, 1.6), (1.1, 2.4)), ("brittlebush", (0.5, 1.2), (0.8, 1.6)), ("ocotillo", (3.0, 6.0), (2.0, 6.5))):
        k = species.resolve({"species": name})
        for seed in range(4):
            facts = k["module"].grow(k["params"], Moment(k["age"], 0.3), seed, Place()).facts()
            assert high[0] < facts["height_m"] < high[1] and wide[0] < facts["width_m"] < wide[1], (name, seed, facts)


def test_desert_flowers_keep_to_their_season():
    view = Eyes(np.array([[0.0, -3.0, 1.5]]), np.array([0.7 / 1600]))

    def count(name, season, part):
        k = species.resolve({"species": name})
        return sum(len(p.points) for p in k["module"].grow(k["params"], Moment(k["age"], season), 3, Place()).parts(view) if p.name == part)

    assert count("brittlebush", 0.25, "flowers") > 40 and count("brittlebush", 0.95, "flowers") == 0
    assert count("creosote_bush", 0.28, "flowers") > 40 and count("creosote_bush", 0.9, "flowers") == 0
    assert count("big_sagebrush", 0.75, "plumes") > 40 and count("big_sagebrush", 0.45, "plumes") == 0
    assert count("ocotillo", 0.32, "flowers") > 8 and count("ocotillo", 0.7, "flowers") == 0
    assert count("ocotillo", 0.70, "tufts") > 5 * count("ocotillo", 0.48, "tufts"), "it leafs out after the rain"


# ------------------------------------------------------------------------------------- mends

def test_no_two_wild_saguaros_are_alike_and_the_old_one_is_as_it_was():
    grow = lambda name, seed, **p: (lambda k: k["module"].grow(k["params"], Moment(130, 0.4), seed, Place()))(species.resolve({"species": name, "params": p}))
    wild = [grow("wild_saguaro", seed) for seed in range(1, 11)]
    arms = [len(w.stems) - 1 for w in wild]
    assert max(arms) - min(arms) >= 6
    foot = np.array([(s.start[2]) / w.stems[0].length for w in wild for s in w.stems[1:]])
    assert foot.min() < 0.35 and foot.max() > 0.6
    tip = np.array([s.heading[np.searchsorted(s.way_s, min(0.5, 0.6 * s.length)), 2] for w in wild for s in w.stems[1:]])
    assert (tip < 0.0).any(), "some hang"
    plain = [grow("saguaro", seed) for seed in (1, 2)]
    assert [round(s.half, 9) for s in plain[0].stems] == [round(s.half, 9) for s in grow("saguaro", 1, arm_variety=0.0).stems]


def test_an_old_prickly_pear_stands_on_wood():
    kind = species.resolve({"species": "tree_prickly_pear"})
    old, young = (kind["module"].grow(kind["params"], Moment(age, 0.4), 2, Place()) for age in (34, 3))
    foot = np.nonzero(old.parent < 0)[0]
    assert old.wood[foot].max() > 0.9 and old.cork[foot].max() > 0.9 and young.wood.max() == 0.0
    assert old.wood[old.age < 2.0].max() == 0.0
    view = Eyes.filling(*old.bounds(), pixels=900)
    points = old.surface(view).points
    trunk = points[(points[:, 2] > 0.25) & (points[:, 2] < 0.40)]
    assert np.linalg.norm(trunk[:, :2].max(0) - trunk[:, :2].min(0)) > 0.18
    assert not species.resolve({"species": "prickly_pear"})["module"].grow(species.resolve({"species": "prickly_pear"})["params"], Moment(30, 0.4), 2, Place()).wood.any()


# ----------------------------------------------------------------------------------- scatter

def near(points):
    gap = np.linalg.norm(points[:, None] - points[None], axis=2) + 1e9 * np.eye(len(points))
    return gap.min(1)


def settled(entry, waters=None, **scene):
    spec = specs.normalize({"seed": 5, "plants": [entry], **scene})
    notes = []
    return scatter.settle(spec["plants"], waters or Waters(None), seed=5, notes=notes), notes


def test_shrubs_keep_their_distance_and_pears_come_in_groups():
    area = {"center": [0, 0], "radius": 30}
    even, _ = settled({"species": "creosote_bush", "count": 90, "age_range": [5, 60], "area": area})
    clumped, _ = settled({"species": "prickly_pear", "pattern": "clumped", "count": 60, "age_range": [4, 20], "area": area})
    spread = lambda es: np.array([e["position"][:2] for e in es if not e.get("left_out")])
    a, b = spread(even), spread(clumped)
    assert len(a) > 80 and len(b) > 50 and (np.hypot(*a.T) <= 30.0).all()
    regular = lambda p: near(p).mean() / (0.5 / np.sqrt(len(p) / (np.pi * 30.0 ** 2)))      # 1 for points thrown at random
    assert regular(a) > 1.25 > 1.0 > regular(b)


def test_the_area_may_be_what_a_camera_sees():
    wedge = {"from": [0, -10], "bearing": 30, "angle": 50, "near": 6, "far": 40}
    made, _ = settled({"species": "creosote_bush", "count": 30, "area": wedge})
    p = np.array([e["position"][:2] for e in made if not e.get("left_out")]) - [0, -10]
    off = np.degrees(np.arctan2(p[:, 0], p[:, 1])) - 30
    far = np.hypot(*p.T)
    assert len(p) > 20 and np.abs(off).max() <= 25.0001 and far.min() >= 6 and far.max() <= 40


def test_no_land_plant_stands_in_water_and_no_water_plant_on_land(pond):
    area = {"center": [3, 2], "radius": 14}
    for entry in ({"species": "prickly_pear", "count": 40, "area": area, "spacing": 1.5}, {"species": "male_fern", "count": 60, "area": area}):
        made, _ = settled(dict(entry), pond.waters)
        dry = np.array([e["position"][:2] for e in made if not e.get("left_out")])
        assert len(dry) > 10 and (pond.waters.depth(dry[:, 0], dry[:, 1]) <= 0.0).all()
    made, _ = settled({"species": "white_water_lily", "count": 8, "area": area}, pond.waters)
    wet = np.array([e["position"][:2] for e in made if not e.get("left_out")])
    depth = pond.waters.depth(wet[:, 0], wet[:, 1])
    assert len(wet) >= 4 and depth.min() > 0.4 and depth.max() < 1.9


def test_old_scatters_stand_where_they_stood():
    entry = {"species": "prickly_pear", "count": 9, "age_range": [6, 20], "area": {"center": [4, 5], "radius": 12}, "spacing": 4}
    spec = specs.normalize({"seed": 5, "plants": [dict(entry)]})
    assert all("plan" not in e for e in spec["plants"])
    trees = specs.expand_trees([dict(entry, species="ash", season="summer")], 5, "summer", [])
    assert [e["position"] for e in spec["plants"]] == [t["position"] for t in trees]


def test_a_spec_that_cannot_be_read_says_why(pond):
    for entry, word in (({"species": "common_reed", "in": "pond"}, "water.0"), ({"species": "saguaro", "in": "water.0"}, "no water plant"), ({"species": "creosote_bush", "count": 3, "pattern": "rows"}, "pattern"),
                        ({"species": "bulrush", "in": "water.0", "count": 3}, "fills the whole shore"),
                        ({"species": "common_reed", "in": "water.0", "exclude": [{"x": 1}]}, "radius"), ({"species": "creosote_bush", "count": 3, "area": {"center": [0, 0], "far": 3}}, "area")):
        with pytest.raises(ValueError, match=word):
            specs.normalize({"plants": [entry]})
    with pytest.raises(ValueError, match="no water.1"):
        scatter.room({"name": "x", "in": "water.1"}, pond.waters)
