"""Climbers, the plants that hold on to something: how they grow over it, and that age and season only ever change them a little.
Needs no Blender. What every form of plant has to do is in test_plants.py, and the climbers are in that too."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from geosky import cli, spec
from geosky.plants import species, support
from geosky.plants.climber import mesh, models, moment, params
from geosky.plants.climber.growth import CLING, FREE, TWINE, Light, climb
from geosky.plants.climber.moment import at
from geosky.plants.forms import Moment, Place
from geosky.plants.parts import Eyes, Scatter, Surface

CLIMBERS = sorted(name for name, kind in species.SPECIES.items() if kind["form"] == "climber")
HOLD = (CLING, TWINE)


def climber(name, on, age, seed=2, side=None, light=None, **own):
    """What has grown of a species on a support at the end of a year."""
    return climb(species.resolve({"species": name, "params": own})["params"], on, moment.seasons(age), seed, side, light)


def plant_on(name, on, age, season=0.54, seed=2, **own):
    """The same as a plant of a scene, in meters from the foot of its support."""
    kind = species.resolve({"species": name, "params": own})
    return kind["module"].grow(kind["params"], Moment(age, season), seed, Place(on.foot, on=on))


def view(plant, away):
    lo, hi = plant.bounds()
    middle = 0.5 * (lo + hi)
    return Eyes(np.array([middle + [0.0, lo[1] - middle[1] - away, 0.0]]), np.array([0.7 / 960]))


def wall(**more):
    return support.Wall((3.0, 2.4), (0.0, 0.0), 180.0, **more)


class Skeleton(SimpleNamespace):
    def __len__(self):
        return len(self.pos)


def tree(height=5.0, thick=0.09, limb=True):
    """A trunk with one limb, in the form that a grown tree's skeleton has."""
    trunk = np.linspace(0.0, height, 41)
    pos = np.stack([0.05 * np.sin(trunk), 0.0 * trunk, trunk], axis=1)
    parent, radius = np.arange(-1, 40), thick * (1.0 - 0.6 * trunk / height)
    if limb:
        out = np.linspace(0.12, 1.8, 14)
        pos = np.concatenate([pos, np.stack([pos[20, 0] + out, 0.0 * out, trunk[20] + 0.35 * out], axis=1)])
        parent = np.concatenate([parent, [20], np.arange(41, 54)])
        radius = np.concatenate([radius, np.linspace(0.5 * thick, 0.2 * thick, 14)])
    n = len(pos)
    head = np.where(np.arange(n) < 41, 0, 41)
    return Skeleton(pos=pos, parent=parent, radius=radius, head=head, index=np.where(np.arange(n) < 41, np.arange(n), np.arange(n) - 41), is_main=(np.arange(n) != 0) & (np.arange(n) != 41),
                           order=(head > 0).astype(int), uid=np.arange(n), origin=np.zeros(3), birth=np.zeros(n, int), year=10, light=np.ones(n),
                           heading=np.tile([0.0, 0.0, 1.0], (n, 1)), tip=np.zeros(n, int))


def wood(now=None, **more):
    return support.Wood(tree(**more), None, 1, thinnest=0.008, now=now)


def held(plant):
    return np.isin(plant.kind, HOLD)


# --------------------------------------------------------------------------- supports
def test_a_wall_and_its_own_mesh_agree():
    w = wall(window={"x": 0.4, "sill": 0.8, "width": 0.7, "height": 0.9})
    corners, faces = w.mesh()
    faces = np.array(faces)
    solid = support.Triangles(corners, faces, reach=0.12)
    rng = np.random.default_rng(0)
    p = corners.min(axis=0) + rng.random((20000, 3)) * (corners.max(axis=0) - corners.min(axis=0) + 0.2) - 0.1
    a, b = w.near(p), solid.near(p)
    out = (b.gap > 0.0) & (b.gap < 0.1) & (p[:, 2] > 0.1)
    assert out.sum() > 1000
    assert np.abs(a.gap[out] - b.gap[out]).max() < 1e-6 and np.allclose(a.foot[out], b.foot[out])
    within = (b.gap < 0.0) & (p[:, 2] > 0.1)
    assert (a.gap[within] < 0.0).all()
    assert not w.shut(corners, margin=-1e-6).any()
    assert w.shut(w.origin + 0.4 * w.right[None] + [[0.0, 0.0, 1.2]]).all()


def test_the_nearest_triangle_is_found():
    rng = np.random.default_rng(1)
    turn = np.linspace(0.0, 2.0 * np.pi, 25)[:-1]
    ring = np.stack([np.cos(turn), np.sin(turn)], axis=1) * 0.3
    points = np.concatenate([np.column_stack([ring, np.full(24, z)]) for z in (0.0, 1.0)])
    k = np.arange(24)
    faces = np.stack([k, (k + 1) % 24, 24 + (k + 1) % 24, 24 + k], axis=1)
    tube = support.Triangles(points, faces, reach=0.1)
    p = np.column_stack([np.cos(q := rng.random(500) * 6.28), np.sin(q), rng.random(500) * 0.8 + 0.1]) * [1.0, 1.0, 1.0]
    far = rng.uniform(0.24, 0.36, 500)
    p[:, :2] *= far[:, None]
    near = tube.near(p)
    assert np.allclose(np.abs(near.gap), np.linalg.norm(p - near.foot, axis=1))
    assert (np.sign(near.gap[far > 0.305]) > 0).all() and (np.sign(near.gap[far < 0.29]) < 0).all()
    assert ((near.normal[:, :2] * p[:, :2]).sum(axis=1) > 0).all()


# ----------------------------------------------------------------------------- growth
@pytest.mark.parametrize("name", CLIMBERS)
def test_a_seed_always_grows_the_same_plant(name):
    a, b = climber(name, wood(), 5, seed=7), climber(name, wood(), 5, seed=7)
    for key in a.nodes:
        assert np.array_equal(a.nodes[key], b.nodes[key]), key
    assert np.array_equal(a.leaves.offset, b.leaves.offset)
    other = climber(name, wood(), 5, seed=8)
    assert len(other) != len(a) or not np.allclose(other.pos, a.pos)


@pytest.mark.parametrize("name", CLIMBERS)
def test_an_older_plant_is_the_younger_one_grown_on(name):
    young, old = (climber(name, wood(), age, seed=3) for age in (5, 8))
    n, m = len(young), len(young.leaves)
    assert len(old) > n
    for key in ("pos", "normal", "parent", "kind", "from_", "until", "light", "shoot"):
        assert np.array_equal(old.nodes[key][:n], young.nodes[key]), key
    assert np.array_equal(old.leaves.offset[:m], young.leaves.offset)
    # and it looks the same at the same age, whichever of the two is asked
    a, b = at(young, 4.6, 0.54), at(old, 4.6, 0.54)
    assert np.allclose(a.stems.pos, b.stems.pos) and np.allclose(a.stems.radius, b.stems.radius)
    assert np.allclose(a.leaves.size, b.leaves.size)


@pytest.mark.parametrize("name", ["ivy", "virginia_creeper"])
@pytest.mark.parametrize("on", [wall, wood, support.Land])
def test_a_clinging_shoot_stays_on_the_surface(name, on):
    plant = climber(name, on(), 6)
    near = plant.support.near(plant.pos)
    assert held(plant).sum() > 500
    assert np.abs(near.gap[held(plant)]).max() < 0.004


@pytest.mark.parametrize("name", CLIMBERS)
def test_nothing_passes_through_the_support(name):
    plant = climber(name, wood(), 7, seed=5)
    inside = plant.support.near(plant.pos).gap < -0.004
    assert inside.mean() < 0.002
    # nor do the pieces of stem between two nodes
    child = np.nonzero(plant.parent >= 0)[0]
    middle = 0.5 * (plant.pos[child] + plant.pos[plant.parent[child]])
    assert (plant.support.near(middle).gap < -0.012).mean() < 0.002
    # what is drawn is moved off the surface by its own thickness, outward
    stems = at(plant, 7, 0.54).stems
    assert (plant.support.near(stems.pos).gap < -0.004).mean() < 0.002


def test_ivy_goes_up_a_bare_wall_and_wisteria_does_not():
    ivy, wisteria = (climber(name, wall(), 7, seed=1) for name in ("ivy", "wisteria"))
    assert ivy.pos[:, 2].max() > 2.3
    assert not held(wisteria).any()
    assert wisteria.pos[:, 2].max() < 1.3


def test_wisteria_winds_round_a_stem_it_can_grasp_and_not_round_a_thick_one():
    thin = climber("wisteria", wood(), 5, seed=1)
    on = np.nonzero((thin.kind == TWINE) & (thin.shoot == 0))[0]
    turn = np.unwrap(np.arctan2(thin.pos[on, 1], thin.pos[on, 0] - 0.05 * np.sin(thin.pos[on, 2])))
    assert turn[-1] - turn[0] > 2.0 * np.pi                   # counterclockwise as it rises
    assert thin.pos[on[-1], 2] - thin.pos[on[0], 2] > 1.0
    left = climber("wisteria", wood(), 5, seed=1, hand=-1.0)
    on = np.nonzero((left.kind == TWINE) & (left.shoot == 0))[0]
    turn = np.unwrap(np.arctan2(left.pos[on, 1], left.pos[on, 0]))
    assert turn[-1] - turn[0] < -2.0 * np.pi
    thick = climber("wisteria", wood(thick=0.4, limb=False), 5, seed=1)
    assert not (thick.kind[thick.pos[:, 2] < 2.0] == TWINE).any()


def test_shoots_keep_out_of_a_window():
    w = wall(window={"x": 0.2, "sill": 0.7, "width": 0.8, "height": 0.9})
    plant = climber("ivy", w, 8, seed=1, rooted=2)
    assert not w.shut(plant.pos[held(plant)], margin=0.0).any()
    assert plant.pos[:, 2].max() > 1.8                         # they get past it


def test_a_shoot_hangs_where_the_support_ends():
    plant = climber("virginia_creeper", wall(), 9, seed=1, rooted=2)
    child = np.nonzero((plant.kind == FREE) & (plant.parent >= 0))[0]
    assert len(child) > 20
    tips = np.setdiff1d(child, plant.parent)
    assert (plant.pos[tips, 2] < plant.pos[tips, 2].max()).any()
    late = tips[plant.index[tips] > 12]
    assert plant.heading[late, 2].mean() < -0.3


def test_shade_holds_growth_back():
    class Dim:
        def sample(self, points):
            return np.full(len(points), 0.1), np.tile([0.0, 0.0, 1.0], (len(points), 1))

    sun, shade = (climber("ivy", wood(), 6, seed=1, light=light, shade_tolerance=0.3) for light in (None, Light(Dim())))
    assert len(shade) < 0.7 * len(sun)


def test_old_ivy_has_thick_stems_and_plain_leaves_in_the_light():
    plant = climber("ivy", wood(height=6.0), 26, seed=1, spacing=0.12, bush_from=9)
    young, old = at(plant, 6, 0.54), at(plant, 26, 0.54)
    assert old.stems.radius.max() > 3.0 * young.stems.radius.max()
    assert young.leaves.plain.max() < 0.3
    assert (old.leaves.plain > 0.85).sum() > 50
    high = old.stems.pos[old.leaves.stem][:, 2]
    assert high[old.leaves.plain > 0.85].mean() > high[old.leaves.plain < 0.3].mean()


# ---------------------------------------------------------------------- age and season
def change(plant, a, b):
    """How much differs between two moments: shares of the stems and of the leaf area of its summer, the leaf that changed
    most, and how far the stems that both have moved."""
    full = (at(plant, a[0], 0.6).leaves.size ** 2).sum()
    a, b = at(plant, *a), at(plant, *b)
    leaf = lambda m: dict(zip(m.leaves.key.tolist(), (m.leaves.size ** 2).tolist()))               # noqa: E731
    la, lb = leaf(a), leaf(b)
    jumps = [abs(la.get(k, 0.0) - lb.get(k, 0.0)) for k in la.keys() | lb.keys()]
    _, ia, ib = np.intersect1d(a.stems.key, b.stems.key, return_indices=True)
    return SimpleNamespace(stems=1.0 - len(ia) / max(len(a.stems), len(b.stems)), leaves=sum(jumps) / full, worst=max(jumps, default=0.0),
                           moved=np.linalg.norm(a.stems.pos[ia] - b.stems.pos[ib], axis=1).max(), thicker=np.abs(a.stems.radius[ia] - b.stems.radius[ib]).max())


@pytest.mark.parametrize("name", CLIMBERS)
def test_a_little_older_is_a_little_different(name):
    plant = climber(name, wood(), 8)
    for age in (3.0, 5.95, 6.0, 7.0):
        d = change(plant, (age, 0.54), (age + 0.01, 0.54))
        assert d.stems < 0.03 and d.leaves < 0.06 and d.worst < 0.75, (age, d)
        assert d.moved < 0.03 and d.thicker < 0.0005, (age, d)


@pytest.mark.parametrize("name", CLIMBERS)
def test_a_day_later_is_a_little_different(name):
    plant = climber(name, wood(), 6)
    days = np.arange(0.0, 1.0, 1.0 / 73.0)
    for a in days:
        d = change(plant, (6, float(a)), (6, float(a) + 1.0 / 365.0))
        assert d.stems < 0.05 and d.moved < 0.04, (a, d)
        assert d.leaves < 0.15, (a, d)
    # the last day of one year is the first of the next
    d = change(plant, (5, 1.0), (6, 0.0))
    assert d.stems == 0.0 and d.moved < 1e-9 and d.leaves < 1e-6


def test_a_climber_goes_with_its_tree_through_the_season():
    now = tree()
    # in spring the trunk is thinner and stands straighter, and the limb hangs lower
    now.pos = now.pos * [0.4, 1.0, 1.0] - np.where(now.head == 0, 0.0, 0.1 * now.index)[:, None] * [0.0, 0.0, 1.0]
    now.radius = 0.9 * now.radius
    plant = climber("ivy", wood(now=now), 6)
    assert np.array_equal(plant.pos, climber("ivy", wood(), 6).pos)     # growth takes no notice
    stems = at(plant, 6, 0.4).stems
    on = np.isin(stems.kind, HOLD)
    gap = support.Triangles(*support.wood_surface(now, None, 1, 0.006)).near(stems.pos[on]).gap
    assert np.abs(gap).max() < 0.02 and np.percentile(gap, 1) > -0.001


def test_deep_bark_lifts_the_stems():
    ridges = SimpleNamespace(crust="furrowed", girth_scaling=0.0, furrow_depth=0.02, relief=1.0)
    plain, deep = (at(climber("ivy", support.Wood(tree(limb=False), None, 1, thinnest=0.008, bark=ridges, relief=high), 5), 5, 0.54).stems for high in (0.0, 1.0))
    out = np.linalg.norm(deep.pos - plain.pos, axis=1)
    on = np.isin(plain.kind, HOLD)
    assert np.allclose(out[on & (plain.pos[:, 2] < 0.8)], 0.017, atol=1e-3)
    assert out[plain.pos[:, 2] > 1.1].max() < 1e-9


def test_the_year_of_each_species():
    def leaves(name, season):
        return at(climber(name, wood(), 7), 7, season)

    winter, summer, autumn = (leaves("virginia_creeper", s) for s in (0.04, 0.54, 0.82))
    assert len(winter.leaves.size) == 0 and len(summer.leaves.size) > 300
    assert summer.leaves.turned.max() < 0.01 and autumn.leaves.turned.mean() > 0.9
    assert 0.4 < (autumn.leaves.size ** 2).sum() / (summer.leaves.size ** 2).sum() < 1.0
    ivy = [len(leaves("ivy", s).leaves.size) for s in (0.04, 0.54)]
    assert ivy[0] > 0.5 * ivy[1]
    assert [len(leaves("wisteria", s).flowers.size) > 20 for s in (0.04, spec.SEASON_TIMES["spring"], 0.54)] == [False, True, False]


# --------------------------------------------------------------------------- what is drawn
@pytest.mark.parametrize("name", CLIMBERS)
@pytest.mark.parametrize("away", [0.3, 2.0, 12.0, 100.0])
def test_the_meshes_are_sound(name, away):
    plant = plant_on(name, wood(), 6)
    for part in plant.parts(view(plant, away)):
        assert np.isfinite(part.points).all()
        for values in part.attributes.values():
            assert len(values) == len(part.points) and np.isfinite(values).all()
        if isinstance(part, Surface):
            total = np.diff(np.r_[part.starts, len(part.corners)])
            assert part.corners.min(initial=0) >= 0 and part.corners.max(initial=-1) < len(part.points) and total.min(initial=3) >= 3
        else:
            assert part.pick.min(initial=0) >= 0 and part.pick.max(initial=-1) < len(part.shapes)
            assert np.allclose(np.linalg.det(part.frames), 1.0, atol=1e-6)
            assert all(set(shape.materials) == set(np.unique(shape.arrays["mat"]).tolist()) for shape in part.shapes)


def test_leaves_left_out_far_off_are_made_up_for():
    """A hundred meters away a few leaves stand for all. They cover as much as all do."""
    plant = plant_on("ivy", wood(), 8)
    near, far = (next(p for p in plant.parts(view(plant, away)) if p.name == "leaves") for away in (3.0, 100.0))
    assert len(near.points) > 0.98 * len(plant.now.leaves.size) and len(far.points) < 0.2 * len(near.points)
    assert abs((far.scale ** 2).sum() / (near.scale ** 2).sum() - 1.0) < 0.2


def test_far_off_nothing_comes_or_goes_at_once():
    """Which shoots and leaves are left out changes as a plant grows, and each shrinks away as its turn comes."""
    def drawn(age):
        stems, leaves = (next(p for p in plant_on("ivy", wood(), age).parts(eye) if p.name == name) for name in ("stems", "leaves"))
        corners = stems.points[stems.corners]
        next_one = np.r_[1:len(corners) + 1]
        ends = np.r_[stems.starts[1:], len(corners)]
        next_one[ends - 1] = stems.starts
        cross = np.add.reduceat(np.cross(corners, corners[next_one]), stems.starts)
        return 0.5 * np.linalg.norm(cross, axis=1).sum(), (leaves.scale ** 2).sum()

    eye = view(plant_on("ivy", wood(), 7), 60.0)
    before = drawn(7.0)
    for age in (7.001, 7.002, 7.003):
        after = drawn(age)
        assert np.allclose(after, before, rtol=0.01), age
        before = after


def test_stalks_and_rootlets_are_for_close_views():
    plant = plant_on("ivy", wood(), 6)
    count = {away: {p.name: p.triangles for p in plant.parts(view(plant, away))} for away in (1.0, 30.0)}
    assert count[1.0]["stalks"] > 0 and count[1.0]["holdfasts"] > 0
    assert count[30.0]["stalks"] == 0 and count[30.0]["holdfasts"] == 0
    assert count[30.0]["stems"] < 0.2 * count[1.0]["stems"]


def area(model):
    a, b, c = (model.arrays["verts"][model.arrays["tris"][:, k]] for k in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()


@pytest.mark.parametrize("name", CLIMBERS)
def test_a_leaf_is_as_large_from_far_off_as_from_near(name):
    p = species.resolve({"species": name})["params"]
    for step in range(len(models.RIPENESS)) if models.ripens(p) else (0,):
        rough, low, medium = (np.mean([area(m) for m in models.leaves(p, level, step)]) for level in ("speck", "low", "medium"))
        assert abs(rough / medium - 1.0) < 0.05 and abs(low / medium - 1.0) < 0.25
        assert all(m.arrays["verts"][:, 2].max() < 1.35 * p.leaf_length for m in models.leaves(p, "low", step))


def test_a_flower_cluster_opens_from_its_base():
    p = params.foliage(species.resolve({"species": "wisteria"})["params"], "low")
    bud, half, full = (models.raceme(p, 0.25, stage, 0).arrays() for stage in (0.05, 0.3, 0.55))
    petals = [a["verts"][np.unique(a["tris"][a["mat"] == models.PETAL])] for a in (bud, half, full)]
    assert len(petals[0]) < len(petals[1]) < len(petals[2])
    assert petals[1][:, 2].max() < petals[2][:, 2].max()


# ------------------------------------------------------------------------ in a scene
def test_a_plant_comes_up_on_the_side_of_its_position():
    middle = np.array([0.0, 0.0, 0.0])
    for side in ([3.0, 0.0], [0.0, -2.0]):
        roots = climber("ivy", wood(), 2, side=side).pos[:3]
        assert (roots - middle)[:, :2] @ np.array(side) @ np.ones(3) > 0.0
    along = climber("ivy", wall(), 2, side=[-1.0, -4.0]).pos[:3]
    assert np.allclose(along[:, 0], -1.0, atol=0.02)
    spread = climber("virginia_creeper", wall(), 1, rooted=3)
    assert np.ptp(spread.pos[spread.parent < 0][:, 0]) > 1.5


def test_a_wall_is_drawn_where_the_climber_finds_it():
    w = wall(window={"x": 0.2, "sill": 0.7, "width": 0.8, "height": 0.9}, face="plaster")
    drawn = w.drawn([0.0, 0.0, 0.0])
    assert drawn.material == "plaster" and len(drawn.points) == 4 * len(drawn.starts)
    low = drawn.points[:, 2] > 0.1
    assert np.abs(w.near(drawn.points[low]).gap).max() < 1e-9
    assert np.allclose(np.ptp(drawn.attributes["gs_wall"][:, 0]), 3.0)


def test_ground_cover_keeps_the_grass_out_and_a_trunk_does_not():
    kind = species.resolve({"species": "ivy"})
    cover = kind["module"].grow(kind["params"], Moment(6, 0.54), 2, Place(np.array([4.0, -3.0, 0.0])))
    assert cover.foot > 0.3
    away = np.linalg.norm(cover.now.leaves.base[:, :2], axis=1)
    assert 0.7 < (away < cover.foot).mean() < 0.9                      # counted from where the plant stands
    assert plant_on("ivy", wood(), 6).foot == 0.0


def test_a_copy_lies_on_level_ground():
    kind = species.resolve({"species": "ivy"})
    place = Place(np.array([0.0, 0.0, 2.0]), lambda x, y: 2.0 + 0.5 * np.asarray(x), copied=True)
    plant = kind["module"].grow(kind["params"], Moment(5, 0.54), 2, place)
    assert np.abs(plant.now.stems.pos[:, 2]).max() < 0.15


def test_a_spec_with_climbers():
    plants = spec.normalize({"season": "autumn", "trees": ["ash"], "plants": [
        {"species": "wisteria", "on": "trees.0", "age": 6.5}, {"species": "ivy", "on": {"type": "wall", "size": [4, 3]}, "season": 0.3, "position": [1, 0]},
        {"species": "virginia_creeper", "on": "plants.1"}, {"species": "ivy", "on": "ground", "position": [3, -2]}, "saguaro"]})["plants"]
    a, b, c, d, e = plants
    assert a["age"] == 6.5 and a["season"] == spec.SEASON_TIMES["autumn"] and b["season"] == 0.3
    assert "position" not in a and b["position"] == [1.0, 0.0] and d["position"] == [3.0, -2.0] and e["position"] == [0.0, 0.0]
    assert len({p["seed"] for p in plants}) == 5
    json.dumps(plants)


@pytest.mark.parametrize("on, said", [("trees", "nothing to hold on to"), ("clouds.0", "nothing to hold on to"), ("plants.0", "an earlier plant"), ({"type": "ball"}, "has to be a wall"),
                                      ({"type": "wall", "color": 1}, "color"), ({"type": "wall", "face": "gold"}, "brick or plaster")])
def test_a_support_that_is_none_is_named(on, said):
    with pytest.raises(ValueError, match=said):
        spec.normalize({"plants": [{"species": "ivy", "on": on}]})


def test_several_on_one_support_are_rooted_and_not_counted():
    with pytest.raises(ValueError, match="rooted"):
        spec.normalize({"trees": ["ash"], "plants": [{"species": "ivy", "on": "trees.0", "count": 3}]})
    assert len(spec.normalize({"plants": [{"species": "ivy", "count": 3, "area": {"center": [0, 0], "radius": 9}}]})["plants"]) == 3


def test_a_support_that_is_missing_is_named():
    with pytest.raises(ValueError, match="ivy_1: there is no trees.2 in the scene"):
        support.Supports().of("trees.2", "ivy_1")
    here = support.Supports()
    first = here.of({"type": "wall", "size": [4, 3], "position": [2, 1]}, "ivy_1")
    assert here.of("plants.0", "ivy_2") is first and here.of("ground", "ivy_3") is None and here.of("plants.2", "ivy_4") is None
    assert np.allclose(first.foot, [2.0, 1.0, 0.0])


def test_a_sequence_can_age_a_climber():
    s = {"plants": [{"species": "ivy", "on": "ground", "age": 3}], "sequence": {"frames": 3, "vary": {"plants.0.age": [3, 4]}}}
    assert spec.normalize(spec.at_frame(s, 1))["plants"][0]["age"] == 3.5


@pytest.mark.parametrize("words, on, trees, views", [(["ivy"], "trees.0", 45, 4), (["wisteria"], "trees.0", 18, 4), (["ivy", "--on", "wall", "--views", "1"], "wall", None, 1),
                                                     (["ivy", "--on", "ground"], "ground", None, 4), (["saguaro"], None, None, 4)])
def test_the_command_gives_a_climber_something_to_climb(monkeypatch, words, on, trees, views):
    asked = []
    monkeypatch.setattr(cli, "cmd_build", lambda a: asked.append(json.load(open(a.spec))) or 0)
    assert cli.main(["plant", *words]) == 0
    plant = asked[0]["plants"][0]
    assert (plant.get("on")["type"] if isinstance(plant.get("on"), dict) else plant.get("on")) == on
    assert [t["age"] for t in asked[0]["trees"]] == ([trees] if trees else []) and len(asked[0]["cameras"]) == views
    spec.normalize(asked[0])


def test_the_command_says_that_a_cactus_climbs_nothing():
    with pytest.raises(SystemExit, match="stands on the ground"):
        cli.main(["plant", "saguaro", "--on", "wall"])
