"""Climbers without Blender: how they grow over a support, and that age and season only ever change them a little."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from geosky import climbers, spec
from geosky.climbers import entries, mesh, models, moment, support
from geosky.climbers.grow import CLING, FREE, TWINE
from geosky.trees.foliage import FoliageParams

SPECIES = sorted(climbers.SPECIES)
HOLD = (CLING, TWINE)


def wall(**more):
    return climbers.Wall((3.0, 2.4), (0.0, 0.0), 180.0, **more)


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
@pytest.mark.parametrize("name", SPECIES)
def test_a_seed_always_grows_the_same_plant(name):
    ask = {"species": name, "age": 5, "seed": 7}
    a, b = climbers.grow(ask, wood()), climbers.grow(ask, wood())
    for key in a.nodes:
        assert np.array_equal(a.nodes[key], b.nodes[key]), key
    assert np.array_equal(a.leaves.offset, b.leaves.offset)
    other = climbers.grow({**ask, "seed": 8}, wood())
    assert len(other) != len(a) or not np.allclose(other.pos, a.pos)


@pytest.mark.parametrize("name", SPECIES)
def test_an_older_plant_is_the_younger_one_grown_on(name):
    young, old = (climbers.grow({"species": name, "age": age, "seed": 3}, wood()) for age in (5, 8))
    n, m = len(young), len(young.leaves)
    assert len(old) > n
    for key in ("pos", "normal", "parent", "kind", "from_", "until", "light", "shoot"):
        assert np.array_equal(old.nodes[key][:n], young.nodes[key]), key
    assert np.array_equal(old.leaves.offset[:m], young.leaves.offset)
    # and it looks the same at the same age, whichever of the two is asked
    a, b = climbers.at(young, 4.6, 0.54), climbers.at(old, 4.6, 0.54)
    assert np.allclose(a.stems.pos, b.stems.pos) and np.allclose(a.stems.radius, b.stems.radius)
    assert np.allclose(a.leaves.size, b.leaves.size)


@pytest.mark.parametrize("name", ["ivy", "virginia_creeper"])
@pytest.mark.parametrize("on", [wall, wood, climbers.Land])
def test_a_clinging_shoot_stays_on_the_surface(name, on):
    plant = climbers.grow({"species": name, "age": 6, "seed": 2}, on())
    near = plant.support.near(plant.pos)
    assert held(plant).sum() > 500
    assert np.abs(near.gap[held(plant)]).max() < 0.004


@pytest.mark.parametrize("name", SPECIES)
def test_nothing_passes_through_the_support(name):
    plant = climbers.grow({"species": name, "age": 7, "seed": 5}, wood())
    inside = plant.support.near(plant.pos).gap < -0.004
    assert inside.mean() < 0.002
    # nor do the pieces of stem between two nodes
    child = np.nonzero(plant.parent >= 0)[0]
    middle = 0.5 * (plant.pos[child] + plant.pos[plant.parent[child]])
    assert (plant.support.near(middle).gap < -0.012).mean() < 0.002
    # what is drawn is moved off the surface by its own thickness, outward
    stems = climbers.at(plant, 7, 0.54).stems
    assert (plant.support.near(stems.pos).gap < -0.004).mean() < 0.002


def test_ivy_goes_up_a_bare_wall_and_wisteria_does_not():
    ivy, wisteria = (climbers.grow({"species": name, "age": 7, "seed": 1}, wall()) for name in ("ivy", "wisteria"))
    assert ivy.pos[:, 2].max() > 2.3
    assert not held(wisteria).any()
    assert wisteria.pos[:, 2].max() < 1.3


def test_wisteria_winds_round_a_stem_it_can_grasp_and_not_round_a_thick_one():
    thin = climbers.grow({"species": "wisteria", "age": 5, "seed": 1}, wood())
    on = np.nonzero((thin.kind == TWINE) & (thin.shoot == 0))[0]
    turn = np.unwrap(np.arctan2(thin.pos[on, 1], thin.pos[on, 0] - 0.05 * np.sin(thin.pos[on, 2])))
    assert turn[-1] - turn[0] > 2.0 * np.pi                   # counterclockwise as it rises
    assert thin.pos[on[-1], 2] - thin.pos[on[0], 2] > 1.0
    left = climbers.grow({"species": "wisteria", "age": 5, "seed": 1, "params": {"hand": -1.0}}, wood())
    on = np.nonzero((left.kind == TWINE) & (left.shoot == 0))[0]
    turn = np.unwrap(np.arctan2(left.pos[on, 1], left.pos[on, 0]))
    assert turn[-1] - turn[0] < -2.0 * np.pi
    thick = climbers.grow({"species": "wisteria", "age": 5, "seed": 1}, wood(thick=0.4, limb=False))
    assert not (thick.kind[thick.pos[:, 2] < 2.0] == TWINE).any()


def test_shoots_keep_out_of_a_window():
    w = wall(window={"x": 0.2, "sill": 0.7, "width": 0.8, "height": 0.9})
    plant = climbers.grow({"species": "ivy", "age": 8, "seed": 1, "plants": 2}, w)
    assert not w.shut(plant.pos[held(plant)], margin=0.0).any()
    assert plant.pos[:, 2].max() > 1.8                         # they get past it


def test_a_shoot_hangs_where_the_support_ends():
    plant = climbers.grow({"species": "virginia_creeper", "age": 9, "seed": 1, "plants": 2}, wall())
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

    ask = {"species": "ivy", "age": 6, "seed": 1, "params": {"shade_tolerance": 0.3}}
    sun, shade = climbers.grow(ask, wood()), climbers.grow(ask, wood(), climbers.Light(Dim()))
    assert len(shade) < 0.7 * len(sun)


def test_old_ivy_has_thick_stems_and_plain_leaves_in_the_light():
    plant = climbers.grow({"species": "ivy", "age": 26, "seed": 1, "params": {"spacing": 0.12, "bush_from": 9}}, wood(height=6.0))
    young, old = climbers.at(plant, 6, 0.54), climbers.at(plant, 26, 0.54)
    assert old.stems.radius.max() > 3.0 * young.stems.radius.max()
    assert young.leaves.plain.max() < 0.3
    assert (old.leaves.plain > 0.85).sum() > 50
    high = old.stems.pos[old.leaves.stem][:, 2]
    assert high[old.leaves.plain > 0.85].mean() > high[old.leaves.plain < 0.3].mean()


# ---------------------------------------------------------------------- age and season
def change(plant, a, b):
    """How much differs between two moments: shares of the stems and of the leaf area of its summer, the leaf that changed
    most, and how far the stems that both have moved."""
    full = (climbers.at(plant, a[0], 0.6).leaves.size ** 2).sum()
    a, b = climbers.at(plant, *a), climbers.at(plant, *b)
    leaf = lambda m: dict(zip(m.leaves.key.tolist(), (m.leaves.size ** 2).tolist()))               # noqa: E731
    la, lb = leaf(a), leaf(b)
    jumps = [abs(la.get(k, 0.0) - lb.get(k, 0.0)) for k in la.keys() | lb.keys()]
    _, ia, ib = np.intersect1d(a.stems.key, b.stems.key, return_indices=True)
    return SimpleNamespace(stems=1.0 - len(ia) / max(len(a.stems), len(b.stems)), leaves=sum(jumps) / full, worst=max(jumps, default=0.0),
                           moved=np.linalg.norm(a.stems.pos[ia] - b.stems.pos[ib], axis=1).max(), thicker=np.abs(a.stems.radius[ia] - b.stems.radius[ib]).max())


@pytest.mark.parametrize("name", SPECIES)
def test_a_little_older_is_a_little_different(name):
    plant = climbers.grow({"species": name, "age": 8, "seed": 2}, wood())
    for age in (3.0, 5.95, 6.0, 7.0):
        d = change(plant, (age, 0.54), (age + 0.01, 0.54))
        assert d.stems < 0.03 and d.leaves < 0.06 and d.worst < 0.75, (age, d)
        assert d.moved < 0.03 and d.thicker < 0.0005, (age, d)


@pytest.mark.parametrize("name", SPECIES)
def test_a_day_later_is_a_little_different(name):
    plant = climbers.grow({"species": name, "age": 6, "seed": 2}, wood())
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
    plant = climbers.grow({"species": "ivy", "age": 6, "seed": 2}, wood(now=now))
    assert np.array_equal(plant.pos, climbers.grow({"species": "ivy", "age": 6, "seed": 2}, wood()).pos)     # growth takes no notice
    stems = climbers.at(plant, 6, 0.4).stems
    on = np.isin(stems.kind, HOLD)
    gap = support.Triangles(*support.wood_surface(now, None, 1, 0.006)).near(stems.pos[on]).gap
    assert np.abs(gap).max() < 0.02 and np.percentile(gap, 1) > -0.001


def test_deep_bark_lifts_the_stems():
    ridges = SimpleNamespace(crust="furrowed", girth_scaling=0.0, furrow_depth=0.02, relief=1.0)
    plain, deep = (climbers.at(climbers.grow({"species": "ivy", "age": 5, "seed": 2}, support.Wood(tree(limb=False), None, 1, thinnest=0.008, bark=ridges, relief=high)), 5, 0.54).stems
                   for high in (0.0, 1.0))
    out = np.linalg.norm(deep.pos - plain.pos, axis=1)
    on = np.isin(plain.kind, HOLD)
    assert np.allclose(out[on & (plain.pos[:, 2] < 0.8)], 0.017, atol=1e-3)
    assert out[plain.pos[:, 2] > 1.1].max() < 1e-9


def test_the_year_of_each_species():
    def leaves(name, season):
        return climbers.at(climbers.grow({"species": name, "age": 7, "seed": 2}, wood()), 7, season)

    winter, summer, autumn = (leaves("virginia_creeper", s) for s in (0.04, 0.54, 0.82))
    assert len(winter.leaves.size) == 0 and len(summer.leaves.size) > 300
    assert summer.leaves.turned.max() < 0.01 and autumn.leaves.turned.mean() > 0.9
    assert 0.4 < (autumn.leaves.size ** 2).sum() / (summer.leaves.size ** 2).sum() < 1.0
    ivy = [len(leaves("ivy", s).leaves.size) for s in (0.04, 0.54)]
    assert ivy[0] > 0.5 * ivy[1]
    assert [len(leaves("wisteria", s).flowers.size) > 20 for s in (0.04, spec.SEASON_TIMES["spring"], 0.54)] == [False, True, False]


# --------------------------------------------------------------------------- what is drawn
@pytest.mark.parametrize("detail", ["low", "medium", "high"])
def test_the_meshes_are_sound(detail):
    plant = climbers.grow({"species": "ivy", "age": 6, "seed": 2}, wood())
    now = climbers.at(plant, 6, 0.54)
    for data in (mesh.stems(now, 0.5, detail, 1), mesh.stalks(now, 0.0015, detail)):
        assert np.isfinite(data.verts).all()
        assert data.loops.min() >= 0 and data.loops.max() < len(data.verts)
        assert data.loop_total.sum() == len(data.loops)
        for values in data.attributes.values():
            assert len(values) == len(data.verts) and np.isfinite(values).all()


def test_leaves_left_out_are_made_up_for():
    ask = {"species": "ivy", "age": 6, "seed": 2}
    full, thin = (climbers.at(climbers.grow({**ask, "params": {"simplify": share}}, wood()), 6, 0.54).leaves for share in (0.0, 0.7))
    assert len(thin.size) < 0.4 * len(full.size)
    assert abs((thin.size ** 2).sum() / (full.size ** 2).sum() - 1.0) < 0.2


@pytest.mark.parametrize("name", SPECIES)
def test_the_leaf_models(name):
    species = climbers.SPECIES[name]
    p = FoliageParams.from_dict({**species["foliage"], "detail": "low"})
    assert p.notes == []
    for same in models.leaf_models(p, species.get("plain"), 2, 1):
        for m in same:
            verts = m.arrays()["verts"]
            assert verts[:, 2].max() < 1.35 * p.leaf_length and m.leaf_area > 0.1 * p.leaf_length ** 2


def test_a_flower_cluster_opens_from_its_base():
    p = FoliageParams.from_dict({**climbers.SPECIES["wisteria"]["foliage"], "detail": "low"})
    bud, half, full = (models.raceme(p, 0.25, stage, 1, 0).arrays() for stage in (0.05, 0.3, 0.55))
    petals = [a["verts"][np.unique(a["tris"][a["mat"] == models.PETAL])] for a in (bud, half, full)]
    assert len(petals[0]) < len(petals[1]) < len(petals[2])
    assert petals[1][:, 2].max() < petals[2][:, 2].max()


# ------------------------------------------------------------------------------- the spec
def test_species_are_complete():
    for name, species in climbers.SPECIES.items():
        assert species["description"] and "\n" not in species["description"], name
        assert species["environments"] and set(species["environments"]) <= set(climbers.ENVIRONMENTS), name
        assert climbers.ClimberParams.from_dict(species["params"]).notes == [], name
        assert species["params"]["calendar"] in moment.CALENDARS, name


def test_a_spec_with_climbers():
    s = spec.normalize({"season": "autumn", "trees": ["ash"], "climbers": [{"species": "wisteria", "on": "trees.0", "age": 6.5},
                                                                            {"on": {"type": "wall", "size": [4, 3]}, "season": 0.3}, {"on": "climbers.1", "thorns": 3}]})
    a, b, c = s["climbers"]
    assert a["age"] == 6.5 and a["season"] == spec.SEASON_TIMES["autumn"] and b["season"] == 0.3
    assert b["species"] == "ivy" and len({e["seed"] for e in (a, b, c)}) == 3
    assert any("thorns" in note for note in s["notes"])
    json.dumps(s["climbers"])
    for bad in ("trees", "clouds.0", "climbers.0", {"type": "ball"}, {"type": "wall", "color": 1}):
        with pytest.raises(ValueError):
            entries.normalize([{"on": bad}], 1, "summer", [])
    with pytest.raises(ValueError):
        entries.normalize([{"species": "triffid"}], 1, "summer", [])


def test_a_sequence_can_age_a_climber():
    s = {"climbers": [{"species": "ivy", "on": "ground", "age": 3}], "sequence": {"frames": 3, "vary": {"climbers.0.age": [3, 4]}}}
    assert spec.normalize(spec.at_frame(s, 1))["climbers"][0]["age"] == 3.5
