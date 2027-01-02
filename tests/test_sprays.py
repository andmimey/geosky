"""Needle sprays along the boughs of conifers: where they hang, how they are turned, and the mesh of far foliage. No Blender."""

import dataclasses

import numpy as np
import pytest

from geosky.trees import far, foliage, mesh as tmesh, sprays, tree
from geosky.trees.leaf_twigs import TwigBuilder


@pytest.fixture(scope="module")
def spruce():
    grown, _, _ = tree.grow({"species": "norway_spruce", "age": 24, "seed": 3})
    return grown.skeleton()


def params(**own):
    return foliage._resolve({"preset": "spruce", **own})[1]


def every(sk, **own):
    """Sprays without luck and clumps."""
    return sprays.choose(sk, params(spray_uneven=0.0, spray_clumps=0.0, **own))


def test_conifers_that_hold_their_needles_have_sprays_by_themselves():
    for name in ("spruce", "fir", "redwood", "cypress"):
        assert foliage._resolve(name)[1].sprays >= 15, name
    for name in ("pine", "larch", "oak", "generic"):
        assert foliage._resolve(name)[1].sprays == 0, name


def test_sprays_hang_on_thin_wood_that_has_lost_its_own_needles(spruce):
    node, slot = sprays.choose(spruce, params())
    assert len(node) > 500
    age = spruce.year - spruce.birth[node]
    assert (age > spruce.leaf_years).all() and (age <= params().spray_years).all()
    assert (spruce.radius[node] < params().spray_wood).all() and (spruce.tip[node] != 2).all()
    assert slot.max() < sprays.MOST and len(np.unique(node * sprays.MOST + slot)) == len(node)


def test_there_are_as_many_as_asked_for_and_fewer_on_older_wood(spruce):
    length = np.linalg.norm(spruce.pos - spruce.pos[np.maximum(spruce.parent, 0)], axis=1)
    age = spruce.year - spruce.birth
    young = (age > spruce.leaf_years) & (age <= 8) & (spruce.radius < 0.012) & (spruce.tip != 2)
    node, _ = every(spruce, sprays=20.0, spray_years=60.0)
    there = np.isin(node, np.nonzero(young)[0]).sum()
    assert there / length[young].sum() == pytest.approx(20.0, rel=0.06)
    old = (age >= 14) & (spruce.radius < 0.012) & (spruce.tip != 2)
    node, _ = every(spruce, sprays=20.0, spray_years=18.0)
    thinned = np.isin(node, np.nonzero(old)[0]).sum() / length[old].sum()
    assert thinned < 9.0
    assert len(every(spruce, sprays=0.0)[0]) == 0


def test_boughs_differ_and_sprays_gather_in_clumps(spruce):
    even, uneven = sprays.fortune(spruce, 0.0), sprays.fortune(spruce, 1.0, seed=2)
    assert (even == 1.0).all()
    assert uneven.min() < 0.1 and uneven.max() > 1.0
    of = spruce.head[np.nonzero(spruce.order == 1)[0]]
    assert all(np.ptp(uneven[spruce.head == h]) == 0.0 for h in np.unique(of)[:20]), "one bough, one lot"
    points = np.random.default_rng(0).uniform(-10, 10, (4000, 3))
    near = points + np.random.default_rng(1).normal(0, 0.03, points.shape)
    a, b = sprays.clumps(points, 1.0), sprays.clumps(near, 1.0)
    assert np.corrcoef(a, b)[0, 1] > 0.97 and a.std() > 0.1
    assert abs(np.corrcoef(a, sprays.clumps(points + [1.7, 0, 0], 1.0))[0, 1]) < 0.15
    full, clumped = len(every(spruce)[0]), len(sprays.choose(spruce, params(spray_uneven=0.0, spray_clumps=0.7))[0])
    assert 0.35 < clumped / full < 0.9


def test_a_spray_stands_out_to_the_side_with_its_upper_side_to_the_sky(spruce):
    p = params()
    node, slot = sprays.choose(spruce, p)
    hung = sprays.hang(spruce, node, slot, p)
    out, up = hung["forward"], hung["up"]
    assert np.allclose(np.linalg.norm(out, axis=1), 1) and np.allclose((out * up).sum(1), 0, atol=1e-9)
    along = (out * spruce.heading[node]).sum(1)
    assert np.degrees(np.arccos(np.median(along))) == pytest.approx(p.side_angle, abs=6)
    level = np.abs(spruce.heading[node][:, 2]) < 0.5
    assert np.median(up[level][:, 2]) > 0.85
    side = (np.cross([0, 0, 1.0], spruce.heading[node]) * out).sum(1)[level]
    assert 0.44 < (side > 0).mean() < 0.56, "as many to the left as to the right"
    foot, tip = spruce.pos[spruce.parent[node]], spruce.pos[node]
    off = np.linalg.norm(np.cross(hung["position"] - foot, tip - foot), axis=1)
    assert off.max() < 1e-6, "a spray begins on the wood"


def test_a_spray_keeps_its_place_when_others_go(spruce):
    p = params()
    node, slot = sprays.choose(spruce, p)
    whole = sprays.hang(spruce, node, slot, p)
    some = np.arange(0, len(node), 7)
    part = sprays.hang(spruce, node[some], slot[some], p)
    for key in whole:
        assert np.array_equal(whole[key][some], part[key]), key


def test_dying_sprays_are_the_share_asked_for_and_most_are_in_the_shade():
    rng = np.random.default_rng(4)
    rand, light = rng.random(20000), rng.random(20000)
    dry = sprays.dying(rand, light, 0.05)
    assert (dry > 0).mean() == pytest.approx(0.05, abs=0.006)
    assert light[dry > 0].mean() < light.mean() - 0.05
    assert dry.max() <= 1.0 and not sprays.dying(rand, light, 0.0).any()


def points_of(sk, p, seed=1):
    plain = tmesh.twig_points(sk, sleeves=True, seed=seed, level=p.level, side_angle=p.side_angle)
    return plain, sprays.add(plain, sk, p, seed)


def test_sprays_leave_the_other_twigs_as_they_were(spruce):
    p = params()
    plain, both = points_of(spruce, p)
    n = len(plain)
    assert len(both) > n and (both.kind[n:] == sprays.SPRAY).all()
    for key in ("position", "forward", "up", "scale", "rand"):
        assert np.array_equal(getattr(both, key)[:n], getattr(plain, key)), key
    bare = foliage._resolve({"preset": "spruce", "sprays": 0.0})[1]
    assert foliage._model_key(p, 1, "summer") == foliage._model_key(bare, 1, "summer"), "the twig models keep their random numbers"
    assert foliage._light_name(p) != foliage._light_name(bare), "but not their shader"


def test_far_foliage_is_one_mesh_of_blades(spruce):
    p = params(detail="far")
    _, points = points_of(spruce, p)
    assert set(np.unique(points.kind)) == {0, sprays.SPRAY}, "the young wood carries sprays in place of sleeves"
    shade = sprays.shades(points, spruce, p, 1)
    data = far.sprays(points, p, 1, shade)
    assert len(data.verts) == 28 * len(points) and data.triangle_count == 14 * len(points)
    assert all(len(v) == len(data.verts) for v in data.attributes.values())
    assert {"gs_light", "gs_rand", "gs_tone", "gs_dry", "lf_rand", "lf_edge"} <= set(data.attributes)
    reach = np.linalg.norm(data.verts.reshape(-1, 28, 3) - points.position[:, None], axis=2).max(1)
    assert np.median(reach) == pytest.approx(p.spray_length, rel=0.35)
    assert shade["gs_tone"].std() > 0.25 and (shade["gs_dry"][points.kind == 0] == 0).all()
    assert len(far.sprays(points, p, 1, shade, share=0.5).verts) == pytest.approx(0.5 * len(data.verts), rel=0.05)


def test_pine_and_larch_have_far_foliage_too(spruce):
    for name in ("pine", "larch"):
        p = foliage._resolve({"preset": name, "detail": "far"})[1]
        node, _ = sprays.standing(spruce, p)
        assert len(node) and (spruce.year - spruce.birth[node] <= spruce.leaf_years).all()


@pytest.mark.parametrize("species, name", [("english_oak", "oak"), ("beech", "beech"), ("ash", "ash"), ("horse_chestnut", "chestnut")])
def test_far_leaves_have_the_area_of_the_leaves_they_stand_for(species, name):
    grown, _, _ = tree.grow({"species": species, "age": 8, "seed": 3})
    sk = grown.skeleton()
    p = foliage._resolve({"preset": name, "detail": "far"})[1]
    near = foliage._resolve({"preset": name, "detail": "low"})[1]
    stage = foliage.season_stage(p, "summer")
    points = tmesh.twig_points(sk, seed=1, side_density=p.side_density, side_angle=p.side_angle, level=p.level)
    models = far.leaf_models(near, stage, 1)
    data = far.leaves(points, models, 1)
    q = data.verts.reshape(-1, 4, 3)
    area = 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)

    def real(kind, make):
        twigs = [getattr(TwigBuilder(near, stage, np.random.default_rng([1, kind, i, 53])), make)(i) for i in range(near.variants)]
        return np.mean([t.leaf_area for t in twigs]) * (points.scale[points.kind == kind] ** 2).sum()

    assert area.sum() == pytest.approx(real(0, "end_twig") + real(1, "side_twig"), rel=0.08)
    assert data.triangle_count == 2 * len(q) and len(data.uv) == 4 * len(q)
    assert np.abs(q - sk.pos.mean(0)).max() < 1.3 * np.abs(sk.pos - sk.pos.mean(0)).max() + 0.6


def test_a_tree_with_very_many_leaves_gets_fewer_and_larger_ones(monkeypatch):
    points = tmesh.TwigPoints(position=np.zeros((500, 3)), forward=np.tile([0, 0, 1.0], (500, 1)), up=np.tile([1.0, 0, 0], (500, 1)), scale=np.ones(500), kind=np.zeros(500, int),
                              light=np.ones(500), rand=np.random.default_rng(0).random(500), length=np.zeros(500), node=np.zeros(500, int))
    p = foliage._resolve("oak")[1]
    models = far.leaf_models(p, foliage.season_stage(p, "summer"), 1)
    all_of_them = far.leaves(points, models)
    monkeypatch.setattr(far, "MOST", 3000)
    some = far.leaves(points, models)
    assert len(some.loop_start) == 3000

    def area(data):
        q = data.verts.reshape(-1, 4, 3)
        return 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1).sum()

    assert area(some) == pytest.approx(area(all_of_them), rel=0.05)


@pytest.mark.parametrize("name", ["spruce", "redwood", "cypress"])
def test_a_spray_model_is_flat_and_as_long_as_it_says(name):
    p = foliage._resolve(name)[1]
    models = [TwigBuilder(p, foliage.season_stage(p, "summer"), np.random.default_rng(i)).spray(i).arrays() for i in range(4)]
    reach = np.array([np.ptp(m["verts"], axis=0) for m in models]).mean(0)
    assert reach[2] == pytest.approx(p.spray_length, rel=0.35)
    assert reach[1] > 0.35 * p.spray_length
    if name != "spruce":                                  # whose sprays hang like curtains
        assert reach[0] < 0.75 * reach[1]


def test_each_tree_has_a_tone_of_its_own(spruce):
    p = params()
    _, points = points_of(spruce, p)
    means = [sprays.tones(spruce, points.node, points.rand, seed).mean() for seed in range(12)]
    assert np.std(means) > 0.08


def test_sprays_at_a_time_of_year(spruce):
    from geosky.trees.leaf_year import Crown
    from geosky.trees.phenology import Year, calendar_for
    grown, res = tree.grow_group([{"species": "norway_spruce", "age": 16, "seed": 2, "season": 0.5}])[0]
    p = params()
    crown = Crown(Year(grown.before, grown.skeleton(), calendar_for(res["params"])), {"sleeve": True, "sleeve_unit": 0.12, "sprays": p, "level": p.level}, evergreen=True)
    sk, points, rows, _ = crown.at(0.5)
    mine = points.kind == sprays.SPRAY
    assert mine.sum() > 200
    node, slot = sprays.choose(sk, p)
    assert mine.sum() == pytest.approx(len(node), rel=0.35)
    later = crown.at(0.52)
    a = dict(zip(crown.key[rows][mine], points.rand[mine]))
    again = later[1].kind == sprays.SPRAY
    same = [a.get(k) == r for k, r in zip(crown.key[later[2]][again], later[1].rand[again])]
    assert np.mean(same) > 0.98
