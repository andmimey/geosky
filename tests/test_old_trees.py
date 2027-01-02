"""Checks on what old age does to a tree, and on the store for grown trees. None of it needs Blender.

Most of them use rowans and other small trees, which grow old in a second."""

import functools
import os
from itertools import combinations

import numpy as np
import pytest

from geosky import spec
from geosky.trees import keep, mesh as tmesh, old_age, sim, tree
from geosky.trees.species import SPECIES
from geosky.trees.topology import Topology

YOUNG = {"full_grown": 400}


@functools.lru_cache(maxsize=None)
def rowan(seed=1, age=80, **params):
    return tree.grow({"species": "rowan", "age": age, "seed": seed, "params": params})[0]


def tips(grown):
    return int((grown.nodes.tip == 1).sum())


def outline(grown, cell=0.5):
    """The cells of a picture of the crown from the south that hold foliage."""
    at = (grown.nodes.pos - grown.origin)[grown.nodes.tip == 1]
    return {(int(x), int(z)) for x, z in np.floor(at[:, [0, 2]] / cell)}


def alike(a, b):
    return len(a & b) / len(a | b)


@pytest.mark.parametrize("name", ["rowan", "silver_birch", "norway_spruce"])
def test_a_tree_up_to_its_full_size_knows_nothing_of_old_age(name):
    age = min(SPECIES[name]["params"]["full_grown"], 28)
    one, other = (tree.grow({"species": name, "age": age, "seed": 2, "params": {"full_grown": n}})[0] for n in (age, 400))
    assert np.array_equal(one.nodes.pos, other.nodes.pos) and np.array_equal(one.nodes.radius, other.nodes.radius)


def test_every_species_is_young_at_the_age_it_is_shown_at():
    for name, kind in SPECIES.items():
        assert kind["params"]["full_grown"] >= kind["age"], name


def test_an_old_crown_is_full_and_no_wider_for_it():
    for seed in (1, 2, 3):
        old, thinned = rowan(seed), rowan(seed, **YOUNG)
        assert tips(old) > 1.6 * tips(thinned)
        assert old.skeleton().metrics()["crown_width_m"] < 1.1 * thinned.skeleton().metrics()["crown_width_m"]


def test_an_old_tree_has_no_wire():
    def wire(grown):
        sk = grown.skeleton()
        length = np.linalg.norm(sk.pos - sk.pos[np.maximum(sk.parent, 0)], axis=1)
        return length[tmesh.bare_twigs(sk, 0.4, 0.012)].sum() / length[sk.radius < 0.012].sum()

    assert wire(rowan()) < 0.03 < 0.3 < wire(rowan(**YOUNG))


def test_two_old_trees_are_two_trees():
    plain = {"character": 0.0, "broken_crown": 0.0, "lost_limbs": 0.0}
    own, even = ([outline(rowan(seed, **params)) for seed in range(1, 7)] for params in ({}, plain))
    assert np.mean([alike(*pair) for pair in combinations(own, 2)]) < np.mean([alike(*pair) for pair in combinations(even, 2)]) - 0.03


def test_the_crowns_of_the_limbs_keep_apart():
    def touching(grown):
        N = grown.nodes
        topo, leafy = Topology(N.parent, N.main), N.tip == 1
        at = np.nonzero(leafy)[0]
        owner, _ = old_age.crowns(grown, topo, leafy)
        return old_age.within_reach(N.pos[at], owner[at], np.full(len(at), 0.3), leafy[at]).mean()

    assert touching(rowan()) < 0.6 * touching(rowan(broken_crown=0.0))


def test_a_storm_changes_nothing_before_it():
    calm, struck = (rowan(4, age, lost_limbs=n) for age, n in ((28, 0.0), (28, 20.0)))
    assert np.array_equal(calm.nodes.pos, struck.nodes.pos)
    calm, struck = rowan(4, lost_limbs=0.0), rowan(4, lost_limbs=20.0)
    assert len(calm.nodes) != len(struck.nodes)
    assert tips(struck) > 0.3 * tips(calm), "a tree that lost limbs is not a ruin"


def test_dead_wood_stays_if_it_is_wanted():
    def bare(grown):
        N = grown.nodes
        topo = Topology(N.parent, N.main)
        return int((topo.subtree_sum((N.tip == 1).astype(float)) < 0.5).sum())

    kept = rowan(dead_wood=1.0, lost_limbs=8.0)
    standing = kept.nodes.dead > 0
    assert standing.sum() > 30 and bare(kept) > 3 * bare(rowan(lost_limbs=8.0))
    assert not (kept.nodes.tip[standing] == 1).any() and not standing[kept.buds.node].any(), "it neither grows nor buds"
    assert kept.nodes.dead[standing].min() > 80 - 45, "and falls in the end"


def test_an_old_bole_has_no_kink():
    def sharpest(grown):
        N = grown.nodes
        topo = Topology(N.parent, N.main)
        bole = np.nonzero((topo.order == 0) & (N.radius > 0.4 * N.radius[0]))[0]
        bole = bole[np.argsort(topo.index[bole])]
        way = np.diff(N.pos[bole], axis=0)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        return np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1, 1))[1:]).max()

    assert all(sharpest(rowan(seed)) < 25 for seed in (1, 2, 3))


def test_the_crown_of_an_old_pine_sits_on_a_bare_bole():
    def lowest(**params):
        grown = tree.grow({"species": "scots_pine", "age": 75, "seed": 2, "params": {"max_height": 14, "reach": 2.5, "clear_trunk": 1, **params}})[0]
        return grown.skeleton().metrics()["first_branch_height_m"] / grown.skeleton().metrics()["height_m"]

    assert lowest() > 0.2 > lowest(clear_bole=0.0)


def test_old_age_is_the_same_with_and_without_the_compiled_core(monkeypatch):
    from geosky import native
    if not native.core:
        pytest.skip("no compiled core")
    fast = tree.grow({"species": "rowan", "age": 60, "seed": 5})[0].nodes
    monkeypatch.setattr(native, "core", None)
    slow = tree.grow({"species": "rowan", "age": 60, "seed": 5})[0].nodes
    assert np.array_equal(fast.pos, slow.pos) and np.array_equal(fast.radius, slow.radius)


# ---------------------------------------------------------------------- the store
PAIR = [{"species": "rowan", "age": 20, "seed": 1}, {"species": "silver_birch", "age": 15, "seed": 2, "position": [5, 0]}]


def test_grown_trees_come_back_out_of_the_store(tmp_path, monkeypatch):
    first = tree.grow_group(PAIR, keep=str(tmp_path))
    plain = tree.grow_group(PAIR)
    monkeypatch.setattr(sim.Stand, "grow", lambda *a, **k: pytest.fail("grown again"))
    again = tree.grow_group(PAIR, keep=str(tmp_path))
    for (a, _), (b, _), (c, _) in zip(first, again, plain):
        one, two, three = a.skeleton(), b.skeleton(), c.skeleton()
        for field, value in vars(one).items():
            assert np.array_equal(value, getattr(two, field)), field
            if isinstance(value, np.ndarray):
                assert value.dtype == getattr(three, field).dtype and np.allclose(value, getattr(three, field), atol=1e-4, rtol=1e-3), field
        (at, area), (at_grown, area_grown) = b.leaf_points(b.planted + b.age), c.leaf_points(c.planted + c.age)
        assert np.allclose(at, at_grown, atol=1e-5) and np.allclose(area, area_grown, atol=1e-5)
    assert sum(os.path.getsize(f) for f in tmp_path.iterdir()) < 40 * sum(len(a.skeleton()) for a, _ in first)


def test_the_start_of_the_last_year_is_kept_for_a_time_of_year(tmp_path):
    dated = [{**PAIR[0], "season": 0.4}]
    for _ in range(2):
        (grown, _), = tree.grow_group(dated, keep=str(tmp_path))
        assert grown.before.age == 19 and len(grown.before) < len(grown.skeleton())


def test_whatever_growth_depends_on_makes_another_file(tmp_path):
    def files(specs, env=None, **more):
        tree.grow_group(specs, env=env, keep=str(tmp_path), **more)
        return len(list(tmp_path.iterdir()))

    def around(**neighbors):
        env = sim.Environment()
        env.add_neighbors((0, 0, 0), **neighbors)
        return env

    one = {"species": "rowan", "age": 8, "seed": 1}
    hill = lambda slope: sim.Environment(ground_at=lambda x, y: slope * np.asarray(x))  # noqa: E731
    assert files([one]) == 1 == files([{**one, "season": "winter", "foliage": {"scale": 1.2}, "name": "another"}])
    asked = [({**one, "seed": 2},), ({**one, "age": 9},), ({**one, "params": {"vigor": 0.9}},), ({**one, "events": [{"op": "prune_below", "age": 5, "height": 1}]},),
             (one, around(distance=3)), (one, around(distance=4)), (one, hill(0.1)), (one, hill(0.2))]
    assert [files([a[0]], *a[1:]) for a in asked] == list(range(2, 2 + len(asked)))
    free = sim.Environment(shades=[lambda p: np.zeros(len(p))])
    assert files([one], free) == 1 + len(asked), "what only a function describes is not kept"


def test_a_spoiled_file_is_grown_anew(tmp_path):
    tree.grow_group(PAIR[:1], keep=str(tmp_path))
    file, = tmp_path.iterdir()
    whole = file.read_bytes()
    file.write_bytes(whole[:len(whole) // 2])
    (grown, _), = tree.grow_group(PAIR[:1], keep=str(tmp_path))
    assert len(grown.skeleton()) > 10 and file.read_bytes() == whole


def test_where_the_store_is(tmp_path, monkeypatch):
    monkeypatch.delenv(keep.FOLDER, raising=False)
    assert keep.folder() is None
    monkeypatch.setenv(keep.FOLDER, "b")
    assert keep.folder() == "b" and keep.folder("a") == "a"
    assert spec.normalize({"keep_trees": "grown"}, base_dir=str(tmp_path))["keep_trees"] == str(tmp_path / "grown")
    assert spec.normalize({})["keep_trees"] is None


# ---------------------------------------------------------------------- leaves
def test_leaves_of_an_old_tree_tell_sun_from_shade():
    def leaves(**more):
        return tree.resolve({"species": "rowan", **more})["foliage"]

    assert "sun_leaves" not in leaves() and "sun_leaves" not in leaves(age=27, season=0.7), "a young tree is as it was"
    assert leaves(age=60)["sun_leaves"] == 0.7 and "worn_leaves" not in leaves(age=60, season=0.5)
    assert leaves(age=60, season=0.7)["worn_leaves"] == 0.1
    assert leaves(age=60, season=0.7, foliage={"sun_leaves": 0.0, "worn_leaves": 0.0})["sun_leaves"] == 0.0


def test_the_bole_of_an_old_conifer_stays_straight():
    """Where a leader fell to chance a branch took its place, and the bole of an old redwood turned by 30 degrees there."""
    sk = tree.grow({"species": "norway_spruce", "age": 75, "seed": 2, "params": {"full_grown": 30, "tip_abortion": 0.0},
                    "stages": [{"from_age": 32, "params": {"tip_abortion": 0.25}}]})[0].skeleton()
    i, bole = 0, [0]
    while sk.main[i] >= 0:
        i = int(sk.main[i])
        bole.append(i)
    line = sk.pos[bole]
    line = line[line[:, 2] < 0.75 * line[:, 2].max()][::12]           # the top of an old tree may be crooked
    way = np.diff(line, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    assert np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1.0, 1.0))).max() < 15.0


def test_old_wood_carries_short_shoots():
    young, old, pine = (tree.resolve({"species": s, "age": a})["foliage"] for s, a in (("english_oak", 45), ("english_oak", 170), ("scots_pine", 200)))
    assert "short_shoots" not in young and old["short_shoots"] == 0.3 and "short_shoots" not in pine
    assert tree.resolve({"species": "ash", "age": 140})["foliage"]["short_shoots"] == 0.0, "an old ash is light and airy"
    assert tree.resolve({"species": "english_oak", "age": 170, "foliage": {"short_shoots": 0.0}})["foliage"]["short_shoots"] == 0.0


def test_sprouts_on_an_old_redwood_stay_branches():
    """Sprouts that took over limbs once counted as leaders, and the crown of a redwood grew to 50 m across."""
    grown = tree.grow({"species": "coast_redwood", "age": 90, "seed": 1, "params": {"full_grown": 40}})[0]
    topo = Topology(grown.nodes.parent, grown.nodes.main)
    assert grown.nodes.rebase.max() > 0 and (grown._rank_order(topo)[topo.order > 0] > 0).all()
    assert grown.skeleton().metrics()["crown_width_m"] < 12.0
