"""Checks on the tree through the year, its fallen leaves, the grass and the island, without Blender."""

import types

import numpy as np
import pytest

from geosky.ground import island, island_shape
from geosky.ground.grass_year import through_year
from geosky.trees import litter, mesh as tmesh, tree
from geosky.trees.leaf_year import Crown
from geosky.trees.phenology import Year, calendar_for
from geosky.trees.sim import Stand, Tree


def seasons(species, age=14, seed=3, **more):
    """What ``tree.Seasons`` holds after two years, without the twig models, which need Blender."""
    res = tree.resolve({"species": species, "age": age})
    grown = Tree(res["params"], seed=seed)
    stand = Stand([grown])
    stand.grow(age - 1)
    shots = [grown.skeleton()]
    for _ in range(2):
        stand.grow(1)
        shots.append(grown.skeleton())
    cal = calendar_for(res["params"])
    years = [Year(a, b, cal) for a, b in zip(shots, shots[1:])]
    placement = {"side_density": 0.6, "side_angle": 50.0, "level": 0.5, "scale": 1.0, "phyllotaxis": res["params"].phyllotaxis, **more}
    first = Crown(years[0], placement)
    return types.SimpleNamespace(years=years, crowns=[first, Crown(years[1], placement, previous=first)], name="t", shots=shots)


@pytest.fixture(scope="module")
def oak():
    return seasons("english_oak")


def shown(s, time):
    k = min(int(time), 1)
    sk, points, rows, state = s.crowns[k].at(time - k)
    return s.crowns[k].key[rows].astype(np.int64) * 4 + s.crowns[k].kind[rows], points, state, sk


def test_twigs_keep_their_place_through_the_year(oak):
    before = None
    for time in np.arange(0.7, 1.32, 1 / 60):
        key, points, _, _ = shown(oak, time)
        assert len(np.unique(key)) == len(key), "no twig is there twice"
        if before is not None:
            _, i, j = np.intersect1d(before[0], key, return_indices=True)
            assert len(i) > 0.9 * len(before[0]), "it is the same crown, also across the new year"
            assert np.linalg.norm(points.position[j] - before[1][i], axis=1).max() < 0.12
        before = key, points.position


def test_shed_twigs_stay_away_and_short_shoots_stay():
    """Bare twigs are gone from the first day on and for good, and a short shoot is the same twig in both years."""
    s = seasons("english_oak", age=32, shed=1.5, shed_wood=0.012, short_shoots=0.6, short_shoot_wood=0.012)
    first, second = s.crowns
    assert first.shed.any() and second.shed[:len(first.shed)][first.shed].all()
    for time in (0.0, 0.5, 1.0, 1.5, 2.0):
        k = min(int(time), 1)
        sk, points, _, _ = s.crowns[k].at(time - k)
        assert not s.crowns[k].shed[sk.uid].any() and (sk.parent < np.arange(len(sk))).all()
        assert np.allclose(sk.pos[points.node[points.kind == 1]], points.position[points.kind == 1])
        assert ((sk.year - sk.birth)[points.node[points.kind == 1]] > 3).any()
    before = None
    for time in np.arange(0.4, 0.9, 0.05):
        key, points, _, _ = shown(s, time)
        if before is not None:
            assert len(np.intersect1d(before, key)) > 0.97 * len(before), "none of them goes in the middle of the season"
        before = key


def test_dead_twigs_can_shrink_away_instead_of_vanishing():
    """With ``wither`` nothing that is thick enough to be seen goes from one moment to the next, also at the turn of the year, and
    without it the tree is the one it always was."""
    more = {"shed": 1.5, "shed_wood": 0.012, "short_shoots": 0.6, "short_shoot_wood": 0.012}
    plain, soft = (seasons("english_oak", age=32, wither=w, **more) for w in (0.0, 0.12))
    for time in (0.05, 0.3, 0.55, 1.0):
        a, b = (s.crowns[0].at(time) for s in (seasons("english_oak", age=32, **more), plain))
        assert np.array_equal(a[0].pos, b[0].pos) and np.array_equal(a[1].scale, b[1].scale)

    def longest_loss(s):
        """The most wood in meters, and the largest twig, that goes in one step of a hundredth of a year."""
        worst, before = [0.0, 0.0], None
        for time in np.arange(0.90, 1.45, 0.01):
            key, points, _, sk = shown(s, time)
            step = np.linalg.norm(sk.pos - sk.pos[np.maximum(sk.parent, 0)], axis=1)
            now = dict(zip(sk.uid.tolist(), step.tolist())), dict(zip(key.tolist(), points.scale.tolist()))
            for k in range(2 if before else 0):
                worst[k] = max(worst[k], max((v - now[k].get(i, 0.0) for i, v in before[k].items()), default=0.0))
            before = now
        return worst

    (wood, twig), (wood_soft, twig_soft) = longest_loss(plain), longest_loss(soft)
    assert wood > 0.08 and twig > 0.9
    assert wood_soft < 0.35 * wood and twig_soft < 0.25 * twig


def test_leaves_only_fall_once_and_all_come_down(oak):
    fallen = [shown(oak, t)[2]["fallen"].mean() for t in np.linspace(0.6, 0.99, 30)]
    assert fallen[0] == 0.0 and fallen[-1] > 0.99
    assert (np.diff(fallen) >= -1e-9).all()


@pytest.mark.parametrize("species", ["norway_maple", "beech"])
def test_side_twigs_stand_as_the_buds_do(species):
    s = seasons(species, age=12)
    _, points, _, sk = shown(s, 0.55)
    side = points.kind == 1
    h = sk.heading[points.node[side]]
    out = points.forward[side] - (points.forward[side] * h).sum(1, keepdims=True) * h
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    if species == "beech":
        assert np.abs(out[np.abs(h[:, 2]) < 0.8][:, 2]).max() < 0.05, "left and right in a level plane"
    else:
        order = np.argsort(points.node[side], kind="stable")
        assert (points.node[side][order][::2] == points.node[side][order][1::2]).all()
        assert ((out[order][::2] * out[order][1::2]).sum(1) < -0.99).all(), "two at a node, facing away from each other"
    word = tmesh.twig_points(s.shots[1], side_density=0.6, seed=3, phyllotaxis=s.crowns[0].phyllotaxis)
    assert (word.kind == 0).sum() == (points.kind == 0).sum()
    # the two draw different nodes to carry side twigs, so their numbers agree only within chance
    pairs = 2 if species == "norway_maple" else 1
    here, there = side.sum() / pairs, (word.kind == 1).sum() / pairs
    assert abs(here - there) < 4.0 * np.sqrt(2.0 * 0.4 * there)


def test_fallen_leaves_stay_put_and_keep_to_the_island(oak):
    plan = island_shape.Plan(island.resolve({"radius": 5.0}), 2)
    ground = island.Sampler(plan)
    fallen = litter.Litter(oak, {"leaves": 4000, "airborne": 200, "follow": 4.0}, sampler=ground, inside=ground.on_turf)
    before, most = None, 0
    for time in np.arange(0.8, 1.3, 1 / 60):
        now = fallen.at(time)
        lying = ~now["flying"]
        x, y = now["position"][lying, 0], now["position"][lying, 1]
        assert ground.on_turf(x, y).all()
        assert len(np.unique(now["id"])) == len(now["id"])
        if before is not None:
            _, i, j = np.intersect1d(before["id"][~before["flying"]], now["id"][lying], return_indices=True)
            moved = now["position"][lying][j] - before["position"][~before["flying"]][i]
            assert np.abs(moved).max(initial=0.0) < 0.02
        before, most = now, max(most, int(now["flying"].sum()))
    assert 50 < most < 300
    on_ground = [int((~fallen.at(t)["flying"]).sum()) for t in (0.8, 0.95, 1.3)]
    assert on_ground[1] > 5 * on_ground[0] and on_ground[2] < 0.5 * on_ground[1]


def test_grass_goes_round_the_year_without_a_break():
    spec = {"preset": "meadow", "flower_density": 6.0}
    assert through_year(spec, 0.15)["height"] < 0.7 * through_year(spec, 0.5)["height"]
    a, b = through_year(spec, 0.9999), through_year(spec, 1.0001)
    for key in ("height", "dryness", "stalks", "lightness", "flower_density"):
        assert a[key] == pytest.approx(b[key], rel=0.01, abs=1e-4)
    assert all(min(through_year(spec, t)["flower_mix"].values()) > 0 for t in np.linspace(0, 1, 13))


def test_island_parts_are_sound():
    p = island.resolve({"preset": "meadow", "radius": 4.0, "depth": 5.0})
    plan = island_shape.Plan(p, 1)
    for points, quads in (island_shape.turf(plan, 0.2), island_shape.lip(plan, 0.1)):
        assert np.isfinite(points).all()
        assert quads.min() >= 0 and quads.max() < len(points)
    sampler = island.Sampler(plan)
    assert sampler.on_turf(0.0, 0.0) and not sampler.on_turf(6.0, 0.0)
    with pytest.raises(ValueError):
        island.resolve({"preset": "no such island"})
