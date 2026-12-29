"""Crown shyness: trees that wear at each other in the wind keep their crowns apart. Measured as a stand is seen
from above, with the rule and without it."""

import numpy as np
import pytest

from geosky.trees import contact, sim, tree

CELL = 0.12       # size of the cells the stand is drawn in, in meters
LEAVES = 0.25     # how far leaves reach around a shoot tip
SPACING = 4.0
SIDE = 4          # trees in a row


def grow_stand(species="ash", age=22, **params):
    """Sixteen trees of one age in a loose grid."""
    rng = np.random.default_rng(7)
    specs = [{"species": species, "age": age, "seed": k, "params": params,
              "position": [round(float(v), 2) for v in (np.array(divmod(k, SIDE)) - (SIDE - 1) / 2) * SPACING + rng.uniform(-0.7, 0.7, 2)]}
             for k in range(SIDE * SIDE)]
    return [grown for grown, _ in tree.grow_group(specs)]


def tips(grown) -> np.ndarray:
    return grown.nodes.pos[grown.nodes.tip == 1]


def seen_from_above(stand) -> np.ndarray:
    """For every tree, the cells its leaves cover in the middle of the stand (trees, cells, cells)."""
    half = SPACING * (SIDE / 2 - 0.5)
    count = int(2 * half / CELL)
    reach = int(LEAVES / CELL) + 1
    cover = np.zeros((len(stand), count + 2 * reach, count + 2 * reach), dtype=bool)
    for k, grown in enumerate(stand):
        at = np.floor((tips(grown)[:, :2] + half) / CELL).astype(int) + reach
        for i in range(-reach, reach + 1):
            for j in range(-reach, reach + 1):
                if np.hypot(i, j) * CELL <= LEAVES:
                    x, y = at[:, 0] + i, at[:, 1] + j
                    ok = (x >= 0) & (y >= 0) & (x < cover.shape[2]) & (y < cover.shape[1])
                    cover[k, y[ok], x[ok]] = True
    return cover[:, reach:-reach, reach:-reach]


def channel_width(cover) -> float:
    """Median width in meters of the open strips that part two crowns, 0 where there are none. It is taken along their
    middle lines, the open cells that are as far from the nearest crown as from the next."""
    reach = int(1.5 / CELL)
    steps = sorted(((np.hypot(i, j) * CELL, i, j) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1)), reverse=True)
    n = cover.shape[1]
    away = np.full(cover.shape, 9.0)
    for one, far in zip(np.pad(cover, ((0, 0), (reach, reach), (reach, reach))), away):
        for d, i, j in steps:
            far[one[reach + j:reach + j + n, reach + i:reach + i + n]] = d
    nearest, second = np.sort(away, axis=0)[:2]
    middle = (nearest > 0.0) & (second < 1.5) & (second - nearest <= 1.01 * CELL)
    return float(np.median((nearest + second - CELL)[middle])) if middle.sum() > n else 0.0


def same(a, b) -> bool:
    return all(np.array_equal(getattr(one.skeleton(), k), getattr(two.skeleton(), k))
               for one, two in zip(a, b, strict=True) for k in ("pos", "parent", "main", "radius", "tip", "uid"))


@pytest.fixture(scope="module")
def stands():
    return grow_stand(), grow_stand(crown_shyness=0.8)


def test_crowns_keep_apart_and_leave_channels_of_sky(stands):
    (close, shy) = (seen_from_above(stand) for stand in stands)
    (over, over_shy) = (float((c.sum(axis=0) > 1).sum() / c.any(axis=0).sum()) for c in (close, shy))
    assert over > 0.2 and over_shy < 0.25 * over, "leaves of two trees over one spot"
    (open_, open_shy) = (1.0 - float(c.any(axis=0).mean()) for c in (close, shy))
    assert open_shy > 0.1 and open_shy > 3.0 * open_, "sky between the crowns"
    assert channel_width(shy) > max(0.28, 1.5 * channel_width(close))


def test_every_tree_keeps_a_healthy_crown(stands):
    kept = np.array([len(tips(b)) / len(tips(a)) for a, b in zip(*stands)])
    assert np.median(kept) > 0.85 and kept.min() > 0.55, "trees that compete differ by a quarter from any small change"
    tall = [np.array([grown.log[-1]["height"] for grown in stand]) for stand in stands]
    assert np.abs(tall[1] / tall[0] - 1.0).mean() < 0.1
    for grown in stands[1]:
        sk = grown.skeleton()
        assert (sk.parent[1:] < np.arange(1, len(sk))).all() and (sk.radius[sk.parent[1:]] >= sk.radius[1:] - 1e-9).all()
        assert grown.log[-1]["tips"] == len(tips(grown)) and grown.log[-1]["nodes"] == len(sk)


def test_nothing_tender_is_left_in_reach_when_every_knock_counts():
    stand = grow_stand(age=16, crown_shyness=1.0)
    assert min(grown._swing() for grown in stand) > 0.0
    for grown in stand:
        others = np.concatenate([o.nodes.pos[o._leafy(15)] for o in stand if o is not grown]) / sim.BOB
        near = [np.sqrt(((others - p) ** 2).sum(axis=1).min()) for p in tips(grown) / sim.BOB]
        assert min(near) >= grown._swing()


def test_without_neighbors_or_height_nothing_changes():
    shy = {"crown_shyness": 1.0, "shyness_gap": 2.0}
    spec = {"species": "ash", "age": 16, "seed": 3}
    assert same([tree.grow(spec)[0]], [tree.grow({**spec, "params": shy})[0]]), "a tree alone"
    assert same(grow_stand(age=7), grow_stand(age=7, **shy)), "a stand that is not 5 m tall yet"
    assert same(grow_stand(age=14), grow_stand(age=14, shyness_gap=2.0)), "a gap without the rule"


def test_twigs_in_reach_are_found_as_by_measuring_every_pair(monkeypatch):
    rng = np.random.default_rng(3)
    points, owner = rng.uniform(-3, 3, (900, 3)), np.sort(rng.integers(0, 5, 900))
    reach, twig = rng.choice([0.0, 0.2, 0.5, 0.9], 900), rng.random(900) < 0.6
    apart = np.linalg.norm(points[:, None] - points[None], axis=2)
    expected = ((apart < reach[:, None]) & (owner[:, None] != owner[None]) & twig[None]).any(axis=1)
    assert 100 < expected.sum() < 800
    monkeypatch.setattr(contact, "PAIRS", 700)
    for core in {contact.native.core, None}:
        monkeypatch.setattr(contact.native, "core", core)
        assert np.array_equal(contact.within_reach(points, owner, reach, twig), expected)
        assert not contact.within_reach(points, owner, 0.0 * reach, twig).any()
        assert not contact.within_reach(points[:0], owner[:0], reach[:0], twig[:0]).any()
