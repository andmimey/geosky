"""Paving, walls and the patterns they are built from. Needs no Blender."""

import numpy as np
import pytest

from geosky import spec as specs
from geosky.ground import masonry, paving, walls
from geosky.plants import support


def _grid(wide=2.0, n=401):
    g = np.linspace(-wide, wide, n)
    x, y = np.meshgrid(g, g)
    return x.ravel(), y.ravel(), 2.0 * wide / (n - 1)


def test_every_preset_resolves_without_notes():
    for name in paving.PRESETS:
        assert not paving.resolve(name).notes, name
    for name in walls.PRESETS:
        assert not walls.resolve(name).notes, name
    with pytest.raises(ValueError):
        paving.resolve("parquet")
    with pytest.raises(ValueError):
        walls.resolve("hedge")
    with pytest.raises(ValueError):
        paving.resolve({"size": [3]})


@pytest.mark.parametrize("make", [
    lambda u, v: masonry.courses(u, v, np.arange(-3.0, 3.0, 0.1), 0.2, 0.012, 1),
    lambda u, v: masonry.arcs(u, v, 1.5, 0.1, 0.1, 0.012, 1),
    lambda u, v: masonry.rubble(u, v, 0.3, 0.6, 0.02, 1)], ids=["courses", "arcs", "rubble"])
def test_units_lie_apart_by_their_joints(make):
    u, v, cell = _grid(1.0, 501)
    units = make(u, v)
    inside = units.edge > 0.0
    assert 0.6 < inside.mean() < 0.97
    # Two neighboring points inside stones belong to one stone: between two stones there is always joint.
    i, j, ok = (np.asarray(a).reshape(501, 501) for a in (units.i, units.j, units.edge > cell))
    same = (i[:, 1:] == i[:, :-1]) & (j[:, 1:] == j[:, :-1])
    both = ok[:, 1:] & ok[:, :-1]
    assert same[both].mean() > 0.999


def test_a_joint_lies_lower_than_its_stones():
    u, v, cell = _grid(0.5, 401)
    units = masonry.courses(u, v, np.arange(-3.0, 3.0, 0.1), 0.2, 0.012, 1)
    z, share = masonry.relief(units, 0.012, 0.010, 0.004, cell)
    assert z[share > 0.9].mean() == pytest.approx(-0.010, abs=0.002)
    assert abs(z[units.edge > 0.02].mean()) < 0.003


def test_joints_far_off_keep_their_share():
    """A joint narrower than a cell is not lost and not a cell wide: it turns into a shade."""
    u, v, _ = _grid(1.0, 501)
    units = masonry.courses(u, v, np.arange(-3.0, 3.0, 0.1), 0.2, 0.012, 1)
    near, far = (float(masonry.joint_share(units.edge, 0.012, h).mean()) for h in (0.002, 0.05))
    assert far == pytest.approx(near, rel=0.5)


def test_stones_differ_but_keep_to_their_kind():
    u, v, _ = _grid(1.0, 201)
    units = masonry.courses(u, v, np.arange(-3.0, 3.0, 0.1), 0.2, 0.012, 1)
    for kind in masonry.KINDS:
        color = masonry.colors(kind, units, 3)
        assert np.all((color > 0.0) & (color < 0.8)), kind
        assert color.mean(axis=0) == pytest.approx(masonry.mean_color(kind), rel=0.25), kind


def test_a_tree_stands_in_a_pit_without_stones_or_puddles():
    p = paving.resolve({"preset": "flagstones", "size": [12, 12], "pit": 1.6, "wet": 0.9})
    made = paving.Paving(p, None, 4, [(1.0, 2.0, 0.2)])
    x, y, cell = _grid(1.5, 151)
    there = made.at(x + 1.0, y + 2.0, np.full(x.size, cell))
    pit = np.maximum(np.abs(x), np.abs(y)) < 0.45
    far = np.maximum(np.abs(x), np.abs(y)) > 1.3
    kinds = made.kinds()
    assert {kinds[int(k)] for k in np.unique(there.kind[pit])} == {"soil"}
    assert "soil" not in {kinds[int(k)] for k in np.unique(there.kind[far])}
    assert there.wet[pit].max() < 1.0


def test_moss_grows_where_nobody_walks():
    p = paving.resolve({"preset": "setts", "size": [30, 6], "green": 0.7, "use": 0.9})
    made = paving.Paving(p, None, 2, (), [(0.0, 3.1, 180.0, 15.0, 0.3)])
    along = np.linspace(-10.0, 10.0, 3000)
    middle, foot = (made.at(along, np.full(3000, y), np.full(3000, 0.004)).green.mean() for y in (0.0, 2.8))
    assert foot > 2.0 * middle


def test_a_street_falls_to_its_gutters():
    made = paving.Paving(paving.resolve({"preset": "street", "bearing": 90}), None, 1)
    across = np.array([0.0, 3.2, 4.5])
    z = made.height(*(made.params.position[k] + across * made.across[k] for k in (0, 1)))
    assert z[0] > z[1] + 0.03, "the crown of the road is higher than its edge"
    assert z[2] > z[1] + 0.08, "and the footway stands above the gutter"


def test_what_stands_on_paving_stands_on_top():
    made = paving.Paving(paving.resolve({"preset": "setts", "size": [10, 10]}), None, 1)
    top = paving.Laid(paving.Plane(), [made])
    x, y = np.array([0.0, 30.0]), np.zeros(2)
    assert top.height_at(x, y) == pytest.approx([made.height(x[:1], y[:1])[0], 0.0])
    assert top.pools == ()


def test_brick_is_laid_in_bond():
    wall = walls.Wall(walls.resolve({"preset": "brick", "size": [4, 2], "worn": 0.0, "streaks": 0.0, "damp": 0.0, "green": 0.0}), 3)
    s = np.linspace(-1.5, 1.5, 3001)
    marks = []
    for course in (10, 11):
        h = np.full(s.size, (course + 0.5) * 0.075)
        joint = wall.at(s, h, np.full(s.size, 0.001)).color[:, 3] > 0.5
        marks.append(s[1:][joint[1:] & ~joint[:-1]])
    assert len(marks[0]) > 8 and len(marks[1]) > 8
    gap = np.abs(marks[0][:, None] - marks[1][None]).min(axis=1)
    assert np.median(gap) > 0.03, "no joint stands above another"


def test_a_wall_is_something_to_climb():
    p = walls.resolve({"preset": "brick", "size": [6, 2.5], "position": [2, 9], "bearing": 180})
    held = walls.support(p)
    assert isinstance(held, support.Wall) and held.height == pytest.approx(2.5)
    support.check("walls.0", 0, "plants[0]")
    with pytest.raises(ValueError):
        support.check("wall.0", 0, "plants[0]")
    found = support.Supports(walls=[held])
    assert found.walls == [held]


def test_a_spec_takes_one_or_several():
    out = specs.normalize({"paving": "setts", "walls": [{"preset": "brick"}, "rubble"]})
    assert out["paving"] == [{"preset": "setts"}] and out["walls"][1] == {"preset": "rubble"}
    assert specs.normalize({})["paving"] == [] and specs.normalize({})["walls"] == []


def test_the_city_is_paved_unless_the_spec_says_otherwise():
    out = specs.normalize({"environment": "city", "trees": ["plane"]})
    assert out["paving"] == [{"preset": "square"}] and out["grass"] is None
    for said in ({"grass": "park"}, {"terrain": "hills"}, {"paving": "setts"}):
        mine = specs.normalize({"environment": "city", **said})
        assert mine["grass"] == {"preset": "park"}
        assert mine["paving"] == ([{"preset": "setts"}] if "paving" in said else [])
