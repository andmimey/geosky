"""The floor of a wood, and the finer desert ranges. Needs no Blender."""

from types import SimpleNamespace

import numpy as np
import pytest

from geosky import spec as specs
from geosky.ground import forest_floor as floors
from geosky.ground import terrain

TREES = [floors.Trunk(0.0, 0.0, 0.35, 5.0, "beech"), floors.Trunk(9.0, 0.0, 0.3, 4.0, "scots_pine", True)]


def _field(reach=3.0, n=121, x0=0.0, y0=0.0):
    g = np.linspace(-reach, reach, n)
    x, y = np.meshgrid(g, g)
    return x.ravel() + x0, y.ravel() + y0


def test_every_preset_resolves_without_notes():
    for name in floors.PRESETS:
        assert not floors.resolve(name).notes
    with pytest.raises(ValueError):
        floors.resolve("lino")


def test_layers_stay_shares_and_the_wood_ends():
    floor = floors.Floor(floors.resolve({"preset": "leaf_litter", "radius": 20}), TREES, 2)
    made = floor.at(*_field(), 0.02)
    for layer in (made.moss, made.earth, made.root, made.needles):
        assert layer.min() >= 0.0 and layer.max() <= 1.0
    assert 0.0 <= made.litter.min() and made.litter.max() < 1.7
    far = floor.at(np.array([60.0]), np.array([0.0]), 0.1)
    assert far.litter[0] == far.moss[0] == 0.0 and floor.within(np.array([60.0]), np.array([0.0]))[0] < 0.0


def test_moss_keeps_to_the_foot_of_a_trunk():
    floor = floors.Floor(floors.resolve({"preset": "leaf_litter", "roots": 0}), TREES[:1], 5)
    a = np.linspace(0.0, 2.0 * np.pi, 400)
    foot, away = (floor.at(r * np.cos(a), r * np.sin(a), 0.02).moss.mean() for r in (0.45, 3.0))
    assert foot > away


def test_needles_lie_under_the_pine_and_leaves_under_the_beech():
    floor = floors.Floor(floors.resolve("leaf_litter"), TREES, 2)
    pick = np.linspace(0.0, 0.999, 500)
    names = floor.kinds()
    assert names == ["beech", "scots_pine"]
    under = [np.bincount(floor.whose(np.full(500, x), np.zeros(500), pick), minlength=2) for x in (0.5, 8.5)]
    assert under[0][0] > 400 and under[1][1] > 400
    assert floor.at(np.array([0.5, 8.5]), np.array([0.5, 0.5]), 0.02).needles == pytest.approx([0.0, 1.0], abs=0.1)


def test_leaves_are_fresh_in_november_and_not_in_july():
    assert floors.fresh_share(0.87) > 0.7 > 0.1 > floors.fresh_share(0.55)
    assert floors.fresh_share(0.0) == pytest.approx(floors.fresh_share(1.0))


def test_leaves_stay_where_they_are_when_the_camera_moves():
    floor = floors.Floor(floors.resolve("beech_wood"), TREES[:1], 3)

    def seen(x):
        view = SimpleNamespace(place=np.array([x, -4.0, 1.5]), turn=np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), width=0.6, shift=(0.0, 0.0))
        got = floor.scatter([view], 200.0, 5.0, 9, lambda x, y: np.ones(len(x)))
        return {(int(i), int(j)): (px, py) for i, j, px, py in zip(got["i"], got["j"], got["x"], got["y"])}

    one, two = seen(0.0), seen(0.3)
    both = one.keys() & two.keys()
    assert len(both) > 0.7 * len(one) and all(one[k] == two[k] for k in both)
    assert all(y > -5.0 for _, y in one.values()), "none behind the camera"


@pytest.mark.parametrize("species", ["beech", "english_oak", "plane", "ash"])
def test_a_fallen_leaf_lies_down(species):
    made = floors.leaf(species, 4, 0.7)
    size = floors.foliage_of(species).leaf_length
    long, high = np.ptp(made["points"][:, :2], axis=0).max(), np.ptp(made["points"][:, 2])
    assert high < 0.7 * long and long < 2.2 * size
    assert made["uv"].shape == (len(made["triangles"]), 3, 2) and made["triangles"].max() < len(made["points"])


def test_the_floor_is_planned_round_what_stands_there():
    from geosky.ground import floor_build

    stone = np.array([[3.0, 3.0, 0.0], [4.0, 4.0, 1.0]])
    floor = floor_build.plan({"preset": "mossy"}, [(1.0, 2.0, 0.48, 4.0)], ["norway_spruce"], [stone], None, 3, 90.0)
    tree, rock = floor.trunks
    assert tree.radius == pytest.approx(0.3) and tree.needles and floor.kinds() == ["norway_spruce"]
    assert (rock.x, rock.y, rock.crown) == (3.5, 3.5, 0.0)
    assert floor.center == (1.0, 2.0) and callable(floor_build.build)


def test_sticks_and_needles_are_whole():
    made = floors.stick(3, 0.6, 0.006, 2.0)
    assert made["quads"].max() == len(made["points"]) - 1 and np.isfinite(made["points"]).all()
    assert np.ptp(made["points"][:, 0]) > 0.5
    mat = floors.needle_mat("scots_pine", 2)
    assert mat["triangles"].max() < len(mat["points"]) and mat["points"][:, 2].max() < 0.03


def test_the_forest_has_a_floor_unless_the_spec_says_otherwise():
    out = specs.normalize({"environment": "forest", "trees": ["beech"]})
    assert out["floor"] == {"preset": "leaf_litter"} and out["grass"] == {"preset": "woodland"}
    old = specs.normalize({"environment": "forest", "terrain": "hills"})
    assert old["floor"] is None and old["grass"] == {"preset": "wild"}
    mine = specs.normalize({"environment": "forest", "floor": "mossy"})
    assert mine["floor"] == {"preset": "mossy"} and mine["grass"] == {"preset": "woodland"}


# ------------------------------------------------------------------------------------ desert ranges
@pytest.fixture(scope="module")
def ranges():
    small = {"preset": "desert_range", "resolution": 129, "fine_cell": 1.0, "range_cell": 40.0}
    return terrain.generate(terrain.resolve(small), 4), terrain.generate(terrain.resolve({**small, "range_cell": 0.0}), 4)


def test_the_near_range_is_a_mesh_of_its_own(ranges):
    fine, coarse = ranges
    assert not coarse.range and len(fine.range["points"]) > 20000
    assert set(fine.range["layers"]) <= set(fine.surface["layers"]), "the ground's shader knows all its layers"
    top = fine.range["points"][:, 2].max()
    assert 0.6 * 850.0 < top < 1.5 * 850.0


def test_the_land_stays_below_it(ranges):
    fine, coarse = ranges
    points = fine.range["points"]
    high = points[points[:, 2] > 120.0][::37]
    assert (fine.sampler.height_at(high[:, 0], high[:, 1]) < high[:, 2]).mean() > 0.97
    near = np.hypot(*fine.surface["points"][:, :2].T) < 800.0
    assert np.allclose(fine.surface["points"][near], coarse.surface["points"][near], atol=0.3), "the plain before it is as it was"
