"""The stony desert, the sand sea and the tundra. Plain numpy, no Blender."""

from types import SimpleNamespace

import numpy as np
import pytest

from geosky.ground import grass, terrain, terrain_covers, terrain_stones
from geosky.ground.terrain_noise import hash2
from geosky.ground.terrain_tundra import cells
from geosky.people.cast import View

NAMES = ("stony_desert", "sand_sea", "tundra")
SMALL = {"resolution": 129, "fine_cell": 0.4}


def made(name, seed=3, **more):
    return terrain.generate(terrain.resolve({"preset": name, **SMALL, **more}), seed)


@pytest.fixture(scope="module")
def lands():
    return {name: made(name) for name in NAMES}


@pytest.mark.parametrize("name", NAMES)
def test_the_same_seed_gives_the_same_land(lands, name):
    again, other = made(name), made(name, seed=4)
    assert np.array_equal(again.surface["points"], lands[name].surface["points"])
    assert not np.array_equal(other.surface["points"], lands[name].surface["points"])


@pytest.mark.parametrize("name", NAMES)
def test_land_is_whole_and_starts_at_zero(lands, name):
    land = lands[name]
    assert not land.params.notes and np.isfinite(land.surface["points"]).all()
    assert float(land.sampler.height_at(0.0, 0.0)) == pytest.approx(0.0, abs=1e-3)
    for layer in ("wash", "stony", "moist", "raised"):
        if layer in land.surface["layers"]:
            values = land.surface["layers"][layer]
            assert values.min() >= 0.0 and values.max() <= 1.0 and np.ptp(values) > 0.3, layer
    assert np.abs(land.surface["points"][:, :2]).max() > 30000.0


@pytest.mark.parametrize("name", NAMES)
def test_a_mesh_for_one_view_has_the_same_shapes(name):
    land = made(name, view_width=50.0, resolution=257)
    assert np.isfinite(land.surface["points"]).all()
    assert float(land.sampler.height_at(0.0, 0.0)) == pytest.approx(0.0, abs=0.02)
    y = np.linspace(15.0, 70.0, 40)
    other = made(name, resolution=257).sampler.height_at(0.0 * y, y)
    own = land.sampler.height_at(0.0 * y, y)
    assert np.sqrt(np.mean((own - own.mean() - other + other.mean()) ** 2)) < 0.35 * max(np.ptp(other), 0.4)


@pytest.mark.parametrize("name", NAMES)
def test_no_layer_jumps_where_two_meshes_meet(lands, name):
    levels = lands[name].sampler.levels
    for inner, outer in zip(levels[:4], levels[1:5]):
        i0, j0, i1, j1 = outer.hole
        for layer in ("hollow", "flow", "wash", "stony", "moist", "raised"):
            if layer in inner.grid.layers:
                one, two = inner.grid.layers[layer][::2, ::2], outer.grid.layers[layer][j0:j1 + 1, i0:i1 + 1]
                edge = np.concatenate([(one - two)[k] for k in (0, -1)] + [(one - two)[:, k] for k in (0, -1)])
                assert np.abs(edge).mean() < 0.05, (layer, inner.grid.cell)


def test_the_plain_is_even_with_shallow_washes_and_far_mountains(lands):
    land = lands["stony_desert"]
    ax = np.arange(-200.0, 200.0, 1.0)
    x, y = np.meshgrid(ax, ax)
    z, wash = land.sampler.height_at(x, y), land.sampler.layer_at("wash", x, y)
    assert np.ptp(z) < 14.0 and 0.03 < (wash > 0.5).mean() < 0.30
    # A floor lies lower than the ground some strides to its side.
    assert z[wash > 0.8].mean() < z[wash < 0.05].mean() - 0.3
    assert float(land.sampler.layer_at("wash", 0.0, 0.0)) < 0.1, "the stage is beside a wash and not in it"
    points = land.surface["points"]
    away = np.hypot(points[:, 0], points[:, 1])
    assert points[(away > 3000.0) & (away < 12000.0), 2].max() > 400.0
    assert np.ptp(points[away < 2500.0, 2]) < 120.0


def test_sand_lies_no_steeper_than_it_can():
    p = terrain.resolve({"preset": "sand_sea"})
    from geosky.ground.terrain_desert import dune_field
    ax = np.arange(-350.0, 350.0, 1.0)
    x, y = np.meshgrid(ax, ax)
    for seed in (1, 2, 3):
        z = dune_field(x, y, p, seed)
        gy, gx = np.gradient(z, 1.0)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        assert (slope > p.talus_angle + 4.0).mean() < 0.01
        # Slip faces: a good part of the sand lies close to that slope, on the side the wind blows toward.
        slip = slope > p.talus_angle - 5.0
        assert 0.03 < slip.mean() < 0.35 and (gx[slip] < 0.0).mean() > 0.7


def test_frost_cracks_enclose_wet_ground(lands):
    net = made("tundra", hummocks=0.0)
    ax = np.arange(-90.0, 90.0, 0.5)
    x, y = np.meshgrid(ax, ax)
    moist, raised = (net.sampler.layer_at(k, x, y) for k in ("moist", "raised"))
    bare = made("tundra", polygons=0.0, hummocks=0.0).sampler
    drier = bare.layer_at("moist", x, y) - moist
    assert drier[raised > 0.6].mean() > 0.2 and drier[raised < 0.1].mean() < 0.0
    rough = lands["tundra"].sampler.height_at(x, y) - bare.height_at(x, y)
    assert 0.05 < rough.std() < 0.6


def test_cells_know_their_nearest_wall():
    rng = np.random.default_rng(0)
    u, v = rng.uniform(-20.0, 20.0, (2, 500))
    near, wall, i, j = cells(u, v, 7)
    assert (wall >= 0.0).all() and near.max() < 1.3
    # Just short of the wall one is still in the same cell, whatever the direction.
    turn = rng.uniform(0.0, 2.0 * np.pi, 500)
    _, _, i2, j2 = cells(u + 0.95 * wall * np.cos(turn), v + 0.95 * wall * np.sin(turn), 7)
    assert (i == i2).mean() > 0.98 and (j == j2).mean() > 0.98


@pytest.mark.parametrize("name, key, value, step", [
    ("stony_desert", "washes", 0.5, 0.002), ("stony_desert", "relief", 1.3, 0.004), ("sand_sea", "relief", 24.0, 0.05),
    ("sand_sea", "dune_crossing", 0.6, 0.002), ("tundra", "hummocks", 0.5, 0.002), ("tundra", "polygons", 0.7, 0.002)])
def test_a_small_change_of_a_number_moves_the_land_a_little(name, key, value, step):
    ax = np.arange(-60.0, 60.0, 0.7)
    x, y = np.meshgrid(ax, ax)
    a, b = (made(name, **{key: v, "horizon_relief": 0.0}).sampler.height_at(x, y) for v in (value, value + step))
    assert np.percentile(np.abs(a - b), 99.5) < 0.07 and np.abs(a - b).max() < 0.4
    assert np.abs(a - b).max() > 0.0


@pytest.mark.parametrize("cover", ["desert", "tundra"])
def test_any_land_takes_any_cover(cover):
    land = terrain.generate(terrain.resolve({"preset": "hills", **SMALL, "cover": cover}), 2)
    plain = terrain.generate(terrain.resolve({"preset": "hills", **SMALL}), 2)
    assert np.array_equal(land.surface["points"], plain.surface["points"])
    own = {"desert": {"wash", "stony"}, "tundra": {"moist", "raised"}}[cover]
    assert set(land.surface["layers"]) - set(plain.surface["layers"]) == own


# ------------------------------------------------------------------------------------------- stones

def eye(x=0.0, y=0.0, lens=32.0):
    return View.looking("main", (x, y, 1.7), (x, y + 20.0, 0.5), lens, (960, 640))


def test_stones_lie_where_a_camera_sees_them(lands):
    land = lands["stony_desert"]
    laid = terrain_stones.lay(land.params, land.sampler, [eye()], 3)
    assert len(laid) == len(terrain_covers.classes(land.params)) == 3
    for one, kind in zip(laid, terrain_covers.classes(land.params)):
        assert 100 < len(one["size"]) < 40000 and one["size"].max() <= kind.size
        assert np.linalg.norm(one["points"][:, :2], axis=1).max() <= one["reach"] + 1.0
        assert one["points"][:, 1].min() > -3.0
        assert np.allclose(one["points"][:, 2], land.sampler.height_at(one["points"][:, 0], one["points"][:, 1]))
        assert np.allclose(np.einsum("nij,nik->njk", one["frames"], one["frames"]), np.eye(3), atol=1e-6)
    assert laid[0]["reach"] > laid[1]["reach"] > laid[2]["reach"]


def test_stones_stay_where_they_are_when_the_camera_moves(lands):
    land = lands["stony_desert"]
    a, b = (terrain_stones.lay(land.params, land.sampler, [eye(y=y)], 3) for y in (0.0, 0.05))
    for one, other in zip(a, b):
        size = {tuple(np.round(p, 4)): s for p, s in zip(other["points"][:, :2], other["size"])}
        # One that is in the first picture and not in the second was about to vanish, or lies at the edge of what is laid out.
        both = [(s, size[tuple(np.round(p, 4))]) for p, s in zip(one["points"][:, :2], one["size"]) if tuple(np.round(p, 4)) in size]
        assert len(both) > 0.97 * len(one["size"])
        assert max(abs(s - t) for s, t in both) < 0.03 * one["size"].max() + 1e-6


def test_stones_keep_clear_and_none_means_none(lands):
    land = lands["stony_desert"]
    laid = terrain_stones.lay(land.params, land.sampler, [eye()], 3, keep_out=[(0.0, 9.0, 2.0)])
    for one in laid:
        assert np.hypot(one["points"][:, 0], one["points"][:, 1] - 9.0).min() > 2.0
    bare = SimpleNamespace(**{**land.params.to_dict(), "stones": 0.0})
    assert sum(len(one["size"]) for one in terrain_stones.lay(bare, land.sampler, [eye()], 3)) == 0


def test_random_numbers_of_lattice_cells():
    i, j = np.meshgrid(np.arange(-150, 150), np.arange(-150, 150))
    a = hash2(i, j, 1, 1)
    assert a.min() >= 0.0 and a.max() < 1.0 and a.mean() == pytest.approx(0.5, abs=0.01)
    assert abs(np.corrcoef(a[:, 1:].ravel(), a[:, :-1].ravel())[0, 1]) < 0.02
    assert abs(np.corrcoef(a.ravel(), hash2(i, j, 1, 2).ravel())[0, 1]) < 0.02
    assert abs(np.corrcoef(a.ravel(), hash2(i, j, 2, 1).ravel())[0, 1]) < 0.02


def test_thin_grass_stays_thin_in_the_distance():
    eye = grass.Viewpoint((0.0, 0.0, 0.0), 1.7, 1.0, 4000.0, 8.0)

    def discs(**more):
        params = grass.resolve({"preset": "desert_tufts", **more})[0]
        return {one["name"]: one for one in grass.plan_layers(params, 1, eye) if one["name"] in ("middle grass", "far grass", "horizon grass")}
    thin, turf = discs(), discs(sparse=False)
    for name, one in thin.items():
        blades, other = (d["density"] * np.mean([m.blades for m in d["models"]]) for d in (one, turf[name]))
        assert blades <= 1.05 * other, name
    # Without it the discs lie edge to edge.
    assert thin["middle grass"]["density"] < 0.5 * turf["middle grass"]["density"]


def test_ground_cover_presets_stay_in_range():
    for name in ("desert_tufts", "tundra"):
        assert grass.resolve({"preset": name})[2] == []


def test_land_that_climbs_all_around_closes_the_view():
    flat = {"preset": "flat", "resolution": 129, "fine_cell": 0.5, "horizon_relief": 0.0}
    plain, hollow = (terrain.generate(terrain.resolve({**flat, **more}), 3).sampler for more in ({}, {"rim": 50.0, "rim_start": 170.0, "rim_end": 420.0}))
    a = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    gained = [hollow.height_at(r * np.cos(a), r * np.sin(a)) - plain.height_at(r * np.cos(a), r * np.sin(a)) for r in (20.0, 165.0, 300.0, 430.0, 900.0)]
    assert np.abs(gained[0]).max() < 0.05 and np.abs(gained[1]).max() < 0.3, "level where one stands"
    assert 20.0 < gained[2].mean() < 35.0
    assert gained[3] == pytest.approx(50.0, abs=1.0) and gained[4] == pytest.approx(50.0, abs=1.0), "and it stays up"
