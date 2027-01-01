"""The compiled core against NumPy: every function that has a compiled twin, and whole products, both ways.

The two must agree to the last bit. A tree grows by thousands of yes-or-no decisions, so the smallest
difference in one year is another tree twenty years later; a tolerance would not hold there. The comparisons
are skipped where the core has not been built (``geosky native``).
"""

import dataclasses
import os
import subprocess
import sys

import numpy as np
import pytest

from geosky import native
from geosky.ground import grass_geometry, greenery, island, island_shape, rock_shape, rocks, terrain, terrain_noise
from geosky.ground import terrain_erosion as erosion
from geosky.ground import terrain_river, terrain_valley
from geosky.sky import clouds, density, evolution, sheet, shell
from geosky.trees import contact, light, sim, store, topology, tree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
compiled = pytest.mark.skipif(native.core is None, reason=f"the compiled core is {native.state}")
CACHES = (density.worley_tile, density.perlin_tile, evolution.moving_worley, evolution.moving_perlin)


def arrays(thing, name="", depth=0) -> dict:
    """Every array and number in ``thing``, by where it was found."""
    if isinstance(thing, (np.ndarray, np.generic, int, float)):
        return {name: np.asarray(thing)}
    if dataclasses.is_dataclass(thing) or (hasattr(thing, "__dict__") and not callable(thing)):
        thing = vars(thing)
    if isinstance(thing, (list, tuple)):
        thing = dict(enumerate(thing))
    if not isinstance(thing, dict) or depth > 5:
        return {}
    return {k: v for key, value in thing.items() for k, v in arrays(value, f"{name}.{key}", depth + 1).items()}


def both(monkeypatch, make):
    """What ``make`` returns with the core and without it, bit for bit the same. Returns it."""
    results = []
    for core in (native.core, None):
        for cached in CACHES:
            cached.cache_clear()
        with monkeypatch.context() as patch:
            patch.setattr(native, "core", core)
            results.append(arrays(make()))
    fast, slow = results
    assert fast and list(fast) == list(slow)
    for name in slow:
        a, b = fast[name], slow[name]
        assert (a.shape, a.dtype) == (b.shape, b.dtype), name
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), f"{name} differs by up to {np.nanmax(np.abs(a * 1.0 - b)):.3g}"
    return fast


# ---------------------------------------------------------------------------------- the loader


def ask(code: str, **env) -> str:
    env = {**os.environ, "PYTHONPATH": ROOT, **env}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip()


def test_core_can_be_switched_off():
    code = "from geosky import native; print(native.core, native.report()['in_use'], native.report()['note'])"
    assert ask(code, GEOSKY_NATIVE="0") == "None False switched off by GEOSKY_NATIVE"


def test_geosky_works_without_the_core(monkeypatch, tmp_path):
    monkeypatch.delenv("GEOSKY_NATIVE", raising=False)
    monkeypatch.setattr(native, "FILE", str(tmp_path / "missing.so"))
    core, why = native._load()
    assert core is None and "geosky native" in why
    monkeypatch.setattr(native, "core", None)
    assert len(tree.grow({"species": "generic", "age": 4, "seed": 1})[0].skeleton()) > 10


@compiled
def test_core_from_older_source_is_not_used(monkeypatch):
    monkeypatch.delenv("GEOSKY_NATIVE", raising=False)
    monkeypatch.setattr(native, "INTERFACE", native.INTERFACE + 1)
    core, why = native._load()
    assert core is None and "older" in why


@compiled
def test_core_refuses_arrays_that_do_not_fit():
    with pytest.raises(ValueError):
        native.core.accumulate(np.array([0, 5]), np.ones(2))
    with pytest.raises(ValueError):
        native.core.path_sum(np.array([-1, 0, 1]), np.ones(2))


# --------------------------------------------------------------------------------- whole products

PLANTS = [
    {"species": "english_oak", "age": 22, "seed": 3},
    {"species": "norway_spruce", "age": 18, "seed": 5},
    {"species": "silver_birch", "age": 16, "seed": 1},
    {"species": "scots_pine", "age": 16, "seed": 8},
    {"species": "generic", "age": 14, "seed": 2, "params": {"sag": 3.0, "reaction_wood": 0.7}},
    {"species": "generic", "age": 15, "seed": 2, "params": {"sag": 0.0}},
]


@compiled
@pytest.mark.parametrize("spec", PLANTS, ids=lambda s: s["species"])
def test_tree_is_the_same(monkeypatch, spec):
    made = both(monkeypatch, lambda: tree.grow(dict(spec))[0].skeleton())
    assert len(made[".pos"]) > 500


@compiled
def test_group_of_trees_is_the_same(monkeypatch):
    specs = [{"species": s, "age": 12, "seed": i, "position": [3.0 * i, 0.5 * i]} for i, s in enumerate(("beech", "norway_maple", "scots_pine"))]
    both(monkeypatch, lambda: [grown.skeleton() for grown, _ in tree.grow_group(specs)])


@compiled
def test_stand_with_crown_shyness_is_the_same(monkeypatch):
    shy = {"crown_shyness": 0.7, "shyness_gap": 1.2}
    specs = [{"species": s, "age": 18, "seed": i, "position": [3.0 * (i % 2), 3.0 * (i // 2)], "params": shy}
             for i, s in enumerate(("english_oak", "beech", "scots_pine", "ash"))]
    both(monkeypatch, lambda: [grown.skeleton() for grown, _ in tree.grow_group(specs)])


@compiled
def test_valley_is_the_same(monkeypatch):
    p = terrain.resolve({"preset": "river_valley", "resolution": 97})
    both(monkeypatch, lambda: [(s.heights, s.drains, s.level, s.floor) for s in terrain_valley.ValleyRun(p, 7, steps=16).stages])


@compiled
@pytest.mark.parametrize("preset", ["hills", "mountains", "stony_desert", "sand_sea", "tundra"])
def test_land_is_the_same(monkeypatch, preset):
    def make():
        made = terrain.generate(terrain.resolve({"preset": preset, "resolution": 129}), 3)
        x = np.linspace(-200.0, 200.0, 300)
        return made.sampler.height_at(x, x[::-1])
    both(monkeypatch, make)


@compiled
@pytest.mark.parametrize("spec", [{"preset": "boulder"}, {"preset": "slate"}, {"preset": "boulder", "age": 0.6}, {"preset": "boulder", "age": 1, "wear": 0.7}], ids=str)
def test_rock_is_the_same(monkeypatch, spec):
    both(monkeypatch, lambda: rock_shape.make_rock(rocks.aged(rocks.resolve(dict(spec))), 1, detail=40))


@compiled
def test_island_is_the_same(monkeypatch):
    def make():
        plan = island_shape.Plan(island.resolve({}), 1)
        return island_shape.extract(island_shape.RockField(plan), 0.4, plan, np.array([0.0, 0, 1]), True)
    both(monkeypatch, make)


@compiled
def test_grass_is_the_same(monkeypatch):
    def make():
        out = []
        for i, kind in enumerate(grass_geometry.SEED_HEADS):
            rng = np.random.default_rng(i)
            out.append(grass_geometry.stalk_clump(rng, kind, 0.6, 4, 0.04, 0.4, 0.004).arrays())
        out.append(grass_geometry.tuft(np.random.default_rng(9), grass_geometry.BladeStyle(0.3, 0.004), 12, 0.03).arrays())
        return out
    both(monkeypatch, make)


@compiled
def test_clouds_are_the_same(monkeypatch):
    p = clouds.params_from_spec({"preset": "mediocris"})
    settings = clouds._heap_settings(p, p.size, 40, 1)
    both(monkeypatch, lambda: density.heap_cloud(**settings))
    settings.pop("anvil")
    both(monkeypatch, lambda: evolution.living_cloud(**settings, time=20.0, wind=[0.6, 0.8]))
    large = {"cauliflower": True, "torn_edges": True, "broken_base": True, "fold_limit": [8, 31, 40.0]}
    both(monkeypatch, lambda: evolution.living_cloud(**settings, time=20.0, wind=[0.6, 0.8], **large))
    both(monkeypatch, lambda: evolution.broken_layer((5000.0, 1500.0, 700.0), 60, 3, time=20.0, wind=(0.6, 0.8), remnants=False))
    both(monkeypatch, lambda: density.layer_cloud(2500.0, 300.0, 40.0, 3))
    both(monkeypatch, lambda: sheet.sheet_cloud((5000.0, 4000.0, 600.0), [60.0, 25.0, 25.0], 3, time=17.0, ring=(0.0, 1500.0)))


# --------------------------------------------------------------------------------- single functions


def some_tree(n: int, seed: int = 0):
    """Parents that come before their children, with a second root now and then, and one main child for most."""
    rng = np.random.default_rng(seed)
    parent = np.maximum(np.arange(n) - rng.geometric(0.3, n), 0)
    parent[rng.random(n) < 0.002] = -1
    parent[0] = -1
    main = np.full(n, -1)
    child = np.flatnonzero(parent >= 0)
    main[parent[child]] = child
    main[rng.random(n) < 0.1] = -1
    return parent, main, rng


@compiled
def test_moss_is_the_same(monkeypatch):
    def grown():
        p = rocks.aged(rocks.resolve({"preset": "boulder", "age": 1, "wear": 0.8, "greenery": 0.6, "greenery_density": 0.2, "detail": 40}))
        rock = rock_shape.make_rock(p, 1)
        cover = greenery.grow(rock, p, 1)
        return cover, greenery.plants(rock, cover, p, 1)

    both(monkeypatch, grown)


@compiled
def test_cloud_shell_is_the_same(monkeypatch):
    way = np.random.default_rng(6).normal(size=(3000, 3)).astype(np.float32)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    look = dict(seed=3, minutes=12.0, coverage=0.4, base=1.1, thickness=0.1, veils=3, streak_length=0.8, streak_width=0.15, curl=0.4, wispiness=0.7,
                undulation=0.2, wave_length=0.5, trails=0.6, edge_softness=0.6, base_water=0.5, unevenness=0.3, renewal=60.0, turn=0.2, shear=0.1, finest=0.05)
    both(monkeypatch, lambda: [shell.Weather(**look)(way * np.float32(1.1 + 0.1 * h)) for h in (0.1, 0.5, 0.9)])


@compiled
@pytest.mark.parametrize("n", [1, 2, 700, 60_000])
def test_sums_over_a_tree(monkeypatch, n):
    parent, main, rng = some_tree(n, n)
    one, three, flags = rng.normal(size=n), rng.normal(size=(n, 3)), rng.random(n) < 0.05

    def make():
        topo = topology.Topology(parent, main)
        known = (topo.depth, topo.is_main, topo.is_head, topo.order, topo.head, topo.index, topo.child_count)
        return (known, topology.path_sum(parent, one), topology.path_sum(parent, three), topo.subtree_sum(one), topo.subtree_sum(three),
                topo.descendants_of(flags), topo.choose_main(np.round(one, 1), ~flags))
    both(monkeypatch, make)


@compiled
@pytest.mark.parametrize("keep", [0.0, 0.3, 0.98, 1.0])
def test_store_keeps_the_same_rows(monkeypatch, keep):
    n, rng = 5000, np.random.default_rng(1)
    values, chosen = {"a": rng.normal(size=(n, 3)), "b": rng.integers(0, 99, n), "c": rng.random(n) < 0.5}, rng.random(n) < keep

    def make():
        rows = store.Store({"a": (np.float64, (3,), 0.0), "b": (np.int32, (), -1), "c": (bool, (), False)})
        rows.add(n, **values)
        return rows.compact(chosen), len(rows), rows.snapshot()
    both(monkeypatch, make)


@compiled
def test_light(monkeypatch):
    rng = np.random.default_rng(2)
    points, area = rng.normal(size=(4000, 3)) * [2.0, 3.0, 1.5], rng.random(4000) * 0.05
    asked = rng.normal(size=(9000, 3)) * 4.0

    def make():
        field = light.LightField(0.3, sun_bias=(0.3, 0.2, 0.9), direct_fraction=0.3)
        field.build(points, area, blockers=lambda q: 0.2 * (q[:, 0] > 2.0))
        return field.exposure, field.direction, field.sample(asked)
    both(monkeypatch, make)


@compiled
def test_twigs_within_reach(monkeypatch):
    rng = np.random.default_rng(6)
    owner = np.repeat(np.arange(6), 5000)
    points = rng.normal(size=(30_000, 3)) * [1.5, 1.5, 3.0] + np.stack([owner % 3, owner // 3, 0 * owner], axis=1) * 2.5
    reach, twig = np.repeat([0.0, 0.1, 0.3, 0.1, 0.2, 0.3], 5000), rng.random(30_000) < 0.4
    found = both(monkeypatch, lambda: contact.within_reach(points, owner, reach, twig))[""]
    assert 1000 < found.sum() < 25_000


def land(ny: int, nx: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(0, 6, nx), np.linspace(0, 5, ny))
    return (40.0 * np.sin(x) * np.cos(y) + rng.normal(size=(ny, nx))).astype(np.float32)


@compiled
@pytest.mark.parametrize("shape", [(33, 33), (40, 71), (200, 150)])
def test_erosion(monkeypatch, shape):
    h, rng = land(*shape), np.random.default_rng(3)
    bias = (1.0 + 0.2 * rng.random((8, *shape))).astype(np.float32)
    tangent, lift = (0.3 + 0.5 * rng.random(shape)).astype(np.float32), rng.random(shape).astype(np.float32)
    fixed, target = erosion.edge_mask(shape).ravel(), h.ravel() * np.float32(0.5)

    def make():
        random = np.random.default_rng(4)
        flow = [erosion.receivers(h, 5.0), erosion.receivers(h, 5.0, random, 0.3), erosion.receivers(h, 5.0, bias=bias)]
        to, length = flow[1]
        area = erosion.accumulate(to, np.full(h.size, 25.0))
        return (flow, random.random(), area, erosion.cut_down(h, lift, 0.01 * area ** 0.45 / length, to, fixed, target),
                erosion.fill_pits(h), erosion.slump(h, 5.0, tangent, 5), erosion.slump(h, 5.0, 0.4, 3, 0.3),
                erosion.settle(h, 5.0, tangent, 4, 300.0), [erosion.blur(h, s) for s in (0.02, 0.3, 0.8, 2.5, 9.0)])
    both(monkeypatch, make)


@compiled
def test_erosion_in_other_precisions(monkeypatch):
    """Double precision heights and a cell size that is a NumPy number are worked out in double precision, core or not."""
    h = land(50, 60)
    both(monkeypatch, lambda: (erosion.slump(h.astype(np.float64), 5.0, 0.4, 3), erosion.slump(h, np.float64(5.0), 0.4, 3),
                               erosion.receivers(h, np.float64(5.0)), erosion.blur(h.astype(np.float64), 1.2), erosion.blur(h.T, 1.2),
                               erosion._block_means(h.T, 4)))


@compiled
def test_noise(monkeypatch):
    rng = np.random.default_rng(5)
    x, y, p = rng.normal(size=(70, 90)) * 300, rng.normal(size=(70, 90)) * 300, (rng.normal(size=(9000, 3)) * 40).astype(np.float32)
    edge = np.array([-1.0, -0.0, 0.0, 1.0, 4096.0, -4096.0, 1e-12, -1e-12])
    n = terrain_noise
    both(monkeypatch, lambda: (n.noise2(x, y, 3), n.noise2(edge, edge[::-1]), n.noise2(x[:, :1], y[:1]), n.noise2(0.3, 1.7),
                               n.fbm2(x, y, 4), n.ridged2(x, y, 5, 4, gain=0.4), n.billow2(x, y, 6), n.warp2(x, y, 7),
                               n.noise3(p, 8), n.noise3(p, 9, 3), n.noise3(p.reshape(90, 100, 3), 9), n.fbm3(p, 10, 3), n.scars3(p, 11),
                               n.scars3(p, 11, 0.3)))


@compiled
def test_nearest_point_of_a_river(monkeypatch):
    rng = np.random.default_rng(6)
    s = np.linspace(0, 40, 333)
    course = terrain_river.Course(100.0 * s, 300.0 * np.sin(s), s + 1.0, 12.0)
    x, y = rng.random(5000) * 4000, rng.normal(size=5000) * 400
    both(monkeypatch, lambda: (course.locate(x, y, 200.0), course._nearest(x, y)))


@compiled
@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_cloud_parts(monkeypatch, kind):
    rng = np.random.default_rng(7)
    points = (rng.normal(size=(30_000, 3)) * 500).astype(kind)
    grid = density.Grid(np.array([-30.0, -40.0, -5.0], np.float32), 1.7, (40, 53, 31))
    spheres = np.concatenate([rng.normal(size=(60, 3)) * 25, 2.0 + 9.0 * rng.random((60, 1))], axis=1).astype(np.float32)
    fields = {f: rng.normal(size=grid.coarser(f).shape).astype(np.float32) for f in (1, 2, 5)}
    edge = np.array([-1e-9, -0.0, 95.99999, 96.0, -96.0, -1e-3], kind)

    def make():
        tile = density.perlin_tile()
        return (tile, density.worley_tile(), evolution.moving_worley(3, 0.4), evolution.moving_perlin(3, 0.4),
                density.sample_tile(tile, 8, points, 37.0, np.random.default_rng(1)), density._trilinear(tile, edge, edge, edge),
                evolution._read(tile, *points.T), evolution._read(tile, edge, edge, edge),
                density.smoothstep(points, -100.0, 700.0), evolution.smoothstep(points, -100.0, 700.0),
                density.ellipsoid_distance(points, (1.0, 2.0, 3.0), (300.0, 200.0, 50.0)), grid.points(np.arange(0, 40 * 53 * 31, 7)),
                [density.sphere_distance(spheres, grid, 6.0, blend) for blend in (0.0, 1.5, 30.0)],
                [grid.enlarge(field, f) for f, field in fields.items()])
    both(monkeypatch, make)


@compiled
def test_rock_parts(monkeypatch):
    rng = np.random.default_rng(8)
    a, b, k = rng.normal(size=9000), rng.normal(size=9000), (0.01 + rng.random(9000)).astype(np.float32)
    along, r2, curve = a.astype(np.float32), (b * b).astype(np.float32), np.float64(0.2)
    both(monkeypatch, lambda: (rock_shape._smooth_max(a, b, k), rock_shape._smooth_max(a, b, 0.3), rock_shape._smooth_max(a, 0.1, 0.3),
                               rock_shape._smooth_max(along, r2, 0.3), rock_shape._add_face(None, along, r2, curve, curve, None, k),
                               rock_shape._add_face(b, along, r2, curve, curve, a, k)))


@compiled
def test_grass_parts(monkeypatch):
    rng = np.random.default_rng(9)
    lines = rng.normal(size=(20, grass_geometry.AXIS_POINTS, 3))

    def make():
        out = []
        for n, k in ((1, 2), (1, 9), (3, 3), (40, 14)):
            paths = np.random.default_rng(k).normal(size=(n, k, 3)).cumsum(axis=1)
            mesh = grass_geometry.MeshData()
            for p in (paths, np.asfortranarray(paths)):
                grass_geometry.add_tubes(mesh, p, 0.01, grass_geometry.rgba((0.1, 0.2, 0.3)), sides=5)
            grass_geometry.add_spindles(mesh, paths[:, 0], paths[:, 1], 0.02, 0.003, grass_geometry.rgba((0.1, 0.2, 0.3)), flatten=0.6)
            out.append(mesh.arrays())
        mesh = grass_geometry.MeshData(axis_points=[lines[:7], lines[7:]])
        return out, mesh.place_on(np.arange(-5, 20), np.random.default_rng(3).normal(size=(25, 3)))
    both(monkeypatch, make)
