"""Checks on the parts that run without Blender: growth, pruning, meshing, the scene spec."""

import numpy as np
import pytest

from geosky import shapes, spec
from geosky.trees import mesh as tmesh, tree
from geosky.trees.params import TreeParams
from geosky.trees.sim import Environment, Stand, Tree
from geosky.trees.species import SPECIES


def grow(species="generic", age=12, seed=3, **extra):
    grown, res, _ = tree.grow({"species": species, "age": age, "seed": seed, **extra})
    return grown.skeleton(), res


def test_same_seed_same_tree():
    a, _ = grow()
    b, _ = grow()
    assert len(a) == len(b)
    assert np.allclose(a.pos, b.pos)
    c, _ = grow(seed=4)
    assert len(c) != len(a) or not np.allclose(c.pos, a.pos)


def test_skeleton_is_a_tree():
    sk, _ = grow(age=15)
    assert sk.parent[0] == -1
    assert (sk.parent[1:] < np.arange(1, len(sk))).all(), "a parent always comes before its children"
    assert (sk.radius > 0).all()
    child = np.arange(1, len(sk))
    assert (sk.radius[sk.parent[child]] >= sk.radius[child] - 1e-9).all(), "branches never get thicker outward"
    assert (sk.pos[:, 2] >= sk.origin[2] - 1e-6).all(), "nothing grows below the ground"
    m = sk.metrics()
    assert 2.0 < m["height_m"] < 12.0


@pytest.mark.parametrize("name", sorted(SPECIES))
def test_every_species_grows(name):
    sk, res = grow(name, age=10)
    assert len(sk) > 20
    assert sk.metrics()["height_m"] > 0.8
    assert not res["notes"], res["notes"]


def test_unknown_parameter_is_refused():
    with pytest.raises(Exception):
        TreeParams.from_dict({"no_such_parameter": 1})


def test_out_of_range_value_is_clamped_with_a_note():
    p = TreeParams.from_dict({"branch_angle": 500})
    assert p.branch_angle <= 110
    assert p.notes


def test_mesh_is_closed_and_carries_attributes():
    sk, res = grow(age=12)
    data = tmesh.build_mesh(sk, res["mesh"])
    assert np.isfinite(data.verts).all()
    assert data.loops.max() < len(data.verts)
    assert len(data.uv) == len(data.loops)
    for name in ("gs_rest", "gs_radius", "gs_age", "gs_branch", "gs_order", "gs_light"):
        assert len(data.attributes[name]) == len(data.verts)
    # every edge between two rings is shared by exactly two faces
    edges = {}
    start = 0
    for total in data.loop_total:
        face = data.loops[start:start + total]
        for a, b in zip(face, np.roll(face, -1)):
            key = (min(a, b), max(a, b))
            edges[key] = edges.get(key, 0) + 1
        start += total
    counts = np.array(list(edges.values()))
    assert (counts <= 2).all(), "no edge has more than two faces"
    assert (counts == 2).mean() > 0.8, "only branch bases and the buried trunk end are open"


def test_twig_points_are_unit_frames():
    sk, _ = grow(age=12)
    pts = tmesh.twig_points(sk)
    assert len(pts) > 50
    assert np.allclose(np.linalg.norm(pts.forward, axis=1), 1.0, atol=1e-6)
    assert np.abs((pts.forward * pts.up).sum(axis=1)).max() < 1e-6
    assert np.allclose(np.linalg.det(pts.matrices()), 1.0, atol=1e-5)


def test_lifting_clears_the_stem():
    sk, _ = grow(age=14, events=[{"year": 13, "type": "lift", "height": 2.5}], params={"clear_trunk": 0.0})
    assert sk.metrics()["first_branch_height_m"] >= 2.5


def test_topiary_stays_inside_its_shape():
    ball = {"type": "sphere", "center": [0, 0, 2.4], "radius": 1.2}
    sk, _ = grow(age=16, events=[{"year": 6, "type": "shape", "shape": ball, "every": 1}])
    tips = sk.pos[sk.tip == 1]
    far = np.linalg.norm(tips - np.array([0, 0, 2.4]), axis=1)
    assert np.percentile(far, 95) < 1.2 + 0.9, "only one year of growth sticks out of the ball"


def test_a_wall_blocks_growth():
    env = Environment()
    env.add_obstacle({"type": "box", "center": [1.5, 0, 5], "size": [1.0, 40, 10]})
    t = Tree(TreeParams.from_dict(SPECIES["generic"]["params"]), seed=2, env=env)
    Stand([t], env=env).grow(14)
    sk = t.skeleton()
    assert sk.pos[:, 0].max() < 1.01


def test_neighbors_make_a_tree_narrower():
    alone, _ = grow(age=18)
    a = {"species": "generic", "age": 18, "seed": 3, "position": [0, 0]}
    others = [{"species": "generic", "age": 18, "seed": 10 + i, "position": [3 * np.cos(i * 1.0472), 3 * np.sin(i * 1.0472)]}
              for i in range(6)]
    crowded = tree.grow_group([a] + others)[0][0].skeleton()
    assert crowded.metrics()["crown_width_m"] < alone.metrics()["crown_width_m"]


def test_shapes_signed_distance():
    f = shapes.sdf({"type": "box", "center": [0, 0, 1], "size": [2, 2, 2]})
    d = f(np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 0.0, 3.5]]))
    assert d[0] < 0 and abs(d[1] - 1.0) < 1e-9 and abs(d[2] - 1.5) < 1e-9


def test_spec_expands_scattered_trees():
    s = spec.normalize({"trees": [{"species": "silver_birch", "count": 6, "area": {"center": [0, 0], "radius": 10}, "spacing": 3}]})
    assert len(s["trees"]) == 6
    xy = np.array([t["position"] for t in s["trees"]])
    gaps = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(6) * 99
    assert gaps.min() >= 3.0
    assert s["season"] == "summer" and s["cameras"][0]["name"] == "main"
