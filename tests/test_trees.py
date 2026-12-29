"""Checks on the parts that run without Blender: growth, pruning, meshing, the scene spec."""

import json

import numpy as np
import pytest

from geosky import shapes, spec
from geosky.trees import mesh as tmesh, phenology, species, tree
from geosky.trees.params import TreeParams
from geosky.trees.sim import Environment, Stand, Tree
from geosky.trees.species import SPECIES
from geosky.trees.topology import path_sum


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


def trunk_direction(sk, low, high):
    """Mean direction of the trunk between two heights above the ground."""
    trunk = np.nonzero(sk.order == 0)[0]
    trunk = trunk[np.argsort(sk.index[trunk])]
    z = sk.pos[trunk, 2] - sk.origin[2]
    part = sk.pos[trunk[(z >= low) & (z <= high)]]
    d = part[-1] - part[0]
    return d / np.linalg.norm(d)


def in_shade(species, age, seed=2, density=0.12, params=None):
    """A tree with an old wood standing close around it."""
    env = Environment()
    env.add_neighbors((0, 0, 0), distance=3.0, height=14, density=density)
    grown, _, _ = tree.grow({"species": species, "age": age, "seed": seed, "params": params or {}}, env=env)
    return grown.skeleton()


def test_a_leaning_tree_rights_itself():
    sk, _ = grow(age=15, params={"lean": 45, "lean_azimuth": 90, "leader_upward": 0.5})
    butt, stem = trunk_direction(sk, 0.0, 0.6), trunk_direction(sk, 3.0, 5.0)
    assert 30 < np.degrees(np.arccos(butt[2])) < 50, "the foot keeps the angle the tree started at"
    assert butt[0] > 0.5 and abs(butt[1]) < 0.2, "a bearing of 90 is east, which is +X"
    assert np.degrees(np.arccos(stem[2])) < 20, "the leader has turned back up"


def test_stages_change_a_tree_from_a_given_age():
    young = {"side_vigor": 0.45, "side_vigor_mature": 0.45, "branch_angle": 35}
    spread = [{"from_age": 10, "params": {"side_vigor": 1.0, "side_vigor_mature": 1.0, "branch_angle": 65}}]
    plain, _ = grow(age=10, params=young)
    staged, _ = grow(age=10, params=young, stages=spread)
    assert np.array_equal(plain.pos, staged.pos), "nothing changes before the stage begins"
    plain, _ = grow(age=20, params=young)
    staged, _ = grow(age=20, params=young, stages=spread)
    assert staged.metrics()["crown_width_m"] > 1.5 * plain.metrics()["crown_width_m"]


def test_a_stage_can_come_in_slowly_and_is_checked():
    p = TreeParams.from_dict({"shoot_length": 0.6, "stages": [{"from_age": 10, "over": 5, "params": {"shoot_length": 0.1}}]})
    assert [round(p.at_age(a).shoot_length, 2) for a in (9, 10, 12, 14, 30)] == [0.6, 0.5, 0.3, 0.1, 0.1]
    with pytest.raises(ValueError, match="lean"):
        TreeParams.from_dict({"stages": [{"from_age": 5, "params": {"lean": 10}}]})
    with pytest.raises(ValueError, match="from_age"):
        TreeParams.from_dict({"stages": [{"params": {"vigor": 1}}]})
    clamped = TreeParams.from_dict({"stages": [{"from_age": 5, "params": {"branch_angle": 500}}]})
    assert clamped.at_age(5).branch_angle <= 110 and "from age 5" in clamped.notes[0]


def test_a_species_of_your_own_from_a_file(tmp_path):
    path = tmp_path / "old_pear.json"
    path.write_text(json.dumps({"based_on": "rowan", "age": 9, "params": {"max_height": 13}, "bark": "elm"}))
    grown, res, _ = tree.grow({"species": str(path), "seed": 1})
    assert grown.age == 9 and grown.name == "old_pear"
    assert res["params"].max_height == 13 and res["params"].tip_radius == SPECIES["rowan"]["params"]["tip_radius"]
    assert res["bark"]["preset"] == "elm" and res["foliage"]["preset"] == "rowan"


@pytest.mark.parametrize("text, message", [
    ("{", "not valid JSON"), ("[]", "one JSON object"), ('{"parms": {}}', "unknown field"), ('{"age": "old"}', "age must be a number"),
    ('{"params": {"shoot_length": "long"}}', "shoot_length must be a number"), ('{"params": {"shoot_len": 1}}', "shoot_len"),
    ('{"bark": "tin"}', "'tin' is not a preset"), ('{"based_on": "tin"}', "based_on")])
def test_a_faulty_species_file_is_explained(tmp_path, text, message):
    path = tmp_path / "mine.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=message) as err:
        tree.resolve({"species": str(path)})
    assert "mine.json" in str(err.value)


def test_a_missing_species_is_explained():
    with pytest.raises(ValueError, match="nowhere.json not found"):
        tree.resolve({"species": "nowhere.json"})
    with pytest.raises(ValueError, match="english_oak"):
        tree.resolve({"species": "englsh_oak"})


def test_apical_control_favors_the_top_or_the_base():
    def foot(sk):
        """Radius of the crown in the lowest fifth of the tree, in meters."""
        tips = sk.pos[sk.tip == 1]
        low = tips[tips[:, 2] < 0.2 * sk.pos[:, 2].max()]
        return float(np.percentile(np.linalg.norm(low[:, :2], axis=1), 90))

    free = {"clear_trunk": 0, "ground_clearance": 0}
    top, even, base = (grow(age=20, params={**free, "apical_control": c})[0] for c in (0.7, 0.0, -0.7))
    assert foot(top) < 0.7 * foot(even) and foot(even) < foot(base)
    assert base.metrics()["height_m"] < 0.85 * even.metrics()["height_m"] < 1.2 * top.metrics()["height_m"]


def test_a_shaded_leader_stretches():
    a, b = in_shade("ash", 12), in_shade("ash", 12, params={"shade_avoidance": 0.8})
    assert b.metrics()["height_m"] > 1.2 * a.metrics()["height_m"]
    assert len(b) / b.metrics()["height_m"] < len(a) / a.metrics()["height_m"], "with less wood on every meter of stem"
    a, _ = grow("ash", age=10)
    b, _ = grow("ash", age=10, params={"shade_avoidance": 0.8})
    assert np.array_equal(a.pos, b.pos), "in the open it makes no difference"


def test_shaded_branches_turn_level():
    def slope(sk):
        side = (sk.order > 0) & (sk.parent >= 0)
        d = sk.pos[side] - sk.pos[sk.parent[side]]
        return float(np.median(np.abs(d[:, 2]) / np.linalg.norm(d, axis=1)))

    assert slope(in_shade("beech", 18, params={"shade_plagiotropy": 0.8})) < 0.5 * slope(in_shade("beech", 18))


def test_reaction_wood_lifts_the_ends_of_branches():
    def ends_above_bases(sk):
        """How much steeper the outer fifth of the longest boughs rises than their inner third, in degrees."""
        size = np.bincount(sk.head, minlength=len(sk))
        heads = np.nonzero((sk.order == 1) & ~sk.is_main)[0]
        out = []
        for h in heads[np.argsort(-size[heads])][:30]:
            axis = np.nonzero(sk.head == h)[0]
            p = np.concatenate([sk.pos[[sk.parent[h]]], sk.pos[axis[np.argsort(sk.index[axis])]]])
            n = len(p)
            inner, outer = p[n // 3] - p[0], p[-1] - p[n - 1 - max(n // 5, 1)]
            out.append(np.degrees(np.arcsin(outer[2] / np.linalg.norm(outer)) - np.arcsin(inner[2] / np.linalg.norm(inner))))
        return float(np.mean(out))

    plain, _ = grow("norway_spruce", age=20, params={"sag": 5})
    lifted, _ = grow("norway_spruce", age=20, params={"sag": 5, "reaction_wood": 0.8})
    assert ends_above_bases(plain) < 0 and ends_above_bases(lifted) > 8


def test_old_wood_sprouts_when_light_reaches_it():
    def sprouted(until_year, epicormic):
        """Nodes on shoots that came from old wood."""
        env = Environment()
        env.add_neighbors((0, 0, 0), distance=3.0, density=0.25, until_year=until_year)
        grown, _, _ = tree.grow({"species": "english_oak", "age": 18, "seed": 1, "params":
                                 {"epicormic": epicormic, "clear_trunk": 4, "ground_clearance": 0}}, env=env)
        N = grown.nodes
        return N, path_sum(N.parent, N.sprout.astype(float)) > 0

    N, released = sprouted(15, 1.0)
    assert released.sum() > 30
    assert (N.pos[released, 2] < 4).any(), "also on the bole that clear_trunk keeps free of ordinary branches"
    assert sprouted(None, 1.0)[1].sum() < 0.2 * released.sum(), "without a change in light the bark stays quiet"
    assert sprouted(15, 0.0)[1].sum() == 0


def test_a_year_can_be_shown_with_the_new_growth_rules():
    params = tree.resolve({"species": "english_oak", "params": {"lean": 20, "epicormic": 0.8, "reaction_wood": 0.5, "shade_avoidance": 0.5,
                           "shade_plagiotropy": 0.5, "apical_control": 0.2}, "stages": [{"from_age": 8, "params": {"vigor": 0.8}}]})["params"]
    _, year = phenology.grow_year(params, 12, 1)
    spring, end = year.at(0.4), year.at(1.0)
    assert len(year.before) < len(spring) <= len(end) + int(year.lost.sum())
    assert np.isfinite(spring.pos).all()


def side_twigs(species, phyllotaxis):
    sk, _ = grow(species, age=12)
    pts = tmesh.twig_points(sk, side_density=1.0, phyllotaxis=phyllotaxis)
    side = pts.kind == 1
    h = sk.heading[pts.node[side]]
    out = pts.forward[side] - (pts.forward[side] * h).sum(axis=1, keepdims=True) * h
    return sk, pts, pts.node[side], out / np.linalg.norm(out, axis=1, keepdims=True)


def test_twigs_stand_in_pairs_on_opposite_species():
    sk, pts, node, out = side_twigs("norway_maple", "opposite")
    first, second = np.split(np.arange(len(node)), 2)
    assert np.array_equal(node[first], node[second]) and len(np.unique(node)) == len(first)
    assert (out[first] * out[second]).sum(axis=1).max() < -0.99, "the two of a pair face away from each other"
    where = np.full(len(sk), -1)
    where[node[first]] = first
    next_up = first[(where[sk.parent[node[first]]] >= 0) & (np.abs(sk.heading[node[first], 2]) < 0.8)]
    turn = (out[next_up] * out[where[sk.parent[node[next_up]]]]).sum(axis=1)
    assert len(next_up) > 20 and np.median(np.abs(turn)) < 0.2, "and each pair stands square to the last"
    rand = pts.rand[pts.kind == 1]
    assert (rand[first] != rand[second]).mean() > 0.99, "each twig of a pair has its own random number"


def test_twigs_lie_in_two_flat_ranks_on_distichous_species():
    sk, _, node, out = side_twigs("beech", "distichous")
    level = np.abs(sk.heading[node, 2]) < 0.8
    assert np.abs(out[level, 2]).max() < 1e-6
    where = np.full(len(sk), -1)
    where[node] = np.arange(len(node))
    both = level & (where[sk.parent[node]] >= 0) & level[where[sk.parent[node]]]
    assert both.sum() > 30
    turn = (out[both] * out[where[sk.parent[node[both]]]]).sum(axis=1)
    assert np.median(turn) < -0.9, "left and right in turn"


def test_spiral_twigs_are_the_default():
    sk, _ = grow(age=12)
    a, b = tmesh.twig_points(sk), tmesh.twig_points(sk, phyllotaxis="spiral")
    assert np.array_equal(a.forward, b.forward) and np.array_equal(a.rand, b.rand)
