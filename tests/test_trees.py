"""Checks on the parts that run without Blender: growth, pruning, meshing, the scene spec."""

import json

import numpy as np
import pytest

from geosky import shapes, spec
from geosky.trees import mesh as tmesh, phenology, preview, species, tree
from geosky.trees.mesh import MeshParams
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


def test_bends_round_the_corners_of_twigs():
    """More pieces between two nodes draw a branch as a curve through the same nodes, and one piece is the mesh there was."""
    sk, _ = grow("english_oak", age=14)
    even = {"trunk_sides": 6, "twig_sides": 6, "side_falloff": 0.0, "flare_lobes": 0}
    plain, curved = (tmesh.build_mesh(sk, MeshParams.from_dict({**even, **more})) for more in ({}, {"bends": 5}))
    assert np.isfinite(curved.verts).all() and curved.loops.max() < len(curved.verts)

    def ways(data):
        """The middle of every ring, and how far the wood turns at each of them, in degrees. The rest position runs along a branch."""
        rings = data.verts.reshape(-1, 6, 3).mean(axis=1)
        far, own = data.attributes["gs_rest"][::6, 2], data.attributes["gs_branch"][::6]
        on = (own[1:] == own[:-1]) & (far[1:] > far[:-1])
        step = np.diff(rings, axis=0)
        long = np.linalg.norm(step, axis=1)
        pair = on[1:] & on[:-1] & (long[1:] > 1e-3) & (long[:-1] > 1e-3)
        bend = np.degrees(np.arccos(np.clip((step[1:] * step[:-1]).sum(axis=1) / np.maximum(long[1:] * long[:-1], 1e-12), -1.0, 1.0)))
        return rings, bend[pair]

    (nodes, sharp), (rings, soft) = ways(plain), ways(curved)
    assert len(rings) > 4 * len(nodes)
    assert np.percentile(soft, 99) < 0.45 * np.percentile(sharp, 99), "no sharp corner is left"
    # every node still lies on its branch, so twigs and side branches keep their hold
    spread = np.array([np.linalg.norm(rings - n, axis=1).min() for n in nodes[::29]])
    assert spread.max() < 1e-6


def test_bare_twigs_are_not_drawn():
    """What ``shed`` takes is thin wood with few leaves for its length, whole twigs of it, and what is left passes the same test."""
    sk, _ = grow("english_oak", age=45)
    assert MeshParams().shed == 0.0
    gone = tmesh.bare_twigs(sk, 1.5, 0.012)
    assert 0 < gone.sum() < 0.8 * len(sk)
    inner = sk.parent >= 0
    assert gone[inner][gone[sk.parent[inner]]].all(), "all that grows from a shed twig goes with it"
    assert not gone[sk.order == 0].any() and sk.radius[gone].max() < 0.012, "trunk and thick branches stay"
    left = sk.part(~gone)
    assert np.allclose(left.pos, sk.pos[~gone]) and (left.parent < np.arange(len(left))).all()
    assert not tmesh.bare_twigs(left, 1.5, 0.012).any()

    def tips_per_meter(s):
        thin = (s.radius < 0.012) & (s.parent >= 0)
        return (s.tip == 1).sum() / np.linalg.norm(s.pos[thin] - s.pos[s.parent[thin]], axis=1).sum()

    assert tips_per_meter(left) > 1.15 * tips_per_meter(sk)
    tmesh.build_mesh(left, MeshParams())
    assert not tmesh.bare_twigs(grow("english_oak", age=3)[0], 6.0, 0.012)[0], "a sapling keeps its stem"


def test_short_shoots_stand_on_older_thin_wood():
    sk, _ = grow("english_oak", age=45)
    plain = tmesh.twig_points(sk, side_density=0.5)
    more = tmesh.twig_points(sk, side_density=0.5, short_shoots=0.8, short_shoot_wood=0.01)
    older = (sk.year - sk.birth) > sk.leaf_years
    assert not older[plain.node[plain.kind == 1]].any()
    added = more.node[more.kind == 1]
    added = added[older[added]]
    assert len(added) and sk.radius[added].max() < 0.01
    assert len(more) == len(plain) + len(added), "the other twigs stay"
    can = older & (sk.tip == 0) & (sk.parent >= 0)
    share = [np.isin(np.nonzero(can & (sk.radius >= a) & (sk.radius < b))[0], added).mean() for a, b in ((0.0, 0.004), (0.007, 0.01))]
    assert share[0] > 0.55 and share[1] < 0.6 * share[0], "fewer as the wood thickens"


def test_short_shoots_do_not_change_the_twigs_themselves():
    from geosky.trees.foliage import FoliageParams, _model_key

    keys = {_model_key(FoliageParams.from_dict(d), 1, "year") for d in ({}, {"short_shoots": 0.5}, {"short_shoot_wood": 0.02})}
    assert len(keys) == 1 and _model_key(FoliageParams.from_dict({"leaves": 9}), 1, "year") not in keys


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


def test_a_stand_with_a_dead_tree_can_be_drawn():
    living, _ = grow(age=6)
    planted = Tree(TreeParams(), seed=1, origin=(1.0, 0.0, 0.0)).skeleton()
    assert len(planted) == 1
    assert (preview.draw([living, planted], view="top", size=80) < 1.0).any()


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


def test_an_old_crown_can_renew_its_twigs():
    # it has its size at about 25 years; full_grown keeps old age out of it, which brings a renewal of its own
    small = {"max_height": 6, "reach": 1.6, "ground_clearance": 0.5, "clear_trunk": 1, "full_grown": 400}

    def leafy(renewal, years, from_age=0):
        stages = [{"from_age": from_age, "params": {"renewal": renewal}}]
        grown, _, shots = tree.grow({"species": "english_oak", "age": years[-1], "seed": 1, "params": small, "stages": stages}, snapshots=years)
        return grown, [int(((s.tip == 1) | (s.year == s.birth) & (s.tip != 2)).sum()) for s in shots.values()]

    old, bare = leafy(0.0, [12, 30, 70])
    _, full = leafy(0.7, [12, 30, 70])
    assert bare[2] < 0.5 * bare[1], "without it the crown thins out once its shoots are short"
    assert full[2] > 0.55 * full[1] and full[2] > 2 * bare[2], "with it far more of the crown stays"
    assert abs(full[0] - bare[0]) < 0.2 * bare[0], "a young tree changes little"
    late, _ = leafy(0.7, [12, 30, 70], from_age=70)
    assert np.array_equal(late.nodes.pos, old.nodes.pos), "nothing changes before it sets in"


@pytest.mark.parametrize("name", ["english_oak", "norway_spruce"])
def test_a_year_can_be_shown_part_way(name):
    _, year = phenology.grow_year(tree.resolve({"species": name})["params"], 10, 1)
    assert len(year.before) < len(year.at(0.4)) and np.isfinite(year.at(0.4).pos).all()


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


def write_box(path, lo, hi, floor=True):
    """An OBJ file of a box in quads, with +Z up."""
    corners = [(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])]
    faces = [(5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)] + [(1, 3, 4, 2)] * floor
    path.write_text("# a box\no box\n" + "".join("v %g %g %g\n" % c for c in corners) + "vn 0 0 1\n"
                    + "".join("f " + " ".join(f"{i}//1" for i in f) + "\n" for f in faces))
    return str(path)


def test_a_mesh_shape_measures_like_the_solid_it_describes(tmp_path):
    p = np.random.default_rng(0).uniform((-4, -4, -2), (6, 5, 6), (20000, 3))
    box = shapes.sdf({"type": "box", "center": [1, 0, 1.5], "size": [2, 4, 3], "rotation": 30})(p)
    file = write_box(tmp_path / "box.obj", (-1, -2, 0), (1, 2, 3))
    shape = {"type": "mesh", "file": file, "up": "z", "position": [1, 0], "rotation": 30}
    mesh = shapes.sdf(shape)(p)
    assert np.abs(mesh - box).max() < 0.05
    assert np.array_equal(shapes.inside(shape)(p), mesh < 0)
    lo, hi = shapes.bounds(shape)
    assert (p[box < 0] >= lo).all() and (p[box < 0] <= hi).all()


def test_a_mesh_shape_can_lack_a_floor_or_be_a_single_sheet(tmp_path):
    points = np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 2.8], [0.0, 0.0, 3.3], [1.5, 0.0, 1.0]])
    open_box = {"type": "mesh", "file": write_box(tmp_path / "open.obj", (-1, -2, 0), (1, 2, 3), floor=False), "up": "z"}
    assert shapes.inside(open_box)(points).tolist() == [True, True, False, False]
    sheet = tmp_path / "sheet.obj"       # one triangle on edge, in a file with +Y up and corners counted backward
    sheet.write_text("v 0 0 -5\nv 0 0 5\nv 0 8 0\nf -3 -2 -1\n")
    beside = np.array([[0.05, 0.0, 2.0], [0.3, 0.0, 2.0]])
    assert not shapes.inside({"type": "mesh", "file": str(sheet)})(beside).any()
    assert shapes.inside({"type": "mesh", "file": str(sheet), "thickness": 0.2})(beside).tolist() == [True, False]


def test_a_faulty_mesh_file_is_explained(tmp_path):
    with pytest.raises(ValueError, match="gone.obj not found"):
        shapes.sdf({"type": "mesh", "file": str(tmp_path / "gone.obj")})
    bad = tmp_path / "bad.obj"
    bad.write_text("v 0 0 0\nf 1 2 x\n")
    with pytest.raises(ValueError, match="line 2"):
        shapes.sdf({"type": "mesh", "file": str(bad)})
    bad.write_text("v 0 0 0\n")
    with pytest.raises(ValueError, match="no faces"):
        shapes.sdf({"type": "mesh", "file": str(bad)})


def test_a_tree_grows_around_a_building_from_a_file(tmp_path):
    house = {"type": "mesh", "file": write_box(tmp_path / "house.obj", (0, -8, 0), (4, 8, 9)), "up": "z", "position": [1.2, 0, 0]}

    def beside(**effect):
        env = Environment()
        env.add_obstacle(house, **effect)
        sk = tree.grow({"species": "generic", "age": 14, "seed": 2}, env=env)[0].skeleton()
        return sk, shapes.sdf(house)(sk.pos)

    sk, gap = beside()
    assert gap.min() > -0.1 and sk.pos[:, 0].max() < 1.4, "nothing grows into the house"
    _, away = beside(avoid=3.0)
    assert np.percentile(away, 10) > np.percentile(gap, 10) + 0.3
    sk, close = beside(cling=4.0, shade=False)
    assert np.median(close[sk.tip == 1]) < 0.3 and sk.metrics()["height_m"] > 3, "clinging shoots climb the wall"


@pytest.mark.parametrize("name", sorted(SPECIES))
def test_every_species_is_complete(name):
    from geosky.trees import bark_presets, foliage

    res = tree.resolve({"species": name})
    assert res["bark"]["preset"] in bark_presets.PRESETS
    _, leaves = foliage._resolve(res["foliage"])
    assert not leaves.notes
    # a tree that is never bare in its calendar must not have foliage that falls in autumn, nor the other way round
    assert leaves.evergreen == (phenology.calendar_for(res["params"]).turn is None)
    if name != "generic":
        assert "(" in species.get(name)["description"].split(".")[0], "the description opens with the botanical name"


@pytest.mark.parametrize("name, wide_for_its_height, bare_stem", [
    ("umbrella_thorn", (1.1, 2.0), (0.3, 0.7)), ("stone_pine", (0.5, 1.0), (0.3, 0.6)), ("coast_redwood", (0.1, 0.25), (0.0, 0.2))])
def test_new_species_keep_their_proportions(name, wide_for_its_height, bare_stem):
    sk, _ = grow(name, age=min(SPECIES[name]["age"], 40), seed=2)
    m = sk.metrics()
    assert wide_for_its_height[0] < m["crown_width_m"] / m["height_m"] < wide_for_its_height[1]
    assert bare_stem[0] <= m["first_branch_height_m"] / m["height_m"] < bare_stem[1]


def test_needles_set_at_once_stand_as_needles_set_one_by_one():
    from geosky.trees import leaf_parts as parts
    rng = np.random.default_rng(2)
    axes = np.concatenate([parts.unit(rng.normal(size=(500, 3))), [parts.X, -parts.X, parts.Y, parts.Z]])
    one_by_one = np.array([parts.square_to(parts.X, a) for a in axes])
    assert np.array_equal(parts.all_square_to(parts.X, axes), one_by_one)
    path = parts.Path(rng.normal(size=(7, 3)).cumsum(axis=0))
    f = np.linspace(-0.1, 1.1, 40)
    for together, single in zip(path.at(f), zip(*(path.at(v) for v in f))):
        assert np.array_equal(together, np.array(single))


def test_a_part_of_the_twigs():
    sk, _ = grow("silver_birch", 8, 1)
    points = tmesh.twig_points(sk, seed=1)
    keep = points.position[:, 2] > np.median(points.position[:, 2])
    part = points.part(keep)
    assert len(part) == keep.sum() < len(points)
    assert np.array_equal(part.forward, points.forward[keep]) and np.array_equal(part.node, points.node[keep])


def test_leaves_give_back_less_light_than_they_get():
    from geosky import leaf_optics
    for reflected, passed in (leaf_optics.LEAF, leaf_optics.YOUNG, leaf_optics.BLADE):
        most = (1.0 + leaf_optics.VARIATION) * np.array(reflected) + passed
        assert np.all(most < 0.5), "green leaves keep most of the visible light"
        assert np.all((1.0 - leaf_optics.VARIATION) * np.array(reflected) > leaf_optics.GLOSS), "the gloss is a part of what is reflected"
        assert reflected[1] > max(reflected[0], reflected[2]) and passed[1] > max(passed[0], passed[2])
    assert np.all(np.array(leaf_optics.YOUNG) > leaf_optics.LEAF), "a leaf that has just opened is paler than a grown one"


def test_natural_leaf_light_keeps_the_shape_of_every_twig():
    """Twig models take their random numbers from their parameters. How a leaf is lit must not change them."""
    from geosky.trees import foliage
    light = {"natural_leaf_light": True}
    plain, natural, pale = (foliage.FoliageParams.from_dict({k: v for k, v in {**foliage.PRESETS["beech"], **more}.items() if k != "description"}) for more in ({}, light, {**light, "pale_young_leaves": True}))
    assert not plain.natural_leaf_light and natural.natural_leaf_light and not natural.pale_young_leaves
    assert foliage._model_key(plain, 1, "summer") == foliage._model_key(natural, 1, "summer") == foliage._model_key(pale, 1, "summer")
    assert len({foliage._light_name(p) for p in (plain, natural, pale)}) == 3, "twigs of each kind are kept apart"


def test_leaves_can_dry_turn_together_and_stay_on():
    """Three options for a crown in autumn: none changes the twigs it does not speak of, and none is on by itself."""
    from geosky.trees import foliage

    def oak(**more):
        values = {**foliage.PRESETS["oak"], "autumn_progress": 0.9, **more}
        return foliage.FoliageParams.from_dict({k: v for k, v in values.items() if k != "description"})

    usual = oak()
    assert not usual.dry_leaf_light and not usual.turn_together and usual.fall_limit == 1.0
    kinds = [usual, oak(turn_together=True), oak(natural_leaf_light=True), oak(natural_leaf_light=True, dry_leaf_light=True), oak(fall_limit=0.4)]
    assert len({foliage._model_key(p, 1, "autumn") for p in kinds}) == 1
    assert len({foliage._light_name(p, "autumn") for p in kinds}) == len(kinds), "twigs of each kind are kept apart"
    assert foliage._light_name(oak(dry_leaf_light=True), "autumn") == "", "dry leaves are a part of natural leaf light"
    assert foliage._light_name(oak(fall_limit=0.4), "summer") == "", "leaves fall in autumn only"
    full, kept = (foliage.season_stage(p, "autumn") for p in (usual, oak(fall_limit=0.4)))
    assert kept.leaf_share > 0.9 > 0.5 > full.leaf_share, "the leaves stay on"
    assert kept.limp == full.limp, "and droop and dry all the same"
    assert foliage.season_stage(oak(fall_limit=0.95), "autumn").leaf_share == full.leaf_share, "a limit not yet reached does nothing"


def test_dry_leaves_let_little_light_through():
    from geosky import leaf_optics
    assert leaf_optics.DRY_VEIN < leaf_optics.DRY_THROUGH < 0.5 * leaf_optics.DRY_FRONT
    assert sum(leaf_optics.DRY_MOST) + leaf_optics.DRY_GLOSS < 1.0, "no leaf gives back more than it gets"
