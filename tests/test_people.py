"""The body: geosky's evaluator and the deformers for joints that fold.

Tests that need the body file are skipped until ``geosky people fetch`` has been run."""

import os

import numpy as np
import pytest

from geosky import native
from geosky.people import deform, model


def test_rodrigues_turns_a_quarter():
    R = model.rodrigues(np.array([[0, 0, np.pi / 2]]))[0]
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_twist_is_the_turn_about_the_axis():
    axis = np.array([[0.0, 0.0, 1.0]])
    assert np.isclose(model.twist_angle(np.array([[0.0, 0.0, 0.7]]), axis)[0], 0.7)
    assert np.isclose(model.twist_angle(np.array([[0.9, 0.0, 0.0]]), axis)[0], 0.0)


def _tube(rings=24, sides=16, radius=0.05, length=0.6):
    z = np.linspace(0, length, rings)
    a = np.arange(sides) * 2 * np.pi / sides
    v = np.stack([radius * np.cos(a)[None].repeat(rings, 0), radius * np.sin(a)[None].repeat(rings, 0),
                  z[:, None].repeat(sides, 1)], axis=2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(rings - 1), np.arange(sides), indexing="ij")
    q = np.stack([i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j], axis=2)
    return v, q.reshape(-1, 4)


def test_volume_of_a_tube():
    v, q = _tube()
    polygon = 0.5 * 16 * 0.05 ** 2 * np.sin(2 * np.pi / 16)
    assert np.isclose(deform.volume(v, q, np.arange(len(q))), polygon * 0.6, rtol=1e-6)


def test_smoothing_keeps_what_it_is_told_to():
    v, q = _tube()
    table = deform.neighbors(q, len(v))
    only = np.arange(40, 80)
    s = deform.smooth(v + 0.01 * np.sin(np.arange(len(v)))[:, None], table, 5, only)
    keep = np.setdiff1d(np.arange(len(v)), only)
    assert np.array_equal(s[keep], (v + 0.01 * np.sin(np.arange(len(v)))[:, None])[keep])


needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="geosky people fetch has not been run")


@pytest.fixture(scope="module")
def body():
    return model.Model()


@needs_body
def test_rest_pose_stands_on_the_ground_and_faces_south(body):
    v, joints = body()
    assert abs(v[:, 2].min()) < 0.002 and 1.6 < v[:, 2].max() < 1.8
    assert v[body.group("nose_region")][:, 1].mean() < v[body.group("ears")][:, 1].mean()
    assert joints.shape == (64, 3)


@needs_body
def test_same_person_is_kept_between_poses(body):
    identity = body.sample_identity(seed=4)
    rot = np.zeros((body.nj, 3))
    rot[body.J["right_knee"], 1] = 1.0
    a = body(identity, None, rot)[0]
    body(identity)                                   # another pose in between
    assert np.array_equal(a, body(identity, None, rot)[0])
    assert not np.allclose(a, body(None, None, rot)[0])


@needs_body
def test_a_straight_body_is_left_alone(body):
    d = deform.Deformer(body)
    assert np.abs(d()[0] - body()[0]).max() < 2e-5


@needs_body
@pytest.mark.parametrize("hinge, axis", [("right_knee", 1), ("left_knee", 1), ("right_elbow", 1), ("left_elbow", 0)])
def test_a_folded_limb_does_not_pass_through_itself(body, hinge, axis):
    d = deform.Deformer(body)
    rot = np.zeros((body.nj, 3))
    rot[body.J[hinge], axis] = np.radians(140)
    plain = d.measure(*body(None, None, rot), hinge)
    ours = d.measure(*d(rot), hinge)
    assert plain["inside_other"] > 100               # GNM's skinning alone does
    assert ours["inside_other"] < 0.4 * plain["inside_other"]
    assert plain["deepest_mm"] > 15 and ours["deepest_mm"] < 4
    assert ours["volume_share"] > 0.94


@needs_body
def test_a_body_far_from_the_origin_folds_the_same(body):
    d = deform.Deformer(body)
    rot = np.zeros((body.nj, 3))
    rot[body.J["right_knee"], 1] = np.radians(150)
    here = d(rot)[0]
    there = d(rot, translation=[100.0, 100.0, 100.0])[0] - np.float32(100.0)
    assert np.abs(here - there).max() < 0.001


needs_levels = pytest.mark.skipif(not os.path.exists(os.path.splitext(model.model_path())[0] + "_levels.npz"),
                                  reason="geosky people fetch has not been run")


@needs_body
@needs_levels
def test_every_level_is_the_same_person_in_the_same_pose(body):
    from geosky.people import lod
    rng = np.random.default_rng(156)
    identity = rng.normal(0, .65, body.identity_dim).astype(np.float32)
    pose = rng.normal(0, .18, (body.nj, 3))
    for side in ("left", "right"):
        pose[body.J[side + "_knee"], 1] = 2.0
        pose[body.J[side + "_elbow"], 1] = 2.0 if side == "right" else -2.0
    shift = np.array([1.2, -0.1, 2.3])
    full, joints = body(identity, None, pose, shift)
    previous = np.arange(len(full))
    for level, (size, limit) in enumerate(((37105, 1e-5), (12000, 0.015), (4000, 0.03), (1200, 0.09), (400, 0.09))):
        m = lod.LodModel(level=level)
        index = m.vertex_indices
        assert len(np.unique(index)) == size and np.isin(index, previous).all()      # each level is cut from the one above
        assert np.array_equal(np.unique(m.triangles), np.arange(size))
        assert np.allclose(m.w_val.sum(1), 1, atol=1e-6)
        previous = index
        v, world = m(identity, None, pose, shift)
        assert np.allclose(world, joints, atol=1e-5)                                 # the same skeleton at every level
        error = np.linalg.norm(v - full[index], axis=1)
        for side in ("left", "right"):
            hand = body.group(side + "_hand")[index]
            foot = (body.group(side) & (body.template[:, 2] < 0.11))[index]
            assert hand.any() and foot.any()
            assert error[hand].max() < limit and error[foot].max() < limit
        crowd = m.batch([identity, -identity], [pose, -pose], [shift, -shift])
        assert np.allclose(crowd[1], m(-identity, None, -pose, -shift)[0], atol=1e-5)


@needs_body
@pytest.mark.skipif(native.core is None, reason="the compiled core has not been built")
def test_compiled_core_gives_the_same_body():
    """Skinning, smoothing and the joint fix, compiled and in NumPy, to the last bit."""
    m = model.Model()
    core = native.core
    try:
        for seed in range(2):
            ident = m.sample_identity(seed=seed, spread=0.8)
            pose = np.random.default_rng(seed).normal(0, 0.2, (m.nj, 3))
            pose[m.J["right_knee"], 0], pose[m.J["left_elbow"], 0] = 2.4, 2.0
            fix = deform.Deformer(m, ident)
            native.core = core
            fast, fixed_fast = m(ident, None, pose)[0], fix(pose)[0]
            native.core = None
            slow, fixed_slow = m(ident, None, pose)[0], fix(pose)[0]
            assert np.array_equal(fast, slow)
            assert np.array_equal(fixed_fast, fixed_slow)
    finally:
        native.core = core


@needs_levels
@pytest.mark.parametrize("level", [1, 2])
def test_fine_levels_have_no_dents(body, level):
    """A triangle that stands on edge to the surface it replaces shows as a dent. There were sixty on a standing person."""
    from geosky.people import lod
    level = lod.LodModel(level=level)
    full = body()[0].astype(float)
    everything = lod._triangles(body.quads)
    corners = level.vertex_indices[level.triangles]
    a, b, c = full[corners].transpose(1, 0, 2)
    facing = lod._facing(np.cross(b - a, c - a), lod._outward(full[None], everything)[0][corners])
    assert (facing < 0.5).sum() < 10


@needs_body
def test_a_person_has_the_traits_asked_for(body):
    from geosky.people import traits
    for look in traits.LOOKS:
        for seed in (0, 3):
            got = traits.measure(body, traits.design(body, look, seed=seed))
            for name, value in traits.settled(traits.LOOKS[look], seed).items():
                assert abs(got[name][1] - value) < 0.02, name
    average = {k: 1000 * x for k, (x, _) in traits.measure(body, None).items()}                 # millimeters
    for name, low, high in (("eye_height", 6, 12), ("eye_width", 20, 33), ("eye_distance", 56, 70), ("nose_width", 30, 46),
                            ("mouth_width", 42, 60), ("neck_width", 95, 135), ("shoulder_width", 340, 440), ("height", 1550, 1850)):
        assert low < average[name] < high, name
    assert np.array_equal(traits.design(body, "man", seed=5), traits.design(body, "man", seed=5))
    with pytest.raises(ValueError, match="no trait ear_size"):
        traits.design(body, {"ear_size": 1})


FINE = ("eye_spacing", "eye_tilt", "lid_hood", "brow_height", "brow_tilt", "cheekbone_height", "cheekbone_depth", "cheek_hollow", "jaw_corner",
        "nose_bridge_height", "nose_bridge_width", "nose_bend", "nose_lean", "nose_tip_height", "upper_lip", "lower_lip", "lip_depth",
        "philtrum_length", "mouth_tilt", "midface_length", "forehead_height", "ear_stand_off")


@needs_body
def test_finer_traits_of_a_face_can_be_asked_for_together(body):
    from geosky.people import traits
    held = {"cheek_width": 0.0, "jaw_width": 0.0, "belly_depth": 0.0}
    for name in FINE:
        for value in (-2.0, 2.0):
            person = traits.design(body, {**held, name: value}, variety=0.0)
            assert abs(traits.measure(body, person)[name][1] - value) < 0.02, name
            assert np.linalg.norm(person) < 8, name                                       # still an ordinary person: no wild numbers
    rng = np.random.default_rng(0)
    wanted = {name: float(x) for name, x in zip(FINE, rng.uniform(-1.5, 1.5, len(FINE)))}
    got = traits.measure(body, traits.design(body, wanted, seed=1))
    assert max(abs(got[name][1] - x) for name, x in wanted.items()) < 0.02


@needs_body
def test_finer_traits_are_what_their_names_say(body):
    """Measured in another way than ``landmarks`` does it, on the skin seen from the front."""
    from geosky.people import traits
    group = lambda name: body.group(name) > 0
    held = {"cheek_width": 0.0, "jaw_width": 0.0, "belly_depth": 0.0}
    both = lambda name: [body.shape(traits.design(body, {**held, name: x}, variety=0.0))[0] for x in (-2.0, 2.0)]
    middle = lambda v, name, axis: np.array([a[group(name), axis].mean() for a in v])

    v = both("eye_spacing")
    apart = [a[group("pupils") & group("left_eye"), 0].mean() - a[group("pupils") & group("right_eye"), 0].mean() for a in v]
    assert apart[1] - apart[0] > 0.004
    v = both("lid_hood")
    high = [group("left_orbital_region") & (body.template[:, 2] > body.template[group("pupils"), 2].mean() + 0.006)] * 2
    forward = [a[group("pupils"), 1].mean() - a[h, 1].mean() for a, h in zip(v, high)]
    assert forward[1] - forward[0] > 0.002
    v = both("brow_height")
    assert np.diff(middle(v, "left_brow_region", 2) - middle(v, "pupils", 2))[0] > 0.002
    for lip in ("upper", "lower"):
        v = both(lip + "_lip")
        assert np.diff([np.ptp(a[group(lip + "_lip") & (np.abs(a[:, 0]) < 0.01), 2]) for a in v])[0] > 0.003, lip
    v = both("ear_stand_off")
    assert np.diff([np.ptp(a[group("ears"), 0]) for a in v])[0] > 0.008
    v = both("nose_lean")
    tip = np.flatnonzero(group("nose_region"))[body.template[group("nose_region"), 1].argmin()]
    assert np.diff([a[tip, 0] - a[group("chin_region"), 0].mean() for a in v])[0] > 0.0008


@pytest.fixture(scope="module", params=[0, 11])
def standing(body, request):
    """The average person and a random one, with the arms down: who they are, the arrays for the skin, and the hands and feet."""
    from geosky.people import hand_pose, hands
    from geosky.people.surface import Figure
    identity = body.sample_identity(request.param) if request.param else None
    figure = Figure.from_model(body, identity, None, hand_pose.standing(body, identity))
    # what ``person.arrays`` gives; person.py itself needs Blender
    data = {"verts": figure.vertices, "rest": figure.rest, "quads": body.quads, "segment": body.control[body.w_idx[:, 0]],
            "rest_joints": body.shape(identity)[1], "joint_names": body.joint_names}
    return identity, figure, data, hands.shapes(data)


@needs_body
def test_arms_that_hang_turn_the_palms_to_the_thighs(body, standing):
    from geosky.people import hand_pose
    joints = body(standing[0], None, hand_pose.standing(body, standing[0]))[1]
    for side, inward in (("left", -1), ("right", 1)):
        along, palm, thumb = hand_pose.frame(joints, body.J, side)
        assert along[2] < -0.8 and palm[0] * inward > 0.9 and thumb[1] < -0.8                    # down, to the thigh, forward


@needs_body
def test_arms_that_hang_do_not_touch_the_hips(body, standing):
    from geosky.people import hand_pose
    assert hand_pose._room(body, standing[1].vertices) > 0.006
    through = hand_pose._hang(body, standing[0], 1.0, 60.0, 12.0, (0.0, 0.0))
    assert hand_pose._room(body, body(standing[0], None, through)[0]) < 0


def _raised(body, degrees):
    """Both arms turned up (or down, below 0) from the model's own pose, in the plane of the chest."""
    turns = np.zeros((body.nj, 3))
    for side, s in (("left", -1), ("right", 1)):
        turns[body.J[side + "_arm"]] = [0, s * np.radians(degrees), 0]
    return np.einsum("jnm,jn->jm", body.orient, turns)


@needs_body
def test_shoulders_come_down_with_the_arms(body):
    d = deform.Deformer(body)
    joint = body.template_joints[body.J["left_arm"]]
    shoulder = np.linalg.norm((body.template - joint)[:, :2], axis=1) < 0.02
    top = lambda v: v[shoulder & (body.template[:, 2] > joint[2])][:, 2].max()
    hanging = _raised(body, -44)
    assert abs(top(body(None, None, hanging)[0]) - top(body.template)) < 0.004                # GNM's stays where it was
    assert 0.010 < top(body.template) - top(d(hanging)[0]) < 0.050
    assert top(d(_raised(body, 100))[0]) > top(body.template) + 0.01
    for degrees in (-44, 45, 100):                                                      # the arm still points where it was told to
        plain, ours = body(None, None, _raised(body, degrees))[1], d(_raised(body, degrees))[1]
        bone = lambda joints: joints[body.J["left_elbow"]] - joints[body.J["left_arm"]]
        assert np.abs(bone(plain) - bone(ours)).max() < 1e-4


@needs_body
def test_a_thigh_does_not_go_through_the_belly(body):
    d = deform.Deformer(body)
    turns = np.zeros((body.nj, 3))
    for side in ("left", "right"):
        turns[body.J[side + "_leg"]] = [-np.radians(90), 0, 0]
    turns = np.einsum("jnm,jn->jm", body.orient, turns)
    plain, ours = d.measure(*body(None, None, turns), "left_hip"), d.measure(*d(turns), "left_hip")
    assert plain["inside_other"] > 30 and ours["inside_other"] < 0.5 * plain["inside_other"]


@needs_body
@needs_levels
def test_shoulders_are_the_same_at_every_level(body):
    from geosky.people import lod
    ours = deform.Deformer(body, mush=0, contact=False)
    poses = [_raised(body, -44), _raised(body, 100)]
    for level, limit in enumerate((1e-5, 0.005, 0.005)):
        m = lod.LodModel(level=level, carriers=True)
        for pose in poses:
            v, joints = m(None, None, pose)
            full, wanted = ours(pose)
            assert np.linalg.norm(v - full[m.vertex_indices], axis=1).max() < limit
            assert np.allclose(joints, wanted, atol=1e-5)
        crowd = m.batch([np.zeros(body.identity_dim)] * 2, poses, np.zeros((2, 3)))
        assert np.allclose(crowd[1], m(None, None, poses[1])[0], atol=1e-5)


@needs_body
@pytest.mark.parametrize("seed", [0, 7, 11])
@pytest.mark.parametrize("weight", ["left", "right"])
def test_weight_on_one_leg_leaves_both_feet_flat(body, seed, weight):
    from geosky.people import hand_pose
    identity = body.sample_identity(seed) if seed else None
    turns = hand_pose.standing(body, identity, weight=weight)
    v, joints = deform.Deformer(body, identity)(turns)
    segment, rest = body.control[body.w_idx[:, 0]], body(identity)[0]
    for side in ("left", "right"):
        foot = np.isin(segment, [body.J[side + "_foot"], body.J[side + "_toe_base"]])
        y = rest[foot, 1]
        for end in (y > np.quantile(y, 0.85), y < np.quantile(y, 0.15)):                          # heel, toes
            assert v[foot][end, 2].min() - v[:, 2].min() < 0.005
    other = {"left": "right", "right": "left"}[weight]
    assert joints[body.J[weight + "_leg"], 2] > joints[body.J[other + "_leg"], 2] + 0.008          # the hip over the standing leg is up
    wide = lambda j: abs(j[body.J["left_foot"], 0] - j[body.J["right_foot"], 0])
    assert wide(joints) < 0.85 * wide(body(identity)[1])
    assert hand_pose._legs_touch(body, v) < 0.004 and hand_pose._room(body, v) > 0.004
    with pytest.raises(ValueError, match="weight"):
        hand_pose.standing(body, weight="both")


@needs_body
@pytest.mark.parametrize("seed", [0, 3, 7])
def test_a_thumb_lies_beside_the_fingers_and_not_in_them(body, seed):
    from geosky.people import hand_pose
    identity = body.sample_identity(seed) if seed else None
    v = body(identity, None, hand_pose.relaxed(body, identity))[0]
    for side in ("left", "right"):
        assert 0.001 < hand_pose._thumb_room(body, v, side) < 0.008


@needs_body
def test_the_suit_ends_at_neck_arm_and_ankle(body, standing):
    from geosky.people import suit
    data = standing[2]
    cut = suit.Cut(data)
    covered = cut(data["rest"], cut.arm_share) > 0
    at = lambda *names: np.isin(data["segment"], [body.J[n] for n in names])
    assert not covered[body.group("ears") | body.group("nose_region")].any() and not covered[at("head")].any()
    for side in ("left", "right"):
        assert not covered[at(*[n for n in body.J if n.startswith(side + "_hand")])].any() and not covered[at(side + "_toe_base")].any()
        assert covered[at(side + "_leg")].all()
        assert 0.3 < covered[at(side + "_arm")].mean() < 0.95                                     # short sleeves
    assert covered[at("hips", "spine_1", "spine_2")].all()


@needs_body
def test_a_turned_hand_does_not_pinch_the_wrist(body):
    from geosky.people import hand_pose
    segment, elbow, hand = body.control[body.w_idx[:, 0]], body.J["left_elbow"], body.J["left_hand"]
    def slices(turn):
        """The area of slices from the middle of the forearm to the hand."""
        v, joints = body(None, None, hand_pose.relaxed(body, None, 1.0, (turn, turn)))
        axis = joints[hand] - joints[elbow]
        length = np.linalg.norm(axis)
        t, out = (v - joints[elbow]) @ axis / length ** 2, []
        for at in np.arange(0.4, 1.1, 0.1):
            p = v[np.isin(segment, [elbow, hand]) & (abs(t - at) < 0.05)]
            p = p - p.mean(0)
            p = p - np.outer(p @ axis, axis) / length ** 2
            out.append(np.sqrt(np.prod(np.linalg.eigvalsh(p.T @ p / len(p))[1:])))
        return np.array(out)
    assert (slices(70.0) > 0.92 * slices(0.0)).all()


@needs_body
def test_a_hand_closes_toward_its_palm(body):
    from geosky.people import hand_pose
    def reach(amount):
        """How far the tip of the middle finger is from the wrist, and how far out of the palm."""
        joints = body(None, None, hand_pose.relaxed(body, None, amount))[1]
        palm = hand_pose.frame(joints, body.J, "right")[1]
        tip = joints[body.J["right_hand_middle_4"]]
        return np.linalg.norm(tip - joints[body.J["right_hand"]]), (tip - joints[body.J["right_hand_middle_1"]]) @ palm
    flat, relaxed, half, more = (reach(a) for a in (0.0, 1.0, 1.6, 2.2))
    assert flat[0] > relaxed[0] > half[0] > more[0]
    assert flat[1] < relaxed[1] < half[1]


@needs_body
def test_there_are_twenty_nails_and_each_lies_on_its_own_digit(body, standing):
    from geosky.people.surface import vertex_normals
    _, figure, data, made = standing
    joints = [joint for joint, _ in made["nail_joints"]]
    assert len(joints) == 20 and len(set(joints)) == 12                                          # ten fingers; the toes share a bone
    normals, start = vertex_normals(figure.vertices, figure.quads), 0
    for joint, count in made["nail_joints"]:
        plate = made["nail_points"][start:start + count // 2]                                    # its upper side
        start += count
        mine = np.flatnonzero(data["segment"] == body.J[joint])
        near = mine[np.linalg.norm(figure.vertices[mine][None] - plate[:, None], axis=2).argmin(1)]
        above = ((plate - figure.vertices[near]) * normals[near]).sum(1)
        assert 0.004 < np.ptp(plate @ np.linalg.svd(plate - plate.mean(0), full_matrices=False)[2][1]) < 0.018, joint
        assert abs(above).max() < 0.006, joint
    assert start == len(made["nail_points"]) and made["nail_quads"].max() < start


@needs_body
def test_nails_are_turned_outward_and_long_when_asked(body, standing):
    from geosky.people import hands
    _, _, data, made = standing
    p, q = made["nail_points"], made["nail_quads"]
    volume = np.einsum("ij,ij->i", p[q[:, 0]], np.cross(p[q[:, 1]], p[q[:, 2]]) + np.cross(p[q[:, 2]], p[q[:, 3]])).sum() / 6
    assert volume > 0
    longer = hands.shapes(data, hands.HandParams(nail_length=0.005))["nail_points"]
    fingers = np.concatenate([np.full(n, "hand" in joint) for joint, n in made["nail_joints"]])
    moved = np.linalg.norm(longer - p, axis=1)
    assert 0.003 < moved[fingers].max() < 0.012 and moved[~fingers].max() == 0


@needs_body
def test_a_finger_counts_its_joints(body, standing):
    _, figure, data, made = standing
    t = made["place"][:, 0]
    for finger in ("index", "middle", "ring", "pinky"):
        for k in (1, 2, 3):
            on = data["segment"] == body.J[f"left_hand_{finger}_{k}"]
            assert abs(np.median(t[on]) - k - 0.5) < 0.35, (finger, k)
    hands_and_feet = np.isfinite(made["blood"])
    assert (made["part"][~hands_and_feet] == 0).all() and all(np.isfinite(made[k]).all() for k in ("place", "nail", "part"))
    assert not hands_and_feet[body.group("hockey_mask") > 0].any()


@needs_body
def test_folding_the_ears_moves_only_the_ears(body, standing):
    from geosky.people import ears
    from geosky.people.surface import Figure
    figure = standing[1]
    moved = np.linalg.norm(ears.fold(figure).vertices - figure.vertices, axis=1)
    assert 0.002 < moved.max() < 0.008
    far = moved > 0.0005
    assert (body.group("ears") > 0)[far].mean() > 0.9
    turned = np.zeros((64, 3))
    turned[body.J["head"]] = [0.0, 0.3, 0.5]
    other = Figure.from_model(body, standing[0], None, turned)
    assert np.allclose(np.linalg.norm(ears.fold(other).vertices - other.vertices, axis=1), moved, atol=1e-5)    # they turn with the head


def test_settings_of_hands_explain_themselves():
    from geosky.people.hands import HandParams
    assert all(len(p["doc"]) > 15 for p in HandParams().describe())
    with pytest.raises(ValueError):
        HandParams.from_dict({"rings": 3})


@needs_body
def test_the_unrolled_skin_is_shipped_for_our_body(body, tmp_path):
    from geosky.people import skin_flat
    inside = lambda *names: np.any([body.group(n) > 0 for n in names], axis=0)[body.quads].all(1)
    other = inside("teeth", "gums") | inside("tongue") | inside("eye_interiors") | inside("eye_exteriors")
    data = {"quads": body.quads, "uvs": body.data["uvs"], "tiles": np.where(other, 0, skin_flat.SKIN_TILE)}
    corner, uv = skin_flat.load(data, str(tmp_path))                   # would be computed, and fail for want of a shape, if it were not there
    assert not list(tmp_path.iterdir()) and corner.shape == (int((~other).sum()), 4)
    p, q = body.template[body.quads[~other]].astype(float), uv[corner].astype(float)
    area = lambda x: 0.5 * np.linalg.norm(np.cross(np.pad(x[:, 2] - x[:, 0], ((0, 0), (0, 3 - x.shape[2]))), np.pad(x[:, 3] - x[:, 1], ((0, 0), (0, 3 - x.shape[2])))), axis=1)
    face = (body.group("hockey_mask") > 0)[body.quads[~other]].all(1)
    size = np.sqrt(area(q)[face].sum() / area(p)[face].sum())          # true scale: a pore on paper is a pore on the face
    assert 0.9 < size < 1.1


def test_the_patch_of_relief_repeats_without_a_seam():
    from geosky.people import skin_tile
    a, b = skin_tile.tile(size=512, seed=1)
    assert a.shape == b.shape == (512, 512, 4) and np.isfinite(a).all() and np.isfinite(b).all()
    for x in (a.sum(-1), b[..., 0]):
        for axis in (0, 1):
            step = np.abs(np.diff(x, axis=axis)).mean()
            seam = np.abs(np.take(x, 0, axis) - np.take(x, -1, axis)).mean()
            assert seam < 1.6 * step


@needs_body
def test_who_stands_holds_the_chin_a_little_lower(body):
    from geosky.people import hand_pose
    from geosky.people.surface import Figure

    def slope(nod):
        """Of the line from the ears to the nose, in degrees; up is positive."""
        figure = Figure.from_model(body, None, rotations=hand_pose.standing(body, nod=nod))
        way = figure.vertices[figure["nose_region"]].mean(0) - figure.vertices[figure["ears"]].mean(0)
        return np.degrees(np.arctan2(way[2], -way[1]))
    assert slope(0.0) - slope(hand_pose.NOD) == pytest.approx(5.0, abs=0.3)


@needs_body
def test_the_hip_does_not_step_out_like_a_shelf(body):
    from geosky.people import traits
    published = model.Model(flank=False)
    head = body.group("head") > 0
    curvy = {**traits.LOOKS["woman"], "waist_width": -1.3, "hip_width": 0.4, "chest_depth": 0.2}                # where the shelf showed most
    del curvy["arm_depth"]
    for seed in (3, 4):
        who = traits.design(body, curvy, seed=seed)
        before, after = published.shape(who)[0], body.shape(who)[0]
        sharpest = lambda v: max(-body._flank.outline(np.asarray(v, float), s)[3].min() for s in (1, -1))
        assert sharpest(before) > 7 and sharpest(after) < 6.5
        assert np.array_equal(before[head], after[head])                         # nothing above the collar moves
        assert np.abs(after - before).max() < 0.022                                # with ``proportions``
    assert np.array_equal(body.shape(None)[0], body.template)


@needs_body
def test_the_average_body_is_put_right_below_the_collar_only(body):
    published = model.Model(flank=False)
    moved = np.linalg.norm(body.template - published.template, axis=1)
    assert 0.010 < moved.max() < 0.020
    names = np.array(body.joint_names)[np.asarray(body.control)[body.w_idx[:, 0]]]
    for part in ("head", "neck", "spine_3", "right_hand", "left_foot"):
        assert moved[names == part].max(initial=0) < 0.0015, part
    assert moved[body.group("head") > 0].max() == 0
    shin = names == "left_knee"
    knee, ankle = (body.template_joints[body.J[n]] for n in ("left_knee", "left_foot"))
    full = body.template[shin][np.argmax(moved[shin])]
    assert 0.15 < (knee[2] - full[2]) / (knee[2] - ankle[2]) < 0.45 and full[1] > knee[1]        # a third down, behind


@needs_body
def test_an_arm_narrows_to_the_elbow(body):
    names = np.array(body.joint_names)[np.asarray(body.control)[body.w_idx[:, 0]]]
    for side in ("left", "right"):
        shoulder, elbow = (body.template_joints[body.J[side + n]].astype(float) for n in ("_arm", "_elbow"))
        length = np.linalg.norm(elbow - shoulder)
        bone = (elbow - shoulder) / length
        across = np.cross(bone, [0.0, 1.0, 0.0])
        arm = np.isin(names, (side + "_arm", side + "_elbow")) & (body.group("skin_exterior") > 0)

        def width(v, share):
            r = v[arm].astype(float) - shoulder
            return np.ptp((r @ across)[np.abs(r @ bone / length - share) < 0.03])

        assert width(body.published, 1.0) > 0.93 * width(body.published, 0.5)
        assert width(body.template, 1.0) < 0.90 * width(body.template, 0.5)
        assert np.linalg.norm(body.template[arm] - body.published[arm], axis=1).max() < 0.008


@needs_body
def test_the_default_looks_have_their_own_girths(body):
    from geosky.people import tape, traits
    woman, man = (tape.measure(body, traits.design(body, look, seed=3)) for look in ("woman", "man"))
    assert 900 < woman["chest_girth"] < 940
    assert 285 < man["upper_arm_girth"] < 290


@needs_body
def test_far_figures_have_the_same_average(body):
    from geosky.people.lod import LodModel
    far = LodModel(level=0)
    assert np.allclose(far.template, body.template)


@needs_body
def test_a_design_is_the_same_person_on_the_published_body(body):
    from geosky.people import traits
    for look in ("woman", "man"):
        assert np.array_equal(traits.design(body, look, seed=3), traits.design(model.Model(flank=False), look, seed=3))


@needs_body
def test_the_relief_of_an_arm_goes_when_it_is_raised(body):
    from geosky.people import hand_pose
    from geosky.people.deform import Deformer
    from geosky.people.relief import hanging
    rest = body.template_joints[body.J["left_elbow"]] - body.template_joints[body.J["left_arm"]]
    rest = rest[2] / np.linalg.norm(rest)
    assert hanging(-1.0, rest) == 1 and hanging(rest, rest) == 0 and hanging(0.8, rest) == 0
    turns = hand_pose.standing(body)
    moved = np.linalg.norm(Deformer(body)(turns)[0] - Deformer(body, relief=False)(turns)[0], axis=1)
    assert 0.002 < moved.max() < 0.006 and moved[body.group("hockey_mask") > 0].max() == 0


@needs_body
def test_who_stands_has_ear_shoulder_and_hip_above_each_other(body):
    from geosky.people import hand_pose, traits
    from geosky.people.deform import Deformer
    for look in ("woman", "man"):
        who = traits.design(body, look, seed=3)
        v, j = Deformer(body, who)(hand_pose.standing(body, who, weight="right"))
        before = lambda name: -(j[body.J["left_" + name], 1] + j[body.J["right_" + name], 1]) / 2
        assert abs(before("arm") - before("leg")) < 0.025
        assert 0.015 < -v[body.group("ears") > 0, 1].mean() - before("arm") < 0.050
