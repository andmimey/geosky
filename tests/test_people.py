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
            for name, value in traits.LOOKS[look].items():
                assert abs(got[name][1] - value) < 0.02, name
    average = {k: 1000 * x for k, (x, _) in traits.measure(body, None).items()}                 # millimeters
    for name, low, high in (("eye_height", 6, 12), ("eye_width", 20, 33), ("eye_distance", 56, 70), ("nose_width", 30, 46),
                            ("mouth_width", 42, 60), ("neck_width", 95, 135), ("shoulder_width", 340, 440), ("height", 1550, 1850)):
        assert low < average[name] < high, name
    assert np.array_equal(traits.design(body, "man", seed=5), traits.design(body, "man", seed=5))
    with pytest.raises(ValueError, match="no trait ear_size"):
        traits.design(body, {"ear_size": 1})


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
