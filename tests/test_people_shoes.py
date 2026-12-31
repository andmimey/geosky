"""Shoes: made to the foot of whoever wears them, bent where the toes bend, and no skin through them."""

import os

import numpy as np
import pytest

from geosky.people import hand_pose, model, shoes
from geosky.people.surface import Figure, Nearest, vertex_normals

needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body for people is not here: geosky people fetch")
MODELS = ("sneaker", "leather")


@pytest.fixture(scope="module")
def body():
    return model.Model()


def feet(body, seed, bend=0.0):
    """Both feet of one person, with the heel ``bend`` degrees up over flat toes, and the skin where the pose puts it."""
    identity = body.sample_identity(seed)
    turns = np.array(hand_pose.standing(body, identity), float)
    if bend:
        w = np.zeros((body.nj, 3))
        for side in ("left", "right"):
            w[body.J[side + "_foot"], 0], w[body.J[side + "_toe_base"], 0] = np.radians([bend, -bend])
        turns = np.einsum("jnm,jn->jm", np.asarray(body.orient, float), w)
    figure = Figure.from_model(body, identity, rotations=turns)
    segment = body.control[body.w_idx[:, 0]]
    joints = body.shape(identity)[1]
    return [shoes.Foot(figure.rest, figure.vertices, joints, segment, body.J, side) for side in ("left", "right")], figure


def outside(foot, params, skin):
    """How many vertices of the skin that stays lie outside the upper though below its edge."""
    part = shoes.make(foot, params)["upper"]
    around, up = 2 * shoes.AROUND, 2 * shoes.UP - 1
    face = part.v.reshape(around, -1, 3)[:, :up]
    n = vertex_normals(face.reshape(-1, 3), shoes._quads(around, up)).reshape(face.shape)
    half = up // 2
    n = n * np.sign(((face[:, half] - face[:, half].mean(0)) * n[:, half]).sum())
    far, at = Nearest(face.reshape(-1, 3))(skin, 1)
    at = at[:, 0]
    high = ((skin - face.reshape(-1, 3)[at]) * n.reshape(-1, 3)[at]).sum(1)
    return int(((high > -1.2 * shoes.MM) & (at % up < up - 2) & (far[:, 0] < 0.03)).sum())


@needs_body
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("seed, bend", [(1, 0.0), (2, 30.0)])
def test_no_skin_comes_through(body, name, seed, bend):
    params = shoes.ShoeParams(model=name)
    both, figure = feet(body, seed, bend)
    for foot in both:
        assert abs(np.degrees(foot.bend) - bend) < 3
        gone = shoes.hidden(foot, params)
        kept = figure.vertices[np.setdiff1d(foot.rows, gone)]
        assert len(gone) > 0.5 * len(foot.rows) and len(kept) > 100                         # the foot is inside, the ankle is not
        assert outside(foot, params, kept) == 0
    middle = kept.mean(0)
    assert outside(foot, params, middle + 1.5 * (kept - middle)) > 0                        # and the count does see skin that is


@needs_body
@pytest.mark.parametrize("name", MODELS)
def test_the_sole_is_as_thick_as_it_says(body, name):
    both, figure = feet(body, 3)
    for high in (None, 30.0):
        params = shoes.ShoeParams(model=name, sole_height=high)
        parts = shoes.make(both[0], params, posed=False)
        low = min(p.v[:, 2].min() for p in parts.values())
        assert abs(low + shoes.height(params)) < 0.5 * shoes.MM
    assert shoes.height(shoes.ShoeParams(sole_height=30.0)) == pytest.approx(0.030)


@needs_body
def test_left_and_right_are_a_pair(body):
    left, right = feet(body, 4)[0]
    a, b = (shoes.make(f, shoes.ShoeParams(), posed=False)["sole"].v for f in (left, right))
    assert abs(np.ptp(a, axis=0) - np.ptp(b, axis=0)).max() < 0.006                         # as alike as the two feet
    v = shoes.make(right, shoes.ShoeParams())["upper"].v
    assert v[:, 0].mean() < 0 < shoes.make(left, shoes.ShoeParams())["upper"].v[:, 0].mean()


@needs_body
@pytest.mark.parametrize("name", MODELS)
def test_pieces_are_sound(body, name):
    for part in shoes.make(feet(body, 5, 25.0)[0][1], shoes.ShoeParams(model=name)).values():
        assert np.isfinite(part.v).all() and part.quads.min() == 0 and part.quads.max() == len(part.v) - 1
        assert all(len(x) == len(part.v) and np.isfinite(x).all() for x in part.marks.values())


@needs_body
def test_only_the_nails_of_the_toes_go(body):
    from geosky.people import hands
    identity = body.sample_identity(1)
    figure = Figure.from_model(body, identity, rotations=hand_pose.standing(body, identity))
    made = hands.shapes({"verts": figure.vertices, "rest": figure.rest, "quads": body.quads, "segment": body.control[body.w_idx[:, 0]],
                         "rest_joints": body.shape(identity)[1], "joint_names": body.joint_names})
    left = shoes.without_toenails(made, body.joint_names)
    assert len(left["nail_quads"]) == len(made["nail_quads"]) // 2                           # ten of twenty
    assert made["nail_points"][np.unique(left["nail_quads"])][:, 2].min() > 0.3


def test_what_can_be_asked_for():
    assert shoes.chosen(None) is None and shoes.chosen(False) is None
    assert shoes.chosen(True).model == "sneaker" and shoes.chosen("leather").model == "leather"
    assert shoes.chosen({"model": "leather", "sole_height": 200}).sole_height == 60
    with pytest.raises(ValueError):
        shoes.chosen("clog")
    with pytest.raises(ValueError):
        shoes.chosen({"laces": 3})
    assert all(len(p["doc"]) > 15 for p in shoes.ShoeParams().describe())
