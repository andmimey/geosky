"""Bones, lids, lips and nose put on over the body model. No Blender needed."""

import os

import numpy as np
import pytest

from geosky.people import age, expression, eyes, hand_pose, model, sculpt, surface, traits
from geosky.people.sculpt import LEAN, SculptParams

needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body model is not here: geosky.people.fetch()")
NAMES = [k for k in SculptParams().to_dict() if k != "lean"]


@pytest.fixture(scope="module")
def some():
    if not os.path.exists(model.model_path()):
        pytest.skip("no body model")
    m = model.Model()
    return m, {look: surface.Figure.from_model(m, traits.design(m, look, seed=seed)) for look, seed in (("woman", 3), ("man", 5))}


def bends(figure, rows):
    """Cosines between the normals of the two triangles of each quad, the smallest first: below 0 a face is folded over."""
    a, b, c, d = figure.rest[figure.quads[rows]].transpose(1, 0, 2)
    n, k = (surface.unit(np.cross(p - a, q - a)) for p, q in ((b, c), (c, d)))
    return (n * k).sum(1), n


def test_lean_is_shared_out():
    k = sculpt.amounts(SculptParams(lean=0.5, jaw_line=0.2))
    assert k["jaw_line"] == pytest.approx(0.7) and k["cheek_fat"] == pytest.approx(-0.4) and k["lid_hood"] == 0
    assert set(LEAN) <= set(NAMES)


def test_lips_differ_between_people_and_follow_the_skin():
    tones = [sculpt.lip_tone(0.2, s) for s in range(30)]
    men = [sculpt.lip_tone(0.2, s, "man") for s in range(30)]
    assert np.mean(men) < np.mean(tones) - 0.15 and max(men) < 0.85 and 0.7 < np.mean(tones) < 0.9 and np.std(men) > 0.03
    assert np.std(tones) > 0.05 and min(tones) >= 0.35
    assert np.mean([sculpt.lip_tone(0.9, s) for s in range(30)]) > np.mean(tones) + 0.1


@needs_body
def test_nothing_asked_for_changes_nothing(some):
    m, people = some
    assert sculpt.shape(m, people["man"], None) is people["man"]
    assert sculpt.eyes(None) == {}


@needs_body
@pytest.mark.parametrize("name", NAMES)
def test_every_number_moves_only_a_few_soft_millimeters(some, name):
    m, people = some
    for figure in people.values():
        moved = sculpt.shape(m, figure, {name: 1.0})
        by = 1000 * np.linalg.norm(moved.rest - figure.rest, axis=1)
        assert 0.5 < by.max() < 6.5, by.max()
        assert not by[figure["ears"]].any() and by[figure["left_hand"]].max() < 0.01
    if name != "nose_lean":                                              # both sides alike, on the even average head
        plain = surface.Figure.from_model(m)
        by, x = np.linalg.norm(sculpt.shape(m, plain, {name: 1.0}).rest - plain.rest, axis=1), plain.rest[:, 0]
        assert by[x > 0.0005].sum() == pytest.approx(by[x < -0.0005].sum(), rel=0.1)


@needs_body
def test_a_hollow_is_a_hollow_and_a_ridge_a_ridge(some):
    m, people = some
    for figure in people.values():
        n = surface.vertex_normals(figure.rest, figure.quads)
        for name, place, least in (("cheek_hollow", "below_cheekbone", -2.0), ("jaw_line", "jaw", 0.8), ("collarbone", "collarbone", 1.5), ("neck_cords", "neck_cord", 1.2)):
            moved = sculpt.shape(m, figure, {name: 1.0})
            rows = np.unique(np.concatenate([side[0].ravel() for side in sculpt._places(m)[place]]))
            out = 1000 * ((moved.rest - figure.rest)[rows] * n[rows]).sum(1).mean()
            assert out / least > 1, (name, out)


@needs_body
def test_no_face_of_the_mesh_is_folded_over(some):
    m, people = some
    for figure in people.values():
        rows = np.flatnonzero(figure.faces("head") & figure.faces("skin_exterior"))
        before, n0 = bends(figure, rows)
        for asked in ({"lean": 1.0, "cupid_bow": 1.0, "lip_border": 1.0, "nose_tip": 1.0, "eye_depth": 1.0, "lid_hood": 1.0}, {"lean": -1.0, "upper_lip": 1.0, "lower_lip": 1.0, "lid_bag": 1.0}):
            after, n1 = bends(sculpt.shape(m, figure, asked), rows)
            assert ((after < 0) & (before > 0.3)).sum() == 0
            assert (n0 * n1).sum(1).min() > 0.2


@needs_body
def test_a_lean_face_still_laughs_and_grows_old(some):
    m, people = some
    figure = people["man"]
    lean = {"lean": 1.0, "lid_hood": 0.6, "eye_depth": 0.6, "upper_lip": -0.5}
    look = figure.vertices[figure["nose_region"]].mean(0) + [0.4, -1.6, 0]
    ways = []
    for asked in (None, lean):
        for years in (None, 70):
            f = sculpt.shape(m, figure, asked)
            f = age.sag(f, years) if years else f
            f, report = eyes.settle(f, look, eyes.EyeParams(**sculpt.eyes(asked)))
            assert all(abs(c[0] - 1.7) < 0.3 for c in report["cover_mm"].values()), report
            face = expression.Face(m, f)
            ways.append(1000 * (face("laugh") - face("rest")))
            assert np.isfinite(ways[-1]).all()
    at = expression.places(m)
    for name in ("corner_left", "corner_right", "jaw"):
        plain, thin = ways[0][at[name]].mean(0), ways[2][at[name]].mean(0)
        assert np.linalg.norm(plain - thin) < 1.0, (name, plain, thin)
    assert max(np.abs(w).max() for w in ways) < 30


@needs_body
def test_a_posed_body_gets_the_same_face(some):
    m, _ = some
    identity = traits.design(m, "woman", seed=3)
    f = surface.Figure.from_model(m, identity, rotations=hand_pose.standing(m, identity, weight="left"))
    moved = sculpt.shape(m, f, {"lean": 1.0})
    assert np.allclose((moved.vertices - f.vertices) @ f.turned().T, moved.rest - f.rest, atol=1e-9)
