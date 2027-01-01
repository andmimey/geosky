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
    pocket = np.asarray(m.group("mouth_sock")) > 0                          # its back wall comes forward behind the teeth, out of sight
    assert max(np.abs(w[~pocket]).max() for w in ways) < 20 and max(np.abs(w[pocket]).max() for w in ways) < 45


@needs_body
def test_a_posed_body_gets_the_same_face(some):
    m, _ = some
    identity = traits.design(m, "woman", seed=3)
    f = surface.Figure.from_model(m, identity, rotations=hand_pose.standing(m, identity, weight="left"))
    moved = sculpt.shape(m, f, {"lean": 1.0})
    assert np.allclose((moved.vertices - f.vertices) @ f.turned().T, moved.rest - f.rest, atol=1e-9)


def test_grown_faces_have_bones_by_default_and_what_is_asked_counts():
    for look in ("woman", "man"):
        lean = [sculpt.usual(look, seed)["lean"] for seed in range(60)]
        assert 0.2 < np.mean(lean) < 0.6 and np.std(lean) > 0.08 and min(lean) >= 0
        assert sculpt.usual(look, 3) == sculpt.usual(look, 3) != sculpt.usual(look, 4)
        assert sculpt.usual(look, 3, age=25) == sculpt.usual(look, 3)
        assert sculpt.usual(look, 3, age=40) == sculpt.usual(look, 3, age=85)
        assert sculpt.usual(look, 3, age=20)["lean"] < 0.7 * sculpt.usual(look, 3, age=35)["lean"]
        stout = sculpt.usual(look, 3, heavy=1.0)
        assert stout["lean"] == stout["cheekbone"] == 0                      # no hollows in a full face
        sculpt.SculptParams.from_dict(sculpt.usual(look, 3))
    man, woman = sculpt.usual("man", 3), sculpt.usual("woman", 3)
    assert man["jaw_corner"] > 0 and man["larynx"] > 0 and "jaw_corner" not in woman and "larynx" not in woman


def test_a_shaved_beard_follows_seed_hair_and_age():
    shade = lambda age=30, **hair: np.array([sculpt.beard_shadow(seed, "man", hair, age) for seed in range(80)])
    dark = shade(pigment=0.85)
    assert (dark < 0.03).any() and 0.3 < dark.mean() < 0.55 and dark.max() <= 0.9
    assert shade(pigment=0.2).max() < 0.05 and shade(age=17.5, pigment=0.85).max() < 0.05
    assert shade(pigment=0.85, gray=1.0).mean() < 0.5 * dark.mean() and not shade(pigment=0.85, beard=8).any()
    assert not any(sculpt.beard_shadow(seed, "woman") for seed in range(20))


@needs_body
def test_heaviness_is_told_from_waist_and_belly():
    from geosky.people import model, traits
    m = model.Model()
    heavy = lambda look, **more: sculpt.heaviness(m, traits.design(m, {**traits.LOOKS[look], **more}, seed=3))
    for look in traits.LOOKS:
        assert heavy(look) == 0 and heavy(look, waist_width=1.5, belly_depth=1.5) == 1


def test_the_shadow_stays_below_the_cheek(some):
    f = some[1]["man"]
    v = f.rest
    lip = f["upper_lip"] | f["lower_lip"]
    mask = sculpt.beard_mask(v, lip, f["ears"], f["chin_region"], f["upper_lip_region"], 1.0)
    cheek = f["left_zygomatic_region"] | f["right_zygomatic_region"]
    assert mask[cheek].max() < 0.02
    assert mask[f["chin_region"]].mean() > 0.55
    assert mask[f["upper_lip_region"] & ~lip].max() > 0.9
    for name in ("jaw", "jaw_corner"):
        for rows, _ in sculpt._places(some[0])[name]:
            assert mask[rows].mean() > 0.9


def test_the_defaults_leave_designed_faces_alone(some):
    from geosky.people import fashion
    for name in fashion.MODELS:
        who = fashion.person(name)
        own = who["sculpt"], who["skin"], who["hair"]
        assert sculpt.defaults(None, None, who["look"], who["seed"], who["age"], *own, {}) == own
    m, _ = some
    identity = traits.design(m, "man", seed=5)
    def face(skin, hair, years):
        return sculpt.defaults(m, identity, "man", 5, years, None, skin, hair, age.settings(years, "man", 5)["hair"])
    assert sculpt.defaults(m, identity, "man", 5, 25, {}, {}, {}, {}) == ({}, {}, {})
    bones, skin, hair = face({}, {}, 25)
    assert bones == sculpt.usual("man", 5) and hair["brow_dense"] > 1
    assert 0 < face({"melanin": 0.8}, {}, 25)[1]["beard"] < skin["beard"]
    assert face({}, {}, 85)[1]["beard"] < skin["beard"] / 2
    assert face({"beard": 0}, {"brow_dense": 0.7}, 25)[1:] == ({"beard": 0}, {"brow_dense": 0.7})
