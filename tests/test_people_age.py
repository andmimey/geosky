"""Age of a person as one number. No Blender needed; tests of the body itself are skipped until it is fetched."""

import os

import numpy as np
import pytest

from geosky.people import age, expression, eyes, hair, model, traits
from geosky.people.surface import MM, Figure

needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")


@pytest.fixture(scope="module")
def body():
    m = model.Model()
    return m, traits.design(m, "woman", seed=3)


def figure_at(m, identity, years):
    return age.sag(Figure.from_model(m, age.older(m, identity, years)), years)


def test_only_adults():
    for years in (12, 19, 90):
        with pytest.raises(ValueError, match="adults"):
            age.settings(years)


def test_hair_grays_and_men_lose_more_of_it():
    grays = [age.settings(y, "woman", 1)["hair"]["gray"] for y in range(25, 86, 10)]
    assert grays == sorted(grays) and grays[0] < 0.05 and grays[-1] > 0.85
    for seed in range(6):
        man, woman = (age.settings(70, look, seed)["hair"] for look in ("man", "woman"))
        assert man["recession"] > woman["recession"] and woman["bald"] == 0
    assert age.settings(25)["hair"]["density"] == 1


def test_what_is_given_wins():
    from geosky.people.hair import HairParams
    defaults = age.settings(80, "man", 2)["hair"]
    assert age.fill(HairParams, None, defaults).gray > 0.8
    assert age.fill(HairParams, {"gray": 0.0}, defaults).gray == 0
    ready = HairParams(gray=0.1)
    assert age.fill(HairParams, ready, defaults) is ready


@needs_body
def test_twenty_five_changes_nothing(body):
    m, identity = body
    assert np.allclose(age.older(m, identity, 25), identity)
    plain = Figure.from_model(m, identity)
    assert age.sag(plain, 25) is plain


@needs_body
def test_the_face_sinks_but_eyes_and_skull_stay(body):
    m, identity = body
    young, old = figure_at(m, identity, 25), figure_at(m, identity, 80)
    at = age.places(m)
    down = lambda name: (young.rest[at[name][0], 2] - old.rest[at[name][0], 2]).mean() / MM
    assert down("lobe") > 3 and down("nose_tip") > 2 and down("jowl") > 3 and down("corner") > 1
    lips = lambda f: f.rest[at["upper_lip_top"][0], 2].mean() - f.rest[at["lower_lip_low"][0], 2].mean()
    assert lips(old) < 0.85 * lips(young)
    moved = np.linalg.norm(old.rest - young.rest, axis=1) / MM
    assert moved[young["pupils"]].max() < 1.0 and moved[young["teeth"]].max() < 2.5
    assert moved.max() < 12
    assert moved[young["right_hand"]].max() < 1e-3


@needs_body
def test_an_old_face_still_moves(body):
    m, identity = body
    figure = figure_at(m, identity, 80)
    nose = figure.vertices[figure["nose_region"]].mean(0)
    figure = expression.settle_teeth(eyes.settle(figure, nose + [0.4, -1.6, 0.0])[0])
    face = expression.Face(m, figure)
    v = (face({"blink": 1}) @ face.turn.T)[face.rows]
    for lids in face.lids.values():
        near = lids.globe.local(v[lids.near])
        up, low = (near[row][np.argsort(near[row, 0])] for row in (lids.upper, lids.lower))
        x = np.linspace(low[0, 0] + 0.003, low[-1, 0] - 0.003, 15)
        assert (np.interp(x, up[:, 0], up[:, 1]) - np.interp(x, low[:, 0], low[:, 1])).max() < 0.5 * MM
    assert np.isfinite(face("laugh")).all()
    lift = face("slight_smile") - face("rest")
    for side in ("left", "right"):
        corner = expression.places(m)["corner_" + side]
        assert lift[corner, 2].mean() > MM
    for control in ({}, {"smile": 1}, {"frown": 1}, {"lip_press": 1}, {"pucker": 1}):
        v = face.upright(face(control))[face.rows]
        up, low = (np.interp(face.x[5:-5], v[row, 0], v[row, 2]) for row in face.seam)
        assert (up > low).all()


@needs_body
def test_a_bald_head_keeps_its_sides(body):
    m, identity = body
    figure = Figure.from_model(m, identity)
    crown = figure.rest[figure["skin"], 2].max()
    count = {}
    for bald in (0.0, 1.0):
        scalp = hair.grow(figure, params=hair.HairParams(bald=bald))[0]
        roots = scalp.points[:, 0, 2]
        count[bald] = (roots > crown - 0.03).sum(), (roots < crown - 0.10).sum()
    assert count[1.0][0] < 0.1 * count[0.0][0]
    assert count[1.0][1] > 0.8 * count[0.0][1]


@needs_body
def test_teeth_follow_one_arc(body):
    m, identity = body
    figure = Figure.from_model(m, identity)
    for seed in range(3):
        f = expression.settle_teeth(figure, seed)
        teeth = f.vertices[f["teeth"] & ~f["lower_teeth_and_gums"]]
        edge = [teeth[np.abs(np.abs(teeth[:, 0]) - x) < 0.0025, 2].min() for x in (0.004, 0.011, 0.017)]
        assert max(edge) - min(edge) < 0.9 * MM


@needs_body
def test_the_corners_of_the_mouth_do_not_tear(body):
    m, identity = body
    young, old = figure_at(m, identity, 25), figure_at(m, identity, 80)
    near = np.zeros(len(young.rest), bool)
    for pick in age.places(m)["corner"]:
        near |= np.linalg.norm(young.rest - young.rest[pick].mean(0), axis=1) < 0.012
    q = young.quads[(near & young["skin"])[young.quads].all(1)]
    size = lambda f: np.linalg.norm(f.rest[q] - f.rest[np.roll(q, 1, 1)], axis=2)
    assert (size(old) / np.maximum(size(young), 1e-6)).max() < 2.0


def test_women_thin_but_never_go_bald():
    for seed in range(40):
        old = age.settings(85, "woman", seed)["hair"]
        assert old["bald"] == 0 and 0.6 < old["density"] < 0.85
    assert max(age.settings(75, "man", seed)["hair"]["bald"] for seed in range(40)) > 0.5


def test_the_years_fill_in_eyes_lashes_and_folds():
    young = age.settings(25)
    assert young["eyes"] == {} and not young["skin"].get("creases")
    assert age.settings(70, aging=0)["eyes"] == {}
    seen = [age.settings(y) for y in (35, 45, 60, 85)]
    assert seen[0]["eyes"]["upper_cover"] < 2.0 and 2.3 < seen[1]["eyes"]["upper_cover"]
    depths = [s["skin"]["creases"] for s in seen]
    assert 0 < depths[0] < depths[1] < depths[2] < depths[3]
    assert age.settings(60, aging=.7)["skin"]["creases"] < depths[2] < age.settings(60, aging=1.3)["skin"]["creases"]
    old = seen[-1]
    eye = eyes.EyeParams.from_dict(old["eyes"])
    assert not eye.notes and eye.upper_cover + eye.lower_cover > 2.9 and eye.lower_cover < .4
    assert eye.pupil < 3 and eye.veins > 1 and eye.dullness > 0
    assert old["hair"]["lash_gray"] > 0
    for key in ("lash_length", "lash_density"):
        assert old["hair"][key] < young["hair"][key]
    rings = [age.settings(85, seed=i)["eyes"]["arcus"] for i in range(24)]
    assert min(rings) == 0 and max(rings) > .8


def test_face_pace_and_eye_overrides():
    for seed in range(12):
        assert age.face_age(30, 1, seed) == 30
        assert age.face_age(60, .7, seed) < 55 < age.face_age(60, 1.3, seed)
    assert np.ptp([age.face_age(60, 1, seed) for seed in range(12)]) > 5
    middle, old = [age.defaults(y, "woman", {"seed": 3})["eyes"] for y in (45, 75)]
    eye = age.fill(eyes.EyeParams, {"iris": [.1, .13, .09], "pupil": 3.5}, old)
    assert eye.pupil == 3.5 and eye.dullness > .9 > middle["dullness"]
    assert eye.hood > middle["hood"] and eye.fold_height < middle["fold_height"]
    assert eye.lip_color < middle["lip_color"] and eye.lid_red < middle["lid_red"]


@needs_body
def test_brows_settle_and_lips_thin(body):
    m, identity = body
    young = Figure.from_model(m, identity)
    old = age.sag(Figure.from_model(m, age.older(m, identity, 85)), 85, seed=3)
    at = expression.places(m)
    down = (young.rest - old.rest)[:, 2] / MM
    for side in ("left", "right"):
        inner, outer = (down[at["brow_" + part + "_" + side]].mean() for part in ("inner", "outer"))
        assert 1 < inner < outer

    def slope(f, years):
        params = hair.HairParams.from_dict(age.settings(years, seed=3)["hair"])
        lines = hair._brow_lines(hair._Skin(f), params)
        return np.array([np.diff(np.polyval(ridge, [.1, .9]))[0] / (.8 * (b - a)) for a, b, ridge in lines.values()])

    assert np.max(abs(slope(old, 85) - slope(young, 25))) < .035

    def lips(f):
        return f.rest[at["upper_lip"], 2].max() - f.rest[at["lower_lip"], 2].min()

    assert .4 < lips(old) / lips(young) < .65


@needs_body
def test_upper_lip_keeps_its_red(body):
    m, identity = body
    at = age.places(m)

    def height(years):
        z = figure_at(m, identity, years).rest[:, 2]
        return z[at["upper_lip_top"][0]].mean() - z[at["upper_lip_low"][0]].mean()

    young = height(25)
    assert young > height(70) > height(85) > young / 3
    assert age.settings(85)["eyes"]["lip_color"] > .2


def test_bare_lips_on_men():
    from geosky.people import sculpt

    for melanin in (0., .2, .55, .9, 1.):
        skin = {"melanin": melanin}
        tone = age.defaults(25, "man", skin, 2)["skin"]["lips"]
        assert .3 < tone < sculpt.lip_tone(melanin, 2, "man")
        assert "lips" not in age.defaults(25, "woman", skin, 2)["skin"]
        assert "lips" not in age.defaults(70, "man", dict(skin, lips=.9), 2)["skin"]


def test_first_lines_and_heavier_lids_by_forty_five():
    from geosky.people import creases

    def lines(years, seed):
        settings = age.settings(years, seed=seed)
        seen = age.face_age(years, 1., seed)
        return settings["skin"]["creases"] * creases.depths(seen, 0., seed, "woman")["crow"]

    assert lines(35, 3) < .03
    assert .08 < lines(45, 3) < lines(70, 3)
    assert lines(45, 3) != lines(45, 8)
    middle = age.settings(45, seed=3)
    assert .48 < middle["skin"]["age"] < .53
    assert 2.4 < middle["eyes"]["upper_cover"] < 2.6
    for years in (25, 70):
        assert age.settings(years)["skin"]["age"] == years / 100
    assert age.settings(45, aging=0)["skin"]["age"] == .45
