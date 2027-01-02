"""The hairstyles. No Blender needed; skipped until the body is fetched."""

import os

import numpy as np
import pytest

from geosky.people import hair, hand_pose, model, traits
from geosky.people.surface import MM, Figure, vertex_normals

pytestmark = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")
STYLES = [s for s in hair.STYLES if s not in ("crop", "bob")]            # those two are in test_people_face.py


@pytest.fixture(scope="module")
def person():
    m = model.Model()
    # one head for good, whatever becomes of the looks: the numbers below were measured on it
    face = {"jaw_width": -1.5, "cheek_width": -0.2, "chin_height": -0.3, "chin_depth": 0.3, "nose_width": -1.2, "nose_length": -0.3, "lip_height": 1.0, "mouth_width": 0.0,
            "brow_height": 1.6350835682503044}
    # Keep the original measurements here, including the old fixed eye width and spacing.
    looks = {"eye_height": 1.1, "eye_width": 1.5, "eye_distance": 0.3, "chin_width": -1.0, "brow_ridge": -0.6,
             "neck_width": -1.6, "shoulder_width": -1.2, "waist_width": -1.0, "hip_width": 0.0,
             "chest_depth": -0.8, "arm_depth": (-0.7, 0.2), "belly_depth": -1.3, "height": -0.7}
    identity = traits.design(m, {**looks, **face}, seed=3)
    return Figure.from_model(m, identity, rotations=hand_pose.standing(m, identity))


@pytest.fixture(scope="module")
def grown(person):
    made = {}

    def get(style):
        if style not in made:
            made[style] = hair.grow(person, params=hair.HairParams(style=style, density=0.25, seed=3))[0]
        return made[style]
    return get


def inside(person, points):
    """Meters under the skin for points near it, from the nearest vertex."""
    pick = np.flatnonzero(person["skin"] & ~person["mouth_sock"] & ~person["eye_sockets"])
    n = vertex_normals(person.vertices, person.quads[person.faces("skin")])[pick]
    v = person.vertices[pick]
    out = np.empty(len(points))
    for a in range(0, len(points), 500):
        q = points[a:a + 500]
        i = ((q ** 2).sum(1)[:, None] + (v ** 2).sum(1) - 2 * q @ v.T).argmin(1)
        far = np.linalg.norm(q - v[i], axis=1)
        out[a:a + 500] = np.where(far < 0.03, -((q - v[i]) * n[i]).sum(1), 0)
    return out


@pytest.mark.parametrize("style", STYLES)
def test_hair_stays_out_of_the_body_and_off_the_eyes(person, grown, style):
    s = grown(style)
    assert np.isfinite(s.points).all() and len(s) > 5000
    some = s.points[::max(1, len(s) // 300), 2:].reshape(-1, 3)
    assert (inside(person, some) > 2 * MM).mean() < 0.02
    for side in ("left_eye", "right_eye"):
        eye = person.vertices[person["pupils"] & person[side]].mean(0)
        assert np.min(np.linalg.norm(s.points - eye, axis=2)) >= 20 * MM
    if style not in ("long", "tousled", "pixie"):                                 # those may hang before the outer corner of an eye
        for side in ("left_eye", "right_eye"):
            eye = person.vertices[person["pupils"] & person[side]].mean(0)
            before = (np.hypot(s.points[..., 0] - eye[0], s.points[..., 2] - eye[2]) < 0.012) & (s.points[..., 1] < eye[1])
            assert before.any(1).mean() < 0.001


def test_long_hair_parts_at_the_shoulders(person, grown):
    points = grown("long").points
    chin = person.vertices[person["chin_region"]]
    x, y, z = points[:, -1].T
    ears = person.vertices[person["ears"], 1].mean()
    low = z < chin[:, 2].min() - 0.08
    before = low & (y < ears - 0.02)
    assert low.mean() > 0.6 and 0.08 < before.sum() / low.sum() < 0.5
    off = np.abs(x - chin[:, 0].mean())
    assert (off[before] < 0.025).mean() < 0.2                            # the throat is free
    assert np.percentile(off[low], 98) < 0.13                            # close to the neck, no cape over the arms


def test_tied_hair_goes_behind_the_head(person, grown):
    ears = person.vertices[person["ears"]]
    for style in ("ponytail", "bun"):
        tips = grown(style).points[:, -1]
        assert (tips[:, 1] > ears[:, 1].max()).mean() > 0.99
    assert grown("ponytail").points[:, -1, 2].mean() < grown("bun").points[:, -1, 2].mean() - 0.05


def test_a_ponytail_bends_without_a_kink(grown):
    legs = np.diff(grown("ponytail").points[:, 23:], axis=1)             # after the band
    size = np.linalg.norm(legs, axis=2)
    assert (size.max(1) / np.median(size, axis=1)).max() < 2.5


def test_lengths_are_what_was_asked_for(person):
    length = lambda s: np.linalg.norm(np.diff(s.points, axis=1), axis=2).sum(1)
    for clip in (3.0, 9.0):
        s = hair.grow(person, params=hair.HairParams(style="buzz", clip=clip, density=0.1))[0]
        assert 0.5 * clip < np.median(length(s)) / MM < 1.1 * clip
    crown = person.vertices[person["skin"], 2].max()
    for afro in (20.0, 60.0):
        s = hair.grow(person, params=hair.HairParams(style="coily", afro=afro, density=0.1))[0]
        assert 0.6 * afro < (np.percentile(s.points[..., 2], 99.9) - crown) / MM < 1.4 * afro


@pytest.mark.parametrize("style", STYLES)
def test_far_away_there_are_fewer_and_wider_hairs(grown, style):
    s = grown(style)
    near, far = (hair.thin([s], d)[0] for d in (0.5, 8.0))
    assert len(far) < 0.5 * len(near)
    assert np.isclose(far.radius.sum(), near.radius.sum(), rtol=0.03)


def test_a_beard_leaves_lips_and_cheeks_free(person):
    assert "beard" not in [s.name for s in hair.grow(person, params=hair.HairParams(style="buzz", density=0.05))]
    beard = next(s for s in hair.grow(person, params=hair.HairParams(style="buzz", density=0.3, beard=6)) if s.name == "beard")
    roots, lips = beard.points[:, 0], person.vertices[person["upper_lip"] | person["lower_lip"]]
    pupils = person.vertices[person["pupils"]].mean(0)
    up = person.turned()[2]                                                      # along the head, even when the chin is down
    assert len(beard) > 2000 and (roots @ up).max() < pupils @ up
    nearest = np.array([np.linalg.norm(roots - v, axis=1).min() for v in lips[::5]])
    assert np.median(nearest) > 1.5 * MM
    length = np.linalg.norm(np.diff(beard.points, axis=1), axis=2).sum(1)
    assert length.max() < 9 * MM
    assert len(hair.thin([beard], 8.0)[0]) < 0.3 * len(beard)


def test_a_fringe_falls_over_the_forehead_and_ends_above_the_eyes(person):
    hairs = next(s for s in hair.grow(person, params=hair.HairParams(style="buzz", density=0.05, seed=3)) if s.name == "brows")
    eyes = person.vertices[person["pupils"], 2].mean()
    middle, front = person.vertices[person["nose_region"], 0].mean(), person.vertices[person["ears"], 1].min() - 0.03
    under = np.abs(hairs.points[:, 0, 0] - middle) < 0.035
    brows = hairs.points[under, 0, 2].mean()                             # of this face, and only what the fringe hangs over

    top = person.vertices[person["skin"], 2].max() - 0.035

    def ends(style, fringe):
        s = hair.grow(person, params=hair.HairParams(style=style, fringe=fringe, density=0.2, seed=3))[0]
        tips = s.points[:, -1]
        over = (np.abs(tips[:, 0] - middle) < 0.035) & (tips[:, 1] < front) & (tips[:, 2] < top)    # not the short hair above it
        some = s.points[over][::5, 2:].reshape(-1, 3)
        assert (inside(person, some) > 2 * MM).mean() < 0.02
        return tips[over, 2]
    for style in ("crop", "bob", "bun"):
        full, half = ends(style, 1.0), ends(style, 0.4)
        assert len(full) > 200
        assert eyes < np.percentile(full, 5) and abs(np.median(full) - brows) < 0.012
        assert np.median(half) > np.median(full) + 0.01


def test_pulled_back_hair_has_thickness_over_the_head(person, grown):
    points = grown("bun").points[:, :20]
    crown = person.vertices[person["skin"], 2].max()
    assert 3 * MM < np.percentile(points[..., 2], 99.9) - crown < 14 * MM


def test_a_strict_bun_lets_no_hair_escape(person):
    lowest = {loose: hair.grow(person, params=hair.HairParams(style="bun", loose=loose, density=0.4, seed=3))[0].points[:, -1] for loose in (0.0, 2.0)}
    ears = person.vertices[person["ears"], 1].min()
    before = {k: int((v[:, 1] < ears + 0.02).sum()) for k, v in lowest.items()}
    assert before[0.0] == 0 and 5 < before[2.0] < 200


def test_texture_makes_a_crop_stand_up(person):
    top = [np.percentile(hair.grow(person, params=hair.HairParams(texture=t, density=0.2, seed=3))[0].points[..., 2], 99) for t in (0.0, 1.0)]
    assert top[1] > top[0] + 2 * MM


def test_a_pixie_lies_over_the_ears_and_leaves_the_neck_free(person, grown):
    points = grown("pixie").points
    ears, chin = person.vertices[person["ears"]], person.vertices[person["chin_region"], 2].min()
    tips = points[:, -1]
    beside = (np.abs(tips[:, 1] - ears[:, 1].mean()) < 0.02) & (tips[:, 2] < ears[:, 2].max() + 0.02)
    assert beside.sum() > 100 and ears[:, 2].min() < np.median(tips[beside, 2]) < ears[:, 2].max()
    assert np.percentile(points[..., 2], 0.5) > chin


def test_brows_can_thin_out_toward_the_nose(person):
    brows = lambda **more: next(s for s in hair.grow(person, params=hair.HairParams(style="buzz", density=0.1, seed=3, **more)) if s.name == "brows").points[:, 0]
    plain, calm = brows(brow_inner=1.0), brows(brow_inner=0.4)
    x = np.abs(plain[:, 0])
    middle, outer = np.percentile(x, [20, 60])
    count = lambda p, a, b: ((np.abs(p[:, 0]) >= a) & (np.abs(p[:, 0]) < b)).sum()
    assert count(calm, 0, middle) < 0.8 * count(plain, 0, middle)            # fewer at the nose
    assert count(calm, outer, 1) == count(plain, outer, 1)                   # and the rest is left alone


def test_short_hair_is_not_thinned_into_dots_at_portrait_distance(grown):
    for style, kept in (("buzz", 0.85), ("bob", 0.55)):
        strands = grown(style)
        share = len(hair.thin([strands], 1.5)[0]) / len(strands)
        assert (share > kept) == (style == "buzz")


def test_a_buzz_cut_thins_out_toward_the_forehead(person):
    params = hair.HairParams(style="buzz", seed=3)
    scalp = hair.grow(person, params=params)[0]
    rest = person.rest.astype(float)
    line = hair.Hairline(person, params, np.random.default_rng(np.random.SeedSequence(3).spawn(6)[0]))
    near = hair.Nearest(person.vertices)(scalp.points[:, 0])[1][:, 0]
    inside, front, _, _ = line(rest[near])
    count = [((front > 0.9) & (inside > a) & (inside < a + 0.006)).sum() for a in (0.0, 0.009, 0.024)]
    assert count[0] < 0.5 * count[2] and count[0] < count[1] < 1.1 * count[2]


def test_roots_darken_the_skin_only_under_short_hair(person):
    top = person["skin"] & (person.vertices[:, 2] > person.vertices[person["skin"], 2].max() - 0.02)
    dark = {}
    for style in ("buzz", "bob"):
        params = hair.HairParams(style=style, seed=3)
        dark[style] = hair.under_skin(person, hair.grow(person, params=params), params)
    assert dark["buzz"][top].mean() > 0.4 and dark["buzz"].max() <= 1
    assert not dark["bob"].any()
    assert dark["buzz"][person["left_brow_region"]].max() < 0.05


def test_tied_hair_hugs_the_nape_and_does_not_follow_the_shoulders(person, grown):
    skin = hair.Nearest(person.vertices[person["skin"] & person["head"] & ~person["ears"]])
    for style in ("slick", "bun"):
        points = grown(style).points[:, :18]
        low = points[..., 2] < np.percentile(points[:, 0, 2], 0.5) + 0.03
        assert (skin(points[low][::7])[0] > 0.016).mean() < 0.005


def side_lengths(person, strands):
    """Median length of the hairs beside the head by their height above the ear, every centimeter up to eight, in millimeters."""
    ears = person.vertices[person["ears"]]
    long = np.linalg.norm(np.diff(strands.points, axis=1), axis=2).sum(1)
    root = strands.points[:, 0]
    beside = (np.abs(root[:, 0] - ears[:, 0].mean()) > 0.05) & (np.abs(root[:, 1] - ears[:, 1].mean()) < 0.03)
    return [float(np.median(long[beside & (np.abs(root[:, 2] - ears[:, 2].max() - 0.01 * k) < 0.005)]) / MM) for k in range(8)]


@pytest.mark.parametrize("style", ("textured", "side part", "curly top"))
def test_a_short_cut_gets_longer_from_the_ear_up_without_a_step(person, grown, style):
    by_height = side_lengths(person, grown(style))
    assert by_height[0] < 16 and by_height[-1] > 1.8 * by_height[0]
    assert all(b - a < 22 for a, b in zip(by_height, by_height[1:]))     # a shelf would jump


def test_a_visible_fade_is_shorter_at_the_edge(person, grown):
    clipped = hair.grow(person, params=hair.HairParams(style="textured", shaved=1.0, density=0.25, seed=3))[0]
    assert side_lengths(person, clipped)[0] < 0.8 * side_lengths(person, grown("textured"))[0]


def test_a_lob_ends_between_chin_and_shoulder_and_not_with_a_ruler(person, grown):
    tips = grown("lob").points[:, -1, 2]
    below = (person.vertices[person["chin_region"], 2].min() - tips) / MM
    upper, outline = np.percentile(below, (70, 95))                         # the rest are the layers above it
    assert 35 < outline < 95 and outline - upper > 10


def test_layers_have_shorter_hair_over_longer(person, grown):
    s = grown("layers")
    long = np.linalg.norm(np.diff(s.points, axis=1), axis=2).sum(1)
    end = s.points[:, -1, 2]
    crown = s.points[:, 0, 2] > np.percentile(s.points[:, 0, 2], 85)
    nape = s.points[:, 0, 2] < np.percentile(s.points[:, 0, 2], 20)
    assert np.median(end[crown]) > np.median(end[nape]) + 0.03 and long.max() < 0.55


def test_who_asks_for_no_cut_gets_an_ordinary_one():
    assert hair.usual("woman") == "lob" and hair.usual("man", 4, bald=0.6) == "crop"
    assert {hair.usual("man", seed) for seed in range(12)} == {"side part", "textured"}
    men = [hair.usual("man", seed) for seed in range(400)]
    assert set(men) == {"side part", "textured"} and 0.6 < men.count("side part") / 400 < 0.8


@pytest.mark.parametrize("style", ("bob", "long", "lob"))
def test_no_single_long_hair_lies_across_the_forehead(person, grown, style):
    points = grown(style).points
    middle, front = person.vertices[person["nose_region"], 0].mean(), person.vertices[person["ears"], 1].min() - 0.03
    brows = person.vertices[person["left_brow_region"] | person["right_brow_region"], 2].mean()
    bare = (np.abs(points[..., 0] - middle) < 0.035) & (points[..., 1] < front) & (np.abs(points[..., 2] - brows - 0.015) < 0.010)
    assert bare.any(1).sum() < 3


def test_short_hair_lies_closer_beside_the_head_than_on_top(person, grown):
    skin = hair.Nearest(person.vertices[person["skin"] & person["head"]])
    crown, ears = person.vertices[person["skin"], 2].max(), person.vertices[person["ears"], 2].max()
    for style in ("side part", "textured"):
        tips = grown(style).points[:, -1]
        beside = (tips[:, 2] < crown - 0.05) & (tips[:, 2] > ears)
        assert np.percentile(skin(tips[beside])[0], 95) < 18 * MM        # nothing sticks out behind or over the temples


def test_real_curls_wind(grown):
    def wound(style):
        p = grown(style).points
        return np.median(np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1) / np.maximum(np.linalg.norm(p[:, -1] - p[:, 0], axis=1), 1e-3))
    assert wound("curls") > 1.2 * wound("lob") and wound("curly top") > 1.2 * wound("textured")


def test_relaxed_hair_lifts_over_the_crown(person):
    crown = person.vertices[person["skin"], 2].max()
    high = [np.percentile(hair.grow(person, params=hair.HairParams(style="bun", relaxed=r, density=0.1, seed=3))[0].points[..., 2], 99.5) - crown for r in (0.0, 1.0)]
    assert high[1] > high[0] + 5 * MM and high[1] < 35 * MM


def test_everybody_has_a_front_line_of_their_own_under_a_buzz_cut(person):
    rest = person.rest[person["skin"] & person["head"]].astype(float)

    def line(seed, **more):
        return hair.Hairline(person, hair.HairParams(style="buzz", seed=seed, **more), np.random.default_rng(0))(rest)[0]
    assert np.abs(line(1) - line(2)).max() > 1 * MM
    assert np.allclose(line(1, own_line=0.0), line(2, own_line=0.0))


def test_an_edged_cut_has_a_straighter_line_than_a_coily_one(person):
    rest = person.rest[person["skin"] & person["head"]].astype(float)
    front = lambda style: hair.Hairline(person, hair.HairParams(style=style), np.random.default_rng(0))
    height = {}
    for style in ("edged", "coily"):
        inside, forward, _, _ = front(style)(rest)
        on = (np.abs(inside) < 0.012) & (forward > 0.95) & (np.abs(rest[:, 0]) < 0.035)
        height[style] = np.std(rest[on, 2] - inside[on])                 # how much the line goes up and down over the forehead
    assert height["edged"] < height["coily"]


def test_the_shell_of_a_clipped_head_covers_the_skin():
    from geosky.people import hair_shell
    figure = Figure.from_model(model.Model())
    head = np.flatnonzero(figure["head"] & figure["skin"] & ~figure["ears"])
    normal = vertex_normals(figure.vertices, figure.quads[figure.faces("skin")])[head]
    v, _, _, _, edge = hair_shell.load("buzz_0_0.0", figure)
    near = hair.Nearest(figure.rest[head])(v)[1][:, 0]
    over = ((v - figure.rest[head][near]) * normal[near]).sum(1)[~edge.astype(bool)]
    assert np.percentile(over, 1) > 1.5 * MM


def test_textured_crop_loses_weight_down_the_back(person, grown):
    p = grown("textured").points
    skin = person.vertices[person["skin"]]
    x, y, z = ((p[:, 0] - skin[skin[:, 2].argmax()]) @ person.turned().T / MM).T
    length = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1) / MM
    back = (np.abs(x) < 32) & (y > 0)
    median = [np.median(length[back & (np.abs(z + d) < 10)]) for d in range(0, 161, 20)]
    assert median[0] > 30 and median[4] < 14 and median[-1] < 8
    assert all(0 < a - b < 15 for a, b in zip(median, median[1:]))


def test_curls_cover_the_end_of_the_part(person, grown):
    skin = person.vertices[person["skin"]]
    root = grown("curls").points[:, 0]
    x, y, z = ((root - skin[skin[:, 2].argmax()]) @ person.turned().T / MM).T
    assert ((np.abs(x - 8) < 10) & (y > 32) & (y < 58) & (z > -55)).sum() > 700


def test_curly_top_is_clipped_after_heavy_loss(person):
    params = hair.HairParams(style="curly top", bald=.7, density=.2)
    p = hair.grow(person, params=params)[0].points
    assert np.percentile(np.linalg.norm(p[:, -1] - p[:, 0], axis=1), 99) < 8 * MM


@pytest.mark.parametrize("style", ["bob", "ponytail"])
def test_swing_keeps_roots_and_length_in_any_order(person, grown, style):
    from geosky.people import hair_motion, motion

    points = grown(style).points[::200].copy()
    locks = hair_motion.Locks(person, points, style)
    film = motion.Motion(3., [("laugh", 1.)], {"seed": 3})
    skin = np.zeros_like(person.vertices)

    def at(t, amount=1):
        return locks.move(points.copy(), film(t).body["swing"], amount, skin)

    late = at(1.45)
    early = at(1.1)
    assert np.array_equal(at(1.45), late) and np.array_equal(at(1.1), early)
    assert np.array_equal(at(1.45, 0), points)
    still = motion.Motion(3., params={"drift": 0, "breath": 0, "wander": 0})
    assert np.array_equal(locks.move(points.copy(), still(1.).body["swing"], 1, skin), points)
    fixed = 22 if style == "ponytail" else 1
    assert np.array_equal(late[:, :fixed], points[:, :fixed])
    assert np.median(np.linalg.norm(late[:, -1] - points[:, -1], axis=1)) > .5 * MM
    length = lambda a: np.linalg.norm(np.diff(a, axis=1), axis=2).sum(1)
    np.testing.assert_allclose(length(late), length(points), rtol=.01)


@pytest.mark.parametrize("style, most", (("long", .15), ("bob", .21)))   # the line wavers, so some are left
def test_the_two_sides_of_a_parting_do_not_mix(person, grown, style, most):
    points = grown(style).points                                         # a bundle that lies across leaves a wedge of bare scalp
    crown = person.vertices[person["skin"]][np.argmax(person.vertices[person["skin"], 2])]
    top = points[:, 0, 2] > crown[2] - .012
    edge = np.linspace(crown[0] - .03, crown[0] + .035, 131)
    way = np.sign(points[top, 2, 0] - points[top, 0, 0])
    wrong = min(np.mean((way != np.sign(points[top, 0, 0] - x))[np.abs(points[top, 0, 0] - x) < .008]) for x in edge)
    assert wrong < most
