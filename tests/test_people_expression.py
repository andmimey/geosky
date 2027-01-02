"""Controls of the face, whole expressions, and what goes along with the skin. No Blender needed."""

import dataclasses
import os
import time

import numpy as np
import pytest

from geosky.people import expression, eyes, hair, hand_pose, model, population, sculpt, surface, traits

needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body model is not here: geosky.people.fetch()")
MM = 0.001


# ---------------------------------------------------------------- values, without the body
def value(values, name):
    return expression.settle_values(values)[expression.names().index(name)]


def test_one_name_can_stand_for_both_sides():
    assert value({"smile": 0.5}, "smile_left") == value({"smile": 0.5}, "smile_right") == 0.5
    assert value({"blink_left": 1}, "blink_right") == 0


def test_values_stay_in_their_range():
    assert value({"jaw_open": 7}, "jaw_open") == 1 and value({"jaw_open": -1}, "jaw_open") == 0
    assert value({"jaw_side": -0.5}, "jaw_side") == -0.5


def test_controls_that_pull_against_each_other_give_way():
    w = expression.settle_values({name: 1 for name in expression.names()})
    for most, *group in expression.TOGETHER:
        assert sum(w[expression.names().index(name)] for name in group) <= most + 1e-9
    assert value({"smile": 1, "frown": 1}, "frown") == 0.5


def test_unknown_names_are_told():
    with pytest.raises(ValueError, match="no control 'grin'"):
        expression.settle_values({"grin": 1})
    with pytest.raises(ValueError, match="no expression 'happy'"):
        expression.settle_values("happy")


def test_whole_expressions_use_controls_that_exist():
    for name in expression.EXPRESSIONS:
        assert np.isfinite(expression.settle_values(name)).all()
    assert expression.settle_values("rest").max() == 0 and 0 < expression.settle_values("relaxed").max() < 0.2


# ---------------------------------------------------------------- on the body
@pytest.fixture(scope="module")
def body():
    if not os.path.exists(model.model_path()):
        pytest.skip("no body model")
    m = model.Model()
    people = {}
    for look, seed in (("woman", 3), ("man", 5)):
        figure = surface.Figure.from_model(m, traits.design(m, look, seed=seed))
        nose = figure.vertices[figure["nose_region"]].mean(0)
        people[look] = expression.Face(m, eyes.settle(figure, nose + [0.4, -1.6, 0.0])[0])
    return m, people


@pytest.fixture(scope="module")
def held(body):
    face = body[1]["woman"]
    parts = eyes.parts(face.figure)
    strands = hair.grow(face.figure, parts.lids, hair.HairParams(style="crop"))
    return face, parts, strands, face.hold(parts, strands)


@needs_body
def test_every_control_moves_its_places_as_told(body):
    m, _ = body
    names, numbers = expression.directions(m)
    at = expression.places(m)
    rest = m.shape()[0].astype(float)
    for name, control in expression.CONTROLS.items():
        moved = m.shape(expression=numbers[names.index(name)])[0] - rest
        for place, axis, meters in expression._marks(control, at):
            assert abs(moved[at[place]].mean(0)[axis] - meters) < 0.05 * MM, (name, place, axis)


@needs_body
def test_controls_are_ordinary_faces(body):
    _, numbers = expression.directions(body[0])
    assert np.abs(numbers).max() < 4                                     # in standard deviations of real faces


@needs_body
def test_left_is_the_mirror_of_right(body):
    m, _ = body
    names, numbers = expression.directions(m)
    rest = m.shape()[0].astype(float)
    for left, right in expression.MIRRORED.items():
        a, b = (np.linalg.norm(m.shape(expression=numbers[names.index(name)])[0] - rest, axis=1) for name in (left, right))
        assert abs(a.max() / b.max() - 1) < 0.15
        side = np.sign(rest[:, 0])
        assert (rest[a > 0.5 * a.max(), 0] > 0).mean() > 0.9 and (rest[b > 0.5 * b.max(), 0] < 0).mean() > 0.9 and side.any()


@needs_body
def test_the_rest_of_the_face_keeps_still(body):
    m, people = body
    face = people["woman"]
    skin = face.figure["hockey_mask"]
    for name, still in (("blink_left", "chin_region"), ("brow_lower", "lower_lip_region"), ("smile_left", "forehead_region"), ("jaw_open", "forehead_region")):
        moved = np.linalg.norm(face({name: 1}) - face.figure.vertices, axis=1)
        assert moved[skin & face.figure[still]].max() < 0.6 * MM, name


@needs_body
def test_rest_is_the_figure_itself(body):
    for face in body[1].values():
        assert np.array_equal(face({}), face.figure.vertices) and np.array_equal(face("laugh", strength=0), face.figure.vertices)


@needs_body
def test_a_face_takes_a_few_milliseconds(body):
    face = body[1]["woman"]
    w = expression.settle_values("laugh")
    face(w)
    times = []
    for _ in range(20):
        began = time.perf_counter()
        face(w)
        times.append(time.perf_counter() - began)
    assert min(times) < 0.010                                            # about one on a quiet machine


def opening(face, vertices, side):
    """The widest gap between the lids on the smooth surface, in millimeters."""
    upright = vertices @ face.turn.T
    lids = face.lids[side]
    top = np.zeros(len(face.rows))
    top[lids.near] = np.where(lids.top, 1.0, -1.0)
    figure = surface.Figure(face.figure.vertices @ face.turn.T, face.figure.rest, face.figure.quads, face.figure.groups)
    patch = expression._Patch(figure, lids.globe)
    patch.ends = lids.grid[0], lids.grid[-1]
    return patch.gap(upright, face.rows, top)


@needs_body
@pytest.mark.parametrize("values", [{"blink": 1}, {"blink": 1, "smile": 1, "cheek_raise": 1}, {"blink": 1, "brow_inner_up": 1, "brow_outer_up": 1},
                                    {"blink": 1, "wide_eyes": 1}, "asleep"])
def test_a_blink_shuts_the_eye_in_any_mood(body, values):
    for face in body[1].values():
        v = face(values)
        for side in ("left", "right"):
            assert opening(face, v, side) < 0.1


@needs_body
def test_a_blink_closes_evenly(body):
    face = body[1]["woman"]
    gaps = [opening(face, face({"blink": b}), "left") for b in (0, 0.25, 0.5, 0.75, 1)]
    assert all(a > b for a, b in zip(gaps, gaps[1:])) and gaps[2] < 0.65 * gaps[0]


@needs_body
def test_lids_never_go_through_the_eyeball(body):
    for face in body[1].values():
        for lids in face.lids.values():
            def height(values):
                p = lids.globe.local((face(values) @ face.turn.T)[face.rows][lids.near])
                return np.linalg.norm(p, axis=1) - lids.shell(p)
            rest = height("rest")
            on_it = np.flatnonzero((rest > -0.3 * MM) & (rest < 1.5 * MM))
            for values in ({"blink": 0.5}, "asleep", "surprised", "laugh", "disgust"):
                assert (height(values)[on_it] - np.minimum(rest[on_it], 1.5 * MM)).min() > -0.15 * MM, values


@needs_body
def test_closed_lips_stay_closed_and_never_cross(body):
    rng = np.random.default_rng(0)
    for face in body[1].values():
        def gap(values):
            v = (face(values) @ face.turn.T)[face.rows]
            return np.subtract(*(np.interp(np.linspace(-0.6, 0.6, 9) * np.ptp(v[row, 0]) / 2 + v[row, 0].mean(), v[row, 0], v[row, 2]) for row in face.seam))
        rest = gap({})
        for name in ("smile", "dimple", "frown", "stretch", "nose_wrinkle", "cheek_raise", "chin_raise"):
            assert np.abs(gap({name: 1}) - rest).max() < 1.0 * MM, name
        for _ in range(40):
            assert (gap({name: rng.random() ** 2 for name in expression.names()}) - rest).min() > -1.6 * MM
        assert gap({"jaw_open": 1}).max() > 15 * MM


@needs_body
def test_lips_stay_in_front_of_the_teeth(body):
    for face in body[1].values():
        for values in ("laugh", "surprised", {"jaw_open": 1}, {"smile": 1, "upper_lip_up": 0.4}, {"pucker": 1}, {"lip_press": 1}):
            v = face._moved(expression.settle_values(values))
            for curve, jaw, row, free in face.arches:
                aside, back = (v[jaw, :2] - face.rest[jaw, :2]).mean(0) if len(jaw) else (0, 0)
                assert (np.polyval(curve, v[row, 0] - aside) + back - v[row, 1]).min() > -0.01 * MM


# ---------------------------------------------------------------- along with the skin
@needs_body
def test_what_sits_on_the_skin_stays_put_at_rest(held):
    face, parts, strands, hold = held
    p, s = hold(face.figure.vertices)
    for a, b in zip(parts.sheets, p.sheets):
        assert np.abs(a.vertices - b.vertices).max() < 0.02 * MM, a.name
    for a, b in zip(strands, s):
        assert np.abs(a.points - b.points).max() < 0.02 * MM, a.name


@needs_body
def test_lashes_and_tears_go_with_the_lids(held):
    face, parts, strands, hold = held
    v = face("asleep")
    p, s = hold(v)
    skin = face.figure["eye_sockets"]
    for lid, new in zip(parts.lids, p.lids):
        moved = np.linalg.norm(new.root - lid.root, axis=1)
        assert moved.max() > (4 if lid.upper else 0.2) * MM
        near = surface.Nearest(v[skin])(new.root)[0][:, 0]
        assert near.max() < surface.Nearest(face.figure.vertices[skin])(lid.root)[0][:, 0].max() + 0.6 * MM
    lashes, new = (next(x for x in group if x.name == "lashes") for group in (strands, s))
    long = lambda x: np.linalg.norm(np.diff(x.points, axis=1), axis=2).sum(1)
    assert np.allclose(long(new) / long(lashes), 1, atol=0.02)
    for sheet, moved in zip(parts.sheets, p.sheets):
        if sheet.name.startswith("lid_fold"):
            assert moved.values["fold_t"].min() > 0.99                   # no line is left on a closed lid, not even between two points
        assert np.isfinite(moved.vertices).all() and moved.vertices.shape == sheet.vertices.shape


@needs_body
@pytest.mark.parametrize("values", ["bored", "blank", {"squint": 1}, {"blink": 0.5}, {"blink": 1}])
def test_lashes_stay_out_of_lids_and_eyeballs_as_they_move(held, values):
    face, parts, strands, hold = held
    v = face(values)
    lashes = next(x for x in hold(v)[1] if x.name == "lashes").points
    now = dataclasses.replace(face.figure, vertices=v)
    for side, (points, normals) in eyes.skin_around(now).items():
        p = lashes[np.linalg.norm(lashes[:, 0] - points.mean(0), axis=1) < 0.03][:, 3:]
        far, i = surface.Nearest(points)(p.reshape(-1, 3))
        high = ((p.reshape(-1, 3) - points[i[:, 0]]) * normals[i[:, 0]]).sum(1).reshape(p.shape[:2])
        if values == {"blink": 1}:                                       # the lids close on the roots of the lower lashes: only their tips are free
            high = high[:, -2:]
        assert (high.min(1) < -0.3 * MM).mean() < 0.05, side
        q = face.lids[side].globe.local(face.upright(p.reshape(-1, 3)))
        assert (np.linalg.norm(q, axis=1) - face.lids[side].shell(q)).min() > 0


@needs_body
def test_tears_stay_on_the_eyeball(held):
    face, parts, _, hold = held
    p, _ = hold(face({"blink": 0.6, "squint": 0.5}))
    globes = eyes.globes(face.figure)
    for sheet, new in zip(parts.sheets, p.sheets):
        if sheet.name.startswith("tears"):
            globe = globes[sheet.name.split("_")[1]]
            a, b = (np.linalg.norm(x.vertices - globe.center, axis=1).min() for x in (sheet, new))
            assert b > a - 0.15 * MM


# ---------------------------------------------------------------- wrinkles
@needs_body
@pytest.mark.parametrize("values, area", [({"brow_inner_up": 1, "brow_outer_up": 1}, "forehead"), ({"brow_lower": 1}, "glabella"), ({"smile": 1}, "nasolabial"),
                                          ({"nose_wrinkle": 1}, "nose"), ({"pucker": 1}, "lips"), ({"squint": 1, "cheek_raise": 1}, "crows_feet")])
def test_skin_is_pushed_together_where_wrinkles_form(body, values, area):
    for face in body[1].values():
        short = face.creases(face(values))
        assert 0.05 < short[area].max() < 0.7
        assert all(abs(x).max() < 1e-3 for x in face.creases(face.figure.vertices).values())


@needs_body
def test_turning_the_head_makes_no_wrinkles(body):
    face = body[1]["woman"]
    c, s = np.cos(0.7), np.sin(0.7)
    turned = face("laugh") @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    for name, short in face.creases(turned).items():
        assert np.allclose(short, face.creases(face("laugh"))[name], atol=1e-5)


# ---------------------------------------------------------------- teeth
@needs_body
def test_front_teeth_touch_but_do_not_overlap(body):
    m, people = body
    figure = people["woman"].figure
    turn = figure.turned()
    def gaps(f):
        p = f.vertices @ turn.T
        quads = f.quads[f.faces("teeth") & ~f["lower_teeth_and_gums"][f.quads].any(1)]
        used, own = np.unique(quads, return_inverse=True)
        points, _, _ = surface.subdivide(p[used], own.reshape(-1, 4), 2)
        x = np.sort(points[(np.abs(points[:, 0]) < 0.015) & (points[:, 2] < points[:, 2].min() + 0.005), 0])
        return np.diff(x).max()
    settled = expression.settle_teeth(figure)
    assert gaps(settled) < 0.10 * MM < gaps(figure)
    other = ~(figure["teeth"] | figure["mouth_sock"])                    # and the cheeks close in behind them
    assert np.allclose(settled.vertices[other], figure.vertices[other], atol=1e-9)


@needs_body
def test_raised_brows_do_not_open_the_outer_corner_of_closed_eyes(body):
    m = body[0]
    others = []
    for look, seed in (("man", 1), ("woman", 8)):                                               # open before each face looked at its own corner
        figure = surface.Figure.from_model(m, traits.design(m, look, seed=seed))
        others.append(expression.Face(m, eyes.settle(figure, figure.vertices[figure["nose_region"]].mean(0) + [0.4, -1.6, 0.0])[0]))
    for face in (*body[1].values(), *others):
        upright = dataclasses.replace(face.figure, vertices=face.upright(face.figure.vertices))
        for side, lids in face.lids.items():
            patch, top = expression._Patch(upright, lids.globe), np.zeros(len(face.rows))
            rim = lids.globe.local(upright.vertices[expression.places(m)["rim_" + side]])[:, 0]
            patch.ends = rim.min(), rim.max()
            top[lids.near] = np.where(lids.top, 1.0, -1.0)
            for brows in ({}, {"brow_inner_up": 1, "brow_outer_up": 1}, {"brow_outer_up": 1}):
                v = face.upright(face({"blink": 1, **brows}))
                assert patch.gap(v, face.rows, top, corner=True) < 0.0                           # on the skin as it is drawn, up to 1 mm from the corner


@needs_body
def test_lips_get_thin_when_they_are_drawn_wide(body):
    for face in body[1].values():
        upright = face.upright(face.figure.vertices)
        middle = np.abs(upright[:, 0]) < 0.004
        red = {}
        for name in ("upper_lip", "lower_lip"):
            lip = face.figure[name] & middle
            red[name] = np.flatnonzero(lip & (upright[:, 1] < upright[lip, 1].min() + 0.009))

        def height(control, lip):
            return np.ptp(face.upright(face(control))[red[lip], 2])
        def seam(control):
            v = face.upright(face(control))[face.rows]
            return np.array([np.interp(0.0, v[row, 0], v[row, 2]) for row in face.seam])

        for lip in red:
            still, half, full = (height(c, lip) for c in ({}, {"smile": 0.5}, {"smile": 1}))
            assert 0.55 * still < full < 0.80 * still and full < half < still                       # the body model alone keeps nine tenths
            assert abs(half - 0.5 * (still + full)) < 0.06 * still
        assert height({"upper_lip_up": 1}, "upper_lip") < 0.82 * height({}, "upper_lip")
        assert height({"upper_lip_up": 1}, "lower_lip") > 0.90 * height({}, "lower_lip")
        assert height("laugh", "upper_lip") > 0.35 * height({}, "upper_lip")                        # thin, not gone
        rest = seam({})
        for strength in (0.5, 1.0):
            smile = {"smile": strength}
            assert abs(np.subtract(*seam(smile)) - np.subtract(*rest)) < 0.5 * MM
            front = face.upright(face(smile))[red["lower_lip"], 1].min()
            assert front > upright[red["lower_lip"], 1].min() + strength * 0.8 * MM

        teeth = upright[face.figure["teeth"] & ~face.figure["lower_teeth_and_gums"] & middle, 2]
        half, full = (seam({"upper_lip_up": k})[0] for k in (0.5, 1.0))
        assert rest[0] + 2.5 * MM < half < full - 2.5 * MM
        assert teeth.min() + 5.8 * MM < seam("laugh")[0] < full < teeth.max()
        assert seam({"upper_lip_up": 1, "smile": 0.6})[0] < teeth.max()


@needs_body
def test_gums_stay_behind_the_skin_of_a_narrow_chin(body):
    m = body[0]

    def outside(figure, vertices):
        """Millimeters that gums, teeth or tongue stand out of the skin around the mouth."""
        mouth = expression._Mouth(figure, vertices)
        return mouth.out(vertices[mouth.parts])[0].max() / MM
    for seed, before in ((2, 1.04), (12, 2.17), (17, None), (23, 0.59), (28, 0.37)):             # the five of a hundred where they came through; 17 only with its old body
        bare = surface.Figure.from_model(m, population.draw(m, {}, seed=seed).identity)
        settled = expression.settle_teeth(bare, seed)
        assert before is None or outside(bare, bare.vertices) > 0.5 * before
        assert outside(settled, settled.vertices) < -1.0
        skin = settled["skin_exterior"] & ~settled["mouth_sock"]
        assert np.allclose(settled.vertices[skin], bare.vertices[skin], atol=1e-6)
        if seed in (12, 28):
            face = expression.Face(m, settled)
            for control in ("blank", {"smile": 1}, {"jaw_open": 0.5}, {"jaw_open": 1}):
                assert outside(settled, face.upright(face(control))) < 0.0, control


@needs_body
def test_teeth_differ_a_little_from_person_to_person(body):
    figure = body[1]["woman"].figure
    a, b, c = (expression.settle_teeth(figure, seed) for seed in (1, 1, 2))
    assert np.array_equal(a.vertices, b.vertices)
    assert 0.02 * MM < np.linalg.norm(a.vertices - c.vertices, axis=1).max() < 1.0 * MM
    tooth = a.marks["tooth"]
    assert tooth.min() >= 0 and tooth.max() <= 1 and not tooth[~figure["teeth"]].any()


@needs_body
def test_the_lining_of_the_cheeks_closes_in_behind_the_teeth(body):
    figure = body[1]["woman"].figure
    moved = np.linalg.norm(expression.settle_teeth(figure).vertices - figure.vertices, axis=1)
    lining = figure["mouth_sock"]
    assert 2 * MM < moved[lining].max() < 16 * MM
    assert moved[figure["upper_lip"] | figure["lower_lip"] | figure["tongue"]].max() < 1e-9


@needs_body
def test_the_open_mouth_has_a_back(body):
    """Front rays through the two gaps beside the tongue meet the lining close behind the teeth."""
    face = body[1]["woman"]
    f = face.figure
    q = f.quads[f.faces("mouth_sock")]
    center = face.rest[face.seam[0]].mean(0)
    for pose in ("laugh", "surprised", {"jaw_open": 1}):
        v = (face.upright(face(pose)) - center) / MM
        a, b, c = v[q[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)].transpose(1, 0, 2)
        for x in (-20, -16, 16, 20):
            p = [x, 0, -4]
            cross = lambda u, v: u[:, 0] * v[:, 2] - u[:, 2] * v[:, 0]
            weights = np.stack([cross(b-p, c-p), cross(c-p, a-p), cross(a-p, b-p)], 1)
            hit = (weights > 0).all(1) | (weights < 0).all(1)
            depth = (weights * np.stack([a[:, 1], b[:, 1], c[:, 1]], 1)).sum(1)
            assert np.any(depth[hit] / weights[hit].sum(1) < 40)


@needs_body
def test_a_blank_face_is_not_the_bare_one(body):
    """Lids lower over the iris, corners of the mouth a little down, teeth apart behind closed lips, brows still."""
    m, people = body
    at = expression.places(m)
    for face in people.values():
        rest = face("rest")
        for name, lid, corner in (("blank", 0.4, 0.2), ("bored", 0.4, 0.5)):
            v = face(name)
            up = lambda place: 1000 * float((v[at[place]] - rest[at[place]]).mean(0)[2])
            assert all(up("upper_lid_" + s) < -lid for s in ("left", "right")), name
            assert all(-3 < up("corner_" + s) < -corner for s in ("left", "right")), name
            assert all(abs(up(b + s)) < 0.5 for b in ("brow_inner_", "brow_middle_", "brow_outer_") for s in ("left", "right")), name
            assert up("jaw") < -1.0, name
            sad = 1000 * float((face("sad")[at["corner_left"]] - rest[at["corner_left"]]).mean(0)[2])
            assert up("corner_left") > 0.55 * sad, name                  # waiting, not sad
            apart = lambda w: 1000 * float(w[at["upper_lip"], 2].min() - w[at["lower_lip"], 2].max())
            assert apart(v) < apart(rest) + 0.3, name


@needs_body
def test_a_face_moves_the_same_on_a_body_that_leans(body):
    """The weight on one leg carries the head aside by centimeters; lids, lips and teeth must still be found."""
    m, _ = body
    identity = traits.design(m, "woman", seed=3)
    moved = []
    for weight, nod in ((None, 0.0), ("left", 0.0), ("left", hand_pose.NOD)):
        figure = surface.Figure.from_model(m, identity, rotations=hand_pose.standing(m, identity, weight=weight, nod=nod))
        face = expression.Face(m, figure)
        moved.append((face("laugh") - face("rest")) @ face.turn.T)
        if weight and not nod:
            assert abs(face.off[0]) > 0.01                               # else this shows nothing
    assert max(np.abs(one - moved[0]).max() for one in moved[1:]) < 0.0003


@pytest.fixture(scope="module")
def narrow():
    """A face with a very narrow jaw and chin, sculpted, which is where the corners of the mouth have the least room."""
    if not os.path.exists(model.model_path()):
        pytest.skip("no body model")
    m = model.Model()
    identity = traits.design(m, {"jaw_width": -1.6, "chin_width": -1.9, "cheekbone_height": 1.1, "upper_lip": 0.5, "lower_lip": 0.6}, seed=8, variety=0.5)
    figure = sculpt.shape(m, surface.Figure.from_model(m, identity), {"lean": 0.3, "cupid_bow": 0.6, "lip_border": 0.4, "chin_width": -0.4})
    return m, eyes.settle(figure, figure.vertices[figure["nose_region"]].mean(0) + [0, -1.6, 0.03])[0]


@needs_body
def test_the_skin_at_the_corners_of_the_mouth_does_not_fold(narrow):
    m, figure = narrow
    q, face = np.asarray(m.quads), expression.Face(m, figure)
    normals = lambda v: np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
    middle = figure.vertices[q].mean(1)
    near = (np.abs(middle[:, 0]) < 0.045) & (middle[:, 1] < figure.vertices[:, 1].min() + 0.06)
    for name in ("relaxed", "blank"):
        turned = (normals(face(name)) * normals(figure.vertices)).sum(1) < 0
        assert not (turned & near).any(), name


@needs_body
def test_blank_and_bored_lids_are_heavy_by_themselves(body):
    """Lids that cover 2.4 mm of the iris above and 1 mm below: less below and the eyes look rolled up, more and they squint."""
    for face in body[1].values():
        for name in ("blank", "bored"):
            cover = np.array(list(eyes.lid_cover(dataclasses.replace(face.figure, vertices=face(name))).values()))
            assert np.abs(cover - [2.4, 1.0]).max() < 0.25, (name, cover)


@needs_body
def test_tears_and_lid_edges_stay_where_eyes_stand_close():
    """The edge of the other eye came into the measure of this one, and a red strip stood a centimeter out of the outer corner."""
    if not os.path.exists(model.model_path()):
        pytest.skip("no body model")
    m = model.Model()
    figure = surface.Figure.from_model(m, m.sample_identity(21))              # 57 mm between the eyes
    at = eyes.globes(figure)
    assert np.linalg.norm(at["left"].center - at["right"].center) < 0.058
    between = np.mean([g.center for g in at.values()], axis=0)
    for degrees in (-20, 20):
        a = np.radians(degrees)
        settled, _ = eyes.settle(figure, between + 1.7 * np.array([np.sin(a), -np.cos(a), 0.0]))
        parts = eyes.parts(settled)
        face = expression.Face(m, settled)
        held, _ = face.hold(parts)(face("relaxed"))
        for before, after in zip(parts.sheets, held.sheets):
            if before.material == "lip_film":
                continue
            assert np.linalg.norm(after.vertices - before.vertices, axis=1).max() < 1.5 * MM, (before.name, degrees)
            side = before.name.rsplit("_", 1)[1]
            corner = np.nanmax([lid.root @ at[side].aside for lid in parts.lids if lid.side == side][0])
            assert (after.vertices @ at[side].aside).max() < corner + 3 * MM, (before.name, degrees)


@pytest.fixture(scope="module")
def smiling(body):
    m, people = body
    return expression.Face(m, expression.settle_teeth(people["woman"].figure, 3, look="woman", age=25))


def display(f, v):
    """Free lip edge to biting edge at the middle, in mm, before subdivision."""
    middle = np.abs(v[:, 0] - v[f["upper_lip"], 0].mean()) < .004
    teeth = middle & f["teeth"]
    upper = v[middle & f["upper_lip"], 2].min() - v[teeth & ~f["lower_teeth_and_gums"], 2].min()
    lower = v[teeth & f["lower_teeth_and_gums"], 2].max() - v[middle & f["lower_lip"], 2].max()
    return upper / MM, lower / MM


@needs_body
def test_incisors_at_rest(body):
    for look, face in body[1].items():
        young, old = [expression.settle_teeth(face.figure, 3, look=look, age=y) for y in (25, 70)]
        a, b = [display(f, face.upright(f.vertices)) for f in (young, old)]
        assert abs(a[0] - (3.4 if look == "woman" else 1.9)) < .8
        assert abs(b[0]) < .8 and b[1] > a[1] + 1
        assert sum(a) == pytest.approx(sum(b), abs=.1)                  # the bite stays the same


@needs_body
def test_teeth_and_lids_in_a_laugh(smiling):
    from geosky.people import motion

    face = smiling
    play = motion.Motion(4, [("laugh", .5, {"strength": .9})], {"seed": 3})
    t = np.arange(.5, 2., .005)
    peak = play(t[play.curves(t)["jaw_open"].argmax()]).values
    smile = face({"smile": .8, "upper_lip_up": .35, "jaw_open": .06})
    assert 8 < display(face.figure, face.upright(smile))[0] < 11
    for pose in (peak, "laugh"):
        v = face(pose)
        upper, lower = display(face.figure, face.upright(v))
        assert 10 < upper < 13 and 4 < lower < 7
        assert 3.2 < opening(face, v, "left") < 4.8


@needs_body
def test_inside_of_mouth_stays_inside(smiling):
    face = smiling
    rng = np.random.default_rng(10)
    for i in range(200):
        values = {name: rng.random() ** (1 + i % 3) for name in face.names}
        values["jaw_side"] *= (-1) ** i
        v = face.upright(face(values))
        mouth = expression._Mouth(face.figure, v)
        assert mouth.out(v[mouth.parts])[0].max() <= 0, i


@needs_body
def test_thin_lips_keep_their_red(body):
    """Count only the front of the smooth lips, well inside the color boundary."""
    from geosky.people import motion

    m = body[0]
    f = surface.Figure.from_model(m, traits.design(m, "man", seed=3))
    face = expression.Face(m, expression.settle_teeth(f, 3, look="man"))
    upper, lower = f["upper_lip"], f["lower_lip"]
    center = face.upright(f.vertices)[upper | lower].mean(0)
    x, y, z = (face.upright(f.vertices) - center).T
    patch = (abs(x) < .014) & (abs(z) < .045) & (y < .018)
    used, q = np.unique(f.quads[patch[f.quads].all(1)], return_inverse=True)

    def red(pose):
        v = face.upright(face(pose))
        values = np.column_stack([v, upper, lower])
        p, fine, _ = surface.subdivide(values[used], q.reshape(-1, 4), 3)
        front = surface.vertex_normals(p[:, :3], fine)[:, 1] < 0
        middle = front & (abs(p[:, 0] - center[0]) < .0015)
        return np.array([np.ptp(p[middle & (p[:, k] > .95), 2]) for k in (3, 4)]) / MM

    play = motion.Motion(4, [("laugh", .5, {"strength": .9})], {"seed": 3})
    t = np.arange(.5, 2., .005)
    peak = play(t[play.curves(t)["jaw_open"].argmax()]).values
    minimum = np.maximum(.45 * red("rest"), [3.5, 4.5])
    for pose in ("open_smile", "laugh", peak):
        assert (red(pose) >= minimum).all()
