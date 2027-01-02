"""Faces over time: the timing of blinks, looks, smiles and laughs, and small movements of a posed body. No Blender needed."""

import os

import numpy as np
import pytest

from geosky.people import age, expression, eyes, hand_pose, model, motion, surface, traits

needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body model is not here: geosky.people.fetch()")
MM = 0.001
FINE = np.arange(0, 8, 0.001)
FILM = [("blink", 0.85), ("look", 1.75, {"to": [-9, -2], "hold": 0.95}), ("smile", 3.1, {"hold": 1.0}), ("laugh", 3.95)]


def play(seed=3, acts=FILM, seconds=8.0, **params):
    return motion.Motion(seconds, acts, motion.MotionParams(seed=seed, **params))


def spans(on, t):
    """Start and end of every stretch of time in which ``on`` holds."""
    edge = np.flatnonzero(np.diff(np.r_[False, on, False].astype(int)))
    return [(t[a], t[b - 1]) for a, b in zip(edge[::2], edge[1::2])]


# ---------------------------------------------------------------- all of it
@pytest.mark.parametrize("seed", range(8))
def test_nothing_leaves_its_range(seed):
    f = play(seed, FILM + [("amused", 7.0)], glances=10, wander=3, drift=3, fidget=3, uneven=3, breath=3)
    c = f.curves(FINE)
    for name in expression.names():
        assert (-1 if name == "jaw_side" else 0) <= c[name].min() and c[name].max() <= 1, name
    assert np.abs([c["gaze_left"], c["gaze_up"]]).max() <= motion.EYES_TURN
    assert all(np.isfinite(x).all() for x in c.values())
    expression.settle_values(f(2.0).values)                              # takes every name


def test_the_same_seed_is_the_same_film_in_any_order():
    a, b = play(), play()
    late, early = a(6.1), a(0.4)
    assert b(0.4) == early and b(6.1) == late
    assert play(seed=4)(0.4) != early
    c = a.curves([0.4, 6.1])
    assert c["yaw"][1] == pytest.approx(late.body["yaw"], abs=1e-12)


def test_it_moves_without_jerks():
    c = play().curves(FINE)
    for name, most in {"smile_left": 4, "cheek_raise": 4, "squint": 4, "jaw_open": 6, "upper_lip_up": 4, "yaw": 25, "pitch": 40, "roll": 25, "lean": 25, "shoulders": 90,
                       "breath": 14, "blink_left": 32, "gaze_left": 500}.items():         # units a second; blinks and eyes are fast in life too
        speed = np.diff(c[name]) / 0.001
        assert np.abs(speed).max() < most, (name, np.abs(speed).max())
        assert np.abs(np.diff(speed)).max() < 0.12 * most, name            # and no corner where one curve hands over to the next


def test_unknown_acts_are_told():
    with pytest.raises(ValueError, match="no act 'sneeze'"):
        play(acts=[("sneeze", 1)])
    with pytest.raises(ValueError, match="smile has no size"):
        play(acts=[("smile", 1, {"size": 2})])


# ---------------------------------------------------------------- blinks
@pytest.mark.parametrize("seed", range(6))
def test_a_blink_falls_fast_stays_shut_briefly_and_opens_slowly(seed):
    f = play(seed, [("blink", 1.0)], 3.0, blink_rate=0)
    t = np.arange(0, 3, 0.0005)
    lid = f.curves(t)["blink_left"]
    assert lid.max() == pytest.approx(1, abs=1e-6)
    top = t[lid.argmax()]
    down = top - t[lid > 0.05].min()
    up = t[lid > 0.05].max() - top
    assert 0.045 < down < 0.110 and 0.10 < up < 0.33 and up > 1.6 * down
    (a, b), = spans(lid > 0.999, t)
    assert b - a < 0.050                                                 # shut for 10 to 50 ms at most
    (a, b), = spans(lid > 0.98 * motion.LOOKS_SHUT, t)
    assert b - a < 0.085                                                 # what looks shut: never three pictures at 24 a second


def test_a_film_shows_every_full_blink_shut_once_and_hardly_ever_longer():
    for seed in range(6):
        f = play(seed, [], 60.0, fps=24)
        lid = f.curves(np.arange(0, 60 * 24) / 24)["blink_left"]
        full = [b for b in f.blinks if b["depth"] == 1 and 0.2 < b["start"] < 59]
        assert len(full) >= 3
        for b in full:
            near = lid[int(b["start"] * 24):int(b["start"] * 24) + 12]
            assert near.max() > 0.98 and (near > 0.95 * motion.LOOKS_SHUT).sum() <= 2


def test_blinks_come_as_often_as_asked_and_not_evenly():
    f = play(1, [], 600.0)
    starts = np.array([b["start"] for b in f.blinks])
    assert 11 < len(starts) / 10 < 21
    gaps = np.diff(starts)
    assert gaps.min() > 0.4 and gaps.std() > 0.35 * gaps.mean()
    assert 0.05 < np.mean([b["depth"] < 1 for b in f.blinks]) < 0.3
    assert not play(1, [], 60.0, blink_rate=0).blinks


def test_brows_and_mouth_do_not_jump_with_a_blink():
    a, b = (play(3, [("blink", 1.0)] if k else [], 3.0, blink_rate=0).curves(FINE[:3000]) for k in (0, 1))
    assert all(np.array_equal(a[n], b[n]) for n in a if not n.startswith("blink"))


# ---------------------------------------------------------------- eyes and head
def test_the_eyes_jump_and_the_head_follows():
    c = play(3, [("look", 1.0, {"to": [12, 0], "hold": None})], 3.0, blink_rate=0, wander=0, drift=0, fidget=0).curves(FINE[:3000])
    half = lambda x: FINE[np.argmax(x > 0.5 * x[-1])]
    where = c["gaze_left"] + c["yaw"]
    assert half(where) < 1.03 and 1.12 < half(c["yaw"]) < 1.45
    assert where[-1] == pytest.approx(12, abs=1.6) and 3 < c["yaw"][-1] < 6


def test_eyes_stay_on_you_while_the_head_moves():
    c = play(3, [("laugh", 1.0)], 5.0, wander=0).curves(FINE[:5000])
    assert np.ptp(c["pitch"]) > 4
    assert np.ptp(c["pitch"] + c["gaze_up"]) < 0.12 * np.ptp(c["pitch"])


def test_a_face_at_rest_is_never_a_photograph():
    c = play(3, [], 10.0).curves(np.arange(0, 10, 0.5))
    for name in ("yaw", "pitch", "roll", "breath", "smile_left", "gaze_left"):
        assert np.abs(np.diff(c[name])).max() > 0.001, name
    assert max(np.ptp(c[n]) for n in ("yaw", "pitch", "roll")) < 4        # and hardly noticed
    assert np.ptp(c["smile_left"]) < 0.15


# ---------------------------------------------------------------- smiles and laughs
def test_a_smile_rises_lingers_and_goes_slowly():
    c = play(3, [("smile", 1.0, {"strength": 0.6})], 8.0, fidget=0).curves(FINE)
    x = (c["smile_left"] - c["smile_left"][0]) / np.ptp(c["smile_left"])
    up = FINE[np.argmax(x > 0.90)] - FINE[np.argmax(x > 0.05)]
    down = FINE[len(x) - 1 - np.argmax(x[::-1] > 0.05)] - FINE[len(x) - 1 - np.argmax(x[::-1] > 0.90)]
    assert 0.30 < up < 0.85 and down > 1.5 * up
    begins = {n: FINE[np.argmax(c[n] - c[n][0] > 0.5 * np.ptp(c[n]))] for n in ("smile_left", "cheek_raise", "squint")}
    assert begins["smile_left"] + 0.03 < begins["cheek_raise"] < begins["squint"]          # the eyes join last
    assert c["jaw_open"].max() == 0 and c["upper_lip_up"].max() == 0


@pytest.mark.parametrize("seed", range(4))
def test_a_laugh_comes_in_pushes_that_die_away(seed):
    f = play(seed, [("laugh", 1.0, {"bursts": 6, "again": 0})], 8.0, fidget=0)
    jaw = f.curves(FINE)["jaw_open"]
    tops = np.flatnonzero((jaw[1:-1] > jaw[:-2]) & (jaw[1:-1] >= jaw[2:]) & (jaw[1:-1] > 0.03)) + 1
    assert 4 <= len(tops) <= 7
    assert 3.4 < 1 / np.diff(FINE[tops]).mean() < 5.7                    # 4.6 a second, spread 1.1
    assert jaw[tops[-1]] < 0.75 * jaw[tops].max()


def test_the_parts_of_a_laugh_have_their_own_time():
    f = play(3, [("laugh", 1.0)], 8.0, fidget=0, drift=0)
    c = f.curves(FINE)
    last = lambda n: FINE[np.flatnonzero(np.abs(c[n] - c[n][-1]) > 0.2 * np.ptp(c[n])).max()]
    assert last("jaw_open") + 0.3 < last("smile_left")                   # the smile stays behind
    assert c["squint"].max() > 0.4 and c["cheek_raise"].max() > 0.75     # the eyes take part
    peaks = {round(float(FINE[np.argmax(np.abs(c[n] - c[n][0]))]), 2) for n in ("jaw_open", "cheek_raise", "pitch", "breath")}
    assert len(peaks) >= 3
    held = c["jaw_open"][(FINE > 1.3) & (FINE < 2.2)]
    assert np.ptp(held) > 0.3 * held.max()                               # not one pose held still


def test_left_and_right_differ_a_little():
    c = play(3, [("smile", 1.0)], 4.0).curves(FINE[:4000])
    apart = np.abs(c["smile_left"] - c["smile_right"]).max()
    assert 0.01 < apart < 0.15
    even = play(3, [("smile", 1.0)], 4.0, uneven=0, fidget=0).curves(FINE[:4000])
    assert np.array_equal(even["smile_left"], even["smile_right"]) and np.array_equal(even["blink_left"], even["blink_right"])


# ---------------------------------------------------------------- on the body
@pytest.fixture(scope="module")
def woman():
    if not os.path.exists(model.model_path()):
        pytest.skip("no body model")
    m = model.Model()
    identity = traits.design(m, "woman", seed=3)
    turns = hand_pose.standing(m, identity, weight="right")
    figure = surface.Figure.from_model(m, identity, rotations=turns)
    figure.vertices[:, 2] += 0.03                                        # on a step
    figure, _ = eyes.settle(figure, figure.vertices[figure["nose_region"]].mean(0) + [0.4, -1.6, 0.0])
    return m, figure, expression.Face(m, figure), motion.Carrier(m, identity, turns, figure)


@needs_body
def test_the_body_goes_where_it_is_told(woman):
    m, figure, _, carrier = woman
    v = figure.vertices
    assert np.abs(carrier.at({})(v) - v).max() < 1e-5
    chin = lambda **body: 1000 * (carrier.at(body)(v) - v)[figure["chin_region"]].mean(0)
    assert chin(pitch=5)[2] > 5 and chin(yaw=5)[0] > 5
    top = v[:, 2] > v[:, 2].max() - 0.02
    assert 1000 * (carrier.at({"roll": 5})(v) - v)[top].mean(0)[0] > 5
    up = carrier.at({"shoulders": 5})(v) - v
    arm = np.linalg.norm(figure.rest - m.shape(None)[1][m.J["left_arm"]], axis=1) < 0.06
    assert 2 < 1000 * up[arm, 2].mean() < 7 and np.abs(up[figure["hockey_mask"]]).max() < 0.5 * MM
    breath = carrier.at({"breath": 1})(v) - v
    assert 1.5 < 1000 * np.linalg.norm(breath, axis=1).max() < 6 and np.abs(breath[figure["hockey_mask"]]).max() < 0.5 * MM
    assert np.abs(breath[v[:, 2] < 0.5]).max() < 1e-6


@needs_body
def test_hair_and_eyes_go_with_the_head(woman):
    _, figure, _, carrier = woman
    moved = carrier.at({"pitch": 6, "yaw": -5, "roll": 4, "lean": 3, "shoulders": 4, "breath": 1})
    for part in ("forehead_region", "eyes"):
        p = figure.vertices[figure[part]]
        assert np.linalg.norm(moved(figure.vertices)[figure[part]] - moved.head(p), axis=1).max() < 0.1 * MM, part


@needs_body
def test_a_turned_eye_takes_the_lids_along_and_stays_behind_them(woman):
    _, figure, face, _ = woman
    rest = face("relaxed")
    assert np.array_equal(face("relaxed", gaze=(0, 0)), rest)
    at = expression.places(face.model)
    for gaze in ((8, 0), (0, -10), (-6, 8)):
        v = face("relaxed", gaze=gaze)
        for side, lids in face.lids.items():
            pupil = figure["pupils"] & figure[side + "_eye"] & figure["eye_interiors"]
            look = lambda w: surface.unit(face.upright(w)[pupil].mean(0) - lids.globe.center)
            assert np.degrees(np.arccos(look(v) @ look(rest))) == pytest.approx(np.hypot(*gaze), abs=0.8)
            p = lids.globe.local(face.upright(v)[face.rows][lids.near])
            turned = ((lids.globe.forward @ expression._gaze(*gaze)) @ lids.axes).astype(np.float32)
            q = lids.globe.local(face.upright(rest)[face.rows][lids.near])
            before, after = np.linalg.norm(q, axis=1) - lids.shell(q), np.linalg.norm(p, axis=1) - lids.shell(p, turned)
            on = (before > -0.3 * MM) & (before < 1.0 * MM)
            assert (after - before)[on].min() > -0.25 * MM
            lift = 1000 * (v - rest)[at["upper_lid_" + side], 2].mean()
            assert abs(lift) < 0.6 if gaze[1] == 0 else 0.4 < lift / np.radians(gaze[1]) / (1000 * lids.R) < 1.0


def in_sight(face, vertices, side, below):
    """How many points of the eye, 0.3 mm apart, someone in front sees past the smooth skin, looking up from ``below`` degrees under."""
    globe, f = face.lids[side].globe, face.figure
    v = face.upright(vertices)
    away = np.linalg.norm(v - globe.center, axis=1)[f.quads].max(1)
    def fine(faces, levels):
        used, quads = np.unique(f.quads[faces], return_inverse=True)
        p, quads = surface.subdivide(v[used], quads.reshape(-1, 4), levels)[:2]
        return globe.local(p), quads
    skin, quads = fine(f.faces("skin") & (away < 0.022), 2)
    rest, more = fine(f.faces("skin") & (away >= 0.019) & (away < 0.060), 0)         # brow, nose and cheek only stand in the way
    skin, quads = np.concatenate([skin, rest]), np.concatenate([quads, more + len(skin)])
    eye = fine(f.faces("eye_exteriors") & globe.mask[f.quads].all(1), 3)[0]
    eye = eye[(eye[:, 2] > 0.3 * globe.radius) & (eye[:, 1] < 4 * MM) & (eye[:, 1] > -8 * MM)]
    b = np.radians(below)
    turn = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])                 # to aside, up and toward the one who looks
    skin, eye = skin @ turn.T, eye @ turn.T
    corners = skin[np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])]
    a, b, c = corners[((corners.max(1) >= eye.min(0)) & (corners.min(1) <= [*eye[:, :2].max(0), np.inf])).all(1)].transpose(1, 0, 2)
    cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    area = cross(b - a, c - a)
    left, right = np.minimum(np.minimum(a, b), c)[:, 0], np.maximum(np.maximum(a, b), c)[:, 0]
    seen = 0
    for x in np.arange(eye[:, 0].min(), eye[:, 0].max() + MM, MM):       # by strips 1 mm wide
        k = (np.abs(area) > 1e-15) & (right >= x) & (left <= x + MM)
        p = eye[(eye[:, 0] >= x) & (eye[:, 0] < x + MM)][:, None]
        s, t = cross(p - a[k], (c - a)[k]) / area[k], cross((b - a)[k], p - a[k]) / area[k]
        on = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
        seen += np.sum(~np.any(on & (a[k, 2] + s * (b - a)[k, 2] + t * (c - a)[k, 2] > p[..., 2]), axis=1))
    return seen


@needs_body
@pytest.mark.parametrize("look, seed", [("woman", 3), ("man", 2)])
@pytest.mark.parametrize("years", [25, 85])
def test_a_blink_shuts_wherever_the_eye_looks(look, seed, years):
    m = model.Model()
    identity = traits.design(m, look, seed=seed)
    figure = age.sag(surface.Figure.from_model(m, age.older(m, identity, years)), years)
    params = eyes.EyeParams.from_dict(age.settings(years, look, seed)["eyes"])
    face = expression.Face(m, eyes.settle(figure, figure.vertices[figure["nose_region"]].mean(0) + [0.4, -1.6, 0.0], params)[0])
    for side, lids in face.lids.items():
        assert in_sight(face, face("relaxed"), side, 0) > 300             # it does see an open eye
        patch = expression._Patch(face.figure, lids.globe)
        patch.ends = lids.grid[0], lids.grid[-1]
        top = np.zeros(len(face.rows))
        top[lids.near] = np.where(lids.top, 1.0, -1.0)
        for gaze in ((0, 16), (0, -16), (10, 0), (-10, 0), (8, 8), (-8, 8), (8, -8), (-8, -8)):
            v = face({"blink": 1}, gaze=gaze)
            assert patch.gap(face.upright(v), face.rows, top, look=(lids.globe.forward @ expression._gaze(*gaze)) @ lids.axes) < 0.1, (side, gaze)
            assert in_sight(face, v, side, 0) == in_sight(face, v, side, 25) == 0, (side, gaze)


def test_first_jaw_opening_takes_six_frames():
    film = play(3, [("laugh", 3.95, {"strength": .9, "bursts": 5})])
    jaw = film.curves(np.arange(94, 108) / 24)["jaw_open"]
    assert np.all(np.diff(jaw[:7]) > 0)
    assert jaw[0] < .01 and jaw[6] > .15
    assert np.diff(jaw[:7]).max() < .08
    assert jaw[10] - jaw[8] > .18


def test_only_the_jaw_follows_each_burst():
    play_laugh = play(3, [("laugh", 1., {"strength": .9})], fidget=0)
    curves = play_laugh.curves(np.arange(1.5, 1.84, .005))
    assert np.ptp(curves["jaw_open"]) > .17
    for name in ("upper_lip_up", "cheek_raise", "smile_left", "smile_right", "squint"):
        assert np.ptp(curves[name]) < .025, name


def test_brows_lead_a_smile_and_relax_between_acts():
    t = np.arange(0, 5, .005)
    acts = [("smile", 1.), ("laugh", 2.)]
    f = play(3, acts)
    c = f.curves(t)
    left, right = (c["brow_outer_up_" + side] for side in ("left", "right"))
    assert np.ptp(left[t < 1]) == 0 and left[380] == left[0]
    assert .35 < left[240] - left[0] < .47
    assert .005 < abs(t[(left > .1).argmax()] - t[(right > .1).argmax()]) < .05
    assert abs(left[240] - right[240]) > .03
    assert left[435] > left[0] + .3 and c["brow_lower"][520] > .15
    assert left[np.searchsorted(t, f.laughs[0]["first"] + .2)] > left[0] + .2
    quiet = play(3, acts, brows=0).curves(t)
    for k in c:
        if k.startswith("brow"):
            assert np.ptp(quiet[k]) == 0
        else:
            assert np.array_equal(c[k], quiet[k])


def test_brows_follow_a_glance_or_a_word():
    acts = [("look", 1., {"to": [0, 10]}), ("thought", 3.), ("question", 5.), ("emphasis", 7.)]
    c = play(3, acts, uneven=0).curves([0, 1.2, 3.4, 5.3, 7.17])
    left = c["brow_outer_up_left"]
    assert np.array_equal(left, c["brow_outer_up_right"])
    assert left[3] > left[4] > left[1] > left[0] and c["brow_lower"][2] > .2
