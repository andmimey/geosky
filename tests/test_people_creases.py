"""Check the fold across the skin and on the model, without Blender."""
import os
from functools import reduce

import numpy as np
import pytest

from geosky.people import creases, expression, model, surface


def test_one_roll_on_the_cheek():
    x = np.linspace(-8, 32, 801)
    for name in ("nasolabial", "marionette"):
        slopes = []
        for turn in (.55, 1., 1.22):
            a = np.column_stack((x, np.ones_like(x), np.full_like(x, turn)))
            h = creases.height({name: a}, np.zeros_like(x)) / surface.MM
            assert not h[x < -2.7 / turn].any()
            assert 8 < x[h.argmax()] < 12 and h.max() > 1
            assert abs(x[h.argmin()]) < 1 and -.31 < h.min() < 0
            assert np.all(np.diff(h[h.argmin():h.argmax()+1]) >= 0)
            assert np.all(np.diff(h[h.argmax():]) <= 0)
            assert not creases.height({name: a}, np.ones_like(x)).any()
            if name == "nasolabial" and turn == 1.:
                assert -h.min() < .1 * h.max()
                assert 15 < np.ptp(x[h > .5 * h.max()]) < 25
            slopes.append(np.diff(h).max())
        assert slopes[0] < slopes[1] < slopes[2]


def test_early_and_late_folds():
    def strength(age, seed, lean=0, sex="woman"):
        return creases.depths(age, lean, seed, sex)["nasolabial"]

    young = np.array([strength(25, i) for i in range(200)])
    old = np.array([strength(70, i) for i in range(200)])
    assert (old >= young).all()
    assert 0 < (young > .55).sum() < 40
    assert 0 < (old < .31).sum() < 20
    assert strength(55, 3, lean=1) > strength(55, 3, sex="man") > strength(55, 3)


@pytest.mark.skipif(not os.path.exists(model.model_path()), reason="needs the body model")
def test_on_face():
    m = model.Model()
    f = surface.Figure.from_model(m)
    places = expression.places(m)
    assert not creases.fields(f, f.vertices, places, {}, creases.CreaseParams())
    params = creases.CreaseParams(depth=1, age=65, seed=3)

    def folds(values, v=f.vertices):
        controls = dict(zip(expression.names(), expression.settle_values(values)))
        return creases.fields(f, v, places, controls, params, mouth_only=True)

    rest = folds("rest")
    assert tuple(rest) == creases.MOUTH
    for field in rest.values():
        assert np.isfinite(field).all()
        assert not field[f["upper_lip"] | f["lower_lip"], 1].any()
        assert field[:, 1].max() > 0
    a = rest["nasolabial"]
    b = folds({"smile_left": 1})["nasolabial"]
    left = f.vertices[:, 0] > .01
    near = left & (abs(a[:, 0]) < 2) & (a[:, 1] > .2)
    assert np.median(b[near, 0] - a[near, 0]) < -.5
    right = f.vertices[:, 0] < -.01
    assert np.array_equal(a[right], b[right])
    assert folds("laugh")["nasolabial"][:, 1].max() > b[:, 1].max() > a[:, 1].max()
    assert folds({"cheek_raise": 1})["nasolabial"][:, 1].max() > a[:, 1].max()
    assert folds({"frown": 1})["marionette"][:, 1].max() > rest["marionette"][:, 1].max()

    for width in (.82, 1.18):
        v = f.vertices * [width, 1, 1]
        x, _, z = ((v - v[places["corner_left"]].mean(0)) / surface.MM).T
        for exp in ("rest", "laugh"):
            d, amount, _ = folds(exp, v)["nasolabial"].T
            # Fit the zero crossing in a small patch level with the corner.
            rows = (abs(z) < 6) & (abs(x-12) < 7) & (amount > 0)
            design = np.column_stack((x[rows], z[rows], np.ones(rows.sum())))
            slope, _, intercept = np.linalg.lstsq(design, d[rows], rcond=None)[0]
            assert 10 < -intercept / slope < 15
        fields = folds("rest", v)
        d, amount, _ = fields["marionette"].T
        rows = (abs(d) < 3) & (amount > .2) & (x > 0)
        assert 12 < -z[rows].min() < 20
        h = creases.height(fields, (f["upper_lip"] | f["lower_lip"]).astype(float))
        assert not h[f["upper_lip"] | f["lower_lip"]].any()
        pit = (abs(d) < 1) & (z < -3) & (z > -8) & (x > 0)
        assert h[pit].min() < -.04 * surface.MM


def test_material_matches_clay():
    x = np.linspace(-10, 25, 250)
    lips = np.linspace(0, .45, len(x))
    fields = {name: np.column_stack((x, np.ones_like(x), np.ones_like(x)))
              for name in creases.FOLDS}

    fields["nasolabial"][:, 2] = np.linspace(.45, 1.2, len(x))

    class Graph:
        def math(self, op, x):
            assert op == "ABSOLUTE"
            return abs(x)

        ramp = staticmethod(surface.step)

        def attr(self, key, kind):
            assert kind == "Vector"
            return fields[key.removeprefix("fold_")]

        def xyz(self, v):
            return v.T

        def mul(self, *terms):
            return reduce(np.multiply, terms)

        def add(self, *terms):
            return sum(terms)

    assert np.allclose(creases.shader(Graph(), fields, lips), creases.height(fields, lips))


def test_taper_and_fullness():
    """Sample a vertical strip on both cheeks, from above the wing to the jaw."""
    z = np.linspace(40, -32, 721)
    strip = np.column_stack((np.full_like(z, 29.), np.zeros_like(z), z))
    v = np.vstack(([[0, 0, 0], [22, 0, 30], [-22, 0, 30], [24, 0, 0], [-24, 0, 0]],
                   strip, strip * [-1, 1, 1])) * surface.MM
    places = {key: [i] for i, key in enumerate(("lower_lip", "nostril_left", "nostril_right",
                                               "corner_left", "corner_right"))}
    f = dict(skin_exterior=np.ones(len(v), bool), upper_lip=np.zeros(len(v), bool),
             lower_lip=np.zeros(len(v), bool))

    def cheeks(age, lean, offset=0, sharpness=None):
        params = creases.CreaseParams(depth=1, age=age, lean=lean, seed=3, sharpness=sharpness)
        points = v.copy()
        points[5:, 0] += np.sign(points[5:, 0]) * offset * surface.MM
        fields = creases.fields(f, points, places, {}, params, mouth_only=True)
        return [fields[key][5:].reshape(2, len(z), 3) for key in creases.MOUTH[:2]]

    nose, lower = cheeks(55, 0)
    for side, outside in zip(nose, cheeks(55, 0, 1)[0]):
        d, amount, turn = side.T
        assert 25 < z[amount.argmax()] < 34
        assert not amount[z <= 0].any()
        assert turn[z == 25] > turn[z == 8]
        path = 29 - d / (outside[:, 0] - d)
        assert path[z == 19] > (path[z == 38] + path[z == 0]) / 2 + 2
    for pair in (nose, lower):
        assert not np.allclose(pair[0, :, 0], pair[1, :, 0])
        assert pair[0, :, 1].max() != pair[1, :, 1].max()
    assert cheeks(80, 0)[0][0, z < 0, 1].max() > .1
    # Even at full sharpness the tuck starts softly and bends back in.
    nose, lower = cheeks(80, 0, sharpness=1)
    for high, low, corner in zip(nose, lower, cheeks(80, 0, -4, sharpness=1)[1]):
        d, amount, turn = low.T
        path = 29 - d
        assert path[z == -12] > path[z == -22] + 1
        assert path[z == -12] > path[z == -2] + 3
        assert corner[z == -1, 1] < .25 * amount.max()
        assert amount[(z < -9) & (z > -15)].min() < .55 * amount.max()
        assert turn.max() < high[:, 2].max()
    for full, lean in zip(cheeks(55, -.5), cheeks(55, 1)):
        assert full[0, :, 2].max() < lean[0, :, 2].max()
        assert z[full[0, :, 1] > 0].min() > z[lean[0, :, 1] > 0].min()


def test_sharp_cut_leaves_the_cheek_alone():
    x = np.linspace(-4, 25, 2901)
    widths = []
    for turn in (.55, .885, 1.22):
        a = np.column_stack((x, np.ones_like(x), np.full_like(x, turn)))
        h = creases.height({"nasolabial": a}, np.zeros_like(x)) / surface.MM
        widths.append(np.ptp(x[h < .5*h.min()]))
        if len(widths) == 1:
            cheek = h[x > 2]
        assert np.array_equal(h[x > 2], cheek)
    assert widths[0] > widths[1] > widths[2] and .15 < widths[2] < .35


@pytest.mark.skipif(not os.path.exists(model.model_path()), reason="needs the body model")
def test_expression_deepens_local_folds():
    m = model.Model()
    f = surface.Figure.from_model(m)
    params = creases.CreaseParams(depth=1, age=70)
    def folds(**controls):
        return creases.fields(f, f.vertices, expression.places(m), controls, params)

    rest = folds()
    assert set(rest) == set(creases.FOLDS)
    params.sharpness = 1.
    sharp = folds()
    for i in range(3):
        key = "forehead_" + str(i)
        assert np.array_equal(rest[key], sharp[key])
    params.sharpness = None
    for a in rest.values():
        assert np.isfinite(a).all() and a[abs(a[:, 0]) < 3, 1].max() > 0
    for key, control in (("crow_1", "smile_left"), ("crow_2", "squint"), ("lid", "cheek_raise"),
                         ("brow", "brow_lower"), ("forehead_1", "brow_inner_up"), ("lip_1", "pucker")):
        assert folds(**{control: 1})[key][:, 1].sum() > rest[key][:, 1].sum()


def test_first_lines_at_middle_age():
    def scale(years, key):
        d = creases.depths(years, 0, 3, "woman")
        return d[key] * d["strength"]

    assert scale(30, "crow") < .01
    assert scale(45, "crow") > .05
    assert .5 < scale(45, "nasolabial") < scale(65, "nasolabial")
    assert scale(85, "brow") < .12


def test_walls_meet_at_an_edge_and_the_cheek_turns_over():
    x = np.linspace(-2., 2., 4001)
    for name, depth in (("nasolabial", 2.7), ("marionette", 2.7), ("chin", .6), ("brow", .16)):
        a = np.column_stack((x, np.full_like(x, depth), np.full_like(x, 1.22)))
        h = creases.height({name: a}, np.zeros_like(x)) / surface.MM
        left, right = np.diff(h[1999:2002]) / .001
        assert left < -.5*depth and right > .5*depth
        if name == "nasolabial":
            assert 1 < np.ptp(x[h < 0]) < 2
            assert -.85 < h.min() < -.6
    moved = x - creases.overhang(x, 2.7, 1.22) / surface.MM
    assert -.5 < np.diff(moved).min() / .001 < 0
    assert not creases.overhang(x, 1., 1.22).any()
    assert not creases.overhang(x, 2.7, .885).any()


def test_smile_draws_the_cheek_tight():
    """Across a young cheek halfway down the fold and level with the corner."""
    x = np.linspace(14, 50, 721)
    strip = np.column_stack([x, x*0, x*0])
    v = np.vstack(([[0, 0, 0], [22, 0, 30], [-22, 0, 30], [27, 0, 0], [-27, 0, 0]],
                   strip + [0, 0, 18], strip)) * surface.MM
    places = {key: [i] for i, key in enumerate(("lower_lip", "nostril_left", "nostril_right",
                                               "corner_left", "corner_right"))}
    f = dict(skin_exterior=np.ones(len(v), bool), upper_lip=np.zeros(len(v), bool),
             lower_lip=np.zeros(len(v), bool))
    p = creases.CreaseParams(age=25, seed=3, depth=1)

    def fold(smile):
        controls = {"smile_left": smile, "cheek_raise": smile}
        a = creases.fields(f, v, places, controls, p, mouth_only=True)["nasolabial"]
        return np.split(a[5:], 2)

    still, _ = fold(0)
    peak, end = fold(.95)
    assert 8 < np.interp(0, end[:, 0], x) - 27 < 15
    height = lambda a: creases.height({"nasolabial": a}, x*0) / surface.MM
    h = height(peak)
    assert h.min() < height(still).min() - .06
    assert 1 < np.ptp(x[h < 0]) < 2
    assert x[h.argmax()] > x[h.argmin()] + 5
    assert h.max() > .6
