"""The two lips seen together, looking straight at a closed mouth."""
import os
from dataclasses import replace

import numpy as np
import pytest

from geosky.people import expression, features, model, population, surface, traits


def test_asked_for_lips_keep_their_shape():
    for part in ("upper_lip", "lower_lip"):
        assert not features.draw(24, given={part: 0}).fit_lips
        assert not features.draw(24, sculpt={part: 0}).fit_lips


def profile(fig, vertices):
    """Follow the centre column of each lip. Where they overlap, count only the nearer one."""
    middle = abs(vertices[:, 0] - vertices[fig["upper_lip"], 0].mean()) < .0015
    up, low = [vertices[fig[name] & middle, 1:] / surface.MM for name in ("upper_lip", "lower_lip")]
    z = np.arange(low[:, 1].min(), up[:, 1].max(), .05)

    def depth(points):
        y, h = points[points[:, 1].argsort()].T
        return np.interp(z, h, y, left=np.inf, right=np.inf)

    a, b = depth(up), depth(low)
    return .05 * (a < b).sum(), .05 * (b < a).sum(), b.min() - a.min()


@pytest.mark.skipif(not os.path.exists(model.model_path()), reason="no body model")
def test_lips_share_the_height_and_keep_the_upper_edge():
    m = model.Model()
    for look, seed, mix in (("woman", 24, False), ("man", 27, False), ("woman", 6, True), ("man", 15, True)):
        if mix:
            who = population.draw(m, dict(sex=look, age=25), seed)
            identity, details = who.identity, who.features()
        else:
            identity = traits.design(m, look, seed)
            details = features.draw(traits.face_seed(look, seed))
        f = features.shape(m, surface.Figure.from_model(m, identity), details)
        upper, lower, lead = profile(f, f.vertices)
        assert 0 < lead < 3 and .5 < upper / lower < 1, (look, seed, upper, lower, lead)
        if seed == 24:
            face = expression.Face(m, expression.settle_teeth(f, seed, look=look))
            places = expression.places(m)
            rise = (face("slight_smile") - face("rest"))[:, 2] / surface.MM
            for side in ("left", "right"):
                assert .5 < rise[places["cheek_" + side]].mean() < 1.6
                assert .4 < rise[places["lower_lid_" + side]].mean() < 1.2
            for pose in ("relaxed", "slight_smile"):
                assert profile(f, face(pose))[0] >= .85 * upper
            plain = surface.Figure.from_model(m, identity)
            base = features.shape(m, plain, replace(details, fit_lips=0))
            before = expression.Face(m, expression.settle_teeth(base, seed, look=look))
            lips = f["upper_lip"] | f["lower_lip"]
            for pose in ("laugh", "open_smile"):
                pull = (face(pose) - face("rest")) - (before(pose) - before("rest"))
                assert np.linalg.norm(pull[lips], axis=1).max() < .5 * surface.MM


@pytest.mark.skipif(not os.path.exists(model.model_path()), reason="no body model")
def test_both_lips_follow_the_dip_and_the_hollows():
    m = model.Model()
    f = surface.Figure.from_model(m, traits.design(m, "woman", 24))
    depths = []
    for seed in (24, 25):
        row, shift = expression._contact(f, f.vertices, seed)
        x, dz = f.vertices[row, 0] / surface.MM, shift[:, 2] / surface.MM
        dips = []
        for name in ("upper_lip", "lower_lip"):
            lip = f[name][row]
            dips.append(dz[lip & (abs(x) < 2)].min())
            for side in (-1, 1):
                assert dz[lip & (side * x > 4) & (side * x < 9)].max() > 0
        assert abs(dips[0] - dips[1]) < .15 and max(dips) < -.25
        depths.append(dips[0])
    assert abs(depths[0] - depths[1]) > .1
