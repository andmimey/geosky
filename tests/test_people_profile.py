"""Faces are no flat plates: what the looks ask for leaves a profile, and faces of different width. No Blender needed."""
import os

import numpy as np
import pytest

from geosky.people import model, population, traits

MM = 0.001
pytestmark = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")


@pytest.fixture(scope="module")
def body():
    return model.Model()


def places(m):
    """Vertices in the middle of the face: glabella, below the nose, front of the chin; and the marks of the cheeks."""
    v, g = m.template, lambda name: m.group(name) > 0
    mid = np.abs(v[:, 0]) < 0.004
    eyes = v[g("pupils"), 2].mean()
    front = lambda pick: int(np.flatnonzero(pick)[np.argmin(v[pick, 1])])
    nose = np.flatnonzero(g("nose_region") & mid)
    brow = g("skin_exterior") & mid & (np.abs(v[:, 2] - eyes - 0.015) < 0.003) & (v[:, 1] < v[g("pupils"), 1].mean() + 0.02)
    return front(brow), int(nose[np.argmin(v[nose, 2])]), front(g("chin_region") & mid), [int(p[0]) for p, _, _ in traits.landmarks(m)["cheek_width"]]


def convexity(v, brow, base, chin):
    """Degrees that the line glabella - below the nose - chin is short of straight."""
    up, down = v[brow, 1:] - v[base, 1:], v[base, 1:] - v[chin, 1:]
    return np.degrees(np.arctan2(up[0], up[1]) - np.arctan2(down[0], down[1]))


def test_faces_have_a_profile_and_differ_in_width(body):
    """Convexity, the angle glabella - below the nose - chin short of a straight line: about 13 degrees between the mean landmarks of 2208 women and 1774 men
    of the US Army in 1988, 9 in the average of the body model. The looks once had 4 to 5, and cheeks of one width to half a millimeter; Zhuang and others
    find a spread of 6.5 mm in women and 6.9 in men."""
    brow, base, chin, cheeks = places(body)
    for look in traits.LOOKS:
        bend, wide = [], []
        for seed in range(40):
            v, _ = body.shape(traits.design(body, look, seed=seed))
            bend.append(convexity(v, brow, base, chin))
            wide.append((v[cheeks[0], 0] - v[cheeks[1], 0]) / MM)
        print(look, np.round([np.mean(bend), np.std(bend), np.mean(wide), np.std(wide)], 1))
        assert np.mean(bend) > 7.5 and np.std(bend) < 7 and np.std(wide) > 2.5


def test_asking_for_one_trait_leaves_the_luck_of_the_others():
    plain, asked = traits.settled(traits.LOOKS["man"], 3), traits.settled({**traits.LOOKS["man"], "cheek_width": 1.0}, 3)
    assert asked.pop("cheek_width") == 1.0 and plain.pop("cheek_width") != 1.0 and asked == plain


def test_the_population_has_a_profile_too(body, monkeypatch):
    brow, base, chin, _ = places(body)
    mean = lambda sex: np.mean([convexity(body.shape(population.draw(body, {"sex": sex}, seed=s).identity)[0], brow, base, chin) for s in range(20)])
    now = {sex: mean(sex) for sex in ("woman", "man")}
    monkeypatch.setattr(population, "MIDFACE", (0.0, 1.0))
    for sex, value in now.items():
        print(sex, round(value, 1), "without", round(mean(sex), 1))
        assert value > 9.0 and value > mean(sex) + 2.0


def test_features_have_room_to_differ_on_faces_of_one_width(body):
    """Hold the jaw and cheeks still. Measure the two eyes, nose, ears and lips in millimeters."""
    marks = traits.landmarks(body)
    names = ("eye_distance", "eye_width", "eye_tilt", "nose_bend", "ear_length", "lip_balance")
    for look in traits.LOOKS.values():
        wanted = {**look, "cheek_width": -0.8, "jaw_width": -1.0}
        samples = []
        for seed in range(24):
            v = body.shape(traits.design(body, wanted, seed))[0] / MM
            samples.append([sum(s * v[p, a].mean() for p, a, s in marks[name]) for name in names])
        spread = np.std(samples, axis=0)
        assert np.all(spread > [1.5, 0.4, 0.5, 0.4, 2, 0.8]), spread
        assert np.all(spread < [3.5, 1, 1.3, 1, 4, 2]), spread


def test_a_named_spacing_or_lip_wins_over_the_look(body):
    for asked in ({"eye_spacing": -0.6, "upper_lip": 0.5}, {"lip_balance": -1, "ear_length": 1},
                  {"eye_distance": 0.1, "eye_spacing": 0.6, "upper_lip": 0.2, "lower_lip": 0.4}):
        person = traits.design(body, {**traits.LOOKS["woman"], **asked}, seed=4)
        got = traits.measure(body, person)
        for name, value in asked.items():
            assert abs(got[name][1] - value) < 0.02
