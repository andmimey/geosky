"""Faces are no flat plates: what the looks ask for leaves a profile, and faces of different width. No Blender needed."""
import os

import numpy as np
import pytest

from geosky.people import model, traits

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


def test_faces_have_a_profile_and_differ_in_width(body):
    """Convexity, the angle glabella - below the nose - chin short of a straight line: about 13 degrees between the mean landmarks of 2208 women and 1774 men
    of the US Army in 1988, 9 in the average of the body model. The looks once had 4 to 5, and cheeks of one width to half a millimeter; Zhuang and others
    find a spread of 6.5 mm in women and 6.9 in men."""
    brow, base, chin, cheeks = places(body)
    for look in traits.LOOKS:
        bend, wide = [], []
        for seed in range(40):
            v, _ = body.shape(traits.design(body, look, seed=seed))
            up, down = v[brow, 1:] - v[base, 1:], v[base, 1:] - v[chin, 1:]
            bend.append(np.degrees(np.arctan2(up[0], up[1]) - np.arctan2(down[0], down[1])))
            wide.append((v[cheeks[0], 0] - v[cheeks[1], 0]) / MM)
        print(look, np.round([np.mean(bend), np.std(bend), np.mean(wide), np.std(wide)], 1))
        assert np.mean(bend) > 7.5 and np.std(bend) < 7 and np.std(wide) > 2.5


def test_asking_for_one_trait_leaves_the_luck_of_the_others():
    plain, asked = traits.settled(traits.LOOKS["man"], 3), traits.settled({**traits.LOOKS["man"], "cheek_width": 1.0}, 3)
    assert asked.pop("cheek_width") == 1.0 and plain.pop("cheek_width") != 1.0 and asked == plain
