"""Named outfits on the posed body without Blender or a cloth solver."""
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from geosky.people import fashion, lod, model, plain, poses, suit, traits

DYES = dict(top=(.7, .8, .9), trousers=(.2, .1, .05), jacket=(.1, .2, .3))


def test_only_designed_portraits_keep_the_old_cut():
    for name in fashion.MODELS:
        assert suit.designed(SimpleNamespace(**fashion.person(name)["skin"]))
    assert not suit.designed(SimpleNamespace(aging=1.))
    assert not suit.designed(SimpleNamespace(aging=0., seed=101, melanin=.2))


@pytest.fixture(scope="module")
def people():
    if not os.path.exists(model.model_path()) or not os.path.exists(lod.levels_path()):
        pytest.skip("no body or levels")
    return model.Model()


def test_covered_skin_is_removed_in_every_pose(people):
    small = lod.LodModel(level=2, carriers=True)
    faces = small.triangles
    cases = [(name, k) for name, pose in poses.POSES.items() for k in range(len(pose) if isinstance(pose, list) else 1)]
    for seed, (name, moment) in enumerate(cases):
        who = traits.design(people, ("woman", "man")[seed % 2], seed=seed, variety=1.)
        body = poses.Body(small, who, people.joint_names)
        v, _ = body(*poses.solve(body, name, seed=seed, moment=moment, rounds=2))
        for outfit in plain.FIT:
            cut = plain.Pattern(body.rest, body.joints, body.names, body.segment, faces, outfit, 2)
            covered, cloth, panels, dye = cut.dress(v, DYES, seed)
            # The skin mesh cannot show through a garment if there are no
            # polygons there. Test the remaining faces against anatomical regions.
            skin = faces[~covered[faces].all(1)]
            trunk = body.part("hips", "spine_1", "spine_2")
            assert covered[trunk].all()
            assert not np.isin(skin, trunk).any()
            for side in ("left_", "right_"):
                assert not covered[body.part(side + "toe_base", side + "hand_index_1")].any()
                thigh = body.part(side + "leg")
                knee = body.part(side + "knee")
                if outfit == "athletic":
                    assert not covered[knee].any()
                else:
                    assert covered[thigh].all() and not np.isin(skin, thigh).any()
                    assert covered[knee].mean() > .85
            assert np.isfinite(cloth).all() and len(cloth) == len(dye)
            assert 0 <= panels.min() <= panels.max() < len(cloth)
            # Each covered skin triangle must be replaced.
            assert len(panels) > len(faces) - len(skin)
            assert np.max(np.linalg.norm(cloth[panels[:, 0]] - cloth[panels[:, 1]], axis=1)) < .30


def test_fit_and_cost_at_each_level(people):
    who = traits.design(people, "woman", seed=7)
    for level in range(5):
        small = lod.LodModel(level=level, carriers=True)
        body = poses.Body(small, who, people.joint_names)
        v, _ = body(*poses.solve(body, "walk", seed=7, rounds=2))
        for kind in plain.FIT:
            start = time.perf_counter()
            cut = plain.Pattern(body.rest, body.joints, body.names, body.segment, small.triangles, kind, level)
            if level >= 3:
                start = time.perf_counter()
            mask, points, panels, dye = cut.dress(v, DYES, 7)
            elapsed = time.perf_counter() - start
            if level >= 3:
                assert panels is None and len(points) == len(v)
                assert np.median(np.linalg.norm(points[mask] - v[mask], axis=1)) > .008
                assert elapsed < .01
            else:
                kept = len(small.triangles) - mask[small.triangles].all(1).sum()
                assert kept + len(panels) < (105000, 38000, 14000)[level]
                assert elapsed < (.5, .2, .1)[level]
                assert np.array_equal(points, cut.dress(v, DYES, 7)[1])
                assert not np.array_equal(points, cut.dress(v, DYES, 8)[1])


def test_full_garments_have_room_and_cover_the_waist(people):
    faces = lod._triangles(people.quads)
    rest, joints = people.shape()
    segment = people.control[people.w_idx[:, 0]]
    height = joints[people.J["hips"], 2]
    widths = {}
    for kind in plain.FIT:
        cut = plain.Pattern(rest, joints, people.joint_names, segment, faces, kind)
        covered, v, f, dye = cut.dress(rest, DYES, 9)
        # Look across the waist. No remaining skin here, even in the quads
        # straddling a cut. Both front and back must still hit fabric.
        skin = people.quads[~covered[people.quads].all(1)]
        at = (abs(rest[:, 0]) < .13) & (abs(rest[:, 2] - height - .11) < .12)
        assert not at[skin].any()
        a, b, c = v[f].transpose(1, 0, 2)
        for x in (-.08, 0., .08):
            point = [x, height + .11]
            def side(p, q):
                return (q[:, 0] - p[:, 0]) * (point[1] - p[:, 2]) - (q[:, 2] - p[:, 2]) * (point[0] - p[:, 0])
            signs = np.stack([side(a, b), side(b, c), side(c, a)])
            hit = a[(signs >= 0).all(0) | (signs <= 0).all(0), 1]
            assert hit.min() < -.06 and hit.max() > .03
        if kind != "athletic":
            shin = (rest[:, 0] > 0) & (abs(rest[:, 2] - .19) < .03)
            leg = (v[:, 0] > 0) & (abs(v[:, 2] - .19) < .03)
            widths[kind] = np.ptp(v[leg, 0])
            assert widths[kind] > np.ptp(rest[shin, 0]) + .025
    assert widths["streetwear"] > widths["formal"] + .035
