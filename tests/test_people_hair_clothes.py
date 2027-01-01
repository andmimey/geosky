"""Locks at the edge of a turned collar. No model or solver needed."""
import numpy as np

from geosky.people.dressing.hair import settle
from geosky.people.hair import HairParams


# A 2 mm thick collar, its far face 41 mm behind the middle of the neck.
COLLAR = [(np.array([[-.04, .04, 0], [.04, .04, 0], [.04, .04, -.05], [-.04, .04, -.05]]),
           np.array([[0, 1, 2], [0, 2, 3]]), .002)]
EAR = np.array([0, 0, .08])


def lock():
    t = np.linspace(0., 1., 32)
    p = np.stack([0*t, .052 - .019*t, .095 - .134*t], 1)
    return np.array([p, p + [.0004, .0001, 0], p + [0, .03, 0]])


def test_a_lock_goes_over_the_collar_together_and_keeps_its_length():
    before = lock()
    p = before.copy()
    settle(p, HairParams(style="bob"), EAR, COLLAR)
    assert np.array_equal(p[:, 0], before[:, 0])
    assert np.array_equal(p[2], before[2])
    assert np.linalg.norm(p[0] - p[1], axis=1).max() < .001
    for path in p[:2]:
        gap = path[path[:, 2] <= 0, 1] - .041
        assert .001 <= gap.min() <= .004
    length = lambda x: np.linalg.norm(np.diff(x, axis=1), axis=2).sum(1)
    np.testing.assert_allclose(length(p), length(before), rtol=.01)


def test_no_cloth_classic_cuts_and_hair_out_of_reach_are_untouched():
    bob = HairParams(style="bob")
    for hair, pieces, lift in [(bob, [], 0), (HairParams(style="long", classic=True), COLLAR, 0),
                               (HairParams(style="bob", classic=True), COLLAR, 0), (bob, COLLAR, .08)]:
        p = lock() + [0, 0, lift]
        old = p.tobytes()
        assert settle(p, hair, EAR, pieces) is None
        assert p.tobytes() == old


def test_a_tip_that_just_misses_the_rim_is_unchanged():
    p = lock()
    p[..., 1] = .0415
    old = p.tobytes()
    assert settle(p, HairParams(style="bob"), EAR, COLLAR) is None
    assert p.tobytes() == old
