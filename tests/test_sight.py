"""What the land hides from a camera. Needs no Blender."""

import numpy as np

from geosky import sight


def flat(x, y):
    return np.zeros_like(np.asarray(x, float))


def rise(x, y):
    """Level ground with a rounded bank one meter high, 20 m in front of a camera that stands at y = -100."""
    return np.exp(-((np.asarray(y, float) + 80.0) / 6.0) ** 2)


def slope(x, y):
    """Ground that climbs a meter in twenty toward the tree."""
    return (np.asarray(y, float) + 100.0) * 0.05


def test_level_ground_hides_nothing():
    assert sight.hidden_below((0, -100, 1.5), (0, 0, 0), flat) == (0.0, 0.0)


def test_a_bank_near_a_low_camera_hides_the_foot_of_a_far_tree():
    hidden, where = sight.hidden_below((0, -100, 1.5), (0, 0, 0), rise, cover=0.8)
    assert 1.0 <= hidden <= 3.0 and 15.0 < where < 25.0
    assert sight.hidden_below((0, -100, 4.0), (0, 0, 0), rise, cover=0.8)[0] < 1.0        # from higher up only the grass at its foot


def test_tall_grass_on_rising_ground_hides_what_bare_ground_does_not():
    eye, foot = (0, -100, slope(0, -100) + 1.3), (0, 0, float(slope(0, 0)))
    assert sight.hidden_below(eye, foot, slope)[0] == 0.0
    assert sight.hidden_below(eye, foot, slope, cover=1.5)[0] >= 1.0
