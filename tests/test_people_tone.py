"""The color of skin against measured skin. No Blender needed: its modules are replaced while ``skin.py`` is read."""

import importlib
import sys
from unittest import mock

import numpy as np
import pytest


@pytest.fixture(scope="module")
def skin():
    before = set(sys.modules)
    with mock.patch.dict(sys.modules, {name: mock.MagicMock() for name in ("bpy", "mathutils") if name not in sys.modules}):
        module = importlib.import_module("geosky.people.skin")
        new = [name for name in sys.modules if name not in before and name.startswith("geosky")]
    for name in new:                                                     # nobody else gets the one without Blender
        sys.modules.pop(name, None)
    return module


def test_light_skin_is_as_yellow_and_red_as_measured(skin):
    """Foreheads and cheeks of 187 people: L* 59.4, a* 11.7, b* 14.9 (Xiao et al. 2017, table 2)."""
    melanin = np.interp(59.4, [skin.L_DARK, skin.L_PALE], [1, 0])
    assert np.abs(skin.tone_lab(melanin) - [59.4, 11.7, 14.9]).max() < 1.2
    palest = skin.tone_lab(0.0)
    assert palest[2] > 12 and 6 < palest[1] < 10


def test_what_is_painted_stays_within_the_spread_between_people(skin):
    for melanin in np.linspace(0, 1, 21):
        measured, painted = skin.tone_lab(melanin), skin.picture_lab(melanin)
        assert painted[0] == measured[0] and (np.abs(painted - measured)[1:] < 2.8).all()
        if melanin >= 0.55:
            assert np.allclose(painted, measured)


def test_more_melanin_is_always_darker(skin):
    base = skin.base_lab(np.linspace(0, 1, 101))
    assert (np.diff(base[:, 0]) < 0).all()
    assert np.abs(np.diff(base, axis=0)).max() < 1.0                     # without a step
