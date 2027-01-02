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


@pytest.mark.parametrize("age", [.25, .70, .85])
def test_bare_lips_stay_redder_darker_and_less_yellow(skin, age):
    """Mean fields 8 to 12 mm from the mouth and in the upper and lower lip, before the film."""
    for crowd, painted, cover in ((False, False, .49), (False, True, .90), (True, False, 0.)):
        tone = skin.picture_lab if crowd else skin.base_lab
        for m in (.03, .2, .55, .9):
            base = skin.lab_to_linear(tone(m * np.array([1 + .091*(1 - .65*m), 1.145, 1.142])))
            for blood in (.8, 1.2):
                for lips, beard in ((.3, .3), (.45, 0.), (.8, 0.)):
                    p = skin.SkinParams(melanin=m, blood=blood, lips=lips, beard=beard, age=age)
                    amount, correction = skin.lip_absorption(p, crowd, painted)
                    levels = np.array([blood*(1 + .34*p.zones), amount, amount])
                    absorb = (levels[:, None] - 1)*(1 - .7*m)*skin.A_OXY
                    absorb[0] += cover*beard*.97*(.55*skin.A_HAIR + (.10 + .35*skin._pale(m))*np.array([1.35, .87, .56]))
                    absorb[1:] += correction
                    lab = skin.linear_to_lab(base * np.exp(-absorb))
                    light, red, yellow = (lab[1:] - lab[0]).T
                    assert (light < 0).all() and (red > 1).all() and (yellow < 0).all()


def test_fashion_keeps_its_lip_color(skin):
    from geosky.people import fashion

    for name in fashion.MODELS:
        p = skin.SkinParams.from_dict(fashion.person(name)["skin"])
        assert skin.lip_absorption(p) == ((2.5 + .5*(1 - p.melanin))*p.lips, None)


def test_dry_lip_border_stays_muted(skin):
    """The bare men's lip gets a clearer edge mostly by going darker."""
    m = .2
    base = skin.lab_to_linear(skin.base_lab(1.144 * m))

    def color(tone, dry):
        p = skin.SkinParams(melanin=m, lips=tone, dry_lips=dry)
        amount, correction = skin.lip_absorption(p)
        return skin.linear_to_lab(base * np.exp(-(amount - 1) * (1 - .7*m) * skin.A_OXY - correction))

    light, dry, full = color(.45, 0), color(.45, 1), color(.8, 0)
    assert dry[0] < light[0] - 2
    assert light[1] < dry[1] < full[1] - 2
