"""How high the brows sit over the eyes. No Blender needed; skipped until the body is fetched.

In 88 portraits of real people looking into the camera the lower edge of the brow stood 14.4% of the distance between the outer eye corners above the
upper lid, 10 to 19% in nine of ten, with a spread of 2.7, found with a face landmarker. Here it is measured on the body: from the lid over the pupil to
the lowest hairs there but for a few strays, which comes out about 1 lower than the landmarker says."""

import os

import numpy as np
import pytest

from geosky.people import eyes, hair, model, population, traits
from geosky.people.surface import Figure

pytestmark = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")


@pytest.fixture(scope="module")
def body():
    return model.Model()


def gap(body, identity, params=None, settings=None):
    """Lid to brow in percent of the distance between the outer corners of the eyes."""
    person = Figure.from_model(body, identity)
    cover = eyes.EyeParams.from_dict(settings or {}).upper_cover / 1000                       # ``eyes.settle`` lays the lid that far over the iris
    brows = hair._brows(np.random.default_rng(3), hair._Skin(person), hair.HairParams.from_dict(params or {})).points[:, 0]
    x, out = person.rest[:, 0], []
    for side, globe in ((1, "left"), (-1, "right")):
        pupil, iris = person.rest[person["pupils"] & (x * side > 0)].mean(0), eyes.globes(person)[globe].iris
        lowest = np.percentile(brows[np.abs(brows[:, 0] - pupil[0]) < 0.005, 2], 8)
        out.append(lowest - (pupil[2] + iris - cover))
    return 100 * np.mean(out) / np.ptp(x[person["eye_sockets"]])


def test_brows_are_as_high_over_the_eyes_as_in_photographs(body):
    of_looks = [gap(body, traits.design(body, look, seed=seed)) for look in ("woman", "man") for seed in range(12)]
    drawn = [gap(body, population.identity_of(body, who), {k: v for k, v in who.hair.items() if k.startswith("brow")}, who.eyes)
             for who in population.draw_group(None, None, 14, 3)]
    for found in (of_looks, drawn):
        assert 11.8 < np.median(found) < 15.0 and 1.3 < np.std(found) < 3.3, np.round(found, 1)
        assert min(found) > 6 and max(found) < 20.5


def test_a_low_brow_can_be_asked_for(body):
    plain = traits.settled(traits.LOOKS["man"], 3)
    assert plain == traits.settled(plain, 9) and traits.settled(traits.LOOKS["man"], 4)["brow_height"] != plain["brow_height"]
    stern = traits.design(body, {**traits.LOOKS["man"], "brow_height": -1.2}, seed=3)
    assert abs(traits.measure(body, stern)["brow_height"][1] + 1.2) < 0.02
    assert gap(body, stern, {"brow_lower": 2.2}) < 8.5 < 10.5 < gap(body, traits.design(body, plain, seed=3))
    who = population.draw_group(None, {"traits": {"brow_height": -1.5}}, 1, 5)[0]
    assert abs(traits.measure(body, population.identity_of(body, who))["brow_height"][1] + 1.5) < 0.02


def test_fuller_brows_keep_their_height(body):
    from geosky.people import sculpt
    identity = traits.design(body, "man", seed=5)
    skin = hair._Skin(Figure.from_model(body, identity))
    full = sculpt.brow_hair("man")
    def count(params):
        return len(hair._brows(np.random.default_rng(3), skin, hair.HairParams.from_dict(params)))
    assert count(full) > 1.2 * count({})
    assert abs(gap(body, identity, full) - gap(body, identity)) < 0.5


def test_high_inner_brows_settle_without_flattening_every_face(body):
    from geosky.people import age

    def ends(seed):
        who = population.draw(body, {"preset": "europe", "sex": "man", "age": 25}, seed)
        skin = hair._Skin(Figure.from_model(body, who.identity))

        def heights(params):
            lines = hair._brow_lines(skin, hair.HairParams.from_dict(params))
            return np.mean([np.polyval(curve, [.1, .9]) for _, _, curve in lines.values()], axis=0)

        return 1000 * (heights({**who.hair, "brow_balance": 0.}) - heights(who.hair))

    inner, tail = ends(0)
    assert 1.5 < inner < 3.5 and 0 <= tail < 1.
    assert max(abs(ends(13))) < .5
    assert age.defaults(25, "man", {})["hair"]["brow_balance"] == 1.
    assert "brow_balance" not in age.defaults(25, "man", {"aging": 0})["hair"]


def test_young_brows_have_short_dark_ends(body):
    from geosky.people import age, sculpt

    skin = hair._Skin(Figure.from_model(body, traits.design(body, "man", seed=21)))
    for seed in (21, 23):
        params = hair.HairParams.from_dict({**age.defaults(25, "man", {}, seed)["hair"], **sculpt.brow_hair("man"), "seed": seed})
        b = hair._brows(np.random.default_rng(3), skin, params)
        assert b.pigment.min() >= .36
        x = abs(b.points[:, 0, 0])
        length = np.linalg.norm(np.diff(b.points, axis=1), axis=2).sum(1)
        ends = (x < np.percentile(x, 5)) | (x > np.percentile(x, 95))
        middle = abs(x - np.median(x)) < .005
        assert length[ends].mean() < .75 * length[middle].mean()
        assert b.radius[ends].mean() < b.radius[middle].mean()
        assert abs(b.points[..., 0]).max() < .061


def test_a_change_of_seed_changes_the_arch_and_gap(body):
    skin = hair._Skin(Figure.from_model(body, traits.design(body, "woman", seed=12)))
    arches, gaps = [], []
    for seed in (12, 22, 24, 30):
        b = hair._brows(np.random.default_rng(3), skin, hair.HairParams(seed=seed, brow_balance=1))
        x, _, z = b.points[:, 0].T
        x = abs(x)
        gaps.append(np.percentile(x, 2))
        arches.append(z[abs(x - .035) < .004].mean() - z[x < np.percentile(x, 10)].mean())
    assert np.ptp(gaps) > .003 and np.ptp(arches) > .003
