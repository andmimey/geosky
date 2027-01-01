"""The made-up models of geosky.people.fashion. No Blender needed."""

import os

import numpy as np
import pytest

from geosky.people import age, expression, fashion, model
from geosky.people.eyes import EyeParams
from geosky.people.hair import HairParams
from geosky.people.sculpt import SculptParams

needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body model is not here: geosky.people.fetch()")


def test_everybody_in_the_cast_is_a_grown_up_with_known_parameters():
    assert len(fashion.MODELS) == 8
    for name in fashion.MODELS:
        who = fashion.person(name)
        assert 19 <= who["age"] <= 40, name
        settings = age.defaults(who["age"], who["look"], who["skin"])
        assert not settings["eyes"] and not settings["skin"].get("creases")
        expression.settle_values(who["expression"])                 # refuses names it does not know
        assert all(abs(who["expression"].get(k, 0) - v) <= 0.21 for k, v in expression.EXPRESSIONS["blank"].items()), name
        for part, given in ((HairParams, who["hair"]), (EyeParams, who["eyes"]), (SculptParams, who["sculpt"])):
            assert not part.from_dict(given).notes, name             # every name is known and every number in its range
        assert 0 <= who["skin"]["melanin"] <= 1, name


def test_an_unknown_name_is_refused():
    with pytest.raises((KeyError, ValueError)):
        fashion.person("nobody")


@needs_body
def test_the_cast_are_eight_different_people():
    m = model.Model()
    ids = {n: fashion.identity(m, n) for n in fashion.MODELS}
    again = fashion.identity(m, "halo")
    assert np.array_equal(ids["halo"], again)
    seen = {n: m.shape(i)[0] for n, i in ids.items()}
    face = m.group("hockey_mask") > 0
    keys = list(seen)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            x, y = seen[a][face], seen[b][face]
            assert 1000 * np.linalg.norm((x - x.mean(0)) - (y - y.mean(0)), axis=1).mean() > 1.2, (a, b)
