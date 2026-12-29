"""Checks on the growth film that run without Blender: its moments, its trees and its camera."""

import numpy as np
import pytest

from geosky.trees import film
from geosky.trees.leaf_year import Crown
from geosky.trees.phenology import CALENDARS

PAIR = [{"species": "english_oak", "age": 12, "seed": 5, "position": [-2.5, -2.0]},
        {"species": "norway_spruce", "age": 9, "seed": 2, "position": [2.5, 2.0]}]


@pytest.mark.parametrize("names", [("temperate_oak",), ("temperate_oak", "conifer"), ("mediterranean",), ("larch",)])
def test_moments_are_spread_by_what_changes(names):
    cals = [CALENDARS[n] for n in names]
    times = film.moments(cals, 12)
    assert len(times) == 12 and times == sorted(times) and 0.0 <= times[0] and times[-1] < 1.0
    if names == ("temperate_oak",):
        turning = [t for t in times if 0.78 <= t <= 0.96]
        assert len(turning) >= 4, "most of autumn's change falls into two months, and so must the pictures"


def test_times_cover_every_year():
    grown = film.Growth(PAIR, {"years": 6, "per_year": 4})
    assert len(grown.times) == 24
    assert np.all(np.diff(grown.times) > 0)
    assert [len(life) for life in grown.lives] == [6, 6]
    # each year starts from the tree the year before ended with
    for life in grown.lives:
        for a, b in zip(life[:-1], life[1:]):
            assert a.after is b.before


def test_younger_trees_are_planted_later():
    grown = film.Growth(PAIR, {})
    assert grown.years == 11
    assert grown.begins == [0, 3]
    assert len(grown.lives[1][0].before) < 30


def test_steps_give_one_picture_a_year():
    grown = film.Growth(PAIR[0], {"steps": True})
    assert len(grown.times) == grown.years == 11
    assert film.Growth(PAIR[0], {"steps": True, "every": 3, "moments": [0.85]}).times == pytest.approx([0.85, 3.85, 6.85, 9.85])


def test_times_can_be_given_for_every_picture():
    times = [0.47, 0.6, 0.85, 1.1, 1.35, 1.4, 1.5, 2.86]
    grown = film.Growth(PAIR, {"years": 3, "times": times[::-1], "per_year": 6})
    assert grown.times == pytest.approx(times)
    path = grown.camera_path()
    assert len(path["distance"]) == len(path["shift"]) == len(times) and (np.diff(path["distance"]) >= -1e-9).all()
    with pytest.raises(ValueError):
        film.Growth(PAIR, {"years": 3, "times": [0.5, 3.2]})


@pytest.mark.parametrize("aspect", [1.0, 4 / 3])
def test_camera_only_moves_back_and_keeps_the_trees_in_the_picture(aspect):
    grown = film.Growth(PAIR, {"years": 8, "lens": 85, "eye_height": 2.0})
    path = grown.camera_path(aspect)
    d = path["distance"]
    assert (np.diff(d) >= -1e-9).all()
    assert (d >= path["needed"] - 1e-6).all()
    # no step is much larger than its neighbors
    assert np.abs(np.diff(d, 2)).max() < 0.25 * np.diff(d).max()
    p, half = grown.p, 18.0 / 85.0
    for i in (0, len(d) - 1):
        year = grown.lives[0][int(grown.times[i])]
        q = year.at(grown.times[i] % 1.0).pos
        away = d[i] + q[:, 1] - path["center"][i][1]           # the camera stands to the south
        x = 0.5 + (q[:, 0] - path["center"][i][0]) / away / (2 * half)
        y = 0.5 * aspect ** -1 + (q[:, 2] - p.eye_height) / away / (2 * half) - path["shift"][i]
        assert 0.0 < x.min() and x.max() < 1.0
        assert 0.0 < y.min() and y.max() < 1.0 / aspect
        assert y.min() * aspect == pytest.approx(p.foot, abs=0.05)


def test_a_film_can_be_made_in_parts():
    whole = film.Growth(PAIR, {"per_year": 3})
    part = film.Growth(PAIR, {"per_year": 3}, part=(20, 23))
    assert part.times == whole.times and [len(life) for life in part.lives] == [2, 2] and part.begins == [6, 6]
    placement = {"side_density": 0.5, "phyllotaxis": "spiral"}
    for i in range(2):
        crowns = [None]
        for year in whole.lives[i]:
            crowns.append(Crown(year, placement, previous=crowns[-1], seed=4))
        again = part.earlier[i]
        for n, year in enumerate(part.lives[i]):
            again = Crown(year, placement, previous=again, seed=4)
            (sk, points, rows, _), (sk2, points2, rows2, _) = (c.at(0.6) for c in (crowns[1 + part.begins[i] - whole.begins[i] + n], again))
            assert np.array_equal(sk.pos, sk2.pos) and np.array_equal(points.forward, points2.forward)
    early = film.Growth(PAIR, {"per_year": 3}, part=(1, 4))
    assert [len(life) for life in early.lives] == [2, 0], "the younger tree is not planted yet"
    with pytest.raises(ValueError, match="whole film"):
        part.camera_path()
    with pytest.raises(ValueError, match="not within"):
        film.Growth(PAIR, {"per_year": 3}, part=(20, 99))
    with pytest.raises(ValueError, match="litter"):
        film.Growth(PAIR, {"per_year": 3, "litter": {}}, part=(1, 4))


def test_parameters_are_documented():
    assert all(entry["doc"] for entry in film.describe())
