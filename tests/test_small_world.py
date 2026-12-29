"""A boulder that wears into a ball, the moss that grows on it and the clouds around it. Plain numpy, no Blender."""

import numpy as np
import pytest

from geosky.ground import greenery, rocks
from geosky.ground.rock_shape import RockField, _BallField, make_rock
from geosky.sky import clouds, shell

BOULDER = {"preset": "boulder", "roundness": 0.5, "cracks": 1, "detail": 56, "sink": 0.12}


def rock(seed=4, **changes):
    p = rocks.aged(rocks.resolve({**BOULDER, "age": 1.0, **changes}))
    return p, make_rock(p, seed)


def roundness(made) -> float:
    """Spread of the distance from the middle of the ball to the surface, as a share of its mean."""
    away = np.linalg.norm(made.points - made.middle, axis=1)
    return float(away.std() / away.mean())


# ----------------------------------------------------------------------------------- wear


def test_wear_only_takes_stone_away():
    points = np.random.default_rng(5).uniform(-1.1, 1.1, (6000, 3))
    p = rocks.aged(rocks.resolve({**BOULDER, "age": 1.0}))
    stone = RockField(p, 4)
    solid = stone(points) < 0.0
    kept = [solid.sum()]
    for wear in (0.01, 0.3, 0.6, 1.0):
        now = _BallField(stone, stone, wear, np.zeros(3), 0.62, 1.2)(points) < 0.0
        assert not (now & ~solid).any()
        solid, kept = now, kept + [now.sum()]
    assert kept[1] > 0.98 * kept[0] and kept[-1] < 0.8 * kept[0] and kept[-1] > 0


def test_a_worn_rock_becomes_a_ball_where_it_lies():
    whole = make_rock(rocks.aged(rocks.resolve({**BOULDER, "age": 1.0})), 4)
    spread, last = [], None
    for wear in (0.05, 0.4, 0.7, 1.0):
        _, made = rock(wear=wear)
        spread.append(roundness(made))
        if last is not None:
            assert np.allclose(made.middle, last.middle) and made.ball == last.ball
        last = made
    assert all(a > b for a, b in zip(spread, spread[1:])) and spread[-1] < 0.05
    # The ball lies in the boulder it came from, and is nearly as wide as that was high.
    assert (last.points.min(axis=0) > whole.points.min(axis=0) - 0.01).all() and (last.points.max(axis=0) < whole.points.max(axis=0) + 0.01).all()
    assert np.ptp(last.points[:, 2]) > 0.75 * np.ptp(whole.points[:, 2])


def test_wear_does_not_jump():
    a, b = (rock(wear=w)[1].points for w in (0.50, 0.53))
    assert np.abs(np.array([a.min(axis=0) - b.min(axis=0), a.max(axis=0) - b.max(axis=0)])).max() < 0.02


def test_a_rock_without_wear_is_the_rock_it_was():
    plain = rocks.aged(rocks.resolve({**BOULDER, "age": 0.5}))
    first = rocks.aged(rocks.resolve({**BOULDER, "age": 0.5, "wear": 1e-6}))
    a, b = make_rock(plain, 4), make_rock(first, 4)
    assert a.middle is None and a.solid is None
    assert np.abs(a.points.max(axis=0) - b.points.max(axis=0)).max() < 1e-3


# ------------------------------------------------------------------------------- greenery


def test_greenery_covers_the_share_asked_for_and_keeps_what_it_has():
    before = None
    for share in (0.15, 0.5, 0.9):
        p, made = rock(wear=1.0, greenery=share)
        cover = greenery.grow(made, p, 4)
        assert abs(cover.share - share) < 0.02
        assert cover.height.max() <= p.greenery_height and (cover.height[cover.growth == 0.0] == 0.0).all()
        if before is not None:
            assert (cover.growth >= before - 1e-6).all()
        before = cover.growth


def test_greenery_starts_in_hollows():
    p, made = rock(greenery=0.2)
    grown = greenery.grow(made, p, 4).growth > 0.0
    assert made.cavity[grown].mean() > 1.4 * made.cavity[~grown].mean()


def test_greenery_grows_toward_the_sky_on_a_boulder_and_all_round_on_a_ball():
    low = []
    for wear in (0.0, 1.0):
        p, made = rock(wear=wear, greenery=0.5)
        green = greenery.grow(made, p, 4).growth > 0.0
        under = made.points[:, 2] < made.middle[2] - 0.6 * made.ball
        low.append(green[under].mean())
    assert low[0] < 0.25 and low[1] > 0.35


def test_plants_stand_on_the_stone_and_keep_their_place():
    places = []
    for wear in (0.80, 0.84):
        p, made = rock(wear=wear, greenery=0.6, greenery_density=0.4)
        cover = greenery.grow(made, p, 4)
        found = greenery.plants(made, cover, p, 4)
        off = made.solid.distance(found.points.astype(float))
        assert off.min() > -0.01 and off.max() < 1.15 * p.greenery_height
        assert np.allclose(np.linalg.norm(found.axis, axis=1), 1.0, atol=1e-4)
        assert found.size.max() <= 1.1 * p.greenery_height and found.kind.max() < greenery.TUFTS + greenery.TREES
        places.append({round(float(s), 5): x for s, x in zip(found.spin, found.points)})
    both = places[0].keys() & places[1].keys()
    assert len(both) > 0.9 * len(places[0])
    # A few numbers fall on two plants, and a plant at the lip of a ledge may slip off it.
    assert np.quantile([np.linalg.norm(places[0][k] - places[1][k]) for k in both], 0.98) < 0.03


def test_plant_models_are_whole():
    for model in greenery.models():
        assert np.isfinite(model["points"]).all() and model["faces"].max() < len(model["points"])
        assert 0.8 < model["points"][:, 2].max() < 1.5 and ((model["along"] >= 0.0) & (model["along"] <= 1.0)).all()


def test_turns_stand_a_model_on_its_axis():
    rng = np.random.default_rng(2)
    axis = rng.normal(size=(200, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    x, y, z = greenery._turns(axis, rng.uniform(0.0, 6.28, 200)).T.astype(float)
    up = np.stack([np.cos(z) * np.sin(y) * np.cos(x) + np.sin(z) * np.sin(x), np.sin(z) * np.sin(y) * np.cos(x) - np.cos(z) * np.sin(x), np.cos(y) * np.cos(x)], axis=1)
    assert np.abs(up - axis).max() < 1e-4


# -------------------------------------------------------------------------- clouds around a ball


def test_clouds_are_fitted_to_a_ball():
    spec = clouds.fit_around({"preset": "small_world", "time": 5.0, "coverage": 0.1}, [1.0, 2.0, 3.0], 2.0)
    p = clouds.params_from_spec(spec)
    assert p.kind == "shell" and p.position == [1.0, 2.0, 3.0] and p.size[0] == 4.0 and p.coverage == 0.1
    assert p.size[2] == pytest.approx(4.0 * clouds.PRESETS["small_world"]["size"][2])
    assert clouds.fit_around({"size": [1.0, 1.0, 0.5]}, [0.0, 0.0, 0.0], 3.0)["size"] == [1.0, 1.0, 0.5]
    with pytest.raises(ValueError):
        clouds.fit_around({"preset": "stratocumulus"}, [0.0, 0.0, 0.0], 1.0)


WEATHER = dict(seed=4, coverage=0.4, base=1.1, thickness=0.14, stretch=1.7, curl=1.0, puffiness=0.6, billow_size=0.2, edge_softness=0.5,
               wispiness=0.5, unevenness=0.3, base_water=0.5, broken=0.0, grain=0.1, turn=0.0, finest=0.02)


def directions(count=4000):
    way = np.random.default_rng(3).normal(size=(count, 3))
    return (way / np.linalg.norm(way, axis=1, keepdims=True)).astype(np.float32)


def test_a_shell_covers_about_the_share_asked_for_and_gathers_smoothly():
    way = directions()
    amounts = [shell.Weather(**{**WEATHER, "minutes": 10.0, "coverage": c}).amount(way) for c in (0.05, 0.4, 0.42, 0.7)]
    shares = [float((a > 0.0).mean()) for a in amounts]
    assert shares[0] < 0.15 and 0.25 < shares[1] < 0.55 and shares[0] < shares[1] < shares[3]
    assert (amounts[2] >= amounts[1]).all() and (amounts[2] - amounts[1]).max() < 0.1


def test_a_shell_stays_in_its_layer_and_does_not_pop():
    way = directions(3000)
    before = None
    for minutes in (20.0, 20.3):
        made = shell.Weather(**{**WEATHER, "minutes": minutes})
        column = np.stack([made(way * (WEATHER["base"] + WEATHER["thickness"] * h)) for h in (-0.4, 0.3, 0.7, 1.6)])
        assert np.isfinite(column).all() and column[1].max() > 0.3 and not column[0].any() and not column[3].any()
        if before is not None:
            assert np.abs(column - before).mean() < 0.02
        before = column


def test_a_shell_drifts_east():
    way = shell.direction(20.0, 180.0)[None].astype(np.float32)
    still, moved = (shell.Weather(**{**WEATHER, "minutes": 5.0, "turn": t}) for t in (0.0, 0.3))
    assert np.allclose(still.amount(way), moved.amount(shell.turned(way, 0.3).astype(np.float32)), atol=1e-2)
    assert shell.turned(shell.direction(0.0, 180.0), 0.1)[0] > 0.0


def test_the_preset_makes_weather_and_a_window_a_second_grid():
    p = clouds.params_from_spec(clouds.fit_around({"preset": "small_world", "time": 20.0, "near": [30.0, 200.0, 0.1, 3.0]}, [0.0, 0.0, 0.0], 1.0))
    made = shell.Weather(**clouds._shell_look(p, 4), finest=0.02)
    layer = made(directions(3000) * np.float32(made.base + 0.4 * made.thickness))
    assert 0.03 < (layer > 0.1).mean() < 0.6
    coarse, fine = clouds._shell_parts(p, 4)
    assert fine[2]["voxel"] == pytest.approx(coarse[2]["voxel"] / 3.0)


def test_broken_banks_have_gaps_and_closed_hearts():
    way = directions(20000)
    whole, broken = (shell.Weather(**{**WEATHER, "minutes": 10.0, "broken": b, "finest": 0.005}).amount(way) for b in (0.0, 0.9))
    rim, heart = (whole > 0.1) & (whole < 0.7), whole > 1.9
    assert 0.2 < (broken[rim] > 0.0).mean() < 0.85 and (broken[heart] > 0.5).all()
