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


WEATHER = dict(seed=4, minutes=20.0, coverage=0.4, base=1.05, thickness=0.06, veils=3, streak_length=0.8, streak_width=0.15, curl=0.3, wispiness=0.7,
               undulation=0.2, wave_length=0.5, trails=0.6, edge_softness=0.9, base_water=0.5, unevenness=0.3, renewal=60.0, turn=0.0, shear=0.0, finest=0.03)


def directions(count=4000):
    way = np.random.default_rng(3).normal(size=(count, 3))
    return (way / np.linalg.norm(way, axis=1, keepdims=True)).astype(np.float32)


def weather(**changes):
    return shell.Weather(**{**WEATHER, **changes})


def test_a_shell_covers_more_as_asked_and_gathers_smoothly():
    way = directions()
    amounts = [weather(coverage=c).amount(way) for c in (0.0, 1e-3, 0.05, 0.40, 0.42, 0.8)]
    shares = [float((a > 0.2).mean()) for a in amounts]
    assert shares[0] == 0.0 and shares[1] < 0.01 and 0.01 < shares[2] < 0.2 and 0.3 < shares[3] < 0.6 and shares[5] > 0.75
    assert (amounts[4] >= amounts[3] - 1e-5).all() and (amounts[4] - amounts[3]).max() < 0.15 * amounts[4].max()


def test_a_shell_stays_in_its_layer():
    way, made = directions(3000), weather()
    assert not made(way * np.float32(made.low - 0.002)).any() and not made(way * np.float32(made.high + 0.002)).any()
    inside = made(way * np.float32(0.5 * (made.low + made.high)))
    assert np.isfinite(inside).all() and 0.3 < inside.max() < shell.CEILING and 0.95 < made.low < WEATHER["base"] < made.high < 1.2


@pytest.mark.parametrize("minutes", [0.0, 37.0, 410.0])
def test_a_shell_does_not_pop(minutes):
    """A tenth of the time brings about a tenth of the change."""
    way = directions()
    now, soon, later = (weather(minutes=m).amount(way) for m in (minutes, minutes + 0.05, minutes + 0.5))
    assert 0.0 < np.abs(soon - now).mean() < 0.2 * np.abs(later - now).mean()


def test_a_shell_drifts_east():
    way = directions(500)
    still, moved = (weather(turn=t).amount(w) for t, w in ((0.0, way), (0.3, shell.turned(way, 0.3))))
    assert np.allclose(still, moved, atol=1e-3)
    assert shell.turned(shell.direction(0.0, 180.0), 0.1)[0] > 0.0


def test_a_shell_is_soft_and_has_no_seams():
    """The ball is worked out in six square pieces. Across their edges and corners it changes as little as anywhere."""
    rng, made, step = np.random.default_rng(8), weather(finest=0.01), 0.004
    edge = rng.uniform(-1.0, 1.0, (3000, 3))
    edge[:, 0], edge[:, 1] = 1.0, np.sign(edge[:, 1])
    edge = np.stack([edge[np.arange(3000), k] for k in rng.permuted(np.tile(np.arange(3), (3000, 1)), axis=1).T], axis=1)
    jumps = []
    for way in (edge / np.linalg.norm(edge, axis=1, keepdims=True), directions(3000)):
        near = way + step * rng.normal(size=way.shape) / np.sqrt(3.0)
        near /= np.linalg.norm(near, axis=1, keepdims=True)
        a, b = made.amount(way.astype(np.float32)), made.amount(near.astype(np.float32))
        jumps.append(np.abs(a - b))
    assert np.quantile(jumps[1], 0.99) < 0.1 * made.amount(directions()).max()
    assert np.quantile(jumps[0], 0.99) < 1.5 * np.quantile(jumps[1], 0.99) and jumps[0].mean() < 1.5 * jumps[1].mean()


def test_the_wind_blows_along_the_ball_and_piles_nothing_up():
    way, made, step = directions(800).astype(np.float64), weather(coverage=0.0), 0.02
    wind = made._flow(way.astype(np.float32))
    assert np.abs((wind * way).sum(axis=1)).max() < 1e-3 * np.abs(wind).max()
    side = np.cross(way, np.roll(way, 1, axis=1))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    slopes = []
    for a in (side, np.cross(way, side)):
        ahead, behind = (((w := way + s * step * a) / np.linalg.norm(w, axis=1, keepdims=True)).astype(np.float32) for s in (1.0, -1.0))
        slopes.append((made._flow(ahead) - made._flow(behind)) / (2.0 * step))
    spreading = (slopes[0] * side).sum(axis=1) + (slopes[1] * np.cross(way, side)).sum(axis=1)
    assert np.sqrt((spreading ** 2).mean()) < 0.15 * np.sqrt((slopes[0] ** 2).sum(axis=1).mean())


def test_the_preset_makes_weather_and_a_window_the_same_weather():
    p = clouds.params_from_spec(clouds.fit_around({"preset": "small_world", "time": 20.0, "near": [30.0, 200.0, 0.2, 3.0]}, [0.0, 0.0, 0.0], 1.0))
    look, spot = clouds._shell_look(p, 4), shell.direction(30.0, 200.0)
    whole, part = (shell.Weather(**look, finest=0.02, window=w) for w in (None, (spot, 0.2)))
    way = directions(200_000)
    amount = whole.amount(way)
    assert 0.1 < (amount > 0.2).mean() < 0.6
    way = way[way @ spot > np.cos(0.2)]
    here, there = (w(way * np.float32(whole.base + 0.5 * whole.thickness)) for w in (whole, part))
    # the same weather, read from two grids of directions that do not lie on each other
    assert np.abs(here - there).mean() < 0.06 * here.mean() and np.corrcoef(here, there)[0, 1] > 0.995
    coarse, fine = clouds._shell_parts(p, 4)
    assert fine[2]["voxel"] == pytest.approx(coarse[2]["voxel"] / 3.0) and fine[2]["coarse"] == coarse[2]["voxel"]


def test_the_two_pieces_of_a_shell_fit_together():
    """Every fine cell lies in a coarse one, and exactly one of the two grids fills that."""
    spot, cells = shell.direction(20.0, 190.0), 0.03
    points = np.random.default_rng(2).normal(size=(20000, 3))
    points *= 1.1 / np.linalg.norm(points, axis=1, keepdims=True)
    fine, coarse = np.rint(points / (cells / 3.0)) * cells / 3.0, np.rint(np.rint(points / (cells / 3.0)) / 3.0) * cells
    mine = shell.in_window(fine, spot, 0.4, cells)
    assert mine.any() and (mine == shell.in_window(coarse, spot, 0.4, cells)).all()
    away = np.arccos(np.clip(points @ spot / 1.1, -1.0, 1.0))
    assert mine[away < 0.4 - 2.0 * cells].all() and not mine[away > 0.4 + 2.0 * cells].any()


def test_clouds_gather_where_they_are_told_to():
    """All of them there, a share of them elsewhere, and the place stands still while the veils go round."""
    way, spot, reach = directions(8000), shell.direction(15.0, 180.0), np.radians(50.0)
    away = np.arccos(np.clip(way @ spot, -1.0, 1.0))
    everywhere, left, none = (weather(turn=1.2, **more).amount(way) for more in ({}, {"gather": (spot, reach, 0.2)}, {"gather": (spot, reach, 0.0)}))
    near, far = away < 0.55 * reach, away > 1.45 * reach
    assert np.allclose(left[near], everywhere[near], atol=0.02) and np.allclose(none[near], everywhere[near], atol=0.02)
    assert 0.0 < left[far].mean() < 0.2 * everywhere[far].mean() and none[far].max() < 1e-3
    assert (left <= everywhere + 0.02).all()


def test_the_gathering_place_is_a_compass_bearing_however_the_clouds_are_turned():
    spec = {"preset": "small_world", "time": 20.0, "gather": [15.0, 200.0, 50.0, 0.1]}
    for turned in (0.0, 35.0):
        look = clouds._shell_look(clouds.params_from_spec(clouds.fit_around({**spec, "rotation": turned}, [0.0, 0.0, 0.0], 1.0)), 1)
        # the object is turned clockwise by this much when it is placed
        assert np.allclose(shell.turned(np.array(look["gather"][0]), -np.radians(turned)), shell.direction(15.0, 200.0), atol=1e-5)


def test_a_shell_grows_with_its_ball():
    small, large = (clouds._shell_look(clouds.params_from_spec(clouds.fit_around({"preset": "small_world", "time": 9.0}, [0.0, 0.0, 0.0], r)), 1) for r in (0.5, 40.0))
    assert all(small[k] == pytest.approx(large[k]) for k in small if k != "shear")
