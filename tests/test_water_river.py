"""A river that runs: its bed in pools and riffles, the way the water goes, its waves, and what stones do in it. NumPy only."""

from types import SimpleNamespace

import numpy as np
import pytest

from geosky.ground import terrain
from geosky.water import body, current, sheet, things, water_over
from geosky.water.stream import Flow

FALL = 0.008


def level(x, y):
    """A straight river 12 m wide that runs to the south."""
    return np.where(np.abs(x) < 8.0, FALL * np.asarray(y, np.float64), -np.inf)


def bed(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    bar = 0.45 * np.exp(-((y / 5.0) ** 2))
    return FALL * y - 0.7 * (1.0 - (x / 6.0) ** 2) + bar


@pytest.fixture(scope="module")
def flow():
    return Flow.around(0.0, 0.0, 40.0, 0.4, level, bed)


def test_water_runs_down_the_river_and_keeps_its_amount(flow):
    y = np.linspace(-25.0, 25.0, 11)
    x = np.linspace(-6.0, 6.0, 121)
    through = []
    for one in y:
        u, v = flow.at(x, np.full_like(x, one))
        assert np.all(v[np.abs(x) < 4.5] < 0.0)
        through.append(float(-(v * np.maximum(flow.depth.at(x, np.full_like(x, one)), 0.0)).sum() * (x[1] - x[0])))
    calm = np.abs(y) > 2.0                                                  # on the crest of the bar itself the water falls and its speed is held back
    assert np.ptp(np.array(through)[calm]) < 0.05 * np.mean(through)


def test_it_is_quick_over_a_bar_and_slow_in_a_pool(flow):
    speed = lambda y: float(np.hypot(*(w[0] for w in flow.at(np.array([0.0]), np.array([y])))))
    assert speed(0.0) > 1.3 * speed(20.0) and 0.2 < speed(20.0) < 3.0
    edge = float(np.hypot(*(w[0] for w in flow.at(np.array([5.4]), np.array([20.0])))))
    assert edge < 0.6 * speed(20.0)


def test_water_goes_around_a_stone():
    stone = things.Thing.round(0.0, 15.0, 1.5)
    with_it = Flow.around(0.0, 15.0, 20.0, 0.25, level, bed, [stone])
    u, v = with_it.at(np.array([-1.6, 1.6, 0.0]), np.array([16.5, 16.5, 15.0]))
    assert u[0] < -0.02 and u[1] > 0.02 and abs(v[2]) < 0.1


def test_waves_stand_over_the_bar_and_not_in_the_pool(flow):
    a = np.linspace(-3.0, 3.0, 80)
    over, pool = np.meshgrid(a, a), np.meshgrid(a, a + 22.0)
    high = lambda place, t=5.0: current.standing(flow, place[0].ravel(), place[1].ravel(), np.full(6400, 0.05), t, 3)[0]
    assert high(over).std() > 4.0 * high(pool).std() and 0.003 < high(over).std() < 0.12
    # They stay where they are: a moment later the surface is nearly the same.
    now, soon = high(over), high(over, 5.1)
    assert np.corrcoef(now, soon)[0, 1] > 0.97


def test_swirls_go_along_with_the_water(flow):
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-2.0, 2.0, 60), np.linspace(18.0, 24.0, 90)))
    step = np.full(x.size, 0.05)
    speed = -float(flow.at(np.array([0.0]), np.array([21.0]))[1][0])
    now = current.carried(flow, x, y, step, 7.0, 3)
    later = {shift: np.corrcoef(now, current.carried(flow, x, y - shift * speed * 0.4, step, 7.4, 3))[0, 1] for shift in (0.0, 1.0)}
    assert later[1.0] > 0.6 and later[1.0] > later[0.0] + 0.1
    assert np.array_equal(now, current.carried(flow, x, y, step, 7.0, 3))


def test_a_stone_holds_the_river_up_and_leaves_a_wake(flow):
    stone = things.Thing.round(0.0, 2.0, 0.5)
    place = lambda x, y: {k: float(v[0]) for k, v in things.wake([stone], flow, np.array([x]), np.array([y]), 3.0).items()}
    assert place(0.0, 2.55)["rise"] > 0.01 and place(0.0, 1.4)["rise"] < 0.0
    assert place(0.0, -0.5)["rough"] > 0.3 > place(0.0, 5.0)["rough"] and place(20.0, 2.0)["rise"] == 0.0


# --------------------------------------------------------------------------------- laid into a valley

@pytest.fixture(scope="module")
def valley():
    land = terrain.generate(terrain.resolve({"preset": "hills", "resolution": 129, "river_width": 9, "river_floor": 60, "fine_cell": 0.6}), 5)
    before = SimpleNamespace(z=land.surface["points"][:, 2].copy(), water=land.surface["water"].copy())
    river, = body.plan([{"preset": "mountain_river", "time": 4.0}], land, seed=5)
    return land, before, river


def test_a_river_is_taken_over_from_its_land(valley):
    land, before, river = valley
    assert land.surface["water"] is None and np.isfinite(before.water).any()
    changed = np.abs(land.surface["points"][:, 2] - before.z) > 1e-3
    near = np.hypot(land.surface["points"][:, 0], land.surface["points"][:, 1]) < 400.0
    wet = before.water > before.z - 0.05
    assert changed[near].any() and np.all(wet[near & changed])              # the land beside the river stays as it was
    r = river.pool.bed.river
    i = int(np.argmin(np.hypot(r.course.x - land.params.stage_x, r.course.y - land.params.stage_y)))
    tx, ty = r.course.tangents()
    x, y = r.course.x[i] + r.offset[i] * ty[i], r.course.y[i] - r.offset[i] * tx[i]
    top, deep = water_over(land.sampler, x, y)
    assert deep > 0.05 and top == pytest.approx(float(river.pool.water_at(x, y)), abs=0.1)
    with pytest.raises(ValueError, match="no river"):
        flat = terrain.generate(terrain.resolve({"preset": "flat", "resolution": 65}), 1)
        body.plan([{"preset": "mountain_river"}], flat, seed=1)


def test_the_surface_of_a_river_is_whole_and_moves(valley):
    land, _, river = valley
    r = river.pool.bed.river
    i = int(np.argmin(np.hypot(r.course.x - land.params.stage_x, r.course.y - land.params.stage_y)))
    tx, ty = r.course.tangents()
    eye = sheet.Eye(float(r.course.x[i] + r.offset[i] * ty[i]), float(r.course.y[i] - r.offset[i] * tx[i]), float(r.water[i]) + 2.0, 0.0, 50.0, 0.1)
    frames = []
    for t in (4.0, 4.04, 5.0):
        river.params.time = t
        made = body.surface(river, eye, body.state(river))
        assert np.isfinite(made.points).all() and all(np.isfinite(v).all() for v in made.layers.values())
        frames.append(made)
    near = np.hypot(frames[0].points[:, 0] - eye.x, frames[0].points[:, 1] - eye.y) < 30.0
    moved = [np.abs(f.points[near, 2] - frames[0].points[near, 2]).mean() for f in frames[1:]]
    assert 0.0 < moved[0] < 0.25 * moved[1] and moved[1] < 0.1


def test_water_over_land_and_water():
    land = SimpleNamespace(height_at=lambda x, y: np.asarray(x, np.float64), water_at=lambda x, y: np.where(np.asarray(x) < 1.0, 0.0, -np.inf))
    top, deep = water_over(land, np.array([-2.0, 0.5, 3.0]), np.zeros(3))
    assert top[0] == 0.0 and top[2] == -np.inf and np.allclose(deep, [2.0, 0.0, 0.0])
