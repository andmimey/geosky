"""Land bent into a ball. Plain numpy, no Blender."""

import numpy as np
import pytest

from geosky.ground import terrain, terrain_ball

RADIUS = 250.0
SPEC = {"preset": "meadow", "size": 300.0, "relief": 6.0, "feature_size": 90.0, "horizon_relief": 0.0, "resolution": 129, "fine_cell": 0.5}


@pytest.fixture(scope="module")
def flat():
    return terrain.generate(terrain.resolve(SPEC), 3)


@pytest.fixture(scope="module")
def ball():
    return terrain.generate(terrain.resolve({**SPEC, "world_radius": RADIUS}), 3)


def from_middle(points) -> np.ndarray:
    return np.linalg.norm(np.asarray(points, np.float64) + [0.0, 0.0, RADIUS], axis=1)


def test_land_without_a_radius_is_the_land_it_was(flat):
    assert "flat" not in flat.surface and "world_radius_m" not in flat.report
    assert flat.surface["points"][:, 2].min() > -20.0


def test_the_ball_is_closed_and_round(ball):
    s = ball.surface
    away = from_middle(s["points"])
    assert away.min() > RADIUS - 12.0 and away.max() < RADIUS + 12.0
    # A closed surface: every edge belongs to two faces, which run along it in opposite directions.
    first = np.concatenate([[0], np.cumsum(s["sizes"])[:-1]])
    following = np.arange(len(s["corners"])) + 1
    following[first + s["sizes"] - 1] = first
    a, b = s["corners"].astype(np.int64), s["corners"][following].astype(np.int64)
    n = len(s["points"])
    assert len(np.unique(a * n + b)) == len(a)
    assert np.array_equal(np.sort(a * n + b), np.sort(b * n + a))
    assert n - len(a) // 2 + len(s["sizes"]) == 2, "one piece without a hole"
    assert all(len(v) == n for v in s["layers"].values()) and len(np.unique(a)) == n


def test_the_ground_keeps_its_distances_and_heights(flat, ball):
    for x, y in ((0.0, 0.0), (60.0, -25.0), (-140.0, 90.0)):
        along = np.hypot(x, y)
        point = terrain_ball.bend(np.array([[x, y, 0.0]]), (0.0, 0.0), RADIUS)[0]
        assert np.arccos((point[2] + RADIUS) / RADIUS) * RADIUS == pytest.approx(along, abs=1e-4)
    rise = from_middle(ball.surface["points"]) - RADIUS
    kept = ball.surface["flat"]
    near = np.hypot(kept[:, 0], kept[:, 1]) < 0.75 * np.pi * RADIUS
    assert np.allclose(rise[near], kept[near, 2], atol=2e-3)


def test_the_sampler_stands_things_on_the_mesh(ball):
    points = ball.surface["points"].astype(np.float64)
    seen = points[(np.hypot(points[:, 0], points[:, 1]) < 0.8 * RADIUS) & (points[:, 2] > -RADIUS)][::37]
    off = np.abs(ball.sampler.height_at(seen[:, 0], seen[:, 1]) - seen[:, 2])
    # On a seam between two levels of the mesh, rounding decides which one a point is read from, and the coarser one
    # differs a little there.
    assert np.percentile(off, 95) < 1e-3 and off.max() < 0.5
    assert float(ball.sampler.height_at(0.0, 0.0)) == pytest.approx(0.0, abs=1e-3)
    assert ball.sampler.height_at(np.zeros(0), np.zeros(0)).shape == (0,)
    assert float(ball.sampler.height_at(9.0 * RADIUS, 0.0)) == pytest.approx(-RADIUS, abs=12.0)


def test_normals_and_slopes(flat, ball):
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-150.0, 150.0, (2, 400))
    d = 0.6
    h = ball.sampler.height_at
    n = np.stack([(h(x - d, y) - h(x + d, y)) / (2 * d), (h(x, y - d) - h(x, y + d)) / (2 * d), np.ones_like(x)], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    between = np.degrees(np.arccos(np.clip((n * ball.sampler.normal_at(x, y)).sum(axis=1), -1.0, 1.0)))
    assert np.median(between) < 1.0 and np.percentile(between, 95) < 4.0
    # Steepness is that of the flat land: a level meadow far down the side of the ball is still level.
    assert np.percentile(ball.sampler.slope_at(x, y), 95) == pytest.approx(np.percentile(flat.sampler.slope_at(x, y), 95), abs=2.0)


def test_water_bends_with_the_land():
    land = terrain.generate(terrain.resolve({**SPEC, "world_radius": RADIUS, "water_level": -1.0}), 3)
    x, y = np.meshgrid(np.linspace(-120.0, 120.0, 25), np.linspace(-120.0, 120.0, 25))
    wet = land.sampler.under_water(x, y)
    assert wet.any() and not wet.all()
    top = land.sampler.water_at(x[wet], y[wet])
    away = np.sqrt(x[wet] ** 2 + y[wet] ** 2 + (top + RADIUS) ** 2)
    assert np.allclose(away, RADIUS - 1.0, atol=0.6)
    assert (land.sampler.height_at(x[wet], y[wet]) < top).all()


def test_a_stage_beside_the_origin_is_the_top():
    land = terrain.generate(terrain.resolve({**SPEC, "world_radius": 100.0, "stage_x": 40.0, "stage_y": -10.0}), 3)
    top = land.surface["points"][land.surface["points"][:, 2].argmax()]
    assert np.hypot(top[0] - 40.0, top[1] + 10.0) < 60.0
    assert np.linalg.norm(land.surface["points"] - [40.0, -10.0, -100.0], axis=1).max() < 110.0
