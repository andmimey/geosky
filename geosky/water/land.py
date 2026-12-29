"""A drop on land: down the slope to the river, and away on it.

:func:`drop_on_land` samples the finished ground in a window around the start and hands it to
:func:`geosky.water.heights.run_down`. The land of :mod:`geosky.ground.terrain` already drains (its valleys were cut by
the very water that is followed here), so few hollows are left to fill.

:func:`float_down` carries a drop on a river: along the middle of the channel that the ground module laid out, bends
included, at the speed Manning's formula gives for the river's own depth and fall (R. Manning, "On the flow of water in
open channels and pipes", 1891). A course is stored from the lower end up, so the water runs toward smaller distances.
"""

from __future__ import annotations

import numpy as np

from . import heights, speed
from .path import AFLOAT, ON, Path, smooth


def on_river(river, s, across=0.0) -> np.ndarray:
    """Points on the water, (n, 3), at ``s`` meters up the valley. ``across`` runs from -1 to 1, bank to bank."""
    s = np.atleast_1d(np.asarray(s, np.float64))
    tx, ty = river.course.tangents()
    at = lambda table: np.interp(s, river.s, table)
    n = at(river.offset) + 0.5 * np.asarray(across) * at(river.main)
    return np.stack([at(river.course.x) + n * at(ty), at(river.course.y) - n * at(tx), at(river.water)], axis=1)


def nearest_on_river(river, x: float, y: float) -> float:
    """How far up the valley the middle of the channel comes nearest to (x, y)."""
    line = on_river(river, river.s)
    return float(river.s[int(np.argmin(np.hypot(line[:, 0] - x, line[:, 1] - y)))])


def float_down(river, s: float, distance: float | None = None, seconds: float | None = None, across: float = 0.0,
               step: float | None = None) -> Path:
    """The way of something that floats on ``river`` from ``s`` meters up the valley downstream.

    It ends after ``distance`` meters of valley, after ``seconds``, or where the river does.
    """
    step = step or river.course.step
    low = river.s[0] if distance is None else max(river.s[0], s - distance)
    places = np.linspace(s, low, max(2, int(np.ceil((s - low) / step)) + 1))
    points = on_river(river, places, across)
    run = np.linalg.norm(np.diff(points, axis=0), axis=1)
    middle = 0.5 * (places[1:] + places[:-1])
    pace = speed.flowing(np.interp(middle, river.s, river.depth), np.maximum(np.interp(middle, river.s, river.fall), 1e-4))
    time = np.concatenate([[0.0], np.cumsum(run / pace)])
    way = Path(points, time, np.full(len(points) - 1, AFLOAT, np.int8), "river")
    if seconds is not None and time[-1] > seconds:
        way = way.upto(int(np.searchsorted(time, seconds)))
    return way


def drop_on_land(sampler, start: tuple[float, float], river=None, reach: float = 400.0, cells: int = 401, inertia: float = 0.5,
                 ride: float = 0.0) -> Path:
    """The way of a drop that lands at (x, y) on terrain, to the water, a hollow or the edge of the window.

    ``sampler`` is a terrain's sampler. The window is ``reach`` meters to each side with ``cells`` points along a side. With a
    ``river`` the way can go on for ``ride`` meters down it.
    """
    xs = start[0] + np.linspace(-reach, reach, cells)
    ys = start[1] + np.linspace(-reach, reach, cells)
    x, y = np.meshgrid(xs, ys)
    z = sampler.height_at(x, y)
    cell = 2.0 * reach / (cells - 1)
    wet = np.zeros(z.shape, bool)
    if getattr(sampler, "under_water", None) is not None:
        wet = np.asarray(sampler.under_water(x, y), bool)
    rim = ~np.asarray(sampler.on_turf(x, y), bool) if getattr(sampler, "on_turf", None) is not None else None    # an island ends
    middle = 0.5 * (cells - 1)
    places, end = heights.run_down(z, (middle, middle), inertia=inertia, stop=wet if rim is None else wet | rim, receiver=heights.overflow(z, 1e-4 * cell))
    if rim is not None and end == heights.WATER:
        end = heights.EDGE
    flat = smooth(places, 2.0) * cell + [xs[0], ys[0]]
    points = np.column_stack([flat, sampler.height_at(flat[:, 0], flat[:, 1])])
    way = Path(points, speed.sliding_time(points, "land"), np.full(len(points) - 1, ON, np.int8), end)
    if end == heights.WATER and river is not None and ride > 0.0:
        down = float_down(river, nearest_on_river(river, *points[-1, :2]), distance=ride)
        # from the bank to the middle of the stream in the first stretch
        link = Path(np.stack([points[-1], down.points[0]]), np.array([0.0, float(np.linalg.norm(points[-1] - down.points[0])) / 0.5]),
                    np.array([AFLOAT], np.int8), "river")
        way = way.then(link).then(down)
    return way
