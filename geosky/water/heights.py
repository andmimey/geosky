"""A drop on a surface given as heights on a grid: down the steepest way, with a little inertia.

:func:`run_down` is the kernel. It works on any grid of values that water goes down in. For land that
is the height of the ground. For a wall such as bark it is the height along the wall plus the relief
times a factor (see :mod:`geosky.water.trunk`), so one rule serves both.

The direction at a point is the slope between the grid's points and not one of eight compass points
(as D. G. Tarboton argues for in "A new method for the determination of flow directions and upslope
areas in grid digital elevation models", Water Resources Research 33, 1997). Real ground is full of
small hollows that fill and spill. A drop that comes to rest in one is passed on by the drainage that
:mod:`geosky.ground.terrain_erosion` works out for the filled surface, over the lowest place in the
rim, until it is lower than it was; then it runs on by itself.
"""

from __future__ import annotations

import numpy as np

from ..ground import terrain_erosion as erosion

#: Why a run ends.
WATER, HOLLOW, EDGE, LONG = "water", "hollow", "edge", "long"


def bilinear(values: np.ndarray, x, y):
    """Values of a grid at points given in cells: ``x`` along the second axis, ``y`` along the first."""
    ny, nx = values.shape
    x, y = np.clip(x, 0.0, nx - 1.000001), np.clip(y, 0.0, ny - 1.000001)
    i, j = np.asarray(x).astype(np.int64), np.asarray(y).astype(np.int64)
    tx, ty = x - i, y - j
    return ((values[j, i] * (1.0 - tx) + values[j, i + 1] * tx) * (1.0 - ty)
            + (values[j + 1, i] * (1.0 - tx) + values[j + 1, i + 1] * tx) * ty)


def run_down(level: np.ndarray, start: tuple[float, float], inertia: float = 0.6, step: float = 0.5,
             stop: np.ndarray | None = None, receiver: np.ndarray | None = None, limit: int = 200000) -> tuple[np.ndarray, str]:
    """Follow water down ``level`` from ``start``. Returns the places passed and why the way ends.

    Everything is in cells: ``start`` and the places are ``(x, y)`` with ``x`` along the second axis.
    ``inertia`` (0 to 1) is how much of its last direction the drop keeps at each ``step``. ``stop`` marks
    cells where the way ends (a river, a lake). ``receiver`` gives for every cell the flat index of the
    cell its water runs to once all hollows are full (see :func:`overflow`); without it the way ends in
    the first hollow.
    """
    ny, nx = level.shape
    down_y, down_x = np.gradient(-level.astype(np.float64))
    x, y = float(start[0]), float(start[1])
    way = [(x, y)]
    dx = dy = 0.0
    lowest, since = float(bilinear(level, x, y)), 0
    patience = int(np.ceil(3.0 / step))       # steps without getting lower that count as standing still
    while len(way) < limit:
        if not (1.0 <= x <= nx - 2.0 and 1.0 <= y <= ny - 2.0):
            return np.array(way), EDGE
        if stop is not None and stop[int(round(y)), int(round(x))]:
            return np.array(way), WATER
        gx, gy = float(bilinear(down_x, x, y)), float(bilinear(down_y, x, y))
        size = np.hypot(gx, gy)
        if size > 0.0:
            dx, dy = inertia * dx + (1.0 - inertia) * gx / size, inertia * dy + (1.0 - inertia) * gy / size
        size = np.hypot(dx, dy)
        if size > 1e-9:
            dx, dy = dx / size, dy / size
            x, y = x + step * dx, y + step * dy
            way.append((x, y))
        here = float(bilinear(level, x, y))
        if here < lowest - 1e-12:
            lowest, since = here, 0
            continue
        since += 1
        if since < patience and size > 1e-9:
            continue
        # At rest in a hollow: go back to its lowest point, and leave over the rim if there is a way out.
        del way[len(way) - min(since, len(way) - 1):]
        x, y = way[-1]
        if receiver is None:
            return np.array(way), HOLLOW
        cell, crossed = int(round(y)) * nx + int(round(x)), False
        while receiver[cell] != cell:
            cell = int(receiver[cell])
            way.append((float(cell % nx), float(cell // nx)))
            if stop is not None and stop.ravel()[cell]:
                return np.array(way), WATER
            if level.ravel()[cell] < lowest - 1e-12:
                crossed = True
                break
        if not crossed:
            return np.array(way), EDGE if erosion.edge_mask((ny, nx)).ravel()[cell] else HOLLOW
        ax, ay = way[-2] if len(way) > 1 else way[-1]
        x, y = way[-1]
        dx, dy = x - ax, y - ay
        lowest, since = float(level.ravel()[cell]), 0
    return np.array(way), LONG


def overflow(level: np.ndarray, least: float) -> np.ndarray:
    """For every cell the flat index of the next cell on the way out when all hollows are full.

    ``least`` is the fall from cell to cell given to the surface of a full hollow, in the units of
    ``level``; take it far smaller than the real relief."""
    filled = erosion.fill_pits(level.astype(np.float64), slope_step=least, max_passes=400)
    return erosion.receivers(filled, 1.0)[0]
