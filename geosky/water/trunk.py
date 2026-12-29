"""A drop on a trunk: down the bark, in the furrows.

The bark is laid flat, as a grid of heights: columns go around the trunk, rows go up it, and the
value is how far the bark stands out. Gravity pulls the drop straight down the trunk. On a wall that is plumb gravity
has no part that points into a furrow, yet water is found there, because water wets bark: its skin
pulls it into any hollow narrower than a few millimeters, where it can touch more of the surface (how furrows
gather stemflow is described by D. F. Levia and E. E. Frost, "A review and evaluation of stemflow
literature in the hydrologic and biogeochemical cycles of forested and agricultural ecosystems", Journal
of Hydrology 274, 2003). Both pulls are written as one height that water goes down in: the height up the trunk plus
``draw`` times the relief, averaged over the width of the drop, which feels nothing smaller than
itself. Where a furrow closes toward its lower end the water fills it and spills over the lowest place in the rim.
"""

from __future__ import annotations

import numpy as np

from ..ground.terrain_erosion import blur
from . import heights, speed
from .path import ON, Path, smooth

DRAW = 1.6             # pull into a hollow against the pull of gravity, per unit of slope across the trunk
DROP = 0.004           # width in meters of a drop on bark


def pull(relief: np.ndarray, cell: float, draw: float = DRAW, drop: float = DROP) -> np.ndarray:
    """The height that water on a plumb wall goes down in, in cells. Rows of ``relief`` (meters) go up the wall."""
    felt = blur(relief.astype(np.float64), 0.5 * drop / cell)
    return np.arange(relief.shape[0], dtype=np.float64)[:, None] + draw * felt / cell


def down_bark(relief: np.ndarray, cell: float, start: tuple[float, float], draw: float = DRAW, drop: float = DROP,
              inertia: float = 0.75, way_out: tuple | None = None) -> tuple[np.ndarray, str]:
    """Follow a drop down unrolled bark. ``start`` and the returned line are in meters ``(across, up)`` from the lower left corner.

    ``way_out`` is what :func:`prepare` returns; pass it to follow many drops on one piece of bark without
    working it out again.
    """
    level, receiver = way_out or prepare(relief, cell, draw, drop)
    way, end = heights.run_down(level, (start[0] / cell, start[1] / cell), inertia=inertia, receiver=receiver)
    # A drop is wider than the cells it crosses, so it does not turn in less than its own width.
    return smooth(way * cell, drop), end


def prepare(relief: np.ndarray, cell: float, draw: float = DRAW, drop: float = DROP) -> tuple[np.ndarray, np.ndarray]:
    """The height water goes down in and the way out of its hollows, for :func:`down_bark`."""
    level = pull(relief, cell, draw, drop)
    # Water leaves a piece of bark at its lower edge only: the bark goes on at the other three.
    walled = level.copy()
    walled[-1], walled[:, 0], walled[:, -1] = (level.max() + 1.0,) * 3
    return level, heights.overflow(walled, 1e-4)


def drop_on_bark(bark, start: float, top: float | None = None, draw: float = DRAW, drop: float = DROP, way_out=None) -> tuple[Path, np.ndarray]:
    """The way of a drop down a piece of trunk.

    ``bark`` is what ``geosky.wet.unroll`` returns. The drop starts ``start`` meters right of the middle, at the upper edge
    or ``top`` meters above the lower one. Returns the way in the world, and the same way on the
    unrolled bark in meters, for :func:`geosky.water.trail.trail_map`.
    """
    rows, columns = bark.height.shape
    at = (0.5 * (columns - 1) * bark.cell + start, (rows - 3) * bark.cell if top is None else top)
    flat, end = down_bark(bark.height, bark.cell, at, draw, drop, way_out=way_out)
    points = bark.surface(flat[:, 0], flat[:, 1])
    return Path(points, speed.sliding_time(points, "bark"), np.full(len(points) - 1, ON, np.int8), end), flat
