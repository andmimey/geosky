"""From heightfields to one watertight mesh and a height sampler, in pure numpy.

The mesh is made of nested square levels. Going out from the finest level, each one has cells
twice the size of the one inside it, so the land is detailed near the viewer and still reaches
far past the horizon. Where two levels meet, the larger cells get a fifth corner at the
midpoint of the shared side, so the surface has no cracks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .terrain_shape import Grid, sample_points


@dataclass
class Level:
    """One square ring of the mesh: a grid, and the part of it covered by the finer level."""

    grid: Grid
    hole: tuple[int, int, int, int] | None = None  # i0, j0, i1, j1 in this level's vertices


def plan_levels(size: float, resolution: int, focus: tuple[float, float], fine_cell: float, reach: float,
                half_cells: int | None = None) -> tuple[list[tuple[float, float, float, int, int]], list]:
    """Layout of the nested levels, finest first.

    Returns ``(x0, y0, cell, nx, ny)`` per level (counts of vertices) and the hole of each. ``half_cells`` is how many cells a level
    reaches out from the focus at least; land whose shape lies in the mesh alone needs more of them.
    """
    base_cells = resolution - 1
    cell = size / base_cells
    half_cells = max(24, half_cells or base_cells // 6)
    # Rectangles are kept in units of each level's own cells, measured from the corner of the area.
    rects: list[tuple[int, int, int, int, int]] = [(0, 0, 0, base_cells, base_cells)]
    k = 0
    while cell / 2 ** k > fine_cell * 1.42:
        k += 1
        c = cell / 2 ** k
        outer = rects[0]
        lo_lim = (2 * (outer[1] + 2), 2 * (outer[2] + 2))
        hi_lim = (2 * (outer[3] - 2), 2 * (outer[4] - 2))
        rect = []
        for axis in (0, 1):
            width = min(2 * half_cells, hi_lim[axis] - lo_lim[axis])
            middle = (focus[axis] + size / 2) / c
            start = int(np.clip(2 * round((middle - width / 2) / 2), lo_lim[axis], hi_lim[axis] - width))
            rect.append((start, start + width))
        rects.insert(0, (k, rect[0][0], rect[1][0], rect[0][1], rect[1][1]))
    level = 0
    while True:
        level -= 1
        _, i0, j0, i1, j1 = rects[-1]
        c = cell * 2 ** -level
        i0, j0, i1, j1 = i0 // 2, j0 // 2, i1 // 2, j1 // 2
        center = (base_cells / 2) / 2 ** -level
        half = int(np.ceil(max((i1 - i0) / 2 + 6, half_cells)))
        rect = []
        for a, b in ((i0, i1), (j0, j1)):
            lo = 2 * int(np.floor(min(a - 4, center - half) / 2))
            hi = 2 * int(np.ceil(max(b + 4, center + half) / 2))
            rect.append((lo, hi))
        rects.append((level, rect[0][0], rect[1][0], rect[0][1], rect[1][1]))
        if half * c > reach:
            break
    plans, holes = [], []
    for n, (k, i0, j0, i1, j1) in enumerate(rects):
        c = cell / 2 ** k if k >= 0 else cell * 2 ** -k
        plans.append((-size / 2 + i0 * c, -size / 2 + j0 * c, c, i1 - i0 + 1, j1 - j0 + 1))
        if n == 0:
            holes.append(None)
        else:
            _, a0, b0, a1, b1 = rects[n - 1]
            holes.append((a0 // 2 - i0, b0 // 2 - j0, a1 // 2 - i0, b1 // 2 - j0))
    return plans, holes


def weld_levels(levels: list[Level]) -> None:
    """Copy heights from each finer level onto the vertices it shares with the next one."""
    for inner, outer in zip(levels, levels[1:]):
        i0, j0, i1, j1 = outer.hole
        outer.grid.z[j0:j1 + 1, i0:i1 + 1] = inner.grid.z[::2, ::2]


def mesh_arrays(levels: list[Level]) -> dict[str, np.ndarray]:
    """Vertices, face sizes and face corners of the whole surface, plus where each vertex came from."""
    points, origin = [], []
    quads, pentagons = [], []
    offset = 0
    inner_index = None
    for n, level in enumerate(levels):
        g = level.grid
        ny, nx = g.z.shape
        owned = np.ones((ny, nx), bool)
        index = np.full((ny, nx), -1, np.int64)
        if level.hole is not None:
            i0, j0, i1, j1 = level.hole
            owned[j0:j1 + 1, i0:i1 + 1] = False
            index[j0:j1 + 1, i0:i1 + 1] = inner_index[::2, ::2]
        count = int(owned.sum())
        index[owned] = offset + np.arange(count)
        offset += count
        jj, ii = np.nonzero(owned)
        points.append(np.stack([g.x0 + ii * g.cell, g.y0 + jj * g.cell, g.z[owned]], axis=1))
        origin.append(np.stack([np.full(count, n), jj * nx + ii], axis=1))
        cells = np.ones((ny - 1, nx - 1), bool)
        if level.hole is not None:
            cells[j0:j1, i0:i1] = False
            pentagons.append(_seam_cells(index, inner_index, level.hole))
            cells[j0 - 1, i0:i1] = cells[j1, i0:i1] = False
            cells[j0:j1, i0 - 1] = cells[j0:j1, i1] = False
        a = index[:-1, :-1][cells]
        quads.append(np.stack([a, index[:-1, 1:][cells], index[1:, 1:][cells], index[1:, :-1][cells]], axis=1))
        inner_index = index
    quads = np.concatenate(quads)
    pentagons = np.concatenate(pentagons) if pentagons else np.zeros((0, 5), np.int64)
    return {
        "points": np.concatenate(points).astype(np.float32),
        "origin": np.concatenate(origin),
        "sizes": np.concatenate([np.full(len(quads), 4), np.full(len(pentagons), 5)]).astype(np.int32),
        "corners": np.concatenate([quads.ravel(), pentagons.ravel()]).astype(np.int32),
    }


def _seam_cells(index: np.ndarray, inner: np.ndarray, hole: tuple[int, int, int, int]) -> np.ndarray:
    """Five-cornered cells around the finer level, counter-clockwise seen from above."""
    i0, j0, i1, j1 = hole
    i, j = np.arange(i0, i1), np.arange(j0, j1)
    ki, kj = 2 * (i - i0) + 1, 2 * (j - j0) + 1
    south = np.stack([index[j0 - 1, i], index[j0 - 1, i + 1], index[j0, i + 1], inner[0, ki], index[j0, i]], 1)
    north = np.stack([index[j1, i], inner[-1, ki], index[j1, i + 1], index[j1 + 1, i + 1], index[j1 + 1, i]], 1)
    west = np.stack([index[j, i0 - 1], index[j, i0], inner[kj, 0], index[j + 1, i0], index[j + 1, i0 - 1]], 1)
    east = np.stack([index[j, i1], index[j, i1 + 1], index[j + 1, i1 + 1], index[j + 1, i1], inner[kj, -1]], 1)
    return np.concatenate([south, north, west, east])


def grid_normals(grid: Grid) -> np.ndarray:
    """Unit surface normals at every vertex of a grid."""
    gy, gx = np.gradient(grid.z.astype(np.float64), grid.cell)
    n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    return (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(np.float32)


class Sampler:
    """Height and slope of the finished ground at any point. Works without Blender.

    Other modules stand things on the ground with it::

        z = sampler.height_at(x, y)          # x, y: numbers or arrays, in meters
        n = sampler.normal_at(x, y)          # unit normals, shape (..., 3)
        s = sampler.slope_at(x, y)           # steepness in degrees
        w = sampler.layer_at("flow", x, y)   # any stored layer, see ``layers``
    """

    pools: tuple = ()                     # still water and seas laid into the land by geosky.water.basin

    def __init__(self, levels: list[Level], water_level: float | None = None):
        self.levels = levels
        self.water_level = water_level
        self.layers = sorted(levels[0].grid.layers)
        self.refresh()

    def refresh(self) -> None:
        """Work the normals out again, after the heights have been changed."""
        self._normals = [grid_normals(level.grid) for level in self.levels]

    def _lookup(self, x, y, pick) -> np.ndarray:
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        shape = x.shape
        x, y = x.ravel(), y.ravel()
        out = None
        todo = np.ones(x.size, bool)
        for n, level in enumerate(self.levels):
            g = level.grid
            ny, nx = g.z.shape
            inside = todo.copy()
            if n < len(self.levels) - 1:
                inside &= (x >= g.x0) & (x <= g.x0 + (nx - 1) * g.cell)
                inside &= (y >= g.y0) & (y <= g.y0 + (ny - 1) * g.cell)
            if not inside.any():
                continue
            values = pick(n, level, x[inside], y[inside])
            if out is None:
                out = np.zeros((x.size, *values.shape[1:]), np.float64)
            out[inside] = values
            todo &= ~inside
        if out is None:  # asked about no points at all, as litter does when no leaf is in the air
            out = np.asarray(pick(0, self.levels[0], x, y), np.float64)
        return out.reshape((*shape, *out.shape[1:]))

    def height_at(self, x, y) -> np.ndarray:
        """Ground height in meters."""
        return self._lookup(x, y, lambda n, level, px, py: sample_points(level.grid, px, py))

    def normal_at(self, x, y) -> np.ndarray:
        """Unit normal of the ground, last axis x, y, z."""
        def pick(n, level, px, py):
            v = self._normals[n]
            out = np.stack([sample_points(level.grid, px, py, v[..., k]) for k in range(3)], axis=1)
            return out / np.linalg.norm(out, axis=1, keepdims=True)
        return self._lookup(x, y, pick)

    def slope_at(self, x, y) -> np.ndarray:
        """Steepness of the ground in degrees from level."""
        return np.degrees(np.arccos(np.clip(self.normal_at(x, y)[..., 2], -1.0, 1.0)))

    def layer_at(self, name: str, x, y) -> np.ndarray:
        """Value of a stored layer (see ``layers``) at points."""
        return self._lookup(x, y, lambda n, level, px, py: sample_points(level.grid, px, py, level.grid.layers[name]))

    def water_at(self, x, y) -> np.ndarray:
        """Height of the water surface, minus infinity where there is no water."""
        out = np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), -np.inf)
        if "wet" in self.layers:
            out = self.layer_at("wet", x, y)
            out = np.where(np.isfinite(out), out, -np.inf)
        return self._with_pools(out, x, y)

    def _with_pools(self, level, x, y) -> np.ndarray:
        for pool in self.pools:
            level = np.maximum(level, pool.water_at(x, y))
        return level if self.water_level is None else np.maximum(level, self.water_level)

    def under_water(self, x, y) -> np.ndarray:
        """True where the ground lies below the water surface."""
        return self.height_at(x, y) < self.water_at(x, y)


class PointSampler(Sampler):
    """The same questions, answered by working out the ground anew at each point.

    ``heights(x, y)`` takes flat arrays and returns the ground and the river's water height (or None).
    """

    def __init__(self, heights, water_level: float | None = None):
        self._heights, self.water_level, self.layers = heights, water_level, []

    def _at(self, x, y) -> tuple[np.ndarray, np.ndarray | None]:
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        z, wet = self._heights(x.ravel(), y.ravel())
        return z.reshape(x.shape), None if wet is None else wet.reshape(x.shape)

    def height_at(self, x, y) -> np.ndarray:
        return self._at(x, y)[0].astype(np.float64)

    def normal_at(self, x, y) -> np.ndarray:
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        d = 0.5
        gx = (self.height_at(x + d, y) - self.height_at(x - d, y)) / (2.0 * d)
        gy = (self.height_at(x, y + d) - self.height_at(x, y - d)) / (2.0 * d)
        n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def layer_at(self, name: str, x, y) -> np.ndarray:
        raise KeyError(f"No layer {name!r}: a mesh fitted to one view stores no layers for its sampler")

    def water_at(self, x, y) -> np.ndarray:
        wet = self._at(x, y)[1]
        out = np.full(np.shape(self.height_at(x, y)), -np.inf) if wet is None else wet
        return self._with_pools(out, x, y)
