"""Light inside and around tree crowns.

Leaf area is binned into a voxel grid. For a set of sky directions the grid is swept from the
top layer down, attenuating light through each layer (Beer-Lambert) and shearing the result
sideways so that it follows the direction's slope. The outcome, for every cell, is the
fraction of sky light that arrives (``exposure``) and the mean direction it arrives from
(``direction``), which buds use to decide how much and which way to grow.

Anything that blocks light can be added as extra density: other trees, walls, terrain.
"""

from __future__ import annotations

import numpy as np

from .. import native


def sky_directions(sun_bias=None, direct_fraction: float = 0.0):
    """Sample directions over the sky dome with weights that sum to one.

    The weights follow a standard overcast sky, brighter overhead than at the horizon.
    ``sun_bias`` (a vector toward the average sun) and ``direct_fraction`` shift part of the
    weight toward one side, for trees that grow leaning to the light.
    """
    dirs = [(0.0, 0.0, 1.0)]
    weights = [0.214 * 1.0]
    for el_deg, count, band, phase in ((60.0, 6, 1.627, 0.0), (30.0, 8, 2.815, 0.5)):
        el = np.radians(el_deg)
        radiance = (1.0 + 2.0 * np.sin(el)) / 3.0
        for k in range(count):
            az = 2.0 * np.pi * (k + phase) / count
            dirs.append((np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)))
            weights.append(band * radiance / count)
    dirs = np.asarray(dirs, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights /= weights.sum()
    if sun_bias is not None and direct_fraction > 0.0:
        s = np.asarray(sun_bias, dtype=np.float64)
        s = s / (np.linalg.norm(s) + 1e-12)
        k = np.clip(dirs @ s, 0.0, None) ** 6
        if k.sum() > 0:
            weights = (1.0 - direct_fraction) * weights + direct_fraction * k / k.sum()
    return dirs, weights


class LightField:
    """Sky exposure on a voxel grid."""

    def __init__(self, cell: float = 0.3, sun_bias=None, direct_fraction: float = 0.0, max_cells: int = 6_000_000):
        self.cell = float(cell)
        self.max_cells = max_cells
        self.dirs, self.weights = sky_directions(sun_bias, direct_fraction)
        self.open_exposure = 1.0
        self.open_direction = (self.weights[:, None] * self.dirs).sum(axis=0)
        self.origin = np.zeros(3)
        self.shape = (1, 1, 1)
        self.h = self.cell
        self.exposure = np.ones((1, 1, 1), dtype=np.float32)
        self.direction = np.tile(self.open_direction.astype(np.float32), (1, 1, 1, 1))

    def build(self, points: np.ndarray, optical_area: np.ndarray, blockers=None, pad: float = 1.0,
              extents=()) -> None:
        """Compute the field for leaves at ``points``.

        ``optical_area`` is each point's leaf area times its extinction coefficient (m2).
        ``blockers`` is an optional callable ``f(xyz) -> optical density per meter`` for things
        other than leaves that stop light. ``extents`` are extra (lo, hi) boxes the grid must
        cover, so that blockers standing apart from the crowns still cast their shade.
        """
        if len(points) == 0:
            self.__init__(self.cell, max_cells=self.max_cells)
            return
        lo = points.min(axis=0) - pad
        hi = points.max(axis=0) + pad
        for e_lo, e_hi in extents:
            lo = np.minimum(lo, np.asarray(e_lo, dtype=np.float64))
            hi = np.maximum(hi, np.asarray(e_hi, dtype=np.float64))
        h = self.cell
        dims = np.maximum(np.ceil((hi - lo) / h).astype(int) + 1, 2)
        while dims.prod() > self.max_cells:
            h *= 1.25
            dims = np.maximum(np.ceil((hi - lo) / h).astype(int) + 1, 2)
        nx, ny, nz = (int(d) for d in dims)
        self.h = h
        self.origin = lo
        self.shape = (nz, ny, nx)
        ijk = np.clip(((points - lo) / h).astype(np.int64), 0, dims - 1)
        flat = (ijk[:, 2] * ny + ijk[:, 1]) * nx + ijk[:, 0]
        # optical depth per meter of path through a cell
        rho = np.bincount(flat, weights=optical_area, minlength=nz * ny * nx).reshape(nz, ny, nx) / h ** 3
        if blockers is not None:
            zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
            centers = lo + (np.stack([xx, yy, zz], axis=-1) + 0.5) * h
            rho = rho + blockers(centers.reshape(-1, 3)).reshape(nz, ny, nx)
        if native.core:
            # Directions of one slope lose the same share in a cell, and only cells that hold something take any.
            cells = np.flatnonzero(rho)
            slopes, group = np.unique(self.dirs[:, 2], return_inverse=True)
            passed = np.exp(-rho.ravel()[cells] * (h / slopes)[:, None])
            self.exposure, self.direction = native.core.light_sweep(self.shape, cells, passed, group, self.dirs, self.weights)
            return
        exposure = np.zeros((nz, ny, nx), dtype=np.float64)
        direction = np.zeros((nz, ny, nx, 3), dtype=np.float64)
        for d, w in zip(self.dirs, self.weights):
            sx, sy = d[0] / d[2], d[1] / d[2]
            att_all = np.exp(-rho * (h / d[2]))
            fx, fy = int(np.floor(sx)), int(np.floor(sy))
            ax, ay = sx - fx, sy - fy
            px, py = abs(fx) + 2, abs(fy) + 2
            arriving = np.ones((ny, nx))
            trans = np.empty((nz, ny, nx))
            padded = np.ones((ny + 2 * py, nx + 2 * px))
            for k in range(nz - 1, -1, -1):
                trans[k] = arriving
                if k == 0:
                    break
                padded[py:py + ny, px:px + nx] = arriving * att_all[k]
                y0, x0 = py + fy, px + fx
                arriving = (
                    (1 - ay) * (1 - ax) * padded[y0:y0 + ny, x0:x0 + nx]
                    + (1 - ay) * ax * padded[y0:y0 + ny, x0 + 1:x0 + 1 + nx]
                    + ay * (1 - ax) * padded[y0 + 1:y0 + 1 + ny, x0:x0 + nx]
                    + ay * ax * padded[y0 + 1:y0 + 1 + ny, x0 + 1:x0 + 1 + nx]
                )
            exposure += w * trans
            direction += (w * trans)[..., None] * d
        self.exposure = exposure.astype(np.float32)
        self.direction = direction.astype(np.float32)

    def sample(self, points: np.ndarray):
        """Exposure (0 to 1) and mean light direction at ``points``."""
        nz, ny, nx = self.shape
        if nz * ny * nx <= 1:
            return (np.full(len(points), self.open_exposure),
                    np.tile(self.open_direction, (len(points), 1)))
        if native.core:
            return native.core.light_sample(points, self.origin.tolist(), self.h, self.exposure, self.direction,
                                            self.open_exposure, self.open_direction.tolist())
        g = (points - self.origin) / self.h
        i = g.astype(np.int64)
        inside = np.all((g >= 0) & (i < np.array([nx, ny, nz])), axis=1)
        i = np.clip(i, 0, np.array([nx, ny, nz]) - 1)
        exp = self.exposure[i[:, 2], i[:, 1], i[:, 0]].astype(np.float64)
        dirn = self.direction[i[:, 2], i[:, 1], i[:, 0]].astype(np.float64)
        exp = np.where(inside, exp, self.open_exposure)
        dirn = np.where(inside[:, None], dirn, self.open_direction)
        return exp, dirn
