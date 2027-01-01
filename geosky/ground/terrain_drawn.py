"""Land whose near shapes are drawn at every point of the mesh: the stony desert plain, the sand sea and the tundra. Pure numpy.

Hills and mountains are worked out on grids by erosion. The land here is too even for that: what makes it is a bank half a meter high, a crest
of sand or a frost crack, all finer than such a grid. So only the wide land (far ranges, the slope of a plain) comes from grids,
and :func:`draw` adds the rest as fine as each part of the mesh can carry it.
"""

from __future__ import annotations

import numpy as np

from . import terrain_erosion as erosion
from .terrain_desert import _axes, plain, sand_sea
from .terrain_noise import fbm2, noise2, ridged2
from .terrain_shape import MESH_REACH, Grid, match_parent, rim_rise, smoothstep
from .terrain_tundra import tundra

#: landform -> what draws it: ``(x, y, cell, params, seed)`` to heights in meters and layers for the shader
DRAWN = {"desert_plain": plain, "sand_sea": sand_sea, "tundra": tundra}
WIDE = 26000.0              # width in meters of the grid that carries far ranges


def draw(x, y, cell, p, seed: int) -> tuple[np.ndarray, dict]:
    """What to add to the wide land at points, for a mesh whose cells are ``cell`` meters wide (a number, or one for each point)."""
    return DRAWN[p.landform](np.asarray(x, np.float64), np.asarray(y, np.float64), np.maximum(cell, 1e-6), p, seed)


def _ranges(x, y, p, seed: int) -> np.ndarray:
    """0 on the plain and up to 1 inside the far mountains, which stand in separate ranges with an abrupt foot."""
    along, side = _axes(x, y, p.view_direction)
    bend = 900.0 * fbm2(side / 5200.0, along / 5200.0, seed + 1501, 3)
    # One range closes the view. Its ends run out on both sides, and others lie where they fall.
    near = 1.0 - np.hypot((along - 1.35 * p.peaks_distance + bend) / (0.35 * p.peaks_distance), (side + 0.35 * p.peaks_distance + bend) / (1.25 * p.peaks_distance))
    others = 1.5 * fbm2(x / 9000.0, y / 9000.0, seed + 1502, 3) - 0.35 + 0.55 * noise2(x / 2100.0, y / 2100.0, seed + 1503)
    open_ = smoothstep(0.75 * p.peaks_distance, 1.5 * p.peaks_distance, np.hypot(x, y))
    ragged = 0.35 * noise2(x / 1500.0, y / 1500.0, seed + 1504) + 0.16 * fbm2(x / 520.0, y / 520.0, seed + 1505, 3)
    return np.clip(np.maximum(near, others * open_) + ragged * open_, 0.0, 1.0)


def wide_grids(p, seed: int) -> list[Grid]:
    """The land without its near shapes, widest grid first."""
    extent, n = 2.1 * MESH_REACH, 321
    outer = Grid(-extent / 2, -extent / 2, extent / (n - 1), np.zeros((n, n), np.float32))
    n = min(p.resolution, 513)
    inner = Grid(-WIDE / 2, -WIDE / 2, WIDE / (n - 1), np.zeros((n, n), np.float32))
    for grid in (outer, inner):
        x, y = grid.mesh_axes()
        z = np.zeros_like(x)
        if p.horizon_relief > 0.0 and p.landform == "desert_plain":
            z = z + p.horizon_relief * (_carved if grid is inner else _rough)(grid, _ranges(x, y, p, seed), p, seed)
        elif p.horizon_relief > 0.0:
            away = smoothstep(1500.0, 7000.0, np.hypot(x, y))
            z = z + p.horizon_relief * away * np.clip(0.45 + 0.9 * fbm2(x / 6500.0, y / 6500.0, seed + 1511, 4, gain=0.42), 0.0, None)
        if grid is outer:
            z = z + rim_rise(x, y, 0.012)
        grid.z = z.astype(np.float32)
    match_parent(inner, outer)
    return [outer, inner]


def _rough(grid: Grid, inside: np.ndarray, p, seed: int) -> np.ndarray:
    x, y = grid.mesh_axes()
    return inside ** 0.8 * (0.35 + 0.75 * ridged2(x / 3600.0, y / 3600.0, seed + 1521, 3, gain=0.5))


def _carved(grid: Grid, inside: np.ndarray, p, seed: int) -> np.ndarray:
    """Mountains as a share of their greatest height, cut into spurs and ravines by the rain that falls on them."""
    x, y = grid.mesh_axes()
    lift = (smoothstep(0.02, 0.45, inside) * (0.45 + 0.75 * np.clip(0.5 + fbm2(x / 1900.0, y / 1900.0, seed + 1522, 3), 0.0, 1.2))).astype(np.float32)
    height, steps = max(p.horizon_relief, 1.0), 45
    rise = lift * height / 30.0
    start = np.where(inside > 0.02, 0.05 * height * lift * (1.0 + 1.6 * fbm2(x / 480.0, y / 480.0, seed + 1523, 4)), -1.0).astype(np.float32)
    rng = np.random.default_rng([seed & 0xFFFFFFFF, 1524])
    # Streams that drain a square kilometer settle at a slope of about one in six.
    strength = 1.7 * max(p.erosion, 0.05) * height / 30.0 / (0.17 * 1.0e6 ** 0.45)
    z = erosion.incise(start, grid.cell, rise, steps, strength=strength, creep=0.03 * grid.cell, tangent=np.float32(np.tan(np.radians(p.talus_angle))), rng=rng, sea=0.0)
    z = np.clip(z, 0.0, None) / height
    z = z / max(float(np.percentile(z[inside > 0.3], 99.7)) if (inside > 0.3).any() else 1.0, 1e-3)
    # Fans of gravel lean against the foot of the mountains and run together into one long slope.
    foot = 1.0 - smoothstep(0.0, 0.10, z)
    return z + foot * (0.10 * erosion.blur(z.astype(np.float32), 420.0 / grid.cell) + 0.16 * erosion.blur(z.astype(np.float32), 1100.0 / grid.cell))
