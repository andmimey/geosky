"""A mesh fitted to one view, for wide landscapes seen from a fixed place. Pure numpy.

The nested squares of :mod:`terrain_mesh` serve any camera, but they spend most of their points
where one particular picture does not look. Here the points lie on circles around the stage, each a
fixed share farther out than the last, and on rays that stand close together inside the view and
far apart outside it. Every part of the picture then gets cells of about the same size on
screen, from the slope in front of the camera to the last ridge, and the land beside and behind
the camera is still there to cast shadows.

The points never move, so everything about them that does not change from one stage of a history to
the next (noise, river coordinates) is worked out once and kept in ``memo``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .terrain_noise import noise2
from .terrain_shape import Grid, smoothstep


@dataclass
class Fan:
    """Points on circles and rays around ``center``. Arrays have shape (rings, rays)."""

    center: tuple[float, float]
    radius: np.ndarray
    angle: np.ndarray
    memo: dict = field(default_factory=dict)

    def __post_init__(self):
        r = self.radius[:, None]
        self.x = (self.center[0] + r * np.sin(self.angle)).astype(np.float64)
        self.y = (self.center[1] + r * np.cos(self.angle)).astype(np.float64)
        self.cell = np.broadcast_to(np.gradient(self.radius)[:, None], self.x.shape).astype(np.float32)

    def cell_at(self, r: np.ndarray) -> np.ndarray:
        return np.interp(r, self.radius, np.gradient(self.radius))


def plan_fan(center: tuple[float, float], bearing: float, width: float, columns: int, nearest: float,
             detail_to: float, reach: float) -> Fan:
    """Lay out a fan with ``columns`` rays across a view ``width`` degrees wide toward ``bearing``.

    ``nearest`` is the distance in meters where fine rings begin and ``detail_to`` where they end.
    """
    step = np.radians(width) / (columns - 1)
    inside = np.linspace(-0.5, 0.5, columns) * np.radians(width)
    # Outside the view the rays spread out quickly, up to two degrees apart.
    outside, gap, angle = [], step, inside[-1]
    while angle < np.pi:
        gap = min(gap * 1.12, np.radians(2.0))
        angle += gap
        outside.append(angle)
    outside = np.array(outside)
    outside = inside[-1] + (outside - inside[-1]) * (np.pi - inside[-1]) / (outside[-1] - inside[-1])
    angles = np.concatenate([-outside[:-1][::-1], inside, outside]) + np.radians(bearing)
    radius, r = [], 0.02 * nearest
    while r < reach:
        radius.append(r)
        # A slope that faces the camera shows its cells almost square on, so depth needs nearly as many
        # points as width.
        share = 2.3 * step
        if r < nearest:
            share *= 1.0 + 9.0 * (1.0 - r / nearest)
        elif r > detail_to:
            share *= 1.0 + 2.0 * min(r / detail_to - 1.0, 1.0)
        r *= 1.0 + share
    radius.append(reach)
    return Fan(center, np.array(radius), angles)


def fan_arrays(fan: Fan, z: np.ndarray) -> dict[str, np.ndarray]:
    """Vertices and faces of the fan: a cap of triangles in the middle, squares outside."""
    rings, rays = z.shape
    points = np.empty((rings * rays + 1, 3), np.float32)
    points[:-1] = np.stack([fan.x.ravel(), fan.y.ravel(), z.ravel()], axis=1)
    points[-1] = (*fan.center, float(z[0].mean()))
    i, k = np.arange(rings - 1)[:, None], np.arange(rays)[None, :]
    after = (k + 1) % rays
    a, b = i * rays + k, i * rays + after
    # Rays run clockwise seen from above; the corners go the other way round.
    quads = np.stack([a, b, b + rays, a + rays], axis=-1)[..., ::-1].reshape(-1, 4)
    cap = np.stack([np.arange(rays), np.full(rays, rings * rays), (np.arange(rays) + 1) % rays], axis=1)
    return {"points": points,
            "sizes": np.concatenate([np.full(len(quads), 4), np.full(rays, 3)]).astype(np.int32),
            "corners": np.concatenate([quads.ravel(), cap.ravel()]).astype(np.int32)}


def fan_slope(fan: Fan, z: np.ndarray) -> np.ndarray:
    """Steepness in degrees at every point of the fan."""
    along = np.gradient(z.astype(np.float64), fan.radius, axis=0)
    wrapped = np.concatenate([z[:, -1:], z, z[:, :1]], axis=1)
    turn = np.concatenate([[fan.angle[-1] - 2 * np.pi], fan.angle, [fan.angle[0] + 2 * np.pi]])
    across = (wrapped[:, 2:] - wrapped[:, :-2]) / ((turn[2:] - turn[:-2]) * fan.radius[:, None])
    return np.degrees(np.arctan(np.hypot(along, across))).astype(np.float32)


def sample_cubic(grid: Grid, x: np.ndarray, y: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
    """Cubic interpolation of ``values`` (heights by default) at scattered points."""
    v = grid.z if values is None else values
    ny, nx = v.shape
    px = np.clip((x - grid.x0) / grid.cell, 0.0, nx - 1.000001)
    py = np.clip((y - grid.y0) / grid.cell, 0.0, ny - 1.000001)
    i, j = px.astype(np.int64), py.astype(np.int64)
    flat = v.ravel()

    def weights(t):
        t2, t3 = t * t, t * t * t
        return (0.5 * (2 * t2 - t - t3), 0.5 * (2 - 5 * t2 + 3 * t3), 0.5 * (t + 4 * t2 - 3 * t3), 0.5 * (t3 - t2))

    wx, wy = weights((px - i).astype(np.float32)), weights((py - j).astype(np.float32))
    columns = [np.clip(i + k, 0, nx - 1) for k in (-1, 0, 1, 2)]
    out = np.zeros(x.shape, np.float32)
    for m, w in zip((-1, 0, 1, 2), wy):
        row = np.clip(j + m, 0, ny - 1) * nx
        line = 0.0
        for c, u in zip(columns, wx):
            line = line + u * flat.take(row + c)
        out += w * line
    return out


def sample_nested(grids: list[Grid], x: np.ndarray, y: np.ndarray, layer: str | None = None) -> np.ndarray:
    """Heights (or a layer) at scattered points, each from the finest grid that covers it. Widest grid first."""
    shape = x.shape
    x, y = x.ravel(), y.ravel()
    out, todo = np.zeros(x.size, np.float32), np.ones(x.size, bool)
    for n, grid in enumerate(reversed(grids)):
        inside = todo.copy()
        if n < len(grids) - 1:
            inside &= (x >= grid.x0) & (x <= grid.x0 + grid.extent) & (y >= grid.y0) & (y <= grid.y0 + grid.extent)
        at = np.nonzero(inside)[0]
        if at.size:
            for k in range(0, at.size, 500000):
                part = at[k:k + 500000]
                out[part] = sample_cubic(grid, x[part], y[part], grid.z if layer is None else grid.layers[layer])
        todo &= ~inside
    return out.reshape(shape)


def read_fan(fan: Fan, values: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Values of the points of a fan at any places, straight in between."""
    dx, dy = np.asarray(x, np.float64) - fan.center[0], np.asarray(y, np.float64) - fan.center[1]
    r = np.hypot(dx, dy)
    angle = fan.angle[0] + np.mod(np.arctan2(dx, dy) - fan.angle[0], 2.0 * np.pi)
    row = np.searchsorted(fan.radius, r).clip(1, len(fan.radius) - 1) - 1
    turn = np.append(fan.angle, fan.angle[0] + 2.0 * np.pi)
    col = np.searchsorted(turn, angle, side="right").clip(1, len(fan.angle)) - 1
    u = (angle - turn[col]) / (turn[col + 1] - turn[col])
    v = np.clip((r - fan.radius[row]) / (fan.radius[row + 1] - fan.radius[row]), 0.0, 1.0)
    after = (col + 1) % len(fan.angle)
    low = values[row, col] * (1.0 - u) + values[row, after] * u
    high = values[row + 1, col] * (1.0 - u) + values[row + 1, after] * u
    return (low * (1.0 - v) + high * v).astype(np.float32)


def small_bumps(x: np.ndarray, y: np.ndarray, cell: np.ndarray, widest: float, seed: int) -> np.ndarray:
    """Bumps from ``widest`` meters down to a few cells, for ground seen from close by.

    Each size fades out where the cells become too large to carry it. Multiply by the wanted height.
    """
    shape = x.shape
    x, y, cell = x.ravel(), y.ravel(), np.ravel(cell)
    out = np.zeros(x.size, np.float32)
    wavelength, k = widest, 0
    while wavelength > 0.25:
        at = np.nonzero(cell < wavelength / 2.5)[0]
        if at.size:
            c, s = np.cos(0.9 * k), np.sin(0.9 * k)
            n = noise2((c * x[at] - s * y[at]) / wavelength, (s * x[at] + c * y[at]) / wavelength + 7.7 * k, seed + 900 + k)
            out[at] += min(wavelength, 6.0) ** 0.8 * 0.8 * n * smoothstep(2.5, 5.0, wavelength / cell[at]).astype(np.float32)
        wavelength *= 0.55
        k += 1
    return out.reshape(shape)
