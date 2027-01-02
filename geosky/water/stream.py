"""How a river runs: deep slow pools, shallow quick riffles, and the way the water takes round bars and stones. NumPy only.

A bed of gravel is never even along a river. Every five to seven widths it rises to a riffle, slanting across the stream, and between two
riffles lies a pool (L. B. Leopold, M. G. Wolman and J. P. Miller, "Fluvial Processes in Geomorphology", 1964). :class:`Riffles`
shapes the bed that way, and :class:`Flow` works out from the depths how the water runs over it: it goes where there is least to hold it
back, so the current gathers in the deep channel, parts at a bar or a stone, and speeds up where the bed comes close to the surface. Friction is
Manning's, and the surface falls in steps over the riffles and lies nearly level in the pools, as it has to for the same water to pass
both. The flow is steady: what moves are the waves, the foam and the small unrest that the water carries along (:mod:`geosky.water.current`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ground.terrain_erosion import blur
from ..ground.terrain_noise import noise2
from .basin import Window
from .speed import GRAVITY, MANNING_GRAVEL
from .waves import ease

LEAST = 0.03                         # meters of water below which a place counts as dry


class Riffles:
    """The bed of a river laid out in pools and riffles. ``amount`` 0 leaves it as it is, 1 lets it come near the surface at each riffle."""

    def __init__(self, river, amount: float, seed: int):
        self.river, self.amount, self.seed = river, amount, seed
        self.reach = 0.5 * float(river.width.max()) + 2.5 * float(river.band.max()) + 5.0

    def level(self, x, y) -> np.ndarray:
        """Height of the river's ordinary surface at points, minus infinity away from it."""
        s, n = self.river.course.locate(x, y, float(self.river.floor.max()) * 1.05 + 3.0 * float(self.river.width.max()))
        side = np.where(n > 0.0, np.interp(s, self.river.s, self.river.floor[1]), np.interp(s, self.river.s, self.river.floor[0]))
        return np.where(np.abs(n) < side, np.interp(s, self.river.s, self.river.water), -np.inf)

    def least(self, x, y) -> np.ndarray:
        """Depth that the main channel has everywhere, whatever a mesh of large cells has left of it, in meters."""
        r = self.river
        s, n = r.course.locate(x, y, float(np.abs(r.offset).max()) + self.reach)
        v, d = r.channel.locate(np.where(np.isfinite(n), n, 1e9), s, 2.0 * float(r.width.max()))
        half = 0.42 * np.interp(v, r.s, r.main)
        return np.where(np.isfinite(d), 0.3 * np.interp(v, r.s, r.depth) * np.clip(1.0 - (np.where(np.isfinite(d), d, 0.0) / half) ** 2, 0.0, None), 0.0)

    def ground(self, x, y, z) -> np.ndarray:
        x, y, z = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(z, np.float64)
        if self.amount <= 0.0:
            return z
        r = self.river
        s, n = r.course.locate(x, y, float(np.abs(r.offset).max()) + self.reach)
        side = np.where(n > 0.0, np.interp(s, r.s, r.floor[1]), np.interp(s, r.s, r.floor[0]))
        near = np.abs(n) < side                                          # beyond the floor of the valley low ground is dry
        depth = np.where(near, np.interp(s, r.s, r.water) - z, -1.0)
        wet = np.flatnonzero((near & (depth > 0.0)).ravel())
        if not wet.size:
            return z
        px, py = np.broadcast_to(x, z.shape).ravel()[wet], np.broadcast_to(y, z.shape).ravel()[wet]
        s, n, d = s.ravel()[wet], n.ravel()[wet], depth.ravel()[wet]
        v, across = r.channel.locate(n, s, self.reach + float(r.width.max()))
        across = np.where(np.isfinite(across), across, 0.0)
        v = np.where(v > 0.0, v, s)
        w = float(np.median(r.width))
        # A riffle lies slanting across the stream, no two alike and never at even steps.
        turn = (v + 0.55 * across) / (5.6 * w) + 0.55 * noise2(v / (9.0 * w), np.full_like(v, 2.3), self.seed + 5701) + 0.10 * noise2(px / (0.8 * w), py / (0.8 * w), self.seed + 5702)
        swell = 0.5 + 0.5 * np.cos(2.0 * np.pi * turn)
        shoal = ease(0.52, 0.95, swell)
        deep = float(np.interp(0.5 * r.s[-1], r.s, r.depth))
        most = np.maximum(0.16 * deep + 0.06, 0.14)                     # water over the crest of a riffle
        pool = d * (1.0 + 0.45 * ease(0.45, 0.0, swell))
        riffle = np.minimum(d, most * (0.55 + 0.45 * np.minimum(d / most, 1.6)))
        new = pool + (riffle - pool) * shoal * min(self.amount * 1.15, 1.0)
        # Gravel lies in low ribs and heaps, and single cobbles stand out of it.
        heaps = 0.5 * noise2(px / 1.9, py / 1.9, self.seed + 5703) + 0.35 * noise2(px / 0.75, py / 0.75, self.seed + 5704)
        cobble = np.clip(noise2(px / 0.34, py / 0.34, self.seed + 5705) - 0.12, 0.0, None)
        new = new - self.amount * ease(0.0, 0.25, d) * ((0.10 + 0.10 * shoal) * heaps + (0.10 + 0.16 * shoal) * cobble)
        out = z.copy().ravel()
        out[wet] = z.ravel()[wet] + (d - new)
        return out.reshape(z.shape)


@dataclass
class Flow:
    """A river's water on a square grid around a viewpoint: depth, the way it runs in meters a second, and how far its surface lies above
    (or below) the even slope of the river. ``blocked`` is 1 where a stone stands."""

    east: Window
    north: Window
    depth: Window
    step: Window
    blocked: Window

    @classmethod
    def around(cls, x: float, y: float, reach: float, cell: float, level_at, ground_at, stones=(), rough: float = MANNING_GRAVEL, most: int = 420) -> "Flow":
        n = int(min(2.0 * reach / cell, most)) + 1
        cell = 2.0 * reach / (n - 1)
        axis = np.linspace(-reach, reach, n)
        gx, gy = np.meshgrid(x + axis, y + axis)
        level = np.asarray(level_at(gx, gy), np.float64)
        wet = np.isfinite(level)
        depth = np.zeros_like(level)
        depth[wet] = level[wet] - np.asarray(ground_at(gx[wet], gy[wet]), np.float64)
        blocked = np.zeros_like(level)
        for stone in stones:
            blocked = np.maximum(blocked, ease(0.35 * cell, -0.35 * cell, stone.outside(gx, gy)))
        depth = np.where(wet, depth, 0.0) * (1.0 - blocked)
        wet = depth > LEAST
        smooth = np.where(np.isfinite(level), level, np.nan)
        fall = _fall(smooth, cell)
        carries = np.where(wet, np.maximum(depth, 0.0) ** (5.0 / 3.0) / (rough * np.sqrt(fall)), 0.0)
        head = _settle(carries, np.where(wet, level, 0.0), wet)
        # A second round, in which a place that falls more steeply holds the water back more.
        for _ in range(2):
            gy_, gx_ = _slopes(head, wet, cell)
            own = np.clip(np.hypot(gx_, gy_), 0.25 * fall, 25.0 * fall)
            carries = np.where(wet, np.maximum(depth, 0.0) ** (5.0 / 3.0) / (rough * np.sqrt(blur(own.astype(np.float32), 1.5))), 0.0)
            head = _settle(carries, head, wet, rim=np.where(wet, level, 0.0), rounds=260)
        gy_, gx_ = _slopes(head, wet, cell)
        over = np.maximum(depth, 0.06)
        east, north = -carries * gx_ / over, -carries * gy_ / over
        fast = np.hypot(east, north)
        cap = 1.25 * np.sqrt(GRAVITY * over) + 0.2                       # above this the water would break up into rapids
        hold = np.minimum(1.0, cap / np.maximum(fast, 1e-6))
        window = lambda v: Window(x - reach, y - reach, cell, v)
        soft = lambda v: blur(v.astype(np.float32), 0.8).astype(np.float64)
        step = np.where(wet, np.clip(head - level, -0.35, 0.35), 0.0)
        return cls(window(soft(east * hold)), window(soft(north * hold)), window(depth), window(_spread(step, wet)), window(blocked))

    def at(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        return self.east.at(x, y, outside=0.0), self.north.at(x, y, outside=0.0)

    def back(self, x, y, seconds, steps: int = 6) -> tuple[np.ndarray, np.ndarray]:
        """Where the water that is now at points was ``seconds`` ago (below 0: where it will be)."""
        x, y = np.array(x, np.float64), np.array(y, np.float64)
        dt = np.asarray(seconds, np.float64) / steps
        for _ in range(steps):
            u, v = self.at(x, y)
            mx, my = x - 0.5 * dt * u, y - 0.5 * dt * v
            u, v = self.at(mx, my)
            x, y = x - dt * u, y - dt * v
        return x, y


def _fall(level: np.ndarray, cell: float) -> float:
    gy, gx = np.gradient(level, cell)
    steep = np.hypot(gx, gy)
    steep = steep[np.isfinite(steep)]
    return float(np.clip(np.median(steep), 2e-4, 0.08)) if steep.size else 1e-3


def _slopes(head, wet, cell):
    """Slope of the surface between wet cells only, so that a bank does not pull at it."""
    def along(a, w):
        d = np.diff(a, axis=1) * (w[:, 1:] & w[:, :-1])
        both = (w[:, 1:] & w[:, :-1]).astype(np.float64)
        total, count = np.zeros_like(a), np.zeros_like(a)
        total[:, 1:] += d
        total[:, :-1] += d
        count[:, 1:] += both
        count[:, :-1] += both
        return total / np.maximum(count, 1.0) / cell
    return along(head.T, wet.T).T, along(head, wet)


def _spread(values, known, rounds: int = 6):
    """Carry values a few cells out over cells that have none."""
    total, count = np.where(known, values, 0.0), known.astype(np.float64)
    for _ in range(rounds):
        t, c = np.pad(total, 1), np.pad(count, 1)
        near_t = t[:-2, 1:-1] + t[2:, 1:-1] + t[1:-1, :-2] + t[1:-1, 2:]
        near_c = c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:]
        new = (count == 0.0) & (near_c > 0.0)
        total[new], count[new] = near_t[new] / near_c[new], 1.0
    return total


def _settle(carries, start, wet, rim=None, rounds: int = 500, good: float = 1e-4) -> np.ndarray:
    """Height of a surface over which as much water leaves every wet cell as comes in. At the edge of the grid it is held at ``rim``.

    Conjugate gradients on the five-point equations, scaled by their diagonal."""
    n = wet.shape[0]
    rim = start if rim is None else rim
    edge = np.zeros_like(wet)
    edge[[0, -1]] = edge[:, [0, -1]] = True
    free = wet & ~edge
    a, b = np.where(wet, carries, 0.0), 1e-12
    right = np.zeros_like(a)
    down = np.zeros_like(a)
    right[:, :-1] = 2.0 * a[:, :-1] * a[:, 1:] / (a[:, :-1] + a[:, 1:] + b)
    down[:-1] = 2.0 * a[:-1] * a[1:] / (a[:-1] + a[1:] + b)

    def leaves(h):
        out = np.zeros_like(h)
        dx, dy = right[:, :-1] * (h[:, 1:] - h[:, :-1]), down[:-1] * (h[1:] - h[:-1])
        out[:, :-1] -= dx
        out[:, 1:] += dx
        out[:-1] -= dy
        out[1:] += dy
        return out

    diagonal = right + down
    diagonal[:, 1:] += right[:, :-1]
    diagonal[1:] += down[:-1]
    usable = free & (diagonal > 1e-9)
    h = np.where(edge & wet, rim, start)
    scale = np.where(usable, 1.0 / np.maximum(diagonal, 1e-9), 0.0)
    r = np.where(usable, -leaves(h), 0.0)
    z = scale * r
    p, rz = z.copy(), float((r * z).sum())
    first = rz
    for _ in range(rounds):
        if rz <= good ** 2 * max(first, 1e-30) or rz == 0.0:
            break
        q = np.where(usable, leaves(p), 0.0)
        step = rz / max(float((p * q).sum()), 1e-300)
        h += step * p
        r -= step * q
        z = scale * r
        new = float((r * z).sum())
        p = z + (new / rz) * p
        rz = new
    return h
