"""Where water stands around a plant, and which ground is fit for it. Pure NumPy.

Everything that the plants ask about water goes through :class:`Waters`, so that there is one place to change when the water part offers more.
The sampler of a finished terrain answers: it knows the height of the ground and of the water at any point, and lists its pools.
"""

from __future__ import annotations

import numpy as np

try:
    from ..water.basin import water_over                                  # height of the still water and its depth at points
except ImportError:                                                       # an older water part: ask the land itself
    def water_over(ground, x, y):
        level = np.asarray(ground.water_at(x, y), float)
        depth = level - np.asarray(ground.height_at(x, y), float)
        return np.where(depth > 0.0, level, -np.inf), np.where(depth > 0.0, depth, 0.0)

DRY = -1e3                      # "depth" in meters where there is no water near
BANK = 2.5                      # meters from the waterline to which ground counts as its bank


class Waters:
    """The water of a scene. ``sampler`` is that of its terrain."""

    def __init__(self, sampler=None):
        self.sampler = sampler if sampler is not None and hasattr(sampler, "water_at") else None
        self.pools = list(getattr(self.sampler, "pools", ()) or ())
        self._banks: dict = {}

    def __bool__(self) -> bool:
        return self.sampler is not None and (bool(self.pools) or getattr(self.sampler, "water_level", None) is not None or "wet" in getattr(self.sampler, "layers", ()))

    def ground(self, x, y) -> np.ndarray:
        return np.asarray(self.sampler.height_at(x, y), float).reshape(np.shape(x))

    def level(self, x, y) -> np.ndarray:
        """Height of the surface of the water at points of the world, minus infinity where there is none. On the bank, that of the water beside it."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        if not self:
            return np.full(x.shape, -np.inf)
        level = np.asarray(water_over(self.sampler, x, y)[0], float).reshape(x.shape)
        for number in range(len(self.pools)):
            level = np.maximum(level, np.where(self._bank(number, x, y), self.pools[number].level, -np.inf))
        return level

    def depth(self, x, y) -> np.ndarray:
        """Meters of water over the ground at points of the world. Below 0 on the bank: how far the ground there rises above the water. ``DRY`` away
        from water."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        if not self:
            return np.full(x.shape, DRY)
        level, ground = self.level(x, y), self.ground(x, y)
        under = np.asarray(water_over(self.sampler, x, y)[1], float).reshape(x.shape)
        with np.errstate(invalid="ignore"):
            return np.where(under > 0.0, under, np.where(np.isfinite(level), np.minimum(level - ground, -0.01), DRY))

    def box(self, number: int) -> tuple[float, float, float, float] | None:
        """West, south, east and north end of the ground in which a pool lies, with its banks. None for a sea and for flooded land, which have no end."""
        cover = self.pools[number].cover
        if cover is None:
            return None
        j, i = np.nonzero(cover.values > 0.0)
        return (cover.x0 + i.min() * cover.cell - BANK, cover.y0 + j.min() * cover.cell - BANK, cover.x0 + i.max() * cover.cell + BANK, cover.y0 + j.max() * cover.cell + BANK)

    def _bank(self, number: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Which points lie within ``BANK`` meters of the waterline of a pool."""
        box = self.box(number)
        if box is None:
            return np.ones(x.shape, bool)
        if number not in self._banks:
            cell = max(0.2, max(box[2] - box[0], box[3] - box[1]) / 500.0)
            px, py = np.arange(box[0], box[2] + cell, cell), np.arange(box[1], box[3] + cell, cell)
            gx, gy = np.meshgrid(px, py)
            pool = self.pools[number]
            away = np.where(pool.allowed(gx, gy) & (self.ground(gx, gy) < pool.level), 0.0, 9e9)
            for _ in range(int(np.ceil(BANK / cell)) + 1):                # meters to the nearest water, cell by cell
                for step, shifts in ((1.0, ((0, 1), (1, 0))), (1.4142, ((1, 1), (1, -1)))):
                    for dy, dx in shifts:
                        for sign in (1, -1):
                            moved = np.roll(away, (sign * dy, sign * dx), (0, 1)) + step * cell
                            away = np.minimum(away, moved)
            self._banks[number] = (box[0], box[1], cell, away)
        x0, y0, cell, away = self._banks[number]
        i, j = np.rint((x - x0) / cell).astype(np.int64), np.rint((y - y0) / cell).astype(np.int64)
        inside = (i >= 0) & (j >= 0) & (i < away.shape[1]) & (j < away.shape[0])
        return inside & (away[np.clip(j, 0, away.shape[0] - 1), np.clip(i, 0, away.shape[1] - 1)] <= BANK)
