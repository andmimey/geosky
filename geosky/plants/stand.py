"""A stand of one species: many shoots from creeping roots, each with a place of its own. Pure NumPy.

Places come from a net of cells laid over the ground. Each cell holds one place at most, and its number belongs to it for good, so a stand that
widens or thins keeps the shoots it has. :class:`Ground` finds the places of a stand: a round patch that creeps outward with the years,
or, for a plant that is ``in`` a water, all ground along that water where the species can live, with gaps between its patches.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ground.terrain_noise import fbm2
from .forms import Place, ramp
from .parts import chance
from .waterside import DRY


@dataclass
class Spots:
    """Places of shoots, in the meters of the plant. ``floor`` is the ground there, ``depth`` the water over it (below 0 on a bank), ``level`` the
    height of its surface, minus infinity without water. ``vigor`` is 1 in the middle of a stand and falls to 0 at its edge, and ``there`` is 0 for a shoot that
    is about to come up for the first time and soon 1."""

    ids: np.ndarray
    x: np.ndarray
    y: np.ndarray
    floor: np.ndarray
    depth: np.ndarray
    level: np.ndarray
    vigor: np.ndarray
    there: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)

    def take(self, which) -> "Spots":
        return Spots(*(getattr(self, k)[which] for k in ("ids", "x", "y", "floor", "depth", "level", "vigor", "there")))


class Crowd:
    """How dense the stands are that have been planted in a water already, so that the next species takes the ground between them."""

    CELL = 0.45

    def __init__(self):
        self.nets: list = []

    def add(self, x: np.ndarray, y: np.ndarray, density: float) -> None:
        if not len(x):
            return
        x0, y0 = float(x.min()) - 2.0 * self.CELL, float(y.min()) - 2.0 * self.CELL
        i, j = ((x - x0) / self.CELL).astype(np.int64), ((y - y0) / self.CELL).astype(np.int64)
        net = np.zeros((int(j.max()) + 3, int(i.max()) + 3))
        np.add.at(net, (j, i), 1.0 / (density * self.CELL ** 2))
        for axis in (0, 1):
            net = 0.25 * np.roll(net, 1, axis) + 0.5 * net + 0.25 * np.roll(net, -1, axis)
        self.nets.append((x0, y0, net))

    def __call__(self, x, y) -> np.ndarray:
        """0 on free ground to 1 in the thick of another stand, at points of the world."""
        out = np.zeros(np.shape(x))
        for x0, y0, net in self.nets:
            i, j = np.floor((x - x0) / self.CELL).astype(np.int64), np.floor((y - y0) / self.CELL).astype(np.int64)
            inside = (i >= 0) & (j >= 0) & (i < net.shape[1]) & (j < net.shape[0])
            out = np.maximum(out, np.where(inside, net[np.clip(j, 0, net.shape[0] - 1), np.clip(i, 0, net.shape[1] - 1)], 0.0))
        return np.minimum(out, 1.0)


def spots(place: Place, seed: int, density: float, radius: float, clumps: float = 0.4, shallowest: float | None = None, deepest: float | None = None,
          cover: float = 1.0, edge: float = 0.5, most: int = 200_000, patch: float = 3.5) -> Spots:
    """The places of a stand with ``density`` shoots on a square meter at its thickest. ``radius`` is that of a stand around ``place.origin``. A plant
    ``in`` a water fills it as ``cover`` says. ``shallowest`` and ``deepest`` are the water in which the species lives, in meters; None for land plants."""
    cell = 1.0 / np.sqrt(1.25 * density)
    alone = place.within is None
    if alone:
        reach = 1.25 * radius
        n = int(np.ceil(reach / cell))
        i, j = (v.ravel() for v in np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)))
        near = (i * i + j * j) * cell * cell <= reach * reach
        i, j = i[near], j[near]
    else:
        i, j = _along(place, cell, shallowest, deepest)
    ids = (i + (1 << 20)) * (1 << 21) + j + (1 << 20)
    x, y = (i + 0.5 + 0.94 * (chance(ids, 701, seed) - 0.5)) * cell, (j + 0.5 + 0.94 * (chance(ids, 702, seed) - 0.5)) * cell
    wx, wy = x + place.origin[0], y + place.origin[1]
    if alone:
        # an outline with bays and points, the same at every age
        a, r = np.arctan2(y, x), np.hypot(x, y)
        turn = 6.28 * chance(np.arange(4), 703, seed)
        out = 1.0 + 0.10 * np.sin(2.0 * a + turn[0]) + 0.08 * np.sin(3.0 * a + turn[1]) + 0.05 * np.sin(5.0 * a + turn[2])
        vigor = ramp(radius * out - r, 0.0, max(edge, 1e-3))
    else:
        broad = 0.5 + 0.75 * fbm2(wx / patch, wy / patch, seed + 704, 3)
        vigor = ramp(broad, 1.0 - cover - 0.06, 1.0 - cover + 0.16) if cover < 1.0 else np.ones(len(x))
    depth = place.depth(x, y)
    fit = np.ones(len(x))
    wet = depth > DRY / 2
    if shallowest is not None and (wet.any() or place.waters):
        soft = 0.12 * (deepest - shallowest)
        ragged = 0.9 * soft * fbm2(wx / 0.9, wy / 0.9, seed + 705, 3)
        fit = ramp(depth + ragged, shallowest, shallowest + soft) * (1.0 - ramp(depth + ragged, deepest - soft, deepest))
    tufts = np.clip(0.5 + 1.1 * fbm2(wx / 0.55, wy / 0.55, seed + 706, 2), 0.0, 1.0)
    share = np.sqrt(vigor) * fit * (1.0 - clumps + clumps * ramp(tufts, 0.15, 0.75)) * 0.8
    if place.crowd is not None:
        taken = ramp(place.crowd(wx, wy), 0.03, 0.24)
        share, vigor = share * (1.0 - 0.97 * taken), vigor * (1.0 - 0.5 * taken)
    there = ramp(share - chance(ids, 707, seed), 0.0, 0.14)
    kept = (there > 0.0) & place.free(wx, wy)
    if alone:                                                             # the first shoot of all
        first = int(np.argmin(np.hypot(x, y)))
        kept[first], vigor[first], there[first] = fit[first] > 0.0, max(vigor[first], 0.3), 1.0
    which = np.nonzero(kept)[0]
    if len(which) > most:
        which = which[np.argsort(chance(ids[which], 708, seed), kind="stable")[:most]]
    x, y = x[which], y[which]
    floor = place.floor(x, y)
    deep = depth[which]
    return Spots(ids[which], x, y, floor, deep, np.where(deep > DRY / 2, floor + deep, -np.inf), np.minimum(vigor, 0.35 + 0.65 * np.sqrt(fit))[which], there[which])


def _along(place: Place, cell: float, shallowest: float, deepest: float) -> tuple[np.ndarray, np.ndarray]:
    """The cells of the net that lie where a species can live in and along a water. They are found on a coarse net first."""
    west, south, east, north = place.within
    ox, oy = place.origin[:2]
    coarse = max(0.5, max(east - west, north - south) / 400.0)
    gx, gy = np.meshgrid(np.arange(west, east + coarse, coarse), np.arange(south, north + coarse, coarse))
    depth = place.depth(gx - ox, gy - oy)
    fit = (depth > shallowest - 0.3) & (depth < deepest + 0.3)
    near = fit.copy()
    for shift in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        near |= np.roll(fit, shift, (0, 1))
    row, col = np.nonzero(near)
    span = int(np.ceil(coarse / cell)) + 1
    k, m = (v.ravel() for v in np.meshgrid(np.arange(span), np.arange(span)))
    i = np.floor((gx[row, col] - 0.5 * coarse - ox) / cell).astype(np.int64)[:, None] + k
    j = np.floor((gy[row, col] - 0.5 * coarse - oy) / cell).astype(np.int64)[:, None] + m
    both = np.unique((i.ravel() + (1 << 20)) * (1 << 21) + j.ravel() + (1 << 20))
    return both // (1 << 21) - (1 << 20), both % (1 << 21) - (1 << 20)
