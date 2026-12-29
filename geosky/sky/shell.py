"""A thin, broken cloud layer around a ball, as a planet has it: fields of small clouds, banks, streaks and swirls.

Every place in the shell is a direction from the middle of the ball and a height above the cloud base. A slow noise over the
directions says where there is cloud and how much. Before it is read, the directions are pushed about by two other
noises, a broad and a finer one, which winds plain patches into the bands and hooks that weather makes; and it is stretched
from east to west, because the wind goes round that way. A bank is not one sheet: its thinner parts are broken up into many
small clouds with gaps between them, in rows and flocks, and only its heart is closed. Where there is more cloud it is also
thicker, with round heads on top. Fine noise frays the edges.

All of it changes with time and nothing pops: the noises are the moving ones of :mod:`geosky.sky.evolution`, and a
small change of ``coverage`` moves every edge a little. So clouds gather when the coverage grows from 0.

The pattern depends only on place, seed and time. A second, much finer grid can therefore fill a round window in
the first, for a camera that goes into the clouds there. The two are blended over a strip along its rim.

Plain numpy, except for :func:`gathered`, which writes an OpenVDB grid.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from statistics import NormalDist

import numpy as np

from .density import smoothstep
from .evolution import Fbm, moving_worley, _read, CELLS, TILE

WORKERS = 6
BLOCK = 48
# Sizes of the patterns, as shares of the ball's radius, and the minutes in which each becomes another one.
BANKS, BROAD, FINE, FRAY = (0.95, 70.0), (0.80, 90.0), (0.26, 45.0), (0.20, 16.0)


def direction(latitude: float, bearing: float) -> np.ndarray:
    """Unit vector to a place on the ball. ``bearing`` is a compass bearing from the middle: 180 is the south side."""
    lat, az = math.radians(latitude), math.radians(bearing)
    return np.array([math.sin(az) * math.cos(lat), math.cos(az) * math.cos(lat), math.sin(lat)])


def turned(way: np.ndarray, angle: float) -> np.ndarray:
    """``way`` carried around the upright axis toward the east by ``angle`` radians."""
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([way[..., 0] * c - way[..., 1] * s, way[..., 0] * s + way[..., 1] * c, way[..., 2]], axis=-1)


class Weather:
    """The density of the layer at any place in the shell, in units of the ball's radius from its middle."""

    def __init__(self, *, seed: int, minutes: float, coverage: float, base: float, thickness: float, stretch: float, curl: float,
                 puffiness: float, billow_size: float, edge_softness: float, wispiness: float, unevenness: float, base_water: float,
                 broken: float, grain: float, turn: float, finest: float, skin: float | None = None):
        """``base`` and ``thickness`` in radii. ``turn`` is how far the wind has carried the layer east, in radians.
        ``broken`` is how far the banks are broken up, and ``grain`` the width of the small clouds in radii.
        ``finest`` is the spacing of the grid: noise finer than that is left out. ``skin`` is the spacing that the width of the
        soft edge goes by, if it is another one: a fine piece in a coarse layer keeps the edges of the rest."""
        self.__dict__.update({k: v for k, v in locals().items() if k not in ("self", "finest", "skin")})
        octaves = lambda cell, most: int(min(most, max(1, math.floor(math.log2(cell / (2.2 * finest))) + 1)))
        noise = lambda k, size, most, gain=0.5, grain=(1.0, 1.0, 1.0): Fbm(seed * 8 + k, size[0], octaves(size[0], most), minutes, size[1], gain, grain)
        jobs = [lambda k=k: noise(k, BROAD, 3) for k in (1, 2, 3)] + [lambda k=k: noise(k, FINE, 3) for k in (4, 5, 6)]
        jobs += [lambda: noise(7, BANKS, 7, 0.56, (1.0, 1.0, 1.0 / stretch)), lambda: noise(8, FRAY, 8, 0.62, (1.0, 1.0, 1.0 / math.sqrt(stretch)))]
        jobs += [lambda m=m: moving_worley(seed * 8 + 50 + m, round(minutes / (18.0 * 2 ** (-2 * m / 3)), 5)) for m in range(5)]
        jobs += [lambda m=m: moving_worley(seed * 8 + 60 + m, round(minutes / (30.0 * 2 ** (-2 * m / 3)), 5)) for m in range(3)]
        with ThreadPoolExecutor(WORKERS) as pool:
            made = list(pool.map(lambda job: job(), jobs))
        self.broad, self.fine, self.banks, self.fray, self.heads, self.flocks = made[:3], made[3:6], made[6], made[7], made[8:13], made[13:]
        self.finest, self.skin = finest, skin or finest
        # The noise has a standard deviation near 1, so a share of the sky is a level of it.
        self.level = NormalDist().inv_cdf(1.0 - min(max(coverage, 1e-4), 0.999)) if coverage < 1.0 else -3.0

    def amount(self, way: np.ndarray) -> np.ndarray:
        """How much cloud stands over each direction: below 0 none, 1 a full bank."""
        place = at = turned(way, -self.turn).astype(np.float32)
        at = at + np.float32(0.26 * self.curl) * np.stack([f(at) for f in self.broad], axis=1)
        at = at + np.float32(0.055 * self.curl) * np.stack([f(at) for f in self.fine], axis=1)
        bank = (self.banks(at) - self.level) / 0.85
        if self.broken <= 0.0:
            return bank
        # Small clouds of three sizes: rounded cells, each highest in its middle, that take away from the bank between them.
        # They are not wound up with the bank, which would draw them out into threads.
        flock, size, part = np.zeros(len(at), np.float32), self.grain, 0.0
        for tile, weight in zip(self.flocks, (1.0, 0.62, 0.38)):
            if size < 3.0 * self.finest:
                break
            q = place * np.float32(TILE / CELLS / size) + np.float32(31.0 * weight)
            flock += np.float32(weight) * np.minimum(_read(tile, q[:, 0], q[:, 1], q[:, 2]), np.float32(0.7))
            part += weight
            size *= 0.5
        if not part:
            return bank
        gaps = flock / np.float32(part) - np.float32(0.20)      # -0.2 in the middle of a cloud, up to 0.5 between two
        # A wide rim of the bank is broken up, and its heart is closed.
        return bank + self.broken * (0.15 - 2.6 * gaps * (1.0 - 0.8 * smoothstep(bank, 0.8, 2.0)))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        away = np.sqrt((points * points).sum(axis=1))
        way = (points / away[:, None]).astype(np.float32)
        height = (away - self.base) / self.thickness
        much = self.amount(way)
        out = np.zeros(len(points), np.float32)
        near = np.flatnonzero((much > -0.55) & (height > -0.35) & (height < 1.5))
        if not len(near):
            return out
        much, height, points = much[near], height[near], points[near].astype(np.float32)
        full = np.clip(much, 0.0, 1.0)
        top = 0.16 + 0.84 * full ** 0.75
        foot = 0.16 * (1.0 - full)
        # Distance to the skin, in thicknesses; beside a bank it grows with the lack of cloud.
        skin = np.maximum(height - top, foot - height) + 1.3 * np.clip(-much, 0.0, 1.0)
        size = self.billow_size * 3.0                   # of the largest heads, in thicknesses
        swell = self.puffiness * smoothstep(full, 0.10, 0.75) * smoothstep(height, 0.0, 0.35)
        for tile in self.heads:
            cell = size * self.thickness
            if cell < 2.5 * self.finest:
                break
            q = points * np.float32(TILE / CELLS / cell) + np.float32(17.0 * size)
            lump = np.minimum(_read(tile, q[:, 0], q[:, 1], q[:, 2]), np.float32(0.62))
            skin += np.float32(0.36 * size) * swell * (1.9 * lump - 0.70)
            size *= 0.5
        torn = self.wispiness * (1.0 - 0.75 * full)
        skin += (0.10 + 0.42 * torn) * np.clip(self.fray(points), -2.5, 2.5)
        wide = 1.5 * self.skin / self.thickness + self.edge_softness * (0.30 + 0.70 * (1.0 - full))
        solid = smoothstep(-skin / wide, 0.0, 1.0)
        # A bank thins out toward its rim to a veil that the land shows through.
        veil = 0.06 + 0.94 * full ** (0.5 + 1.5 * self.edge_softness)
        water = (self.base_water + (1.0 - self.base_water) * smoothstep(height, 0.0, 0.6)) * veil
        out[near] = solid * water * np.exp(self.unevenness * np.clip(0.5 * self.fray(0.5 * points), -1.5, 1.5))
        out[out < 2e-3] = 0.0
        return out


def gathered(weather: Weather, *, radius: float, voxel: float, window: tuple | None = None, only_window: bool = False):
    """The layer around a ball of ``radius`` meters as an OpenVDB grid with the middle of the ball at its origin.

    ``window`` is a direction and the radius in meters of the round piece that another grid takes over. This grid leaves
    it out, or with ``only_window`` holds nothing else.
    """
    import openvdb

    total = openvdb.FloatGrid()
    total.copyFromArray(np.zeros((1, 1, 1), np.float32))
    total.transform = openvdb.createLinearTransform(voxelSize=float(voxel))
    inner = weather.base * radius - 0.35 * weather.thickness * radius
    outer = (weather.base + 1.5 * weather.thickness) * radius
    span = BLOCK * voxel
    n = math.ceil(outer / span)
    index = np.stack(np.meshgrid(*[np.arange(-n, n)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    middle = (index + 0.5) * span
    away = np.linalg.norm(middle, axis=1)
    half = 0.5 * math.sqrt(3.0) * span
    keep = (away > inner - half) & (away < outer + half)
    if window is not None and only_window:
        spot = np.asarray(window[0]) * weather.base * radius
        keep &= np.linalg.norm(middle - spot, axis=1) < 1.3 * window[1] + half + (outer - inner)
    axis = np.arange(BLOCK) * voxel
    box = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)

    def one(corner: np.ndarray):
        points = corner * span + box
        gone = np.linalg.norm(points, axis=1)
        inside = np.flatnonzero((gone > inner) & (gone < outer))
        points = points[inside]
        share = None
        if window is not None:
            # The rim: over it one grid hands on to the other.
            across = radius * weather.base * np.arccos(np.clip(points @ np.asarray(window[0]) / gone[inside], -1.0, 1.0))
            share = 1.0 - smoothstep(across / window[1], 0.72, 1.0)
            share = share if only_window else 1.0 - share
            some = share > 0.0
            inside, points, share = inside[some], points[some], share[some]
        if not len(inside):
            return None
        values = weather(points / radius)
        if share is not None:
            values = values * share
        if not values.any():
            return None
        block = np.zeros(BLOCK ** 3, np.float32)
        block[inside] = np.clip(values, 0.0, 2.0)
        return corner, block.reshape(BLOCK, BLOCK, BLOCK)

    with ThreadPoolExecutor(WORKERS) as pool:
        for made in pool.map(one, index[keep]):
            if made is not None:
                total.copyFromArray(made[1], ijk=tuple(int(v) * BLOCK for v in made[0]))
    return total
