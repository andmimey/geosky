"""Silky clouds around a ball: thin veils drawn into long threads, bands and slow swirls that float over a small world.

It is the sheet of :mod:`geosky.sky.sheet` laid around a ball. Nothing in it has a hard edge, and the land shows through
wherever it thins out:

1. Veils. The layer is a few thin veils, one above the other, each with a soft skin on both sides, a height that rises and
   falls in slow folds, and trails under it that lag behind the wind. Seen flat on, one veil only dims the land. At the rim
   of the ball the eye looks along it, and it becomes a thin bright line that stands clear of the ground.
2. Wind. Where the air goes is a flow over the ball that has no sources: belts that slide past each other and a few slow
   eddies. The place that a bit of cloud came from is found by going back along that flow, and the pattern is read there.
   So patches are wound into bands and hooks that lie along the wind, as weather is, and never pinched or torn.
3. Threads. The water in a veil is a sum of noises that are long along the wind and narrow across it, each finer than the
   one before. The exponential of that sum gives bright threads in a smooth veil.
4. Openings. One broad noise that all veils share, with a little of their own, says where the layer closes. The veils end
   at different places, so a cloud thins out in steps of light and has no outline.

All of it changes with time and nothing pops. The veils go around the ball toward the east, the upper ones a little faster,
and every noise turns slowly into another one (a quarter turn between two independent noises, which keeps its strength). A
small change of ``coverage`` moves every edge a little, so clouds gather out of a clear sky when it grows from 0.

The patterns depend only on place, seed and time. A second, finer grid can therefore take a round window out of the first,
for a camera that goes into the clouds there. The two are cut along one line and do not overlap. Letting them fade into each
other, as the two grids of a sheet do, left a dark ring here: in Cycles the finer grid lost most of its cloud wherever the
other one was present too. The cut leaves a faint line, about as wide as a cell of the coarser grid.

Plain numpy, except for :func:`gathered`, which writes an OpenVDB grid. Lengths are in units of the ball's radius.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from ..ground.terrain_noise import noise3
from .density import smoothstep

WORKERS = 6
BLOCK = 48
NOISE_STD = 0.286                      # of noise3, to turn it into units of its standard deviation
REACH = 2.7                            # a veil ends this many half-thicknesses from its middle, where its skin is at 0.07 percent
OCTAVES = 5                            # noises in the threads of a veil, each finer than the one before
CEILING = 3.0                          # density bends over softly toward this, so that no thread turns solid
FAINT = 1.5e-3                         # thinner than this is clear air
STEPS = 7                              # on the way back along the wind


def direction(latitude: float, bearing: float) -> np.ndarray:
    """Unit vector to a place on the ball. ``bearing`` is a compass bearing from the middle: 180 is the south side."""
    lat, az = math.radians(latitude), math.radians(bearing)
    return np.array([math.sin(az) * math.cos(lat), math.cos(az) * math.cos(lat), math.sin(lat)])


def turned(way: np.ndarray, angle: float) -> np.ndarray:
    """``way`` carried around the upright axis toward the east by ``angle`` radians."""
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([way[..., 0] * c - way[..., 1] * s, way[..., 0] * s + way[..., 1] * c, way[..., 2]], axis=-1)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.sqrt((v * v).sum(axis=-1, keepdims=True))


def _noise(p: np.ndarray, seed: int, phase: float = 0.0) -> np.ndarray:
    """Smooth noise with a standard deviation near 1 that is another one when ``phase`` has grown by 1."""
    two = noise3(p.astype(np.float32) + np.float32(11.7), seed, 2)
    a = 0.5 * math.pi * phase
    return (np.float32(math.cos(a) / NOISE_STD) * two[..., 0] + np.float32(math.sin(a) / NOISE_STD) * two[..., 1])


@dataclass
class Veil:
    """One veil of the layer, before its patterns are worked out."""

    key: int                           # seed of its own noises
    height: float                      # middle, above the base
    half: float                        # half-thickness
    share: float                       # share of the layer's water
    turn: float                        # how far the wind has carried it east, in radians
    slant: float                       # how far its trails lean sideways for every unit of height


class _Patch:
    """A square piece of the ball with an even grid of directions on it. Six of them, a cube blown up, make a whole ball."""

    def __init__(self, axis: np.ndarray, side: np.ndarray, reach: float, spacing: float):
        """``reach`` is the tangent of the angle from the middle to a side, ``spacing`` the distance between two directions."""
        self.axis, self.side, self.up = axis, side, np.cross(axis, side)
        self.angle = math.atan(reach)
        self.n = int(math.ceil(2.0 * self.angle / spacing)) + 1
        self.step = 2.0 * self.angle / (self.n - 1)

    def directions(self) -> np.ndarray:
        """Unit vectors, shape (n, n, 3). One row and column lie beyond every side, for reading between them."""
        t = np.tan((np.arange(-1, self.n + 1) * self.step - self.angle))
        a, b = np.meshgrid(t, t, indexing="ij")
        return _unit(self.axis + a[..., None] * self.side + b[..., None] * self.up).astype(np.float32)

    def places(self, way: np.ndarray) -> tuple:
        """Where directions lie in the grid: index of the corner before each, and the way on to the next, for ``read``."""
        ahead = way @ self.axis.astype(np.float32)
        out = []
        for axis in (self.side, self.up):
            t = (np.arctan2(way @ axis.astype(np.float32), ahead) + np.float32(self.angle)) / np.float32(self.step) + 1.0
            t = np.clip(t, 0.0, self.n + 0.999)
            k = t.astype(np.int64)
            out.append((k, (t - k).astype(np.float32)))
        return (out[0][0] * (self.n + 2) + out[1][0]), out[0][1], out[1][1]

    def read(self, values: np.ndarray, place: tuple) -> np.ndarray:
        """Values of a map, with one or more numbers for each direction, at such places."""
        k, a, b = place
        flat, row = values.reshape(-1, *values.shape[2:]), self.n + 2
        if flat.ndim > 1:
            a, b = a[:, None], b[:, None]
        low = flat[k] + (flat[k + 1] - flat[k]) * b
        high = flat[k + row] + (flat[k + row + 1] - flat[k + row]) * b
        return low + (high - low) * a


def _whole_ball(spacing: float) -> list[_Patch]:
    x, y, z = np.eye(3)
    return [_Patch(a, b, 1.0, spacing) for a, b in ((x, y), (-x, z), (y, z), (-y, x), (z, x), (-z, y))]


class Weather:
    """The density of the layer at any place around the ball."""

    def __init__(self, *, seed: int, minutes: float, coverage: float, base: float, thickness: float, veils: int, streak_length: float,
                 streak_width: float, curl: float, wispiness: float, undulation: float, wave_length: float, trails: float,
                 edge_softness: float, base_water: float, unevenness: float, renewal: float, turn: float, shear: float, finest: float,
                 gather: tuple | None = None, window: tuple | None = None):
        """``base`` is the distance of the lowest cloud from the middle of the ball. ``turn`` is how far the wind has carried the
        middle of the layer east, in radians, and ``shear`` how much farther its top than its base. ``finest`` is the
        spacing of the grid: finer patterns are left out. ``gather`` is a direction, an angle in radians and the share of the
        clouds that is left where they are farther than that angle from it. With ``window``, a direction and an angle in radians, only that part
        of the ball is worked out."""
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.phase = minutes / renewal
        rng = np.random.default_rng([seed, 37])
        self.keys = rng.integers(1 << 30, size=12)
        # The belts do not lie along the turning axis but at an angle to it, as the wind of a real planet does in most places.
        lean, about = rng.uniform(0.30, 0.50), rng.uniform(0.0, 2.0 * math.pi)
        z = np.array([math.sin(lean) * math.cos(about), math.sin(lean) * math.sin(about), math.cos(lean)])
        x = _unit(np.cross([0.0, 1.0, 0.0], z))
        self.belts = np.stack([x, np.cross(z, x), z], axis=1).astype(np.float32)
        self.level = self._level(coverage)
        self.veils = self._stack(rng)
        # Nothing lies nearer to the middle of the ball than ``low`` or farther than ``high``.
        folds = 2.5 * undulation * thickness
        self.low = base + min(w.height - REACH * w.half * (1.0 + 2.2 * trails) for w in self.veils) - folds
        self.high = base + max(w.height + REACH * w.half for w in self.veils) + folds
        self.maps = [self._map(w) for w in self.veils] if coverage > 0.0 else []

    @staticmethod
    def _level(coverage: float) -> float:
        """The noise that closes the layer has to be above this for ``coverage`` of the sky to be under cloud."""
        return NormalDist().inv_cdf(1.0 - min(max(coverage, 1e-7), 0.999))

    def _stack(self, rng) -> list[Veil]:
        n = self.veils
        share = rng.uniform(0.7, 1.3, n) * (self.base_water + (1.0 - self.base_water) * np.minimum(1.6 * (np.arange(n) + 0.5) / n, 1.0))
        share /= share.sum()
        out = []
        for k in range(n):
            level = (k + 0.5 + rng.uniform(-0.25, 0.25)) / n
            out.append(Veil(int(rng.integers(1 << 30)), self.thickness * (0.14 + 0.72 * level), self.thickness * (0.03 + 0.10 * self.edge_softness) * rng.uniform(0.8, 1.25),
                            float(share[k]), self.turn + self.shear * (level - 0.5), float(rng.choice((-1.0, 1.0)) * rng.uniform(0.5, 1.2))))
        return out

    # ------------------------------------------------------------------------------- the wind

    def _flow(self, way: np.ndarray) -> np.ndarray:
        """Velocity of the air at each direction: the gradient of a smooth field, turned a quarter, so nothing piles up."""
        def field(p):
            high = p @ self.belts
            belts = np.zeros_like(high)
            belts[..., 2] = high[..., 2] / 0.42
            return 0.13 * _noise(belts, self.keys[0]) + 0.13 * _noise(high / np.float32(0.85), self.keys[1], 0.5 * self.phase) \
                + 0.022 * _noise(high / np.float32(0.36), self.keys[2], self.phase)

        step, here = np.float32(0.02), field(way)
        slope = np.stack([(field(way + step * axis) - here) / step for axis in np.eye(3, dtype=np.float32)], axis=-1)
        return np.cross(way, slope)

    def origin(self, way: np.ndarray) -> np.ndarray:
        """The direction that the air over each direction came from."""
        dt = np.float32(self.curl / STEPS)
        for _ in range(STEPS if self.curl > 0.0 else 0):
            half = _unit(way - 0.5 * dt * self._flow(way))
            way = _unit(way - dt * self._flow(half))
        return way

    # ------------------------------------------------------------------------------ the veils

    def _patterns(self, w: Veil, way: np.ndarray) -> tuple:
        """Water, height of the middle and reach downward of one veil over directions that travel with it."""
        came = self.origin(way) @ self.belts
        long, wide = self.streak_length, self.streak_width
        drawn = lambda a, b: came * np.array([1.0 / a, 1.0 / a, 1.0 / b], np.float32)
        contrast = 0.2 + 1.0 * self.wispiness
        weights = [(0.48 + 0.28 * self.wispiness) ** k for k in range(OCTAVES)]
        whole = 0.64 + sum(q * q for q in weights)
        # Threads that go through all veils, so that they do not average out to an even white.
        threads, shown = 0.8 * _noise(drawn(1.2 * long, 1.5 * wide), self.keys[3], self.phase), 0.64
        for k, q in enumerate(weights):
            if k and wide / 2.1 ** k < 2.0 * self.finest:
                break
            threads = threads + np.float32(q) * _noise(drawn(long / 1.5 ** k, wide / 2.1 ** k), w.key + 10 + k, self.phase * 1.3 ** k)
            shown += q * q
        threads = threads * np.float32(contrast / math.sqrt(whole))
        own = 0.90 * _noise(drawn(1.6 * long, 0.42 * long), self.keys[4], 0.5 * self.phase) \
            + 0.44 * _noise(drawn(1.1 * long, 0.22 * long), w.key + 20, 0.6 * self.phase)
        soft, level, kept = 0.35 + 0.6 * self.edge_softness, self.level, np.float32(1.0)
        if self.gather is not None:
            # Away from the gathering place fewer banks close, and those that do are thinner. The place stands still
            # while the veil goes round, so clouds form on one side of it and dissolve on the other.
            spot, reach, left = self.gather
            away = np.arccos(np.clip(turned(way, w.turn) @ np.asarray(spot, np.float32), -1.0, 1.0))
            gone = smoothstep(away, 0.6 * reach, 1.4 * reach)
            level, kept = level + gone * np.float32(self._level(left * self.coverage) - level), 1.0 - np.float32(1.0 - left) * gone
        closed = kept * smoothstep(own - level, -soft, soft)
        water = closed * np.exp(threads - np.float32(0.5 * contrast ** 2 * shown / whole) + np.float32(self.unevenness) * np.clip(own, -2.0, 2.0))

        wave = self.wave_length
        lift = 0.65 * _noise(way / np.float32(wave), self.keys[5], 0.7 * self.phase) + 0.45 * _noise(way / np.float32(1.5 * wave), w.key + 30, 0.7 * self.phase) \
            + 0.55 * _noise(drawn(0.9 * long, 1.6 * wide), w.key + 31, self.phase) + 0.20 * _noise(drawn(0.5 * long, 0.6 * wide), w.key + 32, 1.3 * self.phase)
        middle = self.base + w.height + self.undulation * self.thickness * 2.5 * np.tanh(lift / 2.5)
        hanging = smoothstep(_noise(drawn(0.6 * long, 1.2 * wide), w.key + 40, self.phase), -1.2, 1.8)
        down = w.half * (1.0 + 2.2 * self.trails * hanging)
        # Each veil keeps its water however far its trails spread it.
        gain = w.share * self.thickness / (0.5 * math.sqrt(math.pi) * (w.half + down))
        return water.astype(np.float32), np.stack([middle, down, gain], axis=-1).astype(np.float32)

    def _map(self, w: Veil) -> list[tuple]:
        """The patterns of a veil on the patches of the ball that are asked for."""
        if self.window is None:
            patches = _whole_ball(self.finest)
        else:
            axis = turned(np.asarray(self.window[0], np.float64), -w.turn)
            side = _unit(np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))]))
            patches = [_Patch(axis, side, math.tan(min(1.15 * self.window[1] + 4.0 * self.thickness, 1.2)), self.finest)]

        def one(patch):
            way = patch.directions()
            parts = [self._patterns(w, rows) for rows in np.array_split(way, max(1, len(way) // 64))]
            return patch, *(np.concatenate([p[k] for p in parts]) for k in range(2))

        with ThreadPoolExecutor(WORKERS) as pool:
            return list(pool.map(one, patches))

    def _read(self, made: list, way: np.ndarray, which: int) -> np.ndarray:
        """Values of a veil's map at directions that travel with it."""
        if len(made) == 1:
            patch = made[0][0]
            return patch.read(made[0][1 + which], patch.places(way))
        out = np.empty((len(way), *made[0][1 + which].shape[2:]), np.float32)
        face = np.argmax(np.stack([way @ m[0].axis.astype(np.float32) for m in made]), axis=0)
        for k, m in enumerate(made):
            some = np.flatnonzero(face == k)
            if len(some):
                out[some] = m[0].read(m[1 + which], m[0].places(way[some]))
        return out

    def amount(self, way: np.ndarray) -> np.ndarray:
        """Water over each direction, all veils together: 1 on average where the layer is closed."""
        out = np.zeros(len(way), np.float32)
        for w, made in zip(self.veils, self.maps):
            out += w.share * self._read(made, turned(way, -w.turn).astype(np.float32), 0)
        return out

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Density at points around the middle of the ball. The mean over height of a closed part of the layer is about 1."""
        points = points.astype(np.float32)
        away = np.sqrt((points * points).sum(axis=1))
        way = points / away[:, None]
        out = np.zeros(len(points), np.float32)
        slope = np.float32(0.8 + 1.8 * self.trails)
        for w, made in zip(self.veils, self.maps):
            here = turned(way, -w.turn).astype(np.float32)
            shape = self._read(made, here, 1)
            off = away - shape[:, 0]
            some = np.flatnonzero((off < REACH * w.half) & (off > -REACH * shape[:, 1]))
            if not len(some):
                continue
            here, off, (_, down, gain) = here[some], off[some], shape[some].T
            skin = np.exp(-(off / np.where(off > 0.0, np.float32(w.half), down)) ** 2)
            # The trail under a veil is what fell from the part of it that has already moved on.
            east = np.stack([-here[:, 1], here[:, 0], np.zeros(len(here), np.float32)], axis=1)
            north = np.cross(here, east)
            from_ = here + (off * slope)[:, None] * -east + (off * np.float32(w.slant))[:, None] * north
            out[some] += gain * skin * self._read(made, _unit(from_), 0)
        out /= np.sqrt(1.0 + (out / np.float32(CEILING)) ** 2)
        out[out < FAINT] = 0.0
        return out


def in_window(points: np.ndarray, spot: np.ndarray, angle: float, cells: float) -> np.ndarray:
    """Whether points around the middle of the ball belong to the round window at ``spot``. A whole cell of the coarser grid, whose
    spacing is ``cells``, belongs to it or not, so two grids that ask agree about every place."""
    cell = np.rint(points / cells) * cells
    return cell @ spot > math.cos(angle) * np.linalg.norm(cell, axis=1)


def gathered(weather: Weather, *, radius: float, voxel: float, window: tuple | None = None, only_window: bool = False, coarse: float | None = None):
    """The layer around a ball of ``radius`` meters as an OpenVDB grid with the middle of the ball at its origin.

    ``window`` is a direction and the radius in meters of the round piece that another grid takes over. This grid leaves
    it out, or with ``only_window`` holds nothing else. The cut follows the cells of the coarser grid, whose spacing is
    ``coarse``, so the two pieces fit together without a gap and without lying over each other.
    """
    import openvdb

    total = openvdb.FloatGrid()
    total.copyFromArray(np.zeros((1, 1, 1), np.float32))
    total.transform = openvdb.createLinearTransform(voxelSize=float(voxel))
    inner, outer = weather.low * radius, weather.high * radius
    span = BLOCK * voxel
    n = math.ceil(outer / span)
    index = np.stack(np.meshgrid(*[np.arange(-n, n)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    middle = (index + 0.5) * span
    away = np.linalg.norm(middle, axis=1)
    half = 0.5 * math.sqrt(3.0) * span
    keep = (away > inner - half) & (away < outer + half)
    if window is not None:
        spot, angle = np.asarray(window[0], np.float64), window[1] / (weather.base * radius)
        if only_window:
            keep &= np.linalg.norm(middle - spot * weather.base * radius, axis=1) < 1.3 * window[1] + half + (outer - inner)
    axis = np.arange(BLOCK) * voxel
    box = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)

    def one(corner: np.ndarray):
        points = corner * span + box
        gone = np.linalg.norm(points, axis=1)
        inside = np.flatnonzero((gone > inner) & (gone < outer))
        points = points[inside]
        if window is not None:
            mine = in_window(points, spot, angle, coarse or voxel) == only_window
            inside, points = inside[mine], points[mine]
        if not len(inside):
            return None
        values = weather(points / radius)
        if not values.any():
            return None
        block = np.zeros(BLOCK ** 3, np.float32)
        block[inside] = values
        return corner, block.reshape(BLOCK, BLOCK, BLOCK)

    with ThreadPoolExecutor(WORKERS) as pool:
        for made in pool.map(one, index[keep]):
            if made is not None:
                total.copyFromArray(made[1], ijk=tuple(int(v) * BLOCK for v in made[0]))
    return total
