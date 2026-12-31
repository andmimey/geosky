"""Waves that come ashore: they slow down, turn toward the beach, rise, break and run up the sand. NumPy only.

A swell keeps its period all the way in, but in shallow water it runs slower, so its crests turn until they lie along the
shore. :func:`arrival` works out when each crest passes every place, from the speed that the depth allows (the eikonal
equation of refraction, solved by letting every place take the earliest arrival over its neighbors, as in J. A. Sethian's
fast marching, 1996). With that known, the whole surf is a formula in space and time: at each place a crest passes, its age is
the seconds since then, and its height, its shape, its foam and its run up the beach follow from the depth and that age. The same
moment always looks the same and nothing is carried from one picture to the next.

Heights grow as the wave slows (G. Green, 1837) until they reach about 0.8 of the depth and break (J. McCowan, 1894); in
the surf a wave keeps about 0.6 of the depth. How high the water runs up a beach is from H. F. Stockdon and others, "Empirical
parameterization of setup, swash, and runup", Coastal Engineering 53, 2006, and its tongue climbs and falls back about as a ball
thrown up a slope does (M. C. Shen and R. E. Meyer, "Climb of a bore on a beach", Journal of Fluid Mechanics 16, 1963).

The surface is one height over each place, so a crest can stand up steeply and fall into foam, but not curl over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ground.terrain_erosion import blur
from ..ground.terrain_noise import noise2
from .basin import Window, survey
from .waves import GRAVITY, ease

BREAKS_AT = 0.80        # height over depth at which a crest falls
KEEPS = 0.58            # height over depth that a broken wave keeps
OLDEST = 4              # crests whose foam is still followed


def wave_number(period: float, depth) -> np.ndarray:
    """Radians per meter of a wave of ``period`` seconds in water ``depth`` meters deep (J. Guo, Coastal Engineering 45, 2002)."""
    w = 2.0 * np.pi / period
    return w ** 2 / GRAVITY * (1.0 - np.exp(-((w * np.sqrt(np.maximum(depth, 1e-3) / GRAVITY)) ** 2.5))) ** -0.4


def growth(period: float, depth) -> np.ndarray:
    """Height of a wave in water of this depth against its height far out, before it breaks."""
    k = wave_number(period, depth)
    kd = np.minimum(k * np.maximum(depth, 1e-3), 50.0)
    group = 0.5 * (1.0 + 2.0 * kd / np.sinh(2.0 * kd)) * (2.0 * np.pi / period) / k
    return np.sqrt(0.5 * GRAVITY * period / (2.0 * np.pi) / group)


def arrival(depth: np.ndarray, cell: float, period: float, toward: float, shallowest: float = 0.15) -> np.ndarray:
    """Seconds after which a crest passes each cell of a grid of depths, for a swell that runs toward the bearing ``toward``.

    The crest is straight where the water is deepest. Land is crossed at the speed of very shallow water, so that places behind it are reached
    as well."""
    n = depth.shape[0]
    speed = 2.0 * np.pi / period / wave_number(period, np.maximum(depth, shallowest))
    far = min(float(np.percentile(depth, 92.0)), 0.25 * GRAVITY * period ** 2 / (2.0 * np.pi))
    start = depth >= max(0.97 * far, shallowest)
    axis = np.arange(n) * cell
    x, y = np.meshgrid(axis, axis)
    straight = (x * np.sin(np.radians(toward)) + y * np.cos(np.radians(toward))) / float(speed[start].mean() if start.any() else speed.max())
    if not start.any():
        return straight
    when = np.where(start, straight, np.inf)
    slow = cell / speed
    todo = ~start
    for sweep in range(4 * n):
        pad = np.pad(when, 1, constant_values=np.inf)
        a, b = np.minimum(pad[1:-1, :-2], pad[1:-1, 2:]), np.minimum(pad[:-2, 1:-1], pad[2:, 1:-1])
        first, second = np.minimum(a, b), np.maximum(a, b)
        gap = np.where(np.isfinite(second), second, np.inf) - np.where(np.isfinite(first), first, 0.0)
        both = gap < slow
        g = np.where(both, gap, 0.0)
        new = np.where(both, first + 0.5 * (g + np.sqrt(np.maximum(2.0 * slow ** 2 - g ** 2, 0.0))), first + slow)
        new = np.where(todo, np.minimum(new, when), when)
        done = np.array_equal(new, when)
        when = new
        if done:
            break
    return when


@dataclass
class Beach:
    """What the waves meet: depths around a place, and when a crest passes there."""

    depth: Window
    when: Window
    slope: float                      # of the ground along the waterline

    @classmethod
    def around(cls, height_at, level: float, at, period: float, toward: float, reach: float = 450.0, cells: int = 257) -> "Beach":
        land = survey(height_at, float(at[0]), float(at[1]), reach, cells)
        depth = blur((level - land.values).astype(np.float32), 0.9).astype(np.float64)
        when = arrival(depth, land.cell, period, toward)
        # Water climbs the beach all along the shore as soon as the crest is there, so land takes the time of the nearest shore.
        known = depth > 0.12
        if known.any() and not known.all():
            total, count = np.where(known, when, 0.0), known.astype(np.float64)
            for _ in range(48):
                if known.all():
                    break
                t, c = np.pad(total, 1), np.pad(count, 1)
                near_t = t[:-2, 1:-1] + t[2:, 1:-1] + t[1:-1, :-2] + t[1:-1, 2:]
                near_c = c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:]
                new = ~known & (near_c > 0.0)
                total[new], count[new] = near_t[new] / near_c[new], 1.0
                known = known | new
            when = np.where(known, total, float(total[known].max()))
        when = blur(when.astype(np.float32), 1.6).astype(np.float64)
        gy, gx = np.gradient(depth, land.cell)
        edge = np.abs(depth) < 0.6
        slope = float(np.median(np.hypot(gx, gy)[edge])) if edge.any() else 0.05
        window = lambda v: Window(land.x0, land.y0, land.cell, v)
        return cls(window(depth), window(when), float(np.clip(slope, 0.005, 0.6)))

    def runup(self, height: float, period: float) -> float:
        """How far above the still water the highest waves of a swell of this ``height`` run, in meters."""
        long = GRAVITY * period ** 2 / (2.0 * np.pi)
        s = min(self.slope, 0.3)
        setup = 0.35 * s * np.sqrt(height * long)
        swash = 0.5 * np.sqrt(height * long * (0.563 * s ** 2 + 0.004))
        return float(1.1 * (setup + swash))


class Surf:
    """The surf along one shore at one moment. ``height`` is that of the waves far out, ``period`` the seconds between them."""

    def __init__(self, beach: Beach, height: float, period: float, toward: float, seed: int = 0, time: float = 0.0):
        self.beach, self.height, self.period, self.seed, self.time = beach, height, period, int(seed), float(time)
        a = np.radians(toward)
        self.along = np.cos(a), -np.sin(a)              # unit vector along the crests, far out
        self.run = beach.runup(height, period)
        d = beach.depth
        self.reach = 0.5 * d.cell * (d.values.shape[0] - 1)
        self.middle = d.x0 + self.reach, d.y0 + self.reach
        # Water thrown up a slope comes back after 2 u / (g slope) seconds, with u from the height it reaches. On a flat beach the next
        # wave runs into it before that.
        self.swash = float(np.clip(2.0 * np.sqrt(2.0 * self.run / GRAVITY) / beach.slope, 1.2 * period, 2.0 * period))
        # Small waves make less foam, and it is gone sooner.
        self.white, self.lasts = float(min(1.0, (height / 0.7) ** 0.6)), float(np.clip(0.45 + 0.55 * height, 0.5, 1.4))
        self.deep = 4.0 * height + 1.0, 1.7 * height + 0.4    # the surf takes over from the open sea between these depths

    # ---------------------------------------------------------------------------------- shares
    def edge(self, x, y) -> np.ndarray:
        """1 around the place the surf was worked out for, 0 at the rim of that area."""
        out = np.maximum(np.abs(x - self.middle[0]), np.abs(y - self.middle[1])) / self.reach
        return 1.0 - ease(0.80, 0.98, out)

    def open_sea(self, x, y) -> np.ndarray:
        """Share of the open sea's long waves that is left at points: 1 far out, 0 where the surf has taken over."""
        return 1.0 - (1.0 - ease(self.deep[1], self.deep[0], self.beach.depth.at(x, y))) * self.edge(x, y)

    # ---------------------------------------------------------------------------------- the surface
    def _crests(self, x, y):
        """The crests that matter at each point: seconds since each passed (negative: still to come) and its height as a share
        of the usual one. Every crest keeps its number, and with it its own unevenness, on its whole way in."""
        s = x * self.along[0] + y * self.along[1]
        count = (self.time - self.beach.when.at(x, y)) / self.period
        newest = np.floor(count + 0.5)
        for k in range(1, -OLDEST, -1):
            number = newest + k
            late = 0.13 * noise2(s / 55.0, number * 3.71 + 0.5, self.seed + 41) + 0.03 * noise2(s / 9.0, number * 5.3 + 0.5, self.seed + 42)
            size = (1.0 + 0.55 * noise2(s / 75.0, number * 1.31 + 0.5, self.seed + 43) + 0.30 * noise2(s / 21.0, number * 2.93 + 0.5, self.seed + 50)
                    + 0.30 * noise2(number * 0.23, np.full_like(s, 0.5), self.seed + 44))
            yield (count - number - late) * self.period, np.clip(size, 0.3, 1.7), number, s

    def at(self, x, y, depth) -> dict[str, np.ndarray]:
        """Rise of the water over its still level at points where the still water is ``depth`` meters deep (negative on land), and the
        foam on it from 0 to 1. On land that no wave reaches the rise lies below the ground."""
        x, y, depth = (np.asarray(v, np.float64) for v in np.broadcast_arrays(x, y, depth))
        broad = np.maximum(self.beach.depth.at(x, y), 0.03)                # without small bumps, for the size of the waves
        speed = 2.0 * np.pi / self.period / wave_number(self.period, broad)
        grown = np.minimum(self.height * growth(self.period, broad), 2.2 * self.height)
        share = (1.0 - self.open_sea(x, y)) * self.edge(x, y)
        wave, clear, climb = np.zeros_like(x), np.ones_like(x), np.full_like(x, -np.inf)
        for age, size, number, s in self._crests(x, y):
            tall = size * grown
            near = tall / (BREAKS_AT * broad)
            broken = ease(0.86, 1.25, near)
            steep = ease(0.35, 1.0, near)
            limit = KEEPS * broad * 1.18
            tall = tall / (1.0 + (tall / limit) ** 4) ** 0.25
            # A long round swell, then a peak with flat water between, then a wall of water with a long back.
            before = (0.20 - 0.10 * ease(0.0, 0.6, steep)) * (1.0 - steep) + np.maximum(1.0 * tall / (speed * self.period), 0.018) * steep
            behind = 0.20 - 0.09 * ease(0.0, 0.7, steep) + 0.13 * broken
            u = age / self.period
            shape = 1.0 / np.cosh(np.clip(np.where(u < 0.0, u / before, u / behind), -30.0, 30.0)) ** 2
            # Less its own mean, so that waves neither add water nor take any. The shares of neighboring crests add up to one.
            wave += tall * (shape - (before + behind) * np.clip(1.0 - np.abs(u), 0.0, 1.0))
            # The white water of a broken crest is lumpy, and boils as it goes.
            boil = noise2(s / 1.7 + 2.3 * age, number * 7.3 + 0.8 * self.time, self.seed + 47) + 0.5 * noise2(s / 0.6 - 4.0 * age, number * 5.9 + 1.7 * self.time, self.seed + 49)
            wave += 0.28 * broken * tall * shape * boil
            # On the beach the water of the crest climbs as a tongue, slower and slower, and then seeps away.
            lobes = size * (1.0 + 0.32 * noise2(s / 7.0, number * 2.17 + 0.5, self.seed + 45) + 0.12 * noise2(s / 2.6, number * 4.1 + 0.5, self.seed + 46))
            v = np.clip(age / self.swash, 0.0, 1.0)
            up, down = np.clip(v / 0.45, 0.0, 1.0), np.clip((v - 0.45) / 0.55, 0.0, 1.0)
            climb = np.maximum(climb, self.run * lobes * (1.0 - (1.0 - up) ** 1.7) * np.cos(0.5 * np.pi * down) ** 2)
            # It gets to higher ground later, and to the highest not at all.
            need = np.maximum(0.18 * self.run - depth, 0.0) / (self.run * lobes)
            since = age - 0.45 * self.swash * (1.0 - (1.0 - np.minimum(need, 1.0)) ** (1.0 / 1.7))
            # A broken crest tumbles down its own front, so that is white as well. The foam stays where it was made while the crest runs on.
            made = ease(-2.8 * before * self.period, -1.1 * before * self.period, since) * ease(1.0, 0.8, need)
            since = np.maximum(since, 0.0) / self.lasts
            thick = np.clip(0.75 + 0.7 * noise2(s / 11.0, number * 3.3 + 0.5, self.seed + 48), 0.25, 1.2)
            left = self.white * (0.68 * np.exp(-since / (1.2 * thick)) + 0.32 * thick * np.exp(-since / 5.0))
            clear *= 1.0 - np.clip(broken * made * left, 0.0, 1.0)
        # Thin at its tip and level behind: the water lies on the sand and does not cut into it.
        over = climb - 0.18 * self.run + depth
        film = np.where(over > 0.0, over ** 2 / (np.abs(over) + 0.10), np.maximum(over, -0.25))
        sheet = film - depth
        mixed = ease(0.02, 0.30 + 0.35 * self.height, depth)
        rise = share * (sheet * (1.0 - mixed) + wave * mixed) + (1.0 - share) * np.where(depth > 0.0, 0.0, -0.02)
        tip = np.where(over > 0.0, np.exp(-over / 0.035), 0.0) * self.white
        foam = share * np.maximum((1.0 - clear) * (0.75 + 0.25 * mixed), 0.85 * tip * (1.0 - mixed))
        return {"rise": rise, "foam": np.clip(foam, 0.0, 1.0)}
