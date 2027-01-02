"""Surf as it is seen on a real beach: unequal waves that break where it is shallow, curl over or spill, and run up the sand. NumPy only.

:mod:`geosky.water.surf` gives every crest the same life. Here each has its own. Swell comes in sets, and no crest is equally high
along its length. :class:`Coast` follows the waves in along their paths over the bed, for nine sizes of wave at once: how
they slow down and grow, where each begins to break, how it loses height as white water, and where the water is deep enough behind a
bar for it to heal and break again at the shore. What is stored is only what depends on the place and on the size. Any crest at any moment
is then looked up by its own size, so the surface still follows from the seed and the time alone.

The loss of height in broken waves is from W. R. Dally, R. G. Dean and R. A. Dalrymple, "Wave height variation across beaches of
arbitrary profile", Journal of Geophysical Research 90, 1985: a broken wave settles toward 0.4 of the depth. The depth in which a wave of some
height breaks grows with the slope of the bed (J. R. Weggel, "Maximum breaker height", Journal of the Waterways Division 98,
1972). The shape of the breaking crest is :mod:`geosky.water.profile`. Bars of sand under the surf are crescents, with gaps where the
water runs out again (L. D. Wright and A. D. Short, "Morphodynamic variability of surf zones and beaches", Marine Geology 56, 1984).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ground.terrain_erosion import blur
from ..ground.terrain_noise import hash2, noise2, noise3
from . import profile
from .basin import Window, survey
from .surf import Beach, growth, wave_number
from .waves import GRAVITY, ease

SIZES = np.geomspace(0.25, 1.9, 9)      # sizes of wave, as shares of the height of the swell, that are followed in
SETTLES = 0.42                          # height over depth toward which white water sinks
LOSES = 0.17                            # how fast, per depth of way
CRESTS = 5                              # crests whose foam is still followed


@dataclass
class Face:
    """The face of a beach that waves have built: as steep as asked from a few meters under the water up to a berm, and beyond both the land as it was.

    The land is lifted behind the berm and the sea made deeper beyond the face, by an amount that fades with the height above the water, so the shape
    of the coast stays. Heights alone decide, which keeps the waterline where it is."""

    level: float
    steeper: float                      # slope of the face as a multiple of the land's
    berm: float                         # meters by which the land behind the beach is lifted at most
    foot: float                         # depth in meters down to which the face runs

    def ground(self, x, y, z) -> np.ndarray:
        above = np.asarray(z, np.float64) - self.level
        more = self.steeper - 1.0
        up = self.berm * (1.0 - np.exp(-np.maximum(above, 0.0) * more / self.berm)) * np.exp(-((np.maximum(above, 0.0) / (7.0 * self.berm)) ** 2))
        most = self.foot * more / self.steeper
        down = most * (1.0 - np.exp(-np.maximum(-above, 0.0) * more / most)) if most > 0.0 else 0.0
        return self.level + above + np.where(above > 0.0, up, -down)


@dataclass
class Bars:
    """The bed under the surf: the face of the beach, and off it a bar of sand in crescents with a trough behind."""

    strand: Face | None
    level: float
    height: float                       # of the swell, which makes the bar where it breaks
    amount: float                       # 0 none, 1 a strong bar
    seed: int

    def ground(self, x, y, z) -> np.ndarray:
        x, y, z = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(z, np.float64)
        if self.strand is not None:
            z = self.strand.ground(x, y, z)
        depth, h = self.level - z, max(self.height, 0.25)
        near = (depth > 0.1 * h) & (depth < 8.0 * h)
        if self.amount <= 0.0 or not np.any(near):
            return z
        px, py, d = x[near], y[near], depth[near] / h
        strong = np.clip(0.62 + 1.25 * noise2(px / 78.0, py / 78.0, self.seed + 5601), 0.0, 1.15)
        place = 2.75 * (1.0 + 0.40 * noise2(px / 120.0, py / 120.0, self.seed + 5602))
        lumps = 1.0 + 0.5 * noise2(px / 17.0, py / 17.0, self.seed + 5603)
        bar = 1.25 * strong * lumps * np.exp(-((d - place) / 0.95) ** 2)
        trough = 0.45 * np.exp(-((d - 0.52 * place) / 0.42) ** 2)
        out = z.copy()
        out[near] += self.amount * h * (bar - trough) * ease(0.1, 0.6, d)
        return out


def _smooth_at(w: Window, x, y) -> np.ndarray:
    """Values of a window at points, on a curve through the grid points, so that a crest has no corners."""
    v, n = w.values, w.values.shape[0]
    px = np.clip((np.asarray(x, np.float64) - w.x0) / w.cell, 1.0, n - 2.000001)
    py = np.clip((np.asarray(y, np.float64) - w.y0) / w.cell, 1.0, n - 2.000001)
    i, j = px.astype(np.int64), py.astype(np.int64)
    tx, ty = px - i, py - j

    def weights(t):
        return (0.5 * (-t + 2 * t ** 2 - t ** 3), 0.5 * (2 - 5 * t ** 2 + 3 * t ** 3), 0.5 * (t + 4 * t ** 2 - 3 * t ** 3), 0.5 * (t ** 3 - t ** 2))

    flat, wx, out = v.ravel(), weights(tx), 0.0
    for k, w_y in zip((-1, 0, 1, 2), weights(ty)):
        row = (j + k) * n + i
        out = out + w_y * sum(w_x * flat[row + m] for m, w_x in zip((-1, 0, 1, 2), wx))
    return out


@dataclass
class Coast(Beach):
    """A :class:`Beach` with what becomes of waves of every size on their way in. ``ways`` holds, for each size in :data:`SIZES` and each
    cell: the height in meters, the stage of the first breaking (see :mod:`geosky.water.profile`), how much that one still counts (1 until the wave has
    healed), the stage of the second, and how far the wave is one that plunges."""

    ways: np.ndarray = None
    pace: Window = None                 # meters a second at which crests run
    east: Window = None                 # the way they run, as a unit vector
    north: Window = None
    broad: Window = None                # still depth over the broad shape of the beach, negative on land

    @classmethod
    def made(cls, height_at, level: float, at, height: float, period: float, toward: float, plunges: float | None = None, reach: float = 520.0,
             cells: int = 353) -> "Coast":
        plain = Beach.around(height_at, level, at, period, toward, reach, cells)
        when, cell = plain.when.values, plain.when.cell
        depth = np.maximum(blur((level - survey(height_at, float(at[0]), float(at[1]), reach, cells).values).astype(np.float32), 1.1).astype(np.float64), 0.05)
        gy, gx = np.gradient(blur(when.astype(np.float32), 1.5).astype(np.float64), cell)
        slow = np.hypot(gx, gy)
        pace = np.clip(1.0 / np.maximum(slow, 1e-6), 0.7, 0.25 * GRAVITY * period)
        ex, ey = gx / np.maximum(slow, 1e-9), gy / np.maximum(slow, 1e-9)
        window = lambda v: Window(plain.when.x0, plain.when.y0, cell, v)
        ways = _follow(when, depth, pace, ex, ey, cell, height, period, plunges)
        # On land there are no waves to follow. It takes what the nearest water has, so that the last wave keeps its state to the edge.
        known = (level - survey(height_at, float(at[0]), float(at[1]), reach, cells).values) > 0.16
        spread = _nearest(known)
        ways = ways.reshape(SIZES.size, -1, 5)[:, spread].reshape(ways.shape)
        broad = blur((level - survey(height_at, float(at[0]), float(at[1]), reach, cells).values).astype(np.float32), 7.0 / cell).astype(np.float64)
        return cls(plain.depth, plain.when, plain.slope, ways, window(pace), window(ex), window(ey), window(broad))


def _nearest(known: np.ndarray) -> np.ndarray:
    """For every cell the number of the nearest cell that is ``known``, counted along the flattened grid."""
    n = known.shape[0]
    j, i = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    best, away = np.where(known, j * n + i, -1), np.where(known, 0.0, np.inf)
    step = n // 2
    while step >= 1:
        for dj in (-step, 0, step):
            for di in (-step, 0, step):
                a, b = np.clip(j + dj, 0, n - 1), np.clip(i + di, 0, n - 1)
                other = best[a, b]
                far = np.where(other >= 0, np.hypot(j - other // n, i - other % n), np.inf)
                closer = far < away
                best, away = np.where(closer, other, best), np.where(closer, far, away)
        step //= 2
    return np.maximum(best, 0).ravel()


def _follow(when, depth, pace, ex, ey, cell, height, period, plunges) -> np.ndarray:
    """March all sizes of wave in, cell after cell in the order in which a crest passes."""
    n = when.shape[0]
    kinds = SIZES.size
    grows = growth(period, depth)
    out = np.empty((n * n, kinds, 5))
    out[:] = np.nan
    first = grows[:, :, None] * height * SIZES
    jj, ii = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    step = 1.3
    ux, uy = np.clip(ii - step * ex, 0.0, n - 1.000001), np.clip(jj - step * ey, 0.0, n - 1.000001)
    i0, j0 = ux.astype(np.int64), uy.astype(np.int64)
    fx, fy = ux - i0, uy - j0
    corners = np.stack([j0 * n + i0, j0 * n + i0 + 1, (j0 + 1) * n + i0, (j0 + 1) * n + i0 + 1], axis=-1).reshape(-1, 4)
    shares = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], axis=-1).reshape(-1, 4)
    edge = ((ii - step * ex < 0) | (ii - step * ex > n - 1) | (jj - step * ey < 0) | (jj - step * ey > n - 1)).ravel()
    grows, depth, pace, first = grows.ravel(), depth.ravel(), pace.ravel(), first.reshape(-1, kinds)
    seconds = step * cell / pace
    order = np.argsort(when.ravel(), kind="stable")
    sorted_when = when.ravel()[order]
    bands = np.searchsorted(sorted_when, np.arange(sorted_when[0], sorted_when[-1] + 0.4, 0.16))
    fall = lambda h: 1.0 / profile.fall_time(h)
    for a, b in zip(bands[:-1], bands[1:]):
        if a == b:
            continue
        cells = order[a:b]
        known = np.isfinite(out[corners[cells], 0, 0])
        share = np.where(known, shares[cells], 0.0)
        total = share.sum(axis=1)
        fresh = edge[cells] | (total < 0.05)
        before = np.einsum("ck,cksv->csv", share / np.maximum(total, 1e-9)[:, None], np.where(known[:, :, None, None], out[corners[cells]], 0.0))
        grew = np.where(total > 0.0, grows[cells] / np.maximum((share * grows[corners[cells]]).sum(axis=1) / np.maximum(total, 1e-9), 1e-9), 1.0)
        rises = np.where(total > 0.0, ((share * depth[corners[cells]]).sum(axis=1) / np.maximum(total, 1e-9) - depth[cells]) / (step * cell), 0.0)
        h, one, counts, two, thrown = (before[..., v] for v in range(5))
        d, dt = depth[cells][:, None], seconds[cells][:, None]
        tall = h * grew[:, None]
        slope = np.clip(rises, 0.0, 0.25)[:, None]
        limit = (0.78 + 1.6 * slope) * d
        near = tall / limit
        breaking = np.where(counts > 0.5, one, two) > 0.0
        settled = (SETTLES * d) ** 2
        sinks = np.where(breaking, np.minimum(tall ** 2, settled + np.maximum(tall ** 2 - settled, 0.0) * np.exp(-2.0 * LOSES * pace[cells][:, None] / d * dt)), tall ** 2)
        tall = np.sqrt(np.minimum(sinks, (1.15 * limit) ** 2))
        healed = breaking & (tall < 1.10 * SETTLES * d) & (d > 0.35 * height)
        # Before it breaks the stage follows the height against the depth, and after that the clock.
        waiting = -1.0 + ease(0.55, 1.0, near)
        runs = np.minimum(dt * fall(tall), 0.45)
        in_one = counts > 0.5
        new_one = np.where(one > 0.0, one + runs, np.where(near >= 1.0, np.maximum(one, -0.3) + runs, np.minimum(waiting, -1e-3)))
        new_counts = np.where(in_one & healed | ~in_one, counts * np.exp(-dt / 1.5), counts)
        new_two = np.where(in_one, -1.0, np.where(two > 0.0, two + runs, np.where(near >= 1.0, np.maximum(two, -0.3) + runs, np.minimum(waiting, -1e-3))))
        if plunges is None:
            form = ease(0.36, 0.80, profile.similarity(np.maximum(slope, 0.012), tall, period))
        else:
            form = np.full_like(tall, plunges)
        before_it = np.where(in_one, one, two) < 0.0
        new_thrown = np.where(before_it, thrown + (form - thrown) * np.minimum(dt / 1.2, 1.0), thrown)
        made = np.stack([tall, np.minimum(new_one, 9.0), new_counts, np.minimum(new_two, 9.0), new_thrown], axis=-1)
        start = np.stack([first[cells], np.full_like(first[cells], -1.0), np.ones_like(first[cells]), np.full_like(first[cells], -1.0),
                          np.full_like(first[cells], 0.3 if plunges is None else plunges)], axis=-1)
        out[cells] = np.where(fresh[:, None, None], start, made)
    out = np.where(np.isfinite(out), out, 0.0)
    return np.moveaxis(out.reshape(n, n, kinds, 5), 2, 0).astype(np.float32)


class Breakers:
    """The surf along one coast at one moment. It answers like :class:`geosky.water.surf.Surf`, and its points move sideways too."""

    def __init__(self, beach: Coast, height: float, period: float, toward: float, seed: int = 0, time: float = 0.0, sets: float = 1.0):
        self.beach, self.height, self.period, self.seed, self.time, self.sets = beach, height, period, int(seed), float(time), float(sets)
        a = np.radians(toward)
        self.along = np.cos(a), -np.sin(a)              # unit vector along the crests, far out
        self.run = 0.92 * beach.runup(height, period)
        d = beach.depth
        self.reach = 0.5 * d.cell * (d.values.shape[0] - 1)
        self.middle = d.x0 + self.reach, d.y0 + self.reach
        self.swash = float(np.clip(2.0 * np.sqrt(2.0 * self.run / GRAVITY) / beach.slope, 1.15 * period, 1.9 * period))
        self.white, self.lasts = float(min(1.0, (height / 0.6) ** 0.5)), float(np.clip(0.7 + 0.6 * height, 0.7, 1.9))
        self.pulls = 0.25 + 0.5 * height                      # depth from which a tongue takes the foam along
        self.deep = 5.2 * height + 1.0, 3.6 * height + 0.5    # the surf takes over from the open sea between these depths

    # ---------------------------------------------------------------------------------- shares
    def edge(self, x, y) -> np.ndarray:
        """1 around the place the surf was worked out for, 0 at the rim of that area."""
        out = np.maximum(np.abs(x - self.middle[0]), np.abs(y - self.middle[1])) / self.reach
        return 1.0 - ease(0.84, 0.97, out)

    def open_sea(self, x, y) -> np.ndarray:
        """Share of the open sea's long waves that is left at points: 1 far out, 0 where the surf has taken over."""
        return 1.0 - (1.0 - ease(self.deep[1], self.deep[0], self.beach.depth.at(x, y))) * self.edge(x, y)

    def closest(self, r: float, pixel: float) -> float:
        """Most meters between two points of a mesh that is to carry the breaking crests, seen from ``r`` meters away with pixels of so many degrees."""
        return max(0.05 * max(self.height, 0.4), 1.4 * np.radians(pixel) * r * (1.0 + r / 110.0))

    # ---------------------------------------------------------------------------------- the crests
    def crest(self, number, s) -> tuple[np.ndarray, np.ndarray]:
        """How late a crest is, in periods, and its height as a share of the usual one, along its length ``s``."""
        row = number * 7.13 + 0.5
        one = hash2(number.astype(np.int64), np.zeros_like(number, np.int64), self.seed, 61) - 0.5
        late = 0.26 * one * self.sets + 0.30 * noise2(s / 140.0, row, self.seed + 41) + 0.10 * noise2(s / 38.0, row, self.seed + 42) + 0.022 * noise2(s / 9.0, row, self.seed + 51)
        group = noise2(number / 5.3, np.full_like(s, 0.5), self.seed + 44) / 0.42
        size = 1.0 + self.sets * (0.34 * np.clip(group, -1.6, 1.6) + 0.30 * (hash2(number.astype(np.int64), np.ones_like(number, np.int64), self.seed, 62) - 0.5))
        size = size * (1.0 + 0.75 * noise2(s / 95.0, row, self.seed + 43) + 0.38 * noise2(s / 27.0, row, self.seed + 50))
        return late, np.clip(size, SIZES[0], SIZES[-1])

    def _look_up(self, size, x, y):
        """What has become of waves of this ``size`` at points: height, two stages and their shares, and the form of breaking."""
        ways, w = self.beach.ways, self.beach.when
        kinds, n = ways.shape[0], ways.shape[1]
        px = np.clip((x - w.x0) / w.cell, 0.0, n - 1.000001)
        py = np.clip((y - w.y0) / w.cell, 0.0, n - 1.000001)
        pk = np.clip(np.log(size / SIZES[0]) / np.log(SIZES[1] / SIZES[0]), 0.0, kinds - 1.000001)
        i, j, k = px.astype(np.int64), py.astype(np.int64), pk.astype(np.int64)
        tx, ty, tk = px - i, py - j, pk - k
        flat, out = ways.reshape(-1, 5), 0.0
        for dk, wk in ((0, 1 - tk), (1, tk)):
            for dj, wj in ((0, 1 - ty), (1, ty)):
                row = ((k + dk) * n + j + dj) * n + i
                out = out + (wk * wj)[:, None] * ((1 - tx)[:, None] * flat[row] + tx[:, None] * flat[row + 1])
        return out.T

    def at(self, x, y, depth, spacing=0.0) -> dict[str, np.ndarray]:
        """The water at points that rest at (x, y) over a still depth of ``depth`` meters (negative on land).

        ``east``, ``north`` and ``rise`` are how far they are moved; ``foam`` 0 to 1; ``formed`` is 1 where the mesh itself carries the
        shape of the water; ``thin`` the thickness in meters of the water that light comes through in a crest; ``milk`` the share of
        fine bubbles in the water; and ``froth`` where the foam there came from, which moves with the water. ``spacing`` is the
        distance to the next point of the mesh: lumps smaller than that are left out."""
        x, y, depth, spacing = (np.array(v, np.float64).ravel() for v in np.broadcast_arrays(x, y, depth, spacing))
        beach = self.beach
        broad = np.maximum(beach.depth.at(x, y), 0.03)
        pace, ex, ey = (w.at(x, y) for w in (beach.pace, beach.east, beach.north))
        size_of = np.maximum(np.hypot(ex, ey), 1e-6)
        ex, ey = ex / size_of, ey / size_of
        share = (1.0 - self.open_sea(x, y)) * self.edge(x, y)
        s = x * self.along[0] + y * self.along[1]
        across = y * self.along[0] - x * self.along[1]
        count = (self.time - _smooth_at(beach.when, x, y)) / self.period
        newest = np.floor(count + 0.5)
        n = x.size
        sand = ease(0.25, -0.05, depth)                            # where only tongues of water come
        wave, ahead, clear, milk, climb = np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n), np.full(n, -np.inf)
        thin, drift, fresh = np.full(n, np.inf), np.zeros(n), np.zeros(n)
        for k in range(2, -CRESTS, -1):
            number = newest + k
            late, size = self.crest(number, s)
            age = (count - number - late) * self.period            # seconds since it passed, negative while it is to come
            # What stands ahead of a crest belongs to it as it is now, and what lies behind to what it was when it came by.
            reach = np.clip(-age * pace, 0.0, 25.0)
            tall, one, counts, two, thrown = self._look_up(size, x - reach * ex, y - reach * ey)
            stage = np.where(counts > 0.5, one, two)
            holds = ease(0.0, 0.5, np.abs(2.0 * counts - 1.0))     # between a wave that heals and one that breaks again nothing is white
            u = age / self.period
            # ------------------------------------------------------------------------- the crest itself
            steep = ease(-1.0, -0.05, stage) * holds * ease(0.05, 0.10, tall)
            long = 0.19 - 0.05 * ease(-1.0, -0.4, stage) * holds
            torn = ease(0.9, 2.0, stage) * holds
            behind = np.clip(0.19 - 0.06 * steep + 0.07 * torn, 0.02, None) * pace * self.period
            q = -age * pace                                         # meters ahead of the crest
            # A wave that begins to break is part round hill and part steep front.
            hill = np.maximum(long * pace * self.period, 0.9 * tall)
            wide = hill * (1.0 - steep) + tall * steep
            shape = np.where(q > 0.0, profile.round_crest(q / hill) * (1.0 - steep), profile.round_crest(q / behind))
            forward = np.zeros(n)
            near = np.flatnonzero((q > 0.0) & (q < profile.AHEAD * tall) & (tall > 0.05) & (steep > 0.0))
            white, creases = np.zeros(n), np.zeros(n)
            if near.size:
                # The lip is not thrown evenly along the crest. A sheet that is thrown far holds together better than a crest that crumbles.
                sheet = ease(0.5, 0.9, thrown[near])
                ragged = (0.24 - 0.13 * sheet) * noise2(s[near] / (1.3 * tall[near] + 0.3), number[near] * 3.1 + 0.5, self.seed + 53) + (0.09 - 0.065 * sheet) * noise2(s[near] / (0.35 * tall[near] + 0.08), number[near] * 3.7 + 0.5, self.seed + 54)
                at = stage[near] + ragged * ease(0.0, 0.5, stage[near]) * ease(3.0, 1.5, stage[near])
                dx, z, w = profile.front(q[near] / tall[near], at, thrown[near] * holds[near])
                forward[near] = dx * tall[near] * steep[near]
                shape[near] += z * steep[near]
                white[near] = w * ease(-0.1, 0.1, stage[near])
            mean = (wide + behind) / (pace * self.period)
            wave += tall * (shape - mean * np.clip(1.0 - np.abs(u), 0.0, 1.0))
            ahead += forward
            # Light comes through the top of a crest before it breaks.
            high = np.clip(shape, 0.02, 1.0)
            through = np.arccosh(1.0 / np.sqrt(high)) * (behind + wide)
            thin = np.where(shape > 0.25, np.minimum(thin, 0.10 * tall + through), thin)
            # ------------------------------------------------------------------------- white water
            rough = ease(0.85, 1.35, stage) * holds
            lumps = np.flatnonzero((rough > 0.02) & (q < 1.3 * tall) & (q > -4.0 * tall - 1.0) & (tall > 0.04))
            if lumps.size:
                size_l = np.maximum(tall[lumps], 0.12)
                roll = np.exp(-np.maximum(-q[lumps], 0.0) / (1.6 * size_l)) * ease(1.3, 0.75, q[lumps] / size_l)
                heave = self._lumps(s[lumps], q[lumps], number[lumps], age[lumps], size_l, spacing[lumps])
                wave[lumps] += rough[lumps] * roll * tall[lumps] * 0.40 * heave
                ahead[lumps] += rough[lumps] * roll * tall[lumps] * 0.22 * heave
                creases[lumps] = rough[lumps] * roll * np.clip(-0.25 - heave, 0.0, 1.0)
            # ------------------------------------------------------------------------- foam it leaves behind
            lobes = self._lobes(number, s, size)
            v = np.clip(age / self.swash, 0.0, 1.0)
            up, down = np.clip(v / 0.42, 0.0, 1.0), np.clip((v - 0.42) / 0.58, 0.0, 1.0)
            risen = (1.0 - (1.0 - up) ** 1.8) * np.cos(0.5 * np.pi * down ** 1.15) ** 2
            climb = np.maximum(climb, self.run * lobes * risen)
            need = np.maximum(0.18 * self.run - depth, 0.0) / (self.run * lobes)
            since = age - 0.42 * self.swash * (1.0 - (1.0 - np.minimum(need, 1.0)) ** (1.0 / 1.8))
            passed = ease(-1.0, 0.35, since * pace / np.maximum(tall, 0.1 + 0.3 * sand)) * ease(1.0, 0.8, need)
            old = np.maximum(since, 0.0) / self.lasts
            patch = np.clip(0.72 + 0.80 * noise2(s / 13.0, across / 9.0 + number * 3.3, self.seed + 48) + 0.45 * noise2(s / 3.4, across / 4.2 + number * 5.1, self.seed + 55), 0.12, 1.35)
            strong = rough * ease(5.5, 2.5, stage) * 0.35 + 0.65 * rough
            left = self.white * (0.58 * np.exp(-old / (1.3 * patch * (1.0 - 0.6 * sand))) + 0.36 * (1.0 - 0.25 * sand) * np.minimum(patch, 1.0) * np.exp(-old / 8.0))
            clear *= 1.0 - np.clip(strong * passed * left * (1.0 - 0.45 * creases), 0.0, 1.0)
            clear *= 1.0 - np.clip(white * self.white, 0.0, 1.0)
            fresh = np.maximum(fresh, strong * passed * np.exp(-old / 0.9))
            milk = np.maximum(milk, strong * passed * np.exp(-old / 4.5) * np.minimum(tall / 0.8, 1.0))
            # Foam goes in with the crest, and back with the water that runs out below the next one.
            pushed = ease(-0.05, 0.16, u) * ease(1.05, 0.20, u)
            drift += pushed * tall / np.maximum(broad, 0.35) * 0.33 * pace * 0.9 * ease(0.05, 0.4, broad)
        # Thin at its tip and level behind: the water lies on the sand and does not cut into it.
        over = climb - 0.18 * self.run + depth
        film = np.where(over > 0.0, over ** 2 / (np.abs(over) + 0.11), np.maximum(over, -0.25))
        sheet = film - depth
        mixed = ease(0.02, 0.22 + 0.30 * self.height, depth)
        # On the sand foam rides with the tongue that carries it, which is drawn out evenly from its root to its tip.
        # A step in the sand does not hold it up, so it goes by the broad shape of the beach.
        tongue = np.maximum(climb, 0.0)
        drift += 0.8 * tongue / beach.slope * np.clip((self.pulls - beach.broad.at(x, y)) / (self.pulls + tongue), 0.0, 1.0)
        rise = share * (sheet * (1.0 - mixed) + wave * mixed) + (1.0 - share) * np.where(depth > 0.0, 0.0, -0.02)
        ahead = ahead * share * mixed
        tip = np.where(over > 0.0, np.exp(-over / 0.03), 0.0) * self.white * (0.55 + 0.45 * ease(-0.3, 0.3, noise2(s / 2.2, across / 2.0, self.seed + 56)))
        foam = share * np.maximum(1.0 - clear, 0.85 * tip * (1.0 - mixed))
        froth = np.stack([s, across + drift], axis=1)
        return {"east": ahead * ex, "north": ahead * ey, "rise": rise, "foam": np.clip(foam, 0.0, 1.0), "formed": share,
                "thin": np.where(share > 0.3, thin, np.inf), "milk": np.clip(milk, 0.0, 1.0) * share, "froth": froth, "fresh": np.clip(fresh, 0.0, 1.0) * share}

    def _lobes(self, number, s, size) -> np.ndarray:
        """Reach of a tongue of water up the beach along its front, around 1: wide ones, and smaller ones at their edge."""
        row = number * 2.17 + 0.5
        bent = s + 2.6 * noise2(s / 11.0, row + 0.37, self.seed + 57)
        reach = 1.0 + 0.55 * noise2(bent / 23.0, row, self.seed + 45) + 0.34 * noise2(bent / 7.4, row, self.seed + 46) + 0.13 * noise2(bent / 2.3, row, self.seed + 58)
        return np.clip(size, 0.35, 1.6) ** 0.8 * np.clip(reach, 0.25, 1.8)

    def _lumps(self, s, q, number, age, size, spacing) -> np.ndarray:
        """The heaving surface of white water, about -1 to 1: round heads of foam with creases between them, of several sizes."""
        out = np.zeros(s.size)
        for octave, (scale, share) in enumerate(((0.80, 0.34), (0.37, 0.34), (0.17, 0.28), (0.075, 0.18))):
            wide = scale * size
            seen = ease(1.6, 3.2, wide / np.maximum(spacing, 1e-4))
            used = np.flatnonzero(seen > 0.0)
            if not used.size:
                continue
            w = wide[used]
            p = np.stack([s[used] / w, q[used] / w + 0.25 * age[used] / np.sqrt(w), number[used] * 11.7 + age[used] * 0.9 / np.sqrt(w)], axis=1)
            out[used] += share * seen[used] * (1.0 - 3.2 * np.abs(noise3(p, self.seed + 470 + octave)))
        return out
