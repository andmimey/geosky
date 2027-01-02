"""Where still water lies on land: which ground it covers, how deep, and how a pond is dug where the land has no hollow.
NumPy only.

Everything starts from a function that gives the height of the ground. :func:`survey` reads it on a square grid around a
place, :func:`flood` finds the ground that is joined to that place and lies below a level, and :func:`brim` the level at which
the hollow there would run over. Land made by erosion drains, so it has few hollows of its own. :class:`Basin` digs one: its
outline swells into low ground and draws back from high ground, as a real shore does, its bed is shallow along the
edge, and on the low side the ground is raised to a sill that holds the water.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ground import terrain_erosion as erosion
from ..ground.terrain_noise import fbm2, noise2
from .waves import ease

DRY = 500.0            # "meters above the water" for ground that has nothing to do with it


@dataclass
class Window:
    """Values on a square grid: ``values[j, i]`` belongs to ``(x0 + i * cell, y0 + j * cell)``."""

    x0: float
    y0: float
    cell: float
    values: np.ndarray

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.values.shape[0]
        return self.x0 + np.arange(n) * self.cell, self.y0 + np.arange(n) * self.cell

    def nearest(self, x: float, y: float) -> tuple[int, int]:
        """Row and column of the grid point nearest to a place."""
        n = self.values.shape[0]
        return (int(np.clip(round((y - self.y0) / self.cell), 0, n - 1)), int(np.clip(round((x - self.x0) / self.cell), 0, n - 1)))

    def at(self, x, y, outside: float | None = None) -> np.ndarray:
        """Values at points, in a straight line between grid points. Beyond the grid: its edge, or ``outside``."""
        v, n = self.values, self.values.shape[0]
        px, py = (np.asarray(x, np.float64) - self.x0) / self.cell, (np.asarray(y, np.float64) - self.y0) / self.cell
        cx, cy = np.clip(px, 0.0, n - 1.000001), np.clip(py, 0.0, n - 1.000001)
        i, j = cx.astype(np.int64), cy.astype(np.int64)
        tx, ty = cx - i, cy - j
        out = (v[j, i] * (1 - tx) + v[j, i + 1] * tx) * (1 - ty) + (v[j + 1, i] * (1 - tx) + v[j + 1, i + 1] * tx) * ty
        return out if outside is None else np.where((px == cx) & (py == cy), out, outside)


def survey(height_at, x: float, y: float, reach: float, cells: int = 385) -> Window:
    """Heights of the ground in a square that goes ``reach`` meters to each side of (x, y)."""
    axis = np.linspace(-reach, reach, cells)
    gx, gy = np.meshgrid(x + axis, y + axis)
    return Window(x - reach, y - reach, 2.0 * reach / (cells - 1), np.asarray(height_at(gx, gy), np.float64))


def flood(open_: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """The part of ``open_`` (a grid of yes and no) that is joined to ``start`` along rows and columns."""
    reached = np.zeros(open_.shape, bool)
    if not open_[start]:
        return reached
    reached[start] = True
    while True:
        before = np.count_nonzero(reached)
        for turned in (False, True):
            # A stretch of open cells in one row is reached as a whole as soon as one of its cells is.
            o, r = (open_.T, reached.T) if turned else (open_, reached)
            edge = np.ones(o.shape, bool)
            edge[:, 1:] = o[:, 1:] != o[:, :-1]
            stretch = np.cumsum(edge.ravel()) - 1
            hit = np.bincount(stretch, weights=r.ravel()) > 0.0
            r[:] = hit[stretch].reshape(o.shape) & o
        if np.count_nonzero(reached) == before:
            return reached


def lowest_below(z: np.ndarray, start: tuple[int, int]) -> tuple[int, int]:
    """The bottom of the hollow that ``start`` lies in: where a ball would come to rest."""
    towards, _ = erosion.receivers(z, 1.0)
    cell = start[0] * z.shape[1] + start[1]
    while towards[cell] != cell:
        cell = int(towards[cell])
    return divmod(cell, z.shape[1])


def hollows(z: Window) -> tuple[float, float, float]:
    """The deepest hollow on a grid of heights that would hold water: how deep, and where its lowest point lies."""
    held = erosion.fill_pits(z.values, slope_step=1e-6, max_passes=1200) - z.values
    j, i = np.unravel_index(int(np.argmax(held)), held.shape)
    return float(held[j, i]), float(z.x0 + i * z.cell), float(z.y0 + j * z.cell)


def brim(z: np.ndarray, at: tuple[int, int]) -> float:
    """Level at which water standing at ``at`` begins to run away over the lowest place in the rim."""
    return float(erosion.fill_pits(z, slope_step=1e-6, max_passes=1200)[at])


@dataclass
class Basin:
    """A hollow dug into the land for a pond or a lake.

    ``rise`` holds a value for every place around it: below 1 under water, 1 at the shore, and beyond that how far up the banks.
    """

    level: float
    depth: float
    radius: float
    rise: Window
    seed: int

    BANK = 0.75                       # width of the banks as a share of the radius

    @classmethod
    def dig(cls, height_at, x: float, y: float, radius: float, depth: float, level: float | None = None, irregular: float = 0.5,
            seed: int = 0) -> "Basin":
        """Plan a hollow of about ``radius`` around (x, y). Without a ``level`` the water stands a little below the lower third
        of the ground around it."""
        window = survey(height_at, x, y, 2.6 * radius, 321)
        gx, gy = np.meshgrid(*window.axes())
        land = erosion.blur(window.values.astype(np.float32), 0.10 * radius / window.cell).astype(np.float64)
        dx, dy = gx - x, gy - y
        bearing = np.random.default_rng([int(seed) & 0x7FFFFFFF, 5501]).uniform(0.0, np.pi)
        # Longer one way than the other, with bays and points.
        u, v = dx * np.cos(bearing) + dy * np.sin(bearing), dy * np.cos(bearing) - dx * np.sin(bearing)
        far = np.hypot(u / (1.0 + 0.35 * irregular), v * (1.0 + 0.25 * irregular)) / radius
        bays = fbm2(gx / (0.95 * radius) + 5.1, gy / (0.95 * radius), seed + 5502, 4, gain=0.48)
        rise = far + 0.62 * irregular * bays * ease(0.15, 0.8, far)
        if level is None:
            level = float(np.percentile(land[np.abs(rise - 1.0) < 0.12], 34.0)) - 0.02 * min(radius, 20.0)
        # The shore follows the land: out into the low ground, back from the high ground.
        rise = rise + 0.45 * irregular * np.tanh((land - level) / (0.16 * radius)) * ease(0.2, 0.9, rise)
        window.values = rise
        return cls(float(level), float(depth), float(radius), window, int(seed))

    def ground(self, x, y, z) -> np.ndarray:
        """Height of the ground at points once the hollow is dug, from the height ``z`` it had before."""
        x, y, z = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(z, np.float64)
        rise = self.rise.at(x, y, outside=9.0)
        near = rise < 1.0 + self.BANK
        if not np.any(near):
            return z
        out = z.copy()
        px, py, r = x[near], y[near], rise[near]
        inside = np.clip(1.0 - r, 0.0, 1.0)
        uneven = 0.85 + 0.15 * np.clip(noise2(px / (0.35 * self.radius), py / (0.35 * self.radius), self.seed + 5503), -1.0, 1.0)
        # A shelf where one can wade, then the slope into the deep part, then a flat floor.
        wade = min(0.18 * self.radius, 0.25 * self.depth)
        bed = self.level - uneven * (wade * ease(0.0, 0.22, inside) * 0.8 + (self.depth - 0.8 * wade) * ease(0.10, 0.78, inside))
        up = np.clip(r - 1.0, 0.0, None)
        bank = self.level + np.minimum(0.16 * up * self.radius, 0.35 + 0.05 * up * self.radius)
        keep = ease(0.02, self.BANK, up)
        banks = bank * (1.0 - keep) + z[near] * keep
        out[near] = np.where(r < 1.0, bed, banks)
        return out


@dataclass
class Strand:
    """The face of a beach. Where waves run up and down they pile the sand steeper than the land around it.

    Heights near the water are stretched by ``steeper``, and the more the closer they are to it, so that ground far above ``high`` or
    below ``deep`` (both in meters from the level) stays as it was."""

    level: float
    steeper: float                    # at most 3, or the ground would fall again behind the beach
    high: float
    deep: float

    def ground(self, x, y, z) -> np.ndarray:
        above = np.asarray(z, np.float64) - self.level
        reach = np.where(above > 0.0, self.high, self.deep)
        return self.level + above * (1.0 + (self.steeper - 1.0) * np.exp(-((above / reach) ** 2)))


@dataclass
class Margin:
    """The edge of still water as it is where nobody has dug it: a low wet shelf, a waterline that runs in and out around tussocks, and shallows between them.

    It changes ground within a hand or two of the ``level`` and is laid over ``under``, the basin that was dug, if there is one."""

    level: float
    amount: float
    seed: int
    under: Basin | None = None

    def uneven(self, x, y) -> np.ndarray:
        """Small ups and downs of the ground, about -1 to 1."""
        out = 0.0
        for k, (wide, share) in enumerate(((2.3, 0.85), (0.95, 0.65), (0.40, 0.34), (0.17, 0.09))):
            out = out + share * noise2(x / wide, y / wide, self.seed + 5541 + k)
        # Tussocks stand close together in some places and are missing in others. Their sides stay flat enough to be earth: anything steeper is taken for rock.
        heads = ease(0.0, 0.55, noise2(x / 0.44, y / 0.44, self.seed + 5549)) * ease(-0.15, 0.25, noise2(x / 1.9, y / 1.9, self.seed + 5550))
        return out + 0.42 * heads

    def ground(self, x, y, z) -> np.ndarray:
        if self.under is not None:
            z = self.under.ground(x, y, z)
        x, y, z = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(z, np.float64)
        above = z - self.level
        near = np.abs(above) < 1.2
        if not np.any(near) or self.amount <= 0.0:
            return z
        out, a = z.copy(), above[near]
        flat = a * (1.0 - 0.62 * min(self.amount, 1.0) * np.exp(-((a / 0.16) ** 2)))
        reach = np.where(a > 0.0, 0.30, 0.45)
        out[near] = self.level + flat + 0.115 * self.amount * np.exp(-((a / reach) ** 2)) * self.uneven(x[near], y[near])
        return out


@dataclass
class Pool:
    """Water that stands at one level. ``cover`` is above 0 where it may lie, and None where it lies on all ground below the level."""

    level: float
    cover: Window | None = None
    basin: Basin | Strand | None = None
    deepest: float = 0.0
    area: float = 0.0
    lowest: tuple[float, float] | None = None

    def allowed(self, x, y) -> np.ndarray:
        """True where this water may stand if the ground is low enough."""
        if self.cover is None:
            return np.ones(np.broadcast_shapes(np.shape(x), np.shape(y)), bool)
        return self.cover.at(x, y, outside=0.0) > 0.0

    def water_at(self, x, y) -> np.ndarray:
        """Level of the water at points, minus infinity where this water never stands."""
        return np.where(self.allowed(x, y), self.level, -np.inf)


@dataclass
class Channel(Pool):
    """Water that runs: the river of the land, whose level falls along its course. ``bed`` is a :class:`geosky.water.stream.Riffles`."""

    bed: object = None

    def allowed(self, x, y) -> np.ndarray:
        return np.isfinite(self.water_at(x, y))

    def water_at(self, x, y) -> np.ndarray:
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        return self.bed.level(x, y)


def _joined(z: Window, at: tuple[int, int], level: float, margin: int = 3) -> tuple[Window, np.ndarray]:
    """Cover of the water at ``level`` around ``at``, let out by a few cells so that the waterline itself is left to the land."""
    wet = flood(z.values < level, at)
    wide = wet.copy()
    for _ in range(margin):
        grown = wide.copy()
        grown[1:] |= wide[:-1]
        grown[:-1] |= wide[1:]
        grown[:, 1:] |= wide[:, :-1]
        grown[:, :-1] |= wide[:, 1:]
        wide = grown
    # Low ground nearby that is cut off from this water stays dry.
    wide &= wet | (z.values >= level)
    return Window(z.x0, z.y0, z.cell, wide.astype(np.float64)), wet


def fill(height_at, at, depth: float | None = None, level: float | None = None, radius: float = 0.0, irregular: float = 0.5, seed: int = 0,
         reach: float = 250.0, widest: float = 6000.0) -> tuple[Pool, list[str]]:
    """Water around the place ``at``: to a ``level``, or ``depth`` meters deep in the hollow there.

    With a ``radius`` a basin is dug first. Returns the water and notes in plain words about what did not go as asked.
    """
    notes: list[str] = []
    x, y = float(at[0]), float(at[1])
    basin = None
    if radius > 0.0:
        basin = Basin.dig(height_at, x, y, radius, depth or 0.15 * radius, level, irregular, seed)
        level, natural = basin.level, height_at
        height_at = lambda px, py: basin.ground(px, py, natural(px, py))
        reach = 2.4 * radius
    given, before = list(notes), 0.0
    while True:
        z, notes = survey(height_at, x, y, reach), list(given)
        bottom = lowest_below(z.values, z.nearest(x, y))
        if level is None:
            top = brim(z.values, bottom)
            held = top - z.values[bottom]
            wanted = held if depth is None else depth
            if held > 1.02 * before and held < wanted * 1.001 and basin is None and 2.0 * reach <= widest:
                before, reach = held, 2.0 * reach              # the rim may lie farther out
                continue
            if held < min(wanted, 0.05):
                raise ValueError(f"the ground at ({x:g}, {y:g}) is no hollow, so water runs off it: give \"radius\" to dig a basin there, "
                                 "or \"level\" to flood all low ground" + _elsewhere(survey(height_at, x, y, 600.0)))
            if wanted > held * 1.001 and held >= 0.4:
                notes.append(f"the hollow holds {held:.2f} m and then runs over, not {wanted:g} m; filled to the brim. Give \"radius\" to dig it deeper")
            if held < 0.4 and (depth is None or depth > held * 1.001):
                notes.append(f"the hollow at this place is only {held:.2f} m deep. Give \"radius\" and \"depth\" to dig a basin"
                             + _elsewhere(survey(height_at, x, y, 600.0)))
            now = z.values[bottom] + min(wanted, held) - 1e-4
        else:
            now = level
            if z.values[z.nearest(x, y)] >= now:
                if z.values[bottom] >= now:
                    raise ValueError(f"the ground at ({x:g}, {y:g}) lies above the level {now:g} m, so there is no water at that place")
            else:
                bottom = z.nearest(x, y)
        cover, wet = _joined(z, bottom, now)
        edge = wet[0].any() or wet[-1].any() or wet[:, 0].any() or wet[:, -1].any()
        if edge and basin is None and 2.0 * reach <= widest:
            reach *= 2.0
            continue
        if edge:
            notes.append(f"at this level the water runs on past {reach:.0f} m from its place: lower \"level\", or leave \"at\" away to flood all low ground")
        break
    under = np.where(wet, now - z.values, 0.0)
    j, i = np.unravel_index(int(np.argmax(under)), under.shape)
    pool = Pool(float(now), cover, basin, float(under.max()), float(np.count_nonzero(wet) * z.cell ** 2),
                (float(z.x0 + i * z.cell), float(z.y0 + j * z.cell)))
    return pool, notes


def _elsewhere(z: Window) -> str:
    deep, x, y = hollows(z)
    return f". The deepest hollow within 600 m is at ({x:.0f}, {y:.0f}) and holds {deep:.1f} m" if deep > 0.5 else ""


def lay(land, pools: list[Pool], runup: list[float] | None = None, bare: float = 0.0) -> None:
    """Put pools into finished land (a :class:`geosky.ground.terrain.Terrain`): dig their basins into its mesh and its sampler, store
    for the shader how far each point lies above the water, and let the sampler know where water stands.

    ``runup`` is how high waves run up the shore of each, which counts as wet ground, and ``bare`` the height of the strip above that
    where no grass grows.
    """
    surface, sampler = land.surface, land.sampler
    points = surface["points"]
    x, y = points[:, 0].astype(np.float64), points[:, 1].astype(np.float64)
    dug = [p.basin for p in pools if p.basin is not None]
    if dug:
        def ground(px, py, pz):
            for basin in dug:
                pz = basin.ground(px, py, pz)
            return pz

        before = points[:, 2].copy()
        points[:, 2] = ground(x, y, before)
        if hasattr(sampler, "levels"):
            for level in sampler.levels:
                level.grid.z = ground(*level.grid.mesh_axes(), level.grid.z).astype(np.float32)
            sampler.refresh()
        else:
            natural = sampler._heights
            sampler._heights = lambda px, py: (lambda z, wet: (ground(px, py, z), wet))(*natural(px, py))
        moved = np.flatnonzero(np.abs(points[:, 2] - before) > 1e-4)
        surface["layers"]["slope"][moved] = sampler.slope_at(x[moved], y[moved]) / 90.0
    above = np.full(len(points), DRY, np.float32)
    for pool, run in zip(pools, runup or [0.0] * len(pools)):
        if isinstance(pool, Channel):
            level = pool.water_at(x, y)
            near = np.isfinite(level)
            above[near] = np.minimum(above[near], points[near, 2] - level[near])
            continue
        near = pool.allowed(x, y) | (_around(pool, x, y) if pool.cover is not None else False)
        above[near] = np.minimum(above[near], points[near, 2] - pool.level - run)
    surface["layers"]["shore"] = above
    # Grass stands down to the water's edge, thinly over the last hand's width, and not on a beach.
    dry = ease(0.0, 0.08, above - bare)
    for pool, run in zip(pools, runup or [0.0] * len(pools)):
        if isinstance(pool.basin, Margin):
            # It grows right into the shallows in one place and leaves wet earth bare in the next.
            near = above < 0.6
            torn = above[near] + run + 0.085 * pool.basin.amount * (noise2(x[near] / 0.62, y[near] / 0.62, pool.basin.seed + 5561) + 0.7 * noise2(x[near] / 0.21, y[near] / 0.21, pool.basin.seed + 5562))
            dry[near] = ease(-0.02, 0.14, torn - bare)
    surface["layers"]["dry"] = dry.astype(np.float32)
    sampler.pools = list(pools)


def water_over(ground, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Height of the still water surface and depth of the water at points, for what is to stand in it, such as reeds.

    ``ground`` is the sampler of the land, which :func:`geosky.ground.terrain.build` returns and every scene hands to what stands on it. It knows ponds, lakes,
    the sea and rivers once they are planned. Where there is no water the height is minus infinity and the depth 0. Waves are left out: they go up and
    down around this height."""
    level = np.asarray(ground.water_at(x, y), np.float64)
    depth = level - np.asarray(ground.height_at(x, y), np.float64)
    return np.where(depth > 0.0, level, -np.inf), np.where(depth > 0.0, depth, 0.0)


def _around(pool: Pool, x: np.ndarray, y: np.ndarray, reach: int = 24) -> np.ndarray:
    """True within some cells of the water, for the wet and sandy ground along the shore."""
    wide = erosion.blur(pool.cover.values.astype(np.float32), reach / 3.0) > 1e-3
    return Window(pool.cover.x0, pool.cover.y0, pool.cover.cell, wide.astype(np.float64)).at(x, y, outside=0.0) > 0.0
