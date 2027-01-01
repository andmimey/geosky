"""A cumulus cloud that lives: density at any minute of its life, in plain numpy.

:func:`living_cloud` is the moving counterpart of :func:`geosky.sky.density.heap_cloud`. Asked for
the same seed at a slightly later time it returns the same cloud slightly later, so frames can be
made in any order and nothing pops between them.

How a real one behaves
----------------------
A cumulus is not a body but a relay of warm bubbles. Each bubble (a thermal) leaves the
condensation level, rises for some minutes, mixes with the dry air around it, stalls, sinks a
little and evaporates, while the next one is already on its way up through its remains (thermal
chains: Morrison, Peters and others, "Thermal chains and entrainment in cumulus updrafts", J.
Atmos. Sci. 2020). A rising thermal turns over like a smoke ring: air wells up in the middle of its
cap, spreads outward and is carried down the sides. Around the cloud, evaporation cools a thin
shell of air that sinks (Heus and Jonker, "Subsiding shells around shallow cumulus clouds", J.
Atmos. Sci. 2008).

How that is built here
----------------------
1. Thermals are born on a fixed timetable. Every one is a column of spheres whose height, width and
   dryness are smooth functions of its age. It starts below the base, where it cannot be seen, and
   has shrunk to nothing when it is removed.
2. Smaller bulges ride on the thermals, and still smaller ones on those (the sphere hierarchy of
   Bouthors and Neyret, "Modeling clouds shape", Eurographics short papers 2004). A bulge swells
   near the top of its parent, slides outward and down along the skin at the pace the parent turns
   over, and is swallowed again at the side. That small structures are born on emerging bubbles
   and carried along their surface follows Neyret, "Qualitative simulation of convective cloud
   formation and evolution", Eurographics Workshop on Animation and Simulation 1997.
3. The finest billows are noise, but each bulge carries its own piece of it, turned and scaled with
   the bulge. Detail therefore moves with the skin it belongs to and never slides over it. In the
   crease between two bulges the pieces are mixed, so there is no seam where one takes over. The
   noise itself also changes slowly: feature points of the Worley noise circle inside their
   cells, and the gradients of the Perlin noise rotate (Perlin and Neyret, "Flow noise",
   SIGGRAPH technical sketches 2001). Smaller octaves change faster. With ``cauliflower`` that skin
   carries billows that ride on billows, half as wide from one size to the next.
4. Wind that grows with height leans the thermals over as they climb. New ones start on the upwind
   side, so the cloud grows there and frays downwind. Shearing the cloud's top downwind and moving
   its noise upward over time is also how real-time cloud renderers animate a still cloud
   (Schneider, "Real-time volumetric cloudscapes", GPU Pro 7, 2016).
5. On request the cloud comes apart where it dries: ``torn_edges`` leaves tufts where a turret is old
   or the wind blows over the far side, and ``broken_base`` leaves gaps between the feet of the
   updrafts. :func:`broken_layer` is what remains when a cloud has no updrafts of its own any more.

Times are in minutes, lengths in meters, wind speeds in meters per second.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .. import native
from .density import Grid, _plain, _rotation, ellipsoid_distance, trim

WORKERS = 8
TILE, CELLS = 72, 8                     # voxels and noise cells along one side of a noise tile
MIXED = 5                               # bulges whose billows may mix in one place


def smoothstep(x, lo: float, hi: float):
    if native.core and _plain(x) and type(lo) is type(hi) is float:
        return native.core.smoothstep(x, lo, 1.0 / (hi - lo), False)
    t = np.clip((x - lo) * (1.0 / (hi - lo)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ------------------------------------------------------------------------------------- noise


def _read(field: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Trilinear reading of ``field`` at fractional index positions, wrapping around at the edges."""
    if native.core and field.dtype == np.float32 and x.dtype == y.dtype == z.dtype and x.dtype in (np.float32, np.float64):
        return native.core.trilinear(field, x, y, z, True)
    nx, ny, nz = field.shape
    flat = field.ravel()
    spots = []
    for c, n in ((x, nx), (y, ny), (z, nz)):
        i = np.floor(c)
        part = c - i
        i = i.astype(np.int32) % n
        j = i + 1
        j[j == n] = 0
        spots.append((i, j, part))
    (ix, jx, fx), (iy, jy, fy), (iz, jz, fz) = spots

    def mix(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> np.ndarray:
        b -= a
        b *= f
        a += b
        return a

    def edge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        row = (a * ny + b) * nz
        return mix(np.take(flat, row + iz), np.take(flat, row + jz), fz)

    return mix(mix(edge(ix, iy), edge(ix, jy), fy), mix(edge(jx, iy), edge(jx, jy), fy), fx)


@lru_cache(maxsize=16)
def moving_worley(seed: int, phase: float) -> np.ndarray:
    """Worley noise as in ``density.worley_tile``, whose feature points circle inside their cells.

    ``phase`` counts turns. Each point has its own path and pace, so the pattern never repeats.
    """
    rng = np.random.default_rng([seed, 303])
    start = rng.random((CELLS, CELLS, CELLS, 3))
    pace = rng.uniform(0.5, 1.2, start.shape) * rng.choice((-1.0, 1.0), start.shape)
    pts = (0.5 + 0.46 * np.sin(2 * math.pi * (start + pace * phase))).astype(np.float32)
    axis = (np.arange(TILE, dtype=np.float32) + 0.5) * (CELLS / TILE)
    cell = np.floor(axis).astype(np.int32)
    frac = axis - cell
    if native.core:
        return native.core.worley(pts, cell, frac)
    best = np.full((TILE, TILE, TILE), 9.0, np.float32)
    for dx in (-1, 0, 1):
        ix = (cell + dx) % CELLS
        for dy in (-1, 0, 1):
            iy = (cell + dy) % CELLS
            for dz in (-1, 0, 1):
                iz = (cell + dz) % CELLS
                p = pts[ix[:, None, None], iy[None, :, None], iz[None, None, :]]
                d2 = (p[..., 0] + dx - frac[:, None, None]) ** 2
                d2 += (p[..., 1] + dy - frac[None, :, None]) ** 2
                d2 += (p[..., 2] + dz - frac[None, None, :]) ** 2
                np.minimum(best, d2, out=best)
    return best


@lru_cache(maxsize=16)
def moving_perlin(seed: int, phase: float) -> np.ndarray:
    """Gradient noise with a standard deviation near 1 whose gradients rotate. ``phase`` counts turns."""
    rng = np.random.default_rng([seed, 404])
    shape = (CELLS, CELLS, CELLS, 3)
    a = rng.normal(size=shape)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b = np.cross(a, rng.normal(size=shape))
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    angle = 2 * math.pi * rng.uniform(0.5, 1.2, shape[:3]) * phase
    g = (a * np.cos(angle)[..., None] + b * np.sin(angle)[..., None]).astype(np.float32)
    axis = (np.arange(TILE, dtype=np.float32) + 0.5) * (CELLS / TILE)
    i0 = np.floor(axis).astype(np.int32)
    f = axis - i0
    fade = f * f * f * (f * (f * 6 - 15) + 10)
    if native.core:
        return native.core.perlin(g, i0, f, fade) / 0.27
    out = np.zeros((TILE, TILE, TILE), np.float32)
    for cx in (0, 1):
        ix, wx, fx = (i0 + cx) % CELLS, (fade if cx else 1 - fade), f - cx
        for cy in (0, 1):
            iy, wy, fy = (i0 + cy) % CELLS, (fade if cy else 1 - fade), f - cy
            for cz in (0, 1):
                iz, wz, fz = (i0 + cz) % CELLS, (fade if cz else 1 - fade), f - cz
                gr = g[ix[:, None, None], iy[None, :, None], iz[None, None, :]]
                dot = gr[..., 0] * fx[:, None, None] + gr[..., 1] * fy[None, :, None] + gr[..., 2] * fz[None, None, :]
                out += dot * (wx[:, None, None] * wy[None, :, None] * wz[None, None, :])
    return out / 0.27                   # the standard deviation of unit gradients; a measured one would flicker


class Fbm:
    """Layered moving Perlin noise that can be read at any points."""

    def __init__(self, seed: int, cell: float, octaves: int, minutes: float, period: float, gain: float = 0.5,
                 stretch=(1.0, 1.0, 1.0)):
        """``period`` is the time in minutes in which the largest octave changes completely. Each
        smaller octave changes faster, by the two-thirds power of its size as eddies in air do."""
        rng = np.random.default_rng([seed, 505])
        self.layers, amp, power = [], 1.0, 0.0
        for k in range(octaves):
            size = cell / 2 ** k
            tile = moving_perlin(seed * 16 + k, round(minutes / (period * 2 ** (-2 * k / 3)), 5))
            turn = _rotation(rng) / np.asarray(stretch, np.float32) * np.float32(TILE / CELLS / size)
            self.layers.append((tile, turn, rng.random(3).astype(np.float32) * TILE, amp))
            power += amp * amp
            amp *= gain
        self.norm = 1.0 / math.sqrt(power)

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        total = np.zeros(len(pts), np.float32)
        x, y, z = pts.T
        for tile, turn, shift, amp in self.layers:
            total += amp * _read(tile, *(t[0] * x + t[1] * y + t[2] * z + s for t, s in zip(turn, shift)))
        return total * np.float32(self.norm)


def draw(*key) -> np.ndarray:
    """Random numbers in 0 to 1 that depend only on ``key`` (integers or arrays of them).

    The same thermal, bulge and turn of the timetable must get the same numbers in every frame,
    so they come from a hash (the splitmix64 finalizer) and not from a running generator.
    """
    h = np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        for k in key:
            h = (h ^ np.asarray(k).astype(np.int64).astype(np.uint64)) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = h ^ (h >> np.uint64(31))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _turns(key: np.ndarray) -> np.ndarray:
    """One random rotation (n, 3, 3) for each key, from evenly spread unit quaternions."""
    a, b, c = (draw(key, 41 + i) for i in range(3))
    a, b, c = np.sqrt(a), 2 * math.pi * b, 2 * math.pi * c
    rest = np.sqrt(1.0 - a * a)
    x, y, z, w = rest * np.sin(b), rest * np.cos(b), a * np.sin(c), a * np.cos(c)
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    return np.stack(rows, axis=-1).reshape(-1, 3, 3)


# ----------------------------------------------------------------------------------- spheres


@dataclass
class Bulges:
    """Spheres with a memory: where they are, how they are turned and who they are."""

    center: np.ndarray                  # (n, 3)
    radius: np.ndarray                  # (n,)
    up: np.ndarray                      # (n, 3) the direction in which new skin wells up
    turned: np.ndarray                  # (n,) how many times the skin has been renewed so far
    key: np.ndarray                     # (n,) an integer that names the sphere for life
    dry: np.ndarray                     # (n,) 0 while it grows, 1 when it has dried out

    def __len__(self) -> int:
        return len(self.radius)


@dataclass
class Climate:
    """What all thermals of one cloud share."""

    size: tuple                         # width, depth, height at maturity
    seed: int
    lifetime: float
    turret_life: float
    towers: int
    dome: float
    lean: tuple                         # sideways shift per meter of height (x, y)
    wind: tuple                         # unit vector the wind blows toward (x, y)
    shear: float                        # extra wind per kilometer of height, m/s
    turnover: float


def vigor(c: Climate, minutes):
    """Strength of the updraft over the life of the cloud, 0 to 1: it builds, holds and dies."""
    x = np.asarray(minutes) / c.lifetime
    return (0.30 + 0.70 * smoothstep(x, -0.1, 0.55)) * (1.0 - smoothstep(x, 0.62, 0.92))


def footprint(c: Climate, minutes):
    """Width of the base relative to its width at maturity."""
    x = np.asarray(minutes) / c.lifetime
    return (0.55 + 0.45 * smoothstep(x, -0.1, 0.5)) * (1.0 - 0.45 * smoothstep(x, 0.75, 1.0))


def column_key(family: int, number: int) -> int:
    """The key of the head of a thermal: of turret ``number`` (family 1) or shoulder ``number`` (family 2), counted in the
    order of their births from the start of the cloud. The stages of its column below it have the keys that follow."""
    return family * 10_000_000 + (int(number) + 5000) * 64


def thermals(c: Climate, minutes: float) -> Bulges:
    """The columns of all thermals alive at one moment.

    Two families share the base: a few tall turrets, and more numerous low shoulders with shorter
    lives that keep the rim of the cloud closed.
    """
    w, d, h = c.size
    half = 0.46 * np.array([w, d])
    parts = []
    for family, count, life, tall, wide in ((1, c.towers, c.turret_life, 0.95, 1.0),
                                            (2, 4 * c.towers, 0.75 * c.turret_life, 0.32, 0.60)):
        pace = life / count                                 # minutes between two births
        k = np.arange(math.floor((minutes - 1.4 * life) / pace) - 1, math.ceil(minutes / pace) + 2)
        born = (k + 0.7 * (draw(c.seed, family, k, 1) - 0.5)) * pace
        lives = life * (0.8 + 0.5 * draw(c.seed, family, k, 2))
        age = (minutes - born) / lives
        live = (age > 0) & (age < 1)
        k, born, lives, age = k[live], born[live], lives[live], age[live]
        if not len(k):
            continue
        # A two-dimensional low-discrepancy sequence, so that any run of births fills the footprint evenly.
        start = draw(c.seed, family, 3), draw(c.seed, family, 4)
        r2 = (start[0] + k * 0.7548776662) % 1.0
        rad, ang = np.sqrt(r2), 2 * math.pi * ((start[1] + k * 0.5698402910) % 1.0)
        spread = footprint(c, born)
        spacing = math.sqrt(half[0] * half[1] / c.towers)
        power = vigor(c, born)
        if family == 1:
            top = h * tall * (1.0 - c.dome * r2) * (0.68 + 0.32 * draw(c.seed, family, k, 5)) * power
        else:
            top = h * tall * (0.55 + 0.45 * draw(c.seed, family, k, 5)) * (1.0 - 0.35 * r2) * power ** 0.5
            rad = 0.35 + 0.65 * rad                         # shoulders sit toward the rim
        size = wide * spacing * (0.78 + 0.37 * draw(c.seed, family, k, 6)) * spread
        size = np.minimum(size, 0.55 * top + 0.05 * h * power)
        # Late in the life of the cloud some are too feeble to reach the condensation level.
        strong = size > 0.02 * h
        k, lives, age, r2, rad, ang, spread, top, size = (v[strong] for v in (k, lives, age, r2, rad, ang, spread, top, size))
        if not len(k):
            continue
        foot = np.stack([np.cos(ang), np.sin(ang)], 1) * rad[:, None] * (half * spread[:, None] - 0.8 * size[:, None])
        # Turrets start upwind of the middle, because the shear carries their heads downwind.
        if family == 1:
            foot -= np.asarray(c.wind) * (0.12 * w * min(1.0, c.shear))

        peak = 0.62                                         # share of the life spent rising
        x = np.minimum(age / peak, 1.0)
        after = smoothstep(age, peak, 1.0)
        rise = x * (2.0 - x) - 0.16 * after                 # it slows as it mixes, stalls, then sags
        # Mixing widens a thermal as it climbs. Evaporation eats it from the outside at the end.
        girth = (0.55 + 0.45 * x * (2.0 - x)) * (1.0 + 0.10 * after) * (1.0 - smoothstep(age, 0.70, 1.0)) ** 0.6
        dry = smoothstep(age, 0.52, 0.92)
        start_z = -0.75 * size
        head_z = start_z + (top - size - start_z) * rise
        if family == 2:
            # At the rim a young one would show as a thin cap on the base, so it widens as it comes
            # up. Real ones start as a few loose shreds.
            girth = girth * smoothstep(head_z / size, -0.75, 0.25)
            dry = np.maximum(dry, 1.0 - smoothstep(head_z / size, -0.25, 0.45))
        # Distance the wind shear has carried the head past its foot: the time integral of its height.
        climbed = np.where(x < 1, peak * (x ** 2 - x ** 3 / 3), peak * 2 / 3 + (age - peak))
        slide = c.shear / 1000.0 * np.maximum(top - size, 0.0) * climbed * lives * 60.0
        stages = np.maximum(1, np.ceil(top / (0.8 * size))).astype(int)
        for i in range(len(k)):
            n = stages[i]
            q = np.arange(n, -1, -1) / n if family == 1 else np.array([1.0, 0.0])
            number = np.arange(len(q))
            name = np.int64(column_key(family, k[i])) + number
            z = start_z[i] + (head_z[i] - start_z[i]) * q
            swing = (np.stack([draw(c.seed, name, 7), draw(c.seed, name, 8)], 1) - 0.5) * (0.55 * size[i] * (q < 1))[:, None]
            up_z = np.maximum(z, 0.0)[:, None]
            xy = foot[i] + swing + np.asarray(c.lean) * up_z + np.asarray(c.wind) * (slide[i] * q ** 1.5)[:, None]
            radius = size[i] * girth[i] * np.where(q < 1, 0.95 + 0.30 * draw(c.seed, name, 9), 1.0)
            tilt = np.array([c.lean[0] + 0.25 * c.wind[0] * c.shear, c.lean[1] + 0.25 * c.wind[1] * c.shear, 1.0])
            # The cap turns over as it climbs and keeps creeping after it has stalled.
            turned = c.turnover * (0.85 * x[i] * (2.0 - x[i]) + 0.35 * age[i]) * np.where(q < 1, 0.7, 1.0)
            parts.append((np.column_stack([xy, z]), radius, np.tile(tilt / np.linalg.norm(tilt), (len(q), 1)),
                          turned, name, np.full(len(q), dry[i])))
    if not parts:
        return Bulges(*(np.zeros((0, 3)) if i in (0, 2) else np.zeros(0) for i in range(6)))
    return Bulges(*(np.concatenate(columns) for columns in zip(*parts)))


def ride(parents: Bulges, seed: int, slots: int, ratio, reach: float, turns: float, spread: float = 0.0,
         tangent=None) -> tuple[Bulges, np.ndarray]:
    """Bulges carried by the skin of ``parents``, and the local axes of each (n, 3, 3).

    Every parent has ``slots`` places. The bulge in a place travels from the top of the parent
    outward to ``reach`` degrees and is then replaced by a new one, which starts from nothing at the
    top. ``turns`` is the number of replacements for each time the parent's own skin is renewed. ``tangent``
    is a direction along the skin for each parent that turns with it, to count the places from.
    ``ratio`` holds the smallest and largest size against the parent, and ``spread`` (0 to 1) moves them apart.
    """
    n = len(parents)
    owner = np.repeat(np.arange(n), slots)
    slot = np.tile(np.arange(slots), n)
    key = parents.key[owner].astype(np.int64)
    trip = (slot + draw(seed, key, slot, 21)) / slots + turns * parents.turned[owner]
    lap = np.floor(trip).astype(np.int64)
    way = trip - lap                                        # 0 at the top of the parent, 1 at the end of the trip
    around = 2 * math.pi * (slot * 0.6180339887 + 0.6 * draw(seed, key, slot, lap, 22) + lap * 0.381966)
    polar = np.radians(reach) * (way ** 0.72) * (0.85 + 0.3 * draw(seed, key, slot, lap, 23))
    swell = smoothstep(way, 0.0, 0.38) * (1.0 - smoothstep(way, 0.66, 1.0))
    lo, hi = ratio
    if spread:                                       # from lumps less than half as large to heads a sixth larger
        lo, hi = lo * (1.0 - 0.60 * spread), hi * (1.0 + 0.18 * spread)
    # A power law favors small bulges, as real clouds have many more small lumps than large ones.
    share = 1.0 / (1.0 / lo + draw(seed, key, slot, lap, 24) * (1.0 / hi - 1.0 / lo))

    up = parents.up[owner]
    if tangent is None:
        side = np.cross(up, np.where(np.abs(up[:, 2:]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]))
    else:
        # Compass directions will not do for a parent that tips over: as it passes the level, all its bulges would jump.
        side = tangent[owner]
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    front = np.cross(up, side)
    outward = side * np.cos(around)[:, None] + front * np.sin(around)[:, None]
    normal = up * np.cos(polar)[:, None] + outward * np.sin(polar)[:, None]
    along = outward * np.cos(polar)[:, None] - up * np.sin(polar)[:, None]
    axes = np.stack([along, np.cross(normal, along), normal], axis=1)

    big = parents.radius[owner]
    radius = big * share * swell
    depth = 0.72 + 0.20 * draw(seed, key, slot, lap, 25)
    if spread:
        # Small bulges would be buried in their parents. They break the surface when full grown, with their centers still
        # inside, so that they come and go smoothly.
        depth += spread * np.maximum(1.0 - 0.50 * share - depth, 0.0)
    center = parents.center[owner] + normal * (big * depth)[:, None]
    # New skin on a bulge wells up where it points, a little toward the sky.
    rising = normal + 0.45 * up
    rising /= np.linalg.norm(rising, axis=1, keepdims=True)
    name = (draw(seed, key, slot, lap, 26) * (1 << 50)).astype(np.int64)
    keep = radius > 1e-3 * big
    return (Bulges(center[keep], radius[keep], rising[keep], way[keep], name[keep], parents.dry[owner][keep]),
            axes[keep])


def splat(bulges: Bulges, grid: Grid, reach: float) -> tuple[list, list]:
    """The numbers of the ``MIXED`` nearest spheres, and the distances to the first, the second and
    the one that comes after the last of these. Where fewer spheres are within ``reach``, the
    places left over hold the number -1."""
    near = [np.full(grid.shape, reach, np.float32) for _ in range(MIXED + 1)]
    owners = [np.full(grid.shape, -1, np.int32) for _ in range(MIXED)]
    ax, ay, az = grid.axes()
    ox, oy, oz = (float(v) for v in grid.origin)
    nx, ny, nz = grid.shape
    step = 1.0 / grid.voxel

    def slab(x0: int, x1: int) -> None:
        for i, ((x, y, z), r) in enumerate(zip(bulges.center.tolist(), bulges.radius.tolist())):
            lim = r + reach
            i0, i1 = max(x0, math.ceil((x - lim - ox) * step)), min(x1, math.floor((x + lim - ox) * step) + 1)
            if i1 <= i0:
                continue
            j0, j1 = max(0, math.ceil((y - lim - oy) * step)), min(ny, math.floor((y + lim - oy) * step) + 1)
            k0, k1 = max(0, math.ceil((z - lim - oz) * step)), min(nz, math.floor((z + lim - oz) * step) + 1)
            if j1 <= j0 or k1 <= k0:
                continue
            dx, dy, dz = (ax[i0:i1] - x) ** 2, (ay[j0:j1] - y) ** 2, (az[k0:k1] - z) ** 2
            d = np.sqrt((dx[:, None] + dy[None, :])[:, :, None] + dz[None, None, :], dtype=np.float32)
            d -= np.float32(r)
            cut = (slice(i0, i1), slice(j0, j1), slice(k0, k1))
            # Insert the sphere into the sorted list of each voxel, from the far end.
            dist, who = [f[cut] for f in near], [f[cut] for f in owners]
            np.minimum(dist[-1], np.maximum(dist[-2], d), out=dist[-1])
            for rank in range(MIXED - 1, -1, -1):
                ahead = d < dist[rank]
                if not ahead.any():
                    break
                if rank == 0:
                    np.copyto(dist[0], d, where=ahead)
                    np.copyto(who[0], i, where=ahead)
                    break
                passes = d < dist[rank - 1]
                np.copyto(dist[rank], np.maximum(dist[rank - 1], d), where=ahead)
                np.copyto(who[rank], np.where(passes, who[rank - 1], i), where=ahead)

    edges = np.linspace(0, nx, WORKERS + 1).astype(int)
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda e: slab(*e), zip(edges[:-1], edges[1:])))
    return [near[0], near[1], near[-1]], owners


# ------------------------------------------------------------------------------------- cloud


def broken_layer(size, resolution: int, seed: int, *, time: float, wind, remnants: bool) -> tuple[np.ndarray, Grid]:
    """Density of a cloud without updrafts of its own, its base at z = 0: a bank with clear lanes through it or, with
    ``remnants``, the last scraps of one.

    Scraps are left near the old tops only, so that grid begins higher up.
    """
    width, depth, height = size
    voxel = max(size) / resolution
    start = 0.40 if remnants else 0.0
    lo = np.floor(np.array([-0.5 * width, -0.5 * depth, start * height]) / voxel)
    hi = np.ceil(np.array([0.5 * width, 0.5 * depth, height]) / voxel)
    grid = Grid((voxel * lo).astype(np.float32), voxel, tuple(int(n) for n in hi - lo + 1))
    x, y, z = grid.axes()
    pts = _lattice(x, y, z)
    u, v, h = pts[:, 0] / width, pts[:, 1] / depth, pts[:, 2] / height
    edge = 1.0 - smoothstep(4.0 * (u * u + v * v), 0.35, 1.0)
    # The bank drifts as a whole. Seen from it, the faster air higher up pulls the clouds apart, outline and curls alike.
    air = pts.copy()
    air[:, :2] -= (60.0 * time * 0.46 * h[:, None]) * np.asarray(wind, np.float32)
    cell = max(0.19 * width, 24 * voxel)
    plan = air.copy()
    plan[:, 2] = 0.0
    lift = Fbm(seed + 80, cell, 3, time, 73.0, 0.55)(plan)
    cell = max(0.34 * depth, 12 * voxel)
    patches = Fbm(seed + 81, cell, 3, time, 39.0, 0.64, (1.5, 1.0, 0.85))(air)
    if remnants:
        centre = 0.72 + 0.10 * np.tanh(lift)
        fade = 1.0 - smoothstep(np.abs(h - centre), 0.0, 0.17)
        wet = smoothstep(patches + 0.48 * lift, 0.40, 2.45)
    else:
        top = 0.49 + 0.29 * np.tanh(0.9 * lift) + 0.10 * np.tanh(patches)
        fade = smoothstep(h, 0.0, 0.20) * smoothstep(top - h, 0.0, 0.14)
        wet = smoothstep(patches + 0.90 * lift, -0.30, 1.85)
    return trim((edge * fade * wet).reshape(grid.shape), grid)


def living_cloud(size, resolution: int, seed: int, *, time: float, lifetime: float = 45.0, turret_life: float = 14.0,
                 shear: float = 0.5, turnover: float = 1.0, wind=(1.0, 0.0), towers: int = 7, dome: float = 0.6,
                 lean=(0.0, 0.0), lumps: float = 1.0, puffiness: float = 1.0, billow_size: float = 0.16,
                 edge_softness: float = 0.3, wispiness: float = 0.35, base_flatness: float = 0.85,
                 base_water: float = 0.45, unevenness: float = 0.35, scud: float = 0.5,
                 lobe_spread: float = 0.0, cauliflower: bool = False, torn_edges: bool = False,
                 broken_base: bool = False, fold_mist: float = 0.03, fold_limit=None) -> tuple[np.ndarray, Grid]:
    """Density (about 0 to 1) of a cumulus cloud ``time`` minutes into its life, its base at z = 0.

    ``size`` is width, depth and height at maturity, in meters. ``resolution`` counts voxels along
    the longest side. The voxel lattice is the same at every time, so fine detail does not shimmer
    against it. The cloud stays where it is; drifting with the wind is left to the caller, who can
    move the object. The settings are documented in ``geosky.sky.clouds.CloudParams``.
    """
    w, d, h = (float(v) for v in size)
    voxel = max(w, d, h) / resolution
    minutes = float(min(max(time, 0.0), 0.995 * lifetime))
    scale = min(h, 0.6 * math.sqrt(w * d))
    billow = billow_size * scale
    climate = Climate((w, d, h), seed, lifetime, turret_life, towers, dome, tuple(lean), tuple(wind), shear, turnover)

    columns = thermals(climate, minutes)
    heads, head_axes = ride(columns, seed + 1, max(1, round(15 * lumps)), (0.34, 0.62), 118.0, 1.0, lobe_spread)
    # Bulges that have slid down to the base evaporate; cut in half by it they would stick out as horns.
    heads.radius *= smoothstep(heads.center[:, 2], -0.02 * scale, 0.10 * scale)
    tangent = head_axes[:, 1] if cauliflower or torn_edges else None
    knobs, knob_axes = ride(heads, seed + 2, max(1, round(13 * lumps)), (0.24, 0.52), 105.0, 1.6, lobe_spread, tangent)
    knobs.radius *= smoothstep(knobs.center[:, 2], -0.02 * scale, 0.10 * scale)
    everything = Bulges(*(np.concatenate(parts) for parts in zip(*(
        [getattr(b, f) for f in ("center", "radius", "up", "turned", "key", "dry")] for b in (columns, heads, knobs)))))
    axes = np.concatenate([np.tile(np.eye(3), (len(columns), 1, 1)), head_axes, knob_axes])
    # Spheres deep inside a thermal or wholly under the base cannot show.
    gap = np.full(len(everything), np.inf)
    for (cx, cy, cz), r in zip(columns.center, columns.radius):
        gap = np.minimum(gap, np.sqrt(((everything.center - (cx, cy, cz)) ** 2).sum(1)) - r)
    amp = 0.42 * puffiness * billow
    reach = 1.3 * amp + scale * (0.05 + 0.08 * edge_softness) + 3 * voxel
    show = (gap > -1.5 * everything.radius - amp) & (everything.center[:, 2] + everything.radius > -0.1 * scale)
    show[:len(columns)] = True
    show &= everything.radius > 1e-3 * scale
    everything = Bulges(*(getattr(everything, f)[show] for f in ("center", "radius", "up", "turned", "key", "dry")))
    # Noise has a grain along its own axes, so every bulge holds its piece at another angle. Without
    # this the towers come out with flat, upright walls.
    axes = (_turns(everything.key) @ axes[show]).astype(np.float32)

    # The box, snapped to a lattice that never moves.
    big = everything.radius > 2 * voxel
    pad = reach + 2 * voxel
    lo = (everything.center - everything.radius[:, None])[big].min(0) - pad
    hi = (everything.center + everything.radius[:, None])[big].max(0) + pad
    grow = float(footprint(climate, minutes))
    foot = np.array([0.31 * w * grow, 0.31 * d * grow, 0.09 * scale * (1.0 - smoothstep(minutes / lifetime, 0.8, 1.0))])
    lo[:2], hi[:2] = np.minimum(lo[:2], -foot[:2] - pad), np.maximum(hi[:2], foot[:2] + pad)
    lo[2] = -0.10 * scale - 3 * voxel
    snap = 8 * voxel
    lo = np.floor(lo / snap) * snap
    grid = Grid(lo.astype(np.float32), voxel, tuple(int(n) * 8 + 1 for n in np.ceil((hi - lo) / snap)))
    half = Grid(grid.origin, 2 * voxel, tuple((n - 1) // 2 + 1 for n in grid.shape))
    wide = Grid(grid.origin, 8 * voxel, tuple((n - 1) // 8 + 1 for n in grid.shape))

    near, owners = splat(everything, half, reach)
    dry_grid = _dryness(columns, wide, 0.10 * scale)
    supply = _supply(columns, half, seed, scale) if broken_base else None

    late = float(smoothstep(np.float64(minutes / lifetime), 0.62, 1.0))
    skin = _Skin(everything, axes, near, owners, dry_grid, grid, half, wide, foot, seed, minutes, scale, billow, voxel,
                  h, reach, lifetime, tuple(wind), puffiness, edge_softness, wispiness, base_flatness, base_water,
                  unevenness, late, scud, cauliflower, torn_edges, float(vigor(climate, minutes)), supply)

    # Work through the box in bricks and skip those with no cloud near them.
    low = near[0]
    out = np.zeros(grid.shape, np.float32)
    bricks = []
    span = 64                                               # smaller ones leave the threads waiting for each other
    lens_top = foot[2] + 0.04 * scale + reach
    for i in range(0, grid.shape[0], span):
        for j in range(0, grid.shape[1], span):
            for k in range(0, grid.shape[2], span):
                part = low[i // 2:i // 2 + span // 2 + 1, j // 2:j // 2 + span // 2 + 1, k // 2:k // 2 + span // 2 + 1]
                near_base = grid.origin[2] + k * voxel < lens_top
                if part.min() < 0.98 * reach or near_base:
                    bricks.append((i, j, k))

    def fill(corner) -> None:
        cut = tuple(slice(c, min(c + span, n)) for c, n in zip(corner, grid.shape))
        out[cut] = skin.brick(cut)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(fill, bricks))
    share = None
    if cauliflower or torn_edges or broken_base:
        del skin, near, owners, low, part                  # eight arrays of half the size, before the next one of full size
        # Only a little of the mist goes into the folds here. Filled to the brim, they would join the small billows and
        # bridge the gaps between the shreds.
        share, height = np.ones(grid.shape[2], np.float32), grid.axes()[2] / scale
        if cauliflower or torn_edges:
            share -= 0.97 * smoothstep(height, 0.045, 0.16)
            if fold_mist != 0.03:
                share += (fold_mist - 0.03) * smoothstep(height, 0.14, 0.16)
        if broken_base or torn_edges:
            share *= smoothstep(height, 0.04, 0.14)
    fill_pits(out, voxel, (0.35 * billow, 0.17 * billow), share)
    if fold_limit is not None:
        tower, shoulder, depth = fold_limit
        _raise_floor(out, grid, columns, scale, column_key(1, tower), column_key(2, shoulder), depth)
    return trim(np.clip(out, 0.0, 2.0, out=out), grid)


def _raise_floor(density, grid, columns, scale, tower: int, shoulder: int, depth: float) -> None:
    """Fill the fold between two heads, a ``tower`` on the left and a lower ``shoulder`` on the right, until it is ``depth``
    meters deep, in place. The heads are given by their keys and the fold is seen from the front, along +Y.

    Light finds no way out of a fold some hundreds of meters deep, and it shows as a black hole. The filling follows the two
    heads, so it moves with the cloud, and it comes and goes with them.
    """
    left, right = (np.flatnonzero(columns.key == key) for key in (tower, shoulder))
    if not len(left) or not len(right):
        return
    left, right = left[0], right[0]
    # It starts as the tower rises past the shoulder and is gone before the shoulder dries up.
    strength = smoothstep(columns.center[left, 2] / scale, 0.16, 0.31)
    strength *= smoothstep(columns.radius[right] / scale, 0.02, 0.063)
    if strength == 0.0:
        return
    cx, cy, cz = 0.25 * columns.center[left] + 0.75 * columns.center[right]
    voxel = grid.voxel
    x, y, z = grid.axes()
    # with room for the two walls and for averaging over them
    across = slice(*np.searchsorted(x, (cx - 0.24 * scale, cx + 0.24 * scale)))
    up = slice(*np.searchsorted(z, (cz - 0.25 * scale, cz + 0.25 * scale)))
    part = density[across, :, up]
    span = max(1, round(0.08 * scale / voxel))
    drop = max(1, round(0.04 * scale / voxel))
    if len(part) <= 2 * span or part.shape[2] <= 2 * drop:
        return

    # How far one sees in. Adding up the light that is left, and not looking for the first voxel with cloud in it, lets
    # the depth change smoothly as a thin shred crosses the opening. Mist does not count, and cloud hides what is
    # behind it within a two-hundredth of the cloud's size.
    water = np.maximum(part - 0.10, 0.0)
    np.cumsum(water, axis=1, out=water)
    water *= voxel / (0.005 * scale)
    backed = smoothstep(water[:, -1, :], 5.0, 12.0)
    front = y[0] + voxel * (np.exp(-water).sum(axis=1) + 0.5)
    # The mouth of the fold lies between the high wall on the left and the shoulder on the right, small bulges averaged
    # out. Where one sees through between them there is no floor to raise.
    wall = _blur(front, 0.016 * scale / voxel)
    middle = np.s_[span:-span, drop:-drop]
    high = np.s_[:-2 * span, 2 * drop:]
    low = np.s_[2 * span:, :-2 * drop]
    lip = 0.5 * (wall[high] + wall[low])
    excess = front[middle] - lip - depth
    backed = backed[middle] * backed[high] * backed[low]
    u = (x[across][span:-span] - cx) / (0.097 * scale)
    v = (z[up][drop:-drop] - cz) / (0.153 * scale)
    inside = 1.0 - smoothstep(u[:, None] ** 2 + v[None, :] ** 2, 0.32, 1.0)
    along = (front[middle] - cy) / scale
    inside *= smoothstep(along, -0.27, -0.18) * (1.0 - smoothstep(along, 0.10, 0.18))

    # The floor moves by what is too deep and no more, and by less toward the sides, so that no lid forms over the mouth.
    lift = strength * inside * backed * np.maximum(excess, 0.0) * smoothstep(excess, 0.0, 0.015 * scale)
    i, k = np.nonzero(lift > 0.0)
    if not len(i):
        return
    rise = lift[i, k, None]
    i += span
    k += drop
    below = y[None, :] - front[i, k, None]
    skin = max(2.0 * voxel, 0.007 * scale)
    fill = 0.76 * smoothstep(below + rise, -skin, skin) * smoothstep(rise, 0.0, 2.0 * skin)
    fill *= 1.0 - smoothstep(water[i, :, k], 3.0, 6.0)
    part[i, :, k] = np.maximum(part[i, :, k], fill)


def fill_pits(density: np.ndarray, voxel: float, radii, share=None) -> None:
    """Fill holes and slits about as wide as one of the ``radii`` (meters) with thin cloud, in place.
    ``share`` says for each level how much of it to add, 0 to 1.

    The skin noise can dig a pit, and three bulges can leave one between them. Hardly any light finds
    its way in and out, so they show as dark specks on a sunlit cloud. In a real cumulus such a gap is
    full of mist from the cloud around it. A gap is known by its surroundings: averaged over the
    radius they are half cloud at an open surface, three quarters in a right-angled crease, and
    nearly all cloud in a pit. A slit finer than the radius hides in the average, hence more than
    one. The average changes smoothly in time, so nothing pops.
    """
    step = 4                                                # the average needs no fine lattice
    fields = _thin_out(np.minimum(density * 5.0, 1.0), step), _thin_out(density, step)
    mist = np.zeros_like(fields[0])
    for radius in radii:
        cloud, water = (_blur(f, radius / (step * voxel)) for f in fields)
        np.maximum(mist, smoothstep(cloud, 0.70, 0.84) * water / np.maximum(cloud, 1e-3), out=mist)
    if share is not None:
        mist *= share[::step]

    def slab(i: int) -> None:
        part = density[i * step:(i + 1) * step + (i == len(mist) - 2)]
        if mist[i:i + 2].max() > 0.0:
            fine = _enlarge(_enlarge(mist[i:i + 2], [2 * n - 1 for n in (2, *mist.shape[1:])]), (len(part), *part.shape[1:]))
            np.maximum(part, fine, out=part)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(slab, range(len(mist) - 1)))


def _thin_out(field: np.ndarray, step: int) -> np.ndarray:
    """Averages of ``field`` around every ``step``-th point along each axis; its sides must be a
    multiple of the step, plus one."""
    weights = np.concatenate([np.arange(1, step), np.arange(step, 0, -1)]).astype(np.float32) / step ** 2
    for axis in range(3):
        field = np.moveaxis(field, axis, 0)
        out = np.zeros(((len(field) - 1) // step + 1, *field.shape[1:]), np.float32)
        for shift, weight in zip(range(1 - step, step), weights):
            at = np.arange(len(out)) * step + shift
            inside = (at >= 0) & (at < len(field))
            out[inside] += weight * field[at[inside]]
        field = np.moveaxis(out, 0, axis)
    return field


def _blur(field: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur with a width of ``sigma`` voxels. There is nothing beyond the edges."""
    n = max(1, math.ceil(2.5 * sigma))
    weights = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    weights = (weights / weights.sum()).astype(np.float32)
    for axis in range(field.ndim):
        field = np.moveaxis(field, axis, 0)
        out = np.zeros_like(field)
        for shift, weight in zip(range(-n, n + 1), weights):
            if abs(shift) < len(field):
                out[max(0, -shift):len(field) - max(0, shift)] += weight * field[max(0, shift):len(field) + min(0, shift)]
        field = np.moveaxis(out, 0, axis)
    return field


def _dryness(columns: Bulges, grid: Grid, blur: float) -> np.ndarray:
    """How dried out the nearest thermals are, blended smoothly between them (0 to 1)."""
    x, y, z = grid.axes()
    total = np.full(grid.shape, 1e-6, np.float32)
    dried = np.full(grid.shape, 1e-6 * 0.5, np.float32)
    for (cx, cy, cz), r, dry in zip(columns.center, columns.radius, columns.dry):
        d = np.sqrt(((x - cx) ** 2)[:, None, None] + ((y - cy) ** 2)[None, :, None] + ((z - cz) ** 2)[None, None, :]) - r
        weight = np.exp(-np.maximum(d, -2 * blur) / blur).astype(np.float32) * np.float32(min(1.0, r / blur))
        total += weight
        dried += weight * np.float32(dry)
    return dried / total


def _supply(columns: Bulges, grid: Grid, seed: int, scale: float) -> np.ndarray:
    """How much moist air comes up through the base at each place, 0 to 1. Every thermal has a strength of its own for life."""
    x, y, _ = grid.axes()
    wet = np.zeros(grid.shape[:2], np.float32)
    # The stages of one column have keys that differ in the last six bits only.
    strength = (0.60 + 0.40 * draw(seed, columns.key // 64, 91)) * (1.0 - 0.80 * columns.dry)
    for (cx, cy, cz), r, feed in zip(columns.center, columns.radius, strength):
        # It begins as the column comes up through the base, and ends with the column's width.
        reach = r + 0.03 * scale
        amount = feed * smoothstep((r + cz) / scale, 0.0, 0.08) * smoothstep(r / scale, 0.0, 0.08)
        if abs(cz) < reach and amount > 0.0:
            d2 = ((x - cx)[:, None] ** 2 + (y - cy)[None, :] ** 2 + cz ** 2) / reach ** 2
            np.maximum(wet, amount * (1.0 - smoothstep(d2, 0.16, 1.0)), out=wet)
    return wet


class _Skin:
    """Works out the density brick by brick. Holds everything a brick needs, so that threads can share it.

    Whatever is smooth over a few voxels is worked out on every second voxel and enlarged, which
    takes an eighth of the time.
    """

    def __init__(self, bulges, axes, near, owners, dry, grid, half, wide, foot, seed, minutes, scale, billow, voxel, height,
                 reach, lifetime, wind, puffiness, edge_softness, wispiness, base_flatness, base_water, unevenness, late, scud,
                 cauliflower, torn_edges, growth, supply):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.center = bulges.center.astype(np.float32)
        self.radius = bulges.radius.astype(np.float32)
        self.shift = np.stack([draw(bulges.key, 31 + i) for i in range(3)], 1).astype(np.float32) * TILE
        jobs = [lambda: moving_perlin(seed + 40, round(minutes / 16.0, 5)),
                lambda: Fbm(seed + 60, 0.50 * scale, 3, minutes, 24.0),
                lambda: Fbm(seed + 61, 0.45 * scale, 2, minutes, 30.0),
                lambda: Fbm(seed + 62, 0.50 * scale, 2, minutes, 90.0),
                lambda: Fbm(seed + 64, 0.45 * scale, 2, minutes, 60.0),
                lambda: Fbm(seed + 65, 0.17 * scale, 4, minutes, 16.0, 0.6),
                lambda: Fbm(seed + 66, 0.20 * scale, 5, minutes, 14.0, 0.62, (1.7, 1.7, 0.8))]
        period = 30.0 if cauliflower else 18.0
        jobs += [lambda m=m: moving_worley(seed + 50 + m, round(minutes / (period * 2 ** (-2 * m / 3)), 5)) for m in range(5)]
        # One octave each, so that they can be made side by side.
        with ThreadPoolExecutor(WORKERS) as pool:
            fibers = pool.submit(Fbm, seed + 63, 0.24 * scale, 5, minutes, 14.0, 0.65, (1.6, 1.6, 0.8))
            self.shape_noise, self.patches, self.water, self.roll, self.outline, self.mottle, self.shreds, *self.lumps = pool.map(lambda job: job(), jobs)
            self.fibers = fibers.result()
        if cauliflower:
            # These billows are counted in meters from the tip of their bulge, so they keep their size while it grows.
            self.up = bulges.up.astype(np.float32)
            self.tip = self.center + self.up * self.radius[:, None]
            self.pitch = max(0.13 * scale, 48.0 * voxel)
        if torn_edges:
            self.curl = Fbm(seed + 71, 0.16 * scale, 2, minutes, 27.0, 0.55)
            self.tufts = Fbm(seed + 72, max(0.06 * scale, 15 * voxel), 3, minutes, 17.0, 0.68, (1.18, 1.0, 0.95))
            self.trails = Fbm(seed + 73, max(0.033 * scale, 10 * voxel), 2, minutes, 13.0, 0.58, (1.25, 1.0, 0.9))
            self.gaps = Fbm(seed + 74, max(0.046 * scale, 10 * voxel), 2, minutes, 19.0, 0.58)

    def brick(self, cut) -> np.ndarray:
        """Density in one box of the grid, given as three slices that start at even indices."""
        scale, billow, reach = self.scale, self.billow, self.reach
        coarse = tuple(slice(c.start // 2, c.stop // 2 + 1) for c in cut)
        size = tuple(c.stop - c.start for c in cut)
        first, second, last = (f[coarse] for f in self.near)
        shape = first.shape
        x, y, z = (axis[c] for axis, c in zip(self.half.axes(), coarse))
        pts = _lattice(x, y, z)
        flat = _lattice(x, y, z[:1] * 0)

        # A lens at the condensation level ties the feet of the thermals into one flat base.
        # Its outline is uneven, so that it never shows as a plate between them.
        base = min(self.height, 0.6 * scale)
        k_base = (0.05 + 0.45 * (1.0 - self.base_flatness)) * base
        k_lens = np.float32(0.10 * scale)
        foot = np.maximum(self.foot, 1.0)
        lens = ellipsoid_distance(pts, (0.0, 0.0, 0.03 * scale), foot).reshape(shape)
        around = np.hypot(x[:, None, None] / foot[0], y[None, :, None] / foot[1])       # 1 at the edge of the lens
        rim = smoothstep(around, 0.5, 1.0)
        lens += np.float32(0.07 * scale) * rim * np.tanh(self.outline(flat)).reshape(*shape[:2], 1)
        mottle = np.clip(self.mottle(flat), -2.0, 2.0).reshape(*shape[:2], 1)
        lens += np.float32(0.035 * self.scud * scale) * rim * mottle
        either = np.minimum(first, lens)
        if either.min() > 0.98 * reach:
            return np.zeros(size, np.float32)
        floor = base * (0.04 + 0.05 * (1.2 - self.base_flatness) * self.roll(flat).reshape(*shape[:2], 1)) - z
        floor = floor + np.float32(0.018 * self.scud * scale) * mottle
        if self.supply is not None:
            # The cloud between the columns ends before the rim, and there every column has a base to itself.
            lens += np.float32(0.04 * scale) * rim
            floor = 0.55 * (floor + z) - z
            # A little of it stays under the wet middle. Farther out it dries up from below and between the columns.
            edge = smoothstep(around, 0.12, 0.92)
            feed = self.supply[coarse[:2]][..., None]
            gap = 1.0 - smoothstep(feed + 0.16 * mottle, 0.04, 0.78)
            lens += scale * (0.026 + 0.10 * edge + 0.073 * gap)
            k_lens = np.float32(0.027 * scale)
            floor += scale * (0.014 * mottle + 0.072 * gap * (0.4 + 0.6 * edge))
        if floor.min() > k_base + 0.1 * scale:
            return np.zeros(size, np.float32)
        rel_h = np.clip(z / self.height, 0.0, 1.0)
        rising = pts - np.array([0.0, 0.0, 0.5 * self.minutes * 60.0], np.float32)      # the inside streams upward
        water = self.base_water + (1.0 - self.base_water) * smoothstep(rel_h, 0.0, 0.6)
        water = water * np.exp(self.unevenness * self.water(rising).reshape(shape))
        body = np.maximum(_smooth_min(first, lens, k_lens), floor)
        if body.max() < -(reach + k_base):
            return _enlarge(water, size)

        # Drying skin: old thermals, patches, the low flanks and the downwind side.
        old = _clamped(self.dry, (pts - self.wide.origin) / np.float32(self.wide.voxel)).reshape(shape)
        along = (x[:, None, None] * self.wind[0] + y[None, :, None] * self.wind[1]) / scale
        dry = self.patches(pts - np.float32((0, 0, 0.25 * 60 * self.minutes))).reshape(shape)
        dry = dry + 0.8 * (0.45 - rel_h) + 0.35 * np.clip(along, -1, 1) + 2.6 * (old - 0.30) + 2.0 * self.late
        dry += 1.2 * (1.0 - smoothstep(rel_h, 0.05, 0.22)) * (smoothstep(lens / scale, -0.10, 0.04) - 0.35)
        dry = smoothstep(dry, 1.0 - 2.0 * self.wispiness, 2.9 - 2.0 * self.wispiness)
        # The middle of the base is where new cloud condenses. Torn, it would show dark holes.
        dry *= 1.0 - (1.0 - smoothstep(z / scale, 0.10, 0.30)) * (1.0 - smoothstep(around, 0.8 - 0.3 * self.scud, 1.2 - 0.3 * self.scud))

        if self.cauliflower or self.torn_edges:
            # One updraft can have a fresh cap and a skirt that is drying out.
            above = z / (scale * (0.32 + 0.68 * self.growth))
            rising = smoothstep(above, 0.05, 0.20) * (1.0 - smoothstep(old, 0.12, 0.65))
            lee = smoothstep(along, -0.04, 0.55)
            rising *= 1.0 - 0.65 * lee
        if self.torn_edges:
            skirt = smoothstep(around, 0.64, 1.06) * (1.0 - smoothstep(above, 0.06, 0.24))
            stale = smoothstep(old, 0.08, 0.75) * smoothstep(z / scale, 0.01, 0.14)
            loss = 1.0 - (1.0 - stale) * (1.0 - lee * (1.0 - 0.55 * rising)) * (1.0 - skirt)
            loss *= 1.0 - (1.0 - smoothstep(around, 0.48, 0.84)) * (1.0 - smoothstep(z / scale, 0.04, 0.15))
            # Most of the drying is left to the tufts, which keep their water longer.
            dry *= 1.0 - 0.25 * loss
        if self.cauliflower:
            dry *= 1.0 - 0.95 * rising
        calm = (0.4 + 0.6 * smoothstep(rel_h, 0.0, 0.12)) * (1.0 - 0.6 * dry)
        veil_reach = scale * (0.03 + 0.07 * self.edge_softness)
        wide = 1.3 * self.voxel + scale * (0.010 * self.edge_softness + dry * (0.04 + 0.16 * self.edge_softness))
        if self.cauliflower:
            calm = smoothstep(above, 0.05, 0.16) * (0.38 + 0.62 * rising) * (1.0 - 0.6 * dry)
            wide += rising * (1.05 * self.voxel - wide)
        dist = _smooth_min(first, second, np.float32(0.10 * billow))
        owners = [o[coarse] for o in self.owners]
        spots = np.unravel_index(np.arange(first.size), shape)
        dist = dist + self._billows(owners, spots, pts, dist.ravel(), last.ravel(), calm.ravel(), wide.ravel(),
                                    veil_reach, fine=False).reshape(shape)

        # From here on every voxel counts.
        either, dist, last, lens, floor, dry, calm, wide, water = (
            _enlarge(np.broadcast_to(f, shape), size) for f in (either, dist, last, lens, floor, dry, calm, wide, water))
        # The feet of the thermals and the lens are cut off by the flat base, with a rounded rim.
        x, y, z = (axis[c] for axis, c in zip(self.grid.axes(), cut))
        most = 0.84 * self.puffiness * min(11.0 * self.voxel, 1.7 * billow)     # what the fine billows can add up to
        if self.cauliflower:
            spots = np.nonzero((np.abs(dist) < 8.0 * self.voxel) & (calm > 0.0))
        else:
            spots = np.nonzero((dist < 0.8 * most + veil_reach) & (dist > -(0.9 * most + 1.7 * wide)))
        pts = np.stack([x[spots[0]], y[spots[1]], z[spots[2]]], axis=1)
        dist[spots] += self._billows(owners, tuple((i + 1) // 2 for i in spots), pts, dist[spots], last[spots],
                                     calm[spots], wide[spots], veil_reach, fine=True)
        dist = _smooth_min(dist, lens, k_lens)
        t = np.clip(0.5 + 0.5 * (floor - dist) / k_base, 0.0, 1.0)
        dist = dist + (floor - dist) * t + k_base * t * (1.0 - t)
        # Condensation sets in over some meters of height, so the underside has a soft skin.
        wide = wide + np.float32(0.025 * self.scud * scale) * t

        # A hard edge on the growing parts, a wide torn one on the drying parts, and shreds around those.
        fibers = np.zeros(size, np.float32)
        torn = np.nonzero((dry > 0.005) & (dist < veil_reach) & (dist > -2.5 * wide))
        if len(torn[0]):
            pts = np.stack([x[torn[0]], y[torn[1]], z[torn[2]]], axis=1)
            # Shreds sink slowly with the cool air around the cloud.
            fibers[torn] = self.fibers(pts + np.float32((0, 0, 0.15 * 60 * self.minutes)))
        # Shreds end before the distance up to which they are worked out; cut off there, a far one
        # would show as a hard speck that comes out of nowhere.
        shred = 0.025 + 0.06 * fibers
        shred = np.where(shred < 0.0, shred * (1.0 - smoothstep(dist / veil_reach, 0.45, 0.95)), shred)
        solid = smoothstep(-(dist + dry * scale * shred) / wide, 0.0, 1.0)
        veil = np.clip(1.0 - np.abs(dist) / veil_reach, 0.0, 1.0) * dry * np.clip(fibers - 0.1, 0.0, 1.5) * 0.12
        value = np.maximum(solid * (1.0 - 0.55 * dry), veil)
        if self.supply is not None:
            # The droplets have hardly begun to form at the base. Seen along it, even a few percent of the full density hide the sky.
            thickness = self.scale * (0.055 + 0.036 * self.growth) * (0.78 + 0.36 * _enlarge(np.broadcast_to(rim, shape), size))
            value *= smoothstep(-floor / thickness, 0.0, 1.0) ** 2
        if self.scud > 0.0:
            value = np.maximum(value, self._scud(x, y, z, floor))
        if self.torn_edges:
            self._tear(value, _enlarge(loss, size), dist, x, y, z)
        if self.supply is not None:
            # The same goes for the thin film left in the gaps.
            thin = _enlarge(1.0 - (1.0 - gap) * (1.0 - 0.48 * edge), (*size[:2], 1))
            value *= 1.0 - thin * (1.0 - smoothstep(z / scale, 0.025, 0.17))
        # Noise can now and then push the skin past the distance that was worked out; fade it out there.
        return value * water * (1.0 - smoothstep(either, 0.70 * reach, 0.96 * reach))

    def _tear(self, value, loss, dist, x, y, z) -> None:
        """Break the edge of the cloud into tufts where ``loss`` (0 to 1) says that dry air is getting in, in place."""
        width = 0.066 * self.scale
        skin = np.nonzero((loss > 0.0) & (dist > -1.35 * width) & (dist < 1.50 * width))
        if not len(skin[0]):
            return
        # The pattern moves with the air around the cloud, which the wind carries on and which sinks. Wide curls bend it.
        u, v, w = x[skin[0]], y[skin[1]], z[skin[2]]
        a, b = self.wind
        seconds = 60.0 * self.minutes
        air = np.stack([a * u + b * v - 0.55 * seconds, a * v - b * u, w + 0.32 * seconds], axis=1)
        curl = self.curl(air)
        air[:, 1] += 0.32 * width * curl
        air[:, 2] += 0.24 * width * curl
        wet = self.tufts(air) + 0.35 * curl
        d = dist[skin] / width
        amount = loss[skin] * smoothstep(d, -0.48 - 0.87 * self.growth, -0.05)
        # Dry air cuts channels into the cloud. What is wet between them is dense at the cloud and runs out to a trace of mist.
        cut = amount * (1.0 - smoothstep(wet - d, 0.65, 2.0))
        core = value[skin] * (1.0 - smoothstep(cut, 0.12, 0.95)) ** 2
        pocket = smoothstep(wet - 0.42 * d, -0.15, 1.65)
        fringe = amount * (1.0 - smoothstep(d, 0.44, 1.0)) * (0.03 * pocket ** 1.5 + 0.12 * pocket ** 5)
        # farther out the last thin trails
        outside = d > 0.12
        far = d[outside]
        trails = smoothstep(self.trails(air[outside]) + 0.30 * curl[outside], 0.58, 1.94)
        trails *= smoothstep(far, 0.12, 0.60) * (1.0 - smoothstep(far, 0.88, 1.50))
        fringe[outside] += 0.022 * amount[outside] * trails ** 2
        # clear air between the tufts
        wet = smoothstep(self.gaps(air), -0.65, 0.78)
        fringe *= 1.0 - smoothstep(d, -0.14, 0.32) * (1.0 - wet)
        value[skin] = np.maximum(core, fringe)

    def _scud(self, x, y, z, below) -> np.ndarray:
        """Thin shreds that hang from the base in a few places or drift just under it, where moist air
        condenses early. ``below`` is the distance under the base."""
        scale, deepest = self.scale, 0.085 * self.scale
        out = np.zeros(below.shape, np.float32)
        foot = np.maximum(self.foot, 1.0)
        around = np.hypot(x[:, None] / foot[0], y[None, :] / foot[1])
        spots = np.nonzero((below > -0.02 * scale) & (below < deepest) & (around < 1.3)[:, :, None])
        if not len(spots[0]):
            return out
        pts = np.stack([x[spots[0]], y[spots[1]], z[spots[2]]], axis=1)
        under = below[spots]
        # Where they gather: a slow noise over the ground plan, and more of them toward the rim.
        place = self.outline(pts * np.float32((1.0, 1.0, 0.0)) + np.float32((3.1 * scale, 0.0, 0.0)))
        around = around[spots[0], spots[1]]
        lift = 0.9 * place + 1.3 * np.exp(-np.maximum(under, 0.0) / (0.03 * scale)) + 0.5 * smoothstep(around, 0.5, 1.0)
        shred = smoothstep(self.shreds(pts) + lift, 1.5, 3.0)
        fade = (1.0 - smoothstep(under / deepest, 0.5, 1.0)) * (1.0 - smoothstep(around, 1.0, 1.3))
        out[spots] = 0.24 * self.scud * shred * fade * float(1.0 - smoothstep(self.minutes / self.lifetime, 0.85, 1.0))
        return out

    def _cascade(self, who, offset, weights, pts, calm, fine: bool) -> np.ndarray:
        """Billows that ride on billows, out from the skin in meters. Each size is half as wide as the one before and 63
        percent as high, so the small ones have the steeper sides."""
        total = np.zeros(len(pts), np.float32)
        bands = range(3, 5) if fine else range(3)
        unit = np.float32(TILE / CELLS)
        for owner, delta, weight in zip(who, offset, weights):
            rows = np.flatnonzero(weight > 1e-4)
            if not len(rows):
                continue
            w = owner[rows]
            # Read where the point lies on its bulge, which rises and turns. Which sizes are added does not depend on the
            # time, so nothing pops when a turret shrinks.
            frame, tip = self.axes[w], self.tip[w]
            local = np.einsum("nij,nj->ni", frame, pts[rows] - tip)
            up = np.einsum("ij,ij->i", delta[rows], self.up[w]) / self.radius[w]
            gain = weight[rows] * calm[rows] * (0.50 + 0.50 * smoothstep(up, -0.10, 0.85))
            for k in bands:
                cell = self.pitch * 2.0 ** -k
                q = local * np.float32(unit / cell) + self.shift[w]
                noise = _read(self.lumps[k], q[:, 0], q[:, 1], q[:, 2])
                # Round heads with steep clefts between them, none of them bottomless. A bulge too small for them has lower ones.
                relief = (_smooth_min(noise, np.float32(0.70), np.float32(0.22)) - 0.30) / 0.18
                amplitude = 0.0165 * self.scale * 2.0 ** (-2 * k / 3)
                fit = np.minimum(self.radius[w] / (0.85 * cell), 1.0)
                total[rows] += gain * fit * amplitude * relief
        return total

    def _billows(self, owners, spots, pts, dist, last, calm, wide, veil_reach, fine: bool) -> np.ndarray:
        """How far the skin is pushed in (above 0) or out at ``pts``, by the noise that the bulges there
        carry with them. ``spots`` indexes ``owners``. The billows are split by size into two passes,
        ``fine`` ones that need every voxel and those that do not.

        The noise lives in the frame of its bulge. Where several bulges are about as near, their
        noise is mixed, so there is no step where one takes over from another. Where even the
        first one left out, at the distance ``last``, is as near, the billows fade out.
        """
        total = np.zeros(len(pts), np.float32)
        if self.cauliflower:
            limit = 8.0 * self.voxel if fine else self.reach
            near = np.flatnonzero((np.abs(dist) < limit) & (calm > 0.0))
        else:
            near = np.flatnonzero(dist < 1.4 * self.puffiness * self.billow + veil_reach)
        if not len(near):
            return total
        spots, pts, dist, calm, soft = tuple(i[near] for i in spots), pts[near], dist[near], calm[near], 1.7 * wide[near]
        who = [owner[spots] for owner in owners]
        offset = [pts - self.center[w] for w in who]
        gaps = np.stack([np.where(w < 0, np.float32(1e9), np.sqrt((o * o).sum(1)) - self.radius[w]) for o, w in zip(offset, who)])
        nearest = gaps.min(axis=0)
        reach = np.float32(0.25 * self.billow)
        room = np.clip(last[near] - nearest, 0.0, reach)
        weights = np.clip(1.0 - (gaps - nearest) / (room + 1e-3), 0.0, 1.0)
        weights /= weights.sum(axis=0)
        # A mix of unrelated noises is flatter than each of them; most of that is made up for here.
        weights *= smoothstep(room / reach, 0.0, 0.5) * (weights * weights).sum(axis=0) ** -0.35
        if self.cauliflower:
            strength = calm * (1.0 - smoothstep(np.abs(dist) / limit, 0.55, 1.0))
            total[near] = self._cascade(who, offset, weights, pts, strength, fine)
            return total
        unit = np.float32(TILE / CELLS)
        mixed = np.zeros(len(near), np.float32)
        for w, o, weight in zip(who, offset, weights):
            some = np.flatnonzero(weight > 1e-3)
            if not len(some):
                continue
            w, o, now, height = w[some], o[some], dist[some], 0.42 * self.puffiness * calm[some]
            size, frame, shift = self.radius[w], self.axes[w], self.shift[w]
            # Position in the frame of the bulge, in units of its radius.
            local = np.stack([(frame[:, a, 0] * o[:, 0] + frame[:, a, 1] * o[:, 1] + frame[:, a, 2] * o[:, 2]) / size
                              for a in range(3)], axis=1)
            push = np.zeros(len(some), np.float32)
            if not fine:
                q = local * (unit / 1.1) + shift
                bend = np.clip(_read(self.shape_noise, q[:, 0], q[:, 1], q[:, 2]), -2.0, 2.0)
                push += 0.17 * np.minimum(size, 1.4 * self.billow) * bend
            rel_cell = 0.85 * self.billow_ratio
            for tile in self.lumps:
                real = rel_cell * size
                small = 1.0 - smoothstep(real / self.voxel, 7.0, 11.0)
                fade = small * smoothstep(real / self.voxel, 2.0, 3.6) if fine else 1.0 - small
                fade *= 1.0 - smoothstep(real / self.billow, 1.0, 1.7)
                # Voxels that this octave and the ones after it cannot bring near the skin are left out.
                left = 0.84 * self.puffiness * np.minimum(real, 1.4 * self.billow)
                at = now + push
                live = np.flatnonzero((fade > 1e-3) & (at < 0.8 * left + veil_reach) & (at > -(0.9 * left + soft[some])))
                if len(live):
                    q = local[live] * (unit / np.float32(rel_cell)) + shift[live]
                    noise = _read(tile, q[:, 0], q[:, 1], q[:, 2])
                    # Round heads with creases between them, but no pits: the noise levels off where
                    # it is far from every feature point.
                    noise = _smooth_min(noise, np.float32(0.62), np.float32(0.3))
                    push[live] += (height * real * fade)[live] * (1.9 * noise - 0.70)
                rel_cell *= 0.5
            mixed[some] += weight[some] * push
        total[near] = mixed
        return total

    @property
    def billow_ratio(self) -> float:
        """Billows relative to the bulge they sit on; 1 at the usual billow size."""
        return self.billow / (0.16 * self.scale)


def _smooth_min(a: np.ndarray, b: np.ndarray, k) -> np.ndarray:
    """The smaller of two distances, with the crease between them rounded over ``k`` meters."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - 0.25 * k * h * h


def _lattice(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The points (N, 3) of a box, given its coordinates along each axis."""
    shape = (len(x), len(y), len(z))
    return np.stack([np.broadcast_to(x[:, None, None], shape), np.broadcast_to(y[None, :, None], shape),
                     np.broadcast_to(z[None, None, :], shape)], axis=-1).reshape(-1, 3).astype(np.float32)


def _enlarge(field: np.ndarray, size) -> np.ndarray:
    """Linear enlargement by two along each axis, cut to ``size``. The first points coincide."""
    for axis, n in enumerate(size):
        field = np.moveaxis(field, axis, 0)
        out = np.empty((2 * len(field) - 1, *field.shape[1:]), np.float32)
        out[::2] = field
        out[1::2] = 0.5 * (field[:-1] + field[1:])
        field = np.moveaxis(out[:n], 0, axis)
    return field


def _clamped(field: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Read ``field`` at fractional index positions that stay inside it (no wrapping at the far edge)."""
    top = np.array(field.shape, np.float32) - 1.001
    at = np.clip(at, 0.0, top)
    return _read(field, at[:, 0], at[:, 1], at[:, 2])
