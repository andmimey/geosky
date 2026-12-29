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
   the bulge. Detail therefore moves with the skin it belongs to and never slides over it. The
   noise itself also changes slowly: feature points of the Worley noise circle inside their
   cells, and the gradients of the Perlin noise rotate (Perlin and Neyret, "Flow noise",
   SIGGRAPH technical sketches 2001). Smaller octaves change faster.
4. Wind that grows with height leans the thermals over as they climb. New ones start on the upwind
   side, so the cloud grows there and frays downwind. Shearing the cloud's top downwind and moving
   its noise upward over time is also how real-time cloud renderers animate a still cloud
   (Schneider, "Real-time volumetric cloudscapes", GPU Pro 7, 2016).

Times are in minutes, lengths in meters, wind speeds in meters per second.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .density import Grid, _rotation, ellipsoid_distance, trim

WORKERS = 8
TILE, CELLS = 72, 8                     # voxels and noise cells along one side of a noise tile


def smoothstep(x, lo: float, hi: float):
    t = np.clip((x - lo) * (1.0 / (hi - lo)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ------------------------------------------------------------------------------------- noise


def _read(field: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Trilinear reading of ``field`` at fractional index positions, wrapping around at the edges."""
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
        # Distance the wind shear has carried the head past its foot: the time integral of its height.
        climbed = np.where(x < 1, peak * (x ** 2 - x ** 3 / 3), peak * 2 / 3 + (age - peak))
        slide = c.shear / 1000.0 * np.maximum(top - size, 0.0) * climbed * lives * 60.0
        stages = np.maximum(1, np.ceil(top / (0.8 * size))).astype(int)
        for i in range(len(k)):
            n = stages[i]
            q = np.arange(n, -1, -1) / n if family == 1 else np.array([1.0, 0.0])
            number = np.arange(len(q))
            name = np.int64(family * 10_000_000 + (int(k[i]) + 5000) * 64) + number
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


def ride(parents: Bulges, seed: int, slots: int, ratio, reach: float, turns: float) -> tuple[Bulges, np.ndarray]:
    """Bulges carried by the skin of ``parents``, and the local axes of each (n, 3, 3).

    Every parent has ``slots`` places. The bulge in a place travels from the top of the parent
    outward to ``reach`` degrees and is then replaced by a new one, which starts from nothing at the
    top. ``turns`` is the number of replacements for each time the parent's own skin is renewed.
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
    # A power law favors small bulges, as real clouds have many more small lumps than large ones.
    share = 1.0 / (1.0 / lo + draw(seed, key, slot, lap, 24) * (1.0 / hi - 1.0 / lo))

    up = parents.up[owner]
    side = np.cross(up, np.where(np.abs(up[:, 2:]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    front = np.cross(up, side)
    outward = side * np.cos(around)[:, None] + front * np.sin(around)[:, None]
    normal = up * np.cos(polar)[:, None] + outward * np.sin(polar)[:, None]
    along = outward * np.cos(polar)[:, None] - up * np.sin(polar)[:, None]
    axes = np.stack([along, np.cross(normal, along), normal], axis=1)

    big = parents.radius[owner]
    radius = big * share * swell
    depth = 0.80 + 0.18 * draw(seed, key, slot, lap, 25)
    center = parents.center[owner] + normal * (big * depth)[:, None]
    # New skin on a bulge wells up where it points, a little toward the sky.
    rising = normal + 0.45 * up
    rising /= np.linalg.norm(rising, axis=1, keepdims=True)
    name = (draw(seed, key, slot, lap, 26) * (1 << 50)).astype(np.int64)
    keep = radius > 1e-3 * big
    return (Bulges(center[keep], radius[keep], rising[keep], way[keep], name[keep], parents.dry[owner][keep]),
            axes[keep])


def splat(bulges: Bulges, grid: Grid, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance to the nearest sphere, to the second nearest, and the number of the nearest one."""
    first = np.full(grid.shape, reach, np.float32)
    second = np.full(grid.shape, reach, np.float32)
    owner = np.zeros(grid.shape, np.int32)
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
            a, b = first[cut], second[cut]
            closer = d < a
            np.copyto(b, np.where(closer, a, np.minimum(b, d)))
            np.copyto(a, d, where=closer)
            np.copyto(owner[cut], i, where=closer)

    edges = np.linspace(0, nx, WORKERS + 1).astype(int)
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda e: slab(*e), zip(edges[:-1], edges[1:])))
    return first, second, owner


# ------------------------------------------------------------------------------------- cloud


def living_cloud(size, resolution: int, seed: int, *, time: float, lifetime: float = 45.0, turret_life: float = 14.0,
                 shear: float = 0.5, turnover: float = 1.0, wind=(1.0, 0.0), towers: int = 7, dome: float = 0.6,
                 lean=(0.0, 0.0), lumps: float = 1.0, puffiness: float = 1.0, billow_size: float = 0.16,
                 edge_softness: float = 0.3, wispiness: float = 0.35, base_flatness: float = 0.85,
                 base_water: float = 0.45, unevenness: float = 0.35) -> tuple[np.ndarray, Grid]:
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
    heads, head_axes = ride(columns, seed + 1, max(1, round(15 * lumps)), (0.34, 0.62), 118.0, 1.0)
    knobs, knob_axes = ride(heads, seed + 2, max(1, round(13 * lumps)), (0.24, 0.52), 105.0, 1.6)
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
    everything = Bulges(*(getattr(everything, f)[show] for f in ("center", "radius", "up", "turned", "key", "dry")))
    axes = axes[show].astype(np.float32)

    # The box, snapped to a lattice that never moves.
    big = everything.radius > 2 * voxel
    pad = reach + 2 * voxel
    lo = (everything.center - everything.radius[:, None])[big].min(0) - pad
    hi = (everything.center + everything.radius[:, None])[big].max(0) + pad
    grow = float(footprint(climate, minutes))
    foot = np.array([0.36 * w * grow, 0.36 * d * grow, 0.09 * scale * (1.0 - smoothstep(minutes / lifetime, 0.8, 1.0))])
    lo[:2], hi[:2] = np.minimum(lo[:2], -foot[:2] - pad), np.maximum(hi[:2], foot[:2] + pad)
    lo[2] = -0.10 * scale - 3 * voxel
    snap = 8 * voxel
    lo = np.floor(lo / snap) * snap
    grid = Grid(lo.astype(np.float32), voxel, tuple(int(n) * 8 + 1 for n in np.ceil((hi - lo) / snap)))
    half = Grid(grid.origin, 2 * voxel, tuple((n - 1) // 2 + 1 for n in grid.shape))
    wide = Grid(grid.origin, 8 * voxel, tuple((n - 1) // 8 + 1 for n in grid.shape))

    first, second, owner = splat(everything, half, reach)
    dry_grid = _dryness(columns, wide, 0.10 * scale)

    late = float(smoothstep(np.float64(minutes / lifetime), 0.62, 1.0))
    shade = _Skin(everything, axes, first, second, owner, dry_grid, half, wide, foot, seed, minutes, scale, billow, voxel,
                  h, reach, lifetime, tuple(wind), puffiness, edge_softness, wispiness, base_flatness, base_water,
                  unevenness, late)

    # Work through the box in bricks and skip those with no cloud near them.
    low = first
    out = np.zeros(grid.shape, np.float32)
    bricks = []
    span = 32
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
        x, y, z = (grid.origin[a] + voxel * np.arange(cut[a].start, cut[a].stop, dtype=np.float32) for a in range(3))
        shape = (len(x), len(y), len(z))
        pts = np.stack([np.broadcast_to(x[:, None, None], shape), np.broadcast_to(y[None, :, None], shape),
                        np.broadcast_to(z[None, None, :], shape)], axis=-1).reshape(-1, 3).astype(np.float32)
        out[cut] = shade(pts).reshape(shape)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(fill, bricks))
    return trim(np.clip(out, 0.0, 2.0), grid)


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


class _Skin:
    """Turns points into density. Holds everything the points need, so that threads can share it."""

    def __init__(self, bulges, axes, first, second, owner, dry, half, wide, foot, seed, minutes, scale, billow, voxel, height,
                 reach, lifetime, wind, puffiness, edge_softness, wispiness, base_flatness, base_water, unevenness, late):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.center = bulges.center.astype(np.float32)
        self.radius = bulges.radius.astype(np.float32)
        self.shift = np.stack([draw(bulges.key, 31 + i) for i in range(3)], 1).astype(np.float32) * TILE
        jobs = [lambda: moving_perlin(seed + 40, round(minutes / 16.0, 5)),
                lambda: Fbm(seed + 60, 0.50 * scale, 3, minutes, 24.0),
                lambda: Fbm(seed + 61, 0.45 * scale, 2, minutes, 30.0),
                lambda: Fbm(seed + 62, 0.50 * scale, 2, minutes, 90.0),
                lambda: Fbm(seed + 64, 0.45 * scale, 2, minutes, 60.0)]
        jobs += [lambda m=m: moving_worley(seed + 50 + m, round(minutes / (18.0 * 2 ** (-2 * m / 3)), 5)) for m in range(5)]
        # One octave each, so that they can be made side by side.
        with ThreadPoolExecutor(WORKERS) as pool:
            fibers = pool.submit(Fbm, seed + 63, 0.24 * scale, 5, minutes, 14.0, 0.65, (1.6, 1.6, 0.8))
            self.shape_noise, self.patches, self.water, self.roll, self.outline, *self.lumps = pool.map(lambda job: job(), jobs)
            self.fibers = fibers.result()

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        scale, voxel = self.scale, self.voxel
        at = (pts - self.half.origin) / np.float32(self.half.voxel)
        first = _clamped(self.first, at)
        # A lens at the condensation level ties the feet of the thermals into one flat base.
        # Its outline is uneven, so that it never shows as a plate between them.
        lens = ellipsoid_distance(pts, (0.0, 0.0, 0.03 * scale), np.maximum(self.foot, 1.0))
        lens += np.float32(0.09 * scale) * self.outline(pts * np.float32((1, 1, 0)))
        out = np.zeros(len(pts), np.float32)
        base = min(self.height, 0.6 * scale)
        k_base = (0.05 + 0.45 * (1.0 - self.base_flatness)) * base
        near = np.flatnonzero((np.minimum(first, lens) < 0.98 * self.reach) & (pts[:, 2] > -0.25 * base - k_base))
        if not len(near):
            return out
        pts, first, lens, at = pts[near], first[near], lens[near], at[near]
        rel_h = np.clip(pts[:, 2] / self.height, 0.0, 1.0)
        up = np.array([0.0, 0.0, 0.5 * self.minutes * 60.0], np.float32)     # the inside streams upward
        water = self.base_water + (1.0 - self.base_water) * smoothstep(rel_h, 0.0, 0.6)
        water *= np.exp(self.unevenness * self.water(pts - up))
        floor = base * (0.04 + 0.05 * (1.2 - self.base_flatness) * self.roll(pts * np.float32((1, 1, 0)))) - pts[:, 2]
        k = np.float32(0.10 * scale)
        body = _smooth_min(first, lens, k)
        deep = np.maximum(body, floor) < -(self.reach + k_base)
        value = np.where(deep, water, 0.0).astype(np.float32)
        skin = np.flatnonzero(~deep & (floor < k_base + 0.1 * scale))
        if len(skin):
            value[skin] = self._detail(pts[skin], first[skin], lens[skin], floor[skin], rel_h[skin], at[skin], k_base, k) * water[skin]
        out[near] = value
        return out

    def _detail(self, pts, first, lens, floor, rel_h, at, k_base, k_lens) -> np.ndarray:
        scale, voxel, billow = self.scale, self.voxel, self.billow
        second = _clamped(self.second, at)
        cell = np.rint(at).astype(np.int64)
        nx, ny, nz = self.owner.shape
        who = self.owner[np.minimum(cell[:, 0], nx - 1), np.minimum(cell[:, 1], ny - 1), np.minimum(cell[:, 2], nz - 1)]
        size = self.radius[who]
        # Position in the frame of the bulge that owns this piece of skin, in units of its radius.
        rel = pts - self.center[who]
        frame = self.axes[who]
        local = np.stack([(frame[:, a, 0] * rel[:, 0] + frame[:, a, 1] * rel[:, 1] + frame[:, a, 2] * rel[:, 2]) / size
                          for a in range(3)], axis=1)
        shift = self.shift[who]

        # Drying skin: old thermals, patches, the low flanks and the downwind side.
        old = _clamped(self.dry, (pts - self.wide.origin) / np.float32(self.wide.voxel))
        along = (pts[:, 0] * self.wind[0] + pts[:, 1] * self.wind[1]) / scale
        dry = self.patches(pts - np.float32((0, 0, 0.25 * 60 * self.minutes))) + 0.8 * (0.45 - rel_h) + 0.35 * np.clip(along, -1, 1)
        dry += 0.9 * (1.0 - smoothstep(rel_h, 0.05, 0.22)) * (smoothstep(lens / scale, -0.10, 0.04) - 0.5) + 2.6 * (old - 0.30) + 2.0 * self.late
        dry = smoothstep(dry, 1.3 - 2.0 * self.wispiness, 2.7 - 2.0 * self.wispiness)

        # Billows live in the frame of their bulge and fade out in the creases between bulges, where the
        # owner changes.
        apart = second - first
        calm = (0.45 + 0.55 * smoothstep(rel_h, 0.0, 0.14)) * (1.0 - 0.6 * dry)
        dist = _smooth_min(first, second, np.float32(0.10 * billow))
        unit = np.float32(TILE / CELLS)
        q = local * (unit / 1.1) + shift
        dist += 0.19 * size * smoothstep(apart / size, 0.02, 0.40) * _read(self.shape_noise, q[:, 0], q[:, 1], q[:, 2])
        veil_reach = scale * (0.03 + 0.07 * self.edge_softness)
        wide = 1.5 * voxel + scale * (0.012 * self.edge_softness + dry * (0.04 + 0.16 * self.edge_softness))
        rel_cell = 0.85 * self.billow_ratio
        for tile in self.lumps:
            real = rel_cell * size
            fade = smoothstep(real / voxel, 2.0, 3.6) * (1.0 - smoothstep(real / billow, 1.0, 1.7))
            fade *= smoothstep(apart / real, 0.03, 0.50)
            # Voxels that this octave and the ones after it cannot bring near the skin are left out.
            left = 0.84 * self.puffiness * np.minimum(real, 1.4 * billow)
            live = np.flatnonzero((fade > 1e-3) & (dist < 0.8 * left + veil_reach) & (dist > -(0.9 * left + 1.7 * wide)))
            if len(live):
                q = local[live] * (unit / np.float32(rel_cell)) + shift[live]
                noise = _read(tile, q[:, 0], q[:, 1], q[:, 2])
                dist[live] += (0.42 * self.puffiness * real * fade * calm)[live] * (1.7 * noise - 0.75)
            rel_cell *= 0.5

        dist = _smooth_min(dist, lens, k_lens)
        t = np.clip(0.5 + 0.5 * (floor - dist) / k_base, 0.0, 1.0)
        dist = dist + (floor - dist) * t + k_base * t * (1.0 - t)

        # A hard edge on the growing parts, a wide torn one on the drying parts, and shreds around those.
        fibers = np.zeros(len(dist), np.float32)
        torn = np.flatnonzero((dry > 0.005) & (dist < veil_reach) & (dist > -2.5 * wide))
        if len(torn):
            # Shreds sink slowly with the cool air around the cloud.
            fibers[torn] = self.fibers(pts[torn] + np.float32((0, 0, 0.15 * 60 * self.minutes)))
        solid = smoothstep(-(dist + dry * scale * (0.025 + 0.06 * fibers)) / wide, 0.0, 1.0)
        veil = np.clip(1.0 - np.abs(dist) / veil_reach, 0.0, 1.0) * dry * np.clip(fibers - 0.1, 0.0, 1.5) * 0.12
        value = np.maximum(solid * (1.0 - 0.55 * dry), veil)
        return value * (1.0 - smoothstep(np.minimum(first, lens), 0.70 * self.reach, 0.96 * self.reach))

    @property
    def billow_ratio(self) -> float:
        """Billows relative to the bulge they sit on; 1 at the usual billow size."""
        return self.billow / (0.16 * self.scale)


def _smooth_min(a: np.ndarray, b: np.ndarray, k) -> np.ndarray:
    """The smaller of two distances, with the crease between them rounded over ``k`` meters."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - 0.25 * k * h * h


def _clamped(field: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Read ``field`` at fractional index positions that stay inside it (no wrapping at the far edge)."""
    top = np.array(field.shape, np.float32) - 1.001
    at = np.clip(at, 0.0, top)
    return _read(field, at[:, 0], at[:, 1], at[:, 2])
