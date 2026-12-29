"""Cloud density fields in plain numpy.

A convective cloud is built in four steps:

1. Envelope. Warm air rises in turrets, each a stack of overlapping spheres that starts at the
   condensation level. Smaller spheres are seeded on the skin of larger ones, again and again,
   which gives the heap-on-heap outline of a cumulus (the hierarchy follows Bouthors and Neyret,
   "Modeling clouds shape", Eurographics short papers 2004). The union of all spheres is held as
   a signed distance field, negative inside.
2. Billows. Inverted Worley noise pushes the skin outward in rounded lumps with sharp creases
   between them, over several octaves. Using Worley noise for billows and a mix of Perlin and
   Worley noise for coverage follows Schneider and Vos, "The Real-time Volumetric Cloudscapes of
   Horizon: Zero Dawn", SIGGRAPH 2015 course.
3. Evaporation. A slow noise field picks the parts of the skin that are drying out. There the edge
   is wide and torn by fibrous noise; elsewhere it is only a voxel or two wide.
4. Water. Liquid water grows with height above the base, as it does in air that keeps rising and
   condensing, so the base is thinner and grayer than the crown.

Nothing here imports Blender, so every function can be run and tested on its own.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .. import native

WORKERS = 6
CHUNK = 400_000


# ------------------------------------------------------------------------------------- noise


@lru_cache(maxsize=8)
def worley_tile(size: int = 96, cells: int = 8, seed: int = 0) -> np.ndarray:
    """Tileable 3D Worley noise: squared distance to the nearest feature point, in cell widths.

    One feature point is jittered inside every cell. The square makes a round bowl around each
    point (the plain distance would make a cone) and keeps the sharp creases where bowls meet.
    """
    rng = np.random.default_rng([seed, cells, 101])
    pts = rng.random((cells, cells, cells, 3), dtype=np.float32)
    axis = (np.arange(size, dtype=np.float32) + 0.5) * (cells / size)
    cell = np.floor(axis).astype(np.int32)
    frac = axis - cell
    if native.core:
        return native.core.worley(pts, cell, frac)
    best = np.full((size, size, size), 9.0, np.float32)
    for dx in (-1, 0, 1):
        ix = (cell + dx) % cells
        for dy in (-1, 0, 1):
            iy = (cell + dy) % cells
            for dz in (-1, 0, 1):
                iz = (cell + dz) % cells
                p = pts[ix[:, None, None], iy[None, :, None], iz[None, None, :]]
                d2 = (p[..., 0] + dx - frac[:, None, None]) ** 2
                d2 += (p[..., 1] + dy - frac[None, :, None]) ** 2
                d2 += (p[..., 2] + dz - frac[None, None, :]) ** 2
                np.minimum(best, d2, out=best)
    return best


@lru_cache(maxsize=8)
def perlin_tile(size: int = 96, cells: int = 8, seed: int = 0) -> np.ndarray:
    """Tileable 3D gradient noise with quintic fading, scaled to a standard deviation of 1."""
    rng = np.random.default_rng([seed, cells, 202])
    g = rng.normal(size=(cells, cells, cells, 3)).astype(np.float32)
    g /= np.linalg.norm(g, axis=-1, keepdims=True)
    axis = (np.arange(size, dtype=np.float32) + 0.5) * (cells / size)
    i0 = np.floor(axis).astype(np.int32)
    f = axis - i0
    fade = f * f * f * (f * (f * 6 - 15) + 10)
    if native.core:
        out = native.core.perlin(g, i0, f, fade)
        return out / out.std()
    out = np.zeros((size, size, size), np.float32)
    for cx in (0, 1):
        ix, wx, fx = (i0 + cx) % cells, (fade if cx else 1 - fade), f - cx
        for cy in (0, 1):
            iy, wy, fy = (i0 + cy) % cells, (fade if cy else 1 - fade), f - cy
            for cz in (0, 1):
                iz, wz, fz = (i0 + cz) % cells, (fade if cz else 1 - fade), f - cz
                gr = g[ix[:, None, None], iy[None, :, None], iz[None, None, :]]
                dot = gr[..., 0] * fx[:, None, None] + gr[..., 1] * fy[None, :, None] + gr[..., 2] * fz[None, None, :]
                out += dot * (wx[:, None, None] * wy[None, :, None] * wz[None, None, :])
    return out / out.std()


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """A random 3D rotation, used to keep octaves of tiled noise from lining up."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return (q * np.sign(np.diag(r))).astype(np.float32)


def _threaded(job, count: int) -> np.ndarray:
    """Run ``job(start, stop)`` over ``count`` rows in chunks. numpy releases the interpreter lock."""
    starts = list(range(0, count, CHUNK)) or [0]
    if len(starts) == 1:
        return job(0, count)
    with ThreadPoolExecutor(WORKERS) as pool:
        return np.concatenate(list(pool.map(lambda s: job(s, min(s + CHUNK, count)), starts)))


def _trilinear(field: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Read ``field`` at fractional index positions, wrapping around at the edges."""
    if native.core and field.dtype == np.float32 and x.dtype == y.dtype == z.dtype and x.dtype in (np.float32, np.float64):
        return native.core.trilinear(field, x, y, z, False)
    nx, ny, nz = field.shape
    flat = field.ravel()
    axes = []
    for c, n in ((x, nx), (y, ny), (z, nz)):
        i = np.floor(c)
        axes.append((i.astype(np.int64) % n, c - i))
    (ix, fx), (iy, fy), (iz, fz) = axes
    jx, jy, jz = (ix + 1) % nx, (iy + 1) % ny, (iz + 1) % nz
    out = np.zeros(len(x), np.float32)
    for ax, wx in ((ix, 1 - fx), (jx, fx)):
        for ay, wy in ((iy, 1 - fy), (jy, fy)):
            row = (ax * ny + ay) * nz
            line = flat[row + iz] * (1 - fz) + flat[row + jz] * fz
            out += line * wx * wy
    return out


def sample_tile(tile: np.ndarray, cells: int, points: np.ndarray, cell_size: float,
                rng: np.random.Generator) -> np.ndarray:
    """Read a noise tile at ``points`` (N, 3) so that one noise cell spans ``cell_size`` meters.

    The lattice is turned and shifted at random, so that octaves never line up.
    """
    turn = _rotation(rng) * np.float32(tile.shape[0] / cells / cell_size)
    shift = rng.random(3).astype(np.float32) * tile.shape[0]
    if native.core and tile.dtype == np.float32 and points.dtype in (np.float32, np.float64):
        return native.core.sample_tile(tile, points, turn.tolist(), shift.tolist())

    def job(a: int, b: int) -> np.ndarray:
        x, y, z = points[a:b, 0], points[a:b, 1], points[a:b, 2]
        # Written out because a matrix product would start its own threads inside these threads.
        return _trilinear(tile, *(t[0] * x + t[1] * y + t[2] * z + s for t, s in zip(turn, shift)))

    return _threaded(job, len(points))


def perlin_fbm(points: np.ndarray, cell_size: float, octaves: int, rng: np.random.Generator,
               gain: float = 0.5, stretch=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Layered Perlin noise with a standard deviation near 1. ``stretch`` lengthens features per axis."""
    tile = perlin_tile()
    pts = points / np.asarray(stretch, np.float32)
    total, amp, power = 0.0, 1.0, 0.0
    for k in range(octaves):
        total = total + amp * sample_tile(tile, 8, pts, cell_size / 2 ** k, rng)
        power += amp * amp
        amp *= gain
    return total / math.sqrt(power)


def _plain(x) -> bool:
    """True for an array of single or double precision numbers, which is what the compiled core takes."""
    return isinstance(x, np.ndarray) and x.dtype in (np.float32, np.float64)


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if native.core and _plain(x) and type(lo) is type(hi) is float:
        return native.core.smoothstep(x, lo, hi - lo, True)
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------------- envelope


@dataclass
class Grid:
    """A regular grid: ``origin`` is the center of voxel (0, 0, 0)."""

    origin: np.ndarray
    voxel: float
    shape: tuple[int, int, int]

    def axes(self) -> list[np.ndarray]:
        return [self.origin[i] + self.voxel * np.arange(self.shape[i], dtype=np.float32) for i in range(3)]

    def points(self, flat_index: np.ndarray) -> np.ndarray:
        """Positions (N, 3) of voxels given by flat index."""
        if native.core and flat_index.dtype == np.int64 and self.origin.dtype == np.float32 and type(self.voxel) is float:
            return native.core.voxel_centers(flat_index, self.shape, self.origin.tolist(), self.voxel)
        ijk = np.unravel_index(flat_index, self.shape)
        return np.stack([self.origin[a] + self.voxel * ijk[a].astype(np.float32) for a in range(3)], axis=1)

    def coarser(self, factor: int) -> "Grid":
        """The same box with voxels ``factor`` times larger."""
        return Grid(self.origin, self.voxel * factor, tuple((n - 1) // factor + 2 for n in self.shape))

    def enlarge(self, field: np.ndarray, factor: int) -> np.ndarray:
        """Trilinear enlargement onto this grid of a field that lives on ``self.coarser(factor)``."""
        if native.core and field.dtype == np.float32:
            return native.core.enlarge(field, self.shape, factor)
        out = field
        for axis, n in enumerate(self.shape):
            pos = np.arange(n, dtype=np.float32) / factor
            i = pos.astype(np.int64)
            f = (pos - i).reshape([-1 if a == axis else 1 for a in range(3)])
            low = np.take(out, i, axis=axis)
            out = low + (np.take(out, i + 1, axis=axis) - low) * f
        return out


def slow_noise(grid: Grid, cell_size: float, octaves: int, rng: np.random.Generator) -> np.ndarray:
    """Low-frequency Perlin noise on the whole grid, worked out on a coarse one and enlarged."""
    finest = cell_size / 2 ** (octaves - 1)
    factor = max(1, int(finest / (6 * grid.voxel)))
    coarse = grid.coarser(factor)
    values = perlin_fbm(coarse.points(np.arange(int(np.prod(coarse.shape)))), cell_size, octaves, rng)
    return grid.enlarge(values.reshape(coarse.shape), factor)


def turrets(size, count: int, dome: float, lean, rng: np.random.Generator) -> np.ndarray:
    """Main spheres of a heap cloud, one row per sphere: x, y, z, radius.

    ``size`` is width, depth and height in meters with the base at z = 0. ``count`` turrets stand
    inside the elliptical footprint. ``dome`` sets how much shorter the outer turrets are: 0 is a
    flat-topped group, 1 falls to nothing at the rim. ``lean`` is the sideways shift of the crown
    (x, y) as a fraction of the height.
    """
    w, d, h = size
    half = np.array([w, d]) / 2
    # Spread turrets with a golden-angle spiral, then jitter, so they fill the footprint evenly.
    k = np.arange(count)
    rad = np.sqrt((k + 0.35) / count)
    ang = k * 2.39996 + rng.random() * 2 * math.pi
    xy = np.stack([np.cos(ang), np.sin(ang)], 1) * rad[:, None]
    xy += rng.normal(0, 0.28 / math.sqrt(count), xy.shape)
    r2 = np.clip((xy ** 2).sum(1), 0, 1)
    tops = h * (1 - dome * r2) * rng.uniform(0.62, 1.0, count)
    tops[np.argmax(tops)] = h
    spacing = math.sqrt(half[0] * half[1] / count)
    out = []
    for (ux, uy), top in zip(xy, tops):
        r = spacing * (rng.uniform(0.75, 1.15) if top < h else 1.15)
        r = min(r, 0.62 * top + 0.12 * h)
        cx, cy = ux * (half[0] - 0.8 * r), uy * (half[1] - 0.8 * r)
        z = top - r
        out.append((cx + lean[0] * z, cy + lean[1] * z, z, r))
        # Walk down to the base. Lower stages are wider and swing a little to the side.
        while z > 0.35 * r:
            r = min(r * rng.uniform(0.95, 1.25), spacing * 1.5)
            z -= r * rng.uniform(0.6, 0.95)
            swing = rng.normal(0, 0.18, 2) * r
            out.append((cx + lean[0] * max(z, 0) + swing[0], cy + lean[1] * max(z, 0) + swing[1], z, r))
    return np.array(out, np.float32)


def bud(parents: np.ndarray, all_spheres: np.ndarray, per_parent: float, ratio, upward: float,
        base: float, rng: np.random.Generator) -> np.ndarray:
    """Seed smaller spheres on the skin of ``parents``.

    ``per_parent`` is the mean number per sphere, ``ratio`` the (low, high) range of radius relative
    to the parent, and ``upward`` how far placement favors the top over the sides. Spheres that
    would be buried inside the union, or that sit under the base, are dropped.
    """
    n = max(1, int(round(per_parent * len(parents))))
    owner = parents[rng.integers(0, len(parents), n)]
    v = rng.normal(size=(n, 3))
    v[:, 2] += upward
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    # A power law favors small spheres, as real clouds have many more small lumps than large ones.
    lo, hi = ratio
    u = rng.random(n)
    r = owner[:, 3] / (1.0 / lo + u * (1.0 / hi - 1.0 / lo))
    c = owner[:, :3] + v * (owner[:, 3] * rng.uniform(0.80, 1.0, n))[:, None]
    new = np.concatenate([c, r[:, None]], axis=1).astype(np.float32)
    dist = np.full(n, np.inf, np.float32)
    for s in range(0, len(all_spheres), 512):
        part = all_spheres[s:s + 512]
        dd = np.linalg.norm(new[:, None, :3] - part[None, :, :3], axis=2) - part[None, :, 3]
        dist = np.minimum(dist, dd.min(axis=1))
    keep = (dist > -0.62 * new[:, 3]) & (new[:, 2] > base + 0.25 * new[:, 3])
    return new[keep]


def sphere_distance(spheres: np.ndarray, grid: Grid, reach: float, blend: float = 0.0) -> np.ndarray:
    """Signed distance to the union of spheres, exact within ``reach`` meters outside the skin.

    ``blend`` in meters rounds the creases where spheres meet (a polynomial smooth minimum).
    """
    axes = grid.axes()
    if native.core and all(a.dtype == np.float32 for a in (spheres, *axes)) and type(reach) is type(blend) is float:
        return native.core.sphere_distance(spheres, *axes, reach, blend)
    field = np.full(grid.shape, reach, np.float32)
    for x, y, z, r in spheres:
        lim = r + reach
        cut = [slice(int(np.searchsorted(a, c - lim)), int(np.searchsorted(a, c + lim)))
               for a, c in zip(axes, (x, y, z))]
        if any(s.stop <= s.start for s in cut):
            continue
        dx, dy, dz = ((a[s] - c) ** 2 for a, s, c in zip(axes, cut, (x, y, z)))
        d = np.sqrt(dx[:, None, None] + dy[None, :, None] + dz[None, None, :]) - r
        view = field[tuple(cut)]
        k = max(min(blend, 0.5 * r), 1e-6)
        t = np.clip(0.5 + 0.5 * (view - d) / k, 0.0, 1.0)
        view += (d - view) * t - k * t * (1.0 - t)
    return field


# ------------------------------------------------------------------------------- heap clouds


def ellipsoid_distance(points: np.ndarray, center, radii) -> np.ndarray:
    """Approximate signed distance to an upright ellipsoid, close to exact near its skin.

    The usual first-order formula reads far too short beside the rim of a flat lens, so the result
    is kept at or above the distance to the lens's footprint and to its top and bottom planes.
    """
    radii = np.asarray(radii, np.float32)
    if native.core and points.dtype == np.float32:
        return native.core.ellipsoid_distance(points, np.asarray(center, np.float32).tolist(), radii.tolist())
    offset = points - np.asarray(center, np.float32)

    def first_order(p: np.ndarray, r: np.ndarray) -> np.ndarray:
        k0 = np.linalg.norm(p / r, axis=1)
        return k0 * (k0 - 1.0) / np.maximum(np.linalg.norm(p / (r * r), axis=1), 1e-9)

    body = first_order(offset, radii)
    footprint = first_order(offset[:, :2], radii[:2])
    return np.maximum(body, np.maximum(footprint, np.abs(offset[:, 2]) - radii[2]))


def heap_cloud(size, resolution: int, seed: int, *, towers: int = 7, dome: float = 0.6, lean=(0.0, 0.0),
               lumps: float = 1.0, puffiness: float = 1.0, billow_size: float = 0.16,
               edge_softness: float = 0.3, wispiness: float = 0.35, base_flatness: float = 0.85,
               base_water: float = 0.45, unevenness: float = 0.35, anvil: float = 0.0) -> tuple[np.ndarray, Grid]:
    """Density (about 0 to 1) of a cumulus cloud whose flat base sits at z = 0.

    ``size`` is width, depth and height in meters. ``resolution`` counts voxels on the longest
    side. The other settings are documented in ``geosky.sky.clouds.CloudParams``.
    """
    rng = np.random.default_rng([seed, 7])
    w, d, h = (float(v) for v in size)
    voxel = max(w, d, h) / resolution
    scale = min(h, 0.6 * math.sqrt(w * d))          # the length that lump sizes are measured against
    billow = billow_size * scale
    # Smaller heads and billows are added on top of the turrets, so the turrets start a bit smaller.
    level = everything = turrets((0.92 * w, 0.92 * d, 0.80 * h), towers, dome, lean, rng)
    for ratio, upward, count in (((0.35, 0.65), 0.5, 14.0), ((0.30, 0.60), 0.35, 10.0)):
        level = bud(level, everything, count * lumps, ratio, upward, 0.0, rng)
        if not len(level):
            break
        everything = np.concatenate([everything, level])

    amp = 0.42 * puffiness * billow
    reach = 1.6 * amp + scale * (0.10 + 0.08 * edge_softness) + 3 * voxel
    pad = reach + 0.05 * scale + 2 * voxel          # blending the parts moves the skin out a little
    lo = (everything[:, :3] - everything[:, 3:]).min(0) - pad
    hi = (everything[:, :3] + everything[:, 3:]).max(0) + pad
    lo[2] = -0.10 * min(h, scale) - 3 * voxel
    # A lens at the condensation level ties the feet of the turrets together into one flat base.
    foot = 0.5 * np.array([0.90 * w, 0.90 * d, 0.20 * scale])
    lenses = [((0.0, 0.0, 0.04 * scale), foot, 0.10 * scale)]
    if anvil > 0:
        half = np.array([0.5 * w * anvil, 0.5 * d * anvil, 0.085 * h])
        drift = 0.25 * np.sign(lean) * half[:2]
        center = np.array([lean[0] * h + drift[0], lean[1] * h + drift[1], h - half[2]])
        lenses.append((center, half, 0.06 * h))
    for center, radii, _ in lenses:
        lo[:2] = np.minimum(lo[:2], (np.asarray(center) - radii)[:2] - pad)
        hi = np.maximum(hi, np.asarray(center) + radii + pad)
    grid = Grid(lo.astype(np.float32), voxel, tuple(int(math.ceil(v)) + 1 for v in (hi - lo) / voxel))

    # The sphere union has no fine detail, so half resolution is enough for it.
    coarse = grid.coarser(2)
    union = sphere_distance(everything, coarse, reach, blend=0.10 * billow)
    where = coarse.points(np.arange(union.size))
    for center, radii, k in lenses:
        lens = ellipsoid_distance(where, center, radii).reshape(union.shape)
        t = np.clip(0.5 + 0.5 * (union - lens) / k, 0.0, 1.0)
        union = np.minimum(union + (lens - union) * t - k * t * (1.0 - t), reach)

    dist = grid.enlarge(union, 2).ravel()
    band = np.flatnonzero(dist < 0.98 * reach)
    out = np.zeros(len(dist), np.float32)
    dist = dist[band]
    pts = grid.points(band)

    rel_h = np.clip(pts[:, 2] / h, 0.0, 1.0)
    water = base_water + (1.0 - base_water) * smoothstep(rel_h, 0.0, 0.6)
    water *= np.exp(unevenness * slow_noise(grid, 0.45 * scale, 2, rng).ravel()[band])
    roll = slow_noise(grid, 0.5 * scale, 2, rng).ravel()[band]
    base = min(h, 0.6 * scale)                      # the underside rolls and rounds in proportion to this
    floor = base * (0.05 + 0.07 * (1.35 - base_flatness) * roll) - pts[:, 2]
    out[band] = np.where(np.maximum(dist, floor) < 0, water, 0.0)

    # Only the voxels near the skin need detail; the rest keep their plain interior value.
    k_base = (0.08 + 0.45 * (1.0 - base_flatness)) * base
    skin = np.flatnonzero((np.maximum(dist, floor) > -(reach + k_base)) & (floor < k_base + 0.1 * scale))
    detail = _skin(band[skin], pts[skin], dist[skin], floor[skin], rel_h[skin], grid, scale, billow, k_base, rng,
                   puffiness, edge_softness, wispiness, anvil)
    # Noise can now and then push the skin past the distance that was worked out; fade it out there
    # so that it never ends in a flat cut.
    detail *= 1.0 - smoothstep(dist[skin], 0.70 * reach, 0.96 * reach)
    out[band[skin]] = detail * water[skin]
    return trim(np.clip(out, 0.0, 2.0).reshape(grid.shape), grid)


def _skin(voxels, pts, dist, floor, rel_h, grid, scale, billow, k_base, rng, puffiness, edge_softness, wispiness,
          anvil) -> np.ndarray:
    """Billows, evaporation and edge profile for the voxels near the envelope (0 to 1)."""
    # Evaporating skin: patchy, more common low on the flanks than on the rising crown.
    dry = slow_noise(grid, 0.50 * scale, 3, rng).ravel()[voxels] + 0.8 * (0.5 - rel_h)
    dry += 0.45 * (1.0 - smoothstep(rel_h, 0.05, 0.22))     # the rim of the base is where scraps tear off
    if anvil > 0:
        dry += 3.0 * smoothstep(rel_h, 0.80, 0.90)      # ice in the anvil gives a smooth, fibrous skin
    dry = smoothstep(dry, 1.1 - 2.0 * wispiness, 2.3 - 2.0 * wispiness)
    veil_reach = scale * (0.03 + 0.07 * edge_softness)
    wide = 1.5 * grid.voxel + scale * (0.02 * edge_softness + dry * (0.05 + 0.16 * edge_softness))

    # Bend space a little so that no sphere stays a perfect ball and noise cells lose their grid.
    dist = dist + 0.05 * scale * slow_noise(grid, 0.9 * scale, 2, rng).ravel()[voxels]
    warp = [slow_noise(grid, 1.6 * billow, 2, rng).ravel()[voxels] * np.float32(0.16 * billow) for _ in range(3)]
    warped = pts + np.stack(warp, axis=1)

    # Billows: rounded lumps outward, creases inward. Lumps shrink toward the flat base. Before each
    # octave, voxels that the remaining octaves can no longer bring near the skin are left out.
    lump = (0.45 + 0.55 * smoothstep(rel_h, 0.0, 0.14)) * (1.0 - 0.6 * dry)
    steps = []
    cell, weight = billow, 1.0
    while cell > 2.5 * grid.voxel:
        steps.append((cell, 0.42 * puffiness * weight * cell))
        cell *= 0.5
        weight *= 0.92
    for k, (cell, amp) in enumerate(steps):
        left = sum(a for _, a in steps[k:])
        live = np.flatnonzero((dist < 0.75 * left + veil_reach) & (dist > -(0.95 * left + 1.6 * wide)))
        noise = sample_tile(worley_tile(), 8, warped[live], cell, rng)
        dist[live] += amp * lump[live] * (1.7 * noise - 0.75)

    # Cut the flat base, rounded into the flanks (a smooth maximum).
    t = np.clip(0.5 + 0.5 * (floor - dist) / k_base, 0.0, 1.0)
    dist = dist + (floor - dist) * t + k_base * t * (1.0 - t)

    # A hard edge on the growing parts, a wide torn one on the drying parts, and a thin veil of
    # shreds just outside the drying skin.
    fibers = np.zeros(len(dist), np.float32)
    torn = np.flatnonzero((dry > 0.005) & (dist < veil_reach) & (dist > -2.0 * wide))
    fibers[torn] = perlin_fbm(warped[torn], 0.26 * scale, 5, rng, gain=0.65, stretch=(1.5, 1.5, 0.8))
    solid = smoothstep(-(dist + dry * scale * (0.025 + 0.05 * fibers)) / wide, 0.0, 1.0)
    veil = np.clip(1.0 - np.abs(dist) / veil_reach, 0.0, 1.0) * dry * np.clip(fibers - 0.1, 0.0, 1.5) * 0.12
    return np.maximum(solid * (1.0 - 0.55 * dry), veil)


def trim(density: np.ndarray, grid: Grid, threshold: float = 1e-3) -> tuple[np.ndarray, Grid]:
    """Cut the grid down to the occupied voxels, plus one empty voxel on every side."""
    occupied = density > threshold
    bounds = []
    for axis in range(3):
        line = np.flatnonzero(occupied.any(axis=tuple(a for a in range(3) if a != axis)))
        if not len(line):
            raise ValueError("The cloud is empty with these settings; raise its size, coverage or density.")
        bounds.append((max(line[0] - 1, 0), min(line[-1] + 2, density.shape[axis])))
    cut = density[tuple(slice(a, b) for a, b in bounds)].copy()
    cut[cut <= threshold] = 0.0
    origin = grid.origin + grid.voxel * np.array([b[0] for b in bounds], np.float32)
    return cut, Grid(origin, grid.voxel, cut.shape)


# ----------------------------------------------------------------------------- layer clouds


def layer_cloud(width: float, thickness: float, voxel: float, seed: int, *, coverage: float = 0.85,
                lump_size: float = 700.0, puffiness: float = 1.0, edge_softness: float = 0.5,
                wispiness: float = 0.3, unevenness: float = 0.35, hole: float = 0.0) -> tuple[np.ndarray, Grid]:
    """Density of a stratocumulus deck over a square ``width`` meters wide, centered on the origin.

    The deck is a sheet of rounded cells, thick in the middle and thin at their borders, as
    overturning air makes them. ``coverage`` is the share of the sky the deck closes; the rest
    opens along the cell borders. ``lump_size`` is the width of a cell in meters.

    The pattern depends only on position and seed, so a coarse deck with a square ``hole`` meters
    wide in the middle fits around a fine deck that fills the hole.
    """
    rng = np.random.default_rng([seed, 11])
    half = math.ceil(0.5 * width / voxel) * voxel
    pad = 0.35 * thickness
    nxy = int(round(2 * half / voxel)) + 1
    grid = Grid(np.array([-half, -half, -pad], np.float32), voxel,
                (nxy, nxy, int(math.ceil((thickness + 2 * pad) / voxel)) + 1))
    flat = Grid(np.array([-half, -half, 0.0], np.float32), voxel, (nxy, nxy, 1))
    at = flat.points(np.arange(nxy * nxy))

    def heap_height(points: np.ndarray, streams) -> tuple[np.ndarray, np.ndarray]:
        """Cell pattern before thresholding, and the broad variation used for density."""
        r = [np.random.default_rng([seed, 11, k]) for k in streams]
        bend = [perlin_fbm(points, 0.8 * lump_size, 3, r[k]) * np.float32(0.16 * lump_size) for k in (0, 1)]
        moved = points + np.stack([*bend, np.zeros(len(points), np.float32)], axis=1)
        cells = 1.0 - sample_tile(worley_tile(), 8, moved, lump_size, r[2]) / 0.8
        small = 1.0 - sample_tile(worley_tile(), 8, moved, 0.45 * lump_size, r[3]) / 0.8
        broad = perlin_fbm(points, 4.0 * lump_size, 3, r[4])
        return 0.66 * cells + 0.30 * small + 0.13 * broad, broad

    streams = range(5)
    # The threshold comes from a fixed set of sample points, so that it does not depend on the window.
    probe = np.zeros((60000, 3), np.float32)
    probe[:, :2] = np.random.default_rng([seed, 12]).uniform(-20, 20, (60000, 2)) * lump_size
    levels = np.sort(heap_height(probe, streams)[0])
    heap, broad = heap_height(at, streams)
    rank = np.interp(heap, levels, np.linspace(0.0, 1.0, len(levels))).astype(np.float32)
    closed = (rank - (1.0 - coverage)) / coverage             # 0 at the edge of an opening, 1 in the thickest cell
    body = np.clip(closed, 0.0, 1.0) ** 0.6
    top = (thickness * (0.18 + 0.82 * body)).reshape(nxy, nxy, 1)
    # The underside hangs lower beneath the thick middle of each cell.
    bottom = (thickness * 0.16 * (1.0 - body)).reshape(nxy, nxy, 1)
    gap = (thickness * np.clip(-closed * 6.0, 0.0, 1.0)).reshape(nxy, nxy, 1)
    z = grid.axes()[2][None, None, :]
    dist = (np.maximum(z - top, bottom - z) + gap).astype(np.float32).ravel()

    out = (dist < 0).astype(np.float32)
    voxels = np.flatnonzero(np.abs(dist) < 0.40 * thickness + 3 * voxel)
    d = dist[voxels]
    pts = grid.points(voxels)
    dry = perlin_fbm(pts, 1.4 * lump_size, 3, rng)
    dry = smoothstep(dry, 1.2 - 2.0 * wispiness, 2.6 - 2.0 * wispiness)
    size, amp = 0.75 * thickness, 0.34 * puffiness
    while size > 2.5 * voxel:
        d += amp * size * (1.0 - 0.7 * dry) * (1.7 * sample_tile(worley_tile(), 8, pts, size, rng) - 0.75)
        size *= 0.5
        amp *= 0.92
    fibers = perlin_fbm(pts, 0.6 * thickness, 4, rng, gain=0.62)
    wide = 2.0 * voxel + thickness * edge_softness * (0.15 + 0.45 * dry)
    out[voxels] = smoothstep(-(d + 0.10 * thickness * (0.3 + dry) * fibers) / wide, 0.0, 1.0) * (1.0 - 0.4 * dry)
    density = out.reshape(grid.shape) * np.exp(unevenness * broad).reshape(nxy, nxy, 1)
    # Fade out toward the rim so that the deck has no straight edge.
    x, y = grid.axes()[0][:, None], grid.axes()[1][None, :]
    rim = 1.0 - smoothstep(np.hypot(x, y) / half, 0.90, 0.995)
    if hole == 0:
        rim = np.ones_like(rim)
    density = np.clip(density * rim[..., None], 0.0, 2.0).astype(np.float32)
    if hole > 0:
        inside = (np.abs(x) < 0.5 * hole) & (np.abs(y) < 0.5 * hole)
        density[inside] = 0.0
    density[density < 2e-3] = 0.0
    return density, grid


# ----------------------------------------------------------------------------------- cirrus


def _bilinear(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Read a 2D field at fractional positions, wrapping around at the edges."""
    nx, ny = field.shape
    i, j = np.floor(x), np.floor(y)
    fx, fy = x - i, y - j
    i, j = i.astype(np.int64) % nx, j.astype(np.int64) % ny
    i1, j1 = (i + 1) % nx, (j + 1) % ny
    flat = field.ravel()
    a = flat[i * ny + j] * (1 - fy) + flat[i * ny + j1] * fy
    b = flat[i1 * ny + j] * (1 - fy) + flat[i1 * ny + j1] * fy
    return a * (1 - fx) + b * fx


def smear(field: np.ndarray, vx: np.ndarray, vy: np.ndarray, length: float) -> np.ndarray:
    """Drag every value of ``field`` along a flow, fading out over ``length`` cells.

    This is line integral convolution (Cabral and Leedom, SIGGRAPH 1993) with a one-sided
    exponential kernel. Each pass doubles the distance covered, so long streaks cost a few passes.
    """
    nx, ny = field.shape
    gx, gy = np.meshgrid(np.arange(nx, dtype=np.float32), np.arange(ny, dtype=np.float32), indexing="ij")
    dx, dy = vx.astype(np.float32), vy.astype(np.float32)
    out, step, total = field.astype(np.float32), 1.0, 1.0
    while step < 3.0 * length:
        keep = math.exp(-step / length)
        px, py = gx + dx, gy + dy
        out = out + keep * _bilinear(out, px, py)
        dx, dy = dx + _bilinear(dx, px, py), dy + _bilinear(dy, px, py)
        total *= 1.0 + keep
        step *= 2.0
    return out / total


def cirrus_cloud(size, resolution: int, seed: int, *, coverage: float = 0.45, streak_length: float = 5000.0,
                 wind_azimuth: float = 80.0, curl: float = 0.5, wispiness: float = 0.7) -> tuple[np.ndarray, Grid]:
    """Density of high ice cloud: thin fibers drawn out by the wind, in patches.

    Ice crystals fall out of small generating heads and are combed into long trails by wind shear.
    Here a sparse field of heads is smeared along a gently curving flow. ``size`` is width, depth
    and thickness in meters. The sheet fades out before the edge of the grid.
    """
    rng = np.random.default_rng([seed, 13])
    w, d, h = (float(v) for v in size)
    voxel = max(w, d) / resolution
    nx, ny = int(math.ceil(w / voxel)), int(math.ceil(d / voxel))
    nz = max(5, int(round(h / voxel)))
    grid = Grid(np.array([-w / 2, -d / 2, 0.0], np.float32), voxel, (nx, ny, nz))
    flat = Grid(np.array([-w / 2, -d / 2, 0.0], np.float32), voxel, (nx, ny, 1))
    pts = flat.points(np.arange(nx * ny))

    def noise(cell: float, octaves: int, gain: float = 0.5) -> np.ndarray:
        return perlin_fbm(pts, cell, octaves, rng, gain=gain).reshape(nx, ny)

    span = min(w, d)
    turn = math.radians(wind_azimuth) + curl * (0.55 * noise(0.45 * span, 2) + 0.22 * noise(0.12 * span, 2))
    # Trails point back upwind, so each head sits at the downwind end of its streak.
    vx, vy = -np.sin(turn), -np.cos(turn)
    length = streak_length / voxel
    patches = noise(0.30 * span, 4, 0.55)
    patches = smoothstep(patches, float(np.quantile(patches, 1.0 - coverage)) - 0.5,
                         float(np.quantile(patches, 1.0 - 0.35 * coverage)) + 0.5)
    fine = np.clip(rng.standard_normal((nx, ny)).astype(np.float32), 0.0, None) ** 3
    heads = np.clip(noise(0.035 * span, 4, 0.6) - 0.5, 0.0, None)
    streaks = smear((fine * 0.5 + 0.8 * noise(6 * voxel, 2).clip(0) ** 2) * heads * patches, vx, vy, length)
    streaks /= np.quantile(streaks, 0.98)
    broad = smear(heads * patches, vx, vy, 0.6 * length)
    broad /= np.quantile(broad, 0.98)
    sheet = wispiness * streaks ** 1.1 + (1.0 - wispiness) * broad
    x, y = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny), indexing="ij")
    sheet *= 1.0 - smoothstep(np.sqrt(x * x + y * y).astype(np.float32), 0.72, 0.98)

    # Give the sheet some depth: a soft vertical profile whose middle rises and falls.
    middle = 0.5 + 0.16 * np.clip(noise(0.2 * span, 3), -1.5, 1.5)
    level = (np.arange(nz, dtype=np.float32) + 0.5) / nz
    profile = np.exp(-(((level[None, None, :] - middle[..., None]) / 0.17) ** 2))
    density = (np.clip(sheet, 0.0, 2.0)[..., None] * profile).astype(np.float32)
    density[density < 4e-3] = 0.0
    return trim(density, grid)


# ------------------------------------------------------------------------------ cloud fields


def scatter_field(area, coverage: float, width_range, seed: int, *, clumping: float = 0.4,
                  keep_clear: float = 0.0) -> np.ndarray:
    """Positions and widths of the clouds in a cumulus field, rows of x, y, width.

    Widths follow the power law found in cumulus populations, number per width proportional to
    width to the power -1.7 (Neggers, Jonker and Siebesma, "Size statistics of cumulus cloud
    populations in large-eddy simulations", J. Atmos. Sci. 2003). Clouds are added until they
    shade ``coverage`` of the area. ``clumping`` gathers them into groups with clear lanes between.
    ``keep_clear`` is the radius around the origin left without clouds.
    """
    rng = np.random.default_rng([seed, 17])
    w, d = float(area[0]), float(area[1])
    lo, hi = (float(v) for v in width_range)
    goal = coverage * w * d
    # Real outlines fill about 0.62 of the square around them.
    p = 1.0 - 1.7
    widths, shaded = [], 0.0
    while shaded < goal and len(widths) < 4000:
        width = (lo ** p + rng.random() * (hi ** p - lo ** p)) ** (1.0 / p)
        widths.append(width)
        shaded += 0.62 * width * width
    widths = np.sort(np.array(widths))[::-1]

    group = perlin_tile(48, 4, seed)[:, :, 7]
    placed = np.zeros((len(widths), 3), np.float32)
    count, tries = 0, 40
    per_meter = 48.0 / 4 / (5.0 * hi)               # groups are about five large clouds across
    for width in widths:
        xy = (rng.random((tries, 2)) - 0.5) * (w, d)
        taken = placed[:count]
        gap = np.hypot(xy[:, :1] - taken[:, 0], xy[:, 1:] - taken[:, 1]) - 0.5 * (width + taken[:, 2])
        gap = gap.min(axis=1) if count else np.full(tries, 1e9)
        crowd = _bilinear(group, xy[:, 0] * per_meter, xy[:, 1] * per_meter)
        # Gumbel noise turns "take the best" into a random draw weighted by the exponential of the score.
        score = 2.5 * clumping * crowd + 14.0 * np.minimum(gap / width - 0.05, 0.0) + rng.gumbel(size=tries)
        score[np.hypot(xy[:, 0], xy[:, 1]) < keep_clear + 0.5 * width] = -np.inf
        best = int(np.argmax(score))
        if np.isfinite(score[best]) and gap[best] > -0.12 * width:
            placed[count] = (*xy[best], width)
            count += 1
    return placed[:count]


def turned_copy(density: np.ndarray, grid: Grid, voxel: float, center, turn: float,
                scale) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Resample a cloud, turned by ``turn`` radians about z and scaled per axis, onto a wider lattice.

    The lattice has a point at the world origin and a spacing of ``voxel``. Returns the block of
    density and the lattice index of its first point.
    """
    hi = grid.origin + grid.voxel * (np.array(grid.shape) - 1)
    c, s = math.cos(turn), math.sin(turn)
    sx, sy, sz = scale
    corners = np.array([(x * sx, y * sy) for x in (grid.origin[0], hi[0]) for y in (grid.origin[1], hi[1])])
    world = np.stack([corners[:, 0] * c - corners[:, 1] * s, corners[:, 0] * s + corners[:, 1] * c], axis=1)
    lo3 = np.array([*(world.min(0) + center[:2]), grid.origin[2] * sz + center[2]])
    hi3 = np.array([*(world.max(0) + center[:2]), hi[2] * sz + center[2]])
    first = np.floor(lo3 / voxel).astype(int)
    shape = tuple(int(v) for v in np.ceil(hi3 / voxel).astype(int) - first + 1)
    x, y, z = (np.float32(voxel) * (first[i] + np.arange(shape[i], dtype=np.float32)) - np.float32(center[i])
               for i in range(3))
    u = (x[:, None] * c + y[None, :] * s) / sx
    v = (-x[:, None] * s + y[None, :] * c) / sy
    qx = (np.broadcast_to(u[..., None], shape).ravel() - grid.origin[0]) / grid.voxel
    qy = (np.broadcast_to(v[..., None], shape).ravel() - grid.origin[1]) / grid.voxel
    qz = (np.broadcast_to((z / sz)[None, None, :], shape).ravel() - grid.origin[2]) / grid.voxel
    n = grid.shape
    inside = np.flatnonzero((qx >= 0) & (qx < n[0] - 1) & (qy >= 0) & (qy < n[1] - 1) & (qz >= 0) & (qz < n[2] - 1))
    out = np.zeros(int(np.prod(shape)), np.float32)
    out[inside] = _trilinear(density, qx[inside], qy[inside], qz[inside])
    return out.reshape(shape), tuple(int(v) for v in first)
