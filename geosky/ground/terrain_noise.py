"""Vectorized gradient noise in two and three dimensions, plus the fractal sums built from it.

Everything takes and returns numpy arrays of any shape and is deterministic for a given seed.
The lattice noise follows Perlin, "Improving Noise" (SIGGRAPH 2002): random gradients on an
integer lattice, blended with the quintic fade curve. Values lie roughly in -1..1 with a
standard deviation near 0.35.
"""

from __future__ import annotations

import numpy as np

from .. import native

_TABLE_SIZE = 4096
_MASK = _TABLE_SIZE - 1
_tables: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _table(seed: int, dims: int) -> tuple[np.ndarray, np.ndarray]:
    """Permutation and unit gradients for one seed, cached."""
    key = (int(seed), dims)
    made = _tables.get(key)            # held here, because another thread may empty the cache at any time
    if made is None:
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, dims, 7919])
        perm = rng.permutation(_TABLE_SIZE).astype(np.int32)
        if dims == 2:
            angle = rng.uniform(0.0, 2.0 * np.pi, _TABLE_SIZE)
            grad = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        else:
            grad = rng.normal(size=(_TABLE_SIZE, 3))
            grad /= np.linalg.norm(grad, axis=1, keepdims=True)
        if len(_tables) > 256:
            _tables.clear()
        made = _tables[key] = (perm, grad.astype(np.float32))
    return made


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def noise2(x, y, seed: int = 0) -> np.ndarray:
    """Gradient noise at points ``(x, y)``, with a lattice spacing of 1."""
    perm, grad = _table(seed, 2)
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if native.core and x.ndim:
        return native.core.noise2(*np.broadcast_arrays(x, y), perm, grad)
    gx_all, gy_all = grad[:, 0], grad[:, 1]
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = (x - xi).astype(np.float32), (y - yi).astype(np.float32)
    xi, yi = xi.astype(np.int64), yi.astype(np.int64)
    u, v = _fade(fx), _fade(fy)
    row0, row1 = perm[xi & _MASK], perm[(xi + 1) & _MASK]

    def corner(row, dy):
        idx = perm[(row + yi + dy) & _MASK]
        return gx_all[idx], gy_all[idx]

    gx, gy = corner(row0, 0)
    n00 = gx * fx + gy * fy
    gx, gy = corner(row0, 1)
    n01 = gx * fx + gy * (fy - 1.0)
    gx, gy = corner(row1, 0)
    n10 = gx * (fx - 1.0) + gy * fy
    gx, gy = corner(row1, 1)
    n11 = gx * (fx - 1.0) + gy * (fy - 1.0)
    left = n00 + v * (n01 - n00)
    right = n10 + v * (n11 - n10)
    return (left + u * (right - left)) * 1.5


def hash2(i, j, seed: int = 0, salt: int = 0) -> np.ndarray:
    """A number from 0 to 1 that belongs to the lattice cell of whole numbers ``(i, j)``, and another one for every ``salt``."""
    h = (np.asarray(i, np.int64) * 374761393 + np.asarray(j, np.int64) * 668265263 + (int(seed) & 0xFFFFFF) * 2147483647 + salt * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 2246822519) & 0xFFFFFFFF
    return ((h ^ (h >> 13)) & 0xFFFFFF) / float(0x1000000)


def noise3(p: np.ndarray, seed: int = 0, channels: int = 0) -> np.ndarray:
    """Gradient noise at points ``p`` of shape ``(..., 3)``, with a lattice spacing of 1.

    With ``channels`` above 0, returns that many independent values per point on a last axis,
    which costs much less than as many separate calls.
    """
    perm, grad = _table(seed, 3)
    p = np.asarray(p, np.float32)
    if native.core and p.ndim > 1:
        return native.core.noise3(p, perm, grad, channels)
    cell = np.floor(p)
    f = p - cell
    c = cell.astype(np.int64)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    u, v, w = _fade(fx), _fade(fy), _fade(fz)
    cx, cy, cz = c[..., 0], c[..., 1], c[..., 2]
    count = max(channels, 1)
    gx, gy, gz = (np.ascontiguousarray(grad[:, k]) for k in range(3))
    planes = [[None, None] for _ in range(count)]
    for dx in (0, 1):
        px = perm.take((cx + dx) & _MASK)
        rows = [[None, None] for _ in range(count)]
        for dy in (0, 1):
            pxy = perm.take((px + cy + dy) & _MASK)
            ends = [[None, None] for _ in range(count)]
            for dz in (0, 1):
                index = perm.take((pxy + cz + dz) & _MASK)
                for k in range(count):
                    i = index if k == 0 else (index + 977 * k) & _MASK
                    ends[k][dz] = gx.take(i) * (fx - dx) + gy.take(i) * (fy - dy) + gz.take(i) * (fz - dz)
            for k in range(count):
                rows[k][dy] = ends[k][0] + w * (ends[k][1] - ends[k][0])
        for k in range(count):
            planes[k][dx] = rows[k][0] + v * (rows[k][1] - rows[k][0])
    out = [(planes[k][0] + u * (planes[k][1] - planes[k][0])) * 1.5 for k in range(count)]
    return np.stack(out, axis=-1) if channels else out[0]


def scars3(p: np.ndarray, seed: int = 0, tilt: float = 0.8) -> np.ndarray:
    """Scalloped cells with crisp ridges between them, about 0..1, zero in the middle of a cell.

    Each cell is a shallow bowl tipped its own way; the value is the lowest bowl at each point.
    Subtracted from a distance field it leaves the scars of flakes struck off a stone. The
    search covers the eight nearest cells, as in the cellular basis of Worley (SIGGRAPH 1996).
    """
    perm, grad = _table(seed, 3)
    p = np.asarray(p, np.float32)
    if native.core and p.ndim > 1 and type(tilt) is float:
        return native.core.scars3(p, perm, grad, tilt)
    offsets = grad * 0.34
    base = np.floor(p - 0.5)
    c = base.astype(np.int64)
    best = None
    for dx in (0, 1):
        px = perm.take((c[..., 0] + dx) & _MASK)
        for dy in (0, 1):
            pxy = perm.take((px + c[..., 1] + dy) & _MASK)
            for dz in (0, 1):
                index = perm.take((pxy + c[..., 2] + dz) & _MASK)
                other = (index + 1531) & _MASK
                total = 0.55 * offsets[:, 0].take((index + 331) & _MASK)
                for k, step in enumerate((dx, dy, dz)):
                    r = p[..., k] - base[..., k] - step - 0.5 - offsets[:, k].take(index)
                    total = total + r * (r + tilt * grad[:, k].take(other))
                best = total if best is None else np.minimum(best, total)
    return best


def _layered2(kind: int, x, y, seed: int, octaves: int, gain: float, lacunarity: float) -> np.ndarray | None:
    """The sum of octaves in :func:`fbm2` (0), :func:`ridged2` (1) or :func:`billow2` (2) from the compiled core."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if not native.core or not x.ndim or not octaves:
        return None
    rows, amp, freq = [], 1.0, 1.0
    for i in range(octaves):
        rows.append((np.cos(0.65 * i), np.sin(0.65 * i), freq, 17.3 * i, -9.1 * i, amp))
        amp *= gain
        freq *= lacunarity
    perms, grads = zip(*(_table(seed + 31 * i, 2) for i in range(octaves)))
    return native.core.layered2(kind, *np.broadcast_arrays(x, y), np.array(rows), perms, grads)


def fbm2(x, y, seed: int = 0, octaves: int = 6, gain: float = 0.5, lacunarity: float = 2.03) -> np.ndarray:
    """Plain layered noise: each octave is ``lacunarity`` times finer and ``gain`` times weaker."""
    made = _layered2(0, x, y, seed, octaves, gain, lacunarity)
    if made is not None:
        return made
    total, amp, freq = 0.0, 1.0, 1.0
    for i in range(octaves):
        # Each octave is turned and shifted so that the lattices never line up.
        c, s = np.cos(0.65 * i), np.sin(0.65 * i)
        u, v = c * x - s * y, s * x + c * y
        total = total + amp * noise2(u * freq + 17.3 * i, v * freq - 9.1 * i, seed + 31 * i)
        amp *= gain
        freq *= lacunarity
    return total


def ridged2(x, y, seed: int = 0, octaves: int = 6, gain: float = 0.5, lacunarity: float = 2.03) -> np.ndarray:
    """Ridged noise in about 0..1.3: sharp crests where the noise changes sign.

    Fine octaves are weighted by the coarse ones, so crests are rough and valleys stay smooth.
    """
    made = _layered2(1, x, y, seed, octaves, gain, lacunarity)
    if made is not None:
        return made
    total, amp, freq, weight = 0.0, 1.0, 1.0, 1.0
    for i in range(octaves):
        c, s = np.cos(0.65 * i), np.sin(0.65 * i)
        n = noise2((c * x - s * y) * freq + 17.3 * i, (s * x + c * y) * freq - 9.1 * i, seed + 31 * i)
        crest = np.clip(1.0 - np.abs(n) * 1.6, 0.0, 1.0) ** 2
        total = total + amp * crest * weight
        weight = np.clip(crest * 1.6, 0.0, 1.0)
        amp *= gain
        freq *= lacunarity
    return total


def billow2(x, y, seed: int = 0, octaves: int = 5, gain: float = 0.5, lacunarity: float = 2.03) -> np.ndarray:
    """Billowed noise in about 0..1: rounded domes separated by narrow creases."""
    made = _layered2(2, x, y, seed, octaves, gain, lacunarity)
    if made is not None:
        return made
    total, amp, freq = 0.0, 1.0, 1.0
    for i in range(octaves):
        c, s = np.cos(0.65 * i), np.sin(0.65 * i)
        n = noise2((c * x - s * y) * freq + 17.3 * i, (s * x + c * y) * freq - 9.1 * i, seed + 31 * i)
        total = total + amp * np.sqrt(n * n + 0.0025)
        amp *= gain
        freq *= lacunarity
    return total


def warp2(x, y, seed: int = 0, amount: float = 0.3, octaves: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Bend the plane with low-frequency noise, so that features lose their even spacing."""
    dx = fbm2(x + 5.2, y + 1.3, seed + 501, octaves)
    dy = fbm2(x - 3.7, y + 8.1, seed + 907, octaves)
    return x + amount * dx, y + amount * dy


def fbm3(p: np.ndarray, seed: int = 0, octaves: int = 4, gain: float = 0.5, lacunarity: float = 2.03) -> np.ndarray:
    """Layered noise in three dimensions."""
    total, amp, freq = 0.0, 1.0, 1.0
    p = np.asarray(p, np.float32)
    for i in range(octaves):
        shift = np.array([17.3 * i, -9.1 * i, 5.7 * i], np.float32)
        total = total + amp * noise3(p * freq + shift, seed + 31 * i)
        amp *= gain
        freq *= lacunarity
    return total
