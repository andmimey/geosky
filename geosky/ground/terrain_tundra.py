"""The shapes of frozen ground: a net of frost cracks with raised rims, and hummocks. Pure numpy.

Where the ground stays frozen below, it shrinks and cracks in the cold of winter. Ice grows in the cracks from year to year and pushes the soil
beside them up, so the land is divided into cells some ten to twenty meters across, each with a low wet middle inside a dry rim.
"""

from __future__ import annotations

import numpy as np

from .terrain_noise import fbm2, hash2, noise2
from .terrain_shape import smoothstep


def cells(u, v, seed: int, spread: float = 0.8, reach: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cells around scattered points, about one unit across: the distance to the nearest point, the distance to the
    nearest wall between two cells, and the two whole numbers that name the cell."""
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    around = [(a, b) for a in range(-reach, reach + 1) for b in range(-reach, reach + 1)]
    near = np.full(u.shape, np.inf)
    px, py, ci, cj = (np.zeros(u.shape) for _ in range(4))
    places = []
    for a, b in around:
        i, j = iu + a, iv + b
        x = i + 0.5 + spread * (hash2(i, j, seed, 1) - 0.5) - u
        y = j + 0.5 + spread * (hash2(i, j, seed, 2) - 0.5) - v
        d = x * x + y * y
        closer = d < near
        near = np.where(closer, d, near)
        px, py, ci, cj = np.where(closer, x, px), np.where(closer, y, py), np.where(closer, i, ci), np.where(closer, j, cj)
        places.append((x, y))
    wall = np.full(u.shape, np.inf)
    for x, y in places:
        dx, dy = x - px, y - py
        gap = np.hypot(dx, dy)
        other = gap > 1e-9
        half = np.where(other, (0.5 * (x + px) * dx + 0.5 * (y + py) * dy) / np.where(other, gap, 1.0), np.inf)
        wall = np.minimum(wall, half)
    return np.sqrt(near), wall, ci.astype(np.int64), cj.astype(np.int64)


def tundra(x, y, cell, p, seed: int) -> tuple[np.ndarray, dict]:
    """Height to add to the wide land for tundra, and its layers: ``moist`` (1 where water stands or lies just below the ground) and
    ``raised`` (1 on dry rims and the tops of hummocks)."""
    fs = p.feature_size
    # The stage lies on a low rise, dry underfoot and with a view.
    here = 0.42 - float(fbm2(np.zeros(1), np.zeros(1), seed + 1601, 3, gain=0.42)[0])
    broad = fbm2(x / fs, y / fs, seed + 1601, 3, gain=0.42) + here * np.exp(-(x * x + y * y) / (0.22 * fs) ** 2)
    z = p.relief * 0.8 * broad
    moist = 0.42 - 0.75 * broad
    raised = np.zeros(np.shape(x))
    size = p.polygon_size
    keep = smoothstep(0.2, 0.45, 0.35 * size / cell)
    if p.polygons > 0.0 and np.any(keep > 0.0):
        # The net is bent, so that cracks are not ruled lines, and it fades out on the higher, better drained ground.
        bu = x / size + 0.16 * fbm2(x / (0.9 * size), y / (0.9 * size), seed + 1611, 2)
        bv = y / size + 0.16 * fbm2(x / (0.9 * size) + 9.0, y / (0.9 * size), seed + 1612, 2)
        _, wall, i, j = cells(bu, bv, seed + 1613)
        wall = wall * size
        deep = 0.35 + 1.0 * hash2(i, j, seed, 5)                              # how far each middle has sunk
        clear = np.clip(0.75 - 0.9 * broad + 0.5 * noise2(x / (3.1 * size), y / (3.1 * size), seed + 1614), 0.0, 1.0) * p.polygons * keep
        across = 0.115 * size                                                  # from the crack to the top of the rim
        ragged = across * (1.0 + 0.35 * noise2(x / (0.30 * size), y / (0.30 * size), seed + 1615))
        trough = np.exp(-((wall / (0.42 * across)) ** 2))
        rim = np.exp(-(((wall - ragged) / (0.62 * across)) ** 2))
        middle = smoothstep(1.1, 2.4, wall / ragged)
        z = z + clear * (0.20 * rim - 0.26 * trough - 0.22 * deep * middle)
        moist = moist + clear * (0.55 * deep * middle + 0.42 * trough - 0.55 * rim)
        raised = raised + clear * rim
    if p.hummocks > 0.0:
        for k, (wide, tall) in enumerate(((0.95, 1.0), (0.40, 0.45))):
            keep = smoothstep(0.18, 0.42, wide / (3.0 * cell))
            if not np.any(keep > 0.0):
                continue
            bu = x / wide + 0.25 * noise2(x / (1.7 * wide), y / (1.7 * wide), seed + 1621 + k)
            bv = y / wide + 0.25 * noise2(x / (1.7 * wide) + 5.0, y / (1.7 * wide), seed + 1631 + k)
            middle, wall, i, j = cells(bu, bv, seed + 1641 + k)
            top = 0.35 + 0.65 * hash2(i, j, seed, 7)
            dome = smoothstep(0.0, 0.34, wall) * np.clip(1.0 - 0.9 * middle * middle, 0.0, 1.0) * top
            where = np.clip(0.75 + 0.8 * noise2(x / 23.0, y / 23.0, seed + 1651 + k) - 0.55 * np.clip(moist - 0.55, 0.0, 1.0), 0.15, 1.0)
            z = z + keep * p.hummocks * tall * 0.30 * where * (dome - 0.35)
            moist = moist - keep * p.hummocks * tall * 0.45 * where * (dome - 0.42)
            raised = raised + keep * p.hummocks * tall * 0.75 * where * dome
    return z, {"moist": np.clip(moist, 0.0, 1.0).astype(np.float32), "raised": np.clip(raised, 0.0, 1.0).astype(np.float32)}
