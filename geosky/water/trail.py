"""What a drop leaves behind: a wet trail on the surface it ran over.

:func:`trail_map` draws the way on the flat map of a surface, bark laid open for example, as two pictures: how wet each place
gets, and how far along the way it lies. With the second one the trail can be shown up to any point:
all that is nearer to the start than the drop is wet. ``geosky.wet.wet`` puts the maps into a material.
:func:`trail_on_points` does the same for the points of a mesh, for a rock.

A trail is wider where the water was slow, since the same flow then needs more room (the cube root is that of a
film on a slope, whose speed grows with the square of its depth). It has soft edges, because water creeps into the
pores beside it, and an uneven outline. It follows the relief: water seeps sideways along a furrow's floor, and
climbs its walls only a little.
"""

from __future__ import annotations

import numpy as np

from ..ground.terrain_noise import noise2
from .path import along


def half_widths(run: np.ndarray, seconds: np.ndarray | None, width: float, uneven: float = 0.25, seed: int = 0) -> np.ndarray:
    """Half the width of the trail at each point of a way: ``width`` in meters where the water ran at its usual speed."""
    half = np.full(len(run), 0.5 * width)
    if seconds is not None and len(run) > 2:
        speed = np.gradient(run, np.maximum.accumulate(seconds + 1e-9 * np.arange(len(run))))
        speed = np.maximum(speed, 1e-3 * np.median(speed) + 1e-9)
        # a drop's pace changes from grain to grain, its trail does not
        steps = max(1, int(round(width / max(run[-1] / (len(run) - 1), 1e-9))))
        kernel = np.ones(2 * steps + 1) / (2 * steps + 1)
        slow = np.convolve(np.pad(np.median(speed) / speed, steps, mode="edge"), kernel, mode="valid")
        half = half * np.clip(np.cbrt(slow), 0.8, 1.6)
    wave = noise2(run / (1.7 * width), np.full(len(run), 3.7), seed + 41) + 0.5 * noise2(run / (0.5 * width), np.full(len(run), 8.1), seed + 42)
    return half * np.clip(1.0 + uneven * 1.6 * wave, 0.45, 1.8)


def trail_map(line: np.ndarray, shape: tuple[int, int], cell: float, width: float = 0.012, seconds: np.ndarray | None = None,
              run: np.ndarray | None = None, relief: np.ndarray | None = None, climb: float = 0.006, soft: float = 0.45, uneven: float = 0.25, seed: int = 0,
              lag: float = 0.0, window=(0.0, 1.0, 0.0, 1.0)) -> dict:
    """Maps of the trail along ``line``, (n, 2) places in meters from the lower left corner of a flat map.

    ``shape`` is (rows, columns) and ``cell`` the size of a cell in meters. ``seconds``, the time at each point, makes the
    trail wider where the drop was slow. ``run`` is the distance along the way at each point, such as ``Path.along`` in the
    world, which is longer than the flat line; without it the flat line is measured. ``relief`` is the height of the surface in meters: water climbs a
    side no higher than about ``climb``. ``soft`` is the share of the half width over which the edge
    fades. Water takes time to creep sideways: with ``lag``, a place that far from the way is wet only when the drop is ``lag``
    times as far past it, so the trail narrows toward the drop. Returns ``cover`` (0 dry to 1 wet), ``reached`` (meters along the way, in steps of about an eighth of the width) and the ``window`` handed in.
    """
    flat = along(line)
    run = flat if run is None else np.asarray(run, np.float64)
    keep = np.unique(np.searchsorted(flat, np.arange(0.0, flat[-1] + 0.12 * width, 0.12 * width)).clip(0, len(line) - 1))
    half = half_widths(run, seconds, width, uneven, seed)
    rows, columns = shape
    nearest = np.full(shape, np.inf, np.float32)
    reached = np.zeros(shape, np.float32)
    seep = 1.0 + soft
    for k in keep:
        x, y, h = line[k, 0] / cell, line[k, 1] / cell, half[k] / cell
        r = int(np.ceil(seep * h)) + 1
        i0, i1 = max(int(x) - r, 0), min(int(x) + r + 2, columns)
        j0, j1 = max(int(y) - r, 0), min(int(y) + r + 2, rows)
        if i0 >= i1 or j0 >= j1:
            continue
        far = np.hypot((np.arange(i0, i1) - x)[None, :], (np.arange(j0, j1) - y)[:, None]) / h
        if relief is not None:
            here = relief[int(np.clip(round(y), 0, rows - 1)), int(np.clip(round(x), 0, columns - 1))]
            up = np.maximum(relief[j0:j1, i0:i1] - here, 0.0) / climb
            far = np.hypot(far, up * np.minimum(2.0 * far, 1.0))
        part = nearest[j0:j1, i0:i1]
        better = far < part
        part[better] = far[better]
        reached[j0:j1, i0:i1][better] = run[k] + (lag * half[k] * far)[better]
    t = np.clip((1.0 + soft - nearest) / (2.0 * soft), 0.0, 1.0)
    return {"cover": (t * t * (3.0 - 2.0 * t)).astype(np.float32), "reached": reached, "window": tuple(window), "length": float(run[-1])}


def trail_on_points(points: np.ndarray, way: np.ndarray, width: float = 0.02, seconds: np.ndarray | None = None, soft: float = 0.45,
                    uneven: float = 0.25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Wetness (0 to 1) and distance along the way for the points (n, 3) of a mesh beside ``way`` (m, 3)."""
    run = along(way)
    half = half_widths(run, seconds, width, uneven, seed)
    cover, reached = np.zeros(len(points), np.float32), np.zeros(len(points), np.float32)
    lo, hi = way.min(axis=0) - 2.0 * half.max(), way.max(axis=0) + 2.0 * half.max()
    near = np.nonzero(((points >= lo) & (points <= hi)).all(axis=1))[0]
    for k in range(0, len(near), 2000):
        part = near[k:k + 2000]
        far = np.linalg.norm(points[part, None] - way[None], axis=2) / half[None]
        best = far.argmin(axis=1)
        t = np.clip((1.0 + soft - far[np.arange(len(part)), best]) / (2.0 * soft), 0.0, 1.0)
        cover[part], reached[part] = t * t * (3.0 - 2.0 * t), run[best]
    return cover, reached
