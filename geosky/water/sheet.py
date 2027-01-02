"""The mesh that carries a water surface, laid out for one viewpoint. NumPy only.

Water is seen at a flat angle: a few meters in front of the camera fill as much of the picture as the kilometers behind them. So the
points lie on circles around the camera, each a fixed share farther out than the last, close together inside the view and far
apart beside and behind it. Cells that lie on dry land are left out, and the waterline is where the land comes through.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Eye:
    """Where the picture is taken from. ``bearing`` is the compass bearing of the view, ``width`` how wide it is and ``pixel`` how much of it
    one pixel takes, all in degrees."""

    x: float = 0.0
    y: float = 0.0
    z: float = 1.6
    bearing: float = 0.0
    width: float = 360.0
    pixel: float = 0.06


def _rays(eye: Eye, step: float) -> np.ndarray:
    """Bearings in radians of the rays, all the way round."""
    if eye.width >= 300.0:
        return np.radians(np.linspace(0.0, 360.0, int(np.ceil(360.0 / max(step, 0.2))), endpoint=False))
    half = 0.5 * eye.width + 2.0
    inside = np.linspace(-half, half, max(8, int(np.ceil(2.0 * half / step)) + 1))
    outside, gap, angle = [], step, half
    while angle < 180.0:
        gap = min(gap * 1.15, 3.0)
        angle += gap
        outside.append(angle)
    outside = half + (np.array(outside) - half) * (180.0 - half) / (outside[-1] - half)
    return np.radians(eye.bearing + np.concatenate([-outside[:-1][::-1], inside, outside]))


def _circles(eye: Eye, above: float, step: float, reach: float, fine_to: float, closest=None) -> np.ndarray:
    radii, r, share = [0.0], 0.02, np.radians(step)
    while r < reach:
        radii.append(r)
        away = np.hypot(r, above)
        # Waves a few steps long are lost anyway where the view runs flat over the water, and nothing is seen at the camera's own foot.
        grow = share * away * (4.0 if r < 0.5 * above else 1.4 + 2.6 * min(max(r / above - 8.0, 0.0) / 30.0, 1.0))
        if r > fine_to:
            grow *= 1.0 + 12.0 * min(r / fine_to - 1.0, 1.0)      # far waves are lower than a pixel, so only the outline counts
        if closest is not None:
            grow = min(grow, closest(r))
        r += max(grow, 0.012)
    return np.array(radii + [reach])


def lay_out(eye: Eye, level: float, reach: float, fineness: float = 1.0, fine_to: float = 2500.0, closest=None) -> dict[str, np.ndarray]:
    """Points and cells of a sheet of water around ``eye``.

    ``fineness`` 1 gives cells about three pixels wide. ``closest``, if given, tells how far apart two circles may be at most at a distance. Returns ``x``, ``y``, ``spacing`` (meters between neighbors) of the points and
    ``quads``, four corners each, counterclockwise from above.
    """
    step = max(3.0 * eye.pixel / fineness, 0.02)
    angle = _rays(eye, step)
    radius = _circles(eye, max(eye.z - level, 0.3), step, reach, fine_to, closest)[1:]
    rings, rays = radius.size, angle.size
    r = radius[:, None]
    x, y = eye.x + r * np.sin(angle), eye.y + r * np.cos(angle)
    turn = np.diff(np.concatenate([angle, angle[:1] + 2.0 * np.pi]))
    wide = np.maximum(turn, np.roll(turn, 1))
    spacing = np.maximum(np.gradient(radius)[:, None], r * wide)
    i, k = np.arange(rings - 1)[:, None], np.arange(rays)[None, :]
    a, b = i * rays + k, i * rays + (k + 1) % rays
    quads = np.stack([a, b, b + rays, a + rays], axis=-1).reshape(-1, 4)
    # The small hole at the camera's foot is closed with triangles.
    middle = rings * rays
    cap = np.stack([np.full(rays, middle), (np.arange(rays) + 1) % rays, np.arange(rays)], axis=1)
    return {"x": np.append(x.ravel(), eye.x), "y": np.append(y.ravel(), eye.y), "spacing": np.append(spacing.ravel(), spacing[0].min()),
            "quads": quads, "triangles": cap}


def cut(quads: np.ndarray, triangles: np.ndarray, wet: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Leave out every cell with no wet corner. Returns which points are still used, and the sizes and corners of the cells that are left.

    The last array gives each corner's place in the first."""
    quads, triangles = quads[wet[quads].any(axis=1)], triangles[wet[triangles].any(axis=1)]
    corners = np.concatenate([quads.ravel(), triangles.ravel()])
    used, compact = np.unique(corners, return_inverse=True)
    sizes = np.concatenate([np.full(len(quads), 4, np.int32), np.full(len(triangles), 3, np.int32)])
    return used, sizes, corners, compact
