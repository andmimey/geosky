"""Simple solid shapes, described by a dict and evaluated as signed distance functions.

Shapes are used for pruning (keep a tree inside a ball, clear a corridor), for obstacles that
block growth and cast shade (a wall, a building), and for exclusion zones. A signed distance
is negative inside the shape, positive outside, in meters.

    {"type": "sphere", "center": [x, y, z], "radius": r}
    {"type": "ellipsoid", "center": [x, y, z], "radii": [rx, ry, rz]}
    {"type": "box", "center": [x, y, z], "size": [sx, sy, sz], "rotation": degrees about Z}
    {"type": "cylinder", "base": [x, y, z], "radius": r, "height": h}
    {"type": "cone", "base": [x, y, z], "radius": r, "height": h}        # point at the top
    {"type": "halfspace", "point": [x, y, z], "normal": [nx, ny, nz]}   # solid on the side the normal points away from
"""

from __future__ import annotations

import numpy as np


def sdf(shape: dict, offset=(0.0, 0.0, 0.0)):
    """Return ``f(points) -> signed distances`` for a shape dict, shifted by ``offset``."""
    kind = shape.get("type")
    off = np.asarray(offset, dtype=np.float64)

    def vec(key, default=None, n=3):
        v = shape.get(key, default)
        if v is None:
            raise ValueError(f"shape {kind!r} needs {key!r}")
        v = np.asarray(v, dtype=np.float64).ravel()
        if len(v) == 2 and n == 3:
            v = np.r_[v, 0.0]
        return v

    if kind == "sphere":
        c, r = vec("center") + off, float(shape["radius"])
        return lambda p: np.linalg.norm(p - c, axis=1) - r
    if kind == "ellipsoid":
        c, radii = vec("center") + off, vec("radii")

        def f(p):
            q = (p - c) / radii
            k = np.linalg.norm(q, axis=1)
            return (k - 1.0) * radii.min()
        return f
    if kind == "box":
        c, half = vec("center") + off, vec("size") / 2.0
        a = np.radians(float(shape.get("rotation", 0.0)))
        ca, sa = np.cos(a), np.sin(a)

        def f(p):
            d = p - c
            local = np.stack([ca * d[:, 0] + sa * d[:, 1], -sa * d[:, 0] + ca * d[:, 1], d[:, 2]], axis=1)
            q = np.abs(local) - half
            return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
        return f
    if kind == "cylinder":
        b, r, h = vec("base") + off, float(shape["radius"]), float(shape["height"])

        def f(p):
            d = p - b
            dr = np.linalg.norm(d[:, :2], axis=1) - r
            dz = np.maximum(-d[:, 2], d[:, 2] - h)
            outside = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
            return outside + np.minimum(np.maximum(dr, dz), 0.0)
        return f
    if kind == "cone":
        b, r, h = vec("base") + off, float(shape["radius"]), float(shape["height"])
        slope = np.hypot(r, h)

        def f(p):
            d = p - b
            rho = np.linalg.norm(d[:, :2], axis=1)
            side = (rho * h + (d[:, 2] - h) * r) / slope
            return np.maximum(side, -d[:, 2])
        return f
    if kind == "halfspace":
        pt, nrm = vec("point") + off, vec("normal")
        nrm = nrm / np.linalg.norm(nrm)
        return lambda p: (p - pt) @ nrm
    raise ValueError(f"Unknown shape type {kind!r}. Use sphere, ellipsoid, box, cylinder, cone or halfspace.")


def inside(shape: dict, offset=(0.0, 0.0, 0.0)):
    """Return ``f(points) -> bool array`` that is true inside the shape."""
    f = sdf(shape, offset)
    return lambda p: f(p) < 0.0


def bounds(shape: dict, offset=(0.0, 0.0, 0.0)):
    """A loose axis-aligned bounding box (lo, hi) of a shape, or None for unbounded shapes."""
    kind = shape.get("type")
    off = np.asarray(offset, dtype=np.float64)

    def v3(key):
        v = np.asarray(shape[key], dtype=np.float64).ravel()
        return np.r_[v, 0.0] if len(v) == 2 else v

    if kind == "sphere":
        c, r = v3("center") + off, float(shape["radius"])
        return c - r, c + r
    if kind == "ellipsoid":
        c, radii = v3("center") + off, v3("radii")
        return c - radii, c + radii
    if kind == "box":
        c, half = v3("center") + off, v3("size") / 2.0
        reach = np.array([np.hypot(half[0], half[1]), np.hypot(half[0], half[1]), half[2]])
        return c - reach, c + reach
    if kind in ("cylinder", "cone"):
        b, r, h = v3("base") + off, float(shape["radius"]), float(shape["height"])
        return b - np.array([r, r, 0.0]), b + np.array([r, r, h])
    return None
