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
    {"type": "mesh", "file": "barn.obj", "position": [x, y, z], "rotation": degrees about Z}

``mesh`` is any solid modeled elsewhere, read from a Wavefront OBJ file. ``position`` is where the
origin of the file goes (default 0, 0, 0). More keys, all optional: ``up``, the axis that points up in
the file: "y" (the default, and what most programs write) or "z"; ``scale``, meters per unit of the file
(default 1); ``thickness``, in meters, for models made of single sheets such as a fence, a canopy or a
hollow shell: the surface then counts as a wall this thick (default 0: only what the surface encloses is
solid); ``cell``, the size in meters of the grid the distances are stored on. The grid is built once per
file. Its cells are a hundredth or so of the size of the model, and details smaller than a cell are lost:
give a smaller ``cell`` if they matter.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache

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
    if kind == "mesh":
        at, turn, solid = vec("position", (0.0, 0.0, 0.0)) + off, _turn_about_z(shape), _solid(shape)
        half = float(shape.get("thickness", 0.0)) / 2.0

        def f(p):
            d = solid.distance((p - at) @ turn)
            return np.minimum(d, np.abs(d) - half) if half > 0.0 else d
        return f
    raise ValueError(f"Unknown shape type {kind!r}. Use sphere, ellipsoid, box, cylinder, cone, halfspace or mesh.")


def described(shape: dict) -> dict:
    """A shape in words and numbers that are the same wherever its file lies and change with what is in it."""
    if shape.get("type") != "mesh":
        return shape
    with open(_file_key(shape)[0], "rb") as f:
        return {**shape, "file": hashlib.sha1(f.read()).hexdigest()}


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
    if kind == "mesh":
        verts, half = triangles(shape, offset)[0], float(shape.get("thickness", 0.0)) / 2.0
        return verts.min(axis=0) - half, verts.max(axis=0) + half
    return None


# --------------------------------------------------------------------------- solids read from a file

#: about how many cells the grid of a mesh gets when no ``cell`` is given
GRID_CELLS = 1_000_000
#: cells this close to the surface, counted in cells, look for their closest point on every triangle nearby
BAND = 1


def triangles(shape: dict, offset=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """The surface of a ``mesh`` shape where it stands in the scene: corners (n, 3) and triangles (m, 3)."""
    verts, faces = _read_obj(*_file_key(shape))
    at = np.resize(np.r_[np.asarray(shape.get("position", (0.0, 0.0, 0.0)), dtype=np.float64), 0.0], 3)
    return verts @ _turn_about_z(shape).T + at + np.asarray(offset, dtype=np.float64), faces


def _turn_about_z(shape: dict) -> np.ndarray:
    a = np.radians(float(shape.get("rotation", 0.0)))
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _file_key(shape: dict) -> tuple:
    """What a read of the file depends on, so that it is read again only when one of these has changed."""
    path = shape.get("file")
    if not path:
        raise ValueError("shape 'mesh' needs 'file', the path of an OBJ file")
    up, scale = str(shape.get("up", "y")).lower(), float(shape.get("scale", 1.0))
    if up not in ("y", "z"):
        raise ValueError(f"shape 'mesh': up is 'y' or 'z', not {shape['up']!r}")
    if scale <= 0.0:
        raise ValueError(f"shape 'mesh': scale must be above 0, not {scale}")
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise ValueError(f"shape 'mesh': file {path} not found")
    return path, os.path.getmtime(path), up, scale


def _solid(shape: dict) -> "_MeshSolid":
    cell = shape.get("cell")
    return _grid(*_file_key(shape), None if cell is None else float(cell))


@lru_cache(maxsize=16)
def _grid(path: str, changed: float, up: str, scale: float, cell: float | None) -> "_MeshSolid":
    return _MeshSolid(*_read_obj(path, changed, up, scale), cell)


@lru_cache(maxsize=16)
def _read_obj(path: str, changed: float, up: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Corners and triangles of an OBJ file in meters with +Z up. Larger faces are split into triangles."""
    verts, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for number, line in enumerate(f, 1):
            word = line.split()
            try:
                if word[:1] == ["v"]:
                    verts.append((float(word[1]), float(word[2]), float(word[3])))
                elif word[:1] == ["f"]:
                    corner = [int(w.split("/")[0]) for w in word[1:]]
                    # corners count from 1, or backward from the last one read when negative
                    corner = [c - 1 if c > 0 else len(verts) + c for c in corner]
                    faces += [(corner[0], corner[i], corner[i + 1]) for i in range(1, len(corner) - 1)]
            except (ValueError, IndexError):
                raise ValueError(f"shape 'mesh': {path} line {number} is not valid OBJ: {line.strip()[:60]!r}") from None
    if not faces:
        raise ValueError(f"shape 'mesh': {path} holds no faces")
    v, t = np.asarray(verts, dtype=np.float64).reshape(-1, 3), np.asarray(faces, dtype=np.int64)
    if t.min() < 0 or t.max() >= len(v):
        raise ValueError(f"shape 'mesh': {path} has a face that names a corner it does not hold")
    if up == "y":
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
    return v * scale, t


def _index_boxes(lo: np.ndarray, hi: np.ndarray, budget: int = 2_000_000):
    """Every grid index in the box ``lo`` to ``hi`` (inclusive) of each triangle, a batch at a time, as
    ``(triangle, indices)``."""
    size = np.maximum(hi - lo + 1, 0)
    total = size.prod(axis=1)
    batch = np.cumsum(total) // budget
    for b in np.unique(batch[total > 0]):
        tri = np.nonzero((batch == b) & (total > 0))[0]
        n = total[tri]
        owner = np.repeat(tri, n)
        left = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        index = []
        for k in range(lo.shape[1] - 1, -1, -1):
            left, here = np.divmod(left, size[owner, k])
            index.append(here + lo[owner, k])
        yield owner, np.stack(index[::-1], axis=1)


def _closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The point of each triangle closest to the matching point of ``p``."""
    best, least = a.copy(), np.full(len(p), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        edge = v - u
        t = np.clip(((p - u) * edge).sum(axis=1) / np.maximum((edge * edge).sum(axis=1), 1e-30), 0.0, 1.0)
        q = u + t[:, None] * edge
        far = ((p - q) ** 2).sum(axis=1)
        best = np.where((far < least)[:, None], q, best)
        least = np.minimum(far, least)
    # where the foot of the perpendicular falls inside the triangle, it is closer than any edge
    n = np.cross(b - a, c - a)
    nn = (n * n).sum(axis=1)
    foot = p - (((p - a) * n).sum(axis=1) / np.maximum(nn, 1e-30))[:, None] * n
    within = nn > 1e-24
    for u, v in ((a, b), (b, c), (c, a)):
        within &= (np.cross(v - u, foot - u) * n).sum(axis=1) >= 0.0
    return np.where(within[:, None], foot, best)


class _MeshSolid:
    """A closed surface as a grid of signed distances.

    A cell is inside when most of six rays along the axes say so, which also settles models with a
    side missing, such as a house without a floor. Along a ray the surface is counted by the way it
    faces, so parts that overlap stay solid, and where that does not add up, by the number of times it is
    crossed. Distances come from the closest point of the surface, found directly near it and handed on
    from cell to cell farther away (Danielsson 1980, Computer Graphics and Image Processing 14).
    """

    def __init__(self, verts: np.ndarray, faces: np.ndarray, cell: float | None = None):
        tri = verts[faces]
        lo, hi = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
        margin = 0.05 * float((hi - lo).max())
        room = hi - lo + 2.0 * margin
        least = float((room.prod() / GRID_CELLS) ** (1.0 / 3.0))
        # a cell given by hand may be finer, up to 16 times as many cells
        self.cell = h = max(least if cell is None else cell, least / 16.0 ** (1.0 / 3.0), 1e-3)
        self.shape = np.ceil(room / h).astype(np.int64) + 2 * BAND
        # The grid is shifted a little, by a different amount along each axis, so that no ray runs
        # exactly along an edge between two triangles.
        self.lo = lo - margin - BAND * h - h * np.array([0.0137, 0.0211, 0.0173])
        centers = [self.lo[k] + (np.arange(self.shape[k]) + 0.5) * h for k in range(3)]
        closest = self._closest(tri, centers)
        d2 = sum((closest[..., k] - centers[k].reshape([-1 if j == k else 1 for j in range(3)])) ** 2 for k in range(3))
        self.closest = closest.reshape(-1, 3)
        self.signed = np.where(self._votes(tri) > 3, -1.0, 1.0).ravel() * np.sqrt(d2).ravel()

    def _closest(self, tri: np.ndarray, centers: list) -> np.ndarray:
        """The point of the surface closest to the center of every cell."""
        shape, h = self.shape, self.cell
        point = np.full((int(shape.prod()), 3), np.inf)
        least = np.full(len(point), np.inf)
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        first = np.floor((tri.min(axis=1) - self.lo) / h).astype(np.int64) - BAND
        last = np.floor((tri.max(axis=1) - self.lo) / h).astype(np.int64) + BAND
        for t, ijk in _index_boxes(np.maximum(first, 0), np.minimum(last, shape - 1)):
            p = np.stack([centers[k][ijk[:, k]] for k in range(3)], axis=1)
            near = np.abs(((p - tri[t, 0]) * normal[t]).sum(axis=1)) < (BAND + 0.5) * h
            t, p, cell = t[near], p[near], np.ravel_multi_index(ijk[near].T, shape)
            q = _closest_on_triangles(p, *tri[t].transpose(1, 0, 2))
            d2 = ((p - q) ** 2).sum(axis=1)
            np.minimum.at(least, cell, d2)
            won = d2 <= least[cell]
            point[cell[won]] = q[won]
        point, least = point.reshape(*shape, 3), least.reshape(shape)
        for _ in range(2):
            for axis in range(3):
                planes, far = np.moveaxis(point, axis, 0), np.moveaxis(least, axis, 0)
                b, c = (centers[k] for k in range(3) if k != axis)
                rows = [(i, i - 1) for i in range(1, shape[axis])] + [(i, i + 1) for i in range(shape[axis] - 2, -1, -1)]
                others = [k for k in range(3) if k != axis]
                for here, there in rows:
                    q = planes[there]
                    d2 = ((q[..., axis] - centers[axis][here]) ** 2 + (q[..., others[0]] - b[:, None]) ** 2
                          + (q[..., others[1]] - c[None, :]) ** 2)
                    closer = d2 < far[here]
                    planes[here][closer] = q[closer]
                    far[here][closer] = d2[closer]
        return point

    def _votes(self, tri: np.ndarray) -> np.ndarray:
        """How many of six rays (both ways along each axis) find the center of each cell inside."""
        votes = np.zeros(self.shape, dtype=np.int8)
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for axis in range(3):
            b, c = (axis + 1) % 3, (axis + 2) % 3
            crossed = np.zeros((self.shape[b], self.shape[c], self.shape[axis] + 1), dtype=np.int32)
            facing = np.zeros_like(crossed)
            at = (tri - self.lo) / self.cell - 0.5       # in cells, with centers on whole numbers
            flat = at[:, :, [b, c]]
            first, last = np.ceil(flat.min(axis=1)).astype(np.int64), np.floor(flat.max(axis=1)).astype(np.int64)
            limit = np.array([self.shape[b], self.shape[c]]) - 1
            last = np.where((np.abs(normal[:, axis]) < 1e-12 * np.abs(normal).max(axis=1))[:, None], first - 1, np.minimum(last, limit))
            for t, ij in _index_boxes(np.maximum(first, 0), last):
                p, q = ij.astype(np.float64), flat[t]
                turn = np.sign(normal[t, axis])
                weight = []
                for k in range(3):
                    u, v = q[:, (k + 1) % 3], q[:, (k + 2) % 3]
                    weight.append(((v[:, 0] - u[:, 0]) * (p[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (p[:, 0] - u[:, 0])) * turn)
                weight = np.stack(weight, axis=1)
                hit = (weight >= 0.0).all(axis=1) & (weight.sum(axis=1) > 0.0)
                t, ij, weight = t[hit], ij[hit], weight[hit]
                depth = (weight * at[t][:, :, axis]).sum(axis=1) / weight.sum(axis=1)
                k = np.clip(np.ceil(depth), 0, self.shape[axis]).astype(np.int64)
                np.add.at(crossed, (ij[:, 0], ij[:, 1], k), 1)
                np.add.at(facing, (ij[:, 0], ij[:, 1], k), np.sign(normal[t, axis]).astype(np.int32))
            below = np.cumsum(crossed, axis=2)
            wound = np.cumsum(facing, axis=2)
            adds_up = wound[:, :, -1:] == 0
            up = np.where(adds_up, wound != 0, below % 2 == 1)[:, :, :-1]
            down = np.where(adds_up, wound != 0, (below[:, :, -1:] - below) % 2 == 1)[:, :, :-1]
            votes += np.moveaxis(up.astype(np.int8) + down, (0, 1, 2), (b, c, axis))
        return votes

    def distance(self, p: np.ndarray) -> np.ndarray:
        """Signed distance at each point: read between cells on the grid. Off the grid, the distance to the
        closest point of the surface that the cells at the rim of the grid know of."""
        g = (p - self.lo) / self.cell - 0.5
        on = ((g >= 0.0) & (g <= self.shape - 1.001)).all(axis=1)
        out = np.empty(len(p))
        step = np.array([self.shape[1] * self.shape[2], self.shape[2], 1])
        if on.any():
            q = g[on]
            i = q.astype(np.int64)
            w = q - i
            base = i @ step
            total = np.zeros(len(q))
            for corner in range(8):
                bit = np.array([corner >> 2 & 1, corner >> 1 & 1, corner & 1])
                total += np.where(bit, w, 1.0 - w).prod(axis=1) * self.signed[base + bit @ step]
            out[on] = total
        if not on.all():
            q, look, far = g[~on], g[~on], np.full(int((~on).sum()), np.inf)
            for _ in range(3):
                look = np.clip(look, 0, self.shape - 1)
                found = self.closest[np.rint(look).astype(np.int64) @ step]
                far = np.minimum(far, np.linalg.norm(p[~on] - found, axis=1))
                # look again where the line from the point to what was found comes onto the grid
                end = (found - self.lo) / self.cell - 0.5
                along = np.where(q < 0, -q, np.where(q > self.shape - 1, self.shape - 1 - q, 0.0)) / np.where(end == q, 1.0, end - q)
                look = q + np.clip(along.max(axis=1), 0.0, 1.0)[:, None] * (end - q)
            out[~on] = far
        return out
