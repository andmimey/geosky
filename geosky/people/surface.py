"""What the eyes and the hair need to know about a body's surface. NumPy only.

``Figure`` is one person: posed and unposed vertices, faces and named groups. The rest are small tools that work
on any mesh of quads: ``subdivide`` gives the smooth surface Blender's subdivision modifier would, ``level_lines``
draws the lines where a value on the surface is constant (the edge of a lid is one), ``Nearest`` finds near points
without SciPy, and ``Noise`` is a smooth random field.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MM = 0.001


def unit(v):
    """Vectors scaled to length 1; a zero vector stays zero."""
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def step(x, low, high):
    """0 at ``low``, 1 at ``high``, smooth between. ``low`` may be the larger one."""
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def turn_between(a, b):
    """The rotation matrix that takes unit vector ``a`` to ``b`` by the shortest way."""
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-9:
        return np.eye(3)
    x, y, z = v / s
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def fit_sphere(points):
    """Center and radius of the sphere nearest to some points (least squares)."""
    points = np.asarray(points, float)
    at = points.mean(0)
    p = points - at
    x = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
    return x[:3] + at, float(np.sqrt(x[3] + x[:3] @ x[:3]))


def vertex_normals(v, quads):
    """Normals of a quad mesh at its vertices, weighted by area."""
    out = np.zeros_like(v, dtype=float)
    face = np.cross(v[quads[:, 2]] - v[quads[:, 0]], v[quads[:, 3]] - v[quads[:, 1]])
    for k in range(4):
        np.add.at(out, quads[:, k], face)
    return unit(out)


@dataclass
class Figure:
    """One person. ``vertices`` are posed, ``rest`` the same person unposed, both (V, 3) in meters, z up, facing -y.
    ``groups`` maps a name to a mask over the vertices. ``marks`` holds values per vertex that one step leaves for the next."""

    vertices: np.ndarray
    rest: np.ndarray
    quads: np.ndarray
    groups: dict
    marks: dict = field(default_factory=dict)

    @classmethod
    def from_model(cls, model, identity=None, expression=None, rotations=None, translation=None):
        """A person of ``geosky.people.Model``. A pose bends as flesh does (``deform.Deformer``)."""
        from .deform import Deformer
        if rotations is None:
            vertices, _ = model(identity, expression, None, translation)
        else:
            vertices, _ = Deformer(model, identity)(rotations, expression, translation)
        return cls(np.array(vertices, float), np.array(model.shape(identity)[0], float), np.asarray(model.quads),
                   {name: np.asarray(model.group(name)) > 0 for name in model._groups})

    def __getitem__(self, name) -> np.ndarray:
        if name not in self.groups:
            raise KeyError(f"no vertex group {name!r}; there are: {', '.join(sorted(self.groups))}")
        return self.groups[name]

    def faces(self, name) -> np.ndarray:
        """Which quads lie wholly in a group."""
        return self[name][self.quads].all(1)

    def turned(self) -> np.ndarray:
        """The head's rotation from rest to pose, as a matrix R with ``posed = rest @ R``."""
        a, b = self.rest[self["forehead_region"]], self.vertices[self["forehead_region"]]
        u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


# ---------------------------------------------------------------- a smooth surface from a coarse one
def _divide(values, quads):
    n = len(values)
    corner = np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2)            # the four edges of each face, in order
    edges, which, count = np.unique(np.sort(corner, 1), axis=0, return_inverse=True, return_counts=True)
    which = which.reshape(-1, 4)
    middle = values[quads].mean(1)
    half = values[edges].mean(1)
    side = np.zeros((len(edges), values.shape[1]))
    np.add.at(side, which, middle[:, None])
    rim = count != 2
    along = np.where(rim[:, None], half, 0.5 * half + 0.25 * side)
    valence = np.bincount(edges.ravel(), minlength=n)[:, None]
    faces = np.bincount(quads.ravel(), minlength=n)[:, None]
    around, spokes = np.zeros_like(values), np.zeros_like(values)
    np.add.at(around, quads, middle[:, None])
    np.add.at(spokes, edges, half[:, None])
    k = np.maximum(valence, 1)
    moved = (around / np.maximum(faces, 1) + 2 * spokes / k + (k - 3) * values) / k
    on_rim, ends = np.zeros(n, bool), np.zeros_like(values)
    on_rim[edges[rim]] = True
    np.add.at(ends, edges[rim], values[edges[rim][:, ::-1]])
    ends /= np.maximum(np.bincount(edges[rim].ravel(), minlength=n), 1)[:, None]
    moved = np.where(on_rim[:, None], 0.75 * values + 0.25 * ends, moved)
    e, f = n + which, n + len(edges) + np.arange(len(quads))
    new = np.stack([np.stack([quads[:, i], e[:, i], f, e[:, i - 1]], 1) for i in range(4)], 1).reshape(-1, 4)
    return np.concatenate([moved, along, middle]), new


def subdivide(values, quads, levels: int = 3):
    """Catmull-Clark: ``values`` (V, C) at the corners of ``quads``, divided ``levels`` times and set on the limit surface.

    Returns the values, the quads, and for each new quad the old one it lies in. A border keeps to its own line, so a
    piece cut out of a mesh is right only a face or two inside its edge."""
    values, quads = np.asarray(values, float), np.asarray(quads)
    parent = np.arange(len(quads))
    for _ in range(levels):
        values, quads = _divide(values, quads)
        parent = np.repeat(parent, 4)
    n = len(values)
    spokes, corners = np.zeros_like(values), np.zeros_like(values)
    edges, count = np.unique(np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1), axis=0, return_counts=True)
    np.add.at(spokes, edges, values[edges[:, ::-1]])
    np.add.at(corners, quads, values[np.roll(quads, 2, 1)])
    k = np.bincount(edges.ravel(), minlength=n)[:, None]
    limit = (k * k * values + 4 * spokes + corners) / np.maximum(k * (k + 5), 1)
    rim = np.zeros(n, bool)
    rim[edges[count != 2]] = True
    return np.where(rim[:, None], values, limit), quads, parent


# ---------------------------------------------------------------- lines on a surface
def level_lines(points, normals, triangles, value, level: float = 0.0):
    """The lines on a triangle mesh where ``value`` (one number a vertex) equals ``level``.

    A list of (points, normals, closed). Triangles with a corner whose value is not finite are left out."""
    g = value - level
    t = triangles[np.isfinite(g[triangles]).all(1)]
    s = g[t] > 0
    cut = s.any(1) & ~s.all(1)
    t, s = t[cut], s[cut]
    if not len(t):
        return []
    alone = np.where(s.sum(1) == 1, s.argmax(1), (~s).argmax(1))
    row = np.arange(len(t))
    a, b, c = (t[row, (alone + k) % 3] for k in range(3))
    key = lambda p, q: np.minimum(p, q).astype(np.int64) * len(points) + np.maximum(p, q)
    crossed, inverse = np.unique(np.concatenate([key(a, b), key(a, c)]), return_inverse=True)
    p, q = crossed // len(points), crossed % len(points)
    w = (g[p] / (g[p] - g[q]))[:, None]
    where, out = points[p] * (1 - w) + points[q] * w, unit(normals[p] * (1 - w) + normals[q] * w)
    beside = [[] for _ in crossed]
    for x, y in zip(inverse[:len(t)].tolist(), inverse[len(t):].tolist()):
        beside[x].append(y)
        beside[y].append(x)
    seen, lines = np.zeros(len(crossed), bool), []
    for start in sorted(range(len(crossed)), key=lambda i: len(beside[i]) != 1):     # open ends first
        if seen[start]:
            continue
        chain, now = [start], start
        seen[start] = True
        while True:
            ahead = [x for x in beside[now] if not seen[x]]
            if not ahead:
                break
            now = ahead[0]
            seen[now] = True
            chain.append(now)
        lines.append((where[chain], out[chain], len(chain) > 2 and start in beside[now]))
    return lines


def even_line(points, others, spacing, closed: bool = True):
    """A polyline with points ``spacing`` apart. ``others`` are arrays carried along. Returns points, others and length."""
    if closed:
        points, others = np.concatenate([points, points[:1]]), [np.concatenate([o, o[:1]]) for o in others]
    at = np.concatenate([[0], np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()])
    want = np.linspace(0, at[-1], max(8, int(round(at[-1] / spacing))), endpoint=not closed)
    pick = lambda a: np.column_stack([np.interp(want, at, a[:, k]) for k in range(a.shape[1])])
    return pick(points), [pick(o) for o in others], float(at[-1])


# ---------------------------------------------------------------- near points, random fields
class Nearest:
    """The points of a set that lie nearest to others: ``Nearest(points)(asked, k)`` gives distances and indices, (N, k).
    With ``within``, points further off than that are left out: their distance is infinite."""

    def __init__(self, points):
        self.points = np.asarray(points, float)
        size = np.sort(np.ptp(self.points, axis=0)) if len(self.points) else np.ones(3)
        self.cell = max(3.0 * np.sqrt(size[-1] * max(size[-2], 1e-3 * size[-1]) / max(len(self.points), 1)), 1e-9)   # points of a surface

    def __call__(self, asked, k: int = 1, within: float = np.inf):
        asked = np.asarray(asked, float)
        k = min(k, len(self.points))
        if not k:
            raise ValueError("no points to look among")
        distance, index = np.full((len(asked), k), np.inf), np.zeros((len(asked), k), np.int64)
        left, cell = np.arange(len(asked)), min(within, self.cell * max(1.0, np.sqrt(k / 4)))
        while len(left):
            if len(self.points) <= 64 or cell > 1e3 * self.cell:
                d, i = self._all(asked[left], k)
                distance[left], index[left] = d, i
                break
            d, i = self._in_cells(asked[left], k, cell)
            sure = (d[:, -1] <= cell) | (cell >= within)                # nothing nearer can hide outside the cells looked at
            distance[left[sure]], index[left[sure]] = d[sure], i[sure]
            left, cell = left[~sure], 2 * cell
        distance[distance > within] = np.inf
        return distance, index

    def _all(self, asked, k):
        d, i = [], []
        for part in np.array_split(asked, max(1, len(asked) * len(self.points) // 4_000_000)):
            far = np.linalg.norm(part[:, None] - self.points[None], axis=2)
            best = np.argsort(far, 1, kind="stable")[:, :k]
            d.append(np.take_along_axis(far, best, 1))
            i.append(best)
        return np.concatenate(d), np.concatenate(i)

    def _in_cells(self, asked, k, cell):
        low = self.points.min(0) - 2 * cell
        size = np.floor((self.points.max(0) - low) / cell).astype(np.int64) + 3
        number = lambda c: (c[..., 0] * size[1] + c[..., 1]) * size[2] + c[..., 2]
        mine = number(np.floor((self.points - low) / cell).astype(np.int64))
        order = np.argsort(mine, kind="stable")
        mine = mine[order]
        home = np.floor((asked - low) / cell).astype(np.int64)
        near = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        cells = home[:, None] + near[None]
        inside = ((cells >= 0) & (cells < size)).all(2)
        cells = np.where(inside, number(cells), -1).ravel()
        first = np.searchsorted(mine, cells)
        count = np.searchsorted(mine, cells, side="right") - first
        who = np.repeat(np.repeat(np.arange(len(asked)), 27), count)
        other = order[np.repeat(first - np.concatenate([[0], count.cumsum()[:-1]]), count) + np.arange(count.sum())]
        far = np.linalg.norm(asked[who] - self.points[other], axis=1)
        sort = np.argsort(who + 0.5 * far / (2 * np.sqrt(3) * cell), kind="stable")                # by asker, then by distance
        who, other, far = who[sort], other[sort], far[sort]
        rank = np.arange(len(who)) - np.searchsorted(who, who)
        keep = rank < k
        d, i = np.full((len(asked), k), np.inf), np.zeros((len(asked), k), np.int64)
        d[who[keep], rank[keep]], i[who[keep], rank[keep]] = far[keep], other[keep]
        return d, i


class Noise:
    """A smooth random field, about -1 to 1: a few plane waves around one ``wavelength`` in ``dims`` coordinates."""

    def __init__(self, rng, dims: int, wavelength: float, waves: int = 10):
        self.k = unit(rng.normal(size=(waves, dims))) * 2 * np.pi / (wavelength * rng.uniform(0.7, 1.5, (waves, 1)))
        self.phase = rng.uniform(0, 2 * np.pi, waves)

    def __call__(self, x):
        x = np.asarray(x, float)
        return np.sin(x.reshape(len(x), -1) @ self.k.T + self.phase).sum(1) / np.sqrt(len(self.phase))
