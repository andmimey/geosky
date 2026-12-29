"""Geometry of the pieces a twig is made of: stems, blades, needles, buds, flowers, fruit (numpy only).

Pieces are collected in a :class:`TwigMesh`. Each triangle belongs to one of four materials
(``LEAF``, ``STEM``, ``PETAL``, ``PART``) and each vertex carries a random number per organ, a
distance from the vein (0) to the margin (1) and a color for the small parts.
"""

from __future__ import annotations

import numpy as np

from .leaf_outline import FlatLeaf

LEAF, STEM, PETAL, PART = 0, 1, 2, 3
# What a vertex belongs to, so that a finished twig can be shown at another time of year: wood and
# the buds at shoot tips, a leaf, the side bud under a leaf, a flower, a fruit.
WOOD, FOLIAGE, SIDE_BUD, FLOWER, FRUIT = range(5)
X, Y, Z = np.eye(3)


def unit(v: np.ndarray) -> np.ndarray:
    """Vectors scaled to length 1 along the last axis."""
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def square_to(v: np.ndarray, axis: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    """The part of ``v`` at right angles to the unit vector ``axis``, normalized."""
    out = v - (v @ axis) * axis
    n = np.linalg.norm(out)
    if n < 1e-3:
        alt = fallback if fallback is not None else (X if abs(axis[0]) < 0.8 else Y)
        out = alt - (alt @ axis) * axis
        n = max(np.linalg.norm(out), 1e-9)
    return out / n


def all_square_to(v: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """:func:`square_to` for many unit vectors (n, 3) at once, to the same bits."""
    # Products of single rows and columns, because these round as ``@`` does for two vectors.
    out = v - (axes @ v[:, None]) * axes
    n = np.sqrt(out[:, None, :] @ out[:, :, None])[:, 0]
    small = n[:, 0] < 1e-3
    out = out / np.where(small[:, None], 1.0, n)
    for i in np.flatnonzero(small):
        out[i] = square_to(v, axes[i])
    return out


def turn(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotate ``v`` about the unit vector ``axis``."""
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * (axis @ v) * (1 - c)


class TwigMesh:
    """Triangles of one twig, gathered piece by piece."""

    def __init__(self):
        self._v, self._t, self._uv, self._mat, self._rand, self._edge, self._color = [], [], [], [], [], [], []
        self._role, self._leaf = [], []
        #: what the pieces added next belong to, and the number of their leaf (-1 for none)
        self.role, self.leaf = WOOD, -1
        #: for each numbered leaf: where it is attached, the direction it points in, its random number
        self.leaves: list[tuple] = []
        self.n = 0
        self.leaf_count = 0
        self.leaf_area = 0.0

    def add(self, verts, tris, uv, mat: int, rand=0.0, edge=0.0, color=(0.0, 0.0, 0.0, 0.0)) -> None:
        """Add a piece. ``uv`` is per corner (M, 3, 2) or per vertex (N, 2)."""
        verts, tris, uv = np.asarray(verts, float), np.asarray(tris, int), np.asarray(uv, float)
        if len(tris) == 0:
            return
        n = len(verts)
        self._v.append(verts)
        self._t.append(tris + self.n)
        self._uv.append(uv if uv.ndim == 3 else uv[tris])
        self._mat.append(np.full(len(tris), mat, np.int32))
        self._rand.append(np.broadcast_to(np.asarray(rand, float), (n,)))
        self._edge.append(np.broadcast_to(np.asarray(edge, float), (n,)))
        self._color.append(np.broadcast_to(np.asarray(color, float), (n, 4)))
        self._tag(n)
        self.n += n

    def _tag(self, n: int) -> None:
        self._role.append(np.full(n, self.role, np.int8))
        self._leaf.append(np.full(n, self.leaf, np.int32))

    def begin_leaf(self, at, along, rand: float) -> None:
        """Number a new leaf. Everything added until ``end_leaf`` belongs to it."""
        self.role, self.leaf = FOLIAGE, len(self.leaves)
        self.leaves.append((np.array(at, float), unit(along), float(rand)))

    def end_leaf(self) -> None:
        self.role, self.leaf = WOOD, -1

    def stamp(self, piece: dict, origin, up, spin: float, rand: float, scale: float = 1.0) -> None:
        """Add a copy of a finished piece (from ``arrays()``), its +Z turned to ``up`` and spun about it."""
        up = unit(up)
        ref = turn(square_to(X if abs(up[0]) < 0.8 else Y, up), up, spin)
        frame = np.stack([ref, np.cross(up, ref), up])
        self._v.append(np.asarray(origin) + piece["verts"] @ frame * scale)
        self._t.append(piece["tris"] + self.n)
        for store, key in ((self._uv, "uv"), (self._mat, "mat"), (self._edge, "edge"), (self._color, "color")):
            store.append(piece[key])
        self._rand.append(np.full(len(piece["verts"]), rand))
        self._tag(len(piece["verts"]))
        self.n += len(piece["verts"])

    def arrays(self) -> dict:
        return {"verts": np.concatenate(self._v), "tris": np.concatenate(self._t), "uv": np.concatenate(self._uv),
                "mat": np.concatenate(self._mat), "rand": np.concatenate(self._rand),
                "edge": np.concatenate(self._edge), "color": np.concatenate(self._color),
                "role": np.concatenate(self._role), "leaf": np.concatenate(self._leaf)}

    @property
    def triangle_count(self) -> int:
        return int(sum(len(t) for t in self._t))


class Path:
    """A smooth curve in space that can be sampled by the fraction of its length."""

    def __init__(self, points: np.ndarray):
        self.points = np.asarray(points, float)
        seg = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])
        self.tangents = unit(np.gradient(self.points, axis=0))

    def at(self, f) -> tuple[np.ndarray, np.ndarray]:
        """Position and direction at the fraction ``f`` (0 to 1), or at each of an array of them."""
        d = np.clip(f, 0, 1) * self.length
        p = np.stack([np.interp(d, self.s, self.points[:, k]) for k in range(3)], axis=-1)
        t = np.stack([np.interp(d, self.s, self.tangents[:, k]) for k in range(3)], axis=-1)
        return p, unit(t)


def curved_path(origin, direction, length: float, rng, bend=0.15, toward=None, pull=0.0, zigzag=0.0,
                steps: int = 8) -> Path:
    """A shoot axis: a random gentle bend, plus an even turn toward ``toward`` by ``pull`` radians."""
    d = unit(direction)
    axis = square_to(rng.normal(size=3), d)
    k1, k2 = rng.normal(0, bend, 2)
    pts = [np.asarray(origin, float)]
    kink = square_to(Y, d)
    for i in range(steps):
        d = turn(d, axis, (k1 + k2 * np.cos(np.pi * i / steps)) / steps)
        if toward is not None and pull:
            d = unit(d + (toward - (toward @ d) * d) * (pull / steps))
        step = unit(d + kink * zigzag * (1 if i % 2 else -1))
        pts.append(pts[-1] + step * (length / steps))
    return Path(np.array(pts))


def tube(mesh: TwigMesh, path: Path, r0: float, r1: float, sides: int, mat: int = STEM, rand=0.0,
         color=(0, 0, 0, 0), v_scale: float = 1.0, segments: int | None = None, profile=None, uv_zero=False) -> None:
    """A tapered tube along ``path``, closed to a point at the far end."""
    m = (segments or len(path.points) - 1) + 1
    f = np.linspace(0, 1, m)
    ref = X if abs(path.tangents[0] @ X) < 0.8 else Y
    ang = np.arange(sides) * 2 * np.pi / sides
    rings, uv = [], []
    for i, fi in enumerate(f):
        p, t = path.at(fi)
        ref = square_to(ref, t)
        other = np.cross(t, ref)
        r = r0 + (r1 - r0) * fi if profile is None else profile[i]
        rings.append(p + r * (np.cos(ang)[:, None] * ref + np.sin(ang)[:, None] * other))
        uv.append(np.stack([ang / (2 * np.pi), np.full(sides, fi * path.length * v_scale)], 1))
    end, t = path.at(1.0)
    last_r = r1 if profile is None else profile[-1]
    verts = np.concatenate(rings + [(end + t * last_r * 0.9)[None]])
    uvs = np.concatenate(uv + [np.array([[0.5, path.length * v_scale]])])
    tris = []
    for i in range(m - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            tris += [(a, b, b + sides), (a, b + sides, a + sides)]
    top = (m - 1) * sides
    tris += [(top + k, top + (k + 1) % sides, len(verts) - 1) for k in range(sides)]
    mesh.add(verts, tris, np.zeros_like(uvs) if uv_zero else uvs, mat, rand=rand, color=color)


def branchlets(mesh: TwigMesh, start, middle, end, radius, sides: int, segments: int, rng, cap: bool = True) -> None:
    """Many thin shoots at once, each a bent tube through three points. Arrays are (N, 3)."""
    start, middle, end = (np.asarray(a, float) for a in (start, middle, end))
    n = len(start)
    radius = np.broadcast_to(np.asarray(radius, float), (n,))[:, None, None]
    f = np.linspace(0, 1, segments + 1)[None, :, None]
    pull = 2 * middle - (start + end) / 2   # control point of a curve through ``middle``
    line = (1 - f) ** 2 * start[:, None] + 2 * f * (1 - f) * pull[:, None] + f ** 2 * end[:, None]
    axis = unit(end - start)
    ref = unit(np.cross(axis, np.where(np.abs(axis[:, :1]) < 0.8, X, Y)))
    other = np.cross(axis, ref)
    ang = np.arange(sides) * 2 * np.pi / sides
    ring = np.cos(ang)[None, :, None] * ref[:, None] + np.sin(ang)[None, :, None] * other[:, None]   # (N, sides, 3)
    body = line[:, :, None] + ring[:, None] * radius[:, None]
    verts = np.concatenate([body.reshape(n, -1, 3), (end + axis * radius[:, 0] * 1.6)[:, None]], 1)
    m = verts.shape[1]
    tris = []
    for i in range(segments):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            tris += [(a, b, b + sides), (a, b + sides, a + sides)]
    if cap:
        tris += [(segments * sides + k, segments * sides + (k + 1) % sides, m - 1) for k in range(sides)]
    ln = np.linalg.norm(end - start, axis=1)
    along = np.concatenate([np.repeat(f.ravel(), sides), [1.0]])[None] * ln[:, None]
    around = np.concatenate([np.tile(ang / (2 * np.pi), segments + 1), [0.5]])[None]
    uv = np.stack([np.broadcast_to(around, along.shape), along], -1).reshape(-1, 2)
    faces = (np.asarray(tris)[None] + (np.arange(n) * m)[:, None, None]).reshape(-1, 3)
    mesh.add(verts.reshape(-1, 3), faces, uv, LEAF, rand=np.repeat(rng.random(n), m), edge=0.0)
    mesh.leaf_count += n
    mesh.leaf_area += float((np.pi * radius[:, 0, 0] * ln).sum())


def ribbon(mesh: TwigMesh, path: Path, width: float, normal: np.ndarray, rand: float, segments: int = 2) -> None:
    """A narrow flat strip, used for leaf stalks seen from a distance."""
    verts = []
    for f in np.linspace(0, 1, segments + 1):
        p, t = path.at(f)
        side = np.cross(t, square_to(normal, t))
        verts += [p - side * width / 2, p + side * width / 2]
    tris = []
    for i in range(segments):
        a = 2 * i
        tris += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
    mesh.add(verts, tris, np.zeros((len(verts), 2)), LEAF, rand=rand)


def bend_blade(flat: FlatLeaf, fold=0.2, curl=0.5, roll=0.3, twist=0.0, wave=0.0, wave_phase=0.0) -> np.ndarray:
    """Give a flat blade its relief. Returns (N, 3): side, along, and height over the upper side.

    ``fold`` raises both halves about the vein (radians), ``curl`` turns the tip down along the
    length (radians over the blade), ``roll`` bends the margins down, ``twist`` turns the tip
    about the midrib (radians), ``wave`` ruffles the margin (blade lengths).
    """
    x, y = flat.xy[:, 0].copy(), flat.xy[:, 1].copy()
    z = np.tan(fold) * flat.vein - roll * x ** 2
    if wave:
        z = z + wave * flat.edge * np.sin(2 * np.pi * 2.6 * y + wave_phase + np.where(x > 0, 1.9, 0.0))
    x = x * np.cos(fold) ** 0.5
    a = twist * np.clip(y, 0, 1)
    x, z = x * np.cos(a) - z * np.sin(a), x * np.sin(a) + z * np.cos(a)
    if abs(curl) > 1e-4:
        # bend the length axis into an arc that is straighter near the stalk
        th = curl * np.clip(y, 0, None) ** 1.5
        grid = np.linspace(0, max(float(y.max()), 1.0), 40)
        th_g = curl * grid ** 1.5
        yy = np.concatenate([[0], np.cumsum(np.cos(th_g[1:]) * np.diff(grid))])
        zz = np.concatenate([[0], -np.cumsum(np.sin(th_g[1:]) * np.diff(grid))])
        py = np.where(y < 0, y, np.interp(y, grid, yy))
        pz = np.interp(y, grid, zz)
        y, z = py + z * np.sin(th), pz + z * np.cos(th)
    return np.stack([x, y, z], 1)


def blade(mesh: TwigMesh, flat: FlatLeaf, origin, direction, normal, length: float, rand: float, **relief) -> None:
    """Place one blade: base at ``origin``, growing along ``direction``, upper side toward ``normal``."""
    d = unit(direction)
    n = square_to(np.asarray(normal, float), d)
    side = np.cross(d, n)
    local = bend_blade(flat, **relief) * length
    verts = np.asarray(origin) + local[:, :1] * side + local[:, 1:2] * d + local[:, 2:3] * n
    mesh.add(verts, flat.tris, flat.uv, LEAF, rand=rand, edge=flat.edge)
    mesh.leaf_area += flat.area * length ** 2


def needles(mesh: TwigMesh, base, direction, normal, length, width: float, rng, detail: str, curve=0.1,
            flat: bool = False) -> None:
    """Many needles at once. Arrays are (N, 3), ``length`` is (N,).

    Low and medium detail use one thin triangle per needle (three for ``flat`` ones, which have a
    blunt tip). High detail uses a four-sided needle, or a keeled blade for ``flat`` needles,
    whose underside has its own color.
    """
    base, d = np.asarray(base, float), unit(direction)
    n = len(base)
    if n == 0:
        return
    nrm = unit(normal - (normal * d).sum(1, keepdims=True) * d)
    side = np.cross(d, nrm)
    length = np.broadcast_to(np.asarray(length, float), (n,))[:, None]
    rand = rng.random(n)
    bow = (rng.normal(0, curve, n)[:, None] - 0.4 * curve) * length
    if detail == "low" or (detail == "medium" and not flat):
        steps, ring = [(0.0, 1.25)], [(-0.5, 0.0), (0.5, 0.0)]
    elif detail == "medium":
        steps, ring = [(0.0, 0.8), (0.85, 1.0)], [(-0.5, 0.0), (0.5, 0.0)]
    elif flat:
        steps, ring = [(0.0, 0.5), (0.12, 1.0), (0.86, 0.95)], [(-0.5, 0.0), (0.0, -0.10), (0.5, 0.0)]
    else:
        steps, ring = [(0.0, 0.6), (0.18, 1.0), (0.72, 0.9)], [(-0.5, 0.0), (0.0, 0.32), (0.5, 0.0), (0.0, -0.32)]
    k = len(ring)
    strips = k if k == 4 else k - 1
    rows, uv, edge = [], [], []
    for f, w in steps:
        for a, h in ring:
            rows.append(base + d * length * f + side * a * w * width + nrm * h * w * width + nrm * bow * f ** 2)
            uv.append((a, f))
            edge.append(abs(a) * 2)
    rows.append(base + d * length + nrm * bow)
    uv.append((0.0, 1.0))
    edge.append(0.0)
    m = len(rows)
    tris = []
    for i in range(len(steps) - 1):
        for j in range(strips):
            a, b = i * k + j, i * k + (j + 1) % k
            tris += [(a, b, b + k), (a, b + k, a + k)]
    top = (len(steps) - 1) * k
    tris += [(top + j, top + (j + 1) % k, m - 1) for j in range(strips)]
    verts = np.stack(rows, 1).reshape(-1, 3)
    tris = (np.asarray(tris)[None] + (np.arange(n) * m)[:, None, None]).reshape(-1, 3)
    mesh.add(verts, tris, np.tile(np.asarray(uv), (n, 1)), LEAF, rand=np.repeat(rand, m), edge=np.tile(edge, n))
    mesh.leaf_count += n
    mesh.leaf_area += float(length.sum() * width * 0.8)


def spindle(mesh: TwigMesh, origin, direction, length: float, radius: float, color, detail: str, blunt=0.35,
            rand=0.0, gloss=0.3) -> None:
    """A bud, a closed catkin or a berry: a body of revolution that swells and narrows."""
    sides = {"low": 3, "medium": 4, "high": 8}[detail]
    rows = {"low": 2, "medium": 3, "high": 7}[detail]
    f = np.linspace(0.0, 0.94, rows + 1)
    prof = np.maximum(np.sin(np.pi * np.clip(f, 0.03, 1) ** (0.5 + blunt)) ** 0.75, 0.12) * radius
    path = Path(np.array([origin, np.asarray(origin) + unit(direction) * length]))
    tube(mesh, path, 0, 0, sides, mat=PART, rand=rand, color=(*color, gloss), segments=rows, profile=prof)


def ball(mesh: TwigMesh, center, radius: float, color, detail: str, rand=0.0, gloss=0.6) -> None:
    """A small sphere (berries, plane fruit)."""
    sides, rows = {"low": (4, 2), "medium": (5, 3), "high": (10, 7)}[detail]
    th = np.linspace(0, np.pi, rows + 1)[1:-1]
    ang = np.arange(sides) * 2 * np.pi / sides
    verts = [np.array([0, 0, -1.0])]
    for t in th:
        verts += [np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)]) for a in ang]
    verts.append(np.array([0, 0, 1.0]))
    tris = [(0, 1 + (k + 1) % sides, 1 + k) for k in range(sides)]
    for i in range(len(th) - 1):
        for k in range(sides):
            a, b = 1 + i * sides + k, 1 + i * sides + (k + 1) % sides
            tris += [(a, b, b + sides), (a, b + sides, a + sides)]
    top = 1 + (len(th) - 1) * sides
    tris += [(top + k, top + (k + 1) % sides, len(verts) - 1) for k in range(sides)]
    v = np.array(verts)
    mesh.add(np.asarray(center) + v * radius, tris, v[:, :2] * 0.5 + 0.5, PART, rand=rand, color=(*color, gloss))


def cone(mesh: TwigMesh, origin, direction, length: float, radius: float, color, detail: str, rng, scales=60) -> None:
    """A seed cone: overlapping scales in a spiral around a core (only the core on low detail)."""
    d = unit(direction)
    ref = square_to(X if abs(d[0]) < 0.8 else Y, d)
    other = np.cross(d, ref)
    core = Path(np.array([origin, np.asarray(origin) + d * length]))
    if detail == "low":
        spindle(mesh, origin, d, length, radius, color, detail, blunt=0.25, gloss=0.1)
        return
    spindle(mesh, origin, d, length * 0.97, radius * 0.72, np.asarray(color) * 0.4, detail, blunt=0.25, gloss=0.1)
    n = scales if detail == "medium" else scales * 2
    grow = np.sqrt(scales / n)
    verts, tris, uv, rand, shade = [], [], [], [], []
    for i in range(n):
        f = (i + 0.5) / n
        a = i * 2.39996
        out = np.cos(a) * ref + np.sin(a) * other
        r = radius * np.sin(np.pi * (0.08 + 0.86 * f) ** 0.75) ** 0.7
        p, _ = core.at(f)
        w = 0.62 * r * grow + 0.12 * radius
        tang = np.cross(d, out)
        b = len(verts)
        root = p + out * r * 0.55
        tip = p + out * r * 1.05 + d * length * 0.075 * grow
        verts += [root - tang * w * 0.6, root + tang * w * 0.6, tip + tang * w * 0.42 - d * 0.02 * length,
                  tip + out * 0.03 * radius, tip - tang * w * 0.42 - d * 0.02 * length]
        tris += [(b, b + 1, b + 2), (b, b + 2, b + 3), (b, b + 3, b + 4)]
        uv += [(0, 0), (1, 0), (1, 1), (0.5, 1), (0, 1)]
        rand += [rng.random()] * 5
        shade += [0.35, 0.35, 1.0, 1.25, 1.0]
    col = np.concatenate([np.asarray(shade)[:, None] * np.asarray(color)[None], np.full((len(verts), 1), 0.15)], 1)
    mesh.add(verts, tris, uv, PART, rand=rand, color=col)


def petal(mesh: TwigMesh, origin, outward, up, length: float, width: float, rng, detail: str, rand: float,
          open_angle=1.0, cup=0.6, notch=0.0, ruffle=0.0, widest=0.62, round_tip=0.10) -> None:
    """One petal. It leaves ``origin`` at ``open_angle`` radians from ``up`` and curves back inward by ``cup``."""
    across, along = {"low": (2, 2), "medium": (2, 3), "high": (6, 7)}[detail]
    up, out = unit(up), unit(outward)
    side = np.cross(up, out)
    f = np.linspace(0, 1, along + 1)
    g = np.linspace(-1, 1, across + 1)
    reach = np.where(f < widest, widest * 1.08, (1 - widest) * 1.25)
    w = width / 2 * np.clip(1 - np.abs((f - widest) / reach) ** 2.2, 0.0, 1.0) ** 0.7
    p, r = np.array([0.0, 0.0]), []
    ang = open_angle + rng.normal(0, 0.10)
    for i in range(along + 1):
        r.append(p.copy())
        a = ang - cup * f[i]
        p = p + np.array([np.sin(a), np.cos(a)]) * length / along
    phase = rng.random() * 6.28
    verts, uv, edge = [], [], []
    for i in range(along + 1):
        a = ang - cup * f[i]
        inward = -np.cos(a) * out + np.sin(a) * up
        for gj in g:
            lift = (0.42 * cup * gj * gj * w[i]) + ruffle * length * f[i] ** 2 * np.sin(phase + gj * 4.0 + f[i] * 3)
            pull = notch * length * (1 - abs(gj)) ** 1.5 * f[i] ** 6 + round_tip * length * gj * gj * f[i] ** 3
            verts.append(np.asarray(origin) + r[i][0] * out + r[i][1] * up + side * gj * w[i] + inward * lift
                         - (np.sin(a) * out + np.cos(a) * up) * pull)
            uv.append((gj, f[i]))
            edge.append(abs(gj))
    tris = []
    c = across + 1
    for i in range(along):
        for j in range(across):
            k = i * c + j
            tris += [(k, k + c + 1, k + 1), (k, k + c, k + c + 1)]
    mesh.add(verts, tris, uv, PETAL, rand=rand, edge=edge)
