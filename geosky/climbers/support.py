"""What a climber grows on, as plain arrays. NumPy only.

Every support answers the same few questions, so that growth does not have to know what it is on:

``near(points)``     the closest place on the surface, the way out of it there, and how far away it is
``axis(points)``     which way the stem at a place runs and how thick it is: what a twiner winds round
``start(where)``     the foot of the support, where a climber comes out of the ground
``carry(...)``       where places on the surface have gone, when the support itself has moved with the season

==================  =====================================================================
:class:`Triangles`  any surface given as triangles: a rock, a model of your own
:class:`Wood`       a grown tree: the mesh of its wood and the axes of its branches
:class:`Wall`       an upright rectangle with a place, a bearing and perhaps a window
:class:`Land`       ground given as heights, for a climber with nothing to climb
==================  =====================================================================
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..shapes import _closest_on_triangles, _index_boxes

UP = np.array([0.0, 0.0, 1.0])
#: queries answered at a time, which bounds the memory they take
BATCH = 40_000


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Boxes:
    """Which of many boxes hold a point: a grid of cells, each with the list of the boxes that touch it."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, cell: float):
        self.cell, self.low = float(cell), lo.min(axis=0) - cell
        first = np.floor((lo - self.low) / cell).astype(np.int64)
        last = np.floor((hi - self.low) / cell).astype(np.int64)
        self.shape = last.max(axis=0) + 2
        keys, owners = [], []
        for owner, at in _index_boxes(first, last):
            keys.append((at[:, 0] * self.shape[1] + at[:, 1]) * self.shape[2] + at[:, 2])
            owners.append(owner)
        key, owner = np.concatenate(keys), np.concatenate(owners)
        order = np.argsort(key, kind="stable")
        self.keys, first_of = np.unique(key[order], return_index=True)
        self.owner = owner[order]
        self.first = np.append(first_of, len(key))

    def around(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pairs of (point, box) for every box whose cells hold the point, point after point."""
        at = np.floor((points - self.low) / self.cell).astype(np.int64)
        inside = ((at >= 0) & (at < self.shape)).all(axis=1)
        key = np.where(inside, (at[:, 0] * self.shape[1] + at[:, 1]) * self.shape[2] + at[:, 2], -1)
        slot = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        found = self.keys[slot] == key
        count = np.where(found, self.first[slot + 1] - self.first[slot], 0)
        point = np.repeat(np.arange(len(points)), count)
        run = np.arange(len(point)) - np.repeat(np.cumsum(count) - count, count)
        return point, self.owner[np.repeat(self.first[slot], count) + run]


def _least(group: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The row of the smallest value of each group, for groups that lie one after another."""
    if not len(group):
        return np.zeros(0, np.int64)
    start = np.nonzero(np.r_[True, group[1:] != group[:-1]])[0]
    smallest = np.repeat(np.minimum.reduceat(values, start), np.diff(np.append(start, len(group))))
    hit = np.nonzero(values == smallest)[0]
    return hit[np.r_[True, group[hit][1:] != group[hit][:-1]]]


def fan(loops: np.ndarray, start: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Triangles from faces with any number of corners."""
    count = total - 2
    face = np.repeat(np.arange(len(total)), count)
    k = np.arange(len(face)) - np.repeat(np.cumsum(count) - count, count)
    return np.stack([loops[start[face]], loops[start[face] + k + 1], loops[start[face] + k + 2]], axis=1)


def corner_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit normals at the corners of a mesh of triangles, weighted by the areas of the triangles."""
    p = points[faces]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    total = np.stack([np.bincount(faces.ravel(), np.repeat(face[:, k], 3), len(points)) for k in range(3)], axis=1)
    return unit(total)


def _divide(points: np.ndarray, faces: np.ndarray, longest: float) -> tuple[np.ndarray, np.ndarray]:
    """Cut long triangles until none has a side longer than ``longest``, so that each lies in few cells."""
    for _ in range(12):
        p = points[faces]
        side = np.linalg.norm(p[:, [1, 2, 0]] - p, axis=2)
        long = side.max(axis=1) > longest
        if not long.any():
            break
        turn = side[long].argmax(axis=1)[:, None]
        f = np.take_along_axis(faces[long], (turn + np.arange(3)) % 3, axis=1)      # the longest side comes first
        middle = len(points) + np.arange(len(f))
        points = np.concatenate([points, 0.5 * (points[f[:, 0]] + points[f[:, 1]])])
        faces = np.concatenate([faces[~long], np.stack([f[:, 0], middle, f[:, 2]], 1), np.stack([middle, f[:, 1], f[:, 2]], 1)])
    return points, faces


class Support:
    """What every support has in common. ``ground_at(x, y)`` gives the height of the land around it."""

    kind = "support"

    def __init__(self, ground_at=None):
        self.ground_at = ground_at

    def ground(self, points: np.ndarray) -> np.ndarray:
        """Height of the ground under each point."""
        if self.ground_at is None:
            return np.zeros(len(points))
        return np.asarray(self.ground_at(points[:, 0], points[:, 1]), np.float64).reshape(-1)

    def near(self, points: np.ndarray) -> SimpleNamespace:
        """``foot`` (n, 3), ``normal`` (n, 3) and ``gap`` (n,): negative inside, infinite where nothing is in reach."""
        raise NotImplementedError

    def axis(self, points: np.ndarray, near=None) -> tuple[np.ndarray, np.ndarray]:
        """Direction in which the stem at each point runs away from its root, and its radius (infinite: not a stem)."""
        return np.tile(UP, (len(points), 1)), np.full(len(points), np.inf)

    def shut(self, points: np.ndarray) -> np.ndarray:
        """True where a climber is kept away, such as a window."""
        return np.zeros(len(points), bool)

    def carry(self, points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Places on the surface as growth saw it, moved to where the surface is now."""
        return points, normals

    @property
    def shown(self) -> "Support":
        """The surface where it is now, which is what places that were carried lie on."""
        return self

    def crust(self, points: np.ndarray) -> np.ndarray:
        """How far what is drawn stands out from the surface at places on it, such as the ridges of deep bark."""
        return np.zeros(len(points))

    def start(self, where, count: int, rng) -> np.ndarray:
        raise NotImplementedError


class Triangles(Support):
    """A surface of triangles whose corners run counterclockwise seen from outside. ``reach`` is how far from it a
    point may be and still find it."""

    kind = "mesh"

    def __init__(self, points: np.ndarray, faces: np.ndarray, ground_at=None, reach: float = 0.09):
        super().__init__(ground_at)
        points, faces = np.asarray(points, np.float64), np.asarray(faces, np.int64)
        if faces.shape[1] == 4:
            faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
        self.points, self.faces = _divide(points, faces, 6.0 * reach)
        self.normals = corner_normals(self.points, self.faces)
        self.reach = float(reach)
        p = self.points[self.faces]
        self._a, self._b, self._c = p[:, 0], p[:, 1], p[:, 2]
        self._middle_of = p.mean(axis=1)
        self._round = np.linalg.norm(p - self._middle_of[:, None], axis=2).max(axis=1)
        self._grid = Boxes(p.min(axis=1) - reach, p.max(axis=1) + reach, reach)

    def near(self, points: np.ndarray) -> SimpleNamespace:
        n = len(points)
        foot, normal = np.array(points, np.float64), np.zeros((n, 3))
        gap, face = np.full(n, np.inf), np.full(n, -1, np.int64)
        for low in range(0, n, BATCH):
            p = np.asarray(points[low:low + BATCH], np.float64)
            who, tri = self._grid.around(p)
            if not len(who):
                continue
            # a triangle whose closest corner is farther than another one's middle is out of the running
            far = np.linalg.norm(p[who] - self._middle_of[tri], axis=1)
            keep = far - self._round[tri] <= np.repeat(far[_least(who, far)], np.bincount(who)[np.unique(who)])
            who, tri = who[keep], tri[keep]
            q = _closest_on_triangles(p[who], self._a[tri], self._b[tri], self._c[tri])
            far = ((p[who] - q) ** 2).sum(axis=1)
            best = _least(who, far)
            who, tri, q, far = who[best], tri[best], q[best], np.sqrt(far[best])
            a, b, c = self._a[tri], self._b[tri], self._c[tri]
            flat = np.cross(b - a, c - a)
            size = np.maximum((flat * flat).sum(axis=1), 1e-30)
            wb = (np.cross(q - a, c - a) * flat).sum(axis=1) / size
            wc = (np.cross(b - a, q - a) * flat).sum(axis=1) / size
            corner = self.normals[self.faces[tri]]
            out = unit(corner[:, 0] * (1.0 - wb - wc)[:, None] + corner[:, 1] * wb[:, None] + corner[:, 2] * wc[:, None])
            # the side a point is on is told by the triangle, which is what is drawn, and beside an edge by the smooth normal
            side = ((p[who] - q) * unit(flat)).sum(axis=1)
            side = np.where(np.abs(side) > 0.3 * far, side, ((p[who] - q) * out).sum(axis=1))
            at = low + who
            foot[at], normal[at], face[at] = q, out, tri
            gap[at] = np.where(side < 0.0, -far, far)
        near = gap < self.reach
        return SimpleNamespace(foot=foot, normal=normal, gap=np.where(near, gap, np.inf), face=np.where(near, face, -1))

    def start(self, where, count: int, rng) -> np.ndarray:
        """``where``: a compass bearing from the middle of the support; several plants stand around that side."""
        height = self.points[:, 2] - self.ground(self.points)
        low = np.abs(height - 0.04) < max(0.06, 0.6 * self.reach)
        if not low.any():
            low = height < np.sort(height)[min(len(height) - 1, 40)] + 1e-9
        at = self.points[low]
        middle = self._middle(at)
        bearing = np.degrees(np.arctan2(at[:, 0] - middle[0], at[:, 1] - middle[1]))
        far = np.linalg.norm(at[:, :2] - middle, axis=1)
        out = []
        for turn in _spread(where, count, rng):
            off = np.abs((bearing - turn + 180.0) % 360.0 - 180.0)
            here = off < max(8.0, off.min() + 1.0)
            out.append(at[here][np.argmax(far[here])])
        return np.array(out)

    def _middle(self, at: np.ndarray) -> np.ndarray:
        """The middle of the foot, seen from above."""
        return 0.5 * (at[:, :2].min(axis=0) + at[:, :2].max(axis=0))


def _spread(where, count: int, rng) -> np.ndarray:
    """Bearings of several plants: around the side asked for, or all around when none is."""
    if where is None:
        return rng.uniform(0.0, 360.0) + np.arange(count) * 360.0 / count + rng.normal(0.0, 18.0, count)
    return float(where) + (np.arange(count) - 0.5 * (count - 1)) * min(70.0, 300.0 / count) + (rng.normal(0.0, 8.0, count) if count > 1 else 0.0)


class Wood(Triangles):
    """A grown tree. ``sk`` is its skeleton, ``mesh`` its MeshParams and ``seed`` that of its mesh, so that the surface is the
    one that is drawn. Growth reads the tree as it is at the end of its year; ``now`` is the same tree at the
    moment that is shown, and :meth:`carry` moves what has grown along with it."""

    kind = "tree"

    def __init__(self, sk, mesh=None, seed: int = 0, ground_at=None, thinnest: float = 0.012, now=None, reach: float = 0.09, bark=None,
                 relief: float = 0.0):
        points, faces = wood_surface(sk, mesh, seed, thinnest)
        super().__init__(points, faces, ground_at, reach)
        self.sk, self.mesh, self.seed, self.thinnest = sk, mesh, seed, thinnest
        self.now = now if now is not None and now is not sk else None
        # bark with real depth (``trunk_relief`` of the tree) is moved outward from this surface up to that height
        self.relief, self.bark = float(relief), bark
        self._shown = None
        child = np.nonzero((sk.parent >= 0) & (sk.radius >= thinnest))[0]
        self._piece = np.concatenate([[0], child]) if not len(child) else child
        a, b, r = self._ends(sk, self._piece)
        self._pieces = Boxes(np.minimum(a, b) - r[:, None] - reach, np.maximum(a, b) + r[:, None] + reach, max(reach, 0.12))
        # the piece of wood that each corner of the mesh belongs to
        self._of = self._piece[np.maximum(self._piece_at(self.points), 0)]

    @staticmethod
    def _ends(sk, piece):
        parent = np.maximum(sk.parent[piece], 0)
        return sk.pos[parent], sk.pos[piece], np.maximum(sk.radius[piece], sk.radius[parent]) * 1.9

    def _piece_at(self, points: np.ndarray) -> np.ndarray:
        """For each point the place in ``_piece`` of the wood it is on, -1 if none is near."""
        sk, out = self.sk, np.full(len(points), -1, np.int64)
        for low in range(0, len(points), BATCH):
            p = points[low:low + BATCH]
            who, k = self._pieces.around(p)
            if not len(who):
                continue
            end = self._piece[k]
            a, b = sk.pos[np.maximum(sk.parent[end], 0)], sk.pos[end]
            along = b - a
            t = np.clip(((p[who] - a) * along).sum(axis=1) / np.maximum((along * along).sum(axis=1), 1e-12), 0.0, 1.0)
            far = np.abs(np.linalg.norm(p[who] - a - t[:, None] * along, axis=1) / np.maximum(sk.radius[end], 1e-4) - 1.0)
            best = _least(who, far)
            out[low + who[best]] = k[best]
        return out

    def axis(self, points: np.ndarray, near=None) -> tuple[np.ndarray, np.ndarray]:
        near = near or self.near(points)
        piece = self._of[self.faces[np.maximum(near.face, 0), 0]]
        sk, parent = self.sk, np.maximum(self.sk.parent[piece], 0)
        way = np.where((parent != piece)[:, None], sk.pos[piece] - sk.pos[parent], UP)
        return unit(way), np.where(near.face >= 0, sk.radius[piece], np.inf)

    def _middle(self, at: np.ndarray) -> np.ndarray:
        return self.sk.pos[0, :2]

    def crust(self, points: np.ndarray) -> np.ndarray:
        if not self.relief or self.bark is None or self.bark.crust == "none":
            return np.zeros(len(points))
        near = self.near(points)
        piece = self._of[self.faces[np.maximum(near.face, 0), 0]]
        # stems lie on the ridges and cross the furrows between them
        depth = np.minimum((self.sk.radius[piece] / 0.25) ** self.bark.girth_scaling, 1.6) * self.bark.furrow_depth * self.bark.relief
        low = np.clip((self.relief - (points[:, 2] - self.sk.pos[0, 2])) / 0.15, 0.0, 1.0)
        return np.where((near.face >= 0) & (self.sk.order[piece] == 0), 0.85 * depth * low, 0.0)

    def carry(self, points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.now is None or not len(points):
            return points, normals
        then, now = self.sk, self.now
        near = self.near(points)
        piece = np.where(near.face >= 0, self._of[self.faces[np.maximum(near.face, 0), 0]], self._closest_piece(points))
        parent = np.maximum(then.parent[piece], 0)
        place = np.full(int(max(then.uid.max(), now.uid.max())) + 1, -1, np.int64)
        place[now.uid] = np.arange(len(now))
        here, foot = place[then.uid[piece]], place[then.uid[parent]]
        there = (here >= 0) & (foot >= 0)
        here, foot = np.maximum(here, 0), np.maximum(foot, 0)
        a0, b0, a1, b1 = then.pos[parent], then.pos[piece], now.pos[foot], now.pos[here]
        along = b0 - a0
        t = np.clip(((points - a0) * along).sum(axis=1) / np.maximum((along * along).sum(axis=1), 1e-12), 0.0, 1.0)[:, None]
        out = points - (a0 + t * along)
        size = now.radius[here] / np.maximum(then.radius[piece], 1e-6)
        size = 1.0 + (size - 1.0) * np.clip(then.radius[piece] / np.maximum(np.linalg.norm(out, axis=1), 1e-6), 0.0, 1.0)
        turn = _turning(unit(along), unit(b1 - a1))
        moved = a1 + t * (b1 - a1) + np.einsum("nij,nj->ni", turn, out) * size[:, None]
        moved = np.where(there[:, None], moved, points)
        turned = np.where(there[:, None], np.einsum("nij,nj->ni", turn, normals), normals)
        return self._put_back(moved, near.face >= 0), turned

    @property
    def shown(self) -> Support:
        if self.now is None:
            return self
        if self._shown is None:
            self._shown = Triangles(*wood_surface(self.now, self.mesh, self.seed, 0.8 * self.thinnest), self.ground_at, self.reach)
        return self._shown

    def _closest_piece(self, points: np.ndarray) -> np.ndarray:
        """The wood that a shoot in the air hangs from, roughly: the piece whose end is closest."""
        out, ends = np.empty(len(points), np.int64), self.sk.pos[self._piece]
        for low in range(0, len(points), 2000):
            p = points[low:low + 2000]
            out[low:low + 2000] = self._piece[((p[:, None] - ends[None]) ** 2).sum(axis=2).argmin(axis=1)]
        return out

    def _put_back(self, points: np.ndarray, held: np.ndarray) -> np.ndarray:
        """What was on the bark goes onto the bark as it is now."""
        near = self.shown.near(points)
        return np.where((np.isfinite(near.gap) & (held | (near.gap < 0.0)))[:, None], near.foot, points)


def _turning(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotations (n, 3, 3) that turn the unit vectors ``a`` into ``b``."""
    v, c = np.cross(a, b), (a * b).sum(axis=1)
    k = np.zeros((len(a), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    k[:, 1, 0], k[:, 2, 0], k[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    return np.eye(3) + k + k @ k / np.maximum(1.0 + c, 1e-6)[:, None, None]


def wood_surface(sk, mesh=None, seed: int = 0, thinnest: float = 0.012) -> tuple[np.ndarray, np.ndarray]:
    """Corners and triangles of a tree's wood down to branches ``thinnest`` meters in radius, as it is drawn."""
    from dataclasses import replace

    from ..trees.mesh import MeshParams, build_mesh

    mesh = mesh or MeshParams()
    data = build_mesh(sk, replace(mesh, min_radius=max(mesh.min_radius, thinnest)), seed=seed)
    return data.verts, fan(data.loops, data.loop_start, data.loop_total)


class Wall(Support):
    """An upright wall. ``position`` is the middle of the foot of its front, ``bearing`` the compass direction the front
    looks in, ``size`` its width and height in meters. ``window`` is a hole that climbers are kept out of:
    ``{"x": meters to the right of the middle as you face the wall, "sill": height of its lower edge, "width", "height"}``."""

    kind = "wall"

    def __init__(self, size=(6.0, 3.5), position=(0.0, 0.0), bearing: float = 180.0, thickness: float = 0.3, window=None,
                 ground_at=None, reach: float = 0.12, buried: float = 0.3):
        super().__init__(ground_at)
        self.width, self.height = float(size[0]), float(size[1])
        self.thickness, self.buried, self.reach, self.bearing = float(thickness), float(buried), float(reach), float(bearing)
        turn = np.radians(bearing)
        self.out = np.array([np.sin(turn), np.cos(turn), 0.0])
        self.right = np.cross(UP, self.out)                  # to the right of someone who faces the wall
        z = float(position[2]) if len(position) > 2 else float(self.ground(np.array([[position[0], position[1], 0.0]]))[0])
        self.origin = np.array([float(position[0]), float(position[1]), z])
        self.frame = np.stack([self.right, self.out, UP])
        w, h, t = self.width, self.height, self.thickness
        self.window = None
        if window:
            x, sill = float(window.get("x", 0.0)), float(window.get("sill", 0.9))
            self.window = (x - 0.5 * float(window.get("width", 0.9)), x + 0.5 * float(window.get("width", 0.9)), sill, sill + float(window.get("height", 1.2)))
            l, r, s, e = self.window
            if not (-0.5 * w < l < r < 0.5 * w and 0.0 < s < e < h):
                raise ValueError("the window has to lie inside the wall, with some wall on every side of it")
            parts = [(-0.5 * w, l, -buried, h), (r, 0.5 * w, -buried, h), (l, r, -buried, s), (l, r, e, h)]
        else:
            parts = [(-0.5 * w, 0.5 * w, -buried, h)]
        #: blocks of masonry in the wall's own frame: right, out, up
        self.low = np.array([(a, -t, c) for a, _, c, _ in parts])
        self.high = np.array([(b, 0.0, d) for _, b, _, d in parts])

    def _own(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) @ self.frame.T

    def near(self, points: np.ndarray) -> SimpleNamespace:
        p = self._own(points)
        block = np.clip(p[:, None], self.low, self.high)                    # the closest place of every block
        away = p[:, None] - block
        far = (away ** 2).sum(axis=2)
        k = far.argmin(axis=1)
        rows = np.arange(len(p))
        foot, away, far = block[rows, k], away[rows, k], np.sqrt(far[rows, k])
        # inside, and right on a face, the way out is through the closest face of the whole wall
        lo, hi = np.array([-0.5 * self.width, -self.thickness, -np.inf]), np.array([0.5 * self.width, 0.0, self.height])
        room = np.stack([p - lo, hi - p], axis=2)
        side = room.reshape(len(p), 6).argmin(axis=1)
        face = np.zeros((len(p), 3))
        face[rows, side // 2] = np.where(side % 2, 1.0, -1.0)
        depth = room.reshape(len(p), 6)[rows, side]
        within = far < 1e-9
        out = np.where(within[:, None], face, away / np.maximum(far, 1e-12)[:, None])
        if self.window is not None:
            # beside the opening the way out may lead through its reveal
            l, r, s, e = self.window
            level, upright = (p[:, 2] > s) & (p[:, 2] < e), (p[:, 0] > l) & (p[:, 0] < r)
            to = np.stack([l - p[:, 0], p[:, 0] - r, s - p[:, 2], p[:, 2] - e], axis=1)
            to = np.where((to >= -1e-9) & np.stack([level, level, upright, upright], axis=1), np.maximum(to, 0.0), np.inf)
            pick = to.argmin(axis=1)
            nearer = within & (to[rows, pick] < depth)
            face = np.where(nearer[:, None], np.array([(1.0, 0, 0), (-1.0, 0, 0), (0, 0, 1.0), (0, 0, -1.0)])[pick], face)
            out, depth = np.where(nearer[:, None], face, out), np.where(nearer, to[rows, pick], depth)
        foot = np.where(within[:, None], p + face * depth[:, None], foot)
        gap = np.where(within, -depth, far)
        gap = np.where(gap < self.reach, gap, np.inf)
        return SimpleNamespace(foot=foot @ self.frame + self.origin, normal=out @ self.frame, gap=gap, face=np.zeros(len(p), np.int64))

    def shut(self, points: np.ndarray, margin: float = 0.03) -> np.ndarray:
        if self.window is None:
            return np.zeros(len(points), bool)
        p = self._own(points)
        l, r, s, e = self.window
        return (p[:, 0] > l - margin) & (p[:, 0] < r + margin) & (p[:, 2] > s - margin) & (p[:, 2] < e + margin)

    def start(self, where, count: int, rng) -> np.ndarray:
        """``where``: meters to the right of the middle of the wall, or a list with one such number for each plant."""
        if where is None:
            spots = (np.arange(count) + 0.5) / count - 0.5 + rng.normal(0.0, 0.08 / count, count)
            spots = spots * self.width
        else:
            spots = np.resize(np.atleast_1d(np.asarray(where, np.float64)), count) + (0.0 if np.size(where) >= count else (np.arange(count) - 0.5 * (count - 1)) * 0.5)
        spots = np.clip(spots, -0.5 * self.width + 0.05, 0.5 * self.width - 0.05)
        at = self.origin + spots[:, None] * self.right
        at[:, 2] = self.ground(at) + 0.02
        return at

    def mesh(self) -> tuple[np.ndarray, list]:
        """Corners and faces of the wall, to draw it."""
        xs, zs = [-0.5 * self.width, 0.5 * self.width], [-self.buried, self.height]
        if self.window is not None:
            xs, zs = [xs[0], *self.window[:2], xs[1]], [zs[0], *self.window[2:], zs[1]]
        nx, nz = len(xs), len(zs)
        corner = np.array([(x, y, z) for y in (0.0, -self.thickness) for z in zs for x in xs])
        at = lambda i, k, back: back * nx * nz + k * nx + i                             # noqa: E731
        solid = np.ones((nx - 1, nz - 1), bool)
        if self.window is not None:
            solid[1, 1] = False
        faces = []
        for i in range(nx - 1):
            for k in range(nz - 1):
                if not solid[i, k]:
                    continue
                faces.append((at(i, k, 0), at(i + 1, k, 0), at(i + 1, k + 1, 0), at(i, k + 1, 0)))
                faces.append((at(i + 1, k, 1), at(i, k, 1), at(i, k + 1, 1), at(i + 1, k + 1, 1)))
                for di, dk, pair in ((-1, 0, ((i, k + 1), (i, k))), (1, 0, ((i + 1, k), (i + 1, k + 1))), (0, -1, ((i, k), (i + 1, k))), (0, 1, ((i + 1, k + 1), (i, k + 1)))):
                    j, m = i + di, k + dk
                    if 0 <= j < nx - 1 and 0 <= m < nz - 1 and solid[j, m]:
                        continue
                    (a, b), (c, d) = pair
                    faces.append((at(a, b, 0), at(a, b, 1), at(c, d, 1), at(c, d, 0)))
        return corner @ self.frame + self.origin, faces


class Land(Support):
    """Ground given as heights, for ground cover. ``heights(x, y)`` takes and returns arrays; level ground at 0 without it."""

    kind = "land"

    def __init__(self, heights=None, reach: float = 0.12):
        super().__init__(heights)
        self.reach = float(reach)

    def near(self, points: np.ndarray) -> SimpleNamespace:
        e = 0.04
        h = self.ground(points)
        dx = (self.ground(points + [e, 0, 0]) - self.ground(points - [e, 0, 0])) / (2 * e)
        dy = (self.ground(points + [0, e, 0]) - self.ground(points - [0, e, 0])) / (2 * e)
        normal = unit(np.stack([-dx, -dy, np.ones(len(points))], axis=1))
        gap = (points[:, 2] - h) * normal[:, 2]
        foot = points - gap[:, None] * normal
        foot[:, 2] = self.ground(foot)
        return SimpleNamespace(foot=foot, normal=normal, gap=np.where(gap < self.reach, gap, np.inf), face=np.zeros(len(points), np.int64))

    def start(self, where, count: int, rng) -> np.ndarray:
        """``where``: a place ``[x, y]`` that the plants stand around, 0.4 m apart or so."""
        middle = np.asarray((0.0, 0.0) if where is None else where, np.float64)[:2]
        far = 0.35 * np.sqrt(np.arange(count))
        turn = np.arange(count) * np.radians(137.5) + rng.uniform(0.0, 6.28)
        at = np.stack([middle[0] + far * np.cos(turn), middle[1] + far * np.sin(turn), np.zeros(count)], axis=1)
        at[:, 2] = self.ground(at)
        return at


def wall_from(spec: dict, ground_at=None) -> Wall:
    """A wall from its entry in a spec: ``{"type": "wall", "size": [6, 3.5], "position": [0, 0], "bearing": 180, "window": {...}}``."""
    known = ("size", "position", "bearing", "thickness", "window")
    unknown = set(spec) - {*known, "type", "face"}
    if unknown:
        raise ValueError(f"unknown key(s) in a wall: {sorted(unknown)}; known: {', '.join(known)}, face")
    return Wall(**{k: v for k, v in spec.items() if k in known}, ground_at=ground_at)
