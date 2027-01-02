"""What a grown plant is made of before it reaches Blender: surfaces, and small pieces scattered by the thousand. Pure NumPy."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..trees.topology import unit_hash

UP = np.array([0.0, 0.0, 1.0])


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def chance(ids, salt: int, seed: int = 0) -> np.ndarray:
    """A number from 0 to 1 that belongs to each id for good, whatever else grows around it."""
    ids = np.asarray(ids, dtype=np.int64)
    return unit_hash(ids.reshape(-1), (int(seed) * 7_368_787 + int(salt)) * 1_000_003 & 0x3FFFFFFFFFFFFFF).reshape(ids.shape)


def frames(outward: np.ndarray, along: np.ndarray) -> np.ndarray:
    """Rotation matrices (M, 3, 3) whose columns are: ``along`` made square to ``outward``, the side, and ``outward``."""
    z = unit(np.asarray(outward, float))
    x = np.asarray(along, float)
    x = unit(x - (x * z).sum(-1, keepdims=True) * z)
    return np.stack([x, np.cross(z, x), z], axis=-1)


def tilt(direction: np.ndarray) -> np.ndarray:
    """The smallest turn that takes straight up to each ``direction``, as matrices (M, 3, 3). It changes smoothly along a stem
    that bends, so rings drawn with it do not twist."""
    d = unit(np.asarray(direction, float))
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    k = 1.0 / np.maximum(1.0 + z, 1e-6)
    return np.stack([np.stack([1.0 - k * x * x, -k * x * y, -x], -1), np.stack([-k * x * y, 1.0 - k * y * y, -y], -1),
                     np.stack([x, y, z], -1)], axis=-2).swapaxes(-1, -2)


@dataclass
class Eyes:
    """The cameras a plant is seen by: their places and the angle in radians that one pixel covers."""

    points: np.ndarray
    pixel: np.ndarray

    def seen_from(self, origin) -> "Eyes":
        """The same cameras in the meters of a plant that stands at ``origin``."""
        return Eyes(self.points - np.asarray(origin, float), self.pixel)

    def seen_from_copies(self, places: list, origin=(0.0, 0.0, 0.0), nearest: int = 12) -> "Eyes":
        """The same cameras for a plant that stands at ``origin`` and is repeated elsewhere: ``places`` holds a position, a turn about the upright in radians and a
        scale for each copy. Only the copies nearest to each camera count, since they need the finest mesh."""
        own = self.seen_from(origin)
        if not places:
            return own
        seen = []
        for at, turn, scale in places:
            away = (self.points - np.asarray(at, float)) / scale
            c, s = np.cos(turn), np.sin(turn)
            seen.append(np.stack([c * away[:, 0] + s * away[:, 1], c * away[:, 1] - s * away[:, 0], away[:, 2]], -1))
        seen = np.stack(seen)                                             # copies, cameras, 3
        near = np.argsort(np.linalg.norm(seen, axis=2), axis=0)[:nearest]
        k = np.arange(len(self.points))
        return Eyes(np.concatenate([own.points, seen[near, k[None]].reshape(-1, 3)]), np.concatenate([own.pixel, np.broadcast_to(self.pixel, near.shape).reshape(-1)]))

    def grain(self, points: np.ndarray, radius=0.0) -> np.ndarray:
        """Width in meters of one pixel at each point, for the camera that sees it finest. ``radius`` is how far the surface stands
        out from the point toward the camera."""
        points = np.atleast_2d(points)
        gap = np.linalg.norm(points[:, None] - self.points[None], axis=2) - np.reshape(radius, (-1, 1))
        return (np.maximum(gap, 0.03) * self.pixel).min(axis=1)

    @staticmethod
    def filling(lo, hi, pixels: float = 900.0) -> "Eyes":
        """A camera that has the box from ``lo`` to ``hi`` just in the picture: what to go by when nothing else is known."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        size = max(float(np.linalg.norm(hi - lo)), 1e-3)
        return Eyes(np.array([(lo + hi) / 2.0 + [0.0, -1.6 * size, 0.0]]), np.array([0.7 / pixels]))


@dataclass
class Surface:
    """One mesh: points, the corners of its faces one after another, where each face starts, and values per point."""

    name: str
    material: str
    points: np.ndarray
    corners: np.ndarray
    starts: np.ndarray
    attributes: dict = field(default_factory=dict)

    @classmethod
    def of(cls, name: str, material: str, points: np.ndarray, faces: np.ndarray, attributes: dict | None = None) -> "Surface":
        """From faces of four corners. A face with two equal neighbors in it becomes a triangle, one with less is left out."""
        faces = np.asarray(faces, np.int64).reshape(-1, 4)
        own = faces != np.roll(faces, -1, axis=1)
        count = own.sum(axis=1)
        good = count >= 3
        faces, own, count = faces[good], own[good], count[good]
        return cls(name, material, np.asarray(points, float).reshape(-1, 3), faces[own], np.r_[0, np.cumsum(count)[:-1]].astype(np.int64) if len(count)
                   else np.zeros(0, np.int64), {k: np.asarray(v, float) for k, v in (attributes or {}).items()})

    @classmethod
    def join(cls, pieces: list["Surface"], name: str | None = None) -> "Surface":
        """Several surfaces of one material as one."""
        first = pieces[0]
        points, corners = np.r_[0, np.cumsum([len(s.points) for s in pieces])], np.r_[0, np.cumsum([len(s.corners) for s in pieces])]
        return cls(name or first.name, first.material, np.concatenate([s.points for s in pieces]),
                   np.concatenate([s.corners + a for s, a in zip(pieces, points)]), np.concatenate([s.starts + a for s, a in zip(pieces, corners)]),
                   _together(pieces))

    @property
    def triangles(self) -> int:
        return int(len(self.corners) - 2 * len(self.starts))


@dataclass
class Model:
    """A small shape for a :class:`Scatter` made with the trees' leaf code: ``arrays`` as a ``TwigMesh`` (trees/leaf_parts.py) gives
    them. ``materials`` names the material for each number in its ``mat``, so a flower may have petals and a stalk."""

    name: str
    arrays: dict
    materials: dict

    @property
    def triangles(self) -> int:
        return int(len(self.arrays["tris"]))


def _together(pieces: list) -> dict:
    """The values of all pieces. A piece that has none of a name gets zeros, as the shaders read where there is none."""
    sizes = {k: v.shape[1:] for piece in pieces for k, v in piece.attributes.items()}
    return {k: np.concatenate([piece.attributes[k] if k in piece.attributes else np.zeros((len(piece.points),) + tail) for piece in pieces]) for k, tail in sizes.items()}


@dataclass
class Scatter:
    """Copies of a few small shapes at many places. ``frames`` turn the shape's x, y, z; ``pick`` says which shape each is.
    ``key`` names the set of shapes, so that plants of one kind share it."""

    name: str
    key: str
    shapes: list
    points: np.ndarray
    frames: np.ndarray
    scale: np.ndarray
    pick: np.ndarray
    attributes: dict = field(default_factory=dict)

    @property
    def triangles(self) -> int:
        each = np.array([s.triangles for s in self.shapes])
        return int(each[self.pick].sum()) if len(self.pick) else 0


def sheet_faces(rows: int, cols: int, count: int = 1, closed: bool = False) -> np.ndarray:
    """Faces of ``count`` grids of ``rows`` by ``cols`` points that follow each other. ``closed`` joins the last column to the first."""
    r = np.arange(rows - 1)[:, None]
    c = np.arange(cols if closed else cols - 1)[None]
    a, b = r * cols + c, r * cols + (c + 1) % cols
    one = np.stack([a, b, b + cols, a + cols], axis=-1).reshape(-1, 4)
    return (one[None] + (np.arange(count) * rows * cols)[:, None, None]).reshape(-1, 4)


def spread(length: np.ndarray, spacing: np.ndarray, least: int = 2) -> np.ndarray:
    """Places along a line so that they stand ``spacing`` apart, where both are given at the same fine steps along it."""
    rate = 0.5 * (1.0 / spacing[1:] + 1.0 / spacing[:-1]) * np.diff(length)
    count = np.r_[0.0, np.cumsum(rate)]
    n = max(int(np.ceil(count[-1])) + 1, least)
    return np.interp(np.linspace(0.0, count[-1], n), count, length)


def ripple(x: np.ndarray, size: float, salt: int, seed: int = 0, octaves: int = 3) -> np.ndarray:
    """Smooth noise around 0, about -1 to 1, along a line, with waves about ``size`` long. It belongs to the place, not to the plant's age."""
    total = np.zeros(np.shape(x))
    for k in range(octaves):
        at = np.asarray(x, float) / size * 2.0 ** k + 100.0
        i = np.floor(at).astype(np.int64)
        t = at - i
        t = t * t * (3.0 - 2.0 * t)
        a, b = (2.0 * chance(i + j, salt * 31 + k, seed) - 1.0 for j in (0, 1))
        total += (a + (b - a) * t) * 0.6 ** k
    return total
