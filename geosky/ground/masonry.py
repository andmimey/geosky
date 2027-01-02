"""How stones and bricks are laid: the patterns shared by paving and walls. NumPy only.

Every pattern answers for points on a plane (``u`` along, ``v`` across or up, in meters) which unit each one lies in and how far it is from that
unit's edge. :func:`relief` turns that into a surface: faces with worn edges, and joints between them that keep their share of the
area when the points lie farther apart than a joint is wide, so that a wall looks the same from near and far.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .terrain_noise import fbm2, hash2, noise2
from .terrain_shape import smoothstep


@dataclass
class Units:
    """For each point: the numbers of its unit (``i``, ``j``), the distance to its edge in meters (below 0 in the joint, at most half a joint),
    where it lies from the unit's middle (``p`` along, ``q`` across) and half the unit's size."""

    i: np.ndarray
    j: np.ndarray
    edge: np.ndarray
    p: np.ndarray
    q: np.ndarray
    half_p: np.ndarray
    half_q: np.ndarray

    def number(self, seed: int, salt: int) -> np.ndarray:
        """A random number from 0 to 1 for each unit."""
        return hash2(self.i, self.j, seed, salt)


def rows(low: float, high: float, mean: float, vary: float, rng) -> np.ndarray:
    """Boundaries of courses from ``low`` to ``high``: each ``mean`` wide, give or take a share ``vary``, and adding up exactly."""
    count = max(1, int(round((high - low) / mean)))
    wide = 1.0 + vary * rng.uniform(-1.0, 1.0, count)
    return low + (high - low) * np.concatenate([[0.0], np.cumsum(wide) / wide.sum()])


def _inside(p, q, half_p, half_q, corner):
    """Distance to the edge of a rectangle with round corners, above 0 inside."""
    a, b = np.abs(p) - half_p + corner, np.abs(q) - half_q + corner
    return corner - np.minimum(np.maximum(a, b), 0.0) - np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0))


def courses(u, v, bounds: np.ndarray, length, joint: float, seed: int, jitter: float = 0.35, stagger=None, corner: float = 0.004,
            lengths=None, squeeze=1.0, tag=0, turned: float = 0.0) -> Units:
    """Units in rows. ``bounds`` are the edges of the rows, ``length`` how long a unit is (a number, or one for each row).

    ``jitter`` moves the ends of units by a share of their length, ``stagger(row)`` shifts a row by a share of it; without it every row starts at a
    place of its own. ``lengths`` is a pattern of shares that repeats along a row instead, one list for even rows and one for odd, as bonds of brick
    have. ``squeeze`` narrows the rows where a pattern bends and ``turned`` is how crooked units lie, in radians.
    """
    u, v = np.asarray(u, float), np.asarray(v, float)
    row = np.clip(np.searchsorted(bounds, v, side="right") - 1, 0, len(bounds) - 2)
    low, high = bounds[row], bounds[row + 1]
    long = np.broadcast_to(np.asarray(length, float), (len(bounds) - 1,))[row]
    shift = (hash2(row, tag, seed, 1) if stagger is None else stagger(row)) * long
    if lengths is None:
        def end(k):
            return shift + (k + jitter * (hash2(row + 7919 * tag, k, seed, 2) - 0.5)) * long

        k = np.floor((u - shift) / long)
        k = np.where(u < end(k), k - 1, k)
        k = np.where(u >= end(k + 1), k + 1, k)
        left, right = end(k), end(k + 1)
    else:
        left, right, k = np.zeros(u.shape), np.zeros(u.shape), np.zeros(u.shape)
        for parity, shares in enumerate(lengths):
            pick = row % len(lengths) == parity
            ends = np.concatenate([[0.0], np.cumsum(shares)]) * (long[pick][0] if pick.any() else 1.0)
            at = u[pick] - shift[pick]
            turn = np.floor(at / ends[-1])
            n = np.clip(np.searchsorted(ends, at - turn * ends[-1], side="right") - 1, 0, len(shares) - 1)
            k[pick] = turn * len(shares) + n
            left[pick], right[pick] = u[pick] - at + turn * ends[-1] + ends[n], u[pick] - at + turn * ends[-1] + ends[n + 1]
            wobble = jitter * long[pick]
            left[pick] += wobble * (hash2(row[pick], k[pick], seed, 2) - 0.5)
            right[pick] += wobble * (hash2(row[pick], k[pick] + 1, seed, 2) - 0.5)
    p, q = u - 0.5 * (left + right), (v - 0.5 * (low + high)) * squeeze
    half_p, half_q = 0.5 * (right - left - joint), 0.5 * ((high - low) * squeeze - joint)
    i, j = k.astype(np.int64) + 100003 * tag, row.astype(np.int64)
    if turned:
        lean = turned * 2.0 * (hash2(i, j, seed, 3) - 0.5)
        p, q = p + lean * q, q - lean * p
    edge = np.maximum(_inside(p, q, half_p, half_q, np.minimum(corner, 0.45 * np.minimum(half_p, half_q))), -0.5 * joint)
    return Units(i, j, edge, p, q, half_p, half_q)


def arcs(u, v, wide: float, pitch: float, length: float, joint: float, seed: int, corner: float = 0.012, turned: float = 0.04) -> Units:
    """Small setts laid in flat arcs side by side, each ``wide`` across: the way most old squares in Europe are paved.

    Every course is the same arc moved on by ``pitch``, so its stones get smaller toward the ends, and the arcs bite into each other there.
    """
    radius = 0.74 * wide
    strip = np.floor(u / wide)
    for _ in range(2):
        a = u - (strip + 0.5) * wide
        rise = np.sqrt(np.maximum(radius ** 2 - a ** 2, 1e-6)) - np.sqrt(radius ** 2 - 0.25 * wide ** 2)
        row = np.floor((v - rise) / pitch)
        right, left = (0.5 * wide + 0.42 * length * (2.0 * hash2(strip + side, row, seed, 5) - 1.0) for side in (0, -1))
        strip = np.where(a > right, strip + 1, np.where(a < left - wide, strip - 1, strip))
    a = u - (strip + 0.5) * wide
    rise = np.sqrt(np.maximum(radius ** 2 - a ** 2, 1e-6)) - np.sqrt(radius ** 2 - 0.25 * wide ** 2)
    w = v - rise
    row = np.floor(w / pitch)
    first = -0.5 * wide + 0.42 * length * (2.0 * hash2(strip - 1, row, seed, 5) - 1.0)
    last = 0.5 * wide + 0.42 * length * (2.0 * hash2(strip, row, seed, 5) - 1.0)
    along = radius * np.arcsin(np.clip(a / radius, -0.999, 0.999))
    lo, hi = (radius * np.arcsin(np.clip(e / radius, -0.999, 0.999)) for e in (first, last))
    count = np.maximum(np.round((hi - lo) / length + 0.6 * (hash2(strip, row, seed, 6) - 0.5)), 3.0)
    step = (hi - lo) / count

    def end(k):
        loose = (k > 0) & (k < count)
        return lo + step * (k + loose * 0.42 * (hash2(1009 * strip + row, k, seed, 7) - 0.5))

    k = np.clip(np.floor((along - lo) / step), 0, count - 1)
    k = np.where((along < end(k)) & (k > 0), k - 1, k)
    k = np.where((along >= end(k + 1)) & (k < count - 1), k + 1, k)
    left, right = end(k), end(k + 1)
    squeeze = np.sqrt(np.maximum(1.0 - (a / radius) ** 2, 0.05))
    p, q = along - 0.5 * (left + right), (w - (row + 0.5) * pitch) * squeeze
    half_p, half_q = 0.5 * (right - left - joint), 0.5 * (pitch * squeeze - joint)
    i, j = (k + 41.0 * strip).astype(np.int64), row.astype(np.int64)
    lean = turned * 2.0 * (hash2(i, j, seed, 3) - 0.5)
    p, q = p + lean * q, q - lean * p
    edge = np.maximum(_inside(p, q, half_p, half_q, np.minimum(corner, 0.45 * np.minimum(half_p, half_q))), -0.5 * joint)
    return Units(i, j, edge, p, q, half_p, half_q)


def rubble(u, v, size: float, flat: float, joint: float, seed: int, soft: float = 0.012, loose: float = 0.85) -> Units:
    """Stones of any shape fitted together: the cells around scattered points, ``flat`` times as long as high.

    Some points are missing, so that large stones lie among small ones."""
    a, b = u / (size * flat), v / size
    near_i, near_j = np.floor(a), np.floor(b)
    place, far = [], []
    for di in (-2, -1, 0, 1, 2):
        for dj in (-2, -1, 0, 1, 2):
            i, j = near_i + di, near_j + dj
            x = (i + 0.5 + 0.5 * (j % 2) + loose * (hash2(i, j, seed, 11) - 0.5) - a) * size * flat
            y = (j + 0.5 + loose * (hash2(i, j, seed, 12) - 0.5) - b) * size
            gone = hash2(i, j, seed, 13) < 0.24
            place.append((i, j, x, y))
            far.append(np.where(gone, 1e3, (x / flat) ** 2 + y ** 2))
    far = np.stack(far)
    first = far.argmin(axis=0)
    pick = lambda n: np.take_along_axis(np.stack([c[n] for c in place]), first[None], axis=0)[0]
    i, j, x, y = (pick(n) for n in range(4))
    least = np.take_along_axis(far, first[None], axis=0)[0]
    total = np.zeros(a.shape)
    for n, (_, _, ox, oy) in enumerate(place):
        dx, dy = (ox - x) / flat, oy - y
        gap = np.hypot(dx, dy)
        # Half way between two middles, in the squeezed plane; along the row that is farther.
        wall = (far[n] - least) * np.hypot(dx * flat, dy) / np.maximum(2.0 * gap * gap, 1e-9)
        wall = np.where((first == n) | (far[n] > 1e2), 1e3, wall)
        total += np.exp(-np.minimum(wall / soft, 60.0))
    edge = np.maximum(-soft * np.log(np.maximum(total, 1e-26)) - 0.5 * joint, -0.5 * joint)
    half = 0.5 * size * np.ones(a.shape)
    return Units(i.astype(np.int64), j.astype(np.int64), edge, -x, -y, half * flat, half)


def joint_share(edge: np.ndarray, joint: float, spacing) -> np.ndarray:
    """How much of the small square round a point is joint, for points ``spacing`` apart."""
    s = np.maximum(spacing, 0.0015)
    return np.clip(np.minimum(edge + 0.5 * s, 0.0) - np.maximum(edge - 0.5 * s, -joint), 0.0, None) / s


def relief(units: Units, joint: float, deep, arris, spacing, dome=0.0, tilt=0.0, step=0.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Height of the face in meters, 0 for a level unit, and the share of joint at each point.

    ``deep`` is how far the joint lies below the face, ``arris`` how far in the edge is rounded by wear, ``dome`` how far the middle stands up, ``tilt`` how
    far units lean (radians) and ``step`` how far they stand above and below each other."""
    share = joint_share(units.edge, joint, spacing)
    t = np.clip(units.edge / np.maximum(arris, 1e-4), 0.0, 1.0)
    round_edge = -0.55 * np.asarray(arris) * (1.0 - np.sqrt(np.clip(1.0 - (1.0 - t) ** 2, 0.0, 1.0)))
    lean = tilt * 2.0 * ((units.number(seed, 21) - 0.5) * units.p + (units.number(seed, 22) - 0.5) * units.q)
    rise = dome * (1.0 - np.clip(0.5 * ((units.p / np.maximum(units.half_p, 1e-3)) ** 2 + (units.q / np.maximum(units.half_q, 1e-3)) ** 2), 0.0, 1.0))
    face = round_edge + lean + rise + step * 2.0 * (units.number(seed, 23) - 0.5)
    return face * (1.0 - share) - deep * share, share


def flank(edge: np.ndarray, joint: float, spacing) -> np.ndarray:
    """0 on a unit, 1 at the bottom of the joint, and a slope between: old mortar lies up against rough stones, so their sides are not cliffs."""
    return smoothstep(0.0, 1.0, np.clip(0.43 - edge / np.maximum(0.72 * joint, 2.0 * np.asarray(spacing)), 0.0, 1.0))


def facets(units: Units, seed: int, steep: float) -> np.ndarray:
    """Meters by which a split stone falls short of a level face: the hammer took it off along a few planes that lean up to ``steep`` and meet in ridges."""
    size = np.minimum(units.half_p, units.half_q)
    low = np.zeros(units.p.shape)
    for k in range(4):
        turn = 2.0 * np.pi * (units.number(seed, 31 + k) + 0.25 * k)
        lean = steep * (0.25 + 0.75 * units.number(seed, 36 + k))
        low = np.minimum(low, lean * (0.55 * size * units.number(seed, 41 + k) - np.cos(turn) * units.p - np.sin(turn) * units.q))
    return low


# -------------------------------------------------------------------------------------------------- stone
#: Linear reflectance of dry faces, several for each stone with how common they are.
STONES = {
    "granite": [((0.330, 0.320, 0.305), 5), ((0.250, 0.245, 0.240), 4), ((0.400, 0.370, 0.335), 2), ((0.320, 0.250, 0.215), 1), ((0.170, 0.170, 0.175), 1)],
    "basalt": [((0.085, 0.085, 0.088), 5), ((0.115, 0.113, 0.112), 3), ((0.065, 0.066, 0.070), 2)],
    "sandstone": [((0.390, 0.305, 0.205), 5), ((0.330, 0.245, 0.155), 3), ((0.430, 0.350, 0.255), 3), ((0.290, 0.190, 0.120), 1), ((0.330, 0.290, 0.235), 2)],
    "limestone": [((0.480, 0.435, 0.350), 5), ((0.420, 0.375, 0.300), 3), ((0.540, 0.500, 0.420), 2), ((0.380, 0.350, 0.300), 1)],
    "slate": [((0.140, 0.145, 0.150), 4), ((0.110, 0.118, 0.120), 3), ((0.165, 0.150, 0.135), 2), ((0.120, 0.135, 0.120), 1)],
    "concrete": [((0.360, 0.345, 0.320), 5), ((0.330, 0.318, 0.298), 3), ((0.395, 0.380, 0.350), 2)],
    "brick": [((0.262, 0.109, 0.066), 6), ((0.222, 0.086, 0.055), 4), ((0.305, 0.140, 0.086), 4), ((0.180, 0.072, 0.052), 3), ((0.330, 0.178, 0.116), 1), ((0.105, 0.062, 0.056), 2)],
    "yellow_brick": [((0.430, 0.310, 0.165), 6), ((0.380, 0.260, 0.135), 4), ((0.470, 0.360, 0.215), 3), ((0.300, 0.195, 0.115), 2), ((0.200, 0.150, 0.105), 1)],
    "asphalt": [((0.080, 0.081, 0.083), 1)],
}
KINDS = tuple(STONES)


def colors(kind: str, units: Units, seed: int, vary: float = 1.0) -> np.ndarray:
    """A color for every point, the same all over one unit. ``vary`` 0 makes all units alike."""
    table = STONES[kind]
    weight = np.cumsum([w for _, w in table], dtype=float)
    pick = np.searchsorted(weight / weight[-1], units.number(seed, 31), side="right").clip(0, len(table) - 1)
    own = np.array([c for c, _ in table])[pick]
    mean = np.average([c for c, _ in table], axis=0, weights=[w for _, w in table])
    light = 1.0 + 0.30 * vary * (units.number(seed, 32) - 0.5)
    warm = 0.08 * vary * (units.number(seed, 33) - 0.5)
    return (mean + vary * (own - mean)) * light[:, None] * np.stack([1.0 + warm, np.ones(len(warm)), 1.0 - warm], axis=1)


def mean_color(kind: str) -> np.ndarray:
    return np.average([c for c, _ in STONES[kind]], axis=0, weights=[w for _, w in STONES[kind]])


def chipped(units: Units, u, v, seed: int, size: float, amount: float) -> Units:
    """Break the straight outline of units: small waves of ``amount`` meters and, here and there, a corner knocked off."""
    wave = amount * (1.1 * fbm2(u / size, v / size, seed + 41, 2) + 0.16 * noise2(u / (0.3 * size), v / (0.3 * size), seed + 42))
    corner = np.hypot(np.maximum(np.abs(units.p) - units.half_p + 2.2 * size, 0.0), np.maximum(np.abs(units.q) - units.half_q + 2.2 * size, 0.0))
    spot = (units.p > 0) * 2 + (units.q > 0)
    broken = hash2(units.i * 4 + spot, units.j, seed, 43) < 0.14
    wave = wave - broken * 1.6 * amount * smoothstep(2.0 * size, 3.1 * size, corner + 0.5 * size * noise2(u / size, v / size, seed + 44))
    low = units.edge.min() if units.edge.size else 0.0
    return Units(units.i, units.j, np.maximum(units.edge + wave, low), units.p, units.q, units.half_p, units.half_q)
