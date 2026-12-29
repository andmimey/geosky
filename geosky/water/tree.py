"""A drop on a tree: along the wood while that goes down, off it where it does not.

Rain that lands on a tree either runs along its branches to the trunk and down that to the ground
(stemflow) or lets go somewhere and falls (branch drip). Which of the two depends mostly on how the branches slope (S. R.
Herwitz, "Raindrop impact and water flow on the vegetative surfaces of trees and the effects on
stemflow and throughfall generation", Earth Surface Processes and Landforms 12, 1987; D. F. Levia and
E. E. Frost, "A review and evaluation of stemflow literature in the hydrologic and biogeochemical
cycles of forested and agricultural ecosystems", Journal of Hydrology 274, 2003). Here the rule is
plain geometry: water runs down. Where a branch rises from the trunk that leads to the trunk; where it
droops, it leads to its lowest point, and there the drop hangs, lets go and falls on whatever is
under it, wood or ground.

A film of water holds on over a small dip: ``CLING`` is how far a hanging drop reaches, the capillary
length of water. Around a slanting limb with smooth bark the water also moves to the underside, along the
steepest line on a cylinder. Old bark is furrowed along the limb, and the furrows keep the water on the side it
came from: above a radius of about ``FURROWED`` it no longer turns.

The input is the :class:`~geosky.trees.sim.Skeleton` that a grown tree gives (``tree.skeleton()``, or
``Seasons.show(time)["skeleton"]``): nodes with a place, a radius and a parent.
"""

from __future__ import annotations

import numpy as np

from . import speed
from .path import FALLING, ON, Path

CLING = 0.0027        # capillary length of water, in meters
HANG = 0.6            # seconds a drop gathers at a low point before it lets go
DROP = 0.0045         # width in meters of a drop that falls off a twig
FURROWED = 0.07       # radius in meters at which bark has furrows that lead water along the limb
STRAIGHT = 0.25       # how much water at a fork prefers to go straight on, against the sine of the slope


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def children(parent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Children of every node as one list and the start of each node's share of it."""
    order = np.argsort(parent, kind="stable")
    order = order[parent[order] >= 0]
    return order, np.searchsorted(parent[order], np.arange(len(parent) + 1))


def along_wood(pos: np.ndarray, parent: np.ndarray, kids: tuple[np.ndarray, np.ndarray], node: int, place: np.ndarray,
               cling: float = CLING) -> tuple[list, np.ndarray, bool]:
    """Follow water along the axes of the wood from ``place``, a point on the piece between ``node`` and its parent.

    Returns the pieces passed as ``(node, toward_trunk)``, the points between them, and whether the way
    ended at the foot of the trunk (otherwise it ended at a low point).
    """
    order, first = kids
    start = place.copy()

    def onward(at: int, came_from: int, heading: np.ndarray):
        """Pieces that lead down from node ``at``, the best first, as (score, node, toward trunk, end)."""
        out = []
        ways = [(int(c), False, int(c)) for c in order[first[at]:first[at + 1]] if c != came_from]
        if parent[at] >= 0 and at != came_from:
            ways.append((at, True, int(parent[at])))
        for piece, inward, end in ways:
            step = pos[end] - pos[at]
            size = float(np.linalg.norm(step))
            if size < 1e-9:
                out.append((1.0, piece, inward, end))
                continue
            out.append((-step[2] / size + STRAIGHT * float(step @ heading) / size, piece, inward, end))
        return sorted(out, reverse=True)

    # On the first piece the water goes to its lower end.
    up = int(parent[node]) if parent[node] >= 0 else node
    inward = pos[up][2] <= pos[node][2]
    pieces, points = [(node, inward)], [start]
    at = up if inward else node
    came = node if inward else up
    points.append(pos[at].copy())
    heading = _unit(points[-1] - points[-2])
    low, low_len = points[-1][2], len(points)
    if points[0][2] < low:
        low, low_len = points[0][2], 1
    seen = {at}
    while True:
        if parent[at] < 0:
            return pieces, np.array(points), True
        moved = False
        for _, piece, inward, end in onward(at, came, heading):
            # Water crosses a rise only as high as a hanging drop is long.
            if end in seen or pos[end][2] > low + cling:
                continue
            came = piece if inward else int(parent[piece])
            heading = _unit(pos[end] - pos[at])
            at = end
            seen.add(at)
            pieces.append((piece, inward))
            points.append(pos[at].copy())
            if pos[at][2] < low:
                low, low_len = pos[at][2], len(points)
            moved = True
            break
        if not moved:
            # Back to the lowest point passed: that is where the drop hangs.
            return pieces[:max(low_len - 1, 0)], np.array(points[:low_len]), False


def around_limb(points: np.ndarray, radius: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Places on the surface of a limb for a drop that runs along its axis ``points`` (n, 3), downhill.

    ``side`` is the way out from the axis at the first point. On a cylinder that slopes by an angle a, the
    steepest line turns toward the underside by ``ds sin(phi) / (r tan(a))`` for every ``ds`` along it, with
    phi measured from the top, which has the closed form used here. The turn fades out where the bark is furrowed.
    """
    n = len(points)
    out = np.empty((n, 3))
    axis = np.diff(points, axis=0)
    size = np.linalg.norm(axis, axis=1)
    axis = axis / np.maximum(size, 1e-12)[:, None]
    normal = np.asarray(side, np.float64)
    for k in range(n):
        t = axis[min(k, n - 2)] if n > 1 else np.array([0.0, 0.0, -1.0])
        flat = normal - (normal @ t) * t
        if np.linalg.norm(flat) < 1e-6:
            flat = np.cross(t, [1.0, 0.0, 0.0] if abs(t[0]) < 0.9 else [0.0, 1.0, 0.0])
        normal = _unit(flat)
        if k > 0:
            below = np.array([0.0, 0.0, -1.0]) + t[2] * t
            level = float(np.linalg.norm(below))          # cosine of the slope
            if level > 1e-3:
                below = below / level
                aside = np.cross(t, below)
                phi = np.arctan2(normal @ aside, -(normal @ below))          # 0 on top, pi underneath
                phi = np.copysign(max(abs(phi), 0.05), phi if phi else 1.0)  # the ridge line itself is no resting place
                smooth_bark = min(max(1.5 - radius[k] / FURROWED, 0.0), 1.0)
                gain = smooth_bark * size[k - 1] * level / (max(radius[k], 1e-4) * max(-t[2], 0.02))
                phi = np.copysign(2.0 * np.arctan(np.tan(min(0.5 * abs(phi), 1.5707)) * np.exp(min(gain, 50.0))), phi)
                normal = -np.cos(phi) * below + np.sin(phi) * aside
        out[k] = points[k] + radius[k] * normal
    return out


def first_below(point: np.ndarray, a: np.ndarray, b: np.ndarray, ra: np.ndarray, rb: np.ndarray, size: float = DROP,
                least: float = 0.02) -> tuple[int, float, float]:
    """The first piece of wood that a drop falling straight down from ``point`` meets.

    Pieces run from ``a`` to ``b`` with radii ``ra`` and ``rb``. Returns the piece, how far along it from ``a`` (0 to 1)
    and the height of its upper side there, or ``(-1, 0, -inf)``. Wood within ``least`` meters below is skipped: the
    drop is still hanging from it.
    """
    d = b[:, :2] - a[:, :2]
    size2 = (d * d).sum(axis=1)
    t = np.clip(((point[:2] - a[:, :2]) * d).sum(axis=1) / np.maximum(size2, 1e-12), 0.0, 1.0)
    gap = np.linalg.norm(point[:2] - (a[:, :2] + t[:, None] * d), axis=1)
    r = ra + (rb - ra) * t
    top = a[:, 2] + (b[:, 2] - a[:, 2]) * t + np.sqrt(np.maximum(r * r - np.minimum(gap, r) ** 2, 0.0))
    hit = (gap < r + 0.5 * size) & (top < point[2] - least)
    if not hit.any():
        return -1, 0.0, -np.inf
    k = int(np.argmax(np.where(hit, top, -np.inf)))
    return k, float(t[k]), float(top[k])


def highest_twig(sk) -> int:
    """The node of a skeleton that reaches highest."""
    return int(np.argmax(sk.pos[:, 2]))


def nearest_wood(sk, place, straight_down: bool = True) -> tuple[int, np.ndarray]:
    """The piece of wood a drop that comes down over ``place`` lands on: its node and the point on its axis.

    ``place`` is (x, y), or (x, y, z) to start from that height. With nothing under it the nearest wood is taken.
    """
    parent = np.maximum(sk.parent, 0)
    a, b = sk.pos, sk.pos[parent]
    place = np.asarray(place, np.float64)
    top = place if len(place) > 2 else np.append(place, sk.pos[:, 2].max() + 1.0)
    if straight_down:
        k, t, _ = first_below(top, a, b, sk.radius, sk.radius[parent])
        if k >= 0:
            return k, a[k] + t * (b[k] - a[k])
    d = b - a
    dims = 2 if len(place) == 2 else 3
    t = np.clip(((place[:dims] - a[:, :dims]) * d[:, :dims]).sum(1) / np.maximum((d[:, :dims] ** 2).sum(1), 1e-12), 0.0, 1.0)
    k = int(np.argmin(np.linalg.norm(a[:, :dims] + t[:, None] * d[:, :dims] - place[:dims], axis=1)))
    return k, a[k] + t[k] * d[k]


def drop_on_tree(sk, start=None, ground=None, side=None, surface: str = "bark", cling: float = CLING, step: float = 0.03) -> Path:
    """The way of a drop that lands on a tree.

    ``sk`` is the tree's skeleton. ``start`` is a node, a place ``(x, y)`` or ``(x, y, z)`` the drop falls onto,
    or nothing for the highest twig. ``ground`` is a function of x and y that gives the height of the
    ground, or a number; without it the ground is level with the tree's foot. ``side`` is a direction: water that comes
    down a steep stem from the start keeps to that side of it (it lands on top of a level one). ``step`` is the distance
    in meters between points on the wood.

    ``notes`` of the returned way lists the ``drips``: the points where the drop let go.
    """
    pos, parent = sk.pos.astype(np.float64), sk.parent
    kids = children(parent)
    ups = np.maximum(parent, 0)
    height = ground if callable(ground) else (lambda x, y: float(sk.origin[2]) if ground is None else float(ground))
    if start is None:
        node, place = highest_twig(sk), pos[highest_twig(sk)]
    elif np.ndim(start) == 0:
        node, place = int(start), pos[int(start)]
    else:
        node, place = nearest_wood(sk, start)
    normal = np.array([0.0, 0.0, 1.0]) if side is None else _unit(np.asarray(side, np.float64) + [0.0, 0.0, 1e-3])
    way, drips = None, []
    for _ in range(1000):
        pieces, axis, arrived = along_wood(pos, parent, kids, node, place, cling)
        line = _on_surface(axis, pieces, sk.radius, ups, normal, step)
        if arrived:
            # The skeleton starts at the ground; its last point may lie a little under uneven turf.
            floor = float(height(line[-1, 0], line[-1, 1]))
            above = np.nonzero(line[:, 2] > floor)[0]
            line = line[:above[-1] + 1] if len(above) else line[:1]
        piece = Path(line, speed.sliding_time(line, surface), np.full(len(line) - 1, ON, np.int8), "ground" if arrived else "drip")
        way = piece if way is None else way.then(piece)
        if arrived:
            break
        drips.append(way.points[-1].copy())
        below = way.points[-1] - [0.0, 0.0, 0.5 * DROP]
        hit, t, top = first_below(below, pos, pos[ups], sk.radius, sk.radius[ups])
        floor = float(height(below[0], below[1]))
        wood = hit >= 0 and top > floor
        landed = np.array([below[0], below[1], top if wood else floor])
        fall = float(speed.falling_time(below[2] - landed[2], DROP))
        way = way.then(Path(np.stack([way.points[-1], way.points[-1], landed]), np.array([0.0, HANG, HANG + fall]),
                            np.array([ON, FALLING], np.int8), "ground"))
        if not wood:
            break
        node, place = hit, pos[hit] + t * (pos[ups[hit]] - pos[hit])
        normal = np.array([0.0, 0.0, 1.0])
    way.notes["drips"] = drips
    return way


def _on_surface(axis: np.ndarray, pieces: list, radius: np.ndarray, ups: np.ndarray, normal: np.ndarray, step: float) -> np.ndarray:
    """Lift a way along the axes of the wood onto its surface, limb by limb.

    Each side branch starts on the axis of the wood it grows from, so its last points lie inside that wood. They are
    left out, and on the thicker limb the water starts from the side where the branch came in.
    """
    if len(axis) < 2 or not pieces:
        return axis[:1] + radius[pieces[0][0]] * normal if pieces else axis[:1].copy()
    out, k = [], 0
    ends = [ups[p] if inward else p for p, inward in pieces]
    thick = radius[np.array([p for p, _ in pieces])]
    while k < len(pieces):
        # one limb: pieces that follow on without a jump in thickness
        j = k + 1
        while j < len(pieces) and thick[j] < 1.6 * thick[j - 1] and thick[j] > 0.6 * thick[j - 1]:
            j += 1
        line = axis[k:j + 1]
        r = np.concatenate([[thick[k]], radius[np.array(ends[k:j])]])
        r[1:] = np.where(r[1:] > 1.6 * thick[k:j], thick[k:j], r[1:])
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        at = np.linspace(0.0, run[-1], max(2, int(np.ceil(run[-1] / step)) + 1))
        fine = np.stack([np.interp(at, run, line[:, c]) for c in range(3)], axis=1)
        fine_r = np.interp(at, run, r)
        skin = around_limb(fine, fine_r, normal)
        if j < len(pieces):
            nxt = thick[j]
            onto = _unit(axis[j + 1] - axis[j])
            if nxt > thick[j - 1]:
                rel = fine - axis[j]
                clear = np.linalg.norm(rel - (rel @ onto)[:, None] * onto, axis=1) > nxt
                skin = skin[clear] if clear.any() else skin[:1]
            came = skin[-1] - axis[j]
            normal = came - (came @ onto) * onto
            normal = _unit(normal) if np.linalg.norm(normal) > 1e-6 else np.array([0.0, 0.0, 1.0])
        out.append(skin)
        k = j
    line = np.concatenate(out)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-6])
    return line[keep]
