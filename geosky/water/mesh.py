"""A drop on a mesh, a rock for example: downhill over the surface until it reaches a crack, an overhang or the ground.

The surface near the drop is the weighted mean of the mesh points around it: their mean place and mean
normal make a small tilted plane that the drop moves on and is put back onto after every step (this is
the projection of D. Levin, "Mesh-independent surface interpolation", 2003, and M. Alexa and others, "Computing and
rendering point set surfaces", IEEE Transactions on Visualization and Computer Graphics 9, 2003, with a plane
in place of their polynomial). A drop is wider than one cell of the mesh, so that mean is also what it feels.

Down is gravity with its part along the normal taken off. The drop keeps a little of its direction. In a hollow the
water rises until it finds the lowest way over the rim: a flood from the hollow's lowest point, always
at the lowest mesh point reached so far (R. Barnes, C. Lehman and D. Mulla, "Priority-flood: an optimal
depression-filling and watershed-labeling algorithm for digital elevation models", Computers and Geosciences 62, 2014).

Water clings to stone and follows it round an edge onto its underside. How far depends on the drop: a small one
hangs on where a large one lets go. ``HOLD`` is the downward tilt at which it falls.
"""

from __future__ import annotations

import heapq

import numpy as np

from . import speed
from .path import FALLING, INSIDE, ON, Path

HOLD = -0.45                # upward part of the normal at which a drop lets go (0 is a plumb face, -1 a ceiling)
CRACK, OVERHANG, GROUND, HOLLOW, LONG = "crack", "overhang", "ground", "hollow", "long"


def neighbors(quads: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Mesh points joined by an edge: one list, and where each point's share of it starts."""
    edge = np.concatenate([quads[:, [k, (k + 1) % quads.shape[1]]] for k in range(quads.shape[1])])
    edge = np.unique(np.concatenate([edge, edge[:, ::-1]]), axis=0)
    return edge[:, 1], np.searchsorted(edge[:, 0], np.arange(count + 1))


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit normals at the points of a mesh of quads or triangles, weighted by the faces' areas."""
    p = points[faces].astype(np.float64)
    face = np.cross(p[:, 2] - p[:, 0], p[:, 3 if faces.shape[1] == 4 else 1] - p[:, 1 if faces.shape[1] == 4 else 0])
    if faces.shape[1] == 3:
        face = -face
    total = np.stack([np.bincount(faces.ravel(), np.repeat(face[:, k], faces.shape[1]), len(points)) for k in range(3)], axis=1)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-20)


def spill(points: np.ndarray, links: tuple[np.ndarray, np.ndarray], start: int, least: float, limit: int = 200000) -> list[int]:
    """The way water takes out of the hollow around mesh point ``start``: mesh points from there to the first one that is
    ``least`` lower, over the lowest rim. Empty if there is none."""
    near, first = links
    z = points[:, 2]
    came = {start: start}
    heap = [(float(z[start]), start)]
    while heap and len(came) < limit:
        _, at = heapq.heappop(heap)
        if z[at] < z[start] - least:
            way = [at]
            while came[way[-1]] != way[-1]:
                way.append(came[way[-1]])
            return way[::-1]
        for k in near[first[at]:first[at + 1]]:
            if int(k) not in came:
                came[int(k)] = at
                heapq.heappush(heap, (float(z[k]), int(k)))
    return []


def run_over(points: np.ndarray, normals: np.ndarray, links: tuple[np.ndarray, np.ndarray], start: np.ndarray, reach: float,
             step: float, ground: float = 0.0, stop: np.ndarray | None = None, inertia: float = 0.6, hold: float = HOLD,
             limit: int = 20000) -> tuple[np.ndarray, str]:
    """Follow water over a mesh from ``start``, a place on it. Returns the places passed, (n, 3), and why the way ends.

    ``reach`` is the distance over which the surface is averaged and ``step`` the length of a step, both in
    meters. ``stop`` marks mesh points where the way ends. ``ground`` is the height at which the stone meets the soil.
    """
    points = points.astype(np.float64)
    here = np.asarray(start, np.float64)
    k = int(np.argmin(np.linalg.norm(points - here, axis=1)))
    normal = normals[k]
    way, heading = [here.copy()], np.zeros(3)
    lowest, since, patience = here[2], 0, int(np.ceil(2.5 * reach / step)) + 2
    crop = np.zeros(0, np.int64)
    middle, room = here + 1e9, 12.0 * reach
    while len(way) < limit:
        if np.linalg.norm(here - middle) > room - 3.0 * reach:
            middle = here.copy()
            crop = np.nonzero((np.abs(points - middle) < room).all(axis=1))[0]
        far = np.linalg.norm(points[crop] - here, axis=1)
        weight = np.exp(-(far / reach) ** 2) * (normals[crop] @ normal > 0.1) * (far < 3.0 * reach)
        if weight.sum() < 1e-6:
            weight = np.exp(-(far / reach) ** 2) + 1e-300
        weight = weight / weight.sum()
        normal = weight @ normals[crop]
        normal = normal / max(np.linalg.norm(normal), 1e-12)
        here = here - ((here - weight @ points[crop]) @ normal) * normal
        way[-1] = here.copy()
        nearest = int(crop[far.argmin()])
        if here[2] <= ground:
            return np.array(way), GROUND
        if stop is not None and stop[nearest]:
            return np.array(way), CRACK
        if normal[2] < hold:
            return np.array(way), OVERHANG
        since = 0 if here[2] < lowest - 1e-6 else since + 1
        lowest = min(lowest, here[2])
        down = np.array([0.0, 0.0, -1.0]) + normal[2] * normal
        size = np.linalg.norm(down)
        if since > patience or size < 1e-9:
            # Standing in a hollow: back to its lowest point, and out over the rim.
            low = int(np.argmin([p[2] for p in way]))
            way = way[:low + 1]
            pool = int(np.argmin(np.linalg.norm(points - way[-1], axis=1)))
            out = spill(points, links, pool, max(0.2 * reach, points[pool, 2] - way[-1][2] + 0.1 * reach))
            if not out:
                return np.array(way), HOLLOW
            for p in out:
                way.append(points[p].copy())
                if stop is not None and stop[p]:
                    return np.array(way), CRACK
            here, normal = points[out[-1]].copy(), normals[out[-1]]
            heading = points[out[-1]] - points[out[-2]]
            heading = heading / max(np.linalg.norm(heading), 1e-12)
            lowest, since = here[2], 0
            way.append(here.copy())
            continue
        heading = heading - (heading @ normal) * normal
        heading = inertia * heading + (1.0 - inertia) * down / size
        heading = heading / max(np.linalg.norm(heading), 1e-12)
        here = here + step * heading
        way.append(here.copy())
    return np.array(way), LONG


def land_on(points: np.ndarray, normals: np.ndarray, x: float, y: float) -> np.ndarray:
    """The place on a mesh where a drop that falls at (x, y) lands: the highest upward-facing point there."""
    up = normals[:, 2] > 0.0
    far = np.hypot(points[:, 0] - x, points[:, 1] - y)
    near = up & (far < max(2.0 * far[up].min(), 0.01))
    k = int(np.argmax(np.where(near, points[:, 2], -np.inf)))
    return np.array([x, y, points[k, 2]], np.float64)


def prepare(rock) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Normals and neighbors of a rock's mesh, for :func:`drop_on_rock`. They take longer than a drop does."""
    return vertex_normals(rock.points, rock.quads), neighbors(rock.quads, len(rock.points))


def drop_on_rock(rock, start, crack: float | None = None, ground: float = 0.0, reach: float | None = None, inertia: float = 0.6,
                 hold: float = HOLD, prepared=None) -> Path:
    """The way of a drop that lands on a rock.

    ``rock`` is what ``geosky.ground.rock_shape.make_rock`` returns, at one age. ``start`` is (x, y) under a falling drop or a
    place (x, y, z) on the stone. ``crack`` is how enclosed the surface must be (its ``cavity``, 0 to 1) to end the
    way there; without it the drop runs on through hollows and cracks alike. From an overhang the drop falls to the ground.
    ``prepared`` is what :func:`prepare` returns; pass it to follow several drops on one rock.
    """
    faces = rock.quads
    normals, links = prepared or prepare(rock)
    side = np.linalg.norm(rock.points[faces[:, 0]] - rock.points[faces[:, 1]], axis=1).mean()
    reach = reach or max(1.5 * side, 0.004)
    place = land_on(rock.points, normals, *start) if len(start) == 2 else np.asarray(start, np.float64)
    stop = None if crack is None else rock.cavity > crack
    points, end = run_over(rock.points, normals, links, place, reach, 0.5 * reach, ground, stop, inertia, hold)
    way = Path(points, speed.sliding_time(points, "rock"), np.full(len(points) - 1, ON, np.int8), end)
    if end == OVERHANG:
        foot = np.array([points[-1, 0], points[-1, 1], ground])
        fall = float(speed.falling_time(max(points[-1, 2] - ground, 0.0)))
        way = way.then(Path(np.stack([points[-1], foot]), np.array([0.0, fall]), np.array([FALLING], np.int8), OVERHANG))
    return way


def through_crack(way: Path, cavity: np.ndarray, points: np.ndarray, deep: float) -> Path:
    """Mark the stretches of a way that run where the surface is more enclosed than ``deep`` as inside."""
    at = np.array([int(np.argmin(np.linalg.norm(points - p, axis=1))) for p in way.points[:-1]])
    state = np.where((way.state == ON) & (cavity[at] > deep), INSIDE, way.state)
    return Path(way.points, way.time, state, way.end, dict(way.notes))
