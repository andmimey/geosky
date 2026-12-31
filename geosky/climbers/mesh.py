"""Stems and leaf stalks of a climber as arrays ready for a mesh. NumPy only."""

from __future__ import annotations

import numpy as np

from ..trees.mesh import MeshData, _curved
from ..trees.topology import unit_hash
from .support import unit

#: sides of a stem by its radius in meters, for each level of detail
SIDES = {"low": ((0.004, 3), (0.012, 5), (0.03, 7), (9.0, 10)),
         "medium": ((0.002, 4), (0.005, 6), (0.015, 9), (0.03, 14), (9.0, 20)),
         "high": ((0.002, 6), (0.005, 9), (0.015, 14), (0.03, 22), (9.0, 32))}


def _tubes(center, radius, u, v, chain, sides, squash=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rings of points around ``center`` and the quads between those of one ``chain``, which lie one after another.

    Returns the points, the quads, and for each point its ring, its angle and its distance from the middle."""
    first = np.cumsum(sides) - sides
    ring = np.repeat(np.arange(len(center)), sides)
    k = np.arange(len(ring)) - first[ring]
    angle = 2.0 * np.pi * k / sides[ring]
    r = radius[ring]
    flat = r * np.cos(angle) * (1.0 if squash is None else 1.0 - squash[ring])
    wide = r * np.sin(angle) * (1.0 if squash is None else 1.0 + 0.3 * squash[ring])
    points = center[ring] + flat[:, None] * u[ring] + wide[:, None] * v[ring]
    joined = np.append(chain[1:] == chain[:-1], False)
    a = np.nonzero(joined[ring])[0]
    turn = np.where(k[a] + 1 == sides[ring[a]], 1 - sides[ring[a]], 1)
    up = sides[ring[a]]
    return points, np.stack([a, a + turn, a + turn + up, a + up], axis=1), ring, angle, r


def stems(now, fuse: float = 0.0, detail: str = "medium", seed: int = 0) -> MeshData:
    """The stems of a moment (moment.py) as one mesh, with the attributes that the bark material of the trees reads."""
    s = now.stems
    on = np.arange(len(s))
    # each shoot begins inside the stem it grew from
    foot = np.nonzero((s.parent >= 0) & (s.shoot[s.parent] != s.shoot))[0]
    row = np.concatenate([on, s.parent[foot]])
    chain = np.concatenate([s.shoot[on], s.shoot[foot]])
    place = np.concatenate([s.index[on], s.index[foot] - 1])
    order = np.lexsort((place, chain))
    row, chain = row[order], chain[order]
    start = np.append(True, chain[1:] != chain[:-1])
    source = np.where(start, np.append(row[1:], row[-1]), row)          # at its foot a shoot is as thin as itself
    center, radius = s.pos[row].copy(), s.radius[source]
    center[s.parent[row] < 0, 2] -= 0.04                                # and the first of all in the ground
    if detail == "low":
        # every other ring
        run = np.arange(len(row)) - np.maximum.accumulate(np.where(start, np.arange(len(row)), 0))
        keep = (run % 2 == 0) | np.append(start[1:], True)
        row, chain, source, center, radius, start = row[keep], chain[keep], source[keep], center[keep], radius[keep], start[keep]
    elif detail == "high":
        center, radius, came = _curved(center, radius, chain, 2)
        row, chain, source = row[came], chain[came], source[came]
        start = np.append(True, chain[1:] != chain[:-1])
    if not len(row):
        return MeshData(np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 2)), {})
    end = np.append(start[1:], True)
    before, after = np.where(start, np.arange(len(row)), np.arange(len(row)) - 1), np.where(end, np.arange(len(row)), np.arange(len(row)) + 1)
    tangent = unit(center[after] - center[before])
    u = s.normal[row] - (s.normal[row] * tangent).sum(axis=1, keepdims=True) * tangent
    u = unit(np.where(np.linalg.norm(u, axis=1, keepdims=True) > 0.05, u, np.cross(tangent, tangent[:, [1, 2, 0]] + 1e-3)))
    v = np.cross(tangent, u)
    radius = np.where(end, 0.35 * radius, radius)
    number = np.cumsum(start) - 1
    thickest = np.maximum.reduceat(radius, np.nonzero(start)[0])[number]
    limits, counts = np.array([a for a, _ in SIDES[detail]]), np.array([b for _, b in SIDES[detail]])
    sides = counts[np.searchsorted(limits, thickest)]
    held = np.isin(s.kind[row], (0, 1))
    squash = np.where(held, 0.45 * fuse * np.clip((radius - 0.002) / 0.012, 0.0, 1.0), 0.0)
    step = np.where(start, 0.0, np.linalg.norm(center - center[before], axis=1))
    along = np.cumsum(step)
    along = along - along[np.maximum.accumulate(np.where(start, np.arange(len(row)), 0))]
    rand = unit_hash(chain, seed + 91)
    points, quads, ring, angle, r = _tubes(center, radius, u, v, chain, sides, squash)
    # old stems are not round: ridges run along them, and they swell and shrink
    big = np.clip((r - 0.004) / 0.02, 0.0, 1.0)
    phase = 2.0 * np.pi * rand[ring]
    bulge = 1.0 + big * (0.10 * np.cos(2.0 * angle + phase + 3.0 * along[ring]) + 0.07 * np.cos(3.0 * angle + 2.0 * phase - 5.0 * along[ring])
                         + 0.05 * np.sin(23.0 * along[ring] + phase))
    points = center[ring] + (points - center[ring]) * bulge[:, None]
    # close the tips
    tips = np.nonzero(end)[0]
    first = np.cumsum(sides) - sides
    cap = np.repeat(tips, sides[tips])
    cap_loops = first[cap] + np.arange(len(cap)) - np.repeat(np.cumsum(sides[tips]) - sides[tips], sides[tips])
    loops = np.concatenate([quads.ravel(), cap_loops])
    total = np.concatenate([np.full(len(quads), 4), sides[tips]]).astype(np.int64)
    attributes = {
        "gs_rest": np.stack([r * np.cos(angle), r * np.sin(angle), along[ring] + 97.0 * rand[ring]], axis=1),
        "gs_radius": r, "gs_age": s.age[source][ring], "gs_branch": rand[ring], "gs_order": np.minimum(s.order[source], 8)[ring].astype(float) + 1.0,
        "gs_light": s.light[row][ring],
    }
    return MeshData(points, loops, np.cumsum(total) - total, total, None, attributes)


def stalks(now, width: float, detail: str = "medium") -> MeshData:
    """The stalks of all leaves as one mesh: each leaves its stem outward and bends into the direction of its blade."""
    leaf = now.leaves
    n, pieces = len(leaf.size), {"low": 1, "medium": 3, "high": 5}[detail]
    reach = np.linalg.norm(leaf.base - leaf.foot, axis=1)
    knee = leaf.base - leaf.tip * (0.45 * reach)[:, None] - 0.15 * reach[:, None] * leaf.face
    t = np.tile(np.linspace(0.0, 1.0, pieces + 1), n)
    who = np.repeat(np.arange(n), pieces + 1)
    a, b, c = leaf.foot[who], knee[who], leaf.base[who]
    w = t[:, None]
    center = (1 - w) ** 2 * a + 2 * w * (1 - w) * b + w ** 2 * c
    tangent = unit((1 - w) * (b - a) + w * (c - b) + 1e-9)
    u = np.cross(tangent, leaf.face[who] + 1e-3)
    u = unit(np.where(np.linalg.norm(u, axis=1, keepdims=True) > 0.05, u, np.cross(tangent, tangent[:, [1, 2, 0]] + 1e-3)))
    radius = 0.5 * width * np.sqrt(leaf.size)[who] * (1.15 - 0.3 * t)
    sides = np.full(len(who), {"low": 3, "medium": 3, "high": 6}[detail])
    points, quads, ring, _, _ = _tubes(center, radius, u, np.cross(tangent, u), who, sides)
    total = np.full(len(quads), 4, np.int64)
    attributes = {"gs_light": leaf.light[who][ring], "gs_rand": leaf.rand[who][ring], "gs_turned": leaf.turned[who][ring], "gs_along": t[ring]}
    return MeshData(points, quads.ravel(), np.arange(len(quads)) * 4, total, None, attributes)
