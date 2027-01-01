"""Stems and leaf stalks of a climber as surfaces, as fine as they are seen. NumPy only.

``grain`` is a function that gives the width of a pixel in meters at places on the plant (:meth:`~geosky.plants.parts.Eyes.grain`).
"""

from __future__ import annotations

import numpy as np

from ...trees.mesh import _curved
from ...trees.topology import unit_hash
from ..parts import Surface, unit

#: a pixel this wide, in meters, or wider leaves the curve between two nodes straight; below the second it is divided again
CURVED = (0.002, 0.0006)
#: the thinnest stem that is drawn as it is, in pixels; of thinner ones a share is drawn, as much thicker
THREAD = 0.5


def stand_in(number: np.ndarray, share: np.ndarray, power: int) -> np.ndarray:
    """How much larger to draw each of many small things when only a ``share`` of them is drawn, so that they still cover as much, by
    their width (``power`` 1) or their area (2). 0 is left out. ``number`` is a lasting random number of each from 0 to 1, and as its turn
    comes a thing shrinks away instead of vanishing."""
    soft = 0.3 * share
    fade = np.clip((share + soft - number) / soft, 0.0, 1.0)
    last = np.clip((share + soft - 1.0) / soft, 0.0, 1.0)
    return fade / (share + soft / (power + 1) * (1.0 - last ** (power + 1))) ** (1.0 / power)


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


def stems(now, fuse: float, grain, seed: int = 0) -> Surface:
    """The stems of a moment (moment.py), with the attributes that the bark material of the trees reads."""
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
    source = np.where(start & np.append(start[1:], True), row, source)
    center, radius = s.pos[row].copy(), s.radius[source]
    center[s.parent[row] < 0, 2] -= 0.04                                # and the first of all in the ground
    center, radius, row, chain, source = _as_fine_as_seen(center, radius, row, chain, source, start, grain, seed)
    if not len(row):
        return Surface.of("stems", "bark", np.zeros((0, 3)), np.zeros((0, 4)), {k: np.zeros((0, 3) if k == "gs_rest" else 0) for k in
                                                                               ("gs_rest", "gs_radius", "gs_age", "gs_branch", "gs_order", "gs_light")})
    start = np.append(True, chain[1:] != chain[:-1])
    end = np.append(start[1:], True)
    before, after = np.where(start, np.arange(len(row)), np.arange(len(row)) - 1), np.where(end, np.arange(len(row)), np.arange(len(row)) + 1)
    tangent = unit(center[after] - center[before] + 1e-9 * s.heading[row])
    u = s.normal[row] - (s.normal[row] * tangent).sum(axis=1, keepdims=True) * tangent
    u = unit(np.where(np.linalg.norm(u, axis=1, keepdims=True) > 0.05, u, np.cross(tangent, tangent[:, [1, 2, 0]] + 1e-3)))
    v = np.cross(tangent, u)
    radius = np.where(end, 0.35 * radius, radius)
    # as many sides as leave a quarter of a pixel between the polygon and the round
    first, number = np.nonzero(start)[0], np.cumsum(start) - 1
    wide = np.maximum.reduceat(radius, first) / np.minimum.reduceat(grain(center), first)
    sides = np.clip(np.ceil(np.pi * np.sqrt(2.0 * wide)), 3, 32).astype(np.int64)[number]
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
    lowest = np.cumsum(sides) - sides
    cap = np.repeat(tips, sides[tips])
    caps = lowest[cap] + np.arange(len(cap)) - np.repeat(np.cumsum(sides[tips]) - sides[tips], sides[tips])
    total = np.concatenate([np.full(len(quads), 4), sides[tips]]).astype(np.int64)
    attributes = {
        "gs_rest": np.stack([r * np.cos(angle), r * np.sin(angle), along[ring] + 97.0 * rand[ring]], axis=1),
        "gs_radius": r, "gs_age": s.age[source][ring], "gs_branch": rand[ring], "gs_order": np.minimum(s.order[source], 8)[ring].astype(float) + 1.0,
        "gs_light": s.light[row][ring],
    }
    return Surface("stems", "bark", points, np.concatenate([quads.ravel(), caps]), np.cumsum(total) - total, attributes)


def _as_fine_as_seen(center, radius, row, chain, source, start, grain, seed: int) -> tuple:
    """The rings of every shoot, fewer where it is far and more where it is close. Each shoot is treated as a whole, by the camera
    that sees it finest."""
    first, number = np.nonzero(start)[0], np.cumsum(start) - 1
    size = np.diff(np.append(first, len(row)))
    fine = np.minimum.reduceat(grain(center), first)
    length = np.add.reduceat(np.where(start, 0.0, np.linalg.norm(center - np.roll(center, 1, axis=0), axis=1)), first)
    # shoots thinner than a thread: a share of them stands for all
    thread = 2.0 * np.maximum.reduceat(radius, first) / fine
    share = np.clip(thread / THREAD, 0.04, 1.0)
    wider = stand_in(unit_hash(chain[first], seed + 93), share, 1)
    radius = radius * wider[number]
    # a ring for every two or three pixels is enough
    every = np.exp2(np.floor(np.log2(np.clip(2.5 * fine * np.maximum(size - 1, 1) / np.maximum(length, 1e-6), 1.0, 16.0)))).astype(np.int64)
    run = np.arange(len(row)) - first[number]
    keep = (wider > 0.0)[number] & ((run % every[number] == 0) | np.append(start[1:], True))
    out = []
    times = np.where(fine < CURVED[1], 4, np.where(fine < CURVED[0], 2, 1))[number]
    for pieces in (1, 2, 4):
        take = np.nonzero(keep & (times == pieces))[0]
        if len(take) and pieces > 1:
            middle, thick, came = _curved(center[take], radius[take], chain[take], pieces)
            out.append((middle, thick, row[take][came], chain[take][came], source[take][came]))
        elif len(take):
            out.append((center[take], radius[take], row[take], chain[take], source[take]))
    return tuple(np.concatenate(rows) for rows in zip(*out)) if out else (center[:0], radius[:0], row[:0], chain[:0], source[:0])


def stalks(leaf, width: float, grain) -> Surface:
    """The stalks of leaves: each leaves its stem outward and bends into the direction of its blade. Where a stalk is far below a
    pixel it is left out."""
    fine = grain(leaf.base)
    seen = width * np.sqrt(leaf.size) / fine
    made = [_stalks(leaf, rows, width, pieces, sides) for pieces, sides, rows in
            ((3, 3, np.nonzero((seen > 0.22) & (seen <= 2.5))[0]), (5, 6, np.nonzero(seen > 2.5)[0]))]
    return Surface.join(made)


def _stalks(leaf, rows: np.ndarray, width: float, pieces: int, sides: int) -> Surface:
    base, foot, tip, face = leaf.base[rows], leaf.foot[rows], leaf.tip[rows], leaf.face[rows]
    reach = np.linalg.norm(base - foot, axis=1)
    knee = base - tip * (0.45 * reach)[:, None] - 0.15 * reach[:, None] * face
    t = np.tile(np.linspace(0.0, 1.0, pieces + 1), len(rows))
    who = np.repeat(np.arange(len(rows)), pieces + 1)
    a, b, c = foot[who], knee[who], base[who]
    w = t[:, None]
    center = (1 - w) ** 2 * a + 2 * w * (1 - w) * b + w ** 2 * c
    tangent = unit((1 - w) * (b - a) + w * (c - b) + 1e-9)
    u = np.cross(tangent, face[who] + 1e-3)
    u = unit(np.where(np.linalg.norm(u, axis=1, keepdims=True) > 0.05, u, np.cross(tangent, tangent[:, [1, 2, 0]] + 1e-3)))
    radius = 0.5 * width * np.sqrt(leaf.size[rows])[who] * (1.15 - 0.3 * t)
    points, quads, ring, _, _ = _tubes(center, radius, u, np.cross(tangent, u), who, np.full(len(who), sides))
    own = rows[who][ring]
    return Surface("stalks", "stalk", points, quads.ravel(), np.arange(len(quads), dtype=np.int64) * 4,
                   {"gs_light": leaf.light[own], "gs_rand": leaf.rand[own], "gs_turned": leaf.turned[own], "gs_along": t[ring]})
