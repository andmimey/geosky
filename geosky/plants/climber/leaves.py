"""Where the leaves of a climber are, for good: set out one season after another, each where the fewest are before it.
NumPy only.

A leaf keeps its place, its way of facing and its number for life, so that nothing jumps when the plant is shown a little
older. What a leaf looks like at a moment, and whether it is there at all, is worked out in moment.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...trees.topology import unit_hash
from .crowd import Crowd
from ..parts import UP, unit

#: seasons after which the place of an old leaf carries leaves again, on a short side shoot
LATER = 1
#: places tried for each leaf: turns of its stalk to either side, in radians
TRIES = (0.0, 0.5, -0.5, 1.0, -1.0)


@dataclass
class Leaves:
    """One row for every leaf there will ever be, in the order in which the places come into use."""

    node: np.ndarray            # the node it grows from
    slot: np.ndarray            # 0 for the leaf a shoot made as it grew; 1 and up for those of later seasons at the same node
    offset: np.ndarray          # (n, 3) from the node to the foot of the blade
    tip: np.ndarray             # (n, 3) the way the blade points
    face: np.ndarray            # (n, 3) the way its upper side looks, square to ``tip``
    size: np.ndarray            # blade length against the usual one
    plain: np.ndarray           # 0 for the lobed leaf of a climbing shoot, 1 for the plain one of a flowering shoot
    light: np.ndarray
    key: np.ndarray             # a number the leaf keeps for life

    def __len__(self) -> int:
        return len(self.node)


def _square(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """``v`` without its part along ``axis``, at unit length; any direction square to it where nothing is left."""
    flat = v - (v * axis).sum(axis=1, keepdims=True) * axis
    size = np.linalg.norm(flat, axis=1, keepdims=True)
    other = np.cross(np.where(np.abs(axis[:, 2:3]) < 0.9, UP, np.array([1.0, 0.0, 0.0])), axis)
    return unit(np.where(size > 1e-4, flat, other))


def set_out(climber, length: float) -> Leaves:
    """The leaves of a grown :class:`~geosky.plants.climber.growth.Climber`, whose blades are ``length`` meters long."""
    from .growth import AIR, BUSH

    n, p, light = climber.nodes, climber.p, climber.light
    slots = 1 + p.spur_leaves
    crowd = Crowd(0.45 * length)
    rows = []
    season = np.floor(n.from_).astype(np.int64)
    for year in range(climber.year):
        # leaves of earlier seasons that are still there
        crowd.clear()
        lasts = p.leaf_life if p.evergreen else 1e9
        for row in rows:
            alive = (year - n.until[row["node"]] < lasts) | (row["slot"] > 0)
            crowd.add((n.pos[row["node"]] + row["offset"] + 0.45 * length * row["size"][:, None] * row["tip"])[alive])
        fresh = np.nonzero(n.leaf & (season == year))[0]
        fresh = fresh[np.argsort(n.until[fresh], kind="stable")]
        for first in range(0, len(fresh), max(1, len(fresh) // 6 + 1)):
            node = fresh[first:first + max(1, len(fresh) // 6 + 1)]
            rows.append(_place(climber, node, np.zeros(len(node), np.int64), slots, length, crowd, light, BUSH, AIR))
        old = np.nonzero(n.leaf & (season == year - LATER))[0]
        # a share of the old places goes on; which ones is theirs for good
        old = old[(unit_hash(old, climber.seed + 11) < p.spurs) & (n.kind[old] != BUSH)]
        for slot in range(1, slots):
            rows.append(_place(climber, old, np.full(len(old), slot, np.int64), slots, length, crowd, light, BUSH, AIR))
    if not rows:
        rows = [_place(climber, np.zeros(0, np.int64), np.zeros(0, np.int64), slots, length, crowd, light, BUSH, AIR)]
    return Leaves(**{k: np.concatenate([row[k] for row in rows]) for k in rows[0]})


def _place(climber, node, slot, slots, length, crowd, light, BUSH, AIR) -> dict:
    n, p = climber.nodes, climber.p
    key = node * slots + slot
    draw = lambda k: unit_hash(key, climber.seed * 7 + 100 + k)                       # noqa: E731
    bell = lambda k: 2.0 * (draw(k) + draw(k + 40) + draw(k + 80)) - 3.0              # noqa: E731  (about -3 to 3)
    pos, normal, heading, kind = n.pos[node], n.normal[node], n.heading[node], n.kind[node]
    aloft = np.isin(kind, AIR)
    # around a shoot in the air leaves stand on every side; on a surface they come out left and right
    around = np.where(aloft, n.index[node] / climber.every * 2.4 + 1.3 * slot, 0.0)
    out = np.cos(around)[:, None] * normal + np.sin(around)[:, None] * np.cross(heading, normal)
    side = np.cross(out, heading) * np.where((n.side[node] > 0) ^ (slot % 2 == 1), 1.0, -1.0)[:, None]
    side = np.where(aloft[:, None], out, side)
    share, sun = light.at(pos, np.where(aloft[:, None], 0.2 * out + 0.4 * UP, normal))
    size = np.exp(p.size_variation * 0.55 * bell(0)) * np.where(slot > 0, 0.9, 1.0) * (0.75 + 0.35 * np.clip(share / 0.4, 0.0, 1.0))
    size = np.clip(size, 0.35, 1.6)
    ripe = np.where(kind == BUSH, 0.9 + 0.1 * draw(1), climber.ripe(node, n.until[node] + slot * 2.0) * (0.4 + 0.5 * draw(1)))
    best, spot = np.full(len(node), np.inf), np.zeros((len(node), 3))
    stem_way = np.where((slot > 0)[:, None], 0.0, 0.45) * heading
    for turn in TRIES:
        way = unit(np.cos(turn) * side + np.sin(turn) * heading + stem_way - 0.25 * p.hang * UP)
        reach = p.stalk * length * size * (0.75 + 0.5 * draw(2))
        at = reach[:, None] * way
        taken = crowd.at(pos + at + 0.45 * length * size[:, None] * unit(way - p.hang * UP))
        score = taken + 0.25 * abs(turn) + 0.2 * draw(3)
        # over leaves that are there already the stalk brings the new one farther out, and on level ground stalks stand up
        lift = np.where(aloft, 0.0, np.minimum(0.16 + 0.17 * np.minimum(taken, 4.0) + 0.4 * np.maximum(out @ UP, 0.0), 0.9)) * (reach + 0.25 * length)
        here = np.sqrt(np.maximum(1.0 - (lift / np.maximum(reach, 1e-6)) ** 2, 0.09))[:, None] * at + lift[:, None] * out
        better = score < best
        best, spot = np.where(better, score, best), np.where(better[:, None], here, spot)
    along = unit(spot)
    loose = np.stack([bell(4), bell(5), bell(6)], axis=1) * 0.33 * p.disorder
    down = np.where(aloft, 0.8, 1.0)[:, None] * p.hang * -UP
    tip = unit((1.0 - p.stand) * (down + (1.0 - 0.6 * p.hang) * along) + p.stand * (out + 0.5 * along) + loose)
    face = (1.0 - p.tilt) * out + p.tilt * sun + np.stack([bell(7), bell(8), bell(9)], axis=1) * 0.33 * p.disorder
    face = np.where(aloft[:, None], 0.7 * sun + 0.3 * out + loose, face)
    face = _square(face, tip)
    # no blade looks into its support, or points into it
    into = np.where(aloft, 0.0, np.minimum((tip * out).sum(axis=1) + 0.12 - 0.5 * (spot * out).sum(axis=1) / length, 0.0))
    tip = unit(tip - into[:, None] * out)
    face = _square(face, tip)
    crowd.add(pos + spot + 0.45 * length * size[:, None] * tip)
    return dict(node=node, slot=slot, offset=spot, tip=tip, face=face, size=size, plain=np.clip(ripe, 0.0, 1.0), light=share, key=key)
