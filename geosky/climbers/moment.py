"""A climber as it stands at one age, on one day of the year. NumPy only.

Growth (grow.py) gives each piece of stem the moment it was made, counted in seasons of growth. The moment to show
is on the same clock: a plant of age 6 in the middle of its growing season is at 5.5, and at 6 from the end of that season
until the next one starts. Everything here is a smooth function of that number and of the time of year, so an age or a
season that changes a little changes the plant a little: tips lengthen, leaves open from nothing, a leaf's color turns on its own
days, and stems put on wood for as long as there are leaves beyond them.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..trees.phenology import Calendar, _ramp, extension, leaf_fall_time
from ..trees.topology import unit_hash
from .axes import Shoots
from .grow import AIR, CLING, TWINE, spur_years
from .support import UP, unit

CALENDARS: dict[str, Calendar] = {
    "ivy": Calendar("Evergreen, growing from late April to September; the oldest leaves go in early summer.",
                    shoots=(0.30, 0.72), second_flush=None, leaf_out=(0.30, 0.45), unfold=0.08, turn=None, leaf_fall=(0.38, 0.60),
                    wood=(0.30, 0.74), branch_fall=(0.0, 0.2)),
    "creeper": Calendar("In leaf by early May, scarlet from the end of September, bare by late November.",
                        shoots=(0.29, 0.66), second_flush=None, leaf_out=(0.29, 0.38), unfold=0.07, turn=(0.69, 0.86), leaf_fall=(0.79, 0.92),
                        wood=(0.30, 0.72), branch_fall=(0.0, 0.2)),
    "wisteria": Calendar("In flower in the first half of May, as the leaves unfold; yellow in late October.",
                         shoots=(0.32, 0.68), second_flush=None, leaf_out=(0.325, 0.40), unfold=0.08, turn=(0.78, 0.88), leaf_fall=(0.81, 0.92),
                         wood=(0.32, 0.72), branch_fall=(0.0, 0.2)),
}
#: when the first flower cluster opens and the last one is over
BLOOM = {"wisteria": (0.295, 0.425)}
#: seasons that a new leaf takes to open, and over which one that goes shrinks away
OPENING, GOING = 0.12, 0.05
#: the gap between the last leaf of one season and the first of the next, on the clock of growth
REST = 0.13
#: seasons a dead stem stays on before it is gone
DECAY = (1.5, 3.0)


@dataclass
class Stems:
    """The stems that are there, as nodes joined by ``parent``. ``pos`` is the middle of the stem."""

    pos: np.ndarray
    normal: np.ndarray          # away from the support
    heading: np.ndarray
    parent: np.ndarray
    radius: np.ndarray
    shoot: np.ndarray
    index: np.ndarray
    order: np.ndarray
    kind: np.ndarray
    light: np.ndarray
    age: np.ndarray             # seasons since the shoot reached this place
    away: np.ndarray            # meters from the root along the stem
    key: np.ndarray             # number of the node, the same at every moment

    def __len__(self) -> int:
        return len(self.pos)


def clock(cal: Calendar, age: float, season: float) -> float:
    """The moment on the clock of growth."""
    return max(float(age) - 1.0, 0.0) + float(extension(cal, float(season)))


def seasons(age: float) -> int:
    """How many seasons have to be worked out to show a plant of this age at any time of the year."""
    return int(np.floor(max(float(age), 1.0) + 1e-9)) + (0 if float(age) == np.floor(age) else 1)


def at(plant, age: float, season: float) -> SimpleNamespace:
    """``stems``, ``leaves``, ``flowers`` and ``holdfasts`` of a grown plant at an age in years and a time of the year (0 to 1)."""
    cal = CALENDARS[plant.params.calendar]
    now = clock(cal, age, season)
    stems, where = _stems(plant, now, float(age))
    leaves = _leaves(plant, stems, where, now, float(age), float(season), cal)
    flowers = _flowers(plant, stems, where, float(age), float(season))
    return SimpleNamespace(stems=stems, leaves=leaves, flowers=flowers, holdfasts=_holdfasts(plant, stems), age=float(age), season=float(season))


# ---------------------------------------------------------------------------- stems
def _leaf_years(plant, now: float) -> np.ndarray:
    """Square meters of leaf times seasons that each node has carried so far."""
    n, p = plant, plant.params
    size = np.bincount(plant.leaves.node, np.where(plant.leaves.slot == 0, plant.leaves.size ** 2, 0.0), len(n))
    past = np.maximum(now - n.until, 0.0)
    first = np.minimum(past, p.leaf_life if p.evergreen else 1.0)
    later = np.clip(past - 1.0, 0.0, spur_years(np.arange(len(n)), p, plant.seed)) * p.spur_leaves
    return 0.55 * plant.length ** 2 * size * (first + later)


def _stems(plant, now: float, age: float) -> tuple[Stems, np.ndarray]:
    n, p = plant, plant.params
    shoots = Shoots(n.parent, n.shoot, n.index, n.order)
    radius = np.sqrt(p.tip_radius ** 2 + p.girth * 1e-4 / np.pi * shoots.total(_leaf_years(plant, now)))
    gone = _ramp(now - shoots.highest(plant.last), *DECAY)
    grown = np.clip((now - n.from_) / np.maximum(n.until - n.from_, 1e-9), 0.0, 1.0)
    # a new tip is thinner still
    radius = radius * (1.0 - gone) * (0.55 + 0.45 * _ramp(now - n.from_, 0.0, 0.25))
    shown = ((n.from_ < now) | (n.parent < 0)) & (gone < 1.0)
    parent = np.maximum(n.parent, 0)
    pos = n.pos[parent] + (n.pos - n.pos[parent]) * np.where(n.parent < 0, 1.0, grown)[:, None]
    where = np.cumsum(shown) - 1
    where[~shown] = -1
    rows = np.nonzero(shown)[0]
    pos, normal, radius, kind = pos[rows], n.normal[rows], radius[rows], n.kind[rows]
    before = np.where(n.parent[rows] >= 0, where[parent[rows]], -1)
    after = np.where(n.next[rows] >= 0, where[np.maximum(n.next[rows], 0)], -1)
    pos, normal = plant.support.carry(pos, normal)
    held = np.isin(kind, (CLING, TWINE))
    # stems straighten as they thicken, and stay outside what they grow on
    same = (before >= 0) & (n.shoot[rows] == n.shoot[rows][np.maximum(before, 0)])
    inner = (same | (n.index[rows] == 1)) & (after >= 0)
    give = 0.5 * np.clip(radius / 0.022, 0.0, 1.0) ** 1.5 * inner
    if (give > 0.02).any():
        for _ in range(10):
            middle = 0.5 * (pos[np.maximum(before, 0)] + pos[np.maximum(after, 0)])
            pos = pos + give[:, None] * (middle - pos)
        moved = np.nonzero(held & (give > 0.02))[0]
        near = plant.support.shown.near(pos[moved])
        on = np.isfinite(near.gap)
        pos[moved[on]], normal[moved[on]] = near.foot[on], near.normal[on]
    rise = np.where(held, 1.0 - 0.8 * p.fuse * np.clip(radius / 0.01, 0.0, 1.0), 0.0)
    pos = pos + (rise * radius + np.where(held, plant.support.crust(pos), 0.0))[:, None] * normal
    heading = pos - pos[np.maximum(before, 0)]
    far = np.linalg.norm(heading, axis=1)
    heading = np.where((far > 1e-5)[:, None], heading / np.maximum(far, 1e-9)[:, None], n.heading[rows])
    return Stems(pos=pos, normal=normal, heading=heading, parent=before, radius=radius, shoot=n.shoot[rows], index=n.index[rows], order=n.order[rows], kind=kind,
                 light=n.light[rows], age=np.maximum(now - n.until[rows], 0.0), away=n.away[rows], key=rows), where


# --------------------------------------------------------------------------- leaves
def _leaves(plant, stems: Stems, where: np.ndarray, now: float, age: float, season: float, cal: Calendar) -> SimpleNamespace:
    n, p, leaf = plant, plant.params, plant.leaves
    rand = lambda k: unit_hash(leaf.key, plant.seed * 13 + 500 + k)                  # noqa: E731
    born, first = n.until[leaf.node], leaf.slot == 0
    lasts = spur_years(np.arange(len(n)), p, plant.seed)[leaf.node]
    key, turned = leaf.key.copy(), np.zeros(len(leaf))
    if p.evergreen:
        life = p.leaf_life * (0.65 + 0.7 * rand(0))
        since = now - born - np.where(first, 0.0, 1.0 + 0.9 * rand(1))
        # a spur makes a new leaf when the old one has gone
        turn = np.where(first, 0, np.floor(np.maximum(since, 0.0) / life)).astype(np.int64)
        lived = since - turn * life
        opened = _ramp(lived, 0.0, OPENING) * _ramp(life - lived, 0.0, GOING) * np.where(first, 1.0, _ramp(lasts - since, 0.0, GOING))
        young = 1.0 - _ramp(lived, 0.10, 0.45)
        key = key + turn * 1_000_003
    else:
        # seasons before this one, 0 or less on this season's own shoots
        old = age - 1.0 - born
        fresh, lived = 1.0 - _ramp(old, 0.0, REST), now - born
        starts = cal.leaf_out[0] + (cal.leaf_out[1] - cal.leaf_out[0]) * rand(1)
        grown = np.where(first, _ramp(lived, 0.0, OPENING), _ramp(season, 0.0, 0.0) * _ramp(season - starts, 0.0, cal.unfold))
        opened = grown * np.where(first, fresh, (1.0 - fresh) * _ramp(lasts - old, 0.0, GOING))
        young = np.where(first, 1.0 - _ramp(lived, 0.03, 0.22), 1.0 - _ramp(season - starts, 0.02, 2.0 * cal.unfold))
        # leaves in the light turn first
        rank = np.clip(0.55 * rand(2) + 0.45 * (1.0 - np.clip(leaf.light / 0.7, 0.0, 1.0)), 0.0, 1.0)
        if cal.turn:
            days = 0.45 * (cal.turn[1] - cal.turn[0])
            starts = cal.turn[0] + rank * (cal.turn[1] - cal.turn[0] - days)
            turned = _ramp(season - starts, 0.0, days)
        falls = leaf_fall_time(cal, np.clip(0.75 * rand(3) + 0.25 * rank, 0.0, 0.9999))
        opened = opened * np.where(season < 0.5 * cal.leaf_out[0], 0.0, _ramp(falls - season, 0.0, 0.004))
    node = where[leaf.node]
    keep = np.ones(len(leaf), bool)
    grow = 1.0
    if p.simplify > 0.0:
        # leave out leaves by their number, each fading as its turn comes, and let the others cover for them
        keep_share = 1.0 - p.simplify
        order = unit_hash(leaf.key, plant.seed + 77)
        grow = np.clip((keep_share * 1.06 - order) / 0.06, 0.0, 1.0) / np.sqrt(keep_share)
        keep = grow > 0.0
        grow = grow[keep]
    keep &= (node >= 0) & (opened > 0.02)
    if p.simplify > 0.0:
        grow = np.clip((keep_share * 1.06 - order[keep]) / 0.06, 0.0, 1.0) / np.sqrt(keep_share)
    node = node[keep]
    open_ = opened[keep]
    size = leaf.size[keep] * open_ * grow
    # the stalk lengthens with the blade
    stem, thick = stems.pos[node], stems.radius[node]
    offset = leaf.offset[keep]
    along = unit(offset)
    foot = stem + along * thick[:, None] * 0.7
    base = stem + offset * (0.35 + 0.65 * open_)[:, None] + along * thick[:, None]
    # a leaf that opens is folded along its shoot first
    tip = unit(leaf.tip[keep] + (0.9 * (1.0 - open_))[:, None] * stems.heading[node])
    face = leaf.face[keep]
    face = unit(face - (face * tip).sum(axis=1, keepdims=True) * tip)
    return SimpleNamespace(foot=foot, base=base, tip=tip, face=face, size=size, opened=open_, plain=leaf.plain[keep], light=leaf.light[keep],
                           turned=turned[keep], young=young[keep], key=key[keep], rand=unit_hash(key[keep], plant.seed + 3),
                           shade=1.0 - 0.5 * leaf.light[keep], stem=node)


# -------------------------------------------------------------------------- flowers
def _flowers(plant, stems: Stems, where: np.ndarray, age: float, season: float) -> SimpleNamespace:
    """Flower clusters on short shoots of older wood. ``stage`` runs from 0 (a cone of buds) to 1 (over)."""
    n, p = plant, plant.params
    none = SimpleNamespace(base=np.zeros((0, 3)), way=np.zeros((0, 3)), size=np.zeros(0), stage=np.zeros(0), key=np.zeros(0, np.int64), light=np.zeros(0))
    if p.flowers == "none" or p.calendar not in BLOOM or p.flowering <= 0.0:
        return none
    start, end = BLOOM[p.calendar]
    rows = np.nonzero(n.leaf & (where >= 0))[0]
    old = age - 1.0 - n.until[rows]
    ready = _ramp(age, p.flowers_from - 0.5, p.flowers_from + 1.5) * _ramp(old, 0.0, REST) * _ramp(spur_years(np.arange(len(n)), p, plant.seed)[rows] + 3.0 - old, 0.0, GOING)
    ready = ready * _ramp(ready * p.flowering - unit_hash(rows, plant.seed + 61), 0.0, 0.03)
    late = 0.28 * (end - start) * unit_hash(rows, plant.seed + 62) + 0.10 * (end - start) * (1.0 - np.clip(n.light[rows] / 0.6, 0.0, 1.0))
    stage = (season - start - late) / (0.62 * (end - start))
    keep = (ready > 0.05) & (stage > 0.0) & (stage < 1.0)
    rows, stage, ready = rows[keep], stage[keep], ready[keep]
    node = where[rows]
    aloft = np.isin(stems.kind[node], AIR)
    turn = 2.0 * np.pi * unit_hash(rows, plant.seed + 63)
    normal, heading = stems.normal[node], stems.heading[node]
    # from a loose shoot they hang below it or beside it
    around = np.cos(turn)[:, None] * normal + np.sin(turn)[:, None] * np.cross(heading, normal)
    out = np.where(aloft[:, None], unit(around - (0.15 + np.maximum(around @ UP, 0.0))[:, None] * UP), unit(normal + 0.5 * np.cos(turn)[:, None] * np.cross(heading, normal)))
    base = stems.pos[node] + (stems.radius[node] + 0.02 + 0.05 * unit_hash(rows, plant.seed + 64) * ~aloft)[:, None] * out
    way = unit(-UP + 0.28 * out + 0.1 * (unit_hash(rows, plant.seed + 65)[:, None] - 0.5) * heading)
    size = 0.72 + 0.5 * unit_hash(rows, plant.seed + 66)
    # none where it would lie on the ground
    size = size * _ramp((base[:, 2] - plant.support.ground(base)) / (p.flower_length * size), 1.0, 1.3)
    size = size * ready * _ramp(stage, -0.02, 0.10)
    keep = size > 1e-3
    return SimpleNamespace(base=base[keep], way=way[keep], size=size[keep], stage=stage[keep], key=rows[keep], light=stems.light[node][keep])


# ------------------------------------------------------------------------ holdfasts
def _holdfasts(plant, stems: Stems) -> SimpleNamespace:
    """Where the stem takes hold: ``rootlets`` all along it, ``pads`` beside two leaves out of three."""
    p = plant.params
    held = (stems.kind == CLING) & (stems.parent >= 0)
    if p.holdfast == "none":
        held[:] = False
    elif p.holdfast == "pads":
        held &= plant.leaf[stems.key] & (unit_hash(stems.key, plant.seed + 71) < 0.7)
    else:
        held &= unit_hash(stems.key, plant.seed + 71) < 0.85
    row = np.nonzero(held)[0]
    size = _ramp(stems.age[row], 0.02, 0.3) * (0.7 + 0.6 * unit_hash(stems.key[row], plant.seed + 72))
    if p.holdfast == "rootlets":
        size = size * (0.6 + 0.6 * np.clip(stems.radius[row] / 0.006, 0.0, 2.5))
    normal, heading = stems.normal[row], stems.heading[row]
    heading = unit(heading - (heading * normal).sum(axis=1, keepdims=True) * normal)
    side = np.where(plant.side[stems.key[row]] > 0, -1.0, 1.0)
    foot = stems.pos[row] - normal * (stems.radius[row] * 0.75)[:, None]
    if p.holdfast == "rootlets":
        # under a thick stem they show as a fringe along one edge or the other
        edge = np.where(unit_hash(stems.key[row], plant.seed + 73) < 0.5, -1.0, 1.0) * np.clip((stems.radius[row] - 0.002) / 0.004, 0.0, 1.0)
        foot = foot + (0.95 * edge * stems.radius[row])[:, None] * np.cross(heading, normal)
    keep = size > 0.05
    return SimpleNamespace(base=foot[keep], normal=normal[keep], heading=heading[keep], side=side[keep], size=size[keep], radius=stems.radius[row][keep],
                           key=stems.key[row][keep], light=stems.light[row][keep], age=stems.age[row][keep])
