"""The year inside a tree.

The growth simulation works in whole years: it decides which buds open, how long each shoot
gets and which branches die. This module spreads one such year over its seasons, so that a tree
can be shown at any moment in between: shoots half out in May, leaves turning in October, the
dead branches of last summer coming down in a winter gale. What happens when depends on the
climate a tree belongs to, which a ``Calendar`` describes. An oak is bare for a third of the
year and makes its whole shoot in a few weeks; a spruce keeps its needles for years and only
its new shoots show the season; an olive grows twice and never stands bare.

Times are fractions of a year counted from midwinter: 0 is the first of January in the north,
0.25 the start of April, 0.5 the start of July.

Only numpy is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .topology import Topology, draw_in, unit_hash


@dataclass(frozen=True)
class Calendar:
    """When things happen in one year of a tree's life. Every pair is (start, end)."""

    description: str
    #: shoots lengthen
    shoots: tuple
    #: (start, end, share): a second flush of growth later in the year, and its share of the shoot
    second_flush: tuple | None
    #: leaves open on wood that does not lengthen this year; leaves on a new shoot open as it grows
    leaf_out: tuple
    #: time one leaf takes from bud to full size
    unfold: float
    #: leaves change color, or None where they do not
    turn: tuple | None
    #: leaves come down: all of them on a deciduous tree, the oldest on an evergreen
    leaf_fall: tuple
    #: wood is laid down, so trunk and branches thicken
    wood: tuple
    #: branches that died last year break off
    branch_fall: tuple
    #: windy spells the leaf fall gathers into
    spells: int = 4


CALENDARS: dict[str, Calendar] = {
    "temperate": Calendar(
        "Broadleaf trees of the temperate zone that make the whole year's shoot in one spring flush: "
        "beech, maple, ash, linden, horse chestnut.",
        shoots=(0.27, 0.47), second_flush=None, leaf_out=(0.27, 0.36), unfold=0.06, turn=(0.74, 0.86),
        leaf_fall=(0.78, 0.91), wood=(0.30, 0.72), branch_fall=(0.0, 0.22)),
    "temperate_oak": Calendar(
        "Oaks: late into leaf, a second flush of shoots in high summer, and brown leaves that hang on "
        "into early winter.",
        shoots=(0.31, 0.47), second_flush=(0.52, 0.61, 0.25), leaf_out=(0.31, 0.39), unfold=0.06,
        turn=(0.78, 0.90), leaf_fall=(0.82, 0.96), wood=(0.30, 0.74), branch_fall=(0.0, 0.24)),
    "temperate_free": Calendar(
        "Pioneer broadleaf trees that go on growing all summer for as long as the weather holds: birch, "
        "poplar, willow, alder.",
        shoots=(0.26, 0.64), second_flush=None, leaf_out=(0.25, 0.33), unfold=0.05, turn=(0.72, 0.82),
        leaf_fall=(0.75, 0.88), wood=(0.28, 0.72), branch_fall=(0.0, 0.22)),
    "conifer": Calendar(
        "Evergreen conifers of cool climates: one flush of new shoots in early summer, needles kept for "
        "years, the oldest shed in autumn, dead branches lost a few at a time all year.",
        shoots=(0.33, 0.55), second_flush=None, leaf_out=(0.33, 0.50), unfold=0.08, turn=None,
        leaf_fall=(0.66, 0.90), wood=(0.33, 0.74), branch_fall=(0.02, 0.92), spells=6),
    "larch": Calendar(
        "Deciduous conifers: soft needles in spring, gold in autumn, bare in winter.",
        shoots=(0.30, 0.58), second_flush=None, leaf_out=(0.27, 0.35), unfold=0.05, turn=(0.76, 0.86),
        leaf_fall=(0.80, 0.92), wood=(0.31, 0.72), branch_fall=(0.0, 0.24)),
    "mediterranean": Calendar(
        "Evergreens of dry-summer climates: growth in spring and again with the autumn rain, old leaves "
        "dropped as summer comes, dead limbs let go in the drought. Olive, cypress, eucalyptus.",
        shoots=(0.14, 0.44), second_flush=(0.70, 0.86, 0.30), leaf_out=(0.14, 0.40), unfold=0.08, turn=None,
        leaf_fall=(0.36, 0.62), wood=(0.12, 0.90), branch_fall=(0.45, 0.80), spells=3),
}


def calendar_for(params) -> Calendar:
    """The calendar a tree follows. ``auto`` picks by how long it keeps its leaves."""
    name = getattr(params, "calendar", "auto")
    if name == "auto":
        name = "conifer" if params.leaf_years > 1 else "temperate"
    return CALENDARS[name]


def _ramp(x, lo: float, hi: float):
    """0 before ``lo``, 1 after ``hi``, and a smooth rise between."""
    t = np.clip((np.asarray(x, dtype=np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def extension(cal: Calendar, time):
    """Share of the year's shoot length that is out at ``time``."""
    first = _ramp(time, *cal.shoots)
    if cal.second_flush is None:
        return first
    start, end, share = cal.second_flush
    return (1.0 - share) * first + share * _ramp(time, start, end)


def when_extended(cal: Calendar, share):
    """The time at which a shoot has reached ``share`` of its length (the inverse of ``extension``)."""
    end = cal.second_flush[1] if cal.second_flush else cal.shoots[1]
    times = np.linspace(cal.shoots[0], end, 513)
    out = extension(cal, times) + np.linspace(0.0, 1e-9, 513)   # strictly rising, so interp can invert it
    return np.interp(np.asarray(share, dtype=np.float64), out, times)


def girth(cal: Calendar, time):
    """Share of the year's thickening that is done at ``time``."""
    return _ramp(time, *cal.wood)


def settle(cal: Calendar, time):
    """How far old wood has moved from last year's position to this year's. Branches sag as shoots
    and leaves load them and stiffen as wood is added, so this follows both."""
    return 0.5 * (extension(cal, time) + girth(cal, time))


def _spells(rand, lo: float, hi: float, spells: int):
    """Spread random numbers 0 to 1 over a window so that they bunch into windy spells, with most
    of each bunch at its start and the largest bunches in the middle of the window."""
    r = np.asarray(rand, dtype=np.float64)
    x = 2.0 * r - 1.0
    mid = 0.5 + 0.5 * np.sign(x) * np.abs(x) ** 1.5
    k = np.minimum(np.floor(mid * spells), spells - 1)
    within = mid * spells - k
    return lo + (hi - lo) * (k + within ** 2.5) / spells


def leaf_out_time(cal: Calendar, rand):
    """When a leaf on old wood opens, for a random number 0 to 1 that belongs to that leaf."""
    return cal.leaf_out[0] + (cal.leaf_out[1] - cal.leaf_out[0]) * np.asarray(rand, dtype=np.float64)


def leaf_fall_time(cal: Calendar, rand):
    """When a leaf that falls this year lets go."""
    return _spells(rand, cal.leaf_fall[0], cal.leaf_fall[1], cal.spells)


def branch_fall_time(cal: Calendar, rand):
    """When a dead branch breaks off."""
    return _spells(rand, cal.branch_fall[0], cal.branch_fall[1], 3)


def withered(time: float, gone_at, wither: float) -> np.ndarray:
    """How much is left at ``time`` of dead wood that comes off at ``gone_at``, from 1 to 0. With ``wither`` it shrinks away over
    that share of the year before, or from the first of January on if it has less time than that; without, it is gone at once."""
    gone_at = np.asarray(gone_at, dtype=np.float64)
    if wither <= 0.0:
        return (time < gone_at).astype(np.float64)
    return 1.0 - _ramp((time - np.maximum(gone_at - wither, 0.0)) / wither, 0.0, 1.0)


def leaf_state(cal: Calendar, time: float, evergreen: bool) -> dict:
    """What the foliage of a whole tree looks like at ``time``, as shares from 0 to 1.

    ``out``: leaves that have opened. ``size``: size of the opening leaves against full size.
    ``turned``: how far the color has changed. ``fallen``: leaves that have come down (on an
    evergreen, of the oldest year only).
    """
    lo, hi = cal.leaf_out
    out = float(np.clip((time - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
    size = float(_ramp(time, lo, hi + cal.unfold))
    turned = float(_ramp(time, *cal.turn)) if cal.turn and not evergreen else 0.0
    rand = (np.arange(256) + 0.5) / 256
    fallen = float((leaf_fall_time(cal, rand) <= time).mean())
    if evergreen:
        out, size = 1.0, 1.0
    return {"out": out, "size": size, "turned": turned, "fallen": fallen}


class Year:
    """One year of one tree, from the skeleton at its start to the skeleton at its end.

    Nodes are matched by their ``uid``. Those in both skeletons are old wood, which thickens and
    settles; those only in ``after`` are this year's shoots, which lengthen from base to tip; those
    only in ``before`` died or were cut, and come down at some moment in the year.

    ``at(time)`` gives the standing tree at any moment as a skeleton that can be meshed like any
    other. The arrays below describe the same year piece by piece, for a renderer that wants to
    move things itself (the growth view on the website does).
    """

    def __init__(self, before, after, cal: Calendar, ground: float | None = None):
        self.before, self.after, self.cal = before, after, cal
        self.ground = float(after.origin[2]) if ground is None else ground
        nb, na = len(before), len(after)
        top = int(max(before.uid.max(), after.uid.max())) + 1
        in_before = np.full(top, -1, np.int64)
        in_before[before.uid] = np.arange(nb)
        in_after = np.full(top, -1, np.int64)
        in_after[after.uid] = np.arange(na)
        #: for every node of ``after``, its index in ``before`` (-1 for a new node)
        self.was = in_before[after.uid]
        #: for every node of ``before``, its index in ``after`` (-1 for one that was lost)
        self.becomes = in_after[before.uid]
        self.new = self.was < 0
        self.lost = self.becomes < 0
        self._shoot_times()
        self._fall_times()

    # ------------------------------------------------------------------ shoots
    def _shoot_times(self) -> None:
        """For every new node, when the piece of shoot that ends at it starts and finishes growing."""
        a, cal = self.after, self.cal
        n = len(a)
        safe = np.where(a.parent >= 0, a.parent, 0)
        chained = self.new & (a.parent >= 0) & self.new[safe]
        # pieces of this year's shoot between a node and the old wood it grew from
        depth = np.zeros(n, np.int64)
        for _ in range(400):
            nxt = np.where(chained, depth[safe] + 1, 0)
            if np.array_equal(nxt, depth):
                break
            depth = nxt
        # the length of that shoot in pieces, found at its tip and handed back down
        reach = depth.copy()
        for _ in range(400):
            up = np.zeros(n, np.int64)
            np.maximum.at(up, safe[chained], reach[chained])
            nxt = np.maximum(reach, up)
            if np.array_equal(nxt, reach):
                break
            reach = nxt
        total = (reach + 1).astype(np.float64)
        #: share of its shoot's length at which each new node's piece begins and ends
        self.share_from = np.where(self.new, depth / total, 0.0)
        self.share_to = np.where(self.new, (depth + 1) / total, 0.0)
        #: the same as times in the year (0 for old wood, which is there from the start)
        self.grows_from = np.where(self.new, when_extended(cal, self.share_from), 0.0)
        self.grows_to = np.where(self.new, when_extended(cal, self.share_to), 0.0)

    # ------------------------------------------------------------------- falls
    def _fall_times(self) -> None:
        """For every lost node, when its branch breaks off and where it comes to rest."""
        b, cal = self.before, self.cal
        n = len(b)
        safe = np.where(b.parent >= 0, b.parent, 0)
        head = self.lost & ~self.lost[safe]          # the first lost node of each fallen branch
        # hand each head's index down to everything that falls with it
        owner = np.where(head, np.arange(n), -1)
        for _ in range(400):
            nxt = np.where(self.lost & (owner < 0), owner[safe], owner)
            if np.array_equal(nxt, owner):
                break
            owner = nxt
        self.fall_head = owner
        rand = unit_hash(b.uid, 7)
        when = branch_fall_time(cal, rand)
        #: when each lost node's branch lets go (1 for wood that stays)
        self.falls_at = np.where(self.lost, when[np.maximum(owner, 0)], 1.0)

        # Rest pose: the branch drops from where it broke, tips a little outward and lies flat.
        self.rest = b.pos.copy()
        self.rest_break = b.pos.copy()
        self.fall_height = np.zeros(n)
        if not head.any():
            return
        own = np.maximum(owner, 0)
        root = b.pos[safe[own]]                        # the break point, for every lost node
        rel = b.pos - root
        out = root[:, :2] - b.origin[:2]
        out_len = np.linalg.norm(out, axis=1, keepdims=True)
        angle = rand[own] * 2.0 * np.pi
        away = np.where(out_len > 0.05, out / np.maximum(out_len, 1e-9), np.stack([np.cos(angle), np.sin(angle)], axis=1))
        # lay the branch down: keep its horizontal shape, flatten its height to a low heap
        spin = (rand[own] - 0.5) * 1.2
        c, s = np.cos(spin), np.sin(spin)
        flat = np.stack([rel[:, 0] * c - rel[:, 1] * s, rel[:, 0] * s + rel[:, 1] * c], axis=1)
        rise = np.abs(rel[:, 2])
        flat = flat + away * rise[:, None] * 0.6     # what stood up now points away from the trunk
        land = root[:, :2] + away * (0.3 + 0.25 * np.sqrt(np.maximum(root[:, 2] - self.ground, 0.0)))[:, None]
        rest = np.empty_like(b.pos)
        rest[:, :2] = land + flat
        rest[:, 2] = self.ground + 0.02 + 0.08 * np.minimum(rise, 1.0) * rand
        self.rest = np.where(self.lost[:, None], rest, b.pos)
        #: where the break point of each lost node's branch comes to rest, and how far it fell
        self.rest_break = np.concatenate([land, np.full((n, 1), self.ground + 0.02)], axis=1)
        self.fall_height = np.where(self.lost, np.maximum(root[:, 2] - self.ground, 0.0), 0.0)

    # ------------------------------------------------------------- the moment
    def at(self, time: float, wither: float = 0.0):
        """The standing tree at ``time`` (0 to 1) as a skeleton: old wood part way between its two
        states, new shoots as long as they have grown, dead branches still on if they have not
        fallen yet. With ``wither`` they shrink away over that share of the year instead of falling (see :func:`withered`)."""
        from .sim import Skeleton

        b, a, cal = self.before, self.after, self.cal
        time = float(np.clip(time, 0.0, 1.0))
        w_pos, w_rad = float(settle(cal, time)), float(girth(cal, time))
        was = np.maximum(self.was, 0)
        old = ~self.new

        # nodes of ``after`` that exist at this moment
        show_a = old | (self.grows_from < time)
        # the tip of a shoot that is still growing sits part way along its piece
        part = np.clip((time - self.grows_from) / np.maximum(self.grows_to - self.grows_from, 1e-9), 0.0, 1.0)
        settled = a.pos.copy()
        settled[old] = b.pos[was[old]] + (a.pos[old] - b.pos[was[old]]) * w_pos
        # new wood rides on the old node it grew from
        safe = np.where(a.parent >= 0, a.parent, 0)
        base = np.arange(len(a))
        for _ in range(400):
            nxt = np.where(self.new[base], safe[base], base)
            if np.array_equal(nxt, base):
                break
            base = nxt
        moved = a.pos + (settled[base] - a.pos[base])
        pos_a = np.where(self.new[:, None], moved[safe] + (moved - moved[safe]) * part[:, None], moved)
        rad_a = np.where(old, b.radius[was] + (a.radius - b.radius[was]) * w_rad, a.radius * (0.5 + 0.5 * w_rad))
        growing_child = np.zeros(len(a), bool)
        hidden = ~show_a & (a.parent >= 0)
        growing_child[safe[hidden]] = True
        tip_a = np.where(growing_child, np.where(old, b.tip[was], 1), a.tip)
        tip_a = np.where(self.new & (part < 1.0), 1, tip_a)

        # dead branches that are still on
        left_b = withered(time, self.falls_at, wither)
        keep_b = self.lost & (left_b > 0.0)
        ia, ib = np.nonzero(show_a)[0], np.nonzero(keep_b)[0]
        new_a = np.full(len(a), -1, np.int64)
        new_a[ia] = np.arange(len(ia))
        new_b = np.full(len(b), -1, np.int64)
        new_b[ib] = len(ia) + np.arange(len(ib))

        def map_a(index):
            return np.where(index >= 0, new_a[np.maximum(index, 0)], -1)

        def map_b(index):
            # a node of ``before``: either still standing among the dead, or carried into ``after``
            i = np.maximum(index, 0)
            alive = np.where(self.becomes[i] >= 0, new_a[np.maximum(self.becomes[i], 0)], -1)
            return np.where(index >= 0, np.where(new_b[i] >= 0, new_b[i], alive), -1)

        parent = np.concatenate([map_a(a.parent[ia]), map_b(b.parent[ib])])
        main = np.concatenate([map_a(a.main[ia]), map_b(b.main[ib])])
        pos = np.concatenate([pos_a[ia], b.pos[ib]])
        radius = np.concatenate([rad_a[ia], b.radius[ib]])
        if wither > 0.0 and len(ib):
            pos, radius = draw_in(parent, pos, radius, np.concatenate([np.ones(len(ia)), left_b[ib]]))
        fields = {
            "radius": radius,
            "birth": np.concatenate([a.birth[ia], b.birth[ib]]),
            "tip": np.concatenate([tip_a[ia], np.full(len(ib), 2, a.tip.dtype)]),
            "light": np.concatenate([a.light[ia], b.light[ib]]),
            "vigor": np.concatenate([a.vigor[ia], b.vigor[ib]]),
            "heading": np.concatenate([a.heading[ia], b.heading[ib]]),
            "uid": np.concatenate([a.uid[ia], b.uid[ib]]),
        }
        # Dead wood is appended after the living, so a dead child can come before its living parent
        # only if that parent is living: parents still have lower indices than their children.
        topo = Topology(parent, main)
        return Skeleton(pos=pos, parent=parent, main=main, order=topo.order, head=topo.head, index=topo.index,
                        is_main=topo.is_main, depth=topo.depth, child_count=topo.child_count, age=a.age,
                        year=a.year, origin=a.origin.copy(), name=a.name, leaf_years=a.leaf_years, **fields)

    def down(self, time: float) -> dict:
        """Branches that have fallen by ``time`` and lie on the ground: for each piece of wood its two
        ends and its radius."""
        w = self.pieces()
        on_ground = w["falls_at"] <= time
        return {"start": w["rest_start"][on_ground], "end": w["rest_end"][on_ground],
                "radius": w["radius_before"][on_ground], "fell_at": w["falls_at"][on_ground]}

    def pieces(self) -> dict:
        """The year as a list of pieces of wood, for a renderer that moves them itself.

        Three kinds of piece follow each other in every array. Old wood has two states, at the start
        and the end of the year. A new piece has the time it starts to grow and the time it is full
        length; its start-of-year ends are where it would be if it rode on last year's branch. A
        fallen piece has the moment it lets go (2 for wood that stays), where it hung, where it
        rests on the ground and how far its branch fell.
        """
        b, a = self.before, self.after
        kept = np.nonzero(~self.new & (a.parent >= 0))[0]
        new = np.nonzero(self.new)[0]
        lost = np.nonzero(self.lost & (b.parent >= 0))[0]
        was = np.maximum(self.was, 0)
        # a new piece rides on the old node its shoot grew from
        safe = np.where(a.parent >= 0, a.parent, 0)
        base = np.arange(len(a))
        for _ in range(400):
            nxt = np.where(self.new[base], safe[base], base)
            if np.array_equal(nxt, base):
                break
            base = nxt
        ride = (b.pos[was[base]] - a.pos[base])[new]
        lp = b.parent[lost]
        cat = np.concatenate
        return {
            "kept": len(kept), "new": len(new), "lost": len(lost),
            "start_before": cat([b.pos[was[a.parent[kept]]], a.pos[a.parent[new]] + ride, b.pos[lp]]),
            "end_before": cat([b.pos[was[kept]], a.pos[new] + ride, b.pos[lost]]),
            "start_after": cat([a.pos[a.parent[kept]], a.pos[a.parent[new]], b.pos[lp]]),
            "end_after": cat([a.pos[kept], a.pos[new], b.pos[lost]]),
            "radius_before": cat([b.radius[was[kept]], 0.6 * a.radius[new], b.radius[lost]]),
            "radius_after": cat([a.radius[kept], a.radius[new], b.radius[lost]]),
            "grows_from": cat([np.zeros(len(kept)), self.grows_from[new], np.zeros(len(lost))]),
            "grows_to": cat([np.zeros(len(kept)), self.grows_to[new], np.zeros(len(lost))]),
            "falls_at": cat([np.full(len(kept) + len(new), 2.0), self.falls_at[lost]]),
            "rest_start": cat([a.pos[a.parent[kept]], a.pos[a.parent[new]],
                               np.where(self.lost[lp][:, None], self.rest[lp], self.rest_break[lost])]),
            "rest_end": cat([a.pos[kept], a.pos[new], self.rest[lost]]),
            "fall_height": cat([np.zeros(len(kept) + len(new)), self.fall_height[lost]]),
            "birth": cat([a.birth[kept], a.birth[new], b.birth[lost]]),
        }


def grow_year(params, age: int, seed: int = 0, env=None, events=None):
    """Grow a tree through ``age`` growing seasons and return ``(tree, year)``, where ``year`` is the
    last of them as a ``Year``: ``year.at(0.5)`` is the tree in the summer of that season."""
    from .sim import Stand, Tree

    tree = Tree(params, seed=seed, env=env)
    tree.events = list(events or [])
    stand = Stand([tree], env=env)
    stand.grow(max(int(age) - 1, 0))
    before = tree.skeleton()
    stand.grow(1)
    return tree, Year(before, tree.skeleton(), calendar_for(params))
