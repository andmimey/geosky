"""The foliage of one tree through one year, twig by twig. Pure numpy.

``mesh.twig_points`` decides where the twigs of a finished tree sit and draws a fresh random number
for each. That is enough for one picture, but in a sequence every twig would be another twig in the
next frame. A :class:`Crown` gives each twig an identity instead: its place, its shape, the way it
is turned and the days on which it opens, turns and drops its leaves all follow from the wood it
sits on and stay the same from frame to frame and from one year to the next.

The order in which things happen is not random. Leaves turn and fall first where the crown is most
exposed, at the top and on the outside, and whole limbs run ahead of others; chance only breaks the
ties. When they happen comes from the tree's ``Calendar`` (see phenology.py).

:func:`dress` then shows a finished twig model at any stage: with small folded leaves, in full leaf,
with the first leaves gone, or bare with its buds.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .leaf_parts import FLOWER, FOLIAGE, FRUIT, SIDE_BUD
from .mesh import UP, TwigPoints, bare_twigs, carries_short_shoot
from .phenology import _ramp, branch_fall_time, leaf_fall_time, leaf_out_time, settle, withered
from .sprays import MOST, SPRAY, hang, standing
from .topology import Topology, draw_in, unit_hash

END, SIDE, SLEEVE = 0, 1, 2
NEVER = 9.0
#: Added to the number of a side twig for the other one of its pair, on species with opposite buds.
TWIN = 1 << 40

#: Shares of what decides the order in which twigs turn: how exposed a twig is, which limb it is on, chance.
TURN_ORDER = (0.50, 0.30, 0.20)
#: Share of a leaf's day of falling that its twig decides; the rest belongs to the leaf.
FALL_TOGETHER = 0.62
#: How much of the fall comes in windy spells; the rest comes down steadily, most of it in the middle of the season.
GUSTY = 0.40


def season_at(cal, time: float) -> str:
    """The word for a time of year (0 to 1): what someone looking at a tree with this calendar would call it."""
    if time < cal.leaf_out[0] or time >= max(cal.leaf_fall[1] if cal.turn else 0.0, 0.92):
        return "winter"
    if time < max(cal.leaf_out[1], cal.shoots[1]):
        return "spring"
    return "summer" if time < (cal.turn[0] if cal.turn else 0.74) else "autumn"


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _hash(ids: np.ndarray, salt: int) -> np.ndarray:
    """A random number 0 to 1 that belongs to each id. Different salts give unrelated numbers."""
    return unit_hash(ids, salt * 1_000_003)


def _normal(ids: np.ndarray, salt: int) -> np.ndarray:
    """A normally distributed number that belongs to each id (Box and Muller's transform)."""
    u, v = _hash(ids, salt), _hash(ids, salt + 5077)
    return np.sqrt(-2.0 * np.log(np.maximum(u, 1e-7))) * np.cos(2.0 * np.pi * v)


def _rank(values: np.ndarray) -> np.ndarray:
    """Values replaced by their place in the order, spread evenly over 0 to 1."""
    out = np.empty(len(values))
    out[np.argsort(values, kind="stable")] = (np.arange(len(values)) + 0.5) / max(len(values), 1)
    return out


def _patches(points: np.ndarray, size: float, seed: int) -> np.ndarray:
    """Smooth noise with patches about ``size`` meters across: a sum of plane waves in all directions."""
    rng = np.random.default_rng([seed, 4409])
    total = np.zeros(len(points))
    for _ in range(14):
        k = _unit(rng.normal(size=3)) * 2.0 * np.pi / (2.0 * size * rng.uniform(0.6, 1.6))
        total += np.sin(points @ k + rng.uniform(0.0, 2.0 * np.pi))
    return total


def _fall_time(cal, share) -> np.ndarray:
    """The day by which ``share`` of the year's leaves are down: windy spells over a steady fall between them."""
    x = 2.0 * np.asarray(share, dtype=np.float64) - 1.0
    steady = cal.leaf_fall[0] + (cal.leaf_fall[1] - cal.leaf_fall[0]) * (0.5 + 0.5 * np.sign(x) * np.abs(x) ** 1.35)
    return GUSTY * leaf_fall_time(cal, share) + (1.0 - GUSTY) * steady


def follow(year, previous=None, placement: dict | None = None) -> SimpleNamespace:
    """What a :class:`Crown` has to know of the years before its own, for twigs to keep their identity: ``year`` and all
    that ``previous`` followed. It is small, so the years themselves need not be kept. ``placement`` is needed only for its
    ``shed`` and ``shed_wood``, on a tree that drops bare twigs."""
    crown = Crown(year, placement or {}, previous=previous)
    return SimpleNamespace(foot=crown.foot, levels=crown.levels, in_after=crown.in_after, end_keys=crown.end_keys, shed=crown.shed)


class Crown:
    """All twigs of a tree during one :class:`~geosky.trees.phenology.Year`.

    ``placement`` is what ``foliage.make_twigs`` or ``foliage.YearTwigs`` says about placing its
    twigs (side_density, short_shoots, short_shoot_wood, side_angle, level, scale, sleeve), with ``shed`` and ``shed_wood`` of
    the tree's mesh. Bare twigs are picked as they stand when the year begins and stay away in the years after it, so none of
    them comes back or goes in the middle of a season. With ``wither`` of the mesh, twigs and branches that go shrink away
    over that share of the year, also those picked at the turn of the year. Pass the Crown of the year before as
    ``previous`` when a sequence crosses the new year, or what :func:`follow` keeps of it, so that twigs keep their identity.
    ``at(time)`` gives the tree, its twigs and the state of their leaves at one moment.
    """

    def __init__(self, year, placement: dict, evergreen: bool = False, previous: "Crown | SimpleNamespace | None" = None, seed: int = 0):
        self.year, self.evergreen, self.seed = year, evergreen, int(seed)
        self.level = float(placement.get("level", 0.5))
        self.side_angle = np.radians(placement.get("side_angle", 50.0))
        self.scale = float(placement.get("scale", 1.0))
        self.phyllotaxis = placement.get("phyllotaxis", "spiral")
        self.cal = year.cal
        b, a = year.before, year.after
        self.top = int(max(b.uid.max(), a.uid.max())) + 1
        self.in_after = np.full(self.top, -1, np.int64)
        self.in_after[a.uid] = np.arange(len(a))
        self.in_before = np.full(self.top, -1, np.int64)
        self.in_before[b.uid] = np.arange(len(b))
        # The node each shoot set out from, and what its side twigs take for level: 0 the ground, 1 the level its
        # branch set out with, 2 east and west. Settled once and kept, though the wood bends and other branches lead.
        self.foot, self.levels = np.arange(self.top), np.zeros(self.top, np.int8)
        self.foot[a.uid] = a.uid[a.head]
        steep = np.abs(a.heading[:, 2]) >= 0.9
        self.levels[a.uid] = np.where(steep, np.where(steep[a.head], 2, 1), 0)
        if previous is not None:
            n = min(len(previous.foot), self.top)
            known = previous.in_after[:n] >= 0
            self.foot[:n] = np.where(known, previous.foot[:n], self.foot[:n])
            self.levels[:n] = np.where(known, previous.levels[:n], self.levels[:n])
        #: by the lasting number of a node: true where a twig is too bare to be drawn; None if all are drawn
        self.shed = getattr(previous, "shed", None)
        #: the same for those that were still drawn in the year before and shrink away in the first weeks of this one
        self.sheds, self.wither = None, float(placement.get("wither", 0.0))
        if placement.get("shed", 0.0) > 0.0:
            gone = np.zeros(self.top, bool)
            if self.shed is not None:
                gone[:min(len(self.shed), self.top)] = self.shed[:self.top]
            known = gone.copy()
            gone[b.uid[bare_twigs(b, placement["shed"], placement["shed_wood"])]] = True
            self.shed = gone
            if self.wither > 0.0 and previous is not None:
                self.sheds = gone & ~known
        rows = [self._end_rows(previous)]
        if placement.get("sleeve") is not None:
            rows.append(self._wood_rows(SLEEVE, 1.0))
        else:
            rows.append(self._wood_rows(SIDE, float(placement.get("side_density", 0.5)), float(placement.get("short_shoots", 0.0)),
                                        float(placement.get("short_shoot_wood", 0.012))))
        self.sprays = placement.get("sprays")
        if self.sprays is not None:
            rows.append(self._spray_rows())
        join = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        #: kind of each twig, the number it is known by, the node it sits on (-1: at the tip of its shoot),
        #: when it appears and disappears, and whether it opens leaves this year
        self.kind, self.key, self.anchor = join["kind"], join["key"], join["anchor"]
        self.born, self.drop, self.leafy = join["born"], join["drop"], join["leafy"]
        self._light, self._place = join["light"], join["place"]
        self._clocks()

    def __len__(self) -> int:
        return len(self.key)

    # ---------------------------------------------------------------- identity
    def _end_rows(self, previous) -> dict:
        """One twig per growing tip. It rides on the tip as the shoot lengthens, so it is known by its shoot."""
        y, b, a = self.year, self.year.before, self.year.after
        was = np.maximum(y.was, 0)
        parent = np.maximum(a.parent, 0)
        tip_before = np.zeros(self.top, bool)
        tip_before[b.uid[b.tip == 1]] = True
        keys = np.arange(self.top)
        if previous is not None:
            n = min(len(previous.end_keys), self.top)
            keys[:n] = previous.end_keys[:n]

        # Of the shoots that grow from a tip, one carries the old twig on: the one that continues the axis.
        n = len(a)
        new_child = np.nonzero(y.new & (a.parent >= 0))[0]
        heir_of = np.full(n, -1, np.int64)
        heir_of[parent[new_child[::-1]]] = new_child[::-1]     # the first new child
        main = np.maximum(a.main, 0)
        straight = (a.main >= 0) & y.new[main]
        heir_of = np.where(straight, a.main, heir_of)
        carries = (y.new | tip_before[a.uid]) & (a.tip != 1)
        inherits = y.new & (a.parent >= 0) & (heir_of[parent] == np.arange(n)) & carries[parent]

        key = np.where(y.new, a.uid, keys[a.uid])
        born = np.where(y.new, y.grows_from, -1.0)
        light = np.where(y.new, a.light, b.light[was])
        for _ in range(400):
            k = np.where(inherits, key[parent], key)
            if np.array_equal(k, key):
                break
            key = k
            born = np.where(inherits, born[parent], born)
            light = np.where(inherits, light[parent], light)
        self.end_keys = keys
        self.end_keys[a.uid] = key

        tips = np.nonzero(a.tip == 1)[0]
        # a node that was no tip before and is one now starts a twig with the season's shoots
        fresh = (y.was[tips] >= 0) & ~tip_before[a.uid[tips]]
        born_at = np.where(fresh, self.cal.shoots[0], born[tips])
        # tips that die, or go down with their branch, keep a bare twig until the wind takes it
        old = np.nonzero(b.tip == 1)[0]
        held = np.zeros(self.top, bool)
        held[key[tips]] = True
        ending = old[~held[keys[b.uid[old]]]]
        end_keys = keys[b.uid[ending]]
        m, e = len(tips), len(ending)
        return {"kind": np.full(m + e, END, np.int8), "key": np.concatenate([key[tips], end_keys]),
                "anchor": np.concatenate([np.full(m, -1, np.int64), b.uid[ending]]),
                "born": np.concatenate([born_at, np.full(e, -1.0)]),
                "drop": np.concatenate([np.full(m, NEVER), self._drop_time(end_keys)]),
                "leafy": np.concatenate([np.ones(m, bool), np.zeros(e, bool)]),
                "light": np.concatenate([np.stack([light[tips], a.light[tips]], 1), np.repeat(b.light[ending, None], 2, 1)]),
                "place": np.concatenate([a.pos[tips], b.pos[ending]])}

    def _wood_rows(self, kind: int, density: float, short_shoots: float = 0.0, thin: float = 0.012) -> dict:
        """Side twigs on the young wood behind the tips and, as ``short_shoots``, on older ``thin`` wood, or needle sleeves
        around every piece of the young wood. A side twig can live on as a short shoot: both go by the same number."""
        b, a = self.year.before, self.year.after

        def carrying(sk):
            young = ((sk.year - sk.birth) <= sk.leaf_years) & (sk.parent >= 0) & (sk.tip != 2)
            if kind == SIDE:
                young &= sk.tip != 1
            chance = _hash(sk.uid, 11 + self.seed)
            return sk.uid[young & (chance < density) | carries_short_shoot(sk, chance, short_shoots, thin)]

        now, then = carrying(a), carrying(b)
        one = self._rows(kind, now, then)
        if kind != SIDE or self.phyllotaxis != "opposite":
            return one
        other = self._rows(kind, now, then, offset=TWIN)
        return {k: np.concatenate([one[k], other[k]]) for k in one}

    def _spray_rows(self) -> dict:
        """The sprays along the thin wood of a conifer. One comes up where a piece of wood loses the needles of its own."""
        def carrying(sk):
            node, slot = standing(sk, self.sprays, self.seed)
            return sk.uid[node] * MOST + slot

        return self._rows(SPRAY, carrying(self.year.after), carrying(self.year.before), each=MOST)

    def _rows(self, kind: int, now: np.ndarray, then: np.ndarray, offset: int = 0, each: int = 1) -> dict:
        """Rows for twigs on the wood, which are known by the number of their node times ``each``. ``now`` are those at the end
        of the year and ``then`` those at its beginning."""
        y, b, a = self.year, self.year.before, self.year.after
        kept = np.isin(now, then)
        gone = then[~np.isin(then, now)]
        ia, ib = self.in_after[now // each], self.in_before[gone // each]
        first = np.where(y.new[ia], (y.grows_from if kind == SLEEVE else y.grows_to)[ia], self.cal.shoots[0] + 0.02 * _hash(now, 23))
        born = np.where(kept, -1.0, first)
        before = np.where(y.was[ia] >= 0, b.light[np.maximum(y.was[ia], 0)], a.light[ia])
        m, e = len(now), len(gone)
        return {"kind": np.full(m + e, kind, np.int8), "key": np.concatenate([now, gone]) + offset,
                "anchor": np.concatenate([now, gone]) // each, "born": np.concatenate([born, np.full(e, -1.0)]),
                "drop": np.concatenate([np.full(m, NEVER), self._drop_time(gone + offset)]),
                "leafy": np.concatenate([np.ones(m, bool), np.full(e, self.evergreen)]),
                "light": np.concatenate([np.stack([before, a.light[ia]], 1), np.repeat(b.light[ib, None], 2, 1)]),
                "place": np.concatenate([a.pos[ia], b.pos[ib]])}

    def _drop_time(self, keys: np.ndarray) -> np.ndarray:
        """When a twig that carries no more leaves comes off: with the old needles of an evergreen, else over winter
        and spring, a few in every wind."""
        r = _hash(keys, 13)
        if self.evergreen:
            return leaf_fall_time(self.cal, r)
        return np.where(r < 0.6, branch_fall_time(self.cal, r / 0.6), self.cal.leaf_out[1] * (0.3 + 0.7 * (r - 0.6) / 0.4))

    # ------------------------------------------------------------------ clocks
    def _clocks(self) -> None:
        """The days on which each twig opens, turns and lets go."""
        cal, key = self.cal, self.key
        self.rand = _hash(key, 3 + self.seed)
        limb = _rank(_patches(self._place, 1.6, self.seed))
        exposed = _rank(_rank(self._light[:, 1]) + 0.8 * _rank(self._place[:, 2]))
        w = TURN_ORDER
        #: place of each twig in the order of turning and of falling, 0 (first) to 1 (last)
        self.turn_rank = _rank(w[0] * (1.0 - exposed) + w[1] * limb + w[2] * _hash(key, 29))
        self.fall_rank = _rank(0.65 * self.turn_rank + 0.35 * _hash(key, 31))
        opens = leaf_out_time(cal, _rank(0.6 * _rank(_patches(self._place, 1.2, self.seed + 1)) + 0.4 * _hash(key, 37)))
        # leaves on wood made this year open once the shoot has reached them
        self.opens = np.where(self.born > 0.0, np.maximum(self.born + 0.01, np.where(self.evergreen, 0.0, opens)), opens)
        # the share of all leaves that are down as a function of time
        share = np.linspace(0.0, 1.0, 2049)
        self._fall_share = (_fall_time(cal, share) + share * 1e-9, share)

    def fallen_share(self, time):
        """Share of the year's leaves that are down at ``time``."""
        return np.interp(time, *self._fall_share, left=0.0, right=1.0)

    def leaf_fall_time(self, twig: np.ndarray, leaf_rank: np.ndarray) -> np.ndarray:
        """When a leaf lets go, from its twig (a row of this crown) and its place 0 to 1 in the twig's own order."""
        return _fall_time(self.cal, FALL_TOGETHER * self.fall_rank[twig] + (1.0 - FALL_TOGETHER) * leaf_rank)

    def leaves(self, time: float) -> dict:
        """The state of every twig's leaves at ``time``, as arrays of 0 to 1.

        ``opened``: from bud to full size. ``young``: 1 for the color of new leaves, 0 for summer green.
        ``turned``: how far autumn has come. ``fallen``: share of the twig's leaves that are down.
        """
        cal, n = self.cal, len(self)
        since = time - self.opens
        opened = np.clip(since / (1.6 * cal.unfold), 0.0, 1.0)
        young = 1.0 - _ramp(since, 0.6 * cal.unfold, 2.6 * cal.unfold)
        turned = fallen = np.zeros(n)
        if self.evergreen:
            opened = np.where(self.born > 0.0, opened, 1.0)
            young = np.where(self.born > 0.0, young, 0.0)
        else:
            if cal.turn is not None:
                lo, hi = cal.turn
                turned = np.clip((time - (lo + 0.55 * (hi - lo) * self.turn_rank)) / (0.75 * (hi - lo)), 0.0, 1.0)
            fallen = np.clip((self.fallen_share(time) - FALL_TOGETHER * self.fall_rank) / (1.0 - FALL_TOGETHER), 0.0, 1.0)
            opened = np.where(self.leafy, opened, 0.0)
        return {"opened": opened, "young": young, "turned": turned, "fallen": fallen}

    # ------------------------------------------------------------------ moment
    def at(self, time: float):
        """``(skeleton, points, rows, state)`` at ``time``: the standing tree, its twigs as TwigPoints, which rows of
        this crown they are, and the state of their leaves (see :meth:`leaves`)."""
        y, b, a = self.year, self.year.before, self.year.after
        time = float(np.clip(time, 0.0, 1.0))
        sk = y.at(time, self.wither)
        #: by the lasting number of a node: how much is left of the wood it is on
        left = np.ones(self.top)
        if self.wither > 0.0:
            left[b.uid[y.lost]] = withered(time, y.falls_at[y.lost], self.wither)
        if self.shed is not None:
            gone, topo = self.shed[sk.uid], Topology(sk.parent, sk.main)
            stays = float(withered(time, 0.0, self.wither)) if self.sheds is not None else 0.0
            if stays > 0.0:
                going = topo.descendants_of(self.sheds[sk.uid])
                sk.pos, sk.radius = draw_in(sk.parent, sk.pos, sk.radius, np.where(going, stays, 1.0))
                left[sk.uid[going]] *= stays
                gone = gone & ~self.sheds[sk.uid]
            sk = sk.part(~topo.descendants_of(gone))
        w = float(settle(self.cal, time))
        ia, was = self.in_after[sk.uid], np.maximum(y.was, 0)
        old = ~y.new
        # Year.at gives light and direction as they are at the end of the year; let them change along with the wood
        light = np.where(old, b.light[was] + (a.light - b.light[was]) * w, a.light)
        heading = np.where(old[:, None], _unit(b.heading[was] + (a.heading - b.heading[was]) * w), a.heading)
        part = np.clip((time - y.grows_from) / np.maximum(y.grows_to - y.grows_from, 1e-9), 0.0, 1.0)
        behind = heading[np.maximum(a.parent, 0)]
        heading = np.where((y.new & (part < 1.0))[:, None], _unit(behind + (heading - behind) * part[:, None]), heading)
        living = ia >= 0
        sk.light = np.where(living, light[ia], sk.light)
        sk.heading = np.where(living[:, None], heading[ia], sk.heading)

        # where every twig is now: at the tip of its shoot, or on its node
        here = np.full(self.top, -1, np.int64)
        here[sk.uid] = np.arange(len(sk))
        node = np.where(self.anchor >= 0, here[self.anchor], -1)
        tips = np.nonzero(sk.tip == 1)[0]
        tip_of = np.full(self.top, -1, np.int64)
        tip_of[self.end_keys[sk.uid[tips]]] = tips
        riding = self.anchor < 0
        node[riding] = tip_of[self.key[riding]]
        size, stays = _ramp(time - self.born, 0.0, 0.05), withered(time, self.drop, self.wither)
        shown = (node >= 0) & (stays > 0.0) & (size > 0.02)
        if self.wither > 0.0:
            size = size * stays * np.where(node >= 0, left[sk.uid[node]], 0.0)
        rows = np.nonzero(shown)[0]
        points = self._points(sk, rows, node[rows], size[rows], w)
        state = {k: v[rows] for k, v in self.leaves(time).items()}
        return sk, points, rows, state

    def _points(self, sk, rows: np.ndarray, node: np.ndarray, size: np.ndarray, w: float) -> TwigPoints:
        """Twigs placed as ``mesh.twig_points`` does it, with random numbers that belong to each twig."""
        key, kind = self.key[rows], self.kind[rows]
        h = _unit(sk.heading[node])
        position, forward, length = sk.pos[node].copy(), h.copy(), np.zeros(len(rows))
        chance = np.stack([_normal(key, s) for s in (41, 43, 47)], axis=1)

        side = kind == SIDE
        out = _unit(chance - (chance * h).sum(1, keepdims=True) * h)
        if self.phyllotaxis in ("distichous", "opposite"):
            out = np.where(side[:, None], self._in_rows(sk, node, h, key >= TWIN), out)
        angle = self.side_angle + 0.15 * _normal(key, 53)
        forward = np.where(side[:, None], _unit(np.cos(angle)[:, None] * h + np.sin(angle)[:, None] * out), forward)

        sleeve = kind == SLEEVE
        if sleeve.any():
            foot = sk.pos[np.maximum(sk.parent[node], 0)]
            along = sk.pos[node] - foot
            reach = np.linalg.norm(along, axis=1)
            good = sleeve & (reach > 1e-4)
            position[sleeve] = foot[sleeve]
            forward[good] = along[good] / reach[good, None]
            length = np.where(sleeve, np.maximum(reach, 1e-4), 0.0)
            size = np.where(sleeve, 1.0, size)

        sky = UP - forward[:, 2:3] * forward
        steep = np.linalg.norm(sky, axis=1, keepdims=True)
        other = np.stack([_normal(key, s) for s in (59, 61, 67)], axis=1)
        other = _unit(np.cross(forward, other))
        pull = self.level * _ramp(steep, 0.05, 0.35)
        up = _unit(pull * sky / np.maximum(steep, 1e-9) + (1.0 - pull) * other)
        roll = (0.35 * _normal(key, 71))[:, None]
        up = np.cos(roll) * up + np.sin(roll) * np.cross(forward, up)
        up = _unit(up - (up * forward).sum(1, keepdims=True) * forward)
        scale = np.clip(0.8 + 0.25 * _normal(key, 73), 0.55, 1.35) * self.scale * size
        light = self._light[rows, 0] + (self._light[rows, 1] - self._light[rows, 0]) * w
        rand = self.rand[rows]
        spray = np.nonzero(kind == SPRAY)[0]
        if len(spray):
            # as ``sprays.add`` hangs them on a finished tree
            own = hang(sk, node[spray], key[spray] % MOST, self.sprays, self.seed)
            position[spray], forward[spray], up[spray], rand[spray] = own["position"], own["forward"], own["up"], own["rand"]
            scale[spray] = own["scale"] * self.scale * size[spray]
        if self.sprays is not None and self.sprays.detail == "far":
            scale = np.where(kind == END, scale / 0.8, scale)
        return TwigPoints(position=position, forward=forward, up=up, scale=scale, kind=kind, light=light,
                          rand=rand, length=length, node=node)

    def _in_rows(self, sk, node: np.ndarray, h: np.ndarray, twin: np.ndarray) -> np.ndarray:
        """Direction square to the shoot ``h`` in which each side twig stands: left and right in turn in a level plane
        (distichous), or in pairs, each square to the last (opposite). This is the rule of ``mesh.twig_points``."""
        here = np.zeros(self.top, np.int64)
        here[sk.uid] = np.arange(len(sk))
        uid = sk.uid[node]
        levels = self.levels[uid][:, None]
        kept = np.cross(UP, sk.heading[here[self.foot[uid]]])
        ref = np.where(levels == 1, kept - (kept * h).sum(1, keepdims=True) * h, np.where(levels == 2, np.cross(np.array([1.0, 0.0, 0.0]), h), np.cross(UP, h)))
        ref = _unit(ref)
        turn = np.pi if self.phyllotaxis == "distichous" else np.pi / 2
        phi = (sk.depth[node] * turn + np.pi * twin)[:, None]
        return np.cos(phi) * ref + np.sin(phi) * np.cross(h, ref)


# ------------------------------------------------------------------------------------ twig models

def fall_order(leaves: list) -> np.ndarray:
    """Place of each leaf of a twig in the order of falling. The leaves that turn first fall first."""
    rand = np.array([leaf[2] for leaf in leaves])
    if len(rand) and np.ptp(rand) == 0.0:
        rand = _hash(np.arange(len(rand)), 5)
    return np.argsort(np.argsort(rand, kind="stable"), kind="stable")


def dress(twig: dict, leaves: list, opened: float = 1.0, fallen: int = 0, flowers: float = 0.0,
          fruit: bool = False) -> dict:
    """A twig model at one stage of its year, as arrays like those of ``TwigMesh.arrays``.

    ``twig`` and ``leaves`` come from a twig built with ``Stage(whole_year=True)``. ``opened`` runs
    from bud (0) to full leaf (1); leaves near the base of the twig are a little ahead, and a young
    leaf is folded narrow along its midrib. ``fallen`` is the number of leaves that have come down.
    ``flowers`` is the size of the flowers, 0 for none.
    """
    n = len(leaves)
    size = np.ones(n)
    width = np.ones(n)
    if opened < 1.0:
        late = 0.35 * (np.arange(n) + 0.5) / max(n, 1)
        size = _ramp((opened - late) / 0.65, 0.0, 1.0)
        width = 0.45 + 0.55 * size
    if fallen:
        size = np.where(fall_order(leaves) < fallen, 0.0, size)
        width = np.full(n, 1.0 - 0.22 * fallen / max(n, 1))    # what still hangs is drying and curls up
    role, leaf = twig["role"], twig["leaf"]
    size, width = np.append(size, 1.0), np.append(width, 1.0)  # the last entry stands for "no leaf"
    s = size[leaf]
    keep = np.ones(len(role), bool)
    keep[role == FOLIAGE] = s[role == FOLIAGE] > 0.03
    keep[role == SIDE_BUD] = s[role == SIDE_BUD] < 0.25
    keep[role == FLOWER] = flowers > 0.03
    keep[role == FRUIT] = bool(fruit)
    verts = twig["verts"]
    if opened < 1.0 or fallen:
        at = np.array([x[0] for x in leaves] + [np.zeros(3)])[leaf]
        along = np.array([x[1] for x in leaves] + [np.array([0.0, 0.0, 1.0])])[leaf]
        away = verts - at
        reach = (away * along).sum(1, keepdims=True)
        moved = at + s[:, None] * (reach * along + width[leaf][:, None] * (away - reach * along))
        verts = np.where((role == FOLIAGE)[:, None], moved, verts)
    tris = twig["tris"]
    faces = keep[tris[:, 0]]
    index = np.cumsum(keep) - 1
    out = {k: twig[k][keep] for k in ("rand", "edge", "color", "role", "leaf")}
    out.update(verts=verts[keep], tris=index[tris[faces]], uv=twig["uv"][faces], mat=twig["mat"][faces])
    return out
