"""What makes an old tree look old. Pure numpy, used by sim.py.

A young tree grows by one rule, so its crown comes out as one even dome, and two trees of a species are nearly
the same tree. An old one is the sum of what happened to it. From the age at which it is ``full_grown`` on, these
things come in, each slowly enough that no year shows it:

- It has a ``Habit`` of its own, which its seed decides: taller or broader than the next one, and often with less
  crown on one side, where another tree stood for a part of its life.
- Every limb comes to rest at a size of its own, and so do the larger branches on it (``extent`` of a node,
  ``limits``), and the crowns of the limbs keep apart as those of neighbors do (``part_crowns``). So the crown
  breaks up into mounds with gaps between, and a few heavy limbs are left to carry it.
- Storms take limbs (``storm``). The window closes only in part. Some species lose the lowest ones (``low_limbs``).
- What dies falls, and so does long bare thin wood (``wires``), unless it is wanted (``keep_dead``).
- Shoots that end are renewed in place, so the crown stays leafy though it no longer spreads (``turn_tips``).
- The wood thickens by narrow rings (``rings``), and the bends of its youth even out under them (``straighten``).

Nothing here acts before that age, and every random number comes from a stream of its own, so a young tree is the
same with and without it.
"""

from __future__ import annotations

import numpy as np

from .contact import within_reach
from .topology import path_sum

#: how much the reach of a new branch differs from that of the one it grows from, by its level of branching, as the spread of
#: a logarithm: the limbs on the trunk, the branches on them, and so on
SPREAD = (0.0, 0.24, 0.20, 0.16, 0.10)
#: ``renewal`` of an old tree that does not say it itself
RENEWAL = 0.75
#: branches thinner than this, in meters of radius, are dropped when they are bare
THIN = 0.014
#: growing tips that a thin branch of an old tree must have for every meter of its bare wood, and the length it may have bare
TIPS_PER_METER, BARE = 0.45, 0.5
#: an old crown stops at this many times ``reach``; a branch on a limb, and a branch on that, get these shares of it
FULL_REACH, WITHIN = 1.65, (0.6, 0.33)
#: the most that all that makes one limb longer than another comes to
WIDEST = 1.35
#: how much lower the crown ends at its rim than in its middle, as a share of its height
DOME = 0.22
#: growth that is left where the crown has come to its limits, in meters a year and at most this share of what a shoot grows. It
#: renews the twigs: a rim that stopped altogether would lose them one by one. The price is that the crown goes on spreading.
REST, REST_SHARE = 0.03, 0.06
#: share of all leaves from which a branch has a crown of its own, which keeps apart from the other crowns of the tree
OWN_CROWN = 0.012
#: the gap that these crowns keep, as a share of the width of the whole, or of its height if that is less
GAP = 0.044
#: years after which an old tree leans no further, or one of four centuries would lie at 20 degrees
SETTLED = 180
#: how fast bends in thick wood even out: after a century a bend of about three radii is gone. And how many more times a year
#: that is done along the trunk of a species with one leader, so that its bole is straight over some meters
EASE, PLUMB = 0.04, 6
#: years that dead wood stands, and how many more for every meter of its radius: a twig for four, a limb of 10 cm for thirty
STANDS = 3.0, 550.0
#: length of leafy shoot that a growing tip of an old tree counts for in the shade: its twig is no longer than in a young
#: tree, though the year's growth is
TWIG = 0.24


def share(age: int, full_grown: int) -> float:
    """How far a tree is into old age: 0 until it is full grown, 1 when about a third of that time has passed again."""
    return float(np.clip((age - full_grown) / (0.35 * full_grown + 5.0), 0.0, 1.0))


class Habit:
    """What sets one old tree apart from the others of its species. ``character`` scales all of it."""

    def __init__(self, seed: int, character: float):
        rng = np.random.default_rng([seed, 4])
        slender, large = rng.normal(0.0, 1.0, 2)
        #: factors on the height and the spread of the crown
        self.tall = float(np.exp(character * (0.06 * slender + 0.05 * large)))
        self.wide = float(np.exp(character * (-0.09 * slender + 0.07 * large)))
        #: the side on which the crown is short, and how much of its reach it lacks there: little in most trees
        self.side, self.short = rng.uniform(0.0, 2.0 * np.pi), min(0.55 * character * rng.random() ** 1.7, 0.8)
        #: a crown is rarely round: it is longer along one line than across it
        self.along, self.oval = rng.uniform(0.0, np.pi), 0.13 * character * rng.random()
        #: how high the crown begins: the height grazing animals and men with saws left it at, in waves around the tree
        self.base = 1.0 + 0.9 * rng.random()
        self.waves = [(k, character * rng.uniform(0.1, 0.35) / k ** 0.3, rng.uniform(0.0, 2.0 * np.pi)) for k in (1, 2, 3, 5)]
        #: the bearing and the speed, in radians a year, at which the whole tree goes over while it grows old
        self.leans, self.slant = self.side + np.pi + rng.normal(0.0, 0.8), 0.0011 * character * rng.random() ** 2

    def reach(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The factor on the reach of the crown toward each point (x, y) from the trunk."""
        bearing = np.arctan2(y, x)
        facing = np.cos(bearing - self.side)
        sides = 1.0 - self.short * np.maximum(facing, 0.0) ** 1.5 + 0.35 * self.short * np.maximum(-facing, 0.0)
        return self.wide * sides * np.exp(self.oval * np.cos(2.0 * (bearing - self.along)))

    def foot(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The factor on ``ground_clearance`` under each point (x, y) from the trunk."""
        bearing = np.arctan2(y, x)
        return np.maximum(self.base + sum(size * np.sin(k * bearing + at) for k, size, at in self.waves), 0.8)


def spread(rng, parent: np.ndarray, order: np.ndarray) -> np.ndarray:
    """``extent`` of new branches: that of the branch they grow from, and a difference of their own."""
    return parent + rng.normal(0.0, 1.0, len(parent)) * np.array(SPREAD)[np.minimum(order, len(SPREAD) - 1)]


def one_leader(side_vigor: float) -> float:
    """How far a tree with this ``side_vigor`` is one leader with its branches: 0 for an oak or beech, 1 for a redwood or fir."""
    return float(np.clip((0.75 - side_vigor) / 0.35, 0.0, 1.0))


def leads(tree, order: np.ndarray) -> np.ndarray:
    """True for the nodes of a trunk whose leader nothing but its height stops: that of an old conifer. Were it to fall to chance,
    a branch would take its place, and the bole would bend there."""
    return (order == 0) & (one_leader(tree._side_vigor()) > 0.4)


def limits(tree, order: np.ndarray, out: np.ndarray, height: np.ndarray) -> np.ndarray:
    """How far growth has slowed down at every node of an old crown, 1 for not at all. ``out`` is the way from the trunk."""
    p, N, old = tree.p, tree.nodes, tree.old
    rel = N.pos - tree.origin
    own = np.clip(p.broken_crown * N.extent, -1.2, 0.3)
    wide = np.minimum(tree.habit.reach(rel[:, 0], rel[:, 1]) * np.exp(own), WIDEST)
    tall = tree.habit.tall * np.exp(0.3 * np.minimum(own, 0.1))
    # a leader that has gone over to one side is a limb like the others
    aside = np.hypot(rel[:, 0], rel[:, 1])
    # a tree with one leader to the top stays a spire: its branches get shorter upward
    spire = one_leader(tree._side_vigor()) * np.clip(height / p.max_height, 0.0, 1.0)
    wide = wide * (1.0 - 0.65 * spire)
    far = np.where(order == 0, old ** 0.5 * np.maximum(aside - 0.12 * np.maximum(height, 0.0), 0.0), out) / (p.reach * wide ** old)
    fall = 1.0 / (1.0 + far ** 3) * np.clip(1.0 - old * (far / FULL_REACH) ** 4, 0.0, 1.0)
    # the branches on a limb stay near it, and theirs near them, so that each makes a mound of its own
    length = tree._segment_lengths()
    for level, part in enumerate(WITHIN, 2):
        beside = path_sum(N.parent, length * (order >= level)) / (FULL_REACH * part * p.reach * np.exp(own))
        fall *= np.clip(1.0 - old * min(p.broken_crown, 1.0) * beside ** 4, 0.0, 1.0)
    top = p.max_height * (tall * (1.0 - DOME * np.minimum(aside / (FULL_REACH * p.reach), 1.3) ** 2)) ** old
    # most of a crown that is wide and low is at the limit of its height, and needs more to renew its twigs, but not beyond its rim
    low = min(max((p.reach / (0.4 * p.max_height)) ** 2, 1.0), 2.5)
    within = np.clip(6.0 - 6.0 * far / FULL_REACH, 0.0, 1.0) * np.clip(6.0 - 5.0 * height / top, 0.0, 1.0)
    rest = min(REST / p.shoot_length, REST_SHARE) * (1.0 + (low - 1.0) * within) * old
    return np.maximum(fall * np.clip(1.0 - (np.maximum(height, 0.0) / top) ** 2, 0.0, 1.0), rest)


def rings(tree, grown: np.ndarray) -> np.ndarray:
    """The radii ``grown`` to this year, held to the narrow rings of old wood: as wide as ``ring_width`` on the trunk, and the
    narrower the thinner a branch is. Twigs are left alone."""
    p, before = tree.p, tree.nodes.radius
    most = p.ring_width * np.clip(before / max(before[0], 1e-6), 0.04, 1.0) ** 0.5
    return np.where(before > 0.01, grown + tree.old * (np.minimum(grown, before + most) - grown), grown)


def crowns(tree, topo, leafy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(owner, share of all leaves)`` of every node: the branch whose crown it is part of, for the branches of an old tree
    that are large enough to have one."""
    leaves = topo.subtree_sum(leafy.astype(np.float64))
    part = leaves / max(leaves[0], 1.0)
    own = topo.is_head & (part >= OWN_CROWN)
    own[0] = True
    owner, up = np.where(own, np.arange(len(own)), -1), np.maximum(tree.nodes.parent, 0)
    while (owner < 0).any():
        owner, up = np.where(owner >= 0, owner, owner[up]), up[up]
    return owner, np.bincount(owner, weights=leafy, minlength=len(own))[owner] / max(leaves[0], 1.0)


def part_crowns(tree, rng, topo, leafy: np.ndarray) -> None:
    """The crowns of the limbs of one old tree knock against each other as those of neighbors do, and keep a gap. The small
    one gives way more, so that in time a few limbs carry the crown and what was crowded between them is gone."""
    p, N = tree.p, tree.nodes
    tips = (N.tip == 1) & ~leads(tree, tree._rank_order(topo))
    at = np.nonzero(leafy | tips)[0]
    owner, part = crowns(tree, topo, leafy)
    # half of an even round crown lies within 0.71 of its radius
    wide = 2.83 * float(np.median(np.hypot(*(N.pos[at] - N.pos[at].mean(axis=0))[:, :2].T)))
    tall = float(N.pos[:, 2].max() - tree.origin[2])
    gap = min(GAP * min(wide, tall), 1.5) * p.broken_crown * tree.old
    reach = gap * np.clip((0.03 / np.maximum(part[at], 1e-6)) ** 0.25, 0.6, 1.5) * tips[at]
    if len(np.unique(owner[at])) < 2 or gap <= 0.0:
        return
    near = at[within_reach(N.pos[at], owner[at], reach, leafy[at])]
    struck = near[rng.random(len(near)) < 0.4]
    N.tip[struck] = 2
    lost = np.zeros(len(N), bool)
    lost[struck] = True
    tree.buds.compact(~lost[tree.buds.node])


def lean(tree, every: int = 5) -> None:
    """Let the whole tree go over a little to its own side, a step every few years, until it has settled."""
    N, habit = tree.nodes, tree.habit
    if tree.age % every or habit.slant <= 0.0 or tree.age > tree.p.full_grown + SETTLED:
        return
    omega = np.zeros((len(N), 3))
    omega[N.parent == 0] = np.array([-np.sin(habit.leans), np.cos(habit.leans), 0.0]) * habit.slant * tree.old * every
    tree._turn(omega)


def straighten(tree, topo) -> None:
    """Even out the bends of thick wood. Where a young tree lost its leader, its stem steps aside and goes on upward. The wood
    of later years fills such a step, so that an old bole swings through it, and a bend as long as the bole is wide is gone."""
    N = tree.nodes
    parent, after = np.maximum(N.parent, 0), N.main
    pieces = N.pos - N.pos[parent]
    length = np.maximum(tree._segment_lengths(), 1e-6)
    along = pieces / length[:, None]
    inside = np.nonzero(topo.is_main & (after >= 0) & (N.parent > 0) & (N.radius > 0.03) & topo.is_main[parent])[0]
    if len(inside) == 0:
        return
    bent, trunk = along.copy(), inside[topo.order[inside] == 0]
    for k in range(1 + round(PLUMB * one_leader(tree.p.side_vigor))):
        at = trunk if k else inside
        ease = np.minimum(EASE * tree.old * (N.radius[at] / length[at]) ** 2, 0.25)[:, None]
        bent[at] += ease * (bent[parent[at]] + bent[after[at]] - 2.0 * bent[at])
        bent[at] /= np.maximum(np.linalg.norm(bent[at], axis=1, keepdims=True), 1e-9)
    moved = np.zeros_like(pieces)
    moved[inside] = (bent - along)[inside] * length[inside, None]
    N.pos = N.pos + path_sum(N.parent, moved)


def keep_dead(tree, rng, topo, year: int, dying: np.ndarray) -> np.ndarray:
    """Nodes that fall this year, of those that are ``dying`` and those that stand dead. A share ``dead_wood`` of the branches
    that die, and of the limbs that a storm would take, stays where it is, without bud or leaf, and drops from its thin ends
    inward over the years."""
    p, N = tree.p, tree.nodes
    stands = N.dead > 0
    gone = topo.descendants_of(dying)
    first = dying & ~stands & ~gone[np.maximum(N.parent, 0)]
    stays = topo.descendants_of(first & (rng.random(len(N)) < p.dead_wood))
    N.dead[stays & ~stands], N.tip[stays] = year, 2
    tree.buds.compact(~stays[tree.buds.node])
    rotten = stands & (year - N.dead > STANDS[0] + STANDS[1] * N.radius)
    return topo.descendants_of(first & ~stays | rotten)


def turn_tips(tree, rng, tips: np.ndarray) -> np.ndarray:
    """Carry on the shoots at ``tips`` that have ended: the bud beside each goes on at an angle to the old shoot, and often the
    one across from it opens too, which makes the forked, crooked twigs of old oaks. Returns the directions of these."""
    from .sim import _unit, _perp

    h = tree.nodes.heading[tips]
    side = _unit(_perp(rng.normal(0.0, 1.0, h.shape), h))
    angle = np.radians(rng.uniform(0.4, 1.0, len(tips)) * tree.p.branch_angle)[:, None]
    tree.nodes.heading[tips] = _unit(np.cos(angle) * h + np.sin(angle) * side)
    return _unit(np.cos(angle) * h - np.sin(angle) * side)


def wires(tree, topo, leafy: np.ndarray) -> np.ndarray:
    """True for nodes of thin branches that have too few growing tips for their bare wood, or no leaf at all."""
    N = tree.nodes
    bare = tree._segment_lengths() * ~leafy
    tips, meters = topo.subtree_sum((N.tip == 1).astype(np.float64)), topo.subtree_sum(bare)
    return (N.radius < THIN) & (topo.order > 0) & (((tips < TIPS_PER_METER * meters) & (meters > BARE)) | ((tips < 0.5) & (meters > 0.0)))


def low_limbs(tree, topo) -> np.ndarray:
    """True for the limbs that grow from the trunk below the height at which the crown of an old tree begins."""
    p, N = tree.p, tree.nodes
    rel = N.pos - tree.origin
    parent = np.maximum(N.parent, 0)
    begins = p.clear_bole * tree.old * float(rel[:, 2].max()) * (0.6 + 0.3 * tree.habit.foot(*(rel - rel[parent])[:, :2].T))
    return topo.is_head & (topo.order[parent] == 0) & (tree._rank_order(topo) > 0) & (rel[parent, 2] < begins)


def storm(tree, rng, topo, leafy: np.ndarray) -> np.ndarray | None:
    """Nodes at which a storm breaks a limb this year, or None if nothing breaks."""
    p, N = tree.p, tree.nodes
    blows = rng.random(4)       # as many numbers every year, so that one more loss changes nothing about the years after it
    if blows[0] >= p.lost_limbs / 100.0 * tree.old:
        return None
    order, leaves = tree._rank_order(topo), topo.subtree_sum(leafy.astype(np.float64))
    part = leaves / max(leaves[0], 1.0)
    heads = np.nonzero(topo.is_head & (order >= 1) & (order <= 2) & (part > 0.002) & (part < 0.24))[0]
    cut = np.zeros(len(N), bool)
    if len(heads) == 0:
        return None
    weight = np.cumsum(part[heads] ** 0.7)
    limb = heads[min(np.searchsorted(weight, blows[1] * weight[-1]), len(heads) - 1)]
    # it breaks at the trunk or some way out, and takes along what it strikes as it comes down
    axis = np.nonzero(topo.head == limb)[0]
    axis = axis[np.argsort(topo.index[axis])]
    cut[axis[int(0.45 * blows[2] ** 1.5 * len(axis))]] = True
    lost = part[limb]
    if lost < 0.03:
        foot, tip = N.pos[N.parent[heads]] - tree.origin, N.pos[heads] - N.pos[N.parent[heads]]
        mine = np.nonzero(heads == limb)[0][0]
        turn = np.abs(np.angle(np.exp(1j * (np.arctan2(tip[:, 1], tip[:, 0]) - np.arctan2(tip[mine, 1], tip[mine, 0])))))
        away = np.hypot(turn / 0.6, (foot[:, 2] - foot[mine, 2]) / 1.5)
        for k in np.argsort(away):
            if lost > 0.03 * (0.5 + blows[3]) or away[k] > 2.0:
                break
            cut[heads[k]], lost = True, lost + part[heads[k]]
    return cut
