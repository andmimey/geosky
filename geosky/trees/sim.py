"""Tree growth simulation.

A tree is a set of nodes joined by parent links. Each simulated year:

1. Light. Leaf area from every tree in the stand is binned into a shared light field, and
   each bud reads how much sky it sees and from where.
2. Self-pruning. Branches whose leaves sit in deep shade die back. Old bark that light has
   reached, or that has lost the crown above it, may sprout (``epicormic``).
3. Vigor. Each shoot tip gets vigor in proportion to the light it sees, reduced for every
   step it sits below the trunk in the branching hierarchy (apical control).
4. Bud fate. Tip buds may die; dormant side buds with enough vigor open.
5. Shoots. Each growing bud adds nodes, steered by gravity, light and chance.
6. Thickening. Radii follow the pipe model.
7. Mechanics. Branches bend under the weight they have gained since last year, against
   the stiffness of the wood they have now, and reaction wood lifts their young ends.
8. Dominance. At every fork the stronger child becomes the continuation of the axis.
9. Wind. Where the crowns of neighbors come within reach of each other, twigs knock together
   and buds are lost (``crown_shyness``, off by default).

Only numpy is needed, so the simulation runs outside Blender too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import native
from . import old_age, pruning
from .contact import within_reach
from .light import LightField
from .params import TreeParams
from .store import Store
from .topology import Topology, path_sum

GOLDEN_ANGLE = np.radians(137.50776)
UP = np.array([0.0, 0.0, 1.0])
#: share of open-sky light below which a shoot counts as shaded
SHADED = 0.9
#: shoots per meter of old wood that a full stimulus wakes in a year, at ``epicormic`` 1
SPROUTS_PER_METER = 2.5
#: distance in meters at which clinging shoots follow a surface
CLING_GAP = 0.12
#: difference in growth strain between reaction wood and the wood opposite it
REACTION_STRAIN = 0.002
#: heights of a tree in meters from which its crown begins to swing into its neighbors, and from which it does so fully
SWINGS = (5.0, 15.0)
#: How far twigs travel in the wind in each direction, compared with the reach of ``shyness_gap``. The trunk carries
#: them sideways; a branch that stands out level hardly gives along its length but bobs up and down, which goes further.
BOB = np.array([1.0, 1.0, 2.0])

NODE_FIELDS = {
    "pos": (np.float64, (3,), 0.0),
    "parent": (np.int64, (), -1),
    "main": (np.int64, (), -1),
    "birth": (np.int32, (), 0),
    "radius": (np.float64, (), 0.0),
    "heading": (np.float64, (3,), 0.0),
    "ref": (np.float64, (3,), 0.0),
    "phi": (np.float64, (), 0.0),
    "tip": (np.int8, (), 0),          # 1: live terminal bud, 2: dead end
    "reserve": (np.float64, (), 0.0),
    "starve": (np.int16, (), 0),
    "tip_starve": (np.int16, (), 0),
    "tset": (np.float64, (3,), 0.0),
    "light": (np.float64, (), 1.0),
    "vigor": (np.float64, (), 0.0),
    "cut": (np.bool_, (), False),
    "gene": (np.float64, (), 1.0),     # this branch's own growth rate, relative to the species
    "rebase": (np.int16, (), 0),       # branching order at which this part of the tree started over as a leader
    "uid": (np.int64, (), -1),         # a number the node keeps for life, to follow it from year to year
    "used_light": (np.float64, (), 1.0),  # the light the bark here has grown used to
    "used_crown": (np.float64, (), 0.0),  # the lit foliage this wood has been carrying
    "sprout": (np.bool_, (), False),   # part of a shoot that came from old wood
    "dead": (np.int32, (), 0),         # the year in which a branch of an old tree died that still stands, 0 for living wood
    "extent": (np.float64, (), 0.0),   # how far this part of an old crown reaches, as the logarithm of a factor
}

BUD_FIELDS = {
    "node": (np.int64, (), -1),
    "dir": (np.float64, (3,), 0.0),
    "birth": (np.int32, (), 0),
    "t": (np.float64, (), 1.0),
    "boost": (np.float64, (), 1.0),
    "sprout": (np.bool_, (), False),   # woken under old bark
}


def _unit(v: np.ndarray) -> np.ndarray:
    if native.core and v.ndim == 2:
        return native.core.units(v)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _perp(target: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """The part of ``target`` that is square to ``heading``."""
    if native.core and target.ndim == 2:
        return native.core.perps(target, heading)
    return target - (target * heading).sum(axis=-1, keepdims=True) * heading


def _rotate(vectors: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """Rotate each vector by the matching rotation vector (axis times angle)."""
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    axis = rotvec / np.maximum(angle, 1e-12)
    c, s = np.cos(angle), np.sin(angle)
    return vectors * c + np.cross(axis, vectors) * s + axis * (axis * vectors).sum(axis=-1, keepdims=True) * (1 - c)


def _shade(light: np.ndarray) -> np.ndarray:
    """How shaded a place is: 0 with an open sky, 1 in the dark."""
    return np.clip(1.0 - light / SHADED, 0.0, 1.0)


def _any_perpendicular(v: np.ndarray) -> np.ndarray:
    helper = np.where(np.abs(v[..., 2:3]) < 0.9, UP, np.array([1.0, 0.0, 0.0]))
    return _unit(np.cross(helper, v))


def leaf_area(p: TreeParams, old: float, pos: np.ndarray, length: np.ndarray, leafy: np.ndarray, growing: np.ndarray):
    """Positions and optical areas of the foliage on nodes at ``pos``: for each that is ``leafy`` by the length of its shoot, and
    for a ``growing`` tip at least by that of its twig."""
    twig = max(p.node_spacing, old * old_age.TWIG) if p.leaf_years == 1 else p.node_spacing
    area = p.shade_cast * np.maximum(length, np.where(growing, twig, 0.0))
    return pos[leafy], area[leafy]


@dataclass
class Environment:
    """What surrounds the trees: ground level, solid obstacles, shade and forces."""

    ground: float = 0.0
    #: callables f(points) -> bool array, true where a point is inside something solid
    solids: list = field(default_factory=list)
    #: callables f(points) -> optical density per meter (0 in open air; large inside a wall)
    shades: list = field(default_factory=list)
    #: callables f(points) -> vectors added to the growth direction, per meter
    forces: list = field(default_factory=list)
    #: extra (lo, hi) boxes the light field must cover, so that shade from outside the crown counts
    extents: list = field(default_factory=list)
    #: callables f(stand) run at the start of every year, for surroundings that change over time
    hooks: list = field(default_factory=list)
    #: optional f(x, y) -> ground height, for trees that stand on uneven ground
    ground_at: object = None
    #: what the methods below were asked to add, in words, and how many functions that made
    asked: list = field(default_factory=list)
    _made: int = 0

    def ground_height(self, points: np.ndarray) -> np.ndarray:
        """Height of the ground under each point."""
        if self.ground_at is None:
            return np.full(len(points), self.ground)
        return np.asarray(self.ground_at(points[:, 0], points[:, 1]), dtype=np.float64)

    def inside(self, points: np.ndarray) -> np.ndarray:
        hit = np.zeros(len(points), dtype=bool)
        for f in self.solids:
            hit |= f(points)
        return hit

    def density(self, points: np.ndarray) -> np.ndarray:
        out = np.zeros(len(points))
        for f in self.shades:
            out += f(points)
        return out

    def force(self, points: np.ndarray) -> np.ndarray:
        out = np.zeros_like(points)
        for f in self.forces:
            out += f(points)
        return out

    def _functions(self) -> int:
        return len(self.solids) + len(self.shades) + len(self.forces) + len(self.hooks)

    def _note(self, before: int, *asked) -> None:
        """Remember what the functions added since there were ``before`` of them stand for."""
        self.asked.append(asked)
        self._made += self._functions() - before

    def described(self) -> list | None:
        """Everything around the trees but the ground, in words and numbers, or None if some of it was given as functions."""
        return self.asked if self._made == self._functions() else None

    # ---------------------------------------------------------------- builders
    def add_obstacle(self, shape: dict, solid: bool = True, shade: bool = True, avoid: float = 0.0,
                     cling: float = 0.0, reach: float = 3.0) -> None:
        """Add something the trees have to live with. ``shape`` is a dict as in geosky/shapes.py, from a plain
        box to a building read from a file, in scene coordinates.

        ``solid``: a shoot that would grow into the shape stops there for good, and the buds behind it
        carry on. The crown ends in a flat face at the wall, as a hedge does behind a fence.
        ``shade``: the shape blocks light. Trees beside it lean and fill out toward the open side.
        ``avoid``: shoots turn away as they come near, so the crown keeps its distance instead of pressing
        against the shape. 1 is a gentle bend, 5 a sharp one that also makes the trunk lean.
        ``cling``: shoots turn toward the shape and run along its surface, a hand's breadth off, like a
        tree trained on a wall or a climber on a tower. 1 presses the near side of the crown to the wall, 4
        takes the whole plant there. Set ``shade`` to false for a climber, or the wall starves it.

        ``avoid`` and ``cling`` are strengths per meter of growth. They work within ``reach`` meters of the
        surface and fade toward that distance.
        """
        from .. import shapes

        dist, before = shapes.sdf(shape), self._functions()
        if solid:
            self.solids.append(lambda p, d=dist: d(p) < 0.0)
        if shade:
            self.shades.append(lambda p, d=dist: np.where(d(p) < 0.0, 200.0, 0.0))
            box = shapes.bounds(shape)
            if box is not None:
                self.extents.append(box)
        if avoid or cling:
            def push(p, d=dist):
                eps = 0.05
                here = d(p)
                grad = np.stack([d(p + np.array(e)) - here for e in ((eps, 0, 0), (0, eps, 0), (0, 0, eps))], axis=1) / eps
                near = np.clip(1.0 - np.maximum(here, 0.0) / reach, 0.0, 1.0)
                # the pull lets go close to the surface and turns around on it, so that shoots follow the wall
                # instead of running into it
                pull = cling * np.clip((here - CLING_GAP) / CLING_GAP, -1.0, 1.0)
                return ((avoid - pull) * near)[:, None] * grad
            self.forces.append(push)
        self._note(before, "obstacle", shapes.described(shape), solid, shade, avoid, cling, reach)

    def add_neighbors(self, center, distance: float = 6.0, height: float | None = None, density: float = 0.3,
                     thickness: float = 4.0, height_ratio: float = 0.9, from_year: int = 0,
                     until_year: int | None = None) -> None:
        """Imitate neighboring trees: a ring of shade ``distance`` meters away.

        Trees grown inside it reach up for light, drop their low branches and keep a narrow
        crown, as in a forest. With ``height`` the ring has a fixed height in meters (an old
        wood around a young tree). Without it the ring grows with the trees, staying
        ``height_ratio`` times as tall as the tallest of them (neighbors of the same age).
        ``density`` is the shade per meter of ring. ``from_year`` and ``until_year`` give the
        years, counted from the planting of the oldest tree, between which the neighbors stand: a
        site that closes in, or a wood that is felled around a tree.
        """
        c, before = np.asarray(center, dtype=np.float64), self._functions()
        state = {"top": height if height is not None else 0.0, "standing": from_year <= 0}

        def ring(p):
            if not state["standing"]:
                return np.zeros(len(p))
            r = np.linalg.norm(p[:, :2] - c[:2], axis=1)
            return np.where((r > distance) & (r < distance + thickness) & (p[:, 2] < c[2] + state["top"]), density, 0.0)
        self.shades.append(ring)
        reach = distance + thickness
        box = [c - np.array([reach, reach, 0.0]), c + np.array([reach, reach, state["top"]])]
        self.extents.append(box)
        if height is None:
            def follow(stand):
                tops = [t.nodes.pos[:, 2].max() - t.origin[2] for t in stand.trees if len(t.nodes)]
                state["top"] = height_ratio * max(tops, default=0.0)
                box[1][2] = c[2] + state["top"]
            self.hooks.append(follow)
        if from_year > 0 or until_year is not None:
            def come_and_go(stand):
                state["standing"] = stand.year >= from_year and (until_year is None or stand.year < until_year)
            self.hooks.append(come_and_go)
        self._note(before, "neighbors", c.tolist(), distance, height, density, thickness, height_ratio, from_year, until_year)

    def add_wind(self, azimuth: float, strength: float = 0.3) -> None:
        """A prevailing wind blowing from compass bearing ``azimuth``. Growth leans downwind."""
        a = np.radians(azimuth)
        push = -np.array([np.sin(a), np.cos(a), 0.0]) * strength
        before = self._functions()
        self.forces.append(lambda p: np.broadcast_to(push, p.shape).copy())
        self._note(before, "wind", azimuth, strength)


class Tree:
    """One growing tree."""

    def __init__(self, params: TreeParams, seed: int = 0, origin=(0.0, 0.0, 0.0), planted: int = 0,
                 env: Environment | None = None, name: str = "tree"):
        self.plan = params          # the parameters for the whole life, with their stages
        self.p = params.at_age(0)   # the parameters in force this year
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.origin = np.asarray(origin, dtype=np.float64)
        self.planted = planted
        self.env = env or Environment()
        self.age = 0
        self.nodes = Store(NODE_FIELDS)
        self.buds = Store(BUD_FIELDS)
        self.events: list = []
        self.log: list[dict] = []
        # features that are off by default draw from their own stream, so that switching one on
        # leaves the rest of the tree as it was
        self._sprout_rng = np.random.default_rng([seed, 1])
        self._wind_rng = np.random.default_rng([seed, 2])
        self._renewal_rng = np.random.default_rng([seed, 3])
        self._extent_rng, self._storm_rng, self._limb_rng, self._dead_rng = (np.random.default_rng([seed, k]) for k in (5, 6, 7, 8))
        #: how far the tree is into old age, from 0 to 1, and what sets it apart from others of its kind
        self.old = 0.0
        self.habit = old_age.Habit(seed, params.character)
        self.was_cut = False       # whether a cut has ever set buds free to start over as leaders
        start = UP
        if params.lean > 0.0:
            tilt, bearing = np.radians(params.lean), np.radians(params.lean_azimuth)
            start = np.array([np.sin(tilt) * np.sin(bearing), np.sin(tilt) * np.cos(bearing), np.cos(tilt)])
        lean = self.rng.normal(0.0, 0.03, 3)
        heading = _unit(start + np.array([lean[0], lean[1], 0.0]))
        self.nodes.add(1, pos=self.origin, heading=heading, ref=_any_perpendicular(heading),
                       radius=params.tip_radius, tip=1, birth=planted, phi=self.rng.uniform(0, 2 * np.pi), uid=0)
        self._next_uid = 1

    # ------------------------------------------------------------------ light
    def leaf_points(self, year: int):
        """Positions and optical areas of this tree's foliage, for the light field."""
        N = self.nodes
        return leaf_area(self.p, self.old, N.pos, self._segment_lengths(), self._leafy(year - 1), N.tip == 1)

    def _leafy(self, year: int) -> np.ndarray:
        """Nodes that carry foliage in the summer of ``year``."""
        N = self.nodes
        return ((year - N.birth) < self.p.leaf_years) & (N.tip != 2) | (N.tip == 1)

    def _segment_lengths(self) -> np.ndarray:
        N = self.nodes
        if native.core:
            return native.core.segments(N.parent, N.pos)[1]
        par = np.where(N.parent >= 0, N.parent, 0)
        seg = np.linalg.norm(N.pos - N.pos[par], axis=1)
        seg[N.parent < 0] = 0.0
        return seg

    # ------------------------------------------------------------------- step
    def begin_year(self) -> None:
        """Take up the parameters of the stage of life the tree is in."""
        self.p = self.plan.at_age(self.age)
        self.old = old_age.share(self.age, self.p.full_grown)

    def step(self, year: int, light: LightField) -> None:
        """Grow one year."""
        if year < self.planted:
            return
        p, N = self.p, self.nodes
        topo = Topology(N.parent, N.main)
        Q, L = light.sample(N.pos)
        N.light = Q

        if self._shed(year, topo, Q):
            topo = Topology(N.parent, N.main)
            Q, L = light.sample(N.pos)
        for event in [e for e in self.events if pruning.due(e, self.age)]:
            if pruning.apply(self, event, topo):
                topo = Topology(N.parent, N.main)
                Q, L = light.sample(N.pos)

        if p.epicormic > 0.0:
            self._sprout(year, topo, Q, L)

        v, v_term, bud_v = self._allocate(year, topo, Q)
        N.vigor = v
        growers = self._bud_fate(year, topo, Q, L, v_term, bud_v)
        self._grow_shoots(year, growers, light)

        topo = Topology(N.parent, N.main)
        before = N.radius.copy()
        self._thicken(topo)
        self._bend(year, topo, before)
        if self.old > 0.0:
            old_age.straighten(self, topo)
            old_age.lean(self)
            if self.age % 2 == 0 and p.broken_crown > 0.0:
                old_age.part_crowns(self, self._limb_rng, topo, self._leafy(year))
        self._dominance(topo)
        self.age += 1
        self.log.append({"age": self.age, "nodes": len(N), "tips": int((N.tip == 1).sum()),
                         "height": float(N.pos[:, 2].max() - self.origin[2])})

    # ---------------------------------------------------------------- shedding
    def _shed(self, year: int, topo: Topology, Q: np.ndarray) -> bool:
        p, N, B = self.p, self.nodes, self.buds
        n = len(N)
        if n < 3:
            return False
        # a shoot tip that stays below the light it needs dies back
        tips = N.tip == 1
        dark = tips & (Q < p.shed_threshold)
        N.tip_starve = np.where(dark, N.tip_starve + 1, 0)
        dying = dark & (N.tip_starve >= p.shed_patience)
        dying[0] = False
        N.tip[dying] = 2

        leafy = self._leafy(year - 1)
        gain = topo.subtree_sum(leafy * Q)
        leaves = topo.subtree_sum(leafy.astype(np.float64))
        has_bud = np.bincount(B.node, minlength=n) > 0 if len(B) else np.zeros(n, dtype=bool)
        live = topo.subtree_sum(((N.tip == 1) | has_bud).astype(np.float64))
        heads = topo.is_head
        mean_light = gain / np.maximum(leaves, 1e-9)
        starving = heads & (mean_light < p.shed_threshold)
        N.starve = np.where(starving, N.starve + 1, 0)
        drop = heads & (N.starve >= p.shed_patience)
        # wood with no living tip or bud beyond it is dead and falls
        drop |= (live < 0.5) & ((year - N.birth) >= 1)
        if p.clear_trunk > 0.0:
            height = float(N.pos[:, 2].max() - self.origin[2])
            clear = min(p.clear_trunk, 0.45 * height)
            par = np.where(N.parent >= 0, N.parent, 0)
            on_trunk = topo.order[par] == 0
            # stems that regrew from a cut are leaders in their own right and stay, and so do sprouts
            drop |= heads & on_trunk & ((N.pos[par, 2] - self.origin[2]) < clear) & (self._rank_order(topo) > 0) & ~N.sprout
        if self.old > 0.0:
            drop |= old_age.wires(self, topo, leafy)
            if p.clear_bole > 0.0:
                drop |= old_age.low_limbs(self, topo)
            broken = old_age.storm(self, self._storm_rng, topo, leafy)
            if broken is not None:
                drop |= broken
            if p.dead_wood > 0.0:
                drop[0] = False
                drop = old_age.keep_dead(self, self._dead_rng, topo, year, drop)
        drop[0] = False
        changed = bool(drop.any())
        if changed:
            self._remove(topo.descendants_of(drop))
        if p.ground_clearance > 0.0 and len(self.nodes) > 2:
            changed |= self._trim_low(year, Topology(self.nodes.parent, self.nodes.main) if changed else topo)
        return changed

    def _trim_low(self, year: int, topo: Topology) -> bool:
        """Cut back whatever hangs below the clearance height. The stubs stay alive and try again."""
        p, N = self.p, self.nodes
        height = float(N.pos[:, 2].max() - self.origin[2])
        gap = min(p.ground_clearance, 0.3 * height)
        if self.old > 0.0:
            gap = gap * self.habit.foot(*(N.pos - self.origin)[:, :2].T) ** self.old
        low = (N.pos[:, 2] - self.env.ground_height(N.pos)) < gap
        cut = low & (self._rank_order(topo) > 0) & ((year - N.birth) >= 1)
        cut[0] = False
        if not cut.any():
            return False
        gone = topo.descendants_of(cut)
        par = N.parent[gone]
        stubs = np.unique(par[(par >= 0) & ~gone[np.maximum(par, 0)]])
        if p.weeping <= 0.0:
            # A stub left pointing at the ground would grow down again and be cut again, and thicken
            # into a hook. Take such a limb back to where it runs level, or to the fork it grew from.
            children = np.bincount(N.parent[(N.parent >= 0) & ~gone], minlength=len(N))
            rank = self._rank_order(topo)
            front = stubs
            for _ in range(400):
                back = front[(children[front] == 0) & (N.heading[front, 2] < -0.2) & (rank[front] > 0) & (N.parent[front] > 0)]
                if len(back) == 0:
                    break
                gone[back] = True
                np.subtract.at(children, N.parent[back], 1)
                front = np.unique(N.parent[back])
            par = N.parent[gone]
            stubs = np.unique(par[(par >= 0) & ~gone[np.maximum(par, 0)]])
        new_index = np.cumsum(~gone) - 1
        stubs = new_index[stubs]
        self._remove(gone)
        N = self.nodes
        has_child = np.bincount(N.parent[N.parent >= 0], minlength=len(N)) > 0
        ends = stubs[~has_child[stubs]]
        N.tip[ends] = 1
        N.main[ends] = -1
        return True

    def _remove(self, gone: np.ndarray) -> None:
        """Delete nodes (whole subtrees) and everything attached to them."""
        N, B = self.nodes, self.buds
        gone = gone.copy()
        gone[0] = False
        remap = N.compact(~gone)
        N.parent = np.where(N.parent >= 0, remap[np.maximum(N.parent, 0)], -1)
        N.main = np.where(N.main >= 0, remap[np.maximum(N.main, 0)], -1)
        if len(B):
            new_node = remap[B.node]
            keep = new_node >= 0
            B.node = new_node
            B.compact(keep)

    # -------------------------------------------------------------- sprouting
    def _sprout(self, year: int, topo: Topology, Q: np.ndarray, L: np.ndarray) -> None:
        """Wake buds under the bark of old wood (epicormic shoots).

        Such buds are held back by shade and by the crown above them. They open when the light at
        the bark rises well above what it has been used to, or when the foliage the wood carries
        falls well below what it had (Meier, Saunders and Michler 2012, Tree Physiology 32). The
        bark gets used to a new state in a few years, so a wave of sprouts follows each shock and
        then ends. Trees that nothing happens to do not sprout.
        """
        p, N, B, rng = self.p, self.nodes, self.buds, self._sprout_rng
        carried = topo.subtree_sum(self._leafy(year - 1) * Q)
        lit = np.clip((Q - N.used_light - 0.15) / 0.3, 0.0, 1.0)
        lost = np.where(N.used_crown > 3.0, 1.0 - carried / np.maximum(N.used_crown, 1e-9), 0.0)
        stimulus = np.maximum(lit, np.clip((lost - 0.3) / 0.4, 0.0, 1.0)) * np.minimum(Q / p.break_threshold, 1.0)
        N.used_light += (Q - N.used_light) / 3.0
        N.used_crown = np.maximum(carried, N.used_crown + (carried - N.used_crown) / 3.0)
        old = (year - N.birth >= 4) & (N.radius > 4.0 * p.tip_radius) & (topo.child_count <= 1) & (N.dead == 0)
        chance = p.epicormic * SPROUTS_PER_METER * stimulus * self._segment_lengths() * old
        at = np.nonzero(rng.random(len(N)) < chance)[0]
        if len(at) == 0:
            return
        # they leave the bark at about 55 degrees, on whichever side is lighter
        h = N.heading[at]
        side = _unit(_perp(rng.normal(0.0, 1.0, h.shape), h))
        side = _unit(side + 1.5 * _perp(L[at] / np.maximum(np.linalg.norm(L[at], axis=1, keepdims=True), 1e-9), h))
        theta = np.radians(rng.uniform(45.0, 65.0, len(at)))[:, None]
        B.add(len(at), node=at, dir=np.cos(theta) * h + np.sin(theta) * side, birth=year - 1, sprout=True,
              boost=0.5 + 0.5 * stimulus[at])

    # -------------------------------------------------------------- allocation
    def _side_vigor(self) -> float:
        p = self.p
        c = p.side_vigor
        if p.side_vigor_mature is not None:
            t = min(self.age / max(p.maturity_age, 1e-6), 1.0)
            c = c + (p.side_vigor_mature - c) * t
        return c

    def _allocate(self, year: int, topo: Topology, Q: np.ndarray):
        """Vigor of every shoot tip and dormant bud.

        A tip's vigor is the light it sees, scaled down once for every step it sits away from
        the trunk in the branching hierarchy. Because the hierarchy follows the thickest path
        at each fork, a side branch that outgrows its leader inherits the leader's vigor.
        """
        p, N, B = self.p, self.nodes, self.buds
        c = self._side_vigor()
        c2 = c if p.twig_vigor is None else p.twig_vigor
        order = self._rank_order(topo)
        rank = np.where(order == 0, 1.0, c * c2 ** np.maximum(order - 1, 0))
        v_term = p.vigor * Q * rank
        if len(B):
            b_order = order[B.node] + 1
            bud_v = p.vigor * Q[B.node] * c * c2 ** (b_order - 1)
        else:
            bud_v = np.zeros(0)
        if p.apical_control != 0.0:
            v_term, bud_v = self._favor_one_end(p.apical_control, topo, order, v_term, bud_v)
        if p.shade_avoidance > 0.0:
            # what a shaded leader takes, the side branches go without
            keep = 1.0 - 0.8 * p.shade_avoidance * self._leader_shade(Q)
            v_term = np.where(order == 0, v_term, v_term * keep)
            bud_v = bud_v * keep
        return v_term, v_term, bud_v

    def _favor_one_end(self, control: float, topo: Topology, order: np.ndarray, v_term, bud_v):
        """Share the crown's vigor out again in favor of its top or its base.

        The total stays the same, as in the priority scheme of Palubicki et al. 2009 (ACM Transactions
        on Graphics 28:3): what one end of the crown loses, the other gains.
        """
        N, B = self.nodes, self.buds
        h = self._crown_height(topo)
        if control > 0.0:
            # every branch loses, the lowest most; the leader takes what they lose
            side = (1.0 - 0.9 * control * (1.0 - h)) * (1.0 - 0.3 * control)
            leader = np.ones(len(N))
        else:
            side = leader = 1.0 + 0.9 * control * h
        weight = np.where(order == 0, leader, side)
        tips = N.tip == 1
        before, after = v_term[tips].sum(), (v_term * weight)[tips].sum()
        gain = min(before / max(after, 1e-9), 3.0)
        weight = np.where((order == 0) | (control < 0.0), weight * gain, weight)
        return v_term * weight, bud_v * side[B.node] * (gain if control < 0.0 else 1.0)

    def _crown_height(self, topo: Topology) -> np.ndarray:
        """Where each node's branch leaves the trunk: 0 at the lowest branch, 1 at the top of the leader."""
        N = self.nodes
        order = self._rank_order(topo)
        stem = np.where(order == 0, np.arange(len(N)), N.parent)
        while (order[stem] > 0).any():
            stem = stem[stem]
        z = N.pos[stem, 2]
        low = z[order > 0].min() if (order > 0).any() else z.min()
        return np.clip((z - low) / max(z.max() - low, 1e-6), 0.0, 1.0)

    def _leader_shade(self, Q: np.ndarray) -> float:
        """How shaded the highest living shoot tip is, from 0 to 1."""
        N = self.nodes
        tips = np.nonzero(N.tip == 1)[0]
        return float(_shade(Q[tips[np.argmax(N.pos[tips, 2])]])) if len(tips) else 0.0

    def _rank_order(self, topo: Topology) -> np.ndarray:
        """Branching order as growth sees it: a shoot released by a cut starts over as a leader."""
        rank = np.maximum(topo.order - self.nodes.rebase, 0)
        if self.old > 0.0 and not self.was_cut:
            # Where sprouts took over their limbs in turn, the orders beyond them have dropped. They are no leaders for that, or the
            # crown of an old redwood would fill with upright stems that nothing holds back.
            rank = np.maximum(rank, topo.order > 0)
        return rank

    def _growth_limits(self, topo: Topology) -> np.ndarray:
        """Slow-down of shoot growth with height and with distance from the trunk."""
        p, N = self.p, self.nodes
        height = N.pos[:, 2] - self.origin[2]
        # distance along the branches since leaving the trunk (or the stem that regrew after a cut)
        out = path_sum(N.parent, self._segment_lengths() * (self._rank_order(topo) > 0))
        if self.old > 0.0:
            return old_age.limits(self, self._rank_order(topo), out, height)
        f_h = np.clip(1.0 - (np.maximum(height, 0.0) / p.max_height) ** 2, 0.0, 1.0)
        f_r = 1.0 / (1.0 + (out / p.reach) ** 3)
        return f_h * f_r

    # ---------------------------------------------------------------- bud fate
    def _bud_fate(self, year: int, topo: Topology, Q, L, v_term, bud_v) -> dict:
        p, N, B, rng = self.p, self.nodes, self.buds, self.rng
        limits = self._growth_limits(topo)
        min_len = 0.6 * p.node_spacing

        # terminal buds
        tips = np.nonzero(N.tip == 1)[0]
        order = self._rank_order(topo)
        die = rng.random(len(tips)) < p.tip_abortion
        die &= (year - N.birth[tips]) >= 1
        die &= len(N) > 4
        # A young trunk keeps its leader until it has made a clear stem, the way a nursery trains
        # it. Losing the leader lower down would leave a crank in the bole for life.
        die &= ~((order[tips] == 0) & (N.pos[tips, 2] - self.origin[2] < max(p.clear_trunk, 1.0) + 1.5))
        renewal = old_age.RENEWAL * self.old if p.renewal is None else p.renewal
        if self.old > 0.0:
            # in an old crown the bud beside a shoot that ends carries it on
            goes_on, lead = die & (self._renewal_rng.random(len(tips)) < renewal * self.old), old_age.leads(self, order[tips])
            turning = tips[goes_on & ~lead]
            forks = turning, old_age.turn_tips(self, self._renewal_rng, turning)
            die &= ~goes_on & ~lead
        N.tip[tips[die]] = 2
        tips = tips[~die]
        # leaders grow at the full rate of the species; only side branches differ from each other
        gene = np.where(order[tips] == 0, 1.0, N.gene[tips])
        length = p.shoot_length * np.minimum(v_term[tips], 1.0) * limits[tips] * gene + N.reserve[tips]
        stretch = np.ones(len(tips))
        if p.shade_avoidance > 0.0:
            # A shaded leader draws out its internodes (Smith 1982, Annual Review of Plant Physiology 33).
            # In deep shade there is little to draw on, so the gain is largest in half shade.
            stretch += np.where(order[tips] == 0, 1.5 * p.shade_avoidance * _shade(Q[tips]), 0.0)
            length *= stretch
        # a hanging shoot stops short of the ground
        hanging = (N.heading[tips, 2] < -0.3) & (N.pos[tips, 2] - self.env.ground_height(N.pos[tips]) < 0.6)
        length = np.where(hanging, 0.0, length)
        grow = length >= min_len
        N.reserve[tips[~grow]] = length[~grow]
        N.reserve[tips[grow]] = 0.0
        t_idx = tips[grow]
        g_node = [t_idx]
        g_dir = [N.heading[t_idx]]
        g_ref = [N.ref[t_idx]]
        g_phi = [N.phi[t_idx]]
        g_len = [length[grow]]
        g_new = [np.zeros(len(t_idx), dtype=bool)]
        g_order = [order[t_idx]]
        g_rebase = [N.rebase[t_idx]]
        g_gene = [N.gene[t_idx]]
        g_extent = [N.extent[t_idx]]
        g_stretch = [stretch[grow]]
        g_sprout = [np.zeros(len(t_idx), dtype=bool)]

        # dormant side buds
        if len(B):
            age = year - B.birth
            expired = age > p.bud_longevity
            a = p.acrotony
            t = B.t
            where = (1 - a) + a * t ** 2 if a >= 0 else (1 + a) - a * (1 - t) ** 2
            released = B.boost > 1.0
            self.was_cut |= bool(released.any())
            waited = np.maximum(age - 1, 0)
            if p.apical_control < 0.0:
                # near the foot of the crown buds open wherever they sit on the shoot, and keep for longer
                foot = -p.apical_control * (1.0 - self._crown_height(topo)[B.node])
                where = where + foot * (1.0 - where)
                waited = waited * (1.0 - foot)
                expired = age > p.bud_longevity * (1.0 + 2.0 * foot)
            chance = np.where(released | B.sprout, 1.0, p.budbreak * where * 0.5 ** waited)
            if p.shade_avoidance > 0.0:
                chance = np.where(released | B.sprout, chance, chance * (1.0 - 0.6 * p.shade_avoidance * self._leader_shade(Q)))
            v_bud = np.where(released, np.minimum(p.vigor * Q[B.node] * B.boost, B.boost), np.minimum(bud_v, 1.0))
            # a new branch inherits part of its parent's growth rate and adds its own
            b_gene = np.clip(N.gene[B.node] ** 0.7 * np.exp(rng.normal(-0.5 * p.irregularity ** 2, p.irregularity, len(B))), 0.35, 1.45)
            b_len = p.shoot_length * v_bud * limits[B.node] * np.where(released, 1.0, (0.5 + 0.5 * where) * b_gene)
            if B.sprout.any():
                # a sprout grows like a first branch of the trunk, wherever it sits
                b_len = np.where(B.sprout, p.shoot_length * np.minimum(p.vigor * Q[B.node] * self._side_vigor(), 1.0) * B.boost
                                 * limits[B.node], b_len)
            opens = (age >= 1) & ~expired & ((Q[B.node] >= p.break_threshold) | released | B.sprout) & (b_len >= min_len)
            opens &= rng.random(len(B)) < chance
            if renewal > 0.0:
                # A shoot shorter than the smallest step cannot be drawn. A tip saves its growth up from year to year until it
                # makes a step; a side bud makes the same step at once, but only in as many years as its growth would fill.
                short = (age >= 1) & ~expired & (Q[B.node] >= p.break_threshold) & ~released & ~B.sprout & (b_len < min_len)
                short &= self._renewal_rng.random(len(B)) < renewal * chance * b_len / min_len
                b_len = np.where(short, min_len, b_len)
                opens |= short
            b_idx = np.nonzero(opens)[0]
            if len(b_idx):
                d = B.dir[b_idx]
                g_node.append(B.node[b_idx])
                g_dir.append(d)
                flat = np.cross(UP, d)
                bad = np.linalg.norm(flat, axis=1) < 1e-3
                flat[bad] = _any_perpendicular(d[bad])
                g_ref.append(_unit(flat))
                phi0 = rng.uniform(0, 2 * np.pi, len(b_idx)) if p.phyllotaxis in ("spiral", "whorled") else np.zeros(len(b_idx))
                g_phi.append(phi0)
                g_len.append(b_len[b_idx])
                g_new.append(np.ones(len(b_idx), dtype=bool))
                rel, spr = released[b_idx], B.sprout[b_idx]
                g_order.append(np.where(rel, 0, np.where(spr, 1, order[B.node[b_idx]] + 1)))
                g_rebase.append(np.where(rel, topo.order[B.node[b_idx]] + 1,
                                         np.where(spr, topo.order[B.node[b_idx]], N.rebase[B.node[b_idx]])))
                g_gene.append(np.where(rel, 1.0, b_gene[b_idx]))
                g_extent.append(old_age.spread(self._extent_rng, N.extent[B.node[b_idx]], g_order[-1]))
                g_stretch.append(np.ones(len(b_idx)))
                g_sprout.append(spr)
            B.compact(~(opens | expired))
        if self.old > 0.0:
            B.add(len(forks[0]), node=forks[0], dir=forks[1], birth=year - 1)

        cat = np.concatenate
        return {"node": cat(g_node), "dir": cat(g_dir), "ref": cat(g_ref), "phi": cat(g_phi),
                "length": cat(g_len), "new": cat(g_new), "order": cat(g_order),
                "rebase": cat(g_rebase), "gene": cat(g_gene), "extent": cat(g_extent), "stretch": cat(g_stretch), "sprout": cat(g_sprout)}

    # ------------------------------------------------------------------ shoots
    def _grow_shoots(self, year: int, g: dict, light: LightField) -> None:
        p, N, B, rng, env = self.p, self.nodes, self.buds, self.rng, self.env
        m = len(g["node"])
        if m == 0:
            return
        n_seg = np.maximum(1, np.rint(g["length"] / (p.node_spacing * g["stretch"]))).astype(np.int64)
        seg = g["length"] / n_seg
        cur = g["node"].copy()
        start = g["node"].copy()
        heading = g["dir"].copy()
        ref = _unit(_perp(g["ref"], heading))
        phi = g["phi"].copy()
        order = g["order"]
        grew = np.zeros(m, dtype=bool)
        blocked = np.zeros(m, dtype=bool)
        is_trunk = order == 0
        k_up = np.where(is_trunk, p.leader_upward, p.upward - np.where(order >= p.weeping_order, p.weeping, 0.0))
        theta0 = np.radians(p.branch_angle)
        theta_sd = np.radians(p.branch_angle_variation)
        # A hanging shoot stops a little above the ground (or at the browse line) and waits there,
        # as the curtains of a willow do. Left to grow on, it would creep along the ground and pile up.
        hangs = (k_up < 0.0) & (p.weeping > 0.0)
        hang_floor = max(p.ground_clearance, 0.25) + 0.05
        halted = np.zeros(m, dtype=bool)
        spread = np.zeros(m)    # how far each shoot, at its present node, sets its buds out sideways
        # a sprout starts under the bark, so its first internode has to clear the wood
        bark = np.where(g["sprout"], N.radius[start], 0.0)

        for k in range(int(n_seg.max())):
            act = np.nonzero((n_seg > k) & ~blocked & ~halted)[0]
            if len(act) == 0:
                break
            h = heading[act]
            s = seg[act][:, None]
            here = N.pos[cur[act]]
            q, ldir = light.sample(here)
            rise, turn, level_out = k_up[act], p.phototropism, p.horizontal
            if p.shade_plagiotropy > 0.0:
                # Shaded side branches give up rising and spread sideways instead, as in the shade
                # crowns that Horn describes (1971, The Adaptive Geometry of Trees).
                give = np.where(is_trunk[act] | (rise < 0.0), 0.0, p.shade_plagiotropy * _shade(q))
                rise, turn = rise * (1.0 - give), (turn * (1.0 - give))[:, None]
                level_out = (level_out + 3.0 * give)[:, None]
                spread[act] = give
            delta = rise[:, None] * s * _perp(np.broadcast_to(UP, h.shape), h)
            lnorm = np.linalg.norm(ldir, axis=1, keepdims=True)
            delta += turn * s * (1.0 - q)[:, None] * _perp(ldir / np.maximum(lnorm, 1e-9), h)
            if p.horizontal > 0.0 or p.shade_plagiotropy > 0.0:
                flat = h * np.array([1.0, 1.0, 0.0])
                fn = np.linalg.norm(flat, axis=1, keepdims=True)
                level = np.where(fn > 1e-6, flat / np.maximum(fn, 1e-9), h)
                delta += np.where(is_trunk[act][:, None], 0.0, level_out * s * _perp(level, h))
            if p.crook > 0.0:
                delta += p.crook * np.sqrt(s) * _perp(rng.normal(0.0, 1.0, h.shape), h)
            if env.forces:
                delta += s * _perp(env.force(here), h)
            d = _unit(h + delta)
            if k == 0:
                s = s + bark[act][:, None]
            new_pos = here + d * s
            if hangs.any():
                stop = hangs[act] & (new_pos[:, 2] < env.ground_height(new_pos) + hang_floor) & (d[:, 2] < 0.0)
                if stop.any():
                    halted[act[stop]] = True
                    act, h, d, new_pos, s, here = act[~stop], h[~stop], d[~stop], new_pos[~stop], s[~stop], here[~stop]
                    if len(act) == 0:
                        continue
            low = new_pos[:, 2] < env.ground_height(new_pos) + 0.03
            if low.any():
                d[low, 2] = np.abs(d[low, 2]) * 0.3 + 0.05
                d[low] = _unit(d[low])
                new_pos[low] = here[low] + d[low] * s[low]
            if env.solids:
                hit = env.inside(new_pos)
                if hit.any():
                    blocked[act[hit]] = True
                    act, d, new_pos, s = act[~hit], d[~hit], new_pos[~hit], s[~hit]
                    if len(act) == 0:
                        continue
            r = _unit(_perp(ref[act], d))
            idx = N.add(len(act), pos=new_pos, parent=cur[act], birth=year, heading=d, ref=r,
                        radius=p.tip_radius, light=1.0, rebase=g["rebase"][act], gene=g["gene"][act], extent=g["extent"][act],
                        uid=self._next_uid + np.arange(len(act)), sprout=g["sprout"][act])
            self._next_uid += len(act)
            continuing = ~(g["new"][act] & (cur[act] == start[act]))
            N.main[cur[act][continuing]] = idx[continuing]
            N.tip[cur[act][continuing]] = 0
            t_here = (k + 1) / n_seg[act]
            self._make_buds(year, idx, d, r, phi, act, order[act], t_here, k == n_seg[act] - 1, theta0, theta_sd,
                            spread[act])
            cur[act] = idx
            heading[act] = d
            ref[act] = r
            grew[act] = True

        N.tip[cur[grew]] = np.where(blocked[grew], 2, 1)
        N.phi[cur[grew]] = phi[grew]
        carried = grew & ~g["new"]
        N.tip_starve[cur[carried]] = N.tip_starve[start[carried]]

    def _make_buds(self, year, idx, d, r, phi, act, order, t_here, is_last, theta0, theta_sd, spread) -> None:
        """Place dormant side buds on the new nodes ``idx`` according to the phyllotaxis."""
        p, B, rng = self.p, self.buds, self.rng
        side = np.cross(d, r)
        kind = p.phyllotaxis
        if kind == "spiral":
            phi[act] += GOLDEN_ANGLE
            sets = [(np.arange(len(idx)), phi[act])]
        elif kind == "distichous":
            phi[act] += np.pi
            sets = [(np.arange(len(idx)), phi[act])]
        elif kind == "opposite":
            phi[act] += np.pi / 2
            sets = [(np.arange(len(idx)), phi[act]), (np.arange(len(idx)), phi[act] + np.pi)]
        else:  # whorled
            sets = []
            phi[act] += GOLDEN_ANGLE
            last = np.nonzero(is_last)[0]
            counts = np.where(order[last] == 0, p.whorl_count, p.whorl_count_lateral)
            for j in range(int(counts.max()) if len(last) else 0):
                sel = last[counts > j]
                base = phi[act][sel]
                # on side branches start the ring level, so that two buds sit left and right
                base = np.where(order[sel] > 0, 0.0, base)
                sets.append((sel, base + 2 * np.pi * j / counts[counts > j]))
            if p.interwhorl > 0.0:
                between = np.nonzero(~is_last & (rng.random(len(idx)) < p.interwhorl))[0]
                sets.append((between, phi[act][between]))
        for sel, angle in sets:
            if len(sel) == 0:
                continue
            theta = theta0 + rng.normal(0.0, theta_sd, len(sel)) if theta_sd > 0 else np.full(len(sel), theta0)
            theta = np.clip(theta, 0.1, 2.6)
            dd, rr, ss = d[sel], r[sel], side[sel]
            bud_dir = (np.cos(theta)[:, None] * dd
                       + np.sin(theta)[:, None] * (np.cos(angle)[:, None] * rr + np.sin(angle)[:, None] * ss))
            if p.lateral_planar > 0.0:
                lateral = (order[sel] > 0)[:, None]
                upish = _perp(np.broadcast_to(UP, dd.shape), dd)
                un = np.linalg.norm(upish, axis=1, keepdims=True)
                upish = upish / np.maximum(un, 1e-9)
                flat = bud_dir - p.lateral_planar * (bud_dir * upish).sum(axis=1, keepdims=True) * upish
                bud_dir = np.where(lateral & (un > 1e-3), flat, bud_dir)
            if spread.any():
                # the internodes twist until every bud points out to one side or the other
                out = np.cross(UP, dd)
                wide = np.linalg.norm(out, axis=1, keepdims=True)
                out = out / np.maximum(wide, 1e-9) * np.where((bud_dir * out).sum(axis=1) < 0.0, -1.0, 1.0)[:, None]
                level = np.cos(theta)[:, None] * dd + np.sin(theta)[:, None] * out
                share = spread[sel][:, None]
                bud_dir = np.where(wide > 1e-3, (1.0 - share) * bud_dir + share * level, bud_dir)
            B.add(len(sel), node=idx[sel], dir=_unit(bud_dir), birth=year, t=t_here[sel])

    # --------------------------------------------------------------- thickness
    def _thicken(self, topo: Topology) -> None:
        p, N = self.p, self.nodes
        a_tip = p.tip_radius ** p.pipe_exponent
        seg = self._segment_lengths()
        ends = topo.child_count == 0
        area = topo.subtree_sum(ends * a_tip + p.taper * a_tip * seg)
        kept = N.radius ** p.pipe_exponent + p.girth_gain * area * (N.radius > p.tip_radius * 1.001)
        grown = np.maximum(kept, area) ** (1.0 / p.pipe_exponent)
        if self.old > 0.0:
            grown = old_age.rings(self, grown)
        N.radius = grown

    # ----------------------------------------------------------------- bending
    def _torque(self, topo: Topology, year: int) -> np.ndarray:
        p, N = self.p, self.nodes
        if native.core and topo.first is not None:
            return native.core.torque(N.parent, topo.first, topo.children, N.pos, N.radius, self._leafy(year), N.tip,
                                      p.wood_density * np.pi, p.leaf_load, p.node_spacing)
        par = np.where(N.parent >= 0, N.parent, 0)
        s = N.pos - N.pos[par]
        s[N.parent < 0] = 0.0
        length = np.linalg.norm(s, axis=1)
        mass = p.wood_density * np.pi * N.radius ** 2 * length
        mass += self._leafy(year) * p.leaf_load * np.maximum(length, np.where(N.tip == 1, p.node_spacing, 0.0))
        m_sub = topo.subtree_sum(mass)
        mp_sub = topo.subtree_sum(mass[:, None] * (N.pos - 0.5 * s))
        lever = mp_sub - m_sub[:, None] * N.pos[par]
        return np.cross(lever, np.array([0.0, 0.0, -9.81]))

    def _bend(self, year: int, topo: Topology, before: np.ndarray) -> None:
        """Settle the branches under their load. ``before`` is every node's radius at the start of the year."""
        p, N = self.p, self.nodes
        if (p.sag <= 0.0 and p.reaction_wood <= 0.0) or len(N) < 2:
            return
        parent = N.parent
        par = np.where(parent >= 0, parent, 0)
        if native.core and p.sag > 0.0:
            inertia, leader = np.pi * N.radius ** 4 / 4.0, self._rank_order(topo) == 0
        for _ in range(2 if p.sag > 0.0 else 0):
            torque = self._torque(topo, year)
            if native.core:
                self._turn(native.core.settle(parent, N.pos, torque, N.tset, inertia, leader, 0.6 * p.sag, p.stiffness * 1e9, p.trunk_sag))
                continue
            s = N.pos - N.pos[par]
            s[parent < 0] = 0.0
            length = np.linalg.norm(s, axis=1)
            inertia = np.pi * N.radius ** 4 / 4.0
            omega = 0.6 * p.sag * (torque - N.tset) * (length / (p.stiffness * 1e9 * inertia))[:, None]
            omega *= np.where(self._rank_order(topo) == 0, p.trunk_sag, 1.0)[:, None]
            mag = np.linalg.norm(omega, axis=1, keepdims=True)
            # a leader holds itself up: it may lean a little each year but never flops over
            limit = np.where(self._rank_order(topo) == 0, 0.35 * p.trunk_sag, 0.35)[:, None]
            omega *= np.minimum(1.0, limit / np.maximum(mag, 1e-12))
            self._turn(omega)
            N.tset = N.tset + (torque - N.tset) * 0.6
        if p.reaction_wood > 0.0:
            self._turn(self._lift(topo, before))
        floor = self.env.ground_height(N.pos) + 0.02
        low = (N.pos[:, 2] < floor) & (parent >= 0)
        N.pos[low, 2] = floor[low]
        N.tset = self._torque(topo, year)

    def _lift(self, topo: Topology, before: np.ndarray) -> np.ndarray:
        """Rotation of every segment by the reaction wood it laid down this year.

        New wood that shrinks or swells along one side curves a branch by an amount that grows
        with the strain and with this year's girth growth, and falls with the square of the radius
        (Almeras and Fournier 2009, Journal of Theoretical Biology 256). At the base of a branch
        that pull is used up in holding the load, so what is left over lifts the outer part, which
        carries little. It fades as a segment nears the angle its species rests at (Digby and Firn
        1995, Plant, Cell and Environment 18), taken as somewhat steeper than its buds set out.
        """
        p, N = self.p, self.nodes
        par = np.where(N.parent >= 0, N.parent, 0)
        s = N.pos - N.pos[par]
        along = _unit(s)
        order = self._rank_order(topo)
        curving = (order > 0) & (N.parent >= 0) & ((p.weeping <= 0.0) | (order < p.weeping_order))
        rest = np.radians(np.clip(90.0 - p.branch_angle + 30.0, 20.0, 80.0))
        content = np.clip((rest - np.arcsin(np.clip(along[:, 2], -1.0, 1.0))) / np.radians(40.0), 0.0, 1.0)
        spare = 1.0 - np.minimum(N.radius / N.radius[topo.head], 1.0) ** p.pipe_exponent
        curvature = 4.0 * REACTION_STRAIN * np.maximum(N.radius - before, 0.0) / N.radius ** 2
        angle = np.minimum(p.reaction_wood * curvature * np.linalg.norm(s, axis=1), 0.25) * content * spare * curving
        return angle[:, None] * np.cross(along, UP)

    def _turn(self, omega: np.ndarray) -> None:
        """Rotate every segment by ``omega`` (axis times angle), carrying along all that grows from it."""
        N, B, parent = self.nodes, self.buds, self.nodes.parent
        omega[parent < 0] = 0.0
        total = path_sum(parent, omega)
        if native.core:
            s = native.core.segments(parent, N.pos)[0]
            angle = native.core.lengths(total)
            turn = (total, angle, np.cos(angle), np.sin(angle))
            native.core.rotate(s, *turn)
            N.pos = N.pos[0] + path_sum(parent, s)
            native.core.rotate(N.heading, *turn, unit_length=True)
            native.core.rotate(N.ref, *turn, unit_length=True)
            if len(B):
                native.core.rotate(B.dir, *turn, at=B.node, unit_length=True)
            return
        par = np.where(parent >= 0, parent, 0)
        s = N.pos - N.pos[par]
        s[parent < 0] = 0.0
        N.pos = N.pos[0] + path_sum(parent, _rotate(s, total))
        N.heading = _unit(_rotate(N.heading, total))
        N.ref = _unit(_rotate(N.ref, total))
        if len(B):
            B.dir = _unit(_rotate(B.dir, total[B.node]))

    # ------------------------------------------------------ neighbors in the wind
    def _swing(self) -> float:
        """How close another tree's twigs may come before the two knock together in the wind, in meters."""
        if self.p.crown_shyness <= 0.0:
            return 0.0
        low, high = SWINGS
        height = float(self.nodes.pos[:, 2].max() - self.origin[2])
        return self.p.shyness_gap * min(max((height - low) / (high - low), 0.0), 1.0)

    def _outer(self, year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The nodes that count when crowns meet: which they are, which of them bear leaves that others run into, and
        which have something to lose, a living tip, a bud or the soft shoot of this ``year``."""
        N, B = self.nodes, self.buds
        leafy = self._leafy(year)
        tender = (N.tip == 1) | (N.birth == year)
        tender[B.node] = True
        tender[0] = False
        at = np.nonzero(leafy | tender)[0]
        return at, leafy[at], tender[at]

    def _lose_to_wind(self, year: int, touched: np.ndarray) -> None:
        """Take from the nodes ``touched`` what the knocking of a neighbor's twigs breaks off this ``year``.

        A shoot of this year is still soft and ends where it was hit. An older twig loses its tip and its buds; when
        nothing alive is left on it, it dries up and falls the year after. The buds behind carry the branch on.
        """
        N, B = self.nodes, self.buds
        hit = touched[self._wind_rng.random(len(touched)) < self.p.crown_shyness]
        if len(hit) == 0:
            return
        struck = np.zeros(len(N), dtype=bool)
        struck[hit] = True
        N.tip[struck & (N.tip == 1)] = 2
        B.compact(~struck[B.node])
        broken = struck & (N.birth == year)
        if broken.any():
            gone = Topology(N.parent, N.main).descendants_of(broken)
            stubs = ~gone & (N.main >= 0) & gone[np.maximum(N.main, 0)]
            N.tip[stubs] = 2
            self._remove(gone)
            self._dominance(Topology(N.parent, N.main))
        self.log[-1].update(nodes=len(N), tips=int((N.tip == 1).sum()), height=float(N.pos[:, 2].max() - self.origin[2]))

    # --------------------------------------------------------------- dominance
    def _dominance(self, topo: Topology) -> None:
        p, N = self.p, self.nodes
        n = len(N)
        live = topo.subtree_sum((N.tip == 1).astype(np.float64))
        score = N.radius ** p.pipe_exponent * np.where(live > 0.5, 1.0, 0.01)
        # an established leader keeps its place more firmly in trees with strong apical control
        hold = 1.3 / max(self._side_vigor(), 0.2) ** 2
        score = np.where(topo.is_main, score * hold, score)
        # Low on the trunk a living leader is never replaced: a side branch that took over there
        # would leave a crank in the bole for life, and the old leader would be cleared away as a
        # low branch.
        low = (N.pos[:, 2] - self.origin[2]) < max(p.clear_trunk, 1.0) + 1.5
        score = np.where(topo.is_main & (self._rank_order(topo) == 0) & low & (live > 0.5), score * 1e6, score)
        # a branch that hangs down never becomes the leader, however heavy it gets
        score = np.where(N.heading[:, 2] < -0.15, score * 0.02, score)
        main = topo.choose_main(score, np.ones(n, dtype=bool))
        N.main = main

    # ------------------------------------------------------------------ output
    def skeleton(self) -> "Skeleton":
        N = self.nodes
        topo = Topology(N.parent, N.main)
        return Skeleton(
            pos=N.pos.copy(), parent=N.parent.copy(), main=N.main.copy(), radius=N.radius.copy(),
            birth=N.birth.copy(), tip=N.tip.copy(), light=N.light.copy(), vigor=N.vigor.copy(),
            heading=N.heading.copy(), order=topo.order, head=topo.head, index=topo.index,
            is_main=topo.is_main, depth=topo.depth, child_count=topo.child_count,
            age=self.age, year=self.planted + self.age, origin=self.origin.copy(), name=self.name,
            leaf_years=self.p.leaf_years, uid=N.uid.copy(),
        )


@dataclass
class Skeleton:
    """A frozen copy of a tree's structure, ready for meshing and foliage."""

    pos: np.ndarray
    parent: np.ndarray
    main: np.ndarray
    radius: np.ndarray
    birth: np.ndarray
    tip: np.ndarray
    light: np.ndarray
    vigor: np.ndarray
    heading: np.ndarray
    order: np.ndarray
    head: np.ndarray
    index: np.ndarray
    is_main: np.ndarray
    depth: np.ndarray
    child_count: np.ndarray
    age: int
    year: int
    origin: np.ndarray
    name: str = "tree"
    leaf_years: int = 1
    uid: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.pos)

    def part(self, stays: np.ndarray) -> "Skeleton":
        """The same tree with only the nodes for which ``stays`` is true. If a node goes, all that grows from it has to go as
        well (``Topology.descendants_of``)."""
        n = len(self)
        place = np.append(np.where(stays, np.cumsum(stays) - 1, -1), -1)          # the last one is for "none", which is -1
        own = {k: v[stays] if isinstance(v, np.ndarray) and len(v) == n and k != "origin" else v for k, v in vars(self).items()}
        own["parent"], own["main"] = place[own["parent"]], place[own["main"]]
        topo = Topology(own["parent"], own["main"])
        return Skeleton(**{**own, **{k: getattr(topo, k) for k in ("order", "head", "index", "is_main", "depth", "child_count")}})

    def metrics(self) -> dict:
        """Size figures a forester would quote."""
        rel = self.pos - self.origin
        height = float(rel[:, 2].max())
        r_xy = np.linalg.norm(rel[:, :2], axis=1)
        tips = self.child_count == 0
        crown = rel[tips]
        spread = float(np.percentile(np.linalg.norm(crown[:, :2], axis=1), 98) * 2) if len(crown) else 0.0
        trunk = np.nonzero(self.order == 0)[0]
        trunk = trunk[np.argsort(self.index[trunk])]
        trunk_h = rel[trunk, 2]
        above = np.nonzero(trunk_h >= 1.3)[0]
        dbh = float(self.radius[trunk[above[0]]] * 2) if len(above) else float(self.radius[0] * 2)
        heads = (self.order == 1) & ~self.is_main
        first_branch = float(rel[self.parent[heads], 2].min()) if heads.any() else height
        return {
            "age_years": int(self.age),
            "height_m": round(height, 2),
            "crown_width_m": round(spread, 2),
            "trunk_diameter_cm": round(dbh * 100, 1),
            "base_diameter_cm": round(float(self.radius[0]) * 200, 1),
            "first_branch_height_m": round(first_branch, 2),
            "nodes": int(len(self.pos)),
            "branch_tips": int((self.tip == 1).sum()),
            "max_order": int(self.order.max()),
            "max_radius_from_trunk_m": round(float(r_xy.max()), 2),
        }


class Stand:
    """Trees that grow together and shade each other."""

    def __init__(self, trees: list[Tree], env: Environment | None = None, light_cell: float | None = None,
                 sun_bias=None, direct_fraction: float = 0.0):
        self.trees = trees
        self.env = env or Environment()
        for t in trees:
            t.env = self.env
        cell = light_cell or min(t.p.light_cell for t in trees)
        self.light = LightField(cell=cell, sun_bias=sun_bias, direct_fraction=direct_fraction)
        self.year = 0

    def grow(self, years: int, on_year=None) -> None:
        """Simulate ``years`` more years. ``on_year(stand, year)`` is called after each."""
        blockers = self.env.density if self.env.shades else None
        for _ in range(years):
            for hook in self.env.hooks:
                hook(self)
            pts, area = [], []
            for t in self.trees:
                if self.year >= t.planted:
                    t.begin_year()
                    a, b = t.leaf_points(self.year)
                    pts.append(a)
                    area.append(b)
            if pts:
                self.light.build(np.concatenate(pts), np.concatenate(area), blockers=blockers,
                                 extents=self.env.extents)
            for t in self.trees:
                t.step(self.year, self.light)
            self._keep_apart()
            self.year += 1
            if on_year is not None:
                on_year(self, self.year)

    def _keep_apart(self) -> None:
        """Crown shyness: what the trees lose where their twigs knock together in the wind.

        In many stands the crowns of neighbors do not touch, and channels of sky run between them. The best supported
        cause is wear: crowns that sway into each other break twigs and lose buds along the line where they meet.
        Gaps between black mangroves were wider where the trees swung further (Putz, Parker and Archibald 1984,
        American Midland Naturalist 112). Lodgepole pines 15 m tall hit their neighbors about once a second in a
        moderate wind (Rudnicki, Silins, Lieffers and Josi 2001, Trees 15), and groups of them that were tethered so
        that they could not made a fuller canopy (Meng and others 2006, Journal of Ecology 94). In an old mixed wood
        more than half the side branches of beech, hornbeam and linden had been broken by wear within six years (Hajek,
        Seidel and Leuschner 2015, Forest Ecology and Management 348). Eucalyptus is the classic case (Jacobs 1955,
        Growth Habits of the Eucalypts).

        So at the end of a year's growth every tip, bud and soft new shoot that stands within reach of another tree's
        leafy twigs is lost with the chance ``crown_shyness``. The reach is ``shyness_gap``, and less for a short tree:
        pine stands under 10 m show little shyness and those over 15 m a good deal (Rudnicki, Lieffers and Silins, Tree
        height and bole slenderness control crown shyness in lodgepole pine, University of Alberta). The buds behind
        grow toward the neighbor again and are met again, so the gap is kept up year after year and not cut once. The
        other cause that is discussed, shoots that stop in the shade of a neighbor's leaves, needs no rule of its own:
        the trees of a stand already grow in one light field.

        Left out: a slender tree swings further than a stout one of the same height, the lower crown swings less than
        the top, and a windy site wears more than a sheltered one. ``shyness_gap`` has to stand for all of that.
        """
        trees = [t for t in self.trees if self.year >= t.planted]
        swing = [t._swing() for t in trees]
        if len(trees) < 2 or max(swing) <= 0.0:
            return
        outer = [t._outer(self.year) for t in trees]
        size = [len(at) for at, _, _ in outer]
        near = within_reach(np.concatenate([t.nodes.pos[at] for t, (at, _, _) in zip(trees, outer)]) / BOB,
                            np.repeat(np.arange(len(trees)), size),
                            np.repeat(swing, size) * np.concatenate([tender for _, _, tender in outer]),
                            np.concatenate([leafy for _, leafy, _ in outer]))
        for t, (at, _, _), mine in zip(trees, outer, np.split(near, np.cumsum(size)[:-1])):
            t._lose_to_wind(self.year, at[mine])


def grow_tree(params: TreeParams, age: int, seed: int = 0, env: Environment | None = None,
              events: list | None = None, snapshots=None) -> Tree | tuple:
    """Grow a single tree in the open for ``age`` years.

    With ``snapshots`` (a list of ages) the function also returns a dict of skeletons taken at
    those ages, which gives the same tree at several stages of its life.
    """
    tree = Tree(params, seed=seed, env=env)
    tree.events = list(events or [])
    stand = Stand([tree], env=env)
    if snapshots is None:
        stand.grow(age)
        return tree
    shots = {}

    def keep(st, year):
        if year in snapshots:
            shots[year] = tree.skeleton()

    stand.grow(age, on_year=keep)
    return tree, shots
