"""Growth of a climber over its support, year after year. NumPy only.

A climber is a set of nodes, a few centimeters apart, joined by parent links. Nothing is ever moved or taken away:
each node has the time at which the shoot reached it, and what the plant looks like at any moment follows from those times
(moment.py). A plant of ten years is therefore exactly the first ten years of a plant of twenty.

Time is counted in seasons of growth: 6.4 is four tenths of the way through the seventh. In each season

1. shoots go on from their tips, and side shoots start from older stems where there is room;
2. a shoot that holds on moves over the surface a step at a time. It heads upward, keeps on as it was going, turns to the
   light and turns aside from places where something already grows, so that a cover closes without being told to;
3. a twiner circles the stem it is on. How thick a stem it can circle is limited, because the tip has to reach round it:
   on a wall or a thick trunk it finds nothing to pull against, leans, and falls over under its own weight;
4. a shoot whose support ends, or that let go, grows on in the air and bends down as it gets longer. If a
   clinging one touches the surface again it takes hold;
5. an old ivy grows stiff flowering shoots out into the light, which hold on to nothing;
6. every leaf is set out on its stalk where the fewest leaves are before it, which is how the leaves of a climber come to lie
   side by side like tiles (leaves.py).

That climbers differ in this way by how they attach is old knowledge: C. Darwin, "On the movements and habits of climbing plants",
1865; F. E. Putz and H. A. Mooney (editors), "The Biology of Vines", 1991. That ivy's change from lobed to plain leaves depends on the distance
from its roots as well as on age and light: W. P. Hackett, "Juvenility, maturation, and rejuvenation in woody plants", 1985.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..trees.store import Store
from ..trees.topology import unit_hash
from .axes import Shoots
from .crowd import SHARE, AROUND, Crowd
from .params import ClimberParams
from .support import UP, Support, unit

CLING, TWINE, FREE, BUSH = range(4)
#: shoots that hold on to nothing
AIR = (FREE, BUSH)
#: rounds of growth in a season; side shoots of one round can branch in the next
ROUNDS = 2
#: share of a season after which no shoot gets longer, which leaves its last leaves time to open
GROWN = 0.86
#: longest step between nodes, in meters
STEP = 0.034
#: directions tried at every step, in radians from straight on
FAN = np.radians([-70.0, -32.0, 0.0, 32.0, 70.0])

NODES = {
    "pos": (np.float64, (3,), 0.0),        # on the surface, or in the air
    "normal": (np.float64, (3,), 0.0),     # out of the surface; in the air, a direction square to the shoot
    "heading": (np.float64, (3,), 0.0),
    "parent": (np.int64, (), -1),
    "next": (np.int64, (), -1),            # the node that carries the same shoot on
    "shoot": (np.int64, (), 0),
    "index": (np.int32, (), 0),            # place along the shoot
    "order": (np.int16, (), 0),
    "kind": (np.int8, (), CLING),
    "from_": (np.float64, (), 0.0),        # when the shoot leaves the node before, and when it is here
    "until": (np.float64, (), 0.0),
    "light": (np.float64, (), 1.0),
    "away": (np.float64, (), 0.0),         # distance from the root along the stem
    "leaf": (np.bool_, (), False),
    "side": (np.int8, (), 1),
    "budded": (np.bool_, (), False),
}
SHOOTS = {
    "tip": (np.int64, (), -1),
    "kind": (np.int8, (), CLING),
    "order": (np.int16, (), 0),
    "gene": (np.float64, (), 1.0),
    "alive": (np.bool_, (), True),
    "count": (np.int64, (), 0),            # nodes so far, for the place of its leaves
    "air": (np.float64, (), 0.0),          # meters since it left the support
    "reach": (np.float64, (), 0.0),        # meters it may go in the air
    "sway": (np.float64, (), 0.0),         # the turn it is in the middle of
}


@dataclass
class Light:
    """The light around a support. ``shade`` is a trees' LightField; without one the sky is open."""

    shade: object = None

    def at(self, points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Share of the open sky's light at places on a surface, and the direction it comes from on the whole."""
        if self.shade is None:
            share, way = np.ones(len(points)), np.tile(0.7 * UP, (len(points), 1))
        else:
            share, way = self.shade.sample(points)
        # the support itself hides the part of the sky behind it
        return share * (0.5 + 0.5 * np.clip(normals[:, 2], -1.0, 1.0)), unit(unit(way) + 0.8 * normals)


class Growth:
    """What grew: its nodes as arrays (``plant.pos``, ``plant.until`` ...) and its leaves. ``years`` seasons are worked out, and
    ``length`` is the length of its blades in meters."""

    def __init__(self, climber: "Climber", length: float, species: str = ""):
        from .leaves import set_out

        self.params, self.support, self.seed, self.years = climber.p, climber.support, climber.seed, climber.year
        self.species, self.length = species, float(length)
        self.leaves = set_out(climber, self.length)
        self.last = climber.last_leaf()
        self.nodes = {name: getattr(climber.nodes, name).copy() for name in NODES}
        self.notes = climber.notes

    def __getattr__(self, name):
        nodes = self.__dict__.get("nodes") or {}
        if name in nodes:
            return nodes[name]
        raise AttributeError(name)

    def __len__(self) -> int:
        return len(self.nodes["pos"])


def grow(spec: dict | str, support: Support, light: Light | None = None) -> Growth:
    """Grow a climber on a support. ``spec`` holds ``species``, ``age``, ``seed``, ``plants`` (how many stand together),
    ``bearing`` or ``start`` (where at its foot they come up) and ``params`` that differ from the species' own."""
    from .moment import seasons
    from .species import get

    spec = {"species": spec} if isinstance(spec, str) else dict(spec)
    species = get(spec.get("species", "ivy"))
    params = ClimberParams.from_dict({**species["params"], **(spec.get("params") or {})})
    length = float({**species["foliage"], **(spec.get("foliage") or {})}["leaf_length"])
    where = spec.get("start", spec.get("bearing"))
    climber = Climber(params, support, int(spec.get("seed", 0)), where, int(spec.get("plants", 1)), light)
    climber.notes += params.notes
    climber.grow(seasons(float(spec.get("age", species["age"]))))
    return Growth(climber, length, spec.get("species", "ivy"))


def spur_years(node: np.ndarray, p: ClimberParams, seed: int) -> np.ndarray:
    """For how many years the place of a leaf goes on carrying leaves after the first one, 0 where it does not."""
    goes_on = unit_hash(node, seed + 11) < p.spurs
    return np.where(goes_on, np.clip(-np.log(np.maximum(unit_hash(node, seed + 12), 1e-6)) * p.spur_life, 0.5, 4.0 * p.spur_life), 0.0)


def _turned(v: np.ndarray, axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """``v`` turned about the unit vectors ``axis`` that it is square to."""
    return np.cos(angle)[:, None] * v + np.sin(angle)[:, None] * np.cross(axis, v)


def _flat(v: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return v - (v * normal).sum(axis=1, keepdims=True) * normal


def _any_square(v: np.ndarray) -> np.ndarray:
    return unit(np.cross(np.where(np.abs(v[:, 2:3]) < 0.9, UP, np.array([1.0, 0.0, 0.0])), v))


class Climber:
    """A plant, or several of one kind on the same support, while it grows."""

    def __init__(self, params: ClimberParams, support: Support, seed: int = 0, where=None, plants: int = 1, light: Light | None = None):
        self.p, self.support, self.seed = params, support, int(seed)
        self.light = light or Light()
        self.step = params.internode / max(1, int(np.ceil(params.internode / STEP - 1e-9)))
        self.every = int(round(params.internode / self.step))
        self.nodes, self.shoots = Store(NODES), Store(SHOOTS)
        self.crowd = Crowd(max(params.spacing / 1.5, 0.75 * self.step))
        # what one straight shoot through the middle of a cell adds up to, so that crowding is counted in shoots
        line = SHARE[(AROUND[:, 0] == 0) & (AROUND[:, 1] == 0)].sum() * self.crowd.cell / self.step
        self.one = float(line)
        #: the same for shoots that hold on to nothing, which stand farther apart
        self.aloft = Crowd(max(0.07, 1.2 * params.spacing))
        self.one_aloft = float(line * self.aloft.cell / self.crowd.cell)
        self.year = 0
        self.foot = 0.0
        self.living = self.ends = np.zeros(0)
        self.notes: list[str] = []
        #: the way a shoot sets out in, until its first step, since it is not that of the node it starts from
        self.starts: dict[int, np.ndarray] = {}
        rng = np.random.default_rng([self.seed, 5081])
        self._plant(support.start(where, int(plants), rng), rng)

    # ------------------------------------------------------------------ setting out
    def _plant(self, places: np.ndarray, rng) -> None:
        p, s = self.p, self.support
        k = np.repeat(np.arange(len(places)), p.leaders)
        near = s.near(places[k])
        held = np.isfinite(near.gap)
        foot = np.where(held[:, None], near.foot, places[k])
        normal = np.where(held[:, None], near.normal, unit(rng.normal(size=(len(k), 3)) * [1.0, 1.0, 0.0]))
        self.foot = float(foot[:, 2].min())
        level = s.kind == "land"
        turn = rng.uniform(0.0, 2.0 * np.pi, len(k)) if level else (np.arange(len(k)) % p.leaders - 0.5 * (p.leaders - 1)) * 0.5 + rng.normal(0.0, 0.2, len(k))
        ahead = _flat(np.tile(UP, (len(k), 1)), normal)
        ahead = np.where(np.linalg.norm(ahead, axis=1, keepdims=True) > 0.2, unit(ahead), _any_square(normal))
        heading = _turned(ahead, normal, turn)
        kind = np.full(len(k), CLING if p.hold == "cling" else TWINE, np.int8)
        if p.hold == "twine":
            _, thick = s.axis(foot, near)
            kind[~held | (thick > p.grasp)] = FREE
            heading[kind == FREE] = unit(UP + 0.25 * normal[kind == FREE] + rng.normal(0.0, 0.1, (int((kind == FREE).sum()), 3)))
        light, _ = self.light.at(foot, normal)
        at = self.nodes.add(len(k), pos=foot, normal=normal, heading=heading, kind=kind, light=light, shoot=np.arange(len(k)))
        self.shoots.add(len(k), tip=at, kind=kind, gene=rng.lognormal(0.0, 0.18, len(k)), reach=np.where(kind == FREE, max(p.loose_length, 1.0), 0.0))
        self.crowd.add(foot)

    # ------------------------------------------------------------------------ a year
    def grow(self, years: int) -> None:
        for _ in range(years):
            rng = np.random.default_rng([self.seed, 7727, self.year])
            self._count_again()
            for part in range(ROUNDS):
                self._branch(rng, part)
                if self.p.bush > 0.0 and part == 0:
                    self._flowering_shoots(rng)
                self._lengthen(rng, part)
            self.year += 1

    def _count_again(self) -> None:
        """Old shoots count for less, since their leaves are gone: that is how room for new ones comes back. A shoot with
        no leaf left on it or beyond it is dead, and no longer counts or grows."""
        n = self.nodes
        self.ends = Shoots(n.parent, n.shoot, n.index, n.order).highest(self.last_leaf())
        self.living = self.ends > self.year + 1e-9
        s = self.shoots
        s.alive[~self.living[s.tip]] = False
        old = np.clip((self.year - n.until) / (1.25 * self.p.leaf_life if self.p.evergreen else self.p.spur_life), 0.0, 1.0)
        weight, air = np.where(self.living, 1.0 - 0.5 * old, 0.0), np.isin(n.kind, AIR)
        self.crowd.clear()
        self.crowd.add(n.pos, weight)
        self.aloft.clear()
        self.aloft.add(n.pos[air], weight[air])

    def last_leaf(self) -> np.ndarray:
        """When the last leaf that each node will ever carry is gone; what comes beyond it is not counted."""
        n, p = self.nodes, self.p
        rows = np.arange(len(n))
        own = p.leaf_life if p.evergreen else 1.0
        return n.until + np.where(n.leaf, own + spur_years(rows, p, self.seed) * (n.kind != BUSH), 0.5)

    def _room(self, points: np.ndarray) -> np.ndarray:
        """How much grows at each place already, counted in shoots that pass through it."""
        return self.crowd.at(points) / self.one

    def _space(self, points: np.ndarray) -> np.ndarray:
        """The same for the air away from the support."""
        return self.aloft.at(points) / self.one_aloft

    def _pace(self) -> float:
        """Length of a strong shoot this year: young plants put their strength into roots first."""
        return self.p.shoot_length * float(np.clip((self.year + 0.8) / self.p.settle, 0.12, 1.0)) / ROUNDS

    def _speed(self, at: np.ndarray, order: np.ndarray) -> np.ndarray:
        """What light, height and rank leave of that pace."""
        n, p = self.nodes, self.p
        lit = n.light[at]
        lit = p.shade_tolerance + (1.0 - p.shade_tolerance) * np.clip(lit / 0.5, 0.0, 1.0)
        top = np.clip((p.max_height - (n.pos[at, 2] - self.foot)) / (0.25 * p.max_height), 0.0, 1.0)
        return lit * top * p.side_vigor ** np.minimum(order, 4)

    # ---------------------------------------------------------------------- branching
    def _branch(self, rng, part: int) -> None:
        """Side shoots from older stems, where the place beside them is free."""
        n, p, cell = self.nodes, self.p, self.crowd.cell
        now = self.year + part / ROUNDS * GROWN
        living = np.append(self.living, np.ones(len(n) - len(self.living), bool))
        old = np.nonzero(n.leaf & ~n.budded & living & (n.kind != BUSH) & (n.until < now - 0.3))[0]
        # what hangs branches less, and in ivy hardly at all
        old = old[(n.kind[old] != FREE) | (rng.random(len(old)) < (0.15 if p.hold == "twine" else 0.03))]
        if not len(old):
            return
        side = np.cross(n.normal[old], n.heading[old]) * n.side[old, None]
        turn = np.radians(p.side_angle)
        way = unit(np.cos(turn) * n.heading[old] + np.sin(turn) * side)
        taken = np.maximum(self._room(n.pos[old] + side * 2.2 * cell), self._room(n.pos[old] + (side + 0.8 * n.heading[old]) * 2.4 * cell))
        loose = (rng.random(len(old)) < p.loose) & (n.away[old] > 0.3)
        chance = p.branching / ROUNDS * np.clip(1.1 - 2.0 * taken, 0.0, 1.0) * np.where(n.kind[old] == TWINE, 0.35, 1.0)
        # loose shoots are counted against the ones that hang there already
        out = unit(0.9 * n.normal[old] + 0.35 * side + 0.25 * n.heading[old])
        hanging = np.maximum(self._space(n.pos[old] + 0.08 * out), self._space(n.pos[old] + 0.2 * out))
        chance = np.where(loose, p.branching / ROUNDS * np.clip(1.0 - 4.0 * hanging, 0.0, 1.0), chance)
        go = np.nonzero(rng.random(len(old)) < chance)[0]
        go = go[self._apart(n.pos[old[go]], 2.0 * p.spacing, rng)]
        if not len(go):
            return
        at, loose = old[go], loose[go]
        n.budded[at] = True
        kind = np.where(loose, FREE, n.kind[at]).astype(np.int8)
        order = n.order[at] + 1
        self.shoots.add(len(at), tip=at, kind=kind, order=order, gene=rng.lognormal(0.0, 0.25, len(at)),
                        reach=np.where(kind == FREE, p.loose_length * rng.uniform(0.35, 1.3, len(at)), 0.0))
        self._first(at, np.where(loose[:, None], out[go], way[go]))

    def _first(self, at: np.ndarray, way: np.ndarray) -> None:
        """Note the way that each of the newest shoots sets out in."""
        first = len(self.shoots) - len(at)
        self.starts.update((first + k, way[k]) for k in range(len(at)))

    def _apart(self, points: np.ndarray, gap: float, rng) -> np.ndarray:
        """Rows picked so that only one starts in a cell ``gap`` wide."""
        if not len(points):
            return np.zeros(0, np.int64)
        shuffled = rng.permutation(len(points))
        cells = np.floor(points[shuffled] / gap).astype(np.int64)
        _, first = np.unique(cells, axis=0, return_index=True)
        return np.sort(shuffled[first])

    def _flowering_shoots(self, rng) -> None:
        """The stiff shoots of an old plant, which leave the support for the light."""
        n, p = self.nodes, self.p
        ripe = self.ripe(np.arange(len(n)), self.year)
        old = np.nonzero((n.kind == CLING) & n.leaf & self.living & (self.year - n.until > 2.0) & (ripe > 0.5))[0]
        if len(old):
            out = unit(n.normal[old] + 0.5 * UP + rng.normal(0.0, 0.3, (len(old), 3)))
            taken = np.maximum(self._space(n.pos[old] + 0.08 * out), self._space(n.pos[old] + 0.2 * out))
            pick = np.nonzero(rng.random(len(old)) < 0.12 * np.clip(1.2 - 2.0 * taken, 0.0, 1.0))[0]
            pick = pick[self._apart(n.pos[old[pick]], 0.10, rng)]
            old, out = old[pick], out[pick]
        # they fork as they get older
        tips = np.nonzero(self.shoots.alive & (self.shoots.kind == BUSH))[0]
        fork = tips[(rng.random(len(tips)) < 0.55) & (self.shoots.air[tips] > 0.05) & (self.shoots.air[tips] < 0.8 * p.bush)]
        base = self.shoots.tip[fork]
        away = unit(n.heading[base] + 0.9 * unit(np.cross(rng.normal(size=(len(base), 3)), n.heading[base]))) if len(base) else np.zeros((0, 3))
        at, way = (np.concatenate([old, base]), np.concatenate([out, away])) if len(old) else (base, away)
        if not len(at):
            return
        air = np.concatenate([np.zeros(len(at) - len(base)), self.shoots.air[fork]])
        reach = np.concatenate([p.bush * rng.uniform(0.35, 1.1, len(at) - len(base)), self.shoots.reach[fork] * rng.uniform(0.8, 1.05, len(fork))])
        self.shoots.add(len(at), tip=at, kind=BUSH, order=n.order[at] + 1, gene=rng.lognormal(0.0, 0.25, len(at)), air=air, reach=reach)
        self._first(at, way)

    def ripe(self, at: np.ndarray, when: float) -> np.ndarray:
        """How far each node has come from the climbing to the flowering state, 0 to 1: with the age of the plant, the light it
        gets, and its distance from the roots, which hold the change back."""
        n, p = self.nodes, self.p
        if p.bush <= 0.0:
            return np.zeros(len(at))
        old = np.clip((when - p.bush_from) / 4.0 + 0.4, 0.0, 1.0)
        lit = np.clip((n.light[at] - 0.12) / 0.22, 0.0, 1.0)
        far = np.clip((n.away[at] - 1.6) / 2.4, 0.0, 1.0)
        return old * lit * far

    # --------------------------------------------------------------------- lengthening
    def _lengthen(self, rng, part: int) -> None:
        n, s, p = self.nodes, self.shoots, self.p
        go = np.nonzero(s.alive)[0]
        kind, tip = s.kind[go], s.tip[go]
        pace = self._pace()
        length = pace * self._speed(tip, s.order[go]) * s.gene[go] * rng.lognormal(0.0, 0.22, len(go))
        if p.bush > 0.0:
            # flowering shoots are short and slow down as they get out
            short = np.minimum(0.45 * pace, 0.13) * s.gene[go] * np.clip(1.4 - s.air[go] / np.maximum(s.reach[go], 1e-6), 0.1, 1.0)
            length = np.where(kind == BUSH, short, length)
        aloft = np.isin(kind, AIR)
        length = np.where(aloft, np.minimum(length, np.maximum(s.reach[go] - s.air[go], 0.0)), length)
        steps = np.floor(length / self.step + rng.random(len(go))).astype(np.int64)
        s.alive[go[aloft & (s.reach[go] - s.air[go] < self.step)]] = False
        go, steps = go[steps > 0], steps[steps > 0]
        if not len(go):
            return
        tip = s.tip[go]
        heading, normal, pos = n.heading[tip].copy(), n.normal[tip].copy(), n.pos[tip].copy()
        fresh = np.zeros(len(go), bool)
        for k, one in enumerate(go):
            way = self.starts.pop(int(one), None)
            if way is not None:
                heading[k], fresh[k] = way, True
        kind = s.kind[go].copy()
        aside = fresh & np.isin(kind, AIR)
        square = _flat(normal, heading)
        normal[aside] = np.where(np.linalg.norm(square[aside], axis=1, keepdims=True) > 0.05, unit(square[aside]), _any_square(heading[aside]))
        begin, span = self.year + part / ROUNDS * GROWN, GROWN / ROUNDS
        sway = s.sway[go].copy()
        going = np.arange(len(go))
        for j in range(int(steps.max())):
            going = going[steps[going] > j]
            if not len(going):
                break
            g = going
            sway[g] = 0.86 * sway[g] + p.wander * 0.055 * rng.normal(size=len(g)) * np.sqrt(self.step / 0.025)
            place = Steps(pos[g], normal[g], heading[g], kind[g], s.air[go[g]], sway[g])
            held = np.isin(place.kind, (CLING, TWINE))
            ok = np.ones(len(g), bool)
            if held.any():
                self._over_surface(place, held, ok, rng)
            free = ~np.isin(place.kind, (CLING, TWINE))
            if free.any():
                self._through_air(place, free, ok, rng)
            stop, g = g[~ok], g[ok]
            s.alive[go[stop[kind[stop] != TWINE]]] = False
            steps[stop] = 0
            going = going[ok]
            if not len(g):
                continue
            new, was = place.pick(ok), tip[g]
            light, _ = self.light.at(new.pos, np.where(np.isin(new.kind, (CLING, TWINE))[:, None], new.normal, UP))
            count = s.count[go[g]] + 1
            t0, t1 = begin + span * j / steps[g], begin + span * (j + 1) / steps[g]
            leaf = count % self.every == 0
            side = np.where((count // self.every + go[g]) % 2 == 0, 1, -1)
            gone = np.linalg.norm(new.pos - n.pos[was], axis=1)
            carried = s.count[go[g]] > 0
            at = n.add(len(g), pos=new.pos, normal=new.normal, heading=new.heading, parent=was, shoot=go[g], index=count, order=s.order[go[g]],
                       kind=new.kind, from_=t0, until=t1, light=light, away=n.away[was] + gone, leaf=leaf, side=side)
            root = n.parent[was] < 0
            n.next[was[carried | root & (n.next[was] < 0)]] = at[carried | root & (n.next[was] < 0)]
            tip[g], pos[g], normal[g], heading[g], kind[g], sway[g] = at, new.pos, new.normal, new.heading, new.kind, new.sway
            s.tip[go[g]], s.count[go[g]], s.kind[go[g]] = at, count, new.kind
            aloft = np.isin(new.kind, AIR)
            s.air[go[g]] = np.where(aloft, s.air[go[g]] + gone, 0.0)
            left = aloft & (s.reach[go[g]] <= 0.0)              # it has just run out of support
            s.reach[go[g[left]]] = p.loose_length * rng.uniform(0.5, 1.4, int(left.sum()))
            over = aloft & (s.air[go[g]] >= s.reach[go[g]])
            s.alive[go[g[over]]] = False
            steps[g[over]] = 0
            self.crowd.add(new.pos)
            self.aloft.add(new.pos[aloft])
        s.sway[go] = sway

    def _over_surface(self, place: "Steps", held: np.ndarray, ok: np.ndarray, rng) -> None:
        """One step of the shoots that hold on, over whatever surface they are on."""
        p, step, cell = self.p, self.step, self.crowd.cell
        w = np.nonzero(held)[0]
        pos, normal, kind = place.pos[w], place.normal[w], place.kind[w]
        ahead = _flat(place.heading[w], normal)
        lost = np.linalg.norm(ahead, axis=1) < 0.05
        ahead = np.where(lost[:, None], _any_square(normal), unit(ahead))
        up = _flat(np.tile(UP, (len(w), 1)), normal)
        lit, sun = self.light.at(pos, normal)
        want = p.climb * up + 0.35 * (1.0 - np.clip(lit, 0.0, 1.0))[:, None] * _flat(sun, normal)
        twining = kind == TWINE
        if twining.any():
            along, _ = self.support.axis(pos)
            rise = np.radians(p.pitch)
            coil = unit(np.sin(rise) * _flat(along, normal) + np.cos(rise) * np.sign(p.hand or 1.0) * np.cross(along, normal))
            want = np.where(twining[:, None], 5.0 * coil, want)
        tries = []
        for angle in FAN:
            way = _turned(ahead, normal, np.full(len(w), angle) + place.sway[w])
            room = np.minimum(self._room(pos + 2.3 * cell * way), 3.0)
            room = np.where(self.support.shut(pos + 0.06 * way), 4.0, room)
            tries.append((way, 1.4 * np.cos(angle) + (way * want).sum(axis=1) - np.where(twining, 0.15, 1.6) * room, room))
        score = np.stack([t[1] for t in tries], axis=1)
        share = np.exp(3.0 * (score - score.max(axis=1, keepdims=True)))
        share /= share.sum(axis=1, keepdims=True)
        toward = unit(sum(share[:, k, None] * tries[k][0] for k in range(len(tries))))
        full = np.stack([t[2] for t in tries], axis=1).min(axis=1)
        ok[w[(full > 1.1) & ~twining & (rng.random(len(w)) < 0.5)]] = False
        # a stem bends only so sharply
        most = step / np.where(twining, 0.04, 0.09)
        cosine = np.clip((ahead * toward).sum(axis=1), -1.0, 1.0)
        turn = np.arccos(cosine)
        keep = np.minimum(1.0, most / np.maximum(turn, 1e-6))
        ahead = unit(ahead + (toward - ahead) * keep[:, None])
        new = pos + step * ahead
        near = self.support.near(new + 0.004 * normal)
        there = np.isfinite(near.gap)
        foot = np.where(there[:, None], near.foot, new)
        # where one piece of wood runs into another the closest place may lie inside the other one: look again from outside
        again = np.nonzero(there & (near.gap < 0.0))[0]
        if len(again):
            twice = self.support.near(foot[again] + 0.004 * near.normal[again])
            good = np.isfinite(twice.gap)
            foot[again[good]], near.normal[again[good]] = twice.foot[good], twice.normal[good]
        out = np.where(there[:, None], near.normal, normal)
        gone = foot - pos
        far = np.linalg.norm(gone, axis=1)
        heading = np.where((far > 0.2 * step)[:, None], unit(gone), ahead)
        low = foot[:, 2] < self.support.ground(foot) - 0.01
        if self.support.kind != "land":
            ok[w[low]] = False
        ok[w[self.support.shut(foot)]] = False
        ok[w[there & (far < 0.15 * step)]] = False                       # wedged in a corner
        leaves = ~there
        # over the top of a wall or off the end of a branch: a clinging shoot that would have to go down hangs instead
        over = there & ~twining & (heading[:, 2] < -0.75) & (normal[:, 2] > 0.35) & (self.support.kind != "land")
        if twining.any():
            _, thick = self.support.axis(foot, near)
            leaves |= twining & (thick > self.p.grasp)
        off = leaves | over
        place.pos[w] = np.where(off[:, None], new + 0.01 * normal, foot)
        place.normal[w] = np.where(off[:, None], unit(_flat(normal, ahead) + 1e-6), out)
        place.heading[w] = np.where(off[:, None], ahead, heading)
        place.kind[w] = np.where(off, FREE, kind)
        place.done[w] = True

    def _through_air(self, place: "Steps", free: np.ndarray, ok: np.ndarray, rng) -> None:
        """One step of the shoots that hold on to nothing."""
        p, step = self.p, self.step
        w = np.nonzero(free & ~place.done)[0]
        if not len(w):
            return
        pos, heading, normal, air = place.pos[w], place.heading[w], place.normal[w], place.air[w]
        bush = place.kind[w] == BUSH
        _, sun = self.light.at(pos, np.tile(UP * 0.0, (len(w), 1)))
        droop = np.minimum(air / p.stiff, 1.6) / p.stiff
        turn = np.where(bush[:, None], 2.2 * sun, -droop[:, None] * UP + 0.4 * sun)
        aside = np.cross(heading, normal)
        turn = turn + (0.9 * place.sway[w] / max(step, 1e-6))[:, None] * aside * 0.5 + rng.normal(0.0, 0.35 * p.wander, (len(w), 3))
        if bush.any():
            crowd = self._space(pos + 1.6 * self.aloft.cell * heading)
            ok[w[bush & (crowd > 1.6) & (rng.random(len(w)) < 0.4)]] = False
        heading = unit(heading + step * _flat(turn, heading))
        new = pos + step * heading
        near = self.support.near(new)
        touch = np.isfinite(near.gap) & (near.gap < 0.012)
        # it cannot go into the support: it slides along it
        inward = np.minimum((heading * near.normal).sum(axis=1), 0.0)
        slid = heading - inward[:, None] * near.normal
        stuck = touch & (np.linalg.norm(slid, axis=1) < 0.1)
        ok[w[stuck]] = False
        heading = np.where(touch[:, None], unit(slid), heading)
        new = np.where(touch[:, None], near.foot + 0.012 * near.normal, new)
        kind, take = place.kind[w], np.zeros(len(w), bool)
        if p.hold == "cling":
            take = touch & ~bush & (air > 0.12) & (rng.random(len(w)) < 0.25)
            new = np.where(take[:, None], near.foot, new)
            kind = np.where(take, CLING, kind)
        else:
            _, thick = self.support.axis(new, near)
            take = touch & (thick <= p.grasp) & (air > 0.15)
            new = np.where(take[:, None], near.foot, new)
            kind = np.where(take, TWINE, kind)
        ground = self.support.ground(new) + 0.012
        low = (new[:, 2] < ground) & ~take
        new[low, 2] = ground[low]
        heading = np.where(low[:, None], unit(heading * [1.0, 1.0, 0.15] + [1e-6, 0.0, 0.0]), heading)
        across = _flat(normal, heading)
        across = np.where(np.linalg.norm(across, axis=1, keepdims=True) > 0.05, unit(across), _any_square(heading))
        place.pos[w], place.heading[w], place.kind[w] = new, heading, kind
        place.normal[w] = np.where(np.isin(kind, (CLING, TWINE))[:, None], near.normal, across)


class Steps:
    """The shoots of one step: where they are, and once the step is made, where they have come to."""

    def __init__(self, pos, normal, heading, kind, air, sway):
        self.pos, self.normal, self.heading, self.kind, self.air, self.sway = pos.copy(), normal.copy(), heading.copy(), kind.copy(), air, sway
        self.done = np.zeros(len(pos), bool)

    def pick(self, rows: np.ndarray) -> "Steps":
        return Steps(*(getattr(self, k)[rows] for k in ("pos", "normal", "heading", "kind", "air", "sway")))
