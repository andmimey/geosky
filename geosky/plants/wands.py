"""Ocotillo: a sheaf of long, thorny wands from one foot, which no branch ever leaves. Pure NumPy.

For most of the year the wands look dead. Two days after a good rain they are green with small leaves from the foot to the tip, and a few dry weeks later
bare again. In spring each grown wand ends in a red torch of flowers, whether it has leaves or not."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import strips
from .forms import Moment, Place, ramp
from .parts import UP, Eyes, Scatter, Surface, chance, frames, unit
from .tissue import blend, rgb

KINDS = 6
NEAR, MIDDLE = 0.0011, 0.0060
GOLDEN = 2.399963
#: how green the wands are through the year: after the winter rain, bare before summer, and green again with the storms
LEAFY = ((0.06, 0.30), (0.18, 0.85), (0.30, 0.55), (0.40, 0.10), (0.50, 0.05), (0.57, 0.85), (0.70, 1.00), (0.80, 0.45), (0.90, 0.10))


@dataclass
class WandsParams(ParamSet):
    # --------------------------------------------------------------- wands
    wands: int = P(32, 1, 100, "Wands of an old plant.", "wands")
    wand_every: float = P(1.3, 0.05, 20.0, "Years from one new wand to the next.", "wands")
    length: float = P(4.3, 0.2, 10.0, "Length in meters of a grown wand.", "wands")
    length_spread: float = P(0.30, 0.0, 0.8, "How unequal they are.", "wands")
    grown: float = P(22.0, 1.0, 100.0, "Years in which a wand comes to nine tenths of its length.", "wands")
    rise: float = P(72.0, 10.0, 90.0, "Degrees over the horizon at which wands stand, on average.", "wands")
    rise_spread: float = P(19.0, 0.0, 60.0, "How much that differs: those at the rim lean out.", "wands")
    bow: float = P(9.0, -60.0, 90.0, "Degrees by which wands bend out on their way up.", "wands")
    crook: float = P(0.14, 0.0, 1.0, "How much they sway from side to side.", "wands")
    radius: float = P(0.021, 0.002, 0.2, "Radius in meters of a grown wand at its foot.", "wands")
    base: float = P(0.11, 0.0, 1.0, "Radius in meters of the foot of an old plant.", "wands")
    dead: float = P(0.10, 0.0, 1.0, "Share of wands that have died and stand on, gray.", "wands")

    # ------------------------------------------------------- thorns, leaves
    node_spacing: float = P(0.024, 0.005, 0.2, "Meters from one thorn to the next along a wand.", "leaves")
    thorn: float = P(0.019, 0.0, 0.1, "Length of a thorn in meters.", "leaves")
    leaf_length: float = P(0.028, 0.003, 0.2, "Length of a leaf in meters.", "leaves")
    leaf_width: float = P(0.011, 0.001, 0.1, "Width of a leaf in meters.", "leaves")
    leaves: int = P(4, 1, 12, "Leaves in the tuft at a thorn.", "leaves")
    leafy: float | None = P(None, 0.0, 1.0, "How green the wands are: 0 bare, 1 as after a good rain. Leave it empty to follow the season.", "leaves")

    # --------------------------------------------------------------- flowers
    flowers: float = P(0.85, 0.0, 1.0, "Share of the wands that flower.", "flowers")
    torch: float = P(0.20, 0.01, 1.0, "Length of the torch of flowers in meters.", "flowers")
    flower_from: float = P(0.20, 0.0, 1.0, "Time of year at which the first flowers open, 0 to 1.", "flowers")
    flower_until: float = P(0.42, 0.0, 1.0, "Time at which the last ones fall.", "flowers")

    # ---------------------------------------------------------------- color
    color: str = P("#5f7a38", doc="Color of the leaves, as the light they really send back.", group="color")
    color_turning: str = P("#b49a45", doc="Color of leaves before they fall.", group="color")
    color_bark: str = P("#7c7464", doc="Color of the gray bark.", group="color")
    color_groove: str = P("#6a7046", doc="Color of the green bark that shows in the furrows.", group="color")
    color_flower: str = P("#a63f2a", doc="Color of the flowers.", group="color")
    translucency: float = P(0.9, 0.0, 2.0, "Light that passes through a leaf, against that of an ordinary one.", "color")
    gloss: float = P(0.3, 0.0, 1.0, "Shine of a leaf.", "color")


def leafy_at(season: float) -> float:
    x, y = np.array([k[0] for k in LEAFY]), np.array([k[1] for k in LEAFY])
    x, y = np.r_[x[-1] - 1.0, x, x[0] + 1.0], np.r_[y[-1], y, y[0]]
    i = int(np.clip(np.searchsorted(x, season % 1.0, side="right") - 1, 0, len(x) - 2))
    return float(y[i] + (y[i + 1] - y[i]) * ramp(season % 1.0, x[i], x[i + 1]))


def reach_at(p: WandsParams, age: float) -> float:
    """Half the width of a plant, for scatter.py."""
    return max(0.42 * p.length * (1.0 - np.exp(-2.3 * max(age, 0.0) / p.grown)), 0.05)


class Wands:
    """A grown plant."""

    PIECES = 26

    def __init__(self, p: WandsParams, moment: Moment, seed: int, place: Place):
        self.p, self.moment, self.seed, self.place = p, moment, int(seed), place
        lived = max(moment.lived, 0.0)
        i = np.arange(p.wands)
        d = lambda k: chance(i, 1100 + k, seed)
        born = p.wand_every * (i - 0.5 + 0.8 * d(0)) * (i > 0)
        age = np.maximum(lived - born, 0.0)
        size = (1.0 - np.exp(-2.3 * age / (p.grown * (0.8 + 0.4 * d(1))))) * age / (age + 2.0)   # a seedling takes its time
        long = p.length * (1.0 + p.length_spread * (2.0 * d(2) - 1.0)) * size
        # stands still in winter, so a wand is the same on both sides of New Year
        self.ids = i[long > 2e-3]
        pick = lambda v: v[self.ids]
        self.long, self.age, self.size = pick(long), pick(age), pick(size)
        whole = 1.0 - np.exp(-2.3 * lived / p.grown)
        self.foot = (p.base + 0.05) * whole
        share = (self.ids + 0.5) / p.wands
        a = GOLDEN * self.ids + 0.8 * (pick(d(3)) - 0.5) + 6.28 * float(chance(np.array([7]), 1109, seed)[0])
        r = p.base * whole * np.sqrt(share) * (0.5 + 0.7 * pick(d(4)))
        rise = np.radians(np.clip(p.rise + p.rise_spread * (1.0 - 1.9 * np.sqrt(share)) + 0.7 * p.rise_spread * (pick(d(5)) - 0.5), 8.0, 90.0))
        t = (np.arange(self.PIECES) + 0.5) / self.PIECES
        number = self.ids[:, None] * 64 + np.arange(self.PIECES)
        wave = np.stack([np.sin(t[None] * (5.0 + 4.0 * pick(d(6 + k)))[:, None] + 6.28 * pick(d(8 + k))[:, None]) + 0.5 * (chance(number, 1120 + k, seed) - 0.5) for k in range(2)] + [0.0 * number], -1)
        e = rise[:, None] - np.radians(p.bow) * (0.3 + 1.4 * pick(d(10)))[:, None] * t[None] ** 1.4 + np.radians(0.8 * p.bow) * ramp(t, 0.55, 1.0)[None] * pick(d(11))[:, None]
        way = np.stack([np.cos(e) * np.cos(a)[:, None], np.cos(e) * np.sin(a)[:, None], np.sin(e)], -1)
        way = unit(way + p.crook * wave * (0.35 + 0.65 * t[None])[..., None])
        start = np.stack([r * np.cos(a), r * np.sin(a), 0.0 * r], -1)
        if len(start):
            start[:, 2] = place.floor(start[:, 0], start[:, 1]) - 0.03 * whole
        self.line = strips.walk(start, way, self.long)
        t1 = np.linspace(0.0, 1.0, self.PIECES + 1)
        self.radius = p.radius * (0.25 + 0.75 * self.size)[:, None] * (0.75 + 0.5 * pick(d(12)))[:, None] * np.minimum(self.long / (0.3 * p.length), 1.0)[:, None] * np.interp(t1, [0.0, 0.03, 0.5, 0.93, 1.0], [1.5, 1.05, 0.74, 0.34, 0.12])[None]
        self.dead = ramp(p.dead - pick(d(13)), -0.01, 0.01) * ramp(self.age, 0.8 * p.grown, 1.4 * p.grown)
        self.leafy = leafy_at(moment.season) if p.leafy is None else p.leafy

    # ---------------------------------------------------------------------- what a form offers
    def bounds(self) -> np.ndarray:
        if not len(self.ids):
            return np.array([[-0.01, -0.01, 0.0], [0.01, 0.01, 0.01]])
        return np.stack([self.line.min((0, 1)) - 0.01, self.line.max((0, 1)) + 0.01])

    def facts(self) -> dict:
        low, high = self.bounds()
        return {"height_m": round(float(high[2] - self.place.floor(0.0, 0.0)[0]), 3) if len(self.ids) else 0.0, "width_m": round(float(max(high[:2] - low[:2])), 3), "wands": len(self.ids), "leafy": round(self.leafy, 2)}

    def parts(self, eyes: Eyes) -> list:
        if not len(self.ids):
            return []
        p, seed = self.p, self.seed
        middle = self.line[:, self.PIECES // 2]
        grain = float(eyes.grain(self.line[:, ::4].reshape(-1, 3)).min())
        level = int(np.searchsorted((NEAR, MIDDLE), grain))
        out = [self._bark(level, grain)]
        who, share, foot, way, across, number = self._nodes()
        if p.thorn > 0.0 and level < 2:
            out.append(self._thorns(level, who, share, foot, way, across, number))
        out += self._tufts(level, grain, who, share, foot, way, across, number)
        out += self._torches(level, middle)
        return out

    def _bark(self, level: int, grain: float) -> Surface:
        p = self.p
        sides = (22, 10, 5)[level]
        keep = np.arange(0, self.PIECES + 1, (1, 1, 2)[level])
        line, radius = self.line[:, keep], np.maximum(self.radius[:, keep], 0.3 * grain if level == 2 else 0.0)
        made = strips.tubes("wands", "wood", line, radius, sides, None, salt=self.ids)
        n, k = len(line), len(keep)
        # furrows run up the wand, in slow spirals
        a = 2.0 * np.pi * np.arange(sides) / sides
        t = self.line.shape[1] and np.linspace(0.0, 1.0, k)
        turn = 5.0 * a[None, None] + (6.0 * t[None] * self.long[:, None] + 6.28 * chance(self.ids, 1130, self.seed)[:, None])[..., None]
        groove = (0.5 - 0.5 * np.cos(turn)) ** 2
        if level < 2:
            points = made.points.reshape(n, k, sides, 3)
            points += (points - line[:, :, None]) * (-0.20 * groove)[..., None]
        gray = blend(rgb(p.color_bark), 0.8 * rgb(p.color_bark), self.dead)[:, None, None] * (0.8 + 0.4 * chance(self.ids, 1131, self.seed))[:, None, None, None]
        green = (groove if level < 2 else 0.4) * (0.75 - 0.6 * self.dead[:, None, None]) * np.ones((n, k, sides)) * (0.55 + 0.45 * t)[None, :, None]
        made.attributes["gs_color"] = blend(np.broadcast_to(gray, (n, k, sides, 3)), rgb(p.color_groove), green).reshape(-1, 3)
        return made

    def _nodes(self):
        """The thorns: on which wand, how far up, where, and which way they look."""
        p = self.p
        count = np.maximum((self.long / p.node_spacing).astype(np.int64) + 2, 1)
        who = np.repeat(np.arange(len(self.ids)), count)
        k = np.arange(len(who)) - np.repeat(np.cumsum(count) - count, count)
        number = self.ids[who] * 4096 + k
        share = (k + 0.6 + 0.6 * (chance(number, 1140, self.seed) - 0.5)) * p.node_spacing / self.long[who]
        good = share < 0.985
        who, number, share, k = who[good], number[good], share[good], k[good]
        foot, way = strips.at_share(self.line, share, who)
        x = strips.square(np.array([0.31, 0.94, 0.12]), way)
        a = GOLDEN * k + 0.5 * (chance(number, 1141, self.seed) - 0.5)
        across = np.cos(a)[:, None] * x + np.sin(a)[:, None] * np.cross(way, x)
        t = share * self.PIECES
        j = np.minimum(t.astype(np.int64), self.PIECES - 1)
        thick = self.radius[who, j] * (1.0 - t + j) + self.radius[who, j + 1] * (t - j)
        return who, share, foot + across * (0.86 * thick)[:, None], way, across, number

    def _thorns(self, level: int, who, share, foot, way, across, number) -> Surface:
        p = self.p
        fresh = np.minimum((1.0 - share) * self.long[who] / 0.05, 1.0)
        long = p.thorn * (0.6 + 0.7 * chance(number, 1142, self.seed)) * fresh
        d = unit(across + (0.25 - 0.5 * chance(number, 1143, self.seed))[:, None] * way)
        color = blend(rgb("#8f8674"), rgb("#6b5a45"), chance(number, 1144, self.seed))
        return strips.tubes("thorns", "wood", foot[:, None] + d[:, None] * (np.array([0.0, 1.0])[None] * long[:, None])[..., None], np.array([0.0011, 0.00015])[None] * np.ones((len(who), 1)), 4 if level == 0 else 3, {"gs_color": color}, salt=number)

    def _tufts(self, level: int, grain: float, who, share, foot, way, across, number) -> list:
        p = self.p
        # rain wakes some wands before others, and leaves fall from the foot upward
        own = np.clip(self.leafy + 0.5 * (chance(self.ids, 1150, self.seed) - 0.5) * 4.0 * self.leafy * (1.0 - self.leafy), 0.0, 1.0)[who]
        there = ramp(1.15 * own - 0.55 * chance(number, 1151, self.seed) - 0.15 * (1.0 - share), -0.02, 0.45) * (1.0 - self.dead[who]) * np.minimum((1.0 - share) * self.long[who] / 0.04, 1.0)
        turned = ramp(0.6 - own, 0.0, 0.5) * chance(number, 1152, self.seed)
        seen = there > 0.03
        if level == 2:
            part = np.clip(0.010 / grain, 0.12, 1.0)
            seen &= chance(number, 1153, self.seed) < part
        if not seen.any():
            return []
        who, share, foot, way, across, number, there, turned = (v[seen] for v in (who, share, foot, way, across, number, there, turned))
        color = blend(rgb(p.color), rgb(p.color_turning), turned) * (0.78 + 0.44 * chance(number, 1154, self.seed))[:, None]
        if level < 2:
            pick = level * KINDS + np.minimum((chance(number, 1155, self.seed) * KINDS).astype(np.int64), KINDS - 1)
            shapes = [_tuft(p, lev, k) for lev in range(2) for k in range(KINDS)]
            key = repr(("tufts", p.leaves, round(p.leaf_length, 5), round(p.leaf_width, 5)))
            return [Scatter("tufts", key, shapes, foot, frames(across, way), there * (0.75 + 0.5 * chance(number, 1156, self.seed)), pick, {"gs_tint": color})]
        out = unit(across + 0.9 * way)
        long = 1.5 * p.leaf_length * there * part ** -0.5
        half = 0.30 * p.leaves * p.leaf_width * there * part ** -0.5
        side = strips.square(np.cross(way, across) + 0.7 * (chance(number, 1157, self.seed) - 0.5)[:, None] * way, out)
        return [strips.kites("leaves", "tissue", foot, out, side, long, half, 0.5, {"gs_color": 0.95 * color})]

    def _torches(self, level: int, middle) -> list:
        p, season = self.p, self.moment.season
        d = lambda k: chance(self.ids, 1160 + k, self.seed)
        span = p.flower_until - p.flower_from
        start = p.flower_from + 0.35 * span * d(0)
        size = ramp(p.flowers * ramp(self.size, 0.25, 0.5) - d(1), -0.02, 0.02) * ramp(season, start, start + 0.35 * span) * (1.0 - ramp(season, p.flower_until - 0.30 * span * d(2) - 0.05, p.flower_until - 0.30 * span * d(2) + 0.02)) * (1.0 - self.dead)
        seen = np.nonzero(size > 0.03)[0]
        if not len(seen):
            return []
        at, way = self.line[seen, -1], unit(self.line[seen, -1] - self.line[seen, -2])
        long = p.torch * size[seen] * (0.7 + 0.6 * d(3)[seen])
        pick = min(level, 2) * KINDS + np.minimum((d(4)[seen] * KINDS).astype(np.int64), KINDS - 1)
        x = strips.square(np.array([0.3, 0.9, 0.1]), way)
        color = rgb(p.color_flower)[None] * (0.8 + 0.4 * d(5)[seen])[:, None]
        return [Scatter("flowers", "torches", [_torch(lev, k) for lev in range(3) for k in range(KINDS)], at - way * (0.05 * long)[:, None], frames(unit(way + 0.35 * UP), x), long, pick, {"gs_tint": color})]


def _tuft(p: WandsParams, level: int, kind: int) -> Surface:
    """The leaves at one thorn, in meters. The wand runs along x, and z looks away from it."""
    rng = np.random.default_rng([81, kind, p.leaves])
    n = p.leaves
    a = 2.0 * np.pi * (np.arange(n) + rng.uniform(-0.3, 0.3, n)) / n
    way = unit(np.stack([0.75 * np.cos(a) + 0.35, 0.75 * np.sin(a), rng.uniform(0.45, 1.1, n)], -1))
    side = strips.square(np.stack([-np.sin(a), np.cos(a), rng.normal(0.0, 0.4, n)], -1), way)
    long, shade = p.leaf_length * rng.uniform(0.6, 1.15, n), rng.uniform(0.82, 1.2, n)
    if level == 1:
        return strips.kites("tufts", "tissue", np.zeros((n, 3)), way, side, long, 0.52 * p.leaf_width * long / p.leaf_length, 0.6, {"gs_shade": shade})
    t = (np.arange(4) + 0.5) / 4
    line = strips.walk(np.zeros((n, 3)), strips.lean(np.repeat(way[:, None], 4, 1), -UP, rng.uniform(-0.2, 0.7, n)[:, None] * t[None]), long)
    half = 0.5 * p.leaf_width * (long / p.leaf_length)[:, None] * np.array([0.12, 0.55, 0.95, 0.95, 0.20])[None]
    return Surface.join([strips.ribbons("tufts", "tissue", line, side, half, 3, 0.25, {"gs_shade": shade})], f"tuft_{level}_{kind}")


def _torch(level: int, kind: int) -> Surface:
    """A torch of flowers 1 m long, along z: short side branches full of red tubes, whose tips curl back."""
    rng = np.random.default_rng([82, kind])
    n = (130, 46, 12)[level]
    t = np.sort(rng.random(n)) ** 0.9
    a = GOLDEN * np.arange(n) + rng.normal(0.0, 0.3, n)
    wide = 0.20 * np.interp(t, [0.0, 0.25, 0.7, 1.0], [0.55, 1.0, 0.7, 0.15]) * rng.uniform(0.45, 1.0, n)
    foot = np.stack([0.75 * wide * np.cos(a), 0.75 * wide * np.sin(a), 0.94 * t], -1)
    way = unit(np.stack([np.cos(a), np.sin(a), rng.uniform(0.3, 1.6, n)], -1))
    shade = rng.uniform(0.65, 1.25, n)
    stalk = strips.tubes("flowers", "tissue", np.stack([0.0 * np.linspace(0, 1, 6), 0.02 * np.sin(np.linspace(0, 5, 6)), np.linspace(0.0, 0.96, 6)], -1)[None], np.linspace(0.016, 0.006, 6)[None], 5 if level == 0 else 3, {"gs_shade": 0.55})
    long = (0.10, 0.12, 0.26)[level] * rng.uniform(0.8, 1.2, n)
    if level:
        return Surface.join([stalk, strips.kites("flowers", "tissue", foot, way, strips.square(rng.normal(size=(n, 3)), way), long, (0.28 if level == 1 else 0.36) * long, 0.6, {"gs_shade": shade}),
                             strips.kites("flowers", "tissue", foot, way, strips.square(rng.normal(size=(n, 3)), way), long, 0.24 * long, 0.6, {"gs_shade": shade})], f"torch_{level}_{kind}")
    line = strips.walk(foot, np.repeat(way[:, None], 3, 1), long)
    made = [stalk, strips.tubes("flowers", "tissue", line, np.array([0.010, 0.020, 0.024, 0.017])[None] * rng.uniform(0.8, 1.1, n)[:, None], 6, {"gs_shade": shade}, salt=np.arange(n))]
    hair = strips.walk(line[:, -1], np.repeat(way[:, None], 2, 1) + 0.0, 0.055 * np.ones(n))
    made.append(strips.ribbons("flowers", "tissue", hair, rng.normal(size=(n, 3)), np.array([0.006, 0.004, 0.002])[None] * np.ones((n, 1)), 2, 0.0, {"gs_shade": 1.25 * shade}))
    return Surface.join(made, f"torch_{level}_{kind}")


def grow(p: WandsParams, moment: Moment, seed: int, place: Place) -> Wands:
    return Wands(p, moment, seed, place)
