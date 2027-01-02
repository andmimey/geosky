"""Shrubs of dry land: creosote bush, big sagebrush and brittlebush. Pure NumPy.

A shrub has no trunk to speak of. Stems rise side by side from one root, fork three times, and end in sprigs of small leaves. What makes one
look like its kind is where the light gets to: a creosote bush is a fan of bare gray rods with leaves only at their ends, so one sees through it; a
sagebrush is a lumpy cushion on crooked, shredding trunks; a brittlebush a dome as even as if it had been cut. So the ends of all branches are fitted to an
outline, ``height`` by ``width``, which the shrub fills as it grows, and every branch goes no farther than that outline.

Near the camera a sprig is one of a few dozen shapes with real leaves. From farther away it is a handful of flat leaves that are its own."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import bloom, strips
from .forms import Moment, Place, ramp
from .parts import UP, Eyes, Scatter, Surface, chance, frames, unit
from .tissue import blend, rgb

#: pixel size in meters up to which sprigs have leaves with a shape, and plain ones; beyond, they are flat leaves, and from ``THIN`` on fewer
NEAR, MIDDLE, THIN = 0.0009, 0.0040, 0.016
KINDS = 8                                                                 # different sprigs at each level
GOLDEN = 2.399963


@dataclass
class ShrubParams(ParamSet):
    # -------------------------------------------------------------- outline
    height: float = P(1.7, 0.05, 6.0, "Height in meters of a grown shrub.", "outline")
    width: float = P(2.1, 0.05, 10.0, "Width in meters of a grown shrub.", "outline")
    belly: float = P(0.66, 0.0, 0.95, "Height of the widest part: 0 a dome that sits on the ground, 0.7 a fan.", "outline")
    lumps: float = P(0.28, 0.0, 0.8, "How uneven the outline is.", "outline")
    grown: float = P(26.0, 0.5, 200.0, "Years until it has nine tenths of its size.", "outline")

    # ------------------------------------------------------------- branches
    stems: int = P(13, 1, 60, "Stems from the root of an old shrub.", "branches")
    stem_every: float = P(1.3, 0.05, 20.0, "Years from one new stem to the next.", "branches")
    base: float = P(0.10, 0.0, 2.0, "Radius in meters of the patch that the stems come out of.", "branches")
    rise: float = P(58.0, 0.0, 90.0, "Degrees over the horizon at which stems rise, on average.", "branches")
    rise_spread: float = P(24.0, 0.0, 60.0, "How much that differs.", "branches")
    upturn: float = P(14.0, -60.0, 90.0, "Degrees by which branches turn up toward their ends.", "branches")
    crook: float = P(0.16, 0.0, 1.5, "How crooked branches are: 0.1 rods, 0.6 the twisted wood of sagebrush.", "branches")
    forks: int = P(9, 1, 30, "Branches on a stem.", "branches")
    twigs: int = P(7, 1, 30, "Twigs on a branch.", "branches")
    bare: float = P(0.36, 0.0, 0.95, "Share of a stem below its first branch.", "branches")
    fork_angle: float = P(36.0, 5.0, 90.0, "Degrees between a branch and what it grows on.", "branches")
    branch_length: float = P(0.42, 0.05, 1.0, "Length of the branches of a stem, as a share of the height.", "branches")
    stem_radius: float = P(0.011, 0.001, 0.2, "Radius in meters of a grown stem at its foot.", "branches")
    dead: float = P(0.14, 0.0, 1.0, "Share of the twigs that are dry and bare.", "branches")

    # --------------------------------------------------------------- leaves
    sprigs: int = P(8, 1, 30, "Sprigs on a twig.", "leaves")
    sprig_length: float = P(0.075, 0.01, 0.5, "Length of a sprig in meters.", "leaves")
    outline: str = P("sickle", doc="Shape of a leaf: sickle (two small leaflets like a pair of wings, as in creosote bush), wedge (with three teeth at the end, as in sagebrush) or oval.", group="leaves", choices=("sickle", "wedge", "oval"))
    leaves: int = P(9, 1, 60, "Leaves on a sprig.", "leaves")
    leaf_length: float = P(0.011, 0.002, 0.3, "Length of a leaf in meters.", "leaves")
    leaf_width: float = P(0.0048, 0.0005, 0.2, "Width of a leaf in meters.", "leaves")
    leaf_angle: float = P(52.0, 0.0, 90.0, "Degrees between a leaf and its sprig.", "leaves")
    drought: float = P(0.25, 0.0, 1.0, "Share of the leaves that it drops in the dry months.", "leaves")
    dry_month: float = P(0.56, 0.0, 1.0, "Middle of the dry months, as a time of year from 0 to 1.", "leaves")

    # --------------------------------------------------------------- flowers
    flower: str = P("five", doc="five (single yellow flowers among the leaves, as creosote bush has), daisy (on bare stalks over the leaves, as in brittlebush), plume (stalks with hundreds of tiny heads, as in sagebrush) or none.", group="flowers", choices=("five", "daisy", "plume", "none"))
    flowers: float = P(0.16, 0.0, 3.0, "Flowers, or stalks with flowers, for each sprig in a good year.", "flowers")
    flower_size: float = P(0.021, 0.001, 0.3, "Width of a flower in meters, or the length of its stalk for a plume.", "flowers")
    stalk: float = P(0.0, 0.0, 1.0, "Length in meters of the stalks of daisies.", "flowers")
    flower_from: float = P(0.11, 0.0, 1.0, "Time of year at which flowers begin, 0 to 1.", "flowers")
    flower_until: float = P(0.44, 0.0, 1.5, "Time at which they end.", "flowers")
    fruit: float = P(0.9, 0.0, 1.0, "Share of the flowers that leave white woolly fruit, or dry stalks, behind.", "flowers")
    fruit_until: float = P(0.80, 0.0, 1.6, "Time at which the last of these have gone.", "flowers")

    # ---------------------------------------------------------------- color
    color: str = P("#68713b", doc="Color of the leaves, as the light they really send back.", group="color")
    color_young: str = P("#7c8742", doc="Color of those at the ends of the sprigs.", group="color")
    color_dry: str = P("#8d7b4e", doc="Color of leaves that the sun has burnt.", group="color")
    color_bark: str = P("#736b60", doc="Color of old stems.", group="color")
    color_twig: str = P("#857a5f", doc="Color of twigs.", group="color")
    color_flower: str = P("#dfb31c", doc="Color of the flowers.", group="color")
    color_fruit: str = P("#cfc8b6", doc="Color of the fruit, or of dry stalks.", group="color")
    translucency: float = P(0.7, 0.0, 2.0, "Light that passes through a leaf, against that of an ordinary one.", "color")
    gloss: float = P(0.55, 0.0, 1.0, "Shine of a leaf.", "color")


def size_at(p: ShrubParams, lived: float) -> float:
    return float(1.0 - np.exp(-2.3 * max(lived, 0.0) / p.grown))


def reach_at(p: ShrubParams, age: float) -> float:
    """Half the width of a shrub, for scatter.py."""
    return max(0.5 * p.width * size_at(p, age), 0.05)


class Shrub:
    """A grown shrub."""

    def __init__(self, p: ShrubParams, moment: Moment, seed: int, place: Place):
        self.p, self.moment, self.seed, self.place = p, moment, int(seed), place
        self.size = size_at(p, moment.lived)
        self.foot = (p.base + 0.05) * self.size
        draw = lambda k: float(chance(np.array([k]), 901, seed)[0])
        # no two have the same build
        self.high, self.broad = p.height * (0.84 + 0.32 * draw(1)) * self.size, 0.5 * p.width * (0.82 + 0.36 * draw(2)) * self.size
        self.slant, self.waves = 6.2832 * draw(3), 6.2832 * np.array([draw(4), draw(5), draw(6), draw(7)])
        self._grow()

    # ------------------------------------------------------------------------------- shape
    def _lump(self, a: np.ndarray, h: np.ndarray) -> np.ndarray:
        """How far the outline reaches in a direction, against its average."""
        w = self.waves
        return 1.0 + self.p.lumps * (0.42 * np.sin(a + w[0]) + 0.34 * np.sin(2.0 * a + w[1] + 2.0 * h) + 0.30 * np.sin(3.0 * a + w[2] - 3.0 * h) + 0.22 * np.sin(5.0 * a + w[3] + 4.0 * h))

    def _room(self, start: np.ndarray, way: np.ndarray, most: np.ndarray) -> np.ndarray:
        """Meters from ``start`` in the direction ``way`` to the outline, and ``most`` at most."""
        p, steps = self.p, 14
        t = np.linspace(0.0, 1.0, steps + 1)[1:]
        spot = start[:, None] + way[:, None] * (most[:, None] * t)[..., None]
        middle = p.belly * self.high
        z = spot[..., 2] - middle
        tall = np.where(z > 0.0, self.high - middle, max(1.12 * middle, 0.02 * self.high) if p.belly > 0.0 else 1e9)
        lump = self._lump(np.arctan2(spot[..., 1], spot[..., 0]), z / max(self.high, 1e-6))
        out = np.hypot(spot[..., 0], spot[..., 1]) / (self.broad * lump)
        inside = (out ** 2 + (z / (tall * (0.5 + 0.5 * lump))) ** 2 < 1.0) & (spot[..., 2] > 0.01 * self.high)
        first = np.where(inside.all(axis=1), steps, np.argmin(inside, axis=1))
        return most * np.maximum(first, 0.6) / steps

    def _limb(self, start, way, long, pieces: int, ids, up: float, crook: float) -> np.ndarray:
        """Lines of branches that wander a little and turn up (or down) toward their ends."""
        n, t = len(start), (np.arange(pieces) + 0.5) / pieces
        number = ids[:, None] * 32 + np.arange(pieces)
        kink = np.stack([chance(number, 910 + k, self.seed) - 0.5 for k in range(3)], -1)
        drift = np.cumsum(kink, axis=1) * (crook * 2.4 / np.sqrt(pieces))
        line = unit(way[:, None] + drift)
        line = strips.lean(line, UP, np.radians(up) * (t ** 1.3)[None] * np.ones((n, 1)))
        return strips.walk(start, line, long)

    def _off(self, line: np.ndarray, who: np.ndarray, share: np.ndarray, turn: np.ndarray, angle: np.ndarray):
        """Where a side branch starts on the lines, and its direction."""
        foot, d = strips.at_share(line, share, who)
        x = strips.square(np.array([0.31, 0.94, 0.12]), d)
        side = np.cos(turn)[:, None] * x + np.sin(turn)[:, None] * np.cross(d, x)
        return foot, unit(np.cos(angle)[:, None] * d + np.sin(angle)[:, None] * side)

    def _grow(self) -> None:
        p, seed, size = self.p, self.seed, self.size
        lived = self.moment.lived
        if size <= 1e-4:
            self.stems = self.forks = self.twigs = None
            return
        # stems
        i = np.arange(p.stems)
        ids = i + 1
        d = lambda k, ids=ids: chance(ids, 920 + k, seed)
        old = ramp(lived - p.stem_every * (i - 0.6 + 0.8 * d(0)), 0.0, 3.0 * p.stem_every + 0.5)
        old[0] = 1.0
        a = GOLDEN * i + self.slant + 0.9 * (d(1) - 0.5)
        r = p.base * size * np.sqrt((i + 0.3) / p.stems) * (0.6 + 0.8 * d(2))
        # stems at the rim lean out, those in the middle stand
        rise = np.radians(np.clip(p.rise + p.rise_spread * (1.0 - 2.0 * np.sqrt((i + 0.5) / p.stems)) + 0.6 * p.rise_spread * (d(3) - 0.5), 4.0, 90.0))
        way = np.stack([np.cos(rise) * np.cos(a), np.cos(rise) * np.sin(a), np.sin(rise)], -1)
        start = np.stack([r * np.cos(a), r * np.sin(a), 0.0 * r], -1)
        start[:, 2] = self.place.floor(start[:, 0], start[:, 1]) - 0.02 * size
        ground = self.place.floor(0.0, 0.0)[0]
        level = start - [0.0, 0.0, ground]
        long = self._room(level, unit(way + [0.0, 0.0, 0.2]), np.full(len(i), 1.6 * self.high + self.broad)) * (0.80 + 0.18 * d(4)) * old
        keep = long > 1e-4
        ids, start, way, long, old = ids[keep], start[keep], way[keep], long[keep], old[keep]
        line = self._limb(start, way, long, 12, ids, p.upturn, p.crook)
        thick = p.stem_radius * (size * np.sqrt(old) * (0.65 + 0.7 * chance(ids, 925, seed))) ** 0.9 + 0.0004
        self.stems = {"line": line, "ids": ids, "radius": thick[:, None] * np.linspace(1.15, 0.42, 13)[None] ** 1.1, "dead": np.zeros(len(ids))}
        # branches
        def side(parent, count, first, angle, want, pieces, salt, up, crook, live):
            n = len(parent["ids"])
            who, j = np.repeat(np.arange(n), count), np.tile(np.arange(count), n)
            ids = parent["ids"][who] * 64 + j + 1
            d = lambda k: chance(ids, salt + k, seed)
            share = first + (1.0 - first) * (j + 0.35 + 0.6 * d(0)) / count
            share = np.where(j == count - 1, 1.0, np.minimum(share, 1.0))  # the last one goes on where the parent ends
            turn = GOLDEN * j + 6.2832 * chance(parent["ids"], salt + 9, seed)[who] + 0.8 * (d(1) - 0.5)
            lean = np.radians(angle) * np.where(j == count - 1, 0.25, 1.0) * (0.65 + 0.7 * d(2))
            foot, way = self._off(parent["line"], who, share, turn, lean)
            most = want * self.high * (0.72 + 0.56 * d(3)) * (1.0 - 0.38 * share)
            # a young shrub has fewer
            there = ramp(0.25 + 1.05 * size - 0.95 * (GOLDEN * j % 1.0), 0.0, 0.25)
            long = self._room(foot - [0.0, 0.0, ground], unit(way + [0.0, 0.0, 0.15 * np.sign(up)]), most) * there * np.minimum(parent["live"][who] * 1.5, 1.0) if "live" in parent else \
                self._room(foot - [0.0, 0.0, ground], way, most) * there
            keep = long > 0.05 * want * self.high * 0.2
            who, ids, foot, way, long, share, there = (v[keep] for v in (who, ids, foot, way, long, share, there))
            line = self._limb(foot, way, long, pieces, ids, up, crook)
            at = parent["radius"][who, np.minimum((share * (parent["line"].shape[1] - 1)).astype(np.int64), parent["line"].shape[1] - 1)]
            thick = np.minimum(0.72 * at, 0.0008 * size ** 0.5 + 0.011 * long)
            dead = np.maximum(parent["dead"][who], ramp(live - chance(ids, salt + 5, seed), -0.01, 0.01))
            return {"line": line, "ids": ids, "radius": thick[:, None] * np.linspace(1.0, 0.45, pieces + 1)[None], "dead": dead, "long": long}
        self.forks = side(self.stems, p.forks, p.bare, p.fork_angle, p.branch_length, 7, 930, 0.8 * p.upturn, 1.1 * p.crook, 0.35 * p.dead)
        self.twigs = side(self.forks, p.twigs, 0.22, 1.1 * p.fork_angle, 0.42 * p.branch_length, 4, 950, 0.5 * p.upturn, 1.2 * p.crook, p.dead)

    # ------------------------------------------------------------------------------- sprigs
    def _sprigs(self) -> dict | None:
        p, seed, season = self.p, self.seed, self.moment.season
        if self.twigs is None or not len(self.twigs["ids"]):
            return None
        n, count = len(self.twigs["ids"]), p.sprigs
        who, j = np.repeat(np.arange(n), count), np.tile(np.arange(count), n)
        ids = self.twigs["ids"][who] * 64 + j + 1
        d = lambda k: chance(ids, 970 + k, seed)
        share = np.where(j == count - 1, 1.0, 0.25 + 0.75 * (j + d(0)) / count)
        foot, way = self._off(self.twigs["line"], who, share, GOLDEN * j + 6.2832 * chance(self.twigs["ids"], 979, seed)[who], np.radians(44.0) * np.where(j == count - 1, 0.2, 1.0) * (0.6 + 0.8 * d(1)))
        # leaves go first inside the shrub, and come back with the rain
        away = np.abs((season - p.dry_month + 0.5) % 1.0 - 0.5)
        lost = p.drought * (1.0 - float(ramp(away, 0.05, 0.42)))
        there = (1.0 - self.twigs["dead"][who]) * (1.0 - ramp(lost - d(2), -0.10, 0.10))
        long = p.sprig_length * (0.7 + 0.6 * d(3)) * np.minimum(self.size ** 0.45, 1.0) * np.minimum(self.twigs["long"][who] / (1.1 * p.sprig_length), 1.0)
        out = np.linalg.norm((foot - [0.0, 0.0, 0.3 * self.high]) / [self.broad, self.broad, self.high], axis=1)
        return {"ids": ids, "at": foot, "way": unit(way + 0.25 * UP), "long": long, "there": there, "tone": d(4), "out": out, "burnt": lost}

    # ---------------------------------------------------------------------- what a form offers
    def bounds(self) -> np.ndarray:
        if self.twigs is None or not len(self.twigs["ids"]):
            z = float(self.place.floor(0.0, 0.0)[0])
            return np.array([[-0.01, -0.01, z], [0.01, 0.01, z + 0.01]])
        every = np.concatenate([part["line"].reshape(-1, 3) for part in (self.stems, self.forks, self.twigs)])
        more = 0.5 * self.p.sprig_length * self.size ** 0.45
        low, high = every.min(0) - [more, more, 0.0], every.max(0) + more
        return np.stack([low, high])

    def facts(self) -> dict:
        low, high = self.bounds()
        return {"height_m": round(float(high[2] - self.place.floor(0.0, 0.0)[0]) if self.twigs is not None else 0.0, 3), "width_m": round(float(max(high[:2] - low[:2])), 3),
                "stems": 0 if self.stems is None else len(self.stems["ids"]), "twigs": 0 if self.twigs is None else len(self.twigs["ids"])}

    def parts(self, eyes: Eyes) -> list:
        if self.stems is None:
            return []
        p, seed = self.p, self.seed
        middle = np.array([[0.0, 0.0, self.place.floor(0.0, 0.0)[0] + 0.5 * self.high]])
        grain = float(eyes.grain(middle, 0.6 * min(self.broad, self.high))[0])
        big = max(p.leaf_length / 0.010, 1.0)                              # a large leaf shows its outline from farther off
        level = int(np.searchsorted((NEAR * big, MIDDLE * big ** 0.5, THIN), grain))
        bark, twig = rgb(p.color_bark), rgb(p.color_twig)
        made = []
        for part, sides, skip, paint in ((self.stems, (9, 7, 4, 3)[level], 1, 0.0), (self.forks, (6, 5, 3, 3)[level], (1, 1, 2, 7)[level], 0.45), (self.twigs, (5, 3, 3, 3)[level], (1, 1, 4, 4)[level], 1.0)):
            if not len(part["ids"]):
                continue
            kept = np.ones(len(part["ids"]), bool) if level < 3 or paint < 0.9 else chance(part["ids"], 981, seed) < THIN / grain
            if paint > 0.9 and level == 3 and grain > 3.0 * THIN:
                continue
            keep = np.arange(0, part["line"].shape[1], skip)
            line, radius = part["line"][kept][:, keep], np.maximum(part["radius"][kept][:, keep], 0.18 * grain if level else 0.0)
            tone = chance(part["ids"][kept], 982, seed)
            color = blend(blend(bark, twig, paint), 0.9 * bark, 0.7 * part["dead"][kept]) * (0.78 + 0.44 * tone)[:, None]
            made.append(strips.tubes("wood", "wood", line, radius, sides, {"gs_color": color}, salt=part["ids"][kept]))
        out = [Surface.join(made, "wood")]
        sprigs = self._sprigs()
        if sprigs is None:
            return out
        out += self._leaves(sprigs, grain, level)
        if p.flower != "none":
            out += bloom.of_shrub(self, sprigs, grain, level)
        return out

    def _leaves(self, s: dict, grain: float, level: int) -> list:
        p, seed = self.p, self.seed
        seen = np.nonzero(s["there"] > 0.02)[0]
        if level == 3:
            share = max(THIN / grain, 0.05)
            seen = seen[chance(s["ids"][seen], 983, seed) < share]
        if not len(seen):
            return []
        ids, at, way, tone = s["ids"][seen], s["at"][seen], s["way"][seen], s["tone"][seen]
        long = s["long"][seen] * s["there"][seen]
        # the sun burns the leaves at the top a little, and those inside are the older ones
        young = ramp(s["out"][seen] + 0.3 * (tone - 0.5), 0.75, 1.15)
        color = blend(rgb(p.color), rgb(p.color_young), 0.75 * young)
        color = blend(color, rgb(p.color_dry), np.clip(0.22 * chance(ids, 984, seed) ** 2 + 0.5 * s["burnt"] * chance(ids, 985, seed), 0.0, 0.8)) * (0.76 + 0.44 * tone)[:, None]
        top = strips.square(UP + 0.8 * (np.stack([chance(ids, 986, seed), chance(ids, 987, seed), chance(ids, 988, seed)], -1) - 0.5), way)
        if level <= 1:
            pick = level * KINDS + np.minimum((chance(ids, 989, seed) * KINDS).astype(np.int64), KINDS - 1)
            key = repr(("sprigs", p.outline, p.leaves, *(round(v, 5) for v in (p.sprig_length, p.leaf_length, p.leaf_width, p.leaf_angle))))
            return [Scatter("sprigs", key, [_sprig(p, lev, k) for lev in range(2) for k in range(KINDS)], at, frames(top, way), long / p.sprig_length, pick, {"gs_tint": color})]
        each = 5 if level == 2 else 2
        area = p.leaves * (2 if p.outline == "sickle" else 1) * 0.62 * p.leaf_length * p.leaf_width * (long / p.sprig_length) ** 2 / (1.0 if level == 2 else share)
        who = np.repeat(np.arange(len(seen)), each)
        number = ids[who] * 8 + np.tile(np.arange(each), len(seen))
        d = lambda k: chance(number, 990 + k, seed)
        # a flat leaf has the area of the leaves it stands for, and is no longer than they are where that can still be seen
        flat = np.sqrt(area[who] / each / (0.5 * 0.55)) * (0.75 + 0.5 * d(0))
        a = 6.2832 * d(1)
        x = top[who]
        out = np.cos(a)[:, None] * x + np.sin(a)[:, None] * np.cross(way[who], x)
        tip = unit(way[who] * 0.5 + out * (0.4 + 0.8 * d(2))[:, None])
        base = at[who] + way[who] * (long[who] * d(3))[:, None]
        return [strips.kites("leaves", "tissue", base, tip, strips.square(np.cross(tip, UP) + 0.9 * out * (d(4) - 0.5)[:, None], tip), flat, 0.275 * flat, 0.45, {"gs_color": 0.95 * color[who] * (0.8 + 0.4 * d(5))[:, None]})]


def _sprig(p: ShrubParams, level: int, kind: int) -> Surface:
    """A sprig that lies along x, in meters: a thin twig with its leaves."""
    rng = np.random.default_rng([61, kind, p.leaves, {"sickle": 0, "wedge": 1, "oval": 2}[p.outline]])
    long, n = p.sprig_length, p.leaves
    t = (np.arange(5) + 0.5) / 5
    a, e = rng.uniform(-0.3, 0.3) * t, rng.uniform(-0.1, 0.45) * t
    line = strips.walk(np.zeros((1, 3)), np.stack([np.cos(e) * np.cos(a), np.sin(a), np.sin(e)], -1)[None], np.array([long]))
    made = [strips.tubes("sprigs", "tissue", line, np.linspace(0.0011, 0.0005, 6)[None] * (long / 0.075) ** 0.5, 4 if level == 0 else 3, {"gs_shade": 1.25, "gs_dead": 0.4})]
    share = (np.arange(n) + 0.5 + 0.5 * (rng.random(n) - 0.5)) / n
    share = 0.10 + 0.90 * share ** 0.9
    if p.outline == "sickle":                                              # leaves stand in pairs, each of two leaflets that are joined at their foot
        turn = np.pi * (np.arange(n) % 2) + 0.5 * np.pi * (np.arange(n) // 2 % 2) * 0.35 + rng.normal(0.0, 0.35, n)
        who, hand = np.repeat(np.arange(n), 2), np.tile([-1.0, 1.0], n)
    else:
        turn = GOLDEN * np.arange(n) + rng.uniform(0.0, 6.28)
        who, hand = np.arange(n), np.zeros(n)
    m = len(who)
    foot, d = strips.at_share(line, share[who], np.zeros(m, np.int64))
    x = strips.square(np.array([0.05, 0.25, 0.97]), d)
    out = np.cos(turn[who])[:, None] * x + np.sin(turn[who])[:, None] * np.cross(d, x)
    lean = np.radians(p.leaf_angle) * rng.uniform(0.7, 1.3, n)[who] * (1.15 - 0.55 * share[who] ** 3)
    way = unit(np.cos(lean)[:, None] * d + np.sin(lean)[:, None] * out)
    side = np.cross(way, out)
    way = unit(way + 0.55 * hand[:, None] * unit(side))
    side = strips.square(side + rng.normal(0.0, 0.35, (m, 3)), way)
    size = p.leaf_length * rng.uniform(0.72, 1.2, n)[who] * (1.0 - 0.35 * share[who] ** 4)
    shade = rng.uniform(0.80, 1.2, n)[who]
    if level == 1:
        made.append(strips.kites("sprigs", "tissue", foot, way, side, size, 0.5 * p.leaf_width * size / p.leaf_length * 1.05, 0.68 if p.outline == "wedge" else 0.45, {"gs_shade": shade}))
        return Surface.join(made, f"sprig_{level}_{kind}")
    pieces = {"sickle": 4, "wedge": 4, "oval": 10}[p.outline]
    q = (np.arange(pieces) + 0.5) / pieces
    curl = rng.uniform(-0.1, 0.8, m)[:, None] * q[None]
    up = np.cross(side, way)
    bent = np.cos(curl)[..., None] * way[:, None] - np.sin(curl)[..., None] * up[:, None] - 0.35 * hand[:, None, None] * side[:, None] * (q ** 1.5)[None, :, None] * (p.outline == "sickle")
    leaf = strips.walk(foot, unit(bent), size)
    r = np.linspace(0.0, 1.0, pieces + 1)
    shape = {"sickle": ([0.0, 0.25, 0.5, 0.75, 1.0], [0.35, 0.95, 1.0, 0.72, 0.12]), "wedge": ([0.0, 0.3, 0.6, 0.85, 1.0], [0.16, 0.26, 0.50, 0.90, 1.0]),
             "oval": (np.linspace(0.0, 1.0, 21), np.maximum(0.07, np.sin(np.pi * np.clip((np.linspace(0.0, 1.0, 21) - 0.13) / 0.87, 0.0, 1.0) ** 0.74) ** 0.85))}[p.outline]
    half = 0.5 * p.leaf_width * (size / p.leaf_length)[:, None] * np.interp(r, *shape)[None]
    cols = {"wedge": 7, "oval": 5}.get(p.outline, 3)
    leaves = strips.ribbons("sprigs", "tissue", leaf, side, half, cols, {"sickle": 0.25, "wedge": 0.22, "oval": 0.24}[p.outline], {"gs_shade": shade[:, None] * np.linspace(0.9, 1.06, pieces + 1)[None]})
    if p.outline == "wedge":                                               # three teeth at the end
        grid = leaves.points.reshape(m, pieces + 1, cols, 3)
        grid[:, -1] += way[:, None] * (size[:, None] * np.array([-0.06, 0.15, -0.03, 0.20, -0.03, 0.15, -0.06])[None])[..., None]
    if p.outline == "oval":                                                # the rims of a soft leaf wave, each side for itself
        grid, c = leaves.points.reshape(m, pieces + 1, cols, 3), np.linspace(-1.0, 1.0, cols)
        wave = np.sin(r[None, :, None] * rng.uniform(5.0, 9.0, (m, 1, 1)) + np.where(c > 0.0, 1.0, -1.0)[None, None] * rng.uniform(0.0, 3.1, (m, 1, 1)) + rng.uniform(0.0, 6.28, (m, 1, 1)))
        grid += up[:, None, None] * (0.20 * half[..., None] * wave * np.abs(c) ** 1.5)[..., None]
    made.append(leaves)
    return Surface.join(made, f"sprig_{level}_{kind}")


def grow(p: ShrubParams, moment: Moment, seed: int, place: Place) -> Shrub:
    return Shrub(p, moment, seed, place)
