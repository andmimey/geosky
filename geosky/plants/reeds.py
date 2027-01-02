"""Tall shoots that stand in and beside still water: common reed and bulrush. Pure NumPy.

One plant is a stand. Its roots creep through the mud and send up a new set of shoots every spring; those of the year before stay among them as
straw until the summer. So two sets are drawn: what a shoot looks like follows from how many years ago its spring began, 0 to 2. It comes up,
stretches, flowers, turns to straw from the lowest leaf up, loses leaves, breaks in the winter storms and falls.

Each shoot has its own geometry, as coarse as the camera allows, so no two are alike and each bends to the wind by itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ground import grass_wind
from ..paramset import P
from . import breeze, heads, stand, strips
from .breeze import BreezeParams
from .forms import Moment, Place, ramp
from .parts import UP, Eyes, Scatter, Surface, chance, frames, tilt, unit
from .tissue import blend, rgb

#: pixel size in meters up to which a level is used, pieces of a stem and of a leaf, sides of a stem, points across a leaf
LEVELS = ((0.0022, 14, 11, 6, 5), (0.0075, 10, 7, 4, 3), (0.022, 6, 4, 3, 2), (np.inf, 4, 3, 3, 2))
THIN = 0.016                    # pixel size from which on fewer and wider shoots stand for all


@dataclass
class ReedsParams(BreezeParams):
    # --------------------------------------------------------------- stand
    spread: float = P(1.5, 0.1, 30.0, "Radius in meters of a stand that has finished spreading. Ignored for a stand that is \"in\" a water.", "stand")
    creep: float = P(0.35, 0.0, 3.0, "Meters a year by which it widens.", "stand")
    grown: float = P(3.5, 0.5, 30.0, "Years until its shoots have their full height.", "stand")
    density: float = P(62.0, 1.0, 300.0, "Shoots on a square meter where it is thickest. 60 to 100 for reed, 20 to 40 for bulrush.", "stand")
    clumps: float = P(0.45, 0.0, 1.0, "How unevenly they stand. 0 is a cornfield, 1 tufts with open water between.", "stand")
    shallowest: float = P(-0.22, -3.0, 5.0, "Where it grows, as meters of water over the ground. Below 0 is the wet bank, here 0.22 m above the water.", "stand")
    deepest: float = P(1.0, -1.0, 8.0, "The deepest water it stands in, in meters.", "stand")
    cover: float = P(0.75, 0.0, 1.0, "Share of the shore that a stand takes when it is \"in\" a water. The rest stays open in gaps.", "stand")
    patch: float = P(4.5, 0.3, 200.0, "Size in meters of those gaps and of the patches between them.", "stand")
    most: int = P(40000, 10, 400000, "No more shoots than this.", "stand")

    # --------------------------------------------------------------- shoot
    height: float = P(2.7, 0.1, 8.0, "Height in meters of a grown shoot over the ground it stands in.", "shoot")
    height_spread: float = P(0.20, 0.0, 0.8, "How unequal they are.", "shoot")
    follow: float = P(0.75, 0.0, 1.0, "How much taller shoots get in deeper water, as a share of its depth.", "shoot")
    stem_radius: float = P(0.0042, 0.0005, 0.05, "Radius in meters of a stem at its foot.", "shoot")
    slant: float = P(5.0, 0.0, 45.0, "Degrees by which shoots lean, each its own way.", "shoot")
    bow: float = P(7.0, 0.0, 60.0, "Degrees by which a stem curves toward its tip.", "shoot")

    # -------------------------------------------------------------- leaves
    habit: str = P("stem", doc="Where leaves grow: stem (all along a stem, as in reed) or foot (from the ground in a fan, as in bulrush).", group="leaves", choices=("stem", "foot"))
    leaves: int = P(15, 2, 40, "Leaves of a shoot.", "leaves")
    leaf_from: float = P(0.10, 0.0, 1.0, "Lowest leaf, as a share of the height.", "leaves")
    leaf_until: float = P(0.93, 0.0, 1.0, "Highest leaf.", "leaves")
    leaf_length: float = P(0.42, 0.02, 4.0, "Length of a leaf in meters.", "leaves")
    leaf_width: float = P(0.026, 0.001, 0.2, "Width of a leaf in meters.", "leaves")
    leaf_angle: float = P(30.0, 0.0, 90.0, "Degrees between a leaf and its stem where it leaves it.", "leaves")
    arch: float = P(62.0, 0.0, 170.0, "Degrees by which a leaf bends over on its way out.", "leaves")
    arch_late: float = P(1.3, 0.3, 6.0, "Where it bends: 1 evenly, 4 only near the tip.", "leaves")
    fold: float = P(0.28, 0.0, 1.4, "How far the two halves of a leaf are turned up, in radians.", "leaves")
    twist: float = P(40.0, 0.0, 720.0, "Degrees by which a leaf turns about itself.", "leaves")
    one_sided: float = P(0.45, 0.0, 1.0, "How far all leaves have been turned to the lee side.", "leaves")
    taper: float = P(0.30, 0.02, 0.95, "Share of a leaf along which it has its full width. 0.3 is a lance, 0.85 a strap.", "leaves")

    # ---------------------------------------------------------------- head
    head: str = P("plume", doc="What a shoot carries: plume (a reed's loose brown panicle), spike (the brown cylinder of a bulrush) or none.", group="head", choices=("plume", "spike", "none"))
    heading: float = P(0.72, 0.0, 1.0, "Share of the shoots that flower.", "head")
    head_length: float = P(0.27, 0.01, 1.0, "Length of the head in meters.", "head")
    head_width: float = P(0.027, 0.001, 0.3, "Thickness of a spike in meters.", "head")
    head_from: float = P(0.54, 0.0, 1.0, "Time of year at which heads appear, 0 to 1.", "head")
    head_ripe: float = P(0.82, 0.0, 1.5, "Time at which they have the color of winter.", "head")
    head_color: str = P("#6f5348", doc="Color of a fresh head.", group="head")
    head_old: str = P("#b3a084", doc="Color of a ripe one, and of the down when a spike bursts.", group="head")

    # ---------------------------------------------------------------- year
    sprout_from: float = P(0.25, 0.0, 1.0, "Time of year at which the first shoots come up, 0 to 1.", "year")
    sprout_until: float = P(0.36, 0.0, 1.0, "Time at which the last ones do.", "year")
    stretch: float = P(0.26, 0.02, 0.8, "How long a shoot takes to its full height, in years.", "year")
    wither_from: float = P(0.72, 0.0, 1.0, "Time at which the lowest leaves turn.", "year")
    wither_until: float = P(0.90, 0.0, 1.5, "Time at which all is straw.", "year")
    leaf_fall: float = P(0.72, 0.0, 1.0, "Share of the dry leaves that go in winter. What stays hangs in rags.", "year")
    breaking: float = P(0.42, 0.0, 1.0, "Share of the stems, or of the leaves that grow from the foot, that storms have broken by the end of winter.", "year")
    falls_from: float = P(1.22, 1.0, 2.0, "When last year's shoots begin to fall: 1.25 is April of the next year.", "year")
    falls_until: float = P(1.72, 1.0, 2.0, "When the last of them is gone.", "year")

    # --------------------------------------------------------------- color
    color: str = P("#5c7650", doc="Color of a grown leaf, as the light it really sends back: darker than it looks in a picture.", group="color")
    color_young: str = P("#748f48", doc="Color of a new one.", group="color")
    color_turning: str = P("#a3985a", doc="Color on the way to straw.", group="color")
    color_dry: str = P("#b39e76", doc="Color of straw.", group="color")
    translucency: float = P(1.0, 0.0, 2.0, "Light that passes through a leaf, against that of an ordinary one.", "color")
    gloss: float = P(0.45, 0.0, 1.0, "Shine of a leaf.", "color")


class Reeds:
    """A grown stand."""

    #: draws that are the same every year: when a shoot comes up, heads, breaks and falls, and when its leaves do. Shoots so keep their turn
    TIMES = {1, 2, 5, 13, 41, 47}

    def __init__(self, p: ReedsParams, moment: Moment, seed: int, place: Place):
        self.p, self.moment, self.seed, self.place = p, moment, int(seed), place
        year = int(np.floor(moment.age))
        self.part = moment.age - year                                     # an age with a fraction lies between the shoots of two years
        self.sets = [self._set(1.0 + moment.season, year - 1, moment.age - 1.0), self._set(moment.season, year, moment.lived)]
        self.foot = 0.0

    # ------------------------------------------------------------------- the shoots of one spring
    def _set(self, time: float, year: int, lived: float) -> dict:
        """Everything about the shoots of a spring that does not depend on the camera. ``time`` is years since the January before it."""
        p, seed = self.p, self.seed
        lived = max(lived, 0.0)
        size = float(ramp(lived, -0.15, p.grown))
        at = stand.spots(self.place, seed, p.density, min(p.spread, 0.10 + p.creep * lived), p.clumps, p.shallowest, p.deepest, p.cover, 0.45, p.most, p.patch)
        draw = lambda k, ids=at.ids: self._draw(ids, k, year)
        up = p.sprout_from + (p.sprout_until - p.sprout_from) * draw(1)
        grown = ramp(time, up, up + p.stretch)
        gone = ramp(time, *(lambda t: (t, t + 0.05))(p.falls_from + (p.falls_until - p.falls_from - 0.05) * draw(2)))
        tall = (p.height * (1.0 + p.height_spread * (2.0 * draw(3) - 1.0)) * (0.45 + 0.55 * at.vigor) + p.follow * np.maximum(at.depth, 0.0) * (at.depth < 50.0)) * size * at.there
        live = (grown > 0.0) & (gone < 1.0) & (tall > 0.0) & (size > 0.0)
        at, which = at.take(live), np.nonzero(live)[0]
        pick = lambda k: draw(k)[which]
        heads_ = ramp(p.heading * np.sqrt(at.vigor) * ramp(size, 0.5, 0.9) - pick(4), -0.02, 0.02)
        broken = p.breaking if p.habit == "stem" else 0.35 * p.breaking
        storm = 0.86 + 0.34 * pick(5)
        fold = ramp(broken - pick(6), -0.02, 0.02) * ramp(time, storm, storm + 0.03)
        fold = np.radians(35.0 + 95.0 * pick(7)) * fold
        tip = np.maximum(gone[which] * np.radians(88.0), 0.0)
        return {"time": time, "year": year, "at": at, "tall": tall[which] * (1.0 - 0.15 * gone[which]), "grown": grown[which], "fade": 1.0 - ramp(gone[which], 0.55, 1.0), "head": heads_, "fold": fold, "down": tip,
                "fold_at": 0.28 + 0.45 * pick(8), "lean": np.radians(p.slant) * (0.25 + 1.5 * pick(9) ** 2) + np.radians(6.0) * (1.0 - at.vigor), "toward": 2.0 * np.pi * chance(at.ids, 810, seed), "bow": np.radians(p.bow) * (0.3 + 1.4 * pick(11)),
                "tone": pick(12), "late": pick(13), "ahead": pick(14)}

    def _draw(self, ids: np.ndarray, k: int, year: int) -> np.ndarray:
        """A chance number of each shoot of a year. Between two birthdays it passes into that of the year after, so that nothing jumps."""
        if k in self.TIMES:
            return chance(ids, 800 + k, self.seed)
        one = chance(ids, 800 + k + 97 * (year % 4096), self.seed)
        return one if self.part == 0.0 else one + (chance(ids, 800 + k + 97 * ((year + 1) % 4096), self.seed) - one) * float(ramp(self.part, 0.0, 1.0))

    # ------------------------------------------------------------------------------- stems
    def _stems(self, s: dict, which: np.ndarray, pieces: int, bend: np.ndarray) -> tuple[np.ndarray, int]:
        """Lines along the stems ``which``. A stem that broke has its kink at the point whose number comes back too."""
        p, at = self.p, s["at"]
        knee = pieces // 2
        share = s["fold_at"][which][:, None]
        t = np.concatenate([share * (np.arange(knee) + 0.5) / knee, share + (1.0 - share) * (np.arange(pieces - knee) + 0.5) / (pieces - knee)], axis=1)
        part = np.concatenate([np.repeat(share / knee, knee, 1), np.repeat((1.0 - share) / (pieces - knee), pieces - knee, 1)], axis=1)
        a = (s["lean"][which] + s["down"][which])[:, None] + s["bow"][which][:, None] * t ** 1.6 + s["fold"][which][:, None] * (np.arange(pieces) >= knee)
        a = np.minimum(a, np.radians(172.0))
        c, n = np.cos(s["toward"][which])[:, None], np.sin(s["toward"][which])[:, None]
        way = np.stack([np.sin(a) * c, np.sin(a) * n, np.cos(a)], -1)
        way = strips.lean(way, breeze.heading(p), grass_wind.TIP_TURN * bend[:, None] * t ** 1.5)
        foot = np.stack([at.x[which], at.y[which], at.floor[which] - 0.02], -1)
        line = strips.walk(foot, way, part * (s["tall"][which] * (0.04 + 0.96 * s["grown"][which]))[:, None])
        # what has fallen lies on the water or on the ground
        low = np.maximum(at.floor[which], at.level[which])[:, None] + 0.012 + 0.02 * s["tone"][which][:, None]
        over = (s["fold"][which] + s["down"][which] > 0.3)[:, None] & (np.arange(pieces + 1) >= (1 if p.habit == "foot" else knee))
        line[..., 2] = np.where(over, np.maximum(line[..., 2], np.minimum(low, line[:, :1, 2] + 50.0)), line[..., 2])
        return line, knee

    def _on(self, s: dict, which: np.ndarray, who: np.ndarray, share: np.ndarray, knee: int, pieces: int) -> np.ndarray:
        """The number of a point at a ``share`` of the height, as a share of the points of the line."""
        k = s["fold_at"][which][who]
        return np.where(share < k, share / k * knee, knee + (share - k) / (1.0 - k) * (pieces - knee)) / pieces

    def _dry(self, s: dict, which: np.ndarray, share: np.ndarray) -> np.ndarray:
        """How far tissue at a ``share`` of the height has dried, 0 green to 1 straw. It begins low on the shoot."""
        p = self.p
        span = p.wither_until - p.wither_from
        start = p.wither_from + 0.55 * span * share + 0.35 * span * (s["late"][which] - 0.3)
        return np.maximum(ramp(s["time"], start, start + 0.45 * span), 0.9 * (1.0 - ramp(share + 0.10 * s["tone"][which], 0.14, 0.24)) * ramp(s["time"], 0.50, 0.62) if p.habit == "stem" else 0.0)

    def _green(self, s: dict, which: np.ndarray, share: np.ndarray, dry: np.ndarray) -> np.ndarray:
        p = self.p
        young = 1.0 - ramp(s["grown"][which], 0.45, 1.0)
        color = blend(rgb(p.color), rgb(p.color_young), np.broadcast_to(np.reshape(young, young.shape + (1,) * (dry.ndim - 1)), dry.shape))
        color = blend(blend(color, rgb(p.color_turning), ramp(dry, 0.05, 0.5)), rgb(p.color_dry), ramp(dry, 0.40, 1.0))
        tone = s["tone"][which].reshape(young.shape + (1,) * (dry.ndim - 1))
        old = ramp(s["time"] + 0.36 * (tone - 0.5), 0.84, 1.6)             # straw grays in rain and frost, some of it before the rest
        return blend(color, np.array([0.30, 0.27, 0.22]), 0.55 * old * ramp(dry, 0.5, 1.0))

    # ------------------------------------------------------------------------------- leaves
    def _leaves(self, s: dict, which: np.ndarray, line: np.ndarray, knee: int, pieces: int, cols: int, bend: np.ndarray, wide: np.ndarray) -> Surface | None:
        p, seed = self.p, self.seed
        n, m = len(which), p.leaves
        who, k = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
        stem = which[who]
        ids = s["at"].ids[stem] * 64 + k
        draw = lambda j, ids=ids: self._draw(ids, 40 + j, s["year"])
        foot = p.habit == "foot"
        order = (k + 0.5) / m
        share = p.leaf_from + (p.leaf_until - p.leaf_from) * (k + 0.5 + 0.5 * (draw(0) - 0.5)) / m
        # upper leaves unroll last
        out = ramp(s["grown"][stem], 0.02 + 0.50 * order, 0.42 + 0.58 * order)
        dry = self._dry(s, stem, share if not foot else 0.25 + 0.5 * order)
        # most blades of a reed are on the ground by the middle of winter, the low ones first; leaves from the foot only rot away
        falls = 0.84 + 0.13 * order + 0.24 * draw(1) if not foot else 0.88 + 0.55 * draw(1)
        kept = 1.0 - ramp(p.leaf_fall - draw(2), -0.02, 0.02) * ramp(s["time"], falls, falls + 0.03)
        tall = s["tall"][stem]
        drowned = ramp(share * tall - np.maximum(s["at"].depth[stem], 0.0), -0.02, 0.06) if not foot else 1.0
        size = tall / max(p.height, 1e-6)
        long = p.leaf_length * (0.72 + 0.5 * draw(3)) * np.minimum(size, 1.25) * out * kept * drowned * s["fade"][stem]
        if not foot:
            long = long * np.interp(order, [0.0, 0.35, 0.75, 1.0], [0.62, 1.0, 1.0, 0.55])
        else:                                                              # the inner leaves are the youngest and stand highest in the end
            long = long * (0.80 + 0.28 * np.sin(np.pi * np.clip(0.15 + 0.8 * order, 0.0, 1.0)))
        seen = long > 0.012
        if not seen.any():
            return None
        who, stem, ids, order, share, dry, long = (v[seen] for v in (who, stem, ids, order, share, dry, long))
        base, d = strips.at_share(line, self._on(s, which, who, share, knee, line.shape[1] - 1), who)
        # leaves stand in two rows, left and right of the stem, until the wind has turned them
        around = s["toward"][stem] * 3.7 + np.pi * (k[seen] % 2) + 1.1 * (draw(4)[seen] - 0.5)
        wind = breeze.heading(p)
        ex, ey = np.cos(around), np.sin(around)
        ex, ey = ex + p.one_sided * 1.6 * (wind[0] - ex), ey + p.one_sided * 1.6 * (wind[1] - ey)
        size_ = np.maximum(np.hypot(ex, ey), 1e-6)
        ex, ey = ex / size_, ey / size_
        q = (np.arange(pieces) + 0.5) / pieces
        limp = ramp(dry, 0.4, 1.0)
        start = np.radians(p.leaf_angle) * (0.55 + 0.9 * draw(5)[seen])
        if foot:                                                           # outer leaves lean out farther
            start = start * (1.35 - 0.95 * order)
        a = start[:, None] + np.radians(p.arch) * ((0.45 + 1.1 * draw(6)[seen]) * (1.0 + 0.5 * limp))[:, None] * q[None] ** p.arch_late
        # dry leaves break, those of a bulrush halfway up
        storm = 0.84 + 0.45 * draw(7)[seen]
        kink = ramp((1.35 * p.breaking if foot else 0.5) - draw(8)[seen], -0.02, 0.02) * ramp(s["time"], storm, storm + 0.03)
        kink_at = 0.22 + 0.5 * draw(9)[seen]
        a = a + (np.radians(60.0 + 75.0 * draw(10)[seen]) * kink)[:, None] * ramp(q[None], kink_at[:, None], kink_at[:, None] + 0.10)
        a = np.minimum(a, np.radians(168.0))
        turn = tilt(unit(d + [0.0, 0.0, 1e-4]))
        local = np.stack([np.sin(a) * ex[:, None], np.sin(a) * ey[:, None], np.cos(a)], -1)
        way = np.einsum("nij,nkj->nki", turn, local)
        way = strips.lean(way, -UP, (0.9 * (s["fold"][stem] > 0.3) + 0.25 * limp)[:, None] * q)
        way = strips.lean(way, wind, grass_wind.TIP_TURN * bend[who][:, None] * (0.25 + 0.95 * q))
        leaf = strips.walk(base, way, long)
        floor = np.maximum(s["at"].floor[stem], s["at"].level[stem])[:, None]
        rest = floor + 0.006 + 0.03 * draw(11)[seen][:, None]
        leaf[:, 1:, 2] = np.where(leaf[:, 1:, 2] > rest, leaf[:, 1:, 2], np.where((base[:, 2] > floor[:, 0])[:, None], rest, leaf[:, 1:, 2]))
        r = np.linspace(0.0, 1.0, pieces + 1)
        full = p.taper
        outline = np.interp(r, [0.0, 0.10, max(full, 0.12), full + 0.45 * (1.0 - full), full + 0.8 * (1.0 - full), 1.0], [0.55, 0.88, 1.0, 0.76, 0.36, 0.015]) if not foot \
            else np.interp(r, [0.0, 0.05, full, full + 0.6 * (1.0 - full), 1.0], [1.15, 1.0, 0.96, 0.60, 0.02])
        half = 0.5 * p.leaf_width * np.sqrt(np.minimum(long / p.leaf_length, 1.0))[:, None] * (0.8 + 0.4 * draw(12)[seen])[:, None] * outline * (1.0 - 0.35 * limp)[:, None] * wide[who][:, None]
        side = np.einsum("nij,nj->ni", turn, np.stack([-ey, ex, 0.0 * ex], -1))[:, None]
        spin = (np.radians(p.twist) * (2.0 * draw(13)[seen] - 1.0) * (1.0 + 1.6 * limp))[:, None] * r ** 1.2 + 0.35 * (draw(14)[seen] - 0.5)[:, None]
        along = strips.tangents(leaf)
        side = strips.square(side, along)
        side = np.cos(spin)[..., None] * side + np.sin(spin)[..., None] * np.cross(along, side)
        # a leaf dries from its tip
        row = ramp(1.7 * dry[:, None] - 0.7 * (1.0 - r), 0.0, 1.0)
        tip = ramp(r, 0.86, 1.0) * ramp(s["time"], 0.45, 0.75) * (draw(15)[seen] < 0.6)[:, None]
        row = np.maximum(row, 0.8 * tip)
        color = self._green(s, stem, share, row) * (0.80 + 0.22 * s["tone"][stem] + 0.18 * draw(16)[seen])[:, None, None]
        color = color * np.interp(r, [0.0, 0.15, 1.0], [0.85, 1.0, 1.04])[None, :, None]
        return strips.ribbons("stand", "tissue", leaf, side, half, cols, p.fold * (1.0 - 0.3 * limp), {"gs_color": color, "gs_dead": ramp(row, 0.3, 1.0)}, ids)

    # ---------------------------------------------------------------------- what a form offers
    def claims(self) -> tuple:
        """Where its shoots stand and how dense it is at most, for the stands that come after it."""
        at = self.sets[1]["at"] if len(self.sets[1]["at"]) > len(self.sets[0]["at"]) else self.sets[0]["at"]
        return at.x, at.y, self.p.density

    def bounds(self) -> np.ndarray:
        lows, highs = [], []
        for s in self.sets:
            at = s["at"]
            if len(at):
                top = np.where(s["down"] > 1.0, 0.1, s["tall"] * (0.04 + 0.96 * s["grown"]))
                lows.append([at.x.min(), at.y.min(), np.maximum(at.floor, at.level).min()])
                highs.append([at.x.max(), at.y.max(), (at.floor + top).max()])
        if not lows:
            return np.array([[-0.05, -0.05, 0.0], [0.05, 0.05, 0.02]])
        low, high = np.min(lows, axis=0), np.max(highs, axis=0)
        return np.stack([low, np.maximum(high, low + 0.01)])

    def facts(self) -> dict:
        low, high = self.bounds()
        new = self.sets[1]
        seen = np.concatenate([np.where(s["down"] > 1.0, 0.0, s["tall"] * (0.04 + 0.96 * s["grown"]) - np.maximum(s["at"].depth, 0.0) * (s["at"].depth < 50.0)) for s in self.sets])
        out = {"height_m": round(float(seen.max(initial=0.0)), 3), "width_m": round(float(max(high[:2] - low[:2])), 3), "shoots": len(new["at"]), "shoots_of_last_year": len(self.sets[0]["at"])}
        deep = np.concatenate([s["at"].depth for s in self.sets])
        if len(deep) and deep.min() > -50.0:
            out["water_m"] = [round(float(deep.min()), 2), round(float(deep.max()), 2)]
        return out

    def parts(self, eyes: Eyes) -> list:
        p, seed = self.p, self.seed
        blades, tops = [], {"plume": [], "spike": []}
        rate = grass_wind.swing_rate(p.height, 0.9)
        for s in self.sets:
            at = s["at"]
            if not len(at):
                continue
            middle = np.stack([at.x, at.y, at.floor + 0.6 * s["tall"] * s["grown"]], -1)
            grain = eyes.grain(middle, 0.3 * np.minimum(s["tall"], 1.0))
            bend = breeze.bends(p, at.x + self.place.origin[0], at.y + self.place.origin[1], at.ids, rate, seed, eyes.points[0, :2] + self.place.origin[:2])
            share = np.clip(THIN / grain, 0.10, 1.0)
            kept = share > chance(at.ids, 730, seed)
            under = 0.0
            for upto, stem_pieces, leaf_pieces, sides, cols in LEVELS:
                which = np.nonzero(kept & (grain >= under) & (grain < upto))[0]
                under = upto
                if not len(which):
                    continue
                wide = share[which] ** -0.9
                line, knee = self._stems(s, which, stem_pieces, bend[which])
                leaves = self._leaves(s, which, line, knee, leaf_pieces, cols, bend[which], wide)
                if leaves is not None:
                    blades.append(leaves)
                blades.append(self._stalks(s, which, line, knee, sides, wide))
                if p.head != "none":
                    self._heads(s, which, line, wide, grain[which], tops)
        out = [Surface.join(blades, "stand")] if blades else []
        if tops["spike"]:
            out.append(Surface.join(tops["spike"], "spikes"))
        if tops["plume"]:
            out.append(self._plumes(tops["plume"]))
        return out

    def _stalks(self, s: dict, which: np.ndarray, line: np.ndarray, knee: int, sides: int, wide: np.ndarray) -> Surface:
        p = self.p
        k = line.shape[1]
        t = np.linspace(0.0, 1.0, k)
        if p.habit == "foot":                                              # without a flower there is only the sheaf of leaf feet
            top = 0.16 + 0.84 * s["head"][which][:, None]
            pick = (t[None] * top) * (k - 1)
            j = np.minimum(pick.astype(np.int64), k - 2)
            row = np.arange(len(which))[:, None]
            line = line[row, j] * (1.0 - pick + j)[..., None] + line[row, j + 1] * (pick - j)[..., None]
            radius = p.stem_radius * np.interp(t[None] * top, [0.0, 0.10, 0.22, 1.0], [1.0, 0.75, 0.42, 0.26])
        else:
            radius = p.stem_radius * np.interp(t, [0.0, 0.5, 0.85, 1.0], [1.0, 0.86, 0.55, 0.12])[None] * np.ones((len(which), 1))
        radius = radius * np.sqrt(np.clip(s["tall"][which] / p.height, 0.05, 1.3))[:, None] * (0.8 + 0.4 * s["tone"][which])[:, None] * wide[:, None] * np.where(s["fade"][which] > 0.0, s["fade"][which], 0.02)[:, None]
        dry = np.stack([self._dry(s, which, np.full(len(which), 0.15 + 0.85 * v)) for v in t], 1)
        color = self._green(s, which, t, dry) * (0.86 + 0.25 * s["tone"][which])[:, None, None]
        return strips.tubes("stand", "tissue", line, radius, sides, {"gs_color": color, "gs_dead": np.maximum(ramp(dry, 0.3, 1.0), 0.5)}, salt=s["at"].ids[which])

    # ------------------------------------------------------------------------------- heads
    def _heads(self, s: dict, which: np.ndarray, line: np.ndarray, wide: np.ndarray, grain: np.ndarray, tops: dict) -> None:
        """The plumes or spikes of the shoots ``which``, put into ``tops``."""
        p, time = self.p, s["time"]
        late = 0.20 * (s["late"][which] - 0.5)
        size = s["head"][which] * ramp(time, p.head_from + late, p.head_from + late + 0.16) * ramp(s["grown"][which], 0.55, 0.95) * s["fade"][which] * np.clip(s["tall"][which] / p.height, 0.3, 1.15)
        seen = size > 0.02
        if not seen.any():
            return
        which, size, wide, grain, line = which[seen], size[seen], wide[seen], grain[seen], line[seen]
        end, way = line[:, -1], unit(line[:, -1] - line[:, -2])
        ripe = ramp(time + late[seen], p.head_from + 0.10, p.head_ripe)
        if p.head == "plume":
            old = ramp(time, 1.0, 1.5)                                     # seeds and hairs blow away
            color = blend(blend(rgb(p.head_color), rgb(p.head_old), ripe), np.array([0.26, 0.22, 0.17]), 0.6 * old)
            lee = unit(breeze.heading(p) * (0.4 + p.one_sided) + np.stack([np.cos(s["toward"][which]), np.sin(s["toward"][which]), 0.0 * size], -1))
            turn = frames(way, lee)
            tops["plume"].append({"at": end - way * (0.06 * p.head_length * size)[:, None], "turn": turn, "scale": p.head_length * size * (0.75 + 0.5 * s["ahead"][which]) * np.sqrt(wide), "color": color * (0.85 + 0.3 * s["tone"][which])[:, None],
                                  "thin": np.full(len(size), 1.0 - 0.35 * old), "ids": s["at"].ids[which], "grain": grain})
            return
        burst = ramp(time, 0.93 + 0.30 * s["ahead"][which], 1.10 + 0.34 * s["ahead"][which])
        pollen = ramp(time, 0.44, 0.47) * (1.0 - ramp(time, 0.50, 0.55))
        tops["spike"].append(heads.spikes(end, way, size, burst, ripe, pollen, p, grain, wide, s["at"].ids[which] + 7 * s["year"]))

    def _plumes(self, found: list) -> Scatter:
        a = {k: np.concatenate([f[k] for f in found]) for k in found[0]}
        fine = heads.level_of(a["grain"])
        pick = fine * heads.PLUMES + np.minimum((chance(a["ids"], 741, self.seed) * heads.PLUMES).astype(np.int64), heads.PLUMES - 1)
        scale = a["scale"][:, None] * np.stack([a["thin"], a["thin"], np.ones(len(a["thin"]))], -1)
        return Scatter("plumes", "plumes", heads.plumes(), a["at"], a["turn"], scale, pick, {"gs_tint": a["color"]})


def grow(p: ReedsParams, moment: Moment, seed: int, place: Place) -> Reeds:
    return Reeds(p, moment, seed, place)
