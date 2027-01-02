"""Ferns: male fern, whose fronds stand in a funnel around one crown, and bracken, whose root creeps and sends up fronds one by one. Pure NumPy.

A frond is a stalk with feathers to both sides. Those of a male fern carry lobes; those of bracken carry feathers again, and these the lobes. In spring
a frond is a coil that unrolls from below while it grows, with its feathers folded in. In autumn it dries, curls and sinks, and lies on the ground
until the next ones have grown over it, so two years of fronds are drawn, as in reeds.py.

The stalks follow curves of their own. Near the camera each feather is one of a few dozen shapes with real lobes, and from farther away one flat
leaf; where it sits, how long it is, how it hangs and what color it has is its own in both cases."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ground import grass_wind
from ..paramset import P
from . import breeze, stand, strips
from .breeze import BreezeParams
from .forms import Moment, Place, ramp
from .parts import UP, Eyes, Scatter, Surface, chance, frames, unit
from .tissue import blend, rgb

#: pixel size in meters up to which a level is used: lobes with teeth, plain lobes, flat leaves, and the same for fewer fronds
NEAR, MIDDLE, THIN = 0.0009, 0.0034, 0.012
#: pairs of lobes of the feathers that are kept as shapes, and how many of each there are
SIZES, KINDS = (24, 16, 10, 6), 5


@dataclass
class FernParams(BreezeParams):
    # --------------------------------------------------------------- plant
    habit: str = P("crown", doc="How fronds stand: crown (a funnel around one point, as in male fern) or creeping (one by one, as in bracken).", group="plant", choices=("crown", "creeping"))
    fronds: int = P(13, 1, 60, "Fronds of a grown crown.", "plant")
    crowns: int = P(1, 1, 12, "Crowns of an old plant, side by side.", "plant")
    spread: float = P(0.30, 0.0, 30.0, "Radius in meters of a creeping plant that has finished spreading, or of a group of crowns.", "plant")
    creep: float = P(0.02, 0.0, 3.0, "Meters a year by which it widens.", "plant")
    density: float = P(9.0, 0.1, 60.0, "Fronds of a creeping plant on a square meter where it is thickest.", "plant")
    grown: float = P(6.0, 0.5, 30.0, "Years until its fronds have their full length.", "plant")
    most: int = P(20000, 1, 200000, "No more fronds than this.", "plant")

    # --------------------------------------------------------------- frond
    length: float = P(0.95, 0.02, 5.0, "Length in meters of a grown frond, with its stalk.", "frond")
    length_spread: float = P(0.22, 0.0, 0.8, "How unequal they are.", "frond")
    stalk: float = P(0.20, 0.0, 0.9, "Share of it that is bare stalk.", "frond")
    stalk_radius: float = P(0.0034, 0.0002, 0.05, "Radius in meters of the stalk at its foot.", "frond")
    scales: float = P(1.0, 0.0, 1.0, "Brown scales on the stalk and on the coils, as male fern has.", "frond")
    rise: float = P(66.0, 0.0, 90.0, "Degrees over the horizon at which a frond leaves the ground.", "frond")
    arch: float = P(64.0, 0.0, 180.0, "Degrees by which it bends over on its way to the tip.", "frond")
    arch_from: float = P(0.10, 0.0, 0.9, "Where the bend begins, as a share of its length.", "frond")
    division: int = P(1, 1, 2, "1 for feathers with lobes, 2 for feathers that carry feathers with lobes.", "frond")
    pairs: int = P(30, 2, 80, "Pairs of feathers.", "frond")
    pinna_length: float = P(0.145, 0.01, 1.0, "Length of the longest feathers, as a share of the frond.", "frond")
    pinna_angle: float = P(74.0, 10.0, 90.0, "Degrees between a feather and the stalk.", "frond")
    widest: float = P(0.48, 0.0, 0.9, "Where the longest feathers are, from the lowest (0) to the tip. 0 gives a triangle, 0.5 a lance.", "frond")
    droop: float = P(16.0, 0.0, 90.0, "Degrees by which feathers hang.", "frond")
    lobes: int = P(20, 2, 24, "Pairs of lobes of the longest feathers that carry lobes.", "frond")
    lobe_shape: float = P(0.44, 0.1, 0.8, "Width of a lobe against its length.", "frond")

    # ---------------------------------------------------------------- year
    unroll_from: float = P(0.27, 0.0, 1.0, "Time of year at which the first fronds come up, 0 to 1.", "year")
    unroll_until: float = P(0.37, 0.0, 1.0, "Time at which the last ones do.", "year")
    unroll_time: float = P(0.11, 0.01, 0.6, "How long one takes to unroll, in years.", "year")
    turn_from: float = P(0.84, 0.0, 1.5, "Time at which fronds begin to turn yellow.", "year")
    turn_until: float = P(0.98, 0.0, 1.5, "Time at which all have.", "year")
    dry_from: float = P(0.90, 0.0, 1.8, "Time at which the first are brown.", "year")
    dry_until: float = P(1.10, 0.0, 1.8, "Time at which all are.", "year")
    fall_from: float = P(0.92, 0.0, 1.9, "Time at which fronds begin to sink to the ground.", "year")
    fall_until: float = P(1.16, 0.0, 1.9, "Time at which all lie.", "year")
    gone_from: float = P(1.36, 0.0, 1.95, "Time at which last year's fronds begin to fall to dust: 1.4 is May of the next year.", "year")
    gone_until: float = P(1.70, 0.0, 1.95, "Time at which nothing is left of them.", "year")

    # --------------------------------------------------------------- color
    color: str = P("#4c6c32", doc="Color of a grown frond, as the light it really sends back.", group="color")
    color_young: str = P("#809f4a", doc="Color of a new one.", group="color")
    color_turning: str = P("#9a9050", doc="Color on the way to brown.", group="color")
    color_dry: str = P("#6c5843", doc="Color of a dry one.", group="color")
    color_stalk: str = P("#77803f", doc="Color of the stalk.", group="color")
    translucency: float = P(1.0, 0.0, 2.0, "Light that passes through a frond, against that of an ordinary leaf.", "color")
    gloss: float = P(0.35, 0.0, 1.0, "Shine of a frond.", "color")


class Fern:
    """A grown plant."""

    def __init__(self, p: FernParams, moment: Moment, seed: int, place: Place):
        self.p, self.moment, self.seed, self.place = p, moment, int(seed), place
        year = int(np.floor(moment.age))
        self.part = moment.age - year
        self.sets = [self._set(1.0 + moment.season, year - 1, moment.age - 1.0), self._set(moment.season, year, moment.lived)]
        self.foot = 0.10 * float(ramp(moment.lived, 0.0, p.grown)) if p.habit == "crown" else 0.0

    def _draw(self, ids: np.ndarray, k: int, year: int) -> np.ndarray:
        one = chance(ids, 860 + k + 97 * (year % 4096), self.seed)
        return one if self.part == 0.0 else one + (chance(ids, 860 + k + 97 * ((year + 1) % 4096), self.seed) - one) * float(ramp(self.part, 0.0, 1.0))

    def _set(self, time: float, year: int, lived: float) -> dict:
        """The fronds of one spring, ``time`` years after the January before it."""
        p, seed = self.p, self.seed
        lived = max(lived, 0.0)
        size = float(ramp(lived, -0.3, p.grown))
        if p.habit == "creeping":
            at = stand.spots(self.place, seed, p.density, min(p.spread, 0.08 + p.creep * lived), 0.35, edge=0.5, most=p.most)
            x, y, ids, vigor, order = at.x, at.y, at.ids, at.vigor * at.there ** 2, np.zeros(len(at))
        else:
            crown, slot = np.repeat(np.arange(p.crowns), p.fronds), np.tile(np.arange(p.fronds), p.crowns)
            # side crowns come with the years
            own = ramp(lived - 1.6 * p.grown * crown, 0.0, 0.8 * p.grown) * 0.85 * (crown > 0) + (crown == 0)
            a, r = 2.4 * crown + 6.28 * chance(crown, 861, seed), np.minimum(p.spread, 0.10 + p.creep * lived) * np.sqrt(crown / max(p.crowns, 1)) * (0.8 + 0.4 * chance(crown, 862, seed))
            ids, order = crown * 128 + slot, slot / max(p.fronds, 1)
            vigor = own * ramp(size * 1.15 + 0.16 - order, 0.0, 0.10)
            a2 = 2.399963 * slot
            x, y = r * np.cos(a) * (crown > 0) + 0.022 * size * np.cos(a2), r * np.sin(a) * (crown > 0) + 0.022 * size * np.sin(a2)
        draw = lambda k, ids=ids: self._draw(ids, k, year)
        up = p.unroll_from + (p.unroll_until - p.unroll_from) * np.clip(0.75 * draw(1) + 0.25 * order, 0.0, 1.0)
        open_ = np.clip((time - up) / (p.unroll_time * (0.8 + 0.4 * draw(2))), 0.0, 1.0)
        gone_at = p.gone_from + (p.gone_until - 0.06 - p.gone_from) * draw(3)
        gone = ramp(time, gone_at, gone_at + 0.06)
        long = p.length * size * (1.0 + p.length_spread * (2.0 * draw(4) - 1.0)) * np.sqrt(vigor)
        live = (open_ > 0.0) & (gone < 1.0) & (long > 1e-3)
        which = np.nonzero(live)[0]
        pick = lambda k: draw(k)[which]
        late = pick(5)
        step = lambda first, last, soft, k=0.0: ramp(time, first + (last - first - soft) * np.clip(late + k, 0.0, 1.0), first + (last - first - soft) * np.clip(late + k, 0.0, 1.0) + soft)
        crown = p.habit == "crown"
        azimuth = 2.399963 * (ids % 128) + 6.28 * chance(ids // 128, 863, seed) if crown else 6.2832 * draw(6)
        return {"time": time, "year": year, "ids": ids[which], "x": x[which], "y": y[which], "floor": self.place.floor(x[which], y[which]) if len(which) else np.zeros(0), "long": long[which], "open": open_[which],
                "gone": gone[which], "azimuth": azimuth[which] + (0.5 * (pick(7) - 0.5) if crown else 0.0), "turned": step(p.turn_from, p.turn_until, 0.45 * (p.turn_until - p.turn_from)), "dry": step(p.dry_from, p.dry_until, 0.4 * (p.dry_until - p.dry_from)),
                "down": step(p.fall_from, p.fall_until, 0.35 * (p.fall_until - p.fall_from), 0.3 * (pick(8) - 0.5)), "order": order[which], "tone": pick(9), "lean": pick(10), "bend": pick(11), "side": pick(12) - 0.5, "lie": pick(13)}

    # ------------------------------------------------------------------------------- stalks
    def _stalks(self, s: dict, which: np.ndarray, pieces: int, bend: np.ndarray) -> np.ndarray:
        """Lines along the stalks of the fronds ``which``, with the coil at the tip of those that still unroll."""
        p = self.p
        n, t = len(which), (np.arange(pieces) + 0.5) / pieces
        get = lambda k: s[k][which][:, None]
        rise = np.radians(p.rise) + (0.28 * (0.5 - get("order")) * -1.0 + 0.22 * (get("lean") - 0.5) if p.habit == "crown" else -0.30 * get("lean") ** 2)
        bow = np.radians(p.arch) * (0.65 + 0.7 * get("bend"))
        over = np.clip((t[None] - p.arch_from) / (1.0 - p.arch_from), 0.0, 1.0)
        if p.habit == "creeping":                                          # the blade turns over at its foot and then is almost flat
            curve = 0.60 * ramp(t[None], 0.75 * p.arch_from, p.stalk + 0.14) + 0.40 * over ** 1.3
        else:
            curve = over ** 1.15
        e = rise - bow * curve * (0.35 + 0.65 * get("open"))
        # the coil: what has not unrolled yet turns two or three times toward the middle of the plant
        free = 0.16 + 0.84 * get("open") ** 0.8
        rolled = np.maximum(t[None] - free, 0.0) / np.maximum(1.0 - free, 0.05)
        turns = 2.0 * np.pi * (2.4 * ramp(1.0 - get("open"), 0.02, 0.55))
        e = e + turns * (rolled + 0.9 * rolled ** 2) / 1.9 * 1.9
        down = get("down")
        lying = np.radians(4.0) + np.radians(18.0) * (get("lie") - 0.5) * (1.0 - t[None]) - np.radians(10.0) * t[None] * get("bend")
        e = e * (1.0 - down) + lying * down
        a = get("azimuth") + 0.5 * get("side") * t[None] + 1.1 * get("side") * down * t[None]
        way = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
        way = strips.lean(way, breeze.heading(p), 0.9 * bend[:, None] * t[None] * (1.0 - down))
        grow = get("open") ** 0.7
        length = s["long"][which][:, None] * (0.10 + 0.90 * grow) / pieces * np.where(rolled > 0.0, 0.35 + 0.4 * get("open"), 1.0)
        foot = np.stack([s["x"][which], s["y"][which], s["floor"][which] - 0.01], -1)
        line = strips.walk(foot, way, length * np.ones((n, pieces)))
        ground = self.place.floor(line[..., 0].ravel(), line[..., 1].ravel()).reshape(line.shape[:2])
        rest = ground + 0.012 + (0.02 + 0.10 * s["lie"][which][:, None]) * down * np.sin(np.pi * np.linspace(0.0, 1.0, pieces + 1))[None]
        line[:, 1:, 2] = np.maximum(line[:, 1:, 2], rest[:, 1:])
        return line

    def _color(self, turned: np.ndarray, dry: np.ndarray, young: np.ndarray, tone: np.ndarray) -> np.ndarray:
        p = self.p
        color = blend(rgb(p.color), rgb(p.color_young), young)
        dead = blend(rgb(p.color_dry), np.array([0.145, 0.110, 0.080]), 0.7 * self.weathered)
        color = blend(blend(color, rgb(p.color_turning), turned), dead, dry)
        return color * (0.78 + 0.44 * tone)[..., None]

    # ------------------------------------------------------------------------------- feathers
    def _feathers(self, line: np.ndarray, up: np.ndarray, long: np.ndarray, pairs: int, first: float, widest: float, angle: float, droop: np.ndarray, ids: np.ndarray, year: int, salt: int, tip: float = 0.04):
        """Feathers on both sides of the lines. ``up`` (n, k, 3) is the upper side, ``long`` (n,) the length of the longest. Comes back as the number of
        the line, the share of it, the foot, the direction, the upper side, the length, and a number of its own for each."""
        n, k = line.shape[:2]
        who = np.repeat(np.arange(n), 2 * pairs)
        j, hand = np.tile(np.repeat(np.arange(pairs), 2), n), np.tile([1.0, -1.0], n * pairs)
        number = ids[who] * 256 + 2 * j + (hand > 0)
        draw = lambda m: self._draw(number, salt + m, year)
        # they stand closer toward the tip
        q = (j + 0.5 + 0.18 * hand + 0.25 * (draw(0) - 0.5)) / pairs
        share = first + (1.0 - first) * (1.0 - (1.0 - np.clip(q, 0.0, 1.0)) ** 1.25)
        r = (share - first) / (1.0 - first)
        outline = np.where(r < widest, 0.42 + 0.58 * np.sin(0.5 * np.pi * np.clip(r / max(widest, 1e-3), 0.0, 1.0)), 1.0 - (np.clip((r - widest) / (1.0 - widest), 0.0, 1.0)) ** (1.45 if widest > 0.2 else 1.0))
        size = long[who] * np.maximum(outline, tip) * (0.90 + 0.20 * draw(1))
        foot, way = strips.at_share(line, share, who)
        t = share * (k - 1)
        row = np.minimum(t.astype(np.int64), k - 2)
        top = strips.square(up[who, row] * (1.0 - t + row)[:, None] + up[who, row + 1] * (t - row)[:, None], way)
        side = np.cross(top, way) * hand[:, None]
        a = np.radians(angle) * (1.08 - 0.42 * r ** 2) + 0.20 * (draw(2) - 0.5)
        out = np.cos(a)[:, None] * way + np.sin(a)[:, None] * side + (0.12 - 0.30 * draw(3))[:, None] * top
        out = strips.lean(unit(out), -UP, droop[who] * (0.5 + draw(4)))
        return who, share, foot, out, strips.square(top + 0.35 * (draw(5) - 0.5)[:, None] * way, out), size, number

    # ---------------------------------------------------------------------- what a form offers
    def bounds(self) -> np.ndarray:
        lows, highs = [], []
        for s in self.sets:
            if len(s["ids"]):
                line = self._stalks(s, np.arange(len(s["ids"])), 8, np.zeros(len(s["ids"])))
                lows.append(line.min((0, 1))), highs.append(line.max((0, 1)))
        if not lows:
            return np.array([[-0.03, -0.03, 0.0], [0.03, 0.03, 0.02]])
        low, high = np.min(lows, axis=0), np.max(highs, axis=0)
        return np.stack([low, np.maximum(high, low + 0.01)])

    def facts(self) -> dict:
        low, high = self.bounds()
        alive = [len(s["ids"]) for s in self.sets]
        height = max((float((self._stalks(s, np.arange(len(s["ids"])), 8, np.zeros(len(s["ids"])))[..., 2].max(1) - s["floor"]).max()) for s in self.sets if len(s["ids"])), default=0.0)
        return {"height_m": round(height, 3), "width_m": round(float(max(high[:2] - low[:2])), 3), "fronds": alive[1], "fronds_of_last_year": alive[0]}

    def parts(self, eyes: Eyes) -> list:
        p, seed = self.p, self.seed
        surfaces, leaves = [], []
        rate = grass_wind.swing_rate(max(p.length, 0.3), 0.9)
        for s in self.sets:
            if not len(s["ids"]):
                continue
            middle = np.stack([s["x"], s["y"], s["floor"] + 0.4 * s["long"] * (1.0 - s["down"])], -1)
            grain = eyes.grain(middle, 0.45 * s["long"])
            bend = breeze.bends(p, s["x"] + self.place.origin[0], s["y"] + self.place.origin[1], s["ids"], rate, seed, eyes.points[0, :2] + self.place.origin[:2])
            share = np.clip(THIN / grain, 0.12, 1.0)
            kept = share > chance(s["ids"], 864, seed)
            under = 0.0
            for level, upto in enumerate((NEAR, MIDDLE, THIN, np.inf)):
                which = np.nonzero(kept & (grain >= under) & (grain < upto))[0]
                under = upto
                if len(which):
                    self._draw_fronds(s, which, level, bend[which], share[which] ** -0.5, surfaces, leaves)
        out = [Surface.join(surfaces, "fronds")] if surfaces else []
        if leaves:
            out.append(self._instances(leaves))
        return out

    def _draw_fronds(self, s: dict, which: np.ndarray, level: int, bend: np.ndarray, wide: np.ndarray, surfaces: list, leaves: list) -> None:
        p = self.p
        self.weathered = float(ramp(s["time"], 0.95, 1.40))                # rust fades to gray brown by the next summer
        rolling = bool((s["open"][which] < 1.0).any())
        pieces = ((56, 36, 20, 12) if rolling else (26, 18, 10, 7))[level]
        line = self._stalks(s, which, pieces, bend)
        n, t = len(which), np.linspace(0.0, 1.0, pieces + 1)
        get = lambda k: s[k][which]
        young = 1.0 - ramp(get("open"), 0.55, 1.0)
        thick = p.stalk_radius * np.sqrt(np.clip(get("long") / p.length, 0.02, 1.4)) * (0.8 + 0.4 * get("tone")) * np.where(get("gone") < 1.0, 1.0, 0.0) * (1.0 - 0.9 * get("gone")) * wide
        radius = thick[:, None] * np.interp(t, [0.0, 0.1, 0.5, 1.0], [1.25, 1.0, 0.62, 0.14])[None] * (1.0 + 0.5 * young)[:, None]
        stalk = blend(blend(rgb(p.color_stalk), rgb(p.color_turning), 0.6 * get("turned")), 0.8 * blend(rgb(p.color_dry), np.array([0.145, 0.110, 0.080]), 0.7 * self.weathered), get("dry")) * (0.8 + 0.4 * get("tone"))[:, None]
        brown = p.scales * np.clip(1.0 - t / max(0.9 * p.stalk, 0.02), 0.0, 1.0)[None] + p.scales * 0.8 * young[:, None]
        stalk = blend(np.repeat(stalk[:, None], pieces + 1, 1), rgb("#6f5740"), np.clip(brown, 0.0, 0.85))
        surfaces.append(strips.tubes("fronds", "tissue", line, radius, (7, 5, 3, 3)[level], {"gs_color": stalk, "gs_dead": np.maximum(0.3, get("dry"))[:, None] * np.ones((n, pieces + 1))}, salt=s["ids"][which]))
        if p.scales > 0.0 and level == 0:
            surfaces.append(self._scales(s, which, line, radius, young))
        # the upper side looks to the middle of the plant, so that the funnel is open above
        way = strips.tangents(line)
        a = get("azimuth")
        across = np.stack([-np.sin(a), np.cos(a), 0.0 * a], -1)[:, None]
        tipped = np.radians(50.0) * get("side") * (1.0 + get("down"))
        up = np.cross(way, np.broadcast_to(across, way.shape))
        up = strips.square(np.cos(tipped)[:, None, None] * up + np.sin(tipped)[:, None, None] * across, way)
        up = np.where((up[..., 2:] < 0.0) & (get("down") > 0.5)[:, None, None], -up, up)
        ids = s["ids"][which] * 1024 + 7
        limp = np.radians(p.droop) * (1.0 + 2.6 * get("dry") * (1.0 - get("down")))
        pairs = p.pairs
        who, share, foot, out, top, size, number = self._feathers(line, up, p.pinna_length * get("long"), pairs, p.stalk, p.widest, p.pinna_angle, limp, ids, s["year"], 20)
        # feathers open behind the coil, from below
        opened = ramp(0.16 + 1.30 * get("open")[who] - share, 0.0, 0.30)
        left = ramp(1.25 * get("gone")[who] - 0.25 * self._draw(number, 27, s["year"]), 0.3, 1.0)
        size = size * (0.06 + 0.94 * opened) * (0.35 + 0.65 * get("open")[who] ** 0.5) * (1.0 - left)
        fold = 1.0 - opened                                                # and lie along the stalk until then
        out = unit(out * (1.0 - 0.75 * fold)[:, None] + 0.75 * fold[:, None] * strips.at_share(line, share, who)[1])
        top = strips.square(top, out)
        dry, turned = get("dry")[who], get("turned")[who]
        tone = 0.55 * get("tone")[who] + 0.45 * self._draw(number, 28, s["year"])
        # brown begins at the tips and in single feathers
        early = self._draw(number, 29, s["year"])
        dry = np.clip(1.5 * dry - 0.5 * (1.0 - share) * early, 0.0, 1.0)
        turned = np.clip(1.6 * turned - 0.6 * early, 0.0, 1.0)
        young = young[who]
        if p.division == 2:
            seen = np.nonzero(size > 0.01)[0]
            who, foot, out, top, size, number, dry, turned, tone, young = (v[seen] for v in (who, foot, out, top, size, number, dry, turned, tone, young))
            parts = (8, 6, 4, 3)[level]
            q = (np.arange(parts) + 0.5) / parts
            flat = strips.square(top, out)
            # a feather of bracken lies almost level and its tip hangs and looks forward
            way2 = np.repeat(out[:, None], parts, 1)
            forward = strips.at_share(line, share[seen], who)[1]
            way2 = strips.lean(way2, -UP, (0.35 + 0.9 * self._draw(number, 30, s["year"]))[:, None] * np.radians(p.droop) * q[None] * (1.0 + 1.5 * dry[:, None] * (1.0 - get("down")[who][:, None])))
            way2 = unit(way2 + forward[:, None] * (0.45 * q[None] ** 1.5)[..., None])
            ribs = strips.walk(foot, way2, size)
            if (get("down") > 0.0).any():
                ground = self.place.floor(ribs[..., 0].ravel(), ribs[..., 1].ravel()).reshape(ribs.shape[:2]) + 0.008
                ribs[..., 2] = np.maximum(ribs[..., 2], ground)
            tangent = strips.tangents(ribs)
            upper = strips.square(np.repeat((0.4 * flat + 0.6 * UP)[:, None], parts + 1, 1), tangent)
            hue = self._color(turned, dry, young, tone)
            surfaces.append(strips.tubes("fronds", "tissue", ribs, 0.0011 * np.sqrt(np.clip(size / 0.3, 0.02, 2.0))[:, None] * wide[who][:, None] * np.linspace(1.3, 0.3, parts + 1)[None], 3, {"gs_color": 1.15 * hue, "gs_dead": dry}, salt=number))
            count = max(int(0.95 * p.lobes), 3)
            who2, share2, foot, out, top, long2, number = self._feathers(ribs, upper, 0.24 * size ** 0.85 * 0.35 ** 0.15, count, 0.04, 0.0, 66.0, np.radians(10.0) * np.ones(len(size)), number, s["year"], 31, 0.05)
            dry, turned, young, wide = dry[who2], turned[who2], young[who2], wide[who][who2]
            tone = 0.6 * tone[who2] + 0.4 * self._draw(number, 40, s["year"])
            size = long2
        else:
            wide = wide[who]
        seen = np.nonzero(size > 0.0035)[0]
        if not len(seen):
            return
        foot, out, top, size, number, dry, turned, tone, young, wide = (v[seen] for v in (foot, out, top, size, number, dry, turned, tone, young, wide))
        color = self._color(turned, dry, young, tone)
        if level <= 1:
            leaves.append({"at": foot, "turn": frames(top, out), "size": size, "color": color, "dry": dry, "ids": number, "level": np.full(len(size), level), "coarse": size / (p.pinna_length * p.length if p.division == 1 else 0.24 * p.pinna_length * p.length * 1.1)})
            return
        # one flat leaf with the area of all its lobes
        half = size * (1.15 * p.lobe_shape * 0.5 * 0.42 if p.division == 1 else 0.145) * wide * (1.0 - 0.35 * dry)
        surfaces.append(strips.kites("fronds", "tissue", foot, out, np.cross(top, out), size * np.sqrt(wide), half, 0.30, {"gs_color": 0.94 * color, "gs_dead": ramp(dry, 0.3, 1.0)}))

    def _scales(self, s: dict, which: np.ndarray, line: np.ndarray, radius: np.ndarray, young: np.ndarray) -> Surface:
        """Papery brown scales on the foot of a stalk, and all over one that still unrolls."""
        each = 90
        n, k = len(which), line.shape[1] - 1
        who = np.repeat(np.arange(n), each)
        number = s["ids"][which][who] * 1024 + np.tile(np.arange(each), n)
        c = lambda j: chance(number, 870 + j, self.seed)
        reach = 1.1 * self.p.stalk + (0.95 - 1.1 * self.p.stalk) * young[who]
        share = reach * c(0) ** (1.6 - 0.7 * young[who])
        foot, way = strips.at_share(line, share, who)
        a = 2.0 * np.pi * c(1)
        x = strips.square(np.array([0.31, 0.94, 0.12]), way)
        out = np.cos(a)[:, None] * x + np.sin(a)[:, None] * np.cross(way, x)
        thick = np.array([np.interp(v, np.arange(k + 1), r) for v, r in zip(share * k, radius[who])]) if len(who) < 200000 else radius[who, 0]
        long = (0.006 + 0.010 * c(2)) * np.sqrt(np.clip(s["long"][which][who] / 0.8, 0.02, 1.3)) * (c(4) < self.p.scales)
        d = unit(way * 0.8 + out * (0.4 + 0.9 * c(3))[:, None])
        hair = strips.walk(foot + out * thick[:, None], np.stack([d, unit(d + 0.5 * out - 0.3 * UP)], 1), long)
        return strips.ribbons("fronds", "tissue", hair, np.cross(out, d), (0.12 * long)[:, None] * np.array([1.0, 0.8, 0.05])[None], 2, 0.0, {"gs_color": rgb("#8a6a4a")[None] * (0.6 + 0.7 * c(5))[:, None], "gs_dead": 0.6})

    def _instances(self, found: list) -> Scatter:
        a = {k: np.concatenate([f[k] for f in found]) for k in found[0]}
        want = np.clip(a["coarse"], 0.05, 1.0) * self.p.lobes
        size = np.argmin(np.abs(np.log(want[:, None]) - np.log(np.array(SIZES, float))[None]), axis=1)
        withered = a["dry"] > 0.35 + 0.3 * chance(a["ids"], 880, self.seed)
        kind = np.minimum((chance(a["ids"], 881, self.seed) * KINDS).astype(np.int64), KINDS - 1)
        pick = ((a["level"] * 2 + withered) * len(SIZES) + size) * KINDS + kind
        flat = 1.0 + 0.0 * a["size"]
        scale = a["size"][:, None] * np.stack([flat, 0.9 + 0.2 * chance(a["ids"], 882, self.seed), flat], -1)
        return Scatter("feathers", repr(("feathers", round(self.p.lobe_shape, 4))), _shapes(self.p.lobe_shape), a["at"], a["turn"], scale, pick, {"gs_tint": a["color"], "gs_dry": a["dry"]})


def _shapes(ratio: float) -> list[Surface]:
    return [_feather(ratio, level, bool(withered), pairs, kind) for level in range(2) for withered in range(2) for pairs in SIZES for kind in range(KINDS)]


def _feather(ratio: float, level: int, withered: bool, pairs: int, kind: int) -> Surface:
    """A feather 1 m long that lies along x with its upper side to z, with lobes to both sides."""
    rng = np.random.default_rng([91, pairs, kind, int(withered)])
    parts = 12 if level == 0 else 5
    t = (np.arange(parts) + 0.5) / parts
    drop, aside = np.radians(rng.uniform(4.0, 30.0)), np.radians(rng.uniform(-4.0, 16.0))
    if withered:
        drop, aside = np.radians(rng.uniform(40.0, 190.0)) * rng.choice([1.0, 1.0, -0.8]), np.radians(rng.uniform(-60.0, 60.0))
    e, a = -drop * t ** 1.4, aside * t
    way = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
    rib = strips.walk(np.zeros((1, 3)), way[None], np.ones(1))
    roll = (rng.uniform(-1.6, 1.6) if withered else rng.uniform(-0.25, 0.25)) * np.linspace(0.0, 1.0, parts + 1)
    tangent = strips.tangents(rib)
    up = strips.square(np.stack([0.0 * roll, np.sin(roll), np.cos(roll)], -1)[None], tangent)
    who = np.zeros(2 * pairs, np.int64)
    j, hand = np.repeat(np.arange(pairs), 2), np.tile([1.0, -1.0], pairs)
    share = (j + 0.5 + 0.16 * hand) / (pairs + 0.3)
    foot, d = strips.at_share(rib, share, who)
    row = np.minimum((share * parts).astype(np.int64), parts - 1)
    top = strips.square(up[0, row], d)
    side = np.cross(top, d) * hand[:, None]
    gap = 1.0 / (pairs + 0.3)
    long = gap / ratio * 1.0 * np.interp(share, [0.0, 0.08, 0.35, 0.75, 1.0], [0.86, 1.0, 0.94, 0.58, 0.16]) * rng.uniform(0.92, 1.06, 2 * pairs)
    a = np.radians(76.0 - 26.0 * share) + rng.normal(0.0, 0.05, 2 * pairs)
    out = unit(np.cos(a)[:, None] * d + np.sin(a)[:, None] * side + 0.10 * top)
    pieces = 7 if level == 0 else 2
    q = (np.arange(pieces) + 0.5) / pieces
    hang = (rng.uniform(0.4, 1.9, 2 * pairs) * rng.choice([1.0, 1.0, 1.0, -0.7], 2 * pairs) if withered else rng.uniform(0.15, 0.55, 2 * pairs))[:, None]
    bent = np.repeat(out[:, None], pieces, 1)
    bent = unit(bent * np.cos(hang * q[None])[..., None] - top[:, None] * np.sin(hang * q[None])[..., None] + 0.28 * d[:, None] * (q[None] ** 2)[..., None])
    lobe = strips.walk(foot, bent, long)
    r = np.linspace(0.0, 1.0, pieces + 1)
    outline = np.interp(r, [0.0, 0.12, 0.5, 0.78, 0.93, 1.0], [0.92, 1.0, 0.93, 0.74, 0.44, 0.10])
    if level == 0:
        outline = outline * np.where(np.arange(pieces + 1) % 2 == 0, 0.93, 1.06)   # teeth
    half = np.minimum(0.52 * gap * np.interp(share, [0.0, 0.7, 1.0], [1.0, 1.0, 0.6]), 0.55 * long)[:, None] * outline[None] * (0.62 if withered else 1.0)
    shade = rng.uniform(0.86, 1.14, 2 * pairs)[:, None] * np.linspace(0.92, 1.05, pieces + 1)[None]
    made = [strips.ribbons("feathers", "tissue", lobe, np.cross(top, out), half, 3 if level == 0 else 2, -0.24 if not withered else 0.7, {"gs_shade": shade, "gs_dead": 0.0})]
    made[0].attributes["gs_rest"] *= 0.11                                  # the grain of the shader is in meters, and a feather is about this long
    made.append(strips.ribbons("feathers", "tissue", rib + 0.0015 * up, np.array([[0.0, 1.0, 0.0]]), np.linspace(0.011, 0.003, parts + 1)[None], 2, 0.0, {"gs_shade": 1.25, "gs_dead": 0.0}))
    return Surface.join(made, f"feather_{level}_{int(withered)}_{pairs}_{kind}")


def grow(p: FernParams, moment: Moment, seed: int, place: Place) -> Fern:
    return Fern(p, moment, seed, place)
