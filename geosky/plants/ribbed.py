"""Ribbed cactus stems: columns, columns with arms, clusters of columns, barrels and globes. Pure NumPy.

A stem grows at its tip. Every place on it has a fixed distance from the foot, and what was laid down there (its ribs, its
areoles, a waist from a dry year) stays there, while the tip moves on and the older parts swell. That is why the plant
can be shown at any age and nothing jumps: an areole is born in the middle of the crown at no size, moves out over the
dome and ends up on the shaft. New ribs start as a fine line at the bottom of a groove, and an arm as a bud under the skin.

Sizes at each age come from a growth law with three numbers: the best yearly growth, the height at which a seedling has
reached half of it, and the height where growth ends. For the saguaro they give about 4 cm at 10 years, 30 cm at 20, 1 m at
30, first arms after 60 at some 4 m and 9 m at 150. That is inside what the U.S. National Park Service gives for Saguaro
National Park, where sites differ widely: 3 to 8 cm at 5 to 10 years, 0.6 m at 20 to 40, about 2 m at 35 to 70, and arms once
the stem is 4 to 5 m tall (Steenbergh and Lowe, Ecology of the Saguaro II, National Park Service, 1977).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..paramset import P, ParamSet
from . import blossom, spines
from .forms import Moment, Place, ramp
from .parts import UP, Eyes, Scatter, Surface, chance, frames, ripple, spread, tilt, unit

SEED_HEIGHT = 0.003
#: how full of water a desert cactus is through the year: winter rain, a dry early summer, then the summer storms
WATER = ((0.04, 0.68), (0.16, 0.80), (0.30, 0.58), (0.45, 0.22), (0.52, 0.24), (0.62, 0.85), (0.72, 0.92), (0.88, 0.64))


@dataclass
class RibbedParams(ParamSet):
    # -------------------------------------------------------------- growth
    max_height: float = P(12.5, 0.02, 25.0, "Height in meters where the main stem stops. Growth slows on the way there.", "growth")
    growth_rate: float = P(0.14, 0.002, 1.0, "Meters a stem gains in its best years.", "growth")
    slow_start: float = P(0.525, 0.0, 3.0, "Height in meters at which a seedling grows half as fast as it ever will. High values keep it tiny for years: a saguaro is 4 cm tall at ten.", "growth")
    girth: float = P(0.46, 0.01, 2.0, "Diameter in meters of an old stem, from rib to rib.", "growth")
    girth_height: float = P(0.55, 0.0, 5.0, "Height in meters at which a stem has half of that diameter. Low gives a stem that is thick from the start, high a slender young plant.", "growth")
    grow_from: float = P(0.45, 0.0, 1.0, "Time of year at which the year's growth begins, 0 to 1.", "growth")
    grow_until: float = P(0.78, 0.0, 1.0, "Time of year at which it ends.", "growth")

    # --------------------------------------------------------------- shape
    foot_taper: float = P(0.28, 0.0, 0.8, "How much thinner the stem is at the ground than at a third of its height. A young saguaro is a club.", "shape")
    top_taper: float = P(0.14, 0.0, 0.6, "How much thinner it is just below the crown, where it has not filled out yet.", "shape")
    dome: float = P(1.25, 0.2, 4.0, "Height of the rounded top against its radius. 1 is half a ball, 0.6 a flat crown, 2 a blunt point.", "shape")
    crown_dip: float = P(0.0, 0.0, 0.8, "How far the middle of the crown is sunk, as in an old barrel, against the radius.", "shape")
    waists: float = P(0.035, 0.0, 0.3, "Swellings and waists along the stem, left by wet and dry years, as a share of the radius.", "shape")
    crook: float = P(0.035, 0.0, 0.5, "How far a stem wanders from a straight line.", "shape")
    lean: float = P(0.0, 0.0, 45.0, "Tilt of the main stem in degrees.", "shape")
    lean_azimuth: float = P(180.0, 0.0, 360.0, "Compass bearing it leans to.", "shape")

    # ---------------------------------------------------------------- arms
    arms: int = P(9, 0, 60, "Most arms the plant will ever have. They come one after another from arm_age on.", "arms")
    arm_age: float = P(62.0, 0.0, 300.0, "Age in years at which the first arm buds.", "arms")
    arm_every: float = P(9.0, 0.1, 60.0, "Years between one arm and the next, about. The wait gets shorter as the plant gets bigger.", "arms")
    arm_low: float = P(0.55, 0.0, 1.0, "Where arms bud, as a share of the stem's height on that day: the lowest. 0 for a plant that branches from the ground.", "arms")
    arm_high: float = P(0.80, 0.0, 1.0, "The highest.", "arms")
    arm_angle: float = P(8.0, -60.0, 85.0, "Angle in degrees above level at which an arm leaves the stem.", "arms")
    arm_out: float = P(0.66, 0.02, 4.0, "How far out from the stem, in meters, an arm turns upright.", "arms")
    arm_spread: float = P(0.42, 0.0, 1.5, "How unequal the arms are in that, in speed and in size. In a cluster it sets how wide the outer stems stand.", "arms")
    arm_girth: float = P(0.80, 0.2, 1.2, "Diameter of an arm against the main stem.", "arms")
    arm_vigor: float = P(1.05, 0.1, 3.0, "Growth of an arm against the main stem in its best years. It has a grown plant behind it, so it is never a slow seedling.", "arms")
    arm_reach: float = P(0.85, 0.1, 1.2, "How high the tips of the arms come in the end, as a share of max_height.", "arms")
    drooping: float = P(0.12, 0.0, 1.0, "Share of arms that a hard frost has bent down before they turned up again.", "arms")
    arm_variety: float = P(0.0, 0.0, 1.0, "How much plants and their arms differ. 0: every plant has as many arms, all sweep up alike. 1, as in the wild: none to twice as many, from low to high on the stem, stubs and giants, some lazy, some twisted, some hanging, now and then an arm on an arm; and no two stems are equally thick, tall or straight.", "arms")

    # ---------------------------------------------------------------- ribs
    ribs: int = P(22, 3, 60, "Ribs of an old stem.", "ribs")
    ribs_young: int = P(11, 3, 40, "Ribs of a seedling. The others split off on the way up.", "ribs")
    rib_height: float = P(0.35, 0.0, 6.0, "Height in meters by which half of the additional ribs have come.", "ribs")
    rib_depth: float = P(0.62, 0.0, 1.6, "Depth of the grooves against the width of a rib, with the plant half full of water.", "ribs")
    rib_round: float = P(1.9, 1.0, 4.0, "Shape of a rib: 1 has a sharp edge, 2 is round, 3 broad with narrow grooves.", "ribs")
    tubercles: float = P(0.05, 0.0, 1.0, "How far the rib swells around each areole, as a share of its width.", "ribs")
    water: float | None = P(None, 0.0, 1.0, "How full of water the plant is. 0 after a year of drought: lean, with deep narrow pleats; 1 after the rains: swollen, with shallow ones. Leave it empty to follow the season: driest in June, full in September.", "ribs")
    swelling: float = P(0.13, 0.0, 0.5, "How much the diameter changes between dry and full.", "ribs")

    # -------------------------------------------------------------- spines
    areole_spacing: float = P(0.024, 0.003, 0.2, "Distance in meters between areoles along a rib.", "spines")
    areole_size: float = P(0.0045, 0.0, 0.03, "Radius in meters of the felted pad the spines stand on.", "spines")
    radials: int = P(14, 0, 40, "Thin spines around the rim of each areole.", "spines")
    radial_length: float = P(0.019, 0.001, 0.2, "Their length in meters.", "spines")
    radial_spread: float = P(74.0, 10.0, 95.0, "Their angle in degrees from straight out. 85 lies flat on the stem.", "spines")
    centrals: int = P(4, 0, 12, "Stout spines in the middle of each areole.", "spines")
    central_length: float = P(0.05, 0.001, 0.3, "Their length in meters.", "spines")
    central_spread: float = P(42.0, 0.0, 90.0, "Their angle in degrees from straight out, about.", "spines")
    spine_width: float = P(0.0016, 0.0001, 0.01, "Thickness in meters of a stout spine at its base.", "spines")
    spine_down: float = P(0.55, 0.0, 1.0, "How far the stout spines point to the ground.", "spines")
    spine_curve: float = P(0.10, 0.0, 1.5, "How far spines bend.", "spines")
    spine_hook: float = P(0.0, 0.0, 1.5, "The longest spine turned back at its tip, as on a fishhook cactus.", "spines")
    bristle_height: float | None = P(2.4, 0.0, 20.0, "Height in meters above which areoles are those of a plant that flowers, with short thin bristles in place of stout spines. Arms have them all along. Leave empty for the same spines everywhere.", "spines")
    spine_color: str = P("#c4b8a6", doc="Color of grown spines.", group="spines")
    spine_young: str = P("#9c7559", doc="Color of spines in their first year, near the tip.", group="spines")
    spine_old: str = P("#a39c91", doc="Color of old, weathered spines.", group="spines")

    # ---------------------------------------------------------------- skin
    color: str = P("#7c8a63", doc="Color of the grown stem, as a hex color. Cactus skin is a dull gray-green: keep it far from grass.", group="skin")
    color_young: str = P("#8c9c60", doc="Color near the tip, where the skin is new.", group="skin")
    wax: float = P(0.35, 0.0, 1.0, "The pale bloom of wax over the skin. 0 is plain green, 1 blue-white.", "skin")
    cork_age: float = P(70.0, 1.0, 500.0, "Age in years at which skin turns to gray-brown cork, from the foot up. The ribs fade with it.", "skin")
    cork_height: float = P(1.7, 0.0, 10.0, "How high it ever comes, in meters.", "skin")
    scars: int = P(3, 0, 20, "Holes that woodpeckers have made in an old stem.", "skin")
    blemish: float = P(0.4, 0.0, 1.0, "Brown spots, frost marks and scratches.", "skin")
    wool: float = P(0.0, 0.0, 1.0, "Share of the crown under pale felt, as on a golden barrel.", "skin")
    wool_color: str = P("#d8c79a", doc="Color of that felt.", group="skin")

    # ------------------------------------------------------------- flowers
    flowers: float = P(0.35, 0.0, 1.0, "Share of the areoles near the tips that flower in a year.", "flowers")
    flower_height: float = P(2.3, 0.0, 20.0, "Height in meters at which the plant begins to flower.", "flowers")
    flower_zone: float = P(0.20, 0.005, 5.0, "How far down from the tip there are flowers, in meters along the rib.", "flowers")
    flower_from: float = P(0.32, 0.0, 1.0, "Time of year at which the first flower opens, 0 to 1.", "flowers")
    flower_until: float = P(0.46, 0.0, 1.0, "Time of year at which the last one opens.", "flowers")
    flower_days: float = P(1.5, 0.3, 30.0, "Days a flower stays open.", "flowers")
    flower_width: float = P(0.09, 0.005, 0.3, "Width in meters of an open flower.", "flowers")
    flower_color: str = P("#f3efdf", doc="Color of the petals.", group="flowers")
    flower_tip: str = P("#f6f3ea", doc="Color toward their ends.", group="flowers")
    fruit_set: float = P(0.6, 0.0, 1.0, "Share of flowers that make a fruit.", "flowers")
    fruit_length: float = P(0.07, 0.005, 0.3, "Length in meters of a ripe fruit.", "flowers")
    fruit_color: str = P("#a4483a", doc="Color of a ripe fruit. It is green until then.", group="flowers")
    fruit_days: float = P(60.0, 5.0, 300.0, "Days from the flower until its fruit is gone.", "flowers")
    fruit_splits: bool = P(True, doc="Ripe fruit bursts open and shows its red flesh.", group="flowers")


class Growth:
    """Height of a stem at every age: slow as a seedling, steady for decades, slower again near its full height.

    It gains ``rate`` h / (h + slow) (1 - h / top) meters a year at height h, which can be solved for the age at each height."""

    def __init__(self, rate: float, slow: float, top: float):
        self.rate, self.slow, self.top = rate, max(slow, 1e-6), max(top, 2.0 * SEED_HEIGHT)
        share = np.geomspace(SEED_HEIGHT / self.top / (1.0 - SEED_HEIGHT / self.top), 1e7, 6000)
        self.h = self.top * share / (1.0 + share)
        left = 1.0 / (1.0 + share)
        self.t = (self.slow * np.log(self.h / self.h[0]) - (self.top + self.slow) * np.log(left / left[0])) / self.rate

    def height(self, age):
        """Length at an age in years. It begins as a seedling or a bud of a few millimeters."""
        return np.interp(age, self.t, self.h)

    def age_at(self, height):
        return np.interp(height, self.h, self.t)


def water_at(season: float) -> float:
    """How full of water a desert cactus is on a day of the year."""
    x, y = np.array([k[0] for k in WATER]), np.array([k[1] for k in WATER])
    x, y = np.r_[x[-1] - 1.0, x, x[0] + 1.0], np.r_[y[-1], y, y[0]]
    i = int(np.clip(np.searchsorted(x, season % 1.0, side="right") - 1, 0, len(x) - 2))
    return float(y[i] + (y[i + 1] - y[i]) * ramp(season % 1.0, x[i], x[i + 1]))


class Stem:
    """One axis: its way through space, which never changes, and how far along it the plant has come."""

    def __init__(self, plant: "Ribbed", number: int, years: float, growth: Growth, half: float, girth_height: float, way: np.ndarray, start: np.ndarray, arm: bool):
        p, seed = plant.p, plant.seed
        self.plant, self.number, self.years, self.growth, self.arm = plant, number, years, growth, arm
        self.way_s, self.start = way[0], start
        heading = way[1]
        step = np.diff(self.way_s)[:, None] * 0.5 * (heading[1:] + heading[:-1])
        self.way = np.concatenate([np.zeros((1, 3)), np.cumsum(step, axis=0)])
        self.heading = heading
        self.length = float(growth.height(years))
        wide = half * self.length / (self.length + girth_height)
        if not arm:                                                       # a seedling is a small globe, never a disk
            wide = (wide ** -4.0 + (0.58 * self.length) ** -4.0) ** -0.25
        self.half = wide * (1.0 + p.swelling * (plant.water - 0.5))
        self.sunk = 0.0
        if not arm:                                                       # a low globe sits in the soil, a column stands on it
            self.sunk = 0.16 * self.half * min(1.0, 2.0 * self.half / max(self.length, 1e-9))
            self.start = start - self.sunk * UP
        self._profile(p, seed)
        self._ribs(p, seed)

    # ------------------------------------------------------------------- outline
    def _profile(self, p: RibbedParams, seed: int) -> None:
        """The outline at a fine step: ``s`` along the axis, ``rho`` the radius, ``rise`` where it stands on the axis (the crown may be
        sunk), and ``sigma``, the distance along the skin from the foot."""
        length, half = self.length, self.half
        dome = min(p.dome * half, 0.85 * length)
        shaft = np.linspace(0.0, length - dome, max(8, int(min((length - dome) / 0.004, 1500))))
        s = np.r_[shaft, (length - dome) + dome * np.sin(np.linspace(0.0, np.pi / 2, 161)[1:])]
        full = 1.0 - p.foot_taper * (1.0 - ramp(s, 0.0, 0.42 * length)) * (0.0 if self.arm else 1.0)
        full = full * (1.0 - p.top_taper * np.exp(-(length - s) / max(7.0 * half, 1e-6)) * ramp(length, 2.0 * half, 12.0 * half))
        full = full * (1.0 + p.waists * ripple(s, 0.75 * max(p.girth, 0.02), 11 + 3 * self.number, seed) * ramp(s, 0.0, p.girth))
        # a low plant is drawn in where it meets the ground; on a tall one that does not show
        foot = min(0.6 * half, 0.45 * length)
        full = full * (1.0 - 0.30 * min(1.0, 2.0 * half / max(length, 1e-9)) * np.clip(1.0 - s / foot, 0.0, 1.0) ** 2)
        if self.arm:
            full = full * (0.60 + 0.40 * ramp(s, 0.0, 2.0 * half + 1e-6))
        up = np.clip(1.0 - (length - s) / dome, 0.0, 1.0)
        rho = half * full * np.sqrt(np.maximum(1.0 - up ** 2, 0.0))
        rho[-1] = 0.0
        self.s, self.rho = s, rho
        self.rise = s - p.crown_dip * half * np.exp(-(rho / (0.42 * half)) ** 2) * (up > 0.0) * ramp(length, 1.0 * half, 1.6 * half)
        self.sigma = np.r_[0.0, np.cumsum(np.hypot(np.diff(self.rise), np.diff(rho)))]
        self.cos, self.sin = np.gradient(self.rise, self.sigma), np.gradient(rho, self.sigma)   # of the slope of the skin
        self.dome = dome

    def _ribs(self, p: RibbedParams, seed: int) -> None:
        """Where each rib begins, and their order around the stem."""
        full = max(p.ribs, p.ribs_young)
        young = min(p.ribs_young, full)
        if self.arm:
            young = max(young, int(0.72 * full))
        more = full - young
        share = (np.arange(more) + 0.35 + 0.3 * chance(np.arange(more), 21 + self.number, seed)) / max(more, 1)
        begin = -p.rib_height * np.log2(np.maximum(1.0 - share, 1e-6))
        order = [(0.0, k) for k in range(young)]
        for k in range(more):
            at = int(chance(k, 300 + self.number, seed) * len(order))
            # not beside a rib that split a short way below
            while any(order[(at + j) % len(order)][0] > 0.6 * begin[k] > 0.0 for j in (0, 1)) and at < 3 * len(order):
                at += 1
            order.insert(at % len(order) + 1, (float(begin[k]), young + k))
        self.begin = np.array([b for b, _ in order])
        self.rib_id = np.array([i for _, i in order])
        self.count = full
        self.turn = 2.0 * np.pi * float(chance(self.number, 23, seed))

    def weights(self, s: np.ndarray) -> np.ndarray:
        """Width of every rib at each place, against a full one (rings, ribs). 0 below where a rib begins."""
        p = self.plant.p
        blend = 0.01 + 3.2 * np.pi * p.girth * self.begin / (self.begin + max(p.girth_height, 1e-3)) / self.count
        old = self.begin <= 0.0
        return np.where(old[None], 1.0, ramp((s[:, None] - self.begin[None]) / blend[None], 0.0, 1.0))

    def bearings(self, s: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where each rib begins around the stem at each place, and how wide it is, in radians. A new rib pushes the others aside; the
        whole ring is turned back so that on the average they run straight up. Low swells from side to side keep them from being ruled."""
        share = w / w.sum(axis=1, keepdims=True)
        middle = np.cumsum(share, axis=1) - 0.5 * share
        rest = (np.arange(self.count) + 0.5) / self.count
        back = (share * (middle - rest)).sum(axis=1, keepdims=True)
        left = 2.0 * np.pi * (middle - 0.5 * share - back) + self.turn
        size = 1.6 * max(self.plant.p.girth, 0.02)
        return left, 2.0 * np.pi * share, 0.011 * np.stack([ripple(s, size, 41 + self.number * 7 + k, self.plant.seed, 2) for k in range(3)], 0)

    def skin(self, s: np.ndarray) -> dict:
        """What is the same all around the stem at each place: groove depth, cork and the years since the skin was made."""
        p, w = self.plant.p, self.weights(s)
        made = self.growth.age_at(np.clip(s, SEED_HEIGHT, None))
        years = np.maximum(self.years - made, 0.0)
        cork = np.zeros(len(s)) if self.arm else ramp(years, p.cork_age, 2.2 * p.cork_age) * (1.0 - ramp(s, 0.35 * p.cork_height, max(p.cork_height, 1e-6)))
        wide = 2.0 * np.pi / w.sum(axis=1)
        depth = p.rib_depth * (1.32 - 0.64 * self.plant.water) * wide * (1.0 - 0.75 * cork)
        return {"weight": w, "depth": np.minimum(depth, 0.6), "wide": wide, "years": years, "cork": cork}

    def at(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Place on the axis and its turned frame."""
        way = np.stack([np.interp(s, self.way_s, self.way[:, k]) for k in range(3)], -1)
        d = np.stack([np.interp(s, self.way_s, self.heading[:, k]) for k in range(3)], -1)
        return self.start + way, tilt(d)

    # ---------------------------------------------------------------------- skin
    def surface(self, eyes: Eyes) -> Surface:
        p, seed = self.plant.p, self.plant.seed
        middle, _ = self.at(self.s)
        grain = eyes.grain(middle, self.rho)
        least = max(self.half * 0.02, 0.0002)
        bumps = p.tubercles > 0.0
        gap = np.clip(2.4 * grain, np.maximum(self._spacing(self.s) / 6.0, least), np.maximum(np.maximum(0.30 * self.half, np.minimum(1.2 * grain, 3.0 * self.half)), least))
        gap = np.where((self.s > self.length - self.dome) | (self.s < 0.7 * self.half), np.minimum(gap, 0.07 * self.half + 0.4 * np.minimum(grain, self.half) + 1e-6), gap)
        holes = self._holes()
        for hole in holes:
            near = np.abs(self.s - hole["s"]) < 1.6 * hole["radius"]
            gap = np.where(near, np.minimum(gap, np.maximum(0.16 * hole["radius"], 1.2 * grain)), gap)
        sigma = spread(self.sigma, np.maximum(gap, 1e-6), least=10)
        if not self.arm:                                                  # the foot twice: the first ring goes under the ground
            sigma = np.r_[sigma[0], sigma]
        s = np.interp(sigma, self.sigma, self.s)
        rho, rise = np.interp(sigma, self.sigma, self.rho), np.interp(sigma, self.sigma, self.rise)
        s[-1], rho[-1], rise[-1] = self.length, 0.0, self.rise[-1]
        skin = self.skin(s)
        w, depth, cork = skin["weight"], skin["depth"], skin["cork"]
        wool = np.exp(-(np.maximum(rho / max(self.half, 1e-9) - 0.9 * p.wool, 0.0) / 0.10) ** 2) * (s > self.length - self.dome) if p.wool > 0.0 else np.zeros(len(s))
        depth = depth * (1.0 - 0.8 * wool)                                # felt fills the grooves of the crown
        rings, ribs = w.shape
        width = 2.0 * np.pi * self.half / self.count
        m = int(np.clip(2 * np.ceil(0.5 * width / (2.4 * grain.min())), 2, 14))
        i = np.arange(m) / m
        x = np.abs(2.0 * i - 1.0)
        if width < 0.5 * grain.min():                                     # ribs too fine to see: a round stem of their mean height
            m, i, x = 1, np.zeros(1), np.full(1, 0.55)
        left, share, wander = self.bearings(s, w)
        theta = left[..., None] + share[..., None] * i
        full = w * (1.0 + 0.10 * (chance(self.rib_id, 31, seed) - 0.5))[None]
        power = p.rib_round * (0.74 + 0.5 * self.plant.water)
        swell = self._swell(sigma, np.maximum(np.gradient(sigma), 1e-9)) if bumps else np.zeros((rings, ribs))
        up = np.clip(1.0 - x, 0.0, 1.0)
        crest = full[..., None] * (1.0 - x[None, None] ** power) + swell[..., None] * full[..., None] * (up ** 2)[None, None]
        radius = 1.0 - depth[:, None, None] * (1.0 - crest)
        theta = theta + wander[0][:, None, None] * np.sin(theta) + wander[1][:, None, None] * np.cos(theta) + wander[2][:, None, None] * np.sin(2.0 * theta)
        reach = rho[:, None, None] * radius
        scar = np.zeros_like(reach)
        for hole in holes:
            off = np.angle(np.exp(1j * (theta - hole["theta"]))) * rho[:, None, None]
            away = np.hypot(off, (s - hole["s"])[:, None, None] * 0.92) / hole["radius"]
            pit = 1.0 - ramp(away, 0.72, 1.02)
            lip = np.exp(-((away - 1.18) / 0.16) ** 2)
            flat = 1.0 - ramp(away, 1.0, 1.7)
            reach = reach + flat * (rho[:, None, None] * (1.0 - 0.35 * depth[:, None, None]) - reach) * hole["open"]
            reach = reach + hole["open"] * (0.12 * hole["radius"] * lip - 2.4 * hole["radius"] * pit)
            scar = np.maximum(scar, hole["open"] * np.maximum(pit, 0.55 * np.clip(lip + flat, 0.0, 1.0)))
        center, frame = self.at(rise)
        local = np.stack([reach * np.cos(theta), reach * np.sin(theta), np.zeros_like(reach)], -1)
        if not self.arm:                                                  # so that the plant stands on a slope as well
            center = center - np.where(np.arange(rings) == 0, self._buried(), 0.0)[:, None] * UP
        points = center[:, None, None] + np.einsum("rij,rknj->rkni", frame, local)
        index = np.arange(rings * ribs * m).reshape(rings, ribs, m)
        # ribs that have not begun take up no room: their points are those of the next groove
        none = w <= 0.0
        for k in list(range(ribs - 1, -1, -1)) * 2:
            index[:, k] = np.where(none[:, k, None], index[:, (k + 1) % ribs, :1], index[:, k])
        index[-1] = index[-1, 0, 0]
        flat = index.reshape(rings, ribs * m)
        beside = np.roll(flat, -1, axis=1)
        faces = np.stack([flat[:-1], beside[:-1], beside[1:], flat[1:]], -1)
        spot = 40.0 * chance(np.arange(3) + 3 * self.number, 51, seed)
        ref = 0.5 * p.girth * (p.arm_girth if self.arm else 1.0)
        fuzz = spines.veil(eyes.grain(center, rho), p.spine_width)
        tip = np.interp(sigma, self.sigma, self.sigma[-1] - self.sigma)
        if p.wool > 0.0:
            puff = 0.035 * self.half * wool[:, None] * (1.0 + 0.25 * np.sin(5.0 * theta.reshape(rings, -1) + 9.0 * rho[:, None] / self.half))
            points = points + (puff[..., None] * frame[:, None, :, 2]).reshape(points.shape)
        each = lambda v: np.broadcast_to(np.asarray(v)[:, None, None], (rings, ribs, m)).reshape(-1)
        return Surface.of(f"stem_{self.number}", "skin", points.reshape(-1, 3), faces.reshape(-1, 4), {
            "gs_rest": (np.stack([ref * np.cos(theta), ref * np.sin(theta), np.broadcast_to(s[:, None, None], theta.shape)], -1) + spot).reshape(-1, 3),
            "gs_rib": np.broadcast_to(np.where(w[..., None] > 0.0, x, 1.0), theta.shape).reshape(-1), "gs_tip": each(tip), "gs_years": each(skin["years"]),
            "gs_cork": each(cork), "gs_fuzz": each(fuzz), "gs_wool": each(wool), "gs_scar": scar.reshape(-1)})

    def _buried(self) -> float:
        """How far the foot has to go on below its lowest ring to meet the ground all around."""
        a = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        low = float(np.min(self.plant.place.floor(self.half * np.cos(a), self.half * np.sin(a))))
        return (0.75 if self.plant.place.copied else 0.05) * self.half + max(-low - self.sunk, 0.0)

    def _holes(self) -> list[dict]:
        """Nest holes: where, how wide and how far they are open yet."""
        p, seed, out = self.plant.p, self.plant.seed, []
        if self.arm or p.scars < 1:
            return out
        c = lambda k: float(chance(k, 61 + self.number, seed))
        for k in range(p.scars):
            s = (0.30 + 0.45 * c(5 * k)) * p.max_height
            made = float(self.growth.age_at(s + 0.6)) + 4.0 + 45.0 * c(5 * k + 1)
            opened = float(ramp(self.years, made, made + 1.5))
            if opened > 0.0:
                out.append({"s": s, "theta": 2.0 * np.pi * c(5 * k + 2) + self.turn, "radius": 0.026 + 0.012 * c(5 * k + 3), "open": opened})
        return out

    # ------------------------------------------------------------------- areoles
    def _spacing(self, along: np.ndarray) -> np.ndarray:
        """Distance between areoles, which stand closer on a seedling."""
        return self.plant.p.areole_spacing * self._size(along)

    def _size(self, along: np.ndarray) -> np.ndarray:
        along = np.maximum(np.asarray(along, float), 0.0)
        reach = 0.5 * self.plant.p.girth
        return 0.32 + 0.68 * along / (along + reach) if not self.arm else np.full(np.shape(along), 0.92)

    def _numbers(self) -> tuple[np.ndarray, np.ndarray]:
        """How many areoles a rib has carried by each distance along the skin, on a table that does not change with age."""
        end = self.sigma[-1] + 2.0 * self.half + 0.1
        at = np.linspace(0.0, end, int(min(200 + end / 0.002, 20000)))
        rate = 1.0 / self._spacing(at)
        return at, np.r_[0.0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(at))]

    def _swell(self, sigma: np.ndarray, gap: np.ndarray) -> np.ndarray:
        """How far each rib swells out at each ring: most at an areole. It fades where the rings stand too far apart to show it."""
        at, number = self._numbers()
        k = np.interp(self._laid(sigma), at, number)
        fine = 1.0 - ramp(gap / self._spacing(sigma), 0.22, 0.42)
        shift = chance(self.rib_id, 33 + self.number, self.plant.seed)
        return self.plant.p.tubercles * 2.0 * fine[:, None] * (0.5 + 0.5 * np.cos(2.0 * np.pi * (k[:, None] - shift[None]))) ** 1.5

    def _laid(self, sigma: np.ndarray) -> np.ndarray:
        """Place on the grown stem that belongs to a place near the tip, where areoles are still packed together."""
        e = 0.5 * self.half + 1e-9
        away = np.linspace(0.0, 12.0 * e, 400)
        packed = away - 0.6 * e * (1.0 - np.exp(-away / e))
        d = self.sigma[-1] - sigma
        q = np.where(d < packed[-1], np.interp(d, packed, away), d + 0.6 * e)
        return self.sigma[-1] + 0.6 * e - q

    def areoles(self) -> dict:
        """Every areole: where it is, how it is turned, how far it has come and which one it is."""
        p, seed = self.plant.p, self.plant.seed
        at, number = self._numbers()
        shift = chance(self.rib_id, 33 + self.number, seed)
        e = 0.5 * self.half + 1e-9
        last = self.sigma[-1] + 0.6 * e
        end = float(np.interp(last, at, number))
        rib, k = [], []
        for j in range(self.count):
            low = float(np.interp(self.begin[j] * 1.02 + 0.03 * (self.begin[j] > 0.0), at, number))
            ks = np.arange(int(np.ceil(low - shift[j])), int(np.floor(end - shift[j])) + 1)
            rib.append(np.full(len(ks), j))
            k.append(ks)
        rib, k = np.concatenate(rib), np.concatenate(k)
        laid = np.interp(k + shift[rib], number, at)
        q = np.maximum(last - laid, 0.0)
        away = q - 0.6 * e * (1.0 - np.exp(-q / e))
        sigma = self.sigma[-1] - away
        fine = (sigma > 0.0)
        rib, k, sigma, away = rib[fine], k[fine], sigma[fine], away[fine]
        s = np.interp(sigma, self.sigma, self.s)
        rho, rise = np.interp(sigma, self.sigma, self.rho), np.interp(sigma, self.sigma, self.rise)
        cos, sin = np.interp(sigma, self.sigma, self.cos), np.interp(sigma, self.sigma, self.sin)
        skin = self.skin(s)
        w = skin["weight"]
        left, share, wander = self.bearings(s, w)
        row = np.arange(len(rib))
        theta = left[row, rib] + 0.5 * share[row, rib]
        theta = theta + wander[0] * np.sin(theta) + wander[1] * np.cos(theta) + wander[2] * np.sin(2.0 * theta)
        full = w[row, rib] * (1.0 + 0.10 * (chance(self.rib_id, 31, seed)[rib] - 0.5))
        reach = rho * (1.0 - skin["depth"] * (1.0 - full * (1.0 + 2.0 * p.tubercles)))
        center, frame = self.at(rise)
        radial = np.einsum("nij,nj->ni", frame, np.stack([np.cos(theta), np.sin(theta), np.zeros(len(theta))], -1))
        axis = frame[:, :, 2]
        outward = unit(radial * cos[:, None] - axis * sin[:, None])
        along = unit(axis * cos[:, None] + radial * sin[:, None])
        size = self._size(sigma)
        ids = (self.number * 128 + self.rib_id[rib]) * 100_000 + k
        young = ramp(away, 0.0, 2.4 * p.areole_spacing * size + 0.12 * self.half)
        return {"points": center + reach[:, None] * radial, "outward": outward, "along": along, "away": away, "s": s, "size": size * young, "young": young,
                "weight": np.minimum(1.4 * w[row, rib], 1.0), "years": skin["years"], "cork": skin["cork"], "ids": ids}


class Ribbed:
    """A grown plant of this form."""

    def __init__(self, p: RibbedParams, moment: Moment, seed: int, place: Place):
        if p.arm_variety > 0.0:
            p = self._own(p, int(seed))
        self.p, self.moment, self.seed, self.place = p, moment, int(seed), place
        self.water = water_at(moment.season) if p.water is None else p.water
        years = moment.grown(p.grow_from, p.grow_until)
        self.years = years
        self.stems: list[Stem] = []
        growth = Growth(p.growth_rate, p.slow_start, p.max_height)
        s = np.linspace(0.0, 1.05 * p.max_height + 0.1, 1200)
        lean = np.tan(np.radians(p.lean))
        az = np.radians(p.lean_azimuth)
        wave = [p.crook * ripple(s, 2.2 * max(p.girth, 0.02) + 0.5, 5 + k, seed) * ramp(s, 0.0, 0.8) for k in range(2)]
        heading = unit(np.stack([wave[0] + lean * np.sin(az), wave[1] + lean * np.cos(az), np.ones(len(s))], -1))
        self.stems.append(Stem(self, 0, years, growth, 0.5 * p.girth, p.girth_height, (s, heading), np.zeros(3), False))
        (self._grow_arms if p.arm_variety <= 0.0 else self._grow_wild_arms)(growth)

    @staticmethod
    def _own(p: RibbedParams, seed: int) -> RibbedParams:
        """The species' numbers as this one plant has them."""
        v, c = p.arm_variety, lambda k: float(chance(k, 140, seed))
        few = 1.9 * c(0) ** 1.25                                           # some never have an arm, a few are candelabras
        return replace(p, arms=int(round(p.arms * (1.0 + v * (few - 1.0)))), arm_age=p.arm_age * (1.0 + 0.45 * v * (c(1) - 0.45)), arm_every=p.arm_every * (1.0 + v * (c(2) - 0.5)),
                       max_height=p.max_height * (1.0 + 0.44 * v * (c(3) - 0.55)), growth_rate=p.growth_rate * (1.0 + 0.30 * v * (c(4) - 0.5)), girth=p.girth * (1.0 + 0.34 * v * (c(5) - 0.5)),
                       lean=p.lean + 4.5 * v * c(6) ** 2, lean_azimuth=(p.lean_azimuth + 360.0 * v * c(7)) % 360.0, crook=p.crook * (1.0 + 1.6 * v * c(8)), top_taper=min(p.top_taper * (1.0 + 1.5 * v * (c(9) - 0.5)), 1.0))

    def _grow_wild_arms(self, growth: Growth) -> None:
        """Arms of which each has a history of its own. They bud where the stem was strong in a good year, and each then grows as light, load and frost let it."""
        p, seed, main, v = self.p, self.seed, self.stems[0], self.p.arm_variety
        mix = lambda a, b: a + v * (b - a)
        born, hosts, taken = p.arm_age, [(main, growth, 0.0)], []
        for k in range(p.arms):
            c = lambda n: float(chance(k, 150 + n, seed))
            if k:
                born += p.arm_every * (0.15 + 1.5 * c(0) ** 1.5) * (0.55 + 0.45 / (1.0 + 0.25 * k))
            years = self.years - born
            if years <= 0.0:
                break
            host, law, since = hosts[0]
            old = [h for h in hosts[1:] if h[1].height(born - h[2]) > 1.6]
            if old and c(1) < 0.16 * v:                                     # an arm on an arm
                host, law, since = old[int(c(2) * len(old)) % len(old)]
            tall = float(law.height(born - since))
            share = mix(p.arm_low, 0.36 if host is main else 0.45), mix(p.arm_high, 0.88)
            foot = tall * (share[0] + (share[1] - share[0]) * c(3) ** 0.8)
            # of some places around the stem it takes one where no other arm is in its way
            best, around = -1.0, 0.0
            for n in range(7):
                a = 6.2832 * float(chance(k * 16 + n, 170, seed))
                room = min((abs(np.angle(np.exp(1j * (a - b)))) + 0.9 * abs(foot - h) for b, h, on in taken if on is host), default=3.0)
                if min(room, 1.3) + 0.25 * float(chance(k * 16 + n, 171, seed)) > best:
                    best, around = min(room, 1.3) + 0.25 * float(chance(k * 16 + n, 171, seed)), a
            taken.append((around, foot, host))
            out = p.arm_out * mix(1.0, 0.50 + 1.35 * c(4) ** 1.6)
            vigor = mix(1.0, 0.22 + 1.05 * c(5) ** 0.8)
            t = np.linspace(0.0, 1.0, 260)
            low = np.radians(p.arm_angle + mix(7.0, 30.0) * (2.0 * c(6) - 1.0))
            kind, end = c(7), np.pi / 2 - np.radians(mix(0.0, 14.0) * c(8) ** 2)
            if kind < p.drooping + 0.10 * v:                                # frost has taken hold of it: it hangs, and its tip looks up again
                deep = np.radians(50.0 + 45.0 * c(9))
                pitch = low + (end - low) * ramp(t, 0.55 + 0.2 * c(10), 1.0) - deep * np.sin(np.pi * np.clip(t / 0.78, 0.0, 1.0)) ** 1.5
                out *= 1.1 + 0.6 * c(11)
            elif kind < p.drooping + 0.34 * v:                              # a lazy one goes up aslant and is upright only late
                pitch = low + np.radians(25.0) + (end - low - np.radians(25.0)) * ramp(t, 0.25, 1.0) ** 1.6
                out *= 1.25 + 0.5 * c(11)
            else:                                                          # an elbow, tight or wide
                pitch = low + (end - low) * ramp(t, 0.05 + 0.30 * c(9), 0.70 + 0.30 * c(10))
            bend = out / max(float(np.mean(np.cos(pitch))), 0.05)
            reach = max(p.arm_reach * p.max_height * (1.0 - mix(0.5 * p.arm_spread, 0.45) * c(12)) - foot + 0.4 * out, 0.4 * out + 2.0 * p.girth)
            top = max(mix(reach, reach * (0.30 + 0.85 * vigor)), 1.2 * p.girth)
            s = np.r_[t * bend, np.linspace(bend, max(bend * 1.01, 1.05 * top + 0.1), 500)[1:]]
            pitch = np.r_[pitch, np.full(499, end)]
            # some wind about the stem on their way
            turn = around + v * np.radians(150.0) * (c(13) - 0.5) * np.abs(2.0 * c(14) - 1.0) * 2.0 * ramp(s, 0.25 * bend, 2.2 * bend)
            crook = p.crook * (1.0 + 2.2 * v * c(15))
            wave = np.stack([crook * ripple(s, 1.6 * max(p.girth, 0.02) + 0.3, 200 + 5 * k + n, seed) for n in range(2)] + [np.zeros(len(s))], -1)
            heading = unit(np.stack([np.cos(pitch) * np.cos(turn), np.cos(pitch) * np.sin(turn), np.sin(pitch)], -1) + wave)
            own = Growth(p.growth_rate * p.arm_vigor * mix(1.0, vigor), 0.22 * min(p.slow_start, 0.6), top)
            thick = 0.5 * p.girth * p.arm_girth * mix(1.0, 0.74 + 0.48 * c(16)) * (1.0 if host is main else 0.9)
            center, frame = host.at(np.array([foot]))
            flat = heading[0] * [1.0, 1.0, 0.0]
            sideways = unit(flat - (flat @ frame[0, :, 2]) * frame[0, :, 2])
            start = center[0] + sideways * 0.74 * float(np.interp(foot, host.s, host.rho))
            self.stems.append(Stem(self, k + 1, years, own, thick, 0.45 * p.girth_height, (s, heading), start, True))
            hosts.append((self.stems[-1], own, born))

    def _grow_arms(self, growth: Growth) -> None:
        p, seed, main = self.p, self.seed, self.stems[0]
        born = p.arm_age
        for k in range(p.arms):
            c = lambda n: float(chance(k, 100 + n, seed))
            if k:
                born += p.arm_every * (0.45 + 1.1 * c(0)) * (0.55 + 0.45 / (1.0 + 0.25 * k))
            years = self.years - born
            if years <= 0.0:
                break
            tall = float(growth.height(born))
            foot = tall * (p.arm_low + (p.arm_high - p.arm_low) * c(1))
            uneven = p.arm_spread
            ground = p.arm_low < 0.05                                     # a cluster: later stems come up farther out
            out = p.arm_out * (1.0 + uneven * (2.0 * c(2) - 1.0)) * (0.35 + 0.65 * np.sqrt((k + 1.0) / p.arms) * 1.35 if ground else 1.0)
            around = main.turn + k * 2.39996 + 0.5 * (c(3) - 0.5)
            low = np.radians(p.arm_angle + 14.0 * (c(4) - 0.5))
            # up from its first angle to upright, over a length that brings it `out` meters away
            t = np.linspace(0.0, 1.0, 200)
            ease = ramp(t, 0.12, 1.0)
            pitch = low + (np.pi / 2 - low) * ease
            if c(5) < p.drooping:
                pitch = low + (np.pi / 2 - low) * ramp(t, 0.5, 1.0) - np.radians(75.0) * np.sin(np.pi * np.clip(t / 0.62, 0.0, 1.0)) ** 2
            bend = out / max(float(np.mean(np.cos(pitch))), 0.05)
            top = max(p.arm_reach * p.max_height * (1.0 - 0.5 * uneven * c(6)) - foot + 0.4 * out, 0.4 * out + 2.0 * p.girth)
            s = np.r_[t * bend, np.linspace(bend, max(bend * 1.01, 1.05 * top + 0.1), 500)[1:]]
            pitch = np.r_[pitch, np.full(499, np.pi / 2)]
            flat = np.array([np.cos(around), np.sin(around), 0.0])
            wave = np.stack([p.crook * ripple(s, 1.6 * max(p.girth, 0.02) + 0.3, 200 + 5 * k + n, seed) for n in range(2)] + [np.zeros(len(s))], -1)
            heading = unit(np.cos(pitch)[:, None] * flat + np.sin(pitch)[:, None] * UP + wave)
            grown = Growth(p.growth_rate * p.arm_vigor * (1.0 + 0.8 * uneven * (c(7) - 0.6)), 0.22 * min(p.slow_start, 0.6), top)
            thick = 0.5 * p.girth * p.arm_girth * (1.0 + 0.35 * uneven * (c(8) - 0.5))
            center, frame = main.at(np.array([foot]))
            skin = float(np.interp(foot, main.s, main.rho))
            sideways = unit(flat - (flat @ frame[0, :, 2]) * frame[0, :, 2])
            # it comes from below the skin, where a groove is deepest
            start = center[0] + sideways * 0.74 * skin
            self.stems.append(Stem(self, k + 1, years, grown, thick, 0.45 * p.girth_height, (s, heading), start, True))

    # ------------------------------------------------------------------ what a form offers
    @property
    def foot(self) -> float:
        return float(self.stems[0].half + (max(np.hypot(*s.start[:2]) + s.half for s in self.stems) if self.p.arm_low < 0.05 else 0.0))

    def bounds(self) -> np.ndarray:
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for stem in self.stems:
            middle, _ = stem.at(stem.s)
            low = np.minimum(low, (middle - stem.rho[:, None]).min(0))
            high = np.maximum(high, (middle + stem.rho[:, None] * [1, 1, 0]).max(0))
        low[2] = 0.0
        return np.stack([low, high])

    def facts(self) -> dict:
        low, high = self.bounds()
        main = self.stems[0]
        return {"height_m": round(float(high[2]), 4), "width_m": round(float(max(high[:2] - low[:2])), 4), "stem_diameter_m": round(2.0 * float(main.rho.max()), 4),
                "arms": len(self.stems) - 1, "ribs": int(round(float(main.weights(np.array([0.7 * main.length])).sum()))), "water": round(self.water, 3)}

    def needles(self) -> list[spines.Needles]:
        p = self.p
        stout = spines.Needles(p.radials, p.radial_length, p.radial_spread, p.centrals, p.central_length, p.central_spread, p.spine_width, 0.55, p.spine_down,
                               p.spine_curve, p.spine_hook, p.areole_size)
        if p.bristle_height is None:
            return [stout]
        return [stout, spines.Needles(int(1.25 * p.radials), 1.05 * p.radial_length, 60.0, max(p.centrals - 1, 0), 0.5 * p.central_length, 30.0, 0.62 * p.spine_width, 0.8, 0.3,
                                      0.5 * p.spine_curve, 0.0, 1.15 * p.areole_size)]

    def parts(self, eyes: Eyes) -> list:
        p, seed = self.p, self.seed
        out = [Surface.join([stem.surface(eyes) for stem in self.stems], "stems")]
        every = [stem.areoles() for stem in self.stems]
        every = [dict(a, arm=np.full(len(a["s"]), stem.arm)) for a, stem in zip(every, self.stems)]
        a = {k: np.concatenate([e[k] for e in every]) for k in every[0]}
        grain = eyes.grain(a["points"])
        level, shown = spines.level_of(grain, p.spine_width, a["ids"], seed)
        # an old areole lets go of its spines as the skin under it turns to cork
        kept = 1.0 - ramp(1.25 * a["cork"] - chance(a["ids"], 74, seed), -0.1, 0.1)
        scale = a["size"] * a["weight"] * kept * (0.85 + 0.3 * chance(a["ids"], 75, seed))
        kinds = self.needles()
        kind = np.zeros(len(scale), np.int64)
        if len(kinds) > 1:
            kind = (a["arm"] | (a["s"] > p.bristle_height + 0.7 * (chance(a["ids"], 76, seed) - 0.5))).astype(np.int64)
        use = shown & (scale > 0.04)
        if use.any():
            out.append(Scatter("spines", f"{self.key}", spines.shapes_of(kinds), a["points"][use], frames(a["outward"], a["along"])[use],
                               scale[use], spines.index(kind, level, a["ids"], seed)[use],
                               {"gs_years": a["years"][use], "gs_rand": chance(a["ids"], 77, seed)[use]}))
        bloom = self._flowers(a, eyes)
        if bloom is not None:
            out.append(bloom)
        return out

    @property
    def key(self) -> str:
        return "ribbed " + repr(self.needles())

    def _flowers(self, a: dict, eyes: Eyes) -> Surface | None:
        """The flowers and fruit of the day, on the youngest areoles."""
        p, seed = self.p, self.seed
        if p.flowers <= 0.0 or self.stems[0].length < p.flower_height:
            return None
        kind = blossom.Bloom(width=p.flower_width, tube=0.68 * p.flower_width, color=p.flower_color, tip=p.flower_tip, days=p.flower_days, fruit_length=p.fruit_length,
                             fruit_width=0.62 * p.fruit_length, ripe_color=p.fruit_color, fruit_days=p.fruit_days, fruit_set=p.fruit_set, splits=p.fruit_splits)
        opens = p.flower_from + (p.flower_until - p.flower_from) * 0.5 * (chance(a["ids"], 81, seed) + chance(a["ids"], 82, seed))
        day = (np.mod(self.moment.season - opens + 0.15, 1.0) - 0.15) * blossom.DAYS
        room = ramp(a["away"], 0.04 * p.flower_zone, 0.2 * p.flower_zone) * (1.0 - ramp(a["away"], 0.7 * p.flower_zone, p.flower_zone))
        size = room * a["weight"]
        pick = (chance(a["ids"], 83, seed) < p.flowers) & (size > 0.03) & (day > -32.0) & (day < p.flower_days + p.fruit_days) & (a["arm"] | (a["s"] > p.flower_height - 0.5))
        made = []
        for i in np.nonzero(pick)[0]:
            grain = float(eyes.grain(a["points"][i:i + 1])[0]) * 0.09 / max(p.flower_width, 1e-3)
            fine = float(np.clip(1.15 - 0.35 * np.log2(max(grain, 1e-6) / 0.0008), -1.0, 1.0))
            one = blossom.flower(float(day[i]), kind, float(size[i]), int(a["ids"][i]) + 7 * seed, fine, bool(chance(a["ids"][i], 84, seed) < p.fruit_set))
            if one is None:
                continue
            up = unit(a["outward"][i] + 0.35 * UP)
            turn = frames(up[None], a["along"][i][None])[0]
            one.points = a["points"][i] + one.points @ turn.T
            made.append(one)
        self.open_flowers = int(((day > 0.0) & (day < p.flower_days) & pick).sum())
        return Surface.join(made, "flowers") if made else None


def grow(p: RibbedParams, moment: Moment, seed: int, place: Place) -> Ribbed:
    return Ribbed(p, moment, seed, place)
