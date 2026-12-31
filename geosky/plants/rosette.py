"""Rosette succulents: thick leaves in a spiral around a short stem, such as agaves and aloes. Pure NumPy.

Leaves are counted in the order in which they come. How far the count is past a leaf says everything about it: it starts rolled
up inside the central spike, comes free, leans out as younger leaves push up behind it, lies down, dries and is gone. The
count rises evenly with the years, so no leaf ever jumps. A leaf's size is settled when it is born, by how big the plant was.

An agave flowers once: at ``flower_age`` a mast shoots up from its middle and the plant dies of it. An aloe sends up a
spike of hanging flowers every winter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from ..trees.leaf_twigs import hex_rgb
from .forms import Moment, Place, ramp
from .parts import UP, Eyes, Scatter, Surface, chance, frames, sheet_faces, unit
from .ribbed import water_at

GOLDEN = np.radians(137.508)


@dataclass
class RosetteParams(ParamSet):
    # -------------------------------------------------------------- growth
    leaf_length: float = P(1.35, 0.01, 4.0, "Length in meters of the leaves of a grown plant.", "growth")
    half_grown: float = P(5.0, 0.1, 60.0, "Age in years at which new leaves are half that long.", "growth")
    leaves_per_year: float = P(6.5, 0.3, 60.0, "New leaves a year.", "growth")
    leaves: int = P(46, 3, 200, "Living leaves of a grown plant. Older ones dry up.", "growth")
    spear: int = P(9, 0, 60, "Leaves that are still rolled around each other in the pointed spear in the middle.", "growth")
    skirt: int = P(5, 0, 80, "Dead leaves that still hang below them.", "growth")
    grow_from: float = P(0.18, 0.0, 1.0, "Time of year at which growth begins, 0 to 1.", "growth")
    grow_until: float = P(0.85, 0.0, 1.0, "Time of year at which it ends.", "growth")
    offsets: int = P(4, 0, 40, "Young plants that come up around the foot of the old one.", "growth")
    offset_age: float = P(5.0, 0.0, 60.0, "Age in years at which the first of them comes.", "growth")

    # --------------------------------------------------------------- shape
    leaf_width: float = P(0.165, 0.01, 1.0, "Width of a leaf at its widest, against its length.", "shape")
    widest: float = P(0.55, 0.0, 0.8, "Where it is widest, from base (0) to tip (1). 0 is a leaf that tapers all the way, as an aloe's.", "shape")
    waist: float = P(0.62, 0.2, 1.0, "Width of the narrow part above the clasping base, against the widest. Only for a leaf that is widest farther out.", "shape")
    thickness: float = P(0.24, 0.02, 1.0, "Thickness of the leaf at its base, against its width.", "shape")
    channel: float = P(0.75, 0.0, 2.5, "How far the leaf is folded up into a gutter. 0 is flat.", "shape")
    spread: float = P(80.0, 5.0, 130.0, "Angle in degrees from upright of the oldest living leaves.", "shape")
    inner: float = P(16.0, 0.0, 80.0, "The same angle for a leaf that has just come free.", "shape")
    recurve: float = P(32.0, -60.0, 160.0, "How far the tip of a grown leaf bends down, in degrees.", "shape")
    folded: float = P(0.10, 0.0, 1.0, "Share of long leaves that have folded over in the middle.", "shape")
    unruly: float = P(0.5, 0.0, 2.0, "How much leaves differ in angle, bend and twist.", "shape")
    core: float = P(0.075, 0.005, 0.5, "Radius of the heart that the leaves stand on, against their length.", "shape")
    water: float | None = P(None, 0.0, 1.0, "How full of water the leaves are: 0 thin and curled inward, 1 plump. Leave it empty to follow the season.", "shape")

    # --------------------------------------------------------------- teeth
    tooth: float = P(0.008, 0.0, 0.05, "Length in meters of the teeth on the leaf edge. 0 for none.", "teeth")
    tooth_spacing: float = P(0.034, 0.002, 0.3, "Distance in meters between them.", "teeth")
    tip_spine: float = P(0.035, 0.0, 0.2, "Length in meters of the spine at the end of the leaf.", "teeth")
    horn_color: str = P("#4a2f22", doc="Color of teeth and end spine.", group="teeth")

    # ---------------------------------------------------------------- skin
    color: str = P("#6d8577", doc="Color of a grown leaf.", group="skin")
    color_young: str = P("#86a08c", doc="Color of the leaves in the middle.", group="skin")
    color_dead: str = P("#8f7c5e", doc="Color of a dry leaf.", group="skin")
    wax: float = P(0.65, 0.0, 1.0, "The blue-white bloom of wax. 0.7 for a blue agave, 0.1 for an aloe.", "skin")
    prints: float = P(0.5, 0.0, 1.0, "Pale prints that the teeth of the next leaf left while both were pressed together in the bud.", "skin")
    spots: float = P(0.0, 0.0, 1.0, "White flecks across the leaf, as on a young aloe.", "skin")
    blemish: float = P(0.4, 0.0, 1.0, "Dry tips, scabs and scratches.", "skin")

    # ------------------------------------------------------------- flowers
    flowering: str = P("mast", doc="How it flowers: mast (once in its life, a tall mast with side branches, and the plant dies), spike (every year, hanging flowers on a stalk) or none.", group="flowers", choices=("mast", "spike", "none"))
    flower_age: float = P(24.0, 0.0, 200.0, "Age in years at which it flowers, or first flowers.", "flowers")
    flower_from: float = P(0.24, 0.0, 1.0, "Time of year at which the stalk comes up, 0 to 1.", "flowers")
    flower_time: float = P(0.40, 0.02, 1.5, "How long it takes from there to the last flower, in years.", "flowers")
    stalk_height: float = P(6.5, 0.05, 15.0, "Height in meters of the finished stalk.", "flowers")
    stalk_radius: float = P(0.065, 0.001, 0.4, "Radius in meters at its foot.", "flowers")
    branches: int = P(24, 0, 80, "Side branches of a mast.", "flowers")
    flower_length: float = P(0.075, 0.005, 0.3, "Length in meters of one flower.", "flowers")
    flower_count: int = P(34, 1, 400, "Flowers on each branch of a mast, or on the whole spike.", "flowers")
    flower_color: str = P("#cfc04a", doc="Color of an open flower.", group="flowers")
    bud_color: str = P("#8e9c4e", doc="Color of a bud.", group="flowers")


class Head:
    """One rosette of the plant: the old one in the middle, or a young one beside it."""

    def __init__(self, plant: "Rosette", number: int, at: np.ndarray, years: float, share: float):
        p, seed = plant.p, plant.seed
        self.number, self.at, self.years, self.share = number, at, years, share
        count = p.leaves_per_year * years + 5.0
        keep = p.leaves * (0.35 + 0.65 * ramp(years, 0.0, 1.6 * p.half_grown))
        first = max(int(np.floor(count - keep - p.skirt - 8.0)), 0)
        n = np.arange(first, int(np.floor(count)) + 1)
        self.n = n = n[count - n > 0.0]
        c = lambda k: chance(n + 100_000 * number, 500 + k, seed)
        j = lambda k: 2.0 * c(k) - 1.0
        self.past = past = count - n
        born = np.maximum((n - 5.0) / p.leaves_per_year, 0.0)
        big = (born + 0.25) ** 1.6
        size = big / (big + p.half_grown ** 1.6)
        self.length = p.leaf_length * share * (0.03 + 0.97 * size) * (1.0 + 0.10 * p.unruly * j(0)) * ramp(past, 0.0, 4.0 + 0.6 * p.spear) ** 0.8
        self.dead = np.maximum(ramp(past, 0.90 * keep, 1.10 * keep + 1.0), plant.dying * ramp(past / keep + 0.35 * plant.dying, 0.2, 0.9))
        gone = ramp(past, keep + p.skirt, keep + p.skirt + 7.0)
        self.length = self.length * (1.0 - gone)
        lying = np.clip((past - 0.8 * p.spear) / np.maximum(keep - 0.8 * p.spear, 1.0), 0.0, 1.35)
        out = ramp(past, 0.45 * p.spear, 1.2 * p.spear + 4.0)
        self.lean = np.radians(out * p.inner + (p.spread - p.inner) * lying ** 0.85 + 7.0 * p.unruly * j(1) * out + 26.0 * self.dead)
        self.around = n * GOLDEN + 0.10 * p.unruly * j(2) + 2.0 * np.pi * chance(number, 511, seed)
        grown = np.clip(self.length / p.leaf_length, 0.0, 1.2)
        self.curve = np.radians(p.recurve * (1.0 + 0.7 * p.unruly * j(3)) + 40.0 * self.dead) * ramp(past, 5.0, 0.55 * keep) * grown ** 0.7
        self.fold = np.radians(58.0) * (c(4) < p.folded) * ramp(past, 0.42 * keep, 0.62 * keep) * ramp(grown, 0.4, 0.8)
        self.fold_at = 0.42 + 0.25 * c(5)
        self.twist = np.radians(26.0) * p.unruly * j(6) * out
        self.sway = np.radians(9.0) * p.unruly * j(7) * out
        self.roll = 1.0 - ramp(past, 0.55 * p.spear, 1.2 * p.spear + 3.0)
        self.keep = keep
        self.core = p.core * p.leaf_length * share * (0.04 + 0.96 * ramp(years, 0.0, 2.2 * p.half_grown))
        self.ids = n + 100_000 * number


class Rosette:
    """A grown plant of this form."""

    def __init__(self, p: RosetteParams, moment: Moment, seed: int, place: Place):
        self.p, self.moment, self.seed, self.place = p, moment, int(seed), place
        self.water = water_at(moment.season) if p.water is None else p.water
        self.years = moment.grown(p.grow_from, p.grow_until)
        since = moment.lived - (p.flower_age - 1.0 + p.flower_from)
        self.since = since if p.flowering == "mast" else None
        self.dying = float(ramp(since, 0.55 * p.flower_time, 1.6 * p.flower_time + 0.5)) if p.flowering == "mast" else 0.0
        self.heads = [Head(self, 0, np.zeros(3), self.years, 1.0)]
        for k in range(p.offsets):
            c = lambda i: float(chance(k, 520 + i, seed))
            years = self.years - p.offset_age * (1.0 + 0.55 * k * (0.6 + 0.8 * c(0)))
            if years <= 0.0:
                break
            far = p.leaf_length * (0.34 + 0.34 * c(1))
            a = k * 2.39996 + 1.2 * c(2)
            x, y = far * np.cos(a), far * np.sin(a)
            self.heads.append(Head(self, k + 1, np.array([x, y, float(place.floor(x, y)[0])]), years, 0.28 + 0.30 * c(3)))

    # ------------------------------------------------------------------- one leaf
    def _outline(self, q: np.ndarray) -> np.ndarray:
        """Half the width of a leaf along its length, 0 to 1."""
        p = self.p
        if p.widest < 0.15:                                             # tapers all the way
            w = np.interp(q, [0.0, 0.12, 0.35, 0.6, 0.8, 0.92, 1.0], [1.0, 0.98, 0.84, 0.58, 0.30, 0.13, 0.02])
        else:
            m = p.widest
            w = np.interp(q, [0.0, 0.10, 0.45 * m, 0.8 * m, m, m + 0.45 * (1.0 - m), m + 0.8 * (1.0 - m), 1.0],
                          [min(1.35 * p.waist, 1.0), 1.12 * p.waist, p.waist * 1.08, 0.93, 1.0, 0.70, 0.27, 0.03])
        return w

    def _smooth_outline(self, q: np.ndarray) -> np.ndarray:
        table = np.linspace(0.0, 1.0, 401)
        w = self._outline(table)
        soft = np.convolve(np.pad(w, 24, mode="edge"), np.hanning(49) / np.hanning(49).sum(), mode="valid")
        w = np.where(table > 0.9, w + (soft - w) * np.clip((1.0 - table) / 0.1, 0.0, 1.0), soft)
        return np.interp(q, table, w)

    def _middle(self, head: Head, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The midrib of every leaf of a head at places ``q``: points, and the directions along it, across it and out of its upper face."""
        p = self.p
        fine = np.linspace(0.0, 1.0, 61)
        curl = head.lean[:, None] + head.curve[:, None] * (0.25 * fine + 0.75 * fine ** 2.2)[None]
        curl = curl + head.fold[:, None] * ramp((fine[None] - head.fold_at[:, None]) / 0.09, -1.0, 1.0)
        curl = np.minimum(curl, np.radians(172.0))
        side = head.around[:, None] + head.sway[:, None] * fine[None]
        way = np.stack([np.sin(curl) * np.cos(side), np.sin(curl) * np.sin(side), np.cos(curl)], -1)
        step = (0.5 * (way[:, 1:] + way[:, :-1])) * (head.length[:, None, None] / 60.0)
        points = np.concatenate([np.zeros((len(head.n), 1, 3)), np.cumsum(step, axis=1)], axis=1)
        # inner leaves stand on the top of the heart, the oldest around its foot
        ring = head.core * np.minimum(1.0, np.sqrt(head.past / max(0.5 * head.keep, 1.0)))
        high = 1.5 * head.core * np.clip(1.0 - head.past / head.keep, 0.0, 1.0)
        points = points + np.stack([ring * np.cos(head.around), ring * np.sin(head.around), high], -1)[:, None] + head.at
        # leaves that come down to the ground lie on it
        level = self.place.floor(points[..., 0].ravel(), points[..., 1].ravel()).reshape(points.shape[:2])
        level = level + 0.5 * p.thickness * p.leaf_width * head.length[:, None] * (1.0 - 0.8 * fine)[None]
        soft = 0.012 + 0.02 * head.length[:, None]
        over = (points[..., 2] - level) / soft
        points[..., 2] = level + soft * np.logaddexp(over, -1.0)
        pick = lambda v: np.stack([np.stack([np.interp(q, fine, v[i, :, k]) for k in range(3)], -1) for i in range(len(v))])
        points = pick(points)
        along = unit(np.gradient(points, q, axis=1) + 1e-9)
        across = pick(np.stack([-np.sin(side), np.cos(side), 0.0 * side], -1))
        up = unit(np.cross(along, across))
        across = np.cross(up, along)
        turn = head.twist[:, None] * q[None] ** 1.4
        across, up = np.cos(turn)[..., None] * across + np.sin(turn)[..., None] * up, np.cos(turn)[..., None] * up - np.sin(turn)[..., None] * across
        return points, along, across, up

    def _shell(self, head: Head, q: np.ndarray, c: np.ndarray, layer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points of every leaf at places ``q`` along and ``c`` across it (-1 to 1), on its upper face where ``layer`` is 1 and its lower one where
        it is -1. Returns them with the way out of the leaf there."""
        p = self.p
        middle, along, across, up = self._middle(head, q)
        lean = 0.82 + 0.36 * self.water
        w = self._smooth_outline(q)
        half = 0.5 * p.leaf_width * head.length[:, None] * w[None] * (1.0 - 0.45 * head.dead[:, None])
        # the gutter: the leaf is bent around a circle, tightly while it is still rolled up in the spike
        gutter = (p.channel * (1.25 - 0.5 * self.water) * (1.0 - 0.35 * q)[None] + 0.9 * head.dead[:, None]) * (1.0 - head.roll[:, None]) + 2.7 * head.roll[:, None]
        gutter = np.maximum(gutter, 0.02)
        arc = gutter[..., None] * c[None, None]
        round_ = (half / gutter)[..., None]
        x, z = round_ * np.sin(arc), round_ * (1.0 - np.cos(arc))
        thick = p.thickness * p.leaf_width * head.length[:, None] * np.interp(q, [0.0, 0.08, 0.3, 0.6, 0.9, 1.0], [1.0, 0.95, 0.62, 0.38, 0.20, 0.06])[None] * lean * (1.0 - 0.72 * head.dead[:, None])
        body = np.maximum(1.0 - np.abs(c) ** 2.3, 0.0) ** 0.6
        off = np.where(layer > 0.0, 0.26, -0.74)[None, None] * body[None, None] * thick[..., None]
        x, z = x - np.sin(arc) * off, z + np.cos(arc) * off
        points = middle[:, :, None] + x[..., None] * across[:, :, None] + z[..., None] * up[:, :, None]
        out = -np.sin(arc)[..., None] * across[:, :, None] + np.cos(arc)[..., None] * up[:, :, None]
        return points, out

    def _leaves(self, eyes: Eyes) -> list[Surface]:
        p, made, horns = self.p, [], []
        for head in self.heads:
            reach = np.stack([np.cos(head.around) * np.sin(head.lean), np.sin(head.around) * np.sin(head.lean), np.cos(head.lean)], -1) * head.length[:, None]
            grain = eyes.grain(head.at + 0.5 * reach, 0.5 * head.length)
            rows = int(np.clip(p.leaf_length * head.share / (6.0 * float(grain.min())), 9, 56))
            across = int(np.clip(p.leaf_width * p.leaf_length * head.share / (4.0 * float(grain.min())), 2, 10))
            q = np.linspace(0.0, 1.0, rows)
            c = -np.cos(np.pi * np.arange(across + 1) / across)
            c = np.r_[c, c[-2:0:-1]]
            layer = np.r_[np.ones(across + 1), -np.ones(across - 1)]
            points, _ = self._shell(head, q, c, layer)
            n, cols = len(head.n), len(c)
            shape = (n, rows, cols)
            qq, cc, ll = np.broadcast_to(q[None, :, None], shape), np.broadcast_to(c[None, None], shape), np.broadcast_to(layer[None, None], shape)
            wide = self._smooth_outline(q)
            each = lambda v: np.broadcast_to(np.asarray(v)[:, None, None], shape).reshape(-1)
            meters = head.length[:, None, None] * qq
            made.append(Surface.of("leaves", "leaf", points.reshape(-1, 3), sheet_faces(rows, cols, n, closed=True), {
                "gs_rest": (np.stack([0.5 * p.leaf_width * head.length[:, None, None] * wide[None, :, None] * cc, 0.01 * ll, meters], -1)
                            + 20.0 * np.stack([chance(head.ids, 530 + k, self.seed) for k in range(3)], -1)[:, None, None]).reshape(-1, 3),
                "gs_along": qq.reshape(-1), "gs_side": cc.reshape(-1), "gs_upper": ll.reshape(-1), "gs_meters": meters.reshape(-1),
                "gs_dead": each(head.dead), "gs_young": each(1.0 - ramp(head.past, 4.0, 0.5 * head.keep)), "gs_rand": each(chance(head.ids, 534, self.seed))}))
            if p.tip_spine > 0.0:
                horns.append(self._tips(head))
        return [Surface.join(made, "leaves")] + ([Surface.join(horns, "tips")] if horns else [])

    def _tips(self, head: Head) -> Surface:
        """The spine at the end of each leaf, and the horn that runs a little way back from it."""
        p = self.p
        middle, along, across, up = self._middle(head, np.array([0.955, 0.985, 1.0]))
        n = len(head.n)
        size = p.tip_spine * np.clip(head.length / p.leaf_length, 0.0, 1.0) ** 0.6 * (head.length > 0.0)
        wide = 0.5 * p.leaf_width * head.length * self._smooth_outline(np.array([0.955]))[0]
        t = np.array([0.0, 0.25, 0.6, 1.0])
        base, way = middle[:, 1], along[:, 1]
        start = middle[:, 0]
        end = base + way * (size + 0.015 * head.length)[:, None]
        spine = start[:, None] + (end - start)[:, None] * t[None, :, None]
        thick = np.minimum(wide, 0.10 * size + 0.25 * wide)[:, None] * np.array([0.9, 0.75, 0.45, 0.02])[None]
        a = 2.0 * np.pi * np.arange(6) / 6
        ring = np.cos(a)[None, :, None] * across[:, 1][:, None] + np.sin(a)[None, :, None] * up[:, 1][:, None]
        points = spine[:, :, None] + thick[..., None, None] * ring[:, None]
        along_ = np.broadcast_to(t[None, :, None], (n, 4, 6))
        return Surface.of("tips", "horn", points.reshape(-1, 3), sheet_faces(4, 6, n, closed=True),
                          {"gs_along": along_.reshape(-1), "gs_dead": np.broadcast_to(head.dead[:, None, None], (n, 4, 6)).reshape(-1)})

    def _teeth(self, eyes: Eyes) -> Scatter | None:
        """The teeth along both edges, each on a small raised foot of the leaf."""
        p = self.p
        if p.tooth <= 0.0:
            return None
        points, out, along, scale, ids = [], [], [], [], []
        for head in self.heads:
            q = np.linspace(0.02, 0.97, 90)
            edge, _ = self._shell(head, q, np.array([-1.0, 1.0, -0.9, 0.9]), np.ones(4))
            way = self._middle(head, q)[1]
            for i in range(len(head.n)):
                if head.length[i] < 0.02:
                    continue
                gap = p.tooth_spacing * (0.35 + 0.65 * min(head.length[i] / p.leaf_length, 1.0))
                s = np.arange(0.04, 0.955, gap / head.length[i])
                s = s + 0.35 * gap / head.length[i] * (chance(np.arange(len(s)) + 1000 * head.ids[i], 540, self.seed) - 0.5)
                pick = lambda v: np.stack([np.interp(s, q, v[:, k]) for k in range(3)], -1)
                for e in (0, 1):
                    points.append(pick(edge[i, :, e]))
                    out.append(pick(edge[i, :, e] - edge[i, :, e + 2]))
                    along.append(pick(way[i]))
                    code = 2000 * head.ids[i] + 1000 * e + np.arange(len(s))
                    ids.append(code)
                    scale.append((0.35 + 0.65 * min(head.length[i] / p.leaf_length, 1.0)) * (0.55 + 0.9 * chance(code, 541, self.seed)) * (1.0 - 0.6 * ramp(s, 0.6, 1.0)) * ramp(head.past[i], 1.0, 5.0))
        points, out, along, scale, ids = (np.concatenate(v) for v in (points, out, along, scale, ids))
        grain = eyes.grain(points)
        # a tooth of less than a pixel is left to the color of the edge
        shown = (chance(ids, 542, self.seed) > (grain / p.tooth - 0.5) / 0.7) & (scale > 0.03)
        if not shown.any():
            return None
        shapes = [_tooth(p.tooth, k) for k in range(4)]
        return Scatter("teeth", f"teeth {p.tooth}", shapes, points[shown], frames(unit(out), along)[shown], scale[shown],
                       (chance(ids, 543, self.seed)[shown] * 4).astype(np.int64), {"gs_rand": chance(ids, 544, self.seed)[shown]})

    # ------------------------------------------------------------------ what a form offers
    @property
    def foot(self) -> float:
        return 0.45 * float(self.heads[0].length.max(initial=0.0))

    def bounds(self) -> np.ndarray:
        ends = [np.concatenate([self._middle(head, np.linspace(0.0, 1.0, 9))[0].reshape(-1, 3) for head in self.heads])]
        low, high = ends[0].min(0), ends[0].max(0)
        stalk = self._stalk_now()
        if stalk is not None:
            high[2] = max(high[2], stalk["height"] * 1.04)
        low[2] = 0.0
        return np.stack([low, np.maximum(high, low + 1e-3)])

    def facts(self) -> dict:
        low, high = self.bounds()
        old = self.heads[0]
        return {"height_m": round(float(high[2]), 4), "width_m": round(float(max(high[:2] - low[:2])), 4), "leaves": int((old.dead < 0.5).sum()),
                "longest_leaf_m": round(float(old.length.max(initial=0.0)), 4), "young_plants": len(self.heads) - 1, "water": round(self.water, 3)}

    def parts(self, eyes: Eyes) -> list:
        out = self._leaves(eyes)
        teeth = self._teeth(eyes)
        if teeth is not None:
            out.append(teeth)
        out += self._stalk(eyes)
        return out

    # ----------------------------------------------------------------------- flowers
    def _stalk_now(self) -> dict | None:
        """How far the flower stalk has come: its height, how dry it is, and the share of the flowering that is over."""
        p = self.p
        if p.flowering == "none":
            return None
        if p.flowering == "mast":
            t = self.since / p.flower_time
            if t <= 0.0:
                return None
            fall = float(ramp(self.since, 2.6, 3.4))
            if fall >= 1.0:
                return None
            strength = 1.0
        else:
            t = (np.mod(self.moment.season - p.flower_from + 0.2, 1.0) - 0.2) / p.flower_time
            strength = float(ramp(self.moment.lived, p.flower_age, p.flower_age + 3.0))
            if t <= 0.0 or strength <= 0.0 or t > 1.6:
                return None
            fall = float(ramp(t, 1.25, 1.6))
        up = float(ramp(t, 0.0, 0.62))
        return {"t": float(t), "height": p.stalk_height * strength * (0.25 * up + 0.75 * up ** 1.7) * (1.0 - fall), "dry": float(ramp(t, 1.0, 1.35)), "strength": strength, "fall": fall}

    def _stalk(self, eyes: Eyes) -> list[Surface]:
        now, p = self._stalk_now(), self.p
        if now is None or now["height"] < 0.01:
            return []
        mast = p.flowering == "mast"
        high = now["height"]
        grain = float(eyes.grain(np.array([[0.0, 0.0, 0.7 * high]]))[0])
        fine = grain < 0.12 * p.flower_length
        s = np.linspace(0.0, 1.0, 40)
        lean = 0.03 * high * np.stack([np.sin(2.2 * s + 1.0) - np.sin(1.0), np.cos(1.7 * s) - 1.0, 0.0 * s], -1)
        middle = lean + s[:, None] * high * UP + self.heads[0].core * UP
        thick = p.stalk_radius * now["strength"] * (1.0 - now["fall"]) * (0.35 + 0.65 * ramp(now["t"], 0.0, 0.4)) * (1.0 - 0.80 * s ** 1.3)
        green, brown = np.array(hex_rgb(p.bud_color)) * [0.85, 0.85, 1.0], np.array(hex_rgb("#7c6347"))
        stem = green * (1.0 - now["dry"]) + brown * now["dry"]
        pieces = [_tube(middle, thick, 10 if fine else 6, stem)]
        flowers = {k: [] for k in ("at", "way", "when", "id")}
        if mast:
            count = p.branches
            for k in range(count):
                c = lambda i: float(chance(k, 560 + i, self.seed))
                place = 0.52 + 0.46 * (k + 0.5) / count
                grown = float(ramp(now["t"], 0.32 + 0.22 * (k / count), 0.62 + 0.2 * (k / count)))
                if grown <= 0.02:
                    continue
                foot = np.array([np.interp(place, s, middle[:, i]) for i in range(3)])
                a = k * GOLDEN + 0.3 * c(0)
                flat = np.array([np.cos(a), np.sin(a), 0.0])
                long = grown * p.stalk_height * 0.115 * np.sqrt(np.sin(np.pi * np.clip(0.16 + 0.80 * (k + 0.5) / count, 0.0, 1.0))) * (0.85 + 0.3 * c(1))
                t = np.linspace(0.0, 1.0, 9)
                pitch = np.radians(22.0) + np.radians(48.0) * t ** 2
                d = np.cos(pitch)[:, None] * flat + np.sin(pitch)[:, None] * UP
                way = foot + np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (d[1:] + d[:-1]) * long / 8.0, 0)])
                pieces.append(_tube(way, 0.24 * p.stalk_radius * grown * (1.0 - now["fall"]) * (1.0 - 0.5 * t), 6 if fine else 4, stem))
                # flowers stand upright on short twigs at the end, in a flat bunch
                n = p.flower_count
                rho = 0.30 * long * np.sqrt((np.arange(n) + 0.5) / n)
                b = np.arange(n) * GOLDEN
                spot = way[-1] + np.stack([rho * np.cos(b), rho * np.sin(b), 0.10 * long - 0.35 * rho ** 2 / max(0.30 * long, 1e-6)], -1)
                for i in range(0, n, 1 if fine else 3):
                    start = way[-1 - (i % 3)]
                    pieces.append(_tube(np.stack([start, spot[i]]), np.array([0.07, 0.045]) * p.stalk_radius * grown * (1.0 - now["fall"]), 3, stem))
                flowers["at"].append(spot)
                flowers["way"].append(unit(np.stack([0.6 * np.cos(b) * rho / max(0.3 * long, 1e-6), 0.6 * np.sin(b) * rho / max(0.3 * long, 1e-6), np.ones(n)], -1)))
                flowers["when"].append(0.62 + 0.30 * k / count + 0.08 * chance(np.arange(n) + 1000 * k, 561, self.seed))
                flowers["id"].append(np.arange(n) + 1000 * k)
        else:
            n = p.flower_count
            share = (np.arange(n) + 0.5) / n
            place = 0.58 + 0.42 * share ** 0.92
            a = np.arange(n) * GOLDEN
            foot = np.stack([np.interp(place, s, middle[:, i]) for i in range(3)], -1)
            when = 0.45 + 0.45 * share
            hang = ramp(now["t"], when - 0.16, when)                     # buds point up, open flowers hang
            pitch = np.radians(62.0) - np.radians(128.0) * hang
            d = np.stack([np.cos(pitch) * np.cos(a), np.cos(pitch) * np.sin(a), np.sin(pitch)], -1)
            flowers = {"at": [foot + d * np.interp(place, s, thick)[:, None]], "way": [d], "when": [when], "id": [np.arange(n)]}
        if flowers["at"]:
            at, way, when, ids = (np.concatenate(flowers[k]) for k in ("at", "way", "when", "id"))
            age = (now["t"] - when) / 0.12                                # 0 when it opens, 1 when it is over
            size = p.flower_length * now["strength"] * ramp(age, -2.6, -0.1) * (1.0 - ramp(age, 1.6, 3.2) * (0.9 if mast else 1.0)) * (1.0 - now["fall"]) * (0.9 + 0.2 * chance(ids, 562, self.seed))
            keep = size > 0.0015
            if keep.any():
                pieces.append(_bells(at[keep], way[keep], size[keep], ramp(age[keep], -0.25, 0.25), ramp(age[keep], 0.9, 2.0), np.array(hex_rgb(p.bud_color)), np.array(hex_rgb(p.flower_color)),
                                     brown, 0.42 if mast else 0.24, fine))
        return [Surface.join(pieces, "stalk")]


def _tube(middle: np.ndarray, thick: np.ndarray, sides: int, color: np.ndarray) -> Surface:
    d = unit(np.gradient(middle, axis=0) if len(middle) > 2 else np.repeat((middle[1:] - middle[:1]), 2, 0))
    across = unit(np.cross(d, [0.31, 0.94, 0.12]))
    other = np.cross(d, across)
    a = 2.0 * np.pi * np.arange(sides) / sides
    ring = np.cos(a)[None, :, None] * across[:, None] + np.sin(a)[None, :, None] * other[:, None]
    points = middle[:, None] + np.reshape(thick, (-1, 1, 1)) * ring
    n = points.shape[0] * sides
    return Surface.of("stalk", "petal", points.reshape(-1, 3), sheet_faces(len(middle), sides, closed=True),
                      {"gs_color": np.broadcast_to(color, (n, 3)), "gs_soft": np.zeros(n)})


def _bells(at, way, size, opened, wilt, bud, petal, brown, wide: float, fine: bool) -> Surface:
    """Many tube-shaped flowers at once: a closed bud, a tube whose mouth spreads into six lobes with stamens standing out, a dry husk."""
    n = len(at)
    sides = 12 if fine else 5
    t = np.array([0.0, 0.10, 0.35, 0.70, 0.88, 1.0]) if fine else np.array([0.0, 0.3, 0.8, 1.0])
    closed = np.interp(t, [0.0, 0.1, 0.4, 0.8, 1.0], [0.25, 0.62, 0.85, 0.72, 0.05])
    spread_ = np.interp(t, [0.0, 0.1, 0.4, 0.8, 1.0], [0.25, 0.62, 0.80, 0.95, 1.65])
    r = 0.5 * wide * size[:, None] * (closed + (spread_ - closed) * opened[:, None] * 1.0) * (1.0 - 0.6 * wilt[:, None])
    a = 2.0 * np.pi * np.arange(sides) / sides
    lobe = 1.0 - 0.35 * (np.arange(sides) % 2) * (1.0 if fine else 0.0)
    f = frames(way, np.cross(way, [0.3, 0.2, 0.9]))
    long = size[:, None, None] * t[None, :, None] * np.where(t[None, :, None] > 0.95, lobe[None, None], 1.0)
    local = np.stack([r[..., None] * np.cos(a), r[..., None] * np.sin(a), np.broadcast_to(long, (n, len(t), sides))], -1)
    points = at[:, None, None] + np.einsum("nij,nrkj->nrki", f, local)
    color = bud[None] + (petal - bud)[None] * np.maximum(opened, 0.25)[:, None]
    color = color + (brown[None] - color) * wilt[:, None]
    rgb = np.broadcast_to(color[:, None, None], points.shape)
    out = [Surface.of("stalk", "petal", points.reshape(-1, 3), sheet_faces(len(t), sides, n, closed=True), {"gs_color": rgb.reshape(-1, 3), "gs_soft": np.full(n * len(t) * sides, 0.25)})]
    if fine:
        reach = np.linspace(0.6, 1.0, 2)[None] * (1.0 + 0.55 * opened[:, None] * (1.0 - wilt[:, None])) * size[:, None]
        for k in range(6):
            b = 2.0 * np.pi * k / 6
            foot = np.stack([0.32 * r[:, 2] * np.cos(b), 0.32 * r[:, 2] * np.sin(b)], -1)
            tri = 2.0 * np.pi * np.arange(3) / 3
            x = foot[:, None, None, 0] * np.array([1.0, 2.2])[None, :, None] + 0.016 * size[:, None, None] * np.array([1.0, 1.9])[None, :, None] * np.cos(tri)
            y = foot[:, None, None, 1] * np.array([1.0, 2.2])[None, :, None] + 0.016 * size[:, None, None] * np.array([1.0, 1.9])[None, :, None] * np.sin(tri)
            p3 = at[:, None, None] + np.einsum("nij,nrkj->nrki", f, np.stack([x, y, np.broadcast_to(reach[..., None], x.shape)], -1))
            out.append(Surface.of("stalk", "petal", p3.reshape(-1, 3), sheet_faces(2, 3, n, closed=True), {"gs_color": np.broadcast_to(color[:, None, None], p3.shape).reshape(-1, 3), "gs_soft": np.full(n * 6, 0.2)}))
    return Surface.join(out)


def _tooth(size: float, variant: int) -> Surface:
    """One tooth: a flat-sided hook on a broad foot. z points away from the edge, x along the leaf."""
    t = np.linspace(0.0, 1.0, 5)
    a = 2.0 * np.pi * np.arange(6) / 6
    bend = (0.25, -0.15, 0.40, 0.05)[variant]
    r = size * 0.42 * np.array([1.25, 0.72, 0.42, 0.20, 0.01])
    middle = np.stack([size * bend * t ** 2, 0.0 * t, size * (t - 0.12)], -1)
    ring = np.stack([1.25 * np.cos(a), 0.55 * np.sin(a), 0.0 * a], -1)
    points = middle[:, None] + r[:, None, None] * ring[None]
    n = 30
    return Surface.of(f"tooth_{variant}", "horn", points.reshape(-1, 3), sheet_faces(5, 6, closed=True), {"gs_along": np.repeat(t, 6), "gs_dead": np.zeros(n)})


def grow(p: RosetteParams, moment: Moment, seed: int, place: Place) -> Rosette:
    return Rosette(p, moment, seed, place)
