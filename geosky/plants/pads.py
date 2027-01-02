"""Cacti built from flat pads that grow on pads: the prickly pears. Pure NumPy.

Every spring some areoles along the upper rim of last year's pads swell into new pads. A pad reaches its size within a few
months and then only gets thicker; the oldest turn into a corky trunk. Which pads bud, where and how many is settled year by
year from chances that belong to each pad, so the plant at any age is the same plant earlier or later. Pads lean out under
the weight of what stands on them, and those that come down to the ground rest on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import blossom, spines
from .forms import Moment, Place, ramp
from .parts import UP, Eyes, Scatter, Surface, chance, frames, sheet_faces, unit
from .ribbed import water_at


@dataclass
class PadsParams(ParamSet):
    # -------------------------------------------------------------- growth
    height: float = P(1.5, 0.05, 8.0, "Height in meters the plant comes to. Pads near it bud less and less.", "growth")
    reach: float = P(1.3, 0.05, 8.0, "How far it spreads from its foot, in meters.", "growth")
    budding: float = P(1.35, 0.1, 4.0, "New pads that a strong pad of last year carries in spring, on average. 1 gives chains of pads, 2 a thicket.", "growth")
    vigor_years: float = P(4.0, 0.5, 30.0, "Years for which a pad goes on budding. Its chance fades over that time.", "growth")
    trunks: int = P(5, 1, 20, "Pads that come straight from the foot, one after another in the first years. With one the whole shrub stands on a single pad.", "growth")
    trunk: float = P(0.0, 0.0, 1.0, "How far the pads that carry an old plant turn into a trunk: round, thick and brown, and grown together at their joints. 0 leaves them flat pads, 1 is what an old plant of a tree-like species stands on.", "growth")
    trunk_girth: float = P(0.20, 0.02, 1.0, "Diameter in meters that such a trunk comes to.", "growth")
    most_pads: int = P(300, 1, 1500, "No more pads than this.", "growth")
    bud_from: float = P(0.20, 0.0, 1.0, "Time of year at which the first new pads swell, 0 to 1.", "growth")
    bud_until: float = P(0.34, 0.0, 1.0, "Time of year at which the last ones do.", "growth")
    expand: float = P(0.20, 0.02, 1.0, "Share of a year in which a pad reaches its size.", "growth")

    # --------------------------------------------------------------- shape
    pad_length: float = P(0.27, 0.02, 0.8, "Length in meters of a grown pad.", "shape")
    pad_width: float = P(0.78, 0.2, 1.2, "Its width against its length. 0.5 is a slipper, 0.95 nearly round.", "shape")
    pad_thickness: float = P(0.020, 0.003, 0.1, "Its thickness in meters when new. Old pads near the foot are several times as thick.", "shape")
    widest: float = P(0.60, 0.35, 0.8, "Where a pad is widest, from its joint (0) to its tip (1).", "shape")
    fan: float = P(52.0, 0.0, 90.0, "How far from its tip a pad carries new ones, in degrees around the rim.", "shape")
    twist: float = P(48.0, 0.0, 90.0, "How far a new pad turns out of the plane of the one it stands on, in degrees at most. 0 builds a flat fan.", "shape")
    upright: float = P(0.30, 0.0, 1.0, "How far new pads turn up toward the light.", "shape")
    droop: float = P(0.25, 0.0, 3.0, "How far pads lean out under their load.", "shape")
    buckle: float = P(0.35, 0.0, 2.0, "How bent and wavy the pads are.", "shape")
    water: float | None = P(None, 0.0, 1.0, "How full of water the pads are: 0 thin and wrinkled, 1 plump. Leave it empty to follow the season.", "shape")

    # -------------------------------------------------------------- spines
    areole_spacing: float = P(0.030, 0.005, 0.2, "Distance in meters between areoles on a grown pad. They stand in slanting rows.", "spines")
    areole_size: float = P(0.0032, 0.0, 0.02, "Radius in meters of the felted pad with its fine glochids.", "spines")
    spines: int = P(3, 0, 12, "Long spines at an areole.", "spines")
    spine_length: float = P(0.038, 0.001, 0.2, "Their length in meters.", "spines")
    spine_width: float = P(0.0011, 0.0001, 0.01, "Thickness in meters of a spine at its base.", "spines")
    bare: float = P(0.25, 0.0, 1.0, "Share of the areoles without long spines, most of them low on the pad.", "spines")
    spine_color: str = P("#e2d9c2", doc="Color of grown spines.", group="spines")
    spine_young: str = P("#a5673c", doc="Color of spines in their first year.", group="spines")
    spine_old: str = P("#aaa498", doc="Color of old spines.", group="spines")

    # ---------------------------------------------------------------- skin
    color: str = P("#76885d", doc="Color of a grown pad.", group="skin")
    color_young: str = P("#86a456", doc="Color of a new pad.", group="skin")
    wax: float = P(0.45, 0.0, 1.0, "The pale blue bloom of wax. It wears off where pads rub.", "skin")
    cork_age: float = P(9.0, 1.0, 100.0, "Age in years at which a pad near the foot turns to gray-brown cork.", "skin")
    blemish: float = P(0.5, 0.0, 1.0, "Scabs, scratches and sunburn.", "skin")

    # ------------------------------------------------------------- flowers
    flowers: float = P(0.55, 0.0, 1.0, "Share of the areoles along the rim of last year's pads that flower.", "flowers")
    flower_age: float = P(4.0, 0.0, 50.0, "Age in years at which the plant begins to flower.", "flowers")
    flower_from: float = P(0.29, 0.0, 1.0, "Time of year at which the first flower opens, 0 to 1.", "flowers")
    flower_until: float = P(0.42, 0.0, 1.0, "Time of year at which the last one opens.", "flowers")
    flower_days: float = P(1.6, 0.3, 30.0, "Days a flower stays open.", "flowers")
    flower_width: float = P(0.075, 0.005, 0.3, "Width in meters of an open flower.", "flowers")
    flower_color: str = P("#e9c52f", doc="Color of the petals.", group="flowers")
    flower_tip: str = P("#f0cf45", doc="Color toward their ends.", group="flowers")
    fruit_set: float = P(0.8, 0.0, 1.0, "Share of flowers that make a fruit.", "flowers")
    fruit_length: float = P(0.062, 0.005, 0.3, "Length in meters of a ripe fruit.", "flowers")
    fruit_color: str = P("#7a2440", doc="Color of a ripe fruit.", group="flowers")
    fruit_days: float = P(190.0, 5.0, 300.0, "Days from the flower until its fruit is gone.", "flowers")


def outline(v, widest: float) -> np.ndarray:
    """Half the width of a pad along its length, 0 to 1 at the widest: egg-shaped, with a narrow neck at the joint."""
    v = np.clip(np.asarray(v, float), 0.0, 1.0)
    return np.maximum(np.sin(np.pi * v ** (np.log(0.5) / np.log(widest))), 0.0) ** 0.62


class Pads:
    """A grown plant of this form."""

    def __init__(self, p: PadsParams, moment: Moment, seed: int, place: Place):
        self.p, self.moment, self.seed, self.place = p, moment, int(seed), place
        self.water = water_at(moment.season) if p.water is None else p.water
        self.years = max(moment.lived, 0.004)
        self._bud()
        self._stand()

    # ------------------------------------------------------------------- which pads there are
    def _size_at(self, born: float) -> float:
        """Length that a pad which came at that age of the plant grows to. A seedling makes small ones."""
        return self.p.pad_length * (0.24 + 0.76 * float(ramp(born, -1.0, 5.0)))

    def _bud(self) -> None:
        """Year by year: who carries new pads, where on the rim, and turned how."""
        p, seed = self.p, self.seed
        c = lambda pad, k: float(chance(np.array([pad]), 400 + k, seed)[0])
        born, parent, rim, size = [0.0], [-1], [0.0], [self._size_at(0.0)]

        def upright(k: int) -> tuple[np.ndarray, np.ndarray]:
            """Foot and frame of a pad that comes from the ground."""
            a, spin = k * 2.39996 + c(k, 1), np.pi * c(k, 8)
            out = np.array([np.cos(a), np.sin(a), 0.0])
            axis = unit(UP + (0.45 * out if k else 0.0))
            wide = np.array([np.cos(spin), np.sin(spin), 0.0])
            wide = unit(wide - (wide @ axis) * axis)
            return (0.09 + 0.20 * c(k, 9)) * out * (k > 0) * min(1.0, 4.0 * p.pad_length), np.stack([wide, np.cross(axis, wide), axis], axis=1)

        foot, first = upright(0)
        turn, at, frame = [first], [foot], [first]                        # turn is against the parent, frame in the world before any sagging
        middle = [size[0] * 0.5 * UP]
        kids: list[list[float]] = [[]]
        year = 1
        while year - 1 < self.years and len(born) < p.most_pads:
            if year % 2 == 0 and year // 2 < p.trunks:
                foot, mine = upright(year // 2)
                born.append(year + p.bud_from + (p.bud_until - p.bud_from) * c(year, 10))
                size.append(self._size_at(year))
                for column, value in ((parent, -1), (rim, 0.0), (turn, mine), (at, foot), (frame, mine), (middle, foot + 0.5 * size[-1] * mine[:, 2]), (kids, [])):
                    column.append(value)
            for j in range(len(born)):
                age = year + p.bud_from - born[j]
                if age < 0.6 or len(born) >= p.most_pads:
                    continue
                tip = at[j] + size[j] * frame[j][:, 2]
                room = 0.05 + 0.95 * (1.0 - ramp(tip[2] / p.height, 0.45, 0.85)) * (1.0 - ramp(np.hypot(tip[0], tip[1]) / p.reach, 0.45, 0.85))
                want = p.budding * room * np.exp(-(age - 0.9) / p.vigor_years * 1.6) * (1.25 if len(kids[j]) == 0 else 0.55)
                key = j * 131 + year
                many = int(want + c(key, 2))
                for n in range(min(many, 3)):
                    if len(kids[j]) >= 4 or len(born) >= p.most_pads:
                        break
                    q = key * 7 + n
                    angle = np.radians(p.fan) * (2.0 * c(q, 3) - 1.0)
                    if any(abs(angle - other) < 0.62 for other in kids[j]):
                        angle = float(np.clip(-angle * 1.2, -np.radians(p.fan), np.radians(p.fan)))
                        if any(abs(angle - other) < 0.5 for other in kids[j]):
                            continue
                    # out from the rim in the plane of the pad, then turned about its own axis and up toward the light
                    out = np.cos(angle) * frame[j][:, 2] + np.sin(angle) * frame[j][:, 0]
                    face = frame[j][:, 1]
                    axis = unit(out + p.upright * UP + 0.42 * (2.0 * c(q, 4) - 1.0) * face)
                    if axis[2] < -0.25:
                        continue
                    roll = np.radians(p.twist) * (2.0 * c(q, 5) - 1.0)
                    wide = unit(np.cross(face, axis))
                    normal = np.cross(axis, wide)
                    wide, normal = np.cos(roll) * wide + np.sin(roll) * normal, np.cos(roll) * normal - np.sin(roll) * wide
                    mine = np.stack([wide, normal, axis], axis=1)
                    long = self._size_at(year) * (0.82 + 0.36 * c(q, 6))
                    foot = at[j] + frame[j] @ (self._rim(angle) * size[j])
                    center = foot + 0.55 * long * axis
                    near = np.linalg.norm(np.array(middle) - center, axis=1) < 0.27 * (np.array(size) + long)
                    near[j] = False
                    if near.any() or center[2] < 0.12 * long:
                        continue
                    born.append(year + p.bud_from + (p.bud_until - p.bud_from) * c(q, 7))
                    parent.append(j)
                    rim.append(angle)
                    size.append(long)
                    turn.append(frame[j].T @ mine)
                    at.append(foot)
                    frame.append(mine)
                    middle.append(center)
                    kids[j].append(angle)
                    kids.append([])
            year += 1
        born = np.array(born)
        # what has not come yet is dropped; a pad always comes after the one it stands on
        come = born <= self.years
        here = np.cumsum(come) - 1
        self.ids = np.nonzero(come)[0]
        self.parent = np.array([here[parent[i]] if parent[i] >= 0 else -1 for i in self.ids])
        self.born, self.rim = born[come], np.array(rim)[come]
        self.full, self.turn, self.root = np.array(size)[come], np.array(turn)[come], np.array(at)[come]

    def _rim(self, angle) -> np.ndarray:
        """A place on the rim, ``angle`` radians from the tip as seen from the middle of the pad, for a pad 1 long."""
        p = self.p
        v = np.linspace(0.0, 1.0, 200)
        half = 0.5 * p.pad_width * outline(v, p.widest)
        seen = np.arctan2(half, v - 0.52)
        side = np.sign(angle) if angle else 1.0
        at = float(np.interp(abs(angle), seen[::-1], v[::-1]))
        return np.array([side * 0.96 * np.interp(at, v, half), 0.0, at * 0.985])

    # --------------------------------------------------------------------- where they stand
    def _stand(self) -> None:
        """Sizes of the day, and the pads leaning under what they carry, down to the ground where they reach it."""
        p = self.p
        age = self.years - self.born
        self.age = age
        # the small pads of a seedling go on growing while they turn into the trunk
        late = 0.7 * np.maximum(p.pad_length / self.full - 1.0, 0.0) * ramp(age, 0.8, 10.0)
        self.size = self.full * (1.0 + late) * ramp(age, -0.02, p.expand) ** 0.8
        plump = 0.82 + 0.36 * self.water
        self.thick = np.minimum(p.pad_thickness * (self.full / p.pad_length) * (0.35 + 0.65 * ramp(age, 0.0, 0.4)) * (1.0 + 0.16 * np.maximum(age - 0.5, 0.0)) * plump, 0.42 * self.size)
        n = len(age)
        attach = np.array([self._rim(a) for a in self.rim])
        self.wood = np.zeros(n)
        place, frame = np.zeros((n, 3)), np.zeros((n, 3, 3))

        def lay(bend) -> None:
            for i in range(n):
                j = self.parent[i]
                if j < 0:
                    place[i], base = self.root[i] - 0.10 * self.size[i] * self.turn[i][:, 2], self.turn[i]
                    place[i][2] += float(self.place.floor(place[i][0], place[i][1])[0])
                else:
                    at = attach[i] * self.size[j]
                    if self.wood[j] > 0.0:                                 # what grows on the trunk sits on its skin, or goes on with it
                        at = at * [1.0 - 0.62 * self.wood[j], 1.0, 1.0 - 0.10 * self.wood[j]]
                    place[i], base = place[j] + frame[j] @ at, frame[j] @ self.turn[i]
                axis = base[:, 2]
                flat = np.hypot(axis[0], axis[1])
                if bend is not None and j >= 0:
                    rise = np.arctan2(axis[2], flat) - bend[i]
                    level = float(self.place.floor(*(place[i][:2] + 0.8 * self.size[i] * axis[:2]))[0])
                    low = level + 0.30 * 0.5 * p.pad_width * self.size[i] * abs(base[2, 0]) + 0.5 * self.thick[i] - place[i][2]
                    rest = np.arcsin(np.clip(low / max(self.size[i], 1e-6), -1.0, 0.95))
                    soft = 0.10
                    rise = soft * np.logaddexp(rise / soft, rest / soft)   # it comes to rest without a jolt
                    way = np.array([axis[0], axis[1], 0.0]) / max(flat, 1e-6) if flat > 1e-6 else np.array([1.0, 0.0, 0.0])
                    base = _turned(axis, np.cos(rise) * way + np.sin(rise) * UP) @ base
                frame[i] = base

        lay(None)
        weight = self.size ** 2 * np.maximum(self.thick, 1e-6) * p.pad_width
        load, lever = weight.copy(), weight[:, None] * (place + 0.5 * self.size[:, None] * frame[:, :, 2])
        for i in range(n - 1, 0, -1):
            j = self.parent[i]
            if j >= 0:
                load[j] += load[i]
                lever[j] += lever[i]
        out = np.linalg.norm((lever / load[:, None] - place)[:, :2], axis=1)
        joint = 0.35 * p.pad_width * self.size * (self.thick * 1.3) ** 2 + 1e-12
        bend = 0.55 * np.tanh(p.droop * 0.012 * load * out / joint)
        if p.trunk > 0.0:                                                  # the pads that carry the most are wood by now, and wood does not give
            self.wood = p.trunk * ramp(age, 0.6 * p.cork_age, 2.2 * p.cork_age) * ramp(load / np.maximum(weight, 1e-12) / (1.0 + 0.16 * np.maximum(age, 0.0)), 1.2, 5.0)
            self.stout = 0.5 * p.trunk_girth * ramp(age, 0.0, 5.0 * p.cork_age) ** 0.6 * np.clip((load / max(load.max(), 1e-12)) ** 0.22, 0.45, 1.0)
            self.collar = self._collars(load)
            bend = bend * (1.0 - 0.9 * self.wood)
        lay(bend)
        self.at, self.frame, self.load = place, frame, load
        # wood comes with years and load: the pads at the foot carry the plant
        self.cork = np.maximum(ramp(age, p.cork_age, 2.4 * p.cork_age) * ramp(load / np.maximum(weight, 1e-12), 2.0, 9.0), ramp(self.wood, 0.1, 0.7))

    def _collars(self, load: np.ndarray) -> np.ndarray:
        """How much wider than itself a piece of trunk is where it leaves the one below. The piece that carries the most goes on from the full width."""
        heaviest = np.zeros(len(load))
        up = self.parent >= 0
        np.maximum.at(heaviest, self.parent[up], load[up])
        below = np.where(up, self.parent, 0)
        main = np.where(up, ramp(load / np.maximum(heaviest[below], 1e-12), 0.5, 1.0), 0.0)
        wide = np.clip(0.97 * self.stout[below] / np.maximum(self.stout, 1e-6), 1.0, 1.7)
        return np.where(up, 1.0 + (wide - 1.0) * (0.35 + 0.65 * main), 1.0)

    # ------------------------------------------------------------------ the skin of a pad
    def _skin(self, pad: np.ndarray, v: np.ndarray, u: np.ndarray, side: np.ndarray) -> np.ndarray:
        """Points on pads: ``v`` along the pad, ``u`` across it from -1 to 1 of its width there, ``side`` 1 or -1 for its two faces, or
        between for the rim. All arrays of one shape, ``pad`` their pad."""
        p = self.p
        c = lambda k: chance(self.ids, 430 + k, self.seed)[pad]
        length, thick = self.size[pad], self.thick[pad]
        shut = np.clip(v / 0.02, 0.0, 1.0) ** 0.5                         # the foot is closed, inside the pad below
        half = outline(v, p.widest)
        cork = self.cork[pad]
        neck = 0.16 + 0.55 * cork
        half = np.maximum(half, neck * np.sqrt(np.clip(1.0 - v / 0.6, 0.0, 1.0)) * (v < 0.6))
        x = shut * 0.5 * p.pad_width * length * half * u * (1.0 + 0.035 * np.sin(5.0 * v * np.pi + 6.28 * c(0)) * p.buckle * 2.0)
        round_ = np.clip(outline(v, p.widest), 0.0, 1.0) ** 0.55
        y = shut * 0.5 * thick * np.maximum(round_, 0.75 * np.clip(1.0 - v / 0.35, 0.0, 1.0)) * side * (1.0 + cork)
        bow = p.buckle * length * (0.10 * (c(1) - 0.5) * 4.0 * (v - 0.5) ** 2 * 2.0 + 0.10 * (c(2) - 0.5) * (u * half) ** 2 * 2.0
                                   + 0.028 * np.sin(7.0 * v + 3.0 * u * half + 6.28 * c(3)) + 0.05 * (c(4) - 0.5) * u * half * (v - 0.4) * 4.0)
        y = y + bow * np.clip(v / 0.3, 0.0, 1.0)
        z = (1.035 * v - 0.035) * length
        if p.trunk > 0.0:
            # a thick, round piece of trunk, a little drawn in at both joints, whose ends are hidden in its neighbors
            w = self.wood[pad]
            a = np.arctan2(side, u)
            inner = np.clip(v, 0.0, 1.0)
            joints = (1.0 - 0.10 * inner ** 5) * (1.0 + (self.collar[pad] - 1.0) * np.exp(-(inner / 0.24) ** 1.5))
            knots = 1.0 + 0.055 * np.sin(2.0 * a + 6.28 * c(5)) + 0.040 * np.sin(3.0 * a + 9.0 * v + 6.28 * c(6)) + 0.025 * np.sin(5.0 * a - 7.0 * v + 6.28 * c(7))
            root = self.parent[pad] < 0
            foot = root * np.exp(-inner / 0.40)                            # roots spread at the ground
            joints = joints + foot * (0.34 + 0.18 * np.sin(4.0 * a + 6.28 * c(8)) + 0.08 * np.sin(7.0 * a + 6.28 * c(9)))
            # both ends are round, so that no edge shows where the next piece leans away
            cap = np.maximum((inner - 0.76) / 0.24, 0.0)
            cap = np.where(root, cap, np.maximum(cap, 1.0 - inner / 0.16))
            r = self.stout[pad] * joints * knots * np.clip(1.0 - cap ** 2.4, 0.0, 1.0) ** (1.0 / 2.4) * shut
            x, y = x + w * (r * np.cos(a) - x), y + w * (r * np.sin(a) - y)
            z = z + w * (-(0.10 + 0.22 * (self.parent[pad] < 0)) * length * (1.0 - v) ** 4 + 0.35 * r * np.clip((v - 0.8) / 0.2, 0.0, 1.0))
        local = np.stack([x, y, z], -1)
        return self.at[pad] + np.einsum("...ij,...j->...i", self.frame[pad], local)

    def surface(self, eyes: Eyes) -> Surface:
        p = self.p
        center = self.at + 0.5 * self.size[:, None] * self.frame[:, :, 2]
        grain = eyes.grain(center, 0.5 * self.size)
        want = self.size / np.maximum(3.0 * grain, 1e-6)
        pieces = []
        for rows, cols, low, high in ((9, 8, 0.0, 9.0), (15, 16, 9.0, 22.0), (27, 28, 22.0, 48.0), (45, 44, 48.0, np.inf)):
            pads = np.nonzero((want >= low) & (want < high))[0]
            if not len(pads):
                continue
            # rows crowd toward both ends, where the outline turns
            t = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, rows))
            v = 0.35 * np.linspace(0.0, 1.0, rows) + 0.65 * t
            a = 2.0 * np.pi * np.arange(cols) / cols
            u, side = np.cos(a), np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.72
            pad = np.broadcast_to(pads[:, None, None], (len(pads), rows, cols))
            vv, uu, ss = (np.broadcast_to(x, pad.shape) for x in (v[None, :, None], u[None, None, :], side[None, None, :]))
            points = self._skin(pad, vv, uu, ss)
            spot = 30.0 * np.stack([chance(self.ids, 440 + k, self.seed)[pad] for k in range(3)], -1)
            rest = np.stack([0.5 * p.pad_width * uu * outline(vv, p.widest), 0.03 * ss, vv], -1) * self.full[pad][..., None] + spot
            if p.trunk > 0.0:                                              # bark is laid around a trunk, not over the two faces of a pad
                girth, w = 0.5 * p.trunk_girth, self.wood[pad][..., None]
                around = np.stack(np.broadcast_arrays(girth * uu, girth * np.broadcast_to(np.sin(a), pad.shape), vv * self.size[pad]), -1)
                rest = rest + w * (around + spot - rest)
            faces = sheet_faces(rows, cols, len(pads), closed=True)
            each = lambda x: np.asarray(x)[pad].reshape(-1)
            near = spines.veil(grain, p.spine_width)
            pieces.append(Surface.of("pads", "pad", points.reshape(-1, 3), faces, {
                "gs_rest": rest.reshape(-1, 3), "gs_edge": np.abs(uu).reshape(-1), "gs_along": vv.reshape(-1), "gs_years": each(self.age), "gs_cork": each(self.cork),
                "gs_fuzz": each(near), "gs_rand": each(chance(self.ids, 450, self.seed)),
                "gs_wrinkle": each(np.full(len(self.age), max(0.0, 1.0 - 1.6 * self.water)))}))
        return Surface.join(pieces, "pads")

    # ----------------------------------------------------------------- areoles
    def _lattice(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Areoles of one pad: slanting rows on both faces, and one row along the rim. Returns v, u and side."""
        p = self.p
        step = p.areole_spacing / p.pad_length
        v, u, side = [], [], []
        rows = np.arange(0.10, 0.97, step * 0.80)
        for face in (1.0, -1.0):
            for r, at in enumerate(rows):
                half = 0.5 * p.pad_width * float(outline(at, p.widest))
                shift = 0.5 * step * (r % 2) + (0.25 * step if face < 0 else 0.0)
                x = np.arange(-np.ceil(half / step) * step, half + step, step) + shift
                x = x[np.abs(x) < half - 0.35 * step]
                v.append(np.full(len(x), at))
                u.append(x / max(half, 1e-9))
                side.append(np.full(len(x), face))
        at = np.linspace(0.0, 1.0, 400)
        half = 0.5 * p.pad_width * outline(at, p.widest)
        run = np.r_[0.0, np.cumsum(np.hypot(np.diff(at), np.diff(half)))]
        spots = np.interp(np.arange(run[60], run[-1], step * 0.95), run, at)
        for edge in (1.0, -1.0):
            v.append(spots)
            u.append(np.full(len(spots), edge))
            side.append(np.zeros(len(spots)))
        return np.concatenate(v), np.concatenate(u), np.concatenate(side)

    def areoles(self) -> dict:
        v, u, side = self._lattice()
        n, m = len(self.ids), len(v)
        pad = np.repeat(np.arange(n), m)
        v, u, side = np.tile(v, n), np.tile(u, n), np.tile(side, n)
        ids = np.repeat(self.ids, m) * 1000 + np.tile(np.arange(m), n)
        lens = side * np.clip(1.0 - np.abs(u) ** 2.6, 0.0, 1.0) ** 0.42
        points = self._skin(pad, v, u, lens)
        e = 0.02
        dv = self._skin(pad, np.minimum(v + e, 1.0), u, lens) - self._skin(pad, np.maximum(v - e, 0.0), u, lens)
        du = self._skin(pad, v, u + e, lens) - self._skin(pad, v, u - e, lens)
        normal = unit(np.cross(du, dv)) * -np.where(side == 0.0, 1.0, side)[:, None]
        rim = side == 0.0
        wide = self.frame[pad][:, :, 0] * (u * np.clip(1.0 - v, 0.0, 1.0) ** 0.5)[:, None] + self.frame[pad][:, :, 2] * (v - 0.45)[:, None]
        normal = np.where(rim[:, None], unit(wide), normal)
        return {"points": points, "outward": normal, "along": self.frame[pad][:, :, 2], "ids": ids, "pad": pad, "v": v, "rim": rim, "u": u}

    @property
    def foot(self) -> float:
        return 0.6 * self.p.pad_length

    def bounds(self) -> np.ndarray:
        middle = self.at + 0.55 * self.size[:, None] * self.frame[:, :, 2]
        half = 0.5 * self.size[:, None]
        low, high = (middle - half).min(0), (middle + half).max(0)
        low[2] = 0.0
        return np.stack([low, high])

    def facts(self) -> dict:
        low, high = self.bounds()
        return {"height_m": round(float(high[2]), 4), "width_m": round(float(max(high[:2] - low[:2])), 4), "pads": len(self.ids),
                "new_pads": int((self.age < 1.0).sum()), "water": round(self.water, 3)}

    def needles(self) -> list[spines.Needles]:
        p = self.p
        return [spines.Needles(7, 0.0045, 40.0, p.spines, p.spine_length, 46.0, p.spine_width, 0.42, 0.35, 0.05, 0.0, p.areole_size),
                spines.Needles(9, 0.0045, 40.0, 0, p.spine_length, 46.0, p.spine_width, 0.42, 0.35, 0.05, 0.0, p.areole_size)]

    def parts(self, eyes: Eyes) -> list:
        p, seed = self.p, self.seed
        out = [self.surface(eyes)]
        a = self.areoles()
        level, shown = spines.level_of(eyes.grain(a["points"]), p.spine_width, a["ids"], seed)
        grown = (self.size / p.pad_length)[a["pad"]]
        old = self.cork[a["pad"]]
        scale = np.minimum(grown, 1.15) * ramp(self.age[a["pad"]], 0.0, 1.4 * p.expand) * (0.75 + 0.5 * chance(a["ids"], 75, seed)) * (1.0 - ramp(1.2 * old - chance(a["ids"], 74, seed), -0.1, 0.1))
        kind = (chance(a["ids"], 76, seed) < p.bare * 2.0 * (1.0 - a["v"])).astype(np.int64)
        use = shown & (scale > 0.03)
        if use.any():
            out.append(Scatter("spines", "pads " + repr(self.needles()), spines.shapes_of(self.needles()), a["points"][use], frames(a["outward"], a["along"])[use],
                               scale[use], spines.index(kind, level, a["ids"], seed)[use], {"gs_years": self.age[a["pad"]][use], "gs_rand": chance(a["ids"], 77, seed)[use]}))
        bloom = self._flowers(a, eyes)
        if bloom is not None:
            out.append(bloom)
        return out

    def _flowers(self, a: dict, eyes: Eyes) -> Surface | None:
        """Along the upper rim of the pads of last year."""
        p, seed = self.p, self.seed
        ready = float(ramp(self.years, p.flower_age, p.flower_age + 2.0))
        if p.flowers <= 0.0 or ready <= 0.0:
            return None
        kind = blossom.Bloom(width=p.flower_width, tube=0.62 * p.fruit_length, swollen=0.30 * p.fruit_length / p.flower_width, petals=18, petal_width=0.74, color=p.flower_color, tip=p.flower_tip, outer="#8a9348",
                             stamens=110, stamen_color="#d9b52c", days=p.flower_days, fruit_length=p.fruit_length, fruit_width=0.62 * p.fruit_length, fruit_color="#7f8f4e",
                             ripe_color=p.fruit_color, fruit_days=p.fruit_days, fruit_set=p.fruit_set)
        opens = p.flower_from + (p.flower_until - p.flower_from) * 0.5 * (chance(a["ids"], 81, seed) + chance(a["ids"], 82, seed))
        day = (np.mod(self.moment.season - opens + 0.15, 1.0) - 0.15) * blossom.DAYS
        age = self.age[a["pad"]] - day / blossom.DAYS                     # of the pad on the day the flower opens
        size = ramp(age, 0.55, 0.80) * (1.0 - ramp(age, 1.0, 3.0 + 6.0 * chance(a["ids"], 85, seed) ** 3)) * ready
        pick = a["rim"] & (a["v"] > 0.62) & (chance(a["ids"], 83, seed) < p.flowers) & (size > 0.03) & (day > -32.0) & (day < p.flower_days + p.fruit_days)
        made = []
        for i in np.nonzero(pick)[0]:
            grain = float(eyes.grain(a["points"][i:i + 1])[0]) * 0.09 / max(p.flower_width, 1e-3)
            fine = float(np.clip(1.15 - 0.35 * np.log2(max(grain, 1e-6) / 0.0008), -1.0, 1.0))
            one = blossom.flower(float(day[i]), kind, float(size[i]), int(a["ids"][i]) + 7 * seed, fine, bool(chance(a["ids"][i], 84, seed) < p.fruit_set))
            if one is None:
                continue
            turn = frames(unit(a["outward"][i] + 0.15 * UP)[None], a["along"][i][None] + 0.01)[0]
            one.points = a["points"][i] + (one.points - [0.0, 0.0, 0.004]) @ turn.T
            made.append(one)
        return Surface.join(made, "flowers") if made else None


def _turned(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest turn from direction ``a`` to direction ``b``."""
    v, c = np.cross(a, b), float(a @ b)
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + k @ k / max(1.0 + c, 1e-6)


def grow(p: PadsParams, moment: Moment, seed: int, place: Place) -> Pads:
    return Pads(p, moment, seed, place)
