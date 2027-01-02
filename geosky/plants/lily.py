"""Water lilies: round leaves that lie on the water, and flowers between them. Pure NumPy.

A lily creeps along the bed. Each crown of its root sends up leaves one after the other from April to August, on stalks as long as the water is deep
and a little more. A leaf lies on the surface for two or three months and then yellows, spots and sinks, so leaves of all ages float side by side
until October. In summer a crown flowers several times, a week for each flower.

Leaves push each other aside where there is room, and lie over each other where there is none. The one on top bends over the rim of the one
below, which is what tells a mat of lilies from a scatter of disks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import stand, strips
from .forms import Moment, Place, ramp
from .parts import UP, Eyes, Surface, chance, sheet_faces
from .tissue import blend, rgb

#: pixel size in meters up to which a level is used, rings and sectors of a leaf
LEVELS = ((0.0011, 11, 120), (0.004, 7, 40), (0.014, 4, 20), (np.inf, 2, 9))
LAYER = 0.0035                  # meters by which a leaf lies over another
PETALS, STAMENS = 24, 70


@dataclass
class LilyParams(ParamSet):
    # --------------------------------------------------------------- stand
    spread: float = P(1.8, 0.1, 30.0, "Radius in meters of a plant that has finished spreading. Ignored for one that is \"in\" a water.", "stand")
    creep: float = P(0.30, 0.0, 3.0, "Meters a year by which it widens.", "stand")
    grown: float = P(4.0, 0.5, 30.0, "Years until its leaves have their full size.", "stand")
    density: float = P(1.5, 0.05, 20.0, "Crowns on a square meter of the bed where it is thickest.", "stand")
    clumps: float = P(0.35, 0.0, 1.0, "How unevenly they stand.", "stand")
    shallowest: float = P(0.40, 0.0, 5.0, "The least water it grows in, in meters.", "stand")
    deepest: float = P(1.9, 0.05, 8.0, "The deepest water it grows in, in meters.", "stand")
    cover: float = P(0.42, 0.0, 1.0, "Share of the fitting water that it takes when it is \"in\" one.", "stand")
    patch: float = P(4.0, 0.3, 200.0, "Size in meters of its patches there.", "stand")
    most: int = P(4000, 1, 100000, "No more crowns than this.", "stand")

    # ---------------------------------------------------------------- leaf
    leaves: int = P(13, 1, 40, "Leaves of a crown in a year. About half of them are there at any time in summer.", "leaf")
    leaf_size: float = P(0.25, 0.01, 2.0, "Width of a grown leaf in meters.", "leaf")
    size_spread: float = P(0.30, 0.0, 0.8, "How unequal they are.", "leaf")
    notch: float = P(17.0, 0.0, 90.0, "Degrees of the cut from the rim to the stalk.", "leaf")
    wave: float = P(0.35, 0.0, 1.0, "How much the rims lift and roll.", "leaf")
    reach: float = P(0.55, 0.0, 3.0, "How far from their crown leaves float, in meters for each meter of water, on top of 0.25 m.", "leaf")
    leaf_from: float = P(0.27, 0.0, 1.0, "Time of year at which the first leaves come up, 0 to 1.", "leaf")
    leaf_until: float = P(0.66, 0.0, 1.0, "Time at which the last ones do.", "leaf")
    leaf_life: float = P(0.21, 0.02, 1.0, "How long a leaf floats, in years.", "leaf")
    decay: float = P(0.83, 0.0, 1.0, "Time of year at which the last leaves go, in the middle of their sinking.", "leaf")

    # -------------------------------------------------------------- flower
    flowers: float = P(5.0, 0.0, 30.0, "Flowers of a crown in a year, each open for about a week.", "flower")
    flower_size: float = P(0.135, 0.01, 0.5, "Width of an open flower in meters.", "flower")
    flower_from: float = P(0.42, 0.0, 1.0, "Time of year of the first flowers.", "flower")
    flower_until: float = P(0.71, 0.0, 1.0, "Time of the last ones.", "flower")
    open: float = P(1.0, 0.0, 1.0, "1 for the middle of the day. Lilies close in the afternoon and are shut, 0, from evening to morning.", "flower")
    color_petal: str = P("#eeefe8", doc="Color of the petals.", group="flower")
    color_center: str = P("#dba51c", doc="Color of the stamens.", group="flower")

    # --------------------------------------------------------------- color
    color: str = P("#475f31", doc="Color of a grown leaf, as the light it really sends back.", group="color")
    color_young: str = P("#6d4a36", doc="Color of a new one.", group="color")
    color_old: str = P("#948a3e", doc="Color of one that is about to go.", group="color")
    color_dry: str = P("#574431", doc="Color of its spots and rims.", group="color")
    translucency: float = P(0.8, 0.0, 2.0, "Light that passes through a leaf, against that of an ordinary one.", "color")
    gloss: float = P(0.85, 0.0, 1.0, "Shine of the wax on a leaf.", "color")


def pairs(x: np.ndarray, y: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Numbers of all pairs of points that lie within ``reach`` of each other, each pair once."""
    i, j = np.floor(x / reach).astype(np.int64), np.floor(y / reach).astype(np.int64)
    key = (i + (1 << 20)) * (1 << 21) + j + (1 << 20)
    order = np.argsort(key, kind="stable")
    sorted_ = key[order]
    a, b = [], []
    for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1), (1, -1)):
        other = key + di * (1 << 21) + dj
        low, high = np.searchsorted(sorted_, other, "left"), np.searchsorted(sorted_, other, "right")
        count = high - low
        who = np.repeat(np.arange(len(x)), count)
        mate = order[np.arange(len(who)) - np.repeat(np.cumsum(count) - count, count) + np.repeat(low, count)]
        keep = who < mate if (di, dj) == (0, 0) else np.ones(len(who), bool)
        a.append(who[keep]), b.append(mate[keep])
    a, b = np.concatenate(a), np.concatenate(b)
    near = (x[a] - x[b]) ** 2 + (y[a] - y[b]) ** 2 < reach * reach
    return a[near], b[near]


class Lily:
    """A grown plant."""

    def __init__(self, p: LilyParams, moment: Moment, seed: int, place: Place):
        self.p, self.moment, self.seed, self.place = p, moment, int(seed), place
        self.year, self.foot = int(np.floor(moment.age)), 0.0
        self.part = moment.age - self.year
        lived = moment.lived
        self.size = float(ramp(lived, -0.1, p.grown))
        self.at = stand.spots(place, seed, p.density, min(p.spread, 0.08 + p.creep * max(lived, 0.0)), p.clumps, p.shallowest, p.deepest, p.cover, 0.5, p.most, p.patch)
        self.level = np.where(np.isfinite(self.at.level), self.at.level, self.at.floor + 0.004)
        self.deep = np.where(np.isfinite(self.at.level), np.maximum(self.at.depth, 0.0), 0.0)
        self._float()

    def _draw(self, ids: np.ndarray, k: int) -> np.ndarray:
        one = chance(ids, 820 + k + 97 * (self.year % 4096), self.seed)
        return one if self.part == 0.0 else one + (chance(ids, 820 + k + 97 * ((self.year + 1) % 4096), self.seed) - one) * float(ramp(self.part, 0.0, 1.0))

    def _float(self) -> None:
        """What floats at this moment: leaves first, then flowers, with their places after they have pushed each other aside."""
        p, at, time = self.p, self.at, self.moment.season
        n, m, f = len(at), p.leaves, int(np.ceil(p.flowers))
        slots = m + f
        who, k = np.repeat(np.arange(n), slots), np.tile(np.arange(slots), n)
        ids = at.ids[who] * 64 + k
        draw = lambda j: self._draw(ids, j)
        leaf = k < m
        # when each comes up and how long it stays
        last = p.decay - 0.05 + 0.10 * draw(0)
        start = np.where(leaf, p.leaf_from + (p.leaf_until - p.leaf_from) * (k + draw(1)) / m, p.flower_from + (p.flower_until - p.flower_from) * np.clip((k - m + draw(1)) / max(f, 1), 0.0, 1.0))
        life = np.where(leaf, p.leaf_life * (0.7 + 0.6 * draw(2)), 0.030)
        end = np.where(leaf, np.minimum(start + life, last), start + life)
        self.grown = np.where(leaf, ramp(time, start, start + 0.035), ramp(time, start, start + 0.010))
        self.old = np.where(leaf, ramp(time, end - 0.034, end), 0.0)       # it yellows in twelve days
        gone = np.where(leaf, ramp(time, end - 0.004, end + 0.018), ramp(time, end - 0.004, end))
        full = np.where(leaf, 0.5 * p.leaf_size * (1.0 + p.size_spread * (2.0 * draw(3) - 1.0)), 0.5 * p.flower_size * (0.85 + 0.3 * draw(3)))
        some = 1.0 if f == 0 else p.flowers / f
        radius = full * self.size * np.sqrt(at.vigor[who]) * at.there[who] * self.grown * (1.0 - gone) * np.where(leaf, 1.0, ramp(some - draw(4), -0.01, 0.01) * ramp(self.size, 0.35, 0.7))
        seen = radius > 0.0015
        self.who, self.leaf, self.ids, self.radius, self.full = who[seen], leaf[seen], ids[seen], radius[seen], full[seen] * self.size
        self.grown, self.old, self.gone = self.grown[seen], self.old[seen], gone[seen]
        self.bloom = (np.minimum(ramp(time, start + 0.008, start + 0.013), 1.0 - 0.9 * ramp(time, end - 0.010, end - 0.004)) * p.open)[seen]
        draw = lambda j: self._draw(self.ids, j)
        a = 2.399963 * k[seen] + 6.2832 * self._draw(at.ids[self.who], 5) + 0.9 * (draw(6) - 0.5)
        away = (0.25 + p.reach * self.deep[self.who]) * np.sqrt(0.06 + 0.94 * draw(7)) * (0.3 + 0.7 * self.size) * np.where(self.leaf, 1.0, 0.8)
        self.x, self.y = at.x[self.who] + away * np.cos(a), at.y[self.who] + away * np.sin(a)
        # the cut of a leaf looks back to where its stalk comes from, more or less
        self.turn = a + np.pi + 2.2 * (draw(8) - 0.5)
        self.rank = chance(self.ids, 821, self.seed) + 2.0 * ~self.leaf    # a leaf keeps its place in the pile
        self._push()

    def _push(self) -> None:
        if len(self.x) < 2:
            return
        r = self.radius
        for _ in range(14):
            i, j = pairs(self.x, self.y, 2.0 * float(r.max()))
            dx, dy = self.x[j] - self.x[i], self.y[j] - self.y[i]
            gap = np.maximum(np.hypot(dx, dy), 1e-6)
            press = np.maximum(0.93 * (r[i] + r[j]) - gap, 0.0) * 0.22
            share = r[i] ** 2 / (r[i] ** 2 + r[j] ** 2)
            px, py = press * dx / gap, press * dy / gap
            count = len(self.x)
            self.x = self.x - np.bincount(i, px * (1.0 - share), count) + np.bincount(j, px * share, count)
            self.y = self.y - np.bincount(i, py * (1.0 - share), count) + np.bincount(j, py * share, count)

    # ---------------------------------------------------------------------- what a form offers
    def claims(self) -> tuple:
        return self.at.x, self.at.y, self.p.density

    def bounds(self) -> np.ndarray:
        if not len(self.x):
            return np.array([[-0.05, -0.05, 0.0], [0.05, 0.05, 0.02]])
        level = self.level[self.who]
        r = self.radius
        return np.array([[(self.x - r).min(), (self.y - r).min(), level.min() - 0.01], [(self.x + r).max(), (self.y + r).max(), level.max() + 0.05]])

    def facts(self) -> dict:
        low, high = self.bounds()
        out = {"height_m": round(0.01 + 0.6 * float(self.radius[~self.leaf].max(initial=0.0)), 3), "width_m": round(float(max(high[:2] - low[:2])), 3), "crowns": len(self.at), "leaves": int(self.leaf.sum()), "flowers": int((~self.leaf).sum())}
        if len(self.at) and np.isfinite(self.at.level).any():
            out["water_m"] = [round(float(self.deep.min()), 2), round(float(self.deep.max()), 2)]
        return out

    def parts(self, eyes: Eyes) -> list:
        if not len(self.x):
            return []
        level = self.level[self.who]
        grain = eyes.grain(np.stack([self.x, self.y, level], -1), 0.5 * self.radius)
        # a list of which leaf lies over which, once for all levels
        piles = self._piles()
        leaves, under = [], 0.0
        for upto, rings, sectors in LEVELS:
            which = np.nonzero(self.leaf & (grain >= under) & (grain < upto))[0]
            under = upto
            if len(which):
                leaves.append(self._leaves(which, rings, sectors, piles))
        out = [Surface.join(leaves, "leaves")] if leaves else []
        near = np.nonzero(self.leaf & (grain < 0.004) & (self.deep[self.who] > 0.02))[0]
        if len(near):
            out.append(self._stalks(near))
        blooms = np.nonzero(~self.leaf)[0]
        if len(blooms):
            out.append(self._blooms(blooms, grain[blooms]))
        return out

    # ------------------------------------------------------------------------------- leaves
    def _piles(self) -> tuple[np.ndarray, np.ndarray]:
        """Pairs (upper, lower) of leaves that overlap."""
        if len(self.x) < 2:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        i, j = pairs(self.x, self.y, 2.1 * float(self.radius.max()))
        touch = (np.hypot(self.x[i] - self.x[j], self.y[i] - self.y[j]) < self.radius[i] + self.radius[j] + 0.03) & self.leaf[i] & self.leaf[j]
        i, j = i[touch], j[touch]
        up = self.rank[i] > self.rank[j]
        return np.where(up, i, j), np.where(up, j, i)

    def _leaves(self, which: np.ndarray, rings: int, sectors: int, piles) -> Surface:
        p, n = self.p, len(which)
        own = lambda k: chance(self.ids[which], 830 + k, self.seed)
        r = np.r_[0.0, np.linspace(0.0, 1.0, rings + 1)[1:] ** 0.85] if rings > 2 else np.linspace(0.0, 1.0, rings + 1)
        u = np.linspace(-1.0, 1.0, sectors + 1)
        # sectors crowd at the cut, whose two lobes have round tips
        half = np.radians(p.notch) * (0.12 + 1.1 * own(0) ** 1.6)          # most are narrow, a few gape
        a = np.pi + np.sign(u) * (1.0 - (1.0 - np.abs(u)) ** 1.5) * (np.pi - half[:, None])
        off = np.maximum((np.pi - np.abs(a - np.pi)) - half[:, None], 0.0)                    # angle to the rim of the cut
        lobe = 1.0 - (0.32 + 0.16 * own(12))[:, None] * np.exp(-(off / 0.17) ** 1.25) + 0.035 * np.exp(-((off - 0.45) / 0.3) ** 2)
        for bite in range(2):                                              # beetles and coots
            where, wide = 0.6 + 5.0 * own(13 + 3 * bite), 0.11 + 0.10 * own(14 + 3 * bite)
            lobe = lobe - (ramp(own(15 + 3 * bite), 0.86, 0.98) * 0.13)[:, None] * np.exp(-((a - where[:, None]) / wide[:, None]) ** 4)
        phase = 6.2832 * np.stack([own(1), own(2), own(3)], -1)
        edge = lobe * (1.0 + 0.018 * np.sin(3.0 * a + phase[:, :1]) + 0.010 * np.sin(7.0 * a + phase[:, 1:2]) + 0.05 * np.cos(a))
        rr = self.radius[which][:, None, None] * r[None, :, None] * edge[:, None]
        spin = self.turn[which][:, None, None] + a[:, None]
        x, y = self.x[which][:, None, None] + rr * np.cos(spin), self.y[which][:, None, None] + rr * np.sin(spin)
        z = np.full(x.shape, 0.0022)
        # over the rims of those below it
        upper, lower = piles
        row = np.full(len(self.x), -1)
        row[which] = np.arange(n)
        mine = row[upper] >= 0
        k, j = row[upper[mine]], lower[mine]
        for start in range(0, len(k), 4096):
            kk, jj = k[start:start + 4096], j[start:start + 4096]
            inside = self.radius[jj][:, None, None] - np.hypot(x[kk] - self.x[jj][:, None, None], y[kk] - self.y[jj][:, None, None])
            np.add.at(z, kk, LAYER * ramp(inside, -0.022, 0.006))
        # rims that lift, edges still rolled on a new leaf, a shallow dish over the stalk
        rim = r[None, :, None] ** 5
        scale = self.radius[which][:, None, None]
        roll = np.maximum(np.sin(2.0 * a + phase[:, 1:2]) * 0.6 + np.sin(5.0 * a + phase[:, 2:3]) * 0.4, 0.0) ** 2
        z = z + p.wave * scale * rim * roll[:, None] * (0.03 + 0.10 * own(4) ** 3)[:, None, None]
        side = np.abs(np.sin(a))[:, None] * r[None, :, None]
        fresh = 1.0 - ramp(self.grown[which], 0.35, 1.0)
        z = z + scale * 0.55 * fresh[:, None, None] * side ** 2
        flip = ramp(own(5), 0.90, 0.97)                                    # a few that the wind has got hold of
        way = np.cos(a - 6.2832 * own(6)[:, None])[:, None] * r[None, :, None]
        z = z + p.wave * scale * (flip * (0.5 + 0.9 * own(7)))[:, None, None] * ramp(way, 0.35, 1.2) ** 1.4
        z = z - 0.10 * self.gone[which][:, None, None] * (0.4 + way * 0.5 + 0.5)
        z = self.level[self.who[which]][:, None, None] + z
        # color: bronze, green, then yellow with brown spots and rims
        old, tone = self.old[which], own(8)
        color = blend(rgb(p.color), rgb(p.color_young), fresh)
        color = blend(color, 1.25 * rgb(p.color) * [1.25, 1.0, 0.8], 0.7 * ramp(tone, 0.55, 1.0))
        color = blend(color, rgb(p.color_old), old) * (0.72 + 0.50 * own(9))[:, None]
        color = np.broadcast_to(color[:, None, None], x.shape + (3,)) * (0.94 + 0.10 * r[None, :, None, None])
        worn = np.clip(0.25 * own(10) ** 2 + 0.9 * old, 0.0, 1.0)[:, None, None] * np.ones_like(x)
        rest = np.stack([rr * np.cos(a)[:, None], rr * np.sin(a)[:, None], np.broadcast_to(40.0 * own(11)[:, None, None], x.shape)], -1)
        return Surface.of("leaves", "raft", np.stack([x, y, z], -1).reshape(-1, 3), sheet_faces(rings + 1, sectors + 1, n)[:, ::-1], {
            "gs_color": color.reshape(-1, 3), "gs_rest": rest.reshape(-1, 3), "gs_along": np.broadcast_to(r[None, :, None], x.shape).reshape(-1),
            "gs_turn": np.broadcast_to(a[:, None], x.shape).reshape(-1), "gs_worn": worn.reshape(-1)})

    def _stalks(self, which: np.ndarray) -> Surface:
        """From the crown on the bed up to the middle of each leaf, in a slack curve."""
        who = self.who[which]
        top = np.stack([self.x[which], self.y[which], self.level[who] - 0.002 - 0.10 * self.gone[which]], -1)
        foot = np.stack([self.at.x[who], self.at.y[who], self.at.floor[who]], -1)
        t = np.linspace(0.0, 1.0, 8)[None, :, None]
        out = top - foot
        bow = np.stack([-out[:, 1], out[:, 0], 0.0 * out[:, 0]], -1)[:, None] * (0.5 * (chance(self.ids[which], 845, self.seed) - 0.5))[:, None, None] * np.sin(np.pi * t)
        line = foot[:, None] + out[:, None] * np.concatenate([t ** 1.5, t ** 1.5, t ** 0.9], -1) + bow
        return strips.tubes("stalks", "tissue", line, np.full(line.shape[:2], 0.0035 * np.sqrt(self.size)), 5, {"gs_color": np.array([0.10, 0.085, 0.035]), "gs_dead": 0.2}, salt=self.ids[which])

    # ------------------------------------------------------------------------------ flowers
    def _blooms(self, which: np.ndarray, grain: np.ndarray) -> Surface:
        p, made = self.p, []
        fine = grain < 0.0018
        for some, pieces, cols, stamens in ((which[fine], 8, 5, STAMENS), (which[~fine], 4, 3, 16)):
            n = len(some)
            if not n:
                continue
            level, size, ids, bloom = self.level[self.who[some]], self.radius[some], self.ids[some], self.bloom[some]
            middle = np.stack([self.x[some], self.y[some], level + 0.10 * size + 0.004 - 0.05 * self.gone[some]], -1)
            lie = 0.22 * (chance(ids, 846, self.seed) - 0.3)                # they nod a little, each another way
            nod = 6.2832 * chance(ids, 847, self.seed)

            def around(count, salt, first, last, shut, foot, lengths, bend, parts, rows_open=1.0):
                """Directions and feet of ``count`` petals or stamens of each flower. Angles go from ``first`` to ``last`` over the horizon."""
                i = np.arange(count) / max(count - 1, 1)
                number = ids[:, None] * 128 + np.arange(count) + 64 * salt
                wild = lambda k: chance(number, 850 + k, self.seed)
                a = 2.399963 * np.arange(count) + 6.2832 * chance(ids, 848, self.seed)[:, None] + 0.20 * (wild(0) - 0.5)
                rise = first + (last - first) * i ** 0.9 + 0.16 * (wild(1) - 0.5)
                rise = shut + (rise - shut) * (bloom[:, None] * rows_open)
                q = (np.arange(parts) + 0.5) / parts
                e = rise[..., None] + bend * (q - 0.35) * (0.7 + 0.6 * wild(2))[..., None]
                way = np.stack([np.cos(e) * np.cos(a)[..., None], np.cos(e) * np.sin(a)[..., None], np.sin(e)], -1)
                start = np.stack([foot * np.cos(a), foot * np.sin(a), 0.0 * a], -1) * size[:, None, None] * (1.0 - 0.5 * i)[:, None]
                start[..., 2] += 0.16 * size[:, None] * i
                long = size[:, None] * lengths(i) * (0.90 + 0.18 * wild(3))
                tip = lambda v: v + lie[:, None, None, None] * np.stack([np.cos(nod)[:, None, None] * v[..., 2], np.sin(nod)[:, None, None] * v[..., 2], -(np.cos(nod)[:, None, None] * v[..., 0] + np.sin(nod)[:, None, None] * v[..., 1])], -1)
                way, start = tip(way), tip(start[:, :, None])[:, :, 0]
                line = strips.walk((start + middle[:, None]).reshape(-1, 3), (way / np.linalg.norm(way, axis=-1, keepdims=True)).reshape(-1, parts, 3), long.reshape(-1))
                return line, np.stack([-np.sin(a), np.cos(a), 0.0 * a], -1).reshape(-1, 3), long.reshape(-1), wild(4).reshape(-1), np.broadcast_to(i, a.shape).reshape(-1)

            t = np.linspace(0.0, 1.0, pieces + 1)
            outline = np.interp(t, [0.0, 0.25, 0.55, 0.78, 0.92, 1.0], [0.34, 0.72, 1.0, 0.84, 0.46, 0.05])[None]
            line, side, long, tone, i = around(4, 1, -0.05, 0.02, 1.50, 0.16, lambda i: 0.93 + 0.0 * i, 0.20, pieces)
            green = blend(rgb("#6f7f45"), rgb("#7a5b45"), ramp(tone, 0.4, 1.0))[:, None] * (0.7 + 0.5 * t)[None, :, None]
            made.append(strips.ribbons("flowers", "petal", line - 0.004 * UP * np.ones(3), side, 0.23 * long[:, None] * outline, cols, 0.25, {"gs_color": green, "gs_soft": 0.10}))
            line, side, long, tone, i = around(PETALS, 2, 0.10, 1.22, 1.48, 0.15, lambda i: 1.0 - 0.42 * i, 0.55, pieces)
            white = rgb(p.color_petal)[None, None] * (0.90 + 0.10 * tone)[:, None, None] * np.interp(t, [0.0, 0.3, 1.0], [0.86, 1.0, 1.0])[None, :, None]
            white = blend(white, white * [1.0, 0.97, 0.80], np.broadcast_to(0.6 * (1.0 - t)[None] * i[:, None], white.shape[:2]))
            made.append(strips.ribbons("flowers", "petal", line, side, (0.20 * long)[:, None] * outline, cols, 0.30, {"gs_color": white, "gs_soft": 0.42}))
            line, side, long, tone, i = around(stamens, 4, 0.55, 1.35, 1.50, 0.17, lambda i: 0.44 - 0.10 * i, 0.9, 3, 0.9)
            wide = (1.0 if stamens > 20 else 2.4) * 0.028 * size.repeat(stamens)[:, None] * np.array([1.0, 0.9, 1.15, 0.5])[None]
            made.append(strips.ribbons("flowers", "petal", line, side, wide, 2, 0.0, {"gs_color": rgb(p.color_center)[None] * (0.72 + 0.42 * tone)[:, None], "gs_soft": 0.25}))
        return Surface.join(made, "flowers")


def grow(p: LilyParams, moment: Moment, seed: int, place: Place) -> Lily:
    return Lily(p, moment, seed, place)
