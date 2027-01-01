"""Rivers: where they run, the bed they cut, and the surface of their water. Pure numpy.

A river starts from the drainage of the land itself. :func:`trace` follows the largest stream
through a heightfield by its flow accumulation and returns a :class:`Course`: a smooth line up
the valley with the area it drains at every point. :class:`River` then lays a channel along
that line. Everything about the channel is worked out in river coordinates, ``s`` meters up the
valley and ``n`` meters to the right of its middle line, so bends, bars and side channels follow
the valley wherever it turns.

Width and depth grow with the drained area as measured on real rivers (Leopold and Maddock,
"The hydraulic geometry of stream channels and some physiographic implications", USGS
Professional Paper 252, 1953). Bends are cut deep on the outside and leave a gravel bar on the
inside (Dietrich and Smith, "Influence of the point bar on flow through curved channels", Water
Resources Research, 1983).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import native
from . import terrain_erosion as erosion
from .terrain_noise import noise2

# Cross fall of a valley floor toward its river, in meters per meter.
FLOOR_FALL = 0.012


def _smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smooth_line(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along a line, ``sigma`` in points. Trends carry on past the ends."""
    if sigma < 0.3:
        return values
    radius = int(np.ceil(3.0 * sigma))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    padded = np.pad(values, radius, mode="reflect", reflect_type="odd")
    return np.convolve(padded, weights / weights.sum(), mode="valid")


@dataclass
class Course:
    """The middle line of a valley, from the lower end up, with even steps between its points."""

    x: np.ndarray
    y: np.ndarray
    area: np.ndarray   # drained area in square meters
    step: float

    @property
    def s(self) -> np.ndarray:
        return np.arange(self.x.size) * self.step

    def tangents(self) -> tuple[np.ndarray, np.ndarray]:
        tx, ty = np.gradient(self.x), np.gradient(self.y)
        size = np.hypot(tx, ty)
        return tx / size, ty / size

    def curvature(self) -> np.ndarray:
        """Turn to the right per meter, looking up the valley."""
        tx, ty = self.tangents()
        return (np.gradient(tx) * ty - np.gradient(ty) * tx) / self.step

    def _nearest(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Which point of the line is nearest to each place, and how far away it is."""
        if native.core:
            return native.core.nearest(x, y, self.x, self.y)
        first, gap = np.zeros(x.size, np.int64), np.zeros(x.size)
        for k in range(0, x.size, 4000):
            part = slice(k, k + 4000)
            d = (x[part, None] - self.x) ** 2 + (y[part, None] - self.y) ** 2
            first[part] = d.argmin(axis=1)
            gap[part] = np.sqrt(d.min(axis=1))
        return first, gap

    def locate(self, x: np.ndarray, y: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """River coordinates ``(s, n)`` of points; ``n`` is infinite beyond ``reach`` meters."""
        shape = np.shape(x)
        x, y = np.ravel(x).astype(np.float64), np.ravel(y).astype(np.float64)
        s_out, n_out = np.zeros(x.size), np.full(x.size, np.inf)
        # A coarse lattice remembers the nearest point of the line; points near it start from there.
        cell = max(3.0 * self.step, reach / 24.0)
        x0, y0 = self.x.min() - reach - cell, self.y.min() - reach - cell
        nx = int((self.x.max() + reach + cell - x0) / cell) + 2
        ny = int((self.y.max() + reach + cell - y0) / cell) + 2
        i, j = np.rint((x - x0) / cell), np.rint((y - y0) / cell)
        near = np.nonzero((i >= 0) & (i < nx) & (j >= 0) & (j < ny))[0]
        if near.size == 0:
            return s_out.reshape(shape), n_out.reshape(shape)
        node = (j[near].astype(np.int64) * nx + i[near].astype(np.int64))
        used, back = np.unique(node, return_inverse=True)
        lx, ly = x0 + (used % nx) * cell, y0 + (used // nx) * cell
        first, gap = self._nearest(lx, ly)
        close = gap[back] < reach + cell
        near, start = near[close], first[back[close]]
        # Slide along the line until the point lies square to it.
        px, py = x[near], y[near]
        tx, ty = self.tangents()
        index = np.arange(self.x.size, dtype=np.float64)
        bend = self.curvature()
        u = start.astype(np.float64)
        for _ in range(7):
            cx, cy = np.interp(u, index, self.x), np.interp(u, index, self.y)
            ax, ay = np.interp(u, index, tx), np.interp(u, index, ty)
            along = (px - cx) * ax + (py - cy) * ay
            side = (px - cx) * ay - (py - cy) * ax
            stretch = np.clip(1.0 - side * np.interp(u, index, bend), 0.35, 3.0)
            u = np.clip(u + np.clip(along / stretch / self.step, -8.0, 8.0), 0.0, index[-1])
        cx, cy = np.interp(u, index, self.x), np.interp(u, index, self.y)
        ax, ay = np.interp(u, index, tx), np.interp(u, index, ty)
        side = (px - cx) * ay - (py - cy) * ax
        beyond = np.abs((px - cx) * ax + (py - cy) * ay) > 2.0 * self.step
        side = np.where(beyond | (np.abs(side) > reach), np.inf, side)
        s_out[near], n_out[near] = u * self.step, side
        return s_out.reshape(shape), n_out.reshape(shape)


def trace(z: np.ndarray, x0: float, y0: float, cell: float, near: tuple[float, float], within: float,
          smooth: float, step: float = np.inf) -> Course:
    """Follow the largest stream that passes within ``within`` meters of ``near``.

    Downstream the line runs to the edge of the grid. Upstream it takes the larger branch at every
    confluence until little water is left. ``smooth`` is the length in meters over which the
    line is evened out, since water on a grid can only run in eight directions. ``step`` limits
    the distance between its points; a third of the river's width keeps bends round.
    """
    ny, nx = z.shape
    rcv, area = erosion.drainage(z, cell)
    flat = area.ravel()
    xs, ys = x0 + np.arange(nx) * cell, y0 + np.arange(ny) * cell
    gap = np.hypot(xs - near[0], (ys - near[1])[:, None])
    if gap.min() > within:
        within = float(gap.min()) + cell
    start = int(np.argmax(np.where(gap <= within, area, -1.0)))
    down = [start]
    while rcv[down[-1]] != down[-1]:
        down.append(int(rcv[down[-1]]))
    # The largest cell that drains into each cell.
    order = np.argsort(flat, kind="stable")
    order = order[rcv[order] != order]
    giver = np.full(flat.size, -1, np.int64)
    giver[rcv[order]] = order
    up, least = [start], max(0.004 * flat[start], 40.0 * cell * cell)
    while giver[up[-1]] >= 0 and flat[giver[up[-1]]] > least:
        up.append(int(giver[up[-1]]))
    line = np.array(down[::-1] + up[1:])
    px, py = xs[line % nx], ys[line // nx]
    return smooth_course(px, py, flat[line], smooth, min(cell, 0.15 * smooth, step))


def smooth_course(x: np.ndarray, y: np.ndarray, area: np.ndarray, smooth: float, step: float) -> Course:
    """Even out a jagged line and give it points ``step`` meters apart."""
    for sigma in (smooth, 0.5 * smooth):
        length = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        even = np.linspace(0.0, length[-1], max(8, int(length[-1] / step) + 1))
        x, y, area = (np.interp(even, length, v) for v in (x, y, area))
        x, y = smooth_line(x, sigma / step), smooth_line(y, sigma / step)
    length = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    even = np.linspace(0.0, length[-1], max(8, int(length[-1] / step) + 1))
    x, y, area = (np.interp(even, length, v) for v in (x, y, area))
    # Water is not lost on the way down.
    area = np.maximum.accumulate(area[::-1])[::-1]
    return Course(x, y, smooth_line(area, 0.4 * smooth / step), float(even[1] - even[0]))


class River:
    """A channel laid along a course: its bed, its bars and the surface of its water.

    ``level`` is the height of the ordinary water surface at each point of the course and
    ``floor`` the half width in meters of the valley floor, left and right of the middle line.
    ``shift`` moves the bends, counted in bends, and ``size`` scales the stream without moving them.
    """

    def __init__(self, course: Course, level: np.ndarray, floor: np.ndarray, p, seed: int, shift: float = 0.0,
                 size: float = 1.0):
        self.course, self.p, self.seed = course, p, seed
        self.s = course.s
        self.floor = floor
        s, step = self.s, course.step
        # ----------------------------------------------------------------- size of the stream
        share = np.clip(course.area / self._reference_area(), 1e-4, 4.0)
        full = np.maximum(p.river_width * share ** 0.45, 0.12 * p.river_width)
        self.width = size * full
        self.depth = 0.035 * self.width ** 0.85 + 0.25
        self.bank = 0.7 + 0.9 * self.depth       # floor above ordinary water, in meters
        # A small young stream moves little gravel: its bars and side channels come with its growth.
        self.grown = float(_smoothstep(0.15, 1.0, size))
        braiding = p.river_braiding * self.grown
        self.band = self.width * (0.10 + 0.52 * size + 3.0 * braiding)
        # ---------------------------------------------------------------------------- bends
        room = np.maximum(floor.min(axis=0) - 0.75 * self.width - 0.45 * self.band, 0.0)
        reach = np.clip((12.0 + 3.0 * p.river_braiding) * full, 40.0, None)
        turns = np.cumsum(step / smooth_line(reach, 200.0 / step))
        turns = turns - np.interp(self._origin(), s, turns) + shift
        if p.gravel_bars:
            turns += 0.27 * noise2(turns * 0.83, np.full_like(turns, 5.7), seed + 517)
        phase = 2.0 * np.pi * (turns + 0.35 * noise2(turns * 0.41, np.full_like(turns, 1.7), seed + 511))
        swing = np.clip(0.75 + 0.8 * noise2(turns * 0.55, np.full_like(turns, 6.3), seed + 512), 0.15, 1.0)
        most = 0.30 * reach                       # wider swings than this would cut themselves off
        self.offset = smooth_line(p.river_meander * swing * np.minimum(room, most) * np.sin(phase), 0.06 * reach.mean() / step)
        # A stream that is still small wriggles in short bends of its own; they are lost as it grows.
        short = 2.0 * np.pi * (3.1 * turns + 0.45 * noise2(turns * 2.3, np.full_like(turns, 9.6), seed + 515))
        wriggle = np.clip(0.85 + 0.7 * noise2(turns * 1.7, np.full_like(turns, 3.8), seed + 516), 0.35, 1.0) * np.sin(short)
        self.offset = self.offset + p.river_meander * (1.0 - self.grown) * np.minimum(room, 0.045 * reach) * wriggle
        if p.gravel_bars:
            self.offset += p.river_meander * self.grown * np.minimum(0.12 * room, 0.024 * reach) * wriggle
            self.offset = np.clip(self.offset, -room, room)
        self.lean = np.gradient(self.offset, step)
        # The middle line of the channel in river coordinates, so that distances can be taken square to it.
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(self.offset), step))])
        even = np.linspace(0.0, arc[-1], arc.size)
        self.channel = Course(np.interp(even, arc, self.offset), np.interp(even, arc, s), course.area, float(even[1]))
        curve = course.curvature() + np.gradient(self.lean, step)
        # -1..1: which side is the outside of the bend, and how tight it is.
        self.bend = np.tanh(smooth_line(-curve * 5.5 * self.width, 0.5 * self.width.mean() / step))
        # The straighter line each bend has swung away from. Between it and the channel lies the bar.
        self.chord = smooth_line(self.offset, 0.24 * reach.mean() / step)
        # ------------------------------------------------------------------- side channels
        self.threads = []
        if p.river_braiding > 0.0 and not p.gravel_bars:
            count = 1 + int(round(5 * p.river_braiding))
            for k in range(count):
                # Side channels leave the main one and join it again once or twice in every bend.
                u = turns * (1.5 + 0.35 * k) + 0.7 * k
                wander = 2.0 * noise2(u, np.full_like(u, 2.9 + 3.1 * k), seed + 530 + k)
                away = (0.95 * self.band - 0.1 * self.width) * np.tanh(1.4 * wander)
                # There is no room for them between the main channel and the steep bank outside a bend.
                away = away * np.where(away * self.bend > 0.0, 1.0 - np.clip(1.6 * np.abs(self.bend), 0.0, 1.0), 1.0)
                line = self.offset + away
                flow = 0.16 + 0.42 * np.clip(noise2(u * 0.6, np.full_like(u, 8.1 + 1.7 * k), seed + 560 + k) + 0.35, 0.0, 1.0)
                strength = _smoothstep(0.0, 0.35, braiding) * flow
                line = smooth_line(line, 0.4 * self.width.mean() / step)
                self.threads.append((line, np.gradient(line, step), np.maximum(self.width * strength, 0.5)))
        # Water spread over more channels leaves the main one smaller.
        self.main = self.width * (1.0 - 0.35 * braiding)
        # No stream keeps one width: it spreads out in some places and squeezes through in others.
        self.main = self.main * (1.0 + 0.45 * noise2(turns * 3.1, np.full_like(turns, 5.2), seed + 513)
                                 + 0.25 * noise2(turns * 8.3, np.full_like(turns, 7.4), seed + 514))
        if p.gravel_bars:
            # Long pools between narrow runs. Carry a share of the flow straight across
            # the inside of some bends, leaving a lens of higher gravel between the two arms.
            pool = noise2(turns * 2.6, np.full_like(s, 4.1), seed + 518)
            spread = np.clip(self.main / self.width + 0.32 + 1.15 * pool, 0.53, 1.95)
            self.main = self.width * spread
            if braiding > 0:
                gap = self.chord - self.offset
                share = _smoothstep(0.15, 1.15, np.abs(gap) / self.width)
                split = np.sign(gap) * np.minimum(1.22 * np.abs(gap), self.band)
                line = smooth_line(self.offset + split * share, 0.46 * self.width.mean() / step)
                wide = self.width * (0.30 + 0.44 * share) * min(1.0, 2.2 * braiding)
                self.threads = [(line, np.gradient(line, step), np.maximum(wide, 0.5))]
                self.main *= 1.0 - 0.24 * share
        # ------------------------------------------------------------------- long profile
        self.level = level
        self.dam = None
        if p.lake_dam > 0.0:
            self._dam(p)
        self.fall = np.maximum(np.gradient(self.level, step), 0.0)
        self.water = self.level + (p.river_level - 0.5) * 1.1 * self.bank

    def _reference_area(self) -> float:
        """Drained area where the course passes the stage: ``river_width`` is the width there."""
        return float(np.interp(self._origin(), self.s, self.course.area))

    def _origin(self) -> float:
        gap = np.hypot(self.course.x - self.p.stage_x, self.course.y - self.p.stage_y)
        return float(self.s[int(np.argmin(gap))])

    def _dam(self, p) -> None:
        """Raise the valley floor across one place and flood the valley behind it."""
        at = np.clip(self._origin() + p.lake_distance, self.s[0], self.s[-1])
        brink = float(np.interp(at, self.s, self.level)) + p.lake_dam
        foot = at - 9.0 * p.lake_dam - 1.5 * self.width.mean()
        ramp = _smoothstep(foot, at, self.s)
        self.dam = {"at": at, "foot": foot, "brink": brink, "crest": 2.5 * p.lake_dam + self.width.mean()}
        self.bed_level = self.level.copy()
        raised = self.level * (1.0 - ramp) + brink * ramp
        self.level = np.where(self.s <= at, np.maximum(raised, self.level), np.maximum(self.level, brink))

    # --------------------------------------------------------------------------- the ground

    def reach(self) -> float:
        """How far from the middle line the river shapes the ground, in meters."""
        far = 2.2 * float(self.floor.max()) + 4.0 * float(self.width.max())
        return far + (3.0 * self.p.lake_dam + 0.6 * self.p.feature_size if self.dam else 0.0)

    def _at(self, s: np.ndarray, *tables) -> list[np.ndarray]:
        return [np.interp(s, self.s, t) for t in tables]

    def raise_by(self, height: float) -> None:
        """Shift the whole river up or down."""
        self.level, self.water = self.level + height, self.water + height
        if self.dam:
            self.dam["brink"] += height
            self.bed_level = self.bed_level + height

    def shape(self, z: np.ndarray, s: np.ndarray, n: np.ndarray, blend: float = 0.5) -> dict[str, np.ndarray]:
        """Lay the valley floor and the channel into heights ``z`` at river coordinates ``(s, n)``.

        ``blend`` is the width over which the floor runs out into the slopes, as a share of the
        width of the floor. Returns the new heights, the water height and the covers for the shader:
        ``gravel`` (0..1), ``damp`` (0..1, old channels and wet ground), ``foam`` (0..1), and ``above``, meters above the river.
        """
        p = self.p
        level, water, bank, depth = self._at(s, self.level, self.water, self.bank, self.depth)
        offset, fall = self._at(s, self.offset, self.fall)
        # Position in the channel's own terms: v meters up along it, d meters to its right.
        far = 3.0 * float(self.band.max()) + 3.0 * float(self.width.max())
        v, d = self.channel.locate(n, s, far)
        d = np.where(np.isfinite(d), d, np.sign(n - offset) * far)
        main, band, bend = self._at(np.interp(v, self.channel.s, self.channel.y), self.main, self.band, self.bend)
        left, right = self._at(s, self.floor[0], self.floor[1])
        side = np.where(n > 0.0, right, left)
        size = np.abs(n)

        # The floor: level ground a little above the water, with the faint relief of old floods.
        old = 0.55 * noise2(s / (6.0 * p.river_width + 1.0), n / (1.6 * p.river_width + 1.0), self.seed + 571)
        old = old + 0.35 * noise2(s / (2.0 * p.river_width + 1.0), n / (0.6 * p.river_width + 1.0), self.seed + 572)
        ground = level + bank * (1.0 + 0.45 * old) + FLOOR_FALL * size
        gravel = np.zeros_like(s)

        # The channel. On the inside of a bend the bank gives way to a bar that rises slowly.
        half = 0.5 * main
        if p.gravel_bars:
            # Scour and deposits on one bank need not match the other. Move the edge of
            # the bed and the foot of the gravel bar together, leaving the course alone.
            side_key = np.sign(d) * 2.7
            run = v / p.river_width
            cut = noise2(run / 0.85, side_key, self.seed + 578) + 0.5 * noise2(run / 0.32, side_key, self.seed + 579)
            half = half + 0.14 * main * np.tanh(3.0 * cut)
        q = d / half
        outer = np.sign(d) * bend                 # 1 on the outside of a tight bend, -1 inside
        bar = band * (0.55 + 0.45 * np.clip(-outer * 2.0, -1.0, 1.0))
        w = p.river_width
        bar = bar * np.clip(1.0 + 1.3 * noise2(s / (4.5 * w + 1.0), np.sign(d) * 3.3, self.seed + 573), 0.15, None) + (0.03 + 0.17 * self.grown) * main
        if p.gravel_bars:
            # A steep cut bank can come down to the water with almost no beach.
            bar *= np.clip(0.60 - 0.95 * outer, 0.16, 1.35)
        rim = np.maximum(np.abs(d) - half, 0.0) / np.maximum(bar, 1e-3)
        chord = 1.35 * (np.interp(s, self.s, self.chord) - offset)
        depth_in = np.where(chord * (n - offset) > 0.0, np.abs(chord) - half, 0.0)
        inner = np.where(depth_in > 0.2 * main, np.maximum(np.abs(n - offset) - half, 0.0) / np.maximum(depth_in, 1e-3), np.inf)
        t = np.minimum(np.minimum(rim, inner), 1.5)
        # Floods comb the gravel into long low ribs and hollows along the current.
        flood = 0.65 * noise2(v / (3.2 * w + 1.0), d / (0.42 * w + 1.0), self.seed + 574)
        flood = flood + 0.35 * noise2(v / (1.1 * w + 1.0), d / (0.16 * w + 1.0), self.seed + 575)
        # The outline of a bar is rounder than that: lobes left by single floods. They are laid out along
        # the river, since the nearest point of the channel jumps from one arm of a bend to the other.
        lobes = 0.7 * noise2(s / (2.6 * w + 1.0), n / (1.8 * w + 1.0), self.seed + 576)
        lobes = lobes + 0.3 * noise2(s / (0.9 * w + 1.0), n / (0.7 * w + 1.0), self.seed + 577)
        # A bank steeper than the cells of the mesh would break into teeth, so it takes some meters to rise.
        meters = min(5.0, 0.3 * w)
        edge = np.minimum(*((far_in + 0.30 * lobes - 0.82) / np.maximum(meters / np.maximum(reach, 1e-3), 0.30)
                            for far_in, reach in ((rim, bar), (inner, depth_in))))
        edge = _smoothstep(0.0, 1.0, edge)
        beach = level + bank * (0.08 + 0.42 * t + 0.40 * flood * np.clip(3.0 * t, 0.0, 1.0))
        ground = beach * (1.0 - edge) + ground * edge
        gravel = 1.0 - _smoothstep(0.62, 1.0, t + 0.45 * lobes)
        # The higher, older parts have had time to grow over.
        gravel = gravel * (1.0 - _smoothstep(0.22, 0.50, lobes * _smoothstep(0.35, 0.8, t)))
        for line, slant, wide in self.threads:
            middle, tilt, width = self._at(s, line, slant, wide)
            k = (n - middle) / np.sqrt(1.0 + tilt * tilt) / (0.5 * width)
            cut = level - 0.55 * depth * np.sqrt(width / np.maximum(main, 0.1)) * (1.0 - k * k)
            ground = np.where(np.abs(k) < 1.7, np.minimum(ground, np.where(np.abs(k) < 1.0, cut, cut * 0.4 + 0.6 * ground)), ground)
            gravel = np.maximum(gravel, 1.0 - _smoothstep(1.1, 2.0, np.abs(k)))
        bed = level - depth * np.clip(1.0 - q * q, 0.0, None) * (1.0 + 0.6 * np.sign(d) * bend * np.minimum(np.abs(q), 1.0))
        ground = np.where(np.abs(q) < 1.0, np.minimum(bed, ground), ground)
        gravel = np.where(np.abs(q) < 1.0, 1.0, gravel)
        if p.gravel_bars:
            high = (ground - level) / bank
            overgrown = _smoothstep(0.06, 0.48, high + 0.45 * lobes + 0.24 * flood) * _smoothstep(0.0, 0.15, high)
            gravel *= 1.0 - 0.92 * overgrown
            # Only some bends have fresh deposits. Inside a split, keep the
            # broad island of cobbles while the outer bank grows over.
            deposit = 0.44 * lobes + 0.33 * flood - 0.58 * outer
            deposit += noise2(s / (3.1 * w), np.sign(d) * 2.9, self.seed + 581)
            island = _smoothstep(0.16, 0.62, depth_in / main) * _smoothstep(1.08, 0.70, inner)
            exposed = _smoothstep(0.12, 0.53, deposit + 0.58 * island)
            gravel *= np.maximum(exposed, _smoothstep(0.02, -0.36, ground - water))

        # Beyond the floor the natural slopes take over.
        run = np.maximum(blend * side, 2.0 * main)
        keep = _smoothstep(side, side + run, size)
        new = ground * (1.0 - keep) + z * keep
        gravel = gravel * (1.0 - keep)
        ghost = self._ghost(s, n, side)
        if self.dam:
            new, gravel = self._dam_ground(new, z, s, n, gravel)
        # Height above the river, for wet edges and mist. It runs on over the slopes, so that mist has no edge.
        above = np.clip(new - water, -20.0, 500.0) + 0.12 * np.maximum(size - side, 0.0)
        # Water stands only on the floor and in the lake, not in hollows of the land beside it.
        water = np.where((size < side) | (s > (self.dam["at"] if self.dam else np.inf)), water, -np.inf)
        out = {"z": new, "water": water, "gravel": gravel, "above": above,
               "damp": ghost * (1.0 - keep) * (1.0 - gravel)}
        rough = np.clip(fall * 22.0, 0.0, 1.0) ** 1.5
        out["foam"] = rough * (1.0 - _smoothstep(1.2, 2.5, water - new))
        return out

    def _ghost(self, s, n, side) -> np.ndarray:
        """Old channels on the floor: damp, greener strips where the river ran before."""
        total, w = np.zeros_like(s), self.p.river_width
        for k in range(3):
            u = s / (14.0 * w + 30.0)
            line = 1.5 * noise2(u + 9.0 * k, np.full_like(u, 4.4 + 2.0 * k), self.seed + 590 + k) * side
            # Only stretches of them are left; the rest has silted up.
            left = _smoothstep(0.0, 0.30, noise2(s / (7.0 * w + 15.0), np.full_like(s, 1.3 + 2.6 * k), self.seed + 594 + k))
            total = np.maximum(total, left * (1.0 - _smoothstep(0.15, 0.95, np.abs(n - line) / (w + 1.0))))
        return total

    def _dam_ground(self, new, z, s, n, gravel):
        """The dam itself: a hummocky ridge of debris from one valley side to the other."""
        dam = self.dam
        level, bank, offset, main = self._at(s, self.level, self.bank, self.offset, self.main)
        above = _smoothstep(dam["at"] + dam["crest"], dam["at"] + 0.2 * dam["crest"], s) * (s > dam["foot"])
        hummock = 1.0 + 0.9 * noise2(s / (3.0 * self.p.lake_dam + 8.0), n / (3.0 * self.p.lake_dam + 8.0), self.seed + 581)
        open_ = _smoothstep(0.55 * main, 1.6 * main, np.abs(n - offset))
        ridge = np.minimum(level, dam["brink"]) + (0.3 * bank + 0.28 * self.p.lake_dam * np.clip(hummock, 0.1, None)) * open_
        base = np.interp(s, self.s, self.bed_level)
        ridge = base - 2.0 + (ridge - base + 2.0) * above
        far = np.isfinite(n)
        lifted = far & (ridge > new) & (np.abs(n - offset) > 0.5 * main)
        drowned = far & (s > dam["at"] + 0.2 * dam["crest"])
        # Behind the dam the river keeps its old bed under the lake.
        flat = np.where(drowned, np.minimum(new, np.maximum(z, base)), new)
        new = np.where(lifted, np.maximum(ridge, flat), flat)
        return new, np.where(drowned & (level > base + 0.5), 0.3 * gravel, gravel)

    def facts(self) -> dict:
        """Numbers for the report."""
        at = self._origin()
        width, depth, water = (round(float(np.interp(at, self.s, t)), 2) for t in (self.width, self.depth, self.water))
        x, y = (round(float(np.interp(at, self.s, t))) for t in (self.course.x, self.course.y))
        out = {"length_m": round(float(self.s[-1])), "nearest_point": [x, y], "width_here_m": width, "depth_here_m": depth,
               "water_level_here_m": water, "fall_m": round(float(self.water[-1] - self.water[0]), 1),
               "drains_km2": round(float(np.interp(at, self.s, self.course.area)) / 1e6, 2)}
        if self.dam:
            out["lake_level_m"] = round(self.dam["brink"], 1)
        return out


def profile(z: np.ndarray, step: float, smooth: float, least: float = 0.002) -> np.ndarray:
    """Long profile for a river from ground heights along its course, lower end first.

    The river may not run uphill: hollows are cut through, never filled, and it always falls
    by at least ``least`` meters per meter.
    """
    ramp = least * step * np.arange(z.size)
    low = np.minimum.accumulate((z - ramp)[::-1])[::-1] + ramp
    return smooth_line(low, smooth / step)
