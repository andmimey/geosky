"""Snow as a cover with a depth: how much lies where. NumPy only; :mod:`geosky.ground.snow_build` draws it.

What falls evenly does not lie evenly. Wind takes snow from crests and from the windward side of whatever stands in its way and lays it
down where the air slows: in hollows, and in a long tail behind a rock. It slides off steep faces, a crown keeps some of it off the ground, and
dark things that the sun warms melt themselves free. :class:`Cover` adds these up into one depth for any point of the ground.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..paramset import P, ParamSet
from .terrain_noise import fbm2, hash2, noise2
from .terrain_shape import smoothstep

SNOW = "geosky_snow"        # on the land: 0 bare, 1 hidden under snow
STAND = "geosky_stand"      # on the land: the share of the grass that still shows, times its other density map
AMOUNTS = ("given", "season")
COLDEST = 0.09              # the time of year when the snow line is lowest: early February


@dataclass
class SnowParams(ParamSet):
    """How much snow lies, what the wind has done with it, and how old it is."""

    amount: str = P("given", doc="'given' lays depth meters everywhere above snow_line. 'season' takes depth as the most a winter brings and works out from the time of year and the height of the ground what lies there: the snow line climbs by line_rise until late summer and comes down again.", group="amount", choices=AMOUNTS)
    depth: float = P(0.28, 0.005, 3.0, "Mean depth on level open ground in meters. 0.02 to 0.06 lets grass stand through, 0.15 hides a lawn, 0.3 and more buries a meadow but for its stalks.", "amount")
    snow_line: float | None = P(None, -500.0, 9000.0, "Height in meters, in the scene, above which snow lies. Empty: everywhere. With amount 'season' this is the line of midwinter.", "amount")
    line_rise: float = P(2400.0, 0.0, 5000.0, "With amount 'season': how far the snow line climbs from midwinter to late summer, in meters.", "amount")
    line_band: float = P(90.0, 1.0, 1000.0, "Meters of height over which the snow thins out around its line.", "amount")
    wind: float = P(0.6, 0.0, 1.0, "How hard the wind has worked on it. 0: as it fell, even and soft. 0.6: scoured rocks with tails behind them, ripples in places. 1: bare crests, hard ribs and long drifts.", "wind")
    wind_direction: float | None = P(None, 0.0, 360.0, "Compass bearing the wind blew toward. Empty: as the scene's wind, otherwise the terrain's.", "wind")
    ripples: float = P(0.5, 0.0, 1.0, "Wind ripples on open snow: low wavy ridges a hand apart, in patches.", "wind")
    drifts: float = P(1.0, 0.0, 2.0, "Size of the drifts behind rocks and trunks and of the hollows scoured around them. 0 for none.", "wind")
    patchy: float = P(0.35, 0.0, 1.5, "How unevenly it lies. At 1 thin snow has bare places all over.", "wind")
    melt: float = P(0.25, 0.0, 1.0, "How far the sun has melted it back from trunks, dark rocks and slopes that face it. 0 right after the fall, 1 in the last days of a thaw.", "age")
    age: float = P(0.15, 0.0, 1.0, "0 is fresh, white and fine. Old snow is grayer and coarser, its ripples have sunk into shallow dimples, and needles and dust lie on it.", "age")
    sparkle: float = P(0.5, 0.0, 1.0, "Glitter of single crystals in the sun. Strongest on fresh snow in clear cold, 0 on wet snow.", "surface")
    caps: float = P(1.0, 0.0, 2.0, "Snow on top of rocks, as a share of the depth on the ground.", "surface")
    under_trees: float = P(0.5, 0.0, 1.0, "Marks under a crown: less snow, and holes and crumbs where lumps fell from the branches.", "surface")
    reach: float = P(220.0, 10.0, 1500.0, "The snow has a real depth this far from the first camera, in meters. Beyond, the land is painted white.", "detail")
    fineness: float = P(1.0, 0.3, 3.0, "1 draws the surface in cells of two pixels of the first camera's picture, 2 in cells of one.", "detail")


PRESETS = {
    "fresh": {"description": "Snow of last night, a hand deep and still soft: ripples only where the wind reached, caps on the rocks, glitter in the sun.",
              "environments": ["meadow", "forest", "mountain", "wetland", "city"]},
    "dusting": {"description": "A few centimeters. Grass stands through everywhere and the ground shows in places.",
                "environments": ["meadow", "forest", "mountain", "wetland", "coast", "city", "tundra"],
                "depth": 0.045, "wind": 0.35, "ripples": 0.15, "patchy": 0.6, "melt": 0.3, "drifts": 0.8, "under_trees": 0.3},
    "deep": {"description": "Knee-deep snow that has fallen for days. Small things are only mounds in it.",
             "environments": ["forest", "mountain", "meadow"],
             "depth": 0.6, "wind": 0.35, "ripples": 0.25, "patchy": 0.25, "melt": 0.1},
    "windblown": {"description": "Open country after a storm: crests blown bare, ribs and ripples, long tails behind every rock.",
                  "environments": ["tundra", "mountain", "meadow", "coast"],
                  "depth": 0.22, "wind": 1.0, "ripples": 1.0, "patchy": 0.7, "melt": 0.1, "drifts": 1.4, "age": 0.25},
    "thaw": {"description": "Old snow in its last week: patches in hollows and shade, wide bare rings round trunks and rocks.",
             "environments": ["meadow", "mountain", "tundra", "forest"],
             "depth": 0.10, "wind": 0.5, "ripples": 0.0, "patchy": 1.1, "melt": 0.9, "age": 0.85, "sparkle": 0.1, "caps": 0.25},
    "by_season": {"description": "What the time of year and the height of the ground bring: white summits in May, the valley in January.",
                  "environments": ["mountain", "meadow", "forest", "tundra", "city"], "amount": "season", "depth": 0.6, "snow_line": -50.0},
}


def resolve(spec: dict | str) -> SnowParams:
    """Parameters for a spec such as ``{"preset": "fresh", "depth": 0.4}``."""
    from .. import environments

    spec = {"preset": spec} if isinstance(spec, str) else dict(spec)
    name = spec.pop("preset", "fresh")
    if name not in PRESETS:
        raise ValueError(f"unknown snow preset {name!r}; known: {', '.join(PRESETS)}")
    return SnowParams.from_dict({**environments.values(PRESETS[name]), **spec})


@dataclass
class Post:
    """Something that stands up through the snow: a rock or a trunk.

    ``outline`` holds its reach from (``x``, ``y``) at the ground in equal steps of bearing, ``tall`` its height. ``wide`` is half its width across
    the wind, ``back`` how far it reaches downwind at each of a row of places across (from -wide to wide), and ``rise`` its height there as a
    share of ``tall``. ``crown`` is the radius of a tree's crown and ``leafy`` the share of snow it keeps.
    """

    x: float
    y: float
    tall: float
    outline: np.ndarray
    wide: float = 0.0
    back: np.ndarray = field(default_factory=lambda: np.zeros(2))
    rise: np.ndarray = field(default_factory=lambda: np.ones(2))
    crown: float = 0.0
    leafy: float = 0.0


def _toward(bearing: float) -> tuple[float, float]:
    return float(np.sin(np.radians(bearing))), float(np.cos(np.radians(bearing)))


def trunk(x: float, y: float, radius: float, crown: float = 0.0, leafy: float = 0.12) -> Post:
    """A tree's foot. The air flows round a trunk, so what counts is its width and not its height."""
    return Post(x, y, 5.0 * radius, np.full(72, radius), radius, np.full(5, 0.6 * radius), np.ones(5), crown, leafy)


def stone(points: np.ndarray, ground, bearing: float) -> Post | None:
    """A rock from its corner points in the scene, for a wind that blows toward ``bearing``. None if it does not stand up from the ground."""
    above = points[:, 2] - ground(points[:, 0], points[:, 1])
    tall = float(above.max())
    if tall < 0.05:
        return None
    low = points[(above > -0.25 * tall) & (above < max(0.4 * tall, 0.1))]
    low = points[above > -0.1] if len(low) < 12 else low
    x, y = 0.5 * (low[:, 0].min() + low[:, 0].max()), 0.5 * (low[:, 1].min() + low[:, 1].max())
    angle, away = np.arctan2(low[:, 0] - x, low[:, 1] - y), np.hypot(low[:, 0] - x, low[:, 1] - y)
    outline = np.zeros(72)
    np.maximum.at(outline, np.minimum(((angle / (2.0 * np.pi)) % 1.0 * 72).astype(int), 71), away)
    known = outline > 0.0
    turn = np.arange(72)
    outline = np.interp(turn, turn[known], outline[known], period=72)
    outline = 0.25 * np.roll(outline, 1) + 0.5 * outline + 0.25 * np.roll(outline, -1)
    wx, wy = _toward(bearing)
    up = above > 0.0
    down = (points[up, 0] - x) * wx + (points[up, 1] - y) * wy
    side = (points[up, 0] - x) * wy - (points[up, 1] - y) * wx
    wide, rows = max(float(np.abs(side).max()), 0.03), 15
    row = np.clip(((side / wide + 1.0) * 0.5 * (rows - 1)).round().astype(int), 0, rows - 1)
    back, rise = np.full(rows, -np.inf), np.zeros(rows)
    np.maximum.at(back, row, down)
    np.maximum.at(rise, row, above[up] / tall)
    known = np.isfinite(back)
    back = np.interp(np.arange(rows), np.arange(rows)[known], back[known])
    return Post(float(x), float(y), tall, outline, wide, back, rise)


@dataclass
class Screen:
    """A wall in the wind: the middle of the foot of its front, the compass bearing the front looks in, length, height and thickness."""

    x: float
    y: float
    bearing: float
    long: float
    tall: float
    thick: float = 0.3


def line_of(p: SnowParams, time: float | None) -> float:
    """Height of the snow line on a day of the year; minus infinity where snow lies everywhere."""
    if p.snow_line is None and p.amount != "season":
        return -np.inf
    line = 0.0 if p.snow_line is None else p.snow_line
    if p.amount == "season":
        line += p.line_rise * (0.5 - 0.5 * np.cos(2.0 * np.pi * ((0.04 if time is None else time) - COLDEST)))
    return float(line)


class Cover:
    """Snow on a piece of land. ``ground`` has ``height_at`` and ``slope_at``, or is None for a flat plane."""

    def __init__(self, params: SnowParams, ground=None, seed: int = 0, posts=(), sun: float = 180.0, time: float | None = None, bearing: float = 90.0, walls=()):
        self.walls = list(walls)
        self.params, self.ground, self.seed, self.posts = params, ground, int(seed), list(posts)
        self.sun, self.bearing = sun, params.wind_direction if params.wind_direction is not None else bearing
        self.line = line_of(params, time)

    # ------------------------------------------------------------------------------------- the land
    def height(self, x, y) -> np.ndarray:
        return np.zeros(np.shape(x)) if self.ground is None else np.asarray(self.ground.height_at(x, y), np.float64)

    def _land(self, x, y) -> np.ndarray:
        """Depth on open ground before anything stands on it: what fell, moved about by the wind over the shape of the land."""
        p = self.params
        depth = np.full(x.shape, p.depth)
        if self.ground is not None:
            z = self.height(x, y)
            if np.isfinite(self.line):
                over = (z - self.line) / p.line_band
                depth = depth * smoothstep(-0.5, 0.7, over + 0.5 * fbm2(x / 70.0, y / 70.0, self.seed + 3, 3)) * (1.0 + 0.5 * smoothstep(1.0, 6.0, over))
            # Shelter is how steeply the land rises toward where the wind comes from, as far as it is felt (after A. Winstral and others, 2002).
            wx, wy = _toward(self.bearing)
            shelter = np.max([(self.height(x - d * wx, y - d * wy) - z) / d for d in (2.5, 7.0, 20.0, 55.0)], axis=0)
            depth = depth * np.clip(1.0 + p.wind * np.clip(shelter / 0.16, -0.95, 1.6), 0.05, 2.4)
            slope = self.ground.slope_at(x, y)
            depth = depth * smoothstep(64.0, 40.0, slope)
            if p.melt > 0.0:
                sx, sy = _toward(self.sun)
                facing = (self.height(x - 2.0 * sx, y - 2.0 * sy) - self.height(x + 2.0 * sx, y + 2.0 * sy)) / 4.0
                depth = depth * np.clip(1.0 - 2.2 * p.melt * facing, 0.0, 1.5) - 0.06 * p.melt * smoothstep(0.1, 0.5, facing)
        return depth

    def _uneven(self, x, y, spacing, down, side) -> np.ndarray:
        """Meters added to the depth by how it drifted and settled, without regard to what stands there."""
        p, s = self.params, self.seed
        soft = 0.9 * fbm2(x / 9.0, y / 9.0, s + 11, 2) + 0.55 * fbm2(down / 3.2, side / 1.3, s + 12, 2)
        # The ground below is tufts and holes, which thin snow follows at half their height.
        tufts = fbm2(x / 0.42, y / 0.42, s + 13, 2)
        out = p.depth * p.patchy * (1.25 * soft + 0.8 * tufts * smoothstep(0.25, 0.06, p.depth))
        out = out + 0.010 * tufts * smoothstep(0.03, 0.12, p.depth) + 0.022 * p.wind * fbm2(down / 1.9, side / 0.38, s + 14, 2)
        return out

    def _ripples(self, x, y, spacing, down, side) -> np.ndarray:
        """Ridges a few millimeters high across the wind, in patches where it ran over open snow."""
        p, s = self.params, self.seed
        out = np.zeros(x.shape)
        near = spacing < 0.05
        if p.ripples * p.wind > 0.0 and near.any():
            d, c = down[near], side[near]
            size = 0.13 + 0.03 * noise2(d / 5.0, c / 5.0, s + 21)
            bend = 0.10 * fbm2(d / 1.6, c / 0.8, s + 22, 2)
            wave = 1.0 - np.abs(noise2((d + bend) / size, c / (7.0 * size), s + 23)) * 2.6           # crests that fork and end
            small = 1.0 - np.abs(noise2((d + 0.6 * bend) / 0.05, c / 0.34, s + 24)) * 2.4
            where = smoothstep(0.0, 0.5, fbm2(d / 3.1, c / 1.3, s + 25, 3) + 1.5 * (p.ripples - 0.45))
            out[near] = (0.0075 * p.wind * np.clip(wave, 0.0, 1.0) * where + 0.0018 * np.clip(small, 0.0, 1.0) * (1.0 - 0.6 * where)) * smoothstep(0.05, 0.02, spacing[near]) * (1.0 - p.age)
        if p.age > 0.3 and near.any():
            # Sun and warm wind eat shallow bowls into old snow.
            i, j = x[near] / 0.16, y[near] / 0.16
            bowl = np.full(i.shape, 9.0)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = np.floor(i) + di, np.floor(j) + dj
                    bowl = np.minimum(bowl, np.hypot(a + hash2(a, b, s, 31) - i, b + hash2(a, b, s, 32) - j))
            out[near] += 0.022 * (p.age - 0.3) * np.clip(bowl, 0.0, 1.0) ** 2
        return out

    def _grains(self, x, y, spacing) -> np.ndarray:
        """Crumbs and small pits of a crust that has begun to form, in patches."""
        out, near = np.zeros(x.shape), spacing < 0.012
        if near.any():
            u, v = x[near], y[near]
            rough = smoothstep(-0.3, 0.5, fbm2(u / 1.4, v / 1.4, self.seed + 27, 3))
            out[near] = (0.0030 * fbm2(u / 0.052, v / 0.052, self.seed + 28, 3, gain=0.62)) * (0.25 + 0.75 * rough) * smoothstep(0.012, 0.006, spacing[near])
        return out

    # --------------------------------------------------------------------------------- what stands there
    def _around(self, post: Post, x, y, depth) -> tuple[np.ndarray, np.ndarray]:
        """A factor on the depth and meters added to it round one rock or trunk, for points near it."""
        p = self.params
        wx, wy = _toward(self.bearing)
        dx, dy = x - post.x, y - post.y
        away = np.hypot(dx, dy) + 1e-9
        bearing = np.arctan2(dx, dy)
        edge = away - np.interp((bearing / (2.0 * np.pi)) % 1.0 * 72.0, np.arange(73) + 0.5, np.append(post.outline, post.outline[0]), period=72)
        down, side = dx * wx + dy * wy, dx * wy - dy * wx
        size = min(post.tall, 4.0 * post.wide) * p.drifts            # the air goes over a low thing and round a narrow one
        keep, more = np.ones(x.shape), np.zeros(x.shape)
        if size > 0.0 and p.wind > 0.0:
            power = p.wind * min(1.0, size / 0.5)
            lee = down / away
            windward = smoothstep(0.55, -0.35, lee)
            near = np.exp(-np.maximum(edge - 0.16 * size, 0.0) ** 2 / (0.30 * size) ** 2)
            keep = keep * (1.0 - 0.88 * power * windward * near)
            more = more + 0.45 * power * min(depth, 0.35 * size) * windward * np.exp(-((edge - 0.95 * size) / (0.38 * size)) ** 2)
            # Two scoured lanes run on along the flanks, and between them lies the tail.
            place = (side / post.wide + 1.0) * 0.5 * (len(post.back) - 1)
            behind = down - np.interp(place, np.arange(len(post.back)), post.back)
            t = np.clip(behind / (5.2 * size + 1e-6), 0.0, 1.0)
            wander = 0.10 * size * noise2(down / (1.1 * size + 0.1), np.full(x.shape, post.x), self.seed + 41) * smoothstep(0.0, 0.5, t)
            off = np.abs(side - wander)
            lane = np.exp(-((off - post.wide * (1.06 - 0.25 * t) - 0.10 * size) / (0.20 * size + 0.05 * post.wide)) ** 2)
            keep = keep * (1.0 - 0.6 * power * lane * smoothstep(-0.3 * size, 0.3 * size, behind) * (1.0 - t) ** 1.5)
            high = min(0.72 * size, 0.10 + 2.3 * depth) * power
            shape = np.clip(1.0 - (off / (post.wide * (1.06 - 0.62 * t) + 1e-6)) ** 1.3, 0.0, 1.0)
            crest = np.interp(place, np.arange(len(post.rise)), post.rise) ** 0.5
            scoop = 0.45 + 0.55 * smoothstep(0.02, 0.45, behind / size)
            more = more + high * shape * (0.35 + 0.65 * crest) * scoop * (1.0 - t) ** 1.35 * smoothstep(-0.6, 0.0, behind / size)
        # Snow shrinks back from what the sun warms, most on the sunny side, and its edge leans in round as it does.
        warm = 0.5 + 0.5 * np.cos(bearing - np.radians(self.sun))
        gap = (0.03 + p.melt * (0.10 + 0.55 * warm ** 2) * min(1.0, 0.35 + post.wide)) * (1.0 + 0.6 * noise2(x / 0.23, y / 0.23, self.seed + 42))
        rim = smoothstep(-0.02, 1.0, edge / np.maximum(gap, 0.01))
        least = max(0.0, 0.55 - 1.3 * p.melt)
        keep = keep * (least + (1.0 - least) * rim) - 0.25 * smoothstep(0.35, 0.8, p.melt) * (1.0 - rim)
        if post.crown > 0.0:
            inside = smoothstep(1.05, 0.55, away / post.crown)
            keep = keep * (1.0 - post.leafy * inside * min(1.0, 2.0 * p.under_trees))
        return keep, more

    def _along(self, wall: Screen, x, y, depth: float) -> tuple[np.ndarray, np.ndarray]:
        """The same along a wall: a trough at its foot and a low bank before it on the windward side, a long drift in its lee."""
        p = self.params
        (nx, ny), (wx, wy) = _toward(wall.bearing), _toward(self.bearing)
        dx, dy = x - wall.x, y - wall.y
        front, along = dx * nx + dy * ny, dx * ny - dy * nx
        out = np.where(front > -0.5 * wall.thick, front, -wall.thick - front)          # meters before the nearer face
        beyond = np.maximum(np.abs(along) - 0.5 * wall.long, 0.0)
        edge = np.hypot(np.maximum(out, 0.0), beyond)
        face = np.clip((front + 0.5 * wall.thick) / (0.3 * wall.thick + beyond), -1.0, 1.0)     # 1 before its front, -1 behind it
        blown = (wx * nx + wy * ny) * face                                            # above 0 on the lee side
        tall = wall.tall * min(p.drifts, 1.5)
        power = p.wind * min(1.0, wall.tall / 0.8) * smoothstep(0.9 * tall + 0.1, 0.0, beyond)
        wave = 1.0 + 0.45 * noise2(along / (1.1 * tall + 0.3), np.full(x.shape, 0.37 * wall.x), self.seed + 43)
        windward, lee = power * np.clip(-1.4 * blown, 0.0, 1.0), power * np.clip(1.4 * blown, 0.0, 1.0)
        keep = 1.0 - 0.85 * windward * np.exp(-(edge / (0.22 * tall + 0.05)) ** 2)
        more = 0.55 * depth * windward * wave * np.exp(-((edge - 0.75 * tall) / (0.36 * tall + 0.05)) ** 2)
        high = min(0.38 * tall, 0.05 + 1.7 * depth)
        more = more + high * lee * wave * (0.5 + 0.5 * smoothstep(0.0, 0.3 * tall, edge)) * np.exp(-(edge / (1.9 * tall + 0.1)) ** 1.5)
        warm = np.clip(np.cos(np.radians(self.sun - wall.bearing)) * face, 0.0, 1.0)
        gap = 0.02 + p.melt * (0.06 + 0.5 * warm) * (1.0 + 0.5 * noise2(along / 0.3, out / 0.3, self.seed + 44))
        least = max(0.0, 0.7 - 1.2 * p.melt)
        return keep * (least + (1.0 - least) * smoothstep(0.0, 1.0, edge / gap)), more

    def _dropped(self, x, y, spacing) -> np.ndarray:
        """Holes and crumbs under crowns, where lumps of snow fell from the branches."""
        p, out = self.params, np.zeros(x.shape)
        for n, post in enumerate(self.posts):
            if post.crown <= 0.0 or p.under_trees <= 0.0:
                continue
            away = np.hypot(x - post.x, y - post.y)
            pick = np.flatnonzero((away < post.crown) & (spacing < 0.03))
            if not pick.size:
                continue
            u, v, share = x[pick] / 0.19, y[pick] / 0.19, p.under_trees * smoothstep(1.0, 0.5, away[pick] / post.crown)
            grouped = smoothstep(-0.2, 0.5, noise2(x[pick] / 0.9, y[pick] / 0.9, self.seed + 51 + n))
            add = np.zeros(pick.size)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = np.floor(u) + di, np.floor(v) + dj
                    there = hash2(a, b, self.seed, 52 + n) < 0.5 * share * grouped
                    gap = np.hypot(a + hash2(a, b, self.seed, 61) - u, b + hash2(a, b, self.seed, 62) - v) * 0.19
                    wide = 0.007 + 0.034 * hash2(a, b, self.seed, 63) ** 2.5
                    hole = -0.9 * wide * smoothstep(1.25, 0.6, gap / wide) + 0.25 * wide * np.exp(-((gap / wide - 1.35) / 0.3) ** 2)
                    crumb = np.sqrt(np.clip(0.3 * wide ** 2 - gap ** 2, 0.0, None))
                    add += there * np.where(hash2(a, b, self.seed, 64) < 0.72, hole, crumb)
            out[pick] += add
        return out

    # ------------------------------------------------------------------------------------------ answers
    def depth_at(self, x, y, spacing=None) -> np.ndarray:
        """Depth of the snow in meters, below 0 where the ground is bare. ``spacing`` is the distance between the points asked about."""
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        spacing = np.zeros(x.shape) if spacing is None else np.broadcast_to(np.asarray(spacing, np.float64), x.shape)
        wx, wy = _toward(self.bearing)
        down, side = x * wx + y * wy, x * wy - y * wx
        land = self._land(x, y)
        share = np.clip(land / self.params.depth, 0.0, 1.0)
        out = land + self._uneven(x, y, spacing, down, side) * share ** 0.5
        for post in self.posts:
            far = max(post.crown * 1.1, post.outline.max() + 7.0 * min(post.tall, 4.0 * post.wide) * max(self.params.drifts, 0.3) + 0.8)
            pick = np.flatnonzero((np.abs(x - post.x) < far) & (np.abs(y - post.y) < far))
            if pick.size:
                keep, more = self._around(post, x[pick], y[pick], self.params.depth)
                out[pick] = np.where(out[pick] > 0.0, out[pick] * np.maximum(keep, 0.0), out[pick]) + np.minimum(keep, 0.0) * 0.1 + more * share[pick]
        for wall in self.walls:
            far = 0.5 * wall.long + 5.0 * wall.tall + 1.0
            pick = np.flatnonzero((np.abs(x - wall.x) < far) & (np.abs(y - wall.y) < far))
            if pick.size:
                keep, more = self._along(wall, x[pick], y[pick], self.params.depth)
                out[pick] = np.where(out[pick] > 0.0, out[pick] * keep, out[pick]) + more * share[pick]
        fine = self._ripples(x, y, spacing, down, side) + self._dropped(x, y, spacing) + self._grains(x, y, spacing)
        return out + np.where(out > 0.0, np.maximum(fine, -0.6 * np.maximum(out, 0.0)), 0.0) * smoothstep(0.0, 0.05, out)

    def surface(self, x, y, spacing) -> tuple[np.ndarray, np.ndarray]:
        """Height of the snow's surface and its depth. Where there is none the surface runs on just under the ground."""
        depth = self.depth_at(x, y, spacing)
        ground = self.height(x, y)
        if self.ground is not None:
            # Deep snow does not follow every bump.
            around = np.mean([self.height(x + 0.35 * np.cos(a), y + 0.35 * np.sin(a)) for a in np.arange(5) * 0.4 * np.pi], axis=0)
            ground = ground + smoothstep(0.05, 0.5, depth) * (around - ground)
        round_edge = 0.035
        up = np.where(depth > round_edge, depth, np.sqrt(np.clip(depth, 0.0, None) * round_edge))
        return ground + np.where(depth > 0.0, up, -0.015 - np.clip(-depth, 0.0, 0.1)), depth


def standing(depth: np.ndarray, tall: float, stalks: float) -> np.ndarray:
    """Share of the grass that shows over snow of this depth: leaves ``tall`` meters high and stalks of ``stalks`` meters."""
    leaves = np.clip(1.0 - np.maximum(depth, 0.0) / max(0.75 * tall, 0.01), 0.0, 1.0)
    return np.maximum(leaves ** 1.5, 0.05 * np.clip(1.0 - np.maximum(depth, 0.0) / max(0.8 * stalks, 0.01), 0.0, 1.0))


def cap(top: np.ndarray, cell: float, deep: float, bearing: float, wind: float, seed: int) -> np.ndarray:
    """Thickness of the snow on top of a rock, over its height ``top`` seen from above (NaN beside it), in meters; 0 where none holds.

    It lies where the top is flatter than about fifty degrees and is thickest away from the edges, so a cap is a cushion with a round rim. The
    windward edge is blown clean."""
    from .terrain_erosion import blur

    there = np.isfinite(top)
    filled = np.where(there, top, np.nanmin(top) if there.any() else 0.0)
    smooth = blur(filled.astype(np.float32), 0.03 / cell)
    gy, gx = np.gradient(smooth, cell)
    jj, ii = np.mgrid[:top.shape[0], :top.shape[1]]
    u, v = ii * cell, jj * cell
    rough = fbm2(u / 0.16, v / 0.16, seed + 71, 3)
    wx, wy = _toward(bearing)
    climb = gx * wx + gy * wy                                     # above 0 on faces the wind blows against
    hold = smoothstep(1.3, 0.65, np.hypot(gx, gy) + 0.4 * rough + 0.9 * wind * np.maximum(climb, 0.0)) * there
    inner = blur(hold.astype(np.float32), max(0.55 * deep, 0.02) / cell)
    # The rim frays where the snow is thin, and crumbs that lie apart from the rest have slid off.
    thin = smoothstep(0.09, 0.02, deep)
    fray = (0.03 + 0.21 * thin) * (fbm2(u / 0.055, v / 0.055, seed + 74, 3) + 0.5 * thin * noise2(u / 0.018, v / 0.018, seed + 75))
    alone = smoothstep(0.34, 0.20, blur(hold.astype(np.float32), 0.10 / cell)) if min(top.shape) * cell > 0.4 else 0.0
    share = np.clip((inner - 0.38 + fray - 0.5 * alone) / 0.6, 0.0, 1.0)
    share = 0.55 * np.sqrt(1.0 - (1.0 - share) ** 2) + 0.45 * share
    full = deep * (1.0 + 0.30 * fbm2(u / 0.5, v / 0.5, seed + 72, 2)) + 0.004 * fbm2(u / 0.035, v / 0.035, seed + 73, 3)
    # Deep snow bridges the small hollows of the stone.
    reach = max(0.6 * deep, 0.01) / cell
    even = blur((filled * there).astype(np.float32), reach) / np.maximum(blur(there.astype(np.float32), reach), 0.2)
    return np.where(there & (share > 0.0), share * np.maximum(full, 0.0) + share ** 2 * np.clip(even - filled, -0.3 * deep, 0.8 * deep), 0.0)
