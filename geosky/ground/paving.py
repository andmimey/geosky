"""Hard ground: flagstones, setts in rows or arcs, slabs, and a street of asphalt with its curbs and gutters. NumPy only;
:mod:`geosky.ground.paving_build` draws it.

A pavement is made of units laid on sand, and everything that makes it look old follows from use and water. Where people walk the stones are
worn smooth and the joints stay bare; where nobody does, moss and weeds fill them. The bed settles in shallow dips, water runs to the lowest
of them and stays, and the roots of a tree push up the stones around its pit. :class:`Paving` works all that out for any point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import masonry
from .terrain_noise import fbm2, hash2, noise2
from .terrain_shape import smoothstep

SURFACES = ("flagstones", "setts", "setts_arcs", "slabs", "asphalt")
ROAD = ("asphalt", "setts", "setts_arcs")
WEEDS = "geosky_weeds"                          # on the paving: where a plant can root


@dataclass
class PavingParams(ParamSet):
    """What the ground is paved with, and what years of feet and rain have done to it."""

    surface: str = P("setts", doc="What lies there: flagstones (large slabs of stone in courses), setts (small blocks in rows), setts_arcs (the same laid in fans), slabs (square concrete) or asphalt. With a road this is the pavement beside it.", group="layout", choices=SURFACES)
    stone: str = P("granite", doc="What it is made of.", group="layout", choices=("granite", "basalt", "sandstone", "limestone", "slate", "concrete"))
    size: list = P([60.0, 60.0], doc="Length along bearing and width across it, in meters.", group="layout")
    position: list = P([0.0, 0.0], doc="Middle of the paved ground.", group="layout")
    bearing: float = P(0.0, 0.0, 360.0, "Compass bearing of its length. Courses lie across it, and a road runs along it.", "layout")
    unit: float = P(0.10, 0.04, 1.5, "Width of a course in meters: 0.09 to 0.12 for setts, 0.4 to 0.7 for flagstones, 0.3 to 0.5 for slabs.", "layout")
    joint: float = P(11.0, 1.0, 40.0, "Width of the joints in millimeters. Sawn slabs 4, flagstones 8, old setts 12 to 18.", "layout")
    road: float = P(0.0, 0.0, 30.0, "Width of a carriageway down the middle in meters. 0 for none, which is a square or a footway.", "street")
    road_surface: str = P("asphalt", doc="What the carriageway is made of.", group="street", choices=ROAD)
    curb: float = P(0.12, 0.0, 0.3, "Height of the curbs above the gutter in meters.", "street")
    gutter: int = P(2, 0, 5, "Rows of setts in the gutter beside each curb. 0 lets the road run up to it.", "street")
    fall: float = P(1.5, 0.0, 6.0, "How steeply the surface is laid so that water runs off it, in percent. A road falls to both sides, a square along its width.", "street")
    uneven: float = P(0.5, 0.0, 2.0, "How far the bed has settled: dips where puddles stay, units that lean and stand proud. 0 is new work.", "age")
    worn: float = P(0.5, 0.0, 1.0, "Wear of the edges and faces by feet and wheels.", "age")
    use: float = P(0.5, 0.0, 1.0, "How many people pass. Low: moss and weeds everywhere but on the trodden line. High: bare joints, dark spots, polish.", "age")
    path: list | None = P(None, doc="Points [x, y] of the line people walk. Empty: along the middle of it, and clear of walls and trees.", group="age")
    green: float = P(0.5, 0.0, 1.0, "Moss in the joints and algae on the stone, in the corners that are damp and not walked on.", "age")
    weeds: float = P(0.4, 0.0, 1.0, "Grass and weeds in the joints, sown there unless the scene has grass of its own.", "age")
    stains: float = P(0.5, 0.0, 1.0, "Dark spots, drips of oil on a road, tide lines round puddles.", "age")
    wet: float = P(0.0, 0.0, 1.0, "Water. 0 dry, 0.3 the last puddles of a shower, 0.6 damp all over with puddles in every dip, 1 still raining.", "age")
    pit: float = P(1.5, 0.0, 6.0, "Side of the square of open earth that is left round every tree that stands in the paving, in meters. 0 paves up to the trunk.", "trees")
    heave: float = P(0.5, 0.0, 2.0, "How far roots have lifted the stones round a tree.", "trees")
    reach: float = P(160.0, 5.0, 600.0, "Drawn with real joints this far from the first camera, in meters.", "detail")
    fineness: float = P(1.3, 0.3, 4.0, "1 draws it in cells of two pixels of the first camera's picture, 2 in cells of one.", "detail")


PRESETS = {
    "setts": {"description": "Granite blocks a hand wide in straight rows: an old lane, mossy where nobody treads.",
              "environments": ["city", "coast"], "uneven": 0.7, "green": 0.6, "joint": 14.0},
    "setts_arcs": {"description": "Small granite setts laid in arcs side by side, the floor of a market square.",
                   "environments": ["city"], "surface": "setts_arcs", "unit": 0.095, "joint": 11.0},
    "flagstones": {"description": "Large worn slabs of sandstone in courses of different width.",
                   "environments": ["city"], "surface": "flagstones", "stone": "sandstone", "unit": 0.55, "joint": 9.0, "uneven": 0.45, "green": 0.35, "weeds": 0.3},
    "slabs": {"description": "Square concrete slabs, half a slab apart from row to row: the ordinary footway.",
              "environments": ["city"], "surface": "slabs", "stone": "concrete", "unit": 0.40, "joint": 5.0, "uneven": 0.5, "green": 0.3, "weeds": 0.35, "worn": 0.35},
    "asphalt": {"description": "An asphalt yard or path with cracks and patches, grass where it has split.",
                "environments": ["city"], "surface": "asphalt", "uneven": 0.6, "weeds": 0.25, "green": 0.25},
    "street": {"description": "A street: asphalt falling to gutters of setts, granite curbs, and footways of concrete slabs.",
               "environments": ["city"], "surface": "slabs", "stone": "concrete", "unit": 0.40, "joint": 5.0, "road": 7.0, "size": [160.0, 15.0], "green": 0.3, "weeds": 0.35, "use": 0.6},
    "square": {"description": "A town square to the edge of sight: setts in arcs, trodden clean in the middle and green along its walls.",
               "environments": ["city"], "surface": "setts_arcs", "unit": 0.095, "joint": 11.0, "size": [150.0, 150.0], "uneven": 0.5},
}


def resolve(spec: dict | str) -> PavingParams:
    """Parameters for a spec such as ``{"preset": "flagstones", "size": [20, 12]}``."""
    from .. import environments

    spec = {"preset": spec} if isinstance(spec, str) else dict(spec)
    name = spec.pop("preset", "setts")
    if name not in PRESETS:
        raise ValueError(f"unknown paving preset {name!r}; known: {', '.join(PRESETS)}")
    p = PavingParams.from_dict({**environments.values(PRESETS[name]), **spec})
    if len(p.size) != 2 or min(p.size) <= 0.5:
        raise ValueError(f"paving: size {p.size!r} has to be [length, width] in meters")
    return p


@dataclass
class Ground:
    """The pavement at a set of points: height ``z``, and what the shader needs. ``kind`` numbers the materials of :meth:`Paving.kinds`."""

    z: np.ndarray
    color: np.ndarray        # (n, 4): the unit's color, and how much of the point is joint
    green: np.ndarray        # moss: 0 none, 1 covered
    wet: np.ndarray          # 0 dry, 1 wet; above 1 standing water
    worn: np.ndarray         # 1 where many feet pass
    dirt: np.ndarray
    kind: np.ndarray
    weeds: np.ndarray        # how well a seed would grow here, 0 to 1
    inside: np.ndarray       # meters from the edge of the pavement, above 0 inside


class Paving:
    """One paved piece of ground. ``trunks`` are the trees as (x, y, radius), ``walls`` as (x, y, bearing, half width, thickness)."""

    def __init__(self, params: PavingParams, ground=None, seed: int = 0, trunks=(), walls=()):
        self.params, self.ground, self.seed = params, ground, int(seed)
        p = params
        a = np.radians(p.bearing)
        self.along, self.across = (float(np.sin(a)), float(np.cos(a))), (float(np.cos(a)), -float(np.sin(a)))
        self.half = (0.5 * float(p.size[0]), 0.5 * float(p.size[1]))
        self.trunks = [t for t in trunks if self.within(np.array([t[0]]), np.array([t[1]]))[0] > 0.0]
        self.walls = list(walls)
        rng = np.random.default_rng([self.seed, 5])
        vary = {"flagstones": 0.38, "setts": 0.12}.get(p.surface, 0.01)
        self.bounds = masonry.rows(-self.half[0] - 1.0, self.half[0] + 1.0, p.unit, vary, rng)
        self.gutters = [masonry.rows(0.0, 0.11 * p.gutter, 0.11, 0.05, rng)] if p.gutter else []
        self.road_rows = masonry.rows(-self.half[0] - 1.0, self.half[0] + 1.0, 0.11, 0.1, rng)
        self.pool = None

    # -------------------------------------------------------------------------------------- places
    def own(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Meters along and across from the middle."""
        dx, dy = np.asarray(x, float) - self.params.position[0], np.asarray(y, float) - self.params.position[1]
        return dx * self.along[0] + dy * self.along[1], dx * self.across[0] + dy * self.across[1]

    def within(self, x, y) -> np.ndarray:
        """Meters to the edge of the paved ground, below 0 outside."""
        u, v = self.own(x, y)
        return np.minimum(self.half[0] - np.abs(u), self.half[1] - np.abs(v))

    def kinds(self) -> list[str]:
        p = self.params
        return [("asphalt" if p.surface == "asphalt" else p.stone), (p.road_surface if p.road_surface == "asphalt" else "granite") if p.road else "granite", "granite", "soil"]

    def _pit(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the edge of the nearest tree pit, below 0 inside it, and how much roots lift the ground there."""
        p = self.params
        gap, lift = np.full(np.shape(x), 1e3), np.zeros(np.shape(x))
        u, v = self.own(x, y)
        for n, (tx, ty, radius) in enumerate(self.trunks):
            a, b = self.own(tx, ty)
            side = 0.5 * max(p.pit, 2.0 * radius + 0.35) if p.pit > 0.0 else radius + 0.03
            if p.pit > 0.0:
                gap = np.minimum(gap, np.maximum(np.abs(u - a), np.abs(v - b)) - side)
            else:
                gap = np.minimum(gap, np.hypot(u - a, v - b) - side)
            far = np.hypot(u - a, v - b)
            turn = np.arctan2(v - b, u - a)
            ridge = np.clip(0.35 + 1.1 * noise2(1.1 * np.cos(turn) + 9.0 * n, 1.1 * np.sin(turn), self.seed + 91), 0.0, 1.2)
            lift = np.maximum(lift, p.heave * 0.055 * min(radius / 0.2, 2.0) * ridge * np.exp(-((far - side) / (0.9 + 2.0 * radius)) ** 2))
        return gap, lift

    def busy(self, x, y) -> np.ndarray:
        """How much the ground is walked or driven on, 0 to 1."""
        p = self.params
        u, v = self.own(x, y)
        wander = 0.9 * fbm2(u / 6.0, v / 6.0, self.seed + 61, 2)
        if p.path:
            line = np.asarray(p.path, float)
            gap = np.full(np.shape(x), np.inf)
            for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
                dx, dy = bx - ax, by - ay
                t = np.clip(((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
                gap = np.minimum(gap, np.hypot(x - ax - t * dx, y - ay - t * dy))
            trodden = smoothstep(1.7, 0.3, gap + 0.5 * wander)
        elif p.road > 0.0:
            side = np.abs(v)
            lanes = np.abs(np.abs(side - 0.25 * p.road) - 0.85)
            foot = side - 0.5 * p.road
            trodden = np.where(side < 0.5 * p.road, smoothstep(0.9, 0.2, lanes) * 0.7 + 0.25, smoothstep(0.25, 0.8, foot + 0.2 * wander) * smoothstep(0.1, 0.9, self.half[1] - side + 0.3 * wander))
        else:
            trodden = smoothstep(0.15, 1.0, (self.half[1] - np.abs(v)) / min(self.half[1], 4.0) + 0.3 * wander)
        for tx, ty, radius in self.trunks:
            trodden = trodden * smoothstep(radius + 0.3, radius + 0.5 * max(p.pit, 0.6) + 1.3, np.hypot(x - tx, y - ty) + 0.3 * wander)
        trodden = trodden * smoothstep(0.15, 1.25, self.to_wall(x, y) + 0.35 * wander)
        return np.clip(trodden * (0.25 + 1.5 * p.use), 0.0, 1.0)

    def to_wall(self, x, y) -> np.ndarray:
        """Meters to the foot of the nearest wall."""
        gap = np.full(np.shape(x), 1e3)
        for wx, wy, bearing, half, thick in self.walls:
            a = np.radians(bearing)
            out = (x - wx) * np.sin(a) + (y - wy) * np.cos(a)
            side = (x - wx) * np.cos(a) - (y - wy) * np.sin(a)
            gap = np.minimum(gap, np.hypot(np.maximum(np.abs(side) - half, 0.0), np.maximum(np.maximum(out, -thick - out), 0.0)))
        return gap

    # ------------------------------------------------------------------------------------ heights
    def level(self, x, y) -> np.ndarray:
        """Meters by which the pavement lies above or below the land it was laid on, without the single stones: the fall to the gutters, the
        road between its curbs, dips and heaved places. People and plants stand on this."""
        p = self.params
        u, v = self.own(x, y)
        fall = 0.01 * p.fall
        sunk = p.uneven * (0.011 * fbm2(u / 2.6, v / 2.6, self.seed + 71, 2) + 0.016 * noise2(u / 7.0, v / 7.0, self.seed + 72)
                           + 0.0075 * fbm2(u / 0.95, v / 0.95, self.seed + 74, 3))
        if p.road > 0.0:
            side = np.abs(v)
            half = 0.5 * p.road
            crown = fall * (half - np.minimum(side, half)) * 1.3
            ruts = -0.006 * p.uneven * np.exp(-((np.abs(np.abs(side - 0.5 * half) - 0.85)) / 0.28) ** 2)
            out = np.where(side < half, -p.curb + crown + ruts, fall * np.minimum(side - half, 6.0) * 0.8)
        else:
            out = np.zeros(np.shape(x)) if p.surface == "asphalt" else 0.35 * fall * (np.abs(((v / 9.0) % 2.0) - 1.0) - 0.5) * 9.0
        gap, lift = self._pit(x, y)
        out = out + sunk + lift
        return np.where(gap < 0.0, out - 0.05 - 0.02 * noise2(u / 0.5, v / 0.5, self.seed + 73), out) * smoothstep(-0.02, 0.0, self.within(x, y))

    def height(self, x, y) -> np.ndarray:
        land = np.zeros(np.shape(x)) if self.ground is None else np.asarray(self.ground.height_at(x, y), float)
        return land + self.level(x, y)

    def _puddles(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Height of the water that stands on the pavement and its depth, which is below 0 where there is none."""
        from . import terrain_erosion as erosion

        p = self.params
        if p.wet <= 0.0:
            return np.full(np.shape(x), -1e3), np.full(np.shape(x), -1.0)
        if self.pool is None:
            wide = [min(h, 45.0) for h in self.half]
            cell = max(2.0 * max(wide) / 900.0, 0.05)
            au, av = (np.arange(-w, w + 0.5 * cell, cell) for w in wide)
            gu, gv = np.meshgrid(au, av)
            px = p.position[0] + gu * self.along[0] + gv * self.across[0]
            py = p.position[1] + gu * self.along[1] + gv * self.across[1]
            bed = self.height(px.ravel(), py.ravel()).reshape(gu.shape)
            bed = np.where(self._pit(px, py)[0] < 0.1, bed + 0.05, bed)
            # Wide dips have a drain: only those a step or two across keep their water.
            bed = bed - _spread(bed, max(int(round(1.3 / cell)), 1)) + 0.006 * gv
            full = erosion.fill_pits(bed.astype(np.float32), 1e-6, 800).astype(float)
            # A dip is left with the share of its water that has neither drained into the joints nor dried.
            self.pool = (-wide[0], -wide[1], cell, full - bed - 0.011 * (1.0 - p.wet) ** 1.5)
        x0, y0, cell, water = self.pool
        u, v = self.own(x, y)
        from ..water.heights import bilinear

        depth = np.where((np.abs(u) < -x0) & (np.abs(v) < -y0), bilinear(water, (u - x0) / cell, (v - y0) / cell), -1.0)
        depth = np.where(self._pit(x, y)[0] < 0.1, -1.0, depth)                 # the earth of a pit drinks it
        return self.height(x, y) + depth, depth

    # -------------------------------------------------------------------------------------- stones
    def _units(self, surface: str, u, v, joint: float, part: int):
        """The units of a surface and how they are made: (units, deep, arris, dome, tilt, step)."""
        p, s = self.params, self.seed + 1000 * part
        w = 0.35 + 0.65 * p.worn
        # Courses lie across the length of the pavement, and so across a road.
        u, v = v, u
        bounds, unit = (self.road_rows, 0.10) if part == 1 else (self.bounds, p.unit)
        bend = 0.012 * p.uneven * np.stack([fbm2(u / 1.7, v / 1.7, s + 81, 2), fbm2(u / 1.7, v / 1.7, s + 82, 2)])
        u, v = u + bend[0], v + bend[1]
        if surface == "setts":
            units = masonry.courses(u, v, bounds, 1.45 * unit, joint, s, 0.5, corner=0.015 * w, turned=0.07)
            units = masonry.chipped(units, u, v, s, 0.03, 0.005)
            own = 0.55 + 0.9 * units.number(s, 26)
            return units, 0.013, 0.015 * w * own, (0.003 + 0.004 * p.worn) * own, 0.05 * p.uneven, 0.0035 * p.uneven
        if surface == "setts_arcs":
            units = masonry.arcs(u, v, 14.0 * unit, unit, 1.08 * unit, joint, s, 0.015 * w)
            units = masonry.chipped(units, u, v, s, 0.03, 0.004)
            own = 0.55 + 0.9 * units.number(s, 26)
            return units, 0.011, 0.013 * w * own, (0.002 + 0.004 * p.worn) * own, 0.05 * p.uneven, 0.003 * p.uneven
        if surface == "flagstones":
            units = masonry.courses(u, v, bounds, 1.45 * unit, joint, s, 0.75, corner=0.012 * w, turned=0.004 + 0.006 * p.uneven)
            units = masonry.chipped(units, u, v, s, 0.05, 0.0035)
            return units, 0.010, 0.011 * w, -0.004 * p.worn, 0.012 * p.uneven, 0.004 * p.uneven
        units = masonry.courses(u, v, bounds, unit, joint, s, 0.01, stagger=lambda row: 0.5 * (row % 2), corner=0.004, turned=0.006 * p.uneven)
        units = masonry.chipped(units, u, v, s, 0.03, 0.0012)
        return units, 0.008, 0.006 * w, 0.0, 0.014 * p.uneven, 0.003 * p.uneven

    def _asphalt(self, u, v, spacing) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Relief, color, cracks (0 to 1) and how well a weed roots, of rolled asphalt."""
        p, s = self.params, self.seed
        fine = smoothstep(0.012, 0.003, spacing)
        z = fine * 0.0016 * noise2(u / 0.007, v / 0.007, s + 101) + 0.0012 * noise2(u / 0.09, v / 0.09, s + 102)
        tone = 1.0 + 0.16 * fbm2(u / 1.3, v / 1.3, s + 103, 3)
        color = masonry.mean_color("asphalt") * tone[:, None]
        mix = masonry.mean_color("asphalt")
        # Patches where a trench was dug and filled again: straight sides, another mix, a line of tar round them.
        count = int(min(10 * p.uneven * p.size[0] * p.size[1] / 600.0, 60))
        for n, own in enumerate(hash2(np.arange(count)[:, None], np.arange(10)[None, :], s, 104)):
            cu, cv = own[3] - 0.5, own[4] - 0.5
            wide, long = 0.5 + 0.8 * own[5], 0.8 + 3.5 * own[6] ** 2
            if own[7] < 0.5:
                wide, long = long, wide
            off = np.maximum(np.abs(u - cu * p.size[0]) - 0.5 * long, np.abs(v - cv * (p.road or p.size[1])) - 0.5 * wide) + 0.012 * noise2(u / 0.13, v / 0.13, s + 105)
            put = off < 0.0
            shade = 0.72 + 0.7 * own[8]
            color[put] = mix * shade * tone[put, None]
            z = np.where(put, 0.004 * (own[9] - 0.4) + 0.8 * z, z)
            tar = smoothstep(0.022, 0.010, np.abs(off))
            color = color * (1.0 - 0.72 * tar[:, None])
            z = z + 0.0015 * tar
        # Cracks follow old joints and run together into nets where the bed gave way.
        gap = np.full(u.shape, 1.0)
        some = fbm2(u / 3.7, v / 3.7, s + 106, 2)
        bu, bv = u + 0.16 * fbm2(u / 0.45, v / 0.45, s + 107, 3), v + 0.16 * fbm2(u / 0.45, v / 0.45, s + 108, 3)
        for size, least in ((2.6, 0.12 - 0.35 * p.uneven), (0.55, 0.62 - 0.45 * p.uneven)):
            wall = _walls(bu, bv, size, s + 109)
            here = some > least
            gap = np.where(here, np.minimum(gap, wall), gap)
        wide = (0.0015 + 0.004 * np.clip(some + 0.3, 0.0, 1.0)) * (0.5 + p.uneven)
        share = np.clip((wide + 0.5 * spacing - gap) / np.maximum(spacing, 0.0015), 0.0, 1.0) * np.clip(2.0 * wide / np.maximum(spacing, 2.0 * wide), 0.0, 1.0)
        z = z - 0.007 * share
        return z, color, share, smoothstep(0.03, 0.005, gap) * smoothstep(0.15, 0.5, some)

    def at(self, x, y, spacing) -> Ground:
        """The pavement at points ``spacing`` meters apart."""
        p, s = self.params, self.seed
        x, y = np.asarray(x, float), np.asarray(y, float)
        spacing = np.broadcast_to(np.asarray(spacing, float), x.shape)
        u, v = self.own(x, y)
        inside, busy = self.within(x, y), self.busy(x, y)
        gap, _ = self._pit(x, y)
        base = self.height(x, y)
        n = x.size
        kind, z = np.zeros(n, np.int32), np.zeros(n)
        color, root, deep = np.zeros((n, 4)), np.zeros(n), np.zeros(n)
        side, half = np.abs(v), 0.5 * p.road
        broad = fbm2(u / 1.9, v / 1.9, s + 111, 3)
        damp = np.clip(0.30 + 0.45 * smoothstep(1.6, 0.1, self.to_wall(x, y)) + 0.35 * smoothstep(2.6, 0.4, gap) + 0.5 * broad, 0.0, 1.0)
        patchy = 0.30 * fbm2(u / 0.45, v / 0.45, s + 119, 3)
        mossy = np.clip(1.45 * p.green * damp * (1.0 - busy) ** 1.3 + p.green * (0.36 + patchy) - 0.27 - 0.25 * busy, 0.0, 1.0)

        def lay(pick, surface, stone, joint, number, seed_part, uu=None, vv=None, made=None):
            """Cover the points ``pick`` with one kind of surface."""
            if not pick.any():
                return
            kind[pick] = number
            a, b, d = u[pick] if uu is None else uu, v[pick] if vv is None else vv, spacing[pick]
            if surface == "asphalt":
                z[pick], color[pick, :3], share, root[pick] = self._asphalt(a, b, d)
                color[pick, 3] = share
                return
            units, low, arris, dome, tilt, step = made if made is not None else self._units(surface, a, b, joint, seed_part)
            # Feet round the edges and clear the joints; moss fills them and grows over.
            trod = busy[pick]
            low = low * (0.55 + 0.75 * units.number(s, 24) * (0.4 + 0.6 * trod))
            face, share = masonry.relief(units, joint, low, arris * (0.7 + 0.6 * trod), d, dome, tilt, step, s + seed_part)
            # Split faces are full of hollows and ridges, which feet take down in time.
            broken = 0.0030 * fbm2(a / 0.055 + 9.0 * units.number(s, 27), b / 0.055, s + 117, 2) if stone in ("granite", "basalt", "slate") and p.unit < 0.25 else 0.0
            grain = smoothstep(0.02, 0.005, d) * (0.0011 * fbm2(a / 0.02, b / 0.02, s + 112, 3) + broken) * (1.0 - 0.6 * trod)
            z[pick] = face + grain * (1.0 - share)
            deep[pick] = low
            if stone in ("sandstone", "limestone"):        # underfoot these lose their warmth, and much of what sets them apart
                color[pick, :3] = 0.60 * masonry.colors(stone, units, s + seed_part, 0.65) + 0.24 * np.array([0.215, 0.205, 0.190])
            else:
                color[pick, :3] = (0.76 if stone == "granite" else 0.92) * masonry.colors(stone, units, s + seed_part) if stone != "soil" else 0.1
            # Repairs, traffic and drains leave parts of a square darker than others.
            color[pick, :3] *= (1.0 + 0.26 * fbm2(a / 6.5, b / 6.5, s + 120, 3) + 0.16 * fbm2(a / 27.0, b / 27.0, s + 121, 2))[:, None]
            if p.unit >= 0.25:                            # the broom misses a hand's breadth along the joints, and water stands there longest
                near = np.exp(-np.maximum(units.edge, 0.0) / 0.035) * (0.6 + 0.8 * np.clip(0.5 + fbm2(a / 0.22, b / 0.22, s + 122, 3), 0.0, 1.0))
                color[pick, :3] *= (1.0 - 0.42 * np.clip(p.stains, 0.0, 1.0) * near)[:, None]
            color[pick, 3] = share
            edge[pick] = units.edge
            own_unit[pick] = units.number(s, 25)
            root[pick] = np.clip(share * 2.0, 0.0, 1.0)

        edge, own_unit = np.full(n, 0.05), np.full(n, 0.5)
        walk = np.ones(n, bool)
        if p.road > 0.0:
            curb = 0.15
            on_road = side < half - (0.11 * p.gutter)
            in_gutter = (side < half) & ~on_road
            on_curb = (side >= half) & (side < half + curb)
            walk = side >= half + curb
            lay(on_road, p.road_surface, "granite", 0.012, 1, 1)
            if in_gutter.any():
                a, b = u[in_gutter], half - side[in_gutter]
                units = masonry.courses(a, b, self.gutters[0], 0.17, 0.012, s + 2000, 0.3, corner=0.014, turned=0.03, tag=(v[in_gutter] > 0).astype(np.int64))
                units = masonry.chipped(units, a, b, s + 2000, 0.03, 0.003)
                lay(in_gutter, "setts", "granite", 0.012, 2, 2, a, b, (units, 0.011, 0.012, 0.003, 0.03 * p.uneven, 0.003 * p.uneven))
                # The gutter is a shallow channel.
                z[in_gutter] -= 0.012 * np.sin(np.pi * np.clip(b / (0.11 * p.gutter), 0.0, 1.0))
            if on_curb.any():
                a, b = u[on_curb], side[on_curb] - half
                units = masonry.courses(a, b, np.array([-0.05, curb]), 1.0, 0.006, s + 3000, 0.25, corner=0.004, tag=(v[on_curb] > 0).astype(np.int64))
                units = masonry.chipped(units, a, b, s + 3000, 0.05, 0.003)
                lay(on_curb, "slabs", "granite", 0.006, 2, 3, a, b, (units, 0.008, 0.006, 0.0, 0.004 * p.uneven, 0.002 * p.uneven))
                # Its front edge is rounded by wheels.
                z[on_curb] -= 0.020 * (1.0 - np.sqrt(np.clip(1.0 - (1.0 - np.clip(b / 0.022, 0.0, 1.0)) ** 2, 0.0, 1.0)))
                # Its upright face is drawn between the last points of the gutter and the first of the curb: both have to be of its stone.
                foot = (side < half) & (half - side < 1.1 * spacing)
                if foot.any():
                    units = masonry.courses(u[foot], np.full(foot.sum(), 0.05), np.array([-0.05, curb]), 1.0, 0.006, s + 3000, 0.25, corner=0.004, tag=(v[foot] > 0).astype(np.int64))
                    color[foot] = np.column_stack([0.70 * masonry.colors("granite", units, s + 3), np.zeros(foot.sum())])
                    kind[foot] = 2
        lay(walk, p.surface, p.stone, p.joint / 1000.0, 0, 0)

        # Tree pits: a border of stones on edge, and earth inside.
        if self.trunks and p.pit > 0.0:
            border = (gap >= 0.0) & (gap < 0.10)
            soil = gap < 0.0
            if border.any():
                # Each stone lies along the side it is on.
                du, dv = np.full(border.sum(), 1e3), np.full(border.sum(), 1e3)
                for tx, ty, _ in self.trunks:
                    a, b = (c[0] for c in self.own(np.array([tx]), np.array([ty])))
                    nearer = np.hypot(u[border] - a, v[border] - b) < np.hypot(du, dv)
                    du, dv = np.where(nearer, u[border] - a, du), np.where(nearer, v[border] - b, dv)
                turn = np.where(np.abs(du) > np.abs(dv), dv + 20.0 * np.sign(du), du + 50.0 + 20.0 * np.sign(dv))
                units = masonry.courses(turn, gap[border], np.array([0.0, 0.10]), 0.22, 0.008, s + 4000, 0.2, corner=0.010)
                lay(border, "setts", "granite", 0.008, 2, 4, turn, gap[border], (units, 0.008, 0.010, 0.002, 0.02, 0.002))
            kind[soil] = 3
            clod = fbm2(u[soil] / 0.07, v[soil] / 0.07, s + 113, 4)
            z[soil] = 0.018 * clod + 0.02 * fbm2(u[soil] / 0.4, v[soil] / 0.4, s + 114, 2)
            color[soil] = np.column_stack([np.array([0.105, 0.074, 0.049]) * (1.0 + 0.5 * clod[:, None]), np.zeros(clod.size)])
            edge[soil], root[soil] = 0.05, 0.75
            mossy = np.where(soil, 0.6 * mossy, mossy)

        # Along the foot of a wall runs a crack where dust gathers, the best place of all for weeds.
        crack = smoothstep(0.05, 0.015, np.abs(self.to_wall(x, y)) + 0.02 * fbm2(x / 0.08, y / 0.08, s + 118, 2)) * (kind != 3)
        root = np.maximum(root, crack)
        # Moss stands in the joints first and creeps over the edges of the stones from there.
        ragged = 0.5 * fbm2(x / 0.045, y / 0.045, s + 115, 3) + 0.25 * noise2(x / 0.011, y / 0.011, s + 116)
        creep = mossy * (0.030 + 0.045 * mossy ** 2 * own_unit) * (1.0 + 1.6 * ragged) - 0.004 - np.maximum(edge, -0.02)
        on_joint = np.clip(creep / 0.010, 0.0, 1.0) * (mossy > 0.0)
        share = color[:, 3]
        green = np.where(kind == 3, smoothstep(0.35, 0.6, mossy + 0.5 * ragged), np.maximum(on_joint * smoothstep(0.0, 0.25, mossy), share * smoothstep(0.05, 0.3, mossy)))
        cushion = np.clip(creep / 0.022, 0.0, 1.0) ** 0.6 * (0.55 + 0.5 * np.clip(0.5 + ragged, 0.0, 1.0))
        z = np.where(kind == 3, z, z + green * (share * (deep * 0.75) + 0.0065 * cushion) * smoothstep(0.03, 0.01, spacing))

        level, pool = self._puddles(x, y)
        water = np.clip(pool / 0.004, 0.0, 1.0)
        soak = smoothstep(-0.006, 0.0005, pool + 0.003 * ragged)
        wet = np.clip(1.25 * p.wet - 0.35 + 0.4 * broad, 0.0, 1.0) * (p.wet > 0.3) + soak * (p.wet > 0.0)
        surface = base + z
        drowned = (pool > 0.0) & (level > surface)
        wet = np.where(drowned, 1.0 + np.clip((level - surface) / 0.02, 0.05, 1.0), np.clip(wet, 0.0, 1.0))
        surface = np.where(drowned, level, surface)
        dirt = np.clip(0.45 + 0.8 * broad + 0.35 * (1.0 - busy) + 0.3 * (kind == 1) - 0.35 + 0.8 * np.maximum(crack, smoothstep(0.35, 0.05, self.to_wall(x, y)) * 0.6), 0.0, 1.0) * p.stains
        weeds = np.clip(root * p.weeds * (1.15 - 1.3 * busy) * (0.45 + 1.1 * damp) + 0.35 * (gap < 0.0) * (0.3 + p.weeds), 0.0, 1.0) * (water <= 0.0)
        return Ground(np.where(inside > 0.0, surface, base - 0.25), color, np.clip(green, 0.0, 1.0), wet, busy, dirt, kind, weeds, inside)


def _walls(u, v, size: float, seed: int) -> np.ndarray:
    """Distance in meters to the nearest wall between cells around scattered points: the lines along which things crack."""
    a, b = u / size, v / size
    i0, j0 = np.floor(a), np.floor(b)
    places = [(i0 + i + hash2(i0 + i, j0 + j, seed, 1) - a, j0 + j + hash2(i0 + i, j0 + j, seed, 2) - b) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    far = np.stack([x * x + y * y for x, y in places])
    first = far.argmin(axis=0)
    fx, fy = (np.take_along_axis(np.stack([c[k] for c in places]), first[None], axis=0)[0] for k in (0, 1))
    least = far.min(axis=0)
    gap = np.full(a.shape, 9.0)
    for n, (x, y) in enumerate(places):
        apart = np.hypot(x - fx, y - fy)
        gap = np.where(first == n, gap, np.minimum(gap, (far[n] - least) / np.maximum(2.0 * apart, 1e-6)))
    return gap * size


def _spread(field: np.ndarray, cells: int) -> np.ndarray:
    """A field averaged over squares of ``2 cells + 1`` on a side, twice."""
    for axis in (0, 1, 0, 1):
        pad = [(cells + 1, cells) if k == axis else (0, 0) for k in (0, 1)]
        total = np.cumsum(np.pad(field, pad, mode="edge"), axis=axis)
        n = field.shape[axis]
        field = (np.take(total, np.arange(n) + 2 * cells + 1, axis=axis) - np.take(total, np.arange(n), axis=axis)) / (2 * cells + 1)
    return field


class Plane:
    """Level ground at height 0, for a pavement in a scene without land."""

    pools, water_level, layers = (), None, ()

    def height_at(self, x, y) -> np.ndarray:
        return np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)))

    def normal_at(self, x, y) -> np.ndarray:
        return np.broadcast_to([0.0, 0.0, 1.0], (*np.broadcast_shapes(np.shape(x), np.shape(y)), 3)).copy()

    def slope_at(self, x, y) -> np.ndarray:
        return self.height_at(x, y)

    def water_at(self, x, y) -> np.ndarray:
        return self.height_at(x, y) - np.inf

    def under_water(self, x, y) -> np.ndarray:
        return self.height_at(x, y) > 1.0


class Laid:
    """The ground's sampler with pavements laid on it: the same questions, answered on top of the paving."""

    def __init__(self, land, pavings: list):
        self._land, self._pavings = land, pavings

    def __getattr__(self, name):
        return getattr(self.__dict__["_land"], name)

    def height_at(self, x, y) -> np.ndarray:
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        out = np.array(self._land.height_at(x, y), np.float64)
        for paving in self._pavings:
            out = out + paving.level(x.ravel(), y.ravel()).reshape(x.shape)
        return out
