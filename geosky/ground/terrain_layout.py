"""Land that is laid out by hand: crests, a skyline, lakes with islands, flats and the edge somebody stands on.

The landforms of :mod:`geosky.ground.terrain` are found, not placed: a seed and a few numbers give a landscape, and nobody can ask for
"a wall of mountain on the left that falls to the water in the middle of the picture". With a layout the crests are given as lines. The
land falls from them to a foot at a given distance, spurs and side valleys grow out of them, and then the same rivers, creep and
landslides as in the other landforms cut it, so that it looks as if it had come about by itself.

    "terrain": {"preset": "mountains", "view_width": 70, "layout": {
        "crests": [{"line": [[-2500, 3000, 900], [-900, 4200, 700], [0, 5200, 300]]}],
        "lakes": [{"around": [[-300, 150], [500, 150], [700, 4000], [-200, 4000]]}]}}

Heights are kept as they are given: nothing is moved to put the stage at 0. Everything here is numpy and needs no Blender.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..paramset import P, ParamSet
from . import terrain_erosion as erosion
from .terrain_noise import fbm2, noise2
from .terrain_shape import MESH_REACH, Grid, match_parent, sample_axes, smoothstep

VERSION = 1          # raise it when the same layout gives other land, so that kept land is not reused
FINEST = 24.0        # the outline has no shapes smaller than twice this many meters, so it is worked out on a grid of that


@dataclass
class CrestParams(ParamSet):
    line: list | None = P(None, doc="Points [x, y, height] in meters along the top of a ridge, from one end to the other. A fourth number is the distance from there to the foot of the slope, and with a fifth the fourth is that on the left and the fifth that on the right of somebody who walks along the line.", group="place")
    seen: list | None = P(None, doc="The same line as the first camera sees it: points [across, down, distance], the first two as shares of the picture from its upper left corner, the third in meters along the ground; the distance to the foot may follow as in line. This is how a skyline is copied. The camera needs a location of three numbers and a look_at.", group="place")
    foot: float | list | None = P(None, doc="Distance in meters from the crest to the foot of its slopes where the points do not say: one number, or [left, right]. Left empty it is 2.2 times the height over the floor, a slope of 24 degrees on average.", group="shape")
    hollow: float = P(1.25, 0.5, 3.0, "Shape of the slope between crest and foot. 1 falls evenly; above it is steep at the top and runs out long at the foot, as high mountains do; below it is a dome.", "shape")
    spurs: float = P(0.28, 0.0, 1.0, "How far side ridges reach out from the crest and basins bite in between them. 0 is a plain wall, 0.15 a smooth wooded hill, 0.3 a mountain.", "shape")
    spur_length: float = P(900.0, 20.0, 10000.0, "Meters from one spur to the next along the crest.", "shape")
    notches: float = P(0.04, 0.0, 0.5, "How much the crest goes up and down in gentle saddles, as a share of its height.", "shape")
    points: float = P(0.0, 0.0, 400.0, "Height in meters of sharp points along the crest, with notches between them: 0 for a smooth hill, 30 to 60 for a rocky ridge, 110 and more for spires.", "shape")
    blend: float = P(50.0, 0.0, 500.0, "Meters of height over which this crest and its neighbors run into each other.", "shape")


@dataclass
class LayoutParams(ParamSet):
    crests: list = P([], doc="Ridges and mountains, each a dict of the keys that `geosky params crests` lists. Where two cover the same ground the higher one counts.", group="place")
    floor: float = P(-60.0, -3000.0, 3000.0, "Height in meters of the low ground between the crests.", "place")
    lakes: list = P([], doc="Lakes: {\"around\": [[x, y], ...], \"depth\": 30}, the corners of the shore in order. The shoreline runs through them, a little uneven. The ground inside sinks below water, and all other ground is kept above it.", group="water")
    water: float = P(0.0, -3000.0, 3000.0, "Height in meters of the water of all lakes. A lake, sea or pond under \"water\" of the spec that says no level of its own gets this one; without any the terrain draws plain water.", "water")
    islands: list = P([], doc="Islands: {\"at\": [x, y], \"wide\": 27, \"deep\": 17, \"high\": 2.6}, meters across the view, along it, and over the water. {\"seen\": [across, down]} puts one where that line of sight meets the water. \"spits\": [[bearing, length, width, height], ...] are low tongues of rock that run out from it.", group="water")
    flats: list = P([], doc="Low even ground, such as a delta or a terrace at the foot of a slope: {\"line\": [[x, y, height], ...], \"wide\": 300}.", group="place")
    shelves: list = P([], doc="Even ground that ends in an edge, with a steep slope below it: where somebody stands who looks out over a valley. {\"edge\": [[x, y, height], ...]} and if you like \"rise\" (0.08, slope away from the edge), \"drop\" (0.6, slope below it), \"round\" (26, meters over which one turns into the other) and \"bottom\" (height where the slope ends). The shelf lies on the side of the stage.", group="place")
    towers: list = P([], doc="Single towers of rock that weather has left standing: {\"at\": [x, y], \"top\": height, \"wide\": 80, \"steep\": 1.5} or \"seen\": [across, down, distance] of the top.", group="place")
    wander: float = P(1.0, 0.0, 3.0, "How far slopes wander from the straight lines they were given. The crests themselves stay where they are. 0 shows the ruler.", "shape")
    rough: float = P(1.0, 0.0, 3.0, "Smaller ridges and hollows that are on the slopes before water cuts into them. Less where a hill is smooth, 0.5 where beds of rock give a mountain its shapes.", "shape")
    scale: float | None = P(None, 0.005, 10.0, "Size of everything the land adds by itself, against mountains a thousand meters high and 1300 m from crest to foot. Left empty it follows the crests.", "shape")


CREST_KEYS = {"line", "seen"}
NEEDS = {"lakes": {"around"}, "flats": {"line"}, "shelves": {"edge"}}
KNOWN = {"lakes": {"around", "depth"}, "islands": {"at", "seen", "wide", "deep", "high", "spits"}, "flats": {"line", "wide"},
         "shelves": {"edge", "rise", "drop", "round", "bottom"}, "towers": {"at", "seen", "top", "wide", "steep"}}


def resolve(spec: dict) -> LayoutParams:
    """A layout from a spec. Wrong keys and points of a wrong length raise a ValueError that says which."""
    if not isinstance(spec, dict):
        raise ValueError(f"terrain.layout is a dict with crests, lakes and so on, not {spec!r}")
    p = LayoutParams.from_dict(spec)
    made = []
    for i, one in enumerate(p.crests):
        crest = CrestParams.from_dict({"line": one} if isinstance(one, (list, tuple)) else dict(one))
        points = crest.line if crest.line is not None else crest.seen
        if (crest.line is None) == (crest.seen is None) or len(points) < 2:
            raise ValueError(f"layout.crests.{i} needs line or seen, with two points or more")
        if any(len(q) not in (3, 4, 5) for q in points):
            raise ValueError(f"layout.crests.{i}: a point of line is [x, y, height], [x, y, height, foot] or [x, y, height, left, right], "
                             "and one of seen has [across, down, distance] in place of the first three")
        made.append(crest)
    for part, known in KNOWN.items():
        for i, one in enumerate(getattr(p, part)):
            if not isinstance(one, dict) or set(one) - known or NEEDS.get(part, set()) - set(one):
                raise ValueError(f"layout.{part}.{i} is {one!r}; it takes {', '.join(sorted(known))}")
            if part in ("islands", "towers") and ("at" in one) == ("seen" in one):
                raise ValueError(f"layout.{part}.{i} needs at or seen")
            if part == "towers" and "at" in one and "top" not in one:
                raise ValueError(f"layout.towers.{i} needs top, its height")
    if not (made or p.lakes or p.flats or p.shelves or p.towers):
        raise ValueError("terrain.layout has nothing in it: give it crests")
    return replace(p, crests=made)


def place(spec: dict, view) -> dict:
    """The layout with everything that was pointed at in the picture turned into places. ``view`` is a :class:`geosky.sight.View`."""
    p = resolve(spec)
    out = dict(spec)

    def point(across, down, far):
        d = view.ray(across, down)
        d = d / max(math.hypot(d[0], d[1]), 1e-6)          # the distance is along the ground, as on a map
        return [round(float(view.eye[k] + d[k] * far), 2) for k in range(3)]

    crests = []
    for one, crest in zip(spec.get("crests") or [], p.crests):
        if crest.seen is not None:
            one = {k: v for k, v in dict(one).items() if k != "seen"}
            one["line"] = [point(*q[:3]) + [float(v) for v in q[3:]] for q in crest.seen]
        crests.append(one)
    if crests:
        out["crests"] = crests
    for part in ("islands", "towers"):
        made = []
        for one in spec.get(part) or []:
            one = dict(one)
            if "seen" in one:
                seen = one.pop("seen")
                if part == "towers":
                    x, y, top = point(*seen)
                    one.update(at=[x, y], top=top)
                else:
                    d = view.ray(*seen[:2])
                    if d[2] > -1e-4:
                        raise ValueError(f"layout.islands: the line of sight through {seen} does not come down to the water")
                    far = (p.water - view.eye[2]) / d[2]
                    one["at"] = [round(float(view.eye[k] + far * d[k]), 2) for k in range(2)]
            made.append(one)
        if made:
            out[part] = made
    return out


def points_at_picture(spec: dict) -> bool:
    """Whether a layout has anything given as the camera sees it."""
    return any(isinstance(one, dict) and "seen" in one for part in ("crests", "islands", "towers") for one in spec.get(part) or [])


# ------------------------------------------------------------------------------------------------- the lay of the land


def _from_line(x, y, line):
    """For every point the distance to a line, the line's values at the nearest place, the side (1 on the left), and how far along that is."""
    best = np.full(x.shape, np.inf, np.float32)
    values = np.zeros((len(line[0]) - 2,) + x.shape, np.float32)
    side, along, done = np.zeros(x.shape, np.float32), np.zeros(x.shape, np.float32), 0.0
    for a, b in zip(line, line[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = max(math.hypot(dx, dy), 1e-3)
        t = np.clip(((x - a[0]) * dx + (y - a[1]) * dy) / (length * length), 0.0, 1.0)
        px, py = x - (a[0] + t * dx), y - (a[1] + t * dy)
        d = np.hypot(px, py)
        near = d < best
        best = np.where(near, d, best)
        side = np.where(near, np.sign(dx * py - dy * px), side)
        along = np.where(near, done + t * length, along)
        for k in range(len(values)):
            values[k] = np.where(near, a[2 + k] + t * (b[2 + k] - a[2 + k]), values[k])
        done += length
    return best, values, side, along


def soft_max(a, b, k):
    """The higher of two, with a fillet of ``k`` meters where they meet."""
    if k <= 0.0:
        return np.maximum(a, b)
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0.0, 1.0)
    return b + (a - b) * h + k * h * (1.0 - h)


def lines(p: LayoutParams) -> list[list]:
    """Every crest as points [x, y, height, left foot, right foot]."""
    out = []
    for crest in p.crests:
        foot = crest.foot
        pair = None if foot is None else (tuple(foot) if isinstance(foot, (list, tuple)) else (foot, foot))
        line = []
        for q in crest.line:
            usual = pair or (max(2.2 * (q[2] - p.floor), 10.0),) * 2
            left, right = (q[3], q[4]) if len(q) == 5 else (q[3], q[3]) if len(q) == 4 else usual
            line.append([float(v) for v in (q[0], q[1], q[2], left, right)])
        out.append(line)
    return out


def scale_of(p: LayoutParams) -> float:
    """Size of the land against a mountain range whose crests stand 1300 m from their feet."""
    if p.scale is not None:
        return p.scale
    feet = [0.5 * (q[3] + q[4]) for line in lines(p) for q in line]
    return float(np.clip(np.median(feet) / 1300.0, 0.01, 3.0)) if feet else 0.3


def outline(x, y, p: LayoutParams, seed: int, stage=(0.0, 0.0)) -> np.ndarray:
    """Height in meters before water and gravity have worked on the land."""
    s = scale_of(p)
    wander_x = 170.0 * fbm2(x / (1900.0 * s), y / (1900.0 * s), seed + 1, 3) + 46.0 * fbm2(x / (420.0 * s), y / (420.0 * s), seed + 2, 3)
    wander_y = 170.0 * fbm2(x / (1900.0 * s), y / (1900.0 * s), seed + 3, 3) + 46.0 * fbm2(x / (420.0 * s), y / (420.0 * s), seed + 4, 3)
    ground = p.water if p.lakes or p.islands else p.floor         # slopes are measured from the water, or from the floor of a dry valley
    z = np.full(x.shape, p.floor, np.float32) + 6.0 * s * fbm2(x / (600.0 * s), y / (600.0 * s), seed + 5, 3)
    for n, (crest, line) in enumerate(zip(p.crests, lines(p))):
        straight, (_, left, right), side, _ = _from_line(x, y, line)
        # the crest stays where it was put; its slopes wander the more the farther down they are
        loose = p.wander * s * (0.12 + 0.88 * smoothstep(0.0, 0.5, straight / np.maximum(np.where(side > 0, left, right), 1.0)))
        d, (top, left, right), side, along = _from_line(x + loose * wander_x, y + loose * wander_y, line)
        foot = np.where(side > 0, left, right)
        spur = crest.spurs * 2.2 * fbm2(along / crest.spur_length + 31.0 * n, 3.0 * side, seed + 20 + n, 3)
        away = d / np.maximum(foot * (1.0 + spur), 0.04 * foot + 1.0)
        top = ground + (top - ground) * (1.0 + crest.notches * 2.0 * fbm2(along / (420.0 * s), np.full_like(along, 7.7 * n), seed + 50 + n, 4, gain=0.6))
        if crest.points > 0.0:
            # sharp points with saddles between them, not waves: the noise is folded where it crosses zero
            def fold(size, k):
                return 1.0 - np.minimum(1.0, 3.2 * np.abs(fbm2(along / size, np.full_like(along, 3.1 * n + k), seed + 55 + n + k, 2, gain=0.5)))
            top = top + crest.points * (0.9 * fold(330.0 * s, 0) + 0.5 * fold(120.0 * s, 1) + 0.25 * fold(50.0 * s, 2) - 0.9)
        inside = ground + (top - ground) * np.power(np.clip(1.0 - away, 0.0, 1.0), crest.hollow)
        below = ground + (p.floor - ground) * (1.0 - np.exp(-2.2 * np.clip(away - 1.0, 0.0, None)))
        z = soft_max(z, np.where(away < 1.0, inside, below).astype(np.float32), crest.blend * min(s, 1.0))
    for flat in p.flats:
        d, (level,), _, _ = _from_line(x + 0.3 * s * wander_x, y + 0.3 * s * wander_y, flat["line"])
        half = 0.5 * float(flat.get("wide", 300.0))
        z = soft_max(z, (level - np.maximum(level - p.floor, 0.0) * smoothstep(0.8, 2.2, d / half)).astype(np.float32), 8.0 * min(s, 1.0))
    for shelf in p.shelves:
        z = soft_max(z, shelf_height(x, y, shelf, seed, stage, p.floor), 6.0)
    for tower in p.towers:
        wide, steep = float(tower.get("wide", 80.0)), float(tower.get("steep", 1.5))
        d = np.hypot(x - tower["at"][0], y - tower["at"][1]) / (0.5 * wide)
        d = d * (1.0 + 0.25 * noise2(x / (0.4 * wide), y / (0.4 * wide), seed + 58))
        z = np.maximum(z, tower["top"] - steep * 0.5 * wide * d - 5.0 * wide * np.clip(d - 1.4, 0.0, None))
    return z.astype(np.float32)


def beyond_edge(x, y, shelf, stage) -> tuple[np.ndarray, np.ndarray]:
    """Meters beyond the edge of a shelf, below 0 on the shelf itself, and the height of the edge there. The shelf is the side of the stage."""
    d, (level,), side, _ = _from_line(x, y, shelf["edge"])
    own = float(_from_line(np.array([float(stage[0])]), np.array([float(stage[1])]), shelf["edge"])[2][0]) or 1.0
    return np.where(side * own > 0, -d, d).astype(np.float32), level


def shelf_height(x, y, shelf, seed, stage, floor) -> np.ndarray:
    beyond, level = beyond_edge(x, y, shelf, stage)
    r = float(shelf.get("round", 26.0))
    over = 0.5 * (beyond + np.sqrt(beyond * beyond + r * r))             # 0 well inside, the distance well beyond, round in between
    inside = np.clip(-beyond, 0.0, None)
    swell = 0.17 * r * fbm2(x / (5.0 * r), y / (5.0 * r), seed + 15, 3)
    z = level + float(shelf.get("rise", 0.08)) * inside * (1.0 - 0.0004 * inside.clip(0, 800)) - float(shelf.get("drop", 0.6)) * over + swell
    return np.maximum(z, float(shelf.get("bottom", floor))).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------ water


def within(x, y, around) -> np.ndarray:
    """Meters inside a closed line, below 0 outside it."""
    ring = [[*q[:2], 0.0] for q in around] + [[*around[0][:2], 0.0]]
    inside = np.zeros(x.shape, bool)
    for a, b in zip(ring, ring[1:]):
        crosses = (a[1] > y) != (b[1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            inside ^= crosses & (x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    d = _from_line(x, y, ring)[0]
    return np.where(inside, d, -d).astype(np.float32)


def flood(z, x, y, p: LayoutParams, seed: int) -> np.ndarray:
    """Sink the ground of the lakes below their water and keep all other ground above it."""
    if not p.lakes:
        return z
    bed, shore = np.full(x.shape, np.inf, np.float32), np.full(x.shape, -np.inf, np.float32)
    for n, lake in enumerate(p.lakes):
        q = np.array([c[:2] for c in lake["around"]], float)
        size = float(np.hypot(*(q.max(0) - q.min(0))))
        uneven = min(0.012 * size, 30.0)
        inside = within(x, y, lake["around"]) + uneven * 2.0 * fbm2(x / (5.0 * uneven), y / (5.0 * uneven), seed + 210 + n, 5, gain=0.55)
        depth = float(lake.get("depth", 30.0))
        bed = np.where(inside > 0.0, np.minimum(bed, p.water - depth * (1.0 - np.exp(-np.maximum(inside, 0.0) / (4.0 * depth)))), bed)
        shore = np.maximum(shore, inside)
    dry = p.water + 3.0 * (1.0 - np.exp(np.minimum(shore, 0.0) / 40.0))           # a low beach that rises away from the water
    return np.where(shore > 0.0, np.minimum(z, bed), np.maximum(z, dry)).astype(np.float32)


def raise_island(z, x, y, island: dict, water: float, seed: int) -> np.ndarray:
    """A hump of rock and soil that stands out of the water, with an uneven outline."""
    wide, deep, high = float(island.get("wide", 30.0)), float(island.get("deep", island.get("wide", 30.0))), float(island.get("high", 3.0))
    s = wide / 27.0
    ix, iy = island["at"][:2]
    far = 4.0 * max(wide, deep) + max([float(q[1]) for q in island.get("spits", [])] + [0.0])
    near = (np.abs(x - ix) < far) & (np.abs(y - iy) < far)
    if not near.any():
        return z
    z = z.copy()
    u, v = x[near] - ix, y[near] - iy
    r = np.hypot(u / (0.5 * wide), v / (0.5 * deep)) + 0.30 * noise2(u / (7.0 * s), v / (7.0 * s), seed + 80) + 0.10 * noise2(u / (2.2 * s), v / (2.2 * s), seed + 81)
    hump = high * (1.0 - smoothstep(0.15, 1.05, r)) ** 0.7 - 2.2 * high * np.clip(r - 0.9, 0.0, None) ** 1.5      # and on down to the bed of the lake
    hump = hump + high * (0.17 * noise2(u / (3.1 * s), v / (3.1 * s), seed + 82) + 0.085 * noise2(u / (1.1 * s), v / (1.1 * s), seed + 83)) * (1.0 - smoothstep(0.9, 1.3, r))
    for bearing, length, width, top in island.get("spits", []):
        sx, sy = math.sin(math.radians(bearing)), math.cos(math.radians(bearing))
        a, c = u * sx + v * sy, -u * sy + v * sx
        spit = top - 1.6 * (np.abs(c) / width) ** 2 - 2.5 * np.clip(a / length - 1.0, 0.0, None) * length / 8.0 - 0.5 * np.clip(a / length, 0.0, 1.0) \
            + 0.2 * top * noise2(u / (1.9 * s), v / (1.9 * s), seed + 84)
        hump = np.maximum(hump, np.where(a > 0, spit, -np.inf))
    z[near] = np.maximum(z[near], water + hump)
    return z


# --------------------------------------------------------------------------------------------- what water and gravity do


def frames(p) -> list[tuple]:
    """Corner, width and points of each grid, widest first. ``p`` are the parameters of the terrain. A view has its grids in front of the camera."""
    turn = math.radians(p.view_direction)
    ahead = (math.sin(turn), math.cos(turn)) if p.view_width > 0.0 else (0.0, 0.0)
    out = []
    for width, share in ((2.1 * MESH_REACH, 0.0), (5.5 * p.size, 0.34), (2.2 * p.size, 0.40), (p.size, 0.42)):
        if out and (width > 0.6 * out[-1][2] or (width > 1.01 * p.size and 2.2 * width > 1.4 * out[-1][2] and width > 2.5 * p.size)):
            continue
        middle = (p.stage_x + share * width * ahead[0], p.stage_y + share * width * ahead[1])
        out.append((middle[0] - 0.5 * width, middle[1] - 0.5 * width, width, min(max(p.resolution, 385), 1025) if not out else p.resolution))
    return out


def _outline_on(grid: Grid, p: LayoutParams, seed: int, stage) -> np.ndarray:
    """The outline on a grid. It has no small shapes, so it is worked out on a coarser one and read in between."""
    skip = max(1, int(FINEST * min(scale_of(p), 1.0) / grid.cell))
    n = (grid.z.shape[0] - 1 + skip - 1) // skip + 1
    coarse = Grid(grid.x0, grid.y0, grid.cell * skip, np.zeros((n, n), np.float32))
    coarse.z = outline(*coarse.mesh_axes(), p, seed, stage)
    return coarse.z if skip == 1 else sample_axes(coarse, *grid.axes()).astype(np.float32)


def grids(p, layout: LayoutParams, seed: int, beds=None) -> list[Grid]:
    """Nested grids of the finished land, widest first, from the outline by the tool's own erosion. ``p`` are the parameters of the terrain.

    ``beds`` (:class:`geosky.ground.geology.Beds`) are cut into the steep ground once the rivers have done their work."""
    from . import geology

    s, stage = scale_of(layout), (p.stage_x, p.stage_y)
    sea = layout.water if layout.lakes or layout.islands else None
    low = layout.water if sea is not None else layout.floor
    out: list[Grid] = []
    quiet = []
    for n, (x0, y0, width, count) in enumerate(frames(p)):
        grid = Grid(float(x0), float(y0), width / (count - 1), np.zeros((count, count), np.float32))
        x, y = grid.mesh_axes()
        want = flood(_outline_on(grid, layout, seed, stage), x, y, layout, seed)
        calm = np.zeros_like(want)                           # a shelf was laid by ice and the scythe, not cut by streams
        for shelf in layout.shelves:
            calm = np.maximum(calm, smoothstep(14.0, 2.0, want - shelf_height(x, y, shelf, seed, stage, layout.floor)))
        high = np.clip((want - low) / (500.0 * s), 0.0, 1.0) * (1.0 - calm)
        bumps, wave, k = np.zeros_like(want), 900.0 * s, 0
        while wave > 2.5 * grid.cell and layout.rough > 0.0:
            bumps += high * layout.rough * 0.085 * wave ** 0.92 * (0.55 - 2.2 * np.abs(noise2(x / wave + 3.3 * k, y / wave, seed + 90 + k)))
            wave *= 0.5
            k += 1
        z = (want + bumps).astype(np.float32)
        rng = np.random.default_rng([seed & 0xFFFFFFFF, 40 + n])
        if p.erosion > 0.0:
            strength = 9.0 * (p.erosion / 0.8) / (420.0 * s) ** 0.9
            creep, tangent = 4.0 * math.sqrt(s) * (max(p.softness, 0.01) / 0.05) ** 0.6, np.tan(np.radians(p.talus_angle))
            spread = 260.0 * s / grid.cell
            for _ in range(2):
                # water cuts what is there; what it takes on the whole is given back, so that the crests stay where they were put
                cut = erosion.incise(z, grid.cell, np.zeros_like(z), 7, strength, creep, tangent, rng, sea=None if sea is None else sea - 0.5)
                lost = erosion.blur(z - cut, spread) if spread > 0.5 else 0.0
                cut = np.where(want > low, cut + 0.9 * lost * smoothstep(0.0, 80.0 * s, want - low), cut)
                z = (cut + (z - cut) * calm).astype(np.float32)
        grid.z = z
        if beds is not None:
            geology.cut(beds, grid, calm, rng, sea=None if sea is None else sea - 0.5)
        grid.z = flood(grid.z, x, y, layout, seed)
        if out:
            match_parent(grid, out[-1])
        out.append(grid)
        quiet.append(calm)
    for island in layout.islands:
        for grid in out:
            grid.z = raise_island(grid.z, *grid.mesh_axes(), island, layout.water, seed)
    for grid, calm in zip(out, quiet):
        # where rock may break into crags: not on the bed of a lake, where it would grow out of the water, and not on a shelf
        if beds is not None:
            geology.steepness(grid)
        grid.layers["bare"] = ((1.0 - calm) * (1.0 if sea is None else smoothstep(1.0, 9.0, grid.z - sea))).astype(np.float32)
    return out
