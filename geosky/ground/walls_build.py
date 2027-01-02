"""Draws the walls that :mod:`geosky.ground.walls` lays out, as finely as the first camera sees them."""

from __future__ import annotations

import time as clock

import numpy as np

from . import masonry_look as look
from . import sheet as sheets
from . import walls

BURIED = 0.35                  # meters of wall below the ground
MOST = 3_000_000               # points of one wall


def _axis(start: float, end: float, away, finest: float) -> np.ndarray:
    """Places from ``start`` to ``end``, as far apart as ``away(place)`` allows at each."""
    out = [start]
    while out[-1] < end - 1e-6:
        out.append(out[-1] + max(away(out[-1]), finest))
    if len(out) > 2 and end - out[-2] < 0.5 * (out[-2] - out[-3]):
        out.pop(-2)
    out[-1] = end
    return np.array(out)


class _Mesh:
    """Points, faces and layers gathered from several grids."""

    def __init__(self):
        self.points, self.layers, self.quads, self.slots, self.count = [], [], [], [], 0

    def grid(self, points: np.ndarray, face, slot: int, closed: bool = False, keep=None) -> None:
        """Add a grid of ``points`` (columns, rows, 3): columns run to the right and rows up as its outside is looked at."""
        n, m = points.shape[:2]
        i, j = np.meshgrid(np.arange(n if closed else n - 1), np.arange(m - 1), indexing="ij")
        a, b = i * m + j, ((i + 1) % n) * m + j
        quads = np.stack([a, b, b + 1, a + 1], axis=-1)
        quads = quads[keep] if keep is not None else quads.reshape(-1, 4)
        self.points.append(points.reshape(-1, 3))
        self.layers.append({look.UNIT: face.color, look.GREEN: face.green, look.WET: face.wet, look.DIRT: face.dirt, look.GROWN: face.grown, look.SALT: face.salt, look.LICHEN: face.lichen,
                            look.WORN: np.zeros(n * m)})
        self.quads.append(quads + self.count)
        self.slots.append(np.full(len(quads), slot, np.int32))
        self.count += n * m

    def done(self, name: str, materials: list):
        points, quads = np.concatenate(self.points), np.concatenate(self.quads)
        layers = {k: np.concatenate([layer[k] for layer in self.layers]) for k in self.layers[0]}
        mesh = sheets.to_mesh(name, points, np.full(len(quads), 4, np.int32), quads.ravel(), layers)
        for material in materials:
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", np.concatenate(self.slots))
        return mesh


def _spacing(axis: np.ndarray) -> np.ndarray:
    gap = np.diff(axis)
    return np.maximum(np.append(gap, gap[-1]), np.insert(gap, 0, gap[0]))


def build(wall, held, number: int, eye, collection) -> tuple:
    """Draw a wall. ``held`` is the same wall as climbers know it, which says where it stands. Returns its object and a report."""
    import bpy

    start = clock.perf_counter()
    p = wall.params
    width, thick, high = wall.width, float(p.thickness), wall.height
    right, out, origin = held.right, held.out, held.origin
    at = np.array([eye.x, eye.y, eye.z]) - origin
    own = np.array([at @ right, at @ out, at[2]])                            # the camera in the wall's own frame
    pixel = np.radians(eye.pixel) * 2.0 / p.fineness
    corners = np.array([0.0, width, width + thick, 2.0 * width + thick, 2.0 * (width + thick)])
    half = 0.5 * width
    #: each side: where its line starts, which way it runs and which way it looks, in the wall's frame
    sides = [((-half, 0.0), (1.0, 0.0), (0.0, 1.0)), ((half, 0.0), (0.0, -1.0), (1.0, 0.0)), ((half, -thick), (-1.0, 0.0), (0.0, -1.0)), ((-half, -thick), (0.0, 1.0), (-1.0, 0.0))]

    def cell(side: int, along: float, up: float | None = None) -> float:
        (x, y), (dx, dy), (nx, ny) = sides[side]
        px, py = x + along * dx, y + along * dy
        level = np.clip(own[2], 0.0, high) if up is None else up
        away = float(np.sqrt((own[0] - px) ** 2 + (own[1] - py) ** 2 + (own[2] - level) ** 2))
        seen = (own[0] - x) * nx + (own[1] - y) * ny > 0.0
        return max(away, 0.15) * pixel * (1.0 if seen else 8.0)

    near = np.clip(own[0], -half, half)
    gap = max(float(np.hypot(own[0] - near, max(own[1], -thick - own[1], 0.0))), 0.15)
    finest = 0.0012
    for _ in range(6):
        columns = [corners[k] + _axis(0.0, corners[k + 1] - corners[k], lambda a, k=k: cell(k, a), finest)[:-1] for k in range(4)]
        rows = _axis(-BURIED, high, lambda h: pixel * np.hypot(gap, own[2] - max(h, 0.0)), finest)
        if sum(map(len, columns)) * len(rows) < MOST:
            break
        pixel *= 1.3
    s = np.concatenate(columns)
    side = np.concatenate([np.full(len(c), k) for k, c in enumerate(columns)])
    line = np.array([sides[k][0] for k in side]) + (s - corners[side])[:, None] * np.array([sides[k][1] for k in side])
    way = np.array([sides[k][2] for k in side])
    turn = np.concatenate([[True], np.diff(side) != 0])
    way[turn] += np.array([sides[(k - 1) % 4][2] for k in side[turn]])        # a corner moves out along both of its faces
    gs, gh = np.meshgrid(s, rows, indexing="ij")
    spacing = np.maximum(_spacing(np.append(s, corners[4]))[:-1, None], _spacing(rows)[None, :])
    face = wall.at(gs.ravel(), gh.ravel(), spacing.ravel())
    off = face.out.reshape(gs.shape)
    own_points = np.stack([line[:, 0, None] + way[:, 0, None] * off, line[:, 1, None] + way[:, 1, None] * off, gh], axis=-1)
    frame = np.stack([right, out, np.array([0.0, 0.0, 1.0])])
    mesh = _Mesh()
    whole = np.ones((len(s), len(rows) - 1), bool)
    if held.window is not None:
        left_, right_, sill, top = held.window
        mid = 0.5 * (own_points[:, :-1] + np.roll(own_points, -1, axis=0)[:, 1:])
        faced = np.isin(side, (0, 2))[:, None]
        whole &= ~(faced & (mid[..., 0] > left_) & (mid[..., 0] < right_) & (mid[..., 2] > sill) & (mid[..., 2] < top))
    mesh.grid(own_points @ frame + origin, face, 0, closed=True, keep=whole)
    if held.window is not None:
        _reveals(mesh, wall, held, frame, origin, pixel * gap)
    _coping(mesh, wall, own, frame, origin, pixel)
    kind = p.stone
    lime = (0.030, 0.026, 0.020) if p.face == "dry_stone" else walls.MORTARS[p.mortar]
    materials = [look.masonry_material(f"wall_{number}_{kind}", kind, lime, filled=True), look.masonry_material(f"wall_{number}_coping", wall.cap_kind(), walls.MORTARS[p.mortar], filled=True)]
    obj = bpy.data.objects.new(f"wall_{number}", mesh.done(f"wall_{number}", materials))
    collection.objects.link(obj)
    report = {"face": p.face, "stone": p.stone, "size_m": [width, high], "position": [round(float(v), 2) for v in origin], "bearing": p.bearing, "points": mesh.count,
              "finest_cell_mm": round(1000.0 * float(min(np.diff(s).min(), np.diff(rows).min())), 1), "notes": list(getattr(p, "notes", [])), "seconds": round(clock.perf_counter() - start, 2)}
    return obj, report


def _reveals(mesh: _Mesh, wall, held, frame, origin, cell: float) -> None:
    """The four sides of an opening, through the thickness of the wall."""
    left, right, sill, top = held.window
    thick, width = wall.params.thickness, wall.width
    step = max(min(cell, 0.03), 0.002)
    for a, b, inward in (((left, sill), (left, top), (1.0, 0.0)), ((right, top), (right, sill), (-1.0, 0.0)), ((right, sill), (left, sill), (0.0, 1.0)), ((left, top), (right, top), (0.0, -1.0))):
        a, b = np.array(a), np.array(b)
        long = float(np.linalg.norm(b - a))
        along, deep = np.linspace(0.0, 1.0, max(int(long / step), 2) + 1), np.linspace(0.0, 1.0, max(int(thick / step), 2) + 1)
        ga, gd = np.meshgrid(along, deep, indexing="ij")
        x, z = a[0] + ga * (b - a)[0], a[1] + ga * (b - a)[1]
        upright = inward[0] != 0.0
        face = wall.at((x + 0.5 * width + gd * thick * (1.0 if upright else 0.0)).ravel(), (z + (0.0 if upright else 1.0) * gd * thick).ravel(), np.full(x.size, step))
        off = face.out.reshape(x.shape)
        points = np.stack([x + inward[0] * off, 0.004 - gd * (thick + 0.008), z + inward[1] * off], axis=-1)
        mesh.grid(points @ frame + origin, face, 0)


def _coping(mesh: _Mesh, wall, own, frame, origin, pixel: float) -> None:
    """The top of the wall: a slab that stands out a little on both sides, or the bare top."""
    p = wall.params
    half, high, thick = 0.5 * wall.width, wall.height, float(p.thickness)
    bare = p.coping == "none"
    over, tall = (0.0, 0.0) if bare else (0.018, 0.11) if p.coping == "brick" else (0.045, 0.075)
    gap = max(float(np.sqrt(max(abs(own[0]) - half, 0.0) ** 2 + max(own[1], -thick - own[1], 0.0) ** 2 + (own[2] - high) ** 2)), 0.15)
    step = max(pixel * gap, 0.0015)
    b0, b1 = -thick - over, over                            # back and front edge
    if bare:
        section = np.array([(b1 + 0.003, high - 0.012), (b1, high - 0.002), (b1 - 0.02, high + 0.004), (b0 + 0.02, high + 0.004), (b0, high - 0.002), (b0 - 0.003, high - 0.012)])
    else:
        r = 0.010
        peak = high + tall + (0.0 if p.coping == "brick" else 0.018)
        section = np.array([(b1 - over - 0.01, high - 0.004), (b1 - 0.004, high - 0.002), (b1, high + 0.004), (b1, high + tall - r), (b1 - 0.3 * r, high + tall - 0.3 * r), (b1 - r, high + tall),
                            (0.5 * (b0 + b1), peak), (b0 + r, high + tall), (b0 + 0.3 * r, high + tall - 0.3 * r), (b0, high + tall - r), (b0, high + 0.004), (b0 + 0.004, high - 0.002), (b0 + over + 0.01, high - 0.004)])
    length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(section, axis=0), axis=1))])
    places = np.unique(np.concatenate([np.linspace(0.0, length[-1], max(int(length[-1] / step), 24)), length]))
    places = places[np.concatenate([[True], np.diff(places) > 1e-6])]
    y, z = np.interp(places, length, section[:, 0]), np.interp(places, length, section[:, 1])
    ty, tz = np.gradient(y, places), np.gradient(z, places)
    size = np.maximum(np.hypot(ty, tz), 1e-9)
    ny, nz = tz / size, -ty / size
    end = half + over
    s = _axis(-end, end, lambda a: pixel * float(np.sqrt((own[0] - a) ** 2 + max(own[1], -thick - own[1], 0.0) ** 2 + (own[2] - high) ** 2 + 0.02)), 0.0015)
    gs, gk = np.meshgrid(s, np.arange(len(places)), indexing="ij")
    spacing = np.maximum(_spacing(s)[:, None], _spacing(places)[None, :])
    across = (2.0 * (y - b0) / (b1 - b0) - 1.0)[gk] + 0.0
    # Down the edges of the slab the pattern runs on, instead of standing still.
    drop = np.maximum(high + tall - z, 0.0)[gk] / (0.5 * thick)
    face = wall.cap((gs + half).ravel(), (across + np.sign(across) * drop).ravel(), spacing.ravel())
    lump = np.zeros(gs.shape)
    if p.face == "dry_stone" and bare:
        from .terrain_noise import noise2
        lump = 0.030 * np.clip(noise2(gs / 0.16, gk * 0.0, wall.seed + 95), -0.3, 1.0) * np.clip(z[gk] - high + 0.012, 0.0, 0.016) / 0.016
    off = face.out.reshape(gs.shape) * np.minimum(1.0, np.minimum(gk, len(places) - 1 - gk) / 2.0)
    points = np.stack([gs, y[gk] + ny[gk] * off, z[gk] + nz[gk] * off + lump], axis=-1)
    # Columns have to run to the right as the outside is looked at: the section goes from the front over the top to the back.
    mesh.grid(points @ frame + origin, face, 1)
    for k in (0, -1):
        # The ends, closed with a fan round the middle of the section.
        ring = points[k]
        middle = ring.mean(axis=0)
        fan = np.stack([np.repeat(middle[None], len(ring), axis=0), ring] if k == 0 else [ring, np.repeat(middle[None], len(ring), axis=0)], axis=0)
        pick = np.arange(len(ring)) + (0 if k == 0 else (len(s) - 1) * len(places))
        part = type(face)(*(np.concatenate([v[pick], v[pick]]) for v in (face.out, face.color, face.green, face.wet, face.dirt, face.grown, face.salt)))
        mesh.grid(fan @ frame + origin, part, 1)
