"""Where the sun gets into a wood: a reckoning in half a minute, without Blender. Pure numpy.

Whether a forest shows shafts of light is decided by where its trees stand, and a render is a slow way to find out. Here the
leaves and trunks of all trees are counted into a grid of cells, and the sun is followed down through it layer by layer.
:func:`look` draws two pictures of the result. One is the view of the first camera with nothing in it but the air that the
sun reaches, the trunks and crowns in front of it, and the open sky. The other is the ground from above, white where the sun gets down.

It reckons with level ground and leaves out everything but trees: obstacles, hills and clouds. It looks 170 m far, so the blue
that shows low between far trunks is what it has not looked at.
"""

from __future__ import annotations

import math

import numpy as np

from . import far

#: width of a cell in meters
CELL = 0.75
#: half the width of the ground that is reckoned with, in meters, and how far its middle lies ahead of the camera
HALF, AHEAD = 165.0, 75.0
#: trunks and limbs from this radius on stop all light
SOLID = 0.10
#: how strongly mist throws light forward
FORWARD = 0.78


class Grid:
    """Cells of a piece of wood: what share of light a meter of leaves takes in each, and where trunks are."""

    def __init__(self, center, half: float, height: float, cell: float = CELL):
        self.cell = cell
        self.low = np.array([center[0] - half, center[1] - half, 0.0])
        self.shape = (int(2 * half / cell), int(2 * half / cell), int(height / cell) + 2)
        self.leaves = np.zeros(self.shape, np.float32)
        self.solid = np.zeros(self.shape, bool)
        self.lit = None

    def _cells(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at = np.floor((points - self.low) / self.cell).astype(np.int64)
        ok = ((at >= 0) & (at < self.shape)).all(axis=1)
        return ok, np.ravel_multi_index(at[ok].T, self.shape)

    def add(self, shape: "Shape", x: float, y: float, turn: float = 0.0, size: float = 1.0) -> None:
        """One tree with its foot at ``x``, ``y``."""
        c, s = math.cos(turn) * size, math.sin(turn) * size
        frame = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, size]])              # for rows
        foot = np.array([x, y, 0.0])
        ok, cells = self._cells(shape.leaves @ frame + foot)
        # leaves that lie every way show half their area
        np.add.at(self.leaves.reshape(-1), cells, (0.5 * size * size / self.cell ** 3 * shape.area[ok]).astype(np.float32))
        self.solid.reshape(-1)[self._cells(shape.wood @ frame + foot)[1]] = True

    def shine(self, sun: np.ndarray) -> np.ndarray:
        """The share of the sun that reaches every cell. ``sun`` points to it."""
        down = self.cell / sun[2]
        step = np.array(sun[:2]) * down / self.cell                                  # cells to the side for each layer
        left, done = np.ones(self.shape[:2], np.float32), np.zeros(2, int)
        self.lit = np.zeros(self.shape, np.float32)
        for n, k in enumerate(range(self.shape[2] - 1, -1, -1)):
            now = np.round(step * (n + 1)).astype(int)                               # whole cells, so that the edge of a shaft stays sharp
            self.lit[:, :, k] = _moved(left, *(now - done))
            done = now
            left = self.lit[:, :, k] * np.exp(-self.leaves[:, :, k] * down) * ~self.solid[:, :, k]
        return self.lit


def _moved(a: np.ndarray, i: int, j: int) -> np.ndarray:
    """``a[x + i, y + j]`` for every cell x, y, and open light where that lies outside."""
    out, (nx, ny) = np.ones_like(a), a.shape
    if abs(i) < nx and abs(j) < ny:
        out[max(-i, 0):nx - max(i, 0), max(-j, 0):ny - max(j, 0)] = a[max(i, 0):nx + min(i, 0), max(j, 0):ny + min(j, 0)]
    return out


class Shape:
    """The leaves of a tree as places with an area, gathered cell by cell, and points that fill its trunk and limbs."""

    def __init__(self, sk, res: dict, season="summer", seed: int = 0, cell: float = CELL):
        mesh = far.foliage(sk, res, season, seed)
        if mesh is None or not len(mesh.verts):
            self.leaves, self.area = np.zeros((0, 3)), np.zeros(0)
        else:
            q = mesh.verts.reshape(-1, 4, 3).astype(float) - sk.origin
            area = 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)
            middle = q.mean(axis=1)
            _, which = np.unique(np.floor(middle / (0.5 * cell)).astype(np.int64), axis=0, return_inverse=True)
            which = which.ravel()
            self.area = np.bincount(which, area)
            self.leaves = np.column_stack([np.bincount(which, area * middle[:, n]) for n in range(3)]) / np.maximum(self.area, 1e-12)[:, None]
        thick = np.nonzero((sk.radius > SOLID) & (sk.parent >= 0))[0]
        a, b = sk.pos[sk.parent[thick]] - sk.origin, sk.pos[thick] - sk.origin
        rows = [a + t * (b - a) for t in (0.0, 0.34, 0.67)]
        r = sk.radius[thick][:, None] * 0.75
        around = [0.0] + [2.0 * math.pi * k / 6 for k in range(6)]
        self.wood = np.concatenate([p + (r if n else 0.0) * np.array([math.cos(w), math.sin(w), 0.0]) for p in rows for n, w in enumerate(around)]) if len(thick) else np.zeros((0, 3))
        self.height = float(sk.pos[:, 2].max() - sk.origin[2])


def toward_sun(elevation: float, azimuth: float) -> np.ndarray:
    el, az = math.radians(elevation), math.radians(azimuth)
    return np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])


def view(grid: Grid, eye, target, lens: float, size: tuple, sun: np.ndarray, top: float = 30.0, reach: float = 170.0, mist: float = 0.007) -> dict:
    """What a camera sees of the light: for every pixel the ``glow`` of the air, ``open`` sky, and ``trunk`` where one is in front. ``top`` is where the mist ends."""
    ahead = np.asarray(target, float) - eye
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0.0, 0.0, 1.0] if abs(ahead[2]) < 0.999 else [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    w, h = size
    long = max(w, h)
    u, v = np.meshgrid((np.arange(w) + 0.5 - w / 2) / long * 36.0 / lens, (h / 2 - np.arange(h) - 0.5) / long * 36.0 / lens)
    rays = (ahead + u[..., None] * right + v[..., None] * up).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    phase = (1.0 - FORWARD ** 2) / (1.0 + FORWARD ** 2 - 2.0 * FORWARD * rays @ sun) ** 1.5
    glow, left, trunk = np.zeros(len(rays)), np.ones(len(rays)), np.zeros(len(rays), bool)
    start = np.random.default_rng(1).random(len(rays)) * grid.cell
    lit, shares = grid.lit.reshape(-1), []
    leaves, solid = grid.leaves.reshape(-1), grid.solid.reshape(-1)
    for d in np.arange(1.0, reach, grid.cell):
        p = eye + rays * (d + start)[:, None]
        left[p[:, 2] <= 0.0] = 0.0
        go = np.nonzero(left > 0.01)[0]
        if not len(go):
            break
        ok, cells = grid._cells(p[go])
        go = go[ok]
        hit = solid[cells]
        trunk[go[hit]] |= left[go[hit]] > 0.5
        left[go] *= np.where(hit, 0.0, np.exp(-leaves[cells] * grid.cell))
        wet = p[go, 2] < top
        glow[go[wet]] += left[go[wet]] * mist * grid.cell * lit[cells[wet]] * math.exp(-mist * d)
        if d < 100.0 and wet.any():
            shares.append(float(lit[cells[wet]].mean()))
    return {"glow": (glow * phase).reshape(h, w), "open": left.reshape(h, w), "trunk": trunk.reshape(h, w), "lit_air": float(np.mean(shares)) if shares else 0.0}


def grow(spec: dict) -> tuple[list, list, object]:
    """Grow what stands in a normalized spec, or read it from the spec's ``keep_trees``: shapes, and a row for each tree (shape, x, y, turn, size); also the planned wood."""
    from . import tree, wood as woods

    season = spec["season"] if isinstance(spec["season"], str) else ("winter", "spring", "summer", "autumn")[int(((spec["season"] + 0.12) % 1.0) * 4)]
    shapes, rows, planned = [], [], None
    if spec["trees"]:
        for entry, (t, res) in zip(spec["trees"], tree.grow_group([{**e, "season": season} for e in spec["trees"]], keep=spec["keep_trees"])):
            rows.append((len(shapes), *entry["position"][:2], 0.0, 1.0))
            copies = entry.get("copies")
            rows += [(len(shapes), c[0], c[1], 2.4 * n, 1.0) for n, c in enumerate(copies if isinstance(copies, list) else [])]
            shapes.append(Shape(t.skeleton(), res, season, int(entry["seed"])))
    if spec["wood"] is not None:
        eyes = [c["location"][:2] for c in spec["cameras"] if "location" in c]
        planned = woods.plan(spec["wood"], spec["seed"] + 41, eyes, float(spec["sky"].get("sun_azimuth", 135.0)))
        first, at = len(shapes), planned.places
        for entry, (t, res) in zip(planned.models, woods.grow(planned, season, spec["keep_trees"])):
            shapes.append(Shape(t.skeleton(), res, season, int(entry["seed"])))
        rows += [(first + int(m), x, y, turn, size) for m, x, y, turn, size in zip(at.model, at.x, at.y, at.turn, at.size)]
    return shapes, rows, planned


def look(spec: dict, width: int = 720) -> tuple[np.ndarray, dict]:
    """The picture for a normalized spec, the view above the ground from above, and the numbers."""
    camera = spec["cameras"][0]
    eye = np.array([*camera.get("location", (0.0, 0.0))[:2], 0.0], float)
    eye[2] = camera["location"][2] if len(camera.get("location", ())) > 2 else float(camera.get("eye_height", 1.6))
    sky = spec["sky"]
    sun = toward_sun(max(float(sky.get("sun_elevation", 38.0)), 3.0), float(sky.get("sun_azimuth", 135.0)))
    target = camera.get("look_at")
    target = eye + [0.0, 30.0, 5.0] if target is None or isinstance(target, str) else np.array([*target[:2], target[2] if len(target) > 2 else 1.5], float)
    shapes, rows, planned = grow(spec)
    if not rows:
        raise ValueError("there are no trees to reckon with: the spec has neither \"trees\" nor \"wood\"")
    flat = target[:2] - eye[:2]
    far_off = np.linalg.norm(target - eye)
    center = eye[:2] + AHEAD * flat / max(far_off, 1e-9)
    grid = Grid(center, HALF, max(1.13 * s.height for s in shapes))
    for which, x, y, turn, size in rows:
        if abs(x - center[0]) < HALF + 15.0 and abs(y - center[1]) < HALF + 15.0:
            grid.add(shapes[which], x, y, turn, size)
    grid.shine(sun)
    res = spec["render"].get("resolution", (1280, 960))
    seen = view(grid, eye, target, float(camera.get("lens", 50.0)), (width, max(round(width * res[1] / res[0]), 1)), sun)
    cells = [grid.low[n] + (np.arange(grid.shape[n]) + 0.5) * grid.cell for n in (0, 1)]
    near = grid.lit[:, :, 1][np.hypot(cells[0][:, None] - eye[0], cells[1][None] - eye[1]) < 60.0]
    above = np.exp(-grid.leaves.sum(axis=2) * grid.cell) * ~grid.solid[:, :, 2:].any(axis=2)
    roof = above[np.hypot(cells[0][:, None] - eye[0], cells[1][None] - eye[1]) < 60.0]
    here = tuple(np.clip(((eye - grid.low) / grid.cell).astype(int), 0, np.array(grid.shape) - 1))
    under = [(s.area.sum() * size * size, math.hypot(x - eye[0], y - eye[1])) for which, x, y, turn, size in rows for s in (shapes[which],)]
    around = min(60.0, max(d for _, d in under) + 1.0)
    facts = {"trees": len(rows), "leaf_layers": round(sum(a for a, d in under if d < around) / (math.pi * around ** 2), 1), "open_roof": round(float(roof.mean()), 3),
             "sun_on_ground": round(float(near.mean()), 3), "ground_in_sun": round(float((near > 0.5).mean()), 3), "lit_air": round(seen["lit_air"], 3),
             "open_sky": round(float((seen["open"] > 0.5).mean()), 3), "sun_reaches_camera": round(float(grid.lit[here]), 2)}
    return _sheet(seen, grid, eye, planned, width), facts


def _sheet(seen: dict, grid: Grid, eye, planned, width: int) -> np.ndarray:
    glow = seen["glow"]
    v = np.clip(0.50 + 0.15 * np.log2(glow / max(float(np.percentile(glow, 75)), 1e-9) + 1e-4), 0.0, 1.0)
    v = np.where(seen["trunk"], 0.35 * v, v)
    sky = np.clip(seen["open"], 0.0, 1.0)[..., None]
    top = v[..., None] * (1.0 - sky) + sky * np.array([0.62, 0.78, 0.95])
    ground = np.sqrt(np.clip(grid.lit[:, :, 1], 0.0, 1.0)).T[::-1]
    below = np.repeat(ground[..., None], 3, axis=2)
    below[grid.solid[:, :, 1].T[::-1]] = (0.55, 0.30, 0.12)
    k = np.arange(width) * below.shape[0] // width
    below = below[k][:, k]
    meters = 2.0 * HALF / width
    y, x = np.indices(below.shape[:2])
    x, y = grid.low[0] + (x + 0.5) * meters, grid.low[1] + 2.0 * HALF - (y + 0.5) * meters
    if planned is not None:
        from .wood import outside
        for hole in planned.openings:
            below[np.abs(outside(x, y, hole)) < 0.7 * meters] = (0.25, 0.75, 0.35)
    below[np.hypot(x - eye[0], y - eye[1]) < 3.0] = (0.90, 0.15, 0.12)
    return (255.0 * np.clip(np.concatenate([top, np.ones((6, width, 3)), below]), 0.0, 1.0)).astype(np.uint8)
