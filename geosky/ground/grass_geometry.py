"""Grass geometry in plain numpy: blades, tufts, seed stalks, litter and distant patches.

Everything here returns a :class:`MeshData`, a bag of vertices, faces and per-vertex values that
:mod:`geosky.ground.grass` turns into Blender meshes. Lengths are meters, the root of a plant is
at the origin and +Z is up.

Two kinds of surface exist. *Blades* carry the position along and across the blade, a random
number and a dryness, and get their color in the shader. Everything else (stems, seeds, petals,
herb leaves) is *painted*: it carries its own color, with the alpha channel holding how much light
passes through it.

Every stem, blade and leaf also leaves its center line in the mesh, and every vertex knows which line
it belongs to and how far along, so that :mod:`geosky.ground.grass_wind` can bend a finished plant in
the wind without knowing what kind of plant it is.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import numpy as np

from .. import native
from .grass_colors import withers
from .grass_wind import AXIS_POINTS

BLADE, PAINT = 0, 1

# Linear-light colors shared by the painted parts.
STRAW = np.array([0.50, 0.385, 0.205])
DEAD = np.array([0.17, 0.115, 0.06])
STEM_GREEN = np.array([0.105, 0.150, 0.045])
RUST = np.array([0.300, 0.105, 0.062])                  # ripe heads of bents, red fescue and sorrel


@dataclass
class MeshData:
    """Vertices, quads and triangles gathered from many small parts."""

    verts: list = field(default_factory=list)
    quads: list = field(default_factory=list)
    tris: list = field(default_factory=list)
    quad_material: list = field(default_factory=list)
    tri_material: list = field(default_factory=list)
    blade: list = field(default_factory=list)
    dry: list = field(default_factory=list)
    color: list = field(default_factory=list)
    gloss: list = field(default_factory=list)
    axis: list = field(default_factory=list)            # center line each vertex belongs to, -1 for none
    along: list = field(default_factory=list)           # place of each vertex along that line, 0 to 1
    axis_points: list = field(default_factory=list)     # center lines, (n, AXIS_POINTS, 3) per entry
    axis_parent: list = field(default_factory=list)     # line that carries this line, -1 for none
    axis_at: list = field(default_factory=list)         # place on the parent where it starts
    axis_flex: list = field(default_factory=list)
    axis_power: list = field(default_factory=list)
    axis_count: int = 0
    current: int = -1                                   # line that new parts belong to, see follow()
    count: int = 0
    blades: int = 0
    places: dict = field(default_factory=dict)          # points worth finding again, by name: "heads", "ear_foot", "husks"

    def add_axes(self, paths, flex=1.0, power=1.35) -> np.ndarray:
        """Register center lines (n, k, 3) that bend in the wind and return their numbers.

        ``flex`` is how far each bends against an average stem and ``power`` how much stiffer the root is than
        the tip. Inside :meth:`follow` the new lines ride on the line being followed.
        """
        paths = np.asarray(paths, float)
        n, k = paths.shape[:2]
        t = np.linspace(0.0, k - 1.0, AXIS_POINTS)
        j = np.minimum(t.astype(int), k - 2)
        f = (t - j)[None, :, None]
        points = paths[:, j] * (1 - f) + paths[:, j + 1] * f
        at = np.zeros(n) if self.current < 0 else self.place_on(np.full(n, self.current), points[:, 0])
        self.axis_points.append(points)
        self.axis_parent.append(np.full(n, self.current))
        self.axis_at.append(at)
        self.axis_flex.append(np.broadcast_to(np.asarray(flex, float), (n,)))
        self.axis_power.append(np.broadcast_to(np.asarray(power, float), (n,)))
        self.axis_count += n
        return np.arange(self.axis_count - n, self.axis_count)

    @contextmanager
    def follow(self, axis: int):
        """Parts added inside this block move with center line ``axis``."""
        before, self.current = self.current, int(axis)
        try:
            yield
        finally:
            self.current = before

    def on_stem(self, path, flex: float = 1.0, power: float = 1.5):
        """Shorthand for a new stem along ``path`` (k, 3) and a :meth:`follow` block for it."""
        return self.follow(self.add_axes(np.asarray(path, float)[None], flex, power)[0])

    def place_on(self, axis, points) -> np.ndarray:
        """Nearest place, 0 to 1, of each point on its center line."""
        lines = np.concatenate(self.axis_points)
        if native.core:
            return native.core.place_on(lines, axis, points)
        line = lines[axis]
        a, ab = line[:, :-1], np.diff(line, axis=1)
        to = points[:, None] - a
        t = np.clip((to * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0.0, 1.0)
        gap = ((to - ab * t[..., None]) ** 2).sum(-1)
        j = gap.argmin(axis=1)
        return (j + t[np.arange(len(points)), j]) / (AXIS_POINTS - 1)

    def add(self, verts, quads=None, tris=None, material=PAINT, blade=None, dry=None, color=None, gloss=0.0, axis=None, along=None):
        """Append one part. ``quads`` and ``tris`` index into ``verts``.

        ``axis`` is the center line of each vertex, by default the one being followed, and ``along`` the place on
        it, by default the nearest.
        """
        verts = np.asarray(verts, float).reshape(-1, 3)
        n = len(verts)
        if n == 0:
            return
        self.verts.append(verts)
        for faces, store, mats, k in ((quads, self.quads, self.quad_material, 4), (tris, self.tris, self.tri_material, 3)):
            if faces is not None and len(faces):
                faces = np.asarray(faces, np.int64).reshape(-1, k)
                store.append(faces + self.count)
                mats.append(np.full(len(faces), material, np.int32))
        self.blade.append(np.zeros((n, 3)) if blade is None else np.asarray(blade, float).reshape(n, 3))
        self.dry.append(np.zeros(n) if dry is None else np.asarray(dry, float).reshape(n))
        rgba = np.ones((n, 4)) if color is None else np.broadcast_to(np.asarray(color, float), (n, 4))
        self.color.append(rgba)
        self.gloss.append(np.full(n, float(gloss)))
        owner = np.broadcast_to(self.current if axis is None else np.asarray(axis, np.int64), (n,))
        if along is None:
            along = self.place_on(owner, verts) if owner[0] >= 0 else np.zeros(n)
        self.axis.append(owner)
        self.along.append(np.asarray(along, float).reshape(n))
        self.count += n

    def arrays(self) -> dict:
        """Merged arrays, ready to become a mesh."""
        def cat(parts, shape, dtype=float):
            return np.concatenate(parts) if parts else np.zeros(shape, dtype)
        return {
            "verts": cat(self.verts, (0, 3)), "quads": cat(self.quads, (0, 4), np.int64),
            "tris": cat(self.tris, (0, 3), np.int64), "quad_material": cat(self.quad_material, (0,), np.int32),
            "tri_material": cat(self.tri_material, (0,), np.int32), "blade": cat(self.blade, (0, 3)),
            "dry": cat(self.dry, (0,)), "color": np.clip(cat(self.color, (0, 4)), 0.0, 0.95), "gloss": cat(self.gloss, (0,)),
            "axis": cat(self.axis, (0,), np.int64), "along": cat(self.along, (0,)),
            "axis_points": cat(self.axis_points, (0, AXIS_POINTS, 3)), "axis_parent": cat(self.axis_parent, (0,), np.int64),
            "axis_at": cat(self.axis_at, (0,)), "axis_flex": cat(self.axis_flex, (0,)), "axis_power": cat(self.axis_power, (0,)),
        }

    def triangle_count(self) -> int:
        return sum(len(q) for q in self.quads) * 2 + sum(len(t) for t in self.tris)


def smoothstep(lo, hi, x):
    f = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return f * f * (3.0 - 2.0 * f)


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def grid_quads(n: int, rows: int, cols: int) -> np.ndarray:
    """Quad indices of ``n`` separate grids, each with rows x cols vertices."""
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    one = np.stack([a, a + 1, a + cols + 1, a + cols], axis=1)
    return (one[None] + (np.arange(n) * rows * cols)[:, None, None]).reshape(-1, 4)


def rgba(color, translucency: float = 0.0) -> np.ndarray:
    return np.array([*np.asarray(color, float)[:3], translucency])


# ------------------------------------------------------------------------------------- blades
def add_blades(mesh: MeshData, rng, root, azimuth, lean, bend, length, width, segments: int = 5, power=1.7,
               twist=0.0, curl=0.0, kink=None, fold=0.35, base_width=0.55, taper: float = 2.4, dry=None,
               clip_height=None, floor: float = 0.002, flat: bool = False, born: float = 0.0, flex: float = 1.0) -> None:
    """Add grass blades: tapered strips that are stiff at the base and droop toward the tip.

    The angle from vertical grows along the blade as ``lean + bend * s**power``. ``curl`` turns the
    heading, ``twist`` turns the strip about its own axis, ``kink`` adds a sharp fold somewhere
    along the way. With ``clip_height`` a blade that would rise above it is mown off there and ends
    blunt. ``flat`` drops the midrib fold (two vertices across instead of three) for distant levels.
    ``born`` skips the pale root color for leaves that grow from a stem. ``flex`` is how far the blades
    bend in the wind, 0 for blades that lie still.
    """
    root = np.asarray(root, float).reshape(-1, 3)
    n = len(root)
    if n == 0:
        return
    per = lambda x: np.broadcast_to(np.asarray(x, float), (n,))[:, None]
    s = np.linspace(0.0, 1.0, segments + 1)[None, :]
    mid = (s[:, 1:] + s[:, :-1]) / 2
    kink_at, kink_angle = (np.full((n, 1), 2.0), np.zeros((n, 1))) if kink is None else (per(kink[0]), per(kink[1]))

    def direction(x):
        theta = per(lean) + per(bend) * x ** per(power) + kink_angle * smoothstep(-0.05, 0.05, x - kink_at)
        phi = per(azimuth) + per(curl) * x
        st = np.sin(theta)
        return np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], axis=2), phi

    step, _ = direction(mid)
    rel = np.concatenate([np.zeros((n, 1, 3)), np.cumsum(step, axis=1)], axis=1) / segments
    size = np.broadcast_to(np.asarray(length, float), (n,)).copy()
    cut = np.ones(n)
    if clip_height is not None:
        top = rel[:, :, 2].max(axis=1) * size
        limit = np.broadcast_to(np.asarray(clip_height, float), (n,))
        shrink = np.clip(limit / np.maximum(top, 1e-9), 0.0, 1.0)
        size *= shrink
        cut = np.clip(shrink, 0.25, 1.0)
    pos = root[:, None, :] + rel * size[:, None, None]
    pos[:, :, 2] = np.maximum(pos[:, :, 2], floor * (1.0 + rng.random(n)[:, None]) * (s > 0))

    tangent, phi = direction(s)
    side = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=2)
    normal = np.cross(tangent, side)
    psi = per(twist) * s
    side, normal = side * np.cos(psi)[..., None] + normal * np.sin(psi)[..., None], normal * np.cos(psi)[..., None] - side * np.sin(psi)[..., None]

    along = s * cut[:, None]
    profile = (per(base_width) + (1 - per(base_width)) * smoothstep(0.0, 0.25, along)) * np.maximum(1 - along ** taper, 0.02)
    half = (0.5 * per(width) * profile)[..., None]
    if flat:
        rows = np.stack([pos - side * half, pos + side * half], axis=2)
        across = np.array([-1.0, 1.0])
    else:
        rise = normal * half * per(fold)[..., None]
        rows = np.stack([pos - side * half + rise, pos, pos + side * half + rise], axis=2)
        across = np.array([-1.0, 0.0, 1.0])
    k = len(across)
    rand = rng.random(n)
    blade = np.empty((n, segments + 1, k, 3))
    blade[..., 0] = born + (1 - born) * along[:, :, None]
    blade[..., 1] = across
    blade[..., 2] = rand[:, None, None]
    d = np.zeros(n) if dry is None else np.broadcast_to(np.asarray(dry, float), (n,))
    # Leaves die back from the tip, so a half-dry blade is straw above and green below.
    edge = 1.0 - 1.3 * d[:, None]
    wither = smoothstep(edge, edge + 0.28, along)
    wither[cut < 0.999, -1] = np.maximum(wither[cut < 0.999, -1], 0.45)
    axis, place = None, None
    if flex > 0:
        # Long, narrow blades give way most. No two blades of a tuft bend quite alike.
        slender = np.clip((size / max(size.mean(), 1e-9)) ** 0.7, 0.4, 1.5)
        own = np.random.default_rng([n, mesh.count]).lognormal(0.0, 0.22, n)
        axis = np.repeat(mesh.add_axes(pos, flex * slender * own), (segments + 1) * k)
        place = np.broadcast_to(s[:, :, None], (n, segments + 1, k))
    mesh.add(rows, quads=grid_quads(n, segments + 1, k), material=BLADE, blade=blade,
             dry=np.repeat(wither[:, :, None], k, axis=2), axis=axis, along=place)
    mesh.blades += n


def random_kinks(rng, n: int, share: float, strength: float = 1.2):
    """Kink position and angle for ``n`` blades, of which ``share`` are actually bent over."""
    angle = np.where(rng.random(n) < share, rng.uniform(0.4, 1.0, n) * strength, 0.0)
    return rng.uniform(0.25, 0.75, n), angle


def blade_dryness(rng, n: int, dryness: float, tips: float = 0.25) -> np.ndarray:
    """How far each blade has withered, 0 to 1, for a stand with the given overall dryness.

    Even fresh turf holds a few dead blades and brown tips; at 1 nearly every blade is straw. Only at 0 there is none.
    """
    some = withers(dryness)
    dead = rng.random(n) < (0.03 + 0.92 * dryness ** 1.3) * some
    partial = rng.random(n) < (tips + 0.5 * dryness) * some
    part = rng.beta(1.2, 4.0, n) * (0.7 + 0.6 * dryness)
    return np.where(dead, rng.uniform(0.75, 1.0, n), np.where(partial, part, 0.0))


def disc(rng, n: int, radius: float, power: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n`` points in a disc: positions (z = 0), distance from the center and bearing."""
    r = radius * rng.random(n) ** power
    a = rng.uniform(0, 2 * np.pi, n)
    return np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], axis=1), r, a


@dataclass
class BladeStyle:
    """Character of one kind of grass, in real units, before a tuft is made from it."""

    height: float               # height of the leaf tips, meters
    width: float                # blade width, meters
    bend: float = 0.5           # 0 stiff, 1 strongly drooping
    dryness: float = 0.1
    fold: float = 0.35
    variation: float = 0.3      # spread of blade length
    mown: float = 0.0           # 1 cuts every blade at ``height``
    kinked: float = 0.06        # share of blades folded over


def tuft(rng, style: BladeStyle, shoots: int, radius: float, splay: float = 0.45, segments: int = 5) -> MeshData:
    """A clump of shoots. Each shoot carries two to four leaves; outer shoots lean outward."""
    mesh = MeshData()
    base, r, bearing = disc(rng, shoots, radius, 0.62)
    leaves = rng.integers(2, 5, shoots)
    owner = np.repeat(np.arange(shoots), leaves)
    order = np.concatenate([np.arange(k) for k in leaves])
    n = len(owner)
    outward = r[owner] / max(radius, 1e-6)
    # Leaves of one shoot alternate left and right, a little off the outward direction.
    turn = rng.uniform(0, 2 * np.pi, shoots)[owner] * (1 - 0.65 * outward)
    azimuth = bearing[owner] * 0.65 * outward + turn + order * np.pi + rng.normal(0, 0.45, n)
    grow = 1.0 - 0.17 * order + rng.normal(0, 0.5 * style.variation, n)
    shoot_size = rng.lognormal(0.0, style.variation, shoots)[owner]
    length = style.height * 1.22 * np.clip(shoot_size * grow, 0.22, 1.75)
    lean = np.abs(rng.normal(0.06, 0.09, n)) + splay * (0.25 + 0.75 * outward) * rng.uniform(0.35, 1.0, n)
    droop = style.bend * rng.uniform(0.5, 2.3, n) * np.clip(length / (style.height * 1.22), 0.5, 1.5)
    kink_at, kink_angle = random_kinks(rng, n, style.kinked + 0.12 * style.dryness)
    root = base[owner] + rng.normal(0, 0.0016, (n, 3)) * [1, 1, 0]
    add_blades(
        mesh, rng, root, azimuth, lean, droop, length, style.width * rng.lognormal(0, 0.22, n), segments,
        power=rng.uniform(1.3, 2.4, n), twist=rng.normal(0, 0.9, n), curl=rng.normal(0, 0.35, n),
        kink=(kink_at, kink_angle), fold=style.fold, dry=blade_dryness(rng, n, style.dryness),
        clip_height=_mow_line(rng, n, style),
    )
    return mesh


def patch(rng, style: BladeStyle, count: int, radius: float, spread: float = 0.42, segments: int = 4,
          flat: bool = False) -> MeshData:
    """A disc of turf with blades standing anywhere in it, for lawns and for distant levels."""
    mesh = MeshData()
    root, _, _ = disc(rng, count, radius, 0.56)
    length = style.height * 1.2 * np.clip(rng.lognormal(0, style.variation, count), 0.3, 1.8)
    if style.mown > 0:
        # Cut blades need spare length above the mower; the rest has regrown a little past it.
        length = style.height * np.where(rng.random(count) < style.mown, rng.uniform(1.0, 2.2, count), rng.uniform(0.7, 1.55, count))
        length = np.where(rng.random(count) < 0.22, style.height * rng.uniform(0.3, 0.9, count), length)
    kink_at, kink_angle = random_kinks(rng, count, style.kinked + 0.12 * style.dryness)
    add_blades(
        mesh, rng, root, rng.uniform(0, 2 * np.pi, count), np.abs(rng.normal(0, spread, count)),
        style.bend * rng.uniform(0.3, 2.0, count), length, style.width * rng.lognormal(0, 0.2, count), segments,
        power=rng.uniform(1.2, 2.2, count), twist=rng.normal(0, 0.8, count), curl=rng.normal(0, 0.3, count),
        kink=(kink_at, kink_angle), fold=style.fold, dry=blade_dryness(rng, count, style.dryness),
        clip_height=_mow_line(rng, count, style), flat=flat,
    )
    return mesh


def _mow_line(rng, n: int, style: BladeStyle):
    if style.mown <= 0:
        return None
    limit = np.where(rng.random(n) < style.mown, 1.0, 1.35)
    return style.height * limit * rng.normal(1.0, 0.07, n)


def litter(rng, radius: float, count: int, length: float, width: float) -> MeshData:
    """Dead blades lying nearly flat: the thatch that hides soil between living shoots."""
    mesh = MeshData()
    root, _, _ = disc(rng, count, radius)
    root[:, 2] = rng.uniform(0.001, 0.012, count)
    add_blades(mesh, rng, root, rng.uniform(0, 2 * np.pi, count), rng.uniform(1.25, 1.6, count),
               rng.normal(0.05, 0.25, count), length * rng.lognormal(0, 0.45, count), width * rng.lognormal(0, 0.3, count),
               3, power=1.0, twist=rng.normal(0, 1.5, count), curl=rng.normal(0, 0.9, count),
               kink=random_kinks(rng, count, 0.3, 0.7), fold=0.2, dry=np.ones(count), floor=0.003, flat=True, flex=0.0)
    return mesh


# ------------------------------------------------------------------------------- stems and seeds
def _tubes(paths: np.ndarray, radii: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, k, sides, 3) around ``paths`` (n, k, 3) at the angles with ``cos`` and ``sin``, and the quads between them."""
    if native.core and paths.flags.c_contiguous:         # NumPy adds up a mean in another order for other layouts
        return native.core.tubes(paths, radii, cos, sin)
    (n, k), sides = radii.shape, len(cos)
    tangent = normalize(np.gradient(paths, axis=1))
    mean = normalize(tangent.mean(axis=1))
    ref = np.eye(3)[np.argmin(np.abs(mean), axis=1)][:, None, :]
    side = normalize(np.cross(tangent, ref))
    other = np.cross(tangent, side)
    ring = side[:, :, None, :] * cos[None, None, :, None] + other[:, :, None, :] * sin[None, None, :, None]
    i, j = np.meshgrid(np.arange(k - 1), np.arange(sides), indexing="ij")
    j2 = (j + 1) % sides
    one = np.stack([i * sides + j, i * sides + j2, (i + 1) * sides + j2, (i + 1) * sides + j], axis=-1).reshape(-1, 4)
    quads = (one[None] + (np.arange(n) * k * sides)[:, None, None]).reshape(-1, 4)
    return paths[:, :, None, :] + ring * radii[:, :, None, None], quads


def _spindles(base: np.ndarray, d: np.ndarray, length: np.ndarray, width: np.ndarray, belly: float, flatten: float) -> np.ndarray:
    """Vertices (n, 6, 3) of spindles: the base, four around the belly, the tip."""
    if native.core:
        return native.core.spindles(base, d, length, width, belly, flatten)
    d = normalize(d)
    ref = np.eye(3)[np.argmin(np.abs(d), axis=1)]
    side = normalize(np.cross(d, ref))
    other = np.cross(d, side)
    ln, w = length[:, None], width[:, None] / 2
    mid = base + d * ln * belly
    return np.stack([base, mid + side * w, mid + other * w * flatten, mid - side * w, mid - other * w * flatten, base + d * ln], axis=1)


def add_tubes(mesh: MeshData, paths, radii, color, sides: int = 3, gloss: float = 0.0, axis=None) -> None:
    """Thin stems along ``paths`` (n, k, 3) with ``radii`` broadcast to (n, k).

    ``color`` is one RGBA or an array broadcast to (n, k, 4). ``axis`` is the center line each follows.
    """
    paths = np.asarray(paths, float)
    n, k = paths.shape[:2]
    if n == 0:
        return
    a = np.arange(sides) * 2 * np.pi / sides
    r = np.broadcast_to(np.asarray(radii, float), (n, k))
    verts, quads = _tubes(paths, r, np.cos(a), np.sin(a))
    col = np.broadcast_to(np.asarray(color, float), (n, k, 4)) if np.ndim(color) != 1 else np.broadcast_to(color, (n, k, 4))
    mesh.add(verts, quads=quads, color=np.repeat(col[:, :, None, :], sides, axis=2).reshape(-1, 4), gloss=gloss,
             axis=None if axis is None else np.repeat(axis, k * sides))


def add_spindles(mesh: MeshData, base, direction, length, width, color, tip_color=None, belly: float = 0.4,
                 flatten: float = 1.0, axis=None) -> None:
    """Small seeds: four-sided spindles from ``base`` along ``direction``."""
    base, d = np.broadcast_arrays(np.asarray(base, float).reshape(-1, 3), np.asarray(direction, float).reshape(-1, 3))
    n = len(base)
    if n == 0:
        return
    length, width = (np.broadcast_to(np.asarray(v, float), (n,)) for v in (length, width))
    verts = _spindles(base, d, length, width, belly, flatten)
    faces = np.array([[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4], [5, 1, 2], [5, 2, 3], [5, 3, 4], [5, 4, 1]])
    tris = (faces[None] + (np.arange(n) * 6)[:, None, None]).reshape(-1, 3)
    col = np.broadcast_to(np.asarray(color, float), (n, 4))
    tip = col if tip_color is None else np.broadcast_to(np.asarray(tip_color, float), (n, 4))
    vert_color = np.stack([col, col, col, col, col, tip], axis=1).reshape(-1, 4)
    mesh.add(verts, tris=tris, color=vert_color, axis=None if axis is None else np.repeat(axis, 6))


def stem_path(root, azimuth: float, lean: float, bend: float, length: float, points: int = 9, power: float = 2.2) -> np.ndarray:
    """One stem as (points, 3): leans by ``lean`` and curves over by ``bend`` toward the top."""
    s = np.linspace(0, 1, points)
    mid = (s[1:] + s[:-1]) / 2
    theta = lean + bend * mid ** power
    step = np.stack([np.sin(theta) * np.cos(azimuth), np.sin(theta) * np.sin(azimuth), np.cos(theta)], axis=1)
    return np.asarray(root, float) + np.concatenate([np.zeros((1, 3)), np.cumsum(step, axis=0)]) * length / (points - 1)


def along_path(path: np.ndarray, s) -> tuple[np.ndarray, np.ndarray]:
    """Positions and unit tangents at fractions ``s`` of a path."""
    s = np.asarray(s, float)
    grid = np.linspace(0, 1, len(path))
    pos = np.stack([np.interp(s, grid, path[:, i]) for i in range(3)], axis=-1)
    tan = np.gradient(path, axis=0)
    return pos, normalize(np.stack([np.interp(s, grid, tan[:, i]) for i in range(3)], axis=-1))


def frame_of(axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two unit vectors square to ``axis``, and the unit axis."""
    axis = normalize(np.asarray(axis, float))
    ref = np.eye(3)[np.argmin(np.abs(axis))]
    side = normalize(np.cross(axis, ref))
    return side, np.cross(axis, side), axis


# Seed heads are papery chaff: most of the light goes through, which is why they shine against the sun.
def _spike(mesh, rng, path, size, color, tip):
    """Dense cylinder of spikelets with short bristles, as on timothy and foxtail."""
    n = int(np.clip(size * 4600, 170, 400))
    s = np.linspace(0, 1, n)
    pos, tan = along_path(path, 1 - size / _length(path) * (1 - s))
    side, other, _ = frame_of(tan.mean(axis=0))
    a = np.arange(n) * 2.39996 + rng.normal(0, 0.2, n)
    out = side * np.cos(a)[:, None] + other * np.sin(a)[:, None]
    girth = 0.0024 * np.sqrt(np.clip(np.minimum(s * 9, (1 - s) * 5), 0.15, 1))[:, None]
    # The spikelets sit so close that no sky shows between them.
    core = np.linspace(0, n - 1, 9).astype(int)
    add_tubes(mesh, pos[core][None], girth[core][None, :, 0] * 0.95, rgba(np.asarray(color) * 1.1, 0.95), sides=6)
    d = normalize(tan * 0.9 + out * 0.8)
    shade = rng.uniform(0.75, 1.2, n)[:, None] * [1, 1, 1, 0] + [0, 0, 0, 1]
    add_spindles(mesh, pos + out * girth, d, rng.uniform(0.0034, 0.0048, n), 0.0016, rgba(np.asarray(color) * 1.15, 0.9) * shade, rgba(np.asarray(tip) * 1.15, 0.95))
    bristle = pos + out * girth + d * 0.003
    add_tubes(mesh, np.stack([bristle, bristle + normalize(d + out * 0.3) * rng.uniform(0.003, 0.006, n)[:, None]], axis=1), [[0.00016, 0.00005]], rgba(tip, 0.85))


def _panicle(mesh, rng, path, size, color, tip, droop=0.35, dense=1.0, seed_length=0.0042):
    """Open, airy head: rings of thin branches that carry small spikelets (bent, meadow grass)."""
    length = _length(path)
    levels = int(np.clip(size / 0.016, 5, 12))
    for i, f in enumerate(np.linspace(0, 1, levels) ** 0.9):
        pos, tan = along_path(path, np.array([1 - size / length * (1 - f)]))
        side, other, axis = frame_of(tan[0])
        reach = size * 0.42 * (1 - f) ** 0.8 + 0.006
        for a in rng.uniform(0, 2 * np.pi) + np.arange(rng.integers(3, 6)) * 2 * np.pi / 5 + rng.normal(0, 0.3):
            ln = reach * rng.uniform(0.45, 1.1)
            out = side * np.cos(a) + other * np.sin(a)
            u = np.linspace(0, 1, 5)[:, None]
            branch = pos + (axis * 0.75 + out * 0.8) * ln * u + np.array([0, 0, -1.0]) * droop * ln * u ** 2.2
            add_tubes(mesh, branch[None], [[0.00028, 0.00024, 0.0002, 0.00016, 0.0001]], rgba(color, 0.3))
            n = max(2, int(ln / 0.0042 * dense))
            at, d = along_path(branch, rng.uniform(0.3, 1.0, n))
            jitter = rng.normal(0, 0.55, (n, 3))
            aim = normalize(d + jitter)
            add_spindles(mesh, at + aim * 0.0015, aim, seed_length * rng.uniform(0.75, 1.25, n), seed_length * 0.36,
                         rgba(color, 0.75) * np.append(np.full(3, rng.uniform(0.8, 1.2)), 1), rgba(tip, 0.85))


def _rye(mesh, rng, path, size, color, tip):
    """Flat ear with spikelets alternating left and right (ryegrass, couch grass)."""
    n = int(np.clip(size / 0.0085, 9, 24))
    s = np.linspace(0, 1, n)
    pos, tan = along_path(path, 1 - size / _length(path) * (1 - s))
    side, _, _ = frame_of(tan.mean(axis=0))
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)[:, None]
    big = (0.013 * (1 - 0.45 * s))[:, None]
    for k, (up, out) in enumerate(((0.95, 0.30), (0.85, 0.52), (0.95, 0.12))):
        d = normalize(tan * up + side * sign * out)
        add_spindles(mesh, pos + d * big * 0.16 * k, d, big[:, 0] * rng.uniform(0.75, 1.05, n), 0.0024, rgba(color, 0.7), rgba(tip, 0.85), flatten=0.6)


def _oat(mesh, rng, path, size, color, tip):
    """Loose nodding head: few large spikelets hanging from long curved branches (brome, wild oat)."""
    length = _length(path)
    for f in np.linspace(0, 1, int(np.clip(size / 0.012, 8, 18))):
        pos, tan = along_path(path, np.array([1 - size / length * (1 - f)]))
        side, other, axis = frame_of(tan[0])
        a = rng.uniform(0, 2 * np.pi)
        out = side * np.cos(a) + other * np.sin(a)
        ln = (size * 0.34 * (1 - f) + 0.014) * rng.uniform(0.7, 1.2)
        u = np.linspace(0, 1, 6)[:, None]
        branch = pos + (axis * 0.7 + out * 0.7) * ln * u + np.array([0, 0, -1.0]) * ln * 1.05 * u ** 2.4
        add_tubes(mesh, branch[None], 0.00022, rgba(color, 0.3))
        d = normalize(branch[-1] - branch[-2] + np.array([0, 0, -0.4 * ln / 5]))
        n = 5
        fan = normalize(d + rng.normal(0, 0.16, (n, 3)))
        start = branch[-1] + d * np.linspace(0, 0.009, n)[:, None]
        add_spindles(mesh, start, fan, rng.uniform(0.010, 0.014, n), 0.0028, rgba(color, 0.8), rgba(tip, 0.9))
        add_tubes(mesh, np.stack([start + fan * 0.010, start + fan * 0.022], axis=1), [[0.00016, 0.00006]], rgba(tip, 0.85))


def _length(path) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


SEED_HEADS = {
    # name: (builder, head size as a share of stalk height, min and max head size in m, green color, ripe color)
    "panicle": (_panicle, 0.20, 0.05, 0.17, (0.330, 0.240, 0.175), (0.66, 0.53, 0.33)),
    "spike": (_spike, 0.11, 0.035, 0.10, (0.290, 0.300, 0.160), (0.66, 0.54, 0.34)),
    "rye": (_rye, 0.24, 0.06, 0.18, (0.260, 0.290, 0.115), (0.67, 0.53, 0.31)),
    "oat": (_oat, 0.24, 0.07, 0.20, (0.330, 0.305, 0.155), (0.70, 0.57, 0.35)),
}


# How far each kind of flowering stem gives way to the wind: heavy, loose heads pull their stems over.
STALK_FLEX = {"panicle": 0.85, "spike": 0.72, "rye": 0.78, "oat": 0.98}


def stalk_clump(rng, kind: str, height: float, culms: int, radius: float, dryness: float, blade_width: float,
                tone=lambda c: c, rust: float = 0.0) -> MeshData:
    """Flowering stems with leaves on the lower half and a seed head on top.

    ``kind`` is a key of :data:`SEED_HEADS`. ``dryness`` moves stems and heads from green to straw. ``rust`` is the share of
    stems whose head, and the stem under it, is red-brown instead.
    """
    mesh = MeshData()
    build_head, share, lo, hi, fresh, ripe = SEED_HEADS[kind]
    roots, _, _ = disc(rng, culms, radius)
    for root in roots:
        h = height * np.clip(rng.normal(0.92, 0.16), 0.5, 1.3)
        ripeness = float(np.clip(0.30 + 0.9 * dryness + rng.normal(0, 0.18), 0, 1))
        stem = tone(STEM_GREEN * rng.uniform(0.85, 1.2)) * (1 - ripeness) + STRAW * rng.uniform(0.75, 1.05) * ripeness
        head = np.array(fresh) * (1 - ripeness) + np.array(ripe) * ripeness
        head = head * rng.uniform(0.8, 1.15)
        red = None
        if rust > 0.0 and rng.random() < rust:
            red = RUST * rng.uniform(0.75, 1.2)
            head = 0.15 * head + 0.85 * red
        nod = {"oat": 1.1, "panicle": 0.6, "rye": 0.55, "spike": 0.35}[kind]
        path = stem_path(root, rng.uniform(0, 2 * np.pi), abs(rng.normal(0, 0.10)), nod * rng.uniform(0.2, 1.2), h, 11, 2.6)
        width = np.linspace(1.0, 0.42, 11) * 0.00115 * (h / 0.6) ** 0.4
        low = np.linspace(0, 1, 11)[:, None]
        shade = stem * (0.85 + 0.25 * low)
        if red is not None:                                # the stem reddens toward its head
            up = np.clip((low - 0.3) / 0.7, 0.0, 1.0) * 0.75
            shade = shade * (1.0 - up) + red * 0.9 * up
        color = np.concatenate([shade, np.full((11, 1), 0.15)], axis=1)
        axis = mesh.add_axes(path[None], STALK_FLEX[kind] * (h / height) ** 0.8, 1.6)
        add_tubes(mesh, path[None], width[None], color[None], axis=axis)
        # Each culm leaf wraps the stem at a node and stands away from it, alternating sides.
        nodes = np.array([0.10, 0.26, 0.44, 0.60])[: rng.integers(2, 5)] + rng.normal(0, 0.03)
        pos, _ = along_path(path, np.clip(nodes, 0.02, 0.8))
        m = len(nodes)
        az = rng.uniform(0, 2 * np.pi) + np.arange(m) * np.pi + rng.normal(0, 0.35, m)
        with mesh.follow(axis[0]):
            add_blades(mesh, rng, pos, az, rng.uniform(0.25, 0.6, m), rng.uniform(0.6, 1.9, m),
                       h * rng.uniform(0.18, 0.36, m) * (1.1 - nodes), blade_width * rng.uniform(1.0, 1.7, m), 6,
                       power=1.4, twist=rng.normal(0, 1.0, m), curl=rng.normal(0, 0.3, m), kink=random_kinks(rng, m, 0.15),
                       base_width=0.8, born=0.35, dry=np.clip(blade_dryness(rng, m, min(1, dryness + 0.08 * withers(dryness))) + 0.5 * (nodes < 0.2) * withers(dryness), 0, 1), flex=0.6)
            size = float(np.clip(share * h * rng.uniform(0.8, 1.2), lo, hi))
            build_head(mesh, rng, path, min(size, 0.5 * h), head, np.minimum(head * 1.35, 0.6))
    return mesh


def far_patch(rng, style: BladeStyle, radius: float, blades: int, stalks: int, stalk_height: float, widen: float,
              segments: int = 2, tone=lambda c: c, rust: float = 0.0) -> MeshData:
    """A coarse disc of grass for the distance: few blades, each ``widen`` times too wide.

    The caller divides the number of blades by ``widen``, so leaf area and cover stay the same.
    Stalks end in one plain spindle each.
    """
    wide = replace(style, width=style.width * widen, kinked=0.02)
    mesh = patch(rng, wide, blades, radius, spread=0.40, segments=segments, flat=True)
    if stalks:
        root, _, _ = disc(rng, stalks, radius)
        h = stalk_height * rng.normal(0.92, 0.14, stalks)
        a, lean = rng.uniform(0, 2 * np.pi, stalks), np.abs(rng.normal(0, 0.12, stalks))
        d = np.stack([np.sin(lean) * np.cos(a), np.sin(lean) * np.sin(a), np.cos(lean)], axis=1)
        ripe = np.clip(0.35 + 0.8 * style.dryness + rng.normal(0, 0.15, stalks), 0, 1)[:, None]
        stem = tone(STEM_GREEN) * (1 - ripe) + STRAW * ripe
        head = np.array([0.31, 0.27, 0.155]) * (1 - ripe) + np.array([0.63, 0.50, 0.30]) * ripe
        if rust > 0.0:                                     # one plain stem each: it takes the color of its upper half
            red = (rng.random(stalks) < rust)[:, None]
            tint = RUST * rng.uniform(0.75, 1.2, (stalks, 1))
            stem, head = np.where(red, 0.55 * stem + 0.45 * tint, stem), np.where(red, 0.15 * head + 0.85 * tint, head)
        color = np.concatenate([stem, np.full((stalks, 1), 0.3)], axis=1)
        thick = 0.0010 * max(widen * 0.5, 1.0)
        neck = root + d * (h * 0.84)[:, None]
        axis = mesh.add_axes(np.stack([root, root + d * h[:, None]], axis=1), 0.8, 1.6)
        add_tubes(mesh, np.stack([root, neck], axis=1), thick, color[:, None, :], axis=axis)
        add_spindles(mesh, neck, d, h * 0.17, thick * 6, np.concatenate([head, np.full((stalks, 1), 0.8)], axis=1), axis=axis)
    return mesh
