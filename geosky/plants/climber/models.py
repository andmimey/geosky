"""The small models that a climber is dressed with: leaves, flower clusters, rootlets and pads. NumPy only.

Each is made a handful of times and drawn wherever one is needed. A model has its base at the origin, points along +Z and
has its upper side toward +X, as the trees' twigs do, and is made of the same parts (leaf_parts.py).
"""

from __future__ import annotations

import numpy as np

from ...trees.foliage import FoliageParams
from ...trees.leaf_outline import FlatLeaf, simple_leaf
from ...trees.leaf_parts import LEAF, PART, PETAL, X, Y, Z, Path, TwigMesh, blade, curved_path, petal, spindle, square_to, tube, unit
from ...trees.leaf_twigs import Stage, TwigBuilder, hex_rgb, outlines
from ..parts import Model
from .params import ClimberParams, foliage

#: petals of a second color
WING = 4
#: how finely a model is made, from a leaf that is a few pixels long to one that fills the picture
LEVELS = ("speck", "low", "medium", "high")
#: different models of each leaf, flower cluster and holdfast
VARIANTS, CLUSTERS, HOLDS = 6, 3, 6
#: steps from the lobed leaf of climbing ivy to the plain one of its flowering shoots
RIPENESS = (0.0, 0.33, 0.67, 1.0)
#: moments in the life of a flower cluster that are modeled
STAGES = 14
#: the material of each kind of triangle
MATERIALS = {LEAF: "blade", PART: "trim", PETAL: "standard", WING: "wing"}


def ripens(p: ClimberParams) -> bool:
    """Whether its leaves change their shape on flowering shoots, as those of ivy do."""
    return p.leaf_type == "palmate" and p.bush > 0.0


def _model(name: str, mesh: TwigMesh) -> Model:
    arrays = mesh.arrays()
    return Model(name, arrays, {int(k): MATERIALS[int(k)] for k in np.unique(arrays["mat"])})


def leaves(p: ClimberParams, level: str, step: int = 0) -> list[Model]:
    """The leaf in all its variants, at one step in RIPENESS."""
    ripe = RIPENESS[step]
    shape = foliage(p, "medium" if level == "speck" else level, plain=ripe >= 1.0)
    made = [_leaf(shape, np.random.default_rng([40, step, k]), ripe) for k in range(VARIANTS)]
    return [_model("leaf", _speck(m) if level == "speck" else m) for m in made]


def area(p: ClimberParams) -> float:
    """Square meters of one leaf of the usual size."""
    return float(_leaf(foliage(p, "low"), np.random.default_rng([40, 0, 0])).leaf_area)


def _speck(leaf: TwigMesh) -> TwigMesh:
    """Two triangles with the length and the area of a leaf, for one that is seen a few pixels long."""
    a, m = leaf.arrays(), TwigMesh()
    long, rand = float(a["verts"][:, 2].max()), float(a["rand"][0])
    wide = 2.0 * _area(a) / long
    m.begin_leaf(np.zeros(3), Z, rand)
    points = np.array([[0.0, 0.0, 0.0], [0.15 * wide, 0.5 * wide, 0.42 * long], [0.0, 0.0, long], [0.15 * wide, -0.5 * wide, 0.42 * long]])
    m.add(points, [[0, 2, 1], [0, 3, 2]], points[:, 1:] / long + 1e-4, LEAF, rand, [0.0, 0.7, 0.9, 0.7])
    m.end_leaf()
    return m


def _area(arrays: dict) -> float:
    a, b, c = (arrays["verts"][arrays["tris"][:, k]] for k in range(3))
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def _leaf(p: FoliageParams, rng, ripe: float = 0.0) -> TwigMesh:
    m, build = TwigMesh(), TwigBuilder(p, Stage(), rng)
    rand = rng.random()
    if p.leaf_type == "pinnate":
        build._pinnate(m, np.zeros(3), Z, X, p.leaf_length, rand)
    elif p.leaf_type == "fan":
        _hand(m, p, build, rng, rand)
    else:
        shape = ivy_leaf(p, ripe, rng) if p.leaf_type == "palmate" else outlines(p, rng, 1)[0]
        blade(m, shape, np.zeros(3), Z, X, p.leaf_length, rand, **build._relief())
    return m


def ivy_leaf(p: FoliageParams, ripe: float, rng) -> FlatLeaf:
    """The blade of a climbing ivy: three to five pointed lobes with straight sides, a rounded bay between each two, and a
    heart-shaped base. The lobes fade as the plant matures (``ripe``). ``sinus`` is how far out the bays reach and
    ``basal_length`` the length of the lowest lobes, both against the middle lobe."""
    # angle from the middle lobe and length of the lobe beside it, and of the lowest one
    side, low = np.radians(rng.uniform(46.0, 54.0)), np.radians(0.5 * p.lobe_spread * rng.uniform(0.96, 1.06))
    long, short = (0.80 - 0.22 * ripe) * rng.uniform(0.92, 1.08), p.basal_length * (1.0 - 0.30 * ripe) * rng.uniform(0.82, 1.12)
    deep = p.sinus + (0.96 - p.sinus) * ripe
    outline = [(np.pi * 0.985, 0.03)]                                       # angles and distances from the stalk, on one side
    lobes, edges = [low, side, 0.0], []
    outline += [(low + 0.62 * (np.pi - low), 0.46 * short), (low, short)]
    edges.append(0.5 * (low + side))
    outline.append((0.52 * low + 0.48 * side, deep * (0.62 * short + 0.38 * long) * rng.uniform(0.95, 1.05)))
    outline.append((side, long))
    edges.append(0.5 * side)
    outline += [(0.54 * side, deep * (0.45 + 0.35 * long) * rng.uniform(0.95, 1.05)), (0.0, 1.0)]
    steps = {"low": 1, "medium": 3, "high": 7}[p.detail]
    rings = {"low": (1.0,), "medium": (0.4, 0.75, 1.0), "high": (0.18, 0.36, 0.52, 0.68, 0.84, 1.0)}[p.detail]
    # pointed at the tips, round in the bays and at the base
    power = 1.0 + 0.55 * p.tip_point
    angles, reach = [outline[0][0]], [outline[0][1]]
    for k in range(1, len(outline)):
        (a0, r0), (a1, r1) = outline[k - 1], outline[k]
        tip = k in (2, 4, 6)
        for s in (np.arange(steps) + 1.0) / steps:
            t = s ** power if tip else (1.0 - (1.0 - s) ** power if k > 2 else np.sin(0.5 * np.pi * s))
            angles.append(a0 + (a1 - a0) * s)
            reach.append(r0 + (r1 - r0) * t)
    half = np.array(angles)
    angle = np.concatenate([-half, half[-2::-1]])
    # the two sides are not quite alike
    lean = 1.0 + rng.normal(0.0, 0.05) * np.sign(angle) * np.minimum(np.abs(angle), 1.0)
    r = np.concatenate([reach, reach[-2::-1]]) * lean
    n, way = len(angle), np.stack([np.sin(angle), np.cos(angle)], axis=1)
    xy = np.concatenate([[[0.0, 0.0]], *[(f * r)[:, None] * way for f in rings]])
    k = np.arange(n - 1)
    tris = [np.stack([np.zeros(n - 1, int), 1 + k + 1, 1 + k], axis=1)]
    for j in range(len(rings) - 1):
        a, b = 1 + j * n + k, 1 + (j + 1) * n + k
        tris += [np.stack([a, a + 1, b + 1], axis=1), np.stack([a, b + 1, b], axis=1)]
    tris = np.concatenate(tris)
    # every triangle takes its veins from the lobe it is in
    middle = np.tile(0.5 * (angle[1:] + angle[:-1]), 1 + 2 * (len(rings) - 1))
    axes, bounds = np.array([-low, -side, 0.0, side, low]), np.array([-edges[0], -edges[1], edges[1], edges[0]])
    axis = axes[np.searchsorted(bounds, middle)][:, None]
    x, y = xy[tris][..., 0], xy[tris][..., 1]
    uv = np.stack([x * np.cos(axis) - y * np.sin(axis), x * np.sin(axis) + y * np.cos(axis)], axis=2)
    ray = np.concatenate([[0.0], np.tile(np.abs(np.sin(angle - axes[np.searchsorted(bounds, angle)])), len(rings))])
    edge = np.concatenate([[0.0], np.repeat(np.array(rings) ** 1.5, n)])
    size = np.linalg.norm(xy, axis=1)
    a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum()
    return FlatLeaf(xy=xy, tris=tris, uv=uv, edge=edge, vein=size * ray, area=float(area))


def _hand(m: TwigMesh, p: FoliageParams, build: TwigBuilder, rng, rand: float) -> None:
    """Five leaflets on short stalks from one point: the middle one largest, the outer pair small and swept back."""
    for angle, size in ((0.0, 1.0), (0.82, 0.90), (-0.82, 0.90), (1.75, 0.66), (-1.75, 0.66)):
        a = angle + rng.normal(0.0, 0.07)
        way = unit(np.cos(a) * Z + np.sin(a) * Y - 0.10 * X + rng.normal(0.0, 0.04, 3))
        length = p.leaf_length * p.leaflet_length * size * (1.0 + rng.normal(0.0, 0.06))
        shape = simple_leaf(p.leaf_width * rng.uniform(0.93, 1.08), p.widest, p.base_point, p.tip_point, p.fullness, 0.0, 0.05 * np.sign(angle), p.teeth, p.tooth_depth, 0.0, 0.0,
                            detail=p.detail, rng=rng)
        start = way * 0.05 * length
        if p.detail != "low":
            tube(m, Path(np.stack([np.zeros(3), start])), 0.0007, 0.0006, 4, mat=LEAF, rand=rand, uv_zero=True)
        blade(m, shape, start, way, X + 0.25 * way + rng.normal(0.0, 0.08, 3), length, (rand + 0.05 * rng.random()) % 1.0, **build._relief())


# -------------------------------------------------------------------------- flowers
def racemes(p: ClimberParams, level: str, step: int) -> list[Model]:
    """A flower cluster in all its variants, at one of the STAGES of its life."""
    stage = step / (STAGES - 1)
    if level == "speck":
        return [_model("raceme", _hint(p, stage, k)) for k in range(CLUSTERS)]
    return [_model("raceme", raceme(foliage(p, level), p.flower_length, stage, k)) for k in range(CLUSTERS)]


def _hint(p: ClimberParams, stage: float, variant: int) -> TwigMesh:
    """A cluster far off: a tapering tuft in the color of its petals."""
    m, out, rng = TwigMesh(), 0.35 + 0.65 * min(stage / 0.35, 1.0), np.random.default_rng([44, variant])
    color = 0.5 * (np.array(hex_rgb(p.petal_color)) + hex_rgb(p.petal_base_color)) * (0.55 + 0.35 * min(stage / 0.3, 1.0))
    spindle(m, np.zeros(3), Z, p.flower_length * out * rng.uniform(0.9, 1.0), 0.13 * p.flower_length * out, tuple(color), "low", blunt=0.6)
    return m


def raceme(p: FoliageParams, length: float, stage: float, variant: int) -> TwigMesh:
    """A hanging cluster of pea flowers. It opens from its base downward: ``stage`` 0 is a cone of buds, about 0.5 is full
    flower, and at 1 the last flowers at its tip are dropping."""
    rng = np.random.default_rng([41, variant])               # the same cluster at every stage
    m = TwigMesh()
    out = 0.35 + 0.65 * min(stage / 0.35, 1.0)                      # it lengthens as it opens
    path = curved_path(np.zeros(3), Z, length * out, rng, bend=0.18, steps=10)
    green = (0.16, 0.17, 0.07, 0.2)
    tube(m, path, 0.0016, 0.0005, 5, mat=PART, color=green, segments=10)
    count = int(round(length / 0.0042))
    for i in range(count):
        f = 0.10 + 0.88 * (i + 0.5) / count
        turn = 2.39996 * i + rng.normal(0.0, 0.25)
        draws = rng.random(6)
        own = stage * 1.75 - 0.62 * f - 0.10 * draws[0]              # the flower's own time: opens from 0 on, over at 1
        at, along = path.at(f)
        u = square_to(X, along)
        way = np.cos(turn) * u + np.sin(turn) * np.cross(along, u)
        opened = float(np.clip((own + 0.05) / 0.28, 0.0, 1.0))
        reach = (0.006 + 0.016 * opened) * (1.0 - 0.35 * f)
        end = at + unit(way + (0.25 - 0.45 * opened + 0.2 * (draws[1] - 0.5)) * along) * reach
        if own > 1.0:
            continue
        tube(m, Path(np.stack([at, 0.5 * (at + end) + 0.12 * reach * along, end])), 0.0006, 0.0005, 3, mat=PART, color=(0.20, 0.13, 0.16, 0.2), segments=2)
        if opened < 0.25:
            spindle(m, end, unit(way + 0.6 * along), 0.0065 + 0.004 * opened, 0.0021, (0.24, 0.17, 0.33), "low", rand=draws[2])
            continue
        _pea_flower(m, end, unit(way + 0.12 * along), along, 0.0175 * (1.0 - 0.25 * f) * (0.55 + 0.45 * opened), opened, max(own - 0.75, 0.0) * 4.0, draws[2], p.detail, rng)
    return m


def _pea_flower(m: TwigMesh, at, axis, down, size: float, opened: float, limp: float, rand: float, detail: str, rng) -> None:
    """One flower that looks along ``axis``: a broad standard bent up, two wings and the keel between them."""
    up = unit(square_to(-down, axis))
    side = np.cross(axis, up)
    rand = float(rand)
    level = "medium" if detail != "low" else "low"
    spindle(m, at - 0.1 * size * axis, axis, 0.32 * size, 0.13 * size, (0.27, 0.17, 0.25), "low", rand=rand)
    petal(m, at, up, axis, 1.02 * size, 1.10 * size, rng, level, rand, open_angle=0.25 + 1.15 * opened - 0.5 * limp, cup=-0.25 + 0.6 * limp, notch=0.10, round_tip=0.16)
    first = len(m._mat)
    for sign in (-1.0, 1.0):
        petal(m, at + 0.10 * size * axis, unit(sign * side + 0.35 * up), axis, 0.80 * size, 0.42 * size, rng, "low" if detail == "low" else "medium", rand, open_angle=0.30 * opened + 0.05,
              cup=0.5, round_tip=0.2)
    petal(m, at + 0.08 * size * axis, -up, axis, 0.74 * size, 0.40 * size, rng, "low", rand, open_angle=0.32 * opened, cup=0.8, round_tip=0.2)
    for k in range(first, len(m._mat)):
        m._mat[k] = np.full_like(m._mat[k], WING)


# ------------------------------------------------------------------------ holdfasts
def holdfasts(p: ClimberParams, level: str) -> list[Model]:
    """What holds a stem on, in all its variants."""
    make = pads if p.holdfast == "pads" else rootlets
    return [_model("hold", make(level, k)) for k in range(HOLDS)]


def rootlets(detail: str, variant: int) -> TwigMesh:
    """A tuft of short brown rootlets that leave the stem on both sides and lie down on the support (toward -X)."""
    rng = np.random.default_rng([42, variant])
    m = TwigMesh()
    for i in range({"low": 5, "medium": 13, "high": 22}[detail]):
        side = 1.0 if i % 2 else -1.0
        start = np.array([0.0006, side * rng.uniform(0.0, 0.0012), rng.uniform(-0.017, 0.017)])
        length = rng.uniform(0.0025, 0.0075)
        way = unit(np.array([rng.uniform(-0.35, 0.1), side, rng.normal(0.0, 0.6)]))
        path = curved_path(start, way, length, rng, bend=0.7, toward=-X, pull=0.5, steps=3)
        shade = rng.uniform(0.7, 1.25)
        tube(m, path, 0.00035, 0.00016, 3, mat=PART, rand=rng.random(), color=(0.155 * shade, 0.10 * shade, 0.058 * shade, 0.1), segments=3)
    return m


def pads(detail: str, variant: int) -> TwigMesh:
    """A small tendril that leaves the stem to one side (+Y) and ends in branches with round pads pressed on the support."""
    rng = np.random.default_rng([43, variant])
    m = TwigMesh()
    length = rng.uniform(0.020, 0.034)
    main = curved_path(np.array([0.002, 0.0, 0.0]), unit(Y + 0.35 * Z + 0.1 * X), length, rng, bend=0.35, toward=-X, pull=0.25, steps=6)
    red = (0.23, 0.10, 0.06, 0.2)
    tube(m, main, 0.0007, 0.0004, 4, mat=PART, rand=0.5, color=red, segments=5)
    for i in range({"low": 3, "medium": 6, "high": 8}[detail]):
        at, along = main.at(0.35 + 0.65 * (i + 0.5) / 7)
        way = unit(along + (1.0 if i % 2 else -1.0) * 0.8 * Z + rng.normal(0.0, 0.15, 3))
        arm = curved_path(at, way, length * rng.uniform(0.2, 0.42), rng, bend=0.4, toward=-X, pull=0.5, steps=3)
        tube(m, arm, 0.0004, 0.0003, 3, mat=PART, rand=0.5, color=red, segments=3)
        end = arm.points[-1]
        spindle(m, np.array([-0.0002, end[1], end[2]]), X, 0.0009, 0.0013, (0.17, 0.09, 0.05), "low", blunt=0.6)
    return m
