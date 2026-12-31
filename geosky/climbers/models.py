"""The small models that a climber is dressed with: leaves, flower clusters, rootlets and pads. NumPy only.

Each is made a handful of times and drawn wherever one is needed. A model has its base at the origin, points along +Z and
has its upper side toward +X, as the trees' twigs do, and is made of the same parts (leaf_parts.py).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..trees.foliage import FoliageParams
from ..trees.leaf_outline import palmate_leaf, simple_leaf
from ..trees.leaf_parts import LEAF, PART, PETAL, X, Y, Z, Path, TwigMesh, blade, curved_path, petal, spindle, square_to, tube, unit
from ..trees.leaf_twigs import Stage, TwigBuilder, outlines

#: petals of a second color
WING = 4
#: steps from the lobed leaf of climbing ivy to the plain one of its flowering shoots
RIPENESS = (0.0, 0.33, 0.67, 1.0)
#: moments in the life of a flower cluster that are modeled
STAGES = 14


def leaf_models(p: FoliageParams, plain: dict | None, count: int, seed: int) -> list[list[TwigMesh]]:
    """``count`` leaves for each step in RIPENESS, or for the one kind there is."""
    out = []
    for step, ripe in enumerate(RIPENESS if plain else (0.0,)):
        rng = np.random.default_rng([seed, 40, step])
        q = p
        if plain and ripe >= 1.0:
            q = replace(p, **plain)
        elif ripe > 0.0:
            # shallower lobes and a longer middle one, before they are gone
            q = replace(p, sinus=p.sinus + (0.84 - p.sinus) * ripe, basal_length=p.basal_length * (1.0 - 0.15 * ripe), lobe_width=p.lobe_width * (1.0 + 0.35 * ripe))
        out.append([_leaf(q, rng) for _ in range(count)])
    return out


def _leaf(p: FoliageParams, rng) -> TwigMesh:
    m, build = TwigMesh(), TwigBuilder(p, Stage(), rng)
    rand = rng.random()
    if p.leaf_type == "pinnate":
        build._pinnate(m, np.zeros(3), Z, X, p.leaf_length, rand)
    elif p.leaf_type == "fan":
        _hand(m, p, build, rng, rand)
    else:
        if p.leaf_type == "palmate":
            # no two leaves have the same lobes: some have five, the smaller ones three
            five = rng.random() < 0.65
            shape = palmate_leaf(5 if five else 3, p.lobe_spread * rng.uniform(0.9, 1.08) * (1.0 if five else 0.62), p.basal_length * rng.uniform(0.85, 1.12) * (1.0 if five else 1.12),
                                 p.sinus * rng.uniform(0.92, 1.08), p.lobe_width * rng.uniform(0.92, 1.1) * (1.0 if five else 1.15), 0, 0.0, p.tip_point, 0, 0.0, p.detail, rng)
        else:
            shape = outlines(p, rng, 1)[0]
        blade(m, shape, np.zeros(3), Z, X, p.leaf_length, rand, **build._relief())
    return m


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
def raceme(p: FoliageParams, length: float, stage: float, seed: int, variant: int) -> TwigMesh:
    """A hanging cluster of pea flowers. It opens from its base downward: ``stage`` 0 is a cone of buds, about 0.5 is full
    flower, and at 1 the last flowers at its tip are dropping."""
    rng = np.random.default_rng([seed, 41, variant])               # the same cluster at every stage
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
def rootlets(detail: str, seed: int, variant: int) -> TwigMesh:
    """A tuft of short brown rootlets that leave the stem on both sides and lie down on the support (toward -X)."""
    rng = np.random.default_rng([seed, 42, variant])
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


def pads(detail: str, seed: int, variant: int) -> TwigMesh:
    """A small tendril that leaves the stem to one side (+Y) and ends in branches with round pads pressed on the support."""
    rng = np.random.default_rng([seed, 43, variant])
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


__all__ = ["PART", "PETAL", "RIPENESS", "STAGES", "WING", "leaf_models", "pads", "raceme", "rootlets"]
