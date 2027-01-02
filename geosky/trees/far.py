"""All the foliage of a tree as one mesh of plain blades, for trees that stand some way off (``detail`` "far"). Pure numpy.

From twenty meters a needle is far below a pixel, and a leaf is a few of them. What counts there is how much light a crown stops,
and where. So a conifer's spray becomes seven blades, and a broad leaf becomes one: two triangles each. All of a tree's are one
mesh, which its copies share, so a wood of thousands costs what its few dozen different trees cost.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .leaf_parts import LEAF
from .leaf_twigs import TwigBuilder
from .mesh import MeshData, TwigPoints

#: blades of a conifer's spray
BLADES = 7
#: how many different sprays there are
MODELS = 24
#: leaves a tree is drawn with at most; if it has more, some are left out and the others grow by as much area
MOST = 300_000
#: corners of a blade in the coordinates of the leaf shader: distance from the middle line and along it
SPRAY_UV = np.array([[0.0, 0.0], [0.45, 0.5], [0.0, 1.0], [-0.45, 0.5]], np.float32)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def spray_model(p, rng) -> np.ndarray:
    """One spray along +Z with its upper side to +X, for a length of 1: blades as kites of four points."""
    width = 1.35 * p.needle_length * np.sin(np.radians(p.needle_angle)) / p.spray_length if p.leaf_type != "scale" else 0.07
    flat = p.leaf_type not in ("bundle", "tuft")          # the brushes of a pine and a larch stand out on all sides, and are thin
    width *= 1.0 if flat else 0.42

    def kite(at, d, length, w):
        across = _unit(np.cross(d, np.array([1.0, 0.0, 0.0]) if flat else rng.normal(size=3)))
        across = across + np.array([rng.normal(0, 0.25), 0.0, 0.0])
        mid = at + d * length * rng.uniform(0.35, 0.55)
        return [at, mid + across * w / 2, at + d * length - np.array([0.05 * length, 0.0, 0.0]), mid - across * w / 2]

    out = [kite(np.zeros(3), np.array([0.0, 0.0, 1.0]), 1.0, width)]
    for i in range(BLADES - 1):
        t = (i + 0.7) / BLADES
        a = np.radians(rng.uniform(38, 58))
        turn = np.pi / 2 * (1 if i % 2 else -1) + rng.normal(0, 0.12) if flat else i * 2.39996 + rng.normal(0, 0.3)
        d = _unit(np.array([np.cos(turn) * np.sin(a) - 0.10 * flat, np.sin(turn) * np.sin(a), np.cos(a)]))
        out.append(kite(np.array([0.0, 0.0, 0.9 * t]), d, rng.uniform(0.45, 0.75) * (1.05 - 0.55 * t), width * rng.uniform(0.75, 1.15)))
    return np.array(out)


def _mesh(corners: np.ndarray, uv: np.ndarray, edge: np.ndarray, rand: np.ndarray, each: dict) -> MeshData:
    """Blades as a mesh. ``each`` holds numbers for the shader, one for every blade."""
    n = len(corners)
    attributes = {k: np.repeat(np.asarray(v), 4).astype(np.float32) for k, v in {**each, "lf_rand": rand}.items()}
    attributes["lf_edge"] = edge.astype(np.float32)
    return MeshData(corners.reshape(-1, 3), np.arange(n * 4), np.arange(n) * 4, np.full(n, 4), uv.astype(np.float32), attributes)


def sprays(points: TwigPoints, p, seed: int = 0, shade: dict | None = None, share: float = 1.0) -> MeshData:
    """The twigs ``points`` of a conifer. ``shade`` has more numbers for the shader, one for each twig (see sprays.shades).
    ``share`` is the part of the needles that are on the tree, for a larch."""
    rng = np.random.default_rng([seed, 41])
    shade = shade or {}
    if share < 1.0:
        keep = (points.rand * 61.7) % 1.0 < share
        points, shade = points.part(keep), {k: v[keep] for k, v in shade.items()}
    models = np.array([spray_model(p, rng) for _ in range(MODELS)])               # (model, blade, corner, axis)
    n, per = len(points.position), BLADES * 4
    size = points.scale * p.spray_length
    local = models[(points.rand * 7919.0 % 1.0 * MODELS).astype(np.int64)].reshape(n, per, 3) * size[:, None, None]
    local[:, :, 1] *= np.where(points.rand * 104729.0 % 1.0 < 0.5, 1.0, -1.0)[:, None]
    # the outer end of a spray hangs, and the spray stays as long as it was
    along = np.maximum(local[:, :, 2], 0.0)
    bend = np.arctan(p.droop * along / np.maximum(size, 1e-9)[:, None])
    local[:, :, 2] = np.where(along > 0.0, along * np.cos(bend), local[:, :, 2])
    world = np.einsum("nij,nkj->nki", points.matrices(), local) + points.position[:, None]
    world[:, :, 2] -= along * np.sin(bend)
    each = {k: np.repeat(v, BLADES) for k, v in {"gs_light": points.light, "gs_rand": points.rand, **shade}.items()}
    blades = n * BLADES
    return _mesh(world.reshape(-1, 4, 3), np.tile(SPRAY_UV, (blades, 1)), np.zeros(blades * 4), rng.random(blades), each)


def leaf_models(p, stage, seed: int = 0) -> dict:
    """The twigs of a broad-leaved tree with every leaf as one blade: for each kind of twig (0 end, 1 side) a list of
    ``(corners (leaves, 4, 3), a number for each leaf, width over length)``."""
    out, p = {}, replace(p, detail="low")
    for kind, make in ((0, "end_twig"), (1, "side_twig")):
        out[kind] = []
        for i in range(p.variants):
            twig = getattr(TwigBuilder(p, stage, np.random.default_rng([seed, kind, i, 53])), make)(i)
            data, kites, rand, slim = twig.arrays(), [], [], []
            tris = data["tris"][(data["mat"] == LEAF) & np.any(np.abs(data["uv"]) > 1e-9, axis=(1, 2))]      # stalks lie at (0, 0)
            # the leaflets of one leaf have random numbers of their own
            of, which = np.unique(np.column_stack((data["leaf"][tris[:, 0]], data["rand"][tris[:, 0]])), axis=0, return_inverse=True)
            which = which.ravel()
            a, b, c = (data["verts"][tris[:, n]] for n in range(3))
            area = np.bincount(which, 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1), len(of))
            for k, (number, lot) in enumerate(of):
                v = data["verts"][np.unique(tris[which == k])]
                if number < 0 or len(v) < 3:
                    continue
                foot = v[np.linalg.norm(v - twig.leaves[int(number)][0], axis=1).argmin()]
                tip = v[np.linalg.norm(v - foot, axis=1).argmax()]
                way = _unit(tip - foot)
                off = v - foot - ((v - foot) @ way)[:, None] * way
                across = np.linalg.svd(off - off.mean(0), full_matrices=False)[2][0]
                half = area[k] / max(np.linalg.norm(tip - foot), 1e-9)          # as wide as it takes to have the area of the leaf
                middle = 0.5 * (foot + tip) + off.mean(0)
                kites.append([foot, middle + half * across, tip, middle - half * across])
                rand.append(lot)
                slim.append(half / max(np.linalg.norm(tip - foot), 1e-9))
            out[kind].append((np.array(kites).reshape(-1, 4, 3), np.array(rand), np.array(slim)))
    return out


def leaves(points: TwigPoints, models: dict, seed: int = 0) -> MeshData:
    """The leaves of the twigs ``points`` of a broad-leaved tree."""
    rng = np.random.default_rng([seed, 43])
    corners, rand, slim, twig = [], [], [], []
    frames = points.matrices()
    for kind, variants in models.items():
        mine = np.nonzero(points.kind == kind)[0]
        which = np.minimum((points.rand[mine] * 7919.0 % 1.0 * len(variants)).astype(np.int64), len(variants) - 1)
        for i, (kites, lot, width) in enumerate(variants):
            at = mine[which == i]
            if not len(at) or not len(kites):
                continue
            world = np.einsum("nij,lcj->nlci", frames[at], kites) * points.scale[at, None, None, None] + points.position[at, None, None]
            corners.append(world.reshape(-1, 4, 3))
            rand.append(np.tile(lot, len(at)))
            slim.append(np.tile(width, len(at)))
            twig.append(np.repeat(at, len(kites)))
    if not corners:
        return _mesh(np.zeros((0, 4, 3)), np.zeros((0, 2)), np.zeros(0), np.zeros(0), {"gs_light": np.zeros(0), "gs_rand": np.zeros(0)})
    corners, rand, slim, twig = (np.concatenate(v) for v in (corners, rand, slim, twig))
    if len(corners) > MOST:
        keep = np.sort(rng.choice(len(corners), MOST, replace=False))
        grown = (len(corners) / MOST) ** 0.5
        corners, rand, slim, twig = corners[keep], rand[keep], slim[keep], twig[keep]
        corners = corners[:, :1] + grown * (corners - corners[:, :1])
    n = len(corners)
    uv = np.zeros((n, 4, 2))
    uv[:, 0, 1], uv[:, 2, 1], uv[:, 1, 1], uv[:, 3, 1] = 0.02, 1.0, 0.48, 0.48    # (0, 0) is a stalk
    uv[:, 1, 0], uv[:, 3, 0] = slim, -slim
    return _mesh(corners, uv.reshape(-1, 2), np.tile([0.0, 1.0, 0.6, 1.0], n), rand, {"gs_light": points.light[twig], "gs_rand": points.rand[twig]})


def foliage(sk, res: dict, season="summer", seed: int = 0) -> MeshData | None:
    """All the foliage of a grown tree without Blender, as the scene shows it from afar. None for a bare tree. ``season`` is a word."""
    from . import foliage as fol, sprays as own
    from .mesh import twig_points

    _, p = fol._resolve({**res["foliage"], "detail": "far"})
    stage, needles = fol.season_stage(p, season), p.leaf_type in fol.NEEDLE_TYPES
    if stage.leaf_share <= 0.0 or stage.leaf_scale <= 0.0:
        return None
    points = twig_points(sk, side_density=p.side_density, sleeves=needles, seed=seed, side_angle=p.side_angle, level=p.level,
                         phyllotaxis=res["params"].phyllotaxis, short_shoots=p.short_shoots, short_shoot_wood=p.short_shoot_wood)
    points.scale = points.scale * p.scale
    if needles:
        return sprays(own.add(points, sk, p, seed), p, seed, share=stage.leaf_share)
    return leaves(points, leaf_models(p, stage, seed), seed)
