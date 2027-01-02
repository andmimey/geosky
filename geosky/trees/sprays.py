"""Needle sprays along the boughs of a conifer. Pure numpy.

The growth model stops at the branches. A conifer also carries fine side shoots all along the thin wood of its boughs, each a
flat spray of needles a hand or two long, and it keeps them for years after the shoot that bore them has lost its own needles.
Without them the crown is a shell of needles around bare poles. From the side that passes; seen from below or from within,
the sky comes through everywhere.

:func:`choose` says which pieces of wood carry sprays. Three things decide it: the age and thickness of the wood, how well the
bough has done (``spray_uneven``), and clumps of a meter or so with air between them (``spray_clumps``), which are what make a
crown read as boughs and not as an even fog. :func:`hang` says how each spray is turned.

Every random choice belongs to the piece of wood it is made for, so a spray keeps its place from one picture to the next.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .mesh import UP, TwigPoints
from .topology import unit_hash

#: what TwigPoints.kind says of a spray (0 to 2 are end twigs, side twigs and sleeves)
SPRAY = 3
#: how many sprays one piece of wood can carry, at most
MOST = 8
#: wood this young carries its full number of sprays; from there on they get fewer up to ``spray_years``
FULL = 0.25
#: sprays on each meter of young wood in ``far`` foliage of a species that has none of its own (pine)
FAR = 16.0


def _hash(keys, salt: int, seed: int) -> np.ndarray:
    """A lasting random number 0 to 1 for each key. Different salts give unrelated numbers."""
    return unit_hash(keys, (salt + 4099 * seed) * 1_000_003)


def _normal(keys, salt: int, seed: int) -> np.ndarray:
    return np.sqrt(-2.0 * np.log(np.maximum(_hash(keys, salt, seed), 1e-7))) * np.cos(2 * np.pi * _hash(keys, salt + 2048, seed))


def _unit(v) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _ids(sk) -> np.ndarray:
    return sk.uid if getattr(sk, "uid", None) is not None else np.arange(len(sk))


def _by_branch(sk, lot, start: float) -> np.ndarray:
    """A number for every node, handed down from branch to branch: ``lot(order, heads, above)`` makes that of the branches that
    begin at the nodes ``heads`` from that of the wood they grow on."""
    out = np.full(len(sk), start, np.float64)
    heads = np.nonzero((sk.head == np.arange(len(sk))) & (sk.parent >= 0))[0]
    for order in range(1, int(sk.order.max()) + 1):
        h = heads[sk.order[heads] == order]
        out[h] = lot(order, h, out[sk.head[sk.parent[h]]])
    return out[sk.head]


def fortune(sk, uneven: float, seed: int = 0) -> np.ndarray:
    """How much foliage each piece of wood carries against what it could: 0 for a bough that has lost it all, 1 for a good one, up to 1.5.

    Every bough has a lot of its own and so has every branch on it. Finer wood shares that of the branch it is on."""
    def lot(order, heads, above):
        if order > 2 or uneven <= 0.0:
            return above
        own = np.clip(1.0 - 0.25 * uneven + 0.5 * uneven * _normal(_ids(sk)[heads], 211, seed), 0.0, 1.5)
        return np.clip(above * (own if order == 1 else 0.35 + 0.65 * own), 0.0, 1.5)

    return _by_branch(sk, lot, 1.0)


def tones(sk, node: np.ndarray, rand: np.ndarray, seed: int = 0) -> np.ndarray:
    """The tone of the twigs on the nodes ``node``, from -1 (darker and bluer) to 1 (paler and yellower): a part of it belongs
    to the tree, a part to the bough and a part to the twig, which has the random number ``rand``."""
    bough = _by_branch(sk, lambda order, heads, above: _normal(_ids(sk)[heads], 271, seed) if order == 1 else above, 0.0)
    return np.clip(0.30 * (2.0 * _hash(np.array([seed]), 277, 0) - 1.0) + 0.30 * bough[node] + 1.1 * ((np.asarray(rand) * 31.7) % 1.0 - 0.5), -1.0, 1.0)


def clumps(points: np.ndarray, size: float, seed: int = 0) -> np.ndarray:
    """Smooth chance numbers in space, 0 to 1, in lumps about ``size`` meters across and two thirds as high."""
    q = points / [size, size, size / 1.5]
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3.0 - 2.0 * f)
    out = np.zeros(len(points))
    for corner in np.ndindex(2, 2, 2):
        cell = i + np.array(corner)
        w = np.prod(np.where(corner, f, 1.0 - f), axis=1)
        out += w * _hash(cell[:, 0] * 73_856_093 ^ cell[:, 1] * 19_349_663 ^ cell[:, 2] * 83_492_791, 223, seed)
    return out


def choose(sk, p, seed: int = 0, young: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``(node, slot)`` of every spray: the piece of wood it hangs on, which ends at that node, and which of its sprays it is.

    ``p`` has the spray parameters of FoliageParams. ``young`` counts the wood that still has needles of its own as well."""
    age = sk.year - sk.birth
    wood = (sk.radius < p.spray_wood) & (sk.tip != 2) & (sk.parent >= 0) & (age <= p.spray_years) & (young | (age > sk.leaf_years))
    at = np.nonzero(wood)[0]
    if p.sprays <= 0.0 or not len(at):
        return at[:0], at[:0]
    luck = fortune(sk, p.spray_uneven, seed)[at]
    if p.spray_clumps > 0.0:
        luck = luck * np.clip((clumps(sk.pos[at] - sk.origin, p.spray_clumps, seed) - 0.38) / 0.16, 0.0, 1.0)
    length = np.linalg.norm(sk.pos[at] - sk.pos[sk.parent[at]], axis=1)
    many = p.sprays * length * np.minimum(luck, 1.0) * np.clip((1.0 - age[at] / (p.spray_years + 1.0)) / (1.0 - FULL), 0.0, 1.0)
    count = np.minimum(np.floor(many + _hash(_ids(sk)[at], 227, seed)).astype(np.int64), MOST)
    node = np.repeat(at, count)
    return node, np.arange(len(node)) - np.repeat(np.cumsum(count) - count, count)


def hang(sk, node: np.ndarray, slot: np.ndarray, p, seed: int = 0) -> dict:
    """Place, direction, upper side and size of sprays: out to both sides of the wood in turn, with the upper side to the sky."""
    wood = _ids(sk)[node]
    key = wood * MOST + slot

    def three(salt):
        return np.stack([_normal(key, salt + k, seed) for k in range(3)], axis=1)

    h = _unit(sk.heading[node].astype(float))
    foot = sk.pos[sk.parent[node]]
    place = foot + (sk.pos[node] - foot) * _hash(key, 229, seed)[:, None]
    # wood that points up has no two sides: its sprays stand out all around
    level = np.cross(UP, h)
    steep = np.linalg.norm(level, axis=1, keepdims=True) < 0.35
    across = _unit(np.where(steep, np.cross(three(233), h), level))
    angle = np.radians(p.side_angle + 13.0 * _normal(key, 239, seed))[:, None]
    side = np.where((slot + (_hash(wood, 241, seed) < 0.5)) % 2, 1.0, -1.0)[:, None]
    forward = _unit(np.cos(angle) * h + np.sin(angle) * across * side + 0.16 * three(251))
    up = UP + 0.33 * three(257)
    up = _unit(up - (up * forward).sum(1, keepdims=True) * forward)
    return {"position": place, "forward": forward, "up": up, "scale": np.clip(1.0 + 0.25 * _normal(key, 263, seed), 0.5, 1.5), "rand": _hash(key, 269, seed)}


def standing(sk, p, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``(node, slot)`` of all sprays to draw. In ``far`` foliage they also stand for the needles of the young wood."""
    if p.detail != "far":
        return choose(sk, p, seed)
    if p.sprays > 0.0:
        return choose(sk, p, seed, young=True)
    every = dataclasses.replace(p, sprays=FAR, spray_uneven=0.0, spray_clumps=0.0, spray_years=4.0 * sk.leaf_years + 4.0, spray_wood=1.0)
    node, slot = choose(sk, every, seed, young=True)
    keep = sk.year - sk.birth[node] <= sk.leaf_years
    return node[keep], slot[keep]


def add(points: TwigPoints, sk, p, seed: int = 0) -> TwigPoints:
    """The twigs of a tree, ``points``, with its sprays. ``far`` foliage keeps only the end twigs besides."""
    node, slot = standing(sk, p, seed)
    if p.detail == "far":
        points = points.part(points.kind == 0)
        points.scale = points.scale / 0.8
    own = hang(sk, node, slot, p, seed)
    own["scale"] = own["scale"] * p.scale
    own.update(kind=np.full(len(node), SPRAY, np.int8), light=sk.light[node], length=np.zeros(len(node)), node=node)
    return TwigPoints(**{k: np.concatenate([getattr(points, k), own[k]]) for k in TwigPoints.__dataclass_fields__})


def shades(points: TwigPoints, sk, p, seed: int = 0) -> dict:
    """What the leaf shader reads of each twig besides its light: its tone and how far it has died."""
    spray, dry = points.kind == SPRAY, np.zeros(len(points))
    dry[spray] = dying(points.rand[spray], points.light[spray], p.dying)
    return {"gs_tone": tones(sk, points.node, points.rand, seed), "gs_dry": dry}


def dying(rand: np.ndarray, light: np.ndarray, share: float) -> np.ndarray:
    """How far each spray is gone, 0 green to 1 brown, for a ``share`` of them in all. Those in deep shade go first."""
    if share <= 0.0:
        return np.zeros(len(rand))
    dark = np.clip(1.6 - 2.0 * np.asarray(light, float), 0.3, 1.6)
    limit = share * dark / max(float(np.mean(dark)), 1e-9) if len(dark) else share
    lot = (np.asarray(rand) * 7.13) % 1.0
    return np.clip((limit - lot) / np.maximum(0.4 * limit, 1e-9), 0.0, 1.0)
