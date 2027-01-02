"""A whole wood as one entry of a spec: where its trees stand, how each has fared among the others, and where light gets in. Pure numpy.

Trees scattered evenly with the same chances for each come out as so many copies of one success, and read as a plantation. In a
wood the trees have sorted themselves. A few dominate and have most of the room, most hold their place, and some hang on thin in
the shade of the rest. :func:`plan` gives every place a rank, and the rank sets the room, the height and the girth of its tree.

Thousands of trees cannot be grown one by one. A few dozen are, each crowded as its rank asks (crowded.py), and the wood is
made of them, turned and sized differently at every place. The few a camera stands next to are drawn in full, with the relief of their bark. What
grows once stays grown if the spec names a folder for it (``keep_trees``), wherever the trees of the wood then stand.
wood_build.py draws it, and sunlight.py shows where the sun gets in without Blender.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..ground.terrain_noise import fbm2, hash2
from ..paramset import P, ParamSet
from ..spacing import keep_apart
from . import crowded

#: what a glade may say
GLADE = {"at", "radius", "length", "width", "bearing"}
#: what trees of the wood may be told besides what the wood gives them
TREE = {"params", "mesh", "bark", "foliage"}


@dataclass
class WoodParams(ParamSet):
    """A wood: its trees, its openings, and what stands under it."""

    # ------------------------------------------------------------------ trees
    species: dict | None = P(None, doc="Which trees it is made of, with their shares, as {\"beech\": 3, \"english_oak\": 1}. One species name is enough for a pure wood.", group="trees")
    age: float = P(90.0, 5.0, 400.0, "Age of the tallest trees in years. With it come height and girth: 40 is a pole wood, 90 a grown one, 130 a tall one.", "trees")
    age_spread: float = P(0.22, 0.0, 0.9, "Share by which the weakest trees are younger than the tallest. 0 for a planted wood of one age, 0.5 and more for an old one that renews itself.", "trees")
    unequal: float = P(1.0, 0.0, 1.0, "How far the trees have sorted themselves into tall and suppressed ones. 1 is a natural wood with great trees and thin ones side by side; 0 makes them all alike, as in a young plantation.", "trees")
    spacing: float = P(6.5, 1.0, 40.0, "Distance in meters between two trees of middle rank. A tall one takes more room and a weak one less. 4 is a dense dark wood, 6.5 a tall one, 10 an open one.", "trees")
    crown: float = P(1.0, 0.3, 3.0, "Width of the crowns compared with the room that each tree has. 1 lets them just touch. 1.7 makes them reach into each other and closes the roof; 0.7 leaves channels of sky between them.", "trees")
    sources: int = P(24, 1, 96, "How many different trees are grown. All others repeat them, turned and sized differently. Fewer are faster and look alike sooner; under 12 you find twins in the picture.", "trees")
    tree: dict | None = P(None, doc="What every tree of the wood gets besides, as in an entry of ``trees``: {\"params\": {...}, \"bark\": ..., \"foliage\": {...}, \"mesh\": {...}}.", group="trees")
    # ------------------------------------------------------------------ place
    center: list | None = P(None, doc="Middle of the wood, [x, y]. Empty: where the first camera stands.", group="place")
    reach: float = P(250.0, 10.0, 1500.0, "The wood reaches this far from its middle, in meters. In a level view between the trunks sky shows under the crowns until trunks close the view: take 60 times the spacing for that, or let the land rise behind (``rim`` of the terrain).", "place")
    trunks: list = P([], doc="Trees at places of your own, as [x, y] or [x, y, rank] with the rank 1 for the tallest down to 0. Place the three or four trunks that make the picture and let the wood fill in around them.", group="place")
    clear: float = P(4.0, 0.0, 60.0, "No tree stands nearer to a camera than this, in meters, except those of ``trunks``, and no small one nearer than 1.4 times this.", "place")
    near: float = P(15.0, 0.0, 80.0, "Trees up to this distance from a camera are drawn in full, with single needles or leaves and the relief of their bark. Each costs as much as a tree of its own.", "place")
    relief: float = P(7.0, 0.0, 30.0, "Height in meters up to which the bark of those near trees stands out in real relief. 0 for painted bark.", "place")
    # ------------------------------------------------------------------ light
    glades: list = P([], doc="Openings where trees came down: round ones, {\"at\": [x, y], \"radius\": 9}, or lanes, {\"at\": [x, y], \"length\": 70, \"width\": 11, \"bearing\": 20}, which begin at ``at``. A bearing of \"sun\" runs toward the sun. A round hole lets no sun to the ground when the sun is low, as the next crowns shade it; a lane does.", group="light")
    gaps: float = P(0.1, 0.0, 0.3, "Share of the ground that lies open because a tree or two came down there. They let daylight in from above, so that the floor and the trunks show, and small trees come up in them. 0.1 is an ordinary wood, 0.25 an old one full of light. 0 is a closed roof, and under dark conifers that is night.", "light")
    sun_lanes: int = P(0, 0, 9, "Lanes toward the sun that open by themselves ahead of the first camera, some 50 m off and 60 to 90 m long, one beside the other. They are what makes shafts of light in mist, with the sun 20 to 40 degrees high and the camera looking toward it. 5 fill a wide view. Look with ``geosky light`` where the sun gets in.", "light")
    sun_lane_width: float = P(10.5, 1.0, 60.0, "Width of those lanes in meters. In a wood 45 m tall 10 gives separate shafts and 13 a broad glow; the taller and denser the wood, the wider.", "light")
    # ------------------------------------------------------------------ under it
    understory: float = P(0.5, 0.0, 12.0, "Small trees under the tall ones on each 100 square meters. 0 in a dark spruce wood, 0.5 here and there, 3 a thicket.", "understory")
    understory_species: dict | None = P(None, doc="Which, with their shares. Empty: young trees of the wood's own species.", group="understory")
    understory_height: float = P(5.0, 0.5, 15.0, "About how tall the tallest of them are, in meters.", "understory")
    floor: str | None = P(None, doc="The preset of ``floor`` that lies under the wood when the spec names no floor and no grass.", group="understory")


PRESETS: dict[str, dict] = {
    "redwood": {
        "description": "Tall coast redwoods with straight furrowed trunks, no branches on the lower half, young redwoods and slender maples below.",
        "environments": ["forest", "coast"],
        "species": {"coast_redwood": 1}, "age": 125, "age_spread": 0.3, "spacing": 6.6, "crown": 0.85, "gaps": 0.15, "understory": 0.6, "understory_species": {"coast_redwood": 2, "japanese_maple": 1}, "floor": "redwood",
    },
    "spruce": {
        "description": "A dense, dark wood of Norway spruce with some fir: thin trunks close together, moss below.",
        "environments": ["forest", "mountain"],
        "species": {"norway_spruce": 5, "silver_fir": 1}, "age": 80, "spacing": 4.6, "understory": 0.4, "understory_species": {"norway_spruce": 2, "rowan": 1}, "understory_height": 4.0,
        "floor": "mossy",
    },
    "pine": {
        "description": "An open wood of Scots pine on bare orange trunks, birch between them, light down to the ground.",
        "environments": ["forest", "coast"],
        "species": {"scots_pine": 6, "silver_birch": 1}, "age": 90, "spacing": 6.5, "crown": 0.9, "understory": 1.0, "understory_species": {"silver_birch": 1, "rowan": 1}, "floor": "needles",
    },
    "beech": {
        "description": "A hall of beeches: smooth gray trunks, a closed roof of leaves, almost nothing below.",
        "environments": ["forest"],
        "species": {"beech": 1}, "age": 110, "spacing": 7.5, "crown": 1.2, "understory": 0.3, "floor": "beech_wood",
    },
    "mixed": {
        "description": "An old broad-leaved wood of oak, beech and hornbeam of all ages, with a good deal growing below.",
        "environments": ["forest"],
        "species": {"english_oak": 3, "beech": 3, "hornbeam": 2, "silver_birch": 1}, "age": 110, "age_spread": 0.5, "spacing": 7.0, "crown": 1.1, "gaps": 0.13, "understory": 1.5,
        "understory_species": {"beech": 2, "hornbeam": 2, "rowan": 1}, "floor": "leaf_litter",
    },
}


def resolve(spec: dict | str | bool) -> WoodParams:
    """Parameters for a spec such as ``{"preset": "beech", "spacing": 9}``. Without a name it is the mixed wood."""
    from .. import environments
    from . import species as kinds

    spec = {"preset": spec} if isinstance(spec, str) else {} if spec is True else dict(spec)
    name = spec.pop("preset", "mixed")
    if name not in PRESETS:
        raise ValueError(f"unknown wood preset {name!r}; known: {', '.join(PRESETS)}")
    for key in ("species", "understory_species"):
        if isinstance(spec.get(key), str):
            spec[key] = {spec[key]: 1}
    p = WoodParams.from_dict({**environments.values(PRESETS[name]), **spec})
    p.tree = dict(p.tree or {})
    for species in [*p.species, *(p.understory_species or {})]:
        kinds.get(species)                                       # a wrong name stops here
    for n, glade in enumerate(p.glades):
        round_, long = "radius" in glade, "length" in glade
        if "at" not in glade or round_ == long or set(glade) - GLADE:
            raise ValueError(f"wood.glades.{n} is a round one, {{\"at\": [x, y], \"radius\": m}}, or a lane, {{\"at\": [x, y], \"length\": m, \"width\": m, \"bearing\": degrees or \"sun\"}}")
    if unknown := set(p.tree) - TREE:
        raise ValueError(f"wood.tree: unknown {sorted(unknown)}; known: {', '.join(sorted(TREE))}")
    return p


# --------------------------------------------------------------------------------- where the trees stand

@dataclass
class Places:
    """The trees of a wood, one row each: where it stands, which grown tree it repeats, and how that is turned and sized."""

    x: np.ndarray
    y: np.ndarray
    model: np.ndarray                 # index of the grown tree
    rank: np.ndarray
    turn: np.ndarray                  # radians about the vertical
    lean: np.ndarray                  # (N, 2) radians about the axes of the ground
    size: np.ndarray
    near: np.ndarray                  # drawn in full
    under: np.ndarray                 # of the understory

    def __len__(self) -> int:
        return len(self.x)


@dataclass
class Wood:
    """A planned wood: ``models`` are the trees to grow, as tree entries of a spec, and ``places`` is where they are repeated."""

    params: WoodParams
    models: list
    places: Places
    openings: list
    notes: list


def _rank_of(u: np.ndarray, unequal: float) -> np.ndarray:
    """Ranks for even random numbers: many trees in the middle and above it, a tail of suppressed ones."""
    spread = np.sort(np.random.default_rng(5).beta(1.8, 1.3, 20001))
    return np.clip(0.6 + unequal * (np.interp(u, np.linspace(0.0, 1.0, len(spread)), spread) - 0.6), 0.05, 1.0)


def outside(x, y, opening: tuple) -> np.ndarray:
    """Distance of places from the edge of an opening (x, y, x and y of its other end, half its width), negative inside it."""
    u, v, u2, v2, half = opening
    dx, dy = u2 - u, v2 - v
    t = np.clip(((x - u) * dx + (y - v) * dy) / max(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
    return np.hypot(x - u - t * dx, y - v - t * dy) - half


def openings(p: WoodParams, eye=(0.0, 0.0), sun_azimuth: float = 180.0) -> list[tuple]:
    """Every opening of the wood as (x, y, x and y of the other end, half the width)."""
    out = []
    for g in p.glades:
        x, y = (float(v) for v in g["at"][:2])
        if "radius" in g:
            out.append((x, y, x, y, float(g["radius"])))
            continue
        asked = g.get("bearing", "sun")
        a = math.radians(sun_azimuth if asked == "sun" else float(asked))
        half, long = 0.5 * float(g.get("width", p.sun_lane_width)), float(g["length"])
        long = max(long - 2.0 * half, 0.1)                       # both ends are round
        x, y = x + half * math.sin(a), y + half * math.cos(a)
        out.append((x, y, x + long * math.sin(a), y + long * math.cos(a), half))
    a = math.radians(sun_azimuth)
    for n in range(p.sun_lanes):
        side = (n + 1) // 2 * (1 if n % 2 == 0 else -1)          # the first right ahead, the next to its left and right in turn
        right = 2.2 + side * (15.5 + 0.6 * abs(side))
        start, long = 52.0 + 9.0 * (abs(side) ** 1.2) * (1.0 if side > 0 else 0.7), 80.0 if side == 0 else 62.0
        half = 0.5 * p.sun_lane_width * (1.0 if side == 0 else 1.1)
        x, y = eye[0] + right * math.cos(a) + start * math.sin(a), eye[1] - right * math.sin(a) + start * math.cos(a)
        out.append((x, y, x + long * math.sin(a), y + long * math.cos(a), half))
    return out


def fallen(x, y, p: WoodParams, seed: int) -> np.ndarray:
    """True in the gaps of the wood: round ones with the room of one to four trees, each in its own place on a lattice."""
    if p.gaps <= 0.0:
        return np.zeros(len(x), bool)
    cell = 4.2 * p.spacing
    i, j, out = np.floor(x / cell).astype(np.int64), np.floor(y / cell).astype(np.int64), np.zeros(len(x), bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            a, b = i + di, j + dj
            wide = p.spacing * (0.95 + 1.0 * hash2(a, b, seed, 90) ** 2)
            there = hash2(a, b, seed, 91) < p.gaps * cell ** 2 / (math.pi * 1.33 ** 2 * p.spacing ** 2)
            out |= there & (np.hypot(x - (a + hash2(a, b, seed, 92)) * cell, y - (b + hash2(a, b, seed, 93)) * cell) < wide)
    return out


def _cells(center, reach: float, cell: float, seed: int, salt: int):
    """One place in every cell of a lattice within ``reach``, in an order that belongs to the cells: their numbers i, j and x, y."""
    lo, hi = (np.floor((np.asarray(center, float) + sign * reach) / cell).astype(np.int64) for sign in (-1, 1))
    i, j = (v.ravel() for v in np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)))
    x, y = (i + hash2(i, j, seed, salt)) * cell, (j + hash2(i, j, seed, salt + 1)) * cell
    order = np.argsort(hash2(i, j, seed, salt + 2), kind="stable")
    order = order[np.hypot(x - center[0], y - center[1])[order] < reach]
    return i[order], j[order], x[order], y[order]


def stand(p: WoodParams, center, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Places and ranks of the tall trees, before any is taken out for a glade or a camera: x, y, rank, those of ``trunks`` first."""
    given = np.array([[t[0], t[1], t[2] if len(t) > 2 else 0.85] for t in p.trunks], float).reshape(-1, 3)
    i, j, x, y = _cells(center, p.reach, p.spacing / 3.0, seed, 60)
    rank = _rank_of(hash2(i, j, seed, 63), p.unequal)
    room, own = p.spacing * (0.66 + 0.6 * rank), p.spacing * (0.66 + 0.6 * given[:, 2])
    kept = keep_apart(np.column_stack([x, y]), room, given[:, :2], own)
    return tuple(np.concatenate([given[:, n], v[kept]]) for n, v in enumerate((x, y, rank)))


def _shares(named: dict) -> tuple[list, np.ndarray]:
    names = [k for k, w in named.items() if w > 0]
    share = np.array([float(named[k]) for k in names])
    return names, share / share.sum()


def models_of(p: WoodParams, seed: int) -> tuple[list, list, list]:
    """The trees to grow, as tree entries: those of the wood in order of rank within each species, then those under it. Also the species of
    each and its rank."""
    from . import species as kinds

    out, whose, ranks = [], [], []
    names, share = _shares(p.species)
    for k, (name, part) in enumerate(zip(names, share)):
        own = kinds.get(name)["params"]
        count = max(int(round(p.sources * part)), 1 if p.sources < 2 * len(names) else 2)
        for n, rank in enumerate(_rank_of((np.arange(count) + 0.5) / count, p.unequal)):
            rng = np.random.default_rng([seed, 77, k, n])
            age = max(round(p.age * (1.0 - p.age_spread * (1.0 - float(np.clip(rank + rng.normal(0, 0.16), 0.0, 1.0))))), 4)
            grown = crowded.params(own, age, rank, p.spacing)
            single = {"reach": round(grown["reach"] * p.crown * float(rng.uniform(0.88, 1.12)), 2), "max_height": round(grown["max_height"] * float(rng.uniform(0.96, 1.04)), 1),
                      "lean": round(float(abs(rng.normal(0, 1.6))), 1), "lean_azimuth": round(float(rng.uniform(0, 360))),
                      "irregularity": round(float(max(own.get("irregularity", 0.25), 0.4) + rng.uniform(0.0, 0.3)), 2)}
            out.append(_entry(p, name, f"wood_{name}_{n + 1}", age, seed * 1000 + 100 * k + n, rank, {"grown_in": "forest", "room": p.spacing}, single))
            whose.append(name)
            ranks.append(float(rank))
    if p.understory > 0.0:
        names, share = _shares(p.understory_species or p.species)
        for k, (name, part) in enumerate(zip(names, share)):
            own = kinds.get(name)["params"]
            count = max(int(round(8 * part)), 2)
            for n in range(count):
                rng = np.random.default_rng([seed, 78, k, n])
                age, young = crowded.sapling(own, p.understory_height * (0.45 + 0.55 * (n + 1) / count), rng)
                out.append(_entry(p, name, f"under_{name}_{n + 1}", age, seed * 1000 + 700 + 20 * k + n, 0.0, {}, young))
                whose.append(name)
                ranks.append(-1.0)
    return out, whose, ranks


def _entry(p: WoodParams, name: str, title: str, age, seed: int, rank: float, how: dict, own: dict) -> dict:
    # every tree grows by itself at the same spot, so that it can be kept and found again wherever it then stands
    more = {k: v for k, v in p.tree.items() if k != "params"}
    return {"species": name, "name": title, "age": int(age), "seed": int(seed), "rank": round(float(rank), 3), "alone": True, "position": [0.0, 0.0], **how,
            "params": {**own, **p.tree.get("params", {})}, **more}


def plan(spec, seed: int = 1, eyes=((0.0, 0.0),), sun_azimuth: float = 180.0, inside=None) -> Wood:
    """Lay out a wood. ``eyes`` are where the cameras stand, ``inside(x, y)`` says where trees can stand at all.

    Glades and cameras take trees out of a wood that is otherwise the same: the others stay where they are."""
    p = spec if isinstance(spec, WoodParams) else resolve(spec)
    eyes = np.array([e[:2] for e in eyes], float).reshape(-1, 2)
    first = tuple(eyes[0]) if len(eyes) else (0.0, 0.0)
    center = tuple(float(v) for v in p.center[:2]) if p.center is not None else first
    notes, holes = list(getattr(p, "notes", [])), openings(p, first, sun_azimuth)
    models, whose, ranks = models_of(p, seed)
    whose, ranks = np.array(whose), np.array(ranks)

    x, y, rank = stand(p, center, seed)
    given = np.arange(len(x)) < len(p.trunks)
    i, j = np.floor(x * 64.0).astype(np.int64), np.floor(y * 64.0).astype(np.int64)
    draw = lambda n: hash2(i, j, seed, n)  # noqa: E731
    names, share = _shares(p.species)
    kind = np.minimum(np.searchsorted(np.cumsum(share), draw(70)), len(names) - 1)
    model = np.zeros(len(x), np.int64)
    for k, name in enumerate(names):
        mine, own = kind == k, np.nonzero((whose == name) & (ranks >= 0.0))[0]
        # one near its own rank, and not always the nearest
        at = np.searchsorted(ranks[own], rank[mine]) + np.round(2.6 * (draw(71)[mine] - 0.5)).astype(np.int64)
        model[mine] = own[np.clip(at, 0, len(own) - 1)]
    tall = _places(x, y, model, rank, draw, 0.0, (0.88, 1.12))
    keep = _free(x, y, eyes, p.clear, holes) & ~fallen(x, y, p, seed)
    if inside is not None and len(x):
        keep &= np.asarray(inside(x, y), bool)
    tall = _part(tall, keep | given)

    small = _understory(p, center, seed, whose, ranks, tall, eyes, holes, inside) if p.understory > 0.0 else None
    places = tall if small is None else Places(*(np.concatenate([getattr(tall, f), getattr(small, f)]) for f in Places.__dataclass_fields__))
    away = np.min(np.hypot(places.x[:, None] - eyes[None, :, 0], places.y[:, None] - eyes[None, :, 1]), axis=1, initial=np.inf) if len(eyes) else np.full(len(places), np.inf)
    places.near = away < p.near
    if not len(tall):
        notes.append("the wood has no trees: its reach lies in water, off the land or in a glade")
    return Wood(p, models, places, holes, notes)


def _free(x, y, eyes, clear: float, holes: list) -> np.ndarray:
    keep = np.ones(len(x), bool)
    for ex, ey in eyes:
        keep &= np.hypot(x - ex, y - ey) >= clear
    for hole in holes:
        keep &= outside(x, y, hole) >= 0.0
    return keep


def _places(x, y, model, rank, draw, tilt: float, sizes: tuple) -> Places:
    lean = np.column_stack([np.sqrt(-2.0 * np.log(np.maximum(draw(n), 1e-6))) * np.cos(2.0 * np.pi * draw(n + 1)) for n in (72, 74)])
    return Places(x, y, model, rank, 2.0 * np.pi * draw(76), (0.012 + tilt) * lean, sizes[0] + (sizes[1] - sizes[0]) * draw(77), np.zeros(len(x), bool), np.full(len(x), bool(tilt)))


def _part(places: Places, keep: np.ndarray) -> Places:
    return Places(*(getattr(places, f)[keep] for f in Places.__dataclass_fields__))


def _understory(p: WoodParams, center, seed: int, whose, ranks, tall: Places, eyes, holes, inside) -> Places:
    """Small trees, in loose groups and not in the trunks of the tall ones. They end where the tall ones hide them."""
    i, j, x, y = _cells(center, min(p.reach, 30.0 * p.spacing), 2.4, seed, 80)
    draw = lambda n: hash2(i, j, seed, 20 + n)  # noqa: E731
    lumps = fbm2(x / 9.0, y / 9.0, seed + 83, 3)
    wanted = 0.01 * p.understory * 2.4 ** 2 * np.clip(1.0 + 3.0 * lumps, 0.15, 3.0) * np.where(fallen(x, y, p, seed), 4.0, 1.0)      # they come up where there is light
    own = np.nonzero(ranks < 0.0)[0]
    names, share = _shares(p.understory_species or p.species)
    kind = np.minimum(np.searchsorted(np.cumsum(share), draw(70)), len(names) - 1)
    model = np.zeros(len(x), np.int64)
    for k, name in enumerate(names):
        these = own[whose[own] == name]
        model[kind == k] = these[np.minimum((len(these) * draw(71)[kind == k]).astype(np.int64), len(these) - 1)]
    keep = (draw(78) < wanted) & _free(x, y, eyes, 1.4 * p.clear, [])
    if inside is not None:
        keep &= np.asarray(inside(x, y), bool)
    index = np.nonzero(keep)[0]
    index = index[keep_apart(np.column_stack([x, y])[index], 1.1, np.column_stack([tall.x, tall.y]), 1.5)]
    return _part(_places(x, y, model, np.full(len(x), -1.0), draw, 0.03, (0.45, 1.1)), index)


def grow(wood: Wood, season="summer", keep: str | None = None) -> list[tuple]:
    """Grow the trees that the wood is made of, or read them from the folder ``keep``: a ``(tree, resolved)`` for each of its models."""
    from . import tree

    return tree.grow_group([{**m, "season": season} for m in wood.models], keep=keep)


def report(wood: Wood) -> dict:
    """What there is, in numbers."""
    p, places = wood.params, wood.places
    tall = ~places.under
    area = math.pi * p.reach ** 2 / 10000.0
    return {"trees": int(tall.sum()), "understory": int(places.under.sum()), "trees_per_hectare": round(float(tall.sum()) / area), "drawn_in_full": int(places.near.sum()),
            "grown": len(wood.models), "openings": len(wood.openings), "notes": list(wood.notes)}
