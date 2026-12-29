"""Pruning: cuts made to a tree at given ages.

Each event is a dict with ``year`` (the tree's age when the cut is made), ``type`` and the
settings of that type. Add ``every`` to repeat the cut at that interval (in years) from
``year`` on, and ``until`` to stop repeating. Coordinates are relative to the base of the
trunk unless ``"absolute": true`` is given.

    {"year": 8, "type": "lift", "height": 2.5}
        Remove branches that leave the trunk below ``height`` (a street-tree clear stem).
    {"year": 12, "type": "top", "height": 4.0}
        Cut everything above ``height``. The tree answers with vigorous new shoots.
    {"year": 10, "type": "pollard", "height": 3.0, "every": 3}
        Cut all growth back to the same heads above ``height``, again and again. Branches
        that leave the trunk below ``stem`` (default 0.6 x height) are removed too, and
        limbs are cut where they reach ``spread`` meters from the trunk (default 0.25 x height).
    {"year": 6, "type": "coppice", "height": 0.25}
        Cut to a stool near the ground; many stems regrow.
    {"year": 5, "type": "shape", "shape": {...}, "every": 1}
        Keep only what is inside the shape (topiary, hedges). See geosky/shapes.py.
    {"year": 9, "type": "clear", "shape": {...}, "every": 1}
        Remove whatever grows into the shape (a road, a wire, a view).
    {"year": 15, "type": "thin", "fraction": 0.3, "order": 2}
        Remove a random share of the branches of one branching order, to open the crown.

After a cut, dormant buds near the wound are released: ``regrowth`` new buds per cut (default 3,
coppice 6, shape 2), leaving the stub at ``regrowth_angle`` (a [low, high] range in degrees). They
grow ``regrowth_vigor`` (default 2.0, shape 1.5) times as fast as an ordinary shoot in their first
year and then carry on as new leaders, the way real trees rebuild a crown. On trees with the parameter
``epicormic`` above 0 the old bark farther down sprouts as well after a heavy cut.
"""

from __future__ import annotations

import numpy as np

from .. import shapes

GOLDEN_ANGLE = np.radians(137.50776)


def due(event: dict, age: int) -> bool:
    """Whether an event applies at this tree age."""
    start = int(event.get("year", 0))
    if age < start:
        return False
    every = event.get("every")
    if not every:
        return age == start
    until = event.get("until")
    if until is not None and age > int(until):
        return False
    return (age - start) % int(every) == 0


# buds released at each cut face, their vigor, and the range of angles they leave at, by kind of cut
REGROWTH = {
    "coppice": (6, 2.0, (40.0, 70.0)),
    "shape": (2, 1.5, (20.0, 45.0)),
    "top": (3, 2.0, (20.0, 45.0)),
}


def apply(tree, event: dict, topo) -> bool:
    """Carry out one event on ``tree``. Returns true if any node was removed."""
    N = tree.nodes
    n = len(N)
    if n < 2:
        return False
    kind = event.get("type")
    origin = np.zeros(3) if event.get("absolute") else tree.origin
    rel_z = N.pos[:, 2] - origin[2]
    cut = np.zeros(n, dtype=bool)
    regrow = True
    regrow_above = -np.inf
    if kind == "lift":
        par = np.where(N.parent >= 0, N.parent, 0)
        cut = topo.is_head & (topo.order[par] == 0) & (N.pos[par, 2] - origin[2] < float(event["height"]))
        regrow = False
    elif kind in ("top", "pollard", "coppice"):
        height = float(event.get("height", 0.25 if kind == "coppice" else 3.0))
        cut = rel_z > height
        if kind == "pollard":
            memo = tree.__dict__.setdefault("_pollard", {})
            year = tree.planted + tree.age
            first = memo.get(id(event))
            stem = float(event.get("stem", 0.6 * height))
            regrow_above = origin[2] + stem
            if first is None:
                # the first cut makes the framework: a clean stem and a few short limbs
                memo[id(event)] = year
                par = np.where(N.parent >= 0, N.parent, 0)
                cut |= topo.is_head & (topo.order[par] == 0) & (N.pos[par, 2] - origin[2] < stem)
                spread = float(event.get("spread", max(0.25 * height, 0.4)))
                cut |= np.linalg.norm(N.pos[:, :2] - tree.origin[:2], axis=1) > spread
                cut |= topo.is_head & (topo.order >= 2)
            else:
                # every later cut takes all regrowth back to the same knuckles
                cut = N.birth >= first
    elif kind == "shape":
        within = shapes.inside(event["shape"], origin)(N.pos)
        if not within.any():
            return False  # the tree has not reached the shape yet
        # wood that carries something inside the shape stays (the stem of a standard)
        carries = topo.subtree_sum(within.astype(np.float64)) > 0
        cut = ~within & ~carries
    elif kind == "clear":
        cut = shapes.inside(event["shape"], origin)(N.pos)
    elif kind == "thin":
        order = int(event.get("order", 2))
        heads = np.nonzero(topo.is_head & (topo.order == order))[0]
        picked = heads[tree.rng.random(len(heads)) < float(event.get("fraction", 0.3))]
        cut[picked] = True
        regrow = False
    else:
        raise ValueError(f"Unknown pruning type {kind!r}. Use lift, top, pollard, coppice, shape, clear or thin.")
    cut[0] = False
    if not cut.any():
        return False
    gone = topo.descendants_of(cut)
    # nodes that stay but lose a child are the cut faces
    par = N.parent[gone]
    stubs = np.unique(par[(par >= 0) & ~gone[np.maximum(par, 0)]])
    stub_flag = np.zeros(n, dtype=bool)
    stub_flag[stubs] = True
    keep = ~gone
    new_index = np.cumsum(keep) - 1
    tree._remove(gone)
    N = tree.nodes
    stubs = new_index[stub_flag & keep]
    if len(stubs) == 0:
        return True
    # a stub whose axis was cut off ends there
    has_child = np.bincount(N.parent[N.parent >= 0], minlength=len(N)) > 0
    ends = stubs[~has_child[stubs]]
    N.tip[ends] = 2
    N.cut[stubs] = True
    if regrow:
        stubs = stubs[N.pos[stubs, 2] >= regrow_above]
        # how a cut answers: a stool throws many wide shoots, a lopped limb a few strong ones, and a
        # clipped surface only a pair of modest ones, or yearly clipping would double the twigs every year
        count, vigor, angle = REGROWTH.get(kind, REGROWTH["top"])
        _release_buds(tree, stubs, int(event.get("regrowth", count)), float(event.get("regrowth_vigor", vigor)),
                      event.get("regrowth_angle", angle))
    return True


def _release_buds(tree, stubs: np.ndarray, count: int, boost: float, angle=(20.0, 45.0)) -> None:
    """Give each cut face a few vigorous buds that point up and outward."""
    N, B, rng = tree.nodes, tree.buds, tree.rng
    year = tree.planted + tree.age
    for j in range(count):
        h = N.heading[stubs]
        ref = N.ref[stubs]
        phi = rng.uniform(0, 2 * np.pi, len(stubs)) + j * GOLDEN_ANGLE
        side = np.cos(phi)[:, None] * ref + np.sin(phi)[:, None] * np.cross(h, ref)
        theta = np.radians(rng.uniform(angle[0], angle[1], len(stubs)))
        d = np.cos(theta)[:, None] * h + np.sin(theta)[:, None] * side
        d[:, 2] = np.abs(d[:, 2]) + 0.3
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        B.add(len(stubs), node=stubs, dir=d, birth=year - 1, t=1.0, boost=boost)
