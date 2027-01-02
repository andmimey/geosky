"""A store for grown trees, so that a tree is grown once.

Growing an old tree takes a minute or more, and a scene is built many times before it is right. With a folder to keep them
in, ``tree.grow_group`` writes what a build needs of every tree that it grows and reads it back the next time. The folder is
named by the option ``keep_trees`` of a spec, by ``--keep-trees`` on the command line or by ``GEOSKY_TREES`` in the
environment. It can be carried to another machine, and it may be emptied at any time.

A file holds the trees of one group, which grew in each other's shade. Its name is a hash of everything their growth
depends on: the growth parameters, seeds, ages, places and cuts of all of them, the ground under them, what stands around
them, and the code that grows them. So nothing has to be cleared after a change; a tree that would come out otherwise has
another name. Mesh, bark, foliage and season are not part of it. Files hold plain arrays in single precision or less,
compressed, 5 to 8 MB for an old oak and twice that with the start of its last year, and no objects that only one version could read.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile

import numpy as np

from .. import shapes
from . import old_age
from .sim import Skeleton, leaf_area
from .topology import Topology

#: environment variable that names the folder
FOLDER = "GEOSKY_TREES"
#: what is kept of every node, and how: a direction as three whole numbers, the rest as it is. All else in a skeleton follows
#: from ``parent`` and ``main``.
KEPT = {"pos": "<f4", "radius": "<f4", "light": "<f2", "vigor": "<f2", "heading": "<i2", "parent": "<i4", "main": "<i4", "birth": "<i4",
        "uid": "<i4", "tip": "|i1"}
#: the number that stands for 1 in a direction
UNIT = {"heading": 32767.0}
#: the types the simulation works in
WORKED = {"birth": np.int32, "tip": np.int8, "parent": np.int64, "main": np.int64, "uid": np.int64}
#: files whose code decides how a tree grows
CODE = ("sim.py", "old_age.py", "light.py", "contact.py", "topology.py", "store.py", "pruning.py", "params.py", "../shapes.py")
#: how far around a tree and how closely its ground is read to tell one land from another, in meters
AROUND, STEP = 24.0, 2.0


def folder(named: str | None = None) -> str | None:
    """The folder to keep trees in, or None for not keeping them."""
    return named or os.environ.get(FOLDER) or None


def _code() -> str:
    found = hashlib.sha1()
    here = os.path.dirname(os.path.abspath(__file__))
    for name in CODE:
        with open(os.path.join(here, name), "rb") as f:
            found.update(f.read().replace(b"\r\n", b"\n"))
    return found.hexdigest()


def name(trees: list, env, years: int, by_date: bool, sun_bias=None) -> str | None:
    """The name of the file for a group of planted trees that will grow ``years`` years, or None if their surroundings were
    given as functions, which cannot be told apart."""
    around = env.described()
    if around is None:
        return None
    asked = {"code": _code(), "years": years, "before": by_date, "around": around, "sun": None if sun_bias is None else [float(v) for v in sun_bias],
             "trees": [{"params": t.plan.to_dict(), "seed": t.seed, "planted": t.planted, "events": [{**e, "shape": shapes.described(e["shape"])} if "shape" in e else e for e in t.events],
                        "at": [round(float(v), 6) for v in t.origin]} for t in trees]}
    mark = hashlib.sha1(json.dumps(asked, sort_keys=True, default=str).encode())
    if env.ground_at is not None:
        offsets = np.arange(-AROUND, AROUND + STEP / 2, STEP)
        x, y = (v.ravel() for v in np.meshgrid(offsets, offsets))
        for t in trees:
            ground = env.ground_height(np.stack([x + t.origin[0], y + t.origin[1], 0.0 * x], axis=1))
            mark.update(np.round(ground * 1000.0).astype("<i8").tobytes())
    return mark.hexdigest()[:20] + ".npz"


class Grown:
    """A tree out of the store: what is asked of a :class:`~geosky.trees.sim.Tree` once it has grown."""

    def __init__(self, tree, now: Skeleton, before: Skeleton | None):
        self.name, self.seed, self.origin, self.planted, self.plan = tree.name, tree.seed, tree.origin, tree.planted, tree.plan
        self.age, self.p = now.age, tree.plan.at_age(max(now.age - 1, 0))
        self._now = now
        if before is not None:
            self.before = before

    def skeleton(self) -> Skeleton:
        return self._now

    def leaf_points(self, year: int):
        """Positions and optical areas of the foliage, as the growing tree gives them."""
        sk = self._now
        length = np.where(sk.parent >= 0, np.linalg.norm(sk.pos - sk.pos[np.maximum(sk.parent, 0)], axis=1), 0.0)
        leafy = ((year - 1 - sk.birth) < self.p.leaf_years) & (sk.tip != 2) | (sk.tip == 1)
        return leaf_area(self.p, old_age.share(max(self.age - 1, 0), self.p.full_grown), sk.pos, length, leafy, sk.tip == 1)


def write(path: str, trees: list) -> None:
    """Keep the grown ``trees``. The file appears whole or not at all, also when two builds write it at once."""
    arrays, facts = {}, []
    for k, tree in enumerate(trees):
        shots = {"now": tree.skeleton(), "before": getattr(tree, "before", None)}
        facts.append({})
        for when, sk in shots.items():
            if sk is None:
                continue
            facts[k][when] = {"age": int(sk.age), "year": int(sk.year), "leaf_years": int(sk.leaf_years)}
            for field, kind in KEPT.items():
                value = getattr(sk, field)
                arrays[f"{k}/{when}/{field}"] = (np.rint(value * UNIT[field]) if field in UNIT else value).astype(kind)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = f"{path}.{os.getpid()}.part"
    with open(part, "wb") as f:
        np.savez_compressed(f, facts=np.frombuffer(json.dumps(facts).encode(), np.uint8), **arrays)
    os.replace(part, path)


def read(path: str, trees: list) -> list | None:
    """The trees in the file at ``path`` in place of the planted ``trees``, or None if there is none that can be read."""
    try:
        with np.load(path, allow_pickle=False) as file:
            facts = json.loads(file["facts"].tobytes().decode())
            out = []
            for k, tree in enumerate(trees):
                shots = {}
                for when, fact in facts[k].items():
                    own = {field: file[f"{k}/{when}/{field}"].astype(WORKED.get(field, np.float64)) for field in KEPT}
                    for field, one in UNIT.items():
                        own[field] /= np.maximum(np.linalg.norm(own[field], axis=1, keepdims=True), one * 1e-6)
                    topo = Topology(own["parent"], own["main"])
                    shots[when] = Skeleton(**own, **{v: getattr(topo, v) for v in ("order", "head", "index", "is_main", "depth", "child_count")},
                                           **fact, origin=tree.origin.copy(), name=tree.name)
                out.append(Grown(tree, shots["now"], shots.get("before")))
            return out
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return None
