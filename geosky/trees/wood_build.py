"""The Blender side of a wood (see wood.py): its grown trees as light models, repeated at every place, and those next to a camera in full."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import bpy
import numpy as np

from . import bark, tree
from .phenology import Year, calendar_for
from .wood import Wood, grow, report as numbers

#: wood thinner than this is left out of the models, in meters: under a pixel from where they stand
THIN = 0.010


def _draw(grown, res: dict, entry: dict, name: str, season, bark_seed: int, collection, cache: dict) -> dict:
    """One tree as objects, in a season or at a time of year."""
    sk, how = grown.skeleton(), {"seed": int(entry["seed"]), "bark_seed": bark_seed, "twig_cache": cache}
    if tree.is_date(season):
        return tree.Seasons.of([Year(grown.before, sk, calendar_for(res["params"]))], res, name, **how).show(season, collection)
    return tree.build_skeleton(sk, res, name, season=season, collection=collection, **how)


def _model(grown, res: dict, entry: dict, season, bark_seed: int, small: bool) -> bpy.types.Collection:
    """A tree as it looks from some way off, in a collection that belongs to no scene and is seen only where it is repeated."""
    light = {**res, "mesh": replace(res["mesh"], trunk_sides=10 if small else 32, twig_sides=3, bends=1, min_radius=0.0025 if small else THIN),
             "foliage": {**res["foliage"], "detail": "far"}}
    home = bpy.data.collections.new(entry["name"])
    bpy.context.scene.collection.children.link(home)
    _draw(grown, light, entry, entry["name"], season, bark_seed, home, {})
    bpy.context.view_layer.update()
    bpy.context.scene.collection.children.unlink(home)
    return home


def build(wood: Wood, season="summer", height_at=None, keep: str | None = None, seed: int = 1, collection=None) -> dict:
    """Draw a planned wood. Returns a ``report``, the ``objects`` of the trees drawn in full, and the ``feet`` of all tall trees as (x, y, 1.6 times the
    radius of the foot, radius of the crown) with the ``species`` of each."""
    began = time.time()
    p, at = wood.params, wood.places
    grown = grow(wood, season, keep)
    took = time.time() - began
    z = np.zeros(len(at)) if height_at is None or not len(at) else np.asarray(height_at(at.x, at.y), float)
    models, caches, objects = {}, {}, []
    home = collection or bpy.context.scene.collection
    for n in range(len(at)):
        m = int(at.model[n])
        entry, (t, res) = wood.models[m], grown[m]
        place = (float(at.x[n]), float(at.y[n]), float(z[n]))
        turned = (float(at.lean[n, 0]), float(at.lean[n, 1]), float(at.turn[n]))
        if at.near[n]:
            name = f"wood_tree_{n}"
            small = bool(at.under[n])
            full = res if small else {**res, "mesh": replace(res["mesh"], trunk_sides=96 if p.relief > 0.0 else 48, bends=max(res["mesh"].bends, 2))}
            made = _draw(t, full, {**entry, "seed": entry["seed"] + n}, name, season, seed, home, caches.setdefault(m, {}))
            if p.relief > 0.0 and not small:
                part = bark.displace_trunk(made["objects"][0], height=p.relief, edge_pixels=2.0)
                part.parent = made["root"]
                made["objects"].append(part)
            one = made["root"]
            objects += made["objects"]
        else:
            if m not in models:
                models[m] = _model(t, res, entry, season, seed, small=bool(at.under[n]))
            one = bpy.data.objects.new(f"wood_{n}", None)
            one.instance_type, one.instance_collection = "COLLECTION", models[m]
            home.objects.link(one)
        one.location, one.rotation_euler, one.scale = place, turned, (float(at.size[n]),) * 3
    bpy.context.view_layer.update()
    wide = {m: (1.6 * float(t.skeleton().radius[0]), _crown(t)) for m, (t, _) in enumerate(grown)}
    tall = np.nonzero(~at.under)[0]
    feet = [(float(at.x[n]), float(at.y[n]), wide[int(at.model[n])][0] * float(at.size[n]), wide[int(at.model[n])][1] * float(at.size[n])) for n in tall]
    heights = [float(t.skeleton().pos[:, 2].max()) for (t, _), e in zip(grown, wood.models) if not e["name"].startswith("under_")]
    out = {**numbers(wood), "height_m": [round(min(heights), 1), round(max(heights), 1)], "grow_seconds": round(took, 1), "seconds": round(time.time() - began, 1)}
    return {"report": out, "objects": objects, "feet": feet, "species": [wood.models[int(at.model[n])]["species"] for n in tall]}


def _crown(t) -> float:
    """Radius of the crown of a tree, without its few longest shoots."""
    sk = t.skeleton()
    return float(np.percentile(np.hypot(sk.pos[:, 0] - sk.origin[0], sk.pos[:, 1] - sk.origin[1]), 98)) if len(sk.pos) else math.nan
