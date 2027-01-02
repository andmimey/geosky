"""Sew from a scene, or from the turns Blender saved after placing everyone."""
import json
from pathlib import Path

import numpy as np

from . import solver, wardrobe


class NeedsBuild(ValueError):
    """Placement depends on objects or views made in Blender."""


def orders(stage):
    """Pose first, then age the body, just as figures.Stage._full and person.build do."""
    from .. import age
    for p in stage.people:
        outfit = stage.entries[p.entry].get("clothes")
        if outfit:
            body, turns, _ = stage.pose(p, "full")
            who = body.identity if p.age is None else age.older(stage.model, body.identity, p.age)
            yield dict(name=p.name, identity=who.tolist(), rotations=turns.tolist(), outfit=outfit, shoes=p.shoes, walking=p.pose == "walk")


def garment(order, make=False):
    who, turns = np.asarray(order["identity"], np.float32), np.asarray(order["rotations"], float)
    what, shoes, walk = wardrobe.OUTFITS[order["outfit"]], order["shoes"], order["walking"]
    if make:
        return wardrobe.wear(who, turns, what, shoes=shoes, walking=walk, portable=True)
    return wardrobe.find(who, turns, what, **wardrobe.in_shoes(shoes), **({"walking": True} if walk else {}))


def missing(stage, out):
    """Collect all misses before drawing the first person."""
    if solver.available():
        return
    need = [one for one in orders(stage) if not garment(one)]
    if need:
        path = Path(out or ".") / "sew.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"sew": need}), encoding="utf8")
        raise solver.MissingSolver(f'Missing clothes. Run geosky sew "{path}" with the compiled core, then copy the listed files to {wardrobe.folder()}.')


def scene(raw, base):
    """Use the build's own ground, placement, bearings and poses wherever the scene needs no evaluated Blender objects."""
    from ... import spec
    from .. import cast, figures
    s = spec.normalize(raw, base_dir=base)
    if not any(e.get("clothes") for e in s["people"]):
        return []
    if raw.get("sequence"):
        raise NeedsBuild("a sequence can move the ground and cameras between pictures")
    for part in ("trees", "rocks", "plants", "island", "obstacles"):
        if s.get(part):
            raise NeedsBuild(f"placement depends on {part} in the built scene")
    if any("view" in (e.get("area") or {}) for e in s["people"]):
        raise NeedsBuild("a group needs the camera's field of view")
    land = None
    if s["terrain"] is not None:
        from ...ground import terrain
        land = terrain.generate(terrain.resolve(s["terrain"]), s["seed"])
        if s["water"].get("body"):
            from ...water import body
            body.plan(s["water"]["body"], land, s["seed"])
    stage = figures.Stage(s["people"], s["seed"], cast.Site(land.sampler if land else None), s["notes"])
    stage.place()
    if any(str(p.look_at).startswith("people.") for p in stage.people):
        stage.box(stage.people)                     # cache face positions before anyone turns to look
    cameras = {}
    for cam in s["cameras"]:
        if not any(p.look_at == cam["name"] for p in stage.people):
            continue
        if "location" not in cam or cam.get("along"):
            raise NeedsBuild(f'camera {cam["name"]} is placed during framing')
        place = list(cam["location"])
        if len(place) == 2:
            z = float(stage.site.height(*place))
            if land and s["water"].get("body") and not isinstance(cam.get("look_at"), str):
                z = max(z, float(land.sampler.water_at(*place)))
            place.append(z + float(cam.get("eye_height", 1.6)))
        cameras[cam["name"]] = np.asarray(place, np.float32)
    stage.face_to(cameras)
    return orders(stage)


def run(path):
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf8"))
    try:
        jobs = raw["sew"] if "sew" in raw else scene(raw, path.parent)
    except NeedsBuild as error:
        raise ValueError(f'{error}. Run geosky build "{path}" first, then geosky sew on the sew.json it writes.') from None
    failed = []
    for one in jobs:
        try:
            print(one["name"], garment(one, make=True), flush=True)
        except wardrobe.NotWorn as error:
            failed.append(f'{one["name"]}: {error}')
    if failed:
        raise wardrobe.NotWorn("\n".join(failed))
