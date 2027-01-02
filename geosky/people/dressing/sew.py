"""Sew from a scene, or from the turns Blender saved after placing everyone."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...paramset import P, ParamSet
from . import solver, wardrobe


@dataclass
class Sewing(ParamSet):
    pixels: int = P(480, 0, None, "Sew from this many pixels tall in the closest view. A named outfit on one person asks for sewing even below this.")
    limit: int = P(2, 0, None, "Most people sewn in a scene. Explicit requests first, then the largest figures. Zero for plain shapes.")


def select(stage, pixels=Sewing.pixels, limit=Sewing.limit):
    """Choose after framing. A crowd has no individual fittings."""
    from ..style import fallback
    if not limit:
        return []
    choices = []
    for p in stage.people:
        entry = stage.entries[p.entry]
        if p.clothes == "none" or "count" in entry or p.detail not in ("auto", "full"):
            continue
        explicit = bool(entry.get("clothes"))
        tall = stage.levels.get(p.name, (None, 0))[1]
        if not explicit and (tall < pixels or not tall):
            continue
        if p.pose not in ("stand", "stand_even", "walk") or p.pose == "walk" and p.clothes == "suit":
            stage.notes.append(f"{p.name}: " + fallback(p.clothes, f"no fit for {p.pose}"))
            continue
        choices.append((explicit, tall, p))
    return [p for _, _, p in sorted(choices, key=lambda row: row[:2], reverse=True)[:int(limit)]]


class NeedsBuild(ValueError):
    """Placement depends on objects or views made in Blender."""


def orders(stage, people=None):
    """Pose first, then age the body, just as figures.Stage._full and person.build do."""
    from .. import age
    for p in select(stage) if people is None else people:
        body, turns, _ = stage.pose(p, "full")
        who = body.identity if p.age is None else age.older(stage.model, body.identity, p.age)
        yield dict(name=p.name, identity=who.tolist(), rotations=turns.tolist(), outfit=p.clothes, shoes=p.shoes, walking=p.pose == "walk")


def garment(order, make=False):
    who, turns = np.asarray(order["identity"], np.float32), np.asarray(order["rotations"], float)
    what, shoes, walk = wardrobe.OUTFITS[order["outfit"]], order["shoes"], order["walking"]
    if make:
        return wardrobe.wear(who, turns, what, shoes=shoes, walking=walk, portable=True)
    return wardrobe.find(who, turns, what, **wardrobe.in_shoes(shoes), **({"walking": True} if walk else {}))


def prepare(stage, out, **settings):
    """Use kept garments first. A missing solver leaves a sewing list beside the pictures."""
    from ..style import fallback
    people = select(stage, **settings)
    need = []
    for p, order in zip(people, orders(stage, people)):
        try:
            p.sewn = garment(order)
            if not p.sewn:
                if not solver.available():
                    need.append(order)
                    raise solver.MissingSolver()
                print(f"{p.name}: sewing clothes for the first time (about 1 to 6 minutes)", flush=True)
                p.sewn = garment(order, make=True)
            stage.levels[p.name] = ("full", stage.levels[p.name][1])
        except (solver.MissingSolver, wardrobe.NotWorn) as error:
            stage.notes.append(f"{p.name}: " + fallback(p.clothes, error))
    if need:
        stage.notes.append(f'Run geosky sew "{_save(need, out)}" with the compiled core to fit the missing clothes.')


def _save(need, out):
    path = Path(out or ".") / "sew.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sew": need}), encoding="utf8")
    return path


def missing(stage, out):
    """Collect all misses before drawing the first person."""
    if solver.available():
        return
    need = [one for one in orders(stage) if not garment(one)]
    if need:
        path = _save(need, out)
        raise solver.MissingSolver(f'Missing clothes. Run geosky sew "{path}" with the compiled core, then copy the listed files to {wardrobe.folder()}.')


def scene(raw, base):
    """Use the build's own ground, placement, bearings and poses wherever the scene needs no evaluated Blender objects."""
    from ... import spec
    from .. import cast, figures
    s = spec.normalize(raw, base_dir=base)
    if not any(e.get("clothes") != "none" and "count" not in e for e in s["people"]) or not s["sewing"]["limit"]:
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
    cameras, views = {}, []
    for cam in s["cameras"]:
        if "location" not in cam or cam.get("along"):
            if not any(p.look_at == cam["name"] for p in stage.people):
                continue
            raise NeedsBuild(f'camera {cam["name"]} is placed during framing')
        place = list(cam["location"])
        if len(place) == 2:
            z = float(stage.site.height(*place))
            if land and s["water"].get("body") and not isinstance(cam.get("look_at"), str):
                z = max(z, float(land.sampler.water_at(*place)))
            place.append(z + float(cam.get("eye_height", 1.6)))
        cameras[cam["name"]] = np.asarray(place, np.float32)
        target = cam.get("look_at")
        if isinstance(target, str):
            target = stage.point(stage.find(target), cam.get("part", "face"))
        if target is not None:
            views.append(cast.View.looking(cam["name"], place, target, cam.get("lens", 50), s["render"]["resolution"]))
    stage.face_to(cameras)
    stage.grade(views)
    if not views and not any(e.get("clothes") for e in s["people"]):
        raise NeedsBuild("the cameras are framed during the build")
    return orders(stage, select(stage, **s["sewing"]))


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
