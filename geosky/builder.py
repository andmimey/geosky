"""Build a whole scene in Blender from a spec, render its views and write a report."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

import bpy
import numpy as np
from mathutils import Vector

from . import advice, render, scene, spec as specs


#: how dry the grass is in each season, unless the spec says otherwise (summer keeps the preset's own value)
# Share of dead blades a season adds: (long grass, mown grass). Mown grass is watered and cut,
# so it never browns as far as a meadow does.
SEASON_DRYNESS = {"autumn": (0.45, 0.2), "winter": (0.75, 0.3)}
#: a trunk of a wood this near to a camera has roots, moss and litter of its own at its foot, in meters
WOOD_FEET = 45.0


def build_sequence(spec: dict, out_dir: str, do_render: bool = True, save_blend: bool = True, quality: str | None = None,
                   base_dir: str | None = None, frames: list[int] | None = None) -> dict:
    """Build a spec with a ``sequence``: the scene once for every picture, with the varied values set.

    Pictures are numbered from 1 and named ``<camera>_0001.png``. ``frames`` limits the run to some of
    them, to look at a few moments before rendering all. Every picture is built from nothing with the
    same seed, so only what the sequence varies changes between them. The report is that of the last
    picture built, with all pictures listed and a sheet of up to twelve of them."""
    count = specs.frame_count(spec)
    wanted = [k for k in range(1, count + 1) if not frames or k in frames]
    if not wanted:
        raise ValueError(f"none of the frames asked for is in the sequence, which has 1 to {count}")
    t_start = time.time()
    report, notes, moments, pictures = {}, [], [], {}
    # a valley that ages is worked out once, as far as its oldest picture
    ages = spec["sequence"]["vary"].get("terrain.age")
    oldest = max(specs._between(ages, i, count, "terrain.age") for i in range(count)) if ages else None
    # Cameras stay where the first picture put them, unless the sequence itself moves a camera. Framing
    # each picture anew would shift the view whenever the subject changes size.
    pins = None if any(path.split(".")[0] == "cameras" for path in spec["sequence"]["vary"]) else {}
    if pins is not None and wanted[0] != 1:
        build_scene(specs.at_frame(spec, 0), out_dir=None, do_render=False, save_blend=False, quality=quality,
                    base_dir=base_dir, terrain_until=oldest, camera_pins=pins)
    for k in wanted:
        one = specs.at_frame(spec, k - 1)
        if k != wanted[-1]:
            one["export"] = []
        clock = time.time()
        report = build_scene(one, out_dir=out_dir, do_render=do_render, save_blend=save_blend and k == wanted[-1],
                             quality=quality, base_dir=base_dir, frame=k, terrain_until=oldest, camera_pins=pins)
        values = {path: specs._between(keys, k - 1, count, path) for path, keys in spec["sequence"]["vary"].items()}
        moments.append({"frame": k, **values, "seconds": round(time.time() - clock, 1)})
        drops = [d["now"] for d in report["parts"].get("water", []) if "now" in d]
        if drops:
            moments[-1]["water"] = drops
        notes += [n for n in report["notes"] if n not in notes]
        for name, image in report["images"].items():
            pictures.setdefault(name, []).append(image)
        print(f"geosky: picture {k} of {count} in {time.time() - clock:.0f} s", flush=True)
    report["notes"] = notes
    report["sequence"] = {"frames": count, "built": moments}
    report["images"] = {}
    for name, images in pictures.items():
        bright = [i["mean"] for i in images if "mean" in i]
        report["images"][name] = {"path": images[0]["path"], "last": images[-1]["path"], "pictures": len(images),
                                  **({"mean": [round(min(bright), 3), round(max(bright), 3)]} if bright else {})}
    if do_render and pictures and len(wanted) > 1:
        first = next(iter(pictures.values()))
        picks = sorted({round(i * (len(first) - 1) / (min(12, len(first)) - 1)) for i in range(min(12, len(first)))})
        sheet = os.path.join(out_dir, "sheet.png")
        render.contact_sheet([first[i]["path"] for i in picks], sheet, labels=[str(wanted[i]) for i in picks])
        report["images"]["sheet"] = {"path": sheet}
    report["seconds"]["total"] = round(time.time() - t_start, 1)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=_plain)
    return report


def _hidden_feet(cameras, trees, height_at, cover: float = 0.0, least: float = 1.5) -> list:
    """Notes for trees whose foot the land, or the grass on it, hides from a camera that has them in view.

    A rise between a low camera and a tree cuts the trunk off without any error: the picture shows a crown sitting on the
    grass. ``cover`` is the height of the grass."""
    from . import sight

    notes = []
    for cam_obj, cam_spec in cameras:
        eye = np.array(cam_obj.matrix_world.translation, float)
        ahead = np.array(cam_obj.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0)), float)
        half = 0.6 * float(getattr(cam_obj.data, "angle", 0.7))
        cut = []
        for tree in trees:
            foot = np.array(tree.get("position", (0.0, 0.0, 0.0)), float)
            to = foot + (0.0, 0.0, 2.0) - eye
            far = float(np.linalg.norm(to))
            if not 5.0 < far < 600.0 or math.acos(float(np.clip(to @ ahead / far, -1.0, 1.0))) > half:
                continue
            hidden, where = sight.hidden_below(eye, foot, height_at, cover)
            if hidden >= least:
                cut.append((hidden, where, tree.get("name", "a tree"), sight.hidden_below(eye, foot, height_at)[0] >= least))
        if cut:
            cut.sort(reverse=True)
            names = ", ".join(c[2] for c in cut[:3]) + (f" and {len(cut) - 3} more" if len(cut) > 3 else "")
            what = "a rise in the ground" if cut[0][3] else "the grass on a rise"
            notes.append(f"camera {cam_spec['name']!r}: {what} about {cut[0][1]:.0f} m away hides the lowest {cut[0][0]:.0f} m of "
                         f"{names}: raise eye_height, move the camera, or lower terrain.relief")
    return notes


def _look(spec: dict):
    """The look a picture of this spec is developed with, or None for the renderer's own picture."""
    look = spec.get("look")
    if look in (None, False):
        return None
    look = {"preset": look} if isinstance(look, str) else dict(look)
    if "exposure" in spec["render"]:
        look.setdefault("exposure", spec["render"]["exposure"])
    return look


def _developed(path: str) -> dict:
    made = render.DEVELOPED.get(path)
    if not made:
        return {}
    asked = made["asked"]
    return {"light": made["light"], "look": asked if isinstance(asked, str) else asked.get("preset", "custom" if "film" in asked and "lens" in asked else "natural"),
            "exposure": round(float(made["exposure"]), 3), "meter": round(float(made["meter"]), 3)}


def build_scene(spec: dict, out_dir: str | None = None, do_render: bool = True, save_blend: bool = True,
                quality: str | None = None, base_dir: str | None = None, frame: int | None = None,
                terrain_until: float | None = None, camera_pins: dict | None = None) -> dict:
    """Build the scene a spec describes. Returns the report, which is also written to
    ``report.json`` in ``out_dir`` next to the rendered views and the .blend file.

    ``base_dir`` is the folder that file names in the spec (a species file, an obstacle mesh) are read
    from when they are not absolute: the folder of the spec file. ``frame`` is set by
    :func:`build_sequence`: the pictures then carry that number in their names. So is ``terrain_until``,
    the greatest age of a valley that the sequence will ask for, and ``camera_pins``, which holds the
    cameras of the first picture so that the later ones use the same view."""
    t_start = time.time()
    spec = specs.normalize(spec, base_dir=base_dir)
    seed = spec["seed"]
    report: dict = {"name": spec["name"], "seed": seed, "season": spec["season"], "notes": list(spec["notes"]),
                    "advice": advice.advise(spec), "parts": {}, "images": {}, "seconds": {}}
    scene.reset()
    sky_spec = dict(spec["sky"])
    high_clouds, high_shift = sky_spec.pop("high_clouds", 0.0), sky_spec.pop("high_clouds_shift", 0.0)
    sun_disc = bool(sky_spec.pop("sun_disc", False))
    sky = scene.set_sky(**sky_spec)
    if sky.get("state"):
        idle = [key for key, asked in (("high_clouds", high_clouds), ("sun_disc", sun_disc)) if asked]
        if idle:
            report["notes"].append(f"sky.{' and sky.'.join(idle)}: nothing of that is seen through an {sky['state']} sky" if sky["state"] == "overcast"
                                   else f"sky.{' and sky.'.join(idle)}: these belong to a clear sky; sky.dusk has cloud of its own")
        high_clouds, sun_disc = 0.0, False
    if high_clouds:
        from .ground import terrain_air
        terrain_air.high_clouds(float(high_clouds), float(high_shift), seed=seed)
    from .sky import air
    if sun_disc:
        if not air.sun_disc():
            report["notes"].append("sky.sun_disc: this sky has no disc to show")
    if air.even(spec["air"]):
        # Real air hazes everything by itself: the haze painted into the land and the clouds would count the distance twice.
        # A layer that ends a few meters up does not reach the distance, which then keeps the haze that the spec asks for.
        if isinstance(spec["terrain"], dict):
            if spec["terrain"].get("visibility") is not None:
                if air.height(air.resolve(spec["air"])) > 50.0:
                    report["notes"].append("air and terrain.visibility are both set: the distance is hazed twice; leave terrain.visibility out")
            else:
                spec = {**spec, "terrain": {**spec["terrain"], "visibility": None}}
        spec = {**spec, "clouds": [{"visibility": 0.0, **c} if isinstance(c, dict) else c for c in spec["clouds"]]}
    report["parts"]["sky"] = scene.sky_info()
    subjects: list = []
    sampler = None
    ground_obj = None
    river, stage = None, (0.0, 0.0)
    wood, stones = [], []             # what a drop of water can land on
    loose = []                        # every rock, for people to keep clear of
    asked, bodies = spec["water"].get("body", []), []          # ponds, lakes and the sea
    if asked:
        from .water import body

    def timed(label):
        class _T:
            def __enter__(self_inner):
                self_inner.t = time.time()

            def __exit__(self_inner, *exc):
                report["seconds"][label] = round(time.time() - self_inner.t, 1)
        return _T()

    # ---- ground
    if spec["terrain"] is not None:
        from .ground import terrain
        with timed("terrain"):
            res = terrain.build(spec["terrain"], seed=seed, collection=scene.collection("terrain"), until=terrain_until,
                                change=(lambda land: bodies.extend(body.plan(asked, land, seed))) if asked else None)
        sampler = res.get("sampler")
        ground_obj = res["objects"][0]
        report["parts"]["terrain"] = res["report"]
        river = res.get("river")
        land = terrain.resolve(dict(spec["terrain"]))
        stage = (land.stage_x, land.stage_y)
    elif spec["island"] is not None:
        from .ground import island
        with timed("island"):
            res = island.build(spec["island"], seed=seed, collection=scene.collection("island"))
        sampler = res["sampler"]
        ground_obj = bpy.data.objects[res["top"]]
        subjects.extend(res["objects"])
        report["parts"]["island"] = res["report"]
        if spec["grass"] is None:
            report["notes"].append("the island's top is bare without grass: add \"grass\": {\"preset\": \"meadow\"}")
    elif asked:
        bodies = body.plan(asked, None, seed)                   # the open sea
    elif spec["grass"] is None or spec.get("ground") is not None:
        ground_obj = scene.add_ground(**(spec.get("ground") or {}))
    height_at = (lambda x, y: sampler.height_at(x, y)) if sampler is not None else None
    # where there is ground at all: an island has an edge
    on_ground = getattr(sampler, "on_turf", None)
    if asked and not bodies:
        report["notes"].append("water: ponds on a floating island are not made yet, so there is none")
    if bodies and sampler is not None:
        spec["trees"] = _out_of_water(spec["trees"], sampler, report["notes"])

    # ---- hard ground and walls: laid out first, since everything stands on or beside them, and drawn when there is a camera
    laid, walled = [], []
    if spec["walls"]:
        from .ground import walls
        for i, w in enumerate(spec["walls"]):
            walled.append(walls.Wall(walls.resolve(w), seed + 61 * i))
    if spec["paving"]:
        from .ground import paving_build, paving
        trunks = [(float(t["position"][0]), float(t["position"][1]), 0.2) for t in spec["trees"]]
        laid = paving_build.plan(spec["paving"], sampler, seed + 11, trunks, [(*w.params.position[:2], w.params.bearing, 0.5 * w.width, w.params.thickness) for w in walled])
        sampler = paving.Laid(sampler or paving.Plane(), laid)
        height_at = sampler.height_at
        if ground_obj is not None:
            paving_build.lower(ground_obj, laid)
    held = [walls.support(w.params, height_at) for w in walled]

    # ---- trees
    exclusions, grown = [], []
    if spec["trees"]:
        from .trees import sim, tree
        env = sim.Environment(ground_at=height_at)
        for ob in spec["obstacles"]:
            env.add_obstacle(ob["shape"], solid=ob.get("solid", True), shade=ob.get("shade", True),
                             avoid=ob.get("avoid", 0.0), cling=ob.get("cling", 0.0), reach=ob.get("reach", 3.0))
        for w, h in zip(walled, held):
            env.add_obstacle({"type": "box", "center": list(h.origin - 0.5 * h.thickness * h.out + [0.0, 0.0, 0.5 * h.height]), "size": [h.width, h.thickness, h.height],
                              "rotation": (180.0 - h.bearing) % 360.0})
        if spec["neighbors"] is not None:
            s = dict(spec["neighbors"])
            center = s.pop("center", spec["trees"][0]["position"])
            env.add_neighbors((center[0], center[1], 0.0), **s)
        if spec["wind"] is not None:
            env.add_wind(spec["wind"].get("azimuth", 270.0), spec["wind"].get("strength", 0.3))
        with timed("trees_grow"):
            grown = tree.grow_group(spec["trees"], env=env, ground_at=height_at, keep=spec["keep_trees"])
        coll = scene.collection("trees")
        cache: dict = {}
        tree_reports = []
        with timed("trees_build"):
            for tspec, (t, res) in zip(spec["trees"], grown):
                sk = t.skeleton()
                if specs.is_time(tspec["season"]):
                    # at a time of year the tree is part way through its last year of growth
                    from .trees.phenology import Year, calendar_for
                    whole = tree.Seasons.of([Year(t.before, sk, calendar_for(res["params"]))], res, tspec["name"],
                                            seed=int(tspec["seed"]), bark_seed=seed,
                                            foliage=tspec.get("foliage_on", True), twig_cache=cache)
                    built = whole.show(tspec["season"], coll)
                    sk = built["skeleton"]
                    if spec["litter"] is not None:
                        from .trees import litter
                        fallen = litter.Litter(whole, spec["litter"], sampler=sampler, inside=on_ground, seed=int(tspec["seed"]))
                        built["report"]["litter"] = fallen.show(tspec["season"], scene.collection("litter"))["report"]
                        litter.show_branches(whole, tspec["season"], sampler=sampler, inside=on_ground,
                                             collection=scene.collection("litter"))
                else:
                    built = tree.build_skeleton(sk, res, tspec["name"], seed=int(tspec["seed"]), season=tspec["season"],
                                                bark_seed=seed, collection=coll, foliage=tspec.get("foliage_on", True),
                                                twig_cache=cache)
                if tspec.get("trunk_relief"):
                    # real relief on the lower trunk, for a camera that stands close to it
                    from .trees import bark
                    edge = tspec.get("trunk_relief_edge")
                    built["objects"].append(bark.displace_trunk(built["objects"][0], height=float(tspec["trunk_relief"]),
                                                                edge_length=float(edge) if edge else None))
                wood.append(sk)
                built["report"]["species"] = specs._species_title(tspec.get("species", "generic"))
                built["report"]["position"] = [round(float(v), 2) for v in t.origin]
                built["report"].setdefault("name", tspec["name"])
                built["report"]["notes"] = res["notes"]
                tree_reports.append(built["report"])
                subjects.extend(built["objects"])
                exclusions.append((float(t.origin[0]), float(t.origin[1]), float(sk.radius[0]) * 1.6,
                                   0.5 * built["report"]["crown_width_m"]))
                if tspec.get("copies"):
                    made = _copies(built, tspec, t.origin, height_at, seed)
                    built["report"]["copies"] = len(made)
        report["parts"]["trees"] = tree_reports
        for one in laid:
            one.trunks = [(x, y, r / 1.6) for x, y, r, _ in exclusions if one.within(np.array([x]), np.array([y]))[0] > 0.0]
        for ob in spec["obstacles"]:
            if ob.get("visible", True):
                _show_obstacle(ob["shape"])

    # ---- a whole wood
    names = [t.get("species", "generic") for t in spec["trees"]]
    if spec["wood"] is not None:
        from .trees import wood as woods, wood_build
        eyes = [c["location"][:2] for c in spec["cameras"] if "location" in c]
        if not eyes:
            report["notes"].append("wood: no camera says where it stands (\"location\"), so none has free ground around it or trees drawn in full")
        with timed("wood"):
            planned = woods.plan(spec["wood"], seed + 41, eyes, float(spec["sky"].get("sun_azimuth", 135.0)), _dry(sampler, on_ground))
            res = wood_build.build(planned, spec["season"], height_at, spec["keep_trees"], seed, scene.collection("wood"))
        report["parts"]["wood"] = res["report"]
        report["notes"] += [f"wood: {n}" for n in res["report"].pop("notes")]
        subjects.extend(res["objects"] if not subjects else [])
        for foot, name in zip(res["feet"], res["species"]):
            # what lies and grows at the foot of a trunk is seen where a camera is near
            if min((math.hypot(foot[0] - x, foot[1] - y) for x, y in eyes), default=0.0) < WOOD_FEET:
                exclusions.append(foot)
                names.append(name)
        if spec["floor"] is not None:
            middle = planned.params.center or (eyes[0] if eyes else (0.0, 0.0))
            spec = {**spec, "floor": {"center": [float(v) for v in middle[:2]], "radius": planned.params.reach, **spec["floor"]}}
    standing_trees = len(exclusions)

    # ---- rocks
    if spec["rocks"]:
        from .ground import rocks
        rock_reports = []
        with timed("rocks"):
            for i, r in enumerate(spec["rocks"]):
                r = dict(r)
                # the cameras frame a rock that is marked as a subject, and the rocks of a scene that has no trees
                subject = r.pop("subject", not spec["trees"])
                res = rocks.build({**r, "sampler": sampler} if sampler is not None else r, seed=seed + 31 * i,
                                  collection=scene.collection("rocks"))
                rock_reports.append(res["report"])
                stones.append(res["objects"][0])
                loose.extend(res["objects"])
                if subject:
                    subjects.extend(res["objects"])
        report["parts"]["rocks"] = rock_reports

    # ---- the floor of a wood, laid out round the trees and stones that stand there and drawn when there is a camera
    wooded = None
    if spec["floor"] is not None:
        from .ground import floor_build, paving, paving_build
        from .ground.snow_build import _points
        bearing = (float(spec["wind"].get("azimuth", 270.0)) + 180.0) % 360.0 if spec["wind"] is not None else 90.0
        wooded = floor_build.plan(spec["floor"], exclusions, names, [_points(o) for o in loose], sampler, seed + 29, bearing, laid)
        sampler = paving.Laid(sampler or paving.Plane(), [wooded])
        height_at = sampler.height_at
        if ground_obj is not None:
            paving_build.lower(ground_obj, [wooded])

    # ---- plants that are neither trees nor grass
    standing = None
    if spec["plants"]:
        from .plants import build as plants
        with timed("plants"):
            standing = plants.stand(spec["plants"], scene.collection("plants"), height_at, wood, stones, spec["obstacles"],
                                    [(t, res, tspec) for tspec, (t, res) in zip(spec["trees"], grown)],
                                    land=sampler, wind=spec["grass"], seed=seed, notes=report["notes"], walls=held)
            for entry, plant in zip(standing.entries, standing.plants):
                if entry.get("copies"):
                    plant.copies = _copies({"root": plant.root, "objects": plant.objects}, entry, plant.place.origin, height_at, seed)
                    if bodies and sampler is not None:
                        for made in [m for m in plant.copies if sampler.under_water(m.location.x, m.location.y)]:
                            plant.copies.remove(made)
                            bpy.data.objects.remove(made)
                    plant.report["copies"] = len(plant.copies)
        subjects.extend(standing.objects)
        exclusions.extend(standing.feet)
        report["parts"]["plants"] = standing.reports

    # ---- people: where they are, before the cameras that may look at them
    people = None
    if spec["people"]:
        with timed("people_place"):
            feet = list(standing.feet) if standing else []
            feet += [(*(h.origin + a * h.right)[:2], 0.5 * h.thickness + 0.25, 0.0) for h in held for a in np.arange(-0.5 * h.width, 0.5 * h.width + 0.2, 0.4)]
            people = _people(spec, seed, sampler, on_ground, wood, stones, loose, report["notes"], feet)
            people.place()
        if not subjects or any(e.get("subject") for e in spec["people"]):
            framed = [p for p in people.people if not subjects or spec["people"][p.entry].get("subject")]
            subjects = subjects + _box_of(people, framed) if framed else subjects

    # ---- cameras first, so grass can be limited to what is seen
    eye_on = (lambda x, y: np.maximum(height_at(x, y), sampler.water_at(x, y))) if bodies and sampler is not None else height_at
    cameras = _cameras(spec, subjects, ground_obj, eye_on, report, river, stage, camera_pins, people)
    for obj in [o for o in bpy.data.objects if o.name.startswith("geosky_people_box")]:
        bpy.data.objects.remove(obj)
    subjects = [o for o in subjects if _alive(o)]
    if standing is not None:
        with timed("plants_draw"):
            standing.draw([c[0] for c in cameras], spec["render"].get("resolution", (1280, 960)))
    if people is not None:
        with timed("people"):
            views = _views(cameras, spec)
            people.place(views)
            people.face_to({name: v.place for name, v in views.items()})
            from .people.dressing import sew
            people.grade(views.values())
            sew.prepare(people, out_dir, **spec["sewing"])
            report["parts"]["people"] = people.build(scene.collection("people"))
            _aim_again(cameras, people, report)

    # ---- the loose stones of a desert, real ones where a camera is near
    if spec["terrain"] is not None and land.cover == "desert":
        from .ground import terrain_stones
        with timed("stones"):
            report["parts"]["terrain"]["stones"] = terrain_stones.build(land, sampler, ground_obj, list(_views(cameras, spec).values()), seed,
                                                                        [e[:3] for e in exclusions], scene.collection("terrain"))

    # ---- ponds, lakes and the sea, with a surface fitted to the first camera
    with timed("water"):
        pools = [body.build(b, cameras[0][0], _picture_size(spec, quality), scene.collection("water"), loose, exclusions)["report"] for b in bodies]

    # ---- paving and walls, drawn for the first camera
    weedy, standing_walls = [], []
    if laid or walled:
        from .water.body import eye_of
        eye = eye_of(cameras[0][0], _picture_size(spec, quality))
        with timed("paving"):
            for i, one in enumerate(laid):
                obj, made = paving_build.build(one, i, eye, scene.collection("paving"))
                made["moss_plants"] = paving_build.moss(one, i, list(_views(cameras, spec).values()), scene.collection("paving"))
                report["parts"].setdefault("paving", []).append(made)
                weedy.append((obj, one.params))
        if walled:
            from .ground import walls_build
            with timed("walls"):
                for i, (w, h) in enumerate(zip(walled, held)):
                    obj, made = walls_build.build(w, h, i, eye, scene.collection("walls"))
                    report["parts"].setdefault("walls", []).append(made)
                    standing_walls.append((obj, w.params))

    floor_obj = None
    if wooded is not None:
        from .water.body import eye_of
        day = spec["season"] if specs.is_time(spec["season"]) else specs.SEASON_TIMES[spec["season"]]
        with timed("floor"):
            floor_obj, report["parts"]["floor"] = floor_build.build(wooded, eye_of(cameras[0][0], _picture_size(spec, quality)), list(_views(cameras, spec).values()),
                                                                    day, seed + 31, scene.collection("floor"))

    # ---- snow, before the grass that it buries
    if spec["snow"] is not None:
        with timed("snow"):
            report["parts"]["snow"] = _snow(spec, seed, sampler, floor_obj or ground_obj, loose, exclusions[:standing_trees], cameras, bool(bodies), quality, standing_walls,
                                            land.wind_direction if spec["terrain"] is not None else 90.0)

    # ---- frost: where the sun has not been, worked out before the grass is in the way of its rays
    frosted = None
    if spec["frost"] is not None:
        from .ground import frost_build
        from .water.body import eye_of
        with timed("frost"):
            sun = report["parts"]["sky"]
            frosted = frost_build.look_up(spec["frost"], eye_of(cameras[0][0], _picture_size(spec, quality)), height_at or (lambda x, y: np.zeros(np.shape(x))),
                                          float(sun["sun_elevation"]), float(sun["sun_azimuth"]), exclusions[:standing_trees])

    # ---- grass
    grass_top = 0.0
    if spec["grass"] is not None:
        from .ground import grass
        g = dict(spec["grass"])
        if floor_obj is not None and "on" not in g and "area" not in g:
            g.update(on=floor_obj.name, ground_material="keep")
            g.setdefault("density_map", "geosky_glade")
            g.setdefault("radius", 30.0)                       # farther off its patches would close to a lawn
        elif ground_obj is not None and "on" not in g and "area" not in g:
            g["on"] = ground_obj.name
        if specs.is_time(spec["season"]):
            from .ground.grass_year import through_year
            g = through_year(g, spec["season"])
        else:
            _grass_season(g, spec["season"], grass)
        # no grass under a trunk, and thinner grass in the shade of a crown
        if bodies and ground_obj is not None:
            g.setdefault("density_map", "geosky_dry")
        if laid and ground_obj is not None:
            g.setdefault("density_map", "geosky_unpaved")
        keep_out = list(g.get("exclude", []))
        for x, y, r, crown in exclusions:
            keep_out.append({"x": x, "y": y, "radius": r, "falloff": 0.3})
            keep_out.append({"x": x, "y": y, "radius": 0.3 * crown, "falloff": 0.5 * crown, "strength": 0.6})
        g["exclude"] = keep_out + (people.made.get("feet", []) if people is not None else [])
        if "view" not in g and "focus" not in g and cameras:
            g["view"] = cameras[0][0].name
        with timed("grass"):
            res = grass.build(g, seed=seed + 5, collection=scene.collection("grass"))
        report["parts"]["grass"] = res["report"]
        grass_top = grass.canopy_height(grass.resolve({k: v for k, v in g.items() if k in ("preset", "height", "stalks", "stalk_height", "crop")})[0])
        if spec["snow"] is not None:
            from .ground import snow_build
            snow_build.on_grass({m for o in bpy.data.objects if o.name.startswith("grass") and o.type == "MESH" for m in o.data.materials if m is not None},
                                spec["snow"], report["parts"]["snow"]["pixel"])

    # ---- what grows in the joints of the paving
    for i, (obj, p) in enumerate(weedy):
        if p.weeds > 0.0 and cameras:
            from .ground import grass
            g = {"preset": "joints", "on": obj.name, "name": f"grass_joints_{i}", "view": cameras[0][0].name, "density_map": "geosky_weeds", "ground_material": "keep",
                 "natural_leaf_light": True, "radius": 22.0}
            if specs.is_time(spec["season"]):
                from .ground.grass_year import through_year
                g = through_year(g, spec["season"])
            else:
                _grass_season(g, spec["season"], grass)
            with timed("weeds"):
                report["parts"]["paving"][i]["weeds"] = grass.build(g, seed=seed + 7 + i, collection=scene.collection("grass"))["report"]["instances"]

    if frosted is not None:
        report["parts"]["frost"] = frost_build.build(frosted, "grass" if spec["grass"] is not None else None, seed + 23)

    # ---- clouds
    if spec["clouds"]:
        from .sky import clouds
        cloud_reports = []
        with timed("clouds"):
            for i, c in enumerate(spec["clouds"]):
                if "around" in c:
                    c = _cloud_around(clouds, c, report["parts"].get("rocks", []), len(spec["rocks"]))
                    if c is None:
                        continue
                c = _place_cloud(clouds, c, cameras[0][0] if cameras else None, i)
                res = clouds.build(c, seed=seed + 101 * i, collection=scene.collection("clouds"))
                cloud_reports.append(res["report"])
        report["parts"]["clouds"] = cloud_reports

    if spec["scale_rod"] and subjects:
        lo, hi = scene.bounds(subjects)
        x, y = float(hi.x) + 1.0, float(lo.y) - 1.0
        z = float(height_at(x, y)) if height_at else 0.0
        scene.add_scale_rod(location=(x, y, z))

    # ---- air: haze, mist or fog as a medium that everything stands in
    if spec["air"] is not None:
        from .ground import terrain
        from .sky import mist
        with timed("air"):
            report["parts"]["air"] = air.build(
                spec["air"], base=float(height_at(0.0, 0.0)) if height_at else 0.0, collection=scene.collection("air"), height_at=height_at,
                views=[mist.View.of_camera(obj, _picture_size(spec, quality)) for obj, _ in cameras], seed=seed + 41,
                painted=terrain.resolve(dict(spec["terrain"])).visibility if spec["terrain"] is not None else None,
                land=[seed, terrain_until, spec["terrain"], spec["island"], asked, hashlib.sha1(terrain.land_code()).hexdigest()])
        report["notes"] += [f"air: {n}" for n in report["parts"]["air"].pop("notes")]
        left = air.let_through(air.resolve(spec["air"]), 4.0)
        if sky.get("state") == "dusk" and left < 0.5:
            report["notes"].append(f"air: only {100 * left:.0f} percent of the band of light low in the dusk sky comes through it. That sky already has its air: use terrain.visibility, or a layer that lies low, such as ground_mist")

    # ---- haze: what stands on hazy land fades into the distance with it
    if spec["terrain"] is not None:
        from .ground import terrain, terrain_material
        visibility = terrain.resolve(dict(spec["terrain"])).visibility
        if visibility:
            report["parts"]["haze"] = {"visibility_km": visibility,
                                       "materials": terrain_material.haze_materials(bpy.data.materials, visibility)}

    # ---- where a drop of water goes
    if spec["water"]["drop"]:
        report["parts"]["water"] = _drops(spec, wood, stones, sampler, river, cameras, report["notes"])
    if bodies:
        report["parts"]["water"] = report["parts"].get("water", []) + pools
        report["notes"] += [f"water.{i}: {n}" for i, one in enumerate(pools) for n in one["notes"]]

    if height_at is not None:
        report["notes"] += _hidden_feet(cameras, report["parts"].get("trees") or [], height_at, grass_top)

    # ---- output
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        r = spec["render"]
        q = quality or r.get("quality", "preview")
        samples, scale = render.QUALITY.get(q, render.QUALITY["preview"])
        res_xy = [int(v * scale) for v in r.get("resolution", (1280, 960))]
        extra = {k: r[k] for k in ("exposure", "look", "threads", "device", "denoise", "volume_bounces", "max_bounces") if k in r}
        if isinstance(extra.get("exposure"), str):     # "meter" is for the developing; the renderer's own picture stays at 0
            del extra["exposure"]
        if spec["clouds"]:
            # clouds turn gray unless light may bounce inside them many times; the overall limit caps that too
            extra.setdefault("volume_bounces", 24)
            extra.setdefault("max_bounces", 24)
        render.configure(resolution=tuple(res_xy), samples=int(r.get("samples", samples)), **extra)
        if do_render:
            paths = []
            with timed("render"):
                for cam_obj, cam_spec in cameras:
                    path = os.path.join(out_dir, f"{cam_spec['name']}.png" if frame is None else f"{cam_spec['name']}_{frame:04d}.png")
                    if people is not None and people.near:
                        report["parts"]["people"].setdefault("near", {})[cam_spec["name"]] = people.view(cam_obj, res_xy)
                    render.still(path, camera=cam_obj, look=_look(spec), seed=spec["seed"], frame=frame or 0)
                    report["images"][cam_spec["name"]] = {"path": path, **render.image_stats(path), **_developed(path)}
                    paths.append(path)
            if len(paths) > 1 and frame is None:
                sheet = os.path.join(out_dir, "sheet.png")
                render.contact_sheet(paths, sheet, labels=[c[1]["name"] for c in cameras])
                report["images"]["sheet"] = {"path": sheet}
        if people is not None and people.near and (save_blend or spec["export"]) and (not do_render or len(cameras) > 1):
            people.view(cameras[0][0], res_xy)                            # what is saved is ready for the main camera
        if save_blend:
            blend = os.path.join(out_dir, f"{spec['name']}.blend")
            bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
            report["blend"] = blend
        for kind in spec["export"]:
            try:
                report.setdefault("exports", {})[kind] = _export(kind, os.path.join(out_dir, spec["name"]))
            except Exception as exc:
                report["notes"].append(f"export {kind!r} failed: {type(exc).__name__}: {exc}")
    report["seconds"]["total"] = round(time.time() - t_start, 1)
    report["notes"] += _advice(report)
    if out_dir:
        with open(os.path.join(out_dir, "report.json"), "w") as f:
            json.dump(report, f, indent=1, default=_plain)
    return report


def _export(kind: str, stem: str) -> str:
    """Write the scene in an exchange format. Foliage instances are kept as instances where the format allows."""
    if kind in ("usd", "usdc", "usda", "usdz"):
        path = f"{stem}.{'usdc' if kind == 'usd' else kind}"
        bpy.ops.wm.usd_export(filepath=path, use_instancing=True, export_materials=True)
    elif kind in ("glb", "gltf"):
        path = f"{stem}.glb"
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_apply=True)
    elif kind == "fbx":
        path = f"{stem}.fbx"
        bpy.ops.export_scene.fbx(filepath=path, use_mesh_modifiers=True)
    elif kind == "obj":
        path = f"{stem}.obj"
        bpy.ops.wm.obj_export(filepath=path, apply_modifiers=True)
    elif kind in ("abc", "alembic"):
        path = f"{stem}.abc"
        bpy.ops.wm.alembic_export(filepath=path)
    else:
        raise ValueError("use usd, usda, usdz, glb, fbx, obj or abc")
    return path


def _plain(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _copies(built: dict, tspec: dict, origin, height_at, seed: int) -> list:
    """Repeat a built tree as cheap instances: the way to fill a wood or an avenue."""
    c = tspec["copies"]
    name = tspec["name"]
    source = bpy.data.collections.new(f"{name}_source")
    bpy.context.scene.collection.children.link(source)
    for obj in [built["root"]] + built["objects"]:
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        source.objects.link(obj)
    source.instance_offset = tuple(float(v) for v in origin)
    if isinstance(c, dict) and "places" in c:
        places, (lo, hi) = c["places"], c.get("scale", (0.85, 1.15))
    elif isinstance(c, dict):
        entries = specs.expand_trees([{"species": name, "count": int(c.get("count", 5)), "area": c.get("area"),
                                       "spacing": c.get("spacing", 5.0), "position": list(origin[:2])}], seed + 17, "summer", [])
        places = [e["position"] for e in entries]
        lo, hi = c.get("scale", (0.85, 1.15))
    else:
        places, lo, hi = list(c), 0.9, 1.1
    rng = np.random.default_rng(seed + 23)
    made = []
    for i, pos in enumerate(places):
        z = float(pos[2]) if len(pos) > 2 else (float(height_at(pos[0], pos[1])) if height_at else 0.0)
        inst = bpy.data.objects.new(f"{name}_copy{i + 1}", None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = source
        inst.location = (float(pos[0]), float(pos[1]), z)
        inst.rotation_euler = (0.0, 0.0, float(rng.uniform(0, 2 * math.pi)))
        inst.scale = (float(rng.uniform(lo, hi)),) * 3
        bpy.context.scene.collection.objects.link(inst)
        made.append(inst)
    return made


def _cloud_around(clouds, c: dict, rock_reports: list, count: int) -> dict | None:
    """Fit clouds to the rock that ``around`` names ("rocks.0"): around the ball in it, outside what grows on it.
    None while there are no clouds yet, which is when a film may still show a rock that is not round."""
    c = dict(c)
    name = str(c.pop("around"))
    part, _, index = name.partition(".")
    if part != "rocks" or not (index or "0").isdigit() or int(index or 0) >= count:
        raise ValueError(f"clouds go around a rock of this scene, for example \"rocks.0\", not {name!r}")
    facts = rock_reports[int(index or 0)]
    if "ball" not in facts:
        if c.get("coverage") == 0:
            return None
        raise ValueError(f"{name} is not round: give it \"wear\" (1 is a ball) before clouds go around it")
    return clouds.fit_around(c, facts["ball"]["middle"], facts["ball"]["radius_m"])


def _place_cloud(clouds, c: dict, cam, index: int) -> dict:
    """Put a single cloud that has no position into the main camera's view.

    ``distance`` (meters from the camera, default five cloud widths) and ``side`` (-1 at the
    left edge of the frame, 1 at the right) say where; without ``side`` successive clouds are
    spread across the frame.
    """
    c = dict(c)
    distance, side = c.pop("distance", None), c.pop("side", None)
    if "position" in c or cam is None:
        return c
    p = clouds.params_from_spec(c)
    if p.kind != "heap":
        return c
    forward = cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
    forward.z = 0.0
    if forward.length < 1e-6:
        return c
    forward.normalize()
    right = Vector((forward.y, -forward.x, 0.0))
    distance = float(distance) if distance is not None else 5.0 * float(p.size[0])
    if side is None:
        side = (0.0, -0.55, 0.5, -0.2, 0.3)[index % 5]
    half = math.tan(cam.data.angle_x / 2.0) * distance
    spot = cam.location + forward * distance + right * (float(side) * half)
    c["position"] = [round(spot.x, 1), round(spot.y, 1), float(p.position[2])]
    return c


def _drops(spec: dict, wood: list, stones: list, sampler, river, cameras: list, notes: list) -> list[dict]:
    """The way of each drop the spec asks for, in the world and in each camera's picture."""
    from types import SimpleNamespace

    import numpy as np

    from .water import asked
    from .water.view import View

    def mesh_of(obj):
        points = np.empty(3 * len(obj.data.vertices), np.float32)
        obj.data.vertices.foreach_get("co", points)
        corners = np.empty(len(obj.data.loops), np.int32)
        obj.data.loops.foreach_get("vertex_index", corners)
        matrix = np.array(obj.matrix_world)
        return SimpleNamespace(points=points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3], quads=corners.reshape(-1, 4))

    bpy.context.view_layer.update()
    size = spec["render"].get("resolution", (1280, 960))
    views = {entry["name"]: View.of(obj, size) for obj, entry in cameras}
    out = []
    for ask in spec["water"]["drop"]:
        try:
            wanted = str(ask.get("on", "")).startswith("rocks")
            out.append(asked.describe(ask, asked.trace(ask, wood, [mesh_of(s) for s in stones] if wanted else [], sampler, river), views))
        except ValueError as exc:
            notes.append(f"water.drop: {exc}")
    return out


def _dry(sampler, on_ground):
    """Says where a tree can stand: on the land and not in water. None if that is everywhere."""
    wet = getattr(sampler, "under_water", None)
    if on_ground is None and wet is None:
        return None
    return lambda x, y: ((np.ones(np.shape(x), bool) if on_ground is None else np.asarray(on_ground(x, y), bool)) & (True if wet is None else ~np.asarray(wet(x, y), bool)))


def _out_of_water(trees: list, sampler, notes: list) -> list:
    """The trees without those that were scattered into water. A tree placed there by hand stays, with a note."""
    kept = []
    for t in trees:
        x, y = t["position"][:2]
        deep = float(sampler.water_at(x, y) - sampler.height_at(x, y))
        if deep > 0.0 and t.get("scattered"):
            continue
        if deep > 0.3:
            notes.append(f"{t['name']} stands in {deep:.1f} m of water")
        kept.append(t)
    if len(kept) < len(trees):
        notes.append(f"{len(trees) - len(kept)} of the scattered trees would have stood in water and were left out")
    return kept


def _snow(spec: dict, seed: int, sampler, ground_obj, rocks: list, trunks: list, cameras: list, wet: bool, quality, walls: list, bearing: float) -> dict:
    """Lay the snow of a scene. Sets the map by which the grass is sown to what still stands through it."""
    from .ground import grass, snow_build
    from .water.body import eye_of

    sown = None
    if spec["grass"] is not None:
        p, place, _ = grass.resolve(spec["grass"])
        sown = {"tall": p.height, "stalks": p.stalk_height if p.stalks else p.height, "map": place.get("density_map") or ("geosky_glade" if spec["floor"] is not None else "geosky_unpaved" if spec["paving"] else "geosky_dry" if wet else None)}
    if spec["wind"] is not None:
        bearing = (float(spec["wind"].get("azimuth", 270.0)) + 180.0) % 360.0
    time = spec["season"] if specs.is_time(spec["season"]) else specs.SEASON_TIMES[spec["season"]]
    feet = [(x, y, r / 1.6, crown) for x, y, r, crown in trunks]
    made = snow_build.build(spec["snow"], seed + 17, sampler, ground_obj, rocks, feet, eye_of(cameras[0][0], _picture_size(spec, quality)),
                            float(scene.sky_info()["sun_azimuth"]), time, bearing, scene.collection("snow"), sown, walls)
    if "map" in made:
        spec["grass"]["density_map"] = made.pop("map")
    return made


def _picture_size(spec: dict, quality: str | None) -> tuple[int, int]:
    """Pixels of the finished pictures."""
    r = spec["render"]
    scale = render.QUALITY.get(quality or r.get("quality", "preview"), render.QUALITY["preview"])[1]
    return tuple(int(v * scale) for v in r.get("resolution", (1280, 960)))


def _show_obstacle(shape: dict) -> None:
    """Draw an obstacle as a plain gray solid, so that renders show what the trees answered."""
    kind = shape.get("type")
    mat = bpy.data.materials.get("geosky_obstacle")
    if mat is None:
        mat = bpy.data.materials.new("geosky_obstacle")
        scene.use_nodes(mat)
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (0.62, 0.6, 0.57, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.85
    if kind == "box":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(shape["center"]))
        obj = bpy.context.object
        obj.scale = tuple(shape["size"])
        obj.rotation_euler = (0.0, 0.0, math.radians(float(shape.get("rotation", 0.0))))
    elif kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=float(shape["radius"]), location=tuple(shape["center"]))
        obj = bpy.context.object
    elif kind == "cylinder":
        b, h = shape["base"], float(shape["height"])
        bpy.ops.mesh.primitive_cylinder_add(radius=float(shape["radius"]), depth=h, location=(b[0], b[1], b[2] + h / 2))
        obj = bpy.context.object
    elif kind == "mesh":
        from . import shapes
        corners, faces = shapes.triangles(shape)
        data = bpy.data.meshes.new("obstacle")
        data.from_pydata([tuple(map(float, v)) for v in corners], [], [tuple(map(int, f)) for f in faces])
        obj = bpy.data.objects.new("obstacle", data)
        bpy.context.scene.collection.objects.link(obj)
    else:
        return
    obj.name = "obstacle"
    obj.data.materials.append(mat)


def _over_river(river, stage, height: float, ahead: float) -> tuple[list, list]:
    """Where a camera stands and looks for a view along a river: over the water where it passes the stage,
    ``height`` meters above it, aimed up the valley at the river ``ahead`` meters on."""
    course = river.course
    here = int(np.argmin(np.hypot(course.x - stage[0], course.y - stage[1])))
    there = min(here + max(1, int(round(ahead / course.step))), course.x.size - 1)
    if there - here < 2:  # the stage is at the head of the river: look down it instead
        there = max(here - max(1, int(round(ahead / course.step))), 0)
    location = [float(course.x[here]), float(course.y[here]), float(river.level[here]) + height]
    target = [float(course.x[there]), float(course.y[there]), float(river.level[there]) + 0.6 * height]
    return location, target


def _alive(obj) -> bool:
    try:
        return bool(obj.name)
    except ReferenceError:
        return False


def _people(spec: dict, seed: int, sampler, on_ground, wood: list, stones: list, loose: list, notes: list, feet=()):
    """The people of a scene, on ground that is free of trunks, low branches, rocks, water and the plants whose ``feet`` are given."""
    from mathutils.bvhtree import BVHTree

    from .people import cast, figures

    trunks, branches = [], []
    for sk in wood:
        pos, radius = np.asarray(sk.pos, float), np.asarray(sk.radius, float)
        trunks.append((pos[0, 0], pos[0, 1], float(radius[0]) * 1.5))
        low = (pos[:, 2] < pos[0, 2] + 8.0) & (radius > 0.004)
        branches.append(np.column_stack([pos[low], radius[low]]))
    bpy.context.view_layer.update()
    circles = []
    for obj in loose:
        corners = np.array([obj.matrix_world @ Vector(c) for c in obj.bound_box])
        if np.ptp(corners[:, 2]) > 0.04:
            circles.append((*corners[:, :2].mean(0), 0.25 * float(np.ptp(corners[:, 0]) + np.ptp(corners[:, 1]))))
    circles += [(x, y, max(foot, reach)) for x, y, foot, reach in feet]
    for ob in spec["obstacles"]:
        s = ob["shape"]
        if s.get("type") in ("box", "sphere", "cylinder"):
            x, y = (s.get("center") or s.get("base"))[:2]
            size = s.get("size")
            circles.append((x, y, 0.5 * math.hypot(size[0], size[1]) if size else float(s["radius"])))
    site = cast.Site(sampler, trunks, circles, np.concatenate(branches) if branches else None, on_ground)

    def named(person, kind, things):
        part, _, index = str(person.on).partition(".")
        if part != kind or not index.isdigit() or int(index) >= len(things):
            raise ValueError(f'{person.name} is {person.pose}ing on {person.on!r}: name one of this scene, such as "{kind}.0"')
        return things[int(index)]

    def seat(person):
        rock = named(person, "rocks", stones)
        tree = BVHTree.FromObject(rock, bpy.context.evaluated_depsgraph_get())
        back, matrix = rock.matrix_world.inverted(), rock.matrix_world
        corners = np.array([matrix @ Vector(c) for c in rock.bound_box])
        top = float(corners[:, 2].max()) + 1.0

        def height(x, y):
            ground = float(site.height(x, y))
            hit = tree.ray_cast(back @ Vector((x, y, top)), (back.to_3x3() @ Vector((0, 0, -1))).normalized())
            return max(float((matrix @ hit[0]).z), ground) if hit[0] is not None else ground
        return cast.seat_on(height, site.height, corners[:, :2].min(0), corners[:, :2].max(0), None if person.facing != person.facing else person.facing)

    def trunk(person):
        sk = named(person, "trees", wood)
        return cast.against(np.asarray(sk.pos, float), np.asarray(sk.radius, float), np.asarray(sk.order) == 0, person, site)

    return figures.Stage(spec["people"], seed, site, notes, seat, trunk)


def _box_of(people, framed: list) -> list:
    """A box as large as these people, for a camera to frame before they are built."""
    lo, hi = people.box(framed)
    data = bpy.data.meshes.new("geosky_people_box")
    data.from_pydata([(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], [], [(0, 1, 3, 2), (4, 5, 7, 6)])
    obj = bpy.data.objects.new("geosky_people_box", data)
    bpy.context.scene.collection.objects.link(obj)
    return [obj]


def _views(cameras: list, spec: dict) -> dict:
    """What each camera sees, for deciding how finely people are drawn."""
    from .people import cast
    bpy.context.view_layer.update()
    size = spec["render"].get("resolution", (1280, 960))
    return {entry["name"]: cast.View.of(entry["name"], obj.matrix_world.translation, np.array(obj.matrix_world)[:3, :3], obj.data.lens, size,
                                        obj.data.sensor_width, (obj.data.shift_x, obj.data.shift_y)) for obj, entry in cameras}


def _toward(cam: dict, people) -> tuple[list, list]:
    """Where a camera stands and looks that has a person to look at: ``distance`` meters from the face, or from the middle of the
    figure with ``"part": "figure"``, on the side the person faces unless there is an ``azimuth``."""
    person = people.find(cam["look_at"])
    target = np.asarray(people.point(person, "figure" if cam.get("part") == "figure" else "face"), float)
    if "location" in cam:
        place = list(cam["location"])
        if len(place) == 2:
            place.append(float(people.site.height(*place)) + float(cam.get("eye_height", 1.6)))
        return place, list(target)
    away = float(cam.get("distance", 5.0 if cam.get("part") == "figure" else 0.8))
    bearing, up = math.radians(float(cam.get("azimuth", person.facing + 18.0))), math.radians(float(cam.get("elevation") or 2.0))
    place = target + away * np.array([math.sin(bearing) * math.cos(up), math.cos(bearing) * math.cos(up), math.sin(up)])
    place[2] = max(place[2], float(people.site.height(*place[:2])) + 0.15)
    return [float(v) for v in place], [float(v) for v in target]


def _aim_again(cameras: list, people, report: dict) -> None:
    """A face is a little elsewhere once its person has turned to look: point the cameras that look at people again."""
    people.posed.clear()
    for obj, entry in cameras:
        if isinstance(entry.get("look_at"), str):
            place, target = _toward(entry, people)
            obj.location = Vector(place)
            obj.rotation_euler = (Vector(target) - Vector(place)).to_track_quat("-Z", "Y").to_euler()
            if obj.data.dof.use_dof and "distance" not in entry["depth_of_field"]:
                obj.data.dof.focus_distance = (Vector(target) - Vector(place)).length - 0.05
            report["parts"]["cameras"][entry["name"]]["location"] = [round(v, 2) for v in obj.location]


def _cameras(spec: dict, subjects: list, ground_obj, height_at, report: dict, river=None, stage=(0.0, 0.0),
             pins: dict | None = None, people=None) -> list:
    """Create one camera per entry of ``cameras``. Returns ``[(object, entry), ...]``."""
    res = spec["render"].get("resolution", (1280, 960))
    bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = int(res[0]), int(res[1])
    made = []
    info = {}
    for cam in spec["cameras"]:
        name = f"camera_{cam['name']}"
        lens = float(cam.get("lens", 50.0))
        along = cam.get("along")
        if along is not None and (along != "river" or river is None):
            report["notes"].append(f"camera {cam['name']!r}: \"along\": \"river\" needs terrain with a river (the preset "
                                   "river_valley, or river_width on hills and mountains); framing the scene instead")
            along = None
        if along:
            loc, target = _over_river(river, stage, float(cam.get("height", 120.0)), float(cam.get("ahead", 1500.0)))
            obj = scene.look_at(loc, target, lens=lens, name=name)
        elif isinstance(cam.get("look_at"), str):
            if people is None:
                raise ValueError(f"camera {cam['name']!r} looks at {cam['look_at']!r}, but the scene has no people")
            obj = scene.look_at(*_toward(cam, people), lens=lens, name=name)
        elif "location" in cam:
            target = cam.get("look_at") or (list(_center(subjects)) if subjects else [0.0, 0.0, 1.5])
            loc = list(cam["location"])
            if len(loc) == 2:
                loc.append((float(height_at(loc[0], loc[1])) if height_at else 0.0) + float(cam.get("eye_height", 1.6)))
            obj = scene.look_at(loc, target, lens=lens, name=name)
        else:
            look = cam.get("look_at")
            if isinstance(look, (list, tuple)):
                r = float(cam.get("radius", 6.0))
                box = ((look[0] - r, look[1] - r, look[2] if len(look) > 2 else 0.0),
                       (look[0] + r, look[1] + r, (look[2] if len(look) > 2 else 0.0) + float(cam.get("height", r))))
                target = box
            elif subjects:
                target = subjects
            else:
                target = ((-8.0, -8.0, 0.0), (8.0, 8.0, 5.0))
            obj = scene.frame(target, azimuth=float(cam.get("azimuth", 20.0)), elevation=cam.get("elevation"), lens=lens,
                              margin=float(cam.get("margin", 1.15)), eye_height=float(cam.get("eye_height", 1.6)),
                              name=name, ground_at=height_at)
        if "shift_y" in cam:
            obj.data.shift_y = float(cam["shift_y"])
        if cam.get("roll"):
            scene.roll(obj, float(cam["roll"]))
        if cam.get("depth_of_field"):
            obj.data.dof.use_dof = True
            obj.data.dof.focus_distance = float(cam["depth_of_field"].get("distance", 10.0))
            obj.data.dof.aperture_fstop = float(cam["depth_of_field"].get("fstop", 4.0))
        if pins is not None:
            if cam["name"] in pins:
                obj.location, obj.rotation_euler, obj.data.shift_x, obj.data.shift_y = pins[cam["name"]]
            else:
                pins[cam["name"]] = (obj.location.copy(), obj.rotation_euler.copy(), obj.data.shift_x, obj.data.shift_y)
        info[cam["name"]] = {"location": [round(v, 2) for v in obj.location], "lens": lens}
        made.append((obj, cam))
    if made:
        bpy.context.scene.camera = made[0][0]
    report["parts"]["cameras"] = info
    return made


def _center(objects):
    lo, hi = scene.bounds(objects)
    return (lo + hi) / 2


def _grass_season(g: dict, season: str, grass) -> None:
    """Adjust a grass spec for the season, leaving alone whatever the spec sets itself.

    Spring halves the preset's dead blades. Autumn and winter raise them to the season's level,
    never below the preset's own (a dry field stays dry). Winter has no flowers and no tall plants.
    """
    preset = grass.PRESETS.get(g.get("preset", "meadow"), {})
    own = float(preset.get("dryness", 0.3))
    if "dryness" not in g:
        if season == "spring":
            g["dryness"] = 0.5 * own
        elif season in SEASON_DRYNESS:
            long_grass, mown = SEASON_DRYNESS[season]
            g["dryness"] = max(own, mown if float(preset.get("mown", 0.0)) > 0.3 else long_grass)
    if season == "winter":
        g.setdefault("flower_density", 0.0)
        if preset.get("plants"):
            g.setdefault("plants", [])


def _advice(report: dict) -> list[str]:
    """Plain-language hints drawn from the numbers, for whoever reads the report next."""
    notes = []
    for name, img in report["images"].items():
        if "mean" not in img:
            continue
        if img["mean"] > 0.75:
            notes.append(f"view {name!r} is very bright (mean {img['mean']:.2f}): lower render.exposure or the sun")
        elif img["mean"] < 0.1:
            notes.append(f"view {name!r} is very dark (mean {img['mean']:.2f}): raise render.exposure or sky.sun_elevation")
        if img.get("clipped_white", 0) > 0.03:
            notes.append(f"view {name!r} has {img['clipped_white'] * 100:.0f}% blown-out pixels")
    return notes
