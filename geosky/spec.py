"""The scene spec: one JSON document that describes a whole scene.

Every key is optional. A minimal spec is ``{"trees": [{"species": "english_oak"}]}``.

    {
      "name": "oak_meadow",                # used for the output folder and file names
      "seed": 1,                           # changes every random choice in the scene
      "season": "summer",                  # spring, summer, autumn or winter: trees and grass follow it.
                                           # Or a time of year from 0 to 1 (0.3 late April, 0.85 early November)
      "environment": "meadow",             # fills in terrain, sky and grass where the spec has none (geosky/environments.py)
      "sky": {"sun_elevation": 35, "sun_azimuth": 140},        # or {"overcast": true}, {"sun_azimuth": 280, "dusk": "streaks"}
      "air": "haze",                       # haze, mist or fog that the scene really stands in (geosky/sky/air.py)
      "terrain": {"preset": "meadow"},     # or false for a flat plane
      "island": {"preset": "meadow"},      # instead of terrain: a floating island of soil and rock
      "trees": [
        {"species": "english_oak", "age": 45, "position": [0, 0]},
        {"species": "silver_birch", "age": 20, "count": 5,
         "area": {"center": [14, 6], "radius": 8}, "spacing": 3.5, "age_range": [12, 25]},
        {"species": "beech", "lineup": {"ages": [5, 15, 30, 60], "spacing": 12}, "position": [40, 0]}
      ],
      "wood": {"preset": "redwood", "sun_lanes": 5},     # a whole wood instead of single trees: tall and suppressed ones, glades, lanes
                                           # toward the sun, small trees below and a floor (geosky/trees/wood.py)
      "plants": [{"species": "saguaro", "age": 130, "position": [-9, 4]},    # neither trees nor grass; written like trees
                 {"species": "ivy", "on": "trees.0", "age": 20}],            # a climber, and what it grows on
      "grass": {"preset": "meadow"},
      "snow": {"preset": "fresh", "depth": 0.2},   # or "by_season"; see geosky/ground/snow.py
      "frost": "hoar",                     # white grass in the morning, gone where the sun has reached
      "paving": {"preset": "setts", "size": [20, 6]},        # hard ground, and walls on it; lists for several
      "walls": [{"preset": "brick", "size": [12, 2.2], "position": [0, 8], "bearing": 180}],   # a climber can be "on": "walls.0"
      "floor": {"preset": "beech_wood"},   # the floor of a wood: leaf litter, moss, roots, twigs, bare earth
      "litter": true,                      # the trees' fallen and falling leaves and dead branches
      "rocks": [{"preset": "boulder", "center": [6, -4]}],
      "people": [                          # a person, and a group; see geosky/people/cast.py
        {"look": "woman", "pose": "walk", "clothes": "everyday", "position": [3, -6], "look_at": "main"},
        {"count": 12, "area": {"center": [20, 30], "radius": 15}}
      ],
      "clouds": {"preset": "fair_weather"},
      "obstacles": [{"shape": {"type": "box", "center": [0, 12, 4], "size": [30, 0.4, 8]}}],
      "neighbors": {"distance": 6},         # shade as if the trees stood in a wood
      "wind": {"azimuth": 270, "strength": 0.4},
      "water": {"preset": "pond", "at": [9, -4]},   # a pond, a lake or the sea; a list for several
                                           # {"drop": {"on": "trees.0"}} instead: where a drop of rain goes that lands there
      "cameras": [{"name": "main", "azimuth": 20, "lens": 50}],
      "render": {"quality": "preview", "resolution": [1600, 1200]},
      "export": ["usd"],                   # also write the scene as usd, glb, fbx or obj
      "scale_rod": true,
      "keep_trees": "grown",               # a folder that grown trees are kept in, so that the next build need not grow them again
      "sequence": {"frames": 24, "vary": {"clouds.0.time": [30, 45]}}   # a film: see below
    }

A ``sequence`` turns the scene into numbered pictures. ``vary`` names values of the spec by their
path (keys and list positions joined by dots) and gives each a list to pass through from the first
picture to the last: two numbers run from one to the other, more numbers are passed at even steps,
lists of numbers (a position, a color) move part by part, and anything else needs one entry for
every picture. Whatever has a time can be filmed this way: a cloud's ``time``, the grass's
``wind_time``, a rock's ``age``, the ``time`` of water or of a drop, the ``season`` as a time of year, the sun, a camera.

Distances are meters, +Z is up, +Y is north, +X is east. Compass bearings (azimuth) are in
degrees clockwise from north. ``geosky params`` and ``geosky presets`` list what each part
accepts; docs/reference.md has the same in one file.
"""

from __future__ import annotations

import json
import os
import math
import random

from . import environments

SEASONS = ("spring", "summer", "autumn", "winter")
#: A day that stands for each season when a part needs a time of year: early May, mid July, late October, mid January.
SEASON_TIMES = {"spring": 0.34, "summer": 0.54, "autumn": 0.82, "winter": 0.04}
# The look every picture is developed with unless the spec says another, or false for the renderer's own picture.
DEFAULT_LOOK = "natural"

PARTS = ("sky", "terrain", "island", "trees", "wood", "plants", "grass", "floor", "snow", "frost", "paving", "walls", "litter", "rocks", "people", "sewing", "clouds", "obstacles", "neighbors", "wind", "water", "cameras",
         "render", "look", "air", "scale_rod", "name", "seed", "season", "ground", "export", "sequence", "environment", "keep_trees")


def load(path: str) -> dict:
    with open(path) as f:
        return normalize(json.load(f), base_dir=os.path.dirname(os.path.abspath(path)))


def _species_title(name) -> str:
    """A preset's own name, or a species file's name without its folder and ending."""
    name = str(name)
    return os.path.splitext(os.path.basename(name))[0] if name.lower().endswith(".json") else name


def is_time(season) -> bool:
    """True for a season given as a time of year (a number) and not as a word."""
    return isinstance(season, (int, float)) and not isinstance(season, bool)


def _season(value, where: str, notes: list, fallback="summer"):
    """A season as the spec may give it: one of the four words, or a time of year from 0 to 1."""
    if is_time(value):
        if 0.0 <= value <= 1.0:
            return float(value)
        notes.append(f"{where} {value!r} is not between 0 and 1; using {value % 1.0:.3f}")
        return float(value % 1.0)
    if value in SEASONS:
        return value
    notes.append(f"{where} {value!r} is not one of {SEASONS} or a time of year from 0 to 1; using {fallback}")
    return fallback


def _beside(name, base_dir: str | None):
    """A file named in a spec, read from the folder of the spec unless its path is absolute."""
    if not base_dir or not isinstance(name, str) or os.path.isabs(name):
        return name
    return os.path.join(base_dir, name)


def frame_count(spec: dict) -> int:
    """Pictures a spec asks for: the frames of its sequence, or 1."""
    sequence = spec.get("sequence")
    if not sequence:
        return 1
    count = int(sequence.get("frames", 0)) if isinstance(sequence, dict) else 0
    if count < 1:
        raise ValueError('a sequence needs "frames": the number of pictures, 1 or more')
    return count


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _vector(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) > 0 and all(_number(v) for v in value)


def _between(keys, index: int, count: int, path: str):
    """Value of one varied path in picture ``index`` of ``count``."""
    if not isinstance(keys, (list, tuple)) or len(keys) < 2:
        raise ValueError(f"sequence: {path!r} needs a list of two or more values to pass through")
    scalars = all(_number(k) for k in keys)
    vectors = all(_vector(k) for k in keys) and len({len(k) for k in keys}) == 1
    if not (scalars or vectors):
        if len(keys) != count:
            raise ValueError(f"sequence: {path!r} has {len(keys)} values that are not numbers, and needs one for each of the "
                             f"{count} pictures")
        return keys[index]
    at = index / (count - 1) * (len(keys) - 1) if count > 1 else 0.0
    low = min(int(at), len(keys) - 2)
    share = at - low

    def mix(a, b, whole: bool):
        value = a + (b - a) * share
        return int(round(value)) if whole and abs(value - round(value)) < 1e-9 else value

    if scalars:
        return mix(keys[low], keys[low + 1], all(isinstance(k, int) for k in keys))
    whole = all(isinstance(v, int) for k in keys for v in k)
    return [mix(a, b, whole) for a, b in zip(keys[low], keys[low + 1])]


def _put(doc: dict, path: str, value) -> None:
    """Set the value at a dotted path. A part written as one entry or as a list of one can be named either way."""
    names = path.split(".")
    node = doc
    for depth, name in enumerate(names):
        last = depth == len(names) - 1
        if depth == 1 and names[0] == "water" and isinstance(node, dict) and "body" in node and name not in node:
            node = node["body"]  # "water.time" in a spec that was normalized before
        if isinstance(node, list) and not name.lstrip("-").isdigit() and len(node) == 1:
            node = node[0]  # "clouds.time" where clouds is a list of one
        if isinstance(node, dict) and name == "0" and "0" not in node and depth > 0:
            if last:
                break
            continue  # "clouds.0.time" where clouds is a single entry
        if isinstance(node, list):
            if not name.lstrip("-").isdigit() or not -len(node) <= int(name) < len(node):
                raise ValueError(f"sequence: {path!r} does not lead anywhere: {'.'.join(names[:depth]) or 'the spec'} is a list "
                                 f"of {len(node)}")
            key = int(name)
        elif isinstance(node, dict):
            key = name
            if not last and key not in node:
                raise ValueError(f"sequence: {path!r} does not lead anywhere: there is no {'.'.join(names[:depth + 1])!r} in the spec")
        else:
            raise ValueError(f"sequence: {path!r} does not lead anywhere: {'.'.join(names[:depth])!r} holds a single value")
        if last:
            node[key] = value
            return
        child = node[key]
        if isinstance(child, str) or child is True:
            child = node[key] = {"preset": child} if isinstance(child, str) else {}  # shorthand for a part
        node = child
    raise ValueError(f"sequence: {path!r} names a whole part, not a value in it")


def at_frame(spec: dict, index: int) -> dict:
    """The spec of one picture of a sequence, counted from 0: a copy with every varied value set.

    A spec without a sequence comes back unchanged. The copy has no ``sequence`` of its own."""
    count = frame_count(spec)
    if "sequence" not in spec or not spec["sequence"]:
        return spec
    if not 0 <= index < count:
        raise ValueError(f"the sequence has pictures 1 to {count}, not {index + 1}")
    one = json.loads(json.dumps({k: v for k, v in spec.items() if k != "sequence"}))
    vary = spec["sequence"].get("vary") or {}
    one = environments.fill(one)               # so that a value of a part that the environment chose can be varied
    if not vary:
        raise ValueError('a sequence needs "vary": the values that change, each with the list it passes through')
    for path, keys in vary.items():
        _put(one, path, _between(keys, index, count, path))
    return one


def normalize(spec: dict, base_dir: str | None = None) -> dict:
    """Fill in defaults and expand shorthand. Returns a new dict with a ``notes`` list.

    ``base_dir`` is the folder of the spec file: a species file (``"species": "my_oak.json"``) and an
    obstacle mesh (``"file": "barn.obj"``) are looked for there."""
    notes = []
    spec = environments.fill(spec)
    out = dict(spec)
    if isinstance(spec.get("environment"), dict):
        notes += spec["environment"]["notes"]
    for key in spec:
        if key not in PARTS and key != "notes":
            notes.append(f"unknown key {key!r} ignored (known: {', '.join(PARTS)})")
    out["name"] = str(spec.get("name", "scene"))
    out["seed"] = int(spec.get("seed", 1))
    season = _season(spec.get("season", "summer"), "season", notes)
    out["season"] = season
    out["sky"] = dict(spec.get("sky") or {})
    if out["sky"].get("overcast") or out["sky"].get("dusk"):
        from .sky import states
        states.state_of((0.0, 1.0, 0.0), out["sky"].get("overcast"), out["sky"].get("dusk"))             # a wrong name stops here
        for kind in states.KINDS:
            notes += [f"sky.{kind}: {n}" for n in getattr(states.resolve(kind, out["sky"].get(kind)), "notes", [])]

    def as_list(value):
        if value in (None, False):
            return []
        return list(value) if isinstance(value, (list, tuple)) else [value]

    def part(value):
        if value in (None, False):
            return None
        if value is True:
            return {}
        return {"preset": value} if isinstance(value, str) else dict(value)

    out["terrain"] = part(spec.get("terrain"))
    out["island"] = part(spec.get("island"))
    if out["island"] is not None and out["terrain"] is not None:
        notes.append("both terrain and island given; using the island")
        out["terrain"] = None
    out["litter"] = part(spec.get("litter"))
    if out["litter"] is not None and not is_time(season):
        # fallen leaves are worked out from the day each one fell, so the season has to be a day
        notes.append(f"litter needs a time of year: season {season!r} taken as {SEASON_TIMES[season]}")
        season = out["season"] = SEASON_TIMES[season]
    out["grass"] = part(spec.get("grass"))
    air = spec.get("air")
    out["air"] = None if air in (None, False) else ({"preset": air} if isinstance(air, str) else ({} if air is True else dict(air)))
    if out["air"] is not None:
        from .sky import air as air_part
        air_part.resolve(out["air"])                  # a wrong name stops here
    out["floor"] = part(spec.get("floor"))
    out["wood"] = part(spec.get("wood"))
    if out["wood"] is not None:
        from .trees import wood
        under = wood.resolve(out["wood"])             # a wrong name stops here
        if "floor" not in spec and under.floor:
            out["floor"] = {"preset": under.floor}
    out["snow"] = part(spec.get("snow"))
    out["frost"] = part(spec.get("frost"))
    out["paving"] = [part(e) for e in as_list(spec.get("paving"))]
    out["walls"] = [part(e) for e in as_list(spec.get("walls"))]
    out["clouds"] = [part(c) for c in as_list(spec.get("clouds"))]
    out["rocks"] = [part(r) for r in as_list(spec.get("rocks"))]
    if spec.get("people"):
        from .people import cast                     # needs no body file; the body is read when the scene is built
        out["people"] = cast.entries(as_list(spec["people"]), notes)
        for entry in out["people"]:
            outfit = entry.get("clothes")
            if not outfit or outfit == "none" or "count" in entry:
                continue
            if entry.get("pose") == "walk" and outfit == "suit":
                from .people.dressing.wardrobe import NO_JACKET
                raise ValueError(NO_JACKET)
            if entry.get("pose", "stand") in ("stand", "walk"):
                entry.setdefault("detail", "full")
        from .people.dressing.sew import Sewing
        sewing = Sewing.from_dict(spec.get("sewing") or {})
        out["sewing"] = sewing.to_dict()
        notes.extend(sewing.notes)
    else:
        out["people"] = []
    out["obstacles"] = [dict(o) if "shape" in o else {"shape": dict(o)} for o in as_list(spec.get("obstacles"))]
    for ob in out["obstacles"]:
        if isinstance(ob["shape"], dict) and "file" in ob["shape"]:
            ob["shape"] = {**ob["shape"], "file": _beside(ob["shape"]["file"], base_dir)}
    out["neighbors"] = part(spec.get("neighbors"))
    out["wind"] = part(spec.get("wind"))
    out["water"] = _water(as_list(spec.get("water")), notes)
    out["trees"] = expand_trees(as_list(spec.get("trees")), out["seed"], season, notes, base_dir)
    out["plants"] = expand_plants(as_list(spec.get("plants")), out["seed"], season, notes, base_dir)
    cameras = [dict(c) for c in as_list(spec.get("cameras"))] or [{"name": "main"}]
    for i, cam in enumerate(cameras):
        cam.setdefault("name", "main" if i == 0 else f"view{i + 1}")
        if out["wood"] is not None and not out["trees"] and not {"location", "look_at", "along"} & set(cam):
            # nothing in a wood asks to be framed: stand in it and look between the trunks, a little off the light
            a = math.radians(float(cam["azimuth"]) + 180.0 if "azimuth" in cam else float(out["sky"].get("sun_azimuth", 135.0)) - 12.0)
            cam.update(location=[0.0, 0.0], look_at=[round(30.0 * math.sin(a), 2), round(30.0 * math.cos(a), 2), 7.0])
            cam.setdefault("lens", 28.0)
    out["cameras"] = cameras
    render = dict(spec.get("render") or {})
    render.setdefault("quality", "preview")
    render.setdefault("resolution", [1280, 960])
    out["render"] = render
    if out["terrain"] is not None and out["terrain"].get("layout"):
        out["terrain"] = _laid_out(out)
    out["look"] = spec.get("look", DEFAULT_LOOK)
    if out["look"] not in (None, False):
        from .develop import looks
        looks.resolve(out["look"])                    # a wrong look stops here, before anything is grown
    out["scale_rod"] = bool(spec.get("scale_rod", False))
    out["keep_trees"] = _beside(spec.get("keep_trees") or None, base_dir)
    out["export"] = [str(e).lower() for e in as_list(spec.get("export"))]
    out["notes"] = notes
    return out


def _laid_out(spec: dict) -> dict:
    """The terrain of a spec with a layout: what was pointed at in the picture of the first camera gets its place, and a lake its water."""
    from .ground import terrain_layout
    from .sight import View

    land = dict(spec["terrain"])
    if terrain_layout.points_at_picture(land["layout"]):
        land["layout"] = terrain_layout.place(land["layout"], View.of_spec(spec["cameras"][0], spec["render"]))
    plan = terrain_layout.resolve(land["layout"])
    if plan.lakes or plan.islands:
        bodies = spec["water"].get("body", [])
        for body in bodies:
            if "at" not in body and body.get("kind") != "river":
                body.setdefault("level", plan.water)
        if not bodies and land.get("water_level") is None:
            land["water_level"] = plan.water
    return land


def _water(entries: list, notes: list) -> dict:
    """The water of a scene: under ``drop`` the drops of rain to follow and, if there are any, under ``body`` the ponds, lakes
    and seas. An entry with a preset is a body of water."""
    drops, bodies = [], []
    for entry in entries:
        entry = {"preset": entry} if isinstance(entry, str) else dict(entry)
        for asked, found in (("drop", drops), ("body", bodies)):
            more = entry.pop(asked, None)
            more = [] if more in (None, False) else list(more) if isinstance(more, (list, tuple)) else [more]
            found += [{"on" if asked == "drop" else "preset": m} if isinstance(m, str) else dict(m) for m in more]
        if "preset" in entry:
            bodies.append(entry)
        else:
            notes += [f"water.{key} ignored (known: drop, and for a pond, a lake or the sea a preset)" for key in entry]
    return {"drop": drops, **({"body": bodies} if bodies else {})}


def expand_trees(entries: list, seed: int, season: str, notes: list, base_dir: str | None = None) -> list[dict]:
    """Turn tree entries into one dict per tree, scattering those that ask for a ``count``."""
    trees = []
    taken: list[tuple[float, float, float]] = []
    for n, entry in enumerate(entries):
        entry = {"species": entry} if isinstance(entry, str) else dict(entry)
        entry["season"] = _season(entry.get("season", season), f"trees[{n}].season", notes, season)
        if is_time(season) and not is_time(entry["season"]):
            entry["season"] = SEASON_TIMES[entry["season"]]
        kind = _species_title(entry.get("species", "tree"))
        if str(entry.get("species", "")).lower().endswith(".json"):
            entry["species"] = _beside(entry["species"], base_dir)
        lineup = entry.pop("lineup", None)
        if lineup:
            # the same tree at several ages or in several seasons, side by side
            x0, y0 = list(entry.get("position", (0.0, 0.0)))[:2]
            gap = float(lineup.get("spacing", 10.0))
            ages = lineup.get("ages") or [entry.get("age")]
            seasons = lineup.get("seasons") or [entry["season"]]
            k = 0
            for a in ages:
                for sn in seasons:
                    one = dict(entry)
                    one.update({"position": [x0 + gap * k, y0], "season": sn, "alone": True,
                                "seed": entry.get("seed", seed * 1000 + n),
                                "name": f"{kind}_{len(trees) + 1}"})
                    if a is not None:
                        one["age"] = int(a)
                    trees.append(one)
                    k += 1
            continue
        count = int(entry.pop("count", 1))
        area = entry.pop("area", None)
        spacing = float(entry.pop("spacing", 5.0))
        age_range = entry.pop("age_range", None)
        if count <= 1 and area is None:
            pos = list(entry.get("position", (0.0, 0.0)))
            entry["position"] = [float(pos[0]), float(pos[1])] + [float(v) for v in pos[2:3]]
            entry.setdefault("seed", seed * 1000 + n)
            entry.setdefault("name", f"{kind}_{len(trees) + 1}")
            taken.append((entry["position"][0], entry["position"][1], spacing))
            trees.append(entry)
            continue
        rng = random.Random(seed * 7919 + n)
        area = area or {"center": entry.get("position", (0.0, 0.0)), "radius": spacing * math.sqrt(count)}
        placed = 0
        for attempt in range(count * 400):
            if placed >= count:
                break
            if "radius" in area:
                r = float(area["radius"]) * math.sqrt(rng.random())
                a = rng.random() * 2 * math.pi
                x, y = area["center"][0] + r * math.cos(a), area["center"][1] + r * math.sin(a)
            else:
                sx, sy = area.get("size", (20.0, 20.0))
                cx, cy = area.get("center", (0.0, 0.0))
                x, y = cx + (rng.random() - 0.5) * sx, cy + (rng.random() - 0.5) * sy
            if any(math.hypot(x - tx, y - ty) < min(spacing, ts) for tx, ty, ts in taken):
                continue
            tree = dict(entry)
            tree["position"] = [round(x, 2), round(y, 2)]
            tree["scattered"] = True
            tree["seed"] = seed * 1000 + n * 97 + placed
            if age_range:
                tree["age"] = rng.randint(int(age_range[0]), int(age_range[1]))
            tree["name"] = f"{kind}_{len(trees) + 1}"
            taken.append((x, y, spacing))
            trees.append(tree)
            placed += 1
        if placed < count:
            notes.append(f"trees[{n}]: only {placed} of {count} fit at spacing {spacing} m; enlarge the area or lower the spacing")
    return trees


def expand_plants(entries: list, seed: int, season, notes: list, base_dir: str | None = None) -> list[dict]:
    """One dict per plant, scattered and lined up as trees are. Plants know no season words, only the time of year, and their age may
    have a fraction. One that is ``on`` a tree, a rock or a wall has a ``position`` only if its entry gives one, and takes up no room."""
    from .plants import scatter
    from .plants.support import check

    word = SEASON_TIMES.get(season, season)
    named = [{"species": e} if isinstance(e, str) else dict(e) for e in entries]
    ages = [((e.get("lineup") or {}).get("ages") or [None], e.get("age_range")) for e in named]
    said: list = []
    held = [e.get("on") not in (None, "ground") for e in named]
    for n, e in enumerate(named):
        many = [key for key in ("count", "area", "lineup", "copies") if e.get(key)] if held[n] else []
        if many:
            raise ValueError(f"plants[{n}]: {many[0]} is for plants on the ground. For several on one support set \"params\": {{\"rooted\": 3}}, or write an entry for each")
    plans: dict = {}
    for n, e in enumerate(named):
        if str(e.get("species", "")).lower().endswith(".json"):
            e["species"] = _beside(e["species"], base_dir)
        scatter.check(e, f"plants[{n}]")
        if (int(e.get("count", 1)) > 1 or e.get("area")) and e.get("in") is None and not held[n] and scatter.pattern_of(e):
            # where they stand follows from the land, so for now they only get a number and an age
            count, gap = int(e.get("count", 1)), e.get("spacing")
            around = {"center": list(e.get("position", (0.0, 0.0)))[:2], "radius": float(gap or 2.0) * math.sqrt(count)}
            plans[n] = {"area": e.pop("area", None) or around, "pattern": scatter.pattern_of(e), "spacing": gap}
            e.update(spacing=0.0, area={"center": around["center"], "radius": 1.0})
    filled = {n: e.pop("area") for n, e in enumerate(named) if e.get("in") is not None and e.get("area")}
    plants = expand_trees([{**e, "entry": n, **({"spacing": 0.0} if held[n] else {})} for n, e in enumerate(named)], seed, word, said, base_dir)
    notes += [note.replace("trees[", "plants[") for note in said]
    turn: dict = {}
    for place, plant in enumerate(plants):
        n = plant.pop("entry")
        check(plant.get("on"), place, f"plants[{n}]")
        if n in plans:
            plant["plan"] = {"entry": n, **plans[n]}
        if n in filled:
            plant["area"] = filled[n]
        if held[n] and "position" not in named[n]:
            plant.pop("position")
        turn[n] = turn.get(n, -1) + 1
        lineup, between = ages[n]
        if lineup[0] is not None:                       # a line of trees counts whole years
            plant["age"] = float(lineup[turn[n] // max(len((named[n]["lineup"].get("seasons")) or [0]), 1)])
        elif between:
            low, high = float(between[0]), float(between[1])
            plant["age"] = round(low + (high - low) * random.Random(plant["seed"]).random(), 1)
    return plants
