"""The scene spec: one JSON document that describes a whole scene.

Every key is optional. A minimal spec is ``{"trees": [{"species": "english_oak"}]}``.

    {
      "name": "oak_meadow",                # used for the output folder and file names
      "seed": 1,                           # changes every random choice in the scene
      "season": "summer",                  # spring, summer, autumn or winter: trees and grass follow it.
                                           # Or a time of year from 0 to 1 (0.3 late April, 0.85 early November)
      "sky": {"sun_elevation": 35, "sun_azimuth": 140},
      "terrain": {"preset": "meadow"},     # or false for a flat plane
      "island": {"preset": "meadow"},      # instead of terrain: a floating island of soil and rock
      "trees": [
        {"species": "english_oak", "age": 45, "position": [0, 0]},
        {"species": "silver_birch", "age": 20, "count": 5,
         "area": {"center": [14, 6], "radius": 8}, "spacing": 3.5, "age_range": [12, 25]},
        {"species": "beech", "lineup": {"ages": [5, 15, 30, 60], "spacing": 12}, "position": [40, 0]}
      ],
      "grass": {"preset": "meadow"},
      "litter": true,                      # the trees' fallen and falling leaves and dead branches
      "rocks": [{"preset": "boulders", "center": [6, -4]}],
      "clouds": {"preset": "fair_weather"},
      "obstacles": [{"shape": {"type": "box", "center": [0, 12, 4], "size": [30, 0.4, 8]}}],
      "neighbors": {"distance": 6},         # shade as if the trees stood in a wood
      "wind": {"azimuth": 270, "strength": 0.4},
      "cameras": [{"name": "main", "azimuth": 20, "lens": 50}],
      "render": {"quality": "preview", "resolution": [1600, 1200]},
      "export": ["usd"],                   # also write the scene as usd, glb, fbx or obj
      "scale_rod": true
    }

Distances are meters, +Z is up, +Y is north, +X is east. Compass bearings (azimuth) are in
degrees clockwise from north. ``geosky params`` and ``geosky presets`` list what each part
accepts; docs/reference.md has the same in one file.
"""

from __future__ import annotations

import json
import os
import math
import random

SEASONS = ("spring", "summer", "autumn", "winter")
#: A day that stands for each season when a part needs a time of year: early May, mid July, late October, mid January.
SEASON_TIMES = {"spring": 0.34, "summer": 0.54, "autumn": 0.82, "winter": 0.04}
PARTS = ("sky", "terrain", "island", "trees", "grass", "litter", "rocks", "clouds", "obstacles", "neighbors", "wind", "cameras",
         "render", "scale_rod", "name", "seed", "season", "ground", "export")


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


def normalize(spec: dict, base_dir: str | None = None) -> dict:
    """Fill in defaults and expand shorthand. Returns a new dict with a ``notes`` list.

    ``base_dir`` is the folder of the spec file: a species file (``"species": "my_oak.json"``) and an
    obstacle mesh (``"file": "barn.obj"``) are looked for there."""
    notes = []
    out = dict(spec)
    for key in spec:
        if key not in PARTS and key != "notes":
            notes.append(f"unknown key {key!r} ignored (known: {', '.join(PARTS)})")
    out["name"] = str(spec.get("name", "scene"))
    out["seed"] = int(spec.get("seed", 1))
    season = _season(spec.get("season", "summer"), "season", notes)
    out["season"] = season
    out["sky"] = dict(spec.get("sky") or {})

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
    out["clouds"] = [part(c) for c in as_list(spec.get("clouds"))]
    out["rocks"] = [part(r) for r in as_list(spec.get("rocks"))]
    out["obstacles"] = [dict(o) if "shape" in o else {"shape": dict(o)} for o in as_list(spec.get("obstacles"))]
    for ob in out["obstacles"]:
        if isinstance(ob["shape"], dict) and "file" in ob["shape"]:
            ob["shape"] = {**ob["shape"], "file": _beside(ob["shape"]["file"], base_dir)}
    out["neighbors"] = part(spec.get("neighbors"))
    out["wind"] = part(spec.get("wind"))
    out["trees"] = expand_trees(as_list(spec.get("trees")), out["seed"], season, notes, base_dir)
    cameras = [dict(c) for c in as_list(spec.get("cameras"))] or [{"name": "main"}]
    for i, cam in enumerate(cameras):
        cam.setdefault("name", "main" if i == 0 else f"view{i + 1}")
    out["cameras"] = cameras
    render = dict(spec.get("render") or {})
    render.setdefault("quality", "preview")
    render.setdefault("resolution", [1280, 960])
    out["render"] = render
    out["scale_rod"] = bool(spec.get("scale_rod", False))
    out["export"] = [str(e).lower() for e in as_list(spec.get("export"))]
    out["notes"] = notes
    return out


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
