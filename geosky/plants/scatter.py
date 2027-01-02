"""Where the plants of a scatter stand. Pure NumPy.

A scatter of trees is thrown at random with a least distance. Plants follow rules that an eye knows without naming them. In the desert the roots
of a shrub keep the next one away, so large shrubs stand evenly and far apart and small ones fit between (``even``). Seedlings of a
prickly pear or an agave come up around their mother, so these stand in groups with open ground between (``clumped``). Others follow
neither (``random``). A species names its ``pattern`` in species.py and an entry of the spec may name another. Species of the first round have none
unless the entry asks, and stand where they always stood.

No scattered plant stands in water unless it lives there, and one that lives in water stands nowhere else.
"""

from __future__ import annotations

import math

import numpy as np

from . import species
from .waterside import Waters

PATTERNS = ("even", "clumped", "random")
#: an area in which to scatter: the keys it may have
AREAS = (("center", "radius"), ("center", "size"), ("from", "bearing", "angle", "near", "far"))
#: meters of a plant's foot to dry ground, for plants that do not stand in water
SHORE = 0.03


def check(entry: dict, name: str) -> None:
    """Raise an error for an entry of ``plants`` whose ``pattern``, ``in``, ``area`` or ``exclude`` cannot be read."""
    if entry.get("pattern") not in (None, *PATTERNS):
        raise ValueError(f"{name}.pattern: {entry['pattern']!r} is not one of {', '.join(PATTERNS)}")
    water = entry.get("in")
    if water is not None and not (isinstance(water, str) and water.partition(".")[0] == "water" and water.partition(".")[2].isdigit()):
        raise ValueError(f"{name}.in: {water!r} is no water of this scene; use water.0 for the first")
    if water is not None and not lives_in_water(species.resolve(entry)):
        raise ValueError(f"{name}.in: {species.title(entry.get('species'))} is no water plant")
    if water is not None and int(entry.get("count", 1)) > 1:
        raise ValueError(f"{name}.count: one entry with \"in\" fills the whole shore by itself; leave count out, or leave \"in\" out and give an area")
    if entry.get("copies") and lives_in_water(species.resolve(entry)):
        raise ValueError(f"{name}.copies: a stand in water follows the bed under it and cannot be copied; use \"count\" or \"in\"")
    area = entry.get("area")
    if area is not None and not any(set(area) <= set(keys) for keys in AREAS):
        raise ValueError(f"{name}.area: {', '.join(area)} do not go together. Use " + "; or ".join(", ".join(keys) for keys in AREAS))
    for spot in entry.get("exclude") or []:
        if not {"x", "y", "radius"} <= set(spot):
            raise ValueError(f"{name}.exclude: each place needs x, y and radius")


def pattern_of(entry: dict) -> str | None:
    """How a scattered entry is laid out: what it says itself, or what its species does."""
    return entry.get("pattern") or species.find(entry.get("species", "saguaro")).get("pattern")


def lives_in_water(found: dict) -> bool:
    return hasattr(found["params"], "deepest")


# ------------------------------------------------------------------------------------------ areas

def inside(area: dict | None, x, y) -> np.ndarray:
    """True at points of the world that lie in an area of a spec."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not area:
        return np.ones(np.broadcast_shapes(x.shape, y.shape), bool)
    if "from" in area:
        dx, dy = x - area["from"][0], y - area["from"][1]
        off = (np.degrees(np.arctan2(dx, dy)) - float(area.get("bearing", 0.0)) + 180.0) % 360.0 - 180.0
        far = np.hypot(dx, dy)
        return (np.abs(off) <= 0.5 * float(area.get("angle", 60.0))) & (far >= float(area.get("near", 0.0))) & (far <= float(area.get("far", 100.0)))
    cx, cy = area.get("center", (0.0, 0.0))
    if "radius" in area:
        return np.hypot(x - cx, y - cy) <= float(area["radius"])
    w, h = area.get("size", (20.0, 20.0))
    return (np.abs(x - cx) <= 0.5 * w) & (np.abs(y - cy) <= 0.5 * h)


def box_of(area: dict) -> tuple[float, float, float, float]:
    """West, south, east and north end of an area."""
    if "from" in area:
        (x, y), far, near = area["from"], float(area.get("far", 100.0)), float(area.get("near", 0.0))
        a = np.radians(float(area.get("bearing", 0.0)) + 0.5 * float(area.get("angle", 60.0)) * np.linspace(-1.0, 1.0, 33))
        px, py = np.r_[x + far * np.sin(a), x + near * np.sin(a)], np.r_[y + far * np.cos(a), y + near * np.cos(a)]
        return px.min(), py.min(), px.max(), py.max()
    cx, cy = area.get("center", (0.0, 0.0))
    w, h = (2.0 * float(area["radius"]),) * 2 if "radius" in area else area.get("size", (20.0, 20.0))
    return cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h


class Open:
    """Where an entry allows plants: in its ``area`` and outside the places that it excludes."""

    def __init__(self, entry: dict):
        self.area = entry.get("area") if entry.get("in") is not None else None
        self.closed = [(float(s["x"]), float(s["y"]), float(s["radius"])) for s in entry.get("exclude") or []]

    def __call__(self, x, y) -> np.ndarray:
        open_ = inside(self.area, x, y)
        for cx, cy, radius in self.closed:
            open_ = open_ & (np.hypot(x - cx, y - cy) >= radius)
        return open_


def room(entry: dict, waters: Waters) -> tuple[float, float, float, float] | None:
    """The ground that a plant ``in`` a water has to itself, as a box. None for an entry that is in none."""
    if entry.get("in") is None:
        return None
    number = int(entry["in"].partition(".")[2])
    if number >= len(waters.pools):
        raise ValueError(f"{entry['name']}: there is no {entry['in']} in this scene" + ("" if waters.pools else ": it has no pond or lake on its land"))
    box, area = waters.box(number), entry.get("area")
    if area:
        own = box_of(area)
        box = own if box is None else (max(box[0], own[0]), max(box[1], own[1]), min(box[2], own[2]), min(box[3], own[3]))
    elif box is None:
        raise ValueError(f"{entry['name']}: {entry['in']} has no end, so say with \"area\" which part of its shore to take")
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"{entry['name']}: its \"area\" does not touch {entry['in']}")
    return box


# ----------------------------------------------------------------------------------------- placing

def reach(found: dict, age: float) -> float:
    """About half the width of a plant at an age, in meters, without growing it."""
    p, module = found["params"], found["module"]
    if hasattr(module, "reach_at"):
        return float(module.reach_at(p, age))
    if found["form"] == "pads":
        return 0.12 + p.reach * min(1.0, age / 14.0)
    if found["form"] == "rosette":
        return 0.9 * p.leaf_length * age / (age + 0.6 * p.half_grown)
    if found["form"] == "ribbed":
        return 0.5 * p.girth * age / (age + 20.0) + (1.0 * p.arm_out if age > p.arm_age and p.arms else 0.0)
    return 0.5


def settle(entries: list[dict], waters: Waters, ground_at=None, seed: int = 0, notes: list | None = None, solid=()) -> list[dict]:
    """The entries with the places of every scatter worked out for this land. ``solid`` are trunks and stones to keep clear of, as x, y and radius.
    Those for which there is no place are marked ``left_out``."""
    notes = notes if notes is not None else []
    out, groups = [dict(e) for e in entries], {}
    taken = [(float(e["position"][0]), float(e["position"][1]), reach(f, f["age"])) for e in out if not e.get("scattered") and e.get("position") and e.get("on") in (None, "ground") for f in [species.resolve(e)]]
    drowned = 0
    for k, e in enumerate(out):
        if e.get("plan"):
            groups.setdefault(e["plan"]["entry"], []).append(k)
        elif e.get("scattered"):                                           # as trees are thrown
            x, y = e["position"][:2]
            if float(waters.depth(x, y)) > 0.0:
                e["left_out"], drowned = True, drowned + 1
            else:
                taken.append((float(x), float(y), 0.3))
    for group, members in groups.items():
        plan = out[members[0]]["plan"]
        rng = np.random.default_rng([seed & 0x7FFFFFFF, 9100 + int(group)])
        found = [species.resolve(out[k]) for k in members]
        size = np.array([reach(f, f["age"]) for f in found])
        places = _lay(plan, size, found[0], waters, rng, taken + list(solid), Open(out[members[0]]))
        for k, spot in zip(members, places):
            if spot is None:
                out[k]["left_out"] = True
            else:
                out[k]["position"] = [round(float(spot[0]), 3), round(float(spot[1]), 3)]
        missing = sum(spot is None for spot in places)
        taken += [(float(s[0]), float(s[1]), float(r)) for s, r in zip(places, size) if s is not None]
        if missing:
            why = f" in {found[0]['params'].shallowest:g} to {found[0]['params'].deepest:g} m of water" if lives_in_water(found[0]) else ""
            notes.append(f"plants[{group}]: {missing} of {len(members)} found no room{why}; enlarge the area or lower the spacing")
    if drowned:
        notes.append(f"{drowned} of the scattered plants would have stood in water and were left out")
    return out


def _lay(plan: dict, size: np.ndarray, found: dict, waters: Waters, rng, taken: list, open_) -> list:
    """A place for each plant of a scatter, given their ``size`` (half widths), or None where there is no room."""
    area, pattern, spacing = plan["area"], plan["pattern"], plan.get("spacing")
    box, wet = box_of(area), lives_in_water(found)

    def fits(x, y):
        good = inside(area, x, y) & open_(x, y)
        depth = waters.depth(x, y)
        if wet:
            p = found["params"]
            soft = 0.15 * (p.deepest - p.shallowest)
            return good & ((depth > p.shallowest + soft) & (depth < p.deepest - soft) if waters else True)
        return good & (depth < -SHORE)

    mean = float(np.mean(size)) or 1.0
    # what a plant claims for itself: in the open desert its roots reach far beyond its crown
    claim = 1.5 * size ** 0.8 * mean ** 0.2 if pattern == "even" else 0.85 * size
    if spacing:
        claim = 0.5 * float(spacing) * (size / mean) ** (0.6 if pattern == "even" else 0.3)
    px, py, pr = (np.array([t[i] for t in taken], float) for i in range(3))
    # two claims touch at most, and ``crown`` is how near strangers come
    crown = 0.9 * size
    places: list = [None] * len(size)
    order = np.argsort(-size * (1.0 + 0.3 * rng.random(len(size))), kind="stable")
    mothers: list = []
    for k in order:
        for attempt in range(14):
            slack = 1.0 if attempt < 7 else 1.0 - 0.07 * (attempt - 6)
            m = 48
            near_mother = pattern == "clumped" and mothers and rng.random() < 0.72
            if near_mother:
                mx, my, mr = mothers[int(rng.integers(len(mothers)))]
                a, r = rng.uniform(0.0, 2.0 * np.pi, m), (mr + size[k]) * (0.75 + rng.exponential(0.75, m))
                x, y = mx + r * np.cos(a), my + r * np.sin(a)
            else:
                x, y = rng.uniform(box[0], box[2], m), rng.uniform(box[1], box[3], m)
            good = fits(x, y)
            if good.any() and len(px):
                gap = np.hypot(x[good][:, None] - px, y[good][:, None] - py)
                good[good] = (gap >= slack * (pr + (claim[k] if pattern != "clumped" else 0.75 * claim[k]))).all(axis=1)
            if good.any():
                i = int(np.nonzero(good)[0][0])
                places[k] = (x[i], y[i])
                own = claim[k] if pattern != "clumped" else 0.75 * crown[k]
                px, py, pr = np.r_[px, x[i]], np.r_[py, y[i]], np.r_[pr, own]
                if not near_mother:
                    mothers.append((x[i], y[i], size[k]))
                break
    return places


def copies(entry: dict, waters: Waters, seed: int = 0) -> dict | list:
    """The ``copies`` of an entry with the places that its pattern gives. Without a pattern they come back as they are."""
    asked = entry["copies"]
    if not isinstance(asked, dict) or "places" in asked or not (asked.get("pattern") or species.find(entry.get("species", "saguaro")).get("pattern")):
        return asked
    found = species.resolve(entry)
    count, size = int(asked.get("count", 5)), reach(found, found["age"])
    area = asked.get("area") or {"center": entry["position"][:2], "radius": 3.0 * size * math.sqrt(count)}
    plan = {"area": area, "pattern": asked.get("pattern") or pattern_of(entry), "spacing": asked.get("spacing")}
    rng = np.random.default_rng([seed & 0x7FFFFFFF, 9200])
    at = entry["position"]
    made = _lay(plan, np.full(count, size) * rng.uniform(0.9, 1.1, count), found, waters, rng, [(at[0], at[1], size)], Open(entry))
    return {**asked, "places": [[float(s[0]), float(s[1])] for s in made if s is not None]}


def remarks(entry: dict, body, place) -> list[str]:
    """What to say about a water plant that found no place to live."""
    p = getattr(body, "p", None)
    if not hasattr(p, "deepest") or not place.waters or sum(body.facts().get(k, 0) for k in ("shoots", "shoots_of_last_year", "crowns")) > 0:
        return []
    deep = float(np.ravel(place.depth(0.0, 0.0))[0])
    where = "there is no water near" if deep < -50.0 else f"its place is {-deep:.2f} m above the water" if deep < 0.0 else f"its place is in {deep:.2f} m of water"
    return [f"{entry['name']}: nothing of it grows here; {where}, and it lives in {p.shallowest:g} to {p.deepest:g} m. Move it, or set \"in\": \"water.0\""]
