"""Who is in a scene, where they stand and how finely each is drawn. NumPy only; ``figures.py`` draws them in Blender.

    entries = cast.entries(spec["people"], notes)                    # checked and with defaults, as spec.normalize does
    people = cast.draw(entries, seed, site, notes)                   # one Person for each, on free ground
    level = cast.level_for(person, views)                            # by the camera that needs them finest

An entry of ``people`` is one person, or a group when it has a ``count``. In a group ``look``, ``skin``, ``hair``, ``pose``, ``expression``
and ``suit`` may be lists, and every person draws one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..paramset import P, ParamSet
from . import age as years, features
from .sculpt import eyes as sculpt_eyes, lip_tone

LOOKS = ("woman", "man")
#: shoes of people who were not given any, and how common they are: model, color of the upper (None is the model's own), weight
SHOES = (("sneaker", None, 5), ("sneaker", (0.030, 0.030, 0.032), 4), ("sneaker", (0.030, 0.042, 0.080), 2), ("sneaker", (0.20, 0.20, 0.19), 2),
         ("sneaker", (0.075, 0.080, 0.050), 1), ("leather", None, 3), ("leather", (0.012, 0.011, 0.011), 3), ("leather", (0.17, 0.085, 0.038), 1))
#: muted colors for the plain suits of a group, linear RGB: blue-black, slate, olive, umber, wine, moss gray, stone gray, dusty blue. Nothing
#: near a skin color, which reads as bare from afar
SUITS = ((0.025, 0.030, 0.038), (0.070, 0.080, 0.092), (0.075, 0.078, 0.042), (0.095, 0.062, 0.040), (0.075, 0.026, 0.030),
         (0.060, 0.078, 0.060), (0.150, 0.155, 0.150), (0.065, 0.095, 0.140))
#: how tall a person is in the picture, in pixels, down to which each level is drawn. Below the last it is level 4.
FULL, STEPS = 300.0, ((130.0, 1), (62.0, 2), (26.0, 3))
#: room a person takes on the ground, and the height kept clear of branches, in meters
ROOM, HEADROOM = 0.32, 2.0
#: steepest ground anyone is put on, in degrees
STEEP = 30.0
#: what the people of a group do, unless it says
HABITS = {"area": (("stand", 0.36), ("hands_on_hips", 0.07), ("walk", 0.27), ("sit_ground", 0.26), ("look_up", 0.04)), "path": (("walk", 1.0),)}


@dataclass
class PeopleParams(ParamSet):
    who: dict = P(None, doc='A mix of weights to draw people from: {"sex": {"woman": 1, "man": 1}, "ancestry": {...}, "age": [25, 60], "build": {...}}, or the name of one, such as "large_city". `geosky params population` lists the fields. What else is given here (look, age, skin, hair, eyes, traits) wins over it. Left out, a group is a broad mix of the world.', group="who")
    look: str = P("", doc="woman or man, the traits to start from. Left out, the seed decides.", group="who")
    seed: int = P(None, 0, None, "Who it is: another number is another person of the same look.", "who")
    variety: float = P(0.6, 0.0, 1.2, "How far people of one look differ. 0 is the ordinary one, above 1 are rare shapes.", "who")
    age: float = P(None, 20, 85, "Years, 20 to 85: face, skin and hair follow. Left out, someone of 25.", "who")
    traits: dict = P(None, doc='Body and face by name, in standard deviations: {"height": 1, "jaw_width": -1}. people/traits.py lists them.', group="who")
    skin: float = P(None, doc='How dark the skin is, 0 to 1, or the parameters of `geosky params skin`: {"melanin": 0.4, "age": 0.6}. Left out, it is drawn.', group="who")
    hair: str = P(None, doc='A cut, such as "crop" or "bob", or the parameters of `geosky params hair`. Left out, it goes with the look and the skin.', group="who")
    eyes: dict = P(None, doc="Parameters of `geosky params eyes`.", group="who")
    sculpt: dict = P(None, doc='Bones, lids, lips and nose beyond the traits, the parameters of `geosky params sculpt`: {"lean": 0.5}. Seen on a person near a camera.', group="who")
    hands: dict = P(None, doc="Parameters of `geosky params hands`.", group="who")
    expression: str = P("relaxed", doc='A whole face ("laugh") or controls ({"smile": 0.6}); people/expression.py lists them. Seen on a person near a camera.', group="who")
    suit: str = P(None, doc='Color of the plain suit: "#4a5240", or linear RGB. Left out, a muted one is drawn; false leaves it off.', group="who")
    shoes: str = P(None, doc='sneaker, leather, or the parameters of `geosky params shoes`: {"model": "sneaker", "color": [0.03, 0.05, 0.12]}. A list in a group. Left out, a pair is drawn; false is barefoot.', group="who")
    pose: str = P("", doc="What they do: people/poses.py lists the names. A list of names in a group. Left out, one stands and a group does a bit of everything.", group="pose")
    moment: int = P(None, 0, None, "Which moment of a pose that has several: walk has 0 to 5, sit_ground 0 and 1. Left out, the seed draws it.", "pose")
    on: str = P(None, doc='What someone sits on or leans against: "rocks.0", "trees.0". A height in meters for sit is a bench of that height (0.45).', group="pose")
    look_at: str = P(None, doc='Where the eyes and the head turn: the name of a camera, "people.1", or a point [x, y, z].', group="pose")
    position: list = P(None, doc="[x, y] in meters. The feet stand on the ground there; whoever would stand in a trunk, a rock or water is moved aside, with a note.", group="place")
    facing: float = P(None, doc="Compass bearing the person faces, in degrees: 180 is south. Left out, toward look_at, along the path, or drawn.", group="place")
    count: int = P(None, 1, 2000, "Makes the entry a group of so many.", "group")
    area: dict = P(None, doc='Where a group is: {"center": [x, y], "radius": 20}, a "size" [x, y] in place of the radius, or {"view": "main", "near": 8, "far": 150} for the ground a camera sees.', group="group")
    path: list = P(None, doc="Points [[x, y], ...] a group walks along, both ways.", group="group")
    path_width: float = P(1.6, 0.0, 50.0, "How wide that path is, in meters.", "group")
    spacing: float = P(1.6, 0.5, 100.0, "Least distance between people who do not belong together, in meters.", "group")
    together: float = P(0.6, 0.0, 1.0, "Share of a group in twos and threes who face each other or walk side by side.", "group")
    skin_range: list = P([0.05, 0.85], doc="Lightest and darkest skin drawn in a group.", group="group")
    subject: bool = P(None, doc="true: cameras without a place of their own frame this person or group. In a scene of nothing but people they do anyway.", group="detail")
    age_range: list = P(None, doc="Youngest and oldest of a group, such as [20, 75]. Left out, as common as they are.", group="group")
    detail: str = P("auto", doc='"auto" draws each person as finely as the cameras need. "full", or 1 to 4 (400 points), says it yourself.', group="detail")


def entries(value, notes: list) -> list[dict]:
    """The ``people`` of a spec: checked, clamped and as a list. What is not known is left out with a note."""
    if value in (None, False):
        return []
    known = {f["name"]: f for f in PeopleParams().describe()}
    out = []
    for n, entry in enumerate(value if isinstance(value, (list, tuple)) else [value]):
        entry = {"look": entry} if isinstance(entry, str) else {} if entry is True else {"count": entry} if isinstance(entry, int) else dict(entry)
        for key in [k for k in entry if k not in known]:
            notes.append(f"people[{n}].{key} ignored (known: {', '.join(known)})")
            del entry[key]
        for key, value_ in entry.items():
            lo, hi = known[key]["min"], known[key]["max"]
            if isinstance(value_, (int, float)) and not isinstance(value_, bool) and (lo is not None and value_ < lo or hi is not None and value_ > hi):
                entry[key] = lo if lo is not None and value_ < lo else hi
                notes.append(f"people[{n}].{key} {value_} is outside {lo} to {hi}; using {entry[key]}")
        from .poses import POSES
        for key, choices in (("look", LOOKS), ("pose", POSES)):
            asked = entry.get(key) or []
            wrong = [str(v) for v in (asked if isinstance(asked, (list, tuple)) else [asked]) if v not in choices]
            if wrong:
                raise ValueError(f"people[{n}].{key}: {', '.join(wrong)} is not known; there are {', '.join(choices)}")
        if entry.get("who") is not None:
            if _population() is None:
                notes.append(f"people[{n}].who needs geosky/people/population.py, which is not here; look, age, skin and hair say who it is")
            else:
                _population().read({"preset": entry["who"]} if isinstance(entry["who"], str) else entry["who"])            # what is wrong is said now
        if "path" in entry and (not isinstance(entry["path"], (list, tuple)) or len(entry["path"]) < 2):
            raise ValueError(f"people[{n}].path needs two or more points [x, y]")
        if entry.get("detail", "auto") not in ("auto", "full", 1, 2, 3, 4):
            raise ValueError(f'people[{n}].detail is "auto", "full" or 1 to 4, not {entry["detail"]!r}')
        if entry.get("shoes") not in (None, True, False):
            from .shoes import chosen
            for one in entry["shoes"] if isinstance(entry["shoes"], (list, tuple)) else [entry["shoes"]]:
                try:
                    made = chosen(one)
                except (ValueError, TypeError, AttributeError) as wrong:
                    raise ValueError(f"people[{n}].shoes: {wrong}") from None
                notes += [f"people[{n}].shoes: {note}" for note in (made.notes if made else [])]
        if any(k in entry for k in ("path", "area")) and "count" not in entry:
            entry["count"] = 6
        out.append(entry)
    return out


@dataclass
class Person:
    """One person of the scene. ``position`` is [x, y], ``facing`` a bearing in degrees."""

    name: str
    entry: int
    seed: int
    look: str
    position: list
    facing: float
    pose: str = "stand"
    moment: int | None = None
    variety: float = 0.6
    age: float | None = None
    identity: object = None                                                  # numbers, or a ``Who`` of population.py
    traits: dict = field(default_factory=dict)
    skin: dict = field(default_factory=dict)
    hair: dict = field(default_factory=dict)
    eyes: dict = field(default_factory=dict)
    sculpt: dict | None = None
    details: dict = field(default_factory=dict)
    hands: dict = field(default_factory=dict)
    expression: object = "relaxed"
    suit: object = None
    shoes: object = None
    on: object = None
    look_at: object = None
    detail: object = "auto"

    @property
    def turn(self) -> float:
        """Radians the body, which is made facing south, is turned about the upright."""
        return math.radians(180.0 - self.facing)


class Site:
    """The ground and what stands on it. ``trunks`` and ``rocks`` are circles (x, y, radius), ``branches`` points (x, y, z) with a radius."""

    def __init__(self, sampler=None, trunks=(), rocks=(), branches=None, on_ground=None):
        self.sampler, self.on_ground = sampler, on_ground
        self.circles = np.array([*trunks, *rocks], float).reshape(-1, 3)
        self.branches = np.zeros((0, 4)) if branches is None else np.asarray(branches, float).reshape(-1, 4)
        self.taken = np.zeros((0, 3))

    def height(self, x, y):
        if self.sampler is None:
            return np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)))
        return np.asarray(self.sampler.height_at(x, y), float)

    def around(self, person):
        """The ground as the person has it around them: height over their own place, for ``poses.solve``."""
        c, s = math.cos(person.turn), math.sin(person.turn)
        px, py = person.position[:2]
        base = float(self.height(px, py))
        return lambda x, y: self.height(px + c * np.asarray(x) - s * np.asarray(y), py + s * np.asarray(x) + c * np.asarray(y)) - base

    def problem(self, x: float, y: float, room: float = ROOM, spacing: float = 0.0) -> str | None:
        """Why nobody can be here, or None."""
        if self.on_ground is not None and not bool(np.all(self.on_ground(x, y))):
            return "off the edge of the island"
        if self.sampler is not None:
            if getattr(self.sampler, "under_water", None) is not None and bool(np.any(self.sampler.under_water(x, y))):
                return "in water"
            if float(self.sampler.slope_at(x, y)) > STEEP:
                return "too steep"
        if len(self.circles) and (np.hypot(self.circles[:, 0] - x, self.circles[:, 1] - y) < self.circles[:, 2] + room).any():
            return "in a trunk or a rock"
        if len(self.branches):
            near = np.hypot(self.branches[:, 0] - x, self.branches[:, 1] - y) < self.branches[:, 3] + 0.6 * room
            if near.any() and (self.branches[near, 2] - self.branches[near, 3] - float(self.height(x, y)) < HEADROOM).any():
                return "in the branches of a tree"
        if len(self.taken) and (np.hypot(self.taken[:, 0] - x, self.taken[:, 1] - y) < np.maximum(self.taken[:, 2], spacing) if spacing
                                else np.hypot(self.taken[:, 0] - x, self.taken[:, 1] - y) < 2 * ROOM).any():
            return "where someone else is"
        return None

    def free_near(self, x, y, room=ROOM):
        """The nearest free place around a point, and what was wrong with the point itself."""
        wrong = self.problem(x, y, room)
        if wrong is None:
            return x, y, None
        for r in np.arange(0.2, 12.0, 0.2):
            for a in np.arange(0.0, 2 * np.pi, 0.4 / max(r, 0.4)) + r:
                if self.problem(x + r * math.cos(a), y + r * math.sin(a), room) is None:
                    return x + r * math.cos(a), y + r * math.sin(a), wrong
        return x, y, wrong

    def take(self, x, y, spacing=0.0):
        self.taken = np.vstack([self.taken, [x, y, spacing]])


def _one(value, rng):
    """One of a list, or the value itself."""
    return value[int(rng.integers(len(value)))] if isinstance(value, (list, tuple)) and len(value) else value


def linear(color) -> tuple:
    """A color as linear RGB: "#4a5240" as in a web page, or three numbers as they are."""
    if isinstance(color, str):
        if len(color) != 7 or color[0] != "#":
            raise ValueError(f'a color is "#rrggbb" or three numbers, not {color!r}')
        c = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
        return tuple(float(v) for v in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))
    return tuple(float(v) for v in color)


def draw_who(entry: dict, seeds: list, group: bool) -> list[dict]:
    """WHO people are, and nothing else, a dict for each seed: look, variety, traits, age, skin, hair, eyes and ``identity``. Where people stand and
    what they do does not come in here.

    With ``population.py`` a group, and one person with a ``who``, are drawn from that mix of weights ("world" if none is given); what else the
    entry says wins over it. Without that module, and for one person without ``who``, the short way of ``_plain_who`` does."""
    people = _population() if group or entry.get("who") is not None else None
    if people is None:
        return [_plain_who(entry, seed, group) for seed in seeds]
    mix = entry.get("who") or {}
    mix = {"preset": mix} if isinstance(mix, str) else dict(mix)
    weights = lambda v: {str(one): v.count(one) for one in v} if isinstance(v, (list, tuple)) else v
    if entry.get("look"):
        mix["sex"] = weights(entry["look"])
    if entry.get("age_range") and group:
        mix["age"] = list(entry["age_range"])
    if entry.get("variety") is not None:
        mix["variety"] = entry["variety"]
    for key in ("skin", "hair", "eyes", "traits", "age"):
        if entry.get(key) is not None and not isinstance(entry[key], (list, tuple)):
            mix[key] = entry[key]
    drawn = people.draw_group(None, mix, len(seeds), seeds[0]) if group else [people.draw(None, mix, seeds[0])]
    out = []
    for one, seed in zip(drawn, seeds):
        rng = np.random.default_rng([seed, 2203])
        skin, hair, age = dict(one.skin), dict(one.hair), one.age
        if isinstance(entry.get("skin"), (list, tuple)):                      # a list: everybody draws one
            asked = _one(entry["skin"], rng)
            skin.update(asked if isinstance(asked, dict) else {"melanin": float(asked)})
        elif group and "skin_range" in entry and entry.get("skin") is None:
            skin["melanin"] = float(np.clip(skin.get("melanin", 0.3), *sorted(entry["skin_range"])))
        if isinstance(entry.get("hair"), (list, tuple)):
            asked = _one(entry["hair"], rng)
            hair.update(asked if isinstance(asked, dict) else {"style": asked})
        if isinstance(entry.get("age"), (list, tuple)):
            age = float(_one(entry["age"], rng))
        eyes = {**one.eyes, **sculpt_eyes(entry.get("sculpt")), **(mix.get("eyes") or {})}
        out.append(dict(look=one.look, variety=0.0, traits={}, age=age, skin=skin, hair=hair, eyes=eyes,
                        details=one.features(entry.get("sculpt")).to_dict(), identity=one))
    return out


def _population():
    try:
        from . import population
    except ImportError:
        return None
    return population


def _plain_who(entry: dict, seed: int, group: bool) -> dict:
    """Someone drawn from the entry alone: a look, a skin and a haircut that go together."""
    rng = np.random.default_rng([seed, 2203])
    look = _one(entry.get("look") or list(LOOKS), rng)
    skin = _one(entry.get("skin"), rng)
    low, high = entry.get("skin_range", PeopleParams().skin_range) if group else (0.1, 0.6)
    drawn = float(low + (high - low) * rng.beta(1.2, 1.9))
    skin = dict(skin) if isinstance(skin, dict) else {"melanin": float(skin)} if skin is not None else {}
    skin.setdefault("melanin", drawn)
    skin.setdefault("seed", seed)
    skin.setdefault("lips", lip_tone(skin["melanin"], seed, look))
    hair = _one(entry.get("hair"), rng)
    hair = dict(hair) if isinstance(hair, dict) else {"style": hair} if hair else {}
    luck = rng.random()
    hair.setdefault("style", ("lob" if luck < 0.6 else "layers") if look == "woman" else "textured" if luck < 0.3 else "side part")
    if look == "woman" and hair["style"] == "buzz" and "own_line" not in hair:
        hair.setdefault("recession", 0.15)                                                         # nothing hides the line then, and it is rounder in women
    dark = float(np.clip(rng.normal(0.42 + 0.75 * skin["melanin"], 0.14), 0.18, 0.95))              # fair hair hardly goes with dark skin
    gray = float(rng.random() < 0.18) * float(rng.uniform(0.2, 0.9))
    age = _one(entry.get("age"), rng)
    if age is None and entry.get("age_range") and group:
        age = float(rng.uniform(*entry["age_range"]))
    if age is not None and not 20 <= age <= 85:
        raise ValueError(f"people: age {age:g} is not between 20 and 85; people here are adults")
    for key, value in (("pigment", dark), ("gray", gray if group else 0.0), ("seed", seed)):
        if key != "gray" or age is None:                                                          # gray comes with the years then
            hair.setdefault(key, value)
    variety = float(entry.get("variety", 0.6))
    traits = dict(entry.get("traits") or {})
    from .traits import face_seed
    seed = face_seed(look, seed)
    base = {**features.eyes(seed, skin["melanin"], variety), **sculpt_eyes(entry.get("sculpt"))}
    eyes = {**years.aged_eyes(base, years.defaults(age, look, skin)["eyes"]), **(entry.get("eyes") or {})}
    return dict(look=look, variety=variety, traits=traits, age=age, skin=skin, hair=hair, eyes=eyes,
                details=features.draw(seed, variety, given=traits, sculpt=entry.get("sculpt")).to_dict())


def _seed(entry: dict, n: int, k: int, seed: int) -> int:
    return int(entry["seed"]) + k if entry.get("seed") is not None else seed * 1000 + 131 * n + k


def _somebody(entry: dict, n: int, k: int, seed: int, group: bool, who: dict) -> dict:
    """Everything about a person but where: who it is, and what they wear and do."""
    own = _seed(entry, n, k, seed)
    rng = np.random.default_rng([own, 4409])
    suit = entry.get("suit")
    if isinstance(suit, (list, tuple)) and suit and not isinstance(suit[0], (int, float)):
        suit = _one(suit, rng)
    if suit is None or suit is True:                                                              # each unlike those drawn just before
        base = np.array(SUITS[(3 * k + seed + n) % len(SUITS)] if group else SUITS[0])
        suit = tuple(float(v) for v in base * (np.exp(rng.normal(0.0, 0.16)) if group else 1.0) * (1 + (rng.normal(0.0, 0.05, 3) if group else 0)))
    elif suit is not False:
        suit = linear(suit)
    shoes = entry.get("shoes")
    if shoes is None or shoes is True:
        rng = np.random.default_rng([own, 6151])                                                  # apart, so that nothing else of a person changes
        weights = np.array([w for *_, w in SHOES], float)
        model, color, _ = SHOES[int(rng.choice(len(SHOES), p=weights / weights.sum()))]
        shoes = {"model": model, **({"color": color} if color else {})}
    else:
        shoes = _one(shoes, np.random.default_rng([own, 6151]))
    sculpt = dict(entry["sculpt"]) if entry.get("sculpt") is not None else None
    return dict(entry=n, seed=own, **who, shoes=shoes, sculpt=sculpt, hands=dict(entry.get("hands") or {}), suit=suit, on=entry.get("on"),
                expression=_one(entry.get("expression", "relaxed"), rng), look_at=entry.get("look_at"), detail=entry.get("detail", "auto"),
                moment=entry.get("moment"))


def _bearing(dx, dy) -> float:
    return math.degrees(math.atan2(dx, dy)) % 360.0


def draw(given: list[dict], seed: int, site: Site, notes: list, views: dict | None = None, which=None) -> list[Person]:
    """The people of all entries (or of those numbered ``which``), each on free ground. ``views`` maps a camera's name to its ``View``, for
    groups placed in one."""
    out = []
    for n, entry in enumerate(given):
        if which is not None and n not in which:
            continue
        if "count" in entry:
            out += _group(entry, n, seed, site, notes, views or {})
            continue
        who = _somebody(entry, n, 0, seed, False, draw_who(entry, [_seed(entry, n, 0, seed)], False)[0])
        rng = np.random.default_rng([who["seed"], 71])
        pose = entry.get("pose") or "stand"
        pose = _one(pose, rng)
        x, y = [float(v) for v in (entry.get("position") or (0.0, 0.0))[:2]]
        if not (pose in ("sit", "lean") and isinstance(entry.get("on"), str)):              # whoever has a seat gets the place from it
            x, y, wrong = site.free_near(x, y)
            if wrong:
                notes.append(f"people[{n}] would stand {wrong}: moved to [{x:.1f}, {y:.1f}]" if wrong != "too steep" else
                             f"people[{n}] stood on ground steeper than {STEEP:.0f} degrees: moved to [{x:.1f}, {y:.1f}]")
        facing = entry.get("facing")
        out.append(Person(name=f"person_{n + 1}", position=[x, y], facing=float(facing) if facing is not None else float("nan"), pose=pose, **who))
        site.take(x, y)
    return out


def _group(entry, n, seed, site, notes, views) -> list[Person]:
    count, spacing = int(entry["count"]), float(entry.get("spacing", 1.6))
    rng = np.random.default_rng([seed, n, 9001] if entry.get("seed") is None else [int(entry["seed"]), 9001])
    path = np.array(entry["path"], float)[:, :2] if "path" in entry else None
    area = dict(entry.get("area") or {"center": entry.get("position") or (0.0, 0.0), "radius": max(3.0, 1.6 * spacing * math.sqrt(count))})
    if path is None and "view" in area and area["view"] not in views:
        raise ValueError(f"people[{n}].area.view: no camera {area['view']!r}; there are {', '.join(views)}")
    habits = HABITS["path" if path is not None else "area"]
    poses = entry.get("pose")
    poses = (poses,) if isinstance(poses, str) and poses else poses
    out, tries = [], 0
    who = draw_who(entry, [_seed(entry, n, k, seed) for k in range(count)], True)

    def spot():
        if path is not None:
            legs = np.linalg.norm(np.diff(path, axis=0), axis=1)
            s = rng.random() * legs.sum()
            i = min(int(np.searchsorted(np.cumsum(legs), s)), len(legs) - 1)
            t = (s - np.concatenate([[0], np.cumsum(legs)])[i]) / max(legs[i], 1e-9)
            way = (path[i + 1] - path[i]) / max(legs[i], 1e-9)
            back = rng.random() < 0.5
            side = (rng.random() * 0.5) * float(entry.get("path_width", 1.6)) * (-1 if back else 1)       # each keeps to the right
            x, y = path[i] + t * (path[i + 1] - path[i]) + side * np.array([way[1], -way[0]])
            return x, y, _bearing(*(-way if back else way)) + rng.normal(0, 4)
        if "view" in area:
            x, y = views[area["view"]].ground(rng, float(area.get("near", 8.0)), float(area.get("far", 100.0)))
        elif "radius" in area:
            r, a = float(area["radius"]) * math.sqrt(rng.random()), rng.random() * 2 * math.pi
            x, y = area["center"][0] + r * math.cos(a), area["center"][1] + r * math.sin(a)
        else:
            (cx, cy), (sx, sy) = area.get("center", (0.0, 0.0)), area.get("size", (20.0, 20.0))
            x, y = cx + (rng.random() - 0.5) * sx, cy + (rng.random() - 0.5) * sy
        return x, y, rng.random() * 360.0

    def add(x, y, facing, pose):
        k = len(out)
        out.append(Person(name=f"person_{n + 1}_{k + 1}", position=[float(x), float(y)], facing=float(facing) % 360.0, pose=pose, **_somebody(entry, n, k, seed, True, who[k])))

    while len(out) < count and tries < count * 120:
        tries += 1
        x, y, facing = spot()
        if site.problem(x, y, spacing=spacing):
            continue
        pose = str(_one(poses, rng)) if poses else habits[int(rng.choice(len(habits), p=[h[1] for h in habits]))][0]
        size = 1
        if rng.random() < float(entry.get("together", 0.6)) * 0.62:                          # as many people as groups of 2 and 3 have
            size = min(2 + int(rng.random() < 0.4), count - len(out))
        if size == 1:
            add(x, y, facing, pose)
            site.take(x, y, spacing)
            continue
        if pose in ("look_up", "hands_on_hips"):
            pose = "stand"
        members, a0 = [], rng.random() * 2 * math.pi
        for k in range(size):
            if pose == "walk":                                                             # side by side
                a = math.radians(facing)
                off = (k - 0.5 * (size - 1)) * rng.uniform(0.68, 0.85)
                along = rng.normal(0, 0.12)
                members.append((x + off * math.cos(a) + along * math.sin(a), y - off * math.sin(a) + along * math.cos(a), facing + rng.normal(0, 3)))
            else:                                                                          # in a ring, facing its middle, not quite
                a = a0 + 2 * math.pi * k / size + rng.normal(0, 0.12)
                r = (0.52 if size == 2 else 0.66) * rng.uniform(0.95, 1.25) * (1.25 if pose == "sit_ground" else 1.0)
                members.append((x + r * math.cos(a), y + r * math.sin(a), _bearing(-math.cos(a), -math.sin(a)) + rng.normal(0, 14)))
        if any(site.problem(mx, my, spacing=min(spacing, 1.0)) for mx, my, _ in members):
            continue
        for mx, my, turned in members:
            add(mx, my, turned, "hands_on_hips" if pose == "stand" and not poses and rng.random() < 0.15 else pose)
        for mx, my, _ in members:
            site.take(mx, my, spacing)
    if len(out) < count:
        notes.append(f"people[{n}]: only {len(out)} of {count} found room at spacing {spacing} m; enlarge the area or lower the spacing")
    return out


def seat_on(height, ground, low, high, facing=None):
    """A place to sit on a rock: near its edge, at the height of a chair over the ground in front of it, and level enough. ``height(x, y)`` is
    the top of the rock or the ground, ``low`` and ``high`` the corners of the rock's plan. Returns (x, y, bearing, height) or None."""
    best, middle = None, 0.5 * (np.asarray(low) + np.asarray(high))
    reach = 0.5 * float(np.linalg.norm(np.asarray(high) - np.asarray(low)))
    bearings = np.radians(np.arange(0, 360, 15.0) if facing is None else facing + np.array([0.0, -12, 12, -25, 25]))
    for k, a in enumerate(bearings):
        way, beside = np.array([math.sin(a), math.cos(a)]), np.array([math.cos(a), -math.sin(a)])
        for off in (0.0, 0.2, -0.2, 0.4, -0.4):
            for r in np.arange(reach, -0.3, -0.06):
                p = middle + r * way + off * beside
                h = height(*p)
                front = p + 0.42 * way
                over = h - float(ground(*front))
                if not 0.30 < over < 0.66:
                    continue
                around = [height(*(p + d * beside + e * way)) - h for d, e in ((0.13, 0), (-0.13, 0), (0, -0.12), (0, 0.13))]
                shin = height(*front) - float(ground(*front))
                cost = abs(over - 0.45) * 2 + 2.5 * np.std(around) + 3 * max(max(around), 0) + 1.5 * max(abs(min(around)) - 0.12, 0) + 4 * shin + \
                    (0.02 * k if facing is not None else 0.0)
                if shin < 0.10 and max(around) < 0.10 and (best is None or cost < best[0]):
                    best = cost, (float(p[0]), float(p[1]), math.degrees(a) % 360.0, float(h))
    return None if best is None or best[0] > 1.0 else best[1]


def against(pos, radius, main, person, site):
    """The place of someone who leans against a trunk given by its nodes. The bearing asked for, or the side their position is on."""
    height = float(site.height(*person.position)) + 1.15
    stem = np.flatnonzero(main) if np.count_nonzero(main) > 3 else np.arange(len(pos))
    near = stem[np.argmin(np.abs(pos[stem, 2] - height) - 3.0 * radius[stem])]
    middle, thick = pos[near, :2], float(radius[near])
    if person.facing == person.facing:
        a = math.radians(person.facing)
    else:
        d = np.asarray(person.position[:2], float) - middle
        a = math.atan2(d[0], d[1]) if np.linalg.norm(d) > 0.05 else math.pi
    return float(middle[0] + thick * math.sin(a)), float(middle[1] + thick * math.cos(a)), math.degrees(a) % 360.0


# ---------------------------------------------------------------- how finely
@dataclass
class View:
    """What a camera sees: ``place`` (3,), ``turn`` (3, 3) from the camera's axes to the world's (it looks along -z), ``pixels`` a meter
    covers at one meter's distance, and the half ``width`` and ``height`` of the picture at one meter, with its ``shift``."""

    name: str
    place: np.ndarray
    turn: np.ndarray
    pixels: float
    width: float
    height: float
    shift: tuple = (0.0, 0.0)

    @classmethod
    def looking(cls, name, place, target, lens, resolution, sensor=36.0):
        """A camera at ``place`` aimed at ``target``."""
        back = np.asarray(place, float) - np.asarray(target, float)
        back /= np.linalg.norm(back)
        right = np.cross([0.0, 0.0, 1.0], back)
        right /= np.linalg.norm(right)
        return cls.of(name, place, np.stack([right, np.cross(back, right), back], 1), lens, resolution, sensor)

    @classmethod
    def of(cls, name, place, turn, lens, resolution, sensor=36.0, shift=(0.0, 0.0)):
        long, (w, h) = max(resolution), resolution
        half = 0.5 * sensor / lens
        return cls(name, np.asarray(place, float), np.asarray(turn, float), long * lens / sensor, half * w / long, half * h / long,
                   (2 * half * shift[0], 2 * half * shift[1]))

    def ground(self, rng, near: float, far: float):
        """A random place on the ground in the picture's width, as likely at one distance as at another."""
        d = rng.uniform(near, far)
        ahead = -self.turn[:2, 2]
        ahead = ahead / max(np.linalg.norm(ahead), 1e-9)
        side = rng.uniform(-0.94, 0.94) * self.width + self.shift[0]
        return self.place[0] + d * (ahead[0] + side * ahead[1]), self.place[1] + d * (ahead[1] - side * ahead[0])

    def pixels_tall(self, foot, tall: float = 1.7) -> float:
        """How many pixels a person who stands at ``foot`` is high in this picture; 0 if no part of them is in it."""
        rel = (np.asarray(foot, float) + [0, 0, 0.5 * tall] - self.place) @ self.turn
        depth = -rel[2]
        reach = 0.65 * tall
        gap = max(float(np.linalg.norm(rel)) - 0.3, 0.05)
        if depth < -reach or abs(rel[0] - depth * self.shift[0]) > max(depth, 0) * self.width + reach * 1.2 or \
                abs(rel[1] - depth * self.shift[1]) > max(depth, 0) * self.height + reach * 1.2:
            return 0.0
        return tall * self.pixels / gap


def level_for(tall_pixels: float, detail="auto"):
    """"full", or the level of ``lod.LodModel``, for a person so many pixels high."""
    if detail != "auto":
        return detail
    if tall_pixels >= FULL:
        return "full"
    return next((level for least, level in STEPS if tall_pixels >= least), 4)
