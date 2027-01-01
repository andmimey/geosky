"""Who a computed person is: weighted tendencies for sex, ancestry, age and build, and people drawn from them. NumPy only.

    from geosky.people import Model, person, population
    who = population.draw(model, {"sex": {"woman": 1, "man": 1}, "ancestry": {"east_asian": 2, "west_african": 1}, "age": [25, 60]}, seed=4)
    who.identity, who.skin, who.hair, who.eyes, who.age, who.note
    someone = person.build(model, **who.settings())
    people = population.draw_group(model, "large_city", count=30, seed=4)      # nobody twice; shares come out as asked

Every field takes one name, a dict of weights, or nothing. Nothing means "world": as many women as men, ages as they are among adults, and ancestries by the
square root of how many people live today where each is most common, so that the large ones lead and the small ones are met as well. ``PopulationParams`` lists the fields; the
names are in ``GROUPS`` and ``BLENDS`` (ancestry), ``AGES``, ``BUILDS`` and ``PRESETS`` (whole mixes, which can be weighted as well:
``{"preset": {"europe": 2, "asia": 1}, "age": "old"}``).

These are tendencies, never walls. A group moves means and chances and leaves the spread between people, which is larger than the
distance between groups; whatever is given in numbers (``age``, ``height``, ``skin``, ``hair``, ``eyes``, ``traits``) is kept exactly.

How a person comes about. Sex (0 to 1, with everything between), ancestry (shares that add up to 1) and age give an expected body: height and
weight of today's populations, and from them 30 more measures as they go with height, weight, sex and ancestry in ANSUR II. The person's own
part is drawn on top with the correlations of that survey, so long legs come with long arms and a wide waist with a wide neck. ``tape.py`` takes
the same measures on the body model, and the most ordinary identity that has them is found; what no survey speaks of is GNM's own variety. The
head starts from the means of GNM's sampler for its sexes and groups; breadth and height of face, nose, mouth and eyes follow published means, each to its own size. Skin, hair and
eyes share one draw of pigment. What is measured, derived and guessed is written in ``population_groups.json`` beside this file.

``bias`` says how much sex and ancestry count: 1 as measured, up to 1.5 exaggerated. At 0 they say nothing: every person then takes after somebody else
drawn from the whole world, so there is one population, as varied as all of them together, and not everybody average.

Known: hips are some 16 mm broader (8 mm in girth) than those of people of that height and weight in ANSUR II, women and men alike.
Not done: scars, disability, pregnancy; long-term change of proportions; groups finer than a third of a continent. Adults only, 20 to 85.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from statistics import NormalDist

import numpy as np

from ..paramset import P, ParamSet
from . import age as years
from . import features, tape
from . import traits as named

F = np.float32
_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "population_groups.json"), encoding="utf-8") as _f:
    _DATA = json.load(_f)
GROUPS, BLENDS, PRESETS, SOURCES = _DATA["groups"], _DATA["blends"], _DATA["presets"], _DATA["sources"]
for _name, _words in {"world": "a broad mix of the whole world; what is used when nothing is asked", "large_city": "a city people move to from everywhere, rather young",
                      "young_adults": "20 to 35, from anywhere", "working_age": "22 to 65, from anywhere", "older_people": "62 to 85, from anywhere"}.items():
    PRESETS[_name]["description"] = _words
for _name in PRESETS:
    PRESETS[_name].setdefault("description", f"people as they may be met in {_name.replace('_', ' ').title()}")

SEXES = {"woman": 0.0, "between": 0.5, "man": 1.0}
AGES = {"young": (20.0, 35.0), "middle": (35.0, 60.0), "old": (60.0, 85.0)}
#: adults of the world by age, roughly: years and how common they are there
_PYRAMID = ((20, 1.0), (35, 0.95), (50, 0.78), (65, 0.5), (75, 0.22), (85, 0.06))
#: weight for the height, in standard deviations of people of the same sex, age and ancestry: mean and spread, and what else goes with it
#: ``lean``: how far the body mass index is drawn from there toward a fixed one, so that slim is slim in heavy groups and at sixty as well; a guess
BUILDS = {"slim": {"weight": (-1.0, 0.4), "lean": (0.7, 19.3)}, "average": {"weight": (0.0, 0.45)}, "heavy": {"weight": (1.2, 0.5)},
          "athletic": {"weight": (0.25, 0.4), "waist_girth": -1.1, "upper_arm_girth": 0.9, "shoulder_breadth": 0.6, "belly": -6.0}}
#: how far the belly stands out below the navel, in millimeters: in a slim person of 40, for each point of body mass index above 20 and each year above
#: 40, and the spread between people
BELLY = {"flat": 8.0, "weight": 1.6, "years": 0.25, "own": 3.5}
#: tones by name for ``skin``, as melanin: middle and spread
SKINS = {"very_light": (0.08, 0.03), "light": (0.18, 0.03), "olive": (0.30, 0.035), "brown": (0.48, 0.05), "dark": (0.66, 0.05), "very_dark": (0.82, 0.04)}
#: nothing is drawn further out than this many standard deviations
FAR = 2.8
#: Women against men at equal height and weight, in millimeters, so that all together the sexes differ as they do among adults in Kesterke et al. 2016 (582
#: people of 22 to 25, CC BY): nose, mouth, lips, corners of the eyes, philtrum. Jaw (bigonial breadth): Zhuang et al. 2010, table 4. The brow ridge, which
#: neither has, is a guess. Head, cheekbones, neck and body go with ANSUR II, women and men each by themselves, the rest of a face with GNM's sampler.
SEX_FACE = {"nose_breadth": -3.0, "nose_protrusion": -1.1, "mouth_width": -1.4, "lip_height": 0.3, "eye_corner_distance": -0.4, "jaw_width": -7.6}
SEX_MORE = {"philtrum_length": -0.2, "brow_ridge": -1.5}
#: How far people of one sex and group differ in these, in millimeters. Breadth of nose and mouth and height of the lips: the mean of the spreads of men and
#: women in Menendez Lopez-Mateos et al. 2019 (adults of southern Spain, taken to hold for all). Eye corners: that of its women. Nose
#: protrusion and jaw are guesses, near what the body model has. Without this it gives too little once the breadth of the face is set.
WITHIN = {"nose_breadth": 2.75, "nose_protrusion": 2.2, "mouth_width": 4.2, "lip_height": 3.1, "eye_corner_distance": 2.8, "jaw_width": 5.5}
#: how skin, hair and eyes go together within one group, dark with dark. A guess.
_PIGMENT = np.linalg.cholesky(np.array([[1.0, 0.35, 0.30], [0.35, 1.0, 0.45], [0.30, 0.45, 1.0]]))
#: iris colors in linear RGB from pale to dark: gray blue, blue, green, hazel, brown, dark brown
_IRIS = np.array([[0.17, 0.20, 0.22], [0.12, 0.15, 0.17], [0.10, 0.13, 0.09], [0.115, 0.095, 0.048], [0.080, 0.045, 0.021], [0.042, 0.021, 0.010]])
#: cuts for women and men with straight or wavy hair, and with coils. Which of them hair.py knows is asked there.
#: the shares are guesses: hairdressers' guides say what is asked for, not how often. Names that hair.py does not have yet fall to ``_INSTEAD``
_CUTS = {"smooth": ({"lob": .22, "layers": .19, "long": .08, "bob": .12, "shag": .06, "pixie": .07, "curls": .06, "ponytail": .11, "bun": .08, "slick": .005, "buzz": .005},
                    {"textured": .16, "side part": .28, "swept back": .11, "curly top": .09, "edged": .06, "crop": .08, "buzz": .15, "slick": .03, "long": .03, "shag": .02, "ponytail": .02, "bun": .01}),
         "coils": ({"coily": .86, "buzz": .14}, {"buzz": .45, "coily": .55})}
_INSTEAD = {"shag": "bob", "curls": "bob", "swept back": "side part", "curly top": "textured", "edged": "coily", "lob": "bob", "layers": "long", "textured": "crop", "side part": "crop", "tousled": "bob", "pixie": "bob", "long": "bob", "ponytail": "bob", "bun": "bob", "slick": "crop", "coily": "buzz", "buzz": "crop"}
_norm = NormalDist()


@dataclass
class PopulationParams(ParamSet):
    preset: str = P("world", doc=f"A whole mix to start from, or weights of several: {', '.join(PRESETS)}. Every other field given here replaces the preset's.", group="mix")
    sex: str = P(None, doc='"woman", "man", "between", a number from 0 (woman) to 1 (man), or weights: {"woman": 1, "man": 1}. A tendency of the body, with overlap.', group="mix")
    ancestry: str = P(None, doc=f"One name or weights: {', '.join(GROUPS)}; {', '.join(BLENDS)}, which are mixed in most people. "
                      '{"blend": {"east_asian": 1, "south_european": 1}} is one person of both.', group="mix")
    mixed: float = P(None, 0.0, 1.0, "Share of people whose ancestry is a blend of two or three of the names asked for. Needs two names or more.", "mix")
    age: float = P(None, doc='Years from 20 to 85, a range [25, 60], or names with weights: young (to 35), middle (to 60), old.', group="mix")
    build: str = P(None, doc=f"{', '.join(BUILDS)}, or weights. Slim is a body mass index near 20 (nine in ten from 18.9 to 21.2) in any group and at any age; average and heavy go by what is common for sex, age and ancestry: worldwide near 24 (20 to 30) and 29 (24 to 38). Nobody drawn is under 17; `bmi` gives an exact one. Left out, weight is as common as it is for sex, age and ancestry.", group="mix")
    styling: str = P(None, doc='Which haircuts, brows and beards are drawn: "woman", "man", a number between 0 and 1, or weights. Left out, it leans with sex but is not bound to it.', group="mix")
    bias: float = P(1.0, 0.0, 1.5, "How much sex and ancestry count for how a person looks: 0 not at all, 1 as measured, 1.5 exaggerated.", "mix")
    variety: float = P(0.7, 0.0, 1.2, "How far people differ in what no survey measures, most of all the shape of the face. 0 is ordinary, 1 is all of the body model's variety.", "mix")
    height: float = P(None, 1.40, 2.10, "Height in meters. The rest of the body follows.", "exactly")
    bmi: float = P(None, 16.0, 45.0, "Weight in kilograms by the square of the height in meters.", "exactly")
    skin: float = P(None, doc=f"Melanin from 0 to 1, a name ({', '.join(SKINS)}), weights of names, or parameters of `geosky params skin`.", group="exactly")
    hair: str = P(None, doc="A cut, weights of cuts, or parameters of `geosky params hair`.", group="exactly")
    eyes: dict = P(None, doc="Parameters of `geosky params eyes`.", group="exactly")
    traits: dict = P(None, doc='Parts of face and body in standard deviations, as in people/traits.py: {"jaw_width": 1}.', group="exactly")


@dataclass
class Who:
    """One person who was drawn. ``skin``, ``hair`` and ``eyes`` are parameters for ``person.build``; ``identity`` is None without a model."""

    seed: int
    sex: float                                                              # 0 woman to 1 man
    look: str                                                               # "woman" or "man", for what only knows two
    ancestry: dict                                                          # shares that add up to 1
    age: float
    build: str
    height: float                                                           # meters
    weight: float                                                           # kilograms
    styling: float
    texture: float                                                          # of the hair: 0 straight, 0.3 wavy, 0.55 curly, 1 tightly coiled
    skin: dict = field(default_factory=dict)
    hair: dict = field(default_factory=dict)
    eyes: dict = field(default_factory=dict)
    traits: dict = field(default_factory=dict)                              # only what was asked for
    measures: dict = field(default_factory=dict)                            # the body as drawn, in millimeters (tape.py)
    note: str = ""
    identity: np.ndarray | None = None
    face: np.ndarray | None = field(default=None, repr=False)               # what ``identity_of`` needs beside the measures
    _own: tuple = field(default=(), repr=False)

    def features(self, sculpt=None):
        """A low or absent fold tends to leave more skin over the lid."""
        face = features.draw(self.seed, population=True, given=self.traits, sculpt=sculpt)
        if "lid_hood" not in self.traits and "lid_hood" not in (sculpt or {}):
            face.hood = float(np.clip(.85 * face.hood + 1.1 * (1 - self.eyes.get("fold", 1.)), -2, 2))
        return face

    def settings(self) -> dict:
        """Arguments for ``person.build``."""
        from .eyes import EyeParams
        return {"details": self.features(), "identity": self.identity, "skin_params": dict(self.skin), "hair": dict(self.hair), "eyes": EyeParams.from_dict(self.eyes), "age": self.age, "look": self.look}

    def to_dict(self) -> dict:
        """What was drawn as plain data, without the identity numbers."""
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("identity", "face", "_own")}
        return out | {"measures": {k: round(v, 1) for k, v in self.measures.items()}}


# ---------------------------------------------------------------- the tables
class _Tables:
    """``population_stats.npz`` and the groups as arrays. ``tools/population_tables.py`` makes the file."""

    def __init__(self):
        z = np.load(os.path.join(_HERE, "population_stats.npz"), allow_pickle=False)
        self.names, self.groups = [str(n) for n in z["names"]], [str(n) for n in z["groups"]]
        if self.groups != list(GROUPS):
            raise ValueError("population_stats.npz was made for other groups; run tools/population_tables.py")
        self.center, self.at, self.slope, self.cov = (z[k].astype(float) for k in ("center", "at", "slope", "cov"))
        self.ages, self.age_height, self.age_bmi, self.age_waist = (z[k].astype(float) for k in ("ages", "age_height", "age_bmi", "age_waist"))
        self.head = z["head"].astype(float)                                  # women to men, then the four groups
        self.waist = self.names.index("waist_girth")
        # proportions: a few people say little, so small samples are drawn toward the larger group they belong to
        sorts, count = [str(s) for s in z["sorts"]], z["sort_count"].sum(1)
        shape = dict(zip(sorts, z["sort_shape"].astype(float)))
        parent = {"east_asian": "asian", "southeast_asian": "asian", "south_asian": "asian", "americas": "hispanic", "middle_eastern": "white", "asian": None, "pacific": "asian", "native": "hispanic"}
        for sort in ("asian", "east_asian", "southeast_asian", "south_asian", "americas", "middle_eastern", "pacific", "native"):
            n = count[sorts.index(sort)]
            shape[sort] = (n * shape[sort] + 20 * (shape[parent[sort]] if parent[sort] else 0)) / (n + 20)
        cut = lambda p: _norm.inv_cdf(min(max(p, 0.002), 0.998))
        sampler = ("middle_eastern", "asian", "white", "black")
        self.face_names, self.look_names = list(GROUPS["north_european"]["face"]), sorted({k for g in GROUPS.values() for k in g["look"]})
        rows = []
        for i, g in enumerate(GROUPS.values()):
            colors = [g["skin"][0], g["hair"][0], g["curl"][0], cut(g["red"]), cut(g["eyes"][2]), cut(g["eyes"][1] + g["eyes"][2]), g["gray"], g["beard"], g["bald"], g["fold"][0]]
            rows.append(np.concatenate([z["height"][i], z["bmi"][i], colors, sum(w * shape[k] for k, w in g["shape"].items()), [g["face"][k] for k in self.face_names],
                                        [g["look"].get(k, 0.0) for k in self.look_names], [g["head"].get(k, 0.0) for k in sampler]]))
        self.means = np.array(rows)                                          # (groups, everything a group has a tendency for)
        self.spreads = np.column_stack([z["bmi_sd"], *[[g[k][1] for g in GROUPS.values()] for k in ("skin", "hair", "curl", "fold")]])
        n, f, k = len(self.names), len(self.face_names), len(self.look_names)
        self.part = dict(zip(("height", "bmi", "color", "shape", "face", "look", "head"), np.split(np.arange(self.means.shape[1]), np.cumsum([2, 2, 10, n, f, k]))))
        # the world of the default mix, which a bias below 1 leads back to
        world = shares_of(PRESETS["world"]["ancestry"])
        self.world = np.array([world.get(g, 0.0) for g in GROUPS])
        self.middle = self.world @ self.means
        self.root = np.linalg.cholesky(self.cov + 1e-6 * np.eye(n) * np.trace(self.cov, axis1=1, axis2=2)[:, None, None] / n)


_tables = None


def tables() -> _Tables:
    global _tables
    if _tables is None:
        _tables = _Tables()
    return _tables


# ---------------------------------------------------------------- reading what is asked for
def _weights(value, known, what: str) -> dict:
    """A name or a dict of weights, checked, with weights that add up to 1."""
    value = {value: 1.0} if isinstance(value, str) else value
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{what} is a name or weights of names, not {value!r}")
    wrong = sorted(set(map(str, value)) - set(known))
    if wrong:
        raise ValueError(f"{what}: {', '.join(wrong)} is not known; there are {', '.join(known)}")
    if any(not np.isfinite(w) or w < 0 for w in value.values()) or not sum(value.values()) > 0:
        raise ValueError(f"{what}: weights are numbers from 0 on, and one of them is above 0: {value}")
    total = float(sum(value.values()))
    return {k: w / total for k, w in value.items() if w > 0}


def shares_of(ancestry) -> dict:
    """Weights of groups that a mix comes down to on average, blends taken apart."""
    out = {}
    for name, w in _weights(ancestry, [*GROUPS, *BLENDS], "ancestry").items():
        parts = BLENDS[name]["shares"] if name in BLENDS else {name: 1.0}
        for group, s in parts.items():
            out[group] = out.get(group, 0.0) + w * s / sum(parts.values())
    return out


def read(mix=None) -> dict:
    """A mix with its presets filled in: {"presets": [(weight, {...})], ...}. Raises ValueError on what is not known."""
    mix = {"preset": mix} if isinstance(mix, str) else dict(mix or {})
    known = [f.name for f in fields(PopulationParams)]
    wrong = sorted(set(mix) - set(known))
    if wrong:
        raise ValueError(f"population: {', '.join(wrong)} is not known; there are {', '.join(known)}")
    presets = _weights(mix.pop("preset", None) or "world", PRESETS, "preset")
    mix = {k: v for k, v in mix.items() if v is not None}
    out = {"presets": [(w, {**{k: v for k, v in PRESETS[name].items() if k != "description"}, **mix}) for name, w in presets.items()]}
    for _, one in out["presets"]:
        one.setdefault("sex", {"woman": 1, "man": 1})
        one.setdefault("ancestry", PRESETS["world"]["ancestry"])
        one.setdefault("mixed", PRESETS["world"]["mixed"])
        for name in ("sex", "styling"):
            if isinstance(one.get(name), (int, float)):
                if not 0 <= one[name] <= 1:
                    raise ValueError(f"{name} is {one[name]}; it runs from 0 (woman) to 1 (man)")
            elif name in one:
                one[name] = _weights(one[name], SEXES, name)
        a = one["ancestry"]
        if isinstance(a, dict) and "blend" in a:
            if len(a) > 1:
                raise ValueError("ancestry: a blend stands alone")
            one["ancestry"] = {"blend": shares_of(a["blend"])}
        else:
            one["ancestry"] = _weights(a, [*GROUPS, *BLENDS], "ancestry")
        a = one.get("age")
        if isinstance(a, (list, tuple)):
            if len(a) != 2 or not years.YOUNGEST <= min(a) <= max(a) <= years.OLDEST:
                raise ValueError(f"age is {a}; people here are adults, and a range is [from, to] within {years.YOUNGEST} to {years.OLDEST}")
        elif isinstance(a, (str, dict)):
            one["age"] = _weights(a, AGES, "age")
        elif a is not None:
            years._check(a)
        if one.get("build") is not None:
            one["build"] = _weights(one["build"], BUILDS, "build")
        skin = one.get("skin")
        if isinstance(skin, str) or isinstance(skin, dict) and set(skin) <= set(SKINS):
            one["skin"] = _weights(skin, SKINS, "skin")
        for name, lo, hi in (("bias", 0, 1.5), ("variety", 0, 1.2), ("mixed", 0, 1), ("height", 1.4, 2.1), ("bmi", 16, 45)):
            if name in one and not lo <= one[name] <= hi:
                raise ValueError(f"{name} is {one[name]}; it runs from {lo} to {hi}")
    return out


# ---------------------------------------------------------------- dealing out shares
def _deal(weights: dict, order: np.ndarray, rng, chance: bool) -> list:
    """One of the names for each of ``order``, as often as the weights say: dealt evenly along the order, so every stretch of it, such as
    the people of one ancestry, gets its share too. With ``chance`` each is a draw of its own."""
    names, p = list(weights), np.array(list(weights.values()), float)
    p = p / p.sum()
    n = len(order)
    if chance:
        return [names[i] for i in rng.choice(len(names), n, p=p)]
    count = np.floor(p * n + 1e-9).astype(int)
    left = p * n - count
    while count.sum() < n:                                                   # what is over goes by chance to those who miss most
        i = rng.choice(len(p), p=left / left.sum()) if left.sum() > 1e-9 else int(rng.integers(len(p)))
        count[i] += 1
        left[i] = 0
    got, out = np.zeros(len(p)), [None] * n
    phase = rng.random(len(p)) * 0.5
    for k, who in enumerate(order):
        due = np.where(got < count, count * (k + 1) / n - got + phase * 0.5, -np.inf)
        i = int(np.argmax(due))
        got[i] += 1
        out[who] = names[i]
    return out


def _spread_evenly(order: np.ndarray, rng, chance: bool) -> np.ndarray:
    """A number from 0 to 1 for each of ``order``, evenly spread over the whole and over every stretch of it."""
    n = len(order)
    if chance:
        return rng.random(n)
    u = np.empty(n)
    rank = np.argsort(np.argsort((rng.random() + 0.6180339887498949 * np.arange(n)) % 1.0))
    u[order] = (rank + rng.random(n)) / n
    return u


def _age_at(value, u: float) -> float:
    """The age at the share ``u`` of the people asked for."""
    at, how = (np.array(c, float) for c in zip(*_PYRAMID))
    grid = np.linspace(years.YOUNGEST, years.OLDEST, 651)
    if value is None or isinstance(value, dict):
        common = np.interp(grid, at, how)
        if value:
            part = np.zeros_like(grid)
            for name, w in value.items():
                inside = (grid >= AGES[name][0]) & (grid <= AGES[name][1])
                part += w * np.where(inside, common, 0) / common[inside].sum()
            common = part
        total = np.cumsum(common) - common[0]
        return round(float(np.interp(u * total[-1], total, grid)), 1)
    if isinstance(value, (list, tuple)):
        return round(float(min(value) + u * (max(value) - min(value))), 1)
    return float(value)


def _plan(asked: dict, count: int, seed: int, chance: bool) -> list:
    """Who gets what: for each person the mix, sex, ancestry, build and even numbers for age and haircut."""
    rng = np.random.default_rng([seed, 40961])
    everyone = np.arange(count)
    which = _deal({i: w for i, (w, _) in enumerate(asked["presets"])}, rng.permutation(count), rng, chance)
    plan = [None] * count
    for i, (_, one) in enumerate(asked["presets"]):
        mine = everyone[[w == i for w in which]]
        n = len(mine)
        if not n:
            continue
        a, order = one["ancestry"], rng.permutation(n)
        main = [None] * n if "blend" in a else _deal(a, order, rng, chance)
        listed = list(a)
        order = np.array(sorted(range(n), key=lambda k: (listed.index(main[k]) if main[k] else 0, rng.random())))
        sex = [one["sex"]] * n if isinstance(one["sex"], (int, float)) else [SEXES[s] for s in _deal(one["sex"], order, rng, chance)]
        order = np.array(sorted(range(n), key=lambda k: (sex[k], listed.index(main[k]) if main[k] else 0, rng.random())))
        build = _deal(one["build"], order, rng, chance) if one.get("build") else [None] * n
        two = _deal({True: one["mixed"], False: 1 - one["mixed"]}, order, rng, chance) if len(a) > 1 and one["mixed"] > 0 else [False] * n
        aged, cut = _spread_evenly(order, rng, chance), _spread_evenly(order, rng, chance)
        for k in range(n):
            plan[mine[k]] = {"mix": one, "sex": float(sex[k]), "main": main[k], "two": two[k], "build": build[k], "age": aged[k], "cut": cut[k]}
    return plan


# ---------------------------------------------------------------- one person
def _near(rng, *size):
    """Standard normal numbers, none further out than ``FAR``."""
    x = rng.standard_normal(size)
    for _ in range(20):
        far = np.abs(x) > FAR
        if not np.any(far):
            break
        x = np.where(far, rng.standard_normal(size), x)
    return x if size else float(x)


def _ancestry(plan, rng) -> dict:
    """Shares of groups for one person, largest first."""
    asked = plan["mix"]["ancestry"]
    u = rng.random(3)
    split = rng.beta(6, 6)
    grain = rng.standard_gamma(1.0, 8)
    if plan["main"] is None:
        shares = dict(asked["blend"])
    else:
        def parts(name):
            if name not in BLENDS:
                return {name: 1.0}
            mean, firm = BLENDS[name]["shares"], BLENDS[name]["firm"]
            # a Dirichlet draw about the shares of the blend, from few numbers so that a seed keeps its meaning
            g = np.array([m * firm * np.exp((np.log(e + 0.05) + 0.4) / np.sqrt(1 + m * firm)) for m, e in zip(mean.values(), grain)])
            return dict(zip(mean, g / g.sum()))
        shares = parts(plan["main"])
        if plan["two"]:
            others = {k: w for k, w in asked.items() if k != plan["main"]}
            names, p = list(others), np.cumsum(list(others.values()))
            second = names[min(int(np.searchsorted(p, u[0] * p[-1])), len(names) - 1)]
            extra = {k: v * split for k, v in parts(second).items()}
            shares = {k: v * (1 - split) for k, v in shares.items()}
            for k, v in extra.items():
                shares[k] = shares.get(k, 0.0) + v
    total = sum(shares.values())
    return dict(sorted(((k, float(v / total)) for k, v in shares.items() if v / total > 0.01), key=lambda kv: -kv[1]))


def _one(plan, seed: int, k: int) -> Who:
    t, mix = tables(), plan["mix"]
    rng = np.random.default_rng([seed, k, 7321])
    who_else, body, tint, cutting, extra = (np.random.default_rng(rng.integers(2 ** 63, size=2)) for _ in range(5))      # each part has its own numbers
    sex, bias = plan["sex"], float(mix.get("bias", 1.0))
    shares = _ancestry(plan, who_else)
    shares = {n: v / sum(shares.values()) for n, v in shares.items()}
    age = _age_at(mix.get("age"), plan["age"])

    # what the groups say, and with a bias below 1 what somebody else's groups say in their place
    w = np.array([shares.get(g, 0.0) for g in GROUPS])
    other = np.eye(len(w))[int(who_else.choice(len(w), p=t.world))]
    other_sex = float(who_else.random() < 0.5)
    rest = np.sqrt(max(0.0, 1.0 - bias * bias))
    origins = bias * (w - t.world) + rest * (other - t.world)
    tend = t.middle + bias * (w @ t.means - t.middle) + rest * (other @ t.means - t.middle)
    s = 0.5 + bias * (sex - 0.5) + rest * (other_sex - 0.5)                  # may pass 0 or 1 when the bias is above 1
    inside = min(max(s, 0.0), 1.0)
    spread = w @ t.spreads if bias >= 1 else (bias * w + (1 - bias) * other) @ t.spreads
    get = lambda name: tend[t.part[name]]
    of_sex = lambda pair: float((1 - s) * pair[0] + s * pair[1])

    # ---- the body: height and weight first, then all that goes with them
    at_age = lambda table: of_sex([np.interp(age, t.ages, table[i]) for i in (0, 1)])
    build = BUILDS.get(plan["build"], {})
    own_height, own_weight, own = _near(body), _near(body), _near(body, len(t.names) - 2)
    own = np.append(own, _near(body, 2))                                        # buttock_depth and calf_girth came later: by themselves, so that they change nobody's other measures
    height = of_sex(get("height")) + at_age(t.age_height) + 66.0 * own_height
    if mix.get("height"):
        height = 1000.0 * float(mix["height"])
    if build:
        own_weight = build["weight"][0] + build["weight"][1] * own_weight
    spread_bmi = float((1 - inside) * spread[0] + inside * spread[1])
    heavy = of_sex(get("bmi")) + at_age(t.age_bmi) + spread_bmi * own_weight
    if "lean" in build:
        heavy += build["lean"][0] * (np.log(build["lean"][1] + 0.9 * inside) - heavy)
    heavy = float(np.log(mix["bmi"])) if mix.get("bmi") else float(np.clip(heavy, np.log(17.0), np.log(45)))
    each = [t.at[i] + (height - t.center[i, 0]) * t.slope[i, 0] + (heavy - t.center[i, 1]) * t.slope[i, 1] for i in (0, 1)]
    cov = (1 - inside) * t.cov[0] + inside * t.cov[1]
    size = np.sqrt(np.diag(cov))
    along = lambda i, amount: cov[:, i] / cov[i, i] * amount                 # a change of one measure, and what comes with it
    taken = (1 - s) * each[0] + s * each[1] + get("shape") + ((1 - inside) * t.root[0] + inside * t.root[1]) @ own + along(t.waist, at_age(t.age_waist))
    for name, amount in build.items():
        if name not in ("weight", "lean", "belly"):
            i = t.names.index(name)
            taken = taken + along(i, amount * size[i])
    # no survey has the belly by itself. A guess: nearly flat in slim people, more with weight, and with the years from forty on
    belly = BELLY["flat"] + BELLY["weight"] * (np.exp(heavy) - 20) + BELLY["years"] * max(age - 40, 0) + BELLY["own"] * _near(body) + build.get("belly", 0.0)
    measures = {"stature": float(height), **dict(zip(t.names, map(float, taken))), "belly": float(np.clip(belly, 0, 60))}

    # ---- skin, hair and eyes: one draw of pigment
    tone, dark, curl, red, blue, light, later, beard, bald, fold = get("color")
    own_skin, own_hair, own_eyes = _PIGMENT @ _near(tint, 3)
    seed_own = int(tint.integers(1, 2 ** 31 - 1))
    luck = tint.random(12)
    melanin = float(np.clip(tone + spread[2] * own_skin, 0.02, 0.97))
    asked = mix.get("skin")
    if isinstance(asked, dict) and set(asked) <= set(SKINS):
        names, p = list(asked), np.cumsum(list(asked.values()))
        middle, wide = SKINS[names[min(int(np.searchsorted(p, luck[0] * p[-1])), len(names) - 1)]]
        melanin, asked = float(np.clip(middle + wide * own_skin, 0.02, 0.97)), None
    given_skin = dict(asked) if isinstance(asked, dict) else {"melanin": float(asked)} if asked is not None else {}
    melanin = float(given_skin.get("melanin", melanin))
    pigment = float(np.clip(dark + spread[3] * own_hair, 0.12, 0.96))
    redhead = _norm.inv_cdf(min(max(luck[1], 1e-6), 1 - 1e-6)) - 0.5 * own_skin < red and pigment < 0.75
    texture = float(np.clip(curl + spread[4] * _near(tint), 0.0, 1.0))
    # A little of the tail beyond the cutoffs of the tables, even for rare colors.
    if luck[10] < .015:
        iris = 5 * luck[11]
    elif own_eyes < blue:
        iris = float(np.clip(1.0 + 0.5 * (own_eyes - blue) + 0.35 * (luck[2] - 0.5), 0, 1.3))
    elif own_eyes < light:
        iris = 1.7 + 1.5 * (own_eyes - blue) / max(light - blue, 1e-6)
    else:
        iris = 3.6 + 1.4 * min(1.0, 0.45 * (own_eyes - light) + 0.55 * max(0.0, (melanin - 0.12) / 0.5)) * (0.7 + 0.3 * luck[3])
    iris = [float(np.interp(iris, np.arange(len(_IRIS)), _IRIS[:, c]) * (0.9 + 0.2 * luck[4])) for c in range(3)]

    # ---- styling leans with sex and is not bound to it
    styling = mix.get("styling")
    if isinstance(styling, dict):
        names, p = list(styling), np.cumsum(list(styling.values()))
        styling = SEXES[names[min(int(np.searchsorted(p, cutting.random() * p[-1])), len(names) - 1)]]
    elif styling is None:
        styling = float(np.clip(sex + (0.5 - sex) * 2 * cutting.beta(0.8, 9.0), 0, 1))
    old = years.loose(age)
    after, before = (years.settings(max(years.YOUNGEST, age - d), "man" if inside >= 0.5 else "woman", seed_own)["hair"] for d in (0.0, max(0.0, later)))
    lost = inside * bald if inside >= 0.5 else 0.0
    plain = years.settings(age, "woman", seed_own)["hair"]
    hair = {name: float(plain[name] + lost * (after[name] - plain[name])) for name in ("recession", "raised", "bald")}
    hair |= {"gray": float(before["gray"]), "density": float(np.clip(after["density"] * (1 + 0.08 * _near(extra)), 0.4, 1.3)), "pigment": pigment, "seed": seed_own,
             "red": float(0.75 + 0.2 * luck[5]) if redhead else float(0.18 + 0.25 * luck[5]), "bleach": float((0.05 + 0.22 * luck[6]) * (1 - old)),
             "recession": float(np.clip(hair["recession"] + 0.12 * _near(extra), 0, 1)), "raised": float(np.clip(hair["raised"] + 2.5 * _near(extra), -5, 28)),
             "brow_dense": float(np.clip(0.72 + 0.23 * inside + 0.08 * _near(extra), 0.45, 1.2)), "brow_full": float(np.clip((0.60 + 0.30 * inside + 0.22 * styling) * (1 + 0.14 * _near(extra)) * (1 + (0.12 if inside > 0.5 else -0.2) * old), 0.5, 1.7)),
             "brow_arch": float(np.clip(0.45 - 0.1 * inside + 0.1 * _near(extra), 0.1, 0.7)), "brow_lower": float(np.clip(-1.0 + 0.4 * _near(extra), -3, 2)),
             "brow_length": float(after["brow_length"] * (0.85 + 0.15 * inside)), "lash_length": float(np.clip(after["lash_length"] * (1.03 - 0.06 * styling) * (1 + 0.05 * _near(extra)), 5, 11)),
             "lash_density": float(after["lash_density"])}
    hair |= _cut(mix.get("hair"), styling, texture, age, plan["cut"], cutting, hair["bald"])
    defaults = years.defaults(age, "man" if inside >= 0.5 else "woman", given_skin, seed_own)
    aged = defaults["skin"]
    if "brow_balance" in defaults["hair"]:
        hair.setdefault("brow_balance", defaults["hair"]["brow_balance"])
    if "lash_gray" in defaults["hair"]:
        hair["lash_gray"] = defaults["hair"]["lash_gray"]
    given_hair = mix.get("hair") if isinstance(mix.get("hair"), dict) else {}
    for name, usual, low, high in (("brow_arch", 0.45, 0.0, 0.7), ("brow_lower", -1.0, -3.0, 2.0), ("brow_inner", 0.65, 0.2, 1.5)):       # age moves everybody's own brows
        if name in defaults["hair"] and name not in given_hair:
            hair[name] = float(np.clip(hair.get(name, usual) + defaults["hair"][name] - usual, low, high))
    if hair["style"] == "buzz" and "recession" not in (mix.get("hair") if isinstance(mix.get("hair"), dict) else {}):          # nothing hides the line then: rounder in women
        hair["recession"] *= 0.45 + 0.55 * inside
    shaved = float(np.clip(inside * 1.6 - 0.6, 0, 1) * beard * np.clip(0.18 + 0.5 * luck[7] ** 1.6, 0, 1) * (0.6 + 0.4 * pigment) * (0.35 + 0.65 * styling))
    pale = float(np.clip(1.25 - 3.0 * melanin, 0, 1))
    bare = (0.40 + 0.27 * melanin) * (1 + 0.18 * aged.get("dry_lips", 0.0))    # men's lips stay close to their skin, as in age.defaults: young ones carry more of the color there
    skin = {**aged, "melanin": melanin, "seed": seed_own, "beard": round(shaved, 3), "freckles": float(np.clip((0.75 if redhead else 0.1 + 0.55 * luck[8] ** 2 * pale) + 0.3 * old, 0, 1)),
            "moles": float(np.clip((0.35 + 1.1 * luck[9]) * (1 + 0.7 * old), 0, 3)), "lips": float(np.clip(inside * bare + 0.76 * (1 - inside) + 0.08 * _near(extra), 0.3, 1.0)), "blood": float(np.clip(1.0 + 0.15 * _near(extra), 0.7, 1.35)),
            "rough": float(np.clip(aged["rough"] + 0.03 * _near(extra), -0.1, 0.2)), **given_skin}
    fold = float(np.clip(fold + spread[5] * _near(tint), 0, 1.5))
    eyes = {"iris": iris, "iris_depth": features.iris_depth(seed_own), "skin": melanin, "fold": fold, "fold_height": float(np.clip(3.3 + 0.9 * (fold - 1) - 0.7 * inside + 0.4 * _near(tint), 1.5, 5)), "upper_cover": float(np.clip(1.5 + 0.35 * inside + 0.25 * _near(tint), 0.9, 2.6)),
            "seed": seed_own}
    eyes = years.aged_eyes(eyes, defaults["eyes"])
    eyes.update(mix.get("eyes") or {})

    who = Who(seed=seed_own, sex=sex, look="man" if sex >= 0.5 else "woman", ancestry=shares, age=age, build=plan["build"] or _build_word(own_weight), height=height / 1000,
              weight=float(np.exp(heavy) * (height / 1000) ** 2), styling=styling, texture=texture, skin=skin, hair=hair, eyes=eyes, traits=dict(mix.get("traits") or {}), measures=measures,
              face=np.concatenate([[s - 0.5], (1 - s) * origins, s * origins]), _own=(float(mix.get("variety", 0.7)), int(extra.integers(2 ** 31))))
    who.note = _note(who, bias)
    return who


def _build_word(z: float) -> str:
    return "slim" if z < -0.8 else "heavy" if z > 0.9 else "average"


def _cut(asked, styling: float, texture: float, age: float, u: float, rng, bald: float = 0.0) -> dict:
    """A haircut and its measures: weights by styling, texture and age, or what is asked for."""
    from .hair import HairParams
    there = {f.name: f.metadata for f in fields(HairParams)}
    styles = there["style"]["choices"]
    given = dict(asked) if isinstance(asked, dict) else {"style": asked} if asked else {}
    numbers = rng.random(12)
    if given and set(given) <= set(styles) and "style" not in given:
        weights, given = _weights(given, styles, "hair"), {}
    elif isinstance(given.get("style"), dict):
        weights = _weights(given.pop("style"), styles, "hair")
    else:
        coils, k, weights = float(np.clip((texture - 0.42) / 0.18, 0, 1)), years.loose(age), {}
        for kind, much in (("smooth", 1 - coils), ("coils", coils)):
            for table, share in zip(_CUTS[kind], (1 - styling, styling)):
                for style, w in table.items():
                    w *= {"edged": 10 * max(texture - .36, 0), "curls": 4 * texture, "curly top": 4 * texture, "swept back": 1.2 - texture, "long": 1 - 0.75 * k, "layers": 1 - 0.7 * k, "lob": 1 + 0.6 * k, "textured": 1 - 0.6 * k, "side part": 1 + 0.8 * k, "ponytail": 1 - 0.6 * k, "crop": 1 + (1 - styling) * 0.5 * k, "bob": 1 + 0.8 * k, "pixie": 1 + 2 * k, "bun": 1 + 0.3 * k}.get(style, 1.0)
                    if bald > 0.3 and style not in ("crop", "buzz", "coily", "edged"):       # combed or falling hair around a bald crown looks odd
                        style = "crop"
                    while style not in styles:
                        style = _INSTEAD.get(style, "crop")
                    weights[style] = weights.get(style, 0.0) + much * share * w
    names, p = list(weights), np.cumsum(list(weights.values()))
    style = given.get("style") or names[min(int(np.searchsorted(p, u * p[-1])), len(names) - 1)]
    a, b, c, d, e, f, g, h = numbers[:8]
    out = {"style": style, "wave": 0.15 + 2.9 * min(texture, 0.75) * (0.7 + 0.6 * a), "volume": 0.55 + 0.35 * b + 0.8 * min(texture, 0.6)}
    if style in ("textured", "side part", "swept back", "curly top"):
        out |= {"length": 24 + 12 * a, "shaved": float(np.clip(1.6 * b - 0.9, 0, 1)), "sweep": float(1 if c < 0.6 else -1) * (0.5 + 0.5 * d), "tufts": 0.3 + 0.3 * f}
        if style == "side part":
            out |= {"part": (1 if c < 0.6 else -1) * (24 + 14 * d)}
    elif style in ("crop", "slick"):
        out |= {"length": 14 + 34 * a if styling > 0.5 else 24 + 32 * a, "sides": 0.18 + 0.42 * b, "sweep": float(1 if c < 0.6 else -1) * (0.4 + 0.6 * d), "fringe": float(np.clip(1.5 * e - 0.5, 0, 1)),
                "tufts": 0.25 + 0.4 * f, "nape": 0.08 + 0.2 * g}
    elif style == "edged":
        out |= {"coil": 1.5 + .8 * b, "afro": 30 + 22 * a, "shaved": float(np.clip(1.6 * c - .5, 0, 1))}
    elif style in ("buzz", "coily"):
        coil = float(np.interp(texture, [0.42, 0.65, 0.9, 1.0], [7, 4.2, 2.7, 2.2]))
        long = (16 + 22 * a) if styling > 0.5 else (24 + 34 * a)
        out |= {"clip": 3 + 8 * a, "coil": coil, "afro": min(long, 9 * (1.55 * coil + 0.8))}       # hair.py draws some ten turns; longer ones stretch to spikes
    else:
        side = 1 if c < 0.6 else -1
        if style == "pixie":
            out["fringe"] = 0.4 + 0.35 * e
        out |= {"part": side * (3 + 27 * d), "fall": 24 * a if style == "pixie" else -22 + 55 * a, "layers": 0.5 + 1.3 * e, "bend": 0.4 + 1.0 * f, "long": 90 + 230 * a, "tie": 0.15 + 0.7 * g}
    out["sideburn"] = 0.6 + 0.6 * h
    if texture > 0.55 and not {"coily", "buzz"} & set(styles):                # no cut can draw coils: clipped close, where nobody sees them missing
        out |= {"style": given.get("style", "crop"), "length": 5 + 2 * a, "sides": 0.85, "nape": 0.7, "tufts": 0.0, "fringe": 1.0}
    return {k: v if isinstance(v, str) else float(v) for k, v in out.items() if k in there} | given


def _note(who: Who, bias: float = 1.0) -> str:
    """What was drawn, in plain words."""
    sex = "woman" if who.sex < 0.3 else "man" if who.sex > 0.7 else "person between woman and man"
    parts = [f"{GROUPS[g]['label']}{f' {v:.0%}' if len(who.ancestry) > 1 else ''}" for g, v in who.ancestry.items()]        # tendencies, not a finding
    parts = ["nowhere in particular (bias 0)"] if bias < 0.05 else parts
    tone = next(w for top, w in ((.12, "very light"), (.24, "light"), (.36, "olive"), (.55, "brown"), (.75, "dark brown"), (2, "very dark")) if who.skin["melanin"] < top)
    p, gray = who.hair.get("pigment", .7), who.hair.get("gray", 0)
    color = "white" if gray > .85 else "gray" if gray > .5 else ("red" if who.hair.get("red", 0) > .7 else "blond" if p < .36 else "light brown" if p < .5 else "brown" if p < .64 else "dark brown" if p < .8 else "black")
    color += " hair going gray" if .12 < gray <= .5 else " hair"
    texture = "straight" if who.texture < .16 else "wavy" if who.texture < .42 else "curly" if who.texture < .7 else "tightly coiled"
    r, g, b = who.eyes["iris"]
    eyes = "blue" if b > r else "green" if g > r else "hazel" if r > .095 else "brown" if r > .058 else "dark brown"
    return (f"{sex}, {who.age:.0f}, drawn toward {', '.join(parts)}; {who.height:.2f} m, {who.weight:.0f} kg, {who.build}; {tone} skin; "
            f"{texture} {color}, {who.hair['style']}; {eyes} eyes")


# ---------------------------------------------------------------- the body model
#: how much higher the brows sit than the body model has them, in its standard deviations, and how much of what the rest brings is kept (the lids differ too)
BROWS = (0.8, 0.7)
#: the same for the middle of the face, which lay too far back: a flat plate with a nose on it (tests/test_people_profile.py has the survey)
MIDFACE = (0.7, 0.7)


class _Solver:
    """From measures and tendencies to GNM's identity numbers. All of it is linear, so what does not depend on the person is kept."""

    def __init__(self, model):
        t = tables()
        self.unit = named._to_identity(model, np.eye(model.identity_dim))
        names, change, mean = tape.directions(model)
        change = change @ self.unit.T
        row = {n: i for i, n in enumerate(names)}
        self.names = ["stature", *t.names]
        body = change[[row[n] for n in self.names]]
        # the body model's average stands for women and men, European, African and Asian in equal parts, at its own height
        tall = mean[row["stature"]]
        shape = t.means[:, t.part["shape"]]
        third = np.mean([shape[list(GROUPS).index(g)] for g in ("north_european", "west_african", "east_asian")], 0)
        self.zero = np.concatenate([[tall], np.mean([t.at[i] + (tall - t.center[i, 0]) * t.slope[i, 0] for i in (0, 1)], 0) + third])
        # what ``proportions`` leaves, because not all bodies have it: front to back and calves are taken by the same tape on the average body
        for n in ("waist_depth", "buttock_depth", "calf_girth"):
            self.zero[self.names.index(n)] = mean[row[n]]
        self.size = np.linalg.norm(body, axis=1)
        self.A = body / self.size[:, None]
        # nearly exact: a tenth of a deviation of slack, and more for hands, whose length and breadth the body model hardly has apart
        slack = np.array([{"hand_length": 0.4, "hand_breadth": 0.7}.get(n, 0.1) for n in self.names])
        self.back = self.A.T @ np.linalg.inv(self.A @ self.A.T + np.diag(slack ** 2))
        # the belly alone, with all other measures kept
        self.belly, self.belly_mean = change[row["belly"]], mean[row["belly"]]
        alone = self.belly - self.back @ (self.A @ self.belly)
        self.belly_step = alone / (self.belly @ alone)
        T, how, average = named.directions(model)
        size = np.linalg.norm(how, axis=1)
        mm = {"nose_breadth": change[row["nose_breadth"]], "nose_protrusion": change[row["nose_protrusion"]], "eye_corner_distance": change[row["eye_corner_distance"]],
              **{n: how[T.index(n)] * 1000 for n in ("mouth_width", "lip_height", "jaw_width")}}
        face = np.array([mm[n] for n in t.face_names])
        look = np.array([how[T.index(n)] / size[T.index(n)] for n in t.look_names]).reshape(-1, model.identity_dim)
        part = named._part(model, "body_", "face_")
        head = np.zeros((5, model.identity_dim))
        head[:, part] = t.head
        # A tendency of the face alone: the measures of the tape stay as they are while nose, lips and eyes change
        keep = lambda z: z - (z @ self.A.T) @ self.back.T
        head = keep(head)
        shape_row = np.zeros((len(t.names), model.identity_dim))
        shape_row[:] = (self.back[:, 1:] / self.size[1:]).T                  # what a millimeter of each measure brings along
        G = np.concatenate([self.A, face / np.linalg.norm(face, axis=1)[:, None], look])
        solve = G.T @ np.linalg.inv(G @ G.T + 0.01 * np.eye(len(G)))
        k, f = len(self.A), len(face)
        big = np.linalg.norm(face, axis=1)
        face_part, look_part = solve[:, k:k + f] / big, solve[:, k + f:]
        more = np.array([how[T.index(n)] * 1000 for n in SEX_MORE])
        both = np.concatenate([face, more])                                  # what is named for the sexes
        G = np.concatenate([self.A, both / np.linalg.norm(both, axis=1)[:, None]])
        step = (G.T @ np.linalg.inv(G @ G.T + 0.01 * np.eye(len(G))))[:, k:] / np.linalg.norm(both, axis=1)
        men = -np.array([{**SEX_FACE, **SEX_MORE}[n] for n in (*t.face_names, *SEX_MORE)])
        h, w = t.center.mean(0)
        apart = np.subtract(*[t.at[i] + (h - t.center[i, 0]) * t.slope[i, 0] + (w - t.center[i, 1]) * t.slope[i, 1] for i in (1, 0)])
        men -= apart @ (shape_row @ both.T)                                  # the measures already carry some of it: only what is missing is added
        sex = head[:1] + (men - head[:1] @ both.T) @ step.T
        base = t.means[:, t.part["head"]] @ head[1:] + t.means[:, t.part["look"]] @ look_part.T
        self.traits, self.how, self.how_size = T, how, size
        # Change a mean without moving the body, the look, the brows or the profile.
        held = np.vstack([self.A, self.belly, look, how[T.index("brow_height")], how[T.index("midface_depth")]])
        free = face - (face @ np.linalg.pinv(held)) @ held
        jaw = 1000 * average[T.index("jaw_width")]
        cheeks = mean[row["cheekbone_breadth"]]
        move = np.linalg.pinv(free)
        self.effect = np.vstack([sex] + [self._origins(t, i, base, face, move, jaw, cheeks) for i in (0, 1)])
        self.face_rows, self.face_part = face, face_part
        # how much the person's own nose, mouth and lips are drawn out so that ``WITHIN`` is met at the usual variety
        carried = shape_row @ face.T
        carried = np.sqrt(np.einsum("nf,nm,mf->f", carried, t.cov.mean(0), carried))
        loose = np.linalg.norm(keep(np.eye(model.identity_dim)).T @ face.T, axis=0) * PopulationParams().variety
        wide = np.array([WITHIN[n] for n in t.face_names])
        self.more = np.sqrt(np.maximum(wide ** 2 - carried ** 2, 0)) / loose - 1
        self.drawn = named._part(model, "skel_", "body_", "face_", "hand_")
        self.dim = model.identity_dim

    def _origins(self, t, i, base, face, step, jaw, cheeks):
        """Take off what the mean head and body already bring, before drawing anybody.

        North European zeros are the reference. All other face zeros are gaps: mouth in east Europe and south and
        central Asia, lips in east and south Europe, eye corners and jaw in both and north Africa/Middle East,
        jaw also in south Asia. Leave those differences to the head and body.
        """
        north = t.groups.index("north_european")
        delta = t.means - t.means[north]
        height, weight = (delta[:, t.part[key][i]] for key in ("height", "bmi"))
        shape = delta[:, t.part["shape"]]
        body = shape + height[:, None] * t.slope[i, 0] + weight[:, None] * t.slope[i, 1]
        belly = BELLY["weight"] * np.exp(t.means[:, t.part["bmi"][i]])
        want = np.column_stack([height, body]) / self.size
        fitted = np.array([self._fit(z.copy(), w, b, {}) for z, w, b in zip(base, want, belly - belly[north])])
        given = delta[:, t.part["face"]]
        target = given.copy()
        # The tables give differences at equal size. Carry the jaw/cheek ratio to smaller faces.
        # ANSUR cheek breadth is the nearest we have to a width beside each jaw.
        j, c = t.face_names.index("jaw_width"), t.names.index("cheekbone_breadth")
        target[:, j] += (jaw + given[:, j]) * np.minimum(body[:, c] - shape[:, c], 0) / (cheeks + shape[:, c])
        carried = (fitted - fitted[north]) @ face.T
        return base + np.where(given != 0, target - carried, 0) @ step.T

    def _fit(self, z, want, belly, traits):
        z += self.back @ (want - self.A @ z)
        z += self.belly_step * (belly - self.belly @ z)
        for name, (higher, kept) in (("brow_height", BROWS), ("midface_depth", MIDFACE)):       # no survey of ours has them apart
            if name not in traits:
                row = self.how[self.traits.index(name)]
                row = row / np.linalg.norm(row)
                z += row * (higher + (kept - 1) * (row @ z))
        return z

    def __call__(self, who: Who) -> np.ndarray:
        variety, seed = who._own
        z = who.face @ self.effect
        own = np.zeros(self.dim)
        own[self.drawn] = variety * np.clip(np.random.default_rng([seed, 51907]).standard_normal(len(self.drawn)), -FAR, FAR)
        own -= self.back @ (self.A @ own)
        z = z + own + self.face_part @ (self.more * (self.face_rows @ own))
        want = (np.array([who.measures[n] for n in self.names]) - self.zero) / self.size
        z = self._fit(z, want, who.measures["belly"] - self.belly_mean, who.traits)
        if who.traits:
            unknown = sorted(set(who.traits) - set(self.traits))
            if unknown:
                raise ValueError(f"no trait {', '.join(unknown)}; there are {', '.join(self.traits)}")
            rows = [self.traits.index(n) for n in who.traits]
            A = self.how[rows] / self.how_size[rows, None]
            z += np.linalg.lstsq(A, np.array(list(who.traits.values()), float) - A @ z, rcond=None)[0]
        return z


def identity_of(model, who: Who) -> np.ndarray:
    """GNM's identity numbers for a person drawn without a model."""
    if getattr(model, "_population", None) is None:
        model._population = _Solver(model)
    return named._to_identity(model, model._population(who)).astype(F)


# ---------------------------------------------------------------- drawing
def draw_group(model, mix=None, count: int = 10, seed: int = 0, chance: bool = False) -> list:
    """``count`` people from a mix. Shares come out as asked, to the person, and ages and haircuts are spread evenly; ``chance`` draws everyone by
    themselves instead, as a crowd met at random. ``model`` may be None: then ``identity`` stays empty until ``identity_of``."""
    asked = read(mix)
    people = [_one(plan, seed, k) for k, plan in enumerate(_plan(asked, int(count), seed, chance))]
    if model is not None:
        for who in people:
            who.identity = identity_of(model, who)
    return people


def draw(model, mix=None, seed: int = 0) -> Who:
    """One person from a mix. The same seed is the same person, with another mix as near to them as it allows."""
    return draw_group(model, mix, 1, seed, chance=True)[0]
