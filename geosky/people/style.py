"""What one person wears. Keep a separate draw for each part, even when somebody specifies the others."""
from dataclasses import dataclass, fields
from random import Random

import numpy as np

from ..paramset import P, ParamSet
from . import age as years
from .dressing import colors
from .dressing.wardrobe import CLASSES, ORIGINAL, OUTFITS
from .hair import HairParams, STYLES
from .shoes import MODELS, ShoeParams, chosen

# Pigment, share of red, share of white hairs. Dyes leave the brows and beard alone.
SHADES = {"black": (.94, .10, 0), "soft black": (.82, .16, 0), "dark brown": (.70, .23, 0),
          "brown": (.54, .28, 0), "chestnut": (.49, .58, 0), "auburn": (.48, .82, 0),
          "copper": (.26, .94, 0), "red": (.36, .98, 0), "dark blond": (.37, .32, 0),
          "blond": (.23, .28, 0), "light blond": (.13, .22, 0), "gray": (.63, .22, .55),
          "silver": (.48, .20, .82), "white": (.13, .18, 1)}
DYES = {"platinum": (.57, .53, .45), "burgundy": (.135, .009, .032), "pink": (.59, .125, .23),
        "blue": (.023, .072, .28), "two-tone": (.38, .24, .12)}
HAIR_COLORS = {**SHADES, **DYES}
BEARDS = {"none": 0, "stubble": 2, "short": 7, "full": 16}
# Everyday, streetwear, athletic, formal, suit. Guesses, like the haircut shares below.
OCCASIONS = {"street": (54, 20, 10, 12, 4), "office": (21, 5, 1, 51, 22),
             "sport": (10, 6, 82, 1, 1), "evening": (19, 10, 1, 35, 35)}
PALETTES = {}
for _outfit, _rows in colors.PALETTES.items():
    for _, _name, *_ in _rows:
        PALETTES.setdefault(_name, []).append(_outfit)


VARIANTS = {"athletic": ("tracksuit",), "everyday": ("sweater",), "streetwear": ("hoodie",), "formal": ("shirt_dress", "skirt")}

CUTS = dict.fromkeys(STYLES)
CLOTHES = {k: {"description": ", ".join(v)} for k, v in OUTFITS.items()}
CLOTHES.update({k: {"description": ", ".join(OUTFITS[v])} for k, v in ORIGINAL.items()})
for _name, _class in ORIGINAL.items():
    CLOTHES[_class]["description"] = " or ".join((_name, *VARIANTS.get(_class, ())))
CLOTHES["none"] = {"description": "plain dark suit"}
Colors = colors.Colors
PALETTE_NAMES = {k: {"description": ", ".join(v)} for k, v in PALETTES.items()}


@dataclass
class StyleParams(ParamSet):
    hair: str = P(None, doc=f'A name, list, weights such as {{"bob":2,"long":1}}, or hair parameters with style. Cuts: {", ".join(STYLES)}.', group="style")
    hair_color: str = P(None, doc=f'Name, list, weights or color settings (pigment, red, gray, bleach). {", ".join(HAIR_COLORS)}.', group="style")
    beard: str = P(None, doc="none, stubble, short, full, a length in mm, list, weights or {length: 4}.", group="style")
    clothes: str = P(None, doc=f'Class or garment, list, weights or a class with garment, colors and shoes. {", ".join(CLOTHES)}.', group="style")
    occasion: str = P(None, doc=f'What people dress for, by name, list or weights. {", ".join(OCCASIONS)}.', group="style")
    colors: str = P(None, doc=f'Palette, list, weights or dyes for top, trousers, jacket and shoes. {", ".join(PALETTES)}.', group="style")
    shoes: str = P(None, doc="sneaker, leather, false for barefoot, list, weights or shoe parameters with model and color.", group="style")


PARTS = tuple(f.name for f in fields(StyleParams))


def _pick(value, names, u, key, details=()):
    """A name and the details beside it. A list may itself hold detailed choices."""
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{key}: empty list")
        value = value[int(u * len(value))]
    extra = {}
    if isinstance(value, dict) and (not value or key in value or (set(value) & set(details) and not set(value) <= set(names))):
        extra = dict(value)
        value = extra.pop(key, None)
        wrong = set(extra) - set(details)
        if wrong:
            raise ValueError(f"{key}: unknown settings {sorted(wrong)}")
    if isinstance(value, (dict, list, tuple)):
        if isinstance(value, dict):
            if not value or any(not isinstance(w, (float, int)) or not np.isfinite(w) or w < 0 for w in value.values()) or not sum(value.values()):
                raise ValueError(f"{key}: expected positive total and nonnegative weights")
            options, weights = list(value), list(value.values())
        else:
            options, weights = value, [1] * len(value)
        if not options or any(k not in names for k in options):
            raise ValueError(f"{key}: choose from {', '.join(names)}")
        value = options[np.searchsorted(np.cumsum(weights), u * sum(weights), side="right")]
    if value is not None and value not in names:
        raise ValueError(f"{key}={value!r}: choose from {', '.join(names)}")
    return value, extra


def footwear(value, u, model):
    if value is False or value == "none":
        return False
    name, details = _pick(None if value is True else value, MODELS, u, "model", ShoeParams.__dataclass_fields__)
    result = {"model": name or model, **details} if details or not name else name
    return result


def garment(outfit, cloth):
    """The cut chosen within a class. A mix keeps the class as well."""
    return next((k for k in VARIANTS.get(outfit, ()) if k in cloth), outfit)


def wardrobe(seed, age, asked, sex=.5, designed=False):
    """Draw a coordinated set first. Replacing a garment keeps the other draws, including the dyes."""
    def draw(part):
        return Random(f"{part}/{seed}").random()

    occasion, _ = _pick(asked.get("occasion"), OCCASIONS, draw("occasion"), "name")
    weights = list(OCCASIONS[occasion or "street"])
    weights[1] *= float(np.interp(age, [20, 40, 70], [1.7, 1., .25]))
    usual = Random(f"outfit/{seed}").choices(CLASSES, weights)[0]
    outfit, extra = _pick(asked.get("clothes"), CLOTHES, draw("clothes"), "class", ("colors", "shoes", "palette", "garment"))
    if "garment" in extra:
        choices = [k for k, v in ORIGINAL.items() if v == outfit] + list(VARIANTS.get(outfit, ()))
        if outfit is None:
            choices = [*ORIGINAL, *(k for names in VARIANTS.values() for k in names)]
        outfit, _ = _pick(extra["garment"], choices, draw("garment"), "name")
    fixed = outfit in ORIGINAL or (designed and not outfit)
    outfit = ORIGINAL.get(outfit, outfit or usual)
    label = outfit
    if not fixed and outfit in VARIANTS:
        share = {"formal": .56 - .51 * sex, "athletic": .22}.get(outfit, .40)
        u = draw("garment")
        if u > 1 - share:
            variants = VARIANTS[outfit]
            outfit = variants[int((1 - u) * len(variants) / share)]
    chance = {"everyday": .23, "streetwear": .08, "athletic": .015, "formal": .83, "suit": .96}
    # The shoes go with what is worn: nobody runs in leather shoes, whatever they wear on other days.
    kind = next((k for k, cuts in VARIANTS.items() if outfit in cuts), outfit)
    kind = kind if kind in chance else usual
    model = "leather" if draw("shoes") < chance[kind] else "sneaker"
    shoes = footwear(asked.get("shoes", extra.get("shoes")), draw("model"), model)
    model = chosen(shoes).model if shoes else model
    value = asked.get("colors", extra.get("colors", extra.get("palette")))
    palette, details = _pick(value, PALETTES, draw("palette"), "palette", ("top", "trousers", "shoes", "jacket", *sum(OUTFITS.values(), ())))
    source = usual
    if palette:
        scheme = palette
        source = outfit if outfit in PALETTES[palette] else PALETTES[palette][0]
    else:
        # Read the same draw on the original card (for shoes and the person's
        # palette) and on the garment's card for the two pieces of cloth.
        def swatch(name):
            rows = colors.PALETTES[name]
            return Random(f"{usual}/{seed}").choices(rows, [r[0] for r in rows])[0][1]
        if outfit not in (*CLASSES, "none"):
            source = outfit
        palette, scheme = swatch(usual), swatch(source)
    target = OUTFITS.get(outfit, OUTFITS[usual])
    for garment, role in zip(target, ("trousers", "top")):
        if garment != role and garment in details:
            details[role] = details.pop(garment)
    jacket = details.pop("jacket", None)
    cloth, upper = colors.choose(source, seed, dict(details, palette=scheme), model)
    if (value or source != usual) and "shoes" not in details:
        upper = colors.choose(usual, seed, model=model)[1]
    cloth = dict(zip(target, cloth.values()))
    if outfit == "shirt_dress":
        cloth["dress_skirt"] = dict(cloth["shirt_dress"], belt=cloth["dress_skirt"].get("belt", colors.DYES["brown"]))
    if jacket is not None and outfit == "suit":
        cloth["jacket"] = colors.choose("suit", seed, {"jacket": jacket})[0]["jacket"]
    if shoes and (isinstance(shoes, dict) or "shoes" in details):
        shoes = shoes if isinstance(shoes, dict) else {"model": shoes}
        shoes.setdefault("color", upper)
    return dict(clothes=label, palette=palette, colors=cloth, shoes=shoes)


def plain(clothes, colors):
    """The two areas of color used when the folds are too small to see."""
    if clothes == "none":
        return True
    clothes = garment(clothes, colors)
    legs, top, *_ = OUTFITS[clothes]
    plain = dict(outfit=clothes, top=colors[top]["color"], trousers=colors[legs]["color"])
    if clothes in ("shirt_dress", "skirt") and "belt" in colors[legs]:
        plain["belt"] = colors[legs]["belt"]
    if clothes == "suit":
        plain["jacket"] = colors.get("jacket", colors[legs])["color"]
    return plain


def shade(hair):
    """Name the continuous pigment draw without rounding the person's actual hair to a swatch."""
    p, red, gray = hair["pigment"], hair["red"], hair["gray"]
    if gray >= .45:
        return "white" if gray >= .92 else "silver" if gray >= .72 else "gray"
    if red > .7:
        return "auburn" if p >= .43 else "copper" if p < .31 else "red"
    if .43 <= p < .64 and red >= .39:
        return "chestnut"
    return next(name for limit, name in ((.18, "light blond"), (.30, "blond"), (.43, "dark blond"), (.62, "brown"),
                                        (.76, "dark brown"), (.88, "soft black"), (2, "black")) if p < limit)


def natural_color(pigment, redhead, gray, age, luck):
    """Keep the shared skin, hair and eye draw. Tips bleach less as the head goes gray."""
    return dict(pigment=float(pigment), gray=float(gray),
                red=float(.75 + .2 * luck[5] if redhead else .18 + .25 * luck[5]),
                bleach=float((.05 + .22 * luck[6]) * (1 - years.loose(age))))


def draw(seed, sex, age=25, skin=None, texture=None, *, natural=None, designed=False, styling=None, beard_share=1., cut=None, rng=None, **asked):
    """One person's settings. A mix supplies its correlated natural pigment and evenly spread cut draw."""
    age = 25 if age is None else age
    sex = {"woman": 0., "between": .5, "man": 1.}.get(sex, sex)
    styling = sex if styling is None else styling
    rng = np.random.default_rng([seed, 632]) if rng is None else rng
    cut = rng.random() if cut is None else cut
    if skin is None:
        skin = .1 + .5 * np.random.default_rng([seed, 2203]).beta(1.2, 1.9)
    if texture is None:
        texture = float(np.clip(np.random.default_rng([seed, 109]).normal(.16 + .50 * skin, .20), 0, 1))
    if natural is None:
        color = Random(f"pigment/{seed}")
        aged = years.settings(age, "man" if sex >= .5 else "woman", seed)["hair"]
        natural = dict(seed=seed, pigment=min(.96, max(.12, color.gauss(.37 + .86 * skin, .16))),
                       red=color.uniform(.75, .95) if color.random() < .035 * (1 - skin)**3 else color.uniform(.14, .44),
                       gray=aged["gray"], bald=aged["bald"], recession=aged["recession"])
    hair = dict(natural)
    name, details = _pick(asked.get("hair"), STYLES, cut, "style", HairParams.__dataclass_fields__)
    hair.update(_cut(name, styling, texture, age, cut, rng, hair["bald"]))
    if hair["style"] == "buzz" and "recession" not in details and "own_line" not in details:
        hair["recession"] = hair["recession"] * (.45 + .55 * sex)
    beard = asked.get("beard", details.pop("beard", None))
    luck = Random(f"beard/{seed}")
    if isinstance(beard, (list, tuple)) and beard:
        beard = luck.choice(beard)
    if isinstance(beard, dict) and "length" in beard:
        beard = beard["length"]
    if not isinstance(beard, (int, float)):
        kind, _ = _pick(beard, BEARDS, luck.random(), "name")
        if not kind:
            chance = min(.85, .46 * beard_share * sex**4 * min(1., (age - 16) / 12))
            kind = luck.choices(["stubble", "short", "full"], [5, 4, 1])[0] if luck.random() < chance else "none"
        beard = BEARDS[kind]
    hair["beard"] = beard
    hair.update(details)
    luck = Random(f"dye/{seed}")
    name, changes = _pick(asked.get("hair_color"), HAIR_COLORS, luck.random(), "name", ("pigment", "red", "gray", "bleach", "dye"))
    if not name and not changes and not set(details) & {"pigment", "red", "gray", "dye"}:
        if luck.random() < (.055 if age < 36 else .018) * (1 - .45 * styling):
            name = luck.choices(list(DYES), [3, 5, 1, 1, 2])[0]
    if name in SHADES:
        hair.update(zip(("pigment", "red", "gray"), SHADES[name]))
        hair.update(bleach=0., dye=None)
    elif name in DYES:
        hair["dye"] = name
    hair.update(changes)
    if hair.get("dye") and hair["dye"] not in DYES:
        raise ValueError(f"unknown hair dye {hair['dye']!r}")
    return dict(hair=hair, hair_color=hair.get("dye") or name or shade(hair), **wardrobe(seed, age, asked, sex, designed))


def for_build(seed, look, age, skin, hair, shoes, clothes, suit, **asked):
    """Resolve style requests on a raw body. Leave ready parameters and garment files alone."""
    outfit = isinstance(clothes, (dict, list, tuple)) or isinstance(clothes, str) and clothes in CLOTHES
    cut = isinstance(hair, (str, list, tuple)) or isinstance(hair, dict) and hair and (
        set(hair) <= set(STYLES) or isinstance(hair.get("style"), (list, tuple, dict)))
    pair = isinstance(shoes, (list, tuple)) or isinstance(shoes, dict) and shoes and (
        set(shoes) <= set(MODELS) or isinstance(shoes.get("model"), (list, tuple, dict)))
    if seed is None and not (outfit or cut or pair or any(v is not None for v in asked.values())):
        return hair, shoes, clothes, suit
    skin = skin if isinstance(skin, dict) else vars(skin) if skin else {}
    if outfit:
        asked["clothes"], clothes = clothes, None
    if shoes is not None:
        asked["shoes"] = shoes.to_dict() if isinstance(shoes, ShoeParams) else shoes
    if hair is not None:
        asked["hair"] = hair.to_dict() if isinstance(hair, HairParams) else hair
    wear = draw(seed if seed is not None else skin.get("seed", 0), look, age, skin.get("melanin"),
                **{k: v for k, v in asked.items() if v is not None})
    if suit is True:
        suit = plain(wear["clothes"], wear["colors"])
    return wear["hair"], wear["shoes"], clothes, suit


#: cuts for women and men with straight or wavy hair, and with coils.
#: the shares are guesses: hairdressers' guides say what is asked for, not how often.
_CUTS = {"smooth": ({"lob": .22, "layers": .19, "long": .08, "bob": .12, "shag": .06, "pixie": .07, "curls": .06, "ponytail": .11, "bun": .08, "slick": .005, "buzz": .005},
                    {"textured": .16, "side part": .28, "swept back": .11, "curly top": .09, "edged": .06, "crop": .08, "buzz": .15, "slick": .03, "long": .03, "shag": .02, "ponytail": .02, "bun": .01}),
         "coils": ({"coily": .86, "buzz": .14}, {"buzz": .45, "coily": .55})}


def _cut(asked, styling: float, texture: float, age: float, u: float, rng, bald: float = 0.0) -> dict:
    """A haircut and its measures: weights by styling, texture and age, or what is asked for."""
    there = HairParams.__dataclass_fields__
    numbers = rng.random(12)
    if not asked:
        coils, k, weights = float(np.clip((texture - 0.42) / 0.18, 0, 1)), years.loose(age), {}
        tilt = {"edged": 10 * max(texture - .36, 0), "curls": 4 * texture, "curly top": 4 * texture, "swept back": 1.2 - texture,
                "long": 1 - .75 * k, "layers": 1 - .7 * k, "lob": 1 + .6 * k, "textured": 1 - .6 * k, "side part": 1 + .8 * k,
                "ponytail": 1 - .6 * k, "crop": 1 + (1 - styling) * .5 * k, "bob": 1 + .8 * k, "pixie": 1 + 2 * k, "bun": 1 + .3 * k}
        for kind, much in (("smooth", 1 - coils), ("coils", coils)):
            for table, share in zip(_CUTS[kind], (1 - styling, styling)):
                for style, w in table.items():
                    w *= tilt.get(style, 1.)
                    if bald > 0.3 and style not in ("crop", "buzz", "coily", "edged"):       # combed or falling hair around a bald crown looks odd
                        style = "crop"
                    weights[style] = weights.get(style, 0.0) + much * share * w
        names, p = list(weights), np.cumsum(list(weights.values()))
        asked = names[min(int(np.searchsorted(p, u * p[-1])), len(names) - 1)]
    style = asked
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
        if style in ("layers", "shag"):
            out["part"] = side * (2 + 6 * d)                    # a wide part sweeps the fringe across both eyes
    out["sideburn"] = 0.6 + 0.6 * h
    return {k: v if isinstance(v, str) else float(v) for k, v in out.items() if k in there}


def fallback(outfit, error):
    from .dressing import MissingSolver
    reason = "no cloth solver (geosky native)" if isinstance(error, MissingSolver) else (str(error) or "fit failed").partition("\n")[0].partition(". ")[0]
    return f"{reason}. Wearing the plain suit in {outfit} colors."
