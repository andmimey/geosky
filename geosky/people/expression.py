"""Faces that move: controls with names people understand, whole expressions made of them, and what moves along.

    face = expression.Face(model, figure)              # a figure at rest, after eyes.settle
    vertices = face({"smile": 0.6, "blink_left": 1})   # about a millisecond; or a name: face("laugh"), face("relaxed")
    held = face.hold(parts, strands)                   # eyes.parts and hair.grow of the figure at rest: a few seconds, once
    parts, strands = held(vertices)                    # the same parts and hairs on that face
    lines = face.creases(vertices)                     # how far the skin is pushed together where wrinkles form

GNM has 383 numbers for the expression, without names. Each control here says how many millimeters a few places of the
face move; of all expressions that do just that, the most ordinary one is taken (``directions``). Values run from 0 to 1.
Settled eyes, hair and wrinkles are made once for the face at rest and hold on to the skin, so nothing flickers in a film.

Not done: speech (no set of mouth shapes for sounds), the neck, cheeks blown up, and lips that stick together as they part.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import eyes as eye_shapes
from .hair import _over_skin
from .surface import MM, Figure, Nearest, step, subdivide, unit, vertex_normals

F = np.float32


# ---------------------------------------------------------------- places on the face
def places(model) -> dict:
    """Named places of the face: a few vertices each, found on the average head from the groups of the model."""
    if getattr(model, "_places", None) is not None:
        return model._places
    v = model.template
    g = lambda name: model.group(name) > 0
    x, y, z = v.T
    out = {}
    lips = g("upper_lip") | g("lower_lip")
    skin = np.zeros(model.nv, bool)
    skin[np.unique(model.quads[g("skin")[model.quads].all(1)])] = True
    beside = np.zeros(model.nv, bool)
    beside[np.unique(model.quads[g("eye_sockets")[model.quads].any(1) & ~g("eye_sockets")[model.quads].all(1)])] = True
    for side, s in (("left", 1.0), ("right", -1.0)):
        here = x * s > 0
        rim = beside & g("eye_sockets") & here                           # the ring of vertices along the edge of the lids
        c = v[g(side + "_eye") & g("pupils")].mean(0)
        mid = rim & (np.abs(x - c[0]) < 0.0045)
        out["upper_lid_" + side], out["lower_lid_" + side] = mid & (z > c[2]), mid & (z < c[2])
        brow = g(side + "_brow_region")
        a, b = np.percentile(x[brow] * s, [0, 100])
        third = np.clip(((x * s - a) / (b - a) * 3).astype(int), 0, 2)
        for k, name in enumerate(("brow_inner_", "brow_middle_", "brow_outer_")):
            out[name + side] = brow & (third == k)
        out["corner_" + side] = lips & (x * s > (x * s)[lips].max() - 0.0015)
        far = (x * s)[lips].max()
        for lip in ("upper", "lower"):
            out[lip + "_lip_" + side] = g(lip + "_lip") & (np.abs(x * s - 0.45 * far) < 0.0035)
        nose = g("nose_region")
        low = nose & (z < z[nose].min() + 0.016)
        out["nostril_" + side] = low & (x * s > (x * s)[low].max() - 0.003)
        out["nose_flank_" + side] = nose & (np.abs(z - (z[nose].min() + 0.028)) < 0.005) & (x * s > 0.006)
        out["cheek_" + side] = g(side + "_infraorbital_region")
        out["rim_" + side] = rim
    middle = np.abs(x) < 0.0035
    out["upper_lip"], out["lower_lip"] = g("upper_lip") & middle, g("lower_lip") & middle
    out["chin"] = g("chin_region") & (np.abs(x) < 0.008)
    teeth = g("teeth") & g("lower_teeth_and_gums") & (np.abs(x) < 0.006)
    out["jaw"] = teeth & (y < y[teeth].min() + 0.004)
    tip = g("tongue")
    out["tongue"] = tip & (y < y[tip].min() + 0.004)
    model._places = {k: np.flatnonzero(m) for k, m in out.items()}
    empty = [k for k, p in model._places.items() if not len(p)]
    if empty:
        raise ValueError(f"nothing found on this body for {', '.join(empty)}")
    return model._places


#: Parts of the face that are held still unless a control moves them.
REGIONS = {
    "brow": ("brow_region",), "forehead": ("forehead_region", "middle_brow_region"), "lids": ("orbital_region", "eye_sockets"),
    "cheeks": ("infraorbital_region", "zygomatic_region", "cheek_region"), "nose": ("nose_region",),
    "upper_lip": ("upper_lip_region", "upper_lip"), "lower_lip": ("lower_lip_region", "lower_lip"), "chin": ("chin_region",),
    "jaw": ("lower_teeth_and_gums",), "sides": ("parotid_region", "temple_region", "ears"), "tongue": ("tongue",),
}


def C(doc, moves, **marks):
    """One control: what it is, the parts of the face it may move, and how far each place goes in millimeters
    (out from the middle of the face or, for a place in the middle, to the person's left; back; up). None leaves a number free."""
    return {"doc": doc, "moves": moves.split(), "marks": marks}


_ = None
CONTROLS = {
    "blink_left": C("The left eye closes: 1 brings the lids together.", "lids",
        upper_lid_left=(_, _, -6.5), lower_lid_left=(_, _, 1.0), brow_middle_left=(0, 0, 0)),
    "squint": C("Lower lids rise and the eyes narrow, as against the sun.", "lids cheeks",
        upper_lid=(_, _, -1.6), lower_lid=(_, _, 2.0), brow_middle=(_, _, -1.0)),
    "wide_eyes": C("Upper lids lift off the iris.", "lids", upper_lid=(_, _, 2.0), lower_lid=(_, _, -0.4), brow_middle=(_, _, 0.5)),
    "brow_inner_up": C("The inner ends of the brows rise: worry, grief.", "brow forehead lids",
        brow_inner=(-0.8, _, 5.0), brow_middle=(_, _, 1.6), brow_outer=(_, _, 0), upper_lid=(_, _, 0.2)),
    "brow_outer_up_left": C("The outer half of the left brow rises.", "brow forehead lids",
        brow_outer_left=(_, _, 5.0), brow_middle_left=(_, _, 5.0), brow_inner_left=(_, _, 1.5), upper_lid_left=(_, _, 0.3)),
    "brow_lower": C("Brows go down and together: anger, bright light, hard thinking.", "brow forehead lids nose",
        brow_inner=(-3.0, _, -4.0), brow_middle=(_, _, -3.4), brow_outer=(_, _, -1.2), upper_lid=(_, _, -0.6)),
    "nose_wrinkle": C("The sides of the nose draw up, the nostrils with them.", "nose cheeks upper_lip lids brow forehead",
        nose_flank=(_, _, 3.2), nostril=(1.0, _, 3.6), upper_lip=(_, _, 2.6), brow_inner=(_, _, -2.2), corner=(_, _, 0.4), jaw=(0, 0, 0)),
    "cheek_raise": C("Cheeks lift and push up the lower lids: the part of a smile the eyes take.", "cheeks lids sides nose",
        cheek=(_, -1.0, 3.0), lower_lid=(_, _, 1.3), upper_lid=(_, _, -0.4), corner=(0.5, _, 0.8), jaw=(0, 0, 0)),
    "smile_left": C("The left corner of the mouth goes up, out and back.", "cheeks upper_lip lower_lip sides nose",
        corner_left=(8.0, 4.5, 7.5), corner_right=(0, _, 0), jaw=(0, 0, 0), upper_lip=(0, _, 0.4), lower_lip=(0, _, 0.4)),
    "dimple": C("Corners of the mouth pulled straight back into the cheeks.", "cheeks upper_lip lower_lip sides",
        corner=(4.5, 4.5, 0.8), upper_lip=(_, _, 0), lower_lip=(_, _, 0), jaw=(0, 0, 0)),
    "frown": C("Corners of the mouth go down.", "cheeks upper_lip lower_lip chin sides",
        corner=(0.4, _, -4.5), upper_lip=(_, _, -0.3), lower_lip=(_, _, 0.2), jaw=(0, 0, 0)),
    "stretch": C("The mouth is drawn wide and flat: fear, effort.", "cheeks upper_lip lower_lip chin sides",
        corner=(6.0, 2.5, -2.0), upper_lip=(_, _, -0.3), lower_lip=(_, _, -1.8), jaw=(0, 0, 0)),
    "pucker": C("Lips pushed forward and together, as for a kiss.", "cheeks upper_lip lower_lip chin nose",
        corner=(-8.0, -3.0, 0.0), upper_lip=(0, -4.0, 0.2), lower_lip=(0, -4.0, 0.4), jaw=(0, 0, 0)),
    "funnel": C("Lips forward and open, as for a long O.", "cheeks upper_lip lower_lip chin nose",
        corner=(-5.0, -2.5, 0.0), upper_lip=(0, -4.0, 2.2), lower_lip=(0, -4.0, -3.4), jaw=(0, 0, -2.0)),
    "lip_press": C("Lips pressed on each other until less of them shows.", "upper_lip lower_lip chin cheeks",
        upper_lip=(0, 2.0, -2.0), lower_lip=(0, 2.0, 2.4), upper_lip_side=(_, 1.8, -1.8), lower_lip_side=(_, 1.8, 2.0), corner=(1.0, _, 0), jaw=(0, 0, 0)),
    "upper_lip_up": C("The upper lip lifts and shows the teeth.", "upper_lip cheeks nose",
        upper_lip=(0, _, 5.0), upper_lip_side=(_, _, 5.0), lower_lip=(0, _, 0), nostril=(_, _, 1.2), corner=(0.6, _, 1.0), jaw=(0, 0, 0)),
    "lower_lip_down": C("The lower lip drops and shows the lower teeth.", "lower_lip chin cheeks",
        lower_lip=(0, _, -5.5), lower_lip_side=(_, _, -5.5), upper_lip=(0, _, 0), corner=(0.8, _, -0.8), jaw=(0, 0, 0)),
    "chin_raise": C("The chin pushes the lower lip up: doubt, holding back tears.", "lower_lip chin upper_lip",
        chin=(0, _, 3.0), lower_lip=(0, -1.6, 2.4), upper_lip=(0, -0.6, 1.4), corner=(_, _, -1.0), jaw=(0, 0, 0)),
    "jaw_open": C("The mouth opens: 1 is a wide open mouth.", "jaw chin lower_lip upper_lip cheeks sides tongue",
        jaw=(0, _, -20.0), corner=(-1.5, _, -7.0), upper_lip=(0, _, 0.6), tongue=(0, 3.0, -15.0)),
    "jaw_slack": C("The jaw hangs a little behind closed lips, as when nobody is talking: the teeth part and the lips rest on each other.",
        "jaw chin lower_lip upper_lip cheeks sides tongue",
        jaw=(0, _, -3.0), chin=(0, _, -2.0), upper_lip=(0, 0.4, 0), lower_lip=(0, 0.3, -0.3), corner=(-0.3, 0.2, -0.7), tongue=(0, _, -2.4)),
    "jaw_side": C("The jaw goes to the person's left; negative to the right.", "jaw chin lower_lip upper_lip cheeks sides tongue",
        jaw=(7.0, _, -1.2), chin=(7.4, _, _), lower_lip=(5.2, _, _), upper_lip=(1.1, _, 0), nostril=(0, _, 0)),
    "tongue_out": C("The tongue comes forward over the lower teeth. Open the jaw with it.", "tongue", tongue=(0, -14.0, 3.0)),
}
MIRRORED = {"blink_left": "blink_right", "brow_outer_up_left": "brow_outer_up_right", "smile_left": "smile_right"}


def _marks(control, places, mirrored=False):
    """(place, axis, sign, meters) of one control. A name without a side stands for both."""
    out = []
    for name, move in control["marks"].items():
        for place, side in _sides(name, places):
            if mirrored:
                place, side = (place.replace("left", "right") if side > 0 else place.replace("right", "left")) if side else place, -side
            for axis, d in enumerate(move):
                if d is not None:
                    sign = side if axis == 0 and side else (-1.0 if axis == 0 and mirrored else 1.0)
                    out.append((place, axis, sign * d * MM))
    return out


def _sides(name, places):
    if name.endswith("_side"):
        name = name[:-5]
        return [(name + "_left", 1.0), (name + "_right", -1.0)]
    if name.endswith("_left") or name.endswith("_right"):
        return [(name, 1.0 if name.endswith("left") else -1.0)]
    if name in places:
        return [(name, 0.0)]
    return [(name + "_left", 1.0), (name + "_right", -1.0)]


#: How strongly a part that should keep still is held against how ordinary the expression is, and how strongly a part that may move.
HELD, FREE = 60.0, 0.6


def directions(model, detail=False):
    """Control names and their directions (N, 383) in the model's expression numbers.

    Each is the solution of a small least-squares problem: of all expressions that move the places exactly as the control says,
    the one with the smallest numbers (GNM counts them in standard deviations of real faces) and the least movement elsewhere."""
    if getattr(model, "_controls", None) is None:
        at = places(model)
        rows = {}
        x = model.template[:, 0]
        parts = []
        for name, groups in REGIONS.items():
            mask = np.zeros(model.nv, bool)
            for g in groups:
                for full in ([g] if g in model._groups else ["left_" + g, "right_" + g]):
                    mask |= model.group(full) > 0
            for side, half in (("left", x > 0), ("right", x <= 0)):
                parts.append((name, side, np.flatnonzero(mask & half)))
        n = model.expression_dim

        def basis_at(vertices):
            out = np.zeros((n, len(vertices), 3), F)
            for cols, moved, b in model.ex_blocks:
                where = np.searchsorted(moved, vertices)
                there = np.flatnonzero(moved[np.minimum(where, len(moved) - 1)] == vertices)
                if len(there):
                    out[np.ix_(cols, there)] = b.reshape(len(cols), -1, 3)[:, where[there]]
            return out

        quiet = {}
        for name, side, v in parts:
            b = basis_at(v).reshape(n, -1) / MM
            quiet[name, side] = (b @ b.T).astype(float) / max(len(v), 1)
        spots = {k: basis_at(p).astype(float).mean(1) for k, p in at.items()}
        names, out, size = [], [], {}
        todo = []
        for name, control in CONTROLS.items():
            todo.append((name, control, False))
            if name in MIRRORED:
                todo.append((MIRRORED[name], control, True))
        for name, control, mirrored in todo:
            marks = _marks(control, at, mirrored)
            one = name.endswith("_left") or name.endswith("_right")
            H = np.eye(n)
            for (part, side), q in quiet.items():
                may = part in control["moves"] and not (one and not name.endswith(side) and part not in ("upper_lip", "lower_lip"))
                H += (FREE if may else HELD) * q * 0.02
            A = np.array([spots[place][:, axis] for place, axis, _ in marks]) / MM
            t = np.array([d for _, _, d in marks]) / MM
            K = np.linalg.solve(H, A.T)
            z = K @ np.linalg.lstsq(A @ K, t, rcond=1e-9)[0]
            names.append(name)
            out.append(z)
            size[name] = float(np.linalg.norm(z)), float(np.abs(A @ z - t).max())
        model._controls = names, np.array(out), size
    return model._controls if detail else model._controls[:2]


# ---------------------------------------------------------------- values that go together
#: Controls that pull the same place opposite ways, or the same way: together they may not add up to more than the number.
TOGETHER = [
    (1.0, "smile_left", "frown"), (1.0, "smile_right", "frown"), (1.0, "wide_eyes", "squint"), (1.0, "brow_inner_up", "brow_lower"),
    (1.0, "pucker", "stretch"), (1.0, "pucker", "smile_left"), (1.0, "pucker", "smile_right"), (1.0, "pucker", "funnel", "upper_lip_up"), (1.0, "funnel", "stretch"),
    (1.0, "funnel", "smile_left"), (1.0, "funnel", "smile_right"), (1.0, "pucker", "dimple"), (1.0, "funnel", "lip_press"),
    (1.3, "smile_left", "stretch", "dimple"), (1.3, "smile_right", "stretch", "dimple"), (1.6, "smile_left", "upper_lip_up", "nose_wrinkle"),
    (1.6, "smile_right", "upper_lip_up", "nose_wrinkle"), (1.0, "lip_press", "jaw_open"), (1.0, "lip_press", "upper_lip_up"),
    (1.0, "lip_press", "lower_lip_down"), (1.0, "chin_raise", "jaw_open"), (1.0, "jaw_slack", "jaw_open"), (1.0, "jaw_slack", "lip_press"), (1.0, "chin_raise", "lower_lip_down"),
    (1.2, "jaw_open", "lower_lip_down"), (1.3, "jaw_open", "funnel", "pucker"),
]


def names() -> list:
    """All controls, in the order of ``directions``."""
    out = []
    for name in CONTROLS:
        out += [name, MIRRORED[name]] if name in MIRRORED else [name]
    return out


#: Only these open the mouth. With any other control closed lips stay closed.
OPEN_MOUTH = ("jaw_open", "funnel", "upper_lip_up", "lower_lip_down")

#: Names that stand for both sides.
BOTH = {"blink": ("blink_left", "blink_right"), "smile": ("smile_left", "smile_right"), "brow_outer_up": ("brow_outer_up_left", "brow_outer_up_right")}


def settle_values(values: dict | str | None, strength: float = 1.0) -> np.ndarray:
    """Values as an array in the order of ``names``: whole expressions and names for both sides taken apart, limits applied.

    Values run from 0 to 1 (jaw_side from -1 to 1). Where two controls pull at the same place, both give way in
    proportion, so any mixture stays a face: ``TOGETHER`` lists them."""
    if values is None:
        values = {}
    if isinstance(values, str):
        if values not in EXPRESSIONS:
            raise ValueError(f"no expression {values!r}; there are {', '.join(EXPRESSIONS)}")
        values = EXPRESSIONS[values]
    order = names()
    out = np.zeros(len(order))
    for name, value in values.items():
        for one in BOTH.get(name, (name,)):
            if one not in order:
                raise ValueError(f"no control {name!r}; there are {', '.join(order + list(BOTH))}")
            out[order.index(one)] = np.clip(float(value) * strength, -1.0 if one == "jaw_side" else 0.0, 1.0)
    share = np.ones(len(order))
    for most, *group in TOGETHER:
        rows = [order.index(name) for name in group]
        share[rows] = np.minimum(share[rows], most / max(out[rows].sum(), most))
    out *= share
    # A wide grin takes up some of the slack needed to drop the jaw fully.
    jaw = order.index("jaw_open")
    smile = max(out[order.index("smile_" + side)] for side in ("left", "right"))
    out[jaw] -= .34 * smile * step(out[jaw], .43, 1.)
    side = order.index("jaw_side")                                       # the jaw swings least when it is wide open
    out[side] *= 1 - 0.5 * out[order.index("jaw_open")]
    return out


#: Whole faces.
EXPRESSIONS = {
    "rest": {},
    "relaxed": {"smile": .14, "cheek_raise": .19, "squint": .19, "brow_inner_up": .02, "brow_outer_up": .06},
    # What "rest" gets wrong: the bare body has the lids a millimeter higher than people who wait, the corners of the mouth level
    # and the teeth on each other, so it stares with a set mouth. Here the lids cover 2.4 mm of the iris above and 1 mm below,
    # against 1.7 and 0.4 at rest: more above and less below looks rolled up, more below is a squint. They let the jaw hang behind closed lips.
    # The brows do nothing, and the corners go down less than half as far as in "sad": it is the lids that are bored. Let the eyes look level past the camera (``look_at`` of ``person.build``), not into it.
    "blank": {"blink": 0.02, "squint": 0.33, "jaw_slack": 0.50, "frown": 0.09},
    "bored": {"blink": 0.02, "squint": 0.33, "jaw_slack": 0.80, "frown": 0.08},
    "slight_smile": {"smile": 0.42, "cheek_raise": 0.35, "squint": 0.08, "dimple": 0.08, "brow_inner_up": .11, "brow_outer_up": .19},
    "open_smile": {"smile": .8, "upper_lip_up": .35, "jaw_open": .06, "cheek_raise": .65, "squint": .24,
                   "brow_inner_up": .21, "brow_outer_up": .33},
    "laugh": {"smile": .95, "cheek_raise": 1., "squint": .68, "wide_eyes": .40, "dimple": .09,
              "jaw_open": .39, "upper_lip_up": .68, "nose_wrinkle": .05, "brow_lower": .15},
    "sad": {"brow_inner_up": 0.75, "frown": 0.38, "chin_raise": 0.30, "blink": 0.20},
    "angry": {"brow_lower": 0.95, "wide_eyes": 0.20, "nose_wrinkle": 0.30, "lip_press": 0.60, "frown": 0.15},
    "surprised": {"brow_inner_up": 0.65, "brow_outer_up": 0.65, "wide_eyes": 0.65, "jaw_open": 0.38},
    "disgust": {"nose_wrinkle": 0.95, "brow_lower": 0.45, "squint": 0.30, "upper_lip_up": 0.22, "frown": 0.20, "chin_raise": 0.25},
    "concentrating": {"brow_lower": 0.50, "squint": 0.28, "lip_press": 0.35},
    "asleep": {"blink": 1.0, "jaw_open": 0.05},
}


# ---------------------------------------------------------------- teeth
#: how much shorter than the ones in the middle the teeth are, from the middle to the back, in millimeters: above and below
ARC = ((0, 0.45, 0.30, 0.75, 1.0, 1.2, 1.4, 1.5), (0, 0.0, 0.0, 0.3, 0.5, 0.6, 0.7, 0.8))


def _contact(figure, p, seed):
    """Bend both lips together along the line of contact. Work in millimeters on the upright head."""
    rng = np.random.default_rng([seed, 618])
    upper, lower = figure["upper_lip"], figure["lower_lip"]
    lip = upper | lower
    center = p[lip].mean(0)
    row = np.flatnonzero(figure["skin"] & (np.linalg.norm(p - center, axis=1) < .04))
    x, y, z = ((p[row] - center) / MM).T

    # The free edges overlap. Follow the middle of that overlap, even on a tilted mouth.
    def edge(mask, sign):
        across, _, high = ((p[mask] - center) / MM).T
        return sign * (sign * high - .24 * (x[:, None] - across)**2).max(1)

    h = z - .5 * (edge(upper, -1) + edge(lower, 1))
    u = x - rng.uniform(-.9, .9)
    hollow = np.exp(-((abs(u) - rng.uniform(5., 7.)) / 3.1)**2)
    bud = np.exp(-(u / rng.uniform(3.1, 4.4))**2)
    ripple = np.sin(.77 * x + rng.uniform(0, 6.28)) + .55 * np.sin(1.35 * x + rng.uniform(0, 6.28))
    bend = -rng.uniform(.41, .54) * bud + (.22 + rng.uniform(-.10, .10) * np.sign(u)) * hollow + .10 * ripple
    near = step(abs(x), 20, 13) * np.exp(-(h / 3.7)**2) * lip[row]
    move = np.zeros((len(row), 3))
    move[:, 2] = near * bend
    move[:, 1] = near * (.14 * ripple + .14 * hollow - .24 * bud * upper[row])
    for sign in (-1, 1):
        tip = lip[row] & (sign * x > (sign * x[lip[row]]).max() - 1.5)
        dx, dy, dz = (a - a[tip].mean() for a in (sign * x, y, z))
        # The outer lips barely overlap after subdivision. Let the lower edge sit behind the upper.
        seal = step(dx, -15, -9) * step(dx, 0., -1.5) * np.exp(-(h / 2.8)**2)
        move[:, 2] += .15 * seal * (lower[row].astype(float) - upper[row])
        # Fill the broad pit beyond the corner, leaving a short crease under the upper lip.
        line = dz + rng.uniform(.12, .42) * dx
        fold = np.exp(-((dx - 2.8) / 3.6)**2 - (line / 2.8)**2 - (dy / 5)**2)
        tuck = np.exp(-((dx - .5) / 1.8)**2 - (line / .86)**2 - (dy / 3)**2)
        move[:, 1] += rng.uniform(.55, .82) * tuck - rng.uniform(.6, .85) * fold
    keep = np.linalg.norm(move, axis=1) > .001
    return row[keep], MM * move[keep]


def settle_teeth(figure: Figure, seed: int = 0, *, look=None, age=25) -> Figure:
    """Teeth that touch their neighbors. The body has each tooth as a small box; made smooth, boxes shrink and stand apart, and
    the corner teeth end in points; here their edges follow one arc. ``seed`` varies length, turn and tone a very little. Do this once for the
    figure at rest, before ``Face``. Give ``look`` and ``age`` to fit the bite now. Without them the teeth are only shaped
    here and ``Face`` fits them to the lips with an average amount showing. ``marks["tooth"]`` keeps three values per vertex for the material: the tone of the tooth
    (0 to 1), how near its neck (0 at the edge, 1 at the gum) and how far back in the mouth (0 to 1)."""
    rng = np.random.default_rng([seed, 5])
    spacing = np.random.default_rng([seed, 81])
    crowd = spacing.uniform(.25, 1.)
    tips = np.zeros_like(figure.vertices)
    mark = np.zeros((len(figure.vertices), 3))
    v = figure.vertices.astype(float)
    turn = figure.turned()
    p = v @ turn.T
    quads = figure.quads[figure.faces("teeth")]
    label = np.arange(len(v))
    while True:                                                          # every tooth gets the lowest number of its vertices
        low = label[quads].min(1)
        new = label.copy()
        np.minimum.at(new, quads.ravel(), np.repeat(low, 4))
        if np.array_equal(new, label):
            break
        label = new
    owner = label[quads[:, 0]]
    below = figure["lower_teeth_and_gums"]
    for lower in (False, True):
        teeth = []
        for k in np.unique(owner):
            used, own = np.unique(quads[owner == k], return_inverse=True)
            if below[used].all() == lower:
                teeth.append((p[used].mean(0), used, subdivide(p[used], own.reshape(-1, 4), 2)[0]))
        middle = np.mean([t[0] for t in teeth], 0) + [0, 0.004, 0]
        teeth.sort(key=lambda t: np.arctan2(t[0][0] - middle[0], middle[1] - t[0][1]))      # along the arch, right to left
        centers = np.array([t[0] for t in teeth])
        tangents = np.gradient(centers, axis=0) * [1, 1, 0]
        tangents = unit(tangents)
        toward = 1.0 if lower else -1.0                                  # where the biting edge is
        front = np.argsort(np.abs(centers[:, 0]))[:4]
        edge = np.mean([(teeth[k][2][:, 2] * toward).max() for k in front])
        ends = []                                                        # the outermost points of the smooth teeth, near their edge
        for (c, _, fine), t in zip(teeth, tangents):
            crown = fine[(fine[:, 2] * toward) > (fine[:, 2] * toward).max() - 0.006]
            u = (crown - c) @ t
            ends.append((crown[u.argmin()], crown[u.argmax()]))
        for k, (c, used, fine) in enumerate(teeth):
            t = tangents[k]
            u, h = (fine - c) @ t, (fine[:, 2] * toward).max() - fine[:, 2] * toward
            q, own_h = (p[used] - c) @ t, (fine[:, 2] * toward).max() - p[used][:, 2] * toward
            levels = np.linspace(0, 0.008, 9)
            grow = np.ones(len(used))
            for side, other in ((-1, k - 1), (1, k + 1)):
                if not 0 <= other < len(teeth):
                    continue
                mine, theirs = ends[k][(side + 1) // 2], ends[other][(1 - side) // 2]
                reach = side * ((mine + theirs) / 2 - c) @ t
                wide = np.array([np.max(side * u[np.abs(h - x) < 0.0008], initial=0.0005) for x in levels])
                share = np.minimum(wide / wide.max(), 1) ** np.interp(levels, [0, 0.001, 0.0025], [0.8, 0.5, 0.35])     # fuller toward the edge
                factor = np.clip(reach * share / wide, 1.0, 1.25)
                mask = side * q > 0
                grow[mask] = np.interp(own_h[mask], levels, factor)
            p[used] += ((grow - 1) * q)[:, None] * t
            # the edges follow one smooth arc, the two in the middle longest; the corner teeth lose their points
            place = min(abs(k - len(teeth) // 2), abs(k - len(teeth) // 2 + 1))
            arc = np.interp(place, np.arange(8), ARC[lower]) * MM + rng.normal(0, 0.00005)
            low = step(own_h, 0.0035, 0.0010) * (0.6 if place == 2 else 0.3 if place in (1, 3) else 0.0)
            p[used, 2] += toward * low * np.minimum(own_h, 0.0025)
            now = (subdivide(p[used], np.searchsorted(used, quads[owner == label[used[0]]]), 2)[0][:, 2] * toward).max()
            p[used, 2] += toward * (edge - arc - now) * step(own_h, 0.0075, 0.0005)
            turned, d = rng.normal(0, np.radians(0.7)), p[used, :2] - c[:2]
            p[used, :2] = c[:2] + d @ np.array([[np.cos(turned), np.sin(turned)], [-np.sin(turned), np.cos(turned)]])
            mark[used] = np.column_stack([np.full(len(used), rng.random()), step(own_h, 0.003, 0.0095),
                                          np.full(len(used), step(c[1] - centers[front, 1].min(), 0.004, 0.030))])
            if place < 5:
                # Share a little of the lateral incisor with its larger neighbor.
                # The arch climbs past the canine, leaving a low point on its tip.
                side = np.sign(c[0])
                gap, twist, stagger = spacing.uniform(-1, 1, 3)
                angle = 1.6 * twist
                offset = np.tile(.10 * gap * t, (len(q), 1))
                if lower:
                    angle *= 4 * crowd
                    offset -= side * .15 * crowd * t
                    offset[:, 2] = .15 * stagger
                else:
                    offset[:, 2] = (-.20, .10, -.14, 1.12, .90)[place]
                    if place < 2:
                        contact = side * q if place == 0 else -side * q
                        offset += side * .39 * step(contact, -.002, .003)[:, None] * t
                    if place == 2:
                        angle += side * 5
                        offset[:, 2] += 1.68 * step(abs(q), .0002, .004)
                offset += stagger * (.38 * crowd if lower else .11) * np.array([-t[1], t[0], 0.])
                twist = np.radians(angle) * np.cross([0., 0., 1.], p[used] - c)
                tips[used] = (twist + MM * offset) * step(own_h, .008, .002)[:, None]
    marks = {**figure.marks, "tooth": mark, "crowns": tips[figure["teeth"]] @ turn}
    marks["ease"] = float(step(np.random.default_rng([seed, 149]).random(), .35, 1.))
    if look is None:
        marks["tooth_seed"] = seed
    else:
        marks["smile"] = _bite(figure, p, seed, look, age)
    # the lining of the cheeks bulges in between the back teeth and closes behind the last one; the body has an empty pocket there
    crowns, lining = p[np.unique(quads)], np.flatnonzero(figure["mouth_sock"])
    front, bite = crowns[:, 1].min(), crowns[~below[np.unique(quads)], 2].min()
    back = crowns[:, 1].max() - front
    x, deep, level = p[lining, 0], p[lining, 1] - front, step(np.abs(p[lining, 2] - bite), 0.016, 0.006)
    at = np.linspace(0, back, 12)
    outer = np.array([np.abs(crowns[np.abs(crowns[:, 1] - front - a) < 0.005, 0]).max() for a in at])
    wall = np.interp(deep, at, np.maximum.accumulate(outer)) - 0.003
    p[lining, 0] -= np.sign(x) * np.maximum(np.abs(x) - wall, 0) * step(deep, 0.014, 0.028) * level
    p[lining, 1] -= np.maximum(deep - (back - 0.008), 0) * step(np.abs(x), 0.014, 0.024) * level
    p = tuck_in(figure, p)
    vertices = p @ turn
    if "lip_roll" in marks:  # only mouths fitted automatically
        row, shift = _contact(figure, p, seed)
        marks["contact"] = row, shift @ turn
        vertices[row] += shift @ turn
    return replace(figure, vertices=vertices, marks=marks)


def _bite(figure, p, seed, look=None, age=25):
    """Fit both arches to the upper lip in the upright head. Keep each person's way of smiling."""
    # Incisor display follows the free edge before the resting roll.
    if "lip_roll" in figure.marks:
        row, roll = figure.marks["lip_roll"]
        p[row] -= roll
    below = figure["lower_teeth_and_gums"]
    # Incisor display at rest (Vig and Brundo). Measure from the free edge,
    # allowing for rounding of the lip and tooth on the smooth surface.
    gum, teeth = figure["gums"], figure["teeth"]
    lip = figure["upper_lip"]
    x, y, z = p.T
    center = abs(x - x[lip].mean()) < .004
    edge = z[teeth & ~below & center].min()
    high = z[lip & center].min()
    # Close a daylight gap in a thin mouth with the soft part of the lower lip.
    low = figure["lower_lip"]
    gap = high - z[low & center].max()
    if gap > -.0016:
        free = step(abs(x - x[lip].mean()), np.ptp(x[lip]) * .51, .006)
        z[low] += (gap + .0016) * free[low] * step(z[low] - high, -.012, -.002)
    luck, gum_show, lower, wide = np.random.default_rng([seed, 75]).uniform(-1, 1, 4)
    young = {"man": 1.9, "woman": 3.4}.get(look, 2.65)
    show = young * step(age or 25, 65, 25) + .32 * luck
    drop = edge - high + (show - .28) * MM
    # Both arches travel together. Lengthen the short front crowns
    # toward the root, leaving the biting edges in place.
    front = step(y - y[teeth].min(), .032, .009)
    upper = (teeth | gum) & ~below
    z[upper] += .0032 * front[upper] * step(z[upper] - edge, .001, .008)
    z[teeth | gum | figure["tongue"]] -= drop
    # The first ring belongs to the lips. Moving it changes even a closed mouth.
    lining = figure["mouth_sock"].copy()
    lining[figure.quads[(lip | low)[figure.quads].any(1)]] = False
    z[lining] -= drop * step(y[lining] - y[teeth].min(), 0., .016)
    rise = .00225 + .00075 * gum_show + .0013 * step(show, 2.95, 1.9)
    if "lip_roll" in figure.marks:
        p[row] += roll
    return drop, rise, lower, wide, step(age or 25, 30, 68)


def _nearest(a, b) -> tuple:
    """The nearest of ``b`` for each of ``a``, all against all: quicker than cells for some hundred points."""
    index, far = np.empty(len(a), int), np.empty(len(a))
    own = (b * b).sum(1)
    for i in range(0, len(a), 256):
        d = own - 2 * a[i:i + 256] @ b.T
        k = index[i:i + 256] = d.argmin(1)
        far[i:i + 256] = np.linalg.norm(a[i:i + 256] - b[k], axis=1)
    return index, far


class _Mouth:
    """The skin around the mouth of an upright head, and how far gums, teeth, tongue and the lining of the mouth lie outside it."""

    def __init__(self, figure: Figure, points):
        lips, sock, quads = figure["upper_lip"] | figure["lower_lip"], figure["mouth_sock"], figure.quads
        c = points[lips].mean(0)
        near = (np.abs(points[:, 0] - c[0]) < 0.045) & (np.abs(points[:, 2] - c[2]) < 0.050) & (points[:, 1] < c[1] + 0.045)
        ends = quads[sock[quads].any(1) & ~sock[quads].all(1)]
        rim = np.unique(ends[~sock[ends]])
        used, own = np.unique(quads[((figure["skin_exterior"] | lips) & near & ~sock)[quads].all(1)], return_inverse=True)
        skin, fine, _ = subdivide(points[used], own.reshape(-1, 4), 2)
        n = vertex_normals(skin, fine)
        n *= np.sign(((skin - points[sock & near].mean(0)) * n).sum(1).mean())
        away = _nearest(skin, points[rim])[1] > 0.0025                   # beside the opening of the lips there is no inside and outside
        self.skin, self.normals = skin[away], n[away]
        self.lining = np.flatnonzero(sock & ~lips)
        self.parts = np.flatnonzero(figure["teeth"] | figure["gums"] | figure["tongue"])
        self.near = near

    def out(self, points) -> tuple:
        """Meters outside the skin, below 0 inside, and the way out. -1 where no skin lies straight before a point."""
        k, far = _nearest(points, self.skin)
        off, n = points - self.skin[k], self.normals[k]
        out = (off * n).sum(1)
        beside = np.linalg.norm(off - out[:, None] * n, axis=1)
        return np.where((beside < 0.0012) & (far < 0.006), out, -1.0), n


def tuck_in(figure: Figure, points, margin: float = 0.0015) -> np.ndarray:
    """``points`` with the inside of the mouth ``margin`` behind the skin. A narrow chin or a short lower face leaves the gums no room, and they showed
    through it. What lies too far out goes back, and what is around it goes along, so that teeth and gums keep their form."""
    points = points.copy()
    mouth = _Mouth(figure, points)
    # Leave room for the lining between vertices where the cheek dents below a corner.
    for rows, least, wide in ((mouth.parts, margin, 0.006), (mouth.lining, min(margin, 0.0012), 0.003)):
        look = rows[mouth.near[rows]]
        for _ in range(12):
            out, way = mouth.out(points[look])
            lack = np.where(out > -0.9, out + least, 0.0)
            push = lack > 0.00005
            if not push.any():
                break
            d = ((points[rows][:, None] - points[look[push]][None]) ** 2).sum(2)
            share = np.exp(-d / (2 * wide ** 2))
            move = -way[push] * lack[push, None]
            points[rows] += share @ move / np.maximum(share.sum(1), 1e-9)[:, None] * share.max(1)[:, None]
    return points


# ---------------------------------------------------------------- one person's face
#: How far the upper and the lower lid turn with an eye that looks up or down. Upper lids move nearly as the eye does (Becker and Fuchs 1988).
LID_WITH_GAZE = 0.75, 0.40
SHUT_WITH_GAZE = 0.20                    # shut lids overlap by this much of the angle the eye is turned, on top of what shuts them at rest


class _Lids:
    """The lids of one eye as they rest: which skin follows which lid, and how far that lid has to go to close.
    ``v`` are the vertices that can move at all (an upright head), ``skin`` which of them are skin, ``rim`` the edge of the lids."""

    def __init__(self, v, skin, rim, quads, globe, shell):
        self.globe, self.R = globe, globe.radius
        self.axes = np.stack([globe.aside, globe.up, globe.forward], 1).astype(F)
        self.center = globe.center.astype(F)
        self.table = shell
        p = globe.local(v)
        self.near = np.flatnonzero(skin & (np.linalg.norm(p, axis=1) < 2.4 * self.R) & (p[:, 2] > 0.0))
        q = p[self.near]
        at = np.searchsorted(self.near, rim)
        ring = q[at]
        inner, outer = ring[:, 0].argmin(), ring[:, 0].argmax()
        self.slope = (ring[outer, 1] - ring[inner, 1]) / np.ptp(ring[:, 0])
        above = ring[:, 1] - ring[inner, 1] - (ring[:, 0] - ring[inner, 0]) * self.slope
        ends = np.isin(np.arange(len(at)), (inner, outer))
        self.upper, self.lower = (np.concatenate([[at[inner]], at[m & ~ends], [at[outer]]]) for m in (above > 0, above <= 0))
        self.upper, self.lower = (row[np.argsort(q[row, 0])] for row in (self.upper, self.lower))
        self.grid = np.unique(ring[:, 0])
        lift = self.lift(q)
        up, low = self.edge(q, lift, self.upper), self.edge(q, lift, self.lower)
        self.open = up - low                                             # angle between the lids along the eye, at rest
        x = q[:, 0]
        u, l = np.interp(x, self.grid, up), np.interp(x, self.grid, low)
        reach = np.minimum(x - self.grid[0], self.grid[-1] - x)
        share = step(reach, -0.005, -0.0005) * step(q[:, 2], 0.0, 0.3 * self.R)
        self.top = lift > 0.5 * (u + l)
        # beyond the inner corner the skin of the upper lid folds down over the pocket there
        inner_side = x - self.grid[0]
        self.pinch = (np.radians(7) * self.top * step(inner_side, -0.0075, -0.0020) * step(inner_side, 0.0110, 0.0015)
                      * step(lift, u + np.radians(75), u + np.radians(5))).astype(F)
        # full at the edge, nothing at the brow and the cheek: the skin between is drawn out like the real fold of the lid
        self.up = (np.where(self.top, step(lift, u + np.radians(48), u + np.radians(4)), 0.0) * share).astype(F)
        self.down = (np.where(~self.top, step(lift, l - np.radians(42), l - np.radians(4)), 0.0) * share).astype(F)
        # A small roll under the rising lower lid and two short folds at the outer corner.
        dx, dz = (q - ring[outer])[:, :2].T
        outside = step(dx, 0., .006) * step(dx, .019, .009)
        lines = sum(np.exp(-((dz + slope * dx) / .0016)**2) for slope in (.08, .48))
        roll = np.exp(-((q[:, 1] - np.interp(x, q[self.lower, 0], q[self.lower, 1]) + .005) / .0018)**2)
        self.fold = (MM * (.58 * roll * share + .65 * lines * outside)).astype(F)
        self.high = (np.linalg.norm(q, axis=1) - self.shell(q)).astype(F)
        self.touch = (step(self.high, 0.0045, 0.0015) * step(self.high, -0.0012, -0.0004)).astype(F)
        self.overlap, self.pulled = 0.0, 0.0
        self.clearance = self.extra = 0.0
        # a closing lid draws its fold out: the height each point would have if it lay evenly between its neighbors
        inside = np.full(len(v), -1)
        inside[self.near] = np.arange(len(self.near))
        quads = inside[quads]
        quads = quads[(quads >= 0).all(1)]
        a = np.concatenate([quads.ravel(), np.roll(quads, -1, 1).ravel()])
        b = np.concatenate([np.roll(quads, -1, 1).ravel(), quads.ravel()])
        count = np.maximum(np.bincount(a, minlength=len(q)), 1)
        free = step(lift, u + np.radians(4), u + np.radians(9)) * step(lift, u + np.radians(75), u + np.radians(50)) * share * self.top
        even = self.high.astype(float)
        for _ in range(60):
            even += free * (np.bincount(a, even[b], len(q)) / count - even)
        self.drawn = (0.85 * np.maximum(even - self.high, 0)).astype(F)

    @staticmethod
    def lift(p):
        return np.arctan2(p[:, 1], np.maximum(p[:, 2], 1e-5))

    def shell(self, p, look=None):
        """The radius of the clear shell in the direction of points. The table goes by the cosine, evenly from -1 to 1. ``look`` is where
        the eye looks, if not where it does at rest: the bulge of the cornea goes along."""
        r = np.sqrt(np.einsum("ij,ij->i", p, p))
        a = ((p[:, 2] if look is None else p @ look) / np.maximum(r, 1e-9) + 1) * (0.5 * (len(self.table) - 1))
        i = np.minimum(a.astype(np.int32), len(self.table) - 2)
        low = self.table[i]
        return low + (self.table[i + 1] - low) * (a - i)

    def edge(self, p, lift, row):
        return np.interp(self.grid, p[row, 0], lift[row])

    def clear_rim(self, shut, shape):
        """Carry a sunken edge and the skin beside it over the globe as the lids meet."""
        p = self.globe.local(shut[self.near])
        rim = p[self.upper]
        high = np.linalg.norm(rim, axis=1) - self.shell(rim)
        # Seen from above or below, the depth between the edges adds to the gap.
        # Allow half a millimeter for the rounding of the edges on the smooth skin.
        low = p[self.lower]
        low = low[np.argsort(low[:, 0])]
        gap = rim[:, 1] - np.interp(rim[:, 0], low[:, 0], low[:, 1])
        depth = rim[:, 2] - np.interp(rim[:, 0], low[:, 0], low[:, 2])
        slope = np.tan(np.radians(25))
        need = gap + slope * np.maximum(abs(depth), abs(high)) + .52 * MM
        # Near a corner a degree of turn moves the edge less. Spread the pull over its neighbors.
        travel = rim[:, 2] - slope * abs(rim[:, 1])
        angle = np.clip(need / np.maximum(travel, .35 * self.R), 0, np.radians(7))
        spread = np.exp(-((self.grid[:, None] - rim[:, 0]) / .005)**2)
        self.extra = ((spread * angle).max(1) * shape).astype(F)
        lift = np.clip(.48 * MM - high, 0, 1.55 * MM)
        distance = np.linalg.norm(p[:, None] - rim, axis=2)
        self.clearance = (lift * np.exp(-(distance / .005)**2)).max(1).astype(F)

    def move(self, v, blink, look=None):
        """Bring the lids of ``v`` (all moved by the directions already) to the opening they should have. ``look`` is where the eye looks
        (aside, up, forward), if not where it does at rest: the lids go up and down with it, the upper one most."""
        p = (v[self.near] - self.center) @ self.axes
        r = np.sqrt(np.einsum("ij,ij->i", p, p))
        lift = self.lift(p)
        keep = r - self.shell(p)
        now = self.edge(p, lift, self.upper) - self.edge(p, lift, self.lower)
        least = 0.24 * (1 - blink) * self.open                           # only a blink closes an eye
        want = np.maximum(now + blink * self.pulled, least) * (1 - blink) - blink * self.overlap
        if look is not None:                                             # the cornea under them lifts lids that just meet: they shut further
            want = want - blink * SHUT_WITH_GAZE * F(np.arccos(np.clip(look[2], -1, 1)))
        closing = F(step(blink, .55, 1.))
        more = np.interp(p[:, 0], self.grid, now - want + closing * self.extra).astype(F)
        a = more * (0.86 * self.up - 0.14 * self.down) + blink ** 2 * self.pinch                   # the upper lid does nearly all of the way
        if look is not None:
            a = a - F(np.arcsin(np.clip(look[1], -1, 1))) * np.maximum((LID_WITH_GAZE[0] * (1 - blink) + 0.6 * blink) * self.up,
                                                                       (LID_WITH_GAZE[1] * (1 - blink) + 0.6 * blink) * self.down)
        cos, sin = np.cos(a), np.sin(a)
        p[:, 1], p[:, 2] = p[:, 1] * cos - p[:, 2] * sin, p[:, 2] * cos + p[:, 1] * sin
        # skin that lies on the globe keeps its height over it and never comes nearer than at rest: it rides over the cornea
        wish = self.shell(p, look) + np.maximum(keep, self.high)
        p *= (1 + self.touch * (wish / r - 1) + (blink * self.drawn + closing * self.clearance) / r)[:, None]
        # As the edges meet the upper rim rides in front of the lower one.
        # Keep it out of the fit of the gap and off the half-open eye.
        if blink > .80 and np.ndim(self.clearance):
            shut = F(step(blink, .80, 1.))
            edge = step(self.high, .005, .001) * shut
            low = p[self.lower]
            above = p[:, 1] - np.interp(p[:, 0], low[:, 0], low[:, 1])
            upper = self.up * step(above, -.0028, -.0006)
            p[:, 2] += .0011 * upper * edge
            p[:, 1] -= (.0011 * upper + .0004 * self.down) * edge
        v[self.near] = p @ self.axes.T + self.center


def _gaze(left, up):
    """The turn of an eye by degrees to the person's left and up, for rows: new = old @ turn."""
    a, b = np.radians(left), np.radians(up)
    c, s, d, t = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[1.0, 0, 0], [0, d, t], [0, -t, d]]).T @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


#: what a full smile and a fully raised lip take off the height of the red, on top of what the body model does, and off its fullness in meters
THIN = {"upper": 0.20, "lower": 0.12, "raise": 0.18, "flat": 0.00065}


class Face:
    """One person's face, ready to be moved many times.

        face = Face(model, figure)                       # a figure at rest, after eyes.settle: a few seconds
        vertices = face({"smile": 0.6, "blink_left": 1})  # one to three milliseconds

    The directions of the controls are added up, then what must not pass through each other is set right: the lids slide
    on the globe to the opening asked for, the lips stop at each other and in front of the teeth."""

    def __init__(self, model, figure: Figure):
        self.turn = figure.turned()
        if "tooth_seed" in figure.marks:
            marks = figure.marks.copy()
            p = figure.vertices @ self.turn.T
            marks["smile"] = _bite(figure, p, marks.pop("tooth_seed"))
            figure = replace(figure, vertices=tuck_in(figure, p) @ self.turn, marks=marks)
        # Fit the blink and the bite without the resting folds. They flatten as the face opens.
        settled = figure
        for name in ("contact", "lower_rim"):
            if name in figure.marks:
                row, shift = figure.marks[name]
                if figure is settled:
                    figure = replace(figure, vertices=figure.vertices.copy())
                figure.vertices[row] -= shift
        self.model, self.figure = model, figure
        self.names, numbers = directions(model)
        brow = figure["forehead_region"]                                 # a body that leans takes the head along: back over the middle with it
        self.off = figure.rest[brow].mean(0) - (figure.vertices[brow] @ self.turn.T).mean(0)
        upright = replace(figure, vertices=self.upright(figure.vertices))
        at = places(model)
        moved = np.zeros(model.nv, bool)
        for _, rows, _ in model.ex_blocks:
            moved[rows] = True
        self.rows = np.flatnonzero(moved)
        # Fit the pull to the unrolled mouth. Carry the resting roll along
        # as a displacement, so it doesn't change how far the lips part.
        self.roll = None
        if "lip_roll" in figure.marks:
            row, roll = figure.marks["lip_roll"]
            row, roll = row[moved[row]], roll[moved[row]]
            upright.vertices[row] -= roll
            self.roll = row, roll @ self.turn
        here = lambda rows: np.searchsorted(self.rows, rows)
        self.rest = upright.vertices[self.rows].astype(F)
        change = np.zeros((len(self.names), len(self.rows), 3), F)
        for cols, rows, b in model.ex_blocks:
            change[:, here(rows)] += (numbers[:, cols].astype(F) @ b).reshape(len(self.names), -1, 3)
        self.change = change.reshape(len(self.names), -1)
        skin = np.zeros(model.nv, bool)
        skin[np.unique(model.quads[figure.faces("skin")])] = True
        self.skin = skin[self.rows]
        inside = np.zeros(model.nv, int)
        inside[self.rows] = np.arange(len(self.rows))
        quads = inside[model.quads[figure.faces("skin") & np.isin(model.quads, self.rows).all(1)]]
        self._mouth(upright, quads)
        self.lids, close = {}, {}
        for side, globe in eye_shapes.globes(upright).items():
            patch = _Patch(upright, globe)
            patch.ends = globe.local(upright.vertices[at["rim_" + side]])[:, 0].min(), globe.local(upright.vertices[at["rim_" + side]])[:, 0].max()
            lids = _Lids(self.rest, self.skin, here(at["rim_" + side]), quads, globe, patch.profile)
            v = self.rest + change[self.names.index("blink_" + side)]
            p = globe.local(v[lids.near])
            lift = lids.lift(p)
            lids.pulled = lids.open - (lids.edge(p, lift, lids.upper) - lids.edge(p, lift, lids.lower))     # what the direction alone closes
            top = np.zeros(len(self.rows))
            top[lids.near] = np.where(lids.top, 1.0, -1.0)
            self.lids[side], close[side] = lids, (patch, top)
        # the lids meet on the smooth surface, not at the vertices: find the overlap that just shuts each eye
        blink = np.array([1.0 if name.startswith("blink") else 0.0 for name in self.names])
        shape = {side: np.clip(8 * lids.open / lids.open.max(), 0, 1) for side, lids in self.lids.items()}
        # raised brows pull at the outer corner: it closes further
        ends = {side: np.radians(step(lids.grid[-1] - lids.grid, 0.0050, 0.0020) * step(lids.grid[-1] - lids.grid, 0.0, 0.0008) * 3) for side, lids in self.lids.items()}
        reach = {side: [-8.0, 12.0] for side in self.lids}
        for _ in range(8):
            for side, lids in self.lids.items():
                lids.overlap = np.radians(np.mean(reach[side])) * shape[side]
            v = self.upright(self.figure.vertices)
            v[self.rows] = self._moved(blink)
            for side, (patch, top) in close.items():
                reach[side][int(patch.gap(v, self.rows, top) <= 0)] = float(np.mean(reach[side]))
        self.closed_degrees = {side: r[1] for side, r in reach.items()}
        for side, lids in self.lids.items():
            lids.overlap = (np.radians(reach[side][1] + 1.8) * shape[side] + ends[side]).astype(F)
            # The outer hood can hold the edge off the globe in a downward gaze.
            # Give that part of the lid up to another 0.16 mm of overlap.
            if "lid_fold" in figure.marks:
                hood = figure.marks["lid_fold"][self.rows[lids.near], 2].max()
                if hood:
                    lids.overlap += np.radians(.65 * hood) * shape[side] * step(lids.grid, 0., .008)
        # A low lid can look shut from the front and leave a slit from below.
        # Check the rim itself between the corners before fitting the brow pull.
        shut = self._moved(blink)
        for side, lids in self.lids.items():
            p = lids.globe.local(shut[lids.near])
            up, low = (p[row][np.argsort(p[row, 0])] for row in (lids.upper, lids.lower))
            x = lids.grid
            inside = (x > x[0] + 2.5 * MM) & (x < x[-1] - 2.5 * MM)
            gap = np.interp(x, up[:, 0], up[:, 1]) - np.interp(x, low[:, 0], low[:, 1])
            extra = max(0., gap[inside].max(initial=0.) - .25 * MM)
            lids.overlap += (extra / lids.R * shape[side]).astype(F)
        # that is enough for most; where a corner still opens under raised brows, it closes by what is missing
        full = np.array([1.0 if name.startswith(("blink", "brow_inner_up", "brow_outer_up")) else 0.0 for name in self.names])
        wide = {side: step(lids.grid[-1] - lids.grid, 0.0075, 0.0045) * step(lids.grid[-1] - lids.grid, 0.0, 0.0008) for side, lids in self.lids.items()}
        for _ in range(6):
            v = self.upright(self.figure.vertices)
            v[self.rows] = self._moved(full)
            lack = {side: patch.gap(v, self.rows, top, corner=True) + 0.1 for side, (patch, top) in close.items()}
            for side, lids in self.lids.items():
                lids.overlap = (lids.overlap + 1.5 * max(lack[side], 0.0) * MM / lids.R * wide[side]).astype(F)
            if max(lack.values()) <= 0.03:
                break
        for side, lids in self.lids.items():
            # Keep a little overlap when seen from below. Where the outer corner
            # has to turn far, carry the thin skin there over the globe as well.
            lids.overlap = np.maximum(lids.overlap, np.radians(.6) * shape[side]).astype(F)
            lift = .7 * MM * step(np.degrees(lids.overlap.max()), 18, 25)
            if lift:
                x = lids.globe.local(self.rest[lids.near])[:, 0]
                corner = step(lids.grid[-1] - x, .006, .001)
                lids.drawn += lift * corner * step(lids.high, .004, .001) * step(lids.high, -.003, -.001)
        shut = self._moved(blink)
        for side, lids in self.lids.items():
            lids.clear_rim(shut, shape[side])
        self._keep_in()
        self.figure = settled
        if "lower_rim" in settled.marks:
            self.rest_side = model.template[settled.marks["lower_rim"][0], 0] > 0

    def upright(self, vertices):
        """``vertices`` of the posed body with the head as it is at rest: straight, and in the middle."""
        return vertices @ self.turn.T + self.off

    def _mouth(self, upright, quads):
        """What the lips must not pass through, as short lists into ``rows``."""
        v = upright.vertices[self.rows]
        g = lambda name: upright[name][self.rows]
        sock, upper, lower = g("mouth_sock"), g("upper_lip"), g("lower_lip")
        touching = lambda mask: np.isin(np.arange(len(v)), quads[mask[quads].any(1)])
        self.seam = []
        for lip in (upper, lower):                                       # the two rows of vertices behind the lips, right to left
            row = np.flatnonzero(sock & touching(lip))
            self.seam.append(row[np.argsort(v[row, 0])])
        self.x = np.linspace(*v[self.seam[0], 0][[0, -1]], 25)
        z = [np.interp(self.x, v[row, 0], v[row, 2]) for row in self.seam]
        self.gap = z[0] - z[1]
        middle = np.interp(v[:, 0], self.x, 0.5 * (z[0] + z[1]))
        half = np.where(upper, 1.0, np.where(lower, -1.0, np.clip((v[:, 2] - middle) / 0.002, -1, 1)))
        half[self.seam[0]], half[self.seam[1]] = 1.0, -1.0
        half *= step(np.abs(v[:, 0]), np.abs(self.x).max() + 0.005, np.abs(self.x).max())       # beside the mouth nothing pulls apart
        far = Nearest(v[np.concatenate(self.seam)])(v, 1, within=0.02)[0][:, 0]
        push = np.where(np.isfinite(far), step(np.minimum(far, 1.0), 0.016, 0.004), 0.0) * half * self.skin
        self.lips = np.flatnonzero(push)
        self.push = push[self.lips].astype(F)
        for k, name in enumerate(self.names):                            # lips that no control parts stay together
            if name not in OPEN_MOUTH:
                dz = self.change[k].reshape(-1, 3)[:, 2]
                parted = np.subtract(*(np.interp(self.x, v[row, 0], dz[row]) for row in self.seam))
                dz[self.lips] -= 0.5 * np.interp(v[self.lips, 0], self.x, parted) * self.push
        # the thin skin at the corners goes as one piece with whatever does not part the lips, or it folds over
        for tip in self.seam[0][[0, -1]]:
            near = np.exp(-((v - v[tip]) ** 2).sum(1) / (2 * 0.008 ** 2))[:, None]
            near = np.where(near > 0.02, near, 0.0)
            for k, name in enumerate(self.names):
                change = self.change[k].reshape(-1, 3)
                if name not in OPEN_MOUTH and np.abs(change[tip]).max() > 0.00005:
                    fall = [1, 1, 0.5] if name == "jaw_slack" else 1.0       # only half as far down as the lips: waiting, not sad
                    change += (near * (change[tip] * fall - change)).astype(change.dtype)
        self._thin(v, upper, lower, middle)
        self._corners(v, g("skin_exterior") & ~sock & ~upper & ~lower)
        self.tongue = np.flatnonzero(g("tongue"))
        self.lining = np.flatnonzero(sock & ~upper & ~lower)
        self.arches = []
        teeth, below = upright["teeth"], upright["lower_teeth_and_gums"]
        # Carry the gum with the back crowns. Their biting edges climb
        # away from the lip opening sooner than those of the front teeth.
        self.edge = self.rows[np.flatnonzero(upper | lower | (sock & touching(upper | lower)))]
        if self.roll is not None:
            self.edge_roll = self.upright(self.figure.vertices[self.edge]) - upright.vertices[self.edge]
        self.enamel = np.flatnonzero(teeth & (upright.vertices[:, 1] < upright.vertices[teeth, 1].min() + .023))
        self.molars = np.flatnonzero((teeth | upright["gums"]) & ~below)
        x, y, z = (upright.vertices[self.molars] - v[self.seam[0]].mean(0)).T
        side = step(abs(x), .009, .020) * step(y, 0., .015) * step(y, .045, .028)
        self.crowns = (side[:, None] * np.column_stack([.001 * np.sign(x), -.0005 * side, -.0005 * side])) @ self.turn
        for lip, arch, sign in ((upper, teeth & ~below, 1), (lower, teeth & below, -1)):     # the front of the teeth as a curve, and what lies before it
            t = upright.vertices[arch & (np.abs(upright.vertices[:, 0]) < 0.026)]
            slot = np.round(t[:, 0] / 0.003).astype(int)
            front = np.array([t[slot == s][t[slot == s, 1].argmin()] for s in np.unique(slot)])
            curve = np.polyfit(front[:, 0], front[:, 1], 4)
            jaw = np.flatnonzero(arch[self.rows])                        # the lower teeth go with the jaw, the upper ones stay
            free = np.polyval(curve, v[:, 0]) - v[:, 1]
            row = np.flatnonzero((lip | (sock & (far < 0.009) & (np.sign(v[:, 2] - middle) == sign))) & (free > 0) & (np.abs(v[:, 0]) < 0.024))
            self.arches.append((curve, jaw[::8], row, np.minimum(free[row], 0.0006)))

    def _corners(self, v, skin):
        """Blend the hollow left where the mouth pulls back faster than the cheek."""
        self.corners = []
        for k, *_ in self.draw:
            sign = 1 if self.names[k] == "smile_left" else -1
            half = v + .5 * self.change[k].reshape(-1, 3)
            corner = half[self.seam[0][-1 if sign > 0 else 0]]
            x, y, z = ((half - corner) / MM).T
            x = sign * x
            blend = step(x, -4, 5) * step(x, 20, 8) * step(z, 9, 0) * step(z, -18, -7)
            row = np.flatnonzero(skin & (blend > 0) & (y < 12))
            patch = half[skin & (x > -15) & (x < 32) & (abs(z) < 26) & (y < 20)]
            # Fit a plane at each point of the half smile, once per face.
            d = (patch - half[row, None]) / MM
            w = np.exp(-(d * d).sum(2) / 81)
            plane = np.stack([np.ones_like(w), d[:, :, 0], d[:, :, 2]], 1)
            fit = np.linalg.solve((plane * w[:, None]) @ plane.transpose(0, 2, 1),
                                  plane @ (w * d[:, :, 1])[:, :, None])
            self.corners.append((k, row, (.8 * MM * blend[row] * fit[:, 0, 0]).astype(F)))

    def _thin(self, v, upper, lower, middle):
        """Stretch the red toward the seam. When the upper lip lifts, roll its free edge up too."""
        x, z = v[:, 0], v[:, 2] - middle
        width = np.abs(x[upper | lower]).max()
        across = step(np.abs(x) / width, 1.12, 0.68) * self.skin
        slot = np.linspace(-width, width, 27)
        smile, lift = np.zeros_like(v), np.zeros_like(v)
        top = np.where(upper, 1.0, np.where(lower, 0.0, step(z, -0.0015, 0.0005)))
        top[self.seam[0]], top[self.seam[1]] = 1.0, 0.0
        self.borders = []
        age = self.figure.marks.get("smile", (0.,))[-1]
        keep = 1 - .27 * step(age, step(60, 30, 68), 1.)  # age is the share used by _bite
        for lip, sign in ((upper, 1), (lower, -1)):
            up = sign * z
            edge = [up[lip & (np.abs(x - at) < width / 12)].max(initial=0.0) for at in slot]
            height = np.interp(x, slot, np.convolve(np.pad(edge, 1, "edge"), [0.25, 0.5, 0.25], "valid"))
            # Carry the skin just outside the lip along, so the border stays smooth.
            soft = across * step(up - height, 0.012, 0.0)
            # Measure a strip through the middle. Move the border and the
            # skin beyond it, leaving the free edge over the teeth in place.
            mid = abs(x - x[lip].mean())
            strip = np.flatnonzero(lip & (mid < mid[lip].min() + .00165))
            full = np.ptp(v[strip, 2])
            # Allow for rounding and the fade into skin after subdivision.
            limit = max(.53 * full, (.00485 if sign > 0 else .0061) * keep)
            band = soft * step(abs(x) / width, .91, .32) * (top if sign > 0 else 1 - top)
            stretch = band * step(up, 0., np.maximum(height, MM))
            roundness = step(full, .0095 if sign > 0 else .011, .006 if sign > 0 else .008)
            roll = band * np.exp(-.5 * ((up - .51 * height) / .0032)**2)
            row = np.flatnonzero(band)
            self.borders.append((strip, limit, row, sign * stretch[row], roundness * roll[row]))
            smile[:, 2] -= sign * THIN["upper" if sign > 0 else "lower"] * np.clip(up, 0, height) * soft
            if sign > 0:
                border = step(z, 0., np.maximum(height, MM)) * soft * top
                lift[:, 2] = THIN["raise"] * np.clip(height - z, 0, height) * soft * top
                lift[:, 1] = 0.5 * THIN["flat"] * step(z, 0.013, 0.003) * soft * top
        # The red folds over itself at the seam. Roll the free edges apart
        # a little and draw the lower one back under the upper one.
        roll = step(np.abs(x) / width, .72, .38)
        smile[:, 2] += roll * (.0004 * upper - .0008 * lower) * step(abs(z), .008, .001) * across
        flat = THIN["flat"] + .001 * step(z, .002, -.003)
        flat += .00225 * roll * lower * step(z, -.008, 0.)
        smile[:, 1] = flat * step(np.abs(z), 0.014, 0.004) * across
        # On a thin mouth the smile and the lift together can roll almost
        # all the red out of sight. Measure the middle from the front.
        red = upper & (np.abs(x) < .004)
        red &= v[:, 1] < v[red, 1].min() + .009
        self.red = np.flatnonzero(red)
        self.red_height = np.ptp(v[red, 2])
        distance = np.minimum.reduce([np.linalg.norm(v - v[i], axis=1) for i in self.seam[0][[0, -1]]])
        corners = .0028 * np.exp(-.5 * (distance / .011)**2) * self.skin
        row = np.flatnonzero((corners > .000001) | (border > 0))
        self.laugh = row, corners[row].astype(F), border[row].astype(F)
        self._smile(v, x, z, width, top, distance)
        left = step(x, -0.006, 0.006)[:, None]
        self.thin = []
        for name, move in (("smile_left", smile * left), ("smile_right", smile * (1 - left)), ("upper_lip_up", lift)):
            row = np.flatnonzero(move.any(1))
            self.thin.append((self.names.index(name), row, move[row].astype(F)))

    def _smile(self, v, x, z, width, top, distance):
        """A taut upper lip, a lower lip drawn down over the teeth, and the cheek above each corner."""
        drop, rise, lower, wide, age = self.figure.marks.get("smile", (0., .00065, 0., 0., 0.))
        a = abs(x) / width
        skin = self.skin * step(v[:, 1] - v[self.seam[0]].mean(0)[1], .026, .009)
        outer = np.exp(-.5 * (distance / .010)**2) * skin
        upper = step(a, .91, .16) * step(z, .019, .005) * top
        bottom = step(a, 1., .21) * step(z, -.029, -.004) * (1 - top)
        # With age the lower lip falls away sooner when the jaw drops.
        row = np.flatnonzero(bottom * skin)
        self.slack = row, (.0018 * age * bottom[row] * skin[row]).astype(F)
        lip = np.zeros_like(v)
        lip[:, 2] = (rise * upper - (.0022 + .72 * drop) * bottom) * skin
        lip[:, 2] += (.0026 - .001 * wide) * outer
        lip[:, 0] = .002 * (1 + .6 * wide) * outer * np.sign(x)
        deep = (.003 + .0015 * lower) * bottom * skin
        # The cheek rises in front of the bone. The fold begins just behind the wing of the nose.
        cheek = np.zeros_like(v)
        dx = abs(x) - width
        mound = np.exp(-.5 * (((dx - .013) / .014)**2 + ((z - .036) / .013)**2))
        pad = mound * skin * step(z, .012, .025) * step(z, .060, .045)
        row = np.flatnonzero(pad > .01)
        self.pad = row, pad[row]
        # Keep the broad hollow for fitting the lining behind closed
        # lips. In a smile the roll follows the skin fold instead.
        fold = dx - .007 + .016 * step(z, -.004, .034)
        crease = np.exp(-.5 * ((fold / .003)**2 + ((z - .016) / .013)**2))
        cheek[:, 1] = (.0019 * crease - .0035 * mound) * skin
        cheek[:, 2] = .002 * mound * skin
        tip = step(abs(x), .014, .004) * step(abs(z - .032), .014, .005)
        cheek[:, 2] -= .0014 * tip * skin
        chin = step(abs(x), .029, .006) * step(z, -.017, -.032) * step(z, -.057, -.042)
        lip[:, 1] += .0018 * chin * skin
        self.draw = []
        roll = self._crease_setup()[self.rows] * (1 - .78 * age)
        roll[:, 1] -= .0019 * crease * skin
        for side, sign in (("left", 1), ("right", -1)):
            share = step(sign * x, -.009, .009)
            row = np.flatnonzero(share * skin * ((abs(lip).sum(1) + deep + abs(cheek).sum(1)) > .00001))
            weight = share[row, None]
            self.draw.append((self.names.index("smile_" + side), row, weight * lip[row], weight[:, 0] * deep[row],
                              weight * cheek[row], weight * (cheek[row] + roll[row])))

    def _keep_in(self):
        """An open jaw takes gums and teeth further than the skin of a narrow chin, a smile draws the cheeks over them: what would come through then goes
        less far. Measured on the whole movement; with half of it goes half of the correction."""
        for control in ({"jaw_open": 1.0}, {"smile": 1.0}):
            w = settle_values(control)
            v = self.upright(self.figure.vertices)
            v[self.rows] = self._moved(w, fitting=True)
            back = (tuck_in(self.figure, v, 0.0008) - v)[self.rows]
            if np.abs(back).max() > 0:
                for k in np.flatnonzero(w):                              # left and right each have their own half of the face
                    side = {"smile_left": 1, "smile_right": -1}.get(self.names[k])
                    share = 1.0 if side is None else step(self.rest[:, 0] * side, -0.004, 0.004)[:, None]
                    self.change[k] += (back * share).astype(F).ravel()

    # ---- moving
    def _moved(self, w, turn=None, fitting=False):
        opening = w[self.names.index("jaw_open")]
        weights = np.array(w, F)
        # The tongue can come forward only as the teeth part.
        weights[self.names.index("tongue_out")] *= step(opening, .12, .87)
        cheek = w[self.names.index("cheek_raise")]
        gentle = step(cheek, .65, .35) * step(cheek, 0., .35) if self.roll is not None else 0.
        v = self.rest + (weights @ self.change).reshape(-1, 3)
        if gentle:
            # Gather skin under the eye before the whole cheek rises.
            row, pad = self.pad
            v[row, 2] += MM * gentle * (.68 - 3.45 * cheek) * pad
            v[row, 1] -= MM * gentle * .32 * pad
        for k, row, move in self.thin:
            if w[k] > 0.06:                                             # a twitch of one corner takes up slack only
                v[row] += move * (w[k] * step(w[k], 0.06, 0.40))
        raised = w[self.names.index("upper_lip_up")]
        smile = min(w[self.names.index("smile_left")], w[self.names.index("smile_right")])
        if raised:
            row, corners, border = self.laugh
            # Lift the corners with the cheeks. Carry the border up only
            # as far as needed, leaving the edge over the teeth alone.
            short = max(0., .64 * self.red_height - np.ptp(v[self.red, 2]))
            v[row, 2] += (corners + short * border) * step(smile, .45, .95) * step(raised, 0., .60)
        if opening and raised < .35:
            row, slack = self.slack
            v[row, 2] -= slack * step(opening, 0., .22) * step(raised, .35, .10)
        for k, row, lip, deep, hollow, mound in self.draw:
            pull = step(w[k], .22, .85)
            if pull:
                part = pull * step(raised, 0., .39)
                v[row] += part * lip + pull * (.5 + .5 * cheek) * (hollow if fitting else mound)
                v[row, 2] -= part * step(raised, .35, .65) * deep
        if not fitting:
            for k, row, blend in self.corners:
                v[row, 1] += step(w[k], .18, .39) * blend
        if not fitting and smile > .18:
            part = step(max(raised, opening), 0., .25)
            edge = np.inf
            for lower, (strip, limit, row, stretch, roll) in enumerate(self.borders):
                # The top of the lower lip can be hidden by the upper.
                high = min(v[strip, 2].max(), edge)
                edge = v[strip, 2].min()
                if not lower:
                    # At a closed half smile keep the bow above the free edge.
                    keep = step(smile, .18, .42) * step(smile, .64, .42) * (1 - part)
                    limit = max(limit, .92 * np.ptp(self.rest[strip, 2]) * keep)
                    v[row, 1] -= .0008 * keep * stretch
                else:
                    limit *= .77 + .23 * part
                short = max(0., limit - (high - edge))
                v[row, 2] += short * step(smile, .18, .42) * stretch
                v[row, 1] -= .00225 * part * step(smile, .18, .82) * roll
        lift = step(cheek, .4, 1.) * step(w[self.names.index("squint")], .15, .57)
        if lift and smile > .45:
            row, fan = self.fan
            v[row] += lift * step(smile, .45, .90) * fan
        for side, lids in self.lids.items():
            look = None if turn is None else ((lids.globe.forward @ turn) @ lids.axes).astype(F)
            blink = float(w[self.names.index("blink_" + side)])
            gather = lift + .40 * gentle
            if gather:
                v[lids.near, 2] += .00125 * gather * (1 - blink) * lids.down
                v[lids.near, 1] += gather * (1 - blink) * lids.fold
            lids.move(v, blink, look)
        z = [np.interp(self.x, v[row, 0], v[row, 2]) for row in self.seam]
        lack = self.gap - 0.0004 - 0.0008 * w[self.names.index("lip_press")] - (z[0] - z[1])
        if lack.max() > 0:                                               # the lips part by what they lack, each half of it
            v[self.lips, 2] += 0.5 * np.interp(v[self.lips, 0], self.x, np.maximum(lack, 0)) * self.push
        # Stretching the cheek takes up the pocket behind the molars.
        # Run the lining back from the lips, then round it in behind the
        # exposed teeth. Keep the lower edge inside the lip as it rolls.
        stretch = max(opening, .14 * (w[self.names.index("smile_left")] + w[self.names.index("smile_right")]))
        if stretch > .06:
            row = self.lining
            x, y, z = (v[row] - self.rest[self.seam[0]].mean(0)).T
            draw = step(stretch, .06, .18)
            back = .035 - .006 * step(abs(x), .006, .032)
            deep = np.maximum(y - .018, 0)
            reach = back - .018
            v[row, 1] -= draw * (deep - reach * np.tanh(deep / reach))
            v[row, 0] -= draw * x * step(y, .026, .060) * .26
        for curve, jaw, row, free in self.arches:
            aside, back = (v[jaw, :2] - self.rest[jaw, :2]).mean(0) if len(jaw) else (0.0, 0.0)
            if len(jaw) and opening > .6:
                free = free * (1 - .95 * step(opening, .6, 1.) * np.isin(row, self.lining))
            v[row, 1] = np.minimum(v[row, 1], np.polyval(curve, v[row, 0] - aside) + back - free)
        tongue = weights[self.names.index("tongue_out")]
        if opening:
            v[self.tongue, 2] -= .005 * opening * (1 - tongue)
        if tongue:
            # Only the tip above the lower incisors can clear the arch.
            row = self.tongue
            high = v[jaw, 2].max()
            reach = step(v[row, 2] - high, -.001, .004) * step(abs(v[row, 0] - aside), .015, .005)
            front = np.polyval(curve, np.clip(v[row, 0] - aside, -.022, .022)) + back
            front += .006 * step(abs(v[row, 0] - aside), .009, .017)
            v[row, 1] += step(tongue, 0., .22) * np.maximum(front + .002 - .010 * reach - v[row, 1], 0.)
        return v

    def __call__(self, values=None, strength: float = 1.0, gaze=None) -> np.ndarray:
        """Vertices of the figure with this face. ``values`` is a dict of controls, the name of one of ``EXPRESSIONS``, or an
        array from ``settle_values``; ``strength`` makes all of it weaker. ``gaze`` turns both eyes away from where they look at rest: degrees
        to the person's left and up."""
        w = values if isinstance(values, np.ndarray) else settle_values(values, strength)
        # The caller may already have expanded the named expression for the folds.
        if "ease" in self.figure.marks and np.array_equal(w, settle_values("relaxed", strength)):
            w = w.copy()
            w[self.names.index("smile_left")] *= self.figure.marks["ease"]
            w[self.names.index("smile_right")] *= self.figure.marks["ease"]
        out = np.array(self.figure.vertices)
        turn = None if gaze is None or not np.any(gaze) else _gaze(*gaze)
        if not np.any(w) and turn is None:
            return out
        out[self.rows] = (self._moved(w, turn) - self.off) @ self.turn
        if self.roll is not None:
            row, roll = self.roll
            out[row] += roll
        jaw = w[self.names.index("jaw_open")]
        if "crowns" in self.figure.marks:
            # Leave the fitted bite untouched behind closed lips.
            part = max(jaw, w[self.names.index("upper_lip_up")], w[self.names.index("lower_lip_down")])
            if part:
                out[self.figure["teeth"]] += step(part, 0., .06) * self.figure.marks["crowns"]
        if jaw > .05:
            out[self.molars] += step(jaw, .05, .25) * self.crowns
        # Close to a crown the fitted arc can miss by a millimeter, especially
        # when the jaw swings sideways. Roll the lip over the actual biting edge.
        if "smile" in self.figure.marks:
            draw = max(jaw, abs(w[self.names.index("jaw_side")]), w[self.names.index("upper_lip_up")],
                       w[self.names.index("lower_lip_down")], w[self.names.index("smile_left")], w[self.names.index("smile_right")])
            if draw > .05:
                lip = self.upright(out[self.edge]).astype(F)
                teeth = self.upright(out[self.enamel]).astype(F)
                def clearance(points):
                    dx = points[:, None, 0] - teeth[:, 0]
                    dz = points[:, None, 2] - teeth[:, 2]
                    front = (teeth[:, 1] + (dx * dx + dz * dz) / .004).min(1)
                    return np.maximum(points[:, 1] - front + .0014, 0.)

                over = clearance(lip)
                if self.roll is not None:
                    over = np.maximum(over, clearance(lip - self.edge_roll))
                out[self.edge] -= step(draw, .05, .34) * over[:, None] * self.turn[1]
        if turn is not None:
            for lids in self.lids.values():
                eye = lids.globe.mask
                out[eye] = ((self.upright(self.figure.vertices[eye]) - lids.globe.center) @ turn + lids.globe.center - self.off) @ self.turn
        if "contact" in self.figure.marks:
            row, shift = self.figure.marks["contact"]
            part = max(w[self.names.index(k)] for k in OPEN_MOUTH + ("smile_left", "smile_right"))
            out[row] += (.3 + .7 * step(part, .72, .42)) * shift
        if "lower_rim" in self.figure.marks:
            row, shift = self.figure.marks["lower_rim"]
            blink = np.where(self.rest_side, w[self.names.index("blink_left")], w[self.names.index("blink_right")])
            share = step(w[self.names.index("cheek_raise")], .65, .35) * step(blink, 1., .5)
            out[row] += share[:, None] * shift
        return out

    def figure_with(self, values=None, strength: float = 1.0) -> Figure:
        """The figure with this face on. ``rest`` stays the person at rest, which skin and hair hold on to."""
        return replace(self.figure, vertices=self(values, strength))

    def hold(self, parts=None, strands=()) -> "Held":
        """Tie the parts of the eyes and the hair, made for the figure at rest, to the skin they sit on."""
        return Held(self, parts, strands)

    def crease_places(self) -> dict:
        """Where wrinkles form, for the skin at rest: name -> (share, coordinate). ``share`` is 1 in the middle of the area and
        0 outside; ``coordinate`` counts meters across the lines, so a line runs wherever it has one value."""
        return {name: (share, across) for name, (share, across, *_) in self._creases.items()}

    def creases(self, vertices) -> dict:
        """How far the skin is pushed together across the lines of each area, per vertex of the body: 0.1 is a tenth shorter
        than at rest. Stretched skin counts as 0."""
        out = {}
        for name, (share, _, a, b, at, weight, used, (one, two), count) in self._creases.items():
            e = (vertices[b] - vertices[a]) * weight[:, None]
            j = np.stack([np.bincount(at, e[:, k], len(used)) for k in range(3)], 1)
            short = 1 - np.sqrt((j * j).sum(1))
            for _ in range(2):                                           # one vertex alone is no wrinkle
                short = 0.5 * short + 0.5 * np.bincount(one, short[two], len(used)) / count
            if name == "nasolabial":
                ends = self.rows[self.seam[0][[0, -1]]]
                width = lambda v: np.linalg.norm(v[ends[1]] - v[ends[0]])
                wide = width(vertices) - width(self.figure.vertices)
                slack = 1 - step(wide, .001, .004) * (1 - self.fold_tail[used])
                short *= slack + step(wide, .0035, .0055) * (self.fold_pull[used] - slack)
            full = np.zeros(len(vertices), F)
            full[used] = np.maximum(short, 0) * share[used]
            out[name] = full
        return out

    def _crease_setup(self):
        """Lay out the lines at rest and return the roll of the cheek in a smile."""
        v, at, fig = self.upright(self.figure.vertices), places(self.model), self.figure
        quads = fig.quads[fig.faces("skin")]
        n = vertex_normals(v, quads)
        edges = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
        edges = np.unique(np.concatenate([edges, edges[:, ::-1]]), axis=0)
        bare = np.zeros(len(v), bool)
        bare[np.unique(quads)] = True
        bare &= ~fig["eye_sockets"] & ~fig["mouth_sock"] & (v[:, 1] < v[fig["ears"], 1].mean())
        x, y, z = v.T
        mean = lambda name: v[at[name]].mean(0)
        up, out_x, side = np.tile([0.0, 0, 1], (len(v), 1)), np.tile([1.0, 0, 0], (len(v), 1)), np.sign(x)
        areas = {}
        brow = 0.5 * (mean("brow_middle_left") + mean("brow_middle_right"))
        half = 0.5 * (mean("brow_outer_left") - mean("brow_outer_right"))[0]
        top = np.percentile(z[fig["forehead_region"]], 90)
        areas["forehead"] = step(z, brow[2] + 0.004, brow[2] + 0.014) * step(z, top + 0.008, top - 0.012) * step(np.abs(x), half * 1.05, half * 0.7), z - brow[2], up
        inner = 0.5 * (mean("brow_inner_left") + mean("brow_inner_right"))
        areas["glabella"] = step(np.abs(x), 0.017, 0.009) * step(np.abs(z - inner[2] - 0.001), 0.019, 0.009), x, out_x
        flank = 0.5 * (mean("nose_flank_left") + mean("nose_flank_right"))
        root = 0.5 * (flank[2] + inner[2]) + 0.003
        slant = unit(np.column_stack([-0.6 * side, np.zeros(len(v)), np.ones(len(v))]))
        areas["nose"] = step(np.abs(x), 0.019, 0.012) * step(np.abs(z - root), 0.014, 0.007), z - root - 0.6 * np.abs(x), slant
        crow, lines, turn = np.zeros(len(v)), np.zeros(len(v)), np.zeros_like(v)
        fold, away, out = np.zeros(len(v)), np.zeros(len(v)), np.zeros_like(v)
        self.fold_tail = np.ones(len(v))
        self.fold_pull = np.zeros(len(v))
        roll = np.zeros_like(v)
        fan = np.zeros(len(v))
        for name, s in (("left", 1.0), ("right", -1.0)):
            rim = v[at["rim_" + name]]
            corner = rim[(rim[:, 0] * s).argmax()]
            d = v - corner
            r = np.linalg.norm(d, axis=1)
            angle = np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]) * np.sign(d[:, 0] * s + 1e-9))
            here = (x * s > 0) * step(r, 0.003, 0.010) * step(r, 0.034, 0.020) * step(np.abs(angle + 0.05), 0.95, 0.60)
            # Two short lines where the rising cheek meets the temple.
            rays = step(abs(angle + .42), .22, 0.) + step(abs(angle - .08), .21, 0.)
            fan += here * step(r, .020, .012) * rays
            crow, lines = np.maximum(crow, here), np.where(x * s > 0, angle * 0.016, lines)
            turn[here > 0] = np.cross(d, n)[here > 0] * -s
            wing, mouth = mean("nostril_" + name), mean("corner_" + name)
            line = np.array([wing + [0.003 * s, 0, 0.006], wing + [0.008 * s, 0, -0.004], mouth + [0.011 * s, 0, 0.007], mouth + [0.013 * s, 0, -0.008]])
            t = np.linspace(0, 1, 40)[:, None]
            curve = np.hstack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3]) @ line
            gap = v[:, None, [0, 2]] - curve[None][..., [0, 2]]
            i = np.linalg.norm(gap, axis=2).argmin(1)
            along = unit(np.gradient(curve[:, [0, 2]], axis=0))[i]
            normal = np.column_stack([-along[:, 1], along[:, 0]])        # to the cheek
            normal *= np.sign(normal[:, :1] * s)
            far = (gap[np.arange(len(v)), i] * normal).sum(1)
            beyond = np.abs((gap[np.arange(len(v)), i] * along).sum(1))
            here = (x * s > 0) * step(np.abs(far), 0.011, 0.005) * step(beyond, 0.008, 0.001)
            # Use the length along the curve so the fold fades before
            # the rounded end of the patch can turn it into a hook.
            tail = step(t[i, 0], .92, .46) * step(t[i, 0], 0., .18)
            self.fold_tail[x * s > 0] = step(i[x * s > 0], .81 * len(t), .38 * len(t))
            self.fold_pull += (x * s > 0) * tail * (.08 + .53 * step(abs(far), .005, .0005))
            # Gather skin across the line. The roll rises on the cheek
            # side only, so the slope down to the mouth stays soft.
            row = np.flatnonzero(bare & (s * x > 0) & (tail > 0) & (abs(far) < .018))
            d = far[row] / MM
            across = np.column_stack((normal[row, 0], np.zeros(len(row)), normal[row, 1]))
            tangent = across - (across * n[row]).sum(1, keepdims=True) * n[row]
            pinch = -.43 * d * np.exp(-.5 * (d / 4.)**2)
            rise = 1.32 * step(d, -.5, 4.) * step(d, 18., 7.)
            roll[row] = (pinch[:, None] * tangent + rise[:, None] * n[row]) * (MM * tail[row, None])
            fold, away = np.maximum(fold, here), np.where(x * s > 0, far, away)
            out[here > 0] = np.column_stack([normal[:, 0], np.zeros(len(v)), normal[:, 1]])[here > 0]
        areas["crows_feet"], areas["nasolabial"] = (crow, lines, turn), (fold, away, out)
        lip = v[fig["upper_lip"] | fig["lower_lip"]]
        c, w = lip.mean(0), np.ptp(lip[:, 0]) / 2
        far = np.hypot((x - c[0]) / (w + 0.008), (z - c[2]) / (np.ptp(lip[:, 2]) / 2 + 0.010))
        areas["lips"] = step(far, 1.15, 0.85) * step(np.abs(x - c[0]), w, 0.8 * w), x - c[0], out_x
        self._creases = {}
        for name, (share, across, d) in areas.items():
            share = np.where(bare, share, 0.0)
            used = np.flatnonzero(share > 0)
            where = np.full(len(v), -1)
            where[used] = np.arange(len(used))
            pick = edges[where[edges[:, 0]] >= 0]
            a, b = pick.T
            near = where[a]
            # the best linear map of the edges around each vertex, asked in one direction of the skin
            first = unit(d[used] - (d[used] * n[used]).sum(1, keepdims=True) * n[used])
            second = np.cross(n[used], first)
            e = v[b] - v[a]
            p, q = (e * first[near]).sum(1), (e * second[near]).sum(1)
            pp, qq, pq = (np.bincount(near, k, len(used)) for k in (p * p, q * q, p * q))
            weight = (p * qq[near] - q * pq[near]) / (pp * qq - pq * pq)[near]
            both = where[b] >= 0
            one, two = near[both], where[b][both]
            self._creases[name] = (share, across, a, b, near, weight, used, (one, two), np.maximum(np.bincount(one, minlength=len(used)), 1))
        row = np.flatnonzero((fan * bare)[self.rows])
        self.fan = row, (-.00029 * fan[self.rows[row], None] * n[self.rows[row]]).astype(F)
        return roll


# ---------------------------------------------------------------- what sits on the skin
class _Tie:
    """Points tied to the four nearest points of the skin at rest."""

    def __init__(self, held, points):
        points = np.asarray(points, float)
        self.base = points
        near, away = np.zeros((len(points), 4), int), np.full((len(points), 4), np.inf)
        far = np.ones(len(points), bool)
        for k, (globe, start) in enumerate(zip(held.globes, held.starts)):          # the fine skin around an eye first
            mine = np.flatnonzero(far & (np.linalg.norm(points - globe.center, axis=1) < 0.040))
            if len(mine):
                away[mine], near[mine] = Nearest(held.points[start:held.starts[k + 1]])(points[mine], 4)
                near[mine] += start
                far[mine] = False
        if far.any():
            away[far], near[far] = Nearest(held.points[held.starts[-1]:])(points[far], 4)
            near[far] += held.starts[-1]
        w = 1 / (away + 0.0002) ** 2
        self.near, self.weight = near, w / w.sum(1, keepdims=True)
        self.offset = points[:, None] - held.points[near]

    def __call__(self, moved, turns):
        """The new places and the turns there (row vectors: new = old @ turn)."""
        turn = np.einsum("nk,nkij->nij", self.weight, turns[self.near])
        place = np.einsum("nk,nkm->nm", self.weight, np.einsum("nkj,nkjm->nkm", self.offset, turns[self.near]) + moved[self.near])
        first = unit(turn[:, 0])                                         # the mean of some turns is one again
        second = unit(turn[:, 1] - (turn[:, 1] * first).sum(1, keepdims=True) * first)
        return place, np.stack([first, second, np.cross(first, second)], 1)


class Held:
    """What sits on the skin at rest and goes with it: made by ``Face.hold``, called with the vertices of a face."""

    def __init__(self, face: Face, parts, strands):
        self.face, self.parts, self.strands = face, parts, list(strands)
        figure = face.figure
        self.globes = list(eye_shapes.globes(figure).values())
        self.patches = [_Patch(figure, globe, reach=0.046) for globe in self.globes]
        self.used, inside = np.unique(figure.quads[figure.faces("skin") & figure["head"][figure.quads].any(1)], return_inverse=True)
        self.inside = inside.reshape(-1, 4)
        self.ahead = {}
        fields = self._skin(figure.vertices)
        self.starts = np.cumsum([0] + [len(p) for p, _ in fields[:-1]])
        self.points, self.frames = (np.concatenate(x) for x in zip(*fields))
        self.ties = {}
        if parts:
            film = next(sheet.vertices for sheet in parts.sheets if sheet.material == "lip_film")
            corners = [np.linalg.norm(film - figure.vertices[places(face.model)["corner_" + side]].mean(0), axis=1) for side in ("left", "right")]
            self.dry = 0.004 * step(np.minimum(*corners), 0.009, 0.004)  # wet only between the corners of the mouth
            for sheet in parts.sheets:
                if sheet.material != "lip_film":
                    self.ties[sheet.name] = _Tie(self, sheet.vertices), self._heights(sheet.vertices)
            for k, lid in enumerate(parts.lids):
                self.ties[k] = _Tie(self, lid.root), self._heights(lid.root)
        moves = np.zeros(len(face.figure.vertices), bool)
        moves[face.rows] = (np.abs(face.change).reshape(len(face.names), -1, 3).max((0, 2)) > 0.0001) & face.skin
        box = figure.vertices[moves]
        self.box = box.min(0) - 0.004, box.max(0) + 0.004                 # most of the scalp never moves
        self.roots = [self._root(s) for s in self.strands]

    def _shut(self, vertices, side):
        """0 for an eye as open as at rest, 1 for a closed one."""
        lids = self.face.lids[side]
        p = lids.globe.local(self.face.upright(vertices)[self.face.rows][lids.near])
        lift = lids.lift(p)
        return float(step(1 - (lids.edge(p, lift, lids.upper) - lids.edge(p, lift, lids.lower)).max() / lids.open.max(), 0.15, 0.9))

    def lid_fold(self, vertices):
        """The mark ``lid_fold`` of the figure for the vertices of a face: a lid that closes draws its fold out flat."""
        mark = np.array(self.face.figure.marks["lid_fold"])
        for side in self.face.lids:
            mark[np.abs(self.face.figure.marks["lid_fold_" + side]) < 0.0099, 1] *= 1 - 0.85 * self._shut(vertices, side)
        return mark

    def _root(self, strand):
        root = np.asarray(strand.points[:, 0], float)
        go = np.flatnonzero(((root > self.box[0]) & (root < self.box[1])).all(1))
        return go, _Tie(self, root[go]) if len(go) else None

    def _skin(self, vertices):
        """The skin as points with frames: finely around each eye, then the vertices of the body."""
        body = vertices[self.used]
        sheets = [patch.smooth(vertices) for patch in self.patches] + [(body, vertex_normals(body, self.inside), self.inside)]
        out = []
        for k, (p, n, quads) in enumerate(sheets):
            if k not in self.ahead:                                      # one neighbor for every point
                self.ahead[k] = np.zeros(len(p), int)
                for i in range(4):
                    self.ahead[k][quads[:, i]] = quads[:, (i + 1) % 4]
            t = p[self.ahead[k]] - p
            t = unit(t - (t * n).sum(1, keepdims=True) * n)
            out.append((p, np.stack([n, t, np.cross(n, t)], 1)))
        return out

    def _looks(self, vertices):
        """Where each eye looks, in the axes it has at rest; None if it did not turn."""
        out = []
        for globe in self.globes:
            pupil = globe.mask & self.face.figure["eye_interiors"] & self.face.figure["pupils"]
            look = unit(globe.local(vertices[pupil]).mean(0))
            out.append(None if look[2] > 1 - 1e-7 else look)
        return out

    def _heights(self, points):
        """For points that lie on an eyeball: which, which eye, and how high over it."""
        out = []
        for globe, patch in zip(self.globes, self.patches):
            p = globe.local(points)
            near = np.flatnonzero(np.linalg.norm(p, axis=1) < 1.5 * globe.radius)
            out.append((globe, patch, near, np.linalg.norm(p[near], axis=1) - patch.shell(p[near])))
        return out

    def _seat(self, points, heights, looks):
        for (globe, patch, near, high), look in zip(heights, looks):
            if len(near):
                p = globe.local(points[near])
                length = np.linalg.norm(p, axis=1)
                share = step(high, 0.0008, 0.0002)
                points[near] = globe.center + (points[near] - globe.center) * (1 + share * ((patch.shell(p, look) + high) / length - 1))[:, None]
        return points

    def __call__(self, vertices):
        """``(parts, strands)`` for the vertices of a face."""
        moved, turns = self._moved(vertices)
        parts = self.parts
        if parts:
            sheets, lids, looks = [], [], self._looks(vertices)
            for sheet in parts.sheets:
                if sheet.material == "lip_film":                         # a part of the body itself: divided again
                    sheet = eye_shapes._lip_film(replace(self.face.figure, vertices=vertices), parts.values["lip_border"], parts.values["lip_meet"])
                    sheet.values["lip_meet"] = sheet.values["lip_meet"] + self.dry
                else:
                    tie, heights = self.ties[sheet.name]
                    values = sheet.values
                    if sheet.material == "lid_fold":                     # a closed lid is smooth: the stain of its fold goes
                        t, shut = values["fold_t"], self._shut(vertices, sheet.name.rsplit("_", 1)[1])
                        values = {**values, "fold_t": np.abs(t) + (1 - np.abs(t)) * shut}
                    place = tie(moved, turns)[0]
                    if sheet.material in ("caruncle", "plica"):          # the flesh in the corner stays where it is; the lids slide over it
                        place = tie.base + 0.25 * (place - tie.base)
                    sheet = replace(sheet, vertices=self._seat(place, heights, looks), values=values)
                sheets.append(sheet)
            for k, lid in enumerate(parts.lids):
                tie, heights = self.ties[k]
                root, turn = tie(moved, turns)
                carry = lambda d: np.einsum("nj,njk->nk", d, turn)
                lids.append(replace(lid, root=self._seat(root, heights, looks), out=carry(lid.out), normal=carry(lid.normal)))
            parts = replace(parts, sheets=sheets, lids=lids)
        return parts, [self._part_lashes(s, old.points, vertices, moved, turns) if s.name == "lashes" else s
                       for old, s in zip(self.strands, self._carry(self.strands, self.roots, moved, turns))]

    def _part_lashes(self, strand, rest, vertices, moved, turns):
        """When an eye shuts, its upper lashes tip down with the edge of the lid, by more than the skin they stand on turns, and come to hang
        over the cheek. The edge also comes down on the roots of the lower lashes: they give way and point out between the lids.
        ``rest`` are the points of the open eye."""
        for k, globe in enumerate(self.globes):
            shut = self._shut(vertices, globe.side)
            if shut <= 0:
                continue
            points, skin = np.array(strand.points, float), slice(self.starts[k], self.starts[k + 1])
            own = np.flatnonzero(np.linalg.norm(rest[:, 0] - globe.center, axis=1) < 2 * globe.radius)
            upper = own[(rest[own, -1] - rest[own, 0]) @ globe.up > 0]
            angle, d = np.radians(34.0) * shut, points[upper] - points[upper, :1]
            f, u = d @ globe.forward, d @ globe.up
            points[upper] += (f * np.cos(angle) + u * np.sin(angle) - f)[..., None] * globe.forward + (u * np.cos(angle) - f * np.sin(angle) - u)[..., None] * globe.up
            clear = float(step(shut, 0.2, 0.9))
            if clear > 0:
                near = np.linalg.norm(moved[skin] - globe.center, axis=1) < 0.024
                points[own] = _over_skin(points[own], globe.forward, moved[skin][near], turns[skin][near, 0], clear=clear)
            # A buried root makes the clearance pass bend the whole lash
            # straight toward the viewer. Bring the roots to the front rim
            # first, then lay the fan down over the cheek.
            if shut > .99 and len(upper):
                lids = self.face.lids[globe.side]
                p = globe.local(vertices[self.face.rows[lids.near]])
                lift = lids.lift(p)
                gap = lids.edge(p, lift, lids.upper) - lids.edge(p, lift, lids.lower)
                middle = lids.open > .65 * lids.open.max()
                close = step(gap[middle].max() / lids.open.max(), .05, 0.)
                if close:
                    self._lay_lashes(points, rest, upper, globe, p[lids.lower], moved[skin], close)
            strand = replace(strand, points=points)
        return strand

    @staticmethod
    def _lay_lashes(points, rest, upper, globe, low, skin, close):
        """Lay the upper lashes over the lower lid, keeping each hair's length, curl and sweep."""
        root = globe.local(points[upper, 0])
        line = np.interp(root[:, 0], low[:, 0], low[:, 1])
        root[:, 1] += .88 * (line - root[:, 1]) - .00035
        # In projection several layers can coincide. Take the front
        # surface and discount points farther from the root.
        skin_at = globe.local(skin)
        distance, near = Nearest(skin_at * [1, 1, 0])(root * [1, 1, 0], 128)
        root[:, 2] = (skin_at[near, 2] - 1.4 * distance).max(1)
        base = globe.center + root @ np.stack([globe.aside, globe.up, globe.forward])
        d = np.diff(rest[upper], axis=1)
        length = np.linalg.norm(d, axis=2, keepdims=True)
        tangent = unit(d)
        fan, curl = 1.2 * (tangent @ globe.aside), tangent @ globe.up
        down = .98 - 1.05 * curl
        direction = unit(globe.forward + fan[..., None] * globe.aside - down[..., None] * globe.up)
        path = (1 - close) * np.diff(points[upper], axis=1) + close * direction * length
        points[upper, 0] += close * (base - points[upper, 0])
        points[upper, 1:] = points[upper, :1] + (unit(path) * length).cumsum(1)

    def also(self, strands, vertices) -> list:
        """More hair grown on the figure at rest, such as ``hair.down``, on the face ``vertices``."""
        return self._carry(strands, [self._root(s) for s in strands], *self._moved(vertices))

    def _moved(self, vertices):
        moved, frames = (np.concatenate(x) for x in zip(*self._skin(vertices)))
        return moved, np.einsum("nij,nik->njk", self.frames, frames)

    @staticmethod
    def _carry(strands, roots, moved, turns):
        out = []
        for s, (go, tie) in zip(strands, roots):
            points = np.array(s.points, float)
            if tie:                                                      # a hair goes with its root; a long one turns only near it
                root = points[go, 0]
                place, turn = tie(moved, turns)
                d = points[go] - root[:, None]
                lever = d * np.minimum(1, 0.015 / np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-9))
                points[go] += (place - root)[:, None] + np.einsum("nkj,njm->nkm", lever, turn) - lever
            out.append(replace(s, points=points))
        return out


class _Patch:
    """The smooth surface around one eye, chosen on the face at rest, so that it can be made again for any face."""

    def __init__(self, figure, globe, levels=3, reach=0.036):
        v = figure.vertices
        pick = (np.linalg.norm(v - globe.center, axis=1) < reach)[figure.quads].all(1) & ~figure.faces("eye_interiors")
        self.used, quads = np.unique(figure.quads[pick], return_inverse=True)
        self.quads, self.levels, self.globe = quads.reshape(-1, 4), levels, globe
        self.skin = figure.faces("skin")[pick]
        # of this eye only: where eyes stand close, the edge of the other one is in reach, and threw tears and lid edges a centimeter off
        self.clear = (figure.faces("eye_exteriors") & globe.mask[figure.quads].all(1))[pick]
        points, fine, parent = subdivide(v[self.used], self.quads, 2)
        s = globe.local(points[np.unique(fine[self.clear[parent]])])
        length = np.linalg.norm(s, axis=1)
        cos = s[:, 2] / length
        slot = np.digitize(np.degrees(np.arccos(cos)), np.arange(0, 181, 1.5))
        full = np.unique(slot)
        middle, mean = [cos[slot == i].mean() for i in full], [length[slot == i].mean() for i in full]
        self.profile = np.interp(np.linspace(-1, 1, 4001), middle[::-1], mean[::-1]).astype(F)

    def shell(self, p, look=None):
        """The radius of the clear shell in the direction of points given in the axes of the eye; ``look`` as in ``_Lids.shell``."""
        return np.interp((p[:, 2] if look is None else p @ look) / np.maximum(np.linalg.norm(p, axis=1), 1e-9), np.linspace(-1, 1, 4001), self.profile)

    def smooth(self, vertices):
        """Points and normals of the fine skin, and its quads."""
        many, fine, parent = subdivide(vertices[self.used], self.quads, self.levels)
        used, fine = np.unique(fine[self.skin[parent]], return_inverse=True)
        fine = fine.reshape(-1, 4)
        return many[used], vertex_normals(many[used], fine), fine

    def gap(self, v, rows, top, corner=False, look=None) -> float:
        """How far the lids stand apart at the widest place, in millimeters; below 0 they overlap everywhere. ``corner`` looks at the outer 4 mm
        alone and up to the last one, which is left out else. ``look`` is where the eye looks, as for the lids."""
        side = np.zeros(len(v))
        side[rows] = top
        many, fine, parent = subdivide(np.column_stack([v[self.used], side[self.used]]), self.quads, self.levels)
        skin = np.unique(fine[self.skin[parent]])
        p, which = self.globe.local(many[skin, :3]), many[skin, 3]
        r = np.linalg.norm(p, axis=1)
        seen = (p[:, 2] > (0.2 if corner else 0.4) * self.globe.radius) & (r > self.shell(p, look) + 0.00005)
        widest = -np.inf
        places = self.ends[1] - np.linspace(0.0040, 0.0010, 7) if corner else np.linspace(self.ends[0] + 0.0025, self.ends[1] - 0.0025, 15)
        for x in places:
            here = seen & (np.abs(p[:, 0] - x) < (0.0004 if corner else 0.0008))
            up, low = here & (which > 0.3), here & (which < -0.3)
            if up.any() and low.any():
                widest = max(widest, p[up, 1].min() - p[low, 1].max())
        return widest / MM
