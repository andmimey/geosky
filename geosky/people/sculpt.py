"""Bones, lids, lips and nose that the body model's own numbers do not reach. NumPy only.

    params = SculptParams(lean=0.7, lid_hood=0.6)
    figure = sculpt.shape(model, figure, params)     # a figure at rest or posed, before age.sag and eyes.settle

GNM's identities are smooth averages of many heads: mouths are wide or narrow, faces long or short, but nobody has a hollow
below the cheekbone, a jaw with an edge or a hood over the lid. Each number here moves soft spots of the skin, in millimeters,
and is meant from -1 to 1: 0 leaves the body model as it is, 1 is clear but ordinary, more than 1 is somebody you would notice.
The spots are vertices picked once on the average head, so they are the same place of every face, and reaches and amounts grow
with the face (the distance between its eyes). ``person.build(sculpt=...)`` does this. The amounts are set by eye.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from zlib import crc32

import numpy as np

from ..paramset import P, ParamSet
from .surface import MM, Figure, step, vertex_normals

EYES = 62.6                                                             # between the pupils of the average head, millimeters


@dataclass
class SculptParams(ParamSet):
    lean: float = P(0.0, -1.0, 1.5, "How little fat lies under the skin of face and neck: -1 full, 1 a gaunt model. Drives the numbers of ``LEAN``, which are added to it.", "lean")
    cheek_hollow: float = P(0.0, -1.5, 1.5, "Hollow below the cheekbone.", "lean")
    cheekbone: float = P(0.0, -1.5, 1.5, "How clearly the cheekbone stands out, back to the ear.", "lean")
    cheek_fat: float = P(0.0, -1.5, 1.5, "Soft fullness beside the nose, over the fold to the mouth.", "lean")
    temple: float = P(0.0, -1.5, 1.5, "Hollow at the temple.", "lean")
    jaw_line: float = P(0.0, -1.5, 1.5, "A clear edge from the chin to below the ear, with a tight skin under it.", "lean")
    jaw_corner: float = P(0.0, -1.5, 1.5, "How far the corner of the jaw stands out.", "lean")
    chin_width: float = P(0.0, -1.5, 1.5, "How broad and square the chin is. Below 0 it is pointed.", "lean")
    neck_cords: float = P(0.0, -1.5, 1.5, "The two muscles from behind the ears to the top of the breastbone.", "lean")
    collarbone: float = P(0.0, -1.5, 1.5, "The collarbones, and the hollow above them.", "lean")
    larynx: float = P(0.0, 0.0, 1.5, "The bump of the larynx. 0.7 for most men.", "lean")
    eye_depth: float = P(0.0, -1.5, 1.5, "How deep the eyes lie in the skull. Below 0 they stand out.", "lids")
    brow_bone: float = P(0.0, -1.5, 1.5, "How far the bone over the eyes stands out.", "lids")
    lid_hood: float = P(0.0, -1.0, 1.5, "Skin that hangs over the fold of the upper lid. Below 0 the place is hollow and the lid shows whole.", "lids")
    lid_outer: float = P(0.0, -1.0, 1.5, "How far the outer third of the upper lid comes down over the iris: long, calm eyes. Below 0 they are round.", "lids")
    lid_bag: float = P(0.0, -1.0, 1.5, "Fullness under the lower lid. Below 0 a hollow, as in tired or very lean faces.", "lids")
    lip_border: float = P(0.0, -1.0, 1.5, "Raise the ridge around the lips. Below zero flatten just the upper edge.", "lips")
    cupid_bow: float = P(0.0, -1.0, 1.5, "The two peaks of the upper lip and the groove above them. Below 0 the lip is a plain arc.", "lips")
    upper_lip: float = P(0.0, -1.5, 1.5, "Fullness of the upper lip.", "lips")
    lower_lip: float = P(0.0, -1.5, 1.5, "Fullness of the lower lip.", "lips")
    lip_corner: float = P(0.0, -1.0, 1.5, "How deep the corners of the mouth are tucked in.", "lips")
    nose_bump: float = P(0.0, -1.5, 1.5, "A bump on the bridge. Below 0 the bridge is scooped.", "nose")
    nose_bridge: float = P(0.0, -1.5, 1.5, "Width of the bridge.", "nose")
    nose_tip: float = P(0.0, -1.0, 1.5, "How clearly the tip is set off from the wings and the bridge. Below 0 it is round and soft.", "nose")
    nose_wings: float = P(0.0, -1.5, 1.5, "How far the nostrils flare.", "nose")
    nose_lean: float = P(0.0, -1.5, 1.5, "The nose bends to the person's left.", "nose")
    jaw_balance: float = P(0., 0., 1., "Soften the hollow under the jaw. When fitting features, give a narrow jaw more breadth under a full mouth.", "lean")


#: what one unit of ``lean`` adds to each number
LEAN = {"cheek_hollow": 1.0, "cheekbone": 0.7, "cheek_fat": -0.8, "temple": 0.8, "jaw_line": 1.0, "jaw_corner": 0.4, "neck_cords": 0.8, "collarbone": 0.8}

#: places on the average head in millimeters from the middle between the pupils: out to the side, back, up. The nearest skin is taken.
PLACES = {
    "cheekbone": [(44, 3, -25), (58, 14, -27), (68, 34, -26), (73, 56, -21)],
    "below_cheekbone": [(61, 36, -54), (54, 20, -59), (46, 9, -64)],
    "cheek_fat": [(27, -9, -38), (33, -6, -50)],
    "temple": [(67, 30, 8), (71, 44, 4)],
    "jaw": [(27, 5, -110), (40, 17, -105), (50, 33, -100), (57, 54, -92)],
    "chin_side": [(20, -8, -106), (30, 5, -109)],
    "jaw_corner": [(58, 56, -90), (62, 62, -80)],
    "under_jaw": [(12, 24, -122), (27, 29, -118), (40, 42, -114), (49, 58, -110)],
    "neck_cord": [(60, 82, -108), (51, 72, -134), (41, 62, -153), (29, 57, -172), (19, 50, -193), (12, 43, -208)],
    "neck_groove": [(22, 50, -148), (18, 54, -172), (12, 50, -192)],
    "larynx": [(0, 39, -141), (0, 46, -152)],
    "collarbone": [(14, 37, -213), (42, 40, -209), (75, 48, -199), (108, 62, -187)],
    "above_collarbone": [(46, 58, -190), (72, 66, -182)],
    "brow_bone": [(13, -10, 11), (28, -9, 15), (44, 0, 14), (55, 12, 8)],
    "lid_inner": [(20, 0, 10), (27, -2, 12)],
    "lid_fold": [(24, -2, 11), (34, -2, 12), (44, 4, 8)],
    "lid_low": [(23, -4, -12), (32, -4, -13), (41, 1, -12)],
    "tear_trough": [(18, -6, -15), (27, -6, -20), (38, -3, -20)],
    "nose_bump": [(0, -20, -14), (0, -25, -21)],
    "nose_side": [(7, -10, -8), (8, -14, -18), (9, -17, -26)],
    "nose_tip": [(0, -35, -41)],
    "tip_side": [(8, -26, -32), (10, -24, -37)],
    "above_tip": [(0, -30, -32)],
    "wing": [(18, -14, -44)],
    "wing_groove": [(20, -8, -36), (13, -20, -34)],
    "philtrum": [(0, -20, -56), (0, -21, -61)],
    "philtrum_edge": [(5, -20, -56), (5.5, -21, -61)],
    "bow_dip": [(0, -21, -63)],
    "bow_peak": [(6, -21, -62)],
    "upper_body": [(0, -22, -68), (8, -21, -68), (16, -16, -69)],
    "lower_body": [(0, -21, -76), (8, -20, -76), (15, -15, -74.5)],
    "upper_edge": [(0, -21, -63.5), (6, -21, -62.5), (13, -18, -65), (20, -12, -68.5)],
    "lower_edge": [(0, -18, -81), (8, -17, -80), (15, -14, -77.5), (20, -11, -74.5)],
    "below_lip": [(0, -13, -87), (9, -12, -86)],
    "corner": [(25, -7, -71.5)],
}


def _places(model) -> dict:
    """{name: (two sides, points, 3 vertices)} and the share of each vertex, from the average head."""
    if getattr(model, "_sculpt_places", None) is None:
        v = model.template
        g = lambda name: model.group(name) > 0
        middle = np.mean([v[g("pupils") & (v[:, 0] * s > 0)].mean(0) for s in (1, -1)], axis=0)
        skin = np.flatnonzero((g("skin_exterior") | g("upper_lip") | g("lower_lip")) & ~g("ears"))
        out = {}
        for name, points in PLACES.items():
            sides = []
            for s in (1, -1):
                far = np.linalg.norm(v[skin][None] - (middle + np.array(points, float)[:, None] * [s * MM, MM, MM]), axis=2)
                far[np.ix_([p[0] == 0 for p in points], np.abs(v[skin, 0]) > 0.0004)] = 1.0        # the middle stays in the middle
                near = np.argsort(far, 1)[:, :3]
                share = 1 / (np.take_along_axis(far, near, 1) + 0.0002)
                sides.append((skin[near], share / share.sum(1, keepdims=True)))
            out[name] = sides
        model._sculpt_places = out
    return model._sculpt_places


def amounts(params: SculptParams) -> dict:
    """Every number with its share of ``lean`` added."""
    return {k: float(getattr(params, k)) + LEAN.get(k, 0.0) * params.lean for k in params.to_dict() if k != "lean"}


def shape(model, figure: Figure, params: SculptParams | dict | None) -> Figure:
    """The same person with the bones, lids, lips and nose asked for."""
    params = SculptParams.from_dict(params or {}) if params is None or isinstance(params, dict) else params
    k = amounts(params)
    if not any(k.values()):
        return figure
    v = figure.rest.astype(float)
    x = v[:, 0]
    soft = np.zeros(len(v), bool)
    soft[np.unique(figure.quads[figure.faces("skin")])] = True
    lips = figure["upper_lip"] | figure["lower_lip"]
    soft = (soft | lips) & ~figure["ears"]
    n = vertex_normals(v, figure.quads)
    size = np.linalg.norm(v[figure["pupils"] & (x > 0)].mean(0) - v[figure["pupils"] & (x < 0)].mean(0)) / (EYES * MM)
    places, move = _places(model), np.zeros_like(v)

    def near(name, side, radius):
        """How much each vertex belongs to a line of places: 1 on it, falling softly over ``radius`` millimeters."""
        rows, share = places[name][side]
        line = (v[rows] * share[..., None]).sum(1)
        far = np.linalg.norm(v - line[0], axis=1)
        for a, b in zip(line, line[1:]):
            t = np.clip((v - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
            far = np.minimum(far, np.linalg.norm(v - a - t[:, None] * (b - a), axis=1))
        return np.exp(-(far / (radius * MM * size)) ** 2) * soft

    def press(name, radius, out=0.0, shift=(0, 0, 0), where=1.0):
        """Move the skin about a line, on both sides: ``out`` along its normal, ``shift`` outward, back and up, in millimeters."""
        weight = [near(name, side, radius) for side in (0, 1)]
        both = np.maximum(*weight)                                       # where the two sides meet they do not add up
        lean = (weight[0] - weight[1]) / np.maximum(weight[0] + weight[1], 1e-9)
        move[:] += (both * where)[:, None] * (n * out + np.column_stack([shift[0] * lean, np.full(len(v), shift[1]), np.full(len(v), shift[2])])) * MM * size

    # bones, and the fat between them
    if a := k["cheek_hollow"]:
        press("below_cheekbone", 14.0, -2.9 * a)
    if a := k["cheekbone"]:
        press("cheekbone", 9.0, 1.5 * a, (0, 0, 0.4 * a))
    if a := k["cheek_fat"]:
        press("cheek_fat", 11.0, 1.6 * a)
    if a := k["temple"]:
        press("temple", 14.0, -2.0 * a)
    if a := k["jaw_line"]:
        press("jaw", 7.0, 1.3 * a, (0.3 * a, 0, 0))
    # Relax the skin underneath without losing the line of bone above it.
    relax = .55 * k["jaw_balance"] * max(.5, k["jaw_line"])
    if a := k["jaw_line"] - relax:
        press("under_jaw", 12.0, 0.0, (-0.6 * a, 1.4 * a, 2.6 * a))
    if a := k["jaw_corner"]:
        press("jaw_corner", 11.0, 2.6 * a, (0.6 * a, 0.6 * a, -0.8 * a))
    if a := k["chin_width"]:
        press("chin_side", 9.0, 0, (3.0 * a, -0.5 * a, -0.6 * a))
    if a := k["neck_cords"]:
        press("neck_cord", 7.5, 2.4 * a)
        press("neck_groove", 9.0, -2.0 * a)
    if a := k["collarbone"]:
        press("collarbone", 8.0, 3.0 * a)
        press("above_collarbone", 14.0, -3.6 * a)
    if a := k["larynx"]:
        press("larynx", 9.0, 0, (0, -3.2 * a, 0))
    # around the eyes: the globe goes with its socket, the bone stays
    if a := k["eye_depth"]:
        for s in (1, -1):
            here = x * s > 0
            ball = v[figure["pupils"] & here].mean(0) + [0, 12.0 * MM, 0]
            off = np.linalg.norm(v - ball, axis=1) / (MM * size)
            reach = np.where(v[:, 2] > ball[2], 5.0, 8.0)
            w = np.exp(-(np.maximum(off - 14.0, 0) / reach) ** 2) * (soft | figure["eye_sockets"])
            w[(figure["eyes"] | figure["eye_sockets"]) & here] = 1.0
            move[:, 1] += 2.0 * a * w * MM * size
    if a := k["brow_bone"]:
        press("brow_bone", 8.0, 0, (0, -2.0 * a, -0.5 * a))
    if a := k["lid_hood"]:
        press("lid_fold", 5.5, 0.9 * a, (0, 0, -1.7 * a) if a > 0 else (0, -1.2 * a, 0))
        press("lid_inner", 5.0, 0.5 * a)
    if a := k["lid_outer"]:                                              # the edge slides on the globe, the corners of the eye stay
        lids = soft | figure["eye_sockets"]
        for s in (1, -1):
            here = x * s > 0
            pupil = v[figure["pupils"] & here].mean(0)
            edge = (x * s)[figure["eye_sockets"] & here].max()
            p = (v - pupil) / (MM * size)
            across = np.clip((x * s - pupil[0] * s) / (edge - pupil[0] * s), -1, 1.2)               # 0 over the pupil, 1 at the outer corner
            w = step(across, -0.15, 0.42) * step(across, 1.0, 0.62) * step(p[:, 2], -1.0, 2.0) * step(p[:, 2], 13.0, 4.0) * step(p[:, 1], 14.0, 9.0) * lids * here
            down = np.column_stack([np.zeros(len(v)), -np.clip(p[:, 2], 0, 9) / 12.0, -np.ones(len(v))])                  # lower on a ball is further forward
            move += (1.5 * a * w)[:, None] * down * MM * size
    if a := k["lid_bag"]:
        press("lid_low", 5.0, 0.8 * a)
        press("tear_trough", 5.5, -0.5 * abs(a))
    # lips: the body goes forward and the edge up or down, so the line where they meet stays
    for lip, sign, edge in (("upper", 1, 1.1), ("lower", -1, 1.0)):
        if a := k[lip + "_lip"]:
            press(lip + "_body", 6.5, 0, (0, -1.5 * a, 0))
            press(lip + "_edge", 3.6, 0, (0, -0.4 * a, sign * edge * a))
    if a := k["lower_lip"]:
        press("below_lip", 6.0, -0.5 * a)
    if a := k["lip_border"]:
        press("upper_edge", 3.4, 0.6 * a)
        if a > 0:
            press("lower_edge", 3.4, 0.45 * a)
            press("below_lip", 6.0, -0.7 * a)
    if a := k["cupid_bow"]:
        press("bow_peak", 4.0, 0, (0, -0.2 * a, 1.0 * a))
        press("bow_dip", 3.6, 0, (0, 0.1 * a, -0.8 * a))
        press("philtrum_edge", 4.0, 0, (0, -0.45 * a, 0))
        press("philtrum", 3.6, 0, (0, 0.75 * a, 0))
    if a := k["lip_corner"]:
        press("corner", 6.0, 0, (-0.2 * a, 1.3 * a, -0.2 * a))
    # nose
    if a := k["nose_bump"]:
        press("nose_bump", 7.0, 0, (0, -1.9 * a, 0.3 * a))
    if a := k["nose_bridge"]:
        press("nose_side", 5.5, 0, (1.5 * a, 0, 0))
    if a := k["nose_tip"]:
        press("nose_tip", 6.0, 0, (0, -1.6 * a, 0.5 * a))
        press("tip_side", 4.5, 0, (-1.3 * a, 0.3 * a, 0))
        press("above_tip", 5.0, -1.0 * a)
        press("wing_groove", 4.0, -0.7 * a)
    if a := k["nose_wings"]:
        press("wing", 6.0, 0, (1.7 * a, 0, 0))
        press("wing_groove", 4.0, -0.4 * a)
    if a := k["nose_lean"]:
        bridge = np.maximum(near("nose_bump", 0, 13.0), near("nose_tip", 0, 13.0)) * figure["nose_region"]
        low = np.clip((v[figure["nose_region"], 2].max() - v[:, 2]) / (np.ptp(v[figure["nose_region"], 2])), 0, 1)
        move[:, 0] += 3.4 * a * bridge * np.sin(np.pi * np.clip(low * 1.1, 0, 1)) * MM * size
    for side in (0, 1):                                                 # the thin skin at the corners of the mouth moves as one piece
        w = near("corner", side, 5.0)[:, None]
        move += w * ((w * move).sum(0) / w.sum() - move)
    return replace(figure, vertices=figure.vertices + move @ figure.turned(), rest=figure.rest + move)


def eyes(params: SculptParams | dict | None) -> dict:
    """What the lids' own parameters (``eyes.EyeParams``) should be for these numbers, where nothing else is asked: a hood hides the
    fold and lowers it, a hollow lid shows more of itself."""
    params = SculptParams.from_dict(params or {}) if params is None or isinstance(params, dict) else params
    a = float(params.lid_hood)
    return {"fold": float(np.clip(1.0 - 0.35 * a, 0.3, 1.4)), "fold_height": float(np.clip(3.2 - 1.1 * a, 1.6, 5.0))} if a else {}


def lip_tone(melanin: float, seed: int = 0, look: str = "woman") -> float:
    """How red somebody's bare lips are (``SkinParams.lips``), where nobody asks: men's are paler, dark skin has the browner, deeper ones, and people differ."""
    middle = 0.51 if look == "man" else 0.73
    return float(np.clip(middle + 0.35 * melanin + np.random.default_rng([seed, 41]).normal(0, 0.07), 0.4, 1.05))


#: what ``usual`` gives grown women and men nobody has sculpted: a middle and a spread, as in ``traits.LOOKS``
USUAL = {
    "woman": {"lean": (0.3, 0.15), "cheekbone": (0.3, 0.2)},
    "man": {"lean": (0.45, 0.15), "cheekbone": (0.4, 0.2), "jaw_line": (0.6, 0.2), "jaw_corner": (0.8, 0.3), "neck_cords": (0.2, 0.2), "larynx": (0.7, 0.25)},
}


def usual(look: str = "woman", seed: int = 0, age: float | None = None, heavy: float = 0.0) -> dict:
    """An ordinary face, softer when young or stout. Later changes belong to age.sag."""
    years = 25.0 if age is None else age
    grown = 0.55 + 0.45 * step(years, 18.0, 27.0) + 0.05 * step(years, 25.0, 40.0)
    lean = float(grown * (1.0 - np.clip(heavy, 0.0, 1.0)))
    scale = {"larynx": 1.0, "jaw_corner": 0.5 + 0.5 * lean}
    out = {}
    for name, (middle, spread) in USUAL[look].items():
        luck = np.clip(np.random.default_rng([seed, 43, crc32(name.encode())]).standard_normal(), -1.8, 1.8)
        value = max(middle + spread * luck, 0.0)
        out[name] = round(float(value * scale.get(name, lean)), 3)
    if look == "man" and years < 40:
        young = float(step(years, 40, 28))
        out.update(jaw_balance=young, lip_border=-.48 * young)
    return out


def heaviness(model, identity) -> float:
    """For ``usual``: 0 up to the average waist and belly, 1 from 1.2 standard deviations more."""
    from . import traits
    return _heaviness(traits.measure(model, identity))


def _heaviness(size):
    return float(np.clip(0.5 * (size["waist_width"][1] + size["belly_depth"][1]) / 1.2, 0.0, 1.0))


def beard_shadow(seed: int = 0, look: str = "woman", hair: dict | None = None, age: float | None = None, melanin: float = 0.2) -> float:
    """A day at most. Pale hairs or dark skin leave little contrast. In renders 0.3 hardly shows and 0.6 is a mild shadow, so the draws reach 0.9."""
    hair = hair or {}
    if look != "man" or hair.get("beard", 0) >= 2:
        return 0.0
    growth = np.random.default_rng([seed, 47]).uniform(-0.14, 0.90)
    dark = float(step(hair.get("pigment", 0.66), 0.22, 0.70)) * (1.0 - 0.9 * hair.get("gray", 0.0))
    contrast = 1.0 - 0.55 * step(melanin, 0.12, 0.90)
    adult = step(25.0 if age is None else age, 18.0, 24.0)
    return round(max(float(growth * dark * adult * contrast), 0.0), 3)


def brow_hair(look: str = "woman") -> dict:
    """Add hairs without widening the brow toward the eye."""
    return {"brow_dense": 1.32} if look == "man" else {}


def beard_mask(v, lips, ears, chin, upper, scale):
    """Shaved skin before smoothing. Follow the cheek back toward the ear as well as out to the side."""
    x, y, z = v.T
    x = np.abs(x)
    mouth = v[lips].mean(0)
    corner = v[lips & (x > 0.9 * x[lips].max())].mean(0)
    side = v[ears]
    back = side[:, 1].min()
    along = 0.35 * (x - x[lips].max()) / (np.abs(side[:, 0]).mean() - x[lips].max()) + 0.65 * (y - corner[1]) / (back - corner[1])
    line = corner[2] + 0.002 * scale + (np.percentile(side[:, 2], 30) - corner[2]) * np.clip(along, 0, 1) ** 1.5
    below = (line - z) / scale
    jaw = step(below, 0, 0.010) * (0.48 + 0.52 * step(below, 0.006, 0.024))
    jaw *= step((z - z[chin].min()) / scale, -0.031, 0.003) * step((back - y) / scale, -0.016, 0.009)
    mustache = upper * (1 - 0.55 * np.exp(-(x / (0.004 * scale)) ** 2)) * (z > mouth[2])
    return np.maximum(jaw, mustache)


def defaults(model, identity, look, seed, age, given, skin, hair, aged):
    """Fill an ordinary portrait or near figure. A designed face keeps its own settings."""
    if given is not None:
        return given, skin, hair
    from . import traits
    size = traits.measure(model, identity)
    bones = usual(look, seed, age, _heaviness(size))
    # On a tapering face a high cheekbone already leaves a hollow below it.
    taper = size["jaw_width"][0] / size["cheek_width"][0]
    high = step(size["cheekbone_height"][0] / MM, -24, -21)
    lean = bones["lean"] * step(taper, .89, .82) * high
    if lean:
        bones["cheek_hollow"] = -.95 * lean
        bones["cheek_fat"] = .65 * lean
    hair = {**brow_hair(look), **hair}
    if bones.get("jaw_balance"):
        # Let the brow sit closer to a wide eye on a face that tapers sharply.
        high = step(size["brow_height"][1], 1., 2.5) * step(size["eye_width"][1], 1., 2.3)
        lower = float(bones["jaw_balance"] * high * step(taper, .90, .82))
        if lower:
            hair = {"brow_lower": aged.get("brow_lower", -1.) + 2.3*lower,
                    "brow_arch": aged.get("brow_arch", .45) - .24*lower, **hair}
    if look == "man" and "beard" not in skin:
        shade = beard_shadow(seed, look, {**aged, **hair}, age, skin.get("melanin", 0.2))
        skin = {**skin, "beard": shade}
    return bones, skin, hair
