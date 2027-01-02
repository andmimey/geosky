"""Hair, brows, lashes and the fine down of a face, as curves. NumPy only.

    from geosky.people import eyes, hair
    strands = hair.grow(person, parts.lids, hair.HairParams(style="bob"))     # once a person
    seen = hair.thin(strands, distance=5.0)                                  # once a camera distance

Cuts: "crop", short with length on top and tapered sides; "buzz", clipped; "coily", tight coils cut round; "edged", the same
short, with a clipped line; "ponytail" and "bun", tied, softly unless ``relaxed`` is 0; "slick", combed back; all others are in ``haircut.py``. The hairline is
placed from the ears and the crown of the person, so it fits any head. ``thin`` keeps some of the same hairs and
makes them wider by what is missing, so the head covers and shines the same from near and far.

Not done: braids, long beards. ``face.py`` turns the strands into Blender curves.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..paramset import P, ParamSet
from . import haircut
from .eyes import skin_around
from .surface import MM, Figure, Nearest, Noise, step, unit, vertex_normals


#: every cut, those that are tied behind the head, and those with tight coils
STYLES = ("crop", "ponytail", "bun", "slick", "coily", "buzz", "edged", *haircut.CUTS)
TIED = ("ponytail", "bun", "slick")
TAIL_STEPS = 34                      # after the band of a ponytail
COILS = ("coily", "edged")


def usual(look: str, seed: int = 0, bald: float = 0.0) -> str:
    """The cut somebody has who asks for none: a lob for women, a side part or a textured crop for men, by ``seed``."""
    if look != "man":
        return "lob"
    return "crop" if bald > 0.3 else ("side part", "textured")[int(np.random.default_rng([int(seed), 61]).random() < 0.3)]


@dataclass
class HairParams(ParamSet):
    style: str = P("crop", doc="crop: short, longer on top, tapered at the sides. buzz: clipped to a few millimeters. coily: tight coils cut round. "
                   "edged: short coils with a straight clipped line. ponytail, bun: tied behind the head. slick: combed back, short. "
                   "lob: parted, soft waves to the collarbone. layers: long, in layers, with a parted fringe. textured: a broken-up crop, tapered. side part: combed over from a parting, tapered. "
                   "swept back: grown out and combed back. curly top: curls on top, short sides, buzzed above 0.45 baldness. bob: parted, to the chin, swept back on one side. long: parted, over the shoulders. "
                   "shag: many layers and a parted fringe; tousled is an older name for it. curls: loose curls to the chin. pixie: short and soft, over the top of the ears, close at the nape.", group="cut", choices=list(STYLES))
    length: float = P(30.0, 5.0, 60.0, "Length of the hair on top of a crop, in millimeters.", "cut")
    sides: float = P(0.34, 0.1, 1.0, "Length over the ears against the top, in a crop. 0.15 is clipped short, 0.6 grown out.", "cut")
    nape: float = P(0.13, 0.05, 1.0, "Length at the nape against the top, in a crop.", "cut")
    sweep: float = P(1.0, -1.0, 1.0, "Which way the top of a crop is combed: -1 to the person's right, 1 to the left.", "cut")
    fringe: float = P(0.0, 0.0, 1.0, "Hair over the forehead: 0 for none, 0.5 ends halfway down, 1 at the brows. Not for buzz, coily and slick.", "cut")
    shaved: float = P(0.0, 0.0, 1.0, "How far the edge of a textured crop or a side part is clipped to the skin: 0 is a soft taper, 1 a visible fade.", "cut")
    texture: float = P(0.0, 0.0, 1.0, "How much the top of a crop stands up in separate strands that point different ways.", "cut")
    tufts: float = P(0.45, 0.0, 1.0, "How much hairs gather in tufts and strands. 0 is just washed, 0.8 is wet or waxed.", "cut")
    part: float = P(22.0, -40.0, 40.0, "Where a bob is parted, in millimeters to the person's left of the middle.", "bob")
    classic: bool = P(False, doc="Keep the original one-length bob or long cut used by the fashion models.", group="bob")
    fall: float = P(12.0, -30.0, 60.0, "Height of the ends of a bob above the bottom of the chin, in millimeters.", "bob")
    volume: float = P(0.8, 0.0, 2.0, "How far a bob stands off the head.", "bob")
    wave: float = P(1.0, 0.0, 3.0, "Waviness of a bob. 0 is ironed.", "bob")
    layers: float = P(1.0, 0.0, 3.0, "How uneven the ends of a bob are. 0 cuts them with a ruler.", "bob")
    bend: float = P(1.0, 0.0, 2.0, "How much the ends of a bob turn in.", "bob")
    long: float = P(230.0, 60.0, 420.0, "How far long hair or a ponytail reaches below the chin or the band, in millimeters.", "long")
    clip: float = P(5.0, 1.5, 15.0, "Length of a buzz cut in millimeters.", "cut")
    coil: float = P(2.6, 1.0, 8.0, "Radius of the coils of coily hair in millimeters. 1.5 is very tight, 5 is curly.", "coily")
    afro: float = P(38.0, 10.0, 120.0, "How far coily hair stands off the head, in millimeters.", "coily")
    tie: float = P(0.32, 0.0, 1.0, "Height of the band of tied hair: 0 at the nape, 1 near the crown.", "tied")
    relaxed: float = P(0.6, 0.0, 1.0, "How softly hair is tied: 0 is combed tight to the head, 1 lifts over the crown and the ears, with a loose knot.", "tied")
    loose: float = P(1.0, 0.0, 4.0, "How many hairs escape the band at the temples, the ears and the nape. 0 is strictly combed.", "tied")
    density: float = P(1.0, 0.2, 1.6, "Hairs on the scalp against an ordinary head.", "cut")
    pigment: float = P(0.66, 0.0, 1.0, "How dark the hair is: 0.2 blond, 0.5 brown, 0.65 dark brown, 0.85 nearly black.", "color")
    red: float = P(0.30, 0.0, 1.0, "Share of red in the pigment. 0.7 and more is red hair.", "color")
    vary: float = P(1.0, 0.0, 2.0, "How much locks and single hairs differ in darkness.", "color")
    bleach: float = P(0.15, 0.0, 0.8, "How much lighter the tips are than the roots. Long hair has seen more sun.", "color")
    gray: float = P(0.0, 0.0, 1.0, "Share of hairs without pigment.", "color")
    recession: float = P(0.35, 0.0, 1.0, "How far the hairline goes back at the temples.", "hairline")
    bald: float = P(0.0, 0.0, 1.0, "How far the top of the head has gone bald, from the crown and the forehead on. The sides and the nape stay.", "hairline")
    raised: float = P(3.0, -10.0, 30.0, "Millimeters the hairline over the forehead sits above an ordinary one.", "hairline")
    own_line: float = P(1.0, 0.0, 1.0, "How much the front line of a buzz cut, which nothing hides, differs from person to person by `seed`: its corners and its peak.", "hairline")
    ragged: float = P(1.0, 0.0, 3.0, "Unevenness of the hairline.", "hairline")
    fade: float = P(13.0, 2.0, 30.0, "Millimeters over which the hair gets dense behind its front line. Below 6 it looks like a wig.", "hairline")
    sideburn: float = P(1.0, 0.0, 1.5, "Length of the sideburns: 1 reaches the middle of the ear.", "hairline")
    baby: float = P(1.0, 0.0, 3.0, "Amount of short pale hairs in front of the line.", "hairline")
    brow_full: float = P(1.0, 0.3, 2.0, "Width of the brows.", "brows")
    brow_dense: float = P(1.0, 0.2, 1.5, "How closely the hairs of the brows stand. 0.5 lets the skin show, as in pale or plucked brows.", "brows")
    brow_inner: float = P(0.65, 0.2, 1.5, "How closely the hairs stand at the inner end of the brows, against the middle. Lower fades out toward the nose and looks calmer.", "brows")
    brow_tail: float = P(0.7, 0.3, 1.5, "Width of the outer end of the brows, against the middle.", "brows")
    brow_arch: float = P(0.45, 0.0, 1.0, "Bend of the arch. Higher values lift the middle above the inner end.", "brows")
    brow_balance: float = P(0., 0., 1., "Settle a high inner end where the brow falls toward the temple. Zero keeps the original fashion grooming.", "brows")
    brow_lower: float = P(-1.0, -5.0, 6.0, "Millimeters the brows sit below the brow line of the body model, below 0 above it. 2 and more is a low, stern brow close to the eye.", "brows")
    brow_length: float = P(8.2, 3.0, 14.0, "Length of the brow hairs in millimeters.", "brows")
    beard: float = P(0.0, 0.0, 25.0, "Length of a beard in millimeters, 0 for none. 2 is a stubble, 8 a short full beard.", "beard")
    lash_length: float = P(8.8, 3.0, 14.0, "Length of the upper lashes in millimeters. Past 11 they look glued on.", "lashes")
    lash_density: float = P(1.0, 0.0, 2.0, "Number of lashes against an ordinary eye.", "lashes")
    lash_gray: float = P(0.0, 0.0, 1.0, "Share of the lashes without color, 0 to 1. They turn gray later than the head.", "lashes")
    lash_curl: float = P(66.0, 0.0, 85.0, "How steeply the tips of the upper lashes rise, in degrees over the horizontal. 30 is nearly straight.", "lashes")
    seed: int = P(0, 0, None, "Another head of hair with the same settings.")
    swing: float = P(1., 0., 2., "How loosely the ends swing with a moving head. 0 stiff, 1 natural, 2 loose.", "cut")
    dye: str = P(None, doc="Scalp dye, leaving brows and beard natural. See geosky presets hair_color.", group="color")


@dataclass
class Strands:
    """Hairs of one kind: ``points`` (N, K, 3) from root to tip, ``radius`` and ``pigment`` (0 pale to 1 black) of each hair, and
    ``width`` (K,), the share of the radius along it. ``bleach`` is how much lighter the tips are."""

    name: str
    points: np.ndarray
    radius: np.ndarray
    pigment: np.ndarray
    width: np.ndarray
    red: float = 0.30
    bleach: float = 0.0
    deep: tuple = (0.0, 0.24)        # how much more the roots absorb, and up to which share of the length
    thin: float = 0.0                # 1 for short hair, which the sun shines through at the edge: it absorbs more toward the sun
    dye: str | None = None

    def __len__(self):
        return len(self.points)


# ---------------------------------------------------------------- distance
#: share of the hairs kept at some distances in meters; between them it changes evenly in the logarithm
_AT = np.log([0.15, 0.6, 2.0, 8.0, 30.0])
_KEEP = {"scalp": (1, .80, .42, .18, .08), "beard": (1, .80, .42, .18, .08), "brows": (1, .80, .42, .18, .08), "lashes": (1, .9, .7, .45, .25), "baby": (1, .90, .55, 0, 0), "down": (1, .5, 0, 0, 0)}


#: hairs shorter than this many meters stay longer: made fewer and wider they turn into dots, and they cost little
_SHORT, _KEEP_SHORT = .009, (1, 1, .85, .25, .08)


def share_kept(name: str, distance: float) -> float:
    """The share of the hairs of a kind that ``thin`` keeps at a distance."""
    return float(np.interp(np.log(max(distance, 1e-3)), _AT, _KEEP[name]))


def thin(strands: list, distance: float) -> list:
    """The hairs to draw from ``distance`` meters: the first of those near by, wider by what is missing.

    Hairs come in random order, so a camera that moves off loses them one by one and never swaps one for another. Baby
    hairs and down, which cannot be seen from afar, get finer and are gone at 8 m and 2 m."""
    out = []
    for s in strands:
        share = share_kept(s.name, distance)
        if s.name in ("scalp", "beard") and len(s) and 0 < np.median(np.linalg.norm(s.points[:, -1] - s.points[:, 0], axis=1)) < _SHORT:
            share = float(np.interp(np.log(max(distance, 1e-3)), _AT, _KEEP_SHORT))
        n = int(round(len(s) * share))
        if not n:
            continue
        wider = 1.0 if s.name in ("baby", "down") else 1.0 / share
        out.append(replace(s, points=s.points[:n], radius=s.radius[:n] * wider, pigment=s.pigment[:n]))
    return out


# ---------------------------------------------------------------- the skin hair grows from
class _Skin:
    """The skin of the head: scatters roots and knows how the head is turned."""

    def __init__(self, person: Figure):
        self.person, self.rest, self.v = person, person.rest.astype(float), person.vertices.astype(float)
        quads = person.quads[person.faces("skin") & person["head"][person.quads].any(1)]
        self.triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        a, b, c = self.v[self.triangles].transpose(1, 0, 2)
        self.area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        self.normal = vertex_normals(self.v, person.quads[person.faces("skin")])
        self.turn = person.turned()

    def scatter(self, rng, weight, density):
        """Random roots, ``density`` a square centimeter where ``weight`` (per vertex) is 1: place, normal and rest place."""
        w = weight[self.triangles].astype(float)
        most = w.max(1)
        face = np.repeat(np.arange(len(w)), rng.poisson(self.area * most * 1e4 * density))
        rng.shuffle(face)                                               # any first part of the hairs is spread over the head
        uv = rng.random((len(face), 2))
        uv = np.where(uv.sum(1, keepdims=True) > 1, 1 - uv, uv)
        share = np.column_stack((uv, 1 - uv.sum(1)))
        keep = rng.random(len(face)) * most[face] < (w[face] * share).sum(1)
        corner, share = self.triangles[face[keep]], share[keep, :, None]
        place, normal, rest = ((a[corner] * share).sum(1) for a in (self.v, self.normal, self.rest))
        return place, unit(normal), rest


class Hairline:
    """Where the hair ends, measured from the ears and the crown: call it with rest points for the meters each lies inside the
    hair (negative on bare skin), how much it belongs to the front, the sideburn and the nape (0 to 1 each)."""

    def __init__(self, person: Figure, params: HairParams, rng):
        rest = person.rest.astype(float)
        ear = rest[person["ears"]]
        self.crown = rest[person["skin"]][rest[person["skin"], 2].argmax()]
        self.ear_y, ear_z = ear[:, 1].mean(), ear[:, 2].mean()
        self.size = size = (self.crown[2] - ear_z) / 0.1324              # against the head the front curve was drawn on
        self.params = params
        x = np.abs(ear[:, 0]).min()
        angle = lambda y, out: np.arctan2(x + out * size, -(y - self.ear_y))
        self.before = before = angle(np.percentile(ear[:, 1], 3), 0.012)
        behind = angle(np.percentile(ear[:, 1], 97), 0.004)
        mixed = person["ears"][person.quads]
        joint = np.unique(person.quads[mixed.any(1) & ~mixed.all(1)])    # where the ear grows out of the head: its rim stands off and higher
        over = self.crown[2] - rest[joint, 2].max() + 0.010
        burn = over + (self.crown[2] - ear_z + 0.008 * size - over) * params.sideburn * (.5 if params.style == "pixie" else 1.0 if params.style in ("crop", "buzz", "slick", *COILS, *haircut.SHORT) else 0.85 if params.style in TIED else 0.25)
        low = self.crown[2] - ear[:, 2].min()                            # the ear lobes
        self.low = low + 0.018 * size                                    # the nape ends a finger's width under them
        self.angles = np.array([0, .38, .67, .86, before - .36, before - .20, before - .06, before + .06, before + .20,
                                behind - .04, behind + .14, behind + .34, np.pi - .45, np.pi])
        self.depths = np.array([.046 * size, .049 * size, .052 * size, .070 * size, .079 * size, over + .45 * (burn - over), burn, burn, over,
                                over, low - .012 * size, low + .010 * size, self.low, self.low - .003 * size])
        self.noise = [Noise(rng, 3, w) for w in (.050, .021, .009, .0035)]
        self.lean = rng.normal(0, .0015)

    def __call__(self, p):
        x, y, z = p.T
        c = self.params
        angle = np.arctan2(np.abs(x - self.crown[0]), -(y - self.ear_y))
        front, nape = step(angle, 1.25, .75), step(angle, 1.95, 2.3)
        depth = np.interp(angle, self.angles, self.depths)
        tied = c.style in TIED
        depth = depth - front * (c.raised + 4.0 * tied * np.exp(-(angle / .50) ** 2)) * MM          # pulled back, the line itself shows
        clipped = 1.0 if c.style == "edged" else 0.0                     # a clipper draws the line: straight over the forehead, with corners
        corners, peak = 1.0, 1.0
        if c.style == "buzz":                                            # a line of its own: from round and even to clear corners
            corners, peak = 1 + c.own_line * (np.random.default_rng([int(c.seed), 62]).uniform((.05, -.6), (1.0, 1.0)) - 1)
        if clipped:
            depth += step(angle, .72, .47) * (self.depths[0] - np.interp(angle, self.angles, self.depths))
        depth = depth - corners * (.6 if tied else 1.0) * (1 - .75 * clipped) * c.recession * .021 * np.exp(-((angle - .60) / .17) ** 2)                 # the temples go back
        depth = depth + peak * (.35 + c.recession) * .0035 * (1 - clipped) * np.exp(-(angle / .20) ** 2)                # a slight peak in the middle
        depth = depth + self.lean * np.sign(x - self.crown[0]) * front
        q = np.column_stack([x, y, z * .35])
        depth = depth + (1 - .93 * clipped) * c.ragged * (1 + 1.2 * nape) * sum(a * n(q) for a, n in zip((.0016, .0016, .0013, .0007), self.noise))
        return z - (self.crown[2] - depth), front, np.exp(-((angle - self.before + .06) / .16) ** 2), nape


# ---------------------------------------------------------------- shapes
def _comb(rng, skin: _Skin, root, normal, direction, length, lift, bend, steps, wobble=.045, spread=.13):
    """Hairs along the skin: ``direction`` in rest axes, ``lift`` off the skin at the root, ``bend`` back toward it."""
    n = len(root)
    d = unit(direction @ skin.turn)
    d = unit(d - normal * (d * normal).sum(1, keepdims=True))
    d = unit(d + np.cross(normal, d) * rng.normal(0, spread, (n, 1)))
    side = unit(np.cross(normal, d))
    t = np.linspace(0, 1, steps)[None, :, None]
    lift, bend = (np.broadcast_to(a, n)[:, None, None] for a in (lift, bend))
    path = d[:, None] * t + normal[:, None] * lift * (t - bend * t * t) + side[:, None] * wobble * rng.normal(0, 1, (n, 1, 1)) * t * t * 2
    path /= np.maximum(np.linalg.norm(np.diff(path, axis=1), axis=2).sum(1), 1e-6)[:, None, None]
    return root[:, None] - normal[:, None] * .0002 + path * np.broadcast_to(length, n)[:, None, None]


def _gather(points, root, rng, size, pull, reach=None):
    """Lean the hairs of a tuft (about ``size`` of them) toward the tip of one of them."""
    n = len(root)
    if n < 20 or pull <= 0:
        return points
    lead = rng.choice(n, max(2, n // size), replace=False)
    far, i = Nearest(root[lead])(root, within=reach if reach is not None else np.inf)
    k = lead[i[:, 0]]
    t = np.linspace(0, 1, points.shape[1])[None, :, None]
    target = points[k] + (root - root[k])[:, None] * (1 - t * .8)        # the same shape, drawing in
    f = (pull * rng.uniform(.3, 1.4, n))[:, None, None] * t ** 1.3
    mid = points.shape[1] // (2 if points.shape[1] < 40 else 7)          # long hair of both sides points down further on
    way = unit(points[:, mid] - root)
    f = f * step((way * way[k]).sum(1), .5, .85)[:, None, None]          # never across a parting: that way lies the head
    if reach is not None:
        f = f * (far[:, 0] < reach)[:, None, None]
    return points + (target - points) * np.clip(f, 0, .95)


def _crop(rng, skin, line, params, root, normal, p, inside, front, nape):
    crown, n = line.crown, len(p)
    dx, dy = p[:, 0] - crown[0] - .012, p[:, 1] - line.ear_y - .023      # from the whorl
    away = np.hypot(dx, dy)
    ripple = Noise(rng, 2, .030)(p[:, :2]) * .16 + Noise(rng, 2, .012)(p[:, :2]) * .10
    twist = .18 + 1.9 * np.exp(-(away / .032) ** 2) + ripple
    whorl = unit(np.column_stack((dx - twist * dy, dy + twist * dx - .004, -away * .75)))
    eye = np.exp(-(away / .014) ** 2)                                    # hairs stand and cross in the middle of the whorl, or it looks bald
    whorl = unit(whorl + eye[:, None] * rng.normal(0, .4 if params.style == "buzz" else .9, (n, 3)))
    top = step(p[:, 1] - line.ear_y, .010, -.060) * step(np.abs(p[:, 0] - crown[0]), .072, .040)
    swept = unit(np.column_stack((.95 * params.sweep + ripple, -.35 + ripple * .8, np.full(n, .35))))
    if params.style == "buzz":                                           # evenly forward, or the top looks blotched
        swept = unit(np.column_stack((.45 * ripple, np.full(n, -.9), np.full(n, .1))))
    w = top[:, None]
    direction = unit(whorl * (1 - w) + swept * w + nape[:, None] * step(crown[2] - p[:, 2], .075, .125)[:, None] * [0, 0, -1.6])
    edge = step(inside, -.002, .014)
    depth = (crown[2] - p[:, 2]) / line.size
    # one even taper from the top to over the ears, a second one down the nape
    share = params.sides + (1 - params.sides) * step(depth, .112, .012)
    share = share * (1 - nape * (1 - params.nape / params.sides) * step(depth, .070, line.low / line.size - .010))
    length = params.length * MM * share * (.45 + .55 * edge) * rng.uniform(.70, 1.18, n) * (1 + .12 * Noise(rng, 3, .02)(p))
    lift = .40 + .85 * w[:, 0] * (.55 + .45 * edge) + .3 * eye + rng.normal(0, .10, n)
    bend = .48
    if params.texture > 0:
        rough = params.texture * step(depth, .070, .025)
        way = np.column_stack([Noise(rng, 3, .011)(p) for _ in range(3)]) + .5 * np.column_stack([Noise(rng, 3, .004)(p) for _ in range(3)])
        direction = unit(direction + .55 * rough[:, None] * way)
        lift, bend = lift + rough * (.8 + .4 * Noise(rng, 3, .010)(p)), .48 - .25 * rough
        length = length * (1 + .28 * rough * Noise(rng, 3, .007)(p))
    if params.style == "buzz":                                           # too short to lie down: they stand, and lean the way they would grow
        lift, bend = 1.15 + .25 * w[:, 0] + rng.normal(0, .22, n), .22
    points = _comb(rng, skin, root, normal, direction, length, lift, bend, 9, spread=.30 if params.style == "buzz" else .16)
    if params.texture > 0:
        points = _gather(points, root, rng, 60, .75 * params.texture, reach=.009)
    return _gather(points, root, rng, 14, params.tufts, reach=.006)


class _Part:
    """The parting of a bob: a wavering line from the forehead to just behind the crown, from which the hair lies away."""

    def __init__(self, rng, line: Hairline, params: HairParams):
        self.x, self.end = line.crown[0] + params.part * MM, line.crown[1] + .012
        self.wander, self.jag = Noise(rng, 1, .035), Noise(rng, 1, .008)
        self.sway, self.tight = (.0012, .0040) if params.classic else (.0006, .0018)      # how far it wavers, how close the extra roots stand

    def beside(self, p):
        """Meters to the left of the line."""
        return p[:, 0] - self.x - self.sway * self.wander(p[:, 1:2]) - .25 * self.sway * self.jag(p[:, 1:2])

    def away(self, p, side):
        """The way the hair lies, seen from above: to its side beside the line, all round behind its end."""
        x, y = np.abs(self.beside(p)) * side, np.maximum(p[:, 1] - self.end, 0)
        flat = unit(np.column_stack([x + .004 * side, 1.15 * y]))
        return flat, step(p[:, 1] - self.end, .0, .035)

    def near(self, p):
        """How many more roots than elsewhere: many on the line and at its end, a few up to 4 cm beside it, where no hair
        from further up helps to cover the scalp."""
        gap = np.hypot(self.beside(p), 0.5 * np.maximum(p[:, 1] - self.end, 0))
        return .8 * np.exp(-(gap / self.tight) ** 2) + .2 * np.exp(-(gap / .024) ** 2)


def _upright(skin):
    """The posed body seen from the upright head, so that hair meets the shoulders where they are, and which way is down there."""
    head = skin.person["forehead_region"]
    return (skin.v - skin.v[head].mean(0)) @ skin.turn.T + skin.rest[head].mean(0), skin.turn @ np.array([0.0, 0.0, -1.0])


class _Depth:
    """How far places are off the skin, and which way is out, from a grid of 12 mm: for many hairs over wide shoulders."""

    def __init__(self, points, out, low, high, step=.012):
        pick = np.unique(np.floor(points / .012), axis=0, return_index=True)[1]
        points, out = points[pick], out[pick]
        self.low, self.step, self.size = np.asarray(low, float), step, np.ceil((np.asarray(high) - low) / step).astype(int) + 1
        at = self.low + step * np.stack(np.meshgrid(*map(np.arange, self.size), indexing="ij"), -1).reshape(-1, 3)
        far, i = Nearest(points)(at, 3, within=.070)
        w = np.where(np.isfinite(far), 1 / (far + .002) ** 2, 0)
        i = np.where(np.isfinite(far), i, 0)
        total = np.maximum(w.sum(1), 1e-9)
        gap = np.where(w.sum(1) > 0, (((at[:, None] - points[i]) * out[i]).sum(2) * w).sum(1) / total, 1.0)
        self.field = np.column_stack([gap, (out[i] * w[..., None]).sum(1) / total[:, None]])

    def __call__(self, q):
        x = np.clip((q - self.low) / self.step, 0, self.size - 1.001)
        i = x.astype(int)
        f = x - i
        got = 0
        for corner in np.ndindex(2, 2, 2):
            j = i + corner
            w = np.prod(np.where(corner, f, 1 - f), axis=1)
            got = got + w[:, None] * self.field[(j[:, 0] * self.size[1] + j[:, 1]) * self.size[2] + j[:, 2]]
        return got[:, 0], unit(got[:, 1:] + 1e-12)


def _bob(rng, skin, line, part, params, root, normal, p):
    """Some 2500 guides grow step by step away from the parting, turn into the fall of gravity and are held off the head, ears
    and neck; every hair then follows the three guides nearest to it that lie its way."""
    person, turn, crown, vol = skin.person, skin.turn, line.crown, params.volume
    chin = skin.rest[person["chin_region"], 2].min()
    long = params.style == "long"
    bottom = chin - params.long * MM if long else chin + params.fall * MM
    body, fall = _upright(skin) if long else (skin.rest, np.array([0.0, 0.0, -1.0]))
    solid = np.flatnonzero(person["skin"] & ~person["mouth_sock"] & ~person["eye_sockets"] & (body[:, 2] > bottom - .16) & (np.abs(body[:, 0]) < .26))
    solid = solid[np.unique(np.floor(body[solid] / .005), axis=0, return_index=True)[1]]    # evenly, a point every 5 mm
    out = vertex_normals(body, person.quads[person.faces("skin")])[solid]
    near, solid = Nearest(body[solid]), body[solid]

    m = min(2500, len(root))
    P0, N0 = p[:m], unit(normal[:m] @ turn.T)                            # hairs come in random order: the first are as good as any
    side = np.where(part.beside(P0) > 0, 1.0, -1.0)
    flat, behind = part.away(P0, side)
    front = step(P0[:, 1] - line.ear_y, .005, -.055)
    high = step(crown[2] - P0[:, 2], .115, .015)                         # 1 at the top: these lie over the others
    d = np.column_stack([flat[:, 0], flat[:, 1] + .30 * front * high, -.25 - .55 * (1 - high)])
    d = unit(d - N0 * (d * N0).sum(1, keepdims=True))
    d = unit(d + N0 * (.24 + .28 * high * vol)[:, None])
    h = .006
    n = 50 + (int((params.long + params.fall) * MM / h * 1.25) if long else 0)
    X, path = P0.copy(), [P0.copy()]
    alive, end = np.ones(m, bool), np.full(m, n)
    # the ends: a soft uneven line, longer at the front than at the nape
    drop = bottom + .012 * behind + .0125 * Noise(rng, 3, .030)(P0) + .0080 * Noise(rng, 3, .012)(P0) + rng.normal(0, .004, m)
    middle = body[person["chin_region"], 0].mean()
    if long:                                                             # hair from the front of the head falls over the chest, the rest behind the shoulders
        lock = Noise(rng, 3, .022)
        falls_ahead = lambda q: q[:, 1] - line.ear_y + .012 * lock(q) < -.040
        ahead = falls_ahead(P0)
        beside = np.flatnonzero((np.abs(np.abs(body[:, 0] - middle) - .085) < .012) & person["skin"] & (body[:, 2] < chin) & (body[:, 2] > chin - .16))
        ridge = body[beside[body[beside, 2].argsort()[-12:]]].mean(0)    # the top of the shoulder beside the neck
        about = np.r_[solid[solid[:, 2] > bottom - .06], p[:1]]
        depth = _Depth(solid, out, [about[:, 0].min() - .01, about[:, 1].min() - .02, bottom - .06], [about[:, 0].max() + .01, about[:, 1].max() + .02, chin + .04])
        reach = np.where(ahead, .064, .078) + .012 * Noise(rng, 3, .03)(P0)
        drop += np.where(ahead, .035, .055 * np.clip(np.abs(P0[:, 0] - middle) / .07, 0, 1) ** 2 - .035)      # longest in the middle of the back
    for k in range(1, n + 1):
        g = min(.05 + .022 * k, .30)
        pull = np.tile(fall, (m, 1))
        pull[:, 1] += .75 * step(X[:, 1] - line.ear_y, -.030, -.060)     # keeps the face clear
        if long:                                                         # over the ears it goes back, and lies behind the shoulders or before them
            low = step(X[:, 2], chin + .045, chin - .005)
            over = np.where(ahead, X[:, 1] - ridge[1] + .035, ridge[1] + .030 - X[:, 1])
            pull[:, 1] += 1.5 * low * np.clip(over / .03, 0, 1) * np.where(ahead, -1, 1)
            off = X[:, 0] - middle
            pull[:, 0] += low * ahead * side * np.clip((.046 - off * side) / .02, 0, 1.2)      # two locks, and the throat between them
            pull[:, 0] -= low * np.sign(off) * np.clip((np.abs(off) - reach * (1 - .25 * step(X[:, 2], ridge[2], bottom))) / .03, 0, 1.2)
        else:
            pull[:, 0] -= side * .28 * step(X[:, 2], bottom + .06, bottom)   # the ends turn in under the jaw
        d = unit(d * (1 - g) + pull * g)
        Y = X + d * h
        clear = .0015 + step(k, 0, 9) * (.002 + .010 * high * vol) * (1 - .55 * step(X[:, 2], bottom + .055, bottom))
        gap, way = np.ones(m), np.zeros((m, 3))
        low = X[:, 2] < chin - .02 if long else np.zeros(m, bool)
        ask = np.flatnonzero(alive & ~low)
        far, i = near(Y[ask], 3, within=.016)
        gap[ask] = np.where(np.isfinite(far[:, 2]), ((Y[ask, None] - solid[i]) * out[i]).sum(2).mean(1), 1.0)
        way[ask] = out[i].mean(1)
        if low.any():
            gap[low], way[low] = depth(Y[low])
        push = np.where(gap < clear, clear - gap, 0.0) * .7
        Y = Y + unit(way + 1e-12) * push[:, None]
        d = unit(.5 * d + .5 * unit(Y - X))
        X = np.where(alive[:, None], Y, X)
        gone = alive & (X[:, 2] < drop)
        end[gone] = k
        alive &= ~gone
        path.append(X.copy())
    G = np.stack(path, 1)
    steps = 48 if long else 26
    at = np.linspace(0, 1, steps)[None] * end[:, None]
    i, row = np.minimum(at.astype(int), n - 1), np.arange(m)[:, None]
    part_of = (at - i)[..., None]
    legs = np.diff(G[row, i] * (1 - part_of) + G[row, i + 1] * part_of, axis=1)

    def key(q, side):                                                    # the two sides of the parting lie far apart
        apart = .4 * falls_ahead(q) if long else 0.0                     # and so do hairs that fall before and behind the shoulder
        return np.column_stack([q[:, 0] + side * .3 * step(q[:, 1] - part.end, .020, .0), q[:, 1], q[:, 2] + apart])

    def mean(i, w):                                                      # directions and lengths apart, or hairs lying opposite ways cancel
        way = (unit(legs)[i] * w[..., None, None]).sum(1)
        return unit(way) * (np.linalg.norm(legs, axis=2)[i] * w[..., None]).sum(1)[..., None]

    guides = Nearest(key(P0, side))
    guides.cell = .012                                                   # from the size of the key it would come out too wide, and slow
    lie = unit(np.column_stack([flat, np.full(m, -.2)]))
    agree = lambda own, i: np.clip((own[:, None] * lie[i]).sum(2), 0, 1) ** 3 + 1e-3
    _, i = guides(key(P0, side), 9)
    w = agree(lie, i)
    legs = .3 * legs + .7 * mean(i, w / w.sum(1, keepdims=True))         # neighbors agree
    count = len(p)
    mine = np.where(part.beside(p) + rng.normal(0, .0024, count) > 0, 1.0, -1.0)                # a few hairs cross
    far, i = guides(key(p, mine), 4)
    w = agree(unit(np.column_stack([part.away(p, mine)[0], np.full(count, -.2)])), i) / (far + .002)
    path = np.concatenate([np.zeros((count, 1, 3)), mean(i, w / w.sum(1, keepdims=True)).cumsum(1)], 1)
    for _ in range(2):
        path[:, 1:-1] = .5 * path[:, 1:-1] + .25 * (path[:, :-2] + path[:, 2:])
    t = np.linspace(0, 1, steps)
    short = np.clip(rng.exponential(.13 if long else .17, count) + .10 * np.clip(Noise(rng, 3, .010)(p), 0, 2), 0, .55) * params.layers
    at = t[None] * (1 - np.clip(short, 0, .7))[:, None] * (steps - 1)    # cut off along the hair: a smaller copy of it would run through the head
    i = np.minimum(at.astype(int), steps - 2)
    row, f = np.arange(count)[:, None], (at - i)[..., None]
    path = path[row, i] * (1 - f) + path[row, i + 1] * f
    q = key(p, mine)
    tame = np.clip(np.linalg.norm(np.diff(path, axis=1), axis=2).sum(1) / .070, .08, 1)[:, None]                 # short hair cannot wander far
    for size, amp in ((.034, .0075), (.012, .0048), (.005, .0022)):      # locks wander together, more toward the ends
        for a in range(3):
            phase, strength = Noise(rng, 3, size)(q), Noise(rng, 3, size)(q)
            path[:, :, a] += tame * params.wave * amp * strength[:, None] * t ** 1.3 * np.sin(t * (13 if long else 5.5) + 3 * phase[:, None])
    path += tame[..., None] * rng.normal(0, .0016, (count, 1, 3)) * t[:, None]
    early = t / .14 * np.exp(1 - t / .14)                                # near the scalp hairs cross each other, or they look combed with a rake
    path += tame[..., None] * rng.normal(0, .0011, (count, 1, 3)) * early[:, None] * np.clip(rng.exponential(.9, count), 0, 2)[:, None, None]
    turn_in = .013 * params.bend * step(t, .72, 1.0) ** 1.5 * (.7 + .5 * Noise(rng, 3, .03)(q))[:, None]
    behind = part.away(p, mine)[1][:, None]
    turn_in = turn_in * (0 if long else tame)
    path[:, :, 0] -= mine[:, None] * turn_in * (1 - behind)
    path[:, :, 1] -= turn_in * behind
    loose = rng.random(count) < .035
    path[loose] += (tame[..., None] * rng.normal(0, .009, (count, 1, 3)) * t[:, None] ** 1.5)[loose]
    # what still lies in the skin comes out, by what is missing at a few places along the hair
    knots = np.r_[np.arange(2, steps - 1, 3), steps - 1] if long else np.arange(2, steps, 6)
    j = np.clip(np.searchsorted(knots, np.arange(steps), side="right") - 1, 0, len(knots) - 2)
    f = np.clip((np.arange(steps) - knots[j]) / (knots[j + 1] - knots[j]), 0, 1)[None, :, None]

    def come_out(path, reach, over=.0015):
        spots = (p[:, None] + path[:, knots]).reshape(-1, 3)
        ask = np.flatnonzero(spots[:, 2] > chin - .01) if long else np.arange(len(spots))        # below that, the shoulders are minded apart
        # many hairs pass the same few millimeters: one search for each cell of 4 mm, the distance itself for each place
        cell = np.floor((spots[ask] - solid.min(0) + .05) / .004).astype(np.int64)
        cell = np.clip(cell, 0, 2047)
        _, first, same = np.unique((cell[:, 0] * 2048 + cell[:, 1]) * 2048 + cell[:, 2], return_index=True, return_inverse=True)
        far, i = near((cell[first] + .5) * .004 + solid.min(0) - .05, within=reach + .0035)
        found = np.isfinite(far[:, 0])[same.ravel()]
        ask, i = ask[found], i[same.ravel()[found], 0]
        gap = ((spots[ask] - solid[i]) * out[i]).sum(1)
        push = np.zeros_like(spots)
        push[ask] = out[i] * np.maximum(over - gap, 0)[:, None]
        push = push.reshape(count, -1, 3)
        return path + (push[:, j] * (1 - f) + push[:, j + 1] * f) * (np.arange(steps) > 0)[None, :, None]

    path = come_out(path, .010)
    if long:                                                             # shoulders are wide: neighbors on both sides of one lead through it
        over = .002 + .008 * rng.random(count) ** 1.5

        def lie_on(path):                                                # only below the chin: the head was minded above
            spots = p[:, None] + path[:, knots]
            hair, place = np.nonzero(spots[..., 2] < chin + .035)
            low = spots[hair, place]
            gap, way = depth(low)
            push = np.zeros_like(spots)
            push[hair, place] = way * (np.clip(over[hair] - gap, 0, .06) * step(low[:, 2], chin + .035, chin + .010))[:, None]
            return path + push[:, j] * (1 - f) + push[:, j + 1] * f

        # nearly all that wandered over the throat goes back to its lock
        place = p[:, None] + path
        lack = np.clip(.046 - (place[..., 0] - middle) * mine[:, None], 0, .09) * step(place[..., 2], chin + .030, chin - .015)
        path[..., 0] += lack * (mine * falls_ahead(p) * np.where(rng.random(count) < .04, 0, rng.uniform(.75, 1.0, count)))[:, None]
        neck = body[person["skin"] & (np.abs(body[:, 2] - chin + .005) < .012) & (np.abs(body[:, 0] - middle) < .075) & (body[:, 1] > line.ear_y - .03)]
        half, back = np.abs(neck[:, 0] - middle).max() + .004, neck[:, 1].max() + .003
        round_ = line.ear_y + (back - line.ear_y) * np.sqrt(np.clip(1 - ((place[..., 0] - middle) / half) ** 2, 0, 1))
        lack = np.where(np.abs(place[..., 0] - middle) < half, np.clip(round_ - place[..., 1], 0, .15), 0) * step(place[..., 2], chin + .040, chin - .010)
        path[..., 1] += lack * (~falls_ahead(p))[:, None]                 # and what cut through the neck, behind it
        for _ in range(3):
            path = lie_on(path)
            path[:, 2:-1] = .5 * path[:, 2:-1] + .25 * (path[:, 1:-2] + path[:, 3:])
    points = (root - normal * .0002)[:, None] + path @ turn
    for size, pull, reach in ((900, .55, .040), (150, .60, .018), (20, .50, .007)) if long else ((500, .36, .030), (90, .60, .014), (16, .55, .006)):    # locks, strands, wisps
        points = _gather(points, root, rng, size, pull * params.tufts / .45, reach)
    if long:
        start = (root - normal * .0002)[:, None]
        points = start + lie_on((points - start) @ turn.T) @ turn
    return points


def _skull(skin, line):
    """The middle of the head, and a function that says how far the skin is from there in any direction."""
    person = skin.person
    ok = person["skin"] & ~person["ears"] & ~person["mouth_sock"] & ~person["eye_sockets"] & person["head"] & (skin.rest[:, 2] > line.crown[2] - 1.08 * line.low)       # no further, or the shoulders count
    middle = np.array([line.crown[0], line.ear_y + .018, line.crown[2] - .088 * line.size])
    ray = unit(skin.rest[ok] - middle)
    size = np.linalg.norm(skin.rest[ok] - middle, axis=1)
    # how far the skin is from the middle in every direction, as a map with its poles at the ears
    tall, wide = np.linspace(-np.pi / 2, np.pi / 2, 91), np.linspace(-np.pi, np.pi, 181)
    lat, lon = (g.ravel() for g in np.meshgrid(tall, wide, indexing="ij"))
    far, i = Nearest(ray)(np.column_stack([np.sin(lat), np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon)]), 4)
    w = 1 / (far + .01) ** 2
    skull = ((size[i] * w).sum(1) / w.sum(1)).reshape(91, 181)

    def surface(d):
        u = np.clip((np.arcsin(np.clip(d[..., 0], -1, 1)) / np.pi + .5) * 90, 0, 89.999)
        v = np.clip((np.arctan2(d[..., 2], d[..., 1]) / np.pi / 2 + .5) * 180, 0, 179.999)
        i, k = u.astype(int), v.astype(int)
        f, g = u - i, v - k
        return (skull[i, k] * (1 - g) + skull[i, k + 1] * g) * (1 - f) + (skull[i + 1, k] * (1 - g) + skull[i + 1, k + 1] * g) * f

    return middle, surface


def _tied(rng, skin, line, params, root, normal, p):
    """Hair combed over the skull to a band behind it, and from there a tail that falls, or a knot wound around it.

    On the way every hair keeps its direction from the middle of the head turning toward the band, and lies as high over the skin as
    others lie under it. In the tail each has its own place in the round bundle."""
    person, count = skin.person, len(p)
    body, fall = _upright(skin)
    middle, surface = _skull(skin, line)
    slick = params.style == "slick"
    up = -.42 + 1.05 * params.tie
    band = unit(np.array([0.0, np.cos(up), np.sin(up)]))
    knot = middle + band * (surface(band[None])[0] + .007 + .004 * params.relaxed)
    a = unit(p - middle)
    if slick:                                                            # over the top to the back of the head, and from there down the nape
        up = -.30 - .85 * step(p[:, 1] - line.ear_y, -.015, .055)
        band = np.column_stack([np.zeros(count), np.cos(up), np.sin(up)])
    angle = np.arccos(np.clip((a * band).sum(1), -1, 1))
    steps = 22
    t = np.linspace(0, 1, steps)
    # combed back first, then in to the band: the way there is bent upward for the hair of the sides and the nape
    s = t[None] ** .92
    if slick:                                                            # not tied: it goes that way as far as it reaches
        s = t[None] * np.clip(rng.uniform(.80, 1.08, count) * (.045 + .060 * step(p[:, 2], line.crown[2] - .12, line.crown[2] - .03)) / (np.maximum(angle, .1) * .095), 0, .96)[:, None]
    turn = np.sin(np.maximum(angle, 1e-3))[:, None]
    d = unit((np.sin((1 - s) * angle[:, None]) / turn)[..., None] * a[:, None] + (np.sin(s * angle[:, None]) / turn)[..., None] * np.atleast_2d(band)[:, None])
    lie = rng.uniform(0, 1, count)                                        # deep or on top
    # the further a hair has come, the more others lie under it: 3 mm soon behind the line, up to 8 over the crown
    gone = angle[:, None] * s * .095
    high = .0006 + (.0012 + (.0045 + .0040 * params.volume) * (1 - np.exp(-gone / .024)) * (.40 + .60 * lie[:, None]))
    high = .0006 + (high - .0006) * step(gone, 0, .010)
    # the comb leaves ridges, which run along with the hair
    north = unit(np.column_stack([a[:, 0], a[:, 2] - (a * band).sum(1) * np.broadcast_to(band, a.shape)[:, 2]]))
    ridges = sum(amp * Noise(rng, 2, wide)(north) for wide, amp in ((.30, .0003 + .0009 * params.relaxed * (not slick)), (.12, .0001 + .0005 * params.relaxed * (not slick))))
    high = high + (ridges * (.4 + .6 * lie))[:, None] * step(gone, .004, .030) * (1 - .7 * step(t, .8, 1))
    ease = 0.0 if slick else params.relaxed                               # not combed tight: it lifts over the crown and sags a little at the sides
    puff = (.003 + .010 * ease) * params.volume * step(p[:, 2], line.crown[2] - .07, line.crown[2] - .01)[:, None] * np.sin(np.pi * t)
    puff = puff + .006 * ease * (.4 + .6 * lie * step(np.abs(a[:, 0]), .5, .9))[:, None] * np.sin(np.pi * t)
    puff += .008 * ease * step(np.abs(a[:, 0]), .65, .9)[:, None] * step(t, 0, .10) * step(t, .4, .15)  # up over the ear
    path = middle + d * (surface(d) + high + puff)[..., None]
    path += (p - path[:, 0])[:, None] * (1 - step(t, 0, .25))[None, :, None]                      # from its own root
    ripple = Noise(rng, 3, .012)(p)[:, None] * .0004 + Noise(rng, 3, .004)(p)[:, None] * .0004
    side = unit(np.cross(d, np.atleast_2d(band)[:, None]) + 1e-9)
    path += side * (ripple * np.sin(np.pi * t))[..., None]
    if slick:
        path[:, 1:] += rng.normal(0, .0007, (count, 1, 3)) * t[None, 1:, None]
        path[:, 0] = p
        points = root[:, None] + (path - p[:, None]) @ skin.turn
        for much, pull, reach in ((150, .12, .014), (16, .42, .005)):    # wet strands
            points = _gather(points, root, rng, much, pull * params.tufts / .45, reach)
        return points
    # its place in the band
    away = unit(np.column_stack([a[:, 0], a[:, 2] - (a @ band) * band[2]]))
    r = .0085 * np.sqrt(lie)
    across, over = np.array([1.0, 0, 0]), unit(np.cross([1.0, 0, 0], band))
    facing = np.sign(over[2])
    over = over * facing
    spot = r[:, None] * away + rng.normal(0, .0012, (count, 2))
    at_band = knot + spot[:, :1] * across + spot[:, 1:] * over
    path += (at_band - path[:, -1])[:, None] * step(t, .55, 1.0)[None, :, None]
    more = TAIL_STEPS if params.style == "ponytail" else 46
    u = np.linspace(0, 1, more + 1)[1:]
    if params.style == "ponytail":
        length = params.long * MM * rng.uniform(.72, 1.05, count) * (1 + .08 * Noise(rng, 2, .004)(spot))
        # one middle line for the whole tail, held off the neck and the back
        h = .006
        axis, way, X = [knot], band * .9 + fall * .1, knot.copy()
        near_all = person["skin"] & (body[:, 2] > knot[2] - 1.4 * params.long * MM - .05) & (np.abs(body[:, 0]) < .12) & ~person["ears"]
        hull, out = body[near_all], vertex_normals(body, person.quads[person.faces("skin")])[near_all]
        for k in range(int(1.15 * params.long * MM / h) + 2):
            way = unit(way * (1 - min(.10 + .02 * k, .34)) + fall * min(.10 + .02 * k, .34))
            Y = X + way * h
            i = np.linalg.norm(hull - Y, axis=1).argmin()
            lack = .016 - (Y - hull[i]) @ out[i]
            if lack > 0:
                Y = Y + out[i] * lack
                way = unit(Y - X)
            X = Y
            axis.append(X)
        axis = np.array(axis)
        for _ in range(4):
            axis[1:-1] = .5 * axis[1:-1] + .25 * (axis[:-2] + axis[2:])
        q = np.clip(u[None] * length[:, None] / h, 0, len(axis) - 1.001)
        i = q.astype(int)
        line_at = axis[i] * (1 - (q - i))[..., None] + axis[i + 1] * (q - i)[..., None]
        along = unit(axis[i + 1] - axis[i])
        back = unit(np.cross(np.broadcast_to(across, along.shape), along)) * facing      # turns with the tail and never flips
        full = (1 + .45 * ease * step(u, .02, .25)) * (1 + 1.35 * step(u, 0, .30) - .75 * step(u, .55, 1.0))
        tail = line_at + (spot[:, :1] * full)[..., None] * across * 1.15 + (spot[:, 1:] * full)[..., None] * back
        for wide, amp in ((.0045, .0065), (.0016, .0035)):
            phase, strength = Noise(rng, 2, wide)(spot), Noise(rng, 2, wide)(spot)
            for axis_of in (across, np.array([0, 1.0, 0])):
                tail += (params.wave * (1 + 1.2 * ease) * amp * strength[:, None] * u ** 1.2 * np.sin(u * 8 + 3 * phase[:, None]))[..., None] * axis_of
        tail += rng.normal(0, .0022, (count, 1, 3)) * u[None, :, None]
    else:                                                                # wound around the band in a flat round knot
        big, small = .0185 * params.density ** .3, .0125 * params.density ** .3
        big = big * np.where(rng.random(count) < .30, rng.uniform(.15, .6, count), 1.0)[:, None]     # some of it fills the middle
        begin, wound = np.arctan2(away[:, 1], away[:, 0]), rng.uniform(1.1, 1.9, count)
        big = big * (1 + .45 * ease * Noise(rng, 2, .5)(away)[:, None]) + .006 * ease
        turnings = begin[:, None] + 2 * np.pi * wound[:, None] * u
        twist = np.arctan2(spot[:, 1], spot[:, 0])[:, None] + 1.6 * turnings * .5
        deep = small * np.sqrt(np.clip(.25 + .75 * lie, 0, 1))[:, None] * (1 + .10 * np.sin(turnings * 2 + 1) + .55 * ease * np.sin(turnings * 1.5 + 4 * Noise(rng, 2, .5)(away)[:, None]))
        ring = np.cos(turnings)[..., None] * across + np.sin(turnings)[..., None] * over
        tail = knot + band * .012 + ring * (big + deep * np.cos(twist))[..., None] + band * (deep * np.sin(twist))[..., None]
        tail = at_band[:, None] + (tail - at_band[:, None]) * step(u, 0, .16)[None, :, None]
        tail += rng.normal(0, .0008, (count, 1, 3)) * u[None, :, None]
    path = np.concatenate([path, tail], 1)
    loose = rng.random(count) < .012 + .030 * ease                                      # a few hairs come free
    # The band holds even the wisps that lift clear of the head.
    stray = rng.normal(0, .006 + .006 * ease, (loose.sum(), 1, 3))
    stray *= (.35 + .65 * step(p[loose, 2], line.crown[2] - .14, line.crown[2] - .08))[:, None, None]
    outward = d[loose, steps // 2, None]
    stray -= outward * np.minimum((stray * outward).sum(2, keepdims=True), 0)
    path[loose, :steps] += stray * np.sin(np.pi * t)[None, :, None]
    path[:, 0] = p
    points = root[:, None] + (path - p[:, None]) @ skin.turn
    head = points[:, :steps - 4]
    for much, pull, reach in ((120, .05, .012), (12, .25, .004)):
        head = _gather(head, root, rng, much, pull * params.tufts / .45, reach)
    points[:, 1:steps - 4] += (head[:, 1:] - points[:, 1:steps - 4]) * (1 - step(np.arange(1, steps - 4), steps - 12, steps - 5))[None, :, None]
    return points


def _fringe(rng, skin, line, params, points, root, normal, p, front):
    """The hair just behind the line falls over the forehead: up from the root, over, and down to an uneven end."""
    person, rest = skin.person, skin.rest
    middle, surface = _skull(skin, line)
    brows = _brow_lines(skin, params, fringe=True)
    top = line(np.array([[line.crown[0], line.ear_y - .10, line.crown[2]]]))[0][0]
    line_z = line.crown[2] - top                                         # height of the hairline in the middle
    x = p[:, 0] - line.crown[0]
    behind = p[:, 1] - np.percentile(p[front > .9, 1], 2) if (front > .9).any() else np.zeros(len(p))
    wide, deep = .056 * line.size, .042 * line.size
    share = step(np.abs(x) + .006 * Noise(rng, 3, .010)(p), wide + .006, wide - .010) * step(behind + .005 * Noise(rng, 3, .010)(p), deep, deep - .012) * front
    pick = np.flatnonzero(rng.random(len(p)) < share)
    if not len(pick):
        return points
    n, q = len(pick), p[pick]
    lock, strand = Noise(rng, 3, .013)(q), Noise(rng, 3, .005)(q)
    t = np.linspace(0, 1, points.shape[1])
    # where it ends: at the brows for 1, halfway up the forehead for less; a little to one side
    brow = np.zeros(n)
    for sign, (inner, outer, ridge) in brows.items():                    # those of this face, wherever they were put
        near = x[pick] * sign >= 0
        brow[near] = np.polyval(ridge, np.clip((q[near, 0] * sign - inner) / (outer - inner), 0, .8))
    low = line_z + (brow + .004 - line_z) * (.35 + .65 * params.fringe)
    end_z = low + .0055 * lock + .0035 * strand + rng.normal(0, .0025, n) + rng.exponential(.006, n)
    end_x = x[pick] * 1.05 + .005 * params.sweep + .006 * lock + .004 * strand + rng.normal(0, .0015, n)
    front_y = -np.sqrt(np.maximum(.098 ** 2 - end_x ** 2, 1e-5)) * line.size
    a = unit(q - middle)
    b = unit(np.column_stack([end_x, front_y + line.ear_y - middle[1], end_z - middle[2]]))
    turn = np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None]
    s = t[None] ** 1.15
    d = unit(np.sin((1 - s) * turn)[..., None] * a[:, None] + np.sin(s * turn)[..., None] * b[:, None])
    order = np.clip(behind[pick] / deep, 0, 1)                           # from further back it lies on top
    high = .0010 + (.0035 + .0060 * order + .0030 * rng.random(n))[:, None] * np.sin(np.pi * np.minimum(t * 1.25, 1) * .5) ** .8
    high = high - (.0030 + .0030 * order)[:, None] * step(t, .55, 1.0)   # the ends come back to the skin
    path = middle + d * (surface(d) + high)[..., None]
    path += (q - path[:, 0])[:, None] * (1 - step(t, 0, .30))[None, :, None]
    path[:, :, 0] += (.0035 * params.wave * Noise(rng, 3, .009)(q))[:, None] * np.sin(3.2 * t + 2 * lock[:, None]) * t
    path[:, 1:] += rng.normal(0, .0007, (n, 1, 3)) * t[None, 1:, None]
    new = root[pick, None] + (path - q[:, None]) @ skin.turn
    for much, pull, reach in ((130, .45, .012), (18, .55, .005)):
        new = _gather(new, root[pick], rng, much, pull * params.tufts / .45, reach)
    points[pick] = new
    return points


def _loose(rng, skin, line, params, points, root, normal, p, inside):
    """A few hairs that escaped the band: from the temples, before the ears and at the nape they hang in soft arcs."""
    away = np.abs(p[:, 0] - line.crown[0])
    temple = (inside < .016) & (p[:, 2] < line.crown[2] - .060 * line.size) & (p[:, 1] < line.ear_y - .012) & (away > .045 * line.size)
    nape = (inside < .010) & (p[:, 1] > line.ear_y + .03)
    temple &= (rng.random(len(p)) < .5) | (params.relaxed <= 0)          # never all of them, or the temple is bare
    pick = np.concatenate([rng.permutation(np.flatnonzero(which))[:int(rng.poisson(much * params.loose * min(params.density, 1)))]
                           for which, much in ((temple, 34 + 900 * params.relaxed), (nape, 10 + 25 * params.relaxed))])
    if not len(pick):
        return points
    n, t = len(pick), np.linspace(0, 1, points.shape[1])[None, :, None]
    lock = Noise(rng, 3, .012)(p[pick])
    out = unit(normal[pick] @ skin.turn.T)
    front = p[pick, 1] < line.ear_y + .02
    length = np.where(front, rng.uniform(.025, .085 + .075 * params.relaxed, n), rng.uniform(.015, .045, n)) * (1 + .3 * lock)
    down = np.column_stack([out[:, 0] * .03, np.where(front, .10 + .18 * lock, .10), np.full(n, -1.0)])
    back = np.column_stack([np.zeros(n), np.where(front, .9, .2), np.full(n, -.1)])
    path = length[:, None, None] * ((out[:, None] * .30 + back[:, None] * .5) * (t - .75 * t * t) + down[:, None] * (.35 * t + .65 * t * t))
    path += (length * .10 * rng.normal(0, 1, n))[:, None, None] * np.sin(t * 5 + rng.uniform(0, 6, (n, 1, 1))) * t * np.array([.4, 1, 0])
    path += out[:, None] * (.004 + .006 * params.relaxed * front[:, None, None]) * np.sin(np.pi * np.minimum(t * 1.5, 1) / 2)               # clear of the cheek
    if params.relaxed > 0 and n > 12:                                    # softly tied, they fall in a few thin locks and not one by one
        lead = rng.choice(n, max(4, n // 55), replace=False)
        far, index = Nearest(p[pick][lead])(p[pick])
        mine = np.where(far[:, 0] < .025, lead[index[:, 0]], np.arange(n))
        path += (path[mine] * (length / length[mine])[:, None, None] - path) * (.85 * min(1.5 * params.relaxed, 1)) * step(t, 0, .4)
    points[pick] = root[pick, None] + path @ skin.turn
    return points


def _coily(rng, skin, line, params, root, normal, p, inside):
    """Coils that stand off the head. Hairs come in small bundles that wind together; the ends are cut to a round shape."""
    count = len(p)
    middle = np.array([line.crown[0], line.ear_y + .012, line.crown[2] - .080 * line.size])
    n = unit(normal @ skin.turn.T)
    edge = step(inside, -.004, .022)
    if params.style == "edged":                                          # short, and shorter toward the ears and the nape
        above = p[:, 2] - line.crown[2] + .105 * line.size + .8 * np.maximum(p[:, 1] - line.ear_y - .01, 0)
        edge = (.16 - .10 * params.shaved + .84 * step(above, -.022, .072)) * .37
        edge *= .35 + .65 * step(inside, 0, .012)
    else:
        edge = .30 + .70 * edge
    stand = params.afro * MM * edge * (.82 + .18 * step(p[:, 2], line.crown[2] - .16, line.crown[2] - .03))
    lead = rng.choice(count, max(2, count // (22 if params.style == "coily" else 13)), replace=False)
    far, i = Nearest(p[lead])(p, 2)
    mine = lead[i[:, 0]]
    m = len(lead)
    of = i[:, 0]
    # the middle line of a bundle: off the skin, soon outward from the middle of the head, sagging a little
    q, up = p[lead], n[lead]
    outward = unit(unit(q - middle) + .35 * up + rng.normal(0, .16, (m, 3)))
    steps = 32 if params.style == "edged" else 84
    t = np.linspace(0, 1, steps)
    tall = stand[lead] * rng.uniform(.86, 1.06, m) * (1 + .05 * Noise(rng, 3, .03)(q))
    bend = rng.normal(0, .16, (m, 3))
    core = q[:, None] + tall[:, None, None] * (up[:, None] * (t - .5 * t * t)[None, :, None] * .7 + outward[:, None] * (.35 * t + .5 * t * t)[None, :, None]
                                               + bend[:, None] * (t * t)[None, :, None])
    axis = unit(np.gradient(core, axis=1))
    first = unit(np.cross(axis, unit(rng.normal(0, 1, (m, 1, 3)))))
    second = np.cross(axis, first)
    radius = params.coil * MM * rng.uniform(.70, 1.30, m)
    turns = tall / (radius * 1.55 + .0008)
    hand, begin = rng.choice([-1, 1], m), rng.uniform(0, 6.3, m)
    angle = begin[:, None] + hand[:, None] * 2 * np.pi * np.minimum(turns, steps / 7.5)[:, None] * t + .5 * np.sin(t * 7 + begin[:, None])
    r = radius[:, None] * step(t, 0, .10) * (1 + .22 * np.sin(t * 9 + 2 * begin[:, None]))
    if params.style == "edged":
        r *= np.minimum(tall[:, None] / .009, 1)
    coil = core + (r * np.cos(angle))[..., None] * first + (r * np.sin(angle))[..., None] * second
    own = rng.normal(0, 1, (count, 3)) * .00045 * np.where(rng.random(count) < .12, 4.0, 1.0)[:, None]
    if params.style == "edged":
        own *= step(stand[:, None], 0, .009)
    shift = rng.integers(-1, 2, count)
    k = np.clip(np.arange(steps)[None] + shift[:, None] * (np.arange(steps)[None] > 3), 0, steps - 1)
    near_lead = p - p[mine]
    pull = .72 if params.style == "coily" else .45 * step(stand[:, None], .002, .012)
    path = coil[of[:, None], k] + near_lead[:, None] * (1 - pull * step(t, 0, .35))[..., None] + own[:, None] * step(t, .02, .3)[None, :, None]
    path[:, 0] = p
    # cut at different lengths along the way
    short = np.clip(rng.exponential(.10, count), 0, .5)
    at = t[None] * (1 - short)[:, None] * (steps - 1)
    j = np.minimum(at.astype(int), steps - 2)
    f = (at - j)[..., None]
    row = np.arange(count)[:, None]
    path = path[row, j] * (1 - f) + path[row, j + 1] * f
    return (root - normal * .0002)[:, None] + (path - p[:, None]) @ skin.turn


# ---------------------------------------------------------------- kinds
def _width(steps, tip, root=1.0, power=1.8):
    t = np.linspace(0, 1, steps)
    return ((1 - t ** power) * (1 - tip) + tip) * (root + (1 - root) * np.clip(t / .3, 0, 1))


def _shades(rng, p, params, spread=1.0):
    """Pigment of each hair: locks differ, single hairs differ more, some have none."""
    lock = .10 * Noise(rng, 3, .024)(p) + .07 * Noise(rng, 3, .008)(p)
    own = params.pigment * (1 + spread * params.vary * (lock + rng.normal(0, .14, len(p))))
    return np.where(rng.random(len(p)) < params.gray, .013, np.clip(own, .02, .97))


def _scalp(rng, skin, line, params, bare):
    inside = line(skin.rest)[0]
    wide = (inside > -.012) & ~bare
    near = wide.copy()
    near[np.unique(skin.triangles[wide[skin.triangles].any(1)])] = True
    near &= ~bare
    if params.style == "curly top" and params.bald > .45:
        params = replace(params, style="buzz")
    style = params.style
    classic = params.classic and style in ("bob", "long")
    new = haircut.settings(params) if not classic and style in haircut.CUTS else None
    short = style in ("crop", "buzz") or bool(new and new.top)
    part = _Part(rng, line, replace(params, part=new.part) if new else params)
    close = classic or bool(new and new.comb == "part")
    more = 6.0 if classic else 10.0 if close else 1.0                     # closer roots along the parting, so that it stays a thin line
    root, normal, p = skin.scatter(rng, near, {"crop": 250, "buzz": 330, "coily": 120, "edged": 225, "ponytail": 170, "bun": 170, "slick": 190}.get(style, 230 if short else 150) * params.density * more)
    if close:
        density = part.near(p)
        if style == "curls":                                             # a strip of locks combed back over the end of the part
            gap = np.hypot(part.beside(p), .55 * (p[:, 1] - part.end - .029))
            density = np.maximum(density, np.exp(-(gap / .016) ** 2))
        keep = rng.random(len(p)) < (1 + (more - 1) * density) / more
        root, normal, p = root[keep], normal[keep], p[keep]
    inside, front, burning, nape = line(p)
    fade = max(params.fade, 24.0) if style in TIED else params.fade      # pulled back, nothing covers the line
    ramp = front * fade * MM + (1 - front) * .011 + (.020 * burning + (.028 if new else .016) * nape if short else 0)
    if style == "edged":
        ramp = .0015 + .010 * nape + .004 * burning
    if style == "buzz":                                                  # nothing hangs over the line: it has to thin out by itself
        ramp = ramp + .006 * front + .004
    if style in TIED:                                                    # the line falls steeply there: a soft edge is a long way down it
        ramp = ramp + .030 * np.exp(-((np.arctan2(np.abs(p[:, 0] - line.crown[0]), line.ear_y - p[:, 1]) - 1.05) / .38) ** 2) + .012 * burning
    chance = np.maximum(step(inside, -.0015, ramp) ** 1.25, .010 * (inside > -.006))             # strays in front of the line
    if params.bald > 0:                                                  # first the crown, then the forehead, then what is between them
        back = (p[:, 1] - line.ear_y) / line.size
        down = (line.crown[2] - p[:, 2]) / line.size + .010 * Noise(rng, 3, .02)(p)
        spot = np.hypot(p[:, 0] - line.crown[0], (back - .035) * line.size)
        reach = np.maximum(step(spot, .015 + .075 * params.bald, .075 * params.bald - .010) * step(down, .080, .055),
                           step(down, .020 + .060 * params.bald, .060 * params.bald - .015) * step(back, .06, -.01 - .05 * (1 - params.bald)))
        chance = chance * (1 - np.clip(1.5 * params.bald, 0, .985) * reach)
    keep = rng.random(len(p)) < chance
    root, normal, p, inside, front, nape = (a[keep] for a in (root, normal, p, inside, front, nape))
    if classic:
        points = _bob(rng, skin, line, part, params, root, normal, p)
    elif style in TIED:
        points = _tied(rng, skin, line, params, root, normal, p)
        if style != "slick":                                             # wet hair stays where the comb left it
            points = _loose(rng, skin, line, params, points, root, normal, p, inside)
    elif new:
        if style == "textured":
            params = replace(params, layers=.55 * params.layers, tufts=.72 * params.tufts)
        points = haircut.grow(rng, skin, line, params, root, normal, p, _upright, _gather, part.beside if close else None)
        if style == "textured":
            # At the back, grade by height and how far the skull has turned away from the top.
            depth = (line.crown[2] - p[:, 2]) / line.size
            back = step((p[:, 1] - line.ear_y) / line.size, -.025, .045)
            down = depth + .55 * np.maximum((p[:, 1] - line.crown[1]) / line.size, 0)
            limit = np.interp(down, [0, .035, .080, .145, .210], [42, 30, 14, 8, 4]) * MM
            length = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(1)
            trim = back * np.maximum(1 - limit / np.maximum(length, MM), 0)
            points = haircut.along(points, (1 - trim[:, None]) * np.arange(points.shape[1]))
    elif style in COILS:
        points = _coily(rng, skin, line, params, root, normal, p, inside)
    else:
        cut = params if style == "crop" else replace(params, length=params.clip, sides=.86, nape=.70, fringe=0.0, texture=0.0, sweep=0.0, tufts=0.0)
        points = _crop(rng, skin, line, cut, root, normal, p, inside, front, nape)
    if params.fringe > 0 and not new and style not in ("buzz", "slick", *COILS):
        points = _fringe(rng, skin, line, params, points, root, normal, p, front)
    whole = not short                                                    # cut ends of long hair are not points
    soft = style in TIED or style == "buzz"
    fine = .42 if soft else .62                                          # the first hairs of the line are thin
    radius = .000040 * (fine + (1 - fine) * step(inside, -.002, .024 if soft else .014)) * rng.uniform(.70, 1.2, len(p))
    width = _width(points.shape[1], {"buzz": .75}.get(style, .12 if whole else .04), power=1.3 if whole else 1.8)
    return Strands("scalp", points, radius, _shades(rng, p, replace(params, pigment=min(params.pigment * 1.18, 1.0)) if style == "buzz" else params), width, params.red * (.6 if style == "buzz" else 1), params.bleach if close or style in TIED else params.bleach * .4,
                   (ROOTS_DEEP if style in TIED else 0.0, .75 if style == "slick" else .24), float(short and style != "buzz")), near


#: thin hair pulled back shows only its roots at the line. They absorb this much more, or sunlight from behind turns them orange
ROOTS_DEEP = 1.6


def _baby(rng, skin, line, params, near):
    tied = params.style in TIED
    root, normal, p = skin.scatter(rng, near, (320 if tied else 130) * params.baby)
    inside, front, _, nape = line(p)
    keep = rng.random(len(p)) < np.exp(-((inside - (.006 if tied else .002)) / (.0100 if tied else .0055)) ** 2) * (.35 + .65 * front)
    root, normal, p, front = root[keep], normal[keep], p[keep], front[keep]
    n = len(p)
    way = np.column_stack((np.sign(p[:, 0]) * .35 + params.sweep * .5 * front, np.full(n, -.2), .7 * front - .8 * (1 - front)))
    if tied:                                                             # they lie back with the others, not quite
        way = np.column_stack((np.sign(p[:, 0]) * .25, np.full(n, .9), .9 * front + .1))
    way = way + (.5 if tied else 1) * Noise(rng, 3, .010)(p)[:, None] * [.6, 0, -.4] + rng.normal(0, .30, (n, 3))
    points = _comb(rng, skin, root, normal, way, rng.uniform(.0025, .0085, n) * (1.9 if tied else 1), rng.uniform(.10 if tied else .15, .35 if tied else .55, n), .6, 7, wobble=.14)
    pigment = _shades(rng, p, params)
    pigment = 1 - (1 - pigment) ** 2 if tied else pigment * .62          # with the roots of the others they make one line
    return Strands("baby", points, (.000021 if tied else .0000165) * rng.uniform(.7, 1.3, n), pigment, _width(7, .04), params.red)


def _brow_lines(skin, params, *, fringe=False):
    """The middle line of the brow of each side (1 left, -1 right): where it begins and ends in x, and its height between them."""
    person, x, z = skin.person, skin.rest[:, 0], skin.rest[:, 2]
    fit = {}
    for side, sign in (("left", 1), ("right", -1)):
        region = person[side + "_brow_region"]
        low, high = np.percentile(x[region] * sign, [2, 97])
        ridge = np.polyfit(((x * sign - low) / (high - low))[region], z[region], 2)
        inner = np.linspace(0, .8, 9)
        flat = np.r_[-.0035, np.polyfit(inner, np.polyval(ridge, inner), 1)]                     # straight, with a tail that falls a little
        ridge = params.brow_arch * ridge + (1 - params.brow_arch) * flat
        ridge[-1] -= params.brow_lower * MM
        if params.brow_balance and not fringe:
            # Tilt a high, falling brow about its tail. Keep the curvature of the arch.
            pupil = z[person["pupils"] & (x * sign > 0)].mean()
            height = np.polyval(ridge, .1) - pupil
            fall = -(ridge[0] + ridge[1]) / (high - low)
            settle = params.brow_balance * step(height, .013, .016) * step(fall, -.055, .12)
            ridge[1] += 2.9 * MM * settle
            ridge[2] -= 2.65 * MM * settle
        fit[sign] = low, high, ridge
    return fit


def _apart(points, least):
    """Which points to keep so that no two are closer than ``least``: the first of each crowd stays."""
    kept, n = np.empty_like(points), 0
    keep = np.zeros(len(points), bool)
    for i, p in enumerate(points):
        if not n or ((kept[:n] - p) ** 2).sum(1).min() > least ** 2:
            kept[n], keep[i], n = p, True, n + 1
    return keep


def _brow_shape(params):
    """A pair shares its shape. Fuller settings (more common in men) favor flatter arches."""
    rng = np.random.default_rng([params.seed, 873])
    full = step(params.brow_dense, .72, 1.32)
    weights = np.array([.18, .30, .22, .10, .20]) + full * np.array([.14, -.04, -.13, .12, -.09])
    # Rise to the arch, where it turns, drop to the tail, height at the pupil (mm).
    # Seen from the height of the eyes a brow looks flatter than it is, and a level one worried.
    straight, soft, high = (3.6, .69, 3.6, 0.), (6., .60, 5.6, 0.), (8., .64, 7., .6)
    low, rounded = (3., .68, 3.4, -.9), (5.8, .48, 6., .1)
    rise, peak, fall, height = (straight, soft, high, low, rounded)[rng.choice(5, p=weights)]
    rise += rng.uniform(-.8, .8) + 6 * (params.brow_arch - .45)
    peak += rng.uniform(-.055, .055)
    fall += rng.uniform(-.85, .85)
    gap, tail = rng.uniform(-2., 3.6), rng.uniform(-3., 1.5)
    width = rng.uniform(.78, 1.25) + .09 * (full - .5)
    density = rng.uniform(.60, 1.24)
    return rise, peak, fall, height, gap, tail, width, density, rng.uniform(-.38, .38)


def _natural_brows(rng, skin, params, fit, weight):
    """Short upright hairs at the nose fan out into two rows meeting along the ridge."""
    rise, peak, fall, height, gap, tail, width, density, tilt = _brow_shape(params)
    # The tighter edges leave more bare skin. Keep the lower edge over the pupil at its old height.
    height -= (3.8 - 2.5 * width) * params.brow_full
    root, normal, p = skin.scatter(rng, np.minimum(weight, 1), 660)
    sign = np.where(p[:, 0] > 0, 1, -1)
    u, off, slope = np.zeros((3, len(p)))
    for sg, (low, high, ridge) in fit.items():
        m = sign == sg
        start, end = low + gap * MM, high + tail * MM
        t = u[m] = (p[m, 0] * sg - start) / (end - start)
        # Pivot about the old height over the eye. Keep some of the face's own tilt.
        lean = np.clip(np.polyval(np.polyder(ridge), .5) / MM, -4, 4) * .5
        curve = np.where(t < peak, rise / peak**2, fall / (1 - peak)**2)
        z = height + sg * tilt + lean * (t - .5) + rise * ((.5 - peak) / peak)**2 - curve * (t - peak)**2
        off[m] = p[m, 2] - np.polyval(ridge, .5) - MM * z
        slope[m] = MM * (lean - 2 * curve * (t - peak)) / (end - start)

    half = MM * params.brow_full * width * np.interp(u, [0, .13, .46, .72, 1], [2.2, 4.1, 4.2, 3.1, 1.3])
    k = off / (half * (1 + (params.brow_tail - 1) * step(u, .45, 1.)))
    dense = step(abs(k), 1.40, .25) * (.12 + .88 * step(u, .02, .30)) * step(u, -.01, .05) * step(u, .99, .70)
    dense *= params.brow_inner + (1 - params.brow_inner) * step(u, 0., .28)
    count = density * params.brow_dense
    keep = rng.random(len(p)) < dense * count
    keep[keep] = _apart(root[keep], .00034 / np.sqrt(count))
    root, normal, p, sign, u, k, slope = (a[keep] for a in (root, normal, p, sign, u, k, slope))
    n = len(p)
    middle = step(u, .01, .27) * step(u, .98, .6)
    lift = 2.4 * step(u, .23, .02) + .07 - .55 * k
    way = np.column_stack([sign, np.zeros(n), slope + lift])
    length = params.brow_length * MM * (.46 + .52 * middle) * rng.uniform(.65, 1.05, n)
    points = _comb(rng, skin, root, normal, way, length, .40, .68, 8, wobble=.035, spread=.10)
    radius = .000039 * (.60 + .40 * middle) * rng.uniform(.74, 1.2, n)
    gray = .65 * params.gray * step(params.gray, .1, .5)
    pigment = _shades(rng, p, replace(params, gray=gray), .6)
    pigment = np.where(pigment == .013, pigment, np.clip(1.18 * pigment, .36, .97))
    return Strands("brows", points, radius, pigment, _width(8, .02, .55), params.red)


def _brows(rng, skin, params):
    """Both brows: hairs that stand evenly and lie over each other, upright at the nose, flat toward the temple, with soft edges."""
    person, rest = skin.person, skin.rest
    x, z = rest[:, 0], rest[:, 2]
    weight, fit = np.zeros(len(rest)), _brow_lines(skin, params)
    for side, sign in (("left", 1), ("right", -1)):
        region = person[side + "_brow_region"]
        low, high, ridge = fit[sign]
        u = (x * sign - low) / (high - low)
        weight += (np.abs(z - np.polyval(ridge, u)) < .016) & (u > -.35) & (u < 1.35) & (rest[:, 1] < rest[region, 1].max() + .01) & ~person["eye_sockets"]
    if params.brow_balance:
        return _natural_brows(rng, skin, params, fit, weight)
    # The fashion portraits keep their original hairs as well as their original heights.
    root, normal, p = skin.scatter(rng, np.minimum(weight, 1), 275 * 1.45)
    sign = np.where(p[:, 0] > 0, 1, -1)
    u, off, slope = np.zeros((3, len(p)))
    for sg, (low, high, ridge) in fit.items():
        m = sign == sg
        u[m] = (p[m, 0] * sg - low) / (high - low)
        off[m] = p[m, 2] - np.polyval(ridge, u[m])
        slope[m] = np.polyval(np.polyder(ridge), u[m]) / (high - low)
    k = off / (params.brow_full * np.interp(u, [0, .15, .5, .8, 1], [.0036, .0046, .0043, .0034, .0024]) * (1 + (params.brow_tail - 1) * step(u, .4, 1.0)))
    dense = np.exp(-.9 * np.abs(k) ** 2.4) * step(u, -.04, .16) * step(u, 1.06, .66)              # the tail thins out, it does not end in a line
    dense = dense * np.clip(.92 + .08 * Noise(rng, 2, .0045)(p[:, [0, 2]]), 0, 1)
    dense = np.maximum(dense, .018 * (np.abs(k) < 1.6) * (u > -.05) * (u < 1.02))                # strays above and below
    # upright at the nose end, turning flat along the arch; upper hairs come down to the ridge, lower ones rise to it
    rise = np.interp(u, [0, .10, .28, .55, 1], [1.25, .80, .36, .10, -.05]) - np.interp(u, [0, .3, 1], [.1, .45, .30]) * np.clip(k, -1.6, 1.6)
    way = np.column_stack([sign * 1.0, np.zeros(len(p)), slope + rise])
    size = np.interp(u, [0, .12, .5, .8, 1], [.62, .85, 1.0, .92, .62])
    keep = rng.random(len(p)) < dense * params.brow_dense * (params.brow_inner + (1 - params.brow_inner) * step(u, 0.0, 0.35))
    keep[keep] = _apart(root[keep], .0062 / np.sqrt(275 * params.brow_dense))                    # by chance alone they stand in tufts with bare skin between
    root, normal, p, way, size = root[keep], normal[keep], p[keep], way[keep], size[keep]
    n = len(p)
    stray = rng.random(n) < .04
    length = params.brow_length * MM * size * rng.uniform(.55, 1.12, n) * np.where(rng.random(n) < .2, .6, 1)
    points = _comb(rng, skin, root, normal, way, length, .30 + rng.normal(0, .07, n) + .25 * stray, .75, 8, wobble=.07, spread=np.where(stray, .28, .11)[:, None])
    points = _gather(points, root, rng, 4, .14, reach=.0012)
    return Strands("brows", points, .000038 * rng.uniform(.6, 1.2, n), np.clip(_shades(rng, p, replace(params, gray=.65 * params.gray), .7) * 1.18, 0, .97), _width(8, .02, .55), params.red)


def _beard(rng, skin, line, params):
    """A short beard: the lip, the chin, the jaw up to the sideburns, and a hand's width of the neck less one finger."""
    person, v = skin.person, skin.rest
    lips, ears = v[person["upper_lip"] | person["lower_lip"]], v[person["ears"]]
    mouth, wide, middle = lips[:, 2].mean(), np.abs(lips[:, 0]).max(), v[person["chin_region"], 0].mean()
    size, low = line.size, v[person["chin_region"], 2].min()
    ear_x, ear_z = np.abs(ears[:, 0]).min(), np.percentile(ears[:, 2], 55) + .016 * line.size                # up into the sideburns
    nose = v[person["nose_region"], 2].min()

    def dense(p):
        x = np.abs(p[:, 0] - middle)
        wander = .0022 * Noise(rng, 3, .012)(p) + .0012 * Noise(rng, 3, .004)(p)
        cheek = mouth - .001 + (ear_z - mouth) * np.clip((x - wide) / (ear_x - wide), 0, 1) ** 2.8
        under = low - .026 * size + (.050 * step(p[:, 1], line.ear_y - .055 * size, line.ear_y - .008 * size)) * size       # rises to the lobe of the ear
        jaw = step(p[:, 2] + wander, cheek + .003, cheek - .009) * step(p[:, 2] + wander, under - .003, under + .012)
        jaw = jaw * step(p[:, 1], line.ear_y - .008 * size, line.ear_y - .020 * size)
        jaw = jaw * (1 - .60 * np.exp(-((x - .55 * wide) / (.22 * wide)) ** 2 - ((p[:, 2] - mouth + .013) / .005) ** 2))      # thin beside the tuft under the lip
        lip = step(p[:, 2] + .5 * wander, nose - .001, nose - .005) * step(x + wander, wide + .010, wide + .001) * (p[:, 2] > mouth)
        lip = lip * (1 - .22 * np.exp(-(x / .0025) ** 2))
        return np.maximum(jaw, lip)

    lip_skin = person["upper_lip"] | person["lower_lip"]
    bare = lip_skin | person["ears"] | person["mouth_sock"] | person["eye_sockets"] | person["nose_region"]
    near = person["skin"] & ~bare & (v[:, 2] < ear_z + .02) & (v[:, 2] > low - .05) & (v[:, 1] < line.ear_y + .01)
    short = step(params.beard, 7, 2)                                     # a stubble is fine and close, or it looks like dots
    root, normal, p = skin.scatter(rng, near, (150 + 130 * short) * params.density)
    cheeks = step(np.abs(p[:, 0] - middle), wide + .006, wide + .024) * step(p[:, 2], low + .010, mouth)      # thinner there than on the chin and the lip
    keep = rng.random(len(p)) < dense(p) ** (1 + .8 * short) * np.where(p[:, 2] > mouth - .002, 1.0, .80) * (1 - .45 * short * cheeks)
    root, normal, p = root[keep], normal[keep], p[keep]
    n = len(p)
    x = p[:, 0] - middle
    above = (p[:, 2] > mouth) & (np.abs(x) < wide + .010)
    under = step(p[:, 2], low + .004, low - .012)                        # under the jaw it lies forward and down
    way = np.column_stack([np.where(above, np.sign(x) * (.5 + 25 * np.abs(x)), -x * 3), -.7 * under - .15, np.full(n, -1.0)])
    way = way + .35 * np.column_stack([Noise(rng, 3, .011)(p) for _ in range(3)])
    length = params.beard * MM * rng.uniform(.45 - .25 * short, 1.1 + .15 * short, n) * np.where(above, .85, 1.0) * (.55 + .45 * step(p[:, 2], mouth + .03, mouth - .005))
    curl = min(params.beard / 8, 1.0)
    points = _comb(rng, skin, root, normal, way, length, rng.uniform(.45 - .15 * short, 1.0 - .20 * short, n), .55, 9, wobble=.16, spread=.35)
    t = np.linspace(0, 1, 9)
    turn = rng.uniform(0, 6.3, (n, 1)) + t * rng.uniform(3, 8, (n, 1))   # wiry
    points += (.05 * curl * length)[:, None, None] * (step(t, 0, .3) * np.stack([np.cos(turn), np.sin(turn), np.cos(turn + 2)]).transpose(0, 1, 2)).transpose(1, 2, 0)
    points = _gather(points, root, rng, 9, .35 * curl, reach=.004)
    color = replace(params, pigment=params.pigment * .92, gray=min(1.25 * params.gray, 1.0))
    return Strands("beard", points, (.000052 - .000019 * short) * rng.uniform(.70, 1.2, n), _shades(rng, p, color, 1.4), _width(9, .25), min(params.red * 1.25, 1.0))


#: rows of lashes one behind the other: share of the hairs, and millimeters from the edge of the lid outward
_LASH_ROWS = {True: ((.44, 0.0), (.34, .32), (.22, .66)), False: ((.62, 0.0), (.38, .30))}


def _lash_places(rng, upper, count):
    """Where the lashes of one lid stand: share of the way along it, sorted, and millimeters outward. Each row runs from near the inner
    corner to the outer one without a break, thinner at the start; no hair is far from its even place, so no gap opens."""
    u = np.linspace(.07 if upper else .06, .985 if upper else .975, 200)
    grown = np.cumsum(np.interp(u, [0, .14, .34, 1], [.45, .75, 1, 1]))
    at, off = [], []
    for share, out in _LASH_ROWS[upper]:
        n = max(2, int(round(count * share)))
        q = (np.arange(n) + rng.uniform(0, 1) + rng.uniform(-.40, .40, n)) / n
        at.append(np.interp(np.clip(q, 0, 1) * grown[-1], grown, u))
        off.append(np.full(n, out))
    at, off = np.concatenate(at), np.concatenate(off)
    order = np.argsort(at)
    return at[order], off[order]


def _over_skin(path, forward, points, normals, turns=8, clear=1.0):
    """Lashes lifted where they would run inside the lid or the cheek: each is bent ``forward``, out of the face, as a whole, so it stays a
    smooth curve of the same length and does not hang over the eyeball. ``points`` and ``normals`` are the fine skin around the eye, ``clear`` the share of the
    usual distance they keep from it."""
    path, t = path.copy(), np.linspace(0, 1, path.shape[1])
    near, need = Nearest(points), clear * (.00008 + .00045 * t)
    length = np.linalg.norm(np.diff(path, axis=1), axis=2)
    left = np.arange(len(path))                                          # those that may still touch
    for _ in range(turns):
        p = path[left]
        far, i = near(p.reshape(-1, 3), within=.002)
        i = i[:, 0]
        high = np.where(np.isfinite(far[:, 0]), ((p.reshape(-1, 3) - points[i]) * normals[i]).sum(1), 1.0).reshape(p.shape[:2])
        steep = np.maximum(normals[i] @ forward, .4).reshape(high.shape)
        lack = ((np.maximum(need - high, 0) / steep)[:, 1:] / t[1:] ** .7).max(1)
        low = lack > .00003
        if not low.any():
            break
        left = left[low]
        p = p[low] + (lack[low, None] * t ** .7)[..., None] * forward
        path[left, 1:] = p[:, :1] + (unit(np.diff(p, axis=1)) * length[left][..., None]).cumsum(1)
    return path


def _lashes(rng, lids, params, skins=None):
    """All four lash lines. Upper lids carry 90 to 170 lashes of 7 to 10 mm in staggered rows, lower lids about 80 of 5 to 6 mm that are
    finer. They sweep outward and up, longest in the outer third; neighbors lean together a little at the tips.
    ``skins`` is the skin around each eye (``eyes.skin_around``), which they do not go through."""
    steps = 12
    t = np.linspace(0, 1, steps)
    paths, radii = [], []
    for lid in lids:
        s = np.concatenate([[0], np.linalg.norm(np.diff(lid.root, axis=0), axis=1).cumsum()])
        density = 5.4 if lid.upper else (2.0 if lid.drawn else 3.0)
        at, off = _lash_places(rng, lid.upper, max(6, s[-1] / MM * density * params.lash_density))
        m = len(at)
        group = np.repeat(np.arange(m), rng.choice([1, 2, 3, 4], m, p=(.25, .30, .27, .18)))[:m]
        groups = group[-1] + 1
        pick = lambda a: np.column_stack([np.interp(at * s[-1], s, a[:, j]) for j in range(3)])
        root, out, normal = pick(lid.root), unit(pick(lid.out)), unit(pick(lid.normal))
        if lid.drawn:
            off *= .55
        root = root + out * (off * MM + rng.normal(0, .00007, m))[:, None] - normal * .00015
        if lid.drawn and not lid.upper:
            # Leave room for the upper rim to land during a blink.
            root += .0004 * out + .0001 * lid.forward
        # toward the nose at the inner corner, strongly outward at the outer one; the sweep changes slowly along the lid
        fan = np.interp(at, [0, .25, .55, .82, 1], [-.42, -.12, .20, .62, .95] if lid.upper else [-.42, -.10, .18, .55, .80])
        fan = fan + .09 * Noise(rng, 1, .12)(at) + rng.normal(0, .07, groups)[group] + rng.normal(0, .085, m)
        shape = np.interp(at, [0, .12, .35, .6, .8, .93, 1], [.45, .60, .84, .96, 1.0, .92, .74])
        length = params.lash_length * MM * (1.0 if lid.upper else .64) * shape * rng.uniform(.72, 1.09, m)
        length = length * np.where(rng.random(m) < .15, rng.uniform(.45, .78, m), 1.0)             # some are still growing
        # the angle above the horizontal: first out over the edge of the lid, then curling; the outer rows start steeper
        if lid.upper:
            a0 = np.radians((-19 if lid.drawn else -4) + 9 * off + rng.normal(0, 4, m))
            a1 = np.radians(params.lash_curl * np.interp(at, [0, .3, 1], [.8, 1, .92]) + rng.normal(0, 5, groups)[group] + rng.normal(0, 6, m))
        else:
            a0, a1 = np.radians((-43 if lid.drawn else -58) - 8 * off + rng.normal(0, 5, m)), np.radians(-24 + rng.normal(0, 5, groups)[group] + rng.normal(0, 10, m))
        a = a0[:, None] + (a1 - a0)[:, None] * t ** (1.65 if lid.drawn and lid.upper else 1.1)
        lean = fan[:, None] * (.75 + .45 * t)
        d = unit((np.cos(a) * np.cos(lean))[..., None] * lid.forward + np.sin(a)[..., None] * lid.up + (np.cos(a) * np.sin(lean))[..., None] * lid.aside)
        path = np.concatenate([np.zeros((m, 1, 3)), (d[:, 1:] + d[:, :-1]).cumsum(1) * .5 * (length / (steps - 1))[:, None, None]], 1) + root[:, None]
        size = np.bincount(group, minlength=groups)[:, None]
        tip = np.zeros((groups, 3))
        np.add.at(tip, group, path[:, -1])
        pull = (tip / size)[group] - path[:, -1]
        pull = pull - (pull @ lid.up)[:, None] * lid.up * .6             # they lean sideways to meet
        path = path + (pull * rng.uniform(.10, .55, groups)[group][:, None])[:, None] * t[None, :, None] ** 1.6
        paths.append(_over_skin(path, lid.forward, *skins[lid.side]) if skins else path)
        radius = (.000044 if lid.upper else .000032) if lid.drawn else (.000034 if lid.upper else .000025)
        radii.append(radius * rng.uniform(.75, 1.12, m) * np.clip(shape + .15, .65, 1))
    order = rng.permutation(sum(map(len, radii)))
    points, radius = np.concatenate(paths)[order], np.concatenate(radii)[order]
    # Keep the original unseeded lash set for designed faces.
    if lids[0].drawn:
        dark = 1 - (1 - params.pigment) * rng.uniform(.16, .26, len(order))
    else:
        dark = np.clip(params.pigment + .22 + rng.normal(0, .04, len(order)), .05, .97)
    if params.lash_gray > 0:
        dark = np.where(rng.random(len(order)) < params.lash_gray, .013, dark)
    if lids[0].drawn:
        return Strands("lashes", points, radius, dark, _width(steps, .10), .45 * params.red, thin=1.)
    return Strands("lashes", points, radius, dark, _width(steps, .10), params.red)


def down(person: Figure, center, radius: float, lids=(), params: HairParams | None = None) -> Strands:
    """The fine pale down on the skin of the face within ``radius`` meters of a point. Only for pictures from under half a meter."""
    params = params or HairParams()
    rng = np.random.default_rng([params.seed, 77])
    skin = _Skin(person)
    face = person["hockey_mask"] & ~person["eye_sockets"] & ~person["upper_lip"] & ~person["lower_lip"]
    root, normal, p = skin.scatter(rng, face & (np.linalg.norm(skin.v - center, axis=1) < radius + .01), 65)
    keep = np.linalg.norm(root - center, axis=1) < radius
    if len(lids) and len(root):                                          # the wet edge of the lids carries none
        keep &= Nearest(np.concatenate([lid.root[::4] for lid in lids]))(root)[0][:, 0] > .0016
    root, normal, p = root[keep], normal[keep], p[keep]
    n = len(p)
    points = _comb(rng, skin, root, normal, np.column_stack((p[:, 0] * 5, np.zeros(n), -np.ones(n))), MM * rng.uniform(.75, 1.2, n), .5, .5, 5, spread=.2)
    return Strands("down", points, .000009 * rng.uniform(.78, 1.2, n), np.full(n, .12), _width(5, .04), .2)


# ---------------------------------------------------------------- all of it
def grow(person: Figure, lids=(), params: HairParams | None = None) -> list:
    """All hair of a person at full count: scalp, baby hairs, brows, and lashes if ``lids`` (from ``eyes.parts``) are given.

    Takes a few seconds; do it once and call ``thin`` for each camera distance."""
    params = params or HairParams()
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(params.seed).spawn(6)]
    skin, line = _Skin(person), Hairline(person, params, streams[0])
    scalp, near = _scalp(streams[1], skin, line, params, person["ears"] | person["eye_sockets"])
    scalp.dye = params.dye
    out = [scalp]
    if params.baby > 0 and params.style != "edged":
        out.append(_baby(streams[2], skin, line, params, near))
    out.append(_brows(streams[3], skin, params))
    if len(lids) and params.lash_density > 0:
        out.append(_lashes(streams[4], lids, params, skin_around(person)))
    if params.beard > 0:
        out.append(_beard(streams[5], skin, line, params))
    return out


def under_skin(person: Figure, strands: list, params: HairParams) -> np.ndarray:
    """How much the roots of short hair darken the skin over them, per vertex: 0 for none, 1 for close black hair.

    A clipped head is dark between the hairs too, because the roots show through. Tied hair
    is thin at its line. Long hair hides the skin, and its parting stays light."""
    found = np.zeros(len(person.vertices))
    corner = person.quads[person.faces("skin") & person["head"][person.quads].any(1)]
    a, b, c, d = person.vertices[corner].transpose(1, 0, 2)
    share = np.linalg.norm(np.cross(c - a, d - b), axis=1) / 8           # a quarter of the quad for each corner
    area = np.bincount(corner.ravel(), np.repeat(share, 4), len(found)) * 1e4
    skin = np.unique(corner)
    for s in strands:
        if (s.name == "scalp" and params.style in ("buzz", "crop", "edged", *haircut.SHORT, *TIED)) or s.name == "beard":
            near = skin[Nearest(person.vertices[skin])(s.points[:, 0])[1][:, 0]]
            found += np.bincount(near, s.pigment, len(found)) / (330 if s.name == "scalp" else 280)
    for _ in range(3):                                                   # every root counts for the skin around it
        middle = found[corner].sum(1) / np.maximum(area[corner].sum(1), 1e-9)
        found = area * np.bincount(corner.ravel(), np.repeat(middle, 4), len(found)) / np.maximum(np.bincount(corner.ravel(), minlength=len(found)), 1)
    return np.clip(found / np.maximum(area, 1e-9), 0, 1)


def scalp_mask(person: Figure, params: HairParams | None = None) -> np.ndarray:
    """1 on the vertices under the hair, 0 on bare skin, soft between: for a skin that is darker and duller there."""
    params = params or HairParams()
    rng = np.random.default_rng(np.random.SeedSequence(params.seed).spawn(5)[0])
    inside = Hairline(person, params, rng)(person.rest.astype(float))[0]
    return step(inside, -.002, params.fade * MM) * ~(person["ears"] | person["eye_sockets"])
