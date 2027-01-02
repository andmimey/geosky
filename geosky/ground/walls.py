"""Walls of brick, stone and concrete, and what weather does to them. NumPy only; :mod:`geosky.ground.walls_build` draws them.

A wall is laid in courses that run on round its corners, and it ages from the top and the foot. Water that leaves the coping runs down in
streaks, darkest under its joints and its ends. Damp climbs out of the ground as far as it dries again, green below and with a white bloom
of salts at its upper edge. Mortar weathers back between the units, and single bricks lose their face. :class:`Wall` works that out for any
place on a face. Plants can hold on to a wall: :func:`support` gives the same wall as :mod:`geosky.plants.support` knows it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import masonry
from .terrain_noise import fbm2, hash2, noise2
from .terrain_shape import smoothstep

FACES = ("brick", "ashlar", "coursed", "rubble", "dry_stone", "concrete")
BONDS = ("flemish", "english", "stretcher")
COPINGS = ("none", "stone", "brick", "concrete")


@dataclass
class WallParams(ParamSet):
    """One straight wall: where it stands, how it is built and how it has weathered."""

    size: list = P([8.0, 2.4], doc="Length and height in meters, the height without the coping.", group="place")
    position: list = P([0.0, 6.0], doc="Middle of the foot of its front, [x, y].", group="place")
    bearing: float = P(180.0, 0.0, 360.0, "Compass direction its front looks in.", "place")
    thickness: float = P(0.33, 0.06, 2.0, "Thickness in meters. 0.1 half a brick, 0.22 one brick, 0.33 one and a half, 0.5 for rubble.", "place")
    face: str = P("brick", doc="How it is built: brick, ashlar (sawn blocks), coursed (squared stones with rough faces), rubble (any shape, in mortar), dry_stone (without mortar) or concrete with the marks of its boards.", group="build", choices=FACES)
    stone: str = P("brick", doc="What it is made of.", group="build", choices=masonry.KINDS[:-1])
    bond: str = P("flemish", doc="Of bricks: flemish (long and short in turn), english (a row of long ones, a row of short ones) or stretcher (long ones only, half a brick thick).", group="build", choices=BONDS)
    course: float = P(0.075, 0.03, 1.5, "Height of a course with its joint in meters: 0.075 for brick, 0.15 to 0.3 for stone; the width of a board for concrete.", "build")
    joint: float = P(10.0, 1.0, 50.0, "Width of the joints in millimeters. Brick 10, ashlar 4, rubble 15 to 30.", "build")
    rough: float = P(0.5, 0.0, 2.0, "How far the faces of the units stand out and lean.", "build")
    mortar: str = P("lime", doc="Color of the mortar: lime (cream), cement (gray) or dark (black with ash).", group="build", choices=("lime", "cement", "dark"))
    coping: str = P("stone", doc="What covers the top: slabs of stone or concrete that stand out a little, bricks on edge, or none.", group="build", choices=COPINGS)
    worn: float = P(0.5, 0.0, 1.0, "Age of the mortar and the edges. High: joints weathered back and single units that have lost their face.", "age")
    streaks: float = P(0.5, 0.0, 1.0, "Dark streaks where water runs down from the coping.", "age")
    damp: float = P(0.5, 0.0, 1.0, "How far damp has climbed from the ground, with algae at the foot and a white bloom above.", "age")
    green: float = P(0.4, 0.0, 1.0, "Moss on the coping, in the joints near the ground and on ledges.", "age")
    lichen: float = P(0.0, 0.0, 1.0, "Crusts of lichen on old stone in the open, gray, white and here and there yellow. None where the air is foul.", "age")
    window: dict | None = P(None, doc="An opening: {\"x\": meters to the right of the middle as you face the wall, \"sill\": height of its lower edge, \"width\", \"height\"}.", group="build")
    fineness: float = P(1.0, 0.2, 4.0, "1 draws it in cells of two pixels of the first camera's picture, 2 in cells of one.", "detail")


PRESETS = {
    "brick": {"description": "A garden wall of red brick in Flemish bond with a stone coping, a hundred years old.", "environments": ["city"]},
    "yellow_brick": {"description": "Yellow stock brick in English bond, dark with soot.", "environments": ["city"],
                     "stone": "yellow_brick", "bond": "english", "mortar": "dark", "streaks": 0.7},
    "ashlar": {"description": "Sawn blocks of limestone with fine joints: the wall of a public building.", "environments": ["city"],
               "face": "ashlar", "stone": "limestone", "course": 0.32, "joint": 4.0, "rough": 0.15, "thickness": 0.45, "streaks": 0.6},
    "coursed_stone": {"description": "Squared sandstone with rough faces in courses of different height.", "environments": ["city"],
                      "face": "coursed", "stone": "sandstone", "course": 0.20, "joint": 13.0, "thickness": 0.45, "rough": 0.7},
    "rubble": {"description": "Limestone of any shape in wide joints of lime mortar.", "environments": ["city", "coast", "mountain"],
               "face": "rubble", "stone": "limestone", "course": 0.17, "joint": 20.0, "thickness": 0.5, "rough": 0.9, "green": 0.5, "lichen": 0.6},
    "dry_stone": {"description": "A field wall laid without mortar: flat stones, dark gaps, moss and no coping but the stones themselves.", "environments": ["meadow", "mountain", "coast"],
                  "face": "dry_stone", "stone": "sandstone", "course": 0.095, "joint": 11.0, "thickness": 0.6, "rough": 1.2, "coping": "none", "size": [14.0, 1.2], "green": 0.6, "streaks": 0.1, "damp": 0.3, "lichen": 0.9},
    "concrete": {"description": "Concrete cast between rough boards, with their grain, the ridges between them and the holes of the ties.", "environments": ["city"],
                 "face": "concrete", "stone": "concrete", "course": 0.12, "joint": 2.0, "thickness": 0.25, "coping": "none", "streaks": 0.75, "rough": 0.5, "mortar": "cement"},
}
MORTARS = {"lime": (0.315, 0.272, 0.200), "cement": (0.265, 0.255, 0.238), "dark": (0.085, 0.078, 0.070)}


def resolve(spec: dict | str) -> WallParams:
    """Parameters for a spec such as ``{"preset": "brick", "size": [12, 2.2], "position": [0, 8]}``."""
    from .. import environments

    spec = {"preset": spec} if isinstance(spec, str) else dict(spec)
    spec.pop("type", None)
    name = spec.pop("preset", "brick")
    if name not in PRESETS:
        raise ValueError(f"unknown wall preset {name!r}; known: {', '.join(PRESETS)}")
    p = WallParams.from_dict({**environments.values(PRESETS[name]), **spec})
    if len(p.size) != 2 or min(p.size) <= 0.1:
        raise ValueError(f"walls: size {p.size!r} has to be [length, height] in meters")
    return p


def support(p: WallParams, ground_at=None):
    """The wall as climbers see it."""
    from ..plants.support import Wall as Support

    return Support(size=p.size, position=p.position, bearing=p.bearing, thickness=p.thickness, window=p.window, face="brick", ground_at=ground_at)


@dataclass
class Face:
    """A piece of wall at a set of points: how far it stands out (meters), and the layers of :mod:`geosky.ground.masonry_look`."""

    out: np.ndarray
    color: np.ndarray
    green: np.ndarray
    wet: np.ndarray
    dirt: np.ndarray
    grown: np.ndarray
    salt: np.ndarray
    lichen: np.ndarray


class Wall:
    """One wall. Places on it are ``s``, meters round it from the left end of its front as you face it, and ``h``, height over its foot."""

    def __init__(self, params: WallParams, seed: int = 0):
        self.params, self.seed = params, int(seed)
        p = params
        self.width, self.height = float(p.size[0]), float(p.size[1])
        rng = np.random.default_rng([self.seed, 9])
        low, high = -0.45, self.height + 0.02
        vary = {"coursed": 0.42, "ashlar": 0.0, "dry_stone": 0.5}.get(p.face, 0.0)
        if vary:
            self.bounds = masonry.rows(low, high, p.course, vary, rng)
        else:
            self.bounds = high - p.course * np.arange(int(np.ceil((high - low) / p.course)) + 1)[::-1]
        self.slab = 0.9                                  # length of a coping stone

    def _brick(self, s, h, joint):
        p = self.params
        long, short = 3.0 * p.course, 1.5 * p.course
        if p.bond == "flemish":
            lengths, shift = [[long, short], [long, short]], lambda row: (row % 2) * 0.75 * long
        elif p.bond == "english":
            lengths, shift = [[long], [short]], lambda row: (row % 2) * 0.25 * long
        else:
            lengths, shift = [[long], [long]], lambda row: (row % 2) * 0.5 * long
        wave = 0.0025 * fbm2(s / 1.9, h / 1.9, self.seed + 3, 2)
        return masonry.courses(s, h + wave, self.bounds, 1.0, joint, self.seed, 0.008, stagger=shift, lengths=lengths, corner=0.003 + 0.003 * p.worn, turned=0.012)

    def at(self, s, h, spacing) -> Face:
        """The face at points ``spacing`` meters apart."""
        p, sd = self.params, self.seed
        s, h = np.asarray(s, float), np.asarray(h, float)
        spacing = np.broadcast_to(np.asarray(spacing, float), s.shape)
        joint = p.joint / 1000.0
        fine = smoothstep(0.012, 0.004, spacing)
        broad = fbm2(s / 1.6, h / 1.6, sd + 11, 3)
        n = s.size
        color = np.zeros((n, 4))
        if p.face == "concrete":
            out, color, edge, share = self._boards(s, h, spacing)
            lost = np.zeros(n)
            deep = 0.001
        else:
            if p.face == "brick":
                units = masonry.chipped(self._brick(s, h, joint), s, h, sd, 0.022, 0.0012 + 0.0012 * p.worn)
                arris, dome, tilt, step, deep = 0.004, 0.0, 0.006 * p.rough, 0.0022 * p.rough, 0.002 + 0.006 * p.worn
            elif p.face == "ashlar":
                units = masonry.chipped(masonry.courses(s, h, self.bounds, 2.1 * p.course, joint, sd, 0.05, stagger=lambda row: 0.5 * (row % 2), corner=0.002), s, h, sd, 0.05, 0.0012)
                arris, dome, tilt, step, deep = 0.005, 0.0, 0.002 * p.rough, 0.002 * p.rough, 0.003
            elif p.face == "coursed":
                units = masonry.chipped(masonry.courses(s, h, self.bounds, 2.0 * p.course, joint, sd, 0.8, corner=0.016, turned=0.02), s, h, sd, 0.05, 0.006)
                arris, dome, tilt, step, deep = 0.018, 0.014 * p.rough, 0.06 * p.rough, 0.008 * p.rough, 0.005 + 0.012 * p.worn + 0.014 * p.rough
            else:
                loose = p.face == "dry_stone"
                bend = 0.02 * fbm2(s / 0.7, h / 0.7, sd + 12, 2)
                units = masonry.rubble(s, h + bend, p.course, 2.5 if loose else 1.5, joint, sd, 0.006)
                units = masonry.chipped(masonry.chipped(units, s, h, sd, 0.05, 0.007), s, h, sd + 3, 0.016, 0.0011)
                arris, dome, tilt, step, deep = 0.010, 0.007 * p.rough, 0.07 * p.rough, 0.016 * p.rough, 0.10 if loose else 0.008 + 0.014 * p.worn + 0.022 * p.rough
            deep = deep * (0.6 + 0.8 * np.clip(0.5 + broad, 0.0, 1.0))
            out, share = masonry.relief(units, joint, deep, arris, spacing, dome, tilt, step, sd)
            edge, solid = units.edge, 1.0 - share
            if p.face in ("coursed", "rubble", "dry_stone"):
                solid = 1.0 - masonry.flank(edge, joint, spacing)
                out = masonry.relief(units, joint, 0.0, arris, 1e-6, dome, tilt, step, sd)[0] * solid - deep * (1.0 - solid)
            color[:, :3], color[:, 3] = masonry.colors(p.stone, units, sd), share
            if p.stone in ("limestone", "sandstone") and p.worn > 0.0:
                # Stone that has stood in the rain is grayer and darker than where it was broken, and no two of a rough wall alike.
                own = 0.5 + (units.number(sd, 57) - 0.5) * (0.35 + 0.65 * min(p.rough, 1.0))
                old = (min(1.7 * p.worn, 1.0) * (0.04 + 0.86 * own ** 1.7))[:, None]
                color[:, :3] = ((1.0 - old) * color[:, :3] + old * np.array([0.118, 0.116, 0.108])) * (1.0 - 0.10 * p.worn)
            if p.face != "brick" and p.face != "ashlar":
                # Broken faces: flat scars that meet in ridges, different on every stone.
                a, b = s + 7.0 * units.number(sd, 51), h + 7.0 * units.number(sd, 52)
                scar = np.abs(noise2(a / 0.11, b / 0.11, sd + 13)) + 0.45 * np.abs(noise2(a / 0.045, b / 0.045, sd + 14))
                split = np.maximum(masonry.facets(units, sd + 19, 0.42 * p.rough), -0.032)
                out = out + solid * (p.rough * 0.011 * (0.45 - scar) * smoothstep(0.0, 0.03, edge) + split)
            else:
                # Frost takes the face off a brick now and then, and sand out of all of them.
                lost = (p.face == "brick") * (units.number(sd, 53) < 0.07 * p.worn * (1.0 + 2.5 * np.exp(-np.maximum(h, 0.0) / 0.5))).astype(float)
                away = lost * smoothstep(-0.25, 0.25, noise2(s / 0.06, h / 0.06, sd + 15) + 0.35)
                out = out - (1.0 - share) * away * (0.007 + 0.006 * np.abs(noise2(s / 0.03, h / 0.03, sd + 16)))
                color[:, :3] *= (1.0 + 0.22 * away * (1.0 - share))[:, None]
            out = out + (1.0 - share) * fine * 0.0009 * fbm2(s / 0.017, h / 0.017, sd + 17, 3)
        out = out + 0.004 * noise2(s / 2.7, h / 2.7, sd + 18)
        return self._weather(s, h, spacing, out, color, edge, share, broad)

    def _boards(self, s, h, spacing):
        """Concrete as it comes out from between its boards: their grain, a fin of cement where two meet, pores, and the holes of the ties."""
        p, sd = self.params, self.seed
        row = np.clip(np.searchsorted(self.bounds, h, side="right") - 1, 0, len(self.bounds) - 2)
        low, high = self.bounds[row], self.bounds[row + 1]
        long = 2.4
        board = np.floor(s / long + hash2(row, 1, sd, 61))
        end = np.abs(((s / long + hash2(row, 1, sd, 61)) % 1.0) - 0.5) * long
        seam = np.minimum(np.minimum(h - low, high - h), 0.5 * long - end)
        own = hash2(row, board, sd, 62)
        fine = smoothstep(0.010, 0.003, spacing)
        grain = noise2(s / 0.16 + 40.0 * own, h / 0.0042 + 90.0 * own, sd + 63) + 0.8 * noise2(s / 0.5 + 9.0 * own, (h + 0.012 * noise2(s / 0.35, h / 0.09, sd + 64)) / 0.011, sd + 65)
        knot = np.hypot((s - (board + 0.3 + 0.5 * hash2(row, board, sd, 66) - hash2(row, 1, sd, 61)) * long) / 1.5, h - low - (0.25 + 0.5 * hash2(row, board, sd, 67)) * (high - low))
        grain = np.where(hash2(row, board, sd, 68) < 0.6, grain * smoothstep(0.006, 0.03, knot) + np.cos(knot / 0.0028) * np.exp(-(knot / 0.016) ** 2), grain)
        out = p.rough * (0.0035 * (own - 0.5) + fine * 0.00045 * grain)
        fin = np.exp(-(seam / np.maximum(0.0016, 0.5 * spacing)) ** 2) * (noise2(s / 0.21, row * 3.1, sd + 69) > -0.15)
        out = out + 0.0022 * p.rough * fin * np.clip(0.0032 / np.maximum(spacing, 0.0032), 0.0, 1.0)
        # Ties held the two sides of the form together at even distances.
        ts, th = (s + 0.55) % 1.2 - 0.6, (h + 0.35) % 1.2 - 0.6
        tie = np.hypot(ts, th)
        hole = smoothstep(0.0135, 0.0105, tie)
        out = out - 0.016 * hole - 0.0012 * smoothstep(0.027, 0.022, tie)
        # Air that could not get out.
        pores = np.zeros(s.shape)
        for size, often in ((0.030, 0.32), (0.075, 0.20)):
            a, b = s / size, h / size
            i, j = np.floor(a), np.floor(b)
            away = np.hypot(a - i - 0.25 - 0.5 * hash2(i, j, sd, 70), b - j - 0.25 - 0.5 * hash2(i, j, sd, 71)) * size
            wide = size * (0.03 + 0.11 * hash2(i, j, sd, 72) ** 2)
            there = hash2(i, j, sd, 73) < often * np.clip(1.0 + 1.5 * fbm2(s / 0.8, h / 0.8, sd + 74, 2), 0.0, 2.0)
            pores = np.maximum(pores, there * np.sqrt(np.clip(1.0 - (away / wide) ** 2, 0.0, 1.0)) * wide)
        out = out - 1.1 * pores * fine
        pours = 0.06 * (np.floor((h + 0.1) / 1.2) % 2.0)          # each day's pour dried to a shade of its own
        tone = 1.0 + 0.20 * (own - 0.5) + 0.16 * fbm2(s / 1.1, h / 0.8, sd + 75, 3) - pours + 0.05 * fine * grain
        color = np.zeros((s.size, 4))
        color[:, :3] = masonry.mean_color("concrete") * tone[:, None] * (1.0 - 0.45 * hole[:, None])
        return out, color, np.maximum(seam, 0.0), np.zeros(s.size)

    def _weather(self, s, h, spacing, out, color, edge, share, broad) -> Face:
        """Water from above, damp from below, and what grows where it stays."""
        p, sd = self.params, self.seed
        under = self.height - h                           # meters below the coping
        capped = p.coping != "none"
        # Streaks: each has its own length, and most start where two coping stones meet.
        lanes = 0.62 * noise2(s / 0.045, 0.4 * h, sd + 81) + 0.55 * noise2(s / 0.14, 0.25 * h + 9.0, sd + 82) + 0.45 * noise2(s / 0.55, 0.1 * h + 4.0, sd + 83)
        meet = np.abs((s / self.slab + 0.5) % 1.0 - 0.5) * self.slab if capped else np.full(s.shape, 1.0)
        lanes = lanes + 0.50 * fbm2(s / 0.07, h / 0.30, sd + 95, 3)
        lanes = lanes + 0.55 * np.exp(-(meet / 0.07) ** 2) - (0.12 if capped else -0.15)
        reach = 0.35 + 1.5 * np.clip(0.5 + 0.9 * noise2(s / 0.11, np.full(s.shape, 2.5), sd + 84), 0.0, 1.0) ** 1.5 * (0.4 + p.streaks)
        run = smoothstep(0.0, 0.75, lanes) * np.exp(-np.maximum(under, 0.0) / reach) * (smoothstep(0.01, 0.09, under) if capped else 1.0)
        grown = p.streaks * 1.15 * run
        # Damp stands highest where the ground is wettest; above it the wall is clean, and between them lies the salt.
        top = p.damp * 1.5 * (0.36 + 0.22 * fbm2(s / 1.5, np.full(s.shape, 7.7), sd + 85, 2) + 0.14 * fbm2(s / 0.30, h / 0.30, sd + 86, 3))
        soak = smoothstep(top + 0.16, top - 0.22, h) if p.damp > 0.0 else np.zeros(s.shape)
        foot = soak * smoothstep(0.50, 0.0, h + 0.10 * fbm2(s / 0.25, h / 0.25, sd + 89, 3)) * p.damp
        grown = np.clip(np.maximum(grown, 1.1 * foot * np.clip(0.75 + broad, 0.0, 1.4)), 0.0, 1.0)
        salt = p.damp * np.exp(-((h - top - 0.09) / 0.10) ** 2) * np.clip(0.55 + 1.3 * fbm2(s / 0.33, h / 0.25, sd + 87, 3), 0.0, 1.0)
        splash = np.exp(-np.maximum(h, 0.0) / 0.16)
        dirt = np.clip(0.30 + 1.1 * broad + 0.55 * splash + 0.35 * grown, 0.0, 1.0) * (0.35 + 0.65 * p.worn)
        ragged = 0.5 * fbm2(s / 0.05, h / 0.05, sd + 88, 3)
        wish = p.green * (1.25 * np.exp(-np.maximum(h, 0.0) / 0.30) + 0.35 * run + (0.35 if p.face == "dry_stone" else 0.0) + 0.5 * broad) - 0.18
        green = np.clip(wish, 0.0, 1.0) * np.clip(1.25 - np.maximum(edge, 0.0) / 0.014 + 1.6 * ragged, 0.0, 1.0)
        out = out + 0.006 * smoothstep(0.2, 0.7, green) * smoothstep(0.02, 0.008, spacing)
        lichen = p.lichen * np.clip(0.55 + 1.3 * fbm2(s / 0.8, h / 0.8, sd + 90, 2) + 0.5 * h / self.height - 0.8 * soak, 0.0, 1.5)
        return Face(out, color, np.clip(green, 0.0, 1.0), np.clip(0.85 * soak * (0.5 + broad) + 0.25 * soak, 0.0, 0.9), dirt, grown, np.clip(salt, 0.0, 1.0), lichen)

    def cap(self, s, across, spacing) -> Face:
        """The top of the wall: ``s`` along it from its left end as you face the front, ``across`` from -1 at the back edge to 1 at the front."""
        p, sd = self.params, self.seed + 500
        across = np.asarray(across, float)
        half = 0.5 * p.thickness
        b = across * half
        if p.coping == "brick":
            units = masonry.courses(s, b, np.array([-half - 1.0, half + 1.0]), 0.075, 0.010, sd, 0.02, corner=0.004)
            units = masonry.chipped(units, s, b, sd, 0.022, 0.002)
            out, share = masonry.relief(units, 0.010, 0.005 + 0.006 * p.worn, 0.005, spacing, 0.0, 0.01, 0.003, sd)
            kind = p.stone
        else:
            units = masonry.courses(s, b, np.array([-half - 1.0, half + 1.0]), self.slab, 0.008, sd, 0.0, stagger=lambda row: 0.0 * row, corner=0.006)
            units = masonry.chipped(units, s, b, sd, 0.05, 0.003)
            out, share = masonry.relief(units, 0.008, 0.008, 0.008, spacing, 0.0, 0.004, 0.002, sd)
            kind = "limestone" if p.coping == "stone" else "concrete"
            if p.coping == "none":
                kind, share, out = p.stone, 0.0 * share, 0.0 * out
        color = np.zeros((s.size, 4))
        color[:, :3], color[:, 3] = masonry.colors(kind, units, sd, 0.5), share
        broad = fbm2(s / 0.6, b / 0.6, sd + 91, 3)
        out = out + 0.0022 * fbm2(s / 0.03, b / 0.03, sd + 92, 3)
        ragged = fbm2(s / 0.07, b / 0.07, sd + 93, 3)
        wish = 1.15 * p.green + 1.3 * broad - 0.45 + 0.8 * share
        # It sits on the top and hangs over the edge a little.
        green = np.clip(smoothstep(0.0, 0.45, wish) * (0.75 + 1.2 * ragged) * smoothstep(1.25, 0.9, np.abs(across) + 0.35 * ragged), 0.0, 1.0)
        out = out + (0.014 + 0.010 * ragged) * smoothstep(0.30, 0.8, green)
        dark = np.clip(0.45 + 0.9 * broad, 0.0, 1.0) * (0.3 + 0.7 * p.streaks)
        zero = np.zeros(s.size)
        return Face(out, color, green, zero, np.clip(0.4 + broad, 0.0, 1.0), dark, zero, p.lichen * np.clip(1.0 + 1.3 * broad - green, 0.0, 1.5))

    def cap_kind(self) -> str:
        p = self.params
        return {"stone": "limestone", "concrete": "concrete"}.get(p.coping, p.stone)
