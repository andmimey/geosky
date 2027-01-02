"""Rock with a history: beds of hard and soft stone that the whole mountain range shares, and the joints that split them.

Steep ground made of noise looks like a crumpled curtain. Real faces are ordered: hard beds stand as cliffs and soft ones lie back as
ledges, the same bed is found again on the next mountain, all of them dip the same way, joints split them into buttresses with chimneys between,
what breaks off lies as scree below, and soil, brush and snow lie where the beds lie back. All of that follows from one pile of
beds and one set of joints, which are worked out here from a few numbers and a seed.

    "terrain": {"preset": "mountains", "geology": "limestone"}
    "terrain": {"preset": "mountains", "geology": {"preset": "sandstone", "dip": 2, "thickness": [10, 60]}}

Needs no Blender. The shader part is ``_beds`` in :mod:`geosky.ground.terrain_material`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import environments
from ..paramset import P, ParamSet
from . import terrain_erosion as erosion
from .terrain_noise import hash2, noise2
from .terrain_shape import Grid, smoothstep


@dataclass
class GeologyParams(ParamSet):
    thickness: list = P([22.0, 150.0], doc="Thinnest and thickest bed in meters. Thick beds make a few great walls, thin ones many steps.", group="beds")
    dip: float = P(5.0, 0.0, 60.0, "How far the beds are tilted, in degrees. 0 to 3 is a table land with level lines, 5 to 15 lines that run slowly down a wall, 30 and more slanting slabs.", "beds")
    dip_toward: float = P(20.0, 0.0, 360.0, "Compass bearing the beds dip toward. A wall along that bearing shows the lines at their steepest.", "beds")
    fold: float = P(45.0, 0.0, 600.0, "Meters by which the beds are bent up and down over a few kilometers.", "beds")
    faults: float = P(35.0, 0.0, 400.0, "Meters by which the beds are thrown where the range is broken, every kilometer or two.", "beds")
    contrast: float = P(7.0, 1.0, 20.0, "How many times steeper hard beds stand than soft ones. 1 has no cliffs and ledges, 4 a worn mountain, 8 and more walls with ledges between them.", "beds")
    joints: float = P(1.0, 0.0, 2.5, "Strength of the joints that split the beds into buttresses and blocks with chimneys between them.", "joints")
    joint_bearing: float = P(24.0, 0.0, 180.0, "Compass bearing of the joints. The second set stands across it.", "joints")
    ledges: float = P(0.8, 0.0, 2.0, "Small ledges of thin beds, a few meters high, on slopes near the camera.", "joints")
    from_slope: float = P(28.0, 5.0, 60.0, "Slope in degrees from which rock comes out. Lower it for bare mountains, raise it where soil and forest hold steep ground.", "cover")
    bare_above: float | None = P(None, -3000.0, 4000.0, "Height in meters below which soil and forest have kept the slopes, so that they stay smooth. Empty for rock down to the foot.", "cover")
    soil_slope: float = P(41.0, 10.0, 80.0, "Steepest slope in degrees that holds soil and plants. 41 for dry mountains, 46 for brush that climbs, 60 for wet wooded ones.", "cover")
    benches: float = P(0.7, 0.0, 1.0, "How clearly plants keep to the soft beds, so that hard ones come out as bands of stone along the slope.", "cover")
    colors: list | None = P(None, doc="Colors of the beds as linear RGB, from 1 to 8 of them; every bed gets one. Rock in the sun is darker than one thinks: about 0.10 to 0.17.", group="cover")
    evenness: float = P(0.4, 0.0, 1.0, "How far weathering has evened out the colors of the beds. 0 shows every bed in its own, 1 makes one color of them.", "cover")


PRESETS: dict[str, dict] = {
    "limestone": {
        "description": "Gray-tan limestone with red and green mudstone between: pale walls, brown ledges, bands of brush along the slope.",
        "environments": ["mountain"],
        "thickness": [22.0, 150.0], "dip": 5.0, "contrast": 8.0, "colors": [[0.122, 0.101, 0.083], [0.104, 0.064, 0.050], [0.112, 0.091, 0.075], [0.075, 0.070, 0.060], [0.096, 0.069, 0.055], [0.140, 0.119, 0.098]],
    },
    "sandstone": {
        "description": "Level beds of red and buff sandstone: table mountains, steps and long straight ledges.",
        "environments": ["desert", "mountain"],
        "thickness": [15.0, 110.0], "dip": 1.5, "fold": 12.0, "contrast": 12.0, "joints": 1.2, "evenness": 0.3,
        "colors": [[0.300, 0.140, 0.075], [0.230, 0.095, 0.050], [0.340, 0.215, 0.130], [0.260, 0.120, 0.068]],
    },
    "schist": {
        "description": "Dark, steeply tilted slate and schist: slanting slabs, sharp broken ribs, little difference from bed to bed.",
        "environments": ["mountain", "coast", "tundra"],
        "thickness": [10.0, 60.0], "dip": 38.0, "fold": 120.0, "contrast": 3.0, "joints": 1.3, "benches": 0.4,
        "colors": [[0.088, 0.086, 0.084], [0.072, 0.074, 0.076], [0.106, 0.098, 0.090], [0.090, 0.092, 0.084]],
    },
    "granite": {
        "description": "Massive gray granite without beds: great smooth faces split by joints into pillars and blocks.",
        "environments": ["mountain", "coast", "forest"],
        "thickness": [120.0, 400.0], "dip": 0.0, "fold": 0.0, "faults": 0.0, "contrast": 1.6, "joints": 1.8, "ledges": 0.25, "benches": 0.2, "evenness": 0.7,
        "colors": [[0.185, 0.178, 0.168], [0.160, 0.152, 0.145], [0.205, 0.192, 0.178]],
    },
    "gray_alps": {
        "description": "Pale gray limestone peaks over wet, wooded slopes: soil and forest hold the lower mountains, bare rock stands above them.",
        "environments": ["mountain", "forest"],
        "thickness": [30.0, 160.0], "dip": 12.0, "dip_toward": 60.0, "fold": 80.0, "contrast": 4.0, "from_slope": 29.0, "soil_slope": 58.0, "benches": 0.3,
        "colors": [[0.230, 0.220, 0.205], [0.200, 0.188, 0.175], [0.245, 0.230, 0.210], [0.175, 0.165, 0.155]],
    },
}


def resolve(spec) -> GeologyParams:
    """Parameters from a spec: a preset name, or a dict with an optional preset plus overrides."""
    spec = {"preset": spec} if isinstance(spec, str) else dict(spec or {})
    name = spec.pop("preset", "limestone")
    if name not in PRESETS:
        raise ValueError(f"Unknown geology {name!r}. Known: {sorted(PRESETS)}")
    values = environments.values(PRESETS[name])
    values.update(spec)
    p = GeologyParams.from_dict(values)
    if len(p.thickness) != 2 or not 0.5 <= p.thickness[0] <= p.thickness[1]:
        raise ValueError(f"geology.thickness needs the thinnest and the thickest bed in meters, got {p.thickness}")
    if not p.colors or len(p.colors) > 8 or any(len(c) != 3 for c in p.colors):
        raise ValueError("geology.colors needs 1 to 8 colors of three numbers")
    return p


#: Landforms with rock to cut beds into. Land with a layout is worked out as hills or mountains, whatever landform was named.
LANDFORMS = ("hills", "mountains", "lake", "coast")


def applies(terrain) -> bool:
    """Whether land with these terrain parameters has beds. The one place that decides it, for the land, the shader and the advice."""
    return terrain.geology is not None and terrain.landform in LANDFORMS


def mean_color(p: GeologyParams) -> tuple:
    """The color of the beds together, which is that of the scree they feed."""
    return tuple(float(v) for v in np.mean(np.array(p.colors, float), axis=0))


# ------------------------------------------------------------------------------------------------- the pile of beds


class Beds:
    """The beds and joints of one range: where a point lies in them, and what they do to the land."""

    def __init__(self, p: GeologyParams, seed: int):
        self.p, self.seed = p, int(seed)
        self.edges, self.hard, self.tone = self._pile(p.thickness, seed)
        self.thin = self._pile([max(0.25 * p.thickness[0], 3.0), max(0.2 * p.thickness[1], 8.0)], seed + 9)

    @staticmethod
    def _pile(span, seed: int):
        """Heights of the contacts, and for each bed its hardness (0 to 1) and a number that picks its color."""
        rng = np.random.default_rng([seed & 0xFFFFFFFF, 77])
        edges, hard, tone = [-6000.0], [], []
        strong = rng.random() < 0.5
        while edges[-1] < 9000.0:
            thick = span[0] * (span[1] / span[0]) ** rng.random()
            h = rng.uniform(0.7, 1.0) if strong else rng.uniform(0.0, 0.4)
            strong = not strong if rng.random() < 0.86 else strong
            edges.append(edges[-1] + thick * (1.0 if h > 0.5 else 1.3))
            hard.append(h)
            tone.append(rng.random())
        return np.array(edges), np.array(hard), np.array(tone)

    def level(self, x, y, z):
        """Where in the pile a point lies, in meters. The pile dips, is gently folded, and is thrown by a few faults."""
        p, toward = self.p, np.radians(self.p.dip_toward)
        level = z + np.tan(np.radians(p.dip)) * (x * np.sin(toward) + y * np.cos(toward)) + p.fold * 2.0 * noise2(x / 2600.0, y / 2600.0, self.seed + 60)
        if p.faults > 0.0:
            strike = (x * np.cos(toward) - y * np.sin(toward)) + 60.0 * noise2(x / 500.0, y / 500.0, self.seed + 61)
            for at, throw in ((-3900.0, 0.7), (-1500.0, 1.0), (700.0, -0.8), (2400.0, 1.15), (4300.0, -1.0)):
                level = level + p.faults * throw * smoothstep(at - 15.0, at + 15.0, strike)
        return level

    def hardness(self, level):
        """0 to 1, without a jump from bed to bed."""
        return np.interp(level, 0.5 * (self.edges[1:] + self.edges[:-1]), self.hard).astype(np.float32)

    def which(self, level):
        return np.clip(np.searchsorted(self.edges, level) - 1, 0, len(self.hard) - 1)

    def color(self, level) -> np.ndarray:
        """Linear RGB of the bed at each level."""
        table = np.array(self.p.colors, np.float32)
        own = table[np.minimum((self.tone[self.which(level)] * len(table)).astype(int), len(table) - 1)]
        return own + (table.mean(axis=0) - own) * self.p.evenness


def terraced(level, edges, hard, contrast):
    """Where a level ends up when hard beds stand steep and soft ones lie back: the same height gained over fewer or more meters of slope.

    Over a few hundred meters nothing is gained or lost."""
    thick = np.diff(edges)
    run = thick / contrast ** (hard - 0.5)                        # meters of even slope that each bed takes up
    kernel = np.hanning(11)[1:-1]
    run = run * np.convolve(thick, kernel, "same") / np.convolve(run, kernel, "same")
    there = edges[0] + np.concatenate([[0.0], np.cumsum(run)])
    there = there - np.convolve(np.pad(there - edges, 12, "edge"), np.ones(25) / 25.0, "valid")
    there = np.maximum.accumulate(there + 1e-3 * np.arange(len(there)))
    return np.interp(level, there, edges).astype(np.float32)


# -------------------------------------------------------------------------------------------- what it does to the land


def cut(beds: Beds, grid: Grid, calm, rng, slides: int = 40, sea: float | None = None) -> None:
    """Cut cliffs, ledges and chimneys into the steep ground of an eroded grid, and let what is loose slide to its angle of rest.

    A grid too coarse to hold the beds keeps its shape: cutting would only blur it. There the shader draws them (:func:`carried`).

    The grid gets the layers ``rock`` (where beds stand out), ``fallen`` (1 where loose stone has come to lie, -1 where it has gone) and ``steep``, in degrees.
    ``calm`` is 1 where the ground is to stay as it is."""
    p, seed, cell, z = beds.p, beds.seed, grid.cell, grid.z
    x, y = grid.mesh_axes()
    grade = np.hypot(*np.gradient(erosion.blur(z, max(18.0 / cell, 1.0)), cell))
    start = np.tan(np.radians(p.from_slope))
    rock = smoothstep(start, start + 0.33, grade) * (1.0 - calm)
    if p.bare_above is not None:                                # soil and forest have kept the lower slopes
        rock = rock * smoothstep(p.bare_above - 130.0, p.bare_above + 170.0, z + 90.0 * noise2(x / 420.0, y / 420.0, seed + 72))
    if cell > min(0.25 * p.thickness[1], 40.0):
        grid.layers["rock"], grid.layers["fallen"] = np.asarray(rock * 0.8, np.float32), np.zeros_like(z, np.float32)
        steepness(grid)
        return
    plain = beds.level(x, y, z)
    # joints split every bed into blocks that stand forward and back, other blocks in every bed, and chimneys run down between them
    ribs, which = np.zeros_like(z), beds.which(plain)
    bend_x, bend_y = noise2(x / 300.0, y / 300.0, seed + 66), noise2(x / 300.0, y / 300.0, seed + 67)
    turn = np.radians(p.joint_bearing)
    c, s = np.cos(turn), np.sin(turn)
    for k, (wide, high) in enumerate(((240.0, 34.0), (88.0, 19.0), (33.0, 9.0))):
        if p.joints > 0.0 and wide > 3.0 * cell:
            u = (c * x + s * y) / wide + 0.5 * bend_x + 0.22 * noise2(x / (0.9 * wide), y / (0.9 * wide), seed + 68 + k)
            v = (c * y - s * x) / (1.4 * wide) + 0.5 * bend_y + 0.22 * noise2(x / (0.9 * wide), y / (0.9 * wide), seed + 74 + k)
            block = hash2(np.floor(u) + (53 * which if k else 0), np.floor(v), seed + 63 + k, min(k, 1))
            edge = np.minimum(np.abs(u - np.round(u)), np.abs(v - np.round(v)) * 1.4)
            chimney = smoothstep(0.10, 0.0, edge) * (hash2(np.round(u), np.floor(v), seed + 163 + k, 2) > 0.45)
            ribs += high * (1.5 * (block - 0.5) - 0.8 * chimney)
    level = plain + p.joints * ribs * rock
    step = terraced(level, beds.edges, beds.hard, p.contrast) - level
    patch = 0.35 + 0.65 * smoothstep(-0.45, 0.15, noise2(x / 640.0, y / 640.0, seed + 70) + 0.5 * noise2(x / 190.0, y / 190.0, seed + 71))    # no bed is hard everywhere
    new = (z + (step * patch + 0.35 * p.joints * ribs) * rock).astype(np.float32)
    worn = erosion.incise(new, cell, np.zeros_like(new), 4, 0.03, 0.3 * cell, np.tan(np.radians(78.0)), rng, sea=sea)
    new = new + (worn - new) * np.clip(4.0 * rock, 0.0, 1.0)
    standing = rock * patch
    firm = np.tan(np.radians(36.0 + 40.0 * standing * smoothstep(0.35, 0.75, beds.hardness(beds.level(x, y, new))) + 9.0 * standing)).astype(np.float32)
    firm = np.where(rock > 0.02, firm, np.maximum(firm, grade + 0.2))          # only what comes off the rock slides
    grid.z = erosion.slump(new.astype(np.float32), cell, firm.astype(np.float32), slides)
    grid.layers["rock"] = standing.astype(np.float32)
    grid.layers["fallen"] = (np.clip((grid.z - z) / 6.0, -1.0, 1.0) * smoothstep(0.0, 0.1, erosion.blur(rock, 60.0 / cell))).astype(np.float32)
    steepness(grid)


def steepness(grid: Grid) -> None:
    grid.layers["steep"] = np.degrees(np.arctan(np.hypot(*np.gradient(erosion.blur(grid.z, 0.8), grid.cell)))).astype(np.float32)


def carried(cell) -> np.ndarray:
    """1 where the mesh is fine enough to carry blocks and thin beds itself, 0 where the shader has to draw them."""
    return smoothstep(10.0, 3.0, np.asarray(cell, np.float32))


def _blocks(u, v, w, side, top, seed: int) -> np.ndarray:
    """A number from 0 to 1 for every block of a lattice, with the step from block to block spread over ``side`` of a block across and ``top`` of one up.

    A step within one cell would turn into a comb of teeth wherever it runs askew to the mesh."""
    out = np.zeros(np.shape(u), np.float32)
    near = []
    for q, wide in ((u, side), (v, side), (w, top)):
        line = np.round(q)
        near.append((line, smoothstep(-0.5, 0.5, (q - line) / wide)))
    for i in (0, 1):
        for j in (0, 1):
            for h in (0, 1):
                share = np.ones(np.shape(u), np.float32)
                for (_, t), one in zip(near, (i, j, h)):
                    share = share * (t if one else 1.0 - t)
                out += share * hash2(near[0][0] - 1 + i + 53 * (near[2][0] - 1 + h), near[1][0] - 1 + j + 7 * (near[2][0] - 1 + h), seed, 1)
    return out


def refine(beds: Beds, x, y, z, cell, rock, fallen, steep) -> np.ndarray:
    """Heights with the blocks, cracks and thin beds that are too small for the grids, as fine as the mesh can carry them."""
    p, seed = beds.p, beds.seed
    shape = np.shape(z)
    x, y, z, cell, rock, fallen, steep = (np.broadcast_to(np.asarray(v, t), shape).ravel() for v, t in
                                          ((x, np.float64), (y, np.float64), (z, np.float32), (cell, np.float32), (rock, np.float32), (fallen, np.float32), (steep, np.float32)))
    out = z.copy()
    at = np.nonzero((rock > 0.02) & (cell < 40.0))[0]
    for i in range(0, len(at), 400000):
        k = at[i:i + 400000]
        a, b, c, d = x[k], y[k], z[k], cell[k]
        fine = np.zeros(len(k), np.float32)
        for n, (wide, high) in enumerate(((33.0, 5.0), (14.0, 2.6), (6.0, 1.2))):
            u, v = a / wide + 0.3 * noise2(a / wide, b / wide, seed + 440 + n), b / wide + 0.3 * noise2(a / wide, b / wide, seed + 450 + n)
            rise = 0.8 * wide
            edge = np.maximum(2.5 * d / wide, 0.06)
            block = _blocks(u, v, c / rise, edge, np.clip(edge * np.tan(np.radians(steep[k])) * wide / rise, 0.06, 1.0), seed + 460 + n) - 0.5
            fine += 3.0 * p.joints * high * block * smoothstep(2.2, 4.5, wide / d)
        out[k] += fine * np.clip(1.25 * rock[k], 0.0, 1.0)
    at = np.nonzero((steep > 20.0) & (cell < 9.0))[0] if p.ledges > 0.0 else at[:0]
    edges, hard, _ = beds.thin
    for i in range(0, len(at), 400000):                          # thin beds: the slope goes down in small steps that run along it
        k = at[i:i + 400000]
        a, b = x[k], y[k]
        level = beds.level(a, b, out[k]) + 1.6 * noise2(a / 21.0, b / 21.0, seed + 480)
        step = terraced(level, edges, hard, min(p.contrast, 4.0)) - level
        here = smoothstep(20.0, 31.0, steep[k]) * smoothstep(9.0, 4.0, cell[k]) * (1.0 - 0.75 * smoothstep(0.1, 0.6, fallen[k]))
        here = here * smoothstep(-0.5, 0.1, noise2(a / 260.0, b / 260.0, seed + 481) + 0.5 * noise2(a / 60.0, b / 60.0, seed + 482))
        if p.bare_above is not None:
            here = here * np.clip(4.0 * rock[k], 0.0, 1.0)
        out[k] += np.clip(p.ledges * step, -9.0, 9.0) * here
    return out.reshape(shape).astype(np.float32)


def cover(beds: Beds, x, y, z, slope, rock, fallen, hollow, cell=1.0) -> dict[str, np.ndarray]:
    """Layers for the shader: ``stone``, the share of the ground without soil, ``face``, how much of that is standing rock and not scree,
    ``level``, the place in the pile of beds, ``coarse``, 1 where the mesh is too coarse for the blocks, and the color of the bed as ``bed_r``, ``bed_g`` and ``bed_b``. ``slope`` is in degrees."""
    p, seed = beds.p, beds.seed
    level = beds.level(x, y, z).astype(np.float32)
    patch = noise2(x / 230.0, y / 230.0, seed + 310) + 0.6 * noise2(x / 71.0, y / 71.0, seed + 311) + 0.45 * noise2(x / 22.0, y / 22.0, seed + 312)
    soil = smoothstep(p.soil_slope, p.soil_slope - 13.0, slope + 7.0 * patch - 7.0 * hollow) * (1.0 - 0.85 * smoothstep(0.35, 0.8, rock))
    # soil stays on the soft beds, the hard ones come out as bands of stone that run along the slope
    soil = soil * (1.0 - p.benches * smoothstep(0.45, 0.8, beds.hardness(level)) * smoothstep(12.0, 24.0, slope) * (1.0 if p.bare_above is None else np.clip(3.0 * rock, 0.0, 1.0)))
    deposit = np.clip(smoothstep(0.05, 0.5, fallen) + smoothstep(44.0, 33.0, slope), 0.0, 1.0)
    face = np.clip(0.25 + 1.1 * rock - 0.55 * deposit + 0.35 * smoothstep(38.0, 50.0, slope), 0.0, 1.0)
    color = beds.color(level + 5.0 * noise2(x / 45.0, y / 45.0, seed + 300))
    return {"stone": (1.0 - soil).astype(np.float32), "face": face.astype(np.float32), "level": level,
            "coarse": np.broadcast_to(1.0 - carried(cell), np.shape(level)).astype(np.float32), **{f"bed_{c}": color[..., k].astype(np.float32) for k, c in enumerate("rgb")}}
