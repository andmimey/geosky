"""The floor of a wood: what the trees have dropped, what grows over it, and the bare places. NumPy only;
:mod:`geosky.ground.floor_build` draws it.

A forest floor is no lawn. Leaves lie where the last wind left them: deep in hollows and against roots, thin on knolls. Those of this
autumn lie loose and bright on top of the flat brown mat of the year before, and under both is black crumbling earth, which shows near
trunks, where rain runs down the bark, and on paths. Moss takes the places that stay damp and that leaves slide off: knolls, the
feet of trunks and the roots, which run out from every large tree and dip under. :class:`Floor` works out how much of each
there is at any place.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..paramset import P, ParamSet
from .terrain_noise import fbm2, hash2, noise2
from .terrain_shape import smoothstep

FLOOR = "geosky_floor"           # on the land: 1 where it is forest floor
CLEAR = "geosky_glade"           # on the land: the share of plants that find room between the leaves


@dataclass
class FloorParams(ParamSet):
    """How thickly a wood has covered its floor, and with what."""

    leaves: float = P(0.85, 0.0, 1.5, "How thickly leaves lie. 0.3 thin, with earth and moss between, 0.85 an oak or beech wood, 1.3 knee-deep drifts in a hollow. Needles instead where conifers stand.", "litter")
    fresh: float | None = P(None, 0.0, 1.0, "Share of them that fell this autumn and lie loose and bright on the old brown ones. Empty: by the time of year, none in summer and most of them in November.", "litter")
    species: dict | None = P(None, doc="Whose leaves they are, as {\"beech\": 3, \"english_oak\": 1}. Empty: of the trees that stand there, each around itself.", group="litter")
    curl: float = P(0.7, 0.0, 2.0, "How far dry leaves have curled. 0 pressed flat by snow or rain, 0.7 dry autumn days.", "litter")
    twigs: float = P(7.0, 0.0, 60.0, "Fallen twigs per square meter.", "litter")
    branches: float = P(0.06, 0.0, 2.0, "Fallen branches per square meter, as long as an arm or more.", "litter")
    moss: float = P(0.45, 0.0, 1.0, "How much of the floor is moss. 0.2 on dry ground, 0.45 in a damp wood, 0.9 in a wet spruce wood.", "growth")
    bare: float = P(0.25, 0.0, 1.0, "How much earth shows: round trunks, on knolls and in scrapes.", "earth")
    path: list | None = P(None, doc="Points [x, y] of a trodden path of bare earth, half a meter wide.", group="earth")
    roots: float = P(0.6, 0.0, 1.5, "How far the roots of large trees stand out of the ground.", "earth")
    relief: float = P(0.5, 0.0, 2.0, "Unevenness of the ground: knolls and hollows a step or two across.", "earth")
    patches: float = P(1.6, 0.3, 20.0, "Size in meters of the patches in which litter, moss and earth alternate.", "earth")
    wet: float = P(0.2, 0.0, 1.0, "Dampness. Wet litter is darker, flatter and shines.", "earth")
    branchlets: float = P(0.0, 0.0, 400.0, "Dead branchlets with their brown needles per square meter, as conifers shed them. 15 in an ordinary spruce wood, 60 for the thick red litter under redwoods.", "fallen")
    logs: float = P(0.0, 0.0, 400.0, "Fallen trunks on each hectare (100 by 100 m), thrown down at random. 0 in a managed wood, 30 to 100 in an old one. To place one where the picture needs it, use ``fallen``.", "fallen")
    log_length: float = P(12.0, 1.0, 60.0, "Mean length of those trunks in meters.", "fallen")
    log_radius: float = P(0.28, 0.05, 2.0, "Mean radius of those trunks at the thick end, in meters.", "fallen")
    fallen: list = P([], doc="Fallen trunks at places of your own: {\"at\": [x, y] of the middle, \"bearing\": degrees, \"length\": m, \"radius\": m, \"sunk\": share of it in the ground, 0.2}. One or two that lie across the view give a forest floor its scale.", group="fallen")
    ferns: float = P(0.0, 0.0, 6.0, "Ferns per square meter of a drift. 0.5 stand apart, 1.5 close over the ground.", "ferns")
    fern_drifts: float = P(0.35, 0.0, 1.0, "Share of the ground that drifts of ferns cover. Ferns keep together where there is light and water and leave the litter bare elsewhere; 1 spreads them evenly, which looks planted.", "ferns")
    fern_size: float = P(1.0, 0.2, 2.5, "Size of the ferns. 1 is a grown male fern, 1.5 m across and up to the hip; 0.5 for small ones in a dry wood. For other kinds, such as bracken, use ``plants``.", "ferns")
    radius: float = P(90.0, 3.0, 2000.0, "Forest floor reaches this far from the middle of the trees, in meters.", "area")
    center: list | None = P(None, doc="Middle of it, [x, y]. Empty: the middle of the trees, or the first camera where there are none.", group="area")
    reach: float = P(16.0, 2.0, 80.0, "Every leaf is a real one this far from a camera, in meters; fewer beyond, and painted past twice that.", "detail")
    most: int = P(260000, 1000, 2000000, "Most leaves laid out one by one.", "detail")


PRESETS = {
    "leaf_litter": {"description": "The brown floor of a broadleaved wood: last year's leaves, twigs, moss at the feet of the trunks.", "environments": ["forest"]},
    "beech_wood": {"description": "A deep even carpet of copper leaves, little else: under old beeches nothing much grows.", "environments": ["forest"],
                   "leaves": 1.1, "moss": 0.25, "bare": 0.18, "twigs": 5.0, "roots": 0.8},
    "mossy": {"description": "A damp old wood: cushions of moss over roots and earth, leaves caught between them.", "environments": ["forest", "wetland"],
              "leaves": 0.45, "moss": 0.85, "wet": 0.45, "branches": 0.12, "relief": 0.8},
    "needles": {"description": "The dry brown floor of a pine wood: needles, twigs and a little moss.", "environments": ["forest", "mountain"],
                "leaves": 0.9, "species": {"scots_pine": 1}, "moss": 0.3, "twigs": 16.0, "branches": 0.10},
    "redwood": {"description": "Under coast redwoods: red-brown shed branchlets, ferns in drifts, moss on old fallen trunks.", "environments": ["forest", "coast"],
                "leaves": 0.9, "species": {"coast_redwood": 1}, "moss": 0.35, "bare": 0.12, "twigs": 12.0, "branches": 0.12, "branchlets": 60.0,
                "logs": 20.0, "log_length": 15.0, "log_radius": 0.4, "ferns": 0.8, "fern_drifts": 0.40, "reach": 20.0},
}


def resolve(spec: dict | str) -> FloorParams:
    """Parameters for a spec such as ``{"preset": "beech_wood", "moss": 0.4}``."""
    from .. import environments

    spec = {"preset": spec} if isinstance(spec, str) else dict(spec)
    name = spec.pop("preset", "leaf_litter")
    if name not in PRESETS:
        raise ValueError(f"unknown floor preset {name!r}; known: {', '.join(PRESETS)}")
    return FloorParams.from_dict({**environments.values(PRESETS[name]), **spec})


def fresh_share(time: float) -> float:
    """Share of the leaves on the ground that fell in the last autumn and still look it, over the year."""
    days = [0.0, 0.10, 0.25, 0.40, 0.55, 0.74, 0.80, 0.86, 0.92, 1.0]
    share = [0.60, 0.42, 0.22, 0.08, 0.02, 0.02, 0.35, 0.75, 0.80, 0.60]
    return float(np.interp(time % 1.0, days, share))


@dataclass
class Trunk:
    """A tree as its floor knows it: where it stands, the radius of its foot, its crown, and whose leaves it drops. A stone has no crown."""

    x: float
    y: float
    radius: float
    crown: float
    species: str = ""
    needles: bool = False


@dataclass
class Patch:
    """The floor at a set of points: its height over the land in meters, and how much each thing covers (0 to 1)."""

    z: np.ndarray
    litter: np.ndarray
    moss: np.ndarray
    earth: np.ndarray
    root: np.ndarray
    needles: np.ndarray
    along: np.ndarray = field(default_factory=lambda: np.zeros(0))       # meters along a root


class Floor:
    """The floor of one wood."""

    def __init__(self, params: FloorParams, trunks: list[Trunk] = (), seed: int = 0, center=(0.0, 0.0), ground=None, wind: float = 90.0):
        self.params, self.trunks, self.seed, self.ground, self.wind = params, list(trunks), int(seed), ground, wind
        self.off = []                                     # pavements, which the wood leaves free
        self.center = tuple(params.center) if params.center is not None else tuple(center)
        self.roots = [r for n, t in enumerate(self.trunks) for r in self._roots(t, n)] if params.roots > 0.0 else []

    def _roots(self, tree: Trunk, n: int) -> list[dict]:
        """Lines of the large roots of a tree: points, and the radius at each."""
        if tree.radius < 0.06 or tree.crown <= 0.0:
            return []
        rng = np.random.default_rng([self.seed, 17, n])
        out = []
        count = int(rng.integers(5, 9))
        for k in range(count):
            bearing = 2.0 * np.pi * (k + rng.uniform(-0.3, 0.3)) / count
            long, steps = tree.radius * rng.uniform(4.5, 12.0), 28
            turn = np.cumsum(rng.normal(0.0, 0.16, steps)) + bearing
            step = long / steps
            x = tree.x + 0.5 * tree.radius * np.sin(bearing) + np.cumsum(step * np.sin(turn))
            y = tree.y + 0.5 * tree.radius * np.cos(bearing) + np.cumsum(step * np.cos(turn))
            t = np.arange(steps) / steps
            wide = tree.radius * rng.uniform(0.22, 0.40) * (1.0 - t) ** 0.8 + 0.008
            # It comes out of the ground and goes under again.
            over = 1.05 - 1.5 * t + 0.5 * np.sin(2.0 * np.pi * (1.7 * t + rng.random())) * smoothstep(0.1, 0.4, t)
            out.append({"x": x, "y": y, "wide": wide, "over": over, "along": np.arange(steps) * step, "first": n})
        return out

    def within(self, x, y) -> np.ndarray:
        """Meters inside the edge of the wood, negative outside it. The edge is ragged."""
        p = self.params
        away = np.hypot(x - self.center[0], y - self.center[1])
        inside = p.radius * (1.0 - away / p.radius - 0.10 * fbm2(x / 7.0, y / 7.0, self.seed + 1, 3))
        for paved in self.off:
            inside = np.minimum(inside, -paved.within(x, y))
        return inside

    def level(self, x, y) -> np.ndarray:
        """Height of the floor above the land it lies on, without what is smaller than a hand."""
        return self._relief(x, y) * smoothstep(0.0, 2.5, self.within(x, y))

    def height(self, x, y) -> np.ndarray:
        land = self.ground.height_at(x, y) if self.ground is not None else np.zeros(np.shape(x))
        return land + self.level(x, y)

    def _relief(self, x, y) -> np.ndarray:
        """Knolls and hollows, which end where a trunk or a stone stands."""
        free = np.ones(np.shape(x))
        for t in self.trunks:
            free = np.minimum(free, smoothstep(0.9 * t.radius, 3.0 * t.radius + 0.5, np.hypot(x - t.x, y - t.y)))
        return 0.085 * self.params.relief * self._knolls(x, y) * free + 0.02 * free

    def _knolls(self, x, y) -> np.ndarray:
        p = self.params
        return fbm2(x / (1.3 * p.patches), y / (1.3 * p.patches), self.seed + 2, 3)

    def at(self, x, y, spacing=0.0) -> Patch:
        p, s = self.params, self.seed
        x, y = np.asarray(x, float), np.asarray(y, float)
        spacing = np.broadcast_to(np.asarray(spacing, float), x.shape)
        size = p.patches
        knoll = self._knolls(x, y)
        where = fbm2(x / size, y / size, s + 3, 3)
        foot, near = np.zeros(x.shape), np.zeros(x.shape)
        needles = np.zeros(x.shape)
        weight = np.full(x.shape, 1e-6)
        wx, wy = np.sin(np.radians(self.wind)), np.cos(np.radians(self.wind))
        for t in self.trunks:
            dx, dy = x - t.x, y - t.y
            away = np.hypot(dx, dy)
            foot = np.maximum(foot, smoothstep(3.2 * t.radius + 0.25, 1.1 * t.radius, away))
            lee = (dx * wx + dy * wy) / np.maximum(away, 1e-6)
            near = np.maximum(near, smoothstep(5.0 * t.radius + 0.4, 1.3 * t.radius, away) * lee)
            if t.crown <= 0.0:
                continue                                  # a stone
            w = np.exp(-(away / max(0.7 * t.crown, 1.0)) ** 2)
            weight += w
            needles += w * t.needles
        needles = needles / weight if self.trunks else np.full(x.shape, float(bool(p.species) and all(is_conifer(k) for k in p.species)))
        ragged = 0.55 * fbm2(x / 0.24, y / 0.24, s + 4, 3)
        # Roots: a ridge wherever one of them runs above the ground.
        root, ridge, along = np.zeros(x.shape), np.full(x.shape, -1.0), np.zeros(x.shape)
        for line in self.roots:
            far = float(line["wide"].max()) + 0.05
            pick = np.flatnonzero((x > line["x"].min() - far) & (x < line["x"].max() + far) & (y > line["y"].min() - far) & (y < line["y"].max() + far))
            if not pick.size:
                continue
            gap, k = _to_line(x[pick], y[pick], line["x"], line["y"])
            wide, over = np.interp(k, np.arange(len(line["wide"])), line["wide"]), np.interp(k, np.arange(len(line["wide"])), line["over"])
            wide = wide * (1.0 + 0.22 * noise2(k * 0.27 + gap / (2.0 * wide), np.full(k.shape, 3.0 * line["first"]), s + 5))
            high = p.roots * wide * (np.sqrt(np.clip(1.0 - (gap / wide) ** 2, 0.0, 1.0)) * 1.25 + over - 0.9)
            better = (gap < wide) & (high > ridge[pick])
            ridge[pick[better]], along[pick[better]] = high[better], np.interp(k[better], np.arange(len(line["along"])), line["along"])
        root = smoothstep(-0.004, 0.006, ridge)
        earth = smoothstep(0.30, 0.62, p.bare * 1.05 + 0.55 * where - 0.25 * near + 0.55 * foot * (0.3 + p.bare) + 0.35 * ragged - 0.12)
        if p.path:
            line = np.asarray(p.path, float)
            gap, _ = _to_line(x, y, line[:, 0], line[:, 1])
            earth = np.maximum(earth, 0.95 * smoothstep(0.42, 0.20, gap + 0.15 * ragged))
        damp = 0.55 * fbm2(x / (1.7 * size), y / (1.7 * size), s + 6, 2) + 0.45 * knoll + 0.75 * foot + 0.5 * root
        moss = smoothstep(0.20, 0.50, p.moss * 1.15 + 0.55 * damp + 0.35 * ragged - 0.42) * (p.moss > 0.0) * (1.0 - 0.75 * needles * (1.0 - p.moss))
        litter = np.clip(p.leaves * (1.0 - 0.55 * knoll + 0.55 * near) - 0.55 * earth - 0.55 * moss * (1.25 - 0.5 * p.leaves) + 0.4 * ragged * 0.5, 0.0, 1.6)
        fine = smoothstep(0.03, 0.008, spacing)
        z = self._relief(x, y) + 0.02 * p.relief * fbm2(x / 0.35, y / 0.35, s + 7, 3)
        z = z + 0.020 * np.minimum(litter, 1.2) + fine * 0.006 * fbm2(x / 0.045, y / 0.045, s + 8, 3) * (1.0 - moss)
        # Moss grows in cushions: round heads close together.
        heads = _cushions(x / 0.085, y / 0.085, s + 9) if (spacing < 0.03).any() else np.full(x.shape, 0.5)
        z = z + moss * (0.014 + 0.026 * heads * fine + 0.008 * ragged)
        z = z + np.maximum(ridge, 0.0)
        litter = litter * (1.0 - 0.85 * root)
        inside = smoothstep(0.0, 2.5, self.within(x, y))
        return Patch(z * inside, litter * inside, moss * inside, earth * inside, root * inside, needles, along)

    # -------------------------------------------------------------------------------------- pieces
    def whose(self, x, y, pick: np.ndarray) -> np.ndarray:
        """Which kind of leaf each place has: a number into :meth:`kinds`. ``pick`` is a random number for each."""
        names = self.kinds()
        share = np.full((len(names), x.size), 1e-9)
        if self.params.species:
            for k, name in enumerate(names):
                share[k] = float(self.params.species[name])
        else:
            for t in self.trunks:
                away = np.hypot(x - t.x, y - t.y) / max(t.crown, 1.0)
                share[names.index(t.species)] += np.exp(-0.9 * away ** 2) + 0.03 / (1.0 + away ** 2)
        total = np.cumsum(share, axis=0)
        return (pick[None] * total[-1] > total).sum(axis=0).clip(0, len(names) - 1)

    def kinds(self) -> list[str]:
        if self.params.species:
            return [k for k, w in sorted(self.params.species.items()) if w > 0.0] or ["beech"]
        return sorted({t.species for t in self.trunks if t.species}) or ["beech"]

    def scatter(self, views, each: float, reach: float, salt: int, share, most: int | None = None) -> dict:
        """:func:`scatter` with the floor's own seed."""
        return scatter(self.seed, views, each, reach, salt, share, most)


def scatter(seed: int, views, each: float, reach: float, salt: int, share, most: int | None = None) -> dict:
    """Places of loose things: ``each`` per square meter within ``reach`` meters of a view, and fewer beyond. A place has a thing on it or
    not whatever the camera does. ``share(x, y)`` is the part of full density at a place."""
    scale = float(np.sqrt(each))
    found = []
    for view in views:
        far = reach * 2.0
        lo, hi = (np.floor((np.asarray(view.place[:2]) + sign * far) * scale).astype(np.int64) for sign in (-1, 1))
        ahead = -np.asarray(view.turn)[:2, 2]
        level = float(np.linalg.norm(ahead))
        rows = np.arange(lo[1], hi[1] + 1)
        # Bands, so that a wide view does not need every place in memory at once.
        for start in range(0, len(rows), 400):
            i, j = (v.ravel() for v in np.meshgrid(np.arange(lo[0], hi[0] + 1), rows[start:start + 400]))
            dx, dy = (i + 0.5) / scale - view.place[0], (j + 0.5) / scale - view.place[1]
            away = np.hypot(dx, dy)
            keep = (away < far) & (hash2(i, j, seed, salt) < smoothstep(far, 0.8 * reach, away) ** 1.5)
            if level > 0.45:
                forward, side = (dx * ahead[0] + dy * ahead[1]) / level, (dx * ahead[1] - dy * ahead[0]) / level
                keep &= (np.abs(side) < (view.width + abs(view.shift[0])) / level * np.maximum(forward, 0.0) * 1.08 + 0.9) & (forward > -0.8)
            found.append(np.stack([i[keep], j[keep]], axis=1))
    ij = np.unique(np.concatenate(found), axis=0) if found else np.zeros((0, 2), np.int64)
    i, j = ij[:, 0], ij[:, 1]
    x = (i + hash2(i, j, seed, salt + 1)) / scale
    y = (j + hash2(i, j, seed, salt + 2)) / scale
    kept = hash2(i, j, seed, salt + 3) < share(x, y)
    if most is not None and kept.sum() > most:
        kept &= hash2(i, j, seed, salt + 4) < most / kept.sum()
    i, j, x, y = i[kept], j[kept], x[kept], y[kept]
    return {"i": i, "j": j, "x": x, "y": y, "number": lambda n: hash2(i, j, seed, salt + 10 + n)}


def _to_line(x, y, lx: np.ndarray, ly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance of points to a line of points, and the place on it, counted in points."""
    best, place = np.full(np.shape(x), np.inf), np.zeros(np.shape(x))
    for k in range(len(lx) - 1):
        dx, dy = lx[k + 1] - lx[k], ly[k + 1] - ly[k]
        t = np.clip(((x - lx[k]) * dx + (y - ly[k]) * dy) / max(dx * dx + dy * dy, 1e-12), 0.0, 1.0)
        gap = np.hypot(x - lx[k] - t * dx, y - ly[k] - t * dy)
        closer = gap < best
        best, place = np.where(closer, gap, best), np.where(closer, k + t, place)
    return best, place


def _cushions(u, v, seed: int) -> np.ndarray:
    """Round heads of different size pressed together, 0 in the creases and 1 on top."""
    i0, j0 = np.floor(u), np.floor(v)
    high = np.zeros(u.shape)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = i0 + di, j0 + dj
            gap = np.hypot(i + hash2(i, j, seed, 1) - u, j + hash2(i, j, seed, 2) - v)
            wide = 0.55 + 0.6 * hash2(i, j, seed, 3)
            high = np.maximum(high, np.sqrt(np.clip(1.0 - (gap / wide) ** 2, 0.0, 1.0)) * (0.6 + 0.4 * hash2(i, j, seed, 4)))
    return high


NEEDLE_TYPES = ("needle", "bundle", "tuft", "scale")


def foliage_of(species: str):
    """The leaf parameters of a tree species, or of a foliage preset of that name."""
    from ..trees import foliage
    from ..trees.species import SPECIES

    wanted = SPECIES[species].get("foliage", "generic") if species in SPECIES else species
    return foliage._resolve(wanted)[1]


def is_conifer(species: str) -> bool:
    return foliage_of(species).leaf_type in NEEDLE_TYPES


def colors_of(species: str) -> tuple[np.ndarray, np.ndarray]:
    """Colors of the fallen leaves of a species, linear: of this autumn (a few, from bright to brown) and of the year before."""
    from ..trees.leaf_shading import hex_rgb

    p = foliage_of(species)
    if p.leaf_type in NEEDLE_TYPES:
        return np.array([[0.330, 0.190, 0.085], [0.260, 0.145, 0.066], [0.215, 0.125, 0.062]]), np.array([[0.175, 0.112, 0.064], [0.120, 0.080, 0.050]])
    turned = [np.array(hex_rgb(h)[:3], float) for h in (p.autumn_colors or ["#a07a3a", "#7b5a34"])][-4:]
    # A leaf that lies on the ground has lost part of its color to the rain.
    fresh = np.array([0.58 * c + 0.42 * np.array([0.25, 0.170, 0.098]) for c in turned])
    brown = fresh.mean(axis=0)
    old = np.array([0.40 * brown + 0.60 * np.array(c) for c in ([0.150, 0.092, 0.052], [0.095, 0.060, 0.036], [0.205, 0.145, 0.088])])
    return fresh, old


# ------------------------------------------------------------------------------------------- models
def _finer(flat, cell: float):
    """The same flat blade on an even net of ``cell`` blade lengths, so that it can bend smoothly: knots near the margin are moved onto it, and what
    lies outside is cut away. ``edge`` is made anew from the distance to the margin."""
    xy, tris, uv = np.asarray(flat.xy, float), np.asarray(flat.tris), np.asarray(flat.uv, float)
    pairs, count = np.unique(np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
    p, q = xy[pairs[count == 1, 0]], xy[pairs[count == 1, 1]]
    way = q - p

    def inside(points):
        over = (p[:, 1] > points[:, 1:2]) != (q[:, 1] > points[:, 1:2])
        rise = np.where(np.abs(way[:, 1]) > 1e-12, way[:, 1], 1e-12)
        return (over & (points[:, :1] < p[:, 0] + (points[:, 1:2] - p[:, 1]) / rise * way[:, 0])).sum(axis=1) % 2 == 1

    wide = int(np.ceil(np.abs(xy[:, 0]).max() / cell)) + 1
    low, high = int(np.floor(xy[:, 1].min() / cell)) - 1, int(np.ceil(xy[:, 1].max() / cell)) + 1
    columns, rows = np.arange(-wide, wide + 1), np.arange(low, high + 1)
    points = cell * np.stack(np.meshgrid(columns, rows), axis=-1).reshape(-1, 2)
    along = np.clip(((points[:, None] - p) * way).sum(axis=2) / np.maximum((way ** 2).sum(axis=1), 1e-12), 0.0, 1.0)
    foot = p + along[..., None] * way
    gaps = np.linalg.norm(points[:, None] - foot, axis=2)
    first = gaps.argmin(axis=1)
    gap = gaps[np.arange(len(points)), first]
    within = inside(points)
    rim = gap < np.where(within, 0.30, 0.80) * cell
    within |= rim
    points[rim] = foot[np.arange(len(points)), first][rim]
    n = len(columns)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(len(rows) - 1))
    a = (j * n + i).ravel()
    left = (i.ravel() < wide)[:, None]                            # the diagonals run up and out on both sides of the vein
    one = np.where(left, np.stack([a, a + 1, a + n], axis=1), np.stack([a, a + 1, a + n + 1], axis=1))
    two = np.where(left, np.stack([a + 1, a + n + 1, a + n], axis=1), np.stack([a, a + n + 1, a + n], axis=1))
    cut = np.concatenate([one, two])
    cut = cut[within[cut].all(axis=1)]
    e1, e2 = points[cut[:, 1]] - points[cut[:, 0]], points[cut[:, 2]] - points[cut[:, 0]]
    cut = cut[(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] > 0.02 * cell * cell) & inside(points[cut].mean(axis=1))]
    used, back = np.unique(cut, return_inverse=True)
    points, cut = points[used], back.reshape(-1, 3)

    # Every new piece takes its veins from the old triangle below it.
    corner, e1, e2 = xy[tris[:, 0]], xy[tris[:, 1]] - xy[tris[:, 0]], xy[tris[:, 2]] - xy[tris[:, 0]]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    area = np.where(np.abs(area) > 1e-9, area, 1e-9)

    def shares(at, k):
        d = at - corner[k]
        b = (d[..., 0] * e2[k][..., 1] - d[..., 1] * e2[k][..., 0]) / area[k]
        c = (e1[k][..., 0] * d[..., 1] - e1[k][..., 1] * d[..., 0]) / area[k]
        return np.stack([1.0 - b - c, b, c], axis=-1)

    every = np.arange(len(tris))[None]
    under = lambda at: shares(at[:, None], np.broadcast_to(every, (len(at), len(tris)))).min(axis=2).argmax(axis=1)  # noqa: E731
    k = under(points[cut].mean(axis=1))
    new_uv = np.einsum("tcm,tmd->tcd", shares(points[cut], np.repeat(k[:, None], 3, axis=1)), uv[k])
    k = under(points)
    vein = (np.clip(shares(points, k), 0.0, 1.0) * np.asarray(flat.vein, float)[tris[k]]).sum(axis=1)
    gap = np.where(rim[used], 0.0, gap[used])
    return replace(flat, xy=points, tris=cut, uv=new_uv, edge=np.clip(1.0 - gap / max(0.6 * float(gap.max()), 1e-6), 0.0, 1.0), vein=vein)


def leaf(species: str, seed: int, curl: float) -> dict:
    """One fallen leaf lying on the ground: ``points`` with ``edge`` (1 on the margin), ``triangles``, and ``uv`` of their corners (distance from the vein, distance along it).

    Its stalk end points along -y and its upper side up or down. Dry leaves cup along the midrib, roll in from the margins and twist."""
    from ..trees.leaf_parts import bend_blade
    from ..trees.leaf_twigs import outlines

    p = foliage_of(species)
    rng = np.random.default_rng([seed, 23])
    p.detail = "high"
    flat = _finer(outlines(p, rng, 1)[0], 0.034 if p.leaf_type == "simple" else 0.026)
    k = curl * min(rng.gamma(2.2, 0.45), 1.9)
    slim = min(1.0, 0.33 / max(float(np.abs(flat.xy[:, 0]).max()), 0.05)) ** 1.6
    ruffled = replace(flat, edge=flat.edge * smoothstep(0.0, 0.15, np.abs(flat.xy[:, 0])))
    bent = bend_blade(ruffled, fold=rng.uniform(-0.1, 0.45) * min(k, 1.5), curl=-rng.normal(0.55, 0.5) * k, roll=-rng.normal(0.9, 0.9) * k * slim, twist=rng.normal(0.0, 0.45) * k,
                      wave=0.03 + 0.045 * k, wave_phase=rng.uniform(0.0, 6.3))
    # Dry skin shrinks between the veins, which hold it, and the whole blade buckles.
    x, y = flat.xy.T
    ribs = np.abs((((y - np.abs(x) * p.vein_slope) * p.veins + 0.17 * np.sign(x)) % 1.0) - 0.5)
    bent[:, 2] += (0.006 + 0.007 * min(k, 1.0)) * np.sqrt(ribs) * smoothstep(0.0, 0.08, np.abs(x)) * (1.0 - 0.5 * flat.edge)
    bent[:, 2] += 0.05 * k * slim * fbm2(x / 0.45 + 9.1 * (seed % 97), y / 0.45, 5, 2)
    size = p.leaf_length if p.leaf_type != "pinnate" else p.leaf_length * p.leaflet_length
    points = bent * size
    points -= [0.0, 0.5 * size, 0.0]
    edge, uv, tris = np.asarray(flat.edge, float), np.asarray(flat.uv, float), np.asarray(flat.tris)
    # The stalk.
    long = max(p.stalk, 0.05) * size * 0.9
    foot = points[np.argmin(np.abs(flat.xy[:, 1]) + np.abs(flat.xy[:, 0]))]
    way = np.array([rng.normal(0.0, 0.3), -1.0, rng.uniform(0.0, 0.4)])
    line = foot + np.linspace(0.0, 1.0, 4)[:, None] * way * long + np.array([0.0, 0.0, 0.25])[None] * (np.linspace(0.0, 1.0, 4) ** 2)[:, None] * long * rng.normal(0.0, 1.0)
    wide = 0.011 * size
    strip = np.stack([line - [wide, 0, 0], line + [wide, 0, 0.3 * wide]], axis=1).reshape(-1, 3)
    n = len(points)
    faces = np.concatenate([[[2 * k, 2 * k + 1, 2 * k + 3], [2 * k, 2 * k + 3, 2 * k + 2]] for k in range(3)]) + n
    points, tris = np.concatenate([points, strip]), np.concatenate([tris, faces])
    edge, uv = np.concatenate([edge, np.zeros(8)]), np.concatenate([uv, np.zeros((6, 3, 2))])
    if rng.random() < 0.45:
        points, tris, uv = points * [1.0, 1.0, -1.0], tris[:, ::-1], uv[:, ::-1]
    points[:, 2] -= np.quantile(points[:, 2], 0.25)
    return {"points": points, "triangles": tris, "uv": uv, "edge": edge}


def needle_mat(species: str, seed: int, radius: float = 0.05, count: int = 70) -> dict:
    """A handful of fallen needles lying across each other, singly or in the pairs and fives they grew in."""
    p = foliage_of(species)
    rng = np.random.default_rng([seed, 29])
    long = max(p.needle_length, 0.008)
    bundle = 2 if p.leaf_type == "bundle" else 1
    points, tris, edge = [], [], []
    at = radius * np.sqrt(rng.random(count))[:, None] * np.stack([np.cos(a := rng.uniform(0, 2 * np.pi, count)), np.sin(a)], axis=1)
    for k in range(count):
        turn = rng.uniform(0.0, 2.0 * np.pi)
        for side in range(bundle):
            b = turn + (side - 0.5 * (bundle - 1)) * rng.uniform(0.05, 0.5)
            size = long * rng.uniform(0.7, 1.15)
            d = np.array([np.cos(b), np.sin(b)])
            bow = rng.normal(0.0, 0.12)
            wide = 0.00055 + 0.012 * size * (size < 0.03)
            z0, z1 = rng.uniform(0.0, 0.012, 2)
            base = len(points)
            for t in (0.0, 0.5, 1.0):
                mid = at[k] + d * size * t + np.array([-d[1], d[0]]) * bow * size * 4 * t * (1 - t)
                z = z0 + (z1 - z0) * t + 0.002
                w = wide * (1.0 if t < 0.9 else 0.4)
                points += [(*(mid - w * np.array([-d[1], d[0]])), z), (*(mid + w * np.array([-d[1], d[0]])), z + 0.4 * wide)]
                edge += [t, t]
            tris += [(base + 2 * m, base + 2 * m + 1, base + 2 * m + 3) for m in (0, 1)] + [(base + 2 * m, base + 2 * m + 3, base + 2 * m + 2) for m in (0, 1)]
    points = np.array(points)
    return {"points": points, "triangles": np.array(tris), "uv": np.zeros((len(tris), 3, 2)), "edge": np.array(edge)}


def stick(seed: int, long: float, radius: float, forks: int, sides: int = 7) -> dict:
    """A dead twig or branch with the stumps and forks of its own side shoots, lying on the ground. ``rest`` is the place on its bark."""
    rng = np.random.default_rng([seed, 31])
    points, quads, rest, size = [], [], [], []

    def limb(start, way, length, r0, r1, order):
        steps = max(4, int(length / max(0.045 * long, 0.012)))
        turn = np.cumsum(rng.normal(0.0, 0.10, (steps, 2)), axis=0)
        line = [np.array(start, float)]
        for k in range(steps):
            d = np.array([way[0] + turn[k, 0] * -way[1], way[1] + turn[k, 0] * way[0], way[2] + 0.25 * turn[k, 1]])
            line.append(line[-1] + d / np.linalg.norm(d) * length / steps)
        line = np.array(line)
        line[:, 2] = np.maximum(line[:, 2], r1)
        t = np.linspace(0.0, 1.0, steps + 1)
        r = (r0 + (r1 - r0) * t) * (1.0 + 0.10 * rng.normal(size=steps + 1))
        axis = np.gradient(line, axis=0)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        side = np.cross(axis, [0.0, 0.0, 1.0]) + 1e-9
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        up = np.cross(side, axis)
        a = 2.0 * np.pi * np.arange(sides) / sides
        ring = line[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None])
        base = sum(len(q) for q in points)
        points.append(ring.reshape(-1, 3))
        j = np.arange(sides)
        for k in range(steps):
            quads.append(np.stack([base + k * sides + j, base + k * sides + (j + 1) % sides, base + (k + 1) * sides + (j + 1) % sides, base + (k + 1) * sides + j], axis=1))
        rest.append(np.stack([np.tile(r0 * np.cos(a), steps + 1), np.tile(r0 * np.sin(a), steps + 1), np.repeat(t * length, sides)], axis=1))
        size.append(np.repeat(r, sides))
        if order < 2:
            for _ in range(rng.poisson(forks if order == 0 else 0.4 * forks)):
                k = int(rng.integers(1, steps))
                b = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.1)
                d = axis[k]
                out = np.array([d[0] * np.cos(b) - d[1] * np.sin(b), d[0] * np.sin(b) + d[1] * np.cos(b), rng.uniform(-0.1, 0.45)])
                limb(line[k], out, length * rng.uniform(0.06, 0.55) * (1.0 - 0.5 * t[k]), 0.62 * r[k], 0.3 * r1 + 0.0004, order + 1)

    limb((-0.5 * long, 0.0, radius), (1.0, 0.0, 0.0), long, radius, 0.35 * radius, 0)
    return {"points": np.concatenate(points), "quads": np.concatenate(quads), "rest": np.concatenate(rest), "radius": np.concatenate(size)}
