"""Bodies of water: ponds, lakes and the sea.

A body of water is one entry of the ``"water"`` part of a spec: a preset, where it lies, and what is to be different. It is made in two steps, because
other things have to know about it. :func:`plan` finds the ground it covers while the land is still plain numbers, digs a basin
where one is asked for (:mod:`geosky.water.basin`), and so lets trees, grass and rocks see the finished shore. :func:`build` then draws the surface once the
camera stands: wind waves (:mod:`geosky.water.waves`), surf along a beach (:mod:`geosky.water.surf`), and a material that lets light through to the bed and
takes its color from what is in the water (:mod:`geosky.water.optics`, :mod:`geosky.water.look`).

``time`` is in seconds. The surface at any time is worked out from nothing but the seed, so any picture of a sequence can be made on its own,
and pictures close in time look alike.
"""

from __future__ import annotations

import time as clock
from copy import copy
from dataclasses import dataclass, field, replace

import numpy as np

from ..environments import ENVIRONMENTS, values as values_of
from ..paramset import P, ParamSet
from . import basin, optics, sheet, spray, things as standing_things
from .basin import Channel, Pool
from .breakers import Bars, Breakers, Coast, Face
from .river import Running
from .stream import Riffles
from .surf import Beach, Surf
from .waves import PATCHES, Sea, Waves, ease

KINDS = ("still", "sea", "river")
REACH = 42000.0                  # meters to the edge of the sea, as far as the land goes
RINGS = 1.6                      # meters to which ripples run back from a thing that stands in still water
FLAT = 0.015                     # waves lower than this many meters are drawn by the shader alone


@dataclass
class WaterParams(ParamSet):
    # ---------------------------------------------------------------------- place
    kind: str = P("still", doc="still: a pond or lake that fills low ground up to a level. sea: water to the horizon, with surf along its shore. river: the river of the land (river_width of a terrain), given a bed in pools and riffles and a surface that runs.", group="place", choices=KINDS)
    at: list | None = P(None, doc="[x, y] in meters: a place in the water. The hollow there is filled, or a basin is dug around it when radius is given. Without it all ground below level is flooded.", group="place")
    depth: float | None = P(None, 0.02, 500.0, "Greatest depth in meters. With at, the hollow is filled this deep, and the report says so if it runs over before. With radius, how deep the basin is dug. For a sea without land, how deep the water is.", "place")
    radius: float = P(0.0, 0.0, 2000.0, "Digs a basin of about this radius in meters around at, because most land drains and has no hollows. 0 digs nothing and takes the land as it is. 5 to 15 is a pond, 40 to 150 a small lake.", "place")
    level: float | None = P(None, -500.0, 3000.0, "Height of the water in meters, measured from the ground at the stage. Leave it empty with at, which finds it, and on the terrain presets lakeside and coast, which have their own.", "place")
    irregularity: float = P(0.5, 0.0, 1.0, "Outline of a basin that is dug: 0 is a round bowl, 0.5 a natural pond with small bays, 1 a ragged lake that follows the low ground.", "place")

    # ------------------------------------------------------------------- in the water
    peat: float = P(0.3, 0.0, 40.0, "Brown matter washed out of soil and leaves, as blue light absorbed per meter. 0.02 open sea, 0.1 a clear mountain lake, 1.5 a pond, 5 tea-colored, 15 a black bog pool.", "content")
    algae: float = P(2.0, 0.0, 300.0, "Milligrams of chlorophyll per cubic meter. 0.2 blue sea, 2 a clean lake or coast, 15 a pond in summer, 80 green water.", "content")
    silt: float = P(1.0, 0.0, 2000.0, "Grams of fine rock per cubic meter. 0.3 clear, 5 a little cloudy, 60 a silty river, 300 a flood. It makes water pale and hides the bed.", "content")
    silt_tone: float = P(0.5, 0.0, 1.0, "Color of the silt: 0 pale rock flour from a glacier, which gives turquoise and then milky water, 1 brown soil.", "content")

    # ------------------------------------------------------------------------ surface
    time: float = P(0.0, -100000.0, 100000.0, "Moment to show, in seconds. The surface moves on smoothly with it; film it with a sequence, 0.04 a picture for real time. The same value always gives the same water.", "surface")
    wind_speed: float = P(3.0, 0.0, 30.0, "Meters a second. Below 1 water is a mirror, 2 to 4 ripples a lake, 6 raises waves on a lake and the first whitecaps at sea, 14 is a gale. It also sets how wide the sun's glitter spreads.", "surface")
    wind_direction: float = P(90.0, 0.0, 360.0, "Compass bearing the wind blows toward, as for grass. Waves run that way.", "surface")
    fetch: float | None = P(None, 1.0, 1000000.0, "Meters of open water the wind has blown over. More gives longer, higher waves. Leave it empty to take it from the size of the water.", "surface")
    patchiness: float = P(0.5, 0.0, 1.0, "How unevenly the wind touches the water: 0 ruffles it alike everywhere, 0.5 leaves smooth lanes between ruffled ones, 1 has patches like a mirror. The patches drift with the wind.", "surface")
    swell: float = P(0.0, 0.0, 12.0, "For the sea: height in meters of long waves that arrive from far away whatever the wind here does. These are the waves that break on the shore. 0.5 gentle, 1.2 an ordinary day on an open coast, 3 heavy surf.", "surface")
    swell_direction: float | None = P(None, 0.0, 360.0, "Compass bearing the swell runs toward. Leave it empty to let it come in toward the land, a little aslant.", "surface")
    swell_period: float = P(8.0, 3.0, 20.0, "Seconds from one swell wave to the next. Longer waves stand farther apart and run higher up the beach.", "surface")

    wakes: float = P(0.0, 0.0, 1.5, "What the water does around rocks, trunks and stems that stand in it: rings and a calm lee on a lake, surge and a skirt of foam in the sea, water held up in front and a wake behind in a river, and stone that is dark and wet above the waterline. 0 leaves the water alone, 1 is what such water does.", "surface")

    # --------------------------------------------------------------------------- surf
    surf: str = P("even", doc="How waves come ashore. even: one like the other, rising and falling into foam. breaking: every crest has its own height along its length and arrives in sets, breaks first where it is highest and the water shallowest, curls over on a steep bed and spills on a gentle one, and runs up the sand as far as its own size takes it.", group="surf", choices=("even", "breaking"))
    sets: float = P(1.0, 0.0, 1.5, "With surf breaking: how unequal the waves are. 0 gives a machine's waves, 1 sets of high ones with lulls between.", "surf")
    bars: float = P(0.7, 0.0, 1.0, "With surf breaking: bars of sand under the surf, in crescents with gaps. They make the first line of breakers, far out and in pieces, and calmer water behind it. 0 leaves the bed even, so that all waves break close to the shore.", "surf")
    curl: float | None = P(None, 0.0, 1.0, "With surf breaking: 0 lets every wave spill, 1 makes every wave plunge with a hollow front. Leave it empty to let the slope of the bed decide, as it does on a real beach.", "surf")
    spray: float = P(1.0, 0.0, 3.0, "With surf breaking: amount of drops and shreds of foam thrown up where waves break. 0 for none.", "surf")

    # ------------------------------------------------------------------------- river
    riffles: float = P(0.7, 0.0, 1.0, "For a river: how far its bed rises to shallow bars of gravel, five to seven widths apart, with deep pools between them. 0 leaves the bed as the land made it.", "river")
    liveliness: float = P(1.0, 0.0, 2.0, "For a river: height of the waves that stand over its shallows and of the swirls it carries along. Their places and speeds follow from the depth and the fall. 0 for a smooth surface.", "river")

    # -------------------------------------------------------------------------- shore
    bed: float = P(0.5, 0.0, 1.0, "What covers the shore and the shallows: 0 clean sand, 0.5 sand with stones, 1 pebbles.", "shore")
    mud: float = P(0.0, 0.0, 1.0, "Dark mud in place of sand: 0 none, 0.7 the edge of a pond, 1 a bog.", "shore")
    pale_sand: float = P(0.0, 0.0, 1.0, "Color of the sand: 0 yellow-brown, 1 white as on a coral shore. Pale sand is what makes clear shallow water turquoise.", "shore")
    beach: float = P(0.1, 0.0, 1.0, "Height of the bare strip above the water, about 1.6 meters at 1. 0 lets the turf come down to the water.", "shore")
    margin: float = P(0.0, 0.0, 1.0, "For a pond or lake: how soft and uneven its edge is. 0 is a clean cut. 1 has a low wet shelf, a waterline that runs in and out around tussocks, shallows over mud, and grass that grows into the water in one place and leaves dark earth bare in the next. Seen from close by it needs a fine mesh: put the stage of the terrain near the shore and give it a fine_cell of 0.05.", "shore")
    beach_slope: float = P(0.05, 0.0, 0.2, "For the sea: slope of the sand where waves run up it. Flatter land is made steeper near the water, up to three times, and with surf breaking up to twelve times, because waves pile up sand. 0.02 is a wide flat strand with many lines of breakers, 0.05 an ordinary beach, 0.1 a steep one where waves break at your feet, 0 leaves the land alone.", "shore")
    foam: float = P(1.0, 0.0, 2.0, "Amount of foam from breaking waves and whitecaps. 0 for none.", "shore")
    light_net: float = P(0.7, 0.0, 1.0, "Strength of the moving net of bright lines that the waves throw on a shallow bed in the sun. 1 is what a flat, clean bed shows.", "shore")

    # --------------------------------------------------------------------------- mesh
    fineness: float = P(1.0, 0.2, 3.0, "Density of the mesh that carries the waves. 1 gives cells about three pixels wide in the first camera's picture.", "mesh")


_SEA = {"kind": "sea", "wind_speed": 6.0, "swell": 1.0, "peat": 0.06, "algae": 1.2, "silt": 0.6, "silt_tone": 0.4, "bed": 0.1, "beach": 1.0, "irregularity": 0.0,
        "patchiness": 0.3}

_RIVER = {"kind": "river", "wind_speed": 2.0, "bed": 1.0, "beach": 0.0, "light_net": 0.0, "patchiness": 0.0, "wakes": 1.0}

PRESETS: dict[str, dict] = {
    "pond": {
        "description": "A meadow pond some 18 m across: greenish brown, muddy at the edge, ripples in lanes with still water between.",
        "environments": ["meadow", "forest", "wetland", "city"],
        "radius": 9.0, "depth": 1.5, "peat": 1.4, "algae": 10.0, "silt": 3.0, "wind_speed": 1.7, "patchiness": 0.7, "bed": 0.25, "mud": 0.7, "beach": 0.0,
    },
    "natural_pond": {
        "description": "A pond that nobody keeps: an uneven edge with tussocks and wet dark earth, brown shallows over mud, and rings around what stands in it.",
        "environments": ["meadow", "forest", "wetland"],
        "radius": 9.0, "depth": 1.4, "irregularity": 0.65, "peat": 1.1, "algae": 7.0, "silt": 2.0, "wind_speed": 1.5, "patchiness": 0.7, "bed": 0.2, "mud": 0.8, "beach": 0.0, "margin": 1.0, "wakes": 1.0,
    },
    "stony_lake": {
        "description": "A clear lake with rocks in its shallows: ripples thrown back from them, still water in their lee, and wet stone above the waterline.",
        "environments": ["mountain", "forest", "tundra"],
        "peat": 0.12, "algae": 1.0, "silt": 0.5, "silt_tone": 0.2, "wind_speed": 2.2, "patchiness": 0.6, "bed": 1.0, "beach": 0.12, "margin": 0.5, "wakes": 1.0,
    },
    "lake": {
        "description": "An ordinary lake in a light breeze, clear for some meters, with a stony shore.",
        "environments": ["forest", "meadow", "mountain"],
        "peat": 0.4, "algae": 3.0, "silt": 1.0, "wind_speed": 3.0, "bed": 0.7, "beach": 0.12,
    },
    "mountain_lake": {
        "description": "Clear, cold and nearly still: the bed shows through the shallows, then deep blue-green under the reflected slopes.",
        "environments": ["mountain", "forest", "tundra"],
        "peat": 0.07, "algae": 0.5, "silt": 0.4, "silt_tone": 0.1, "wind_speed": 1.0, "patchiness": 0.8, "bed": 1.0, "beach": 0.12,
    },
    "glacier_lake": {
        "description": "Turquoise with rock flour from the ice above; the bed is lost within a few meters.",
        "environments": ["mountain", "tundra"],
        "peat": 0.03, "algae": 0.2, "silt": 14.0, "silt_tone": 0.04, "wind_speed": 2.5, "bed": 1.0, "beach": 0.3,
    },
    "bog_pool": {
        "description": "A small black pool in peat, still as glass.",
        "environments": ["wetland", "tundra", "forest"],
        "radius": 5.0, "depth": 1.2, "irregularity": 0.9, "peat": 14.0, "algae": 1.0, "silt": 0.5, "wind_speed": 0.9, "bed": 0.0, "mud": 1.0, "beach": 0.0,
    },
    "waterhole": {
        "description": "Shallow brown water left in dry land, with a wide bare margin.",
        "environments": ["desert"],
        "radius": 12.0, "depth": 0.9, "peat": 0.8, "algae": 12.0, "silt": 90.0, "silt_tone": 0.9, "wind_speed": 2.0, "bed": 0.1, "mud": 0.4, "beach": 0.5,
    },
    "park_lake": {
        "description": "Green, shallow water with an even outline, as in a city park.",
        "environments": ["city"],
        "radius": 25.0, "depth": 1.6, "irregularity": 0.25, "peat": 0.7, "algae": 45.0, "silt": 5.0, "wind_speed": 1.6, "patchiness": 0.6, "bed": 0.4, "mud": 0.4, "beach": 0.0,
    },
    "sea": {
        "description": "An open coast on an ordinary day: blue-green water, a meter of swell that breaks along the shore.",
        "environments": ["coast", "ocean"], **_SEA,
    },
    "calm_sea": {
        "description": "A quiet sea with small waves lapping at the beach.",
        "environments": ["coast", "ocean"], **_SEA, "wind_speed": 2.5, "swell": 0.3, "swell_period": 6.0,
    },
    "rough_sea": {
        "description": "A strong wind and heavy surf: whitecaps to the horizon and broad foam before the beach.",
        "environments": ["coast", "ocean"], **_SEA, "wind_speed": 13.0, "swell": 2.6, "swell_period": 10.0, "silt": 3.0, "patchiness": 0.2,
    },
    "surf_beach": {
        "description": "Swell that breaks on a sandy beach: unequal waves in sets, crests that break in pieces over bars of sand and roll in as white water, and tongues that run up the sand.",
        "environments": ["coast", "ocean"], **_SEA, "surf": "breaking", "swell": 1.3, "swell_period": 9.0, "wind_speed": 4.0, "silt": 1.2, "bed": 0.0, "beach_slope": 0.045, "wakes": 1.0,
    },
    "steep_beach": {
        "description": "Long swell on a steep beach: glassy waves that stand up close to the shore and plunge with a hollow front.",
        "environments": ["coast", "ocean"], **_SEA, "surf": "breaking", "swell": 1.2, "swell_period": 12.0, "wind_speed": 2.0, "bed": 0.2, "beach_slope": 0.11, "bars": 0.0, "wakes": 1.0,
    },
    "rocky_shore": {
        "description": "Surf among rocks: it piles up in front of them, closes behind them and leaves them in skirts of foam. Stand the rocks in it with \"rocks\".",
        "environments": ["coast", "ocean"], **_SEA, "surf": "breaking", "swell": 1.1, "swell_period": 9.0, "wind_speed": 5.0, "bed": 0.9, "beach": 0.5, "beach_slope": 0.06, "bars": 0.3, "wakes": 1.0,
    },
    "mountain_river": {
        "description": "The river of a mountain valley, clear over cobbles: slow green pools, then shallow riffles where waves stand over the stones.",
        "environments": ["mountain", "forest"], **_RIVER, "peat": 0.12, "algae": 0.8, "silt": 1.5, "silt_tone": 0.3,
    },
    "glacier_river": {
        "description": "A river gray with rock flour, quick and restless between bars of gravel.",
        "environments": ["mountain", "tundra"], **_RIVER, "peat": 0.03, "algae": 0.1, "silt": 90.0, "silt_tone": 0.06, "riffles": 0.5, "liveliness": 1.3,
    },
    "lowland_river": {
        "description": "A slow brown-green river over a soft bed: smooth, with long swirls that the current carries along.",
        "environments": ["meadow", "forest", "wetland", "city"], **_RIVER, "peat": 1.2, "algae": 8.0, "silt": 8.0, "silt_tone": 0.8, "bed": 0.3, "mud": 0.5, "riffles": 0.15, "liveliness": 0.6,
    },
    "lagoon": {
        "description": "Warm, clear and shallow over pale sand: turquoise near the shore and blue beyond.",
        "environments": ["coast", "ocean"], **_SEA, "wind_speed": 3.0, "swell": 0.2, "swell_period": 5.0, "peat": 0.015, "algae": 0.15, "silt": 0.1, "bed": 0.0, "pale_sand": 1.0,
    },
}


def resolve(spec: dict) -> WaterParams:
    """Parameters from a spec: a preset name plus overrides."""
    values = {k: v for k, v in spec.items() if k != "preset"}
    name = spec.get("preset", "lake")
    if name not in PRESETS:
        raise ValueError(f"Unknown water preset {name!r}. Known: {sorted(PRESETS)}")
    merged = values_of(PRESETS[name])
    merged.update(values)
    p = WaterParams.from_dict(merged)
    if p.at is not None and not (isinstance(p.at, (list, tuple)) and len(p.at) == 2):
        raise ValueError(f'water: "at" is a place, [x, y], not {p.at!r}')
    return p


# ----------------------------------------------------------------------------- finding its place

@dataclass
class Body:
    """A body of water that has found its place on the land."""

    params: WaterParams
    pool: Pool
    seed: int
    height_at: object = None                 # ground under it, or None for a sea without land
    surf_at: tuple[float, float] | None = None
    beach: Beach | None = None
    notes: list = field(default_factory=list)
    land: object = None                      # parameters of the land, for a river that lies in its haze

    @property
    def toward(self) -> float:
        return self.params.swell_direction if self.params.swell_direction is not None else self.params.wind_direction

    def fetch(self) -> float:
        p = self.params
        if p.fetch is not None:
            return p.fetch
        if p.kind == "river":
            return 25.0
        return 150000.0 if p.kind == "sea" else float(np.clip(1.3 * np.sqrt(max(self.pool.area, 1.0)), 5.0, 20000.0)) if self.pool.cover is not None else 1500.0

    def level_at(self, x, y) -> np.ndarray:
        """Height of the still water at points, minus infinity where there is none of this water."""
        if isinstance(self.pool, Channel):
            return self.pool.water_at(x, y)
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        return self.pool.water_at(x, y)

    def sea(self) -> Sea:
        p = self.params
        still = p.kind != "sea"
        return Sea(wind=p.wind_speed, wind_toward=p.wind_direction, fetch=self.fetch(), swell=0.0 if still else p.swell, swell_toward=self.toward,
                   swell_period=p.swell_period, spread=1.6 if still else 1.0)


def plan(specs: list[dict], land=None, seed: int = 0) -> list[Body]:
    """Find the place of every body of water a spec asks for and put them into ``land``, a finished terrain that is not a mesh yet.

    Without land only a sea can be made. Land that has water of its own, as a coast has, hands it over to the first body that names no place."""
    asked, bodies = [resolve(s) for s in specs], []
    if land is not None and land.params.world_radius is not None:
        raise ValueError("water: bodies of water on a small world (world_radius) are not made yet; use the terrain's own water_level")
    for number, p in enumerate(asked):
        notes, own = list(p.notes), seed + 17 * number
        if land is None:
            if p.kind == "river":
                raise ValueError("water: a river needs land to run through: add \"terrain\" with a river_width, such as the preset river_valley")
            if p.kind != "sea":
                raise ValueError("water: a pond or lake needs land to lie in: add \"terrain\"")
            bodies.append(Body(p, Pool(p.level or 0.0, deepest=p.depth or 60.0), own, notes=notes))
            continue
        height_at = land.sampler.height_at
        if p.kind == "river":
            bodies.append(Body(p, _take_river(land, p, own), own, height_at, notes=notes, land=land.params))
            continue
        dug = [b.pool.basin for b in bodies if b.pool.basin is not None]
        if dug:
            plain = height_at
            height_at = lambda x, y, plain=plain, dug=tuple(dug): _through(dug, x, y, plain(x, y))
        if p.at is not None:
            pool, more = basin.fill(height_at, p.at, p.depth, p.level, p.radius, p.irregularity, own)
            notes += more
            if p.margin > 0.0 and p.kind == "still":
                _soften(pool, height_at, p.margin, own)
        else:
            if p.radius > 0.0:
                raise ValueError('water: a basin needs a place: give "at": [x, y]')
            level = p.level
            if level is None and land.water_level is not None:
                level = land.water_level
                _hand_over(land)
            if level is None and p.kind == "sea":
                level = -2.0
                notes.append('the sea has no "level" on this land; put 2 m below the stage')
            if level is None:
                raise ValueError('water: say where it lies: "at": [x, y] fills the hollow there, "level" floods all ground below that height')
            pool = Pool(float(level))
            z = basin.survey(height_at, land.params.stage_x, land.params.stage_y, 0.5 * land.params.size, 257)
            under = z.values < level
            if not under.any():
                notes.append(f"no ground within {0.5 * land.params.size:.0f} m of the stage lies below {level:g} m, so no water is to be seen there")
            pool.deepest, pool.area = float(max(level - z.values.min(), 0.0)), float(under.sum() * z.cell ** 2)
        bodies.append(Body(p, pool, own, height_at, notes=notes))
    if land is not None and bodies:
        first = bodies[0].params
        land.params = replace(land.params, beach=first.beach, shingle=first.bed)
        runs = []
        for b in bodies:
            _find_shore(b, land)
            runs.append(b.beach.runup(b.params.swell, b.params.swell_period) if b.beach is not None else 0.05 * b.params.margin if b.params.kind == "still" else 0.0)
        land.shore = {"mud": first.mud, "pale": first.pale_sand, "run": max(runs)}
        basin.lay(land, [b.pool for b in bodies], runs, 0.0 if first.beach <= 0.0 else 0.25 + 1.6 * first.beach)
        for b in bodies:
            b.height_at = land.sampler.height_at
    return bodies


def _soften(pool: Pool, height_at, amount: float, seed: int) -> None:
    """Give still water an uneven margin, and let its cover out to where the lower ground now takes it."""
    pool.basin = basin.Margin(pool.level, amount, seed, pool.basin)
    c = pool.cover
    gx, gy = np.meshgrid(*c.axes())
    z = pool.basin.ground(gx, gy, height_at(gx, gy))
    wide = np.pad(c.values > 0.0, 4)
    reach = int(np.ceil(1.6 / c.cell))
    for _ in range(min(reach, 40)):
        wide[1:-1, 1:-1] |= wide[:-2, 1:-1] | wide[2:, 1:-1] | wide[1:-1, :-2] | wide[1:-1, 2:]
    c.values = ((c.values > 0.0) | (wide[4:-4, 4:-4] & (z < pool.level + 0.1))).astype(np.float64)


def _through(dug, x, y, z):
    for one in dug:
        z = one.ground(x, y, z)
    return z


def _hand_over(land) -> None:
    """Take the terrain's own level water off it, and leave its river."""
    level = land.water_level
    if land.surface["water"] is not None:
        if land.river is None:
            land.surface["water"] = None
        else:
            land.surface["water"] = np.where(land.surface["water"] <= level + 1e-3, -np.inf, land.surface["water"]).astype(np.float32)
    land.water_level = land.sampler.water_level = None


def _take_river(land, p: WaterParams, seed: int) -> Channel:
    """Take the river of the land over: its water is drawn here from now on, and its bed is laid out in pools and riffles."""
    if land.river is None:
        raise ValueError("water: this land has no river: give the terrain a river_width, or take its preset river_valley")
    river, course = copy(land.river), land.river.course
    gap = np.hypot(course.x - land.params.stage_x, course.y - land.params.stage_y)
    # The mesh is set to zero at the stage after the river was laid, so its level is read off the finished land.
    beside = river.course.tangents()
    near = np.argsort(gap)[:60]
    x, y = (c[near] + river.offset[near] * t[near] * sign for c, t, sign in ((course.x, beside[1], 1.0), (course.y, beside[0], -1.0)))
    off = np.asarray(land.sampler.water_at(x, y), np.float64) - river.water[near]
    if np.isfinite(off).any():
        river.raise_by(float(np.median(off[np.isfinite(off)])))
    bed = Riffles(river, p.riffles, seed)
    land.surface["water"] = None
    return Channel(float(river.water[int(np.argmin(gap))]), None, bed if p.riffles > 0.0 else None, float(river.depth.max()), float((river.width * course.step).sum()), bed=bed)


def _find_shore(body: Body, land) -> None:
    """Find the shore nearest to the stage, shape its beach and work out how waves come in there."""
    p = body.params
    if p.kind != "sea":
        return
    stage = land.params.stage_x, land.params.stage_y
    z = basin.survey(body.height_at, *stage, 1200.0, 241)
    depth = body.pool.level - z.values
    xs, ys = np.meshgrid(*z.axes())
    wet = depth > 0.0
    if not wet.any() or wet.all():
        return
    shore = np.zeros_like(wet)
    shore[:, 1:] |= wet[:, 1:] != wet[:, :-1]
    shore[1:] |= wet[1:] != wet[:-1]
    away = np.where(shore, np.hypot(xs - stage[0], ys - stage[1]), np.inf)
    j, i = np.unravel_index(int(np.argmin(away)), away.shape)
    body.surf_at = float(xs[j, i]), float(ys[j, i])
    plain, strand = body.height_at, None
    if body.pool.basin is None and p.beach_slope > 0.0:
        near = (np.hypot(xs - body.surf_at[0], ys - body.surf_at[1]) < 200.0) & (np.abs(depth) < 1.5)
        gy, gx = np.gradient(z.values, z.cell)
        most = 12.0 if p.surf == "breaking" else 3.0
        steeper = float(np.clip(p.beach_slope / max(float(np.median(np.hypot(gx, gy)[near])) if near.any() else 1.0, 1e-3), 1.0, most))
        if steeper > 1.05:
            strand = Face(body.pool.level, steeper, 1.2 + 0.25 * p.swell, 3.0 + 6.0 * p.swell) if p.surf == "breaking" else basin.Strand(body.pool.level, steeper, 1.6, 6.0)
            body.pool.basin, body.height_at = strand, lambda px, py: strand.ground(px, py, plain(px, py))
    if p.surf == "breaking" and p.bars > 0.0 and p.swell > 0.0 and body.pool.basin is strand:
        bars = Bars(strand, body.pool.level, p.swell, p.bars, body.seed)
        body.pool.basin, body.height_at = bars, lambda px, py: bars.ground(px, py, plain(px, py))
    if p.swell <= 0.0:
        return
    if p.swell_direction is None:
        # From the deep water toward the land, turned aslant so that the crests do not all arrive at once.
        near = np.hypot(xs - body.surf_at[0], ys - body.surf_at[1]) < 500.0
        gy, gx = np.gradient(z.values, z.cell)
        use = near & (np.abs(depth) < 15.0)
        to = np.degrees(np.arctan2(gx[use].mean(), gy[use].mean()))
        p.swell_direction = float((to + 14.0) % 360.0)
    if p.surf == "breaking":
        body.beach = Coast.made(body.height_at, body.pool.level, body.surf_at, p.swell, p.swell_period, p.swell_direction, p.curl)
        return
    body.beach = Beach.around(body.height_at, body.pool.level, body.surf_at, p.swell_period, p.swell_direction)


# ------------------------------------------------------------------------------------ the surface

@dataclass
class Surface:
    """The finished water surface as arrays: ``points``, ``sizes`` and ``corners`` of its cells, and per point ``rest`` (where it lies in
    still water), ``depth``, ``open`` (share of the open water's waves left near the shore), ``foam`` and ``tilt`` (slope of the surf)."""

    points: np.ndarray
    sizes: np.ndarray
    corners: np.ndarray
    layers: dict


def surf_of(body: Body) -> Surf | Breakers | None:
    """The surf of a sea at its time, or None where no waves come ashore."""
    p = body.params
    if body.beach is None:
        return None
    if p.surf == "breaking":
        return Breakers(body.beach, p.swell, p.swell_period, p.swell_direction, body.seed, p.time, p.sets)
    return Surf(body.beach, p.swell, p.swell_period, p.swell_direction, body.seed, p.time)


def surface(body: Body, eye: sheet.Eye, waves: Waves, things=()) -> Surface | None:
    """The shape of a body of water at its time, for a camera at ``eye``. NumPy only. None if it covers no ground.

    ``things`` are the outlines of what stands in it (:mod:`geosky.water.things`)."""
    p, pool = body.params, body.pool
    if p.kind == "river":
        return _river_surface(body, eye, things)
    reach = REACH
    if pool.cover is not None:
        c = pool.cover
        far = c.cell * (c.values.shape[0] - 1)
        corners = [(c.x0, c.y0), (c.x0 + far, c.y0), (c.x0, c.y0 + far), (c.x0 + far, c.y0 + far)]
        reach = max(np.hypot(x - eye.x, y - eye.y) for x, y in corners)
    surf = surf_of(body)
    breaking = isinstance(surf, Breakers)
    laid = sheet.lay_out(eye, pool.level, reach, p.fineness, closest=_closest(body, surf, eye) if breaking else None)
    x, y, spacing = laid["x"], laid["y"], laid["spacing"]
    allowed = pool.allowed(x, y)
    depth = np.full(x.size, -np.inf)
    depth[allowed] = pool.level - body.height_at(x[allowed], y[allowed]) if body.height_at is not None else pool.deepest
    margin = 0.06 + (1.6 * surf.run if surf is not None else 0.0)
    used, sizes, _, compact = sheet.cut(laid["quads"], laid["triangles"], depth > -margin)
    if not used.size:
        return None
    x, y, spacing = x[used], y[used], spacing[used]
    # Cells reach a little over the edge of the cover; the ground there is asked for as well.
    depth = np.where(np.isfinite(depth[used]), depth[used], 0.0)
    odd = ~allowed[used]
    if odd.any() and body.height_at is not None:
        depth[odd] = np.minimum(pool.level - body.height_at(x[odd], y[odd]), 0.0)
    east, north, rise = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    # Waves die out where the water is shallower than they are high.
    tall = max(waves.sea.height, 0.02)
    left = ease(0.0, max(1.5 * tall, 0.10), depth)
    if surf is not None:
        # Among breakers some of the sea's own unrest is left, and keeps their faces from being smooth.
        left = np.minimum(left, np.maximum(surf.open_sea(x, y), 0.30) if breaking else surf.open_sea(x, y))
    if waves.sea.height > FLAT:
        some = np.flatnonzero((left > 0.0) & (spacing < 0.35 * waves.patches[0].length))
        for part in np.array_split(some, max(1, some.size // 200000)):
            e, n, r = waves.at(x[part], y[part], spacing[part])
            east[part], north[part], rise[part] = e * left[part], n * left[part], r * left[part]
    foam, tilt, more = np.zeros_like(x), np.zeros((x.size, 2)), {}
    if breaking:
        more = {"formed": np.zeros_like(x), "milk": np.zeros_like(x), "froth": np.stack([x * surf.along[0] + y * surf.along[1], y * surf.along[0] - x * surf.along[1]], axis=1)}
        thin = np.full_like(x, np.inf)
        near = np.flatnonzero((surf.edge(x, y) > 0.0) & (surf.open_sea(x, y) < 1.0))
        for part in np.array_split(near, max(1, near.size // 150000)):
            here = surf.at(x[part], y[part], depth[part], spacing[part])
            if things:
                _surge(here, standing_things.surge(things, surf, x[part], y[part]), p.wakes)
            east[part] += here["east"]
            north[part] += here["north"]
            rise[part] += here["rise"]
            foam[part], thin[part] = here["foam"], here["thin"]
            for name in more:
                more[name][part] = here[name]
    elif surf is not None:
        near = np.flatnonzero((surf.edge(x, y) > 0.0) & (surf.open_sea(x, y) < 1.0))
        if near.size:
            nx, ny, nd = x[near], y[near], depth[near]
            here = surf.at(nx, ny, nd)
            rise[near] += here["rise"]
            foam[near] = here["foam"]
            d = np.clip(0.5 * spacing[near], 0.06, 1.0)
            for axis, (dx, dy) in enumerate(((1.0, 0.0), (0.0, 1.0))):
                qx, qy = nx + d * dx, ny + d * dy
                there = surf.at(qx, qy, pool.level - body.height_at(qx, qy))["rise"]
                tilt[near, axis] = (there - here["rise"]) / d
    if things and not breaking:
        more.update(_rings(things, body, x, y))
    rim = _rim(x, y) if p.kind == "sea" else 0.0
    points = np.stack([x + east, y + north, pool.level + rise + rim], axis=1)
    over = np.maximum(depth + rise, 0.0)
    if breaking:
        # Light that comes through the top of a crest has only that much water to cross.
        over = over / (1.0 + over / thin)
    layers = {"rest": np.stack([x, y], axis=1), "depth": over, "open": left, "foam": foam, "tilt": np.clip(tilt, -3.0, 3.0), **more}
    return Surface(points, sizes, compact, layers)


def _surge(here: dict, wash, strength: float) -> None:
    """Put what waves do around stones into the surf."""
    shade = 1.0 - (1.0 - wash.shade) * min(strength, 1.0)
    for name in ("east", "north"):
        here[name] = here[name] * shade
    here["rise"] = here["rise"] * shade + strength * wash.rise * here["formed"]
    here["foam"] = np.clip(np.maximum(here["foam"] * (0.4 + 0.6 * shade), np.minimum(strength, 1.0) * wash.foam * here["formed"]), 0.0, 1.0)
    here["milk"] = np.clip(np.maximum(here["milk"], 0.8 * wash.milk * here["formed"]), 0.0, 1.0)
    here["froth"] = here["froth"] + wash.froth


def _rings(things, body: Body, x, y) -> dict:
    """Layers for water that stands: how far each point is from the nearest thing, which way the ripples that it throws back run, and its lee."""
    gap, east, north, which = standing_things.near(things, x, y, RINGS)
    strong = np.minimum(1.0, 0.15 + np.array([t.size for t in things] + [0.0])[which] / 0.30)
    strong = np.where(which >= 0, strong, 0.0) * ease(RINGS, 0.3 * RINGS, gap) * body.params.wakes
    lee = standing_things.lee(things, x, y, body.params.wind_direction)
    return {"ring": np.stack([east * strong, north * strong, np.maximum(gap, 0.0)], axis=1), "lee": 1.0 - (1.0 - lee) * min(body.params.wakes, 1.0)}


def _river_surface(body: Body, eye: sheet.Eye, things) -> Surface | None:
    p, pool = body.params, body.pool
    below = pool.bed.level(np.array([eye.x]), np.array([eye.y]))[0]
    r = pool.bed.river
    nearest = int(np.argmin(np.hypot(r.course.x - eye.x, r.course.y - eye.y)))
    level = float(below) if np.isfinite(below) else float(r.water[nearest])
    reach = float(np.hypot(r.course.x - eye.x, r.course.y - eye.y).max()) + float(r.floor.max())
    running = Running.near(pool.bed, body.height_at, eye, p.time, body.seed, p.liveliness, things)
    laid = sheet.lay_out(eye, level, reach, p.fineness, closest=running.closest(eye, level))
    x, y, spacing = laid["x"], laid["y"], laid["spacing"]
    still = pool.bed.level(x, y)
    allowed = np.isfinite(still)
    depth = np.full(x.size, -np.inf)
    depth[allowed] = still[allowed] - body.height_at(x[allowed], y[allowed])
    used, sizes, _, compact = sheet.cut(laid["quads"], laid["triangles"], depth > -0.03)
    if not used.size:
        return None
    x, y, spacing, still, depth = (v[used] for v in (x, y, spacing, still, depth))
    still, depth = np.where(np.isfinite(still), still, level), np.where(np.isfinite(depth), depth, -0.05)
    here = running.at(x, y, still, depth, spacing)
    points = np.stack([x, y, still + here["rise"] + _rim(x, y)], axis=1)
    layers = {"rest": np.stack([x, y], axis=1), "depth": np.maximum(depth + here["rise"], 0.0), "open": np.ones_like(x), "foam": here["foam"] * min(p.foam, 1.0), "tilt": np.zeros((x.size, 2)),
              "formed": np.ones_like(x), "milk": here["milk"], "froth": here["drift"], "drift": here["drift2"], "share": here["share"], "ruffle": here["ruffle"]}
    return Surface(points, sizes, compact, layers)


def _closest(body: Body, surf: Breakers, eye: sheet.Eye):
    """How close together the circles of the mesh have to lie, by their distance: closer where waves break in view."""
    d = body.beach.depth
    gx, gy = np.meshgrid(*d.axes())
    away = np.hypot(gx - eye.x, gy - eye.y)
    off = np.abs((np.degrees(np.arctan2(gx - eye.x, gy - eye.y)) - eye.bearing + 180.0) % 360.0 - 180.0)
    used = (d.values > -1.5 * surf.run) & (d.values < 3.2 * surf.height) & (surf.edge(gx, gy) > 0.0) & (off < 0.5 * eye.width + 2.0)
    if not used.any():
        return None
    first, last = float(np.percentile(away[used], 0.5)) - 3.0, float(away[used].max())
    return lambda r: surf.closest(r, eye.pixel) if first < r < last else np.inf


def _rim(x, y):
    from ..ground.terrain_shape import rim_rise
    return rim_rise(x, y, 0.003)


def state(body: Body) -> Waves:
    """The waves of a body of water at its time."""
    longest = PATCHES[0] if body.params.kind == "sea" else PATCHES[1]
    return Waves(body.sea(), body.seed, body.params.time, longest)


def light(p: WaterParams) -> optics.Optics:
    return optics.water(p.peat, p.algae, p.silt, p.silt_tone)


# --------------------------------------------------------------------------------------- Blender

def eye_of(camera, size) -> sheet.Eye:
    """The viewpoint of a camera object for pictures of ``size`` pixels."""
    import bpy
    from mathutils import Vector

    bpy.context.view_layer.update()
    at, matrix = camera.matrix_world.translation, camera.matrix_world.to_3x3()
    ahead, across = matrix @ Vector((0.0, 0.0, -1.0)), 0.5 * camera.data.sensor_width / camera.data.lens
    if size[0] < size[1]:
        across *= size[0] / size[1]
    width = 2.0 * np.degrees(np.arctan(across))
    steep = np.degrees(np.arcsin(np.clip(-ahead.z, -1.0, 1.0)))
    pixel = width / size[0]
    bearing = float(np.degrees(np.arctan2(ahead.x, ahead.y)))
    # A camera that looks down sees more bearings at once than it is wide.
    seen = 360.0 if steep > 50.0 else min(360.0, width / max(np.cos(np.radians(max(steep, 0.0) + 0.5 * width * size[1] / size[0])), 0.2))
    return sheet.Eye(at.x, at.y, at.z, bearing, float(seen), float(pixel))


def _wet_stone(body: Body, loose, things) -> None:
    """Darken the rocks that stand in the water up to where it has wetted them."""
    from . import look

    x, y = np.array([t.x for t in things]), np.array([t.y for t in things])
    level, slope = np.asarray(body.level_at(x, y), np.float64), (0.0, 0.0)
    if isinstance(body.pool, Channel) and len(things) > 3:
        fit = np.linalg.lstsq(np.stack([np.ones_like(x), x, y], axis=1), level, rcond=None)[0]
        plane = tuple(float(v) for v in fit)
    else:
        plane = (float(level.mean()), *slope)
    p = body.params
    high = {"still": 0.03 + 0.02 * p.wind_speed, "river": 0.17}.get(p.kind, 0.5 + 0.95 * p.swell)
    look.wet_stone([m for o in loose for m in o.data.materials if m is not None], plane, high, p.wakes)


def _haze(body: Body):
    """The air over a river, which is that of the land it runs through."""
    from ..ground import terrain_material
    return terrain_material.haze_for(body.land, True) if body.land is not None else None


def build(body: Body, camera=None, size=(1280, 960), collection=None, loose=(), feet=()) -> dict:
    """Draw one planned body of water in the current scene. Returns its objects and a report.

    ``loose`` are the objects of rocks and ``feet`` the places (x, y, radius) of trunks and stems that may stand in it."""
    import bpy
    from .. import scene
    from . import look

    start = clock.perf_counter()
    p = body.params
    eye = eye_of(camera, size) if camera is not None else sheet.Eye(z=body.pool.level + 2.0)
    waves, inside = state(body), light(p)
    things = standing_things.found(loose, feet, body.level_at, body.height_at, eye) if p.wakes > 0.0 else []
    made = surface(body, eye, waves, things)
    report = {"kind": p.kind, "level_m": round(body.pool.level, 2), "deepest_m": round(body.pool.deepest, 2), "area_m2": round(body.pool.area),
              "wave_height_m": round(waves.sea.height, 3), "clear_to_m": round(inside.sight, 1)}
    if body.pool.lowest is not None:
        report["deepest_at"] = [round(v, 1) for v in body.pool.lowest]
    if body.beach is not None:
        report["surf"] = {"shore_at": [round(v) for v in body.surf_at], "beach_slope": round(body.beach.slope, 3), "swell_toward": round(p.swell_direction),
                          "runs_up_m": round(body.beach.runup(p.swell, p.swell_period), 2)}
    report["notes"] = body.notes
    if p.wakes > 0.0:
        report["standing_in_it"] = len(things)
    if made is None:
        report["notes"].append("no water to draw: all ground here lies above the level")
        return {"objects": [], "report": report}
    mesh = look.mesh(f"water_{p.kind}", made.points, made.sizes, made.corners, made.layers)
    up = scene.sky_info()["sun_vector"][2]
    mesh.materials.append(look.water_material(look.Look(optics=inside, waves=waves, foam=p.foam, light_net=p.light_net, patchiness=p.patchiness, time=p.time,
                                                       pixel=np.radians(eye.pixel), sun_height=max(float(up), 0.05), laid=True, seed=body.seed, formed="formed" in made.layers, rings="ring" in made.layers,
                                                       runs="ruffle" in made.layers), f"water_{p.kind}", haze=_haze(body)))
    obj = bpy.data.objects.new(f"water_{p.kind}", mesh)
    objects, target = [obj], collection or bpy.context.scene.collection
    if p.surf == "breaking" and body.beach is not None:
        drops = spray.off_breakers(surf_of(body), body.pool.level, eye, p.spray)
        if things:
            drops = drops.joined(spray.off_things(things, surf_of(body), body.pool.level, eye, p.spray * min(p.wakes, 1.0)))
        if len(drops.radii):
            objects.append(look.spray_object("water_spray", drops.points, drops.radii))
            report["drops"] = len(drops.radii)
    for one in objects:
        target.objects.link(one)
    if things:
        _wet_stone(body, loose, things)
    report.update({"vertices": len(made.points), "seconds": round(clock.perf_counter() - start, 1)})
    return {"objects": objects, "report": report}
