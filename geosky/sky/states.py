"""Skies that the model of clear air cannot show: an overcast and a dusk, as named states that any scene can ask for.

    "sky": {"sun_elevation": 45, "overcast": true}
    "sky": {"overcast": {"preset": "thick", "brightness": 0.7}}
    "sky": {"sun_azimuth": 280, "dusk": "heavy_cloud"}

Each is a formula for the light that comes from a direction. :func:`light` writes it once, with the helper that it is given: with a
:class:`geosky.ground.terrain_nodes.Graph` it becomes shader nodes, in the sky itself and in the painted haze of everything that fades
toward it; with :class:`Plain` it is worked out on the spot, for tables and tests. Directions are unit vectors, +Y is north, and angles of the
parameters are degrees.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet

#: Name of the custom property of the world that holds the state its sky is in.
KEY = "geosky_sky_state"
#: Light of a thin overcast overhead with the sun 48 degrees up, in the units of the clear sky model.
ZENITH = 24.0
#: How fast red, green and blue fade in painted haze. The fine haze of a clear day takes blue first; the damp air under
#: a cloud takes green nearly as fast.
CLEAR_FADES, DAMP_FADES = (0.72, 0.95, 1.45), (0.78, 1.10, 1.25)


@dataclass
class OvercastParams(ParamSet):
    brightness: float = P(1.0, 0.1, 3.0, "Light of the cloud layer against the usual for the height of the sun (sky.sun_elevation), which it follows as real ones do. 1 is thin cloud, 0.4 a dull day, 0.15 before a storm.", "light")
    horizon: float = P(0.62, 0.15, 1.5, "Brightness of the sky at the horizon against that overhead. 0.33 is a thick even layer, 0.6 thin cloud or high haze, 1 and more a white fog-like brightness around the whole horizon.", "light")
    color: list = P([1.0, 0.985, 0.93], doc="Color overhead as linear RGB with the largest near 1. Neutral to slightly warm for thin cloud; [0.92, 0.97, 1.0] for a cold day.", group="color")
    low_color: list = P([0.965, 1.0, 0.955], doc="Color near the horizon, which far things fade toward.", group="color")
    glow: float = P(0.35, 0.0, 2.0, "Brighter spot around the hidden sun. 0 where the layer is too thick to tell where the sun is, 0.35 thin cloud, 1 where the sun nearly breaks through.", "light")
    glow_width: float = P(42.0, 5.0, 90.0, "Width of that spot in degrees: 15 behind a thin veil, 40 and more behind real cloud.", "light")
    glow_color: list = P([1.0, 0.95, 0.83], doc="Color of that spot.", group="color")
    unevenness: float = P(0.05, 0.0, 0.5, "Lighter and darker parts of the layer, as share of its light. 0.03 is featureless, 0.05 milky, 0.2 shows the undersides of clouds.", "light")
    sun_left: float = P(0.0, 0.0, 1.0, "Share of direct sunlight that still comes through. 0 gives no shadows at all, 0.05 to 0.15 faint ones.", "light")
    sun_width: float = P(12.0, 0.5, 60.0, "Width in degrees of the blurred sun that this light comes from: the wider, the softer the shadows.", "light")


OVERCAST = {
    "thin": {"description": "A thin, even layer with the sun behind it: bright, white, nearly without shadows.", "environments": ["meadow", "forest", "coast", "ocean", "wetland", "tundra", "city", "mountain"]},
    "summer_haze": {"description": "The pale yellow-white sky of a close summer day, when haze and not cloud hides the sun.", "environments": ["meadow", "city", "wetland", "coast"],
                    "color": [1.0, 0.965, 0.79], "low_color": [0.95, 0.975, 0.79], "horizon": 0.65},
    "thick": {"description": "A deep gray layer, three times as bright overhead as at the horizon, with no sign of the sun.", "environments": ["meadow", "forest", "coast", "ocean", "wetland", "tundra", "city", "mountain"],
              "brightness": 0.45, "horizon": 0.36, "glow": 0.0, "unevenness": 0.09, "color": [0.95, 0.98, 1.0], "low_color": [0.92, 0.97, 1.0]},
}


@dataclass
class DuskParams(ParamSet):
    brightness: float = P(1.0, 0.05, 5.0, "Light of the whole sky. It fits about a quarter of an hour after sunset; halve it for every three minutes later. The picture wants a longer exposure than one by day.", "light")
    glow: float = P(1.0, 0.0, 4.0, "Strength of the band of light over the place of the sunset against the rest of the sky.", "light")
    toward: list = P([[0.0, [0.62, 0.195, 0.056]], [3.0, [0.58, 0.208, 0.070]], [7.0, [0.34, 0.155, 0.080]], [14.0, [0.135, 0.085, 0.075]], [40.0, [0.040, 0.040, 0.055]]],
                     doc="Colors of the sky on the side of the sunset, from the horizon up: pairs of elevation in degrees and linear RGB.", group="color")
    away: list = P([[0.0, [0.050, 0.044, 0.052]], [10.0, [0.052, 0.046, 0.058]], [40.0, [0.036, 0.037, 0.052]]], doc="The same on the other side of the sky.", group="color")
    spread: float = P(75.0, 15.0, 180.0, "How far to the sides the glow reaches, in degrees along the horizon from the place of the sunset (sky.sun_azimuth).", "light")
    cloud: float = P(0.62, 0.0, 1.0, "How much of the sky is behind bars of dark cloud. 0 for a clear dusk, 0.6 streaks with gaps, 0.9 a lid over all but the lowest degrees.", "cloud")
    cloud_low: float = P(3.2, -5.0, 60.0, "Elevation in degrees at which the clouds end below. The strip of sky under it is where the light comes from.", "cloud")
    cloud_rise: float = P(0.0, -30.0, 40.0, "How much higher that edge lies to the right of rise_at, in degrees, for a foot of cloud that is not level.", "cloud")
    rise_at: float = P(4.0, -90.0, 90.0, "Where it rises: degrees to the right of the place of the sunset.", "cloud")
    ragged: float = P(1.0, 0.0, 3.0, "How torn the lower edge is. 0 is a soft line.", "cloud")
    cloud_size: list = P([16.0, 4.2], doc="Width and height of the clouds in degrees.", group="cloud")
    cloud_shift: float = P(0.0, -1000.0, 1000.0, "Another stretch of the same clouds. Change it until they lie well in the picture; 0.02 more per frame lets them drift.", "cloud")
    cloud_color: list = P([0.034, 0.025, 0.027], doc="Color of the clouds, which no longer catch the sun.", group="color")
    cloud_edge: list = P([0.50, 0.19, 0.095], doc="Color of their lower edges where the glow still reaches them.", group="color")


DUSK = {
    "streaks": {"description": "A quarter of an hour after sunset: a red-orange band low in the sky that sinks into gray-violet, with bars of dark cloud.", "environments": ["meadow", "coast", "ocean", "desert", "tundra", "mountain", "forest", "wetland", "city"]},
    "clear": {"description": "The same without a cloud.", "environments": ["meadow", "coast", "ocean", "desert", "tundra", "mountain", "forest", "wetland", "city"], "cloud": 0.0},
    "heavy_cloud": {"description": "Heavy cloud over all but the lowest degrees and a strong glow under its ragged foot.", "environments": ["meadow", "coast", "ocean", "mountain", "tundra", "wetland"],
                    "cloud": 0.9, "cloud_low": 3.3, "cloud_rise": 4.6, "rise_at": 5.0, "cloud_size": [20.0, 5.5], "cloud_color": [0.033, 0.029, 0.036], "cloud_edge": [0.13, 0.080, 0.070],
                    "toward": [[0.0, [0.56, 0.119, 0.035]], [2.0, [0.92, 0.205, 0.058]], [5.5, [0.80, 0.197, 0.066]], [9.0, [0.38, 0.134, 0.079]], [13.0, [0.13, 0.079, 0.077]], [40.0, [0.040, 0.037, 0.046]]],
                    "away": [[0.0, [0.085, 0.068, 0.066]], [10.0, [0.088, 0.071, 0.070]], [40.0, [0.060, 0.053, 0.060]]]},
}

KINDS = {"overcast": (OvercastParams, OVERCAST, "thin"), "dusk": (DuskParams, DUSK, "streaks")}


def resolve(kind: str, asked) -> ParamSet | None:
    """Parameters of a state: ``asked`` is true, the name of a preset, or a dict with or without one. None when it is not asked for."""
    if asked in (None, False):
        return None
    from .. import environments
    cls, presets, usual = KINDS[kind]
    values = {} if asked is True else {"preset": asked} if isinstance(asked, str) else dict(asked)
    preset = values.pop("preset", usual)
    if preset not in presets:
        raise ValueError(f"Unknown {kind} sky {preset!r}. Known: {sorted(presets)}")
    return cls.from_dict({**environments.values(presets[preset]), **values})


def state_of(sun, overcast=None, dusk=None) -> dict | None:
    """What :func:`light` needs to know of a sky: its kind, its parameters and the vector toward the sun."""
    if overcast not in (None, False) and dusk not in (None, False):
        raise ValueError("sky.overcast and sky.dusk are two states of one sky: ask for one of them. A cloudy dusk is dusk with cloud 0.9.")
    for kind, asked in (("overcast", overcast), ("dusk", dusk)):
        p = resolve(kind, asked)
        if p is not None:
            return {"kind": kind, "sun": [float(v) for v in sun], **p.to_dict()}
    return None


def fades(state: dict | None) -> tuple[float, float, float]:
    return DAMP_FADES if state and state["kind"] == "overcast" else CLEAR_FADES


def plain(state: dict) -> dict:
    """The same sky without its clouds and unevenness: what haze takes its color from."""
    return {**state, "unevenness": 0.0, "cloud": 0.0}


def level(state: dict) -> float:
    """Factor from the numbers of a state to the light of the sky model."""
    if state["kind"] == "dusk":
        return ZENITH * state["brightness"]
    return ZENITH * state["brightness"] * min(max(state["sun"][2], 0.03) / math.sin(math.radians(48.0)), 1.35)


# ------------------------------------------------------------------------------------- the formulas
def light(g, direction, state: dict):
    """Light of the sky from ``direction``, written with ``g``. Times the strength of the background it is radiance."""
    return g.scale_color((_dusk if state["kind"] == "dusk" else _overcast)(g, direction, state), level(state))


def _overcast(g, direction, c: dict):
    """An even layer of cloud: darker toward the horizon and brighter around the hidden sun."""
    x, y, z = g.split(direction)
    up = g.math("MAXIMUM", z, 0.0)
    share = g.add(g.mul(up, 1.0 - c["horizon"]), c["horizon"])
    color = g.mix(g.step(up, 0.0, 0.35), tuple(c["low_color"]), tuple(c["color"]))
    near = g.vector("DOT_PRODUCT", direction, tuple(c["sun"]), output=1)
    angle = g.math("ARCCOSINE", g.math("MINIMUM", g.math("MAXIMUM", near, -1.0), 1.0))
    glow = g.mul(g.math("EXPONENT", g.mul(g.math("POWER", g.mul(angle, 1.0 / math.radians(c["glow_width"])), 2.0), -1.0)), c["glow"])
    if c["unevenness"] > 0:
        # Where the line of sight meets a layer overhead. The offset stands for the curve of the earth.
        along = g.math("DIVIDE", 1.0, g.add(up, 0.10))
        cloud = g.noise(g.combine(g.mul(x, along), g.mul(y, along), 3.0), 0.55, 4.0, 0.5)
        share = g.mul(share, g.math("MAXIMUM", g.add(g.mul(g.sub(cloud, 0.5), 4.0 * c["unevenness"]), 1.0), 0.1))
    return g.vector("ADD", g.scale_color(color, share), g.scale_color(tuple(c["glow_color"]), glow))


def _ramp(g, value, stops, strength: float = 1.0):
    """Color along ``value`` through (place, color) pairs, eased between them."""
    bright = lambda color: tuple(float(v) * strength for v in color)
    out = bright(stops[0][1])
    for (a, _), (b, color) in zip(stops[:-1], stops[1:]):
        out = g.mix(g.step(value, float(a), float(b)), out, bright(color))
    return out


def _dusk(g, direction, c: dict):
    """A sky after sunset: a band of glow over the place of the sun that sinks into gray-violet, and bars of cloud that no longer
    catch the sun except along their lower edges. The clouds are drawn on the sky, so nothing passes behind or before them."""
    degrees = 180.0 / math.pi
    _, _, z = g.split(direction)
    up = g.mul(g.math("ARCSINE", g.math("MINIMUM", g.math("MAXIMUM", z, 0.0), 1.0)), degrees)
    sx, sy, _ = c["sun"]
    size = max(math.hypot(sx, sy), 1e-6)
    sunset, right = (sx / size, sy / size, 0.0), (sy / size, -sx / size, 0.0)
    across = g.mul(g.math("ARCTAN2", g.vector("DOT_PRODUCT", direction, right, output=1), g.vector("DOT_PRODUCT", direction, sunset, output=1)), degrees)
    side = g.math("EXPONENT", g.mul(g.math("POWER", g.mul(g.math("ABSOLUTE", across), 1.0 / c["spread"]), 2.0), -1.0))
    sky = g.mix(side, _ramp(g, up, c["away"]), _ramp(g, up, c["toward"], c["glow"]))
    if c["cloud"] <= 0:
        return sky
    wide, tall = c["cloud_size"]
    turn = g.mul(across, 1.0 / degrees)

    def around(size, shift, high, deep):
        """A place in the pattern, which lies on a cylinder around the viewer, so that it closes behind them without a seam."""
        r = degrees / size
        return g.combine(g.add(g.mul(g.math("SINE", turn), r), shift), g.mul(up, high), g.add(g.mul(g.math("COSINE", turn), r), deep - r))

    where = around(wide, c["cloud_shift"], 1.0 / tall, 1.7)
    body = g.noise(where, 1.0, 6.0, 0.55, distortion=0.35)
    edge = 0.62 - 0.26 * c["cloud"]
    # The foot of the cloud: large tongues, small rags on them, and higher on one side if asked.
    tongues = g.sub(g.noise(around(3.0, 31.0 * c["cloud_shift"], 0.5, 7.3), 1.0, 6.0, 0.60), 0.5)
    rise = g.mul(g.step(across, c["rise_at"] - 3.0, c["rise_at"] + 3.0), g.step(across, 110.0, 170.0, 1.0, 0.0), c["cloud_rise"])
    foot = g.add(g.mul(tongues, 5.0 * c["ragged"]), rise, c["cloud_low"])
    soft = 0.5 if c["ragged"] <= 0 else 0.22
    mask = g.mul(g.step(body, edge, edge + 0.10), g.step(g.sub(up, foot), -soft, 1.4 * soft))
    # The light of the sunset comes from below: what lies just above a gap keeps some of it.
    below = g.noise(g.vector("ADD", where, (0.0, -0.22, 0.0)), 1.0, 6.0, 0.55, distortion=0.35)
    lit = g.mul(g.step(g.sub(body, below), 0.0, 0.09), side, g.step(up, 2.0, 16.0, 1.0, 0.25))
    cloud = g.mix(g.mul(lit, 0.55), tuple(c["cloud_color"]), tuple(c["cloud_edge"]))
    return g.mix(g.mul(mask, 0.95), sky, cloud)


class Plain:
    """The few methods of a node graph that the formulas above use, worked out with numbers. Noise is flat at its mean unless one
    is given as a function of places (..., 3).

    A direction is an array (..., 3), a number an array (...) or a float, a color an array (..., 3) or three floats."""

    MATH = {"MAXIMUM": np.maximum, "MINIMUM": np.minimum, "ARCSINE": np.arcsin, "ARCCOSINE": np.arccos, "ARCTAN2": np.arctan2, "EXPONENT": np.exp, "POWER": np.power,
            "DIVIDE": np.divide, "ABSOLUTE": np.abs, "SINE": np.sin, "COSINE": np.cos}

    def __init__(self, noise=None):
        self._noise = noise

    def math(self, op, a, b=None):
        return self.MATH[op](a) if b is None else self.MATH[op](a, b)

    def add(self, *terms):
        return sum(terms[1:], terms[0])

    def mul(self, *terms):
        return math.prod(terms[1:], start=terms[0])

    def sub(self, a, b):
        return a - b

    def step(self, value, lo, hi, out_lo=0.0, out_hi=1.0):
        t = np.clip((value - lo) / (hi - lo), 0.0, 1.0)
        return out_lo + (out_hi - out_lo) * t * t * (3.0 - 2.0 * t)

    def split(self, v):
        return v[..., 0], v[..., 1], v[..., 2]

    def combine(self, x, y, z):
        return np.stack(np.broadcast_arrays(x, y, z), axis=-1)

    def vector(self, op, a, b=None, output=0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return (a * b).sum(-1) if op == "DOT_PRODUCT" else a + b

    def noise(self, where, *_, **__):
        return np.full(np.shape(where)[:-1], 0.5) if self._noise is None else self._noise(where)

    def mix(self, factor, a, b):
        f = np.clip(np.asarray(factor, float), 0.0, 1.0)[..., None]
        return np.asarray(a, float) * (1.0 - f) + np.asarray(b, float) * f

    def scale_color(self, color, factor):
        return np.asarray(color, float) * np.asarray(factor, float)[..., None]


def color_toward(state: dict, azimuth, elevation) -> np.ndarray:
    """Light of this sky from a compass bearing and an elevation in degrees, without its clouds: (..., 3)."""
    a, e = np.radians(np.asarray(azimuth, float)), np.radians(np.asarray(elevation, float))
    direction = np.stack(np.broadcast_arrays(np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)), axis=-1)
    return light(Plain(), direction, plain(state))


# ----------------------------------------------------------------------------------------- Blender
def paint(world, state: dict) -> None:
    """Show this state in ``world``, which ``scene.set_sky`` has set up, in place of the clear sky, and note it there."""
    from ..ground.terrain_nodes import Graph
    g = Graph(world, keep=True)
    background = next(n for n in g.tree.nodes if n.type == "BACKGROUND")
    g.plug(background.inputs["Color"], light(g, g.vector("NORMALIZE", g.coords("Generated")), state))
    world[KEY] = json.dumps(state)


def current() -> dict | None:
    """The state of the sky of the current scene, or None for a clear one."""
    import bpy
    world = bpy.context.scene.world
    held = world.get(KEY) if world is not None else None
    return json.loads(held) if held else None
