"""Wind in tall shoots, with the numbers and the gusts of the grass (:mod:`geosky.ground.grass_wind`). Pure NumPy.

The grass lets the node tree work out how far each plant is bent, because a field has too many of them. A stand of reeds is small enough to bend
every shoot by itself, so the same sums are done here. Given the same wind, a gust crosses the meadow and the reeds beside it together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ground import grass_wind
from ..ground.terrain_noise import fbm2
from ..paramset import P, ParamSet
from .parts import chance


@dataclass
class BreezeParams(ParamSet):
    """The wind group of a form whose plants bend. Names and measures are those of the grass."""

    wind_direction: float = P(90.0, 0.0, 360.0, "Compass bearing the wind blows toward. Leave all wind values out and the plants take those of the scene's grass.", "wind")
    wind_lean: float = P(0.03, 0.0, 1.0, "Steady bend, as sideways shift of the tips per unit of height. 0.05 is a calm day, 0.1 a breeze, 0.4 a strong wind.", "wind")
    gust_strength: float = P(0.0, 0.0, 1.0, "Bend that a passing gust adds at its height, in the same measure. 0 for no gust, 0.3 a soft puff, 0.8 a squall.", "wind")
    gust_speed: float = P(6.0, 0.5, 40.0, "Meters a second at which the gust travels.", "wind")
    gust_length: float = P(7.0, 0.5, 100.0, "Meters from the front of the gust to where the shoots stand up again.", "wind")
    gust_turbulence: float = P(0.4, 0.0, 1.0, "Unevenness of the gust. 0 is a straight front, 1 a confused, blustery wind.", "wind")
    gust_count: int = P(1, 1, 60, "Gusts in the train, one behind the other.", "wind")
    wind_sway: float = P(0.6, 0.0, 1.0, "How freely shoots swing after the push: 0 follows the wind, 0.6 springs back past upright and settles, 1 nods for a long time.", "wind")
    wind_time: float = P(0.0, -600.0, 600.0, "Moment to show, in seconds since the front of the first gust passed the camera. Film it with a sequence over plants.0.params.wind_time.", "wind")


NAMES = ("wind_direction", "wind_lean", "gust_strength", "gust_speed", "gust_length", "gust_turbulence", "gust_count", "wind_sway", "wind_time")


def take_wind(p: BreezeParams, own: dict, grass: dict | None) -> None:
    """The wind of the scene's grass, if it has any, for a plant whose entry gives none of its own."""
    if grass and not any(name in own for name in NAMES):
        for name in NAMES:
            if name in grass:
                setattr(p, name, grass[name])


def heading(p: BreezeParams) -> np.ndarray:
    a = np.radians(p.wind_direction)
    return np.array([np.sin(a), np.cos(a), 0.0])


def bends(p: BreezeParams, x: np.ndarray, y: np.ndarray, ids: np.ndarray, rate: float, seed: int, focus=(0.0, 0.0)) -> np.ndarray:
    """How far each shoot is bent, where 1 turns the tip of an upright stem by about 60 degrees. ``x`` and ``y`` are in the world, ``rate`` is the
    swings a second of this kind of shoot, and ``focus`` the place from whose passing the gust is timed."""
    own = lambda k, lo, hi: lo + (hi - lo) * chance(ids, 720 + k, seed)
    steady, gust = p.wind_lean * grass_wind.LEAN_TO_BEND, p.gust_strength * grass_wind.LEAN_TO_BEND
    time, flutter = p.wind_time, 0.16 * p.wind_sway
    phase = own(0, 0.0, 2.0 * np.pi)
    stir = np.sin(time * rate * own(1, 1.6, 2.6) + 2.0 * phase)
    bend = steady * (1.0 + 1.2 * flutter * stir)
    if gust > 0.0:
        way, length, speed = heading(p), p.gust_length, p.gust_speed
        along = (x - focus[0]) * way[0] + (y - focus[1]) * way[1]
        rides = (x - way[0] * speed * time + 31.7, y - way[1] * speed * time - 11.3)     # eddies go along with the gust
        early = 0.9 * p.gust_turbulence * fbm2(rides[0] * 1.1 / length, rides[1] * 1.1 / length, seed + 721, 2)
        since = time - along / speed + early * length / speed
        uneven = np.maximum(1.0 + 1.1 * p.gust_turbulence * fbm2(rides[0] * 3.2 / length, rides[1] * 3.2 / length, seed + 722, 3), 0.2)
        table, start = grass_wind.response_table([rate], length / speed, p.gust_count, p.wind_sway, seed)
        row = np.minimum((own(2, 0.0, 1.0) * len(table)).astype(np.int64), len(table) - 1)
        at = np.clip((since - start) / grass_wind.TABLE_STEP, 0.0, table.shape[1] - 1.001)
        first = at.astype(np.int64)
        answer = table[row, first] * (1.0 - at + first) + table[row, first + 1] * (at - first)
        quiver = np.sin(time * rate * own(3, 5.6, 7.0) + phase)
        bend = bend + gust * uneven * (answer + quiver * np.abs(answer) * flutter)
    return bend * own(4, 0.82, 1.20)
