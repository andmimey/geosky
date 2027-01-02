"""Hoar frost on a clear still morning: on grass, ground and stones, and gone where the sun has been.

Hoar grows out of the air onto whatever loses most heat to the sky: the edges and tips of blades, the upper side of leaves, open
ground more than ground under a crown. It is a fringe of needles a millimeter or two long, white because it scatters all light. A few
minutes of sun take it away again, so in the morning the ground is white in the shape of the shadows that have lain there, and the line
between white and green moves with them. :func:`sun_path` gives where the sun stood before, and the map of its minutes is made from that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet


@dataclass
class FrostParams(ParamSet):
    """How thick the hoar is and how long the sun has been at it."""

    amount: float = P(0.75, 0.0, 1.0, "How much of it has formed. 0.3 is a gray bloom on the grass, 0.75 white grass, 1 a fur of crystals on everything.", "frost")
    crystals: float = P(1.6, 0.0, 8.0, "Length of the ice needles on nearby plants in millimeters. 1 to 2 after a clear night, 4 and more after days of freezing fog. 0 for none, which is enough for a view from farther than a few meters.", "frost")
    minutes: float = P(25.0, 1.0, 240.0, "Minutes of sun that melt it. Short: only what is in shadow now is white. Long: white remains where the sun has just arrived.", "sun")
    melted: float = P(1.0, 0.0, 1.0, "How much of it the sun takes. 0 leaves it everywhere, as on a day that stays below freezing.", "sun")
    latitude: float = P(50.0, -66.0, 66.0, "Latitude in degrees, from which the way of the sun this morning is worked out.", "sun")
    sheltered: float = P(0.5, 0.0, 1.0, "How much less forms under a crown, which keeps the ground warmer than the open sky does.", "frost")
    reach: float = P(90.0, 10.0, 600.0, "Width of the ground in front of the first camera for which the minutes of sun are worked out, in meters. Ground beyond takes the value at the edge.", "detail")


PRESETS = {
    "hoar": {"description": "White grass after a clear night, green again wherever the morning sun has reached.",
             "environments": ["meadow", "forest", "mountain", "wetland", "tundra", "city"]},
    "light": {"description": "A gray bloom on the edges of blades and leaves that will not last an hour.",
              "environments": ["meadow", "forest", "mountain", "wetland", "coast", "city", "desert"], "amount": 0.38, "crystals": 0.7, "minutes": 10.0},
    "fog": {"description": "Long needles grown in days of freezing fog, on everything. The sun has not touched it.",
            "environments": ["meadow", "forest", "mountain", "wetland", "tundra"], "amount": 1.0, "crystals": 4.5, "melted": 0.0},
}


def resolve(spec: dict | str) -> FrostParams:
    """Parameters for a spec such as ``{"preset": "hoar", "minutes": 15}``."""
    from .. import environments

    spec = {"preset": spec} if isinstance(spec, str) else dict(spec)
    name = spec.pop("preset", "hoar")
    if name not in PRESETS:
        raise ValueError(f"unknown frost preset {name!r}; known: {', '.join(PRESETS)}")
    return FrostParams.from_dict({**environments.values(PRESETS[name]), **spec})


def sun_path(elevation: float, azimuth: float, latitude: float, minutes) -> np.ndarray:
    """Unit vectors toward the sun ``minutes`` before it stood at this elevation and azimuth, one row each."""
    h, a, f = np.radians([elevation, azimuth, latitude])
    sin_d = np.sin(h) * np.sin(f) + np.cos(h) * np.cos(f) * np.cos(a)
    cos_d = np.sqrt(max(1.0 - sin_d ** 2, 1e-12))
    # The hour angle is negative in the morning.
    now = np.arctan2(-np.sin(a) * np.cos(h), (np.sin(h) - np.sin(f) * sin_d) / max(np.cos(f), 1e-6))
    hour = now - np.radians(15.0 * np.asarray(minutes, float) / 60.0)
    up = np.sin(f) * sin_d + np.cos(f) * cos_d * np.cos(hour)
    east = -cos_d * np.sin(hour)
    north = np.cos(f) * sin_d - np.sin(f) * cos_d * np.cos(hour)
    return np.stack([east, north, up], axis=-1)


def left(sun_minutes: np.ndarray, p: FrostParams) -> np.ndarray:
    """Share of the frost that is left after so many minutes in the sun."""
    t = np.clip((np.asarray(sun_minutes, float) / p.minutes - 0.15) / 0.85, 0.0, 1.0)
    return 1.0 - p.melted * t * t * (3.0 - 2.0 * t)


def needles(points: np.ndarray, triangles: np.ndarray, length: float, per_meter: float, seed: int, most: int = 20000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A fringe of ice on a plant model: thin triangles that stand on its edges and, fewer, on its faces.

    ``points`` are the corners of the model and ``triangles`` its faces. Edges that belong to one face alone are the margins of blades, where hoar
    grows most. Returns the corners of the needles (three each), their triangles and for each corner the corner of the model it grows from."""
    rng = np.random.default_rng([seed, 77])
    sides = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, times = np.unique(sides, axis=0, return_counts=True)
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    long = np.linalg.norm(b - a, axis=1)
    weight = long * np.where(times == 1, 1.0, 0.16)
    total = float(weight.sum())
    count = min(int(total * per_meter), most)
    if count < 1:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    pick = rng.choice(len(edges), count, p=weight / total)
    f = rng.random(count)[:, None]
    foot = a[pick] * (1.0 - f) + b[pick] * f
    along = (b - a)[pick] / np.maximum(long[pick], 1e-9)[:, None]
    # Needles point away from the blade, in tufts that lean together, and a little upward to the cold sky.
    way = rng.normal(size=(count, 3))
    way -= (way * along).sum(1, keepdims=True) * along * 0.8
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    way += [0.0, 0.0, 0.35]
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    size = length * rng.gamma(3.0, 0.34, count)[:, None]
    wide = (0.06 * size + 0.00005) * along
    corners = np.stack([foot - wide, foot + wide, foot + size * way], axis=1).reshape(-1, 3)
    return corners, np.arange(3 * count).reshape(-1, 3), np.repeat(edges[pick, 0], 3)
