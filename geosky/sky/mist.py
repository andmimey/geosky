"""Mist with a shape: banks that fill a valley, hang on a slope or stand in its gullies, as a medium that light goes through.

The slabs of :mod:`geosky.sky.air` are even from one end of the land to the other. After rain, or on a cold morning, mist
comes in banks: white where they are thick, gone a hundred meters on, torn into shreds that are drawn up the slope. Here
each bank is worked out from the land itself on grids of voxels that are fine near the camera and coarse far off.

    "air": {"banks": ["valley"]}                                the low ground lies under mist
    "air": {"banks": ["slopes", {"place": "gullies"}]}          shreds on the slopes, and mist in their gullies
    "air": {"banks": [{"along": [[-400, 900], [300, 1100]], "wide": 250, "deep": 90}]}     one bank where you want it
    "air": {"banks": [{"seen": [[0.1, 0.5], [0.4, 0.55]], "wide": 250}]}                   the same, pointed at in the picture

Everything up to :func:`build` is numpy and needs no Blender.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from .. import cache
from ..paramset import P, ParamSet

VERSION = 1
SIGMA = 0.06                 # scattering per meter at density 1: things vanish 50 m inside such a bank
CELL = 0.003                 # size of a voxel against its distance from the camera
RINGS = (0.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3840.0, 7680.0, 15360.0)
MOST = 24_000_000            # voxels of one grid before it is made coarser
LEAST = 0.012                # thinner than this is left out


@dataclass
class BankParams(ParamSet):
    place: str | None = P(None, doc="Where the mist lies. valley: on all low ground, up to deep meters over the valley floors, with a ragged upper side. slopes: in level shreds on hillsides. gullies: in the hollows and side valleys of slopes, where it lingers longest after rain. line: along the points of along or seen. Left empty it is line when points are given and valley otherwise.", group="place", choices=("valley", "slopes", "gullies", "line"))
    along: list | None = P(None, doc="Points [x, y] or [x, y, z] in meters that one bank follows. Without z it lies on the ground there. Two or three points along a slope make a bank that hangs level on it; points that climb make one that is drawn up it.", group="place")
    seen: list | None = P(None, doc="The same points as the first camera sees them: [across, down] as shares of the picture from its upper left corner, and if you like a distance in meters as a third number. Without a distance the bank lies on the land that shows at that point. The quickest way to put mist where a picture needs it.", group="place")
    wide: float = P(300.0, 2.0, 6000.0, "Width of a bank across its line in meters; for slopes and gullies the size of one shred along the slope.", "size")
    deep: float = P(80.0, 0.3, 1500.0, "How high the mist reaches above the ground in meters; for valley, above the valley floor. Trees stand out of a bank that is less deep than they are tall.", "size")
    tall: float | None = P(None, 0.3, 1500.0, "How far up and down the slope a bank reaches from its line, in meters of height; for slopes, the height of one shred. Small values give level streaks. Left empty it is 0.6 of deep.", "size")
    density: float = P(0.25, 0.005, 4.0, "How thick it is. In the densest part one sees about 50 / density meters: 0.05 is a veil that a wood shows through, 0.25 hides what stands a few hundred meters behind, 0.8 is white and solid. Thin banks look gray; thick ones catch the light of the sky.", "look")
    torn: float = P(0.65, 0.0, 1.0, "How ragged it is. 0 is one soft body with an even edge, 0.5 has holes and billows, 1 is all shreds and threads with clear air between.", "look")
    cover: float = P(0.4, 0.02, 1.0, "Share of the slopes, or of the gullies, that carries mist.", "place")
    between: list = P([0.12, 0.7], doc="For slopes: the lowest and highest place for shreds, as shares of the way from the valley floors (0) to the summits around (1).", group="place")
    grain: float | None = P(None, 1.0, 1500.0, "Size of its billows in meters. Left empty it is a quarter of wide.", "look")
    wind: float = P(60.0, -360.0, 360.0, "Bearing in degrees the wind drives the mist toward. Shreds are drawn out along it and up the slope.", "look")
    shift: float = P(0.0, -100000.0, 100000.0, "Meters the mist has drifted along the wind. Change it from picture to picture to let the mist move; its places stay.", "look")
    clear: float | None = P(None, 0.0, 20000.0, "For slopes and gullies: meters around the cameras that are kept free, so that no shred hangs right in front of the lens. Left empty it is 1.5 times wide.", "place")
    drop: float = P(900.0, 20.0, 8000.0, "For valley: how far away, in meters, the lowest ground may be that counts as a place's valley floor. Large for broad valleys, small to fill every little dip.", "place")


PRESETS: dict[str, dict] = {
    "valley": {
        "description": "Mist on the low ground: the valley floor is gone, hills and crests stand out of it like islands.",
        "environments": ["mountain", "forest", "meadow", "wetland", "tundra"],
        "place": "valley", "deep": 90.0, "density": 0.3, "torn": 0.55, "wide": 500.0,
    },
    "slopes": {
        "description": "Low cloud after rain: level shreds hang on the hillsides, with the wood dark between them.",
        "environments": ["mountain", "forest"],
        "place": "slopes", "wide": 420.0, "deep": 65.0, "tall": 50.0, "density": 0.22, "torn": 0.75, "cover": 0.3,
    },
    "gullies": {
        "description": "Mist that lingers in the side valleys and gullies of a slope and is drawn up out of them.",
        "environments": ["mountain", "forest"],
        "place": "gullies", "wide": 260.0, "deep": 60.0, "density": 0.22, "torn": 0.8, "cover": 0.6,
    },
    "veil": {
        "description": "A thin gray veil in front of a wood, which still shows through.",
        "environments": ["forest", "mountain", "meadow", "wetland"],
        "place": "slopes", "wide": 600.0, "deep": 110.0, "tall": 110.0, "density": 0.05, "torn": 0.5, "cover": 0.5,
    },
    "field": {
        "description": "Ground mist in patches over a meadow or still water at dawn, waist to head high.",
        "environments": ["meadow", "wetland", "tundra", "forest"],
        "place": "valley", "deep": 2.2, "density": 1.2, "torn": 0.55, "wide": 60.0, "grain": 14.0, "drop": 60.0,
    },
}


def resolve(spec) -> BankParams:
    """One bank from a spec: a preset name, or a dict with an optional preset plus overrides."""
    spec = {"preset": spec} if isinstance(spec, str) else dict(spec or {})
    name = spec.pop("preset", None)
    if name is None and not ({"along", "seen"} & set(spec)):
        name = spec.get("place") or "valley"                   # a place by itself brings the sizes that suit it
        name = name if name in PRESETS else None
    if name is not None and name not in PRESETS:
        raise ValueError(f"Unknown mist preset {name!r}. Known: {sorted(PRESETS)}")
    merged = {k: v for k, v in PRESETS.get(name, {}).items() if k not in ("description", "environments")}
    if {"along", "seen"} & set(spec):
        merged.pop("place", None)
    merged.update(spec)
    p = BankParams.from_dict(merged)
    points = p.along if p.along is not None else p.seen
    if p.place is None:
        p.place = "line" if points is not None else "valley"
    if p.along is not None and p.seen is not None:
        raise ValueError("a bank takes along or seen, not both")
    if p.place == "line" and points is None:
        raise ValueError("a bank with \"place\": \"line\" needs points: along or seen")
    if points is not None:
        if p.place != "line":
            raise ValueError(f"a bank with points lies along them: leave out \"place\": {p.place!r}")
        if len(points) < 1 or any(len(q) not in (2, 3) for q in points):
            raise ValueError("the points of a bank are [x, y] or [x, y, z], and those of seen [across, down] or [across, down, distance]")
    if len(p.between) != 2 or not p.between[0] < p.between[1]:
        raise ValueError(f"between needs a lower and a higher share, got {p.between}")
    return p


def banks_of(spec) -> list[BankParams]:
    """The banks asked for: one or a list, each a preset name or a dict."""
    if spec in (None, False, []):
        return []
    return [resolve(one) for one in (spec if isinstance(spec, (list, tuple)) else [spec])]


# ------------------------------------------------------------------------------------ what the camera sees


@dataclass
class View:
    """A camera in plain numbers: where it stands, its axes, and the tangents of half its picture's width and height."""

    eye: tuple
    right: tuple
    up: tuple
    ahead: tuple
    half: tuple = (0.72, 0.54)
    shift: tuple = (0.0, 0.0)               # of the picture against its axis, in the same tangents

    @classmethod
    def of_camera(cls, camera, size) -> "View":
        """From a camera object, for pictures of ``size`` pixels."""
        import bpy

        bpy.context.view_layer.update()
        matrix, data = camera.matrix_world, camera.data
        right, up, back = (tuple(float(matrix[i][k]) for i in range(3)) for k in range(3))
        long = data.sensor_width / data.lens                                  # of the longer side of the picture
        half = [0.5 * long * n / max(size) for n in size]
        return cls(tuple(float(c) for c in matrix.translation), right, up, tuple(-c for c in back), tuple(half),
                   (data.shift_x * long, data.shift_y * long))

    @classmethod
    def looking(cls, eye, at, half=(0.72, 0.54)) -> "View":
        ahead = np.asarray(at, float) - np.asarray(eye, float)
        ahead /= np.linalg.norm(ahead)
        right = np.cross(ahead, (0.0, 0.0, 1.0))
        right = right / np.linalg.norm(right) if np.linalg.norm(right) > 1e-6 else np.array([1.0, 0.0, 0.0])
        return cls(tuple(map(float, eye)), tuple(right), tuple(np.cross(right, ahead)), tuple(ahead), tuple(half))

    def ray(self, across: float, down: float) -> np.ndarray:
        """Direction of the line of sight through a point of the picture, given in shares from its upper left corner."""
        d = np.asarray(self.ahead) + ((2.0 * across - 1.0) * self.half[0] + self.shift[0]) * np.asarray(self.right) \
            + ((1.0 - 2.0 * down) * self.half[1] + self.shift[1]) * np.asarray(self.up)
        return d / np.linalg.norm(d)

    def spread(self) -> float | None:
        """Half the angle of bearings the camera takes in, in radians, or None when it may look at any of them."""
        steep = abs(math.asin(max(-1.0, min(1.0, self.ahead[2]))))
        wide = math.hypot(self.half[0] + abs(self.shift[0]), self.half[1] + abs(self.shift[1]))
        reach = math.atan(wide)
        if steep + reach > math.radians(75.0):
            return None
        return min(math.atan(wide / math.cos(steep)) + math.radians(4.0), math.pi)

    def holds(self, x, y) -> np.ndarray:
        """Whether places lie in the bearings the camera takes in, or close around it."""
        half = self.spread()
        dx, dy = x - self.eye[0], y - self.eye[1]
        if half is None:
            return np.ones(np.shape(dx), bool)
        turn = np.arctan2(dx, dy) - math.atan2(self.ahead[0], self.ahead[1])
        return (np.abs((turn + np.pi) % (2.0 * np.pi) - np.pi) < half) | (np.hypot(dx, dy) < 25.0)


def on_land(points, view: View, height_at, farthest: float = 15000.0) -> list[list[float]]:
    """Points of the picture as points of the scene: where the line of sight meets the ground, or at the distance given with the point.
    A line that meets no ground, in the sky above a crest, ends at the crest under it."""
    steps = np.geomspace(0.5, farthest, 4000)
    out = []
    for point in points:
        d, eye = view.ray(*point[:2]), np.asarray(view.eye)
        if len(point) > 2:
            far = float(point[2])
        else:
            x, y, z = (eye[k] + d[k] * steps for k in range(3))
            over = z - np.asarray(height_at(x, y), float)
            hit = np.nonzero(over < 0.0)[0]
            # Nothing there: the land that comes nearest to the line, as seen from the camera.
            far = float(steps[hit[0]] if len(hit) else steps[np.argmin(np.where(steps > 20.0, over / steps, np.inf))])
        out.append([float(eye[k] + d[k] * far) for k in range(3)])
    return out


# ------------------------------------------------------------------------------------------- the land as mist feels it


@dataclass
class Lie:
    """A coarse map of the land around the cameras: its heights, and under every place the floor of the valley and the summits around."""

    x0: float
    y0: float
    cell: float
    ground: np.ndarray
    maps: dict = field(default_factory=dict)

    @classmethod
    def around(cls, height_at, middle, reach: float, count: int = 385) -> "Lie":
        axis = np.linspace(-reach, reach, count)
        x, y = np.meshgrid(middle[0] + axis, middle[1] + axis)
        z = np.asarray(height_at(x.ravel(), y.ravel()), np.float32).reshape(x.shape)
        return cls(float(x[0, 0]), float(y[0, 0]), float(axis[1] - axis[0]), z)

    def floor(self, drop: float) -> np.ndarray:
        """Height of the valley floor that belongs to every place: the lowest ground within ``drop`` meters, smoothed."""
        from ..ground.terrain_erosion import blur

        key = ("floor", round(drop))
        if key not in self.maps:
            cells = max(1, int(round(drop / self.cell)))
            low = _spread(self.ground, cells, np.minimum)
            # A floor that falls downstream would be read too low by what it falls on the way, so half of that is taken back.
            self.maps[key] = blur(_spread(low, max(cells // 2, 1), np.maximum), max(0.35 * cells, 0.6))
        return self.maps[key]

    def share(self) -> np.ndarray:
        """How high every place lies between the valley floors (0) and the summits (1) within 2.5 km."""
        from ..ground.terrain_erosion import blur

        if "share" not in self.maps:
            cells = max(1, int(round(2500.0 / self.cell)))
            low, high = (blur(_spread(self.ground, cells, pick), 0.4 * cells) for pick in (np.minimum, np.maximum))
            self.maps["share"] = np.clip((self.ground - low) / np.maximum(high - low, 20.0), 0.0, 1.0)
        return self.maps["share"]

    def steep(self) -> np.ndarray:
        """Slope in degrees of the land without its small shapes."""
        if "steep" not in self.maps:
            gy, gx = np.gradient(self.ground, self.cell)
            self.maps["steep"] = np.degrees(np.arctan(np.hypot(gx, gy)))
        return self.maps["steep"]

    def read(self, values: np.ndarray, x, y) -> np.ndarray:
        ny, nx = values.shape
        u, v = (np.clip((c - c0) / self.cell, 0.0, n - 1.001) for c, c0, n in ((x, self.x0, nx), (y, self.y0, ny)))
        i, j = u.astype(np.int32), v.astype(np.int32)
        u, v = (u - i).astype(np.float32), (v - j).astype(np.float32)
        return ((values[j, i] * (1 - u) + values[j, i + 1] * u) * (1 - v) + (values[j + 1, i] * (1 - u) + values[j + 1, i + 1] * u) * v).astype(np.float32)


def _spread(values: np.ndarray, cells: int, pick) -> np.ndarray:
    """The lowest (np.minimum) or highest (np.maximum) value within ``cells`` in every direction."""
    out = values
    for axis in (0, 1):
        done = 0
        while done < cells:
            step = min(max(done, 1), cells - done)
            n = out.shape[axis]
            step = min(step, n - 1)
            index = np.arange(n)
            ahead = np.take(out, np.minimum(index + step, n - 1), axis=axis)
            behind = np.take(out, np.maximum(index - step, 0), axis=axis)
            out = pick(pick(out, ahead), behind)
            done += step
            if step == n - 1:
                break
    return out


def _step(a, b, x):
    """0 at a, 1 at b, smooth in between; a may be the larger one."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------------------------------------- one bank


class Bank:
    """One bank on one land. ``columns`` says how much mist may stand over places, ``amount`` how much there is at points."""

    def __init__(self, p: BankParams, lie: Lie, views: list[View], height_at, seed: int):
        self.p, self.lie, self.seed, self.eyes = p, lie, int(seed), [v.eye[:2] for v in views]
        view = views[0] if views else None
        self.tall = p.tall if p.tall is not None else 0.6 * p.deep
        self.grain = p.grain if p.grain is not None else min(max(0.25 * p.wide, 1.0), 400.0)
        self.top = (1.35 if p.place == "valley" else 1.5) * p.deep
        self.line = None
        if p.place == "line":
            points = p.along
            if points is None:
                if view is None:
                    raise ValueError("a bank given by seen needs a camera")
                points = on_land(p.seen, view, height_at)
            ground = np.asarray(height_at(np.array([float(q[0]) for q in points]), np.array([float(q[1]) for q in points])), float)
            self.line = [[float(q[0]), float(q[1]), float(q[2]) if len(q) > 2 else float(g) + 0.3 * p.deep] for q, g in zip(points, ground)]
            if len(self.line) == 1:                  # one point is a bank as long as it is wide
                x, y, z = self.line[0]
                self.line = [[x - 0.25 * p.wide, y, z], [x + 0.25 * p.wide, y, z]]
        self.edge = None
        if p.place in ("slopes", "gullies"):
            x, y = np.meshgrid(lie.x0 + lie.cell * np.arange(lie.ground.shape[1]), lie.y0 + lie.cell * np.arange(lie.ground.shape[0]))
            band = self._band(x.ravel(), y.ravel())
            near = (band > 0.5) & (self._off(x.ravel(), y.ravel()) > 0.5)
            if view is not None:
                near &= view.holds(x.ravel(), y.ravel())
            if near.any():
                self.edge = float(np.quantile(self._patches(x.ravel()[near], y.ravel()[near], lie.ground.ravel()[near]), 1.0 - p.cover))

    def _band(self, x, y) -> np.ndarray:
        """Where on the land shreds may hang at all: steep enough, and neither in the valley nor on the summits."""
        lie, (low, high) = self.lie, self.p.between
        share = lie.read(lie.share(), x, y)
        soft = 0.25 * (high - low)
        return _step(5.0, 13.0, lie.read(lie.steep(), x, y)) * _step(low - soft, low + soft, share) * _step(high + soft, high - soft, share)

    def _off(self, x, y) -> np.ndarray:
        """0 around the camera, 1 where shreds may hang."""
        clear = self.p.clear if self.p.clear is not None else 1.5 * self.p.wide
        out = np.ones(np.shape(x), np.float32)
        for ex, ey in self.eyes if clear > 0.0 else []:
            out = out * _step(0.8 * clear, 1.2 * clear, np.hypot(x - ex, y - ey))
        return out

    def _patches(self, x, y, ground) -> np.ndarray:
        """A field that is high where a shred hangs. It is read on the slope itself, flat in height, so that shreds lie level."""
        from ..ground.terrain_noise import fbm3

        w = self.p.wide
        flat = 2.2 * self.tall if self.p.place == "slopes" else 0.8 * w
        return fbm3(np.column_stack([x / (1.15 * w), y / (1.15 * w), ground / flat]).astype(np.float32), self.seed + 3, 2)

    def box(self):
        """The square of land a line bank can reach, or None when it may be anywhere."""
        if self.line is None:
            return None
        q = np.array(self.line)[:, :2]
        r = 0.66 * self.p.wide
        return q.min(0) - r, q.max(0) + r

    def columns(self, x, y, ground, even, hollow) -> np.ndarray:
        """How much mist may stand over places, 0 to 1. ``even`` is the ground without its small shapes, ``hollow`` how deep a place lies in a gully."""
        p = self.p
        if self.line is not None:
            best, _, ends = self._along(x, y)
            return _step(1.3, 0.25, best / (0.5 * p.wide * (0.45 + 0.55 * ends)))
        if p.place == "valley":
            return _step(1.3, 0.75, (ground - self.lie.read(self.lie.floor(p.drop), x, y)) / p.deep)
        if self.edge is None:
            return np.zeros(x.shape, np.float32)
        here = self._band(x, y) * self._off(x, y) * _step(self.edge - 0.05, self.edge + 0.16, self._patches(x, y, even))
        return here * _step(0.10, 0.55, hollow) if p.place == "gullies" else here

    def _along(self, x, y):
        """Distance from the line, its height at the nearest point, and 0 to 1 from its ends inward."""
        best, level, at = np.full(x.shape, np.inf), np.zeros(x.shape), np.zeros(x.shape)
        total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.line, self.line[1:])) or 1.0
        done = 0.0
        for a, b in zip(self.line, self.line[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            long = max(math.hypot(dx, dy), 1e-3)
            t = np.clip(((x - a[0]) * dx + (y - a[1]) * dy) / long ** 2, 0.0, 1.0)
            d = np.hypot(x - a[0] - t * dx, y - a[1] - t * dy)
            near = d < best
            best, level, at = np.where(near, d, best), np.where(near, a[2] + t * (b[2] - a[2]), level), np.where(near, (done + t * long) / total, at)
            done += long
        return best, level, _step(0.0, 0.2, at) * _step(1.0, 0.8, at)

    def span(self, x, y, ground, even):
        """Lowest and highest point of the mist over places."""
        low, high = ground - 0.15 * self.p.deep, np.maximum(ground, even) + self.top
        if self.p.place == "valley":
            high = self.lie.read(self.lie.floor(self.p.drop), x, y) + self.top
        elif self.line is not None:
            level = self._along(x, y)[1]
            low, high = np.maximum(low, level - 2.0 * self.tall), np.minimum(high, level + 2.0 * self.tall)
        return low, high

    def amount(self, x, y, z, here, even, uphill) -> np.ndarray:
        """Mist at points, 0 to 1. ``here`` comes from :meth:`columns`; ``uphill`` is the slope of the even ground, as two columns."""
        from ..ground.terrain_noise import fbm3, noise3

        p, size = self.p, self.grain
        over = np.maximum(z - even, 0.0)
        if p.place == "valley":
            up = np.clip((z - self.lie.read(self.lie.floor(p.drop), x, y)) / p.deep, 0.0, None)
            profile = _step(1.3, 0.55, up)
        else:
            up = over / p.deep
            profile = _step(1.5, 0.15, up) * (0.55 + 0.45 * _step(0.0, 0.22, up))
        if self.line is not None:
            here = here * np.exp(-((z - self._along(x, y)[1]) / self.tall) ** 2)
        # The wind, turned up the slope: shreds are drawn out along this direction.
        turn = math.radians(p.wind)
        along = np.column_stack([math.sin(turn) + 1.5 * uphill[:, 0], math.cos(turn) + 1.5 * uphill[:, 1], np.zeros(len(x))])
        along[:, 2] = (along[:, :2] * uphill).sum(1)
        along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-9
        q = np.column_stack([x - p.shift * math.sin(turn), y - p.shift * math.cos(turn), z])
        q = q + noise3((q / (1.3 * size)).astype(np.float32), self.seed + 5, 3) * 0.55 * size + noise3((q / (0.33 * size)).astype(np.float32), self.seed + 6, 3) * 0.16 * size
        # billows, longer along the wind than across and flat
        u = (q * along).sum(1, keepdims=True)
        squeezed = (q - 0.42 * u * along) / size
        squeezed[:, 2] *= 1.5
        shape = 0.58 * fbm3(squeezed.astype(np.float32), self.seed + 7, 5, gain=0.58)
        # threads: fine noise smeared along the same direction
        smear = 0.0
        fine = 0.13 * size
        for k, weight in zip((-1.5, -0.5, 0.5, 1.5), (0.2, 0.3, 0.3, 0.2)):
            smear = smear + weight * fbm3(((q + k * 0.24 * size * along) / fine).astype(np.float32), self.seed + 8, 2)
        shape = shape + (0.10 + 0.34 * p.torn) * smear
        cut = 0.02 + (0.20 + 0.46 * p.torn) * (1.0 - here * profile)
        soft = 0.62 - 0.42 * p.torn
        body = 0.34 + 0.45 * (0.65 - p.torn)               # a soft body is full, a torn one has holes
        return (_step(cut - 0.10, cut + soft, shape + body) ** 1.25 * (0.25 + 0.75 * here) * _step(0.0, 0.12, here * profile)).astype(np.float32)


# ------------------------------------------------------------------------------------------------------- the grids


def _rings(views: list[View], reach: float) -> list[tuple]:
    """Inner and outer distance and size of a voxel for each grid."""
    out = []
    for near, far in zip(RINGS, RINGS[1:]):
        if near >= reach:
            break
        out.append((near, far if far < reach else None, CELL * far))
    return out


def _weight(d, near, far):
    """Share of a ring in what lies ``d`` meters off. The shares of neighbors add up to 1."""
    inner = 1.0 if near <= 0.0 else _step(0.85 * near, 1.15 * near, d)
    return inner * (1.0 if far is None else _step(1.15 * far, 0.85 * far, d))


def work_out(banks: list[BankParams], height_at, views: list[View], seed: int = 0, reach: float | None = None, detail: float = 1.0) -> list[dict]:
    """The mist as grids: ``{"first": corner, "cell": [x, y, z], "values": array [x, y, z] of density}``. Needs no Blender.

    A ring of distance around the cameras has a grid of its own, with voxels of 0.3 percent of its distance at ``detail`` 1, and only
    what the cameras can see is worked out."""
    from ..ground.terrain_erosion import blur

    views = views or [View.looking((0.0, -1.0, 1.7), (0.0, 0.0, 1.7))]
    eyes = np.array([v.eye[:2] for v in views])
    middle = eyes.mean(0)
    apart = float(np.hypot(*(eyes - middle).T).max())
    reach = float(min(reach or 12000.0, RINGS[-1]))
    height = lambda x, y: np.asarray(height_at(np.asarray(x, float).ravel(), np.asarray(y, float).ravel()), np.float32).reshape(np.shape(x))
    lie = Lie.around(height, middle, 1.1 * (reach + apart))
    made = [Bank(p, lie, views, height, seed + 97 * i) for i, p in enumerate(banks)]
    out = []
    for near, far, cell in _rings(views, reach):
        edge = 1.15 * (far or reach)
        cell = cell / detail if far else CELL * min(1.3 * near, reach) / detail
        # the part of the land this ring can see mist on
        corner = []
        for view in views:
            half = view.spread()
            turn = np.linspace(-np.pi, np.pi, 73) if half is None else math.atan2(view.ahead[0], view.ahead[1]) + np.linspace(-half, half, 41)
            for r in (0.85 * near, edge):
                corner.append(np.column_stack([view.eye[0] + r * np.sin(turn), view.eye[1] + r * np.cos(turn)]))
        corner = np.concatenate(corner)
        low, high = corner.min(0), corner.max(0)
        boxes = [b.box() for b in made]
        if all(b is not None for b in boxes):
            low = np.maximum(low, np.min([b[0] for b in boxes], axis=0))
            high = np.minimum(high, np.max([b[1] for b in boxes], axis=0))
        if (high <= low).any():
            continue
        n = np.ceil((high - low) / cell).astype(int) + 1
        x, y = np.meshgrid(low[0] + cell * np.arange(n[0]), low[1] + cell * np.arange(n[1]), indexing="ij")
        away = np.min([np.hypot(x - v.eye[0], y - v.eye[1]) for v in views], axis=0)
        inside = np.any([v.holds(x, y) for v in views], axis=0) & (away < edge) & (away > 0.85 * near)
        if not inside.any():
            continue
        ground = height(x, y)
        grid = _one_grid(made, ground, x, y, inside, _weight(away, near, far).astype(np.float32) * (_step(1.15 * reach, 0.8 * reach, away) if far is None else 1.0),
                         low, cell, blur)
        if grid is not None:
            out.append(grid)
    return out


def sight(grids: list[dict], view: View) -> float:
    """How far one sees from the camera into the mist right around it, in meters; infinite when it stands in clear air."""
    thickest = 0.0
    for grid in grids[:1]:
        at = [int(round((e - f) / c)) for e, f, c in zip(view.eye, grid["first"], grid["cell"])]
        if all(0 <= i < n for i, n in zip(at, grid["values"].shape)):
            thickest = float(grid["values"][tuple(slice(max(i - 3, 0), i + 4) for i in at)].mean())
    return 3.0 / (SIGMA * thickest) if thickest > 1e-3 else math.inf


def _one_grid(made, ground, x, y, inside, share, low, cell, blur):
    """All banks on one grid. Where two overlap the thicker one counts."""
    plans = []
    for bank in made:
        # Mist flows over small shapes, so it follows the ground without them.
        smooth = blur(ground, min(0.18 * bank.grain + 0.15 * bank.p.deep, 60.0) / cell)
        even = 0.35 * ground + 0.65 * smooth
        hollow = np.clip((blur(ground, 0.35 * bank.p.wide / cell) - ground) / (0.10 * bank.p.wide), 0.0, 1.0) if bank.p.place == "gullies" else ground
        at = np.nonzero(inside)
        here = bank.columns(x[at], y[at], ground[at], even[at], hollow[at])
        some = here > 0.02
        if not some.any():
            continue
        at, here = tuple(i[some] for i in at), here[some].astype(np.float32)
        lo, hi = bank.span(x[at], y[at], ground[at], even[at])
        keep = hi > lo
        if keep.any():
            slope = np.stack(np.gradient(smooth, cell), axis=-1)
            plans.append((bank, tuple(i[keep] for i in at), here[keep], lo[keep], hi[keep], even, slope))
    if not plans:
        return None
    bottom, top = min(float(q[3].min()) for q in plans), max(float(q[4].max()) for q in plans)
    first = [min(int(q[1][k].min()) for q in plans) for k in (0, 1)]
    last = [max(int(q[1][k].max()) for q in plans) for k in (0, 1)]
    size = [b - a + 1 for a, b in zip(first, last)]
    step = max(0.65 * cell, (top - bottom) * size[0] * size[1] / MOST)
    levels = int(math.ceil((top - bottom) / step)) + 1
    values = np.zeros((size[0], size[1], levels), np.float32)
    for bank, at, here, lo, hi, even, slope in plans:
        k0 = np.floor((lo - bottom) / step).astype(np.int64)
        count = np.ceil((hi - bottom) / step).astype(np.int64) + 1 - k0
        ends = np.cumsum(count)
        start = 0
        while start < len(count):                      # whole columns, about half a million points at a time
            stop = max(start + 1, int(np.searchsorted(ends, (ends[start - 1] if start else 0) + 500_000)))
            c, own = slice(start, stop), count[start:stop]
            which = np.repeat(np.arange(stop - start), own)
            k = np.arange(own.sum()) - np.repeat(np.cumsum(own) - own, own) + k0[c][which]
            i, j = at[0][c][which], at[1][c][which]
            good = (k >= 0) & (k < levels)
            i, j, k, which = i[good], j[good], k[good], which[good]
            got = bank.amount(x[i, j], y[i, j], bottom + k * step, here[c][which], even[i, j], slope[i, j]) * bank.p.density * share[i, j]
            spot = (i - first[0], j - first[1], k)
            values[spot] = np.maximum(values[spot], got)
            start = stop
    values[values < LEAST * max(q[0].p.density for q in plans)] = 0.0
    if not values.any():
        return None
    return {"first": [float(low[0] + cell * first[0]), float(low[1] + cell * first[1]), float(bottom)], "cell": [float(cell), float(cell), float(step)], "values": values}


# ------------------------------------------------------------------------------------------------- cache and scene


def _key(banks, views, height_at, seed, reach, detail, mark) -> str:
    """What the grids depend on. The land counts by what it was made from (``mark``) and by a few heights, rounded so that two machines agree."""
    eyes = [[round(float(c), 2) for c in part] for v in views for part in (v.eye, v.ahead, v.half, v.up, v.shift)]
    x, y = (c.ravel() for c in np.meshgrid(np.linspace(-3000.0, 3000.0, 5) + 111.0, np.linspace(-3000.0, 3000.0, 5) + 57.0))
    heights = [round(float(h) / 5.0) for h in np.asarray(height_at(x, y), float)]
    whole = [VERSION, [p.to_dict() for p in banks], eyes, heights, int(seed), reach, detail, mark]
    return hashlib.sha1(json.dumps(whole, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _files(banks, height_at, views, seed, reach, detail, folder, mark) -> tuple[dict, bool]:
    """Write the grids as OpenVDB files, unless they are there. Returns what the list beside them says, and whether it was there."""
    stem = os.path.join(folder, f"mist_{_key(banks, views, height_at, seed, reach, detail, mark)}")
    if os.path.exists(stem + ".json"):
        with open(stem + ".json") as f:
            facts = json.load(f)
        if all(os.path.exists(os.path.join(folder, g["file"])) for g in facts["grids"]):
            return facts, True
    cache.before_work("the grid of the banks of mist")
    import openvdb

    start = time.time()
    facts = {"grids": []}
    grids = work_out(banks, height_at, views, seed, reach, detail)
    facts["sight_m"] = [round(far) if math.isfinite(far) else None for far in (sight(grids, v) for v in views)]
    for i, grid in enumerate(grids):
        vdb = openvdb.FloatGrid()
        vdb.copyFromArray(grid["values"])
        (a, b, c), first = grid["cell"], grid["first"]
        vdb.transform = openvdb.createLinearTransform([[a, 0, 0, 0], [0, b, 0, 0], [0, 0, c, 0], [0, 0, 0, 1]])
        vdb.transform.postTranslate(tuple(first))
        vdb.name, vdb.gridClass, vdb.saveFloatAsHalf = "density", openvdb.GridClass.FOG_VOLUME, True
        name = f"{os.path.basename(stem)}_{i}.vdb"
        partial = os.path.join(folder, f"{name}.{os.getpid()}.vdb")
        openvdb.write(partial, grids=[vdb])
        os.replace(partial, os.path.join(folder, name))
        facts["grids"].append({"file": name, "voxels": int(vdb.activeVoxelCount()), "cell_m": round(a, 2), "densest": round(float(grid["values"].max()), 3)})
    facts["seconds"] = round(time.time() - start, 1)
    partial = f"{stem}.{os.getpid()}.json"
    with open(partial, "w") as f:
        json.dump(facts, f)
    os.replace(partial, stem + ".json")
    return facts, False


def build(banks: list[BankParams], height_at, views: list[View], collection, seed: int = 0, reach: float | None = None, detail: float = 1.0,
          haze_km: float | None = None, mark="", folder: str | None = None) -> dict:
    """Put the banks into the current scene and return a report. ``haze_km`` is the visibility of the haze that is painted into the land,
    which then veils the banks as well; None when the air itself is a volume or there is no haze."""
    import bpy

    from . import clouds

    if folder is None:
        folder = os.path.join(os.path.dirname(bpy.data.filepath), "geosky_cache") if bpy.data.filepath else clouds.shared_folder()
    os.makedirs(folder, exist_ok=True)
    facts, reused = _files(banks, height_at, views, seed, reach, detail, folder, mark)
    if facts["grids"]:
        material = clouds.cloud_material("mist_banks", SIGMA, visibility=1000.0 * (haze_km or 0.0), sky_haze=bool(haze_km))
    for i, grid in enumerate(facts["grids"]):
        volume = bpy.data.volumes.new(f"mist_{i}")
        volume.filepath = os.path.join(folder, grid["file"])
        volume.render.space = "WORLD"
        volume.materials.append(material)
        collection.objects.link(bpy.data.objects.new(f"mist_{i}", volume))
    notes = [f"bank {i}: {n}" for i, p in enumerate(banks) for n in getattr(p, "notes", [])]
    for i, far in enumerate(facts.get("sight_m", [])):
        if far is not None and far < 2000:
            notes.append(f"camera {i + 1} stands in the mist and sees about {far} m: raise it above the bank (deep), or move the bank away with seen or along")
    if not facts["grids"]:
        notes.append("none of the banks lies where a camera can see it. valley needs low ground in view, slopes and gullies need hillsides; seen puts a bank at a point of the picture")
    return {"banks": [p.place for p in banks], "grids": [{k: g[k] for k in ("voxels", "cell_m", "densest")} for g in facts["grids"]],
            "voxels": sum(g["voxels"] for g in facts["grids"]), "cache_files": [os.path.join(folder, g["file"]) for g in facts["grids"]],
            "cache_reused": reused, "seconds": 0.0 if reused else facts["seconds"], "notes": notes}
