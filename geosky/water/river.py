"""A river that runs: takes the river of a valley over from its terrain, and gives it a bed in pools and riffles and a surface that moves.

The land finds the river and lays its channel (:mod:`geosky.ground.terrain_river`). Here it is given its water: :mod:`geosky.water.stream` works out how it runs
over the bed and around what stands in it, :mod:`geosky.water.current` raises its waves, and :mod:`geosky.water.things` adds what stones do. NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..ground.terrain_noise import noise2
from . import current, things as standing_things
from .stream import Flow, Riffles
from .waves import GRAVITY, ease


@dataclass
class Running:
    """The water of a river near a viewpoint at one moment."""

    bed: Riffles
    flow: Flow
    ground_at: object
    time: float
    seed: int
    liveliness: float = 1.0
    things: list = field(default_factory=list)

    @classmethod
    def near(cls, bed: Riffles, ground_at, eye, time: float, seed: int, liveliness: float = 1.0, things=()) -> "Running":
        """Work out the flow around the viewpoint ``eye``. Far from it the water is taken to run along the channel."""
        wide = float(np.median(bed.river.width))
        # The middle of what is seen: some way ahead of the eye, and farther ahead from higher up.
        x, y = _middle(bed, eye, wide)
        reach = float(np.clip(4.5 * wide + 30.0, 40.0, 220.0))
        cell = float(np.clip(wide / 55.0, 0.10, 2.0))
        # A mesh of large cells may cut the channel in two; the water finds its way all the same.
        under = lambda px, py: np.minimum(ground_at(px, py), bed.level(px, py) - bed.least(px, py))
        return cls(bed, Flow.around(x, y, reach, cell, bed.level, under, things), ground_at, float(time), int(seed), float(liveliness), list(things))

    def closest(self, eye, level: float):
        """How close together the circles of the mesh have to lie, by their distance: close enough for the waves of the near water."""
        d = self.flow.depth
        half = 0.5 * d.cell * (d.values.shape[0] - 1)
        last = float(np.hypot(abs(d.x0 + half - eye.x) + half, abs(d.y0 + half - eye.y) + half))
        above = max(eye.z - level, 0.3)
        return lambda r: max(0.022, np.radians(eye.pixel) * np.hypot(r, above) * (1.6 + r / 30.0)) if r < last else np.inf

    def away(self, x, y) -> np.ndarray:
        """Share of the flow that is taken from the channel alone: 0 near the viewpoint, 1 beyond the grid."""
        d = self.flow.depth
        half = 0.5 * d.cell * (d.values.shape[0] - 1)
        return ease(0.82, 0.97, np.maximum(np.abs(x - d.x0 - half), np.abs(y - d.y0 - half)) / half)

    def along(self, x, y, depth) -> tuple[np.ndarray, np.ndarray]:
        """The way the water runs by the channel alone: down the valley, at the speed that depth and fall allow."""
        r = self.bed.river
        s, n = r.course.locate(x, y, float(r.floor.max()) * 1.05 + 3.0 * float(r.width.max()))
        tx, ty = (np.interp(s, r.s, t) for t in r.course.tangents())
        lean = np.interp(s, r.s, r.lean)
        ex, ey = -(tx + lean * ty), -(ty - lean * tx)
        size = np.maximum(np.hypot(ex, ey), 1e-9)
        fast = np.maximum(depth, 0.0) ** (2.0 / 3.0) * np.sqrt(np.maximum(np.interp(s, r.s, r.fall), 3e-4)) / 0.04
        fast = np.where(np.isfinite(n), np.minimum(fast, 3.0), 0.0)
        return ex / size * fast, ey / size * fast

    def at(self, x, y, level, depth, spacing) -> dict[str, np.ndarray]:
        """The surface at points whose still ``level`` and ``depth`` are known: ``rise`` over the level, ``foam``, ``milk``, ``ruffle`` (how strong the fine ripples are
        that the mesh cannot carry), and ``drift`` and ``drift2`` with their ``share``, where the water there came from."""
        far = self.away(x, y)
        u, v = self.flow.at(x, y)
        near = far < 1.0
        if np.any(~near):
            au, av = self.along(x, y, depth)
            u, v = u * (1 - far) + au * far, v * (1 - far) + av * far
        speed = np.hypot(u, v)
        rise = self.flow.step.at(x, y, outside=0.0) * (1.0 - far)
        deep = np.maximum(depth, 0.0)
        rough = current.strength(speed, np.maximum(deep, 0.02)) * ease(0.0, 0.05, deep)
        foam, calm, more = np.zeros(x.size), np.ones(x.size), np.zeros(x.size)
        at = np.flatnonzero(near)
        if at.size:
            px, py, sp = x[at], y[at], spacing[at]
            behind = None
            if self.things:
                made = standing_things.wake(self.things, self.flow, px, py, self.time, self.seed)
                calm[at], more[at] = made["calm"], made["rough"]
                foam[at] = made["foam"]
                rise[at] += made["rise"]
                behind = lambda qx, qy: standing_things.wake(self.things, self.flow, qx, qy, self.time, self.seed)["rough"]
            still, power = current.standing(self.flow, px, py, sp, self.time, self.seed, self.liveliness)
            moving = current.carried(self.flow, px, py, sp, self.time, self.seed, self.liveliness, behind)
            shallow = ease(0.01, 0.14, deep[at]) * (1.0 - far[at]) * calm[at]
            rise[at] += (still + moving) * shallow
            # A trough never reaches the bed.
            least = 0.75 * deep[at] + 1e-4
            rise[at] = np.where(rise[at] < 0.0, -least * np.tanh(-np.minimum(rise[at], 0.0) / least), rise[at])
            # The crests of the steepest standing waves tumble, where the water is fast against its depth.
            froude = speed[at] / np.sqrt(GRAVITY * np.maximum(deep[at], 0.06))
            tumbles = ease(0.75, 1.9, still / np.sqrt(np.maximum(power, 1e-10))) * ease(0.62, 1.05, froude) * ease(0.008, 0.035, np.sqrt(power))
            torn = np.clip(0.54 + 0.55 * noise2(px / 0.55, py / 0.55, self.seed + 5882) + 0.35 * noise2(px / 0.19, py / 0.19, self.seed + 5883), 0.20, 0.68)
            foam[at] = np.maximum(foam[at], torn * tumbles * ease(0.06, 0.24, deep[at]) * min(self.liveliness, 1.0))
        # White water drawn out below where it was made.
        shreds = ease(0.60, 1.0, rough) * np.clip(0.25 + 0.9 * noise2(x / 2.4, y / 2.4, self.seed + 5881), 0.0, 0.6)
        foam = np.maximum(foam, 0.45 * shreds * ease(0.06, 0.24, deep) * min(self.liveliness, 1.0))
        first, second, share = current.drift(self.flow, x, y, self.time, self.seed) if at.size else (np.stack([x, y], axis=1),) * 2 + (np.zeros(x.size),)
        ruffle = (0.10 + 0.25 * ease(0.1, 0.9, speed) + 1.35 * rough + 1.1 * more) * (0.25 + 0.75 * calm)
        return {"rise": rise, "foam": np.clip(foam, 0.0, 1.0), "milk": np.clip(0.8 * foam * ease(0.1, 0.5, deep), 0.0, 1.0), "ruffle": ruffle,
                "drift": first, "drift2": second, "share": share, "speed": speed}

    def heights(self, x, y) -> np.ndarray:
        """Height of the surface at points, with its waves."""
        x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
        level = self.bed.level(x, y)
        depth = level - self.ground_at(x, y)
        return level + self.at(x, y, level, depth, np.full(x.size, 0.03))["rise"]


def _middle(bed: Riffles, eye, wide: float) -> tuple[float, float]:
    """The place on the river that lies in the middle of the near part of the view."""
    r = bed.river
    tx, ty = r.course.tangents()
    x, y = r.course.x + r.offset * ty, r.course.y - r.offset * tx
    away = np.hypot(x - eye.x, y - eye.y)
    off = np.abs(np.angle(np.exp(1j * (np.arctan2(x - eye.x, y - eye.y) - np.radians(eye.bearing)))))
    want = away + 2.0 * wide * np.clip(off / np.radians(max(0.5 * eye.width, 10.0)), 0.0, 6.0)
    i = int(np.argmin(want))
    near = np.array([x[i], y[i]])
    ahead = np.array([eye.x + 2.2 * wide * np.sin(np.radians(eye.bearing)), eye.y + 2.2 * wide * np.cos(np.radians(eye.bearing))])
    j = int(np.argmin(np.hypot(x - ahead[0], y - ahead[1])))
    middle = 0.5 * (near + [x[j], y[j]])
    return float(middle[0]), float(middle[1])
