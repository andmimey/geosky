"""Land on a ball: finished land bent down on every side until it closes, a small world to stand on.

The land is made flat like any other and bent at the very end. A place keeps its distance from the stage, measured
along the ground, and its direction, and what was its height is now its height above the ball. So hills, turf and
water come out as they would on level ground, and the steepness that decides where rock shows is measured
against the local upright. The stage is the top of the ball, at z = 0, and the middle of the ball lies straight below it.

Everything farther from the stage than half the way round falls together in the point opposite to it. Toward
that point the relief dies away, so that the land meets itself there without a step.
"""

from __future__ import annotations

import numpy as np

from .terrain_mesh import Sampler
from .terrain_shape import smoothstep

CALM = (0.80, 0.97)     # share of the way to the far point over which the relief dies away
ROUNDS = 12             # steps of the search for the ground over a point; each one shrinks the error by the slope of the land


def bend(points: np.ndarray, stage: tuple[float, float], radius: float) -> np.ndarray:
    """Flat land as (n, 3) points, laid on the ball whose top is the stage."""
    points = np.asarray(points, np.float64)
    dx, dy = points[:, 0] - stage[0], points[:, 1] - stage[1]
    along = np.hypot(dx, dy)
    angle = np.minimum(along / radius, np.pi)
    height = points[:, 2] * (1.0 - smoothstep(*CALM, angle / np.pi))
    out = (radius + height) * np.sin(angle) / np.maximum(along, 1e-12)
    return np.stack([stage[0] + dx * out, stage[1] + dy * out, (radius + height) * np.cos(angle) - radius], axis=1)


def wrap(surface: dict, stage: tuple[float, float], radius: float) -> dict:
    """The arrays of a finished surface, bent and closed. ``flat`` keeps the points as they were, which the water needs."""
    points, sizes, corners = surface["points"], surface["sizes"], surface["corners"]
    beyond = np.hypot(points[:, 0] - stage[0], points[:, 1] - stage[1]) >= np.pi * radius
    out = dict(surface)
    if beyond.any():
        # All points past the far point become one, and faces that lose their area by that are left out.
        kept = np.flatnonzero(~beyond)
        number = np.full(len(points), len(kept), np.int64)
        number[kept] = np.arange(len(kept))
        source = np.append(kept, np.flatnonzero(beyond)[0])
        corners = number[corners]
        first = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        face = np.repeat(np.arange(len(sizes)), sizes)
        following = np.arange(len(corners)) + 1
        following[first + sizes - 1] = first
        single = corners != corners[following]
        left = np.bincount(face[single], minlength=len(sizes))
        ends = np.bincount(face[single & (corners == len(kept))], minlength=len(sizes))
        whole = (left >= 3) & (ends <= 1)
        out["sizes"] = left[whole].astype(np.int32)
        out["corners"] = corners[single & whole[face]].astype(np.int32)
        points = points[source]
        out["layers"] = {name: values[source] for name, values in surface["layers"].items()}
        if surface.get("water") is not None:
            out["water"] = surface["water"][source]
    out["flat"] = points
    out["points"] = bend(points, stage, radius).astype(np.float32)
    return out


class BallSampler(Sampler):
    """The questions of :class:`~geosky.ground.terrain_mesh.Sampler`, answered for land on a ball.

    ``x`` and ``y`` are places in the scene, as always, and the answer is the ground straight below, on the upper half of the
    ball. A point beside the ball gets the height of its widest part. ``slope_at`` is measured against the local upright, away
    from the middle of the ball, so that it says how steep a place is for someone who stands there.
    """

    def __init__(self, flat: Sampler, stage: tuple[float, float], radius: float):
        self.flat, self.stage, self.radius = flat, stage, radius
        self.layers, self.water_level = flat.layers, flat.water_level

    def _spot(self, x, y) -> tuple:
        """Where on the flat land the ground at (x, y) came from: its x, y, height, distance from the stage and angle."""
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        dx, dy = x - self.stage[0], y - self.stage[1]
        out = np.hypot(dx, dy)
        away = np.maximum(out, 1e-12)
        height = np.zeros(x.shape)
        for _ in range(ROUNDS):
            angle = np.arcsin(np.minimum(out / (self.radius + height), 1.0))
            along = angle * self.radius
            fx, fy = self.stage[0] + dx / away * along, self.stage[1] + dy / away * along
            height = self.flat.height_at(fx, fy)
        angle = np.arcsin(np.minimum(out / (self.radius + height), 1.0))
        return fx, fy, height, along, angle, dx / away, dy / away

    def height_at(self, x, y) -> np.ndarray:
        _, _, height, _, angle, _, _ = self._spot(x, y)
        return (self.radius + height) * np.cos(angle) - self.radius

    def normal_at(self, x, y) -> np.ndarray:
        fx, fy, height, along, angle, ox, oy = self._spot(x, y)
        n = self.flat.normal_at(fx, fy)
        # Bent land is a little longer or shorter than it was flat, outward and around, and its slopes with it.
        wide = (self.radius + height) * np.sin(angle)
        outward = (n[..., 0] * ox + n[..., 1] * oy) * self.radius / (self.radius + height)
        around = (n[..., 1] * ox - n[..., 0] * oy) * np.where(along > 1e-6, along / np.maximum(wide, 1e-12), 1.0)
        s, c, up = np.sin(angle), np.cos(angle), n[..., 2]
        level = outward * c + up * s
        out = np.stack([level * ox - around * oy, level * oy + around * ox, up * c - outward * s], axis=-1)
        return out / np.linalg.norm(out, axis=-1, keepdims=True)

    def slope_at(self, x, y) -> np.ndarray:
        fx, fy, *_ = self._spot(x, y)
        return self.flat.slope_at(fx, fy)

    def layer_at(self, name: str, x, y) -> np.ndarray:
        fx, fy, *_ = self._spot(x, y)
        return self.flat.layer_at(name, fx, fy)

    def water_at(self, x, y) -> np.ndarray:
        fx, fy, _, _, angle, _, _ = self._spot(x, y)
        return (self.radius + self.flat.water_at(fx, fy)) * np.cos(angle) - self.radius

    def under_water(self, x, y) -> np.ndarray:
        fx, fy, *_ = self._spot(x, y)
        return self.flat.under_water(fx, fy)
