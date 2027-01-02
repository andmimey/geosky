"""Lines of sight over land: what a camera can and cannot see of something that stands on it. Needs no Blender."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

REACH = (0.3, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def hidden_below(eye, foot, height_at, cover: float = 0.0, samples: int = 160) -> tuple[float, float]:
    """How much of something standing at ``foot`` the land hides from ``eye``.

    Returns ``(meters hidden, distance from the eye to what hides it)``; 0 meters when the foot is in view.
    ``height_at(x, y)`` gives the ground for arrays of places. ``cover`` is the height of what grows on the ground
    between the two, such as the seed heads of a hay field: a low camera on ground that rises even a little looks into
    the grass tips of the rise, and they cut off the lower part of everything behind. The answer is one of ``REACH``."""
    eye, foot = np.asarray(eye, float), np.asarray(foot, float)
    far = float(np.linalg.norm((foot - eye)[:2]))
    steps = np.linspace(0.0, 1.0, samples + 2)[1:-1]
    steps = steps[steps * far > 0.5]                  # what stands right at the lens is the camera's own business
    if not len(steps):
        return 0.0, 0.0
    hidden, where = 0.0, 0.0
    for up in REACH:
        line = eye + steps[:, None] * (foot + (0.0, 0.0, up) - eye)
        over = np.asarray(height_at(line[:, 0], line[:, 1]), float) + cover - line[:, 2]
        if over.max() <= 0.0:
            break
        hidden, where = up, float(steps[int(over.argmax())] * far)
    return hidden, where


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
    def of_spec(cls, camera: dict, render: dict) -> "View":
        """From a camera of a spec, before there is any land for it to stand on: it needs a location and a look_at of three numbers."""
        place, aim = camera.get("location"), camera.get("look_at")
        if any(not isinstance(v, (list, tuple)) or len(v) != 3 for v in (place, aim)):
            raise ValueError(f"camera {camera.get('name', 'main')!r} needs a location [x, y, z] and a look_at [x, y, z], because land is laid out by what it sees")
        size = render.get("resolution", (1280, 960))
        made = cls.looking(place, aim, [18.0 / float(camera.get("lens", 35.0)) * n / max(size) for n in size])
        turn = math.radians(float(camera.get("roll") or 0.0))
        right, up = np.asarray(made.right), np.asarray(made.up)
        made.right, made.up = tuple(math.cos(turn) * right - math.sin(turn) * up), tuple(math.cos(turn) * up + math.sin(turn) * right)
        return made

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

    def at(self, x: float, y: float, z: float) -> tuple[float, float]:
        """Where a place shows in the picture, in shares from its upper left corner; outside 0 to 1 it does not."""
        d = np.array([x, y, z], float) - self.eye
        deep = float(d @ self.ahead)
        if deep <= 0.0:
            return math.inf, math.inf
        across, up = (float(d @ axis) / deep - move for axis, move in ((self.right, self.shift[0]), (self.up, self.shift[1])))
        return 0.5 * (1.0 + across / self.half[0]), 0.5 * (1.0 - up / self.half[1])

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
