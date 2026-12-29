"""Where a point of the scene is in a camera's picture, without Blender."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class View:
    """A camera as Blender describes one: the world position, axes (right, up, back, as columns), lens and
    sensor width in millimeters, shift in shares of the wider side, and the size of the picture in pixels."""

    location: np.ndarray
    axes: np.ndarray
    lens: float = 50.0
    shift: tuple[float, float] = (0.0, 0.0)
    size: tuple[float, float] = (1.0, 1.0)
    sensor: float = 36.0

    @classmethod
    def toward(cls, location, target, lens: float = 50.0, shift=(0.0, 0.0), size=(1.0, 1.0), sensor: float = 36.0) -> "View":
        """A level camera at ``location`` aimed at ``target``, as ``geosky.scene.look_at`` places it."""
        location = np.asarray(location, np.float64)
        back = location - np.asarray(target, np.float64)
        back = back / np.linalg.norm(back)
        right = np.cross([0.0, 0.0, 1.0], back)
        right = right / np.linalg.norm(right) if np.linalg.norm(right) > 1e-9 else np.array([1.0, 0.0, 0.0])
        return cls(location, np.stack([right, np.cross(back, right), back], axis=1), lens, tuple(shift), tuple(size), sensor)

    @classmethod
    def of(cls, camera, size) -> "View":
        """The view of a Blender camera object for pictures of ``size`` pixels."""
        matrix, data = np.array(camera.matrix_world), camera.data
        axes = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)
        return cls(matrix[:3, 3], axes, data.lens, (data.shift_x, data.shift_y), tuple(size), data.sensor_width)

    def picture(self, points) -> np.ndarray:
        """Places in the picture, (n, 3): shares from the left and from the top, and the distance in meters
        along the line of sight (negative behind the camera, where the shares mean nothing)."""
        own = (np.atleast_2d(np.asarray(points, np.float64)) - self.location) @ self.axes
        depth = -own[:, 2]
        wide = max(self.size)
        scale = self.lens / self.sensor / np.where(np.abs(depth) < 1e-9, 1e-9, depth)
        u = 0.5 + (own[:, 0] * scale - self.shift[0]) * wide / self.size[0]
        v = 0.5 - (own[:, 1] * scale - self.shift[1]) * wide / self.size[1]
        return np.stack([u, v, depth], axis=1)

    def ray(self, u: float, v: float) -> np.ndarray:
        """Unit vector from the camera through a place in the picture."""
        wide = max(self.size)
        x = ((u - 0.5) * self.size[0] / wide + self.shift[0]) * self.sensor / self.lens
        y = ((0.5 - v) * self.size[1] / wide + self.shift[1]) * self.sensor / self.lens
        way = self.axes @ np.array([x, y, -1.0])
        return way / np.linalg.norm(way)
