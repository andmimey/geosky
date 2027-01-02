"""A surface that lies on the ground near a camera and is drawn as finely as that camera can see. NumPy only, but for :func:`to_mesh`.

The land's own mesh has cells of fifteen centimeters at best. Snow with ripples, and a pavement with joints as wide as a finger, need
cells of a few millimeters at the camera's feet and no finer than a few pixels farther off. So their points lie on circles round the camera,
each a fixed share farther out than the last, close together inside the view and far apart beside and behind it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Sheet:
    """Points (``x``, ``y``) with the distance to their neighbors, and the cells between them: counterclockwise from above."""

    x: np.ndarray
    y: np.ndarray
    spacing: np.ndarray
    quads: np.ndarray
    triangles: np.ndarray


def _bearings(eye, step: float) -> np.ndarray:
    """Bearings of the rays in radians, all the way round: ``step`` degrees apart in the view and wider and wider beside it."""
    if eye.width >= 300.0:
        return np.radians(np.linspace(0.0, 360.0, int(np.ceil(360.0 / step)), endpoint=False))
    half = 0.5 * eye.width + 1.5
    inside = np.linspace(-half, half, max(8, int(np.ceil(2.0 * half / step)) + 1))
    beside, gap, angle = [], step, half
    while angle < 180.0:
        gap = min(gap * 1.2, 4.0)
        angle += gap
        beside.append(angle)
    beside = half + (np.array(beside) - half) * (180.0 - half) / (beside[-1] - half)
    return np.radians(eye.bearing + np.concatenate([-beside[:-1][::-1], inside, beside]))


def _circles(above: float, share: float, reach: float, finest: float, flat: float) -> np.ndarray:
    radii, r = [], 0.03
    while r < reach:
        radii.append(r)
        away = np.hypot(r, above)
        # Seen at a flat angle, a step along the line of sight takes up less of the picture than one across it. What stands up from the
        # surface does not shrink that way, so the steps may grow by ``flat`` at most.
        stretch = min(1.0 + 0.16 * max(r / above - 2.0, 0.0), flat)
        r += max(share * away * stretch * (2.0 if r < 0.35 * above else 1.0), finest)
    return np.array(radii + [reach])


def lay_out(eye, level: float, reach: float, fineness: float = 1.0, finest: float = 0.003, flat: float = 3.0) -> Sheet:
    """The points of a sheet round ``eye`` (see :class:`geosky.water.sheet.Eye`), which stands over ground at the height ``level``.

    ``fineness`` 1 gives cells two pixels wide, 2 cells of one pixel. ``finest`` is the smallest cell in meters, ``reach`` the radius."""
    step = max(2.0 * eye.pixel / fineness, 0.012)
    above = max(eye.z - level, 0.12)
    bearing = _bearings(eye, step)
    radius = _circles(above, np.radians(step), reach, finest, flat)
    rings, rays = radius.size, bearing.size
    r = radius[:, None]
    x, y = eye.x + r * np.sin(bearing), eye.y + r * np.cos(bearing)
    turn = np.diff(np.concatenate([bearing, bearing[:1] + 2.0 * np.pi]))
    spacing = np.maximum(np.gradient(radius)[:, None], r * np.maximum(turn, np.roll(turn, 1)))
    i, k = np.arange(rings - 1)[:, None], np.arange(rays)[None, :]
    a, b = i * rays + k, i * rays + (k + 1) % rays
    quads = np.stack([a, a + rays, b + rays, b], axis=-1).reshape(-1, 4)
    middle = rings * rays
    cap = np.stack([np.full(rays, middle), np.arange(rays), (np.arange(rays) + 1) % rays], axis=1)
    return Sheet(np.append(x.ravel(), eye.x), np.append(y.ravel(), eye.y), np.append(spacing.ravel(), spacing[0].min()), quads, cap)


def keep(sheet: Sheet, covered: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leave out every cell with no covered corner. Returns the points still used (as indices), the size of each face and its corners
    (as places in the first array)."""
    quads = sheet.quads[covered[sheet.quads].any(axis=1)]
    triangles = sheet.triangles[covered[sheet.triangles].any(axis=1)]
    used, corners = np.unique(np.concatenate([quads.ravel(), triangles.ravel()]), return_inverse=True)
    sizes = np.concatenate([np.full(len(quads), 4, np.int32), np.full(len(triangles), 3, np.int32)])
    return used, sizes, corners.reshape(-1).astype(np.int32)


def to_mesh(name: str, points: np.ndarray, sizes: np.ndarray, corners: np.ndarray, attributes: dict | None = None, smooth: bool = True):
    """A Blender mesh from arrays. ``attributes`` holds one number, or a color of three or four, for every point."""
    import bpy

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", np.asarray(points, np.float32).ravel())
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", np.asarray(corners, np.int32))
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.full(len(sizes), smooth, bool))
    for key, values in (attributes or {}).items():
        values = np.asarray(values, np.float32)
        if values.ndim == 1:
            mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", values)
        elif values.shape[1] == 3:
            mesh.attributes.new(key, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", values.ravel())
        else:
            mesh.attributes.new(key, "FLOAT_COLOR", "POINT").data.foreach_set("color", values.ravel())
    mesh.update()
    return mesh
