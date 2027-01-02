"""Blades, stalks and stems by the ten thousand, each with a shape of its own. Pure NumPy.

A blade or a stalk starts as a row of directions, one for each short piece of it. Gravity and wind turn every piece toward where they
pull (:func:`lean`), :func:`walk` strings the pieces together, and :func:`ribbons` and :func:`tubes` lay a surface around the line. All of
it works on many lines of one length at once, so a whole reed bed is a handful of array operations and no two shoots need to be alike.
"""

from __future__ import annotations

import numpy as np

from .parts import UP, Surface, chance, sheet_faces, unit


def lean(way: np.ndarray, toward, angle) -> np.ndarray:
    """Directions ``way`` (..., 3) turned toward the unit vector ``toward``. ``angle`` in radians is how far a piece turns that stands square to
    it. One that already points there, or straight away from it, feels no pull."""
    toward = np.asarray(toward, float)
    along = (way * toward).sum(-1, keepdims=True)
    across = toward - along * way
    sine = np.linalg.norm(across, axis=-1, keepdims=True)
    turn = np.reshape(np.broadcast_to(angle, way.shape[:-1]), way.shape[:-1] + (1,)) * sine
    return np.cos(turn) * way + np.sin(turn) * across / np.maximum(sine, 1e-9)


def walk(start: np.ndarray, way: np.ndarray, length) -> np.ndarray:
    """Points (n, k + 1, 3) of lines that begin at ``start`` and go ``length`` (n, or n by k) in all along the k directions ``way``."""
    k = way.shape[1]
    length = np.asarray(length, float)
    step = way * (length[:, None, None] / k if length.ndim == 1 else length[..., None])
    return np.concatenate([start[:, None], start[:, None] + np.cumsum(step, axis=1)], axis=1)


def tangents(line: np.ndarray) -> np.ndarray:
    """Direction of lines (n, k, 3) at each of their points."""
    way = np.empty_like(line)
    way[:, 1:-1] = line[:, 2:] - line[:, :-2]
    way[:, 0], way[:, -1] = line[:, 1] - line[:, 0], line[:, -1] - line[:, -2]
    return unit(way)


def square(v: np.ndarray, way: np.ndarray) -> np.ndarray:
    """``v`` made square to the directions ``way``, at length 1. Where ``v`` lies along them, any direction that is square."""
    v = np.broadcast_to(v, way.shape)
    flat = v - (v * way).sum(-1, keepdims=True) * way
    size = np.linalg.norm(flat, axis=-1, keepdims=True)
    other = np.cross(way, np.where(np.abs(way[..., 2:3]) < 0.9, UP, np.array([1.0, 0.0, 0.0])))
    return unit(np.where(size > 1e-3, flat, other))


def at_share(line: np.ndarray, share: np.ndarray, who: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points and directions on the lines ``who``, at a ``share`` (0 to 1) of the number of their pieces."""
    last = line.shape[1] - 1
    t = np.clip(share, 0.0, 1.0) * last
    j = np.minimum(t.astype(np.int64), last - 1)
    f = (t - j)[:, None]
    a, b = line[who, j], line[who, j + 1]
    return a * (1.0 - f) + b * f, unit(b - a)


def ribbons(name: str, material: str, line: np.ndarray, side: np.ndarray, half: np.ndarray, cols: int = 3, fold=0.0, attributes: dict | None = None,
            salt: np.ndarray | None = None) -> Surface:
    """Flat blades along lines (n, k, 3). ``side`` (n, 3 or n, k, 3) is the way across a blade, ``half`` (n, k) half its width, and ``fold`` how far
    its two sides are turned up, in radians. ``attributes`` holds values for each blade (n,), each row of points (n, k) or colors (n, 3 or n, k, 3)."""
    n, k = line.shape[:2]
    way = tangents(line)
    side = square(side[:, None] if side.ndim == 2 else side, way)
    up = np.cross(side, way)
    c = np.linspace(-1.0, 1.0, cols)
    fold = np.broadcast_to(np.asarray(fold, float).reshape(-1, 1) if np.ndim(fold) == 1 else fold, (n, k))
    x, z = half[..., None] * np.cos(fold)[..., None] * c, half[..., None] * np.sin(fold)[..., None] * np.abs(c)
    points = line[:, :, None] + x[..., None] * side[:, :, None] + z[..., None] * up[:, :, None]
    along = np.broadcast_to(np.linspace(0.0, 1.0, k)[None, :, None], (n, k, cols))
    meters = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(line, axis=1), axis=2), axis=1)], axis=1)
    shift = 50.0 * chance(np.arange(n) if salt is None else salt, 601)
    values = {"gs_along": along.reshape(-1), "gs_side": np.broadcast_to(c, (n, k, cols)).reshape(-1),
              "gs_rest": np.stack([half[..., None] * c + shift[:, None, None], np.zeros((n, k, cols)), np.broadcast_to(meters[..., None], (n, k, cols))], -1).reshape(-1, 3)}
    values.update({key: _each(key, v, n, k, cols) for key, v in (attributes or {}).items()})
    return Surface.of(name, material, points.reshape(-1, 3), sheet_faces(k, cols, n), values)


def tubes(name: str, material: str, line: np.ndarray, radius: np.ndarray, sides: int = 5, attributes: dict | None = None, across: np.ndarray | None = None,
          salt: np.ndarray | None = None) -> Surface:
    """Round stalks along lines (n, k, 3), with a ``radius`` (n, k) at each point. They are open at both ends, so let them start in something and
    end in a point. ``attributes`` as for :func:`ribbons`; ``across`` (n, 3) is where the first corner of each ring looks."""
    n, k = line.shape[:2]
    way = tangents(line)
    if across is None:
        bent = np.cross(way[:, 0], way[:, -1])                            # square to the plane in which the line bends
        across = np.where(np.linalg.norm(bent, axis=1, keepdims=True) > 0.02, bent, square(np.array([0.31, 0.94, 0.12]), way[:, k // 2]))
    x = square(across[:, None], way)
    y = np.cross(way, x)
    a = 2.0 * np.pi * np.arange(sides) / sides
    points = line[:, :, None] + radius[..., None, None] * (np.cos(a)[:, None] * x[:, :, None] + np.sin(a)[:, None] * y[:, :, None])
    along = np.broadcast_to(np.linspace(0.0, 1.0, k)[None, :, None], (n, k, sides))
    meters = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(line, axis=1), axis=2), axis=1)], axis=1)
    shift = 50.0 * chance(np.arange(n) if salt is None else salt, 602)
    values = {"gs_along": along.reshape(-1), "gs_side": np.zeros(n * k * sides),
              "gs_rest": np.stack([radius[..., None] * np.cos(a) + shift[:, None, None], radius[..., None] * np.sin(a), np.broadcast_to(meters[..., None], (n, k, sides))], -1).reshape(-1, 3)}
    values.update({key: _each(key, v, n, k, sides) for key, v in (attributes or {}).items()})
    return Surface.of(name, material, points.reshape(-1, 3), sheet_faces(k, sides, n, closed=True), values)


def kites(name: str, material: str, base: np.ndarray, along: np.ndarray, side: np.ndarray, long: np.ndarray, half: np.ndarray, widest: float = 0.35,
          attributes: dict | None = None) -> Surface:
    """Leaves seen from so far that four corners are enough: from ``base`` ``long`` meters in the direction ``along``, ``half`` to each side at ``widest``."""
    n = len(base)
    middle = base + along * (widest * long)[:, None]
    points = np.stack([base, middle + side * half[:, None], base + along * long[:, None], middle - side * half[:, None]], 1)
    flat = lambda v: np.broadcast_to(np.asarray(v, float), (n, 4)).reshape(-1)
    values = {"gs_along": flat([0.0, widest, 1.0, widest]), "gs_side": flat([0.0, 1.0, 0.0, -1.0]), "gs_rest": points.reshape(-1, 3)}
    for key, v in (attributes or {}).items():
        v = np.asarray(v, float)
        values[key] = np.repeat(np.broadcast_to(v, (n, 3)), 4, axis=0) if key == "gs_color" else np.repeat(np.broadcast_to(v, n), 4)
    return Surface.of(name, material, points.reshape(-1, 3), np.arange(4 * n).reshape(n, 4), values)


def _each(key: str, v, n: int, k: int, m: int) -> np.ndarray:
    """A value per blade, per row or per point as one per point. Only ``gs_color`` has three numbers."""
    v = np.asarray(v, float)
    if key == "gs_color":
        return np.broadcast_to(v.reshape({1: (1, 1, 1, 3), 2: (n, 1, 1, 3), 3: (n, k, 1, 3)}.get(v.ndim, (n, k, m, 3))), (n, k, m, 3)).reshape(-1, 3)
    return np.broadcast_to(v.reshape(v.shape + (1,) * (3 - v.ndim)), (n, k, m)).reshape(-1)
