"""Ferns of the forest floor, as plain triangles. Pure numpy.

A fern is a crown of fronds that arch outward, this year's green and some of last year's lying brown below them. Each frond is a
stem with leaflets in pairs, and each leaflet is folded a little along its middle, with a small ear at its foot, as on a sword fern.
"""

from __future__ import annotations

import math

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
GREEN, DEAD = 0, 1
#: linear colors: a living leaflet, a dead one, the two stems, and a leaflet with a burnt edge
LIVING, GONE, STEM, DEAD_STEM, BURNT = (0.046, 0.078, 0.020), (0.145, 0.075, 0.034), (0.10, 0.085, 0.03), (0.10, 0.05, 0.025), (0.12, 0.085, 0.03)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frond(rng, length: float, pairs: int, dead: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One frond that leaves the origin along +X and arches over: points, triangles and a color for each point."""
    steps = pairs + 6
    lift, drop = (rng.uniform(0.15, 0.5), rng.uniform(0.5, 1.0)) if dead else (rng.uniform(1.05, 1.35), rng.uniform(1.0, 1.7))
    t = np.linspace(0, 1, steps)
    angle = lift - drop * t ** 1.3                                                # over the ground
    step = length / (steps - 1)
    x = np.concatenate(([0], np.cumsum(np.cos(angle[:-1]) * step)))
    z = np.concatenate(([0], np.cumsum(np.sin(angle[:-1]) * step)))
    spine = np.column_stack((x, np.cumsum(rng.normal(0, 0.012, steps)) * length * 0.35, z))
    tangent = _unit(np.gradient(spine, axis=0))
    across = _unit(np.cross(tangent, np.column_stack((-np.sin(angle), np.zeros(steps), np.cos(angle)))))
    above = np.cross(across, tangent)
    roll = (rng.normal(0, 0.25) + np.cumsum(rng.normal(0, 0.03, steps)))[:, None]
    across, above = np.cos(roll) * across + np.sin(roll) * above, np.cos(roll) * above - np.sin(roll) * across

    w = 0.0028 * (1.1 - 0.8 * t)[:, None] * (length / 0.9)
    verts = [np.stack((spine + w * across, spine + w * above, spine - w * across), 1).reshape(-1, 3)]
    i = 3 * np.arange(steps - 1)[:, None, None]
    side = np.array([(a, b, 3 + b) for a, b in ((0, 1), (1, 2), (2, 0))] + [(a, 3 + b, 3 + a) for a, b in ((0, 1), (1, 2), (2, 0))])
    faces = [(i + side[None]).reshape(-1, 3)]
    colors = [np.tile(DEAD_STEM if dead else STEM, (3 * steps, 1))]
    base = 3 * steps

    k = np.arange(5, steps - 1)                                                  # the foot of the stem is bare
    u = (k - 5) / (steps - 7)
    size = length * 0.105 * np.clip(0.72 + 1.2 * u, 0, 1) * np.clip((1.02 - u) / 0.55, 0.05, 1) ** 0.75
    tone = np.array(GONE) * rng.uniform(0.6, 1.2) if dead else np.array(LIVING) * rng.uniform(0.7, 1.25)
    shape = np.array([(0, 1, 6), (1, 2, 6), (2, 3, 6), (3, 4, 6), (4, 5, 6), (5, 0, 6)])
    for s in (1, -1):
        n = len(k)
        leaf = size * rng.uniform(0.86, 1.1, n) * (rng.uniform(0.35, 1.0, n) if dead else 1.0)
        lost = rng.random(n) < (0.3 if dead else 0.015)
        fwd = (0.24 + 0.35 * u + rng.normal(0, 0.07, n))[:, None]
        sag = ((0.7 if dead else 0.15) + rng.normal(0, 0.14, n))[:, None]
        up = above[k]
        d = _unit(s * across[k] * np.cos(fwd) + tangent[k] * np.sin(fwd) - 0.5 * sag * up)
        broad = _unit(np.cross(up, d)) * s
        leaf = leaf[:, None]
        wide = np.maximum(0.011 * length / 0.9, 0.11 * leaf)
        foot, mid, tip = spine[k], spine[k] + 0.45 * leaf * d, spine[k] + leaf * (d - 0.10 * UP)
        fold = wide * up
        ear, heel = foot + 0.16 * leaf * d + 0.95 * wide * broad + 0.25 * fold, foot + 0.12 * leaf * d - 0.6 * wide * broad + 0.25 * fold
        left, right = mid + 0.72 * wide * broad + 0.28 * fold, mid - 0.72 * wide * broad + 0.28 * fold
        block = np.stack((foot, ear, left, tip, right, heel, mid), 1)[~lost]
        m = len(block)
        verts.append(block.reshape(-1, 3))
        faces.append((base + 7 * np.arange(m)[:, None, None] + shape[None]).reshape(-1, 3))
        shade = tone * rng.uniform(0.82, 1.18, (m, 1))
        burnt = rng.random(m) < 0.03 + 0.10 * (u[~lost] > 0.85)
        colors.append(np.repeat(shade if dead else np.where(burnt[:, None], BURNT, shade), 7, axis=0))
        base += 7 * m
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(colors)


def fern(rng, size: float = 1.0) -> dict:
    """A whole fern with its foot at the origin, about 1.6 times ``size`` meters across: ``verts``, ``tris``, ``color`` for each point and
    ``kind`` for each triangle, GREEN or DEAD."""
    green = int(rng.integers(13, 26))
    turn, at, out = rng.uniform(0, 2 * math.pi), 0, {"verts": [], "tris": [], "color": [], "kind": []}
    for i in range(green + int(rng.integers(4, 10))):
        dead = i >= green
        turn += 2.39996 + rng.normal(0, 0.25)
        length = rng.uniform(0.55, 1.0) * (0.85 if dead else 1.0) * (0.65 if 0.8 * green < i < green else 1.0)
        v, f, c = frond(rng, length, int(34 * length ** 0.5 + 6), dead)
        a, b = math.cos(turn), math.sin(turn)
        out["verts"].append(size * np.column_stack((v[:, 0] * a - v[:, 1] * b + 0.03 * a, v[:, 0] * b + v[:, 1] * a + 0.03 * b, v[:, 2] + 0.03)))
        out["tris"].append(f + at)
        out["color"].append(c)
        out["kind"].append(np.full(len(f), DEAD if dead else GREEN))
        at += len(v)
    return {k: np.concatenate(v) for k, v in out.items()}
