"""Wind in grass: how a gust travels over a field and how each plant answers it. Plain numpy.

Three things happen when a gust crosses a meadow, and each has its part here.

*The push travels.* A gust is a front of faster air, a few meters long, that moves over the canopy at
its own speed. :func:`gust_push` gives the push at one place as a function of the time since the
front passed there.

*Plants swing.* A stem is a spring with a weight on top. It answers late, leans past the place where
it would rest, comes back a little past upright and settles, each kind of plant at its own rate, near
1 to 2 swings a second. :func:`response_table` solves that motion once for a few rates (a damped
oscillator pushed by the gust, as in de Langre, "Effects of wind on plants", Annual Review of Fluid
Mechanics 40, 2008, and Py, de Langre and Moulia, "A frequency lock-in mechanism in the interaction
between wind and crop canopies", Journal of Fluid Mechanics 568, 2006), and the node tree looks the
result up for every plant.

*Stems bend, they do not tilt.* :func:`bend_axes` turns each short piece of a stem or blade toward
the wind, a little more than the piece below it, and carries everything above along. Lengths are
kept exactly. The turning force on a piece falls as it lines up with the wind, so grass streamlines
and never folds under, the reconfiguration described by Alben, Shelley and Zhang, "Drag reduction
through self-similar bending of a flexible body", Nature 420, 2002.

``bend`` is the one number that says how far a plant is bent: 0 is its shape in still air, 1 turns
the tip of an upright, average stem by about 60 degrees, and small negative values lean into the wind.
"""

from __future__ import annotations

import numpy as np

# Points along every stem or blade at which its bent shape is worked out.
AXIS_POINTS = 9
# Angle in radians by which the tip of a stem would turn at bend 1 if the wind stayed square to it.
TIP_TURN = 1.45
# Bend that shifts the tips sideways by one unit per unit of height, for small bends.
LEAN_TO_BEND = 1.6
# Seconds between samples of the response table, and rates sampled around the rate of each kind of plant.
TABLE_STEP = 0.02
TABLE_RATES = np.linspace(0.84, 1.19, 8)


# ------------------------------------------------------------------------------------- bending
def _turn(axis: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) from rotation vectors (n, 3), after Rodrigues."""
    angle = np.linalg.norm(axis, axis=1)
    x, y, z = (axis / np.maximum(angle, 1e-12)[:, None]).T
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
    return np.eye(3) + np.sin(angle)[:, None, None] * k + (1.0 - np.cos(angle))[:, None, None] * (k @ k)


def bend_axes(points: np.ndarray, flex: np.ndarray, power: np.ndarray, bend: float) -> tuple[np.ndarray, np.ndarray]:
    """Bend stems (n, k, 3) toward +X. Returns their points and the turn (n, k, 3, 3) at each point.

    The angle grows along the stem as ``s ** power``: above 1 the root is stiff and the tip soft.
    ``flex`` scales the bend of each stem.
    """
    n, k = points.shape[:2]
    pieces = np.diff(points, axis=1)
    heading = pieces / np.maximum(np.linalg.norm(pieces, axis=2, keepdims=True), 1e-12)
    middle = (np.arange(k - 1) + 0.5) / (k - 1)
    angle = TIP_TURN * bend * flex[:, None] * middle[None] ** power[:, None]
    gain = np.diff(angle, axis=1, prepend=0.0)
    turn = np.tile(np.eye(3), (n, 1, 1))
    bent, turns = [points[:, 0]], []
    for j in range(k - 1):
        now = np.einsum("nij,nj->ni", turn, heading[:, j])
        # now x (1, 0, 0): the pull toward the wind, strongest where the stem stands square to it
        pull = np.stack([np.zeros(n), now[:, 2], -now[:, 1]], axis=1)
        turn = _turn(pull * gain[:, j:j + 1]) @ turn
        turns.append(turn)
        bent.append(bent[-1] + np.einsum("nij,nj->ni", turn, pieces[:, j]))
    # Turns belong to the middle of each piece; points between two pieces take the mean of both.
    turns = np.stack([turns[0], *(0.5 * (a + b) for a, b in zip(turns, turns[1:])), turns[-1]], axis=1)
    return np.stack(bent, axis=1), turns


def bend_model(model: dict, bend: float) -> np.ndarray:
    """Vertex positions of a plant bent toward +X. ``model`` holds the arrays of a MeshData."""
    verts, owner = model["verts"], model["axis"]
    if bend == 0.0 or not len(model["axis_points"]):
        return verts.copy()
    points, parent, at = model["axis_points"], model["axis_parent"], model["axis_at"]
    bent, turns = bend_axes(points, model["axis_flex"], model["axis_power"], bend)
    last = points.shape[1] - 1

    def carry(where, index, place):
        """Move positions rigidly with the cross-section at ``place`` of stems ``index``."""
        t = np.clip(place, 0.0, 1.0) * last
        j = np.minimum(t.astype(int), last - 1)
        f = (t - j)[:, None]
        rest = points[index, j] * (1 - f) + points[index, j + 1] * f
        moved = bent[index, j] * (1 - f) + bent[index, j + 1] * f
        off = where - rest
        return (moved + np.einsum("nij,nj->ni", turns[index, j], off) * (1 - f)
                + np.einsum("nij,nj->ni", turns[index, j + 1], off) * f)

    out = verts.copy()
    moving = np.flatnonzero(owner >= 0)
    index, place = owner[moving], model["along"][moving]
    while len(moving):
        out[moving] = carry(out[moving], index, place)
        # A leaf also rides on the stem that carries it, and a side branch on the main stem.
        up = parent[index]
        riding = up >= 0
        moving, index, place = moving[riding], up[riding], at[index[riding]]
    out[:, 2] = np.maximum(out[:, 2], np.minimum(verts[:, 2], 0.002))
    return out


def drift_between(poses: list[np.ndarray], step: float) -> np.ndarray:
    """How a plant moves as it bends on from each of its ``poses``, as an affine map (poses, 4, 3) per unit of bend.

    Rows are the change of the x, y and z axes and of the origin. A plant shown in its nearest pose and carried a
    little way along this map lands within a millimeter or two of its true shape, so it can pass from one pose to
    the next without a visible jump. The upper part counts most, because the foot is hidden by its neighbors.
    """
    maps = []
    for j, here in enumerate(poses):
        a, b = max(j - 1, 0), min(j + 1, len(poses) - 1)
        motion = (poses[b] - poses[a]) / (max(b - a, 1) * step)
        weight = np.sqrt(0.02 + np.clip(here[:, 2:] / max(here[:, 2].max(), 1e-6), 0.0, 1.0) ** 2)
        known = np.concatenate([here, np.ones((len(here), 1))], axis=1) * weight
        size = np.array([1.0, 1.0, 1.0, max(here[:, 2].max(), 1e-3)])
        known = known * size
        grip = 1e-4 * np.trace(known.T @ known) / 4.0 * np.eye(4)
        maps.append(np.linalg.solve(known.T @ known + grip, known.T @ (motion * weight)) * size[:, None])
    return np.array(maps)


# --------------------------------------------------------------------------------------- gusts
def gust_push(since: np.ndarray, duration: float, count: int = 1, seed: int = 0) -> np.ndarray:
    """Push of a train of gusts, 0 to 1, against the seconds ``since`` the first front passed.

    Each gust rises within a third of its ``duration`` and dies away more slowly. Later gusts follow
    unevenly and with uneven strength.
    """
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 4703])
    total, start = np.zeros_like(np.asarray(since, float)), 0.0
    for k in range(max(1, int(count))):
        strength = 1.0 if k == 0 else rng.uniform(0.55, 1.0)
        x = (since - start) / duration
        rise = np.clip((x + 0.15) / 0.45, 0.0, 1.0)
        fall = np.clip((x - 0.25) / 0.95, 0.0, 1.0)
        total = np.maximum(total, strength * rise * rise * (3 - 2 * rise) * (1 - fall * fall * (3 - 2 * fall)))
        start += duration * rng.uniform(1.4, 2.4)
    return total


def swing(push: np.ndarray, step: float, rate: float, damping: float) -> np.ndarray:
    """Motion of a plant that swings ``rate`` times a second under ``push`` (samples ``step`` seconds apart)."""
    w = 2.0 * np.pi * rate
    fine = 8
    h = step / fine
    out = np.empty(len(push))
    y = v = 0.0
    for i, target in enumerate(push):
        for _ in range(fine):
            v += h * (w * w * (target - y) - 2.0 * damping * w * v)
            y += h * v
        out[i] = y
    return out


def damping(sway: float) -> float:
    """Share of critical damping for a ``wind_sway`` value: 1 settles at once, 0.1 swings many times."""
    return float(1.0 - 0.9 * np.clip(sway, 0.0, 1.0) ** 0.6)


def response_table(rates, duration: float, count: int, sway: float, seed: int = 0) -> tuple[np.ndarray, float]:
    """Answers of plants with the given ``rates`` to the gust train, and the time of the first sample.

    Returns an array (len(rates) * len(TABLE_RATES), samples). Plants of one kind differ a little in
    rate, so each rate fills several rows and a field falls out of step after the front has passed.
    """
    start = -0.5 * duration
    stop = duration * (1.2 + 2.4 * (count - 1)) + 5.0
    since = np.arange(start, stop, TABLE_STEP)
    push = gust_push(since, duration, count, seed)
    zeta = damping(sway)
    return np.array([swing(push, TABLE_STEP, r * f, zeta) for r in rates for f in TABLE_RATES]), start


def swing_rate(height: float, looseness: float = 1.0) -> float:
    """Swings a second of a stem ``height`` meters tall: tall stems are slow, short leaves quick."""
    return float(np.clip(0.95 / np.sqrt(max(height, 0.01)) * looseness, 0.4, 4.0))
