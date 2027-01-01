"""Shoes: a plain low sneaker and a closed flat leather shoe, made to the foot of whoever wears them. No solver, NumPy only up to ``wear``.

    foot = shoes.Foot(rest, posed, segment, J, "left")     # one foot: its measures, and how the pose turns it and bends its toes
    parts = shoes.make(foot, ShoeParams(model="leather"))  # {"upper": Part, "tongue": ..., "sole": ..., "laces": ...}, in the pose
    shoes.height(params)                                   # how much higher the body stands on them, meters
    shoes.wear(body, data, params)                         # in Blender: both shoes as children of the body, the feet inside left out

A shoe is drafted in the frame of its foot: ``w`` outward (from the big toe to the little one), ``a`` forward from the heel, ``z`` up from the
insole. The last is an outline seen from above, set by the foot's length and the widths of ball and heel. The upper is one surface between
two closed lines, the feather line, where it meets the sole, and the edge of the opening, which runs around the ankle and down both rows of
eyelets; between them each point of the outline has its own curve. Where the foot needs more room the surface gives way, smoothly. Last of
all, the finished shoe is bent at the ball, along an arc and not in a corner, and put where the foot is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..paramset import P, ParamSet
from .surface import Nearest, step, unit, vertex_normals

MM = 0.001
F = np.float32


@dataclass
class ShoeParams(ParamSet):
    model: str = P("sneaker", doc="sneaker: low, plain, with a cup sole of rubber. leather: a closed flat shoe with four eyelets, a thin sole and a low heel.",
                   group="cut", choices=["sneaker", "leather"])
    color: tuple = P(None, doc="Color of the upper, linear RGB. None is off-white for the sneaker and dark brown for the leather shoe.", group="color")
    sole_color: tuple = P(None, doc="Color of the sole, linear RGB. None is white rubber or nearly black leather.", group="color")
    sole_height: float = P(None, 8.0, 60.0, "How much higher the foot stands than barefoot, in millimeters. None is 20 for the sneaker and 16 for the leather shoe.", "cut")
    fabric: str = P(None, doc="canvas or leather for the upper. None is canvas for the sneaker and leather for the leather shoe.", group="surface", choices=["canvas", "leather"])
    wear: float = P(0.35, 0.0, 1.0, "How long the shoes have been worn: creases over the ball of the foot, a sole that has rounded.", "surface")


#: What makes the two models: lengths in meters, shares of the shoe's length (s) or of the width of its ball (w)
MODELS = {
    "sneaker": dict(height=20.0, toe=0.013, back=0.005, room=0.007, spring=0.013, box=0.044, lean=0.24, gap=0.125, front=0.665, top=0.395, collar=(0.071, 0.049),
                    thick=0.0028, pad=0.0075, out=0.0032, lip=0.0055, rows=6, point=0.0, color=(0.70, 0.68, 0.63), sole=(0.74, 0.73, 0.69), lace=(0.74, 0.73, 0.70)),
    "leather": dict(height=16.0, toe=0.0145, back=0.004, room=0.004, spring=0.011, box=0.051, lean=0.17, gap=0.060, front=0.610, top=0.400, collar=(0.065, 0.045),
                    thick=0.0022, pad=0.0045, out=0.0045, lip=0.0, rows=4, point=0.45, color=(0.045, 0.022, 0.012), sole=(0.012, 0.009, 0.007), lace=(0.020, 0.011, 0.007)),
}
#: The outline of a last seen from below, clockwise from the back of the heel by the outer side: (s, w)
OUTLINE = ((0.0, 0.0), (0.018, 0.17), (0.055, 0.275), (0.12, 0.335), (0.22, 0.350), (0.34, 0.362), (0.48, 0.415), (0.62, 0.485), (0.72, 0.490), (0.82, 0.425), (0.905, 0.300),
           (0.967, 0.140), (0.992, -0.045), (0.978, -0.215), (0.925, -0.350), (0.84, -0.440), (0.735, -0.495), (0.63, -0.475), (0.50, -0.385), (0.37, -0.325), (0.24, -0.320), (0.12, -0.320),
           (0.055, -0.265), (0.018, -0.165))
#: Thickness of the tongue in meters, by how many rows of eyelets the shoe has
FAT = {6: 0.0042, 4: 0.0022}
#: Points around the shoe, and from the sole up to the opening
AROUND, UP = 256, 44


def chosen(given) -> ShoeParams | None:
    """The shoes asked for: a model's name, a dict of parameters, ``ShoeParams``, True for sneakers, or None."""
    if not given:
        return None
    if isinstance(given, ShoeParams):
        given = given.to_dict()
    return ShoeParams.from_dict({} if given is True else {"model": given} if isinstance(given, str) else given)


def height(params: ShoeParams) -> float:
    """How much higher the foot stands than barefoot, in meters."""
    return MM * (params.sole_height if params.sole_height is not None else MODELS[params.model]["height"])



# ---------------------------------------------------------------- curves
def _spline(x, y, at, period=None):
    """A cubic spline through (x, y), y of any shape (n, ...), natural or closed with ``period``."""
    x, y, at = np.asarray(x, float), np.asarray(y, float), np.asarray(at, float)
    if period:
        k = 3
        x = np.concatenate([x[-k:] - period, x, x[:k] + period])
        y = np.concatenate([y[-k:], y, y[:k]])
        at = np.mod(at, period)
    n, h = len(x), np.diff(x)
    A, b = np.eye(n), np.zeros_like(y)
    slope = np.diff(y, axis=0) / h.reshape((-1,) + (1,) * (y.ndim - 1))
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        b[i] = 6 * (slope[i] - slope[i - 1])
    m = np.linalg.solve(A, b.reshape(n, -1)).reshape(y.shape)
    i = np.clip(np.searchsorted(x, at) - 1, 0, n - 2)
    ex = lambda q: q.reshape(q.shape + (1,) * (y.ndim - 1))
    d, e, w = at - x[i], x[i + 1] - at, h[i]
    return (m[i] * ex(e ** 3 / (6 * w)) + m[i + 1] * ex(d ** 3 / (6 * w)) + (y[i] / ex(w) - m[i] * ex(w) / 6) * ex(e) + (y[i + 1] / ex(w) - m[i + 1] * ex(w) / 6) * ex(d))


def _evenly(points, n, closed=True):
    """The same line with ``n`` points at even distances, and the share of its length where each old point lay."""
    p = np.vstack([points, points[:1]]) if closed else np.asarray(points)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = np.linspace(0, far[-1], n, endpoint=not closed)
    return np.stack([np.interp(at, far, p[:, k]) for k in range(p.shape[1])], axis=1), far[:len(points)] / far[-1]


def _blur(values, sigma, axis, closed):
    """Gaussian smoothing of a grid along one axis, ``sigma`` in cells."""
    r = max(int(3 * sigma), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    v = np.moveaxis(values, axis, 0)
    pad = np.concatenate([v[-r:], v, v[:r]]) if closed else np.concatenate([np.repeat(v[:1], r, 0), v, np.repeat(v[-1:], r, 0)])
    return np.moveaxis(sum(q * pad[i:i + len(v)] for i, q in enumerate(k)), 0, axis)


# ---------------------------------------------------------------- the foot
def _turn_of(a, b):
    """The rotation that takes points ``a`` best to ``b``, about their middles (Kabsch)."""
    A, B = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(A.T @ B)
    return vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T


class Foot:
    """One foot: ``points`` in its own frame, level and unposed, its measures, and how to go from there into the pose.

    ``rest`` and ``posed`` are vertices of the whole body, ``segment`` the joint each one follows most, ``J`` joint numbers by name."""

    def __init__(self, rest, posed, joints, segment, J, side):
        rest, posed, joints = (np.asarray(x, float) for x in (rest, posed, joints))
        self.side = side
        heel, toe = J[f"{side}_foot"], J[f"{side}_toe_base"]
        self.rows = np.flatnonzero(np.isin(segment, [heel, toe, J[f"{side}_knee"]]) & (rest[:, 2] < joints[heel, 2] + 0.075))
        sole = np.isin(segment, [heel, toe])
        p = rest[sole] - joints[heel]
        tilt = 0.0                                                      # the model's bodies stand on heels or toes, see hand_pose._soles
        turn = lambda t: np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        for _ in range(3):
            q = p @ turn(tilt).T
            low = [q[k][q[k, 2].argmin()] for k in (q[:, 1] > np.quantile(q[:, 1], 0.85), q[:, 1] < np.quantile(q[:, 1], 0.15))]
            tilt -= np.arctan2(low[0][2] - low[1][2], low[0][1] - low[1][1])
        level = turn(tilt)
        q = p @ level.T
        floor = q[:, 2].min()
        near = q[q[:, 2] < floor + 0.045]
        back = near[near[:, 1] > near[:, 1].max() - 0.030].mean(0)
        ball = near[np.abs(near[:, 1] - (joints[toe] - joints[heel])[1]) < 0.012]
        ball = 0.5 * (ball.min(0) + ball.max(0))
        ahead = unit((ball - back) * [1, 1, 0])
        out = np.array([-ahead[1], ahead[0], 0.0]) * (1 if side == "left" else -1)
        self.axes = np.stack([out, ahead, [0, 0, 1.0]])                 # rows: outward, forward, up; a mirrored frame for one of the two
        zero = np.array([back @ out, (near @ ahead).min(), 0.0])
        self.origin = zero @ self.axes + [0, 0, floor]
        self.points = ((rest[self.rows] - joints[heel]) @ level.T - self.origin) @ self.axes.T
        flat = self.points[(self.points[:, 2] < 0.045)]
        self.length = float(flat[:, 1].max())
        s = flat[:, 1] / self.length
        wide = lambda lo, hi: float(np.ptp(flat[(s > lo) & (s < hi), 0]))
        self.ball, self.heel = wide(0.66, 0.80), wide(0.08, 0.25)
        self.ankle = float(-self.origin[2])
        joint = ((joints[toe] - joints[heel]) @ level.T - self.origin) @ self.axes.T
        self.bend_at, self.bend_up = float(joint[1]), float(joint[2])
        # into the pose: the hind foot is stiff, the toes turn about the ball
        hind = np.flatnonzero((segment == heel) & (rest[:, 2] < joints[heel, 2] - 0.015))
        fore = np.flatnonzero((segment == toe) & (rest[:, 1] < joints[toe, 1] - 0.015))
        R, T = _turn_of(rest[hind], posed[hind]), _turn_of(rest[fore], posed[fore])
        self.turn = R @ level.T @ self.axes.T
        self.move = posed[hind].mean(0) + R @ (joints[heel] - rest[hind].mean(0)) + R @ level.T @ self.origin
        toes = self.axes @ level @ R.T @ T @ level.T @ self.axes.T
        self.bend = float(np.arctan2(toes[2, 1], toes[1, 1]))           # radians, toes up

    def bent(self, p, over=0.050):
        """Points of the straight shoe with the toes turned up: along an arc through the ball, whose line runs back toward the little toe."""
        p = np.array(p, float)
        if abs(self.bend) < 1e-3:
            return p
        over = max(over, 0.095 * abs(self.bend))                        # never so tight that the upper folds into itself
        slant = 0.22 * p[..., 0]
        a = p[..., 1] + slant - self.bend_at
        t = np.linspace(-0.40, 0.30, 1401)

        angle = self.bend * step(t, -0.5 * over, 0.5 * over)
        dt = t[1] - t[0]
        along = np.cumsum(np.cos(angle)) * dt
        up = np.cumsum(np.sin(angle)) * dt
        zero = np.interp(-0.5 * over, t, along) + 0.5 * over
        here = np.interp(a, t, angle)
        z = p[..., 2]
        p[..., 1] = self.bend_at - slant + np.interp(a, t, along) - zero - z * np.sin(here)
        p[..., 2] = np.interp(a, t, up) + z * np.cos(here)
        return p

    def place(self, p):
        """From the frame of the shoe to where the foot is."""
        return self.bent(p) @ self.turn.T + self.move


# ---------------------------------------------------------------- the last
@dataclass
class Part:
    """A piece of the shoe: vertices, quads, and numbers of every vertex for the material."""
    v: np.ndarray
    quads: np.ndarray
    marks: dict = field(default_factory=dict)
    smooth: bool = True


class Last:
    """The lines and the surface a shoe is built on, for one foot and one model."""

    def __init__(self, foot: Foot, params: ShoeParams):
        self.foot, self.m = foot, MODELS[params.model]
        m = self.m
        self.length = foot.length + m["toe"] + m["back"]
        self.wide = foot.ball + 0.004
        self.start = -m["back"]
        o = np.array(OUTLINE)
        s, w = o[:, 0].copy(), o[:, 1].copy()
        # a slimmer toe comes to a rounder point
        far = step(s, 0.72, 1.0)
        w = w * (1 - 0.16 * m["point"] * far * (s < 0.99))
        # the heel of this very foot
        k = (foot.heel + 0.005) / (0.67 * self.wide)
        w = w * (1 + (np.clip(k, 0.85, 1.2) - 1) * step(s, 0.50, 0.20))
        turn = np.arange(len(s)) / len(s)
        fine = _spline(turn, np.c_[w * self.wide, s * self.length + self.start], np.arange(1024) / 1024, period=1.0)
        flat, _ = _evenly(fine, 1024)
        flat = self._around_foot(flat)
        self.outline, _ = _evenly(flat, AROUND)
        self.outline = np.roll(self.outline, -int(np.argmin(self.outline[:, 1] + 0.3 * abs(self.outline[:, 0]))), axis=0)
        self.s = (self.outline[:, 1] - self.start) / self.length
        self.tip = int(np.argmax(self.outline[:, 1]))
        self.side = np.where(np.arange(AROUND) <= self.tip, 1.0, -1.0)  # 1 on the outer side
        self.out = self._outward(self.outline)

    def _around_foot(self, line):
        """The outline, wider where the foot itself needs it."""
        p = self.foot.points
        low = p[(p[:, 2] < 0.040)]
        for side in (1, -1):
            for _ in range(2):
                mine = np.flatnonzero(np.sign(line[:, 0]) == side)
                need = np.zeros(len(line))
                for i in mine:
                    near = abs(low[:, 1] - line[i, 1]) < 0.006
                    if near.any():
                        need[i] = max(0.0, (side * low[near, 0]).max() + 0.0015 - side * line[i, 0])
                need = _blur(np.max([np.roll(need, k) for k in range(-12, 13, 4)], axis=0), 14, 0, True)
                line = line + np.c_[side * need, np.zeros(len(line))]
        return line

    @staticmethod
    def _outward(line):
        along = unit(np.roll(line, -1, 0) - np.roll(line, 1, 0))
        n = np.c_[along[:, 1], -along[:, 0]]
        return n * np.sign(np.sum(n * (line - line.mean(0))))

    def spring(self, a):
        """How high the sole curves up toward the toe, and a little at the back of the heel."""
        s = (np.asarray(a) - self.start) / self.length
        return self.m["spring"] * np.clip((s - 0.76) / 0.24, 0, None) ** 1.7 + 0.002 * np.clip((0.07 - s) / 0.07, 0, None) ** 2

    def bevel(self, a):
        """How much higher the very back of the heel ends, where a step lands."""
        return 0.0065 * np.clip((0.11 - (np.asarray(a) - self.start) / self.length) / 0.11, 0, 1) ** 1.6

    def instep(self, w, a, near=0.013):
        """Height of the top of the foot over points of the insole: the highest of the skin around them, as a smooth surface. The shin does not count."""
        p = self.foot.points
        most = np.interp(p[:, 1] / self.foot.length, (0.30, 0.42, 0.55), (1.02, 1.10, 1.10)) * self.foot.ankle
        p = p[(p[:, 2] < most) & (p[:, 1] > 0.24 * self.foot.length)]
        shape = np.shape(a)
        w, a = np.ravel(w), np.ravel(a)
        d2 = (p[None, :, 0] - w[:, None]) ** 2 + (p[None, :, 1] - a[:, None]) ** 2
        k = np.exp(-0.5 * d2 / (0.5 * near) ** 2)
        top = np.where(d2 < near ** 2, p[None, :, 2], -1).max(axis=1)
        lift = np.exp(np.clip((p[None, :, 2] - top[:, None]) / 0.004, -40, 0)) * k
        return ((lift * p[None, :, 2]).sum(1) / np.maximum(lift.sum(1), 1e-30)).reshape(shape)


def _quads(around, up, closed=True, flip=False):
    i, j = np.meshgrid(np.arange(around if closed else around - 1), np.arange(up - 1), indexing="ij")
    n = (i + 1) % around
    q = np.stack([i * up + j, n * up + j, n * up + j + 1, i * up + j + 1], axis=-1).reshape(-1, 4)
    return q[:, ::-1] if flip else q


def _opening(last: Last):
    """The edge of the opening for every point of the outline: around the ankle, down one row of eyelets, and back up the other."""
    m, foot, s, side = last.m, last.foot, last.s, last.side
    # how far along the shoe the opening lies, for a point of the outline at s
    along = _spline((0, 0.05, 0.12, 0.22, 0.36, 0.46, 0.62, 0.80, 0.92, 1.0),
                    (0.030, 0.050, 0.115, 0.215, 0.325, m["top"], m["top"] + 0.42 * (m["front"] - m["top"]), m["front"] - 0.045, m["front"] - 0.008, m["front"]), np.clip(s, 0, 1))
    across = _spline((0, 0.05, 0.12, 0.22, 0.36, 0.46, 0.62, 0.80, 0.92, 1.0),
                     (0.0, 0.150, 0.262, 0.295, 0.235, m["gap"] + 0.035, m["gap"] + 0.008, 0.80 * m["gap"], 0.45 * m["gap"], 0.0), np.clip(s, 0, 1))
    a = last.start + along * last.length
    wide = 0.5 * (last.wide + foot.heel / 0.67)
    w = side * np.maximum(across, 0) * wide + 0.045 * wide * step(along, 0.40, 0.70) * -1
    collar = np.interp(along, (0.03, 0.08, 0.13, 0.20, 0.27), (m["collar"][0], m["collar"][0] - 0.004, 0.45 * m["collar"][0] + 0.55 * m["collar"][1], m["collar"][1], m["collar"][1] + 0.003)) * np.clip(foot.ankle / 0.077, 0.9, 1.12)
    collar = collar + 0.004 * (side < 0) * step(along, 0.05, 0.15)      # the inner ankle sits higher
    # around the ankle it keeps clear of this very leg
    p, free = foot.points, m["pad"] + 0.0012
    for i in np.flatnonzero(along < 0.42):
        near = p[(abs(p[:, 1] - a[i]) < 0.011) & (abs(p[:, 2] - collar[i]) < 0.010)]
        if len(near):
            most = (side[i] * near[:, 0]).max()
            w[i] = side[i] * max(side[i] * w[i], (most + free) * step(s[i], 0.0, 0.10))
    behind = p[(abs(p[:, 2] - collar[0]) < 0.010) & (abs(p[:, 0]) < 0.02)][:, 1].min()
    a = a + (min(behind - free, a.min()) - a.min()) * step(along, 0.16, 0.03)
    w, a = _blur(w, 6, 0, True), _blur(a, 2, 0, True)
    top = last.instep(w, a) + m["thick"] + FAT[last.m["rows"]] + 0.0012
    z = collar + (top - collar) * step(along, 0.27, m["top"])
    edge = np.c_[w, a, z]
    # both rows of eyelets run down evenly, and at much the same height
    other = np.array([np.argmin(abs(along - x) + 9.0 * (side == k)) for x, k in zip(along, side)])
    even = step(along, 0.30, m["top"])[:, None]
    edge[:, 2:] += even * 0.35 * (edge[other, 2:] - edge[:, 2:])
    return _blur(edge, 4, 0, True), along


def _upper(last: Last, params: ShoeParams):
    """The outer face of the upper, (AROUND, UP, 3), from the feather line to the opening."""
    m, s = last.m, last.s
    edge, along = _opening(last)
    foot = np.c_[last.outline, last.spring(last.outline[:, 1])]
    out = np.c_[last.out, np.zeros(AROUND)]
    way = edge - foot
    far = np.linalg.norm(way, axis=1)[:, None]
    up = np.array([0, 0, 1.0])
    toe = step(s, 0.66, 0.95)[:, None]
    heel = step(s, 0.16, 0.03)[:, None]
    # leaving the sole: up, and a little outward where the ball and the toes are
    leave = unit(up + out * (m["lean"] * (0.35 + 0.65 * step(s, 0.30, 0.65)) * (1 - 0.25 * toe[:, 0]))[:, None] + out * 0.10 * heel)
    # arriving at the opening: over the instep along its slope, at the ankle straight up
    over_by = np.clip(np.abs(last.outline[:, 0]) - np.abs(edge[:, 0]), 0, None)
    slope = unit(np.c_[-last.side * 2.6 * over_by, np.zeros(AROUND), np.maximum(way[:, 2], 0.01)])
    back = unit(np.array([0, -1.0, 0.28]))[None]
    over = unit(slope * (1 - toe) + back * toe)
    upright = unit(up - 0.16 * out)
    k = step(along, 0.24, 0.42)[:, None]
    arrive = unit(upright * (1 - k) + over * k)
    first = (m["box"] / 0.047) * np.interp(last.length, (0.21, 0.27), (0.84, 1.0)) * (0.041 * toe + np.minimum(0.40 * far, 0.036) * (1 - toe))
    last_ = 0.44 * far * (1 - toe) + 0.46 * far * toe
    last_ = last_ * k + 0.35 * far * (1 - k)
    c0, c1 = foot + leave * first, edge - arrive * last_
    t = np.linspace(0, 1, UP)[None, :, None]
    p = lambda x: x[:, None]
    v = (1 - t) ** 3 * p(foot) + 3 * (1 - t) ** 2 * t * p(c0) + 3 * (1 - t) * t ** 2 * p(c1) + t ** 3 * p(edge)
    return _give_way(last, v, _quads(AROUND, UP), m["thick"] + 0.0012)


def _give_way(last, v, quads, room, rounds=4):
    """Moves a grid outward where the foot would come through, in one smooth swelling and not in dents."""
    skin = last.foot.points
    skin = skin[skin[:, 2] < np.interp(skin[:, 1] / last.foot.length, (0.0, 0.27, 0.36), (0.055, 0.048, 0.085))]
    tree = Nearest(skin)
    for _ in range(rounds):
        flat = v.reshape(-1, 3)
        n = vertex_normals(flat, quads)
        spine = np.c_[np.zeros(len(flat)), flat[:, 1], np.full(len(flat), 0.022)]
        if ((flat - spine) * n).sum(1).mean() < 0:
            n = -n
        far, at = tree(flat, 6, within=0.05)
        ok = np.isfinite(far) & (far < 0.05)
        at = np.where(ok, at, 0)
        through = ((skin[at] - flat[:, None]) * n[:, None]).sum(2)
        side = np.linalg.norm((skin[at] - flat[:, None]) - through[..., None] * n[:, None], axis=2)
        need = np.where(ok & (side < 0.008), through + room, 0).max(axis=1).clip(0, 0.008).reshape(v.shape[:2])
        if need.max() < 0.0004:
            break
        wide = np.max([np.roll(need, k, 0) for k in range(-6, 7, 2)], axis=0)
        wide = np.max([wide] + [np.concatenate([wide[:, k:], np.repeat(wide[:, -1:], k, 1)], 1) for k in (2, 4)]
                      + [np.concatenate([np.repeat(wide[:, :1], k, 1), wide[:, :-k]], 1) for k in (2, 4)], axis=0)
        push = _blur(_blur(wide, 5, 0, True), 3.5, 1, False)
        push = push * step(np.linspace(0, 1, v.shape[1]), 0.0, 0.10)[None]
        v = v + push[..., None] * n.reshape(v.shape)
    return v


# ---------------------------------------------------------------- the pieces
def _finer(v, axis, closed):
    """A grid with a new row between every two, on a cubic through its neighbors."""
    v = np.moveaxis(np.asarray(v, float), axis, 0)
    if closed:
        before, after, beyond = np.roll(v, 1, 0), np.roll(v, -1, 0), np.roll(v, -2, 0)
        new = (9 * (v + after) - before - beyond) / 16
        out = np.stack([v, new], axis=1).reshape((-1,) + v.shape[1:])
    else:
        w = np.concatenate([2 * v[:1] - v[1:2], v, 2 * v[-1:] - v[-2:-1]])
        new = (9 * (w[1:-2] + w[2:-1]) - w[:-3] - w[3:]) / 16
        out = np.concatenate([np.stack([v[:-1], new], axis=1).reshape((-1,) + v.shape[1:]), v[-1:]])
    return np.moveaxis(out, 0, axis)


def _panels(last, v, collar, params):
    """The pieces an upper is cut from, one lying over the other, and the groove of the seam beside each edge. Also a number for the material:
    how far each point is from the nearest edge, in meters, positive on the upper piece."""
    m, leather = last.m, params.model == "leather"
    n = vertex_normals(v.reshape(-1, 3), _quads(*v.shape[:2])).reshape(v.shape)
    half = v.shape[1] // 2
    if ((v[:, half] - v[:, half].mean(0)) * n[:, half]).sum() < 0:
        n = -n
    a = (v[..., 1] - last.start) / last.length
    far = np.concatenate([np.zeros((len(v), 1)), np.cumsum(np.linalg.norm(np.diff(v, axis=1), axis=2), axis=1)], axis=1)
    below = far[:, -1:] - far                                             # down from the opening
    share = _blur(below / far[:, -1:], 5, 0, True)
    # the quarters lie over the vamp: their front edge runs from before the opening down and back to the sole
    front = m["front"] + 0.030 - 0.150 * step(share, 0.0, 0.85) if not leather else m["front"] + 0.022 - 0.120 * share ** 0.8
    quarter = (front - a) * last.length * 0.93
    edges = [(quarter, 0.0010)]
    # around the eyelets a facing, at the heel a counter
    if not leather:
        wide = 0.0215
        edge = _finer(_finer(v[:, -1], 0, True), 0, True)
        apart, close = np.full(below.shape, 0.06), below < 0.05
        apart[close] = Nearest(edge)(v[close], 1)[0][:, 0]
        edges.append((wide * step(collar, 0.27, 0.42)[:, None] - apart, 0.0013))
        edges.append(((0.215 - 0.115 * step(far, 0.012, 0.050) - a) * last.length, 0.0013))
    else:
        across = v[..., 0] / last.wide
        edges.append(((a - 0.785 - 0.10 * across ** 2) * last.length, 0.0007))           # the toe cap
        edges.append(((0.050 + 0.05 * step(far, 0.030, 0.0) - a) * last.length, 0.0011))
    high, near, run = np.zeros(a.shape), np.full(a.shape, 0.05), np.zeros(a.shape)
    runs = [v[..., 1] + v[..., 2], v[..., 1] - v[..., 2] - abs(v[..., 0]), v[..., 1] - v[..., 2]] if not leather else [v[..., 1] + v[..., 2], v[..., 0], v[..., 1] - v[..., 2]]
    for (d, thick), course in zip(edges, runs):
        run = np.where(abs(d) < abs(near), course, run)
        high += thick * step(d, -0.0011, 0.0011) - 0.00030 * np.exp(-0.5 * ((d - 0.0028) / 0.0009) ** 2)

        near = np.where(abs(d) < abs(near), d, near)
    fade = step(far, 0.0, 0.003) * step(below, 0.0, 0.002)
    return v + (high * fade)[..., None] * n, near, run


def _lined(last, outer, collar):
    """The upper with its thickness: over the edge of the opening, which is padded around the ankle, and down inside a finger's width."""
    m = last.m
    n = vertex_normals(outer.reshape(-1, 3), _quads(*outer.shape[:2])).reshape(outer.shape)
    half = outer.shape[1] // 2
    if ((outer[:, half] - outer[:, half].mean(0)) * n[:, half]).sum() < 0:
        n = -n
    pad = m["thick"] + (m["pad"] - m["thick"]) * step(collar, 0.36, 0.24)[:, None]
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(outer, axis=1), axis=2).mean(0))]
    down = far[-1] - far                                              # from each row up to the edge
    # the roll at the top: the outer face leans in, half a circle over, and the lining goes down
    edge, normal = outer[:, -1], n[:, -1]
    up = unit(outer[:, -1] - outer[:, -6])
    r = 0.5 * pad
    roll = [edge - normal * (r - r * np.cos(t)) + up * r * np.sin(t) for t in np.linspace(0, np.pi, 9)[1:]]
    inner = []
    for d in (0.004, 0.009, 0.015, 0.022, 0.030):
        k = int(np.argmin(abs(down - d)))
        thin = m["thick"] + (pad - m["thick"]) * (1 - 0.7 * step(d, 0.008, 0.030))
        inner.append(outer[:, k] - n[:, k] * thin)
    return np.concatenate([outer, np.stack(roll + inner, axis=1)], axis=1), n


def _upper_part(last, params):
    outer = _upper(last, params)
    _, collar = _opening(last)
    m = last.m
    outer = _creases(last, outer, params.wear + 0.9 * max(last.foot.bend, 0.0))

    outer, collar = _finer(_finer(outer, 0, True), 1, False), _finer(collar, 0, True)
    outer, panel, run = _panels(last, outer, collar, params)
    v, n = _lined(last, outer, collar)
    around, up = outer.shape[:2]
    rows = v.shape[1]
    far = np.concatenate([np.zeros((around, 1)), np.cumsum(np.linalg.norm(np.diff(v, axis=1), axis=2), axis=1)], axis=1)
    edge = far[:, up - 1:up]
    marks = {"from_sole": far, "from_edge": edge - far, "along": (v[..., 1] - last.start) / last.length, "across": v[..., 0] / last.wide, **_threads(last, v, up),
             "lining": np.broadcast_to(np.arange(rows)[None] > up + 3, far.shape).astype(float), "collar": np.broadcast_to(collar[:, None], far.shape),
             **{name: np.concatenate([x, np.repeat(x[:, -1:], rows - up, 1)], axis=1) for name, x in (("panel", panel), ("run", run))}}
    return Part(v.reshape(-1, 3), _quads(around, rows), {k: np.asarray(x, float).reshape(-1) for k, x in marks.items()}), outer[::2, ::2], n[::2, ::2]


def _threads(last, v, up):
    """Where the threads of a canvas run, across the shoe and along it, in meters."""
    # over the toes the cloth lies flat and is pulled down at the rim: straight threads seen from above, and longer by what the rim falls
    crown = v[:, :up, 2].max()
    fall = np.maximum(0, crown - v[..., 2])
    out = unit(np.c_[_finer(last.out, 0, True), np.zeros(len(v))])
    warp = v[..., 0] + 0.8 * fall * out[:, None, 0]
    weft = v[..., 1] + 0.8 * fall * out[:, None, 1]
    return {"warp": warp, "weft": weft}


def _creases(last, v, wear):
    """Soft folds over the ball, where a worn shoe bends: from the inner to the outer side, a little uneven, none at the sole."""
    if wear <= 0:
        return v
    n = vertex_normals(v.reshape(-1, 3), _quads(AROUND, UP)).reshape(v.shape)
    if (n[last.tip, UP // 3] @ [0, 1, 0.3]) < 0:
        n = -n
    s = (v[..., 1] - last.start) / last.length
    w = v[..., 0] / last.wide
    depth = np.zeros(s.shape)
    for at, deep, bow, wide in ((0.690, 0.8, 0.10, 0.0085), (0.728, 1.0, 0.05, 0.0075), (0.763, 0.7, 0.12, 0.0080), (0.655, 0.45, 0.02, 0.0085)):
        x = (s - at + 0.12 * (w + 0.05) + bow * w ** 2 - 0.006 * np.sin(9 * w + 40 * at)) * last.length / wide
        depth += deep * (np.exp(-0.5 * x ** 2) - 0.55 * np.exp(-0.5 * ((abs(x) - 1.9) / 0.9) ** 2))
    height = step(v[..., 2], 0.010, 0.026)
    return v - (2.4 * MM * wear * depth * height)[..., None] * n


def _sole(last, params, lifted):
    """One solid: from inside the feather line up over the lip, down the wall, around the lower edge, and across the bottom."""
    m, leather = last.m, params.model == "leather"
    out, line = np.c_[last.out, np.zeros(AROUND)], last.outline
    s = last.s
    spring = last.spring(line[:, 1])
    floor = -lifted + (0.65 * last.spring(line[:, 1]) if leather else 1.10 * last.spring(line[:, 1])) + (0.0 if leather else 1.0) * last.bevel(line[:, 1])
    rings = []
    ring = lambda off, z: rings.append(np.c_[line + last.out * np.reshape(off, (-1, 1)) * np.ones((AROUND, 1)), np.broadcast_to(z, AROUND)])
    if leather:                                                           # a welt that stands out, a sole beneath it, and a heel block
        e, thick = m["out"] * (1 - 0.35 * step(s, 0.35, 0.10)), 0.0085
        low = spring - thick
        heel = step(s, 0.300, 0.292)
        base = np.where(heel > 0.5, floor, np.maximum(low, floor))
        for off, z in ((-0.004, spring + 0.0008), (e - 0.0010, spring + 0.0008), (e - 0.0003, spring + 0.0004), (e, spring - 0.0004), (e, low + 0.0012), (e - 0.0004, low + 0.0004), (e - 0.0012, low)):
            ring(off, z)
        rings_top = len(rings)
    else:                                                                 # a cup: its wall stands up around the upper
        e = m["out"] + 0.0012 * step(s, 0.62, 0.72) * step(s, 0.88, 0.78)
        lip = m["lip"] * (1 + 0.25 * step(s, 0.90, 1.0) + 0.25 * step(s, 0.10, 0.0))
        tall = spring + lip - floor
        lean = 0.0004
        ring(-0.0035, spring + lip - 0.0030); ring(0.0006, spring + lip - 0.0012); ring(e - 0.0014, spring + lip); ring(e - 0.0005, spring + lip - 0.0004); ring(e, spring + lip - 0.0013)
        for t in np.linspace(0.08, 0.90, 14):
            groove = 0.0007 * np.exp(-0.5 * ((t - 0.30) * tall / 0.0007) ** 2)
            ring(e + lean * t - groove, spring + lip - t * tall)
        ring(e + lean - 0.0002, floor + 0.0022); ring(e + lean - 0.0010, floor + 0.0008); ring(e + lean - 0.0024, floor + 0.0001)
        rings_top = len(rings)
        base = floor
    # the bottom, in toward the middle line
    hub = np.c_[0.0 * line[:, :1] + _middle(last)[:, None], np.clip(line[:, 1], last.start + 0.10 * last.length, last.start + 0.88 * last.length)]
    rim = rings[-1]
    for f in (0.90, 0.72, 0.48, 0.22, 0.0):
        p = hub + f * (rim[:, :2] - hub)
        t = (p[:, 1] - last.start) / last.length
        z = -lifted + (0.65 if leather else 1.10) * last.spring(p[:, 1]) + (0.0 if leather else 1.0) * last.bevel(p[:, 1])
        if leather:
            z = np.maximum(last.spring(p[:, 1]) - 0.0085, z)
        rings.append(np.c_[p, z])
    v = np.stack(rings, axis=1)
    marks = {"from_top": np.broadcast_to(np.arange(v.shape[1])[None], v.shape[:2]).astype(float), "along": (v[..., 1] - last.start) / last.length,
             "under": np.broadcast_to(np.arange(v.shape[1])[None] >= rings_top, v.shape[:2]).astype(float), "up": v[..., 2]}
    return Part(v.reshape(-1, 3), _quads(AROUND, v.shape[1]), {k: np.asarray(x, float).reshape(-1) for k, x in marks.items()})


def _middle(last):
    """The middle line of the sole at every point of the outline."""
    line = last.outline
    outer, inner = np.arange(AROUND) <= last.tip, np.arange(AROUND) >= last.tip
    side = lambda k: np.interp(line[:, 1], *[q[np.argsort(line[k, 1])] for q in (line[k, 1], line[k, 0])])
    return 0.5 * (side(outer) + side(inner))


def _heel_block(last, params, lifted):
    """The low heel of a leather shoe: layers of leather under the sole, straight across in front."""
    line, m = last.outline, last.m
    k = np.flatnonzero(last.s < 0.285)
    k = k[np.argsort((k - last.tip) % AROUND)]                            # from the inner side around the back to the outer side
    p = line[k] + last.out[k] * (0.65 * m["out"] - 0.0008)
    front = np.linspace(p[-1], p[0], 26)[1:-1]
    front[:, 1] += 0.004 * np.cos(np.linspace(-1.5, 1.5, len(front)))    # slightly hollow toward the heel
    ring, _ = _evenly(np.vstack([p, front]), 160)
    hub = ring.mean(0)
    top, low = -0.0045, -lifted
    rows = [np.c_[hub + (ring - hub) * f, np.full(len(ring), z)] for f, z in
            ((1.0, top), (1.0, 0.5 * (top + low) + 0.0003), (0.995, 0.5 * (top + low)), (1.0, 0.5 * (top + low) - 0.0003), (0.998, low + 0.0010), (0.992, low + 0.0002), (0.97, low), (0.5, low), (0.0, low))]
    v = np.stack(rows, axis=1)
    v[:, 4:, 2] += last.bevel(v[:, 4:, 1])
    return Part(v.reshape(-1, 3), _quads(len(ring), v.shape[1]), {"up"
: v[..., 2].reshape(-1), "along": ((v[..., 1] - last.start) / last.length).reshape(-1),
                                                                "under": np.broadcast_to(np.arange(9)[None] > 5, v.shape[:2]).astype(float).reshape(-1),
                                                                "from_top": np.full(v.shape[0] * v.shape[1], 3.0)})


def _tongue(last, outer, params):
    """Padded, from under the front of the opening up past its top, over the instep and a little up the shin."""
    m, n, k = last.m, 23, 34
    edge, _ = _opening(last)
    t = np.linspace(0, 1, k)
    a0, a1 = last.start + (m["front"] + 0.035) * last.length, last.start + (m["top"] + 0.012) * last.length
    a = a0 + (a1 - a0) * t
    u = np.linspace(-1, 1, n)
    half = (m["gap"] + 0.085) * last.wide * (0.80 + 0.32 * t)
    # under the edges of the upper: their heights, seen along the shoe
    right, left = (np.flatnonzero((last.side == q) & (last.s > 0.40)) for q in (1, -1))
    look = lambda i, c: np.interp(a, *[x[np.argsort(edge[i, 1])] for x in (edge[i, 1], edge[i, c])])
    mid = 0.5 * (look(right, 0) + look(left, 0))
    high = 0.5 * (look(right, 2) + look(left, 2))
    under = np.interp(a, (last.start + m["front"] * last.length, a0), (0.0, 0.0065)) * 1.0
    W, A = mid[:, None] + half[:, None] * u[None], np.repeat(a[:, None], n, 1)
    Z = high[:, None] - m["thick"] - 0.0010 - under[:, None] + 0.0045 * (1 - u[None] ** 2) - 0.0055 * abs(u[None]) ** 2.5 * 1.0
    v = np.stack([W, A, Z], axis=-1)
    # on past the top, standing off the shin
    way = unit((v[-1] - v[-4]).mean(0) + np.array([0, 0.0012, 0.0050]))
    more = 9
    length = 0.024 if params.model == "sneaker" else 0.014
    tail = []
    for i in range(1, more + 1):
        f = i / more
        turned = unit(way + np.array([0, 0.25, 0.45]) * f)
        prev = tail[-1] if tail else v[-1]
        shape = np.c_[(prev[:, 0] - mid[-1]) * (1 - 0.11 * f ** 4) + mid[-1], prev[:, 1:]]
        tail.append(shape + turned * length / more * (1 - 0.30 * abs(u[:, None]) ** 3 * (f > 0.6)))
    v = np.concatenate([v, np.stack(tail)], axis=0)
    v = _blur(v, 1.2, 0, False)
    fat = FAT[m["rows"]]
    v = _before_leg(last, v, k, fat + 0.0015)
    normal = vertex_normals(v.reshape(-1, 3), _quads(len(v), n, closed=False)).reshape(v.shape)
    normal *= np.sign(normal[len(v) // 3, n // 2, 2])
    fat = fat * (1 - np.abs(np.linspace(-1, 1, n))[None] ** 6 * 0.75)
    fat = np.repeat(fat, len(v), 0) * np.r_[np.ones(len(v) - 3), 0.94, 0.80, 0.50][:, None]
    up, down = v + 0.0 * normal, v - fat[..., None] * normal
    ring = np.concatenate([up, down[:, ::-1]], axis=1)                    # a flat tube, closed at the sides
    q = _quads(2 * n, len(v))
    flat = ring.transpose(1, 0, 2).reshape(-1, 3)
    cap = len(v) - 1
    close = np.array([[i * len(v) + cap, (i + 1) * len(v) + cap, (2 * n - 2 - i) * len(v) + cap, (2 * n - 1 - i) * len(v) + cap] for i in range(n - 1)])
    far = np.repeat(np.linspace(0, 1, len(v))[None], 2 * n, 0)
    return Part(flat, np.vstack([q, close]), {"along": far.reshape(-1), "across": np.repeat(np.r_[u, u[::-1]][:, None], len(v), 1).reshape(-1)}), up


def _before_leg(last, v, k, room):
    """The tongue moved in front of this very leg: up from the instep over its first ``k`` rows, forward from the shin over the rest."""
    skin = last.foot.points
    skin = skin[skin[:, 1] > 0.30 * last.foot.length]
    up = np.maximum(0, last.instep(v[..., 0], v[..., 1]) + room - v[..., 2])
    up[k:] = up[k - 1]
    v = v + _blur(_blur(up, 1.5, 0, False), 1.5, 1, False)[..., None] * [0, 0, 1.0]
    ahead = np.zeros(v.shape[:2])
    for i in range(int(0.6 * k), len(v)):
        level = skin[abs(skin[:, 2] - v[i, v.shape[1] // 2, 2]) < 0.008]
        close = abs(level[:, 0] - v[i, :, None, 0]) < 0.007
        front = np.where(close, level[:, 1], -1).max(axis=1, initial=-1)
        ahead[i] = np.where(front > 0, np.maximum(0, front + room - v[i, :, 1]), 0)
    ahead = np.minimum(ahead, 0.03) * step(np.arange(len(v)), 0.6 * k, k)[:, None]
    return v + _blur(_blur(ahead, 2.0, 0, False), 1.5, 1, False)[..., None] * [0, 1.0, 0]



def _tube(line, up, wide, thick, sides=10):
    """A flat lace along a line: ``up`` is the way its flat side looks at every point."""
    line = np.asarray(line, float)
    along = unit(np.gradient(line, axis=0))
    up = unit(up - (up * along).sum(1, keepdims=True) * along)
    over = np.cross(along, up)
    t = np.arange(sides) / sides * 2 * np.pi
    c, s = np.cos(t), np.sin(t)
    c, s = np.sign(c) * abs(c) ** 0.7, np.sign(s) * abs(s) ** 0.8
    v = line[None] + 0.5 * wide * c[:, None, None] * over[None] + 0.5 * thick * s[:, None, None] * up[None]
    n, k = sides, len(line)
    q = _quads(n, k)
    ends = np.vstack([[[i * k + e, (i + 1) * k + e, (n - 2 - i) * k + e, (n - 1 - i) * k + e] for i in range(n // 2 - 1)] for e in (0, k - 1)])
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return v.reshape(-1, 3), np.vstack([q, ends]), np.repeat(far[None], n, 0).reshape(-1), np.repeat((t / (2 * np.pi))[:, None], k, 1).reshape(-1)


def _laces(last, outer, normals, tongue, params):
    """Bars straight across from eyelet to eyelet, and a bow at the top that lies down on both sides."""
    m, rows = last.m, last.m["rows"]
    leather = params.model == "leather"
    wide, thick = (0.0024, 0.0018) if leather else (0.0055, 0.0014)

    edge, along = _opening(last)
    depth = 0.0095 if leather else 0.0100                                 # eyelets lie so far from the edge
    pieces, eyelets = [], []
    first, final = m["front"] - 0.030, m["top"] + 0.022
    holes = {1: [], -1: []}
    ground = lambda c, lies=0.0: _over(outer, normals, tongue, c, 0.6 * thick + 0.0008, lies)
    for x in np.linspace(first, final, rows):
        for side in (1, -1):
            i = np.flatnonzero((last.side == side) & (last.s > 0.36))
            i = i[np.argmin(abs(along[i] - x))]
            far = np.linalg.norm(outer[i] - outer[i, -1], axis=1)
            j = int(np.argmin(abs(far - depth)))
            holes[side].append((outer[i, j], normals[i, j]))
    top_of = lambda w, a: tongue.reshape(-1, 3)[np.argmin((tongue[..., 0].ravel() - w) ** 2 + (tongue[..., 1].ravel() - a) ** 2)][2]
    for (p, n), (q, k) in zip(holes[1], holes[-1]):
        p0, q0 = p + n * 0.0002, q + k * 0.0002
        t = np.linspace(0, 1, 41)[:, None]
        line = p0 + (q0 - p0) * t
        line[:, 2] += 0.006 * np.sin(np.pi * t[:, 0]) ** 0.5
        line, up = ground(line)
        ends = np.minimum(t[:, 0], 1 - t[:, 0]) / 0.10
        dip = 0.0026 * (1 - step(ends, 0.0, 1.0))[:, None]
        line = line - dip * np.where(t < 0.5, n, k)
        pieces.append(_tube(line, up, wide, thick))
    for side in (1, -1):
        eyelets += [(p, n) for p, n in holes[side]]
    # the bow
    (p, n), (q, k) = holes[1][-1], holes[-1][-1]
    knot = 0.5 * (p + q)
    knot[2] = max(knot[2], top_of(*knot[:2])) + thick + 0.0020
    ahead = unit((holes[1][0][0] + holes[-1][0][0]) / 2 - (p + q) / 2)
    over = unit(np.cross(ahead, np.cross(q - p, ahead))) * -1
    face = unit(np.cross(over, ahead))
    face = face * np.sign(face[2])
    rng = np.random.default_rng(3)
    for side in (1, -1):
        o = over * -side if (over[0] < 0) else over * side
        loop = np.array([[0, 0, 0], [0.010, -0.004, 0.0040], [0.026, 0.004, 0.0035], [0.036, 0.016, 0.001], [0.034, 0.025, 0.000], [0.024, 0.021, 0.002], [0.011, 0.009, 0.0045], [0, 0.001, 0.0015]])
        loop = loop * (0.92 if leather else 1.0) * (1 + 0.08 * rng.uniform(-1, 1))
        line = knot + loop[:, :1] * o + loop[:, 1:2] * ahead + loop[:, 2:] * face
        line = _spline(np.arange(8) / 7, line, np.linspace(0, 1, 60))
        line, up = ground(line, 0.35 * np.sin(np.linspace(0, np.pi, 60)) ** 2)
        pieces.append(_tube(line, up, wide, thick))
        tail = np.array([[0, 0, 0.001], [0.010, 0.010, 0.0030], [0.020, 0.026, 0.001], [0.027, 0.044, 0.0], [0.030, 0.058, 0.0]])
        line = knot + tail[:, :1] * o + tail[:, 1:2] * ahead + tail[:, 2:] * face
        line = _spline(np.arange(5) / 4, line, np.linspace(0, 1, 50))
        line, up = ground(ground(line, 0.95 * step(np.linspace(0, 1, 50), 0.10, 0.55))[0], 0.95 * step(np.linspace(0, 1, 50), 0.10, 0.55))
        pieces.append(_tube(line, up, wide, thick))
    t = np.linspace(-1, 1, 15)[:, None]
    line = knot + 0.0045 * t * ahead + face * (0.0032 * (1 - t ** 2) - 0.0008)
    pieces.append(_tube(line, np.repeat(face[None], 15, 0), 1.25 * wide if not leather else 1.7 * wide, 1.6 * thick))
    return _joined(pieces), eyelets


def _over(outer, normals, tongue, line, room, lies=0.0):
    """A line laid down on the shoe: never below what is beneath it, and sunk onto it where ``lies`` is 1. Also which way is up there."""
    p = np.concatenate([outer.reshape(-1, 3), tongue.reshape(-1, 3)])
    n = np.concatenate([normals.reshape(-1, 3), np.tile([0, 0, 1.0], (tongue.shape[0] * tongue.shape[1], 1))])
    far, at = Nearest(p)(line, 4)
    n = unit(n[at].mean(1))
    h = ((line[:, None] - p[at]) * n[:, None]).sum(2).min(1)
    line = line + (np.maximum(h, room) - h - lies * np.maximum(h - room, 0))[:, None] * n
    return _blur(line, 1.5, 0, False), _blur(n, 3, 0, False)


def _joined(pieces):
    v, q, far, around, n = [], [], [], [], 0
    for a, b, c, d in pieces:
        v.append(a); q.append(b + n); far.append(c); around.append(d); n += len(a)
    return Part(np.vstack(v), np.vstack(q), {"far": np.concatenate(far), "around": np.concatenate(around)})


def _rings(eyelets, radius, wire):
    """Small rings around the holes the laces go through."""
    a, b = np.arange(20) / 20 * 2 * np.pi, np.arange(8) / 8 * 2 * np.pi
    pieces = []
    for p, n in eyelets:
        x = unit(np.cross(n, [0.0, 1.0, 0.0])); y = np.cross(n, x)
        spoke = np.cos(a)[:, None] * x + np.sin(a)[:, None] * y
        v = p + spoke[:, None] * (radius + wire * np.cos(b))[None, :, None] + (0.55 * wire * np.sin(b) + 0.2 * wire)[None, :, None] * n
        i, j = np.meshgrid(np.arange(20), np.arange(8), indexing="ij")
        q = np.stack([i * 8 + j, (i + 1) % 20 * 8 + j, (i + 1) % 20 * 8 + (j + 1) % 8, i * 8 + (j + 1) % 8], -1).reshape(-1, 4)
        pieces.append((v.reshape(-1, 3), q, np.zeros(160), np.zeros(160)))
    return _joined(pieces)


def hidden(foot: Foot, params: ShoeParams, deep: float = 0.010) -> np.ndarray:
    """The rows of the body's vertices that lie inside the shoe, ``deep`` or more below its opening: they can be left out."""
    last = Last(foot, params)
    edge, _ = _opening(last)
    p, top = foot.points, last.start + (last.m["top"] + 0.02) * last.length
    rim = np.empty(len(p))
    for side in (1, -1):
        k, mine = np.flatnonzero(last.side == side), np.sign(p[:, 0]) == (side if side == 1 else -1)
        k = k[np.argsort(edge[k, 1])]
        rim[mine | (p[:, 0] == 0)] = np.interp(p[mine | (p[:, 0] == 0), 1], edge[k, 1], edge[k, 2])
    return foot.rows[p[:, 2] < np.where(p[:, 1] > top, rim + 0.001, rim) - deep]


def outside(foot: Foot, params: ShoeParams, around: int = 44, up: int = 26, room: float = 0.0035):
    """The whole shoe with its bow under one smooth, closed, convex skin, in the frame of the shoe: what a trouser leg lies on, which spans
    the hollows anyway. Cloth is woven of edges a centimeter long and cannot follow the ridges of the shoe itself.
    Returns vertices and triangles, which face outward once ``foot.place`` has put them where the foot is."""
    p = np.concatenate([part.v for part in make(foot, params, posed=False).values()])
    low, high = p.min(0), p.max(0)
    middle, size = 0.5 * (low + high), 0.5 * (high - low)
    p = p - middle
    # how far the shoe reaches in every direction, and from that where a ray from its middle leaves it
    k = np.arange(4000) + 0.5
    z, turn = 1 - 2 * k / len(k), np.pi * (1 + 5 ** 0.5) * k
    ways = np.c_[np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z]
    reach = np.concatenate([(ways[i:i + 200] @ p.T).max(1) for i in range(0, len(ways), 200)]) + room
    t, u = np.pi * (np.arange(1, up) / up), 2 * np.pi * np.arange(around) / around
    rays = np.stack([np.sin(t)[None] * np.cos(u)[:, None], np.broadcast_to(np.cos(t), (around, up - 1)), np.sin(t)[None] * np.sin(u)[:, None]], axis=-1)
    rays = np.concatenate([rays.reshape(-1, 3), [[0, 1.0, 0], [0, -1.0, 0]]]) * size
    along = np.maximum(rays @ ways.T, 0)
    v = rays / (along / reach).max(1)[:, None] + middle
    q, i = _quads(around, up - 1), np.arange(around)
    ends = [np.c_[i * (up - 1), np.roll(i, -1) * (up - 1), np.full(around, around * (up - 1))],
            np.c_[np.roll(i, -1) * (up - 1) + up - 2, i * (up - 1) + up - 2, np.full(around, around * (up - 1) + 1)]]
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]], *ends])
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    turned = ((v[tri].mean(1) - middle) * n).sum(1) * np.linalg.det(foot.turn) < 0
    tri[turned] = tri[turned][:, ::-1]
    return v, tri


def make(foot: Foot, params: ShoeParams, posed: bool = True) -> dict:
    """The pieces of one shoe by name, where the foot is; with ``posed`` False in the frame of the shoe, straight."""
    lifted = height(params)
    last = Last(foot, params)
    upper, outer, normals = _upper_part(last, params)
    tongue, over = _tongue(last, outer, params)
    laces, eyelets = _laces(last, outer, normals, over, params)
    tongue.marks.update(warp=tongue.v[:, 0], weft=np.asarray(tongue.marks["along"]) * 0.11)
    parts = {"upper": upper, "tongue": tongue, "sole": _sole(last, params, lifted), "laces": laces,
             "eyelets": _rings(eyelets, 0.0026, 0.0009) if params.model == "sneaker" else _rings(eyelets, 0.0017, 0.0005)}
    if params.model == "leather":
        parts["heel"] = _heel_block(last, params, lifted)
    for part in parts.values():
        part.marks["at"] = part.v.copy()                                    # for textures that must not swim when the foot bends
        if foot.side == "right":
            part.quads = part.quads[:, ::-1]
        if posed:
            part.v = foot.place(part.v)
    return parts


# ---------------------------------------------------------------- in Blender
def without_toenails(made: dict, joint_names) -> dict:
    """What ``hands.shapes`` made, with the nails of the hands only: those of the toes would lie inside a shoe."""
    keep, start = [], 0
    for joint, count in made["nail_joints"]:
        name = joint if isinstance(joint, str) else str(joint_names[joint])
        if "hand" in name:
            keep.append(np.arange(start, start + count))
        start += count
    on = np.isin(np.asarray(made["nail_quads"]), np.concatenate(keep) if keep else []).all(1)
    return {**made, "nail_quads": np.asarray(made["nail_quads"])[on]}


def _materials(params: ShoeParams) -> dict:
    """One material for each piece. All of it is relief in the shader; the edges of the panels are in the mesh as well."""
    import bpy

    from .skin import G
    m, sneaker = MODELS[params.model], params.model == "sneaker"
    canvas = (params.fabric or ("canvas" if sneaker else "leather")) == "canvas"
    color, sole = (tuple(map(float, x)) for x in (params.color or m["color"], params.sole_color or m["sole"]))
    lace = tuple(map(float, m["lace"])) if params.color is None or sneaker else tuple(0.6 * c for c in color)
    times = lambda c, k: tuple(min(1.0, k * x) for x in c)
    made = {}

    def new(name):
        made[name] = bpy.data.materials.new("shoe_" + name)
        return G(made[name])

    def finish(g, base, rough, height, gloss=0.5, **more):
        bump = g.node("ShaderNodeBump", ins={"Height": height, "Strength": 1.0, "Distance": 1.0}).outputs[0]
        g.out(g.node("ShaderNodeBsdfPrincipled", ins={"Base Color": base, "Roughness": rough, "Specular IOR Level": gloss, "Normal": bump, **more}).outputs[0])

    def cloth(g, at, base, dull=1.0):
        """Canvas: threads over and under each other; or the fine grain of smooth leather. Color, roughness, height."""
        big = g.noise(at, 45.0, 3.0)
        if canvas:
            x = g.xyz(at)
            wave = lambda v: g.math("SINE", g.mul(v, 2 * np.pi / (1.1 * MM)))
            weave = g.mul(wave(g.attr("warp")), wave(g.attr("weft")))
            lint = g.noise(at, 1500.0, 2.0)
            return g.mix(g.ramp(g.add(g.mul(weave, 0.25), big), 0.25, 0.75), times(base, 0.86 * dull), times(base, 1.06 * dull)), 0.90, \
                g.add(g.mul(weave, 0.07 * MM), g.mul(lint, 0.08 * MM))
        cells = g.node("ShaderNodeTexVoronoi", ins={"Vector": at, "Scale": 1100.0}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
        grain = g.ramp(cells, 0.0, 0.25)
        return g.mix(big, times(base, 0.82 * dull), times(base, 1.12 * dull)), g.ramp(big, 0.3, 0.7, 0.34, 0.46), g.add(g.mul(grain, 0.030 * MM), g.mul(big, 0.12 * MM))

    g = new("upper")
    at = g.attr("at", "Vector")
    base, rough, height = cloth(g, at, color)
    d = g.attr("panel")
    row = lambda depth: g.ramp(g.math("ABSOLUTE", g.sub(d, depth)), 0.15 * MM, 0.42 * MM, 1.0, 0.0)
    dash = g.ramp(g.math("SINE", g.mul(g.attr("run"), 2 * np.pi / (3.0 * MM))), -0.75, -0.35)
    seam = g.math("MAXIMUM", row(2.4 * MM), row(4.6 * MM))
    thread = g.mul(seam, dash)
    under = g.mul(g.ramp(d, -1.1 * MM, -0.1 * MM), g.ramp(d, -0.1 * MM, 0.15 * MM, 1.0, 0.0))           # dark right beside the edge that lies on top
    dirt = g.mul(g.ramp(g.attr("from_sole"), 0.004, 0.022, 1.0, 0.0), 0.45 * params.wear, g.noise(at, 90.0, 4.0))
    base = g.mix(g.mul(under, 0.55), base, times(color, 0.35))
    base = g.mix(thread, base, times(color, 1.15) if max(color) > 0.2 else times(color, 2.2))
    base = g.mix(dirt, base, (0.16, 0.13, 0.10))
    inside = g.attr("lining")
    base = g.mix(inside, base, (0.50, 0.47, 0.42) if sneaker else (0.33, 0.21, 0.12))
    height = g.add(height, g.mul(thread, 0.28 * MM), g.mul(seam, -0.22 * MM), g.mul(under, -0.25 * MM))
    finish(g, base, g.add(g.mul(g.sub(1.0, inside), rough), g.mul(inside, 0.85)), height)

    g = new("tongue")
    base, rough, height = cloth(g, g.attr("at", "Vector"), color, 0.94)
    rim = g.ramp(g.math("ABSOLUTE", g.sub(g.math("ABSOLUTE", g.attr("across")), 0.86)), 0.012, 0.03, 1.0, 0.0)
    finish(g, base, rough, g.add(height, g.mul(rim, -0.3 * MM)))

    g = new("sole")
    at, down = g.attr("at", "Vector"), g.attr("under")
    big = g.noise(at, 60.0, 4.0)
    x = g.xyz(at)
    zigzag = g.math("PINGPONG", g.add(x[0], 0.5), 9.0 * MM)                                             # shallow waves across the bottom
    tread = g.ramp(g.math("SINE", g.mul(g.add(x[1], zigzag), 2 * np.pi / (6.5 * MM))), -0.5, 0.2)
    used = g.mul(params.wear, g.ramp(g.noise(at, 25.0, 4.0), 0.35, 0.75))
    base = g.mix(g.mul(used, 0.55), sole, (0.20, 0.18, 0.15) if sneaker else times(sole, 2.0))
    base = g.mix(g.mul(down, 0.6 * params.wear), base, (0.16, 0.14, 0.12))
    height = g.add(g.mul(big, 0.10 * MM), g.mul(g.noise(at, 1200.0, 1.0), 0.03 * MM))
    if sneaker:
        height = g.add(height, g.mul(down, tread, 1.2 * MM))
    finish(g, base, g.ramp(big, 0.3, 0.7, 0.50, 0.66) if sneaker else g.ramp(big, 0.3, 0.7, 0.36, 0.52), height)

    g = new("laces")
    twist = g.math("SINE", g.add(g.mul(g.attr("far"), 2 * np.pi / (1.3 * MM)), g.mul(g.math("ABSOLUTE", g.sub(g.attr("around"), 0.5)), 8 * np.pi)))
    finish(g, g.mix(g.ramp(twist, -1.0, 1.0), times(lace, 0.78), lace), 0.88 if sneaker else 0.6, g.mul(twist, 0.06 * MM), 0.3)

    g = new("eyelets")
    finish(g, (0.55, 0.55, 0.56) if sneaker else (0.10, 0.07, 0.05), 0.32, g.mul(g.noise(g.attr("at", "Vector"), 400.0), 0.02 * MM), Metallic=1.0)
    if not sneaker:
        made["heel"] = made["sole"]
    return made


def wear(body, data, params: ShoeParams) -> list:
    """Put both shoes on: children of ``body``, whose vertices (``data`` from ``person.arrays``) stand ``height`` above the ground already.
    The part of the feet inside is taken off the body. Its vertices stay, so whatever moves the body by its vertices still can."""
    import bmesh
    import bpy

    from .face import _link, _put
    J = {str(n): i for i, n in enumerate(data["joint_names"])}
    materials, objects, gone = _materials(params), [], np.zeros(len(data["rest"]), bool)
    for side in ("left", "right"):
        foot = Foot(data["rest"], data["verts"], data["rest_joints"], data["segment"], J, side)
        gone[hidden(foot, params)] = True
        for name, part in make(foot, params).items():
            me, quads = bpy.data.meshes.new(f"shoe_{side}_{name}"), np.asarray(part.quads, np.int32)
            me.vertices.add(len(part.v))
            me.vertices.foreach_set("co", part.v.astype(F).ravel())
            me.loops.add(quads.size)
            me.loops.foreach_set("vertex_index", quads.ravel())
            me.polygons.add(len(quads))
            me.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
            me.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
            me.update(calc_edges=True)
            for mark, values in part.marks.items():
                _put(me, mark, values)
            me.materials.append(materials[name])
            objects.append(_link(body, f"shoe_{side}_{name}", me, "geosky_shoes"))
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(gone[v.index] for v in f.verts)], context="FACES_ONLY")
    bm.to_mesh(body.data)
    bm.free()
    return objects
