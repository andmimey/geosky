"""Shoes for people who are small in the picture: the shoe of ``shoes.py`` in a few hundred points or a few dozen, carried to every foot. NumPy only.

    far = Far(rest, joints, segment, J)                      # the ordinary body, once
    pair = far.pair(params, level, rows, own_rest, posed)    # points, triangles and colors for one person, and what they cover

It is drafted once for each model and sole on the ordinary foot. Another foot gets it by the stretch that takes the points of the
ordinary foot to its own, so two hundred people cost no more drafting than one.
"""
import copy

import numpy as np

from . import shoes
from .shoes import ShoeParams

#: points around the shoe, and rows of them up the upper, at each level of ``lod.py``
GRID = {1: (40, 8), 2: (24, 5), 3: (14, 3), 4: (10, 2)}


def _similar(a, b):
    """The turn and the middles that take points a to b."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    return vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T, ca, cb


class Far:
    def __init__(self, rest, joints, segment, J):
        self.rest, self.J, self.segment = np.asarray(rest, float), J, np.asarray(segment)
        self.feet = {s: shoes.Foot(rest, rest, joints, segment, J, s) for s in ("left", "right")}
        self.made, self.covered = {}, {}

    def _drafted(self, params):
        """Upper (around, up, 3) and the rim of the sole above and below, in the frame of the shoe."""
        key = params.model, round(shoes.height(params), 5)
        if key not in self.made:
            last, foot = shoes.Last(self.feet["left"], params), self.feet["left"]
            _, outer, _ = shoes._upper_part(last, ShoeParams(model=params.model, sole_height=params.sole_height, wear=0.0))
            m, line, out = last.m, last.outline, last.out
            spring = last.spring(line[:, 1])
            top = np.c_[line + out * m["out"], spring + m["lip"]]
            low = np.c_[line + out * m["out"], -shoes.height(params) + 0.65 * spring]
            self.made[key] = outer, top, low
            for side, one in self.feet.items():
                self.covered[key, side] = shoes.hidden(one, params)
        return self.made[key], key

    def _grid(self, params, level):
        """Points, triangles and which part each point is of: 0 upper, 1 sole, 2 tongue and laces, 3 around the ankle."""
        (outer, top, low), _ = self._drafted(params)
        around, up = GRID[level]
        tip = int(np.argmax(top[:, 1]))                                     # heel and tip stay in, or the shoe gets shorter
        half = around // 2
        i = np.r_[np.linspace(0, tip, half, endpoint=False), np.linspace(tip, len(top), around - half, endpoint=False)].round().astype(int)
        j = np.linspace(0, outer.shape[1] - 1, up).round().astype(int)
        wall = outer[i][:, j]
        n = around
        ring = np.arange(n)
        after = np.roll(ring, -1)
        strip = lambda a, b: np.concatenate([np.c_[a + ring, a + after, b + after], np.c_[a + ring, b + after, b + ring]])
        points, faces, part, at = [], [], [], 0
        for k in range(up):
            points.append(wall[:, k])
            part.append(np.zeros(n))
            if k:
                faces.append(strip(at - n, at))
            at += n
        edge = wall[:, -1]                                                  # tongue and laces span the opening from side to side, up to the ankle
        points.append(edge)
        part.append(np.where(edge[:, 1] > edge[:, 1].max() - 0.62 * np.ptp(edge[:, 1]), 2.0, 3.0))
        a, b = ring[:n // 2], (n - ring[:n // 2]) % n                       # the same place on the outer and on the inner side
        c, d = a + 1, (b - 1) % n
        across = np.concatenate([np.c_[a, c, b], np.c_[c, d, b]])
        faces.append(at + across[(across[:, 0] != across[:, 1]) & (across[:, 1] != across[:, 2]) & (across[:, 0] != across[:, 2])])
        at += n
        points += [top[i], low[i], low[i].mean(0)[None]]
        part += [np.ones(2 * n + 1)]
        faces.append(strip(at + n, at))
        faces.append(np.c_[at + n + after, at + n + ring, np.full(n, at + 2 * n)])
        return np.concatenate(points), np.concatenate(faces), np.concatenate(part)

    def pair(self, params: ShoeParams, level: int, rows, own_rest, posed):
        """``rows`` are the points of the full body that this level keeps, ``own_rest`` and ``posed`` where they are on this person.
        Returns points, triangles, a color for each point, the points of the body that are covered, and where to tuck those away."""
        params = shoes.chosen(params)
        _, key = self._drafted(params)
        m = shoes.MODELS[params.model]
        shape, faces, part = self._grid(params, level)
        upper = np.array(params.color or m["color"], float)
        sole = np.array(params.sole_color or m["sole"], float)
        tint = np.where(part[:, None] == 1, sole, np.where(part[:, None] == 2, 0.40 * upper + 0.35 * np.array(m["lace"]), np.where(part[:, None] == 3, 0.35 * upper, upper)))
        points, triangles, gone, tucked, at = [], [], [], [], 0
        for side in ("left", "right"):
            foot, J = copy.copy(self.feet[side]), self.J
            segment = self.segment[rows]
            low = self.rest[rows, 2] < self.feet[side].ankle + self.rest[:, 2].min() - 0.010
            hind = np.flatnonzero((segment == J[f"{side}_foot"]) & low)
            fore = np.flatnonzero(segment == J[f"{side}_toe_base"])
            place = lambda p: p @ foot.turn.T + foot.move                   # from the frame of the shoe to the ordinary foot
            here = np.r_[hind, fore]
            a = np.c_[self.rest[rows[here]], np.ones(len(here))]
            stretch = np.linalg.lstsq(np.r_[a, 0.02 * np.eye(4)], np.r_[own_rest[here], 0.02 * np.eye(4)[:, :3] + 0.02 * np.eye(4)[:, 3:] * (own_rest[here] - self.rest[rows[here]]).mean(0)], rcond=None)[0]
            turn, was, now = _similar(own_rest[hind], posed[hind])
            foot.bend = 0.0
            if level < 4 and len(fore) >= 4:
                toes, _, _ = _similar(own_rest[fore], posed[fore])
                own = foot.turn / np.linalg.norm(foot.turn, axis=0)
                turned = own.T @ turn.T @ toes @ own
                foot.bend = float(np.arctan2(turned[2, 1], turned[1, 1]))
            to_person = lambda p: (np.c_[place(foot.bent(p)), np.ones(len(p))] @ stretch - was) @ turn.T + now
            v = to_person(shape)
            # Stretching a shoe to a taller foot also thickens its sole. Keep the sole the requested distance below the foot.
            up = turn @ foot.turn[:, 2]
            lift = (posed[here] @ up).min() - shoes.height(params) - (v @ up).min()
            v += lift * up
            t = faces if np.linalg.det(foot.turn) > 0 else faces[:, ::-1]
            points.append(v)
            triangles.append(t + at)
            at += len(v)
            mine = np.flatnonzero(np.isin(rows, self.covered[key, side]))
            p = (self.rest[rows[mine]] - foot.move) @ np.linalg.inv(foot.turn).T
            p = np.c_[0.5 * p[:, 0], np.clip(p[:, 1], 0.12 * foot.length, 0.80 * foot.length), 0.012 + 0.6 * p[:, 2]]
            gone.append(mine)
            tucked.append(to_person(p) + lift * up)
        return np.concatenate(points), np.concatenate(triangles), np.tile(tint, (2, 1)), np.concatenate(gone), np.concatenate(tucked)
