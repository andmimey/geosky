"""Clothes cut on the body mesh. The gap to the cloth comes from kept drapes.

Work in the rest pose for the cut and in the given pose for the fall of the
cloth. Replace covered skin, keeping the original indices for posing and shoes.
The two smallest levels carry the same fullness on the body mesh itself.
"""
import numpy as np

from .surface import step, unit

# Rows down the trunk (neck to hips), leg and arm (one unit per bone).
# Front, side and back in mm, then two modes of the row averages at two
# standard deviations. Only rows inside the garment are kept.
TRUNK = (.22, .4, .55, .75, .94)
LEG = (.25, .55, .92, 1.24, 1.55, 1.87)
ARM = (.35, .57, .85, 1.05, 1.43, 1.82)
FIT = {
    "everyday": (
        [3, 12, 13], [15, 17, 20], [27, 11, 26], [27, 9, 18], [29, 9, 7],
        [7, 9, 9], [2, 5, 8], [6, 10, 12], [19, 8, 6], [25, 13, 11], [17, 19, 21],
        [10, 13, 3], [8, 11, 2],
        [1, 0, -3, 0, -1, 1, -1, 1, 1, 4, 3, -1, 0],
        [2, 0, -2, 0, 0, 3, 1, 0, -1, -1, -2, -1, -1],
    ),
    "streetwear": (
        [3, 17, 14], [17, 21, 22], [29, 14, 31], [35, 15, 30], [36, 15, 10],
        [11, 12, 15], [13, 9, 19], [17, 18, 26], [29, 14, 22], [30, 18, 22], [33, 26, 26],
        [12, 17, 7], [9, 13, 5], [8, 7, 4],
        [-2, 0, 3, 4, 1, -3, -4, -7, -12, -11, -8, 2, 0, 1],
        [1, -1, -6, -2, 2, 2, 0, -4, -3, 1, 3, -2, -1, 0],
    ),
    "formal": (
        [4, 14, 13], [13, 18, 19], [19, 12, 26], [26, 13, 21], [31, 11, 9],
        [10, 13, 11], [4, 4, 9], [6, 9, 12], [20, 9, 7], [22, 14, 10], [19, 17, 17],
        [11, 14, 4], [9, 12, 3], [9, 8, 3], [12, 6, 2], [6, 6, 5], [5, 7, 12],
        [-3, 2, 3, -3, -4, -4, 0, 2, 1, 1, 0, 2, 2, 0, 2, 2, 0],
        [-1, 0, 0, 0, 1, -1, -1, -1, 0, -5, -2, 1, 1, 1, 1, 1, -1],
    ),
    "suit": (
        [17, 16, 25], [28, 23, 34], [36, 14, 41], [39, 15, 35], [44, 17, 20],
        [10, 10, 11], [3, 5, 10], [6, 11, 15], [24, 10, 6], [25, 15, 11], [15, 17, 17],
        [20, 18, 13], [19, 19, 13], [21, 15, 13], [23, 12, 14], [18, 11, 17], [18, 14, 24],
        [4, 3, 1, 5, 6, 4, 2, 0, -1, 0, -3, -2, -3, -2, 0, 1, 1],
        [-1, -1, -4, -2, 0, 1, 1, 1, 0, -3, -4, 1, 0, 1, 0, 0, 1],
    ),
    "athletic": (
        [3, 12, 13], [8, 14, 12], [10, 6, 15], [15, 7, 10], [22, 10, 6],
        [11, 13, 15], [8, 10, 21],
        [-2, 1, 1, 1, -1, 2, 5],
        [1, -1, -2, -2, 0, 1, 1],
    ),
}


def _normal(v, faces):
    a, b, c = faces.T
    n = np.cross(v[b] - v[a], v[c] - v[a])
    return unit(np.stack([sum(np.bincount(i, x, len(v)) for i in (a, b, c)) for x in n.T], 1))


# RMS in mm after subtracting the local mean over 32 neighbours.
FOLDS = {"everyday": (3.9, 2.5, 2.7), "streetwear": (3., 3.3, 4.2), "athletic": (3.2, 0., 4.2),
         "formal": (3.4, 2.1, 3.1), "suit": (3.5, 2.1, 2.9)}


def _smooth(v, faces, times):
    """Average over the one ring. Work on one garment at a time."""
    i, j = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    count = np.bincount(i, minlength=len(v))
    weight = .58 / np.maximum(count, 1)
    stay = 1 - count * weight
    out = v.T.copy()
    for row in out:
        for _ in range(times):
            row[:] = stay * row + weight * np.bincount(i, row[j], len(v))
    return out.T


def _piece(v, faces, inside, dye, turn):
    """Cut triangles at zero, sharing the cut points. Turn the edge back in."""
    take = inside > 0
    index = take.cumsum() - 1
    count = take[faces].sum(1)
    whole = index[faces[count == 3]]
    border = (count == 1) | (count == 2)
    split, single = faces[border], count[border] == 1
    corner = (take[split] == single[:, None]).argmax(1)
    a, b, c = split[np.arange(len(split))[:, None], (corner[:, None] + np.arange(3)) % 3].T
    start, end = np.tile(a, 2), np.concatenate([b, c])
    lo, hi = np.minimum(start, end), np.maximum(start, end)
    codes, which = np.unique(lo * len(v) + hi, return_inverse=True)
    i, j = divmod(codes, len(v))
    t = (inside[i] / (inside[i] - inside[j]))[:, None]
    edge = lambda p: p[i] + t * (p[j] - p[i])
    p, q = (which + take.sum()).reshape(2, -1)
    one = np.stack([index[a], p, q], 1)[single]
    two = np.stack([p, index[b], index[c], p, index[c], q], 1)[~single].reshape(-1, 3)
    u, w = np.where(single, p, q), np.where(single, q, p)
    k = len(i)
    # Smooth along the cut only. Keep the turn separate for a sharp crease.
    line = edge(v)
    prev, after = np.arange(k), np.arange(k)
    prev[w - take.sum()] = u - take.sum()
    after[u - take.sum()] = w - take.sum()
    for _ in range(5):
        line = .50 * line + .25 * (line[prev] + line[after])
    u, w = u + k, w + k
    rim = np.stack([w, u, u + k, w, u + k, w + k], 1).reshape(-1, 3)
    points = np.concatenate([v[take], line, line, edge(turn)])
    color = np.broadcast_to(np.asarray(dye, float), points.shape).copy()
    color[len(points) - k:] *= .56
    return points, np.concatenate([whole, one, two, rim]), color


class Pattern:
    """The same cut can be used throughout a crowd at the smallest two sizes."""

    def __init__(self, rest, joints, names, segment, faces, outfit, level=0):
        self.level, self.outfit = level, outfit
        J = {str(n): i for i, n in enumerate(names)}
        hip, neck = joints[J["hips"]], joints[J["neck"]]
        arm = np.isin(segment, [i for n, i in J.items() if n.endswith(("_arm", "_elbow")) or "_hand" in n])
        # Leave the dense face and hands out of the work on the cloth.
        self.skirt = outfit in ("skirt", "shirt_dress")
        self.buttoned = outfit in ("formal", "suit") or self.skirt
        self.long = self.buttoned or outfit in ("sweater", "hoodie", "tracksuit")
        self.fit = "formal" if self.long and outfit != "suit" else outfit
        wide, sport = outfit in ("streetwear", "hoodie"), outfit == "athletic"
        keep = (rest[:, 2] < neck[2] + .098) & (rest[:, 2] > (.43 * hip[2] if sport else .015))
        wrist = joints[J["left_hand" if self.long else "left_elbow"], 0]
        keep &= ~arm | (abs(rest[:, 0]) < wrist + (.045 if self.long else .075))
        self.wide = wide
        self.hands = [np.flatnonzero(segment == J[side + k]) for side in ("left_", "right_")
                      for k in ("hand", "hand_index_1", "hand_pinky_1", "hand_middle_3")]
        self.rows = rows = np.flatnonzero(keep) if level < 3 else np.arange(len(rest))
        index = np.full(len(rest), -1, np.int32)
        index[rows] = np.arange(len(rows))
        f = index[faces]
        self.faces = f[(f >= 0).all(1)].astype(np.intp)
        self.rest = r = np.array(rest[rows], float)
        x, y, z = r.T
        X, arm = abs(x), arm[rows]
        folded = np.stack([X, y, z], 1)

        def along(a, b):
            start, end = joints[[J["left_" + k] for k in (a, b)]]
            d = end - start
            return (folded - start) @ d / (d @ d)

        sleeve = along("arm", "elbow")
        sleeve = np.where(sleeve > .93, 1 + along("elbow", "hand"), sleeve)
        leg = along("leg", "knee")
        leg = np.where(leg > .96, 1 + along("knee", "foot"), leg)
        trunk = (neck[2] - z) / (neck[2] - hip[2])
        self.sleeve, self.leg, self.trunk, self.arm = sleeve, leg, trunk, arm
        self.high = high = z - hip[2]
        self.seat = segment[rows] == J["hips"]
        length = 1.94 if self.long else .87 if wide else .72
        end = np.where(arm, (length - sleeve) * .26, .25)
        if sport:
            # Scoop the armhole into the shoulder, opening out below the armpit.
            end = np.where(arm, -.04, joints[J["left_arm"], 0] - X - .038 + .085 * step(trunk, .08, .45))
        ring = X[(abs(z - neck[2] - .045) < .014) & (X < .09)]
        radius = np.quantile(ring, .72) if len(ring) else .058
        deep = (.092 if sport else .021 if self.long else .046) * step(y, .048, -.065)
        width = radius + (.005 if self.long else .014)
        dz = z - neck[2]
        # Open towards the head. The high point is on the side of the neck.
        self.neck = np.hypot(X, np.minimum(dz - .053, 0) * width / (.028 + deep)) - width
        self.neck -= 1.3 * np.maximum(dz - .044, 0)
        self.neck = np.minimum(self.neck, .085 - dz)
        self.end = end
        self.hem = (.68 if sport else 1.96) - leg
        self.bottom = np.minimum(self.hem * .40, np.where(arm, -.2, .003 - high))
        self.top = np.minimum.reduce([self.neck, end, np.where(arm, .2, high + (.036 if self.long else .045))])
        self.gap = np.maximum(y, X - np.interp(trunk, [0, .23, .68, 1.1], [.072, .052, .010, .032]))
        if self.skirt:
            self.waist = .235 * (neck[2] - hip[2])
            self.top = np.minimum(self.top, np.where(arm, .25, high - self.waist + .035))
            self.bottom = np.minimum((1.18 - leg) * .4, np.where(arm, -.2, self.waist + .02 - high))
        self.cover = np.maximum(self.bottom, self.top)
        n = _normal(r, self.faces)
        self.front = n[:, 1]
        self.phase = np.arctan2(n[:, 0], -n[:, 1])
        if level < 3 or self.skirt:
            self.upper = self.faces[(self.top[self.faces] > -.04).any(1)]
            self.lower = self.faces[(self.bottom[self.faces] > -.04).any(1)]
        else:
            # At less than 62 pixels the modes are much smaller than a pixel.
            top, bottom = self.ease(None)
            self.upper = (self.top > 0) | (self.bottom < 0)
            self.outer = ((self.gap > 0) | (self.trunk > .74)) & (outfit == "suit")
            self.lift = .001 * np.where(self.upper, top, bottom) * step(self.cover, -.025, .018)
            self.drop = .034 * step(self.leg, 1.68, 1.92) * step(self.hem, -.08, .015) if not sport else 0.

    def ease(self, seed):
        """Interpolate the rows and their modes around each limb."""
        fit = FIT[self.fit]
        modes = np.array(fit[-2:])
        weights = np.random.default_rng(seed).uniform(-.8, .8, len(modes)) if seed is not None else np.zeros(len(modes))
        rows = np.array(fit[:-2]) + (weights @ modes)[:, None]

        def sample(values, at, s):
            f, side, back = (np.interp(s, at[:len(values)], col) for col in values.T)
            return side + (np.where(self.front < 0, f, back) - side) * step(abs(self.front), .24, .91)

        top = sample(rows[:5], TRUNK, self.trunk)
        if len(rows) > 11:
            top = np.where(self.arm, sample(rows[11:], ARM, self.sleeve), top)
        bottom = sample(rows[5:11], LEG, self.leg)
        wide = self.wide
        # Hold the shoulders close and leave the ends free. Cloth over cloth
        # needs room for the waistband even where the shirt touches the back.
        extra = np.interp(self.leg, [.2, .7, 1.2, 1.55, 1.96], [0, 10, 12, 10, 15])
        bottom = bottom + 5 + extra * (2.05 if wide else .88)
        bottom += step(self.leg, .42, 1.02) * (14 if wide else 3)
        # Release at the knee and ankle instead of following the bulge of the calf.
        bottom += np.interp(self.leg, [.7, .94, 1.12, 1.34, 1.57, 1.84, 2], [0, 6, 1, -8, -4, 5, 7])
        # Leave room for the opposite leg on the inseam.
        inner = step(-np.sign(self.rest[:, 0]) * np.sin(self.phase), .35, .91)
        bottom *= 1 - .46 * inner * step(self.leg, 1.3, .62)
        top = np.maximum(5, top + 3)
        top += (15 if wide else 5) * step(self.trunk, .18, .52) * step(self.trunk, 1.06, .74) * ~self.arm
        top = np.where(self.arm, top + (24 if wide else 3 if self.long else 8) * step(self.end, .18, .01),
                       top * (.36 + .64 * step(self.trunk, .06, .24)))
        top = np.maximum(top, (bottom + 11) * step(self.high, .17, .05) * ~self.arm)
        if self.outfit == "tracksuit":
            bottom *= 1 - .58 * step(self.leg, 1.21, 1.95)
        if self.outfit == "sweater":
            top += 7 * step(self.end, .025, .09)
        if self.outfit == "hoodie":
            # A folded hood tapering to a rounded point between the shoulders.
            x, y, _ = self.rest.T
            reach = self.trunk + 12 * x*x
            top += (48 if self.level >= 3 else 9) * step(y, .015, .082) * step(reach, .63, .43) * step(self.trunk, -.06, .05)
            top += 12 * step(self.end, .025, .09)
            top -= self.arm * 20 * step(self.end, .09, .035)
        return top, bottom

    def folds(self, v, seed):
        """Long folds hang down. Shorter diagonal folds gather inside a bent joint."""
        s = np.where(self.arm, self.sleeve, self.leg)
        x, _, z = self.rest.T
        angle = np.where(self.arm | (self.high < -.06), self.phase, np.arctan2(x, -self.rest[:, 1]))
        phase = seed % 113 * 2.4 + angle * 5 + z * 9
        long = np.sin(phase + .8 * np.sin(17 * z + x * 12)) + .48 * np.cos(phase * 2 + z * 12)
        # Measure compression against the unbent length along a limb.
        i, j, _ = self.faces.T
        dist = lambda p: np.linalg.norm(p[i] - p[j], axis=1)
        short = np.clip(1 - dist(v) / np.maximum(dist(self.rest), .001), 0, .6)
        bend = np.bincount(i, short, len(v)) / np.maximum(np.bincount(i, minlength=len(v)), 1)
        gather = np.exp(-((s - 1) / .27) ** 2) + .6 * step(s, 1.65, 1.93)
        body, sleeve, leg = FOLDS[self.fit]
        amplitude = np.where(self.arm, sleeve, np.where(self.high > -.025, body, leg))
        crease = gather * np.sin(39 * s + 2 * np.sin(phase * .4))
        return amplitude * (.85 * long + (.75 + 6 * bend) * crease)

    def _straight(self, v, pants):
        """Bridge a straight knee from the lower thigh to the shin."""
        for side in (-1, 1):
            leg = ~self.arm & (side * self.rest[:, 0] > 0)
            rings = [leg & (abs(self.leg - t) < .085) for t in (.51, 1., 1.61)]
            if not all(r.any() for r in rings):
                continue
            a, b, c = [(v[r].min(0) + v[r].max(0)) / 2 for r in rings]
            straight = step(unit(b - a) @ unit(c - b), .82, .98)
            if not straight:
                continue
            axis = unit(c - a)

            def radial(p):
                return p - a - ((p - a) @ axis)[:, None] * axis
            radii = [np.median(np.linalg.norm(radial(pants[r]), axis=1)) for r in rings[::2]]
            at = leg & (self.leg > .48) & (self.leg < 1.66)
            t = self.leg[at]
            across = radial(pants[at])
            radius = np.interp(t, [.51, 1.61], radii)
            weight = straight * step(t, .48, .87) * step(t, 1.66, 1.25)
            pants[at] += (.80 * weight)[:, None] * (radius[:, None] * unit(across) - across)

    def bridge(self, v, cloth, amount, seed):
        """Span the bust and let the front fall from it, even on a turned chest."""
        x, y, z = self.rest.T
        t = self.trunk
        here = (~self.arm) & (t > .04) & (t < 1.25) & (abs(x) < .21)
        a, b = self.rest[here], v[here]
        u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        back = (u @ vt)[1]
        # In horizontal slices fit a rounded front through the two high points.
        # The lower slices may slope back only a little.
        side = step(abs(x), .178, .096)
        front = step(-y, .030, .082) * side * step(t, .12, .33) * step(t, 1.14, .94) * ~self.arm
        axis = np.arange(.16, 1.26, .085)
        depth = (v - b.mean(0)) @ back
        index = np.clip(np.rint((t - axis[0]) / .085).astype(int), 0, len(axis) - 1)
        curve = np.full(len(axis), np.inf)
        np.minimum.at(curve, index[here], depth[here])
        good = np.isfinite(curve)
        curve = np.interp(axis, axis[good], curve[good])
        curve = np.minimum.accumulate(curve - .058 * axis) + .058 * axis
        curve = np.convolve(np.pad(curve, 1, mode="edge"), [.25, .5, .25], "valid")
        target = np.interp(t, axis, curve) + 1.15 * x*x - .022 - amount
        crease = np.sin(74 * x + 9 * z + seed + 1.1 * np.cos(21 * x - 12 * z))
        target += .0018 * FOLDS[self.fit][0] * crease * step(t, .28, .74)
        # Do not copy the downward normals of the underside of the bust.
        hanging = v + (target - depth)[:, None] * back
        cloth += front[:, None] * (hanging - cloth)

    def collar(self, shirt, color):
        """Roll a stand down into two points. Follow the seam around the neck."""
        x, y, _ = self.rest.T
        use = (abs(self.neck) < .019) & (self.trunk < .14) & (abs(x) < .115)
        angle = np.arctan2(x[use], -y[use])
        t = np.linspace(.085, 2 * np.pi - .085, 64 if self.level == 0 else 32)
        if not self.buttoned:
            t = np.linspace(0, 2 * np.pi, 96 if self.level == 0 else 48)
        log = 28 * np.cos(t[:, None] - angle) - (self.neck[use] / .008)**2
        weight = np.exp(log - log.max(1, keepdims=True))
        seam = weight @ shirt[use] / weight.sum(1, keepdims=True)
        tangent = unit(np.gradient(seam, axis=0))
        if not self.buttoned:
            tangent[[0, -1]] = unit(seam[1] - seam[-2])
        out = unit(np.cross(tangent, [0, 0, 1]))
        front = step(np.cos(t), .6, 1)[:, None]
        point = step(np.cos(t), .80, 1)[:, None] ** 2
        up = np.array([0, 0, 1])
        roll = seam + (.019 * front - .013) * out + .031 * up
        toe = seam + out * (.017 + .011 * front) - up * (.004 + .051 * point)
        toe[:, 0] += np.sign(np.sin(t)) * .026 * point[:, 0]
        grid = np.array([seam + .002 * out - .009 * up, roll - .004 * out, roll,
                         .5 * (roll + toe) + .003 * out, toe, toe - .003 * out,
                         seam - .012 * up])
        if not self.buttoned:
            # Round rib binding on the cut, turned in at the neck.
            down = unit(np.cross(tangent, out))
            direction = unit(.85 * out + down)
            ridge = seam + .0035 * out + .002 * up
            if self.outfit == "hoodie":
                ridge += (.015 + .042 * (1 - front)) * up + .014 * out
            grid = np.array([ridge - .012 * out - .007 * up, ridge - .002 * direction,
                             ridge, ridge + .011 * direction, ridge + .013 * direction - .006 * out - .004 * up])
            if self.outfit in ("tracksuit", "hoodie"):
                if self.outfit == "tracksuit":
                    ridge += .056 * up - .005 * out
                grid = np.array([seam - .006 * up, ridge, ridge - .008 * out, seam - .006 * out])
        i = np.arange(grid.shape[0] * len(t)).reshape(grid.shape[:2])[:-1, :-1].ravel()
        j = i + len(t)
        f = np.stack([i, j, i + 1, i + 1, j, j + 1], 1).reshape(-1, 3)
        if self.buttoned:
            # Join the two ends of the stand under the folded collar.
            a = len(t)
            f = np.vstack([f, [[a - 1, 0, a], [a - 1, a, 2 * a - 1]]])
        v = grid.reshape(-1, 3)
        tone = np.ones(len(grid))
        tone[[0, -1]] = .69
        if not self.buttoned:
            tone *= .82
        return v, f, np.repeat(tone, len(t))[:, None] * color

    def buttons(self, shirt, color):
        """Small dark rims and pale centres down the closed front."""
        x, y, _ = self.rest.T
        use = (abs(x) < .04) & (y < -.05) & (self.top > 0)
        t = np.linspace(.14, .70 if self.skirt else .97, 6)
        d = (x[use] / .021)**2 + ((t[:, None] - self.trunk[use]) / .048)**2
        weights = np.exp(d.min(1, keepdims=True) - d)
        c = weights @ shirt[use] / weights.sum(1, keepdims=True)
        up = -unit(np.gradient(c, axis=0))
        out = unit(np.cross([1, 0, 0], up))
        angle = np.arange(12) * np.pi / 6
        ring = np.cos(angle)[:, None] * [1, 0, 0] + np.sin(angle)[None, :, None] * up[:, None]
        v = np.concatenate([c[:, None] + .006 * out[:, None], c[:, None] + .0056 * ring + .002 * out[:, None]], 1)
        i = np.arange(len(c))[:, None] * 13
        j = i + np.arange(12) + 1
        f = np.stack([np.broadcast_to(i, j.shape), j, np.roll(j, -1, axis=1)], 2)
        tone = np.tile([1., *([.38] * 12)], len(c))
        return v.reshape(-1, 3), f.reshape(-1, 3), tone[:, None] * color

    def midi(self, v, shirt, dyes, seed, seated):
        """Hang one tube from the waist. Each ring clears the span of both legs,
        even where one knee has come forward. Gather the shirt inside the band."""
        level = self.level
        count = (96, 64, 40, 24, 16)[level]
        t = np.arange(count) * (2 * np.pi / count)
        radial = np.stack([np.sin(t), -np.cos(t)], 1)
        trunk = ~self.arm
        waist = self.waist
        hip = v[trunk & (abs(self.high) < .045)]
        band = v[trunk & (abs(self.high - waist) < .035)]
        calf = v[trunk & (abs(self.leg - 1.43) < .12)]
        knee = v[trunk & (abs(self.leg - 1) < .12)]

        def box(points):
            return (points.min(0) + points.max(0)) / 2
        a, b, c, d = map(box, (band, hip, knee, calf))
        # At the two smallest levels the same rest mesh serves many bodies.
        # Measure the width again on the posed one.
        def radius(points, centre):
            support = ((points[:, :2] - centre[:2]) @ radial.T).max(0)
            return (support / np.maximum(.01, radial @ radial.T)).min(1)

        belt = radius(band, a) + .012
        seat = np.maximum(radius(hip, b) + .020, belt + .004)
        swing = .055 if self.outfit == "shirt_dress" else .043
        if not seated:
            # Project the stride out to the hem. Let the cloth bridge a bent
            # knee in one sweep instead of following the shin back in.
            shins = v[trunk & (abs(v[:, 2] - d[2]) < .056)]
            if not len(shins):
                shins = calf
            d[:2] = .4 * b[:2] + .6 * box(shins)[:2]
            hem = np.maximum(seat + swing, radius(shins, d) + .055)
            c = .32 * b + .68 * d
            lower = np.maximum(.32 * seat + .68 * hem, radius(knee, c) + .034)
        else:
            hem = np.maximum(seat + swing, radius(calf, d) + .037)
            lower = np.maximum((seat + hem) * .5, radius(knee, c) + .025)
        # Fade the folds at the band and let the dips alternate along the hem.
        s = np.linspace(0, 1, (36, 24, 14, 10, 7)[level])
        z = np.r_[0., .19, .73, 1.]
        path = np.stack([np.interp(s, z, row) for row in np.array([a, b, c, d]).T], 1)
        path[:, 2] = np.linspace(a[2], d[2], len(s))
        size = np.stack([np.interp(s, z, row) for row in np.array([belt, seat, lower, hem]).T], 1)
        for _ in range(3):
            size[1:-1] = .5 * size[1:-1] + .25 * (size[:-2] + size[2:])
        phase = 9 * t + .76 * np.sin(4 * t + seed) + s[:, None] * .8
        size += (.003 + .016 * s[:, None]) * (np.sin(phase) + .4 * np.sin(phase * 2. + seed))
        grid = path[:, None, :] + size[:, :, None] * np.c_[radial, np.zeros(count)]
        grid[:, :, 2] += .008 * s[:, None] * np.cos(5 * t + seed)
        if not seated:
            # The same length of cloth has to reach over a calf in mid-stride.
            run = grid[-1, :, :2] - grid[0, :, :2]
            lift = np.sum(run**2, axis=1) / max(.4, 2 * (a[2] - d[2]))
            grid[:, :, 2] += s[:, None]**3 * np.minimum(lift, .090)
        if seated:
            # Over the lap, turn the vertical panels towards the knees.
            bend = step(s, 0., .35) * step(s, 1., .58)
            grid[:, :, 1] += bend[:, None] * np.cos(t) * .095
            grid[:, :, 2] += bend[:, None] * np.cos(t) * .130
            grid[:, :, 2] = np.maximum(grid[:, :, 2], v[self.seat, 2].min())

        ids = np.flatnonzero(trunk & (self.high > waist - .065) & (self.high < waist + .105))
        xy = shirt[ids, :2] - a[:2]
        angle = np.arctan2(xy[:, 0], -xy[:, 1])
        r = np.interp(angle, t, belt, period=2 * np.pi)
        height = self.high[ids] - waist
        target = a + np.c_[unit(xy) * (r - .003 + .014 * step(height, .005, .035))[:, None], height]
        shirt[ids] += step(height, .10, .005)[:, None] * (target - shirt[ids])
        # The upper edge sits outside both tucked tails and the first row of gathers.
        rim = a + np.c_[radial * (belt[:, None] + .006), np.zeros(count)]
        inset = a + np.c_[radial * (belt[:, None] - .008), np.zeros(count)]
        band = np.array([inset, rim, rim, rim, rim]) + np.array([.012, .012, .009, -.022, -.024])[:, None, None] * [0, 0, 1]
        grid = np.concatenate([band, grid[2:]])
        dye = np.broadcast_to(dyes["trousers"], grid.shape).copy()
        dye[:5] = dyes.get("belt", .82 * np.asarray(dyes["trousers"]))
        i = np.arange(len(grid) * count).reshape(-1, count)[:-1]
        j = np.roll(i, -1, 1)
        f = np.stack([i, i + count, j, j, i + count, j + count], -1)
        return grid.reshape(-1, 3), f.reshape(-1, 3), dye.reshape(-1, 3)

    def dress(self, posed, dyes, seed):
        """Skin to omit and the new points, triangles and linear RGB."""
        rows, faces, level = self.rows, self.faces, self.level
        v = np.asarray(posed[rows], float)
        n = _normal(v, faces)
        if level >= 3 and not self.skirt:
            top = np.where(self.outer[:, None], dyes.get("jacket", dyes["top"]), dyes["top"])
            color = np.where(self.upper[:, None], top, dyes["trousers"])
            points = v + n * self.lift[:, None]
            points[:, 2] -= self.drop
            if self.wide:
                self._straight(v, points)
            return self.cover > 0, points, None, color

        top, bottom = self.ease(seed)
        wide, coat = self.wide, self.outfit == "suit"
        covered = np.zeros(len(posed), bool)
        covered[rows] = self.cover > 0
        fold = self.folds(v, seed) if level < 2 else np.zeros(len(v))
        # A hand resting on the hip or thigh presses the cloth flat there.
        pressure = np.zeros(len(v))
        for hand in self.hands:
            if len(hand):
                delta = v - posed[hand].mean(0)
                pressure = np.maximum(pressure, step(np.einsum("ij,ij->i", delta, delta), .010, .001))
        free = (1 - .91 * pressure * ~self.arm)[:, None]
        # Fold the skirt up where it meets a seat.
        thigh = (~self.arm) & (self.leg > .37) & (self.leg < .7)
        seated = v[thigh, 2].mean() > v[self.seat, 2].mean() - .13
        times = (5, 2, 1, 0, 0)[level]

        def fall(mm):
            return v + n * (.001 * mm[:, None])

        if self.skirt:
            pants = v
        else:
            bottom *= step(self.high, .025, -.054)
            pants = _smooth(fall(bottom), self.lower, times)
            pants += n * (.001 * fold[:, None])
            if wide:
                self._straight(v, pants)
            pants = v + free * (pants - v)
            if self.outfit not in ("athletic", "tracksuit"):
                # Carry the opening past the ankle, never around the toes.
                pants[:, 2] -= (.067 if wide else .051) * step(self.leg, 1.72, 1.96)
            pieces = [_piece(pants, self.lower, self.bottom, dyes["trousers"], v - .002 * n)]
        shirt = fall(top if not coat else np.minimum(top * .60, 17))
        hem = step(self.high, .035, -.04) * ~self.arm
        self.bridge(v, shirt, .015 if wide else 0, seed)
        if wide:
            shirt += hem[:, None] * (n * .019 - [0, 0, .044])
        shirt = _smooth(shirt, self.upper, times)
        fold = fold * np.where(self.arm | (self.high < 0), 1., .28)
        cloth_fold = n * (.001 * fold * step(self.neck, .02, .10))[:, None]
        shirt = v + free * (shirt + cloth_fold - v)
        if self.skirt:
            pieces = [self.midi(v, shirt, dyes, seed, seated)]
        turn = np.where((hem > .5)[:, None], pants, v - .002 * n)
        pieces.append(_piece(shirt, self.upper, self.top, dyes["top"], turn))
        if coat:
            jacket = fall(np.maximum(top, 12 + 12 * step(self.trunk, .01, .20)))
            self.bridge(v, jacket, .024, seed)
            flap = step(self.high, .07, -.018) * ~self.arm
            jacket += flap[:, None] * (n * .013 - [0, 0, .091])
            cut = np.minimum.reduce([self.top, self.gap, self.end - .018])
            jacket = v + free * (_smooth(jacket, self.upper, times) + cloth_fold - v)
            pieces.append(_piece(jacket, self.upper, cut, dyes["jacket"], shirt - .002 * n))
            width = np.interp(self.trunk, [.04, .145, .157, .19, .73], [.025, .048, .022, .069, .003])
            lapel = np.minimum.reduce([cut, width - self.gap, .47 * (.74 - self.trunk), -self.rest[:, 1] - .046])
            pieces.append(_piece(jacket + .008 * n, self.upper, lapel, np.array(dyes["jacket"]) * 1.4, jacket))
        if self.outfit == "hoodie":
            # Turn the hood over at its two edges. A small hollow follows the centre seam.
            x, y, _ = self.rest.T
            h = self.trunk
            width = .090 + .061 * np.sin(5.4 * h) - .045 * step(h, .33, .59)
            cut = np.minimum.reduce([self.top, width - abs(x), y - .016, .47 * (.58 - h) - .73 * abs(x)])
            roll = .022 + .027 * np.sin(21 * x + .4 * np.sin(7 * h))**2
            hood = shirt + n * (roll * step(h, 0., .15) * step(h, .60, .35))[:, None]
            pieces.append(_piece(hood, self.upper, cut, dyes["top"], shirt))
            if level < 2:
                width = np.interp(h, [.66, .93], [.095, .175])
                pocket = np.minimum.reduce([self.top, width - abs(x), -y - .045, .4 * (h - .66), .4 * (.99 - h)])
                pieces.append(_piece(shirt + .009 * n, self.upper, pocket, dyes["top"], shirt))
        if level < 2:
            pieces.append(self.collar(shirt, dyes["top"]))
            if self.outfit in ("sweater", "hoodie", "tracksuit"):
                band = np.minimum(self.top, np.where(self.arm, .058, .055) - self.top)
                band = np.minimum(band, np.where(self.arm | (self.high < .04), 1., -1.))
                pieces.append(_piece(shirt + .003 * n, self.upper, band, np.array(dyes["top"]) * .84, shirt))
            if self.outfit == "tracksuit":
                zipline = np.minimum.reduce([self.top, .008 - abs(self.rest[:, 0]), -.05 - self.rest[:, 1]])
                pieces.append(_piece(shirt + .002 * n, self.upper, zipline, np.array(dyes["top"]) * .52, shirt))
            if self.buttoned:
                if level == 0:
                    placket = np.minimum.reduce([self.top, .018 - abs(self.rest[:, 0]), -.05 - self.rest[:, 1]])
                    pieces.append(_piece(shirt + .0015 * n, self.upper, placket, np.array(dyes["top"]) * .96, shirt))
                pieces.append(self.buttons(shirt, dyes["top"]))
                band = np.minimum(self.top, .051 - self.end)
                pieces.append(_piece(shirt + .003 * n, self.upper, band, np.array(dyes["top"]) * .88, shirt))
        if seated:
            floor = v[self.seat, 2].min()
            for points, _, _ in pieces[1:]:
                points[:, 2] = np.maximum(points[:, 2], floor)
            legs = pieces[0][0]
            legs[:, 2] = np.maximum(legs[:, 2], posed[:, 2].min())
        points, triangles, colors = zip(*pieces)
        starts = np.cumsum([0] + [len(p) for p in points[:-1]])
        return covered, np.concatenate(points), np.concatenate([f + k for k, f in zip(starts, triangles)]).astype(np.int32), np.concatenate(colors)
