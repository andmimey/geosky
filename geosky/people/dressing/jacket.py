"""A standing jacket blocked on the draped shirt and trousers. All distances in metres."""
import numpy as np
from .geometry import Points
from .finish import _unit, _sheet, _button


def _ease(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def _seam(f, name):
    k = f.d[f.g + "_seam_names"].tolist().index(name)
    return f.new[f.d[f.g + "_ties"][f.d[f.g + "_seam"] == k, 0]]


def _press(v, tri, fixed, times):
    """Iron out small folds, keeping the edges in place."""
    a, b, c = tri.T
    i, j = np.r_[a, b, c], np.r_[b, c, a]
    active = ~fixed[i]
    i, j = i[active], j[active]
    weight = 0.65 * ~fixed / np.maximum(np.bincount(i, minlength=len(v)), 1)
    stay = np.where(fixed, 1., 0.35)
    out = v.T.copy()
    for q in out:
        for _ in range(times):
            q[:] = stay * q + weight * np.bincount(i, q[j], len(v))
    return out.T


def _skirt(p, seat):
    """Hang straight from the fullest part of the seat. Bridge the gap between the legs."""
    centre = (seat.min(0) + seat.max(0))[:2] / 2
    angles = np.linspace(-np.pi, np.pi, 96, endpoint=False)
    direction = np.stack([np.sin(angles), -np.cos(angles)], 1)
    reach = ((seat[:, :2] - centre) @ direction.T).max(0) + 0.009
    radius = (reach / np.maximum(0.1, direction @ direction.T)).min(1)
    for _ in range(3):
        radius = (np.roll(radius, 1) + 2 * radius + np.roll(radius, -1)) / 4
    x, y = (p[:, :2] - centre).T
    r = np.interp(np.arctan2(x, -y), angles, radius, period=2 * np.pi)
    p[:, :2] = centre + r[:, None] * _unit(np.c_[x, y])


def _face(points, tri=None):
    """Sample the frontmost cloth on a 2 mm grid, even where a fold doubles back."""
    origin = points.min(0)[::2] - 0.03
    cell = 0.002
    xz = (points[:, ::2] - origin) / cell
    depth = np.full(tuple(np.ceil(xz.max(0)).astype(int) + 2), np.inf)
    if tri is None:
        i, j = np.rint(xz).astype(int).T
        depth[i, j] = points[:, 1]
    else:
        # Sample each triangle at the grid points in its bounding box.
        corners = xz[tri]
        lo = np.ceil(corners.min(1)).astype(int)
        size = np.floor(corners.max(1)).astype(int) - lo + 1
        count = size.prod(1)
        k = np.repeat(np.arange(len(tri)), count)
        offset = np.arange(len(k)) - (count.cumsum() - count)[k]
        i, j = lo[k].T + np.array(divmod(offset, size[k, 1]))
        a, b, c = corners[k].transpose(1, 0, 2)
        x, y = (b - a).T
        u, v = (c - a).T
        r, t = np.array([i, j]) - a.T
        det = x * v - y * u
        det[abs(det) < 1e-10] = np.nan
        s, t = (r * v - t * u) / det, (x * t - y * r) / det
        inside = (s >= 0) & (t >= 0) & (s + t <= 1)
        a, b, c = points[tri[k], 1].T
        np.minimum.at(depth, (i[inside], j[inside]), (a + s * (b - a) + t * (c - a))[inside])
    for rows in (depth.T, depth):
        for row in rows:
            good = np.flatnonzero(np.isfinite(row))
            if len(good):
                row[:] = np.interp(np.arange(len(row)), good, row[good])

    def at(x, z, lift=0):
        x, z = np.broadcast_arrays(x, z)
        u, v = (x - origin[0]) / cell, (z - origin[1]) / cell
        i, j = np.clip(u.astype(int), 0, depth.shape[0] - 2), np.clip(v.astype(int), 0, depth.shape[1] - 2)
        a, b = u - i, v - j
        y = sum(depth[i + k, j + l] * s * t for k, s in enumerate((1 - a, a)) for l, t in enumerate((1 - b, b)))
        return np.stack([x, y - lift, z], -1)
    return at


def _panel(name, grid, side):
    """Keep the outside facing out when the pattern is turned over."""
    name, v, tri = _sheet(name, grid)
    return name, v, tri if side > 0 else tri[:, ::-1].copy()


def _stud(p, n, size):
    _, v, t = _button(p, n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
    return "horn", p + size / 0.011 * (v - p), t


def _shoulders(v, f):
    """Build up a broad shoulder to the joint, then round the sleeve head over the pad."""
    from geosky.people import Model
    model = Model()
    skin, joints = model(f.d["identity"], None, f.d["rotations"])
    shift = np.median(f.d["body_v"][:, 0] - skin[:, 0])
    for tag, side in (("L", 1), ("R", -1)):
        shoulder = v[_seam(f, "shoulder " + tag)]
        tip = shoulder[np.argmax(side * shoulder[:, 0])]
        span = np.ptp(shoulder[:, 0])
        broad = _ease((span - 0.105) / 0.020)
        if not broad:
            continue
        dx, dy, dz = (v - tip).T
        reach = np.clip(1 + side * dx / (0.62 * span), 0, 1)
        head = broad * _ease(1 + dz / 0.115) * _ease(1 - (dy / 0.12) ** 2)
        # On a full arm the shirt seam may have slipped down the sleeve.
        # Bring it back up the slope to the shoulder joint.
        joint = joints[model.J["left_arm" if side > 0 else "right_arm"], 0] + shift
        over = side * (tip[0] - joint)
        back = np.clip(over - 0.005, 0, 0.020)
        line = shoulder[np.argsort(side * shoulder[:, 0])]
        rise = np.interp(side * tip[0] - back, side * line[:, 0], line[:, 2]) - tip[2]
        v[:, 0] -= side * back * reach * head
        pad = 0.023 - 0.013 * _ease((over - 0.025) / 0.020)
        v[:, 2] += (pad + 0.65 * rise) * reach ** 2 * head
        join = 0.0018 * head * reach * np.exp(-(f.seam_d / 0.004) ** 2)
        v -= join[:, None] * f.n


class Jacket:
    def __init__(self, shirt, trousers, trim):
        f = shirt
        self.shirt = f
        self.fall = next(v for name, v, t in trim if name == "fall").reshape(-1, 121, 3)
        self.neck = self.fall[0].mean(0)
        rise = trousers.v[_seam(trousers, "front rise")]
        # A long block would otherwise hang below the seat.
        hem = rise[:, 2].min() + 0.012
        self.hem = hem = hem + 0.025 * _ease((self.neck[2] - hem - 0.67) / 0.05)
        self.waist = waist = trousers.v[:, 2].max() + 0.025
        self.middle = rise[0, 0]
        piece = np.repeat(f.piece[f.flat_tri[:, 0]], 4 ** f.rounds)
        torso = np.zeros(len(f.v), bool)
        torso[f.tri[piece < 2]] = True
        # The pad grows towards the sleeve head. Keep the neck seam low under the collar.
        x, _, z = (f.v - self.neck).T
        pad = _ease((abs(x) - 0.065) / 0.10) * _ease((z + 0.19) / 0.115)
        v = f.v + (0.010 + 0.006 * abs(f.n[:, 1]))[:, None] * f.n
        v[:, 2] += pad * 0.022
        v[:, 0] -= np.sign(x) * 0.009 * pad * _ease((abs(x) - 0.16) / 0.065)
        # At the inside elbow and underarm keep the fit the solver found.
        room = np.empty(len(v))
        for mask in (torso, ~torso):
            other = Points(f.v[~mask])
            for ids in np.array_split(np.flatnonzero(mask), 1 + mask.sum() // 1500):
                room[ids] = other.query(f.v[ids], distance_upper_bound=0.045)[0]
        free = _ease((room - 0.009) / 0.035)
        free = np.maximum(free, _ease((z + 0.17) / 0.08))
        v = f.v + free[:, None] * (_press(v, f.tri, f.hem_d < 0.0001, 36) - f.v)
        self.cuffs = []
        seam = f.seam_d.copy()
        for k in (2, 3):
            ids = np.unique(f.tri[piece == k])
            rim = ids[f.hem_d[ids] < 0.0001]
            wrist = f.v[rim].mean(0)
            axis = np.linalg.svd(f.v[rim] - wrist, full_matrices=False)[2][-1]
            axis *= np.sign(axis[2])
            h = (f.v[ids] - wrist) @ axis
            v[ids] += (0.010 - (v[ids] - f.v[ids]) @ axis)[:, None] * _ease(1 - h / 0.10)[:, None] * axis
            # Divide the sleeve into upper and under sleeve at the elbow seam.
            # The other join is the existing underarm seam.
            flat = f.uv[piece == k, :, 0]
            span = np.ptp(flat)
            line = flat.min() + (0.31 if k == 2 else 0.69) * span
            dist = abs(flat - line)
            np.minimum.at(seam, f.tri[piece == k], dist)
            v[ids] -= (0.0012 * (1 - pad[ids]) * free[ids] * np.exp(-(seam[ids] / 0.0025) ** 2))[:, None] * f.n[ids]
            self.cuffs.append((ids, wrist, axis))
        # Extend the lower edge in rings. Let the cloth swing out below the seat.
        bottom = torso & (f.hem_d < 1e-6) & (f.v[:, 2] < waist)
        ids = np.flatnonzero(bottom)
        edges = np.vstack([f.tri[:, [k, (k + 1) % 3]] for k in range(3)])
        edges = edges[bottom[edges].all(1)]
        seat = trousers.v[abs(trousers.v[:, 2] - hem - 0.075) < 0.089]
        end = v[ids].copy()
        end[:, 2] = hem
        _skirt(end, seat)
        layers = np.linspace(0, 1, 32)[1:, None, None]
        skirt = (1 - layers) * v[ids] + layers * end
        skirt[:, :, :2] += 0.007 * layers ** 3 * _unit(end[:, :2] - end[:, :2].mean(0))
        rings = np.vstack([ids, len(v) + np.arange(skirt.size // 3).reshape(len(layers), -1)])
        i, j = np.searchsorted(ids, edges).T
        joined = np.stack([rings[:-1, j], rings[:-1, i], rings[1:, i],
                           rings[:-1, j], rings[1:, i], rings[1:, j]], -1)
        tri = np.vstack([f.tri, joined.reshape(-1, 3)])
        back = f.v[edges, 1].mean(1) >= self.neck[1]
        panels = np.r_[piece, np.tile(np.repeat(back, 2), len(layers))]
        front = panels == 0
        v = np.vstack([v, skirt.reshape(-1, 3)])
        fixed = np.ones(len(v), bool)
        fixed[rings[:-1]] = False
        # Press through the waist join and over the sleeve head. Keep the
        # underarm and inside elbow clear, and leave the cuffs and hem alone.
        v = _press(v, tri, fixed, 7)
        weight = np.maximum(pad, torso * _ease((-z - 0.04) / 0.09)) * _ease(free / 0.75)
        weight = np.r_[weight, np.repeat((1 - _ease(layers.ravel())) ** 2, len(ids))]
        v += weight[:, None] * (_press(v, tri, weight == 0, 95) - v)
        # Canvas bridges the hollow below the chest.
        depth = self.neck[1] - v[:, 1]
        canvas = weight * _ease((depth - 0.02) / 0.055) * _ease((self.neck[2] - v[:, 2] - 0.09) / 0.09)
        v += canvas[:, None] * (_press(v, tri, canvas == 0, 185) - v)
        # Restore the room taken up by pressing around the bust.
        v[:, :2] += 0.006 * canvas[:, None] * _unit(v[:, :2] - self.neck[:2])
        _shoulders(v[:len(f.v)], f)
        self.v = v
        self.tri = tri
        self.seam_d = np.r_[seam, np.tile(seam[ids], len(layers))]
        self.hem_d = np.r_[np.where(torso, 1., f.hem_d), skirt[:, :, 2].ravel() - hem]
        self.face = _face(v, tri[front])
        self.back = _face(v, tri[panels == 1])
        # Keep a strip of undercloth behind every opening.
        self.show = (piece == 0) & (self.opening(f.v)[f.tri].max(1) > -0.042) & (f.v[f.tri, 2].max(1) > waist - 0.025)
        self.show |= (piece >= 2) & (f.hem_d[f.tri].min(1) < 0.029)
        self.show |= (piece < 2) & (f.hem_d[f.tri].min(1) < 0.035) & (f.v[f.tri, 2].max(1) > self.neck[2] - 0.10)
        self.keep = ~front | (self.opening(v)[tri].mean(1) < -0.006)
        tv = trousers.v[trousers.tri]
        low = tv[:, :, 2].min(1)
        fly = (tv[:, :, 1].mean(1) < self.neck[1]) & (abs(tv[:, :, 0].mean(1) - self.middle) < 0.095)
        self.legs = (low < hem + 0.015) | (fly & (low < waist - 0.04))

    def pattern(self):
        """Keep the grain of the shirt block above the seat."""
        return np.concatenate([self.shirt.uv, self.v[self.tri[len(self.shirt.tri):]][:, :, ::2]])[self.keep]

    def visible(self, trim):
        """Leave the collar, the top of the placket and the buttons in the V."""
        for name, v, tri in trim:
            if name not in ("stand", "fall", "stitch"):
                inside = (self.opening(v) > -0.006) & (v[:, 2] > self.waist + 0.020) & (v[:, 1] < self.neck[1])
                tri = tri[inside[tri].any(1)]
            if len(tri):
                yield name, v, tri

    def centre(self, z):
        return self.middle + (self.neck[0] - self.middle) * _ease((z - self.waist) / (self.neck[2] - self.waist))

    def width(self, z):
        above = np.maximum(0, z - self.waist) / (self.neck[2] - self.waist)
        below = np.maximum(0, self.waist - z) / (self.waist - self.hem)
        return 0.064 * above + 0.058 * below ** 4

    def opening(self, p):
        return self.width(p[:, 2]) - abs(p[:, 0] - self.centre(p[:, 2]))

    def pieces(self):
        yield "jacket", self.v, self.tri[self.keep]
        for side in (-1, 1):
            yield from self.fronts(side)
        for z in (self.waist, self.waist - 0.096):
            yield _stud(self.face(self.middle - self.width(z), z, 0.005), [0, -1, 0], 0.020)
        z = np.linspace(self.hem, self.hem + 0.18, 65)[:, None]
        u = np.linspace(0, 1, 9)
        overlap = _ease((self.hem + 0.18 - z) / 0.16)
        x = self.middle - 0.026 * u + 0.008 * overlap
        lift = 0.005 * (1 + overlap) * _ease((self.hem + 0.18 - z) / 0.02)
        yield _sheet("vent", self.back(x, z, 0.002 - (1 - u) ** 2 * lift))
        for ids, wrist, axis in self.cuffs:
            p = self.v[ids]
            out = _unit(np.array([np.sign(wrist[0] - self.middle), 1., 0.]))
            for h in (0.043, 0.058, 0.073):
                delta = p - wrist - h * axis
                r = p[np.argmin(np.linalg.norm(delta - 0.055 * out, axis=1))]
                yield _stud(r + 0.001 * out, out, 0.014)

    def fronts(self, side):
        z = np.linspace(self.hem, self.waist, 95)[:, None]
        u = np.linspace(0, 1, 9)
        edge = self.middle + side * self.width(z)
        yield _panel("front", self.face(edge + side * 0.017 * u, z, 0.001 + 0.003 * (1 - u)), side)
        # The gorge slopes down to the notch, 39 mm from the roll.
        high = self.neck[2] - 0.076
        z = np.linspace(self.waist, high, 101)[:, None]
        t = (z - self.waist) / (high - self.waist)
        u = np.linspace(0, 1, 25)
        x = self.centre(z) + side * (self.width(z) + (0.008 + 0.064 * t) * u)
        h = z - 0.030 * u * t
        lapel = self.facing(x, h)
        lapel[:, :, 1] -= 0.008 * np.exp(-u * 8) * (0.4 + 0.6 * t)
        yield _panel("lapel", self.roll(lapel, side), side)
        pockets = [(-0.082, 0.044, 0.081)]
        if side > 0:
            pockets.append((0.135, 0.016, 0.046))
        for height, width, length in pockets:
            u = np.linspace(0, 1, 35)
            x = self.centre(self.waist + height) + side * ((0.083 if height > 0 else 0.032) + u * length)
            z = self.waist + height + (0.013 if height > 0 else -0.009) * u - np.linspace(0, width, 12)[:, None]
            flap = self.facing(x, z)
            if height < 0:
                lip = flap[-1:] + np.array([[[0, 0.0006, -0.0015]], [[0, 0.002, -0.002]],
                                             [[0, 0.0034, -0.0015]], [[0, 0.004, 0]]])
                flap = np.vstack([flap, lip])
            yield _panel("pocket", flap, -side)
        # Keep the first part of the gorge common to collar and lapel.
        tip = lapel[-1, :21].copy()
        u = np.linspace(0, 1, 8)
        tip[13:] = self.facing(tip[13, 0] + side * 0.023 * u, tip[13, 2] + 0.0186 * u)
        a = self.fall[:, 60::side][:, :31]
        outward = _unit((a[0] - self.neck) * (1, 1, 0))
        inner = 0.74 * a[0] + 0.26 * a[-1] + 0.005 * outward
        outer = a[-1] + 0.024 * outward + [0, 0, -0.008]
        s = np.linspace(0, 1, 21)[:, None, None]
        band = inner + s * (outer - inner) + 0.006 * np.sin(np.pi * s) * outward
        t = np.linspace(0, 1, 31)[None, :, None]
        start = band[:, -1:]
        bend = start + [side * 0.012, -0.048, -0.009]
        end = (1 - t) ** 2 * start + 2 * t * (1 - t) * bend + t ** 2 * tip[:, None]
        collar = np.concatenate([band, end[:, 1:]], 1)
        lining = collar[:1] - np.array([0., 0., 0.008])
        lining[:, -30:] += t[:, 1:] * [side * 0.008, 0.021, 0.003]
        yield _panel("collar", np.concatenate([lining, collar]), side)

    def facing(self, x, z):
        """Allow for the slope of the chest and half the thickness of each cloth."""
        p = self.face(x, z)
        dx = self.face(x + 0.002, z)[..., 1] - self.face(x - 0.002, z)[..., 1]
        dz = self.face(x, z + 0.002)[..., 1] - self.face(x, z - 0.002)[..., 1]
        p[..., 1] -= 0.0046 * np.sqrt(1 + (dx / 0.004) ** 2 + (dz / 0.004) ** 2)
        return p

    @staticmethod
    def roll(lapel, side):
        """Turn the inner edge back to the shirt and round the free edge under."""
        turn = lapel[:, :1] + np.array([[side * 0.007, 0.036, 0], [0, 0.007, 0], [0, 0.002, 0]])
        rim = lapel[:, -1:] + np.array([[side * 0.0015, 0.0006, 0], [side * 0.002, 0.002, 0],
                                        [side * 0.0015, 0.0034, 0], [0, 0.004, 0]])
        return np.concatenate([turn, lapel, rim], 1)
