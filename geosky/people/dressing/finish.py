"""From solved pieces to a garment to look at: seams closed, distances to seams and hems, stitching threads."""
import numpy as np


def _edges(tri):
    return np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)


def _smooth(c, closed, passes):
    """A curve without its small bends (Taubin: it does not shrink); an open one keeps its ends."""
    for _ in range(passes):
        for k in (0.50, -0.52):
            way = 0.5 * (np.roll(c, 1, 0) + np.roll(c, -1, 0)) - c
            if not closed:
                way[[0, -1]] = 0
            c = c + k * way
    return c


class Finished:
    def __init__(self, d, g, body=None, clearance=0.0022, rounds=0, folds=1.0):
        """``rounds``: how often every triangle is cut into four, with the surface and its seams made round on the way."""
        v, tri, uv, ties = (d[f"{g}_{k}"] for k in ("v", "tri", "uv", "ties"))
        self.d, self.g = d, g
        self.style = str(d.get(g + "_style", g))
        self.folds = folds
        self.oxford = self.style == "shirt" and not d.get("jacket")
        seed = int(abs(float(np.ravel(d.get("identity", [0]))[0])) * 1e6)
        self.belt = False
        self.turnups = seed % 2 == 0 and not d.get("jacket")
        self.turn = np.random.default_rng(seed).uniform(0, np.pi / 2, 17)
        self.chest_band = self.turn[1] < np.pi / 4
        n = len(v)
        root = np.arange(n)
        for _ in range(8):                                            # vertices sewn together become one
            for a, b in (ties.T, ties.T[::-1]):
                np.minimum.at(root, a, root[b])
            root = root[root]
        keep, new = np.unique(root, return_inverse=True)
        count = np.bincount(new)
        self.v = np.stack([np.bincount(new, v[:, k]) / count for k in range(3)], axis=1)
        self.new = new
        self.moved = np.zeros(len(keep))
        self.curves = []
        self.patterns = {}             # grain of the facings, keyed by the vertex array
        self.grain = {}
        self.patch_fade = {}
        self.patch_edge = {}
        self._even(new, ties, d[f"{g}_seam"], [str(x) for x in d[f"{g}_seam_names"]], new[tri])      # the collar's seam buckles from vertex to vertex in the solver
        t = new[tri]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        self.tri, self.flat_tri = t[ok], tri[ok]
        self.uv = uv[self.flat_tri]
        piece = d[f"{g}_piece"]
        border = d[f"{g}_border"]
        sewn = np.zeros(n, bool); sewn[ties.ravel()] = True
        self.piece, self.flat, self.names = piece, uv, [str(x) for x in d[f"{g}_piece_names"]]
        seam_d, hem_d = np.full(n, 1.0), np.full(n, 1.0)
        for k in range(len(self.names)):
            at = np.flatnonzero(piece == k)
            s = at[sewn[at]]
            h = at[border[at] & ~sewn[at]]
            for src, out in ((s, seam_d), (h, hem_d)):
                if len(src):
                    out[at] = np.minimum(out[at], np.linalg.norm(uv[at][:, None] - uv[src][None], axis=2).min(axis=1))
        self.seam_flat, self.hem_flat = seam_d, hem_d
        self.rounds = 0
        self.seam_d = np.full(len(keep), 9.0); np.minimum.at(self.seam_d, new, seam_d)
        self.hem_d = np.full(len(keep), 9.0); np.minimum.at(self.hem_d, new, hem_d)
        self.buttoned = self.style in ("shirt", "shirt_dress")
        self.corners = self.uv.copy()                                 # of the triangles before they are cut
        if g == "trousers" and str(d.get("shoes", "")) and str(d.get("trousers_style")) in ("tailored", "trousers") and "seat_v" not in d and "walking" not in d:
            self._hems(d["body_v"][:, 2].min() - 0.001 * float(str(d["shoes"]).split()[1]))
        if self.style in ("sweater", "hoodie", "tracksuit"):
            self._cuffs()
        if self.buttoned:
            self.neck = _neckline(d)
            self._tails()
            self._waist()
            self._cuffs()
        for _ in range(rounds):
            self._cut()
        if rounds:                                                    # cutting an uneven mesh pulls a seam to and fro
            edges = _edges(self.tri)
            for at, closed in self.curves:
                self.v = self.v + self._along(at, _smooth(self.v[at], closed, 12 * 4 ** rounds) - self.v[at], edges, 2 ** (rounds + 1), 0.85)
            self._distances(sewn)
        self.info = dict(vertices=len(self.v), triangles=len(self.tri), merged=n - len(keep))
        self._normals()

        if self.g == "tee" and "trousers_v" in d and not d.get("jacket"):
            # Leave room over the belt loops and buttons, keeping the sleeves where they fell.
            torso = np.repeat(self.piece[self.flat_tri[:, 0]] < 2, 4 ** self.rounds)
            ids = np.unique(self.tri[torso])
            above = self.v[ids, 2] - d["trousers_v"][:, 2].max()
            lift = .0048 * np.clip((.090 - above) / .090, 0, 1)
            self.v[ids] += lift[:, None] * self.n[ids]
        if self.style == "shorts":
            self._running()
        if self.style == "tailored":
            self._press()
        if self.style == "trousers":
            self._denim()
        if rounds and self.style in ("shirt", "tailored", "trousers", "wide", "oversized") and not d.get("jacket"):
            pucker = self._pucker()

        if folds and rounds >= 2 and g in ("trousers", "tee"):
            self._folds(folds)
            if self.oxford:
                self.relief(self.v)
            self._normals()

        if self.style in ("sweater", "hoodie", "tracksuit") and rounds:
            self._draw_in()
        if self.style == "oversized" and "rotations" in d:
            from geosky.people import Model
            model = Model()
            skin, joints = model(d["identity"], None, d["rotations"])
            # The lumbar joint marks the high hip. Follow it when the body moves.
            crest = joints[model.J["spine_1"], 2] + np.median(d["body_v"][:, 2] - skin[:, 2])
            self._tails(crest - .054)
            self._normals()

        if rounds and self.style in ("wide", "trousers") and not d.get("jacket"):
            # Wait until the folds are drawn so their random stream stays the same.
            self.v -= pucker * np.clip(1 - self.seam_d / .012, 0, 1)[:, None]
            # Soften the last small kinks after puckering and raising the folds.
            # Do not take any of the room the drape left over the knee.
            move = np.zeros_like(self.v)
            for at, closed in self.curves:
                if not closed and np.ptp(self.v[at, 2]) > .30:
                    move[at] = _smooth(self.v[at], False, 80) - self.v[at]
            move -= np.minimum((move * self.n).sum(1), 0)[:, None] * self.n
            self.v += move
            self._normals()

    def _normals(self):
        nrm = np.zeros_like(self.v)
        fn = np.cross(self.v[self.tri[:, 1]] - self.v[self.tri[:, 0]], self.v[self.tri[:, 2]] - self.v[self.tri[:, 0]])
        for k in range(3):
            np.add.at(nrm, self.tri[:, k], fn)
        self.n = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)

    def tuck(self, trousers):
        """Draw the shirt into the actual sloping waist, leaving the sleeves alone."""
        band = np.isin(trousers.piece, [trousers.names.index("band " + side) for side in ("front", "back")])
        faces = np.repeat(band[trousers.flat_tri[:, 0]], 4 ** trousers.rounds)
        ids = np.unique(trousers.tri[faces])
        rim = trousers.v[ids[trousers.hem_d[ids] < .0001]]
        centre = rim[:, :2].mean(0)
        def polar(p):
            x, y = (p[:, :2] - centre).T
            return np.arctan2(x, -y), np.hypot(x, y)
        angles, radius = polar(rim)
        def ring(a, values):
            return np.interp(a, angles, values, period=2 * np.pi)
        def outside(p):
            a, r = polar(p)
            return (p[:, 2] > ring(a, rim[:, 2]) - .002) | (r > ring(a, radius) + .045)
        self.outside = outside
        torso = np.repeat(self.piece[self.flat_tri[:, 0]] < 2, 4 ** self.rounds)
        ids = np.unique(self.tri[torso])
        p = self.v[ids]
        a, r = polar(p)
        h = p[:, 2] - ring(a, rim[:, 2])
        # Let out the fullness in the first two centimetres. Vary the
        # depth and spacing of the gathers as they run up into the drape.
        t = np.clip(h / (.023 + .005 * np.sin(6 * a)), 0, 1)
        free = np.clip(h / .082, 0, 1)
        if trousers.style in ("dress_skirt", "skirt"):
            # The band can sit just below a full bust. Release the gathers sooner.
            free = np.clip(h / .034, 0, 1)
        free = free * free * (3 - 2 * free)
        folds = np.sin(14 * a + 1.7 * np.sin(5 * a + 8 * h)) + .62 * np.sin(23 * a - 12 * h)
        blouse = (.016 + .004 * folds) * (1 - (1 - t) ** 2)
        target = ring(a, radius) - .0015 * (1 - t) + blouse
        self.v[ids, :2] += ((target - r) * (1 - free))[:, None] * _unit(p[:, :2] - centre)
        show = np.zeros(len(self.v), bool)
        show[ids] = h > -.002
        self.show = ~torso | show[self.tri].any(1)
        self._normals()

    def _folds(self, strength):
        """Short creases across the direction in which a piece has shortened or bent."""
        rng = np.random.default_rng(721 + int(abs(self.turn[0]) * 1e6))
        # Gradients of position and normal per metre of pattern. Use the
        # original triangle spans, not the small edges left after subdivision.
        tri = self.new[self.flat_tri]
        a, b = (self.corners[:, 1:] - self.corners[:, :1]).transpose(1, 0, 2)
        det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        inv = np.stack([b, -a], 2)[:, ::-1] * np.array([1., -1.])[None, :, None]
        inv /= np.where(abs(det) > 1e-10, det, 1.)[:, None, None]
        def metric(p):
            gradient = inv @ (p[tri[:, 1:]] - p[tri[:, :1]])
            return gradient @ gradient.transpose(0, 2, 1)
        strain = np.eye(2) - metric(self.v) + .000045 * metric(self.n)
        xx, xy, yy = strain[:, 0, 0], strain[:, 0, 1], strain[:, 1, 1]
        squeeze = np.clip((xx + yy + np.hypot(xx - yy, 2 * xy)) / .38, 0, 1)
        angle = .5 * np.arctan2(2 * xy, xx - yy)
        pieces = self.piece[self.flat_tri[:, 0]]
        fine = np.repeat(pieces, 4 ** self.rounds)
        relief = np.zeros(len(self.v))
        wool = self.style == "tailored" or self.d.get("jacket", False)
        jersey = self.style in ("tee", "oversized", "tank", "shorts")
        jeans = self.style == "trousers"
        for k, name in enumerate(self.names):
            if name.startswith(("band", "rib")):
                continue
            ids, first = np.unique(self.tri[fine == k], return_index=True)
            uv = self.uv[fine == k].reshape(-1, 2)[first]
            order = uv[:, 0].argsort()
            x = uv[order, 0]
            at = np.flatnonzero(pieces == k)
            centres = self.corners[at].mean(1)
            h = (centres[:, 1] - uv[:, 1].min()) / max(.01, np.ptp(uv[:, 1]))
            back = name.startswith("back")
            if name.startswith("sleeve"):
                zone = np.exp(-((h - .46) / .14) ** 2)
            elif self.g == "tee":
                zone = .6 * np.exp(-((h - .31) / .15) ** 2)
            else:
                knee = np.exp(-((h - .43) / .085) ** 2) if back else 0
                lap = np.exp(-((h - .81) / .09) ** 2) if not back else 0
                zone = knee + lap + (.85 * np.exp(-((h - .075) / .07) ** 2) if jeans else 0)
            near = np.exp(-self.seam_d[tri[at]].mean(1) / .016)
            weight = np.minimum(1., .08 + .63 * squeeze[at] + .52 * zone + .24 * near)
            if wool:
                weight *= .12 + .88 * zone
            # A tapered valley with two low lips. Bias the grain at knees,
            # hips and ankles, and let a knit hang from its shoulders.
            rate = 750 if jeans else 410 if jersey or wool else 660
            chosen = rng.random(len(at)) < .5 * abs(det[at]) * rate * (.28 + weight)
            for i in np.flatnonzero(chosen):
                slope = angle[at[i]]
                if jeans or (jersey and name.startswith("tee")):
                    target = 0.
                    if jeans:
                        tilt = rng.choice([-.48, .48]) if back else (.25 if name.endswith("L") else -.25)
                        target = np.pi / 2 + (tilt if h[i] > .22 else 0.)
                    bias = 1.6 * zone[i] if jeans else .65
                    slope = .5 * np.angle(squeeze[at[i]] * np.exp(2j * slope) + bias * np.exp(2j * target))
                slope += rng.normal(0, .15)
                length = rng.uniform(.021, .054) * (1.4 if jersey else 1.)
                width = rng.uniform(.004, .007) * (1.45 if jersey or wool else 1.)
                u, v = centres[i]
                left, right = np.searchsorted(x, [u - 2 * length, u + 2 * length])
                j = order[left:right]
                j = j[abs(uv[j, 1] - v) < 2 * length]
                dx, dy = (uv[j] - centres[i]).T
                c, s = np.cos(slope), np.sin(slope)
                t = (dy * c - dx * s) / length
                r = (dx * c + dy * s) / width + rng.uniform(-.75, .75) * t ** 2
                height = weight[i] * rng.uniform(.75, 1.45) * rng.choice([-1., -1., 1.])
                relief[ids[j]] += height * (1 - r * r) * np.exp(-.5 * r * r - t * t)
        scale = .00064 if wool else .00085 if jersey else .0015 if jeans else .00108
        offset = strength * scale * np.tanh(relief) * np.clip(self.seam_d / .006, 0, 1)
        self.v += offset[:, None] * self.n
        if self.g == "tee" and wool:
            self.creases = offset[:, None] * self.n
        if jeans:
            self.fade += 220 * offset

    def relief(self, v, button=None):
        """Small waves between seams and short pulls from the armhole and fastening."""
        if not self.folds or self.rounds < 2:
            return
        from geosky.people.surface import Noise, step
        front = self.names.index("tee front")
        pieces = np.repeat(self.piece[self.flat_tri[:, 0]], 4 ** self.rounds)
        ids, first = np.unique(self.tri[pieces < 2], return_index=True)
        uv = self.uv[pieces < 2].reshape(-1, 2)[first]
        # Use a private field so the draw of the sleeve folds stays the same.
        field = Noise(np.random.default_rng(int(self.turn[2] * 1e6)), 2, .022, waves=18)
        height = .00044 * np.tanh(field(uv))
        centre, top = self.flat[self.neck[0][len(self.neck[0]) // 2]]
        x, y = uv.T
        if button is None:
            x, y = x - centre, y - (top - .158)
        else:
            x, y = (v[ids][:, ::2] - button).T
        def pull(along, across):
            r = across / .006
            return (1 - r * r) * np.exp(-.5 * r * r - ((along - .032) / .044) ** 2)
        drag = pull(abs(x), y - .31 * abs(x)) + .72 * pull(abs(x), y + .52 * abs(x))
        for tag, side in (("L", 1), ("R", -1)):
            hole = self._seam("armhole front " + tag)
            u, h = (uv - hole[len(hole) // 4]).T
            drag += pull(-side * u, h - .46 * side * u) + .65 * pull(-side * u, h + .16 * side * u)
        face = np.unique(self.tri[pieces == front])
        height += .00085 * drag * np.isin(ids, face)
        free = step(self.seam_d[ids], .002, .016) * step(self.hem_d[ids], .012, .040)
        # Soften the relief where it is drawn tight against the skin.
        if button is None:
            from .geometry import Points
            skin = self.d["body_v"][self.d["body_skin"]]
            near = Points(skin).query(v[ids])[1]
            gap = ((v[ids] - skin[near]) * self.n[ids]).sum(1)
            free *= .40 + .60 * step(gap, .001, .006)
        amount = .53 if button is not None else 1.
        v[ids] += (self.folds * amount * free * height)[:, None] * self.n[ids]

    def _pucker(self):
        """A tight thread draws short uneven ripples on either side of a seam."""
        x, y, z = self.v.T
        wave = np.sin(280 * z + 170 * x + 80 * y + np.sin(47 * z))
        pucker = (.00055 * wave * np.exp(-self.seam_d / .009))[:, None] * self.n
        self.v += pucker
        return pucker

    def _press(self):
        """Press a narrow ridge down the grain, fading into the pleat and the break."""
        pieces = np.repeat(self.piece[self.flat_tri[:, 0]], 4 ** self.rounds)
        for k, name in enumerate(self.names):
            if not name.startswith("front"):
                continue
            at = self.piece == k
            end = 1 + np.argmax(self.seam_flat[at][1:] == 0)
            mid = self.flat[at][:end + 1, 0].mean()
            ids, first = np.unique(self.tri[pieces == k], return_index=True)
            u, h = self.uv[pieces == k].reshape(-1, 2)[first].T
            fade = np.clip((h - h.min() - .03) / .12, 0, 1) * np.clip((h.max() - h - .095) / .10, 0, 1)
            self.v[ids] += (.0032 * fade * np.exp(-abs(u - mid) / .006))[:, None] * self.n[ids]

    def _hems(self, ground):
        """Press each leg over its shoe, keeping the draped opening round the instep."""
        before = self.v.copy()
        for tag in ("L", "R"):
            for panel in ("front", "back"):
                k = self.names.index(panel + " " + tag)
                at = np.flatnonzero(self.piece == k)
                u, h = self.flat[at].T
                # The border starts along the hem, between the two long seams.
                rim = np.arange(2 + np.flatnonzero(self.seam_flat[at[1:]] == 0)[0])
                if u[rim[0]] > u[rim[-1]]:
                    rim = rim[::-1]
                rise = h - np.interp(u, u[rim], h[rim])
                use = rise < 0.24
                ids = self.new[at[use]]
                p = before[ids]
                edge = before[self.new[at[rim]]]
                if edge[:, 2].min() > ground + 0.09:
                    continue
                x = u[use]
                q = np.stack([np.interp(x, u[rim], a) for a in edge.T], 1)
                t = np.clip(rise[use] / 0.24, 0, 1)
                mid = np.sin(np.pi * np.clip((x - u[rim[0]]) / np.ptp(u[rim]), 0, 1))
                # Leave room for the heel and the wider edge of the sole.
                q[:, 0] += 0.065 * (x - u[rim].mean())
                if panel == "back":
                    q[:, 2] += (ground + 0.012 - q[:, 2]) * mid
                    q[:, 1] += 0.008 * mid
                else:
                    # A single soft break runs up from the instep.
                    fold = (rise[use] - 0.048 - 0.32 * (x - u[rim].mean())) / 0.014
                    q[:, 1] -= 0.010 * mid * np.exp(-fold ** 2)
                q[:, 2] += 0.24 * t
                blend = (1 - t) ** 2 * (1 + 2 * t)
                self.v[ids] = p + blend[:, None] * (q - p)

    def _tails(self, level=None):
        """Turn the sides up along the draped surface so they stay between trousers and hands."""
        turned = self.v.copy()
        span = .110 if level is None else .29
        for name in ("tee front", "tee back"):
            k = self.names.index(name)
            at = np.flatnonzero(self.piece == k)
            # Both outlines begin with the hem, then the left side up to the dart or armhole.
            corner = at[1:][self.seam_flat[at[1:]] == 0][0]
            centre = 0.5 * (self.flat[at[0], 0] + self.flat[corner, 0])
            low = self.flat[corner, 1]
            side = at[(at >= corner) & self.d["tee_border"][at]]
            side = side[:np.argmax(self.flat[side, 1] > low + span + .020) + 1]
            x, y = self.flat[side].T
            width = lambda z: np.interp(z, y, x - centre)
            if level is None:
                ids = at[self.flat[at, 1] < low + span]
                u, v = self.flat[ids].T
                ids = self.new[ids]
            else:
                # Take up the finished cloth, so the shorter length does not
                # count as compression and gather folds across the belly.
                mine = np.repeat(self.piece[self.flat_tri[:, 0]] == k, 4 ** self.rounds)
                ids, first = np.unique(self.tri[mine], return_index=True)
                u, v = self.uv[mine].reshape(-1, 2)[first].T
                use = v < low + span
                ids, u, v = ids[use], u[use], v[use]
            across = (u - centre) / width(v)
            if level is None:
                turn = 0.023 * across ** 2
                if name == "tee front" and "dart front L" in self.d["tee_seam_names"]:
                    turn += 0.010 * (1 - across ** 2)
                z = v + turn * np.clip((low + span - v) / .080, 0, 1)
            else:
                # A full belly has already lifted the middle of the hem.
                rim = at[at <= corner]
                height = np.interp(u, self.flat[rim, 0], self.v[self.new[rim], 2])
                shorten = np.clip(level - height, 0, .19)
                z = v + shorten * np.clip((low + span - v) / (span - .03), 0, 1)
            points, ok = self.onto(k, np.c_[centre + across * width(z), z], 0)
            turned[ids[ok]] = points[ok]
        self.v = turned

    def _waist(self):
        """Let a darted front settle into the hollow below the bust. Leave room over the waistband."""
        darts = np.char.startswith(self.d["tee_seam_names"], "dart front")
        if not darts.any():
            return
        ties = self.d["tee_ties"][darts[self.d["tee_seam"]]]
        centre, _, bust = self.v[self.new[ties]].mean(axis=(0, 1))
        front = self.piece == self.names.index("tee front")
        ids = self.new[front]
        x = self.flat[front, 0]
        across = (x - 0.5 * (x.min() + x.max())) / np.ptp(x)
        _, y, z = self.v[ids].T
        under = self.d["body_v"][self.d["body_skin"]]
        if "trousers_v" in self.d:
            under = np.vstack([under, self.d["trousers_v"]])
        under = under[abs(under[:, 0] - centre) < 0.16]
        levels = np.arange(z.min(), bust + 0.04, 0.015)
        reach = [under[abs(under[:, 2] - h) < 0.022, 1].min(initial=y.max()) for h in levels]
        room = np.maximum(0, np.interp(z, levels, reach) - y - 0.014)
        t = np.clip((bust - z - 0.056) / 0.165, 0, 1)
        take = 0.038 * t * t * (3 - 2 * t)
        self.v[ids, 1] += take * room / (take ** 4 + room ** 4 + 1e-16) ** 0.25 * np.exp(-(across / 0.23) ** 4)

    def _cuffs(self):
        """Gather the sleeve at the wrist and let the folds die out round the arm."""
        skin = self.d["body_v"][self.d["body_skin"]]
        for name in ("sleeve L", "sleeve R"):
            k = self.names.index(name)
            rim = self.new[(self.piece == k) & (self.hem_flat == 0)]
            centre = self.v[rim].mean(0)
            axis = np.linalg.svd(self.v[rim] - centre, full_matrices=False)[2][-1]
            q = skin - centre
            q = q[np.linalg.norm(q, axis=1) < 0.100]
            ids = self.new[self.piece == k]
            axis *= np.sign((self.v[ids].mean(0) - centre) @ axis)
            z = q @ axis
            r = np.linalg.norm(q - z[:, None] * axis, axis=1)
            # Narrowest slice of the wrist, within reach of the hem.
            levels = np.arange(-0.010, 0.036, 0.005)
            radii = [np.median(r[abs(z - s) < 0.008]) if np.any(abs(z - s) < 0.008) else np.inf for s in levels]
            lift = levels[np.asarray(radii) <= min(radii) + 0.0005].mean()
            if not self.buttoned:
                # A thick rib at a bent wrist must not ride into the forearm.
                lift = np.clip(lift, -.005, .006)
            q = self.v[ids] - centre
            z = q @ axis
            out = _unit(q - z[:, None] * axis)
            take = np.clip((0.150 - z) / 0.100, 0, 1) * lift
            folds = np.exp(-((z - 0.078 + 0.010 * out[:, 1]) / 0.014) ** 2)
            side = out[:, 0] if name == "sleeve L" else -out[:, 0]
            folds *= 0.6 + 0.4 * side
            folds += 0.8 * np.exp(-((z - 0.126 - 0.022 * side) / 0.018) ** 2) * np.maximum(0, -out[:, 1])
            folds += np.exp(-((z - 0.245 + 0.028 * out[:, 1]) / 0.017) ** 2) * np.maximum(0, side)
            self.v[ids] += take[:, None] * axis + (0.10 * abs(take) + 0.006 * folds)[:, None] * out

    def _cut(self):
        """Every triangle into four, and the points moved as Loop has it: the surface becomes round and so do the seams in it.
        Triangle t becomes 4 t ... 4 t + 3."""
        v, t = self.v, self.tri
        n = len(v)
        e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        edge, at, count = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        at = at.ravel()
        across = np.zeros_like(v[edge[:, 0]])
        np.add.at(across, at, v[np.concatenate([t[:, 2], t[:, 0], t[:, 1]])])
        half = 0.5 * (v[edge[:, 0]] + v[edge[:, 1]])
        inner = count == 2
        half[inner] = 0.75 * half[inner] + 0.125 * across[inner]
        near, many = np.zeros_like(v), np.zeros(n)
        rim, open_ = np.zeros_like(v), np.zeros(n)
        for a, b in (edge.T, edge.T[::-1]):
            np.add.at(near, a, v[b]); np.add.at(many, a, 1)
            np.add.at(rim, a[~inner], v[b[~inner]]); np.add.at(open_, a[~inner], 1)
        many = np.maximum(many, 1)
        beta = np.where(many == 3, 3 / 16, 3 / (8 * many))[:, None]
        out = (1 - many[:, None] * beta) * v + beta * near
        out[open_ > 0] = v[open_ > 0]
        two = open_ == 2
        out[two] = 0.75 * v[two] + 0.125 * rim[two]
        m = n + at.reshape(3, -1).T                                   # the middles of 01, 12, 20
        self.v = np.vstack([out, half])
        number = edge[:, 0] * n + edge[:, 1]                          # ascending, as edge is
        longer = []
        for line, closed in self.curves:
            after = np.roll(line, -1) if closed else line[1:]
            here = line if closed else line[:-1]
            want = np.minimum(here, after) * n + np.maximum(here, after)
            k = np.minimum(np.searchsorted(number, want), len(number) - 1)
            if (number[k] == want).all():
                line = np.r_[np.c_[here, n + k].ravel(), line[-1:] if not closed else []].astype(int)
                longer.append((line, closed))
        self.curves = longer
        self.tri = np.stack([np.c_[t[:, 0], m[:, 0], m[:, 2]], np.c_[m[:, 0], t[:, 1], m[:, 1]], np.c_[m[:, 2], m[:, 1], t[:, 2]], m], axis=1).reshape(-1, 3)
        u = self.uv
        a, b, c = u[:, 0], u[:, 1], u[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        self.uv = np.stack([np.stack(x, axis=1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))], axis=1).reshape(-1, 3, 2)
        self.rounds += 1

    def _distances(self, sewn):
        """From every point of the fine mesh to the nearest seam and hem, measured in the flat piece to the lines themselves."""
        whole = self.d[f"{self.g}_tri"]
        e = np.sort(np.vstack([whole[:, [0, 1]], whole[:, [1, 2]], whole[:, [2, 0]]]), axis=1)
        edge, count = np.unique(e, axis=0, return_counts=True)
        edge = edge[count == 1]
        closed = sewn[edge].all(axis=1)
        joins = edge[closed]
        hems = edge[~closed]
        if self.style == "tee":
            # The solver needs sides to close the tube. There is no seam there.
            hidden = np.char.startswith(self.d["tee_seam_names"], "side")
        else:
            hidden = np.zeros(len(self.d[self.g + "_seam_names"]), bool)
        dart = np.char.startswith(self.d[self.g + "_seam_names"], "dart")
        if self.g == "tee":
            hidden |= dart
        # The last two edges share the unpaired dart tip. Neither is a hem.
        tips = self.d[self.g + "_ties"][dart[self.d[self.g + "_seam"]]]
        if self.style != "trousers":        # denim still gathers at the ends of darts
            hems = hems[~np.isin(hems, tips).any(1)]
        if hidden.any():
            keep = self.d[self.g + "_ties"][~hidden[self.d[self.g + "_seam"]]]
            joins = joins[np.isin(joins, keep).all(1)]
        of = np.repeat(self.piece[self.flat_tri[:, 0]], 4 ** self.rounds)
        self.seam_d, self.hem_d = np.full(len(self.v), 9.0), np.full(len(self.v), 9.0)
        for k in range(len(self.names)):
            mine = of == k
            ids, first = np.unique(self.tri[mine], return_index=True)
            for some, out in ((joins, self.seam_d), (hems, self.hem_d)):
                some = some[self.piece[some[:, 0]] == k]
                if not len(some) or not len(ids):
                    continue
                a, way = self.flat[some[:, 0]], self.flat[some[:, 1]] - self.flat[some[:, 0]]
                long = np.maximum((way ** 2).sum(axis=1), 1e-18)
                for part in np.array_split(np.arange(len(ids)), len(ids) // 4000 + 1):
                    p = self.uv[mine].reshape(-1, 2)[first[part]][:, None] - a[None]
                    s = np.clip((p * way).sum(axis=2) / long, 0, 1)
                    far = np.linalg.norm(p - s[..., None] * way, axis=2).min(axis=1)
                    out[ids[part]] = np.minimum(out[ids[part]], far)

    def _even(self, new, ties, seam, names, tri, reach=2):
        """Draw the closed seams smooth (Taubin: they keep their length), and take the cloth beside them along, less and less.
        The solver leaves them wandering from vertex to vertex. The collar's is one ring; the others keep their ends."""
        curves = []
        if "neck front" in names:
            ring = [new[ties[seam == names.index(f"neck {w}"), 0]] for w in ("front", "back")]
            p = self.v
            if np.linalg.norm(p[ring[0][-1]] - p[ring[1][0]]) > np.linalg.norm(p[ring[0][-1]] - p[ring[1][-1]]):
                ring[1] = ring[1][::-1]
            curves.append((np.concatenate(ring), True, 30))
        # A swinging arm draws the dart tight. Straightening it can pull the point into the bust.
        leave = ("neck", "dart") if "walking" in self.d else ("neck",)
        curves += [(new[ties[seam == k, 0]], False, 8) for k, name in enumerate(names) if not name.startswith(leave)]
        edges = _edges(tri)
        before, self.curves = self.v, []
        for at, closed, passes in curves:
            at = at[np.r_[True, at[1:] != at[:-1]]] if len(at) else at
            if closed and at[0] == at[-1]:
                at = at[:-1]
            if len(at) < 5:
                continue
            step = np.linalg.norm(np.diff(self.v[at], axis=0), axis=1)
            if not closed and step.max() > 4 * np.median(step):       # a list that jumps is no curve
                continue
            self.v = self.v + self._along(at, _smooth(self.v[at], closed, passes) - self.v[at], edges, reach)
            self.curves.append((at, closed))
        self.moved = np.linalg.norm(self.v - before, axis=1)

    def _along(self, at, way, edges, reach, share=0.6):
        """How far every point goes when those at ``at`` go ``way``: each row further out takes a part of its neighbors'."""
        n = len(self.v)
        move, known = np.zeros((n, 3)), np.zeros(n, bool)
        move[at], known[at] = way, True
        for _ in range(reach):
            total, count = np.zeros((n, 3)), np.zeros(n)
            for i, j in (edges.T, edges.T[::-1]):
                ok = known[i] & ~known[j]
                np.add.at(total, j[ok], move[i[ok]]); np.add.at(count, j[ok], 1)
            row = count > 0
            move[row] = share * total[row] / count[row, None]
            known |= row
        return move

    def onto(self, k, pts, lift, values=None):
        """Look up the small set of triangles under each 16 mm square of the pattern."""
        if not hasattr(self, "_cells"):
            self._cells = {}
        if k not in self._cells:
            sel = np.flatnonzero(self.piece[self.flat_tri[:, 0]] == k)
            uv = self.corners[sel]
            lo = np.floor(uv.min(1) / .016 - .05).astype(int)
            hi = np.floor(uv.max(1) / .016 + .05).astype(int)
            size = hi - lo + 1
            count = size.prod(1)
            j = np.repeat(np.arange(len(sel)), count)
            offset = np.arange(len(j)) - (count.cumsum() - count)[j]
            x, y = lo[j].T + np.array(divmod(offset, size[j, 1]))
            cell = x * 10000 + y
            order = cell.argsort()
            self._cells[k] = cell[order], sel[j[order]]
        cell, faces = self._cells[k]
        x, y = np.floor(pts / .016).astype(int).T
        start, end = np.searchsorted(cell, [x * 10000 + y, x * 10000 + y + 1])
        count = end - start
        i = np.repeat(np.arange(len(pts)), count)
        j = faces[np.arange(len(i)) + (end - count.cumsum())[i]]
        a, b, c = self.corners[j].transpose(1, 0, 2)
        x, y = (a - c).T
        u, v = (b - c).T
        r, s = (pts[i] - c).T
        det = x * v - y * u
        w0, w1 = (r * v - s * u) / det, (s * x - r * y) / det
        weights = np.c_[w0, w1, 1 - w0 - w1]
        margin = weights.min(1)
        best = np.full(len(pts), -1.)
        np.maximum.at(best, i, margin)
        ok = best >= -1e-7
        take = ok[i] & (margin == best[i])
        w = np.zeros((len(pts), 3))
        at = np.zeros(len(pts), int)
        w[i[take]], at[i[take]] = weights[take], j[take]
        for _ in range(self.rounds):
            q = np.where(w.max(1) > .5, w.argmax(1), 3)
            w = np.where(q[:, None] == 3, 1 - 2 * np.roll(w, 1, 1), 2 * w - (q[:, None] == np.arange(3)))
            at = 4 * at + q
        tri = self.tri[at]
        if values is not None:
            return (w * values[tri]).sum(1), ok
        def blend(values):
            return np.einsum("ij,ijk->ik", w, values[tri])
        out = blend(self.v)
        if np.any(lift):
            out += np.asarray(lift).reshape(-1, 1) * _unit(blend(self.n))
        return out, ok

    def _seam(self, name, side=0):
        k = list(self.d[self.g + "_seam_names"]).index(name)
        return self.flat[self.d[self.g + "_ties"][self.d[self.g + "_seam"] == k, side]]

    def _patch(self, name, k, uv, lift=.0012):
        """Turn a grid of pattern points into a facing. Trim at darts and piece boundaries."""
        _, flat, tri = _sheet(name, uv)
        v, ok = self.onto(k, flat, np.broadcast_to(lift, uv.shape[:2]).ravel())
        tri = tri[ok[tri].all(1)]
        keep, index = np.unique(tri, return_inverse=True)
        vertices = v[keep]
        self.patterns[id(vertices)] = vertices, flat[keep]
        if self.rounds and hasattr(self, "fade"):
            self.patch_fade[id(vertices)] = self.onto(k, flat[keep], 0., self.fade)[0]
            distances = [np.linalg.norm(uv - side, axis=2) for side in (uv[:1], uv[-1:], uv[:, :1], uv[:, -1:])]
            self.patch_edge[id(vertices)] = np.minimum.reduce(distances).ravel()[keep]
        return name, vertices, index.reshape(-1, 3)

    def _sewn(self, k, line, lift=.0016, name="thread", width=.00026):
        """Short lengths of thread interrupted where the needle goes in."""
        line = np.asarray(line)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        t = np.arange(0, s[-1] - .0026, .0034)[:, None] + [0, .0013, .0026]
        uv = np.stack([np.interp(t, s, a) for a in line.T], -1)
        # The thread sinks at both ends of each stitch.
        p, ok = self.onto(k, uv.reshape(-1, 2), np.tile([lift - .00027, lift + .0001, lift - .00027], len(t)))
        return _thread(name, p.reshape(-1, 3, 3)[ok.reshape(-1, 3).all(1)], width)

    def _running(self):
        """Round the two corners at each side in the flat. Hide cut triangles under the tape."""
        pieces = np.repeat(self.piece[self.flat_tri[:, 0]], 4 ** self.rounds)
        self.show = np.ones(len(self.tri), bool)
        self.tape = {}
        for k, name in enumerate(self.names):
            mine = pieces == k
            if name.startswith("band"):
                ids, first = np.unique(self.tri[mine], return_index=True)
                x, h = self.uv[mine].reshape(-1, 2)[first].T
                gather = np.sin(440 * x + 1.4 * np.sin(107 * x) + 42 * h)
                self.v[ids] += (.0015 * gather * np.sin(np.pi * h / h.max()))[:, None] * self.n[ids]
                continue
            side = 1 if name.endswith("L") else -1
            back = int(name.startswith("back"))
            x, y = self._seam("side " + name[-1], back)[0]
            y += .086
            inside = self._seam("inseam " + name[-1], back)[::-1]
            radius = .064
            u, h = self.uv[mine].mean(1).T
            distance = np.hypot(np.maximum(0, radius - side * (x - u)), np.maximum(0, radius - (h - y)))
            self.show[mine] = (distance < radius - .004) | (h >= y + radius)
            arc = np.linspace(0, np.pi / 2, 35)
            rows = []
            for up in np.linspace(0, .009, 5):
                start = np.interp(y + up, inside[:, 1], inside[:, 0])
                straight = np.linspace(inside[0, 0] + side * .003, x - side * radius, 87, endpoint=False)
                straight[0] = start
                corner = np.c_[x - side * (radius - (radius - up) * np.sin(arc)),
                               y + radius - (radius - up) * np.cos(arc)]
                rows.append(np.vstack([np.c_[straight, 0 * straight + y + up], corner]))
            self.tape[k] = np.array(rows)

    def _track(self, fine):
        if self.style == "tank" and self.chest_band:
            # One plain contrast panel under the scoop, above the bust dart.
            k = self.names.index("tee front")
            top = self._seam("neck front")[:, 1].min() - .020
            front = np.repeat(self.piece[self.flat_tri[:, 0]] == k, 4 ** self.rounds)
            # Cut the stripe from the very triangles it covers. A separate
            # grid bridges folds and sinks into the cloth near the armholes.
            y = self.uv[:, :, 1]
            front &= (y.min(1) < top) & (y.max(1) > top - .044)
            uv, ids = self.uv[front], self.tri[front]
            points = np.concatenate([self.v[ids] + .00075 * self.n[ids], uv], axis=2)
            for limit, sign in ((top, -1), (top - .044, 1)):
                points = _clip(points, sign * (points[:, :, -1] - limit))
            flat, which = np.unique(points.reshape(-1, 5), axis=0, return_inverse=True)
            v = flat[:, :3]
            self.patterns[id(v)] = v, flat[:, 3:]
            yield "chest band", v, which.reshape(-1, 3)
        for k, name in enumerate(self.names):
            if name.startswith(("rib", "binding")):
                uv = self.flat[(self.piece == k) & self.d["tee_border"]]
                end = len(uv) // 2
                rim = uv[end:-1][::-1]
                grid = _between(rim, rim + .009 * _unit(uv[:end-1] - rim), 5)
                yield self._patch("binding", k, grid, .001)
                if fine:
                    yield self._sewn(k, grid[-2], .0015)
            elif name.startswith("band"):
                uv = self.flat[self.piece == k]
                x, h = uv.min(0)
                right, top = uv.max(0)
                grid = np.stack(np.meshgrid(np.linspace(x, right, 131), np.linspace(top - .030, top, 12)), -1)
                yield self._patch("elastic", k, grid, .001)
                if fine:
                    for row in (1, 5, 10):
                        yield self._sewn(k, grid[row], .0015)
                if name == "band front":
                    # Drawcord threaded through the casing and tied in two loops.
                    t = np.linspace(0, 1, 40)
                    for side in (-1, 1):
                        u = .035 * np.sin(np.pi * t) + .005
                        y = .008 * np.sin(2 * np.pi * t) - .002 * t
                        bow = np.c_[u, y]
                        end = np.c_[.005 + (.02 + side * .006) * t, -.002 - .017 * t]
                        points = np.vstack([bow, end]) * (side, 1) + ((x + right) / 2, top - .016)
                        p, _ = self.onto(k, points, .003)
                        yield _thread("cord", p[None], .0017)
            elif self.style == "shorts":
                grid = self.tape[k]
                yield self._patch("binding", k, grid, .001)
                if fine:
                    yield self._sewn(k, grid[-2], .0015)

    def _draw_in(self):
        """The rib springs back after being pulled over hands and hips."""
        from .geometry import Points
        skin = self.d["body_v"][self.d["body_skin"]]
        under = np.vstack([skin, self.d.get("trousers_v", np.empty((0, 3)))])
        panels = np.repeat(self.piece[self.flat_tri[:, 0]], 4 ** self.rounds)
        close = Points(under)
        for part, amount in (("tee", .014), ("sleeve", .006)):
            pieces = [k for k, name in enumerate(self.names) if name.startswith(part)]
            ids = np.unique(self.tri[np.isin(panels, pieces)])
            ids = ids[self.hem_d[ids] < .105]
            h = self.hem_d[ids]
            take = np.clip(close.query(self.v[ids])[0] - .008, 0, amount)
            # Average over the knitting, or every corner of the underlying
            # mesh leaves a little dimple in the rib.
            mask = np.zeros(len(self.v), bool)
            mask[ids] = True
            tri = self.tri[mask[self.tri].all(1)]
            local = np.searchsorted(ids, tri)
            i, j = local.ravel(), local[:, [1, 2, 0]].ravel()
            n = np.maximum(1, np.bincount(i, minlength=len(ids)))
            for _ in range(36):
                take = .35 * take + .65 * np.bincount(i, take[j], len(ids)) / n
            pull = take * .78 * np.clip((.070 - h) / .039, 0, 1)
            puff = .004 * np.exp(-((h - .077) / .017)**2)
            self.v[ids] += (puff - pull)[:, None] * self.n[ids]
        self._normals()

    def _knit(self, fine):
        """Double back the rib at every opening. Run the columns across the width of the band."""
        from .pattern import resample, length
        for k, name in enumerate(self.names):
            uv = self.flat[(self.piece == k) & self.d["tee_border"]]
            neck = name.startswith("rib")
            if neck and self.style != "sweater":
                continue
            if neck:
                n = len(self._seam("neck " + name.split()[1]))
                end = len(uv) // 2
                a, b = uv[:n], uv[end:end + n][::-1]
                width = .024
            else:
                # First run, up to the side or underarm seam.
                side = self.seam_flat[(self.piece == k) & self.d["tee_border"]]
                a = uv[:2 + np.argmax(side[1:] == 0)]
                width = .060 if name.startswith("sleeve") else .055
                b = a + (0, width)
            ribs = max(2, round(length(a) / .0046))
            cols = ribs * (5 if fine else 1)
            grid = _between(resample(a, cols), resample(b, cols), 1 + round(width / .0035))
            phase = np.linspace(0, 2 * np.pi * ribs, cols + 1)
            t = np.linspace(0, 1, len(grid))[:, None]
            lift = .0023 + .00048 * np.sin(t * np.pi) - .00043 * np.cos(phase)
            patch = self._patch("rib", k, grid, lift)
            if len(patch[1]) == grid.shape[0] * grid.shape[1]:
                grain = np.stack(np.meshgrid(phase * .0046 / (2 * np.pi), width * t.ravel()), -1)
                self.grain[id(patch[1])] = grain.reshape(-1, 2)
            yield patch
            yield self._welt(k, grid[0 if neck else -1], .0031)
        for tag in "LR":
            for side in ("front", "back"):
                seam = self._seam(f"armhole {side} {tag}")
                k = self.names.index("tee " + side)
                yield self._welt(k, seam, .0026)
                yield self._welt(k, seam + (-.005 if tag == "L" else .005, -.002), .0023)

    def _jersey(self, fine):
        """The two halves of the rib have matching foot and free edge runs."""
        for k, name in enumerate(self.names):
            if name.startswith("rib "):
                uv = self.flat[(self.piece == k) & self.d["tee_border"]]
                n = len(self._seam("neck " + name.split()[1]))
                end = len(uv) // 2
                grid = _between(uv[:n], uv[end:end + n][::-1], 9)
                rib = self._patch("rib", k, grid, .001 + .00065 * np.sin(np.linspace(0, np.pi, 9))[:, None])
                # Run the columns round the curved neck in the direction of the band width.
                if len(rib[1]) == grid.shape[0] * n:
                    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(grid[0], axis=0), axis=1))]
                    grain = np.stack(np.meshgrid(s, np.linspace(0, .020, 9)), -1)
                    self.grain[id(rib[1])] = grain.reshape(-1, 2)
                yield rib
                yield self._welt(k, grid[0], .0017)
                if self.style == "oversized":
                    yield self._welt(k, grid[-1], .00195)
                    yield self._welt(k, grid[2], .0019)
                if fine:
                    yield self._sewn(k, grid[1], .0018)
        for tag in "LR":
            shoulder = self._seam("shoulder " + tag)
            yield self._welt(self.names.index("tee front"), shoulder, .0013)

    def _double(self, k, line, fine, lift=.001):
        """Two lines either side of a narrow fold."""
        if self.rounds:
            from .geometry import Points
            mine = np.repeat(self.piece[self.flat_tri[:, 0]] == k, 4 ** self.rounds)
            ids, first = np.unique(self.tri[mine], return_index=True)
            uv = self.uv[mine].reshape(-1, 2)[first]
            near = ((uv > line.min(0) - .012) & (uv < line.max(0) + .012)).all(1)
            along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            t = np.arange(0., along[-1], .001)
            samples = np.stack([np.interp(t, along, axis) for axis in line.T], 1)
            d, _ = Points(samples).query(uv[near], distance_upper_bound=.012)
            self.seam_d[ids[near]] = np.minimum(self.seam_d[ids[near]], d)
        yield self._welt(k, line, max(.0015, lift))
        if fine:
            dx, dy = _unit(np.gradient(line, axis=0)).T
            for sign in (-1, 1):
                yield self._sewn(k, line + sign * .0024 * np.c_[dy, -dx], lift)

    def _fatigues(self, fine):
        """Square sateen patches, with a slant entry in front and a buttoned flap behind."""
        for k, name in enumerate(self.names):
            if name.startswith("band"):
                yield from self._band(k)
                continue
            side = 1 if name.endswith("L") else -1
            front = name.startswith("front")
            edge = self._seam("side " + name[-1], int(not front))
            outer, inner = self._waist_ends(name)
            u = np.linspace(0, 1, 49)
            width = min(.149, .77 * abs(inner[0] - outer[0]))
            if front:
                # Skip the wedge taken out at the waist, closing it again
                # below the dart. The opening slopes towards the side seam.
                down = .015 + .140 * np.maximum(0., 1 - u / .76)
                y = outer[1] - np.linspace(down, np.full_like(u, .249), 65)
                x = np.interp(y, edge[:, 1], edge[:, 0]) - side * (.042 + width * u)
                dart = "dart " + name
                if dart in self.d["trousers_seam_names"]:
                    a, b = (self._seam(dart, i)[::-1] for i in (0, 1))
                    left, right = [np.interp(y, c[:, 1], c[:, 0]) for c in (a, b)]
                    x += np.where(side * (x - left) < 0, right - left, 0)
                grid = np.stack([x, y], -1)
                # Leave a soft roll at the turned edge, with the stitching on top.
                rim = np.minimum(width * np.minimum(u, 1 - u), np.minimum(y - y[-1], y[0] - y))
                yield self._patch("leg utility", k, grid, .001 + .00085 * np.exp(-(rim / .0028) ** 2))
                yield self._welt(k, grid[0], .0019)
                if fine:
                    yield self._sewn(k, grid[2], .0021)
            else:
                x = (outer[0] + inner[0]) / 2 + side * width * (u - .5)
                y = outer[1] - .111 + .010 * u
                grid = _between(np.c_[x, y], np.c_[x, y - .158], 47)
                yield self._patch("leg cargo", k, grid, .001)
                flap = _between(np.c_[x, y + .010], np.c_[x, y - .043 + .007 * abs(2 * u - 1)], 17)
                yield self._patch("leg flap", k, flap, .00195)
                yield self._welt(k, flap[-1], .002)
                yield self._button(k, x[24], y[24] - .024, .002, "flap button", .016)
                if fine:
                    yield self._sewn(k, flap[-2], .0025)
            if fine:
                yield self._sewn(k, np.vstack([grid[:-2, 1], grid[-2, 1:-2], grid[-2::-1, -2]]), .002 if front else .0017)

    def _jeans(self, fine):
        for k, name in enumerate(self.names):
            if name.startswith("band"):
                yield from self._band(k)
                continue
            front, tag = name.split()
            side = 1 if tag == "L" else -1
            outer, inner = self._waist_ends(name)
            if front == "front":
                if tag == "L":
                    yield from self._fly(k, inner, fine)
                # Quarter circle into the side seam. The coin pocket sits
                # inside the right opening, only its mouth shows.
                edge = self._seam("side " + tag)
                t = np.linspace(.05, np.pi / 2, 50)
                y = outer[1] - .09 * np.sin(t)
                x = np.interp(y, edge[:, 1], edge[:, 0]) - side * (.009 + .065 * np.cos(t))
                line = np.c_[x, y]
                yield from self._double(k, line, fine)
                for p in line[[1, -2]]:
                    yield self._button(k, *p, .001, "rivet", .007)
                if tag == "R":
                    u = np.linspace(.012, .065, 20)
                    bottom = .09 * np.sqrt(1 - ((u - .009) / .065) ** 2) - .004
                    depth = np.linspace(bottom, .014 + 0 * u, 24)
                    h = outer[1] - depth
                    grid = np.stack([np.interp(h, edge[:, 1], edge[:, 0]) - side * u, h], -1)
                    yield self._patch("leg coin", k, grid)
                    yield from self._double(k, grid[-1], fine, .0018)
                    if fine:
                        for j in (1, -2):
                            yield self._sewn(k, grid[:, j], .0018)
                seam = self._seam("inseam " + tag)
                # Follow the bend at the knee between successive sewing points.
                seam = np.vstack([_between(seam[:-1], seam[1:], 6)[:-1].transpose(1, 0, 2).reshape(-1, 2), seam[-1]])
                yield from self._double(k, seam + (side * .006, 0), fine)
            else:
                # Run the yoke under the dart and meet the other half at the rise.
                rise = self._seam("back rise", int(side < 0))[::-1]
                edge = self._seam("side " + tag, 1)
                y = np.linspace(inner[1] - .132, outer[1] - .064, 71)
                line = np.c_[np.linspace(np.interp(y[0], rise[:, 1], rise[:, 0]),
                                        np.interp(y[-1], edge[:, 1], edge[:, 0]), len(y)), y]
                yield from self._double(k, line, fine)
                yield from self._back_pocket(k, side, outer, inner, fine)

    def _back_pocket(self, k, side, outer, inner, fine):
        u = np.linspace(-1, 1, 45)
        x = (outer[0] + inner[0]) / 2 + side * .068 * u
        y = outer[1] - .119 + .020 * u
        grid = _between(np.c_[x - side * .008 * u, y - .145 + .024 * abs(u)], np.c_[x, y], 46)
        yield self._patch("leg patch", k, grid)
        yield self._welt(k, grid[-1], .0019)
        if fine:
            for i in (1, 3):
                outline = np.vstack([grid[:i:-1, i], grid[i, i:-i], grid[i:, -1-i]])
                yield self._sewn(k, outline, .0018)
                yield self._sewn(k, grid[-1-i], .0018)

    def _denim(self):
        """Lighten the worn planes of the legs. Hold the dye in the valleys."""
        self.fade = np.zeros(len(self.v))
        gathered = self.hem_d.copy()
        pieces = np.repeat(self.piece[self.flat_tri[:, 0]], 4 ** self.rounds)
        for k, name in enumerate(self.names):
            if name.startswith("band"):
                continue
            ids, first = np.unique(self.tri[pieces == k], return_index=True)
            x, h = self.uv[pieces == k].reshape(-1, 2)[first].T
            hem = h.min()
            mid = x[h < hem + .025].mean()
            z = (h - hem) / (h.max() - hem)
            if name.startswith("front"):
                wear = .62 * np.exp(-((z - .67) / .16) ** 2) + .57 * np.exp(-((z - .41) / .065) ** 2)
            else:
                wear = .65 * np.exp(-((z - .82) / .115) ** 2)
            self.fade[ids] = wear * np.exp(-((x - mid) / .08) ** 2)
            pucker = np.sin(410 * x + 225 * h + np.sin(80 * x))
            self.v[ids] += (.001 * pucker * np.exp(-gathered[ids] / .015))[:, None] * self.n[ids]
            # The upper leg has darts, but only the ankle has a turned edge.
            self.hem_d[ids[z > .5]] = 1.
        a, b = _edges(self.tri).T
        i, j = np.r_[a, b], np.r_[b, a]
        dip = ((self.v[j] - self.v[i]) * self.n[i]).sum(1)
        shade = np.bincount(i, dip, len(self.v)) / np.maximum(1, np.bincount(i, minlength=len(self.v)))
        self.fade += .52 * np.exp(-np.minimum(self.seam_d, self.hem_d) / .009) - np.clip(1900 * shade, -.18, .42)

    def details(self, fine=True):
        """Finish on the drape, so changes of trim never call the solver."""
        if self.style in ("tank", "shorts"):
            yield from self._track(fine)
        if self.style in ("sweater", "hoodie", "tracksuit"):
            yield from self._knit(fine)
        if self.style == "hoodie":
            from .sportswear import sweatshirt
            yield from sweatshirt(self, fine)
        if self.style in ("track_pants", "tracksuit"):
            from .sportswear import track
            yield from track(self, fine)
        if self.style in ("tee", "oversized"):
            yield from self._jersey(fine)
        if self.style == "wide":
            yield from self._fasteners(self._fatigues(fine), fine)
        if self.style == "trousers":
            yield from self._jeans(fine)
        if self.style in ("skirt", "dress_skirt"):
            if self.belt or self.style == "dress_skirt":
                yield from self._belt()
            yield from self._fasteners(self._midi(fine), fine)
        if self.style == "tailored":
            yield from self._fasteners(self._flannel(fine), fine)

    def _midi(self, fine):
        """Turn up the curved hem. Continue the dress opening below the belt."""
        from .pattern import resample
        for side in ("front", "back"):
            k = self.names.index("skirt " + side)
            at = np.flatnonzero(self.piece == k)
            rim = self.flat[at[:2 + np.argmax(self.seam_flat[at[1:]] == 0)]]
            hem = resample(rim, 240)
            yield self._welt(k, hem + (0, .018), .0008)
            if fine:
                yield self._sewn(k, hem + (0, .017), .00095)
        if self.style == "dress_skirt":
            front = self.names.index("skirt front")
            uv = self.flat[self.piece == front]
            x = .5 * (uv[:, 0].min() + uv[:, 0].max())
            waist = self._seam("waist front")
            top, low = waist[:, 1].min(), uv[:, 1].min()
            y = np.linspace(low + .001, top, round((top - low) / .004))
            grid = np.stack(np.meshgrid(x + np.linspace(-.0165, .0165, 9), y), -1)
            yield self._patch("placket", front, grid, .0015)
            for side in (0, -1):
                yield self._welt(front, grid[:, side], .0017)
            for at in np.arange(top - .061, low + .075, -.09):
                yield self._button(front, x, at, .0015)

    def _belt(self):
        """One closed strip following both halves of the band, 30 mm wide even over darts."""
        halves = []
        for side in ("front", "back"):
            k = self.names.index("band " + side)
            uv = self.flat[self.piece == k]
            x = np.linspace(uv[:, 0].min(), uv[:, 0].max(), 121)
            grid = np.stack(np.meshgrid(x, [.001, uv[:, 1].max() - .005]), -1)
            # Leave a little extra room over the pleats below the band.
            p, _ = self.onto(k, grid.reshape(-1, 2), np.repeat([.0053, .0034], len(x)))
            halves.append(p.reshape(2, -1, 3))
        low, high = np.concatenate([halves[0][:, :-1], halves[1][:, :0:-1]], 1)
        strip = _between(high + .030 * _unit(low - high), high, 11)
        n = len(high)
        _, _, tri = _sheet("belt", np.concatenate([strip, strip[:, :1]], 1))
        row, col = divmod(tri, n + 1)
        yield "belt", strip.reshape(-1, 3), row * n + col % n

        across = _unit(strip[5, 65] - strip[5, 55])
        normal = _unit(np.cross(across, high[60] - low[60]))
        up = np.cross(normal, across)
        c = strip[5, 60] + .003 * normal
        frame = np.array([[-22, -18], [22, -18], [22, 18], [-22, 18], [-22, -18]])
        yield _thread("buckle", (c + .001 * frame @ [across, up])[None], .0022)
        yield _thread("buckle", (c + np.array([[-.022], [.023]]) * across)[None], .0016)

    def _flannel(self, fine):
        if self.belt:
            yield from self._belt()
        for k, name in enumerate(self.names):
            if name.startswith("band"):
                yield from self._band(k)
                continue
            front = name.startswith("front")
            side = 1 if name.endswith("L") else -1
            uv = self.flat[self.piece == k]
            hem = uv[:1 + np.argmax(self.seam_flat[self.piece == k][1:] == 0) + 1]
            mid = hem[:, 0].mean()
            if self.turnups:
                grid = _between(hem, hem + (0, .042), 15)
                yield self._patch("leg cuff", k, grid)
                yield self._welt(k, grid[-1], .0019)
            if self.d.get("jacket"):
                continue
            outer, inner = self._waist_ends(name)
            if front:
                t = np.linspace(0, 1, 55)
                edge = self._seam("side " + name[-1])
                y = outer[1] - .005 - .158 * t
                x = np.interp(y, edge[:, 1], edge[:, 0]) - side * (.046 * (1 - t) + .003)
                yield self._welt(k, np.c_[x, y], .0018)
                if fine:
                    yield self._sewn(k, np.c_[x - side * .003, y], .001)
                if side > 0:
                    yield from self._fly(k, inner, fine)
                # One forward pleat, opening towards the fly.
                y = outer[1] - np.linspace(.003, .145, 45)
                x = np.linspace(outer[0] - side * .076, mid, len(y))
                yield self._patch("leg pleat", k, _between(np.c_[x, y], np.c_[x + .014 * side, y], 6),
                                  .0004 + np.linspace(.0016, 0, 6)[:, None] * np.linspace(1, 0, len(y)))
                yield self._welt(k, np.c_[x, y], .0017)
            else:
                x = np.linspace(-.064, .064, 45)
                lip = np.c_[x + (inner[0] + outer[0]) / 2, outer[1] - .111 + .08 * side * x]
                for dy in (-.006, .006):
                    yield self._patch("leg welt", k, _between(lip, lip + (0, dy), 3))
                yield self._welt(k, lip, .0019)

    def _waist_ends(self, name):
        return self._seam("waist " + name + " out")[0], self._seam("waist " + name + " in")[-1]

    def _fly(self, k, inner, fine):
        rise = self._seam("front rise")[::-1]
        t = np.linspace(0, np.pi / 2, 22)
        y = inner[1] - np.r_[np.linspace(.003, .117, 40), .12 + .035 * np.sin(t)]
        x = np.interp(y, rise[:, 1], rise[:, 0]) + .002
        yield self._welt(k, np.c_[x, y], .0016)
        if fine:
            for width in ((.029, .034) if self.style == "trousers" else (.033,)):
                curve = np.c_[x + width * np.r_[np.ones(40), np.cos(t)], y]
                curve[40:, 1] += (.034 - width) * np.sin(t)
                yield self._sewn(k, curve, .001)

    def _band(self, k):
        """Trace the deeper flannel facing across the darts of the solved panels."""
        uv = self.flat[self.piece == k]
        lo, hi = uv.min(0), uv.max(0)
        front = self.names[k] == "band front"
        mid = (lo + hi) / 2
        if front and not self.belt:
            yield self._button(k, *mid, .0016 if self.style == "tailored" else .001, "waist button", .016)
        extra = max(0, .040 - hi[1]) if self.style == "tailored" else 0

        def facing(x, height):
            # Keep the join continuous where one tie was redundant at a dart.
            grid = np.stack(np.meshgrid(x, height.clip(0)), -1)
            p, _ = self.onto(k, grid.reshape(-1, 2), .001)
            p = p.reshape(*grid.shape[:2], 3)
            if extra:
                for tag, sign in (("L", 1), ("R", -1)):
                    name = self.names[k][5:] + " " + tag
                    panel = self.names.index(name)
                    u = sign * (x - mid[0]) / (mid[0] - lo[0])
                    for part, mask in ((" out", u >= .5), (" in", (u >= 0) & (u < .5))):
                        if not mask.any():
                            continue
                        seam = "waist " + name + part
                        a = self._seam(seam, 1)[:, 0]
                        edge = self._seam(seam)
                        along = _unit(edge[-1] - edge[0])
                        uv = edge[0] + (sign * (a[0] - x[mask]))[:, None] * along
                        down = np.array([-sign * along[1], sign * along[0]])
                        pts = uv + height[height < 0, None, None] * -down
                        q, ok = self.onto(panel, pts.reshape(-1, 2), .001)
                        # At a side seam a sloping waist can run off the edge.
                        q = q.reshape(len(pts), -1, 3)
                        for row, good in zip(q, ok.reshape(q.shape[:2])):
                            if good.any() and not good.all():
                                valid = np.flatnonzero(good)
                                nearest = abs(valid[:, None] - np.flatnonzero(~good)).argmin(0)
                                row[~good] = row[valid[nearest]]
                        p[:len(pts), mask] = q
            return p

        if extra:
            x = np.linspace(lo[0], hi[0], 121)
            yield _sheet("leg facing", facing(x, np.linspace(-extra, hi[1], 16)))
        for f in ((-.31, .31) if front else (-.39, 0, .39)):
            x = mid[0] + f * (hi[0] - lo[0])
            y = np.linspace(-extra, hi[1], 15)
            loop = facing(x + np.linspace(-.006, .006, 5), y)
            n = _unit(np.cross(np.gradient(loop, axis=1), np.gradient(loop, axis=0)))
            arch = np.sin(np.linspace(0, np.pi, len(y)))
            if self.belt:
                lift = .00065 + np.linspace(.007, .004, len(y)) * np.minimum(1, 5 * arch)
            else:
                lift = .00035 + (.0016 if self.style == "tailored" else .0006) * arch
            loop += (1 if front else -1) * lift[:, None, None] * n
            yield _sheet("leg loop", loop)
            yield _thread("thread", loop[[1, -2]], .00038)

    def _oxford(self, front, back, x, top, fine):
        """A pointed pocket on the wearer's left and a box pleat caught under the back yoke."""
        u = np.linspace(-.055, .055, 39)
        y = top - .075
        lip = np.c_[x + .107 + u, y + 0 * u]
        grid = _between(lip - np.c_[0 * u, .130 - .018 * abs(u) / .055], lip, 47)
        yield self._patch("chest pocket", front, grid)
        yield self._welt(front, lip, .0019)
        if fine:
            for line in (lip - (0, .017), grid[1], grid[:, 1], grid[:, -2]):
                yield self._sewn(front, line)
        uv = self.flat[self.piece == back]
        x, y = (uv[:, 0].max() + uv[:, 0].min()) / 2, uv[:, 1].max() - .125
        z = np.linspace(0, -.22, 68)
        line = np.c_[x + 0 * z, y + z]
        yield self._patch("box pleat", back, _between(line - (.019, 0), line + (.019, 0), 13),
                          .0017 + .0026 * z / .22)                    # sinks into the cloth: the fold opens, nothing is sewn across its end
        open_ = z > -.125
        for side in (-1, 1):
            yield self._welt(back, (line + (side * .019, 0))[open_], .0003 + .0015 * (1 + z[open_] / .125))
        t = np.linspace(0, np.pi, 25)
        loop = np.c_[x + .012 * np.cos(t), y - .015 * np.sin(t)]
        yield self._patch("locker loop", back, _between(loop, loop * 0.65 + .35 * np.array([x, y]), 4),
                          .0018 + .004 * np.sin(t))

    def lines(self):
        """Where topstitching runs, as (piece, curve in the flat): along each hem, and beside the band and rib seams."""
        out = []
        if self.style in ("sweater", "hoodie", "tracksuit"):
            return out
        for k, name in enumerate(self.names):
            at = np.flatnonzero(self.piece == k)
            uv = self.flat[at]
            lo, hi = uv.min(0), uv.max(0)
            if name.startswith(("front", "back", "tee", "sleeve")):
                rows = (0.020, 0.024) if name.startswith(("tee", "sleeve")) else (0.020,)
                if self.style == "trousers":
                    rows = (.010, .012)
                if self.buttoned:
                    rows = (0.003, 0.062) if name.startswith("sleeve") else (0.006,)
                low = uv[:2 + np.argmax(self.seam_flat[at[1:]] == 0)]
                low = low[np.argsort(low[:, 0])]
                for up in rows:
                    out.append((k, low + (0, up)))
            if name.startswith("band"):
                for up in (0.002, hi[1] - lo[1] - 0.002):
                    out.append((k, np.array([(lo[0], lo[1] + up), (hi[0], lo[1] + up)])))
        return out

    def stitches(self, long=0.0026, space=0.0009, lift=0.00085):
        out = []
        if self.style == "shorts":
            return out
        lines = self.lines()
        hems = len(lines)
        if self.buttoned:
            k = self.names.index("tee front")
            x, top = self.flat[self.neck[0][len(self.neck[0]) // 2]]
            hem = self.flat[self.piece == k, 1].min()
            for side in (-1, 1):
                lines.append((k, np.array([[x + side * 0.0105, y] for y in (hem + 0.003, top)])))
        for row, (k, c) in enumerate(lines):
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; total = along[-1]
            starts = np.arange(0, total, long + space)
            s = (starts[:, None] + long * np.array([0.0, 0.15, 0.5, 0.85, 1.0])).ravel()
            pts = np.c_[np.interp(s, along, c[:, 0]), np.interp(s, along, c[:, 1])]
            p, ok = self.onto(k, pts, lift + (0.0011 if row >= hems else 0))
            up = np.tile([-0.2, 0.9, 1.0, 0.9, -0.2], len(starts))
            flat, _ = self.onto(k, pts, 0.0)
            p = flat + (p - flat) * up[:, None]
            visible = self.outside(p[2::5]) if hasattr(self, "outside") else np.ones(len(starts), bool)
            for i in range(len(starts)):
                if ok[5 * i:5 * i + 5].all() and visible[i]:
                    out.append(p[5 * i:5 * i + 5])
        return out

    def shirt(self, fine=True):
        yield from self._fasteners(self._shirt(fine), fine)

    def _fasteners(self, parts, fine):
        for name, v, tri in parts:
            if hasattr(self, "outside"):
                keep = self.outside(v)
                if name.endswith("button") and not keep.all():
                    continue
                tri = tri[keep[tri].any(1)]
                if not len(tri):
                    continue
            yield name, v, tri
            if fine and len(tri) and name.endswith("button"):
                yield _ties(v)

    def _shirt(self, fine):
        """The closed front is one piece in the solve. Lay the overlap and buttons on its finished surface."""
        front, back = self.names.index("tee front"), self.names.index("tee back")
        neck = self.neck
        x, top = self.flat[neck[0][len(neck[0]) // 2]]
        hem = self.flat[self.piece == front, 1].min()
        y = np.linspace(hem + 0.001, top, round((top - hem) / 0.004))
        across = np.linspace(-0.0165, 0.0165, 9)
        uv = np.stack(np.meshgrid(x + across, y), axis=-1)
        rim = self.flat[neck[0][::-1]]
        uv[-1, :, 1] = np.interp(uv[-1, :, 0], rim[:, 0], rim[:, 1])
        lift = .0015 + .00014 * np.sin(415 * y[:, None] + 96 * across) if self.rounds else .0015
        yield self._patch("placket", front, uv, lift)
        for side in (0, -1):
            yield self._welt(front, uv[:, side], 0.0016)
        if self.oxford:
            yield from self._oxford(front, back, x, top, fine)
        for at in top - .068 - np.arange(6) * min(.09, (top - hem - .088) / 5):
            yield self._button(front, x, at, 0.0015)
        for k in (back, self.names.index("sleeve L"), self.names.index("sleeve R")):
            lo, hi = self.flat[self.piece == k].min(0), self.flat[self.piece == k].max(0)
            x = np.arange(lo[0], hi[0], 0.003)
            y = hi[1] - 0.125 + 0.012 * ((x - x.mean()) / 0.18) ** 2 if k == back else x * 0 + lo[1] + 0.065
            yield self._welt(k, np.c_[x, y], 0.001)
            if k != back:
                mid = (lo[0] + hi[0]) / 2
                slit = mid + (-.032 if self.names[k] == "sleeve L" else .032)
                line = np.c_[np.linspace(slit - .009, slit + .009, 7), np.full(7, lo[1] + .065)]
                placket = _between(line, line + (0, .097), 33)
                placket[-4:, :, 1] += np.linspace(0, .009, 4)[:, None] * (1 - abs(np.linspace(-1, 1, 7)))
                yield self._patch("sleeve placket", k, placket)
                yield self._welt(k, placket[:, 0], .0018)
                if fine:
                    yield self._sewn(k, placket[:, -2])
                yield self._button(k, slit, lo[1] + .032, .0006)
        ring = self.v[self.new[np.r_[neck[0], neck[1][-2:0:-1]]]]
        yield from self._collar(np.roll(ring, -(len(neck[0]) // 2), axis=0), self.oxford)

    def _welt(self, k, uv, lift):
        """A narrow turned edge at the seam."""
        p, ok = self.onto(k, uv, lift)
        a, _ = self.onto(k, uv, 0)
        if ok.sum() < 2:
            return "edge", np.empty((0, 3)), np.empty((0, 3), int)
        side = _unit(np.cross(np.gradient(p, axis=0), p - a)) * 0.00085
        name, v, tri = _sheet("edge", np.stack([a - side, p, a + side], axis=1))
        tri = tri[ok[tri // 3].all(1)]
        keep, index = np.unique(tri, return_inverse=True)
        return name, v[keep], index.reshape(-1, 3)

    def _button(self, k, x, y, lift, name="button", size=.0106):
        uv = np.array([[x, y], [x + 0.003, y]])
        p, ok = self.onto(k, uv, lift)
        if not ok.all():
            # A dart or the end of a short opening may be very near the stud.
            uv[1, 0] -= .006
            p, ok = self.onto(k, uv, lift)
            if not ok.all():
                return name, np.empty((0, 3)), np.empty((0, 3), int)
        q, _ = self.onto(k, uv[:1], lift + 0.001)
        if name == "rivet" or (self.style == "trousers" and name == "waist button"):
            t = np.linspace(0, 2 * np.pi, 17)[:, None]
            normal = _unit(q[0] - p[0])
            across = _unit(p[1] - p[0])
            radial = np.cos(t) * across + np.sin(t) * np.cross(normal, across)
            profile = [(3.5, 0), (3.4, .8), (2, 1), (1.6, 1.8), (0, 2)]
            if name == "waist button":
                profile = [(3, 0), (3, 1.2), (7.5, 1.2), (8, 1.8), (8, 2.4),
                           (7.6, 3), (6.7, 3), (6.2, 2.5), (0, 2.4)]
            return _sheet(name, np.array([p[0] + .001 * (r * radial + h * normal) for r, h in profile]))
        return _button(p[0], q[0] - p[0], p[1] - p[0], name, size, self.turn[int(y * 1000) % 17])

    def _collar(self, ring, oxford=False):
        """Lean the stand in towards the neck, then turn the fall over the shoulder seam."""
        up = np.array([0., 0., 1.])
        centre = ring.mean(0)
        way = _unit((ring - centre) * (1, 1, 0))
        skin = self.d["body_v"][self.d["body_skin"]]
        skin = skin[np.linalg.norm(skin - centre, axis=1) < 0.16]
        # The top of the 30 mm stand swings on a circle about its foot.
        # Stop when it first touches a small ball round a skin vertex.
        roll = []
        for p, out in zip(ring, way):
            q = skin - p
            r, z = q @ out, q[:, 2]
            cosine = (np.sum(q * q, axis=1) + 0.030 ** 2 - 0.007 ** 2) / np.maximum(0.060 * np.hypot(r, z), 1e-12)
            hit = (cosine < 1) & (z > 0.012)
            angle = (np.arctan2(r[hit], z[hit]) + np.arccos(cosine[hit])).max(initial=-0.85)
            roll.append(p + 0.030 * (np.sin(angle) * out + np.cos(angle) * up))
        roll = ring + 0.030 * _unit(_smooth(np.array(roll), True, 4) - ring)
        yield _sheet("stand", np.stack([ring, roll])[:, np.r_[0:len(ring), 0]][:, ::-1])
        yield _button(0.5 * (ring[0] + roll[0]), way[0], ring[-1] - ring[1], turn=.37)

        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([roll, roll[0]]), axis=0), axis=1))]
        at = np.linspace(0.009, s[-1] - 0.009, 121)

        def along(curve):
            return np.stack([np.interp(at, s, np.r_[q, q[0]]) for q in curve.T], axis=1)

        fold, out = along(roll), _unit(along(way))
        top = np.flatnonzero((self.v[:, 2] > ring[:, 2].min() - 0.09) & (np.linalg.norm(self.v - centre, axis=1) < 0.18))

        def shoulder(p):
            i = top[np.argmin(np.sum((self.v[top] - p) ** 2, axis=1))]
            return p + (0.002 - (p - self.v[i]) @ self.n[i]) * self.n[i]

        # At the back the fall covers the stand and 8 mm of shirt beyond it.
        edge = []
        for p, u in zip(fold, out):
            q = self.v[top] - p
            cost = (np.linalg.norm(q, axis=1) - 0.039) ** 2 + (q @ np.cross(up, u)) ** 2
            i = top[np.argmin(cost + np.maximum(0.006 - q @ u, 0) ** 2)]
            edge.append(self.v[i] + 0.002 * self.n[i])
        edge = _smooth(np.array(edge), False, 60)
        across = _unit((ring[-1] - ring[1]) * (1, 1, 0))
        front = np.cross(across, up)
        for side in (-1, 1):
            a = fold if side < 0 else fold[::-1]
            b = edge if side < 0 else edge[::-1]
            length = .085 + side * .001 if oxford else .069
            angle = 32 + side if oxford else 44
            down = np.sin(np.radians(angle)) * side * across - np.cos(np.radians(angle)) * up
            tip = a[0] + length * down
            for _ in range(4):
                depth = np.clip((shoulder(tip) - a[0]) @ front, -0.03, 0.03)
                tip = a[0] + np.sqrt(length ** 2 - depth ** 2) * down + depth * front
            n = np.argmax((a[:len(at) // 2] - centre) @ (side * across))
            for i in range(n):
                b[i] = shoulder(tip + (b[n] - tip) * i / n)
            b[0] = tip
        edge = _smooth(edge, False, 60)
        rows = [fold, fold + 0.0015 * (out + up), fold + 0.003 * out]
        bow = 0.002 * np.clip(np.minimum(at - at[0], at[-1] - at) / 0.035, 0, 1)
        for t in np.linspace(0.05, 1, 20):
            rows.append((1 - t) * rows[2] + t * edge + bow[:, None] * np.sin(np.pi * t) * (out + up))
        grid = np.array(rows)
        if oxford:
            # More cloth than the buttoned point needs. Turn out over the
            # stand, then back in to meet the front at the button.
            t = np.linspace(0, 1, len(grid))[:, None]
            fullness = np.exp(-(np.minimum(at, s[-1] - at) / .064) ** 2)
            wave = np.sin(np.pi * t) * (1 - t) ** 2
            grid += (.038 * wave * fullness)[..., None] * out
            # Fasten the last few millimetres of both points to the shirt.
            for corner in (grid, grid[:, ::-1]):
                for j in range(14):
                    for i in range(7):
                        q = corner[-1-i, j]
                        weight = min(1, (7 - i) / 4) * min(1, (14 - j) / 8)
                        q += weight * (shoulder(q) - q - .0006 * front)
            for j in (4, -5):
                a, b = grid[-4, j], grid[-4, j + 1]
                normal = np.cross(b - a, grid[-3, j] - a)
                yield _button(a + .0006 * _unit(normal), normal, b - a, "point button", .008, j)
        if getattr(self, "rounds", 0):
            grid[-1] += (.00016 * np.sin(485 * at + np.sin(173 * at)))[:, None] * out
        fall = _sheet("fall", grid)
        yield fall
        yield _topstitch(grid, fall[2])


def _topstitch(grid, tri):
    """Trace the 5 mm line on the fall, turning the corners where the two offsets meet."""
    v = grid.reshape(-1, 3)
    edge = np.vstack([grid[:, 0], grid[-1, 1:], grid[-2::-1, -1]])
    distance = np.full(len(v), np.inf)
    for p, step in zip(edge, np.diff(edge, axis=0)):
        q = v - p
        t = np.clip(q @ step / max(step @ step, 1e-12), 0, 1)
        distance = np.minimum(distance, np.linalg.norm(q - t[:, None] * step, axis=1))
    # Each triangle cut by the line gives one short length of thread.
    a, b = tri, np.roll(tri, -1, axis=1)
    cut = (distance[a] < 0.005) != (distance[b] < 0.005)
    a, b = a[cut], b[cut]
    t = (0.005 - distance[a]) / (distance[b] - distance[a])
    normals = _unit(np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0))).reshape(-1, 3)
    n = _unit(normals[a] + t[:, None] * (normals[b] - normals[a]))
    p = v[a] + t[:, None] * (v[b] - v[a]) + 0.0007 * n
    side = 0.00022 * _unit(np.cross(np.repeat(p[1::2] - p[::2], 2, axis=0), n))
    i = np.arange(0, 2 * len(p), 4)
    return "stitch", np.stack([p - side, p + side], axis=1).reshape(-1, 3), np.vstack([np.c_[i, i + 1, i + 2], np.c_[i + 1, i + 3, i + 2]])


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _clip(points, distance):
    """Keep the positive half of each triangle, interpolating along the cut edges."""
    inside = distance >= 0
    count = inside.sum(1)
    row = np.flatnonzero((count == 1) | (count == 2))
    one = count[row] == 1
    i = (inside[row] == one[:, None]).argmax(1)
    order = (i[:, None] + np.arange(3)) % 3
    a, b, c = points[row[:, None], order].transpose(1, 0, 2)
    u, v, w = distance[row[:, None], order].T
    p = a + (b - a) * (u / (u - v))[:, None]
    q = a + (c - a) * (u / (u - w))[:, None]
    return np.concatenate([points[count == 3], np.stack([a, p, q], 1)[one],
                           np.stack([p, b, c], 1)[~one], np.stack([p, c, q], 1)[~one]])


def _sheet(name, grid):
    """Rows of a strip, joined with triangles."""
    n, m = grid.shape[:2]
    i = np.arange(n * m).reshape(n, m)[:-1, :-1].ravel()
    return name, grid.reshape(-1, grid.shape[-1]), np.vstack([np.c_[i, i + 1, i + m], np.c_[i + 1, i + m + 1, i + m]])


def _between(a, b, rows):
    t = np.linspace(0, 1, rows)[:, None, None]
    return a + t * (b - a)


def _thread(name, curves, width=.00024):
    """A batch of short threads, each with a triangular section."""
    tangent = _unit(np.gradient(curves, axis=1))
    side = width * _unit(np.cross(tangent, [.38, .59, .71]))
    up = .866 * np.cross(tangent, side)
    v = np.stack([curves + side, curves - .5 * side + up, curves - .5 * side - up, curves + side], 2)
    m = curves.shape[1]
    tri = _sheet(name, np.empty((m, 4, 3)))[2]
    return name, v.reshape(-1, 3), (tri + 4 * m * np.arange(len(v))[:, None, None]).reshape(-1, 3)


def _button(p, normal, across, name="button", size=.0106, turn=0.):
    """A dished rim. Each quadrant surrounds one drilled hole."""
    n = _unit(normal)
    b = _unit(np.cross(n, across))
    a = np.cross(b, n)
    def ray(t):
        t = np.asarray(t)[..., None] + turn
        return np.cos(t) * a + np.sin(t) * b
    t = np.linspace(0, 2 * np.pi, 33)
    profile = [(3.5, 0), (4.8, 0), (5.3, .45), (5.3, 1.9), (4.9, 2.4), (4, 2.4), (3.5, 1.8)]
    grids = [np.array([r * ray(t) + z * n for r, z in profile])]
    for angle in np.arange(4) * np.pi / 2:
        arc = 3.5 * ray(angle + t[:9])
        border = np.vstack([np.linspace(0 * a, arc[0], 5)[:-1], arc, np.linspace(arc[-1], 0 * a, 5)[1:]])
        centre = 1.85 * ray(angle + np.pi / 4)
        hole = centre + .66 * _unit(border - centre)
        grids.append(np.stack([border + 1.8 * n, hole + 1.8 * n, hole, border]))
    parts = [_sheet(name, grid) for grid in grids]
    offsets = np.cumsum([0] + [len(v) for _, v, _ in parts])
    return name, p + (size / 10.6) * np.vstack([v for _, v, _ in parts]), np.vstack([t + i for i, (_, v, t) in zip(offsets, parts)])


def _ties(v):
    """Two bars drawn through opposite pairs of holes."""
    holes = v[7 * 33:].reshape(4, 4, 17, 3)
    top = holes[:, 1, :-1].mean(1)
    up = (holes[:, 1] - holes[:, 2]).mean(1)
    return _thread("thread", np.stack([top[:2] - .5 * up[:2], top[:2] + .24 * up[:2],
                                      top[2:] + .24 * up[2:], top[2:] - .5 * up[2:]], 1), .00033)


def _neckline(d):
    """Each outline runs from the left shoulder to the right around the neck."""
    names = list(d["tee_seam_names"])
    ties, seam = d["tee_ties"], d["tee_seam"]
    left = ties[seam == names.index("shoulder L")][-1]
    right = ties[seam == names.index("shoulder R")][0]
    return [np.arange(a, b + 1) for a, b in zip(left, right)]


def above_collar(worn, fade=0.012):
    """How much of each skin vertex may still be moved once the clothes are on: 1 above the collar, 0 from its edge down.
    Bones of the neck and collar that are sculpted afterwards would otherwise come through the cloth."""
    ribs = [i for i, n in enumerate(worn["tee_piece_names"]) if str(n).startswith("rib")] if "tee_piece_names" in worn else []
    skin = np.asarray(worn["body_v"], float)
    if str(worn.get("tee_style", "")) in ("shirt", "shirt_dress"):
        ring = np.asarray(worn["tee_v"], float)[np.concatenate(_neckline(worn))] + (0, 0, 0.030)
    elif ribs:
        ring = np.asarray(worn["tee_v"], float)[np.isin(worn["tee_piece"], ribs)]
    else:
        return np.ones(len(skin))
    away = np.arctan2(*(ring[:, :2] - ring[:, :2].mean(axis=0)).T)
    here = np.arctan2(*(skin[:, :2] - ring[:, :2].mean(axis=0)).T)
    edges = np.linspace(-np.pi, np.pi, 25)                              # the height of the edge, by direction from the middle of the neck
    middle = 0.5 * (edges[1:] + edges[:-1])
    top = np.array([ring[np.abs((away - a + np.pi) % (2 * np.pi) - np.pi) < 0.3, 2].max(initial=ring[:, 2].min()) for a in middle])
    return np.clip((skin[:, 2] - np.interp(here, middle, top, period=2 * np.pi)) / fade, 0.0, 1.0)
