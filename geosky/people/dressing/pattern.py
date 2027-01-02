"""Cutting patterns drafted from tape measures, meshed, and hung flat in front of and behind the body.

    g = trousers(m, girth, body);  g = tee(m, body)        # Garment: pieces, seams, and how to start

Own drafts from ordinary block-cutting rules (quarter of the hip plus ease, fork, darts, sleeve cap matched to the
armhole). Lengths in meters. A piece is cut in its own plane, u to the person's left and v up; that flat shape is the
rest shape and the UV map. Runs of an outline that are sewn together get the same number of edges, so every seam is
vertex to vertex. NumPy and SciPy only (no Triangle: its licence forbids commercial use).
"""
import numpy as np
from .geometry import Points, delaunay, monotone
from .measure import girth as circumference


# ---------------------------------------------------------------- curves
def bezier(*p, n=60):
    p = np.asarray(p, float)
    t = np.linspace(0, 1, n)[:, None]
    while len(p) > 1 and p.ndim == 2:
        p = p[:, None, :] * np.ones((1, n, 1))
    while len(p) > 1:
        p = p[:-1] * (1 - t) + p[1:] * t
    return p[0]


def line(a, b):
    return np.array([a, b], float)


def through(points, n=80):
    """A smooth curve v -> u through points given as (u, v), v rising."""
    p = np.asarray(points, float)
    v = np.linspace(p[0, 1], p[-1, 1], n)
    return np.c_[monotone(p[:, 1], p[:, 0], v), v]


def length(c):
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())


def resample(c, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n + 1)
    return np.c_[np.interp(s, d, c[:, 0]), np.interp(s, d, c[:, 1])]


def cells(c, h):
    return max(2, int(round((c if np.isscalar(c) else length(c)) / h)))


# ---------------------------------------------------------------- one piece of cloth
def inside(p, ring):
    a, b = ring, np.roll(ring, -1, axis=0)
    up = (a[None, :, 1] > p[:, None, 1]) != (b[None, :, 1] > p[:, None, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        x = a[None, :, 0] + (p[:, None, 1] - a[None, :, 1]) * (b - a)[None, :, 0] / (b - a)[None, :, 1]
    return (up & (p[:, None, 0] < x)).sum(axis=1) % 2 == 1


class Piece:
    """runs: [(name, curve, edges)] in order round the piece, counter-clockwise."""

    def __init__(self, name, runs, h, press=False):
        self.name, self.runs, ring = name, {}, []
        total = sum(n for _, _, n in runs)
        for key, curve, n in runs:
            k = len(ring)
            ring += list(resample(np.asarray(curve, float), n)[:-1])
            self.runs[key] = [(k + i) % total for i in range(n + 1)]
        ring = np.array(ring)
        lo, hi = ring.min(0), ring.max(0)
        rows = np.arange(lo[1] - h, hi[1] + h, h * 0.8660254)
        cols = np.arange(lo[0] - h, hi[0] + h, h)
        grid = np.array([(x + (0.5 * h if k % 2 else 0), y) for k, y in enumerate(rows) for x in cols])
        grid = grid[inside(grid, ring)]
        dense = np.vstack([ring, 0.5 * (ring + np.roll(ring, -1, axis=0))])
        grid = grid[Points(dense).query(grid)[0] > 0.62 * h]
        if press:                                                   # one straight row of edges up the grain from mid-hem
            mid = self.runs["hem"][len(self.runs["hem"]) // 2]
            x, y = ring[mid]
            line = np.arange(y + h, -0.035, h)
            fold = np.c_[np.full(len(line), x), line]
            strip = np.vstack([fold, fold - (h, 0), fold + (h, 0)])
            grid = grid[Points(strip).query(grid)[0] > 0.75 * h]
            self.runs["crease"] = [mid, *range(len(ring), len(ring) + len(line))]
            grid = np.vstack([strip, grid])
        self.uv = np.vstack([ring, grid])
        tri = delaunay(self.uv)
        tri = tri[inside(self.uv[tri].mean(axis=1), ring)]
        a, b, c = (self.uv[tri[:, k]] for k in range(3))
        area = 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
        tri = tri[np.abs(area) > 1e-9]
        area = area[np.abs(area) > 1e-9]
        tri[area < 0] = tri[area < 0][:, ::-1]
        self.tri = tri
        e = {tuple(sorted(x)) for t in tri for x in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        lost = [i for i in range(len(ring)) if tuple(sorted((i, (i + 1) % len(ring)))) not in e]
        if lost:
            raise ValueError(f"{name}: {len(lost)} border edges are missing from the mesh, near {ring[lost[0]].round(3)}")
        self.border = len(ring)
        self.xyz = None

    def mirrored(self, name):
        m = Piece.__new__(Piece)
        m.name, m.runs, m.border = name, {k: list(r) for k, r in self.runs.items()}, self.border
        m.uv, m.tri = self.uv * (-1, 1), self.tri[:, ::-1].copy()
        m.xyz = None if self.xyz is None else self.xyz * (-1, 1, 1)
        return m

    def flat(self, y, du=0.0, dz=0.0):
        self.xyz = np.c_[self.uv[:, 0] + du, np.full(len(self.uv), y), self.uv[:, 1] + dz]
        return self


class Garment:
    def __init__(self, name, style=None):
        self.style = style or name
        self.name, self.pieces, self.seams = name, [], []

    def add(self, *pieces):
        self.pieces += pieces
        return pieces

    def sew(self, name, a, run_a, b, run_b, flip=False):
        """run_a and run_b are run names or vertex lists, matched in order (flip turns b round)."""
        ra = a.runs[run_a] if isinstance(run_a, str) else run_a
        rb = b.runs[run_b] if isinstance(run_b, str) else run_b
        rb = rb[::-1] if flip else rb
        if len(ra) != len(rb):
            raise ValueError(f"{self.name}, {name}: {len(ra)} against {len(rb)} vertices")
        self.seams.append((name, a, ra, b, rb))

    def report(self):
        out = {}
        for name, a, ra, b, rb in self.seams:
            la, lb = length(a.uv[ra]), length(b.uv[rb])
            out[name] = (round(la * 100, 1), round(lb * 100, 1), round((la / lb - 1) * 100, 1))
        return out

    def arrays(self):
        """One mesh: flat rest shape (pieces side by side), start, triangles, piece of each vertex, seams."""
        uv, xyz, tri, piece, at, shift = [], [], [], [], {}, 0.0
        n = 0
        for k, p in enumerate(self.pieces):
            at[id(p)] = n
            uv.append(p.uv + (shift - p.uv[:, 0].min(), 0))
            shift += np.ptp(p.uv[:, 0]) + 0.05
            xyz.append(p.xyz)
            tri.append(p.tri + n)
            piece += [k] * len(p.uv)
            n += len(p.uv)
        ties, seam, root = [], [], list(range(n))

        def find(x):
            while root[x] != x:
                root[x] = root[root[x]]
                x = root[x]
            return x

        for k, (name, a, ra, b, rb) in enumerate(self.seams):
            for i, j in zip(ra, rb):
                i, j = i + at[id(a)], j + at[id(b)]
                # where several seams meet in a corner the last tie of the ring adds nothing, and once the others have
                # become one vertex it has no length, which stops the solver with a NaN
                a_, b_ = find(i), find(j)
                if a_ != b_:
                    root[b_] = a_
                    ties.append((i, j))
                    seam.append(k)
        return dict(uv=np.vstack(uv), start=np.vstack(xyz), tri=np.vstack(tri), piece=np.array(piece), ties=np.array(ties),
                    seam=np.array(seam), piece_names=np.array([p.name for p in self.pieces]),
                    seam_names=np.array([s[0] for s in self.seams]),
                    border=np.concatenate([np.arange(len(p.uv)) < p.border for p in self.pieces]))


# ---------------------------------------------------------------- what the cutter needs to know of the body
LONG = 0.105                                                        # a long sleeve is cut this much longer than the level arm: when it hangs, the cloth goes round the shoulder


class Form:
    """The body as it stands for sewing: how far it reaches forward and back between two levels."""

    def __init__(self, v, tris):
        self.v, self.tris = v, tris

    def reach(self, z0, z1, x=9.0):
        p = self.v[(self.v[:, 2] > z0) & (self.v[:, 2] < z1) & (np.abs(self.v[:, 0]) < x)]
        return p[:, 1].min(), p[:, 1].max()

    def points(self, center, radius):
        """Corners, edge middles and centers of the skin's triangles within ``radius`` of ``center``."""
        t = self.v[self.tris]
        t = t[np.linalg.norm(t[:, 0] - center, axis=1) < radius]
        return np.vstack([t.reshape(-1, 3), 0.5 * (t + np.roll(t, 1, 1)).reshape(-1, 3), t.mean(axis=1)])


# ---------------------------------------------------------------- trousers
def arched(a, b, up):
    """From a to b, ``up`` higher in the middle, and level where it meets the seams."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / 4
    return np.vstack([bezier(a, a + d, a + 1.1 * d + (0, up), a + 2 * d + (0, up)), bezier(a + 2 * d + (0, up), b - 1.1 * d + (0, up), b - d, b)[1:]])


def trousers(m, girth, form, leg_mid, h=0.012, ease=0.052, knee=0.240, hem=0.225, drop=0.035, band=0.036, clear=0.016, way=None, longer=0.0, under=None, ground=0.0, tailored=False, style="trousers", high_waist=False):
    """Two fronts, two backs with a dart each, a waistband in two halves.
    With ``tailored``, a higher, narrower band and straight legs marked for pressing.
    Styles "wide" and "shorts" keep the width of the thigh down to the hem.
    ``leg_mid(z)`` is the x of the middle of the left leg in the sewing pose: the pieces lie along the legs.
    ``girth(z)`` measures the body at a level; ``drop`` is how far below the natural waist the band's top sits.
    ``under`` (height, dip, girth, y of the hip joint) is where the band rests under a full belly, lower in front than behind.
    ``ground`` is the height of the ground: below zero for someone in shoes, by their soles. The hem is a little higher in front,
    where it meets the instep; worn, the back ends 2 to 4 cm above the ground, as the leg takes up some length."""
    L = m["_levels"]
    tailored = tailored or style == "tailored"
    if tailored:
        drop, band = 0.010, 0.028
    if style == "wide":
        drop, ease = 0.005, 0.080
    elif style == "shorts":
        drop, band, ease = 0.030, 0.040, 0.085
    # New cuts
    if style == "track_pants":
        drop, band, ease = .027, .041, .071
        knee, hem = .218, max(.157, m["_knee"] / 200 - .022)
    # End cuts
    given = drop
    fork = L["crotch"] - 0.022
    full = max(girth(z) for z in np.linspace(L["hips"] - 0.04, L["hips"] + 0.06, 6))
    if high_waist:                                                 # a low band slid past the widest part of the belly
        drop = 0.010
    elif under is not None:
        drop = L["waist"] - under[0] - 0.5 * band
    else:
        drop += 0.045 * float(np.clip((girth(L["waist"] - drop) / full - 0.84) / 0.10, 0, 1))    # a waist nearly as wide as the hips holds lower down
    top_z = L["waist"] - drop                                       # top of the band
    top = top_z - band - fork                                       # rise of the panels
    hem_v = ground + (0.002 if ground < 0 else 0.020) - fork         # at the sides; barefoot it stays off the ground
    if style == "wide" and ground < 0:
        hem_v += 0.022                                            # a wide leg hangs outside the heel
    hip = max(girth(z) for z in np.linspace(L["hips"] - 0.04, L["hips"] + 0.06, 6))
    hip_v = min(max(L["hips"] - fork, 0.08), top - 0.05 if under is None else top - 0.05 - 0.17 * under[1])
    waist = girth(top_z - 0.5 * band)
    if under is not None:
        waist = under[2]
    waist += 0.006 - 0.022 * float(np.clip((waist / hip - 0.84) / 0.10, 0, 1))     # a waist as wide as the hips holds nothing up: worn with a belt drawn in
    if style == "wide":
        # Keep the weight of a full leg from pulling the band down a straight hip.
        waist = min(waist, 0.965 * girth(top_z - band - 0.020))
    belt = waist
    if style == "shorts":                                       # gather the woven waist onto a shorter elastic band
        belt, waist = 0.975 * waist, 1.045 * waist
        hem_v = -0.160
    # New cuts
    if style == "track_pants":
        belt, waist = .977 * waist, 1.03 * waist
        hem_v = L["ankle"] - fork - .027 + m.get("_raise_hem", 0)
    # End cuts
    quarter = (hip + ease) / 4
    y_front, y_back = form.reach(0.0, top_z + 0.05, 0.45)
    y_back += 0.012 if ground < 0 else 0.0                          # behind the soles of the pointed feet
    tilt = {"front": 0.0, "back": 0.022}                            # how far the middle of front and back is above the side; the back rises to cover the seat
    if under is not None:
        y_belly, y_loin = form.reach(under[0] - 0.04, under[0] + 0.01, 0.12)
        tilt = {"front": -under[1] * (under[3] - y_belly), "back": max(0.022, under[1] * (y_loin - under[3]))}

    knee_v = L["knee"] - fork + 0.02
    knee = max(knee, m["_knee"] / 200 + 0.03) + 0.0
    if tailored:
        hem = knee
        hem_v += 0.012
    f_fork, b_fork = 0.055 * hip + 0.25 * longer, 0.105 * hip + 0.25 * longer
    if style in ("wide", "shorts"):
        # A full leg from the hip, with enough room around the thigh to run.
        hem = max((quarter + 0.5 * (f_fork + b_fork)) - 0.018, m["leg_circ"] / 200 + 0.030)
        if style == "wide" and ground < 0:
            # Long, narrow legs catch at the heel. Lift the hem as the opening narrows.
            hem_v += max(0.0, 0.42 * fork - hem)
    pieces = {}
    seam_len = {}
    for which in ("front", "back"):
        s = -1 if which == "front" else 1
        wide = quarter + s * 0.006
        fk = f_fork if which == "front" else b_fork
        lean = 0.010 if which == "front" else np.tan(np.radians(11)) * (top - 0.08)
        lift = tilt[which] + (0.5 * longer if which == "front" else 0.0)
        crease = 0.5 * (wide - f_fork) if which == "front" else 0.5 * (wide - f_fork) - 0.004
        hk, hh = 0.5 * knee + s * 0.008, 0.5 * hem + s * 0.008
        room = (wide - lean if under is None else np.hypot(wide - lean, lift)) - waist / 4                              # what has to go at the waist
        side_in = float(np.clip(room * 0.55, -0.03, 0.032))
        dart = room - side_in
        if dart < 0.008:
            side_in, dart = side_in + dart, 0.0
        # between hip and waist the side follows the body level by level: its girth there and an ease that grows toward the hip,
        # beside what the dart and the slant of the center line take
        deep = (0.085 if which == "front" else 0.115) * float(np.clip(1.25 - 6.0 * side_in, 0.75, 1.0))
        slope = [(wide, hip_v)]
        for t in (0.25, 0.5, 0.75, 0.9):
            lev = hip_v + t * (top - hip_v)
            room = 0.012 + (ease - 0.012) * (1 - t)
            x = 0.25 * (girth(fork + lev) + room) + s * 0.006 * (1 - t) + lean * np.clip((lev - 0.8 * hip_v) / (top - 0.8 * hip_v), 0, 1) ** 1.5 \
                + dart * np.clip(1 - (top - lev) / deep, 0, 1)
            slope.append((float(np.clip(x, wide - side_in if side_in > 0 else wide, slope[-1][0] if side_in > 0 else wide - side_in)), lev))
        slope = np.array([(wide - 0.005, 0.45 * hip_v), *slope, (wide - side_in, top)])
        for _ in range(2):                                          # no corners in a seam
            slope[1:-1, 0] = 0.25 * slope[:-2, 0] + 0.5 * slope[1:-1, 0] + 0.25 * slope[2:, 0]
        if style in ("wide", "shorts"):
            outside = wide - 0.005
            inside = outside - hem - s * 0.016
            side = through([(outside, hem_v), *slope])
            inseam = through([(inside, hem_v), (inside, -0.105), (-fk, 0.0)])
        else:
            side = through([(crease + hh, hem_v), (crease + hk, knee_v), (wide - 0.021, -0.07), *slope])
            inseam = through([(crease - hh, hem_v), (crease - hk, knee_v), (0.45 * (crease - hk) - 0.55 * fk + 0.004, -0.10), (-fk, 0.0)])
        w0, w1 = side[-1], np.array([lean, top + lift])             # waist from the side to the center
        rise = np.vstack([bezier(w1, (0.35 * lean, 0.5 * (min(top, w1[1]) + hip_v)), (0, max(hip_v * 0.8, 0.06))),
                          bezier((0, max(hip_v * 0.8, 0.06)), (0.0, 0.012), (-0.45 * fk, 0.0), (-fk, 0.0))[1:]])
        arch = 0.025 if tailored else 0.055
        # New cuts
        if style == "track_pants":
            arch = .009
        # End cuts
        if style == "wide":
            arch = 0.032
        elif style == "shorts":
            arch = 0.0
        pieces[which] = dict(side=side, inseam=inseam, rise=rise, w0=w0, w1=w1, dart=dart, deep=deep, hem=arched(inseam[0], side[0], arch if which == "front" else -0.005))
        seam_len[which] = (length(side), length(inseam))
    # the crotch seam has to reach from waist to waist round belly and seat (``way(z)``), or it pulls the band down as it closes
    if way is not None and longer == 0.0:
        short = way(top_z - band) + 0.010 - sum(length(p["rise"]) for p in pieces.values())
        if short > 0.0:
            return trousers(m, girth, form, leg_mid, h, ease, knee, hem, given, band, clear, way, short, under, ground, tailored, style, high_waist)
    n_side = cells(max(seam_len["front"][0], seam_len["back"][0]), h)
    n_in = cells(max(seam_len["front"][1], seam_len["back"][1]), h)
    n_quarter = cells(waist / 4, h)
    g = Garment("trousers", "tailored" if tailored else style)
    made = {}
    for which, y in (("front", y_front - clear), ("back", y_back + clear)):
        p = pieces[which]
        w = p["w1"] - p["w0"]
        along = w / np.linalg.norm(w)
        n1 = max(2, n_quarter // 2)
        n_hem = cells(p["hem"], h)
        if tailored:
            n_hem += n_hem % 2
        runs = [("hem", p["hem"], n_hem), ("side", p["side"], n_side)]
        if p["dart"] > 0:
            keep = np.linalg.norm(w) - p["dart"]
            a = p["w0"] + along * keep * (n1 / n_quarter)
            b = a + along * p["dart"]
            deep = p["deep"]
            down = np.array([along[1], -along[0]])
            down = down if down[1] < 0 else -down
            tip = 0.5 * (a + b) + down * deep
            nd = cells(deep, h)
            runs += [("waist out", line(p["w0"], a), n1), ("dart out", line(a, tip), nd), ("dart in", line(tip, b), nd),
                     ("waist in", line(b, p["w1"]), n_quarter - n1)]
        else:
            runs += [("waist out", line(p["w0"], p["w0"] + w * (n1 / n_quarter)), n1),
                     ("waist in", line(p["w0"] + w * (n1 / n_quarter), p["w1"]), n_quarter - n1)]
        runs += [("rise", p["rise"], cells(p["rise"], h)), ("inseam", p["inseam"][::-1], n_in)]
        left = Piece(f"{which} L", runs, h, press=tailored)
        # every level of the piece is moved sideways to the middle of the leg at that level, so that the ties of side seam
        # and inseam pass beside the leg and not through it; the fork stays clear of the middle of the body
        u, w = left.uv.T
        lev = np.linspace(hem_v, 0.0, 40)
        low = np.interp(lev, p["inseam"][:, 1], p["inseam"][:, 0])
        high = np.interp(lev, p["side"][:, 1], p["side"][:, 0])
        at_fork = 0.004 + fk
        move = np.maximum(leg_mid(lev + fork) - 0.5 * (low + high), 0.004 - low)
        k = np.clip(lev / -0.32, 0, 1); k = k * k * (3 - 2 * k)
        move = k * move + (1 - k) * at_fork
        move = np.maximum(move, 0.004 - low)
        for _ in range(4):
            move[1:-1] = 0.25 * move[:-2] + 0.5 * move[1:-1] + 0.25 * move[2:]
        left.xyz = np.c_[u + np.interp(w, lev, move), np.full(len(u), y), fork + w]
        # A lengthened fork sets the panels well outside the band. Bring the rise back towards the centre
        # above the fork, so the band ends meet the side seams without turning under them.
        if 0.5 * longer > tilt["back"]:
            left.xyz[:, 0] -= np.clip(w / top, 0, 1) * (move[-1] - 0.004)
        right = left.mirrored(f"{which} R")
        if which == "back":
            left.tri, right.tri = left.tri[:, ::-1], right.tri[:, ::-1]
        g.add(left, right)
        made[which] = (left, right)
    nb = cells(band, min(h, 0.012))
    bands = {}
    for which, y in (("front", y_front - clear), ("back", y_back + clear)):
        half = belt / 4
        runs = [("foot R", line((-half, 0), (0, 0)), n_quarter), ("foot L", line((0, 0), (half, 0)), n_quarter),
                ("end L", line((half, 0), (half, band)), nb), ("top", line((half, band), (-half, band)), 2 * n_quarter),
                ("end R", line((-half, band), (-half, 0)), nb)]
        b = Piece(f"band {which}", runs, h)
        b.flat(y, dz=max(p.xyz[:, 2].max() for p in made[which]) + 0.005)
        if which == "back":
            b.tri = b.tri[:, ::-1]
        g.add(b)
        bands[which] = b
    for k, tag in enumerate("LR"):
        f, b = made["front"][k], made["back"][k]
        g.sew(f"side {tag}", f, "side", b, "side")
        g.sew(f"inseam {tag}", f, "inseam", b, "inseam")
        for which, p in (("front", f), ("back", b)):
            if "dart in" in p.runs:
                g.sew(f"dart {which} {tag}", p, "dart out", p, "dart in", flip=True)
            foot = bands[which].runs[f"foot {tag}"]
            foot = foot[::-1] if tag == "L" else foot               # from the side to the center
            n1 = len(p.runs["waist out"])
            g.sew(f"waist {which} {tag} out", p, "waist out", bands[which], foot[:n1])
            g.sew(f"waist {which} {tag} in", p, "waist in", bands[which], foot[n1 - 1:])
        g.sew(f"band side {tag}", bands["front"], f"end {tag}", bands["back"], f"end {tag}")
    g.sew("front rise", made["front"][0], "rise", made["front"][1], "rise")
    g.sew("back rise", made["back"][0], "rise", made["back"][1], "rise")
    g.info = dict(waist=belt, hip=hip, fork=fork, band_z=top_z - 0.5 * band, low=top_z + tilt["front"] - band, y=(y_front - clear, y_back + clear))
    # A full belly pulls the lower edge of a straight band tight before the four corners can meet.
    if 0.5 * longer > tilt["back"] and girth(top_z - band) > 1.04 * waist:
        g.info["sew_ease"] = 1.06
    return g


# ---------------------------------------------------------------- T-shirt
def tee(m, form, arm, over=None, girth=None, way=None, share=0.57, h=0.012, ease=0.105, below_hips=-0.020, sleeve=0.105, clear=0.030, rib=0.020, style="tee", refit=False):
    """Jersey top with a neck rib. The tank binds the armholes in place of sleeves.
    ``arm`` is (shoulder joint, elbow joint, skin vertices of the left arm) in the sewing pose.
    ``way`` is how much longer a tape over chest and belly, and one over the back, is than the straight drop to the hips.
    ``share`` is the part of the bust's girth that lies in front of the arm: 0.57 in men, 0.62-0.66 in women.
    ``over`` is (front y, back y, lowest height of the waistband) of what is worn beneath: the shirt starts outside it, or it
    would be tucked in, and covers its band."""
    L = m["_levels"]
    # how much narrower the waist is than the chest and hips, beyond what is usual in a man: 0 straight, 1 fully shaped
    curvy = float(np.clip((min(m["bust"], m["hips"]) - m["waist"] - 22) / 6, 0, 1)) * float(np.clip((m["hips"] - m["bust"]) / 4, 0, 1))
    tank, oversized = style == "tank", style == "oversized"
    shirt = style == "shirt"
    # New cuts
    if style == "shirt_dress":
        shirt = True
    # End cuts
    if shirt:
        ease, below_hips = 0.088, 0.014
    if tank:
        ease, rib, below_hips = 0.035, 0.014, 0.010
    elif oversized:
        ease, below_hips = 0.255, -0.065
    # New cuts
    knit = style in ("sweater", "hoodie", "tracksuit")
    if knit:
        ease, below_hips, rib = .154, .012, .025
        if style == "tracksuit":
            ease, below_hips, rib = .128, .007, .013
        if style == "hoodie":
            ease, below_hips, rib = .228, -.020, .019
    # End cuts
    chest = max(m["bust"], m["_belly"]) / 100 + ease
    if oversized:
        chest = max(chest, m["hips"] / 100 + 0.160)
    quarter = chest / 4
    hps = L["neck"] + 0.012                                         # height of the neck point of the pattern
    x_neck = 1.25 * L["x_neck"] + 0.012                             # the seam of the collar; its inner edge lies ``rib`` nearer
    if shirt:
        x_neck = L["x_neck"] + 0.005
    # a full chest over narrow shoulders gets a dropped shoulder, or the spare width bunches up under the arm
    x_tip = max(L["x_shoulder"] + 0.012, quarter - 0.078)
    if tank:
        x_neck += 0.014
        x_tip = x_neck + 0.053
    elif oversized:
        x_tip = max(x_tip, L["x_shoulder"] + 0.072)
    z_tip = hps - (x_tip - x_neck) * np.tan(np.radians(min(max(m["shoulder_incl"], 14), 24)))
    z_under = min(L["armpit"] - 0.050, z_tip - 0.19)     # 20 mm higher and two of the men stretch it past what the jersey gives
    if tank:
        z_under = L["armpit"] - (0.060 if refit else 0.022)     # give a strained binding a longer curve
    elif oversized:
        z_under -= 0.024
    shape = float(np.clip((m["hips"] - m["bust"]) / 6, 0, 1))
    if tank:
        shape *= float(np.clip((m["waist"] / m["hips"] - 0.75) / 0.07, 0, 1))
        below_hips += 0.035 * shape                              # stop above a full seat or the back rides up
    z_hem = L["hips"] + below_hips + 0.015 * curvy
    if over is not None:
        z_hem = min(z_hem, over[2] - 0.045)
    # A shirt that widens over the hips can come in further at the waist.
    at_hem = (m["hips"] / 100 + 0.030) / 4 if tank else quarter
    if over is not None:                                            # wide enough to close round what is worn beneath
        under = max(girth(z) for z in np.linspace(z_hem - 0.01, max(z_hem + 0.06, L["hips"] + 0.03), 7))
        at_hem = (under + (0.048 if tank else 0.070)) / 4
    # Bring the sides in below the chest, leaving room to pull the shirt over it.
    z_waist = max(L["waist"] + 0.01, z_hem + 0.10)
    waist = max(at_hem - 0.035 - 0.020 * shape, (m["waist"] / 100 + 0.200 - 0.050 * shape) / 4,
                m["bust"] / (400 + 40 * shape))
    waist = min(waist, 0.5 * (at_hem + quarter))
    if oversized:
        at_hem = max(at_hem, quarter - 0.012)
        waist = 0.5 * (quarter + at_hem)
    elif tank:
        waist = max((m["waist"] / 100 + 0.075) / 4, quarter * 0.83)
        # Over a very hollow back, a deep waist curve catches on the seat.
        hollow = max(0.64 * m["hip_back_width"] - m["waist_back_width"], 0) / 100
        waist += min(0.025, 3 * hollow)
        if girth is not None:                                    # leave room to settle over the high hip
            waist = max(waist, (girth(z_waist - 0.060) + 0.025 * shape) / 4)
    elif shirt:                                                     # a tight waist catches on a full seat
        hollow = max(0.70 * m["hips"] - m["waist"], 0) / 100
        waist += shape * min(0.014, hollow - 0.005)
    # New cuts
    if knit:
        waist = max(waist, quarter - .012, at_hem + .009)
        at_hem -= .012
        if style == "hoodie":
            at_hem = max(at_hem, quarter - .032)
            waist = max(waist, quarter - .004)
    # End cuts
    # Leave the last few centimeters straight so the hem does not kick out at the sides.
    knots = [(at_hem, z_hem), (at_hem, z_hem + 0.040), (waist, z_waist), (quarter, z_under)]
    # a waist narrower than the bust is caught there on its way down, with the hem far too high: such a shirt is sewn wide
    # and comes in to its own width once it hangs
    wide = float(np.clip((m["bust"] / 100 + 0.030) / (4 * min(x for x, _ in knots)), 1.0, 1.16))
    more = float(np.clip(share - 0.57, 0, 0.09)) * m["bust"] / 100 / 2     # a front fuller than a back gets more width, tapering to the hem
    sides = {}
    for which, sign in (("front", 1), ("back", -1)):
        t = lambda z: float(np.clip((z - z_hem) / (z_under - z_hem), 0, 1))
        sides[which] = through([(x + sign * more * t(z), z) for x, z in knots])
    side = sides["front"]
    # bust or belly takes up length: without it the front hem is lifted and stands off like a bell
    longer = (way[0] - way[1] if way is not None else 0.35 * (m["bust"] - m["waist"] - 20) / 100) + 0.001 * curvy
    dip = float(np.clip(longer, 0, 0.065))
    # a full bust gets a dart from the side seam: it takes the length the front needs over the bust away again at the side
    take = min(dip, 0.050) if share > 0.56 and dip > 0.015 else 0.0
    z_dart = min(L["bust"] - 0.010, z_under - 0.045)
    half = bezier((0, z_hem - dip), (0.45 * at_hem, z_hem - dip), (0.60 * at_hem, z_hem - take), (at_hem, z_hem - take))
    hem = {"front": np.vstack([(half * (-1, 1))[::-1], half[1:]]), "back": line((-at_hem, z_hem), (at_hem, z_hem))}
    if shirt:                                                       # a longer front over the fly
        hem["front"][:, 1] -= 0.023 * (1 - (hem["front"][:, 0] / at_hem) ** 2)
    # New cuts
    if knit:
        # A raglan sleeve runs up the slope to within two rows of the neck rib.
        x_tip = x_neck + .024
        z_tip = hps - .009
    # End cuts
    n_side, n_sh = cells(side, h), cells(np.hypot(x_tip - x_neck, hps - z_tip), h)
    # above the chest a front is cut shorter than a back, or the difference folds over below the collar
    short = {"front": 0.013 + 0.021 * curvy, "back": 0.0}
    if tank:
        short["back"] = 0.020 * shape
    elif refit and style == "tee":                              # take out a fold beside the back of the collar
        short["back"] = 0.020
    hole = {k: bezier((quarter + (more if k == "front" else -more), z_under), (x_tip - a, z_under + 0.004), (x_tip - b, z_under + 0.45 * (z_tip - short[k] - z_under)), (x_tip, z_tip - short[k]))
            for k, a, b in (("front", 0.012, 0.030), ("back", 0.004, 0.016))}
    if tank:
        for k in hole:
            hole[k] = bezier(hole[k][0], (x_tip - 0.010, z_under + 0.008),
                             (x_tip - 0.020, z_tip - 0.120), hole[k][-1])
    # New cuts
    if knit:
        for k, edge in hole.items():
            x, z = edge[0]
            hole[k] = bezier(edge[0], (x - .055, z + .010), (x_tip + .060, z_tip - .100), edge[-1])
    # End cuts
    n_hole = cells(max(map(length, hole.values())), h)
    neck = {k: bezier((x_neck, hps - short[k]), (x_neck - 0.004, hps - 0.62 * d), (0.60 * x_neck, hps - d), (0, hps - d))
            for k, d in (("front", 1.6 * L["x_neck"] + (0.070 if tank else 0.024)), ("back", 0.40 * L["x_neck"] + 0.010))}
    if shirt:
        for which, edge in neck.items():
            raise_by = 0.018 if which == "back" else 0.5 * L["x_neck"]
            edge[:, 1] += raise_by * (1 - (edge[:, 0] / x_neck) ** 2)
    g = Garment("tee", style)
    y0, y1 = form.reach(z_hem - 0.02, hps, 0.40)
    if over is not None:
        gap = 0.040 if shirt and refit else 0.015                 # keep the closing shirt clear of the waistband
        y0, y1 = min(y0, over[0] + clear - gap), max(y1, over[1] - clear + gap)
    lift = 0.022
    body = {}
    if take:
        a = np.array([np.interp(z_dart, side[:, 1], side[:, 0]), z_dart])
        low = np.vstack([side[side[:, 1] < z_dart - 1e-4], a])
        up = np.vstack([a, side[side[:, 1] > z_dart + 1e-4]])
        n_low = max(2, min(n_side - 2, round(n_side * length(low) / length(side))))
        tip = np.array([max(0.115, m["bust_points"] / 200 + 0.025), z_dart - 0.5 * take])
        nd = cells(np.linalg.norm(a - tip), h)
        side_runs = [("side low L", low - (0, take), n_low), ("dart low L", line(a - (0, take), tip), nd),
                     ("dart up L", line(tip, a), nd), ("side up L", up, n_side - n_low)]
    mirror = lambda c: (c * (-1, 1))[::-1]
    for which, y in (("front", y0 - clear), ("back", y1 + clear)):
        nn = cells(neck[which], h)
        runs = [("hem", hem[which], cells(2 * at_hem, h)),
                ("side L", sides[which], n_side), ("hole L", hole[which], n_hole),
                ("shoulder L", line((x_tip, z_tip - short[which]), (x_neck, hps - short[which])), n_sh),
                ("neck", np.vstack([neck[which], mirror(neck[which])[1:]]), 2 * nn),
                ("shoulder R", line((-x_neck, hps - short[which]), (-x_tip, z_tip - short[which])), n_sh), ("hole R", mirror(hole[which]), n_hole),
                ("side R", mirror(sides[which]), n_side)]
        if take and which == "front":
            runs[1:2] = side_runs
            runs[-1:] = [(k[:-1] + "R", mirror(c), n) for k, c, n in side_runs[::-1]]
        p = Piece(f"tee {which}", runs, h).flat(y, dz=lift)
        if which == "back":
            p.tri = p.tri[:, ::-1]
        g.add(p)
        body[which] = p
    if tank:
        bind_armholes(g, body, hole, n_hole, h, lift, rib)
        left = right = None
        width = c = 0.0
    else:
        left, right, width, c = sleeves(g, m, arm, form, hole, n_hole, h, x_tip, sleeve, oversized)
    # the collar: a band cut along the curve of the neckline, so that it lies flat on the chest and does not stand up
    ribs = {}
    sh = np.array([x_neck - x_tip, hps - z_tip]); sh /= np.linalg.norm(sh)                    # up the shoulder, to the neck
    for which in (() if shirt else ("front", "back")):
        p = body[which]
        c0 = np.vstack([neck[which], mirror(neck[which])[1:]])[::-1]                       # from right (-x) to left
        way = np.gradient(c0, axis=0); way /= np.linalg.norm(way, axis=1, keepdims=True)
        inn = np.c_[-way[:, 1], way[:, 0]]                                                 # into the hole
        t = np.clip(np.minimum(np.arange(len(c0)), np.arange(len(c0))[::-1]) / (0.12 * len(c0)), 0, 1)[:, None]
        end = np.where(c0[:, :1] > 0, 1.0, -1.0) * (sh[0], 0) + (0, sh[1])
        inn = t * inn + (1 - t) * end; inn /= np.linalg.norm(inn, axis=1, keepdims=True)
        c1 = c0 + rib * inn
        n, nr = len(p.runs["neck"]) - 1, max(2, cells(rib, h))
        r = Piece(f"rib {which}", [("foot", c0, n), ("end b", line(c0[-1], c1[-1]), nr), ("top", c1[::-1], n), ("end a", line(c1[0], c0[0]), nr)], h)
        mid = np.array([0.0, c0[:, 1].max()])
        q = mid + (r.uv - mid) * 0.95
        r.xyz = np.c_[q[:, 0], np.full(len(q), p.xyz[0, 1]), q[:, 1] + lift]
        r.uv = r.uv * 0.96                                                                 # a little short, which keeps it down
        if which == "back":
            r.tri = r.tri[:, ::-1]
        g.add(r)
        ribs[which] = r
        g.sew(f"neck {which}", p, "neck", r, "foot", flip=True)
    f, b = body["front"], body["back"]
    if ribs:
        g.sew("rib R", ribs["front"], "end a", ribs["back"], "end a")
        g.sew("rib L", ribs["front"], "end b", ribs["back"], "end b")
    for tag, sl in (("L", left), ("R", right)):
        if take:
            back = b.runs[f"side {tag}"] if tag == "L" else b.runs[f"side {tag}"][::-1]                     # from the hem up
            for part, some in (("low", back[:n_low + 1]), ("up", back[n_low:])):
                run = f.runs[f"side {part} {tag}"]
                g.sew(f"side {part} {tag}", f, run if tag == "L" else run[::-1], b, some)
            g.sew(f"dart front {tag}", f, f"dart low {tag}", f, f"dart up {tag}", flip=True)
        else:
            g.sew(f"side {tag}", f, f"side {tag}", b, f"side {tag}")
        g.sew(f"shoulder {tag}", f, f"shoulder {tag}", b, f"shoulder {tag}")
        if tank:
            continue
        g.sew(f"underarm {tag}", sl, "under front", sl, "under back", flip=True)
        for which, p in body.items():                               # the cap runs front: under to top; back: top to under
            hole_run = p.runs[f"hole {tag}"]
            hole_run = hole_run if tag == "L" else hole_run[::-1]   # from the underarm up
            cap_run = sl.runs[f"cap {which}"]
            g.sew(f"armhole {which} {tag}", p, hole_run, sl, cap_run if which == "front" else cap_run[::-1])
    g.info = dict(chest=chest, wide=wide, sleeve=width, cap=c, length=hps - z_hem, y=(y0 - clear, y1 + clear))
    return g


def sleeves(g, m, arm, form, hole, n_hole, h, x_tip, sleeve, oversized):
    """Fit the cap to the armhole and wrap the sleeve around the raised arm."""
    wrist = arm[3] if len(arm) > 3 else None                        # given for long sleeves
    # the sleeve: as wide as the arm and its ease, and the cap as long as the armhole
    width = max(m["_bicep"] / 100 + 0.085, 0.36)
    if oversized:
        width = max(width + 0.075, 0.45)
    # New cuts
    if g.style in ("sweater", "hoodie", "tracksuit"):
        width += .067 if g.style == "hoodie" else .028
    # End cuts
    target = 0.5 * sum(map(length, hole.values())) * 1.015
    lo, hi = 0.02, 0.22
    cap = lambda c: bezier((0.5 * width, -c), (0.27 * width, -0.92 * c), (0.24 * width, 0.0), (0, 0))
    # New cuts
    if g.style in ("sweater", "hoodie", "tracksuit"):
        hi = .36
        cap = lambda c: bezier((.5 * width, -c), (.34 * width, -.9 * c), (.13 * width, -.15 * c), (0, 0))
    # End cuts
    for _ in range(40):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if length(cap(c)) < target else (lo, c)
    c = 0.5 * (lo + hi)
    a, b, skin = arm[:3]
    way = (b - a) / np.linalg.norm(b - a)                           # the middle of the arm, which is not the line of its joints
    t = (skin - a) @ way
    if wrist is None:
        ends = [0.5 * (q.min(0) + q.max(0)) for q in (skin[np.abs(t - s) < 0.015] for s in (0.11, 0.24))]
        a, b = ends[0] - (ends[1] - ends[0]) * 0.11 / 0.13, ends[1]
    axis = (b - a) / np.linalg.norm(b - a)
    e2 = np.cross(axis, [0, 1.0, 0]); e2 /= np.linalg.norm(e2)      # up, across the arm
    e2 = e2 if e2[2] > 0 else -e2
    e1 = np.array([0, -1.0, 0]); e1 -= axis * (e1 @ axis); e1 /= np.linalg.norm(e1)   # to the front
    start = (x_tip - a[0]) / axis[0] + 0.004                        # where the top of the cap lies along the arm
    if oversized:
        sleeve = max(0.09, np.linalg.norm(arm[1] - arm[0]) + 0.055 - start - c)
        hem_w = width - 0.025
    elif wrist is None:                                             # closer at the opening, by the arm there
        there = skin[np.abs((skin - a) @ axis - start - c - sleeve) < 0.012]
        hem_w = circumference(np.c_[there @ e1, there @ e2]) + 0.050
    else:                                                           # a long one: tapers to the wrist
        end = float((wrist - a) @ axis)
        sleeve = end - start - c + LONG
        if g.style == "shirt":
            sleeve -= np.clip(0.025 + 0.005 * (29 - m["_bicep"]), 0.010, 0.050)
        at_wrist = skin[np.abs((skin - a) @ axis - end + 0.03) < 0.012]
        hem_w = max(np.pi * 0.5 * (np.ptp(at_wrist @ e1) + np.ptp(at_wrist @ e2)) + 0.055, 0.215)
    # New cuts
    if g.style in ("sweater", "hoodie", "tracksuit"):
        sleeve -= .012
        hem_w -= .023
        if m.get("_loose_cuff"):
            # Free a thumb caught in the cuff.
            sleeve -= .028
            hem_w += .018
    # End cuts
    n_un = cells(sleeve, h)
    low = through([(0.5 * hem_w, -c - sleeve), (0.5 * (0.45 * width + 0.55 * hem_w), -c - 0.5 * sleeve), (0.5 * width, -c)]) if wrist is not None \
        else line((0.5 * hem_w, -c - sleeve), (0.5 * width, -c))
    # New cuts
    if g.style in ("sweater", "hoodie", "tracksuit"):
        low = through([(.5 * hem_w, -c - sleeve), (.5 * hem_w + .003, -c - sleeve + .055),
                       (.5 * hem_w + .028, -c - sleeve + .100), (.5 * width, -c)])
    # End cuts
    runs = [("hem", line((-0.5 * hem_w, -c - sleeve), (0.5 * hem_w, -c - sleeve)), cells(hem_w, h)),
            ("under front", low, n_un), ("cap front", cap(c), n_hole),
            ("cap back", (cap(c) * (-1, 1))[::-1], n_hole),
            ("under back", (low * (-1, 1))[::-1], n_un)]
    left = Piece("sleeve L", runs, h)
    s = -left.uv[:, 1] + start
    if wrist is not None:                                           # but it starts pushed up between underarm and wrist, clear of the hand
        s = np.where(s > start + c, start + c + (s - start - c) * (end + 0.005 - start - c) / sleeve, s)
    if wrist is None:
        q = skin - a
        t = q @ axis
        q = q[(t > 0.06) & (t < c + sleeve + 0.03)]
        radius = max(np.hypot(q @ e1, q @ e2).max() + 0.008, width / (2 * np.pi * 0.93))
        mid_line = 0.0
    else:                                                           # round the arm slice by slice, bent as it is
        q = skin - a
        t = q @ axis
        lev = np.arange(0.08, end + 0.012, 0.02)
        cut_ = [q[np.abs(t - x) < 0.012] for x in lev]
        m1 = np.array([0.5 * (np.min(k @ e1) + np.max(k @ e1)) for k in cut_]); m2 = np.array([0.5 * (np.min(k @ e2) + np.max(k @ e2)) for k in cut_])
        big = np.array([np.hypot(k @ e1 - x, k @ e2 - y).max() for k, x, y in zip(cut_, m1, m2)]) + 0.005
        along = np.where(lev > start + c, start + c + (lev - start - c) * sleeve / (end + 0.005 - start - c), lev)         # where on the pattern
        wide = np.interp(-along + start, low[:, 1], 2 * low[:, 0])
        big = np.maximum(big, wide / (2 * np.pi * 0.93))
        for _ in range(3):
            m1[1:-1], m2[1:-1], big[1:-1] = (0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:] for x in (m1, m2, big))
        radius = np.interp(s, lev, big)
        mid_line = np.interp(s, lev, m1)[:, None] * e1 + np.interp(s, lev, m2)[:, None] * e2
    turn = np.array([-1.0, 1.0, 1.0])
    near = Points(np.vstack([form.points(a, 0.75), form.points(a * turn, 0.75) * turn]))      # both arms: the right sleeve is this one mirrored
    for _ in range(12):                                             # wider until it starts clear of the shoulder as well, not only of the arm
        ang = left.uv[:, 0] / radius
        left.xyz = a + s[:, None] * axis + mid_line + np.asarray(radius).reshape(-1, 1) * (np.sin(ang)[:, None] * e1 + np.cos(ang)[:, None] * e2)
        if near.query(left.xyz)[0].min() > 0.006:
            break
        radius = radius + 0.0015
    n = np.cross(left.xyz[left.tri[:, 1]] - left.xyz[left.tri[:, 0]], left.xyz[left.tri[:, 2]] - left.xyz[left.tri[:, 0]])
    mid = left.xyz[left.tri].mean(axis=1) - a - (mid_line[left.tri].mean(axis=1) if wrist is not None else 0.0)
    if (n * (mid - (mid @ axis)[:, None] * axis)).sum() < 0:
        left.tri = left.tri[:, ::-1]
    right = left.mirrored("sleeve R")
    g.add(left, right)
    return left, right, width, c


def bind_armholes(g, body, hole, n, h, lift, width):
    """Cut the binding on the curve, a little short to keep the edge snug."""
    ends = {}
    for which, p in body.items():
        edge = hole[which]
        dx, dz = np.gradient(edge, axis=0).T
        inner = edge + width * np.c_[dz, -dx] / np.hypot(dx, dz)[:, None]
        runs = [("foot", edge[::-1], n), ("under", line(edge[0], inner[0]), 2),
                ("top", inner, n), ("shoulder", line(inner[-1], edge[-1]), 2)]
        left = Piece(f"binding {which} L", runs, h).flat(p.xyz[0, 1], du=0.003, dz=lift + 0.003)
        left.uv *= 0.97
        if which == "back":
            left.tri = left.tri[:, ::-1]
        right = left.mirrored(f"binding {which} R")
        g.add(left, right)
        for tag, strip in (("L", left), ("R", right)):
            g.sew(f"armhole {which} {tag}", p, f"hole {tag}", strip, "foot", flip=tag == "L")
            if which == "front":
                ends[tag] = strip
            else:
                for end in ("under", "shoulder"):
                    g.sew(f"binding {end} {tag}", ends[tag], end, strip, end)
# New cuts


def skirt(m, girth, form, h, style, refit=False):
    """Two flared panels gathered to a straight band. Cut both arcs about the same centre
    so the sides hang as long as the middle. Leave room for a stride at the knee."""
    levels = m["_levels"]
    dress = style == "dress_skirt"
    top = levels["waist"] - .006
    band = .036
    mid = top - .5 * band
    low = top - band
    hip = max(girth(z) for z in np.linspace(levels["hips"] - .04, levels["hips"] + .06, 6))
    waist = girth(mid)
    straight = float(np.clip((waist / hip - .82) / .14, 0, 1))
    belt = waist * (1 - .027 * straight - (.02 if refit else 0))
    fall = low - (.58 * levels["knee"] + .42 * levels["ankle"])
    gather = max(belt * (1.105 if dress else 1.065), hip - .14)
    flare = np.clip((hip + .09 - gather) / (4 * max(.10, low - levels["hips"])), .38 if dress else .30, .52)
    radius = gather / (4 * flare)
    angle = np.linspace(-flare, flare, 121)
    def arc(r):
        return np.c_[r * np.sin(angle), low + radius - r * np.cos(angle)]
    waistline, hem = arc(radius), arc(radius + fall)
    g = Garment("trousers", style)
    y0, y1 = form.reach(low - fall - .06, top + .09, .46)
    y0, y1 = y0 - .017, y1 + .017
    n, nb = cells(belt / 2, h), cells(band, h)
    half = belt / 4
    for which, y in (("front", y0), ("back", y1)):
        p = Piece("skirt " + which, [
            ("hem", hem, cells(hem, h)),
            ("side L", line(hem[-1], waistline[-1]), cells(fall, h)),
            ("waist", waistline[::-1], n),
            ("side R", line(waistline[0], hem[0]), cells(fall, h))], h).flat(y)
        b = Piece("band " + which, [
            ("foot", line((-half, 0), (half, 0)), n),
            ("end L", line((half, 0), (half, band)), nb),
            ("top", line((half, band), (-half, band)), n),
            ("end R", line((-half, band), (-half, 0)), nb)], h).flat(y, dz=waistline[0, 1] + .005)
        if which == "back":
            p.tri, b.tri = p.tri[:, ::-1], b.tri[:, ::-1]
        g.add(p, b)
        g.sew("waist " + which, p, "waist", b, "foot", flip=True)
    front, a, back, b = g.pieces
    for tag in "LR":
        g.sew("side " + tag, front, "side " + tag, back, "side " + tag)
        g.sew("band side " + tag, a, "end " + tag, b, "end " + tag)
    g.info = dict(waist=belt, hip=hip, band_z=mid, low=low, y=(y0, y1), fall=fall)
    return g
# End cuts
