"""Dress a geosky person, unattended: measure, cut, sew, drape, pose, export.

    result = dress(Person(identity=identity), ["stand", "sit"], "out/someone")

NumPy only. The sewing itself is a job, <out>_job.npz and .json, for ``solver.solve``: geosky's own solver on the processor, or
another put in its place. How long it takes and what can go wrong is in the log it returns; ``worn(log)`` says whether it can be seen.
Writes <out>_<pose>.npz: for each garment v (N,3), tri, uv (flat pattern, meters), piece, seams (vertex pairs);
and the body in the same pose (body_v, quads). Units meters, z up, facing -y. Also <out>_log.json.
"""
import json
import os
import time
import numpy as np
from .geometry import Points, hull
from .body import Person, POSES
from .measure import measure, check, loops, girth
from .pattern import Form, trousers, tee
from geosky.people.surface import step
from .shod import Shells, height, worn_with
from .solver import solve
from .timeline import timeline

HERE = os.path.dirname(os.path.abspath(__file__))

# per area density 1.0 and stiffness divided by density, as the solver's own fabric presets give them
SUITING = {"fabric": "suiting", "density": 1.0, "young-mod": 5000.0, "poiss-rat": 0.35, "bend": 5.0, "friction": 0.25, "strain-limit": 0.28,
           "shear-scale": 0.10, "contact-gap": 0.0010, "stitch-stiffness": 6.0}
JERSEY = {"fabric": "firm jersey", "density": 1.0, "shear-scale": 0.15, "young-mod": 500.0, "poiss-rat": 0.35, "bend": 1.2, "friction": 0.25, "strain-limit": 0.20,
          "contact-gap": 0.0010, "stitch-stiffness": 6.0}


def press(garment, v):
    """Press a ridge down each leg after draping. Let it fade into the thigh."""
    start = 0
    for piece in garment.pieces:
        points = v[start:start + len(piece.uv)]
        start += len(piece.uv)
        if "crease" not in piece.runs:
            continue
        row = piece.runs["crease"]
        h = piece.uv[row[2], 1] - piece.uv[row[1], 1]
        # Carry the fold onto the next row on either side, so pressing does not stretch the cloth.
        x = piece.uv[row[0], 0]
        width = np.maximum(0.0, 0.36 * h - 0.22 * np.abs(piece.uv[:, 0] - x))
        row = np.flatnonzero((width > 0) & (piece.uv[:, 1] < -0.035))
        a, b, c = points[piece.tri].transpose(1, 0, 2)
        normal = np.zeros_like(points)
        faces = np.cross(b - a, c - a)
        # Press across a fold at the knee in one direction, or its two faces pull apart.
        for k in range(4):
            if k:
                faces = normal[piece.tri].mean(axis=1)
                normal.fill(0)
            for corners in piece.tri.T:
                np.add.at(normal, corners, faces)
        n = normal[row]
        height = width[row] * np.clip((-piece.uv[row, 1] - 0.035) / 0.16, 0, 1)
        points[row] += n * (height / np.maximum(np.linalg.norm(n, axis=1), 1e-12))[:, None]


def firmness(g):
    """1 on doubled or interlined cloth (waistband, hems, neck rib), 0 on single cloth."""
    out = []
    for p in g.pieces:
        w = np.zeros(len(p.uv))
        if p.name.startswith(("band", "rib", "binding")):
            w[:] = 1.0
        elif "hem" in p.runs:
            ring = p.uv[p.runs["hem"]]
            d = np.linalg.norm(p.uv[:, None] - ring[None], axis=2).min(axis=1)
            w = np.clip(1.5 - d / 0.02, 0, 1)
        if g.style == "shirt":
            if p.name.startswith("sleeve"):                         # last 55 mm form the closed cuff
                w = np.clip((0.062 - d) / 0.014, 0, 1)
            elif p.name == "tee front":
                w = np.maximum(w, np.clip((0.022 - abs(p.uv[:, 0])) / 0.014, 0, 1))
        # New cuts
        if g.style == "tracksuit" and p.name == "tee front":
            w = np.maximum(w, np.clip((.022 - abs(p.uv[:, 0])) / .014, 0, 1))
        if g.style in ("sweater", "hoodie", "tracksuit") and "hem" in p.runs:
            w = np.maximum(w, np.clip((.066 - d) / .014, 0, 1))
        # End cuts
        out.append(w)
    return np.concatenate(out)


def under_belly(v, tris, m, y0, lowest):
    """Where a waistband rests under a belly that hangs over it: (height at the hip joint, dip toward the front, girth there), or None.
    Planes that dip toward the front are tried; one holds a band if the body is wider
    above it and below it."""
    L, found = m["_levels"], []
    for dip in (0.0, 0.1, 0.2, 0.3):
        w = v.copy()
        w[:, 2] -= dip * (v[:, 1] - y0)
        zs = np.arange(lowest, L["waist"] - 0.03, 0.01)
        size = []
        for z in zs:
            q = np.vstack(loops(w, tris, z))[:, :2]
            size.append(girth(np.c_[q[:, 0], (q[:, 1] - y0) * np.hypot(1, dip)]))
        size = np.convolve(np.pad(size, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        i = min((k for k in range(1, len(zs) - 1) if min(size[k:].max(), size[:k].max()) > size[k] + 0.006 and size[k] <= size[k - 1:k + 2].min()), key=lambda k: size[k], default=None)
        if i is not None:
            low = i
            while low > 0 and size[low] - 1e-4 <= size[low - 1] < size[i] + 0.004:      # down to where it is as good as held, not over the edge below
                low -= 1
            i = (low + i) // 2
            found.append((float(zs[i]), dip, float(size[i])))
    if not found:
        return None
    least = min(f[2] for f in found)
    return next(f for f in found if f[2] <= least + 0.008)              # no more dip than it takes


def crotch_way(person, v, crotch, top, dip=0.0, y0=0.0):
    """Length of a taut tape on the middle of the body, from the front at height ``top`` down between the legs to the back.
    With ``dip`` it starts lower in front than behind."""
    v = v if dip == 0.0 else v[person.skin & (person.part != 1) & (person.part != 2) & (np.abs(v[:, 0]) < 0.02)][:, 1:]
    if dip != 0.0:
        q = v[(v[:, 1] - dip * (v[:, 0] - y0) < top) & (v[:, 1] > crotch - 0.01)]
        ring = q[hull(q)]
        a, b = ring, np.roll(ring, 1, 0)
        above = lambda p: p[:, 1] - dip * (p[:, 0] - y0) > top - 0.02
        return float(np.linalg.norm(a - b, axis=1)[~(above(a) & above(b))].sum())
    q = v[person.skin & (person.part != 1) & (person.part != 2) & (np.abs(v[:, 0]) < 0.02)][:, 1:]
    q = q[(q[:, 1] < top) & (q[:, 1] > crotch - 0.01)]
    ring = q[hull(q)]
    return np.linalg.norm(ring - np.roll(ring, 1, 0), axis=1).sum() - np.ptp(q[q[:, 1] > top - 0.02, 0])


def drop_way(person, v, low, high, side):
    """How much longer a tape hanging over the body is than the straight drop from ``high`` to ``low``, meters.
    ``side`` -1 is in front, over chest and belly, 1 behind, over shoulder blades and seat."""
    q = v[person.skin & (person.part == 0) & (np.abs(v[:, 0]) < 0.11)]
    z = np.linspace(low, high, 40)
    out = np.array([(side * q[np.abs(q[:, 2] - c) < 0.012, 1]).max() for c in z])
    tape = [0]                                                        # the upper hull: cloth spans hollows
    for i in range(1, len(z)):
        while len(tape) > 1:
            a, b = tape[-2:]
            if (z[b] - z[a]) * (out[i] - out[a]) - (out[b] - out[a]) * (z[i] - z[a]) < 0:
                break
            tape.pop()
        tape.append(i)
    return float(np.hypot(np.diff(z[tape]), np.diff(out[tape])).sum() - (high - low))


def front_share(person, v, tris, m):
    """The part of the bust's girth that lies in front of the shoulder joint."""
    y = person.pose("dress")[1][person.J["left_arm"], 1]
    q = np.vstack(loops(v, tris[np.isin(person.part[tris], [0, 3, 4]).all(axis=1)], m["_levels"]["bust"]))[:, :2]
    q = q[hull(q)]
    nxt, t = np.roll(q, -1, axis=0), np.linspace(0, 1, 40, endpoint=False)
    d = (q[:, None] + (nxt - q)[:, None] * t[:, None]).reshape(-1, 2)
    e = np.linalg.norm(np.roll(d, -1, axis=0) - d, axis=1)
    return float(e[d[:, 1] < y].sum() / e.sum())


def soft_band(m):
    """A pronounced waist usually holds soft elastic."""
    return m["waist"] < 0.75 * m["hips"]


def cut(person, what=("trousers", "tee"), h=0.012, ground=0.0, refit=()):
    """Measure and draft in the sewing pose. ``refit`` names the styles to adjust after a failed try."""
    m = measure(person)
    v0, _ = person.pose("dress")
    tris = person.collider(v0)[1]
    legs = tris[np.isin(person.part[tris], [0, 3, 4]).all(axis=1)]
    girth_at = lambda z: girth(np.vstack(loops(v0, legs, z)))
    v, j = person.pose("sew")
    form = Form(v, tris)
    left = tris[(person.part[tris] == 3).all(axis=1)]
    zs = np.linspace(0.06, j[person.J["left_leg"], 2] - 0.20, 30)
    mids = [0.5 * (p[:, 0].min() + p[:, 0].max()) for p in (np.vstack(loops(v, left, z)) for z in zs)]
    leg_mid = lambda z: np.interp(z, zs, mids)
    out = []
    bottom = next((k for k in what if k in ("trousers", "tailored", "wide", "shorts")), None)
    top = next((k for k in what if k in ("tee", "longtee", "shirt", "oversized", "tank")), None)
    # New cuts
    for style in ("skirt", "dress_skirt"):
        if style in what:
            from .pattern import skirt
            out.append(skirt(m, girth_at, form, h, style, style in refit))
    if "track_pants" in what:
        bottom = "track_pants"
        if "ankles" in refit:
            m["_raise_hem"] = .020
    if "tracksuit" in what:
        top = "tracksuit"
    if "shirt_dress" in what:
        top = "shirt_dress"
    if "hoodie" in what:
        top = "hoodie"
        if "cuffs" in refit:
            m["_loose_cuff"] = True
    if "sweater" in what:
        top = "sweater"
    # End cuts
    if bottom:
        L, y0 = m["_levels"], person.pose("dress")[1][person.J["left_leg"], 1]
        high = bottom in refit and (bottom == "trousers" or bottom == "shorts" and not soft_band(m))
        under = None if high or bottom in ("wide", "tailored") else under_belly(v0, legs, m, y0, L["hips"] + 0.03)
        out.append(trousers(m, girth_at, form, leg_mid, h=h, ground=ground, style=bottom, high_waist=high, under=under and (*under, y0),
                            way=lambda z: crotch_way(person, v0, L["crotch"], z, *((under[1], y0) if under else ()))))
    if top:
        arm = v[np.unique(tris[(person.part[tris] == 1).all(axis=1)])]
        more = (j[person.J["left_hand"]],) if top in ("longtee", "shirt") else ()
        # New cuts
        if top in ("sweater", "hoodie", "tracksuit", "shirt_dress"):
            more = (j[person.J["left_hand"]],)
        # End cuts
        out.append(tee(m, form, (j[person.J["left_arm"]], j[person.J["left_elbow"]], arm, *more), (*out[0].info["y"], out[0].info["low"]) if out else None, girth_at,
                       [drop_way(person, v0, m["_levels"]["hips"], m["_levels"]["shoulder"] - 0.02, side) for side in (-1, 1)], front_share(person, v0, tris, m), h=h, style=top, refit=top in refit))
    return m, out


def body_motion(person, poses, fps, sew, fall, settle, move):
    """Body frames: still while sewing, then from pose to pose with a rest at each. Returns frames, times, {pose: time}."""
    frames, times, stops, t = [], [], {}, 0.0
    here = person.pose("sew")[0].astype(np.float32)
    frames.append(here); times.append(0.0)
    t = sew + fall
    frames.append(here); times.append(t)
    last = "sew"
    for name in poses:
        long = move * (1.6 if {last, name} & {"sit", "squat"} else 1.0)
        n = int(round(long * fps))
        f = person.path([last, name], steps=n)
        for k in range(1, len(f)):
            t += 1.0 / fps
            frames.append(f[k]); times.append(t)
        t += settle
        frames.append(frames[-1]); times.append(t)
        stops[name] = t
        last = name
    return np.array(frames, np.float32), np.array(times), stops


class Yield:
    """Skin gives way where it meets other skin (armpit, groin, belly on thigh). Cloth caught there needs room, and a
    body that closes on it stops the solver. Both sides are pressed in along their normals until ``room`` meters are free
    between them. The surface stays closed, and the pressed body is the one to render."""

    def __init__(self, person, room=0.016, reach=0.05, far=0.045):
        from geosky.people.deform import neighbors
        self.quads, self.room, self.reach, self.far = person.quads, room, reach, far
        self.table = neighbors(person.quads, person.m.nv)
        self.rest = person.pose("dress")[0]
        self.leg = (person.part == 3).astype(np.int8) - (person.part == 4)
        hand = np.array(["hand" in n for n in person.names])
        self.sel = np.flatnonzero(person.skin & (person.dominant != person.J["head"]) & ~hand[person.dominant])

    def press(self, v):
        """How far each vertex of a posed body has to give way, meters, and the way it goes."""
        from geosky.people.deform import normals
        sel, v0 = self.sel, v.astype(float)
        n0 = normals(v0, self.quads)
        depth = np.zeros(len(v0))
        for _ in range(3):
            p, n = (v0 - depth[:, None] * n0)[sel], n0[sel]
            dist, i = Points(p).query(p, k=48, distance_upper_bound=self.reach)
            ok = np.isfinite(dist)
            i = np.where(ok, i, 0)
            far = np.linalg.norm(self.rest[sel][i] - self.rest[sel][:, None], axis=2) > self.far
            far |= self.leg[sel][i] * self.leg[sel][:, None] < 0           # one thigh against the other, which may touch even at rest
            facing = np.einsum("ijk,ik->ij", n[i], n) < -0.3
            step = p[i] - p[:, None]
            ahead = np.einsum("ijk,ik->ij", step, n)
            beside = np.sqrt(np.maximum(dist, 0, where=ok, out=np.zeros_like(dist)) ** 2 - np.minimum(ahead ** 2, np.where(ok, dist, 0) ** 2))
            hit = ok & far & facing & (beside < 0.012) & (ahead < self.room)
            need = np.where(hit, 0.5 * (self.room - ahead), 0.0).max(axis=1)
            if need.max() <= 1e-4:
                break
            m = np.zeros(len(v0)); m[sel] = need
            for _ in range(5):                                       # a soft hollow, no deeper at its middle than asked
                m = np.maximum(m, 0.9 * m[self.table].mean(axis=1))
            for _ in range(5):
                m = m[self.table].mean(axis=1)
            depth = np.minimum(depth + 1.1 * m, 0.035)
        return depth, n0


class Relax:
    """Evens out skin that skinning has crushed. Lowering the arm squeezes the triangles of the armpit to under 1% of their
    area and then turns some inside out; a solver cannot push cloth off such skin. Where the surface is squeezed below
    ``low`` of its unposed area it is smoothed until its triangles are even again, blended out over the skin around it."""

    def __init__(self, person, low=0.45, rounds=60):
        y = Yield(person)
        self.quads, self.table, self.low, self.rounds = person.quads, y.table, low, rounds
        self.ok = np.zeros(len(y.rest), bool); self.ok[y.sel] = True
        q = person.quads
        self.tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]], q[:, [0, 1, 3]], q[:, [1, 2, 3]]])
        self.area = np.linalg.norm(self.cross(y.rest), axis=1)

    def cross(self, v):
        t = self.tri
        return np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])

    def mask(self, v):
        """0 to 1 for each vertex: how much it needs evening out."""
        ratio = np.linalg.norm(self.cross(v.astype(float)), axis=1) / self.area
        m = np.zeros(len(v))
        need = np.clip((self.low - ratio) / (0.5 * self.low), 0, 1)
        for k in range(3):
            np.maximum.at(m, self.tri[:, k], need)
        m *= self.ok
        for _ in range(6):
            m = np.maximum(m, m[self.table].max(axis=1) * 0.88)
        for _ in range(6):
            m = m[self.table].mean(axis=1)
        return m * self.ok

    def __call__(self, v, m):
        out = v.astype(float).copy()
        near = np.flatnonzero(m > 0.01)
        w = np.clip(1.3 * m[near], 0, 1)[:, None]
        for _ in range(self.rounds):
            out[near] += w * 0.7 * (out[self.table[near]].mean(axis=1) - out[near])
        return out


def _mask(args):
    return args[0].mask(args[1]).astype(np.float32)


def _relax(args):
    return args[0](args[1], args[2]).astype(np.float32)


def over_time(x, spread=4):
    """The most any of the neighboring frames asks for, then a running mean: no jumps from frame to frame."""
    n = len(x)
    at = lambda k: x[np.clip(np.arange(n) + k, 0, n - 1)]
    x = np.max([at(k) for k in range(-spread, spread + 1)], axis=0)
    return np.mean([at(k) for k in range(-spread, spread + 1)], axis=0)


def folds(person, frames, near=0.026, rings=1):
    """The bottom of the body's folds, where opposite skin is closer than ``near`` in any frame: two layers of cloth and
    their clearance do not fit there, so this skin lets cloth pass (it stays part of the closed body)."""
    from geosky.people.deform import normals
    y = Yield(person)
    sel, out = y.sel, np.zeros(len(y.rest), bool)
    for v in frames:
        v = v.astype(float)
        p, n = v[sel], normals(v, person.quads)[sel]
        dist, i = Points(p).query(p, k=64, distance_upper_bound=near)
        ok = np.isfinite(dist)
        i = np.where(ok, i, 0)
        rest = np.linalg.norm(y.rest[sel][i] - y.rest[sel][:, None], axis=2)
        hit = ok & (rest > 0.025 + 1.5 * np.where(ok, dist, 0)) & (np.einsum("ijk,ik->ij", n[i], n) < -0.3)
        out[sel[hit.any(axis=1)]] = True
    for _ in range(rings):
        out[person.quads[out[person.quads].any(axis=1)]] = True
    return out


def _press(args):
    return args[0].press(args[1])[0].astype(np.float32)


class workers:
    """Processes that share this one's memory; where there are none (Windows), the same work in one."""

    def __enter__(self):
        import multiprocessing as mp
        self.pool = mp.get_context("fork").Pool(min(12, os.cpu_count() or 1)) if "fork" in mp.get_all_start_methods() else None
        return self

    def map(self, f, jobs, chunksize=1):
        return self.pool.map(f, jobs, chunksize=chunksize) if self.pool else [f(j) for j in jobs]

    def __exit__(self, *_):
        if self.pool:
            self.pool.terminate()


def give_room(person, frames, room, rounds=16):
    """Body frames with the pressed and evened skin, smooth over time (a frame takes the most its neighbors in time ask
    for). Pressing crowds the skin at the bottom of a fold and evening it out takes back some of the room, so the two
    take turns until both are content."""
    from geosky.people.deform import normals
    relax, y = Relax(person), Yield(person, room)
    first = np.asarray(frames, np.float32)
    out, total = first, np.zeros(first.shape[:2], np.float32)
    with workers() as pool:
        for k in range(rounds):
            mask = np.array(pool.map(_mask, [(relax, f) for f in out], chunksize=2))
            if mask.max() > 0.3:
                mask = over_time(mask)
                out = np.array(pool.map(_relax, [(relax, f, m) for f, m in zip(out, mask)], chunksize=2), np.float32)
            elif k and depth.max() < 0.0015:
                break
            depth = over_time(np.array(pool.map(_press, [(y, f) for f in out], chunksize=2)))
            if k == rounds - 1:                                      # the last word is the even skin
                break
            out = np.array([f - d[:, None] * normals(f.astype(float), person.quads) for f, d in zip(out, depth)], np.float32)
            total = np.maximum(total, 0) + depth
    return out, total


def sit_down(person, frames, times, t_sit, sink=0.022, cloth=0.004, deep=0.42, wide=0.46):
    """The feet stay where they are and the body moves back and down onto a block; its flesh flattens on the top.
    Returns frames, how far each was moved along y, and the block as (low corner, high corner)."""
    foot = [person.J["left_foot"], person.J["right_foot"]]
    ankle = np.isin(person.dominant, foot) & person.skin
    y = np.array([f[ankle, 1].mean() for f in frames])
    shift = (y[0] - y).astype(np.float32)
    frames = frames.copy()
    frames[:, :, 1] += shift[:, None]
    end = frames[int(np.argmin(np.abs(times - t_sit)))]
    leg = person.skin & np.isin(person.part, (3, 4))
    knee = person.pose("sit")[1][person.J["left_knee"], 2]
    calf = end[leg & (end[:, 2] < knee - 0.10) & (end[:, 2] > 0.12), 1].max()
    front = calf + 0.055
    under = person.skin & np.isin(person.part, (0, 3, 4)) & (end[:, 1] > front) & (end[:, 2] > 0.2)
    top = float(end[under, 2].min()) + sink
    half = max(0.5 * wide, float(np.abs(end[under, 0]).max()) + 0.03)
    lo, hi = np.array([-half, front, 0.0]), np.array([half, front + deep, top])
    trunk = np.flatnonzero(person.skin & np.isin(person.part, (0, 3, 4)))
    for f in frames:
        p = f[trunk]
        w = np.clip((p[:, 1] - front + 0.03) / 0.03, 0, 1) * (p[:, 2] > top - 0.07)
        d, s = p[:, 2] - (top + cloth), 0.005
        up = np.where(d / s > 30, 0.0, s * np.logaddexp(0, d / s) - d)
        f[trunk, 2] += (w * up).astype(np.float32)
    return frames, shift, (lo, hi)


def block(lo, hi, round_=0.012, n=4):
    """A box with rounded upper edges, closed, triangles facing out."""
    ring = []
    for cx, cy, a0 in ((hi[0], hi[1], 0), (lo[0], hi[1], 90), (lo[0], lo[1], 180), (hi[0], lo[1], 270)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            sx, sy = np.sign(cx - 0.5 * (lo[0] + hi[0])), np.sign(cy - 0.5 * (lo[1] + hi[1]))
            ring.append((cx - sx * 0.02 + 0.02 * np.cos(a), cy - sy * 0.02 + 0.02 * np.sin(a)))
    ring = np.array(ring); mid = ring.mean(0); m = len(ring)
    levels = [(lo[2], 0.0)] + [(hi[2] - round_ + round_ * np.sin(b), round_ * (1 - np.cos(b))) for b in np.linspace(0, np.pi / 2, 5)]
    v = np.vstack([np.c_[mid + (ring - mid) * (1 - inset / np.abs(ring - mid).max()), np.full(m, z)] for z, inset in levels] + [[[*mid, lo[2]], [*mid, hi[2]]]])
    t = []
    for k in range(len(levels) - 1):
        for i in range(m):
            a, b = k * m + i, k * m + (i + 1) % m
            t += [(a, b, b + m), (a, b + m, a + m)]
    e, last = len(levels) * m, (len(levels) - 1) * m
    t += [((i + 1) % m, i, e) for i in range(m)] + [(last + i, last + (i + 1) % m, e + 1) for i in range(m)]
    return v, np.array(t)


def arm_room(person, name, room, least=0.15, steps=(0, 4, 8, 12, 16, 20)):
    """Degrees the arms have to be held further out in a pose so that the skin of the armpit, after give_room, keeps
    ``least`` of its area everywhere. A fuller chest or upper arm needs more. Sets the pose and returns (degrees, area)."""
    if "left_arm" not in (POSES.get(name) or {}):
        return 0, None
    relax = Relax(person)
    inside = relax.ok[relax.tri].all(axis=1) & np.isin(person.part[relax.tri], (0, 1, 2)).all(axis=1)
    for deg in steps:
        person.open_arms(name, deg)
        frames, _ = give_room(person, person.path(["sew", name], steps=24)[10:], room)
        low = min((np.linalg.norm(relax.cross(f.astype(float)), axis=1) / relax.area)[inside].min() for f in frames)
        if low >= least:
            break
    return deg, round(float(low), 3)


def folded_over(v, tri, piece, k, side=0.09, level=75.0):
    """Square centimeters in the middle of a shirt's back (piece ``k``) that lie turned over by a fold that got stuck, its line no
    steeper than ``level`` degrees: cloth piles up in the hollow of a back in folds that run level or in a V. A good back has none.
    Steeper ones are how a loose shirt hangs. Also all that is turned over, whichever way the folds run."""
    tri = tri[piece[tri[:, 0]] == k]
    p = np.asarray(v, float)[tri]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    twice = np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    out = n[:, 1] / twice
    middle = np.abs(p.mean(axis=1)[:, 0]) < side
    if not middle.any():
        return 0.0, 0.0
    over = middle & (out * np.sign(np.median(out[middle])) < -0.1)
    t = tri[over]
    if not len(t):
        return 0.0, 0.0
    edges = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    edge, back, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    back = back.ravel()
    of = np.arange(len(t))                                            # patches: triangles that share an edge
    for _ in range(len(t)):
        low = np.full(len(edge), len(t))
        np.minimum.at(low, back, np.tile(of, 3))
        new = np.minimum(of, low[back].reshape(3, -1).min(axis=0))
        if (new == of).all():
            break
        of = new
    across = 0.0
    for patch in np.unique(of):
        rim = edge[back[np.tile(of == patch, 3) & (count[back] == 1)]]
        way = (np.asarray(v, float)[rim[:, 1]] - np.asarray(v, float)[rim[:, 0]])[:, [0, 2]]
        line = np.linalg.eigh(way.T @ way)[1][:, 1]                   # the way most of its outline runs, seen from behind
        if np.degrees(np.arctan2(abs(line[1]), abs(line[0]))) <= level:
            across += float(0.5e4 * twice[over][of == patch].sum())
    return across, float(0.5e4 * twice[over].sum())


SLIDE_MM = 35.0
FOLD_CM2 = 5.0


def worn(log, slid=SLIDE_MM, gap=1.0, tangled=5, fold=FOLD_CM2):
    """Finished is not dressed: every pose reached, seams closed, the trousers where they were drafted to sit, and no cloth through
    cloth or skin, as far as the solver tells, nor a stuck fold across the back."""
    told = log.get("report") or {}
    return bool(log["finished"]) and max(told.get("cloth_through_cloth", 0), told.get("cloth_through_skin", 0)) <= tangled and all(isinstance(p, dict) and all(x["seam_gap_mm_max"] <= gap and x.get("band_slid_mm", np.inf if name == "trousers" else 0.0) <= slid and x.get("folded_over_cm2", 0.0) <= fold for name, x in p.items())
                                         for p in log["poses"].values())


def dress(person, *args, rooms=((0.023, 0), (0.023, 4), (0.027, 8)), **kw):
    """Sew, drape and pose, with more room at the folds of the body and arms held further out (degrees)
    in up to two more tries if the solver cannot go on."""
    tries, refit = [], set()
    for k, more in rooms:
        result = _dress(person, *args, room=k, more=more, refit=refit, **kw)
        tries.append({"room": k, "arms_further_deg": more, "finished": result[0]["finished"], "frames": result[0]["frames"], "solve_s": result[0]["solve_s"]})
        tries[-1]["worn"] = worn(result[0])
        if tries[-1]["worn"]:
            break
        # Opening the arms alone cannot help a band that slipped or seams that
        # caught while closing. Keep the first cut for everything that went on.
        log = result[0]
        # New cuts
        if log.get("report", {}).get("gap_before_joining_mm", 0) > 1:
            refit.add("caught")
        elif log.get("report", {}).get("moves_on_mm", 0) > 2:
            refit.add("swing")
        if log.get("report", {}).get("cloth_through_skin", 0):
            refit.add("cuffs")
        # End cuts
        for pose in log["poses"].values():
            if isinstance(pose, dict):
                if pose.get("trousers", {}).get("band_slid_mm", 0) > SLIDE_MM:
                    refit.update(("shorts", "trousers"))
                    # New cuts
                    refit.update(("skirt", "dress_skirt"))
                    # End cuts
                if pose.get("tee", {}).get("upper_fold_cm2", 0) > FOLD_CM2:
                    refit.add("tee")
                # New cuts
                slip = pose.get("trousers", {}).get("band_slid_mm", 0)
                if slip > 20:
                    refit.add("ankles")    # keep the ankle band above the heel
                if slip > 10 and pose.get("tee", {}).get("folded_over_cm2", 0) > FOLD_CM2:
                    refit.add("tails")
                # End cuts
        if not log["finished"] and "trousers" not in refit:
            refit.update(("tank", "shirt"))
            # New cuts
            refit.add("shirt_dress")
            # End cuts
    result[0]["tries"] = tries
    return result


def pose_and_push(person, pose, body_v):
    """What geosky needs to make this very body again: who, the joints' turns, and how far the skin gave way (meters)."""
    return {"identity": np.asarray(person.identity, np.float32), "rotations": np.asarray(person.rotations(person.named(pose)), np.float32),
            "push": (body_v - person.pose(pose)[0]).astype(np.float32)}


def _dress(person, poses=("stand",), out="out/person", what=("trousers", "tee"), h=0.012, fps=30, sew=1.4, hold=0.3, fall=0.9,
          settle=0.95, move=1.5, dt=0.004, params=None, name=None, keep_every=1, room=0.023, more=0, through=False, limit=420.0, on_seat=True, shoes=None, refit=()):
    t0 = time.time()
    m, garments = cut(person, what, h, ground=-height(shoes) if shoes else 0.0, refit=refit)
    opened = {p: arm_room(person, p, room) for p in poses if p != "arms_up"}
    for p, (deg, area) in opened.items():
        person.open_arms(p, deg + more)
        opened[p] = (deg + more, area)
    # New cuts
    if ("tails" in refit or "caught" in refit) and ("dress_skirt" in what or "skirt" in what):
        # Shorten the part tucked away below the waist if it caught on the seat.
        for p in garments[-1].pieces[:2]:
            lift = np.maximum(m["_levels"]["waist"] - p.uv[:, 1], 0) * (.48 if "dress_skirt" in what else .29)
            p.uv[:, 1] += lift
            p.xyz[:, 2] += lift
    if "caught" in refit and ("sweater" in what or "hoodie" in what):
        if "hoodie" in what:
            sew += .55
        # Keep the two side seams clear of each other while the waistband closes.
        for p in garments[-1].pieces[:2]:
            ease = np.clip((m["_levels"]["waist"] + .095 - p.uv[:, 1]) / .12, 0, 1)
            p.xyz[:, 0] += .14 * p.uv[:, 0] * ease
            p.xyz[:, 1] += (-.035 if p.name == "tee front" else .035) * ease
    if more and ("dress_skirt" in what or "skirt" in what):
        if "swing" in refit and "dress_skirt" in what:
            move += .8     # change pose slowly so the hem does not swing so far
        # A change of stride sets the whole skirt swinging.
        settle += 2.4 if "swing" in refit and "walk" in poses else 1.2
    # End cuts
    frames, times, stops = body_motion(person, poses, fps, sew + hold, fall, settle, move)
    keep = person.skin[person.tris].all(axis=1)
    tri = person.tris[keep]
    head = person.part == 0
    neck_top = person.pose("sew")[1][person.J["head"], 2]
    head &= frames[0][:, 2] > neck_top                                # nothing worn here reaches the head
    tri = tri[~head[tri].any(axis=1)]
    frames, depth = give_room(person, frames, room)
    seat, shift = None, np.zeros(len(frames), np.float32)
    if "sit" in stops and on_seat:
        frames, shift, seat = sit_down(person, frames, times, stops["sit"])
    fold = folds(person, frames[2::4], near=room + 0.006) if through else np.zeros(len(frames[0]), bool)
    used, inv = np.unique(tri, return_inverse=True)
    data = dict(body=frames[:, used], body_tri=inv.reshape(tri.shape), times=times, body_fold=fold[used])
    if shoes:                                                         # first the trousers, then the shoes: they grow when the feet are through and nearly flat
        there = min(stops.values()) - settle
        shell, shell_tri = Shells(person, shoes).frames(frames, step(times, there - 0.6, there))
        data["body_tri"] = np.concatenate([data["body_tri"], shell_tri + len(used)])
        data["body"] = np.concatenate([data["body"], shell], axis=1)
        data["body_fold"] = np.r_[data["body_fold"], np.zeros(shell.shape[1], bool)]
    if seat is not None:
        data["seat_v"], data["seat_tri"] = block(*seat)
    job = {"garments": [], "body": {"friction": 0.4, "contact-gap": 0.0018, "contact-offset": 0.0015}, "sew": sew, "hold": hold, "fall": fall, "slides": 0.8, "tug": 3.0, "pull": 3.0, **({"free": float(min(stops.values())) - settle + 0.38} if stops else {}), "switch": sew + hold + fall + 0.5 * move, "keep_every": keep_every,
           "session": {"dt": dt, "fps": float(fps), "frames": int(np.ceil(times[-1] * fps)), "friction-mode": "min"}}
    job["session"].update((params or {}).get("session", {}))
    cloth = {}
    for g in garments:
        a = g.arrays()
        a["style"] = g.style
        cloth[g.name] = a
        for key in ("uv", "start", "tri", "ties", "seam", "seam_names"):
            data[f"{g.name}_{key}"] = a[key]
        data[f"{g.name}_firm"] = firmness(g)
        fabric = dict(SUITING if g.name == "trousers" else JERSEY)
        if g.style in ("shorts", "shirt"):
            fabric.update(fabric="shirting")
        elif g.style == "oversized":
            fabric.update(weight=0.235, bending=4.8e-6)
        # New cuts
        if g.style in ("dress_skirt", "skirt"):
            fabric.update(weight=.15, bending=3.8e-6, friction=.34)
        if g.style == "shirt_dress":
            fabric.update(fabric="shirting")
        if g.style in ("track_pants", "tracksuit"):
            fabric.update(weight=.25, bending=6.3e-6)
        if g.style == "hoodie":
            fabric.update(weight=.42, bending=1.52e-5)
        if g.style == "sweater":
            fabric.update(weight=.32, bending=8.e-6, **{"young-mod": 380.})
        # End cuts
        wide = g.info.get("wide", 1.0)                               # sewn that much wider, and shrunk to its cut once it hangs
        if wide > 1.0:
            fabric["strain-limit"] = 0.0                              # the solver takes one or the other
        fabric.update((params or {}).get(g.name, {}))
        job["garments"].append({"name": g.name, "param": fabric, "firm": {"bend": 12, "young-mod": 4, "friction": 1.6} if g.name == "trousers" else {"bend": 1.5}, "press": 12.0, **({"wide": wide} if wide > 1.0 else {}),
                               "grip": fabric["friction"] if g.name == "trousers" else 0.0,       # or they slide off a waist that is not narrower than the hips
                               "slide": 0.0 if g.name != "trousers" else 0.13 if "sit" in poses else fabric["friction"]})    # sitting down, less of it, or they ride up to the knees
        if g.style == "shirt":
            job["garments"][-1]["firm"] = {"bend": 8, "young-mod": 2}
        if g.style == "shorts":
            # A pronounced waist holds soft elastic. On straight hips it needs a firmer grip.
            soft = soft_band(m) and "shorts" not in refit
            job["garments"][-1]["firm"] = {"young-mod": 0.15 if soft else 0.85, "bend": 5, "friction": 1.6 if soft else 2.5}
        # New cuts
        if more and g.style == "track_pants":
            # A lighter elastic stretches over the hip while the ends meet.
            job["garments"][-1]["firm"] = {"young-mod": .85, "bend": 5, "friction": 2.5}
        # End cuts
    job["ease-rest-shape"] = 0.0 if any("wide" in x for x in job["garments"]) else 1.0     # the solver cannot do it beside a shrinking garment
    job["timeline"] = timeline(job)
    # Let the waist close without tension, then draw it in while the cloth falls, before it grips.
    if garments and "sew_ease" in garments[0].info:
        scale = garments[0].info["sew_ease"]
        job["timeline"]["garments"]["trousers"]["shrink-x"] = [(0, scale), (sew + hold, scale), (sew + hold + fall * 2 / 3, 1.0)]
    name = name or os.path.basename(out)
    t1 = time.time()
    r, info = solve(data, job, out=out, limit=limit)
    log = {"name": name, "measures": {k: v for k, v in m.items()}, "outside_range": list(check(m)), "prepare_s": round(t1 - t0, 1), **info,
           "arms_opened_deg_and_least_skin_area": opened, "skin_that_lets_cloth_pass": int(fold.sum()),
           "skin_pressed_mm": {p: round(float(depth[int(np.argmin(np.abs(times - t)))].max()) * 1000, 1) for p, t in stops.items()}, "stops": stops, "vertices": {k: len(a["uv"]) for k, a in cloth.items()},
           "triangles": {k: len(a["tri"]) for k, a in cloth.items()}, "seams": {g.name: g.report() for g in garments},
           "cut": {g.name: {k: np.round(x, 4).tolist() for k, x in g.info.items()} for g in garments}, "poses": {}}
    index = r["index"]
    for pose, t in stops.items():
        f = int(round(t * fps))
        if f > index[-1]:
            log["poses"][pose] = "not reached"
            continue
        i = int(np.argmin(np.abs(index - f)))
        if not all(np.isfinite(r[g][i]).all() for g in cloth):
            log["poses"][pose] = "broke down"
            continue
        at = int(np.argmin(np.abs(times - t)))
        back = np.array([0, shift[at], 0], np.float32)                 # as Person.pose gives it, with the hips where they were
        bv = frames[at] - back
        put = {"body_v": bv, "body_quads": person.quads, "body_skin": person.skin}
        put.update(pose_and_push(person, pose, bv), shoes=worn_with(shoes))
        if "jacket" in what:
            put["jacket"] = True
        if pose == "sit" and seat is not None:
            put["seat_v"], put["seat_tri"] = block(*seat)[0] - back, block(*seat)[1]
        report = {}
        for g, a in cloth.items():
            v = r[g][i] - back
            put[g + "_style"] = a["style"]
            put.update({f"{g}_v": v, f"{g}_tri": a["tri"], f"{g}_uv": a["uv"], f"{g}_piece": a["piece"], f"{g}_ties": a["ties"],
                        f"{g}_seam": a["seam"], f"{g}_piece_names": a["piece_names"], f"{g}_seam_names": a["seam_names"], f"{g}_border": a["border"]})
            gap = np.linalg.norm(v[a["ties"][:, 0]] - v[a["ties"][:, 1]], axis=1)
            speed = np.linalg.norm(v + back - r[g][i - 1], axis=1) * fps
            report[g] = dict(seam_gap_mm_max=round(float(gap.max()) * 1000, 2), seam_gap_mm_mean=round(float(gap.mean()) * 1000, 2),
                             speed_mm_s_p95=round(float(np.percentile(speed, 95)) * 1000, 1), z=[round(float(x), 3) for x in (v[:, 2].min(), v[:, 2].max())])
            if g == "trousers":                                       # how far below its drafted height the band sits: the skin next to it now, in the sewing pose
                band = np.isin(a["piece"], [k for k, n in enumerate(a["piece_names"]) if str(n).startswith("band")])
                near = Points(bv[person.skin]).query(v[band])[1]
                report[g]["band_slid_mm"] = round(float(next(x for x in garments if x.name == g).info["band_z"] - np.median(frames[0][person.skin][near, 2])) * 1000, 1)
            if "tee back" in a["piece_names"] and pose != "sit":      # someone who sits bends, and cloth may fold there
                across, any_way = folded_over(v, a["tri"], a["piece"], list(a["piece_names"]).index("tee back"))
                report[g].update(folded_over_cm2=round(across, 1), turned_over_cm2=round(any_way, 1))
                if a["style"] == "tee" and across > FOLD_CM2:
                    # A fold at the seat does not call for a shorter shoulder.
                    upper = a["tri"][(a["uv"][a["tri"], 1] > m["_levels"]["armpit"]).all(axis=1)]
                    high, _ = folded_over(v, upper, a["piece"], list(a["piece_names"]).index("tee back"))
                    report[g]["upper_fold_cm2"] = round(high, 1)
        if "tailored" in what:
            press(garments[0], put["trousers_v"])
        np.savez_compressed(f"{out}_{pose}.npz", **put)
        log["poses"][pose] = report
    log["total_s"] = round(time.time() - t0, 1)
    json.dump(log, open(out + "_log.json", "w"), indent=1, default=float)
    return log, r, cloth
