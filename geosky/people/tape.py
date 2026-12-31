"""The measures of a tailor or an anthropometrist, taken on the body model: breadths, depths, lengths and girths.

    names, change, mean = tape.directions(model)          # (T,), (T, 352), (T,) in millimeters
    tape.measure(model, identity)                          # {"stature": 1708.3, "waist_girth": 951.0, ...}

``traits.py`` names what an eye sees; this file has what surveys such as ANSUR II report, so that ``population.py`` can ask the
body for a waist of 860 mm. A girth is the length of a tape around a cut through the body: it lies on the convex outline of the
cut, as a real tape does. Every measure is taken as linear in the identity numbers, with the tape on the same skin for everyone,
which is exact for straight distances along an axis and good to about 1% for girths.
"""
from __future__ import annotations

import numpy as np

MM = 0.001


def _basis(model, rows):
    """How the vertices ``rows`` move with each identity number: (D, len(rows), 3)."""
    out = np.zeros((model.identity_dim, len(rows), 3))
    for cols, moved, b in model.id_blocks:
        moved = np.arange(model.nv)[moved]
        _, here, there = np.intersect1d(rows, moved, return_indices=True)
        out[np.ix_(np.arange(model.identity_dim)[cols], here)] = np.asarray(b).reshape(-1, len(moved), 3)[:, there]
    return out


def _hull(p):
    """Indices of the convex outline of points in a plane, in order."""
    order = np.lexsort((p[:, 1], p[:, 0]))
    cross = lambda o, a, b: (p[a, 0] - p[o, 0]) * (p[b, 1] - p[o, 1]) - (p[a, 1] - p[o, 1]) * (p[b, 0] - p[o, 0])
    out = []
    for walk in (order, order[::-1]):
        half = []
        for i in walk:
            while len(half) > 1 and cross(half[-2], half[-1], i) <= 0:
                half.pop()
            half.append(int(i))
        out += half[:-1]
    return np.array(out)


class _Taker:
    """Collects measures as {vertex: weight on x, y, z}; joints count as vertices after the last one."""

    def __init__(self, model):
        self.m, self.v = model, np.asarray(model.template, float)
        self.j = {n: np.asarray(p, float) for n, p in zip(model.joint_names, model.template_joints)}
        self.at = {n: model.nv + i for i, n in enumerate(model.joint_names)}
        joint = np.array(model.joint_names)[np.asarray(model.control)[np.asarray(model.w_idx)[:, 0]]]
        self.skin = model.group("skin_exterior") > 0
        self.on = lambda *names: self.skin & np.isin(joint, names)
        self.trunk = self.on("hips", "spine_1", "spine_2", "spine_3", "left_leg", "right_leg", "left_shoulder", "right_shoulder")
        self.terms, self.mean = {}, {}

    def straight(self, name, *parts):
        """The sum of weight * coordinate over ``parts``: (vertices or a joint's name, axis, weight)."""
        terms, mean = [], 0.0
        for pick, axis, weight in parts:
            if isinstance(pick, str):
                rows, at = [self.at[pick]], self.j[pick][axis]
            else:
                rows = np.atleast_1d(pick)
                at = self.v[rows, axis].mean()
            w = np.zeros((len(rows), 3))
            w[:, axis] = weight / len(rows)
            terms.append((np.asarray(rows), w))
            mean += weight * at
        self.terms[name], self.mean[name] = terms, mean

    def between(self, name, a, b):
        """The distance of two joints."""
        d = self.j[b] - self.j[a]
        u = d / np.linalg.norm(d)
        self.terms[name] = [(np.array([self.at[a], self.at[b]]), np.stack([-u, u]))]
        self.mean[name] = float(np.linalg.norm(d))

    def extent(self, name, pick, axis, height=None, band=0.008):
        """From one side to the other along an axis, at a height."""
        near = np.flatnonzero(pick & (np.abs(self.v[:, 2] - height) < band)) if height is not None else np.flatnonzero(pick)
        x = self.v[near, axis]
        high, low = near[np.argsort(-x)[:3]], near[np.argsort(x)[:3]]
        self.straight(name, (high, axis, 1.0), (low, axis, -1.0))

    def girth(self, name, pick, point, along):
        """A tape around the part of the body whose vertices are ``pick``, through ``point`` and across ``along``."""
        self._store(name, *self._tape(pick, point, along))

    def widest(self, name, pick, points, along):
        """The largest (or for a wrist the smallest) girth among several places along a limb."""
        found = [self._tape(pick, p, along) for p in points]
        self._store(name, *found[int(np.argmax([f[1] for f in found]))])

    def narrowest(self, name, pick, points, along):
        found = [self._tape(pick, p, along) for p in points]
        self._store(name, *found[int(np.argmin([f[1] for f in found]))])

    def _store(self, name, terms, length):
        self.terms[name], self.mean[name] = terms, length

    def _tape(self, pick, point, along):
        n = np.asarray(along, float) / np.linalg.norm(along)
        q = self.m.quads[pick[self.m.quads].all(1)]
        e = np.unique(np.sort(np.stack([q, np.roll(q, 1, 1)], -1).reshape(-1, 2), 1), axis=0)
        h = (self.v - point) @ n
        e = e[(h[e[:, 0]] > 0) != (h[e[:, 1]] > 0)]
        t = h[e[:, 0]] / (h[e[:, 0]] - h[e[:, 1]])
        p = self.v[e[:, 0]] * (1 - t)[:, None] + self.v[e[:, 1]] * t[:, None]
        u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        ring = _hull(np.column_stack([p @ u, p @ np.cross(n, u)]))
        a, p = ring, p[ring]
        step = np.roll(p, -1, 0) - p
        size = np.linalg.norm(step, axis=1)
        way = step / np.maximum(size, 1e-9)[:, None]
        pull = np.roll(way, 1, 0) - way                                  # how the length changes when a point of the tape moves
        return [(e[a, 0], pull * (1 - t[a])[:, None]), (e[a, 1], pull * t[a][:, None])], float(size.sum())


def _take(model) -> _Taker:
    k = _Taker(model)
    v, j, g = k.v, k.j, lambda n: model.group(n) > 0
    up = np.array([0.0, 0.0, 1.0])
    tall = v[:, 2].max()
    top, sole = int(np.argmax(v[:, 2])), int(np.argmin(v[:, 2]))
    middle = np.abs(v[:, 0]) < 0.006
    floor = (sole, 2, -1.0)
    k.straight("stature", (top, 2, 1.0), floor)
    k.straight("neck_height", ("neck", 2, 1.0), floor)
    k.straight("hip_height", ("left_leg", 2, 0.5), ("right_leg", 2, 0.5), floor)
    k.straight("knee_height", ("left_knee", 2, 0.5), ("right_knee", 2, 0.5), floor)
    k.straight("shoulder_breadth", ("left_arm", 0, 1.0), ("right_arm", 0, -1.0))
    k.between("upper_arm_length", "left_arm", "left_elbow")
    k.between("forearm_length", "left_elbow", "left_hand")

    # shares of the stature at which ANSUR II takes these, on average: waist at the navel, chest at the nipples, hips where they are widest
    chest, waist, hips = 0.728 * tall, 0.603 * tall, 0.500 * tall
    k.girth("chest_girth", k.trunk, [0, 0, chest], up)
    k.girth("waist_girth", k.trunk, [0, 0, waist], up)
    k.girth("hip_girth", k.trunk, [0, 0, hips], up)
    k.extent("waist_breadth", k.trunk, 0, waist)
    k.extent("hip_breadth", k.trunk, 0, hips)
    k.extent("chest_depth", k.trunk, 1, chest)
    k.extent("waist_depth", k.trunk, 1, waist)
    k.extent("buttock_depth", k.trunk, 1, hips)
    # how far the belly stands out, below the navel, before a straight line from above the navel to the groin
    front = lambda z: (lambda near: near[np.argsort(v[near, 1])[:3]])(np.flatnonzero(k.trunk & (v[:, 1] < 0) & (np.abs(v[:, 0]) < 0.035) & (np.abs(v[:, 2] - z * tall) < 0.012)))
    k.straight("belly", (front(0.64), 1, 0.53), (front(0.49), 1, 0.47), (front(0.57), 1, -1.0))

    neck = k.on("neck", "head", "spine_3") & ~g("ears") & ~g("hockey_mask")
    slope = j["head"] - j["neck"]
    k.narrowest("neck_girth", neck & (v[:, 2] < j["head"][2] + 0.03), [j["neck"] + s * slope for s in np.linspace(0.35, 0.95, 9)], slope)
    leg, arm = k.on("left_leg", "left_knee", "left_foot"), k.on("left_arm", "left_elbow", "left_hand")
    thigh, shin = j["left_knee"] - j["left_leg"], j["left_foot"] - j["left_knee"]
    k.girth("thigh_girth", leg, j["left_leg"] + 0.24 * thigh, thigh)
    k.widest("calf_girth", leg, [j["left_knee"] + s * shin for s in np.linspace(0.2, 0.5, 7)], shin)
    k.narrowest("ankle_girth", leg, [j["left_knee"] + s * shin for s in np.linspace(0.70, 0.92, 7)], shin)
    upper, fore = j["left_elbow"] - j["left_arm"], j["left_hand"] - j["left_elbow"]
    # Keep the survey fit on the same skin when the elbow narrows. Measure the new girths, but take their changes from the published arm.
    published = _Taker(model)
    published.v = np.asarray(model.published, float)
    for name, start, bone, cuts in (("upper_arm_girth", j["left_arm"], upper, np.linspace(0.5, 0.7, 4)),
                                    ("forearm_girth", j["left_elbow"], fore, np.linspace(0.08, 0.35, 6))):
        points = [start + s * bone for s in cuts]
        k.widest(name, arm, points, bone)
        published.widest(name, arm, points, bone)
        k.terms[name] = published.terms[name]
    k.narrowest("wrist_girth", arm, [j["left_elbow"] + s * fore for s in np.linspace(0.8, 1.0, 6)], fore)

    hand = np.flatnonzero(g("left_hand") & k.skin)
    way = j["left_hand_middle_4"] - j["left_hand"]
    way /= np.linalg.norm(way)
    tip = hand[np.argmax(v[hand] @ way)]
    k.terms["hand_length"] = [(np.array([tip, k.at["left_hand"]]), np.stack([way, -way]))]
    k.mean["hand_length"] = float((v[tip] - j["left_hand"]) @ way)
    across = j["left_hand_index_2"] - j["left_hand_pinky_2"]
    across /= np.linalg.norm(across)
    at = (v[hand] - 0.5 * (j["left_hand_index_2"] + j["left_hand_pinky_2"])) @ way
    palm = hand[(at > -0.022) & (at < -0.002)]
    a, b = palm[np.argmax(v[palm] @ across)], palm[np.argmin(v[palm] @ across)]
    k.terms["hand_breadth"] = [(np.array([a, b]), np.stack([across, -across]))]
    k.mean["hand_breadth"] = float((v[a] - v[b]) @ across)
    foot = k.skin & (v[:, 0] > 0) & (v[:, 2] < 0.10)
    k.extent("foot_length", foot, 1)

    # the head, by the landmarks of the surveys
    skin = k.skin & g("head")
    ears = g("ears")
    pupil = [np.flatnonzero(g("pupils") & (v[:, 0] * s > 0)) for s in (1, -1)]
    eye = v[np.concatenate(pupil)].mean(0)
    k.straight("pupil_distance", (pupil[0], 0, 1.0), (pupil[1], 0, -1.0))
    skull = skin & ~ears & (v[:, 2] > eye[2] + 0.012)
    level = max(np.arange(eye[2] + 0.02, eye[2] + 0.07, 0.005), key=lambda z: np.ptp(v[skull & (np.abs(v[:, 2] - z) < 0.004), 0]))
    k.extent("head_breadth", skull, 0, level)
    k.extent("head_length", skull, 1)
    k.girth("head_girth", skin & ~ears, [0, 0, eye[2] + 0.030], up)
    ear_front = v[ears, 1].min()
    face = skin & ~ears & (v[:, 1] < ear_front + 0.002)
    level = max(np.arange(eye[2] - 0.030, eye[2] - 0.004, 0.004), key=lambda z: np.ptp(v[face & (np.abs(v[:, 2] - z) < 0.004), 0]))
    k.extent("cheekbone_breadth", face, 0, level)
    # the profile of the nose: the front-most skin of the middle at each height, in millimeters from the pupils
    front = skin & ~ears & ~g("mouth_sock") & ~g("eye_sockets") & (v[:, 1] < eye[1] + 0.05)
    seen = (v - eye) / MM
    line = {}
    for height in range(-60, 14, 2):
        near = np.flatnonzero(front & (np.abs(seen[:, 0]) < 3) & (np.abs(seen[:, 2] - height) < 2))
        line[height] = int(near[np.argmin(seen[near, 1])])
    tip = line[max((h for h in line if -48 < h < -24), key=lambda h: -seen[line[h], 1])]
    sellion = line[max((h for h in line if h > -8), key=lambda h: seen[line[h], 1])]
    subnasale = line[max((h for h in line if -58 < h < -42), key=lambda h: seen[line[h], 1])]
    chin = np.flatnonzero(front & (np.abs(seen[:, 0]) < 6) & g("chin_region"))
    k.straight("face_length", (sellion, 2, 1.0), (int(chin[np.argmin(v[chin, 2])]), 2, -1.0))
    ala = front & (np.abs(seen[:, 2] + 39) < 4.5) & (seen[:, 1] < -11.5)      # the wings, where they still stand off the cheek
    k.extent("nose_breadth", ala, 0)
    k.straight("nose_protrusion", (subnasale, 1, 1.0), (tip, 1, -1.0))
    sockets = [np.flatnonzero(g("eye_sockets") & (v[:, 0] * s > 0)) for s in (1, -1)]
    inner = [c[np.argsort(s * v[c, 0])[:2]] for c, s in zip(sockets, (1, -1))]
    k.straight("eye_corner_distance", (inner[0], 0, 1.0), (inner[1], 0, -1.0))
    k.straight("ear_length", (np.flatnonzero(ears)[np.argsort(-v[ears, 2])[:3]], 2, 1.0), (np.flatnonzero(ears)[np.argsort(v[ears, 2])[:3]], 2, -1.0))
    return k


def directions(model) -> tuple:
    """Names of the measures, how each changes with the identity numbers (T, 352), and its average; millimeters."""
    if getattr(model, "_tape", None) is None:
        k = _take(model)
        rows = np.unique(np.concatenate([r for terms in k.terms.values() for r, _ in terms]))
        skin = rows[rows < model.nv]
        moves = np.zeros((model.identity_dim, len(rows), 3))
        moves[:, :len(skin)] = _basis(model, skin)
        if len(rows) > len(skin):
            moves[:, len(skin):] = np.asarray(model.joint_basis, float).reshape(model.identity_dim, -1, 3)[:, rows[len(skin):] - model.nv]
        at = {r: i for i, r in enumerate(rows)}
        change = [sum(np.einsum("dvk,vk->d", moves[:, [at[i] for i in r]], w) for r, w in terms) for terms in k.terms.values()]
        model._tape = list(k.terms), np.array(change) / MM, np.array(list(k.mean.values())) / MM
    return model._tape


def measure(model, identity) -> dict:
    """The measures of a person, in millimeters."""
    names, change, mean = directions(model)
    return {n: float(x) for n, x in zip(names, mean + change @ np.asarray(identity, float))}
