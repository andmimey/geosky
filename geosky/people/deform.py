"""What skinning alone gets wrong where a limb folds, put right without anything learned from scans.

GNM's body is skinned linearly and has no pose correctives. Bend its knee to 150 degrees and the back of the thigh
and the calf pass 5 cm through each other; the leg reads as one lump. Three steps, each a rule about flesh:

1. **Mush.** The skinned mesh is smoothed, and the detail the unposed body had over its own smoothing is put back
   in the frame of the surface (delta mush). It acts only where a vertex follows more than one joint.
2. **Contact.** Two bones that fold onto each other have a plane halfway between them through the joint. Flesh of
   the upper bone stays on its side and flesh of the lower on the other, so the fold becomes a crease.
3. **Volume.** What was pressed flat comes out beside the crease: the surface near the contact moves along its
   normals until the limb holds the volume it had unposed.

    d = Deformer(model, identity)
    vertices, joints = d(rotations, expression=None, translation=None)

On the average body at 150 degrees: 53 mm of flesh through flesh becomes under 3 mm, the limb keeps 96% of its
volume (linear skinning alone: 98%; contact without step 3: 78%), and faces squeezed to under a quarter of their
area go from 13 to 1. ``measure`` gives these numbers for any pose.
"""

from __future__ import annotations

import numpy as np

F = np.float32

#: joints that fold far: (bone above, hinge, bone below) and the joints whose flesh belongs to each side
HINGES = {
    "knee": ("{s}_leg", "{s}_knee", "{s}_foot",
             ["{s}_leg", "{s}_leg_twist_1", "{s}_leg_twist_2", "{s}_leg_twist_3"],
             ["{s}_knee", "{s}_knee_twist_1", "{s}_knee_twist_2", "{s}_knee_twist_3", "{s}_foot", "{s}_toe_base"]),
    "elbow": ("{s}_arm", "{s}_elbow", "{s}_hand",
              ["{s}_arm", "{s}_arm_twist_1", "{s}_arm_twist_2", "{s}_arm_twist_3"],
              ["{s}_elbow", "{s}_elbow_twist_1", "{s}_elbow_twist_2", "{s}_elbow_twist_3", "{s}_hand"]),
}


# ---------------------------------------------------------------- the mesh as a graph
def neighbors(quads, nv):
    """For every vertex the vertices it shares an edge with, as a table padded with the vertex itself."""
    e = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    a = np.concatenate([e[:, 0], e[:, 1]])
    b = np.concatenate([e[:, 1], e[:, 0]])
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    count = np.bincount(a, minlength=nv)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    table = np.repeat(np.arange(nv), count.max()).reshape(nv, -1)
    table[a, np.arange(len(a)) - start[a]] = b
    return table


def smooth(v, table, steps, only=None):
    """Each vertex to the mean of its neighbors, ``steps`` times; with ``only`` (indices) the rest stays put."""
    v = np.array(v, copy=True)
    for _ in range(steps):
        if only is None:
            v = v[table].mean(axis=1)
        else:
            v[only] = v[table[only]].mean(axis=1)
    return v


def normals(v, quads):
    n = np.zeros(v.shape, np.float64)
    fn = np.cross(v[quads[:, 2]] - v[quads[:, 0]], v[quads[:, 3]] - v[quads[:, 1]])
    for k in range(4):
        np.add.at(n, quads[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def frames(v, table, quads, only):
    """A frame on each vertex of ``only`` that turns with the surface: toward its first neighbor, across, and out."""
    n = normals(v, quads)[only]
    t = v[table[only, 0]] - v[only]
    t = t - n * np.sum(t * n, axis=1, keepdims=True)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-20)
    return np.stack([t, np.cross(n, t), n], axis=2)


def volume(v, quads, faces):
    """The volume inside a piece of surface, its open ends closed flat."""
    q = quads[faces]
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    total = np.einsum("ij,ij->i", v[tri[:, 0]], np.cross(v[tri[:, 1]], v[tri[:, 2]])).sum() / 6.0
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    _, inverse, counts = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
    rim = e[counts[inverse.ravel()] == 1]
    label = {}

    def find(x):
        while label.setdefault(x, x) != x:
            label[x] = label[label[x]]
            x = label[x]
        return x

    for a, b in rim:
        label[find(int(a))] = find(int(b))
    loops = {}
    for a, b in rim:
        loops.setdefault(find(int(a)), []).append((a, b))
    for edges in loops.values():                                  # a fan from the middle of each open end
        edges = np.array(edges)
        c = v[np.unique(edges)].mean(axis=0)
        total += np.einsum("j,ij->i", c, np.cross(v[edges[:, 1]], v[edges[:, 0]])).sum() / 6.0
    return abs(float(total))


def _area(v, quads, faces, nv):
    q = quads[faces]
    a = np.linalg.norm(np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]]), axis=1) / 8.0
    out = np.zeros(nv)
    for k in range(4):
        np.add.at(out, q[:, k], a)
    return out


# ---------------------------------------------------------------- the deformer
class Deformer:
    """A person, ready to be posed with joints that fold as flesh does. Build once per identity.

    ``mush`` is the number of smoothing steps (0 switches step 1 off), ``contact`` and ``keep_volume`` switch steps
    2 and 3, and ``hinges`` names the joints that get them (``knee`` and ``elbow``, both sides)."""

    def __init__(self, model, identity=None, mush: int = 12, contact: bool = True, keep_volume: bool = True,
                 hinges=("knee", "elbow"), margin: float = 0.0005):
        self.model, self.identity = model, identity
        self.steps, self.use_contact, self.keep_volume, self.margin = int(mush), contact, keep_volume, margin
        m = model
        bind, joints = m.shape(identity)
        self.bind = bind
        self.table = neighbors(m.quads, m.nv)
        # where more than one joint has a say: 0 on rigid stretches, 1 around joints; never on the head
        mixed = smooth((1.0 - m.w_val.max(axis=1))[:, None].astype(F), self.table, 6)[:, 0]
        self.mask = np.clip(mixed * 4.0, 0.0, 1.0)
        self.mask[m.group("head")] = 0.0
        self.active = np.flatnonzero(self.mask > 0.01)
        if self.steps:
            s = smooth(bind, self.table, self.steps, self.active)
            self.local = np.einsum("vji,vj->vi", frames(s, self.table, m.quads, self.active), (bind - s)[self.active])
        rig = {n: i for i, n in enumerate(m.rig_names)}
        self.hinges = []
        for kind in hinges:
            up, hinge, low, upper, lower = HINGES[kind]
            for s in ("left", "right"):
                ju, jh, jl = (m.J[x.format(s=s)] for x in (up, hinge, low))
                wu = np.where(np.isin(m.w_idx, [rig[x.format(s=s)] for x in upper]), m.w_val, 0).sum(axis=1)
                # everything further out than the hinge belongs to the lower side, fingers and toes included
                below = [rig[x.format(s=s)] for x in lower] + [i for i, n in enumerate(m.rig_names)
                                                              if n.startswith(f"{s}_hand_") and kind == "elbow"]
                wl = np.where(np.isin(m.w_idx, below), m.w_val, 0).sum(axis=1)
                bone = min(np.linalg.norm(joints[ju] - joints[jh]), np.linalg.norm(joints[jl] - joints[jh]))
                dist = np.linalg.norm(bind - joints[jh], axis=1)
                side = np.where(dist < 1.05 * bone, wu - wl, 0.0).astype(F)
                piece = (np.abs(wu - wl) > 0) & (dist < 0.75 * bone)
                faces = np.flatnonzero(piece[m.quads].all(axis=1))
                self.hinges.append({"name": f"{s}_{kind}", "joints": (ju, jh, jl), "side": side,
                                    "near": np.flatnonzero(side != 0), "faces": faces,
                                    "volume": volume(bind, m.quads, faces)})

    # ---- step 1
    def _mush(self, skinned):
        a = self.active
        s = smooth(skinned, self.table, self.steps, a)
        out = s[a] + np.einsum("vij,vj->vi", frames(s, self.table, self.model.quads, a), self.local)
        v = skinned.copy()
        v[a] += self.mask[a, None] * (out - skinned[a])
        return v

    # ---- step 2
    def _contact(self, v, joints, h):
        ju, jh, jl = h["joints"]
        k = joints[jh].astype(np.float64)
        a = joints[ju] - k
        b = joints[jl] - k
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        fold = a + b                                              # points into the fold; short while the limb is straight
        bend = np.linalg.norm(fold)                               # 0.52 at 30 degrees, 1 at 60
        if bend <= 0.5:
            return v, None
        ease = min((bend - 0.5) / 0.5, 1.0)
        ease = ease * ease * (3.0 - 2.0 * ease)                   # nothing meets before 30 degrees; all of it counts from 60
        n = (a - b) / np.linalg.norm(a - b)
        fold /= np.linalg.norm(fold)
        axis = np.cross(a, b)
        axis /= np.linalg.norm(axis)
        near, s = h["near"], h["side"][h["near"]]
        p = v[near] - k
        d = p @ n
        push = np.where(s > 0, np.maximum(self.margin - d, 0), -np.maximum(d + self.margin, 0)) * np.abs(s)
        push = ease * np.where(p @ fold > 0, push, 0.0)           # only on the inside of the bend
        if not push.any():
            return v, None
        along = p @ axis
        width = max(float(np.abs(along).max()), 1e-6)
        out = 0.35 * np.abs(push) * np.sign(along) * np.clip(np.abs(along) / width * 2.0, 0, 1)
        v = v.copy()
        v[near] += (push[:, None] * n + out[:, None] * axis).astype(F)
        pressed = np.zeros(len(v), F)
        pressed[near] = push != 0
        return v, pressed

    # ---- step 3
    def _fold(self, v, joints, h, rounds=4):
        v, pressed = self._contact(v, joints, h)
        if pressed is None or not self.keep_volume:
            return v
        m = self.model
        around = np.flatnonzero(smooth(pressed[:, None], self.table, 3)[:, 0] > 0)
        ring = around
        for _ in range(4):                                        # the neighborhood the flesh may come out in
            ring = np.unique(self.table[ring])
        soft = np.zeros(len(v), F)
        soft[ring] = 1.0
        soft = np.clip(smooth((pressed + 0 * soft)[:, None], self.table, 25, ring)[:, 0] * 6.0, 0.0, 1.0)
        for _ in range(rounds):
            missing = h["volume"] - volume(v, m.quads, h["faces"])
            area = _area(v, m.quads, h["faces"], m.nv) * soft
            if area.sum() < 1e-9 or abs(missing) < 1e-7:
                break
            step = float(np.clip(missing / area.sum(), -0.02, 0.02))
            v = v + ((step * soft)[:, None] * normals(v, m.quads)).astype(F)
            v, _ = self._contact(v, joints, h)
        return v

    def __call__(self, rotations=None, expression=None, translation=None):
        m = self.model
        bind, joints = m.shape(self.identity, expression)
        Rd, t, posed = m.transforms(joints, rotations, translation)
        v = m.skin(bind, Rd, t)
        if self.steps:
            v = self._mush(v)
        if self.use_contact:
            for h in self.hinges:
                v = self._fold(v, posed, h)
        return v.astype(F), posed.astype(F)

    # ---- how good is a pose
    def measure(self, v, joints, hinge: str) -> dict:
        """For one hinge (``right_knee``, ``left_elbow``, ...): the share of its unposed volume the limb holds, how many
        vertices are on the wrong side of the plane between the bones and how deep in millimeters, and how many faces
        are squeezed to under a quarter of their unposed area."""
        h = next(x for x in self.hinges if x["name"] == hinge)
        m = self.model
        ju, jh, jl = h["joints"]
        k = joints[jh].astype(np.float64)
        a, b = joints[ju] - k, joints[jl] - k
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        out = {"volume_share": round(volume(v, m.quads, h["faces"]) / h["volume"], 4), "through": 0, "deepest_mm": 0.0}
        if np.linalg.norm(a + b) > 0.5:
            d = (v - k) @ ((a - b) / np.linalg.norm(a - b))
            wrong = ((h["side"] > 0.5) & (d < 0)) | ((h["side"] < -0.5) & (d > 0))
            if wrong.any():
                out["through"], out["deepest_mm"] = int(wrong.sum()), round(float(np.abs(d[wrong]).max()) * 1000, 1)
        q = m.quads[h["faces"]]
        area = lambda p: np.linalg.norm(np.cross(p[q[:, 2]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 1]]), axis=1)
        out["squeezed_faces"] = int((area(v) / area(self.bind) < 0.25).sum())
        return out
