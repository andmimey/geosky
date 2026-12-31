"""A body from numbers: who it is, what its face does, how it stands.

    from geosky import people
    m = people.Model()                                   # needs `geosky people fetch` once
    vertices, joints = m(identity, expression, rotations, translation)

Meters, +Z up, the body faces -Y and stands on z = 0 in its rest pose, arms out and down. ``identity`` has 352
numbers (61 bone lengths, then soft tissue of body, face, teeth, hands, eyes), ``expression`` 383, and ``rotations``
is one axis-angle per control joint (64 x 3, radians) in the joint's own frame, whose third axis runs along the
bone. All of them may be left out. ``Model.J`` maps a joint's name to its row.

The data is Google's GNM v4 body (Apache-2.0); the file and its meaning are theirs, and this evaluator gives the
same vertices as their code to a thousandth of a millimeter. It is written for a body that is posed many times:

- a basis is stored only on the vertices it moves, so a face component costs 17,711 rows and not 37,105;
- the person is kept between calls, since a pose changes often and a body seldom;
- skinning visits only the joints that move a vertex, two on average, not all 88.

On one thread a new pose takes 10 ms here against 20 ms in GNM's NumPy code, and 0.7 ms with the skinning loop
compiled (measured in C; the Rust core does not have it yet).
"""

from __future__ import annotations

import hashlib
import os
import urllib.request

import numpy as np

from .. import native

F = np.float32
SOURCE = "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_body.npz"
SHA256 = "262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353"
#: GNM has y up and looks along +z; geosky has z up and a body that looks along -y
AXES = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], F)


def model_path() -> str:
    """Where the converted body is kept: ``GEOSKY_PEOPLE_MODEL``, or the user's cache."""
    given = os.environ.get("GEOSKY_PEOPLE_MODEL")
    if given:
        return given
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "geosky", "people", "body.npz")


def fetch(path: str | None = None, source: str | None = None) -> dict:
    """Download GNM's body file, or read ``source`` if you have it already, and write geosky's own."""
    path = path or model_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    raw = source
    if raw is None:
        raw = path + ".download"
        urllib.request.urlretrieve(SOURCE, raw)
        with open(raw, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != SHA256:
            raise ValueError(f"{SOURCE} is not the file this was written for (sha256 {digest})")
    info = convert(raw, path)
    if source is None:
        os.remove(raw)
    from . import lod
    return {"file": path, **info, "levels": lod.build_levels(path)}


def convert(raw: str, out: str) -> dict:
    """GNM's .npz to ours: axes turned, bases cut down to the vertices they move, skinning as short lists."""
    d = np.load(raw, allow_pickle=False)
    turn = lambda a: np.asarray(a, F) @ AXES.T
    o = {
        "template": turn(d["template_vertex_positions"]), "template_joints": turn(d["template_joint_positions"]),
        "parents": d["joint_parent_indices"].astype(np.int32),
        "orient": np.einsum("ab,jbc->jac", AXES, d["bone_aligned_template_joint_orientations"]).astype(F),
        "joint_basis": turn(d["joint_identity_basis"]).reshape(len(d["joint_identity_basis"]), -1),
        "rig_control": d["deformation_rig/control_joint_indices"].astype(np.int32),
        "rig_driver": d["deformation_rig/twist_driver_indices"].astype(np.int32),
        "rig_fraction": d["deformation_rig/twist_fractions"].astype(F),
        "rig_names": d["deformation_rig/joint_names"], "quads": d["quads"].astype(np.int32),
        "joint_names": d["joint_names"], "identity_names": d["identity_names"], "expression_names": d["expression_names"],
        "skeletal_pca_mapping": d["skeletal_pca_mapping"].astype(F), "uvs": d["quad_uvs"].astype(F),
        "vertex_groups": d["vertex_groups"] > 0, "vertex_group_names": d["vertex_group_names"],
        "source": np.array("Google GNM v4.0 body, Apache-2.0, https://github.com/google/GNM"),
    }

    def blocks(basis, tag):
        moved = np.abs(basis).max(axis=2) > 0
        same = {}
        for comp in range(len(basis)):                           # components that move the same vertices share a block
            same.setdefault(moved[comp].tobytes(), []).append(comp)
        n = 0
        for cols in same.values():
            rows = np.flatnonzero(moved[cols[0]])
            if len(rows):
                o[f"{tag}{n}_cols"], o[f"{tag}{n}_rows"] = np.asarray(cols, np.int32), rows.astype(np.int32)
                o[f"{tag}{n}_basis"] = turn(basis[cols][:, rows]).reshape(len(cols), -1)
                n += 1
        o[f"{tag}_blocks"] = n
        return n

    ni, ne = blocks(d["vertex_identity_basis"], "id"), blocks(d["expression_basis"], "ex")
    W = d["deformation_rig/skinning_weights"]
    most = int((W > 0).sum(axis=0).max())
    idx = np.argsort(-W, axis=0)[:most].T.astype(np.int32)
    o["w_idx"], o["w_val"] = idx, np.take_along_axis(W.T, idx, axis=1).astype(F)
    np.savez(out, **o)
    return {"vertices": len(o["template"]), "identity_blocks": ni, "expression_blocks": ne, "influences": most}


def rodrigues(r):
    """Axis-angles (n, 3) as rotation matrices (n, 3, 3)."""
    r = np.asarray(r, np.float64)
    a = np.linalg.norm(r, axis=-1)
    k = r / np.where(a < 1e-12, 1.0, a)[:, None]
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = np.sin(a)[:, None, None], np.cos(a)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def twist_angle(r, axis):
    """How far each axis-angle turns about ``axis`` (swing-twist decomposition)."""
    h2 = 0.25 * np.sum(r * r, axis=-1)
    small = h2 < 1e-16
    h = np.sqrt(np.where(small, 1.0, h2))
    real = np.where(small, 1.0, np.cos(h))
    scale = np.where(small, 0.5, 0.5 * np.sin(h) / h)
    return 2.0 * np.arctan2(scale * np.sum(r * axis, axis=-1), real)


class Model:
    def __init__(self, path: str | None = None, flank: bool = True):
        """``flank`` keeps the hip from standing out like a shelf below the waist (``flank.smooth``)
        and sets hips, belly and calves of the average right (``proportions``); False is GNM as it was published."""
        self.flank = flank
        path = path or model_path()
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is not there; `geosky people fetch` downloads and converts it")
        z = np.load(path, allow_pickle=False)
        self.data = z
        self.template, self.template_joints = z["template"], z["template_joints"]
        self.parents = z["parents"]
        self.orient = z["orient"].astype(np.float64)             # (J, 3, 3): the frame of each joint, bone along its third axis
        self.id_blocks = self._merge([(z[f"id{i}_cols"], z[f"id{i}_rows"], z[f"id{i}_basis"]) for i in range(int(z["id_blocks"]))],
                                     len(self.template))
        self.ex_blocks = [(z[f"ex{i}_cols"], z[f"ex{i}_rows"], z[f"ex{i}_basis"]) for i in range(int(z["ex_blocks"]))]
        self.joint_basis = z["joint_basis"]
        self.control, self.driver, self.fraction = z["rig_control"], z["rig_driver"], z["rig_fraction"]
        self.w_idx, self.w_val = z["w_idx"], z["w_val"]          # (V, 6): joints and weights of each vertex, strongest first
        used = self.w_val > 0
        if not used.any(axis=1).all():
            raise ValueError(f"{path}: a vertex follows no joint")
        self.flat_j, self.flat_w = self.w_idx[used], self.w_val[used]
        self.flat_start = np.concatenate([[0], np.cumsum(used.sum(axis=1))[:-1]])
        self.flat_j64, self.flat_start64 = self.flat_j.astype(np.int64), self.flat_start.astype(np.int64)   # for the compiled core
        self.quads = z["quads"]
        self.joint_names = [str(s) for s in z["joint_names"]]
        self.rig_names = [str(s) for s in z["rig_names"]]
        self.identity_names = [str(s) for s in z["identity_names"]]
        self.J = {n: i for i, n in enumerate(self.joint_names)}
        self.identity_dim, self.expression_dim = len(self.identity_names), len(z["expression_names"])
        self.published = self.template                           # GNM's own average
        if flank:
            from .proportions import settle
            self.template = settle(self.template, self.template_joints, z["joint_names"], self.control, self.w_idx, self.w_val)
        self.nv, self.nj = len(self.template), len(self.parents)
        self._groups = {str(n): i for i, n in enumerate(z["vertex_group_names"])}
        self._key = None

    @staticmethod
    def _merge(blocks, nv):
        """Every component that moves more than a third of the body goes into one block over all vertices:
        one product instead of sixty."""
        big = [b for b in blocks if len(b[1]) > nv // 3]
        if len(big) < 2:
            return blocks
        cols = np.concatenate([b[0] for b in big])
        basis = np.zeros((len(cols), nv, 3), F)
        at = 0
        for c, rows, b in big:
            basis[at:at + len(c), rows] = b.reshape(len(c), -1, 3)
            at += len(c)
        return [b for b in blocks if len(b[1]) <= nv // 3] + [(cols, np.arange(nv), basis.reshape(len(cols), -1))]

    def group(self, name: str) -> np.ndarray:
        """A named set of vertices as a mask: skin, head, left_hand, irises, teeth, upper_lip, ..."""
        if name not in self._groups:
            raise KeyError(f"no vertex group {name!r}; there are: {', '.join(sorted(self._groups))}")
        return self.data["vertex_groups"][self._groups[name]]

    def sample_identity(self, seed: int = 0, spread: float = 0.8) -> np.ndarray:
        """A person drawn at random: limb proportions that vary together as they do in people, and independent
        soft tissue. ``spread`` 1 is the variety of the people the model was learned from; 0 is the average body."""
        rng = np.random.default_rng([seed, 86243])
        identity = np.zeros(self.identity_dim, F)
        names = self.identity_names
        skel = [i for i, n in enumerate(names) if n.startswith("skel_")]
        identity[skel] = (spread * rng.standard_normal(len(skel)).astype(F)) @ self.data["skeletal_pca_mapping"]
        soft = [i for i, n in enumerate(names) if n.startswith(("body_", "face_", "hand_"))]
        identity[soft] = spread * rng.standard_normal(len(soft))
        return identity

    # ---- the person
    def shape(self, identity=None, expression=None):
        """Vertices and joints before any pose. The identity's share is kept until another identity is asked for."""
        identity = np.zeros(self.identity_dim, F) if identity is None else np.asarray(identity, F)
        key = identity.tobytes()
        if key != self._key:
            v = self.template.copy()
            for cols, rows, basis in self.id_blocks:
                c = identity[cols]
                if c.any():
                    v[rows] += (c @ basis).reshape(-1, 3)
            if self.flank and identity.any():
                from .flank import smooth
                v = smooth(self, v)
            self._bind = v
            self._joints = self.template_joints + (identity @ self.joint_basis).reshape(-1, 3)
            self._bind.setflags(write=False)                     # kept for the next call: not the caller's to change
            self._joints.setflags(write=False)
            self._key = key
        v = self._bind
        if expression is not None and np.any(expression):
            v = v.copy()
            e = np.asarray(expression, F)
            for cols, rows, basis in self.ex_blocks:
                c = e[cols]
                if c.any():
                    v[rows] += (c @ basis).reshape(-1, 3)
        return v, self._joints

    # ---- the pose
    def transforms(self, joints, rotations=None, translation=None):
        """Where the 88 deformation joints take the body: rotations (88, 3, 3) and offsets (88, 3) such that a point p
        of the unposed body lands on R p + t; and the posed positions of the 64 control joints."""
        rot = np.zeros((self.nj, 3)) if rotations is None else np.asarray(rotations, np.float64)
        rw = np.einsum("jmn,jn->jm", self.orient, rot)             # the same turns about world axes
        R = rodrigues(rw)
        j = np.asarray(joints, np.float64)
        Rw = np.empty_like(R)
        tw = np.empty((self.nj, 3))
        Rw[0] = R[0]
        tw[0] = j[0] + (0.0 if translation is None else np.asarray(translation, np.float64))
        for i in range(1, self.nj):
            p = self.parents[i]
            Rw[i] = Rw[p] @ R[i]
            tw[i] = Rw[p] @ (j[i] - j[p]) + tw[p]
        c = self.control
        Rd, at = Rw[c].copy(), tw[c]
        has = self.driver >= 0                                    # helpers that take up part of a limb's twist
        if has.any():
            followed, drv = c[has], self.driver[has]
            axes = self.orient[followed][:, :, 2]
            angle = (self.fraction[has] - (drv == followed)) * twist_angle(rw[drv], axes)
            Rd[has] = Rd[has] @ rodrigues(axes * angle[:, None])
        return Rd, at - np.einsum("dij,dj->di", Rd, j[c]), tw

    def skin(self, v, Rd, t, rows=None):
        """Linear blend skinning over the joints that move each vertex. ``rows`` are other weights than the body's own: all of
        them one after the other, the joint of each, and where those of each vertex begin."""
        weight, joint, start = rows or (self.flat_w, self.flat_j64, self.flat_start64)
        M = np.concatenate([Rd, t[:, :, None]], axis=2).astype(F).reshape(-1, 12)
        if native.core:
            return native.core.skin(np.ascontiguousarray(v, F), M, weight, joint, start)
        A = np.add.reduceat(weight[:, None] * M[joint], start, axis=0)
        out = A[:, 3::4].copy()
        for i in range(3):
            out[:, i] += A[:, 4 * i] * v[:, 0] + A[:, 4 * i + 1] * v[:, 1] + A[:, 4 * i + 2] * v[:, 2]
        return out

    def __call__(self, identity=None, expression=None, rotations=None, translation=None):
        """Posed vertices (37105, 3) and control joints (64, 3). This is GNM's own result; ``deform.Deformer`` goes
        on from it where joints fold."""
        v, j = self.shape(identity, expression)
        Rd, t, posed = self.transforms(j, rotations, translation)
        return self.skin(v, Rd, t), posed.astype(F)
