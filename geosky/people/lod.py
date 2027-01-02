"""One body at five sizes, from a figure that fills the picture to one of a crowd.

    from geosky.people import lod
    body = lod.LodModel(level=3)                         # needs `geosky people fetch` once
    vertices, joints = body(identity, expression, rotations, translation)
    crowd = body.batch(identities, rotations, translations)      # N people at once, (N, V, 3)

| Level | Vertices | Joints | Weights a vertex | What is gone | Off the full body, mean / worst | Good from about |
| 0 | 37,105 | 88 | 6 | nothing | 0 | any distance |
| 1 | 12,000 | 64 | 4 | teeth, tongue, inner eye; twist helpers | 0.7 / 9 mm | 45 m |
| 2 | 4,000 | 44 | 4 | expression; outer finger joints | 1.6 / 23 mm | 105 m |
| 3 | 1,200 | 24 | 2 | finger curl | 4.4 / 56 mm | 255 m |
| 4 | 400 | 20 | 1 | toes, eyes; soft bending | 9.7 / 60 mm | 270 m |

"Good from" is where the worst error is half a pixel of a picture 1080 high through a 50 mm lens; the mean error
gets there ten times closer. A level keeps a subset of the full body's vertices, so nothing new is stored for
shape: bases, joints and weights are picked by index, and the SAME identity and pose arrays drive every level.
``vertex_indices`` are those vertices and ``triangles`` index the level's own. The levels are worked out once by
``build_levels`` (edge collapse onto an endpoint, the error taken over several bodies in bent poses, so that a
collapse that is harmless standing is not chosen if it breaks a knee) and kept beside the body file.

Written with Astra (GPT-6.2). The table: twenty people in random poses with deep knee and
elbow bends, distances from surface to surface.
"""
import os

import numpy as np

from .model import model_path
from .proportions import settle


def levels_path(model_file=None):
    """Where the levels of a body file are kept: beside it."""
    return os.path.splitext(model_file or model_path())[0] + "_levels.npz"


def _triangles(quads):
    return quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def _rotations(vectors):
    angle = np.linalg.norm(vectors, axis=-1, keepdims=True)
    x, y, z = np.moveaxis(vectors, -1, 0)
    zero = np.zeros_like(x)
    cross = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1)
    cross = cross.reshape(vectors.shape[:-1] + (3, 3))
    return (np.eye(3) + np.sinc(angle / np.pi)[..., None] * cross
            + .5 * np.sinc(angle / (2 * np.pi))[..., None] ** 2 * (cross @ cross))


def _rig(z, count):
    names = z['joint_names']
    controls = z['rig_control']
    keep = np.ones(len(controls), bool)
    width = 6
    if count < len(z['template']):
        keep[len(names):] = False
        width = 4
    for i, name in enumerate(names):
        if '_hand_' in name and (count <= 1200 or
                                 (count <= 4000 and name.endswith(('_3', '_4')))):
            keep[i] = False
        if count <= 400 and name.endswith(('_eye', '_toe_base')):
            keep[i] = False
    if count <= 1200:
        width = 1 if count <= 400 else 2
    joints = np.flatnonzero(keep)
    parents = z['parents']
    local = np.searchsorted(joints, np.arange(len(keep)))
    for i in np.flatnonzero(~keep):
        ancestor = controls[i]
        while not keep[ancestor]:
            ancestor = parents[ancestor]
        local[i] = local[ancestor]
    return joints, local, width


def _blocks(z, tag, vertices):
    blocks = []
    for i in range(int(z[tag + '_blocks'])):
        prefix = f'{tag}{i}_'
        cols, rows = z[prefix + 'cols'], z[prefix + 'rows']
        _, local, original = np.intersect1d(vertices, rows, assume_unique=True,
                                             return_indices=True)
        if len(local):
            basis = z[prefix + 'basis'].reshape(len(cols), -1, 3)
            basis = np.ascontiguousarray(basis[:, original].reshape(len(cols), -1))
            blocks.append((cols, local, basis))
    return blocks


class LodModel:
    """Keep the shape rows needed at this level. All levels accept 64 controls."""

    def __init__(self, model_file=None, levels_file=None, level=0, carriers=False):
        """``carriers`` lets shoulders and hips move as in ``deform.Carriers``, at every level; without it they do as GNM's."""
        model_file = model_file or model_path()
        if levels_file is None and level != 0:
            levels_file = levels_path(model_file)
            if not os.path.exists(levels_file):
                raise FileNotFoundError(f"{levels_file} is not there; `geosky people fetch` builds it")
        self.level = level
        with np.load(model_file) as z:
            if levels_file is None:
                vertices = np.arange(len(z['template']))
                self.triangles = _triangles(z['quads'])
                joints, fold, width = _rig(z, len(vertices))
            else:
                with np.load(levels_file) as levels:
                    prefix = f'l{level}_'
                    vertices, self.triangles, joints, fold, width = (
                        levels[prefix + name] for name in
                        ('vertices', 'triangles', 'joints', 'fold', 'width'))
            self.vertex_indices = vertices
            self.template = settle(z['template'], z['template_joints'], z['joint_names'], z['rig_control'], z['w_idx'], z['w_val'])[vertices]
            self.template_joints = z['template_joints']
            self.parents, self.frames = z['parents'], z['orient'].astype(float)
            self.joint_basis = z['joint_basis']
            self.identity_dim, self.expression_dim = len(z['identity_names']), len(z['expression_names'])
            self.id_blocks = _blocks(z, 'id', vertices)
            self.ex_blocks = _blocks(z, 'ex', vertices) if level < 2 else []
            self.joint_indices, self.joint_names = joints, z['rig_names'][joints]
            self.control = z['rig_control'][joints]
            self.driver, self.fraction = z['rig_driver'][joints], z['rig_fraction'][joints]
            idx, val = z['w_idx'][vertices], z['w_val'][vertices]
            if len(joints) < len(fold):
                weights = np.zeros((len(vertices), len(joints)), np.float32)
                np.add.at(weights, (np.arange(len(vertices))[:, None], fold[idx]), val)
                idx = np.argsort(-weights, axis=1, kind='stable')[:, :int(width)]
                val = np.take_along_axis(weights, idx, axis=1)
                val /= val.sum(1, keepdims=True)
            self.w_idx, self.w_val = idx, val
            self.carriers = None
            if carriers:
                from .deform import Carriers
                self.carriers = Carriers(z['joint_names'], self.joint_names, z['orient'], self.template_joints)
                val = self.carriers.weights(idx, val, self.template)
                idx = np.broadcast_to(np.arange(val.shape[1]), val.shape)
            used = val > 0
            self._joint, self._weight = idx[used], val[used]
            self._start = np.r_[0, used.sum(1).cumsum()[:-1]]

    def _evaluate(self, identities, expressions, rotations, translations):
        n = len(identities)
        v = np.broadcast_to(self.template, (n,) + self.template.shape).copy()
        for coefficients, blocks in ((identities, self.id_blocks), (expressions, self.ex_blocks)):
            if coefficients is not None:
                for cols, rows, basis in blocks:
                    v[:, rows] += (coefficients[:, cols] @ basis).reshape(n, len(rows), 3)
        j = self.template_joints + (identities @ self.joint_basis).reshape(n, -1, 3)
        j = j.astype(float)
        if self.carriers:
            rotations = self.carriers.share(rotations)
        axes = np.einsum('jik,njk->nji', self.frames, rotations)
        world = _rotations(axes)
        pos = np.empty_like(j)
        pos[:, 0] = j[:, 0] + translations
        for i, p in enumerate(self.parents[1:], 1):
            pos[:, i] = pos[:, p] + (world[:, p] @ (j[:, i] - j[:, p])[..., None])[..., 0]
            world[:, i] = world[:, p] @ world[:, i]
        c = self.control
        rd = world[:, c]
        twist = self.driver >= 0
        followed, driver = c[twist], self.driver[twist]
        direction = self.frames[followed, :, 2]
        r = axes[:, driver]
        half = .5 * np.linalg.norm(r, axis=-1)
        angle = 2 * np.arctan2(.5 * np.sinc(half / np.pi) * (r * direction).sum(-1),
                                np.cos(half))
        angle *= self.fraction[twist] - (followed == driver)
        rd[:, twist] = rd[:, twist] @ _rotations(direction * angle[..., None])
        offset = pos[:, c] - (rd @ j[:, c, :, None])[..., 0]
        if self.carriers:
            half, at = self.carriers.between(rd, pos, j)
            rd, offset = np.concatenate((rd, half), axis=1), np.concatenate((offset, at), axis=1)
        affine = np.concatenate((rd, offset[..., None]), axis=-1).astype(np.float32)
        blended = np.add.reduceat(affine[:, self._joint] * self._weight[:, None, None],
                                  self._start, axis=1)
        return (blended[..., :3] @ v[..., None])[..., 0] + blended[..., 3], pos

    def __call__(self, identity=None, expression=None, rotations=None, translation=None):
        def one(value, shape, dtype):
            return (np.zeros(shape, dtype) if value is None else np.asarray(value, dtype))[None]
        v, j = self._evaluate(one(identity, self.identity_dim, np.float32),
                              None if expression is None else one(expression, self.expression_dim, np.float32),
                              one(rotations, (len(self.parents), 3), float), one(translation, 3, float))
        return v[0], j[0]

    def batch(self, identities, rotations, translations):
        """Pose N different bodies together with neutral expressions."""
        identities = np.asarray(identities, np.float32)
        if len(identities) == 0:
            return np.empty((0, len(self.template), 3), np.float32)
        return self._evaluate(identities, None, np.asarray(rotations, float),
                              np.asarray(translations, float))[0]


def _samples(model, names):
    rng = np.random.default_rng(73)
    samples = [model.template]
    for sign in (-1, 1, 1):
        pose = rng.normal(0, .16, (len(names), 3))
        for i, name in enumerate(names):
            side = 1 if name.startswith('right') else -1
            if name.endswith('_knee'):
                pose[i, 1] = 1.9 if side == sign else .7
            if name.endswith('_elbow'):
                pose[i, 1] = side * (2.1 if side == sign else .8)
        v, _ = model(rng.normal(0, .65, model.identity_dim),
                     rng.normal(0, .18, model.expression_dim), pose)
        samples.append(v)
    return np.array(samples, dtype=float)


def _quadrics(samples, faces, importance):
    # Each original face contributes its squared plane distance at every pose.
    # Keep these planes after collapse so later rounds still see the original detail.
    result = np.zeros((len(samples), samples.shape[1], 4, 4))
    for positions, q in zip(samples, result):
        a, b, c = positions[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
        plane = np.column_stack((normal, -(normal * a).sum(1)))
        plane *= np.sqrt(importance[faces].max(1))[:, None]
        outer = plane[:, :, None] * plane[:, None, :]
        for corner in faces.T:
            np.add.at(q, corner, outer)
    return result


def _outward(samples, faces):
    """The direction the full surface faces at every vertex, in every pose."""
    result = np.zeros_like(samples)
    for positions, n in zip(samples, result):
        a, b, c = positions[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        for corner in faces.T:
            np.add.at(n, corner, normal)
    return result / np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-20)


def _facing(normal, outward):
    """Cosine between triangles and the full surface at their corners."""
    want = outward.sum(-2)
    size = np.linalg.norm(normal, axis=-1) * np.linalg.norm(want, axis=-1)
    return (normal * want).sum(-1) / np.maximum(size, 1e-20)


def _reduce(samples, faces, target, quadrics, importance, outward):
    points = np.pad(samples, ((0, 0), (0, 0), (0, 1)), constant_values=1)
    count = len(np.unique(faces))
    while count > target:
        edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        edges, uses = np.unique(edges, axis=0, return_counts=True)
        a, b = edges.T
        boundary = np.zeros(samples.shape[1], bool)
        boundary[edges[uses == 1]] = True
        costs = []
        for drop, keep in ((a, b), (b, a)):
            worst = np.zeros(len(edges))
            for q, p in zip(quadrics, points):
                x = p[keep]
                # Both clusters' planes matter, including the survivor's earlier collapses.
                value = np.einsum('ei,eij,ej->e', x, q[drop] + q[keep], x)
                length2 = np.square(x - p[drop]).sum(1)
                worst = np.maximum(worst, value + .08 * importance[drop] * length2)
            worst[(boundary[drop] & (uses != 1)) | (uses > 2)] = np.inf
            costs.append(worst)
        reverse = costs[1] < costs[0]
        cost = np.minimum(*costs)
        drops, keeps = np.where(reverse, b, a), np.where(reverse, a, b)
        # Disjoint one-rings let a round share a single edge table. The link
        # test prevents sewing separate sheets together or pinching a handle.
        neighbors = {}
        for u, v in edges.tolist():
            neighbors.setdefault(u, set()).add(v)
            neighbors.setdefault(v, set()).add(u)
        incident = {}
        for i, face in enumerate(faces.tolist()):
            for v in face:
                incident.setdefault(v, []).append(i)
        busy = set()
        removed, survivors = [], []
        for i in np.argsort(cost, kind='stable'):
            u, v = int(drops[i]), int(keeps[i])
            if not np.isfinite(cost[i]):
                break
            if u in busy or v in busy or len(neighbors[u] & neighbors[v]) != uses[i]:
                continue
            if len(neighbors[u] | neighbors[v]) <= 4:
                continue
            ring = faces[incident[u]]
            ring = ring[~(ring == v).any(1)]
            if len(ring):
                # Compare oriented areas before and after in every training pose.
                p = samples[:, ring]
                a0, b0, c0 = p.transpose(2, 0, 1, 3)
                old = np.cross(b0 - a0, c0 - a0)
                p = np.where((ring == u)[None, :, :, None], samples[:, v, None, None], p)
                a1, b1, c1 = p.transpose(2, 0, 1, 3)
                new = np.cross(b1 - a1, c1 - a1)
                if np.any((old * new).sum(-1) <= .015 * (old * old).sum(-1)):
                    continue
                # Many small turns add up to a dent, so also hold each triangle against the full surface: it may
                # not end up more than 45 degrees off, unless it was already and gets no worse. In a crowd the outline
                # counts for more than the shading, and there the smallest distance decides alone.
                if target >= 4000:
                    now = _facing(new, outward[:, np.where(ring == u, v, ring)])
                    if np.any(now < np.minimum(.7, _facing(old, outward[:, ring]))):
                        continue
            removed.append(u)
            survivors.append(v)
            busy.update(neighbors[u], neighbors[v])
            if count - len(removed) == target:
                break
        if not removed:
            raise ValueError(f'Cannot safely collapse {count} vertices to {target}')
        quadrics[:, survivors] += quadrics[:, removed]
        remap = np.arange(samples.shape[1])
        remap[removed] = survivors
        faces = remap[faces]
        faces = faces[(faces != np.roll(faces, 1, axis=1)).all(1)]
        count = len(np.unique(faces))
    return faces


def build_levels(model_file=None, out_path=None, targets=(37105, 12000, 4000, 1200, 400)):
    """Write nested endpoint indices, local triangles and skinning maps to an npz."""
    from .model import Model

    model_file = model_file or model_path()
    out_path = out_path or levels_path(model_file)
    model = Model(model_file)
    with np.load(model_file) as z:
        samples = _samples(model, z['joint_names'])
        faces = _triangles(z['quads'])
        groups = dict(zip(z['vertex_group_names'], z['vertex_groups']))
        hidden = np.logical_or.reduce([groups[k] for k in
                                       ('teeth', 'gums', 'tongue', 'mouth_sock', 'eye_interiors')])
        outward = _outward(samples, faces)
        importance = np.ones(samples.shape[1])
        for name, weight in [('left_hand', 2), ('right_hand', 2), ('nose_region', 3),
                             ('upper_lip', 8), ('lower_lip', 8), ('eye_sockets', 6),
                             ('left_orbital_region', 3), ('right_orbital_region', 3)]:
            importance[groups[name]] = np.maximum(importance[groups[name]], weight)
        quadrics = None
        stripped = False
        count = samples.shape[1]
        output = {}
        for level, target in enumerate(targets):
            if not 0 < target <= count:
                raise ValueError('Targets must descend from the original vertex count')
            if target < count:
                if not stripped:
                    visible = faces[~hidden[faces].all(1)]
                    if len(np.unique(visible)) >= target:
                        faces, stripped, quadrics = visible, True, None
                if quadrics is None:
                    quadrics = _quadrics(samples, faces, importance)
                faces = _reduce(samples, faces, target, quadrics, importance, outward)
            vertices = np.unique(faces) if target < samples.shape[1] else np.arange(count)
            count = len(vertices)
            joints, fold, width = _rig(z, count)
            for key, value in dict(vertices=vertices, triangles=np.searchsorted(vertices, faces),
                                   joints=joints, fold=fold, width=width).items():
                output[f'l{level}_{key}'] = np.asarray(value, np.int32)
        np.savez_compressed(out_path, **output)
    return out_path


def even_level(long, seen, most: float, edge: float = 1.3) -> int:
    """How often to divide every quad in four until nearly all edges in the picture are at most ``edge`` pixels long, at least once.
    ``long`` is how many pixels long an edge of each quad is, ``seen`` which of them are in the picture, ``most`` the quads to stay under."""
    long, seen = np.asarray(long, float), np.asarray(seen, bool)
    if not seen.any():
        return 1
    level = max(1, int(np.ceil(np.log2(max(np.quantile(long[seen], 0.95), 1e-9) / edge))))
    while level > 1 and len(long) * 4 ** level > most:
        level -= 1
    return level
