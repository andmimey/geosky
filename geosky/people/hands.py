"""Hands and feet up close: nails, creases, the lines of the palm, knuckles, tendons, veins, and toes.

    made = hands.shapes(data, HandParams())          # NumPy only: values on the vertices, and the nails
    nails = hands.add(body, made, skin_material, nail_material)       # after skin.add_skin_attributes
    hands.make_materials(made, skin_params, params, skin_material, nail_material)

``person.build`` does all of this. It is worked out on the unposed body and carried along: values sit on the vertices, and
a nail is rigid with the last bone of its finger, so any person in any pose will do. The relief is made in the shader, from
coordinates that run evenly over each finger with the joints at whole numbers, so it is far finer than the 3 mm mesh.

The foot of the body model has no toes. They are cut into its front by displacement, which needs the adaptive
subdivision that ``Person.view`` sets; without it feet look like socks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from .surface import subdivide, unit, vertex_normals

MM = 0.001
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
#: Where the gaps between the toes are, from the inner edge of the foot (0) to the outer (1).
GAPS = (0.315, 0.505, 0.675, 0.835)
#: Radius of the round side of a toe, in meters.
TOE_ROUND = 7.5 * MM
ACROSS, ALONG = 15, 17                               # points of the net of one nail


@dataclass
class HandParams(ParamSet):
    nail_length: float = P(0.0, -0.002, 0.02, "How far the fingernails reach past the fingertip, in meters. 0 is cut short, 0.004 is long.", "nails")
    polish: list | None = P(None, doc="Color of nail polish as [red, green, blue], each 0 to 1, or null for bare nails.", group="nails")
    creases: float = P(1.0, 0.0, 3.0, "Depth of the folds at the joints, the lines of the palm and the wrinkles over the knuckles.", "surface")
    tendons: float = P(1.0, 0.0, 3.0, "How far the tendons stand out on the back of the hand. 2 is a lean or an old hand.", "surface")
    veins: float = P(1.0, 0.0, 3.0, "How far the veins stand out on the back of the hand.", "surface")
    toes: float = P(1.0, 0.0, 1.0, "Depth of the gaps between the toes. 0 leaves the foot of the body model, which has none.", "surface")


# ---------------------------------------------------------------- one nail
def _height(points, normals, at, x, y, up, half, start, end):
    """The skin around a nail as a smooth height over the plane it touches: least squares over the points that face that way."""
    r = points - at
    X, Y, Z = r @ x, r @ y, r @ up
    near = (normals @ up > 0.2) & (abs(X) < 1.15 * half) & (Y > start - 1.5 * MM) & (Y < end + 0.5 * MM) & (abs(Z) < 12 * MM)
    def terms(a, b):
        a, b = np.asarray(a) / (6 * MM), np.asarray(b) / (6 * MM)
        one = np.ones_like(a)
        return np.stack([one, b, b * b, b ** 3, a, a * b, a * b * b, a * a, a * a * b, a * a * b * b, a ** 3, a ** 3 * b, a ** 4], -1)
    A = terms(X[near], Y[near])
    k = np.linalg.lstsq(np.concatenate([A, 0.05 * np.eye(A.shape[1])]), np.concatenate([Z[near], np.zeros(A.shape[1])]), rcond=None)[0]
    return lambda a, b: terms(a, b) @ k


def _plate(height, half, start, end, thick, toe=None):
    """A nail from its root to its free edge, as a closed shell: vertices (across, along, up), quads, and for each vertex where on the
    nail it is: -1 to 1 across and 0 to 1 along. ``toe`` is how far the skin sinks beside the middle of a toe."""
    s = np.sin(np.linspace(-1, 1, ACROSS) * 1.54) / np.sin(1.54)                           # closer together at the sides
    S, T = np.meshgrid(s, np.linspace(0, 1, ALONG) ** 1.15)
    a = abs(S)
    root = 0.34 * (1 - (1 - np.minimum(a, 1) ** 2.4) ** (1 / 2.4))
    v = root + (1 - 0.30 * a ** 2.3 - root) * T
    x = S * half * (1 - 0.13 * np.clip((v - 0.35) / 0.65, 0, 1) ** 1.5)                     # narrower toward the tip, as the finger is
    y = start + (end - start) * v
    z, bend, h = height(x, y), start + 0.62 * (end - start), 0.2 * MM
    here, before = height(x, np.full_like(y, bend)), height(x, np.full_like(y, bend - h))
    ahead = here + (here - before) / h * (y - bend)
    z = np.where(y > bend, 0.45 * z + 0.55 * ahead - 6 * (y - bend) ** 2, z)                # goes straight on where the fingertip curves away
    if toe is not None:
        z = z + toe(x)
    side = 0.45 if toe is None else 0.85
    z = z + MM * (0.20 - side * a ** 5 - 0.55 * (1 - T) ** 7)                               # sides and root lie under the folds
    top = np.stack([x, y, z], -1).reshape(-1, 3)
    n, I = len(top), np.arange(len(top)).reshape(ALONG, ACROSS)
    f = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4)
    rim = np.concatenate([I[0], I[1:, -1], I[-1, -2::-1], I[-2:0:-1, 0]])
    after = np.roll(rim, -1)
    quads = np.concatenate([f, f[:, ::-1] + n, np.stack([rim, rim + n, after + n, after], 1)])
    where = np.tile(np.stack([S.ravel(), v.ravel()], 1), (2, 1))
    return np.concatenate([top, top - [0, 0, thick]]), quads, where


def toe_gap(X, width):
    """How far the skin sinks at ``X`` (0 to 1 across a foot ``width`` meters wide). The shader does the same."""
    q = np.clip(1 - np.min([abs(np.asarray(X) - k) for k in GAPS], axis=0) * width / TOE_ROUND, 0, 0.985)
    return -TOE_ROUND * (1 - np.sqrt(1 - q * q))


# ---------------------------------------------------------------- everything on one person
def shapes(data: dict, params: HandParams | None = None) -> dict:
    """What the shader and the nails need, from ``person.arrays``.

    ``place``, ``nail`` and ``part`` are three numbers a vertex (see the shader), ``blood`` one, not finite off the hands and feet.
    ``nail_points``, ``nail_quads`` and ``nail_where`` are the plates; ``nail_joints`` lists the joint and the number of vertices of
    each. ``palms`` and ``toenails`` are frames the shader uses, and ``frames`` are posed ones for a camera."""
    params = params or HandParams()
    seg, quads, names = data["segment"], np.asarray(data["quads"]), list(data["joint_names"])
    J = {n: i for i, n in enumerate(names)}
    rest, posed, joints = data["rest"].astype(float), data["verts"].astype(float), np.asarray(data["rest_joints"], float)
    normal = vertex_normals(rest, quads)
    place, nail, part = np.zeros((len(rest), 3)), np.tile([9.0, -9.0, 0.0], (len(rest), 1)), np.zeros((len(rest), 3))
    blood = np.full(len(rest), np.nan)
    points, faces, where, used, palms, toenails, frames = [], [], [], [], [], [], {}

    def carry(joint):
        """The rotation and shift that take the unposed vertices of a joint to where they are."""
        on = seg == J[joint]
        a, b = rest[on], posed[on]
        u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        R = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        return R, b.mean(0) - R @ a.mean(0)

    def dense(on):
        """Points and normals of the smooth surface around some vertices."""
        few, inverse = np.unique(quads[on[quads].any(1)], return_inverse=True)
        p, q, _ = subdivide(rest[few], inverse.reshape(-1, 4), 2)
        return p, vertex_normals(p, q)

    def put(plate, at, x, y, up, joint, size):
        p, q, w = plate
        R, t = carry(joint)
        p = at + p @ np.stack([x, y, up])
        faces.append((q if np.linalg.det(np.stack([x, y, up])) > 0 else q[:, ::-1]) + sum(map(len, points)))
        points.append(p @ R.T + t)
        where.append(np.concatenate([w, np.full((len(w), 1), size)], 1))
        used.append((joint, len(p)))

    from .hand_pose import frame
    for side in ("left", "right"):
        at = lambda name: joints[J[f"{side}_hand{name}"]]
        # -------------------------------------------------------- the hand
        along, palm, thumb = frame(joints, J, side)
        hand = np.isin(seg, [i for n, i in J.items() if n.startswith(side + "_hand")])
        wrist, back = at(""), -palm
        knuckles = np.array([at(f"_{f}_1") - wrist for f in FINGERS[:0:-1]])                    # little finger to index
        kx, ky = knuckles @ thumb, knuckles @ along
        r = rest[hand] - wrist
        up_hand = np.clip(r @ along / np.interp(r @ thumb, kx, ky), -0.5, 1.3)
        middle, half = (kx[0] + kx[3]) / 2, (kx[3] - kx[0]) / 1.5
        place[hand, 0], place[hand, 1] = np.clip(up_hand, None, 1.0), normal[hand] @ back
        part[hand, 0] = (r @ thumb / (0.55 + 0.45 * np.clip(up_hand, 0, 1)) - middle) / half    # the knuckles lie at -0.75, -0.25, 0.25, 0.75
        part[hand, 1] = 1.0
        palms.append((wrist + thumb * middle, thumb / half, along / ky.mean()))
        for f in FINGERS:
            p = [at(f"_{f}_{k}") for k in (1, 2, 3, 4)]
            for k in (1, 2, 3):
                if f == "thumb" and k == 1:
                    continue                                                                     # the ball of the thumb belongs to the palm
                on = np.flatnonzero(seg == J[f"{side}_hand_{f}_{k}"])
                bone = p[k] - p[k - 1]
                h = k + (rest[on] - p[k - 1]) @ bone / (bone @ bone)
                place[on, 0] = np.maximum(h, 2.12 if f == "thumb" else place[on, 0] if k == 1 else 0)
                part[on, 2] = -1 if f == "thumb" else 1
                d = unit(bone)
                aside = unit(thumb - d * (thumb @ d)) if f != "thumb" else unit(np.cross(d, palm - 0.6 * thumb))
                w = (rest[on] - p[k - 1]) @ aside
                place[on, 2] = (w - np.median(w)) / (np.ptp(w) / 2)
                if f == "thumb":                                                                 # its back looks to the side
                    out = unit(np.cross(aside, d))
                    place[on, 1] = normal[on] @ out * np.sign(out @ (back + 0.6 * thumb))
            # the nail
            joint = f"{side}_hand_{f}_3"
            on = seg == J[joint]
            surface, facing = dense(on)
            d, long = unit(p[3] - p[2]), np.linalg.norm(p[3] - p[2])
            up = back + 0.75 * thumb if f == "thumb" else back
            up = unit(up - d * (up @ d))
            x, r = np.cross(d, up), surface - p[2]
            end, length = (r @ d).max(), 0.51 * long
            zone = (r @ d > end - length) & (r @ d < end - 0.2 * length)
            w = r[zone] @ x
            wide, mid = np.ptp(w) / 2, (w.max() + w.min()) / 2
            near = (facing @ up > 0.55) & (abs(r @ d - end + 0.55 * length) < 3 * MM) & (abs(r @ x - mid) < 0.5 * wide)
            tilt = 0.6 * unit(facing[near].mean(0)) + 0.4 * up
            up = unit(tilt - x * (tilt @ x))
            y = unit(d - up * (d @ up))
            c = surface[near].mean(0)
            c = c + x * (mid - (c - p[2]) @ x)
            stop = ((surface - c) @ y).max() - 1.0 * MM
            start, stop, wide = stop - length, stop + params.nail_length, 0.80 * wide
            fit = _height(surface, facing, c, x, y, up, wide, start, min(stop, start + length))
            put(_plate(fit, wide, start, stop, 0.34 * MM), c, x, y, up, joint, 1.3 if f == "thumb" else 1.0)
            on = np.isin(seg, [J[f"{side}_hand_{f}_{k}"] for k in (2, 3)])
            nail[on] = np.stack([(rest[on] - c) @ x / wide, ((rest[on] - c) @ y - start) / length, np.clip((normal[on] @ up + 0.25) / 0.35, 0, 1)], 1)
        h, u = place[hand, 0], place[hand, 1]
        over = sum(a * np.exp(-((h - k) / w) ** 2) for a, k, w in ((0.26, 1.0, 0.22), (0.30, 2.0, 0.20), (0.18, 2.95, 0.20)))
        blood[hand] = 0.12 + over * np.clip(u, 0, 1) + 0.45 * np.clip((h - 3.2) / 0.6, 0, 1) + 0.50 * np.clip((0.12 - u) / 0.6, 0, 1)
        R, _ = carry(side + "_hand")
        frames[side + "_hand"] = (posed[hand].mean(0), R @ along, R @ palm, R @ thumb)
        # -------------------------------------------------------- the foot
        joint = side + "_toe_base"
        foot = np.isin(seg, [J[side + "_foot"], J[joint]])
        low = rest[foot][rest[foot][:, 2] < rest[foot][:, 2].min() + 25 * MM][:, :2]
        ahead = np.linalg.eigh((low - low.mean(0)).T @ (low - low.mean(0)))[1][:, 1]
        ahead = np.array([*(ahead * -np.sign(ahead[1])), 0.0])
        out = np.array([ahead[1], -ahead[0], 0.0])                                               # from the big toe to the little one
        out *= np.sign(out[0]) * (1 if side == "left" else -1)
        a, o = rest @ ahead, rest @ out
        toes = foot & (a > a[foot].max() - 45 * MM)
        inner, width = o[toes].min(), np.ptp(o[toes])
        X = (o - inner) / width
        cut = np.linspace(0.04, 0.96, 12)
        curve = np.polyfit(cut, [a[toes & (abs(X - k) < 0.09)].max() for k in cut], 4)
        tip = lambda X: np.polyval(curve, np.clip(X, 0.03, 0.97))
        place[foot] = np.stack([X, tip(X) - a, normal[:, 2]], 1)[foot]
        part[foot] = [width, -1.0, 0.0]
        surface, facing = dense(foot & (a > a[foot].max() - 60 * MM))
        edges = np.array([0.0, *GAPS, 1.0])
        for i in range(5):
            big, toe = i == 0, (edges[i + 1] - edges[i]) * width
            mid = (edges[i] + edges[i + 1]) / 2 + {0: 0.012, 4: -0.02}.get(i, 0.0)
            length, wide = 0.46 * toe, (0.275 if big else 0.25) * toe
            dx = surface @ out - inner - mid * width
            dy = tip((surface @ out - inner) / width) - surface @ ahead - 2.5 * MM - 0.5 * length
            near = (facing[:, 2] > 0.3) & (abs(dx) < 0.7 * wide) & (abs(dy) < 0.4 * length)
            up = unit(facing[near].mean(0))
            up = unit(up - 0.35 * (up @ out) * out + [0, 0, 0.15])                               # a nail leans with its toe, but less than the foot slopes
            x = unit(out - up * (out @ up))
            y = np.cross(up, x)
            y *= np.sign(y @ ahead)
            c = surface[near].mean(0)
            fit = _height(surface, facing, c, x, y, up, wide, -0.5 * length, 0.5 * length)
            gap = lambda x, mid=mid: params.toes * toe_gap(mid + x / width, width)
            put(_plate(fit, wide, -0.5 * length, 0.5 * length, (0.55 if big else 0.41) * MM, gap), c, x, y, up, joint, 1.25 if big else 0.8)
            toenails.append((c, x / wide, y / length, up))                                       # exact in the shader: one quad may touch two toes
        blood[foot] = 0.10 + 0.45 * np.clip((0.03 - place[foot, 1]) / 0.02, 0, 1) + 0.45 * np.clip((-normal[foot, 2] - 0.3) / 0.4, 0, 1)
        R, _ = carry(joint)
        frames[side + "_foot"] = (posed[toes].mean(0), R @ ahead, R @ [0, 0, -1.0], -(R @ out))
    return {"place": place, "nail": nail, "part": part, "blood": blood, "palms": palms, "toenails": toenails, "frames": frames,
            "nail_points": np.concatenate(points), "nail_quads": np.concatenate(faces), "nail_where": np.concatenate(where), "nail_joints": used}


# ---------------------------------------------------------------- Blender
def add(body, made: dict, body_material, nail_material):
    """Put the values on the body, give its hands and feet ``body_material``, and lay the nails on. Returns the nails, a child of ``body``."""
    import bpy

    from .face import _link, _put
    me = body.data
    for name in ("place", "nail", "part"):
        _put(me, "hand_" + name, made[name])
    on = np.isfinite(made["blood"])
    for name, column, values in (("sk_a", 0, made["blood"][on]), ("sk_w", 1, 0.0)):              # of the skin: blood, and wrinkles drawn anew here
        at = me.attributes[name].data
        x = np.empty(3 * len(on), np.float32)
        at.foreach_get("vector", x)
        x.reshape(-1, 3)[on, column] = values
        at.foreach_set("vector", x)
    slot = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", slot)
    corner = np.empty(4 * len(slot), np.int32)
    me.loops.foreach_get("vertex_index", corner)
    slot[on[corner.reshape(-1, 4)].all(1) & (slot == 0)] = len(me.materials)
    me.materials.append(body_material)
    me.polygons.foreach_set("material_index", slot)

    nails, quads = bpy.data.meshes.new("nails"), np.asarray(made["nail_quads"], np.int32)
    nails.vertices.add(len(made["nail_points"]))
    nails.vertices.foreach_set("co", np.asarray(made["nail_points"], np.float32).ravel())
    nails.loops.add(quads.size)
    nails.loops.foreach_set("vertex_index", quads.ravel())
    nails.polygons.add(len(quads))
    nails.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    nails.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    nails.update(calc_edges=True)
    _put(nails, "nail", made["nail_where"])
    nails.materials.append(nail_material)
    ob = _link(body, "nails", nails, "geosky_nails")
    smooth = ob.modifiers.new("smooth", "SUBSURF")
    smooth.levels = smooth.render_levels = 2
    return ob


def make_materials(made: dict, skin_params, params: HandParams | None, body_material, nail_material, cache=None) -> None:
    """Fill the two materials: the skin of ``skin.make_skin`` with everything a hand or a foot has besides, and the nails."""
    from . import skin
    params, mat = params or HandParams(), body_material
    skin.make_skin(skin_params, cache, mat)
    g = skin.G.__new__(skin.G)                                                                   # G() would empty the material
    g.t, g.n = mat.node_tree, mat.node_tree.nodes
    m, folds = float(skin_params.melanin), params.creases
    node = lambda kind: next(n for n in g.n if n.bl_idname == kind)
    relief, bsdf = node("ShaderNodeDisplacement"), node("ShaderNodeBsdfPrincipled")
    size = lambda x: g.math("ABSOLUTE", x)
    most = lambda *xs: xs[0] if len(xs) == 1 else g.math("MAXIMUM", xs[0], most(*xs[1:]))
    R = g.attr("rest", "Vector")
    # place: on a hand along (wrist 0, knuckles 1, joints 2 and 3, tip 4), 1 on the back to -1 in the palm, -1 to 1 across a finger;
    # on a foot across it, meters behind the tips, and how far up the skin faces. part: across the back, hand 1 or foot -1, finger 1 or thumb -1.
    # Between the ball of the thumb and its first joint the count of joints jumps within one quad: ``own`` and ``no_thumb`` keep folds off it
    t, u, across = g.xyz(g.attr("hand_place", "Vector"))
    nx, ny, by_nail = g.xyz(g.attr("hand_nail", "Vector"))
    px, side, digit = g.xyz(g.attr("hand_part", "Vector"))
    no_thumb = g.ramp(digit, -0.25, 0.0)
    finger, digit = g.math("MAXIMUM", digit, 0.0), g.math("ABSOLUTE", digit)
    hand, foot = g.ramp(side, 0.2, 0.9), g.ramp(side, -0.9, -0.2, 1.0, 0.0)
    back, front = g.mul(g.ramp(u, 0.0, 0.55), hand), g.mul(g.ramp(u, -0.55, 0.15, 1.0, 0.0), hand)
    fine, slow = g.sub(g.noise(R, 160.0, 2.0), 0.5), g.sub(g.noise(R, 38.0, 0.0), 0.5)
    vary = g.ramp(g.noise(R, 62.0, 1.0), 0.30, 0.70, 0.55, 1.25)                                 # no line is equally wide and deep all along
    bell = lambda x, at, half: g.ramp(size(g.sub(x, at)), 0.0, half, 1.0, 0.0)
    line = lambda x, half: g.ramp(size(x), 0.0, half, 1.0, 0.0)

    # ---- the palm side of the fingers: soft folds; one unit of t is a bone, some 25 mm
    own = g.ramp(digit, 0.98, 1.0)
    bent = g.add(t, g.mul(slow, 0.06), g.mul(across, across, -0.03))
    fold = most(*[g.mul(line(g.sub(bent, at), half), deep, on) for at, half, deep, on in (
        (1.50, 0.075, 0.80, finger), (1.575, 0.050, 0.35, finger), (1.965, 0.070, 0.80, own), (2.050, 0.055, 0.50, own), (2.960, 0.070, 0.85, 1.0))])
    fold = g.mul(fold, vary, front)
    pads = g.add(g.mul(bell(t, 1.76, 0.20), finger), bell(t, 2.52, 0.40), g.mul(bell(t, 3.42, 0.45), 1.3))

    # ---- the lines of the palm, in its own flat frame: x from the little finger (-0.75) to the index (0.75), y from the wrist (0) to the knuckles (1)
    left = g.math("GREATER_THAN", g.xyz(R)[0], 0.0)
    def flat(i):
        both = [g.vec("DOT_PRODUCT", g.vec("SUBTRACT", R, tuple(map(float, f[0]))), tuple(map(float, f[i]))) for f in made["palms"]]
        return g.add(g.mul(both[0], left), g.mul(both[1], g.sub(1.0, left)))
    x, y = flat(1), flat(2)
    x_, y_ = g.add(x, g.mul(slow, 0.20)), g.add(y, g.mul(slow, 0.09))
    palm = g.mul(front, g.ramp(t, 0.985, 1.05, 1.0, 0.0), g.sub(1.0, finger))
    def cubic(v, a, b, c, d):
        return g.add(a, g.mul(v, g.add(b, g.mul(v, g.add(c, g.mul(v, d))))))
    ends = lambda v, a, b, c, d: g.mul(g.ramp(v, a, b), g.ramp(v, c, d, 1.0, 0.0))
    heart = g.mul(line(g.sub(y_, cubic(x_, 0.900, 0.135, 0.100, 0.035)), 0.030), ends(x_, -1.25, -0.75, 0.15, 0.60))
    head = g.mul(line(g.sub(y_, cubic(x_, 0.640, 0.130, -0.035, 0.010)), 0.028), ends(x_, -0.75, 0.00, 0.80, 1.25))
    life = g.mul(line(g.sub(x_, cubic(y_, 0.100, 0.060, 0.550, 0.700)), 0.052), ends(y_, 0.02, 0.32, 0.70, 0.86))
    lines = g.mul(most(heart, g.mul(head, 0.85), life), vary, palm)
    def faint(scale_x, scale_y, seed):                                                           # short secondary lines, here and there
        n = g.noise(g.combine(g.add(g.mul(x, scale_x), g.mul(slow, 0.8)), g.mul(y, scale_y), seed), 1.0, 1.0)
        return g.mul(line(g.sub(n, 0.5), 0.030), g.ramp(g.noise(g.vec("ADD", R, (seed, 0.0, 0.0)), 55.0, 1.0), 0.45, 0.68))
    second = g.mul(most(faint(5.5, 1.6, 3.3), faint(1.7, 7.0, 8.1), g.mul(faint(12.0, 9.0, 5.9), 0.6)), palm)
    inner = most(fold, lines)
    h = g.add(g.mul(inner, -0.42 * MM * folds), g.mul(second, -0.10 * MM * folds), g.mul(pads, front, 0.50 * MM * folds))

    # ---- the back of the hand: loose skin over the joints lies in arcs, knuckles stand out a little, tendons and veins hardly
    def arcs(at, reach, pitch, seed):
        s = g.sub(t, at)
        curved = g.add(s, g.mul(g.math("SIGN", s), g.mul(across, across, -0.10)), g.mul(fine, 0.035))
        n = g.noise(g.combine(g.mul(curved, 1.0 / pitch), g.mul(across, 0.45), seed), 1.0, 1.0)
        return g.mul(line(g.sub(n, 0.5), 0.085), g.ramp(g.math("SQRT", g.add(g.mul(s, s, 1 / reach ** 2), g.mul(across, across, 0.75))), 0.45, 1.05, 1.0, 0.0))
    wrinkles = g.mul(g.add(g.mul(arcs(2.0, 0.30, 0.040, 3.1), finger), g.mul(arcs(2.96, 0.18, 0.036, 7.7), 0.7, digit)), back)
    knuckle, second_joint = g.mul(bell(t, 1.0, 0.17), back, no_thumb), g.mul(bell(t, 2.0, 0.28), back, finger)
    net = g.mul(line(g.sub(g.noise(R, 420.0, 1.5), 0.5), 0.07), g.add(knuckle, g.mul(second_joint, 0.5)))
    each = (-0.75, -0.25, 0.25, 0.75)
    bones = g.add(g.mul(knuckle, g.add(*[bell(px, at, 0.24) for at in each]), 0.9 * MM), g.mul(second_joint, 0.45 * MM))
    h = g.add(h, g.mul(wrinkles, -0.25 * MM * folds), g.mul(net, -0.07 * MM * folds), bones)
    behind = g.mul(back, g.sub(1.0, finger), no_thumb)
    cords = g.add(*[g.ramp(size(g.add(px, -at, g.mul(slow, 0.06))), 0.02, 0.17, 1.0, 0.0) for at in each])
    h = g.add(h, g.mul(cords, behind, g.mul(g.ramp(t, 0.18, 0.40), g.ramp(t, 0.82, 0.98, 1.0, 0.0)), 0.55 * MM * params.tendons))
    n = g.noise(g.combine(g.add(g.mul(px, 1.9), g.mul(slow, 1.0)), g.mul(t, 1.5), g.mul(left, 4.3)), 1.0, 0.0)            # they run along the hand
    vein = g.mul(line(g.sub(n, 0.5), 0.050), behind, g.mul(g.ramp(t, -0.4, 0.1), g.ramp(t, 0.80, 0.97, 1.0, 0.0)), g.ramp(g.noise(R, 24.0, 1.0), 0.40, 0.58))
    h = g.add(h, g.mul(vein, 0.24 * MM * params.veins))

    # ---- the front of the foot is cut into toes
    X, Y = t, u
    gap = None
    for k in GAPS:
        d = size(g.sub(g.add(X, g.mul(slow, 0.008)), k))
        gap = d if gap is None else g.math("MINIMUM", gap, d)
    q = g.math("MINIMUM", g.math("MAXIMUM", g.sub(1.0, g.mul(gap, px, 1.0 / TOE_ROUND)), 0.0), 0.985)
    root = g.add(0.031, g.mul(X, -0.011))
    sink = g.mul(g.sub(1.0, g.math("SQRT", g.sub(1.0, g.mul(q, q)))), g.ramp(Y, g.add(root, -0.008), g.add(root, 0.003), 1.0, 0.0), foot)
    n = g.noise(g.combine(g.mul(X, 5.0), g.mul(g.add(Y, g.mul(fine, 0.002)), 520.0), 1.7), 1.0, 1.0)
    over = g.mul(line(g.sub(n, 0.5), 0.08), bell(Y, g.add(root, -0.011), 0.006), g.ramp(across, 0.3, 0.7), foot)
    h = g.add(h, g.mul(sink, -TOE_ROUND * params.toes), g.mul(over, -0.25 * MM * folds))

    # ---- around the nails the skin stands up, and under the plate it gives way
    def around(nx, ny, on):
        a = g.math("DIVIDE", size(nx), g.ramp(ny, 0.35, 1.0, 1.0, 0.87))
        b = g.math("MAXIMUM", g.mul(g.sub(0.34, ny), 1 / 0.34), 0.0)
        e = g.math("POWER", g.add(g.math("POWER", a, 2.4), g.math("POWER", b, 2.4)), 1 / 2.4)      # 1 on the outline of the nail
        return (g.mul(g.ramp(e, 0.86, 0.98, 1.0, 0.0), on, g.ramp(ny, 0.90, 1.12, 1.0, 0.0)),
                g.mul(g.ramp(e, 0.93, 1.03), g.ramp(e, 1.06, 1.42, 1.0, 0.0), on, g.ramp(ny, 0.50, 0.92, 1.0, 0.0)))
    under, lip = around(nx, ny, by_nail)
    for c, x, y, up in made["toenails"]:
        d = g.vec("SUBTRACT", R, tuple(map(float, c)))
        dot = lambda v: g.vec("DOT_PRODUCT", d, tuple(map(float, v)))
        near = g.mul(foot, g.ramp(size(dot(up)), 0.006, 0.009, 1.0, 0.0), g.ramp(across, 0.1, 0.4))
        a, b = around(dot(x), g.add(dot(y), 0.5), near)
        under, lip = most(under, a), most(lip, g.mul(b, 0.55))
    h = g.add(h, g.mul(under, -0.75 * MM), g.mul(lip, 0.42 * MM))
    before = relief.inputs["Height"].links[0].from_socket
    g._set(relief.inputs["Height"], g.add(g.mul(before, g.sub(1.0, under)), h))

    # ---- color: folds are a little redder, a vein a little blue; on dark skin folds of the palm and knuckles hold pigment
    more = g.add(g.mul(inner, 0.20 * folds), g.mul(wrinkles, 0.08 * folds), g.mul(lip, 0.22), g.mul(second, 0.05), g.mul(sink, 0.5))
    absorb = g.vec("SCALE", tuple(skin.A_OXY + 0.05), scale=g.mul(more, 1.0 - 0.35 * m))
    absorb = g.vec("ADD", absorb, g.vec("SCALE", tuple(skin.A_VEIN), scale=g.mul(vein, 0.30 * params.veins * (1 - 0.6 * m))))
    if m > 0.3:
        pigment = g.add(g.mul(inner, 0.55), g.mul(g.add(knuckle, second_joint), 0.35))
        absorb = g.vec("ADD", absorb, g.vec("SCALE", (0.30, 0.42, 0.55), scale=g.mul(pigment, m - 0.3)))
    a, c = g.xyz(absorb), g.xyz(bsdf.inputs["Base Color"].links[0].from_socket)
    g._set(bsdf.inputs["Base Color"], g.combine(*[g.mul(c[i], g.math("EXPONENT", g.mul(a[i], -1.0))) for i in range(3)]))
    _nail_material(nail_material, m, params.polish)


def _nail_material(mat, m, polish):
    """Pink where the nail lies on its bed, pale at the root and past the fingertip; ``m`` is the melanin of the skin."""
    from . import skin
    g = skin.G(mat)
    s, v, size = g.xyz(g.attr("nail", "Vector"))
    bed, pale = skin.albedo(0.05 + 0.42 * m, 1.35), skin.albedo(0.02 + 0.30 * m, 0.7)
    edge = np.array([0.56, 0.45, 0.33]) * (1 - 0.18 * m)
    uneven = g.sub(g.noise(g.combine(g.mul(s, 3.0), g.mul(v, 2.0), g.mul(size, 9.0)), 1.6, 2.0), 0.5)
    moon = g.ramp(g.math("SQRT", g.add(g.mul(s, s, 1 / 0.55 ** 2), g.mul(v, v, 1 / 0.24 ** 2))), 0.80, 1.05, 1.0, 0.0)
    reach = g.add(v, g.mul(s, s, 0.24))
    free = g.ramp(g.add(reach, g.mul(uneven, 0.03)), 0.915, 0.945)
    band = g.mul(g.ramp(reach, 0.84, 0.91), g.sub(1.0, free))
    col = g.mix(g.mul(moon, g.ramp(size, 0.75, 1.3, 0.12, 0.60)), tuple(bed * 1.02), tuple(pale))
    col = g.mix(g.mul(band, 0.45), col, tuple(bed * np.array([0.92, 0.80, 0.80])))
    col = g.mix(g.mul(free, g.ramp(size, 0.80, 1.0, 0.35, 0.50)), col, tuple(edge))
    col = g.mix(g.ramp(uneven, -0.2, 0.25, 0.0, 0.18), col, tuple(pale))
    if polish is not None:
        col = g.mix(1.0, col, tuple(map(float, polish[:3])))
    ridges = g.sub(g.noise(g.combine(g.mul(s, 13.0), g.mul(v, 0.5), g.mul(size, 5.0)), 1.0, 2.0), 0.5)
    bump = g.node("ShaderNodeBump", ins={"Height": g.mul(ridges, 28e-6), "Strength": 1.0, "Distance": 1.0}).outputs[0]
    b = g.node("ShaderNodeBsdfPrincipled", subsurface_method="RANDOM_WALK", ins={
        "Base Color": col, "Roughness": g.add(0.36 if polish is None else 0.16, g.mul(uneven, 0.10)), "IOR": 1.50,
        "Subsurface Weight": 0.8 if polish is None else 0.0, "Subsurface Radius": (1.0, 0.45, 0.3), "Subsurface Scale": 0.0010,
        "Coat Weight": 0.12 if polish is None else 0.6, "Coat Roughness": 0.18 if polish is None else 0.06, "Normal": bump})
    g.out(b.outputs[0])
