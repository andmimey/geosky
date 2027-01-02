"""Computed human skin for Cycles: pore-and-furrow relief, pigment and blood, oil by region.

    from geosky.people import skin
    skin.add_skin_attributes(body, data)             # once per mesh; ``person.arrays`` makes ``data``
    material = skin.make_skin(skin.SkinParams(melanin=0.2))
    skin.set_view(camera, resolution, material)      # for every picture: relief finer than a pixel turns into roughness

``person.build`` does all of this. The patch of relief and the unrolled skin are worked out once and kept in
``~/.cache/geosky`` (some 20 s; the unrolled skin of our own body is kept beside this module).

Relief is true displacement in meters. It comes from one computed patch (``skin_tile.py``) laid over the skin unrolled at
true scale (``skin_flat.py``), so pores have one density everywhere and nothing swims when the body moves. Pores are points;
furrows are the edges of the graph between them, sorted into four directions. The shader weights the directions by a flow over
the body: furrows follow it where skin is stretched one way (forehead, lids, neck) and leave open triangles where it is not.
Wrinkles by region, soft lumps and moles are added in the space of the unposed body.

Color: every step of 0.1 in ``melanin`` is 4.5 units of lightness L*, with the hue that skin of that lightness has on average
(see TONES). Blood and veins absorb on top of that: albedo = tone * exp(-((blood - 1) * A_OXY + deoxy * A_DEOXY + vein * A_VEIN)).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import bpy
import numpy as np

from ..paramset import P, ParamSet
from ..scene import use_nodes
from . import creases, sculpt, skin_flat, skin_tile

MM = 0.001
UM = 1e-6
TILE = skin_tile.TILE                          # width of the relief patch

# ---- color model. L*, a*, b* (D65) of facial skin. Lightness, and the shape of a* and b* over it, follow the Colorimetric Skin Tone
# scale, a regression over 2,517 colorimeter readings of faces: Cook, Howard, Rabbitt, Shuggi, Sirotin, Tipton, Vemury,
# arXiv:2410.21005, figure 4C. Down to L* 58 a* and b* follow spectrophotometer means of 187 Caucasian subjects instead (specular
# part included, D65: foreheads and cheeks L* 59.4, a* 11.7, b* 14.9, spread 5, 3 and 2.5; the paler inner arm 63.0, 5.6, 14.0:
# Xiao et al. 2017, Skin Res Technol 23(1):21, table 2): light skin has less red than darker skin, but hardly less yellow.
TONES = np.array([[72.0, 6.5, 12.6], [64.4, 10.8, 14.0], [58.9, 12.7, 15.2], [53.3, 14.3, 17.0], [47.8, 15.2, 18.0], [42.2, 15.5, 18.2],
                  [36.7, 14.5, 17.0], [31.1, 12.4, 15.0], [25.6, 9.5, 12.0], [20.0, 5.6, 7.3], [12.0, 3.0, 3.5]])
L_PALE, L_DARK = 69.0, 24.0                    # lightness at melanin 0 and 1
MEL_MAX = 1.25                                 # moles and shadows on dark skin go beyond 1
A_OXY = np.array([0.045, 0.30, 0.235])         # oxygenated blood: takes green most, then blue, hardly any red
A_DEOXY = np.array([0.26, 0.27, 0.15])         # venous blood under thin skin: darker, toward blue-violet
A_VEIN = np.array([0.34, 0.10, 0.03])          # a vein seen through skin: red is lost, so it reads blue-green
A_HAIR = np.array([1.12, 0.93, 0.82])          # cut hair in the skin: near neutral, a little cold
ROOTS = 0.9                                    # how dark the skin gets where black hair is clipped close


def lab_to_linear(lab):
    """CIELAB (D65) to linear Rec. 709."""
    lab = np.asarray(lab, float)
    fy = (lab[..., 0] + 16) / 116; f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * np.array([0.95047, 1.0, 1.08883])
    M = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])
    return np.clip(xyz @ M.T, 0.001, 1.0)


def linear_to_lab(rgb):
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    t = np.asarray(rgb, float) @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(t > (6 / 29) ** 3, np.cbrt(np.maximum(t, 0)), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def tone_lab(melanin):
    """L*, a*, b* of skin with this much melanin and ordinary blood."""
    L = L_PALE + (L_DARK - L_PALE) * np.asarray(melanin, float)
    t = TONES[::-1]
    return np.stack([L, np.interp(L, t[:, 0], t[:, 1]), np.interp(L, t[:, 0], t[:, 2])], -1)


def _pale(melanin):
    return np.clip((0.55 - np.asarray(melanin, float)) / 0.35, 0.0, 1.0)


def picture_lab(melanin):
    """The tone as it is painted: light skin gets somewhat more color than measured, within the spread between people. Under a blue sky
    and through AgX a matte ball of the color of light skin loses a quarter of its a* and b*, while a dark one gains some; that made
    light skin look like chalk. Above melanin 0.55 this is ``tone_lab``."""
    t = tone_lab(melanin)
    t[..., 1] *= 1 + 0.18 * _pale(melanin)
    t[..., 2] *= 1 + 0.16 * _pale(melanin)
    return t


def base_lab(melanin):
    """``picture_lab`` as a base color for Cycles: Random Walk (Skin) sends back less than its base color, so it starts a little
    lighter. Light skin hardly does, since its shine adds as much again. Measured on the forehead in even white light at four tones."""
    t = picture_lab(melanin)
    t[..., 0] += 0.6 + 0.085 * t[..., 0] - 4.2 * _pale(melanin)
    return t


def ita(lab):
    """Individual typology angle in degrees: above 55 very light, 41 light, 28 intermediate, 10 tan, -30 brown, below dark."""
    lab = np.asarray(lab, float)
    return np.degrees(np.arctan2(lab[..., 0] - 50, lab[..., 2]))


def albedo(melanin, blood=1.0, deoxy=0.0, vein=0.0):
    """The same mix the shader does, for checks and for other modules (returns linear RGB)."""
    return lab_to_linear(tone_lab(melanin)) * np.exp(-((blood - 1) * A_OXY + deoxy * A_DEOXY + vein * A_VEIN))


@dataclass
class SkinParams(ParamSet):
    melanin: float = P(0.2, 0.0, 1.0, "How dark the skin is, even to the eye from 0 (very pale) to 1 (very dark). 0.2 pale, 0.4 olive, 0.55 brown, 0.8 dark brown.", "color")
    blood: float = P(0.75, 0.0, 2.0, "Blood in the skin in general. Lower is less pink: 0.55 is sallow, 1 is flushed. Bare lips follow it.", "color")
    lips: float = P(1.0, 0.2, 1.5, "How red the lips are against the skin. 1 is a full, clear red; most bare lips are nearer 0.6.", "color")
    zones: float = P(0.75, 0.0, 2.0, "Strength of the color that differs by region: red cheeks, nose and ears, shade under the eyes. 0 is a mask; above 1 looks made up.", "color")
    freckles: float = P(0.5, 0.0, 1.0, "How many freckles. They hardly show on dark skin.", "color")
    moles: float = P(1.0, 0.0, 3.0, "How many moles. Another ``seed`` puts them elsewhere.", "color")
    veins: float = P(1.0, 0.0, 3.0, "How far the veins show through.", "color")
    beard: float = P(0.0, 0.0, 1.0, "Shadow of a shaved beard. 0.5 is the end of the day.", "color")
    relief: float = P(1.0, 0.0, 3.0, "Depth of pores and furrows. 1 is measured skin; 2 and more looks like leather.", "surface")
    age: float = P(0.25, 0.0, 1.0, "How deep the skin is lined, at rest and when the face moves: about the age in centuries, 0.25 at 25 and 0.6 at 60.", "surface")
    rough: float = P(0.0, -0.3, 0.4, "Added roughness. Below 0 the skin shines, above it is powdered.", "surface")
    scatter: float = P(0.0036, 0.0, 0.02, "How far light travels inside the skin, in meters. More looks like wax.", "surface")
    seed: int = P(0, 0, None, "Moves freckles, moles and blotches.")
    aging: float = P(1., 0., 1.5, "How quickly the soft parts of the face age after 25. Try 0.7 for younger or 1.3 for older. The seed varies the pace after 30. Zero keeps the earlier portrait style.", "surface")
    sharpness: float | None = P(None, 0., 1., "How sharply the walls of a fold meet. 0 soft, 1 sharp. Omit for age, leanness and seed to decide.", "surface")
    creases: float = P(0., 0., 2., "Depth of face and neck folds on a full person. Age supplies it when omitted. Zero keeps the original skin.", "surface")
    dry_lips: float = P(0., 0., 1., "Dry lips with fine upright lines and a soft, uneven edge.", "surface")


def cache_dir(cache=None):
    return cache or os.environ.get("GEOSKY_CACHE") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "geosky")


# ------------------------------------------------------------------ node helpers
class G:
    def __init__(self, mat, folds=False):
        self.folds = folds
        use_nodes(mat)
        self.t = mat.node_tree
        self.n = self.t.nodes
        self.n.clear()

    def _set(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        elif v is not None:
            if isinstance(v, (tuple, list, np.ndarray)) and len(v) == 3 and len(sock.default_value) == 4:
                v = (*v, 1.0)
            sock.default_value = v

    def node(self, kind, ins=None, **props):
        nd = self.n.new(kind)
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in (ins or {}).items():
            self._set(nd.inputs[k], v)
        return nd

    def attr(self, name, out="Fac"):
        return self.node("ShaderNodeAttribute", attribute_name=name).outputs[out]

    def math(self, op, a, b=None, c=None, clamp=False):
        nd = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            self._set(nd.inputs[i], v)
        return nd.outputs[0]

    def add(self, *xs):
        r = xs[0]
        for x in xs[1:]:
            r = self.math("ADD", r, x)
        return r

    def mul(self, *xs):
        r = xs[0]
        for x in xs[1:]:
            r = self.math("MULTIPLY", r, x)
        return r

    def sub(self, a, b):
        return self.math("SUBTRACT", a, b)

    def ramp(self, v, lo, hi, to_lo=0.0, to_hi=1.0, smooth=True):
        nd = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
        for k, x in (("Value", v), ("From Min", lo), ("From Max", hi), ("To Min", to_lo), ("To Max", to_hi)):
            self._set(nd.inputs[k], x)
        return nd.outputs["Result"]

    def vec(self, op, a, b=None, scale=None, out=0):
        nd = self.node("ShaderNodeVectorMath", operation=op)
        self._set(nd.inputs[0], a)
        self._set(nd.inputs[1], b)
        if scale is not None:
            self._set(nd.inputs["Scale"], scale)
        return nd.outputs["Value" if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else out]

    def xyz(self, v):
        return self.node("ShaderNodeSeparateXYZ", ins={0: v}).outputs

    def combine(self, x, y, z):
        return self.node("ShaderNodeCombineXYZ", ins={0: x, 1: y, 2: z}).outputs[0]

    def mix(self, fac, a, b):
        nd = self.node("ShaderNodeMix", data_type="RGBA")
        for sock, v in ((nd.inputs["Factor"], fac), (nd.inputs["A"], a), (nd.inputs["B"], b)):
            self._set(sock, v)
        return nd.outputs["Result"]

    def noise(self, vec, scale, detail=2.0, out="Fac", rough=0.5):
        return self.node("ShaderNodeTexNoise", ins={"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough}).outputs[out]

    def out(self, surface, displacement=None):
        o = self.node("ShaderNodeOutputMaterial")
        self.t.links.new(surface, o.inputs["Surface"])
        if displacement is not None:
            self.t.links.new(displacement, o.inputs["Displacement"])


# ------------------------------------------------------------------ fields on the mesh
def neighbors(quads, nv):
    e = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    a = np.concatenate([e[:, 0], e[:, 1]]); b = np.concatenate([e[:, 1], e[:, 0]])
    order = np.argsort(a, kind="stable"); a, b = a[order], b[order]
    count = np.bincount(a, minlength=nv); start = np.concatenate([[0], np.cumsum(count)[:-1]])
    table = np.repeat(np.arange(nv), count.max()).reshape(nv, -1)
    table[a, np.arange(len(a)) - start[a]] = b
    return table


def soft(mask, table, steps):
    m = np.asarray(mask, np.float32)
    for _ in range(steps):
        m = m[table].mean(axis=1)
    return m


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def skin_fields(data):
    """All per-vertex fields of the skin as arrays, from the vertex groups, the skeleton and the rest shape.
    Returns {name: array}; vectors are (n, 3)."""
    v, quads = data["rest"].astype(np.float64), data["quads"]
    nv = len(v)
    table = neighbors(quads, nv)
    g = lambda name: data["g_" + name] > 0
    S = lambda mask, steps: soft(mask, table, steps).astype(np.float64)
    seg, names = data["segment"], list(data["joint_names"])
    J = {n: i for i, n in enumerate(names)}
    joints = np.asarray(data.get("rest_joints", data["joints"]), np.float64)   # v is unposed: hands.rest_joints(data) gives the joints that go with it
    up = np.array([0.0, 0.0, 1.0])

    fn = np.cross(v[quads[:, 2]] - v[quads[:, 0]], v[quads[:, 3]] - v[quads[:, 1]])
    n = np.zeros_like(v)
    for k in range(4):
        np.add.at(n, quads[:, k], fn)
    n = _unit(n)
    tan = lambda x: _unit(x - n * (n * x).sum(1, keepdims=True))

    # ---- eye frames: u to the side, w up, in the plane across the line of sight
    side_left = v[:, 0] > 0
    pupils = [v[g(side + "_eye") & g("pupils")].mean(axis=0) for side in ("left", "right")]
    fs = np.linalg.norm(pupils[0] - pupils[1]) / 0.061                    # size of this face: every length below is for 61 mm between the pupils
    eye_u = np.zeros(nv); eye_w = np.zeros(nv); eye_gap = np.full(nv, 1.0)
    skin_v = g("skin")
    for side, sel in (("left", side_left), ("right", ~side_left)):
        eye = g(side + "_eye")
        center = v[eye & g("pupils")].mean(axis=0)
        ball = v[eye & g("eye_interiors")].mean(axis=0)
        axis = _unit(center - ball)
        u = _unit(np.cross(up, axis)); w = np.cross(axis, u)
        rel = (v - center) / fs
        eye_u[sel] = (rel @ u)[sel] * (1 if side == "left" else -1)      # positive toward the temple
        eye_w[sel] = (rel @ w)[sel]
        near = np.where(sel & skin_v & (np.linalg.norm(rel, axis=1) < 0.03))[0]
        ev = v[eye]
        d = np.sqrt(((v[near][:, None, :] - ev[None, :, :]) ** 2).sum(-1)).min(axis=1)
        eye_gap[near] = d / fs
    eye_r = np.sqrt((eye_u / 1.55) ** 2 + eye_w ** 2)                    # lid folds run as wide ellipses round the eye
    head = g("head")
    near_eye = head & (np.hypot(eye_u, eye_w) < 0.06)
    lid_rim = S(skin_v & (eye_gap < 0.0016), 1)
    lids = S(near_eye & (eye_r < 0.013), 2) * S(head, 1)
    # the hollow under the eye: strongest toward the nose, a centimeter and a half below the pupil
    under = np.exp(-(((eye_u + 0.004) / 0.015) ** 2 + ((eye_w + 0.0155) / 0.0065) ** 2)) * near_eye
    inner = np.exp(-(((eye_u + 0.017) / 0.006) ** 2 + ((eye_w + 0.002) / 0.010) ** 2)) * near_eye
    under = S(np.clip(under + 0.7 * inner, 0, 1), 2)

    # ---- regions
    face = S(g("hockey_mask"), 6)
    lips = S(g("upper_lip") | g("lower_lip"), 2)
    # the lining of the mouth is lip where it meets the lips: at the corners a little of it shows between them, or through them
    lining, rim = np.flatnonzero(data["g_mouth_sock"]), v[np.flatnonzero(g("upper_lip") | g("lower_lip"))]
    far = np.array([np.linalg.norm(rim - at, axis=1).min() for at in v[lining]])
    deep = np.zeros(nv)
    deep[lining] = np.clip((far - 0.005) / 0.007, 0, 1)
    lips[lining] = np.maximum(lips[lining], 1 - deep[lining])
    nose = S(g("nose_region"), 3)
    nz = v[g("nose_region")][:, 2]
    nose_low = S(g("nose_region") & (v[:, 2] < np.percentile(nz, 45)), 4)       # tip and wings
    cheeks = S(g("left_cheek_region") | g("right_cheek_region"), 10)
    zygo = S(g("left_zygomatic_region") | g("right_zygomatic_region"), 8)
    forehead = S(g("forehead_region") | g("middle_brow_region"), 6)
    chin = S(g("chin_region"), 8)
    ears = S(g("ears"), 3)
    temples = S(g("left_temple_region") | g("right_temple_region"), 6)
    perioral = S(g("upper_lip_region") | g("lower_lip_region"), 4)
    orbital = S(g("left_orbital_region") | g("right_orbital_region") | g("eye_sockets"), 3)
    neck = S(seg == J["neck"], 6)
    hands = S(g("left_hand") | g("right_hand"), 2)
    knuckles = S(np.isin(seg, [i for i, nm in enumerate(names) if nm.endswith(("_1", "_3")) and "hand_" in nm]), 4)
    mouth = v[g("upper_lip") | g("lower_lip")].mean(axis=0)
    nose_c = v[g("nose_region")].mean(axis=0)
    # cheek flush sits on the apple of the cheek, between the cheek group and the cheekbone, not on the jaw
    pup = v[g("left_eye") & g("pupils")].mean(axis=0)
    ap = np.array([abs(pup[0]) + 0.012 * fs, 0.0, 0.5 * (pup[2] + mouth[2]) - 0.004 * fs])
    apple = np.exp(-(((np.abs(v[:, 0]) - ap[0]) / (0.019 * fs)) ** 2 + ((v[:, 2] - ap[2]) / (0.017 * fs)) ** 2)) * head * (n[:, 1] < 0.3)
    apple = S(apple, 3)

    f = {}
    f["nrm"] = n
    # blood above the general level (the shader adds 1): lips are handled apart, by their own mask
    blood = 0.85 * apple + 0.30 * cheeks + 1.25 * nose_low + 0.45 * nose + 1.2 * ears + 0.55 * chin + 0.9 * knuckles + 0.35 * hands \
        + 1.4 * lid_rim + 0.25 * lids + 0.25 * perioral + 0.10 * forehead
    f["blood"] = np.clip(blood, -0.4, 3.0)
    f["deoxy"] = np.clip(under + 0.25 * lids + 0.15 * temples, 0, 1.2)
    f["oil"] = np.clip(S(g("forehead_region") | g("nose_region") | g("chin_region") | g("middle_brow_region"), 6) + 0.25 * cheeks * nose, 0, 1)
    f["lips"], f["lining"] = lips, deep
    # pore size: 1 on the nose tip, large on the inner cheek and forehead, small on the body, none on lids and lips
    by_nose = np.exp(-(np.linalg.norm(v - nose_c, axis=1) / (0.045 * fs)) ** 2)
    pore = 0.22 + face * (0.25 + 0.35 * by_nose) + 0.45 * nose_low + 0.15 * forehead + 0.12 * chin
    f["pore"] = np.clip(pore * (1 - 0.9 * lids) * (1 - lips), 0, 1)
    # palms and soles: hardly any melanin at any tone, more blood
    palm = np.zeros(nv)
    for side in ("left", "right"):
        if side + "_hand_middle_1" in J:
            wrist, k1, k2 = (joints[J[side + "_hand" + e]] for e in ("", "_index_1", "_pinky_1"))
            mid = side + "_hand_middle_"
            across = _unit(np.cross(k1 - wrist, k2 - wrist))
            tip = joints[J[mid + "3"]] - joints[J[mid + "1"]]
            along = _unit(joints[J[mid + "1"]] - wrist)
            curl = tip - along * (tip @ along)                               # fingers at rest bend toward the palm
            if curl @ across < 0:
                across = -across
            on = np.isin(seg, [i for i, nm in enumerate(names) if nm.startswith(side + "_hand")])
            palm += on * np.clip((n @ across + 0.12) / 0.40, 0, 1)
        if side + "_foot" in J:
            on = np.isin(seg, [i for i, nm in enumerate(names) if nm.startswith((side + "_foot", side + "_toe"))])
            palm += on * np.clip((-n[:, 2] - 0.35) / 0.4, 0, 1)
    palm = S(palm, 7)
    f["blood"] = np.clip(f["blood"] + 0.55 * palm - 0.8 * knuckles * palm, -0.4, 3.0)
    f["palm"] = palm
    # where a beard grows: below a line from the sideburn to the corner of the mouth, the upper lip, and the top of the neck
    front = head | (seg == J["neck"])
    if data.get("shaved", True):
        mask = sculpt.beard_mask(v, g("upper_lip") | g("lower_lip"), g("ears"), g("chin_region"), S(g("upper_lip_region"), 2), fs)
        # Feather the moustache into the cheek and carry the shadow up from the jaw.
        height = (v[:, 2] - mouth[2]) / fs
        side = np.clip((v[:, 1] - mouth[1] - .010*fs) / (.040*fs), 0, 1)
        jaw = .55 * side * np.clip((.015 + .021*side - height) / .025, 0, 1)
        jaw *= np.clip((height + .070) / .030, 0, 1) * np.clip((v[g("ears"), 1].min() - v[:, 1]) / (.016*fs), 0, 1)
        mask = np.maximum(mask * (1 - .32*perioral), jaw)
        f["beard"] = S(mask * front, 7) * (1 - lips) * (1 - S(g("ears"), 1))
    else:                                                                   # keep the painted beards of designed faces
        x = np.abs(v[:, 0]); mw = np.abs(v[g("upper_lip") | g("lower_lip")][:, 0]).max(); ear = v[g("ears")]
        ex, ez = np.abs(ear[:, 0]).min(), np.percentile(ear[:, 2], 55)
        line = mouth[2] + 0.001 * fs + (ez - mouth[2]) * np.clip((x - mw) / (ex - mw), 0, 1) ** 1.6
        chin_z = v[g("chin_region")][:, 2].min()
        jaw = np.clip((line - v[:, 2]) / (0.010 * fs), 0, 1) * np.clip((v[:, 2] - chin_z + 0.040 * fs) / (0.030 * fs), 0, 1)
        ear_y = ear[:, 1].min()
        jaw *= np.clip((ear_y + 0.012 * fs - v[:, 1]) / (0.012 * fs), 0, 1)
        philtrum = 1 - 0.55 * np.exp(-(v[:, 0] / (0.004 * fs)) ** 2)
        f["beard"] = S(np.clip(jaw + S(g("upper_lip_region"), 2) * philtrum * (v[:, 2] > mouth[2]), 0, 1) * front, 3) * (1 - lips) * (1 - S(g("ears"), 1))

    f["thin"] = np.clip(lids + 0.6 * under + 0.5 * temples + 0.3 * neck, 0, 1)
    f["mel"] = 1.0 + 0.22 * under + 0.12 * lids + 0.10 * perioral + 0.08 * knuckles - 0.1 * lips
    f["mel"] = f["mel"] * (1 - 0.55 * palm)
    f["freckle"] = np.clip(face * (0.35 + 0.9 * by_nose + 0.6 * apple) * (1 - lids) * (1 - lips), 0, 1) + 0.25 * (1 - S(head, 2)) * (1 - palm)
    f["slack"] = np.clip(cheeks + .65*zygo + under - neck, -1, 1)
    f["wr_brow"] = np.clip(forehead + 0.35 * neck, 0, 1)
    f["wr_eye"] = np.clip(S(near_eye & (eye_r < 0.021) & (eye_r > 0.0035), 2) * (1 - lid_rim), 0, 1)
    eye_r = np.minimum(eye_r, 1.0)
    f["eye_r"] = eye_r

    # ---- flow: the direction furrows run along. Rules are blended as tensors (a line has no sign), then smoothed.
    axis = np.tile(up, (nv, 1))
    child = {}
    for s in ("left", "right"):
        child.update({s + "_shoulder": s + "_arm", s + "_arm": s + "_elbow", s + "_elbow": s + "_hand", s + "_hand": s + "_hand_middle_1",
                      s + "_leg": s + "_knee", s + "_knee": s + "_foot", s + "_foot": s + "_toe_base"})
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            for k in (1, 2, 3):
                child["%s_hand_%s_%d" % (s, finger, k)] = "%s_hand_%s_%d" % (s, finger, k + 1)
            child["%s_hand_%s_4" % (s, finger)] = None
    for a, b in child.items():
        if a not in J:
            continue
        if b is None:
            p = a[:-1] + "3"; d = joints[J[a]] - joints[J[p]]
        else:
            d = joints[J[b]] - joints[J[a]]
        axis[seg == J[a]] = _unit(d)
    around = lambda vec: _unit(np.cross(n, vec) + 1e-9 * np.array([1.0, 0, 0]))
    level = around(np.tile(up, (nv, 1)))                                   # horizontal lines
    eye_center = np.zeros_like(v)
    for side, sel in (("left", side_left), ("right", ~side_left)):
        eye_center[sel] = v[g(side + "_eye") & g("pupils")].mean(axis=0)
    rules = [  # weight, direction, how strongly one-directional (0 = triangles and rhombs)
        (np.ones(nv), around(axis), 0.30 + 0.45 * knuckles),
        (4 * forehead, level, 0.85),
        (4 * neck, level, 0.7),
        (6 * np.clip(orbital + lids + under, 0, 1), around(tan(v - eye_center)), 0.9),
        (3 * nose, level, 0.25),
        (3 * np.clip(cheeks + chin, 0, 1), around(tan(v - mouth)), 0.35),
        (5 * perioral, tan(v - mouth), 0.55),
        (12 * lips, tan(np.tile(up, (nv, 1))), 1.0),
        (3 * ears, level, 0.1),
    ]
    T = np.zeros((nv, 3, 3)); an = np.zeros(nv); wsum = np.zeros(nv)
    for w, d, a in rules:
        T += w[:, None, None] * d[:, :, None] * d[:, None, :]
        an += w * a; wsum += w
    an /= wsum
    for _ in range(3):
        T = T[table].mean(axis=1)
        an = an[table].mean(axis=1)
    val, vecs = np.linalg.eigh(T)
    d = tan(vecs[:, :, 2])
    coherence = (val[:, 2] - val[:, 1]) / np.maximum(val[:, 2] + val[:, 1], 1e-12)
    f["flow"] = d
    f["aniso"] = np.clip(an * coherence, 0, 1)
    return f


PACKED = {"sk_a": ("blood", "deoxy", "oil"), "sk_b": ("pore", "aniso", "thin"), "sk_c": ("lips", "mel", "freckle"),
          "sk_w": ("wr_brow", "wr_eye", "eye_r")}


def flow_on_flat(data, flow, corner, uv):
    """The flow direction in the plane of the unrolled skin, as (cos 2a, sin 2a) for every vertex of that plane."""
    q = data["quads"][data["tiles"] == 1001]; r = data["rest"].astype(np.float64)
    acc = np.zeros((len(uv), 2))
    for i in range(4):
        j, k = (i + 1) % 4, (i + 3) % 4
        E = np.stack([r[q[:, j]] - r[q[:, i]], r[q[:, k]] - r[q[:, i]]], 1)                    # d = s E1 + t E2, then the same s, t in uv
        D = np.stack([uv[corner[:, j]] - uv[corner[:, i]], uv[corner[:, k]] - uv[corner[:, i]]], 1)
        GG = E @ E.transpose(0, 2, 1) + 1e-14 * np.eye(2)
        st = np.linalg.solve(GG, E @ flow[q[:, i]][:, :, None])[:, :, 0]
        d = (st[:, :, None] * D).sum(1)
        a = np.arctan2(d[:, 1], d[:, 0])
        for c, fn in enumerate((np.cos, np.sin)):
            acc[:, c] += np.bincount(corner[:, i], fn(2 * a), len(uv))
    return _unit(acc)


def add_skin_attributes(body, data, cache=None, person=""):
    """Write the fields as attributes of the body mesh: vectors sk_a, sk_b, sk_c, sk_w, sk_flow, sk_beard per vertex and the UV map sk_uv."""
    f = skin_fields(data)
    body["painted_beard"] = float(not data.get("shaved", True))
    me = body.data
    def put(name, values):
        if name in me.attributes:
            me.attributes.remove(me.attributes[name])
        me.attributes.new(name, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.ascontiguousarray(values, np.float32).ravel())
    for name, parts in PACKED.items():
        put(name, np.stack([f[p] for p in parts], axis=1))
    corner, uv = skin_flat.load(data, cache_dir(cache))
    sel = np.repeat(data["tiles"] == 1001, 4)
    cs = flow_on_flat(data, f["flow"], corner, uv)
    at = np.zeros((len(data["verts"]), 3))                          # one direction per vertex; only wrong along seams (nape, hands)
    vert = data["quads"][data["tiles"] == 1001]
    at[vert.ravel(), :2] = cs[corner.ravel()]
    at[:, 2] = f["lining"]
    put("sk_flow", at)
    # Across the face in the posed mesh, pointing toward the nose.
    pupil = data["g_pupils"] > 0
    left, right = [data["verts"][pupil & (data["g_" + side + "_eye"] > 0)].mean(0) for side in ("left", "right")]
    put("sk_inward", np.sign(data["rest"][:, :1]) * _unit(right - left))
    put("sk_beard", np.stack([f["beard"], f["palm"], f["slack"]], axis=1))       # reaches the card only if the shader asks for it
    full = np.zeros((len(sel), 2), np.float32); full[sel] = uv[corner.ravel()] / TILE
    if "sk_uv" in me.uv_layers:
        me.uv_layers.remove(me.uv_layers["sk_uv"])
    me.uv_layers.new(name="sk_uv").data.foreach_set("uv", full.ravel())   # two floats: the only per-corner data, memory counts
    return f


# ------------------------------------------------------------------ the material
def _tile_images(cache):
    """The relief patch as two half-float images."""
    out = []
    if not all(bpy.data.images.get("skin_tile_" + k) for k in "ab"):
        arrays = dict(zip("ab", skin_tile.load(cache_dir(cache))))
    for key in ("a", "b"):
        im = bpy.data.images.get("skin_tile_" + key)
        if im is None:
            px = arrays[key]
            im = bpy.data.images.new("skin_tile_" + key, px.shape[1], px.shape[0], alpha=True, float_buffer=True, is_data=True)
            im.alpha_mode = "CHANNEL_PACKED"
            im.use_half_precision = True
            im.pixels.foreach_set(px.ravel())
            im.update()
        out.append(im)
    return out


def _folds(g, P, age, come, come_big):
    """Wrinkles where the face pushes the skin together: height in meters and a reddening from 0 to 1, from the attributes
    ``crease_a`` and ``crease_b`` that ``Person.show`` writes (amounts, with ``_at`` the coordinate across the lines and ``_in``
    the area). Lines are places where a stretched noise passes its middle, so they start, end and vary by themselves. With age
    they get deeper and stay when the face is at rest. Without the attributes both are 0."""
    old = float(np.clip((age - 0.30) / 0.45, 0.0, 1.6))                          # what stays at rest: nothing before thirty
    px, py, pz = g.xyz(P)
    (a, a_at, a_in), (b, b_at, b_in) = ([g.xyz(g.attr("crease_" + k + end, "Vector")) for end in ("", "_at", "_in")] for k in "ab")
    wander = lambda scale, size: g.mul(g.sub(g.noise(P, scale, 1.0), 0.5), size)
    def lines(at, spacing, along, half, wobble):
        across = g.mul(g.add(at, wander(70.0, wobble)), 1.0 / spacing)
        n = g.math("ABSOLUTE", g.sub(g.noise(g.combine(across, g.mul(along, 1.0), g.mul(py, 25.0)), 1.0, 1.5), 0.5))
        return g.add(g.mul(g.ramp(n, 0.0, half, 1.0, 0.0), 0.6), g.mul(g.ramp(n, 0.0, 2.6 * half, 1.0, 0.0), 0.4))      # a line in a soft trough
    total, red = 0.0, 0.0
    #       amount, coordinate, area, full at, spacing, along, width, wobble, depth when young, more with age, at rest when old (micrometers)
    regions = (
            (a[0], a_at[0], a_in[0], 0.17, 5.6 * MM, g.mul(px, 24.0), 0.085, 2.4 * MM, 70, 420, 210),      # forehead
            (a[1], a_at[1], a_in[1], 0.24, 5.0 * MM, g.mul(pz, 38.0), 0.090, 2.0 * MM, 110, 520, 190),     # between the brows
            (a[2], a_at[2], a_in[2], 0.10, 2.4 * MM, g.mul(px, 45.0), 0.100, 1.3 * MM, 85, 360, 250),      # beside the eyes
            (b[0], b_at[0], b_in[0], 0.24, 2.8 * MM, g.mul(px, 40.0), 0.090, 1.2 * MM, 70, 260, 50),       # bridge of the nose
            (b[2], b_at[2], b_in[2], 0.35, 2.6 * MM, g.mul(pz, 55.0), 0.100, 1.0 * MM, 90, 260, 210))      # around the lips
    if g.folds:
        regions = regions[3:4]  # only the bridge of the nose
    for amount, at, area, full, spacing, along, half, wobble, young, more, rest in regions:
        act = g.ramp(amount, 0.015, full)
        depth = g.add(g.mul(act, young + more * age), g.mul(area, rest * old))
        total = g.add(total, g.mul(lines(at, spacing, along, half, wobble), depth, g.math("MULTIPLY", come, come_big), -UM))
    if g.folds:
        return total, 0.0
    # one fold from the wing of the nose past the corner of the mouth, and the cheek that hangs over it
    act = g.ramp(b[1], 0.02, 0.17)
    c = g.add(b_at[1], wander(55.0, 2.6 * MM), wander(240.0, 0.7 * MM))
    depth = g.mul(g.add(g.mul(act, 380 + 620 * age), g.mul(b_in[1], 620 * old)), g.ramp(come_big, 0.35, 1.0, 0.75, 1.1))
    trough = g.add(g.mul(g.ramp(g.math("ABSOLUTE", c), 0.0, 1.8 * MM, 1.0, 0.0), 0.25), g.mul(g.ramp(g.math("ABSOLUTE", c), 0.0, 4.2 * MM, 1.0, 0.0), 0.75))
    cheek = g.ramp(g.math("ABSOLUTE", g.sub(c, 4.6 * MM)), 0.0, 4.2 * MM, 1.0, 0.0)
    total = g.add(total, g.mul(depth, g.sub(g.mul(cheek, 0.45), trough), UM))
    return total, g.mul(trough, g.math("MINIMUM", g.mul(depth, 0.001), 1.0))


def lip_absorption(params: SkinParams, crowd=False, painted=False):
    """Blood for the fine mottling and a broad correction to the color of bare lips."""
    m = params.melanin
    wear = float(np.clip((params.age - .25) / .60 * params.aging, 0, 1))
    blood = (2.5 + 0.5 * (1.0 - m)) * params.lips * (1 - .18*wear)
    if not params.aging:  # designed portraits
        return blood, None

    # Mean fields on the body mesh 8 to 12 mm outside the lips, and on the two lips.
    # The painted beard covers more of the ring than the low shaved one.
    tone = picture_lab if crowd else base_lab
    around, lip = lab_to_linear(tone(m * np.array([1 + .091*(1 - .65*m), 1.144])))
    show = 1 - .7*m
    absorb = (max(.15, params.blood * (1 + .34*params.zones)) - 1) * show * A_OXY
    if not crowd and params.beard:
        cover = .87 if painted else .47
        absorb += cover * params.beard * (.55*A_HAIR + (.10 + .35*_pale(m))*np.array([1.35, .87, .56]))
    lab = linear_to_lab(around * np.exp(-absorb))

    # Keep the spread even at the pale end. The transparent film adds its own tint.
    # On dark skin lips are brown rather than red: less of both steps, or they look painted.
    red = np.interp(params.lips, [.2, .45, 1.5], [2., 3.6, 19.35]) * (1 - .45*m - .45*max(0., m - .35)) * (1 - .30*wear)
    red = max(red, 1.4)                                                   # never the color of the skin around them
    # Give pale bare lips contrast mostly in lightness. Both lips share the tint.
    bare = params.dry_lips * (1 - .6*m)
    red += 1.3 * bare
    target = lab_to_linear(lab + [-.76*red - 2.3*bare, red, -1.5*(1 - .6*m) - .12*red])
    return blood, np.log(lip / target) - (blood - 1)*show*A_OXY


def make_skin(params: SkinParams | None = None, cache=None, mat=None):
    """The material. ``mat`` is filled if given, or a new one is made."""
    params = params or SkinParams()
    spec = params.to_dict()
    mat = mat or bpy.data.materials.new("skin")
    g = G(mat, folds=spec["creases"] > 0)
    m = float(spec["melanin"])
    zones = spec.get("zones", 1.0)
    age = spec.get("age", 0.25)
    wear = float(np.clip((age - .25) / .60 * spec["aging"], 0, 1))
    middle = float(np.interp(wear, [0., .17, .32, .42, .67, 1.], [0., 0., 1., 1., 0., 0.]))
    P, shift = g.attr("rest", "Vector"), np.zeros(3)
    if spec.get("seed", 0):
        shift = np.random.default_rng(int(spec["seed"])).random(3) * 0.8
        P = g.vec("ADD", P, tuple(shift))
    blood_r, deoxy_r, oil = g.xyz(g.attr("sk_a", "Vector"))
    pore_r, aniso, thin = g.xyz(g.attr("sk_b", "Vector"))
    lips, mel_r, freckle_r = g.xyz(g.attr("sk_c", "Vector"))
    wr_brow, wr_eye, eye_r = g.xyz(g.attr("sk_w", "Vector"))
    dry = spec["dry_lips"]
    if dry:
        # The film and the skin share a signed distance. A smooth step over
        # 2 mm spends 1.22 mm between a tenth and nine tenths of the colour.
        edge = g.add(g.attr("lip_border"), g.mul(g.sub(g.noise(P, 360., 2.), .5), 1.2*MM))
        bare = g.mul(g.ramp(edge, -1.2*MM, .8*MM), g.ramp(lips, .03, .35))
        lips = g.add(g.mul(lips, 1 - dry), g.mul(bare, dry))
    not_lips = g.sub(1.0, lips)
    px, py, pz = g.xyz(P)

    # ---- how large a pixel is on the skin here (0 until set_view is called): relief finer than that turns into roughness
    cam = g.node("ShaderNodeCombineXYZ", name="sk_cam").outputs[0]
    k = g.node("ShaderNodeValue", name="sk_k"); k.outputs[0].default_value = 0.0
    foot = g.math("MULTIPLY", g.vec("DISTANCE", g.node("ShaderNodeNewGeometry").outputs["Position"], cam), k.outputs[0])
    seen = lambda spacing: g.ramp(foot, 0.6 * spacing, 2.6 * spacing, 1.0, 0.0)

    # ---- relief (metres, negative = into the skin)
    tile_a, tile_b = _tile_images(cache)
    uv = g.node("ShaderNodeUVMap", uv_map="sk_uv").outputs[0]
    tex = lambda im: g.node("ShaderNodeTexImage", ins={"Vector": uv}, image=im, interpolation="Cubic", extension="REPEAT")
    ta, tb = tex(tile_a), tex(tile_b)
    F = [*g.node("ShaderNodeSeparateColor", ins={0: ta.outputs["Color"]}).outputs][:3] + [ta.outputs["Alpha"]]
    pore_d, pore_id, fine = [*g.node("ShaderNodeSeparateColor", ins={0: tb.outputs["Color"]}).outputs][:3]
    sink = tb.outputs["Alpha"]
    c2, s2, sock = g.xyz(g.attr("sk_flow", "Vector"))
    furrow = None
    for band, along in zip(F, (c2, s2, g.mul(c2, -1.0), g.mul(s2, -1.0))):        # how well the band lines up with the flow
        w = g.add(g.mul(g.sub(1.0, aniso), 0.80), g.mul(aniso, g.ramp(along, -0.25, 0.95, 0.06, 1.35)))
        furrow = g.mul(band, w) if furrow is None else g.add(furrow, g.mul(band, w))
    furrow = g.math("MINIMUM", furrow, 1.25)
    see1, see2 = seen(0.6 * MM), seen(0.25 * MM)
    vary = g.ramp(g.noise(P, 420.0, 2.0), 0.3, 0.7, 0.65, 1.3)                    # no two square centimeters are equally marked
    # pores: a narrow opening in a shallow funnel; not every one is open; width and depth grow with the region's pore size
    open_ = g.ramp(g.add(pore_id, g.mul(pore_r, 0.55)), 0.35, 0.95)
    pore_rad = g.add(0.030, g.mul(pore_r, g.add(0.020, g.mul(pore_id, 0.045))))   # mm
    fine_rad = pore_rad
    foot_mm = g.math("MINIMUM", g.mul(foot, 1.0 / MM), 0.40)                     # a pore smaller than a pixel: wider and shallower, not lost
    pore_rad = g.math("SQRT", g.add(g.mul(pore_rad, pore_rad), g.mul(foot_mm, foot_mm, 0.10)))
    thinner = g.math("DIVIDE", fine_rad, pore_rad)
    pit = g.ramp(g.math("DIVIDE", pore_d, pore_rad), 0.15, 1.35, 1.0, 0.0)
    funnel = g.ramp(g.math("DIVIDE", pore_d, pore_rad), 0.0, 3.2, 1.0, 0.0)
    pore_h = g.mul(open_, g.add(g.mul(pit, g.add(14 * UM, g.mul(pore_r, 75 * UM))), g.mul(funnel, g.add(4 * UM, g.mul(pore_r, 34 * UM)))), thinner, -1.0)
    # primary furrows, fewer where pores are large (nose); the plateaus between them bulge
    few = g.sub(1.0, g.mul(g.mul(pore_r, pore_r), 0.55))
    fur_h = g.mul(furrow, few, vary, g.add(40 * UM, g.mul(aniso, 14 * UM)), -1.0)
    sink_h = g.mul(sink, few, vary, -40 * UM)
    micro_h = g.mul(g.add(pore_h, fur_h, sink_h), see1)
    micro_h = g.add(micro_h, g.mul(fine, see2, -12 * UM))
    micro_h = g.mul(micro_h, not_lips)
    # skin is never flat at the millimetre scale. In low sun its bumps glint; glints about as wide as a pixel are merged into
    # plates by the denoiser, so bumps fade into roughness well before they get that small
    see3, see4 = seen(0.12 * MM), seen(0.22 * MM)
    soft_part = g.add(0.75, g.mul(pore_r, 0.6))                                   # nose, inner cheek and chin are the least even
    lump = g.add(g.mul(g.sub(g.noise(P, 240.0, 1.0), 0.5), 90 * UM),
                 g.mul(g.sub(g.noise(P, 560.0, 1.0), 0.5), g.mul(soft_part, see4, 78 * UM)),
                 g.mul(g.sub(g.noise(P, 1100.0, 1.0), 0.5), g.mul(see3, 26 * UM)))
    # wrinkles: lines of a noise that is stretched along the flow of each region
    def lines(vec, half, detail=1.0):
        return g.ramp(g.math("ABSOLUTE", g.sub(g.noise(vec, 1.0, detail), 0.5)), 0.0, half, 1.0, 0.0)
    wob = g.add(eye_r, g.mul(g.sub(g.noise(P, 110.0, 2.0), 0.5), 3.2 * MM))
    eye_l = lines(g.combine(g.mul(wob, 1.0 / (1.25 * MM)), g.mul(px, 110.0), g.mul(pz, 110.0)), 0.10, 2.0)
    come = g.ramp(g.noise(P, 130.0, 1.0), 0.36, 0.62, 0.30, 1.0)
    come_big = g.ramp(g.noise(P, 45.0, 1.0), 0.35, 0.65, 0.35, 1.0)
    lip_l = lines(g.combine(g.mul(px, 1.0 / (0.62 * MM)), g.mul(py, 60.0), g.mul(pz, 130.0)), 0.16 - .06*dry, 2.0)
    lip_soft = g.sub(g.noise(g.combine(g.mul(px, 1.0 / (2.2 * MM)), g.mul(py, 60.0), g.mul(pz, 110.0)), 1.0, 1.0), 0.5)
    # across the forehead: no ruled lines but pieces of 1 to 3 cm that begin and end, wander and differ in depth; hardly any at 25
    older = float(np.clip((age - 0.25) / 0.55, 0.0, 1.0))
    bent = g.add(pz, g.mul(g.sub(g.noise(P, 38.0, 2.0), 0.5), 7 * MM))
    broken = g.ramp(g.noise(g.combine(g.mul(px, 55.0), g.mul(py, 55.0), g.mul(pz, 260.0)), 1.0, 1.0), 0.44, 0.66, 0.0, 1.0)
    short = g.ramp(g.noise(g.combine(g.mul(px, 130.0), g.mul(py, 130.0), g.mul(pz, 420.0)), 1.0, 1.0), 0.48, 0.70, 0.0, 1.0)
    brow_l = lines(g.combine(g.mul(px, 16.0), g.mul(py, 16.0), g.mul(bent, 1.0 / (6.5 * MM))), 0.07)
    brow_fine = lines(g.combine(g.mul(px, 60.0), g.mul(py, 60.0), g.mul(bent, 1.0 / (2.1 * MM))), 0.12)
    wr_h = g.mul(wr_brow, g.add(g.mul(brow_l, g.add(0.35 * older, g.mul(broken, 1.0 - 0.35 * older)), -(9 + 150 * older) * UM), g.mul(brow_fine, short, see4, -(3 + 16 * older) * UM)))
    wr_h = g.add(wr_h, g.mul(wr_eye, eye_l, come, -(25 + 110 * age) * UM))
    if g.folds:
        wr_h = g.mul(wr_h, .18)
    lip_h = g.mul(lips, g.add(g.mul(lip_l, -(95 + 42*dry) * UM), g.mul(lip_soft, 260 * UM)))
    fold_h, fold_red = _folds(g, P, age, come, come_big)
    lid = g.xyz(g.attr("lid_fold", "Vector"))                                     # the fold of the upper lid: finer than the body's own faces can show
    lid_at = g.math("ABSOLUTE", g.add(lid[0], g.mul(g.sub(g.noise(P, 260.0, 1.0), 0.5), 0.5 * MM)))
    lid_line = g.add(g.mul(g.ramp(lid_at, 0.0, 0.30 * MM, 1.0, 0.0), 0.6), g.mul(g.ramp(lid_at, 0.0, 0.9 * MM, 1.0, 0.0), 0.4))
    fold_h = g.add(fold_h, g.mul(lid_line, lid[1], -320 * UM))
    worn = float(np.clip((age - 0.42) / 0.40, 0.0, 1.0))                          # after forty the skin gets slack: a net of fine creases
    if worn > 0 or (g.folds and wear):
        net = []
        for a, b, wide, long in ((0.82, 0.57, 3.4 * MM, 15 * MM), (-0.64, 0.77, 4.6 * MM, 18 * MM)):
            across, along = g.add(g.mul(px, a), g.mul(pz, b), g.mul(g.sub(g.noise(P, 60.0, 1.0), 0.5), 5 * MM)), g.sub(g.mul(pz, a), g.mul(px, b))
            net.append(lines(g.combine(g.mul(across, 1.0 / wide), g.mul(along, 1.0 / long), g.mul(py, 30.0)), 0.10, 1.5))
        fold_h = g.add(fold_h, g.mul(g.add(g.mul(net[0], come), g.mul(net[1], come_big, 0.8)), not_lips, -((36 if g.folds else 115) * worn) * UM))
        if g.folds and wear:
            # Crossed lines linger under the eyes and on the cheeks. Loose neck
            # skin bunches across the throat in wider, less regular folds.
            slack = g.xyz(g.attr("sk_beard", "Vector"))[2]
            cheek = g.ramp(slack, 0., .85)
            neck = g.ramp(slack, 0., -.85)
            loose = lines(g.combine(g.mul(px, 82.), g.mul(py, 77.), g.mul(bent, 275.)), .14)
            fine = g.add(g.mul(net[0], come), g.mul(net[1], broken, .76))
            fold_h = g.add(fold_h, g.mul(not_lips, .65*worn + .35*wear, -UM,
                           g.add(g.mul(cheek, fine, 114.), g.mul(neck, loose, come, 145.))))
    # moles: few, most of them 1 to 3 mm across, uneven in outline, a little raised, none near the middle of the face
    mole_at = g.vec("ADD", P, g.vec("SCALE", g.vec("SUBTRACT", g.noise(P, 900.0, 2.0, "Color"), (0.5, 0.5, 0.5)), scale=1.1 * MM))
    mole_v = g.node("ShaderNodeTexVoronoi", feature="F1", ins={"Vector": mole_at, "Scale": 1.0 / (26 * MM)})
    mole_c = g.xyz(mole_v.outputs["Color"])
    mole_rad = g.add(0.020, g.mul(mole_c[1], mole_c[1], 0.038))              # of a 26 mm cell: 0.5 to 1.5 mm
    aside = g.math("ABSOLUTE", g.sub(g.xyz(mole_v.outputs["Position"])[0], shift[0]))
    mole = g.mul(g.ramp(g.math("DIVIDE", mole_v.outputs["Distance"], mole_rad), 0.25, 1.05, 1.0, 0.0), g.ramp(aside, 19 * MM, 21 * MM),
                 g.ramp(mole_c[0], 0.80 - 0.10 * spec.get("moles", 1.0), 0.82 - 0.10 * spec.get("moles", 1.0)), not_lips, g.ramp(mel_r, 0.70, 0.95))
    h = g.add(micro_h, lump, wr_h, lip_h, fold_h, g.mul(mole, g.add(40 * UM, g.mul(mole_c[2], 260 * UM))))
    h = g.mul(h, spec.get("relief", 1.0) * 1.1)
    if g.folds:
        # Distances follow the cage. Take heights only on the divided skin.
        # Let the first lines show beside the eyes and nose without deepening a frown.
        early = ("nasolabial", "crow_0", "crow_1", "crow_2")
        other = [name for name in creases.FOLDS if name not in early and name != "brow"]
        lips_at_fold = g.attr("fold_lips")
        folds = lambda names: creases.shader(g, names, lips_at_fold)
        relief = g.add(folds(other), g.mul(folds(early), 1. + .5 * middle), g.mul(folds(["brow"]), 1. - .55 * wear))
        if wear:
            across, depth, _ = g.xyz(g.attr("fold_nasolabial", "Vector"))
            trough = g.ramp(g.math("ABSOLUTE", across), 4.6, 0.)
            relief = g.add(relief, g.mul(trough, depth, -(.22 * wear + .17 * middle) * MM))
        h = g.add(h, g.mul(seen(3*MM), relief))
    disp = g.node("ShaderNodeDisplacement", ins={"Height": h, "Midlevel": 0.0, "Scale": 1.0}).outputs[0]

    if g.folds:
        # Keep the slide tangent to the skin. Displacement is in world space.
        inward = g.node("ShaderNodeVectorTransform", ins={"Vector": g.attr("sk_inward", "Vector")},
                        vector_type="VECTOR", convert_from="OBJECT", convert_to="WORLD").outputs[0]
        n = g.node("ShaderNodeNewGeometry").outputs["Normal"]
        tangent = g.vec("NORMALIZE", g.vec("SUBTRACT", inward, g.vec("SCALE", n, scale=g.vec("DOT_PRODUCT", n, inward))))
        slide = creases.overhang(*g.xyz(g.attr("fold_nasolabial", "Vector")), g.ramp, g.mul)
        slide = g.mul(slide, seen(3*MM), g.ramp(lips_at_fold, .36, .04))
        disp = g.vec("ADD", disp, g.vec("SCALE", tangent, scale=slide))
        # A little more blood where the skin turns in on itself.
        hollow = g.mul(seen(3*MM), g.ramp(relief, -.04*MM, -.72*MM))
        fold_red = g.add(fold_red, g.mul(.32, hollow))

    # ---- melanin
    warp = g.vec("ADD", P, g.vec("SCALE", g.vec("SUBTRACT", g.noise(P, 700.0, 2.0, "Color"), (0.5, 0.5, 0.5)), scale=0.9 * MM))
    fr = g.node("ShaderNodeTexVoronoi", feature="F1", ins={"Vector": warp, "Scale": 1.0 / (2.6 * MM)})
    fr_c = g.xyz(fr.outputs["Color"])
    patch = g.ramp(g.noise(P, 16.0, 2.0), 0.35, 0.70)                        # freckles come in drifts
    dens = g.mul(freckle_r, g.add(0.25, g.mul(patch, 0.75)), spec.get("freckles", 0.5) * 1.6)
    fr_on = g.ramp(g.sub(fr_c[0], g.math("MINIMUM", dens, 0.9)), -0.03, 0.03, 1.0, 0.0)
    fr_rad = g.add(0.10, g.mul(fr_c[1], g.mul(fr_c[1], 0.22)))               # 0.26 to 0.8 mm, most of them small
    freckle = g.mul(g.ramp(g.math("DIVIDE", fr.outputs["Distance"], fr_rad), 0.15, 1.15, 1.0, 0.0), fr_on, g.add(0.35, g.mul(fr_c[2], 0.65)))
    if worn > 0:                                                                  # age spots: flat, pale brown, 2 to 8 mm, where the sun comes
        far = g.vec("ADD", P, g.vec("SCALE", g.vec("SUBTRACT", g.noise(P, 260.0, 2.0, "Color"), (0.5, 0.5, 0.5)), scale=5 * MM))
        sp = g.node("ShaderNodeTexVoronoi", feature="F1", ins={"Vector": far, "Scale": 1.0 / (15 * MM)})
        sp_c = g.xyz(sp.outputs["Color"])
        spot = g.mul(g.ramp(g.math("DIVIDE", sp.outputs["Distance"], g.add(0.09, g.mul(sp_c[1], sp_c[1], 0.22))), 0.55, 1.05, 1.0, 0.0),
                     g.ramp(sp_c[0], 0.50 * worn, 0.50 * worn - 0.03), g.add(0.3, g.mul(sp_c[2], 0.7)), g.math("MINIMUM", g.mul(freckle_r, 1.6), 1.0))
        freckle = g.math("MAXIMUM", freckle, g.mul(spot, 0.75))
    blot_big = g.sub(g.noise(P, 28.0, 3.0), 0.5)
    blot_mid = g.sub(g.noise(P, 170.0, 3.0), 0.5)                                 # 2 to 6 mm
    blot_fine = g.sub(g.noise(P, 620.0, 3.0), 0.5)                                # 0.5 to 1.6 mm
    uneven = g.add(g.mul(blot_big, (0.10 + .07*wear) * zones), g.mul(blot_mid, (.13 + .055 * middle) * zones), g.mul(blot_fine, 0.17 * zones))
    if g.folds and wear:
        uneven = g.add(uneven, g.mul(not_lips, zones * wear, g.add(g.mul(blot_big, .14), g.mul(blot_mid, .21))))
    region = g.sub(mel_r, 1.0)                                                  # darker places are less so on dark skin; palms stay light
    region = g.add(g.math("MINIMUM", region, 0.0), g.mul(g.math("MAXIMUM", region, 0.0), 1.0 - 0.65 * m))
    mel = g.add(g.mul(g.add(region, 1.0), m), g.mul(uneven, 0.35 + 0.65 * min(m * 1.6, 1.0)))
    # freckles add less on dark skin, where they hardly show; a small amount of melanin is in every skin
    mel = g.add(mel, g.mul(lips, 0.16 * m))                              # dark skin carries pigment in the lips too
    mel = g.add(mel, g.mul(freckle, 0.24 * (1.0 - 0.6 * m), not_lips), g.mul(mole, g.add(0.20, g.mul(mole_c[2], 0.20))))
    mel = g.add(mel, g.mul(g.mul(g.math("MAXIMUM", pit, g.mul(funnel, 0.55)), open_), g.mul(pore_r, thinner, g.add(0.09, g.mul(foot_mm, 1.0)))))    # open pores are a little darker

    # ---- blood: general level 1, regions, blotches at three sizes; shows less through dark skin
    show = 1.0 - 0.7 * m
    mott = g.add(g.mul(g.sub(g.noise(P, 55.0, 3.0), 0.5), 0.9), g.mul(g.sub(g.noise(P, 240.0, 3.0), 0.5), 0.95), g.mul(g.sub(g.noise(P, 800.0, 2.0), 0.5), 0.95))
    blood = g.add(1.0, g.mul(blood_r, zones), g.mul(fold_red, 0.6), g.mul(mott, zones, g.add(0.6, g.mul(blood_r, 0.5))))
    lip_blood, correction = lip_absorption(params)
    blood = g.add(g.mul(blood, not_lips, float(spec.get("blood", 1.0))), g.mul(lips, lip_blood, g.add(1.0, g.mul(mott, 0.35 + .34*dry))))
    blood = g.mul(g.sub(g.math("MAXIMUM", blood, 0.15), 1.0), show)               # more or less than ordinary
    deoxy = g.mul(deoxy_r, zones * (0.9 - 0.6 * m), g.add(0.75, g.mul(blot_mid, 1.0)))
    # veins: thin winding lines of a noise, only where the skin is thin
    vn = g.noise(g.vec("ADD", P, g.vec("SCALE", g.noise(P, 30.0, 2.0, "Color"), scale=0.02)), 85.0, 1.0)
    vein = g.mul(g.ramp(g.math("ABSOLUTE", g.sub(vn, 0.5)), 0.0, 0.035, 1.0, 0.0), g.ramp(g.noise(P, 40.0, 1.0), 0.45, 0.62), thin, not_lips,
                 0.55 * spec.get("veins", 1.0) * (1.0 - 0.6 * m))

    absorb = g.vec("SCALE", tuple(A_OXY), scale=blood)
    absorb = g.vec("ADD", absorb, g.vec("SCALE", tuple(A_DEOXY), scale=deoxy))
    absorb = g.vec("ADD", absorb, g.vec("SCALE", tuple(A_VEIN), scale=vein))
    beard = float(spec.get("beard", 0.0))
    if beard > 0:                                                                # cut hairs in a third of the pores, and their blur under the skin
        # Keep the shadow between patches of dense stubble, even on the turn of the jaw.
        floor = .84 if spec["aging"] else .55
        grow = g.mul(g.xyz(g.attr("sk_beard", "Vector"))[0], g.ramp(g.noise(P, 90.0, 2.0), 0.25, 0.6, floor, 1.0))
        if dry:
            grow = g.mul(grow, g.sub(1., g.mul(dry, lips)))
        rad = g.math("SQRT", g.add(0.055 ** 2, g.mul(foot_mm, foot_mm, 0.10)))
        dot = g.mul(g.ramp(g.math("DIVIDE", pore_d, rad), 0.4, 1.3, 1.0, 0.0), g.ramp(pore_id, 0.42, 0.48, 1.0, 0.0), g.math("DIVIDE", 0.055, rad), g.math("DIVIDE", 0.055, rad))
        absorb = g.vec("ADD", absorb, g.vec("SCALE", tuple(A_HAIR), scale=g.mul(grow, beard, g.add(0.55, g.mul(dot, 3.0)))))
        if spec["aging"]:
            # Short dark hairs take more red out of the light under pale skin.
            shade = g.mul(grow, beard * (.10 + .35 * _pale(m)))
            absorb = g.vec("ADD", absorb, g.vec("SCALE", (1.35, .87, .56), scale=shade))
    absorb = g.vec("ADD", absorb, g.vec("SCALE", tuple(A_HAIR), scale=g.mul(g.attr("roots"), ROOTS)))       # of short hair: hair.under_skin
    if correction is not None:
        if beard:
            painted = g.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="painted_beard").outputs["Fac"]
            extra = lip_absorption(params, painted=True)[1] - correction
            correction = g.vec("ADD", tuple(correction), g.vec("SCALE", tuple(extra), scale=painted))
        absorb = g.vec("ADD", absorb, g.vec("SCALE", correction, scale=lips))
    ax = g.xyz(absorb)
    ramp = g.node("ShaderNodeValToRGB", ins={0: g.mul(mel, 1.0 / MEL_MAX)})
    el = ramp.color_ramp.elements
    stops = np.linspace(0, 1, 24); tones = lab_to_linear(base_lab(stops * MEL_MAX))
    for p in stops[1:-1]:
        el.new(float(p))
    for e, p, c in zip(el, stops, tones):
        e.position = float(p); e.color = (*map(float, c), 1.0)
    tone = g.node("ShaderNodeSeparateColor", ins={0: ramp.outputs["Color"]}).outputs
    col = g.combine(*[g.math("MULTIPLY", g.math("EXPONENT", g.math("MULTIPLY", ax[i], -1.0)), tone[i]) for i in range(3)])
    if g.folds:
        col = g.vec("SCALE", col, scale=g.sub(1., g.mul(.045, hollow)))
    lining = np.array([0.64, 0.25, 0.22]) * np.exp(-max(0.0, m - 0.25) * np.array([0.9, 0.7, 0.6]))
    col = g.mix(sock, col, (*map(float, lining), 1.0))                         # inside of the cheeks

    # ---- surface: matte overall, oil on the T zone, relief that is too small to see is added as roughness
    hidden = g.add(g.mul(g.sub(1.0, see1), 0.05), g.mul(g.sub(1.0, see2), 0.04), g.mul(g.sub(1.0, see3), 0.02), g.mul(g.sub(1.0, see4), 0.04))
    wet = g.ramp(eye_r, 0.008, 0.017, 1.0, 0.0)                              # lids and lid margin are a little moist
    rough = g.add(0.50 + spec.get("rough", 0.0), g.mul(oil, -0.10), g.mul(lips, -0.20 + .18*dry), g.mul(wet, -0.08), g.mul(sock, -0.18), hidden,
                  g.mul(g.sub(g.noise(P, 1300.0, 2.0), 0.5), 0.10), g.mul(blot_mid, 0.13), g.mul(blot_fine, 0.12), g.mul(g.math("MAXIMUM", pit, g.mul(funnel, 0.6)), open_, thinner, g.mul(pore_r, 0.22)))
    coat = g.add(0.03, g.mul(oil, g.add(0.10, g.mul(blot_mid, 0.12))), g.mul(lips, 0.25 - .21*dry), g.mul(wet, 0.22))
    rim = g.ramp(g.attr("lid_edge"), 0.0, 0.5, 1.0, 0.12)                       # the lids hold a firm plate: sun does not shine through their edge
    bsdf = g.node("ShaderNodeBsdfPrincipled", subsurface_method="RANDOM_WALK_SKIN",
                  ins={"Base Color": col, "Roughness": rough, "IOR": 1.40, "Subsurface Weight": 1.0,
                       "Subsurface Radius": (1.0, 0.37, 0.19), "Subsurface Scale": g.mul(rim, spec.get("scatter", 0.0036) * (1.0 - 0.35 * m)),
                       "Subsurface IOR": 1.40, "Subsurface Anisotropy": 0.6,
                       "Coat Weight": coat, "Coat Roughness": 0.30, "Coat IOR": 1.40,
                       "Sheen Weight": 0.03 * max(0.0, 1.0 - 1.3 * m), "Sheen Roughness": 0.45})
    g.out(bsdf.outputs[0], disp)
    mat.displacement_method = "BOTH"
    return mat


def tint_mouth(melanin, teeth_gums=None, tongue=None):
    """Gums and tongue for the tone: gums take up melanin, in patches, as skin gets darker. Changes the colors of the materials
    teeth_gums and tongue where they are; safe to leave out."""
    k = max(0.0, float(melanin) - 0.25)
    mat = teeth_gums
    if mat and mat.node_tree:
        for nd in mat.node_tree.nodes:
            if nd.bl_idname == "ShaderNodeMix" and nd.data_type == "RGBA" and any(l.from_node.bl_idname == "ShaderNodeAttribute" for l in nd.inputs["Factor"].links):
                nd.inputs["B"].default_value = (*(np.array([0.55, 0.20, 0.20]) * np.exp(-k * np.array([1.15, 0.85, 0.75]))), 1.0)
    mat = tongue
    if mat and mat.node_tree:
        for nd in mat.node_tree.nodes:
            if nd.bl_idname == "ShaderNodeBsdfPrincipled" and not nd.inputs["Base Color"].links:
                nd.inputs["Base Color"].default_value = (*(np.array([0.55, 0.22, 0.22]) * np.exp(-0.35 * k)), 1.0)


def set_view(cam, resolution, mat):
    """Tell the skin where the camera is, so relief smaller than a pixel fades into roughness (call per shot)."""
    n = mat.node_tree.nodes
    loc = cam.matrix_world.translation
    for i in range(3):
        n["sk_cam"].inputs[i].default_value = loc[i]
    n["sk_k"].outputs[0].default_value = cam.data.sensor_width / cam.data.lens / float(resolution[0])
