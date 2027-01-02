"""Tape measures of a geosky person, in GarmentCode's schema (centimetres, degrees).

    python measure.py --seed 3 --spread 0.8 [--out body.yaml]        # any identity
    from .measure import measure;  m = measure(person)                 # dict, plus "_levels" (heights in meters)

Method: the unposed body (A-pose, feet apart) is cut by planes. Vertices are labelled torso / arm / leg by the joint
they follow most, so a cut through the chest does not pick up the arms. A girth is the perimeter of the convex hull
of the cut, as a tape lies. Landmarks (neck point, shoulder point, armpit, crotch, bust point, seat) are found from
the shape, between joints, so they follow any identity. Nothing here is fitted to one mesh.
"""
import argparse
import json
import numpy as np
from .body import Person, PARTS
from .geometry import parts


def cut(v, tris, point, normal):
    """Points where the edges of triangles cross a plane."""
    d = (v - point) @ normal
    out = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = d[tris[:, a]], d[tris[:, b]]
        hit = (da * db) < 0
        t = (da[hit] / (da[hit] - db[hit]))[:, None]
        out.append(v[tris[hit, a]] * (1 - t) + v[tris[hit, b]] * t)
    return np.vstack(out)


def loops(v, tris, z):
    """The closed outlines of a horizontal cut, as a list of point sets. Two limbs that are apart give two of them."""
    d = v[:, 2] - z
    s = d[tris] > 0
    t = tris[s.any(axis=1) & ~s.all(axis=1)]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    face = np.tile(np.arange(len(t)), 3)
    hit = (d[e[:, 0]] > 0) != (d[e[:, 1]] > 0)
    e, face = e[hit], face[hit]
    e, i = np.unique(e, axis=0, return_inverse=True)
    i = i.ravel()
    order = np.argsort(face, kind="stable")
    pair = i[order].reshape(-1, 2)                              # each cut triangle joins two cut edges
    label = parts(pair, len(e))
    n = label.max() + 1 if len(label) else 0
    w = (d[e[:, 0]] / (d[e[:, 0]] - d[e[:, 1]]))[:, None]
    p = v[e[:, 0]] * (1 - w) + v[e[:, 1]] * w
    return [p[label == k, :2] for k in range(n)]


def hull(p):
    """Convex hull of 2D points, counter-clockwise."""
    p = np.unique(np.round(p, 6), axis=0)
    if len(p) < 3:
        return p
    def half(points):
        h = []
        for q in points:
            while len(h) > 1 and ((h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                                  - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h
    lower, upper = half(p), half(p[::-1])
    return np.array(lower[:-1] + upper[:-1])


def girth(p2):
    h = hull(p2)
    return float(np.linalg.norm(np.roll(h, -1, axis=0) - h, axis=1).sum()) if len(h) > 2 else 0.0


def back_arc(p2):
    """Length of the hull behind the line through its leftmost and rightmost points (y is toward the back)."""
    h = hull(p2)
    i, j = h[:, 0].argmin(), h[:, 0].argmax()
    y_side = 0.5 * (h[i, 1] + h[j, 1])
    seg = np.roll(h, -1, axis=0) - h
    mid = 0.5 * (np.roll(h, -1, axis=0) + h)
    return float(np.linalg.norm(seg[mid[:, 1] > y_side], axis=1).sum())


def measure(person):
    v, j = person.pose("dress")
    J = person.J
    tris = person.tris[person.skin[person.tris].all(axis=1)]
    part = person.part
    of = lambda name: tris[(part[tris] == PARTS.index(name)).all(axis=1)]
    trunk = tris[np.isin(part[tris], [PARTS.index("torso"), PARTS.index("left_leg"), PARTS.index("right_leg")]).all(axis=1)]
    up = np.array([0.0, 0.0, 1.0])
    level = lambda z, t=trunk: cut(v, t, np.array([0, 0, z]), up)[:, :2]
    height = float(v[:, 2].max() - v[:, 2].min())
    z_hip_joint, z_neck, z_arm = j[J["hips"], 2], j[J["neck"], 2], j[J["left_arm"], 2]
    z_knee = j[J["left_knee"], 2]

    # crotch: the highest level at which the two legs are cut as separate outlines
    z_crotch = z_knee
    for z in np.arange(z_hip_joint + 0.04, z_knee, -0.002):
        if not any(p[:, 0].min() < -0.03 and p[:, 0].max() > 0.03 for p in loops(v, trunk, z)):
            z_crotch = z
            break
    # seat: where the buttocks reach furthest back, between crotch and hip joint + 8 cm; hips are measured there
    zs = np.arange(z_crotch + 0.01, z_hip_joint + 0.10, 0.004)
    z_hips = zs[int(np.argmax([level(z)[:, 1].max() for z in zs]))]
    hips_cut = level(z_hips)
    hips = girth(hips_cut)
    # waist: the smallest girth in the band where waists are (0.585 to 0.655 of the height)
    zs = np.arange(max(z_hips + 0.08, 0.585 * height), 0.655 * height, 0.004)
    g = [girth(level(z)) for z in zs]
    z_waist = zs[int(np.argmin(g))]
    waist_cut = level(z_waist)
    waist = float(min(g))
    # armpit: the highest level at which the left arm is an outline of its own
    z_armpit = z_arm - 0.12
    for z in np.arange(z_arm + 0.02, z_arm - 0.25, -0.002):
        ls = loops(v, tris, z)
        if ls and max(ls, key=lambda p: p[:, 0].max())[:, 0].min() > 0.0:
            z_armpit = z
            break
    # bust: the chest reaches furthest forward (-y), in the 10 cm below the armpit
    torso = of("torso")
    zs = np.arange(z_armpit - 0.10, z_armpit + 0.005, 0.004)
    z_bust = zs[int(np.argmin([level(z, torso)[:, 1].min() for z in zs]))]
    bust_cut = level(z_bust, torso)
    bust = girth(bust_cut)
    left = bust_cut[(bust_cut[:, 0] > 0.07) & (bust_cut[:, 0] < 0.13)]
    bust_point = np.array([*left[left[:, 1].argmin()], z_bust])
    # Stay on the ribs. On a short torso the old 12 cm search reached the waist
    # and found the same hollow twice, sometimes a sample lower the second time.
    span = z_bust - z_waist
    zs = np.arange(z_bust - min(0.12, 2 * span / 3), z_bust - min(0.03, span / 3), 0.004)
    gu = [girth(level(z, torso)) for z in zs]
    z_under = zs[int(np.argmin(gu))]
    underbust = float(min(gu))
    # shoulder point: on top of the shoulder joint. Neck point: going down the side of the neck from its narrowest
    # level, the place where the outline turns out further than 45 degrees, there the neck becomes the shoulder
    x_sh = j[J["left_arm"], 0]
    near = v[np.unique(tris)]
    z_sh = near[np.abs(near[:, 0] - x_sh) < 0.006, 2].max()
    zs = np.arange(z_sh + 0.004, z_sh + 0.17, 0.003)
    side = np.array([max(p[:, 0].max() for p in loops(v, tris, z)) for z in zs])
    side = np.convolve(np.pad(side, 1, mode="edge"), np.ones(3) / 3, "valid")
    k = int(np.argmin(np.where(zs < z_sh + 0.14, side, 9)))
    while k > 1 and side[k - 1] - side[k] < zs[k] - zs[k - 1]:
        k -= 1
    x_neck, z_neckpt = float(side[k]), float(zs[k])
    ring_ = np.vstack(loops(v, tris, z_neckpt))
    y_neck = float(ring_[ring_[:, 0] > 0.9 * x_neck, 1].mean())
    neck_point = np.array([x_neck, y_neck, z_neckpt])
    # limbs
    arm = j[J["left_arm"]], j[J["left_elbow"]], j[J["left_hand"]]
    arm_length = float(np.linalg.norm(arm[1] - arm[0]) + np.linalg.norm(arm[2] - arm[1]))
    fore = (arm[2] - arm[1]) / np.linalg.norm(arm[2] - arm[1])
    larm = of("left_arm")
    def ring(point, normal, t):
        p = cut(v, t, point, normal)
        p = p[np.linalg.norm(p - point, axis=1) < 0.12]
        a = np.cross(normal, [0, 1.0, 0]); a /= np.linalg.norm(a)
        b = np.cross(normal, a)
        return girth(np.c_[(p - point) @ a, (p - point) @ b])
    wrist = min(ring(arm[2] - fore * s, fore, larm) for s in (0.0, 0.01, 0.02, 0.03))
    upper = (arm[1] - arm[0]) / np.linalg.norm(arm[1] - arm[0])
    bicep = ring(arm[0] + upper * 0.45 * np.linalg.norm(arm[1] - arm[0]), upper, larm)
    lleg = of("left_leg")
    leg_circ = girth(level(z_crotch - 0.02, tris[(v[tris][:, :, 0] > 0).all(axis=1) & np.isin(part[tris], [0, 3]).all(axis=1)]))
    ankle_z = j[J["left_foot"], 2]
    ankle = min(girth(level(z, lleg)) for z in np.arange(ankle_z, ankle_z + 0.08, 0.005))
    knee = girth(level(z_knee, lleg))
    seat = hips_cut[hips_cut[:, 0] > 0.02]
    bum = seat[seat[:, 1].argmax()]
    front_waist = waist_cut[np.abs(waist_cut[:, 0] - bust_point[0]) < 0.01]
    front_waist = np.array([bust_point[0], front_waist[:, 1].min() if len(front_waist) else waist_cut[:, 1].min(), z_waist])
    half_w = lambda c: 0.5 * (c[:, 0].max() - c[:, 0].min())
    # Finish one tape step below the bust. Otherwise the last sample comes
    # and goes as the waist moves by a millimetre on a steep chest.
    zs = np.arange(z_waist - 0.04, z_bust - 0.01, 0.01)
    belly = max(girth(level(z, torso)) for z in [*zs, z_bust - 0.01])
    cm = 100.0
    out = {
        "height": height * cm,
        "head_l": (v[:, 2].max() - z_neckpt) * cm,
        "neck_w": 2 * x_neck * cm,
        "shoulder_w": 2 * x_sh * cm,
        "shoulder_incl": float(np.degrees(np.arctan2(z_neckpt - z_sh, x_sh - x_neck))),
        "armscye_depth": (z_sh - z_armpit) * cm,
        "arm_length": arm_length * cm,
        "arm_pose_angle": float(np.degrees(np.arctan2(arm[0][2] - arm[2][2], arm[2][0] - arm[0][0]))),
        "wrist": wrist * cm,
        "bust": bust * cm,
        "underbust": underbust * cm,
        "bust_points": 2 * bust_point[0] * cm,
        "bust_line": float(np.linalg.norm(bust_point - neck_point)) * cm,
        "vert_bust_line": (z_neckpt - z_bust) * cm,
        "waist_over_bust_line": float(np.linalg.norm(bust_point - neck_point) + np.linalg.norm(front_waist - bust_point)) * cm,
        "back_width": back_arc(bust_cut) * cm,
        "waist": waist * cm,
        "waist_line": (z_neckpt - z_waist) * cm,
        "waist_back_width": back_arc(waist_cut) * cm,
        "hips": hips * cm,
        "hips_line": (z_waist - z_hips) * cm,
        "hip_back_width": back_arc(hips_cut) * cm,
        "hip_inclination": float(np.degrees(np.arctan2(half_w(hips_cut) - half_w(waist_cut), z_waist - z_hips))),
        "bum_points": 2 * bum[0] * cm,
        "crotch_hip_diff": (z_hips - z_crotch) * cm,
        "leg_circ": leg_circ * cm,
        # not in GarmentCode's 26, needed to cut sleeves and legs
        "_bicep": bicep * cm, "_knee": knee * cm, "_ankle": ankle * cm,
        "_belly": belly * cm, "_inseam": (z_crotch - ankle_z) * cm, "_crotch_height": z_crotch * cm,
    }
    out = {k: round(float(x), 2) for k, x in out.items()}
    out["_levels"] = {k: round(float(x), 4) for k, x in dict(
        crotch=z_crotch, hips=z_hips, waist=z_waist, underbust=z_under, bust=z_bust, armpit=z_armpit, shoulder=z_sh,
        neck=z_neckpt, knee=z_knee, ankle=ankle_z, x_shoulder=x_sh, x_neck=x_neck, y_neck=y_neck).items()}
    return out


# plausible adult ranges (cm, degrees), wide: men and women, 1st to 99th percentile of surveys such as ANSUR II
RANGES = {"height": (148, 198), "head_l": (20, 32), "neck_w": (10, 24), "shoulder_w": (31, 46), "shoulder_incl": (10, 32),
          "armscye_depth": (9, 20), "arm_length": (47, 66), "wrist": (13, 20), "bust": (75, 130), "underbust": (65, 120),
          "bust_points": (14, 26), "vert_bust_line": (15, 30), "waist": (58, 120), "waist_line": (30, 48), "hips": (80, 130),
          "hips_line": (14, 30), "crotch_hip_diff": (4, 14), "leg_circ": (45, 75), "_bicep": (22, 42), "_knee": (30, 46),
          "_ankle": (18, 30), "_inseam": (60, 92)}


def check(m):
    return {k: (m[k], lo, hi) for k, (lo, hi) in RANGES.items() if not lo <= m[k] <= hi}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--spread", type=float, default=0.8)
    ap.add_argument("--out")
    a = ap.parse_args()
    m = measure(Person(a.seed, a.spread, deform=False))
    bad = check(m)
    print(json.dumps(m, indent=1))
    print("outside the normal range:", bad or "none")
    if a.out:
        with open(a.out, "w") as f:
            f.write("body:\n" + "".join(f"  {k}: {x}\n" for k, x in sorted(m.items()) if not k.startswith("_")))
