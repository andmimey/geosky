"""What GNM's average body is off by, below the collar.

72 people drawn from the survey (``population``: ANSUR II, women and men, body mass index 20 to 30) were built and measured with a tape. All of them,
whatever sex and weight, came out alike: hips some 29 mm too broad, waist and seat 25 to 29 mm too deep, calves 34 mm too thin around. In people
from ``traits`` the hips are off as much, depth and calves by half of that or less. So it is the model's average that is off, and ``settle`` moves
it once, for everybody and for every level of ``lod``, by as much as they have in common; ``population`` fits the rest to its survey. What makes
somebody slim or heavy comes on top as before. Head, neck, chest, hands and feet stay as published. The arms narrow at the elbows.

How much is fitted to the survey; the places, and which side of a calf is full, are set by eye after anatomy."""
import numpy as np

#: name: millimeters at the middle of the place. Trunk: height as a share of the stature, and the reach up and down.
TRUNK = {
    "hips": ("side", 0.500, 0.050, -15.0),
    "waist": ("side", 0.603, 0.040, -6.0),
    "belly": ("front", 0.560, 0.045, -11.0),
    "seat": ("back", 0.505, 0.045, -13.0),
    "loin": ("back", 0.603, 0.040, -3.0),
    "hip_corners": ("corner", 0.495, 0.055, 9.0),                               # between side and back or front: people are squarer there
    "waist_corners": ("corner", 0.600, 0.045, 6.0),
}
#: calf: share of the way from knee to ankle, reach up and down, degrees from the back towards the inner side, reach around, millimeters
CALF = {
    "calf": (0.30, 0.150, 30.0, 62.0, 5.5),
    "calf_outside": (0.27, 0.120, -60.0, 45.0, 1.5),
    "ankle": (0.88, 0.120, 0.0, 90.0, 1.5),
}
#: knee: share of the way from the knee, below 0 up the thigh and above 0 down the shin, reach, degrees as for the calf, reach around, millimeters.
#: GNM's knee is as wide as its calf, so the leg looks like a column from there down.
KNEE = {
    "knee_inside": (0.02, 0.105, 90.0, 42.0, -6.0),
    "knee_outside": (0.01, 0.105, -90.0, 42.0, -5.0),
    "kneecap": (-0.01, 0.050, 180.0, 32.0, 2.0),
    "above_knee_inside": (-0.17, 0.070, 140.0, 32.0, 2.0),
    "knee_hollow": (0.02, 0.060, 0.0, 35.0, -2.0),
}

#: arm: share of the way from shoulder to elbow, above 1 down the forearm by the same measure, reach along, degrees around (0 outside, 90 in front,
#: 180 inside, 270 behind), reach around, millimeters. GNM's arm is as wide at the elbow as in its middle when seen from the front, and flat there from the side.
ARM = {
    "below_shoulder": (0.27, 0.11, 0.0, 50.0, -4.5),                              # else a sleeve looks padded
    "arm_front": (0.55, 0.15, 90.0, 45.0, 0.25),
    "arm_back": (0.45, 0.16, 270.0, 45.0, 0.25),
    "elbow_outside": (1.00, 0.11, 0.0, 45.0, -7.2),
    "elbow_inside": (1.00, 0.11, 180.0, 45.0, -7.2),
    "elbow_front": (0.98, 0.13, 90.0, 40.0, 2.0),
    "elbow_back": (0.97, 0.11, 270.0, 40.0, 3.0),
    "forearm": (1.22, 0.10, 0.0, 60.0, 2.6),
}


def _bell(x):
    return np.exp(-0.5 * x * x)


def settle(template, joints, joint_names, control, w_idx, w_val, amounts=None) -> np.ndarray:
    """The average body's vertices (V, 3), put right. All arguments are GNM's own arrays; ``amounts`` replaces millimeters by name."""
    amounts = amounts or {}
    v, at = np.array(template, float), {str(n): i for i, n in enumerate(joint_names)}
    out = v.copy()
    j = np.asarray(joints, float)
    # how much each vertex belongs to trunk and legs: away from arms and hands, which hang beside the hips
    names = np.array([str(n) for n in joint_names])[np.asarray(control)]
    mine = lambda *parts: (np.asarray(w_val) * np.isin(names, parts)[np.asarray(w_idx)]).sum(1)
    body = mine("hips", "spine_1", "spine_2", "spine_3", "left_leg", "right_leg")
    low, tall = v[:, 2].min(), np.ptp(v[:, 2])
    share = (v[:, 2] - low) / tall
    trunk = (body > 0.5) & (share > 0.36) & (share < 0.80)
    grid = np.arange(0.36, 0.80, 0.008)
    reach = {k: np.array([f(v[trunk & (np.abs(share - g) < 0.008)]) for g in grid]) for k, f in (
        ("side", lambda p: np.abs(p[:, 0]).max()), ("front", lambda p: p[:, 1].min()), ("back", lambda p: p[:, 1].max()))}
    soft = np.ones(5) / 5
    reach = {k: np.convolve(np.pad(x, 2, mode="edge"), soft, "valid") for k, x in reach.items()}
    far = {k: np.interp(share, grid, x) for k, x in reach.items()}
    middle, half = 0.5 * (far["front"] + far["back"]), 0.5 * (far["back"] - far["front"])
    aside, behind = v[:, 0] / far["side"], (v[:, 1] - middle) / half
    for name, (where, height, wide, mm) in TRUNK.items():
        push = 0.001 * amounts.get(name, mm) * _bell((share - height) / wide) * np.clip(body, 0, 1) * np.clip((0.76 - share) / 0.04, 0, 1)
        if where == "side":
            out[:, 0] += push * np.clip(np.abs(aside), 0, 1) ** 2 * np.sign(aside)
        elif where == "corner":
            push = push * np.clip(2.0 * np.abs(aside * behind), 0, 1) ** 2 * 0.7071
            out[:, 0] += push * np.sign(aside)
            out[:, 1] += push * np.sign(behind)
        else:
            sign = -1.0 if where == "front" else 1.0
            out[:, 1] += push * np.clip(sign * behind, 0, 1) ** 2 * sign
    for side, s in (("left", 1.0), ("right", -1.0)):
        knee, ankle = j[at[side + "_knee"]], j[at[side + "_foot"]]
        length = np.linalg.norm(ankle - knee)
        along = (ankle - knee) / length
        r = v - knee
        f = r @ along / length
        away = r - np.outer(r @ along, along)
        size = np.maximum(np.linalg.norm(away, axis=1), 1e-6)
        turn = np.degrees(np.arctan2(-s * away[:, 0], away[:, 1]))               # 0 behind, 90 on the inner side
        leg = np.clip(mine(side + "_leg", side + "_knee"), 0, 1) * (size < 0.12)
        for name, (where, wide, to, around, mm) in CALF.items():
            apart = (turn - to + 180.0) % 360.0 - 180.0
            push = 0.001 * amounts.get(name, mm) * _bell((f - where) / wide) * _bell(apart / around) * leg
            out += (push / size)[:, None] * away
        hip = j[at[side + "_leg"]]
        up = (hip - knee) / np.linalg.norm(hip - knee)
        above = r @ up > 0
        g = np.where(above, -(r @ up) / np.linalg.norm(hip - knee), f)
        away = np.where(above[:, None], r - np.outer(r @ up, up), away)
        size = np.maximum(np.linalg.norm(away, axis=1), 1e-6)
        turn = np.degrees(np.arctan2(-s * away[:, 0], away[:, 1]))
        leg = np.clip(mine(side + "_leg", side + "_knee"), 0, 1) * (size < 0.12)
        for name, (where, wide, to, around, mm) in KNEE.items():
            apart = (turn - to + 180.0) % 360.0 - 180.0
            push = 0.001 * amounts.get(name, mm) * _bell((g - where) / wide) * _bell(apart / around) * leg
            out += (push / size)[:, None] * away
        shoulder, elbow, hand = (j[at[side + n]] for n in ("_arm", "_elbow", "_hand"))
        length = np.linalg.norm(elbow - shoulder)
        down, fore = (elbow - shoulder) / length, (hand - elbow) / np.linalg.norm(hand - elbow)
        r = v - elbow
        middle = (down + fore) / np.linalg.norm(down + fore)
        past = np.clip(r @ middle / 0.04, -1, 1)[:, None]
        line = 0.5 * (1 - past) * down + 0.5 * (1 + past) * fore                 # turns from one bone to the other within 4 cm of the elbow
        line /= np.linalg.norm(line, axis=1)[:, None]
        long = (r * line).sum(1)
        f, away = 1.0 + long / length, r - long[:, None] * line
        size = np.maximum(np.linalg.norm(away, axis=1), 1e-6)
        outer = np.array([s, 0.0, 0.0]) - line * (s * line[:, :1])
        outer /= np.linalg.norm(outer, axis=1)[:, None]
        front = s * np.cross(line, outer)
        turn = np.degrees(np.arctan2((away * front).sum(1), (away * outer).sum(1)))
        arm = np.clip(mine(side + "_arm", side + "_elbow"), 0, 1) * (size < 0.10)
        for name, (where, wide, to, around, mm) in ARM.items():
            apart = (turn - to + 180.0) % 360.0 - 180.0
            push = 0.001 * amounts.get(name, mm) * _bell((f - where) / wide) * _bell(apart / around) * arm
            out += (push / size)[:, None] * away
    return out.astype(np.asarray(template).dtype)
