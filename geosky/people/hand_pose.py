"""How hands hang: a relaxed hand, a half closed one, and a person standing with the arms down. NumPy only.

    from geosky.people import hand_pose
    rotations = hand_pose.standing(model, identity)             # arms down, palms to the thighs, fingers a little bent
    vertices, joints = model(identity, None, rotations)
    rotations = hand_pose.relaxed(model, identity) + arms       # only the hands, with arms from elsewhere

Angles are those a doctor would measure: how far a joint is bent toward the palm in all. The model's own fingers are bent a
little already, and are turned only the rest of the way. Fingers hang closer together than in the model and curl more toward the
little finger; left and right differ by a few degrees, as hands do.
"""

from __future__ import annotations

import numpy as np

from .surface import unit, vertex_normals

FINGERS = ("index", "middle", "ring", "pinky")
#: Degrees at the knuckle, the middle and the last joint, and the angle from the middle finger seen from the back of the hand.
BEND = {"left": {"index": (16, 24, 11, 4), "middle": (22, 30, 14, 0), "ring": (27, 33, 15, -3), "pinky": (30, 31, 15, -8)},
        "right": {"index": (20, 27, 12, 3), "middle": (25, 34, 15, 0), "ring": (29, 36, 16, -3), "pinky": (34, 34, 16, -9)}}
#: Degrees added to the model's own thumb: toward the palm, then its two joints.
THUMB = {"left": (20, 12, 16), "right": (23, 14, 20)}


def frame(joints, J, side):
    """Unit vectors of a hand: along (wrist to middle knuckle), out of the palm, and toward the side of the thumb."""
    p = lambda name: np.asarray(joints[J[f"{side}_hand{name}"]], float)
    along = unit(p("_middle_1") - p(""))
    across = p("_index_1") - p("_pinky_1")
    thumb = unit(across - along * (across @ along))
    palm = np.cross(along, thumb) if side == "left" else np.cross(thumb, along)
    return along, palm, thumb


def _matrix(axis, a):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _vector(R):
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    return np.zeros(3) if a < 1e-9 else a / (2 * np.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _world(model, identity, amount, pronate):
    """The turns of the hand joints about the axes of the world, each on top of its parent's."""
    J, joints = model.J, np.asarray(model.shape(identity)[1], float)
    w = np.zeros((model.nj, 3))
    for k, side in enumerate(("left", "right")):
        along, palm, thumb = frame(joints, J, side)
        bones = lambda finger: [unit(joints[J[f"{side}_hand_{finger}_{i + 1}"]] - joints[J[f"{side}_hand_{finger}_{i}"]]) for i in (1, 2, 3)]
        for finger, (knuckle, middle, last, spread) in BEND[side].items():
            d = bones(finger)
            flat = unit(d[0] - palm * (d[0] @ palm))
            bend = unit(np.cross(flat, palm))                                            # a turn about this closes the hand
            own = [np.arctan2(d[0] @ palm, d[0] @ flat)] + [np.arctan2(np.cross(a, b) @ bend, a @ b) for a, b in zip(d, d[1:])]
            aside = np.arctan2(flat @ thumb, flat @ along)
            w[J[f"{side}_hand_{finger}_1"]] = _vector(_matrix(np.cross(along, thumb), (np.radians(spread) - aside) * min(amount, 1.0))
                                                      @ _matrix(bend, (np.radians(knuckle) - own[0]) * amount))
            w[J[f"{side}_hand_{finger}_2"]] = bend * (np.radians(middle) - own[1]) * amount
            w[J[f"{side}_hand_{finger}_3"]] = bend * (np.radians(last) - own[2]) * amount
        d, (base, one, two) = bones("thumb"), np.radians(THUMB[side]) * [min(amount, 1.0), amount, amount]
        bend = unit(np.cross(d[1], 0.35 * palm - thumb))                                 # the thumb closes across the palm
        w[J[f"{side}_hand_thumb_1"]] = unit(np.cross(d[0], palm - 0.6 * thumb)) * base
        w[J[f"{side}_hand_thumb_2"]], w[J[f"{side}_hand_thumb_3"]] = bend * one, bend * two
        arm = unit(joints[J[f"{side}_hand"]] - joints[J[f"{side}_elbow"]])
        w[J[f"{side}_hand"]] = arm * np.radians(pronate[k]) * (1 if side == "left" else -1)
    return w


def relaxed(model, identity=None, amount: float = 1.0, pronate=(0.0, 0.0)) -> np.ndarray:
    """Rotations (64, 3) for ``Model``: the hands only. ``amount`` 0 is the model's own hand, 1 a relaxed one, 1.6 half closed.
    The fingers do not know of each other, so a tight fist is out of reach. ``pronate`` turns the left and right hand about the
    forearm, in degrees: thumb toward the body, palm to the back. The model spreads that turn along the forearm, a quarter at a
    time, so the wrist keeps its width."""
    return np.einsum("jnm,jn->jm", model.orient, _world(model, identity, amount, pronate))


def _room(model, vertices) -> float:
    """The smallest distance between the arms and the trunk or the legs, in meters. Below 0 they are inside."""
    segment = model.control[model.w_idx[:, 0]]
    part = lambda *names: np.isin(segment, [i for n, i in model.J.items() if any(x in n for x in names)])
    arms, trunk = part("_hand", "_elbow"), part("hips", "spine", "_leg")
    v, n = np.asarray(vertices, float), vertex_normals(vertices, model.quads)
    least = 0.05                                                                         # farther does not matter
    for side in (v[:, 0] > 0, v[:, 0] < 0):
        a, b = v[arms & side][::3], np.flatnonzero(trunk & side)
        b = b[((v[b] > a.min(0) - 0.05) & (v[b] < a.max(0) + 0.05)).all(1)]
        if not len(b):
            continue
        for some in np.array_split(a, len(a) // 300 + 1):
            near = b[((some[:, None] - v[b][None]) ** 2).sum(2).argmin(1)]
            least = min(least, ((some - v[near]) * n[near]).sum(1).min())
    return float(least)


def standing(model, identity=None, amount: float = 1.0, down: float = 44.0, elbow: float = 12.0, forward=(0.0, 0.0),
             room: float = 0.006) -> np.ndarray:
    """Rotations for a person who stands with the arms down, thumbs forward and palms to the thighs. ``down`` is how many degrees
    the arms are lowered from the model's own pose; they stop ``room`` meters from the hips (more for thick clothes). ``elbow`` is how far the elbows are bent, and
    ``forward`` turns the left and right palm from the thigh to the front, in degrees: 90 shows it to someone standing there."""
    for lower in np.arange(down, 0.0, -2.0):
        turns = _hang(model, identity, amount, lower, elbow, forward)
        if _room(model, model(identity, None, turns)[0]) > room:
            break
    return turns


def _hang(model, identity, amount, down, elbow, forward):
    J = model.J
    arms = np.zeros((model.nj, 3))
    for side, s in (("left", 1), ("right", -1)):
        arms[J[f"{side}_arm"]] = [0, s * np.radians(down), 0]
        arms[J[f"{side}_elbow"]] = [-np.radians(elbow), 0, 0]
    joints = model.shape(identity)[1]
    turns = lambda w: np.einsum("jnm,jn->jm", model.orient, w)
    posed = model.transforms(joints, turns(arms))[2]
    pronate = []
    for side, s, extra in (("left", 1, forward[0]), ("right", -1, forward[1])):
        arm = unit(posed[J[f"{side}_hand"]] - posed[J[f"{side}_elbow"]])
        a, palm = np.radians(extra), frame(posed, J, side)[1]
        want = np.array([-s * np.cos(a), -np.sin(a), 0.0])
        palm, want = unit(palm - arm * (palm @ arm)), unit(want - arm * (want @ arm))
        pronate.append(s * np.degrees(np.arctan2(np.cross(palm, want) @ arm, palm @ want)))
    return turns(arms + _world(model, identity, amount, pronate))
