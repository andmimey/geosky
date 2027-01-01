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

from .deform import Deformer
from .surface import unit, vertex_normals

FINGERS = ("index", "middle", "ring", "pinky")
#: Degrees at the knuckle, the middle and the last joint, and the angle from the middle finger seen from the back of the hand.
BEND = {"left": {"index": (16, 24, 11, 4), "middle": (22, 30, 14, 0), "ring": (27, 33, 15, -3), "pinky": (30, 31, 15, -8)},
        "right": {"index": (20, 27, 12, 3), "middle": (25, 34, 15, 0), "ring": (29, 36, 16, -3), "pinky": (34, 34, 16, -9)}}
#: Degrees added to the model's own thumb, which stands off the palm: back to the side of the index finger at most (it stops ``THUMB_ROOM``
#: meters from the fingers, which are not equally thick on everyone), then its two joints bent.
THUMB = {"left": (20, 12, 16), "right": (21, 14, 20)}
THUMB_ROOM = 0.002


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


def _world(model, identity, amount, pronate, thumbs):
    """The turns of the hand joints about the axes of the world, each on top of its parent's. ``thumbs`` is how many degrees the left
    and the right thumb go back to the hand (``_thumbs``)."""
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
        d, (base, one, two) = bones("thumb"), np.radians([thumbs[k], *THUMB[side][1:]]) * [1.0, amount, amount]
        bend = unit(np.cross(d[1], 0.35 * palm - thumb))                                 # the thumb closes across the palm
        w[J[f"{side}_hand_thumb_1"]] = unit(np.cross(d[0], -palm - 0.6 * thumb)) * base
        w[J[f"{side}_hand_thumb_2"]], w[J[f"{side}_hand_thumb_3"]] = bend * one, bend * two
        arm = unit(joints[J[f"{side}_hand"]] - joints[J[f"{side}_elbow"]])
        w[J[f"{side}_hand"]] = arm * np.radians(pronate[k]) * (1 if side == "left" else -1)
    return w


def relaxed(model, identity=None, amount: float = 1.0, pronate=(0.0, 0.0)) -> np.ndarray:
    """Rotations (64, 3) for ``Model``: the hands only. ``amount`` 0 is the model's own hand, 1 a relaxed one, 1.6 half closed.
    The fingers do not know of each other, so a tight fist is out of reach. ``pronate`` turns the left and right hand about the
    forearm, in degrees: thumb toward the body, palm to the back. The model spreads that turn along the forearm, a quarter at a
    time, so the wrist keeps its width."""
    return np.einsum("jnm,jn->jm", model.orient, _world(model, identity, amount, pronate, _thumbs(model, identity, amount)))


def _thumb_room(model, vertices, side) -> float:
    """The smallest distance of a thumb from the index and middle finger, in meters. Below 0 it is inside."""
    segment = model.control[model.w_idx[:, 0]]
    part = lambda *names: np.flatnonzero(np.isin(segment, [i for n, i in model.J.items() if n in [f"{side}_hand_{x}" for x in names]]))
    v, n = np.asarray(vertices, float), vertex_normals(vertices, model.quads)
    a, b = v[part("thumb_2", "thumb_3")], part(*(f"{f}_{i}" for f in ("index", "middle") for i in (1, 2, 3)))
    near = b[((a[:, None] - v[b][None]) ** 2).sum(2).argmin(1)]
    return float(((a - v[near]) * n[near]).sum(1).min())


def _thumbs(model, identity, amount) -> list:
    """How far each thumb can go back to the side of the hand, in degrees, before it touches a finger."""
    turn = np.array([THUMB[side][0] for side in ("left", "right")], float) * max(1.0 - abs(amount - 1.0), 0.0)
    while True:
        world = _world(model, identity, amount, (0.0, 0.0), turn)
        v = model(identity, None, np.einsum("jnm,jn->jm", model.orient, world))[0]
        close = np.array([_thumb_room(model, v, side) < THUMB_ROOM for side in ("left", "right")])
        if not (close & (turn > 0)).any():
            return list(turn)
        turn[close] = np.maximum(turn[close] - 1.5, 0.0)


def _rooms(model, vertices) -> list:
    """The smallest distance of the left and of the right arm from the trunk or the legs, in meters. Below 0 it is inside."""
    segment = model.control[model.w_idx[:, 0]]
    part = lambda *names: np.isin(segment, [i for n, i in model.J.items() if any(x in n for x in names)])
    arms, trunk = part("_hand", "_elbow"), part("hips", "spine", "_leg")
    v, n = np.asarray(vertices, float), vertex_normals(vertices, model.quads)
    left, rooms = model.template[:, 0] > 0, []
    for side in (left, ~left):
        rooms.append(0.05)                                                               # farther does not matter
        a, b = v[arms & side][::3], np.flatnonzero(trunk & side)
        b = b[((v[b] > a.min(0) - 0.05) & (v[b] < a.max(0) + 0.05)).all(1)]
        if not len(b):
            continue
        for some in np.array_split(a, len(a) // 300 + 1):
            near = b[((some[:, None] - v[b][None]) ** 2).sum(2).argmin(1)]
            rooms[-1] = min(rooms[-1], float(((some - v[near]) * n[near]).sum(1).min()))
    return rooms


def _room(model, vertices) -> float:
    return min(_rooms(model, vertices))


def _frame_of(along, front):
    """A bone's frame, for a hinge that opens to the front: along, across, and the third."""
    along = unit(along)
    across = unit(np.cross(along, front))
    return np.stack([along, across, np.cross(along, across)], 1)


def _soles(model, vertices, joints) -> dict:
    """Of the unposed left and right foot: how far the heel is higher than the ball, as an angle, and how high the ankle is over a level sole.
    The model's bodies stand on heels or toes by up to a centimeter."""
    segment, soles = model.control[model.w_idx[:, 0]], {}
    for side in ("left", "right"):
        p = np.asarray(vertices, float)[np.isin(segment, [model.J[f"{side}_foot"], model.J[f"{side}_toe_base"]])] - joints[model.J[f"{side}_foot"]]
        tilt = 0.0
        for _ in range(3):                                                               # the lowest points change a little as it turns
            q = p @ _matrix([1.0, 0.0, 0.0], tilt).T
            low = [q[k][q[k, 2].argmin()] for k in (q[:, 1] > np.quantile(q[:, 1], 0.85), q[:, 1] < np.quantile(q[:, 1], 0.15))]
            tilt -= np.arctan2(low[0][2] - low[1][2], low[0][1] - low[1][1])
        soles[side] = tilt, -float((p @ _matrix([1.0, 0.0, 0.0], tilt).T)[:, 2].min())
    return soles


def _stance(model, joints, soles, weight, feet, much=1.0):
    """A person who stands on one leg and rests the other (contrapposto): turns about the axes of the world for hips, spine, neck
    and legs, each on top of its parent's. ``feet`` is half the distance between the ankles, in meters, and ``much`` how far hips and chest tilt.

    ``soles`` is from ``_soles``. The hip over the standing leg goes up and out, the other knee bends for it, the chest leans back over the standing foot and
    the head stays level. The legs are solved from where the feet are, so both soles lie flat."""
    J, s = model.J, 1.0 if weight == "left" else -1.0
    turn = lambda *degrees: _matrix([0.0, 0.0, 1.0], np.radians(degrees[1])) @ _matrix([0.0, 1.0, 0.0], np.radians(degrees[0]))
    hips, chest, head = (turn(much * a * s, much * b * s) for a, b in ((-5.0, 5.0), (3.0, -4.0), (0.5, 2.0)))
    w = np.zeros((model.nj, 3))
    w[J["hips"]] = _vector(hips)
    for n in ("spine_1", "spine_2", "spine_3"):
        w[J[n]] = _vector(hips.T @ chest) / 3
    for n in ("neck", "head"):
        w[J[n]] = _vector(chest.T @ head) / 2
    root, floor = joints[J["hips"]], None
    for side, k in ((weight, s), ({"left": "right", "right": "left"}[weight], -s)):
        hip, knee, ankle = (joints[J[f"{side}_{n}"]] for n in ("leg", "knee", "foot"))
        at = root + hips @ (hip - root)
        long, short = np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee)
        rests = floor is not None
        foot = turn(0.0, k * (9.0 if rests else -2.0))
        goal = np.array([k * feet - 0.55 * s * feet, ankle[1] - hip[1] + at[1] - (0.05 if rests else 0.0), 0.0])
        if not rests:                                                                    # this leg is as straight as in the unposed body
            reach = np.linalg.norm(ankle - hip)
            floor = at[2] - np.sqrt(reach ** 2 - ((goal - at)[:2] ** 2).sum()) - soles[side][1]
        goal[2] = floor + soles[side][1]
        way = goal - at
        reach = min(np.linalg.norm(way), 0.9995 * (long + short))
        front = foot @ [0.0, -1.0, 0.0]
        bend = np.arccos(np.clip((long ** 2 + reach ** 2 - short ** 2) / (2 * long * reach), -1, 1))
        across = unit(np.cross(unit(way), front))
        thigh = _matrix(across, bend) @ unit(way)
        shin = unit(at + reach * unit(way) - at - long * thigh)
        up = _frame_of(thigh, front) @ _frame_of(knee - hip, [0.0, -1.0, 0.0]).T
        low = _frame_of(shin, front) @ _frame_of(ankle - knee, [0.0, -1.0, 0.0]).T
        w[J[f"{side}_leg"]], w[J[f"{side}_knee"]], w[J[f"{side}_foot"]] = _vector(hips.T @ up), _vector(up.T @ low), _vector(low.T @ foot @ _matrix([1.0, 0.0, 0.0], soles[side][0]))
    return w


def _legs_touch(model, vertices) -> float:
    """How far the thighs reach into each other, in meters."""
    segment = model.control[model.w_idx[:, 0]]
    v, deep = np.asarray(vertices, float), 0.0
    left, right = (v[np.isin(segment, [model.J[f"{s}_leg"], model.J[f"{s}_knee"]])] for s in ("left", "right"))
    for z in np.arange(max(left[:, 2].min(), right[:, 2].min()), min(left[:, 2].max(), right[:, 2].max()) - 0.10, 0.02):
        a, b = left[abs(left[:, 2] - z) < 0.012], right[abs(right[:, 2] - z) < 0.012]
        if len(a) and len(b):
            deep = max(deep, b[:, 0].max() - a[:, 0].min())
    return deep


#: degrees people hold the chin lower than the body has it at rest, where the line from the ear canal to the lower rim of the eye rises by about 9
NOD = 5.0
#: Bring the shoulders forward over the hips and the head back over the shoulders. The turns in degrees add to zero so the face keeps its slope.
UPRIGHT = (("spine_1", 4.0), ("neck", -11.0), ("head", 7.0))


def standing(model, identity=None, amount: float = 1.0, down: float = 44.0, elbow: float = 12.0, forward=(0.0, 0.0),
             room: float = 0.006, weight: str | None = None, nod: float = NOD) -> np.ndarray:
    """Rotations for a person who stands with the arms down, thumbs forward and palms to the thighs. ``down`` is how many degrees
    the arms are lowered from the model's own pose; they stop ``room`` meters from the hips (more for thick clothes). ``elbow`` is how
    far the elbows are bent, and ``forward`` turns the left and right palm from the thigh to the front, in degrees: 90 shows it to
    someone standing there. ``weight`` "left" or "right" puts the weight on that leg, as people stand who wait: the other knee gives, hips
    and shoulders lean against each other, and the feet come as close as the thighs let them. None is straight and even, feet apart.
    ``nod`` lowers the chin by so many degrees, half in the neck and half in the head; 0 leaves the head as the body has it."""
    if weight not in (None, "left", "right"):
        raise ValueError(f'weight is "left", "right" or None, not {weight!r}')
    body = Deformer(model, identity, mush=0, contact=False)
    unposed, joints = model(identity)
    joints, soles = np.asarray(joints, float), _soles(model, unposed, joints)
    stance = np.zeros((model.nj, 3))
    if weight:
        for feet in np.arange(0.085, 0.16, 0.01):
            stance = _stance(model, joints, soles, weight, feet)
            if _legs_touch(model, body(np.einsum("jnm,jn->jm", model.orient, stance))[0]) < 0.001:
                break
    for name in ("neck", "head"):
        stance[model.J[name], 0] += np.radians(nod) / 2
    for name, degrees in UPRIGHT:
        stance[model.J[name], 0] += np.radians(degrees)
    lower, thumbs = np.array([down, down], float), _thumbs(model, identity, amount)
    while True:
        turns = _hang(model, identity, amount, lower, elbow, forward, thumbs, stance)
        close = np.array(_rooms(model, body(turns)[0])) <= room
        if not (close & (lower > 0)).any():
            return turns
        lower[close] -= 2.0


def _hang(model, identity, amount, down, elbow, forward, thumbs=(0.0, 0.0), stance=0.0):
    lower = np.broadcast_to(down, 2)                                                     # degrees, left and right
    J = model.J
    arms = np.zeros((model.nj, 3))
    for side, s, down in (("left", 1, lower[0]), ("right", -1, lower[1])):
        arms[J[f"{side}_arm"]] = [0, s * np.radians(down), 0]
        arms[J[f"{side}_elbow"]] = [-np.radians(elbow), 0, 0]
    arms += stance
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
    return turns(arms + _world(model, identity, amount, pronate, thumbs))
