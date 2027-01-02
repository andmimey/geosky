"""How people hold themselves: named poses as data, and the feet, the seat and the hands brought to the ground they are on. NumPy only.

    from geosky.people import poses
    body = poses.Body(model, identity)                              # or a lod.LodModel, for one of a crowd
    rotations, shift = poses.solve(body, "walk", seed=4, ground=lambda x, y: 0.1 * x)
    vertices, joints = body(rotations, shift)

A pose in ``POSES`` is angles in degrees as a doctor would measure them, for level ground. ``solve`` varies them a little by ``seed``,
mirrors every second person, and then does what a pose cannot know: it bends the legs until the soles lie on the real ground, sets the
seat down on what is sat on, and puts resting hands where they rest. The person faces -y and stands at the origin; ``ground``
gives the height of the ground around them in meters.

To add a pose, add an entry. Its keys:

``lean``     trunk forward from the hips, ``bow`` how much rounder the back is on top of that
``legs``     left and right: ``hip`` and ``knee`` bent, ``foot`` toes up (below 0 the heel is up), ``toe`` toes bent up, ``out`` toes outward,
             ``on`` what touches the ground: "flat", "heel", "toe" or None. The first leg with "flat" carries the person
``arms``     left and right: ``swing`` forward and ``elbow`` bent for an arm that hangs, or ``rest`` for a hand that lies on something
``seat``     "ground" or "bench" for someone who sits, ``feet`` how far the heels are in front of the hips, as a share of the leg
``stance``   "one" for the weight on one leg (``hand_pose.standing``)
``gaze``     degrees the head is turned up
"""

from __future__ import annotations

import math

import numpy as np

from . import hand_pose

#: degrees by which one person holds the chin higher or lower than another
NOD_VARIES = 2.0
LEG = dict(hip=0, knee=4, foot=0, toe=0, out=8, on="flat")
#: a stride in six moments, the left foot on the ground: it lands, takes the weight, the other leg passes, reaches out, and the heel comes up
_WALK = [
    # carrying leg              other leg                                         its arm, the other arm (swing, elbow)
    ((27, 5, 16, 0, "heel"), (-13, 24, -38, 30, "toe"), (-22, 10), (20, 26)),
    ((23, 15, 0, 0, "flat"), (-7, 42, -52, 24, "toe"), (-18, 12), (16, 24)),
    ((14, 13, 0, 0, "flat"), (6, 62, -48, 0, None), (-10, 14), (9, 20)),
    ((3, 6, 0, 0, "flat"), (21, 56, -20, 0, None), (0, 15), (0, 16)),
    ((-7, 4, 0, 0, "flat"), (30, 34, 0, 0, None), (12, 20), (-12, 12)),
    ((-14, 7, -13, 13, "toe"), (30, 9, 12, 0, None), (19, 25), (-21, 10)),
]


def _cross(a, b):
    """Of two single vectors; many times faster than NumPy's, which is made for arrays of them."""
    a0, a1, a2 = a
    b0, b1, b2 = b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], float)


def unit(v):
    x, y, z = v
    return np.asarray(v, float) / max(math.sqrt(x * x + y * y + z * z), 1e-12)


def _turn(axis, a):
    """The matrix of a turn by ``a`` about a unit ``axis``."""
    x, y, z = map(float, axis)
    s, c = math.sin(a), 1.0 - math.cos(a)
    return np.array([[1 - c * (y * y + z * z), c * x * y - s * z, c * x * z + s * y], [c * x * y + s * z, 1 - c * (x * x + z * z), c * y * z - s * x],
                     [c * x * z - s * y, c * y * z + s * x, 1 - c * (x * x + y * y)]])


def _stride(carry, other, arm, far) -> dict:
    leg = lambda hip, knee, foot, toe, on: dict(hip=hip, knee=knee, foot=foot, toe=toe, out=5, on=on)

    def swinging(swing, elbow):
        if swing < 0:
            return dict(swing=swing, elbow=elbow)
        # The bent elbow already carries the wrist forward. Keep room for the curled fingers as they pass the thigh.
        return dict(swing=0.6 * swing, elbow=elbow - 0.15 * swing, inward=0.14, spread=max(0, 3 - swing / 4), drop=max(0, swing - 9))

    return {"lean": 3, "legs": (leg(*carry), leg(*other)), "arms": (swinging(*arm), swinging(*far)),
            "twist": 0.35 * arm[0], "gaze": -4}


HANG = dict(swing=2, elbow=13)
#: name: one pose, or a list of moments of which each person gets one
POSES = {
    "stand": {"stance": "one", "arms": (HANG, HANG)},
    "stand_even": {"legs": (LEG, LEG), "arms": (HANG, HANG)},
    "look_up": {"stance": "one", "lean": -4, "arms": (HANG, HANG), "gaze": 38},
    "hands_on_hips": {"stance": "one", "arms": (dict(rest="hip"), dict(rest="hip"))},
    "walk": [_stride(*moment) for moment in _WALK],
    "sit": {"seat": "bench", "lean": 6, "bow": 14, "feet": 0.50, "legs": (LEG, LEG), "arms": (dict(rest="thigh"), dict(rest="thigh"))},
    "sit_ground": [
        {"seat": "ground", "lean": 14, "bow": 30, "feet": 0.60, "legs": (dict(LEG, out=6), dict(LEG, out=6)),
         "arms": (dict(rest="knee"), dict(rest="knee")), "gaze": 24},
        {"seat": "ground", "lean": -20, "bow": 14, "feet": (0.58, 0.93), "legs": (dict(LEG, out=6), dict(LEG, out=14, foot=62, on="heel")),
         "arms": (dict(rest="behind"), dict(rest="behind")), "gaze": 4},
    ],
    "lean": {"lean": -9, "bow": 4, "feet_forward": 0.27, "legs": (LEG, LEG), "arms": (HANG, HANG), "back": True, "gaze": -6},
}
#: where a pose needs something to sit on or to lean against
NEEDS = {"sit": "seat", "lean": "trunk"}
#: how far flesh gives under the weight, in meters
SEAT_SINK = 0.012


def _rx(a):
    return _turn([1.0, 0.0, 0.0], np.radians(a))


def _ry(a):
    return _turn([0.0, 1.0, 0.0], np.radians(a))


def _rz(a):
    return _turn([0.0, 0.0, 1.0], np.radians(a))


def _between(a, b):
    """The smallest turn that takes direction a to direction b."""
    axis = _cross(a, b)
    size = np.linalg.norm(axis)
    return np.eye(3) if size < 1e-9 else _turn(axis / size, np.arctan2(size, a @ b))


def _frame(along, across):
    along = unit(along)
    across = unit(across - along * (across @ along))
    return np.stack([along, across, _cross(along, across)], 1)


class Body:
    """One person to be posed: a full ``Model`` with the flesh of ``deform.Deformer``, or a ``lod.LodModel``."""

    def __init__(self, model, identity=None, names=None):
        self.model, self.identity = model, identity
        self.full = hasattr(model, "J")
        names = [str(n) for n in (model.joint_names if self.full else names)]
        self.J, self.nj = {n: i for i, n in enumerate(names)}, len(names)
        self.names, self.parents, self.control, self.w_idx = names, model.parents, model.control, model.w_idx
        self.orient = np.asarray(model.orient if self.full else model.frames, float)
        if self.full:
            from .deform import Deformer
            rest, joints = model.shape(identity)
            self._deform, self._rough = Deformer(model, identity), Deformer(model, identity, mush=0, contact=False)
        else:
            rest, joints = model(identity)
        self.rest, self.joints = np.asarray(rest, float), np.asarray(joints, float)
        self.segment = np.asarray(model.control)[np.asarray(model.w_idx)[:, 0]]

    def __call__(self, rotations, shift=(0.0, 0.0, 0.0), rough=False):
        if self.full:
            return (self._rough if rough else self._deform)(rotations, None, shift)
        return self.model(self.identity, None, rotations, shift)

    def part(self, *names) -> np.ndarray:
        return np.flatnonzero(np.isin(self.segment, [self.J[n] for n in names if n in self.J]))

    def hands(self, amount=1.0) -> np.ndarray:
        """Turns of the finger joints of a relaxed hand, about the axes of the world. Worked out for the full body only."""
        w = hand_pose._world(self.model, self.identity, amount, (0.0, 0.0), hand_pose._thumbs(self.model, self.identity, amount))
        w[[self.J["left_hand"], self.J["right_hand"]]] = 0.0
        return w


def pick(name: str, seed: int = 0, moment: int | None = None) -> dict:
    """The pose of that name for one person: ``moment`` counts from 0 where there are several, otherwise ``seed`` draws one."""
    if name not in POSES:
        raise ValueError(f"no pose {name!r}; there are {', '.join(POSES)}")
    pose = POSES[name]
    if isinstance(pose, list):
        pose = pose[int(moment) % len(pose) if moment is not None else int(np.random.default_rng([seed, 11]).integers(len(pose)))]
    return pose


class _Work:
    """The skeleton while it is posed: turns of every joint in the world, legs and arms solved from where feet and hands go."""

    def __init__(self, body: Body, fingers):
        self.body, self.local = body, np.repeat(np.eye(3)[None], body.nj, 0)
        self.fingers = fingers

    def set(self, name, turn):
        self.local[self.body.J[name]] = turn

    def world(self, shift=np.zeros(3)):
        b = self.body
        R, at = self.local.copy(), b.joints.copy()
        at[0] += shift
        for i in range(1, b.nj):
            p = b.parents[i]
            R[i], at[i] = R[p] @ self.local[i], R[p] @ (b.joints[i] - b.joints[p]) + at[p]
        return R, at

    def rotations(self):
        w = np.array([hand_pose._vector(m) for m in self.local])
        if self.fingers is not None:
            w = w + self.fingers
        return np.einsum("jnm,jn->jm", self.body.orient, w)

    def limb(self, R, at, names, target, front, end=None, arm=False):
        """Two bones from ``names[0]`` over ``names[1]`` so that ``names[2]`` comes to ``target``, bent toward ``front``. ``end`` is the turn
        of the last joint in the world. An elbow folds the other way than a knee (``arm``). Returns how far short it falls, in meters."""
        J, rest = self.body.J, self.body.joints
        a, b, c = (J[n] for n in names)
        first, second = rest[b] - rest[a], rest[c] - rest[b]
        long, short = np.linalg.norm(first), np.linalg.norm(second)
        way = target - at[a]
        far = np.linalg.norm(way)
        reach = np.clip(far, abs(long - short) * 1.05 + 1e-4, 0.9995 * (long + short))
        hinge = _cross(unit(way), front)
        if np.linalg.norm(hinge) < 0.05:
            hinge = _cross(unit(way), front + np.array([0.0, 0.0, 0.3]))
        hinge = unit(hinge)
        bend = np.arccos(np.clip((long ** 2 + reach ** 2 - short ** 2) / (2 * long * reach), -1, 1))
        upper = _turn(hinge, bend) @ unit(way)
        self.bones(R, names, upper, unit(reach * unit(way) - long * upper), -hinge if arm else hinge, end)
        return max(far - reach, 0.0)

    def bones(self, R, names, upper, lower, hinge, end=None):
        J, rest = self.body.J, self.body.joints
        a, b, c = (J[n] for n in names)
        own = _cross(rest[b] - rest[a], [0.0, -1.0, 0.0])
        up = _frame(upper, hinge) @ _frame(rest[b] - rest[a], own).T
        low = _frame(lower, hinge) @ _frame(rest[c] - rest[b], own).T
        self.local[a], self.local[b] = R[self.body.parents[a]].T @ up, up.T @ low
        if end is not None:
            self.local[c] = low.T @ end
        return low


def _varied(pose: dict, rng, much: float) -> dict:
    """The pose with small differences, mirrored for every second person."""
    r = lambda spread: float(rng.normal(0.0, spread)) * much
    stride = 1.0 + 0.10 * np.clip(rng.normal(), -1.5, 1.5) * much
    moves = "lean" in pose and "seat" not in pose and any(leg["on"] != "flat" for leg in pose.get("legs", ()))
    out = dict(pose, lean=pose.get("lean", 0) + r(1.5), bow=pose.get("bow", 0) + r(2.0), gaze=pose.get("gaze", 0) + r(3.0), tilt=r(1.2),
               turn=r(5.0), twist=pose.get("twist", 0) + r(1.5))
    if "legs" in pose:
        out["legs"] = tuple(dict(leg, hip=leg["hip"] * (stride if moves else 1.0), out=leg["out"] + r(3.0)) for leg in pose["legs"])
    swing = r(3.0)
    out["arms"] = tuple(dict(arm, swing=arm["swing"] * stride + swing + r(2.5), elbow=max(arm["elbow"] + r(5.0), 3.0)) if "swing" in arm else dict(arm)
                        for arm in pose["arms"])
    if "feet" in pose:
        near = pose["feet"] if isinstance(pose["feet"], tuple) else (pose["feet"],) * 2
        out["feet"] = tuple(min(f + r(0.025), 0.96) for f in near)
    out["mirror"] = bool(rng.random() < 0.5)
    if out["mirror"]:
        for key in ("legs", "arms", "feet"):
            if key in out:
                out[key] = out[key][::-1]
        for key in ("twist", "tilt", "turn"):
            out[key] = -out[key]
    return out


def solve(body: Body, pose="stand", seed: int = 0, ground=None, seat: float | None = None, look=None, fingers=None, moment: int | None = None,
          vary: float = 1.0, rounds: int = 3, nod: float = hand_pose.NOD, soles_high: float = 0.0):
    """Rotations (64, 3) and a shift (3,) for ``body``: the pose, varied by ``seed`` (``vary`` 0 is as written), on this ``ground``.

    ``seat`` is the height sat on, for a pose with a bench. ``look`` is a point the head turns to. ``fingers`` are the turns of
    ``Body.hands``; None leaves the model's own hands. A pose with ``back`` leans against the plane y = 0 from the front.
    ``nod`` is how many degrees whoever stands or walks holds the chin lower than the body does; ``gaze`` and ``look`` start from there.
    It differs a little from person to person; 0 is 0 for all. ``soles_high`` is what shoes put between the feet and the ground, in meters."""
    rng = np.random.default_rng([seed, 47])
    spec = _varied(pick(pose, seed, moment) if isinstance(pose, str) else pose, rng, vary)
    height = ground or (lambda x, y: np.zeros(np.shape(x)))
    J, work = body.J, _Work(body, fingers)
    sides = ("left", "right")
    soles = hand_pose._soles(body, body.rest, body.joints)
    foot_of = {s: body.part(f"{s}_foot", f"{s}_toe_base") for s in sides}

    # ---- the trunk
    legs = spec.get("legs", (LEG, LEG))
    if spec.get("stance") == "one":
        weight = "right" if spec["mirror"] else "left"
        easy = 1.0 + 0.3 * float(rng.uniform(-1, 1)) * vary
        w = _contrapposto(body, soles, weight, easy, rng.uniform(0.0, 0.03) * vary)
        for n in ("hips", "spine_1", "spine_2", "spine_3", "neck", "head", "left_leg", "left_knee", "left_foot", "right_leg", "right_knee", "right_foot"):
            work.set(n, _turn(unit(w[J[n]] + 1e-12), np.linalg.norm(w[J[n]])))
        carries = sides.index(weight)
    else:
        carries = next((k for k, leg in enumerate(legs) if leg["on"] == "flat"), next((k for k, leg in enumerate(legs) if leg["on"]), 0))
        work.set("hips", _rz(-0.4 * spec["twist"]) @ _rx(spec["lean"] if "seat" in spec or spec.get("back") else 0.4 * spec["lean"]))
        for k, s in enumerate(sides):
            leg = legs[k]
            R, _ = work.world()
            thigh, shin = _rx(-leg["hip"]), _rx(leg["knee"] - leg["hip"])
            work.set(f"{s}_leg", R[J["hips"]].T @ thigh)
            work.set(f"{s}_knee", thigh.T @ shin)
    upright = "seat" not in spec and not spec.get("back")
    extra = (spec["lean"] * (0.6 if spec.get("stance") != "one" else 1.0) if upright else 0.0) + spec["bow"]
    for n in ("spine_1", "spine_2", "spine_3"):
        work.local[J[n]] = work.local[J[n]] @ _rz(1.4 * spec["twist"] / 3) @ _ry(spec["tilt"] / 3) @ _rx(extra / 3)
    if upright:                                                                           # as in ``hand_pose.standing``
        for n, degrees in hand_pose.UPRIGHT:
            work.local[J[n]] = work.local[J[n]] @ _rx(degrees)

    # ---- where the feet go
    R, at = work.world()
    targets, turns, on = {}, {}, {}
    span = np.linalg.norm(body.joints[J["left_knee"]] - body.joints[J["left_leg"]]) + np.linalg.norm(body.joints[J["left_foot"]] - body.joints[J["left_knee"]])
    for k, s in enumerate(sides):
        k_out = 1 if s == "left" else -1
        level = _rx(np.degrees(soles[s][0]))
        if spec.get("stance") == "one":
            targets[s], turns[s], on[s] = at[J[f"{s}_foot"]].copy(), R[J[f"{s}_foot"]].copy(), "flat"
            continue
        leg = legs[k]
        targets[s], on[s] = at[J[f"{s}_foot"]].copy(), leg["on"]
        turns[s] = _rz(k_out * leg["out"]) @ _rx(-leg["foot"]) @ level
        if leg["toe"]:
            work.set(f"{s}_toe_base", _rx(-leg["toe"]))
        hip = at[J[f"{s}_leg"]]
        if "seat" in spec:
            targets[s] = hip + [k_out * 0.035, -spec["feet"][k] * span, 0.0]
        elif spec.get("back"):
            targets[s] = hip + [k_out * 0.03, -spec["feet_forward"], -0.985 * np.sqrt(span ** 2 - spec["feet_forward"] ** 2)]
        elif leg["on"] == "flat" and all(one["on"] == "flat" for one in legs):
            targets[s][:2] = [k_out * 0.115, hip[1] + 0.02]
        else:                                                                             # one who walks sets the feet nearly on one line
            targets[s][0] = k_out * 0.045
    carried = at[J[f"{sides[carries]}_leg"]] - targets[sides[carries]]
    for s in sides:                                                                       # soles follow the slope
        if on[s]:
            turns[s] = _between(np.array([0.0, 0.0, 1.0]), _normal(height, targets[s][0], targets[s][1])) @ turns[s]

    # ---- the head
    if upright and nod:                                                                   # drawn apart, so that nothing else of the pose changes
        nod += NOD_VARIES * vary * float(np.random.default_rng([seed, 48]).uniform(-1, 1))
    _head(work, body, spec, look, nod if upright else 0.0)

    # ---- round after round, the legs and arms are solved, and the body measured against the ground
    shift, elbows = np.zeros(3), {}
    out_by = _arm_room(body)
    seated = body.part("hips", "left_leg", "right_leg")
    if "seat" in spec:                                                                    # not the knees
        seated = seated[np.linalg.norm((body.rest[seated] - body.joints[J["hips"]])[:, [0, 2]], axis=1) < 0.24]
        under = float(height(0.0, 0.0)) if spec["seat"] == "ground" or seat is None else float(seat)
        if spec["seat"] == "bench" and seat is None:
            under += 0.45
    miss = {s: np.zeros(3) for s in sides}
    for turn_no in range(rounds + 1):
        R, at = work.world(shift)
        for k, s in enumerate(sides):
            toes = turns[s] @ [0.0, -1.0, 0.0]
            front = unit(np.array([0.5 * toes[0], -1.0, 0.0])) if "seat" not in spec else np.array([0.25 * toes[0], -0.2, 1.0])
            work.limb(R, at, (f"{s}_leg", f"{s}_knee", f"{s}_foot"), targets[s], front, turns[s])
        R, at = work.world(shift)
        for k, s in enumerate(sides):
            _arm(work, body, R, at, s, spec["arms"][k], out_by, height, miss[s])
        rotations = work.rotations()
        if turn_no == rounds:
            break
        v, posed = body(rotations, shift, rough=True)
        v = np.asarray(v, float)
        # A broad hip or a thick forearm may need more room. A degree at the shoulder buys about a centimetre.
        if body.full and any("spread" in arm for arm in spec["arms"]):
            for arm, room in zip(spec["arms"], hand_pose._rooms(body.model, v)):
                if "spread" in arm and room < 0.010:
                    arm["spread"] += min(3.0, 110 * (0.010 - room))
        gap = lambda which: float((v[which, 2] - height(v[which, 0], v[which, 1])).min())
        before = shift.copy()
        if "seat" in spec:
            low = v[seated]
            shift[2] -= float((low[:, 2] - (height(low[:, 0], low[:, 1]) if spec["seat"] == "ground" else under)).min()) + SEAT_SINK
        gaps = {s: gap(foot_of[s]) - soles_high for s in sides}
        for s in sides:
            if on[s]:
                targets[s][2] -= gaps[s]
        if "seat" not in spec:
            main = sides[carries]
            hip = at[J[f"{main}_leg"]]
            flat = hip[:2] - targets[main][:2]
            shift[2] += targets[main][2] + np.sqrt(max(carried @ carried - flat @ flat, 0.01)) - hip[2]
            for s in sides:                                                               # the other foot is on lower ground: stand lower
                if on[s]:
                    hip = at[J[f"{s}_leg"]] + shift - before
                    flat = hip[:2] - targets[s][:2]
                    shift[2] -= max(hip[2] - targets[s][2] - np.sqrt(max((0.998 * span) ** 2 - flat @ flat, 0.01)), 0.0)
        if spec.get("back"):
            rear = body.part("spine_1", "spine_2", "spine_3", "hips")
            shift[1] -= float(v[rear, 1].max())
            for s in sides:
                targets[s][1] += shift[1] - before[1]
        for s in sides:
            if not on[s]:
                targets[s] += shift - before
                targets[s][2] += max(0.025 - gaps[s] - (shift - before)[2], 0.0)
            wrist = J[f"{s}_hand"]
            if "rest" in spec["arms"][sides.index(s)]:
                miss[s] += work.goal[s] - np.asarray(posed, float)[wrist] if s in getattr(work, "goal", {}) else 0.0
    return rotations, shift


def _contrapposto(body, soles, weight, much, wider):
    """The weight on one leg, as ``hand_pose.standing`` has it. A full body puts its feet as close as the thighs let it."""
    if not body.full:
        return hand_pose._stance(body, body.joints, soles, weight, 0.105 + wider, much)
    for feet in np.arange(0.085, 0.16, 0.01):
        w = hand_pose._stance(body, body.joints, soles, weight, feet + wider, much)
        if hand_pose._legs_touch(body, body(np.einsum("jnm,jn->jm", body.orient, w), rough=True)[0]) < 0.001:
            break
    return w


def _normal(height, x, y, d: float = 0.09):
    """The upright of the ground under a foot, no steeper than an ankle can follow."""
    gx = (float(height(x + d, y)) - float(height(x - d, y))) / (2 * d)
    gy = (float(height(x, y + d)) - float(height(x, y - d))) / (2 * d)
    steep = np.hypot(gx, gy)
    k = min(1.0, np.tan(np.radians(28)) / max(steep, 1e-9))
    return unit(np.array([-gx * k, -gy * k, 1.0]))


def _head(work, body, spec, look, nod=0.0):
    """Turn neck and head to a point, as far as is comfortable (the eyes do the rest), or by the pose's own ``gaze``."""
    J = body.J
    yaw, pitch = spec["turn"], spec["gaze"]
    if look is not None:
        R, at = work.world()
        way = R[J["head"]].T @ (np.asarray(look, float) - at[J["head"]] - [0.0, 0.0, 0.08])
        yaw = float(np.clip(np.degrees(np.arctan2(way[0], -way[1])), -58, 58)) * 0.92
        pitch = float(np.clip(np.degrees(np.arctan2(way[2], np.hypot(way[0], way[1]))), -35, 40)) * 0.9
    for n, share in (("neck", 0.42), ("head", 0.58)):
        work.local[J[n]] = work.local[J[n]] @ _rz(share * yaw) @ _rx(nod / 2 - share * pitch)
    if pitch > 15:                                                                        # who looks far up bends the back as well
        work.local[J["spine_3"]] = work.local[J["spine_3"]] @ _rx(-0.15 * pitch)


def _arm_room(body) -> float:
    """Degrees an arm hangs away from the plumb line so that wrist and hand pass the hip."""
    J = body.J
    shoulder, reach = abs(body.joints[J["left_arm"], 0]), np.linalg.norm(body.joints[J["left_hand"]] - body.joints[J["left_elbow"]]) + \
        np.linalg.norm(body.joints[J["left_elbow"]] - body.joints[J["left_arm"]])
    hips = body.rest[body.part("hips", "left_leg", "right_leg")]
    wide = np.abs(hips[hips[:, 2] > body.joints[J["left_leg"], 2] - 0.12, 0]).max()
    return float(np.degrees(np.arcsin(np.clip((wide + 0.055 - shoulder) / reach, 0.07, 0.40))))


def _arm(work, body, R, at, side, arm, out_by, height, miss):
    """One arm: hanging, with the palm to the thigh, or with the hand on a hip, a thigh, a knee, or the ground behind."""
    J, s, rest = body.J, 1.0 if side == "left" else -1.0, body.joints
    names = (f"{side}_arm", f"{side}_elbow", f"{side}_hand")
    chest = R[J["spine_3"]]
    own_along, own_palm, thumb = hand_pose.frame(rest, J, side)
    own = _frame(own_along, own_palm)
    if "swing" in arm:
        # arms hang by their weight, so from the plumb line and not from the chest
        turn = _rz(np.degrees(np.arctan2(chest[1, 0], chest[0, 0])))
        out = arm.get("out", out_by) + arm.get("spread", 0)
        upper = turn @ _rx(-arm["swing"]) @ np.array([s * np.sin(np.radians(out)), 0.0, -np.cos(np.radians(out))])
        hinge = unit(_cross(upper, turn @ [-arm.get("inward", 0.25) * s, -1.0, 0.0]))
        lower = _turn(hinge, np.radians(arm["elbow"])) @ upper
        low = work.bones(R, names, upper, lower, hinge)
        along = unit(low @ (rest[J[names[2]]] - rest[J[names[1]]]))
        palm = low @ own_palm
        want = turn @ np.array([-s, 0.28, 0.0])
        palm, want = unit(palm - along * (palm @ along)), unit(want - along * (want @ along))
        angle = np.arctan2(_cross(palm, want) @ along, palm @ want)
        wrist = _turn(unit(rest[J[names[2]]] - rest[J[names[1]]]), np.clip(angle, -1.4, 1.4))
        if arm.get("drop"):
            # At the front of the swing the hand hangs a little below the forearm, with the wrist slightly extended.
            wrist = wrist @ _turn(unit(_cross(own_along, -thumb - 0.7 * own_palm)), np.radians(arm["drop"]))
        work.set(names[2], wrist)
        return
    hip, knee, foot = (at[J[f"{side}_{n}"]] for n in ("leg", "knee", "foot"))
    shoulder = at[J[names[0]]]
    if arm["rest"] == "thigh":
        up = unit(_cross(_cross(knee - hip, [0.0, 0.0, 1.0]), knee - hip))
        goal = hip + 0.66 * (knee - hip) + 0.105 * up + [s * 0.012, 0.0, 0.0]
        along, palm, pole = unit(knee - hip + [-0.10 * s, 0.0, 0.0]), -up, np.array([1.0 * s, 0.7, -0.4])
    elif arm["rest"] == "knee":                                                           # the forearm lies over the knee and the hand hangs
        goal = knee + unit(knee - shoulder) * 0.13 + [-0.35 * s * 0.13, 0.0, 0.055]
        along, palm, pole = unit(goal - knee + [-0.05 * s, 0.0, -0.13]), unit(np.array([-0.35 * s, 0.15, -1.0])), np.array([0.9 * s, 0.1, -0.5])
    elif arm["rest"] == "hip":
        goal = at[J["hips"]] + R[J["hips"]] @ (np.array([s * 0.19, -0.015, 0.075]) + [s * max(abs(body.rest[body.part("hips"), 0]).max() - 0.165, 0.0), 0.0, 0.0])
        along, palm, pole = unit(np.array([-0.45 * s, -0.75, -0.40])), unit(np.array([-0.8 * s, 0.35, 0.3])), np.array([1.0 * s, 0.45, 0.0])
    else:                                                                                 # behind, flat on the ground
        x, y = shoulder[0] + 0.07 * s, shoulder[1] + 0.20
        up = _normal(height, x, y)
        goal = np.array([x, y, float(height(x, y))]) + 0.045 * up
        along, palm, pole = unit(np.array([0.75 * s, 0.65, 0.0])), -up, np.array([0.2 * s, 1.0, 0.1])
    along = unit(along - palm * (along @ palm)) if arm["rest"] != "knee" else along
    work.goal = {**getattr(work, "goal", {}), side: goal}
    work.limb(R, at, names, goal + miss, _bend_side(goal - shoulder, pole), _frame(along, palm) @ own.T, arm=True)


def _bend_side(way, pole):
    """The elbow points to ``pole``."""
    way = unit(way)
    return unit(pole - way * (pole @ way))
