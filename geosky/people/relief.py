"""Muscle and bone of shoulder and upper arm, which GNM's smooth average does not show: a deltoid with an edge, an arm that narrows to the
elbow, and a hint of the collarbone. ``deform.Deformer`` lays it on the posed skin.

Each place moves the skin in or out by a millimeter or a few. All of it belongs to an arm that hangs and fades as the arm rises, because the
deltoid then bunches up elsewhere; the unposed body has none. On full arms it is weaker. Places and amounts are set by eye."""
import numpy as np

#: name: share of the way from shoulder to elbow, degrees around the arm (0 outside, 90 in front, 180 inside, 270 behind), reach along and
#: around, and millimeters outward
ARM = {
    "shoulder_tip": (0.02, 0, 0.09, 55, -4.0),
    "deltoid": (0.27, 10, 0.13, 50, 2.5),
    "deltoid_front": (0.30, 85, 0.09, 28, 1.5),
    "deltoid_end": (0.54, 0, 0.09, 38, -4.0),
    "deltoid_edge": (0.16, 122, 0.07, 28, -2.0),
    "biceps": (0.60, 92, 0.16, 38, 3.5),
    "triceps": (0.45, 255, 0.17, 42, 3.0),
    "triceps_end": (0.76, 215, 0.10, 30, -1.5),
    "elbow_outside": (0.86, 0, 0.13, 48, -4.0),
    "elbow_inside": (0.88, 180, 0.13, 48, -4.0),
}
#: the collarbone on the average head's places (``sculpt.PLACES``): reach and height in millimeters, and the hollow above it
COLLARBONE, HOLLOW = (8.0, 1.3), (14.0, -1.5)


class Relief:
    def __init__(self, model):
        from .deform import neighbors, smooth
        from .sculpt import PLACES
        v, j, J = np.asarray(model.template, float), np.asarray(model.template_joints, float), model.J
        skin = np.asarray(model.group("skin_exterior")) > 0
        names = np.array(model.joint_names)[np.asarray(model.control)[np.asarray(model.w_idx)[:, 0]]]
        table = neighbors(model.quads, model.nv)
        self.model, self.arms = model, []
        for s, o in (("left", 1.0), ("right", -1.0)):
            a, b = j[J[s + "_arm"]], j[J[s + "_elbow"]]
            length = np.linalg.norm(b - a)
            along = (b - a) / length
            out = np.array([0.7 * o, 0.0, 0.7])
            out -= along * (out @ along)
            out /= np.linalg.norm(out)
            front = np.cross(along, out)
            front *= -np.sign(front[1])
            r = v - a
            f, away = r @ along / length, r - np.outer(r @ along, along)
            turn = np.degrees(np.arctan2(r @ front, r @ out))
            mine = skin & (np.linalg.norm(away, axis=1) < 0.10) & (o * v[:, 0] > 0.08) & np.isin(names, [s + "_arm", s + "_elbow", s + "_shoulder", "spine_3"])
            d = np.zeros(model.nv)
            for where, to, wide, around, mm in ARM.values():
                apart = (turn - to + 180.0) % 360.0 - 180.0
                d += mine * mm * np.exp(-0.5 * ((f - where) / wide) ** 2 - 0.5 * (apart / around) ** 2)
            d = 0.001 * smooth(d[:, None].astype(np.float32), table, 3)[:, 0]
            ring = np.flatnonzero(mine & (np.abs(f - 0.55) < 0.06))
            self.arms.append((np.flatnonzero(np.abs(d) > 1e-5), d, J[s + "_arm"], J[s + "_elbow"], ring, np.linalg.norm(away[ring], axis=1).mean(), along[2]))
        eyes = v[np.asarray(model.group("eyes")) > 0]
        middle = np.array([0.0, eyes[:, 1].min(), eyes[:, 2].mean()])
        bones = [np.zeros(model.nv), np.zeros(model.nv)]                         # left, right
        for name, (wide, mm) in (("collarbone", COLLARBONE), ("above_collarbone", HOLLOW)):
            line = np.array(PLACES[name], float) * 0.001 * [1.0, 1.0, 1.0] + middle
            for bone, o in zip(bones, (1.0, -1.0)):
                p = line * [o, 1.0, 1.0]
                p = np.array([v[skin][np.argmin(((v[skin] - q) ** 2).sum(1))] for q in p])
                p = np.concatenate([p[:-1] + t * np.diff(p, axis=0) for t in np.linspace(0, 1, 9)])
                far = np.sqrt(((v[:, None] - p) ** 2).sum(2)).min(1)
                bone += skin * 0.001 * mm * np.exp(-0.5 * (far / (0.001 * wide)) ** 2)
        self.bones = [np.where(np.asarray(model.group("head")) > 0, 0.0, bone) for bone in bones]

    def amounts(self, bind, joints):
        """What a person's arms get of it: less when they are full."""
        out = []
        for _, _, arm, elbow, ring, usual, _ in self.arms:
            along = joints[elbow] - joints[arm]
            along = along / np.linalg.norm(along)
            r = bind[ring] - joints[arm]
            size = np.linalg.norm(r - np.outer(r @ along, along), axis=1).mean()
            out.append(float(np.clip(1.0 - 2.5 * (size / usual - 1.0), 0.35, 1.0)))
        return out

    def __call__(self, v, posed, amounts):
        """The posed skin (V, 3) with its relief."""
        from .deform import normals
        d = np.zeros(len(v))
        for (_, field, arm, elbow, _, _, rest), much, bone in zip(self.arms, amounts, self.bones):
            down = posed[elbow] - posed[arm]
            d += (field * much + bone) * hanging(down[2] / np.linalg.norm(down), rest)
        on = np.flatnonzero(d)
        v = v.copy()
        v[on] += (normals(v, self.model.quads)[on] * d[on, None]).astype(v.dtype)
        return v


def hanging(z, rest):
    """1 for an upper arm that points down, 0 from the unposed height ``rest`` upward; ``z`` is how far its direction points up."""
    low, high = np.arccos(np.clip(-np.asarray(z, float), -1, 1)), np.arccos(np.clip(-rest, -1, 1))
    t = np.clip((high - low) / (0.75 * high), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
