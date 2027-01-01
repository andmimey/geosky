"""The geosky person as arrays for cloth work: any identity, named poses, pose paths, body-part labels.

    from .body import Person
    p = Person(seed=3, spread=0.8)            # or Person(identity="../proto/person_b.npz")
    v, j = p.pose("dress")                    # (37105, 3) verts, (64, 3) joints; z up, faces -y, feet on z = 0
    frames = p.path(["dress", "stand"], steps=40)

Axes are those of geosky.people.Model: x to the person's left, y to the back, z up, meters.
Needs the body file that ``geosky people fetch`` writes. NumPy only.
"""
import numpy as np

D = np.radians

POINTED = 55
# World-axis turns (degrees, rotation vectors) applied to joints of the rest pose (an A-pose, arms 45 degrees
# down, feet apart). +y turn brings the left arm down; -x turn brings a thigh forward; +x turn folds a knee.
POSES = {
    "dress": {},
    "hang": None,                                                            # geosky's own way to stand, see hang()
    # for sewing: arms 25 degrees below level (higher they lift the shirt, which then has to come down over the bust; lower they crowd the armpit)
    # and legs further apart, so that flat pieces in front and behind can close round them
    # while it is sewn round the legs the feet point down, as anyone's do who puts on trousers: a foot is longer than a trouser leg is wide
    "sew": {"left_foot": (POINTED, 0, 0), "right_foot": (POINTED, 0, 0), "left_arm": (0, -20, 0), "right_arm": (0, 20, 0), "left_leg": (0, -6, 0), "right_leg": (0, 6, 0)},
    "stand": {"left_arm": (0, 33, 0), "right_arm": (0, -33, 0), "left_elbow": (-8, 0, 0), "right_elbow": (-8, 0, 0),
              "left_leg": (0, 3, 0), "right_leg": (0, -3, 0)},
    "arms_up": {"left_shoulder": (0, -18, 0), "right_shoulder": (0, 18, 0), "left_arm": (0, -80, 0), "right_arm": (0, 80, 0),
                "left_elbow": (0, -12, 0), "right_elbow": (0, 12, 0)},
    "squat": {"left_leg": (-95, 0, 0), "right_leg": (-95, 0, 0), "left_knee": (115, 0, 0), "right_knee": (115, 0, 0),
              "left_foot": (-20, 0, 0), "right_foot": (-20, 0, 0), "spine_1": (-12, 0, 0), "hips": (-12, 0, 0),
              "left_arm": (-50, 20, 0), "right_arm": (-50, -20, 0)},
    "sit": {"left_leg": (-85, 0, 0), "right_leg": (-85, 0, 0), "left_knee": (85, 0, 0), "right_knee": (85, 0, 0),
            "left_arm": (-25, 25, 0), "right_arm": (-25, -25, 0), "left_elbow": (-30, 0, 0), "right_elbow": (-30, 0, 0)},
}

PART_OF = {}
for _n in ("hips", "spine_1", "spine_2", "spine_3", "neck", "head", "left_eye", "right_eye", "left_shoulder", "right_shoulder"):
    PART_OF[_n] = "torso"
for _s in ("left", "right"):
    for _n in ("leg", "knee", "foot", "toe_base"):
        PART_OF[f"{_s}_{_n}"] = f"{_s}_leg"
PARTS = ["torso", "left_arm", "right_arm", "left_leg", "right_leg"]


def after(a, b):
    """One turn after another, all as rotation vectors: first ``b``, then ``a``."""
    def quaternion(r):
        t = np.linalg.norm(r)
        return np.r_[np.cos(t / 2), np.sin(t / 2) * np.asarray(r) / t] if t > 1e-12 else np.array([1.0, 0, 0, 0])
    p, q = quaternion(a), quaternion(b)
    w = p[0] * q[0] - p[1:] @ q[1:]
    v = p[0] * q[1:] + q[0] * p[1:] + np.cross(p[1:], q[1:])
    s = np.linalg.norm(v)
    return 2 * np.arctan2(s, w) * v / s if s > 1e-12 else np.zeros(3)


class Person:
    def __init__(self, seed=3, spread=0.8, deform=True, identity=None):
        """A random identity by seed, or a given one (a vector, or a person_*.npz that holds "identity")."""
        from geosky.people import Model
        self.m = m = Model()
        if isinstance(identity, str):
            identity = np.load(identity)["identity"]
        self.identity = m.sample_identity(seed, spread) if identity is None else np.asarray(identity, np.float32)
        self.names = m.joint_names
        self.J = m.J
        self.quads = np.asarray(m.quads)
        self.tris = np.concatenate([self.quads[:, [0, 1, 2]], self.quads[:, [0, 2, 3]]])
        control = np.asarray(m.control)[np.asarray(m.w_idx)[:, 0]]           # the control joint each vertex follows most
        part = np.array([PARTS.index(PART_OF.get(self.names[c], self.names[c].split("_")[0] + "_arm")) for c in control])
        self.part = part
        self.dominant = control
        g = m.group("skin_exterior") if "skin_exterior" in m._groups else m.group("skin")
        self.skin = np.asarray(g) > 0.5
        self.poses = {k: dict(p) for k, p in POSES.items() if p is not None}    # this person's own, see open_arms
        self.first = {}                                                  # poses given as rotations, before open_arms
        self.deformer = None
        if deform:
            from geosky.people.deform import Deformer                        # a failure here is one: the drawn body has it too
            self.deformer = Deformer(m, self.identity)

    def hang(self, weight="right", room=0.020):
        """geosky's stance (hand_pose.standing): weight on one leg, arms down, ``room`` meters from the hips for the cloth."""
        from geosky.people import hand_pose
        return hand_pose.standing(self.m, self.identity, weight=weight, room=room)

    def rotations(self, pose):
        """Of a pose dict (see POSES), or rotations (64, 3) as geosky gives them, unchanged."""
        if isinstance(pose, np.ndarray):
            return pose
        rot = np.zeros((self.m.nj, 3))
        for name, deg in pose.items():
            rot[self.J[name]] = self.m.orient[self.J[name]].T @ D(np.asarray(deg, float))
        return rot

    def at(self, pose, floor=True, flat=None):
        """Vertices and joints for a pose dict (see POSES). The lowest point is put on z = 0, or that of ``flat``, the same pose with the feet flat."""
        rot = self.rotations(pose)
        if flat is None and isinstance(pose, dict) and pose.get("left_foot", (0,))[0] == POINTED:
            flat = self.rotations({k: turn for k, turn in pose.items() if not k.endswith("_foot")})
        v, j = self.m(self.identity, None, rot)
        if self.deformer is not None:
            v = self.deformer(rot)[0]
        v, j = np.array(v, np.float64), np.array(j, np.float64)
        if floor:
            lift = v[:, 2].min() if flat is None else np.asarray(self.m(self.identity, None, flat)[0])[:, 2].min()
            v[:, 2] -= lift
            j[:, 2] -= lift
        return v, j

    def pose(self, name):
        return self.at(self.named(name))

    def named(self, name):
        if name == "hang" and name not in self.poses:
            self.poses[name] = self.hang()
        return self.poses[name]

    def open_arms(self, name, deg):
        """Hold the upper arms ``deg`` degrees further from the body than the pose had them at first."""
        if isinstance(self.named(name), np.ndarray):
            first = self.first.setdefault(name, self.poses[name].copy())
            self.poses[name] = first.copy()
            if deg:
                for side, sign in (("left_arm", -1), ("right_arm", 1)):
                    k = self.J[side]
                    self.poses[name][k] = after(self.m.orient[k].T @ np.radians([0.0, sign * deg, 0.0]), first[k])
            return
        for side, sign in (("left_arm", -1), ("right_arm", 1)):
            if side in (POSES.get(name) or {}):
                x, y, z = POSES[name][side]
                self.poses[name][side] = (x, y + sign * deg, z)

    def path(self, names, steps=40):
        """Frames from one named pose to the next, turning each joint evenly (never a straight vertex blend)."""
        out = []
        for a, b in zip(names[:-1], names[1:]):
            A, B = self.rotations(self.named(a)), self.rotations(self.named(b))
            flat = A.copy()
            if a == "sew":                                                   # the feet turn up under a body that stays where it is
                flat[[self.J["left_foot"], self.J["right_foot"]]] = 0.0
            for k in range(steps + (b == names[-1])):
                t = k / steps
                t = t * t * (3 - 2 * t)
                out.append(self.at((1 - t) * A + t * B, flat=(1 - t) * flat + t * B if a == "sew" else None)[0])
        return np.array(out, np.float32)

    def collider(self, v):
        """The skin as a triangle mesh for collision: vertices (as given) and triangles without eyes, teeth, tongue."""
        keep = self.skin[self.tris].all(axis=1)
        return v, self.tris[keep]
