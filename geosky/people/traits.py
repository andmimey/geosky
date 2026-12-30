"""Ask for a person by what they look like: named traits in place of 352 unnamed numbers.

    from geosky.people import Model, traits
    person = traits.design(Model(), {"eye_height": 1.5, "jaw_width": -1, "waist": -1}, seed=4, variety=0.5)
    vertices, joints = Model()(person)

A trait is a distance on the body, such as the width of the nose or the height of the chin. Its value counts in
standard deviations of the people GNM was learned from: 0 is average, +1 larger than about five in six, and past
+-3 hardly anyone. Because the body is linear in its numbers, each trait has one direction in them, and
``design`` finds the most ordinary person who has all the asked traits exactly. ``seed`` and ``variety`` first draw
a random person, who then keeps whatever the traits do not speak of.

Traits not asked for stay as drawn, and may move along with the others as they do in people: a wider jaw brings a
wider face. ``LOOKS`` holds a few whole sets to start from.
"""
import numpy as np

F = np.float32

#: starting points, to be changed at will
LOOKS = {
    "woman": {"eye_height": 1.1, "eye_width": 1.5, "eye_distance": 0.3, "jaw_width": -1.5, "cheek_width": -0.2, "chin_width": -1.0,
              "chin_height": -0.3, "chin_depth": 0.3, "nose_width": -1.2, "nose_length": -0.3, "lip_height": 1.0, "mouth_width": 0.0,
              "brow_ridge": -0.6, "neck_width": -1.6, "shoulder_width": -1.2, "waist_width": -1.3, "hip_width": 0.4,
              "chest_depth": 0.2, "belly_depth": -1.3, "height": -0.7},
    "man": {"eye_height": 0.4, "eye_width": 1.3, "eye_distance": 0.3, "jaw_width": -0.4, "cheek_width": -0.3, "chin_height": 0.6,
            "chin_depth": 0.8, "nose_width": -0.4, "nose_length": 0.2, "nose_depth": 0.8, "lip_height": 0.1, "mouth_width": 0.2,
            "brow_ridge": 0.8, "neck_width": -0.2, "shoulder_width": 0.9, "waist_width": -0.9, "hip_width": -1.0,
            "belly_depth": -1.3, "height": 0.7},
}


def _spread_at(v, pick, height, band, side):
    """The vertex of ``pick`` furthest to one side at a height."""
    near = np.flatnonzero(pick & (np.abs(v[:, 2] - height) < band))
    return near[np.argmax(side * v[near, 0])]


def landmarks(model) -> dict:
    """trait: list of (vertices, axis, sign); the trait is the signed sum of the mean coordinates."""
    v = model.template
    g = lambda name: model.group(name) > 0
    face = g("hockey_mask") | g("left_parotid_region") | g("right_parotid_region")
    face &= ~g("ears")
    z = lambda name: float(v[g(name), 2].mean())
    mouth, eye, chin_low = 0.5 * (z("upper_lip") + z("lower_lip")), z("pupils"), float(v[g("chin_region"), 2].min())
    out = {}

    def width(name, pick, height, band=0.004):
        out[name] = [([_spread_at(v, pick, height, band, 1)], 0, 1), ([_spread_at(v, pick, height, band, -1)], 0, -1)]

    width("cheek_width", face, eye - 0.018)
    width("jaw_width", face, mouth)
    width("chin_width", face, chin_low + 0.012)
    nose = g("nose_region")
    width("nose_width", nose, float(v[nose, 2].min()) + 0.012, 0.006)
    lips = g("upper_lip") | g("lower_lip")
    width("mouth_width", lips, mouth, 0.02)

    # the lid edges above and below each pupil: the largest gap in height between skin vertices there
    skin = g("skin_exterior") & face
    eye_h, eye_w = [], []
    for side in (1, -1):
        ball = g("eye_exteriors") & (v[:, 0] * side > 0)
        c = v[g("pupils") & (v[:, 0] * side > 0)].mean(0)
        gaps = []
        for dx in (-0.003, 0.0, 0.003):
            col = np.flatnonzero(skin & (np.abs(v[:, 0] - c[0] - dx) < 0.0016) & (np.abs(v[:, 2] - c[2]) < 0.015) & (v[:, 1] < c[1] + 0.012))
            col = col[np.argsort(v[col, 2])]
            k = np.argmax(np.diff(v[col, 2]))
            gaps.append((col[k], col[k + 1]))
        low, high = map(list, zip(*gaps))
        eye_h += [(high, 2, 0.5), (low, 2, -0.5)]
        corner = np.flatnonzero(g("eye_sockets") & (v[:, 0] * side > 0))              # the skin that lines the lids
        eye_w += [([corner[np.argmax(v[corner, 0])]], 0, 0.5), ([corner[np.argmin(v[corner, 0])]], 0, -0.5)]
    out["eye_height"], out["eye_width"] = eye_h, eye_w
    left, right = (np.flatnonzero(g("pupils") & (v[:, 0] * s > 0)) for s in (1, -1))
    out["eye_distance"] = [(left, 0, 1), (right, 0, -1)]

    mid = np.abs(v[:, 0]) < 0.004
    front = lambda pick: [np.flatnonzero(pick)[np.argmin(v[pick, 1])]]
    up, low = g("upper_lip") & mid, g("lower_lip") & mid
    top_of, bottom_of = (lambda pick: [np.flatnonzero(pick)[np.argmax(v[pick, 2])]]), (lambda pick: [np.flatnonzero(pick)[np.argmin(v[pick, 2])]])
    out["lip_height"] = [(top_of(up), 2, 1), (bottom_of(low), 2, -1)]
    tip = front(nose & mid)
    base = bottom_of(nose & mid)
    out["nose_length"] = [(np.flatnonzero(g("middle_brow_region") & mid), 2, 1), (base, 2, -1)]
    out["nose_depth"] = [(np.flatnonzero(up), 1, 1), (tip, 1, -1)]
    out["chin_height"] = [(bottom_of(low), 2, 1), (bottom_of(g("chin_region") & mid), 2, -1)]
    out["chin_depth"] = [(np.flatnonzero(up), 1, 1), (front(g("chin_region") & mid), 1, -1)]
    brow = g("left_brow_region") | g("right_brow_region")
    out["brow_ridge"] = [(np.r_[left, right], 1, 1), (np.flatnonzero(brow & (np.abs(np.abs(v[:, 0]) - 0.025) < 0.012)), 1, -1)]
    out["face_length"] = [(np.r_[left, right], 2, 1), (bottom_of(g("chin_region") & mid), 2, -1)]

    # the body, away from arms and hands
    j = dict(zip(model.joint_names, model.template_joints))
    follow = np.asarray(model.control)[np.asarray(model.w_idx)[:, 0]]
    names = np.array(model.joint_names)[follow]
    trunk = np.isin(names, ["hips", "spine_1", "spine_2", "spine_3", "left_leg", "right_leg", "left_shoulder", "right_shoulder"]) & g("skin")
    waist, hips = float(j["spine_1"][2]) + 0.06, float(j["left_leg"][2]) - 0.01
    neck = np.isin(names, ["neck", "head"]) & g("skin") & ~g("hockey_mask") & ~g("ears")
    levels = np.arange(float(j["neck"][2]) + 0.03, chin_low, 0.004)
    across = [np.ptp(v[neck & (np.abs(v[:, 2] - h) < 0.006), 0]) for h in levels]
    width("neck_width", neck, levels[int(np.argmin(across))], 0.006)
    width("waist_width", trunk, waist, 0.012)
    width("hip_width", trunk, hips, 0.015)

    def depth(name, height, band=0.012):
        near = np.flatnonzero(trunk & (np.abs(v[:, 2] - height) < band))
        out[name] = [([near[np.argmax(v[near, 1])]], 1, 1), ([near[np.argmin(v[near, 1])]], 1, -1)]

    depth("belly_depth", waist - 0.02)
    depth("chest_depth", float(j["spine_3"][2]) + 0.02)
    arm = {s: np.flatnonzero(names == s + "_arm") for s in ("left", "right")}
    out["shoulder_width"] = [([arm["left"][np.argmax(v[arm["left"], 2])]], 0, 1), ([arm["right"][np.argmax(v[arm["right"], 2])]], 0, -1)]
    out["height"] = [([int(np.argmax(v[:, 2]))], 2, 1), ([int(np.argmin(v[:, 2]))], 2, -1)]
    return out


def _to_identity(model, z):
    """Independent numbers with spread 1 to GNM's identity: limb lengths vary together as they do in people."""
    out = np.zeros(z.shape[:-1] + (model.identity_dim,))
    out[..., _part(model, "skel_")] = z[..., _part(model, "skel_")] @ np.asarray(model.data["skeletal_pca_mapping"], float)
    soft = _part(model, "body_", "face_", "hand_")
    out[..., soft] = z[..., soft]
    return out


def _part(model, *starts):
    return [i for i, n in enumerate(model.identity_names) if str(n).startswith(starts)]


def directions(model) -> tuple:
    """Trait names, how each changes with the independent numbers (T, D), and its average in meters."""
    if getattr(model, "_traits", None) is None:
        marks = landmarks(model)
        rows = np.unique(np.concatenate([np.ravel(p) for parts in marks.values() for p, _, _ in parts]).astype(int))
        at = {r: k for k, r in enumerate(rows)}
        basis = np.zeros((model.identity_dim, len(rows), 3))
        for cols, moved, b in model.id_blocks:
            moved = np.arange(model.nv)[moved]
            _, here, there = np.intersect1d(rows, moved, return_indices=True)
            basis[np.ix_(np.arange(model.identity_dim)[cols], here)] = np.asarray(b).reshape(-1, len(moved), 3)[:, there]
        change, mean = [], []
        for parts in marks.values():
            change.append(sum(s * basis[:, [at[int(i)] for i in np.ravel(p)], a].mean(1) for p, a, s in parts))
            mean.append(sum(s * model.template[np.ravel(p).astype(int), a].mean() for p, a, s in parts))
        unit = _to_identity(model, np.eye(model.identity_dim))
        model._traits = list(marks), np.array(change) @ unit.T, np.array(mean)
    return model._traits


def measure(model, identity) -> dict:
    """The traits of a person: {name: (meters, standard deviations from the average)}."""
    names, _, mean = directions(model)
    v, _ = model.shape(identity)
    now = [sum(s * v[np.ravel(p).astype(int), a].mean() for p, a, s in parts) for parts in landmarks(model).values()]
    spread = np.linalg.norm(directions(model)[1], axis=1)
    return {n: (float(x), float((x - m) / s)) for n, x, m, s in zip(names, now, mean, spread)}


def design(model, wanted: dict | str, seed: int = 0, variety: float = 0.5) -> np.ndarray:
    """Identity numbers of the most ordinary person with the ``wanted`` traits (see the head of this file).
    ``wanted`` may be the name of one of ``LOOKS``."""
    wanted = LOOKS[wanted] if isinstance(wanted, str) else dict(wanted)
    names, change, _ = directions(model)
    unknown = sorted(set(wanted) - set(names))
    if unknown:
        raise ValueError(f"no trait {', '.join(unknown)}; there are {', '.join(names)}")
    z = np.zeros(model.identity_dim)
    drawn = _part(model, "skel_", "body_", "face_", "hand_")
    z[drawn] = variety * np.random.default_rng([seed, 51907]).standard_normal(len(drawn))
    if wanted:
        A = change[[names.index(n) for n in wanted]]
        size = np.linalg.norm(A, axis=1)
        A = A / size[:, None]
        z += np.linalg.lstsq(A, np.array(list(wanted.values()), float) - A @ z, rcond=None)[0]
    return _to_identity(model, z).astype(F)
