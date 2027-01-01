"""Ask for a person by what they look like: named traits in place of 352 unnamed numbers.

    from geosky.people import Model, traits
    person = traits.design(Model(), {"eye_height": 1.5, "jaw_width": -1, "waist": -1}, seed=4, variety=0.5)
    vertices, joints = Model()(person)

A trait is a distance on the body, such as the width of the nose or the height of the chin. Its value counts in
standard deviations of the people GNM was learned from: 0 is average, +1 larger than about five in six, and past
+-3 hardly anyone. Because the body is linear in its numbers, each trait has one direction in them, and
``design`` finds the most ordinary person who has all the asked traits exactly. ``seed`` and ``variety`` first draw
a random person, who then keeps whatever the traits do not speak of.

The finer traits of a face, and what more of each means (all but ``eye_spacing`` in meters on the body):

    eyes      eye_spacing     pupils further apart than a face of this width has them; eye_distance alone makes the whole head larger
              eye_tilt        outer corners higher than the inner ones
              lid_hood        the skin under the brow lies lower and further forward, over the lid
    brows     brow_height     from the pupils up;  brow_tilt: outer ends higher than the inner ones;  brow_ridge: bone before the eyes
    cheeks    cheekbone_height, cheekbone_depth (forward);  cheek_hollow: how far the cheek sinks in between cheekbone and jaw
    jaw       jaw_corner      its angle stands out and low against the chin and the cheek: square. Ask for jaw_width with it
    nose      nose_bridge_height (forward between the eyes), nose_bridge_width, nose_bend (a hump; below 0 scooped),
              nose_lean (the tip to the person's left; for a nose that is not straight), nose_tip_height (long nostrils, a high tip)
    mouth     upper_lip, lower_lip (height of the red), lip_balance (more upper against lower), lip_depth (forward), mouth_tilt (corners up), philtrum_length
    face      midface_length (pupils to the base of the nose), midface_depth (that base lies forward of a line from the root of the nose to
              the chin: a full profile; below 0 the middle of the face is sunk in), forehead_height, ear_length, ear_stand_off
    body      arm_depth (front to back near the middle of the upper arm)
              head_height (chin to crown; low makes a tall figure look taller), neck_length, leg_length (against the height)

A trait brings along what goes with it in people, above all size and weight: most are a little of both. Fix ``cheek_width``,
``jaw_width`` and ``belly_depth`` as well to change the shape alone, as the sets in ``LOOKS`` do.

Traits not asked for stay as drawn, and may move along with the others as they do in people: a wider jaw brings a
wider face. ``LOOKS`` holds a few whole sets to start from.
"""
from zlib import crc32

import numpy as np

F = np.float32

#: starting points, to be changed at will. These two are lean. ``population`` draws its own people from surveys.
#: A pair is a middle and a spread: each seed gets its own value (``settled``). Brows are such a pair, as faces differ
#: most there and the average of the body model has them lower over the eyes than people in photographs. So are cheeks and chin: with the chin well forward of
#: the lips (0.3 and 0.8) and the length of the nose held, the middle of the face lay too far back, and all were of one width: flat plates with a nose.
#: A height of the chin given for all (-0.3 and 0.6) made faces 5 to 7 mm longer than leaving it to the seed, and they were too long already.
#: The depths now come near those of the 1988 survey of the US Army (Gordon et al. 1989, NATICK/TR-89/044): see tests/test_people_profile.py.
LOOKS = {
    "woman": {"eye_height": 1.1, "eye_width": (1.5, 0.75), "eye_distance": (0.3, 0.95), "eye_tilt": (0.45, 0.95),
              "ear_length": (-0.7, 0.95), "nose_bend": (-0.15, 1.0), "lip_balance": (-0.1, 0.95),
              "jaw_width": (-1.5, 0.5), "cheek_width": (-1.2, 0.6), "chin_width": -1.0,
              "chin_depth": (-0.6, 0.6, -0.9), "midface_depth": (0.3, 0.35), "nose_width": (0.0, 0.7), "nose_bridge_height": (0.2, 0.6),
              "lip_height": (0.8, 0.8), "mouth_width": (0.0, 0.8), "brow_ridge": -0.6, "brow_height": (1.1, 1.3), "neck_width": -1.6, "shoulder_width": -1.2,
              "waist_width": -1.0, "hip_width": 0.0, "chest_depth": -0.8, "arm_depth": (-0.7, 0.2), "belly_depth": -1.3, "height": -0.7},
    "man": {"eye_height": 0.4, "eye_width": (1.3, 0.75), "eye_distance": (0.3, 0.95), "eye_tilt": (-0.3, 0.95),
            "ear_length": (-0.3, 0.95), "nose_bend": (-0.05, 1.0), "lip_balance": (0.2, 0.95),
            "jaw_width": (-0.4, 0.5), "cheek_width": (-0.5, 0.6),
            "chin_depth": (-0.5, 0.6, -0.75), "midface_depth": (0.4, 0.35), "nose_width": (0.9, 0.7), "nose_depth": (0.6, 0.7), "lip_height": (0.1, 0.8),
            "mouth_width": (0.2, 0.8), "brow_ridge": 0.8, "brow_height": (1.0, 1.3), "neck_width": -0.2, "shoulder_width": 1.7,
            "waist_width": 0.1, "hip_width": -0.8, "chest_depth": -1.4, "arm_depth": (-0.15, 0.08), "belly_depth": -0.9, "height": 0.7},
}


class _ManDraw(tuple):
    """Keep the stream when a caller copies the look and overrides a measurement."""


LOOKS["man"] = {k: _ManDraw(v) if isinstance(v, tuple) else v for k, v in LOOKS["man"].items()}


def _spread_at(v, pick, height, band, side):
    """The vertex of ``pick`` furthest to one side at a height."""
    near = np.flatnonzero(pick & (np.abs(v[:, 2] - height) < band))
    return near[np.argmax(side * v[near, 0])]


def landmarks(model) -> dict:
    """trait: list of (vertices, axis, sign); the trait is the signed sum of the mean coordinates."""
    v = model.published                                      # the same points as ever, so that nobody's numbers change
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
    skin_all = g("skin_exterior")
    skin = skin_all & face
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

    # finer things about a face. Places are given in millimeters from the middle between the pupils of the average head: out to
    # either side, up; each is the few vertices of skin around the front-most point there.
    middle_of_eyes = v[np.r_[left, right]].mean(0)
    flat = (v - middle_of_eyes) / 0.001
    outside = skin & ~g("mouth_sock") & ~g("eye_sockets")

    def spot(aside, up, side, reach=4.0):
        """Skin at that place of the front view, on one side of the face."""
        d = np.hypot(flat[:, 0] - side * aside, flat[:, 2] - up)
        near = np.flatnonzero(outside & (d < reach) & (flat[:, 1] < 75))
        while not len(near):
            reach *= 1.3
            near = np.flatnonzero(outside & (d < reach) & (flat[:, 1] < 75))
        first = flat[near, 1].min()
        return near[flat[near, 1] < first + 6]

    def both(aside, up, *marks, reach=4.0):
        """The same place left and right: ``marks`` are (axis, sign), axis 0 counted outward."""
        return [(spot(aside, up, s, reach), a, 0.5 * k * (s if a == 0 else 1)) for s in (1, -1) for a, k in marks]

    turned = lambda parts, k: [(p, a, k * s) for p, a, s in parts]
    pupils = lambda axis, sign: [(np.r_[left, right], axis, sign)]
    size = lambda parts: sum(k * v[np.ravel(p).astype(int), a].mean() for p, a, k in parts)
    out["eye_spacing"] = out["eye_distance"] + turned(out["cheek_width"], -float(size(out["eye_distance"]) / size(out["cheek_width"])))
    corners = {s: np.flatnonzero(g("eye_sockets") & (v[:, 0] * s > 0)) for s in (1, -1)}
    out["eye_tilt"] = [part for s, c in corners.items() for part in (([c[np.argmax(v[c, 0] * s)]], 2, 0.5), ([c[np.argmin(v[c, 0] * s)]], 2, -0.5))]
    out["lid_hood"] = both(35, 8.5, (1, -1), (2, -1), reach=3.0) + pupils(1, 1) + pupils(2, 1)
    out["brow_height"] = both(33, 15, (2, 1)) + pupils(2, -1)
    out["brow_tilt"] = both(50, 14, (2, 1)) + both(14, 13, (2, -1))
    out["cheekbone_height"] = both(56, -24, (2, 1), reach=6.0) + pupils(2, -1)
    out["cheekbone_depth"] = both(44, -28, (1, -1), reach=6.0) + pupils(1, 1)
    slant = ((0, 0.8), (1, -0.6))
    out["cheek_hollow"] = turned(both(57, -28, *slant, reach=5.0) + both(46, -92, *slant, reach=5.0), 0.5) + turned(both(53, -64, *slant, reach=6.0), -1)
    out["jaw_corner"] = both(59, -80, (0, 1), (2, -1), reach=5.0) + turned(both(30, -108, (0, 1), (2, -1)) + both(66, -45, (0, 1), (2, -1), reach=5.0), -0.5)
    line = lambda up, reach=1.8: np.flatnonzero(outside & (np.abs(flat[:, 0]) < 1.0) & (np.abs(flat[:, 2] - up) < reach))
    out["nose_bridge_height"] = [(line(-6), 1, -1)] + pupils(1, 1)
    out["nose_bridge_width"] = [(spot(8.5, -14, s, 2.2), 0, s) for s in (1, -1)]
    out["nose_bend"] = [(line(-15), 1, -1), (line(-2.7), 1, 0.45), (line(-30), 1, 0.55)]
    out["nose_lean"] = [(tip, 0, 1), (line(-2.7), 0, -0.5), (line(-58), 0, -0.5)]
    out["nose_tip_height"] = [(tip, 2, 1), (base, 2, -1)]
    seam = lambda lip, pick: [np.flatnonzero(lip)[pick(v[lip, 2])]]
    out["upper_lip"] = [(top_of(up), 2, 1), (seam(up, np.argmin), 2, -1)]
    out["lower_lip"] = [(seam(low, np.argmax), 2, 1), (bottom_of(low), 2, -1)]
    out["lip_balance"] = out["upper_lip"] + turned(out["lower_lip"], -1)
    out["lip_depth"] = [(front(up), 1, -0.5), (front(low), 1, -0.5), (line(-52), 1, 0.5), (line(-90), 1, 0.5)]
    out["philtrum_length"] = [(base, 2, 1), (top_of(up), 2, -1)]
    lip_x = np.where(lips, v[:, 0], 0.0)
    out["mouth_tilt"] = [([int(np.argmax(lip_x))], 2, 0.5), ([int(np.argmin(lip_x))], 2, 0.5), (seam(up, np.argmin), 2, -1)]
    out["midface_length"] = pupils(2, 1) + [(base, 2, -1)]
    out["midface_depth"] = [(base, 1, -1), (line(-2.7), 1, 0.5), (front(g("chin_region") & mid), 1, 0.5)]
    out["forehead_height"] = [(line(56, 3.0), 2, 1), (np.flatnonzero(g("middle_brow_region") & mid), 2, -1)]
    ear = {s: np.flatnonzero(g("ears") & skin_all & (v[:, 0] * s > 0)) for s in (1, -1)}
    out["ear_stand_off"] = [part for s, e in ear.items() for part in
                            ((e[v[e, 0] * s > np.percentile(v[e, 0] * s, 97)], 0, 0.5 * s), (e[v[e, 0] * s < np.percentile(v[e, 0] * s, 10)], 0, -0.5 * s))]

    out["ear_length"] = []
    for e in ear.values():
        ordered = e[np.argsort(v[e, 2])]
        out["ear_length"] += [(ordered[-5:], 2, 0.5), (ordered[:5], 2, -0.5)]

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
    top = [int(np.argmax(v[:, 2]))]
    front_of = lambda height: np.flatnonzero(skin_all & (np.abs(v[:, 0]) < 0.012) & (np.abs(v[:, 2] - height) < 0.008) & (v[:, 1] < float(j["neck"][1])))
    chin_tip = bottom_of(g("chin_region") & mid)
    out["head_height"] = [(top, 2, 1), (chin_tip, 2, -1)]
    out["neck_length"] = [(chin_tip, 2, 1), (front_of(float(j["neck"][2]) - 0.03), 2, -1)]
    legs = np.flatnonzero(g("skin_exterior") & np.isin(names, ["left_leg", "right_leg"]) & (np.abs(v[:, 2] - hips) < 0.015))
    out["leg_length"] = [(legs, 2, 1), ([int(np.argmin(v[:, 2]))], 2, -1), (top, 2, -0.5), ([int(np.argmin(v[:, 2]))], 2, 0.5)]
    # front to back through the middle of both upper arms: 45 to 65% of the way from shoulder to elbow
    parts = []
    for side in ("left", "right"):
        a, b = np.asarray(j[side + "_arm"], float), np.asarray(j[side + "_elbow"], float)
        along = (v - a) @ (b - a) / ((b - a) @ (b - a))
        near = np.flatnonzero((names == side + "_arm") & g("skin") & (np.abs(along - 0.55) < 0.10))
        order = near[np.argsort(v[near, 1])]
        parts += [(order[-6:], 1, 0.5), (order[:6], 1, -0.5)]
    out["arm_depth"] = parts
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


def settled(wanted: dict, seed: int = 0, variety: float = 0.5, *, body=False) -> dict:
    """The traits with every pair (middle, spread) turned into the one number this seed has; a third number is the lowest it may get. The spread is that
    of the usual ``variety`` of 0.5. A draw gives way when the caller already sets the same distances."""
    body_seed = seed
    if not body and any(isinstance(v, _ManDraw) for v in wanted.values()):
        seed = face_seed("man", seed)
    def luck(name):
        # The arm is the only body measurement with a spread in the plain looks.
        stream = body_seed if name == "arm_depth" else seed
        rng = np.random.default_rng([stream, 30871, crc32(name.encode())])
        return float(np.clip(rng.standard_normal(), -1.8, 1.8))

    given = {n for n, v in wanted.items() if not isinstance(v, (tuple, list))}
    out = {}
    for name, value in wanted.items():
        if name in given:
            out[name] = value
            continue
        # Do not fit three measures of the same two distances. A named spacing or lip wins over the draw.
        if name == "eye_distance" and "eye_spacing" in wanted and "cheek_width" in wanted:
            continue
        if name == "cheek_width" and {"eye_spacing", "eye_distance"} <= given:
            continue
        if name == "lip_balance" and ("upper_lip" in wanted or "lower_lip" in wanted):
            continue
        if name == "lip_height" and len(given & {"upper_lip", "lower_lip", "lip_balance"}) >= 2:
            continue
        draw = luck(name)
        # Some of the breadth of a face goes with the distance between the pupils.
        # Share the luck, so that asking for a different cheek leaves the other draws alone.
        if name == "eye_distance":
            draw = np.clip(0.9 * draw + 0.44 * luck("cheek_width"), -1.8, 1.8)
        out[name] = float(max(value[0] + value[1] * 2 * variety * draw, *value[2:], -9.0))
    return out


def face_seed(look, seed):
    """Keep the old body draws. Give the two faces separate streams."""
    return seed + (1 << 32) if look == "man" else seed


def design(model, wanted: dict | str, seed: int = 0, variety: float = 0.5) -> np.ndarray:
    """Identity numbers of the most ordinary person with the ``wanted`` traits (see the head of this file).
    ``wanted`` may be the name of one of ``LOOKS``."""
    if isinstance(wanted, str):
        wanted = LOOKS[wanted]
    # Fit the body as before. The extra draws may spend only the face coefficients.
    extra = {"eye_width", "eye_distance", "eye_tilt", "ear_length", "nose_bend", "lip_balance"}
    separate = {k: wanted[k][0] for k in extra if isinstance(wanted.get(k), (tuple, list))}
    original = wanted
    wanted = settled(original, seed, variety, body=True)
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
        target = np.array(list(wanted.values()), float)
        if separate:
            base = target.copy()
            for i, name in enumerate(wanted):
                if name in separate:
                    base[i] = separate[name]
            keep = [n not in separate or n in ("eye_width", "eye_distance") for n in wanted]
            z += np.linalg.lstsq(A[keep], base[keep] - A[keep] @ z, rcond=None)[0]
            face = _part(model, "face_")
            if any(isinstance(v, _ManDraw) for v in original.values()):
                other = face_seed("man", seed)
                target = np.array(list(settled(original, seed, variety).values()), float)
                z[face] = variety * np.random.default_rng([other, 51907]).standard_normal(len(face))
            # Keep the nose from stretching as the eyes move apart.
            if "nose_length" not in wanted:
                nose = change[names.index("nose_length")]
                A = np.vstack([A, nose / np.linalg.norm(nose)])
                target = np.append(target, A[-1] @ z)
            z[face] += np.linalg.lstsq(A[:, face], target - A @ z, rcond=1e-6)[0]
        else:
            z += np.linalg.lstsq(A, target - A @ z, rcond=None)[0]
    return _to_identity(model, z).astype(F)
