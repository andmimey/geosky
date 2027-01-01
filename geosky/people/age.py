"""What the years do to a person, from one number: the shape of the face, the skin and the hair. NumPy only.

    identity = age.older(model, identity, 65)        # the part that people's faces differ in anyway
    figure = age.sag(figure, 65)                      # the part they do not: jowls, bags, hoods, a loose neck
    settings = age.settings(65, "man", seed=3)        # {"skin": {...}, "hair": {...}, "eyes": {...}} for what is not given

``person.build(age=65)`` does all three. A person is made as someone of 25; everything here is a change from that, so the same
identity stays the same person. ``older`` moves a few places of the face (``MOVES``) by the most ordinary change of GNM's
identity numbers that does it, and holds the eyes, the skull and the body where they are. ``sag`` presses and pulls soft spots.

The amounts are set by eye to agree with what is usually described for aging faces; they are not measurements.
Adults only: 20 to 85. Not done: teeth, a bent back and weight.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import creases, sculpt
from .surface import MM, Figure, step, vertex_normals

F = np.float32
YOUNGEST, OLDEST = 20, 85


def _check(years) -> float:
    if not YOUNGEST <= years <= OLDEST:
        raise ValueError(f"age is {years}; people here are adults from {YOUNGEST} to {OLDEST}")
    return float(years)


def loose(years) -> float:
    """How far the face has sunk: 0 at 25, 1 at 85, faster after 45."""
    return float(np.interp(_check(years), [20, 25, 35, 45, 55, 65, 75, 85], [-0.03, 0.0, 0.09, 0.26, 0.45, 0.66, 0.85, 1.0]))


# ---------------------------------------------------------------- what the body's own numbers can do
#: place: millimeters (outward, back, up) it moves by 85. Both sides alike.
MOVES = {
    "corner": (-0.5, 1.0, -2.5), "upper_lip_top": (0, 1.6, -3.4), "lower_lip_low": (0, 1.2, 1.8),
    "upper_lip_low": (0, 1.2, -1.0), "lower_lip_top": (0, 1.2, -0.9), "nose_tip": (0, -0.8, -3.2),
    "nostril": (1.2, 0, -1.2), "lobe": (0.5, 0, -5.0), "cheek": (-0.5, 1.8, -2.6), "hollow": (-1.6, 0.6, -1.0), "temple": (-1.5, 0, 0),
    "jowl": (1.8, 0, -3.2), "brow_outer": (0, 0.4, -2.6), "brow_inner": (0, 0.0, -0.8), "chin_tip": (0, -0.6, -0.4),
}


#: how much the solve minds stretching the corners of the mouth
EVEN = 400.0


def places(model) -> dict:
    """Vertices of the places in ``MOVES`` as {name: (left, right)}, found on the average head; one in the middle is given twice."""
    v = model.template
    g = lambda name: model.group(name) > 0
    x, y, z = v.T
    skin = g("skin_exterior") & g("head")
    eye = v[g("pupils") & (x > 0)].mean(0)
    lips = g("upper_lip") | g("lower_lip")
    mouth, wide = v[lips, 2].mean(), x[lips].max()
    chin = g("chin_region")
    low, front = z[chin].min(), y[chin].min()
    nose = g("nose_region")
    tip = np.flatnonzero(nose)[y[nose].argmin()]
    middle = np.abs(x) < 0.0035

    def near(side, across, height, radius=0.005):
        """The skin of the face, seen from outside, about a place in the front view."""
        d = np.hypot(x * side - across, z - height) + 10 * (~skin | (y > eye[1] + 0.075) | g("ears"))
        return np.flatnonzero(d < max(radius, d.min() + 0.001))

    out = {}
    for name, (across, height, radius) in {
            "cheek": (eye[0] + 0.010, eye[2] - 0.028, .007), "hollow": (eye[0] + 0.020, mouth + 0.012, .007), "temple": (eye[0] + 0.031, eye[2] + 0.022, .008),
            "jowl": (wide + 0.008, low + 0.012, .006)}.items():
        out[name] = tuple(near(s, across, height, radius) for s in (1, -1))
    both = lambda pick: (pick, pick)
    for s in (1, -1):
        here = x * s > 0
        for name, pick in {
                "corner": lips & (x * s > wide - 0.0015), "nostril": nose & (z < z[nose].min() + 0.016) & (x * s > x[nose & (z < z[nose].min() + 0.016)].max() - 0.003),
                "lobe": g("ears") & here & (z < z[g("ears")].min() + 0.006),
                "brow_outer": (g("left_brow_region") | g("right_brow_region")) & (x * s > eye[0] + 0.008),
                "brow_inner": (g("left_brow_region") | g("right_brow_region")) & here & (x * s < eye[0] - 0.008)}.items():
            out.setdefault(name, []).append(np.flatnonzero(pick))
    up, down = g("upper_lip") & middle, g("lower_lip") & middle
    out["upper_lip_top"], out["lower_lip_low"] = both(np.flatnonzero(up & (z > z[up].max() - 0.002))), both(np.flatnonzero(down & (z < z[down].min() + 0.002)))
    # where the lips meet, seen from the front
    wider, front_of = np.abs(x) < 0.010, lambda pick: pick & (y < y[pick].min() + 0.006)
    up, down = front_of(g("upper_lip") & wider), front_of(g("lower_lip") & wider)
    out["upper_lip_low"], out["lower_lip_top"] = both(np.flatnonzero(up & (z < z[up].min() + 0.0012))), both(np.flatnonzero(down & (z > z[down].max() - 0.0012)))
    out["nose_tip"], out["chin_tip"] = both(np.array([tip])), both(np.flatnonzero(chin & (np.abs(x) < 0.008) & (y < front + 0.003)))
    return out


def _direction(model) -> np.ndarray:
    """The change of the identity numbers from 25 to 85."""
    if getattr(model, "_older", None) is None:
        n = model.identity_dim
        face = np.array([str(name).startswith("face_") for name in model.identity_names])

        def basis_at(rows):
            out = np.zeros((n, len(rows), 3))
            for cols, moved, b in model.id_blocks:
                moved = np.arange(model.nv)[moved]
                _, here, there = np.intersect1d(rows, moved, return_indices=True)
                out[np.ix_(np.arange(n)[cols], here)] = np.asarray(b).reshape(-1, len(moved), 3)[:, there]
            return out[face]

        def basis_at_all(rows):
            once, back = np.unique(rows, return_inverse=True)
            return basis_at(once)[:, back]

        held = np.zeros(model.nv, bool)                                  # the eyes, the teeth, the skull and the neck stay
        for name in ("eyes", "eye_sockets", "teeth", "forehead_region"):
            held |= model.group(name) > 0
        held |= (model.group("head") > 0) & (model.template[:, 1] > model.template[model.group("ears") > 0, 1].max())
        held = np.flatnonzero(held)[::3]
        still = basis_at(held).reshape(face.sum(), -1) / MM
        H = np.eye(face.sum()) + 1.5 * still @ still.T / len(held)
        # the thin skin at the corners of the mouth moves as one piece, or it would crumple
        v, lips = model.template, (model.group("upper_lip") > 0) | (model.group("lower_lip") > 0)
        about = np.min([np.linalg.norm(v - v[np.unique(pick)].mean(0), axis=1) for pick in places(model)["corner"]], axis=0) < 0.012
        about &= lips | (model.group("skin_exterior") > 0)
        q = model.quads[about[model.quads].all(1)]
        a, b = np.unique(np.sort(np.stack([q, np.roll(q, 1, 1)], -1).reshape(-1, 2), 1), axis=0).T
        length = np.maximum(np.linalg.norm(v[a] - v[b], axis=1), 0.0004)
        uneven = ((basis_at_all(a) - basis_at_all(b)) / length[None, :, None]).reshape(face.sum(), -1)
        H += EVEN * uneven @ uneven.T / len(a)
        A, t = [], []
        for name, sides in places(model).items():
            for k, pick in enumerate(sides):
                move = basis_at(np.unique(pick)).mean(1) / MM
                for axis, amount in enumerate(MOVES[name]):
                    if name in ("upper_lip_top", "lower_lip_low", "upper_lip_low", "lower_lip_top", "nose_tip", "chin_tip") and (k or axis == 0):
                        continue
                    A.append(move[:, axis])
                    t.append(amount * (1 - 2 * k if axis == 0 else 1))
        A, t = np.array(A), np.array(t)
        K = np.linalg.solve(H, A.T)
        z = K @ np.linalg.solve(A @ K + 0.03 * np.eye(len(t)), t)        # nearly what is asked, by the most ordinary change
        model._older = np.zeros(n)
        model._older[face] = z
        model._older_got = A @ z, t
    return model._older


def older(model, identity, years) -> np.ndarray:
    """The identity numbers of the same person at ``years``."""
    identity = np.zeros(model.identity_dim) if identity is None else np.asarray(identity, float)
    return (identity + loose(years) * _direction(model)).astype(F)


# ---------------------------------------------------------------- what they cannot do
def sag(figure: Figure, years, amount: float = 1.0, aging: float = 1.0, *, seed=0, look="woman") -> Figure:
    """The same person with the soft parts sunk. Use it before ``eyes.settle``, which fits the lids to the eyes again."""
    seen = face_age(_check(years), aging, seed, look)
    k = (wear(seen) if years > 25 and aging else loose(years)) * amount
    if abs(k) < 1e-6:
        return figure
    extra = seen > 25
    bag = .35 + 1.05 * np.random.default_rng([seed, 52]).random()**4
    v = figure.rest.astype(float)
    x, y, z = v.T
    soft = np.zeros(len(v), bool)
    soft[np.unique(figure.quads[figure.faces("skin")])] = True
    soft |= figure["upper_lip"] | figure["lower_lip"]
    n = vertex_normals(v, figure.quads)
    lips = figure["upper_lip"] | figure["lower_lip"]
    chin, nose, ears = figure["chin_region"], figure["nose_region"], figure["ears"]
    low, mouth, base = z[chin].min(), z[lips].mean(), z[nose].min()
    outside = figure["skin_exterior"] & ~ears
    move = np.zeros_like(v)

    def on(side, across, height, back=0.09):
        """The point of the skin in front of a place in the front view."""
        d = np.hypot(x * side - across, z - height) + 10 * ~(outside & (y < y[nose].min() + back))
        near = np.argsort(d)[:4]
        return v[near[y[near].argmin()]]

    def press(line, radius, out=0.0, shift=(0, 0, 0), side=1, where=None):
        """Move the skin about a line of points: ``out`` along its normal and ``shift`` (outward, back, up), in millimeters."""
        line = np.atleast_2d(np.asarray(line, float))
        far = np.linalg.norm(v - line[0], axis=1)
        for a, b in zip(line, line[1:]):
            t = np.clip((v - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            far = np.minimum(far, np.linalg.norm(v - a - t[:, None] * (b - a), axis=1))
        w = np.exp(-(far / radius) ** 2) * soft * (1 if where is None else where)
        move[:] += w[:, None] * (n * out + np.array([shift[0] * side, shift[1], shift[2]])) * MM

    for s in (1, -1):
        here = x * s > 0
        eye = v[figure["pupils"] & here].mean(0)
        ex, ez = eye[0] * s, eye[2]
        wide = (x * s)[lips].max()
        corner = v[lips & (x * s > wide - 0.0015)].mean(0)
        # the cheek slides down over the jaw beside the chin, and leaves a dent before it
        press(on(s, wide + .010, low + .012), .013, 1.8, (0.8, 0, -4.0), s)
        press(on(s, wide - .003, low + .009), .006, -1.8, (0, 0, 0.8), s)
        # the fold from nose to mouth: full above, and on below the corner of the mouth
        press([on(s, wide - .002, base + .004), on(s, wide + .009, mouth + .006)], .0085, 1.9, (0, 0, -1.4), s)
        press([corner + [.002 * s, 0, -.003], on(s, wide + .002, mouth - .017)], .0060, -.35 if extra else -1.0, (0, 0, 0), s)
        press(on(s, ex + .021, mouth + .010), .016, -1.0, (0, 0, 0), s)
        # under the eye: a bag, and the rim of the bone below it
        if extra:
            # A crescent close to the lid. The hollow below blends into the cheek.
            dx, dz = (x*s - ex) / MM, (z - ez) / MM
            arc = dz + 10.8 - .028 * (dx - 1)**2
            mask = step(abs(dx - 1), 16, 6) * step(y - eye[1], .040, .016) * outside * soft
            roll = bag * np.exp(-(arc / 3.2)**2)
            hollow = (.78 + .85 * step(seen, 35, 48) * step(seen, 63, 51)) * np.exp(-((arc + 5.6) / 6.3)**2)
            move += n * (MM * mask * (roll - hollow))[:, None]
            # Let the inner brow settle too, without drawing it toward the nose.
            press(on(s, ex - .014, ez + .019), .014, shift=(.45, 0, -2.55), side=s)
        else:
            press([on(s, ex - .007, ez - .0125), on(s, ex + .007, ez - .0125)], .0050, 1.7, (0, 0, -0.8), s)
            press([on(s, ex - .012, ez - .0175), on(s, ex - .001, ez - .0215), on(s, ex + .011, ez - .0200)], .0050, -1.6)
        # above it: hollow toward the nose, a hood toward the temple
        press(on(s, ex - .008, ez + .012), .0060, -2.2, (0, 0, 0), s)
        press([on(s, ex + .005, ez + .0125), on(s, ex + .015, ez + .0070)], .0060, 0.8, (0, 0, -2.6), s)
        press(on(s, ex + .034, ez + .024), .020, -0.7, (0, 0, 0), s)
        if extra:
            # Pull both edges together at the outer corner, away from the pupil.
            rim = figure["eye_sockets"] & here
            tip = v[rim][(x[rim]*s).argmax()]
            near = np.linalg.norm(v - tip, axis=1)
            move[:, 2] -= 1.55 * MM * np.exp(-(near/.009)**2) * (soft | rim)
            press(on(s, ex + .011, ez + .010), .008, .65, (0, 0, -1.15))
            press(on(s, ex + .034, ez + .024), .018, -.85)
            press(on(s, ex + .020, mouth + .008), .018, -1.25)
            press(on(s, wide + .012, low + .014), .015, .85, (0, 0, -1.5))
        lobe = ears & here
        press(v[lobe & (z < z[lobe].min() + .004)].mean(0), .010, 0, (0.3, 0, -3.5), s)
        # two cords in the neck
        neck = [on(s, .011, low - d, .16) for d in (.022, .040, .062)]
        press(neck, .008 if extra else .005, .85 if extra else 2.4, (0, 0, 0), s)
    press(on(1, 0, base + .010), .009, 0.4, (0, -0.4, -1.8), where=nose)
    under = v[np.flatnonzero(outside)[np.argmin(np.linalg.norm(v[outside] - [0, y[chin].min() + .034, low - .004], axis=1))]]
    press(under, .020, 0.0, (0, -2.0, -5.0))                             # the throat fills the angle under the chin
    # the lips go along evenly, or their thin corners would tear
    near = np.exp(-(np.min([np.linalg.norm(v - v[lips & (x * s > (x * s)[lips].max() - .0015)].mean(0), axis=1) for s in (1, -1)], axis=0) / .009) ** 2)
    near = np.maximum(near, lips) * soft
    rows = np.flatnonzero(near > .02)
    calm = move.copy()
    a, b = np.unique(np.sort(np.stack([figure.quads, np.roll(figure.quads, 1, 1)], -1).reshape(-1, 2), 1), axis=0).T
    ours = (near[a] > .02) | (near[b] > .02)
    a, b = a[ours], b[ours]
    count = np.maximum(np.bincount(np.r_[a, b], minlength=len(v)), 1)[:, None]
    for _ in range(40):
        total = np.column_stack([np.bincount(np.r_[a, b], calm[np.r_[b, a], i], len(v)) for i in range(3)]) / count
        calm[rows] += .6 * near[rows, None] * (total - calm)[rows]
    move = calm
    if extra:
        # Move the lining too. At a given x the two lips turn down together.
        skin = soft | figure["mouth_sock"]
        for s in (1, -1):
            wide = (x * s)[lips].max()
            corner = v[lips & (x * s > wide - .0015)].mean(0)
            dx, dy, dz = (v - corner).T / MM
            w = np.exp(-((dx/12)**2 + (dz/15)**2 + (dy/16)**2))
            lift = 1.95 if look == "man" else .25
            move[:, 2] += MM * lift * w * skin
            pit = np.exp(-(((dx - s*1.8)/3.7)**2 + (dz/3.1)**2 + (dy/6)**2))
            move[:, 1] += MM * .48 * pit * skin
        # Roll the exposed red inward. Compression about a common height
        # preserves the order of the two lips, even on a thin mouth.
        front = y[lips].min()
        w = step(abs(x), .027, .011) * step(y-front, .019, .005) * step(abs(z-mouth), .021, .009) * skin
        move[:, 2] -= w * ((.11 + .08*step(seen, 50, 85))*(z-mouth) + .0011)
        move[:, 1] += w * MM * (.42 + .48*step(seen, 55, 85))
        if look == "man":
            # Leave the bow high enough to show above the seam when a smile stretches it.
            bow = step(z - mouth, 0., .006)
            move[:, 2] += w * MM * 1.65 * bow
            move[:, 1] -= w * MM * .85 * bow
    return replace(figure, vertices=figure.vertices + k * move @ figure.turned(), rest=figure.rest + k * move)


# ---------------------------------------------------------------- skin, hair, eyes
def _onset(years):
    """Bring the first folds forward, leaving young and old faces alone."""
    return 5.5 * step(years, 30, 45) * step(years, 68, 45)


def face_age(years, aging, seed=0, look="woman"):
    """Apparent age of the soft tissue. Let people begin to differ after thirty."""
    luck = np.random.default_rng([seed, 52]).random(2)[1]
    pace = 1 + step(years, 30, 45) * (.22 * (luck - .5) + (.015 if look == "man" else -.015))
    return min(85., 25 + (max(0., years - 25) + _onset(years)) * aging * pace)


def wear(years):
    """Soft tissue changes sooner than the framework of the face."""
    return float(np.interp(years, [25, 30, 35, 45, 55, 65, 75, 85], [0., .045, .14, .51, .61, .70, .86, 1.]))


def settings(years, look: str = "woman", seed: int = 0, aging: float = 1.) -> dict:
    """Skin, hair and eye parameters that go with an age, as {"skin": {...}, "hair": {...}, "eyes": {...}}. ``seed`` makes people differ:
    in how early they go gray and, men, in how much hair they lose."""
    years, k = _check(years), loose(years)
    rng = np.random.default_rng([seed, 85])
    early, luck = rng.normal(0, 4), rng.uniform(0.25, 1.0)
    man = look == "man"
    gray = float(np.interp(years + np.clip(early, -7, 7) + 2 * man, [28, 38, 48, 58, 68, 78, 88], [0, .03, .18, .45, .72, .90, .97]))
    lost = float(np.clip((years - 28) / 50, 0, 1)) * luck if man else 0.0
    hair = {"gray": gray, "density": 1.0 - (.22 if man else .32) * k, "recession": .35 + .65 * min(1.0, 1.3 * lost), "raised": 3.0 + 12.0 * lost + 3 * k,
            "bald": float(np.clip(1.25 * lost - .2, 0, 1)), "bleach": .15 * (1 - k), "brow_full": 1.0 + (.15 if man else -.22) * k, "brow_length": 8.2 + (3.0 if man else -.6) * k,
            "lash_length": 8.8 - 1.8 * k, "lash_density": 1.0 - .35 * k}
    skin = {"age": years / 100, "freckles": float(np.clip(.5 + .35 * k, 0, 1)), "moles": 1.0 + .8 * k, "rough": .05 * k, "veins": 1.0 + .5 * k}
    eyes = {}
    seen = face_age(years, aging, seed, look)
    if aging != 1.:
        skin["aging"] = aging
    if seen > 25:
        # The fine skin texture starts at .42. Let it come in with the first folds.
        skin["age"] += aging * _onset(years) / 100
        strength = creases.depths(seen, 0., seed, look)["strength"]
        skin["creases"] = strength
        w = wear(seen)
        # The ridge tilts as the outer brow sinks. A flatter arch keeps the inner end low.
        hair["brow_arch"] = .45 - .22 * k**1.7
        hair["brow_lower"] = -1. + .8 * k
        hair["brow_inner"] = .65 - .15 * k
        hair["lash_gray"] = .42 * gray * step(seen, 45, 85)
        # A lowered upper lid takes more of the iris than the lower one lets go.
        eyes = dict(upper_cover=1.7 + 1.35*w, lower_cover=.4 - .44*w,
                    fold_height=3.2 - 1.6*w, fold=1. - .24*w, hood=w,
                    lip_color=.42 - .15*w, lip_wet=1. - .38*w, lid_red=.42 - .22*w,
                    pupil=4. - 1.23*w, veins=1. + .70*w, dullness=float(step(seen, 32, 79)),
                    arcus=float(step(seen, 53, 78) * step(rng.random(), .30, .68)))
    return {"skin": skin, "hair": hair, "eyes": eyes}


def defaults(years, look, skin, seed=0):
    """Read the pace and seed before filling the parameters left out of a portrait."""
    values = skin or {}
    if not isinstance(values, dict):
        values = vars(values)
    pace = float(np.clip(values.get("aging", 1.), 0., 1.5))
    # Preserve each caller's original hair draw on the unchanged portraits.
    if years is not None and years > 25 and pace:
        seed = int(values.get("seed", seed))
    defaults = settings(years, look, seed, pace) if years is not None else {"skin": {}, "hair": {}, "eyes": {}}
    if pace:
        defaults["hair"]["brow_balance"] = 1.
    dry = 0.
    if look == "man" and pace:
        # Keep most of the color in the soft border. A full film would undo the fade on older men.
        dry = float(step(years or 25, 40, 28))
        eyes = defaults["eyes"]
        eyes["lip_color"] = eyes.get("lip_color", .42) * (.55 - .30*dry)
        if dry:
            defaults["skin"]["dry_lips"] = dry
            eyes["lip_wet"] = eyes.get("lip_wet", 1.) * (1 - .72*dry)
    if look == "man" and pace and "lips" not in values:
        # The film over the lip adds red too. Keep some contrast as both layers fade.
        m = values.get("melanin", .2)
        tone = sculpt.lip_tone(m, int(values.get("seed", seed)), look)
        fade = step(years or 25, 35, 75)
        defaults["skin"]["lips"] = float((.78 + .14*dry)*tone + .10*fade)
    return defaults


def aged_eyes(base, aged):
    """Lower the lids from their own starting heights and soften the fold."""
    if "fold" not in aged:
        return {**base, **aged}
    values = {**base, **aged}
    for key, start in (("upper_cover", 1.7), ("lower_cover", .4), ("fold_height", 3.2)):
        if key in base:
            values[key] = base[key] + (aged[key] - start)
    values["fold_height"] = max(1.2, values["fold_height"])
    values["fold"] *= base.get("fold", 1.)
    return values


def fill(params, given, defaults):
    """A set of ``params``: ``given`` as a dict (or None) is filled up with ``defaults``; a ready set stays as it is."""
    return params.from_dict({**defaults, **(given or {})}) if given is None or isinstance(given, dict) else given
