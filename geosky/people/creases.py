"""Distances on the expressed face. Turn them into relief only after subdivision."""
from dataclasses import dataclass
from functools import reduce
from operator import mul

import numpy as np

from ..paramset import P, ParamSet
from .surface import MM, step

MOUTH = ("nasolabial", "marionette", "chin")
FOLDS = MOUTH + ("crow_0", "crow_1", "crow_2", "lid", "trough", "brow", "forehead_0", "forehead_1",
                 "forehead_2", "lip_0", "lip_1", "lip_2", "lip_3", "neck_0", "neck_1")


@dataclass
class CreaseParams(ParamSet):
    depth: float = P(0., 0., 2., "Strength of the folds, including those made by a smile.")
    sharpness: float | None = P(None, 0., 1., "How tightly the skin turns at the bottom of a fold.")
    sex: str = P("woman", None, None, "Woman or man.", choices=("woman", "man"))
    age: float = P(25., 20., 85., "Age in years.")
    lean: float = P(0., -1., 1.5, "Leanness, as in SculptParams.")
    seed: int = P(0, 0, None, "Who has early or deep folds.")


def depths(age, lean, seed, sex):
    """Peak profile scales in mm at rest. Some faces line early, a few barely line at all."""
    early, wear = np.random.default_rng(seed).random(2)
    old = step(age, 24, 80) + .15 * step(age, 30, 45) * step(age, 65, 45)
    amount = .09 + .16 * lean + .04 * (sex == "man") + .42 * early**6
    amount += old * (.68 + .12 * wear) * step(early, .01, .08)
    rest = float(np.clip(amount, .04, 1.1))
    # Ease in even on people whose cheeks already have a deep fold at 25.
    strength = np.interp(age, [25, 30, 35, 45, 60, 80], [0., .16, .38, .78, .94, 1.08])
    return {"strength": float(strength), "nasolabial": 1.72 * rest, "marionette": 1.85 * rest * (.46 + .54 * old),
            "chin": .47 * rest, "brow": .105 * rest, "crow": .20 * rest}


def _curve(points, controls, depth, width, sharpness):
    """Cubic in a local plane, running down with the cheek on the right. Units are mm."""
    # Only project points within reach of the profile and its falloff.
    lo, hi = np.min(controls, axis=0), np.max(controls, axis=0)
    near = ((points >= lo - 30*width) & (points <= hi + 30*width)).all(1)
    out = np.zeros((len(points), 3))
    points = points[near]
    t = np.linspace(0., 1., 25)[:, None]
    line = np.hstack(((1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3)) @ controls
    edges = np.diff(line, axis=0)
    gap = points[:, None] - line[:-1]
    u = (gap * edges).sum(2) / np.maximum((edges * edges).sum(1), 1.e-9)
    delta = gap - np.clip(u, 0, 1)[..., None] * edges
    i = (delta * delta).sum(2).argmin(1)
    rows = np.arange(len(i))
    along = (i + u[rows, i]) / len(edges)
    dx, dz = edges[i].T
    x, z = gap[rows, i].T
    across = (dx*z - dz*x) / np.maximum(np.hypot(dx, dz), 1.e-6)
    amount = np.interp(along, np.linspace(0, 1, len(depth)), depth)
    tight = sharpness * (0.65 + 0.35 * step(amount, 0., max(depth) + 1.e-8))
    out[near] = np.column_stack((across / width, amount, tight))
    return out


def fields(figure, upright, places, controls, params, *, mouth_only=False):
    """For each vertex give distance across the fold, scale in mm and a shape control.
    The third number sets how sharply the skin turns at the foot of the mound.
    Use upright expressed vertices and settled controls by name.
    """
    p = params
    if not p.depth:
        return {}
    controls = {key: max(0., value) for key, value in controls.items()}
    v = upright / MM
    lips = figure["upper_lip"] | figure["lower_lip"]
    base = depths(p.age, p.lean, p.seed, p.sex)
    result = {key: np.zeros_like(v) for key in ("nasolabial", "marionette")}
    lower = v[places["lower_lip"]]
    center = lower.mean(0)
    near = figure["skin_exterior"] & (np.linalg.norm(v - center, axis=1) < 210)
    rows = np.flatnonzero(near)
    x, y, z = (v[rows] - center).T
    free = (~lips[rows]) * step(y, 60, 39)
    rng = np.random.default_rng(p.seed)
    lean = p.lean
    old = step(p.age, 57, 81)
    bend = rng.uniform(3.4, 4.8)
    sharp = p.sharpness
    if sharp is None:
        luck = np.random.default_rng([p.seed, 14]).uniform(-.105, .105)
        sharp = np.clip(.12 + .34 * step(p.age, 28, 83) + .10 * lean + luck, 0, 1)
    tight = .55 + .67 * sharp
    fine = np.random.default_rng([p.seed, 37])
    curves = np.random.default_rng([p.seed, 38])
    if not mouth_only:
        brow = np.mean([v[places["brow_inner_" + name]].mean(0) for name in ("left", "right")], axis=0) - center
        top_lip = v[places["upper_lip"], 2].max() - center[2]
        low_lip = lower[:, 2].min() - center[2]
        wear = .52 * base["nasolabial"] + .18 * old

    for name, sign in (("left", 1), ("right", -1)):
        def mark(part):
            return v[places[part + "_" + name]].mean(0) - center

        def add(key, points, line, amounts, width, mask):
            a = _curve(points[side], line, amounts, width, tight)
            if key.startswith("lip_"):
                a[:, 2] *= .62
                a[:, 1] *= .68
            if key == "trough":
                a[:, 2] *= .58
            a[:, 1] *= p.depth * mask[side] * step(abs(a[:, 0]), 24, 18)
            if key not in result:
                result[key] = np.zeros_like(v)
            result[key][rows[side]] = a

        side = x >= 0 if sign == 1 else x < 0
        smile = controls.get("smile_" + name, 0.)
        lift = .72 * smile + .38 * controls.get("cheek_raise", 0.)
        wing, back, top = mark("nostril")
        corner, _, end = mark("corner")
        # The nostril mark lies at the widest part of the wing.
        wing, corner = sign * wing - 8., sign * corner
        out = sign * x
        clear = free * step(out, 8, 16)
        frown = controls.get("frown", 0.)
        shift, depth, length, curl, tuck = rng.uniform(-1, 1, 5)

        # Start behind the wing. The cheek bows out between there and the
        # mouth, then turns nearly vertical as it passes the corner.
        span = max(top + 8 - end, 14)
        t = (top + 8 - z) / span
        pull = step(lift, .18, .97)
        reach = corner + 12 + 2.5 * lift + shift - wing - .9 * pull
        bow = bend + 1.7 * lift + .6 * shift
        arc = np.pi * np.clip(t, 0, 1)
        curl = .55 + .4 * curl
        path = wing + reach*t + bow*np.sin(arc) + curl*np.sin(2*arc)
        # Project the horizontal distance onto the normal of the path.
        slope = (reach + np.pi * (bow*np.cos(arc) + 2*curl*np.cos(2*arc))) / span
        d = (out - path) / np.hypot(1., slope)
        d *= 1 + .16 * pull * (1 - old) * step(abs(d), 7., 2.)
        # Let the top of the mound rise farther up the cheek than its foot.
        spread = step(d, 0, 15)
        tail = .91 + .38*old + .07*lean + .06*length + .16*step(-lean, .45, 1.)
        along = step(t, -.05 - .40*spread, .22) * step(t, tail, .30)
        # Let the smile die away while the fold still runs down the cheek.
        along *= 1 - step(lift, .06, .45) * step(t, .54 + .03 * pull, .96 + .13 * pull)
        along *= step(y - back, -6, 1)  # the front of the nose stays smooth
        strength = (base["nasolabial"] + .54 * lift + .14 * frown) * (1 + .09*depth)
        # Short stretches open out where the cheek carries less tension.
        slack = step(abs(t - .52 - .09*shift), .16, .02)
        turn = .55 + .67*sharp * step(t, -.06, .19) * step(t, tail, .43) * (1 - .52*slack)
        # Smiling draws the cheek tight against the hollow. Keep the
        # ends soft and leave an explicit choice of sharpness alone.
        if p.sharpness is None:
            turn += pull * (1.12 - turn) * step(t, .04, .26) * step(t, 1., .62)
        result["nasolabial"][rows[side]] = np.column_stack(
            (d, strength * along * p.depth * clear, turn))[side]

        # The tuck is close to the corner. The pouch outside it fills out
        # lower down, with a gentler turn as it meets the jaw.
        down = end - z
        extent = 23 + 2*tuck + 2*lean + 3*old
        u = down / extent
        # Bow out from the dimple, then follow the chin back in.
        arc = np.pi * np.clip(u, 0, 1)
        path = corner + .6 + (3 + frown)*u + (5.4 + shift)*np.sin(arc)
        d = out - path
        spread = step(d, 0, 9)
        along = step(down, -1 - 12*spread, 8 + 5*spread) * step(u, 1., .31 + .12*spread)
        pouch = (base["marionette"] * (1 - .06*lift) + .45*frown) * (1 - .08*depth)
        # A break in the tuck, without a dent in the flesh beside it.
        slack = step(abs(u - .46 - .09*tuck), .17, .02)
        along *= .86 * (1 - .66*slack*step(abs(d), 6, 1))
        turn = .55 + .53*sharp * step(down, 1., 7.) * step(u, .83, .33) * (1 - slack)
        result["marionette"][rows[side]] = np.column_stack(
            (d, pouch * along * p.depth * clear, turn))[side]
        if mouth_only:
            continue
        # The skin wraps round the temple. Measure back as well as across.
        rim = v[places["rim_" + name]] - center
        eye = rim[(sign * rim[:, 0]).argmax()]
        across = .75 * sign * (x - eye[0]) + .66 * (y - eye[1])
        temple = np.column_stack((across, z - eye[2]))
        squint = controls.get("squint", 0.)
        for k, slope in enumerate((-.49, -.13, .26)):
            slope += fine.uniform(-.06, .06)
            reach = (24, 28, 21)[k] + fine.uniform(-3, 3)
            reach -= 6 * pull * (1 - old)
            add("crow_" + str(k), temple, [(2, slope*3), (9, slope*6),
                (15, slope*11 - 1), (reach, slope*reach)],
                np.array([0, .85, 1, .46, 0]) * (base["crow"] + (.20*lift + .14*squint) * (1 - .33*pull)),
                .84, free * step(out, abs(eye[0])-2, abs(eye[0])+3))

        # Follow the lower lid when it rises. The lower edge of the bag
        # stays closer to the bone and runs down from the inner corner.
        lx, _, lz = mark("lower_lid")
        local = np.column_stack((out - abs(lx), z - lz))
        add("lid", local, [(-12, 1), (-5, -6), (7, -6), (17, 2)],
            np.array([0, .8, 1, .6, 0]) * (.18*wear + .11*lift + .12*squint), 1., free)
        add("trough", local, [(-13, 0), (-8, -10), (4, -13), (17, -5)],
            np.array([0, 1, .87, .38, 0]) * (.14*wear + .08*lift), 1.85, free)
        front = np.column_stack((out, z - brow[2]))
        add("brow", front, [(6+shift, 18), (2, 9), (4+shift, 1), (3, -8)],
            np.array([0, .54, 1, .5, 0]) * (base["brow"] + .34*controls.get("brow_lower", 0.) + .12*frown),
            1.15, free * step(out, 0, 2))

        # Short lines pointing away from the red, staggered on each side.
        for i in range(4):
            upper = i < 3
            start = (.21, .43, .68, .49)[i] * corner + fine.uniform(-1.3, 1.3)
            edge = top_lip if upper else low_lip
            edge += (end - edge) * (start / corner)**2
            length = fine.uniform(4.5, 9) * (1 if upper else -.72)
            fan = abs(length) * (.09 + .53*start/corner)
            bend_out = curves.uniform(-1.3, 1.3)
            path = [(start + fan*t + bend_out*4*t*(1-t), edge + length*t) for t in (-.14, .2, .7, 1)]
            power = wear * step(p.age, 37, 80) + controls.get("pucker", 0.)
            add("lip_" + str(i), np.column_stack((out, z)), path,
                np.array([0, .85, 1, .38, 0]) * fine.uniform(.075, .16) * (1 if upper else .42) * power, .47, free)
    # Run from right to left so the round side is the chin.
    bottom = lower[:, 2].min() - center[2] - 8
    front = np.column_stack((x, z))
    chin = _curve(front, [(20, bottom-2), (9, bottom+1), (-9, bottom+1), (-20, bottom-2)],
                  np.array([0, .28, .47, .28, 0]) * (base["chin"] / .47), .95, tight)

    def store(key, a):
        a[:, 1] *= p.depth * free * step(abs(a[:, 0]), 24, 18)
        result[key] = np.zeros_like(v)
        result[key][rows] = a

    chin[:, 2] *= 1 - .26 * step(abs(x - 6*np.sin(bend)), 5., 0.)
    store("chin", chin)
    if mouth_only:
        return result
    # Keep the signed distance continuous across the middle of the face.
    # The brows lift independently, so only the strength varies by side.
    raised = controls.get("brow_inner_up", 0.) + np.where(x > 0, controls.get("brow_outer_up_left", 0.),
                                                          controls.get("brow_outer_up_right", 0.))
    for i, high in enumerate((13, 21, 30)):
        wave = fine.uniform(-1.4, 1.4) + fine.uniform(.6, 1.6)*np.cos(x/7 + fine.uniform(-1, 1))
        d = z - brow[2] - high + .002*x*x + wave
        amount = (.24*wear + .22*raised) * step(abs(x), 50-i*4, 18)
        amount *= .72 + .28*np.sin(.13*x + fine.uniform(0, 6))
        store("forehead_" + str(i), np.column_stack((d, amount, np.full_like(d, .55))))

    chin_z = v[places["chin"], 2].min() - center[2]
    for i, drop in enumerate((31, 55)):
        d = z - chin_z + drop - .16*(y-55) + 1.7*np.cos(.09*x+i)
        amount = (.42 + .07*np.sin(x/11 + i)) * wear * step(abs(x), 63, 31) * step(y, 130, 83) * step(y, 18, 39)
        ring = np.column_stack((d/1.55, amount*p.depth, np.full_like(d, tight)))
        result["neck_" + str(i)] = np.zeros_like(v)
        result["neck_" + str(i)][rows] = ring
    return result


def _profile(name, d, depth, shape, ramp, multiply, add, absolute):
    """Turn the soft hollow into two sloping walls meeting at zero."""
    hard = ramp(shape, .55, 1.22)
    if name in MOUTH or name == "brow":
        # The slope at zero survives on both sides. Round off at the rim.
        scale = 2.4 if name in MOUTH[:2] else (.48 if name == "chin" else .12)
        narrow = add(2.62, multiply(-1.62, ramp(depth, 0., scale)))
        # Smoothstep runs from one half at the foot to zero at the rim.
        wall = ramp(multiply(absolute(d), narrow), 1., -1.)
        valley = multiply(wall, add(.8, multiply(2.4, wall)))
        soft = multiply(ramp(d, -1.65, 0.), ramp(d, 1.65, 0.), add(1., multiply(-1., hard)))
        edge = multiply(valley, hard)
        cut = add(soft, edge)
    else:
        t = multiply(d, add(1., multiply(5., hard, hard)))
        cut = multiply(ramp(t, -1.65, 0.), ramp(t, 1.65, 0.))
    if name in ("nasolabial", "marionette"):
        lower = name == "marionette"
        rise = add(multiply(.42 if lower else .62, ramp(d, -.4, 5.)),
                   multiply(.72, ramp(d, -1., 11. if lower else 12.)))
        mound = multiply(rise, ramp(d, 24. if lower else 30., 7.))
        # Bring the first millimetre of the roll up against the valley.
        rim = multiply(.081, hard, ramp(d, 0., .95), ramp(d, 2., .95))
        roll = multiply(.23, hard, ramp(depth, 1., 2.3), ramp(d, 0., 1.8), ramp(d, 6., 1.8))
        mound = add(mound, rim, roll)
        if lower:
            # A shallow hollow still reads at a distance where the cut is lost.
            hollow = multiply(ramp(d, -2.1, 0.), ramp(d, 2.6, 0.))
            broad = multiply(hollow, add(.54, multiply(-.54, hard)))
            groove = multiply(-.19, shape, add(broad, multiply(.46, cut), multiply(.61, edge)))
        else:
            groove = add(multiply(-.09, shape, soft), multiply(-.22, ramp(shape, .97, 1.22), edge), multiply(-.055, edge))
        return multiply(depth, MM, add(mound, groove))
    if name == "chin":
        roll = multiply(ramp(d, -.45, 6.), ramp(d, 18., 6.))
        hollow = multiply(ramp(d, -8., 0.), ramp(d, 3., 0.))
        return multiply(depth, MM, add(roll, multiply(-.34, hollow), multiply(-.32, cut)))
    shoulder = multiply(ramp(d, -2., 1.), ramp(d, 5., 1.))
    hollow = multiply(ramp(d, -3., 0.), ramp(d, 2., 0.))
    return multiply(depth, MM, add(multiply(.37, shoulder), multiply(-.42, hollow), multiply(-.62, cut)))


def overhang(d, depth, shape, ramp=step, multiply=lambda *xs: reduce(mul, xs)):
    """Draw the cheek over the foot only where there is a tall, steep wall."""
    return multiply(.39*MM, ramp(depth, 1.35, 2.7), ramp(shape, .98, 1.22),
                    ramp(d, 0., .41), ramp(d, 3.4, .41))


def height(fields, lips):
    """Outward displacement in meters. Interpolate the union of the lip masks along with the triples."""
    total = np.zeros_like(lips, dtype=float)
    for name, values in fields.items():
        active = values[:, 1] > 0
        total[active] += _profile(name, *values[active].T, step, lambda *xs: reduce(mul, xs), lambda *xs: sum(xs), abs)
    return total * step(lips, .36, .04)


def shader(g, names, lips):
    """Height for skin.py's graph, with FLOAT_VECTOR point attributes named fold_<name>."""
    heights = [_profile(name, *g.xyz(g.attr("fold_" + name, "Vector")),
                        g.ramp, g.mul, g.add, lambda x: g.math("ABSOLUTE", x)) for name in names]
    return g.mul(g.add(*heights), g.ramp(lips, .36, .04)) if heights else 0.
