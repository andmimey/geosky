"""Interpolate distances on the face before turning them into skin relief.

Person.show writes MOUTH to the skin. The CPU preview can also draw lines
beside the eyes and between the brows, which the material already supplies.
"""
from dataclasses import dataclass
from functools import reduce
from operator import mul

import numpy as np

from ..paramset import P, ParamSet
from .surface import MM, step

MOUTH = ("nasolabial", "marionette", "chin")


@dataclass
class CreaseParams(ParamSet):
    depth: float = P(0., 0., 2., "Strength of the folds, including those made by a smile.")
    sharpness: float = P(1., 0.5, 1.5, "How tightly the skin turns at the bottom of a fold.")
    sex: str = P("woman", None, None, "Woman or man.", choices=("woman", "man"))
    age: float = P(25., 20., 85., "Age in years.")
    lean: float = P(0., -1., 1.5, "Leanness, as in SculptParams.")
    seed: int = P(0, 0, None, "Who has early or deep folds.")


def depths(age, lean, seed, sex):
    """Peak profile scales in mm at rest. Some faces line early, a few barely line at all."""
    early, wear = np.random.default_rng(seed).random(2)
    old = step(age, 24, 80)
    amount = .09 + .16 * lean + .04 * (sex == "man") + .42 * early**6
    amount += old * (.68 + .12 * wear) * step(early, .01, .08)
    rest = float(np.clip(amount, .04, 1.1))
    return {"nasolabial": 1.72 * rest, "marionette": 1.85 * rest * (.46 + .54 * old),
            "chin": .47 * rest, "brow": .38 * rest, "crow": .16 * rest}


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
    v = upright / MM
    lips = figure["upper_lip"] | figure["lower_lip"]
    base = depths(p.age, p.lean, p.seed, p.sex)
    result = {key: np.zeros_like(v) for key in ("nasolabial", "marionette")}
    lower = v[places["lower_lip"]]
    center = lower.mean(0)
    near = figure["skin_exterior"] & (np.linalg.norm(v - center, axis=1) < 115)
    rows = np.flatnonzero(near)
    x, y, z = (v[rows] - center).T
    free = (~lips[rows]) * step(y, 60, 39)
    rng = np.random.default_rng(p.seed)
    lean = p.lean
    old = step(p.age, 57, 81)
    bend = rng.uniform(3.4, 4.8)
    tight = p.sharpness * (1 + .22 * lean)
    for name, sign in (("left", 1), ("right", -1)):
        def mark(part):
            return v[places[part + "_" + name]].mean(0) - center

        def add(key, points, line, amounts, width, mask):
            a = _curve(points[side], line, amounts, width, p.sharpness)
            a[:, 1] *= p.depth * mask[side] * step(abs(a[:, 0]), 24, 18)
            if key not in result:
                result[key] = np.zeros_like(v)
            result[key][rows[side]] = a

        side = x >= 0 if sign == 1 else x < 0
        smile = controls.get("smile_" + name, 0.)
        lift = .72 * smile + .38 * controls.get("cheek_raise", 0.)
        wing, _, top = mark("nostril")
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
        reach = corner + 12 + 2.5 * lift + shift - wing
        bow = bend + 1.7 * lift + .6 * shift
        arc = np.pi * np.clip(t, 0, 1)
        curl = .55 + .4 * curl
        path = wing + reach*t + bow*np.sin(arc) + curl*np.sin(2*arc)
        # Project the horizontal distance onto the normal of the path.
        slope = (reach + np.pi * (bow*np.cos(arc) + 2*curl*np.cos(2*arc))) / span
        d = (out - path) / np.hypot(1., slope)
        # Let the top of the mound rise farther up the cheek than its foot.
        spread = step(d, 0, 15)
        tail = .91 + .38*old + .07*lean + .06*length + .16*step(-lean, .45, 1.)
        along = step(t, -.05 - .40*spread, .22) * step(t, tail, .30)
        strength = (base["nasolabial"] + .54 * lift + .14 * frown) * (1 + .09*depth)
        turn = tight * (1 - .56*step(t, .25, .91)) * (1 - .18*lift)
        result["nasolabial"][rows[side]] = np.column_stack(
            (d, strength * along * p.depth * clear, turn))[side]

        # The tuck is close to the corner. The pouch outside it fills out
        # lower down, with a gentler turn as it meets the jaw.
        down = end - z
        extent = 23 + 2*tuck + 2*lean + 3*old
        u = down / extent
        path = corner + 1.2 + (6 + frown + shift) * (1 - np.exp(-2.6*np.maximum(u, 0)))
        d = out - path
        spread = step(out - corner, 1.5, 10)
        along = step(down, 1.3 - 15*spread, 5.5 + 6*spread) * step(u, 1., .27 + .15*spread)
        pouch = (base["marionette"] * (1 - .06*lift) + .45*frown) * (1 - .08*depth)
        turn = tight * (.54 + .66*step(down, 12., 3.))
        result["marionette"][rows[side]] = np.column_stack(
            (d, pouch * along * p.depth * clear, turn))[side]
        if mouth_only:
            continue
        # At the temple use both sideways and backward distance.
        rim = v[places["rim_" + name]] - center
        eye = rim[(sign * rim[:, 0]).argmax()]
        out = .75 * sign * (x - eye[0]) + .66 * (y - eye[1])
        temple = np.column_stack((out, z - eye[2]))
        squint = controls.get("squint", 0.)
        for k, slope in enumerate((-.39, -.08, .23)):
            reach = (22, 26, 19)[k]
            add("crow_" + str(k), temple, [(4, slope), (9, slope*4),
                (15, slope*11), (reach, slope*reach)],
                np.array([0, .13, .16, .07, 0]) * (base["crow"] / .16 + lift + .5*squint), .29,
                free * step(sign*x, 35, 46))
    # Run from right to left so the round side is the chin.
    bottom = lower[:, 2].min() - center[2] - 8
    front = np.column_stack((x, z))
    chin = _curve(front, [(20, bottom-2), (9, bottom+1), (-9, bottom+1), (-20, bottom-2)],
                  np.array([0, .28, .47, .28, 0]) * (base["chin"] / .47), .95, p.sharpness)

    def store(key, a):
        a[:, 1] *= p.depth * free * step(abs(a[:, 0]), 24, 18)
        result[key] = np.zeros_like(v)
        result[key][rows] = a

    store("chin", chin)
    if mouth_only:
        return result
    brow = np.mean([v[places["brow_inner_" + name]].mean(0) for name in ("left", "right")], axis=0) - center
    bx, _, bz = brow
    line = _curve(front, [(bx-1, bz+16), (bx+1, bz+7), (bx, bz), (bx, bz-10)],
                  np.array([0, .22, .38, .2, 0]) * (base["brow"] / .38 + controls.get("brow_lower", 0.)), .48, p.sharpness)
    store("brow", line)
    return result


def _profile(name, d, depth, shape, ramp, multiply, add):
    """One short dip on the lip side and a longer rise into the cheek."""
    if name in ("nasolabial", "marionette"):
        lower = name == "marionette"
        t = multiply(d, shape)
        rise = add(multiply(.42, ramp(t, -.4, 5.)),
                   multiply(.72, ramp(d, -1., 11. if lower else 13.)))
        mound = multiply(rise, ramp(d, 24. if lower else 30., 7.))
        cut = multiply(.21 if lower else .10, shape, shape)
        groove = multiply(-1., cut, ramp(t, -2.7, 0.), ramp(t, 4., 0.))
        return multiply(depth, MM, add(mound, groove))
    t = multiply(d, shape)
    roll = multiply(ramp(d, -.45, 6.), ramp(d, 18., 6.))
    hollow = multiply(ramp(d, -8., 0.), ramp(d, 3., 0.))
    valley = multiply(ramp(t, -2.8, 0.), ramp(t, 1.25, 0.))
    broad = add(multiply(1.14, roll), multiply(-.29, hollow), multiply(-.19, valley))
    return multiply(depth, MM, broad)


def height(fields, lips):
    """Outward displacement in meters. Interpolate the union of the lip masks along with the triples."""
    total = np.zeros_like(lips, dtype=float)
    for name, values in fields.items():
        active = values[:, 1] > 0
        total[active] += _profile(name, *values[active].T, step, lambda *xs: reduce(mul, xs), lambda *xs: sum(xs))
    return total * step(lips, .36, .04)


def shader(g, names, lips):
    """Height for skin.py's graph, with FLOAT_VECTOR point attributes named fold_<name>."""
    heights = [_profile(name, *g.xyz(g.attr("fold_" + name, "Vector")), g.ramp, g.mul, g.add) for name in names]
    return g.mul(g.add(*heights), g.ramp(lips, .36, .04)) if heights else 0.
