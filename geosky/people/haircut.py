"""Haircuts as a hairdresser makes them: the hair is combed, falls over head and shoulders, is cut, and then styled.

Every hair walks from its root in small steps. At first it goes where the comb laid it, then gravity takes over; the skin, and the hair
that grows further down, hold it off. Where it falls it is cut: at an outline (``edge``), and higher up by the layers (``layer``, where
the shortest of them ends). Waves run through whole locks. All of that is in the upright head's axes, in meters.
"""

from __future__ import annotations

import numpy as np

from .surface import MM, Nearest, Noise, step, unit, vertex_normals


#: what a cut is made of; lengths and heights in millimeters. ``edge``: how far the outline hangs below the chin, ``edge_back`` how much
#: further at the nape; ``layer``: where the shortest layer ends below the chin, ``frame``: the same for the pieces beside the face
#: (1000: none). ``top``, ``sides``, ``shortest``: lengths of a short cut on top, beside it and at the edge, where a strip as
#: high as ``fade`` is as short as the edge.
#: ``corner``: how much is taken off at the temple corners of a short cut, ``front``: the length of its fringe against the top. ``lock``: hairs
#: that curl together at full density, for real curls (0: long soft waves). ``tuck``: how much the side with less hair goes behind the ear. ``comb``: "part", "side", "whorl" (as it grows) or "back".
#: ``lift`` at the roots, ``body`` in meters how much the hair stacks up, ``hold`` how long it keeps the way it was combed, ``open`` how clear the face stays, ``under`` how much the ends turn in, ``curl`` the
#: height of the waves, ``curl_length`` from one to the next, ``curl_from`` how far from the root they begin.
PLAIN = dict(edge=60., edge_back=0., layer=1000., frame=1000., part=22., soft=1., back=.35, open=.8, lift=.18, body=.005, under=0., hold=1., uneven=1.,
             curl=0., curl_length=110., curl_from=70., flip=0., stray=1., tufts=1., comb="part", sweep=.5, fringe=0., curtain=0., lock=0, corner=0., front=1., tuck=0.,
             top=0., sides=15., fade=0., shortest=5.)
CUTS = {
    "lob": dict(edge=62, edge_back=-8, layer=15, curl=20, curl_from=50, curl_length=145, part=28, under=.1),
    "layers": dict(edge=175, edge_back=35, layer=55, frame=0, curl=20, curl_from=80, curl_length=150, part=4, fringe=.6, curtain=1.0),
    "bob": dict(edge=14, edge_back=-10, layer=-25, curl=9, curl_from=50, curl_length=130, part=24, under=.35, lift=.24, tuck=1.0),
    "shag": dict(edge=78, edge_back=15, layer=-45, frame=-35, curl=14, curl_from=35, curl_length=85, part=3, fringe=.72, curtain=.8, lift=.30, body=.008, uneven=1.7, stray=1.6, tufts=1.25),
    "long": dict(edge=175, edge_back=35, layer=120, frame=90, curl=14, curl_from=80, curl_length=150, part=18),
    "pixie": dict(comb="side", part=26, top=79, sides=50, shortest=10, sweep=1., hold=1.8, lift=.72, body=.006, uneven=1.25, stray=.6, tufts=1.3, fringe=.64),
    "curls": dict(edge=58, layer=-51, curl=10, curl_length=45, curl_from=16, lock=485, part=8, soft=1.4, lift=.32, body=.008, uneven=1.1, stray=1.5, open=.92),
    "textured": dict(comb="whorl", top=41, sides=14, shortest=4, hold=3.8, lift=1.32, body=.008, uneven=1.35, sweep=.75, stray=.4, corner=.56, front=.52, tufts=1.25),
    "swept back": dict(comb="back", top=115, sides=50, shortest=20, hold=3.0, lift=.9, body=.009, uneven=.8, sweep=.3, stray=.6, curl=5, curl_length=120, curl_from=50, tufts=1.1),
    "curly top": dict(comb="whorl", top=58, sides=9, shortest=3, hold=6, lift=1.7, body=.013, uneven=1.6, sweep=.15, stray=2, curl=6.8, curl_length=25, curl_from=4, lock=165,
                      corner=.5, front=.65),
    "side part": dict(comb="side", part=34, top=66, sides=18, shortest=4, hold=2.6, lift=.5, body=.007, uneven=.6, stray=.2, tufts=.6),
}
CUTS["tousled"] = CUTS["shag"]                                           # an older name
SHORT = tuple(k for k, v in CUTS.items() if v.get("top"))


def settings(params):
    """The settings of a cut, with what the hair parameters say about volume, waves and unevenness."""
    from types import SimpleNamespace
    c = SimpleNamespace(style=params.style, **{**PLAIN, **CUTS[params.style]})
    if c.top:                                                            # a visible fade: clipped to the skin at the edge, over a wider strip
        c.shortest, c.fade = c.shortest + (.8 - c.shortest) * params.shaved, c.fade + 14 * params.shaved
    if params.part != type(params)().part:                               # what is asked for goes before the preset
        c.part = params.part
    if c.top:
        thin = step(params.bald, .25, .85)
        c.top, c.sweep = c.top * params.length / 30 * (1 - .45 * thin), c.sweep * params.sweep
        c.lift *= 1 - .8 * thin
    elif c.layer > 900 or c.edge < 100:
        c.edge -= params.fall - 12
    else:
        c.edge *= params.long / 230
    c.fringe, c.lock = max(c.fringe, params.fringe), int(np.ceil(c.lock * params.density))
    c.tuck *= float(step(params.volume, .45, .70))                       # sleek and flat it hangs straight, or the ear comes through
    c.under = max(c.under + .25 * (params.bend - 1), 0)
    c.lift, c.body = c.lift * params.volume / .8, c.body * params.volume / .8
    c.curl, c.uneven, c.tufts = min(c.curl * (params.wave if not c.lock else params.coil / 2.6), 30.0), c.uneven * params.layers, c.tufts * params.tufts / .45
    return c


class Field:
    """How far places are off the skin of head, neck and shoulders, and which way is out, from a grid."""

    def __init__(self, body, faces, use, low, high, size=.008):
        out = vertex_normals(body, faces)[use]
        points = body[use]
        pick = np.unique(np.floor(points / .004), axis=0, return_index=True)[1]
        points, out = points[pick], out[pick]
        self.low, self.size = np.asarray(low, float), size
        self.shape = shape = np.ceil((np.asarray(high) - low) / size).astype(int) + 1
        at = self.low + size * np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), -1)
        # every cell learns from its neighbors which point is nearest: first those that hold one, then further and further out
        best, far = np.zeros(shape, int), np.full(shape, np.inf)
        cell = np.rint((points - self.low) / size).astype(int)
        ok = ((cell >= 0) & (cell < shape)).all(1)
        points, out, cell = points[ok], out[ok], tuple(cell[ok].T)
        best[cell] = np.arange(len(points))
        far[cell] = np.linalg.norm(points[best[cell]] - at[cell], axis=1)
        for reach in (1, 6, 3, 2, 1, 1):
            for axis in range(3):
                for way in (reach, -reach):
                    to, of = [slice(None)] * 3, [slice(None)] * 3
                    to[axis], of[axis] = (slice(way, None), slice(None, -way)) if way > 0 else (slice(None, way), slice(-way, None))
                    to, of = tuple(to), tuple(of)
                    other = best[of]
                    d = np.where(np.isfinite(far[of]), np.linalg.norm(points[other] - at[to], axis=-1), np.inf)
                    nearer = d < far[to]
                    best[to] = np.where(nearer, other, best[to])
                    far[to] = np.where(nearer, d, far[to])
        gap = np.where(np.isfinite(far), ((at - points[best]) * out[best]).sum(-1), .08)
        gap = np.where(gap > 0, np.minimum(gap, far), gap)
        values = np.concatenate([gap[..., None], out[best]], -1)
        for axis in range(3):                                            # a touch smoother than the single points
            values = .5 * values + .25 * (np.roll(values, 1, axis) + np.roll(values, -1, axis))
        self.values = values.reshape(-1, 4).astype(np.float32)

    def __call__(self, q):
        x = np.clip((q - self.low) / self.size, 0, self.shape - 1.001)
        i = x.astype(int)
        f = (x - i).astype(np.float32)
        a = (i[:, 0] * self.shape[1] + i[:, 1]) * self.shape[2] + i[:, 2]
        dx, dy, V = self.shape[1] * self.shape[2], self.shape[2], self.values
        fx, fy, fz = f.T[..., None]
        line = lambda k: V[k] * (1 - fz) + V[k + 1] * fz
        got = (line(a) * (1 - fy) + line(a + dy) * fy) * (1 - fx) + (line(a + dx) * (1 - fy) + line(a + dx + dy) * fy) * fx
        return got[:, 0].astype(float), unit(got[:, 1:].astype(float) + 1e-9)


def along(path, at):
    """Points of each path (N, K, 3) at fractional steps ``at`` (N, M)."""
    i = np.minimum(at.astype(int), path.shape[1] - 2)
    row, f = np.arange(len(path))[:, None], (at - i)[..., None]
    return path[row, i] * (1 - f) + path[row, i + 1] * f


def cut(rng, skin, line, c, root, normal, p, upright, steps=40, off_part=None):
    """Points (N, ``steps``, 3) of the hairs of a cut with the settings ``c``. ``off_part`` tells how far places lie to the left of
    the parting: the very line along which the roots stand closer, or bare scalp shows between the two."""
    person, crown, size = skin.person, line.crown, line.size
    body, fall = upright(skin)
    chin = body[person["chin_region"], 2].min()
    middle = body[person["chin_region"], 0].mean()
    ears = body[person["ears"]]
    ear_y, ear_top = ears[:, 1].mean(), ears[:, 2].max()
    n = len(p)
    edge, back = chin - c.edge * MM, chin - (c.edge + c.edge_back) * MM
    lowest = min(edge, back) - .03
    # ------------------------------------------------ what holds the hair off
    use = person["skin"] & ~person["mouth_sock"] & ~person["eye_sockets"] & (body[:, 2] > lowest - .08) & (np.abs(body[:, 0]) < .27)
    near = body[use & (body[:, 2] > lowest - .02)]
    lo, hi = near.min(0) - .035, near.max(0) + .045
    lo[2] = lowest - .04
    solid = Field(body, person.quads[person.faces("skin")], use, lo, hi)
    eyes = body[person["scleras"]]
    solid.balls = [eyes[eyes[:, 0] > middle].mean(0), eyes[eyes[:, 0] < middle].mean(0)]           # open eyes are holes in the skin
    # ------------------------------------------------ the comb: away from a soft parting, round the whorl behind it
    wander = Noise(rng, 1, .030)
    part_x = crown[0] + c.part * MM
    end = crown[1] + .016
    off_part = off_part or (lambda q: q[:, 0] - part_x - .0005 * wander(q[:, 1:2]))
    beside = off_part(p) - rng.normal(0, .0035 * c.soft, n)
    side = np.where(beside > 0, 1.0, -1.0)
    behind = np.maximum(p[:, 1] - end, 0)
    big, lock, strand = Noise(rng, 3, .045), Noise(rng, 3, .018), Noise(rng, 3, .007)
    flat = unit(np.column_stack([np.abs(beside) * side + .007 * side, 1.1 * behind]))
    front = step(p[:, 1] - ear_y, .0, -.055)
    high = step(crown[2] - p[:, 2], .110 * size, .015)
    back_by = c.back + .5 * (c.fringe > 0) + .5 * step(line(p)[0], .016, .004)                      # more so behind a fringe and at the front line
    comb = np.column_stack([flat[:, 0], flat[:, 1] + back_by * front * (.35 + .65 * high) + .10 * lock(p), -.15 - .6 * (1 - high)])
    n0 = unit(normal @ skin.turn.T)
    x_mid = p[:, 0] - crown[0]
    corner = step(np.abs(x_mid), .024 * size, .063 * size) * step(p[:, 1] - ear_y, .045, -.035)           # over the temples
    if c.comb == "whorl":                                                # as it grows: round the whorl, forward over the front
        dx, dy = p[:, 0] - crown[0] - .012, p[:, 1] - end
        twist = .25 + 1.6 * np.exp(-np.hypot(dx, dy) ** 2 / .030 ** 2)
        grown = unit(np.column_stack([dx - twist * dy, dy + twist * dx - .012, np.zeros(n)]))
        grown[:, 0] *= 1 - .7 * c.corner * corner
        comb = np.column_stack([grown[:, 0] + .55 * c.sweep * front * (1 + .5 * lock(p)), grown[:, 1] - .5 * front * high, -.15 - 1.5 * (1 - high)])
    elif c.comb == "side":                                               # over the head from a parting, a little back; below the parting straight down
        over = step(beside * -np.sign(c.part), -.002, .004)
        ahead_of = step(p[:, 1] - end, .012, -.030)                      # behind the whorl there is no parting: all of it goes back and down
        aside = (-np.sign(c.part) * over + .3 * (1 - over) * np.sign(c.part)) * ahead_of + 4 * x_mid * (1 - ahead_of)
        comb = np.column_stack([aside, .30 + .35 * front, -.10 - 1.3 * (1 - high) * (1 - .4 * over)])
    elif c.comb == "back":
        comb = np.column_stack([.35 * (p[:, 0] - crown[0]) / .07 + .25 * c.sweep * front, np.full(n, .9), -.15 - 1.1 * (1 - high)])
    # ------------------------------------------------ the fringe: a triangle from behind the line to the outer ends of the brows
    center = (front > .95) & (np.abs(p[:, 0] - crown[0]) < .02)
    line_y = np.percentile(p[center, 1], 3) if c.fringe > 0 and center.any() else p[:, 1].min()
    tall = .050 - .020 * c.curtain                                       # how far back it begins
    deep = np.clip((p[:, 1] - line_y) / (tall * size), 0, 1)
    wide = (.058 - .010 * c.curtain - .030 * deep) * size
    x0 = p[:, 0] - crown[0]
    in_fringe = np.zeros(n, bool)
    if c.fringe > 0:
        share = step(np.abs(x0) + .004 * strand(p), wide + .018, wide - .006) * (p[:, 1] - line_y + .004 * strand(p) < tall * size) * front
        in_fringe = rng.random(n) < share
        apart_x = x0 - c.part * MM * .4
        f_side = np.where(apart_x + rng.normal(0, .003, n) > 0, 1.0, -1.0)
        sway = np.where(c.curtain > 0, f_side * c.curtain * (1.2 + .60 * np.clip(np.abs(apart_x) / .03, 0, 1)), .18 * c.sweep + 2.5 * x0)
        if c.style == "pixie":
            sway = -np.sign(c.part) * c.sweep * (1.45 + .32 * lock(p)) + 3 * x0
        fore = np.column_stack([sway, np.full(n, -1.0), np.full(n, -.25)])
        comb = np.where(in_fringe[:, None], fore, comb)
        join = step(np.abs(x0), wide + .045, wide + .005) * front * ~in_fringe        # the hair of the temples comes forward to meet it
        comb = comb + (np.column_stack([np.sign(x0) * .6, np.full(n, -.55), np.full(n, -.8)]) - comb) * (.75 * join)[:, None]
        clear_face = c.open * (1 - .75 * join)
    else:
        clear_face = np.full(n, float(c.open))
    # under the bulge of the head "back" along the skin would be up and out: down there it is combed down
    under = step(n0[:, 2], .10, -.25)[:, None] * ~in_fringe[:, None]
    comb = unit(comb) * (1 - under) + np.array([0, 0, -1.0]) * under
    comb = unit(comb - n0 * (comb * n0).sum(1, keepdims=True))
    comb = unit(comb + np.cross(n0, comb) * (.10 * big(p) + .10 * strand(p) + rng.normal(0, .06, n))[:, None])
    # ------------------------------------------------ the walk
    tucked = c.tuck * (side == (np.sign(c.part) or 1)) * step(p[:, 1] - ear_y, .050, .030) * ~in_fringe
    hold = np.full(n, .045 * c.hold) if not c.top else .045 * (.8 + c.hold * step(crown[2] - p[:, 2], .075 * size, .035 * size))      # the sides lie down
    by_height = .35 + .65 * high if not c.top else .06 + .94 * step(crown[2] - p[:, 2], .052 * size, .002)
    lift = np.clip(c.lift * by_height * (.60 + .40 * step(np.abs(beside), 0, .040)) * (1 + .25 * lock(p) + rng.normal(0, .15, n)), 0, 2)
    lift *= 1 - c.corner * corner
    flat_at = .25 + .75 * step(np.abs(beside), .004, .040) if c.comb in ("part", "side") else 1.0           # it leaves the parting lying
    d = unit(comb + n0 * ((.12 + .75 * lift) * flat_at)[:, None])
    longest = float(np.max(p[:, 2]) - lowest) + .11 if not c.top else 1.35 * c.top * MM
    h = np.clip(longest / 62, .0025, .008)
    count = int(np.ceil(longest / h))
    X, path = p.copy(), np.empty((n, count + 1, 3), np.float32)
    path[:, 0] = p
    body_ = c.body * (1 + .22 * lock(p) + .15 * strand(p) + rng.normal(0, .18, n))
    hold = np.where(in_fringe, .030, hold)
    body_ = np.where(in_fringe, .55 * body_, body_)
    rise_at = .022 if c.top else .034                                    # where along the hair the lift of the root is highest
    alive, stop = np.ones(n, bool), np.full(n, count)
    ahead = p[:, 1] - ear_y + .010 * lock(p) < -.018                     # the front hair falls before the shoulders
    ahead &= tucked < .5
    if c.style == "long":
        ahead &= p[:, 1] < ear_y - .036
    # the outline: from the front to the nape, a little uneven
    drop = edge + (back - edge) * step(p[:, 1] - ear_y, -.03, .05) + (.006 * lock(p) + .004 * strand(p) + rng.normal(0, .003, n)) * c.uneven
    lean = big(p) + .6 * lock(p)
    G = np.zeros(n)                                                      # how far off the skin each hair is
    for k in range(1, count + 1):
        a = np.flatnonzero(alive)
        s = k * h
        x, dd = X[a], d[a]
        keep = np.exp(-s / hold[a])[:, None]
        want = np.tile(fall, (len(a), 1))
        face = step(x[:, 1] - ear_y, -.045, -.075) * step(x[:, 2], chin - .02, chin + .02)
        off = x[:, 0] - middle
        beyond = step(np.abs(off), .030, .055)
        off_face = np.where(in_fringe[a], .75 * c.curtain * beyond, np.maximum(clear_face[a], .9 * c.open * beyond))
        want[:, 1] += face * off_face                                    # keeps the face clear
        if c.tuck:                                                       # over the ear and down behind it
            before_ear = step(x[:, 1] - ear_y, .040, .022) * step(x[:, 2], ear_top - .070, ear_top - .045)
            want[:, 1] += 6.0 * tucked[a] * before_ear * step(ear_top + .055 - x[:, 2], 0, .025)
        want[:, 0] += 2.5 * face * ~in_fringe[a] * side[a] * np.clip((.058 - off * side[a]) / .02, 0, 1)
        if c.style == "pixie":
            want[:, 0] -= in_fringe[a] * np.sign(c.part) * c.sweep * .9
        if c.curtain > 0:                                                # sweeps to its side, then round the face
            want[:, 0] += 1.3 * c.curtain * in_fringe[a] * f_side[a] * face * (1 - .8 * beyond)
        low = step(x[:, 2], chin + .02, chin - .03)
        near = step(G[a], .035, .008)                                    # what hangs free just hangs
        want[:, 1] += low * near * np.where(ahead[a], -.25, .45)         # before the shoulders, or behind them
        want[:, 0] += low * ahead[a] * side[a] * np.clip((.050 - off * side[a]) / .02, 0, 1)         # the throat stays free
        width = np.where(ahead[a], .076, .064 + .030 * step(x[:, 2], chin - .10, chin - .02)) + .012 * lean[a]
        together = np.sign(off) * np.clip((np.abs(off) - width) / .03, 0, 1.6) * (1 + 2 * near)           # and not over the arms
        want[:, 0] -= step(x[:, 2], chin + .08, chin + .01) * together
        want -= c.under * step(x[:, 2], drop[a] + .05, drop[a])[:, None] * unit((x - [middle, ear_y + .02, 0]) * [1, 1, 0])      # dried round a brush
        want = unit(want) * (1 - keep) + comb[a] * keep
        g = min(.10 + .020 * k, .34)
        dd = unit(dd * (1 - g) + want * g)
        y = x + dd * h
        gap, out = solid(y)
        G[a] = gap
        # hair that grew higher up has more hair under it, and lies further out
        rise = body_[a] * (1 - np.exp(-s / .055)) + .012 * lift[a] * (s / rise_at) * np.exp(1 - s / rise_at)
        if c.top:                                                        # what comes over the edge of the head loses the height it had on top
            down = step(crown[2] - x[:, 2], .004 * size, .070 * size)
            rise = rise * (1 - .60 * down)
        rise = rise * (1 - .45 * low) + .0015
        push = np.clip(rise - gap, 0, .010) * min(.35 + .1 * k, .8)
        push -= in_fringe[a] * np.clip(gap - rise - .010, 0, .003)       # a fringe lies on the forehead
        if c.top:                                                        # short hair is pressed on by the hand that combs it
            push -= np.clip(gap - rise - .003 - .006 * high[a] * (1 - down), 0, .004 + .002 * down)
        y = y + out * push[:, None]
        d[a] = unit(.45 * dd + .55 * unit(y - x))
        X[a] = y
        path[:, k] = X
        gone = y[:, 2] < drop[a]
        stop[a[gone]] = k
        alive[a[gone]] = False
        if not alive.any():
            path[:, k + 1:] = X[:, None]
            break
    # ------------------------------------------------ the scissors
    top = chin - c.layer * MM                                            # where the shortest layer ends
    u = step(crown[2] - p[:, 2], .125 * size, .010)                      # 1 for hair of the crown
    ends = drop + np.maximum(top - drop, 0) * u ** .8 * np.clip(1 + .30 * lock(p) + .25 * strand(p), .3, 1.4) * (c.layer < 900)
    frame = step(p[:, 1] - ear_y, -.050, -.080) * (c.frame < 900)        # the pieces beside the face are shorter
    some = np.clip(.45 + .45 * lock(p) + .3 * strand(p), 0, 1)           # some locks of them, the others keep the length
    beside_face = chin - c.frame * MM + .010 * lock(p) - .035 * np.clip((np.abs(p[:, 0] - part_x) - .02) / .05, 0, 1)
    ends = np.maximum(ends, drop + some * frame * (beside_face - drop))
    ends += rng.exponential(.010 * c.uneven, n)
    if c.fringe > 0:                                                     # shortest in the middle, longer to the sides, where it meets the rest
        brow = body[person["left_brow_region"] | person["right_brow_region"], 2].mean()
        out_by = np.abs(path[:, :, 0] - middle) / size                   # where it hangs, not where it grows
        outer = np.clip((out_by - .046 * c.curtain) / (.050 - .034 * c.curtain), 0, 1.3)
        low_end = brow + .006 + .035 * (1 - c.fringe) - c.curtain * (.008 + .050 * outer) - (1 - c.curtain) * .016 * outer ** 2
        shorter = (.004 * lock(p) + .003 * strand(p) + rng.exponential(.004, n))[:, None]
        if c.style == "pixie":
            shorter += (.009 * strand(p) + .012 * np.sign(c.part) * x0 / .05)[:, None]
        under = path[:, :, 2] < np.where(in_fringe[:, None], low_end + shorter, ends[:, None])
    else:
        under = path[:, :, 2] < ends[:, None]
    under[:, 0] = False
    here = np.where(under.any(1), under.argmax(1), stop)
    if not c.top:                                                        # hair that lies on a shoulder is no longer than hair that hangs
        hanging = 1.06 * (p[:, 2] - ends) + np.where(solid(X)[1][:, 1] < 0, .085, .025)            # over the chest the way is longer
        here = np.where(in_fringe, here, np.minimum(here, np.maximum(hanging, .02) / h))
    first = (line(p)[0] < (.008 if c.lock else .002)) & (front > .5) & (not c.top)
    if not c.top and c.style not in ("lob", "layers"):                # the few in front of the line are short, or each lies alone on the forehead
        here = np.where(first, np.minimum(here, rng.uniform(.008, .026, n) / h), here)
    here = np.maximum(np.minimum(here, stop), int(.018 / h) + 1 if not c.top else 0).astype(float)
    if c.top > 0:                                                        # a short cut has lengths by zone, and tapers or fades below
        # one curve: the further inside the hairline, the longer; where the hair falls forward the line is no place to taper
        above = p[:, 2] - ear_top + 1.4 * np.maximum(p[:, 1] - ear_y - .01, 0)                     # over the ear it starts short as well
        inside = np.maximum(np.minimum(line(p)[0], above), 0) + .10 * front * step(high, .68, .95)
        at = np.array([0, .45, 1.0, 1.7, 2.2]) * .045 * size + np.array([0, 1, 1, 1, 1]) * c.fade * MM
        lengths = np.interp(inside + .003 * lock(p), at, np.array([c.shortest, .60 * c.sides, c.sides, .8 * c.sides + .2 * c.top, c.top]) * MM)
        lengths = lengths * rng.uniform(.80, 1.10, n) * (1 + c.uneven * (.16 * lock(p) + .12 * strand(p)))
        ahead_line = front * step(inside - .10 * step(high, .68, .95), .030, .012) * step(np.abs(x_mid), .060, .045)
        lengths = lengths * (1 - c.corner * corner) * (1 - ahead_line * (1 - c.front * np.clip(1 + .30 * strand(p) + .22 * lock(p), .45, 1.4 if not c.lock else 1.1)))
        if c.corner:
            lengths *= 1 - .4 * step(np.abs(x_mid), .035, .065) * high
        if c.style == "pixie":                                          # graduate the back continuously from crown to neck
            nape = step(p[:, 1] - ear_y, -.015, .05)
            taper = step(crown[2] - p[:, 2], .155 * size, .025 * size)
            lengths = lengths * (1 - nape) + nape * (.006 + .048 * taper) * (1 + .15 * lock(p))
        if c.comb == "back":                                             # the nape is kept short, or it hangs in strings
            lengths *= 1 - .75 * step(crown[2] - p[:, 2], .075 * size, .130 * size)
            lengths = np.minimum(lengths, .006 + .85 * inside)
        if c.style == "side part":                                      # what comes over the edge of the heavy side is shorter
            lengths = lengths * (1 - .30 * step(np.abs(x_mid), .030 * size, .058 * size) * step(p[:, 1] - ear_y, -.02, .02))
        here = np.minimum(here, np.maximum(lengths, .0006) / h)
    here = np.minimum(here * (1 - np.clip(rng.exponential(.05 * c.uneven, n), 0, .5)), count)
    path = along(path, np.linspace(0, 1, steps)[None] * here[:, None]).astype(float)
    for _ in range(2):
        path[:, 1:-1] = .5 * path[:, 1:-1] + .25 * (path[:, :-2] + path[:, 2:])
    # ------------------------------------------------ the styling: waves through whole locks, and the ends
    s = np.linspace(0, 1, steps)[None] * (here * h)[:, None]
    rest = (here * h)[:, None] - s                                       # to the tip
    way = unit(np.gradient(path, axis=1))
    out = path - np.array([middle, ear_y + .01, 0])
    out[..., 2] = 0
    out = unit(out)
    across = unit(np.cross(way, out) + 1e-9)
    if c.lock:
        # Each guide is one ringlet. The turns widen away from the scalp.
        pitch = c.curl_length * MM * rng.uniform(.8, 1.25, (n, 1))
        phase = 2 * np.pi * (s / pitch + rng.random((n, 1)))
        phase *= rng.choice([-1, 1], (n, 1))
        phase += .6 * np.sin(phase * .43)
        grow = step(s, c.curl_from * MM, c.curl_from * MM + .8 * pitch)
        amp = c.curl * MM * rng.uniform(.65, 1.3, (n, 1)) * grow
        if not c.top:
            amp *= .6 + .5 * step(s, .04, .16)
        path += amp[..., None] * (across * np.sin(phase)[..., None] + out * (np.cos(phase) + .8)[..., None])
    else:
        lead = rng.choice(n, 130, replace=False)
        tip = path[:, steps // 2]
        owner = Nearest(tip[lead])(tip)[1][:, 0]
        shift = (rng.normal(0, .07, len(lead)) + .22 * Noise(rng, 3, .09)(tip[lead]))[owner] + rng.normal(0, .025, n)
        much = (rng.uniform(.6, 1.25, len(lead)))[owner] * rng.uniform(.8, 1.15, n)
        wave = c.curl_length * MM
        phase = 2 * np.pi * (s / wave + shift[:, None] + .35)
        grow = step(s, c.curl_from * MM, c.curl_from * MM + .6 * wave)
        amp = c.curl * MM * much[:, None] * grow * np.clip(rest / (.25 * wave) + .55, 0, 1)
        path += across * (amp * np.sin(phase))[..., None] * .75 * np.clip(beside / .025, -1, 1)[:, None, None] + out * (amp * (np.cos(phase) + .55))[..., None] * .75
    curve = step(rest, .045, 0) ** 1.5 * c.flip * MM * (1 + .4 * lock(p))[:, None]
    path += out * curve[..., None]
    # near the scalp hairs cross, further on they stray
    t = np.linspace(0, 1, steps)
    path += (rng.normal(0, .0010, (n, 1, 3)) * t[:, None] ** .7 + rng.normal(0, .0008, (n, 1, 3)) * np.exp(-((t - .12) / .08) ** 2)[:, None]) * np.array([1, 1, .3])
    free = (rng.random(n) < .015 * c.stray) & ~in_fringe
    path[free] += (rng.normal(0, .0045, (n, 1, 3)) * np.minimum(s / .12, 1)[..., None] ** 1.4)[free]
    path[:, 0] = p
    # what falls to different sides of a parting or a shoulder does not join in one lock, the middle would lie in the body; nor does the fringe
    before = solid(path[:, -1].astype(float))[1][:, 1] < 0               # where it came to lie, not where it grows: some slides over the shoulder
    parted = (c.comb in ("part", "side")) * (p[:, 1] < end + .01) * np.where(in_fringe, f_side if c.fringe > 0 else 0, side)
    group = p + .3 * np.column_stack([parted, in_fringe - 1.0 * first, before])          # nor do the short ones of the first line, which it would stretch

    loose = np.random.default_rng(len(p))

    def sides(q):                                                        # the side of the parting a root belongs to; a few on the line cross it
        return (c.comb in ("part", "side")) * (q[:, 1] < end + .01) * np.where(off_part(q) + loose.normal(0, .0009, len(q)) > 0, 1.0, -1.0)
    return path, solid, group, sides, np.where(in_fringe, sides(p), parted)


def grow(rng, skin, line, params, root, normal, p, upright, gather, off_part=None):
    """The hairs of the cut ``params.style`` at their roots, on the posed body."""
    c = settings(params)
    # Roots come in random order. Walk one guide per lock, then let neighboring hairs
    # follow it. A ringlet keeps its own pitch all the way to the ends.
    if c.lock:
        steps = 22 if c.top else 56
        count = max(130, len(p) // c.lock)
    else:
        steps = 24 if c.top > 90 else 14 if c.top else 40
        count = len(p) if c.style in ("lob", "layers") else 3600
    path, solid, group, sides, lies = cut(rng, skin, line, c, root[:count], normal[:count], p[:count], upright, steps, off_part)
    if not c.lock:
        path = clear(path, solid)
    if c.top and not c.lock:
        top = step(line.crown[2] - p[:count, 2], .075 * line.size, .050 * line.size)[:, None, None]
        tufted = path
        for size, pull, reach in ((70, .8 * min(c.uneven, 1.2), .010), (14, .45, .005)):
            tufted = gather(tufted, group, rng, size, pull * c.tufts, reach)
        far = np.linalg.norm(path[:, -1] - path[:, 0], axis=1)           # stubble does not lean together
        path = path + (tufted - path) * (.15 + .85 * top) * step(far, .006, .025)[:, None, None]
    elif not c.lock:
        for size, pull, reach in ((500, .45, .035), (90, .55, .014), (16, .5, .006)):
            path = gather(path, group, rng, size, pull * c.tufts, reach)
    if count < len(p):
        # A guide caught on the rim of an ear can point out over the shoulder.
        # Its neighbors fall with the next lock instead.
        good = np.flatnonzero(np.max(np.abs(path[..., 0] - line.crown[0]), axis=1) < .14 * line.size)
        if not len(good):
            good = np.arange(count)
        # Each hair follows a guide of its own side. The nearest one may lie across
        # the parting, and whole wedges would leave the scalp bare.
        apart = lambda q, side: q + .3 * side[:, None] * np.array([1.0, 0, 0])
        guides = Nearest(apart(p[good], lies[good]))
        guides.cell = .012                                               # from the size of the key it would come out too wide, and slow
        mine = good[guides(apart(p, sides(p)))[1][:, 0]]
        t = np.linspace(0, 1, steps)[None, :, None]
        offset = (p - p[mine])[:, None]
        pull = .73 if c.lock else .52
        if c.top:
            length = np.linalg.norm(path[mine, -1] - p[mine], axis=1)
            pull = pull * step(length, .006, .027)[:, None, None]
        path = path[mine] + offset * (1 - pull * step(t, 0, .55))
        path += rng.normal(0, .0024 if c.lock else .0011, (len(p), 1, 3)) * t
        if c.lock:
            # Some hairs end partway round the last turn.
            path = along(path, t[..., 0] * (steps - 1) * rng.uniform(.88, 1, (len(p), 1)))
    path = clear(path, solid, free=.034)
    return (root - normal * .0002)[:, None] + (path - p[:, None]) @ skin.turn


def clear(path, solid, over=.0012, free=.030):
    """Moves what lies in the skin out of it, and what hangs into an eye off it: ``free`` meters from the middle of the eyeball."""
    # Limit the working space for a full head of long hair.
    if len(path) > 4096:
        for start in range(0, len(path), 4096):
            clear(path[start:start + 4096], solid, over, free)
        return path
    shape = path.shape
    q = path[:, 1:].reshape(-1, 3).astype(float)
    for ball in getattr(solid, "balls", ()):
        d = q - ball
        far = np.linalg.norm(d, axis=1)
        close = np.flatnonzero(far < free)
        d[close, 1] = np.minimum(d[close, 1], -.012)                     # forward, never back into the head
        q[close] = ball + unit(d[close]) * free
    gap, out = solid(q)
    path[:, 1:] = (q + out * np.clip(over - gap, 0, .04)[:, None]).reshape(shape[0], shape[1] - 1, 3)
    return path
