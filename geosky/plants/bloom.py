"""Flowers of the shrubs of dry land, and what is left of them: fruit, bare stalks, dry heads. Pure NumPy.

Each flower belongs to a sprig and has a time of its own within the weeks in which the species flowers, so a shrub has buds, flowers and fruit together.
Last year's stalks may outlast the winter, so two years are looked at."""

from __future__ import annotations

import numpy as np

from . import strips
from .forms import ramp
from .parts import UP, Scatter, Surface, chance, frames, unit
from .tissue import blend, rgb

KINDS = 5
LIFE = {"five": 0.035, "daisy": 0.060, "plume": 0.110}                    # how long a flower is open, in years
OPENS = {"five": 0.018, "daisy": 0.045, "plume": 0.110}                   # and how long it takes to get there


def of_shrub(shrub, sprigs: dict, grain: float, level: int) -> list:
    """The flowers of a :class:`~geosky.plants.shrub.Shrub` as parts to draw."""
    p, seed, moment = shrub.p, shrub.seed, shrub.moment
    found = []
    ripe = float(ramp(shrub.size, 0.30, 0.75))
    if ripe <= 0.0 or p.flowers <= 0.0:
        return []
    for back in (1, 0):
        time, year = moment.season + back, int(np.floor(moment.age)) - back
        if not p.flower_from < time < max(p.flower_until, p.fruit_until) + 0.1:
            continue
        part = float(ramp(moment.age - np.floor(moment.age), 0.0, 1.0))
        many = int(np.ceil(p.flowers))
        who = np.repeat(np.arange(len(sprigs["ids"])), many)
        ids = sprigs["ids"][who] * 8 + np.tile(np.arange(many), len(sprigs["ids"]))
        draw = lambda k: chance(ids, 1000 + k + 31 * (year % 4096), seed) * (1.0 - part) + chance(ids, 1000 + k + 31 * ((year + 1) % 4096), seed) * part
        # most come at the outside of the crown, in the light
        light = ramp(sprigs["out"][who] + 0.35 * sprigs["way"][who, 2], 0.55, 1.05) if p.flower == "five" else ramp(sprigs["out"][who], 0.58, 0.88) * ramp(sprigs["at"][who, 2] / max(shrub.high, 1e-6), 0.22, 0.70)
        has = ramp(p.flowers / many * ripe * light - draw(0), -0.004, 0.004)
        life, opens = LIFE[p.flower], OPENS[p.flower]
        start = p.flower_from + max(p.flower_until - p.flower_from - life, 0.0) * (0.15 * draw(1) + 0.85 * np.clip(0.5 + 0.9 * (draw(2) + draw(3) - 1.0), 0.0, 1.0))
        end = start + life
        grown = ramp(time, start, start + opens) * has
        stays = ramp(p.fruit - draw(4), -0.01, 0.01)
        goes = end + 0.02 + (p.fruit_until - end - 0.08) * (0.35 + 0.65 * draw(5))
        over = ramp(time, end - 0.01, end + 0.055)
        swell = ramp(time, end - 0.01, end + 0.120)                        # a fruit takes six weeks
        left = stays * (1.0 - ramp(time, goes, goes + 0.06))
        size = grown * ((1.0 - over) + over * left)
        seen = size > 0.02
        if seen.any():
            found.append({"who": who[seen], "ids": ids[seen] * 4 + back, "size": size[seen], "over": over[seen], "petal": (grown * (1.0 - over))[seen], "ball": (grown * swell * left)[seen], "a": draw(6)[seen], "b": draw(7)[seen], "c": draw(8)[seen]})
    if not found:
        return []
    f = {k: np.concatenate([part[k] for part in found]) for k in found[0]}
    at, way = sprigs["at"][f["who"]], sprigs["way"][f["who"]]
    near = min(level, 2)
    return {"five": _five, "daisy": _daisies, "plume": _plumes}[p.flower](shrub, f, at, way, sprigs["long"][f["who"]], grain, near)


def _place(f: dict, top: np.ndarray, along: np.ndarray, at: np.ndarray, size: np.ndarray, name: str, key: str, shapes: list, color: np.ndarray, level: int) -> Scatter:
    pick = level * KINDS + np.minimum((f["c"] * KINDS).astype(np.int64), KINDS - 1)
    return Scatter(name, key, shapes, at, frames(top, along), size, pick, {"gs_tint": color})


def _five(shrub, f, at, way, long, grain, level) -> list:
    """Single flowers of five petals, and the white woolly balls that they leave."""
    p = shrub.p
    top = unit(way * 0.5 + np.stack([f["a"] - 0.5, f["b"] - 0.5, 0.25 + 0.5 * f["c"]], -1) * 1.8)
    spot = at + way * (0.55 * long)[:, None] + top * 0.006
    full, out = p.flower_size * (0.85 + 0.3 * f["a"]), []
    color = rgb(p.color_flower)[None] * (0.82 + 0.3 * f["b"])[:, None]
    wool = rgb(p.color_fruit)[None] * (0.8 + 0.3 * f["b"])[:, None]
    if level == 2:                                                         # specks of color
        both = blend(color, wool, f["over"])
        half = full * np.maximum(0.40 * f["petal"], 0.20 * f["ball"])
        return [strips.kites("flowers", "tissue", spot - unit(way) * half[:, None], unit(way), strips.square(top, unit(way)), 2.0 * half, 0.8 * half, 0.5, {"gs_color": both})]
    for name, tint, scale in (("flowers", color, full * f["petal"]), ("fruit", wool, 0.42 * full * f["ball"])):   # one withers while the other swells
        which = scale > 0.02 * p.flower_size
        if which.any():
            part = {k: v[which] for k, v in f.items()}
            shapes = [(_star if name == "flowers" else _ball)(lev, k) for lev in range(2) for k in range(KINDS)]
            out.append(_place(part, top[which], way[which] + 0.01, spot[which], scale[which], name, name + "5", shapes, tint[which], level))
    return out


def _star(level: int, kind: int) -> Surface:
    """A flower 1 m wide that looks up: five petals, each turned like the blade of a propeller, and a tuft of stamens."""
    rng = np.random.default_rng([71, kind])
    a = 2.0 * np.pi * np.arange(5) / 5 + rng.normal(0.0, 0.08, 5)
    out = np.stack([np.cos(a), np.sin(a), 0.0 * a], -1)
    side = np.stack([-np.sin(a), np.cos(a), 0.55 + 0.0 * a], -1)
    rise = rng.uniform(0.05, 0.55)
    if level == 1:
        made = [strips.kites("flowers", "tissue", 0.04 * out, unit(out + rise * UP), strips.square(side, unit(out + rise * UP)), np.full(5, 0.46), np.full(5, 0.17), 0.6, {"gs_shade": rng.uniform(0.9, 1.1, 5)})]
        return Surface.join(made, f"flower_{level}_{kind}")
    q = (np.arange(4) + 0.5) / 4
    bent = unit(out[:, None] + UP * (rise + 0.5 * (0.4 - q))[None, :, None])
    line = strips.walk(0.03 * out, bent, np.full(5, 0.48))
    made = [strips.ribbons("flowers", "tissue", line, unit(side), np.broadcast_to(0.17 * np.array([0.25, 0.75, 1.0, 0.85, 0.30]), (5, 5)), 3, 0.15, {"gs_shade": rng.uniform(0.9, 1.1, 5)})]
    n = 12
    b = 2.0 * np.pi * rng.random(n)
    hair = unit(np.stack([0.5 * np.cos(b), 0.5 * np.sin(b), np.ones(n)], -1))
    made.append(strips.ribbons("flowers", "tissue", strips.walk(np.zeros((n, 3)), np.repeat(hair[:, None], 2, 1), rng.uniform(0.2, 0.34, n)), np.cross(hair, out[0]), np.broadcast_to([0.014, 0.014, 0.03], (n, 3)), 2, 0.0, {"gs_shade": 0.9}))
    return Surface.join(made, f"flower_{level}_{kind}")


def _ball(level: int, kind: int) -> Surface:
    """A woolly fruit, 1 m wide."""
    rng = np.random.default_rng([72, kind])
    n = 46 if level == 0 else 12
    way = unit(rng.normal(size=(n, 3)))
    if level == 1:
        return strips.kites("fruit", "down", -0.05 * way, way, strips.square(rng.normal(size=(n, 3)), way), np.full(n, 0.55), np.full(n, 0.22), 0.55, {"gs_shade": rng.uniform(0.8, 1.1, n)})
    bent = np.stack([way, unit(way + 0.5 * rng.normal(size=(n, 3)))], 1)
    return strips.ribbons("fruit", "down", strips.walk(0.22 * way, bent, rng.uniform(0.25, 0.42, n)), strips.square(rng.normal(size=(n, 3)), way), np.broadcast_to([0.14, 0.10, 0.02], (n, 3)), 2, 0.0, {"gs_shade": rng.uniform(0.8, 1.1, n)})


def _daisies(shrub, f, at, way, long, grain, level) -> list:
    """Yellow daisies on bare stalks that stand over the leaves."""
    p, n = shrub.p, len(at)
    t = (np.arange(6) + 0.5) / 6
    up = unit(0.55 * way + np.array([0.0, 0.0, 1.0]) + np.stack([f["a"] - 0.5, f["b"] - 0.5, 0.0 * f["a"]], -1) * 0.5)
    lines, heads, who = [], [], []
    tall = p.stalk * (0.70 + 0.6 * f["c"]) * f["size"] * shrub.size ** 0.3
    dry = f["over"]
    main = strips.walk(at, strips.lean(np.repeat(up[:, None], 6, 1), UP, 0.25 * t[None] * np.ones((n, 1))), tall)
    lines.append((main, 1.0, np.arange(n)))
    heads.append(main[:, -1]), who.append(np.arange(n))
    for k, (share, chance_) in enumerate(((0.62, 0.55), (0.74, 0.28))):    # a stalk forks once or twice
        some = np.nonzero(chance(f["ids"], 1050 + k, shrub.seed) < chance_)[0]
        if len(some):
            foot, d = strips.at_share(main, np.full(len(some), share), some)
            a = 6.2832 * chance(f["ids"][some], 1052 + k, shrub.seed)
            aside = strips.square(np.stack([np.cos(a), np.sin(a), 0.0 * a], -1), d)
            fork = strips.walk(foot, strips.lean(np.repeat(unit(d + 0.75 * aside)[:, None], 6, 1), UP, 0.9 * t[None] * np.ones((len(some), 1))), (1.05 - share) * tall[some])
            lines.append((fork, 0.8, some)), heads.append(fork[:, -1]), who.append(some)
    straw = rgb(p.color_fruit)
    green = blend(rgb("#8f8f55"), straw, 0.0)
    wide = max(0.0009, 0.22 * grain if level else 0.0)
    made = [strips.tubes("stalks", "tissue", line, np.full(line.shape[:2], wide * thick), (5, 3, 3)[level], {"gs_color": blend(green, straw, dry[i]) * (0.85 + 0.3 * f["b"][i])[:, None], "gs_dead": 0.4 + 0.5 * dry[i]}) for line, thick, i in lines]
    spot, who = np.concatenate(heads), np.concatenate(who)
    top = unit(np.concatenate([line[:, -1] - line[:, -2] for line, _, _ in lines]) * 12.0 / np.maximum(tall[who], 1e-3)[:, None] * 0.1 + np.stack([f["a"][who] - 0.5, f["b"][who] - 0.5, 0.0 * f["a"][who]], -1) * 0.7)
    size, over = p.flower_size * f["size"][who] * (0.85 + 0.3 * f["c"][who]), dry[who] > 0.5
    out = [Surface.join(made, "stalks")]
    color = rgb(p.color_flower)[None] * (0.85 + 0.25 * f["a"][who])[:, None]
    if level == 2:
        both = np.where(over[:, None], rgb("#6b5638")[None], color)
        half = 0.5 * size * np.where(over, 0.35, 0.92)
        along = strips.square(np.array([1.0, 0.2, 0.1]), top)
        out.append(strips.kites("flowers", "tissue", spot - along * half[:, None], along, np.cross(top, along), 2.0 * half, 0.9 * half, 0.5, {"gs_color": both}))
        return out
    pick = level * KINDS * 2 + over * KINDS + np.minimum((chance(f["ids"][who], 1056, shrub.seed) * KINDS).astype(np.int64), KINDS - 1)
    shapes = [_head(lev, dead, k) for lev in range(2) for dead in (False, True) for k in range(KINDS)]
    tint = np.where(over[:, None], rgb("#7a6444")[None], color)
    out.append(Scatter("flowers", "daisies", shapes, spot, frames(top, np.stack([np.cos(6.28 * f["a"][who]), np.sin(6.28 * f["a"][who]), 0.0 * f["a"][who]], -1)), size, pick, {"gs_tint": tint}))
    return out


def _head(level: int, dead: bool, kind: int) -> Surface:
    """The head of a daisy, 1 m wide with its rays, looking up; ``dead`` it has lost them."""
    rng = np.random.default_rng([73, kind, int(dead)])
    made = []
    if not dead:
        n = 14 if level == 0 else 9
        a = 2.0 * np.pi * (np.arange(n) + rng.normal(0.0, 0.10, n)) / n
        out, side = np.stack([np.cos(a), np.sin(a), 0.0 * a], -1), np.stack([-np.sin(a), np.cos(a), rng.normal(0.0, 0.15, n)], -1)
        rise = rng.uniform(-0.25, 0.30, n)
        if level == 1:
            way = unit(out + rise[:, None] * UP)
            made.append(strips.kites("flowers", "tissue", 0.12 * out, way, strips.square(side, way), np.full(n, 0.40), np.full(n, 0.13), 0.65, {"gs_shade": rng.uniform(0.9, 1.1, n)}))
        else:
            q = (np.arange(4) + 0.5) / 4
            way = unit(out[:, None] + UP * (rise[:, None] - 0.5 * (q - 0.4)[None])[..., None])
            made.append(strips.ribbons("flowers", "tissue", strips.walk(0.13 * out, way, rng.uniform(0.34, 0.40, n)), unit(side), np.broadcast_to(0.095 * np.array([0.5, 0.85, 1.0, 1.0, 0.5]), (n, 5)), 3, -0.2, {"gs_shade": rng.uniform(0.9, 1.1, n)}))
    n = 60 if level == 0 else 8
    k = np.arange(n) + 0.5
    r, a = 0.17 * np.sqrt(k / n), 2.399963 * k
    spot = np.stack([r * np.cos(a), r * np.sin(a), 0.07 - 1.6 * r ** 2], -1)
    way = unit(spot + [0.0, 0.0, 0.22])
    long = (0.055 if level == 0 else 0.10) * np.ones(n) * (1.5 if dead else 1.0)
    made.append(strips.kites("flowers", "tissue", spot - 0.03 * way, way, strips.square(rng.normal(size=(n, 3)), way), long, 0.42 * long * (1.0 if level == 0 else 1.5), 0.6, {"gs_shade": rng.uniform(0.45, 0.8, n) if not dead else rng.uniform(0.6, 1.2, n)}))
    return Surface.join(made, f"head_{level}_{int(dead)}_{kind}")


def _plumes(shrub, f, at, way, long, grain, level) -> list:
    """The flower stalks of sagebrush: gray spires of tiny heads, which turn yellow and then the color of straw."""
    p = shrub.p
    up = unit(0.5 * way + np.stack([f["a"] - 0.5, f["b"] - 0.5, 1.1 + 0.0 * f["a"]], -1))
    size = p.flower_size * f["size"] * (0.6 + 0.7 * f["c"]) * shrub.size ** 0.3
    color = blend(blend(rgb(p.color), rgb(p.color_flower), ramp(f["size"] * (1.0 - f["over"]), 0.6, 1.0) * 0.65), rgb(p.color_fruit), f["over"]) * (0.80 + 0.35 * f["b"])[:, None]
    if level == 2:
        each = 8
        who = np.repeat(np.arange(len(at)), each)
        k = 0.5 * np.tile(np.arange(each), len(at))
        a = 2.4 * k + 6.28 * f["a"][who]
        d = unit(up[who] + 0.28 * np.stack([np.cos(a), np.sin(a), 0.0 * a], -1))
        foot = at[who] + up[who] * (size[who] * (0.10 + 0.24 * k))[:, None]
        return [strips.kites("plumes", "tissue", foot, d, strips.square(np.stack([-np.sin(a), np.cos(a), 0.0 * a], -1), d), 0.16 * size[who], 0.026 * size[who], 0.4, {"gs_color": color[who], "gs_dead": f["over"][who]})]
    shapes = [_spire(lev, k) for lev in range(2) for k in range(KINDS)]
    pick = level * KINDS + np.minimum((chance(f["ids"], 1057, shrub.seed) * KINDS).astype(np.int64), KINDS - 1)
    return [Scatter("plumes", "spires", shapes, at, frames(up, np.stack([np.cos(6.28 * f["a"]), np.sin(6.28 * f["a"]), 0.0 * f["a"]], -1)), size, pick, {"gs_tint": color, "gs_dry": f["over"]})]


def _spire(level: int, kind: int) -> Surface:
    """A flower stalk 1 m tall, along z."""
    rng = np.random.default_rng([74, kind])
    t = (np.arange(6) + 0.5) / 6
    a = rng.uniform(0.0, 6.28)
    way = unit(np.stack([0.16 * np.sin(2.5 * t) * np.cos(a), 0.16 * np.sin(2.5 * t) * np.sin(a), np.ones(6)], -1))
    line = strips.walk(np.zeros((1, 3)), way[None], np.ones(1))
    made = [strips.tubes("plumes", "tissue", line, np.linspace(0.006, 0.002, 7)[None], 4 if level == 0 else 3, {"gs_shade": 1.1, "gs_dead": 0.3})]
    n = 26 if level == 0 else 14
    share = np.linspace(0.18, 0.97, n)
    b = 2.399963 * np.arange(n) + rng.normal(0.0, 0.3, n)
    foot, d = strips.at_share(line, share, np.zeros(n, np.int64))
    out = unit(d + 0.75 * np.stack([np.cos(b), np.sin(b), 0.0 * b], -1))
    long = 0.20 * (1.0 - share) ** 0.7 * rng.uniform(0.7, 1.3, n) + 0.035
    if level == 1:
        each = 6                                                           # crumbs along each side twig, never a whole twig as one leaf
        who = np.repeat(np.arange(n), each)
        spot = foot[who] + out[who] * (long[who] * rng.uniform(0.05, 0.95, n * each))[:, None]
        tip = unit(out[who] + 0.7 * rng.normal(size=(n * each, 3)))
        made.append(strips.kites("plumes", "tissue", spot, tip, strips.square(rng.normal(size=(n * each, 3)), tip), rng.uniform(0.022, 0.040, n * each), np.full(n * each, 0.0085), 0.5, {"gs_shade": rng.uniform(0.7, 1.2, n * each)}))
        return Surface.join(made, f"spire_{level}_{kind}")
    twig = strips.walk(foot, strips.lean(np.repeat(out[:, None], 3, 1), UP, np.array([0.1, 0.25, 0.4])[None] * np.ones((n, 1))), long)
    made.append(strips.ribbons("plumes", "tissue", twig, rng.normal(size=(n, 3)), np.full((n, 4), 0.0016), 2, 0.0, {"gs_shade": 0.9, "gs_dead": 0.3}))
    each = 11
    who = np.repeat(np.arange(n), each)
    spot, d = strips.at_share(twig, rng.uniform(0.12, 1.0, n * each), who)
    tip = unit(d + 0.9 * rng.normal(size=(n * each, 3)) * [1.0, 1.0, 0.6])
    for turn in range(2):
        across = strips.square(rng.normal(size=(n * each, 3)), tip)
        made.append(strips.kites("plumes", "tissue", spot, tip, across, rng.uniform(0.012, 0.020, n * each), np.full(n * each, 0.0045), 0.55, {"gs_shade": rng.uniform(0.7, 1.2, n * each)}))
    return Surface.join(made, f"spire_{level}_{kind}")
