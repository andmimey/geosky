"""The people of a scene in Blender: each whole and close-up near a camera, light and cheap where they are small in the picture.

    stage = figures.Stage(entries, seed, site, notes)                # builder.py does this for "people" in a spec
    stage.place()                                                    # everyone who is not placed by a camera
    stage.grade(views); report = stage.build(collection)
    stage.view(camera, resolution)                                   # before every picture

Near (``cast.FULL`` pixels tall and more) a person is ``person.build``: divided skin, eyes, grown hair. Below that it is a level of
``lod.py`` with colors worked out once a vertex by the same mix of pigment and blood as the skin's, the suit cut by the same rule, and
hair of the same cut: thinned strands at level 1, a shell of the shape and color of those strands from level 2 on. The heads of hair are
grown once for each cut on the ordinary body and fitted to every head, so two hundred people cost a few of them.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from . import age as ages, cast, hair as hair_shapes, hair_shell, hand_pose, lod, plain, poses, sculpt, shoes, shoes_far, style, suit, traits
from .features import Features
from .eyes import EyeParams
from .hair import HairParams
from .hands import HandParams
from .model import Model
from .sculpt import SculptParams
from .surface import Figure, Nearest, step

F = np.float32
#: most heads of hair grown for each style as strands; everyone at level 1 wears the one most like their own
HEADS = 4
#: what tells two heads of hair apart there, and how much of it is a clear difference
STRANDS_LIKE = {"bald": 0.4, "recession": 0.8, "density": 0.5, "wave": 1.5, "volume": 0.7, "length": 25.0, "part": 40.0, "long": 150.0, "afro": 30.0, "tie": 0.6}
#: solved poses for each pose and look, for everyone too small in the picture to stand on their own feet
POSES_FAR = 14
#: share of the hairs of a whole head that are grown for strands at level 1
STRAND_SHARE = 0.30
#: quads for the skin of everyone near by together, in one picture: the trees and the grass have to fit as well
MOST_QUADS = 7e6


class Baked:
    """What is the same for every body, since all share GNM's points: where blood, pigment, lips, eyes and brows are."""

    def __init__(self, model):
        from . import person, skin
        figure = Figure.from_model(model)
        data = person.arrays(model, figure)
        f = skin.skin_fields(data)
        self.figure, self.blood, self.deoxy, self.mel, self.lips = figure, f["blood"], f["deoxy"], f["mel"], f["lips"]
        self.segment, self.names = data["segment"], model.joint_names
        v = figure.rest
        self.eye = figure["eyes"] | figure["eye_exteriors"]
        self.iris = np.zeros(len(v))
        for side in ("left_eye", "right_eye"):
            pupil = v[figure["pupils"] & figure[side]].mean(0)
            r = np.linalg.norm((v - pupil)[:, [0, 2]], axis=1)
            self.iris[figure[side]] = (step(-r, -0.0068, -0.0052) * (v[:, 1] < pupil[1] + 0.006))[figure[side]]
        self.brow = np.zeros(len(v))

    def colors(self, melanin, params: SkinParams, iris, pigment, red, gray, rows, lip_color=.42):
        """Linear RGB of the skin at the points ``rows``, by the mix of ``skin.make_skin`` without what is smaller than a pixel."""
        from . import skin
        m, zones = float(melanin), params.zones
        region = self.mel[rows] - 1.0
        mel = (1.0 + np.minimum(region, 0) + np.maximum(region, 0) * (1 - 0.65 * m)) * m + self.lips[rows] * 0.16 * m
        lip_blood, correction = skin.lip_absorption(params, crowd=True)
        if correction is None:
            lip_blood = 2.5 + 0.5 * (1 - m)
        blood = (1.0 + self.blood[rows] * zones) * (1 - self.lips[rows]) * params.blood + self.lips[rows] * lip_blood
        blood = (np.maximum(blood, 0.15) - 1.0) * (1.0 - 0.7 * m)
        deoxy = self.deoxy[rows] * zones * (0.9 - 0.6 * m)
        out = skin.lab_to_linear(skin.picture_lab(mel)) * np.exp(-(blood[:, None] * skin.A_OXY + deoxy[:, None] * skin.A_DEOXY))
        if correction is not None:
            # Mean tint through the lip film in face.py, absent on a distant figure.
            strength = lip_color * (1 - .35 * np.clip((m - .25) / .65, 0, 1))
            correction -= np.log(1 - strength * np.array([.14, .37, .37]))
            out *= np.exp(-self.lips[rows, None] * correction)
        eye = self.eye[rows]
        white = np.array([0.42, 0.38, 0.35])                                               # shaded by lids and lashes
        out[eye] = (white + (0.35 * np.asarray(iris, float) - white) * self.iris[rows][:, None])[eye]
        return out


def hair_color(pigment, red=0.30, gray=0.0) -> np.ndarray:
    """Linear RGB a head of hair of this pigment looks like from afar: what many hairs together send back (the absorption of Cycles'
    hair shader; the loss from hair to hair was set against renders of the strands)."""
    p = -np.log(max(1.0 - float(pigment), 1e-4))
    dark = p * ((1 - red) * np.array([0.506, 0.841, 1.653]) + red * np.array([0.343, 0.733, 1.924]))
    each = np.exp(-HAIR_DEPTH * np.sqrt(dark))
    white = gray ** 1.7                                                        # few white hairs among dark ones hardly show
    return 0.002 + (1 - white) * HAIR_LIGHT * each + white * np.array([0.30, 0.28, 0.245])


HAIR_DEPTH, HAIR_LIGHT = 3.8, 0.55


class Heads:
    """Heads of hair on the ordinary body, and how they are carried to someone else's head."""

    def __init__(self, baked: Baked):
        self.figure, self.grown, self.under = baked.figure, {}, {}
        self.head = np.flatnonzero(baked.figure["head"])

    def of(self, params: HairParams, shell: bool):
        """A cut as a shell, or as strands: no more of them than are drawn at level 1. Growing one takes seconds, so there are only a few of
        each style, and people get the one most like theirs."""
        if shell:
            key = hair_shell.key_of(params)
            if key not in self.grown:
                self.grown[key] = hair_shell.load(key, self.figure)
            return self.grown[key]
        own = np.array([getattr(params, k, 0.0) / size for k, size in STRANDS_LIKE.items()])
        pool = self.grown.setdefault(params.style, [])
        away = [float(np.abs(own - other).sum()) for other, _ in pool]
        if pool and (min(away) < 0.35 or len(pool) >= HEADS):
            return pool[int(np.argmin(away))][1]
        strands, near = self._grow(params, STRAND_SHARE)
        far, _ = Nearest(strands[0].points[:, 0])(self.figure.rest, 5, within=0.012)            # where hairs are close enough to darken the skin
        self.under[id(strands)] = step(-far[:, -1], -0.007, -0.003)
        pool.append((own, strands))
        return strands

    def _grow(self, params, share):
        plain = replace(params, gray=0.0, pigment=HairParams().pigment, density=params.density * share, baby=0.0)
        near = Nearest(self.figure.rest[self.head])
        strands = [s for s in hair_shapes.grow(self.figure, (), plain) if s.name in ("scalp", "brows")]
        for s in strands:
            s.whole, s.middle = len(s) / (share if s.name == "scalp" else 1.0), plain.pigment
            s.root = near(s.points[:, 0], 4)
        return strands, near

    def carry(self, points, bound, moved, turn, center, to):
        """Points of the ordinary head to a head whose points are ``moved`` by so much, turned about ``center`` and brought ``to``."""
        distance, index = bound
        w = 1.0 / (distance + 0.002)
        w /= w.sum(1, keepdims=True)
        by = (moved[index] * w[..., None]).sum(1)
        shape = (len(points),) + (1,) * (points.ndim - 2) + (3,)
        return ((points + by.reshape(shape) - center) @ turn.T + to).astype(F)


def _rigid(a, b):
    """The turn and the middles that take points a to b."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    return (vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T), ca, cb


def crowd_material():
    """One material for everyone at a distance: color, cloth and hair come from the points of each body."""
    import bpy
    from . import skin
    mat = bpy.data.materials.get("geosky_people")
    if mat is not None:
        return mat
    mat = bpy.data.materials.new("geosky_people")
    g = skin.G(mat)
    cloth = g.math("GREATER_THAN", g.attr("inside"), 0.0)
    hairy = g.attr("hairy")
    fabric = g.mix(g.math("GREATER_THAN", g.attr("above_waist"), 0.), g.attr("cloth", "Vector"), g.attr("top", "Vector"))
    color = g.mix(cloth, g.attr("tint", "Vector"), fabric)
    rough = g.add(g.mul(cloth, 0.88), g.mul(g.sub(1.0, cloth), g.add(0.52, g.mul(hairy, 0.02))))
    level = g.add(g.mul(cloth, 0.25), g.mul(g.sub(1.0, cloth), g.sub(0.42, g.mul(hairy, 0.12))))
    g.out(g.node("ShaderNodeBsdfPrincipled", ins={"Base Color": color, "Roughness": rough, "Specular IOR Level": level,
                                                 "Sheen Weight": g.mul(cloth, 0.12), "Sheen Roughness": 0.5}).outputs[0])
    return mat


class Stage:
    """Everyone in a scene. ``seat`` and ``trunk`` are asked where someone sits or leans who names a rock or a tree: they take the
    ``cast.Person`` and return (x, y, bearing, height sat on or None), or None if there is no place."""

    def __init__(self, entries, seed, site: cast.Site, notes, seat=None, trunk=None):
        self.entries, self.seed, self.site, self.notes, self.seat, self.trunk = entries, seed, site, notes, seat, trunk
        self.people, self.seats, self.near, self.levels, self.lods = [], {}, [], {}, {}
        self.made, self.posed, self.report, self.free, self.shared = {}, {}, [], set(), {}
        self.model = self.baked = self.heads = self.fingers = self.shod = None
        self.began = time.time()

    # ---- who and where
    def _by_view(self, n):
        return "count" in self.entries[n] and "view" in (self.entries[n].get("area") or {})

    def place(self, views: dict | None = None):
        """Put people on the ground: first those who need no camera, then, with ``views``, those who are scattered in one."""
        which = [n for n in range(len(self.entries)) if self._by_view(n) == (views is not None)]
        new = cast.draw(self.entries, self.seed, self.site, self.notes, views, which)
        for p in new:
            self._settle(p)
        self.people += new

    def _settle(self, p):
        """Seats, trunks and the bearing of someone who was not given one."""
        rng = np.random.default_rng([p.seed, 313])
        free = p.facing != p.facing
        if p.pose == "sit" and isinstance(p.on, str):
            spot = self.seat(p) if self.seat else None
            if spot is None:
                self.notes.append(f"{p.name}: no place to sit on {p.on}; sits on the ground beside it")
                p.pose, p.position[:] = "sit_ground", self.site.free_near(*p.position)[:2]
            else:
                p.position[:], p.facing, self.seats[p.name] = spot[:2], spot[2], spot[3]
                free = False
        elif p.pose == "sit":
            self.seats[p.name] = float(self.site.height(*p.position)) + (float(p.on) if p.on is not None else 0.45)
        elif p.pose == "lean":
            spot = self.trunk(p) if self.trunk and isinstance(p.on, str) else None
            if spot is None:
                self.notes.append(f'{p.name}: lean needs a tree, "on": "trees.0"; stands')
                p.pose = "stand"
            else:
                p.position[:], p.facing, free = spot[:2], spot[2], False
        if free:
            self.free.add(p.name)
            p.facing = float(rng.uniform(0, 360))
            if isinstance(p.look_at, (list, tuple)):
                p.facing = cast._bearing(p.look_at[0] - p.position[0], p.look_at[1] - p.position[1])

    def find(self, name: str):
        """The person a name like "people.0" or "people.1.4" means: an entry of the spec, and one of its group."""
        parts = str(name).split(".")
        if parts[0] != "people" or len(parts) not in (2, 3) or not all(x.isdigit() for x in parts[1:]):
            raise ValueError(f'{name!r} is no person: write "people.0", or "people.0.3" for the fourth of a group')
        own = [p for p in self.people if p.entry == int(parts[1])]
        k = int(parts[2]) if len(parts) == 3 else 0
        if k >= len(own):
            raise ValueError(f"there is no {name} in this scene (people placed in a camera's view cannot be looked at by one)")
        return own[k]

    def face_to(self, cameras: dict):
        """Turn whoever looks at a camera or another person, and has no bearing of their own, toward it. ``cameras``: name to place."""
        for p in self.people:
            if isinstance(p.look_at, str):
                if p.look_at.startswith("people."):
                    other = self.find(p.look_at)
                    spot = self.point(other)
                elif p.look_at in cameras:
                    spot = np.asarray(cameras[p.look_at], float)
                else:
                    raise ValueError(f"{p.name} looks at {p.look_at!r}, which is neither a camera nor a person")
                p.look_at = [float(v) for v in spot]
                if p.name in self.free:
                    p.facing = cast._bearing(spot[0] - p.position[0], spot[1] - p.position[1])

    # ---- bodies
    def _ready(self):
        if self.model is None:
            self.model = Model()
            self.names = [str(n) for n in self.model.joint_names]
            self.fingers = poses.Body(self.model).hands()

    def identity(self, p):
        if p.identity is not None:
            if hasattr(p.identity, "settings"):                                             # a Who of population.py, drawn before there was a body
                from . import population
                p.identity = population.identity_of(self.model, p.identity)
            return p.identity
        return traits.design(self.model, {**traits.LOOKS[p.look], **p.traits}, seed=p.seed, variety=p.variety)

    def _lod(self, level):
        if level not in self.lods:
            self.lods[level] = lod.LodModel(level=level, carriers=True)
        return self.lods[level]

    def local(self, p, point):
        """A point of the scene as the person has it, who faces -y at the origin."""
        base = np.array([*p.position[:2], float(self.site.height(*p.position[:2]))])
        c, s = math.cos(p.turn), math.sin(p.turn)
        d = np.asarray(point, float) - base
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])

    def world(self, p, points):
        c, s = math.cos(p.turn), math.sin(p.turn)
        points = np.asarray(points, float)
        return points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) + [*p.position[:2], float(self.site.height(*p.position[:2]))]

    def soles(self, p) -> float:
        """How high the shoes put this person, in meters."""
        worn = shoes.chosen(p.shoes)
        return shoes.height(worn) if worn else 0.0

    def pose(self, p, level, aged=False):
        """Turns, shift and body of a person at a level ("full" or a number)."""
        self._ready()
        identity = self.identity(p)
        if aged and p.age is not None:                                                      # person.build does it for those near by
            identity = ages.older(self.model, identity, p.age)
        body = poses.Body(self.model, identity) if level == "full" else poses.Body(self._lod(level), identity, self.names)
        fingers = body.hands() if level == "full" else self.fingers
        seat = self.seats.get(p.name)
        look = self.local(p, p.look_at) if isinstance(p.look_at, (list, tuple)) else None
        if level == 4 and look is None and seat is None and p.pose != "lean":
            return body, *self._shared_pose(p, body)
        turns, shift = poses.solve(body, p.pose, seed=p.seed, ground=self.site.around(p), look=look, fingers=fingers, moment=p.moment,
                                   seat=None if seat is None else seat - float(self.site.height(*p.position[:2])), rounds=3 if level == "full" else 2, soles_high=self.soles(p))
        return body, turns, shift

    def _shared_pose(self, p, body):
        """One of a few solved poses, set on the ground this person stands on."""
        high = self.soles(p)
        key = p.pose, p.look, p.moment, p.seed % POSES_FAR, round(high, 4)
        if key not in self.shared:
            self.shared[key] = poses.solve(body, p.pose, seed=p.seed, fingers=self.fingers, moment=p.moment, rounds=2, soles_high=high)
        turns, shift = self.shared[key]
        v = np.array(body(turns, shift)[0], float)
        v[body.part("left_foot", "left_toe_base", "right_foot", "right_toe_base"), 2] -= high
        return turns, np.asarray(shift, float) - [0.0, 0.0, float((v[:, 2] - self.site.around(p)(v[:, 0], v[:, 1])).min())]

    def point(self, p, part="face"):
        """Where the face or the middle of a person is, in the scene."""
        if p.name not in self.posed:
            body, turns, shift = self.pose(p, 3)
            v, joints = body(turns, shift)
            head = body.part("head")
            front = v[head][v[head, 1].argmin()]
            low, high = v.min(0), v.max(0)
            self.posed[p.name] = {"face": self.world(p, 0.55 * front + 0.45 * joints[body.J["head"]] + [0, 0, 0.035]), "figure": self.world(p, 0.5 * (low + high)),
                                  "box": self.world(p, [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])}
        return self.posed[p.name][part]

    def box(self, people):
        points = np.concatenate([self.point(p, "box") for p in people])
        return tuple(map(float, points.min(0))), tuple(map(float, points.max(0)))

    # ---- how finely
    def grade(self, views):
        """The level of every person: what the camera that shows them largest needs."""
        for p in self.people:
            foot = np.array([*p.position[:2], float(self.site.height(*p.position[:2]))])
            self.levels[p.name] = max((v.pixels_tall(foot) for v in views), default=0.0)
        self.levels = {n: (cast.level_for(t, next(p.detail for p in self.people if p.name == n)), t) for n, t in self.levels.items()}
        full = sum(level == "full" for level, _ in self.levels.values())
        if full > 5:
            self.notes.append(f"{full} people are close enough to be drawn in full: each takes about half a minute and half a gigabyte")

    # ---- drawing
    def build(self, collection) -> dict:
        self._ready()
        counts, feet = {}, []
        for p in self.people:
            level, tall = self.levels[p.name]
            began = time.time()
            facts = self._full(p, collection) if level == "full" else self._light(p, level, collection)
            counts[str(level)] = counts.get(str(level), 0) + 1
            feet += facts.pop("ground")
            self.report.append({"name": p.name, "look": p.look, "seed": p.seed, "pose": p.pose, "position": [round(float(v), 2) for v in p.position[:2]],
                                "facing": round(p.facing), "level": level, "pixels_tall": round(tall), "hair": p.hair["style"], "hair_color": p.hair_color,
                                "clothes": p.clothes, "palette": p.palette, "shoes": p.shoes, "sewn": bool(p.sewn), **facts, "seconds": round(time.time() - began, 2)})
        return {"count": len(self.people), "levels": dict(sorted(counts.items())), "seconds": round(time.time() - self.began, 1),
                "people": self.report[:60]}

    def _stand(self, ob, p):
        ob.location = (*map(float, p.position[:2]), float(self.site.height(*p.position[:2])))
        ob.rotation_euler = (0.0, 0.0, p.turn)

    def _feet(self, p, body, vertices, joints):
        """Where feet or seat are on the ground: circles for the grass, and how well they touch it."""
        out, ground = [], self.site.around(p)
        for s in ("left", "right"):
            v = np.asarray(vertices, float)[body.part(f"{s}_foot", f"{s}_toe_base")]
            gap = float((v[:, 2] - ground(v[:, 0], v[:, 1])).min()) - self.soles(p)
            if gap < 0.012:
                heel, toe = v[v[:, 1].argmax()], v[v[:, 1].argmin()]                       # flat under the sole, upright right beside it
                for t in (0.18, 0.5, 0.82):
                    x, y, _ = self.world(p, heel + t * (toe - heel))
                    out.append({"x": float(x), "y": float(y), "radius": 0.035, "falloff": 0.03})
        if p.pose == "sit_ground":
            x, y, _ = self.world(p, np.asarray(joints)[0] - [0, 0.1, 0])
            out.append({"x": float(x), "y": float(y), "radius": 0.24, "falloff": 0.2})
        self.made.setdefault("feet", []).extend(out)
        return out

    def _full(self, p, collection) -> dict:
        from . import person
        from .skin import SkinParams
        body, turns, shift = self.pose(p, "full")
        with_age = ages.defaults(p.age, p.look, p.skin, int(p.skin.get("seed", 0)))
        bones, tone, strands = p.sculpt, p.skin, p.hair
        ordinary = p.identity is None and bones is None
        if p.identity is None:
            bones, tone, strands = sculpt.defaults(self.model, body.identity, p.look, p.seed, p.age, bones, tone, strands, with_age["hair"])
        skin_params = ages.fill(SkinParams, tone, with_age["skin"])
        sculpted = SculptParams.from_dict(bones or {})
        eyes = EyeParams.from_dict({"skin": skin_params.melanin, **sculpt.eyes(sculpted), **with_age["eyes"], **p.eyes})
        hair, hands = ages.fill(HairParams, strands, with_age["hair"]), HandParams.from_dict(p.hands)
        for params in (skin_params, eyes, hair, hands, sculpted):
            self.notes += [f"{p.name}: {note}" for note in params.notes]
        look = self.local(p, p.look_at) if isinstance(p.look_at, (list, tuple)) else None
        if look is None:                                                                    # eyes follow the head
            _, joints = body(turns, shift, rough=True)
            v, _ = body(turns, shift, rough=True)
            head = body.part("head")
            front = np.asarray(v)[head][body.rest[head, 1].argmin()] - np.asarray(joints)[body.J["head"]]
            look = np.asarray(joints)[body.J["head"]] + 40.0 * np.array([front[0], front[1], max(front[2] - 0.045, -0.03) if p.pose != "look_up" else front[2]])
        if p.sewn:
            turns = np.load(p.sewn)["rotations"]
        someone = person.build(self.model, body.identity, turns, look, skin_params, eyes, hair, name=p.name, expression=p.expression,
                               hand_params=hands, suit=p.plain(), clothes=p.sewn, clothes_colors=p.colors, age=p.age, look=p.look,
                               shift=np.asarray(shift, float) - [0.0, 0.0, self.soles(p)], sculpt=sculpted, details=Features.from_dict(p.details),
                               shoes=p.shoes, shaved=ordinary)
        self._stand(someone.body, p)
        for ob in (someone.body, *someone.body.children):
            for c in list(ob.users_collection):
                c.objects.unlink(ob)
            collection.objects.link(ob)
        self.near.append(someone)
        v, joints = body(turns, shift)
        return {"ground": self._feet(p, body, v, joints), "height_m": round(float(np.ptp(body.rest[:, 2])), 2)}

    def _light(self, p, level, collection) -> dict:
        import bpy
        from . import face, person, skin
        from .skin import SkinParams
        if self.baked is None:
            self.baked = Baked(self.model)
            self.heads = Heads(self.baked)
        body, turns, shift = self.pose(p, level, aged=True)
        v, joints = body(turns, shift)
        v, small = np.array(v, F), body.model
        rows = small.vertex_indices
        young = {"skin": {}, "hair": {}}
        own = ages.settings(p.age, p.look, int(p.skin.get("seed", 0))) if p.age is not None else young
        skin_params = SkinParams.from_dict({**own["skin"], **p.skin})                     
        hair = HairParams.from_dict({**own["hair"], **p.hair})
        iris = p.eyes.get("iris", EyeParams().iris)
        film = p.eyes.get("lip_color")
        if film is None:
            film = ages.defaults(p.age, p.look, p.skin, p.seed)["eyes"].get("lip_color", .42)
        tint = self.baked.colors(skin_params.melanin, skin_params, iris, hair.pigment, hair.red, hair.gray, rows, film)
        natural = hair_color(hair.pigment, hair.red, hair.gray)
        locks = np.asarray(style.DYES[hair.dye]) if hair.dye else natural
        inside = np.full(len(v), -1.0)
        dressed = p.suit is not False and p.clothes != "none"
        shaped = dressed and not suit.designed(skin_params)
        if shaped:
            key = level, p.clothes
            if level < 3:
                pattern = plain.Pattern(body.rest, body.joints, self.names, body.segment, small.triangles, p.clothes, level)
            else:
                if key not in self.made:
                    self.made[key] = plain.Pattern(self.baked.figure.rest[rows], self.model.template_joints, self.names,
                                                   self.baked.segment[rows], small.triangles, p.clothes, level)
                pattern = self.made[key]
            covered, garment, panels, color = pattern.dress(v, p.plain(), p.seed)
        elif p.suit is not False:
            cut = suit.Cut({"rest": body.rest, "rest_joints": body.joints, "joint_names": self.names, "segment": body.segment}, p.clothes) if level < 3 else \
                self._plain_cut(level, p.clothes)
            rest = body.rest if level < 3 else self.baked.figure.rest[rows]
            inside = cut(rest, cut.arm_share)
        locks_shape = self.heads.of(hair, shell=level >= 2)
        head = self.heads.head
        identity_head = self._head_moves(body, small, rows)
        on_head = body.part("head")
        turn, center, to = _rigid(body.rest[on_head], v[on_head].astype(float))
        if getattr(hair, "beard", 0.0) > 0:
            tint = tint + (natural - tint) * (min(hair.beard / 3.0, 1.0) * 0.8 * self._beard()[rows])[:, None]
        faces, hairy = small.triangles, np.zeros(len(v))
        if level >= 2:
            sv, sf, bound, shade, edge = locks_shape
            shell = self.heads.carry(sv, bound, identity_head, turn, center, to)
            if level == 2:
                tint = tint + (natural - tint) * (0.75 * self._brows(rows))[:, None]
            faces = np.concatenate([faces, sf + len(v)])
            v = np.concatenate([v, shell])
            bare = skin.lab_to_linear(skin.picture_lab(np.array([skin_params.melanin])))[0]
            tint = np.concatenate([tint, np.where(edge[:, None], 0.5 * (locks + bare), locks * shade[:, None])])
            inside, hairy = np.concatenate([inside, np.full(len(shell), -1.0)]), np.concatenate([hairy, np.ones(len(shell))])
        else:
            under = self.heads.under[id(locks_shape)][rows][:, None]
            tint = tint + (0.6 * locks - tint) * 0.85 * under
        cloth = np.repeat(np.asarray(p.suit if p.suit is not False else (0, 0, 0), F)[None], len(v), 0)
        worn = shoes.chosen(p.shoes)
        if worn:
            if self.shod is None:
                self.shod = shoes_far.Far(self.model.template, self.model.template_joints, self.baked.segment, self.model.J)
            points, sheets, dye, gone, tucked = self.shod.pair(worn, level, rows, body.rest, v[:len(rows)].astype(float))
            v[gone] = tucked
            lost = np.zeros(len(v), bool)
            lost[gone] = True
            faces = np.concatenate([faces[~lost[faces].all(axis=1)], sheets + len(v)])
            v, cloth = np.concatenate([v, points.astype(F)]), np.concatenate([cloth, dye.astype(F)])
            tint = np.concatenate([tint, dye])
            inside, hairy = np.concatenate([inside, np.ones(len(points))]), np.concatenate([hairy, np.zeros(len(points))])
        if shaped:
            if panels is None:
                if worn:
                    garment[gone] = tucked
                v[pattern.rows] = garment
                cloth[pattern.rows] = color
                inside[pattern.rows] = pattern.cover
            else:
                lost = np.zeros(len(v), bool)
                lost[:len(rows)] = covered
                faces = np.concatenate([faces[~lost[faces].all(1)], panels + len(v)])
                v = np.concatenate([v, garment.astype(F)])
                cloth = np.concatenate([cloth, color])
                tint = np.concatenate([tint, color])
                inside = np.concatenate([inside, np.ones(len(garment))])
                hairy = np.concatenate([hairy, np.zeros(len(garment))])
        me = bpy.data.meshes.new(p.name)
        me.vertices.add(len(v))
        me.vertices.foreach_set("co", v.ravel())
        me.loops.add(faces.size)
        me.loops.foreach_set("vertex_index", np.asarray(faces, np.int32).ravel())
        me.polygons.add(len(faces))
        me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
        me.update(calc_edges=True)
        face._put(me, "tint", tint)
        above = np.zeros(len(v), F)
        top = cloth
        if dressed and not shaped:                     # preserve the original fashion portraits
            dyes = p.plain()
            above[:len(rows)] = rest[:, 2] - cut.waist
            cloth[:len(rows)] = dyes["trousers"]
            top = np.broadcast_to(dyes["top"], cloth.shape)
            if "jacket" in dyes:
                top = top.copy()
                top[:len(rows)] = np.where(cut.shirt(rest)[:, None] > 0, dyes["top"], dyes["jacket"])
        face._put(me, "cloth", cloth)
        face._put(me, "top", top)
        face._put(me, "above_waist", above)
        face._put(me, "inside", inside)
        face._put(me, "hairy", hairy)
        me.materials.append(crowd_material())
        ob = bpy.data.objects.new(p.name, me)
        collection.objects.link(ob)
        self._stand(ob, p)
        if level == 1:
            distance = 1.7 * 2000.0 / max(self.levels[p.name][1], 60.0) / 1.2                # about, at the size it has in the picture
            drawn = []
            for s in locks_shape:
                share = min(hair_shapes.share_kept(s.name, max(distance, 6.0)), STRAND_SHARE)
                n = max(int(s.whole * share), 1)
                points = self.heads.carry(s.points[:n], (s.root[0][:n], s.root[1][:n]), identity_head, turn, center, to)
                gray = np.random.default_rng([p.seed, 5]).random(n) < hair.gray
                pigment = np.where(gray, 0.013, np.clip(s.pigment[:n] + hair.pigment - s.middle, 0.02, 0.98))
                drawn.append(replace(s, points=points, radius=s.radius[:n] / share, pigment=pigment, red=hair.red, dye=hair.dye if s.name == "scalp" else None, bleach=hair.bleach if hair.style != "crop" else 0.0))
            for one in face.add_hair(ob, drawn):
                person._own(one, p.name)
                for c in list(one.users_collection):
                    c.objects.unlink(one)
                collection.objects.link(one)
        return {"ground": self._feet(p, body, v, joints) if level < 3 else [], "height_m": round(float(np.ptp(body.rest[:, 2])), 2)}

    def _plain_cut(self, level, outfit):
        """Far off, where the suit ends is worked out once, on the ordinary body."""
        key = f"cut_{level}_{outfit}"
        if key not in self.made:
            rows = self._lod(level).vertex_indices
            full = self.baked.figure.rest
            cut = suit.Cut({"rest": full, "rest_joints": self.model.template_joints, "joint_names": self.names, "segment": self.baked.segment}, outfit)
            cut.arm_share = cut.arm_share[rows]
            self.made[key] = cut
        return self.made[key]

    def _beard(self):
        """Where a beard darkens the face, for whoever is too far off to have hairs in it."""
        if "beard" not in self.made:
            f = self.baked.figure
            hairs = [s for s in hair_shapes.grow(f, (), HairParams.from_dict({"style": "crop", "beard": 6.0, "baby": 0.0, "density": 0.2})) if s.name == "beard"]
            d, _ = Nearest(hairs[0].points[:, 0])(f.rest, 4, within=0.012) if hairs else (np.full((len(f.rest), 1), np.inf), None)
            self.made["beard"] = step(-d[:, -1], -0.007, -0.003)
        return self.made["beard"]

    def _brows(self, rows):
        if "brows" not in self.made:
            f = self.baked.figure
            strands = [s for s in hair_shapes.grow(f, (), HairParams(baby=0.0, density=0.2)) if s.name == "brows"][0]
            d, _ = Nearest(strands.points[:, 2])(f.rest, 1, within=0.008)
            self.made["brows"] = np.where(np.isfinite(d[:, 0]), step(-d[:, 0], -0.006, -0.002), 0.0) * f["head"]
        return self.made["brows"][rows]

    def _head_moves(self, body, small, rows):
        """How far each point of the ordinary head is from this person's, unposed, from the points this level keeps."""
        head = self.heads.head
        key = f"near_{small.level}"
        kept = np.flatnonzero(np.isin(rows, head))
        if key not in self.made:
            d, i = Nearest(self.baked.figure.rest[rows[kept]])(self.baked.figure.rest[head], 3)
            w = 1.0 / (d + 0.004)
            self.made[key] = w / w.sum(1, keepdims=True), i
        w, i = self.made[key]
        by = body.rest[kept] - self.baked.figure.rest[rows[kept]]
        return (by[i] * w[..., None]).sum(1)

    def view(self, camera, resolution) -> dict:
        """Make those near by as fine as this camera needs, before its picture."""
        from . import person
        out = {}
        for someone in self.near:
            facts = someone.view(camera, resolution, most=min(person.MOST_QUADS, MOST_QUADS / max(len(self.near), 1) * 1.5), evenly=True)
            out[someone.body.name] = {k: facts[k] for k in ("distance", "quads", "edge_pixels")}
        return out
