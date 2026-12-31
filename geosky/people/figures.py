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

import bpy
import numpy as np

from . import age as ages, cast, face, hair as hair_shapes, hand_pose, lod, person, poses, skin, suit, traits
from .eyes import EyeParams
from .hair import HairParams
from .hands import HandParams
from .model import Model
from .skin import SkinParams
from .surface import Figure, Nearest, step

F = np.float32
#: heads of hair grown for each cut; everyone at a distance wears one of them
HEADS = 2
#: share of the hairs of a whole head that are grown for strands at level 1, and to find the shape of a shell
STRAND_SHARE, SHELL_SHARE = 0.30, 0.05
#: cut and shape of a hairstyle: what a head of hair is grown again for. The color is each person's own
COLOR_KEYS = ("pigment", "red", "gray", "bleach", "vary", "seed")
#: quads for the skin of everyone near by together, in one picture: the trees and the grass have to fit as well
MOST_QUADS = 7e6


class Baked:
    """What is the same for every body, since all share GNM's points: where blood, pigment, lips, eyes and brows are."""

    def __init__(self, model):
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

    def colors(self, melanin, params: SkinParams, iris, pigment, red, gray, rows):
        """Linear RGB of the skin at the points ``rows``, by the mix of ``skin.make_skin`` without what is smaller than a pixel."""
        m, zones = float(melanin), params.zones
        region = self.mel[rows] - 1.0
        mel = (1.0 + np.minimum(region, 0) + np.maximum(region, 0) * (1 - 0.65 * m)) * m + self.lips[rows] * 0.16 * m
        blood = (1.0 + self.blood[rows] * zones) * (1 - self.lips[rows]) * params.blood + self.lips[rows] * (2.5 + 0.5 * (1 - m))
        blood = (np.maximum(blood, 0.15) - 1.0) * (1.0 - 0.7 * m)
        deoxy = self.deoxy[rows] * zones * (0.9 - 0.6 * m)
        out = skin.lab_to_linear(skin.tone_lab(mel)) * np.exp(-(blood[:, None] * skin.A_OXY + deoxy[:, None] * skin.A_DEOXY))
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
    return 0.003 + (1 - gray) * HAIR_LIGHT * each + gray * np.array([0.26, 0.25, 0.24])


HAIR_DEPTH, HAIR_LIGHT = 3.8, 0.55


class Heads:
    """Heads of hair on the ordinary body, and how they are carried to someone else's head."""

    def __init__(self, baked: Baked):
        self.figure, self.grown, self.under = baked.figure, {}, {}
        self.head = np.flatnonzero(baked.figure["head"])

    def of(self, params: HairParams, shell: bool):
        """A cut as a shell, or as strands: no more of them than are drawn at level 1."""
        head = 0 if shell else params.seed % HEADS
        if shell:                                                               # what does not change its shape is no reason for another
            plain = HairParams()
            params = replace(params, **{k: getattr(plain, k) for k in params.to_dict() if k.startswith(("brow", "lash", "baby")) or k == "density"})
        key = (shell, head, *((k, str(v)) for k, v in sorted(params.to_dict().items()) if k not in COLOR_KEYS))
        if key not in self.grown:
            share = SHELL_SHARE if shell else STRAND_SHARE
            plain = replace(params, seed=head, gray=0.0, pigment=HairParams().pigment, density=params.density * share, baby=0.0)
            near = Nearest(self.figure.rest[self.head])
            strands = [s for s in hair_shapes.grow(self.figure, (), plain) if s.name in ("scalp", "brows")]
            for s in strands:
                s.whole, s.middle = len(s) / (share if s.name == "scalp" else 1.0), plain.pigment
                s.root = near(s.points[:, 0], 4)
            if not shell:                                                       # where hairs stand close enough to darken the skin
                far, _ = Nearest(strands[0].points[:, 0])(self.figure.rest, 5, within=0.012)
                self.under[id(strands)] = step(-far[:, -1], -0.007, -0.003)
            self.grown[key] = _shell(strands[0].points, near) if shell else strands
        return self.grown[key]

    def carry(self, points, bound, moved, turn, center, to):
        """Points of the ordinary head to a head whose points are ``moved`` by so much, turned about ``center`` and brought ``to``."""
        distance, index = bound
        w = 1.0 / (distance + 0.002)
        w /= w.sum(1, keepdims=True)
        by = (moved[index] * w[..., None]).sum(1)
        shape = (len(points),) + (1,) * (points.ndim - 2) + (3,)
        return ((points + by.reshape(shape) - center) @ turn.T + to).astype(F)


def _shell(points, near, across: int = 26, up: int = 15):
    """A closed skin around strands: how far they reach from the middle of the head in every direction, open where none are."""
    p = points[:, ::2].reshape(-1, 3)
    roots = points[:, 0]
    middle = np.array([0.0, 0.5 * (roots[:, 1].min() + roots[:, 1].max()), np.quantile(roots[:, 2], 0.35)])
    d = p - middle
    r = np.linalg.norm(d, axis=1)
    lon = np.arctan2(d[:, 0], -d[:, 1])
    lat = np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1, 1))
    low = max(float(np.quantile(lat, 0.004)), -1.35)
    i = np.clip(((lon + np.pi) / (2 * np.pi) * across).astype(int), 0, across - 1)
    k = np.clip(((lat - low) / (np.pi / 2 - low) * up).astype(int), 0, up - 1)
    cell = i * up + k
    order = np.lexsort((r, cell))
    start = np.searchsorted(cell[order], np.arange(across * up))
    count = np.searchsorted(cell[order], np.arange(across * up), side="right") - start
    size = np.array([math.cos(low + (kk + 0.5) * (np.pi / 2 - low) / up) for kk in range(up)])          # cells near the pole are small
    full = count.reshape(across, up) / np.maximum(size, 0.06) > 0.10 * np.median((count.reshape(across, up) / np.maximum(size, 0.06))[count.reshape(across, up) > 0])
    reach = np.where(count > 0, r[order][np.minimum(start + (count * 0.90).astype(int), len(r) - 1)], 0.0).reshape(across, up)
    # corners take the mean of the full cells around them
    height, some = np.zeros((across, up + 1)), np.zeros((across, up + 1))
    for di in (0, -1):
        for dk in (0, -1):
            c, f = np.roll(reach, -di, 0), np.roll(full, -di, 0)
            rows = np.arange(up + 1) + dk
            ok = (rows >= 0) & (rows < up)
            height[:, ok] += (c * f)[:, rows[ok]]
            some[:, ok] += f[:, rows[ok]]
    height[:, up], some[:, up] = height[:, up].sum(), max(some[:, up].sum(), 1)
    height /= np.maximum(some, 1)
    a, b = np.meshgrid(-np.pi + np.arange(across) * 2 * np.pi / across, low + np.arange(up + 1) * (np.pi / 2 - low) / up, indexing="ij")
    v = middle + height[..., None] * np.stack([np.cos(b) * np.sin(a), -np.cos(b) * np.cos(a), np.sin(b)], -1)
    n = lambda ii, kk: (ii % across) * (up + 1) + kk
    faces = np.array([[n(ii, kk), n(ii, kk + 1), n(ii + 1, kk + 1), n(ii + 1, kk)] for ii in range(across) for kk in range(up) if full[ii, kk]], int)
    used, faces = np.unique(faces, return_inverse=True)
    v = v.reshape(-1, 3)[used]
    faces = faces.reshape(-1, 4)
    return v, np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]), near(v, 4)


def _rigid(a, b):
    """The turn and the middles that take points a to b."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    return (vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T), ca, cb


def crowd_material():
    """One material for everyone at a distance: color, cloth and hair come from the points of each body."""
    mat = bpy.data.materials.get("geosky_people")
    if mat is not None:
        return mat
    mat = bpy.data.materials.new("geosky_people")
    g = skin.G(mat)
    cloth = g.math("GREATER_THAN", g.attr("inside"), 0.0)
    hairy = g.attr("hairy")
    color = g.mix(cloth, g.attr("tint", "Vector"), g.attr("cloth", "Vector"))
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
        self.made, self.posed, self.report, self.free = {}, {}, [], set()
        self.model = self.baked = self.heads = self.fingers = None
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
        turns, shift = poses.solve(body, p.pose, seed=p.seed, ground=self.site.around(p), look=look, fingers=fingers, moment=p.moment,
                                   seat=None if seat is None else seat - float(self.site.height(*p.position[:2])), rounds=3 if level == "full" else 2)
        return body, turns, shift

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
                                "facing": round(p.facing), "level": level, "pixels_tall": round(tall), **facts, "seconds": round(time.time() - began, 2)})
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
            gap = float((v[:, 2] - ground(v[:, 0], v[:, 1])).min())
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
        body, turns, shift = self.pose(p, "full")
        with_age = ages.settings(p.age, p.look, int(p.skin.get("seed", 0))) if p.age is not None else {"skin": {}, "hair": {}}
        skin_params = ages.fill(SkinParams, p.skin, with_age["skin"])
        eyes = EyeParams.from_dict({"skin": skin_params.melanin, **p.eyes})
        hair, hands = ages.fill(HairParams, p.hair, with_age["hair"]), HandParams.from_dict(p.hands)
        for params in (skin_params, eyes, hair, hands):
            self.notes += [f"{p.name}: {note}" for note in params.notes]
        look = self.local(p, p.look_at) if isinstance(p.look_at, (list, tuple)) else None
        if look is None:                                                                    # eyes follow the head
            _, joints = body(turns, shift, rough=True)
            v, _ = body(turns, shift, rough=True)
            head = body.part("head")
            front = np.asarray(v)[head][body.rest[head, 1].argmin()] - np.asarray(joints)[body.J["head"]]
            look = np.asarray(joints)[body.J["head"]] + 40.0 * np.array([front[0], front[1], max(front[2] - 0.055, -0.03) if p.pose != "look_up" else front[2]])
        someone = person.build(self.model, body.identity, turns, look, skin_params, eyes, hair, name=p.name, expression=p.expression,
                               hand_params=hands, suit=p.suit if p.suit is not False else None, age=p.age, look=p.look, shift=shift)
        self._stand(someone.body, p)
        for ob in (someone.body, *someone.body.children):
            for c in list(ob.users_collection):
                c.objects.unlink(ob)
            collection.objects.link(ob)
        self.near.append(someone)
        v, joints = body(turns, shift)
        return {"ground": self._feet(p, body, v, joints), "height_m": round(float(np.ptp(body.rest[:, 2])), 2)}

    def _light(self, p, level, collection) -> dict:
        if self.baked is None:
            self.baked = Baked(self.model)
            self.heads = Heads(self.baked)
        body, turns, shift = self.pose(p, level, aged=True)
        v, joints = body(turns, shift)
        v, small = np.asarray(v, F), body.model
        rows = small.vertex_indices
        young = {"skin": {}, "hair": {}}
        own = ages.settings(p.age, p.look, int(p.skin.get("seed", 0))) if p.age is not None else young
        near_age = self._like(own["hair"], p.look) if p.age is not None else young
        skin_params = SkinParams.from_dict({**own["skin"], **p.skin})                       # one of a few heads of hair, not one for each
        hair = HairParams.from_dict({**near_age["hair"], **({"gray": own["hair"]["gray"]} if p.age is not None else {}), **p.hair})
        iris = p.eyes.get("iris", EyeParams().iris)
        tint = self.baked.colors(skin_params.melanin, skin_params, iris, hair.pigment, hair.red, hair.gray, rows)
        locks = hair_color(hair.pigment, hair.red, hair.gray)
        inside = np.full(len(v), -1.0)
        if p.suit is not False:
            cut = suit.Cut({"rest": body.rest, "rest_joints": body.joints, "joint_names": self.names, "segment": body.segment}) if level < 3 else \
                self._plain_cut(level)
            inside = cut(body.rest if level < 3 else self.baked.figure.rest[rows], cut.arm_share)
        locks_shape = self.heads.of(hair, shell=level >= 2)
        head = self.heads.head
        identity_head = self._head_moves(body, small, rows)
        on_head = body.part("head")
        turn, center, to = _rigid(body.rest[on_head], v[on_head].astype(float))
        faces, hairy = small.triangles, np.zeros(len(v))
        if level >= 2:
            sv, sf, bound = locks_shape
            shell = self.heads.carry(sv, bound, identity_head, turn, center, to)
            if level == 2:
                tint = tint + (locks - tint) * (0.75 * self._brows(rows))[:, None]
            faces = np.concatenate([faces, sf + len(v)])
            v = np.concatenate([v, shell])
            tint = np.concatenate([tint, np.repeat(locks[None], len(shell), 0)])
            inside, hairy = np.concatenate([inside, np.full(len(shell), -1.0)]), np.concatenate([hairy, np.ones(len(shell))])
        else:
            under = self.heads.under[id(locks_shape)][rows][:, None]
            tint = tint + (0.6 * locks - tint) * 0.85 * under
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
        face._put(me, "cloth", np.repeat(np.asarray(p.suit if p.suit is not False else (0, 0, 0), F)[None], len(v), 0))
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
                pigment = np.where(gray, 0.04, np.clip(s.pigment[:n] + hair.pigment - s.middle, 0.02, 0.98))
                drawn.append(replace(s, points=points, radius=s.radius[:n] / share, pigment=pigment, red=hair.red, bleach=hair.bleach if hair.style != "crop" else 0.0))
            for one in face.add_hair(ob, drawn):
                person._own(one, p.name)
                for c in list(one.users_collection):
                    c.objects.unlink(one)
                collection.objects.link(one)
        return {"ground": self._feet(p, body, v, joints) if level < 3 else [], "height_m": round(float(np.ptp(body.rest[:, 2])), 2)}

    def _like(self, hair, look):
        """Of a few people of three ages, whoever has lost about as much hair."""
        if look not in self.made:
            self.made[look] = [ages.settings(y, look, seed) for y in (30, 55, 75) for seed in ((1, 3) if look == "man" else (1,))]    # 1 keeps most of it, 3 loses it
        return min(self.made[look], key=lambda one: sum(abs(one["hair"][k] - hair[k]) / size for k, size in (("bald", 1.0), ("recession", 0.65), ("density", 0.3))))

    def _plain_cut(self, level):
        """Far off, where the suit ends is worked out once, on the ordinary body."""
        key = f"cut_{level}"
        if key not in self.made:
            rows = self._lod(level).vertex_indices
            full = self.baked.figure.rest
            cut = suit.Cut({"rest": full, "rest_joints": self.model.template_joints, "joint_names": self.names, "segment": self.baked.segment})
            cut.arm_share = cut.arm_share[rows]
            self.made[key] = cut
        return self.made[key]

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
        out = {}
        for someone in self.near:
            facts = someone.view(camera, resolution, most=min(person.MOST_QUADS, MOST_QUADS / max(len(self.near), 1) * 1.5))
            out[someone.body.name] = {k: facts[k] for k in ("distance", "quads", "edge_pixels")}
        return out
