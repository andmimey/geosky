"""A whole person in Blender: body, skin, eyes, lips, hair, hands and feet, ready for a camera at any distance. Experimental.

    from geosky.people import Model, person, traits
    model = Model()
    someone = person.build(model, traits.design(model, "woman", seed=3), hair=person.HairParams(style="bob"))
    someone.show({"smile": 0.6, "blink": 0.2})       # another face, or a whole one: "laugh"; see expression.py
    someone.view(camera, resolution)                 # before every picture: how fine the skin and the hair have to be
    render.still("portrait.png", camera)

``geosky person woman`` draws a portrait from the command line.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import bpy
import numpy as np

from . import creases, ears, face, features, hand_pose, hands, lod, motion, skin
from . import age as years
from . import shoes as footwear
from . import suit as suits
from . import expression as faces
from . import eyes as eye_shapes
from . import hair as hair_shapes
from . import sculpt as shapes
from .dressing.wardrobe import Sewn
from .eyes import EyeParams
from .hair import HairParams
from .hair_motion import Locks
from .hands import HandParams
from .sculpt import SculptParams
from .shoes import ShoeParams
from .skin import SkinParams
from .surface import Figure, unit

F = np.float32
SLOTS = ("skin", "eye_interior", "eye_exterior", "teeth_gums", "tongue")
_number = itertools.count(1)

#: Quads the skin may be divided into for one picture. Twice as many no longer fit on a graphics card of 8 GB.
MOST_QUADS = 12e6
#: Attributes of the body for wrinkles: how far the skin of three areas is pushed together, with "_at" the coordinate across
#: the lines, and with "_in" how much of the area a vertex belongs to.
CREASES = {"crease_a": ("forehead", "glabella", "crows_feet"), "crease_b": ("nose", "nasolabial", "lips")}
#: Skin outside the picture is divided this much more coarsely.
OUTSIDE = 24.0


def slots(model) -> np.ndarray:
    """The material slot of every quad, as an index into SLOTS."""
    inside = lambda *names: np.any([model.group(n) > 0 for n in names], axis=0)[model.quads].all(1)
    out = np.zeros(len(model.quads), np.int32)
    for k, names in ((3, ("teeth", "gums")), (4, ("tongue",)), (1, ("eye_interiors",)), (2, ("eye_exteriors",))):
        out[inside(*names)] = k
    return out


def arrays(model, figure: Figure, identity=None) -> dict:
    """The body as the skin wants it: vertices, quads, the nearest joint of every vertex, and its groups."""
    joints = model.shape(identity)[1]
    return {"verts": figure.vertices.astype(F), "rest": figure.rest.astype(F), "quads": model.quads, "uvs": model.data["uvs"],
            "tiles": np.where(slots(model) == 0, skin.skin_flat.SKIN_TILE, 0), "segment": model.control[model.w_idx[:, 0]],
            "joints": joints, "rest_joints": joints, "joint_names": model.joint_names,
            **{"g_" + n: np.asarray(model.group(n), F) for n in model._groups}}


def _mesh(model, data, name):
    v, q = data["verts"], np.asarray(data["quads"], np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.loops.add(q.size)
    me.polygons.add(len(q))
    me.vertices.foreach_set("co", v.ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, q.size, 4, dtype=np.int32))
    me.loops.foreach_set("vertex_index", q.ravel())
    me.polygons.foreach_set("material_index", slots(model))
    me.polygons.foreach_set("use_smooth", np.ones(len(q), bool))
    me.update(calc_edges=True)
    face._put(me, "rest", data["rest"])                             # for textures that must not swim when the body moves
    for group in ("irises", "pupils", "scleras", "gums", "mouth_sock"):
        face._put(me, group, data["g_" + group])
    return me


class Person:
    """What ``build`` returns. ``body`` is the mesh object; the eyes' small parts, the nails and the hair are its children."""

    def __init__(self, model, body, figure, parts, strands, hair, materials, sheets, frames):
        self.model, self.body, self.figure, self.parts, self.strands, self.hair = model, body, figure, parts, strands, hair
        self.materials, self.sheets, self.vertices, self.face, self.held = materials, sheets, figure.vertices, None, None
        self.at_rest = parts, strands
        self.locks = None
        self.cloth = None
        self.folds = None
        self.carrier, self.moved, self.along, self.posed, self.clothes = None, None, [], (None, None), []       # for small movements of a posed body
        self.covered = None                                                 # vertices under the suit, if there is one
        self.frames = frames                                                # of hands and feet, for a camera: middle, along, palm or sole, thumb or big toe

    def _folds(self, upright, weights):
        controls = dict(zip(faces.names(), weights))
        fields = creases.fields(self.figure, upright, faces.places(self.model), controls, self.folds)
        for name, values in fields.items():
            face._put(self.body.data, "fold_" + name, values)

    def show(self, values="relaxed", strength: float = 1.0, gaze=None, body: dict | None = None):
        """Put a face on: a dict of controls, or the name of one of ``expression.EXPRESSIONS``. Eyelids, lashes, brows and tears go
        along. Call ``view`` afterwards. The first time takes some seconds, after that about one. For a film ``motion.Motion`` gives all four for
        any time: ``gaze`` turns the eyes, degrees to the person's left and up, and ``body`` moves head, chest and shoulders a little (``motion.Moment``)."""
        if self.face is None:
            self.face = faces.Face(self.model, self.figure)
            self.held = self.face.hold(*self.at_rest)
            for name, group in CREASES.items():
                places = self.face.crease_places()
                face._put(self.body.data, name + "_at", np.stack([places[area][1] for area in group], 1))
                face._put(self.body.data, name + "_in", np.stack([places[area][0] for area in group], 1))
        if self.folds and not isinstance(values, np.ndarray):
            values = faces.settle_values(values, strength)
        self.vertices = self.faced = self.face(values, strength, gaze)
        if self.folds:
            self._folds(self.face.upright(self.vertices), values)
        self.parts, self.strands = self.held(self.vertices)
        short = self.face.creases(self.vertices)
        fold = self.held.lid_fold(self.vertices) if "lid_fold" in self.figure.marks else None      # measured before the head moves
        self._move(body)
        self.body.data.vertices.foreach_set("co", self.vertices.astype(F).ravel())
        self.body.data.update()
        for ob, sheet in zip(self.sheets, self.parts.sheets):
            ob.data.vertices.foreach_set("co", sheet.vertices.astype(F).ravel())
            for name in ("fold_t", "lip_meet"):                             # the values that change with the face
                if name in sheet.values:
                    face._put(ob.data, name, sheet.values[name])
            ob.data.update()
        if fold is not None:
            face._put(self.body.data, "lid_fold", fold)
        for name, group in CREASES.items():
            face._put(self.body.data, name, np.stack([short[area] for area in group], 1))

    def _move(self, body):
        """Head, chest and shoulders, and all that is fixed to them."""
        if self.carrier is None:
            if not body:
                return
            self.carrier = motion.Carrier(self.model, *self.posed, self.figure)
            small = [ob for ob in self.body.children if ob.type == "MESH" and not ob.get("geosky_face")] + list(self.clothes)       # nails, shoes, cloth
            for ob in small:
                if ob.type == "CURVE":                                      # the stitching thread
                    at = np.array([p.co[:3] for s in ob.data.splines for p in s.points], F)
                    if not len(at):
                        continue
                else:
                    at = np.empty((len(ob.data.vertices), 3), F)
                    ob.data.vertices.foreach_get("co", at.ravel())
                self.along.append((ob, at, self.carrier.tie(at)))
        self.moved = moved = self.carrier.at(body)
        self.vertices = moved(self.vertices)
        self.parts = replace(self.parts, sheets=[replace(s, vertices=moved.head(s.vertices)) for s in self.parts.sheets])
        swing = (body or {}).get("swing")
        if (swing and self.hair.swing and any(swing)) or (body and self.cloth is not None):
            for rest, s in zip(self.at_rest[1], self.strands):
                if s.name == "scalp" and len(s):
                    if self.locks is None:
                        self.locks = Locks(self.figure, rest.points, self.hair.style, self.cloth)
                    skin = (self.vertices - moved.head(self.figure.vertices)) @ moved.turn[moved._head]
                    self.locks.move(s.points, swing or (0.,) * 12, self.hair.swing, skin)
        self.strands = [replace(s, points=_turned(moved, s.points)) for s in self.strands]
        for ob, at, ties in self.along:
            v = moved.near(at, ties).astype(F)
            if ob.type == "CURVE":
                stitches = np.c_[v, np.ones(len(v), F)]
                start = 0
                for s in ob.data.splines:
                    s.points.foreach_set("co", stitches[start:start + len(s.points)].ravel())
                    start += len(s.points)
            else:
                ob.data.vertices.foreach_set("co", v.ravel())
                ob.data.update()

    def quads_for(self, camera, resolution, edge: float = 1.0) -> float:
        """About how many quads the skin is divided into when an edge is ``edge`` pixels long."""
        long, seen = self._pixels(camera, resolution)
        return float(((long / (edge * np.where(seen, 1.0, OUTSIDE))) ** 2 + 1).sum())

    def _pixels(self, camera, resolution):
        """How many pixels long an edge of each quad is, and which quads the camera has in its picture."""
        me, res = self.body.data, resolution
        n = len(me.polygons)
        c, a = np.empty(n * 3, F), np.empty(n, F)
        me.polygons.foreach_get("center", c)
        me.polygons.foreach_get("area", a)
        M = np.array(camera.matrix_world.inverted() @ self.body.matrix_world)
        q = c.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        depth = np.maximum(-q[:, 2], 0.0)
        wide = camera.data.sensor_width / 2 / camera.data.lens * min(1.0, res[0] / res[1])       # half the picture's width at 1 m
        seen = (np.abs(q[:, 0]) < depth * wide * 1.1) & (np.abs(q[:, 1]) < depth * wide * res[1] / res[0] * 1.1) & (depth > 0)
        pixel = np.maximum(np.where(seen, depth, np.linalg.norm(q, axis=1)), 0.01) * 2 * wide / res[0]
        return np.sqrt(a) / pixel, seen

    def view(self, camera, resolution, edge: float = 1.0, most: float = MOST_QUADS, evenly: bool = False) -> dict:
        """Make the person as fine as this camera needs: skin divided until its edges are ``edge`` pixels long, hair
        thinned with distance, and down on the skin when the camera is within half a meter. ``most`` is
        the number of quads to stay under, for a scene that holds more than this person. ``evenly`` divides every quad
        the same number of times and not by pixels: in scenes with a tree and grass, Cycles (5.3) left out whole bodies that were divided by pixels."""
        bpy.context.view_layer.update()
        eye = np.array(camera.matrix_world.translation)
        gap = np.linalg.norm(self.vertices @ np.array(self.body.matrix_world)[:3, :3].T
                             + np.array(self.body.matrix_world)[:3, 3] - eye, axis=1)
        distance = float(gap.min())
        old = self.body.modifiers.get("fine")
        if old:
            self.body.modifiers.remove(old)                                                      # hair stands on the plain mesh
        drawn = hair_shapes.thin(self.strands, distance)
        if distance < 0.5 and not (self.covered is not None and self.covered[gap.argmin()]):
            down = hair_shapes.down(self.figure, self.figure.vertices[gap.argmin()], 0.05, self.at_rest[0].lids, self.hair)
            down = self.held.also([down], self.faced) if self.held else [down]
            drawn += hair_shapes.thin([replace(s, points=_turned(self.moved, s.points)) for s in down] if self.moved else down, distance)
        for ob in face.add_hair(self.body, drawn):
            _own(ob, self.body.name)
        for m in [m for m in bpy.data.materials if m.name.startswith("hair_") and not m.users]:   # of the hair before
            bpy.data.materials.remove(m)
        count = self.quads_for(camera, resolution, edge)
        if count > most:
            edge *= float(np.sqrt(count / most)) * 1.05
        fine = self.body.modifiers.new("fine", "SUBSURF")
        fine.levels = 1
        if evenly:
            long, seen = self._pixels(camera, resolution)
            fine.render_levels = lod.even_level(long, seen, most)
            count = len(long) * 4 ** fine.render_levels
            edge = float(np.median(long[seen] if seen.any() else long)) / 2 ** fine.render_levels
        else:
            fine.use_adaptive_subdivision, fine.adaptive_space, fine.adaptive_pixel_size = True, "PIXEL", edge
        cycles = bpy.context.scene.cycles
        cycles.dicing_camera, cycles.offscreen_dicing_scale, cycles.max_subdivisions = camera, OUTSIDE, 9
        for name in ("skin", "hands"):
            skin.set_view(camera, resolution, self.materials[name])
        return {"distance": round(distance, 3), "quads": round(min(count, most)), "edge_pixels": round(edge, 2),
                "hairs": {s.name: len(s) for s in drawn}}


def _turned(moved, points):
    """Hairs that go with the head as one."""
    return moved.head(points.reshape(-1, 3)).reshape(points.shape)


def _own(ob, name):
    """Materials are found by their names while a person is made. Give them this person's name, or the next one changes them."""
    for m in ob.data.materials:
        if m and not m.name.endswith("." + name):
            m.name = f"{m.name}.{name}"


def _with_lips(skin: dict, look: str) -> dict:
    """Numbers for the skin with the red of the lips that goes with the rest, unless it is given."""
    return {"lips": shapes.lip_tone(skin.get("melanin", SkinParams().melanin), int(skin.get("seed", 0)), look), **skin}


def build(model, identity=None, rotations=None, look_at=None, skin_params: SkinParams | dict | None = None, eyes: EyeParams | dict | None = None,
          hair: HairParams | dict | None = None, name: str | None = None, expression="relaxed", hand_params: HandParams | None = None,
          suit: bool | tuple | Sewn | None = True, age: float | None = None, look: str = "woman", shift=None,
          sculpt: SculptParams | dict | None = None, clothes=None, clothes_colors: dict | None = None, shoes: ShoeParams | dict | str | bool | None = None, shaved: bool = False,
          details: features.Features | None = None, *, seed=None, hair_color=None, beard=None, colors=None, occasion=None) -> Person:
    """Make a person in the open scene, feet on the ground at the origin, facing -y. ``rotations`` pose the joints as in
    ``Model`` (``hand_pose.standing`` lets the arms hang); ``look_at`` is the point the eyes turn to. Growing the hair takes most of the time: a few seconds for short
    hair, up to half a minute for a bob. ``expression`` is the face to start with, as for ``Person.show``; None leaves the
    body's own, which looks a little blank. ``suit`` is a plain dark suit from the neck to the ankles, until there are clothes, or its
    color in linear RGB; False or None leaves the bare body. ``age`` in years (20 to 85) changes the face and sets what ``skin_params`` and ``hair`` leave open: both may
    be a dict of some values, while a ready set is taken as it is. ``look`` is "woman" or "man", who age differently.
    Age gives folds automatically. Set ``skin_params={"creases": 1, "sharpness": 1}`` for a sharp cut.
    ``shift`` moves the body as ``rotations`` need it (``poses.solve``), for feet that do not stand on level ground.
    ``shaved`` uses the low edge of a shaved beard for the skin shadow.
    ``details`` takes features.draw(seed) for a plain look. Leave it out for a designed face.
    ``sculpt`` is what the body's own numbers cannot do: ``sculpt.SculptParams`` or a dict of some of them, as {"lean": 0.7}.
    Give ``seed`` to draw a style, or ask for a cut, hair_color, beard, clothes class, colors, occasion or shoes as in a mix.
    Named outfits here use the plain shapes. For sewn clothes, ``clothes`` is a garment file of ``dressing.wear`` for this very identity (with ``age``, what ``age.older`` makes of it) and these rotations: the body is shown as the cloth pressed it, and
    the suit is left off; ``clothes_colors`` as ``dressing.garments.add`` takes them.
    ``shoes`` is "sneaker", "leather", ``shoes.ShoeParams`` or a dict of some of them; the body then stands higher by their soles. None is barefoot."""
    from . import style
    hair, shoes, clothes, suit = style.for_build(seed, look, age, skin_params, hair, shoes, clothes, suit,
                                                hair_color=hair_color, beard=beard, colors=colors, occasion=occasion)
    shoes = footwear.chosen(shoes)
    with_age = years.defaults(age, look, skin_params, getattr(skin_params, "seed", 0))
    if not isinstance(skin_params, SkinParams):
        skin_params = _with_lips(skin_params or {}, look)
    skin_params, hair = years.fill(SkinParams, skin_params, with_age["skin"]), years.fill(HairParams, hair, with_age["hair"])
    if age is not None:
        identity = years.older(model, identity, age)
    name = name or f"person_{next(_number)}"
    eyes = years.fill(EyeParams, eyes, {"skin": skin_params.melanin, **shapes.eyes(sculpt), **with_age["eyes"]})
    if isinstance(suit, Sewn):
        from .dressing import colors, wardrobe
        clothes = wardrobe.wear(identity, rotations, wardrobe.OUTFITS[suit.outfit], shoes=shoes, walking=suit.walking)
        clothes_colors, upper = colors.choose(suit.outfit, suit.seed, model=shoes.model if shoes else "sneaker")
        if shoes and shoes.color is None:
            shoes = replace(shoes, color=upper)
        rotations = np.load(clothes)["rotations"]                        # the solver may have opened the arms
    plain = Figure.from_model(model, identity, rotations=rotations, translation=shift)
    figure = shapes.shape(model, features.shape(model, plain, details, sculpt), sculpt)
    if clothes is not None:
        worn, suit = np.load(clothes), None
        if not (np.allclose(worn["rotations"], rotations, atol=1e-4) and np.allclose(worn["identity"], identity, atol=1e-4)):
            raise ValueError(f"{clothes} was made for another person or pose")
        from .dressing import shod
        if "shoes" in worn and str(worn["shoes"]) != shod.worn_with(shoes):
            raise ValueError(f"{clothes} was made for {str(worn['shoes']) or 'bare feet'}, not for {shod.worn_with(shoes) or 'bare feet'}")
        from .dressing import finish
        free = finish.above_collar(worn)[:, None]                           # sculpted collarbones stay under the shirt they were not dressed with
        figure.rest = plain.rest + free * (figure.rest - plain.rest)
        figure.vertices = plain.vertices + free * (figure.vertices - plain.vertices) + worn["push"]      # skin that gave way under the cloth; all else sits on it
    if age is not None:
        before, figure = figure, years.sag(figure, age, aging=skin_params.aging, seed=skin_params.seed, look=look)
        if clothes is not None:                                             # above the collar only, like what is sculpted
            figure.rest = before.rest + free * (figure.rest - before.rest)
            figure.vertices = before.vertices + free * (figure.vertices - before.vertices)
    if shift is None:
        figure.vertices[:, 2] -= figure.vertices[:, 2].min()
    if shoes:
        figure.vertices[:, 2] += footwear.height(shoes)
    if clothes is not None:                                                 # cloth lies where the body stood when it was dressed; told by the legs, as a face may be sculpted
        legs = worn["body_v"][:, 2] < 0.45 * worn["body_v"][:, 2].max()
        moved = np.median((figure.vertices - worn["body_v"])[legs], axis=0)
    figure = ears.fold(figure, details)
    figure, _ = eye_shapes.settle(figure, look_at, eyes)
    figure = faces.settle_teeth(figure, skin_params.seed, look=look, age=age)
    parts = eye_shapes.parts(figure, eyes)
    data = arrays(model, figure, identity)
    data["shaved"] = shaved
    body = bpy.data.objects.new(name, _mesh(model, data, name))
    bpy.context.scene.collection.objects.link(body)

    materials = face.eye_materials(eyes, parts.iris_radius)
    materials["skin"] = skin.make_skin(skin_params, mat=bpy.data.materials.new("skin"))
    skin.tint_mouth(skin_params.melanin, materials["teeth_gums"], materials["tongue"])
    for slot in SLOTS:
        body.data.materials.append(materials[slot])
    skin.add_skin_attributes(body, data)
    face._put(body.data, "tooth", figure.marks["tooth"])
    if "lid_fold" in figure.marks:
        face._put(body.data, "lid_fold", figure.marks["lid_fold"])
    made = hands.shapes(data, hand_params)
    if shoes:
        made = footwear.without_toenails(made, model.joint_names)
    materials["hands"], materials["nails"] = bpy.data.materials.new("skin_hands"), bpy.data.materials.new("nail")
    hands.make_materials(made, skin_params, hand_params, materials["hands"], materials["nails"])
    _own(hands.add(body, made, materials["hands"], materials["nails"]), name)
    covered = None
    if isinstance(suit, dict) and suit.get("outfit") not in (None, "none") and not suits.designed(skin_params):
        materials["suit"], covered = suits.outfit(body, data, suit, skin_params.seed if seed is None else seed)
    elif suit:
        materials["suit"] = suits.wear(body, data, materials, suits.COLOR if suit is True else suit)
    if shoes:
        for ob in footwear.wear(body, data, shoes):
            _own(ob, name)
    sheets = face.add_parts(body, parts, eyes)
    for ob in sheets:
        _own(ob, name)
    skin.tint_mouth(skin_params.melanin, materials["teeth_gums"], materials["tongue"])           # add_parts filled them again
    _own(body, name)
    someone = Person(model, body, figure, parts, hair_shapes.grow(figure, parts.lids, hair), hair, materials, sheets, made["frames"])
    face._put(body.data, "roots", hair_shapes.under_skin(figure, someone.strands, hair))
    someone.posed = identity, rotations
    if covered is not None:
        someone.covered = covered
    elif suit:
        cut = suits.Cut(data, suit.get("outfit") if isinstance(suit, dict) else None)
        someone.covered = cut(data["rest"], cut.arm_share) > 0
    if clothes is not None:
        from .dressing import garments, hair as drape
        surfaces = []
        someone.clothes = garments.add(worn, colors=clothes_colors, offset=moved, surfaces=surfaces, look=look)
        scalp = next(s for s in someone.strands if s.name == "scalp")
        someone.cloth = drape.settle(scalp.points, hair, figure.vertices[figure["ears"]].mean(0), surfaces)
        for ob in someone.clothes:
            _own(ob, name)
            if shift is not None:                                        # a scene puts the body and its children in place together
                ob.parent = body
    if skin_params.creases > 0:
        shape = sculpt if isinstance(sculpt, SculptParams) else SculptParams.from_dict(sculpt or {})
        lean = np.clip(shape.lean - .6 * shape.cheek_fat, -1., 1.5)
        someone.folds = creases.CreaseParams(depth=skin_params.creases, age=years.face_age(age or 25., skin_params.aging, skin_params.seed, look),
                                             sharpness=skin_params.sharpness,
                                             lean=lean, seed=skin_params.seed, sex=look)
        face._put(body.data, "fold_lips", figure["upper_lip"] | figure["lower_lip"])
        if expression is None:
            someone._folds(figure.vertices @ figure.turned().T, ())
    if expression is not None:
        someone.show(expression)
    return someone


VIEWS = ("front", "side", "back", "eye", "hand", "palm", "foot", "figure", "figure_side", "figure_back")


def portrait(out: str, look: str = "woman", seed: int = 3, traits: dict | None = None, variety: float = 0.5, skin_params: dict | None = None,
             eyes: dict | None = None, hair: dict | None = None, views=("front",), scale: float = 1.0, samples: int = 192, expression="relaxed",
             hands: dict | None = None, suit: bool | None = True, weight: str | None = "right", age: float | None = None, who: dict | str | None = None,
             sculpt: dict | None = None, clothes: str | None = None, clothes_colors: dict | None = None, shoes: dict | str | None = None,
             pose: str = "stand", moment: int | None = None) -> dict:
    """Pictures of one person in soft daylight, for ``geosky person``: the head, a hand, a palm, a foot or the whole figure. ``look`` and ``traits`` say who, as in
    ``traits.design``; ``skin_params``, ``eyes``, ``hair``, ``hands`` and ``sculpt`` change the parameters of those parts; ``expression`` is a whole face or a dict of controls; ``suit`` and ``shoes`` as for ``build``, and
    ``weight`` the leg the person stands on (``hand_pose.standing``), None for both; ``age`` in years sets what the others leave open.
    An explicit sculpt, even {}, keeps the face as given, without the usual bones, brow hair and shadow.
    ``who`` draws the person from a mix of ``population.py`` instead of ``look``; everything else given here still counts. ``clothes`` is a garment file and ``clothes_colors`` its dyes, as for ``build``."""
    import os
    import time

    from .. import render, scene
    from . import traits as people_traits
    from .model import Model

    started = time.time()
    unknown = sorted(set(views) - set(VIEWS))
    if unknown:
        raise ValueError(f"no view {', '.join(unknown)}; there are {', '.join(VIEWS)}")
    model = Model()
    if who is not None:
        from . import population
        mix = {"preset": who} if isinstance(who, str) else dict(who)
        mix["traits"] = {**(mix.get("traits") or {}), **(traits or {})}
        drawn = population.draw(model, {**mix, **({"age": age} if age is not None else {})}, seed=seed)
        details = drawn.features(sculpt)
        look, age, identity = drawn.look, drawn.age, drawn.identity
        skin_params = {**drawn.skin, **(skin_params or {})}
        hair = {**drawn.hair, **(hair or {})}
        eyes = {**drawn.eyes, "skin": skin_params["melanin"], **shapes.eyes(sculpt), **(mix.get("eyes") or {}), **(eyes or {})}
    else:
        face_seed = people_traits.face_seed(look, seed)
        details = features.draw(face_seed, variety, given=traits or {}, sculpt=sculpt)
        wanted = {**people_traits.LOOKS[look], **(traits or {})}
        identity = people_traits.design(model, wanted, seed=seed, variety=variety)
    if clothes is not None:
        turns = np.load(clothes)["rotations"]                                # the arms may have been held a little further out for the cloth
    elif pose == "walk":
        from .dressing import walk
        turns = walk.turns(model, identity, seed, shoes, moment)
    else:
        turns = hand_pose.standing(model, identity, forward=(90.0 if "palm" in views else 0.0, 0.0), weight=weight)
    with_age = years.defaults(age, look, skin_params, seed)
    ordinary = who is None and sculpt is None
    if who is None:
        sculpt, skin_params, hair = shapes.defaults(model, identity, look, seed, age, sculpt, skin_params or {}, hair or {}, with_age["hair"])
    skin_params = SkinParams.from_dict(_with_lips({**with_age["skin"], "seed": seed, **(skin_params or {})}, look))
    sculpted = SculptParams.from_dict(sculpt or {})
    if who is None:
        base = {**features.eyes(face_seed, skin_params.melanin, variety), **shapes.eyes(sculpted)}
        eyes = {"skin": skin_params.melanin, **years.aged_eyes(base, with_age["eyes"]), **(eyes or {})}
    eyes = EyeParams.from_dict(eyes)
    hair = hair or {}
    cut = hair_shapes.usual(look, seed, hair.get("bald", with_age["hair"].get("bald", 0.0)))
    hair = HairParams.from_dict({**with_age["hair"], "style": cut, "seed": seed, **hair})
    hand_params = HandParams.from_dict(hands or {})
    notes = skin_params.notes + eyes.notes + hair.notes + hand_params.notes + sculpted.notes
    shoes = footwear.chosen(shoes)
    notes = notes + (shoes.notes if shoes else [])

    scene.reset()
    scene.set_sky(sun_elevation=38, sun_azimuth=222, strength=1.0, sun_strength=0.55)
    scene.add_ground(color=(0.20, 0.22, 0.13))
    figure = Figure.from_model(model, identity, rotations=turns)
    floor = figure.vertices[:, 2].min() - (footwear.height(shoes) if shoes else 0.0)
    nose = figure.vertices[figure["nose_region"]].mean(0) - [0, 0, floor]
    middle = figure.vertices[figure["ears"]].mean(0) - [0, 0, floor]
    someone = build(model, identity, turns, nose + [0.42, -1.62, 0.03], skin_params, eyes, hair, name=look, expression=expression, hand_params=hand_params, suit=suit, age=age, look=look, sculpt=sculpted, clothes=clothes, clothes_colors=clothes_colors,
                    details=details, shoes=shoes, shaved=ordinary)
    left = someone.figure
    pupil = left.vertices[left["pupils"] & left["left_eye"]].mean(0)
    cameras = {"front": (nose + [0.42, -1.62, 0.055], nose + [0.012, 0.0, 0.012], 170, (1200, 1500), 0.55),
               "side": (middle + [1.7, 0.0, 0.05], middle, 135, (1200, 1500), 1.0),
               "back": (middle + [0.0, 1.7, 0.05], middle, 135, (1200, 1500), 1.0),
               "eye": (pupil + [0.035, -0.13, 0.005], pupil + [0.004, 0.0, 0.004], 90, (1500, 1000), 1.0)}
    at, along, palm, thumb = someone.frames["right_hand"]
    cameras["hand"] = (at + 0.40 * unit(-palm + 0.35 * along + 0.60 * thumb), at, 62, (1200, 1200), 0.75)
    at, along, palm, _ = someone.frames["left_hand"]
    cameras["palm"] = (at + 0.40 * unit(palm + 0.10 * along), at, 62, (1200, 1200), 0.55)
    at, along, _, inner = someone.frames["left_foot"]
    cameras["foot"] = (at + 0.36 * unit(0.55 * along - 0.15 * inner + [0, 0, 0.75]), at - 0.02 * along, 75, (1200, 1200), 0.55)
    tall = someone.vertices[:, 2].max()
    across = 0.5 * (someone.vertices[:, 0].min() + someone.vertices[:, 0].max())
    cameras["figure"] = (np.array([across + 1.5, -6.4, 0.72 * tall]), np.array([across, 0.0, 0.50 * tall]), 112, (1000, 1500), 0.55)
    cameras["figure_side"] = (np.array([across + 6.4, -0.6, 0.62 * tall]), np.array([across, 0.0, 0.50 * tall]), 112, (1000, 1500), 0.8)
    cameras["figure_back"] = (np.array([across + 1.0, 6.4, 0.62 * tall]), np.array([across, 0.0, 0.50 * tall]), 112, (1000, 1500), 0.8)
    os.makedirs(out, exist_ok=True)
    report = {**({"who": drawn.to_dict()} if who is not None else {}), "look": look, "seed": seed, "notes": notes, "traits": {k: round(v[1], 2) for k, v in people_traits.measure(model, identity).items()},
              "built_seconds": round(time.time() - started, 1), "images": {}}
    for view in views:
        at, target, lens, size, exposure = cameras[view]
        size = (int(size[0] * scale), int(size[1] * scale))
        camera = scene.look_at(tuple(map(float, at)), tuple(map(float, target)), lens=lens, name=view)
        camera.data.clip_start = 0.005
        camera.data.dof.use_dof = True
        camera.data.dof.focus_distance = float(np.linalg.norm(at - target)) - (0.09 if view in ("side", "back") else 0.0)
        camera.data.dof.aperture_fstop = {"eye": 16.0, "hand": 22.0, "palm": 22.0, "foot": 22.0}.get(view, 5.6)
        render.configure(resolution=size, samples=samples, exposure=exposure, look="AgX - Medium High Contrast")
        bpy.context.scene.cycles.diffuse_bounces = 8                          # an open mouth is lit by what its walls throw back
        began = time.time()
        fine = someone.view(camera, size)
        path = os.path.join(out, f"{look}_{seed}_{view}.png")
        render.still(path, camera)
        report["images"][view] = {"path": path, "seconds": round(time.time() - began, 1), **fine}
    return report
