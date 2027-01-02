"""What grows in a field beside its grass: kinds sown each in their own way, single plants set into the picture, and a crop.

Three keys of a grass spec end here::

    "grass": {"preset": "lush",
              "plants": [{"species": "cow_parsley", "density": 0.9, "patchiness": 0.75, "patch_size": 3},
                         {"species": "charlock", "density": 0.5, "range": [3, 60]}],
              "stand": [{"species": "hedge_mustard", "across": 0.7, "top": 0.2, "distance": 4}],
              "crop": {"preset": "wheat", "ears": 250, "row_spacing": 0.15}}

:func:`plant_layers` and :func:`crop_layers` decide what is modeled and how thickly it is sown at each distance, and
return layers as :func:`geosky.ground.grass.plan_layers` does. :func:`seen_at` and :func:`settle` work out where a plant has to stand so that its top
appears at a given place of the picture. None of that needs Blender. :func:`stand` makes the placed plants as objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import cereals, field_plants, grass_wind
from . import flora_geometry as flora
from . import grass_geometry as geo

CEREALS = ("wheat",)


# ------------------------------------------------------------------------------------- parameters
@dataclass
class PlantShape(ParamSet):
    """How a plant looks. Each species follows some of these; one that is asked for and has no effect is named in the notes."""
    seeding: float | None = P(None, 0.0, 1.0, "How far flowering has gone: 0 is all flowers, 1 all fruit. For cow_parsley white umbels turn to green seed heads, for charlock the yellow spike becomes pods. Leave empty for a natural mix.", "shape")
    fullness: float = P(1.0, 0.3, 2.5, "How richly a plant branches and bears heads or leaves. Lower it to 0.4 for a plant at the lens, where each umbel is to be seen on its own. Not for hedge_mustard.", "shape")
    head_size: float = P(1.0, 0.4, 2.5, "Width of the umbels of cow_parsley; wider ones are also more closed. 1 is 4 to 7 cm, 1.7 a large plate.", "shape")
    stoutness: float = P(1.0, 0.4, 3.0, "Thickness of the stems of hedge_mustard and dock. Raise it to 1.5 when they have to read as strokes against the sky.", "shape")

    def describe(self) -> list[dict]:
        return sorted(super().describe(), key=lambda row: row["group"] == "shape")          # what to sow comes first, how it looks last


@dataclass
class SownPlant(PlantShape):
    """One entry of ``plants``: a kind with its own density, height, patches and range."""
    species: str = P("cow_parsley", doc="What to sow: " + ", ".join(flora.SPECIES) + ".", group="sowing")
    density: float = P(1.0, 0.0, 80.0, "Plants per square meter, averaged over the ground. Tall plants cover much: 0.3 is a few here and there, 1 to 2 a field full of them, 8 and more of goosefoot a closed leafy cover.", "sowing")
    height: float = P(1.0, 0.2, 2.5, "Height against the natural one, which is 0.97 m for cow_parsley, 0.63 charlock, 1.45 hedge_mustard, 0.75 dock, 0.62 goosefoot. Keep the heads 10 to 30 cm above the grass to let them show; lower they drown in it.", "sowing")
    patchiness: float = P(0.5, 0.0, 1.0, "0 spreads the kind evenly, 1 gathers it in patches with empty ground between. Real plants stand near 0.6. Two entries of one kind, one in wide and one in small patches, look more natural than any single one.", "sowing")
    patch_size: float = P(4.0, 0.3, 80.0, "Size of those patches in meters. 2 to 5 is a group of plants, 15 a whole stretch of field.", "sowing")
    range: list = P([0.0, 1000.0], doc="Nearest and farthest distance in meters from the camera between which the kind grows. Start it at 3 or 4 to keep the lens clear for plants placed with stand.", group="sowing")
    variants: int | None = P(None, 1, 40, "Different models made of this kind. Leave empty for the number of the grass.", "sowing")
    far_heads: float | None = P(None, 0.5, 30.0, "Heads that stand for one plant in the distance, where a head is a plain disc of the plant's color. Leave empty for a number that fits the species; raise it if the color thins out toward the horizon.", "sowing")


@dataclass
class StandingPlant(PlantShape):
    """One entry of ``stand``: a single plant, modeled down to the petal, at a place of the picture or of the ground."""
    species: str = P("cow_parsley", doc="What to place: " + ", ".join([*flora.SPECIES, *CEREALS]) + ", or a seed head (" + ", ".join(geo.SEED_HEADS) + ").", group="place")
    across: float | None = P(None, -0.5, 1.5, "Place in the picture from its left edge (0) to its right edge (1).", "place")
    top: float | None = P(None, -0.5, 1.5, "Place of the highest point of the plant from the top of the picture (0) to the bottom (1). Its size follows. For a cereal this is the foot of the ear, and the stem is as long as it needs to be.", "place")
    distance: float = P(3.0, 0.2, 500.0, "Meters from the camera along its line of sight. At the lens use 0.8 to 2, and see depth_of_field of the camera for how soft it gets.", "place")
    at: list | None = P(None, doc="[x, y] on the ground in meters, in place of across and top.", group="place")
    height: float = P(1.0, 0.1, 3.0, "Height against the natural one. Used with at, and for cereals.", "place")
    turn: float | None = P(None, -720.0, 720.0, "Degrees around its own stem. For a cereal the way its ear bends: 0 to the right of the picture, 90 away from the camera, 180 to the left. Leave empty for a chance one.", "place")
    tilt: float = P(0.0, -80.0, 80.0, "Degrees the whole plant leans to the right of the picture; negative to the left.", "place")
    seed: int | None = P(None, doc="Number of the plant. The same number is the same plant in any scene. Leave empty for a chance one, and try a few numbers when a plant has to fill a certain place.", group="place")
    hang: float | None = P(None, 0.0, 175.0, "Cereals: angle of the tip of the ear from upright in degrees. 20 stands, 90 lies level, 150 hangs.", "ear")
    neck: float | None = P(None, 0.0, 175.0, "Cereals: that angle at the foot of the ear. Less than hang gives an ear that curves.", "ear")
    crook: float | None = P(None, 0.02, 0.6, "Cereals: length in meters over which the stem turns over. 0.05 is a sharp hook, 0.2 a wide arc.", "ear")
    lean: float | None = P(None, 0.0, 80.0, "Cereals: lean of the stem below the hook in degrees, toward the side the ear bends to.", "ear")
    ear: float | None = P(None, 0.03, 0.16, "Cereals: length of the ear in meters, 0.07 to 0.10 for wheat.", "ear")
    awns: float = P(0.062, 0.0, 0.16, "Cereals: length of the bristles in meters. 0 for a beardless kind.", "ear")
    ripeness: float = P(1.0, 0.0, 1.0, "Cereals: 0 green, 0.5 turning, 1 straw.", "ear")
    stems: int = P(1, 1, 8, "Cereals: stems from one root.", "ear")
    dew: int = P(0, 0, 60, "Drops of water that hang on the stem and the husks of a cereal. 5 to 10 glint at the lens in low light; they only show within about a meter.", "ear")


@dataclass
class CropParams(ParamSet):
    """``crop``: a field of cereal, which stands far more evenly than any meadow."""
    ears: float = P(250.0, 20.0, 700.0, "Ears per square meter. 200 to 300 is a field of older, taller wheat that lets light between its stems, 450 a modern closed one, 80 a poor stand on dry ground.", "stand")
    height: float = P(0.95, 0.3, 1.7, "Height of the foot of the ears in meters. Modern wheat 0.75, old kinds 1.1 to 1.3.", "stand")
    uneven: float = P(0.14, 0.0, 0.5, "Spread of the heights. 0.05 is combed, 0.14 an ordinary field, 0.3 wild.", "stand")
    row_spacing: float = P(0.15, 0.0, 1.0, "Meters between drill rows, 0.12 to 0.17 for cereals. Seen from above or along them the rows show as lines; from eye height across them they do not. 0 for a broadcast field.", "stand")
    row_direction: float = P(0.0, 0.0, 360.0, "Compass bearing the rows run along. Near the direction of view they draw lines to the horizon.", "stand")
    droop: float = P(0.5, 0.0, 1.0, "Mix of standing and hanging ears. A field has all of them at once: 0 is mostly upright, as in June, 0.5 even, 1 mostly hanging, as at harvest.", "ear")
    awns: float = P(0.062, 0.0, 0.16, "Length of the bristles in meters, which catch the light and make a field shimmer. 0 for a beardless kind.", "ear")
    ripeness: float = P(1.0, 0.0, 1.0, "0 green, 0.5 turning, 1 straw.", "ear")


CROPS = {
    "wheat": {"description": "Ripe bearded wheat, about a meter tall, every ear hanging by another amount.", "environments": ["meadow"]},
    "green_wheat": {"description": "Wheat in early June: blue-green, upright, the awns still soft and pale.", "environments": ["meadow"],
                    "ripeness": 0.05, "droop": 0.05, "height": 0.85},
    "short_wheat": {"description": "A modern field at harvest: short, closed, even, and without awns.", "environments": ["meadow"],
                    "ears": 420.0, "height": 0.72, "uneven": 0.07, "awns": 0.0, "droop": 0.35},
}


def _entries(cls, asked, key: str, known, notes: list) -> list:
    """The entries of a list in a spec as parameters, with what is wrong said by key and number."""
    made = []
    for i, entry in enumerate([asked] if isinstance(asked, (dict, str)) else asked or []):
        entry = {"species": entry} if isinstance(entry, str) else dict(entry)
        if entry.get("species") not in known:
            raise ValueError(f"{key}.{i}: unknown species {entry.get('species')!r}. Known: {sorted(known)}")
        try:
            one = cls.from_dict(entry)
        except ValueError as exc:
            raise ValueError(f"{key}.{i}: {exc}") from None
        takes = field_plants.SHAPES.get(one.species, ())
        idle = [k for k in PlantShape.__dataclass_fields__ if k in entry and k not in takes]
        notes += [f"{key}.{i}: {n}" for n in one.notes] + [f"{key}.{i}: {k} does nothing for {one.species}" for k in idle]
        made.append(one)
    return made


def sown(asked, notes=None) -> list[SownPlant]:
    """The ``plants`` of a grass spec."""
    made = _entries(SownPlant, asked, "plants", flora.SPECIES, [] if notes is None else notes)
    for i, one in enumerate(made):
        if len(one.range) != 2 or not 0 <= float(one.range[0]) < float(one.range[1]):
            raise ValueError(f"plants.{i}: range is [nearest, farthest] in meters, not {one.range}")
    return made


def standing(asked, notes=None) -> list[StandingPlant]:
    """The ``stand`` of a grass spec."""
    made = _entries(StandingPlant, asked, "stand", [*flora.SPECIES, *CEREALS, *geo.SEED_HEADS], [] if notes is None else notes)
    for i, one in enumerate(made):
        if one.at is None and (one.across is None or one.top is None):
            raise ValueError(f"stand.{i}: give across and top, its place in the picture, or at, its place on the ground")
    return made


def crop_of(asked, notes=None) -> CropParams | None:
    """The ``crop`` of a grass spec: the name of a preset, or parameters with or without one."""
    if asked in (None, False):
        return None
    values = {} if asked is True else {"preset": asked} if isinstance(asked, str) else dict(asked)
    preset = values.pop("preset", "wheat")
    if preset not in CROPS:
        raise ValueError(f"Unknown crop {preset!r}. Known: {sorted(CROPS)}")
    from .. import environments
    crop = CropParams.from_dict({**environments.values(CROPS[preset]), **values})
    if notes is not None:
        notes += [f"crop: {n}" for n in crop.notes]
    return crop


def shape_of(one: PlantShape) -> dict:
    """The words for the builder of this plant."""
    return {key: getattr(one, key) for key in field_plants.SHAPES.get(one.species, ())}


def far_heads(one: SownPlant) -> float:
    """Heads in the distance for one plant of this kind: more for a fuller one, and for wider heads as well."""
    if one.far_heads:
        return one.far_heads
    shape = shape_of(one)
    return field_plants.FAR_HEADS.get(one.species, 2.2) * shape.get("fullness", 1.0) * shape.get("head_size", 1.0)


def natural(one) -> float:
    return flora.SPECIES[one.species][1] * one.height


# ----------------------------------------------------------------------------------------- sowing
def plant_layers(entries: list[SownPlant], params, seed: int, viewpoint, tone) -> list[dict]:
    """Layers of the ``plants``: full models near the camera, then plain heads on stems, and to the horizon fewer and wider heads
    that keep the color of the field. Without a ``viewpoint`` everything is modeled in full."""
    from . import grass
    layers = []
    for i, one in enumerate(entries):
        make, _, _, head = flora.SPECIES[one.species]
        begin, stop = map(float, one.range)
        share = grass._drift_share(one.patchiness)
        common = dict(clumped=False, drift=one.patchiness, drift_size=one.patch_size, rate=grass_wind.swing_rate(natural(one)), give=1.0, drift_key=900 + i, flowering=True)

        def model(rng):
            return make(rng, one.height, tone, **shape_of(one))

        models = lambda build, count, salt: [build(np.random.default_rng([seed, salt + i, k])) for k in range(count)]
        count = one.variants or params.variants
        label = f"{one.species} {i}"
        if viewpoint is None:
            layers.append(dict(common, name=f"plants {label}", models=models(model, count, 700), level=grass.NEAR_TO_MIDDLE, density=one.density, footprint=0.05,
                               scale=(0.82, 1.18), start=None, end=None))
            continue
        near, middle, far, limit = viewpoint.breaks
        begin, stop = min(begin, limit), min(stop, limit)
        # Full models until a head shrinks to about a pixel.
        switch = float(np.clip(viewpoint.on_ground(head * 900.0 * viewpoint.zoom), near, middle))
        if begin < min(switch, stop) and one.density > 0:
            layers.append(dict(common, name=f"plants {label}", models=models(model, count, 700), level=grass.NEAR_TO_MIDDLE, density=one.density, footprint=0.05,
                               scale=(0.82, 1.18), start=begin or None, end=min(switch, stop)))
        heads = far_heads(one) * one.density
        for name, level, radius, cover, start, end in (("far", grass.PAST_NEAR, 0.6, 1.6, max(switch, begin), min(far, stop)),
                                                        ("horizon", grass.HORIZON, 2.4, 1.6, max(far, begin), stop)):
            if heads <= 0 or end <= start:
                continue
            # A disc that is wider than half a patch cannot show patches; the kind is then spread thinner instead.
            patchy = one.patchiness if one.patch_size > 2.0 * radius else 0.0
            part = grass._drift_share(patchy)
            wanted = heads / part * math.pi * radius ** 2 / cover
            merge = 1.6 if name == "far" else float(np.clip(wanted / 36.0, 3.0, 60.0))
            wanted /= 1.0 if name == "far" else merge
            number = max(3, round(wanted))
            build = lambda rng: flora.far_flowers(rng, one.species, one.height, radius, number, merge, tone,
                                                  field_plants.far_color(rng, one.species, flora.SPECIES[one.species][2], one.seeding, number))
            layers.append(dict(common, name=f"{name} {label}", models=models(build, 6, 750 if name == "far" else 800), level=level, density=cover / (math.pi * radius ** 2) * part * min(1.0, wanted / 3.0),
                               footprint=radius * 0.7, scale=(0.9, 1.1), drift=patchy, start=start, end=end))
    return layers


def crop_layers(crop: CropParams, params, seed: int, viewpoint, tone, wind: bool = False) -> list[dict]:
    """Layers of a cereal: modeled plants near the camera, then patches of stems with plain ears that get wider with distance.

    In ``wind`` the patches are turned with it, so their rows are left out."""
    from . import grass
    shape = dict(ripeness=crop.ripeness, droop=crop.droop, awns=crop.awns, uneven=crop.uneven)
    rate = grass_wind.swing_rate(crop.height, 0.9)
    row = {"spacing": crop.row_spacing, "direction": crop.row_direction}
    common = dict(clumped=False, drift=0.0, drift_size=3.0, rate=rate, give=0.85, scale=(0.97, 1.03), even=True, flowering=False)
    models = lambda build, count, salt: [build(np.random.default_rng([seed, salt, k])) for k in range(count)]
    stems = 3
    plants = models(lambda r: cereals.wheat(r, crop.height / 0.95, tone, stems=stems, **shape), max(params.variants, 12), 820)
    if viewpoint is None:
        return [dict(common, name="crop", models=plants, level=grass.NEAR, density=crop.ears / stems, footprint=0.04, start=None, end=None, row=row)]
    near, middle, far, limit = viewpoint.breaks
    layers = [dict(common, name="crop", models=plants, level=grass.NEAR, density=crop.ears / stems, footprint=0.04, start=None, end=near, row=row)]
    for name, level, radius, cover, widen, start, end in (("middle crop", grass.MIDDLE, 0.30, 3.2, 1.6, near, middle), ("far crop", grass.FAR, 0.75, 3.0, 4.0, middle, far),
                                                          ("horizon crop", grass.HORIZON, 2.4, 2.6, 14.0, far, limit)):
        density = cover / (math.pi * radius ** 2)
        number = max(8, round(crop.ears / density / widen))
        rows = crop.row_spacing if not wind and level != grass.HORIZON else 0.0
        build = lambda r: cereals.far_crop(r, radius, number, crop.height, widen, row_spacing=rows, tone=tone, **shape)
        layers.append(dict(common, name=name, models=models(build, 6, 830 + level), level=level, density=density, footprint=radius * 0.75, start=start, end=end,
                           **({"row": {**row, "turn": 1.0}} if rows > 0 else {})))
    return layers


def tint(color: np.ndarray, entries: list[SownPlant], crop: CropParams | None, limit: float) -> np.ndarray:
    """Mean color of the field past the last blade, from that of its grass and what else grows out there."""
    if crop is not None:
        cover = 1.0 - math.exp(-crop.ears / 90.0)
        color = color * (1 - cover) + cereals.ripened(crop.ripeness) * 0.62 * cover
    for one in entries:
        if one.range[1] < 0.9 * limit:
            continue
        head = flora.SPECIES[one.species]
        cover = one.density * far_heads(one) * math.pi / 4.0 * head[3] ** 2
        color = color + field_plants.far_color(np.random.default_rng(0), one.species, head[2], one.seeding, 200).mean(axis=0) * min(2.0 * cover, 0.3)
    return color


# ---------------------------------------------------------------------------------- single plants
def seen_at(eye, corners, forward, across: float, top: float, distance: float) -> np.ndarray:
    """The point that appears at a place of the picture, ``distance`` meters away along the line of sight.

    ``corners`` are the corners of the picture as vectors from the ``eye``: top right, bottom right, bottom left, top left."""
    right_top, right_low, left_low, left_top = (np.asarray(c, float) for c in corners)
    ray = (left_top * (1 - across) + right_top * across) * (1 - top) + (left_low * (1 - across) + right_low * across) * top
    return np.asarray(eye, float) + ray / (ray @ np.asarray(forward, float)) * distance


def turned(tilt: float, turn: float, forward) -> np.ndarray:
    """Rotation (3, 3) that turns a plant around its stem and then tilts it about the line of sight. Degrees."""
    around = grass_wind._turn(np.array([[0.0, 0.0, math.radians(turn)]]))[0]
    return grass_wind._turn(np.asarray(forward, float)[None] * math.radians(tilt))[0] @ around


def settle(tip, turning: np.ndarray, target, ground_at) -> tuple[np.ndarray, float]:
    """Root and scale of a plant whose point ``tip`` (in its own frame, root at zero) has to come to ``target``.

    The scale follows from the height of the target over the ground at the root. It comes out at or below zero where
    the target lies under the ground."""
    tip, target = turning @ np.asarray(tip, float), np.asarray(target, float)
    xy, scale = target[:2], 1.0
    for _ in range(4):                          # the root moves as the plant grows, and the ground under it with that
        floor = float(ground_at(*xy))
        scale = (target[2] - floor) / max(tip[2], 1e-6)
        if scale <= 0:
            break
        xy = target[:2] - tip[:2] * scale
    return np.array([*xy, float(ground_at(*xy))]), scale


def _modeled(one: StandingPlant, rng, params, tone):
    """The model of a placed plant and the point of it that is meant by ``top``."""
    if one.species in geo.SEED_HEADS:
        model = geo.stalk_clump(rng, one.species, params.stalk_height, 1, 0.0, params.dryness, params.blade_width * 1.2e-3, tone)
    elif one.species in CEREALS:
        angle = lambda v: None if v is None else math.radians(v)
        model = cereals.wheat(rng, one.height, tone, fine=True, stems=one.stems, ripeness=one.ripeness, hang=angle(one.hang), neck=angle(one.neck), crook=one.crook,
                              lean=angle(one.lean), ear=one.ear, awns=one.awns, heading=0.0 if one.turn is not None else None)
        return model, model.places["ear_foot"][0][0]
    else:
        fine = {"fine": True} if one.species in field_plants.SHAPES else {}
        model = flora.SPECIES[one.species][0](rng, 1.0, tone, **fine, **shape_of(one))
    verts = np.concatenate(model.verts)
    return model, verts[verts[:, 2].argmax()]


def stand(entries: list[StandingPlant], params, seed: int, ground, materials, tone, name: str, link) -> tuple[list, list, list]:
    """Make the placed plants. Returns (objects, what each became, notes). They hold still in wind."""
    import bpy
    from mathutils import Matrix

    from . import grass
    scene = bpy.context.scene
    camera = scene.camera
    if camera is None and any(one.at is None for one in entries):
        raise ValueError("stand: across and top are places in the picture, so the scene needs a camera before the grass is built")
    eye, corners, forward, facing = np.zeros(3), None, np.array([0.0, 1.0, 0.0]), 0.0
    if camera is not None:
        bpy.context.view_layer.update()
        frame = np.array(camera.matrix_world.to_3x3())
        corners = [frame @ np.array(c) for c in camera.data.view_frame(scene=scene)]
        eye, forward = np.array(camera.matrix_world.translation), frame @ [0.0, 0.0, -1.0]
        facing = math.degrees(math.atan2(frame[1, 0], frame[0, 0]))         # the way to the right of the picture
    height = lambda x, y: grass.ground_height(ground, float(x), float(y))
    objects, made, notes = [], [], []
    for i, one in enumerate(entries):
        rng = np.random.default_rng([11, int(one.seed)] if one.seed is not None else [seed, 800, i])
        model, tip = _modeled(one, rng, params, tone)
        turning = turned(one.tilt, (360.0 * rng.random() if one.turn is None else one.turn) + facing, forward)
        scale = 1.0
        if one.at is not None:
            root = np.array([*map(float, one.at[:2]), height(*one.at[:2])])
            scale = 1.0 if one.species in CEREALS else one.height               # the finished plant is scaled: another height is not another plant
        else:
            target = seen_at(eye, corners, forward, one.across, one.top, one.distance)
            if one.species in CEREALS:
                # An ear keeps its size. Its stem is as long as it has to be, for nobody sees the foot.
                root = target - turning @ tip
            else:
                root, scale = settle(tip, turning, target, height)
                if scale <= 0.02:
                    notes.append(f"stand.{i}: at {one.distance} m the place across {one.across}, top {one.top} lies under the ground. Move it up or nearer. It was left out.")
                    continue
                if not 0.3 <= scale <= 1.8:
                    notes.append(f"stand.{i}: {one.species} became {scale:.1f} times its natural height to reach top {one.top} at {one.distance} m. Change distance, or take a taller or lower kind.")
        label = f"{name}_stand_{i:02d}_{one.species}"
        mesh = grass._to_mesh(label, model.arrays(), materials)
        for key, value in (("plant_tint", 0.5), ("plant_patch", 0.5)):        # what the scatter gives to every sown plant
            mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", np.full(len(mesh.vertices), value, np.float32))
        ob = bpy.data.objects.new(label, mesh)
        ob.matrix_world = Matrix.Translation(root.tolist()) @ Matrix((turning * scale).tolist()).to_4x4()
        link(ob)
        objects.append(ob)
        if one.dew and one.species in CEREALS:
            wet = _drops(f"{label}_dew", rng, model, one.dew)
            wet.matrix_world = ob.matrix_world
            link(wet)
            objects.append(wet)
        made.append({"species": one.species, "at": [round(float(v), 2) for v in root[:2]], "scale": round(float(scale), 2)})
    return objects, made, notes


def drop_places(rng, model, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Centers and radii of drops that hang under the stem of a cereal near its ear and at the tips of husks."""
    line = model.places["stem"][0]
    at, along = geo.along_path(line, 1.0 - 0.30 * rng.random(count * 3))
    husks = np.concatenate(model.places.get("husks") or [np.zeros((0, 3))])
    pick = rng.choice(len(husks), min(len(husks), count), replace=False) if len(husks) else np.zeros(0, int)
    at, along = np.concatenate([at, husks[pick]]), np.concatenate([along, np.tile([0.3, 0.2, 0.9], (len(pick), 1))])
    radius = 0.00055 + 0.00125 * rng.random(len(at)) ** 2.5
    down = np.array([0.0, 0.0, -1.0]) + 0.35 * rng.normal(0, 1, at.shape)
    off = geo.normalize(down - (down * along).sum(-1, keepdims=True) * along)
    return at + off * (0.0010 + radius * 0.55)[:, None], radius


def _drops(name: str, rng, model, count: int):
    """Dew on a placed cereal: small balls of water, drawn out a little where they hang."""
    import bpy

    from ..scene import use_nodes
    center, radius = drop_places(rng, model, count)
    rows, cols = 9, 14
    th, ph = np.linspace(0, np.pi, rows)[:, None], np.arange(cols + 1) * 2 * np.pi / cols
    ball = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th) * np.full(cols + 1, 1.12) - 0.05], axis=-1).reshape(-1, 3)
    verts = (center[:, None] + ball[None] * radius[:, None, None]).reshape(-1, 3)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], geo.grid_quads(len(center), rows, cols + 1).tolist())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    water = bpy.data.materials.get("geosky_dew")
    if water is None:
        water = bpy.data.materials.new("geosky_dew")
        use_nodes(water)
        tree = water.node_tree
        tree.nodes.clear()
        glass = tree.nodes.new("ShaderNodeBsdfGlass")
        glass.inputs["IOR"].default_value, glass.inputs["Roughness"].default_value = 1.333, 0.0
        tree.links.new(glass.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    mesh.materials.append(water)
    return bpy.data.objects.new(name, mesh)
