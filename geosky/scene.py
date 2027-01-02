"""Scene set-up shared by every element: units, sky and sun, ground, cameras.

Conventions used across geosky:

* Units are meters. +Z is up. +Y is north, +X is east.
* A sun position is given as ``elevation`` (degrees above the horizon) and ``azimuth``
  (compass degrees, clockwise from north; 90 is east, 180 is south).
* :func:`sun_vector` returns the unit vector that points from the ground toward the sun.
"""

from __future__ import annotations

import math

import bpy
from mathutils import Matrix, Vector

SUN_KEY = "geosky_sun"


def sun_vector(elevation: float, azimuth: float) -> Vector:
    """Unit vector from the scene toward the sun."""
    el = math.radians(elevation)
    az = math.radians(azimuth)
    return Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))


def reset() -> bpy.types.Scene:
    """Start from an empty file with metric units."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    return scene


def collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    """Get or create a collection linked under ``parent`` (the scene root by default)."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(coll)
    return coll


# Cameras see this far, in meters. Terrain reaches 40 to 70 km.
FAR = 200000.0


def use_nodes(block) -> None:
    """Switch a material or world to nodes. Blender 5 always uses them and warns about the switch."""
    if bpy.app.version < (5, 0, 0):
        block.use_nodes = True


def set_sky(
    sun_elevation: float | None = None,
    sun_azimuth: float = 135.0,
    strength: float = 1.0,
    sun_strength: float = 1.0,
    air: float = 1.0,
    aerosol: float = 1.0,
    ozone: float = 1.0,
    altitude: float = 0.0,
    sun_size: float = 0.545,
    match_sun: bool = False,
    overcast=None,
    dusk=None,
) -> dict:
    """Physical sky with a sun lamp that matches it.

    The sky texture lights the scene from all directions; the sun itself is a lamp, which
    samples cleanly on leaves and inside clouds. ``strength`` scales the sky and
    ``sun_strength`` the lamp, so 1.0 and 1.0 is a clear day.
    With ``match_sun`` the brightness and color of the lamp come from the sky model itself, so
    sunlight and skylight stand in its own proportion at any elevation and in any air. This is
    measured on a small card, a second or two for each new sky. ``strength`` then scales the lamp too.
    ``overcast`` and ``dusk`` put another sky in the place of the clear one, each true, the name of a preset or a dict (see
    :mod:`geosky.sky.states`). Under cloud the lamp gives only what comes through, and at dusk, when the sun is down, nothing.
    The sun stands 38 degrees high unless told otherwise, and 3 degrees under the horizon at dusk.
    Returns a dict with the sun vector and settings; it is also stored on the scene.
    """
    from .sky import states

    if dusk not in (None, False):
        sun_elevation = -3.0 if sun_elevation is None or sun_elevation > 0.0 else sun_elevation
    elif sun_elevation is None:
        sun_elevation = 38.0
    state = states.state_of(sun_vector(sun_elevation, sun_azimuth), overcast, dusk)       # a wrong name stops here
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    use_nodes(world)
    nt = world.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(max(sun_elevation, -5.0))
    # The sky node turns clockwise from +Y seen from above, as a compass does.
    sky.sun_rotation = math.radians(sun_azimuth)
    sky.altitude = altitude
    sky.air_density = air
    sky.aerosol_density = aerosol
    sky.ozone_density = ozone
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = SKY_GAIN * strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    # Below the horizon the sky texture is black, which shows as a dark line wherever a raised
    # camera sees past the edge of the land. Look up the horizon color there instead.
    coord = nt.nodes.new("ShaderNodeTexCoord")
    split = nt.nodes.new("ShaderNodeSeparateXYZ")
    lift = nt.nodes.new("ShaderNodeMath")
    lift.operation = "MAXIMUM"
    lift.inputs[1].default_value = 0.004
    join = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(coord.outputs["Generated"], split.inputs[0])
    nt.links.new(split.outputs["X"], join.inputs["X"])
    nt.links.new(split.outputs["Y"], join.inputs["Y"])
    nt.links.new(split.outputs["Z"], lift.inputs[0])
    nt.links.new(lift.outputs[0], join.inputs["Z"])
    nt.links.new(join.outputs[0], sky.inputs["Vector"])
    nt.links.new(sky.outputs[0], bg.inputs["Color"])
    nt.links.new(bg.outputs[0], out.inputs["Surface"])

    vec = sun_vector(sun_elevation, sun_azimuth)
    lamp_obj = bpy.data.objects.get(SUN_KEY)
    if lamp_obj is None:
        lamp = bpy.data.lights.new(SUN_KEY, "SUN")
        lamp_obj = bpy.data.objects.new(SUN_KEY, lamp)
        scene.collection.objects.link(lamp_obj)
    lamp = lamp_obj.data
    lamp.angle = math.radians(sun_size)
    if match_sun:
        from .sky import daylight

        rgb, sky_card = daylight.sunlight(world, vec)
        peak = max(rgb)
        lamp.energy = peak * sun_strength
        lamp.color = tuple(c / peak for c in rgb) if peak else (1.0, 1.0, 1.0)
    else:
        lamp.energy = SUN_GAIN * sun_strength * _sun_transmittance(sun_elevation, air, aerosol)
        lamp.color = _sun_color(sun_elevation, air, aerosol)
    # A sun lamp shines along its local -Z, so point local +Z at the sun.
    lamp_obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
    lamp_obj.location = vec * 100.0

    info = {
        "sun_elevation": sun_elevation,
        "sun_azimuth": sun_azimuth,
        "sun_vector": tuple(vec),
        "strength": strength,
        "sun_strength": sun_strength,
    }
    if states.KEY in world:
        del world[states.KEY]
    if state is not None:
        states.paint(world, state)
        left = state["sun_left"] if state["kind"] == "overcast" else 0.0
        lamp.energy *= left
        lamp.angle = math.radians(state.get("sun_width", sun_size))
        info["state"] = state["kind"]
        if match_sun:
            rgb, sky_card = tuple(c * left for c in rgb), daylight.skylight(world)
    if match_sun:
        info.update(sun_rgb=rgb, sky_card=sky_card)
    scene["geosky_sky"] = info
    return info


# Gains chosen so that a clear-day scene exposes correctly at exposure 0 with AgX.
SKY_GAIN = 0.045
SUN_GAIN = 4.6


def _air_mass(elevation: float) -> float:
    el = max(elevation, 0.5)
    return 1.0 / (math.sin(math.radians(el)) + 0.50572 * (el + 6.07995) ** -1.6364)


def _sun_transmittance(elevation: float, air: float, aerosol: float) -> float:
    m = _air_mass(elevation)
    return math.exp(-0.10 * air * m - 0.07 * aerosol * m) / math.exp(-0.17)


def _sun_color(elevation: float, air: float, aerosol: float) -> tuple[float, float, float]:
    """Sunlight color after Rayleigh and aerosol extinction, normalized to the overhead sun."""
    m = _air_mass(elevation)
    # Per-channel optical depths at sea level (approximate, R G B).
    tau = [(0.060 * air + 0.050 * aerosol), (0.105 * air + 0.058 * aerosol), (0.240 * air + 0.068 * aerosol)]
    col = [math.exp(-t * m) for t in tau]
    ref = [math.exp(-t * 1.0) for t in tau]
    col = [c / r for c, r in zip(col, ref)]
    peak = max(col)
    warm = (1.0, 0.96, 0.90)
    return tuple(w * c / peak for w, c in zip(warm, col))


def sky_info() -> dict:
    """The settings stored by the last :func:`set_sky` call (a default if none)."""
    info = bpy.context.scene.get("geosky_sky")
    if info is None:
        return {"sun_elevation": 38.0, "sun_azimuth": 135.0, "sun_vector": tuple(sun_vector(38.0, 135.0))}
    return {k: (tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v) for k, v in info.items()}


def add_ground(size: float = 60000.0, color=(0.16, 0.19, 0.10), roughness: float = 0.95, name: str = "ground"):
    """A large flat plane with a plain matte material. Terrain and grass replace it."""
    mesh = bpy.data.meshes.new(name)
    h = size / 2
    mesh.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mat = bpy.data.materials.new(name)
    use_nodes(mat)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    mesh.materials.append(mat)
    return obj


def bounds(objects) -> tuple[Vector, Vector]:
    """World-space bounding box (min, max) of objects, with modifiers and instances applied."""
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    names = {o.name for o in objects}
    lo = Vector((math.inf,) * 3)
    hi = Vector((-math.inf,) * 3)
    found = False
    for inst in deps.object_instances:
        root = inst.parent.original if inst.is_instance and inst.parent else inst.object.original
        if root.name not in names:
            continue
        ob = inst.object
        if ob.type not in {"MESH", "CURVE", "VOLUME", "POINTCLOUD", "CURVES"}:
            continue
        mw = inst.matrix_world
        for corner in ob.bound_box:
            p = mw @ Vector(corner)
            for i in range(3):
                lo[i] = min(lo[i], p[i])
                hi[i] = max(hi[i], p[i])
            found = True
    if not found:
        for ob in objects:
            for corner in ob.bound_box:
                p = ob.matrix_world @ Vector(corner)
                for i in range(3):
                    lo[i] = min(lo[i], p[i])
                    hi[i] = max(hi[i], p[i])
    return lo, hi


def _camera(name: str) -> bpy.types.Object:
    """The camera of this name, made if there is none. Another thing in the scene may bear the name already, as the front of a jacket does; it is left alone."""
    obj = bpy.data.objects.get(name)
    if obj is not None and obj.type != "CAMERA":
        return _camera(f"{name} camera")
    if obj is None:
        cam = bpy.data.cameras.new(name)
        obj = bpy.data.objects.new(name, cam)
        bpy.context.scene.collection.objects.link(obj)
    return obj


def frame(
    target,
    azimuth: float = 20.0,
    elevation: float | None = None,
    lens: float = 50.0,
    margin: float = 1.12,
    eye_height: float = 1.6,
    name: str = "camera",
    make_active: bool = True,
    ground_at=None,
) -> bpy.types.Object:
    """Place a camera so that ``target`` fills the frame.

    ``target`` is a list of objects or a ``(min, max)`` bounding box. ``azimuth`` is the compass
    bearing of the camera as seen from the target. With ``elevation=None`` the camera stands at
    ``eye_height`` and looks level, using lens shift to take in the full height, so verticals
    stay vertical (how a tree is photographed with a shift lens). With an elevation in degrees
    the camera orbits on a sphere and looks at the center, which suits top and aerial views.
    ``ground_at(x, y)`` gives the ground height, so the eye-level camera stands on the land.
    """
    scene = bpy.context.scene
    lo, hi = target if isinstance(target, tuple) else bounds(target)
    lo, hi = Vector(lo), Vector(hi)
    center = (lo + hi) / 2
    cam_obj = _camera(name)
    cam = cam_obj.data
    cam.lens = lens
    cam.sensor_fit = "AUTO"
    cam.clip_start = 0.05
    cam.clip_end = FAR
    rx, ry = scene.render.resolution_x, scene.render.resolution_y
    aspect = rx / ry
    sensor = cam.sensor_width
    # AUTO fit maps the sensor width onto the longer image side.
    tan_long = sensor / (2.0 * lens)
    tan_h = tan_long if aspect >= 1 else tan_long * aspect
    tan_v = tan_long / aspect if aspect >= 1 else tan_long
    az = math.radians(azimuth)
    horiz = Vector((math.sin(az), math.cos(az), 0.0))
    corners = [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]

    if elevation is None:
        side = Vector((horiz.y, -horiz.x, 0.0))
        half_w = max(abs((c - center).dot(side)) for c in corners)
        depth = max((c - center).dot(horiz) for c in corners)
        height = hi.z - lo.z
        dist = max(half_w / tan_h, (height / 2) / tan_v) * margin + depth
        eye = min(eye_height, lo.z + max(height, 0.2) * 0.5) if height < eye_height * 1.2 else eye_height
        loc = Vector((center.x, center.y, lo.z + eye)) + horiz * dist
        if ground_at is not None:
            loc.z = float(ground_at(loc.x, loc.y)) + eye_height
        cam_obj.location = loc
        cam_obj.rotation_euler = (-horiz).to_track_quat("-Z", "Y").to_euler()
        dz = center.z - loc.z
        shift = dz / (dist - depth * 0.0) / (2.0 * tan_long)
        cam.shift_x = 0.0
        cam.shift_y = shift
    else:
        el = math.radians(elevation)
        direction = horiz * math.cos(el) + Vector((0, 0, math.sin(el)))
        view = -direction
        up = Vector((0, 0, 1)) if abs(view.z) < 0.999 else Vector((0, 1, 0))
        right = view.cross(up).normalized()
        cam_up = right.cross(view).normalized()
        dist = 0.0
        for c in corners:
            rel = c - center
            need = max(abs(rel.dot(right)) / tan_h, abs(rel.dot(cam_up)) / tan_v) * margin + rel.dot(direction)
            dist = max(dist, need)
        cam_obj.location = center + direction * dist
        if ground_at is not None:
            floor = float(ground_at(cam_obj.location.x, cam_obj.location.y)) + 0.5
            cam_obj.location.z = max(cam_obj.location.z, floor)
        rot = Matrix((right, cam_up, direction)).transposed()
        cam_obj.rotation_euler = rot.to_euler()
        cam.shift_x = 0.0
        cam.shift_y = 0.0
    if make_active:
        scene.camera = cam_obj
    return cam_obj


def look_at(location, target, lens: float = 35.0, name: str = "camera", make_active: bool = True):
    """A camera at ``location`` aimed at ``target``."""
    cam_obj = _camera(name)
    cam_obj.data.lens = lens
    cam_obj.data.shift_x = cam_obj.data.shift_y = 0.0
    cam_obj.data.clip_start = 0.05
    cam_obj.data.clip_end = FAR
    cam_obj.location = Vector(location)
    cam_obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    if make_active:
        bpy.context.scene.camera = cam_obj
    return cam_obj


def roll(camera, degrees: float) -> None:
    """Turn a camera about its line of sight: positive clockwise, as the one who holds it would say, so the right end of the horizon rises
    in the picture."""
    camera.rotation_euler = (camera.rotation_euler.to_matrix() @ Matrix.Rotation(-math.radians(degrees), 3, "Z")).to_euler()


def add_scale_rod(location=(0.0, 0.0, 0.0), height: float = 2.0, name: str = "scale_rod"):
    """A surveyor's ranging rod, ``height`` meters tall, to read size against: a thin pole banded
    red and white every half meter. It tells the scale of a scene without putting anyone in it."""
    band, radius, sides = 0.5, 0.016, 10
    count = max(1, int(round(height / band)))
    verts, faces, colors = [], [], []
    for k in range(count):
        z0, z1 = k * band, min((k + 1) * band, height)
        first = len(verts)
        for z in (z0, z1):
            for i in range(sides):
                a = 2 * math.pi * i / sides
                verts.append((location[0] + radius * math.cos(a), location[1] + radius * math.sin(a), location[2] + z))
        for i in range(sides):
            j = (i + 1) % sides
            faces.append((first + i, first + j, first + sides + j, first + sides + i))
            colors.append(k % 2)
    faces.append(tuple(range(len(verts) - sides, len(verts))))
    colors.append((count - 1) % 2)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    for index, rgb in enumerate(((0.62, 0.05, 0.04), (0.85, 0.85, 0.82))):
        mat = bpy.data.materials.new(f"{name}_{index}")
        use_nodes(mat)
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.6
        mesh.materials.append(mat)
    for poly, color in zip(mesh.polygons, colors):
        poly.material_index = color
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj
