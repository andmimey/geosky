"""Light readings: how much light a small card receives from the sky and the sun.

The card is a white matte square in a scene of its own, under a copy of the sky, and Cycles renders it. Nothing in the
picture changes: only the copy ever shows the disc of the sun. All readings are linear RGB. A white matte card sends back
the light it receives divided by pi, so a reading times pi is the irradiance.

``scene.set_sky(match_sun=True)`` takes its sun lamp from :func:`sunlight`. :func:`meter` reads a gray card, for setting
an exposure, and :func:`field_reflectance` reads how much light a field of grass sends back.
"""

from __future__ import annotations

import math
import os
import tempfile
from contextlib import contextmanager

import numpy as np

#: Readings of :func:`sunlight`, one for each sky that was asked for in this session.
_KNOWN: dict = {}
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
GRAY = 0.18


@contextmanager
def card(world, normal, lamp=None, field=None):
    """A white card that faces ``normal`` under a copy of ``world``, lit by ``lamp`` too if there is one.

    Gives the copy and a function ``read(sky_only=False)`` that returns the mean color of the card. ``field`` puts a piece
    of ground in its place, seen from straight above: the grass object, the ground object and the spot ``(x, y)``.
    """
    import bpy
    from mathutils import Vector

    from ..scene import use_nodes

    window = bpy.context.window
    previous = bpy.context.scene
    test = bpy.data.scenes.new("light reading")
    made = [test]
    try:
        test.world = world.copy()
        made.append(test.world)
        test.render.engine = "CYCLES"
        test.cycles.samples = 2048
        test.cycles.use_adaptive_sampling = test.cycles.use_denoising = False
        test.cycles.max_bounces = 1
        test.render.resolution_x = test.render.resolution_y = 16
        test.render.resolution_percentage = 100
        test.render.image_settings.file_format = "OPEN_EXR"
        test.render.image_settings.color_depth = "32"
        test.view_settings.view_transform = "Raw"

        mesh = bpy.data.meshes.new("card")
        mesh.from_pydata([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)], [], [(0, 1, 2, 3)])
        white = bpy.data.materials.new("white")
        use_nodes(white)
        tree = white.node_tree
        tree.nodes.clear()
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        tree.links.new(diffuse.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        mesh.materials.append(white)
        plate = bpy.data.objects.new("card", mesh)
        camera = bpy.data.objects.new("meter", bpy.data.cameras.new("meter"))
        made.extend([mesh, white, plate, camera, camera.data])
        camera.data.type, camera.data.ortho_scale = "ORTHO", 1.0
        camera.location = 5.0 * Vector(normal)
        camera.rotation_euler = plate.rotation_euler = Vector(normal).to_track_quat("Z", "Y").to_euler()
        test.collection.objects.link(plate)
        test.collection.objects.link(camera)
        test.camera = camera
        if lamp is not None:
            test.collection.objects.link(lamp)
        if field is not None:
            # Just the grass and its ground, without the trees and the shadows of clouds.
            grass, ground, xy = field
            plate.hide_render = True
            for obj in (grass, ground):
                test.collection.objects.link(obj)
            camera.location = (*xy, 5.0)
            camera.data.ortho_scale = 4.0
            test.render.resolution_x = test.render.resolution_y = 48
            test.cycles.device = previous.cycles.device
            test.cycles.samples = 32
            test.cycles.max_bounces = 8
            test.frame_set(previous.frame_current)

        def read(sky_only=False):
            if sky_only:                             # the lamp leaves this scene only, not the picture
                test.collection.objects.unlink(lamp)
            try:
                bpy.ops.render.render(scene=test.name, write_still=True)
            finally:
                if sky_only:
                    test.collection.objects.link(lamp)
            image = bpy.data.images.load(test.render.filepath, check_existing=False)
            try:
                pixels = np.empty(4 * image.size[0] * image.size[1], np.float32)
                image.pixels.foreach_get(pixels)
                return pixels.reshape(-1, 4)[:, :3].mean(axis=0, dtype=float)
            finally:
                bpy.data.images.remove(image)

        with tempfile.TemporaryDirectory() as folder:
            test.render.filepath = os.path.join(folder, "card.exr")
            yield test.world, read
    finally:
        if window and window.scene == test:
            window.scene = previous
        bpy.data.batch_remove(made)


def sunlight(world, sun) -> tuple[tuple, tuple]:
    """The direct light of the sun, on a surface that faces it, and what a level white card gets from the sky alone.

    ``world`` is the sky that ``scene.set_sky`` has made and ``sun`` the vector toward the sun. The sun is what the sky
    model adds when it shows its disc: the card is read with the disc and without it. A level card sees the sun at a slant,
    so the difference is divided by the sine of its elevation. Near the horizon, where that is too small to divide by,
    the card faces the sun instead, and the model decides how much of the disc is still up.
    """
    nodes = world.node_tree.nodes
    sky = next(n for n in nodes if n.type == "TEX_SKY")
    strength = next(n for n in nodes if n.type == "BACKGROUND").inputs["Strength"].default_value
    key = (sky.sky_type, sky.sun_elevation, sky.sun_rotation, sky.sun_size, sky.altitude,
           sky.air_density, sky.aerosol_density, sky.ozone_density, strength)
    if key in _KNOWN:
        return _KNOWN[key]
    low = sun.z < 0.1
    with card(world, sun if low else (0, 0, 1)) as (copy, read):
        copy.cycles.sampling_method = "MANUAL"
        copy.cycles.sample_map_resolution = 4096
        source = next(n for n in copy.node_tree.nodes if n.type == "TEX_SKY")
        # The sky of a scene repeats its horizon below the horizon, which would repeat a setting sun there.
        if low:
            for link in list(source.inputs["Vector"].links):
                copy.node_tree.links.remove(link)
        sky_only = read()
        source.sun_disc, source.sun_intensity = True, 1.0
        direct = np.maximum(read() - sky_only, 0.0) * math.pi / (1.0 if low else sun.z)
    if sky.sun_elevation <= -0.5 * sky.sun_size:
        direct[:] = 0.0
    if not np.isfinite(direct).all() or (sun.z > 0.1 and strength > 0 and direct.max() == 0.0):
        raise ValueError("The reading of the sun failed")
    _KNOWN[key] = tuple(map(float, direct)), tuple(map(float, sky_only))
    return _KNOWN[key]


def skylight(world) -> tuple:
    """What a level white card gets from the sky of ``world``, whatever kind of sky it is."""
    with card(world, (0, 0, 1)) as (_, read):
        return tuple(map(float, read()))


def meter(scene, lamp, normal) -> tuple:
    """What an 18 percent gray card that faces ``normal`` sends back in open sunlight, clear of trees and of clouds."""
    with card(scene.world, normal, lamp) as (_, read):
        return tuple(map(float, GRAY * read()))


def field_reflectance(scene, lamp, grass, ground, xy, readings: dict | None = None) -> tuple:
    """Share of sun and sky light that a field sends back, from a look straight down on 4 meters of it at ``xy``.

    The scene needs a sky made with ``match_sun``. It is assumed that the field looks equally bright from every side.
    ``readings`` is filled with the field in the sun and in the light of the sky alone, and the difference in stops.
    """
    info = scene["geosky_sky"]
    diffuse = np.asarray(info["sky_card"])
    direct = np.asarray(info["sun_rgb"]) * info["sun_vector"][2] / math.pi
    with card(scene.world, (0, 0, 1), lamp, (grass, ground, xy)) as (_, read):
        sunlit = read()
        share = sunlit / (diffuse + direct)
        if readings is not None:
            shaded = read(sky_only=True)
            readings.update(sun_over_sky=round(float(direct @ LUMINANCE / (diffuse @ LUMINANCE)), 3),
                            grass_meter_ev=round(math.log2((sunlit @ LUMINANCE) / max(shaded @ LUMINANCE, 1e-8)), 3),
                            grass_sun_rgb=sunlit.tolist(), grass_sky_rgb=shaded.tolist())
    if not np.isfinite(share).all() or np.any(share <= 0.0) or np.any(share > 1.0):
        raise ValueError(f"The reading of the field failed: {share}")
    return tuple(map(float, share))
