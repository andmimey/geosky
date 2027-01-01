"""Check the haze in front of a cloud: blender --background --python tools/cloud_haze_check.py

A dense block of cloud stands in a world that is white on every side, and the haze is made white (1.0) too. At a distance where
the haze lets a share t of the light through, the camera has to get t of what the block shows without haze, and 1 - t of the haze.
The script prints what it measures at three distances and ends with an error if one is off by more than 3 percent.
"""
import math
import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from geosky.sky import clouds  # noqa: E402

VISIBILITY = 120000.0
DISTANCES = (5600.0, 14000.0, 42000.0)


def brightness(scene, cube, camera, visibility: float, far: float, path: str) -> float:
    material = clouds.cloud_material("check", 0.1, visibility, forward=0.0)
    water = next(n for n in material.node_tree.nodes if n.type == "ATTRIBUTE")
    for link in list(water.outputs["Fac"].links):               # the block has no grid: give it a density of 1 everywhere
        socket = link.to_socket
        material.node_tree.links.remove(link)
        socket.default_value = 1.0
    for node in material.node_tree.nodes:
        # Blender 5.3.0 and 5.3.1 list this node's inputs in a different order, so a link made by position can miss.
        if node.type == "VECT_TRANSFORM" and not node.inputs["Vector"].is_linked:
            sys.exit("cloud_haze_check: nothing is wired into the vector input of the Vector Transform node")
    cube.data.materials.clear()
    cube.data.materials.append(material)
    camera.location = (0.0, -far - 500.0, 0.0)
    camera.data.angle = 2.0 * math.atan(200.0 / far)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path, check_existing=False)
    found = float(np.array(image.pixels).reshape(-1, 4)[:, :3].mean())
    bpy.data.images.remove(image)
    return found


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples, scene.cycles.use_denoising = 64, False
    scene.cycles.volume_bounces = scene.cycles.max_bounces = 64
    scene.render.resolution_x = scene.render.resolution_y = 24
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.view_settings.view_transform = "Raw"
    world = bpy.data.worlds.new("white")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    scene.world = world
    bpy.ops.mesh.primitive_cube_add(size=1000.0)
    cube = bpy.context.object
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.clip_end = 1e6
    camera.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    for glow in ("_horizon_glow", "_sky_glow"):                  # white haze
        setattr(clouds, glow, lambda material, socket: setattr(socket, "default_value", (1.0, 1.0, 1.0, 1.0)))

    worst = 0.0
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "check.exr")
        for far in DISTANCES:
            clear = brightness(scene, cube, camera, 0.0, far, path)
            hazed = brightness(scene, cube, camera, VISIBILITY, far, path)
            through = math.exp(-3.912 * far / VISIBILITY)            # as in cloud_material
            right = through * clear + (1.0 - through)
            worst = max(worst, abs(hazed / right - 1.0))
            print(f"cloud_haze_check: at {far / 1000.0:.1f} km without haze {clear:.3f}, with haze {hazed:.3f}, right is {right:.3f}", flush=True)
    if worst > 0.03:
        sys.exit(f"cloud_haze_check: off by {100.0 * worst:.0f} percent")
    print("cloud_haze_check: the haze hides what it should and adds what it should", flush=True)


main()
