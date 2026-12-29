"""Clouds as a wide landscape feels them: their shadows on the land, and thin ice cloud high in the sky.

Neither is a volume. The shadows come from a sheet high above the land that only the light can see,
and the high cloud is painted into the sky, so both are free of noise and cost almost nothing.
For clouds that are looked at, use geosky.sky.
"""

from __future__ import annotations

import math
from statistics import NormalDist

from .terrain_nodes import Graph

DEEPEST = 0.62      # share of the sunlight a thick cloud takes away; the rest is light that leaks around it


def cloud_shadows(share: float, height: float, shift: float = 0.0, wind_direction: float = 90.0,
                  size: float = 2600.0, seed: int = 0, reach: float = 45000.0):
    """A sheet ``height`` meters up that dims the sun in soft patches. Returns the object.

    ``share`` is how much of the land lies in shadow, on average over many clouds. ``shift`` moves the
    patches that many meters along ``wind_direction``, the bearing the wind blows toward; steps of 20
    to 40 m from frame to frame read as a slow drift. ``size`` is the distance between clouds in
    meters. The camera, and light on its way between slopes, pass through the sheet.
    """
    import bpy

    r = reach
    mesh = bpy.data.meshes.new("cloud_shadows")
    mesh.from_pydata([(-r, -r, height), (r, -r, height), (r, r, height), (-r, r, height)], [], [(0, 1, 2, 3)])
    sheet = bpy.data.objects.new("cloud_shadows", mesh)
    for kind in ("camera", "diffuse", "glossy", "transmission", "volume_scatter"):
        setattr(sheet, f"visible_{kind}", False)
    g = Graph(bpy.data.materials.new("cloud_shadows"))
    toward = math.radians(wind_direction)
    moved = (17.3 * size * (seed % 97) - shift * math.sin(toward), 9.1 * size * (seed % 89) - shift * math.cos(toward), 0.0)
    where = g.vector("ADD", g.geometry("Position"), moved)
    lumps = g.noise(where, 1.0 / size, 5.0, 0.52)
    # The noise is close to a normal distribution (mean and spread measured), so a share gives a threshold.
    edge = 0.433 - 0.0736 * NormalDist().inv_cdf(min(max(share, 0.01), 0.99))
    thick = g.step(lumps, edge, edge + 0.11)
    clear = g.node("ShaderNodeBsdfTransparent")
    g.plug(clear.inputs["Color"], g.scale_color((1.0, 1.0, 1.0), g.sub(1.0, g.mul(thick, DEEPEST))))
    g.output(clear.outputs[0])
    mesh.materials.append(g.material)
    return sheet


def high_clouds(amount: float = 0.4, shift: float = 0.0, wind_direction: float = 90.0, seed: int = 0) -> bool:
    """Thin streaks of ice cloud in the current sky. Call it after ``set_sky``; False if there is no such sky.

    ``amount`` runs from 0.2 for a few wisps to 1 for a milky veil. ``shift`` slides them along the
    wind, in units of their height: 0.01 per frame is a slow drift.
    """
    import bpy

    world = bpy.context.scene.world
    nodes = world.node_tree.nodes if world and world.node_tree else ()
    sky = next((n for n in nodes if n.type == "TEX_SKY"), None)
    background = next((n for n in nodes if n.type == "BACKGROUND"), None)
    if sky is None or background is None or amount <= 0.0:
        return False
    g = Graph(world, keep=True)
    x, y, z = g.split(g.coords("Generated"))
    # Where the line of sight meets a layer overhead. The offset stands for the curve of the earth.
    along = g.math("DIVIDE", 1.0, g.add(g.math("MAXIMUM", z, 0.0), 0.12))
    a = math.radians(wind_direction)
    east, north = g.mul(x, along), g.mul(y, along)
    down = g.add(g.mul(east, math.sin(a)), g.mul(north, math.cos(a)), shift + 3.7 * seed)
    across = g.sub(g.mul(east, math.cos(a)), g.mul(north, math.sin(a)))
    fibers = g.noise(g.combine(g.mul(down, 0.55), g.mul(across, 2.1), 0.0), 1.3, 9.0, 0.62, distortion=0.7)
    fields = g.noise(g.combine(down, across, 5.0), 0.55, 3.0, 0.5)
    mask = g.step(g.add(g.mul(fibers, 0.55), g.mul(fields, 0.75)), 0.72 - 0.26 * amount, 0.96 - 0.26 * amount)
    mask = g.mul(mask, g.step(z, 0.02, 0.16), 0.75)
    color = sky.outputs[0]
    light = g.vector("DOT_PRODUCT", color, (0.30, 0.50, 0.20), output=1)
    cloud = g.vector("SCALE", (1.0, 0.99, 0.97), scale=g.mul(light, 1.9))
    g.plug(background.inputs["Color"], g.mix(mask, color, cloud))
    return True
