"""Render rock presets one by one, or a group of three boulders on open ground with a rod for scale.

    blender --background --factory-startup --python examples/rocks_demo.py -- --out /tmp/rocks --scene group
    blender --background --factory-startup --python examples/rocks_demo.py -- --out /tmp/rocks --scene presets
    blender --background --factory-startup --python examples/rocks_demo.py -- --out /tmp/rocks --scene ages
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import bpy  # noqa: E402

from geosky import render, scene  # noqa: E402
from geosky.ground import rocks, terrain  # noqa: E402

# Picture size, samples, rock mesh detail.
AGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
QUALITY = {"draft": ((640, 480), 24, 80), "preview": ((960, 720), 48, 120), "final": ((1280, 960), 96, 200)}


def _stage(seed: int) -> dict:
    """Stony upland turf with an even spot at the origin."""
    scene.reset()
    scene.set_sky(sun_elevation=32, sun_azimuth=235)
    return terrain.build({"preset": "hills", "resolution": 385, "relief": 90, "stage_radius": 5, "stage_blend": 25,
                          "stage_slope": 2, "bare_soil": 0.5, "fine_cell": 0.05, "micro_relief": 0.05}, seed)


def render_group(seed: int, quality: str, out_dir: str, threads: int) -> list[str]:
    """Three rocks of different sizes among smaller stones, with a 2 m rod."""
    resolution, samples, detail = QUALITY[quality]
    ground = _stage(seed)["sampler"]
    placed = [
        {"preset": "boulder", "size": 1.5, "x": 0.0, "y": 0.0, "debris": 50},
        {"preset": "granite", "size": 1.2, "x": 1.65, "y": 0.8, "turn": 40},
        {"preset": "boulder", "size": 0.65, "x": 1.05, "y": -0.9, "turn": 100, "sink": 0.34, "debris": 15},
    ]
    for number, spec in enumerate(placed):
        made = rocks.build({**spec, "detail": detail, "sampler": ground}, seed + 2 + number)
        print("rock", json.dumps(made["report"]))
    stones = rocks.build({"preset": "boulder", "count": 400, "size": 0.3, "size_min": 0.025, "radius": 9.0,
                          "clearing": 1.2, "clustering": 0.6, "sink": 0.35, "detail": 60, "sampler": ground}, seed)
    print("stones", json.dumps(stones["report"]))
    x, y = -1.45, 0.35
    scene.add_scale_rod((x, y, float(ground.height_at(x, y))))
    eye = (0.3, -7.2, float(ground.height_at(0.3, -7.2)) + 1.6)
    scene.look_at(eye, (0.2, 0.0, 0.72), lens=50).data.clip_end = 200000.0
    render.configure(resolution=resolution, samples=samples, threads=threads)
    bpy.context.scene.view_settings.exposure = 0.9
    return [render.still(os.path.join(out_dir, "rocks_group.png"))]


def render_presets(seed: int, quality: str, out_dir: str, threads: int) -> list[str]:
    """Each preset alone, from the same relative distance."""
    resolution, samples, detail = QUALITY[quality]
    ground = _stage(seed)["sampler"]
    render.configure(resolution=resolution, samples=samples, threads=threads)
    bpy.context.scene.view_settings.exposure = 0.9
    paths = []
    for name in rocks.PRESETS:
        spec = {"preset": name, "detail": detail, "sampler": ground}
        if name == "pebble":
            # One pebble says little; show a handful.
            spec.update({"count": 140, "radius": 0.4, "size_falloff": 1.2, "detail": 48})
        made = rocks.build(spec, seed + 2)
        print("rock", name, json.dumps(made["report"]))
        size = 0.5 if name == "pebble" else max(made["report"]["size_m"])
        away, bearing = 2.1 * size, math.radians(172)
        x, y = away * math.sin(bearing), away * math.cos(bearing)
        z = float(ground.height_at(x, y)) + min(0.55 * size, 1.7)
        scene.look_at((x, y, z), (0.0, 0.0, 0.2 * size), lens=50).data.clip_end = 200000.0
        bpy.context.scene.camera.data.clip_start = 0.002
        paths.append(render.still(os.path.join(out_dir, f"rock_{name}.png")))
        for obj in made["objects"]:
            bpy.data.objects.remove(obj)
    return paths


def render_ages(seed: int, quality: str, out_dir: str, threads: int) -> list[str]:
    """The same boulder from the day it broke to an old, overgrown stone."""
    resolution, samples, detail = QUALITY[quality]
    ground = _stage(seed)["sampler"]
    render.configure(resolution=resolution, samples=samples, threads=threads)
    bpy.context.scene.view_settings.exposure = 0.9
    paths = []
    for age in AGES:
        made = rocks.build({"preset": "boulder", "facets": 11, "jointing": 0.45, "breaks": 4, "cracks": 2, "roundness": 0.5, "lichen": 0.7,
                            "moss": 0.5, "debris": 0, "detail": detail, "sampler": ground, "age": age}, seed + 3)
        print("rock", age, json.dumps(made["report"]))
        scene.look_at((0.0, -4.6, float(ground.height_at(0.0, -4.6)) + 1.5), (0.0, 0.0, 0.4), lens=60)
        paths.append(render.still(os.path.join(out_dir, f"rock_age_{int(100 * age):03d}.png")))
        for obj in made["objects"]:
            bpy.data.objects.remove(obj)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.join(os.getcwd(), "renders"))
    parser.add_argument("--scene", choices=("group", "presets", "ages"), default="group")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--quality", choices=sorted(QUALITY), default="draft")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    make = {"group": render_group, "presets": render_presets, "ages": render_ages}[args.scene]
    paths = make(args.seed, args.quality, args.out, args.threads)
    if len(paths) > 1:
        sheet = os.path.join(args.out, "rocks_sheet.png")
        print(render.contact_sheet(paths, sheet, labels=list(rocks.PRESETS) if args.scene == "presets" else [f"age {a}" for a in AGES], columns=3))


if __name__ == "__main__":
    main()
