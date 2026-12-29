"""Render terrain presets at eye level, with rocks standing on the ground.

    blender --background --factory-startup --python examples/terrain_demo.py -- \
        --out /tmp/terrain --preset hills --preset mountains --quality draft

Without --preset every preset is rendered. Each picture is taken from the origin, a place the
terrain builder chose for its view, looking along the main view direction (north by default).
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

# Picture size, samples and grid points per quality level.
QUALITY = {"draft": ((640, 480), 24, 385), "preview": ((960, 720), 48, 513), "final": ((1280, 960), 96, 1025)}

# What suits each preset: camera pitch (degrees) and lens, sun (elevation, azimuth), number of stones,
# height of the camera above the ground (eye level if not given) and its turn away from the main view.
VIEWS = {
    "flat": {"pitch": 1.0, "lens": 35, "sun": (32, 120), "stones": 0},
    "meadow": {"pitch": 0.0, "lens": 35, "sun": (30, 115), "stones": 30},
    "hills": {"pitch": 2.0, "lens": 32, "sun": (28, 110), "stones": 260},
    "mountains": {"pitch": 5.0, "lens": 32, "sun": (32, 120), "stones": 500},
    "river_valley": {"pitch": -1.5, "lens": 33, "sun": (32, 285), "stones": 0, "height": 160.0, "turn": -15.0},
    "dunes": {"pitch": 0.0, "lens": 32, "sun": (24, 100), "stones": 0},
    "lakeside": {"pitch": 0.0, "lens": 32, "sun": (30, 130), "stones": 300, "stones_at": 10.0},
    "coast": {"pitch": -1.0, "lens": 32, "sun": (30, 130), "stones": 60, "stones_at": 10.0},
}


def render_preset(name: str, seed: int, quality: str, out_dir: str, threads: int) -> str:
    resolution, samples, grid = QUALITY[quality]
    view = VIEWS[name]
    scene.reset()
    # The sky comes first: the haze on distant hills takes its color from it.
    scene.set_sky(sun_elevation=view["sun"][0], sun_azimuth=view["sun"][1])
    land = terrain.build({"preset": name, "resolution": grid}, seed)
    ground = land["sampler"]
    print("terrain", name, json.dumps(land["report"]))

    if view["stones"]:
        stones = rocks.build({"preset": "boulder", "count": view["stones"], "size": 1.6, "size_min": 0.12,
                              "size_falloff": 1.7, "radius": 45.0, "y": view.get("stones_at", 30.0),
                              "clustering": 0.7, "sink": 0.35, "detail": 80, "sampler": ground}, seed)
        print("rocks", json.dumps(stones["report"]))

    eye = float(ground.height_at(0.0, 0.0)) + view.get("height", 1.65)
    bearing = math.radians(terrain.resolve({"preset": name}).view_direction + view.get("turn", 0.0))
    rise = 100.0 * math.tan(math.radians(view["pitch"]))
    target = (100.0 * math.sin(bearing), 100.0 * math.cos(bearing), eye + rise)
    camera = scene.look_at((0.0, 0.0, eye), target, lens=view["lens"])
    camera.data.clip_end = 200000.0
    render.configure(resolution=resolution, samples=samples, threads=threads)
    bpy.context.scene.view_settings.exposure = 0.9
    return render.still(os.path.join(out_dir, f"terrain_{name}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.join(os.getcwd(), "renders"))
    parser.add_argument("--preset", action="append", choices=sorted(terrain.PRESETS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--quality", choices=sorted(QUALITY), default="draft")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    names = args.preset or list(terrain.PRESETS)
    paths = [render_preset(name, args.seed, args.quality, args.out, args.threads) for name in names]
    if len(paths) > 1:
        print(render.contact_sheet(paths, os.path.join(args.out, "terrain_sheet.png"), labels=names, columns=3))


if __name__ == "__main__":
    main()
