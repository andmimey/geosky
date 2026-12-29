"""Render the cloud presets, one picture per kind of sky, plus a labeled contact sheet.

Run from the repository root::

    blender --background --factory-startup --python examples/clouds_demo.py -- --out /tmp/clouds
    blender --background --factory-startup --python examples/clouds_demo.py -- --out /tmp/clouds --only hero --final

Drafts are 640 pixels wide. ``--final`` doubles the size, uses finer voxels and more samples.
Density files are kept in ``<out>/cache``, so a second run starts rendering at once.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from geosky import render, scene
from geosky.sky import clouds

# Clouds are the brightest thing in the picture, so they set the exposure: sunlit crowns near white.
# A view may set its own; with the sun behind the cloud the sky is brighter and needs less.
EXPOSURE = 0.8

# Each view: cloud specs, seed, sun (elevation, azimuth), camera (location, target, lens), aspect ratio.
# The cameras look north, so a sun azimuth near 0 is behind the clouds and near 180 behind the camera.
VIEWS = {
    "hero": {
        "specs": [{"preset": "fair_weather", "resolution": 340}], "seed": 5, "sun": (42, 125),
        "camera": ((0, -4500, 1.7), (0, 0, 1130), 150), "aspect": 4 / 3,
    },
    "congestus": {
        "specs": [{"preset": "congestus", "resolution": 340}], "seed": 3, "sun": (35, 115),
        "camera": ((0, -8000, 1.7), (150, 0, 2000), 64), "aspect": 4 / 3,
    },
    "silver_lining": {
        "specs": [{"preset": "mediocris", "resolution": 300}], "seed": 2, "sun": (24, 18),
        "camera": ((0, -5000, 1.7), (0, 0, 1380), 105), "aspect": 4 / 3, "exposure": 0.4,
    },
    "field": {
        "specs": [{"preset": "cumulus_field"}], "seed": 1, "sun": (38, 120),
        "camera": ((0, -3000, 1.7), (0, 3000, 1900), 24), "aspect": 4 / 3,
    },
    "stratocumulus": {
        "specs": [{"preset": "stratocumulus"}], "seed": 1, "sun": (35, 60),
        "camera": ((0, -3000, 1.7), (0, 3000, 1900), 24), "aspect": 4 / 3,
    },
    "cirrus": {
        "specs": [{"preset": "cirrus"}], "seed": 1, "sun": (32, 120),
        "camera": ((0, -3000, 1.7), (0, 3000, 2600), 24), "aspect": 4 / 3,
    },
    "altostratus": {
        "specs": [{"preset": "altostratus"}], "seed": 3, "sun": (32, 290),
        "camera": ((0, -4200, 3700), (365, 0, 2250), 40), "aspect": 4 / 3, "exposure": 0.2,
    },
    "inside_altostratus": {
        "specs": [{"preset": "altostratus"}], "seed": 3, "sun": (32, 290),
        "camera": ((0, 0, 2530), (340, 940, 2320), 35), "aspect": 4 / 3,
    },
    "cirrostratus": {
        "specs": [{"preset": "cirrostratus"}], "seed": 1, "sun": (32, 120),
        "camera": ((0, -3000, 1.7), (0, 3000, 2600), 24), "aspect": 4 / 3,
    },
}


def shoot(name: str, view: dict, out: str, final: bool, threads: int) -> str:
    """Build one view and render it. Returns the picture's path."""
    scene.reset()
    elevation, azimuth = view["sun"]
    scene.set_sky(sun_elevation=elevation, sun_azimuth=azimuth)
    scene.add_ground(size=120000.0, color=(0.15, 0.16, 0.12))
    bounces = 0
    for spec in view["specs"]:
        spec = {**spec, "cache_dir": os.path.join(out, "cache")}
        if not final:
            spec["resolution"] = round(0.6 * spec.get("resolution", clouds.PRESETS[spec["preset"]].get("resolution", 300)))
        report = clouds.build(spec, view["seed"])["report"]
        bounces = max(bounces, report["render_needs"]["volume_bounces"])
        print(name, json.dumps({k: report[k] for k in ("bounding_box", "voxels", "voxel_size", "seconds")}), flush=True)
    width = 1280 if final else 640
    height = round(width / view["aspect"])
    if height > width:
        width, height = round(width * view["aspect"]), width
    render.configure(resolution=(width, height), samples=96 if final else 24, threads=threads, exposure=view.get("exposure", EXPOSURE),
                     look="AgX - Medium High Contrast")
    clouds.prepare_render(bounces)
    location, target, lens = view["camera"]
    scene.look_at(location, target, lens=lens)
    return render.still(os.path.join(out, f"{name}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="folder for the pictures")
    parser.add_argument("--only", default="", help="comma-separated view names: " + ", ".join(VIEWS))
    parser.add_argument("--final", action="store_true", help="full size and quality")
    parser.add_argument("--threads", type=int, default=0, help="render threads, 0 for all")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    out = os.path.abspath(args.out)
    names = [n for n in args.only.split(",") if n] or list(VIEWS)
    paths = [shoot(n, VIEWS[n], out, args.final, args.threads) for n in names]
    if len(paths) > 1:
        render.contact_sheet(paths, os.path.join(out, "clouds_sheet.png"), labels=names, columns=3)


if __name__ == "__main__":
    main()
