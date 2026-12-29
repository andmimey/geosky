"""Render the grass presets: a lawn, a park, a meadow, a gust crossing one, a dry field, rough ground and a 50 m field.

Run from anywhere::

    blender --background --factory-startup --python examples/grass_demo.py -- --out /tmp/grass
    blender ... -- --out /tmp/grass --only meadow_low_sun --quality final

Each picture is one spec, one sun position and one camera. The low-sun meadow grows on rolling ground
made here, to show grass on an existing mesh. The report of every build is written
next to the picture as JSON, and all pictures are gathered on one contact sheet.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from geosky import render, scene  # noqa: E402
from geosky.ground import grass  # noqa: E402

FIELD = {"center": [0, 0], "size": 3000}  # large enough that its edge is past the last grass

SHOTS = {
    "meadow_low_sun": {
        "spec": {"preset": "meadow", "on": "hills", "view": True, "radius": 900}, "seed": 1,
        "sun": (14, 335), "camera": ((0, -20, 1.6), (0, 0, 0.85), 35), "exposure": 0.6, "hills": True,
    },
    "meadow_close": {
        "spec": {"preset": "meadow", "area": FIELD, "view": True}, "seed": 1,
        "sun": (28, 320), "camera": ((0, -2.0, 0.3), (0, 0, 0.42), 35), "exposure": 0.3, "focus": 2.0,
    },
    "park": {
        "spec": {"preset": "park", "area": FIELD, "view": True, "paths": [{"points": [[-25, -3], [-6, 1], [4, 5], [25, 8]], "width": 1.2}]},
        "seed": 1, "sun": (32, 250), "camera": ((0, -2.0, 1.0), (0, 1, 0.04), 35), "exposure": 0.2,
    },
    "lawn_stripes": {
        "spec": {"preset": "lawn", "area": FIELD, "view": True, "mow_stripe_width": 0.6}, "seed": 1,
        "sun": (35, 250), "camera": ((0, -12, 1.6), (0, 0, 0.3), 35), "exposure": 0.2,
    },
    "dry_field": {
        "spec": {"preset": "dry_field", "area": FIELD, "view": True, "wind_lean": 0.12}, "seed": 1,
        "sun": (22, 300), "camera": ((0, -3, 0.8), (0, 0, 0.5), 35), "exposure": 0.2,
    },
    "gust": {  # the front has crossed half of the far slope; move wind_time to see it earlier or later
        "spec": {"preset": "meadow", "area": {"center": [0, 0], "size": 500, "hollow": {"rise": 4, "distance": 36}}, "view": True, "radius": 160,
                 "height": 0.29, "groups": [{"kind": "poppy", "x": 0.5, "y": 1.4, "radius": 0.15, "count": 3}],
                 "wind_direction": 105, "wind_lean": 0.05, "gust_strength": 0.5, "gust_speed": 8.5, "gust_length": 12, "gust_sheen": 0.7, "wind_time": -0.5},
        "seed": 1, "sun": (32, 305), "camera": ((0, 0, 0.42), (0, 10, 1.2), 35), "exposure": 0.8,
    },
    "wild": {
        "spec": {"preset": "wild", "area": FIELD, "view": True}, "seed": 1,
        "sun": (24, 285), "camera": ((0, -8, 1.6), (0, 0, 0.45), 35), "exposure": 0.2,
    },
    "field_50m": {
        "spec": {
            "preset": "park", "area": {"center": [0, 0], "size": 50}, "max_plants": 1200000,
            "exclude": [{"x": -9, "y": 5, "radius": 0.4, "falloff": 0.4}, {"x": -9, "y": 5, "radius": 1.0, "falloff": 5.0, "strength": 0.75}],
            "paths": [{"points": [[-25, -9], [-6, -5], [4, 3], [25, 6]], "width": 1.6}],
        },
        "seed": 1, "sun": (35, 250), "camera": ((0, -32, 30), (0, -1.5, 0), 35), "exposure": 0.4, "rod": (3.0, 0.0, 0.0),
    },
}


def add_hills(name: str = "hills", size: float = 2400.0, cells: int = 480) -> None:
    """Rolling ground, level near the origin and rising to low hills far away."""
    line = np.linspace(-size / 2, size / 2, cells + 1)
    x, y = (v.ravel() for v in np.meshgrid(line, line))
    far = np.clip(np.hypot(x, y) / 500.0, 0.0, 1.0)
    z = far * (9.0 * np.sin(x / 95 + 1.0) * np.cos(y / 130) + 5.0 * np.sin((x - y) / 61)) + 0.35 * np.sin(x / 11 + 2) * np.sin(y / 9)
    i, j = (v.ravel() for v in np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij"))
    a = i * (cells + 1) + j
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.column_stack([x, y, z]).tolist(), [], np.column_stack([a, a + 1, a + cells + 2, a + cells + 1]).tolist())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(a), bool))
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))


def main() -> None:
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="grass_demo", help="folder for the pictures")
    parser.add_argument("--only", nargs="*", choices=sorted(SHOTS), help="render only these shots")
    parser.add_argument("--quality", default="draft", choices=("draft", "final"))
    parser.add_argument("--threads", type=int, default=0, help="0 uses all cores")
    options = parser.parse_args(arguments)
    out = Path(options.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    resolution, samples = ((640, 480), 24) if options.quality == "draft" else ((1280, 960), 64)

    pictures = []
    for name in options.only or SHOTS:
        shot = SHOTS[name]
        scene.reset()
        scene.set_sky(sun_elevation=shot["sun"][0], sun_azimuth=shot["sun"][1])
        render.configure(resolution=resolution, samples=samples, threads=options.threads, exposure=shot["exposure"])
        location, target, lens = shot["camera"]
        lens_data = scene.look_at(location, target, lens=lens).data
        if "focus" in shot:
            lens_data.dof.use_dof, lens_data.dof.focus_distance, lens_data.dof.aperture_fstop = True, shot["focus"], 8.0
        if shot.get("hills"):
            add_hills()
        if "rod" in shot:
            scene.add_scale_rod(shot["rod"])
            scene.add_ground().location.z = -0.15  # plain surroundings, so the field does not float in black
        report = grass.build(shot["spec"], seed=shot["seed"])["report"]
        clock = time.perf_counter()
        pictures.append(render.still(str(out / f"{name}.png")))
        report["render_seconds"] = round(time.perf_counter() - clock, 1)
        (out / f"{name}.json").write_text(json.dumps(report, indent=2))
        print(f"{name}: {report['instances']} plants, built in {report['seconds']['total']} s, rendered in {report['render_seconds']} s")
    render.contact_sheet(pictures, str(out / "contact_sheet.png"), columns=min(3, len(pictures)))


main()
