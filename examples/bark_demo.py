"""Bark demo: bare trees photographed to show their bark.

Trees of several species, each with its own bark:

    blender --background --factory-startup --python examples/bark_demo.py -- \
        --out /tmp/bark --species english_oak,silver_birch --shots trunk,tree

Every bark preset on one and the same trunk, as a labeled contact sheet:

    blender --background --factory-startup --python examples/bark_demo.py -- \
        --out /tmp/bark --bark all --shots trunk --size 300x400 --samples 24 --sheet

Shots: ``trunk`` is a close-up of the lower trunk in raking sun, ``foot`` shows the trunk from the
ground to about 2 m, ``limbs`` looks up into the crown, ``tree`` shows the whole tree.
``--displace`` gives the lower trunk real relief instead of bump.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from geosky import render, scene  # noqa: E402
from geosky.trees import bark, tree  # noqa: E402

SHOTS = ("trunk", "foot", "limbs", "tree")


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bark_demo.py", description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="folder for the pictures")
    parser.add_argument("--species", default="english_oak", help="comma-separated tree species")
    parser.add_argument("--bark", help="comma-separated bark presets, or all, to try on the first species")
    parser.add_argument("--shots", default="trunk", help="comma-separated: " + ", ".join(SHOTS))
    parser.add_argument("--age", type=int, help="age of the tree in years (default: the species' own)")
    parser.add_argument("--params", type=json.loads, default={}, help='growth overrides as JSON, such as {"pipe_exponent": 2.2}')
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sun", default="235,32", help="sun azimuth and elevation in degrees; the camera stands south")
    parser.add_argument("--size", default="1280x960")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--displace", action="store_true", help="real relief on the lower trunk")
    parser.add_argument("--sheet", action="store_true", help="also write a labeled contact sheet per shot")
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def trunk_center(wood, z: float) -> tuple[float, float]:
    """Where the trunk stands at height ``z``: trunks lean."""
    mesh = wood.data
    points = np.empty(len(mesh.vertices) * 3, np.float32)
    order = np.empty(len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", points)
    mesh.attributes["gs_order"].data.foreach_get("value", order)
    points = points.reshape(-1, 3)
    x, y, _ = points[(order < 0.5) & (abs(points[:, 2] - z) < 0.25)].mean(axis=0)
    return float(x), float(y)


def aim(shot: str, objects: list, radius: float, height: float) -> None:
    """Put the camera south of the tree, at a distance that suits the trunk's thickness."""
    if shot == "trunk":
        x, y = trunk_center(objects[-1], 1.25)
        scene.look_at((x, y - (0.45 + 2.4 * radius), 1.35), (x, y, 1.25), lens=40)
    elif shot == "foot":
        x, y = trunk_center(objects[-1], 0.9)
        scene.look_at((x, y - (1.4 + 4.0 * radius), 1.5), (x, y, 0.9), lens=38)
    elif shot == "limbs":
        scene.look_at((1.0, -0.65 * height, 1.7), (0.0, 0.0, 0.45 * height), lens=60)
    elif shot == "tree":
        scene.frame(objects, azimuth=180)
    else:
        raise ValueError(f"unknown shot {shot!r}; use one of {SHOTS}")


def plant(species: str, opt: argparse.Namespace) -> tuple[list, dict]:
    """Replace the tree in the scene. Returns its wood objects and the report."""
    for obj in [o for o in bpy.data.objects if o.get("bark_demo")]:
        bpy.data.objects.remove(obj)
    spec = {"species": species, "seed": opt.seed, "foliage_on": False, "params": opt.params,
            "mesh": {"trunk_sides": 48}}
    if opt.age:
        spec["age"] = opt.age
    built = tree.build(spec)
    objects = [built["objects"][0]]
    if opt.displace:
        objects.append(bark.displace_trunk(objects[0]))
    for obj in [built["root"], *objects]:
        obj["bark_demo"] = True
    return objects, built["report"]


def main() -> None:
    opt = options()
    width, height = (int(v) for v in opt.size.split("x"))
    azimuth, elevation = (float(v) for v in opt.sun.split(","))
    species = opt.species.split(",")
    presets = None
    if opt.bark:
        presets = sorted(bark.PRESETS) if opt.bark == "all" else opt.bark.split(",")

    scene.reset()
    scene.set_sky(sun_elevation=elevation, sun_azimuth=azimuth)
    scene.add_ground()
    render.configure(resolution=(width, height), samples=opt.samples, threads=opt.threads)

    pictures: dict[str, list[str]] = {shot: [] for shot in opt.shots.split(",")}
    names = presets or species
    for i, name in enumerate(names):
        if presets is None or i == 0:
            objects, report = plant(species[i if presets is None else 0], opt)
            print(f"{report['species']}: {report}")
        if presets:
            objects[0].data.materials[0] = bark.make_material(name, seed=opt.seed)
            if opt.displace:
                objects[1].data.materials[0] = bark.make_material({"preset": name, "displacement": "true"}, seed=opt.seed)
        for shot, paths in pictures.items():
            aim(shot, objects, report["trunk_diameter_cm"] / 200.0, report["height_m"])
            start = time.time()
            paths.append(render.still(os.path.join(opt.out, f"{name}_{shot}.png")))
            print(f"{paths[-1]}: {time.time() - start:.1f} s, {render.image_stats(paths[-1])}")
    if opt.sheet:
        for shot, paths in pictures.items():
            print(render.contact_sheet(paths, os.path.join(opt.out, f"sheet_{shot}.png"), labels=names,
                                       columns=min(len(paths), 7)))


if __name__ == "__main__":
    main()
