"""Foliage demo: close-ups of single twigs, and the same tree through the seasons.

One twig of each preset on a plain backdrop, with the sun behind and to the left, as a labeled sheet:

    blender --background --factory-startup --python examples/foliage_demo.py -- \
        --out /tmp/foliage --presets oak,maple,birch,spruce --detail high

All presets in autumn, small and quick:

    blender --background --factory-startup --python examples/foliage_demo.py -- \
        --out /tmp/foliage --presets all --season autumn --size 400x320 --samples 16

A whole tree in several seasons:

    blender --background --factory-startup --python examples/foliage_demo.py -- \
        --out /tmp/foliage --tree norway_maple --age 25 --season spring,summer,autumn,winter
"""

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from geosky import render, scene  # noqa: E402
from geosky.trees import foliage, tree  # noqa: E402


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="foliage_demo.py", description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="folder for the pictures")
    parser.add_argument("--presets", default="oak,maple,birch,spruce", help="comma-separated foliage presets, or all")
    parser.add_argument("--season", default="summer", help="comma-separated: " + ", ".join(foliage.SEASONS))
    parser.add_argument("--detail", default="high", choices=("low", "medium", "high"), help="detail of the close-ups")
    parser.add_argument("--kind", default="end", choices=("end", "side", "sleeve"), help="which twig model to show")
    parser.add_argument("--variant", type=int, default=0, help="which of the twig variants to show")
    parser.add_argument("--set", default="{}", help='foliage overrides as JSON, such as \'{"leaves": 40}\'')
    parser.add_argument("--tilt", type=float, default=68.0, help="lean of the twig in degrees: 0 upright, 90 level")
    parser.add_argument("--tree", help="show a whole tree of this species instead of twigs")
    parser.add_argument("--age", type=int, help="age of that tree in years (default: the species' own)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sun", default="318,42",
                        help="sun azimuth and elevation in degrees; the camera stands south")
    parser.add_argument("--size", default="960x720")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--threads", type=int, default=0)
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def set_up(opt: argparse.Namespace) -> None:
    """An empty scene with the sky and the render settings."""
    azimuth, elevation = (float(v) for v in opt.sun.split(","))
    scene.reset()
    scene.set_sky(sun_elevation=elevation, sun_azimuth=azimuth)
    width, height = (int(v) for v in opt.size.split("x"))
    render.configure(resolution=(width, height), samples=opt.samples, threads=opt.threads)


def hold(twig: bpy.types.Object, tilt: float) -> bpy.types.Object:
    """A copy of a twig model, held in the air with its upper side to the sky."""
    obj = bpy.data.objects.new("twig", twig.data)
    bpy.context.scene.collection.objects.link(obj)
    obj["gs_light"], obj["gs_rand"] = 0.75, 0.45
    lean = math.radians(tilt)
    forward = Vector((math.sin(lean), 0.0, math.cos(lean)))
    upper = Vector((-math.cos(lean), 0.0, math.sin(lean)))
    pose = Matrix((upper, forward.cross(upper), forward)).transposed().to_4x4()
    pose.translation = (0.0, 0.0, 2.0)
    obj.matrix_world = pose
    bpy.context.view_layer.update()
    return obj


def fill_frame(obj: bpy.types.Object, share: float = 0.86) -> bpy.types.Object:
    """A camera south of the object and a little above it, with the object filling ``share`` of the frame."""
    camera = scene.frame([obj], azimuth=180, elevation=30, lens=100)
    bpy.context.view_layer.update()
    seen = [world_to_camera_view(bpy.context.scene, camera, obj.matrix_world @ v.co) for v in obj.data.vertices]
    left, right = min(p.x for p in seen), max(p.x for p in seen)
    low, high = min(p.y for p in seen), max(p.y for p in seen)
    zoom = share / max(right - left, high - low)
    size = bpy.context.scene.render
    aspect = size.resolution_y / size.resolution_x
    camera.data.lens *= zoom
    # lens shift is measured in units of the longer image side
    longer = max(1.0, aspect)
    camera.data.shift_x = zoom * ((left + right) / 2 - 0.5) / longer
    camera.data.shift_y = zoom * ((low + high) / 2 - 0.5) * aspect / longer
    return camera


def backdrop(camera: bpy.types.Object, brightness: float = 1.7) -> None:
    """A plain pale wall behind the subject. It is seen by the camera only and lights nothing."""
    mesh = bpy.data.meshes.new("backdrop")
    mesh.from_pydata([(-9, -9, -12), (9, -9, -12), (9, 9, -12), (-9, 9, -12)], [], [(0, 1, 2, 3)])
    wall = bpy.data.objects.new("backdrop", mesh)
    bpy.context.scene.collection.objects.link(wall)
    bpy.context.view_layer.update()
    wall.matrix_world = camera.matrix_world.copy()
    mat = bpy.data.materials.new("backdrop")
    mat.use_nodes = True
    tree_ = mat.node_tree
    tree_.nodes.clear()
    glow = tree_.nodes.new("ShaderNodeEmission")
    glow.inputs[0].default_value = (0.52, 0.54, 0.54, 1.0)
    glow.inputs[1].default_value = brightness
    tree_.links.new(glow.outputs[0], tree_.nodes.new("ShaderNodeOutputMaterial").inputs[0])
    mesh.materials.append(mat)
    for ray in ("shadow", "diffuse", "glossy", "transmission"):
        setattr(wall, f"visible_{ray}", False)


def twig_picture(preset: str, season: str, opt: argparse.Namespace) -> str:
    """Render one twig and print its facts."""
    set_up(opt)
    spec = {"preset": preset, "detail": opt.detail, **json.loads(opt.set)}
    twigs = foliage.make_twigs(spec, seed=opt.seed, season=season)
    if twigs[opt.kind] is None:
        raise SystemExit(f"{preset} has no {opt.kind} twigs")
    models = {o.data.name: o for o in twigs[opt.kind].objects}
    obj = hold(list(models.values())[opt.variant % len(models)], opt.tilt)
    backdrop(fill_frame(obj))
    print(f"{preset} {season}: {json.dumps(twigs['report'][opt.kind])}")
    return render.still(os.path.join(opt.out, f"twig_{preset}_{season}.png"))


def tree_picture(species: str, season: str, opt: argparse.Namespace) -> str:
    """Render a whole tree in one season and print its facts."""
    set_up(opt)
    scene.add_ground()
    spec = {"species": species, "season": season, "seed": opt.seed, "foliage": json.loads(opt.set)}
    if opt.age:
        spec["age"] = opt.age
    built = tree.build(spec)
    scene.frame(built["objects"], azimuth=180, lens=60, margin=1.04)
    facts = {k: built["report"].get(k) for k in ("height_m", "crown_width_m", "twig_instances", "build_seconds")}
    print(f"{species} {season}: {json.dumps(facts)}")
    return render.still(os.path.join(opt.out, f"tree_{species}_{season}.png"))


def main() -> None:
    opt = options()
    opt.out = os.path.abspath(opt.out)
    seasons = opt.season.split(",")
    subjects = [opt.tree] if opt.tree else sorted(foliage.PRESETS) if opt.presets == "all" else opt.presets.split(",")
    picture = tree_picture if opt.tree else twig_picture
    paths, labels = [], []
    for subject in subjects:
        for season in seasons:
            start = time.time()
            paths.append(picture(subject, season, opt))
            labels.append(f"{subject} {season}")
            print(f"  {time.time() - start:.1f} s, {paths[-1]}")
    if len(paths) > 1:
        sheet = os.path.join(opt.out, f"{'tree' if opt.tree else 'twigs'}_{'_'.join(seasons)}_sheet.png")
        columns = 2 if len(paths) == 4 else min(5, max(3, round(math.sqrt(len(paths)))))
        print("sheet:", render.contact_sheet(paths, sheet, labels=labels, columns=columns))


main()
