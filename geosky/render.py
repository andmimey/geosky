"""Render settings, still renders and labeled contact sheets.

Everything here works in background mode. Contact sheets are composed with numpy and a
small built-in bitmap font, so no imaging library is needed.
"""

from __future__ import annotations

import os

import bpy
import numpy as np

QUALITY = {
    # name: (samples, resolution scale)
    "draft": (24, 0.5),
    "preview": (64, 1.0),
    "final": (256, 1.0),
}


def configure(
    resolution=(1280, 960),
    samples: int = 64,
    engine: str = "CYCLES",
    denoise: bool = True,
    device: str | None = None,
    transparent: bool = False,
    exposure: float = 0.0,
    look: str | None = None,
    volume_bounces: int = 6,
    max_bounces: int = 8,
    threads: int = 0,
    clean_alpha: bool = False,
) -> None:
    """Set the render engine and quality. ``device`` is ``"CPU"``, ``"GPU"`` or ``None`` for the
    ``GEOSKY_DEVICE`` environment variable (CPU when unset). ``"GPU"`` falls back to the processor when
    there is no card Cycles can use; ``"GPU_ONLY"`` stops with an error instead, for a machine whose
    processor is not yours to load. ``threads`` limits the processor
    threads used; 0 reads ``GEOSKY_THREADS``, and without that uses them all.

    ``clean_alpha`` is for a ``transparent`` picture with clouds or fine plants at its edge. Cycles takes the grain out of
    the colors only and leaves it in the transparency, where it shows on the page behind. This takes it out there too."""
    scene = bpy.context.scene
    r = scene.render
    r.engine = engine
    r.resolution_x, r.resolution_y = int(resolution[0]), int(resolution[1])
    r.resolution_percentage = 100
    r.film_transparent = transparent
    _kind(r.image_settings, "PNG")
    r.image_settings.color_mode = "RGBA" if transparent else "RGB"
    r.image_settings.compression = 30
    threads = threads or int(os.environ.get("GEOSKY_THREADS", "0") or 0)
    if threads:
        r.threads_mode = "FIXED"
        r.threads = threads
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = exposure
    if look:
        try:
            scene.view_settings.look = look
        except TypeError:
            pass
    if engine == "CYCLES":
        c = scene.cycles
        c.samples = samples
        c.use_adaptive_sampling = True
        c.adaptive_threshold = 0.02
        c.use_denoising = denoise
        c.max_bounces = max_bounces
        c.diffuse_bounces = 3
        c.glossy_bounces = 3
        c.transmission_bounces = 6
        c.transparent_max_bounces = 12
        c.volume_bounces = volume_bounces
        c.caustics_reflective = False
        c.caustics_refractive = False
        device = (device or os.environ.get("GEOSKY_DEVICE", "CPU")).upper()
        on_card = device in ("GPU", "GPU_ONLY") and _enable_gpu()
        if device == "GPU_ONLY" and not on_card:
            raise RuntimeError("the device is GPU_ONLY and Cycles found no graphics card it can use")
        c.device = "GPU" if on_card else "CPU"
    _denoise_alpha(scene, transparent and clean_alpha)


CLEAN_ALPHA = "geosky_clean_alpha"


def _denoise_alpha(scene, on: bool) -> None:
    """Put a small step after the render that denoises the transparency, or take ours away again."""
    present = scene.compositing_node_group
    if not on:
        if present is not None and present.name.startswith(CLEAN_ALPHA):
            scene.compositing_node_group = None
        return
    group = bpy.data.node_groups.get(CLEAN_ALPHA)
    if group is None:
        group = bpy.data.node_groups.new(CLEAN_ALPHA, "CompositorNodeTree")
        group.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        made, clean, put, out = (group.nodes.new(n) for n in ("CompositorNodeRLayers", "CompositorNodeDenoise", "CompositorNodeSetAlpha", "NodeGroupOutput"))
        clean.inputs["HDR"].default_value = False                       # transparency runs from 0 to 1
        put.inputs["Type"].default_value = "Replace Alpha"              # the colors are multiplied by it already
        group.links.new(made.outputs["Alpha"], clean.inputs["Image"])
        group.links.new(made.outputs["Image"], put.inputs["Image"])
        group.links.new(clean.outputs[0], put.inputs["Alpha"])
        group.links.new(put.outputs[0], out.inputs[0])
    scene.compositing_node_group = group
    scene.render.use_compositing = True


def _enable_gpu() -> bool:
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return False
    for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        # the list holds every card whatever the backend, so only a card of this backend counts
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            return True
    return False


def still(filepath: str, camera: bpy.types.Object | None = None, look=None, seed: int = 0, frame: int = 0) -> str:
    """Render the scene to ``filepath`` (PNG) and return the path.

    With a ``look`` (a name from ``geosky looks`` or a dict) the render is kept as light, a linear EXR beside the PNG, and
    :mod:`geosky.develop` makes the picture from it the way a camera does: lens, film, grain. The EXR stays, so another
    look costs a second and no new render. ``DEVELOPED[filepath]`` then says which look, exposure and meter reading were
    used. A transparent picture is not developed: it is a part for a page, not a photograph."""
    scene = bpy.context.scene
    if camera is not None:
        scene.camera = camera
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    DEVELOPED.pop(filepath, None)
    if look is None or look is False or scene.render.film_transparent:
        scene.render.filepath = filepath
        bpy.ops.render.render(write_still=True)
        return filepath
    from . import develop

    develop.looks.resolve(look)                       # a wrong look should stop before the render, not after it
    light = os.path.splitext(filepath)[0] + ".exr"
    settings = scene.render.image_settings
    was = {name: getattr(settings, name) for name in ("file_format", "color_mode", "color_depth")}
    _kind(settings, "OPEN_EXR")
    codec = settings.exr_codec
    settings.color_mode, settings.color_depth, settings.exr_codec = "RGB", "32", "ZIP"
    scene.render.filepath = light
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        settings.exr_codec = codec
        _kind(settings, was["file_format"])
        settings.color_mode, settings.color_depth = was["color_mode"], was["color_depth"]
        scene.render.filepath = filepath              # a saved scene points at the picture, not at the light
    DEVELOPED[filepath] = {"light": light, "asked": look, **develop.develop_file(light, filepath, look, seed=seed, frame=frame)}
    return filepath


DEVELOPED: dict = {}


def _kind(settings, file_format: str) -> None:
    """Set the file format; newer Blender wants to hear first that it is a single image."""
    if hasattr(settings, "media_type"):
        try:
            settings.media_type = "IMAGE"
        except TypeError:
            pass
    settings.file_format = file_format


def read_image(path: str) -> np.ndarray:
    """Load an image as float RGBA, shape (height, width, 4), top row first, display values."""
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    return buf.reshape(h, w, 4)[::-1].copy()


def write_image(path: str, pixels: np.ndarray) -> str:
    """Save float RGB or RGBA pixels (top row first, display values) as PNG."""
    px = np.asarray(pixels, dtype=np.float32)
    if px.shape[2] == 3:
        px = np.concatenate([px, np.ones((*px.shape[:2], 1), np.float32)], axis=2)
    h, w = px.shape[:2]
    img = bpy.data.images.new("geosky_tmp", w, h, alpha=True)
    img.colorspace_settings.name = "sRGB"
    # An 8-bit image keeps the values it is given, so display values go in as they are.
    img.pixels.foreach_set(px[::-1].ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img.save()
    bpy.data.images.remove(img)
    return path


def image_stats(path: str) -> dict:
    """Mean and percentile brightness of a rendered image as displayed (0 black, 1 white), to check exposure."""
    px = read_image(path)[..., :3]
    lum = px @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return {
        "mean": float(lum.mean()),
        "p05": float(np.percentile(lum, 5)),
        "p50": float(np.percentile(lum, 50)),
        "p95": float(np.percentile(lum, 95)),
        "clipped_white": float((px.min(axis=2) >= 0.995).mean()),
    }


def contact_sheet(paths, out_path: str, labels=None, columns: int | None = None, gap: int = 12,
                  background=(1.0, 1.0, 1.0), text_scale: int = 2) -> str:
    """Tile images into one sheet, each with a label above it.

    All cells take the first image's size; a picture of another shape is fitted inside its cell
    and centered, not stretched.
    """
    images = [read_image(p) for p in paths]
    labels = list(labels) if labels else [os.path.splitext(os.path.basename(p))[0] for p in paths]
    n = len(images)
    columns = columns or min(n, 4 if n > 4 else n)
    rows = (n + columns - 1) // columns
    ch, cw = images[0].shape[:2]
    label_h = 7 * text_scale + 2 * text_scale * 2
    sheet = np.ones((rows * (ch + label_h + gap) + gap, columns * (cw + gap) + gap, 3), np.float32)
    sheet[:] = np.asarray(background, np.float32)
    for i, img in enumerate(images):
        r, c = divmod(i, columns)
        y = gap + r * (ch + label_h + gap)
        x = gap + c * (cw + gap)
        if img.shape[:2] != (ch, cw):
            fit = min(ch / img.shape[0], cw / img.shape[1])
            img = _resize_nearest(img, max(1, round(img.shape[0] * fit)), max(1, round(img.shape[1] * fit)))
        h, w = img.shape[:2]
        top, left = y + label_h + (ch - h) // 2, x + (cw - w) // 2
        a = img[..., 3:4]
        sheet[top:top + h, left:left + w] = img[..., :3] * a + sheet[top:top + h, left:left + w] * (1 - a)
        draw_text(sheet, labels[i], x, y + text_scale, scale=text_scale, color=(0.1, 0.1, 0.1))
    return write_image(out_path, sheet)


def _resize_nearest(img: np.ndarray, h: int, w: int) -> np.ndarray:
    ys = (np.arange(h) * img.shape[0] / h).astype(int)
    xs = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[ys][:, xs]


# 5x7 bitmap font. Each glyph is seven rows of five bits, most significant bit on the left.


from .text import draw_text  # noqa: E402,F401  (kept here for callers of render.draw_text)
