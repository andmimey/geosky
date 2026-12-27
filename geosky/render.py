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
) -> None:
    """Set the render engine and quality. ``device`` is ``"CPU"``, ``"GPU"`` or ``None`` for the
    ``GEOSKY_DEVICE`` environment variable (CPU when unset)."""
    scene = bpy.context.scene
    r = scene.render
    r.engine = engine
    r.resolution_x, r.resolution_y = int(resolution[0]), int(resolution[1])
    r.resolution_percentage = 100
    r.film_transparent = transparent
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA" if transparent else "RGB"
    r.image_settings.compression = 30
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
        c.device = "GPU" if device == "GPU" and _enable_gpu() else "CPU"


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
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if gpus:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            return True
    return False


def still(filepath: str, camera: bpy.types.Object | None = None) -> str:
    """Render the scene to ``filepath`` (PNG) and return the path."""
    scene = bpy.context.scene
    if camera is not None:
        scene.camera = camera
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)
    return filepath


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
    # Pixels are stored linear inside Blender; convert so the saved PNG matches what was given.
    lin = px.copy()
    lin[..., :3] = _srgb_to_linear(lin[..., :3])
    img.pixels.foreach_set(lin[::-1].ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img.save()
    bpy.data.images.remove(img)
    return path


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def image_stats(path: str) -> dict:
    """Mean and percentile brightness of a rendered image, to check exposure."""
    px = _linear_to_srgb(read_image(path)[..., :3])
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
    """Tile images into one sheet, each with a label above it. All cells take the first image's size."""
    images = [_linear_to_srgb_rgba(read_image(p)) for p in paths]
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
            img = _resize_nearest(img, ch, cw)
        a = img[..., 3:4]
        sheet[y + label_h:y + label_h + ch, x:x + cw] = img[..., :3] * a + sheet[y + label_h:y + label_h + ch, x:x + cw] * (1 - a)
        draw_text(sheet, labels[i], x, y + text_scale, scale=text_scale, color=(0.1, 0.1, 0.1))
    return write_image(out_path, sheet)


def _linear_to_srgb_rgba(px: np.ndarray) -> np.ndarray:
    out = px.copy()
    out[..., :3] = _linear_to_srgb(px[..., :3])
    return out


def _resize_nearest(img: np.ndarray, h: int, w: int) -> np.ndarray:
    ys = (np.arange(h) * img.shape[0] / h).astype(int)
    xs = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[ys][:, xs]


# 5x7 bitmap font. Each glyph is seven rows of five bits, most significant bit on the left.


from .text import draw_text  # noqa: E402,F401  (kept here for callers of render.draw_text)
