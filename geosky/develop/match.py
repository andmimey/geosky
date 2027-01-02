"""Measure two displayed pictures and fit a look by the differences between them.

The estimates of lens softness, grain and falloff assume there is suitable
detail in the picture. A smooth sky, a sharp edge or an evenly lit wall
can tell more about the camera than a whole field of grass.
"""

from __future__ import annotations

import math

import numpy as np

from . import develop, finish, lens, looks
from .meter import LUMA

_PERCENTILES = (0.1, 1, 5, 25, 50, 75, 95, 99, 99.9)


def _rgb(picture):
    a = np.asarray(picture)
    if a.ndim != 3 or a.shape[-1] not in (3, 4) or not a.size:
        raise ValueError("expected an RGB or RGBA display picture")
    rgb = a[..., :3].astype(np.float32, copy=False)
    return rgb / 255 if a.dtype == np.uint8 else rgb.clip(0, 1)


def _load(path):
    if str(path).lower().endswith((".jpg", ".jpeg")):
        try:
            from PIL import Image
        except ImportError as e:
            raise ValueError("reading a JPEG reference needs Pillow") from e
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))
    return finish.load_png(path)


def _lab(rgb):
    # IEC 61966-2-1 sRGB to XYZ, relative to the D65 white of the same space.
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722],
                    [0.0193, 0.1192, 0.9505]], np.float32)
    relative = finish.decode(rgb) @ (xyz / xyz.sum(axis=1, keepdims=True)).T
    # CIE 1976 L*a*b*, including the linear foot below (6/29)^3.
    d = 6 / 29
    f = np.where(relative > d**3, np.cbrt(relative), relative / (3*d*d) + 4/29)
    x, y, z = f.reshape(-1, 3).T
    return 116*y - 16, 500*(x-y), 200*(y-z)


def _colors(rgb):
    light, a, b = _lab(rgb)
    result = {}
    n = len(light)
    cut = n // 3
    if cut:
        order = np.argpartition(light, (cut, n-cut))
        groups = order[:cut], order[cut:n-cut], order[n-cut:]
    else:
        groups = [slice(None)] * 3
    for name, group in zip(("dark", "mid", "light"), groups):
        result[name + "_a"] = float(a[group].mean())
        result[name + "_b"] = float(b[group].mean())
    chroma = np.hypot(a, b)
    result["chroma"] = float(chroma.mean())
    mask = chroma > 10
    hue = np.arctan2(b[mask], a[mask]) % (2 * np.pi)
    counts = np.histogram(hue, bins=12, range=(0, 2*np.pi))[0]
    for i, count in enumerate(counts):
        result[f"hue_{i*30:03}"] = int(count) / max(1, int(counts.sum()))
    return result


def _blur(luma):
    """Fit the power of a Gaussian times a power law for the detail in the scene."""
    h, w = luma.shape
    if min(h, w) < 24 or np.ptp(luma) < 1e-6:
        return None
    # Average powers of windowed tiles. Even for a large picture the fit
    # stays in the frequency units of the original pixels.
    ny, nx = min(h, 512), min(w, 512)
    window = np.hanning(ny)[:, None] * np.hanning(nx)
    power = np.zeros((ny, nx//2 + 1))
    for y in np.linspace(0, h-ny, math.ceil(h/ny), dtype=int):
        for x in np.linspace(0, w-nx, math.ceil(w/nx), dtype=int):
            tile = luma[y:y+ny, x:x+nx]
            power += abs(np.fft.rfft2(window * (tile-tile.mean())))**2
    radius = np.hypot(np.fft.fftfreq(ny)[:, None], np.fft.rfftfreq(nx))
    scale = min(ny, nx)
    bins = np.rint(radius * scale).astype(int).ravel()
    p = np.bincount(bins, weights=power.ravel()) / np.maximum(1, np.bincount(bins))
    freq = np.arange(len(p)) / scale
    band = (freq >= 0.1) & (freq <= 0.45)
    # A finite kernel and grain both leave a floor at high frequencies.
    # Stop fitting before that floor overwhelms the power in the scene.
    peak = p[band].max()
    floor = np.median(p[band & (freq >= 0.4)])
    limit = max(peak * 0.00015, floor * 3 if floor < peak * 0.01 else 0)
    band &= p > max(1e-22, limit)
    if band.sum() < 5:
        return None
    f = freq[band]
    # Power, rather than amplitude, falls as exp(-4 pi² sigma² f²).
    # A free log-frequency term allows for the original scene spectrum.
    basis = np.column_stack((np.ones_like(f), np.log(f), -4 * np.pi**2 * f**2))
    _, exponent, variance = np.linalg.lstsq(basis, np.log(p[band]), rcond=None)[0]
    if exponent > 0 or exponent < -4:
        base = np.log(p[band]) - np.clip(exponent, -4, 0)*np.log(f)
        variance = np.linalg.lstsq(basis[:, ::2], base, rcond=None)[0][1]
    return math.sqrt(max(0, variance))


def _rise(luma, blur):
    """Follow the normal through strong edges and interpolate the tenth and ninetieth percent crossings."""
    h, w = luma.shape
    if min(h, w) < 5:
        return None
    dy, dx = np.gradient(luma)
    strength = np.hypot(dx, dy)
    # Keep the crest of each edge so that a wide edge does not count many times.
    s = strength[1:-1, 1:-1]
    horizontal = np.abs(dx[1:-1, 1:-1]) >= np.abs(dy[1:-1, 1:-1])
    peak = np.where(horizontal, (s >= strength[1:-1, :-2]) & (s > strength[1:-1, 2:]),
                    (s >= strength[:-2, 1:-1]) & (s > strength[2:, 1:-1]))
    indices = np.flatnonzero(peak & (s > 0.005))
    if not len(indices):
        return None
    if len(indices) > 256:
        indices = indices[np.argpartition(s.ravel()[indices], -256)[-256:]]
    y, x = np.unravel_index(indices, s.shape)
    y, x = y+1, x+1
    length = max(5, min(24, math.ceil(4 * (blur or 0))))
    along = np.arange(-length, length+1, dtype=np.float32)
    step = along[None] / strength[y, x, None]
    profile = lens._sample(luma, x[:, None] + dx[y, x, None]*step, y[:, None] + dy[y, x, None]*step)
    low = profile[:, :length].min(axis=1)
    span = profile[:, length+1:].max(axis=1) - low
    valid = span > 0.04
    if not valid.any():
        return None
    profile = (profile[valid] - low[valid, None]) / span[valid, None]

    def crossing(level):
        hits = (profile[:, :-1] <= level) & (profile[:, 1:] >= level)
        row = np.arange(len(profile))
        col = np.argmin(np.where(hits, abs(along[:-1] + 0.5), np.inf), axis=1)
        a, b = profile[row, col], profile[row, col+1]
        return col + (level-a) / np.maximum(b-a, 1e-8)

    widths = crossing(0.9) - crossing(0.1)
    return float(np.median(widths[widths > 0])) if np.any(widths > 0) else None


def _grain(rgb, luma):
    """Take out a sloping plane in each of the flattest 32-pixel squares."""
    h, w = luma.shape
    side = min(32, h, w)
    if side < 4:
        return 0.0, None
    ny, nx = h // side, w // side
    blocks = luma[:ny*side, :nx*side].reshape(ny, side, nx, side)
    # Judge flatness after averaging in small patches, so that the selection
    # does not favor places where the grain happened to be weak.
    patch = max(1, side // 4)
    small = blocks[:, :4*patch, :, :4*patch].reshape(ny, 4, patch, nx, 4, patch).mean((2, 5))
    score = small.var((1, 3)).ravel()
    count = max(1, round(len(score) * 0.1))
    y, x = np.unravel_index(np.argpartition(score, count-1)[:count], (ny, nx))
    samples = rgb[:ny*side, :nx*side].reshape(ny, side, nx, side, 3)[y, :, x]
    samples -= samples.mean((1, 2), keepdims=True, dtype=float)
    axis = np.arange(side, dtype=np.float32) - (side-1)/2
    for t in (axis[None, :, None, None], axis[None, None, :, None]):
        samples -= (samples * t).mean((1, 2), keepdims=True) * t / (t*t).mean()
    variance = float(np.mean(samples**2))
    if variance < 1e-14:
        return 0.0, None
    # Correlation length is the distance to 1/e of the zero-lag covariance.
    last = 1.0
    for i in range(1, side//2 + 1):
        across = np.mean(samples[:, :, :-i] * samples[:, :, i:])
        down = np.mean(samples[:, :-i] * samples[:, i:])
        corr = float(across + down) / (2 * variance)
        if corr < 1/math.e:
            length = i - 1 + (last - 1/math.e) / (last - corr)
            return math.sqrt(variance), length
        last = corr
    return math.sqrt(variance), None


def _vignette(luma):
    """Fit a cosine-fourth falloff to smooth, bright patches that reach the center and rim."""
    h, w = luma.shape
    if min(h, w) < 16 or luma.max() < 0.02:
        return None
    d = max(1, min(h, w) // 32)
    ny, nx = h // d, w // d
    cells = luma[:ny*d, :nx*d].reshape(ny, d, nx, d)
    means = cells.mean((1, 3))
    x = (np.arange(nx) + 0.5)*d - w/2
    y = (np.arange(ny) + 0.5)*d - h/2
    r2 = (x*x + y[:, None]**2) * 4 / ((w-1)**2 + (h-1)**2)
    smooth = (cells.std((1, 3)) < 0.04) & (means > 0.02)
    if not np.any(smooth & (r2 < 0.08)) or not np.any(smooth & (r2 > 0.8)):
        return None
    # A uniformly lit wall is still one region when the lens darkens its
    # corners. Rank the patches by brightness after allowing for that fall.
    center = np.median(means[smooth & (r2 < 0.08)])
    edge = np.median(means[smooth & (r2 > 0.8)])
    ratio = math.sqrt(center / edge)
    reach = np.median(r2[smooth & (r2 > 0.8)]) - ratio * np.median(r2[smooth & (r2 < 0.08)])
    k = max(0, ratio - 1) / max(0.1, reach)
    adjusted = means * (1 + k*r2)**2
    bright = smooth & (adjusted >= np.quantile(adjusted[smooth], 2/3) * 0.98)
    rim = bright & (r2 > 0.8)
    corners = [np.any(rim & (x*sx > 0) & (y[:, None]*sy > 0)) for sx in (-1, 1) for sy in (-1, 1)]
    if not np.any(bright & (r2 < 0.08)) or sum(corners) < 3:
        return None
    radius = r2[bright]
    level = 1 / np.sqrt(means[bright])
    slope, intercept = np.polyfit(radius, level, 1)
    if intercept <= 0 or np.std(level - radius*slope) > 0.08 * intercept:
        return None
    return 2 * math.log2(1 + max(0, slope / intercept))


def describe(picture) -> dict:
    """Measure an sRGB picture, as bytes or floats from 0 to 1.

    Luma and grain are display values. Hue keys give the first degree of
    each 30 degree interval in CIELAB, and values are shares of colored pixels.
    Lengths are in pixels of this picture. Missing measurements give None.
    """
    rgb = _rgb(picture)
    luma = rgb @ LUMA
    levels = np.percentile(luma, _PERCENTILES)
    result = {f"luma_p{p}": float(v) for p, v in zip(_PERCENTILES, levels)}
    result.update(below_002=float((luma < 0.02).mean()), above_098=float((luma > 0.98).mean()))
    result.update(_colors(rgb))
    blur = _blur(luma)
    rms, length = _grain(rgb, luma)
    result.update(blur_px=blur, rise_px=_rise(luma, blur), grain_rms=rms, grain_length_px=length,
                  vignette_stops=_vignette(luma))
    return result


# Working thresholds for ranking a difference in two pictures seen side by side.
# They are estimates for this comparison, not universal limits of vision.
_NOTICE = {"stops": 0.12, "Lab": 2.0, "percentage_points": 2.0, "blur_px": 0.18,
           "rise_px": 0.45, "grain_codes": 1.0, "grain_length_px": 0.35, "vignette_stops": 0.2}


def _compare(a, b):
    differences = {}
    for name, value in a.items():
        other = b[name]
        if other is None or value is None:
            continue
        delta = value - other
        if name.startswith("luma_"):
            unit = "stops"
            # Allow one code near black so comparing with pure black stays finite.
            delta = math.log2(finish.decode(max(value, 1/255)) / finish.decode(max(other, 1/255)))
        elif name.startswith(("hue_", "below_", "above_")):
            unit = "percentage_points"
            delta *= 100
        elif name == "grain_rms":
            unit = "grain_codes"
            delta *= 255
        elif name.endswith("_px") or name == "vignette_stops":
            unit = name
        else:
            unit = "Lab"
        differences[name] = {"difference": float(delta), "unit": "px" if unit.endswith("_px") else unit,
                             "notice": abs(float(delta)) / _NOTICE[unit]}
    worst = sorted(differences, key=lambda k: differences[k]["notice"], reverse=True)[:5]
    # A few clipped pixels or a hue on a bin boundary should not decide the fit.
    score = sum(math.log1p(item["notice"]**2) for item in differences.values())
    return {"picture": a, "reference": b, "differences": differences, "worst": worst, "score": score}


def compare(picture, reference) -> dict:
    """Both descriptions and picture minus reference, with the five most visible differences first in worst.

    The score is the sum of log(1 + squared difference in units of the
    threshold). Smaller is closer. Skip a difference if either reading is missing.
    """
    return _compare(describe(picture), describe(reference))


def _small(image):
    """Average the area of each output pixel, keeping the proportions of the picture."""
    h, w = image.shape[:2]
    if w <= 256:
        return image
    for axis, size in ((1, 256), (0, max(1, round(h * 256 / w)))):
        a = image.swapaxes(axis, 0)
        edges = np.linspace(0, len(a), size+1)
        whole = edges.astype(int)
        sums = np.empty((len(a)+1, *a.shape[1:]), np.float64)
        sums[0] = 0
        np.cumsum(a, axis=0, dtype=float, out=sums[1:])
        samples = sums[whole]
        samples[:-1] += a[whole[:-1]] * (edges[:-1]-whole[:-1])[:, None, None]
        image = (np.diff(samples, axis=0) * (size/len(a))).astype(np.float32).swapaxes(0, axis)
    return image


def fit(light, reference, base="natural"):
    """Return (look, comparison before, comparison after) from a search at up to 256 pixels wide.

    Change one control at a time, keeping a change only when it lowers the
    comparison score. Leave the framing, geometry and choice of film alone.
    """
    look = looks.resolve(base)
    small = _small(np.asarray(light, np.float32))
    target = describe(_small(_rgb(reference)))

    def trial():
        return _compare(describe(develop(small, look)), target)

    before = best = trial()
    if best["score"] == 0:
        return look, before, best
    film = look["film"]
    curve = film["curve"]
    # Each entry gives the setting, first step and useful range for this search.
    controls = [(look, "compensation", 0.5, -8, 8),
                (curve, "contrast", 0.16, 0.45, 1.9), (curve, "toe", 0.25, 0, 1),
                (curve, "shoulder", 0.25, 0, 1), (curve, "black", 0.025, 0, 0.1),
                (curve, "white", 0.025, 0.9, 1)]
    if look["monochrome"] is None:
        controls.extend([(film, "temperature", 12, -100, 100), (film, "tint", 0.04, -0.3, 0.3),
                         (film, "saturation", 0.15, 0, 2)])
        for key in ("shadows", "highlights"):
            film[key] = list(film[key])
            controls.extend((film[key], i, 0.022, -0.16, 0.16) for i in (0, 1))
    if target["blur_px"] is not None or target["rise_px"] is not None:
        controls.append((look["lens"], "softness", 2.5, 0, 16))
    controls.append((film, "grain", 0.012, 0, 0.08))
    for scale in (1, 0.5, 0.25, 0.125):
        for settings, key, step, low, high in controls:
            start = chosen = settings[key]
            for direction in (-1, 1):
                increment = direction * scale * step
                for count in range(1, 5):
                    value = max(low, min(high, start + count * increment))
                    if value == start or value == chosen:
                        break
                    settings[key] = value
                    candidate = trial()
                    if candidate["score"] >= best["score"]:
                        break
                    best, chosen = candidate, value
            settings[key] = chosen
    return look, before, best
