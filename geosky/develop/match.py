"""Measure two displayed pictures and fit a look by the differences between them.

The estimates of lens softness, grain and falloff assume there is suitable
detail in the picture. A smooth sky, a sharp edge or an evenly lit wall
can tell more about the camera than a whole field of grass.
"""

from __future__ import annotations

import math

import numpy as np

from . import develop, film, finish, lens, looks, meter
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


def _colors(rgb, luma):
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
    result["colored_share"] = float(mask.mean())
    hue = np.arctan2(b[mask], a[mask]) % (2 * np.pi)
    counts = np.histogram(hue, bins=12, range=(0, 2*np.pi))[0]
    for i, count in enumerate(counts):
        result[f"hue_{i*30:03}"] = int(count) / max(1, int(counts.sum()))
    result["chroma_spread"] = _spread(a, b)
    weights = _neutrals(luma.ravel(), a, b)
    casts = weights @ np.column_stack((a, b))
    for name, cast, w in zip(("shadow", "middle", "highlight"), casts, weights):
        for axis, value in zip("ab", cast):
            result[f"neutral_{name}_{axis}"] = float(value) if w.any() else None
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


def _rise(luma, blur, steep=False):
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
    if steep:
        # Need a real step, with most of the change in one direction.
        # A noisy patch and a picket fence both give misleadingly short rises.
        widths = widths[(span[valid] > 0.12) & (np.abs(np.diff(profile, axis=1)).sum(axis=1) < 1.65)]
        if len(widths) < 8:
            return None
    return float(np.percentile(widths[widths > 0], 20 if steep else 50)) if np.any(widths > 0) else None


def _residual(rgb, side, y, x):
    """Remove a sloping plane in each channel of the selected squares."""
    h, w = rgb.shape[:2]
    ny, nx = h // side, w // side
    samples = rgb[:ny*side, :nx*side].reshape(ny, side, nx, side, 3)[y, :, x]
    samples -= samples.mean((1, 2), keepdims=True, dtype=float)
    axis = np.arange(side, dtype=np.float32) - (side-1)/2
    for t in (axis[None, :, None, None], axis[None, None, :, None]):
        samples -= (samples * t).mean((1, 2), keepdims=True) * t / (t*t).mean()
    return samples


def _smooth_noise(rgb, luma):
    """Measure noise inside flat patches, leaving jumps between JPEG blocks out.

    Fit a plane inside each eight-pixel square (the DCT block in ISO/IEC
    10918-1). Require four neighboring squares with similar levels. Use
    the quieter end of the distribution in case some still contain detail.
    """
    h, w = luma.shape
    ny, nx = h // 8, w // 8
    if min(ny, nx) < 2:
        return None
    blocks = luma[:ny*8, :nx*8].reshape(ny, 8, nx, 8)
    level = blocks.mean((1, 3))
    small = blocks.reshape(ny, 2, 4, nx, 2, 4).mean((2, 5))
    flat = (level > 0.12) & (level < 0.95) & (small.std((1, 3)) < 0.012)
    # Require local support even when there are many isolated flat spots.
    windows = np.lib.stride_tricks.sliding_window_view
    keep = windows(flat, (2, 2)).all((2, 3)) & (np.ptp(windows(level, (2, 2)), axis=(2, 3)) < 0.035)
    y, x = np.nonzero(keep)
    if len(y) < max(4, 0.005 * nx * ny):
        return None
    samples = _residual(rgb, 8, y, x)
    # Three fitted coefficients cost three degrees of freedom.
    rms = np.sqrt((samples**2).mean((1, 2, 3)) * 64/61)
    # After resizing, a seam can run through a square. Check whether
    # half the power in the differences lies on one row or column.
    def seam(axis):
        power = np.mean(np.diff(samples, axis=axis)**2, axis=(3-axis, 3))
        return power.max(axis=1) > 0.5 * power.sum(axis=1)

    # A difference across and then down cancels either kind of step.
    # Four independent samples give twice the original RMS. Allow some
    # correlation, and leave coarse grain alone away from seams.
    suspect = seam(1) | seam(2)
    if suspect.any():
        diagonal = np.diff(np.diff(samples[suspect], axis=1), axis=2)
        detail = np.sqrt((diagonal**2).mean((1, 2, 3))) / 2
        rms[suspect] = np.minimum(rms[suspect], 1.5 * detail)
    # Limit texture to the median block RMS, or one code when a JPEG
    # has flattened most blocks. The cap costs about 4% on white noise.
    cap = max(1/255, np.median(rms))
    noise = math.sqrt(float(np.mean(np.minimum(rms, cap)**2))) * 1.04
    return noise if noise < 0.035 else None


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
    samples = _residual(rgb, side, y, x)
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
    The fit uses the neutral casts, chroma in common hues, rise of the steepest
    clean edges, RMS on smooth areas and falloff in the upper third.
    Lengths are in pixels of this picture. Missing measurements give None.
    """
    rgb = _rgb(picture)
    luma = rgb @ LUMA
    levels = np.percentile(luma, _PERCENTILES)
    result = {f"luma_p{p}": float(v) for p, v in zip(_PERCENTILES, levels)}
    result.update(below_002=float((luma < 0.02).mean()), above_098=float((luma > 0.98).mean()))
    result.update(_colors(rgb, luma))
    blur = _blur(luma)
    rms, length = _grain(rgb, luma)
    result.update(blur_px=blur, rise_px=_rise(luma, blur), grain_rms=rms, grain_length_px=length,
                  vignette_stops=_vignette(luma), steep_px=_rise(luma, None, steep=True),
                  smooth_rms=_smooth_noise(rgb, luma), upper_stops=_upper_fall(luma))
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
        elif name.startswith(("hue_", "below_", "above_")) or name == "colored_share":
            unit = "percentage_points"
            delta *= 100
        elif name in ("grain_rms", "smooth_rms"):
            unit = "grain_codes"
            delta *= 255
        elif name == "upper_stops":
            unit = "stops"
        elif name == "steep_px":
            unit = "rise_px"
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


def _resize(image, width):
    """Average the area of each output pixel, keeping the proportions of the picture."""
    h, w = image.shape[:2]
    if w <= width:
        return image
    for axis, size in ((1, width), (0, max(1, round(h * width / w)))):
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


def _upper_fall(luma):
    """Estimate horizontal falloff from smooth rows high in the picture.

    Allow the sky to get brighter toward the horizon. Compare the left
    and right sides separately, so a cloud on one side cannot set the lens.
    """
    h, w = luma.shape
    if min(h, w) < 64:
        return None
    d = max(4, w // 48)
    rows, cols = (h // 3) // d, w // d
    if rows < 2:
        return None
    cells = luma[:rows*d, :cols*d].reshape(rows, d, cols, d)
    level = cells.mean((1, 3))
    smooth = (cells.std((1, 3)) < 0.03) & (level > 0.25) & (level < 0.95)
    x = (np.arange(cols) + 0.5) * 2*d / w - 1
    falls = []
    for values, keep in zip(level, smooth):
        center = keep & (abs(x) < 0.35)
        left, right = keep & (x < -0.7), keep & (x > 0.7)
        if min(center.sum(), left.sum(), right.sum()) < 2:
            continue
        stops = np.log2(finish.decode(np.maximum(values, 0.01)))
        if abs(np.median(stops[left]) - np.median(stops[right])) > 0.25:
            continue
        rim = left | right
        loss = np.median(stops[center]) - np.median(stops[rim])
        falls.append(loss * (1 + (h/w)**2) / (np.median(x[rim]**2) - np.median(x[center]**2)))
    if len(falls) < 2 or np.std(falls) > 0.18:
        return None
    return float(np.median(falls))


def _spread(a, b):
    """RMS radius about the median color. Limit the influence of rare, vivid colors."""
    radius = np.hypot(a - np.median(a), b - np.median(b))
    return math.sqrt(float(np.mean(np.minimum(radius, np.percentile(radius, 85))**2)))


def _neutrals(y, a, b):
    """Weights of nearly gray pixels at three brightnesses. Keep the weights fixed while adjusting color."""
    weight = 1 / (1 + (np.hypot(a, b)/14)**8)
    bands = [(0.08, 0.32), (0.32, 0.55), (0.55, 0.93)]
    result = []
    for low, high in bands:
        w = weight * ((y >= low) & (y < high))
        # A whole field of one color must not pass as gray on area alone.
        if np.count_nonzero(w > 0.25) < max(8, len(y)*0.004):
            result.append(np.zeros_like(w))
            continue
        # A cluster of similar grays is better evidence than the same number
        # of unrelated colors. Downweight outliers around its estimated cast.
        centered = w / w.sum()
        for _ in range(2):
            distance = (a - centered @ a)**2 + (b - centered @ b)**2
            centered = w / (1 + distance / 16)
            centered /= centered.sum()
        result.append(centered)
    return np.array(result)


def compare(picture, reference) -> dict:
    """Measure both pictures at the smaller width. Differences are picture minus reference.

    The score is the sum of log(1 + squared difference in units of the
    threshold). Smaller is closer. Skip a difference if either reading is missing.
    """
    width = min(picture.shape[1], reference.shape[1])
    a = _resize(_rgb(picture), width)
    b = _resize(_rgb(reference), width)
    report = _compare(describe(a), describe(b))
    report["likely_limits"] = _forecast(report, a, b)
    return {"width": width, **report}


def _forecast(report, picture, reference):
    """Estimate likely limits from two prints, assuming the first used natural.

    Run the tone test on a sample of the print through the inverse neutral
    curve. Clipping and color make this less certain than having the EXR.
    """
    if report["score"] == 0:
        return []
    estimate = looks.resolve()
    curve = estimate["film"]["curve"]
    stops = np.linspace(-curve["latitude_low"], curve["latitude_high"], 257)
    ramp = np.repeat((0.18 * 2**stops)[:, None], 3, axis=1)
    signal = finish.encode(film.respond(ramp, curve))[:, 0]
    step = max(1, picture.shape[1] // 256)
    sample = picture[::step, ::step]
    light = np.interp(sample @ LUMA, signal, ramp[:, 0])
    _tone(np.repeat(light[..., None], 3, axis=2), sample, reference[::step, ::step], estimate)
    _saturation(picture, reference, estimate["film"])
    a, b = report["picture"], report["reference"]
    result = _limits(estimate, looks.resolve())
    if "upper_stops" in report["differences"]:
        delta = b["upper_stops"] - a["upper_stops"]
        low, high, _ = _RANGES["vignette"]
        if not low < estimate["lens"]["vignette"] + delta < high:
            result.append("lens.vignette")
    if "smooth_rms" in report["differences"]:
        if b["smooth_rms"]**2 - a["smooth_rms"]**2 > _RANGES["grain"][1]**2:
            result.append("film.grain")
    return result


def _hue_difference(a, b):
    """Flag a dominant excess of one color, measured as a share of the whole picture."""
    names = ("rose", "red", "orange", "yellow", "green", "blue-green",
             "cyan", "sky blue", "blue", "violet", "purple", "magenta")

    def shares(stats):
        return np.array([stats[f"hue_{i*30:03}"] for i in range(12)]) * stats["colored_share"]

    left, right = shares(a), shares(b)
    for more, less, first, second in ((left, right, "render", "reference"), (right, left, "reference", "render")):
        # Check the wider color family too. A small shift across 90 degrees
        # moves a field of dry grass between orange and yellow.
        delta = (more - less).reshape(6, 2)
        excess = np.maximum(delta.sum(axis=1), 0)
        group = np.argmax(excess)
        i = 2*group + np.argmax(delta[group])
        if excess[group] < max(0.04, 0.5 * excess.sum()) or more[i] < 1.5 * less[i]:
            continue
        if less[i] < 0.005:
            return f"The {first} has {more[i]:.0%} {names[i]} and the {second} has almost none. Check the scene."
        return (f"The {first} has {more[i]/less[i]:.1f} times the {second}'s share of {names[i]}. "
                "A look cannot mend that. Check the scene.")
    return None


def summary(report):
    """Five findings and an estimate of which settings a fit might exhaust."""
    differences = report["differences"]
    lines = []

    def add(name, subject, unit, less, more):
        if name not in differences:
            return
        item = differences[name]
        change = item["difference"]
        if abs(change) < 0.005:
            line = f"{subject} match the reference."
        else:
            line = f"{subject} are {abs(change):.2f} {unit} {less if change < 0 else more} than the reference."
        lines.append((item["notice"], line))

    for key, subject in (("luma_p5", "Shadows"), ("luma_p50", "Midtones"), ("luma_p95", "Highlights")):
        add(key, subject, "stops", "darker", "brighter")
    add("chroma_spread", "Colors", "Lab units", "less varied", "more varied")
    add("steep_px", "The sharpest edges", "pixels", "narrower", "wider")
    add("smooth_rms", "Smooth areas", "codes RMS", "quieter", "noisier")
    add("upper_stops", "Upper corners", "stops", "less shaded", "more shaded")

    # An approximate mired equivalent, assuming the neutral cast is white
    # balance alone. Measure the sensitivity of our own gray card.
    gray = np.full((1, 3), 0.18)
    step = _lab(finish.encode(film.white_balance(gray, 10)))[2][0] / 10
    casts = [item["difference"] for key, item in differences.items() if key.startswith("neutral_") and key.endswith("_b")]
    if casts:
        shift = float(np.median(casts))
        mired = round(abs(shift / step))
        line = "Neutral colors match the reference in warmth."
        if mired:
            line = f"The reference looks {'warmer' if shift < 0 else 'cooler'} by about {mired} mired on near-neutral colors."
        lines.append((abs(shift) / _NOTICE["Lab"], line))
    else:
        lines.append((0, "There are too few near-neutral colors to judge white balance."))
    lines.sort(key=lambda pair: -pair[0])
    findings = []
    hue = _hue_difference(report["picture"], report["reference"])
    if hue:
        findings.append(hue)
    if "smooth_rms" not in differences:
        findings.append("There is too little smooth area in one or both pictures to fit grain.")
    findings.extend(line for _, line in lines)
    if "limits" in report:
        limits = report["limits"]
        forecast = f"The fit reached the limit for {', '.join(limits)}." if limits else "No setting reached its limit."
    else:
        limits = report.get("likely_limits", [])
        forecast = (f"A fit from natural may reach the limit for {', '.join(limits)}." if limits
                    else "No obvious limit is likely in a fit from natural.")
    return "\n".join([*findings[:5], forecast])


# Search limits and the size of a change that needs good evidence. These
# are fitting choices. Allow the three stops seen under trees and another
# stop either way. Contrast and print levels bracket the seven looks
# (Cineon grayscale and the 2383 curves discussed in looks.py). Toe and
# shoulder have the full domain of film._bend. There is no physical cutoff
# at the old saturation limits. Allow halving or doubling the color, with
# a preference for the starting stock. Temperature covers daylight to
# shade, the split tones twice the largest cast in the field studies.
# Allow a little more than the clear sky study's 22.8 degrees either way.
# The 2K softness range covers the ITU 5274 print and digital MTF estimates
# in looks.py. Grain is display RMS up to a little beyond our fast negative.
# Falloff covers the Spectrum 50 mm tests from stopped down through T2.8.
# Scatter covers the old lens estimate in looks.py (3 to 6 percent).
#                                      low    high    pull
_RANGES = {
    "compensation":                  (-4.0,    4.0,    1.6),
    "contrast":                      (0.8,     1.3,    0.11),
    "toe":                           (0.0,     1.0,    0.22),
    "shoulder":                      (0.0,     1.0,    0.22),
    "black":                         (0.0,     0.06,   0.02),
    "white":                         (0.93,    1.0,    0.025),
    "temperature":                   (-65,     65,     35),
    "tint":                          (-0.08,   0.08,   0.035),
    "shadows":                       (-0.06,   0.06,   0.03),
    "highlights":                    (-0.06,   0.06,   0.03),
    "blue_hue":                      (-30,     30,     15),
    "saturation":                    (0.5,     2.0,    0.23),
    "softness":                      (0.0,     1.2,    0.45),
    "grain":                         (0.0,     0.025,  0.014),
    "vignette":                      (0.0,     1.2,    0.4),
    "glare":                         (0.0,     0.06,   0.02),
}


def _search(controls, loss):
    """Coordinate descent with a quadratic cost for moving from the starting look."""
    for scale in (1, 0.5, 0.25, 0.125, 0.0625, 0.03125):
        for node, key, name, start in controls:
            low, high, pull = _RANGES[name]
            here = node[key]
            chosen = here
            best = loss() + ((here - start)/pull)**2
            for direction in (-1, 1):
                value = here
                while True:
                    step = max(low, min(high, value + direction * scale * pull))
                    if step == value:
                        break
                    node[key] = step
                    cost = loss() + ((step - start)/pull)**2
                    if cost >= best:
                        break
                    best, chosen, value = cost, step, step
            node[key] = chosen


def _divide(luma):
    """Find two well separated populations, such as dark trees and open sky.

    Return the percentile between them only if the two means account for
    at least four fifths of the variation. A smooth ramp fails this test.
    """
    counts = np.histogram(luma, bins=256, range=(0, 1))[0]
    x = np.arange(256)
    weight = counts / luma.size
    fraction = np.cumsum(weight)
    center = x @ weight
    moment = np.cumsum((x - center) * weight)
    between = moment**2 / np.maximum(1e-8, fraction * (1 - fraction))
    split = np.argmax(between)
    if 0.15 < fraction[split] < 0.85 and between[split] > 0.8 * ((x-center)**2 @ weight):
        return 100 * fraction[split]
    return None


def _tone(light, picture, reference, look):
    """Fit a neutral ramp through the luma percentiles, giving sparse intervals less say."""
    a, b = picture @ LUMA, reference @ LUMA
    left, right = _divide(a), _divide(b)
    # Keep ranks across the whole frame even when there are two groups.
    # A dark interior may have only a few percent of useful highlights.
    p = q = np.r_[np.arange(2, 99, 4), 5, 25, 75, 93, 95, 97, 99]
    if left and right:
        # Match within each group, so that the amount of sky can differ.
        def ranks(split):
            t = np.array([0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95])
            return np.r_[split*t, split + (100-split)*t]
        p, q = np.r_[p, ranks(left)], np.r_[q, ranks(right)]

    def levels(luma, ranks):
        low, mid, high = np.percentile(luma, [np.maximum(0, ranks-2), ranks, np.minimum(100, ranks+2)])
        return mid, high - low

    source, gaps = levels(a, p)
    target, other = levels(b, q)
    # Start the exposure on the steeper part of the curve. Once it is
    # in place a code in the shadows counts as much as one in the middle.
    tolerance = 0.022 + 0.035 * (gaps + other)
    scale = tolerance / np.clip(target / 0.24, 0.25, 1)
    # Anchor the response to what the full render actually gave. Only
    # changes to the curve and exposure need evaluating during the search.
    curve = look["film"]["curve"]
    ramp = np.percentile(light @ LUMA, p)[:, None] * np.ones(3)
    start = look["compensation"]

    def response():
        stops = look["compensation"] - start
        return finish.encode(film.respond(ramp * 2**stops, curve))[:, 0]

    initial = response()

    def loss():
        error = (source + response() - initial - target) / scale
        return float((2 * (np.sqrt(1 + error**2) - 1)).sum())

    controls = [(look, "compensation", "compensation", start)]
    _search(controls, loss)
    scale = tolerance
    controls += [(curve, k, k, curve[k]) for k in ("contrast", "toe", "shoulder", "black", "white")]
    _search(controls, loss)


def _shadows(light, luma, reference, curve, start):
    """Check the foot of the curve on the developed picture, including color and resizing.

    Black sets the floor, the toe the rise out of it. Leave contrast and
    exposure where the whole distribution put them. Work in display codes
    since a ratio of two nearly black values says little about the print.
    """
    ranks = np.r_[2, np.arange(5, 76, 5)]
    target = np.percentile(reference @ LUMA, ranks)
    measured = np.percentile(luma, ranks)
    ramp = np.repeat(np.percentile(light @ LUMA, ranks)[:, None], 3, axis=1)

    def response():
        return finish.encode(film.respond(ramp, curve))[:, 0]

    initial = response()

    def loss():
        error = (measured + response() - initial - target) * 255 / 2
        return float((2 * (np.sqrt(1 + error**2) - 1)).sum())

    _search([(curve, k, k, start[k]) for k in ("black", "toe")], loss)


def _smooth_ends(rgb):
    """Find broad, evenly colored areas in the darkest and brightest fifths.

    Keep cream and cool colors. Reject clipped pixels, vivid objects and
    isolated patches. Judge agreement by color differences so a gradient
    in the brightness of a sky need not break it into separate regions.
    """
    h, w = rgb.shape[:2]
    rows, cols = h // 4, w // 4
    if min(rows, cols) < 2:
        return {}
    cells = rgb[:4*rows, :4*cols].reshape(rows, 4, cols, 4, 3)
    means = cells.mean((1, 3))
    y = means @ LUMA
    low, high = np.percentile(y, (20, 80))
    smooth = (cells.std((1, 3)).max(axis=2) < 0.025) & (np.ptp(means, axis=2) < 0.18)
    smooth &= (means.min(axis=2) > 0.015) & (means.max(axis=2) < 0.985)
    cast = means - y[..., None]
    result = {}
    for i, tail in ((0, y <= min(0.33, low + 0.01)), (2, y >= max(0.63, high - 0.01))):
        keep = smooth & tail
        if not keep.any():
            continue
        center = np.median(cast[keep], axis=0)
        keep &= np.ptp(cast - center, axis=2) < 0.025
        if keep.sum() < max(8, 0.03 * y.size):
            continue
        row, col = np.nonzero(keep)
        if max(np.ptp(row)/rows, np.ptp(col)/cols) < 0.4:
            continue
        result[i] = np.median(means[keep], axis=0), row, col
    return result


def _balance(light, reference, look):
    """Use neutral colors for the illuminant and broad casts for split tones."""
    settings = look["film"]

    def sample(rgb):
        # Only color needs this sample. Edges are measured at the common width.
        flat = rgb.reshape(-1, 3)
        return flat[np.linspace(0, len(flat)-1, min(len(flat), 24000), dtype=int)]

    stock = {**settings, "grain": 0, "halation": 0}
    small = _resize(light, 256)
    source_ends = _smooth_ends(film.apply(small, stock))
    target_ends = _smooth_ends(_resize(reference, 256))
    light, target = sample(light), sample(reference)
    image = film.apply(light, stock)
    _, a, b = _lab(image)
    _, ref_a, ref_b = _lab(target)
    source_weights = _neutrals(image @ LUMA, a, b)
    target_weights = _neutrals(target @ LUMA, ref_a, ref_b)
    valid = source_weights.any(axis=1) & target_weights.any(axis=1)
    # Even a pale object can pass for a neutral. Ignore an end band
    # if its weight is concentrated on less than 2% of either picture.
    for weights in (source_weights, target_weights):
        for i in (0, 2):
            if weights[i] @ weights[i] > 1 / (0.02 * weights.shape[1]):
                valid[i] = False
    desired = target_weights @ np.column_stack((ref_a, ref_b))
    current = source_weights @ np.column_stack((a, b))
    patches = source_weights @ light
    split = np.zeros(3, dtype=bool)
    for i in source_ends.keys() & target_ends.keys():
        source, row, col = source_ends[i]
        goal = target_ends[i][0]
        # A small uniform difference can still be ordinary white balance.
        # A stronger cast confined to one end should not tint the whole
        # picture just because there was no gray card in the middle.
        if np.ptp(source - goal) < 0.025 and valid[i]:
            continue
        _, aa, bb = _lab(np.stack((source, goal)))
        here, there = np.column_stack((aa, bb))
        # If the same shift runs through the middle, let white balance
        # account for it before fitting any remaining split tone.
        residual = (there - here) - (desired[1] - current[1])
        if valid[i] and valid[1] and np.linalg.norm(residual) < _NOTICE["Lab"]:
            continue
        current[i], desired[i] = here, there
        patches[i] = np.median(small[4*row + 2, 4*col + 2], axis=0)
        valid[i] = True
        split[i] = True
    if valid.any():
        smooth = split[valid]
        current, desired, patches = current[valid], desired[valid], patches[valid]
        # Follow a representative swatch in each band. Reselecting the
        # grayest pixels at every step would conceal a change in the cast.
        def response():
            rgb = film.apply(patches, {**settings, "grain": 0, "halation": 0})
            return np.column_stack(_lab(rgb)[1:])

        initial = response()

        def loss():
            error = (current + response() - initial - desired) / 0.75
            # The smooth patches have already passed a color agreement
            # test. A large cast there is evidence, even several Lab units out.
            return float(np.where(smooth[:, None], error**2, np.log1p(error**2)).sum())

        tones = []
        for band, key in ((0, "shadows"), (2, "highlights")):
            if split[band] or (valid[1] and valid[band]):
                settings[key] = list(settings[key])
                tones.extend((settings[key], i, key, settings[key][i]) for i in (0, 1))
        controls = []
        if np.any(valid & ~split):
            # Give an obvious cast a chance to move locally before the
            # global gains can pull the middle gray away from its target.
            if split.any():
                _search(tones, loss)
            controls = [(settings, k, k, settings[k]) for k in ("temperature", "tint")]
        controls.extend(tones)
        _search(controls, loss)
        # Saturation changes the cast too. Keep the original patches
        # and the original cost of moving away from the starting look.
        return lambda: _search(controls, loss)


def _sky(rgb):
    """Find a substantial patch of clear blue in the upper half."""
    top = rgb[:len(rgb)//2]
    r, g, b = np.moveaxis(top, -1, 0)
    blue = (b > g + 0.055) & (b > r + 0.06) & (g > 0.25) & (r < g + 0.08) & (b < 0.98)
    # Isolated blue flecks among leaves give no evidence of a sky.
    if min(blue.shape) < 4:
        return None
    blocks = np.lib.stride_tricks.sliding_window_view(blue, (4, 4))[::4, ::4]
    if blocks.all((2, 3)).sum() < max(4, 0.025 * blue.size / 16):
        return None
    return blue


def _blue(light, reference, settings):
    """Follow the direction of the blue, independent of its strength."""
    target = _sky(reference)
    if target is None:
        return
    stock = {**settings, "grain": 0, "halation": 0}
    top = light[:len(light)//2]
    source = _sky(film.apply(light, stock))
    if source is None:
        return
    patch = np.median(top[source], axis=0, keepdims=True)

    def direction(rgb):
        r, g, b = rgb.T
        return np.arctan2(g - r, b - g)

    desired = np.median(direction(reference[:len(reference)//2][target]))

    def loss():
        stock["blue_hue"] = settings["blue_hue"]
        angle = direction(film.apply(patch, stock))[0]
        return float(((angle - desired) / 0.06)**2)

    _search([(settings, "blue_hue", "blue_hue", settings["blue_hue"])], loss)


def _bands(rgb):
    """Area and strong chroma in each hue band, ignoring nearly gray pixels."""
    _, a, b = _lab(_resize(rgb, 256))
    chroma = np.hypot(a, b)
    hue = (np.degrees(np.arctan2(b, a)) % 360 // 30).astype(int)
    result = {}
    for i in range(12):
        values = chroma[(hue == i) & (chroma > 5)]
        if len(values) >= max(16, 0.002 * len(a)):
            result[i] = (len(values) / len(a), float(np.percentile(values, 96)))
    return result


def _shared_chroma(picture, reference):
    """Compare like hues at a scale where JPEG color subsampling matters little."""
    a, b = _bands(picture), _bands(reference)
    ratios, weights = [], []
    for i in a.keys() & b.keys():
        area, chroma = a[i]
        other, goal = b[i]
        if min(chroma, goal) < 9:
            continue
        ratios.append(goal / chroma)
        weights.append(math.sqrt(area * other))
    return np.array(ratios), weights


def _saturation(picture, reference, settings):
    ratios, weights = _shared_chroma(picture, reference)
    start = settings["saturation"]
    if not weights or not start:
        return
    # Poor agreement across hues is evidence of different subjects.
    scatter = np.average((ratios - np.average(ratios, weights=weights))**2, weights=weights)

    def loss():
        error = (settings["saturation"] / start - ratios) / 0.2
        return float(np.average(12 * (np.sqrt(1 + error**2) - 1), weights=weights) / (1 + 20*scatter))

    _search([(settings, "saturation", "saturation", start)], loss)


def _veil(rgb):
    """How far is the dark floor raised close to a bright patch?

    Follow the darker quarter of smooth pixels, leaving a gap around
    the patch so that edge blur and JPEG ringing do not count as glare.
    """
    y = rgb @ LUMA
    h, w = y.shape
    bright = y > 0.8
    if min(h, w) < 32 or bright.sum() < 12:
        return None
    dy, dx = np.gradient(y)
    dark = (np.hypot(dx, dy) < 0.025) & (y < 0.4)

    def within(radius):
        n = max(2, round(radius * w))
        mask = bright
        for axis in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (n, n)
            mask = np.lib.stride_tricks.sliding_window_view(np.pad(mask, pad), 2*n+1, axis).any(-1)
        return mask

    near = y[dark & ~within(0.01) & within(0.04)]
    far = y[dark & ~within(0.12)]
    if min(len(near), len(far)) < max(32, y.size * 0.003):
        return None
    low, mid = np.percentile(near, [25, 50])
    base, distant = np.percentile(far, [25, 50])
    if max(mid-low, distant-base) > 0.05:
        return None
    return float(low - base)


def _glare(light, reference, look):
    """Increase scatter only if a trial veil explains a clear lift around lights."""
    optics = look["lens"]
    start = optics["glare"]
    high = _RANGES["glare"][1]
    if start >= high or optics["spread"] <= 0:
        return
    goal = _veil(_resize(reference, 320))
    if goal is None or goal < 0.025:
        return
    scene = _resize(light, 320)
    stock = {**look["film"], "grain": 0}

    def floor(image):
        return _veil(film.apply(image, stock, monochrome_filter=look["monochrome"]))

    here = floor(scene)
    if here is None or goal - here < 0.02:
        return
    trial = floor(lens.glare(scene, high - start, optics["spread"]))
    if trial is None or trial - here < max(0.015, 0.6 * (goal - here)):
        return

    def loss():
        predicted = here + (trial - here) * (optics["glare"] - start) / (high - start)
        return ((predicted - goal) / 0.01)**2

    _search([(optics, "glare", "glare", start)], loss)


_NO_GRAIN = "Grain stayed at the starting value because there was too little smooth area in one or both pictures."


def _grain_gain(width, native, crop, stock):
    """Measure how much of the native grain survives the actual area average."""
    if width == crop:
        return 1.0
    patch = np.full((64, native, 3), 0.46, np.float32)
    noisy = film.grain(patch, 0.02, stock["grain_size"], color=stock["grain_color"])
    small = _resize(noisy[:, :crop], width)
    return float(small.std()) / 0.02


def _optics(a, b, width, render_width, crop_width, reference_width, look, notes):
    """Infer changes in the optics only from detail visible in both pictures."""
    optics, stock = look["lens"], look["film"]

    def move(node, key, change, uncertainty):
        low, high, pull = _RANGES[key]
        weight = pull**2 / (pull**2 + uncertainty**2)
        node[key] = float(np.clip(node[key] + weight * change, low, high))

    if a["steep_px"] is not None and b["steep_px"] is not None:
        # A Gaussian step rises from 10 to 90 percent in 2.563 sigma
        # (the two normal quantiles). Independent blur variances add.
        ratio = crop_width / width
        change = (b["steep_px"]**2 - a["steep_px"]**2) * (ratio/2.563)**2
        original = optics["softness"] * render_width / 2048
        sigma = math.sqrt(max(0, original**2 + change))
        move(optics, "softness", (sigma-original)*2048/render_width, 0.13*ratio*2048/render_width)

    if a["smooth_rms"] is None or b["smooth_rms"] is None:
        notes.append(_NO_GRAIN)
    else:
        # Compare at the common width, then put both readings back in
        # native RMS units. Either picture can have been reduced. Assume
        # the same grain size for the unknown stock as for the render.
        left = _grain_gain(width, render_width, crop_width, stock)
        right = _grain_gain(width, reference_width, reference_width, stock)
        gain = min(left, right)
        if gain > 0.05:
            # Give the native estimate three times the weight of matching
            # the displayed noise exactly. The latter alone amplifies
            # small errors without bound when the render is large.
            native = (b["smooth_rms"]/right)**2 - (a["smooth_rms"]/left)**2
            displayed = (b["smooth_rms"]**2 - a["smooth_rms"]**2) / left**2
            variance = 0.75 * native + 0.25 * displayed
            # Below about one code the difference is as likely to be
            # dither or JPEG quantization as grain.
            confidence = abs(variance) / (abs(variance) + (1/255)**2)
            amount = math.sqrt(max(0, stock["grain"]**2 + confidence * variance))
            move(stock, "grain", amount - stock["grain"], 0.004 / gain)
        else:
            notes.append("Grain stayed at the starting value because resizing removed too much detail.")

    if a["upper_stops"] is not None and b["upper_stops"] is not None:
        old = optics["vignette"]
        change = b["upper_stops"] - a["upper_stops"]
        if abs(change) < 0.12:
            return
        move(optics, "vignette", change, 0.25)
        # Hold the exposure fitted above. The mean squared distance to
        # the center of a rectangle is one third of that at the corner.
        low, high, _ = _RANGES["compensation"]
        correction = (optics["vignette"] - old) / 3
        look["compensation"] = float(np.clip(look["compensation"] + correction, low, high))


def _limits(look, base):
    result = []
    for path, node, start in (("", look, base), ("lens.", look["lens"], base["lens"]),
                              ("film.", look["film"], base["film"]),
                              ("film.curve.", look["film"]["curve"], base["film"]["curve"])):
        for key in node.keys() & _RANGES.keys():
            values = node[key] if isinstance(node[key], (list, tuple)) else [node[key]]
            for i, value in enumerate(values):
                part = f".{i}" if len(values) > 1 else ""
                old = start[key][i] if part else start[key]
                if value != old and value in _RANGES[key][:2]:
                    result.append(path + key + part)
    return sorted(result)


def fit(light, reference, base="natural"):
    """Return a look and the comparisons before and after, including any limits hit.

    Fit tone, neutral colors, common hues, then edge width, noise and upper
    falloff. Always score actual developed pictures at the smaller width.
    """
    start = looks.resolve(base)
    look = looks.resolve(start)
    light = np.asarray(light, np.float32)
    exposure = meter.average(light) if look["exposure"] == "meter" else look["exposure"]
    incident = lens.apply(light * 2.0**(exposure + look["compensation"]), look["lens"])
    image = film.apply(incident, look["film"], monochrome_filter=look["monochrome"])
    source = finish.to_bytes(finish.crop(image, look["aspect"]))
    width = min(source.shape[1], reference.shape[1])
    target = _resize(_rgb(reference), width)
    picture = _resize(_rgb(source), width)
    reference_stats = describe(target)
    before = {"width": width, **_compare(describe(picture), reference_stats)}
    if before["score"] == 0:
        notes = [] if "smooth_rms" in before["differences"] else [_NO_GRAIN]
        return start, before, {**before, "limits": [], "notes": notes}

    scene = _resize(finish.crop(incident, look["aspect"]), width)
    _glare(scene, target, look)
    if look["lens"]["glare"] != start["lens"]["glare"]:
        # Fit the tone distribution with the new veil already in place.
        # Otherwise exposure and the toe both try to lift the same shadows.
        incident = lens.apply(light * 2.0**(exposure + look["compensation"]), look["lens"])
        scene = _resize(finish.crop(incident, look["aspect"]), width)
        image = film.apply(incident, look["film"], monochrome_filter=look["monochrome"])
        picture = _resize(finish.crop(image, look["aspect"]), width)
    _tone(scene, picture, target, look)
    scale = 2**(look["compensation"] - start["compensation"])
    settings = look["film"]
    if look["monochrome"] is None:
        refine = _balance(scene * scale, target, look)
        _blue(scene * scale, target, settings)
    # Judge color and noise at the fitted exposure. In particular, a
    # dark sky may have been too close to black to measure in the first pass.
    graded = film.apply(incident * scale, settings, monochrome_filter=look["monochrome"])
    graded = _resize(_rgb(finish.to_bytes(finish.crop(graded, look["aspect"]))), width)
    if look["monochrome"] is None:
        _saturation(graded, target, settings)
        if refine and settings["saturation"] != start["film"]["saturation"]:
            refine()
    y = graded @ LUMA
    if reference_stats["luma_p25"] < 0.08:
        _shadows(scene * scale, y, target, settings["curve"], start["film"]["curve"])
    detail = dict(steep_px=_rise(y, None, steep=True), smooth_rms=_smooth_noise(graded, y),
                  upper_stops=_upper_fall(y))
    notes = []
    _optics(detail, reference_stats, width, light.shape[1], source.shape[1], reference.shape[1], look, notes)
    result = _resize(_rgb(develop(light, look)), width)
    after = {"width": width, **_compare(describe(result), reference_stats)}
    if after["score"] >= before["score"]:
        return start, before, {**before, "limits": [], "notes": notes}
    after["limits"] = _limits(look, start)
    after["notes"] = notes
    return look, before, after
