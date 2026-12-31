"""Wind waves on open water: how high, how steep and how they move. NumPy only.

The surface is a sum of many plain waves. Each keeps its own direction and height and runs at the speed that its length gives
it, so the surface at any moment follows from the seed and the time alone: nothing is carried from one picture to the
next, and two moments close together look nearly alike.

*How high* the waves of each length are follows from the wind and the open water it has blown over (``fetch``), by the
spectrum measured in the JONSWAP experiment (K. Hasselmann and others, "Measurements of wind-wave growth and swell decay",
Deutsche Hydrographische Zeitschrift, 1973). *How steep* the surface is in all is known from photographs of the
sun's glitter (C. Cox and W. Munk, "Measurement of the roughness of the sea surface from photographs of the sun's glitter",
Journal of the Optical Society of America 44, 1954), and the short waves are brought to that. *The surface* is
summed with Fourier transforms on square patches that repeat (J. Tessendorf, "Simulating ocean water", SIGGRAPH course notes,
2001). A few patches of very different size, turned against each other, carry the long and the short waves, so that the
repetition does not show. Points are drawn together at the crests, as they are in real waves (F. J. Gerstner, 1804).

The sizes of the patches are fixed and the random numbers do not depend on the wind. A wind that rises or turns from
picture to picture therefore changes the waves a little at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRAVITY = 9.81
TENSION = 7.3e-5                      # surface tension of water over its density
CELLS = 512                           # points along a patch
PATCHES = (640.0, 118.0, 21.7, 4.0)   # meters along each patch, longest waves first
TURNS = (0.21, -0.46, 0.83, -1.12)    # radians by which each patch is turned
SHORTEST_CELLS = 4.0                  # a patch carries waves down to this many of its points
SMALLEST = 550.0                      # radians per meter: shorter waves are stilled by the water's own stickiness
CURVE_GAIN = 0.25                     # how strongly a curved surface gathers light below it: 1 - 1 / 1.333


def pace(k, depth=np.inf):
    """Radians a second at which a wave of ``k`` radians per meter rises and falls in water ``depth`` meters deep."""
    k = np.asarray(k, np.float64)
    shallow = 1.0 if np.isscalar(depth) and np.isinf(depth) else np.tanh(np.minimum(k * depth, 50.0))
    return np.sqrt((GRAVITY * k + TENSION * k ** 3) * shallow)


def steepness(wind: float) -> float:
    """Mean square slope of open water in a ``wind`` of so many meters a second, after Cox and Munk. Air slower than about a
    meter a second leaves water smooth."""
    rise = np.clip((wind - 0.5) / 2.5, 0.0, 1.0)
    return float((0.003 + 0.00512 * wind) * rise * rise * (3.0 - 2.0 * rise))


def spectrum(k, wind: float, fetch: float):
    """Variance of the height per radian per meter, over all directions, that the ``wind`` has raised over ``fetch`` meters."""
    k = np.maximum(np.asarray(k, np.float64), 1e-9)
    if wind <= 0.05:
        return np.zeros_like(k)
    peak = max(22.0 * (GRAVITY ** 2 / (wind * fetch)) ** (1.0 / 3.0), 0.855 * GRAVITY / wind)
    strength = max(0.076 * (wind ** 2 / (fetch * GRAVITY)) ** 0.22, 0.0081)
    w = np.sqrt(GRAVITY * k)
    narrow = np.where(w < peak, 0.07, 0.09)
    crest = 3.3 ** np.exp(-((w / peak - 1.0) ** 2) / (2.0 * narrow ** 2))
    return 0.5 * strength * k ** -3 * np.exp(-1.25 * (peak / w) ** 4) * crest * np.exp(-((k / SMALLEST) ** 2))


@dataclass
class Sea:
    """The state of the water: what raises its waves. ``wind_toward`` and ``swell_toward`` are compass bearings the waves run to."""

    wind: float = 4.0                 # meters a second, ten meters up
    wind_toward: float = 90.0
    fetch: float = 2000.0             # meters of open water upwind
    swell: float = 0.0                # height in meters of waves that come from far away
    swell_toward: float = 180.0
    swell_period: float = 9.0         # seconds
    spread: float = 1.0               # above 1 for waves that come from more sides
    chop: float = 0.9                 # how far crests are drawn together: 0 round, 1 sharp

    def variance(self, k, bearing):
        """Variance of the height per unit of wave number space, for waves of ``k`` radians per meter that run toward ``bearing``."""
        k = np.maximum(k, 1e-9)
        across = np.cos(0.5 * (bearing - np.radians(self.wind_toward)))
        peak = self._peak()
        # The longest waves run with the wind, short ones go every way (after D. E. Hasselmann and others, 1980).
        tight = np.clip(9.0 * (k / peak) ** -0.6, 1.0, 9.0) / self.spread
        out = spectrum(k, self.wind, self.fetch) * self._tail(k) / k * _fan(tight) * np.abs(across) ** (2.0 * tight)
        if self.swell > 0.0:
            middle = (2.0 * np.pi / self.swell_period) ** 2 / GRAVITY
            off = np.angle(np.exp(1j * (bearing - np.radians(self.swell_toward))))
            wide_k, wide = 0.17 * middle, 0.19
            lobe = np.exp(-0.5 * ((k - middle) / wide_k) ** 2 - 0.5 * (off / wide) ** 2) / (2.0 * np.pi * wide_k * wide * middle)
            out = out + (self.swell / 4.0) ** 2 * lobe
        return out

    def _peak(self) -> float:
        wind = max(self.wind, 0.05)
        return max(22.0 * (GRAVITY ** 2 / (wind * self.fetch)) ** (1.0 / 3.0), 0.855 * GRAVITY / wind) ** 2 / GRAVITY

    def _tail(self, k):
        """Factor that brings the slope of the whole surface to what is measured: on the short waves, and on all of them
        where a light wind over a few meters of water would give more than that."""
        if not hasattr(self, "_bent"):
            grid = np.geomspace(1e-3, 3.0 * SMALLEST, 1500)
            slope = spectrum(grid, self.wind, self.fetch) * grid ** 2
            free = ease(np.log(3.0), np.log(12.0), np.log(grid / self._peak()))
            whole, short = np.trapezoid(slope, grid), np.trapezoid(slope * free, grid)
            goal = steepness(self.wind)
            bent = float(np.clip(1.0 + (goal - whole) / max(short, 1e-12), 0.25, 2.0))
            self._bent = bent, float(min(1.0, goal / max(whole + (bent - 1.0) * short, 1e-12)))
        bent, all_of_it = self._bent
        return all_of_it * (1.0 + (bent - 1.0) * ease(np.log(3.0), np.log(12.0), np.log(k / self._peak())))

    @property
    def height(self) -> float:
        """Significant height in meters: the mean of the highest third of all waves, from trough to crest."""
        grid = np.geomspace(1e-3, SMALLEST, 1500)
        return float(4.0 * np.sqrt(np.trapezoid(spectrum(grid, self.wind, self.fetch) * self._tail(grid), grid) + (self.swell / 4.0) ** 2))

    def slope_beyond(self, k: float) -> float:
        """Mean square slope of all waves shorter than ``k`` radians per meter allows."""
        grid = np.geomspace(max(k, 1e-3), 3.0 * SMALLEST, 600)
        return float(np.trapezoid(spectrum(grid, self.wind, self.fetch) * self._tail(grid) * grid ** 2, grid))


def ease(lo, hi, x):
    """0 below ``lo``, 1 above ``hi`` and a smooth step between them."""
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fan(tight):
    """Makes the integral of ``cos(angle / 2) ** (2 * tight)`` over all directions one."""
    # the exact factor is gamma(s + 1) / (2 sqrt(pi) gamma(s + 1/2)); this comes within half a percent of it from s = 0.5 on
    return np.sqrt(tight + 0.25 + 1.0 / (32.0 * tight)) / (2.0 * np.sqrt(np.pi))


@dataclass
class Patch:
    """One square of waves at one moment. Arrays are (cells, cells) with the second axis along the patch's own x."""

    length: float                     # meters along a side
    turn: float                       # radians it is turned, counterclockwise
    lowest: float                     # the wave numbers it carries, in radians per meter
    highest: float
    slope: float                      # mean square slope of its waves
    fields: dict = field(default_factory=dict)

    def place(self, x, y):
        """Points in the world as positions on the patch, in cells."""
        c, s = np.cos(self.turn), np.sin(self.turn)
        n = CELLS / self.length
        return (np.asarray(x) * c + np.asarray(y) * s) * n, (np.asarray(y) * c - np.asarray(x) * s) * n


class Waves:
    """The surface of open water at one moment.

    ``at`` gives heights at points and ``patch_images`` what the shader needs. ``longest`` leaves out the patches that are longer
    (a pond has no use for the waves of the sea). The same seed gives the same water.
    """

    def __init__(self, sea: Sea, seed: int = 0, time: float = 0.0, longest: float = PATCHES[0]):
        self.sea, self.seed, self.time = sea, seed, float(time)
        self.patches, self._spectra = [], []
        below = 0.0
        for number, (length, turn) in enumerate(zip(PATCHES, TURNS)):
            if length > longest * 1.001:
                continue
            highest = 2.0 * np.pi / (SHORTEST_CELLS * length / CELLS)
            self._add(number, length, turn, below, highest)
            below = highest
        self.finest = below

    # ------------------------------------------------------------------------------ setting up
    def _add(self, number: int, length: float, turn: float, lowest: float, highest: float) -> None:
        step = 2.0 * np.pi / length
        n = np.fft.fftfreq(CELLS, 1.0 / CELLS)
        kx, ky = np.meshgrid(n * step, n * step)
        k = np.hypot(kx, ky)
        carried = (k >= max(lowest, 0.5 * step)) & (k < highest)
        bearing = np.pi / 2.0 - (np.arctan2(ky, kx) + turn)      # compass bearing in the world
        variance = np.where(carried, self.sea.variance(np.where(carried, k, 1.0), bearing), 0.0) * step ** 2
        rng = np.random.default_rng([int(self.seed) & 0x7FFFFFFF, 6100 + number])
        # drawn for every wave of the patch, carried or not, so that nothing else depends on what is carried
        dice = rng.normal(size=(CELLS, CELLS)) + 1j * rng.normal(size=(CELLS, CELLS))
        start = 0.5 * np.sqrt(variance) * dice
        self.patches.append(Patch(length, turn, max(lowest, 0.5 * step), highest, float((variance * k ** 2).sum())))
        self._spectra.append({"start": start, "kx": kx, "ky": ky, "k": np.maximum(k, 1e-9), "pace": pace(k)})

    def _heights(self, index: int, time: float) -> np.ndarray:
        """Fourier amplitudes of the height of one patch at ``time``. The sum over them is real."""
        s = self._spectra[index]
        forward = s["start"] * np.exp(-1j * s["pace"] * time)
        back = np.conj(np.roll(forward[::-1, ::-1], (1, 1), axis=(0, 1)))
        return forward + back

    @staticmethod
    def _sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Two real surfaces from their amplitudes, in one transform."""
        made = np.fft.ifft2(a + 1j * b) * CELLS ** 2
        return made.real, made.imag

    # -------------------------------------------------------------------------- heights at points
    def _moved(self, index: int, cut: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rise and sideways shift (along the patch's own axes) on the patch, from waves longer than ``cut`` radians per meter."""
        key = ("moved", round(cut, 6))
        kept = self.patches[index].fields
        if key not in kept:
            s = self._spectra[index]
            h = self._heights(index, self.time) * np.exp(-((s["k"] / cut) ** 8))
            rise, east = self._sum(h, 1j * s["kx"] / s["k"] * h * self.sea.chop)
            north, _ = self._sum(1j * s["ky"] / s["k"] * h * self.sea.chop, np.zeros_like(h))
            kept[key] = (rise, east, north)
        return kept[key]

    def at(self, x, y, spacing=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How far the surface point that rests at (x, y) is moved east, north and up, in meters.

        ``spacing`` is the distance in meters to the next point of the mesh that will carry the surface: waves shorter than about
        five times that are left out, a little at a time, because the mesh would draw them as teeth.
        """
        x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
        shape = x.shape
        x, y = x.ravel(), y.ravel()
        finest = 2.0 * np.pi / np.maximum(5.0 * np.broadcast_to(np.asarray(spacing, np.float64), shape).ravel(), 1e-6)
        out = np.zeros((3, x.size))
        for index, patch in enumerate(self.patches):
            if patch.slope < 1e-12:
                continue
            # The patch is summed at a few cuts, and a point takes a mean of the two around its own.
            cuts = [patch.highest * 0.5 ** j for j in range(6) if j == 0 or patch.highest * 0.5 ** j > 0.7 * patch.lowest]
            level = np.log2(patch.highest / np.maximum(finest, 1e-12))
            c, s = np.cos(patch.turn), np.sin(patch.turn)
            for j, cut in enumerate(cuts):
                share = np.clip(1.0 - np.abs(level - j), 0.0, 1.0) if j else np.clip(1.0 - level, 0.0, 1.0)
                used = np.flatnonzero(share > 0.0)
                if not used.size:
                    continue
                u, v = patch.place(x[used], y[used])
                rise, along, beside = (wrapped(f, u, v) * share[used] for f in self._moved(index, cut))
                out[0, used] += along * c - beside * s
                out[1, used] += along * s + beside * c
                out[2, used] += rise
        return tuple(v.reshape(shape) for v in out)

    def heights(self, x, y) -> np.ndarray:
        """Rise of the surface in meters over the points that rest at (x, y)."""
        return self.at(x, y)[2]

    # ------------------------------------------------------------------------------- for the shader
    def patch_images(self, foam: bool = True) -> list[np.ndarray]:
        """One array (cells, cells, 4) per patch, row 0 at the patch's y = 0: the slope along its x and y, how much its curve
        gathers the light below per meter of depth, and foam.

        The slopes are sharpened a little, by as much as the smooth interpolation of the renderer will soften them.
        """
        made = []
        soft = _spline_loss()
        for index, patch in enumerate(self.patches):
            s = self._spectra[index]
            h = self._heights(index, self.time) / soft
            sx, sy = self._sum(1j * s["kx"] * h, 1j * s["ky"] * h)
            jxx, jyy = self._sum(-(s["kx"] ** 2) / s["k"] * h, -(s["ky"] ** 2) / s["k"] * h)
            curve, _ = self._sum(-(s["k"] ** 2) * h, np.zeros_like(h))
            chop = self.sea.chop
            # On the sharpened surface the same rise is climbed over a shorter way at the crests.
            picture = np.stack([sx / np.clip(1.0 + chop * jxx, 0.35, 3.0), sy / np.clip(1.0 + chop * jyy, 0.35, 3.0),
                                CURVE_GAIN * curve, self._whitecaps(index) if foam else np.zeros_like(sx)], axis=-1)
            made.append(picture.astype(np.float32))
        return made

    def cover(self) -> float:
        """Share of the open sea under whitecaps in this wind, after E. C. Monahan and I. O'Muircheartaigh, Journal of Physical
        Oceanography 10, 1980."""
        return float(np.clip(3.84e-6 * self.sea.wind ** 3.41, 0.0, 0.25)) if self.sea.fetch > 1000.0 else 0.0

    def _whitecaps(self, index: int, last: float = 3.0, every: float = 0.3) -> np.ndarray:
        """Foam on one patch: made where waves are pressed together until they break, and gone some seconds later.

        It is worked out from the state of the water at fixed moments, a few to the second, whose foam then fades in and out. So it
        never jumps into view, and depends on nothing but the time. Waves shorter than a few meters break without foam.
        """
        patch, s = self.patches[index], self._spectra[index]
        size, cover = np.zeros((CELLS, CELLS)), 0.2 * self.cover()
        if cover < 1e-5 or not 100.0 < patch.length < 1000.0 or patch.slope <= 0.0:
            return size
        # How far the surface is pressed together is close to a bell curve, so the rarest share of it is known beforehand.
        long = s["k"] * np.exp(-((s["k"] / 1.6) ** 2))
        limit = _rarest(cover) * np.sqrt(2.0 * (np.abs(s["start"]) ** 2 * long ** 2).sum())
        # Two patches carry foam, and it lives on behind the crest, so each may break on a fifth of the share that is to be white.
        newest = int(np.floor(self.time / every))
        moments = [newest - j for j in range(int(1.6 * last / every) + 1)]
        for pair in zip(moments[::2], moments[1::2]):
            for moment, press in zip(pair, self._sum(*(self._heights(index, m * every) * long for m in pair))):
                age = self.time - moment * every
                size = np.maximum(size, ease(0.80 * limit, 1.25 * limit, press) * ease(0.0, 0.45, age) * np.exp(-age / last) * ease(1.6 * last, 1.2 * last, age))
        return size


def _rarest(share: float) -> float:
    """How many standard deviations above the mean the highest ``share`` of a bell curve begins."""
    from statistics import NormalDist

    return NormalDist().inv_cdf(1.0 - share)


def _spline_loss() -> np.ndarray:
    """What is left of each wave of a patch after the cubic (B-spline) interpolation of the renderer."""
    f = np.fft.fftfreq(CELLS)
    one = np.sinc(f) ** 4
    return np.maximum(one[:, None] * one[None, :], 0.2)


def wrapped(values: np.ndarray, u, v) -> np.ndarray:
    """Cubic interpolation on a patch that repeats, at (u, v) in cells along the second and the first axis."""
    n = values.shape[0]
    iu, iv = np.floor(u), np.floor(v)
    fu, fv = u - iu, v - iv
    iu, iv = iu.astype(np.int64), iv.astype(np.int64)
    flat = values.ravel()

    def weights(t):
        return (0.5 * (-t + 2 * t ** 2 - t ** 3), 0.5 * (2 - 5 * t ** 2 + 3 * t ** 3), 0.5 * (t + 4 * t ** 2 - 3 * t ** 3), 0.5 * (t ** 3 - t ** 2))

    wu, wv = weights(fu), weights(fv)
    columns = [(iu + k) % n for k in (-1, 0, 1, 2)]
    out = 0.0
    for k, w in zip((-1, 0, 1, 2), wv):
        row = ((iv + k) % n) * n
        out = out + w * sum(p * flat[row + c] for c, p in zip(columns, wu))
    return out
