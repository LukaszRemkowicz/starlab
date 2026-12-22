"""Marked meteor trails, brightened from their own photographed light."""

import math
import weakref
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from ..array_types import RGB, FloatArray, Position
from ..imaging import Pixels
from .profiles import source_colors
from .settings import EffectParameters

# Each trail's own light above the sky gains GAIN * BASE times (Intensity 100) all along it, and
# up to GAIN * (BASE + BURST) at its flares: as many as Flares asks for, at the trail's brightest
# places, each a bump along the trail FLARE_LENGTH of it long at Size 100. Across the trail the
# gain follows (light / the section's peak) ** CORE, so the core whitens and fades into the
# trail's color at its edges.
GAIN, BASE, BURST, CORE, FLARE_LENGTH = 5.0, 0.25, 4.0, 1.0, 0.05
# A flare stretches the photographed cross-section up to THICK + 1 times wider at Size 100;
# trails shorter than SHORT trail widths thicken proportionally less.
THICK, SHORT = 1.0, 300.0
# Half-width of the brightened band, in trail deviations, and its feathered edge.
BAND, EDGE = 2.3, 0.5
# Light above this many times its running median along the trail is a star crossing it.
SPIKE = 1.6
# Optional glow (Soft): it lies along the trail, flattened against it: its peak, relative to
# the flare's own light, at Soft 100, and its width across the trail at Size 100, in trail
# widths. It fades from the trail as a Gaussian with a slower exponential tail.
GLOW_GAIN, GLOW, TAIL = 0.6, 6.0, 0.4
# Soft 100 also blurs the brightened trail itself by this many trail widths, more where a flare
# thickens it: brightened to white, its edge would stand out hard against the glow.
MELT = 0.7
# The whole trail glows this much of a flare's glow at its brightest place, and less elsewhere.
WHOLE = 0.35
# The glow's tail reaches zero this many widths from the trail.
GLOW_REACH = 7.0
# How much the glow's width wanders along the trail, on each side independently, and the
# length of those changes in flare lengths: slow, or the glow's outline breaks into spikes.
UNEVEN, PATCH = 0.5, 4.0
# Above this Intensity only the flares brighten; the trail itself keeps its lift, so strong
# settings make the flares stand out instead of saturating the whole trail.
BASE_LIMIT = 0.6
# Light is kept as it is up to KNEE; brighter light approaches 1 smoothly.
KNEE = 0.7
# A trail is followed only when it stands this many noise deviations above the sky.
TRAIL_SIGMA = 6.0


@dataclass(frozen=True)
class Meteor:
    """Immutable trail from start to end in full-image pixel coordinates, with its own hue.

    ``bend`` is how far the middle of a gently curved trail lies from the straight line
    between its ends, in pixels, towards ``(y0 - y1, x1 - x0)``. ``width`` is the photographed
    trail's own Gaussian deviation in pixels.
    """

    x0: float
    y0: float
    x1: float
    y1: float
    color: RGB = (1.0, 1.0, 1.0)
    bend: float = 0.0
    width: float = 1.0

    def __post_init__(self) -> None:
        """Reject nonfinite or zero-length trails and malformed colors."""
        if not all(
            math.isfinite(value) for value in (self.x0, self.y0, self.x1, self.y1, self.bend)
        ):
            raise ValueError("Meteor coordinates must be finite.")
        if not (math.isfinite(self.width) and self.width > 0):
            raise ValueError("A meteor trail must have a positive width.")
        if math.hypot(self.x1 - self.x0, self.y1 - self.y0) < 1:
            raise ValueError("A meteor trail must be at least one pixel long.")
        if len(self.color) != 3 or not all(
            math.isfinite(value) and value >= 0 for value in self.color
        ):
            raise ValueError("Invalid meteor color.")

    def distance(self, x: float, y: float) -> float:
        """Return the distance from a point to the trail's arc, in pixels."""
        dx, dy = self.x1 - self.x0, self.y1 - self.y0
        along: float = ((x - self.x0) * dx + (y - self.y0) * dy) / (dx * dx + dy * dy)
        along = min(1.0, max(0.0, along))
        bow: float = self.bend * 4 * along * (1 - along) / math.hypot(dx, dy)
        return math.hypot(x - self.x0 - along * dx + dy * bow, y - self.y0 - along * dy - dx * bow)


def meteor_color(pixels: Pixels, start: Position, end: Position) -> RGB:
    """Estimate a trail's own hue: its brightest samples minus the surrounding sky.

    A band around the marked line is sampled so an imprecise drag still finds the trail.
    A trail too faint to measure glows white.
    """
    height, width, channels = pixels.shape
    (x0, y0), (x1, y1) = start, end
    length: float = math.hypot(x1 - x0, y1 - y0)
    if channels != 3 or length < 1:
        return (1.0, 1.0, 1.0)
    steps = np.linspace(0, 1, 64)[:, None]
    offsets = np.linspace(-1, 1, 9) * max(3.0, length / 40)
    columns = np.rint(x0 + (x1 - x0) * steps + (y0 - y1) / length * offsets)
    rows = np.rint(y0 + (y1 - y0) * steps + (x1 - x0) / length * offsets)
    band = pixels[
        np.clip(rows, 0, height - 1).astype(np.intp), np.clip(columns, 0, width - 1).astype(np.intp)
    ].astype(np.float64)
    trail = band[np.arange(64), band.sum(axis=2).argmax(axis=1)]
    brightest = trail[np.argsort(trail.sum(axis=1))[-16:]].mean(axis=0)
    own = np.maximum(brightest - np.median(band.reshape(-1, 3), axis=0), 0)
    peak: float = float(own.max())
    if peak < 0.02:
        return (1.0, 1.0, 1.0)
    red, green, blue = (float(value) for value in own / peak)
    return red, green, blue


def _band(
    pixels: Pixels, start: Position, end: Position, steps: FloatArray, half: int, bend: float = 0
) -> FloatArray:
    """Sample the brightest channel across the trail (columns) at steps along its arc (rows)."""
    height, width = pixels.shape[:2]
    (x0, y0), (x1, y1) = start, end
    length: float = math.hypot(x1 - x0, y1 - y0)
    along = steps[:, None]
    offsets = np.arange(-half, half + 1) + bend * 4 * along * (1 - along)
    columns = np.rint(x0 + (x1 - x0) * along + (y0 - y1) / length * offsets)
    rows = np.rint(y0 + (y1 - y0) * along + (x1 - x0) / length * offsets)
    band: FloatArray = pixels[
        np.clip(rows, 0, height - 1).astype(np.intp), np.clip(columns, 0, width - 1).astype(np.intp)
    ].max(axis=2)
    return band


def meteor_path(pixels: Pixels, start: Position, end: Position) -> tuple[Position, Position, float]:
    """Follow the photographed trail's gentle arc: return its ends and ``Meteor.bend``.

    A wide-angle lens draws a long trail as an arc, and a straight glow beside it reads as a
    second meteor. A trail too faint or too short to follow keeps the given line.
    """
    (x0, y0), (x1, y1) = start, end
    length: float = math.hypot(x1 - x0, y1 - y0)
    if length < 16:
        return start, end, 0.0
    n = int(min(max(length, 64), 1024))
    half = math.ceil(max(6.0, length / 25))
    steps = np.linspace(0, 1, n)
    offsets = np.arange(-half, half + 1)
    normal_x, normal_y = (y0 - y1) / length, (x1 - x0) / length
    band = _band(pixels, start, end, steps.astype(np.float32), half)
    sky = float(np.median(band))
    noise = 1.4826 * float(np.median(np.abs(band - sky)))
    band = np.maximum(band - sky, 0).astype(np.float64)
    peak = band.max(axis=1)
    typical = float(np.median(peak))
    if typical <= TRAIL_SIGMA * noise:
        return start, end, 0.0
    ridge = np.where(band >= 0.5 * peak[:, None], band, 0)  # the bright core of each step
    weight = ridge.sum(axis=1)
    lit = weight > 0
    across = np.zeros(n)
    across[lit] = (ridge[lit] * offsets).sum(axis=1) / weight[lit]
    trust = np.minimum(peak, typical)  # a star on the trail must not outvote the trail
    design = np.vander(steps, 3)
    good = lit
    for _ in range(3):
        if good.sum() < n // 2:
            return start, end, 0.0
        fit = np.linalg.lstsq(
            design[good] * trust[good, None], across[good] * trust[good], rcond=None
        )[0]
        miss = np.abs(across - design @ fit)
        good = lit & (miss <= 3 * (1.4826 * float(np.median(miss[good])) + 0.5))
    first, middle, last = (float(value) for value in np.vander([0.0, 0.5, 1.0], 3) @ fit)
    bend = middle - (first + last) / 2
    if max(abs(first), abs(last), abs(bend)) > half:
        return start, end, 0.0
    return (
        (x0 + normal_x * first, y0 + normal_y * first),
        (x1 + normal_x * last, y1 + normal_y * last),
        bend,
    )


def measured_meteor(pixels: Pixels, start: Position, end: Position) -> Meteor:
    """Build a trail from a rough line: follow its arc, then measure its hue and width."""
    start, end, bend = meteor_path(pixels, start, end)
    return Meteor(
        *start,
        *end,
        color=meteor_color(pixels, start, end),
        bend=bend,
        width=meteor_width(pixels, start, end, bend),
    )


def meteor_width(pixels: Pixels, start: Position, end: Position, bend: float = 0) -> float:
    """Measure the photographed trail's Gaussian deviation in pixels over its middle half."""
    return _section(pixels, start, end, bend)[0]


def meteor_peak(meteor: Meteor, pixels: Pixels) -> float:
    """The trail's light above the sky at its centre line, over its middle half."""
    return _section(pixels, (meteor.x0, meteor.y0), (meteor.x1, meteor.y1), meteor.bend)[1]


def _section(pixels: Pixels, start: Position, end: Position, bend: float) -> tuple[float, float]:
    """Width (Gaussian deviation) and peak above the sky of the trail's median cross-section."""
    length: float = math.hypot(end[0] - start[0], end[1] - start[1])
    steps = np.linspace(0.25, 0.75, int(min(max(length, 64), 1024)), dtype=np.float32)
    band = _band(pixels, start, end, steps, math.ceil(max(12.0, length / 20)), bend)
    # The median along the trail drops the stars beside it.
    section = np.median(band, axis=0) - np.median(band)
    peak: float = float(section.max())
    if peak <= 0:
        return 1.0, 0.0
    return max(0.6, float((section >= peak / 2).sum()) / 2.355), peak


def meteor_patches(
    shape: tuple[int, ...],
    meteors: tuple[Meteor, ...],
    parameters: EffectParameters,
    source: Pixels,
    origin: tuple[int, int] = (0, 0),
    sampling: int = 1,
) -> Iterator[tuple[slice, slice, FloatArray]]:
    """Yield each meteor's added light (rows, columns, light) on the sampled output grid.

    ``source`` is the whole image; output pixel (row, column) shows source pixel
    ``origin + sampling * (column, row)``. Only the photographed trail is brightened, by its own
    light above the sky beside it, so its texture, breaks and color stay; nothing is drawn.
    Every value depends on the whole image only, so crops and export bands join seamlessly.
    """
    if not parameters.enabled or not parameters.intensity or not meteors:
        return
    adjusted: FloatArray = source_colors(
        [meteor.color for meteor in meteors], parameters.hue, parameters.saturation
    )
    measured: FloatArray = source_colors([meteor.color for meteor in meteors], 0, 0)
    for index, meteor in enumerate(meteors):
        patch = _trail_patch(shape, source, meteor, origin, sampling, parameters)
        if patch is None:
            continue
        (rows, columns), (inner_rows, inner_columns), light = patch
        if shape[2] == 3:
            light *= adjusted[index] / np.maximum(measured[index], 1e-6)
        yield rows, columns, light[inner_rows, inner_columns]


def _trail_patch(
    shape: tuple[int, ...],
    source: Pixels,
    meteor: Meteor,
    origin: tuple[int, int],
    sampling: int,
    parameters: EffectParameters,
) -> tuple[tuple[slice, slice], tuple[slice, slice], FloatArray] | None:
    """Return one meteor's output slices, the matching part of its patch, and the patch light.

    Each image pixel looks the straightened trail up at its own distance along the arc and its
    distance from the photographed centre, divided by the section's thickening. An output pixel
    holds the mean of the image pixels it stands for, as the export would look reduced.
    """
    height, width = shape[:2]
    straight, section, centre_line, first_along, first_across = _trail(source, meteor)
    length: float = math.hypot(meteor.x1 - meteor.x0, meteor.y1 - meteor.y0)
    spread: float = max(3 * meteor.width, FLARE_LENGTH * parameters.size / 100 * length)
    burst = _bursts(section, round(parameters.flares), spread)
    short: float = min(1.0, length / (SHORT * meteor.width))
    thickness = 1 + THICK * parameters.size / 100 * short * burst
    glow_gain: float = GLOW_GAIN * parameters.softness / 100
    # The glow stays flattened against the trail: never wider than half a flare is long.
    glow: float = min(GLOW * parameters.size / 100 * meteor.width, spread / 2)
    unit_x, unit_y = (meteor.x1 - meteor.x0) / length, (meteor.y1 - meteor.y0) / length
    reach: float = -first_across * float(thickness.max()) + abs(meteor.bend) + sampling
    # The glow reaches past the brightened band; only the band is looked up.
    outer: float = max(reach, GLOW_REACH * (1 + UNEVEN) * glow + abs(meteor.bend) + sampling)
    outer, ahead = (outer, 3 * spread - first_along) if glow_gain else (reach, -first_along)
    extent_x: float = abs(unit_x) * ahead + abs(unit_y) * outer
    extent_y: float = abs(unit_y) * ahead + abs(unit_x) * outer
    middle_x, middle_y = (meteor.x0 + meteor.x1) / 2, (meteor.y0 + meteor.y1) / 2
    left = max(math.floor((middle_x - extent_x - origin[0]) / sampling), 0)
    right = min(math.ceil((middle_x + extent_x - origin[0]) / sampling) + 1, width)
    top = max(math.floor((middle_y - extent_y - origin[1]) / sampling), 0)
    bottom = min(math.ceil((middle_y + extent_y - origin[1]) / sampling) + 1, height)
    if min(bottom, height) <= max(top, 0) or min(right, width) <= max(left, 0):
        return None
    centre: float = (sampling - 1) / 2  # an output pixel's centre, in image pixels
    x = origin[0] + centre + sampling * np.arange(left, right, dtype=np.float32)
    y = origin[1] + centre + sampling * np.arange(top, bottom, dtype=np.float32)
    centres = _coordinates(meteor, x[None], y[:, None])
    near = np.nonzero(np.abs(centres[1]) <= reach)
    strength: float = parameters.intensity / 100
    gains = GAIN * (BASE * min(strength, BASE_LIMIT) + BURST * strength * burst)
    lookup: FloatArray = straight * gains[:, None, None]
    shown = _melted(lookup, parameters.softness / 100 * meteor.width) if glow_gain else lookup
    offsets = np.arange(sampling, dtype=np.float32) - centre
    points_x, points_y = np.broadcast_arrays(
        x[near[1]][:, None, None] + offsets[None, None, :],
        y[near[0]][:, None, None] + offsets[None, :, None],
    )
    along, across = _coordinates(meteor, points_x.ravel(), points_y.ravel())
    row = along - first_along
    rows = np.arange(thickness.size)
    middle = np.interp(row, rows, centre_line)
    column = (across - middle) / np.interp(row, rows, thickness) + middle - first_across
    light = np.zeros((bottom - top, right - left, straight.shape[2]), np.float32)
    light[near] = (
        _lookup(shown, row, column)
        .reshape(near[0].size, sampling * sampling, straight.shape[2])
        .mean(axis=1)
    )
    if not glow_gain:
        light = _saturate(light)
    else:
        # The glow screens over the trail, softly limited, so it never flattens into a plateau.
        band = np.nonzero(np.abs(centres[1]) <= outer)
        halo = np.zeros_like(light)
        halo[band] = _glow(
            meteor,
            (lookup, centre_line, burst + WHOLE * section**2 * (1 - burst), first_along),
            (centres[0][band], centres[1][band]),
            (glow, spread, sampling),
        )
        light = 1 - (1 - light) * np.exp(-glow_gain * halo)
    first_row, first_column = max(top, 0), max(left, 0)
    last_row, last_column = min(bottom, height), min(right, width)
    inner = (
        slice(first_row - top, last_row - top),
        slice(first_column - left, last_column - left),
    )
    return (slice(first_row, last_row), slice(first_column, last_column)), inner, light


def _saturate(light: FloatArray) -> FloatArray:
    """Return light saturating softly above KNEE towards its own color, not burning white.

    Each pixel's channels shrink together, so the trail keeps its hue; fainter light, which
    gives the trail its visible width, is left as it is.
    """
    peak = light.max(axis=2, keepdims=True)
    over = np.maximum(peak - KNEE, 0) / (1 - KNEE)
    soft = np.minimum(peak, KNEE) - (1 - KNEE) * np.expm1(-over)
    scale = np.divide(soft, peak, out=np.ones_like(peak), where=peak > 1e-6)
    return np.asarray(light * scale, np.float32)


def _melted(lookup: FloatArray, softness: float) -> FloatArray:
    """Return the straightened trail as it shows, saturated, with its edge blurred.

    The blur is at least half a pixel, which hides the grain the saturated edge would have.
    """
    blurred = cv2.GaussianBlur(_saturate(lookup), (0, 0), 0.5 + MELT * softness)
    return np.asarray(blurred, np.float32).reshape(lookup.shape)


def _glow(
    meteor: Meteor,
    trail: tuple[FloatArray, FloatArray, FloatArray, float],
    centres: tuple[FloatArray, FloatArray],
    sizes: tuple[float, float, int],
) -> FloatArray:
    """Return the trail's glow at output pixel centres, given along and across the trail.

    It lies flattened along the trail, ``glow`` image pixels wide across it, and slowly wider or
    narrower on each side, as a real afterglow drifts. Its color is the trail's own at that
    place, taken from the trail's fringe, which the camera did not overexpose. ``trail`` holds
    the gained straightened trail, its centre line, how strongly each row glows, and the first
    row's distance from the middle; ``sizes`` the glow's width and the flare's length in image
    pixels, and the preview's reduction. Its peak is about 1.
    """
    lookup, centre_line, glowing, first_along = trail
    along, across = centres
    glow, spread, sampling = sizes
    bright = lookup.max(axis=2)
    fringe = (bright < 0.5 * bright.max(axis=1, keepdims=True))[..., None]
    edge = (lookup * fringe).sum(axis=1)
    edge = np.where(edge.max(axis=1, keepdims=True) > 0, edge, lookup.sum(axis=1))
    level = np.minimum(bright.max(axis=1), 1)
    # Nothing changes along the trail faster than a flare, and dark rows past its ends let the
    # glow fade out there; the trail itself stops within a few pixels.
    past: int = math.ceil(3 * spread)
    rows = np.arange(-past, glowing.size + past)
    columns = np.column_stack([edge, level, level * centre_line, level * glowing])
    columns = np.pad(columns, ((past, past), (0, 0)))
    smooth = _along(columns, spread / 2)
    # The tail spreads along the trail as it does across it; cut to the flare's own length, it
    # would stand out sideways as a feather.
    wide = _along(columns, 1.5 * spread)
    ending = np.clip(np.minimum(rows + past, rows[-1] - rows) / past, 0, 1)  # 0 at the patch's end
    hue = wide[:, :-3] / np.maximum(wide[:, :-3].max(axis=1, keepdims=True), 1e-6)
    middle = wide[:, -2] / np.maximum(wide[:, -3], 1e-6)
    row = along - first_along
    offset = across - np.interp(row, rows, middle)
    seed = int(meteor.x0 * 7919 + meteor.y0 * 104729 + meteor.x1 * 31 + meteor.y1) & 0xFFFFFFFF
    # Each side's width wanders through random values PATCH flares apart, smoothly joined.
    place = np.clip((row + past) / (PATCH * spread), 0, None)
    index = place.astype(np.intp)
    knots = np.random.default_rng(seed).uniform(
        -1, 1, (2, math.ceil(rows.size / (PATCH * spread)) + 2)
    )
    index = np.minimum(index, knots.shape[1] - 2)
    blend = np.clip(place - index, 0, 1)
    blend = blend**2 * (3 - 2 * blend)
    waves = knots[:, index] * (1 - blend) + knots[:, index + 1] * blend
    width = glow * (1 + UNEVEN * np.where(offset > 0, waves[0], waves[1]))
    # A reduced preview's pixel averages the glow across its own width.
    seen = np.hypot(width, 0.29 * sampling)
    distance = np.abs(offset) / seen
    core = (1 - TAIL) * np.exp(-0.5 * distance**2) * np.interp(row, rows, ending * smooth[:, -1])
    tail = (
        TAIL
        * np.maximum(np.exp(-distance / 1.2) - np.exp(-GLOW_REACH / 1.2), 0)
        * np.interp(row, rows, ending * wide[:, -1])
    )
    strength = width / seen * (core + tail)
    tint = np.stack([np.interp(row, rows, channel) for channel in hue.T], axis=-1)
    return np.asarray(strength[..., None] * tint, np.float32)


def _along(columns: FloatArray, deviation: float) -> FloatArray:
    """Smooth each column along the trail's rows."""
    image = columns.astype(np.float32)[:, None]
    blurred = cv2.GaussianBlur(image, (0, 0), 0.1, sigmaY=deviation)
    return np.asarray(blurred, np.float32).reshape(columns.shape)


def _lookup(grid: FloatArray, rows: FloatArray, columns: FloatArray) -> FloatArray:
    """Return a (rows, columns, channels) grid bilinearly at fractional places, 0 outside."""
    count: int = rows.size
    if not count:
        return np.zeros((0, grid.shape[2]), np.float32)
    padding: int = -count % 1024  # remap wants a two-dimensional map of bounded width
    shape = (-1, 1024)
    values = cv2.remap(
        grid,
        np.pad(columns, (0, padding), constant_values=-2).astype(np.float32).reshape(shape),
        np.pad(rows, (0, padding), constant_values=-2).astype(np.float32).reshape(shape),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.asarray(values, np.float32).reshape(-1, grid.shape[2])[:count]


type Trail = tuple[FloatArray, FloatArray, FloatArray, float, float]

_TRAILS: dict[Meteor, tuple[weakref.ref[Pixels], Trail]] = {}


def _trail(source: Pixels, meteor: Meteor) -> Trail:
    """Return the meteor straightened: its light above the sky, weighted towards its core, on a
    grid every image pixel along its arc (rows) and across it (columns); each row's brightness
    relative to the brightest; each row's photographed centre across the arc; and the first row's
    and first column's distance from the middle.

    It depends only on the image and the trail, so it is measured once and reused while
    sliders move; a different image replaces the remembered trails.
    """
    remembered = _TRAILS.get(meteor)
    if remembered is not None and remembered[0]() is source:
        return remembered[1]
    length: float = math.hypot(meteor.x1 - meteor.x0, meteor.y1 - meteor.y0)
    band: float = max(BAND * meteor.width, 1.5)
    reach: int = math.ceil((2 + EDGE) * band)  # room for a trail beside the marked arc
    along = np.arange(-length / 2 - band, length / 2 + band + 1, dtype=np.float32)
    across = np.arange(-reach, reach + 1, dtype=np.float32)

    def sample(offsets: FloatArray) -> FloatArray:
        """Return the image bilinearly at every row and these distances across the arc."""
        unit_x, unit_y = (meteor.x1 - meteor.x0) / length, (meteor.y1 - meteor.y0) / length
        bow = meteor.bend * (1 - (2 * along / length) ** 2)
        normal = offsets[None] + bow[:, None]
        x = (meteor.x0 + meteor.x1) / 2 + along[:, None] * unit_x - normal * unit_y
        y = (meteor.y0 + meteor.y1) / 2 + along[:, None] * unit_y + normal * unit_x
        values = cv2.remap(
            source,
            x.astype(np.float32),
            y.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.asarray(values, np.float32).reshape(*x.shape, source.shape[2])

    # The median of six samples beside the trail drops a star next to it.
    sides = np.array([s * d * band for s in (-1, 1) for d in (1.7, 2.3, 2.9)], np.float32)
    beside = np.sort(sample(sides), axis=1)
    sky = (beside[:, 2] + beside[:, 3]) / 2
    ends = np.clip((length / 2 + band - np.abs(along)) / (2 * band), 0, 1)[:, None]
    light = np.maximum(sample(across) - sky[:, None], 0) * (ends**2)[..., None]
    # Light more than SPIKE times the running median along the arc, over about eight trail
    # widths, is a star crossing the trail, which thickening would smear into a blob; it is cut
    # back to that limit, and the trail's own texture, which varies far less, stays.
    half: int = math.ceil(4 * max(1.0, meteor.width))
    padded = np.pad(light, ((half, half), (0, 0), (0, 0)), mode="edge")
    median = np.median(
        np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0), axis=-1
    )
    light = np.minimum(light, SPIKE * median)
    # The band, and the thickening, centre on the trail's own photographed centre, which may lie
    # a pixel or two beside the marked arc; a band on the arc would cut one side of the trail.
    near = light.max(axis=2) * (np.abs(across) <= (1 + EDGE) * band)[None]
    centre_line = (near * across).sum(axis=1) / np.maximum(near.sum(axis=1), 1e-6)
    off = np.abs(across[None] - centre_line[:, None])
    light *= (np.clip(((1 + EDGE) * band - off) / (EDGE * band), 0, 1) ** 2)[..., None]
    bright = light.max(axis=2)
    core = bright / np.maximum(bright.max(axis=1, keepdims=True), 1e-6)
    trail = (
        (light * (core**CORE)[..., None]).astype(np.float32),
        _sections(bright.sum(axis=1).astype(np.float32), meteor.width),
        centre_line.astype(np.float32),
        float(along[0]),
        float(across[0]),
    )
    if any(entry[0]() is not source for entry in list(_TRAILS.values())) or len(_TRAILS) > 512:
        _TRAILS.clear()
    _TRAILS[meteor] = (weakref.ref(source), trail)
    return trail


def _bursts(section: FloatArray, count: int, spread: float) -> FloatArray:
    """Return each row's flare strength, 0 to 1: bumps at the trail's ``count`` brightest local
    peaks, no closer than three spreads, each as strong as its peak against the brightest."""
    burst = np.zeros(section.size, np.float32)
    if not count or section.size < 3:
        return burst
    inner = section[1:-1]
    peaks = np.nonzero((inner >= section[:-2]) & (inner > section[2:]) & (inner > 0))[0] + 1
    chosen: list[int] = []
    for peak in peaks[np.argsort(-section[peaks], kind="stable")]:
        if all(abs(int(peak) - other) >= 3 * spread for other in chosen):
            chosen.append(int(peak))
            if len(chosen) == count:
                break
    rows = np.arange(section.size, dtype=np.float32)
    for peak in chosen:
        bump = section[peak] / section[chosen[0]] * np.exp(-0.5 * ((rows - peak) / spread) ** 2)
        burst = np.maximum(burst, bump.astype(np.float32))
    return burst


def _sections(flux: FloatArray, width: float) -> FloatArray:
    """Return each row's light across the trail, smoothed, relative to the brightest row.

    The whole cross-section counts, not its peak: a bright trail is clipped at white along most
    of its length, and only the width of its clipped core still shows where it is brighter.
    A running median over about eight trail widths drops a star on the trail, and a running
    mean over about four smooths the noise out of the peaks that become flares.
    """
    if not flux.size:
        return np.zeros(0, np.float32)
    half: int = math.ceil(4 * max(1.0, width))
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(flux, half, mode="edge"), 2 * half + 1
    )
    median = np.median(windows, axis=1)
    mean = half // 2
    smooth = np.convolve(
        np.pad(median, mean, mode="edge"), np.full(2 * mean + 1, 1 / (2 * mean + 1)), mode="valid"
    )
    return (smooth / max(float(smooth.max()), 1e-6)).astype(np.float32)


def _coordinates(meteor: Meteor, x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return image points' distance along the trail from its middle, and across its arc."""
    length: float = math.hypot(meteor.x1 - meteor.x0, meteor.y1 - meteor.y0)
    unit_x, unit_y = (meteor.x1 - meteor.x0) / length, (meteor.y1 - meteor.y0) / length
    dx, dy = x - (meteor.x0 + meteor.x1) / 2, y - (meteor.y0 + meteor.y1) / 2
    s = dx * unit_x + dy * unit_y
    v = dy * unit_x - dx * unit_y - meteor.bend * (1 - (2 * s / length) ** 2)
    return s.astype(np.float32), v.astype(np.float32)
