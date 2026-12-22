"""Automatic meteor-trail detection: straight, slender, bright ridges in the sky."""

import math
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ..array_types import BoolArray, FloatArray
from ..imaging import Pixels
from ..sky_mask import SkyMask
from .meteors import Meteor, measured_meteor, meteor_peak

# Long side of the working copy, in pixels.
REACH = 2560
# Shortest trail, in working pixels.
LENGTH = 31
ANGLES = 32
SIGMA = 4.0
# Distance at which the sky beside a trail is probed.
OFFSET = 9
SCORE = 0.7
# Bright pieces smaller than this are stars.
PIECE = 12
# Sky kept away from the landscape edge.
MARGIN = 15
# Minimum length over the RMS distance of a trail's pixels from its line.
SLENDER = 28
GROUP = 4
# A meteor is a moving star: its trail is as narrow as a star unless saturation bloats it.
# Wider than BLOATED pixels (deviation) yet fainter than SATURATED above the sky, a line is
# extended glow, such as a nebula's edge or a cloud, not a meteor.
BLOATED, SATURATED = 3.0, 0.25
WORKERS = 8

type Candidate = tuple[float, NDArray[np.float64], NDArray[np.float64]]
type Layers = list[NDArray[np.uint8] | None]


def _kernels(index: int) -> tuple[NDArray[np.uint8], FloatArray]:
    """Return the line footprint and the line-minus-sides scoring kernel of one direction."""
    size: int = LENGTH + 2 * OFFSET + 2
    c: int = size // 2
    theta: float = math.pi * index / ANGLES
    dx, dy = math.cos(theta) * (LENGTH // 2), math.sin(theta) * (LENGTH // 2)
    nx, ny = -math.sin(theta) * OFFSET, math.cos(theta) * OFFSET
    line: FloatArray = np.zeros((size, size), np.float32)
    cv2.line(line, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, 1)
    side: FloatArray = np.zeros_like(line)
    for s in (-1, 1):
        start = (round(c - dx + s * nx), round(c - dy + s * ny))
        end = (round(c + dx + s * nx), round(c + dy + s * ny))
        cv2.line(side, start, end, 1.0, 1)
    return (line > 0).astype(np.uint8), cast(
        FloatArray, line / line.sum() - 0.5 * side / side.sum()
    )


def _fit(points: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return the centre and unit direction of a point cloud, or None when it is degenerate."""
    if len(points) < 3:
        return None
    mean = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - mean).T))
    if not (np.isfinite(mean).all() and np.isfinite(vectors).all()):
        return None
    return mean, vectors[:, 1]


def _opened(mask: FloatArray, index: int) -> NDArray[np.uint8] | None:
    """Return the footprints of lines through bright pieces in one direction."""
    line, both = _kernels(index)
    seeds = (cv2.filter2D(mask, -1, both, borderType=cv2.BORDER_CONSTANT) >= SCORE).astype(np.uint8)
    return cast(NDArray[np.uint8], cv2.dilate(seeds, line)) if seeds.any() else None


def _candidate(
    pieces: BoolArray, region: tuple[int, int, int, int], labels: NDArray[np.integer], label: int
) -> Candidate | None:
    """Fit one connected union of lines; return its length, centre and direction if a trail."""
    x, y, w, h = region
    ys, xs = np.nonzero((labels[y : y + h, x : x + w] == label) & pieces[y : y + h, x : x + w])
    if len(xs) < LENGTH:
        return None
    points = np.column_stack([xs + x, ys + y]).astype(np.float64)
    first = _fit(points)
    if first is None:
        return None
    along = (points - first[0]) @ first[1]
    length = float(along.max() - along.min())
    if length < LENGTH:
        return None
    # A curved trail is lit at its middle, so the line follows the middle half.
    middle = np.abs(along - (along.max() + along.min()) / 2) <= length / 4
    second = _fit(points[middle])
    if second is None:
        return None
    centre, direction = second
    # Stars in a row pass as a line; their blobs are too fat for their length.
    left, top = max(x - OFFSET, 0), max(y - OFFSET, 0)
    ys, xs = np.nonzero(pieces[top : y + h + OFFSET, left : x + w + OFFSET])
    near = np.column_stack([xs + left, ys + top]) - centre
    across = near[:, 0] * direction[1] - near[:, 1] * direction[0]
    inside = (np.abs(across) <= OFFSET) & (np.abs(near @ direction) <= length / 2)
    if not inside.any():
        return None
    if length < SLENDER * math.sqrt(float(np.mean(across[inside] ** 2))):
        return None
    return length, centre, direction


def _group_candidates(layers: Layers, pieces: BoolArray, start: int) -> list[Candidate]:
    """Union four adjacent directions and return the slender trails inside."""
    parts = [p for k in range(GROUP) if (p := layers[(start + k) % ANGLES]) is not None]
    if not parts:
        return []
    union = parts[0].copy()
    for part in parts[1:]:
        union |= part
    count, labels, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    out: list[Candidate] = []
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        found = _candidate(
            pieces, (int(x), int(y), int(w), int(h)), cast(NDArray[np.integer], labels), i
        )
        if found is not None:
            out.append(found)
    return out


def _distinct(candidates: list[Candidate]) -> list[Candidate]:
    """Drop duplicates of a longer trail, longest first."""
    found: list[Candidate] = []
    for length, centre, direction in sorted(candidates, key=lambda c: -c[0]):
        for other, middle, heading in found:
            offset = centre - middle
            if (
                abs(offset @ heading) <= other / 2 + 6
                and abs(offset[0] * heading[1] - offset[1] * heading[0]) <= 6
                and abs(direction @ heading) > 0.85
            ):
                break
        else:
            found.append((length, centre, direction))
    return found


def _pieces(small: FloatArray, sky: BoolArray | None) -> BoolArray | None:
    """Return the bright ridge pieces in the sky that are too large to be stars."""
    v = np.sqrt(small.max(axis=2))
    ridge = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    if sky is not None:
        sky = (
            cv2.erode(sky.astype(np.uint8), np.ones((2 * MARGIN + 1, 2 * MARGIN + 1), np.uint8)) > 0
        )
        if not sky.any():
            return None
    sample = ridge if sky is None else ridge[sky]
    med = float(np.median(sample))
    sigma = 1.4826 * float(np.median(np.abs(sample - med)))
    bright = ridge > med + SIGMA * sigma
    if sky is not None:
        bright &= sky
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), connectivity=8)
    big = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= PIECE
    big[0] = False
    return cast(BoolArray, big[labels])


def _working_copy(
    pixels: Pixels, sky_mask: SkyMask | None
) -> tuple[FloatArray, BoolArray | None, int]:
    """Return the reduced image, its sky plane and the reduction factor."""
    height, width = pixels.shape[:2]
    factor = max(1, math.ceil(max(height, width) / REACH))
    small = cast(NDArray[np.floating], pixels)
    if factor > 1:
        small = cast(
            NDArray[np.floating],
            cv2.resize(pixels, (width // factor, height // factor), interpolation=cv2.INTER_AREA),
        )
    small = small.reshape(*small.shape[:2], -1)
    sky: BoolArray | None = None
    if sky_mask is not None:
        sky = sky_mask.region((0, 0, width, height), factor)[: small.shape[0], : small.shape[1]]
    return small, sky, factor


def detect_meteors(pixels: Pixels, sky_mask: SkyMask | None = None) -> tuple[Meteor, ...]:
    """Find straight meteor trails in linear pixels, longest first, in full-image coordinates."""
    small, sky, factor = _working_copy(pixels, sky_mask)
    pieces = _pieces(small, sky)
    if pieces is None or not pieces.any():
        return ()
    mask = pieces.astype(np.float32)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        layers: Layers = list(pool.map(partial(_opened, mask), range(ANGLES)))
        groups = pool.map(partial(_group_candidates, layers, pieces), range(0, ANGLES, 2))
        candidates = [c for group in groups for c in group]
    meteors: list[Meteor] = []
    for length, centre, direction in _distinct(candidates):
        ends = [(centre + sign * direction * length / 2 + 0.5) * factor - 0.5 for sign in (-1, 1)]
        (x0, y0), (x1, y1) = ends
        if math.hypot(x1 - x0, y1 - y0) < 1 or not np.isfinite([x0, y0, x1, y1]).all():
            continue
        start, end = (float(x0), float(y0)), (float(x1), float(y1))
        meteor = measured_meteor(pixels, start, end)
        if meteor.width > BLOATED and meteor_peak(meteor, pixels) < SATURATED:
            continue
        meteors.append(meteor)
    return tuple(meteors)
