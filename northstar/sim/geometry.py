"""2D geometry primitives: rotations, oriented boxes, ray casting.

Coordinate system: metres, ``x`` to the right, ``y`` up, heading measured
counter-clockwise from the +x axis. The renderer flips ``y`` for the screen.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

EPS = 1e-9


def wrap_angle(angle: float) -> float:
    """Wrap an angle into ``[-pi, pi)``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def obb_corners(cx: float, cy: float, heading: float, length: float, width: float) -> np.ndarray:
    """Return the four corners of an oriented box as ``(4, 2)``."""
    hl, hw = length * 0.5, width * 0.5
    c, s = math.cos(heading), math.sin(heading)
    # forward axis u = (c, s), left axis v = (-s, c)
    return np.array(
        [
            [cx + c * hl - s * hw, cy + s * hl + c * hw],
            [cx + c * hl + s * hw, cy + s * hl - c * hw],
            [cx - c * hl + s * hw, cy - s * hl - c * hw],
            [cx - c * hl - s * hw, cy - s * hl + c * hw],
        ],
        dtype=np.float64,
    )


def box_corners(box, inflate: float = 0.0) -> np.ndarray:
    """Corners of an axis-aligned box ``(x0, y0, x1, y1)``."""
    x0, y0, x1, y1 = box
    return np.array(
        [
            [x0 - inflate, y0 - inflate],
            [x1 + inflate, y0 - inflate],
            [x1 + inflate, y1 + inflate],
            [x0 - inflate, y1 + inflate],
        ],
        dtype=np.float64,
    )


def obb_vs_boxes(
    cx: float,
    cy: float,
    heading: float,
    length: float,
    width: float,
    boxes: np.ndarray,
) -> np.ndarray:
    """Boolean mask of axis-aligned ``boxes`` overlapping an oriented box.

    Separating axis theorem over four axes (two from each rectangle).
    """
    if boxes.size == 0:
        return np.zeros(0, dtype=bool)
    hl, hw = length * 0.5, width * 0.5
    c, s = math.cos(heading), math.sin(heading)

    wx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    wy = (boxes[:, 1] + boxes[:, 3]) * 0.5
    ex = (boxes[:, 2] - boxes[:, 0]) * 0.5
    ey = (boxes[:, 3] - boxes[:, 1]) * 0.5
    dx = cx - wx
    dy = cy - wy

    overlap = np.ones(boxes.shape[0], dtype=bool)
    for ax, ay in ((1.0, 0.0), (0.0, 1.0), (c, s), (-s, c)):
        r_car = hl * abs(ax * c + ay * s) + hw * abs(-ax * s + ay * c)
        r_wall = ex * abs(ax) + ey * abs(ay)
        distance = np.abs(dx * ax + dy * ay)
        overlap &= distance < (r_car + r_wall - 1e-9)
    return overlap


def boxes_within(
    cx: float, cy: float, radius: float, boxes: np.ndarray
) -> np.ndarray:
    """Broad-phase filter: indices of boxes whose bounding box is within ``radius``."""
    if boxes.size == 0:
        return np.zeros(0, dtype=int)
    mask = (
        (boxes[:, 2] >= cx - radius)
        & (boxes[:, 0] <= cx + radius)
        & (boxes[:, 3] >= cy - radius)
        & (boxes[:, 1] <= cy + radius)
    )
    return np.flatnonzero(mask)


def point_in_boxes(x: float, y: float, boxes: np.ndarray, inflate: float = 0.0) -> np.ndarray:
    """Boolean mask of boxes containing ``(x, y)`` (optionally inflated)."""
    if boxes.size == 0:
        return np.zeros(0, dtype=bool)
    return (
        (x >= boxes[:, 0] - inflate)
        & (x <= boxes[:, 2] + inflate)
        & (y >= boxes[:, 1] - inflate)
        & (y <= boxes[:, 3] + inflate)
    )


def point_blocked(x: float, y: float, boxes: np.ndarray, inflate: float = 0.0) -> bool:
    return bool(point_in_boxes(x, y, boxes, inflate).any())


def segments_from_boxes(boxes: np.ndarray) -> np.ndarray:
    """Convert axis-aligned boxes to a ``(M, 4)`` array of wall segments."""
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    x0 = boxes[:, 0]
    y0 = boxes[:, 1]
    x1 = boxes[:, 2]
    y1 = boxes[:, 3]
    segments = np.empty((boxes.shape[0] * 4, 4), dtype=np.float64)
    segments[0::4] = np.stack([x0, y0, x1, y0], axis=1)  # bottom
    segments[1::4] = np.stack([x1, y0, x1, y1], axis=1)  # right
    segments[2::4] = np.stack([x1, y1, x0, y1], axis=1)  # top
    segments[3::4] = np.stack([x0, y1, x0, y0], axis=1)  # left
    return segments


def segment_bounds(segments: np.ndarray) -> np.ndarray:
    """Bounding boxes ``(minx, miny, maxx, maxy)`` for each segment."""
    if segments.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    return np.stack(
        [
            np.minimum(segments[:, 0], segments[:, 2]),
            np.minimum(segments[:, 1], segments[:, 3]),
            np.maximum(segments[:, 0], segments[:, 2]),
            np.maximum(segments[:, 1], segments[:, 3]),
        ],
        axis=1,
    )


def raycast(
    origin: Tuple[float, float],
    directions: np.ndarray,
    segments: np.ndarray,
    max_range: float,
    seg_bounds: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cast rays against wall segments.

    Parameters
    ----------
    origin:
        Ray origin ``(x, y)``.
    directions:
        ``(R, 2)`` array of unit directions.
    segments:
        ``(M, 4)`` array of ``[x1, y1, x2, y2]`` wall segments.
    max_range:
        Distances are clamped to this value.
    seg_bounds:
        Optional pre-computed bounding boxes for a broad-phase filter.

    Returns
    -------
    distances:
        ``(R,)`` nearest hit distance per ray (``max_range`` when no hit).
    hits:
        ``(R,)`` boolean mask telling whether a segment was actually hit.
    """
    directions = np.asarray(directions, dtype=np.float64).reshape(-1, 2)
    num_rays = directions.shape[0]
    distances = np.full(num_rays, float(max_range), dtype=np.float64)
    if segments.size == 0 or num_rays == 0:
        return distances, np.zeros(num_rays, dtype=bool)

    ox, oy = float(origin[0]), float(origin[1])
    segs = segments
    if seg_bounds is not None and seg_bounds.size:
        keep = (
            (seg_bounds[:, 2] >= ox - max_range)
            & (seg_bounds[:, 0] <= ox + max_range)
            & (seg_bounds[:, 3] >= oy - max_range)
            & (seg_bounds[:, 1] <= oy + max_range)
        )
        segs = segs[keep]
        if segs.size == 0:
            return distances, np.zeros(num_rays, dtype=bool)

    ax = segs[:, 0]
    ay = segs[:, 1]
    ex = segs[:, 2] - ax
    ey = segs[:, 3] - ay
    # p = origin - segment start, (M, 2)
    px = ox - ax
    py = oy - ay

    dx = directions[:, 0:1]  # (R, 1)
    dy = directions[:, 1:2]
    ex_b = ex[None, :]
    ey_b = ey[None, :]
    denom = dx * ey_b - dy * ex_b  # (R, M) cross(D, E)
    pxe = px[None, :] * ey_b - py[None, :] * ex_b  # cross(p, E)
    pxd = px[None, :] * dy - py[None, :] * dx  # cross(p, D)

    with np.errstate(divide="ignore", invalid="ignore"):
        t = -pxe / denom
        u = -pxd / denom

    valid = (
        (np.abs(denom) > 1e-12)
        & (t >= 0.0)
        & (t <= max_range)
        & (u >= 0.0)
        & (u <= 1.0)
    )
    t = np.where(valid, t, np.inf)
    nearest = t.min(axis=1)
    hit = np.isfinite(nearest)
    distances = np.where(hit, nearest, float(max_range))
    return distances, hit


def angle_difference(target: float, reference: float) -> float:
    """Signed shortest rotation from ``reference`` to ``target``."""
    return wrap_angle(target - reference)
