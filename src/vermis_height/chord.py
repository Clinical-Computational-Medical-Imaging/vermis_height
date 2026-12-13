"""The centroid-chord measurement rule (paper Sec. 2.4) and its variants.

Given a binary vermis mask:

    1. keep the largest connected component and fill holes
    2. map pixel centres to world coordinates (mm) with the image affine
    3. the long axis is the first principal axis of the pixel coordinates,
       limited to +-max_axis_angle (default 20 deg) from the image vertical
    4. VH = length of the line through the mask centroid along that axis
       that lies inside the mask

Variants reported alongside (paper Sec. 3.3), all on the same mask:

    height_extent_mm            extent of the mask projected onto the axis
    height_longest_mm           longest straight line inside the mask
                                within +-20 deg of the image vertical
    height_longest_parallel_mm  longest line inside the mask parallel to
                                the measurement axis (not bound to the
                                centroid)
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


# image vertical +- this angle: the window for the principal axis
DEFAULT_MAX_AXIS_ANGLE = 20.0

# window around the image vertical for the "longest line" variant
DEFAULT_LONGEST_WINDOW = 20.0

# height / ap below this -> principal axis is poorly defined (flag only)
MIN_ELONGATION = 1.2


# ============================================================
# Clean mask
# ============================================================

def largest_component_filled(mask: np.ndarray) -> Tuple[np.ndarray, int, float]:
    """
    Returns (cleaned mask, number of components, fraction of the
    original foreground that the kept component makes up).
    """

    mask = mask.astype(bool)
    mask_u8 = np.ascontiguousarray(mask, dtype=np.uint8)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return np.zeros_like(mask, dtype=bool), 0, 0.0

    largest = max(contours, key=cv2.contourArea)

    filled = np.zeros_like(mask_u8)
    cv2.drawContours(filled, [largest], -1, 1, thickness=cv2.FILLED)

    kept = filled.astype(bool)

    fraction = float((kept & mask).sum()) / float(mask.sum())

    return kept, len(contours), fraction


# ============================================================
# Geometry
# ============================================================

def clamp_axis(
    major_axis: np.ndarray,
    A: np.ndarray,
    vertical_axis: int,
    max_axis_angle: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Returns (major axis, minor axis, signed angle of the unclamped major
    axis from the image vertical in degrees).

    The image vertical is the world direction of array axis
    `vertical_axis` (0 = rows for DICOM-layout label maps). If
    max_axis_angle is set, the major axis is rotated in the slice plane
    to at most that angle from the vertical.
    """

    e1 = A[:, vertical_axis] / np.linalg.norm(A[:, vertical_axis])

    other = A[:, 1 - vertical_axis]
    e2 = other - (other @ e1) * e1
    e2 /= np.linalg.norm(e2)

    a, b = major_axis @ e1, major_axis @ e2

    angle = np.degrees(np.arctan2(b, a))

    # an axis has no direction: fold into [-90, 90]
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180

    used = angle if max_axis_angle is None else float(np.clip(angle, -max_axis_angle, max_axis_angle))

    th = np.radians(used)

    major = np.cos(th) * e1 + np.sin(th) * e2
    minor = -np.sin(th) * e1 + np.cos(th) * e2

    return major, minor, float(angle)


def sample_positions(anchor_mm: float, reach_mm: float, step: float) -> np.ndarray:
    """
    Positions -anchor + i * step covering at least [-reach, +reach].

    The lattice is anchored at -anchor_mm so that results are identical to
    the original implementation (which walked np.arange(-anchor, anchor +
    step, step)) whenever that range was long enough; it is only extended
    outwards by whole steps where the line would otherwise have been cut
    short (possible for axes far from the vertical).
    """

    n = len(np.arange(-anchor_mm, anchor_mm + step, step))
    extra = max(0, int(np.ceil((reach_mm - anchor_mm) / step)))

    return -anchor_mm + step * np.arange(-extra, n + extra)


def chord_through(
    mask: np.ndarray,
    A: np.ndarray,
    t: np.ndarray,
    centroid: np.ndarray,
    direction: np.ndarray,
    max_length_mm: float,
    reach_mm: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Walks the line centroid + s * direction and returns (s_min, s_max),
    the outermost points of the line that fall inside the mask, i.e.
    where it enters and leaves the vermis contour.
    """

    step = 0.25 * min(np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1]))

    s = sample_positions(max_length_mm, reach_mm or max_length_mm, step)

    points = centroid + s[:, None] * direction

    pixels = np.rint((points - t) @ np.linalg.pinv(A).T).astype(int)

    rows, cols = pixels[:, 0], pixels[:, 1]

    valid = (rows >= 0) & (rows < mask.shape[0]) & (cols >= 0) & (cols < mask.shape[1])

    inside = np.zeros(len(s), dtype=bool)
    inside[valid] = mask[rows[valid], cols[valid]]

    if not inside.any():
        return 0.0, 0.0

    return float(s[inside].min()), float(s[inside].max())


def longest_chord(
    mask: np.ndarray,
    A: np.ndarray,
    vertical_axis: int = 0,
    window_deg: float = DEFAULT_LONGEST_WINDOW,
    step_deg: float = 1.0,
) -> dict:
    """
    Longest straight line that lies completely inside the mask, searched
    over directions within +-window_deg of the image vertical.

    The mask is resampled to isotropic pixels, then rotated in steps of
    step_deg so that each candidate direction becomes vertical; the
    longest vertical run of mask pixels in any column is the longest
    chord in that direction (edge to edge, in whole pixels).

    Returns length (mm), angle from the vertical (deg) and the end points
    in (row, col) of the input array.
    """

    spacing_v = float(np.linalg.norm(A[:, vertical_axis]))
    spacing_h = float(np.linalg.norm(A[:, 1 - vertical_axis]))

    image = mask if vertical_axis == 0 else mask.T

    ys, xs = np.nonzero(image)

    y0, x0 = ys.min(), xs.min()

    crop = image[y0:ys.max() + 1, x0:xs.max() + 1].astype(np.uint8)

    iso = min(spacing_v, spacing_h)

    scale_v, scale_h = spacing_v / iso, spacing_h / iso

    iso_crop = cv2.resize(
        crop,
        (max(1, int(round(crop.shape[1] * scale_h))), max(1, int(round(crop.shape[0] * scale_v)))),
        interpolation=cv2.INTER_NEAREST,
    )

    pad = int(np.hypot(*iso_crop.shape)) // 2 + 2
    big = np.pad(iso_crop, pad)

    center = (big.shape[1] / 2.0, big.shape[0] / 2.0)

    best = None

    for angle in np.arange(-window_deg, window_deg + 1e-9, step_deg):

        # rotating by -angle turns the direction `angle` into the vertical
        M = cv2.getRotationMatrix2D(center, -float(angle), 1.0)

        rotated = cv2.warpAffine(big, M, big.shape[::-1], flags=cv2.INTER_NEAREST) > 0

        # vertical runs of mask pixels: +1 where a run starts, -1 after it ends
        edges = np.diff(np.pad(rotated, ((1, 1), (0, 0))).astype(np.int8), axis=0).T

        starts = np.nonzero(edges == 1)
        ends = np.nonzero(edges == -1)

        if len(starts[0]) == 0:
            continue

        lengths = ends[1] - starts[1]

        i = int(np.argmax(lengths))

        if best is None or lengths[i] > best[0]:
            best = (int(lengths[i]), M, starts[0][i], starts[1][i], ends[1][i])

    if best is None:
        return {"length_mm": 0.0, "angle_deg": np.nan, "line": None}

    n_pixels, M, column, row_start, row_end = best

    # run end points (pixel edges) back to the input array's (row, col)
    M_inv = cv2.invertAffineTransform(M)

    points = []

    for row in (row_start - 0.5, row_end - 0.5):

        x, y = M_inv @ np.array([column, row, 1.0])

        r = (y - pad + 0.5) / scale_v - 0.5 + y0
        c = (x - pad + 0.5) / scale_h - 0.5 + x0

        points.append(np.array([r, c]) if vertical_axis == 0 else np.array([c, r]))

    top, bottom = sorted(points, key=lambda p: p[vertical_axis])

    d_v = (bottom[vertical_axis] - top[vertical_axis]) * spacing_v
    d_h = (top[1 - vertical_axis] - bottom[1 - vertical_axis]) * spacing_h

    return {
        "length_mm": n_pixels * iso,
        "angle_deg": float(np.degrees(np.arctan2(d_h, d_v))),
        "line": [top, bottom],
    }


def longest_parallel_chord(
    mask: np.ndarray,
    A: np.ndarray,
    t: np.ndarray,
    centroid: np.ndarray,
    direction: np.ndarray,
    normal: np.ndarray,
    reach_mm: float,
    full_reach_mm: Optional[float] = None,
) -> dict:
    """
    Longest line parallel to `direction` that lies completely inside the
    mask: lines centroid + o * normal + s * direction are sampled for
    offsets o across the whole vermis, and the longest unbroken run of
    samples inside the mask is taken (a line crossing the fourth-ventricle
    notch is split there, not bridged).
    """

    step = 0.25 * min(np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1]))

    s = sample_positions(reach_mm, full_reach_mm or reach_mm, step)
    offsets = sample_positions(reach_mm, full_reach_mm or reach_mm, 2 * step)

    points = (
        centroid[None, None, :]
        + offsets[:, None, None] * normal[None, None, :]
        + s[None, :, None] * direction[None, None, :]
    )

    pixels = np.rint((points - t) @ np.linalg.pinv(A).T).astype(int)

    rows, cols = pixels[..., 0], pixels[..., 1]

    valid = (rows >= 0) & (rows < mask.shape[0]) & (cols >= 0) & (cols < mask.shape[1])

    inside = np.zeros(valid.shape, dtype=bool)
    inside[valid] = mask[rows[valid], cols[valid]]

    # runs of inside samples per line: +1 where a run starts, -1 after it ends
    edges = np.diff(np.pad(inside, ((0, 0), (1, 1))).astype(np.int8), axis=1)

    starts = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)

    if len(starts[0]) == 0:
        return {"length_mm": 0.0, "offset_mm": np.nan, "line": None}

    lengths = ends[1] - starts[1]

    i = int(np.argmax(lengths))

    line_index, first, last = starts[0][i], starts[1][i], ends[1][i] - 1

    A_pinv = np.linalg.pinv(A)

    def to_pixel(world_point):
        return A_pinv @ (world_point - t)

    base = centroid + offsets[line_index] * normal

    return {
        "length_mm": float(s[last] - s[first]),
        "offset_mm": float(offsets[line_index]),
        "line": [to_pixel(base + s[first] * direction), to_pixel(base + s[last] * direction)],
    }


# ============================================================
# Measurement
# ============================================================

def measure_vermis(
    mask: np.ndarray,
    A: np.ndarray,
    t: np.ndarray,
    method: str = "chord",
    max_axis_angle: Optional[float] = DEFAULT_MAX_AXIS_ANGLE,
    vertical_axis: int = 0,
    longest_window: float = DEFAULT_LONGEST_WINDOW,
    legacy_reach: bool = False,
) -> dict:
    """
    Measure a cleaned binary mask (see largest_component_filled).

    method = "chord":  VH = length of the line through the centroid along
                       the axis that lies inside the mask (default; the
                       centroid chord of the paper)
    method = "extent": distance between the two outermost mask points
                       projected onto the axis

    max_axis_angle = None leaves the principal axis free.

    legacy_reach = True reproduces the version used for the paper, which
    walked the lines only up to the largest single coordinate of the mask
    (+1 mm) from the centroid. For axes far from the vertical this could
    cut a line short; within the +-20 deg window the centroid chord is
    unaffected (identical results on all study images).
    """

    rows, cols = np.nonzero(mask)

    centers = np.stack([rows, cols], axis=1).astype(np.float64)

    world_centers = centers @ A.T + t

    centroid = world_centers.mean(axis=0)

    # principal axes of the (planar) point cloud; the third component is
    # ~0 since all points lie in the slice plane
    _, _, vt = np.linalg.svd(world_centers - centroid, full_matrices=False)

    major_axis, minor_axis, pca_angle = clamp_axis(vt[0], A, vertical_axis, max_axis_angle)

    # project pixel corners (not centres) to get the true extent
    offsets = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])

    corners = (centers[:, np.newaxis, :] + offsets[np.newaxis]).reshape(-1, 2)

    world_corners = corners @ A.T + t - centroid

    proj_major = world_corners @ major_axis
    proj_minor = world_corners @ minor_axis

    extent_major = (float(proj_major.min()), float(proj_major.max()))
    extent_minor = (float(proj_minor.min()), float(proj_minor.max()))

    # sampling lattice anchor (as in the original implementation) and the
    # distance that is certainly outside the vermis in every direction
    reach = float(np.abs(world_corners).max()) + 1.0
    full_reach = reach if legacy_reach else float(np.linalg.norm(world_corners, axis=1).max()) + 1.0

    if method == "chord":

        span_major = chord_through(mask, A, t, centroid, major_axis, reach, full_reach)
        span_minor = chord_through(mask, A, t, centroid, minor_axis, reach, full_reach)

    elif method == "extent":

        span_major, span_minor = extent_major, extent_minor

    else:

        raise ValueError(f"Unknown method {method!r}")

    height_mm = span_major[1] - span_major[0]
    ap_mm = span_minor[1] - span_minor[0]

    pixel_area_mm2 = float(np.linalg.norm(np.cross(A[:, 0], A[:, 1])))

    # measurement line end points, back in (row, col) for plotting
    A_pinv = np.linalg.pinv(A)

    def to_pixel(world_point):
        return A_pinv @ (world_point - t)

    height_line = [to_pixel(centroid + major_axis * s) for s in span_major]
    ap_line = [to_pixel(centroid + minor_axis * s) for s in span_minor]

    longest = longest_chord(mask, A, vertical_axis, longest_window)

    parallel = longest_parallel_chord(mask, A, t, centroid, major_axis, minor_axis, reach, full_reach)

    return {
        "height_mm": height_mm,
        "ap_mm": ap_mm,
        "height_extent_mm": extent_major[1] - extent_major[0],
        "height_longest_mm": longest["length_mm"],
        "longest_angle_deg": longest["angle_deg"],
        "longest_line": longest["line"],
        "height_longest_parallel_mm": parallel["length_mm"],
        "longest_parallel_offset_mm": parallel["offset_mm"],
        "longest_parallel_line": parallel["line"],
        "area_mm2": float(len(rows)) * pixel_area_mm2,
        "elongation": height_mm / ap_mm if ap_mm > 0 else np.nan,
        "pca_angle_deg": pca_angle,
        "axis_clamped": max_axis_angle is not None and abs(pca_angle) > max_axis_angle,
        "height_line": height_line,
        "ap_line": ap_line,
    }


def measure_label(
    label: np.ndarray,
    A: np.ndarray,
    t: np.ndarray,
    label_id: int,
    qc_path: Optional[Path] = None,
    background: Optional[np.ndarray] = None,
    **options,
) -> dict:
    """
    Clean the mask of `label_id`, measure it and return one flat record
    (no arrays) for a results table. options: see measure_vermis.
    """

    spacing_row_mm = float(np.linalg.norm(A[:, 0]))
    spacing_col_mm = float(np.linalg.norm(A[:, 1]))

    record = {"spacing_row_mm": spacing_row_mm, "spacing_col_mm": spacing_col_mm}

    raw_mask = label == label_id

    if not raw_mask.any():
        return {**record, "success": False, "reason": f"no label {label_id}"}

    kept_mask, n_components, kept_fraction = largest_component_filled(raw_mask)

    result = measure_vermis(kept_mask, A, t, **options)

    flags = []

    if n_components > 1:
        flags.append("multiple_components")

    if result["elongation"] < MIN_ELONGATION:
        flags.append("axis_unstable")

    if result["axis_clamped"]:
        flags.append("axis_clamped")

    if np.isclose(spacing_row_mm, 1.0) and np.isclose(spacing_col_mm, 1.0):
        flags.append("spacing_uncalibrated")

    if qc_path is not None:
        save_qc_plot(raw_mask, kept_mask, result, qc_path, background)

    keys = (
        "height_mm", "ap_mm", "height_extent_mm", "height_longest_mm", "longest_angle_deg",
        "height_longest_parallel_mm", "longest_parallel_offset_mm", "area_mm2", "elongation",
        "pca_angle_deg", "axis_clamped",
    )

    return {
        **record,
        "success": True,
        **{k: result[k] for k in keys},
        "n_components": n_components,
        "kept_fraction": kept_fraction,
        "flags": ",".join(flags),
    }


# ============================================================
# QC plot
# ============================================================

def save_qc_plot(
    raw_mask: np.ndarray,
    kept_mask: np.ndarray,
    result: dict,
    output_path: Path,
    background: Optional[np.ndarray] = None,
):
    """
    Mask (or its contour on a grayscale background) with the chord (red),
    its perpendicular (blue), the longest line (white) and the longest
    parallel line (orange), drawn in array (row, col) layout.
    """

    h, w = raw_mask.shape

    scale = max(1, 900 // max(h, w))

    if background is None:

        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[raw_mask] = (80, 80, 80)
        canvas[kept_mask] = (160, 160, 160)

        canvas = cv2.resize(canvas, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    else:

        canvas = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
        canvas = cv2.resize(canvas, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

        for mask, color in ((raw_mask & ~kept_mask, (0, 200, 255)), (kept_mask, (0, 255, 0))):

            mask_up = cv2.resize(mask.astype(np.uint8), (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(mask_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas, contours, -1, color, 1)

    def to_xy(p):
        row, col = p
        return (int(round((col + 0.5) * scale)), int(round((row + 0.5) * scale)))

    for key, color, width in (
        ("height_line", (0, 0, 255), 2),
        ("ap_line", (255, 128, 0), 2),
        ("longest_line", (255, 255, 255), 1),
        ("longest_parallel_line", (0, 165, 255), 1),
    ):
        if result.get(key) is not None:
            a, b = result[key]
            cv2.line(canvas, to_xy(a), to_xy(b), color, width)

    text = (
        f"height {result['height_mm']:.1f} mm   ap {result['ap_mm']:.1f} mm   "
        f"longest {result['height_longest_mm']:.1f} mm   parallel {result['height_longest_parallel_mm']:.1f} mm"
    )
    cv2.putText(canvas, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), canvas)
