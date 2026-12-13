"""The centroid-chord measurement rule (paper Sec. 2.4).

Given a binary vermis mask:

    1. keep the largest connected component and fill holes
    2. map pixel centres to world coordinates (mm) with the image affine
    3. the long axis is the first principal axis of the pixel coordinates,
       limited to +-20 deg from the image vertical
    4. VH = length of the line through the mask centroid along that axis
       that lies inside the mask
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


# image vertical +- this angle: the window for the principal axis
MAX_AXIS_ANGLE = 20.0

# array axis that is the image vertical (rows for DICOM-layout label maps)
VERTICAL_AXIS = 0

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
    vertical_axis: int = VERTICAL_AXIS,
    max_axis_angle: float = MAX_AXIS_ANGLE,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Returns (major axis, minor axis, signed angle of the unclamped major
    axis from the image vertical in degrees).

    The image vertical is the world direction of array axis
    `vertical_axis` (0 = rows for DICOM-layout label maps). The major axis
    is rotated in the slice plane to at most max_axis_angle from the
    vertical.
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

    used = float(np.clip(angle, -max_axis_angle, max_axis_angle))

    th = np.radians(used)

    major = np.cos(th) * e1 + np.sin(th) * e2
    minor = -np.sin(th) * e1 + np.cos(th) * e2

    return major, minor, float(angle)


def sample_positions(anchor_mm: float, reach_mm: float, step: float) -> np.ndarray:
    """
    Positions -anchor + i * step covering at least [-reach, +reach].

    The lattice is anchored at -anchor_mm (the largest single coordinate
    of the mask + 1 mm, as in the implementation used for the paper) and
    extended outwards by whole steps up to reach_mm, so that a line can
    never be cut short inside the mask.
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


# ============================================================
# Measurement
# ============================================================

def measure_vermis(mask: np.ndarray, A: np.ndarray, t: np.ndarray) -> dict:
    """
    Centroid chord of a cleaned binary mask (see largest_component_filled):
    VH = length of the line through the centroid along the principal axis
    (limited to +-20 deg from the image vertical) that lies inside the
    mask; AP = the same along the perpendicular.
    """

    rows, cols = np.nonzero(mask)

    centers = np.stack([rows, cols], axis=1).astype(np.float64)

    world_centers = centers @ A.T + t

    centroid = world_centers.mean(axis=0)

    # principal axes of the (planar) point cloud; the third component is
    # ~0 since all points lie in the slice plane
    _, _, vt = np.linalg.svd(world_centers - centroid, full_matrices=False)

    major_axis, minor_axis, pca_angle = clamp_axis(vt[0], A)

    # pixel corners relative to the centroid
    offsets = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])

    corners = (centers[:, np.newaxis, :] + offsets[np.newaxis]).reshape(-1, 2)

    world_corners = corners @ A.T + t - centroid

    # sampling lattice anchor and the distance that is certainly outside
    # the vermis in every direction
    anchor = float(np.abs(world_corners).max()) + 1.0
    reach = float(np.linalg.norm(world_corners, axis=1).max()) + 1.0

    span_major = chord_through(mask, A, t, centroid, major_axis, anchor, reach)
    span_minor = chord_through(mask, A, t, centroid, minor_axis, anchor, reach)

    height_mm = span_major[1] - span_major[0]
    ap_mm = span_minor[1] - span_minor[0]

    pixel_area_mm2 = float(np.linalg.norm(np.cross(A[:, 0], A[:, 1])))

    # measurement line end points, back in (row, col) for plotting
    A_pinv = np.linalg.pinv(A)

    def to_pixel(world_point):
        return A_pinv @ (world_point - t)

    return {
        "height_mm": height_mm,
        "ap_mm": ap_mm,
        "area_mm2": float(len(rows)) * pixel_area_mm2,
        "elongation": height_mm / ap_mm if ap_mm > 0 else np.nan,
        "pca_angle_deg": pca_angle,
        "axis_clamped": abs(pca_angle) > MAX_AXIS_ANGLE,
        "height_line": [to_pixel(centroid + major_axis * x) for x in span_major],
        "ap_line": [to_pixel(centroid + minor_axis * x) for x in span_minor],
    }


def measure_label(
    label: np.ndarray,
    A: np.ndarray,
    t: np.ndarray,
    label_id: int,
    qc_path: Optional[Path] = None,
    background: Optional[np.ndarray] = None,
) -> dict:
    """
    Clean the mask of `label_id`, measure it and return one flat record
    (no arrays) for a results table.
    """

    spacing_row_mm = float(np.linalg.norm(A[:, 0]))
    spacing_col_mm = float(np.linalg.norm(A[:, 1]))

    record = {"spacing_row_mm": spacing_row_mm, "spacing_col_mm": spacing_col_mm}

    raw_mask = label == label_id

    if not raw_mask.any():
        return {**record, "success": False, "reason": f"no label {label_id}"}

    kept_mask, n_components, kept_fraction = largest_component_filled(raw_mask)

    result = measure_vermis(kept_mask, A, t)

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

    keys = ("height_mm", "ap_mm", "area_mm2", "elongation", "pca_angle_deg", "axis_clamped")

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
    Mask (or its contour on a grayscale background) with the chord (red)
    and its perpendicular (blue), drawn in array (row, col) layout.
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
    ):
        if result.get(key) is not None:
            a, b = result[key]
            cv2.line(canvas, to_xy(a), to_xy(b), color, width)

    text = f"height {result['height_mm']:.1f} mm   ap {result['ap_mm']:.1f} mm"
    cv2.putText(canvas, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), canvas)
