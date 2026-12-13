"""Segmentation overlap between two masks on the same pixel grid."""

import cv2
import numpy as np
from scipy.spatial import cKDTree


def boundary_points_mm(mask: np.ndarray, spacing_row: float, spacing_col: float) -> np.ndarray:
    """All contour pixels of a mask as (x_mm, y_mm)."""

    contours, _ = cv2.findContours(
        np.ascontiguousarray(mask, dtype=np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE,
    )

    points = np.concatenate([c[:, 0, :] for c in contours]).astype(np.float64)

    # contour points are (x=col, y=row)
    return points * np.array([spacing_col, spacing_row])


def overlap_scores(reference: np.ndarray, test: np.ndarray, spacing_row: float, spacing_col: float) -> dict:
    """
    Dice-Sorensen coefficient, IoU and boundary distances (mm) between two
    boolean masks. HD95 is the 95th percentile of the pooled distances
    from each boundary to the other.
    """

    a, b = reference.astype(bool), test.astype(bool)

    intersection = (a & b).sum()
    total = a.sum() + b.sum()

    scores = {
        "dice": 2 * intersection / total if total else np.nan,
        "iou": intersection / (a | b).sum() if total else np.nan,
        "hd95_mm": np.nan,
        "assd_mm": np.nan,
    }

    if a.any() and b.any():

        pa = boundary_points_mm(a, spacing_row, spacing_col)
        pb = boundary_points_mm(b, spacing_row, spacing_col)

        distances = np.concatenate([cKDTree(pb).query(pa)[0], cKDTree(pa).query(pb)[0]])

        scores["hd95_mm"] = float(np.percentile(distances, 95))
        scores["assd_mm"] = float(distances.mean())

    return scores
