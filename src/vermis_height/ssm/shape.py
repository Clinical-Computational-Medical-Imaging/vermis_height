"""Contour sampling and Procrustes alignment shared by the SSM steps.

Landmark coordinates: the label maps of ssm.preprocess are stored
transposed (W, H), so a landmark (x, y) read from them is (image row,
image column) of the 224 x 224 grid.
"""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


GPA_MAX_ITERS = 100
GPA_TOL = 1e-8


# ============================================================
# Contours
# ============================================================

def resample_contour(contour: np.ndarray, n_points: int) -> Optional[np.ndarray]:
    """
    Resample a closed polyline (M, 2) to n_points, equally spaced by arc
    length, starting from the contour's first point.
    """

    closed = np.vstack([contour, contour[0]])

    seg_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum_length = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_length = cum_length[-1]

    if total_length == 0:
        return None

    sample_dist = np.linspace(0, total_length, n_points, endpoint=False)

    resampled = np.empty((n_points, 2), dtype=np.float64)

    for i, d in enumerate(sample_dist):

        idx = np.searchsorted(cum_length, d, side="right") - 1
        idx = int(np.clip(idx, 0, len(seg_lengths) - 1))

        seg_len = seg_lengths[idx]
        t = 0.0 if seg_len == 0 else (d - cum_length[idx]) / seg_len

        resampled[i] = closed[idx] + t * (closed[idx + 1] - closed[idx])

    return resampled


def extract_border_points(label_2d: np.ndarray, n_points: int, target_label: int) -> Optional[np.ndarray]:
    """
    Outer border of the largest region with value `target_label` as an
    ordered, closed set of n_points points (equally spaced by arc length),
    in the label map's own (x, y) pixel coordinates.
    """

    mask = (label_2d == target_label).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)

    if len(contour) < 3:
        return None

    return resample_contour(contour, n_points)


def contour_arc_length(contour: np.ndarray) -> float:

    closed = np.vstack([contour, contour[0]])

    return float(np.sum(np.linalg.norm(np.diff(closed, axis=0), axis=1)))


# ============================================================
# Procrustes
# ============================================================

def procrustes_align(shape: np.ndarray, reference: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """
    Similarity-align `shape` onto `reference` (translation, rotation,
    uniform scale, no reflection), matched point-for-point by index:

        aligned = scale * (shape - shape_mean) @ R + reference_mean
    """

    shape_mean = shape.mean(axis=0)
    reference_mean = reference.mean(axis=0)

    shape_c = shape - shape_mean
    ref_c = reference - reference_mean

    norm_shape = np.linalg.norm(shape_c)
    norm_ref = np.linalg.norm(ref_c)

    if norm_shape == 0 or norm_ref == 0:
        return shape.copy(), {"R": np.eye(2), "scale": 1.0, "shape_mean": shape_mean, "reference_mean": reference_mean}

    shape_n = shape_c / norm_shape
    ref_n = ref_c / norm_ref

    U, S, Vt = np.linalg.svd(shape_n.T @ ref_n)
    R = U @ Vt

    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt

    scale = S.sum() * (norm_ref / norm_shape)

    aligned = (shape_n @ R) * scale * norm_shape + reference_mean

    return aligned, {"R": R, "scale": scale, "shape_mean": shape_mean, "reference_mean": reference_mean}


def generalized_procrustes_analysis(
    shapes: List[np.ndarray],
    max_iters: int = GPA_MAX_ITERS,
    tol: float = GPA_TOL,
) -> Tuple[np.ndarray, List[np.ndarray], List[Dict]]:
    """
    Iteratively align all shapes to their (unit-norm, centred) mean until
    it stabilises. Returns (mean_shape, aligned_shapes, transforms).
    """

    mean_shape = shapes[0] - shapes[0].mean(axis=0)
    norm = np.linalg.norm(mean_shape)
    if norm > 0:
        mean_shape = mean_shape / norm

    aligned, transforms = list(shapes), []

    for iteration in range(max_iters):

        results = [procrustes_align(s, mean_shape) for s in shapes]
        aligned = [a for a, _ in results]
        transforms = [t for _, t in results]

        new_mean = np.mean(aligned, axis=0)
        new_mean = new_mean - new_mean.mean(axis=0)

        norm = np.linalg.norm(new_mean)
        if norm > 0:
            new_mean = new_mean / norm

        delta = np.linalg.norm(new_mean - mean_shape)
        mean_shape = new_mean

        if delta < tol:
            print(f"    GPA converged after {iteration + 1} iterations (delta={delta:.2e})")
            break

    else:
        print(f"    GPA reached max_iters ({max_iters}) without converging")

    return mean_shape, aligned, transforms
