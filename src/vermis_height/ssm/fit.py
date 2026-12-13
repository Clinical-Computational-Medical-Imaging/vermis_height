"""SSM step 4: fit the shape model to a new vermis mask and measure VH.

    1. bring the mask into the 224 x 224 grid of the model (same crop and
       resize as ssm.preprocess)
    2. rigid CPD of the mean shape onto the mask border from 12 start
       rotations; keep the start closest to the border
    3. deformable CPD of the placed mean shape onto the border
    4. active-shape-model fit: alternate a similarity pose and a projection
       onto the PCA modes, shape parameters clamped to +-3 SD
    5. VH = distance between landmarks 15 and 60 (0-based), in mm with the
       per-axis grid spacing
"""

from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
from pycpd import DeformableRegistration, RigidRegistration
from scipy.spatial import cKDTree

from . import preprocess
from .shape import extract_border_points, procrustes_align, resample_contour


TARGET_DENSITY = 400
CPD_ALPHA = 2.0
CPD_BETA = 2.0
CPD_MAX_ITERATIONS = 200
CLAMP_STD = 3.0
ASM_MAX_ITERS = 50
ASM_TOL = 1e-4
N_START_ROTATIONS = 12

LANDMARK_PAIR = (15, 60)


def mask_to_model_grid(dicom_path: Path, label_path: Path, label_id: int):
    """
    Returns ((mask in model layout (W, H)), (spacing_row_mm, spacing_col_mm))
    or (None, reason).
    """

    image = preprocess.load_and_preprocess(dicom_path)

    if image is None:
        return None, "image preprocessing failed"

    label = preprocess.preprocess_label(
        nib.load(str(label_path)).get_fdata(), image["bbox"], image["original_shape"],
    )

    if label is None:
        return None, "label preprocessing failed"

    spacing_x, spacing_y = preprocess.output_spacing(image["bbox"], image["spacing_xy_mm"])

    # model landmarks are (row, col) because the labels were stored transposed
    return ((label == label_id).astype(np.int32).T, (spacing_y, spacing_x)), None


def rigid_initialization(mean_shape: np.ndarray, border: np.ndarray, n_starts: int = N_START_ROTATIONS):
    """
    Rigid CPD (rotation, scale, translation) of the mean shape onto the
    border from n_starts start rotations; returns the placement closest to
    the border and its start rotation (deg). An index-based Procrustes
    start can be rotated far off because the border's start point is
    arbitrary.
    """

    centered = mean_shape - mean_shape.mean(axis=0)
    size = np.linalg.norm(border - border.mean(axis=0)) / np.sqrt(len(border)) * np.sqrt(len(centered))
    template = centered / np.linalg.norm(centered) * size

    tree = cKDTree(border)

    best = None

    for rotation in np.arange(n_starts) * 360.0 / n_starts:

        th = np.radians(rotation)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])

        placed, _ = RigidRegistration(X=border, Y=template @ R.T + border.mean(axis=0)).register()

        residual = tree.query(placed)[0].mean()

        if best is None or residual < best[0]:
            best = (residual, placed, rotation)

    return best[1], float(best[2])


def fit_pca_to_points(model: dict, y_obs: np.ndarray, clamp_std: float = CLAMP_STD,
                      max_iters: int = ASM_MAX_ITERS, tol: float = ASM_TOL):
    """
    Active-shape-model fit of the PCA model to corresponding points y_obs.
    Returns (fitted shape in the space of y_obs, shape parameters b).
    """

    mean_flat, components = model["mean"], model["components"]
    n = model["n_landmarks"]

    std = np.sqrt(np.clip(model["eigenvalues"], 0, None))
    b = np.zeros(len(std))

    for _ in range(max_iters):

        x = (mean_flat + b @ components).reshape(n, 2)

        _, pose = procrustes_align(x, y_obs)

        # observation into model space
        y_prime = (y_obs - pose["reference_mean"]) @ pose["R"].T / pose["scale"]

        b_new = np.clip(components @ (y_prime.reshape(-1) - mean_flat), -clamp_std * std, clamp_std * std)

        delta = np.linalg.norm(b_new - b)
        b = b_new

        if delta < tol:
            break

    fitted, _ = procrustes_align((mean_flat + b @ components).reshape(n, 2), y_obs)

    return fitted, b


def hd95_mm(a: np.ndarray, b: np.ndarray) -> float:

    return float(max(np.percentile(cKDTree(b).query(a)[0], 95), np.percentile(cKDTree(a).query(b)[0], 95)))


def fit_mask(
    mask_wh: np.ndarray,
    spacing_row_col: Tuple[float, float],
    model: dict,
    landmark_pair: Tuple[int, int] = LANDMARK_PAIR,
    density: int = TARGET_DENSITY,
    alpha: float = CPD_ALPHA,
    beta: float = CPD_BETA,
    iterations: int = CPD_MAX_ITERATIONS,
    clamp_std: float = CLAMP_STD,
) -> Optional[dict]:
    """Fit the model to a mask in model layout; VH and fit quality in mm."""

    border = extract_border_points(mask_wh, density, target_label=1)

    if border is None:
        return None

    n = model["n_landmarks"]

    initial, rotation = rigid_initialization(model["mean"].reshape(n, 2), border)

    cpd, _ = DeformableRegistration(X=border, Y=initial, alpha=alpha, beta=beta, max_iterations=iterations).register()

    fitted, b = fit_pca_to_points(model, cpd, clamp_std=clamp_std)

    scale = np.array(spacing_row_col)
    a, c = (i % n for i in landmark_pair)

    std = np.sqrt(np.clip(model["eigenvalues"], 0, None))

    return {
        "vh_ssm_mm": float(np.linalg.norm((fitted[a] - fitted[c]) * scale)),
        "vh_cpd_mm": float(np.linalg.norm((cpd[a] - cpd[c]) * scale)),
        "fit_hd95_mm": hd95_mm(resample_contour(fitted, density) * scale, border * scale),
        "cpd_hd95_mm": hd95_mm(resample_contour(cpd, density) * scale, border * scale),
        "initial_rotation_deg": rotation,
        "n_modes_clamped": int(np.sum(np.isclose(np.abs(b), clamp_std * std))),
        "fitted_landmarks_mm": fitted * scale,
    }
