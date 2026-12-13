"""SSM step 2: corresponding landmarks on every training shape via CPD.

    1. Reference template: the shape whose border length is closest to the
       population median, resampled to N points by arc length.
    2. Per shape: rigid CPD (rotation, scale, translation) of the template
       onto the shape's dense border, then deformable CPD. The deformed
       template points are the shape's N corresponding landmarks.
    3. Quality control: mean distance of the landmarks to the true border;
       shapes above a fixed residual (default 1 px) are excluded.
"""

from pathlib import Path
from typing import List, Optional

import nibabel as nib
import numpy as np
import pandas as pd
from pycpd import DeformableRegistration, RigidRegistration
from scipy.spatial import cKDTree

from .shape import contour_arc_length, extract_border_points


TARGET_LABEL = 2               # vermis value in the manual label maps
MAX_UNIQUE_LABELS = 3          # more distinct values = corrupted label map

N_LANDMARKS = 100
TARGET_DENSITY = 400
RIGID_MAX_ITERATIONS = 100
CPD_ALPHA = 4.0                # paper run; motion coherence (stiffness)
CPD_BETA = 2.0
CPD_MAX_ITERATIONS = 200
MAX_RESIDUAL_PX = 1.0


def load_grid_label(path: Path) -> Optional[np.ndarray]:

    data = np.squeeze(nib.load(str(path)).get_fdata())

    return data if data.ndim == 2 else None


def select_reference(sample_ids: List[str], borders: List[np.ndarray], forced: Optional[str] = None):

    if forced is not None:
        return borders[sample_ids.index(forced)], forced

    lengths = np.array([contour_arc_length(b) for b in borders])
    best = int(np.argmin(np.abs(lengths - np.median(lengths))))

    return borders[best], sample_ids[best]


def correspond(template: np.ndarray, target: np.ndarray, alpha: float, beta: float,
               rigid_iterations: int, deformable_iterations: int) -> np.ndarray:
    """Rigid, then deformable CPD of the template points onto the target border."""

    rigid, _ = RigidRegistration(X=target, Y=template, max_iterations=rigid_iterations).register()

    deformed, _ = DeformableRegistration(
        X=target, Y=rigid, alpha=alpha, beta=beta, max_iterations=deformable_iterations,
    ).register()

    return deformed


def build_correspondence(
    labels_dir: Path,
    output_dir: Path,
    target_label: int = TARGET_LABEL,
    n_landmarks: int = N_LANDMARKS,
    target_density: int = TARGET_DENSITY,
    alpha: float = CPD_ALPHA,
    beta: float = CPD_BETA,
    rigid_iterations: int = RIGID_MAX_ITERATIONS,
    deformable_iterations: int = CPD_MAX_ITERATIONS,
    max_residual_px: float = MAX_RESIDUAL_PX,
    reference_id: Optional[str] = None,
) -> pd.DataFrame:
    """
    Writes output_dir/landmarks_all_samples.csv (sample_id, x0, y0, ...),
    correspondence_quality.csv, failures.csv and mean_shape.csv (the
    template). Returns the quality table.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_ids, labels, borders, failures = [], [], [], []

    for path in sorted(Path(labels_dir).glob("*.nii.gz")) + sorted(Path(labels_dir).glob("*.nii")):

        sample_id = path.name.replace(".nii.gz", "").replace(".nii", "")
        label = load_grid_label(path)

        if label is None or len(np.unique(label)) > MAX_UNIQUE_LABELS:
            failures.append({"sample_id": sample_id, "reason": "invalid label map"})
            continue

        border = extract_border_points(label, n_landmarks, target_label)

        if border is None:
            failures.append({"sample_id": sample_id, "reason": f"no label {target_label}"})
            continue

        sample_ids.append(sample_id)
        labels.append(label)
        borders.append(border)

    print(f"Loaded {len(sample_ids)} shapes")

    template, reference = select_reference(sample_ids, borders, reference_id)
    print(f"Reference template: {reference}")

    rows, quality = [], []

    for i, (sample_id, label) in enumerate(zip(sample_ids, labels), start=1):

        target = extract_border_points(label, target_density, target_label)

        try:
            landmarks = correspond(template, target, alpha, beta, rigid_iterations, deformable_iterations)
        except Exception as e:
            failures.append({"sample_id": sample_id, "reason": f"CPD failed: {e}"})
            continue

        distances = cKDTree(target).query(landmarks)[0]
        included = distances.mean() <= max_residual_px

        quality.append({"sample_id": sample_id, "residual_mean_px": distances.mean(),
                        "residual_max_px": distances.max(), "included": included})

        if included:
            row = {"sample_id": sample_id}
            for k, (x, y) in enumerate(landmarks):
                row[f"x{k}"], row[f"y{k}"] = x, y
            rows.append(row)
        else:
            failures.append({"sample_id": sample_id, "reason": f"CPD residual {distances.mean():.2f} px"})

        if i % 50 == 0 or i == len(sample_ids):
            print(f"\r    CPD {i}/{len(sample_ids)}", end="", flush=True)

    print()

    pd.DataFrame(rows).to_csv(output_dir / "landmarks_all_samples.csv", index=False)
    pd.DataFrame(failures).to_csv(output_dir / "failures.csv", index=False)
    pd.DataFrame(template, columns=["x", "y"]).rename_axis("landmark_index").to_csv(output_dir / "mean_shape.csv")

    quality = pd.DataFrame(quality)
    quality.to_csv(output_dir / "correspondence_quality.csv", index=False)

    print(f"{len(rows)} shapes kept, {len(quality) - len(rows)} excluded (residual > {max_residual_px} px)")

    return quality


def load_landmarks(csv_path: Path):
    """landmarks_all_samples.csv -> (sample_ids, (n, n_landmarks, 2) array)."""

    df = pd.read_csv(csv_path)

    x_cols = sorted([c for c in df.columns if c[0] == "x" and c[1:].isdigit()], key=lambda c: int(c[1:]))
    y_cols = sorted([c for c in df.columns if c[0] == "y" and c[1:].isdigit()], key=lambda c: int(c[1:]))

    landmarks = np.stack([df[x_cols].to_numpy(float), df[y_cols].to_numpy(float)], axis=-1)

    return df["sample_id"].astype(str).tolist(), landmarks
