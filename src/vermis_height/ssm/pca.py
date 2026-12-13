"""SSM step 3: generalised Procrustes alignment + PCA (point distribution model).

A shape is  x = mean + b @ components,  b_i within +-3 sqrt(eigenvalue_i).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .correspondence import load_landmarks
from .shape import generalized_procrustes_analysis


def fit_pca(data: np.ndarray) -> dict:
    """Linear PCA via SVD of an (n_samples, n_features) matrix."""

    n = data.shape[0]

    mean = data.mean(axis=0)
    centered = data - mean

    _, S, Vt = np.linalg.svd(centered, full_matrices=False)

    k = min(n - 1, Vt.shape[0])

    components = Vt[:k]
    eigenvalues = S[:k] ** 2 / (n - 1)

    return {
        "mean": mean,
        "components": components,
        "eigenvalues": eigenvalues,
        "explained_variance_ratio": eigenvalues / eigenvalues.sum(),
        "scores": centered @ components.T,
    }


def build_shape_model(landmarks_csv: Path, output_dir: Path) -> dict:
    """GPA + PCA; writes pca_shape_model.npz and explained_variance.csv."""

    sample_ids, landmarks = load_landmarks(landmarks_csv)

    n_samples, n_landmarks, _ = landmarks.shape

    print(f"{n_samples} shapes with {n_landmarks} landmarks")

    _, aligned, _ = generalized_procrustes_analysis([landmarks[i] for i in range(n_samples)])

    model = fit_pca(np.stack([s.reshape(-1) for s in aligned]))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_dir / "pca_shape_model.npz",
        sample_ids=np.array(sample_ids),
        n_landmarks=n_landmarks,
        **model,
    )

    ratio = model["explained_variance_ratio"]

    pd.DataFrame({
        "mode": np.arange(1, len(ratio) + 1),
        "eigenvalue": model["eigenvalues"],
        "explained_variance_ratio": ratio,
        "cumulative": np.cumsum(ratio),
    }).to_csv(output_dir / "explained_variance.csv", index=False)

    print("Explained variance, modes 1-3: " + ", ".join(f"{100 * r:.0f}%" for r in ratio[:3]))

    return model


def load_shape_model(npz_path: Path) -> dict:

    data = np.load(npz_path, allow_pickle=True)

    return {
        "mean": data["mean"],
        "components": data["components"],
        "eigenvalues": data["eigenvalues"],
        "n_landmarks": int(data["n_landmarks"]),
    }
