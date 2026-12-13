#!/usr/bin/env python3
"""
Build the 100-landmark statistical shape model from the manual outlines
(paper Sec. 2.5):

    1. preprocess  crop the ultrasound sector, resize image and manual label
                   to 224 x 224                     -> <out>/images, <out>/labels
    2. correspond  rigid + deformable CPD of a reference template onto every
                   shape (100 landmarks, 400 border points, alpha 4, beta 2;
                   residual > 1 px excluded)         -> <out>/correspondence
    3. pca         generalised Procrustes alignment + PCA
                                                     -> <out>/pca/pca_shape_model.npz

Input images: rows of the plane-review CSV with user_label "mid_saggital"
and a manual label map <labels-root>/<patient>/<SeriesDescription>.nii[.gz].
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vermis_height.ssm import correspondence, pca, preprocess  # noqa: E402


def match_labels(csv: Path, labels_root: Path, tag: str) -> list:

    df = pd.read_csv(csv)
    df = df[df["user_label"].astype(str).str.strip() == tag]

    index = {}
    for pattern in ("*.nii", "*.nii.gz"):
        for p in labels_root.rglob(pattern):
            index.setdefault(p.name, p)

    pairs = []

    for image_path in df["image_path"].dropna().astype(str):

        if not os.path.exists(image_path):
            continue

        try:
            sample_id = str(getattr(pydicom.dcmread(image_path, stop_before_pixels=True), "SeriesDescription", "")).strip()
        except Exception:
            continue

        if not sample_id:
            continue

        patient = sample_id.split("_")[0]
        label = next((labels_root / patient / f"{sample_id}{ext}" for ext in (".nii", ".nii.gz")
                      if (labels_root / patient / f"{sample_id}{ext}").exists()), None)
        label = label or index.get(f"{sample_id}.nii") or index.get(f"{sample_id}.nii.gz")

        if label is not None:
            pairs.append({"sample_id": sample_id, "image_path": image_path, "label_path": str(label)})

    return pairs


def preprocess_pair(pair: dict, output: Path) -> dict:

    image = preprocess.load_and_preprocess(Path(pair["image_path"]))

    if image is None:
        return {**pair, "success": False, "reason": "image preprocessing failed"}

    label = preprocess.preprocess_label(nib.load(pair["label_path"]).get_fdata(), image["bbox"], image["original_shape"])

    if label is None:
        return {**pair, "success": False, "reason": "label preprocessing failed"}

    sx, sy = preprocess.output_spacing(image["bbox"], image["spacing_xy_mm"])

    preprocess.save_grid_nifti(image["image"], output / "images" / f"{pair['sample_id']}.nii.gz", sx, sy, is_label=False)
    preprocess.save_grid_nifti(label, output / "labels" / f"{pair['sample_id']}.nii.gz", sx, sy, is_label=True)

    return {**pair, "success": True, "spacing_x_mm": sx, "spacing_y_mm": sy}


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="plane-review CSV with columns image_path, user_label")
    ap.add_argument("--labels-root", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--tag", default="mid_saggital")
    ap.add_argument("--n-landmarks", type=int, default=correspondence.N_LANDMARKS)
    ap.add_argument("--target-density", type=int, default=correspondence.TARGET_DENSITY)
    ap.add_argument("--cpd-alpha", type=float, default=correspondence.CPD_ALPHA)
    ap.add_argument("--cpd-beta", type=float, default=correspondence.CPD_BETA)
    ap.add_argument("--max-residual-px", type=float, default=correspondence.MAX_RESIDUAL_PX)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--skip-preprocessing", action="store_true")
    args = ap.parse_args()

    output = Path(args.output_dir)

    if not args.skip_preprocessing:

        pairs = match_labels(Path(args.csv), Path(args.labels_root), args.tag)
        print(f"{len(pairs)} images with a manual label map")

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(preprocess_pair, pairs, [output] * len(pairs)))

        pd.DataFrame(results).to_csv(output / "processed.csv", index=False)
        print(f"{sum(r['success'] for r in results)} preprocessed")

    correspondence.build_correspondence(
        output / "labels", output / "correspondence",
        n_landmarks=args.n_landmarks, target_density=args.target_density,
        alpha=args.cpd_alpha, beta=args.cpd_beta, max_residual_px=args.max_residual_px,
    )

    pca.build_shape_model(output / "correspondence" / "landmarks_all_samples.csv", output / "pca")


if __name__ == "__main__":
    main()
