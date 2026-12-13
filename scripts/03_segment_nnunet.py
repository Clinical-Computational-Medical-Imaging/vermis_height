#!/usr/bin/env python3
"""
Segment the vermis in ultrasound DICOMs with the trained nnU-Net (v2).

Writes <output-dir>/<SeriesDescription>.nii.gz (label 1 = vermis) in the
DICOM pixel layout with the DICOM spacing in the affine, plus
segmentation_results.csv. Segmentation DICOMs (*_seg.dcm, Modality SEG)
in the input folder are skipped.

Paper: --folds all --checkpoint checkpoint_best.pth on a GPU.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vermis_height.io import find_images, is_dicom, load_dicom, save_label_nifti  # noqa: E402


def to_model_input(arr: np.ndarray, n_channels: int) -> np.ndarray:
    """(H, W) or (H, W, 3) -> (C, 1, H, W) float32 as nnU-Net expects for a 2D model."""

    if arr.ndim == 2:
        gray = cv2.normalize(arr.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        rgb = None
    elif arr.ndim == 3 and arr.shape[2] == 3:
        rgb = arr.astype(np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(f"Unexpected pixel shape {arr.shape}")

    if n_channels == 1:
        channels = gray[np.newaxis]
    elif n_channels == 3:
        channels = np.moveaxis(rgb if rgb is not None else np.stack([gray] * 3, axis=-1), -1, 0)
    else:
        raise ValueError(f"Model expects {n_channels} channels; only 1 or 3 supported")

    return channels[:, np.newaxis].astype(np.float32)


def load_predictor(model_dir: Path, folds, checkpoint: str, device: str):

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    predictor = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
        perform_everything_on_device=device == "cuda", device=torch.device(device),
        verbose=False, verbose_preprocessing=False, allow_tqdm=False,
    )

    predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=folds, checkpoint_name=checkpoint)

    print(f"Loaded {model_dir} on {device}")

    return predictor


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True, help="ultrasound DICOMs (searched recursively)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-dir", required=True, help=".../DatasetXXX/nnUNetTrainer__nnUNetPlans__2d")
    ap.add_argument("--folds", nargs="+", default=["all"])
    ap.add_argument("--checkpoint", default="checkpoint_best.pth")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    model_dir, output_dir = Path(args.model_dir), Path(args.output_dir)
    folds = [f if f == "all" else int(f) for f in args.folds]

    with open(model_dir / "dataset.json") as f:
        n_channels = len(json.load(f)["channel_names"])

    # models trained on NIfTIs with real spacing get the DICOM spacing
    with open(model_dir / "plans.json") as f:
        unit_spacing = all(abs(s - 1.0) < 1e-3 for s in json.load(f)["configurations"]["2d"]["spacing"])

    predictor = load_predictor(model_dir, folds, args.checkpoint, args.device)

    images = [p for p in find_images(Path(args.input_dir)) if is_dicom(p)]
    print(f"{len(images)} images")

    results, written = [], set()

    for i, path in enumerate(images, start=1):

        record = {"image_path": str(path)}

        try:
            arr, spacing_xy_mm, series_description = load_dicom(path)

            out = output_dir / f"{series_description or path.stem}.nii.gz"
            record["label_path"] = str(out)

            if out in written:
                results.append({**record, "success": False, "reason": "duplicate output name"})
                continue

            written.add(out)

            if out.exists() and not args.overwrite:
                results.append({**record, "success": True, "reason": "exists"})
                continue

            spacing = (999.0, 1.0, 1.0) if unit_spacing else (999.0, spacing_xy_mm[1], spacing_xy_mm[0])

            label = np.asarray(predictor.predict_single_npy_array(to_model_input(arr, n_channels), {"spacing": spacing}))[0]

            save_label_nifti(label, spacing_xy_mm, out)

            results.append({**record, "success": True})
            print(f"[{i}/{len(images)}] {out.name}")

        except Exception as e:
            print(f"[{i}/{len(images)}] {path.name} failed: {e}")
            results.append({**record, "success": False, "reason": str(e)})

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_dir / "segmentation_results.csv", index=False)


if __name__ == "__main__":
    main()
