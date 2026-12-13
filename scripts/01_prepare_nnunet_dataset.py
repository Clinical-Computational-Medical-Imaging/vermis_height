#!/usr/bin/env python3
"""
Build the nnU-Net v2 raw dataset for vermis segmentation (paper Sec. 2.3).

* Images: rows of the plane-review CSV with user_label == "mid_saggital"
  whose manual label map (<seg_root>/<patient>/<SeriesDescription>.nii[.gz])
  contains the vermis label (2). 739 images of 98 infants in the paper.
* Label: vermis (2) -> 1, everything else -> 0.
* Each image is written onto the exact grid of its manual label map
  (size, spacing, origin, direction), so image and label align pixel by
  pixel. RGB is collapsed to grey with luminance weights, kept as float
  (nnU-Net normalises intensities itself).
* Random 80/20 split at IMAGE level (seed 42): imagesTr/labelsTr and
  imagesTs/labelsTs. Note: not at infant level (see paper Sec. 2.3).

prepare_log.csv maps every case to its DICOM and split; it is needed later
to tell training from held-out images.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk


def grayscale(ds) -> np.ndarray:

    arr = ds.pixel_array
    samples = int(getattr(ds, "SamplesPerPixel", 1))

    if arr.ndim == 3 and samples in (3, 4) and arr.shape[-1] == samples:
        arr = arr.astype(np.float32)
        return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)

    if arr.ndim == 2:
        return arr.astype(np.float32)

    raise ValueError(f"Unexpected pixel array shape {arr.shape}")


def on_grid(array2d: np.ndarray, reference: sitk.Image) -> sitk.Image:
    """Wrap an array (already in the reference's axis order) with the reference geometry."""

    image = sitk.GetImageFromArray(np.ascontiguousarray(array2d).reshape(reference.GetSize()[::-1]))
    image.CopyInformation(reference)

    return image


def find_seg_file(patient_dir: Path, series_description: str):

    for ext in (".nii", ".nii.gz"):
        if (patient_dir / f"{series_description}{ext}").exists():
            return patient_dir / f"{series_description}{ext}"

    for ext in (".nii", ".nii.gz"):
        matches = list(patient_dir.rglob(f"{series_description}{ext}"))
        if matches:
            return matches[0]

    return None


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dcm-root", required=True, help="<dcm_root>/<patient>/...; prefix of every image_path in the CSV")
    ap.add_argument("--seg-root", required=True, help="<seg_root>/<patient>/<SeriesDescription>.nii[.gz]")
    ap.add_argument("--csv", required=True, help="plane-review CSV with columns image_path, user_label")
    ap.add_argument("--output-dataset", required=True, help="e.g. $nnUNet_raw/Dataset010_midsagittal_vermis")
    ap.add_argument("--label-filter", default="mid_saggital")
    ap.add_argument("--source-label", type=int, default=2, help="vermis value in the manual label maps")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dcm_root, seg_root, output = Path(args.dcm_root), Path(args.seg_root), Path(args.output_dataset)

    df = pd.read_csv(args.csv)
    df = df[df["user_label"].astype(str).str.strip().str.lower() == args.label_filter.lower()]

    print(f"{len(df)} images labelled {args.label_filter}")

    cases = []

    for _, row in df.iterrows():

        dicom_path = Path(row["image_path"])

        try:
            patient_id = dicom_path.relative_to(dcm_root).parts[0]
            ds = pydicom.dcmread(str(dicom_path))
        except Exception as e:
            print(f"    skip {dicom_path}: {e}")
            continue

        series_description = str(getattr(ds, "SeriesDescription", "")).strip()
        seg_path = find_seg_file(seg_root / patient_id, series_description) if series_description else None

        if seg_path is None:
            continue

        gt = sitk.ReadImage(str(seg_path))
        gt_array = np.squeeze(sitk.GetArrayFromImage(gt))

        if not (gt_array == args.source_label).any():
            continue

        image = grayscale(ds)
        label = (gt_array == args.source_label).astype(np.uint8)

        transposed = False

        if image.shape != label.shape:
            if image.T.shape == label.shape:
                image, transposed = image.T, True
            else:
                print(f"    shape mismatch {series_description}: {image.shape} vs {label.shape}")
                continue

        cases.append({"dicom": dicom_path, "gt": seg_path, "patient_id": patient_id,
                      "series_description": series_description, "image": image, "label": label,
                      "gt_img": gt, "transposed": transposed})

    for i, case in enumerate(cases):
        case["case_name"] = f"case_{i:05d}"

    order = np.random.RandomState(args.seed).permutation(len(cases))
    n_test = int(round(len(cases) * args.test_fraction))
    test = set(order[:n_test].tolist())

    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (output / sub).mkdir(parents=True, exist_ok=True)

    log = []

    for i, case in enumerate(cases):

        split = "test" if i in test else "train"
        suffix = "Ts" if split == "test" else "Tr"

        sitk.WriteImage(on_grid(case["image"], case["gt_img"]), str(output / f"images{suffix}" / f"{case['case_name']}_0000.nii.gz"))
        sitk.WriteImage(on_grid(case["label"], case["gt_img"]), str(output / f"labels{suffix}" / f"{case['case_name']}.nii.gz"))

        log.append({"case_name": case["case_name"], "split": split, "patient_id": case["patient_id"],
                    "series_description": case["series_description"], "dicom": str(case["dicom"]),
                    "gt": str(case["gt"]), "fg_pixels": int(case["label"].sum()), "transposed": case["transposed"]})

    with open(output / "dataset.json", "w") as f:
        json.dump({
            "channel_names": {"0": "USG"},
            "labels": {"background": 0, "vermis": 1},
            "numTraining": len(cases) - n_test,
            "numTest": n_test,
            "file_ending": ".nii.gz",
            "name": output.name,
        }, f, indent=2)

    pd.DataFrame(log).to_csv(output / "prepare_log.csv", index=False)

    print(f"{len(cases) - n_test} training / {n_test} test images written to {output}")


if __name__ == "__main__":
    main()
