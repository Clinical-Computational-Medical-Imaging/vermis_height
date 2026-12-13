#!/usr/bin/env python3
"""
Fit the shape model to the nnU-Net masks of the study images and measure
VH as the distance between landmarks 15 and 60 (paper Sec. 2.5).

Writes <output-csv> with, per sample: vh_ssm_mm (fitted model, used in
the paper), vh_cpd_mm (CPD landmarks before the model fit), fit_hd95_mm,
cpd_hd95_mm, initial_rotation_deg, n_modes_clamped.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vermis_height.io import sample_id_from_path  # noqa: E402
from vermis_height.ssm import fit  # noqa: E402
from vermis_height.ssm.pca import load_shape_model  # noqa: E402


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nnunet-dir", required=True, help="nnU-Net masks (03_segment_nnunet.py)")
    ap.add_argument("--dicom-dir", required=True, help="the study DICOMs the masks belong to")
    ap.add_argument("--shape-model", required=True, help="pca_shape_model.npz")
    ap.add_argument("--label", type=int, default=1)
    ap.add_argument("--landmark-pair", type=int, nargs=2, default=list(fit.LANDMARK_PAIR), metavar=("A", "B"))
    ap.add_argument("--output-csv", required=True)
    args = ap.parse_args()

    model = load_shape_model(Path(args.shape_model))

    dicoms = {p.stem: p for p in Path(args.dicom_dir).glob("*.dcm") if not p.stem.endswith("_seg")}

    rows = []

    for path in sorted(Path(args.nnunet_dir).glob("*.nii.gz")):

        sample_id = sample_id_from_path(path)
        record = {"sample_id": sample_id}

        if sample_id not in dicoms:
            rows.append({**record, "success": False, "reason": "no DICOM"})
            continue

        grid, reason = fit.mask_to_model_grid(dicoms[sample_id], path, args.label)

        if grid is None:
            rows.append({**record, "success": False, "reason": reason})
            continue

        try:
            result = fit.fit_mask(*grid, model, landmark_pair=tuple(args.landmark_pair))
        except Exception as e:
            rows.append({**record, "success": False, "reason": f"fit failed: {e}"})
            continue

        if result is None:
            rows.append({**record, "success": False, "reason": f"no label {args.label}"})
            continue

        result.pop("fitted_landmarks_mm")
        rows.append({**record, "success": True, **result})
        print(f"{sample_id}: {result['vh_ssm_mm']:.2f} mm (HD95 {result['fit_hd95_mm']:.2f} mm)")

    df = pd.DataFrame(rows)

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    ok = df[df["success"]]
    print(f"{len(ok)}/{len(df)} fitted; median HD95 {ok['fit_hd95_mm'].median():.2f} mm -> {output}")


if __name__ == "__main__":
    main()
