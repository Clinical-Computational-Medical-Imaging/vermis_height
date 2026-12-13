#!/usr/bin/env python3
"""
Centroid-chord vermis height (and the variants of paper Sec. 3.3) for a
folder of label maps.

Input: NIfTI label maps (spacing from their affine, e.g. the nnU-Net
output of 03_segment_nnunet.py) and/or segmentation DICOMs *_seg.dcm
(spacing from the DICOM, e.g. the manual outlines written by
00_sample_study_images.py). The sample id is the file name without
extension / "_seg.dcm".

Output CSV columns (one row per label map): height_mm (= VH, the centroid
chord), ap_mm, height_extent_mm, height_longest_mm,
height_longest_parallel_mm, area_mm2, pca_angle_deg (free principal axis
from the vertical), axis_clamped, flags, ...

Examples:
    # paper setting (axis within +-20 deg of the image vertical)
    04_measure_centroid_chord.py --input seg_nnunet/ --output-csv chord_nnunet.csv
    # free principal axis
    04_measure_centroid_chord.py --input seg_nnunet/ --max-axis-angle -1 --output-csv chord_free.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vermis_height.chord import DEFAULT_LONGEST_WINDOW, DEFAULT_MAX_AXIS_ANGLE, measure_label  # noqa: E402
from vermis_height.io import find_label_files, load_label_2d, sample_id_from_path  # noqa: E402


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="label map or folder (searched recursively)")
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--label", type=int, default=1, help="vermis label value (1 for nnU-Net and *_seg.dcm)")
    ap.add_argument("--max-axis-angle", type=float, default=DEFAULT_MAX_AXIS_ANGLE,
                    help="limit of the principal axis from the image vertical in degrees; negative = free axis")
    ap.add_argument("--method", default="chord", choices=["chord", "extent"])
    ap.add_argument("--longest-window", type=float, default=DEFAULT_LONGEST_WINDOW)
    ap.add_argument("--vertical-axis", type=int, default=0, choices=[0, 1],
                    help="array axis running top-bottom in the image (0 for DICOM pixel layout)")
    ap.add_argument("--legacy-reach", action="store_true",
                    help="reproduce the paper version exactly (lines could be cut short for axes far from the vertical)")
    ap.add_argument("--qc-dir", default=None, help="optional folder for QC images")
    args = ap.parse_args()

    options = {
        "method": args.method,
        "max_axis_angle": None if args.max_axis_angle < 0 else args.max_axis_angle,
        "vertical_axis": args.vertical_axis,
        "longest_window": args.longest_window,
        "legacy_reach": args.legacy_reach,
    }

    files = find_label_files(Path(args.input))
    print(f"{len(files)} label maps")

    rows = []

    for path in files:

        sample_id = sample_id_from_path(path)
        record = {"sample_id": sample_id, "label_path": str(path)}

        try:
            label, A, t = load_label_2d(path)
            qc = Path(args.qc_dir) / f"{sample_id}.png" if args.qc_dir else None
            record.update(measure_label(label, A, t, args.label, qc_path=qc, **options))
        except Exception as e:
            record.update(success=False, reason=str(e))

        if not record["success"]:
            print(f"    {sample_id}: {record['reason']}")

        rows.append(record)

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    df.to_csv(output, index=False)

    print(f"{int(df['success'].sum())}/{len(df)} measured -> {output}")


if __name__ == "__main__":
    main()
