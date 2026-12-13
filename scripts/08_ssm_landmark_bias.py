#!/usr/bin/env python3
"""
Where does the shape model's underestimation come from? (paper Sec. 3.3)

For the study images that are also SSM training shapes, take the
correspondence landmarks of the MANUAL outline (no model fit involved)
and measure on them

    landmark_pair   distance between landmarks 15 and 60
    polygon_chord   the centroid chord on the rasterised landmark polygon

and report both against the mean of the chosen observers (bias and mean
absolute difference in % of the mean). If the landmark pair is short but
the chord on the same contour is not, the offset is a property of the
landmark positions, not of the fit.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vermis_height.chord import measure_vermis  # noqa: E402
from vermis_height.ssm.correspondence import load_landmarks  # noqa: E402
from vermis_height.ssm.preprocess import grid_spacing_row_col  # noqa: E402
from vermis_height.stats import percent_diff  # noqa: E402


RASTER_MM = 0.1


def polygon_chord_mm(points_rc_mm: np.ndarray, raster: float = RASTER_MM) -> float:
    """Rasterise a closed polygon given as (row_mm, col_mm) and measure its centroid chord."""

    origin = points_rc_mm.min(axis=0) - 2 * raster
    pixels = (points_rc_mm - origin) / raster

    mask = np.zeros(np.ceil(pixels.max(axis=0) + 3).astype(int), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(pixels[:, ::-1] * 8).astype(np.int32)], 1, shift=3)

    A = np.array([[raster, 0.0], [0.0, raster], [0.0, 0.0]])

    return measure_vermis(mask.astype(bool), A, np.zeros(3))["height_mm"]


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape-model-dir", required=True, help="output dir of 06_build_shape_model.py")
    ap.add_argument("--study-log", required=True, help="log.csv of 00_sample_study_images.py")
    ap.add_argument("--per-image", required=True, help="per_image.csv of 05_collect_measurements.py")
    ap.add_argument("--raters", nargs="+", required=True, help="observer columns forming the reference mean")
    ap.add_argument("--landmark-pair", type=int, nargs=2, default=[15, 60])
    ap.add_argument("--output-csv", required=True)
    args = ap.parse_args()

    model_dir = Path(args.shape_model_dir)
    sample_ids, landmarks = load_landmarks(model_dir / "correspondence" / "landmarks_all_samples.csv")
    shapes = dict(zip(sample_ids, landmarks))

    log = pd.read_csv(args.study_log)
    log = log[log["status"] == "success"].dropna(subset=["iterator"])
    series = dict(zip(log["iterator"].astype(int).map("{:03d}".format), log["series_description"]))

    d = pd.read_csv(args.per_image, dtype={"sample_id": str})
    d["reference"] = d[args.raters].mean(axis=1)

    a, b = args.landmark_pair
    rows = []

    for _, row in d.iterrows():

        shape_id = series.get(row["sample_id"])

        if shape_id not in shapes:
            continue

        spacing = np.array(grid_spacing_row_col(model_dir / "images" / f"{shape_id}.nii.gz"))
        points = shapes[shape_id] * spacing

        rows.append({"sample_id": row["sample_id"], "reference_mm": row["reference"],
                     "landmark_pair_mm": float(np.linalg.norm(points[a] - points[b])),
                     "polygon_chord_mm": polygon_chord_mm(points)})

    out = pd.DataFrame(rows)

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)

    print(f"{len(out)} study images are SSM training shapes (reference: mean of {', '.join(args.raters)})")

    for col in ("landmark_pair_mm", "polygon_chord_mm"):
        pct = percent_diff(out["reference_mm"].to_numpy(float), out[col].to_numpy(float))
        print(f"  {col:18s} bias {pct.mean():+.1f}%   mean abs. diff. {np.abs(pct).mean():.1f}%")


if __name__ == "__main__":
    main()
