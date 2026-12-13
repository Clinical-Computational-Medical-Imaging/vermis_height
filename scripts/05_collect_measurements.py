#!/usr/bin/env python3
"""
Join everything known per image into one table, per_image.csv, the input
of the statistics and figure scripts.

Per image (sample id = SeriesDescription of the study DICOM, "001" ...):

    infant, ga_weeks          original PatientID (the infant) and GA at
                              birth, from log.csv of 00_sample_study_images.py
    postnatal_age_days,       PatientAge of the original DICOM;
    pma_weeks                 PMA = GA at birth + postnatal age
    split                     train / test / train+test: role of the image
                              in nnU-Net training (prepare_log.csv)
    <rater>, <rater>_x0_mm... each observer's line (ImFusion workspaces)
    chord                     centroid chord on the nnU-Net mask
    chord_manual_seg          centroid chord on the manual outline
    longest, parallel         the "longest line" variants (nnU-Net mask)
    area_mm2, pca_angle_deg   nnU-Net mask
    dice, hd95_mm             nnU-Net vs manual outline

Only images measured by every observer are kept (96 in the paper).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vermis_height.imfusion import load_raters  # noqa: E402
from vermis_height.io import load_label_2d, postnatal_age_days  # noqa: E402
from vermis_height.metrics import overlap_scores  # noqa: E402


def load_chord_csv(path: Path, columns: dict) -> pd.DataFrame:

    df = pd.read_csv(path, dtype={"sample_id": str})
    df = df[df["success"].astype(str) == "True"]

    return df[list(columns)].rename(columns=columns).drop_duplicates("sample_id")


def study_log(path: Path) -> pd.DataFrame:

    log = pd.read_csv(path)
    log = log[log["status"] == "success"].dropna(subset=["iterator"]).copy()

    log["sample_id"] = log["iterator"].astype(int).map("{:03d}".format)
    log["infant"] = log["original_patient_id"].str.replace("NB.Pat.", "NB-Pat.", regex=False)

    return log[["sample_id", "infant", "ga_weeks", "original_image_path", "new_image_path"]]


def nnunet_split(log: pd.DataFrame, prepare_log: Path) -> pd.Series:
    """train / test / train+test per sample (an image can occur twice in the dataset)."""

    prep = pd.read_csv(prepare_log)

    merged = log.merge(prep[["dicom", "split"]], left_on="original_image_path", right_on="dicom", how="left")

    return merged.groupby("sample_id")["split"].agg(lambda s: "+".join(sorted(set(s.dropna()))) or "none")


def age_days(row) -> float:

    for path in (row["original_image_path"], row["new_image_path"]):
        try:
            return postnatal_age_days(Path(path))
        except Exception:
            continue

    return np.nan


def overlap(row, label_id: int) -> dict:

    auto, _, _ = load_label_2d(Path(row["chord_label_path"]))
    manual, A, _ = load_label_2d(Path(row["chord_manual_label_path"]))

    if manual.shape != auto.shape and manual.shape == auto.shape[::-1]:
        manual = manual.T

    return overlap_scores(manual == label_id, auto == label_id, float(np.linalg.norm(A[:, 0])), float(np.linalg.norm(A[:, 1])))


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raters", nargs="+", required=True, help="name=workspace.iws per observer, e.g. rater1=a.iws")
    ap.add_argument("--chord-nnunet", required=True, help="04_measure_centroid_chord.py on the nnU-Net masks")
    ap.add_argument("--chord-manual", required=True, help="04_measure_centroid_chord.py on the manual outlines")
    ap.add_argument("--study-log", required=True, help="log.csv of 00_sample_study_images.py")
    ap.add_argument("--prepare-log", required=True, help="prepare_log.csv of 01_prepare_nnunet_dataset.py")
    ap.add_argument("--label", type=int, default=1)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    d, raters = load_raters(args.raters)

    d = d.merge(load_chord_csv(args.chord_nnunet, {
        "sample_id": "sample_id", "height_mm": "chord", "height_longest_mm": "longest",
        "height_longest_parallel_mm": "parallel", "area_mm2": "area_mm2", "pca_angle_deg": "pca_angle_deg",
        "label_path": "chord_label_path",
    }), on="sample_id", how="left")

    d = d.merge(load_chord_csv(args.chord_manual, {
        "sample_id": "sample_id", "height_mm": "chord_manual_seg", "label_path": "chord_manual_label_path",
    }), on="sample_id", how="left")

    complete = d[raters].notna().all(axis=1)
    print(f"Images measured by all observers: {int(complete.sum())}; left out: {sorted(d.loc[~complete, 'sample_id'])}")
    d = d[complete].reset_index(drop=True)

    log = study_log(Path(args.study_log))
    d = d.merge(log, on="sample_id", how="left")
    d["split"] = d["sample_id"].map(nnunet_split(log, Path(args.prepare_log)))

    d["postnatal_age_days"] = d.apply(age_days, axis=1)
    d["pma_weeks"] = d["ga_weeks"] + d["postnatal_age_days"] / 7

    scores = pd.DataFrame([overlap(row, args.label) for _, row in d.iterrows()])
    d[["dice", "hd95_mm"]] = scores[["dice", "hd95_mm"]].to_numpy()

    d = d.drop(columns=["original_image_path", "new_image_path"])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(output, index=False)

    print(f"{len(d)} images of {d['infant'].nunique()} infants -> {output}")
    print(f"Observers: {', '.join(raters)}")


if __name__ == "__main__":
    main()
