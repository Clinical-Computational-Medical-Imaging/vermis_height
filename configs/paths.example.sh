# Copy to configs/paths.sh and adapt. Sourced by run_pipeline.sh.
# No data is part of this repository.

# Plane-review CSV (columns image_path, user_label; midsagittal = "mid_saggital")
export REVIEW_CSV="/path/to/review_results.csv"

# Original ultrasound DICOMs: $DICOM_ROOT/<patient>/.../<instance>
export DICOM_ROOT="/path/to/dicoms"

# Manual vermis outlines: $LABELS_ROOT/<patient>/<SeriesDescription>.nii[.gz], vermis = label 2
export LABELS_ROOT="/path/to/segmentations"

# One ImFusion workspace per observer (lines drawn on the study images)
export RATERS="rater1=/path/to/observer1.iws rater2=/path/to/observer2.iws rater3=/path/to/observer3.iws"

# nnU-Net folders
export nnUNet_raw="/path/to/nnUNet_raw"
export nnUNet_preprocessed="/path/to/nnUNet_preprocessed"
export nnUNet_results="/path/to/nnUNet_results"
export DATASET_ID="010"
export DATASET_NAME="Dataset010_midsagittal_vermis"

# Everything produced by the pipeline goes here
export OUT="$(pwd)/results"
