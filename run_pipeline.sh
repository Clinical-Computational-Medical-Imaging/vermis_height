#!/usr/bin/env bash
# Full pipeline of the paper, step by step. Configure configs/paths.sh first
# (copy configs/paths.example.sh). Steps can be run individually:
#
#     ./run_pipeline.sh            all steps
#     ./run_pipeline.sh 4 5 9      only these steps
#
# Set LEGACY=1 to reproduce the paper numbers bit for bit (see README,
# "Known deviation").

set -euo pipefail
cd "$(dirname "$0")"
source configs/paths.sh

STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(0 1 2 3 4 5 6 7 8 9 10)
run() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }

LEGACY_FLAG=""
[ "${LEGACY:-0}" = "1" ] && LEGACY_FLAG="--legacy-reach"

STUDY="$OUT/study_images"
MODEL_DIR="$nnUNet_results/$DATASET_NAME/nnUNetTrainer__nnUNetPlans__2d"

if run 0; then
    echo "=== 0: draw the 100 study images (seed 42, 2-week GA bins)"
    python scripts/00_sample_study_images.py --csv "$REVIEW_CSV" --segmentation-root "$LABELS_ROOT" --output "$STUDY"
    echo ">>> The observers now measure $STUDY/dicom/*.dcm in ImFusion (one workspace each, see README)."
fi

if run 1; then
    echo "=== 1: nnU-Net dataset (image-level 80/20 split, seed 42)"
    python scripts/01_prepare_nnunet_dataset.py --dcm-root "$DICOM_ROOT" --seg-root "$LABELS_ROOT" \
        --csv "$REVIEW_CSV" --output-dataset "$nnUNet_raw/$DATASET_NAME"
fi

if run 2; then
    echo "=== 2: train nnU-Net (2d, fold all)"
    DATASET_ID="$DATASET_ID" bash scripts/02_train_nnunet.sh
fi

if run 3; then
    echo "=== 3: segment the study images"
    python scripts/03_segment_nnunet.py --input-dir "$STUDY/dicom" --output-dir "$OUT/seg_nnunet" \
        --model-dir "$MODEL_DIR" --folds all --checkpoint checkpoint_best.pth
fi

if run 4; then
    echo "=== 4: centroid chord on nnU-Net and manual masks, axis-window variants"
    python scripts/04_measure_centroid_chord.py $LEGACY_FLAG --input "$OUT/seg_nnunet" --output-csv "$OUT/chord_nnunet.csv"
    python scripts/04_measure_centroid_chord.py $LEGACY_FLAG --input "$STUDY/dicom" --output-csv "$OUT/chord_manual.csv"
    for angle in 10 20 25 30 33 45 90; do
        python scripts/04_measure_centroid_chord.py $LEGACY_FLAG --input "$OUT/seg_nnunet" --max-axis-angle "$angle" \
            --output-csv "$OUT/axis_sensitivity/chord_axis_$angle.csv"
    done
fi

if run 5; then
    echo "=== 5: per-image table"
    # shellcheck disable=SC2086
    python scripts/05_collect_measurements.py --raters $RATERS \
        --chord-nnunet "$OUT/chord_nnunet.csv" --chord-manual "$OUT/chord_manual.csv" \
        --study-log "$STUDY/log.csv" --prepare-log "$nnUNet_raw/$DATASET_NAME/prepare_log.csv" \
        --output "$OUT/per_image.csv"
fi

if run 6; then
    echo "=== 6: statistical shape model from the manual outlines"
    python scripts/06_build_shape_model.py --csv "$REVIEW_CSV" --labels-root "$LABELS_ROOT" --output-dir "$OUT/ssm"
fi

if run 7; then
    echo "=== 7: fit the shape model to the nnU-Net masks (VH = landmarks 15-60)"
    python scripts/07_fit_shape_model.py --nnunet-dir "$OUT/seg_nnunet" --dicom-dir "$STUDY/dicom" \
        --shape-model "$OUT/ssm/pca/pca_shape_model.npz" --output-csv "$OUT/ssm_nnunet.csv"
fi

RATER_NAMES=$(for r in $RATERS; do printf '%s ' "${r%%=*}"; done)

if run 8; then
    echo "=== 8: landmark bias on the manual correspondence landmarks"
    # shellcheck disable=SC2086
    python scripts/08_ssm_landmark_bias.py --shape-model-dir "$OUT/ssm" --study-log "$STUDY/log.csv" \
        --per-image "$OUT/per_image.csv" --raters $RATER_NAMES --output-csv "$OUT/ssm_landmark_bias.csv"
fi

if run 9; then
    echo "=== 9: statistics"
    # shellcheck disable=SC2086
    python scripts/09_statistics.py --per-image "$OUT/per_image.csv" --raters $RATER_NAMES \
        --ssm-csv "$OUT/ssm_nnunet.csv" --axis-dir "$OUT/axis_sensitivity" --output-dir "$OUT/statistics"
fi

if run 10; then
    echo "=== 10: figures"
    # shellcheck disable=SC2086
    python scripts/10_figures.py --per-image "$OUT/per_image.csv" --dicom-dir "$STUDY/dicom" --raters $RATER_NAMES \
        --ssm-csv "$OUT/ssm_nnunet.csv" --output-dir "$OUT/figures"
fi
