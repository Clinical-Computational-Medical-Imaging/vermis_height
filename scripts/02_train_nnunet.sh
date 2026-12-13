#!/usr/bin/env bash
# Train the 2D nnU-Net (v2) vermis model (paper Sec. 2.3).
#
# nnU-Net's default 2D configuration on this dataset is the one reported in
# the paper: PlainConvUNet, patch size 896 x 1536, batch size 2, target
# spacing 0.122 mm, 1000 epochs x 250 iterations, initial learning rate
# 0.01, weight decay 3e-5. Trained on all training cases (fold "all").
#
# Requires nnUNet_raw / nnUNet_preprocessed / nnUNet_results to be set and
# the dataset from 01_prepare_nnunet_dataset.py at
# $nnUNet_raw/Dataset${DATASET_ID}_midsagittal_vermis.

set -euo pipefail

DATASET_ID="${DATASET_ID:-010}"

nnUNetv2_plan_and_preprocess -d "$DATASET_ID" --verify_dataset_integrity
nnUNetv2_train "$DATASET_ID" 2d all
