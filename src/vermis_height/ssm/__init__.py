"""Landmark-based statistical shape model (SSM), the comparator of paper Sec. 2.5.

    preprocess      DICOM + manual label -> 224 x 224 crop (images and labels)
    shape           contour sampling and Procrustes alignment
    correspondence  100 corresponding landmarks per shape via rigid + deformable CPD
    pca             generalised Procrustes alignment + PCA (point distribution model)
    fit             fit the model to a new (nnU-Net) mask, VH = |landmark 15 - landmark 60|
"""
