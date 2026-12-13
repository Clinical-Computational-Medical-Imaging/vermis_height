"""Sanity checks of the centroid-chord rule on synthetic masks."""

import cv2
import numpy as np
import pytest

from vermis_height.chord import largest_component_filled, measure_vermis
from vermis_height.io import dicom_affine


def ellipse_mask(shape, center, axes_px, angle_deg):
    """Filled ellipse; angle_deg rotates the first axis (horizontal at 0) in image coordinates."""

    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, center, axes_px, angle_deg, 0, 360, 1, thickness=-1)

    return mask.astype(bool)


def test_vertical_ellipse_height():

    # semi-axes 40 px vertical, 25 px horizontal at 0.1 mm/px -> VH 8 mm
    mask = ellipse_mask((200, 200), (100, 100), (25, 40), 0)
    A, t = dicom_affine((0.1, 0.1))

    result = measure_vermis(mask, A, t)

    assert result["height_mm"] == pytest.approx(8.0, abs=0.15)
    assert result["ap_mm"] == pytest.approx(5.0, abs=0.15)
    assert abs(result["pca_angle_deg"]) < 1
    assert not result["axis_clamped"]


def test_anisotropic_pixels_measure_the_same():

    # same physical ellipse sampled with 0.1 x 0.2 mm pixels (rows half as many)
    iso = ellipse_mask((200, 200), (100, 100), (25, 40), 0)
    aniso = ellipse_mask((100, 200), (100, 50), (25, 20), 0)

    h_iso = measure_vermis(iso, *dicom_affine((0.1, 0.1)))["height_mm"]
    h_aniso = measure_vermis(aniso, *dicom_affine((0.1, 0.2)))["height_mm"]

    assert h_aniso == pytest.approx(h_iso, abs=0.25)


def test_axis_is_limited_to_window():

    # long axis tilted 40 deg from the vertical: the chord is taken at 20 deg
    mask = ellipse_mask((300, 300), (150, 150), (20, 80), 40)
    A, t = dicom_affine((0.1, 0.1))

    limited = measure_vermis(mask, A, t, max_axis_angle=20)
    free = measure_vermis(mask, A, t, max_axis_angle=None)

    assert limited["axis_clamped"]
    assert abs(limited["pca_angle_deg"]) == pytest.approx(40, abs=1.5)
    assert free["height_mm"] == pytest.approx(16.0, abs=0.3)
    assert limited["height_mm"] < free["height_mm"]


def test_largest_component_fills_holes():

    mask = ellipse_mask((200, 200), (100, 100), (25, 40), 0)
    mask[95:105, 95:105] = False          # hole
    mask[5:10, 5:10] = True               # stray island

    kept, n_components, _ = largest_component_filled(mask)

    assert n_components == 2
    assert kept[100, 100]
    assert not kept[7, 7]
