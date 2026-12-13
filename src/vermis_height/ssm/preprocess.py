"""SSM step 1: crop the ultrasound sector and resize image and label to 224 x 224.

The crop is the ultrasound region from the DICOM region calibration
(fallback: the single large bright contour). Outputs are 2D NIfTIs stored
transposed as (W, H, 1) with affine diag(spacing_x, -spacing_y, 1), where
the spacing is the effective spacing after crop + resize (anisotropic).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import nibabel as nib
import numpy as np
import pydicom


GRID = 224

# PhysicalUnitsX/YDirection code for centimetres (compared as string)
DICOM_UNITS_CM = "3"


@dataclass
class UltrasoundRegion:

    spatial_format: Optional[int] = None
    location_min_x0: Optional[int] = None
    location_min_y0: Optional[int] = None
    location_max_x1: Optional[int] = None
    location_max_y1: Optional[int] = None
    units_x: Optional[str] = None
    units_y: Optional[str] = None
    delta_x: Optional[float] = None
    delta_y: Optional[float] = None


def parse_ultrasound_regions(dcm: pydicom.Dataset) -> Optional[List[UltrasoundRegion]]:

    if not hasattr(dcm, "SequenceOfUltrasoundRegions"):
        return None

    return [
        UltrasoundRegion(
            spatial_format=getattr(r, "RegionSpatialFormat", None),
            location_min_x0=getattr(r, "RegionLocationMinX0", None),
            location_min_y0=getattr(r, "RegionLocationMinY0", None),
            location_max_x1=getattr(r, "RegionLocationMaxX1", None),
            location_max_y1=getattr(r, "RegionLocationMaxY1", None),
            units_x=str(getattr(r, "PhysicalUnitsXDirection", None)),
            units_y=str(getattr(r, "PhysicalUnitsYDirection", None)),
            delta_x=getattr(r, "PhysicalDeltaX", None),
            delta_y=getattr(r, "PhysicalDeltaY", None),
        )
        for r in dcm.SequenceOfUltrasoundRegions
    ]


def region_pixel_spacing_mm(dcm, regions: Optional[List[UltrasoundRegion]]) -> Tuple[float, float]:
    """(spacing_x, spacing_y) in mm of the original image; 1.0 if unknown."""

    for r in regions or []:

        if r.spatial_format == 1 and r.delta_x and r.delta_y:

            factor_x = 10.0 if r.units_x == DICOM_UNITS_CM else 1.0
            factor_y = 10.0 if r.units_y == DICOM_UNITS_CM else 1.0

            return abs(float(r.delta_x)) * factor_x, abs(float(r.delta_y)) * factor_y

    if hasattr(dcm, "PixelSpacing"):
        try:
            row_spacing, col_spacing = [float(v) for v in dcm.PixelSpacing]
            return col_spacing, row_spacing
        except Exception:
            pass

    return 1.0, 1.0


def find_ultrasound_crop(gray: np.ndarray, regions: Optional[List[UltrasoundRegion]]) -> Optional[Tuple[int, int, int, int]]:
    """(x, y, w, h) of the ultrasound sector in original pixels."""

    for r in regions or []:

        corners = (r.location_min_x0, r.location_min_y0, r.location_max_x1, r.location_max_y1)

        if r.spatial_format == 1 and None not in corners:

            x0 = max(0, min(int(r.location_min_x0), gray.shape[1]))
            x1 = max(0, min(int(r.location_max_x1), gray.shape[1]))
            y0 = max(0, min(int(r.location_min_y0), gray.shape[0]))
            y1 = max(0, min(int(r.location_max_y1), gray.shape[0]))

            if x1 > x0 and y1 > y0:
                return (x0, y0, x1 - x0, y1 - y0)

    # fallback: the one large bright region
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = [b for b in boxes if b[2] * b[3] > 10000]

    if len(boxes) != 1:
        print(f"    Warning: expected 1 ultrasound contour, found {len(boxes)}")
        return None

    return boxes[0]


def load_and_preprocess(dcm_path: Path, height: int = GRID, width: int = GRID) -> Optional[dict]:
    """
    Returns {image (height, width) float32, bbox (x, y, w, h), original_shape,
    spacing_xy_mm (of the original image)} or None.
    """

    try:
        dcm = pydicom.dcmread(str(dcm_path))
        arr = dcm.pixel_array
    except Exception as e:
        print(f"    Cannot read DICOM {dcm_path}: {e}")
        return None

    n_frames = int(getattr(dcm, "NumberOfFrames", 1) or 1)

    if n_frames > 1 and arr.ndim >= 3 and arr.shape[0] == n_frames:
        arr = arr[0]

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    if arr.ndim == 2:
        gray = cv2.normalize(arr.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
    else:
        print(f"    Unexpected pixel shape {arr.shape}")
        return None

    regions = parse_ultrasound_regions(dcm)

    bbox = find_ultrasound_crop(gray, regions)

    if bbox is None:
        return None

    x, y, w, h = bbox

    cropped = gray[y:y + h, x:x + w]

    if cropped.size == 0:
        return None

    return {
        "image": cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32),
        "bbox": bbox,
        "original_shape": gray.shape,
        "spacing_xy_mm": region_pixel_spacing_mm(dcm, regions),
    }


def label_to_2d(label: np.ndarray) -> Optional[np.ndarray]:
    """Squeeze; labels drawn on RGB frames come as (H, W, 3/4): take one channel."""

    label = np.squeeze(label)

    if label.ndim == 3:

        channel_axes = [ax for ax, size in enumerate(label.shape) if size in (3, 4)]

        if not channel_axes:
            return None

        label = np.take(label, 0, axis=channel_axes[0])

    return label if label.ndim == 2 else None


def preprocess_label(
    label: np.ndarray,
    bbox: Tuple[int, int, int, int],
    image_shape: Tuple[int, int],
    height: int = GRID,
    width: int = GRID,
) -> Optional[np.ndarray]:
    """Crop a label in DICOM pixel layout like its image; nearest-neighbour resize."""

    label = label_to_2d(label)

    if label is None:
        return None

    # some labels were saved with rows/cols swapped relative to the DICOM
    if label.shape != tuple(image_shape) and label.shape == tuple(image_shape)[::-1]:
        label = label.T

    x, y, w, h = bbox

    if y + h > label.shape[0] or x + w > label.shape[1]:
        print(f"    Crop {bbox} outside label of shape {label.shape}")
        return None

    cropped = label[y:y + h, x:x + w]

    if cropped.size == 0:
        return None

    return cv2.resize(cropped.astype(np.int32), (width, height), interpolation=cv2.INTER_NEAREST)


def output_spacing(bbox, spacing_xy_mm, height: int = GRID, width: int = GRID) -> Tuple[float, float]:
    """Effective (spacing_x, spacing_y) in mm after crop + resize."""

    _, _, crop_w, crop_h = bbox

    return spacing_xy_mm[0] * crop_w / width, spacing_xy_mm[1] * crop_h / height


def save_grid_nifti(array2d: np.ndarray, output_path: Path, spacing_x_mm: float, spacing_y_mm: float, is_label: bool):
    """Store a (H, W) array transposed as (W, H, 1) with affine diag(sx, -sy, 1)."""

    affine = np.eye(4)
    affine[0, 0] = spacing_x_mm
    affine[1, 1] = -spacing_y_mm

    dtype = np.int16 if is_label else np.float32

    nii = nib.Nifti1Image(array2d.T[:, :, np.newaxis].astype(dtype), affine)
    nii.set_data_dtype(dtype)
    nii.set_qform(affine, code=1)
    nii.set_sform(affine, code=1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    nib.save(nii, str(output_path))


def grid_spacing_row_col(nifti_path: Path) -> Tuple[float, float]:
    """(row, col) spacing in mm of a grid image written by save_grid_nifti."""

    affine = nib.load(str(nifti_path)).affine

    return abs(affine[1, 1]), abs(affine[0, 0])
