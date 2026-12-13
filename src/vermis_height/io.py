"""Reading ultrasound DICOMs and label maps.

Conventions used throughout the package:

* Images and label maps are 2D arrays in DICOM pixel layout, i.e.
  (row, col) with row 0 at the top of the displayed image.
* A label map comes with an affine (A, t) that maps pixel centres to
  world coordinates in millimetres::

      world_mm = A @ [row, col] + t        (A: 3 x 2, t: 3)

  so measurements do not depend on how a label map is stored
  (transposed, flipped, anisotropic pixels).
"""

from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import nibabel as nib
import numpy as np
import pydicom


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# DICOM PhysicalUnitsX/YDirection code for centimetres
DICOM_UNITS_CM = 3

# DICOM PatientAge units (e.g. "006D", "004W")
AGE_UNITS_DAYS = {"D": 1, "W": 7, "M": 30.44, "Y": 365.25}


# ============================================================
# Finding files
# ============================================================

def is_dicom(path: Path) -> bool:

    if path.suffix.lower() in (".dcm", ".dicom"):
        return True

    if path.suffix:
        return False

    # DICOMs often have no extension; check the "DICM" preamble marker
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def is_segmentation_dicom(path: Path) -> bool:
    """Segmentations stored as DICOM (Modality SEG, e.g. 001_seg.dcm)."""

    try:
        dcm = pydicom.dcmread(str(path), stop_before_pixels=True)
    except Exception:
        return False

    return str(getattr(dcm, "Modality", "")).upper() == "SEG"


def find_images(input_dir: Path) -> Iterator[Path]:
    """Ultrasound images below input_dir; segmentation DICOMs are skipped."""

    for path in sorted(Path(input_dir).rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path

        elif is_dicom(path) and not is_segmentation_dicom(path):
            yield path


def find_label_files(input_path: Path) -> list:
    """NIfTI label maps and segmentation DICOMs (*_seg.dcm) below input_path."""

    input_path = Path(input_path)

    if input_path.is_file():
        return [input_path]

    files = (
        list(input_path.rglob("*.nii"))
        + list(input_path.rglob("*.nii.gz"))
        + list(input_path.rglob("*_seg.dcm"))
    )

    return sorted(files)


def sample_id_from_path(path: Path) -> str:
    """001.nii.gz -> 001, 001_seg.dcm -> 001."""

    name = Path(path).name

    for ext in ("_seg.dcm", ".nii.gz", ".nii", ".dcm"):
        if name.endswith(ext):
            return name[: -len(ext)]

    return name


# ============================================================
# DICOM
# ============================================================

def get_pixel_spacing_mm(dcm: pydicom.Dataset) -> Tuple[float, float]:
    """
    (spacing_x, spacing_y) in mm/pixel, from the ultrasound region
    calibration (first region with RegionSpatialFormat 1) or PixelSpacing.
    Falls back to 1.0 if neither exists.
    """

    for r in getattr(dcm, "SequenceOfUltrasoundRegions", []):

        delta_x = getattr(r, "PhysicalDeltaX", None)
        delta_y = getattr(r, "PhysicalDeltaY", None)

        if getattr(r, "RegionSpatialFormat", None) == 1 and delta_x and delta_y:

            factor_x = 10.0 if getattr(r, "PhysicalUnitsXDirection", None) == DICOM_UNITS_CM else 1.0
            factor_y = 10.0 if getattr(r, "PhysicalUnitsYDirection", None) == DICOM_UNITS_CM else 1.0

            return abs(delta_x) * factor_x, abs(delta_y) * factor_y

    if hasattr(dcm, "PixelSpacing"):

        row_spacing, col_spacing = [float(v) for v in dcm.PixelSpacing]

        return col_spacing, row_spacing

    return 1.0, 1.0


def load_dicom(path: Path) -> Tuple[np.ndarray, Tuple[float, float], Optional[str]]:
    """
    Returns (pixel array as (H, W) or (H, W, 3), (spacing_x, spacing_y)
    in mm, SeriesDescription or None). Cine loops: the first frame.
    """

    dcm = pydicom.dcmread(str(path))

    arr = dcm.pixel_array

    n_frames = int(getattr(dcm, "NumberOfFrames", 1) or 1)

    if n_frames > 1 and arr.ndim >= 3 and arr.shape[0] == n_frames:
        print(f"    Multi-frame DICOM ({n_frames} frames); using frame 0")
        arr = arr[0]

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]

    spacing_xy_mm = get_pixel_spacing_mm(dcm)

    series_description = str(getattr(dcm, "SeriesDescription", "")).strip() or None

    return arr, spacing_xy_mm, series_description


def to_gray(arr: np.ndarray) -> np.ndarray:
    """(H, W) or (H, W, 3) pixel array -> (H, W) uint8."""

    if arr.ndim == 3:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    return cv2.normalize(arr.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def postnatal_age_days(dicom_path: Path) -> float:
    """Postnatal age at imaging from the DICOM tag PatientAge (e.g. 006D, 004W)."""

    age = str(pydicom.dcmread(str(dicom_path), stop_before_pixels=True).PatientAge)

    return int(age[:3]) * AGE_UNITS_DAYS[age[3]]


# ============================================================
# Label maps
# ============================================================

def dicom_affine(spacing_xy_mm: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """(A, t) for a label map in DICOM pixel layout: world = (col * sx, row * sy)."""

    spacing_x, spacing_y = spacing_xy_mm

    A = np.array([[0.0, spacing_x], [spacing_y, 0.0], [0.0, 0.0]])

    return A, np.zeros(3)


def load_label_2d(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (label (H, W) int32, A (3, 2), t (3,)) with

        world_mm = A @ [row, col] + t

    NIfTI: singleton axes are dropped; labels drawn on RGB frames can come
    back with a channel axis of size 3/4 (identical values), which is
    collapsed to its first channel. The spacing comes from the NIfTI affine.

    DICOM (e.g. 001_seg.dcm): read in its pixel grid with the DICOM spacing.
    """

    path = Path(path)

    if path.suffix.lower() == ".dcm":

        arr, spacing_xy_mm, _ = load_dicom(path)

        if arr.ndim == 3:
            arr = arr[:, :, 0]

        A, t = dicom_affine(spacing_xy_mm)

        return np.ascontiguousarray(arr.astype(np.int32)), A, t

    nii = nib.load(str(path))

    data = np.asanyarray(nii.dataobj)

    # dims beyond 3 (time / vector) are not covered by the affine
    while data.ndim > 3:
        data = data[..., 0]

    while data.ndim < 3:
        data = data[..., np.newaxis]

    spatial_axes = [ax for ax in range(3) if data.shape[ax] > 1]

    if len(spatial_axes) == 3:

        channel_axes = [ax for ax in spatial_axes if data.shape[ax] in (3, 4)]

        if not channel_axes:
            raise ValueError(f"Label is 3D ({data.shape}), expected a 2D slice")

        spatial_axes.remove(channel_axes[-1])

    if len(spatial_axes) != 2:
        raise ValueError(f"Unexpected label shape {data.shape}")

    index = tuple(slice(None) if ax in spatial_axes else 0 for ax in range(3))

    # nibabel returns Fortran-ordered arrays; OpenCV needs C order
    label = np.ascontiguousarray(np.rint(data[index]).astype(np.int32))

    A = nii.affine[:3, spatial_axes]
    t = nii.affine[:3, 3]

    return label, A, t


def save_label_nifti(label: np.ndarray, spacing_xy_mm: Tuple[float, float], output_path: Path):
    """
    Save a (H, W) label in DICOM pixel layout as a (H, W, 1) NIfTI whose
    affine is diag(spacing_y, spacing_x, 1).
    """

    spacing_x, spacing_y = spacing_xy_mm

    affine = np.diag([spacing_y, spacing_x, 1.0, 1.0])

    nii = nib.Nifti1Image(label.astype(np.int16)[:, :, np.newaxis], affine)
    nii.set_data_dtype(np.int16)
    nii.set_qform(affine, code=1)
    nii.set_sform(affine, code=1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    nib.save(nii, str(output_path))
