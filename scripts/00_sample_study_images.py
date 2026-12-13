#!/usr/bin/env python3
"""
Draw the analysis set (paper Sec. 2.1): N midsagittal images with a manual
vermis outline, balanced over gestational age (GA) at birth.

* Candidates: rows of the plane-review CSV whose user_label contains
  "mid_saggital" (spelling as in the review tool).
* GA at birth is parsed from the original DICOM PatientID
  (e.g. "NB-Pat.004-SSW28+1-LT1" -> 28 + 1/7 weeks) and binned in 2-week
  bins.
* Round-robin over the bins (random bin order each round, seed 42); a
  candidate without a usable manual outline is replaced by the next
  candidate of the same bin.

Outputs in --output:

    dicom/001.dcm, dicom/001_seg.dcm, ...   de-identified copies of the
        images (one shared pseudo patient/study; SeriesDescription = the
        3-digit sample id) and the manual outline as a DICOM with the same
        tags (pixel data = mask). These are the files the observers
        measured in ImFusion.
    log.csv          every attempt; for successful ones: sample id
                     ("iterator"), original image path, original PatientID
                     (the infant), GA at birth
    selected_rows.csv

Source DICOMs are never modified.
"""

import argparse
import copy
import random
import re
from collections import defaultdict, deque
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


GA_PATTERN = re.compile(r"SSW\s*(\d{2})(?:\s*\+\s*(\d))?", re.IGNORECASE)

PIXEL_TAGS_TO_DROP = ["PlanarConfiguration", "SmallestImagePixelValue", "LargestImagePixelValue",
                      "PixelPaddingValue", "NumberOfFrames"]


def parse_gestational_age(patient_id: str):

    m = GA_PATTERN.search(str(patient_id))

    return None if m is None else int(m.group(1)) + int(m.group(2) or 0) / 7.0


def build_segmentation_index(segmentation_root: Path) -> dict:
    """lowercase '<patient>_<uniqueid>' -> NIfTI path (first occurrence wins)."""

    index = {}

    for p in Path(segmentation_root).rglob("*"):

        name = p.name.lower()

        if not p.is_file():
            continue

        for ext in (".nii.gz", ".nii"):
            if name.endswith(ext):
                index.setdefault(name[: -len(ext)], p)
                break

    return index


def us_pixel_spacing(ds):
    """[row, col] spacing in mm: PixelSpacing, else the smallest 2D US region in cm."""

    if hasattr(ds, "PixelSpacing"):
        return [float(x) for x in ds.PixelSpacing], "PixelSpacing"

    valid = []

    for r in getattr(ds, "SequenceOfUltrasoundRegions", None) or []:
        try:
            if int(r.RegionSpatialFormat) != 1 or int(r.PhysicalUnitsXDirection) != 3 or int(r.PhysicalUnitsYDirection) != 3:
                continue
            dx, dy = float(r.PhysicalDeltaX), float(r.PhysicalDeltaY)
            if dx <= 0 or dy <= 0:
                continue
            area = (int(r.RegionLocationMaxX1) - int(r.RegionLocationMinX0)) * (int(r.RegionLocationMaxY1) - int(r.RegionLocationMinY0))
            valid.append((area, dy, dx))
        except (AttributeError, ValueError, TypeError):
            continue

    if valid:
        _, dy, dx = min(valid, key=lambda v: v[0])
        return [dy * 10.0, dx * 10.0], "us_region"

    return None, "none"


def mask_to_dicom_shape(mask: np.ndarray, rows: int, columns: int):
    """NIfTI mask -> (rows, columns); collapses RGB channels, transposes if needed."""

    mask = np.squeeze(np.asarray(mask))
    ops = []

    if mask.ndim == 3 and mask.shape[-1] in (3, 4):
        mask = mask.max(axis=-1)
        ops.append("collapse_channels")

    if mask.ndim == 2 and mask.shape == (rows, columns):
        return mask, "+".join(ops) or "none"

    if mask.ndim == 2 and mask.shape == (columns, rows):
        return mask.T, "+".join(ops + ["transpose"])

    raise ValueError(f"Cannot map NIfTI mask {mask.shape} to DICOM ({rows}, {columns})")


def deidentify(ds, sample_number: int, study: dict):
    """One pseudo patient and study for all images; SeriesDescription = sample id."""

    ds.PatientID = study["patient_id"]
    ds.PatientName = study["patient_name"]
    ds.PatientBirthDate = ""
    ds.PatientSex = ""

    ds.StudyInstanceUID = study["study_uid"]
    ds.StudyID = "1"
    ds.AccessionNumber = ""
    ds.StudyDescription = study["study_description"]

    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber = 2 * sample_number - 1
    ds.SeriesDescription = f"{sample_number:0{study['pad']}d}"

    ds.SOPInstanceUID = generate_uid()
    ds.InstanceNumber = 1

    if hasattr(ds, "file_meta"):
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID


def segmentation_dicom(image_ds, mask: np.ndarray):
    """Tag copy of the image with the binary mask as 8-bit pixel data (Modality SEG)."""

    seg = copy.deepcopy(image_ds)

    for tag in PIXEL_TAGS_TO_DROP:
        if tag in seg:
            delattr(seg, tag)

    seg.SamplesPerPixel = 1
    seg.PhotometricInterpretation = "MONOCHROME2"
    seg.BitsAllocated = 8
    seg.BitsStored = 8
    seg.HighBit = 7
    seg.PixelRepresentation = 0

    pixel_bytes = (mask > 0).astype(np.uint8).tobytes()
    if len(pixel_bytes) % 2:
        pixel_bytes += b"\x00"
    seg.PixelData = pixel_bytes
    seg["PixelData"].VR = "OB"
    seg.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    seg.Modality = "SEG"
    seg.SeriesInstanceUID = generate_uid()
    seg.SOPInstanceUID = generate_uid()
    seg.file_meta.MediaStorageSOPInstanceUID = seg.SOPInstanceUID
    seg.SeriesDescription = f"{image_ds.SeriesDescription}_seg"
    seg.SeriesNumber = int(image_ds.SeriesNumber) + 1
    seg.InstanceNumber = 1

    return seg


def build_pair(candidate: dict, sample_number: int, seg_index: dict, study: dict):

    source = pydicom.dcmread(str(candidate["path"]))

    series_description = str(source.SeriesDescription).strip()

    if int(getattr(source, "NumberOfFrames", 1) or 1) > 1:
        raise ValueError("multi-frame source")

    nifti_path = seg_index.get(series_description.lower())

    if nifti_path is None:
        raise FileNotFoundError(f"no manual outline for {series_description}")

    # the outline: every labelled pixel of the manual label map
    mask, operation = mask_to_dicom_shape(
        (nib.load(str(nifti_path)).get_fdata() > 0).astype(np.uint8), int(source.Rows), int(source.Columns),
    )

    if mask.sum() == 0:
        raise ValueError("empty outline")

    image = copy.deepcopy(source)
    deidentify(image, sample_number, study)

    spacing, spacing_source = us_pixel_spacing(source)

    if spacing is None:
        raise ValueError("no pixel spacing")

    # plain geometry so ImFusion places image and outline identically
    image.FrameOfReferenceUID = generate_uid()
    image.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    image.ImagePositionPatient = [0, 0, 0]
    image.PixelSpacing = [float(spacing[0]), float(spacing[1])]
    if not hasattr(image, "SliceThickness"):
        image.SliceThickness = 1.0

    info = {"series_description": series_description, "nifti_path": str(nifti_path),
            "mask_operation": operation, "pixel_spacing_source": spacing_source}

    return image, segmentation_dicom(image, mask), info


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="plane-review CSV with columns image_path, user_label")
    ap.add_argument("--segmentation-root", required=True, help="manual outlines: <root>/<patient>/<SeriesDescription>.nii[.gz]")
    ap.add_argument("--output", required=True)
    ap.add_argument("--number", type=int, default=100)
    ap.add_argument("--label", default="mid_saggital")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ga-bin-width", type=int, default=2)
    args = ap.parse_args()

    output = Path(args.output).resolve()
    dicom_dir = output / "dicom"
    dicom_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    filtered = df[df["user_label"].astype(str).str.contains(args.label, case=False, na=False)]

    seg_index = build_segmentation_index(Path(args.segmentation_root))

    candidates = []

    for csv_row, row in filtered.iterrows():

        path = Path(row["image_path"]).expanduser().resolve()

        try:
            patient_id = str(getattr(pydicom.dcmread(str(path), stop_before_pixels=True), "PatientID", ""))
        except Exception:
            continue

        ga = parse_gestational_age(patient_id)

        if ga is None:
            continue

        lo = (int(ga) // args.ga_bin_width) * args.ga_bin_width

        candidates.append({"csv_row": csv_row, "path": path, "user_label": str(row["user_label"]),
                           "original_patient_id": patient_id, "ga_weeks": round(ga, 2),
                           "ga_bin_lo": lo, "ga_bin": f"{lo}-{lo + args.ga_bin_width - 1}"})

    print(f"{len(filtered)} midsagittal rows, {len(candidates)} candidates with GA at birth")

    rng = random.Random(args.seed)

    bins = defaultdict(list)
    for c in candidates:
        bins[c["ga_bin_lo"]].append(c)

    queues = {}
    for lo in sorted(bins):
        rng.shuffle(bins[lo])
        queues[lo] = deque(bins[lo])

    study = {"patient_id": "PROBE", "patient_name": "PROBE^SAMPLE", "study_uid": generate_uid(),
             "study_description": f"probe_{args.label}_n{args.number}", "pad": len(str(args.number))}

    log, n_done, attempt = [], 0, 0

    while n_done < args.number:

        active = [lo for lo, q in queues.items() if q]
        if not active:
            break

        rng.shuffle(active)

        for lo in active:

            if n_done >= args.number:
                break

            while queues[lo]:

                cand = queues[lo].popleft()
                attempt += 1

                entry = {"attempt": attempt, "iterator": "", "csv_row": cand["csv_row"],
                         "original_image_path": str(cand["path"]), "original_patient_id": cand["original_patient_id"],
                         "ga_weeks": cand["ga_weeks"], "ga_bin": cand["ga_bin"], "status": "", "error": ""}

                try:
                    image, seg, info = build_pair(cand, n_done + 1, seg_index, study)
                except Exception as e:
                    entry.update(status="skipped", error=f"{type(e).__name__}: {e}")
                    log.append(entry)
                    continue

                name = str(image.SeriesDescription)
                image.save_as(str(dicom_dir / f"{name}.dcm"))
                seg.save_as(str(dicom_dir / f"{name}_seg.dcm"))

                n_done += 1
                entry.update(info, iterator=n_done, new_image_path=str(dicom_dir / f"{name}.dcm"),
                             new_segmentation_path=str(dicom_dir / f"{name}_seg.dcm"), status="success")
                log.append(entry)
                print(f"[{n_done:03d}/{args.number}] GA {cand['ga_weeks']} ({cand['ga_bin']})")
                break

    log = pd.DataFrame(log)
    log.to_csv(output / "log.csv", index=False)

    ok = log[log["status"] == "success"]
    selected = df.loc[ok["csv_row"]].copy()
    selected.insert(0, "iterator", ok["iterator"].values)
    selected.to_csv(output / "selected_rows.csv")

    print(f"\n{len(ok)} images, {(log['status'] == 'skipped').sum()} candidates skipped")
    print(ok.groupby("ga_bin").size().to_string())


if __name__ == "__main__":
    main()
