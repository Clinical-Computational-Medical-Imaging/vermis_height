"""Reading the observers' vermis-height lines from ImFusion workspaces (.iws).

Each observer drew one straight line per image in an ImFusion Suite
workspace. A workspace is XML; every 2-point line annotation holds its
end points in world coordinates (mm). ImFusion places the image centre at
the world origin with y pointing down (see mm_to_pixel).
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


WORKSPACE_EXTENSIONS = {".iws", ".txt", ".xml"}


def _params_of(prop: ET.Element) -> dict:
    """Direct <param> children of a <property> as name -> text."""

    return {p.get("name"): (p.text or "").strip() for p in prop.findall("param")}


def _parse_label_text_mm(text: str) -> Optional[float]:

    match = re.match(r"\s*([-+]?[\d.]+)\s*(mm|cm)", text or "")

    if not match:
        return None

    value = float(match.group(1))

    return value * 10.0 if match.group(2) == "cm" else value


def parse_workspace(path: Path) -> pd.DataFrame:
    """
    One row per 2-point line annotation. The length is computed from the
    end points (mm); label_text_mm is ImFusion's rounded on-screen label,
    kept as a cross-check.
    """

    root = ET.parse(str(path)).getroot()

    data_names = {}

    for data in root.iter("property"):

        if data.get("name") != "Data":
            continue

        p = _params_of(data)

        if "uid" in p:
            data_names[p["uid"]] = p.get("name", "")

    rows = []

    for annotations in root.findall("property[@name='Annotations']"):

        for ann in annotations.findall("property"):

            p = _params_of(ann)

            values = [float(v) for v in p.get("points", "").split()]

            if len(values) != 6:
                continue

            a, b = np.array(values[:3]), np.array(values[3:])

            uid = p.get("parentDataUid", "")

            rows.append({
                "workspace": Path(path).stem,
                "data_name": data_names.get(uid, ""),
                "annotation_type": ann.get("name"),
                "length_mm": float(np.linalg.norm(b - a)),
                "label_text_mm": _parse_label_text_mm(p.get("labelText", "")),
                "x0_mm": a[0], "y0_mm": a[1], "x1_mm": b[0], "y1_mm": b[1],
            })

    return pd.DataFrame(rows)


def load_lines(input_path: Path) -> pd.DataFrame:
    """All line annotations of one workspace file (or a folder of them)."""

    input_path = Path(input_path)

    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(p for p in input_path.rglob("*") if p.suffix.lower() in WORKSPACE_EXTENSIONS)

    frames = [parse_workspace(f) for f in files]

    if not frames:
        return pd.DataFrame(columns=["workspace", "data_name", "length_mm"])

    return pd.concat(frames, ignore_index=True)


def lines_per_image(lines: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    One measurement per image. ImFusion names each dataset after the
    loaded file's SeriesDescription, which is the sample id. If an
    observer drew several lines on one image the longest is taken;
    <name>_n_lines tells how many there were.
    """

    lines = lines[lines["data_name"].astype(str) != ""].rename(columns={"data_name": "sample_id"})

    longest = lines.loc[lines.groupby("sample_id")["length_mm"].idxmax()]

    out = pd.DataFrame({
        "sample_id": longest["sample_id"].astype(str).to_numpy(),
        name: longest["length_mm"].to_numpy(),
        f"{name}_n_lines": lines.groupby("sample_id").size().loc[longest["sample_id"]].to_numpy(),
    })

    for col in ("x0_mm", "y0_mm", "x1_mm", "y1_mm"):
        out[f"{name}_{col}"] = longest[col].to_numpy()

    return out


def parse_rater_specs(specs: List[str]) -> Dict[str, Path]:
    """["rater1=/a.iws", ...] -> {"rater1": Path("/a.iws"), ...}."""

    raters = {}

    for spec in specs:

        name, sep, path = spec.partition("=")

        if not sep:
            name, path = Path(spec).stem, spec

        raters[name.strip().replace(" ", "_")] = Path(path)

    return raters


def load_raters(specs: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """Per-image table with one column per observer (outer join), observer names."""

    raters = parse_rater_specs(specs)

    table = None

    for name, path in raters.items():

        per_image = lines_per_image(load_lines(path), name)

        print(f"{name}: {len(per_image)} images measured ({path.name})")

        table = per_image if table is None else table.merge(per_image, on="sample_id", how="outer")

    return table, list(raters)


def mm_to_pixel(x_mm: float, y_mm: float, shape, spacing_xy_mm) -> Tuple[float, float]:
    """ImFusion world (mm, image centre at the origin, y down) -> (row, col)."""

    h, w = shape
    spacing_x, spacing_y = spacing_xy_mm

    return y_mm / spacing_y + h / 2, x_mm / spacing_x + w / 2


def line_angle_from_vertical_deg(row: pd.Series, rater: str) -> float:
    """Unsigned angle of an observer's line from the image vertical."""

    dx = row[f"{rater}_x1_mm"] - row[f"{rater}_x0_mm"]
    dy = row[f"{rater}_y1_mm"] - row[f"{rater}_y0_mm"]

    return float(np.degrees(np.arctan2(abs(dx), abs(dy))))
