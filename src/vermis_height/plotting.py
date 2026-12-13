"""Matplotlib helpers for the paper figures."""

from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .imfusion import mm_to_pixel  # noqa: E402


def style():

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def save(fig, path: Path):
    """Write <path>.png and <path>.pdf."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def crop_box(mask: np.ndarray, spacing_xy_mm, half_mm: float):
    """(r0, r1, c0, c1) of a square of +-half_mm around the mask centroid."""

    rows, cols = np.nonzero(mask)
    rc, cc = rows.mean(), cols.mean()

    sx, sy = spacing_xy_mm
    hr, hc = half_mm / sy, half_mm / sx

    return int(max(rc - hr, 0)), int(min(rc + hr, mask.shape[0])), int(max(cc - hc, 0)), int(min(cc + hc, mask.shape[1]))


def show_crop(ax, gray, box, spacing_xy_mm, scale_bar=True):

    r0, r1, c0, c1 = box
    sx, sy = spacing_xy_mm

    ax.imshow(gray[r0:r1, c0:c1], cmap="gray", extent=[c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5])
    ax.set_xlim(c0 - 0.5, c1 - 0.5)
    ax.set_ylim(r1 - 0.5, r0 - 0.5)
    ax.set_aspect(sy / sx)
    ax.axis("off")

    if scale_bar:
        bar = 5 / sx
        ax.plot([c1 - bar - 8, c1 - 8], [r1 - 10, r1 - 10], color="white", lw=2.5)
        ax.text(c1 - bar / 2 - 8, r1 - 16, "5 mm", color="white", ha="center", va="bottom", fontsize=9)


def contour(ax, mask, color, lw=1.2, ls="-"):

    ax.contour(np.arange(mask.shape[1]), np.arange(mask.shape[0]), mask.astype(float), levels=[0.5],
               colors=[color], linewidths=lw, linestyles=ls)


def rater_line(ax, row, rater, shape, spacing_xy_mm, **kw):
    """Draw an observer's ImFusion line (columns <rater>_x0_mm ...) on an image."""

    ra, ca = mm_to_pixel(row[f"{rater}_x0_mm"], row[f"{rater}_y0_mm"], shape, spacing_xy_mm)
    rb, cb = mm_to_pixel(row[f"{rater}_x1_mm"], row[f"{rater}_y1_mm"], shape, spacing_xy_mm)

    ax.plot([ca, cb], [ra, rb], **kw)


def panel_letter(ax, letter):

    ax.text(0.02, 0.98, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", va="top", ha="left",
            color="white", bbox=dict(facecolor="black", edgecolor="none", alpha=0.5, pad=2))
