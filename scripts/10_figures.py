#!/usr/bin/env python3
"""
Figures (PNG + PDF) from per_image.csv and the study DICOMs.

    fig1_centroid_chord_method        paper Fig. 1
    fig2_bland_altman_chord           paper Fig. 2 (centroid chord vs each observer)
    figS_bland_altman_interobserver   observers against each other (same y-axis)
    figS_chord_vs_shape_model         chord and shape model vs the observers' mean
    figS_scatter                      observer pairs and chord vs each observer
    figS_segmentation_examples        manual vs nnU-Net outlines
    figS_examples                     close / typical / larger deviation
    figS_agreement_vs_pma             disagreement vs postmenstrual age
    figS_area_vs_height               area vs centroid chord
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vermis_height.chord import DEFAULT_MAX_AXIS_ANGLE, largest_component_filled, measure_vermis  # noqa: E402
from vermis_height.io import load_dicom, load_label_2d, to_gray  # noqa: E402
from vermis_height.plotting import contour, crop_box, panel_letter, rater_line, save, show_crop, style  # noqa: E402
from vermis_height.stats import icc, loa_repeated, percent_diff  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402


OBSERVER_COLORS = ["#d6336c", "#1c7ed6", "#7048e8", "#f08c00"]
COLORS = {"raters_mean": "0.3", "chord": "#2f9e44", "ssm": "#e8590c", "manual": "#f08c00", "auto": "#2f9e44"}


def load_case(row, dicom_dir: Path, label_column: str):

    arr, spacing_xy_mm, _ = load_dicom(dicom_dir / f"{row['sample_id']}.dcm")
    label, A, t = load_label_2d(Path(row[label_column]))
    mask, _, _ = largest_component_filled(label == 1)

    return to_gray(arr), spacing_xy_mm, mask, A, t


def fig_bland_altman(d, pairs, L, path, limit):

    fig, axes = plt.subplots(1, len(pairs), figsize=(4.3 * len(pairs), 4.2), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, (ref, test) in zip(axes, pairs):

        x, y = d[ref].to_numpy(float), d[test].to_numpy(float)
        pct = percent_diff(x, y)
        loa = loa_repeated(pct, d["infant"].to_numpy())

        ax.axhspan(loa["loa_lower"], loa["loa_upper"], color="0.93", zorder=0)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.scatter((x + y) / 2, pct, s=14, alpha=0.75, color=COLORS.get(test, "0.3"), edgecolor="none")
        ax.axhline(loa["bias"], color="k", lw=1.2)
        for v in (loa["loa_lower"], loa["loa_upper"]):
            ax.axhline(v, color="k", lw=1, ls="--")

        right = ax.get_xlim()[1]
        for v, text in ((loa["loa_upper"], f"{loa['loa_upper']:+.1f}%"), (loa["bias"], f"bias {loa['bias']:+.1f}%"),
                        (loa["loa_lower"], f"{loa['loa_lower']:+.1f}%")):
            ax.text(right, v, text, ha="right", va="center", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

        ax.set_title(f"{L[test]} vs {L[ref]}", fontsize=11)
        ax.set_xlabel("Mean of both [mm]")
        ax.set_ylim(-limit, limit)

    axes[0].set_ylabel("Difference [% of mean]")
    fig.tight_layout()
    save(fig, path)


def draw_measurement(ax, row, dicom_dir, R, L, title=None, half_mm=14):

    gray, spacing, mask, A, t = load_case(row, dicom_dir, "chord_label_path")
    result = measure_vermis(mask, A, t)

    show_crop(ax, gray, crop_box(mask, spacing, half_mm), spacing)
    contour(ax, mask, COLORS["auto"], lw=1)

    for r in R:
        rater_line(ax, row, r, gray.shape, spacing, color=COLORS[r], lw=1.6, ls="--", label=f"{L[r]} {row[r]:.1f} mm")

    (ra, ca), (rb, cb) = result["height_line"]
    ax.plot([ca, cb], [ra, rb], color=COLORS["chord"], lw=2.2, label=f"Centroid chord {result['height_mm']:.1f} mm")

    ax.legend(loc="lower left", fontsize=8, framealpha=0.85)
    if title:
        ax.set_title(title, fontsize=11)


def fig_method(d, dicom_dir, sample_id, R, L, path, max_axis_angle=DEFAULT_MAX_AXIS_ANGLE):

    row = d.set_index("sample_id").loc[sample_id].copy()
    row["sample_id"] = sample_id

    gray, spacing, mask, _, _ = load_case(row, dicom_dir, "chord_label_path")
    box = crop_box(mask, spacing, 14)
    rows, cols = np.nonzero(mask)
    rc, cc = rows.mean(), cols.mean()
    sx, sy = spacing
    reach = 14 / sy

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6))

    show_crop(axes[0], gray, box, spacing)
    axes[0].set_title("Ultrasound (midsagittal)", fontsize=11)

    show_crop(axes[1], gray, box, spacing, scale_bar=False)
    contour(axes[1], mask, COLORS["auto"], lw=1.5)
    axes[1].plot(cc, rc, "o", color="yellow", ms=6, label="centroid")
    for sign in (1, -1):
        a = sign * np.radians(max_axis_angle)
        axes[1].plot([cc - reach * np.sin(a) * sy / sx, cc + reach * np.sin(a) * sy / sx],
                     [rc - reach * np.cos(a), rc + reach * np.cos(a)], color="white", ls=":", lw=1)
    axes[1].plot([], [], color="white", ls=":", lw=1, label=f"±{max_axis_angle:g}° from vertical")
    axes[1].set_title(f"Segmentation, centroid, ±{max_axis_angle:g}° axis window", fontsize=11)
    axes[1].legend(loc="lower left", fontsize=8, framealpha=0.85)

    draw_measurement(axes[2], row, dicom_dir, R, L, "Chord inside the vermis vs observers")

    for ax, letter in zip(axes, "abc"):
        panel_letter(ax, letter)

    fig.tight_layout()
    save(fig, path)


def fig_segmentations(d, dicom_dir, path):

    test = d[d["split"] == "test"].sort_values("dice")
    train = d[d["split"] == "train"].sort_values("dice")

    picks = [(train, len(train) // 2, "Training image, median Dice"), (train, 0, "Training image, lowest Dice"),
             (test, len(test) // 2, "Held-out image, median Dice"), (test, 0, "Held-out image, lowest Dice")]
    picks = [(g.iloc[i], title) for g, i, title in picks if len(g)]

    fig, axes = plt.subplots(1, len(picks), figsize=(3.2 * len(picks), 3.7))

    for ax, (row, title), letter in zip(np.atleast_1d(axes), picks, "abcd"):

        gray, spacing, auto, _, _ = load_case(row, dicom_dir, "chord_label_path")
        manual_label, _, _ = load_label_2d(Path(row["chord_manual_label_path"]))
        manual, _, _ = largest_component_filled(manual_label == 1)

        show_crop(ax, gray, crop_box(auto, spacing, 13), spacing)
        contour(ax, manual, COLORS["manual"], lw=1.6)
        contour(ax, auto, COLORS["auto"], lw=1.2, ls="--")

        ax.set_title(f"{title}\nDice {row['dice']:.3f}", fontsize=10)
        panel_letter(ax, letter)

    ax0 = np.atleast_1d(axes)[0]
    ax0.plot([], [], color=COLORS["manual"], lw=1.6, label="manual")
    ax0.plot([], [], color=COLORS["auto"], lw=1.2, ls="--", label="nnU-Net")
    ax0.legend(loc="lower left", fontsize=8, framealpha=0.85)

    fig.tight_layout()
    save(fig, path)


def fig_examples(d, dicom_dir, R, L, path):

    err = np.abs(percent_diff(d["raters_mean"].to_numpy(float), d["chord"].to_numpy(float)))
    order = np.argsort(err)
    picks = [order[len(order) // 10], order[len(order) // 2], order[int(len(order) * 0.9)]]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))

    for ax, i, title, letter in zip(axes, picks, ("Close agreement", "Typical", "Larger deviation"), "abc"):
        draw_measurement(ax, d.iloc[i], dicom_dir, R, L, f"{title} ({err[i]:.1f}% vs mean of observers)", half_mm=16)
        panel_letter(ax, letter)

    fig.tight_layout()
    save(fig, path)


def fig_scatter(d, pairs, L, path):

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 7.3))
    cols = sorted({c for p in pairs for c in p})
    lo, hi = d[cols].to_numpy(float).min() - 1, d[cols].to_numpy(float).max() + 1

    for ax, (ref, test) in zip(axes.flat, pairs):
        x, y = d[ref].to_numpy(float), d[test].to_numpy(float)
        ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8, ls="--")
        ax.scatter(x, y, s=14, alpha=0.75, color=COLORS.get(test, "0.3"), edgecolor="none")
        ax.text(0.04, 0.96, f"ICC {icc(np.column_stack([x, y]))['icc_2_1']:.2f}\nr {stats.pearsonr(x, y)[0]:.2f}\nn = {len(x)}",
                transform=ax.transAxes, va="top", fontsize=10)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{L[ref]} [mm]")
        ax.set_ylabel(f"{L[test]} [mm]")

    fig.tight_layout()
    save(fig, path)


def fig_age(d, R, L, path):

    pairs = [(a, b, c) for (a, b), c in zip(combinations(R, 2), ("0.25", "0.5", "0.7", "0.8"))] + [("raters_mean", "chord", COLORS["chord"])]
    x = d["pma_weeks"].to_numpy(float)
    grid = np.linspace(x.min(), x.max(), 50)

    fig, ax = plt.subplots(figsize=(6.6, 4.4))

    for a, b, color in pairs:
        y = np.abs(percent_diff(d[a].to_numpy(float), d[b].to_numpy(float)))
        fit = stats.linregress(x, y)
        ax.scatter(x, y, s=9, alpha=0.35, color=color, edgecolor="none")
        ax.plot(grid, fit.intercept + fit.slope * grid, color=color, lw=2, label=f"{L[b]} vs {L[a]}: {fit.slope:+.2f} %/week")

    ax.set_xlabel("Postmenstrual age at imaging [weeks]")
    ax.set_ylabel("Absolute difference [% of mean]")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, path)


def fig_area(d, path):

    k = stats.linregress(np.log(d["chord"]), np.log(d["area_mm2"]))
    r = stats.pearsonr(d["chord"], d["area_mm2"])[0]

    fig, ax = plt.subplots(figsize=(5.6, 4.4))

    sc = ax.scatter(d["chord"], d["area_mm2"], c=d["pma_weeks"], cmap="viridis", s=18, edgecolor="none")
    h = np.linspace(d["chord"].min(), d["chord"].max(), 50)
    ax.plot(h, np.exp(k.intercept) * h ** k.slope, color="k", lw=1.2, label=f"fit: area $\\propto$ height$^{{{k.slope:.1f}}}$")

    ax.set_xlabel("Vermis height, centroid chord [mm]")
    ax.set_ylabel("Vermis area [mm$^2$]")
    ax.set_title(f"Area vs height (r = {r:.2f})", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    fig.colorbar(sc, ax=ax, label="Postmenstrual age at imaging [weeks]")

    fig.tight_layout()
    save(fig, path)


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-image", required=True)
    ap.add_argument("--dicom-dir", required=True, help="study DICOMs (<sample_id>.dcm)")
    ap.add_argument("--raters", nargs="+", default=["rater1", "rater2", "rater3"])
    ap.add_argument("--ssm-csv", default=None)
    ap.add_argument("--example", default="013", help="sample id shown in Fig. 1")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    R = args.raters
    L = {r: f"Observer {i}" for i, r in enumerate(R, start=1)}
    L.update({"raters_mean": "Mean of observers", "chord": "Centroid chord", "ssm": "Shape model"})
    COLORS.update({r: c for r, c in zip(R, OBSERVER_COLORS)})

    d = pd.read_csv(args.per_image, dtype={"sample_id": str})
    d["raters_mean"] = d[R].mean(axis=1)

    if args.ssm_csv:
        s = pd.read_csv(args.ssm_csv, dtype={"sample_id": str})
        value = "vh_ssm_mm" if "vh_ssm_mm" in s.columns else "pair_fitted_mm"
        d = d.merge(s[["sample_id", value]].rename(columns={value: "ssm"}), on="sample_id", how="left")

    style()

    out = Path(args.output_dir)
    dicom_dir = Path(args.dicom_dir)

    inter = list(combinations(R, 2))
    chord = [(r, "chord") for r in R]
    limit = max(np.abs(percent_diff(d[a].to_numpy(float), d[b].to_numpy(float))).max() for a, b in inter + chord) * 1.12

    fig_method(d, dicom_dir, args.example, R, L, out / "fig1_centroid_chord_method")
    fig_bland_altman(d, chord, L, out / "fig2_bland_altman_chord", limit)
    fig_bland_altman(d, inter, L, out / "figS_bland_altman_interobserver", limit)

    if "ssm" in d:
        lim = max(np.abs(percent_diff(d["raters_mean"].to_numpy(float), d[c].to_numpy(float))).max() for c in ("chord", "ssm")) * 1.15
        fig_bland_altman(d, [("raters_mean", "chord"), ("raters_mean", "ssm")], L, out / "figS_chord_vs_shape_model", lim)

    fig_scatter(d, (inter + chord)[:6], L, out / "figS_scatter")
    fig_segmentations(d, dicom_dir, out / "figS_segmentation_examples")
    fig_examples(d, dicom_dir, R, L, out / "figS_examples")
    fig_age(d, R, L, out / "figS_agreement_vs_pma")
    fig_area(d, out / "figS_area_vs_height")

    print(f"Figures in {out}")


if __name__ == "__main__":
    main()
